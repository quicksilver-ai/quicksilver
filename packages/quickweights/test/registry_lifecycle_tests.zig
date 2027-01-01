//! Lifecycle, concurrency, and failure-mode tests for `quicksilver.ext.Registry` and
//! write-once `BackendRegistry` slots (Epic #263 Rev 4 + Option B, Step 1 #264).
//!
//! Every test below targets a defect path from the lifecycle audit:
//! - Death tests: `deinit()` before `shutdown()` or on `globalRegistry()` panics with exact message
//! - Phase discipline (`NotFrozen`, `Frozen`, duplicate/override refusal)
//! - P03 / P26: exclusive image claim at `registerOp`, `RTLD_NOLOAD` pin surviving host `dlclose`,
//!   cross-registry `WrongRegistry` (including from helper threads)
//! - P19 / P20 / P24 / P29: 8-reader / 1-shutdown kill race on heap Registry (no sentinel pin) and
//!   serialized `globalRegistry()` with permanent `Closed` (7b) under TSan
//! - P21 / 7c: process-wide `(userdata -> deinit_fn, holds)` map; `deinit != null && userdata == null`
//!   refused (`InvalidShape`); borrower `(null, U)` holds prevent premature `D(U)`; conflicting deinit
//!   refused; LIFO teardown
//! - P27: self-shutdown from inside `invokeOp` -> `Busy`; live reader thread -> `Busy`
//! - P29: `listOpNames` copies into caller buffer, survives `shutdown()`/`deinit()`, returns `Closed`
//! - P38: write-once backend plugin slot -> `AlreadyLoaded`, lexicographical `scanBackendDir` sort

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quicksilver");
const raw_enc = @import("raw_encoder_vtable");
const plugin_export = @import("backend_plugin_export");
const RawEncVt = raw_enc.Table(qs.Error, qs.backend.ReplayCmd, qs.backend.ReplayBind, qs.backend.ReplayPatchTensor);
const quickweights = @import("quickweights");
const ext = qs.ext;

comptime {
    _ = ext.plugin_registry;
    // Reader-counter primitives must remain private to `plugin_registry.zig`.
    if (@hasDecl(ext.Registry, "enterReader")) @compileError("Registry.enterReader must remain private");
    if (@hasDecl(ext.Registry, "leaveReader")) @compileError("Registry.leaveReader must remain private");
    if (@hasDecl(ext.Registry, "enterFrozenReader")) @compileError("Registry.enterFrozenReader must remain private");
    if (@hasDecl(ext.Registry, "isClosed")) @compileError("Registry.isClosed must remain private");
    // Option B: dynamic plugin loading must remain deleted.
    if (@hasDecl(ext.Registry, "loadPlugin")) @compileError("Registry.loadPlugin must remain deleted (Option B)");
    if (@hasDecl(ext.Registry, "loadPluginsFromDir")) @compileError("Registry.loadPluginsFromDir must remain deleted (Option B)");
    if (@hasDecl(ext.Registry, "loadFromEnv")) @compileError("Registry.loadFromEnv must remain deleted (Option B)");
    if (@hasDecl(ext.Registry, "hostApi")) @compileError("Registry.hostApi must remain deleted (Option B)");
}

extern "c" fn dlopen(path: [*:0]const u8, mode: c_int) ?*anyopaque;
extern "c" fn dlsym(handle: ?*anyopaque, symbol: [*:0]const u8) ?*anyopaque;
extern "c" fn dlclose(handle: ?*anyopaque) c_int;
extern "c" fn fork() std.c.pid_t;
extern "c" fn pipe(fds: *[2]std.c.fd_t) c_int;
extern "c" fn _exit(status: c_int) noreturn;
extern "c" fn usleep(usec: c_uint) c_int;

const rtld_open_mode: c_int = qs.plugin_boundary.rtld_open_mode;
const rtld_noload_mode: c_int = qs.plugin_boundary.rtld_noload_mode;

fn childExitedCleanly(status: c_int) bool {
    const ustatus: u32 = @bitCast(status);
    return std.c.W.IFEXITED(ustatus) and std.c.W.EXITSTATUS(ustatus) == 0;
}

fn readAllFromFd(fd: std.c.fd_t, out_buf: []u8) usize {
    var total: usize = 0;
    while (total < out_buf.len) {
        const n = std.c.read(fd, out_buf.ptr + total, out_buf.len - total);
        if (n <= 0) break;
        total += @intCast(n);
    }
    return total;
}

fn dylibSuffix() []const u8 {
    return if (builtin.os.tag == .macos) ".dylib" else ".so";
}

fn compileSharedCExtra(
    allocator: std.mem.Allocator,
    tmp: *std.testing.TmpDir,
    root: []const u8,
    src_rel: []const u8,
    out_rel: []const u8,
    c_src: []const u8,
    extra_args: []const []const u8,
) ![:0]u8 {
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = src_rel, .data = c_src });

    const src_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ root, src_rel });
    defer allocator.free(src_path);
    const out_path = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ root, out_rel }, 0);
    errdefer allocator.free(out_path);

    var cmd_args: std.ArrayList([]const u8) = .empty;
    defer cmd_args.deinit(allocator);
    try cmd_args.appendSlice(allocator, &.{ "cc", "-shared", "-fPIC", "-O2", "-pthread", "-Iinclude", "-Ipackages/quicksilver-core/include", src_path });
    try cmd_args.appendSlice(allocator, extra_args);
    try cmd_args.appendSlice(allocator, &.{ "-o", out_path });

    const res = try std.process.run(allocator, std.testing.io, .{
        .argv = cmd_args.items,
    });
    defer allocator.free(res.stdout);
    defer allocator.free(res.stderr);
    const ok = switch (res.term) {
        .exited => |code| code == 0,
        else => false,
    };
    if (!ok) {
        std.debug.print("cc failed compiling {s}:\n{s}\n", .{ src_rel, res.stderr });
        return error.CompileFailed;
    }
    return out_path;
}

fn compileSharedCWithFilename(
    allocator: std.mem.Allocator,
    tmp: *std.testing.TmpDir,
    root: []const u8,
    src_rel: []const u8,
    out_rel: []const u8,
    c_src: []const u8,
) ![:0]u8 {
    return compileSharedCExtra(allocator, tmp, root, src_rel, out_rel, c_src, &.{});
}

fn compileSharedC(
    allocator: std.mem.Allocator,
    tmp: *std.testing.TmpDir,
    root: []const u8,
    stem: []const u8,
    c_src: []const u8,
) ![:0]u8 {
    const src_rel = try std.fmt.allocPrint(allocator, "{s}.c", .{stem});
    defer allocator.free(src_rel);
    const out_rel = try std.fmt.allocPrint(allocator, "lib{s}{s}", .{ stem, dylibSuffix() });
    defer allocator.free(out_rel);
    return compileSharedCWithFilename(allocator, tmp, root, src_rel, out_rel, c_src);
}

const FAKE_CORE_C_DEFS =
    \\static int s_dev_init(const QsBackendConfig* c, QsBackendDeviceInfo* i, void** d) { (void)c; (void)i; (void)d; return QS_BACKEND_INIT_ERR_UNSUPPORTED; }
    \\static void s_rel(void* p) { (void)p; }
    \\static int s_out1(void* a, void** b) { (void)a; (void)b; return -1; }
    \\static int s_buf_alloc(void* d, size_t l, uint8_t dom, QsBackendRawBuffer* o) { (void)d; (void)l; (void)dom; (void)o; return -1; }
    \\static int s_buf_wrap(void* d, void* p, size_t l, void** o) { (void)d; (void)p; (void)l; (void)o; return -1; }
    \\static void* s_buf_ret(void* b) { return b; }
    \\static int s_h2d(void* s, void* b, uint8_t* hp, size_t bl, size_t o, const uint8_t* p, size_t l) { (void)s; (void)b; (void)hp; (void)bl; (void)o; (void)p; (void)l; return -1; }
    \\static int s_d2h(void* s, uint8_t* p, size_t l, void* b, const uint8_t* hp, size_t bl, size_t o) { (void)s; (void)p; (void)l; (void)b; (void)hp; (void)bl; (void)o; return -1; }
    \\static int s_kcomp(void* d, uint8_t lg, const char* sr, size_t sl, const char* fn, int32_t mm, QsBackendCompiledKernel* o) { (void)d; (void)lg; (void)sr; (void)sl; (void)fn; (void)mm; (void)o; return -1; }
    \\static uint64_t s_ev_val(void* e) { (void)e; return 0; }
    \\static void s_ev_sig(void* e, uint64_t v) { (void)e; (void)v; }
    \\static int s_cmd_begin(void* s, int u, void** o) { (void)s; (void)u; (void)o; return -1; }
    \\static int s_cmd_ev(void* c, void* e, uint64_t v) { (void)c; (void)e; (void)v; return -1; }
    \\static void s_enc_k(void* e, void* k) { (void)e; (void)k; }
    \\static void s_enc_b(void* e, void* b, size_t o, uint32_t sl) { (void)e; (void)b; (void)o; (void)sl; }
    \\static void s_enc_by(void* e, const void* p, size_t l, uint32_t sl) { (void)e; (void)p; (void)l; (void)sl; }
    \\static void s_enc_sm(void* e, size_t l, uint32_t sl) { (void)e; (void)l; (void)sl; }
    \\static void s_enc_l(void* e, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by, uint32_t bz) { (void)e; (void)gx; (void)gy; (void)gz; (void)bx; (void)by; (void)bz; }
    \\static int s_cmd_add_handler(void* c, QsBackendCmdCompletedFn f, void* ctx) { (void)c; (void)f; (void)ctx; return -1; }
    \\static int s_cmd_commit(void* c) { (void)c; return -1; }
    \\static int s_cmd_wait(void* c, uint64_t spin_ns, QsBackendTiming* t) { (void)c; (void)spin_ns; (void)t; return -1; }
    \\static size_t dummy_err(char* buf, size_t cap) { if (buf && cap > 0) buf[0] = '\0'; return 0; }
    \\
;

const FAKE_COPYOUT_INIT =
    \\int qs_backend_plugin_init_v3(QsBackendVTable* out_vt, uint32_t out_cap, uint32_t* out_written, uint32_t* out_abi) {
    \\    if (!out_vt || !out_written || !out_abi || out_cap < sizeof(QsBackendVTable)) return -1;
    \\    *out_vt = g_vt;
    \\    *out_written = sizeof(QsBackendVTable);
    \\    *out_abi = QS_BACKEND_ABI_VERSION;
    \\    return 0;
    \\}
;

const FAKE_CORE_C_FIELDS =
    \\    .device_init_default = s_dev_init,
    \\    .device_release = s_rel,
    \\    .stream_create = s_out1,
    \\    .stream_release = s_rel,
    \\    .buffer_alloc = s_buf_alloc,
    \\    .buffer_wrap_host_nocopy = s_buf_wrap,
    \\    .buffer_retain = s_buf_ret,
    \\    .buffer_release = s_rel,
    \\    .copy_h2d = s_h2d,
    \\    .copy_d2h = s_d2h,
    \\    .kernel_compile = s_kcomp,
    \\    .kernel_release = s_rel,
    \\    .event_create = s_out1,
    \\    .event_release = s_rel,
    \\    .event_value = s_ev_val,
    \\    .event_signal_cpu = s_ev_sig,
    \\    .cmd_begin = s_cmd_begin,
    \\    .cmd_wait_event = s_cmd_ev,
    \\    .cmd_signal_event = s_cmd_ev,
    \\    .cmd_begin_compute = s_out1,
    \\    .enc_set_kernel = s_enc_k,
    \\    .enc_set_buffer = s_enc_b,
    \\    .enc_set_bytes = s_enc_by,
    \\    .enc_set_shared_mem = s_enc_sm,
    \\    .enc_barrier = s_rel,
    \\    .enc_launch_blocks = s_enc_l,
    \\    .enc_launch_threads = s_enc_l,
    \\    .enc_end = s_rel,
    \\    .cmd_add_completed_handler = s_cmd_add_handler,
    \\    .cmd_commit_async = s_cmd_commit,
    \\    .cmd_wait = s_cmd_wait,
    \\    .cmd_commit_and_wait = s_cmd_wait,
    \\    .cmd_release = s_rel,
    \\    .last_error = dummy_err,
    \\
;

test "registry_lifecycle: deinit panics with expected message before shutdown or on globalRegistry" {
    // Run before any multithreaded test spawns threads so fork() is safe even under TSan.
    // 1. Calling deinit() on a heap Registry without a prior successful shutdown() must panic.
    {
        var fds: [2]std.c.fd_t = undefined;
        try std.testing.expectEqual(@as(c_int, 0), pipe(&fds));
        const pid = fork();
        try std.testing.expect(pid >= 0);
        if (pid == 0) {
            _ = std.c.close(fds[0]);
            _ = std.c.dup2(fds[1], 2);
            _ = std.c.close(fds[1]);
            const r = ext.Registry.create(std.heap.c_allocator) catch _exit(0);
            r.deinit();
            _exit(0);
        }
        _ = std.c.close(fds[1]);
        var err_buf: [4096]u8 = undefined;
        const err_len = readAllFromFd(fds[0], &err_buf);
        _ = std.c.close(fds[0]);
        var status: c_int = 0;
        const waited = std.c.waitpid(pid, &status, 0);
        try std.testing.expectEqual(pid, waited);
        try std.testing.expect(!childExitedCleanly(status));
        try std.testing.expect(std.mem.indexOf(
            u8,
            err_buf[0..err_len],
            "Registry.deinit() requires a successful shutdown() with zero live readers first",
        ) != null);
    }

    // 2. Calling deinit() on globalRegistry() must hit the explicit is_global panic (not a crash
    //    from freeing static memory).
    {
        var fds: [2]std.c.fd_t = undefined;
        try std.testing.expectEqual(@as(c_int, 0), pipe(&fds));
        const pid = fork();
        try std.testing.expect(pid >= 0);
        if (pid == 0) {
            _ = std.c.close(fds[0]);
            _ = std.c.dup2(fds[1], 2);
            _ = std.c.close(fds[1]);
            ext.shutdownGlobalRegistry() catch _exit(0);
            ext.globalRegistry().deinit();
            _exit(0);
        }
        _ = std.c.close(fds[1]);
        var err_buf: [4096]u8 = undefined;
        const err_len = readAllFromFd(fds[0], &err_buf);
        _ = std.c.close(fds[0]);
        var status: c_int = 0;
        const waited = std.c.waitpid(pid, &status, 0);
        try std.testing.expectEqual(pid, waited);
        try std.testing.expect(!childExitedCleanly(status));
        try std.testing.expect(std.mem.indexOf(
            u8,
            err_buf[0..err_len],
            "Registry.deinit() must not be called on globalRegistry()",
        ) != null);
    }
}

test "registry_lifecycle: phase discipline, override refusal, and duplicate refusal" {
    const Dummy = struct {
        fn invoke(_: *ext.QsOpContext, _: ?*anyopaque) callconv(.c) c_int {
            return 0;
        }
    };

    const reg = try ext.Registry.create(std.testing.allocator);
    defer {
        reg.shutdown() catch unreachable;
        reg.deinit();
    }

    try std.testing.expectEqual(ext.RegistryPhase.building, reg.phase());

    // Forbidden legacy override flag bit (1 << 3) must be refused.
    try std.testing.expectError(qs.Error.UnsupportedOperation, reg.registerOp(.{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 1,
        .num_outputs = 0,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC | (1 << 3),
        .name = ext.QsOpDesc.encodeName("lc.override_bad"),
        .invoke = Dummy.invoke,
    }));

    try reg.registerOp(.{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 1,
        .num_outputs = 0,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = ext.QsOpDesc.encodeName("lc.op1"),
        .invoke = Dummy.invoke,
    });

    // Duplicate registration must fail.
    try std.testing.expectError(qs.Error.UnsupportedOperation, reg.registerOp(.{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 1,
        .num_outputs = 0,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = ext.QsOpDesc.encodeName("lc.op1"),
        .invoke = Dummy.invoke,
    }));

    // Value queries work during `.building`.
    try std.testing.expect(try reg.hasOp("lc.op1"));
    try std.testing.expectEqual(@as(usize, 1), try reg.opCount());

    // Invoking while `.building` returns `Error.NotFrozen`.
    var ctx: ext.QsOpContext = .{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backend_kind = 0,
    };
    try std.testing.expectError(qs.Error.NotFrozen, reg.invokeOp("lc.op1", &ctx));

    // Explicit freeze transitions one-way to `.frozen`.
    try reg.freeze();
    try std.testing.expectEqual(ext.RegistryPhase.frozen, reg.phase());
    // Idempotent second freeze succeeds.
    try reg.freeze();

    // Registering after freeze returns `Error.Frozen`.
    try std.testing.expectError(qs.Error.Frozen, reg.registerOp(.{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 1,
        .num_outputs = 0,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = ext.QsOpDesc.encodeName("lc.op2"),
        .invoke = Dummy.invoke,
    }));

    // Invoking after freeze succeeds.
    try reg.invokeOp("lc.op1", &ctx);
}

test "registry_lifecycle: P21 userdata holds, conflicting deinit refused, LIFO, and P27 Busy while live" {
    const OrderLog = struct {
        deinit_a_calls: usize = 0,
        deinit_b_calls: usize = 0,
        order: [4]u8 = .{ 0, 0, 0, 0 },
        len: usize = 0,
    };

    const StateA = struct {
        log: *OrderLog,
        self_shutdown_err: ?qs.Error = null,
        invoke_calls: usize = 0,
        reg: *ext.Registry,

        fn deinitA(ud: ?*anyopaque) callconv(.c) void {
            const st: *@This() = @ptrCast(@alignCast(ud.?));
            st.log.deinit_a_calls += 1;
            if (st.log.len < st.log.order.len) {
                st.log.order[st.log.len] = 'A';
                st.log.len += 1;
            }
        }

        fn deinitConflicting(_: ?*anyopaque) callconv(.c) void {}

        fn invokeSelfShutdown(_: *ext.QsOpContext, ud: ?*anyopaque) callconv(.c) c_int {
            const st: *@This() = @ptrCast(@alignCast(ud.?));
            st.invoke_calls += 1;
            if (st.reg.shutdown()) |_| {
                st.self_shutdown_err = null;
            } else |err| {
                st.self_shutdown_err = err;
            }
            return 0;
        }
    };

    const StateB = struct {
        log: *OrderLog,
        entered: std.atomic.Value(bool) = .init(false),
        release: std.atomic.Value(bool) = .init(false),

        fn deinitB(ud: ?*anyopaque) callconv(.c) void {
            const st: *@This() = @ptrCast(@alignCast(ud.?));
            st.log.deinit_b_calls += 1;
            if (st.log.len < st.log.order.len) {
                st.log.order[st.log.len] = 'B';
                st.log.len += 1;
            }
        }

        fn invokeLatched(_: *ext.QsOpContext, ud: ?*anyopaque) callconv(.c) c_int {
            const st: *@This() = @ptrCast(@alignCast(ud.?));
            st.entered.store(true, .release);
            while (!st.release.load(.acquire)) {
                std.Thread.yield() catch {};
            }
            return 0;
        }
    };

    const reg = try ext.Registry.create(std.testing.allocator);
    defer reg.deinit();
    errdefer if (!reg.isClosedForTest()) reg.shutdown() catch {};

    var log: OrderLog = .{};
    var st_a: StateA = .{ .log = &log, .reg = reg };
    var st_b: StateB = .{ .log = &log };

    // Two ops share the exact (deinitA, &st_a) pair -> hold count reaches 2.
    try reg.registerOp(.{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 0,
        .num_outputs = 0,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = ext.QsOpDesc.encodeName("p21.first"),
        .userdata = @ptrCast(&st_a),
        .invoke = StateA.invokeSelfShutdown,
        .deinit = StateA.deinitA,
    });
    try reg.registerOp(.{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 0,
        .num_outputs = 0,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = ext.QsOpDesc.encodeName("p21.second_same_pair"),
        .userdata = @ptrCast(&st_a),
        .invoke = StateA.invokeSelfShutdown,
        .deinit = StateA.deinitA,
    });

    // Rev 3/4 P21: registering the SAME userdata `&st_a` with a DIFFERENT deinit_fn is refused!
    try std.testing.expectError(qs.Error.UnsupportedOperation, reg.registerOp(.{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 0,
        .num_outputs = 0,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = ext.QsOpDesc.encodeName("p21.conflict_deinit"),
        .userdata = @ptrCast(&st_a),
        .invoke = StateA.invokeSelfShutdown,
        .deinit = StateA.deinitConflicting,
    }));
    try std.testing.expect(!(try reg.hasOp("p21.conflict_deinit")));

    // Distinct userdata `&st_b` with `deinitB` succeeds.
    try reg.registerOp(.{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 0,
        .num_outputs = 0,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = ext.QsOpDesc.encodeName("p21.third_latched"),
        .userdata = @ptrCast(&st_b),
        .invoke = StateB.invokeLatched,
        .deinit = StateB.deinitB,
    });
    try reg.freeze();

    // P27: self-shutdown from inside invoke must return Error.Busy without freeing anything.
    var ctx: ext.QsOpContext = .{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backend_kind = 0,
    };
    try reg.invokeOp("p21.first", &ctx);
    try std.testing.expectEqual(@as(usize, 1), st_a.invoke_calls);
    try std.testing.expectEqual(@as(?qs.Error, qs.Error.Busy), st_a.self_shutdown_err);
    try std.testing.expectEqual(@as(usize, 0), log.deinit_a_calls);
    try std.testing.expectEqual(@as(usize, 0), log.deinit_b_calls);

    // Entry remains live and invocable after failed Busy shutdown.
    try reg.invokeOp("p21.second_same_pair", &ctx);
    try std.testing.expectEqual(@as(usize, 2), st_a.invoke_calls);

    // Active invoke on another thread makes shutdown return Busy until it completes.
    const LatchRunner = struct {
        fn run(r: *ext.Registry) void {
            var lctx: ext.QsOpContext = .{
                .abi_version = ext.QS_PLUGIN_ABI_VERSION,
                .backend_kind = 0,
            };
            r.invokeOp("p21.third_latched", &lctx) catch unreachable;
        }
    };
    const th = try std.Thread.spawn(.{}, LatchRunner.run, .{reg});
    while (!st_b.entered.load(.acquire)) {
        std.Thread.yield() catch {};
    }
    try std.testing.expectError(qs.Error.Busy, reg.shutdown());
    try std.testing.expectEqual(@as(usize, 0), log.deinit_a_calls);
    try std.testing.expectEqual(@as(usize, 0), log.deinit_b_calls);
    st_b.release.store(true, .release);
    th.join();

    // Final shutdown succeeds and invokes each unique userdata once in LIFO order (`BA`).
    try reg.shutdown();
    try std.testing.expectEqual(@as(usize, 1), log.deinit_a_calls);
    try std.testing.expectEqual(@as(usize, 1), log.deinit_b_calls);
    try std.testing.expectEqualStrings("BA", log.order[0..log.len]);

    // Second shutdown on an already-closed heap registry returns Error.Closed.
    try std.testing.expectError(qs.Error.Closed, reg.shutdown());
}

test "registry_lifecycle: Rev 4 P21 + 7c null-userdata refusal and no-deinit borrower holds" {
    const allocator = std.testing.allocator;

    const NullUd = struct {
        var d1_calls: usize = 0;
        var invoke_calls: usize = 0;
        fn d1(_: ?*anyopaque) callconv(.c) void {
            d1_calls += 1;
        }
        fn invoke(_: *ext.QsOpContext, _: ?*anyopaque) callconv(.c) c_int {
            invoke_calls += 1;
            return 0;
        }
    };
    NullUd.d1_calls = 0;
    NullUd.invoke_calls = 0;

    // 1. Rev 4 addendum 7c: registerOp with deinit != null and userdata == null is refused
    //    (InvalidShape); ops with userdata == null and deinit == null succeed and are untracked.
    {
        const r = try ext.Registry.create(allocator);
        defer r.deinit();
        errdefer if (!r.isClosedForTest()) r.shutdown() catch {};
        try std.testing.expectError(qs.Error.InvalidShape, r.registerOp(.{
            .abi_version = ext.QS_PLUGIN_ABI_VERSION,
            .backends_mask = ext.QS_BACKEND_MASK_ALL,
            .min_inputs = 0,
            .max_inputs = 0,
            .num_outputs = 0,
            .flags = ext.QS_OP_FLAG_DETERMINISTIC,
            .name = ext.QsOpDesc.encodeName("nullud.bad_deinit"),
            .userdata = null,
            .invoke = NullUd.invoke,
            .deinit = NullUd.d1,
        }));
        try std.testing.expect(std.mem.indexOf(u8, ext.lastRegistryError(), "null userdata") != null);
        try std.testing.expect(!(try r.hasOp("nullud.bad_deinit")));

        try r.registerOp(.{
            .abi_version = ext.QS_PLUGIN_ABI_VERSION,
            .backends_mask = ext.QS_BACKEND_MASK_ALL,
            .min_inputs = 0,
            .max_inputs = 0,
            .num_outputs = 0,
            .flags = ext.QS_OP_FLAG_DETERMINISTIC,
            .name = ext.QsOpDesc.encodeName("nullud.ok1"),
            .userdata = null,
            .invoke = NullUd.invoke,
            .deinit = null,
        });
        try r.registerOp(.{
            .abi_version = ext.QS_PLUGIN_ABI_VERSION,
            .backends_mask = ext.QS_BACKEND_MASK_ALL,
            .min_inputs = 0,
            .max_inputs = 0,
            .num_outputs = 0,
            .flags = ext.QS_OP_FLAG_DETERMINISTIC,
            .name = ext.QsOpDesc.encodeName("nullud.ok2"),
            .userdata = null,
            .invoke = NullUd.invoke,
            .deinit = null,
        });
        try r.freeze();
        var ctx: ext.QsOpContext = .{ .abi_version = ext.QS_PLUGIN_ABI_VERSION, .backend_kind = 0 };
        try r.invokeOp("nullud.ok1", &ctx);
        try r.invokeOp("nullud.ok2", &ctx);
        try std.testing.expectEqual(@as(usize, 2), NullUd.invoke_calls);
        try r.shutdown();
        try std.testing.expectEqual(@as(usize, 0), NullUd.d1_calls);
    }

    // 2. Rev 4 P21: (D, U) in reg1 + (null, U) borrower in reg2.
    //    reg1.shutdown() MUST NOT run D(U) while reg2 still holds U; reg2.shutdown() runs D(U) once.
    const SharedState = struct {
        deinit_calls: usize = 0,
        invoke_calls: usize = 0,
        fn deinitFn(ud: ?*anyopaque) callconv(.c) void {
            const s: *@This() = @ptrCast(@alignCast(ud.?));
            s.deinit_calls += 1;
        }
        fn invokeFn(_: *ext.QsOpContext, ud: ?*anyopaque) callconv(.c) c_int {
            const s: *@This() = @ptrCast(@alignCast(ud.?));
            s.invoke_calls += 1;
            return 0;
        }
    };

    // Order A: (D, &x) registered first, (null, &x) registered second; owner shuts down first.
    {
        var x: SharedState = .{};
        const r1 = try ext.Registry.create(allocator);
        defer r1.deinit();
        errdefer if (!r1.isClosedForTest()) r1.shutdown() catch {};
        const r2 = try ext.Registry.create(allocator);
        defer r2.deinit();
        errdefer if (!r2.isClosedForTest()) r2.shutdown() catch {};

        try r1.registerOp(.{
            .abi_version = ext.QS_PLUGIN_ABI_VERSION,
            .backends_mask = ext.QS_BACKEND_MASK_ALL,
            .min_inputs = 0,
            .max_inputs = 0,
            .num_outputs = 0,
            .flags = ext.QS_OP_FLAG_DETERMINISTIC,
            .name = ext.QsOpDesc.encodeName("borrow.owner"),
            .userdata = @ptrCast(&x),
            .invoke = SharedState.invokeFn,
            .deinit = SharedState.deinitFn,
        });
        try r2.registerOp(.{
            .abi_version = ext.QS_PLUGIN_ABI_VERSION,
            .backends_mask = ext.QS_BACKEND_MASK_ALL,
            .min_inputs = 0,
            .max_inputs = 0,
            .num_outputs = 0,
            .flags = ext.QS_OP_FLAG_DETERMINISTIC,
            .name = ext.QsOpDesc.encodeName("borrow.reader"),
            .userdata = @ptrCast(&x),
            .invoke = SharedState.invokeFn,
            .deinit = null,
        });
        try r2.freeze();

        try r1.shutdown();
        try std.testing.expectEqual(@as(usize, 0), x.deinit_calls);

        var ctx: ext.QsOpContext = .{ .abi_version = ext.QS_PLUGIN_ABI_VERSION, .backend_kind = 0 };
        try r2.invokeOp("borrow.reader", &ctx);
        try std.testing.expectEqual(@as(usize, 1), x.invoke_calls);

        try r2.shutdown();
        try std.testing.expectEqual(@as(usize, 1), x.deinit_calls);
    }

    // Order B: (null, &y) registered first, (D, &y) registered second; D's registry shuts down first.
    {
        var y: SharedState = .{};
        const r1 = try ext.Registry.create(allocator);
        defer r1.deinit();
        errdefer if (!r1.isClosedForTest()) r1.shutdown() catch {};
        const r2 = try ext.Registry.create(allocator);
        defer r2.deinit();
        errdefer if (!r2.isClosedForTest()) r2.shutdown() catch {};

        try r1.registerOp(.{
            .abi_version = ext.QS_PLUGIN_ABI_VERSION,
            .backends_mask = ext.QS_BACKEND_MASK_ALL,
            .min_inputs = 0,
            .max_inputs = 0,
            .num_outputs = 0,
            .flags = ext.QS_OP_FLAG_DETERMINISTIC,
            .name = ext.QsOpDesc.encodeName("borrow_rev.reader"),
            .userdata = @ptrCast(&y),
            .invoke = SharedState.invokeFn,
            .deinit = null,
        });
        try r2.registerOp(.{
            .abi_version = ext.QS_PLUGIN_ABI_VERSION,
            .backends_mask = ext.QS_BACKEND_MASK_ALL,
            .min_inputs = 0,
            .max_inputs = 0,
            .num_outputs = 0,
            .flags = ext.QS_OP_FLAG_DETERMINISTIC,
            .name = ext.QsOpDesc.encodeName("borrow_rev.owner"),
            .userdata = @ptrCast(&y),
            .invoke = SharedState.invokeFn,
            .deinit = SharedState.deinitFn,
        });

        try r2.shutdown();
        try std.testing.expectEqual(@as(usize, 0), y.deinit_calls);
        try r1.shutdown();
        try std.testing.expectEqual(@as(usize, 1), y.deinit_calls);
    }
}

test "registry_lifecycle: P29 listOpNames copies bytes into caller buffer, returns Closed after shutdown" {
    const Dummy = struct {
        fn invoke(_: *ext.QsOpContext, _: ?*anyopaque) callconv(.c) c_int {
            return 0;
        }
    };

    const reg = try ext.Registry.create(std.testing.allocator);
    defer reg.deinit();
    errdefer if (!reg.isClosedForTest()) reg.shutdown() catch {};

    try reg.registerOp(.{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 0,
        .num_outputs = 0,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = ext.QsOpDesc.encodeName("p29.alpha"),
        .invoke = Dummy.invoke,
    });
    try reg.registerOp(.{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 0,
        .num_outputs = 0,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = ext.QsOpDesc.encodeName("p29.beta"),
        .invoke = Dummy.invoke,
    });
    try reg.freeze();

    var total_count: usize = 0;
    const req = try reg.listOpNames(&.{}, &total_count);
    try std.testing.expectEqual(@as(usize, 2), total_count);
    try std.testing.expectEqual(@as(usize, "p29.alpha".len + 1 + "p29.beta".len + 1), req);

    // Small buffer copies as many complete NUL-terminated names as fit and reports full requirement.
    var small_buf: [12]u8 = @splat(0xAA);
    var small_count: usize = 0;
    const small_req = try reg.listOpNames(&small_buf, &small_count);
    try std.testing.expectEqual(req, small_req);
    try std.testing.expectEqual(@as(usize, 1), small_count);
    try std.testing.expectEqualStrings("p29.alpha", std.mem.sliceTo(&small_buf, 0));

    // Full copy into caller-owned buffer.
    var full_buf: [64]u8 = @splat(0);
    var full_count: usize = 0;
    const got_req = try reg.listOpNames(&full_buf, &full_count);
    try std.testing.expectEqual(req, got_req);
    try std.testing.expectEqual(@as(usize, 2), full_count);

    // Shut down registry; listOpNames now returns Error.Closed and caller buffer stays valid.
    try reg.shutdown();
    try std.testing.expectError(qs.Error.Closed, reg.listOpNames(&full_buf, &full_count));

    const first = std.mem.sliceTo(full_buf[0..req], 0);
    const second = std.mem.sliceTo(full_buf[first.len + 1 .. req], 0);
    try std.testing.expectEqualStrings("p29.alpha", first);
    try std.testing.expectEqualStrings("p29.beta", second);
}

test "registry_lifecycle: Rev 4 exclusive image claim at registration, P03 RTLD_NOLOAD pin, and P26 helper-thread WrongRegistry" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer allocator.free(root);

    const foreign_src =
        \\#include <stddef.h>
        \\#include "quicksilver_ext.h"
        \\static int g_calls = 0;
        \\int qs_foreign_invoke(QsOpContext* ctx, void* ud) {
        \\    (void)ctx; (void)ud;
        \\    g_calls += 1;
        \\    return 0;
        \\}
        \\int qs_foreign_calls(void) { return g_calls; }
    ;

    const foreign_path = try compileSharedC(allocator, &tmp, root, "fake_foreign_claim", foreign_src);
    defer allocator.free(foreign_path);

    const h = dlopen(foreign_path.ptr, rtld_open_mode).?;
    const invoke_fn: ext.plugin_registry.QsOpInvokeFn = @ptrCast(@alignCast(dlsym(h, "qs_foreign_invoke").?));
    const get_calls: *const fn () callconv(.c) c_int = @ptrCast(@alignCast(dlsym(h, "qs_foreign_calls").?));

    const reg_a = try ext.Registry.create(allocator);
    defer reg_a.deinit();
    errdefer if (!reg_a.isClosedForTest()) reg_a.shutdown() catch {};
    const reg_b = try ext.Registry.create(allocator);
    defer {
        reg_b.shutdown() catch unreachable;
        reg_b.deinit();
    }

    // Registering a foreign image's code pointer into reg_a exclusively claims that image for reg_a
    // and pins it via RTLD_NOLOAD (P03).
    try reg_a.registerOp(.{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 0,
        .num_outputs = 0,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = ext.QsOpDesc.encodeName("foreign.direct_op"),
        .invoke = invoke_fn,
    });

    // P03: Host closes its own dlopen handle. If reg_a did not take an RTLD_NOLOAD reference, the
    // image unmaps here and the RTLD_NOLOAD probe below returns null!
    try std.testing.expectEqual(@as(c_int, 0), dlclose(h));
    const still_mapped = dlopen(foreign_path.ptr, rtld_noload_mode);
    try std.testing.expect(still_mapped != null);
    _ = dlclose(still_mapped.?);

    // Code remains mapped and invocable through reg_a after host dlclose.
    try reg_a.freeze();
    var ctx: ext.QsOpContext = .{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backend_kind = 0,
    };
    try reg_a.invokeOp("foreign.direct_op", &ctx);
    try std.testing.expectEqual(@as(c_int, 1), get_calls());

    // reg_b cannot registerOp from the same image while reg_a owns it (same thread or helper thread).
    try std.testing.expectError(qs.Error.WrongRegistry, reg_b.registerOp(.{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = ext.QsOpDesc.encodeName("foreign.stolen_op"),
        .invoke = invoke_fn,
    }));
    try std.testing.expect(std.mem.indexOf(u8, ext.lastRegistryError(), "fake_foreign_claim") != null);

    // P26: Helper thread attempting to register foreign image code into reg_b also gets WrongRegistry.
    const HelperArgs = struct {
        target: *ext.Registry,
        fn_ptr: ext.plugin_registry.QsOpInvokeFn,
        got_err: ?qs.Error = null,
    };
    var hargs: HelperArgs = .{ .target = reg_b, .fn_ptr = invoke_fn };
    const Helper = struct {
        fn run(a: *HelperArgs) void {
            if (a.target.registerOp(.{
                .abi_version = ext.QS_PLUGIN_ABI_VERSION,
                .backends_mask = ext.QS_BACKEND_MASK_ALL,
                .flags = ext.QS_OP_FLAG_DETERMINISTIC,
                .name = ext.QsOpDesc.encodeName("foreign.helper_stolen"),
                .invoke = a.fn_ptr,
            })) |_| {
                a.got_err = null;
            } else |err| {
                a.got_err = err;
            }
        }
    };
    const helper_th = try std.Thread.spawn(.{}, Helper.run, .{&hargs});
    helper_th.join();
    try std.testing.expectEqual(@as(?qs.Error, qs.Error.WrongRegistry), hargs.got_err);
    try std.testing.expect(!(try reg_b.hasOp("foreign.helper_stolen")));

    // Once reg_a shuts down and releases its image claim, reg_b can register the op cleanly.
    try reg_a.shutdown();
    try reg_b.registerOp(.{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 0,
        .num_outputs = 0,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = ext.QsOpDesc.encodeName("foreign.reclaimed_op"),
        .invoke = invoke_fn,
    });
    try std.testing.expect(try reg_b.hasOp("foreign.reclaimed_op"));
}

test "registry_lifecycle: P38 write-once backend plugin slot returns AlreadyLoaded on second load" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer allocator.free(root);

    const backend_a_src =
        \\#include <stddef.h>
        \\#include "quicksilver_backend.h"
        \\
    ++ FAKE_CORE_C_DEFS ++
        \\static QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_HIP,
        \\    .name = "fake_hip_first",
        \\    .version = "0.1.0",
        \\
    ++ FAKE_CORE_C_FIELDS ++
        \\};
        \\
    ++ FAKE_COPYOUT_INIT;

    const backend_b_src =
        \\#include <stddef.h>
        \\#include "quicksilver_backend.h"
        \\
    ++ FAKE_CORE_C_DEFS ++
        \\static QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_HIP,
        \\    .name = "fake_hip_second",
        \\    .version = "0.2.0",
        \\
    ++ FAKE_CORE_C_FIELDS ++
        \\};
        \\
    ++ FAKE_COPYOUT_INIT;

    try tmp.dir.createDirPath(std.testing.io, "fake_backend_hip_a");
    try tmp.dir.createDirPath(std.testing.io, "fake_backend_hip_b");
    const rel_a = try std.fmt.allocPrint(allocator, "fake_backend_hip_a/libquickhip{s}", .{dylibSuffix()});
    defer allocator.free(rel_a);
    const rel_b = try std.fmt.allocPrint(allocator, "fake_backend_hip_b/libquickhip{s}", .{dylibSuffix()});
    defer allocator.free(rel_b);
    const path_a = try compileSharedCWithFilename(allocator, &tmp, root, "fake_backend_hip_a.c", rel_a, backend_a_src);
    defer allocator.free(path_a);
    const path_b = try compileSharedCWithFilename(allocator, &tmp, root, "fake_backend_hip_b.c", rel_b, backend_b_src);
    defer allocator.free(path_b);

    const first_kind = try qs.BackendRegistry.loadBackendPlugin(path_a);
    try std.testing.expectEqual(qs.BackendKind.hip, first_kind);
    try std.testing.expectEqualStrings("fake_hip_first", qs.BackendRegistry.loadedBackendName(.hip).?);

    // Second load of the same backend kind must fail with AlreadyLoaded and preserve first slot.
    try std.testing.expectError(qs.Error.AlreadyLoaded, qs.BackendRegistry.loadBackendPlugin(path_b));
    try std.testing.expectError(qs.Error.AlreadyLoaded, qs.BackendRegistry.loadBackendPlugin(path_a));
    try std.testing.expectEqualStrings("fake_hip_first", qs.BackendRegistry.loadedBackendName(.hip).?);
}

test "registry_lifecycle (#1871): discovery does not run a second library of a loaded kind" {
    const allocator = std.testing.allocator;
    const reg = qs.BackendRegistry;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer allocator.free(root);
    try tmp.dir.createDirPath(std.testing.io, "good");
    try tmp.dir.createDirPath(std.testing.io, "old");

    reg.clearDiscoveryFailuresForTest();
    reg.registerCBridgeForTest(.hip, null);
    defer {
        reg.clearDiscoveryFailuresForTest();
        reg.registerCBridgeForTest(.hip, null);
    }
    const good_src =
        \\#include <stddef.h>
        \\#include "quicksilver_backend.h"
        \\
    ++ FAKE_CORE_C_DEFS ++
        \\static QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_HIP,
        \\    .name = "good_hip",
        \\    .version = "0.1.0",
        \\
    ++ FAKE_CORE_C_FIELDS ++
        \\};
        \\
    ++ FAKE_COPYOUT_INIT;
    // An old library: it reports another ABI version, and its init leaves a file.
    const old_src = try std.fmt.allocPrint(allocator,
        \\#include <stdint.h>
        \\#include <stdio.h>
        \\#include "quicksilver_backend.h"
        \\int qs_backend_plugin_init_v3(QsBackendVTable* out_vt, uint32_t out_cap, uint32_t* out_written, uint32_t* out_abi) {{
        \\    (void)out_vt; (void)out_cap;
        \\    FILE* f = fopen("{s}/old_init_ran", "w");
        \\    if (f) fclose(f);
        \\    *out_written = sizeof(QsBackendVTable);
        \\    *out_abi = 3u;
        \\    return 0;
        \\}}
    , .{root});
    defer allocator.free(old_src);
    const good_rel = try std.fmt.allocPrint(allocator, "good/libquickhip{s}", .{dylibSuffix()});
    defer allocator.free(good_rel);
    const old_rel = try std.fmt.allocPrint(allocator, "old/libquickhip{s}", .{dylibSuffix()});
    defer allocator.free(old_rel);
    const good_path = try compileSharedCWithFilename(allocator, &tmp, root, "good_hip.c", good_rel, good_src);
    defer allocator.free(good_path);
    const old_path = try compileSharedCWithFilename(allocator, &tmp, root, "old_hip.c", old_rel, old_src);
    defer allocator.free(old_path);

    try std.testing.expectEqual(@as(usize, 1), reg.scanBackendDirForTest(std.fs.path.dirname(good_path).?));
    try std.testing.expectEqual(@as(usize, 0), reg.scanBackendDirForTest(std.fs.path.dirname(old_path).?));
    try std.testing.expectEqualStrings("good_hip", reg.loadedBackendName(.hip).?);
    _ = try reg.resolveVTable(.hip);
    try std.testing.expectError(error.FileNotFound, tmp.dir.access(std.testing.io, "old_init_ran", .{}));
}

test "registry_lifecycle: scanBackendDir loads backend extensions in lexicographical order" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer allocator.free(root);

    try tmp.dir.createDirPath(std.testing.io, "backend_sort");
    const scan_dir = try std.fmt.allocPrint(allocator, "{s}/backend_sort", .{root});
    defer allocator.free(scan_dir);

    const second_src =
        \\#include <stddef.h>
        \\#include "quicksilver_backend.h"
        \\
    ++ FAKE_CORE_C_DEFS ++
        \\static QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_RDNA4_HSA,
        \\    .name = "fake_rdna4_second",
        \\    .version = "0.2.0",
        \\
    ++ FAKE_CORE_C_FIELDS ++
        \\};
        \\
    ++ FAKE_COPYOUT_INIT;
    const first_src =
        \\#include <stddef.h>
        \\#include "quicksilver_backend.h"
        \\
    ++ FAKE_CORE_C_DEFS ++
        \\static QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_RDNA4_HSA,
        \\    .name = "fake_rdna4_first",
        \\    .version = "0.1.0",
        \\
    ++ FAKE_CORE_C_FIELDS ++
        \\};
        \\
    ++ FAKE_COPYOUT_INIT;

    // Write `quickrdna4` FIRST on disk, then `libquickrdna4` SECOND; lexicographical order
    // ("libquickrdna4" < "quickrdna4") must load `fake_rdna4_first` and skip `fake_rdna4_second`.
    const second_out = try std.fmt.allocPrint(allocator, "backend_sort/quickrdna4{s}", .{dylibSuffix()});
    defer allocator.free(second_out);
    const first_out = try std.fmt.allocPrint(allocator, "backend_sort/libquickrdna4{s}", .{dylibSuffix()});
    defer allocator.free(first_out);

    const p2 = try compileSharedCWithFilename(allocator, &tmp, root, "rdna4_second.c", second_out, second_src);
    defer allocator.free(p2);
    const p1 = try compileSharedCWithFilename(allocator, &tmp, root, "rdna4_first.c", first_out, first_src);
    defer allocator.free(p1);

    const loaded = qs.BackendRegistry.scanBackendDirForTest(scan_dir);
    try std.testing.expectEqual(@as(usize, 1), loaded);
    try std.testing.expectEqualStrings("fake_rdna4_first", qs.BackendRegistry.loadedBackendName(.rdna4_hsa).?);
}

test "registry_lifecycle (#427): real dlopen loadBackendPluginRecorded supersedes earlier kind load failure" {
    const allocator = std.testing.allocator;
    const reg = qs.BackendRegistry;
    reg.clearDiscoveryFailuresForTest();
    defer reg.clearDiscoveryFailuresForTest();

    const bad_cuda: [:0]const u8 = if (@import("builtin").os.tag == .macos)
        "/nonexistent/path/libquickcuda.dylib"
    else
        "/nonexistent/path/libquickcuda.so";
    try std.testing.expectEqual(@as(c_int, -1), reg.cBackendLoad(bad_cuda.ptr));
    try std.testing.expect(reg.hasLoadFailure(.cuda));
    try std.testing.expectError(qs.Error.PluginLoadFailed, qs.backend.getVTable(.cuda));
    try std.testing.expectError(qs.Error.PluginLoadFailed, reg.resolveVTable(.cuda));
    try std.testing.expect(std.mem.indexOf(u8, reg.lastDiscoveryError(), "libquickcuda") != null);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer allocator.free(root);

    const cuda_src =
        \\#include "quicksilver_backend.h"
        \\
    ++ FAKE_CORE_C_DEFS ++
        \\static const QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_CUDA,
        \\    .name = "fake_cuda_427",
        \\    .version = "0.1.0",
        \\
    ++ FAKE_CORE_C_FIELDS ++
        \\};
        \\
    ++ FAKE_COPYOUT_INIT;
    try tmp.dir.createDirPath(std.testing.io, "fake_backend_cuda_427");
    const cuda_427_rel = try std.fmt.allocPrint(allocator, "fake_backend_cuda_427/libquickcuda{s}", .{dylibSuffix()});
    defer allocator.free(cuda_427_rel);
    const path = try compileSharedCWithFilename(allocator, &tmp, root, "fake_backend_cuda_427.c", cuda_427_rel, cuda_src);
    defer allocator.free(path);

    const loaded_kind = try reg.loadBackendPluginRecorded(path);
    try std.testing.expectEqual(qs.BackendKind.cuda, loaded_kind);
    try std.testing.expect(reg.isDynamicallyLoaded(.cuda));
    try std.testing.expectEqualStrings("fake_cuda_427", reg.loadedBackendName(.cuda).?);
    try std.testing.expect(!reg.hasLoadFailure(.cuda));
    const vt = try reg.resolveVTable(.cuda);
    try std.testing.expectEqual(vt, try qs.backend.getVTable(.cuda));
    try std.testing.expectEqual((try reg.lookupRegistered(.cuda)).?, vt);
    try std.testing.expectEqualStrings("", reg.lastDiscoveryError());
}

test "registry_lifecycle: P19/P20/P24/P29 8-reader vs 1-shutdown kill race" {
    const Race = struct {
        reg: *ext.Registry,
        stop: std.atomic.Value(bool) = .init(false),
        invoke_ok: std.atomic.Value(usize) = .init(0),
        list_ok: std.atomic.Value(usize) = .init(0),
        closed_or_not_frozen: std.atomic.Value(usize) = .init(0),
        busy_seen: std.atomic.Value(usize) = .init(0),
        unexpected_err: std.atomic.Value(usize) = .init(0),

        fn opInvoke(_: *ext.QsOpContext, ud: ?*anyopaque) callconv(.c) c_int {
            const counter: *std.atomic.Value(usize) = @ptrCast(@alignCast(ud.?));
            _ = counter.fetchAdd(1, .monotonic);
            return 0;
        }

        fn readerThread(self: *@This()) void {
            var ctx: ext.QsOpContext = .{
                .abi_version = ext.QS_PLUGIN_ABI_VERSION,
                .backend_kind = 0,
            };
            var buf: [128]u8 = undefined;
            var cnt: usize = 0;
            var iter: usize = 0;

            while (!self.stop.load(.acquire)) : (iter += 1) {
                if (self.reg.invokeOp("race.op", &ctx)) |_| {
                    _ = self.invoke_ok.fetchAdd(1, .monotonic);
                } else |err| switch (err) {
                    qs.Error.Closed, qs.Error.NotFrozen => {
                        _ = self.closed_or_not_frozen.fetchAdd(1, .monotonic);
                    },
                    else => {
                        _ = self.unexpected_err.fetchAdd(1, .monotonic);
                    },
                }

                if (self.reg.listOpNames(&buf, &cnt)) |_| {
                    _ = self.list_ok.fetchAdd(1, .monotonic);
                } else |err| switch (err) {
                    qs.Error.Closed => {
                        _ = self.closed_or_not_frozen.fetchAdd(1, .monotonic);
                    },
                    else => {
                        _ = self.unexpected_err.fetchAdd(1, .monotonic);
                    },
                }

                if (self.reg.hasOp("race.op")) |_| {} else |err| switch (err) {
                    qs.Error.Closed => {
                        _ = self.closed_or_not_frozen.fetchAdd(1, .monotonic);
                    },
                    else => {
                        _ = self.unexpected_err.fetchAdd(1, .monotonic);
                    },
                }
                if (self.reg.opCount()) |_| {} else |err| switch (err) {
                    qs.Error.Closed => {
                        _ = self.closed_or_not_frozen.fetchAdd(1, .monotonic);
                    },
                    else => {
                        _ = self.unexpected_err.fetchAdd(1, .monotonic);
                    },
                }
                if ((iter & 0x7) == 0) {
                    std.Thread.yield() catch {};
                }
            }
        }
    };

    // Part A (Rev 3/4): Heap Registry with NO pinned sentinel reader.
    for (0..4) |_| {
        const reg = try ext.Registry.create(std.testing.allocator);
        defer reg.deinit();
        errdefer if (!reg.isClosedForTest()) reg.shutdown() catch {};

        var counter: std.atomic.Value(usize) = .init(0);
        try reg.registerOp(.{
            .abi_version = ext.QS_PLUGIN_ABI_VERSION,
            .backends_mask = ext.QS_BACKEND_MASK_ALL,
            .min_inputs = 0,
            .max_inputs = 0,
            .num_outputs = 0,
            .flags = ext.QS_OP_FLAG_DETERMINISTIC,
            .name = ext.QsOpDesc.encodeName("race.op"),
            .userdata = @ptrCast(&counter),
            .invoke = Race.opInvoke,
        });
        try reg.freeze();

        var state: Race = .{ .reg = reg };
        var threads: [8]std.Thread = undefined;
        for (&threads) |*t| {
            t.* = try std.Thread.spawn(.{}, Race.readerThread, .{&state});
        }

        while (state.invoke_ok.load(.acquire) < 8) {
            std.Thread.yield() catch {};
        }

        var killed = false;
        var attempts: usize = 0;
        while (attempts < 20000 and !killed) : (attempts += 1) {
            if (reg.shutdown()) |_| {
                killed = true;
            } else |err| {
                if (err == qs.Error.Busy) {
                    _ = state.busy_seen.fetchAdd(1, .monotonic);
                } else {
                    _ = state.unexpected_err.fetchAdd(1, .monotonic);
                }
            }
        }

        if (killed) {
            var spin: usize = 0;
            while (state.closed_or_not_frozen.load(.acquire) < 32 and spin < 50000) : (spin += 1) {
                std.Thread.yield() catch {};
            }
        }

        state.stop.store(true, .release);
        for (&threads) |*t| t.join();

        if (!killed) {
            try reg.shutdown();
        }

        try std.testing.expectEqual(@as(usize, 0), state.unexpected_err.load(.acquire));
        try std.testing.expect(reg.isClosedForTest());
        try std.testing.expect(state.invoke_ok.load(.acquire) > 0);
        try std.testing.expect(state.list_ok.load(.acquire) > 0);
    }

    // Part B (Rev 4 addendum 7b): Serialized globalRegistry() test (the ONLY test using
    // globalRegistry()). Verifies permanent Closed after shutdownGlobalRegistry() and uses the
    // test-only resetGlobalRegistryForTest() hook between rounds.
    {
        const g = ext.globalRegistry();
        if (g.isClosedForTest()) {
            ext.resetGlobalRegistryForTest();
        }
        defer {
            if (!g.isClosedForTest()) {
                ext.shutdownGlobalRegistry() catch unreachable;
            }
            ext.resetGlobalRegistryForTest();
        }

        var counter: std.atomic.Value(usize) = .init(0);

        for (0..8) |_| {
            try g.registerOp(.{
                .abi_version = ext.QS_PLUGIN_ABI_VERSION,
                .backends_mask = ext.QS_BACKEND_MASK_ALL,
                .min_inputs = 0,
                .max_inputs = 0,
                .num_outputs = 0,
                .flags = ext.QS_OP_FLAG_DETERMINISTIC,
                .name = ext.QsOpDesc.encodeName("race.op"),
                .userdata = @ptrCast(&counter),
                .invoke = Race.opInvoke,
            });
            try g.freeze();

            var state: Race = .{ .reg = g };
            var threads: [8]std.Thread = undefined;
            for (&threads) |*t| {
                t.* = try std.Thread.spawn(.{}, Race.readerThread, .{&state});
            }

            var killed = false;
            var attempts: usize = 0;
            while (attempts < 4000 and !killed) : (attempts += 1) {
                if (ext.shutdownGlobalRegistry()) |_| {
                    killed = true;
                } else |err| {
                    if (err == qs.Error.Busy) {
                        _ = state.busy_seen.fetchAdd(1, .monotonic);
                    } else {
                        _ = state.unexpected_err.fetchAdd(1, .monotonic);
                    }
                }
            }

            state.stop.store(true, .release);
            for (&threads) |*t| t.join();

            if (!killed) {
                try ext.shutdownGlobalRegistry();
            }

            try std.testing.expectEqual(@as(usize, 0), state.unexpected_err.load(.acquire));
            // Rev 4 addendum 7b: globalRegistry() stays permanently Closed after shutdown,
            // and every read/write registry entry point refuses with Error.Closed.
            try std.testing.expect(g.isClosedForTest());
            try std.testing.expectError(qs.Error.Closed, g.opCount());
            try std.testing.expectError(qs.Error.Closed, g.hasOp("race.op"));
            try std.testing.expectError(qs.Error.Closed, ext.shutdownGlobalRegistry());
            try std.testing.expectError(qs.Error.Closed, g.freeze());
            try std.testing.expectError(qs.Error.Closed, g.registerOp(.{
                .abi_version = ext.QS_PLUGIN_ABI_VERSION,
                .backends_mask = ext.QS_BACKEND_MASK_ALL,
                .min_inputs = 0,
                .max_inputs = 0,
                .num_outputs = 0,
                .flags = ext.QS_OP_FLAG_DETERMINISTIC,
                .name = ext.QsOpDesc.encodeName("race.after_close"),
                .invoke = Race.opInvoke,
            }));
            var lbuf: [32]u8 = undefined;
            var lcnt: usize = 0;
            try std.testing.expectError(qs.Error.Closed, g.listOpNames(&lbuf, &lcnt));

            // Explicit test-only reset between serialized rounds.
            ext.resetGlobalRegistryForTest();
            try std.testing.expect(!g.isClosedForTest());
            try std.testing.expectEqual(ext.RegistryPhase.building, g.phase());
        }
    }
}

test "fsopen (C07, C08): loadBackendPlugin and scanBackendDir refuse bare/@ names and FIFOs without hanging" {
    const allocator = std.testing.allocator;
    const reg = qs.BackendRegistry;
    reg.clearDiscoveryFailuresForTest();
    defer reg.clearDiscoveryFailuresForTest();

    // Bare name (no `/`) and `@`-prefixed loader token refused before dlopen.
    try std.testing.expectError(qs.Error.PluginLoadFailed, reg.loadBackendPlugin("libquickmetal.dylib"));
    try std.testing.expectError(qs.Error.PluginLoadFailed, reg.loadBackendPlugin("@rpath/libquickmetal.dylib"));

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(std.testing.io, "fifo_dir");
    const root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer allocator.free(root);
    const scan_dir = try std.fmt.allocPrint(allocator, "{s}/fifo_dir", .{root});
    defer allocator.free(scan_dir);
    const fifo_lib = try std.fmt.allocPrint(allocator, "{s}/fifo_dir/libquickmetal{s}", .{ root, dylibSuffix() });
    defer allocator.free(fifo_lib);
    const fifo_z = try allocator.dupeSentinel(u8, fifo_lib, 0);
    defer allocator.free(fifo_z);

    const c_fn = struct {
        extern "c" fn mkfifo(path: [*:0]const u8, mode: std.c.mode_t) c_int;
        extern "c" fn usleep(usec: u32) c_int;
    };
    try std.testing.expectEqual(@as(c_int, 0), c_fn.mkfifo(fifo_z.ptr, 0o600));

    const WCtx = struct {
        path_z: [*:0]const u8,
        done: std.atomic.Value(bool) = .init(false),
        rescued: std.atomic.Value(bool) = .init(false),
    };
    var wctx: WCtx = .{ .path_z = fifo_z.ptr };
    const t = try std.Thread.spawn(.{}, struct {
        fn run(ctx: *WCtx) void {
            var i: usize = 0;
            while (i < 200) : (i += 1) {
                if (ctx.done.load(.acquire)) return;
                _ = c_fn.usleep(10_000);
            }
            if (ctx.done.load(.acquire)) return;
            ctx.rescued.store(true, .release);
            const fd = std.posix.openatZ(std.posix.AT.FDCWD, ctx.path_z, .{ .ACCMODE = .WRONLY, .NONBLOCK = true }, 0) catch return;
            _ = std.c.close(fd);
        }
    }.run, .{&wctx});

    try std.testing.expectError(qs.Error.PluginLoadFailed, reg.loadBackendPlugin(fifo_z));
    try std.testing.expectEqual(@as(usize, 0), reg.scanBackendDirForTest(scan_dir));
    try std.testing.expect(reg.discoveryFailureCount() > 0);

    wctx.done.store(true, .release);
    t.join();
    try std.testing.expect(!wctx.rescued.load(.acquire));
}

test "backend discovery: a plugin folder that cannot be read is a failure, a missing one is not" {
    const allocator = std.testing.allocator;
    const reg = qs.BackendRegistry;
    reg.clearDiscoveryFailuresForTest();
    defer reg.clearDiscoveryFailuresForTest();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(std.testing.io, "locked");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "file", .data = "" });
    const root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer allocator.free(root);

    const missing = try std.fmt.allocPrint(allocator, "{s}/missing", .{root});
    defer allocator.free(missing);
    try std.testing.expectEqual(@as(usize, 0), reg.scanBackendDirForTest(missing));
    try std.testing.expectEqual(@as(usize, 0), reg.discoveryFailureCount());

    const file = try std.fmt.allocPrint(allocator, "{s}/file", .{root});
    defer allocator.free(file);
    try std.testing.expectEqual(@as(usize, 0), reg.scanBackendDirForTest(file));
    try std.testing.expectEqual(@as(usize, 1), reg.discoveryFailureCount());
    try std.testing.expect(std.mem.indexOf(u8, reg.lastDiscoveryError(), file) != null);

    if (std.c.geteuid() == 0) return; // Root can read every folder.
    const locked = try std.fmt.allocPrintSentinel(allocator, "{s}/locked", .{root}, 0);
    defer allocator.free(locked);
    try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(locked.ptr, 0));
    defer _ = std.c.chmod(locked.ptr, 0o755);
    try std.testing.expectEqual(@as(usize, 0), reg.scanBackendDirForTest(locked));
    try std.testing.expectEqual(@as(usize, 2), reg.discoveryFailureCount());
    try std.testing.expect(std.mem.indexOf(u8, reg.lastDiscoveryError(), locked) != null);
}

test "PG-V3 (#531): Metal plugins load under versioned ABI-4; incomplete/bad-ABI/bad-size Metal plugins fail loudly with PluginAbiMismatch; CUDA unaffected" {
    const Probe = struct {
        fn expectImageRemainsMapped(path: [:0]const u8) !void {
            const still_mapped = dlopen(path.ptr, rtld_noload_mode);
            try std.testing.expect(still_mapped != null);
            try std.testing.expectEqual(@as(c_int, 0), dlclose(still_mapped.?));
        }
    };
    const allocator = std.testing.allocator;
    const reg = qs.BackendRegistry;
    reg.clearDiscoveryFailuresForTest();
    defer reg.clearDiscoveryFailuresForTest();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer allocator.free(root);

    // Incomplete Metal plugin named `libquickmetal.{dylib,so}` (missing mandatory slots) MUST fail
    // with `PluginAbiMismatch` naming the missing slot, and getVTable / defaultVTable /
    // Event.fromExternal / WrapCache.init / plugin_registry MUST fail loudly (never silent fallback).
    {
        try tmp.dir.createDirPath(std.testing.io, "pg3_metal_dir");
        const scan_dir = try std.fmt.allocPrint(allocator, "{s}/pg3_metal_dir", .{root});
        defer allocator.free(scan_dir);

        const metal_incomplete_src =
            \\#include "quicksilver_backend.h"
            \\static size_t dummy_err(char* buf, size_t cap) { if (buf && cap > 0) buf[0] = '\0'; return 0; }
            \\static const QsBackendVTable g_vt = {
            \\    .struct_size = sizeof(QsBackendVTable),
            \\    .kind = QS_BACKEND_METAL,
            \\    .name = "quickmetal_incomplete",
            \\    .version = "0.1.0",
            \\    .last_error = dummy_err,
            \\};
            \\
        ++ FAKE_COPYOUT_INIT;

        const out_rel = try std.fmt.allocPrint(allocator, "pg3_metal_dir/libquickmetal{s}", .{dylibSuffix()});
        defer allocator.free(out_rel);
        const metal_path = try compileSharedCWithFilename(allocator, &tmp, root, "pg3_metal_incomplete.c", out_rel, metal_incomplete_src);
        defer allocator.free(metal_path);

        try std.testing.expectEqual(@as(usize, 0), reg.scanBackendDirForTest(scan_dir));
        try std.testing.expectEqual(@as(usize, 1), reg.discoveryFailureCount());
        try std.testing.expect(reg.hasLoadFailure(.metal));
        try std.testing.expectEqual(@as(?qs.Error, qs.Error.PluginAbiMismatch), reg.loadFailureError(.metal));
        const disc_diag = reg.lastDiscoveryError();
        try std.testing.expect(std.mem.indexOf(u8, disc_diag, "missing mandatory slot") != null);
        try std.testing.expect(std.mem.indexOf(u8, disc_diag, "quickmetal_incomplete") != null);

        try std.testing.expectError(qs.Error.PluginAbiMismatch, reg.loadBackendPlugin(metal_path));
        try std.testing.expect(std.mem.indexOf(u8, reg.lastLoadError(), "missing mandatory slot") != null);
        // Process-lifetime invariant: post-init validation failure must not dlclose the image.
        try Probe.expectImageRemainsMapped(metal_path);

        // Fail-closed check: getVTable / defaultVTable / Event.fromExternal / Context.init / plugin_registry fail loudly.
        try std.testing.expectError(qs.Error.PluginAbiMismatch, qs.backend.getVTable(.metal));
        try std.testing.expectError(qs.Error.PluginAbiMismatch, qs.backend.getVTableChecked(.metal));
        if (@import("builtin").os.tag == .macos) {
            try std.testing.expectError(qs.Error.PluginAbiMismatch, qs.backend.defaultVTable());
            try std.testing.expectError(qs.Error.PluginAbiMismatch, qs.backend.defaultVTableChecked());
            try std.testing.expectError(qs.Error.PluginAbiMismatch, qs.Event.fromExternal(0x1234));
            try std.testing.expectError(qs.Error.PluginAbiMismatch, qs.Context.init(allocator));
            const pr = try ext.Registry.create(allocator);
            defer {
                pr.shutdown() catch {};
                pr.deinit();
            }
            try std.testing.expectError(qs.Error.PluginAbiMismatch, pr.invokeTensors("pg3_probe_op", null, null, null, null, &.{}, &.{}, null));
        }
        reg.clearDiscoveryFailuresForTest();
    }

    // Metal plugins with wrong ABI, wrong struct_size, or non-zero init_rc return `PluginAbiMismatch`
    // with rich diagnostics naming the plugin, version, ABI, and sizes.
    {
        const metal_bad_abi_src =
            \\#include "quicksilver_backend.h"
            \\static size_t dummy_err(char* buf, size_t cap) { if (buf && cap > 0) buf[0] = '\0'; return 0; }
            \\static const QsBackendVTable g_vt = {
            \\    .struct_size = sizeof(QsBackendVTable),
            \\    .kind = QS_BACKEND_METAL,
            \\    .name = "metal_wrong_abi",
            \\    .version = "0.1.0",
            \\    .last_error = dummy_err,
            \\};
            \\int qs_backend_plugin_init_v3(QsBackendVTable* out_vt, uint32_t out_cap, uint32_t* out_written, uint32_t* out_abi) {
            \\    if (!out_vt || !out_written || !out_abi || out_cap < sizeof(QsBackendVTable)) return -1;
            \\    *out_vt = g_vt;
            \\    *out_written = sizeof(QsBackendVTable);
            \\    *out_abi = 99;
            \\    return 0;
            \\}
        ;
        try tmp.dir.createDirPath(std.testing.io, "pg3_bad_abi_dir");
        const bad_abi_out = try std.fmt.allocPrint(allocator, "pg3_bad_abi_dir/libquickmetal{s}", .{dylibSuffix()});
        defer allocator.free(bad_abi_out);
        const metal_bad_abi_path = try compileSharedCWithFilename(allocator, &tmp, root, "opaque_metal_bad_abi.c", bad_abi_out, metal_bad_abi_src);
        defer allocator.free(metal_bad_abi_path);
        try std.testing.expectError(qs.Error.PluginAbiMismatch, reg.loadBackendPluginRecorded(metal_bad_abi_path));
        try std.testing.expectEqual(@as(?qs.Error, qs.Error.PluginAbiMismatch), reg.loadFailureError(.metal));
        try Probe.expectImageRemainsMapped(metal_bad_abi_path);
        reg.clearDiscoveryFailuresForTest();

        const metal_bad_size_src =
            \\#include "quicksilver_backend.h"
            \\static size_t dummy_err(char* buf, size_t cap) { if (buf && cap > 0) buf[0] = '\0'; return 0; }
            \\static const QsBackendVTable g_vt = {
            \\    .struct_size = (uint32_t)(sizeof(QsBackendVTable) - 8),
            \\    .kind = QS_BACKEND_METAL,
            \\    .name = "metal_wrong_size",
            \\    .version = "0.1.0",
            \\    .last_error = dummy_err,
            \\};
            \\
        ++ FAKE_COPYOUT_INIT;
        try tmp.dir.createDirPath(std.testing.io, "opaque_metal_bad_size");
        const bad_size_out = try std.fmt.allocPrint(allocator, "opaque_metal_bad_size/libquickmetal{s}", .{dylibSuffix()});
        defer allocator.free(bad_size_out);
        const metal_bad_size_path = try compileSharedCWithFilename(allocator, &tmp, root, "opaque_metal_bad_size.c", bad_size_out, metal_bad_size_src);
        defer allocator.free(metal_bad_size_path);
        try std.testing.expectError(qs.Error.PluginAbiMismatch, reg.loadBackendPluginRecorded(metal_bad_size_path));
        try std.testing.expectEqual(@as(?qs.Error, qs.Error.PluginAbiMismatch), reg.loadFailureError(.metal));
        try Probe.expectImageRemainsMapped(metal_bad_size_path);
        reg.clearDiscoveryFailuresForTest();

        const metal_bad_rc_src =
            \\#include "quicksilver_backend.h"
            \\static size_t dummy_err(char* buf, size_t cap) { if (buf && cap > 0) buf[0] = '\0'; return 0; }
            \\static const QsBackendVTable g_vt = {
            \\    .struct_size = sizeof(QsBackendVTable),
            \\    .kind = QS_BACKEND_METAL,
            \\    .name = "metal_bad_rc",
            \\    .version = "0.1.0",
            \\    .last_error = dummy_err,
            \\};
            \\int qs_backend_plugin_init_v3(QsBackendVTable* out_vt, uint32_t out_cap, uint32_t* out_written, uint32_t* out_abi) {
            \\    (void)out_vt; (void)out_cap; (void)out_written;
            \\    if (out_abi) *out_abi = QS_BACKEND_ABI_VERSION;
            \\    return -1;
            \\}
        ;
        try tmp.dir.createDirPath(std.testing.io, "pg3_bad_rc_dir");
        const bad_rc_out = try std.fmt.allocPrint(allocator, "pg3_bad_rc_dir/libquickmetal{s}", .{dylibSuffix()});
        defer allocator.free(bad_rc_out);
        const metal_bad_rc_path = try compileSharedCWithFilename(allocator, &tmp, root, "opaque_metal_bad_rc.c", bad_rc_out, metal_bad_rc_src);
        defer allocator.free(metal_bad_rc_path);
        try std.testing.expectError(qs.Error.PluginAbiMismatch, reg.loadBackendPluginRecorded(metal_bad_rc_path));
        try std.testing.expectEqual(@as(?qs.Error, qs.Error.PluginAbiMismatch), reg.loadFailureError(.metal));
        try Probe.expectImageRemainsMapped(metal_bad_rc_path);
        reg.clearDiscoveryFailuresForTest();
    }

    // T0c: ABI version mismatch and struct_size mismatch diagnostics name path, plugin name,
    // version, reported ABI, host ABI, and both struct sizes.
    {
        const bad_abi_src =
            \\#include "quicksilver_backend.h"
            \\static size_t dummy_err(char* buf, size_t cap) { if (buf && cap > 0) buf[0] = '\0'; return 0; }
            \\static const QsBackendVTable g_vt = {
            \\    .struct_size = sizeof(QsBackendVTable),
            \\    .kind = QS_BACKEND_CUDA,
            \\    .name = "wrong_abi_plugin",
            \\    .version = "1.2.3",
            \\    .last_error = dummy_err,
            \\};
            \\int qs_backend_plugin_init_v3(QsBackendVTable* out_vt, uint32_t out_cap, uint32_t* out_written, uint32_t* out_abi) {
            \\    if (!out_vt || !out_written || !out_abi || out_cap < sizeof(QsBackendVTable)) return -1;
            \\    *out_vt = g_vt;
            \\    *out_written = sizeof(QsBackendVTable);
            \\    *out_abi = 99;
            \\    return 0;
            \\}
        ;
        try tmp.dir.createDirPath(std.testing.io, "pg0_bad_abi");
        const bad_abi_rel = try std.fmt.allocPrint(allocator, "pg0_bad_abi/libquickcuda{s}", .{dylibSuffix()});
        defer allocator.free(bad_abi_rel);
        const bad_abi_path = try compileSharedCWithFilename(allocator, &tmp, root, "pg0_bad_abi.c", bad_abi_rel, bad_abi_src);
        defer allocator.free(bad_abi_path);

        const cuda_loaded_before = reg.isDynamicallyLoaded(.cuda);
        try std.testing.expectError(qs.Error.PluginAbiMismatch, reg.loadBackendPluginRecorded(bad_abi_path));
        const diag = reg.lastDiscoveryError();
        // Pre-ABI mismatch checks abi_ver in the host-owned copy without fabricating plugin_size=0.
        try std.testing.expect(std.mem.indexOf(u8, diag, "plugin_abi=99") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag, "host_abi=8") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag, "plugin_size=") == null);
        try std.testing.expect(std.mem.indexOf(u8, diag, "host_size=") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag, "pg0_bad_abi") != null);
        try std.testing.expectEqual(cuda_loaded_before, reg.isDynamicallyLoaded(.cuda));
        if (reg.loadedBackendName(.cuda)) |nm| try std.testing.expect(!std.mem.eql(u8, nm, "wrong_abi_plugin"));
        reg.clearDiscoveryFailuresForTest();

        // Explicit older ABI-3 plugin reporting the full current struct_size must be refused on ABI 5
        // with a clear PluginAbiMismatch diagnostic rather than running without written_slots reflection (#1082).
        const abi3_src =
            \\#include "quicksilver_backend.h"
            \\static size_t dummy_err(char* buf, size_t cap) { if (buf && cap > 0) buf[0] = '\0'; return 0; }
            \\static const QsBackendVTable g_vt = {
            \\    .struct_size = sizeof(QsBackendVTable),
            \\    .kind = QS_BACKEND_CUDA,
            \\    .name = "legacy_abi3_plugin",
            \\    .version = "3.0.0",
            \\    .last_error = dummy_err,
            \\};
            \\int qs_backend_plugin_init_v3(QsBackendVTable* out_vt, uint32_t out_cap, uint32_t* out_written, uint32_t* out_abi) {
            \\    if (!out_vt || !out_written || !out_abi || out_cap < sizeof(QsBackendVTable)) return -1;
            \\    *out_vt = g_vt;
            \\    *out_written = sizeof(QsBackendVTable);
            \\    *out_abi = 3;
            \\    return 0;
            \\}
        ;
        try tmp.dir.createDirPath(std.testing.io, "pg_v1_legacy_abi3");
        const abi3_rel = try std.fmt.allocPrint(allocator, "pg_v1_legacy_abi3/libquickcuda{s}", .{dylibSuffix()});
        defer allocator.free(abi3_rel);
        const abi3_path = try compileSharedCWithFilename(allocator, &tmp, root, "pg_v1_legacy_abi3.c", abi3_rel, abi3_src);
        defer allocator.free(abi3_path);

        try std.testing.expectError(qs.Error.PluginAbiMismatch, reg.loadBackendPluginRecorded(abi3_path));
        const abi3_diag = reg.lastDiscoveryError();
        try std.testing.expect(std.mem.indexOf(u8, abi3_diag, "plugin_abi=3") != null);
        try std.testing.expect(std.mem.indexOf(u8, abi3_diag, "host_abi=8") != null);
        try std.testing.expect(std.mem.indexOf(u8, abi3_diag, "pg_v1_legacy_abi3") != null);
        try std.testing.expectEqual(cuda_loaded_before, reg.isDynamicallyLoaded(.cuda));
        if (reg.loadedBackendName(.cuda)) |nm| try std.testing.expect(!std.mem.eql(u8, nm, "legacy_abi3_plugin"));
        reg.clearDiscoveryFailuresForTest();

        const bad_size_src =
            \\#include "quicksilver_backend.h"
            \\static size_t dummy_err(char* buf, size_t cap) { if (buf && cap > 0) buf[0] = '\0'; return 0; }
            \\static const QsBackendVTable g_vt = {
            \\    .struct_size = (uint32_t)(sizeof(QsBackendVTable) - 8),
            \\    .kind = QS_BACKEND_CUDA,
            \\    .name = "wrong_size_plugin",
            \\    .version = "2.3.4",
            \\    .last_error = dummy_err,
            \\};
            \\
        ++ FAKE_COPYOUT_INIT;
        try tmp.dir.createDirPath(std.testing.io, "pg0_bad_size");
        const bad_size_rel = try std.fmt.allocPrint(allocator, "pg0_bad_size/libquickcuda{s}", .{dylibSuffix()});
        defer allocator.free(bad_size_rel);
        const bad_size_path = try compileSharedCWithFilename(allocator, &tmp, root, "pg0_bad_size.c", bad_size_rel, bad_size_src);
        defer allocator.free(bad_size_path);

        try std.testing.expectError(qs.Error.PluginAbiMismatch, reg.loadBackendPluginRecorded(bad_size_path));
        const sdiag = reg.lastDiscoveryError();
        try std.testing.expect(std.mem.indexOf(u8, sdiag, "plugin_size=") != null);
        try std.testing.expect(std.mem.indexOf(u8, sdiag, "host_size=") != null);
        try std.testing.expect(std.mem.indexOf(u8, sdiag, "pg0_bad_size") != null);
        reg.clearDiscoveryFailuresForTest();
    }

    // T0e: ABI-3 CUDA plugin with all mandatory core slots loads cleanly (or AlreadyLoaded if
    // an earlier test in this process already loaded a CUDA plugin — never PluginAbiMismatch).
    {
        try tmp.dir.createDirPath(std.testing.io, "pg0_cuda_dir");
        const cuda_dir = try std.fmt.allocPrint(allocator, "{s}/pg0_cuda_dir", .{root});
        defer allocator.free(cuda_dir);
        const cuda_src =
            \\#include "quicksilver_backend.h"
            \\
        ++ FAKE_CORE_C_DEFS ++
            \\static const QsBackendVTable g_vt = {
            \\    .struct_size = sizeof(QsBackendVTable),
            \\    .kind = QS_BACKEND_CUDA,
            \\    .name = "fake_cuda_pg0",
            \\    .version = "0.1.0",
            \\
        ++ FAKE_CORE_C_FIELDS ++
            \\};
            \\
        ++ FAKE_COPYOUT_INIT;
        const cuda_rel = try std.fmt.allocPrint(allocator, "pg0_cuda_dir/libquickcuda{s}", .{dylibSuffix()});
        defer allocator.free(cuda_rel);
        const cuda_path = try compileSharedCWithFilename(allocator, &tmp, root, "pg0_cuda.c", cuda_rel, cuda_src);
        defer allocator.free(cuda_path);

        if (!reg.isDynamicallyLoaded(.cuda)) {
            try std.testing.expectEqual(@as(usize, 1), reg.scanBackendDirForTest(cuda_dir));
            try std.testing.expect(reg.isDynamicallyLoaded(.cuda));
        } else {
            try std.testing.expectError(qs.Error.AlreadyLoaded, reg.loadBackendPlugin(cuda_path));
        }
        try std.testing.expect(!reg.hasLoadFailure(.cuda));
    }
}

test "PG-V1 T2 (#531): missing mandatory C slot refused with PluginAbiMismatch naming exact slot" {
    const allocator = std.testing.allocator;
    const reg = qs.BackendRegistry;
    reg.clearDiscoveryFailuresForTest();
    defer reg.clearDiscoveryFailuresForTest();

    // T2a: Metal-kind vtable missing `residency_add` (or any of the 8 Metal-required slots)
    // is refused by `validatePluginVTable` with `PluginAbiMismatch` naming the exact slot.
    if (comptime builtin.os.tag == .macos) {
        var metal_c = plugin_export.exportZigVTable(&qs.backend.metal.vtable, "0.2.0");
        try std.testing.expectEqual(qs.BackendKind.metal, try reg.validatePluginVTable(&metal_c, .metal, null));

        metal_c.residency_add = null;
        var diag_buf: [reg.MAX_DISCOVERY_DIAG_BYTES]u8 = @splat(0);
        try std.testing.expectError(qs.Error.PluginAbiMismatch, reg.validatePluginVTable(&metal_c, .metal, &diag_buf));
        const diag = std.mem.sliceTo(&diag_buf, 0);
        try std.testing.expect(std.mem.indexOf(u8, diag, "residency_add") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag, "quickmetal") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag, "0.2.0") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag, "metal") != null);

        // ABI-3 Metal plugin missing `kernel_compile_fc` is refused at load naming `kernel_compile_fc`.
        var metal_no_fc = plugin_export.exportZigVTable(&qs.backend.metal.vtable, "0.2.0");
        metal_no_fc.kernel_compile_fc = null;
        diag_buf = @splat(0);
        try std.testing.expectError(qs.Error.PluginAbiMismatch, reg.validatePluginVTable(&metal_no_fc, .metal, &diag_buf));
        try std.testing.expect(std.mem.indexOf(u8, std.mem.sliceTo(&diag_buf, 0), "kernel_compile_fc") != null);
    }

    // T2b: Real compiled C CUDA plugin at ABI 3 with one mandatory core slot (`cmd_begin`)
    // left NULL is refused by `loadBackendPlugin` with `PluginAbiMismatch` naming `cmd_begin`.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer allocator.free(root);

    const missing_slot_src =
        \\#include "quicksilver_backend.h"
        \\
    ++ FAKE_CORE_C_DEFS ++
        \\static const QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_CUDA,
        \\    .name = "cuda_missing_cmd_begin",
        \\    .version = "0.3.0",
        \\    .device_init_default = s_dev_init,
        \\    .device_release = s_rel,
        \\    .stream_create = s_out1,
        \\    .stream_release = s_rel,
        \\    .buffer_alloc = s_buf_alloc,
        \\    .buffer_wrap_host_nocopy = s_buf_wrap,
        \\    .buffer_retain = s_buf_ret,
        \\    .buffer_release = s_rel,
        \\    .copy_h2d = s_h2d,
        \\    .copy_d2h = s_d2h,
        \\    .kernel_compile = s_kcomp,
        \\    .kernel_release = s_rel,
        \\    .event_create = s_out1,
        \\    .event_release = s_rel,
        \\    .event_value = s_ev_val,
        \\    .event_signal_cpu = s_ev_sig,
        \\    .cmd_begin = NULL,
        \\    .cmd_wait_event = s_cmd_ev,
        \\    .cmd_signal_event = s_cmd_ev,
        \\    .cmd_begin_compute = s_out1,
        \\    .enc_set_kernel = s_enc_k,
        \\    .enc_set_buffer = s_enc_b,
        \\    .enc_set_bytes = s_enc_by,
        \\    .enc_set_shared_mem = s_enc_sm,
        \\    .enc_barrier = s_rel,
        \\    .enc_launch_blocks = s_enc_l,
        \\    .enc_launch_threads = s_enc_l,
        \\    .enc_end = s_rel,
        \\    .cmd_add_completed_handler = s_cmd_add_handler,
        \\    .cmd_commit_async = s_cmd_commit,
        \\    .cmd_wait = s_cmd_wait,
        \\    .cmd_commit_and_wait = s_cmd_wait,
        \\    .cmd_release = s_rel,
        \\    .last_error = dummy_err,
        \\};
        \\
    ++ FAKE_COPYOUT_INIT;
    try tmp.dir.createDirPath(std.testing.io, "pgv1_t2_missing_slot");
    const missing_rel = try std.fmt.allocPrint(allocator, "pgv1_t2_missing_slot/libquickcuda{s}", .{dylibSuffix()});
    defer allocator.free(missing_rel);
    const missing_path = try compileSharedCWithFilename(allocator, &tmp, root, "pgv1_t2_missing_slot.c", missing_rel, missing_slot_src);
    defer allocator.free(missing_path);

    try std.testing.expectError(qs.Error.PluginAbiMismatch, reg.loadBackendPlugin(missing_path));
    const ldiag = reg.lastLoadError();
    try std.testing.expect(std.mem.indexOf(u8, ldiag, "cmd_begin") != null);
    try std.testing.expect(std.mem.indexOf(u8, ldiag, "cuda_missing_cmd_begin") != null);
    try std.testing.expect(std.mem.indexOf(u8, ldiag, "0.3.0") != null);
    try std.testing.expect(std.mem.indexOf(u8, ldiag, "pgv1_t2_missing_slot") != null);

    // T2c (Residency rev 2.7 D3): Real compiled C CUDA plugin at ABI 3 with ONLY
    // `cmd_add_completed_handler` left NULL is refused by `loadBackendPlugin` with
    // `PluginAbiMismatch` naming `cmd_add_completed_handler`.
    const hookless_src =
        \\#include "quicksilver_backend.h"
        \\
    ++ FAKE_CORE_C_DEFS ++
        \\static const QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_CUDA,
        \\    .name = "cuda_missing_hook",
        \\    .version = "0.3.1",
        \\    .device_init_default = s_dev_init,
        \\    .device_release = s_rel,
        \\    .stream_create = s_out1,
        \\    .stream_release = s_rel,
        \\    .buffer_alloc = s_buf_alloc,
        \\    .buffer_wrap_host_nocopy = s_buf_wrap,
        \\    .buffer_retain = s_buf_ret,
        \\    .buffer_release = s_rel,
        \\    .copy_h2d = s_h2d,
        \\    .copy_d2h = s_d2h,
        \\    .kernel_compile = s_kcomp,
        \\    .kernel_release = s_rel,
        \\    .event_create = s_out1,
        \\    .event_release = s_rel,
        \\    .event_value = s_ev_val,
        \\    .event_signal_cpu = s_ev_sig,
        \\    .cmd_begin = s_cmd_begin,
        \\    .cmd_wait_event = s_cmd_ev,
        \\    .cmd_signal_event = s_cmd_ev,
        \\    .cmd_begin_compute = s_out1,
        \\    .enc_set_kernel = s_enc_k,
        \\    .enc_set_buffer = s_enc_b,
        \\    .enc_set_bytes = s_enc_by,
        \\    .enc_set_shared_mem = s_enc_sm,
        \\    .enc_barrier = s_rel,
        \\    .enc_launch_blocks = s_enc_l,
        \\    .enc_launch_threads = s_enc_l,
        \\    .enc_end = s_rel,
        \\    .cmd_add_completed_handler = NULL,
        \\    .cmd_commit_async = s_cmd_commit,
        \\    .cmd_wait = s_cmd_wait,
        \\    .cmd_commit_and_wait = s_cmd_wait,
        \\    .cmd_release = s_rel,
        \\    .last_error = dummy_err,
        \\};
        \\
    ++ FAKE_COPYOUT_INIT;
    try tmp.dir.createDirPath(std.testing.io, "pgv1_t2_hookless");
    const hookless_rel = try std.fmt.allocPrint(allocator, "pgv1_t2_hookless/libquickcuda{s}", .{dylibSuffix()});
    defer allocator.free(hookless_rel);
    const hookless_path = try compileSharedCWithFilename(allocator, &tmp, root, "pgv1_t2_hookless.c", hookless_rel, hookless_src);
    defer allocator.free(hookless_path);

    try std.testing.expectError(qs.Error.PluginAbiMismatch, reg.loadBackendPlugin(hookless_path));
    const hdiag = reg.lastLoadError();
    try std.testing.expect(std.mem.indexOf(u8, hdiag, "cmd_add_completed_handler") != null);
    try std.testing.expect(std.mem.indexOf(u8, hdiag, "cuda_missing_hook") != null);
    try std.testing.expect(std.mem.indexOf(u8, hdiag, "0.3.1") != null);
    try std.testing.expect(std.mem.indexOf(u8, hdiag, "pgv1_t2_hookless") != null);
}

test "P0a (#481 TSan): concurrent CommandBuffer completions/retirements while sibling thread encodes lock-free" {
    const FakeVTable = struct {
        const Pending = struct {
            cb_fn: qs.backend.CmdCompletedFn = undefined,
            ctx: ?*anyopaque = null,
        };
        const FakeCb = struct {
            cb_fn: ?qs.backend.CmdCompletedFn = null,
            ctx: ?*anyopaque = null,
        };
        var fake_enc: u8 = 0;
        var mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
        var cv: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER;
        var stop_flag: bool = false;
        var queue: [1024]Pending = undefined;
        var head: usize = 0;
        var tail: usize = 0;

        fn reset() void {
            mu = std.c.PTHREAD_MUTEX_INITIALIZER;
            cv = std.c.PTHREAD_COND_INITIALIZER;
            stop_flag = false;
            head = 0;
            tail = 0;
        }

        fn workerMain() void {
            while (true) {
                var item: ?Pending = null;
                {
                    _ = std.c.pthread_mutex_lock(&mu);
                    defer _ = std.c.pthread_mutex_unlock(&mu);
                    while (head == tail and !stop_flag) {
                        _ = std.c.pthread_cond_wait(&cv, &mu);
                    }
                    if (head < tail) {
                        item = queue[head % queue.len];
                        head += 1;
                    } else if (stop_flag) {
                        return;
                    }
                }
                if (item) |it| {
                    it.cb_fn(it.ctx, 0);
                }
            }
        }

        fn cmdBegin(_: *anyopaque, _: bool) qs.Error!*anyopaque {
            const cb = std.heap.c_allocator.create(FakeCb) catch return qs.Error.OutOfMemory;
            cb.* = .{};
            return @ptrCast(cb);
        }
        fn cmdBeginCompute(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrCast(&fake_enc);
        }
        fn cmdAddCompletedHandler(raw: *anyopaque, cb_fn: qs.backend.CmdCompletedFn, ctx: ?*anyopaque) qs.Error!void {
            const cb: *FakeCb = @ptrCast(@alignCast(raw));
            cb.cb_fn = cb_fn;
            cb.ctx = ctx;
        }
        fn cmdCommitAsync(raw: *anyopaque) qs.Error!void {
            const cb: *FakeCb = @ptrCast(@alignCast(raw));
            if (cb.cb_fn) |f| {
                const c = cb.ctx;
                cb.cb_fn = null;
                _ = std.c.pthread_mutex_lock(&mu);
                queue[tail % queue.len] = .{ .cb_fn = f, .ctx = c };
                tail += 1;
                _ = std.c.pthread_cond_signal(&cv);
                _ = std.c.pthread_mutex_unlock(&mu);
            }
        }
        fn cmdWait(raw: *anyopaque, _: u64) qs.Error!qs.GpuTiming {
            const cb: *FakeCb = @ptrCast(@alignCast(raw));
            std.heap.c_allocator.destroy(cb);
            return .{};
        }
        fn cmdRelease(raw: *anyopaque) void {
            const cb: *FakeCb = @ptrCast(@alignCast(raw));
            std.heap.c_allocator.destroy(cb);
        }
        fn encSetPso(_: *anyopaque, _: *anyopaque) void {}
        fn encSetBuffer(_: *anyopaque, _: *anyopaque, _: usize, _: u32) void {}
        fn encSetBytes(_: *anyopaque, _: *const anyopaque, _: usize, _: u32) void {}
        fn encSetSharedMem(_: *anyopaque, _: usize, _: u32) void {}
        fn encBarrier(_: *anyopaque) void {}
        fn encDispatchTG(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
        fn encDispatchT(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
        fn encEnd(_: *anyopaque) void {}
    };

    FakeVTable.reset();
    const comp_thread = try std.Thread.spawn(.{}, FakeVTable.workerMain, .{});
    defer {
        _ = std.c.pthread_mutex_lock(&FakeVTable.mu);
        FakeVTable.stop_flag = true;
        _ = std.c.pthread_cond_broadcast(&FakeVTable.cv);
        _ = std.c.pthread_mutex_unlock(&FakeVTable.mu);
        comp_thread.join();
    }

    var vt = qs.backend.metal.vtable;
    vt.cmdBegin = FakeVTable.cmdBegin;
    vt.cmdBeginCompute = FakeVTable.cmdBeginCompute;
    vt.cmdAddCompletedHandler = FakeVTable.cmdAddCompletedHandler;
    vt.cmdCommitAsync = FakeVTable.cmdCommitAsync;
    vt.cmdWait = FakeVTable.cmdWait;
    vt.cmdRelease = FakeVTable.cmdRelease;
    var enc_vt = RawEncVt.unwrap(vt._raw_enc_vt).*;
    enc_vt.encSetKernel = FakeVTable.encSetPso;
    enc_vt.encSetBuffer = FakeVTable.encSetBuffer;
    enc_vt.encSetBytes = FakeVTable.encSetBytes;
    enc_vt.encSetSharedMem = FakeVTable.encSetSharedMem;
    enc_vt.encBarrier = FakeVTable.encBarrier;
    enc_vt.encLaunchBlocks = FakeVTable.encDispatchTG;
    enc_vt.encLaunchThreads = FakeVTable.encDispatchT;
    enc_vt.encEnd = FakeVTable.encEnd;
    vt._raw_enc_vt = enc_vt.erase();

    // Initialize Device on the main thread via Device.initForTest BEFORE spawning worker threads.
    const DevMock = struct {
        var fake_dev: u8 = 0;
        fn devInit(_: qs.backend.BackendConfig, _: *qs.DeviceInfo) qs.Error!*anyopaque {
            return @ptrCast(&fake_dev);
        }
        fn devRel(_: *anyopaque) void {}
    };
    vt.deviceInitDefault = DevMock.devInit;
    vt.deviceRelease = DevMock.devRel;
    var tprof: qs.quickdevice.DeviceProfile = .{};
    defer tprof.deinit(std.testing.allocator);
    try tprof.setField(std.testing.allocator, .page_size, 16384, .host);
    try tprof.setField(std.testing.allocator, .max_buffer_bytes, 64 * 1024 * 1024, .host);
    try tprof.setField(std.testing.allocator, .recommended_working_set_bytes, 128 * 1024 * 1024, .host);
    const tfacts = try qs.device_facts.initForTest(&tprof);
    defer qs.device_facts.deinitForTest(tfacts);
    var init_dev = try qs.Device.initForTest(&vt, tfacts);
    defer init_dev.deinit();
    var pso_raw: u8 = 0;
    var buf_raw: u8 = 0;
    var stream_raw: u8 = 0;
    const pso: qs.Pipeline = .{ .vt = &vt, .raw = @ptrCast(&pso_raw), .max_tg_threads = 256, .simd_width = 32, .static_tg_memory_bytes = null, .math_mode = .fast };
    const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrCast(&stream_raw) };

    const Worker = struct {
        fn noopDrop(_: *qs.Hold) void {}

        fn run(s: qs.Stream, p: qs.Pipeline, b: *anyopaque) void {
            const tt = qs.op_contract.mintTestTicket();
            var h = qs.Hold.init(noopDrop, qs.lifecycle.hold.fallbackContext());
            defer {
                h.waitForReuse() catch unreachable;
                h.release();
            }
            for (0..128) |_| {
                var cb = qs.CommandBuffer.begin(s, false) catch unreachable;
                var enc = cb.beginCompute() catch unreachable;
                enc.bindPipeline(tt, p) catch unreachable;
                for (0..8) |slot| {
                    enc.setBufferHeld(b, &h, 0, @intCast(slot)) catch unreachable;
                }
                enc.setThreadgroupMemory(4096, 0) catch unreachable;
                enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 }) catch unreachable;
                enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 }) catch unreachable;
                enc.end();
                cb.commitAsync() catch unreachable;
                _ = cb.wait() catch unreachable;
            }
        }
    };

    var threads: [4]std.Thread = undefined;
    for (&threads) |*t| {
        t.* = try std.Thread.spawn(.{}, Worker.run, .{ stream, pso, @as(*anyopaque, @ptrCast(&buf_raw)) });
    }
    for (&threads) |*t| t.join();
}

test "P0a TSan: real Metal CBs + 1 ms residency timer (skips without Metal/residency)" {
    // Real library-thread TSan check: drive REAL Metal command buffers +
    // makeBufferResident while a 1 ms residency refresh timer ACTUALLY FIRES.
    // In Debug builds on macOS, test probes MUST be wired by `quicksilverModules`
    // (never silently downgraded to SkipZigTest).
    if (builtin.os.tag == .macos and builtin.mode == .debug) {
        try std.testing.expect(qs.backend.metal.eagerImpHitsForTest() != null);
    }
    var dev = qs.Device.initBackend(.metal) catch |err| switch (err) {
        qs.Error.InvalidEnvValue => return err,
        else => return error.SkipZigTest,
    };
    defer dev.deinit();

    qs.backend.metal.setResidencyRefreshMsOverrideForTest(1);
    defer qs.backend.metal.setResidencyRefreshMsOverrideForTest(null);

    var real_stream = try dev.createStream();
    defer real_stream.deinit();
    if (qs.backend.metal.residencyStatsForTest(real_stream.raw) == null) return error.SkipZigTest;

    const hc = try qs.HoldContext.createForQueue(
        real_stream.raw,
        real_stream.vt.residencyAdd,
        real_stream.vt.residencyRemove,
        real_stream.vt.residencyCommit,
        try dev.ledger(),
    );
    defer hc.destroy();

    var buf = try qs.Buffer.allocWithHoldContext(dev, 4096, hc);
    defer buf.deinit();

    // Mark `buf` resident WITHOUT committing, then wait until the 1 ms refresh timer fires
    // at least 3 times. Timer MUST NOT commit and MUST NOT clear `dirty`!
    try std.testing.expect(buf.wire());
    var wait_iters: usize = 0;
    while (wait_iters < 500) : (wait_iters += 1) {
        const st = qs.backend.metal.residencyStatsForTest(real_stream.raw).?;
        if (st.timer_fires >= 3) break;
        _ = usleep(1000);
    }
    const before_cb = qs.backend.metal.residencyStatsForTest(real_stream.raw).?;
    try std.testing.expect(before_cb.timer_fires >= 3);
    try std.testing.expectEqual(@as(u64, 0), before_cb.commits);
    try std.testing.expect(before_cb.dirty);

    // Trigger real Metal CB commits (flushing dirty residency while the 1 ms timer trylocks).
    var loop_bufs: [8]qs.Buffer = undefined;
    var n_alloc: usize = 0;
    defer for (loop_bufs[0..n_alloc]) |*lb| lb.deinit();
    for (&loop_bufs) |*lb| {
        lb.* = try qs.Buffer.allocWithHoldContext(dev, 4096, hc);
        n_alloc += 1;
        try std.testing.expect(lb.wire());
        var rcb = try qs.CommandBuffer.beginWithHoldContext(real_stream, false, hc);
        var renc = try rcb.beginCompute();
        renc.end();
        _ = try rcb.commitAndWait();
    }

    const after_cb = qs.backend.metal.residencyStatsForTest(real_stream.raw).?;
    try std.testing.expectEqual(@as(u64, 8), after_cb.commits);
    try std.testing.expect(!after_cb.dirty);
}

test "kernel_groups TSan: concurrent DispatchTable reader leases race shutdown() cleanly" {
    const alloc = std.testing.allocator;
    const kg = qs.kernel_groups;
    const reg = try ext.Registry.create(alloc);
    defer reg.deinit();

    try reg.registerKernel(.{
        .op_id = "qwen4.tsan_op",
        .contract_version = .{ .major = 1, .minor = 0 },
        .backend = .metal,
        .group_name = "qwen4",
        .entry = .{
            .name = "apple-metal",
            .target = .{ .vendor = .apple, .endpoint = "metal" },
        },
        .kind = .dispatchable,
        .bundle = .{
            .fn_name_z = "tsan_op_k",
            .msl_source = "kernel void tsan_op_k() {}",
            .math_mode = .fast,
        },
        .capabilities = .{
            .dtypes = qs.op_contract.DTypeSet.any,
            .math_orders_mask = 0xFF,
            .weight_formats_mask = 0,
            .state_modes_mask = 0xFF,
        },
    });
    try reg.freeze();

    const Shared = struct {
        reg: *ext.Registry,
        stop: std.atomic.Value(bool) = .init(false),
        ready_leases: std.atomic.Value(u32) = .init(0),
        release_initial: std.atomic.Value(bool) = .init(false),
        table_closed: std.atomic.Value(bool) = .init(false),
        resolved_ok: std.atomic.Value(u64) = .init(0),
        saw_closed: std.atomic.Value(u64) = .init(0),
    };
    var shared: Shared = .{ .reg = reg };

    const Worker = struct {
        fn run(s: *Shared) void {
            const prof: kg.devmatch.MatchProfile = .{
                .vendor = .apple,
                .endpoint = "metal",
            };
            const reqs = [_]kg.OpRequirement{
                .{ .op_id = "qwen4.tsan_op", .min_contract = .{ .major = 1, .minor = 0 }, .backend = .metal },
            };
            // Barrier 1: hold one initial live lease across the shutdown() Busy check.
            const init_table = s.reg.resolveDispatchTable(std.heap.c_allocator, .{
                .device = &prof,
                .explicit_endpoint = null,
                .requirements = &reqs,
                .kernel_pins = &.{},
            }) catch @panic("initial resolveDispatchTable failed before shutdown");
            _ = s.ready_leases.fetchAdd(1, .acq_rel);
            while (!s.release_initial.load(.acquire)) {
                std.Thread.yield() catch {};
            }
            const k0 = init_table.get(0) catch @panic("unexpected get failure on initial lease");
            if (!std.mem.eql(u8, k0.bundle.fn_name_z, "tsan_op_k")) {
                @panic("corrupted fn_name_z on initial lease");
            }
            init_table.release() catch @panic("unexpected release failure on initial lease");
            init_table.deinit();
            _ = s.resolved_ok.fetchAdd(1, .acq_rel);

            // Race resolveDispatchTable/get/release concurrently against shutdown() under TSan.
            var iter: usize = 0;
            while (iter < 256 and !s.stop.load(.acquire)) : (iter += 1) {
                const table = s.reg.resolveDispatchTable(std.heap.c_allocator, .{
                    .device = &prof,
                    .explicit_endpoint = null,
                    .requirements = &reqs,
                    .kernel_pins = &.{},
                }) catch |err| {
                    if (err == qs.Error.Closed) {
                        _ = s.saw_closed.fetchAdd(1, .acq_rel);
                        return;
                    }
                    @panic("unexpected error in TSan resolveDispatchTable worker");
                };
                const k = table.get(0) catch @panic("unexpected get failure on live table");
                if (!std.mem.eql(u8, k.bundle.fn_name_z, "tsan_op_k")) {
                    @panic("corrupted fn_name_z in TSan worker");
                }
                table.release() catch @panic("unexpected release failure");
                table.deinit();
                _ = s.resolved_ok.fetchAdd(1, .acq_rel);
            }
        }

        fn runAfterClose(s: *Shared) void {
            const prof: kg.devmatch.MatchProfile = .{
                .vendor = .apple,
                .endpoint = "metal",
            };
            const reqs = [_]kg.OpRequirement{
                .{ .op_id = "qwen4.tsan_op", .min_contract = .{ .major = 1, .minor = 0 }, .backend = .metal },
            };
            // Barrier 2: only attempt resolveDispatchTable() after shutdown() has closed the registry.
            while (!s.table_closed.load(.acquire)) {
                std.Thread.yield() catch {};
            }
            const res = s.reg.resolveDispatchTable(std.heap.c_allocator, .{
                .device = &prof,
                .explicit_endpoint = null,
                .requirements = &reqs,
                .kernel_pins = &.{},
            });
            if (res) |_| {
                @panic("resolveDispatchTable succeeded after registry shutdown");
            } else |err| {
                if (err != qs.Error.Closed) {
                    @panic("expected Closed after registry shutdown");
                }
                _ = s.saw_closed.fetchAdd(1, .acq_rel);
            }
        }
    };

    var threads: [4]std.Thread = undefined;
    for (&threads) |*t| {
        t.* = try std.Thread.spawn(.{}, Worker.run, .{&shared});
    }
    const post_close_thread = try std.Thread.spawn(.{}, Worker.runAfterClose, .{&shared});

    // Wait until all 4 workers hold live DispatchTable leases so Busy is deterministically hit.
    while (shared.ready_leases.load(.acquire) < threads.len) {
        std.Thread.yield() catch {};
    }
    var busy_hits: u64 = 0;
    try std.testing.expectError(qs.Error.Busy, reg.shutdown());
    busy_hits += 1;
    shared.release_initial.store(true, .release);

    // Concurrently attempt shutdown() while workers race resolve/get/release under TSan.
    var shut_down = false;
    var attempts: usize = 0;
    while (!shut_down and attempts < 512) : (attempts += 1) {
        reg.shutdown() catch |err| switch (err) {
            qs.Error.Busy => {
                busy_hits += 1;
                std.Thread.yield() catch {};
                continue;
            },
            else => return err,
        };
        shut_down = true;
    }
    if (!shut_down) {
        shared.stop.store(true, .release);
        for (&threads) |t| t.join();
        try reg.shutdown();
    } else {
        for (&threads) |t| t.join();
    }

    // Signal the post-shutdown reader across Barrier 2 so Closed is deterministically observed.
    shared.table_closed.store(true, .release);
    post_close_thread.join();

    try std.testing.expect(reg.isClosedForTest());
    try std.testing.expect(busy_hits >= 1);
    try std.testing.expect(shared.resolved_ok.load(.acquire) >= threads.len);
    try std.testing.expect(shared.saw_closed.load(.acquire) >= 1);
}

test "kernel groups: checkAllAllocationFailures across registerKernel, freeze, and resolveDispatchTable" {
    const kg = qs.kernel_groups;
    const Scenario = struct {
        fn run(alloc: std.mem.Allocator) !void {
            const reg = try qs.ext.Registry.create(alloc);
            defer {
                reg.shutdown() catch {};
                reg.deinit();
            }

            // 1. Create first group (`op_a`) with baseline entry.
            try reg.registerKernel(.{
                .op_id = "oom.op_a",
                .contract_version = .{ .major = 1, .minor = 0 },
                .backend = .metal,
                .group_name = "oom_group",
                .entry = .{
                    .name = "base_a",
                    .fallback = null,
                    .target = .{ .endpoint = "metal" },
                },
                .kind = .dispatchable,
                .bundle = .{
                    .fn_name_z = "oom_op_a_base",
                    .msl_source = "kernel void oom_op_a_base() {}",
                    .math_mode = .precise,
                },
                .capabilities = .{
                    .dtypes = qs.op_contract.DTypeSet.any,
                    .math_orders_mask = 0xFF,
                    .weight_formats_mask = 0,
                    .state_modes_mask = 0xFF,
                },
            });

            // 2. Append specialized entry into existing group (`op_a`) with fallback.
            try reg.registerKernel(.{
                .op_id = "oom.op_a",
                .contract_version = .{ .major = 1, .minor = 1 },
                .backend = .metal,
                .group_name = "oom_group",
                .entry = .{
                    .name = "fast_a",
                    .fallback = "base_a",
                    .target = .{ .vendor = .apple, .endpoint = "metal" },
                },
                .kind = .dispatchable,
                .bundle = .{
                    .fn_name_z = "oom_op_a_fast",
                    .msl_source = "kernel void oom_op_a_fast() {}",
                    .math_mode = .fast,
                },
                .capabilities = .{
                    .dtypes = qs.op_contract.DTypeSet.any,
                    .math_orders_mask = 0xFF,
                    .weight_formats_mask = 0,
                    .state_modes_mask = 0xFF,
                },
            });

            // 3. Create second group (`op_b`) to exercise multi-group growth and sealing.
            try reg.registerKernel(.{
                .op_id = "oom.op_b",
                .contract_version = .{ .major = 1, .minor = 0 },
                .backend = .metal,
                .group_name = "oom_group",
                .entry = .{
                    .name = "base_b",
                    .fallback = null,
                    .target = .{ .endpoint = "metal" },
                },
                .kind = .dispatchable,
                .bundle = .{
                    .fn_name_z = "oom_op_b_base",
                    .msl_source = "kernel void oom_op_b_base() {}",
                    .math_mode = .precise,
                },
                .capabilities = .{
                    .dtypes = qs.op_contract.DTypeSet.any,
                    .math_orders_mask = 0xFF,
                    .weight_formats_mask = 0,
                    .state_modes_mask = 0xFF,
                },
            });

            // 4. Freeze (seals all groups via devmatch.seal).
            try reg.freeze();

            // 5. Resolve DispatchTable and format startup log.
            const prof: kg.devmatch.MatchProfile = .{
                .vendor = .apple,
                .endpoint = "metal",
            };
            const reqs = [_]kg.OpRequirement{
                .{ .op_id = "oom.op_a", .min_contract = .{ .major = 1, .minor = 0 }, .backend = .metal },
                .{ .op_id = "oom.op_b", .min_contract = .{ .major = 1, .minor = 0 }, .backend = .metal },
            };
            const table = try reg.resolveDispatchTable(alloc, .{
                .device = &prof,
                .explicit_endpoint = null,
                .requirements = &reqs,
                .kernel_pins = &.{},
            });
            defer table.deinit();

            const k0 = try table.get(0);
            try std.testing.expectEqualStrings("fast_a", k0.entry_name);
            const k1 = try table.get(1);
            try std.testing.expectEqualStrings("base_b", k1.entry_name);

            const log_str = try table.formatStartupLog(alloc);
            defer alloc.free(log_str);
            try std.testing.expect(std.mem.indexOf(u8, log_str, "oom.op_a") != null);

            try table.release();
        }
    };

    try std.testing.checkAllAllocationFailures(std.testing.allocator, Scenario.run, .{});
}

test "#774 & #776: Context.initWithVTable, initFromDeviceAndStream, stubVTable, Arena & AlignedWeightArena HoldContext" {
    const alloc = std.testing.allocator;
    const StubHooks = struct {
        const Event = enum {
            residency_add,
            residency_remove,
            residency_commit,
            buffer_release,
            stream_release,
            dev_release,
        };
        const FakeBuf = struct {
            bytes: []align(qs.types.APPLE_PAGE_SIZE) u8,
            owned: bool,
        };
        var fake_alloc: std.mem.Allocator = undefined;
        var add_calls: usize = 0;
        var remove_calls: usize = 0;
        var commit_calls: usize = 0;
        var release_calls: usize = 0;
        var stream_release_calls: usize = 0;
        var dev_release_calls: usize = 0;
        var events: [32]Event = undefined;
        var event_len: usize = 0;

        fn reset(a: std.mem.Allocator) void {
            fake_alloc = a;
            add_calls = 0;
            remove_calls = 0;
            commit_calls = 0;
            release_calls = 0;
            stream_release_calls = 0;
            dev_release_calls = 0;
            event_len = 0;
        }
        fn record(ev: Event) void {
            if (event_len < events.len) {
                events[event_len] = ev;
                event_len += 1;
            }
        }
        fn bufferAlloc(_: *anyopaque, len: usize, domain: qs.MemoryDomain) qs.Error!qs.backend.RawBuffer {
            const fb = fake_alloc.create(FakeBuf) catch return qs.Error.OutOfMemory;
            errdefer fake_alloc.destroy(fb);
            const aligned_len = qs.types.alignUpChecked(@max(len, qs.types.APPLE_PAGE_SIZE), qs.types.APPLE_PAGE_SIZE) orelse return qs.Error.InvalidShape;
            const mem = fake_alloc.alignedAlloc(u8, .fromByteUnits(qs.types.APPLE_PAGE_SIZE), aligned_len) catch return qs.Error.OutOfMemory;
            @memset(mem, 0);
            fb.* = .{ .bytes = mem, .owned = true };
            return .{ .raw = @ptrCast(fb), .host_ptr = mem.ptr, .len = aligned_len, .domain = domain };
        }
        fn bufferWrapHostNoCopy(_: *anyopaque, page_ptr: *anyopaque, page_len: usize) qs.Error!*anyopaque {
            const fb = fake_alloc.create(FakeBuf) catch return qs.Error.OutOfMemory;
            const ptr: [*]align(qs.types.APPLE_PAGE_SIZE) u8 = @ptrCast(@alignCast(page_ptr));
            fb.* = .{ .bytes = ptr[0..page_len], .owned = false };
            return @ptrCast(fb);
        }
        fn bufferRelease(raw: *anyopaque) void {
            release_calls += 1;
            record(.buffer_release);
            const fb: *FakeBuf = @ptrCast(@alignCast(raw));
            if (fb.owned) fake_alloc.free(fb.bytes);
            fake_alloc.destroy(fb);
        }
        fn residencyAdd(_: *anyopaque, _: *anyopaque) void {
            add_calls += 1;
            record(.residency_add);
        }
        fn residencyRemove(_: *anyopaque, _: *anyopaque) void {
            remove_calls += 1;
            record(.residency_remove);
        }
        fn residencyCommit(_: *anyopaque) void {
            commit_calls += 1;
            record(.residency_commit);
        }
        fn streamRelease(_: *anyopaque) void {
            stream_release_calls += 1;
            record(.stream_release);
        }
        fn devRelease(_: *anyopaque) void {
            dev_release_calls += 1;
            record(.dev_release);
        }
        fn assertTeardownOrder(expected_adds: usize, expected_removes: usize, expected_releases: usize) !void {
            try std.testing.expectEqual(expected_adds, add_calls);
            try std.testing.expectEqual(expected_removes, remove_calls);
            try std.testing.expectEqual(expected_releases, release_calls);
            try std.testing.expectEqual(@as(usize, 1), stream_release_calls);
            try std.testing.expectEqual(@as(usize, 1), dev_release_calls);
            var stream_idx: ?usize = null;
            var dev_idx: ?usize = null;
            var last_remove_idx: ?usize = null;
            var last_buf_release_idx: ?usize = null;
            for (events[0..event_len], 0..) |ev, i| {
                switch (ev) {
                    .residency_remove => last_remove_idx = i,
                    .buffer_release => last_buf_release_idx = i,
                    .stream_release => stream_idx = i,
                    .dev_release => dev_idx = i,
                    else => {},
                }
            }
            const s_idx = stream_idx orelse return error.TestUnexpectedResult;
            const d_idx = dev_idx orelse return error.TestUnexpectedResult;
            // #528 S1/T01 teardown order: residency eviction and buffer releases precede streamRelease,
            // which precedes devRelease.
            try std.testing.expect(s_idx < d_idx);
            if (last_remove_idx) |r_idx| try std.testing.expect(r_idx < s_idx);
            if (last_buf_release_idx) |b_idx| try std.testing.expect(b_idx < s_idx);
        }
    };

    var page_backing: [qs.types.APPLE_PAGE_SIZE]u8 align(qs.types.APPLE_PAGE_SIZE) = @splat(0);

    // 1. stubVTable with residency hooks enabled -> Context.initWithVTable + Arena + AlignedWeightArena
    //    must bind to ctx.holdContext() (never fallbackContext) and tear down in #528 S1/T01 order.
    StubHooks.reset(alloc);
    var vt_res = qs.backend.stubVTable(.metal);
    vt_res.bufferAlloc = &StubHooks.bufferAlloc;
    vt_res.bufferWrapHostNoCopy = &StubHooks.bufferWrapHostNoCopy;
    vt_res.bufferRelease = &StubHooks.bufferRelease;
    vt_res.residencyAdd = &StubHooks.residencyAdd;
    vt_res.residencyRemove = &StubHooks.residencyRemove;
    vt_res.residencyCommit = &StubHooks.residencyCommit;
    vt_res.streamRelease = &StubHooks.streamRelease;
    vt_res.deviceRelease = &StubHooks.devRelease;

    var tprof: qs.quickdevice.DeviceProfile = .{};
    defer tprof.deinit(alloc);
    try tprof.setField(alloc, .page_size, 16384, .host);
    try tprof.setField(alloc, .max_buffer_bytes, 64 * 1024 * 1024, .host);
    try tprof.setField(alloc, .recommended_working_set_bytes, 128 * 1024 * 1024, .host);
    const tfacts = try qs.device_facts.initForTest(&tprof);
    defer qs.device_facts.deinitForTest(tfacts);

    {
        var ctx = try qs.Context.initForTest(alloc, &vt_res, tfacts);
        try std.testing.expect(ctx.queue.supportsResidency());

        // Wrap a host buffer in ctx.wraps and wire so ctx.deinit() drives wraps teardown.
        const wres = try ctx.wraps.wrapAndWire(ctx.dev, &page_backing, @sizeOf(@TypeOf(page_backing)), null);
        try std.testing.expect(wres.wired);
        ctx.commitResidency();
        try std.testing.expectEqual(@as(usize, 1), StubHooks.add_calls);
        try std.testing.expectEqual(@as(usize, 1), StubHooks.commit_calls);

        // #776 / #635: Arena backing Buffer must bind to ctx.holdContext(), not fallbackContext().
        var arena = try ctx.createArena(4096);
        try std.testing.expect(arena.ownerHold().?.ctx == ctx.holdContext());
        try std.testing.expect(arena.buf.ownerHold().?.ctx == ctx.holdContext());
        try std.testing.expect(arena.buf.ownerHold().?.ctx != qs.lifecycle.hold.fallbackContext());

        // #776 / #635: AlignedWeightArena slab Buffer must bind to ctx.holdContext(), not fallbackContext().
        var warena = quickweights.AlignedWeightArena.initWithContext(alloc, &ctx);
        const vals = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
        const wt = try warena.copyAligned(std.mem.sliceAsBytes(&vals), &.{ 2, 2 }, .float32);
        try std.testing.expect(wt.owner != null);
        try std.testing.expect(wt.owner.?.ctx == ctx.holdContext());
        try std.testing.expect(wt.owner.?.ctx != qs.lifecycle.hold.fallbackContext());

        // Explicitly tear down arenas and wrap before context teardown, then verify counts & strict #528 teardown order.
        warena.deinit();
        arena.deinit();
        ctx.invalidateExternalRange(&page_backing, @sizeOf(@TypeOf(page_backing)));
        ctx.deinit();
        // Idempotent second deinit() is a safe no-op (#1121 P2).
        ctx.deinit();
        try StubHooks.assertTeardownOrder(2, 2, 3);
        try std.testing.expectEqual(@as(usize, 4), StubHooks.commit_calls);
    }

    // 2. Context.initFromDeviceAndStream preserves the exact same #528 S1/T01 teardown order.
    StubHooks.reset(alloc);
    {
        const dev_ds = try qs.Device.initForTest(&vt_res, tfacts);
        const stream_ds = try dev_ds.createStream();
        var ctx_ds = try qs.Context.initFromDeviceAndStream(alloc, dev_ds, stream_ds);
        const wres_ds = try ctx_ds.wraps.wrapAndWire(ctx_ds.dev, &page_backing, @sizeOf(@TypeOf(page_backing)), null);
        try std.testing.expect(wres_ds.wired);
        ctx_ds.invalidateExternalRange(&page_backing, @sizeOf(@TypeOf(page_backing)));
        ctx_ds.deinit();
        try StubHooks.assertTeardownOrder(1, 1, 1);
    }

    // 3. stubVTable without residency hooks -> supportsResidency() is false.
    var vt_nores = qs.backend.stubVTable(.metal);
    var ctx2 = try qs.Context.initForTest(alloc, &vt_nores, tfacts);
    defer ctx2.deinit();
    try std.testing.expect(!ctx2.queue.supportsResidency());

    // 4. initFromDeviceAndStream rejects mismatched dev.vt != stream.vt.
    var dev_a = try qs.Device.initForTest(&vt_res, tfacts);
    defer dev_a.deinit();
    var dev_b = try qs.Device.initForTest(&vt_nores, tfacts);
    defer dev_b.deinit();
    var stream_b = try dev_b.createStream();
    defer stream_b.deinit();
    try std.testing.expectError(
        qs.Error.UnsupportedOperation,
        qs.Context.initFromDeviceAndStream(alloc, dev_a, stream_b),
    );
}

test "#776 / B16: dynamic C bridge copy-out last_error, 1024B error buffer, and NULL C-ABI args cleanly" {
    const reg = qs.BackendRegistry;
    const hal = qs.backend;

    const EmptyAndUntermErrBridge = struct {
        fn lastErrEmpty(buf: ?[*]u8, cap: usize) callconv(.c) usize {
            if (buf) |b| if (cap > 0) {
                b[0] = 0;
            };
            return 0;
        }
        fn lastErrOverrun(buf: ?[*]u8, cap: usize) callconv(.c) usize {
            // Deliberately fill entire buffer without NUL and claim a huge length.
            if (buf) |b| {
                @memset(b[0..cap], 'Z');
            }
            return cap + 9999;
        }
    };
    var c_vt_err = plugin_export.exportZigVTable(&hal.cuda.vtable, "0.1.0");
    c_vt_err.last_error = &EmptyAndUntermErrBridge.lastErrEmpty;
    reg.registerCBridgeForTest(.cuda, &c_vt_err);
    defer reg.registerCBridgeForTest(.cuda, null);
    const dyn_cuda = try hal.getVTableChecked(.cuda);
    try std.testing.expectEqualStrings("", dyn_cuda.lastError());

    c_vt_err.last_error = &EmptyAndUntermErrBridge.lastErrOverrun;
    reg.registerCBridgeForTest(.cuda, &c_vt_err);
    const clamped = dyn_cuda.lastError();
    try std.testing.expectEqual(@as(usize, 1023), clamped.len);
    try std.testing.expectEqual(@as(u8, 'Z'), clamped[0]);
    try std.testing.expectEqual(@as(u8, 'Z'), clamped[clamped.len - 1]);

    const LongErrStub = struct {
        const long_msg: [600]u8 = @splat('E');
        fn lastErr() []const u8 {
            return &long_msg;
        }
        fn cmdTiming(_: *anyopaque, _: u64) qs.Error!hal.Timing {
            return .{ .start_s = 1.0, .end_s = 2.0 };
        }
        const vt: hal.VTable = blk: {
            var v = hal.stubVTable(.cuda);
            v.lastError = &lastErr;
            v.cmdWait = &cmdTiming;
            v.cmdCommitAndWait = &cmdTiming;
            break :blk v;
        };
    };
    const exp_vt = plugin_export.exportZigVTable(&LongErrStub.vt, "0.1.0");
    var err_buf: [1024]u8 = @splat(0xaa);
    const got_len = exp_vt.last_error.?(&err_buf, err_buf.len);
    try std.testing.expectEqual(@as(usize, 600), got_len);
    try std.testing.expectEqual(@as(u8, 0), err_buf[600]);
    try std.testing.expectEqual(@as(u8, 'E'), err_buf[0]);
    try std.testing.expectEqual(@as(u8, 'E'), err_buf[599]);
    var dummy_h: u8 = 0;
    try std.testing.expectEqual(@as(c_int, 0), exp_vt.cmd_wait.?(@ptrCast(&dummy_h), 0, null));
    try std.testing.expectEqual(@as(c_int, 0), exp_vt.copy_h2d.?(@ptrCast(&dummy_h), @ptrCast(&dummy_h), null, 0, 0, null, 0));
    try std.testing.expectEqual(@as(c_int, 0), exp_vt.copy_d2h.?(@ptrCast(&dummy_h), null, 0, @ptrCast(&dummy_h), null, 0, 0));
    try std.testing.expectEqual(@as(c_int, -1), exp_vt.cmd_add_completed_handler.?(@ptrCast(&dummy_h), null, null));
    try std.testing.expectEqual(@as(c_int, reg.QS_BACKEND_INIT_ERR_CONFIG), exp_vt.device_init_default.?(null, null, null));
}

test "#776: loadBackendPlugin checks abi_ver before struct validation, scanBackendDir enforces expected_kind, and qs.loadBackendPlugin records failures" {
    const allocator = std.testing.allocator;
    const reg = qs.BackendRegistry;
    const hal = qs.backend;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer allocator.free(root);
    try tmp.dir.createDirPath(std.testing.io, "poison_dir");
    try tmp.dir.createDirPath(std.testing.io, "cuda_fail_dir");
    try tmp.dir.createDirPath(std.testing.io, "spoof_dir");

    reg.clearDiscoveryFailuresForTest();
    defer reg.clearDiscoveryFailuresForTest();

    // 1. Legacy ABI-1 plugin must be refused with PluginAbiMismatch and recorded on `.metal`.
    const poison_abi1_src =
        \\#include "quicksilver_backend.h"
        \\#include <stdint.h>
        \\int qs_backend_plugin_init_v3(QsBackendVTable* out_vt, uint32_t out_cap, uint32_t* out_written, uint32_t* out_abi) {
        \\    (void)out_vt; (void)out_cap;
        \\    if (out_written) *out_written = sizeof(QsBackendVTable);
        \\    if (out_abi) *out_abi = 1u;
        \\    return 0;
        \\}
    ;
    const poison_out = try std.fmt.allocPrint(allocator, "poison_dir/libquickmetal{s}", .{dylibSuffix()});
    defer allocator.free(poison_out);
    const poison_path = try compileSharedCWithFilename(allocator, &tmp, root, "poison_abi1.c", poison_out, poison_abi1_src);
    defer allocator.free(poison_path);

    try std.testing.expectError(qs.Error.PluginAbiMismatch, qs.loadBackendPlugin(poison_path));
    try std.testing.expect(reg.hasLoadFailure(.metal));
    try std.testing.expectError(qs.Error.PluginAbiMismatch, hal.getVTableChecked(.metal));

    // 2. Subsequent `.cuda` failure must NOT clobber `qs.lastError()` for default `.metal` on macOS.
    const cuda_out = try std.fmt.allocPrint(allocator, "cuda_fail_dir/libquickcuda{s}", .{dylibSuffix()});
    defer allocator.free(cuda_out);
    const cuda_path = try compileSharedCWithFilename(allocator, &tmp, root, "cuda_fail_abi1.c", cuda_out, poison_abi1_src);
    defer allocator.free(cuda_path);
    try std.testing.expectError(qs.Error.PluginAbiMismatch, qs.loadBackendPlugin(cuda_path));
    if (comptime @import("builtin").os.tag == .macos) {
        try std.testing.expect(std.mem.indexOf(u8, qs.lastError(), "libquickmetal") != null);
    }

    // 3. scanBackendDir rejects a valid `libquickmetal` whose c_vt.kind == QS_BACKEND_CUDA,
    //    poisoning `.metal` without registering `.cuda`.
    reg.clearDiscoveryFailuresForTest();
    reg.registerCBridgeForTest(.cuda, null);
    const spoof_src =
        \\#include <stddef.h>
        \\#include <stdint.h>
        \\#include "quicksilver_backend.h"
        \\
    ++ FAKE_CORE_C_DEFS ++
        \\static const QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_CUDA,
        \\    .name = "spoof_cuda_as_metal",
        \\    .version = "0.1.0",
        \\
    ++ FAKE_CORE_C_FIELDS ++
        \\};
        \\
    ++ FAKE_COPYOUT_INIT;
    const spoof_out = try std.fmt.allocPrint(allocator, "spoof_dir/libquickmetal{s}", .{dylibSuffix()});
    defer allocator.free(spoof_out);
    const spoof_path = try compileSharedCWithFilename(allocator, &tmp, root, "spoof_cuda.c", spoof_out, spoof_src);
    defer allocator.free(spoof_path);
    const spoof_dir = std.fs.path.dirname(spoof_path).?;

    try std.testing.expectEqual(@as(usize, 0), reg.scanBackendDirForTest(spoof_dir));
    try std.testing.expect(!reg.isDynamicallyLoaded(.cuda));
    try std.testing.expect(!reg.isDynamicallyLoaded(.metal));
    try std.testing.expect(reg.hasLoadFailure(.metal));
    try std.testing.expect(!reg.hasLoadFailure(.cuda));
}

test "plugin-vtable §8 (B03/B05/B06/B08): copy-out out_written mismatch, unterminated inline strings, and host-copy immunity" {
    const allocator = std.testing.allocator;
    const reg = qs.BackendRegistry;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer allocator.free(root);
    try tmp.dir.createDirPath(std.testing.io, "b03_short_dir");
    try tmp.dir.createDirPath(std.testing.io, "b03_over_dir");
    try tmp.dir.createDirPath(std.testing.io, "b05_nonul_name_dir");
    try tmp.dir.createDirPath(std.testing.io, "b05_nonul_ver_dir");
    try tmp.dir.createDirPath(std.testing.io, "b08_mutate_dir");

    reg.clearDiscoveryFailuresForTest();
    defer reg.clearDiscoveryFailuresForTest();

    // 1. Copy-out `out_written != sizeof(QsBackendVTable)` (short write & over-report) refused.
    const short_written_src =
        \\#include "quicksilver_backend.h"
        \\int qs_backend_plugin_init_v3(QsBackendVTable* out_vt, uint32_t out_cap, uint32_t* out_written, uint32_t* out_abi) {
        \\    (void)out_vt; (void)out_cap;
        \\    *out_written = (uint32_t)(sizeof(QsBackendVTable) - 8);
        \\    *out_abi = QS_BACKEND_ABI_VERSION;
        \\    return 0;
        \\}
    ;
    const short_out = try std.fmt.allocPrint(allocator, "b03_short_dir/libquickmetal{s}", .{dylibSuffix()});
    defer allocator.free(short_out);
    const short_path = try compileSharedCWithFilename(allocator, &tmp, root, "b03_short.c", short_out, short_written_src);
    defer allocator.free(short_path);
    try std.testing.expectError(qs.Error.PluginAbiMismatch, qs.loadBackendPlugin(short_path));
    try std.testing.expect(reg.hasLoadFailure(.metal));
    try std.testing.expect(std.mem.indexOf(u8, reg.lastLoadError(), "out_written=") != null);

    reg.clearDiscoveryFailuresForTest();
    const over_written_src =
        \\#include "quicksilver_backend.h"
        \\int qs_backend_plugin_init_v3(QsBackendVTable* out_vt, uint32_t out_cap, uint32_t* out_written, uint32_t* out_abi) {
        \\    (void)out_vt; (void)out_cap;
        \\    *out_written = (uint32_t)(sizeof(QsBackendVTable) + 8);
        \\    *out_abi = QS_BACKEND_ABI_VERSION;
        \\    return 0;
        \\}
    ;
    const over_out = try std.fmt.allocPrint(allocator, "b03_over_dir/libquickmetal{s}", .{dylibSuffix()});
    defer allocator.free(over_out);
    const over_path = try compileSharedCWithFilename(allocator, &tmp, root, "b03_over.c", over_out, over_written_src);
    defer allocator.free(over_path);
    try std.testing.expectError(qs.Error.PluginAbiMismatch, qs.loadBackendPlugin(over_path));
    try std.testing.expect(reg.hasLoadFailure(.metal));
    try std.testing.expect(std.mem.indexOf(u8, reg.lastLoadError(), "out_written=") != null);

    // 2. B05: inline `name[64]` and `version[32]` with NO NUL terminator refused naming field.
    reg.clearDiscoveryFailuresForTest();
    const nonul_name_src =
        \\#include <string.h>
        \\#include "quicksilver_backend.h"
        \\
    ++ FAKE_CORE_C_DEFS ++
        \\static const QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_CUDA,
        \\    .name = "ok",
        \\    .version = "0.1.0",
        \\
    ++ FAKE_CORE_C_FIELDS ++
        \\};
        \\int qs_backend_plugin_init_v3(QsBackendVTable* out_vt, uint32_t out_cap, uint32_t* out_written, uint32_t* out_abi) {
        \\    if (!out_vt || !out_written || !out_abi || out_cap < sizeof(QsBackendVTable)) return -1;
        \\    *out_vt = g_vt;
        \\    memset(out_vt->name, 'A', sizeof(out_vt->name));
        \\    *out_written = sizeof(QsBackendVTable);
        \\    *out_abi = QS_BACKEND_ABI_VERSION;
        \\    return 0;
        \\}
    ;
    const nonul_name_out = try std.fmt.allocPrint(allocator, "b05_nonul_name_dir/libquickcuda{s}", .{dylibSuffix()});
    defer allocator.free(nonul_name_out);
    const nonul_name_path = try compileSharedCWithFilename(allocator, &tmp, root, "b05_nonul_name.c", nonul_name_out, nonul_name_src);
    defer allocator.free(nonul_name_path);
    try std.testing.expectError(qs.Error.PluginAbiMismatch, qs.loadBackendPlugin(nonul_name_path));
    try std.testing.expect(std.mem.indexOf(u8, reg.lastLoadError(), "'name'") != null);

    reg.clearDiscoveryFailuresForTest();
    const nonul_ver_src =
        \\#include <string.h>
        \\#include "quicksilver_backend.h"
        \\
    ++ FAKE_CORE_C_DEFS ++
        \\static const QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_CUDA,
        \\    .name = "cuda_nonul_ver",
        \\    .version = "0.1.0",
        \\
    ++ FAKE_CORE_C_FIELDS ++
        \\};
        \\int qs_backend_plugin_init_v3(QsBackendVTable* out_vt, uint32_t out_cap, uint32_t* out_written, uint32_t* out_abi) {
        \\    if (!out_vt || !out_written || !out_abi || out_cap < sizeof(QsBackendVTable)) return -1;
        \\    *out_vt = g_vt;
        \\    memset(out_vt->version, '9', sizeof(out_vt->version));
        \\    *out_written = sizeof(QsBackendVTable);
        \\    *out_abi = QS_BACKEND_ABI_VERSION;
        \\    return 0;
        \\}
    ;
    const nonul_ver_out = try std.fmt.allocPrint(allocator, "b05_nonul_ver_dir/libquickcuda{s}", .{dylibSuffix()});
    defer allocator.free(nonul_ver_out);
    const nonul_ver_path = try compileSharedCWithFilename(allocator, &tmp, root, "b05_nonul_ver.c", nonul_ver_out, nonul_ver_src);
    defer allocator.free(nonul_ver_path);
    try std.testing.expectError(qs.Error.PluginAbiMismatch, qs.loadBackendPlugin(nonul_ver_path));
    try std.testing.expect(std.mem.indexOf(u8, reg.lastLoadError(), "'version'") != null);

    // 3. B08: plugin mutating its own static vtable after init cannot alter the host's copy.
    const b08_src =
        \\#include <string.h>
        \\#include "quicksilver_backend.h"
        \\
    ++ FAKE_CORE_C_DEFS ++
        \\static QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_CUDA,
        \\    .name = "b08_original",
        \\    .version = "0.1.0",
        \\
    ++ FAKE_CORE_C_FIELDS ++
        \\};
        \\int qs_backend_plugin_init_v3(QsBackendVTable* out_vt, uint32_t out_cap, uint32_t* out_written, uint32_t* out_abi) {
        \\    if (!out_vt || !out_written || !out_abi || out_cap < sizeof(QsBackendVTable)) return -1;
        \\    *out_vt = g_vt;
        \\    /* Clobber plugin's own static copy immediately after copy-out. */
        \\    memset(&g_vt, 0xCC, sizeof(g_vt));
        \\    *out_written = sizeof(QsBackendVTable);
        \\    *out_abi = QS_BACKEND_ABI_VERSION;
        \\    return 0;
        \\}
    ;
    const b08_out = try std.fmt.allocPrint(allocator, "b08_mutate_dir/libquickcuda{s}", .{dylibSuffix()});
    defer allocator.free(b08_out);
    const b08_path = try compileSharedCWithFilename(allocator, &tmp, root, "b08_mutate.c", b08_out, b08_src);
    defer allocator.free(b08_path);

    const pid = fork();
    try std.testing.expect(pid >= 0);
    if (pid == 0) {
        reg.clearDiscoveryFailuresForTest();
        const k = reg.loadBackendPlugin(b08_path) catch _exit(2);
        if (k != .cuda) _exit(3);
        const nm = reg.loadedBackendName(.cuda) orelse _exit(4);
        if (!std.mem.eql(u8, nm, "b08_original")) _exit(5);
        _exit(0);
    }
    var st: c_int = 0;
    _ = std.c.waitpid(pid, &st, 0);
    try std.testing.expect(childExitedCleanly(st));
}

test "plugin-vtable §8 (B01): init symbol resolved from a dependent library is refused by acceptCode" {
    const allocator = std.testing.allocator;
    const reg = qs.BackendRegistry;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer allocator.free(root);
    try tmp.dir.createDirPath(std.testing.io, "b01_dep_dir");
    const dep_dir = try std.fmt.allocPrint(allocator, "{s}/b01_dep_dir", .{root});
    defer allocator.free(dep_dir);

    // Dependent library exports `qs_backend_plugin_init_v3` and a marker symbol `dep_anchor`.
    const dep_src =
        \\#include "quicksilver_backend.h"
        \\
    ++ FAKE_CORE_C_DEFS ++
        \\static const QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_CUDA,
        \\    .name = "dep_reexported_init",
        \\    .version = "0.1.0",
        \\
    ++ FAKE_CORE_C_FIELDS ++
        \\};
        \\int dep_anchor(void) { return 42; }
        \\
    ++ FAKE_COPYOUT_INIT;
    const dep_out = try std.fmt.allocPrint(allocator, "b01_dep_dir/libdep_init{s}", .{dylibSuffix()});
    defer allocator.free(dep_out);
    const dep_install_name = try std.fmt.allocPrint(allocator, "@rpath/libdep_init{s}", .{dylibSuffix()});
    defer allocator.free(dep_install_name);
    const dep_extra: []const []const u8 = if (builtin.os.tag == .macos)
        &.{ "-install_name", dep_install_name }
    else
        &.{};
    const dep_path = try compileSharedCExtra(allocator, &tmp, root, "b01_dep.c", dep_out, dep_src, dep_extra);
    defer allocator.free(dep_path);

    // Plugin itself defines NO `qs_backend_plugin_init_v3`, but links against `libdep_init` so
    // `dlsym(plugin_handle, "qs_backend_plugin_init_v3")` resolves into `libdep_init` (different dli_fbase).
    const wrapper_src =
        \\extern int dep_anchor(void);
        \\int plugin_dummy(void) { return dep_anchor(); }
    ;
    const link_L = try std.fmt.allocPrint(allocator, "-L{s}", .{dep_dir});
    defer allocator.free(link_L);
    const link_rpath = try std.fmt.allocPrint(allocator, "-Wl,-rpath,{s}", .{dep_dir});
    defer allocator.free(link_rpath);
    const wrapper_out = try std.fmt.allocPrint(allocator, "b01_dep_dir/libquickcuda{s}", .{dylibSuffix()});
    defer allocator.free(wrapper_out);
    const wrapper_extra: []const []const u8 = if (builtin.os.tag == .macos)
        &.{ link_L, "-ldep_init", link_rpath }
    else
        &.{ link_L, "-Wl,--no-as-needed", "-ldep_init", link_rpath };
    const wrapper_path = try compileSharedCExtra(allocator, &tmp, root, "b01_wrapper.c", wrapper_out, wrapper_src, wrapper_extra);
    defer allocator.free(wrapper_path);

    reg.clearDiscoveryFailuresForTest();
    defer reg.clearDiscoveryFailuresForTest();

    // First verify `dlsym` really resolves `qs_backend_plugin_init_v3` through the dependent library
    // (if the linker dropped the dep, the test would pass vacuously on missing symbol!).
    const raw_h = dlopen(wrapper_path.ptr, rtld_open_mode) orelse return error.TestUnexpectedResult;
    defer _ = dlclose(raw_h);
    try std.testing.expect(dlsym(raw_h, "qs_backend_plugin_init_v3") != null);

    try std.testing.expectError(qs.Error.PluginAbiMismatch, qs.loadBackendPlugin(wrapper_path));
    try std.testing.expect(reg.hasLoadFailure(.cuda));
    try std.testing.expect(std.mem.indexOf(u8, reg.lastLoadError(), "failed acceptCode") != null);
}

test "plugin-vtable §5.1 B03 (B1): legacy 2-arg ABI-2 qs_backend_plugin_init is refused without calling it; missing both yields PluginLoadFailed" {
    const allocator = std.testing.allocator;
    const reg = qs.BackendRegistry;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer allocator.free(root);
    try tmp.dir.createDirPath(std.testing.io, "b1_legacy_abi2_dir");
    try tmp.dir.createDirPath(std.testing.io, "b1_legacy_abi4_dir");
    try tmp.dir.createDirPath(std.testing.io, "b1_no_symbol_dir");

    reg.clearDiscoveryFailuresForTest();
    defer reg.clearDiscoveryFailuresForTest();

    // 1. Exact 2-arg ABI-2 signature from origin/main:include/quicksilver_backend.h, exporting ONLY
    //    unversioned `qs_backend_plugin_init` (no `_v3`). If the ABI-3 host ever called it with
    //    4 args (`out_vt, out_cap=sizeof, out_written, out_abi`), writing `*out_abi = 2` would
    //    dereference `out_cap` (~0x1c0) and SIGSEGV.
    const legacy_abi2_src =
        \\#include <stdint.h>
        \\typedef struct LegacyVTable {
        \\    uint32_t struct_size;
        \\    uint8_t kind;
        \\    const char* name;
        \\    const char* version;
        \\} LegacyVTable;
        \\static const LegacyVTable g_vt = {
        \\    .struct_size = sizeof(LegacyVTable),
        \\    .kind = 0,
        \\    .name = "legacy_real_abi2",
        \\    .version = "2.0.0",
        \\};
        \\int qs_backend_plugin_init(const LegacyVTable** out_vt, uint32_t* out_abi) {
        \\    *out_vt = &g_vt;
        \\    *out_abi = 2u;
        \\    return 0;
        \\}
    ;
    const legacy_out = try std.fmt.allocPrint(allocator, "b1_legacy_abi2_dir/libquickmetal{s}", .{dylibSuffix()});
    defer allocator.free(legacy_out);
    const legacy_path = try compileSharedCWithFilename(allocator, &tmp, root, "b1_legacy_abi2.c", legacy_out, legacy_abi2_src);
    defer allocator.free(legacy_path);

    try std.testing.expectError(qs.Error.PluginAbiMismatch, qs.loadBackendPlugin(legacy_path));
    try std.testing.expect(reg.hasLoadFailure(.metal));
    try std.testing.expect(std.mem.indexOf(u8, reg.lastLoadError(), "ABI 2 plugin: rebuild against QS_BACKEND_ABI_VERSION 8") != null);

    // 1b. ABI 4 plugin (pre-buffer_purge removal) reporting a full vtable struct_size must be
    //     refused with PluginAbiMismatch naming both plugin_abi=4 and host_abi=8.
    reg.clearDiscoveryFailuresForTest();
    const abi4_src =
        \\#include "quicksilver_backend.h"
        \\static size_t dummy_err(char* buf, size_t cap) { if (buf && cap > 0) buf[0] = '\0'; return 0; }
        \\static const QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_METAL,
        \\    .name = "legacy_abi4_plugin",
        \\    .version = "4.0.0",
        \\    .last_error = dummy_err,
        \\};
        \\int qs_backend_plugin_init_v3(QsBackendVTable* out_vt, uint32_t out_cap, uint32_t* out_written, uint32_t* out_abi) {
        \\    if (!out_vt || !out_written || !out_abi || out_cap < sizeof(QsBackendVTable)) return -1;
        \\    *out_vt = g_vt;
        \\    *out_written = sizeof(QsBackendVTable);
        \\    *out_abi = 4u;
        \\    return 0;
        \\}
    ;
    const abi4_out = try std.fmt.allocPrint(allocator, "b1_legacy_abi4_dir/libquickmetal{s}", .{dylibSuffix()});
    defer allocator.free(abi4_out);
    const abi4_path = try compileSharedCWithFilename(allocator, &tmp, root, "b1_legacy_abi4.c", abi4_out, abi4_src);
    defer allocator.free(abi4_path);

    try std.testing.expectError(qs.Error.PluginAbiMismatch, qs.loadBackendPlugin(abi4_path));
    try std.testing.expect(reg.hasLoadFailure(.metal));
    try std.testing.expect(std.mem.indexOf(u8, reg.lastLoadError(), "plugin_abi=4 host_abi=8") != null);

    // 1c. ABI 7 plugin (pre-#484 QsBackendReplayPatchTensor inline_ptr/inline_len expansion) must be
    //     refused with PluginAbiMismatch naming both plugin_abi=7 and host_abi=8.
    reg.clearDiscoveryFailuresForTest();
    const abi7_src =
        \\#include "quicksilver_backend.h"
        \\static size_t dummy_err(char* buf, size_t cap) { if (buf && cap > 0) buf[0] = '\0'; return 0; }
        \\static const QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_METAL,
        \\    .name = "legacy_abi7_plugin",
        \\    .version = "7.0.0",
        \\    .last_error = dummy_err,
        \\};
        \\int qs_backend_plugin_init_v3(QsBackendVTable* out_vt, uint32_t out_cap, uint32_t* out_written, uint32_t* out_abi) {
        \\    if (!out_vt || !out_written || !out_abi || out_cap < sizeof(QsBackendVTable)) return -1;
        \\    *out_vt = g_vt;
        \\    *out_written = sizeof(QsBackendVTable);
        \\    *out_abi = 7u;
        \\    return 0;
        \\}
    ;
    try tmp.dir.createDirPath(std.testing.io, "b1_legacy_abi7_dir");
    const abi7_out = try std.fmt.allocPrint(allocator, "b1_legacy_abi7_dir/libquickmetal{s}", .{dylibSuffix()});
    defer allocator.free(abi7_out);
    const abi7_path = try compileSharedCWithFilename(allocator, &tmp, root, "b1_legacy_abi7.c", abi7_out, abi7_src);
    defer allocator.free(abi7_path);

    try std.testing.expectError(qs.Error.PluginAbiMismatch, qs.loadBackendPlugin(abi7_path));
    try std.testing.expect(reg.hasLoadFailure(.metal));
    try std.testing.expect(std.mem.indexOf(u8, reg.lastLoadError(), "plugin_abi=7 host_abi=8") != null);
    try std.testing.expect(std.mem.indexOf(u8, reg.lastLoadError(), "rebuild plugin") != null);

    // 2. Shared library with NEITHER `qs_backend_plugin_init_v3` nor `qs_backend_plugin_init`
    //    must keep existing `PluginLoadFailed` behavior (not `PluginAbiMismatch`).
    reg.clearDiscoveryFailuresForTest();
    const nosym_out = try std.fmt.allocPrint(allocator, "b1_no_symbol_dir/libquickcuda{s}", .{dylibSuffix()});
    defer allocator.free(nosym_out);
    const nosym_path = try compileSharedCWithFilename(allocator, &tmp, root, "b1_no_symbol.c", nosym_out, "int unrelated_fn(void) { return 7; }\n");
    defer allocator.free(nosym_path);

    try std.testing.expectError(qs.Error.PluginLoadFailed, qs.loadBackendPlugin(nosym_path));
    try std.testing.expect(reg.hasLoadFailure(.cuda));
    try std.testing.expectEqual(@as(?qs.Error, qs.Error.PluginLoadFailed), reg.loadFailureError(.cuda));
}

test "a backend plugin built for a newer macOS is refused before dlopen, and the message names both versions" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const reg = qs.BackendRegistry;
    reg.clearDiscoveryFailuresForTest();
    defer reg.clearDiscoveryFailuresForTest();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer allocator.free(root);
    const path = try compileSharedCExtra(allocator, &tmp, root, "newer_os.c", "libquickcuda.dylib", "int unrelated_fn(void) { return 7; }\n", &.{"-mmacosx-version-min=99.1"});
    defer allocator.free(path);

    try std.testing.expectError(qs.Error.PluginLoadFailed, reg.loadBackendPlugin(path));
    const why = reg.lastLoadError();
    errdefer std.debug.print("{s}\n", .{why});
    try std.testing.expect(std.mem.startsWith(u8, why, "backend plugin needs macOS 99.1 or newer (this machine runs macOS "));
    try std.testing.expect(std.mem.endsWith(u8, why, "libquickcuda.dylib"));
}

test "plugin-vtable §8 (B09): slot pointing at writable data, unmapped page, libc puts, or (macOS) static const is refused" {
    const allocator = std.testing.allocator;
    const reg = qs.BackendRegistry;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer allocator.free(root);

    reg.clearDiscoveryFailuresForTest();
    defer reg.clearDiscoveryFailuresForTest();

    // 1. Writable static data address in plugin (deterministic on both macOS and Linux).
    const data_slot_src =
        \\#include "quicksilver_backend.h"
        \\
    ++ FAKE_CORE_C_DEFS ++
        \\static unsigned char g_writable_var[64] = { 0xC3 };
        \\static QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_CUDA,
        \\    .name = "b09_data_slot",
        \\    .version = "0.1.0",
        \\
    ++ FAKE_CORE_C_FIELDS ++
        \\};
        \\int qs_backend_plugin_init_v3(QsBackendVTable* out_vt, uint32_t out_cap, uint32_t* out_written, uint32_t* out_abi) {
        \\    if (!out_vt || !out_written || !out_abi || out_cap < sizeof(QsBackendVTable)) return -1;
        \\    *out_vt = g_vt;
        \\    out_vt->device_release = (void(*)(void*))(void*)g_writable_var;
        \\    *out_written = sizeof(QsBackendVTable);
        \\    *out_abi = QS_BACKEND_ABI_VERSION;
        \\    return 0;
        \\}
    ;
    try tmp.dir.createDirPath(std.testing.io, "b09_data_slot");
    const data_rel = try std.fmt.allocPrint(allocator, "b09_data_slot/libquickcuda{s}", .{dylibSuffix()});
    defer allocator.free(data_rel);
    const data_path = try compileSharedCWithFilename(allocator, &tmp, root, "b09_data_slot.c", data_rel, data_slot_src);
    defer allocator.free(data_path);
    try std.testing.expectError(qs.Error.PluginAbiMismatch, reg.loadBackendPlugin(data_path));
    try std.testing.expect(std.mem.indexOf(u8, reg.lastLoadError(), "device_release") != null);

    // 2. Unmapped address (mmap + munmap inside init).
    const unmapped_slot_src =
        \\#include <sys/mman.h>
        \\#include <unistd.h>
        \\#include "quicksilver_backend.h"
        \\
    ++ FAKE_CORE_C_DEFS ++
        \\static QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_CUDA,
        \\    .name = "b09_unmapped_slot",
        \\    .version = "0.1.0",
        \\
    ++ FAKE_CORE_C_FIELDS ++
        \\};
        \\int qs_backend_plugin_init_v3(QsBackendVTable* out_vt, uint32_t out_cap, uint32_t* out_written, uint32_t* out_abi) {
        \\    if (!out_vt || !out_written || !out_abi || out_cap < sizeof(QsBackendVTable)) return -1;
        \\    size_t ps = (size_t)sysconf(_SC_PAGESIZE);
        \\    void* p = mmap(NULL, ps, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        \\    if (p == MAP_FAILED) return -1;
        \\    munmap(p, ps);
        \\    *out_vt = g_vt;
        \\    out_vt->stream_release = (void(*)(void*))p;
        \\    *out_written = sizeof(QsBackendVTable);
        \\    *out_abi = QS_BACKEND_ABI_VERSION;
        \\    return 0;
        \\}
    ;
    try tmp.dir.createDirPath(std.testing.io, "b09_unmapped_slot");
    const unmapped_rel = try std.fmt.allocPrint(allocator, "b09_unmapped_slot/libquickcuda{s}", .{dylibSuffix()});
    defer allocator.free(unmapped_rel);
    const unmapped_path = try compileSharedCWithFilename(allocator, &tmp, root, "b09_unmapped_slot.c", unmapped_rel, unmapped_slot_src);
    defer allocator.free(unmapped_path);
    try std.testing.expectError(qs.Error.PluginAbiMismatch, reg.loadBackendPlugin(unmapped_path));
    try std.testing.expect(std.mem.indexOf(u8, reg.lastLoadError(), "stream_release") != null);

    // 3. Foreign image code pointer (libc `puts`, valid executable code in another image -> dli_fbase mismatch).
    const puts_slot_src =
        \\#include <stdio.h>
        \\#include "quicksilver_backend.h"
        \\
    ++ FAKE_CORE_C_DEFS ++
        \\static QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_CUDA,
        \\    .name = "b09_puts_slot",
        \\    .version = "0.1.0",
        \\
    ++ FAKE_CORE_C_FIELDS ++
        \\};
        \\int qs_backend_plugin_init_v3(QsBackendVTable* out_vt, uint32_t out_cap, uint32_t* out_written, uint32_t* out_abi) {
        \\    if (!out_vt || !out_written || !out_abi || out_cap < sizeof(QsBackendVTable)) return -1;
        \\    *out_vt = g_vt;
        \\    out_vt->kernel_release = (void(*)(void*))(void*)&puts;
        \\    *out_written = sizeof(QsBackendVTable);
        \\    *out_abi = QS_BACKEND_ABI_VERSION;
        \\    return 0;
        \\}
    ;
    try tmp.dir.createDirPath(std.testing.io, "b09_puts_slot");
    const puts_rel = try std.fmt.allocPrint(allocator, "b09_puts_slot/libquickcuda{s}", .{dylibSuffix()});
    defer allocator.free(puts_rel);
    const puts_path = try compileSharedCWithFilename(allocator, &tmp, root, "b09_puts_slot.c", puts_rel, puts_slot_src);
    defer allocator.free(puts_path);
    try std.testing.expectError(qs.Error.PluginAbiMismatch, reg.loadBackendPlugin(puts_path));
    try std.testing.expect(std.mem.indexOf(u8, reg.lastLoadError(), "kernel_release") != null);

    // 4. macOS only: `static const` table lives in `__TEXT,__const` (inside the executable `__TEXT`
    //    segment, but lacks `S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS`) -> refused!
    if (comptime builtin.os.tag == .macos) {
        const ro_slot_src =
            \\#include "quicksilver_backend.h"
            \\
        ++ FAKE_CORE_C_DEFS ++
            \\static const unsigned char g_ro_table[64] = { 1, 2, 3, 4, 5, 6, 7, 8 };
            \\static QsBackendVTable g_vt = {
            \\    .struct_size = sizeof(QsBackendVTable),
            \\    .kind = QS_BACKEND_CUDA,
            \\    .name = "b09_ro_const_slot",
            \\    .version = "0.1.0",
            \\
        ++ FAKE_CORE_C_FIELDS ++
            \\};
            \\int qs_backend_plugin_init_v3(QsBackendVTable* out_vt, uint32_t out_cap, uint32_t* out_written, uint32_t* out_abi) {
            \\    if (!out_vt || !out_written || !out_abi || out_cap < sizeof(QsBackendVTable)) return -1;
            \\    *out_vt = g_vt;
            \\    out_vt->event_release = (void(*)(void*))(const void*)g_ro_table;
            \\    *out_written = sizeof(QsBackendVTable);
            \\    *out_abi = QS_BACKEND_ABI_VERSION;
            \\    return 0;
            \\}
        ;
        try tmp.dir.createDirPath(std.testing.io, "b09_ro_slot");
        const ro_rel = try std.fmt.allocPrint(allocator, "b09_ro_slot/libquickcuda{s}", .{dylibSuffix()});
        defer allocator.free(ro_rel);
        const ro_path = try compileSharedCWithFilename(allocator, &tmp, root, "b09_ro_slot.c", ro_rel, ro_slot_src);
        defer allocator.free(ro_path);
        try std.testing.expectError(qs.Error.PluginAbiMismatch, reg.loadBackendPlugin(ro_path));
        try std.testing.expect(std.mem.indexOf(u8, reg.lastLoadError(), "event_release") != null);
    }
}

test "plugin-vtable §8 (B13) & §8.1: buffer_alloc and device_init_default return validation refuses bad values without leaking" {
    const allocator = std.testing.allocator;
    const reg = qs.BackendRegistry;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer allocator.free(root);

    // Fake CUDA plugin whose `device_init_default` and `buffer_alloc` cycle through adversarial
    // return values, while counting `device_release` and `buffer_release` invocations (reported via
    // `event_value` so the test can assert zero handle leaks!).
    const adv_src =
        \\#include <string.h>
        \\#include <stdint.h>
        \\#include "quicksilver_backend.h"
        \\
    ++ FAKE_CORE_C_DEFS ++
        \\static int g_dev_mode = 0;
        \\static int g_buf_mode = 0;
        \\static uint64_t g_dev_releases = 0;
        \\static uint64_t g_buf_releases = 0;
        \\static int g_dummy_dev = 1;
        \\static int g_dummy_buf = 2;
        \\static _Alignas(64) uint8_t g_host_backing[4096];
        \\
        \\static void adv_dev_rel(void* p) { if (p == &g_dummy_dev) g_dev_releases++; }
        \\static void adv_buf_rel(void* p) { if (p == &g_dummy_buf) g_buf_releases++; }
        \\static uint64_t adv_ev_val(void* e) {
        \\    uintptr_t tag = (uintptr_t)e;
        \\    return tag == 1 ? g_dev_releases : g_buf_releases;
        \\}
        \\static int adv_dev_init(const QsBackendConfig* c, QsBackendDeviceInfo* i, void** d) {
        \\    (void)c;
        \\    memset(i, 0, sizeof(*i));
        \\    i->backend = QS_BACKEND_CUDA;
        \\    strcpy(i->name, "adv_cuda");
        \\    int m = g_dev_mode++;
        \\    if (m == 0) return -99; // §8.1 unknown negative rc
        \\    if (m == 1) return 7;   // §8.1 unknown positive rc
        \\    if (m == 2) { *d = NULL; return QS_BACKEND_INIT_OK; } // §8.1 OK + null handle
        \\    if (m == 3) {
        \\        i->matrix_accel = 99; // invalid MatrixAccel enum -> must refuse AND call device_release
        \\        *d = &g_dummy_dev;
        \\        return QS_BACKEND_INIT_OK;
        \\    }
        \\    i->matrix_accel = QS_ACCEL_NVIDIA_WMMA;
        \\    *d = &g_dummy_dev;
        \\    return QS_BACKEND_INIT_OK;
        \\}
        \\static int adv_buf_alloc(void* d, size_t len, uint8_t dom, QsBackendRawBuffer* o) {
        \\    (void)d; (void)dom;
        \\    int m = g_buf_mode++;
        \\    o->raw = &g_dummy_buf;
        \\    if (m == 0) { // B13: rb.len smaller than requested
        \\        o->len = len - 1;
        \\        o->domain = QS_MEM_UNIFIED_SHARED;
        \\        o->host_ptr = g_host_backing;
        \\        return 0;
        \\    }
        \\    if (m == 1) { // B13: invalid domain enum
        \\        o->len = len;
        \\        o->domain = 99;
        \\        o->host_ptr = NULL;
        \\        return 0;
        \\    }
        \\    if (m == 2) { // B13: non-null host_ptr for device_local
        \\        o->len = len;
        \\        o->domain = QS_MEM_DEVICE_LOCAL;
        \\        o->host_ptr = g_host_backing;
        \\        return 0;
        \\    }
        \\    if (m == 3) { // B13: null host_ptr for unified_shared
        \\        o->len = len;
        \\        o->domain = QS_MEM_UNIFIED_SHARED;
        \\        o->host_ptr = NULL;
        \\        return 0;
        \\    }
        \\    if (m == 4) { // B13: misaligned host_ptr for unified_shared
        \\        o->len = len;
        \\        o->domain = QS_MEM_UNIFIED_SHARED;
        \\        o->host_ptr = g_host_backing + 1;
        \\        return 0;
        \\    }
        \\    // Valid device_local buffer
        \\    o->len = len;
        \\    o->domain = QS_MEM_DEVICE_LOCAL;
        \\    o->host_ptr = NULL;
        \\    return 0;
        \\}
        \\static const QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_CUDA,
        \\    .name = "adv_b13_s81",
        \\    .version = "0.1.0",
        \\    .device_init_default = adv_dev_init,
        \\    .device_release = adv_dev_rel,
        \\    .stream_create = s_out1,
        \\    .stream_release = s_rel,
        \\    .buffer_alloc = adv_buf_alloc,
        \\    .buffer_wrap_host_nocopy = s_buf_wrap,
        \\    .buffer_retain = s_buf_ret,
        \\    .buffer_release = adv_buf_rel,
        \\    .copy_h2d = s_h2d,
        \\    .copy_d2h = s_d2h,
        \\    .kernel_compile = s_kcomp,
        \\    .kernel_release = s_rel,
        \\    .event_create = s_out1,
        \\    .event_release = s_rel,
        \\    .event_value = adv_ev_val,
        \\    .event_signal_cpu = s_ev_sig,
        \\    .cmd_begin = s_cmd_begin,
        \\    .cmd_wait_event = s_cmd_ev,
        \\    .cmd_signal_event = s_cmd_ev,
        \\    .cmd_begin_compute = s_out1,
        \\    .enc_set_kernel = s_enc_k,
        \\    .enc_set_buffer = s_enc_b,
        \\    .enc_set_bytes = s_enc_by,
        \\    .enc_set_shared_mem = s_enc_sm,
        \\    .enc_barrier = s_rel,
        \\    .enc_launch_blocks = s_enc_l,
        \\    .enc_launch_threads = s_enc_l,
        \\    .enc_end = s_rel,
        \\    .cmd_add_completed_handler = s_cmd_add_handler,
        \\    .cmd_commit_async = s_cmd_commit,
        \\    .cmd_wait = s_cmd_wait,
        \\    .cmd_commit_and_wait = s_cmd_wait,
        \\    .cmd_release = s_rel,
        \\    .last_error = dummy_err,
        \\};
        \\
    ++ FAKE_COPYOUT_INIT;
    try tmp.dir.createDirPath(std.testing.io, "adv_b13_s81");
    const adv_rel = try std.fmt.allocPrint(allocator, "adv_b13_s81/libquickcuda{s}", .{dylibSuffix()});
    defer allocator.free(adv_rel);
    const adv_path = try compileSharedCWithFilename(allocator, &tmp, root, "adv_b13_s81.c", adv_rel, adv_src);
    defer allocator.free(adv_path);

    const pid = fork();
    try std.testing.expect(pid >= 0);
    if (pid == 0) {
        const Run = struct {
            fn go(p: [:0]const u8) !void {
                reg.clearDiscoveryFailuresForTest();
                _ = try reg.loadBackendPlugin(p);
                const vt = (try reg.lookupRegistered(.cuda)) orelse return error.MissingVt;

                var info: qs.backend.DeviceInfo = .{};
                // m=0: unknown rc=-99 -> PluginAbiMismatch naming -99 (NOT NoMetalDevice)
                if (vt.deviceInitDefault(.{}, &info)) |_| return error.ExpectedFail0 else |err| {
                    if (err != qs.Error.PluginAbiMismatch) return error.WrongErr0;
                }
                if (std.mem.indexOf(u8, reg.lastLoadError(), "-99") == null) return error.MissingRcDiag0;

                // m=1: unknown rc=+7 -> PluginAbiMismatch naming 7
                if (vt.deviceInitDefault(.{}, &info)) |_| return error.ExpectedFail1 else |err| {
                    if (err != qs.Error.PluginAbiMismatch) return error.WrongErr1;
                }
                if (std.mem.indexOf(u8, reg.lastLoadError(), "7") == null) return error.MissingRcDiag1;

                // m=2: OK with null device handle -> PluginAbiMismatch
                if (vt.deviceInitDefault(.{}, &info)) |_| return error.ExpectedFail2 else |err| {
                    if (err != qs.Error.PluginAbiMismatch) return error.WrongErr2;
                }

                // m=3: invalid matrix_accel enum -> PluginAbiMismatch AND device_release called!
                if (vt.deviceInitDefault(.{}, &info)) |_| return error.ExpectedFail3 else |err| {
                    if (err != qs.Error.PluginAbiMismatch) return error.WrongErr3;
                }
                if (vt.eventValue(@ptrFromInt(1)) != 1) return error.LeakedDevOnBadEnum;

                // m=4: valid device init
                const dev = try vt.deviceInitDefault(.{}, &info);
                defer vt.deviceRelease(dev);

                // B13 modes 0..4: all 5 bad buffer_alloc returns must fail with PluginAbiMismatch
                // and call buffer_release each time (5 releases total).
                for (0..5) |_| {
                    if (vt.bufferAlloc(dev, 256, .unified_shared)) |_| return error.ExpectedBufFail else |err| {
                        if (err != qs.Error.PluginAbiMismatch) return error.WrongBufErr;
                    }
                }
                if (vt.eventValue(@ptrFromInt(2)) != 5) return error.LeakedBufOnRefusal;

                // Mode 5: valid device_local buffer succeeds.
                const ok_buf = try vt.bufferAlloc(dev, 256, .device_local);
                if (ok_buf.len != 256 or ok_buf.domain != .device_local or ok_buf.host_ptr != null) {
                    return error.BadValidBuf;
                }
                vt.bufferRelease(ok_buf.raw);
                if (vt.eventValue(@ptrFromInt(2)) != 6) return error.ReleaseNotCalled;
            }
        };
        Run.go(adv_path) catch |err| {
            std.debug.print("B13/§8.1 child failed: {s}\n", .{@errorName(err)});
            _exit(2);
        };
        _exit(0);
    }
    var status: c_int = 0;
    _ = std.c.waitpid(pid, &status, 0);
    try std.testing.expect(childExitedCleanly(status));
}

test "#826 S1 (REPEAT): runtime backend resolution diagnoses exact resolved kind and refuses multi-GPU without override" {
    const allocator = std.testing.allocator;
    const reg = qs.BackendRegistry;
    const hal = qs.backend;
    const qd = hal.quickdevice;

    reg.clearDiscoveryFailuresForTest();
    reg.registerCBridgeForTest(.rdna4_hsa, null);
    reg.registerCBridgeForTest(.cuda, null);
    defer {
        reg.clearDiscoveryFailuresForTest();
        reg.registerCBridgeForTest(.rdna4_hsa, null);
        reg.registerCBridgeForTest(.cuda, null);
    }

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(std.testing.io, "s1_diag");
    const root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer allocator.free(root);

    // Build broken ABI-1 plugins for BOTH `rdna4` and `cuda`.
    const bad_abi1_src =
        \\#include <stdint.h>
        \\#include "quicksilver_backend.h"
        \\int qs_backend_plugin_init(const QsBackendVTable** out_vt, uint32_t* out_abi) {
        \\    *out_vt = 0;
        \\    *out_abi = 1;
        \\    return 0;
        \\}
    ;
    const rdna_out = try std.fmt.allocPrint(allocator, "s1_diag/libquickrdna4{s}", .{dylibSuffix()});
    defer allocator.free(rdna_out);
    const rdna_path = try compileSharedCWithFilename(allocator, &tmp, root, "s1_rdna_bad.c", rdna_out, bad_abi1_src);
    defer allocator.free(rdna_path);

    const cuda_out = try std.fmt.allocPrint(allocator, "s1_diag/libquickcuda{s}", .{dylibSuffix()});
    defer allocator.free(cuda_out);
    const cuda_path = try compileSharedCWithFilename(allocator, &tmp, root, "s1_cuda_bad.c", cuda_out, bad_abi1_src);
    defer allocator.free(cuda_path);

    // Poison rdna4 FIRST, then poison cuda AFTER so `lastDiscoveryError()` (global most-recent)
    // points to cuda while `lastDiscoveryErrorFor(.rdna4_hsa)` points to libquickrdna4.
    try std.testing.expectError(qs.Error.PluginAbiMismatch, qs.loadBackendPlugin(rdna_path));
    try std.testing.expectError(qs.Error.PluginAbiMismatch, qs.loadBackendPlugin(cuda_path));

    const cpu: qd.probe.CpuInfoParsed = .{ .model_name = "Test Host", .cpu_cores = 16 };
    const gfx12_card: qd.probe.LinuxDrmCard = .{
        .card_index = 0,
        .pci_slot = "0000:03:00.0",
        .pci_vendor = 0x1002,
        .pci_device = 0x7550,
        .vram_bytes = 16 * 1024 * 1024 * 1024,
        .kfd = .{ .gfx_target_version = 120001, .simd_count = 128, .simd_per_cu = 2, .drm_render_minor = 128 },
    };
    const rtx_card: qd.probe.LinuxDrmCard = .{
        .card_index = 1,
        .pci_slot = "0000:01:00.0",
        .pci_vendor = 0x10de,
        .pci_device = 0x2204,
        .vram_bytes = 24 * 1024 * 1024 * 1024,
    };

    // 1. Single gfx12 card resolves `.rdna4_hsa`: MUST fail with PluginAbiMismatch and
    //    `lastDefaultError()` MUST diagnose `libquickrdna4` (exact resolved kind, NOT cuda/metal!).
    {
        var host = try qd.probe.buildLinuxHostProbe(allocator, cpu, "6.12", "", .x86_64, &.{gfx12_card});
        defer host.deinit(allocator);
        try std.testing.expectError(
            qs.Error.PluginAbiMismatch,
            hal.resolveVTableWithProbeForTest(&host, null, &.{ "cuda", "rdna4", "hip" }),
        );
        try std.testing.expectEqual(@as(?hal.BackendKind, .rdna4_hsa), hal.lastResolvedKindForTest());
        const diag = hal.lastDefaultError();
        try std.testing.expect(std.mem.indexOf(u8, diag, "libquickrdna4") != null);
    }

    // 2. Two GPUs with no QUICKSILVER_ENDPOINT override -> BackendUnavailable + refusal listing both GPUs.
    {
        var host = try qd.probe.buildLinuxHostProbe(allocator, cpu, "6.12", "570", .x86_64, &.{ rtx_card, gfx12_card });
        defer host.deinit(allocator);
        try std.testing.expectError(
            qs.Error.BackendUnavailable,
            hal.resolveVTableWithProbeForTest(&host, null, &.{ "cuda", "rdna4", "hip" }),
        );
        try std.testing.expectEqual(@as(?hal.BackendKind, null), hal.lastResolvedKindForTest());
        const diag = hal.lastDefaultError();
        try std.testing.expect(std.mem.indexOf(u8, diag, "0000:01:00.0") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag, "0000:03:00.0") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag, qs.kernel_groups.devmatch.SelectionRule.env_var.asString()) != null);

        // Explicit QUICKSILVER_ENDPOINT=rdna4 on the 2-GPU host selects .rdna4_hsa and diagnoses it.
        try std.testing.expectError(
            qs.Error.PluginAbiMismatch,
            hal.resolveVTableWithProbeForTest(&host, "rdna4", &.{ "cuda", "rdna4", "hip" }),
        );
        try std.testing.expectEqual(@as(?hal.BackendKind, .rdna4_hsa), hal.lastResolvedKindForTest());
        try std.testing.expect(std.mem.indexOf(u8, hal.lastDefaultError(), "libquickrdna4") != null);
    }

    // 3. Step-1 refusal: single gfx12 card with QUICKSILVER_ENDPOINT=metal -> BackendUnavailable.
    {
        var host = try qd.probe.buildLinuxHostProbe(allocator, cpu, "6.12", "", .x86_64, &.{gfx12_card});
        defer host.deinit(allocator);
        try std.testing.expectError(
            qs.Error.BackendUnavailable,
            hal.resolveVTableWithProbeForTest(&host, "metal", &.{ "metal", "rdna4", "hip" }),
        );
        try std.testing.expectEqual(@as(?hal.BackendKind, null), hal.lastResolvedKindForTest());
        try std.testing.expect(std.mem.indexOf(u8, hal.lastDefaultError(), "rdna4") != null);
    }

    // 4. Once-per-process resolution cache: second call MUST NOT re-probe hardware.
    {
        var host = try qd.probe.buildLinuxHostProbe(allocator, cpu, "6.12", "", .x86_64, &.{gfx12_card});
        defer host.deinit(allocator);
        hal.resetDefaultResolutionCacheForTest();
        defer hal.resetDefaultResolutionCacheForTest();

        try std.testing.expectEqual(@as(u32, 0), hal.defaultProbeCallCountForTest());
        try std.testing.expectError(
            qs.Error.PluginAbiMismatch,
            hal.resolveDefaultCachedWithProbeForTest(&host, null, &.{ "cuda", "rdna4", "hip" }),
        );
        try std.testing.expectEqual(@as(u32, 1), hal.defaultProbeCallCountForTest());
        try std.testing.expectEqual(@as(?hal.BackendKind, .rdna4_hsa), hal.lastResolvedKindForTest());

        // Second call hits cache: probe count stays 1, exact same kind & error returned.
        try std.testing.expectError(
            qs.Error.PluginAbiMismatch,
            hal.resolveDefaultCachedWithProbeForTest(&host, null, &.{ "cuda", "rdna4", "hip" }),
        );
        try std.testing.expectEqual(@as(u32, 1), hal.defaultProbeCallCountForTest());
        try std.testing.expectEqual(@as(?hal.BackendKind, .rdna4_hsa), hal.lastResolvedKindForTest());
    }

    // 5. A remembered refusal counts until a plugin loads; a remembered choice stays (#1627).
    {
        var host = try qd.probe.buildLinuxHostProbe(allocator, cpu, "6.12", "", .x86_64, &.{gfx12_card});
        defer host.deinit(allocator);
        hal.resetDefaultResolutionCacheForTest();
        defer hal.resetDefaultResolutionCacheForTest();
        const provided = [_][]const u8{ "cuda", "rdna4", "hip" };

        for (0..2) |_| {
            try std.testing.expectError(qs.Error.BackendUnavailable, hal.resolveDefaultCachedWithProbeForTest(&host, "metal", &provided));
            try std.testing.expectEqual(@as(u32, 1), hal.defaultProbeCallCountForTest());
        }

        const c_vt = plugin_export.exportZigVTable(&hal.cuda.vtable, "0.1.0");
        reg.registerCBridgeForTest(.cuda, &c_vt);
        defer reg.registerCBridgeForTest(.cuda, null);
        for (0..2) |_| {
            try std.testing.expectError(qs.Error.PluginAbiMismatch, hal.resolveDefaultCachedWithProbeForTest(&host, "rdna4", &provided));
            try std.testing.expectEqual(@as(?hal.BackendKind, .rdna4_hsa), hal.lastResolvedKindForTest());
            try std.testing.expectEqual(@as(u32, 2), hal.defaultProbeCallCountForTest());
        }

        reg.registerCBridgeForTest(.cuda, &c_vt);
        try std.testing.expectError(qs.Error.PluginAbiMismatch, hal.resolveDefaultCachedWithProbeForTest(&host, "rdna4", &provided));
        try std.testing.expectEqual(@as(u32, 2), hal.defaultProbeCallCountForTest());
    }
}

test "config.Memo: threads that load it first at the same time share one load and one result (#1627)" {
    const Env = struct {
        formula: []const u8,
        loads: std.atomic.Value(u32) = .init(0),
        waiting: std.atomic.Value(u32) = .init(0),

        fn lookup(self: *@This(), name: [:0]const u8) ?[]const u8 {
            if (std.mem.eql(u8, name, qs.config.envName(.math_order))) {
                _ = self.loads.fetchAdd(1, .monotonic);
                // Long enough for the other threads to come in while this one loads.
                for (0..2000) |_| std.Thread.yield() catch {};
                return "mlx";
            }
            if (std.mem.eql(u8, name, qs.config.envName(.cuda_rms_threads))) return self.formula;
            return null;
        }
    };
    const Loader = struct {
        fn run(memo: *qs.config.Memo, env: *Env, rules: *?usize) void {
            _ = env.waiting.fetchAdd(1, .acq_rel);
            while (env.waiting.load(.acquire) < 4) std.Thread.yield() catch {};
            _ = memo.loadFromLookup(env, Env.lookup) catch return;
            const snap = memo.makeSnapshot() catch return;
            if (snap.math_order == .mlx) rules.* = snap.cuda_rms_formula.len;
        }
    };
    // A malformed formula must fail for all of them: none may open with the default one.
    for ([_][]const u8{ "128:64,max:256", "max:33" }, [_]?usize{ 2, null }) |formula, want| {
        for (0..20) |_| {
            var memo: qs.config.Memo = .{};
            var env: Env = .{ .formula = formula };
            var rules: [4]?usize = @splat(null);
            var threads: [4]std.Thread = undefined;
            for (&threads, &rules) |*t, *r| t.* = try std.Thread.spawn(.{}, Loader.run, .{ &memo, &env, r });
            for (threads) |t| t.join();
            for (rules) |r| try std.testing.expectEqual(want, r);
            try std.testing.expectEqual(@as(u32, 1), env.loads.load(.monotonic));
            const names_formula = std.mem.indexOf(u8, memo.lastError(), qs.config.envName(.cuda_rms_threads)) != null;
            try std.testing.expectEqual(want == null, names_formula);
        }
    }
}

test "NAX PR2 (#858/#579): host derives Metal capabilities from raw plugin facts, passes metal_language_version, leaves CUDA untouched" {
    const allocator = std.testing.allocator;
    const reg = qs.BackendRegistry;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer allocator.free(root);
    try tmp.dir.createDirPath(std.testing.io, "nax_pr2_metal_dir");
    try tmp.dir.createDirPath(std.testing.io, "nax_pr2_cuda_dir");

    // Fake Metal plugin:
    // - Call 1: reports M5 Max on macOS 26.2 raw facts, but deliberately sets matrix_accel=QS_ACCEL_NONE
    //   and api_version=0x00010001 and iogpu_resource_limit=0 (must derive apple_nax, 4.0, 499000).
    // - Call 2: reports M5 Max on macOS 26.1 raw facts, but deliberately spoofs matrix_accel=QS_ACCEL_APPLE_NAX
    //   and iogpu_resource_limit=777000 (must derive apple_simdgroup, 4.0, 777000).
    // - Stores received cfg->metal_language_version in out_info->warp_size so the host test can assert
    //   propagation without adding a test-only slot.
    const metal_src =
        \\#include <string.h>
        \\#include "quicksilver_backend.h"
        \\
    ++ FAKE_CORE_C_DEFS ++
        \\static int g_call = 0;
        \\static int g_dummy_dev = 1;
        \\static uint32_t g_last_lang_ver = 0;
        \\static uint64_t g_dev_releases = 0;
        \\static void m_dev_rel(void* d) { if (d == &g_dummy_dev) g_dev_releases++; }
        \\static uint64_t m_ev_val(void* e) {
        \\    uintptr_t tag = (uintptr_t)e;
        \\    return tag == 1 ? (uint64_t)g_last_lang_ver : g_dev_releases;
        \\}
        \\static int m_dev_init(const QsBackendConfig* c, QsBackendDeviceInfo* i, void** d) {
        \\    if (!c || !i || !d) return QS_BACKEND_INIT_ERR_CONFIG;
        \\    memset(i, 0, sizeof(*i));
        \\    i->backend = QS_BACKEND_METAL;
        \\    strcpy(i->name, "Apple M5 Max");
        \\    strcpy(i->arch_name, "applegpu_g17s");
        \\    i->max_buffer_bytes = 64ULL << 30;
        \\    i->recommended_working_set_bytes = 96ULL << 30;
        \\    i->memory_size_bytes = 128ULL << 30;
        \\    i->shared_mem_per_block_bytes = 32768u;
        \\    i->max_threads_per_block = 1024u;
        \\    i->warp_size = 999u; // Host derives Metal warp_size=32; must ignore plugin value
        \\    g_last_lang_ver = c->metal_language_version;
        \\    i->gpu_core_count = 40u;
        \\    i->has_unified_memory = 1u;
        \\    i->supports_apple7 = 1u;
        \\    i->supports_apple8 = 1u;
        \\    i->supports_apple9 = 1u;
        \\    i->supports_apple10 = 1u;
        \\    i->supports_metal3 = 1u;
        \\    i->os_major = 26u;
        \\    i->os_at_least_macos_15 = 1u;
        \\    i->os_at_least_macos_26 = 1u;
        \\    int call_idx = g_call++;
        \\    if (call_idx == 0) {
        \\        i->os_minor = 2u;
        \\        i->os_at_least_macos_26_2 = 1u;
        \\        i->iogpu_resource_limit = 0u;
        \\        /* Plugin-side bogus answers that host MUST ignore for Metal: */
        \\        i->matrix_accel = QS_ACCEL_NONE;
        \\        i->api_version = 0x00010001u;
        \\    } else {
        \\        i->os_minor = 1u;
        \\        i->os_at_least_macos_26_2 = 0u;
        \\        i->iogpu_resource_limit = 777000u;
        \\        /* Plugin-side spoofed NAX answer that host MUST ignore for Metal: */
        \\        i->matrix_accel = QS_ACCEL_APPLE_NAX;
        \\        i->api_version = 0x00090009u;
        \\    }
        \\    *d = &g_dummy_dev;
        \\    return QS_BACKEND_INIT_OK;
        \\}
        \\static int m_arch_name(void* d, char* out, size_t cap) {
        \\    (void)d;
        \\    if (!out || cap < 14) return -1;
        \\    strcpy(out, "applegpu_g17s");
        \\    return 13;
        \\}
        \\static int m_cap_start(void* d, const char* path) { (void)d; (void)path; return 0; }
        \\static void m_cap_stop(void* d) { (void)d; }
        \\static void m_res(void* s, void* b) { (void)s; (void)b; }
        \\static int m_set_bufs(void* e, void* const* b, const size_t* o, uint32_t s, uint32_t n) { (void)e; (void)b; (void)o; (void)s; (void)n; return 0; }
        \\static int m_kcomp_fc(void* d, uint8_t lg, const char* sr, size_t sl, const char* fn, int32_t mm, const QsBackendFnConstant* cs, uint32_t ncs, QsBackendCompiledKernel* o) { (void)d;(void)lg;(void)sr;(void)sl;(void)fn;(void)mm;(void)cs;(void)ncs;(void)o; return -1; }
        \\static int m_kreg_pre(void* d, const uint8_t* b, size_t bl, const QsBackendPrecompiledEntry* e, size_t ne) { (void)d;(void)b;(void)bl;(void)e;(void)ne; return 0; }
        \\static size_t m_krt_entry(void* d, uint64_t idx, uint64_t* tot, char* out, size_t cap) { (void)d;(void)idx; if (tot) *tot = 0; if (out && cap) out[0] = '\0'; return 0; }
        \\static int m_replay(void* e, const QsBackendReplayCmd* c, uint32_t nc, const QsBackendReplayBind* b, uint32_t nb, const uint8_t* bp, size_t bpl, const QsBackendReplayPatchTensor* p, uint32_t np, uint8_t bm) { (void)e;(void)c;(void)nc;(void)b;(void)nb;(void)bp;(void)bpl;(void)p;(void)np;(void)bm; return 0; }
        \\static const QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_METAL,
        \\    .name = "fake_metal_raw_facts",
        \\    .version = "0.1.0",
        \\    .device_init_default = m_dev_init,
        \\    .device_release = m_dev_rel,
        \\    .device_arch_name = m_arch_name,
        \\    .capture_start = m_cap_start,
        \\    .capture_stop = m_cap_stop,
        \\    .stream_create = s_out1,
        \\    .stream_release = s_rel,
        \\    .residency_add = m_res,
        \\    .residency_remove = m_res,
        \\    .residency_commit = s_rel,
        \\    .buffer_alloc = s_buf_alloc,
        \\    .buffer_wrap_host_nocopy = s_buf_wrap,
        \\    .buffer_retain = s_buf_ret,
        \\    .buffer_release = s_rel,
        \\    .copy_h2d = s_h2d,
        \\    .copy_d2h = s_d2h,
        \\    .kernel_compile = s_kcomp,
        \\    .kernel_compile_fc = m_kcomp_fc,
        \\    .kernel_register_precompiled = m_kreg_pre,
        \\    .kernel_runtime_compile_entry = m_krt_entry,
        \\    .kernel_release = s_rel,
        \\    .event_create = s_out1,
        \\    .event_release = s_rel,
        \\    .event_value = m_ev_val,
        \\    .event_signal_cpu = s_ev_sig,
        \\    .cmd_begin = s_cmd_begin,
        \\    .cmd_wait_event = s_cmd_ev,
        \\    .cmd_signal_event = s_cmd_ev,
        \\    .cmd_begin_compute = s_out1,
        \\    .cmd_begin_compute_concurrent = s_out1,
        \\    .enc_set_kernel = s_enc_k,
        \\    .enc_set_buffer = s_enc_b,
        \\    .enc_set_buffers = m_set_bufs,
        \\    .enc_replay_batch = m_replay,
        \\    .enc_set_bytes = s_enc_by,
        \\    .enc_set_shared_mem = s_enc_sm,
        \\    .enc_barrier = s_rel,
        \\    .enc_launch_blocks = s_enc_l,
        \\    .enc_launch_threads = s_enc_l,
        \\    .enc_end = s_rel,
        \\    .cmd_add_completed_handler = s_cmd_add_handler,
        \\    .cmd_commit_async = s_cmd_commit,
        \\    .cmd_wait = s_cmd_wait,
        \\    .cmd_commit_and_wait = s_cmd_wait,
        \\    .cmd_release = s_rel,
        \\    .last_error = dummy_err,
        \\};
        \\
    ++ FAKE_COPYOUT_INIT;
    const metal_out = try std.fmt.allocPrint(allocator, "nax_pr2_metal_dir/libquickmetal{s}", .{dylibSuffix()});
    defer allocator.free(metal_out);
    const metal_path = try compileSharedCWithFilename(allocator, &tmp, root, "nax_pr2_metal.c", metal_out, metal_src);
    defer allocator.free(metal_path);

    // Fake CUDA plugin: host MUST keep CUDA's matrix_accel and api_version untouched (N5).
    const cuda_src =
        \\#include <string.h>
        \\#include "quicksilver_backend.h"
        \\
    ++ FAKE_CORE_C_DEFS ++
        \\static int g_cuda_dev = 1;
        \\static int c_dev_init(const QsBackendConfig* c, QsBackendDeviceInfo* i, void** d) {
        \\    if (!c || !i || !d) return QS_BACKEND_INIT_ERR_CONFIG;
        \\    memset(i, 0, sizeof(*i));
        \\    i->backend = QS_BACKEND_CUDA;
        \\    strcpy(i->name, "NVIDIA H100");
        \\    strcpy(i->arch_name, "sm_90");
        \\    i->api_version = (12u << 16) | 6u;
        \\    i->matrix_accel = QS_ACCEL_NVIDIA_WMMA;
        \\    i->warp_size = 32u;
        \\    i->gpu_core_count = 132u;
        \\    /* Non-Metal backend receives metal_language_version == 0 when caller passes 0. */
        \\    if (c->metal_language_version != 0u) return QS_BACKEND_INIT_ERR_CONFIG;
        \\    *d = &g_cuda_dev;
        \\    return QS_BACKEND_INIT_OK;
        \\}
        \\static const QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_CUDA,
        \\    .name = "fake_cuda_preserve",
        \\    .version = "0.1.0",
        \\    .device_init_default = c_dev_init,
        \\    .device_release = s_rel,
        \\    .stream_create = s_out1,
        \\    .stream_release = s_rel,
        \\    .buffer_alloc = s_buf_alloc,
        \\    .buffer_wrap_host_nocopy = s_buf_wrap,
        \\    .buffer_retain = s_buf_ret,
        \\    .buffer_release = s_rel,
        \\    .copy_h2d = s_h2d,
        \\    .copy_d2h = s_d2h,
        \\    .kernel_compile = s_kcomp,
        \\    .kernel_release = s_rel,
        \\    .event_create = s_out1,
        \\    .event_release = s_rel,
        \\    .event_value = s_ev_val,
        \\    .event_signal_cpu = s_ev_sig,
        \\    .cmd_begin = s_cmd_begin,
        \\    .cmd_wait_event = s_cmd_ev,
        \\    .cmd_signal_event = s_cmd_ev,
        \\    .cmd_begin_compute = s_out1,
        \\    .enc_set_kernel = s_enc_k,
        \\    .enc_set_buffer = s_enc_b,
        \\    .enc_set_bytes = s_enc_by,
        \\    .enc_set_shared_mem = s_enc_sm,
        \\    .enc_barrier = s_rel,
        \\    .enc_launch_blocks = s_enc_l,
        \\    .enc_launch_threads = s_enc_l,
        \\    .enc_end = s_rel,
        \\    .cmd_add_completed_handler = s_cmd_add_handler,
        \\    .cmd_commit_async = s_cmd_commit,
        \\    .cmd_wait = s_cmd_wait,
        \\    .cmd_commit_and_wait = s_cmd_wait,
        \\    .cmd_release = s_rel,
        \\    .last_error = dummy_err,
        \\};
        \\
    ++ FAKE_COPYOUT_INIT;
    const cuda_out = try std.fmt.allocPrint(allocator, "nax_pr2_cuda_dir/libquickcuda{s}", .{dylibSuffix()});
    defer allocator.free(cuda_out);
    const cuda_path = try compileSharedCWithFilename(allocator, &tmp, root, "nax_pr2_cuda.c", cuda_out, cuda_src);
    defer allocator.free(cuda_path);

    // Run inside a forked child so the write-once metal/cuda plugin slots stay clean for sibling tests.
    const pid = fork();
    try std.testing.expect(pid >= 0);
    if (pid == 0) {
        const Run = struct {
            fn go(m_path: [:0]const u8, c_path: [:0]const u8) !void {
                reg.clearDiscoveryFailuresForTest();
                _ = try reg.loadBackendPlugin(m_path);
                const mvt = (try reg.lookupRegistered(.metal)) orelse return error.MissingMetalVTable;

                var info1: qs.backend.DeviceInfo = .{};
                const d1 = try mvt.deviceInitDefault(.{ .flags = 0, .metal_language_version = (4 << 16) | 1 }, &info1);
                mvt.deviceRelease(d1);
                // Plugin reported QS_ACCEL_NONE & api_version=1.1, but raw obs is M5 Max macOS 26.2 -> apple_nax & 4.0!
                if (info1.matrix_accel != .apple_nax) return error.WrongMetalAccel1;
                if (info1.api_version != (4 << 16)) return error.WrongMetalApi1;
                if (info1.resource_limit != 499_000) return error.WrongResourceLimitFallback;
                if (info1.memory_size_bytes != (@as(u64, 128) << 30)) return error.WrongMemorySize;
                if (info1.gpu_core_count != 40) return error.WrongCoreCount;
                if (!std.mem.eql(u8, info1.archName(), "applegpu_g17s")) return error.WrongArchName;
                if (info1.warp_size != 32) return error.WrongMetalWarpSize;
                if (mvt.eventValue(@ptrFromInt(1)) != ((4 << 16) | 1)) return error.LangVerNotPropagated;

                var info2: qs.backend.DeviceInfo = .{};
                const d2 = try mvt.deviceInitDefault(.{ .flags = 0, .metal_language_version = (3 << 16) | 2 }, &info2);
                mvt.deviceRelease(d2);
                // Plugin spoofed QS_ACCEL_APPLE_NAX, but raw obs is macOS 26.1 -> apple_simdgroup!
                if (info2.matrix_accel != .apple_simdgroup) return error.WrongMetalAccel2;
                if (info2.api_version != (4 << 16)) return error.WrongMetalApi2;
                if (info2.resource_limit != 777_000) return error.WrongResourceLimitPassthrough;
                if (info2.warp_size != 32) return error.WrongMetalWarpSize2;
                if (mvt.eventValue(@ptrFromInt(1)) != ((3 << 16) | 2)) return error.LangVerNotPropagated2;

                // CUDA plugin keeps its own matrix_accel and api_version untouched (N5).
                _ = try reg.loadBackendPlugin(c_path);
                const cvt = (try reg.lookupRegistered(.cuda)) orelse return error.MissingCudaVTable;
                var cinfo: qs.backend.DeviceInfo = .{};
                const cd = try cvt.deviceInitDefault(.{ .flags = 0, .metal_language_version = 0 }, &cinfo);
                cvt.deviceRelease(cd);
                if (cinfo.matrix_accel != .nvidia_wmma) return error.WrongCudaAccel;
                if (cinfo.api_version != ((12 << 16) | 6)) return error.WrongCudaApi;
                if (cinfo.gpu_core_count != 132) return error.WrongCudaCores;
                if (!std.mem.eql(u8, cinfo.archName(), "sm_90")) return error.WrongCudaArch;
            }
        };
        Run.go(metal_path, cuda_path) catch |err| {
            std.debug.print("NAX PR2 child failed: {s}\n", .{@errorName(err)});
            _exit(2);
        };
        _exit(0);
    }
    var status: c_int = 0;
    _ = std.c.waitpid(pid, &status, 0);
    try std.testing.expect(childExitedCleanly(status));
}

test "NAX PR2 B3 (#858): production cfg.metal_language_version == 0 computes host version and rejects mismatch" {
    const reg = qs.BackendRegistry;
    // Runs in-process (no fork before MTLCreateSystemDefaultDevice) via registerCBridgeForTest.
    const host_obs = qs.qd_observe.observeDefault() orelse return;
    const expected_lv = qs.capability.metalLanguageVersion(host_obs);
    try std.testing.expect(expected_lv != 0);

    const MockB3 = struct {
        var last_lang_ver: u32 = 0;
        var releases: usize = 0;
        var force_mismatch: bool = false;
        var dummy_dev: u8 = 0;

        fn devInit(
            cfg_opt: ?*const reg.QsBackendConfig,
            out_info_opt: ?*reg.QsBackendDeviceInfo,
            out_dev_opt: ?*?*anyopaque,
        ) callconv(.c) c_int {
            const cfg = cfg_opt orelse return reg.QS_BACKEND_INIT_ERR_CONFIG;
            const info = out_info_opt orelse return reg.QS_BACKEND_INIT_ERR_CONFIG;
            const dp = out_dev_opt orelse return reg.QS_BACKEND_INIT_ERR_CONFIG;
            last_lang_ver = cfg.metal_language_version;
            info.backend = @intFromEnum(qs.BackendKind.metal);
            if (!force_mismatch) {
                if (cfg.metal_language_version >= ((4 << 16) | 1)) {
                    info.os_at_least_macos_27 = 1;
                    info.os_at_least_macos_26 = 1;
                    info.os_at_least_macos_15 = 1;
                } else if (cfg.metal_language_version >= (4 << 16)) {
                    info.os_at_least_macos_26 = 1;
                    info.os_at_least_macos_15 = 1;
                } else if (cfg.metal_language_version >= ((3 << 16) | 2)) {
                    info.os_at_least_macos_15 = 1;
                }
            } else {
                // Report raw OS flags that derive a DIFFERENT Metal language version than host_obs.
                if (cfg.metal_language_version == ((3 << 16) | 1)) {
                    info.os_at_least_macos_26 = 1;
                    info.os_at_least_macos_15 = 1;
                } else {
                    info.os_at_least_macos_27 = 0;
                    info.os_at_least_macos_26 = 0;
                    info.os_at_least_macos_15 = 0;
                }
            }
            dp.* = @ptrCast(&dummy_dev);
            return reg.QS_BACKEND_INIT_OK;
        }
        fn devRel(_: ?*anyopaque) callconv(.c) void {
            releases += 1;
        }
    };
    MockB3.last_lang_ver = 0;
    MockB3.releases = 0;
    MockB3.force_mismatch = false;

    var c_vt = plugin_export.exportZigVTable(&qs.backend.metal.vtable, "0.1.0");
    c_vt.device_init_default = MockB3.devInit;
    c_vt.device_release = MockB3.devRel;
    reg.registerCBridgeForTest(.metal, &c_vt);
    defer reg.registerCBridgeForTest(.metal, null);

    const vt = try qs.backend.getVTable(.metal);

    // Matching raw observation: host passes metalLanguageVersion(observeDefault()) and accepts.
    var info_ok: qs.backend.DeviceInfo = .{};
    const dev_ok = try vt.deviceInitDefault(.{ .flags = 0, .metal_language_version = 0 }, &info_ok);
    vt.deviceRelease(dev_ok);
    try std.testing.expectEqual(expected_lv, MockB3.last_lang_ver);
    try std.testing.expectEqual(expected_lv, info_ok.api_version);
    try std.testing.expectEqual(@as(usize, 1), MockB3.releases);

    // Disagreeing raw observation: host refuses with PluginAbiMismatch, names both versions, and releases handle.
    MockB3.force_mismatch = true;
    var info_bad: qs.backend.DeviceInfo = .{};
    try std.testing.expectError(
        qs.Error.PluginAbiMismatch,
        vt.deviceInitDefault(.{ .flags = 0, .metal_language_version = 0 }, &info_bad),
    );
    try std.testing.expect(std.mem.indexOf(u8, reg.lastLoadError(), "host_lang_ver=") != null);
    try std.testing.expect(std.mem.indexOf(u8, reg.lastLoadError(), "plugin_api_version=") != null);
    try std.testing.expectEqual(@as(usize, 2), MockB3.releases);
}

fn k06NestedLoadBridge(path_z: [*:0]const u8) callconv(.c) c_int {
    return qs.BackendRegistry.cBackendLoad(path_z);
}

test "#943 (K08/K17/K05/K26/K27/K29): file name declares backend kind across direct load, symlink, and discovery" {
    const allocator = std.testing.allocator;
    const reg = qs.BackendRegistry;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer allocator.free(root);
    try tmp.dir.createDirPath(std.testing.io, "k08_dir");
    try tmp.dir.createDirPath(std.testing.io, "k05_hip_dir");
    try tmp.dir.createDirPath(std.testing.io, "k26_cuda_bad");
    try tmp.dir.createDirPath(std.testing.io, "k26_hip_spoof");
    try tmp.dir.createDirPath(std.testing.io, "k27_dir");

    reg.clearDiscoveryFailuresForTest();
    reg.registerCBridgeForTest(.cuda, null);
    reg.registerCBridgeForTest(.hip, null);
    defer {
        reg.clearDiscoveryFailuresForTest();
        reg.registerCBridgeForTest(.cuda, null);
        reg.registerCBridgeForTest(.hip, null);
    }

    // Valid ABI-4 plugin reporting QS_BACKEND_HIP, named libquickcuda.<ext>.
    const hip_as_cuda_src =
        \\#include <stddef.h>
        \\#include <stdint.h>
        \\#include "quicksilver_backend.h"
        \\
    ++ FAKE_CORE_C_DEFS ++
        \\static const QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_HIP,
        \\    .name = "hip_named_as_cuda",
        \\    .version = "0.1.0",
        \\
    ++ FAKE_CORE_C_FIELDS ++
        \\};
        \\
    ++ FAKE_COPYOUT_INIT;
    const k08_rel = try std.fmt.allocPrint(allocator, "k08_dir/libquickcuda{s}", .{dylibSuffix()});
    defer allocator.free(k08_rel);
    const k08_path = try compileSharedCWithFilename(allocator, &tmp, root, "k08_hip_as_cuda.c", k08_rel, hip_as_cuda_src);
    defer allocator.free(k08_path);

    // K08 / K17: direct load refuses kind mismatch, records failure under declared kind (.cuda), leaves .hip untouched.
    try std.testing.expectError(qs.Error.PluginAbiMismatch, qs.loadBackendPlugin(k08_path));
    try std.testing.expect(!reg.isDynamicallyLoaded(.cuda));
    try std.testing.expect(!reg.isDynamicallyLoaded(.hip));
    try std.testing.expect(reg.hasLoadFailure(.cuda));
    try std.testing.expect(!reg.hasLoadFailure(.hip));
    try std.testing.expectEqual(@as(?qs.Error, qs.Error.PluginAbiMismatch), reg.loadFailureError(.cuda));
    try std.testing.expect(std.mem.indexOf(u8, reg.lastLoadError(), "expected_kind=cuda") != null);

    // K29: lastDiscoveryErrorFor(.hip) must NOT fall back to .cuda's diagnostic.
    try std.testing.expect(reg.lastDiscoveryErrorFor(.cuda).len > 0);
    try std.testing.expectEqualStrings("", reg.lastDiscoveryErrorFor(.hip));

    // K05: because K08 did not steal the .hip slot, discovery loads the real libquickhip cleanly.
    const real_hip_src =
        \\#include <stddef.h>
        \\#include <stdint.h>
        \\#include "quicksilver_backend.h"
        \\
    ++ FAKE_CORE_C_DEFS ++
        \\static const QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_HIP,
        \\    .name = "real_quickhip",
        \\    .version = "0.1.0",
        \\
    ++ FAKE_CORE_C_FIELDS ++
        \\};
        \\
    ++ FAKE_COPYOUT_INIT;
    const k05_rel = try std.fmt.allocPrint(allocator, "k05_hip_dir/libquickhip{s}", .{dylibSuffix()});
    defer allocator.free(k05_rel);
    const k05_path = try compileSharedCWithFilename(allocator, &tmp, root, "k05_real_hip.c", k05_rel, real_hip_src);
    defer allocator.free(k05_path);
    const k05_dir = std.fs.path.dirname(k05_path).?;

    try std.testing.expectEqual(@as(usize, 1), reg.scanBackendDirForTest(k05_dir));
    try std.testing.expect(reg.isDynamicallyLoaded(.hip));
    try std.testing.expectEqualStrings("real_quickhip", reg.loadedBackendName(.hip).?);

    // K27: symlink libquickcuda -> real libquickhip (already loaded as .hip) must fail with
    // PluginAbiMismatch recorded under .cuda (not AlreadyLoaded!).
    reg.clearDiscoveryFailuresForTest();
    const k27_link_path = try std.fmt.allocPrintSentinel(allocator, "{s}/k27_dir/libquickcuda{s}", .{ root, dylibSuffix() }, 0);
    defer allocator.free(k27_link_path);
    const c_sym = struct {
        extern "c" fn symlink(target: [*:0]const u8, linkpath: [*:0]const u8) c_int;
    };
    const k05_abs_or_rel = try std.fmt.allocPrintSentinel(allocator, "../k05_hip_dir/libquickhip{s}", .{dylibSuffix()}, 0);
    defer allocator.free(k05_abs_or_rel);
    try std.testing.expectEqual(@as(c_int, 0), c_sym.symlink(k05_abs_or_rel.ptr, k27_link_path.ptr));

    try std.testing.expectError(qs.Error.PluginAbiMismatch, qs.loadBackendPlugin(k27_link_path));
    try std.testing.expect(reg.hasLoadFailure(.cuda));
    try std.testing.expect(!reg.isDynamicallyLoaded(.cuda));

    // K26: a misnamed libquickhip reporting QS_BACKEND_CUDA must NOT clear .cuda's recorded failure.
    reg.clearDiscoveryFailuresForTest();
    reg.registerCBridgeForTest(.hip, null);
    const bad_abi3_src =
        \\#include "quicksilver_backend.h"
        \\#include <stdint.h>
        \\int qs_backend_plugin_init_v3(QsBackendVTable* out_vt, uint32_t out_cap, uint32_t* out_written, uint32_t* out_abi) {
        \\    (void)out_vt; (void)out_cap;
        \\    if (out_written) *out_written = sizeof(QsBackendVTable);
        \\    if (out_abi) *out_abi = 3u;
        \\    return 0;
        \\}
    ;
    const k26_bad_rel = try std.fmt.allocPrint(allocator, "k26_cuda_bad/libquickcuda{s}", .{dylibSuffix()});
    defer allocator.free(k26_bad_rel);
    const k26_bad_path = try compileSharedCWithFilename(allocator, &tmp, root, "k26_bad_cuda.c", k26_bad_rel, bad_abi3_src);
    defer allocator.free(k26_bad_path);
    try std.testing.expectError(qs.Error.PluginAbiMismatch, qs.loadBackendPlugin(k26_bad_path));
    try std.testing.expect(reg.hasLoadFailure(.cuda));

    const cuda_as_hip_src =
        \\#include <stddef.h>
        \\#include <stdint.h>
        \\#include "quicksilver_backend.h"
        \\
    ++ FAKE_CORE_C_DEFS ++
        \\static const QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_CUDA,
        \\    .name = "cuda_named_as_hip",
        \\    .version = "0.1.0",
        \\
    ++ FAKE_CORE_C_FIELDS ++
        \\};
        \\
    ++ FAKE_COPYOUT_INIT;
    const k26_spoof_rel = try std.fmt.allocPrint(allocator, "k26_hip_spoof/libquickhip{s}", .{dylibSuffix()});
    defer allocator.free(k26_spoof_rel);
    const k26_spoof_path = try compileSharedCWithFilename(allocator, &tmp, root, "k26_cuda_as_hip.c", k26_spoof_rel, cuda_as_hip_src);
    defer allocator.free(k26_spoof_path);
    try std.testing.expectError(qs.Error.PluginAbiMismatch, qs.loadBackendPlugin(k26_spoof_path));
    try std.testing.expect(reg.hasLoadFailure(.cuda));
    try std.testing.expect(reg.hasLoadFailure(.hip));
    try std.testing.expect(!reg.isDynamicallyLoaded(.cuda));
}

test "#943 (K06): nested direct load inside plugin init declares its own kind and never leaks diagnostics" {
    const allocator = std.testing.allocator;
    const reg = qs.BackendRegistry;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer allocator.free(root);
    try tmp.dir.createDirPath(std.testing.io, "k06_outer");
    try tmp.dir.createDirPath(std.testing.io, "k06_inner_ok");
    try tmp.dir.createDirPath(std.testing.io, "k06_inner_bad");

    reg.clearDiscoveryFailuresForTest();
    reg.registerCBridgeForTest(.rdna4_hsa, null);
    reg.registerCBridgeForTest(.cuda, null);
    reg.registerCBridgeForTest(.hip, null);
    defer {
        reg.clearDiscoveryFailuresForTest();
        reg.registerCBridgeForTest(.rdna4_hsa, null);
        reg.registerCBridgeForTest(.cuda, null);
        reg.registerCBridgeForTest(.hip, null);
    }

    const inner_ok_src =
        \\#include <stddef.h>
        \\#include <stdint.h>
        \\#include "quicksilver_backend.h"
        \\
    ++ FAKE_CORE_C_DEFS ++
        \\static const QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_CUDA,
        \\    .name = "k06_inner_cuda",
        \\    .version = "0.1.0",
        \\
    ++ FAKE_CORE_C_FIELDS ++
        \\};
        \\
    ++ FAKE_COPYOUT_INIT;
    const inner_ok_rel = try std.fmt.allocPrint(allocator, "k06_inner_ok/libquickcuda{s}", .{dylibSuffix()});
    defer allocator.free(inner_ok_rel);
    const inner_ok_path = try compileSharedCWithFilename(allocator, &tmp, root, "k06_inner_ok.c", inner_ok_rel, inner_ok_src);
    defer allocator.free(inner_ok_path);

    const inner_bad_src =
        \\#include "quicksilver_backend.h"
        \\#include <stdint.h>
        \\int qs_backend_plugin_init_v3(QsBackendVTable* out_vt, uint32_t out_cap, uint32_t* out_written, uint32_t* out_abi) {
        \\    (void)out_vt; (void)out_cap;
        \\    if (out_written) *out_written = sizeof(QsBackendVTable);
        \\    if (out_abi) *out_abi = 3u;
        \\    return 0;
        \\}
    ;
    const inner_bad_rel = try std.fmt.allocPrint(allocator, "k06_inner_bad/libquickhip{s}", .{dylibSuffix()});
    defer allocator.free(inner_bad_rel);
    const inner_bad_path = try compileSharedCWithFilename(allocator, &tmp, root, "k06_inner_bad.c", inner_bad_rel, inner_bad_src);
    defer allocator.free(inner_bad_path);

    // Outer libquickrdna4 calls nested loads for both a valid libquickcuda and a broken libquickhip
    // (function pointer & paths baked directly into the test C source; zero env mutation).
    const outer_src = try std.fmt.allocPrint(allocator,
        \\#include <stddef.h>
        \\#include <stdint.h>
        \\#include "quicksilver_backend.h"
        \\{s}
        \\static const QsBackendVTable g_vt = {{
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_RDNA4_HSA,
        \\    .name = "k06_outer_rdna4",
        \\    .version = "0.1.0",
        \\{s}
        \\}};
        \\int qs_backend_plugin_init_v3(QsBackendVTable* out_vt, uint32_t out_cap, uint32_t* out_written, uint32_t* out_abi) {{
        \\    if (!out_vt || !out_written || !out_abi || out_cap < sizeof(QsBackendVTable)) return -1;
        \\    typedef int (*LoadFn)(const char*);
        \\    LoadFn fn = (LoadFn)(uintptr_t)0x{x}ULL;
        \\    fn("{s}");
        \\    fn("{s}");
        \\    *out_vt = g_vt;
        \\    *out_written = sizeof(QsBackendVTable);
        \\    *out_abi = QS_BACKEND_ABI_VERSION;
        \\    return 0;
        \\}}
        \\
    , .{ FAKE_CORE_C_DEFS, FAKE_CORE_C_FIELDS, @intFromPtr(&k06NestedLoadBridge), inner_ok_path, inner_bad_path });
    defer allocator.free(outer_src);
    const outer_rel = try std.fmt.allocPrint(allocator, "k06_outer/libquickrdna4{s}", .{dylibSuffix()});
    defer allocator.free(outer_rel);
    const outer_path = try compileSharedCWithFilename(allocator, &tmp, root, "k06_outer.c", outer_rel, outer_src);
    defer allocator.free(outer_path);
    const outer_dir = std.fs.path.dirname(outer_path).?;

    // Outer scan loads rdna4; nested ok loads cuda (not rejected as rdna4 mismatch!);
    // nested bad records failure under hip (not erased when rdna4 commits!).
    try std.testing.expectEqual(@as(usize, 1), reg.scanBackendDirForTest(outer_dir));
    try std.testing.expect(reg.isDynamicallyLoaded(.rdna4_hsa));
    try std.testing.expect(reg.isDynamicallyLoaded(.cuda));
    try std.testing.expect(reg.hasLoadFailure(.hip));
    try std.testing.expect(!reg.hasLoadFailure(.rdna4_hsa));
    // Local diag buffer: outer success must NOT leak inner bad's diagnostic into lastLoadError().
    try std.testing.expectEqualStrings("", reg.lastLoadError());

    // Calling outer directly when rdna4 is AlreadyLoaded must also NOT leak inner bad's diagnostic.
    try std.testing.expectError(qs.Error.AlreadyLoaded, reg.loadBackendPlugin(outer_path));
    try std.testing.expectEqualStrings("", reg.lastLoadError());
}

test "#943 (K14/K15): unknown library names refused without poisoning discovery, and .so.N versioned names attribute to declared kind" {
    const allocator = std.testing.allocator;
    const reg = qs.BackendRegistry;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer allocator.free(root);
    try tmp.dir.createDirPath(std.testing.io, "k14_dir");
    try tmp.dir.createDirPath(std.testing.io, "k15_dir");

    reg.clearDiscoveryFailuresForTest();
    reg.registerCBridgeForTest(.cuda, null);
    defer {
        reg.clearDiscoveryFailuresForTest();
        reg.registerCBridgeForTest(.cuda, null);
    }

    // K14: unknown library name reporting QS_BACKEND_CUDA with missing mandatory slot must NOT
    // poison .cuda or record a discovery failure.
    const k14_bad_src =
        \\#include <stddef.h>
        \\#include <stdint.h>
        \\#include "quicksilver_backend.h"
        \\
    ++ FAKE_CORE_C_DEFS ++
        \\static const QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_CUDA,
        \\    .name = "vendor_bad",
        \\    .version = "0.1.0",
        \\
    ++ FAKE_CORE_C_FIELDS ++
        \\    .cmd_begin = NULL,
        \\};
        \\
    ++ FAKE_COPYOUT_INIT;
    const k14_rel = try std.fmt.allocPrint(allocator, "k14_dir/libvendor{s}", .{dylibSuffix()});
    defer allocator.free(k14_rel);
    const k14_path = try compileSharedCWithFilename(allocator, &tmp, root, "k14_vendor_bad.c", k14_rel, k14_bad_src);
    defer allocator.free(k14_path);

    try std.testing.expectError(qs.Error.UnknownBackendLibrary, qs.loadBackendPlugin(k14_path));
    try std.testing.expect(!reg.hasLoadFailure(.cuda));
    try std.testing.expectEqual(@as(usize, 0), reg.discoveryFailureCount());
    try std.testing.expect(std.mem.indexOf(u8, reg.lastLoadError(), "UnknownBackendLibrary") != null);

    // Unknown name refusal must leave discoverBackendsChecked() green.
    try tmp.dir.createDirPath(std.testing.io, "k14_empty_scan");
    const empty_scan_dir = try std.fmt.allocPrint(allocator, "{s}/k14_empty_scan", .{root});
    defer allocator.free(empty_scan_dir);
    try qs.config.setForTest((qs.EnvConfig{}).withOverride(.backend_path, empty_scan_dir));
    defer qs.config.resetForTest();
    reg.resetDiscoveryForTest();
    defer reg.resetDiscoveryForTest();
    try std.testing.expectEqual(@as(usize, 0), try reg.discoverBackendsChecked());

    // Single parser kindOfLibName covers .dylib, .so, and .so.N[.M...] on every OS, while
    // scanBackendDir's isBackendLibFilename filter keeps exact platform suffix only.
    try std.testing.expectEqual(@as(?qs.BackendKind, .cuda), reg.kindOfLibName("/usr/lib/libquickcuda.so.1"));
    try std.testing.expectEqual(@as(?qs.BackendKind, .cuda), reg.kindOfLibName("/usr/lib/libquickcuda.so.1.2.3"));
    try std.testing.expectEqual(@as(?qs.BackendKind, .metal), reg.kindOfLibName("libquickmetal.dylib"));
    try std.testing.expectEqual(@as(?qs.BackendKind, .hip), reg.kindOfLibName("/opt/libquickhip.so"));
    try std.testing.expectEqual(@as(?qs.BackendKind, .rdna4_hsa), reg.kindOfLibName("quickrdna4.so.0"));
    try std.testing.expectEqual(@as(?qs.BackendKind, null), reg.kindOfLibName("libquickcuda.so."));
    try std.testing.expectEqual(@as(?qs.BackendKind, null), reg.kindOfLibName("libquickcuda.so.1."));
    try std.testing.expectEqual(@as(?qs.BackendKind, null), reg.kindOfLibName("libquickcuda.so..1"));
    try std.testing.expectEqual(@as(?qs.BackendKind, null), reg.kindOfLibName("libquickcuda.so.foo"));
    try std.testing.expectEqual(@as(?qs.BackendKind, null), reg.kindOfLibName("libquickcuda-1.so"));
    try std.testing.expectEqual(@as(?qs.BackendKind, null), reg.kindOfLibName("libquickrdna.dylib"));
    try std.testing.expect(!reg.isBackendLibFilename("libquickcuda.so.1", ".so"));
    try std.testing.expect(!reg.isBackendLibFilename("libquickcuda.dylib", ".so"));
    try std.testing.expect(!reg.isBackendLibFilename("libquickcuda.so", ".dylib"));

    // K15: versioned catalog library `libquickcuda.so.1` with ABI 3 failure MUST attribute to .cuda
    // (blocking built-in fallback via resolveVTable), while scanBackendDir ignores it.
    const k15_abi3_src =
        \\#include "quicksilver_backend.h"
        \\#include <stdint.h>
        \\int qs_backend_plugin_init_v3(QsBackendVTable* out_vt, uint32_t out_cap, uint32_t* out_written, uint32_t* out_abi) {
        \\    (void)out_vt; (void)out_cap;
        \\    if (out_written) *out_written = sizeof(QsBackendVTable);
        \\    if (out_abi) *out_abi = 3u;
        \\    return 0;
        \\}
    ;
    const k15_path = try compileSharedCWithFilename(allocator, &tmp, root, "k15_abi3.c", "k15_dir/libquickcuda.so.1", k15_abi3_src);
    defer allocator.free(k15_path);
    const k15_dir = std.fs.path.dirname(k15_path).?;
    // Scan ignores non-exact suffix `libquickcuda.so.1` (0 loaded, 0 failures recorded).
    try std.testing.expectEqual(@as(usize, 0), reg.scanBackendDirForTest(k15_dir));
    try std.testing.expectEqual(@as(usize, 0), reg.discoveryFailureCount());
    // Direct load parses `libquickcuda.so.1` as .cuda and records ABI-3 refusal under .cuda.
    try std.testing.expectError(qs.Error.PluginAbiMismatch, qs.loadBackendPlugin(k15_path));
    try std.testing.expect(reg.hasLoadFailure(.cuda));
    try std.testing.expectEqual(@as(?qs.Error, qs.Error.PluginAbiMismatch), reg.loadFailureError(.cuda));
    try std.testing.expectError(qs.Error.PluginAbiMismatch, reg.resolveVTable(.cuda));
}
