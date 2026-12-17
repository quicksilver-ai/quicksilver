//! Lifecycle, concurrency, and failure-mode tests for `quicksilver.ext.Registry` and
//! write-once `BackendRegistry` slots (Epic #263 Rev 3, Step 1 #264).
//!
//! Every test below targets a defect path from the 40-path lifecycle audit:
//! - Phase discipline (`NotFrozen`, `Frozen`, duplicate/override refusal, `unregister_op == -1`)
//! - P03 / P26: exclusive image claim at load AND registration, `RTLD_NOLOAD` pin, helper-thread `WrongRegistry`
//! - P19 / P20 / P24 / P29: 8-reader / 1-shutdown kill race on heap Registry (no sentinel pin) and globalRegistry (TSan)
//! - P21: process-wide `(userdata -> deinit_fn, holds)` map; conflicting deinit refused; rollback preserves surviving holds
//! - P23: rollback on failed plugin init and ABI mismatch; re-entrant `tls_load` registration + `Error.Loading` on freeze/nested load
//! - P27: self-shutdown from inside `invokeOp` -> `Busy`; live reader thread -> `Busy`
//! - P29: `listOpNames` copies into caller buffer, survives `shutdown()`/`deinit()`, returns `Closed` once shut down
//! - P38: write-once backend plugin slot -> `AlreadyLoaded` on second load

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quicksilver");
const ext = qs.ext;

comptime {
    _ = ext.plugin_registry;
    // Reader-counter primitives must remain private to `plugin_registry.zig`.
    if (@hasDecl(ext.Registry, "enterReader")) @compileError("Registry.enterReader must remain private");
    if (@hasDecl(ext.Registry, "leaveReader")) @compileError("Registry.leaveReader must remain private");
    if (@hasDecl(ext.Registry, "enterFrozenReader")) @compileError("Registry.enterFrozenReader must remain private");
}

extern "c" fn dlopen(path: [*:0]const u8, mode: c_int) ?*anyopaque;
extern "c" fn dlsym(handle: ?*anyopaque, symbol: [*:0]const u8) ?*anyopaque;
extern "c" fn dlclose(handle: ?*anyopaque) c_int;

const RTLD_NOW: c_int = 0x2;
const RTLD_LOCAL: c_int = if (builtin.os.tag == .macos) 0x4 else 0x0;
const RTLD_NOLOAD: c_int = if (builtin.os.tag == .macos) 0x10 else 0x4;

extern "c" fn fork() std.c.pid_t;
extern "c" fn _exit(status: c_int) noreturn;

fn childExitedCleanly(status: c_int) bool {
    const ustatus: u32 = @bitCast(status);
    return std.c.W.IFEXITED(ustatus) and std.c.W.EXITSTATUS(ustatus) == 0;
}

fn dylibSuffix() []const u8 {
    return if (builtin.os.tag == .macos) ".dylib" else ".so";
}

fn compileSharedCWithFilename(
    allocator: std.mem.Allocator,
    tmp: *std.testing.TmpDir,
    root: []const u8,
    src_rel: []const u8,
    out_rel: []const u8,
    c_src: []const u8,
) ![:0]u8 {
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = src_rel, .data = c_src });

    const src_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ root, src_rel });
    defer allocator.free(src_path);
    const out_path = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ root, out_rel }, 0);
    errdefer allocator.free(out_path);

    const res = try std.process.run(allocator, std.testing.io, .{
        .argv = &.{ "cc", "-shared", "-fPIC", "-O2", "-pthread", "-Iinclude", src_path, "-o", out_path },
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

test "registry_lifecycle: deinit panics if called before shutdown or on globalRegistry" {
    // Run before any multithreaded test spawns threads so fork() is safe even under TSan.
    // 1. Calling deinit() on a heap Registry without a prior successful shutdown() must panic.
    {
        const pid = fork();
        try std.testing.expect(pid >= 0);
        if (pid == 0) {
            const devnull = std.c.open("/dev/null", .{ .ACCMODE = .WRONLY }, @as(std.c.mode_t, 0));
            if (devnull >= 0) {
                _ = std.c.dup2(devnull, 2);
                _ = std.c.close(devnull);
            }
            const r = ext.Registry.create(std.heap.c_allocator) catch _exit(0);
            r.deinit();
            _exit(0);
        }
        var status: c_int = 0;
        const waited = std.c.waitpid(pid, &status, 0);
        try std.testing.expectEqual(pid, waited);
        try std.testing.expect(!childExitedCleanly(status));
    }

    // 2. Calling deinit() on globalRegistry() must panic even after shutdown().
    {
        const pid = fork();
        try std.testing.expect(pid >= 0);
        if (pid == 0) {
            const devnull = std.c.open("/dev/null", .{ .ACCMODE = .WRONLY }, @as(std.c.mode_t, 0));
            if (devnull >= 0) {
                _ = std.c.dup2(devnull, 2);
                _ = std.c.close(devnull);
            }
            ext.shutdownGlobalRegistry() catch _exit(0);
            ext.globalRegistry().deinit();
            _exit(0);
        }
        var status: c_int = 0;
        const waited = std.c.waitpid(pid, &status, 0);
        try std.testing.expectEqual(pid, waited);
        try std.testing.expect(!childExitedCleanly(status));
    }
}

test "registry_lifecycle: phase discipline, override refusal, duplicate refusal, and unregister_op stub" {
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
        .name = "lc.override_bad",
        .invoke = Dummy.invoke,
    }));

    try reg.registerOp(.{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 1,
        .num_outputs = 0,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = "lc.op1",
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
        .name = "lc.op1",
        .invoke = Dummy.invoke,
    }));

    // Value queries work during `.building`.
    try std.testing.expect(reg.hasOp("lc.op1"));
    try std.testing.expectEqual(@as(usize, 1), reg.opCount());

    // Host `unregister_op` stub always returns -1.
    const host = reg.hostApi();
    try std.testing.expectEqual(@as(c_int, -1), host.unregister_op(host.registry, "lc.op1"));
    try std.testing.expect(reg.hasOp("lc.op1"));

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

    // Registering or loading after freeze returns `Error.Frozen`.
    try std.testing.expectError(qs.Error.Frozen, reg.registerOp(.{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 1,
        .num_outputs = 0,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = "lc.op2",
        .invoke = Dummy.invoke,
    }));
    try std.testing.expectError(qs.Error.Frozen, reg.loadPlugin("/nonexistent/plugin.dylib"));
    try std.testing.expectError(qs.Error.Frozen, reg.loadPluginsFromDir("/nonexistent/dir"));
    try std.testing.expectError(qs.Error.Frozen, reg.loadFromEnv());

    // Host `register_op` after freeze returns -1.
    const post_desc: ext.QsOpDesc = .{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 1,
        .num_outputs = 0,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = "lc.op3",
        .invoke = Dummy.invoke,
    };
    try std.testing.expectEqual(@as(c_int, -1), host.register_op(host.registry, &post_desc));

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
    errdefer if (!reg.isClosed()) reg.shutdown() catch {};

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
        .name = "p21.first",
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
        .name = "p21.second_same_pair",
        .userdata = @ptrCast(&st_a),
        .invoke = StateA.invokeSelfShutdown,
        .deinit = StateA.deinitA,
    });

    // Rev 3 P21: registering the SAME userdata `&st_a` with a DIFFERENT deinit_fn is refused!
    try std.testing.expectError(qs.Error.UnsupportedOperation, reg.registerOp(.{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 0,
        .num_outputs = 0,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = "p21.conflict_deinit",
        .userdata = @ptrCast(&st_a),
        .invoke = StateA.invokeSelfShutdown,
        .deinit = StateA.deinitConflicting,
    }));
    try std.testing.expect(!reg.hasOp("p21.conflict_deinit"));

    // Distinct userdata `&st_b` with `deinitB` succeeds.
    try reg.registerOp(.{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 0,
        .num_outputs = 0,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = "p21.third_latched",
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

test "registry_lifecycle: P21 rollback of failed load does not free userdata held by surviving op" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer allocator.free(root);

    const shared_src =
        \\#include <stddef.h>
        \\#include "quicksilver_ext.h"
        \\static QsOpDeinitFn g_shared_deinit = NULL;
        \\static void* g_shared_ud = NULL;
        \\void qs_test_set_shared_ud(QsOpDeinitFn fn, void* ud) {
        \\    g_shared_deinit = fn;
        \\    g_shared_ud = ud;
        \\}
        \\static int inv(QsOpContext* ctx, void* ud) { (void)ctx; (void)ud; return 0; }
        \\int qs_plugin_init(const QsHostApi* host, QsPluginInfo* info) {
        \\    QsOpDesc d = {0};
        \\    d.abi_version = QS_PLUGIN_ABI_VERSION;
        \\    d.backends_mask = QS_BACKEND_MASK_ALL;
        \\    d.flags = QS_OP_FLAG_DETERMINISTIC;
        \\    d.name = "p21.failing_plugin_op";
        \\    d.userdata = g_shared_ud;
        \\    d.invoke = inv;
        \\    d.deinit = g_shared_deinit;
        \\    if (host->register_op(host->registry, &d) != 0) return -2;
        \\    info->abi_version = QS_PLUGIN_ABI_VERSION;
        \\    return -1; // fail init -> triggers rollback
        \\}
    ;

    const fail_path = try compileSharedC(allocator, &tmp, root, "fake_p21_shared_rollback", shared_src);
    defer allocator.free(fail_path);

    const Shared = struct {
        deinit_calls: usize = 0,
        fn deinitFn(ud: ?*anyopaque) callconv(.c) void {
            const s: *@This() = @ptrCast(@alignCast(ud.?));
            s.deinit_calls += 1;
        }
        fn invokeFn(_: *ext.QsOpContext, _: ?*anyopaque) callconv(.c) c_int {
            return 0;
        }
    };
    var shared: Shared = .{};

    // Survivor op lives in `reg_survivor`, while `reg_loader` attempts the failing plugin load.
    const reg_survivor = try ext.Registry.create(allocator);
    defer reg_survivor.deinit();
    errdefer if (!reg_survivor.isClosed()) reg_survivor.shutdown() catch {};
    const reg_loader = try ext.Registry.create(allocator);
    defer reg_loader.deinit();
    errdefer if (!reg_loader.isClosed()) reg_loader.shutdown() catch {};

    try reg_survivor.registerOp(.{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = "p21.survivor_op",
        .userdata = @ptrCast(&shared),
        .invoke = Shared.invokeFn,
        .deinit = Shared.deinitFn,
    });
    try reg_survivor.freeze();

    const h = dlopen(fail_path.ptr, RTLD_NOW | RTLD_LOCAL).?;
    const SetFn = *const fn (ext.plugin_registry.QsOpDeinitFn, ?*anyopaque) callconv(.c) void;
    const setShared: SetFn = @ptrCast(@alignCast(dlsym(h, "qs_test_set_shared_ud").?));
    setShared(Shared.deinitFn, @ptrCast(&shared));

    // Failing plugin registers an op sharing (deinitFn, &shared) and rolls back.
    // Global hold drops 2 -> 1; deinitFn MUST NOT run yet.
    try std.testing.expectError(qs.Error.PluginOpFailed, reg_loader.loadPlugin(fail_path));
    try std.testing.expectEqual(@as(usize, 0), reg_loader.opCount());
    try std.testing.expectEqual(@as(usize, 0), shared.deinit_calls);

    // Loader shutdown does not touch survivor's hold either.
    try reg_loader.shutdown();
    try std.testing.expectEqual(@as(usize, 0), shared.deinit_calls);

    // Survivor shutdown drops hold 1 -> 0 and invokes deinitFn exactly once.
    try reg_survivor.shutdown();
    try std.testing.expectEqual(@as(usize, 1), shared.deinit_calls);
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
        errdefer if (!r.isClosed()) r.shutdown() catch {};
        try std.testing.expectError(qs.Error.InvalidShape, r.registerOp(.{
            .abi_version = ext.QS_PLUGIN_ABI_VERSION,
            .backends_mask = ext.QS_BACKEND_MASK_ALL,
            .min_inputs = 0,
            .max_inputs = 0,
            .num_outputs = 0,
            .flags = ext.QS_OP_FLAG_DETERMINISTIC,
            .name = "nullud.bad_deinit",
            .userdata = null,
            .invoke = NullUd.invoke,
            .deinit = NullUd.d1,
        }));
        try std.testing.expect(std.mem.indexOf(u8, ext.lastRegistryError(), "null userdata") != null);
        try std.testing.expect(!r.hasOp("nullud.bad_deinit"));

        try r.registerOp(.{
            .abi_version = ext.QS_PLUGIN_ABI_VERSION,
            .backends_mask = ext.QS_BACKEND_MASK_ALL,
            .min_inputs = 0,
            .max_inputs = 0,
            .num_outputs = 0,
            .flags = ext.QS_OP_FLAG_DETERMINISTIC,
            .name = "nullud.ok1",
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
            .name = "nullud.ok2",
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
        errdefer if (!r1.isClosed()) r1.shutdown() catch {};
        const r2 = try ext.Registry.create(allocator);
        defer r2.deinit();
        errdefer if (!r2.isClosed()) r2.shutdown() catch {};

        try r1.registerOp(.{
            .abi_version = ext.QS_PLUGIN_ABI_VERSION,
            .backends_mask = ext.QS_BACKEND_MASK_ALL,
            .min_inputs = 0,
            .max_inputs = 0,
            .num_outputs = 0,
            .flags = ext.QS_OP_FLAG_DETERMINISTIC,
            .name = "borrow.owner",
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
            .name = "borrow.reader",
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
        errdefer if (!r1.isClosed()) r1.shutdown() catch {};
        const r2 = try ext.Registry.create(allocator);
        defer r2.deinit();
        errdefer if (!r2.isClosed()) r2.shutdown() catch {};

        try r1.registerOp(.{
            .abi_version = ext.QS_PLUGIN_ABI_VERSION,
            .backends_mask = ext.QS_BACKEND_MASK_ALL,
            .min_inputs = 0,
            .max_inputs = 0,
            .num_outputs = 0,
            .flags = ext.QS_OP_FLAG_DETERMINISTIC,
            .name = "borrow_rev.reader",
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
            .name = "borrow_rev.owner",
            .userdata = @ptrCast(&y),
            .invoke = SharedState.invokeFn,
            .deinit = SharedState.deinitFn,
        });

        try r2.shutdown();
        try std.testing.expectEqual(@as(usize, 0), y.deinit_calls);
        try r1.shutdown();
        try std.testing.expectEqual(@as(usize, 1), y.deinit_calls);
    }

    // Order C: failed plugin load registers (D, &z) while survivor holds (null, &z); rollback must
    // not run D(&z) until survivor shuts down.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
        defer allocator.free(root);

        const fail_src =
            \\#include <stddef.h>
            \\#include "quicksilver_ext.h"
            \\static QsOpDeinitFn g_dfn = NULL;
            \\static void* g_ud = NULL;
            \\void qs_set_borrow_fail(QsOpDeinitFn fn, void* ud) { g_dfn = fn; g_ud = ud; }
            \\static int inv(QsOpContext* c, void* u) { (void)c; (void)u; return 0; }
            \\int qs_plugin_init(const QsHostApi* host, QsPluginInfo* info) {
            \\    QsOpDesc d = {0};
            \\    d.abi_version = QS_PLUGIN_ABI_VERSION;
            \\    d.backends_mask = QS_BACKEND_MASK_ALL;
            \\    d.flags = QS_OP_FLAG_DETERMINISTIC;
            \\    d.name = "borrow_fail.op";
            \\    d.userdata = g_ud;
            \\    d.invoke = inv;
            \\    d.deinit = g_dfn;
            \\    if (host->register_op(host->registry, &d) != 0) return -2;
            \\    info->abi_version = QS_PLUGIN_ABI_VERSION;
            \\    return -1;
            \\}
        ;
        const fail_path = try compileSharedC(allocator, &tmp, root, "fake_borrow_fail_p21", fail_src);
        defer allocator.free(fail_path);

        var z: SharedState = .{};
        const r_surv = try ext.Registry.create(allocator);
        defer r_surv.deinit();
        errdefer if (!r_surv.isClosed()) r_surv.shutdown() catch {};
        const r_load = try ext.Registry.create(allocator);
        defer r_load.deinit();
        errdefer if (!r_load.isClosed()) r_load.shutdown() catch {};

        try r_surv.registerOp(.{
            .abi_version = ext.QS_PLUGIN_ABI_VERSION,
            .backends_mask = ext.QS_BACKEND_MASK_ALL,
            .min_inputs = 0,
            .max_inputs = 0,
            .num_outputs = 0,
            .flags = ext.QS_OP_FLAG_DETERMINISTIC,
            .name = "borrow_fail.survivor_no_deinit",
            .userdata = @ptrCast(&z),
            .invoke = SharedState.invokeFn,
            .deinit = null,
        });

        const h = dlopen(fail_path.ptr, RTLD_NOW | RTLD_LOCAL).?;
        const SetFn = *const fn (ext.plugin_registry.QsOpDeinitFn, ?*anyopaque) callconv(.c) void;
        const setBorrow: SetFn = @ptrCast(@alignCast(dlsym(h, "qs_set_borrow_fail").?));
        setBorrow(SharedState.deinitFn, @ptrCast(&z));

        try std.testing.expectError(qs.Error.PluginOpFailed, r_load.loadPlugin(fail_path));
        try std.testing.expectEqual(@as(usize, 0), z.deinit_calls);

        try r_load.shutdown();
        try std.testing.expectEqual(@as(usize, 0), z.deinit_calls);

        try r_surv.shutdown();
        try std.testing.expectEqual(@as(usize, 1), z.deinit_calls);
    }
}

test "registry_lifecycle: Rev 4 saved *host survives init return, stack overwrite, freeze, and shutdown" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer allocator.free(root);

    const saved_host_src =
        \\#include <stddef.h>
        \\#include <stdbool.h>
        \\#include "quicksilver_ext.h"
        \\static QsHostApi g_saved_host;
        \\static int g_invokes = 0;
        \\static int saved_invoke(QsOpContext* ctx, void* ud) {
        \\    (void)ctx; (void)ud;
        \\    g_invokes += 1;
        \\    return 0;
        \\}
        \\int qs_plugin_init(const QsHostApi* host, QsPluginInfo* info) {
        \\    g_saved_host = *host;
        \\    QsOpDesc d = {0};
        \\    d.abi_version = QS_PLUGIN_ABI_VERSION;
        \\    d.backends_mask = QS_BACKEND_MASK_ALL;
        \\    d.flags = QS_OP_FLAG_DETERMINISTIC;
        \\    d.name = "saved_host.op";
        \\    d.invoke = saved_invoke;
        \\    if (host->register_op(host->registry, &d) != 0) return -1;
        \\    info->abi_version = QS_PLUGIN_ABI_VERSION;
        \\    info->name = "saved_host_plugin";
        \\    return 0;
        \\}
        \\bool qs_saved_has(const char* name) {
        \\    return g_saved_host.has_op(g_saved_host.registry, name);
        \\}
        \\int qs_saved_invoke(void) {
        \\    QsOpContext ctx = {0};
        \\    ctx.abi_version = QS_PLUGIN_ABI_VERSION;
        \\    ctx.backend_kind = 0;
        \\    return g_saved_host.invoke_op(g_saved_host.registry, "saved_host.op", &ctx);
        \\}
        \\int qs_saved_register_late(void) {
        \\    QsOpDesc d = {0};
        \\    d.abi_version = QS_PLUGIN_ABI_VERSION;
        \\    d.backends_mask = QS_BACKEND_MASK_ALL;
        \\    d.flags = QS_OP_FLAG_DETERMINISTIC;
        \\    d.name = "saved_host.late";
        \\    d.invoke = saved_invoke;
        \\    return g_saved_host.register_op(g_saved_host.registry, &d);
        \\}
        \\int qs_saved_invoke_count(void) { return g_invokes; }
    ;

    const saved_path = try compileSharedC(allocator, &tmp, root, "fake_saved_host_plugin", saved_host_src);
    defer allocator.free(saved_path);

    const reg = try ext.Registry.create(allocator);
    defer reg.deinit();
    errdefer if (!reg.isClosed()) reg.shutdown() catch {};

    try reg.loadPlugin(saved_path);

    // Explicitly clobber the current stack region below our frame so any dangling pointer to
    // `loadPluginLocked`'s stack frame would immediately corrupt or crash.
    const StackClobber = struct {
        noinline fn overwrite() u8 {
            var junk: [16384]u8 = @splat(0xCC);
            std.mem.doNotOptimizeAway(&junk);
            return junk[junk.len - 1];
        }
    };
    _ = StackClobber.overwrite();

    const h = dlopen(saved_path.ptr, RTLD_NOW | RTLD_LOCAL).?;
    const savedHas: *const fn ([*:0]const u8) callconv(.c) bool = @ptrCast(@alignCast(dlsym(h, "qs_saved_has").?));
    const savedInvoke: *const fn () callconv(.c) c_int = @ptrCast(@alignCast(dlsym(h, "qs_saved_invoke").?));
    const savedRegLate: *const fn () callconv(.c) c_int = @ptrCast(@alignCast(dlsym(h, "qs_saved_register_late").?));
    const savedCount: *const fn () callconv(.c) c_int = @ptrCast(@alignCast(dlsym(h, "qs_saved_invoke_count").?));

    // After init returns (still building): has_op works, invoke_op fails (NotFrozen).
    try std.testing.expect(savedHas("saved_host.op"));
    try std.testing.expectEqual(@as(c_int, -1), savedInvoke());

    // After freeze: invoke_op runs through saved *host; register_op fails (Frozen).
    try reg.freeze();
    try std.testing.expectEqual(@as(c_int, 0), savedInvoke());
    try std.testing.expectEqual(@as(c_int, 1), savedCount());
    try std.testing.expectEqual(@as(c_int, -1), savedRegLate());

    // After shutdown (before deinit): saved *host safely sees Closed (has_op == false, invoke == -1).
    try reg.shutdown();
    try std.testing.expect(!savedHas("saved_host.op"));
    try std.testing.expectEqual(@as(c_int, -1), savedInvoke());
}

test "registry_lifecycle: P29 listOpNames copies bytes into caller buffer, returns Closed after shutdown" {
    const Dummy = struct {
        fn invoke(_: *ext.QsOpContext, _: ?*anyopaque) callconv(.c) c_int {
            return 0;
        }
    };

    const reg = try ext.Registry.create(std.testing.allocator);
    defer reg.deinit();
    errdefer if (!reg.isClosed()) reg.shutdown() catch {};

    try reg.registerOp(.{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 0,
        .num_outputs = 0,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = "p29.alpha",
        .invoke = Dummy.invoke,
    });
    try reg.registerOp(.{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 0,
        .num_outputs = 0,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = "p29.beta",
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

test "registry_lifecycle: fake plugin dylib counters, init host callbacks, deduped deinit, LIFO shutdown, and rollback" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer allocator.free(root);

    const good_src =
        \\#include <stdint.h>
        \\#include <stdatomic.h>
        \\#include <stddef.h>
        \\#include "quicksilver_ext.h"
        \\
        \\typedef struct Counters {
        \\    int init_calls;
        \\    int shutdown_calls;
        \\    int invoke_calls;
        \\    int deinit_calls;
        \\    int has_before;
        \\    int has_after;
        \\    int init_invoke_rc;
        \\    int init_unreg_rc;
        \\} Counters;
        \\
        \\static Counters g_c = {0};
        \\static int g_ud1 = 1;
        \\static int g_ud2 = 2;
        \\
        \\const Counters* qs_test_counters(void) { return &g_c; }
        \\
        \\static int fake_invoke(QsOpContext* ctx, void* ud) {
        \\    (void)ctx; (void)ud;
        \\    g_c.invoke_calls += 1;
        \\    return 0;
        \\}
        \\
        \\static void fake_deinit(void* ud) {
        \\    (void)ud;
        \\    g_c.deinit_calls += 1;
        \\}
        \\
        \\int qs_plugin_init(const QsHostApi* host, QsPluginInfo* out_info) {
        \\    g_c.init_calls += 1;
        \\    g_c.has_before = host->has_op(host->registry, "fake.op_a") ? 1 : 0;
        \\
        \\    QsOpDesc d1 = {0};
        \\    d1.abi_version = QS_PLUGIN_ABI_VERSION;
        \\    d1.backends_mask = QS_BACKEND_MASK_ALL;
        \\    d1.min_inputs = 0; d1.max_inputs = 1; d1.num_outputs = 0;
        \\    d1.flags = QS_OP_FLAG_DETERMINISTIC;
        \\    d1.name = "fake.op_a";
        \\    d1.userdata = &g_ud1;
        \\    d1.invoke = fake_invoke;
        \\    d1.deinit = fake_deinit;
        \\    if (host->register_op(host->registry, &d1) != 0) return -10;
        \\
        \\    g_c.has_after = host->has_op(host->registry, "fake.op_a") ? 1 : 0;
        \\
        \\    // Same (fake_deinit, &g_ud1) pair -> must be deduped to 1 deinit call (P21).
        \\    QsOpDesc d2 = d1;
        \\    d2.name = "fake.op_b";
        \\    if (host->register_op(host->registry, &d2) != 0) return -11;
        \\
        \\    // Distinct userdata -> must be called once separately.
        \\    QsOpDesc d3 = d1;
        \\    d3.name = "fake.op_c";
        \\    d3.userdata = &g_ud2;
        \\    if (host->register_op(host->registry, &d3) != 0) return -12;
        \\
        \\    // Calling invoke_op during init must fail (NotFrozen).
        \\    QsOpContext dummy = {0};
        \\    dummy.abi_version = QS_PLUGIN_ABI_VERSION;
        \\    dummy.backend_kind = 0;
        \\    g_c.init_invoke_rc = host->invoke_op(host->registry, "fake.op_a", &dummy);
        \\
        \\    // Calling unregister_op stub must fail with -1.
        \\    g_c.init_unreg_rc = host->unregister_op(host->registry, "fake.op_a");
        \\
        \\    out_info->abi_version = QS_PLUGIN_ABI_VERSION;
        \\    out_info->supported_backends_mask = QS_BACKEND_MASK_ALL;
        \\    out_info->name = "fake_good";
        \\    out_info->version = "1.0.0";
        \\    out_info->vendor = "test";
        \\    return 0;
        \\}
        \\
        \\void qs_plugin_shutdown(void) {
        \\    g_c.shutdown_calls += 1;
        \\}
    ;

    const bad_init_src =
        \\#include <stddef.h>
        \\#include "quicksilver_ext.h"
        \\typedef struct BadCounters { int deinit_calls; int shutdown_calls; } BadCounters;
        \\static BadCounters g_bc = {0};
        \\static int g_ud = 7;
        \\const BadCounters* qs_bad_counters(void) { return &g_bc; }
        \\static int inv(QsOpContext* ctx, void* ud) { (void)ctx; (void)ud; return 0; }
        \\static void dei(void* ud) { (void)ud; g_bc.deinit_calls += 1; }
        \\int qs_plugin_init(const QsHostApi* host, QsPluginInfo* info) {
        \\    QsOpDesc d = {0};
        \\    d.abi_version = QS_PLUGIN_ABI_VERSION;
        \\    d.backends_mask = QS_BACKEND_MASK_ALL;
        \\    d.flags = QS_OP_FLAG_DETERMINISTIC;
        \\    d.name = "badinit.a"; d.userdata = &g_ud; d.invoke = inv; d.deinit = dei;
        \\    if (host->register_op(host->registry, &d) != 0) return -2;
        \\    d.name = "badinit.b";
        \\    if (host->register_op(host->registry, &d) != 0) return -3;
        \\    info->abi_version = QS_PLUGIN_ABI_VERSION;
        \\    return -1;
        \\}
        \\void qs_plugin_shutdown(void) { g_bc.shutdown_calls += 1; }
    ;

    const bad_abi_src =
        \\#include <stddef.h>
        \\#include "quicksilver_ext.h"
        \\typedef struct AbiCounters { int deinit_calls; int shutdown_calls; } AbiCounters;
        \\static AbiCounters g_ac = {0};
        \\static int g_ud = 9;
        \\const AbiCounters* qs_abi_counters(void) { return &g_ac; }
        \\static int inv(QsOpContext* ctx, void* ud) { (void)ctx; (void)ud; return 0; }
        \\static void dei(void* ud) { (void)ud; g_ac.deinit_calls += 1; }
        \\int qs_plugin_init(const QsHostApi* host, QsPluginInfo* info) {
        \\    QsOpDesc d = {0};
        \\    d.abi_version = QS_PLUGIN_ABI_VERSION;
        \\    d.backends_mask = QS_BACKEND_MASK_ALL;
        \\    d.flags = QS_OP_FLAG_DETERMINISTIC;
        \\    d.name = "badabi.a"; d.userdata = &g_ud; d.invoke = inv; d.deinit = dei;
        \\    if (host->register_op(host->registry, &d) != 0) return -2;
        \\    info->abi_version = 99;
        \\    return 0;
        \\}
        \\void qs_plugin_shutdown(void) { g_ac.shutdown_calls += 1; }
    ;

    const good_path = try compileSharedC(allocator, &tmp, root, "fake_good_plugin", good_src);
    defer allocator.free(good_path);
    const bad_init_path = try compileSharedC(allocator, &tmp, root, "fake_bad_init_plugin", bad_init_src);
    defer allocator.free(bad_init_path);
    const bad_abi_path = try compileSharedC(allocator, &tmp, root, "fake_bad_abi_plugin", bad_abi_src);
    defer allocator.free(bad_abi_path);

    const Counters = extern struct {
        init_calls: c_int,
        shutdown_calls: c_int,
        invoke_calls: c_int,
        deinit_calls: c_int,
        has_before: c_int,
        has_after: c_int,
        init_invoke_rc: c_int,
        init_unreg_rc: c_int,
    };
    const PairCounters = extern struct {
        deinit_calls: c_int,
        shutdown_calls: c_int,
    };

    const reg = try ext.Registry.create(allocator);
    defer reg.deinit();
    errdefer if (!reg.isClosed()) reg.shutdown() catch {};

    // 1. Bad init rolls back both ops (with deduped deinit == 1) and does NOT call shutdown.
    try std.testing.expectError(qs.Error.PluginOpFailed, reg.loadPlugin(bad_init_path));
    try std.testing.expectEqual(@as(usize, 0), reg.opCount());
    try std.testing.expectEqual(@as(usize, 0), reg.pluginCount());
    const bad_init_h = dlopen(bad_init_path.ptr, RTLD_NOW | RTLD_LOCAL).?;
    const getBadInit: *const fn () callconv(.c) *const PairCounters = @ptrCast(@alignCast(dlsym(bad_init_h, "qs_bad_counters").?));
    try std.testing.expectEqual(@as(c_int, 1), getBadInit().deinit_calls);
    try std.testing.expectEqual(@as(c_int, 0), getBadInit().shutdown_calls);

    // 2. Bad ABI rolls back ops (deinit == 1) and calls shutdown (since init returned 0).
    try std.testing.expectError(qs.Error.PluginAbiMismatch, reg.loadPlugin(bad_abi_path));
    try std.testing.expectEqual(@as(usize, 0), reg.opCount());
    try std.testing.expectEqual(@as(usize, 0), reg.pluginCount());
    const bad_abi_h = dlopen(bad_abi_path.ptr, RTLD_NOW | RTLD_LOCAL).?;
    const getBadAbi: *const fn () callconv(.c) *const PairCounters = @ptrCast(@alignCast(dlsym(bad_abi_h, "qs_abi_counters").?));
    try std.testing.expectEqual(@as(c_int, 1), getBadAbi().deinit_calls);
    try std.testing.expectEqual(@as(c_int, 1), getBadAbi().shutdown_calls);

    // 3. Good plugin loads cleanly, host->has_op succeeds during init, invoke_op & unregister_op fail.
    try reg.loadPlugin(good_path);
    try std.testing.expectEqual(@as(usize, 1), reg.pluginCount());
    try std.testing.expectEqual(@as(usize, 3), reg.opCount());

    const good_h = dlopen(good_path.ptr, RTLD_NOW | RTLD_LOCAL).?;
    const getGood: *const fn () callconv(.c) *const Counters = @ptrCast(@alignCast(dlsym(good_h, "qs_test_counters").?));
    try std.testing.expectEqual(@as(c_int, 1), getGood().init_calls);
    try std.testing.expectEqual(@as(c_int, 0), getGood().has_before);
    try std.testing.expectEqual(@as(c_int, 1), getGood().has_after);
    try std.testing.expectEqual(@as(c_int, -1), getGood().init_invoke_rc);
    try std.testing.expectEqual(@as(c_int, -1), getGood().init_unreg_rc);
    try std.testing.expectEqual(@as(c_int, 0), getGood().deinit_calls);
    try std.testing.expectEqual(@as(c_int, 0), getGood().shutdown_calls);

    // Duplicate load into the same registry is refused with AlreadyLoaded and names the plugin path.
    try std.testing.expectError(qs.Error.AlreadyLoaded, reg.loadPlugin(good_path));
    try std.testing.expect(std.mem.indexOf(u8, ext.lastRegistryError(), "fake_good_plugin") != null);

    // Loading the same plugin image into a second registry while reg owns it returns WrongRegistry
    // and names the plugin path in the error diagnostic.
    const other = try ext.Registry.create(allocator);
    defer {
        other.shutdown() catch unreachable;
        other.deinit();
    }
    try std.testing.expectError(qs.Error.WrongRegistry, other.loadPlugin(good_path));
    try std.testing.expect(std.mem.indexOf(u8, ext.lastRegistryError(), "fake_good_plugin") != null);

    var ctx: ext.QsOpContext = .{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backend_kind = 0,
    };
    try std.testing.expectError(qs.Error.NotFrozen, reg.invokeOp("fake.op_a", &ctx));

    try reg.freeze();
    try reg.invokeOp("fake.op_a", &ctx);
    try std.testing.expectEqual(@as(c_int, 1), getGood().invoke_calls);

    // Clean shutdown runs deduped deinit (2 distinct pairs, NOT 3) and shutdown (1).
    try reg.shutdown();
    try std.testing.expectEqual(@as(c_int, 2), getGood().deinit_calls);
    try std.testing.expectEqual(@as(c_int, 1), getGood().shutdown_calls);
}

test "registry_lifecycle: Rev 4 plugin init reentrancy (same reg register ok, freeze/nested load Loading, exempt cross-reg WrongRegistry)" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer allocator.free(root);

    const reentrant_src =
        \\#include <stddef.h>
        \\#include "quicksilver_ext.h"
        \\typedef int (*HookFn)(void* reg, const QsOpDesc* desc);
        \\typedef int (*FreezeFn)(void* reg);
        \\typedef int (*NestedLoadFn)(void* reg);
        \\static HookFn g_direct_reg = NULL;
        \\static FreezeFn g_freeze = NULL;
        \\static NestedLoadFn g_nested_load = NULL;
        \\static void* g_own_reg = NULL;
        \\static void* g_other_reg = NULL;
        \\static const QsHostApi* g_other_host = NULL;
        \\static QsOpInvokeFn g_exempt_invoke = NULL;
        \\static int g_own_rc = -99;
        \\static int g_other_direct_rc = -99;
        \\static int g_other_host_rc = -99;
        \\static int g_freeze_rc = -99;
        \\static int g_nested_rc = -99;
        \\void qs_test_wire_reentrant(
        \\    HookFn rfn, FreezeFn ffn, NestedLoadFn nfn,
        \\    void* own, void* other, const QsHostApi* other_host, QsOpInvokeFn exempt_inv
        \\) {
        \\    g_direct_reg = rfn; g_freeze = ffn; g_nested_load = nfn;
        \\    g_own_reg = own; g_other_reg = other;
        \\    g_other_host = other_host; g_exempt_invoke = exempt_inv;
        \\}
        \\void qs_test_reentrant_results(int* own, int* other_direct, int* other_host, int* frz, int* nst) {
        \\    *own = g_own_rc; *other_direct = g_other_direct_rc;
        \\    *other_host = g_other_host_rc; *frz = g_freeze_rc; *nst = g_nested_rc;
        \\}
        \\static int inv(QsOpContext* ctx, void* ud) { (void)ctx; (void)ud; return 0; }
        \\int qs_plugin_init(const QsHostApi* host, QsPluginInfo* info) {
        \\    (void)host;
        \\    QsOpDesc d = {0};
        \\    d.abi_version = QS_PLUGIN_ABI_VERSION;
        \\    d.backends_mask = QS_BACKEND_MASK_ALL;
        \\    d.flags = QS_OP_FLAG_DETERMINISTIC;
        \\    d.name = "reent.via_direct_api";
        \\    d.invoke = inv;
        \\    // 1. Direct registerOp on the loading registry routes through tls_load (no build_mu deadlock).
        \\    g_own_rc = g_direct_reg(g_own_reg, &d);
        \\    // 2. Direct registerOp on a DIFFERENT registry using an EXEMPT host function pointer
        \\    //    isolates the tls_load cross-registry check (image claim cannot fire on exempt code).
        \\    d.name = "reent.other_reg_direct";
        \\    d.invoke = g_exempt_invoke;
        \\    g_other_direct_rc = g_direct_reg(g_other_reg, &d);
        \\    // 3. host->register_op targeting a DIFFERENT registry using an EXEMPT host function pointer.
        \\    d.name = "reent.other_reg_host";
        \\    g_other_host_rc = g_other_host->register_op(g_other_host->registry, &d);
        \\    // 4. freeze() on the loading registry returns Loading.
        \\    g_freeze_rc = g_freeze(g_own_reg);
        \\    // 5. Nested loadPlugin on the loading registry returns Loading.
        \\    g_nested_rc = g_nested_load(g_own_reg);
        \\    info->abi_version = QS_PLUGIN_ABI_VERSION;
        \\    info->name = "reentrant_plugin";
        \\    return 0;
        \\}
    ;

    const reent_path = try compileSharedC(allocator, &tmp, root, "fake_reentrant_plugin", reentrant_src);
    defer allocator.free(reent_path);

    const Bridge = struct {
        fn exemptInvoke(_: *ext.QsOpContext, _: ?*anyopaque) callconv(.c) c_int {
            return 0;
        }
        fn directRegister(reg_raw: ?*anyopaque, desc: ?*const ext.QsOpDesc) callconv(.c) c_int {
            const r: *ext.Registry = @ptrCast(@alignCast(reg_raw.?));
            if (r.registerOp(desc.?.*)) |_| return 0 else |err| return switch (err) {
                qs.Error.WrongRegistry => 101,
                qs.Error.Loading => 102,
                else => -1,
            };
        }
        fn directFreeze(reg_raw: ?*anyopaque) callconv(.c) c_int {
            const r: *ext.Registry = @ptrCast(@alignCast(reg_raw.?));
            if (r.freeze()) |_| return 0 else |err| return if (err == qs.Error.Loading) 102 else -1;
        }
        fn directNestedLoad(reg_raw: ?*anyopaque) callconv(.c) c_int {
            const r: *ext.Registry = @ptrCast(@alignCast(reg_raw.?));
            if (r.loadPlugin("/nonexistent/nested.dylib")) |_| return 0 else |err| return if (err == qs.Error.Loading) 102 else -1;
        }
    };

    const reg_own = try ext.Registry.create(allocator);
    defer {
        reg_own.shutdown() catch unreachable;
        reg_own.deinit();
    }
    const reg_other = try ext.Registry.create(allocator);
    defer {
        reg_other.shutdown() catch unreachable;
        reg_other.deinit();
    }
    const other_host = reg_other.hostApi();

    const h = dlopen(reent_path.ptr, RTLD_NOW | RTLD_LOCAL).?;
    const HookFn = *const fn (?*anyopaque, ?*const ext.QsOpDesc) callconv(.c) c_int;
    const FreezeFn = *const fn (?*anyopaque) callconv(.c) c_int;
    const NestedFn = *const fn (?*anyopaque) callconv(.c) c_int;
    const wire: *const fn (
        HookFn,
        FreezeFn,
        NestedFn,
        ?*anyopaque,
        ?*anyopaque,
        *const ext.QsHostApi,
        ext.plugin_registry.QsOpInvokeFn,
    ) callconv(.c) void = @ptrCast(@alignCast(dlsym(h, "qs_test_wire_reentrant").?));
    const results: *const fn (*c_int, *c_int, *c_int, *c_int, *c_int) callconv(.c) void =
        @ptrCast(@alignCast(dlsym(h, "qs_test_reentrant_results").?));

    wire(
        Bridge.directRegister,
        Bridge.directFreeze,
        Bridge.directNestedLoad,
        @ptrCast(reg_own),
        @ptrCast(reg_other),
        &other_host,
        Bridge.exemptInvoke,
    );
    try reg_own.loadPlugin(reent_path);

    var own_rc: c_int = 0;
    var other_direct_rc: c_int = 0;
    var other_host_rc: c_int = 0;
    var freeze_rc: c_int = 0;
    var nested_rc: c_int = 0;
    results(&own_rc, &other_direct_rc, &other_host_rc, &freeze_rc, &nested_rc);

    try std.testing.expectEqual(@as(c_int, 0), own_rc);
    try std.testing.expectEqual(@as(c_int, 101), other_direct_rc); // WrongRegistry via tls_load
    try std.testing.expectEqual(@as(c_int, -1), other_host_rc); // WrongRegistry via host->register_op
    try std.testing.expectEqual(@as(c_int, 102), freeze_rc); // Loading
    try std.testing.expectEqual(@as(c_int, 102), nested_rc); // Loading
    try std.testing.expect(reg_own.hasOp("reent.via_direct_api"));
    try std.testing.expect(!reg_other.hasOp("reent.other_reg_direct"));
    try std.testing.expect(!reg_other.hasOp("reent.other_reg_host"));
}

test "registry_lifecycle: Rev 4 exclusive image claim at registration and P03 RTLD_NOLOAD survives host dlclose" {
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
        \\int qs_plugin_init(const QsHostApi* host, QsPluginInfo* info) {
        \\    QsOpDesc d = {0};
        \\    d.abi_version = QS_PLUGIN_ABI_VERSION;
        \\    d.backends_mask = QS_BACKEND_MASK_ALL;
        \\    d.flags = QS_OP_FLAG_DETERMINISTIC;
        \\    d.name = "foreign.from_plugin";
        \\    d.invoke = qs_foreign_invoke;
        \\    if (host->register_op(host->registry, &d) != 0) return -1;
        \\    info->abi_version = QS_PLUGIN_ABI_VERSION;
        \\    info->name = "foreign_claim_test";
        \\    return 0;
        \\}
    ;

    const foreign_path = try compileSharedC(allocator, &tmp, root, "fake_foreign_claim", foreign_src);
    defer allocator.free(foreign_path);

    const h = dlopen(foreign_path.ptr, RTLD_NOW | RTLD_LOCAL).?;
    const invoke_fn: ext.plugin_registry.QsOpInvokeFn = @ptrCast(@alignCast(dlsym(h, "qs_foreign_invoke").?));
    const get_calls: *const fn () callconv(.c) c_int = @ptrCast(@alignCast(dlsym(h, "qs_foreign_calls").?));

    const reg_a = try ext.Registry.create(allocator);
    defer reg_a.deinit();
    errdefer if (!reg_a.isClosed()) reg_a.shutdown() catch {};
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
        .name = "foreign.direct_op",
        .invoke = invoke_fn,
    });

    // P03: Host closes its own dlopen handle BEFORE any registry ever calls dlopen(foreign_path).
    // If reg_a did not take an RTLD_NOLOAD reference, the image unmaps here and the RTLD_NOLOAD
    // probe below returns null!
    try std.testing.expectEqual(@as(c_int, 0), dlclose(h));
    const still_mapped = dlopen(foreign_path.ptr, RTLD_NOLOAD | RTLD_LOCAL);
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

    // reg_b cannot registerOp OR loadPlugin from the same image while reg_a owns it.
    try std.testing.expectError(qs.Error.WrongRegistry, reg_b.registerOp(.{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = "foreign.stolen_op",
        .invoke = invoke_fn,
    }));
    try std.testing.expect(std.mem.indexOf(u8, ext.lastRegistryError(), "fake_foreign_claim") != null);

    try std.testing.expectError(qs.Error.WrongRegistry, reg_b.loadPlugin(foreign_path));
    try std.testing.expect(std.mem.indexOf(u8, ext.lastRegistryError(), "fake_foreign_claim") != null);

    // Once reg_a shuts down and releases its image claim, reg_b can load the plugin cleanly.
    try reg_a.shutdown();
    try reg_b.loadPlugin(foreign_path);
    try std.testing.expect(reg_b.hasOp("foreign.from_plugin"));
}

test "registry_lifecycle: failing plugin in directory reports error naming its path" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer allocator.free(root);

    try tmp.dir.createDirPath(std.testing.io, "scan_dir");
    const broken_name = try std.fmt.allocPrint(allocator, "scan_dir/99_broken{s}", .{dylibSuffix()});
    defer allocator.free(broken_name);
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = broken_name,
        .data = "not a valid shared object",
    });

    const scan_dir_path = try std.fmt.allocPrint(allocator, "{s}/scan_dir", .{root});
    defer allocator.free(scan_dir_path);

    const reg = try ext.Registry.create(allocator);
    defer {
        reg.shutdown() catch unreachable;
        reg.deinit();
    }

    try std.testing.expectError(qs.Error.PluginLoadFailed, reg.loadPluginsFromDir(scan_dir_path));
    const msg = ext.lastRegistryError();
    try std.testing.expect(std.mem.indexOf(u8, msg, "99_broken") != null);
}

test "registry_lifecycle: P26 helper-thread plugin registration into another registry returns WrongRegistry" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer allocator.free(root);

    const helper_src =
        \\#include <pthread.h>
        \\#include <stddef.h>
        \\#include "quicksilver_ext.h"
        \\
        \\typedef int (*TargetRegFn)(void* target, const QsOpDesc* desc);
        \\static TargetRegFn g_target_fn = NULL;
        \\static void* g_target_reg = NULL;
        \\static int g_helper_rc = 0;
        \\
        \\void qs_test_set_foreign_target(TargetRegFn fn, void* target) {
        \\    g_target_fn = fn;
        \\    g_target_reg = target;
        \\    g_helper_rc = 0;
        \\}
        \\
        \\int qs_test_helper_rc(void) { return g_helper_rc; }
        \\
        \\static int plugin_code_invoke(QsOpContext* ctx, void* ud) {
        \\    (void)ctx; (void)ud;
        \\    return 0;
        \\}
        \\
        \\static void* helper_thread_main(void* arg) {
        \\    (void)arg;
        \\    QsOpDesc d = {0};
        \\    d.abi_version = QS_PLUGIN_ABI_VERSION;
        \\    d.backends_mask = QS_BACKEND_MASK_ALL;
        \\    d.flags = QS_OP_FLAG_DETERMINISTIC;
        \\    d.name = "p26.foreign_from_helper";
        \\    d.invoke = plugin_code_invoke;
        \\    if (g_target_fn && g_target_reg) {
        \\        g_helper_rc = g_target_fn(g_target_reg, &d);
        \\    }
        \\    return NULL;
        \\}
        \\
        \\int qs_plugin_init(const QsHostApi* host, QsPluginInfo* info) {
        \\    QsOpDesc own = {0};
        \\    own.abi_version = QS_PLUGIN_ABI_VERSION;
        \\    own.backends_mask = QS_BACKEND_MASK_ALL;
        \\    own.flags = QS_OP_FLAG_DETERMINISTIC;
        \\    own.name = "p26.own_op";
        \\    own.invoke = plugin_code_invoke;
        \\    if (host->register_op(host->registry, &own) != 0) return -1;
        \\
        \\    pthread_t th;
        \\    if (pthread_create(&th, NULL, helper_thread_main, NULL) != 0) return -2;
        \\    pthread_join(th, NULL);
        \\
        \\    info->abi_version = QS_PLUGIN_ABI_VERSION;
        \\    info->name = "p26_helper";
        \\    return 0;
        \\}
    ;

    const helper_path = try compileSharedC(allocator, &tmp, root, "fake_p26_helper", helper_src);
    defer allocator.free(helper_path);

    const Bridge = struct {
        fn registerWrongCheck(target_raw: ?*anyopaque, desc: ?*const ext.QsOpDesc) callconv(.c) c_int {
            const target: *ext.Registry = @ptrCast(@alignCast(target_raw.?));
            if (target.registerOp(desc.?.*)) |_| {
                return 0;
            } else |err| {
                return if (err == qs.Error.WrongRegistry) 42 else -1;
            }
        }
    };

    const reg_owner = try ext.Registry.create(allocator);
    defer {
        reg_owner.shutdown() catch unreachable;
        reg_owner.deinit();
    }
    const reg_foreign = try ext.Registry.create(allocator);
    defer {
        reg_foreign.shutdown() catch unreachable;
        reg_foreign.deinit();
    }

    // Pre-open to wire the foreign target callback before loadPlugin invokes qs_plugin_init.
    const h = dlopen(helper_path.ptr, RTLD_NOW | RTLD_LOCAL).?;
    const TargetFn = *const fn (?*anyopaque, ?*const ext.QsOpDesc) callconv(.c) c_int;
    const setTarget: *const fn (TargetFn, ?*anyopaque) callconv(.c) void =
        @ptrCast(@alignCast(dlsym(h, "qs_test_set_foreign_target").?));
    const getRc: *const fn () callconv(.c) c_int =
        @ptrCast(@alignCast(dlsym(h, "qs_test_helper_rc").?));

    setTarget(Bridge.registerWrongCheck, @ptrCast(reg_foreign));

    try reg_owner.loadPlugin(helper_path);
    try std.testing.expectEqual(@as(c_int, 42), getRc());
    try std.testing.expect(reg_owner.hasOp("p26.own_op"));
    try std.testing.expect(!reg_foreign.hasOp("p26.foreign_from_helper"));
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
        \\static const char* dummy_err(void) { return ""; }
        \\static QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_HIP,
        \\    .name = "fake_hip_first",
        \\    .version = "0.1.0",
        \\    .last_error = dummy_err,
        \\};
        \\int qs_backend_plugin_init(const QsBackendVTable** out_vt, uint32_t* out_abi) {
        \\    *out_vt = &g_vt;
        \\    *out_abi = QS_BACKEND_ABI_VERSION;
        \\    return 0;
        \\}
    ;

    const backend_b_src =
        \\#include <stddef.h>
        \\#include "quicksilver_backend.h"
        \\static const char* dummy_err(void) { return ""; }
        \\static QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_HIP,
        \\    .name = "fake_hip_second",
        \\    .version = "0.2.0",
        \\    .last_error = dummy_err,
        \\};
        \\int qs_backend_plugin_init(const QsBackendVTable** out_vt, uint32_t* out_abi) {
        \\    *out_vt = &g_vt;
        \\    *out_abi = QS_BACKEND_ABI_VERSION;
        \\    return 0;
        \\}
    ;

    const path_a = try compileSharedC(allocator, &tmp, root, "fake_backend_hip_a", backend_a_src);
    defer allocator.free(path_a);
    const path_b = try compileSharedC(allocator, &tmp, root, "fake_backend_hip_b", backend_b_src);
    defer allocator.free(path_b);

    const first_kind = try qs.BackendRegistry.loadBackendPlugin(path_a);
    try std.testing.expectEqual(qs.BackendKind.hip, first_kind);
    try std.testing.expectEqualStrings("fake_hip_first", qs.BackendRegistry.loadedBackendName(.hip).?);

    // Second load of the same backend kind must fail with AlreadyLoaded and preserve first slot.
    try std.testing.expectError(qs.Error.AlreadyLoaded, qs.BackendRegistry.loadBackendPlugin(path_b));
    try std.testing.expectError(qs.Error.AlreadyLoaded, qs.BackendRegistry.loadBackendPlugin(path_a));
    try std.testing.expectEqualStrings("fake_hip_first", qs.BackendRegistry.loadedBackendName(.hip).?);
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
        \\static const char* dummy_err(void) { return ""; }
        \\static QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_RDNA4_HSA,
        \\    .name = "fake_rdna4_second",
        \\    .version = "0.2.0",
        \\    .last_error = dummy_err,
        \\};
        \\int qs_backend_plugin_init(const QsBackendVTable** out_vt, uint32_t* out_abi) {
        \\    *out_vt = &g_vt;
        \\    *out_abi = QS_BACKEND_ABI_VERSION;
        \\    return 0;
        \\}
    ;
    const first_src =
        \\#include <stddef.h>
        \\#include "quicksilver_backend.h"
        \\static const char* dummy_err(void) { return ""; }
        \\static QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_RDNA4_HSA,
        \\    .name = "fake_rdna4_first",
        \\    .version = "0.1.0",
        \\    .last_error = dummy_err,
        \\};
        \\int qs_backend_plugin_init(const QsBackendVTable** out_vt, uint32_t* out_abi) {
        \\    *out_vt = &g_vt;
        \\    *out_abi = QS_BACKEND_ABI_VERSION;
        \\    return 0;
        \\}
    ;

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

                _ = self.reg.hasOp("race.op");
                _ = self.reg.opCount();
                if ((iter & 0x7) == 0) {
                    std.Thread.yield() catch {};
                }
            }
        }
    };

    // Part A (Rev 3): Heap Registry with NO pinned sentinel reader.
    // 8 reader threads hammer invokeOp/listOpNames/hasOp/opCount while 1 killer calls
    // `reg.shutdown()` until CAS 0 -> CLOSED_BIT wins. Late readers keep hitting the closed heap
    // Registry and must observe Error.Closed with zero UAF; after joining all threads, `reg.deinit()`
    // frees the struct cleanly.
    for (0..4) |_| {
        const reg = try ext.Registry.create(std.testing.allocator);
        defer reg.deinit();

        var counter: std.atomic.Value(usize) = .init(0);
        try reg.registerOp(.{
            .abi_version = ext.QS_PLUGIN_ABI_VERSION,
            .backends_mask = ext.QS_BACKEND_MASK_ALL,
            .min_inputs = 0,
            .max_inputs = 0,
            .num_outputs = 0,
            .flags = ext.QS_OP_FLAG_DETERMINISTIC,
            .name = "race.op",
            .userdata = @ptrCast(&counter),
            .invoke = Race.opInvoke,
        });
        try reg.freeze();

        var state: Race = .{ .reg = reg };
        var threads: [8]std.Thread = undefined;
        for (&threads) |*t| {
            t.* = try std.Thread.spawn(.{}, Race.readerThread, .{&state});
        }

        // Wait briefly for readers to engage before racing shutdown().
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
            // Let the 8 still-running threads hammer the closed heap Registry to prove late-reader
            // Error.Closed safety without freeing the struct early.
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
        try std.testing.expect(reg.isClosed());
        try std.testing.expect(state.invoke_ok.load(.acquire) > 0);
        try std.testing.expect(state.list_ok.load(.acquire) > 0);
    }

    // Part B (Rev 4 addendum 7b): Serialized globalRegistry() test (the ONLY test using
    // globalRegistry()). Verifies permanent Closed after shutdownGlobalRegistry() and uses the
    // test-only resetGlobalRegistryForTest() hook between rounds.
    {
        const g = ext.globalRegistry();
        if (g.isClosed()) {
            ext.resetGlobalRegistryForTest();
        }
        defer {
            if (!g.isClosed()) {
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
                .name = "race.op",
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
            // Rev 4 addendum 7b: globalRegistry() stays permanently Closed after shutdown.
            try std.testing.expect(g.isClosed());
            try std.testing.expectEqual(@as(usize, 0), g.opCount());
            try std.testing.expect(!g.hasOp("race.op"));
            try std.testing.expectError(qs.Error.Closed, ext.shutdownGlobalRegistry());
            try std.testing.expectError(qs.Error.Closed, g.freeze());
            try std.testing.expectError(qs.Error.Closed, g.registerOp(.{
                .abi_version = ext.QS_PLUGIN_ABI_VERSION,
                .backends_mask = ext.QS_BACKEND_MASK_ALL,
                .min_inputs = 0,
                .max_inputs = 0,
                .num_outputs = 0,
                .flags = ext.QS_OP_FLAG_DETERMINISTIC,
                .name = "race.after_close",
                .invoke = Race.opInvoke,
            }));
            var lbuf: [32]u8 = undefined;
            var lcnt: usize = 0;
            try std.testing.expectError(qs.Error.Closed, g.listOpNames(&lbuf, &lcnt));

            // Explicit test-only reset between serialized rounds.
            ext.resetGlobalRegistryForTest();
            try std.testing.expect(!g.isClosed());
            try std.testing.expectEqual(ext.RegistryPhase.building, g.phase());
        }
    }
}
