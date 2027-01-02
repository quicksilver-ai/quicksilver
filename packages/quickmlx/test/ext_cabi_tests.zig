//! Per-export C-ABI last-error tests for every exported symbol in `src/c_abi.zig` and
//! `packages/quickmlx/src/c_abi.zig`.
//!
//! Enforces the C-ABI last-error contract (#379, errno/GetLastError pattern) via the shared
//! `cabi_error.Slot` module:
//! - Every exported function clears the calling thread's last error on entry / success.
//! - Every failing return records a non-empty, NUL-terminated error message distinct from any
//!   prior stale sentinel.
//! - `qs_ext_last_error()` never clears the slot.
//! - Errors are isolated per thread.

const std = @import("std");
const builtin = @import("builtin");
const cabi_error = @import("cabi_error");
const qs = @import("quicksilver");
const quickmlx = @import("quickmlx");
const ext = qs.ext;
const c_abi = @import("c_abi");
const mlx_c_abi = @import("mlx_c_abi");
const runtime_exports = mlx_c_abi.runtime_exports;

const STALE_SENTINEL = "stale-ext-error-sentinel";

fn lastErrSlice() []const u8 {
    return std.mem.span(c_abi.qs_ext_last_error());
}

fn seedStale() void {
    c_abi.Err.set(STALE_SENTINEL);
}

fn expectCleared() !void {
    try std.testing.expectEqualStrings("", lastErrSlice());
}

fn expectFreshError() !void {
    const msg = lastErrSlice();
    try std.testing.expect(msg.len > 0);
    try std.testing.expect(!std.mem.eql(u8, msg, STALE_SENTINEL));
}

fn ensureGlobalBuilding() void {
    const g = ext.globalRegistry();
    if (!g.isClosedForTest()) {
        ext.shutdownGlobalRegistry() catch unreachable;
    }
    ext.resetGlobalRegistryForTest();
}

test "ext_cabi: 01 qs_abi_version clears stale error" {
    seedStale();
    try std.testing.expectEqual(c_abi.QUICKSILVER_ABI_VERSION, c_abi.qs_abi_version());
    try expectCleared();
}

test "ext_cabi: 02 qs_version_string clears stale error" {
    seedStale();
    try std.testing.expectEqualStrings(c_abi.QUICKSILVER_VERSION_STRING, std.mem.span(c_abi.qs_version_string()));
    try expectCleared();
}

test "ext_cabi: 03 qs_ext_last_error reads without clearing" {
    seedStale();
    try std.testing.expectEqualStrings(STALE_SENTINEL, lastErrSlice());
    try std.testing.expectEqualStrings(STALE_SENTINEL, lastErrSlice());
    c_abi.Err.clear();
    try expectCleared();
}

test "ext_cabi: 04 qs_ext_init_backend sets fresh error on invalid backend kind" {
    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), runtime_exports.qs_ext_init_backend(999));
    try expectFreshError();
}

test "ext_cabi: 05 qs_backend_load sets fresh error and records load failure (R12 / P2)" {
    qs.BackendRegistry.clearDiscoveryFailuresForTest();
    defer qs.BackendRegistry.clearDiscoveryFailuresForTest();

    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), c_abi.qs_backend_load(null));
    try expectFreshError();

    seedStale();
    const hip_path: [*:0]const u8 = if (builtin.os.tag == .macos)
        "/nonexistent/libquickhip.dylib"
    else
        "/nonexistent/libquickhip.so";
    try std.testing.expectEqual(@as(c_int, -1), c_abi.qs_backend_load(hip_path));
    try expectFreshError();
    try std.testing.expect(qs.BackendRegistry.hasLoadFailure(.hip));
}

test "ext_cabi: 06 qs_backend_discover clears stale error" {
    seedStale();
    const n = c_abi.qs_backend_discover();
    try std.testing.expect(n >= 0);
    try expectCleared();
}

test "ext_cabi: 07 qs_backend_is_loaded clears on valid kind and sets error on invalid kind" {
    seedStale();
    _ = c_abi.qs_backend_is_loaded(0);
    try expectCleared();

    seedStale();
    try std.testing.expectEqual(@as(c_int, 0), c_abi.qs_backend_is_loaded(255));
    try expectFreshError();
}

test "ext_cabi: 08 qs_backend_name sets fresh error on invalid or unloaded backend" {
    seedStale();
    try std.testing.expectEqual(@as(?[*:0]const u8, null), c_abi.qs_backend_name(255));
    try expectFreshError();

    seedStale();
    if (c_abi.qs_backend_name(1) == null) {
        try expectFreshError();
    } else {
        try expectCleared();
    }
}

test "ext_cabi: 09 qs_ext_shutdown clears on success and sets Closed error on repeat" {
    ensureGlobalBuilding();
    defer ensureGlobalBuilding();

    seedStale();
    try std.testing.expectEqual(@as(c_int, 0), runtime_exports.qs_ext_shutdown());
    try expectCleared();

    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), runtime_exports.qs_ext_shutdown());
    try expectFreshError();
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "closed") != null);
}

test "ext_cabi: 10 qs_ext_set_math_order clears on success and sets error on invalid value" {
    defer _ = c_abi.qs_ext_set_math_order(-1);

    seedStale();
    try std.testing.expectEqual(@as(c_int, 0), c_abi.qs_ext_set_math_order(0));
    try expectCleared();

    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), c_abi.qs_ext_set_math_order(42));
    try expectFreshError();
}

test "ext_cabi: 11 qs_ext_get_math_order clears stale error" {
    seedStale();
    const m = c_abi.qs_ext_get_math_order();
    try std.testing.expect(m == 0 or m == 1);
    try expectCleared();
}

test "ext_cabi: 12 qs_ext_arena_create sets fresh error on zero capacity and align-up overflow" {
    seedStale();
    try std.testing.expectEqual(@as(?*anyopaque, null), runtime_exports.qs_ext_arena_create(0));
    try expectFreshError();

    seedStale();
    try std.testing.expectEqual(@as(?*anyopaque, null), runtime_exports.qs_ext_arena_create(std.math.maxInt(usize)));
    try expectFreshError();
}

test "ext_cabi: 13 qs_ext_arena_destroy clears stale error" {
    seedStale();
    c_abi.qs_ext_arena_destroy(null);
    try expectCleared();
}

test "ext_cabi: 14 qs_ext_arena_reset clears stale error" {
    seedStale();
    c_abi.qs_ext_arena_reset(null);
    try expectCleared();
}

test "ext_cabi: 14b qs_ext_arena_reset reports execution failure after context fault (not Busy)" {
    const FakeVt = struct {
        fn bufAlloc(_: *anyopaque, len: usize, domain: ext.MemoryDomain) ext.Error!qs.backend.RawBuffer {
            return .{ .raw = @ptrFromInt(0x1234), .host_ptr = null, .len = len, .domain = domain };
        }
        fn bufRelease(_: *anyopaque) void {}
    };
    var vt: qs.backend.VTable = undefined;
    vt.kind = .metal;
    vt.bufferAlloc = FakeVt.bufAlloc;
    vt.bufferRelease = FakeVt.bufRelease;
    const hc = try ext.HoldContext.create();
    defer hc.destroy();
    var prof: qs.quickdevice.DeviceProfile = .{};
    defer prof.deinit(std.testing.allocator);
    try prof.setField(std.testing.allocator, .page_size, 16384, .host);
    try prof.setField(std.testing.allocator, .max_buffer_bytes, 64 * 1024 * 1024, .host);
    try prof.setField(std.testing.allocator, .recommended_working_set_bytes, 128 * 1024 * 1024, .host);
    const facts = try qs.device_facts.initForTest(&prof);
    defer qs.device_facts.deinitForTest(facts);
    const dev: qs.Device = .{
        .vt = &vt,
        .raw = @ptrFromInt(0x1000),
        .info = .{ .backend = .metal, .has_unified_memory = true },
        .env = try qs.config.snapshot(),
        .facts = facts,
    };
    var arena = try ext.Arena.initWithHoldContext(dev, 4096, hc);
    defer arena.deinit();
    _ = try arena.allocTensor(&.{8}, .float32);

    // Simulate a failed-wait GPU hold that stayed elevated when `hc` faulted.
    const h = arena.ownerHold().?;
    h.acquireOpen();
    h.promoteOpenToGpu();
    hc.markFaulted();
    seedStale();
    c_abi.qs_ext_arena_reset(@ptrCast(&arena));
    const msg = lastErrSlice();
    try std.testing.expect(std.mem.indexOf(u8, msg, "command buffer execution failed") != null);
    try std.testing.expect(std.mem.indexOf(u8, msg, "uncommitted command buffer") == null);
    // Drop the synthetic GPU hold so `arena.deinit()` + `hc.destroy()` clean up without leaking.
    _ = h.releaseGpu();
}

test "ext_cabi: 15 qs_ext_arena_used sets fresh error on null handle" {
    seedStale();
    try std.testing.expectEqual(@as(usize, 0), c_abi.qs_ext_arena_used(null));
    try expectFreshError();
}

test "ext_cabi: 16 qs_ext_arena_high_water sets fresh error on null handle" {
    seedStale();
    try std.testing.expectEqual(@as(usize, 0), c_abi.qs_ext_arena_high_water(null));
    try expectFreshError();
}

test "ext_cabi: 17 qs_ext_graph_create clears stale error on success" {
    seedStale();
    const g = c_abi.qs_ext_graph_create();
    try std.testing.expect(g != null);
    try expectCleared();
    c_abi.qs_ext_graph_destroy(g);
}

test "ext_cabi: 18 qs_ext_graph_destroy clears stale error" {
    seedStale();
    c_abi.qs_ext_graph_destroy(null);
    try expectCleared();
}

test "ext_cabi: 19 qs_ext_graph_cmd_count clears on valid handle and sets error on null" {
    const g = c_abi.qs_ext_graph_create().?;
    defer c_abi.qs_ext_graph_destroy(g);

    seedStale();
    try std.testing.expectEqual(@as(usize, 0), c_abi.qs_ext_graph_cmd_count(g));
    try expectCleared();

    seedStale();
    try std.testing.expectEqual(@as(usize, 0), c_abi.qs_ext_graph_cmd_count(null));
    try expectFreshError();
}

test "ext_cabi: 20 qs_ext_register_op sets error on null/invalid and clears on success" {
    ensureGlobalBuilding();
    defer ensureGlobalBuilding();

    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), c_abi.qs_ext_register_op(null));
    try expectFreshError();

    const Dummy = struct {
        fn invoke(_: *ext.QsOpContext, _: ?*anyopaque) callconv(.c) c_int {
            return 0;
        }
    };
    const desc: ext.QsOpDesc = .{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 0,
        .num_outputs = 0,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = ext.QsOpDesc.encodeName("cabi.test.reg"),
        .invoke = Dummy.invoke,
    };
    seedStale();
    try std.testing.expectEqual(@as(c_int, 0), c_abi.qs_ext_register_op(&desc));
    try expectCleared();
}

test "ext_cabi (#896): qs_ext_register_op refuses ABI v1, bad struct_size, unterminated name, and non-code invoke/deinit" {
    ensureGlobalBuilding();
    defer ensureGlobalBuilding();

    const Dummy = struct {
        var writable_data: [64]u8 align(16) = @splat(0x42);
        const ro_const_data: [64]u8 align(16) = @splat(0x24);
        fn invoke(_: *ext.QsOpContext, _: ?*anyopaque) callconv(.c) c_int {
            return 0;
        }
    };

    // 1. Legacy ABI version 1 refused (both full-size struct with abi_version=1 AND a real
    //    56-byte v1 descriptor whose memory ends right at byte 56 before a PROT_NONE guard page,
    //    proving copyInExact reads only the leading size header and never overreads into byte 56+).
    var v1_desc: ext.QsOpDesc = .{
        .abi_version = 1,
        .name = ext.QsOpDesc.encodeName("cabi.test.v1"),
        .invoke = Dummy.invoke,
    };
    try std.testing.expectEqual(@as(c_int, -1), c_abi.qs_ext_register_op(&v1_desc));
    try std.testing.expectEqual(@as(c_int, 0), c_abi.qs_ext_has_op("cabi.test.v1"));

    {
        const LegacyV1OpDesc = extern struct {
            struct_size: u32 = 56,
            abi_version: u32 = 1,
            backends_mask: u32 = ext.QS_BACKEND_MASK_ALL,
            min_inputs: u32 = 0,
            max_inputs: u32 = 1,
            num_outputs: u32 = 1,
            flags: u32 = 0,
            _pad: u32 = 0,
            name: ?[*:0]const u8 = "cabi.test.v1_56",
            userdata: ?*anyopaque = null,
            invoke: ?*const fn (*ext.QsOpContext, ?*anyopaque) callconv(.c) c_int = null,
        };
        comptime std.debug.assert(@sizeOf(LegacyV1OpDesc) == 56);
        const page_sz: usize = 65536;
        const mapping = try std.posix.mmap(
            null,
            page_sz * 2,
            .{ .READ = true, .WRITE = true },
            .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
            -1,
            0,
        );
        defer std.posix.munmap(mapping);
        const guard_slice: []align(std.heap.page_size_min) u8 = @alignCast(mapping[page_sz..][0..page_sz]);
        try std.testing.expectEqual(@as(c_int, 0), std.c.mprotect(@ptrCast(guard_slice.ptr), guard_slice.len, .{}));
        const v1_at_edge: *LegacyV1OpDesc = @ptrCast(@alignCast(mapping.ptr + (page_sz - @sizeOf(LegacyV1OpDesc))));
        v1_at_edge.* = .{ .invoke = Dummy.invoke };
        try std.testing.expectEqual(@as(c_int, -1), c_abi.qs_ext_register_op(@ptrCast(v1_at_edge)));
        try std.testing.expectEqual(@as(c_int, 0), c_abi.qs_ext_has_op("cabi.test.v1_56"));
    }

    // 2. Wrong struct_size refused.
    var bad_sz_desc: ext.QsOpDesc = .{
        .struct_size = @sizeOf(ext.QsOpDesc) - 8,
        .name = ext.QsOpDesc.encodeName("cabi.test.badsz"),
        .invoke = Dummy.invoke,
    };
    try std.testing.expectEqual(@as(c_int, -1), c_abi.qs_ext_register_op(&bad_sz_desc));

    // 3. Unterminated 256-byte name refused.
    var nonul_desc: ext.QsOpDesc = .{
        .name = @splat('a'),
        .invoke = Dummy.invoke,
    };
    try std.testing.expectEqual(@as(c_int, -1), c_abi.qs_ext_register_op(&nonul_desc));

    // 4. Non-executable / unmapped invoke pointers refused (no image_base == 0 exemption).
    var bad_unmapped = ext.QsOpDesc{
        .name = ext.QsOpDesc.encodeName("cabi.test.unmapped"),
        .invoke = @ptrFromInt(0xdeadbeef0),
    };
    try std.testing.expectEqual(@as(c_int, -1), c_abi.qs_ext_register_op(&bad_unmapped));

    var bad_data_inv = ext.QsOpDesc{
        .name = ext.QsOpDesc.encodeName("cabi.test.data_inv"),
        .invoke = @ptrCast(&Dummy.writable_data),
    };
    try std.testing.expectEqual(@as(c_int, -1), c_abi.qs_ext_register_op(&bad_data_inv));

    if (builtin.os.tag == .macos) {
        var bad_ro_inv = ext.QsOpDesc{
            .name = ext.QsOpDesc.encodeName("cabi.test.ro_inv"),
            .invoke = @ptrCast(&Dummy.ro_const_data),
        };
        try std.testing.expectEqual(@as(c_int, -1), c_abi.qs_ext_register_op(&bad_ro_inv));
    }

    // 5. Non-executable deinit pointer refused even when invoke is valid.
    var ud: u8 = 1;
    var bad_deinit = ext.QsOpDesc{
        .name = ext.QsOpDesc.encodeName("cabi.test.bad_deinit"),
        .userdata = @ptrCast(&ud),
        .invoke = Dummy.invoke,
        .deinit = @ptrCast(&Dummy.writable_data),
    };
    try std.testing.expectEqual(@as(c_int, -1), c_abi.qs_ext_register_op(&bad_deinit));
    try std.testing.expectEqual(@as(c_int, 0), c_abi.qs_ext_has_op("cabi.test.bad_deinit"));
}

test "ext_cabi: 21 qs_ext_freeze clears on success and sets error when closed" {
    ensureGlobalBuilding();
    defer ensureGlobalBuilding();

    seedStale();
    try std.testing.expectEqual(@as(c_int, 0), c_abi.qs_ext_freeze());
    try expectCleared();

    try std.testing.expectEqual(@as(c_int, 0), runtime_exports.qs_ext_shutdown());
    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), c_abi.qs_ext_freeze());
    try expectFreshError();
}

test "ext_cabi: 22 qs_ext_has_op clears on valid name, rejects null, and fails Closed" {
    ensureGlobalBuilding();
    defer ensureGlobalBuilding();

    seedStale();
    try std.testing.expectEqual(@as(c_int, 0), c_abi.qs_ext_has_op("cabi.test.missing"));
    try expectCleared();

    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), c_abi.qs_ext_has_op(null));
    try expectFreshError();

    const Dummy = struct {
        fn invoke(_: *ext.QsOpContext, _: ?*anyopaque) callconv(.c) c_int {
            return 0;
        }
    };
    const desc: ext.QsOpDesc = .{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = ext.QsOpDesc.encodeName("cabi.test.present"),
        .invoke = Dummy.invoke,
    };
    try std.testing.expectEqual(@as(c_int, 0), c_abi.qs_ext_register_op(&desc));
    seedStale();
    try std.testing.expectEqual(@as(c_int, 1), c_abi.qs_ext_has_op("cabi.test.present"));
    try expectCleared();

    try std.testing.expectEqual(@as(c_int, 0), runtime_exports.qs_ext_shutdown());
    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), c_abi.qs_ext_has_op("cabi.test.present"));
    try expectFreshError();
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "closed") != null);
}

test "ext_cabi: 23 qs_ext_invoke_op sets error on null/unfrozen/reserved/closed and clears on success" {
    ensureGlobalBuilding();
    defer ensureGlobalBuilding();

    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), c_abi.qs_ext_invoke_op(null, null));
    try expectFreshError();

    const Dummy = struct {
        fn invoke(_: *ext.QsOpContext, _: ?*anyopaque) callconv(.c) c_int {
            return 0;
        }
    };
    const desc: ext.QsOpDesc = .{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 0,
        .num_outputs = 0,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = ext.QsOpDesc.encodeName("cabi.test.inv"),
        .invoke = Dummy.invoke,
    };
    try std.testing.expectEqual(@as(c_int, 0), c_abi.qs_ext_register_op(&desc));

    var ctx: ext.QsOpContext = .{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backend_kind = 0,
    };
    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), c_abi.qs_ext_invoke_op("cabi.test.inv", &ctx));
    try expectFreshError();

    try std.testing.expectEqual(@as(c_int, 0), c_abi.qs_ext_freeze());
    seedStale();
    try std.testing.expectEqual(@as(c_int, 0), c_abi.qs_ext_invoke_op("cabi.test.inv", &ctx));
    try expectCleared();

    var bad_reserved_ctx = ctx;
    bad_reserved_ctx._reserved = @ptrCast(&ctx);
    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), c_abi.qs_ext_invoke_op("cabi.test.inv", &bad_reserved_ctx));
    try expectFreshError();
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "_reserved") != null);

    try std.testing.expectEqual(@as(c_int, 0), runtime_exports.qs_ext_shutdown());
    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), c_abi.qs_ext_invoke_op("cabi.test.inv", &ctx));
    try expectFreshError();
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "closed") != null);
}

test "ext_cabi: 24 qs_ext_list_ops clears on success and sets error when closed" {
    ensureGlobalBuilding();
    defer ensureGlobalBuilding();

    var cnt: usize = 0;
    var req: usize = 0;
    seedStale();
    try std.testing.expectEqual(@as(c_int, 0), c_abi.qs_ext_list_ops(null, 0, &cnt, &req));
    try expectCleared();

    try std.testing.expectEqual(@as(c_int, 0), runtime_exports.qs_ext_shutdown());
    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), c_abi.qs_ext_list_ops(null, 0, &cnt, &req));
    try expectFreshError();
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "closed") != null);
}

test "ext_cabi: 25 qs_ext_op_count clears on success, rejects null, and fails Closed" {
    ensureGlobalBuilding();
    defer ensureGlobalBuilding();

    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), c_abi.qs_ext_op_count(null));
    try expectFreshError();

    var cnt: usize = 999;
    seedStale();
    try std.testing.expectEqual(@as(c_int, 0), c_abi.qs_ext_op_count(&cnt));
    try std.testing.expectEqual(@as(usize, 0), cnt);
    try expectCleared();

    try std.testing.expectEqual(@as(c_int, 0), runtime_exports.qs_ext_shutdown());
    cnt = 999;
    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), c_abi.qs_ext_op_count(&cnt));
    try std.testing.expectEqual(@as(usize, 0), cnt);
    try expectFreshError();
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "closed") != null);
}

test "ext_cabi: Busy qs_ext_shutdown leaves active mlx runtime untouched (kills s2)" {
    ensureGlobalBuilding();
    defer ensureGlobalBuilding();

    // Initialize Metal runtime when available (active on Apple Silicon GPU hosts; gracefully
    // skipped on headless VMs without a GPU device, where Busy registry retention still runs).
    const has_metal = (runtime_exports.qs_ext_init_backend(0) == 0);
    var ctx_before: ?*qs.Context = null;
    var queue_before: ?*anyopaque = null;
    var cache_count_before: usize = 0;
    if (has_metal) {
        const ctx = try quickmlx.mlx.getContext();
        _ = try ctx.pipelines.getOrCompile(
            ctx.dev,
            "kernel void qs_busy_runtime_probe() {}",
            "qs_busy_runtime_probe",
            .precise,
        );
        ctx_before = ctx;
        queue_before = ctx.queue.raw;
        // Runtime init + direct pipeline compile without GPU stream commit must never start
        // `#1477` background pre-warm, keeping `ctx.pipelines.count()` deterministic.
        try std.testing.expectEqual(@as(u32, 0), quickmlx.mlx.prewarm.activeWorkerCount());
        cache_count_before = ctx.pipelines.count();
        try std.testing.expect(cache_count_before >= 1);
    }

    const BusyCheck = struct {
        ctx_before: ?*qs.Context,
        queue_before: ?*anyopaque,
        cache_count_before: usize,
        busy_rc: c_int = 0,
        saw_busy_err: bool = false,
        runtime_intact: bool = false,

        fn invoke(_: *ext.QsOpContext, ud: ?*anyopaque) callconv(.c) c_int {
            const self: *@This() = @ptrCast(@alignCast(ud.?));
            self.busy_rc = runtime_exports.qs_ext_shutdown();
            self.saw_busy_err = std.mem.indexOf(u8, lastErrSlice(), "busy") != null;
            if (self.ctx_before) |cb| {
                const ctx_after = quickmlx.mlx.getContext() catch return -1;
                self.runtime_intact = (ctx_after == cb) and
                    (ctx_after.queue.raw == self.queue_before.?) and
                    (ctx_after.pipelines.count() == self.cache_count_before);
            } else {
                self.runtime_intact = true;
            }
            return 0;
        }
    };

    var st: BusyCheck = .{
        .ctx_before = ctx_before,
        .queue_before = queue_before,
        .cache_count_before = cache_count_before,
    };
    const desc: ext.QsOpDesc = .{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 0,
        .num_outputs = 0,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = ext.QsOpDesc.encodeName("cabi.test.busy_runtime"),
        .userdata = @ptrCast(&st),
        .invoke = BusyCheck.invoke,
    };
    try std.testing.expectEqual(@as(c_int, 0), c_abi.qs_ext_register_op(&desc));
    try std.testing.expectEqual(@as(c_int, 0), c_abi.qs_ext_freeze());

    var ctx: ext.QsOpContext = .{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backend_kind = 0,
    };
    try std.testing.expectEqual(@as(c_int, 0), c_abi.qs_ext_invoke_op("cabi.test.busy_runtime", &ctx));
    try std.testing.expectEqual(@as(c_int, -1), st.busy_rc);
    try std.testing.expect(st.saw_busy_err);
    try std.testing.expect(st.runtime_intact);

    // After the live reader exits, shutdown succeeds cleanly and tears down the runtime.
    try std.testing.expectEqual(@as(c_int, 0), runtime_exports.qs_ext_shutdown());
    try expectCleared();
}

test "ext_cabi: thread-local error isolation across threads" {
    c_abi.Err.set("main-thread-error");

    const Worker = struct {
        fn run(ok: *bool) void {
            if (lastErrSlice().len != 0) return;
            if (c_abi.qs_ext_set_math_order(77) != -1) return;
            if (lastErrSlice().len == 0) return;
            ok.* = true;
        }
    };
    var worker_ok = false;
    const th = try std.Thread.spawn(.{}, Worker.run, .{&worker_ok});
    th.join();

    try std.testing.expect(worker_ok);
    try std.testing.expectEqualStrings("main-thread-error", lastErrSlice());
    c_abi.Err.clear();
}

test "ext_cabi: static cabi_error.auditExports covers all 25 exports" {
    const core_report = try cabi_error.auditExports(std.testing.allocator, @embedFile("c_abi"), .{
        .slot_ident = "Err",
        .getter_name = "qs_ext_last_error",
        .expected_exports = &c_abi.exported_symbols,
        .infallible_exports = &c_abi.infallible_symbols,
        .forbid_at_export = true,
    });
    try std.testing.expect(core_report.getter_found);
    const mlx_report = try cabi_error.auditExports(std.testing.allocator, @embedFile("mlx_c_abi"), .{
        .slot_ident = "Err",
        .getter_name = null,
        .expected_exports = &mlx_c_abi.mlx_exported_symbols,
        .infallible_exports = &mlx_c_abi.mlx_infallible_symbols,
        .forbid_at_export = false,
    });
    try std.testing.expectEqual(mlx_c_abi.exported_symbols.len, core_report.export_count + mlx_report.export_count);
}

test "ext_cabi (#428): qs_backend_load long path keeps non-empty diagnostic with filename in qs_ext_last_error" {
    const reg = qs.BackendRegistry;
    reg.clearDiscoveryFailuresForTest();
    defer reg.clearDiscoveryFailuresForTest();

    const a = std.testing.allocator;
    const lib_name = if (@import("builtin").os.tag == .macos) "libquickmetal.dylib" else "libquickmetal.so";
    var list: std.ArrayListUnmanaged(u8) = .empty;
    defer list.deinit(a);
    for (0..6) |_| {
        try list.append(a, '/');
        try list.appendNTimes(a, 'n', 160);
    }
    try list.append(a, '/');
    try list.appendSlice(a, lib_name);
    const path_z = try a.allocSentinel(u8, list.items.len, 0);
    defer a.free(path_z);
    @memcpy(path_z, list.items);

    try std.testing.expectEqual(@as(c_int, -1), c_abi.qs_backend_load(path_z.ptr));
    const err_msg = lastErrSlice();
    try std.testing.expect(err_msg.len > 0);
    try std.testing.expect(std.mem.indexOf(u8, err_msg, "PluginLoadFailed") != null);
    try std.testing.expect(std.mem.endsWith(u8, err_msg, lib_name));

    const disc_msg = reg.lastDiscoveryError();
    try std.testing.expect(disc_msg.len > 0);
    try std.testing.expect(std.mem.endsWith(u8, disc_msg, lib_name));
}

test "ext_cabi: qs_backend_load fails closed on invalid Metal plugin file with path and PluginLoadFailed in qs_ext_last_error" {
    const reg = qs.BackendRegistry;
    reg.clearDiscoveryFailuresForTest();
    defer reg.clearDiscoveryFailuresForTest();

    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const suffix = if (@import("builtin").os.tag == .macos) ".dylib" else ".so";
    const lib_name = try std.fmt.allocPrint(a, "libquickmetal{s}", .{suffix});
    defer a.free(lib_name);
    // Write a non-dylib regular file so fsopen.checkLoadable passes and dlopen fails closed with PluginLoadFailed.
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = lib_name, .data = "not a real dylib" });

    const path_z = try std.fmt.allocPrintSentinel(a, ".zig-cache/tmp/{s}/{s}", .{ &tmp.sub_path, lib_name }, 0);
    defer a.free(path_z);

    try std.testing.expectEqual(@as(c_int, -1), c_abi.qs_backend_load(path_z.ptr));
    try std.testing.expectEqual(@as(?qs.Error, qs.Error.PluginLoadFailed), reg.loadFailureError(.metal));

    const err_msg = lastErrSlice();
    try std.testing.expect(std.mem.indexOf(u8, err_msg, "PluginLoadFailed") != null);
    try std.testing.expect(std.mem.indexOf(u8, err_msg, path_z) != null);
}

test "ext_cabi: mixed discovery dir loads valid CUDA plugin and isolates incomplete Metal plugin" {
    const reg = qs.BackendRegistry;
    reg.clearDiscoveryFailuresForTest();
    defer reg.clearDiscoveryFailuresForTest();

    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.createDirPath(std.testing.io, "mixed_backends");
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root);
    const mixed_dir = try std.fmt.allocPrint(a, "{s}/mixed_backends", .{root});
    defer a.free(mixed_dir);

    const suffix = if (@import("builtin").os.tag == .macos) ".dylib" else ".so";

    const metal_src =
        \\#include "quicksilver_backend.h"
        \\static size_t dummy_err(char* buf, size_t cap) { if (buf && cap > 0) buf[0] = '\0'; return 0; }
        \\static const QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_METAL,
        \\    .name = "fake_metal_mixed",
        \\    .version = "0.1.0",
        \\    .last_error = dummy_err,
        \\};
        \\int qs_backend_plugin_init_v3(QsBackendVTable* out_vt, uint32_t out_cap, uint32_t* out_written, uint32_t* out_abi) {
        \\    if (!out_vt || !out_written || !out_abi || out_cap < sizeof(QsBackendVTable)) return -1;
        \\    *out_vt = g_vt;
        \\    *out_written = sizeof(QsBackendVTable);
        \\    *out_abi = QS_BACKEND_ABI_VERSION;
        \\    return 0;
        \\}
    ;

    const cuda_src =
        \\#include "quicksilver_backend.h"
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
        \\static const QsBackendVTable g_vt = {
        \\    .struct_size = sizeof(QsBackendVTable),
        \\    .kind = QS_BACKEND_CUDA,
        \\    .name = "fake_cuda_mixed",
        \\    .version = "0.1.0",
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
        \\};
        \\int qs_backend_plugin_init_v3(QsBackendVTable* out_vt, uint32_t out_cap, uint32_t* out_written, uint32_t* out_abi) {
        \\    if (!out_vt || !out_written || !out_abi || out_cap < sizeof(QsBackendVTable)) return -1;
        \\    *out_vt = g_vt;
        \\    *out_written = sizeof(QsBackendVTable);
        \\    *out_abi = QS_BACKEND_ABI_VERSION;
        \\    return 0;
        \\}
    ;

    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "mixed_metal.c", .data = metal_src });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "mixed_cuda.c", .data = cuda_src });

    const metal_c = try std.fmt.allocPrint(a, "{s}/mixed_metal.c", .{root});
    defer a.free(metal_c);
    const metal_out = try std.fmt.allocPrint(a, "{s}/libquickmetal{s}", .{ mixed_dir, suffix });
    defer a.free(metal_out);
    const cuda_c = try std.fmt.allocPrint(a, "{s}/mixed_cuda.c", .{root});
    defer a.free(cuda_c);
    const cuda_out = try std.fmt.allocPrint(a, "{s}/libquickcuda{s}", .{ mixed_dir, suffix });
    defer a.free(cuda_out);

    for ([_][2][]const u8{ .{ metal_c, metal_out }, .{ cuda_c, cuda_out } }) |pair| {
        const res = try std.process.run(a, std.testing.io, .{
            .argv = &.{ "cc", "-shared", "-fPIC", "-O2", "-pthread", "-Ipackages/quicksilver-core/include", pair[0], "-o", pair[1] },
        });
        defer a.free(res.stdout);
        defer a.free(res.stderr);
        const ok = switch (res.term) {
            .exited => |code| code == 0,
            else => false,
        };
        try std.testing.expect(ok);
    }

    try std.testing.expect(!reg.isDynamicallyLoaded(.cuda));
    const loaded = reg.scanBackendDirForTest(mixed_dir);
    try std.testing.expectEqual(@as(usize, 1), loaded);
    try std.testing.expect(reg.isDynamicallyLoaded(.cuda));
    try std.testing.expectEqualStrings("fake_cuda_mixed", reg.loadedBackendName(.cuda).?);
    try std.testing.expect(!reg.hasLoadFailure(.cuda));

    try std.testing.expect(!reg.isDynamicallyLoaded(.metal));
    try std.testing.expect(reg.hasLoadFailure(.metal));
    try std.testing.expectEqual(@as(?qs.Error, qs.Error.PluginAbiMismatch), reg.loadFailureError(.metal));
    try std.testing.expect(std.mem.indexOf(u8, reg.lastDiscoveryError(), "missing mandatory slot") != null);
}

test "ext_cabi: 26 qs_mlx_fast_metal_kernel_set_write_mask validates handle/mask and clears stale error" {
    const m = quickmlx.mlx;
    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), mlx_c_abi.qs_mlx_fast_metal_kernel_set_write_mask(null, 0));
    try expectFreshError();

    const in_names = [_][*:0]const u8{ "a", "b" };
    const out_names = [_][*:0]const u8{"out"};
    const in_vec = m.mlx_vector_string_new_data(&in_names, in_names.len);
    defer _ = m.mlx_vector_string_free(in_vec);
    const out_vec = m.mlx_vector_string_new_data(&out_names, out_names.len);
    defer _ = m.mlx_vector_string_free(out_vec);

    // Newly constructed custom kernels start at 0 ("writes no inputs", MLX semantics).
    const k = m.mlx_fast_metal_kernel_new(
        "cabi_mask_test",
        in_vec,
        out_vec,
        "float* pa = const_cast<device float*>(a); out[0] = pa[0] + b[0];",
        "",
        true,
        false,
    );
    defer _ = m.mlx_fast_metal_kernel_free(k);
    try std.testing.expect(k.ctx != null);
    try std.testing.expectEqual(@as(u32, 0), try m.getFastMetalKernelDeclaredWriteInputs(k.ctx));
    try std.testing.expectEqual(@as(u32, 0), try m.getFastMetalKernelWriteMask(k.ctx));

    // Bit 31 (other than 0xFFFF_FFFF) and bits at or above input_names.len (2) are refused.
    for ([_]u32{ 0x8000_0001, 0x8000_0000, 0b0100, 0b1001 }) |bad_mask| {
        seedStale();
        try std.testing.expectEqual(@as(c_int, -1), mlx_c_abi.qs_mlx_fast_metal_kernel_set_write_mask(k.ctx, bad_mask));
        try expectFreshError();
        try std.testing.expectEqual(@as(u32, 0), try m.getFastMetalKernelDeclaredWriteInputs(k.ctx));
    }

    // Explicit read-only (0) and specific bitmasks within input_names.len succeed and clear error.
    for ([_]u32{ 0, 0b0010, 0b0011 }) |mask| {
        seedStale();
        try std.testing.expectEqual(@as(c_int, 0), mlx_c_abi.qs_mlx_fast_metal_kernel_set_write_mask(k.ctx, mask));
        try expectCleared();
        try std.testing.expectEqual(mask, try m.getFastMetalKernelDeclaredWriteInputs(k.ctx));
        try std.testing.expectEqual(mask, try m.getFastMetalKernelWriteMask(k.ctx));
    }

    // 0xFFFF_FFFF maps to 0 ("writes no inputs").
    seedStale();
    try std.testing.expectEqual(@as(c_int, 0), mlx_c_abi.qs_mlx_fast_metal_kernel_set_write_mask(k.ctx, 0xFFFF_FFFF));
    try expectCleared();
    try std.testing.expectEqual(@as(u32, 0), try m.getFastMetalKernelDeclaredWriteInputs(k.ctx));
    try std.testing.expectEqual(@as(u32, 0), try m.getFastMetalKernelWriteMask(k.ctx));

    // After first apply, further set_write_mask calls are refused.
    try std.testing.expectEqual(@as(c_int, 0), mlx_c_abi.qs_mlx_fast_metal_kernel_set_write_mask(k.ctx, 0b0001));
    try m.markFastMetalKernelAppliedForTest(k.ctx);
    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), mlx_c_abi.qs_mlx_fast_metal_kernel_set_write_mask(k.ctx, 0));
    try expectFreshError();
    try std.testing.expectEqual(@as(u32, 0b0001), try m.getFastMetalKernelDeclaredWriteInputs(k.ctx));
}

test "ext_cabi: 27 qs_ext_register_op and qs_ext_invoke_op enforce MAX_OP_INPUTS / MAX_OP_OUTPUTS (#785)" {
    ensureGlobalBuilding();
    defer ensureGlobalBuilding();

    const Dummy = struct {
        fn invoke(_: *ext.QsOpContext, _: ?*anyopaque) callconv(.c) c_int {
            return 0;
        }
    };

    // Over-cap max_inputs is refused at registration with a fresh error naming MAX_OP_INPUTS.
    const over_in: ext.QsOpDesc = .{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = ext.MAX_OP_INPUTS + 1,
        .num_outputs = 1,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = ext.QsOpDesc.encodeName("cabi.test.cap.over_in"),
        .invoke = Dummy.invoke,
    };
    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), c_abi.qs_ext_register_op(&over_in));
    try expectFreshError();
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "MAX_OP_INPUTS") != null);

    // Over-cap num_outputs is refused at registration with a fresh error naming MAX_OP_OUTPUTS.
    const over_out: ext.QsOpDesc = .{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 1,
        .num_outputs = ext.MAX_OP_OUTPUTS + 1,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = ext.QsOpDesc.encodeName("cabi.test.cap.over_out"),
        .invoke = Dummy.invoke,
    };
    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), c_abi.qs_ext_register_op(&over_out));
    try expectFreshError();
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "MAX_OP_OUTPUTS") != null);

    // Variadic-output op (num_outputs = 0) at exact MAX_OP_INPUTS cap registers cleanly.
    const variadic: ext.QsOpDesc = .{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = ext.MAX_OP_INPUTS,
        .num_outputs = 0,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .name = ext.QsOpDesc.encodeName("cabi.test.cap.variadic"),
        .invoke = Dummy.invoke,
    };
    seedStale();
    try std.testing.expectEqual(@as(c_int, 0), c_abi.qs_ext_register_op(&variadic));
    try expectCleared();
    try std.testing.expectEqual(@as(c_int, 0), c_abi.qs_ext_freeze());

    var out_views: [ext.MAX_OP_OUTPUTS + 1]ext.QsTensorView = @splat(.{});
    var ok_ctx: ext.QsOpContext = .{
        .abi_version = ext.QS_PLUGIN_ABI_VERSION,
        .backend_kind = 0,
        .outputs = &out_views,
        .num_outputs = ext.MAX_OP_OUTPUTS,
    };
    seedStale();
    try std.testing.expectEqual(@as(c_int, 0), c_abi.qs_ext_invoke_op("cabi.test.cap.variadic", &ok_ctx));
    try expectCleared();

    var over_ctx = ok_ctx;
    over_ctx.num_outputs = ext.MAX_OP_OUTPUTS + 1;
    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), c_abi.qs_ext_invoke_op("cabi.test.cap.variadic", &over_ctx));
    try expectFreshError();
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "MAX_OP_OUTPUTS") != null);
}

const HeadlessMlxFixture = struct {
    var fail_alloc: std.atomic.Value(bool) = .init(false);
    var res_commits: std.atomic.Value(u32) = .init(0);
    var ledger = qs.MemoryLedger.init(std.math.maxInt(u64));
    var vt: qs.backend.VTable = undefined;
    var facts: ?*qs.DeviceFacts = null;

    fn devRelease(_: *anyopaque) void {}
    fn streamRelease(_: *anyopaque) void {}
    fn bufAlloc(_: *anyopaque, len: usize, domain: ext.MemoryDomain) ext.Error!qs.backend.RawBuffer {
        if (fail_alloc.load(.acquire)) return ext.Error.BufferAllocFailed;
        return .{ .raw = @ptrFromInt(0x1234), .host_ptr = null, .len = len, .domain = domain };
    }
    fn bufRelease(_: *anyopaque) void {}
    fn evtCreate(_: *anyopaque) ext.Error!*anyopaque {
        return @ptrFromInt(0x4000);
    }
    fn evtRelease(_: *anyopaque) void {}
    fn evtValue(_: *anyopaque) u64 {
        return 0;
    }
    fn evtSignalCpu(_: *anyopaque, _: u64) void {}
    fn fakeResAdd(_: *anyopaque, _: *anyopaque) void {}
    fn fakeResRemove(_: *anyopaque, _: *anyopaque) void {}
    fn fakeResCommit(_: *anyopaque) void {
        _ = res_commits.fetchAdd(1, .acq_rel);
    }

    const Installed = struct {
        hc: *ext.HoldContext,
        pool: *qs.pool.MemPool,

        fn deinit(_: Installed) void {
            quickmlx.mlx.shutdown();
        }
    };

    fn baseVTable() qs.backend.VTable {
        var v: qs.backend.VTable = qs.backend.stubVTable(.cuda);
        v.deviceRelease = devRelease;
        v.streamRelease = streamRelease;
        v.bufferRelease = bufRelease;
        v.eventCreate = evtCreate;
        v.eventRelease = evtRelease;
        v.eventValue = evtValue;
        v.eventSignalCpu = evtSignalCpu;
        return v;
    }

    fn install(v: *const qs.backend.VTable) !Installed {
        fail_alloc.store(false, .release);
        res_commits.store(0, .release);

        const hc = try ext.HoldContext.createForQueue(
            @ptrFromInt(0x2000),
            fakeResAdd,
            fakeResRemove,
            fakeResCommit,
            &ledger,
        );
        var env = try qs.config.snapshot();
        env.warm_pool_bytes = 0;
        const ctx_val: qs.Context = .{
            .allocator = std.testing.allocator,
            .dev = .{ .vt = v, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .cuda }, .env = env, .facts = facts },
            .queue = .{ .vt = v, .raw = @ptrFromInt(0x2000) },
            .pipelines = qs.PipelineCache.init(std.testing.allocator),
            .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, v, hc),
            .hold_ctx = hc,
        };
        const rt = try quickmlx.mlx.slice_a_test.installGlobalHeadlessRuntimeForTest(ctx_val);
        return .{ .hc = hc, .pool = quickmlx.mlx.slice_a_test.runtimePoolForTest(rt) };
    }
};

test "ext_cabi: qs_ext_init_backend, qs_ext_arena_create and qs_ext_shutdown reach the process runtime" {
    ensureGlobalBuilding();
    defer ensureGlobalBuilding();
    quickmlx.mlx.shutdown();

    // An arena needs the page size and the buffer limit of the device.
    var prof: qs.quickdevice.DeviceProfile = .{};
    defer prof.deinit(std.testing.allocator);
    try prof.setField(std.testing.allocator, .page_size, 16384, .host);
    try prof.setField(std.testing.allocator, .max_buffer_bytes, 64 * 1024 * 1024, .host);
    try prof.setField(std.testing.allocator, .recommended_working_set_bytes, 128 * 1024 * 1024, .host);
    const facts = try qs.device_facts.initForTest(&prof);
    defer qs.device_facts.deinitForTest(facts);
    HeadlessMlxFixture.facts = facts;
    defer HeadlessMlxFixture.facts = null;

    var vt = HeadlessMlxFixture.baseVTable();
    vt.bufferAlloc = HeadlessMlxFixture.bufAlloc;
    const installed = try HeadlessMlxFixture.install(&vt);
    defer installed.deinit();

    seedStale();
    const a = runtime_exports.qs_ext_arena_create(4096) orelse return error.TestUnexpectedResult;
    try expectCleared();
    try std.testing.expectEqual(@as(usize, 0), c_abi.qs_ext_arena_used(a));
    c_abi.qs_ext_arena_destroy(a);

    // An error of the runtime comes back as null with its name.
    HeadlessMlxFixture.fail_alloc.store(true, .release);
    seedStale();
    try std.testing.expectEqual(@as(?*anyopaque, null), runtime_exports.qs_ext_arena_create(1 << 20));
    try std.testing.expectEqualStrings("qs_ext_arena_create: BufferAllocFailed", lastErrSlice());
    HeadlessMlxFixture.fail_alloc.store(false, .release);

    seedStale();
    try std.testing.expectEqual(@as(c_int, 0), runtime_exports.qs_ext_shutdown());
    try expectCleared();

    // Metal starts where a device exists. Without one the call fails and names the backend.
    seedStale();
    if (runtime_exports.qs_ext_init_backend(0) == 0) {
        try expectCleared();
    } else {
        try std.testing.expect(std.mem.startsWith(u8, lastErrSlice(), "qs_ext_init_backend(metal): "));
    }
}

test "ext_cabi: 28 qs_mlx_prewarm_pool clears stale error on budget 0 and explains every 0-byte failure (#396)" {
    quickmlx.mlx.shutdown();

    // 1. budget_bytes == 0 is a strict no-op: returns 0 and clears stale last error.
    seedStale();
    try std.testing.expectEqual(@as(usize, 0), mlx_c_abi.qs_mlx_prewarm_pool(0));
    try expectCleared();

    // 2. Headless runtime tests covering success + every 0-byte failure reason (works on macOS + Linux).
    HeadlessMlxFixture.vt = HeadlessMlxFixture.baseVTable();
    HeadlessMlxFixture.vt.bufferAlloc = HeadlessMlxFixture.bufAlloc;
    HeadlessMlxFixture.vt.residencyAdd = HeadlessMlxFixture.fakeResAdd;
    HeadlessMlxFixture.vt.residencyRemove = HeadlessMlxFixture.fakeResRemove;
    HeadlessMlxFixture.vt.residencyCommit = HeadlessMlxFixture.fakeResCommit;
    const fx = try HeadlessMlxFixture.install(&HeadlessMlxFixture.vt);
    defer fx.deinit();

    // 2a. Budget smaller than minimum warm slab (64 KiB) returns 0 with diagnostic.
    seedStale();
    try std.testing.expectEqual(@as(usize, 0), mlx_c_abi.qs_mlx_prewarm_pool(1024));
    try expectFreshError();
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "minimum warm slab") != null);

    // 2b. Valid budget warms slabs and clears stale error.
    seedStale();
    try std.testing.expectEqual(@as(usize, 64 * 1024), mlx_c_abi.qs_mlx_prewarm_pool(64 * 1024));
    try expectCleared();

    // 2c. Pool already at cache limit returns 0 with diagnostic.
    _ = fx.pool.setCacheLimit(64 * 1024);
    seedStale();
    try std.testing.expectEqual(@as(usize, 0), mlx_c_abi.qs_mlx_prewarm_pool(64 * 1024));
    try expectFreshError();
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "already at cache limit") != null);

    // 2d. Remaining cache headroom below minimum warm slab (96 KiB limit, 64 KiB pooled -> 32 KiB left).
    _ = fx.pool.setCacheLimit(96 * 1024);
    seedStale();
    try std.testing.expectEqual(@as(usize, 0), mlx_c_abi.qs_mlx_prewarm_pool(64 * 1024));
    try expectFreshError();
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "remaining cache headroom") != null);

    // 2e. Cache limit == 0 returns 0 with diagnostic.
    _ = fx.pool.setCacheLimit(0);
    seedStale();
    try std.testing.expectEqual(@as(usize, 0), mlx_c_abi.qs_mlx_prewarm_pool(1024 * 1024));
    try expectFreshError();
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "cache limit is 0") != null);

    // 2f. Allocation failure on first slab returns 0 with diagnostic.
    _ = fx.pool.setCacheLimit(16 * 1024 * 1024);
    HeadlessMlxFixture.fail_alloc.store(true, .release);
    seedStale();
    try std.testing.expectEqual(@as(usize, 0), mlx_c_abi.qs_mlx_prewarm_pool(1024 * 1024));
    try expectFreshError();
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "failed to allocate") != null);
}

test "ext_cabi: 29 qs_mlx_commit_residency clears stale error pre-init and commits when runtime is active (#396)" {
    quickmlx.mlx.shutdown();

    // Pre-init: strictly infallible no-op that clears stale error.
    seedStale();
    mlx_c_abi.qs_mlx_commit_residency();
    try expectCleared();

    HeadlessMlxFixture.vt = HeadlessMlxFixture.baseVTable();
    HeadlessMlxFixture.vt.bufferAlloc = HeadlessMlxFixture.bufAlloc;
    HeadlessMlxFixture.vt.residencyAdd = HeadlessMlxFixture.fakeResAdd;
    HeadlessMlxFixture.vt.residencyRemove = HeadlessMlxFixture.fakeResRemove;
    HeadlessMlxFixture.vt.residencyCommit = HeadlessMlxFixture.fakeResCommit;
    const fx = try HeadlessMlxFixture.install(&HeadlessMlxFixture.vt);
    defer fx.deinit();

    // Mark residency dirty so commitResident() invokes the backend hook.
    _ = fx.hc.addResident(@ptrFromInt(0x5000));
    const before = HeadlessMlxFixture.res_commits.load(.acquire);
    seedStale();
    mlx_c_abi.qs_mlx_commit_residency();
    try expectCleared();
    try std.testing.expectEqual(before + 1, HeadlessMlxFixture.res_commits.load(.acquire));
    _ = fx.hc.evictResident(@ptrFromInt(0x5000));
}

test "ext_cabi: 30 qs_mlx_set_stream_cb_dispatches reports error pre-init and clears stale error when active (#396)" {
    quickmlx.mlx.shutdown();

    // Pre-init: returns default 48 without persisting and sets fresh error explaining why.
    seedStale();
    try std.testing.expectEqual(
        qs.FlushPolicy.defaults.decode_dispatches,
        mlx_c_abi.qs_mlx_set_stream_cb_dispatches(128),
    );
    try expectFreshError();
    try std.testing.expect(std.mem.indexOf(u8, lastErrSlice(), "not initialized") != null);

    HeadlessMlxFixture.vt = HeadlessMlxFixture.baseVTable();
    HeadlessMlxFixture.vt.bufferAlloc = HeadlessMlxFixture.bufAlloc;
    HeadlessMlxFixture.vt.residencyAdd = HeadlessMlxFixture.fakeResAdd;
    HeadlessMlxFixture.vt.residencyRemove = HeadlessMlxFixture.fakeResRemove;
    HeadlessMlxFixture.vt.residencyCommit = HeadlessMlxFixture.fakeResCommit;
    const fx = try HeadlessMlxFixture.install(&HeadlessMlxFixture.vt);
    defer fx.deinit();

    // Active runtime: persists value, returns previous threshold, clears stale error.
    seedStale();
    try std.testing.expectEqual(@as(u32, 48), mlx_c_abi.qs_mlx_set_stream_cb_dispatches(512));
    try expectCleared();

    seedStale();
    try std.testing.expectEqual(@as(u32, 512), mlx_c_abi.qs_mlx_set_stream_cb_dispatches(99999));
    try expectCleared();

    // 0 restores default (48) and returns the clamped previous value (8192).
    seedStale();
    try std.testing.expectEqual(@as(u32, 8192), mlx_c_abi.qs_mlx_set_stream_cb_dispatches(0));
    try expectCleared();
}

test "ext_cabi: 31 qs_mlx_set_enable_tf32 / qs_mlx_get_enable_tf32 toggle, restore, and reject invalid values (#1369)" {
    defer _ = mlx_c_abi.qs_mlx_set_enable_tf32(-1);

    // Invalid values fail closed with fresh qs_ext_last_error() populated.
    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), mlx_c_abi.qs_mlx_set_enable_tf32(2));
    try expectFreshError();
    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), mlx_c_abi.qs_mlx_set_enable_tf32(-2));
    try expectFreshError();

    // Valid values clear stale errors and round-trip through getter.
    seedStale();
    try std.testing.expectEqual(@as(c_int, 0), mlx_c_abi.qs_mlx_set_enable_tf32(0));
    try expectCleared();
    seedStale();
    try std.testing.expectEqual(@as(c_int, 0), mlx_c_abi.qs_mlx_get_enable_tf32());
    try expectCleared();

    seedStale();
    try std.testing.expectEqual(@as(c_int, 0), mlx_c_abi.qs_mlx_set_enable_tf32(1));
    try expectCleared();
    seedStale();
    try std.testing.expectEqual(@as(c_int, 1), mlx_c_abi.qs_mlx_get_enable_tf32());
    try expectCleared();

    // -1 restores the qsenv default (enabled = 1 when MLX_ENABLE_TF32 is unset).
    seedStale();
    try std.testing.expectEqual(@as(c_int, 0), mlx_c_abi.qs_mlx_set_enable_tf32(-1));
    try expectCleared();
    try std.testing.expectEqual(@as(c_int, 1), mlx_c_abi.qs_mlx_get_enable_tf32());
}

test "ext_cabi: 31b qs_mlx_set_enable_int8_qmm / qs_mlx_get_enable_int8_qmm toggle, restore, and reject invalid values (#1501)" {
    defer _ = mlx_c_abi.qs_mlx_set_enable_int8_qmm(-1);

    // Invalid values fail closed with fresh qs_ext_last_error() populated.
    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), mlx_c_abi.qs_mlx_set_enable_int8_qmm(2));
    try expectFreshError();
    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), mlx_c_abi.qs_mlx_set_enable_int8_qmm(-2));
    try expectFreshError();

    // Valid values clear stale errors and round-trip through getter.
    seedStale();
    try std.testing.expectEqual(@as(c_int, 0), mlx_c_abi.qs_mlx_set_enable_int8_qmm(1));
    try expectCleared();
    seedStale();
    try std.testing.expectEqual(@as(c_int, 1), mlx_c_abi.qs_mlx_get_enable_int8_qmm());
    try expectCleared();

    seedStale();
    try std.testing.expectEqual(@as(c_int, 0), mlx_c_abi.qs_mlx_set_enable_int8_qmm(0));
    try expectCleared();
    seedStale();
    try std.testing.expectEqual(@as(c_int, 0), mlx_c_abi.qs_mlx_get_enable_int8_qmm());
    try expectCleared();

    // -1 restores the qsenv default (disabled = 0 when MLX_ENABLE_INT8_QMM is unset).
    seedStale();
    try std.testing.expectEqual(@as(c_int, 0), mlx_c_abi.qs_mlx_set_enable_int8_qmm(-1));
    try expectCleared();
    try std.testing.expectEqual(@as(c_int, 0), mlx_c_abi.qs_mlx_get_enable_int8_qmm());
}

test "ext_cabi: 32 qs_mlx_quantized_matmul_global_scale null and error contract" {
    seedStale();
    try std.testing.expectEqual(
        @as(c_int, -1),
        mlx_c_abi.qs_mlx_quantized_matmul_global_scale(null, null, null, null, null, true, false, 0, false, 0, "nvfp4", null, null),
    );
    try expectFreshError();

    var out: ?*anyopaque = null;
    seedStale();
    try std.testing.expectEqual(
        @as(c_int, -1),
        mlx_c_abi.qs_mlx_quantized_matmul_global_scale(&out, null, null, null, null, true, false, 0, false, 0, "nvfp4", null, null),
    );
    try expectFreshError();
}

test "ext_cabi: 33 qs_mlx_array_writable_data null contract" {
    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), mlx_c_abi.qs_mlx_array_writable_data(null, null));
    try expectFreshError();
    var out: ?*anyopaque = @ptrFromInt(8);
    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), mlx_c_abi.qs_mlx_array_writable_data(&out, null));
    try expectFreshError();
    try std.testing.expect(out == null);
}

test "ext_cabi: 34 qs_mlx_fast_metal_kernel_set_math_mode null and invalid contract" {
    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), mlx_c_abi.qs_mlx_fast_metal_kernel_set_math_mode(null, 0));
    try expectFreshError();
}

test "ext_cabi: 35 qs_mlx_fast_gated_delta_update_states null and error contract" {
    seedStale();
    try std.testing.expectEqual(
        @as(c_int, -1),
        mlx_c_abi.qs_mlx_fast_gated_delta_update_states(null, null, null, null, null, null, null, null, false, 0, true, null),
    );
    try expectFreshError();

    var out: ?*anyopaque = null;
    seedStale();
    try std.testing.expectEqual(
        @as(c_int, -1),
        mlx_c_abi.qs_mlx_fast_gated_delta_update_states(&out, null, null, null, null, null, null, null, false, 0, true, null),
    );
    try expectFreshError();
}

test "ext_cabi: 36 qs_mlx_io_gguf_get_metadata_keys null and happy-path contract" {
    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), mlx_c_abi.qs_mlx_io_gguf_get_metadata_keys(null, null));
    try expectFreshError();

    var keys_ctx: ?*anyopaque = null;
    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), mlx_c_abi.qs_mlx_io_gguf_get_metadata_keys(&keys_ctx, null));
    try expectFreshError();

    const g = quickmlx.mlx.mlx_io_gguf_new();
    defer _ = quickmlx.mlx.mlx_io_gguf_free(g);
    try std.testing.expectEqual(@as(c_int, 0), quickmlx.mlx.mlx_io_gguf_set_metadata_string(g, "arch", "llama"));
    try std.testing.expectEqual(@as(c_int, 0), mlx_c_abi.qs_mlx_io_gguf_get_metadata_keys(&keys_ctx, g.ctx));
    const keys: quickmlx.mlx.mlx_vector_string = .{ .ctx = keys_ctx };
    defer _ = quickmlx.mlx.mlx_vector_string_free(keys);
    try std.testing.expectEqual(@as(usize, 1), quickmlx.mlx.mlx_vector_string_size(keys));
    var got: [*:0]const u8 = "";
    try std.testing.expectEqual(@as(c_int, 0), quickmlx.mlx.mlx_vector_string_get(&got, keys, 0));
    try std.testing.expectEqualStrings("arch", std.mem.span(got));
}
