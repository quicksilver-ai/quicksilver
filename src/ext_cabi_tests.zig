//! Per-export C-ABI last-error tests for every exported symbol in `src/mlx_compat/c_abi.zig`.
//!
//! Enforces David's C-ABI last-error rule (errno/GetLastError pattern) via the shared
//! `cabi_error.Slot` module:
//! - Every exported function clears the calling thread's last error on entry / success.
//! - Every failing return records a non-empty, NUL-terminated error message distinct from any
//!   prior stale sentinel.
//! - `qs_ext_last_error()` never clears the slot.
//! - Errors are isolated per thread.

const std = @import("std");
const cabi_error = @import("cabi_error");
const qs = @import("quicksilver");
const ext = qs.ext;
const c_abi = @import("c_abi");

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
    try std.testing.expectEqualStrings("0.1.0", std.mem.span(c_abi.qs_version_string()));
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
    try std.testing.expectEqual(@as(c_int, -1), c_abi.qs_ext_init_backend(999));
    try expectFreshError();
}

test "ext_cabi: 05 qs_backend_load sets fresh error on null and missing path" {
    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), c_abi.qs_backend_load(null));
    try expectFreshError();

    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), c_abi.qs_backend_load("/nonexistent/libmissing_backend.dylib"));
    try expectFreshError();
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
    try std.testing.expectEqual(@as(c_int, 0), c_abi.qs_ext_shutdown());
    try expectCleared();

    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), c_abi.qs_ext_shutdown());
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

test "ext_cabi: 12 qs_ext_arena_create sets fresh error on zero capacity" {
    seedStale();
    try std.testing.expectEqual(@as(?*anyopaque, null), c_abi.qs_ext_arena_create(0));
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
        .name = "cabi.test.reg",
        .invoke = Dummy.invoke,
    };
    seedStale();
    try std.testing.expectEqual(@as(c_int, 0), c_abi.qs_ext_register_op(&desc));
    try expectCleared();
}

test "ext_cabi: 21 qs_ext_freeze clears on success and sets error when closed" {
    ensureGlobalBuilding();
    defer ensureGlobalBuilding();

    seedStale();
    try std.testing.expectEqual(@as(c_int, 0), c_abi.qs_ext_freeze());
    try expectCleared();

    try std.testing.expectEqual(@as(c_int, 0), c_abi.qs_ext_shutdown());
    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), c_abi.qs_ext_freeze());
    try expectFreshError();
}

test "ext_cabi: 22 qs_ext_has_op clears on valid name and sets error on null" {
    ensureGlobalBuilding();
    defer ensureGlobalBuilding();

    seedStale();
    try std.testing.expect(!c_abi.qs_ext_has_op("cabi.test.missing"));
    try expectCleared();

    seedStale();
    try std.testing.expect(!c_abi.qs_ext_has_op(null));
    try expectFreshError();
}

test "ext_cabi: 23 qs_ext_invoke_op sets error on null/unfrozen and clears on success" {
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
        .name = "cabi.test.inv",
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
}

test "ext_cabi: 24 qs_ext_list_ops clears on success and sets error when closed" {
    ensureGlobalBuilding();
    defer ensureGlobalBuilding();

    var cnt: usize = 0;
    var req: usize = 0;
    seedStale();
    try std.testing.expectEqual(@as(c_int, 0), c_abi.qs_ext_list_ops(null, 0, &cnt, &req));
    try expectCleared();

    try std.testing.expectEqual(@as(c_int, 0), c_abi.qs_ext_shutdown());
    seedStale();
    try std.testing.expectEqual(@as(c_int, -1), c_abi.qs_ext_list_ops(null, 0, &cnt, &req));
    try expectFreshError();
}

test "ext_cabi: 25 qs_ext_op_count clears stale error" {
    ensureGlobalBuilding();
    defer ensureGlobalBuilding();

    seedStale();
    try std.testing.expectEqual(@as(usize, 0), c_abi.qs_ext_op_count());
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
    const src = @embedFile("mlx_compat/c_abi.zig");
    const report = try cabi_error.auditExports(std.testing.allocator, src, .{
        .slot_ident = "Err",
        .getter_name = "qs_ext_last_error",
        .expected_exports = &c_abi.exported_symbols,
        .infallible_exports = &c_abi.infallible_symbols,
        .forbid_at_export = false,
    });
    try std.testing.expectEqual(c_abi.exported_symbols.len, report.export_count);
    try std.testing.expect(report.getter_found);
}
