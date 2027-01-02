// SPDX-License-Identifier: Apache-2.0
//! Row family `me` (ME-1) and its tests (#1231).

const root = @import("../root.zig");
const Row = root.Row;

const import_mlx: []const []const u8 = &.{"@import(mlx.zig)"};
const export_bodies = "it holds bodies that mlx.zig forwards to; callers still enter through api.zig";

pub const rows = [_]Row{
    .{
        // One-owner error frame enforcement (#1231):
        // 1. Global error commit (`commitGlobalError`) is confined to `finalizeErrFrame`,
        //    `latchErrorForTest`, and `check`; direct `@import` of `mlx.zig` is confined to
        //    `packages/quickmlx/src/api.zig` so every C ABI and Zig caller enters through `ErrFrame`.
        // 2. Inside `packages/quickmlx/src/`: no unrecorded `return -1` outside `failErr`,
        //    no bare `failErr(@errorName(...))`, and no ignored `_ = f(...)` on any `c_int`
        //    function declared in `mlx.zig` (excluding `*_free` destructors and `fail*` helpers).
        .id = "ME-1",
        .added_by = "mlx-error-context-1231",
        .scope = &.{""},
        .except = &.{
            .{ .path = "packages/quickmlx/src/api.zig", .names = import_mlx, .reason = "the facade itself" },
            .{ .path = "packages/quickmlx/src/array_format.zig", .names = import_mlx, .reason = export_bodies },
            .{ .path = "packages/quickmlx/src/compile_kernel.zig", .names = import_mlx, .reason = export_bodies },
            .{ .path = "packages/quickmlx/src/compile_recipes.zig", .names = import_mlx, .reason = export_bodies },
            .{ .path = "packages/quickmlx/src/compile_trace.zig", .names = import_mlx, .reason = export_bodies },
            .{ .path = "packages/quickmlx/src/dtype_rules.zig", .names = import_mlx, .reason = export_bodies },
            .{ .path = "packages/quickmlx/src/linalg.zig", .names = import_mlx, .reason = export_bodies },
            .{ .path = "packages/quickmlx/src/ops_compositions.zig", .names = import_mlx, .reason = export_bodies },
            .{ .path = "packages/quickmlx/src/random_ext.zig", .names = import_mlx, .reason = export_bodies },
            .{ .path = "packages/quickmlx/src/stock_fft.zig", .names = import_mlx, .reason = export_bodies },
            .{ .path = "packages/quickmlx/src/waiting.zig", .names = import_mlx, .reason = export_bodies },
        },
        .owners = &.{
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "failErr" },
        },
        .allow = &.{},
        .include_tests = false,
        .rule = .no_unrecorded_neg_one_return,
    },
};

test "live row ME-1: enforces one-owner ErrFrame facade, commitGlobalError, no unrecorded -1, and no ignored c_int calls" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectCleanParse = th.expectCleanParse;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;

    const row = findLiveRow("ME-1") orelse return error.MissingMe1Row;
    try std.testing.expect(!row.include_tests);
    try std.testing.expectEqual(@as(usize, 0), row.allow.len);
    const single = [_]zc.Row{row};

    // Clean owners + api.zig facade + checked nested calls + destructor/fail discards pass.
    {
        const ok_mlx =
            \\fn writeFrameError(msg: []const u8) void { _ = msg; }
            \\fn commitGlobalError(msg: []const u8) void { _ = msg; }
            \\fn finalizeErrFrame(msg: []const u8) void { commitGlobalError(msg); }
            \\pub fn latchErrorForTest(msg: []const u8) void { commitGlobalError(msg); }
            \\pub fn check() void { commitGlobalError("boom"); }
            \\fn failErr(msg: []const u8) c_int {
            \\    writeFrameError(msg);
            \\    return -1;
            \\}
            \\pub fn mlx_array_free(x: anytype) c_int { _ = x; return 0; }
            \\pub fn mlx_array_set(dst: anytype, src: anytype) c_int { _ = dst; _ = src; return 0; }
            \\pub fn mlx_ok(x: anytype) c_int {
            \\    _ = mlx_array_free(x);
            \\    if (mlx_array_set(x, x) != 0) return failErr("bad");
            \\    return 0;
            \\}
            \\
        ;
        const ok_api =
            \\const raw = @import("mlx.zig");
            \\pub const mlx_ok = raw.mlx_ok;
            \\
        ;
        const ok_root =
            \\pub const mlx = @import("api.zig");
            \\
        ;
        try expectCleanParse(a, ok_mlx);
        try expectCleanParse(a, ok_api);
        try expectCleanParse(a, ok_root);
        var with_facade = row;
        with_facade.except = rows[0].except[0..1];
        const facade_rows = [_]zc.Row{with_facade};
        var st = try zc.rules.RunState.init(a, &facade_rows, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, "packages/quickmlx/src/mlx.zig", ok_mlx, &facade_rows, NO_ALLOW, &st, &r);
        try zc.rules.checkBytes(a, "packages/quickmlx/src/api.zig", ok_api, &facade_rows, NO_ALLOW, &st, &r);
        try zc.rules.checkBytes(a, "packages/quickmlx/src/root.zig", ok_root, &facade_rows, NO_ALLOW, &st, &r);
        try st.finalize(a, &facade_rows, NO_ALLOW, &r);
        try std.testing.expectEqual(@as(usize, 0), r.findings.items.len);
    }

    const owner_mlx =
        \\fn failErr(msg: []const u8) c_int { _ = msg; return -1; }
        \\pub fn mlx_array_set(x: anytype, y: anytype) c_int { _ = x; _ = y; return 0; }
        \\fn helperStatus() c_int { return 0; }
        \\
    ;

    // Planted failures inside packages/quickmlx/src/mlx.zig (Row 6 + Row 8).
    const mlx_reds = [_][]const u8{
        "pub fn mlx_bad() c_int { return -1; }\n",
        "pub fn mlx_bad(x: anytype) c_int { _ = x catch return -1; return 0; }\n",
        "pub fn mlx_bad(x: anytype) c_int { _ = x orelse return -1; return 0; }\n",
        "pub fn mlx_bad() c_int { return (-1); }\n",
        "pub fn mlx_bad() c_int { return @as(c_int, -1); }\n",
        "pub fn mlx_bad() c_int { return -%@as(c_int, 1); }\n",
        "pub fn mlx_bad(x: anytype) c_int { _ = x catch |e| return failErr(@errorName(e)); return 0; }\n",
        "fn mlx_bad() void { commitGlobalError(\"boom\"); }\n",
        "pub fn mlx_bad(x: anytype) c_int { _ = mlx_array_set(x, x); return 0; }\n",
        "pub fn mlx_bad() c_int { _ = helperStatus(); return 0; }\n",
    };
    for (mlx_reds) |bad| {
        const combined = try std.mem.concat(a, u8, &.{ owner_mlx, bad });
        defer a.free(combined);
        try expectCleanParse(a, combined);
        var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, "packages/quickmlx/src/mlx.zig", combined, &single, NO_ALLOW, &st, &r);
        try st.finalize(a, &single, NO_ALLOW, &r);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("ME-1", r.findings.items[0].row_id);
        try std.testing.expectEqualStrings("mlx_bad", r.findings.items[0].decl);
    }

    // Direct @import of mlx.zig outside api.zig must be rejected (Row 8).
    const import_reds = [_]struct { path: []const u8, src: []const u8 }{
        .{ .path = "packages/quicksilver-core/root.zig", .src = "pub const mlx = @import(\"../quickmlx/src/mlx.zig\");\n" },
        .{ .path = "packages/quickmlx/src/other.zig", .src = "const raw = @import(\"mlx.zig\");\n" },
    };
    for (import_reds) |case| {
        try expectCleanParse(a, case.src);
        var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, "packages/quickmlx/src/mlx.zig", owner_mlx, &single, NO_ALLOW, &st, &r);
        try zc.rules.checkBytes(a, case.path, case.src, &single, NO_ALLOW, &st, &r);
        try st.finalize(a, &single, NO_ALLOW, &r);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("ME-1", r.findings.items[0].row_id);
    }
}
