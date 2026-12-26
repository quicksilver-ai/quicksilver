// SPDX-License-Identifier: Apache-2.0
//! Row family `llm_ref` (LLM-REF-LEN-1) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        // Single-owner checked shape-product guards in `packages/qs_test_support/src/llm_ref.zig` (#1140):
        // forbid raw `*` / `*%` / `*|*` inside `.len` comparisons and `for (0..n)` bounds.
        .id = "LLM-REF-LEN-1",
        .added_by = "llm-ref-1140",
        .scope = &.{"packages/qs_test_support/src/llm_ref.zig"},
        .owners = &.{
            .{ .path = "packages/qs_test_support/src/llm_ref.zig", .decl = "checkedProduct" },
        },
        .allow = &.{},
        .include_tests = false,
        .rule = .{ .no_raw_mul_in_len_guard = {} },
    },
};

test "LLM-REF-LEN-1: forbids raw multiplications in .len guards and for-range bounds in src/llm_ref.zig (#1140)" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectCleanParse = th.expectCleanParse;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;
    const row = findLiveRow("LLM-REF-LEN-1") orelse return error.MissingLlmRefLen1Row;
    const single = [_]zc.Row{row};

    const red_cases = [_][]const u8{
        "fn checkedProduct(dims: []const usize) usize { return dims.len; }\npub fn f(x: []const u16, r: usize, h: usize) bool { return x.len < r * h; }\n",
        "fn checkedProduct(dims: []const usize) usize { return dims.len; }\npub fn f(x: []const u16, r: usize, h: usize) bool { return r * h > x.len; }\n",
        "fn checkedProduct(dims: []const usize) usize { return dims.len; }\npub fn f(x: []const u16, a: usize, b: usize, c: usize) bool { return x.len < a * b * c; }\n",
        "fn checkedProduct(dims: []const usize) usize { return dims.len; }\npub fn f(x: []const u16, r: usize, h: usize) bool { return x.len < r *% h; }\n",
        "fn checkedProduct(dims: []const usize) usize { return dims.len; }\npub fn f(t: usize, r: usize) void { for (0..t * r) |_| {} }\n",
        "fn checkedProduct(dims: []const usize) usize { return dims.len; }\npub fn f(x: []const u16, r: usize, h: usize) bool { const need = r *% h; return x.len < need; }\n",
        "fn checkedProduct(dims: []const usize) usize { return dims.len; }\npub fn f(x: []const u16, a: usize, b: usize) bool { const t = a * b; const need = t; return x.len < need; }\n",
        "fn checkedProduct(dims: []const usize) usize { return dims.len; }\npub fn f(t: usize, r: usize) void { const total = t * r; for (0..total) |_| {} }\n",
    };
    for (red_cases) |src| {
        try expectCleanParse(a, src);
        var rep = try zc.checkSource(a, "packages/qs_test_support/src/llm_ref.zig", src, &single, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expect(hasFindingId(&rep, "LLM-REF-LEN-1"));
    }

    const green_src =
        \\fn checkedProduct(dims: []const usize) !usize {
        \\    var acc: usize = 1;
        \\    for (dims) |d| acc = try std.math.mul(usize, acc, d);
        \\    return acc;
        \\}
        \\pub fn f(x: []const u16, r: usize, h: usize, scale: f32) !f32 {
        \\    const need = try checkedProduct(&.{ r, h });
        \\    if (x.len < need) return error.InvalidShape;
        \\    var s: f32 = 1.0;
        \\    for (0..need) |i| {
        \\        s = s * scale + @as(f32, @floatFromInt(x[i]));
        \\    }
        \\    return s;
        \\}
        \\
    ;
    try expectCleanParse(a, green_src);
    var rep = try zc.checkSource(a, "packages/qs_test_support/src/llm_ref.zig", green_src, &single, NO_ALLOW);
    defer rep.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
}
