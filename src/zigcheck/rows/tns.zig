// SPDX-License-Identifier: Apache-2.0
//! Row family `tns` (TNS-LOC-1) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        // Tensor location single owner (#1155): only `src/types.zig` may name `TensorLoc`
        // or access `tensor_loc` outside test blocks. Every caller goes through `Tensor`
        // read accessors and checked owner mutators (`advanceBytes`, `advanceForReplay`,
        // `rebindBuffer`, `withInline`, `withHost`, `clearBacking`, `withPatch`, `clearPatch`,
        // `resolvePatchView`, `reinterpretDType`, `fromExternalView`, `reconcileExternalOp`).
        .id = "TNS-LOC-1",
        .added_by = "tensor-loc-owner-1155",
        .scope = &.{ "src/", "packages/" },
        .owners = &.{
            .{ .path = "src/types.zig" },
        },
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "TensorLoc" },
                    .{ .exact = "tensor_loc" },
                },
            },
        },
    },
};

test "TNS-LOC-1 confines TensorLoc and tensor_loc to src/types.zig outside test blocks" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectCleanParse = th.expectCleanParse;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;

    const a = std.testing.allocator;
    const row = findLiveRow("TNS-LOC-1") orelse return error.MissingTnsLoc1Row;
    try std.testing.expect(!row.include_tests);
    try std.testing.expectEqual(@as(usize, 0), row.allow.len);
    const single = [_]zc.Row{row};

    // Negative fixtures: non-owner files touching TensorLoc or tensor_loc must be rejected.
    const reds = [_]struct { path: []const u8, src: []const u8 }{
        .{ .path = "src/replay.zig", .src = "pub fn bad(t: anytype) void { t.tensor_loc = .none; }\n" },
        .{ .path = "src/mlx_compat/mlx.zig", .src = "pub fn bad(loc: TensorLoc) void { _ = loc; }\n" },
        .{ .path = "packages/groups/qwen4/src/controls.zig", .src = "pub fn bad(t: anytype) bool { return t.tensor_loc == .none; }\n" },
    };
    for (reds) |c| {
        try expectCleanParse(a, c.src);
        var rep = try zc.checkSource(a, c.path, c.src, &single, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expect(hasFindingId(&rep, "TNS-LOC-1"));
    }

    // Positive fixtures: src/types.zig and test blocks in other files are allowed.
    const green_owner =
        \\pub const TensorLoc = union(enum) { none };
        \\pub fn ok(t: anytype) TensorLoc { return t.tensor_loc; }
        \\
    ;
    const green_test = "test \"ok\" { var x: TensorLoc = .none; _ = x.tensor_loc; }\n";
    try expectCleanParse(a, green_owner);
    try expectCleanParse(a, green_test);
    var rep: zc.Report = .{};
    defer rep.deinit(a);
    var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
    defer st.deinit(a);
    try zc.rules.checkBytes(a, "src/types.zig", green_owner, &single, NO_ALLOW, &st, &rep);
    try zc.rules.checkBytes(a, "src/replay.zig", green_test, &single, NO_ALLOW, &st, &rep);
    try st.finalize(a, &single, NO_ALLOW, &rep);
    try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
}
