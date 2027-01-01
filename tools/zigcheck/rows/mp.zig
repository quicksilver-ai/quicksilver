// SPDX-License-Identifier: Apache-2.0
//! Row family `mp` (MP-1, MP-2) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        .id = "MP-1",
        .added_by = "residency-rev3.0",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/quicksilver-core/pool.zig" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "acquireOutput" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "NativeGraph.replayIntoOpenStream" },
        },
        .include_tests = false,
        .rule = .{ .names_only_in_owners = .{
            .names = &.{
                .{ .exact = "acquireForGpuTimeline" },
                .{ .exact = "acquireForGpuAvoidingTimeline" },
                .{ .exact = "timeline" },
            },
        } },
    },
    .{
        .id = "MP-2",
        .added_by = "residency-rev3.0",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/quicksilver-core/lifecycle/hold.zig" },
            .{ .path = "packages/quicksilver-core/encoder.zig", .decl = "CommandBuffer.beginTimelineWithHoldContext" },
            .{ .path = "packages/quicksilver-core/encoder.zig", .decl = "CommandBuffer.beginWithHoldContextImpl" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "ActiveStream.openEagerLocked" },
        },
        .include_tests = false,
        .rule = .{ .names_only_in_owners = .{
            .names = &.{
                .{ .exact = "beginTimelineWithHoldContext" },
                .{ .exact = "is_timeline" },
            },
        } },
    },
};

test "MP-1 and MP-2 enforce single-caller timeline acquire and timeline CB begin" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectSingleFinding = th.expectSingleFinding;
    const a = std.testing.allocator;
    const mp1_row = for (zc.table.rows) |row| {
        if (std.mem.eql(u8, row.id, "MP-1")) break row;
    } else return error.MissingRow;
    const mp2_row = for (zc.table.rows) |row| {
        if (std.mem.eql(u8, row.id, "MP-2")) break row;
    } else return error.MissingRow;
    const mp1 = [_]zc.Row{mp1_row};
    const mp2 = [_]zc.Row{mp2_row};

    // 1. MP-1: allowed inside the timeline owners; refused in `allocOutputBox` / `mlx_empty`.
    {
        const ok_src =
            \\fn acquireOutput() void { _ = pool.acquireForGpuTimeline(64); }
            \\const NativeGraph = struct {
            \\    pub fn replayIntoOpenStream() void { _ = pool.acquireForGpuAvoidingTimeline(64, &.{}, &.{}); }
            \\};
            \\
        ;
        var st = try zc.rules.RunState.init(a, &mp1, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, "packages/quicksilver-core/pool.zig", "pub const ok = 1;\n", &mp1, NO_ALLOW, &st, &r);
        try zc.rules.checkBytes(a, "packages/quickmlx/src/mlx.zig", ok_src, &mp1, NO_ALLOW, &st, &r);
        try st.finalize(a, &mp1, NO_ALLOW, &r);
        try std.testing.expectEqual(@as(usize, 0), r.findings.items.len);
    }
    {
        const bad_src =
            \\fn acquireOutput() void {}
            \\fn encodeCustomOp() void {}
            \\const NativeGraph = struct { pub fn replayIntoOpenStream() void {} };
            \\fn allocOutputBox() void { _ = pool.acquireForGpuTimeline(64); }
            \\
        ;
        var st = try zc.rules.RunState.init(a, &mp1, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, "packages/quicksilver-core/pool.zig", "pub const ok = 1;\n", &mp1, NO_ALLOW, &st, &r);
        try zc.rules.checkBytes(a, "packages/quickmlx/src/mlx.zig", bad_src, &mp1, NO_ALLOW, &st, &r);
        try st.finalize(a, &mp1, NO_ALLOW, &r);
        try expectSingleFinding(&r, "MP-1", 4, 37, "allocOutputBox");
    }

    // 2. MP-2: allowed inside `ActiveStream.openEagerLocked`; refused in `openExternalLocked` or direct `.is_timeline` write.
    const enc_stub =
        \\const CommandBuffer = struct {
        \\    pub fn beginTimelineWithHoldContext() void {}
        \\    fn beginWithHoldContextImpl() void {}
        \\};
        \\
    ;
    {
        const ok_src =
            \\const ActiveStream = struct {
            \\    fn openEagerLocked() void { _ = CommandBuffer.beginTimelineWithHoldContext(q, false, hc); }
            \\};
            \\
        ;
        var st = try zc.rules.RunState.init(a, &mp2, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, "packages/quicksilver-core/lifecycle/hold.zig", "pub const ok = 1;\n", &mp2, NO_ALLOW, &st, &r);
        try zc.rules.checkBytes(a, "packages/quicksilver-core/encoder.zig", enc_stub, &mp2, NO_ALLOW, &st, &r);
        try zc.rules.checkBytes(a, "packages/quickmlx/src/mlx.zig", ok_src, &mp2, NO_ALLOW, &st, &r);
        try st.finalize(a, &mp2, NO_ALLOW, &r);
        try std.testing.expectEqual(@as(usize, 0), r.findings.items.len);
    }
    {
        const bad_src =
            \\const ActiveStream = struct {
            \\    fn openEagerLocked() void {}
            \\    fn openExternalLocked() void { _ = CommandBuffer.beginTimelineWithHoldContext(q, false, hc); }
            \\};
            \\
        ;
        var st = try zc.rules.RunState.init(a, &mp2, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, "packages/quicksilver-core/lifecycle/hold.zig", "pub const ok = 1;\n", &mp2, NO_ALLOW, &st, &r);
        try zc.rules.checkBytes(a, "packages/quicksilver-core/encoder.zig", enc_stub, &mp2, NO_ALLOW, &st, &r);
        try zc.rules.checkBytes(a, "packages/quickmlx/src/mlx.zig", bad_src, &mp2, NO_ALLOW, &st, &r);
        try st.finalize(a, &mp2, NO_ALLOW, &r);
        try expectSingleFinding(&r, "MP-2", 3, 54, "ActiveStream.openExternalLocked");
    }
    {
        const mlx_stub =
            \\const ActiveStream = struct { fn openEagerLocked() void {} };
            \\
        ;
        const bad_field_src =
            \\fn rogue() void { cb.holds.is_timeline = true; }
            \\
        ;
        var st = try zc.rules.RunState.init(a, &mp2, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, "packages/quicksilver-core/lifecycle/hold.zig", "pub const ok = 1;\n", &mp2, NO_ALLOW, &st, &r);
        try zc.rules.checkBytes(a, "packages/quicksilver-core/encoder.zig", enc_stub, &mp2, NO_ALLOW, &st, &r);
        try zc.rules.checkBytes(a, "packages/quickmlx/src/mlx.zig", mlx_stub, &mp2, NO_ALLOW, &st, &r);
        try zc.rules.checkBytes(a, "packages/quickllm/src/llm.zig", bad_field_src, &mp2, NO_ALLOW, &st, &r);
        try st.finalize(a, &mp2, NO_ALLOW, &r);
        try expectSingleFinding(&r, "MP-2", 1, 28, "rogue");
    }
}
