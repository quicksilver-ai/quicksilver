// SPDX-License-Identifier: Apache-2.0
//! Row family `rt` (RT-1: RuntimeOwner single-owner lifetime gate) and its tests (`#777` D5).

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        .id = "RT-1",
        .added_by = "runtime-lifetime-777",
        .scope = &.{"src/mlx_compat/mlx.zig"},
        .owners = &.{
            .{ .path = "src/mlx_compat/mlx.zig", .decl = "RuntimeOwner" },
        },
        .include_tests = false,
        .rule = .{ .names_only_in_owners = .{
            .names = &.{
                .{ .exact = "g_rt_owner" },
                .{ .exact = "TEARING_DOWN" },
                .{ .exact = "drain_mu" },
                .{ .exact = "drain_cond" },
                .{ .exact = "lifecycle_mu" },
                .{ .exact = "tls_rt_lease_depth" },
                .{ .exact = "tls_rt_leased" },
                .{ .exact = "tls_no_runtime_block" },
            },
        } },
    },
};

test "RT-1 confines RuntimeOwner gate and TLS lease internals to RuntimeOwner (#777 D5)" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectSingleFinding = th.expectSingleFinding;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;
    const rt1_row = findLiveRow("RT-1") orelse return error.MissingRt1Row;

    // 1. Passing control: RuntimeOwner itself may reference every confined name.
    {
        const test_rows = [_]zc.Row{rt1_row};
        var st = try zc.rules.RunState.init(a, &test_rows, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        const good =
            \\const RuntimeOwner = struct {
            \\    const TEARING_DOWN: u64 = 1 << 63;
            \\    var g_rt_owner: u64 = 0;
            \\    var drain_mu: u32 = 0;
            \\    var drain_cond: u32 = 0;
            \\    var lifecycle_mu: u32 = 0;
            \\    threadlocal var tls_rt_lease_depth: u32 = 0;
            \\    threadlocal var tls_rt_leased: ?*anyopaque = null;
            \\    threadlocal var tls_no_runtime_block: u32 = 0;
            \\    pub fn ok() u64 {
            \\        _ = drain_mu;
            \\        _ = drain_cond;
            \\        _ = lifecycle_mu;
            \\        _ = tls_rt_lease_depth;
            \\        _ = tls_rt_leased;
            \\        _ = tls_no_runtime_block;
            \\        return g_rt_owner | TEARING_DOWN;
            \\    }
            \\};
            \\pub fn caller() u64 { return RuntimeOwner.ok(); }
            \\
        ;
        try zc.rules.checkBytes(a, "src/mlx_compat/mlx.zig", good, &test_rows, NO_ALLOW, &st, &r);
        try st.finalize(a, &test_rows, NO_ALLOW, &r);
        try std.testing.expectEqual(@as(usize, 0), r.findings.items.len);
    }

    // 2. Negative fixtures: every confined identifier referenced outside RuntimeOwner is refused.
    const bad_cases = [_]struct { name: []const u8, body: []const u8 }{
        .{ .name = "g_rt_owner", .body = "const RuntimeOwner = struct { var x: u32 = 0; };\nfn leak() void { _ = g_rt_owner; }\n" },
        .{ .name = "TEARING_DOWN", .body = "const RuntimeOwner = struct { var x: u32 = 0; };\nfn leak() void { _ = TEARING_DOWN; }\n" },
        .{ .name = "drain_mu", .body = "const RuntimeOwner = struct { var x: u32 = 0; };\nfn leak() void { _ = drain_mu; }\n" },
        .{ .name = "drain_cond", .body = "const RuntimeOwner = struct { var x: u32 = 0; };\nfn leak() void { _ = drain_cond; }\n" },
        .{ .name = "lifecycle_mu", .body = "const RuntimeOwner = struct { var x: u32 = 0; };\nfn leak() void { _ = lifecycle_mu; }\n" },
        .{ .name = "tls_rt_lease_depth", .body = "const RuntimeOwner = struct { var x: u32 = 0; };\nfn leak() void { _ = tls_rt_lease_depth; }\n" },
        .{ .name = "tls_rt_leased", .body = "const RuntimeOwner = struct { var x: u32 = 0; };\nfn leak() void { _ = tls_rt_leased; }\n" },
        .{ .name = "tls_no_runtime_block", .body = "const RuntimeOwner = struct { var x: u32 = 0; };\nfn leak() void { _ = tls_no_runtime_block; }\n" },
    };
    try std.testing.expectEqual(rt1_row.rule.names_only_in_owners.names.len, bad_cases.len);
    for (bad_cases) |bc| {
        const test_rows = [_]zc.Row{rt1_row};
        var st = try zc.rules.RunState.init(a, &test_rows, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, "src/mlx_compat/mlx.zig", bc.body, &test_rows, NO_ALLOW, &st, &r);
        try st.finalize(a, &test_rows, NO_ALLOW, &r);
        try expectSingleFinding(&r, "RT-1", 2, 22, "leak");
        try std.testing.expect(std.mem.indexOf(u8, r.findings.items[0].message, bc.name) != null);
    }

    // 3. Fail-closed: renaming RuntimeOwner triggers ZC-SCOPE.
    {
        const test_rows = [_]zc.Row{rt1_row};
        var st = try zc.rules.RunState.init(a, &test_rows, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        const renamed = "const RuntimeOwnerRenamed = struct { var x: u32 = 0; };\n";
        try zc.rules.checkBytes(a, "src/mlx_compat/mlx.zig", renamed, &test_rows, NO_ALLOW, &st, &r);
        try st.finalize(a, &test_rows, NO_ALLOW, &r);
        try expectSingleFinding(&r, "ZC-SCOPE", 1, 1, null);
        try std.testing.expect(std.mem.indexOf(u8, r.findings.items[0].message, "RuntimeOwner") != null);
    }
}
