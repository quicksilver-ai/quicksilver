// SPDX-License-Identifier: Apache-2.0
//! Row family `rt` (RT-1: RuntimeOwner single-owner lifetime gate) and its tests (`#777` D5).

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        .id = "RT-1",
        .added_by = "runtime-lifetime-777",
        .scope = &.{"packages/quickmlx/src/mlx.zig"},
        .owners = &.{
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "RuntimeOwner" },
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
    .{
        .id = "RT-2",
        .added_by = "runtime-epoch-id-1317",
        .scope = &.{ "src/", "packages/", "tools/zigcheck/", "tests/abi_facts_tests.zig" },
        .owners = &.{
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "RuntimeEpoch" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "AtomicRuntimeEpoch" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "ActiveStream" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "slice_a_test" },
        },
        .include_tests = false,
        .rule = .{ .names_only_in_owners = .{
            .names = &.{
                .{ .exact = "_raw" },
                .{ .exact = "resolveForRuntime" },
                .{ .exact = "openRuntimeEpoch" },
                .{ .exact = "flushAsyncIfEpoch" },
                .{ .exact = "isEpochTerminal" },
                .{ .exact = "isEpochCompleted" },
                .{ .exact = "isEpochSucceeded" },
                .{ .exact = "isEpochFailed" },
                .{ .exact = "waitForEpochTerminal" },
                .{ .exact = "waitForEpochSucceededWithTiming" },
                .{ .exact = "waitForCommittedEpoch" },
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
        try zc.rules.checkBytes(a, "packages/quickmlx/src/mlx.zig", good, &test_rows, NO_ALLOW, &st, &r);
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
        try zc.rules.checkBytes(a, "packages/quickmlx/src/mlx.zig", bc.body, &test_rows, NO_ALLOW, &st, &r);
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
        try zc.rules.checkBytes(a, "packages/quickmlx/src/mlx.zig", renamed, &test_rows, NO_ALLOW, &st, &r);
        try st.finalize(a, &test_rows, NO_ALLOW, &r);
        try expectSingleFinding(&r, "ZC-SCOPE", 1, 1, null);
        try std.testing.expect(std.mem.indexOf(u8, r.findings.items[0].message, "RuntimeOwner") != null);
    }
}

test "RT-2 confines RuntimeEpoch opening and raw-u64 epoch stream operations to owners (#1317)" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectSingleFinding = th.expectSingleFinding;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;
    const rt2_row = findLiveRow("RT-2") orelse return error.MissingRt2Row;
    const owner_stubs =
        \\pub const RuntimeEpoch = struct { _raw: u64 = 0, fn resolveForRuntime(self: @This(), id: u64) u64 { _ = id; return self._raw; } };
        \\const AtomicRuntimeEpoch = struct { fn load(e: RuntimeEpoch) u64 { return e._raw; } };
        \\const ActiveStream = struct {
        \\    fn openRuntimeEpoch(e: RuntimeEpoch) u64 { return e.resolveForRuntime(1); }
        \\    fn flushAsyncIfEpoch(x: u64) void { _ = x; }
        \\    fn isEpochTerminal(x: u64) bool { return x == 0; }
        \\    fn isEpochCompleted(x: u64) bool { return x == 0; }
        \\    fn isEpochSucceeded(x: u64) bool { return x == 0; }
        \\    fn isEpochFailed(x: u64) bool { return x == 0; }
        \\    fn waitForEpochTerminal(x: u64) void { _ = x; }
        \\    fn waitForEpochSucceededWithTiming(x: u64) void { _ = x; }
        \\    fn waitForCommittedEpoch(x: u64) void { _ = x; }
        \\};
        \\pub const slice_a_test = struct {};
        \\
    ;

    // 1. Passing control: owners may reference every confined identifier; external callers stay opaque.
    {
        const test_rows = [_]zc.Row{rt2_row};
        var st = try zc.rules.RunState.init(a, &test_rows, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, "packages/quickmlx/src/mlx.zig", owner_stubs ++ "pub fn caller(e: RuntimeEpoch) bool { return e.eql(e); }\n", &test_rows, NO_ALLOW, &st, &r);
        try st.finalize(a, &test_rows, NO_ALLOW, &r);
        try std.testing.expectEqual(@as(usize, 0), r.findings.items.len);
    }

    // 2. Negative fixtures: every confined identifier referenced outside its owners is refused.
    const bad_cases = [_]struct { name: []const u8, stmt: []const u8 }{
        .{ .name = "_raw", .stmt = "_ = e._raw;" },
        .{ .name = "resolveForRuntime", .stmt = "_ = e.resolveForRuntime(1);" },
        .{ .name = "openRuntimeEpoch", .stmt = "_ = st.openRuntimeEpoch(e);" },
        .{ .name = "flushAsyncIfEpoch", .stmt = "st.flushAsyncIfEpoch(1);" },
        .{ .name = "isEpochTerminal", .stmt = "_ = st.isEpochTerminal(1);" },
        .{ .name = "isEpochCompleted", .stmt = "_ = st.isEpochCompleted(1);" },
        .{ .name = "isEpochSucceeded", .stmt = "_ = st.isEpochSucceeded(1);" },
        .{ .name = "isEpochFailed", .stmt = "_ = st.isEpochFailed(1);" },
        .{ .name = "waitForEpochTerminal", .stmt = "st.waitForEpochTerminal(1);" },
        .{ .name = "waitForEpochSucceededWithTiming", .stmt = "st.waitForEpochSucceededWithTiming(1);" },
        .{ .name = "waitForCommittedEpoch", .stmt = "st.waitForCommittedEpoch(1);" },
    };
    try std.testing.expectEqual(rt2_row.rule.names_only_in_owners.names.len, bad_cases.len);
    for (bad_cases) |bc| {
        const test_rows = [_]zc.Row{rt2_row};
        var st = try zc.rules.RunState.init(a, &test_rows, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        const src_code = try std.fmt.allocPrint(a, "{s}fn leak(st: anytype, e: RuntimeEpoch) void {{ {s} }}\n", .{ owner_stubs, bc.stmt });
        defer a.free(src_code);
        try zc.rules.checkBytes(a, "packages/quickmlx/src/mlx.zig", src_code, &test_rows, NO_ALLOW, &st, &r);
        try st.finalize(a, &test_rows, NO_ALLOW, &r);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("RT-2", r.findings.items[0].row_id);
        try std.testing.expect(std.mem.indexOf(u8, r.findings.items[0].message, bc.name) != null);
    }

    // 3. Fail-closed: renaming RuntimeEpoch triggers ZC-SCOPE.
    {
        const test_rows = [_]zc.Row{rt2_row};
        var st = try zc.rules.RunState.init(a, &test_rows, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        const renamed =
            \\const AtomicRuntimeEpoch = struct {};
            \\const ActiveStream = struct {};
            \\pub const slice_a_test = struct {};
            \\
        ;
        try zc.rules.checkBytes(a, "packages/quickmlx/src/mlx.zig", renamed, &test_rows, NO_ALLOW, &st, &r);
        try st.finalize(a, &test_rows, NO_ALLOW, &r);
        try expectSingleFinding(&r, "ZC-SCOPE", 1, 1, null);
        try std.testing.expect(std.mem.indexOf(u8, r.findings.items[0].message, "RuntimeEpoch") != null);
    }
}
