// SPDX-License-Identifier: Apache-2.0
//! Row family `og` (OG-1, OG-1b, OG-2, OG-2b, OG-3, OG-4) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        .id = "OG-1",
        .added_by = "teardown-rev3",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/quicksilver-core/lifecycle/hold.zig" },
        },
        .include_tests = false,
        .rule = .{ .names_only_in_owners = .{
            .names = &.{
                .{ .exact = "withOwner" },
                .{ .exact = "owner_users" },
                .{ .exact = "OWNER_CLOSED" },
                .{ .exact = "owner_queue_raw" },
                .{ .exact = "owner_residency_add" },
                .{ .exact = "owner_residency_remove" },
                .{ .exact = "owner_residency_commit" },
            },
        } },
    },
    // One file: the rule names functions of it, and fails if one of them is gone. OG-4 is the same.
    .{
        .id = "OG-1b",
        .added_by = "teardown-rev3",
        .scope = &.{"packages/quicksilver-core/lifecycle/hold.zig"},
        .include_tests = false,
        .rule = .{ .forbid_names_in_decls = .{
            .decls = &.{
                "HoldContext.withOwner",
                "HoldContext.addResident",
                "HoldContext.commitResident",
                "HoldContext.evictResident",
            },
            .names = &.{
                .{ .exact = "dtor" },
                .{ .exact = "deinit_fn" },
                .{ .exact = "flush_fn" },
                .{ .exact = "g_mu" },
                .{ .exact = "waitForReuse" },
                .{ .exact = "waitForInflightHandlers" },
                .{ .exact = "cmdWait" },
            },
        } },
    },
    .{
        .id = "OG-2",
        .added_by = "teardown-rev3",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/quicksilver-core/backend/backend.zig" },
            .{ .path = "packages/quicksilver-core/backend/cuda.zig" },
            .{ .path = "packages/quicksilver-core/backend/hip.zig" },
            .{ .path = "packages/quicksilver-core/backend/metal.zig" },
            .{ .path = "packages/quicksilver-core/backend/rdna4_hsa.zig" },
            .{ .path = "packages/quicksilver-core/backend/registry.zig" },
            .{ .path = "packages/quicksilver-core/backend/plugin_export.zig" },
            .{ .path = "packages/quicksilver-core/device.zig" },
            .{ .path = "packages/quicksilver-core/root.zig", .decl = "Context.initFromDeviceAndStream" },
            .{ .path = "packages/quicksilver-core/root.zig", .decl = "Context.commitResidency" },
            .{ .path = "packages/quicksilver-core/lifecycle/hold.zig" },
            .{ .path = "packages/quicksilver-core/encoder.zig", .decl = "CommandBuffer.begin" },
            .{ .path = "packages/quickmlx/src/api.zig", .decl = "commitResidency" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "ActiveStream.commitAndTrackLocked" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "commitResidency" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "qs_mlx_commit_residency" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "slice_a_test" },
            .{ .path = "packages/qs_test_support/src/counting_mock.zig" },
            .{ .path = "packages/qs_test_support/src/fake_backend.zig" },
            .{ .path = "packages/quickmlx/test/slice_a_epoch_tests.zig" },
        },
        .include_tests = false,
        .rule = .{ .names_only_in_owners = .{
            .names = &.{
                .{ .exact = "makeBufferResident" },
                .{ .exact = "evictBufferResident" },
                .{ .exact = "commitResidency" },
                .{ .exact = "residencyAdd" },
                .{ .exact = "residencyRemove" },
                .{ .exact = "residencyCommit" },
            },
        } },
    },
    .{
        .id = "OG-2b",
        .added_by = "teardown-rev3",
        .scope = &.{ "packages/quickmlx/src/mlx.zig", "packages/quicksilver-core/buffer.zig" },
        .include_tests = false,
        .rule = .{ .forbid_names_in_decls = .{
            .decls = &.{
                "Storage",
                "ArrayBox",
                "GraphResources",
                "NativeGraph",
                "NativeDirectSession",
                "ActiveSession",
                "KernelBox",
                "GpuHold",
                "MappedBacking",
            },
            .names = &.{
                .{ .exact = "Runtime" },
                .{ .exact = "ActiveStream" },
                .{ .exact = "g_rt_owner" },
            },
        } },
    },
    .{
        .id = "OG-3",
        .added_by = "teardown-rev3",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/quicksilver-core/backend/backend.zig" },
            .{ .path = "packages/quicksilver-core/backend/cuda.zig" },
            .{ .path = "packages/quicksilver-core/backend/hip.zig" },
            .{ .path = "packages/quicksilver-core/backend/metal.zig" },
            .{ .path = "packages/quicksilver-core/backend/rdna4_hsa.zig" },
            .{ .path = "packages/quicksilver-core/backend/registry.zig" },
            .{ .path = "packages/quicksilver-core/encoder.zig", .decl = "CommandBuffer.commitAsync" },
            .{ .path = "packages/qs_test_support/src/counting_mock.zig" },
            .{ .path = "packages/qs_test_support/src/fake_backend.zig" },
            .{ .path = "packages/quickmlx/test/slice_a_epoch_tests.zig" },
        },
        .allow = &.{},
        .include_tests = false,
        .rule = .{ .names_only_in_owners = .{
            .names = &.{
                .{ .exact = "cmdCommitAsync" },
                .{ .exact = "cmdCommitAndWait" },
                .{ .exact = "qs_cmdbuf_commit" },
                .{ .exact = "qs_cmdbuf_commit_and_wait" },
            },
        } },
    },
    .{
        .id = "OG-4",
        .added_by = "teardown-rev3",
        .scope = &.{"packages/quicksilver-core/lifecycle/hold.zig"},
        .include_tests = false,
        .rule = .{ .no_self_after_rmw = .{
            .decls = &.{
                "Hold.release",
                "Hold.releaseOpenWithKind",
                "Hold.releaseGpuWithKind",
            },
            .rmw_method = "fetchSub",
            .receiver = "self",
            .drop_guard_var = "prev_refs",
        } },
    },
};

test "OG-1..OG-4 enforce owner gate, residency ownership, commit path, and Hold single-RMW release" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectSingleFinding = th.expectSingleFinding;
    const a = std.testing.allocator;
    const og1_row = for (zc.table.rows) |row| {
        if (std.mem.eql(u8, row.id, "OG-1")) break row;
    } else unreachable;
    const og1b_row = for (zc.table.rows) |row| {
        if (std.mem.eql(u8, row.id, "OG-1b")) break row;
    } else unreachable;
    const og2b_row = for (zc.table.rows) |row| {
        if (std.mem.eql(u8, row.id, "OG-2b")) break row;
    } else unreachable;
    const og4_row = for (zc.table.rows) |row| {
        if (std.mem.eql(u8, row.id, "OG-4")) break row;
    } else unreachable;

    // 1. OG-1 refuses `withOwner` outside `packages/quicksilver-core/lifecycle/hold.zig`.
    {
        const test_rows = [_]zc.Row{og1_row};
        var st = try zc.rules.RunState.init(a, &test_rows, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, "packages/quicksilver-core/lifecycle/hold.zig", "pub const ok = 1;\n", &test_rows, NO_ALLOW, &st, &r);
        try zc.rules.checkBytes(a, "packages/quicksilver-core/buffer.zig", "fn bad(hc: anytype) void { _ = hc.withOwner({}, f); }\n", &test_rows, NO_ALLOW, &st, &r);
        try st.finalize(a, &test_rows, NO_ALLOW, &r);
        try expectSingleFinding(&r, "OG-1", 1, 35, "bad");
    }

    // 2. OG-1b refuses host callback / `g_mu` names inside `HoldContext.withOwner` / `evictResident`
    //    AND fails closed (`ZC-SCOPE`) if any listed decl is renamed/missing.
    {
        const test_rows = [_]zc.Row{og1b_row};
        var st = try zc.rules.RunState.init(a, &test_rows, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        const bad =
            \\pub const HoldContext = struct {
            \\    pub fn withOwner(self: *HoldContext) void { _ = self; }
            \\    pub fn addResident(self: *HoldContext) void { _ = self; }
            \\    pub fn commitResident(self: *HoldContext) void { _ = self; }
            \\    pub fn evictResident(self: *HoldContext) void { _ = self; dtor(); }
            \\};
            \\
        ;
        try zc.rules.checkBytes(a, "packages/quicksilver-core/lifecycle/hold.zig", bad, &test_rows, NO_ALLOW, &st, &r);
        try st.finalize(a, &test_rows, NO_ALLOW, &r);
        try expectSingleFinding(&r, "OG-1b", 5, 63, "HoldContext.evictResident");
    }
    {
        const test_rows = [_]zc.Row{og1b_row};
        var st = try zc.rules.RunState.init(a, &test_rows, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        const renamed =
            \\pub const HoldContext = struct {
            \\    pub fn withOwner(self: *HoldContext) void { _ = self; }
            \\    pub fn addResident(self: *HoldContext) void { _ = self; }
            \\    pub fn commitResident(self: *HoldContext) void { _ = self; }
            \\    pub fn evictResidentRenamed(self: *HoldContext) void { _ = self; dtor(); }
            \\};
            \\
        ;
        try zc.rules.checkBytes(a, "packages/quicksilver-core/lifecycle/hold.zig", renamed, &test_rows, NO_ALLOW, &st, &r);
        try st.finalize(a, &test_rows, NO_ALLOW, &r);
        try expectSingleFinding(&r, "ZC-SCOPE", 1, 1, "HoldContext.evictResident");
    }

    // 3. OG-2b refuses `*Runtime` inside late-path structs (`Storage`, `GraphResources`, etc.)
    //    AND fails closed (`ZC-SCOPE`) if any listed struct is renamed/missing.
    {
        const test_rows = [_]zc.Row{og2b_row};
        var st = try zc.rules.RunState.init(a, &test_rows, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        const bad_mlx =
            \\const Storage = union(enum) { empty: void };
            \\const ArrayBox = struct { x: u32 };
            \\const GraphResources = struct {
            \\    rt: *Runtime,
            \\};
            \\const NativeGraph = struct { rt_id: u64 = 0 };
            \\const NativeDirectSession = struct { rt_id: u64 = 0 };
            \\const ActiveSession = struct { owner_rt_id: u64 = 0 };
            \\const KernelBox = struct { x: u32 };
            \\
        ;
        const ok_buf =
            \\const GpuHold = struct { x: u32 };
            \\const MappedBacking = struct { x: u32 };
            \\
        ;
        try zc.rules.checkBytes(a, "packages/quickmlx/src/mlx.zig", bad_mlx, &test_rows, NO_ALLOW, &st, &r);
        try zc.rules.checkBytes(a, "packages/quicksilver-core/buffer.zig", ok_buf, &test_rows, NO_ALLOW, &st, &r);
        try st.finalize(a, &test_rows, NO_ALLOW, &r);
        try expectSingleFinding(&r, "OG-2b", 4, 10, "GraphResources");
    }
    {
        const test_rows = [_]zc.Row{og2b_row};
        var st = try zc.rules.RunState.init(a, &test_rows, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        const renamed_mlx =
            \\const Storage = union(enum) { empty: void };
            \\const ArrayBox = struct { x: u32 };
            \\const GraphResourcesRenamed = struct { rt: *Runtime };
            \\const NativeGraph = struct { rt_id: u64 = 0 };
            \\const NativeDirectSession = struct { rt_id: u64 = 0 };
            \\const ActiveSession = struct { owner_rt_id: u64 = 0 };
            \\const KernelBox = struct { x: u32 };
            \\
        ;
        const ok_buf =
            \\const GpuHold = struct { x: u32 };
            \\const MappedBacking = struct { x: u32 };
            \\
        ;
        try zc.rules.checkBytes(a, "packages/quickmlx/src/mlx.zig", renamed_mlx, &test_rows, NO_ALLOW, &st, &r);
        try zc.rules.checkBytes(a, "packages/quicksilver-core/buffer.zig", ok_buf, &test_rows, NO_ALLOW, &st, &r);
        try st.finalize(a, &test_rows, NO_ALLOW, &r);
        try expectSingleFinding(&r, "ZC-SCOPE", 1, 1, "GraphResources");
    }

    // 4. OG-4 passes clean single-RMW releases, catches post-RMW `self` access outside `prev_refs == 1`,
    //    AND fails closed (`ZC-SCOPE`) if any listed release function is renamed (e.g. `releaseGpuWithKind`).
    {
        const test_rows = [_]zc.Row{og4_row};
        const good =
            \\pub const Hold = struct {
            \\    pub fn release(self: *Hold) void {
            \\        const prev = self.state.fetchSub(1, .acq_rel);
            \\        const prev_refs: u32 = @truncate(prev);
            \\        if (prev_refs == 1) {
            \\            const hc = self.ctx;
            \\            self.drop_fn(self);
            \\            hc.unref();
            \\        }
            \\    }
            \\    fn releaseOpenWithKind(self: *Hold, is_timeline: bool) void {
            \\        _ = is_timeline;
            \\        const prev = self.state.fetchSub(1, .acq_rel);
            \\        const prev_refs: u32 = @truncate(prev);
            \\        if (prev_refs == 1) self.drop_fn(self);
            \\    }
            \\    fn releaseGpuWithKind(self: *Hold, is_timeline: bool) bool {
            \\        _ = is_timeline;
            \\        const prev = self.state.fetchSub(1, .acq_rel);
            \\        const prev_refs: u32 = @truncate(prev);
            \\        if (prev_refs == 1) self.drop_fn(self);
            \\        return true;
            \\    }
            \\};
            \\
        ;
        var st = try zc.rules.RunState.init(a, &test_rows, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, "packages/quicksilver-core/lifecycle/hold.zig", good, &test_rows, NO_ALLOW, &st, &r);
        try st.finalize(a, &test_rows, NO_ALLOW, &r);
        try std.testing.expectEqual(@as(usize, 0), r.findings.items.len);
    }
    {
        const test_rows = [_]zc.Row{og4_row};
        const bad =
            \\pub const Hold = struct {
            \\    pub fn release(self: *Hold) void {
            \\        const prev = self.state.fetchSub(1, .acq_rel);
            \\        const prev_refs: u32 = @truncate(prev);
            \\        if (prev_refs == 1) self.drop_fn(self);
            \\    }
            \\    fn releaseOpenWithKind(self: *Hold, is_timeline: bool) void {
            \\        _ = is_timeline;
            \\        const prev = self.state.fetchSub(1, .acq_rel);
            \\        const prev_refs: u32 = @truncate(prev);
            \\        if (prev_refs == 1) self.drop_fn(self);
            \\    }
            \\    fn releaseGpuWithKind(self: *Hold, is_timeline: bool) bool {
            \\        const prev = self.state.fetchSub(1, .acq_rel);
            \\        if (!is_timeline) _ = self.foreign_holds.fetchSub(1, .release);
            \\        const prev_refs: u32 = @truncate(prev);
            \\        if (prev_refs == 1) self.drop_fn(self);
            \\        return true;
            \\    }
            \\};
            \\
        ;
        var st = try zc.rules.RunState.init(a, &test_rows, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, "packages/quicksilver-core/lifecycle/hold.zig", bad, &test_rows, NO_ALLOW, &st, &r);
        try st.finalize(a, &test_rows, NO_ALLOW, &r);
        try expectSingleFinding(&r, "OG-4", 15, 31, "Hold.releaseGpuWithKind");
    }
    {
        const test_rows = [_]zc.Row{og4_row};
        const renamed_bypass =
            \\pub const Hold = struct {
            \\    pub fn release(self: *Hold) void {
            \\        const prev = self.state.fetchSub(1, .acq_rel);
            \\        const prev_refs: u32 = @truncate(prev);
            \\        if (prev_refs == 1) self.drop_fn(self);
            \\    }
            \\    fn releaseOpenWithKind(self: *Hold, is_timeline: bool) void {
            \\        _ = is_timeline;
            \\        const prev = self.state.fetchSub(1, .acq_rel);
            \\        const prev_refs: u32 = @truncate(prev);
            \\        if (prev_refs == 1) self.drop_fn(self);
            \\    }
            \\    fn releaseGpuWithKindRenamed(self: *Hold, is_timeline: bool) bool {
            \\        const prev = self.state.fetchSub(1, .acq_rel);
            \\        if (!is_timeline) _ = self.foreign_holds.fetchSub(1, .release);
            \\        const prev_refs: u32 = @truncate(prev);
            \\        if (prev_refs == 1) self.drop_fn(self);
            \\        return true;
            \\    }
            \\};
            \\
        ;
        var st = try zc.rules.RunState.init(a, &test_rows, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, "packages/quicksilver-core/lifecycle/hold.zig", renamed_bypass, &test_rows, NO_ALLOW, &st, &r);
        try st.finalize(a, &test_rows, NO_ALLOW, &r);
        try expectSingleFinding(&r, "ZC-SCOPE", 1, 1, "Hold.releaseGpuWithKind");
    }
    // 5. OG-4 tightened checks: pre-RMW `defer self...`, pre-RMW `const h = self`, and post-`drop_fn` `self`.
    {
        const test_rows = [_]zc.Row{og4_row};
        const bad_defer =
            \\pub const Hold = struct {
            \\    pub fn release(self: *Hold) void {
            \\        defer _ = self.state.load(.acquire);
            \\        const prev = self.state.fetchSub(1, .acq_rel);
            \\        const prev_refs: u32 = @truncate(prev);
            \\        if (prev_refs == 1) self.drop_fn(self);
            \\    }
            \\    fn releaseOpenWithKind(self: *Hold) void {
            \\        const h = self;
            \\        _ = h;
            \\        const prev = self.state.fetchSub(1, .acq_rel);
            \\        const prev_refs: u32 = @truncate(prev);
            \\        if (prev_refs == 1) self.drop_fn(self);
            \\    }
            \\    fn releaseGpuWithKind(self: *Hold) bool {
            \\        const prev = self.state.fetchSub(1, .acq_rel);
            \\        const prev_refs: u32 = @truncate(prev);
            \\        if (prev_refs == 1) {
            \\            self.drop_fn(self);
            \\            self.ctx.unref();
            \\        }
            \\        return true;
            \\    }
            \\};
            \\
        ;
        var st = try zc.rules.RunState.init(a, &test_rows, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, "packages/quicksilver-core/lifecycle/hold.zig", bad_defer, &test_rows, NO_ALLOW, &st, &r);
        try st.finalize(a, &test_rows, NO_ALLOW, &r);
        try std.testing.expectEqual(@as(usize, 3), r.findings.items.len);
        try std.testing.expectEqualStrings("OG-4", r.findings.items[0].row_id);
        try std.testing.expectEqualStrings("OG-4", r.findings.items[1].row_id);
        try std.testing.expectEqualStrings("OG-4", r.findings.items[2].row_id);
    }
}

test "OG-2b MappedBacking: bans completion-thread Runtime refs (#1121)" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectSingleFinding = th.expectSingleFinding;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;
    const og2b_row = findLiveRow("OG-2b") orelse return error.MissingOg2bRow;
    // 4. OG-2b catches `Runtime` referenced inside `MappedBacking.release` (completion-thread drop).
    {
        const test_rows = [_]zc.Row{og2b_row};
        var st = try zc.rules.RunState.init(a, &test_rows, NO_ALLOW);
        defer st.deinit(a);
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        const ok_mlx =
            \\const Storage = union(enum) { empty: void };
            \\const ArrayBox = struct { x: u32 };
            \\const GraphResources = struct { x: u32 };
            \\const NativeGraph = struct { rt_id: u64 = 0 };
            \\const NativeDirectSession = struct { rt_id: u64 = 0 };
            \\const ActiveSession = struct { owner_rt_id: u64 = 0 };
            \\const KernelBox = struct { x: u32 };
            \\
        ;
        const bad_buf =
            \\const GpuHold = struct { x: u32 };
            \\const MappedBacking = struct {
            \\    pub fn release(_: *@This()) void { _ = Runtime; }
            \\};
            \\
        ;
        try zc.rules.checkBytes(a, "packages/quickmlx/src/mlx.zig", ok_mlx, &test_rows, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "packages/quicksilver-core/buffer.zig", bad_buf, &test_rows, NO_ALLOW, &st, &rep);
        try st.finalize(a, &test_rows, NO_ALLOW, &rep);
        try expectSingleFinding(&rep, "OG-2b", 3, 44, "MappedBacking.release");
    }

    // 5. OG-2b tightened (#777 D5 + #1317): forbids Runtime/ActiveStream/g_rt_owner in NativeGraph,
    //    NativeDirectSession, ActiveSession, KernelBox, and ArrayBox.
    {
        const test_rows = [_]zc.Row{og2b_row};
        var st = try zc.rules.RunState.init(a, &test_rows, NO_ALLOW);
        defer st.deinit(a);
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        const bad_mlx =
            \\const Storage = union(enum) { empty: void };
            \\const ArrayBox = struct { fn f() void { _ = g_rt_owner; } };
            \\const GraphResources = struct { x: u32 };
            \\const NativeGraph = struct { rt: ?*Runtime = null };
            \\const NativeDirectSession = struct { s: ?*ActiveStream = null };
            \\const ActiveSession = struct { s: ?*ActiveStream = null };
            \\const KernelBox = struct { rt: ?*Runtime = null };
            \\
        ;
        const ok_buf =
            \\const GpuHold = struct { x: u32 };
            \\const MappedBacking = struct { x: u32 };
            \\
        ;
        try zc.rules.checkBytes(a, "packages/quickmlx/src/mlx.zig", bad_mlx, &test_rows, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "packages/quicksilver-core/buffer.zig", ok_buf, &test_rows, NO_ALLOW, &st, &rep);
        try st.finalize(a, &test_rows, NO_ALLOW, &rep);
        try std.testing.expectEqual(@as(usize, 5), rep.findings.items.len);
        for (rep.findings.items) |f| {
            try std.testing.expectEqualStrings("OG-2b", f.row_id);
        }
    }
}
