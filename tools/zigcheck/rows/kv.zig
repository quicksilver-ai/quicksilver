// SPDX-License-Identifier: Apache-2.0
//! Row family `kv` (KV-1, KV-2: `Step.step_cmd` and `KvPool` internal encode/buffer privacy, #225 Lane A) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        // #225 Lane A (D01): `Step` owns its underlying command buffer (`step_cmd`) and bound KV
        // lease (`step_kv_lease`) privately so callers cannot bypass `Step.wait` / `Step.finish` /
        // `Step.deinit` KV lease completion.
        .id = "KV-1",
        .added_by = "kv-ownership-lane-a",
        .scope = &.{ "src/", "packages/", "tools/zigcheck/", "tests/abi_facts_tests.zig" },
        .owners = &.{
            .{ .path = "packages/quickllm/src/llm.zig" },
        },
        .allow = &.{},
        .include_tests = true,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "step_cmd" },
                    .{ .exact = "step_kv_lease" },
                    .{ .exact = "capture_graph" },
                    .{ .exact = "capture_active" },
                },
            },
        },
    },
    .{
        // #225 Lane A: `KvPool`'s per-layer K/V device buffers (`k_layers`, `v_layers`),
        // lease GPU table storage (`LeaseGpuTables`), and Step-only encode helpers
        // (`prepareLeaseTables`, `encodeCowCopies`, `encodePagedAppend`, `encodeRopePagedAppend`,
        // `encodePagedAttention`) are confined to `packages/quickllm/src/llm.zig` and `packages/quickllm/src/kv_pool.zig`.
        .id = "KV-2",
        .added_by = "kv-ownership-lane-a",
        .scope = &.{ "src/", "packages/", "tools/zigcheck/", "tests/abi_facts_tests.zig" },
        .owners = &.{
            .{ .path = "packages/quickllm/src/llm.zig" },
            .{ .path = "packages/quickllm/src/kv_pool.zig" },
        },
        .allow = &.{},
        .include_tests = true,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "prepareLeaseTables" },
                    .{ .exact = "prepareCaptureTables" },
                    .{ .exact = "preparePaddedLeaseTables" },
                    .{ .exact = "bindKvPaddedForReplay" },
                    .{ .exact = "replayEncodedKvGraph" },
                    .{ .exact = "encodeCowCopies" },
                    .{ .exact = "encodePagedAppend" },
                    .{ .exact = "encodeRopePagedAppend" },
                    .{ .exact = "encodePagedAttention" },
                    .{ .exact = "retainStepBinding" },
                    .{ .exact = "releaseStepBinding" },
                    .{ .exact = "active_step_bindings" },
                    .{ .exact = "LeaseGpuTables" },
                    .{ .exact = "k_layers" },
                    .{ .exact = "v_layers" },
                },
            },
        },
    },
    .{
        // #225 Lane B: `ReplayGraph.replayWithModeForKvPool` bypasses the public KV-graph refusal
        // only after `KvPool.replay` binds a fresh KV lease and fills reserved table patch slots,
        // and only `packages/quickllm/src/llm.zig` sets the capture data, through `ReplayGraph.setReservedPatchMeta`.
        .id = "KV-3",
        .added_by = "kv-ownership-lane-b",
        .scope = &.{ "src/", "packages/", "tools/zigcheck/", "tests/abi_facts_tests.zig" },
        .owners = &.{
            .{ .path = "src/replay.zig" },
            .{ .path = "packages/quickllm/src/llm.zig" },
        },
        .allow = &.{},
        .include_tests = true,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "replayWithModeForKvPool" },
                    .{ .exact = "setReservedPatchMeta" },
                    .{ .exact = "kv_capture" },
                },
            },
        },
    },
};

test "KV-1/KV-2: Step.step_cmd and KvPool internal privacy boundaries (#225 Lane A)" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectCleanParse = th.expectCleanParse;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;

    // 1. KV-1: `step_cmd` is forbidden outside `packages/quickllm/src/llm.zig` (including in tests).
    {
        const row = findLiveRow("KV-1") orelse return error.MissingKv1Row;
        try std.testing.expect(row.include_tests);
        const single = [_]zc.Row{row};

        const reds = [_]struct { path: []const u8, src: []const u8 }{
            .{ .path = "src/ext/scheduler.zig", .src = "pub fn f(s: anytype) void { _ = s.step_cmd; }\n" },
            .{ .path = "src/ext/scheduler.zig", .src = "pub fn f(s: anytype) void { _ = s.step_kv_lease; }\n" },
            .{ .path = "src/tests.zig", .src = "test \"t\" { const s = .{ .step_cmd = 0 }; _ = s.step_cmd; }\n" },
            .{ .path = "packages/groups/qwen4/src/rows.zig", .src = "pub fn g(s: anytype) void { _ = s.step_cmd.phase(); }\n" },
        };
        for (reds) |c| {
            try expectCleanParse(a, c.src);
            var rep = try zc.checkSource(a, c.path, c.src, &single, NO_ALLOW);
            defer rep.deinit(a);
            try std.testing.expect(hasFindingId(&rep, "KV-1"));
        }

        const green = "pub fn phase(self: anytype) void { _ = self.step_cmd.phase(); _ = self.step_kv_lease; }\n";
        try expectCleanParse(a, green);
        var rep = try zc.checkSource(a, "packages/quickllm/src/llm.zig", green, &single, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }

    // 2. KV-2: `KvPool` internals are forbidden outside `packages/quickllm/src/llm.zig` and `packages/quickllm/src/kv_pool.zig` (including tests).
    {
        const row = findLiveRow("KV-2") orelse return error.MissingKv2Row;
        try std.testing.expect(row.include_tests);
        const single = [_]zc.Row{row};

        const red_srcs = [_][]const u8{
            "pub fn f(p: anytype) void { _ = p.prepareLeaseTables; }\n",
            "pub fn f(p: anytype) void { _ = p.encodeCowCopies; }\n",
            "pub fn f(p: anytype) void { _ = p.encodePagedAppend; }\n",
            "pub fn f(p: anytype) void { _ = p.encodeRopePagedAppend; }\n",
            "pub fn f(p: anytype) void { _ = p.encodePagedAttention; }\n",
            "pub fn f(p: anytype) void { p.retainStepBinding(); }\n",
            "pub fn f(p: anytype) void { p.releaseStepBinding(); }\n",
            "pub fn f(p: anytype) void { _ = p.active_step_bindings; }\n",
            "pub fn f(t: LeaseGpuTables) void { _ = t; }\n",
            "pub fn f(p: anytype) void { _ = p.k_layers[0]; }\n",
            "test \"t\" { const p = .{ .v_layers = 0 }; _ = p.v_layers; }\n",
        };
        for (red_srcs) |src| {
            try expectCleanParse(a, src);
            var rep = try zc.checkSource(a, "packages/groups/llm/test/gpu/llm_native.zig", src, &single, NO_ALLOW);
            defer rep.deinit(a);
            try std.testing.expect(hasFindingId(&rep, "KV-2"));
        }

        const green =
            \\pub fn ok(p: anytype, t: LeaseGpuTables) void {
            \\    _ = p.prepareLeaseTables;
            \\    _ = p.encodeCowCopies;
            \\    _ = p.encodePagedAppend;
            \\    _ = p.encodeRopePagedAppend;
            \\    _ = p.encodePagedAttention;
            \\    _ = p.k_layers;
            \\    _ = p.v_layers;
            \\    _ = t;
            \\}
            \\
        ;
        try expectCleanParse(a, green);
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st.deinit(a);
        try zc.rules.checkBytes(a, "packages/quickllm/src/llm.zig", green, &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "packages/quickllm/src/kv_pool.zig", green, &single, NO_ALLOW, &st, &rep);
        try st.finalize(a, &single, NO_ALLOW, &rep);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }

    // 3. KV-3: `replayWithModeForKvPool`, `setReservedPatchMeta` and `kv_capture` are forbidden outside `src/replay.zig` and `packages/quickllm/src/llm.zig` (including tests).
    {
        const row = findLiveRow("KV-3") orelse return error.MissingKv3Row;
        try std.testing.expect(row.include_tests);
        const single = [_]zc.Row{row};

        const red_srcs = [_][]const u8{
            "pub fn f(g: anytype) void { _ = g.replayWithModeForKvPool; }\n",
            "pub fn f(g: anytype, m: anytype) void { g.setReservedPatchMeta(m); }\n",
            "pub fn f(g: anytype) void { g.kv_capture = null; }\n",
        };
        for (red_srcs) |red| {
            try expectCleanParse(a, red);
            var red_rep = try zc.checkSource(a, "packages/groups/llm/test/gpu/llm_native.zig", red, &single, NO_ALLOW);
            defer red_rep.deinit(a);
            try std.testing.expect(hasFindingId(&red_rep, "KV-3"));
        }

        const green = "pub fn ok(g: anytype) void { _ = g.replayWithModeForKvPool; _ = g.setReservedPatchMeta; }\n";
        try expectCleanParse(a, green);
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st.deinit(a);
        try zc.rules.checkBytes(a, "src/replay.zig", green, &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "packages/quickllm/src/llm.zig", green, &single, NO_ALLOW, &st, &rep);
        try st.finalize(a, &single, NO_ALLOW, &rep);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }
}
