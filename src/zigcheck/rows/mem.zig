// SPDX-License-Identifier: Apache-2.0
//! Row family `mem` (MEM-2, MEM-P1, MEM-P1a, MEM-P1b) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        .id = "MEM-2",
        .added_by = "memory-budget-owner-1056",
        .scope = &.{ "src/", "packages/" },
        .owners = &.{
            .{ .path = "packages/quickdevice/src/probe.zig" },
            .{ .path = "packages/quickdevice/src/profile.zig" },
            .{ .path = "packages/quickdevice/src/yaml.zig" },
            .{ .path = "packages/quickpack/src/recipe.zig" },
            .{ .path = "src/backend/backend.zig" },
            .{ .path = "src/backend/registry.zig" },
            .{ .path = "src/device.zig", .decl = "Device.initWithVTable" },
            .{ .path = "src/device_facts.zig" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "src/eager_v2_toggle_test.zig", .decl = "makeTestFacts" },
                .name = "recommended_working_set_bytes",
                .count = 1,
                .reason = "headless test profile fixture helper",
                .remover = "none: test harness fixture",
            },
            .{
                .site = .{ .path = "src/memory_budget_owner_tests.zig", .decl = "makeUnifiedProfile" },
                .name = "recommended_working_set_bytes",
                .count = 1,
                .reason = "headless test profile fixture helper",
                .remover = "none: test harness fixture",
            },
            .{
                .site = .{ .path = "src/pagesize_slice_b_tests.zig", .decl = "makeProfile" },
                .name = "recommended_working_set_bytes",
                .count = 1,
                .reason = "headless test profile fixture helper",
                .remover = "none: test harness fixture",
            },
            .{
                .site = .{ .path = "src/residency_hold_tests.zig", .decl = "sharedFakeFacts" },
                .name = "recommended_working_set_bytes",
                .count = 1,
                .reason = "headless test profile fixture helper",
                .remover = "none: test harness fixture",
            },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "recommended_working_set_bytes" },
                },
            },
        },
    },
    .{
        // Retired Phase 1 GPU memory names (#1121 P1): `BufferHold`/`WrapEntry` unified into
        // `GpuHold`, `BufferCharge` unified into `Lease`, un-gated `markResident` deleted.
        .id = "MEM-P1",
        .added_by = "gpu-memory-class-1121-p1",
        .scope = &.{ "src/", "packages/" },
        .owners = &.{},
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "BufferHold" },
                    .{ .exact = "WrapEntry" },
                    .{ .exact = "BufferCharge" },
                    .{ .exact = "markResident" },
                },
            },
        },
    },
    .{
        // Retired Phase 1 `Reservation` token (#1121 P1), scoped to the GPU memory/buffer/weights/
        // mlx modules (excluding `src/kv/` so unrelated KV lease terminology stays unblocked).
        .id = "MEM-P1a",
        .added_by = "gpu-memory-class-1121-p1",
        .scope = &.{
            "src/device_facts.zig",
            "src/buffer.zig",
            "src/weights.zig",
            "src/root.zig",
            "src/ext/",
            "src/pool.zig",
            "src/arena.zig",
            "src/mlx_compat/",
        },
        .owners = &.{},
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "Reservation" },
                },
            },
        },
    },
    .{
        // Retired Phase 1 teardown verb on weight loaders (#1121 D4): forbids re-declaring
        // `fn close` (`SafetensorsFile.close`, `ShardedSafetensors.close`) in `src/weights.zig`.
        .id = "MEM-P1b",
        .added_by = "gpu-memory-class-1121-p1",
        .scope = &.{"src/weights.zig"},
        .owners = &.{},
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "close" },
                },
                .fn_decls_only = true,
            },
        },
    },
};

test "MEM-P1 / MEM-P1a / MEM-P1b: bans retired P1 memory names (#1121)" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectCleanParse = th.expectCleanParse;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;
    const mem_p1 = findLiveRow("MEM-P1") orelse return error.MissingMemP1Row;
    const mem_p1a = findLiveRow("MEM-P1a") orelse return error.MissingMemP1aRow;
    const mem_p1b = findLiveRow("MEM-P1b") orelse return error.MissingMemP1bRow;
    // 1. MEM-P1 refuses BufferHold, WrapEntry, BufferCharge, and markResident anywhere in src/ or packages/.
    const p1_rows = [_]zc.Row{mem_p1};
    const p1_reds = [_][]const u8{
        "pub const BufferHold = struct {};\n",
        "pub const WrapEntry = struct {};\n",
        "pub const BufferCharge = struct {};\n",
        "pub fn markResident() void {}\n",
    };
    for (p1_reds) |src| {
        try expectCleanParse(a, src);
        var rep = try zc.checkSource(a, "src/buffer.zig", src, &p1_rows, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings("MEM-P1", rep.findings.items[0].row_id);
    }

    // 2. MEM-P1a refuses Reservation in memory/buffer/weights/root/ext/pool/arena/mlx, while
    //    leaving src/kv/ free for unrelated KV reservation types.
    const p1a_rows = [_]zc.Row{mem_p1a};
    {
        const bad_res = "pub const Reservation = struct { bytes: u64 };\n";
        try expectCleanParse(a, bad_res);
        var rep = try zc.checkSource(a, "src/device_facts.zig", bad_res, &p1a_rows, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings("MEM-P1a", rep.findings.items[0].row_id);

        var st = try zc.rules.RunState.init(a, &p1a_rows, NO_ALLOW);
        defer st.deinit(a);
        var rep_kv: zc.Report = .{};
        defer rep_kv.deinit(a);
        try zc.rules.checkBytes(a, "src/device_facts.zig", "pub const Lease = struct {};\n", &p1a_rows, NO_ALLOW, &st, &rep_kv);
        try zc.rules.checkBytes(a, "src/kv/ledger.zig", bad_res, &p1a_rows, NO_ALLOW, &st, &rep_kv);
        try st.finalize(a, &p1a_rows, NO_ALLOW, &rep_kv);
        try std.testing.expectEqual(@as(usize, 0), rep_kv.findings.items.len);
    }

    // 3. MEM-P1b forbids declaring `fn close` in src/weights.zig while allowing `file.close()` calls.
    const p1b_rows = [_]zc.Row{mem_p1b};
    {
        const bad_close = "pub const SafetensorsFile = struct { pub fn close(_: *@This()) void {} };\n";
        try expectCleanParse(a, bad_close);
        var rep = try zc.checkSource(a, "src/weights.zig", bad_close, &p1b_rows, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings("MEM-P1b", rep.findings.items[0].row_id);

        const ok_call = "pub fn helper(file: anytype) void { file.close(); }\n";
        try expectCleanParse(a, ok_call);
        var rep_ok = try zc.checkSource(a, "src/weights.zig", ok_call, &p1b_rows, NO_ALLOW);
        defer rep_ok.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), rep_ok.findings.items.len);
    }
}
