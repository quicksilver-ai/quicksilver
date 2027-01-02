// SPDX-License-Identifier: Apache-2.0
//! Row family `ps` (PS-1, PS-2, PS-3, PS-4, PS-5, PS-6) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        .id = "PS-1",
        .added_by = "pagesize-306-slice-b",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/quickdevice/src/probe.zig" },
        },
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "sysconf" },
                    .{ .exact = "_SC_PAGESIZE" },
                    .{ .exact = "_SC_PAGE_SIZE" },
                    .{ .exact = "getpagesize" },
                    .{ .exact = "vm_page_size" },
                },
            },
        },
    },
    .{
        .id = "PS-2",
        .added_by = "pagesize-306-slice-b",
        .scope = &.{""},
        .owners = &.{},
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .align_only_names = &.{"page_size_min"},
        },
    },
    .{
        .id = "PS-3",
        .added_by = "pagesize-306-slice-b",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/quicksilver-core/types.zig" },
        },
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "APPLE_PAGE_SIZE" },
                },
            },
        },
    },
    .{
        .id = "PS-4",
        .added_by = "pagesize-306-slice-b",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/quicksilver-core/buffer.zig", .decl = "wrapHostRange" },
            .{ .path = "packages/quicksilver-core/backend/backend.zig" },
            .{ .path = "packages/quicksilver-core/backend/metal.zig" },
            .{ .path = "packages/quicksilver-core/backend/cuda.zig" },
            .{ .path = "packages/quicksilver-core/backend/hip.zig" },
            .{ .path = "packages/quicksilver-core/backend/rdna4_hsa.zig" },
            .{ .path = "packages/quicksilver-core/backend/registry.zig" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "packages/qs_test_support/src/counting_mock.zig", .decl = "CountingMock.bufferWrapHostNoCopy" },
                .name = "bufferWrapHostNoCopy",
                .count = 1,
                .reason = "headless test mock VTable definition",
                .remover = "none: test harness mock",
            },
            .{
                .site = .{ .path = "packages/qs_test_support/src/counting_mock.zig", .decl = "CountingMock.makeVTable" },
                .name = "bufferWrapHostNoCopy",
                .count = 2,
                .reason = "headless test mock VTable wiring",
                .remover = "none: test harness mock",
            },
            .{
                .site = .{ .path = "packages/qs_test_support/src/fake_backend.zig", .decl = "FakeBackend.vt_with_handler" },
                .name = "bufferWrapHostNoCopy",
                .count = 1,
                .reason = "headless test mock VTable wiring",
                .remover = "none: test harness mock",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/slice_a_epoch_tests.zig", .decl = "FakeGpuBackend.bufferWrapHostNoCopy" },
                .name = "bufferWrapHostNoCopy",
                .count = 1,
                .reason = "headless test mock VTable definition",
                .remover = "none: test harness mock",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/slice_a_epoch_tests.zig", .decl = "FakeGpuBackend.VTABLE_WITH_HANDLER" },
                .name = "bufferWrapHostNoCopy",
                .count = 2,
                .reason = "headless test mock VTable wiring",
                .remover = "none: test harness mock",
            },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "bufferWrapHostNoCopy" },
                },
            },
        },
    },
    .{
        .id = "PS-5",
        .added_by = "pagesize-306-slice-b",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/quicksilver-core/buffer.zig", .decl = "Buffer.allocDomainWithHoldContext" },
            .{ .path = "packages/quicksilver-core/backend/backend.zig" },
            .{ .path = "packages/quicksilver-core/backend/metal.zig" },
            .{ .path = "packages/quicksilver-core/backend/cuda.zig" },
            .{ .path = "packages/quicksilver-core/backend/hip.zig" },
            .{ .path = "packages/quicksilver-core/backend/rdna4_hsa.zig" },
            .{ .path = "packages/quicksilver-core/backend/registry.zig" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "packages/qs_test_support/src/counting_mock.zig", .decl = "CountingMock.bufferAlloc" },
                .name = "bufferAlloc",
                .count = 1,
                .reason = "headless test mock VTable definition",
                .remover = "none: test harness mock",
            },
            .{
                .site = .{ .path = "packages/qs_test_support/src/counting_mock.zig", .decl = "CountingMock.makeVTable" },
                .name = "bufferAlloc",
                .count = 2,
                .reason = "headless test mock VTable wiring",
                .remover = "none: test harness mock",
            },
            .{
                .site = .{ .path = "packages/qs_test_support/src/fake_backend.zig", .decl = "FakeBackend.bufferAlloc" },
                .name = "bufferAlloc",
                .count = 1,
                .reason = "headless test mock VTable definition",
                .remover = "none: test harness mock",
            },
            .{
                .site = .{ .path = "packages/qs_test_support/src/fake_backend.zig", .decl = "FakeBackend.vt_with_handler" },
                .name = "bufferAlloc",
                .count = 2,
                .reason = "headless test mock VTable wiring",
                .remover = "none: test harness mock",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/slice_a_epoch_tests.zig", .decl = "FakeGpuBackend.bufferAlloc" },
                .name = "bufferAlloc",
                .count = 1,
                .reason = "headless test mock VTable definition",
                .remover = "none: test harness mock",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/slice_a_epoch_tests.zig", .decl = "FakeGpuBackend.VTABLE_WITH_HANDLER" },
                .name = "bufferAlloc",
                .count = 2,
                .reason = "headless test mock VTable wiring",
                .remover = "none: test harness mock",
            },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "bufferAlloc" },
                },
            },
        },
    },
    .{
        .id = "PS-6",
        .added_by = "pagesize-306-slice-b",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/quickdevice/src/probe.zig" },
            .{ .path = "tools/zigcheck/rows/ps.zig", .decl = "rows" },
        },
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .strings_match_only_in_owners = .{
                .prefixes = &.{
                    "metal:0x",
                    "pci:",
                },
            },
        },
    },
};

test "PS-1..PS-6 (#306 Slice B): page-size, align-only page_size_min, wrap/alloc owners, and join-key prefix guards" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectCleanParse = th.expectCleanParse;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;

    // PS-1 via FS-N: std.heap.pageSize() forbidden outside quickdevice/fsopen.
    {
        var fsn = findLiveRow("FS-N") orelse return error.MissingFsNRow;
        fsn.allow = &.{};
        var ps1 = findLiveRow("PS-1") orelse return error.MissingPs1Row;
        ps1.owners = &.{.{ .path = "packages/quickdevice/src/probe.zig" }};
        const pair = [_]zc.Row{ fsn, ps1 };
        const bad = "const std = @import(\"std\");\npub fn f() usize { return std.heap.pageSize(); }\n";
        try expectCleanParse(a, bad);
        var r_bad = try zc.checkSource(a, "src/bad_ps.zig", bad, &pair, NO_ALLOW);
        defer r_bad.deinit(a);
        try std.testing.expect(hasFindingId(&r_bad, "PS-1"));

        var r_ok = try zc.checkSource(a, "packages/quickdevice/src/probe.zig", bad, &pair, NO_ALLOW);
        defer r_ok.deinit(a);
        try std.testing.expect(!hasFindingId(&r_ok, "PS-1"));
    }

    // PS-2: page_size_min allowed only inside align(...) or .fromByteUnits(...).
    {
        const ps2 = findLiveRow("PS-2") orelse return error.MissingPs2Row;
        const single = [_]zc.Row{ps2};
        const ok_src =
            \\const std = @import("std");
            \\pub const S = struct { data: []align(std.heap.page_size_min) const u8 };
            \\pub fn allocBuf(al: std.mem.Allocator) ![]align(std.heap.page_size_min) u8 {
            \\    var local: [16]u8 align(std.heap.page_size_min) = undefined;
            \\    _ = &local;
            \\    return al.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), 16);
            \\}
            \\
        ;
        try expectCleanParse(a, ok_src);
        var r_ok = try zc.checkSource(a, "src/ok_align.zig", ok_src, &single, NO_ALLOW);
        defer r_ok.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_ok.findings.items.len);

        const bad_cases = [_][]const u8{
            "const std = @import(\"std\");\npub fn f() bool { return std.heap.page_size_min < 16384; }\n",
            "const std = @import(\"std\");\npub fn f() usize { return std.heap.page_size_min; }\n",
            "const std = @import(\"std\");\npub fn f(x: usize) usize { return x + std.heap.page_size_min; }\n",
        };
        for (bad_cases) |src| {
            try expectCleanParse(a, src);
            var r_bad = try zc.checkSource(a, "src/bad_align.zig", src, &single, NO_ALLOW);
            defer r_bad.deinit(a);
            try std.testing.expect(hasFindingId(&r_bad, "PS-2"));
        }
    }

    // PS-3: APPLE_PAGE_SIZE forbidden everywhere outside types.zig (zero legacy allow entries).
    {
        var ps3 = findLiveRow("PS-3") orelse return error.MissingPs3Row;
        try std.testing.expectEqual(@as(usize, 0), ps3.allow.len);
        ps3.owners = &.{};
        ps3.allow = &.{};
        const single = [_]zc.Row{ps3};
        const bad = "pub fn f(t: anytype) usize { return t.APPLE_PAGE_SIZE; }\n";
        try expectCleanParse(a, bad);
        var r_bad = try zc.checkSource(a, "src/bad_apple_page.zig", bad, &single, NO_ALLOW);
        defer r_bad.deinit(a);
        try std.testing.expect(hasFindingId(&r_bad, "PS-3"));
    }

    // PS-4: bufferWrapHostNoCopy has zero mlx.zig allow entries (managed payload routes through wrapHostRange).
    {
        const ps4 = findLiveRow("PS-4") orelse return error.MissingPs4Row;
        for (ps4.allow) |entry| {
            try std.testing.expect(!std.mem.eql(u8, entry.site.path, "packages/quickmlx/src/mlx.zig"));
        }
    }

    // PS-6: join-key prefix literals forbidden outside packages/quickdevice/src/probe.zig.
    {
        var ps6 = findLiveRow("PS-6") orelse return error.MissingPs6Row;
        ps6.owners = &.{.{ .path = "packages/quickdevice/src/probe.zig" }};
        ps6.allow = &.{};
        const single = [_]zc.Row{ps6};
        const bad_cases = [_][]const u8{
            "pub fn k() []const u8 { return \"metal:0x1234\"; }\n",
            "pub fn k() []const u8 { return \"pci:0000:01:00.0\"; }\n",
        };
        for (bad_cases) |src| {
            try expectCleanParse(a, src);
            var r_bad = try zc.checkSource(a, "src/bad_join.zig", src, &single, NO_ALLOW);
            defer r_bad.deinit(a);
            try std.testing.expect(hasFindingId(&r_bad, "PS-6"));

            var r_ok = try zc.checkSource(a, "packages/quickdevice/src/probe.zig", src, &single, NO_ALLOW);
            defer r_ok.deinit(a);
            try std.testing.expectEqual(@as(usize, 0), r_ok.findings.items.len);
        }
    }

    // #1056: OG-2 narrows packages/quicksilver-core/root.zig to Context.initFromDeviceAndStream / Context.commitResidency
    // and removes ConstRingCore.create; MEM-2 confines recommended_working_set_bytes to its owners.
    {
        const og2 = findLiveRow("OG-2") orelse return error.MissingOg2Row;
        for (og2.owners) |own| {
            if (std.mem.eql(u8, own.path, "packages/quicksilver-core/root.zig")) {
                try std.testing.expect(own.decl != null);
            }
            if (std.mem.eql(u8, own.path, "packages/quickmlx/src/mlx.zig") and own.decl != null) {
                try std.testing.expect(!std.mem.eql(u8, own.decl.?, "ConstRingCore.create"));
            }
        }
        const single_og2 = [_]zc.Row{og2};
        const bad_root = "pub fn sneaky(q: anytype, b: *anyopaque) void { q.makeBufferResident(b); }\n";
        try expectCleanParse(a, bad_root);
        var r_og2_bad = try zc.checkSource(a, "packages/quicksilver-core/root.zig", bad_root, &single_og2, NO_ALLOW);
        defer r_og2_bad.deinit(a);
        try std.testing.expect(hasFindingId(&r_og2_bad, "OG-2"));

        var mem2 = findLiveRow("MEM-2") orelse return error.MissingMem2Row;
        mem2.owners = &.{.{ .path = "packages/quicksilver-core/device_facts.zig" }};
        mem2.allow = &.{};
        const single_mem2 = [_]zc.Row{mem2};
        const bad_ws = "pub fn f(info: anytype) u64 { return info.recommended_working_set_bytes; }\n";
        try expectCleanParse(a, bad_ws);
        var r_mem2_bad = try zc.checkSource(a, "packages/quickmlx/src/mlx.zig", bad_ws, &single_mem2, NO_ALLOW);
        defer r_mem2_bad.deinit(a);
        try std.testing.expect(hasFindingId(&r_mem2_bad, "MEM-2"));

        var r_mem2_ok = try zc.checkSource(a, "packages/quicksilver-core/device_facts.zig", bad_ws, &single_mem2, NO_ALLOW);
        defer r_mem2_ok.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_mem2_ok.findings.items.len);
    }
}
