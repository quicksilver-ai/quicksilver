// SPDX-License-Identifier: Apache-2.0
//! Row family `cap` (CAP-1, CAP-3, CAP-2) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        .id = "CAP-1",
        .added_by = "nax-eligibility-pr1",
        .scope = &.{ "src/", "packages/" },
        .owners = &.{
            .{ .path = "packages/quickdevice/src/capability.zig" },
            .{ .path = "packages/quickdevice/src/probe.zig" },
            .{ .path = "src/backend/backend.zig" },
            .{ .path = "src/backend/metal.zig" },
            .{ .path = "src/backend/registry.zig" },
            .{ .path = "src/mlx_nax_qmm.zig" },
            .{ .path = "src/mlx_nax_gemm.zig" },
            .{ .path = "src/mlx_nax_sdpa.zig" },
            .{ .path = "src/mlx_compat/mlx.zig" },
            .{ .path = "packages/groups/qwen4/src/controls.zig" },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "naxEligible" },
                    .{ .exact = "metalLanguageVersion" },
                    .{ .exact = "appleFamily" },
                    .{ .exact = "skuTier" },
                    .{ .exact = "mlxArchString" },
                    .{ .exact = "resourceLimit" },
                    .{ .exact = "archGen" },
                    .{ .exact = "archSuffix" },
                },
            },
        },
    },
    .{
        .id = "CAP-3",
        .added_by = "nax-eligibility-pr3",
        .scope = &.{ "src/", "packages/" },
        .owners = &.{
            .{ .path = "packages/quickdevice/src/capability.zig" },
            .{ .path = "src/zigcheck/rows/cap.zig", .decl = "rows" },
        },
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .strings_only_in_owners = &.{"Ultra"},
        },
    },
    .{
        .id = "CAP-2",
        .added_by = "nax-eligibility-pr1",
        .scope = &.{ "src/", "packages/" },
        .owners = &.{
            .{ .path = "packages/quickdevice/src/observe.zig" },
            .{ .path = "packages/quickdevice/src/capability.zig" },
            .{ .path = "packages/quickdevice/src/probe.zig" },
            .{ .path = "packages/quickdevice/src/root.zig" },
            .{ .path = "src/backend/metal.zig" },
            .{ .path = "src/backend/registry.zig" },
            .{ .path = "src/root.zig" },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "qd_observe" },
                    .{ .exact = "qd_observe_device" },
                    .{ .exact = "observeDefault" },
                    .{ .exact = "observeDevice" },
                },
            },
        },
    },
};

test "live rows CAP-1 and CAP-2: confine capability rules and qd_observe to declared owners (runner.zig excluded)" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;
    const cap1 = findLiveRow("CAP-1") orelse return error.MissingCap1Row;
    const cap2 = findLiveRow("CAP-2") orelse return error.MissingCap2Row;

    // CAP-1: packages/quickpack/src/runner.zig is NOT an owner (avoids clash with QD-PROBE-1).
    {
        const single = [_]zc.Row{cap1};
        var r_bad = try zc.checkSource(
            a,
            "packages/quickpack/src/runner.zig",
            "pub fn bad(c: anytype, o: anytype) bool { return c.naxEligible(o); }\n",
            &single,
            NO_ALLOW,
        );
        defer r_bad.deinit(a);
        try std.testing.expect(hasFindingId(&r_bad, "CAP-1"));

        var r_ok = try zc.checkSource(
            a,
            "packages/quickdevice/src/probe.zig",
            "pub fn ok(c: anytype, o: anytype) bool { return c.naxEligible(o); }\n",
            &single,
            NO_ALLOW,
        );
        defer r_ok.deinit(a);
        try std.testing.expect(!hasFindingId(&r_ok, "CAP-1"));
    }

    // CAP-2: random core files cannot call qd_observe / observeDevice directly.
    {
        const single = [_]zc.Row{cap2};
        var r_bad = try zc.checkSource(
            a,
            "src/device.zig",
            "pub fn bad(o: anytype, d: *anyopaque) void { _ = o.observeDevice(d); }\n",
            &single,
            NO_ALLOW,
        );
        defer r_bad.deinit(a);
        try std.testing.expect(hasFindingId(&r_bad, "CAP-2"));

        var r_ok = try zc.checkSource(
            a,
            "src/backend/metal.zig",
            "pub fn ok(o: anytype, d: *anyopaque) void { _ = o.observeDevice(d); }\n",
            &single,
            NO_ALLOW,
        );
        defer r_ok.deinit(a);
        try std.testing.expect(!hasFindingId(&r_ok, "CAP-2"));
    }
}

test "CAP-3 (#858 PR 3): Apple Silicon SKU substring literal 'Ultra' is confined to capability.zig" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectCleanParse = th.expectCleanParse;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;
    var cap3 = findLiveRow("CAP-3") orelse return error.MissingCap3Row;
    cap3.owners = &.{.{ .path = "packages/quickdevice/src/capability.zig" }};
    const single = [_]zc.Row{cap3};

    const bad = "const std = @import(\"std\");\npub fn tier(nm: []const u8) bool { return std.mem.indexOf(u8, nm, \"Ultra\") != null; }\n";
    try expectCleanParse(a, bad);
    var r_bad = try zc.checkSource(a, "src/mlx_nax_gemm.zig", bad, &single, NO_ALLOW);
    defer r_bad.deinit(a);
    try std.testing.expect(hasFindingId(&r_bad, "CAP-3"));

    var r_ok = try zc.checkSource(a, "packages/quickdevice/src/capability.zig", bad, &single, NO_ALLOW);
    defer r_ok.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), r_ok.findings.items.len);
}
