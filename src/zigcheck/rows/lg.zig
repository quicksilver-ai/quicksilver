// SPDX-License-Identifier: Apache-2.0
//! Row family `lg` (LG-1, LG-2, LG-3) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        // Single license-gate caller boundary (license-gate rev 3 Invariant 4, #250/#1008):
        // confines `publishLicenseGate` to `publish_gate.zig`, `main.zig:validatePublishPackage`,
        // and `main.zig:cmdLicenses` (zero allow entries). LG-1..LG-3 stop accidental new
        // callers outside owner files; deliberate aliases/wrappers inside an owner file are for review.
        .id = "LG-1",
        .added_by = "license-gate-r3",
        .scope = &.{"packages/quickpack/src/"},
        .owners = &.{
            .{ .path = "packages/quickpack/src/publish_gate.zig" },
            .{ .path = "packages/quickpack/src/main.zig", .decl = "validatePublishPackage" },
            .{ .path = "packages/quickpack/src/main.zig", .decl = "cmdLicenses" },
        },
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "publishLicenseGate" },
                },
            },
        },
    },
    .{
        // Single license-gate decider boundary (license-gate rev 3 Invariant 4, #250/#1008):
        // confines `checkPackageTree`, `checkPackageLicense`, and `coverEntry` to `license.zig`
        // and `publish_gate.zig` (zero allow entries; tests excluded).
        .id = "LG-2",
        .added_by = "license-gate-r3",
        .scope = &.{"packages/quickpack/src/"},
        .owners = &.{
            .{ .path = "packages/quickpack/src/license.zig" },
            .{ .path = "packages/quickpack/src/publish_gate.zig" },
        },
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "checkPackageTree" },
                    .{ .exact = "checkPackageLicense" },
                    .{ .exact = "coverEntry" },
                },
            },
        },
    },
    .{
        // Single license-policy reader boundary (license-gate rev 3 D1 / Invariant 4, #250/#1008):
        // forbids reading `license_policy` outside manifest parsing, `validatePublishPackage`,
        // and `cmdLicenses` (`install`/`adapt`/`scan` never read it).
        .id = "LG-3",
        .added_by = "license-gate-r3",
        .scope = &.{"packages/quickpack/src/"},
        .owners = &.{
            .{ .path = "packages/quickpack/src/manifest.zig" },
            .{ .path = "packages/quickpack/src/main.zig", .decl = "validatePublishPackage" },
            .{ .path = "packages/quickpack/src/main.zig", .decl = "cmdLicenses" },
        },
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "license_policy" },
                },
            },
        },
    },
};

test "LG-1/LG-2/LG-3: license-gate single caller, decider, and policy-reader confinement (#250)" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectCleanParse = th.expectCleanParse;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;

    // 1. LG-1: publishLicenseGate confined to publish_gate.zig, main.zig:validatePublishPackage, main.zig:cmdLicenses.
    {
        const row = findLiveRow("LG-1") orelse return error.MissingLg1Row;
        try std.testing.expect(!row.include_tests);
        const single = [_]zc.Row{row};

        const reds = [_]struct { path: []const u8, src: []const u8 }{
            .{ .path = "packages/quickpack/src/main.zig", .src = "fn cmdInstall() void { _ = publishLicenseGate; }\n" },
            .{ .path = "packages/quickpack/src/main.zig", .src = "fn cmdScan() void { _ = publishLicenseGate; }\n" },
            .{ .path = "packages/quickpack/src/fetcher.zig", .src = "pub fn run() void { _ = publishLicenseGate; }\n" },
        };
        for (reds) |c| {
            try expectCleanParse(a, c.src);
            var rep = try zc.checkSource(a, c.path, c.src, &single, NO_ALLOW);
            defer rep.deinit(a);
            try std.testing.expect(hasFindingId(&rep, "LG-1"));
        }

        const green_main =
            \\fn validatePublishPackage() void { _ = publishLicenseGate; }
            \\fn cmdLicenses() void { _ = publishLicenseGate; }
            \\test "t" { _ = publishLicenseGate; }
            \\
        ;
        const green_pg = "pub fn publishLicenseGate() void {}\n";
        try expectCleanParse(a, green_main);
        try expectCleanParse(a, green_pg);
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st.deinit(a);
        try zc.rules.checkBytes(a, "packages/quickpack/src/main.zig", green_main, &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "packages/quickpack/src/publish_gate.zig", green_pg, &single, NO_ALLOW, &st, &rep);
        try st.finalize(a, &single, NO_ALLOW, &rep);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }

    // 2. LG-2: checkPackageTree, checkPackageLicense, coverEntry confined to license.zig and publish_gate.zig.
    {
        const row = findLiveRow("LG-2") orelse return error.MissingLg2Row;
        try std.testing.expect(!row.include_tests);
        const single = [_]zc.Row{row};

        const reds = [_]struct { path: []const u8, src: []const u8 }{
            .{ .path = "packages/quickpack/src/fetcher.zig", .src = "pub fn run() void { _ = checkPackageTree; }\n" },
            .{ .path = "packages/quickpack/src/adapter.zig", .src = "pub fn run() void { _ = checkPackageLicense; }\n" },
            .{ .path = "packages/quickpack/src/main.zig", .src = "fn cmdScan() void { _ = coverEntry; }\n" },
        };
        for (reds) |c| {
            try expectCleanParse(a, c.src);
            var rep = try zc.checkSource(a, c.path, c.src, &single, NO_ALLOW);
            defer rep.deinit(a);
            try std.testing.expect(hasFindingId(&rep, "LG-2"));
        }

        const green_pg = "pub fn publishLicenseGate() void { _ = checkPackageTree; _ = coverEntry; }\n";
        const green_lic = "pub fn checkPackageLicense() void { _ = checkPackageTree; _ = coverEntry; }\n";
        const green_test = "test \"t\" { _ = checkPackageTree; _ = checkPackageLicense; _ = coverEntry; }\n";
        for ([_][]const u8{ green_pg, green_lic, green_test }) |s| try expectCleanParse(a, s);
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st.deinit(a);
        try zc.rules.checkBytes(a, "packages/quickpack/src/publish_gate.zig", green_pg, &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "packages/quickpack/src/license.zig", green_lic, &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "packages/quickpack/src/tests.zig", green_test, &single, NO_ALLOW, &st, &rep);
        try st.finalize(a, &single, NO_ALLOW, &rep);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }

    // 3. LG-3: license_policy confined to manifest/license/publish_gate and main.zig:{validatePublishPackage,cmdLicenses}.
    {
        const row = findLiveRow("LG-3") orelse return error.MissingLg3Row;
        try std.testing.expect(!row.include_tests);
        const single = [_]zc.Row{row};

        const reds = [_]struct { path: []const u8, src: []const u8 }{
            .{ .path = "packages/quickpack/src/main.zig", .src = "fn cmdInstall(m: anytype) void { _ = m.license_policy; }\n" },
            .{ .path = "packages/quickpack/src/main.zig", .src = "fn cmdAdapt(m: anytype) void { _ = m.license_policy; }\n" },
            .{ .path = "packages/quickpack/src/main.zig", .src = "fn cmdScan(m: anytype) void { _ = m.license_policy; }\n" },
            .{ .path = "packages/quickpack/src/fetcher.zig", .src = "pub fn install(m: anytype) void { _ = m.license_policy; }\n" },
        };
        for (reds) |c| {
            try expectCleanParse(a, c.src);
            var rep = try zc.checkSource(a, c.path, c.src, &single, NO_ALLOW);
            defer rep.deinit(a);
            try std.testing.expect(hasFindingId(&rep, "LG-3"));
        }

        const green_main =
            \\fn validatePublishPackage(m: anytype) void { _ = m.license_policy; }
            \\fn cmdLicenses(m: anytype) void { _ = m.license_policy; }
            \\
        ;
        const green_m = "pub const Manifest = struct { license_policy: ?u8 = null };\n";
        try expectCleanParse(a, green_main);
        try expectCleanParse(a, green_m);
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st.deinit(a);
        try zc.rules.checkBytes(a, "packages/quickpack/src/main.zig", green_main, &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "packages/quickpack/src/manifest.zig", green_m, &single, NO_ALLOW, &st, &rep);
        try st.finalize(a, &single, NO_ALLOW, &rep);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }
}
