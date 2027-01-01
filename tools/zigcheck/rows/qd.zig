// SPDX-License-Identifier: Apache-2.0
//! Row family `qd` (QD-OVERLAY-1, QD-PROBE-1, QD-RECIPE-1, QD-RECIPE-2) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    // Proof Test 9 (#366 / #826): confine any string literal equal to `quickdevice.yaml` or
    // ending in `/quickdevice.yaml` (ASCII case-insensitive, matching `isProjectOverlayName`)
    // to `probe.project_overlay_name`. Boundary: inspects single string-literal tokens (split
    // comptime concatenations like `"a" ++ "b"` are not folded).
    .{
        .id = "QD-OVERLAY-1",
        .added_by = "recipes-s1-366-gate",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/quickdevice/src/probe.zig", .decl = "project_overlay_name" },
        },
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .strings_match_only_in_owners = .{
                .exact = &.{"quickdevice." ++ "yaml"},
                .suffixes = &.{"/quickdevice." ++ "yaml"},
                .ignore_case = true,
            },
        },
    },
    .{
        .id = "QD-PROBE-1",
        .added_by = "recipes-s1b",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/quickdevice/src/probe.zig" },
            .{ .path = "packages/quickdevice/src/observe.zig" },
            .{ .path = "packages/quickdevice/src/resolve.zig" },
            .{ .path = "packages/quickdevice/src/main.zig" },
            .{ .path = "packages/quickdevice/src/c_abi.zig" },
            .{ .path = "packages/quickdevice/src/root.zig" },
            .{ .path = "packages/quicksilver-core/device_facts.zig" },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "probeHost" },
                    .{ .exact = "probeHostDevices" },
                    .{ .exact = "observeHostNax" },
                    .{ .exact = "qd_observe_all" },
                    .{ .exact = "observeAll" },
                    .{ .exact = "qs_device_probe" },
                },
            },
        },
    },
    .{
        .id = "QD-RECIPE-1",
        .added_by = "recipes-s1cd",
        .scope = &.{""},
        .except = &.{
            .{ .path = "tests/consumer/main.zig", .names = &.{"parseTargetYaml"}, .reason = root.Except.consumer_test },
        },
        .owners = &.{
            .{ .path = "packages/quickdevice/src/recipes.zig" },
            .{ .path = "packages/quickdevice/src/devmatch.zig" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "packages/quickdevice/src/c_abi.zig", .decl = "implMatchYaml" },
                .name = "parseMatchYamlBuffer",
                .count = 1,
                .reason = "C ABI qs_device_match_yaml routes exclusively through recipes.parseMatchYamlBuffer",
                .remover = "none: C ABI single-owner entry",
            },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "parseSchema2RecipeBytes" },
                    .{ .exact = "parseSchema2RecipeDoc" },
                    .{ .exact = "parseOneRecipeBytes" },
                    .{ .exact = "parseMatchYamlBuffer" },
                    .{ .exact = "parseTargetMap" },
                    .{ .exact = "parseTargetYaml" },
                    .{ .exact = "parseTargetSpecFromYaml" },
                    .{ .exact = "resolveEntryName" },
                },
            },
        },
    },
    .{
        .id = "QD-RECIPE-2",
        .added_by = "recipes-s1cd",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/quickdevice/src/recipes.zig" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "packages/qsyaml/src/oracle_runner.zig", .decl = "SAFE_KEYS" },
                .name = "rec" ++ "ipe",
                .count = 1,
                .reason = "fuzz-oracle synthetic YAML key corpus (not a recipe parser)",
                .remover = "none: qsyaml oracle test corpus",
            },
            .{
                .site = .{ .path = "packages/quickserve/src/cli.zig", .decl = "parseCommand" },
                .name = "rec" ++ "ipe",
                .count = 1,
                .reason = "CLI subcommand token for `qsrv recipe show` (not a YAML recipe parser)",
                .remover = "none: qsrv CLI subcommand",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/adapter.zig", .decl = "AdapterOverlay.parseFromYamlAt" },
                .name = "rec" ++ "ipe",
                .count = 1,
                .reason = "explicit refusal of recipe: section inside package adapter overlays",
                .remover = "none: adapter schema guard",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/cli_args.zig", .decl = "isRemovedRecipeCommand" },
                .name = "rec" ++ "ipe",
                .count = 1,
                .reason = "tombstoned qpk recipe command diagnostic pointing users to qsrv (#823)",
                .remover = "none: removed-command refusal diagnostic",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/manifest.zig", .decl = "LOCK_V1_V2_ENTRY_KEYS" },
                .name = "rec" ++ "ipe",
                .count = 1,
                .reason = "legacy lockfile v1/v2 read-compat entry key",
                .remover = "none: lockfile v1/v2 backward-compat key list",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/manifest.zig", .decl = "LOCK_V3_ENTRY_KEYS" },
                .name = "rec" ++ "ipe",
                .count = 1,
                .reason = "legacy lockfile v3 read-compat entry key",
                .remover = "none: lockfile v3 backward-compat key list",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/manifest.zig", .decl = "parsePackagesMap" },
                .name = "rec" ++ "ipe",
                .count = 1,
                .reason = "legacy lockfile entry recipe string read-compat",
                .remover = "none: lockfile backward-compat reader",
            },
        },
        .include_tests = false,
        .rule = .{
            .strings_only_in_owners = &.{
                "rec" ++ "ipe",
                "rec" ++ "ipe:",
                "rec" ++ "ipe.schema",
                "rec" ++ "ipe.extends",
                "rec" ++ "ipe.name",
                "rec" ++ "ipe.description",
            },
        },
    },
};

test "live row QD-PROBE-1 (#826 R9): only quickdevice probes (replaces QPK-2 and QPK-3)" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectSingleFinding = th.expectSingleFinding;
    const a = std.testing.allocator;

    var qd_probe_1: ?zc.Row = null;
    for (zc.table.rows) |row| {
        try std.testing.expect(!std.mem.eql(u8, row.id, "QPK-2"));
        try std.testing.expect(!std.mem.eql(u8, row.id, "QPK-3"));
        if (std.mem.eql(u8, row.id, "QD-PROBE-1")) qd_probe_1 = row;
    }
    try std.testing.expect(qd_probe_1 != null);

    // Strip live allow list for isolated negative tests; keep full row for runner allow test.
    var row_no_allow = qd_probe_1.?;
    row_no_allow.allow = &.{};

    const Helper = struct {
        fn runOne(alloc: std.mem.Allocator, row: zc.Row, path: []const u8, src: []const u8) !zc.Report {
            const single = [_]zc.Row{row};
            var st = try zc.rules.RunState.init(alloc, &single, NO_ALLOW);
            defer st.deinit(alloc);
            var r: zc.Report = .{};
            errdefer r.deinit(alloc);
            for (row.owners) |o| {
                if (!std.mem.eql(u8, o.path, path)) {
                    try zc.rules.checkBytes(alloc, o.path, "pub fn _owner() void {}\n", &single, NO_ALLOW, &st, &r);
                }
            }
            try zc.rules.checkBytes(alloc, path, src, &single, NO_ALLOW, &st, &r);
            try st.finalize(alloc, &single, NO_ALLOW, &r);
            return r;
        }
    };

    // 1. Non-owners in the core and in any other package are caught for every probing symbol.
    {
        const bad_qpk = "pub fn detect() !void { _ = try quickdevice.probeHost(a, .{}); }\n";
        var r_qpk = try Helper.runOne(a, row_no_allow, "packages/quickpack/src/recipe.zig", bad_qpk);
        defer r_qpk.deinit(a);
        try expectSingleFinding(&r_qpk, "QD-PROBE-1", 1, 45, "detect");

        const bad_rt = "pub fn detect() !void { _ = try quickdevice.probeHostDevices(a, .{}); }\n";
        var r_rt = try Helper.runOne(a, row_no_allow, "packages/quicksilver-core/backend/backend.zig", bad_rt);
        defer r_rt.deinit(a);
        try expectSingleFinding(&r_rt, "QD-PROBE-1", 1, 45, "detect");

        const bad_obs = "pub fn detect() void { _ = qd_observe.observeAll(&buf); }\n";
        var r_obs = try Helper.runOne(a, row_no_allow, "packages/quickserve/src/main.zig", bad_obs);
        defer r_obs.deinit(a);
        try expectSingleFinding(&r_obs, "QD-PROBE-1", 1, 39, "detect");

        const bad_c = "pub fn detect() void { _ = qd_observe_all(null, 0, null); }\n";
        var r_c = try Helper.runOne(a, row_no_allow, "packages/quicksilver-core/backend/metal.zig", bad_c);
        defer r_c.deinit(a);
        try expectSingleFinding(&r_c, "QD-PROBE-1", 1, 28, "detect");

        const bad_cabi = "pub fn detect() void { _ = quickdevice.c_abi.qs_device_probe(0); }\n";
        var r_cabi = try Helper.runOne(a, row_no_allow, "packages/quicksilver-core/backend/backend.zig", bad_cabi);
        defer r_cabi.deinit(a);
        try expectSingleFinding(&r_cabi, "QD-PROBE-1", 1, 46, "detect");

        // Comments and string literals mentioning probeHost are ignored.
        const clean =
            \\// quickdevice.probeHost is mentioned in a comment only
            \\pub const msg = "quickdevice.probeHost did not observe NAX";
            \\pub fn ok() void {}
            \\
        ;
        var r_clean = try Helper.runOne(a, row_no_allow, "packages/quickpack/src/runner.zig", clean);
        defer r_clean.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_clean.findings.items.len);
    }

    // 2. Owners inside packages/quickdevice/src/ pass cleanly.
    {
        const owner_src =
            \\pub fn f(a: anytype) !void {
            \\    _ = try probeHost(a, .{});
            \\    _ = try probeHostDevices(a, .{});
            \\    _ = try observeHostNax(a);
            \\}
            \\
        ;
        var r_owner = try Helper.runOne(a, row_no_allow, "packages/quickdevice/src/probe.zig", owner_src);
        defer r_owner.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_owner.findings.items.len);
    }

    // 3. QD-PROBE-1 forbids observeHostNax anywhere outside quickdevice (including runner.zig, #823).
    {
        try std.testing.expectEqual(@as(usize, 0), qd_probe_1.?.allow.len);
        const bad_runner = "pub fn bad(a: anytype) !bool { return quickdevice.observeHostNax(a); }\n";
        var r_bad = try Helper.runOne(a, qd_probe_1.?, "packages/quickpack/src/runner.zig", bad_runner);
        defer r_bad.deinit(a);
        try expectSingleFinding(&r_bad, "QD-PROBE-1", 1, 51, "bad");
    }
}

test "live rows QD-RECIPE-1 and QD-RECIPE-2 (#826): single recipe YAML parser owner in recipes.zig" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;
    const qd_r1 = findLiveRow("QD-RECIPE-1") orelse return error.MissingRow;
    const qd_r2 = findLiveRow("QD-RECIPE-2") orelse return error.MissingRow;

    // QD-RECIPE-1: refuses recipe/target parser helpers outside recipes.zig/devmatch.zig
    // (including inside c_abi.zig:implMatchYaml for anything other than parseMatchYamlBuffer).
    {
        const single = [_]zc.Row{qd_r1};
        const cases = [_]struct { path: []const u8, src: []const u8 }{
            .{ .path = "packages/quickdevice/src/c_abi.zig", .src = "fn implMatchYaml(a: anytype, s: []const u8) !void { _ = try matcher.parseTargetSpecFromYaml(a, s); }\n" },
            .{ .path = "packages/quickdevice/src/c_abi.zig", .src = "fn implMatchYaml(a: anytype, s: []const u8) !void { _ = try devmatch.parseTargetYaml(a, s); }\n" },
            .{ .path = "packages/quickdevice/src/matcher.zig", .src = "pub fn parseTargetSpecFromYaml(a: anytype, s: []const u8) !void { _ = a; _ = s; }\n" },
            .{ .path = "packages/quickserve/src/recipes.zig", .src = "pub fn bad(a: anytype, s: []const u8) !void { _ = try devmatch.parseTargetMap(a, s); }\n" },
            .{ .path = "src/server.zig", .src = "pub fn bad(a: anytype, s: []const u8) !void { _ = try recipes.parseSchema2RecipeBytes(a, s, null, 0, null); }\n" },
        };
        for (cases) |tc| {
            var r_bad = try zc.checkSource(a, tc.path, tc.src, &single, NO_ALLOW);
            defer r_bad.deinit(a);
            try std.testing.expect(hasFindingId(&r_bad, "QD-RECIPE-1"));
        }

        // Allowed: c_abi.zig:implMatchYaml calling recipes_mod.parseMatchYamlBuffer once.
        var r_cabi_ok = try zc.checkSource(
            a,
            "packages/quickdevice/src/c_abi.zig",
            "fn implMatchYaml(a: anytype, s: []const u8) !void { _ = try recipes_mod.parseMatchYamlBuffer(a, s); }\n",
            &single,
            NO_ALLOW,
        );
        defer r_cabi_ok.deinit(a);
        try std.testing.expect(!hasFindingId(&r_cabi_ok, "QD-RECIPE-1"));

        // Allowed: packages/quickdevice/src/recipes.zig owner.
        var r_own = try zc.checkSource(
            a,
            "packages/quickdevice/src/recipes.zig",
            "pub fn ok(a: anytype, m: anytype) !void { _ = try devmatch.parseTargetMap(a, m); }\n",
            &single,
            NO_ALLOW,
        );
        defer r_own.deinit(a);
        try std.testing.expect(!hasFindingId(&r_own, "QD-RECIPE-1"));
    }

    // QD-RECIPE-2: refuses planting a brand-new YAML recipe parser (reading `recipe` / `recipe:` /
    // `recipe.schema` / `recipe.extends` / `recipe.name`) anywhere outside recipes.zig.
    {
        const single = [_]zc.Row{qd_r2};
        const bad_sources = [_]struct { path: []const u8, src: []const u8 }{
            .{ .path = "packages/quickserve/src/rogue_recipe.zig", .src = "pub fn parse(root: anytype) bool { return root.get(\"recipe\") != null; }\n" },
            .{ .path = "packages/quickdevice/src/c_abi.zig", .src = "pub fn scan(raw: []const u8) bool { return std.mem.indexOf(u8, raw, \"recipe:\") != null; }\n" },
            .{ .path = "src/rogue_recipe.zig", .src = "pub fn check(v: anytype) !i64 { return v.asInt(i64, \"recipe.schema\", null); }\n" },
            .{ .path = "packages/quickpack/src/rogue.zig", .src = "pub fn ext(v: anytype) ![]const u8 { return v.asString(\"recipe.extends\", null); }\n" },
            .{ .path = "packages/quickdevice/src/matcher.zig", .src = "pub fn nm(v: anytype) ![]const u8 { return v.asString(\"recipe.name\", null); }\n" },
        };
        for (bad_sources) |tc| {
            var r_bad = try zc.checkSource(a, tc.path, tc.src, &single, NO_ALLOW);
            defer r_bad.deinit(a);
            try std.testing.expect(hasFindingId(&r_bad, "QD-RECIPE-2"));
        }

        // Allowed inside owner packages/quickdevice/src/recipes.zig.
        var r_own = try zc.checkSource(
            a,
            "packages/quickdevice/src/recipes.zig",
            "pub fn ok(root: anytype) bool { return root.get(\"recipe\") != null; }\n",
            &single,
            NO_ALLOW,
        );
        defer r_own.deinit(a);
        try std.testing.expect(!hasFindingId(&r_own, "QD-RECIPE-2"));
    }
}

test "live row QD-OVERLAY-1 (#366 / #826 Proof Test 9): confine project overlay filename to probe.project_overlay_name" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;
    const qd_ov = findLiveRow("QD-OVERLAY-1") orelse return error.MissingRow;
    try std.testing.expectEqual(@as(usize, 0), qd_ov.allow.len);
    const single = [_]zc.Row{qd_ov};

    // Refuses bare, ./, ../, relative-subpath, absolute-path, and mixed-case variants anywhere
    // outside probe.zig:project_overlay_name (including other declarations inside probe.zig).
    const bad_cases = [_]struct { path: []const u8, src: []const u8 }{
        .{ .path = "packages/quickdevice/src/main.zig", .src = "pub fn bad() []const u8 { return \"quickdevice.yaml\"; }\n" },
        .{ .path = "packages/quickdevice/src/probe.zig", .src = "pub fn other() []const u8 { return \"quickdevice.yaml\"; }\n" },
        .{ .path = "packages/quickpack/src/recipe.zig", .src = "pub fn bad() []const u8 { return \"./quickdevice.yaml\"; }\n" },
        .{ .path = "packages/quickdevice/src/main.zig", .src = "pub fn bad() []const u8 { return \"../quickdevice.yaml\"; }\n" },
        .{ .path = "packages/quickpack/src/recipe.zig", .src = "pub fn bad() []const u8 { return \"sub/quickdevice.yaml\"; }\n" },
        .{ .path = "packages/quickserve/src/main.zig", .src = "pub fn bad() []const u8 { return \"/proj/quickdevice.yaml\"; }\n" },
        .{ .path = "packages/quicksilver-core/device.zig", .src = "pub fn bad() []const u8 { return \"QuickDevice.yaml\"; }\n" },
        .{ .path = "packages/quicksilver-core/device.zig", .src = "pub fn bad() []const u8 { return \"sub/QuickDevice.YAML\"; }\n" },
    };
    for (bad_cases) |tc| {
        var r_bad = try zc.checkSource(a, tc.path, tc.src, &single, NO_ALLOW);
        defer r_bad.deinit(a);
        try std.testing.expect(hasFindingId(&r_bad, "QD-OVERLAY-1"));
    }

    // Allows non-matching filenames (.bak, prefixed basename, user overlay path, and doc prose).
    const ok_cases = [_]struct { path: []const u8, src: []const u8 }{
        .{ .path = "packages/quickdevice/src/main.zig", .src = "pub fn ok() []const u8 { return \"quickdevice.yaml.bak\"; }\n" },
        .{ .path = "packages/quickdevice/src/main.zig", .src = "pub fn ok() []const u8 { return \"myquickdevice.yaml\"; }\n" },
        .{ .path = "packages/quickdevice/src/main.zig", .src = "pub fn ok() []const u8 { return \".quickdevice/device.yaml\"; }\n" },
        .{ .path = "packages/qsenv/src/qsenv.zig", .src = "pub const doc = \"loaded after `./quickdevice.yaml`.\";\n" },
        .{ .path = "packages/quickdevice/src/probe.zig", .src = "pub const project_overlay_name = \"quickdevice.yaml\";\n" },
    };
    for (ok_cases) |tc| {
        var r_ok = try zc.checkSource(a, tc.path, tc.src, &single, NO_ALLOW);
        defer r_ok.deinit(a);
        try std.testing.expect(!hasFindingId(&r_ok, "QD-OVERLAY-1"));
    }
}

test "live row QD-RECIPE-1 (#953 B4): manifest.zig parseDepFromMap allow row removed" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectCleanParse = th.expectCleanParse;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;
    var qd_recipe_1 = findLiveRow("QD-RECIPE-1") orelse return error.MissingRow;
    // #953 B4: manifest.zig:parseDepFromMap allow row is gone from QD-RECIPE-1.
    for (qd_recipe_1.allow) |al| {
        try std.testing.expect(!std.mem.eql(u8, al.site.path, "packages/quickpack/src/manifest.zig"));
    }
    for (qd_recipe_1.owners) |ow| {
        try std.testing.expect(!std.mem.eql(u8, ow.path, "packages/quickpack/src/manifest.zig"));
    }
    qd_recipe_1.owners = &.{};
    qd_recipe_1.allow = &.{};
    {
        const single = [_]zc.Row{qd_recipe_1};
        const planted = "pub fn parseDepFromMap(a: anytype, m: anytype) !void { _ = try parseTargetMap(a, m); }\n";
        try expectCleanParse(a, planted);
        var r = try zc.checkSource(a, "packages/quickpack/src/manifest.zig", planted, &single, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("QD-RECIPE-1", r.findings.items[0].row_id);
        try std.testing.expectEqualStrings("packages/quickpack/src/manifest.zig", r.findings.items[0].path);
    }
}
