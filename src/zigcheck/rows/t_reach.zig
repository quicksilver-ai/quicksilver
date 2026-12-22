// SPDX-License-Identifier: Apache-2.0
//! Row family `t_reach` (T-REACH) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        // Owner T2 (#469): every in-scope `.zig` file in the repository containing a `test`
        // declaration must be a root registered through `addQsTest` in root `build.zig` or
        // transitively referenced from a reached file via relative `@import("...zig")` edges.
        .id = "T-REACH",
        .added_by = "area9-469",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "build.zig", .decl = "addQsTest" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "src/cuda_mlx_test.zig" },
                .name = "unreached_test",
                .count = 1,
                .reason = "CUDA op tests deferred with CUDA backend track (#295)",
                .remover = "#295: wire cuda-test-build root in build.zig when CUDA backend resumes",
            },
            .{
                .site = .{ .path = "src/cuda_ops_test.zig" },
                .name = "unreached_test",
                .count = 1,
                .reason = "CUDA op tests deferred with CUDA backend track (#295)",
                .remover = "#295: wire cuda-test-build root in build.zig when CUDA backend resumes",
            },
            .{
                .site = .{ .path = "scripts/ci/gpu-test-runner-fixture.zig" },
                .name = "unreached_test",
                .count = 1,
                .reason = "compile-only CI fixture compiled directly by .github/workflows/ci.yml to test scripts/ci/run-gpu-tests.py",
                .remover = "remove if gpu-test-runner-fixture.zig moves into build.zig addQsTest",
            },
            .{
                .site = .{ .path = "tests/consumer/main.zig" },
                .name = "unreached_test",
                .count = 1,
                .reason = "standalone downstream consumer fixture built and tested by its own build.zig via scripts/test-consumer-fixture.sh",
                .remover = "permanent: external consumer package fixture must stay outside root build.zig",
            },
        },
        .include_tests = true,
        .rule = .{
            .tests_reached = .{},
        },
    },
};

test "T-REACH: test-reachability fixtures, package deps, and fail-closed root resolution (#469)" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;
    const io = std.testing.io;

    // 1. Live row metadata check.
    const live_row = findLiveRow("T-REACH") orelse return error.MissingTReachRow;
    try std.testing.expect(live_row.include_tests);
    try std.testing.expectEqual(@as(usize, 1), live_row.scope.len);
    try std.testing.expectEqualStrings("", live_row.scope[0]);
    try std.testing.expectEqual(@as(usize, 1), live_row.owners.len);
    try std.testing.expectEqualStrings("build.zig", live_row.owners[0].path);
    try std.testing.expectEqualStrings("addQsTest", live_row.owners[0].decl.?);
    try std.testing.expectEqual(@as(usize, 4), live_row.allow.len);

    var base_row = live_row;
    base_row.allow = &.{};
    const single = [_]zc.Row{base_row};

    const helper_build_zig =
        \\const std = @import("std");
        \\fn addQsTest(b: *std.Build, name: []const u8, root_module: *std.Build.Module, filters: []const []const u8) *std.Build.Step.Compile {
        \\    return b.addTest(.{ .name = name, .root_module = root_module, .filters = filters });
        \\}
        \\pub fn build(b: *std.Build) void {
        \\    const filters: []const []const u8 = &.{};
        \\    const root_mod = b.createModule(.{ .root_source_file = b.path("src/root.zig") });
        \\    _ = addQsTest(b, "root-test", root_mod, filters);
        \\}
        \\
    ;

    const orphan_src =
        \\pub fn helper() usize { return 42; }
        \\test "orphan unit" {}
        \\
    ;

    // 2. Fixture 1 (Red): test-bearing file imported and used only in non-test fn (not referenced in test/comptime) -> T-REACH.
    {
        const root_unreferenced =
            \\const orphan = @import("orphan.zig");
            \\pub fn run() usize { return orphan.helper(); }
            \\test "root only" {}
            \\
        ;
        var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st.deinit(a);
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        try zc.rules.checkBytes(a, "build.zig", helper_build_zig, &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "src/root.zig", root_unreferenced, &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "src/orphan.zig", orphan_src, &single, NO_ALLOW, &st, &rep);
        try st.finalize(a, &single, NO_ALLOW, &rep);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings("T-REACH", rep.findings.items[0].row_id);
        try std.testing.expectEqualStrings("src/orphan.zig", rep.findings.items[0].path);
        try std.testing.expectEqual(@as(u32, 2), rep.findings.items[0].line);
    }

    // 3. Fixture 2 (Green): `_ = orphan;`, `_ = @import("orphan.zig");`, `std.testing.refAllDecls(orphan);`, and `comptime { _ = @import("orphan.zig"); }` all pass.
    {
        const green_roots = [_][]const u8{
            "const orphan = @import(\"orphan.zig\");\ntest { _ = orphan; }\n",
            "test { _ = @import(\"orphan.zig\"); }\n",
            "const std = @import(\"std\");\nconst orphan = @import(\"orphan.zig\");\ntest { std.testing.refAllDecls(orphan); }\n",
            "comptime { _ = @import(\"orphan.zig\"); }\n",
        };
        for (green_roots) |rsrc| {
            var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
            defer st.deinit(a);
            var rep: zc.Report = .{};
            defer rep.deinit(a);
            try zc.rules.checkBytes(a, "build.zig", helper_build_zig, &single, NO_ALLOW, &st, &rep);
            try zc.rules.checkBytes(a, "src/root.zig", rsrc, &single, NO_ALLOW, &st, &rep);
            try zc.rules.checkBytes(a, "src/orphan.zig", orphan_src, &single, NO_ALLOW, &st, &rep);
            try st.finalize(a, &single, NO_ALLOW, &rep);
            try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
        }
    }

    // 4. Fixture 3 (Red): module-name import does NOT reach across the module boundary, nor does `_ = orphan.helper;` or `if (false)`.
    {
        const non_reaching_roots = [_][]const u8{
            "const qs = @import(\"quicksilver\");\ntest { _ = qs; _ = qs.orphan; _ = @import(\"quicksilver\"); }\n",
            "const orphan = @import(\"orphan.zig\");\ntest { _ = orphan.helper; }\n",
            "const orphan = @import(\"orphan.zig\");\ntest { if (false) { _ = orphan; } }\n",
        };
        for (non_reaching_roots) |rsrc| {
            var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
            defer st.deinit(a);
            var rep: zc.Report = .{};
            defer rep.deinit(a);
            try zc.rules.checkBytes(a, "build.zig", helper_build_zig, &single, NO_ALLOW, &st, &rep);
            try zc.rules.checkBytes(a, "src/root.zig", rsrc, &single, NO_ALLOW, &st, &rep);
            try zc.rules.checkBytes(a, "src/orphan.zig", orphan_src, &single, NO_ALLOW, &st, &rep);
            try st.finalize(a, &single, NO_ALLOW, &rep);
            try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
            try std.testing.expectEqualStrings("T-REACH", rep.findings.items[0].row_id);
            try std.testing.expectEqualStrings("src/orphan.zig", rep.findings.items[0].path);
        }
    }

    // 5. Fixture 4 (Red): unresolvable root module passed to addQsTest (dynamic fn or non-literal b.path) fails closed.
    {
        const bad_builds = [_][]const u8{
            \\const std = @import("std");
            \\fn addQsTest(b: *std.Build, name: []const u8, root_module: *std.Build.Module, filters: []const []const u8) *std.Build.Step.Compile {
            \\    return b.addTest(.{ .name = name, .root_module = root_module, .filters = filters });
            \\}
            \\fn dynMod(b: *std.Build) *std.Build.Module { return b.createModule(.{ .root_source_file = b.path("src/root.zig") }); }
            \\pub fn build(b: *std.Build) void {
            \\    const filters: []const []const u8 = &.{};
            \\    _ = addQsTest(b, "dyn", dynMod(b), filters);
            \\}
            \\
            ,
            \\const std = @import("std");
            \\fn addQsTest(b: *std.Build, name: []const u8, root_module: *std.Build.Module, filters: []const []const u8) *std.Build.Step.Compile {
            \\    return b.addTest(.{ .name = name, .root_module = root_module, .filters = filters });
            \\}
            \\pub fn build(b: *std.Build) void {
            \\    const filters: []const []const u8 = &.{};
            \\    const p = "src/root.zig";
            \\    const m = b.createModule(.{ .root_source_file = b.path(p) });
            \\    _ = addQsTest(b, "nonlit", m, filters);
            \\}
            \\
            ,
        };
        for (bad_builds) |bsrc| {
            var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
            defer st.deinit(a);
            var rep: zc.Report = .{};
            defer rep.deinit(a);
            try zc.rules.checkBytes(a, "build.zig", bsrc, &single, NO_ALLOW, &st, &rep);
            try zc.rules.checkBytes(a, "src/root.zig", "pub const ok = true;\n", &single, NO_ALLOW, &st, &rep);
            try st.finalize(a, &single, NO_ALLOW, &rep);
            try std.testing.expect(hasFindingId(&rep, "T-REACH"));
            try std.testing.expectEqualStrings("build.zig", rep.findings.items[0].path);
        }
    }

    // 6. Fixture 5 (Red): direct `b.addTest(...)` outside `addQsTest` (top-level or nested struct method) fails closed.
    {
        const bypass_builds = [_][]const u8{
            \\const std = @import("std");
            \\fn addQsTest(b: *std.Build, name: []const u8, root_module: *std.Build.Module, filters: []const []const u8) *std.Build.Step.Compile {
            \\    return b.addTest(.{ .name = name, .root_module = root_module, .filters = filters });
            \\}
            \\pub fn build(b: *std.Build) void {
            \\    const root_mod = b.createModule(.{ .root_source_file = b.path("src/root.zig") });
            \\    _ = b.addTest(.{ .name = "bypass", .root_module = root_mod });
            \\}
            \\
            ,
            \\const std = @import("std");
            \\fn addQsTest(b: *std.Build, name: []const u8, root_module: *std.Build.Module, filters: []const []const u8) *std.Build.Step.Compile {
            \\    return b.addTest(.{ .name = name, .root_module = root_module, .filters = filters });
            \\}
            \\const Hidden = struct {
            \\    fn add(b: *std.Build, m: *std.Build.Module) void {
            \\        _ = b.addTest(.{ .name = "hidden", .root_module = m });
            \\    }
            \\};
            \\pub fn build(b: *std.Build) void {
            \\    const root_mod = b.createModule(.{ .root_source_file = b.path("src/root.zig") });
            \\    Hidden.add(b, root_mod);
            \\}
            \\
            ,
        };
        for (bypass_builds) |bsrc| {
            var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
            defer st.deinit(a);
            var rep: zc.Report = .{};
            defer rep.deinit(a);
            try zc.rules.checkBytes(a, "build.zig", bsrc, &single, NO_ALLOW, &st, &rep);
            try zc.rules.checkBytes(a, "src/root.zig", "pub const ok = true;\n", &single, NO_ALLOW, &st, &rep);
            try st.finalize(a, &single, NO_ALLOW, &rep);
            try std.testing.expect(hasFindingId(&rep, "T-REACH"));
            try std.testing.expectEqualStrings("build.zig", rep.findings.items[0].path);
        }
    }

    // 7. Fixture 6 (Green): nested namespace struct (`backend.metal`) and transitive re-export (`ext.llm`).
    {
        const root_nested =
            \\pub const backend = struct {
            \\    pub const metal = @import("backend/metal.zig");
            \\};
            \\pub const ext = @import("ext/root.zig");
            \\test {
            \\    _ = backend.metal;
            \\    _ = ext.llm;
            \\}
            \\
        ;
        var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st.deinit(a);
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        try zc.rules.checkBytes(a, "build.zig", helper_build_zig, &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "src/root.zig", root_nested, &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "src/backend/metal.zig", "test \"metal\" {}\n", &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "src/ext/root.zig", "pub const llm = @import(\"llm.zig\");\n", &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "src/ext/llm.zig", "test \"llm\" {}\n", &single, NO_ALLOW, &st, &rep);
        try st.finalize(a, &single, NO_ALLOW, &rep);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }

    // 8. Fixture 7 (checkTree + build.zig.zon): dependency module passed to root addQsTest reaches
    // its package root, while a test registered ONLY in packages/mypkg/build.zig is flagged.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.createDirPath(io, "src");
        try tmp.dir.createDirPath(io, "packages/mypkg/src");
        try tmp.dir.writeFile(io, .{
            .sub_path = "build.zig.zon",
            .data =
            \\.{
            \\    .name = .demo,
            \\    .version = "0.1.0",
            \\    .dependencies = .{
            \\        .mypkg = .{ .path = "packages/mypkg" },
            \\    },
            \\}
            \\
            ,
        });
        try tmp.dir.writeFile(io, .{
            .sub_path = "build.zig",
            .data =
            \\const std = @import("std");
            \\fn addQsTest(b: *std.Build, name: []const u8, root_module: *std.Build.Module, filters: []const []const u8) *std.Build.Step.Compile {
            \\    return b.addTest(.{ .name = name, .root_module = root_module, .filters = filters });
            \\}
            \\pub fn build(b: *std.Build) void {
            \\    const filters: []const []const u8 = &.{};
            \\    const dep = b.dependency("mypkg", .{});
            \\    _ = addQsTest(b, "mypkg-test", dep.module("mypkg_tests"), filters);
            \\}
            \\
            ,
        });
        try tmp.dir.writeFile(io, .{
            .sub_path = "packages/mypkg/build.zig",
            .data =
            \\const std = @import("std");
            \\pub fn build(b: *std.Build) void {
            \\    _ = b.addModule("mypkg_tests", .{ .root_source_file = b.path("src/tests.zig") });
            \\    const pkg_only = b.createModule(.{ .root_source_file = b.path("src/pkg_only.zig") });
            \\    _ = b.addTest(.{ .name = "pkg-only", .root_module = pkg_only });
            \\}
            \\
            ,
        });
        try tmp.dir.writeFile(io, .{
            .sub_path = "packages/mypkg/src/tests.zig",
            .data = "test \"wired\" {}\n",
        });
        try tmp.dir.writeFile(io, .{
            .sub_path = "packages/mypkg/src/pkg_only.zig",
            .data = "test \"unwired\" {}\n",
        });

        const tree_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        defer a.free(tree_path);

        var rep = try zc.checkTree(a, io, tree_path, &single, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings("T-REACH", rep.findings.items[0].row_id);
        try std.testing.expectEqualStrings("packages/mypkg/src/pkg_only.zig", rep.findings.items[0].path);
    }

    // 9. Fixture 8 (Shrink-only allow + ZC-STALE): allow suppresses unreached file, then triggers ZC-STALE once wired.
    {
        const allow_entries = [_]zc.Allow{
            .{
                .site = .{ .path = "src/orphan.zig" },
                .name = zc.tests_reached.UNREACHED_ALLOW_NAME,
                .count = 1,
                .reason = "temporary allowlist test",
                .remover = "unit test",
            },
        };
        var allow_row = base_row;
        allow_row.allow = &allow_entries;
        const with_allow = [_]zc.Row{allow_row};

        // Unreached -> allow consumed, 0 findings.
        var st1 = try zc.rules.RunState.init(a, &with_allow, NO_ALLOW);
        defer st1.deinit(a);
        var rep1: zc.Report = .{};
        defer rep1.deinit(a);
        try zc.rules.checkBytes(a, "build.zig", helper_build_zig, &with_allow, NO_ALLOW, &st1, &rep1);
        try zc.rules.checkBytes(a, "src/root.zig", "test \"r\" {}\n", &with_allow, NO_ALLOW, &st1, &rep1);
        try zc.rules.checkBytes(a, "src/orphan.zig", orphan_src, &with_allow, NO_ALLOW, &st1, &rep1);
        try st1.finalize(a, &with_allow, NO_ALLOW, &rep1);
        try std.testing.expectEqual(@as(usize, 0), rep1.findings.items.len);

        // Now wired -> allow unused -> ZC-STALE.
        var st2 = try zc.rules.RunState.init(a, &with_allow, NO_ALLOW);
        defer st2.deinit(a);
        var rep2: zc.Report = .{};
        defer rep2.deinit(a);
        try zc.rules.checkBytes(a, "build.zig", helper_build_zig, &with_allow, NO_ALLOW, &st2, &rep2);
        try zc.rules.checkBytes(a, "src/root.zig", "test { _ = @import(\"orphan.zig\"); }\n", &with_allow, NO_ALLOW, &st2, &rep2);
        try zc.rules.checkBytes(a, "src/orphan.zig", orphan_src, &with_allow, NO_ALLOW, &st2, &rep2);
        try st2.finalize(a, &with_allow, NO_ALLOW, &rep2);
        try std.testing.expect(hasFindingId(&rep2, "ZC-STALE"));
    }

    // 10. Fixture 9 (Fail closed when build.zig is missing).
    {
        var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st.deinit(a);
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        try zc.rules.checkBytes(a, "src/root.zig", "test \"r\" {}\n", &single, NO_ALLOW, &st, &rep);
        try st.finalize(a, &single, NO_ALLOW, &rep);
        try std.testing.expect(hasFindingId(&rep, "T-REACH"));
    }

    // 11. Fixture 10 (Whole-repo scope catches unreached tests outside packages/**/src/ and under scripts/).
    {
        var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st.deinit(a);
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        try zc.rules.checkBytes(a, "build.zig", helper_build_zig, &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "src/root.zig", "test \"r\" {}\n", &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "packages/x/header.zig", "test \"pkg header unreached\" {}\n", &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "scripts/tool.zig", "test \"script unreached\" {}\n", &single, NO_ALLOW, &st, &rep);
        try st.finalize(a, &single, NO_ALLOW, &rep);
        try std.testing.expectEqual(@as(usize, 2), rep.findings.items.len);
        try std.testing.expectEqualStrings("T-REACH", rep.findings.items[0].row_id);
        try std.testing.expectEqualStrings("packages/x/header.zig", rep.findings.items[0].path);
        try std.testing.expectEqualStrings("T-REACH", rep.findings.items[1].row_id);
        try std.testing.expectEqualStrings("scripts/tool.zig", rep.findings.items[1].path);
    }
}
