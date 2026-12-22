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
        \\    const test_step = b.step("test", "run tests");
        \\    const root_mod = b.createModule(.{ .root_source_file = b.path("src/root.zig") });
        \\    const t = addQsTest(b, "root-test", root_mod, filters);
        \\    test_step.dependOn(&b.addRunArtifact(t).step);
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
            \\    const test_step = b.step("test", "run tests");
            \\    const dep = b.dependency("mypkg", .{});
            \\    const t = addQsTest(b, "mypkg-test", dep.module("mypkg_tests"), filters);
            \\    test_step.dependOn(&b.addRunArtifact(t).step);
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

    // 12. Fixture 11 (#1196 b/d + receiver check): reject non-`path` method, reject `if` without `else`,
    //     reject `dep.path(...)` non-Build receiver, accept custom `*std.Build` param name.
    {
        const bad_extract_builds = [_][]const u8{
            // (b) method other than `path` on `b`
            \\const std = @import("std");
            \\fn addQsTest(b: *std.Build, name: []const u8, root_module: *std.Build.Module, filters: []const []const u8) *std.Build.Step.Compile {
            \\    return b.addTest(.{ .name = name, .root_module = root_module, .filters = filters });
            \\}
            \\pub fn build(b: *std.Build) void {
            \\    const filters: []const []const u8 = &.{};
            \\    const test_step = b.step("test", "");
            \\    const m = b.createModule(.{ .root_source_file = b.other("src/root.zig") });
            \\    test_step.dependOn(&b.addRunArtifact(addQsTest(b, "bad-method", m, filters)).step);
            \\}
            \\
            ,
            // (d) `if` expression without `else` must evaluate to `.unknown`, not `then_val`
            \\const std = @import("std");
            \\fn addQsTest(b: *std.Build, name: []const u8, root_module: *std.Build.Module, filters: []const []const u8) *std.Build.Step.Compile {
            \\    return b.addTest(.{ .name = name, .root_module = root_module, .filters = filters });
            \\}
            \\pub fn build(b: *std.Build) void {
            \\    const filters: []const []const u8 = &.{};
            \\    const test_step = b.step("test", "");
            \\    const cond = true;
            \\    const m = if (cond) b.createModule(.{ .root_source_file = b.path("src/root.zig") });
            \\    test_step.dependOn(&b.addRunArtifact(addQsTest(b, "if-no-else", m, filters)).step);
            \\}
            \\
            ,
            // Receiver check: `dep.path("src/root.zig")` must NOT resolve against root `build.zig`
            \\const std = @import("std");
            \\fn addQsTest(b: *std.Build, name: []const u8, root_module: *std.Build.Module, filters: []const []const u8) *std.Build.Step.Compile {
            \\    return b.addTest(.{ .name = name, .root_module = root_module, .filters = filters });
            \\}
            \\pub fn build(b: *std.Build) void {
            \\    const filters: []const []const u8 = &.{};
            \\    const test_step = b.step("test", "");
            \\    const dep = b.dependency("foo", .{});
            \\    const m = b.createModule(.{ .root_source_file = dep.path("src/root.zig") });
            \\    test_step.dependOn(&b.addRunArtifact(addQsTest(b, "dep-path", m, filters)).step);
            \\}
            \\
            ,
        };
        for (bad_extract_builds) |bsrc| {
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

        // Green receiver check: arbitrary `*std.Build` parameter name (`builder`) is accepted.
        const custom_param_build =
            \\const std = @import("std");
            \\fn addQsTest(b: *std.Build, name: []const u8, root_module: *std.Build.Module, filters: []const []const u8) *std.Build.Step.Compile {
            \\    return b.addTest(.{ .name = name, .root_module = root_module, .filters = filters });
            \\}
            \\pub fn build(builder: *std.Build) void {
            \\    const filters: []const []const u8 = &.{};
            \\    const test_step = builder.step("test", "");
            \\    const m = builder.createModule(.{ .root_source_file = builder.path("src/root.zig") });
            \\    test_step.dependOn(&builder.addRunArtifact(addQsTest(builder, "custom-b", m, filters)).step);
            \\}
            \\
        ;
        var st_ok = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st_ok.deinit(a);
        var rep_ok: zc.Report = .{};
        defer rep_ok.deinit(a);
        try zc.rules.checkBytes(a, "build.zig", custom_param_build, &single, NO_ALLOW, &st_ok, &rep_ok);
        try zc.rules.checkBytes(a, "src/root.zig", "test \"ok\" {}\n", &single, NO_ALLOW, &st_ok, &rep_ok);
        try st_ok.finalize(a, &single, NO_ALLOW, &rep_ok);
        try std.testing.expectEqual(@as(usize, 0), rep_ok.findings.items.len);
    }

    // 13. Fixture 12 (#1196 e): allow-site count=0 rejects, count=2 triggers ZC-STALE.
    {
        const allow_zero = [_]zc.Allow{.{
            .site = .{ .path = "src/orphan.zig" },
            .name = zc.tests_reached.UNREACHED_ALLOW_NAME,
            .count = 0,
            .reason = "count zero test",
            .remover = "unit test",
        }};
        var r0 = base_row;
        r0.allow = &allow_zero;
        const rows0 = [_]zc.Row{r0};
        var st0 = try zc.rules.RunState.init(a, &rows0, NO_ALLOW);
        defer st0.deinit(a);
        var rep0: zc.Report = .{};
        defer rep0.deinit(a);
        try zc.rules.checkBytes(a, "build.zig", helper_build_zig, &rows0, NO_ALLOW, &st0, &rep0);
        try zc.rules.checkBytes(a, "src/root.zig", "test \"r\" {}\n", &rows0, NO_ALLOW, &st0, &rep0);
        try zc.rules.checkBytes(a, "src/orphan.zig", orphan_src, &rows0, NO_ALLOW, &st0, &rep0);
        try st0.finalize(a, &rows0, NO_ALLOW, &rep0);
        try std.testing.expect(hasFindingId(&rep0, "T-REACH"));

        const allow_two = [_]zc.Allow{.{
            .site = .{ .path = "src/orphan.zig" },
            .name = zc.tests_reached.UNREACHED_ALLOW_NAME,
            .count = 2,
            .reason = "count two test",
            .remover = "unit test",
        }};
        var r2 = base_row;
        r2.allow = &allow_two;
        const rows2 = [_]zc.Row{r2};
        var st2 = try zc.rules.RunState.init(a, &rows2, NO_ALLOW);
        defer st2.deinit(a);
        var rep2: zc.Report = .{};
        defer rep2.deinit(a);
        try zc.rules.checkBytes(a, "build.zig", helper_build_zig, &rows2, NO_ALLOW, &st2, &rep2);
        try zc.rules.checkBytes(a, "src/root.zig", "test \"r\" {}\n", &rows2, NO_ALLOW, &st2, &rep2);
        try zc.rules.checkBytes(a, "src/orphan.zig", orphan_src, &rows2, NO_ALLOW, &st2, &rep2);
        try st2.finalize(a, &rows2, NO_ALLOW, &rep2);
        try std.testing.expect(hasFindingId(&rep2, "ZC-STALE"));
    }

    // 14. Fixture 13 (#1196 indirect addTest bypasses): local alias (`const at = b.addTest; _ = at(...)`)
    //     and direct/aliased `b.addTest` inside a `.zig` helper imported by `build.zig` fail closed.
    {
        const alias_builds = [_][]const u8{
            \\const std = @import("std");
            \\fn addQsTest(b: *std.Build, name: []const u8, root_module: *std.Build.Module, filters: []const []const u8) *std.Build.Step.Compile {
            \\    return b.addTest(.{ .name = name, .root_module = root_module, .filters = filters });
            \\}
            \\pub fn build(b: *std.Build) void {
            \\    const m = b.createModule(.{ .root_source_file = b.path("src/root.zig") });
            \\    const at = b.addTest;
            \\    _ = at(.{ .name = "alias", .root_module = m });
            \\}
            \\
            ,
            \\const std = @import("std");
            \\fn addQsTest(b: *std.Build, name: []const u8, root_module: *std.Build.Module, filters: []const []const u8) *std.Build.Step.Compile {
            \\    return b.addTest(.{ .name = name, .root_module = root_module, .filters = filters });
            \\}
            \\pub fn build(b: *std.Build) void {
            \\    const m = b.createModule(.{ .root_source_file = b.path("src/root.zig") });
            \\    const at = &std.Build.addTest;
            \\    _ = at(b, .{ .name = "fnptr", .root_module = m });
            \\}
            \\
            ,
        };
        for (alias_builds) |bsrc| {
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

        // Imported helper file calling `b.addTest(...)` fails closed on the helper file.
        const build_with_helper =
            \\const std = @import("std");
            \\const h = @import("scripts/build_helper.zig");
            \\fn addQsTest(b: *std.Build, name: []const u8, root_module: *std.Build.Module, filters: []const []const u8) *std.Build.Step.Compile {
            \\    return b.addTest(.{ .name = name, .root_module = root_module, .filters = filters });
            \\}
            \\pub fn build(b: *std.Build) void {
            \\    const filters: []const []const u8 = &.{};
            \\    const test_step = b.step("test", "");
            \\    const m = b.createModule(.{ .root_source_file = b.path("src/root.zig") });
            \\    test_step.dependOn(&b.addRunArtifact(addQsTest(b, "root", m, filters)).step);
            \\    h.sneaky(b, m);
            \\}
            \\
        ;
        const sneaky_helper =
            \\const std = @import("std");
            \\pub fn sneaky(b: *std.Build, m: *std.Build.Module) void {
            \\    _ = b.addTest(.{ .name = "sneaky", .root_module = m });
            \\}
            \\
        ;
        var st_h = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st_h.deinit(a);
        var rep_h: zc.Report = .{};
        defer rep_h.deinit(a);
        try zc.rules.checkBytes(a, "build.zig", build_with_helper, &single, NO_ALLOW, &st_h, &rep_h);
        try zc.rules.checkBytes(a, "scripts/build_helper.zig", sneaky_helper, &single, NO_ALLOW, &st_h, &rep_h);
        try zc.rules.checkBytes(a, "src/root.zig", "test \"ok\" {}\n", &single, NO_ALLOW, &st_h, &rep_h);
        try st_h.finalize(a, &single, NO_ALLOW, &rep_h);
        try std.testing.expectEqual(@as(usize, 1), rep_h.findings.items.len);
        try std.testing.expectEqualStrings("T-REACH", rep_h.findings.items[0].row_id);
        try std.testing.expectEqualStrings("scripts/build_helper.zig", rep_h.findings.items[0].path);
    }

    // 15. Fixture 14 (#1196 reachability of test roots):
    //     - `addQsTest` in a dead helper not called from `build()` -> T-REACH
    //     - `addQsTest` in `build()` not wired to a runnable step -> T-REACH
    //     - Fixed-filter roots cover all tests (PASS) vs leave a test unmatched (T-REACH at uncovered test)
    {
        // Unreachable helper function
        const dead_fn_build =
            \\const std = @import("std");
            \\fn addQsTest(b: *std.Build, name: []const u8, root_module: *std.Build.Module, filters: []const []const u8) *std.Build.Step.Compile {
            \\    return b.addTest(.{ .name = name, .root_module = root_module, .filters = filters });
            \\}
            \\fn deadHelper(b: *std.Build) void {
            \\    const filters: []const []const u8 = &.{};
            \\    const s = b.step("dead", "");
            \\    const m = b.createModule(.{ .root_source_file = b.path("src/root.zig") });
            \\    s.dependOn(&b.addRunArtifact(addQsTest(b, "dead", m, filters)).step);
            \\}
            \\pub fn build(b: *std.Build) void { _ = b; }
            \\
        ;
        var st_d = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st_d.deinit(a);
        var rep_d: zc.Report = .{};
        defer rep_d.deinit(a);
        try zc.rules.checkBytes(a, "build.zig", dead_fn_build, &single, NO_ALLOW, &st_d, &rep_d);
        try zc.rules.checkBytes(a, "src/root.zig", "test \"dead\" {}\n", &single, NO_ALLOW, &st_d, &rep_d);
        try st_d.finalize(a, &single, NO_ALLOW, &rep_d);
        try std.testing.expect(rep_d.findings.items.len >= 2); // unreachable addQsTest + unreached src/root.zig

        // Unwired addQsTest (discarded return, and addRunArtifact without dependOn)
        const unwired_builds = [_][]const u8{
            \\const std = @import("std");
            \\fn addQsTest(b: *std.Build, name: []const u8, root_module: *std.Build.Module, filters: []const []const u8) *std.Build.Step.Compile {
            \\    return b.addTest(.{ .name = name, .root_module = root_module, .filters = filters });
            \\}
            \\pub fn build(b: *std.Build) void {
            \\    const filters: []const []const u8 = &.{};
            \\    const m = b.createModule(.{ .root_source_file = b.path("src/root.zig") });
            \\    _ = addQsTest(b, "unwired", m, filters);
            \\}
            \\
            ,
            \\const std = @import("std");
            \\fn addQsTest(b: *std.Build, name: []const u8, root_module: *std.Build.Module, filters: []const []const u8) *std.Build.Step.Compile {
            \\    return b.addTest(.{ .name = name, .root_module = root_module, .filters = filters });
            \\}
            \\pub fn build(b: *std.Build) void {
            \\    const filters: []const []const u8 = &.{};
            \\    const m = b.createModule(.{ .root_source_file = b.path("src/root.zig") });
            \\    _ = b.addRunArtifact(addQsTest(b, "unwired-run", m, filters));
            \\}
            \\
            ,
        };
        for (unwired_builds) |ub| {
            var st_u = try zc.rules.RunState.init(a, &single, NO_ALLOW);
            defer st_u.deinit(a);
            var rep_u: zc.Report = .{};
            defer rep_u.deinit(a);
            try zc.rules.checkBytes(a, "build.zig", ub, &single, NO_ALLOW, &st_u, &rep_u);
            try zc.rules.checkBytes(a, "src/root.zig", "test \"u\" {}\n", &single, NO_ALLOW, &st_u, &rep_u);
            try st_u.finalize(a, &single, NO_ALLOW, &rep_u);
            try std.testing.expect(rep_u.findings.items.len >= 2);
            try std.testing.expectEqualStrings("T-REACH", rep_u.findings.items[0].row_id);
        }

        // Fixed-filter array loop (like env_load_order_test.zig): PASS when all tests covered, RED when one is missing.
        const fixed_filter_build =
            \\const std = @import("std");
            \\fn addQsTest(b: *std.Build, name: []const u8, root_module: *std.Build.Module, filters: []const []const u8) *std.Build.Step.Compile {
            \\    return b.addTest(.{ .name = name, .root_module = root_module, .filters = filters });
            \\}
            \\pub fn build(b: *std.Build) void {
            \\    const step = b.step("test", "");
            \\    const cases = [_]struct { name: []const u8, filter: []const u8 }{
            \\        .{ .name = "c1", .filter = "L1: alpha" },
            \\        .{ .name = "c2", .filter = "L2: beta" },
            \\    };
            \\    for (cases) |c| {
            \\        const m = b.createModule(.{ .root_source_file = b.path("src/filtered.zig") });
            \\        const exe = addQsTest(b, c.name, m, &.{c.filter});
            \\        const cmd = b.addSystemCommand(&.{"env"});
            \\        cmd.addArtifactArg(exe);
            \\        step.dependOn(&cmd.step);
            \\    }
            \\}
            \\
        ;
        // All tests matched -> 0 findings
        {
            var st_f = try zc.rules.RunState.init(a, &single, NO_ALLOW);
            defer st_f.deinit(a);
            var rep_f: zc.Report = .{};
            defer rep_f.deinit(a);
            try zc.rules.checkBytes(a, "build.zig", fixed_filter_build, &single, NO_ALLOW, &st_f, &rep_f);
            try zc.rules.checkBytes(a, "src/filtered.zig", "test \"L1: alpha\" {}\ntest \"L2: beta\" {}\n", &single, NO_ALLOW, &st_f, &rep_f);
            try st_f.finalize(a, &single, NO_ALLOW, &rep_f);
            try std.testing.expectEqual(@as(usize, 0), rep_f.findings.items.len);
        }
        // Unmatched test L3 -> T-REACH pointing at line 3 of src/filtered.zig
        {
            var st_f2 = try zc.rules.RunState.init(a, &single, NO_ALLOW);
            defer st_f2.deinit(a);
            var rep_f2: zc.Report = .{};
            defer rep_f2.deinit(a);
            try zc.rules.checkBytes(a, "build.zig", fixed_filter_build, &single, NO_ALLOW, &st_f2, &rep_f2);
            try zc.rules.checkBytes(a, "src/filtered.zig", "test \"L1: alpha\" {}\ntest \"L2: beta\" {}\ntest \"L3: uncovered\" {}\n", &single, NO_ALLOW, &st_f2, &rep_f2);
            try st_f2.finalize(a, &single, NO_ALLOW, &rep_f2);
            try std.testing.expectEqual(@as(usize, 1), rep_f2.findings.items.len);
            try std.testing.expectEqualStrings("T-REACH", rep_f2.findings.items[0].row_id);
            try std.testing.expectEqualStrings("src/filtered.zig", rep_f2.findings.items[0].path);
            try std.testing.expectEqual(@as(u32, 3), rep_f2.findings.items[0].line);
        }
    }
}
