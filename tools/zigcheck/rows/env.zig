// SPDX-License-Identifier: Apache-2.0
//! Row family `env` (ENV-1a, ENV-1b, ENV-2, ENV-3, ENV-4) and its tests.

const qsenv = @import("qsenv");
const root = @import("../root.zig");
const Row = root.Row;

const ENV_3_BASE_STRINGS = [_][]const u8{
    "get" ++ "env",
    "env" ++ "iron",
    "/proc/self/env" ++ "iron",
};

/// Comptime-computed string list for `ENV-3`: raw-env symbols plus every non-POSIX
/// (`!os_standard`) environment variable name owned by `qsenv.TABLE`.
const ENV_3_STRINGS: []const []const u8 = blk: {
    @setEvalBranchQuota(10000);
    var count: usize = ENV_3_BASE_STRINGS.len;
    for (qsenv.TABLE) |row| {
        if (!row.os_standard) count += 1;
    }
    var list: [count][]const u8 = undefined;
    for (ENV_3_BASE_STRINGS, 0..) |s, i| list[i] = s;
    var idx: usize = ENV_3_BASE_STRINGS.len;
    for (qsenv.TABLE) |row| {
        if (!row.os_standard) {
            list[idx] = row.name;
            idx += 1;
        }
    }
    const final = list;
    break :blk &final;
};

pub const rows = [_]Row{
    .{
        .id = "ENV-1a",
        .added_by = "ENV-Z",
        .scope = &.{""},
        .except = &.{
            .{ .path = "scripts/ci/filtered_test_runner.zig", .names = &.{"env" ++ "iron"}, .reason = root.Except.build_program },
            .{ .path = "scripts/ci/gpu_test_runner.zig", .names = &.{"env" ++ "iron"}, .reason = root.Except.build_program },
        },
        .owners = &.{
            .{ .path = "packages/qsenv/src/qsenv.zig" },
            .{ .path = "packages/qsenv/src/tests.zig" },
            .{ .path = "packages/quickpack/src/fault_cli.zig" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "packages/qs_test_support/src/gpu_common.zig", .decl = "requireNaxFromEnv" },
                .name = "get" ++ "env",
                .count = 1,
                .reason = "CI GPU test harness reads QS_REQUIRE_NAX gating knob in gpu-test binary only",
                .remover = "none: GPU CI test harness",
            },
            .{
                .site = .{ .path = "packages/quicksilver-core/backend/metal.zig", .decl = "naxHiddenForTest" },
                .name = "get" ++ "env",
                .count = 1,
                .reason = "QS_TEST_HIDE_NAX, compiled into test builds only (comptime builtin.is_test)",
                .remover = "none: GPU CI test harness",
            },
            .{
                .site = .{ .path = "packages/quickgroup-ops/test/gpu/device_nax.zig", .decl = "test:gpu: QS_REQUIRE_NAX env integration obeys process environment" },
                .name = "get" ++ "env",
                .count = 1,
                .reason = "CI GPU test verifies QS_REQUIRE_NAX harness integration",
                .remover = "none: GPU CI test harness",
            },
        },
        .include_tests = true,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "get" ++ "env" },
                    .{ .exact = "secure_get" ++ "env" },
                    .{ .exact = "env" ++ "iron" },
                    .{ .exact = "__env" ++ "iron" },
                    .{ .exact = "_NSGet" ++ "Environ" },
                    .{ .exact = "environString" },
                    .{ .exact = "getPosix" },
                    .{ .exact = "getWindows" },
                    .{ .exact = "containsUnempty" },
                    .{ .exact = "setenv" },
                    .{ .exact = "unsetenv" },
                    .{ .exact = "putenv" },
                    .{ .exact = "clearenv" },
                },
            },
        },
    },
    .{
        .id = "ENV-1b",
        .added_by = "ENV-Z",
        .scope = &.{""},
        .except = &.{
            .{ .path = "packages/quickgroup-catalog/src/qs_aot.zig", .names = &.{ "Environ", "environ_map" }, .reason = root.Except.build_program },
        },
        .owners = &.{
            .{ .path = "packages/qsenv/src/qsenv.zig" },
            .{ .path = "packages/qsenv/src/tests.zig" },
            .{ .path = "packages/quickdevice/src/main.zig" },
            .{ .path = "packages/quickpack/src/main.zig" },
            .{ .path = "packages/quickpack/src/tools.zig" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "packages/quickgroup-common/src/metal_cli.zig", .decl = "buildAllowListedEnv" },
                .name = "Environ",
                .count = 2,
                .reason = "single-owner Metal SDK/CLI helper builds strict allow-listed child-process env",
                .remover = "none: dev/build Metal toolchain helper outside quickpack",
            },
            .{
                .site = .{ .path = "packages/quickgroup-common/src/metal_cli.zig", .decl = "queryXcrun" },
                .name = "Environ",
                .count = 1,
                .reason = "single-owner Metal SDK resolver passes strict allow-listed child-process env to xcrun",
                .remover = "none: dev/build Metal toolchain helper outside quickpack",
            },
            .{
                .site = .{ .path = "packages/quickgroup-common/src/metal_cli.zig", .decl = "runXcrunCandidate" },
                .name = "Environ",
                .count = 1,
                .reason = "single-owner Metal SDK resolver passes strict allow-listed child-process env to xcrun",
                .remover = "none: dev/build Metal toolchain helper outside quickpack",
            },
            .{
                .site = .{ .path = "packages/quickgroup-common/src/metal_cli.zig", .decl = "runXcrunCandidate" },
                .name = "environ_map",
                .count = 1,
                .reason = "single-owner Metal SDK resolver passes strict allow-listed child-process env to xcrun",
                .remover = "none: dev/build Metal toolchain helper outside quickpack",
            },
            .{
                .site = .{ .path = "packages/quickgroup-common/src/metal_cli.zig", .decl = "runMetalCompile" },
                .name = "Environ",
                .count = 1,
                .reason = "single-owner Metal compiler runner accepts optional allow-listed child-process env",
                .remover = "none: dev/build Metal toolchain helper outside quickpack",
            },
            .{
                .site = .{ .path = "packages/quickgroup-common/src/metal_cli.zig", .decl = "runMetalCompile" },
                .name = "environ_map",
                .count = 1,
                .reason = "single-owner Metal compiler runner passes optional allow-listed child-process env",
                .remover = "none: dev/build Metal toolchain helper outside quickpack",
            },
            .{
                .site = .{ .path = "tools/fusion_zero_overhead_check.zig", .decl = "main" },
                .name = "environ_map",
                .count = 1,
                .reason = "fusion zero-overhead verification binary checks CI flag in test harness",
                .remover = "none: test harness binary",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/declaration.zig", .decl = "Declaration.exportTo" },
                .name = "Environ",
                .count = 1,
                .reason = "child process env export boundary (#828)",
                .remover = "qpk-spawn-helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/declaration.zig", .decl = "OutputKeys.writeTo" },
                .name = "Environ",
                .count = 1,
                .reason = "child process env output-key export boundary (#828)",
                .remover = "qpk-spawn-helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/declaration.zig", .decl = "stripInheritedOutputs" },
                .name = "Environ",
                .count = 1,
                .reason = "child process env inherited output-key scrubbing (#828)",
                .remover = "qpk-spawn-helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/tests.zig", .decl = "test:declaration: round-trip property across endpoint x device x recipes with stale env" },
                .name = "Environ",
                .count = 1,
                .reason = "test constructs child Environ.Map fixture for exportTo round-trip verification",
                .remover = "qpk-spawn-helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/declaration.zig", .decl = "test:declaration: D2 dual env device refusal, lexical join without '..' folding, and OutputKeys strip" },
                .name = "Environ",
                .count = 1,
                .reason = "test constructs child Environ.Map fixture for OutputKeys strip verification",
                .remover = "qpk-spawn-helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/runner.zig", .decl = "runShellCommand" },
                .name = "Environ",
                .count = 1,
                .reason = "child process env plumbing until single spawn helper consolidation",
                .remover = "qpk-spawn-helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/runner.zig", .decl = "runScript" },
                .name = "Environ",
                .count = 1,
                .reason = "child process env plumbing until single spawn helper consolidation",
                .remover = "qpk-spawn-helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/runner.zig", .decl = "runScriptWithDeclaration" },
                .name = "Environ",
                .count = 1,
                .reason = "child process env plumbing until single spawn helper consolidation",
                .remover = "qpk-spawn-helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/runner.zig", .decl = "runScriptWithOverrides" },
                .name = "Environ",
                .count = 1,
                .reason = "child process env plumbing until single spawn helper consolidation",
                .remover = "qpk-spawn-helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/runner.zig", .decl = "runScriptImpl" },
                .name = "Environ",
                .count = 1,
                .reason = "child process env plumbing until single spawn helper consolidation",
                .remover = "qpk-spawn-helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/tests.zig", .decl = "test:quickpack.runner: qpk run exports dep env and entrypoints only for dependencies matching active endpoint" },
                .name = "Environ",
                .count = 2,
                .reason = "test constructs local Environ.Map fixtures for runner child env verification",
                .remover = "qpk-spawn-helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/tests.zig", .decl = "test:#741: qpk run fails closed with LegacyLockfile on empty v1/v2 quickpack.lock" },
                .name = "Environ",
                .count = 1,
                .reason = "test constructs local Environ.Map fixture for runner legacy-lock refusal test",
                .remover = "qpk-spawn-helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/tests.zig", .decl = "test:quickpack.entrypoints (#786): install scan, build command, and qpk run agree when package endpoint beats consumer default" },
                .name = "Environ",
                .count = 1,
                .reason = "test constructs local Environ.Map fixture for runner.runScriptWithOverrides child env verification",
                .remover = "qpk-spawn-helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/tests.zig", .decl = "test:quickpack.entrypoints (#786): consumer specific override with dep.build_cmd agrees across build, install scan, and qpk run" },
                .name = "Environ",
                .count = 1,
                .reason = "test constructs local Environ.Map fixture for runner.runScriptWithOverrides child env verification",
                .remover = "qpk-spawn-helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/tools_tests.zig", .decl = "test:tools (TL-2 T8): runner maps signals to 128+sig and script_env is refused on non-script rows" },
                .name = "Environ",
                .count = 1,
                .reason = "test constructs local Environ.Map fixture for runner child env test",
                .remover = "qpk-spawn-helper",
            },
        },
        .include_tests = true,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "Environ" },
                    .{ .exact = "environ_map" },
                },
            },
        },
    },
    .{
        .id = "ENV-2",
        .added_by = "ENV-Z",
        .scope = &.{""},
        .except = &.{
            .{ .path = "build.zig", .names = &.{"qsenv"}, .reason = "it exports the module" },
            .{ .path = "packages/quickgroup-catalog/build.zig", .names = &.{"qsenv"}, .reason = "it hands out the module of the core" },
            .{ .path = "packages/quicksilver-core/build.zig", .names = &.{"qsenv"}, .reason = "it gives the module to the core" },
            .{ .path = "tests/consumer/main.zig", .names = &.{"qsenv"}, .reason = root.Except.consumer_test },
        },
        .owners = &.{
            .{ .path = "packages/qsenv/src/qsenv.zig" },
            .{ .path = "packages/qsenv/src/tests.zig" },
            .{ .path = "tools/qsenv_gen_docs.zig" },
            .{ .path = "packages/quicksilver-core/config.zig" },
            .{ .path = "packages/quickgroup-ops-host/src/cuda_tuning.zig" },
            .{ .path = "packages/quicksilver-core/root.zig" },
            .{ .path = "tools/zigcheck/rows/env.zig" },
            .{ .path = "packages/quickdevice/src/c_abi.zig" },
            .{ .path = "packages/quickdevice/src/devmatch.zig" },
            .{ .path = "packages/quickdevice/src/main.zig" },
            .{ .path = "packages/quickpack/src/declaration.zig" },
            .{ .path = "packages/quickpack/src/main.zig" },
            .{ .path = "packages/quickserve/src/main.zig" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "packages/qs_test_support/src/gpu_common.zig", .decl = "parseRequireNaxValue" },
                .name = "qsenv",
                .count = 1,
                .reason = "GPU test harness reuses qsenv.parseBool01 for QS_REQUIRE_NAX",
                .remover = "none: GPU CI test harness",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/tests.zig", .decl = "hostPathForTest" },
                .name = "qsenv",
                .count = 4,
                .reason = "unit test helper resolves host PATH via qsenv without calling std.c.getenv",
                .remover = "none: unit test",
            },
            .{
                .site = .{ .path = "packages/quicksilver-core/tests.zig", .decl = "test:ENV-O V1-V5 + docs/ENVIRONMENT.md drift: single-owner Memo lookup count, strict grammar, chip-independent CUDA formula, sticky error" },
                .name = "qsenv",
                .count = 10,
                .reason = "core unit test exercises qsenv TABLE, defaultValue, and formatDocs byte-for-byte drift check",
                .remover = "none: ENV-O unit test",
            },
        },
        .include_tests = true,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "qsenv" },
                },
            },
        },
    },
    .{
        .id = "ENV-3",
        .added_by = "ENV-Z",
        .scope = &.{""},
        .except = &.{
            .{
                .path = "build.zig",
                .names = &.{
                    "QS_" ++ "TRACE_CUDA",
                    "QUICKSILVER_" ++ "BACKEND_PATH",
                    "QUICKSILVER_" ++ "ENDPOINT",
                    "QUICKSILVER_" ++ "MATH_ORDER",
                    "QUICKSILVER_" ++ "RDNA_BACKEND",
                    "ROCR_" ++ "VISIBLE_DEVICES",
                },
                .reason = "it sets these variables for the test programs that it runs",
            },
        },
        .owners = &.{
            .{ .path = "packages/qsenv/src/qsenv.zig" },
            .{ .path = "packages/qsenv/src/tests.zig" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "packages/qsyaml/src/tests.zig", .decl = "test:qsyaml (#496 M9): oracle_runner uses the pinned fixed seed list only and never reads QSYAML_ORACLE_SEED or env" },
                .name = "get" ++ "env",
                .count = 1,
                .reason = "negative source assertion proving oracle_runner.zig does not reference getenv",
                .remover = "none: negative source test",
            },
            .{
                .site = .{ .path = "packages/qsyaml/src/tests.zig", .decl = "test:qsyaml (#496 M9): oracle_runner uses the pinned fixed seed list only and never reads QSYAML_ORACLE_SEED or env" },
                .name = "env" ++ "iron",
                .count = 1,
                .reason = "negative source assertion proving oracle_runner.zig does not reference environ",
                .remover = "none: negative source test",
            },
        },
        .include_tests = true,
        .rule = .{
            .strings_only_in_owners = ENV_3_STRINGS,
        },
    },
    .{
        .id = "ENV-4",
        .added_by = "ENV-Z",
        .scope = &.{""},
        .owners = &.{},
        .include_tests = true,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "setBackend" ++ "SearchPath" },
                    .{ .exact = "g_backend_" ++ "search_path" },
                },
            },
        },
    },
};

test "ENV-Z V6: ENV-1a, ENV-1b, ENV-2, ENV-3, ENV-4 catch every env read/write/lookup/plugin/registry-path bypass outside owners and pass inside owners" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const expectCleanParse = th.expectCleanParse;
    const hasFindingId = th.hasFindingId;
    const findTableRow = th.findTableRow;
    const checkWithEnvRows = th.checkWithEnvRows;
    const a = std.testing.allocator;
    // Strip allowlist entries so fixtures test pure owner enforcement of the production rows.
    var env1a = findTableRow("ENV-1a");
    env1a.allow = &.{};
    var env1b = findTableRow("ENV-1b");
    env1b.allow = &.{};
    var env2 = findTableRow("ENV-2");
    env2.allow = &.{};
    var env3 = findTableRow("ENV-3");
    env3.allow = &.{};
    var env4 = findTableRow("ENV-4");
    env4.allow = &.{};

    const env1a_only = [_]zc.Row{env1a};
    const env1b_only = [_]zc.Row{env1b};
    const env2_only = [_]zc.Row{env2};
    const env3_only = [_]zc.Row{env3};
    const env4_only = [_]zc.Row{env4};

    // V6.1: std.c.getenv outside ENV-1a owners (including tools.zig and CLI mains!) -> ENV-1a hit; inside qsenv -> PASS.
    {
        const src = "const std = @import(\"std\");\npub fn f() ?[*:0]const u8 { return std.c." ++ "get" ++ "env" ++ "(\"FOO\"); }\n";
        try expectCleanParse(a, src);
        var r_bad = try checkWithEnvRows(a, &env1a_only, "packages/quickgroup-ops-host/src/ops.zig", src);
        defer r_bad.deinit(a);
        try std.testing.expect(hasFindingId(&r_bad, "ENV-1a"));

        // S1: spawn helper and CLI mains cannot call std.c.getenv either.
        var r_tools = try checkWithEnvRows(a, &env1a_only, "packages/quickpack/src/tools.zig", src);
        defer r_tools.deinit(a);
        try std.testing.expect(hasFindingId(&r_tools, "ENV-1a"));

        var r_qpk_main = try checkWithEnvRows(a, &env1a_only, "packages/quickpack/src/main.zig", src);
        defer r_qpk_main.deinit(a);
        try std.testing.expect(hasFindingId(&r_qpk_main, "ENV-1a"));

        var r_ok = try checkWithEnvRows(a, &env1a_only, "packages/qsenv/src/qsenv.zig", src);
        defer r_ok.deinit(a);
        try std.testing.expect(!hasFindingId(&r_ok, "ENV-1a"));
    }

    // V6.2: std.posix.getenv outside owners -> ENV-1a hit.
    {
        const src = "const std = @import(\"std\");\npub fn f() ?[]const u8 { return std.posix." ++ "get" ++ "env" ++ "(\"FOO\"); }\n";
        try expectCleanParse(a, src);
        var r_bad = try checkWithEnvRows(a, &env1a_only, "packages/quicksilver-core/pool.zig", src);
        defer r_bad.deinit(a);
        try std.testing.expect(hasFindingId(&r_bad, "ENV-1a"));
    }

    // V6.3: @field(std.c, "getenv") outside owners -> ENV-1a AND ENV-3 hit.
    {
        const src = "const std = @import(\"std\");\npub fn f() ?[*:0]const u8 { return @field(std.c, \"" ++ "get" ++ "env" ++ "\")(\"FOO\"); }\n";
        try expectCleanParse(a, src);
        var r1 = try checkWithEnvRows(a, &env1a_only, "packages/quicksilver-core/types.zig", src);
        defer r1.deinit(a);
        try std.testing.expect(hasFindingId(&r1, "ENV-1a"));

        var r3 = try checkWithEnvRows(a, &env3_only, "packages/quicksilver-core/types.zig", src);
        defer r3.deinit(a);
        try std.testing.expect(hasFindingId(&r3, "ENV-3"));
    }

    // V6.4: Environ.Map parameter outside ENV-1b owners -> ENV-1b hit; inside qpk main.zig / tools.zig -> PASS.
    {
        const src = "const std = @import(\"std\");\npub fn f(m: *const std.process." ++ "Env" ++ "iron" ++ ".Map) void { _ = m; }\n";
        try expectCleanParse(a, src);
        var r_bad = try checkWithEnvRows(a, &env1b_only, "packages/quickdevice/src/probe.zig", src);
        defer r_bad.deinit(a);
        try std.testing.expect(hasFindingId(&r_bad, "ENV-1b"));

        var r_ok = try checkWithEnvRows(a, &env1b_only, "packages/quickpack/src/main.zig", src);
        defer r_ok.deinit(a);
        try std.testing.expect(!hasFindingId(&r_ok, "ENV-1b"));

        var r_tools = try checkWithEnvRows(a, &env1b_only, "packages/quickpack/src/tools.zig", src);
        defer r_tools.deinit(a);
        try std.testing.expect(!hasFindingId(&r_tools, "ENV-1b"));
    }

    // V6.5: extern "c" fn setenv (including inside a test block, include_tests=true) -> ENV-1a hit.
    {
        const src = "extern \"c\" fn " ++ "set" ++ "env" ++ "(n: [*:0]const u8, v: [*:0]const u8, o: c_int) c_int;\ntest \"t\" { _ = " ++ "set" ++ "env" ++ "(\"A\", \"1\", 1); }\n";
        try expectCleanParse(a, src);
        var r_bad = try checkWithEnvRows(a, &env1a_only, "packages/quickdevice/src/tests.zig", src);
        defer r_bad.deinit(a);
        try std.testing.expect(hasFindingId(&r_bad, "ENV-1a"));
    }

    // V6.6: secure_getenv outside owners -> ENV-1a hit.
    {
        const src = "extern \"c\" fn " ++ "secure_get" ++ "env" ++ "(n: [*:0]const u8) ?[*:0]const u8;\npub fn f() ?[*:0]const u8 { return " ++ "secure_get" ++ "env" ++ "(\"A\"); }\n";
        try expectCleanParse(a, src);
        var r_bad = try checkWithEnvRows(a, &env1a_only, "packages/quickgroup-ops-host/src/ops.zig", src);
        defer r_bad.deinit(a);
        try std.testing.expect(hasFindingId(&r_bad, "ENV-1a"));
    }

    // V6.7: @extern(..., .{ .name = "getenv" }) outside owners -> ENV-1a AND ENV-3 hit.
    {
        const src = "pub fn f() *const anyopaque { return @extern(*const anyopaque, .{ .name = \"" ++ "get" ++ "env" ++ "\" }); }\n";
        try expectCleanParse(a, src);
        var r1 = try checkWithEnvRows(a, &env1a_only, "packages/quickgroup-ops-host/src/ops.zig", src);
        defer r1.deinit(a);
        try std.testing.expect(hasFindingId(&r1, "ENV-1a"));

        var r3 = try checkWithEnvRows(a, &env3_only, "packages/quickgroup-ops-host/src/ops.zig", src);
        defer r3.deinit(a);
        try std.testing.expect(hasFindingId(&r3, "ENV-3"));
    }

    // V6.8: "getenv" passed to dlsym and "/proc/self/environ" outside owners -> ENV-3 hit; inside qsenv owner -> PASS.
    {
        const src_dlsym = "pub fn f(h: anytype) void { _ = h.lookup(usize, \"" ++ "get" ++ "env" ++ "\"); }\n";
        try expectCleanParse(a, src_dlsym);
        var r_dlsym = try checkWithEnvRows(a, &env3_only, "packages/quickgroup-ops-host/src/ops.zig", src_dlsym);
        defer r_dlsym.deinit(a);
        try std.testing.expect(hasFindingId(&r_dlsym, "ENV-3"));

        var r_owner = try checkWithEnvRows(a, &env3_only, "packages/qsenv/src/qsenv.zig", src_dlsym);
        defer r_owner.deinit(a);
        try std.testing.expect(!hasFindingId(&r_owner, "ENV-3"));

        const src_proc = "pub const p = \"/proc/self/" ++ "env" ++ "iron" ++ "\";\n";
        try expectCleanParse(a, src_proc);
        var r_proc = try checkWithEnvRows(a, &env3_only, "packages/quickdevice/src/probe.zig", src_proc);
        defer r_proc.deinit(a);
        try std.testing.expect(hasFindingId(&r_proc, "ENV-3"));
    }

    // V6.9: qsenv forbidden in packages/quicksilver-core/backend/ and packages/backends/, allowed in packages/quicksilver-core/config.zig.
    {
        const src_qsenv = "const e = @import(\"" ++ "qs" ++ "env" ++ "\");\npub fn f() void { _ = e; }\n";
        try expectCleanParse(a, src_qsenv);
        var r_be = try checkWithEnvRows(a, &env2_only, "packages/quicksilver-core/backend/metal.zig", src_qsenv);
        defer r_be.deinit(a);
        try std.testing.expect(hasFindingId(&r_be, "ENV-2"));

        var r_pkg_be = try checkWithEnvRows(a, &env2_only, "packages/backends/cuda/src/root.zig", src_qsenv);
        defer r_pkg_be.deinit(a);
        try std.testing.expect(hasFindingId(&r_pkg_be, "ENV-2"));

        var r_cfg = try checkWithEnvRows(a, &env2_only, "packages/quicksilver-core/config.zig", src_qsenv);
        defer r_cfg.deinit(a);
        try std.testing.expect(!hasFindingId(&r_cfg, "ENV-2"));
    }

    // V6.10 (ENV-4): setBackendSearchPath and g_backend_search_path forbidden everywhere in packages/quicksilver-core/.
    {
        const src_setter = "pub fn f(r: anytype) void { r." ++ "setBackend" ++ "SearchPath" ++ "(null); }\n";
        try expectCleanParse(a, src_setter);
        var r_reg = try checkWithEnvRows(a, &env4_only, "packages/quicksilver-core/backend/registry.zig", src_setter);
        defer r_reg.deinit(a);
        try std.testing.expect(hasFindingId(&r_reg, "ENV-4"));

        const src_global = "var " ++ "g_backend_" ++ "search_path" ++ ": ?[]const u8 = null;\npub fn f() ?[]const u8 { return " ++ "g_backend_" ++ "search_path" ++ "; }\n";
        try expectCleanParse(a, src_global);
        var r_cfg_g = try checkWithEnvRows(a, &env4_only, "packages/quicksilver-core/config.zig", src_global);
        defer r_cfg_g.deinit(a);
        try std.testing.expect(hasFindingId(&r_cfg_g, "ENV-4"));

        const src_clean = "pub fn f(c: anytype) !?[]const u8 { return c.backendSearchPath(); }\n";
        try expectCleanParse(a, src_clean);
        var r_ok = try checkWithEnvRows(a, &env4_only, "packages/quicksilver-core/backend/registry.zig", src_clean);
        defer r_ok.deinit(a);
        try std.testing.expect(!hasFindingId(&r_ok, "ENV-4"));
    }

    // V6.11 (ENV-1a): Zig 0.17 std.Io.Threaded.environString and std.process.Environ.getPosix
    // forbidden outside ENV-1a owners (e.g. quickpack runner.zig) and allowed inside qsenv.
    {
        const src_io_env = "const std = @import(\"std\");\npub fn f() ?[:0]const u8 { return std.Io.Threaded.global_single_threaded." ++ "env" ++ "ironString" ++ "(\"HOME\"); }\n";
        try expectCleanParse(a, src_io_env);
        var r_runner = try checkWithEnvRows(a, &env1a_only, "packages/quickpack/src/runner.zig", src_io_env);
        defer r_runner.deinit(a);
        try std.testing.expect(hasFindingId(&r_runner, "ENV-1a"));

        var r_qsenv = try checkWithEnvRows(a, &env1a_only, "packages/qsenv/src/qsenv.zig", src_io_env);
        defer r_qsenv.deinit(a);
        try std.testing.expect(!hasFindingId(&r_qsenv, "ENV-1a"));

        const src_get_posix = "pub fn f(e: anytype) ?[:0]const u8 { return e." ++ "get" ++ "Posix" ++ "(\"HOME\"); }\n";
        try expectCleanParse(a, src_get_posix);
        var r_posix = try checkWithEnvRows(a, &env1a_only, "packages/quickgroup-ops-host/src/ops.zig", src_get_posix);
        defer r_posix.deinit(a);
        try std.testing.expect(hasFindingId(&r_posix, "ENV-1a"));
    }
}

test "live row ENV-3 (D2): comptime qsenv.TABLE names confine non-POSIX env literals to qsenv while os_standard HOME passes" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectSingleFinding = th.expectSingleFinding;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;
    // QPK-BOUNDARY-1 is deleted and subsumed by ENV-3.
    try std.testing.expect(findLiveRow("QPK-BOUNDARY-1") == null);

    var env3 = findLiveRow("ENV-3") orelse return error.MissingEnv3Row;
    env3.allow = &.{};
    const single = [_]zc.Row{env3};

    // Owner (`packages/qsenv/src/qsenv.zig`) passes; non-owner literal `"QPK_DEVICE"` (including
    // hex-escaped) fails ENV-3; `os_standard` `"HOME"` passes outside qsenv.
    var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
    defer st.deinit(a);
    var r: zc.Report = .{};
    defer r.deinit(a);
    try zc.rules.checkBytes(
        a,
        "packages/qsenv/src/qsenv.zig",
        "pub const X = \"\\x51PK_DEVICE\";\n",
        &single,
        NO_ALLOW,
        &st,
        &r,
    );
    try zc.rules.checkBytes(
        a,
        "packages/qsenv/src/tests.zig",
        "pub const Y = \"\\x51PK_ENDPOINT\";\n",
        &single,
        NO_ALLOW,
        &st,
        &r,
    );
    try zc.rules.checkBytes(
        a,
        "packages/quickpack/src/runner.zig",
        "pub fn okHome() []const u8 { return \"HOME\"; }\n",
        &single,
        NO_ALLOW,
        &st,
        &r,
    );
    try zc.rules.checkBytes(
        a,
        "packages/quickpack/src/runner.zig",
        "pub fn bad() []const u8 { return \"\\x51PK_DEVICE\"; }\n",
        &single,
        NO_ALLOW,
        &st,
        &r,
    );
    try st.finalize(a, &single, NO_ALLOW, &r);
    try expectSingleFinding(&r, "ENV-3", 1, 34, "bad");
}
