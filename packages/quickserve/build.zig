// SPDX-License-Identifier: Apache-2.0

//! Standalone Zig 0.17.1 build for `quickserve`.
//!
//! Artifacts:
//! - `zig build`                   -> installs `zig-out/bin/qsrv`
//! - `zig build test`              -> runs headless CPU unit + fake-engine HTTP loopback tests
//! - `zig build tsan-test`         -> runs quickserve tests under ThreadSanitizer
//! - `zig build quicktok-test`     -> runs quickserve HTTP tests backed by pure-Zig quicktok
//! - `zig build quicktok-tsan-test`-> runs quickserve+quicktok tests under ThreadSanitizer

const std = @import("std");
const quickdevice_build = @import("quickdevice");
const quicktok_build = @import("quicktok");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const adapter_dir = b.option(
        []const u8,
        "quicktok-mlx-serve-dir",
        "Path to materialized mlx_serve_text adapter directory, absolute or relative to packages/quicktok",
    ) orelse quicktok_build.INSTALLED_DIR;

    const test_step = b.step("test", "Run headless CPU unit and loopback HTTP tests for quickserve");
    const tsan_step = b.step("tsan-test", "Run quickserve concurrency tests under ThreadSanitizer");
    const qt_test_step = b.step("quicktok-test", "Run quickserve HTTP tests backed by pure-Zig quicktok");
    const qt_tsan_step = b.step("quicktok-tsan-test", "Run quickserve HTTP tests backed by pure-Zig quicktok under ThreadSanitizer");

    const qt_dep = b.dependency("quicktok", .{ .target = target, .optimize = optimize, .@"quicktok-mlx-serve-dir" = adapter_dir });
    const qt_mod = qt_dep.builder.modules.get("quicktok") orelse {
        // quicktok has no module without the tokenizer code. Ask it for the reason, in its own folder.
        var adapter_err: []const u8 = quicktok_build.MISSING_ADAPTER_MSG;
        _ = quicktok_build.createMlxServeTextModule(qt_dep.builder, adapter_dir, "quickpack.lock", target, optimize, null, &adapter_err);
        const fail = b.addFail(adapter_err);
        b.getInstallStep().dependOn(&fail.step);
        test_step.dependOn(&fail.step);
        tsan_step.dependOn(&fail.step);
        qt_test_step.dependOn(&fail.step);
        qt_tsan_step.dependOn(&fail.step);
        return;
    };

    const fsopen_dep = b.dependency("fsopen", .{ .target = target, .optimize = optimize });
    const qsyaml_dep = b.dependency("qsyaml", .{ .target = target, .optimize = optimize });
    const qsenv_dep = b.dependency("qsenv", .{ .target = target, .optimize = optimize });
    const qsgate_dep = b.dependency("qsgate", .{ .target = target, .optimize = optimize });
    const qdev_dep = b.dependency("quickdevice", .{ .target = target, .optimize = optimize });
    const qe_dep = b.dependency("quickengine", .{ .target = target, .optimize = optimize });
    const qg_dep = b.dependency("quickgrammar", .{ .target = target, .optimize = optimize });
    const qpk_dep = b.dependency("quickpack", .{ .target = target, .optimize = optimize });
    const qst_dep = b.dependency("quickstream", .{ .target = target, .optimize = optimize });
    const qterm_dep = b.dependency("quickterm", .{ .target = target, .optimize = optimize });

    const fsopen_mod = fsopen_dep.module("fsopen");
    const plugin_boundary_mod = fsopen_dep.module("plugin_boundary");
    const qsyaml_mod = qsyaml_dep.module("qsyaml");
    const qsenv_mod = qsenv_dep.module("qsenv");
    const qdev_mod = qdev_dep.module("quickdevice");
    const qe_mod = qe_dep.module("quickengine");
    const qpl_mod = qpk_dep.module("quickpack_lookup");
    const qst_mod = qst_dep.module("quickstream");
    const qterm_mod = qterm_dep.module("quickterm");

    const builtin_recipes_mod = quickdevice_build.addBuiltinRecipesModule(b, "recipes", target, optimize);

    const qs_serve_mod = b.addModule("quickserve", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "plugin_boundary", .module = plugin_boundary_mod },
            .{ .name = "qsyaml", .module = qsyaml_mod },
            .{ .name = "qsenv", .module = qsenv_mod },
            .{ .name = "qsgate", .module = qsgate_dep.module("qsgate") },
            .{ .name = "quickengine", .module = qe_mod },
            .{ .name = "quickgrammar", .module = qg_dep.module("quickgrammar") },
            .{ .name = "quickstream", .module = qst_mod },
            .{ .name = "quicktok", .module = qt_mod },
            .{ .name = "quickdevice", .module = qdev_mod },
            .{ .name = "quickpack_lookup", .module = qpl_mod },
            .{ .name = "quickterm", .module = qterm_mod },
            .{ .name = "builtin_recipes", .module = builtin_recipes_mod },
        },
    });

    const qsrv_build_opts_mod = blk_opts: {
        const gen = b.addSystemCommand(&.{ "/bin/sh", "-c", quickdevice_build.RESOLVE_GIT_REV_SH, "resolve-git-rev.sh", "qsrv" });
        gen.setName("qsrv-build-opts");
        gen.has_side_effects = true;
        gen.addDirectoryArg(b.path("."));
        const out_file = gen.addOutputFileArg("qsrv_build_opts.zig");
        gen.addFileArg(b.path("quickpack.yaml"));
        if (b.option([]const u8, "qsrv-commit", "Override git commit recorded in `qsrv --version`")) |explicit| {
            gen.addArg(explicit);
        }
        break :blk_opts b.createModule(.{
            .root_source_file = out_file,
            .target = target,
            .optimize = optimize,
        });
    };
    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quickserve", .module = qs_serve_mod },
            .{ .name = "quickengine", .module = qe_mod },
            .{ .name = "quickstream", .module = qst_mod },
            .{ .name = "quicktok", .module = qt_mod },
            .{ .name = "quickdevice", .module = qdev_mod },
            .{ .name = "quickpack_lookup", .module = qpl_mod },
            .{ .name = "quickpack_program", .module = qpk_dep.module("quickpack_program") },
            .{ .name = "quickterm", .module = qterm_mod },
            .{ .name = "qsenv", .module = qsenv_mod },
            .{ .name = "qsrv_build_opts", .module = qsrv_build_opts_mod },
        },
    });
    const exe = b.addExecutable(.{
        .name = "qsrv",
        .root_module = exe_mod,
    });
    b.installArtifact(exe);

    const unit_tests = b.addTest(.{
        .name = "quickserve-unit-test",
        .root_module = qs_serve_mod,
    });
    const suite_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quickserve", .module = qs_serve_mod },
            .{ .name = "quickengine", .module = qe_mod },
            .{ .name = "quickstream", .module = qst_mod },
            .{ .name = "quickdevice", .module = qdev_mod },
            .{ .name = "quickpack_lookup", .module = qpl_mod },
            .{ .name = "quickterm", .module = qterm_mod },
            .{ .name = "qsyaml", .module = qsyaml_mod },
            .{ .name = "qsenv", .module = qsenv_mod },
            .{ .name = "fsopen", .module = fsopen_mod },
        },
    });
    const suite_tests = b.addTest(.{
        .name = "quickserve-test",
        .root_module = suite_mod,
    });

    test_step.dependOn(&b.addRunArtifact(unit_tests).step);
    test_step.dependOn(&b.addRunArtifact(suite_tests).step);

    // Every other module leaves `sanitize_thread` unset and takes it from the root of the test, so the suites under
    // ThreadSanitizer use the same modules, and no file belongs to two of them.
    const tsan_suite_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
        .imports = &.{
            .{ .name = "quickserve", .module = qs_serve_mod },
            .{ .name = "quickengine", .module = qe_mod },
            .{ .name = "quickstream", .module = qst_mod },
            .{ .name = "quicktok", .module = qt_mod },
            .{ .name = "quickdevice", .module = qdev_mod },
            .{ .name = "quickpack_lookup", .module = qpl_mod },
            .{ .name = "quickterm", .module = qterm_mod },
            .{ .name = "qsyaml", .module = qsyaml_mod },
            .{ .name = "qsenv", .module = qsenv_mod },
            .{ .name = "fsopen", .module = fsopen_mod },
        },
    });
    const tsan_tests = b.addTest(.{
        .name = "quickserve-tsan-test",
        .root_module = tsan_suite_mod,
    });
    tsan_step.dependOn(&b.addRunArtifact(tsan_tests).step);

    const qt_suite_mod = b.createModule(.{
        .root_source_file = b.path("src/quicktok_tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quickserve", .module = qs_serve_mod },
            .{ .name = "quickengine", .module = qe_mod },
            .{ .name = "quicktok", .module = qt_mod },
        },
    });
    const qt_tests = b.addTest(.{
        .name = "quickserve-quicktok-test",
        .root_module = qt_suite_mod,
    });
    const run_qt = b.addRunArtifact(qt_tests);
    run_qt.has_side_effects = true;
    qt_test_step.dependOn(&run_qt.step);

    const qt_tsan_suite_mod = b.createModule(.{
        .root_source_file = b.path("src/quicktok_tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
        .imports = &.{
            .{ .name = "quickserve", .module = qs_serve_mod },
            .{ .name = "quickengine", .module = qe_mod },
            .{ .name = "quicktok", .module = qt_mod },
        },
    });
    const qt_tsan_tests = b.addTest(.{
        .name = "quickserve-quicktok-tsan-test",
        .root_module = qt_tsan_suite_mod,
    });
    const run_qt_tsan = b.addRunArtifact(qt_tsan_tests);
    run_qt_tsan.has_side_effects = true;
    qt_tsan_step.dependOn(&run_qt_tsan.step);
}
