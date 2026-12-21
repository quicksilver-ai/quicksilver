//! Standalone Zig 0.17.1 build for `quickserve`.
//!
//! Artifacts:
//! - `zig build`               -> installs `zig-out/bin/qsrv`
//! - `zig build test`          -> runs headless CPU unit + fake-engine HTTP loopback tests
//! - `zig build tsan-test`     -> runs quickserve tests under ThreadSanitizer

const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const fsopen_mod = b.createModule(.{
        .root_source_file = b.path("../fsopen/src/fsopen.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const qe_mod = b.createModule(.{
        .root_source_file = b.path("../quickengine/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const qst_mod = b.createModule(.{
        .root_source_file = b.path("../quickstream/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
        },
    });
    const qt_mod = b.createModule(.{
        .root_source_file = b.path("../quicktok/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
        },
    });

    const qs_serve_mod = b.addModule("quickserve", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "quickengine", .module = qe_mod },
            .{ .name = "quickstream", .module = qst_mod },
            .{ .name = "quicktok", .module = qt_mod },
        },
    });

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
        },
    });
    const suite_tests = b.addTest(.{
        .name = "quickserve-test",
        .root_module = suite_mod,
    });

    const test_step = b.step("test", "Run headless CPU unit and loopback HTTP tests for quickserve");
    test_step.dependOn(&b.addRunArtifact(unit_tests).step);
    test_step.dependOn(&b.addRunArtifact(suite_tests).step);

    const tsan_fsopen_mod = b.createModule(.{
        .root_source_file = b.path("../fsopen/src/fsopen.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
    });
    const tsan_qe_mod = b.createModule(.{
        .root_source_file = b.path("../quickengine/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
    });
    const tsan_qst_mod = b.createModule(.{
        .root_source_file = b.path("../quickstream/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
        .imports = &.{
            .{ .name = "fsopen", .module = tsan_fsopen_mod },
        },
    });
    const tsan_qt_mod = b.createModule(.{
        .root_source_file = b.path("../quicktok/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
        .imports = &.{
            .{ .name = "fsopen", .module = tsan_fsopen_mod },
        },
    });
    const tsan_serve_mod = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
        .imports = &.{
            .{ .name = "fsopen", .module = tsan_fsopen_mod },
            .{ .name = "quickengine", .module = tsan_qe_mod },
            .{ .name = "quickstream", .module = tsan_qst_mod },
            .{ .name = "quicktok", .module = tsan_qt_mod },
        },
    });
    const tsan_suite_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
        .imports = &.{
            .{ .name = "quickserve", .module = tsan_serve_mod },
            .{ .name = "quickengine", .module = tsan_qe_mod },
            .{ .name = "quickstream", .module = tsan_qst_mod },
            .{ .name = "quicktok", .module = tsan_qt_mod },
        },
    });
    const tsan_tests = b.addTest(.{
        .name = "quickserve-tsan-test",
        .root_module = tsan_suite_mod,
    });
    b.step("tsan-test", "Run quickserve concurrency tests under ThreadSanitizer").dependOn(&b.addRunArtifact(tsan_tests).step);

    const quicktok_lib_opt = b.option([]const u8, "quicktok-lib", "Path to built libquicktok.{dylib,so} (required for quicktok-test / quicktok-tsan-test)");
    const qt_test_step = b.step("quicktok-test", "Run quickserve HTTP tests backed by real libquicktok (requires -Dquicktok-lib)");
    const qt_tsan_step = b.step("quicktok-tsan-test", "Run quickserve HTTP tests backed by real libquicktok under ThreadSanitizer (requires -Dquicktok-lib)");
    if (quicktok_lib_opt) |lib_path| {
        const opts = b.addOptions();
        opts.addOption([]const u8, "quicktok_lib_path", lib_path);
        const opts_mod = opts.createModule();

        const qt_suite_mod = b.createModule(.{
            .root_source_file = b.path("src/quicktok_tests.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "quickserve", .module = qs_serve_mod },
                .{ .name = "quickengine", .module = qe_mod },
                .{ .name = "quicktok", .module = qt_mod },
                .{ .name = "quicktok_dylib_opts", .module = opts_mod },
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
                .{ .name = "quickserve", .module = tsan_serve_mod },
                .{ .name = "quickengine", .module = tsan_qe_mod },
                .{ .name = "quicktok", .module = tsan_qt_mod },
                .{ .name = "quicktok_dylib_opts", .module = opts_mod },
            },
        });
        const qt_tsan_tests = b.addTest(.{
            .name = "quickserve-quicktok-tsan-test",
            .root_module = qt_tsan_suite_mod,
        });
        const run_qt_tsan = b.addRunArtifact(qt_tsan_tests);
        run_qt_tsan.has_side_effects = true;
        qt_tsan_step.dependOn(&run_qt_tsan.step);
    } else {
        qt_test_step.dependOn(&b.addFail("-Dquicktok-lib=<path> is required for quicktok-test").step);
        qt_tsan_step.dependOn(&b.addFail("-Dquicktok-lib=<path> is required for quicktok-tsan-test").step);
    }
}
