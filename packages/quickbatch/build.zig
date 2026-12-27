// SPDX-License-Identifier: Apache-2.0

//! Standalone Zig 0.17.1 build for `quickbatch`.
//!
//! Artifacts:
//! - `zig build`        -> installs `libquickbatch.{dylib,so}`, `libquickbatch.a`, and `include/quickbatch.h`
//! - `zig build shared` -> installs `libquickbatch.{dylib,so}` + C header
//! - `zig build static` -> installs `libquickbatch.a` + C header
//! - `zig build test`   -> runs full headless CPU unit tests

const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const qslifecycle_dep = b.dependency("qslifecycle", .{
        .target = target,
        .optimize = optimize,
    });
    const qslifecycle_mod = qslifecycle_dep.module("qslifecycle");

    const quickcache_dep = b.dependency("quickcache", .{
        .target = target,
        .optimize = optimize,
    });
    const quickcache_mod = quickcache_dep.module("quickcache");

    const quickplan_dep = b.dependency("quickplan", .{
        .target = target,
        .optimize = optimize,
    });
    const quickplan_mod = quickplan_dep.module("quickplan");

    const qdev_dep = b.dependency("quickdevice", .{
        .target = target,
        .optimize = optimize,
    });
    const cabi_error_mod = qdev_dep.module("cabi_error");

    const qb_mod = b.addModule("quickbatch", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "qslifecycle", .module = qslifecycle_mod },
            .{ .name = "quickcache", .module = quickcache_mod },
            .{ .name = "quickplan", .module = quickplan_mod },
            .{ .name = "cabi_error", .module = cabi_error_mod },
        },
    });

    const shared_lib = b.addLibrary(.{
        .name = "quickbatch",
        .linkage = .dynamic,
        .root_module = qb_mod,
    });
    const static_lib = b.addLibrary(.{
        .name = "quickbatch",
        .linkage = .static,
        .root_module = qb_mod,
    });

    const install_shared = b.addInstallArtifact(shared_lib, .{});
    const install_static = b.addInstallArtifact(static_lib, .{});
    const install_header = b.addInstallFile(b.path("include/quickbatch.h"), "include/quickbatch.h");

    b.getInstallStep().dependOn(&install_shared.step);
    b.getInstallStep().dependOn(&install_static.step);
    b.getInstallStep().dependOn(&install_header.step);

    const shared_step = b.step("shared", "Build and install libquickbatch shared library and C header");
    shared_step.dependOn(&install_shared.step);
    shared_step.dependOn(&install_header.step);

    const static_step = b.step("static", "Build and install libquickbatch static library and C header");
    static_step.dependOn(&install_static.step);
    static_step.dependOn(&install_header.step);

    const unit_tests = b.addTest(.{
        .name = "quickbatch-unit-test",
        .root_module = qb_mod,
    });
    const run_unit_tests = b.addRunArtifact(unit_tests);

    const suite_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quickbatch", .module = qb_mod },
            .{ .name = "quickcache", .module = quickcache_mod },
            .{ .name = "qslifecycle", .module = qslifecycle_mod },
            .{ .name = "cabi_error", .module = cabi_error_mod },
        },
    });
    suite_mod.addAnonymousImport("quickbatch_header", .{
        .root_source_file = b.path("include/quickbatch.h"),
    });
    const suite_tests = b.addTest(.{
        .name = "quickbatch-test",
        .root_module = suite_mod,
    });
    const run_suite_tests = b.addRunArtifact(suite_tests);

    const test_step = b.step("test", "Run headless CPU unit tests for quickbatch");
    test_step.dependOn(&run_unit_tests.step);
    test_step.dependOn(&run_suite_tests.step);
}
