// SPDX-License-Identifier: Apache-2.0

//! Standalone Zig 0.17.1 build for `quickdraft`.
//!
//! Artifacts:
//! - `zig build`        -> installs `libquickdraft.{dylib,so}`, `libquickdraft.a`, and `include/quickdraft.h`
//! - `zig build shared` -> installs `libquickdraft.{dylib,so}` + C header
//! - `zig build static` -> installs `libquickdraft.a` + C header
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

    const qdev_dep = b.dependency("quickdevice", .{
        .target = target,
        .optimize = optimize,
    });
    const cabi_error_mod = qdev_dep.module("cabi_error");

    const qd_mod = b.addModule("quickdraft", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "qslifecycle", .module = qslifecycle_mod },
            .{ .name = "cabi_error", .module = cabi_error_mod },
        },
    });

    const shared_lib = b.addLibrary(.{
        .name = "quickdraft",
        .linkage = .dynamic,
        .root_module = qd_mod,
    });
    const static_lib = b.addLibrary(.{
        .name = "quickdraft",
        .linkage = .static,
        .root_module = qd_mod,
    });

    const install_shared = b.addInstallArtifact(shared_lib, .{});
    const install_static = b.addInstallArtifact(static_lib, .{});
    const install_header = b.addInstallFile(b.path("include/quickdraft.h"), "include/quickdraft.h");

    b.getInstallStep().dependOn(&install_shared.step);
    b.getInstallStep().dependOn(&install_static.step);
    b.getInstallStep().dependOn(&install_header.step);

    const shared_step = b.step("shared", "Build and install libquickdraft shared library and C header");
    shared_step.dependOn(&install_shared.step);
    shared_step.dependOn(&install_header.step);

    const static_step = b.step("static", "Build and install libquickdraft static library and C header");
    static_step.dependOn(&install_static.step);
    static_step.dependOn(&install_header.step);

    const unit_tests = b.addTest(.{
        .name = "quickdraft-unit-test",
        .root_module = qd_mod,
    });
    const run_unit_tests = b.addRunArtifact(unit_tests);

    const suite_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quickdraft", .module = qd_mod },
            .{ .name = "qslifecycle", .module = qslifecycle_mod },
            .{ .name = "cabi_error", .module = cabi_error_mod },
        },
    });
    suite_mod.addAnonymousImport("quickdraft_header", .{
        .root_source_file = b.path("include/quickdraft.h"),
    });
    const suite_tests = b.addTest(.{
        .name = "quickdraft-test",
        .root_module = suite_mod,
    });
    const run_suite_tests = b.addRunArtifact(suite_tests);

    const test_step = b.step("test", "Run headless CPU unit tests for quickdraft");
    test_step.dependOn(&run_unit_tests.step);
    test_step.dependOn(&run_suite_tests.step);
}
