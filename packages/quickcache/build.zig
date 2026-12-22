// SPDX-License-Identifier: Apache-2.0

//! Standalone Zig 0.17.1 build for `quickcache`.
//!
//! Pure-host KV & recurrent cache ownership package (zero GPU or `quicksilver` core dependencies).

const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const qslifecycle_dep = b.dependency("qslifecycle", .{
        .target = target,
        .optimize = optimize,
    });
    const qslifecycle_mod = qslifecycle_dep.module("qslifecycle");

    const qc_mod = b.addModule("quickcache", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "qslifecycle", .module = qslifecycle_mod },
        },
    });

    const unit_tests = b.addTest(.{
        .name = "quickcache-unit-test",
        .root_module = qc_mod,
    });

    const suite_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quickcache", .module = qc_mod },
            .{ .name = "qslifecycle", .module = qslifecycle_mod },
        },
    });
    const suite_tests = b.addTest(.{
        .name = "quickcache-test",
        .root_module = suite_mod,
    });

    const test_step = b.step("test", "Run headless CPU unit tests for quickcache");
    test_step.dependOn(&b.addRunArtifact(unit_tests).step);
    test_step.dependOn(&b.addRunArtifact(suite_tests).step);
}
