// SPDX-License-Identifier: Apache-2.0

//! Standalone Zig 0.17.1 build for `quickformats`.
//!
//! Steps:
//! - `zig build test` -> runs the headless CPU unit, codec and container tests

const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const fsopen_mod = b.dependency("fsopen", .{ .target = target, .optimize = optimize }).module("fsopen");
    const qsgate_mod = b.dependency("qsgate", .{ .target = target, .optimize = optimize }).module("qsgate");
    const qsyaml_mod = b.dependency("qsyaml", .{ .target = target, .optimize = optimize }).module("qsyaml");

    const mod = b.addModule("quickformats", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "qsgate", .module = qsgate_mod },
            .{ .name = "qsyaml", .module = qsyaml_mod },
        },
    });

    const test_step = b.step("test", "Run headless CPU unit, codec and container tests for quickformats");
    const unit_tests = b.addTest(.{
        .name = "quickformats-unit-test",
        .root_module = mod,
    });
    test_step.dependOn(&b.addRunArtifact(unit_tests).step);

    const suite_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quickformats", .module = mod }},
    });
    const suite_tests = b.addTest(.{
        .name = "quickformats-test",
        .root_module = suite_mod,
    });
    test_step.dependOn(&b.addRunArtifact(suite_tests).step);

    const containers_mod = b.createModule(.{
        .root_source_file = b.path("src/containers_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quickformats", .module = mod }},
    });
    const containers_tests = b.addTest(.{
        .name = "quickformats-containers-test",
        .root_module = containers_mod,
    });
    test_step.dependOn(&b.addRunArtifact(containers_tests).step);
}
