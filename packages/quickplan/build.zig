// SPDX-License-Identifier: Apache-2.0

//! Standalone Zig 0.17.1 build for `quickplan`.
//!
//! The memory plan of a loaded model. It needs only the standard library.

const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const qp_mod = b.addModule("quickplan", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });

    const suite_tests = b.addTest(.{
        .name = "quickplan-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/tests.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "quickplan", .module = qp_mod }},
        }),
    });

    b.step("test", "Run the unit tests of quickplan").dependOn(&b.addRunArtifact(suite_tests).step);
}
