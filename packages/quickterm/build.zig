// SPDX-License-Identifier: Apache-2.0

//! Standalone Zig 0.17.1 build for `packages/quickterm` (zero-dependency terminal UI).

const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const quickterm_mod = b.addModule("quickterm", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });

    const tests_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quickterm", .module = quickterm_mod },
        },
    });
    const tests = b.addTest(.{
        .name = "quickterm-test",
        .root_module = tests_mod,
    });
    b.step("test", "Run quickterm unit tests").dependOn(&b.addRunArtifact(tests).step);
}
