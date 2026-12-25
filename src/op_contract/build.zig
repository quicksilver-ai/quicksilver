// SPDX-License-Identifier: Apache-2.0

const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const mod = b.addModule("op_contract", .{
        .root_source_file = b.path("root.zig"),
        .target = target,
        .optimize = optimize,
    });

    const unit_tests = b.addTest(.{
        .name = "op-contract-unit-test",
        .root_module = mod,
    });

    const test_step = b.step("test", "Run op_contract unit tests");
    test_step.dependOn(&b.addRunArtifact(unit_tests).step);
}
