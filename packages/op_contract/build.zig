// SPDX-License-Identifier: Apache-2.0

const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const internal_mod = b.addModule("op_contract_internal", .{
        .root_source_file = b.path("root.zig"),
        .target = target,
        .optimize = optimize,
    });

    const public_mod = b.addModule("op_contract", .{
        .root_source_file = b.path("public.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "op_contract_impl", .module = internal_mod },
        },
    });

    const unit_tests = b.addTest(.{
        .name = "op-contract-unit-test",
        .root_module = internal_mod,
    });
    const public_tests = b.addTest(.{
        .name = "op-contract-public-test",
        .root_module = public_mod,
    });

    const test_step = b.step("test", "Run op_contract unit tests");
    test_step.dependOn(&b.addRunArtifact(unit_tests).step);
    test_step.dependOn(&b.addRunArtifact(public_tests).step);
}
