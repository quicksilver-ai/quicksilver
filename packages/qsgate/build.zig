// SPDX-License-Identifier: Apache-2.0
const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const mod = b.addModule("qsgate", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });

    const unit_tests = b.addTest(.{
        .name = "qsgate-unit-test",
        .root_module = mod,
    });

    const double_free_mod = b.createModule(.{
        .root_source_file = b.path("src/panic_double_free.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "qsgate", .module = mod }},
    });
    const double_free_test = b.addTest(.{
        .name = "qsgate-panic-double-free",
        .root_module = double_free_mod,
    });
    const run_double_free = std.Build.Step.Run.create(b, "run qsgate-panic-double-free");
    run_double_free.addArtifactArg(double_free_test);
    run_double_free.addCheck(.{ .expect_term = .{ .signal = .ABRT } });
    run_double_free.expectStdErrMatch("double free of");

    const alloc_cap_mod = b.createModule(.{
        .root_source_file = b.path("src/panic_alloc_cap.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "qsgate", .module = mod }},
    });
    const alloc_cap_test = b.addTest(.{
        .name = "qsgate-panic-alloc-cap",
        .root_module = alloc_cap_mod,
    });
    const run_alloc_cap = std.Build.Step.Run.create(b, "run qsgate-panic-alloc-cap");
    run_alloc_cap.addArtifactArg(alloc_cap_test);
    run_alloc_cap.addCheck(.{ .expect_term = .{ .signal = .ABRT } });
    run_alloc_cap.expectStdErrMatch("qsgate: run 0 made more than");

    const test_step = b.step("test", "Run qsgate unit and panic-check tests");
    test_step.dependOn(&b.addRunArtifact(unit_tests).step);
    test_step.dependOn(&run_double_free.step);
    test_step.dependOn(&run_alloc_cap.step);
}
