const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const qsgate_dep = b.dependency("qsgate", .{
        .target = target,
        .optimize = optimize,
    });
    const qsgate_mod = qsgate_dep.module("qsgate");

    const mod = b.addModule("qsyaml", .{
        .root_source_file = b.path("src/qsyaml.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "qsgate", .module = qsgate_mod }},
    });

    const unit_tests = b.addTest(.{
        .name = "qsyaml-unit-test",
        .root_module = mod,
    });
    const tests_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "qsyaml", .module = mod },
            .{ .name = "qsgate", .module = qsgate_mod },
        },
    });
    const suite_tests = b.addTest(.{
        .name = "qsyaml-test",
        .root_module = tests_mod,
    });

    const json_cli_mod = b.createModule(.{
        .root_source_file = b.path("src/json_cli.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "qsyaml", .module = mod }},
    });
    const json_cli_exe = b.addExecutable(.{
        .name = "qsyaml-to-json",
        .root_module = json_cli_mod,
    });
    b.installArtifact(json_cli_exe);
    const json_cli_tests = b.addTest(.{
        .name = "qsyaml-to-json-test",
        .root_module = json_cli_mod,
    });

    const test_step = b.step("test", "Run qsyaml unit and fixture tests");
    test_step.dependOn(&b.addRunArtifact(unit_tests).step);
    test_step.dependOn(&b.addRunArtifact(suite_tests).step);
    test_step.dependOn(&b.addRunArtifact(json_cli_tests).step);
}
