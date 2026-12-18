const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const mod = b.addModule("fsopen", .{
        .root_source_file = b.path("src/fsopen.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });

    const tests_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "fsopen", .module = mod }},
    });
    const suite_tests = b.addTest(.{
        .name = "fsopen-test",
        .root_module = tests_mod,
    });

    const test_step = b.step("test", "Run fsopen unit tests");
    test_step.dependOn(&b.addRunArtifact(suite_tests).step);
}
