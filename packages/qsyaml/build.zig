const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const mod = b.addModule("qsyaml", .{
        .root_source_file = b.path("src/qsyaml.zig"),
        .target = target,
        .optimize = optimize,
    });

    const unit_tests = b.addTest(.{
        .name = "qsyaml-unit-test",
        .root_module = mod,
    });
    const tests_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "qsyaml", .module = mod }},
    });
    const suite_tests = b.addTest(.{
        .name = "qsyaml-test",
        .root_module = tests_mod,
    });

    const run_unit_tests = b.addRunArtifact(unit_tests);
    const run_suite_tests = b.addRunArtifact(suite_tests);
    // qsyaml-test reads repo/fixture files at run time without declaring them as build inputs,
    // so it must never return a cached pass after a data-only edit.
    run_suite_tests.has_side_effects = true;
    const test_step = b.step("test", "Run qsyaml unit and fixture tests");
    test_step.dependOn(&run_unit_tests.step);
    test_step.dependOn(&run_suite_tests.step);
}
