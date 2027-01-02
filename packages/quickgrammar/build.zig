const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const qsyaml = b.dependency("qsyaml", .{ .target = target, .optimize = optimize });
    const mod = b.addModule("quickgrammar", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "qsyaml", .module = qsyaml.module("qsyaml") }},
    });
    b.step("test", "Run the unit tests of the JSON token mask")
        .dependOn(&b.addRunArtifact(b.addTest(.{ .name = "quickgrammar-test", .root_module = mod })).step);
}
