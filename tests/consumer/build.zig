//! Standalone consumer fixture proving Quicksilver's root module (`dep.module("quicksilver")`)
//! compiles cleanly both as a local path dependency and as a `.paths`-filtered hash package.
const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const precompile = b.option(bool, "precompile-metal", "Forward precompile-metal to quicksilver dependency");

    const qs_dep = if (precompile) |pc|
        b.dependency("quicksilver", .{
            .target = target,
            .optimize = optimize,
            .@"precompile-metal" = pc,
        })
    else
        b.dependency("quicksilver", .{
            .target = target,
            .optimize = optimize,
        });

    const mod = b.createModule(.{
        .root_source_file = b.path("main.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_dep.module("quicksilver") },
        },
    });

    const obj = b.addObject(.{
        .name = "quicksilver-consumer-fixture",
        .root_module = mod,
    });
    b.getInstallStep().dependOn(&obj.step);
}
