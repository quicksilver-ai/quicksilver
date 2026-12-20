//! Standalone consumer fixture proving Quicksilver's exported modules (`dep.module("quicksilver")`
//! and every named module exported by `quicksilverModules`) compile cleanly both as a local path
//! dependency and as a `.paths`-filtered hash package, and that `createModule` remains deleted.
const std = @import("std");
const qs_build = @import("quicksilver");

comptime {
    if (@hasDecl(qs_build, "createModule")) {
        @compileError("quicksilver build.zig must not re-introduce createModule");
    }
}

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
            .{ .name = "op_contract", .module = qs_dep.module("op_contract") },
            .{ .name = "lifecycle_handle", .module = qs_dep.module("lifecycle_handle") },
            .{ .name = "qsenv", .module = qs_dep.module("qsenv") },
            .{ .name = "quickformats", .module = qs_dep.module("quickformats") },
            .{ .name = "quickgroup_elem", .module = qs_dep.module("quickgroup_elem") },
            .{ .name = "quickgroup_llm", .module = qs_dep.module("quickgroup_llm") },
            .{ .name = "quickgroup_ops", .module = qs_dep.module("quickgroup_ops") },
            .{ .name = "quickgroup_nax", .module = qs_dep.module("quickgroup_nax") },
            .{ .name = "metal_units", .module = qs_dep.module("metal_units") },
        },
    });

    const obj = b.addObject(.{
        .name = "quicksilver-consumer-fixture",
        .root_module = mod,
    });
    b.getInstallStep().dependOn(&obj.step);

    const consumer_tests = b.addTest(.{
        .name = "consumer-precompile-test",
        .root_module = mod,
    });
    const test_step = b.step("test", "Run consumer precompiled metallib verification tests");
    test_step.dependOn(&b.addRunArtifact(consumer_tests).step);

    const audit = qs_build.addGraphAuditStep(b, qs_dep, .{});
    b.getInstallStep().dependOn(audit);
}
