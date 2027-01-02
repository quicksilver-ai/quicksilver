// SPDX-License-Identifier: Apache-2.0

const std = @import("std");
const catalog_build = @import("quickgroup_catalog");
const core_build = @import("quicksilver_core");

/// Makes the module `quickquant`. `b` owns it; `pkg` is the builder of this package, which finds its files.
/// The core and the file readers come from below `quickweights`, so they always belong to the same set.
pub fn addQuickquant(b: *std.Build, pkg: *std.Build, quickweights: *std.Build.Module) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = pkg.path("src/root.zig"),
        .target = quickweights.resolved_target,
        .optimize = quickweights.optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "fsopen", .module = core_build.importOf(quickweights, "fsopen") },
            .{ .name = "quicksilver", .module = core_build.importOf(quickweights, "quicksilver") },
            .{ .name = "quickformats", .module = core_build.importOf(quickweights, "quickformats") },
            .{ .name = "quickweights", .module = quickweights },
        },
    });
}

/// Makes the command `qquant`.
pub fn addQquant(b: *std.Build, pkg: *std.Build, quickquant: *std.Build.Module) *std.Build.Step.Compile {
    return b.addExecutable(.{
        .name = "qquant",
        .root_module = b.createModule(.{
            .root_source_file = pkg.path("src/main.zig"),
            .target = quickquant.resolved_target,
            .optimize = quickquant.optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "fsopen", .module = core_build.importOf(quickquant, "fsopen") },
                .{ .name = "quickweights", .module = core_build.importOf(quickquant, "quickweights") },
                .{ .name = "quickquant", .module = quickquant },
            },
        }),
    });
}

/// Makes the root module of the tests in `src/tests.zig`.
pub fn addTestModule(b: *std.Build, pkg: *std.Build, quickquant: *std.Build.Module) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = pkg.path("src/tests.zig"),
        .target = quickquant.resolved_target,
        .optimize = quickquant.optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = core_build.importOf(quickquant, "quicksilver") },
            .{ .name = "quickformats", .module = core_build.importOf(quickquant, "quickformats") },
            .{ .name = "quickweights", .module = core_build.importOf(quickquant, "quickweights") },
            .{ .name = "quickquant", .module = quickquant },
        },
    });
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const quickweights = b.dependency("quickweights", catalog_build.dependencyArgs(b, target, optimize)).module("quickweights");
    const quickquant = addQuickquant(b, b, quickweights);
    b.modules.put(b.allocator, b.dupe("quickquant"), quickquant) catch @panic("OOM");

    const qquant = b.addInstallArtifact(addQquant(b, b, quickquant), .{});
    b.step("qquant", "Build the command qquant").dependOn(&qquant.step);

    const tests = b.addTest(.{ .name = "quickquant-test", .root_module = addTestModule(b, b, quickquant) });
    core_build.useSystemMath(b.dependency("quicksilver_core", .{}).builder, tests);
    core_build.requireOneCore(tests);
    b.step("test", "Run the tests in src/tests.zig. They need no GPU").dependOn(&b.addRunArtifact(tests).step);
}
