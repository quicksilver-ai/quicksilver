// SPDX-License-Identifier: Apache-2.0

const std = @import("std");
const catalog_build = @import("quickgroup_catalog");
const core_build = @import("quicksilver_core");

/// Makes the module `quickweights`. `b` owns it; `pkg` is the builder of this package, which finds its files.
/// The file readers come from below `quicksilver`, so they always belong to the same set.
pub fn addQuickweights(b: *std.Build, pkg: *std.Build, quicksilver: *std.Build.Module) *std.Build.Module {
    const quickformats = core_build.importOf(quicksilver, "quickformats");
    return b.createModule(.{
        .root_source_file = pkg.path("src/root.zig"),
        .target = quicksilver.resolved_target,
        .optimize = quicksilver.optimize,
        .link_libc = true,
        .sanitize_thread = quicksilver.sanitize_thread,
        .imports = &.{
            .{ .name = "quicksilver", .module = quicksilver },
            .{ .name = "quickformats", .module = quickformats },
            .{ .name = "fsopen", .module = core_build.importOf(quicksilver, "fsopen") },
            .{ .name = "qsyaml", .module = core_build.importOf(quickformats, "qsyaml") },
        },
    });
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    // The core of the catalog, not a core of its own: a program with quickllm in it must hold one core.
    const catalog = b.dependency("quickgroup_catalog", catalog_build.dependencyArgs(b, target, optimize)).module("quickgroup_catalog");
    const quicksilver = core_build.importOf(catalog, "quicksilver");
    const quickweights = addQuickweights(b, b, quicksilver);
    b.modules.put(b.allocator, b.dupe("quickweights"), quickweights) catch @panic("OOM");
    b.modules.put(b.allocator, b.dupe("quicksilver"), quicksilver) catch @panic("OOM");

    const test_step = b.step("test", "Run the tests in src/. They need no GPU");
    const core_pkg = b.dependency("quicksilver_core", .{}).builder;
    const unit_tests = b.addTest(.{
        .name = "quickweights-unit-test",
        // Not the public module: `useSystemMath` links a library into it.
        .root_module = addQuickweights(b, b, quicksilver),
    });
    const suite = b.addTest(.{
        .name = "quickweights-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/tests.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quickweights", .module = quickweights },
                .{ .name = "quicksilver", .module = quicksilver },
                .{ .name = "quickformats", .module = core_build.importOf(quickweights, "quickformats") },
            },
        }),
    });
    for ([_]*std.Build.Step.Compile{ unit_tests, suite }) |program| {
        core_build.useSystemMath(core_pkg, program);
        core_build.requireOneCore(program);
        test_step.dependOn(&b.addRunArtifact(program).step);
    }
}
