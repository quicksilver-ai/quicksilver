// SPDX-License-Identifier: Apache-2.0

//! Build of `quickgroup-nax-int8`, and the one place that makes its modules.

const std = @import("std");
const fusion_build = @import("quickgroup_fusion");

pub const KERNEL_UNITS = @import("units.zig").KERNEL_UNITS;

/// `b` owns the new module. `pkg` is the builder of this package, which finds its files.
pub fn addGroup(b: *std.Build, pkg: *std.Build, fusion: *std.Build.Module) *std.Build.Module {
    const group = b.createModule(.{
        .root_source_file = pkg.path("src/root.zig"),
        .target = fusion.resolved_target,
        .optimize = fusion.optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quickgroup_fusion", .module = fusion },
            .{ .name = "units", .module = b.createModule(.{ .root_source_file = pkg.path("units.zig") }) },
        },
    });
    for (KERNEL_UNITS) |unit| {
        group.addAnonymousImport(unit, .{ .root_source_file = pkg.path(b.fmt("kernels/{s}", .{unit})) });
    }
    return group;
}

/// The kernel graphs alone, for the generator and for tests.
pub fn addGraphs(b: *std.Build, pkg: *std.Build, fusion: *std.Build.Module) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = pkg.path("src/graphs.zig"),
        .target = fusion.resolved_target,
        .optimize = fusion.optimize,
        .imports = &.{.{ .name = "quickgroup_fusion", .module = fusion }},
    });
}

pub fn build(b: *std.Build) void {
    const args = .{ .target = b.standardTargetOptions(.{}), .optimize = b.standardOptimizeOption(.{}) };
    b.addNamedLazyPath("kernels", b.path("kernels"));
    const fusion = b.dependency("quickgroup_fusion", args).module("quickgroup_fusion");
    const group = addGroup(b, b, fusion);
    b.modules.put(b.allocator, b.dupe("quickgroup_nax_int8"), group) catch @panic("OOM");
    b.modules.put(b.allocator, b.dupe("nax_int8_graphs"), addGraphs(b, b, fusion)) catch @panic("OOM");

    const unit_tests = fusion_build.addTest(b, b.dependency("quickgroup_fusion", args).builder, "quickgroup-nax-int8-unit-test", addGroup(b, b, fusion));
    b.step("test", "Run the tests of the group").dependOn(&b.addRunArtifact(unit_tests).step);
}
