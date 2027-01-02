// SPDX-License-Identifier: Apache-2.0

//! Build of `quickgroup-fusion`, and the one place that makes its modules.

const std = @import("std");
const common_build = @import("quickgroup_common");
const core_build = @import("quicksilver_core");

pub const KERNEL_UNITS = @import("units.zig").KERNEL_UNITS;

/// The kernels of the group that no graph generates, with their Zig layouts. The kernel catalog takes the same module as `addFusion`.
/// `b` owns the new module. `pkg` is the builder of this package, which finds its files.
/// `header` is `quickgroup_common_header`; the rest comes from it, so the types always fit.
pub fn addStandaloneMsl(b: *std.Build, pkg: *std.Build, header: *std.Build.Module) *std.Build.Module {
    const msl = b.createModule(.{
        .root_source_file = pkg.path("msl.zig"),
        .target = header.resolved_target,
        .optimize = header.optimize,
        .imports = &.{
            .{ .name = "op_contract", .module = header.import_table.get("op_contract").? },
            .{ .name = "quickgroup_common_header", .module = header },
        },
    });
    msl.addAnonymousImport("backends.tsv", .{
        .root_source_file = common_build.addBackendsTsv(b, pkg.dependency("quickgroup_common", .{}).builder, common_build.kernelGroup("fusion", pkg, ".")),
    });
    return msl;
}

/// `quicksilver` is the core that the whole program uses. `standalone_msl` comes from `addStandaloneMsl`.
pub fn addFusion(
    b: *std.Build,
    pkg: *std.Build,
    quicksilver: *std.Build.Module,
    standalone_msl: *std.Build.Module,
) *std.Build.Module {
    const quickformats = quicksilver.import_table.get("quickformats").?;
    return b.createModule(.{
        .root_source_file = pkg.path("src/root.zig"),
        .target = quicksilver.resolved_target,
        .optimize = quicksilver.optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = quicksilver },
            .{ .name = "quickformats", .module = quickformats },
            .{ .name = "qsgate", .module = quickformats.import_table.get("qsgate").? },
            .{ .name = "quickgroup_common_header", .module = standalone_msl.import_table.get("quickgroup_common_header").? },
            .{ .name = "quickgroup_fusion_standalone_msl", .module = standalone_msl },
        },
    });
}

/// A test program of this group, or of a group above it: one core, and the math that the shipped library uses.
/// `pkg` is the builder of this package. `root_module` must be a module of its own, not a public one (`useSystemMath`).
pub fn addTest(b: *std.Build, pkg: *std.Build, name: []const u8, root_module: *std.Build.Module) *std.Build.Step.Compile {
    const program = b.addTest(.{ .name = name, .root_module = root_module });
    core_build.useSystemMath(pkg.dependency("quicksilver_core", .{}).builder, program);
    core_build.requireOneCore(program);
    return program;
}

pub fn build(b: *std.Build) void {
    const args = .{ .target = b.standardTargetOptions(.{}), .optimize = b.standardOptimizeOption(.{}) };
    b.addNamedLazyPath("kernels", b.path("kernels"));
    // A core without a kernel catalog: enough for the graphs and the generator. A program with precompiled kernels
    // calls `addFusion` with the core of its catalog.
    const quicksilver = b.dependency("quicksilver_core", args).module("quicksilver");
    const msl = addStandaloneMsl(b, b, b.dependency("quickgroup_common", args).module("quickgroup_common_header"));
    const fusion = addFusion(b, b, quicksilver, msl);
    b.modules.put(b.allocator, b.dupe("quickgroup_fusion_standalone_msl"), msl) catch @panic("OOM");
    b.modules.put(b.allocator, b.dupe("quickgroup_fusion"), fusion) catch @panic("OOM");

    const unit_tests = addTest(b, b, "quickgroup-fusion-unit-test", addFusion(b, b, quicksilver, msl));
    b.step("test", "Run the tests of the graphs, the validator and the generator").dependOn(&b.addRunArtifact(unit_tests).step);
}
