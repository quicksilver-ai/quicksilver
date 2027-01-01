// SPDX-License-Identifier: Apache-2.0

//! Build of `quickgroup-ops`, and the one place that makes its modules.

const std = @import("std");
const common_build = @import("quickgroup_common");

pub const KERNEL_UNITS = @import("units.zig").KERNEL_UNITS;
/// The generated kernels that the host code launches. The catalog puts only these into a normal build.
pub const USED_KERNELS = @import("ops_kernels.zig").USED_KERNELS ++ @import("mlx_nax_qmm_kernels.zig").USED_KERNELS;

/// `b` owns the new module. `pkg` is the builder of this package, which finds its files.
/// `header` is `quickgroup_common_header`; the rest comes from it, so the types always fit.
pub fn addGroup(b: *std.Build, pkg: *std.Build, header: *std.Build.Module) *std.Build.Module {
    const group = b.createModule(.{
        .root_source_file = pkg.path("root.zig"),
        .target = header.resolved_target,
        .optimize = header.optimize,
        .imports = &.{
            .{ .name = "op_contract", .module = header.import_table.get("op_contract").? },
            .{ .name = "quickgroup_common_header", .module = header },
        },
    });
    const common = pkg.dependency("quickgroup_common", .{ .target = header.resolved_target.?, .optimize = header.optimize.? }).builder;
    group.addAnonymousImport("backends.tsv", .{
        .root_source_file = common_build.addBackendsTsv(b, common, "ops", pkg),
    });
    return group;
}

/// The kernel graphs, for the generator and for tests.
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
    const group = addGroup(b, b, b.dependency("quickgroup_common", args).module("quickgroup_common_header"));
    const graphs = addGraphs(b, b, b.dependency("quickgroup_fusion", args).module("quickgroup_fusion"));
    b.modules.put(b.allocator, b.dupe("quickgroup_ops"), group) catch @panic("OOM");
    b.modules.put(b.allocator, b.dupe("ops_graphs"), graphs) catch @panic("OOM");

    const test_step = b.step("test", "Compile the modules of the group and run the tests inside them");
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .name = "quickgroup-ops-unit-test", .root_module = group })).step);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .name = "ops-graphs-unit-test", .root_module = graphs })).step);
}
