// SPDX-License-Identifier: Apache-2.0

//! Build of `quickgroup-rdna-drafter`, and the one place that makes its module.

const std = @import("std");
const common_build = @import("quickgroup_common");

/// `b` owns the new module. `pkg` is the builder of this package, which finds its files.
/// `common` is `quickgroup_common`; the header comes from it, so the types always fit.
pub fn addGroup(b: *std.Build, pkg: *std.Build, common: *std.Build.Module, quickformats: *std.Build.Module) *std.Build.Module {
    const group = b.createModule(.{
        .root_source_file = pkg.path("root.zig"),
        .target = common.resolved_target,
        .optimize = common.optimize,
        .imports = &.{
            .{ .name = "quickgroup_common_header", .module = common.import_table.get("quickgroup_common_header").? },
            .{ .name = "quickgroup_common", .module = common },
            .{ .name = "quickformats", .module = quickformats },
        },
    });
    group.addAnonymousImport("backends.tsv", .{
        .root_source_file = common_build.addBackendsTsv(b, pkg.dependency("quickgroup_common", .{}).builder, common_build.kernelGroup("rdna_drafter", pkg, ".")),
    });
    return group;
}

pub fn build(b: *std.Build) void {
    const args = .{ .target = b.standardTargetOptions(.{}), .optimize = b.standardOptimizeOption(.{}) };
    b.addNamedLazyPath("kernels", b.path("kernels"));
    const common = b.dependency("quickgroup_common", args).module("quickgroup_common");
    const group = addGroup(b, b, common, b.dependency("quickformats", args).module("quickformats"));
    b.modules.put(b.allocator, b.dupe("quickgroup_rdna_drafter"), group) catch @panic("OOM");

    const unit_tests = b.addTest(.{ .name = "quickgroup-rdna-drafter-unit-test", .root_module = group });
    b.step("test", "Run the tests of the group").dependOn(&b.addRunArtifact(unit_tests).step);
}
