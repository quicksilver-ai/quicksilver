// SPDX-License-Identifier: Apache-2.0

//! Build of `quickgroup-rdna-moe`, and the one place that makes its module.

const std = @import("std");
const common_build = @import("quickgroup_common");
const fusion_build = @import("quickgroup_fusion");

/// `b` owns the new module. `pkg` is the builder of this package, which finds its files.
/// `common` is `quickgroup_common`; it and `fusion` must have the same `quickgroup_common_header`.
pub fn addGroup(b: *std.Build, pkg: *std.Build, common: *std.Build.Module, fusion: *std.Build.Module) *std.Build.Module {
    const group = b.createModule(.{
        .root_source_file = pkg.path("root.zig"),
        .target = common.resolved_target,
        .optimize = common.optimize,
        .imports = &.{
            .{ .name = "quickgroup_common_header", .module = common.import_table.get("quickgroup_common_header").? },
            .{ .name = "quickgroup_common", .module = common },
            .{ .name = "quickformats", .module = fusion.import_table.get("quickformats").? },
            .{ .name = "quickgroup_fusion", .module = fusion },
        },
    });
    group.addAnonymousImport("backends.tsv", .{
        .root_source_file = common_build.addBackendsTsv(b, pkg.dependency("quickgroup_common", .{}).builder, common_build.kernelGroup("rdna_moe", pkg, ".")),
    });
    return group;
}

pub fn build(b: *std.Build) void {
    const args = .{ .target = b.standardTargetOptions(.{}), .optimize = b.standardOptimizeOption(.{}) };
    b.addNamedLazyPath("kernels", b.path("kernels"));
    const common = b.dependency("quickgroup_common", args).module("quickgroup_common");
    const fusion = b.dependency("quickgroup_fusion", args).module("quickgroup_fusion");
    b.modules.put(b.allocator, b.dupe("quickgroup_rdna_moe"), addGroup(b, b, common, fusion)) catch @panic("OOM");

    const unit_tests = fusion_build.addTest(b, b.dependency("quickgroup_fusion", args).builder, "quickgroup-rdna-moe-unit-test", addGroup(b, b, common, fusion));
    b.step("test", "Run the tests of the group").dependOn(&b.addRunArtifact(unit_tests).step);
}
