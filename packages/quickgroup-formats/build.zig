// SPDX-License-Identifier: Apache-2.0

//! Build of `quickgroup-formats`, and the one place that makes its modules.

const std = @import("std");

/// The kernel sources and their Zig layouts, without the rest of the group: the kernel catalog takes only these.
/// `b` owns the new module. `pkg` is the builder of this package, which finds its files.
/// `header` is `quickgroup_common_header`; the rest comes from it, so the types always fit.
pub fn addMsl(b: *std.Build, pkg: *std.Build, header: *std.Build.Module) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = pkg.path("msl.zig"),
        .target = header.resolved_target,
        .optimize = header.optimize,
        .imports = &.{
            .{ .name = "op_contract", .module = header.import_table.get("op_contract").? },
            .{ .name = "quickgroup_common_header", .module = header },
        },
    });
}

/// `common` and `msl` must have the same `quickgroup_common_header`.
pub fn addGroup(
    b: *std.Build,
    pkg: *std.Build,
    common: *std.Build.Module,
    msl: *std.Build.Module,
    quickformats: *std.Build.Module,
) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = pkg.path("src/root.zig"),
        .target = msl.resolved_target,
        .optimize = msl.optimize,
        .imports = &.{
            .{ .name = "quickgroup_common", .module = common },
            .{ .name = "quickgroup_formats_msl", .module = msl },
            .{ .name = "quickformats", .module = quickformats },
        },
    });
}

pub fn build(b: *std.Build) void {
    const args = .{ .target = b.standardTargetOptions(.{}), .optimize = b.standardOptimizeOption(.{}) };
    b.addNamedLazyPath("kernels", b.path("kernels"));
    const common = b.dependency("quickgroup_common", args);
    const msl = addMsl(b, b, common.module("quickgroup_common_header"));
    const quickformats = b.dependency("quickformats", args).module("quickformats");
    const group = addGroup(b, b, common.module("quickgroup_common"), msl, quickformats);
    b.modules.put(b.allocator, b.dupe("quickgroup_formats_msl"), msl) catch @panic("OOM");
    b.modules.put(b.allocator, b.dupe("quickgroup_formats"), group) catch @panic("OOM");

    const unit_tests = b.addTest(.{ .name = "quickgroup-formats-unit-test", .root_module = group });
    b.step("test", "Run the tests of the group").dependOn(&b.addRunArtifact(unit_tests).step);
}
