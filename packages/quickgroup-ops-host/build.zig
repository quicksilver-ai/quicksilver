// SPDX-License-Identifier: Apache-2.0

//! Build of `quickgroup-ops-host`, and the one place that makes its modules.

const std = @import("std");
const catalog_build = @import("quickgroup_catalog");
const core_build = @import("quicksilver_core");

/// `b` owns the new module. `pkg` is the builder of this package, which finds its files.
/// The core and the kernels come from `catalog`, the module `quickgroup_catalog`, so the types always fit.
pub fn addOpsHost(b: *std.Build, pkg: *std.Build, catalog: *std.Build.Module) *std.Build.Module {
    const quicksilver = core_build.importOf(catalog, "quicksilver");
    const metal_units = core_build.importOf(catalog, "metal_units");
    return b.createModule(.{
        .root_source_file = pkg.path("src/host.zig"),
        .target = quicksilver.resolved_target,
        .optimize = quicksilver.optimize,
        .link_libc = true,
        .sanitize_thread = quicksilver.sanitize_thread,
        .imports = &.{
            .{ .name = "quicksilver", .module = quicksilver },
            .{ .name = "qsenv", .module = core_build.importOf(quicksilver, "qsenv") },
            .{ .name = "op_contract", .module = core_build.importOf(quicksilver, "op_contract") },
            .{ .name = "quickgroup_ops", .module = core_build.importOf(metal_units, "quickgroup_ops") },
            .{ .name = "quickgroup_nax", .module = core_build.importOf(metal_units, "quickgroup_nax") },
            .{ .name = "metal_units", .module = metal_units },
            .{ .name = "quickgroup_catalog", .module = catalog },
        },
    });
}

/// The only part that `quickmlx` may use: `mlx_*` code must not reach a native operation (#919).
pub fn addOpsMlxAbi(b: *std.Build, pkg: *std.Build, ops_host: *std.Build.Module) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = pkg.path("src/mlx_abi.zig"),
        .imports = &.{.{ .name = "quickgroup_ops_host", .module = ops_host }},
    });
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const catalog = b.dependency("quickgroup_catalog", catalog_build.dependencyArgs(b, target, optimize)).module("quickgroup_catalog");

    const ops_host = addOpsHost(b, b, catalog);
    b.modules.put(b.allocator, b.dupe("quickgroup_ops_host"), ops_host) catch @panic("OOM");
    b.modules.put(b.allocator, b.dupe("quickgroup_ops_mlx_abi"), addOpsMlxAbi(b, b, ops_host)) catch @panic("OOM");

    const tests = b.addTest(.{ .name = "quickgroup-ops-host-test", .root_module = addOpsHost(b, b, catalog) });
    core_build.useSystemMath(b.dependency("quicksilver_core", .{}).builder, tests);
    core_build.requireOneCore(tests);
    b.step("test", "Run the tests inside the files of this package. They need no GPU").dependOn(&b.addRunArtifact(tests).step);
}
