// SPDX-License-Identifier: Apache-2.0

//! Build of `quickgroup-llm-host`, and the one place that makes its module.

const std = @import("std");
const catalog_build = @import("quickgroup_catalog");
const core_build = @import("quicksilver_core");

/// `b` owns the new module. `pkg` is the builder of this package, which finds its files.
/// The catalog, the core and the kernels come from `ops_host`, the module `quickgroup_ops_host`, so the types always fit.
pub fn addLlmHost(b: *std.Build, pkg: *std.Build, ops_host: *std.Build.Module, quickcache: *std.Build.Module) *std.Build.Module {
    const quicksilver = core_build.importOf(ops_host, "quicksilver");
    const metal_units = core_build.importOf(ops_host, "metal_units");
    return b.createModule(.{
        .root_source_file = pkg.path("src/host.zig"),
        .target = quicksilver.resolved_target,
        .optimize = quicksilver.optimize,
        .link_libc = true,
        .sanitize_thread = quicksilver.sanitize_thread,
        .imports = &.{
            .{ .name = "quicksilver", .module = quicksilver },
            .{ .name = "quickcache", .module = quickcache },
            .{ .name = "quickgroup_elem", .module = core_build.importOf(metal_units, "quickgroup_elem") },
            .{ .name = "quickgroup_llm", .module = core_build.importOf(metal_units, "quickgroup_llm") },
            .{ .name = "quickgroup_ops_host", .module = ops_host },
            .{ .name = "op_contract", .module = core_build.importOf(ops_host, "op_contract") },
            .{ .name = "metal_units", .module = metal_units },
            .{ .name = "quickgroup_catalog", .module = core_build.importOf(ops_host, "quickgroup_catalog") },
        },
    });
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const ops_host = b.dependency("quickgroup_ops_host", catalog_build.dependencyArgs(b, target, optimize)).module("quickgroup_ops_host");
    const quickcache = b.dependency("quickcache", .{ .target = target, .optimize = optimize }).module("quickcache");

    b.modules.put(b.allocator, b.dupe("quickgroup_llm_host"), addLlmHost(b, b, ops_host, quickcache)) catch @panic("OOM");

    const tests = b.addTest(.{ .name = "quickgroup-llm-host-test", .root_module = addLlmHost(b, b, ops_host, quickcache) });
    core_build.useSystemMath(b.dependency("quicksilver_core", .{}).builder, tests);
    core_build.requireOneCore(tests);
    b.step("test", "Run the tests inside the files of this package. They need no GPU").dependOn(&b.addRunArtifact(tests).step);
}
