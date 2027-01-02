// SPDX-License-Identifier: Apache-2.0

const std = @import("std");
const catalog_build = @import("quickgroup_catalog");
const core_build = @import("quicksilver_core");
const stock_metal_build = @import("mlx_stock_metal");

/// Makes the module `quickmlx`. `b` owns it; `pkg` is the builder of this package, which finds its files.
/// The core and the kernel catalog come from below `ops_mlx_abi`, so they always belong to the same set.
pub fn addQuickmlx(b: *std.Build, pkg: *std.Build, ops_mlx_abi: *std.Build.Module) *std.Build.Module {
    const catalog = catalogOf(ops_mlx_abi);
    const target = catalog.resolved_target.?;
    const optimize = catalog.optimize.?;
    const quicksilver = core_build.importOf(catalog, "quicksilver");
    const metal_units = core_build.importOf(catalog, "metal_units");
    const op_contract = core_build.importOf(quicksilver, "op_contract");
    return b.createModule(.{
        .root_source_file = pkg.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = catalog.sanitize_thread,
        .imports = &.{
            .{ .name = "quicksilver", .module = quicksilver },
            .{ .name = "fsopen", .module = core_build.importOf(quicksilver, "fsopen") },
            .{ .name = "quickformats", .module = core_build.importOf(quicksilver, "quickformats") },
            .{ .name = "quickgroup_elem", .module = core_build.importOf(metal_units, "quickgroup_elem") },
            // Not `quickgroup_ops_host`: `mlx_*` code must not reach a native operation (#919).
            .{ .name = "quickgroup_ops_mlx_abi", .module = ops_mlx_abi },
            .{ .name = "mlx_stock_metal", .module = stock_metal_build.addStockMetal(b, pkg.dependency("mlx_stock_metal", .{}).builder, target, optimize) },
            .{ .name = "op_contract", .module = op_contract },
            .{ .name = "op_contract_internal", .module = core_build.importOf(op_contract, "op_contract_impl") },
            .{ .name = "raw_encoder_vtable", .module = core_build.importOf(quicksilver, "raw_encoder_vtable") },
            .{ .name = "metal_units", .module = metal_units },
            .{ .name = "quickgroup_catalog", .module = catalog },
            .{ .name = "qs_image_opts", .module = core_build.importOf(quicksilver, "qs_image_opts") },
            .{ .name = "precompiled_metallibs", .module = core_build.importOf(catalog, "precompiled_metallibs") },
        },
    });
}

fn catalogOf(ops_mlx_abi: *std.Build.Module) *std.Build.Module {
    return core_build.importOf(core_build.importOf(ops_mlx_abi, "quickgroup_ops_host"), "quickgroup_catalog");
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const ops_mlx_abi = b.dependency("quickgroup_ops_host", catalog_build.dependencyArgs(b, target, optimize)).module("quickgroup_ops_mlx_abi");
    b.modules.put(b.allocator, b.dupe("quickmlx"), addQuickmlx(b, b, ops_mlx_abi)) catch @panic("OOM");
    b.modules.put(b.allocator, b.dupe("quicksilver"), core_build.importOf(catalogOf(ops_mlx_abi), "quicksilver")) catch @panic("OOM");

    const unit_tests = b.addTest(.{
        .name = "quickmlx-unit-test",
        // Not the public module: `useSystemMath` links a library into it.
        .root_module = addQuickmlx(b, b, ops_mlx_abi),
    });
    core_build.useSystemMath(b.dependency("quicksilver_core", .{}).builder, unit_tests);
    core_build.requireOneCore(unit_tests);
    b.step("test", "Run the unit tests in src/. They need no GPU").dependOn(&b.addRunArtifact(unit_tests).step);
}
