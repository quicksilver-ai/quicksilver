// SPDX-License-Identifier: Apache-2.0

const std = @import("std");

/// Makes the module `mlx_stock_metal`. `b` owns it; `pkg` is the builder of this package, which finds its files.
pub fn addStockMetal(
    b: *std.Build,
    pkg: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = pkg.path("root.zig"),
        .target = target,
        .optimize = optimize,
    });
}

pub fn build(b: *std.Build) void {
    const mod = addStockMetal(b, b, b.standardTargetOptions(.{}), b.standardOptimizeOption(.{}));
    b.modules.put(b.allocator, b.dupe("mlx_stock_metal"), mod) catch @panic("OOM");

    const unit_tests = b.addTest(.{
        .name = "mlx-stock-metal-test",
        .root_module = mod,
    });
    b.step("test", "Check the text in front of a custom kernel against its stored hash").dependOn(&b.addRunArtifact(unit_tests).step);
}
