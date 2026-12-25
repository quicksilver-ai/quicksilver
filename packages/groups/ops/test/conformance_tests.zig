// SPDX-License-Identifier: Apache-2.0
//! Headless conformance tests for `quickgroup-ops`:
//! - Every declared entry exists in its single-owner `.qk.hpp` unit with zero duplicates.
//! - Legacy `src/metal/qs_ops.metal` has been retired (`OPS_MSL` removed from `qs.ops`).
//! - `backends.tsv` declares each unit's Metal-only math mode (`.mlx_safe` for `qs_ops_norm_reduce`, `qs_ops_matmul_mlx`, and `qs_ops_sdpa`; `.precise` for `copy`, `layout`, and `matmul`).

const std = @import("std");
const qs = @import("quicksilver");
const kg_ops = @import("quickgroup_ops");
const fusion = @import("quickgroup_fusion");
const ops_graphs = @import("ops_graphs");

fn hasKernelDef(msl: []const u8, entry: []const u8, buf: []u8) !bool {
    const sig = try std.fmt.bufPrint(buf, "kernel void {s}(", .{entry});
    if (std.mem.indexOf(u8, msl, sig) != null) return true;
    const fus_sig = try std.fmt.bufPrint(buf, "QS_KERNEL {s}(", .{entry});
    if (std.mem.indexOf(u8, msl, fus_sig) != null) return true;
    const inst = try std.fmt.bufPrint(buf, "QS_OPS_INSTANTIATE(\"{s}\",", .{entry});
    return std.mem.indexOf(u8, msl, inst) != null;
}

test "quickgroup-ops: all declared unit entries are unique, present in unit MSL, and legacy OPS_MSL is retired" {
    try std.testing.expect(!@hasDecl(qs.ops, "OPS_MSL"));
    try std.testing.expect(!@hasDecl(kg_ops, "MATMUL_MSL"));
    try std.testing.expect(std.mem.indexOf(u8, kg_ops.PACKAGE_MANIFEST, "name: quickgroup-ops") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_ops.BACKENDS_MANIFEST, "kernels/qs_ops_copy.qk.hpp\tmetal\tprecise") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_ops.BACKENDS_MANIFEST, "kernels/qs_ops_layout.qk.hpp\tmetal\tprecise") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_ops.BACKENDS_MANIFEST, "kernels/qs_ops_norm_reduce.qk.hpp\tmetal\tmlx_safe") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_ops.BACKENDS_MANIFEST, "kernels/qs_ops_matmul_mlx.qk.hpp\tmetal\tmlx_safe") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_ops.BACKENDS_MANIFEST, "kernels/qs_ops_matmul.qk.hpp") == null);
    try std.testing.expect(std.mem.indexOf(u8, kg_ops.BACKENDS_MANIFEST, "kernels/qs_ops_sdpa.qk.hpp\tmetal\tmlx_safe") != null);

    const Unit = struct {
        msl: []const u8,
        entries: []const [:0]const u8,
    };
    const units = [_]Unit{
        .{ .msl = kg_ops.COPY_MSL, .entries = &kg_ops.COPY_ENTRIES },
        .{ .msl = kg_ops.LAYOUT_MSL, .entries = &kg_ops.LAYOUT_ENTRIES },
        .{ .msl = kg_ops.NORM_REDUCE_MSL, .entries = &kg_ops.NORM_REDUCE_ENTRIES },
        .{ .msl = kg_ops.MATMUL_MLX_MSL, .entries = &kg_ops.MATMUL_MLX_ENTRIES },
        .{ .msl = kg_ops.SDPA_MSL, .entries = &kg_ops.SDPA_ENTRIES },
    };

    var seen = std.StringHashMap(void).init(std.testing.allocator);
    defer seen.deinit();
    var expected_total: usize = 0;
    var buf: [160]u8 = undefined;
    for (units) |u| {
        expected_total += u.entries.len;
        for (u.entries) |entry| {
            const gop = try seen.getOrPut(entry);
            try std.testing.expect(!gop.found_existing);
            try std.testing.expect(try hasKernelDef(u.msl, entry, &buf));
        }
    }
    // KGDAG-generated ops matmul entries are precompiled in metal_units in both precise & mlx_stock.
    expected_total += kg_ops.MATMUL_ENTRIES.len;
    for (kg_ops.MATMUL_ENTRIES) |entry| {
        const gop = try seen.getOrPut(entry);
        try std.testing.expect(!gop.found_existing);
        const fu = qs.metal_units.findFusion(entry) orelse return error.MissingGeneratedFusionUnit;
        try std.testing.expect(fu.is_generated);
        try std.testing.expectEqual(qs.metal_units.MetalStd.metal3_2, fu.metal_std);
        try std.testing.expectEqual(@as(usize, 2), fu.modes.len);
        try std.testing.expectEqual(qs.MathMode.precise, fu.modes[0]);
        try std.testing.expectEqual(qs.MathMode.mlx_stock, fu.modes[1]);
        try std.testing.expect(try hasKernelDef(fu.source, entry, &buf));
    }
    try std.testing.expect(expected_total > 0);
    try std.testing.expectEqual(expected_total, seen.count());

    // Pin runtime OpsMatmulParams layout and buffer slot indices to the KGDAG graph ABI.
    try std.testing.expectEqual(@sizeOf(ops_graphs.OpsMatmulParams), @sizeOf(qs.ops.OpsMatmulParams));
    try std.testing.expectEqual(@alignOf(ops_graphs.OpsMatmulParams), @alignOf(qs.ops.OpsMatmulParams));
    const nt_abi = comptime fusion.params.deriveRootAbiLayout(ops_graphs.graph_ops_bf16_gemm_nt.single, .metal);
    try std.testing.expectEqual(@as(usize, 3), nt_abi.buffers.len);
    try std.testing.expectEqual(@as(u8, 3), nt_abi.params_buffer_index);
    const q4_abi = comptime fusion.params.deriveRootAbiLayout(ops_graphs.graph_ops_q4_g64_gemm_bf16.single, .metal);
    try std.testing.expectEqual(@as(usize, 5), q4_abi.buffers.len);
    try std.testing.expectEqual(@as(u8, 5), q4_abi.params_buffer_index);
}

test "quickgroup-ops: qs_ops_abi.h matches Zig leaf byte-for-byte with zero hand structs (#519 D1)" {
    try std.testing.expectEqualStrings(kg_ops.ops_abi.PORTABLE_HEADER, kg_ops.ABI_HEADER_FILE);
    try std.testing.expect(std.mem.indexOf(u8, kg_ops.COPY_SOURCE, "struct QsEmbedParams") == null);
    try std.testing.expect(std.mem.indexOf(u8, kg_ops.LAYOUT_SOURCE, "struct QsBcastElemParams") == null);
    try std.testing.expect(std.mem.indexOf(u8, kg_ops.NORM_REDUCE_SOURCE, "struct QsRmsNormParams") == null);
    try std.testing.expect(std.mem.indexOf(u8, kg_ops.MATMUL_MLX_SOURCE, "struct QsGemmParams") == null);
    try std.testing.expect(std.mem.indexOf(u8, kg_ops.MATMUL_SOURCE, "struct QsGemmParams") == null);
    try std.testing.expect(std.mem.indexOf(u8, kg_ops.SDPA_SOURCE, "struct QsSdpaParams") == null);
    try std.testing.expect(qs.ops.QsGemmParams == kg_ops.ops_abi.QsGemmParams);
    try std.testing.expect(qs.ops.ReduceOp == kg_ops.ops_abi.ReduceOp);
    try std.testing.expect(qs.ops.ElemOp == kg_ops.ops_abi.ElemOp);
}
