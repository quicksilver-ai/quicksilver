// SPDX-License-Identifier: Apache-2.0
//! Headless conformance tests for `quickgroup-nax`:
//! - Every declared static NAX entry exists uniquely in its single-owner Metal 4.0 unit.
//! - Shared GEMM primitives and split-K/fused templates define their expected implementation symbols.
//! - Host modules (`qs.ops`, `qs.mlx_nax_gemm`, `qs.mlx_nax_sdpa`, `qs.mlx_nax_qmm`) point directly at
//!   the single-owner `quickgroup-nax` bytes.
//! - `backends.tsv` declares every moved unit as Metal-only `.precise`.

const std = @import("std");
const qs = @import("quicksilver");
const kg_nax = @import("quickgroup_nax");
const fusion = @import("quickgroup_fusion");
const nax_graphs = @import("nax_graphs");

fn hasKernelDef(msl: []const u8, entry: []const u8, buf: []u8) !bool {
    const sig = try std.fmt.bufPrint(buf, "kernel void {s}(", .{entry});
    if (std.mem.indexOf(u8, msl, sig) != null) return true;
    const fus_sig = try std.fmt.bufPrint(buf, "QS_KERNEL {s}(", .{entry});
    if (std.mem.indexOf(u8, msl, fus_sig) != null) return true;
    const attr_sig = try std.fmt.bufPrint(buf, "]]\nvoid {s}(", .{entry});
    if (std.mem.indexOf(u8, msl, attr_sig) != null) return true;
    const inst = try std.fmt.bufPrint(buf, "QS_INSTANTIATE_KERNEL(\"{s}\",", .{entry});
    if (std.mem.indexOf(u8, msl, inst) != null) return true;
    const qmm_inst = try std.fmt.bufPrint(buf, "QS_QMM_INSTANTIATE(\"{s}\",", .{entry});
    return std.mem.indexOf(u8, msl, qmm_inst) != null;
}

test "quickgroup-nax: all 65 static NAX entries, manifests, templates, and host bindings are single-owner" {
    try std.testing.expect(!@hasDecl(kg_nax, "NAX_OPS_MSL"));
    try std.testing.expect(!@hasDecl(qs.ops, "NAX_OPS_MSL"));
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.PACKAGE_MANIFEST, "name: quickgroup-nax") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.BACKENDS_MANIFEST, "kernels/qs_nax_ops.metal") == null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.BACKENDS_MANIFEST, "kernels/qs_mlx_nax_gemm.metal\tmetal\tprecise") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.BACKENDS_MANIFEST, "kernels/qs_mlx_nax_gemm_thin.metal\tmetal\tprecise") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.BACKENDS_MANIFEST, "kernels/qs_mlx_nax_gemm_splitk.metal\tmetal\tprecise") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.BACKENDS_MANIFEST, "kernels/qs_mlx_nax_gemm_fused.metal\tmetal\tprecise") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.BACKENDS_MANIFEST, "kernels/qs_mlx_nax_sdpa.metal\tmetal\tprecise") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.BACKENDS_MANIFEST, "kernels/qs_mlx_nax_qmm.metal\tmetal\tprecise") != null);

    // Host modules embed the exact single-owner bytes from quickgroup-nax / metal_units.
    try std.testing.expectEqualStrings(kg_nax.GEMM_THIN_MSL, qs.mlx_nax_gemm.THIN_SOURCE);
    try std.testing.expectEqualStrings(qs.metal_units.get(.qs_mlx_nax_gemm_splitk).source, qs.mlx_nax_gemm.SPLITK_SOURCE);
    try std.testing.expectEqualStrings(qs.metal_units.get(.qs_mlx_nax_gemm_fused).source, qs.mlx_nax_gemm.FUSED_SOURCE);
    try std.testing.expectEqualStrings(qs.metal_units.get(.qs_mlx_nax_splitk_accum).source, qs.mlx_nax_gemm.SPLITK_ACCUM_SOURCE);
    try std.testing.expect(std.mem.startsWith(u8, qs.mlx_nax_gemm.SPLITK_SOURCE, kg_nax.GEMM_COMMON_MSL));
    try std.testing.expect(std.mem.indexOf(u8, qs.mlx_nax_gemm.SPLITK_SOURCE, kg_nax.GEMM_SPLITK_MSL) != null);
    try std.testing.expect(std.mem.startsWith(u8, qs.mlx_nax_gemm.FUSED_SOURCE, kg_nax.GEMM_COMMON_MSL));
    try std.testing.expect(std.mem.indexOf(u8, qs.mlx_nax_gemm.FUSED_SOURCE, kg_nax.GEMM_FUSED_MSL) != null);
    try std.testing.expectEqualStrings(kg_nax.SDPA_MSL, qs.mlx_nax_sdpa.SOURCE);
    try std.testing.expectEqualStrings(kg_nax.QMM_MSL, qs.mlx_nax_qmm.SOURCE);

    // Single-owner AOT precompile table points directly at quickgroup-nax bytes.
    try std.testing.expectEqualStrings(kg_nax.GEMM_THIN_MSL, qs.metal_units.get(.qs_mlx_nax_gemm_thin).source);
    try std.testing.expectEqualStrings(kg_nax.SDPA_MSL, qs.metal_units.get(.qs_mlx_nax_sdpa).source);
    try std.testing.expectEqualStrings(kg_nax.QMM_MSL, qs.metal_units.get(.qs_mlx_nax_qmm).source);

    // Template files contain their shared primitives and entry templates.
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.GEMM_COMMON_MSL, "#define QS_INSTANTIATE_KERNEL") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.GEMM_SPLITK_MSL, "qs_mlx_gemm_splitk_nax_impl") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.GEMM_FUSED_MSL, "qs_mlx_gemm_fused_nax_impl") != null);

    const Unit = struct {
        msl: []const u8,
        entries: []const [:0]const u8,
    };
    const units = [_]Unit{
        .{ .msl = kg_nax.GEMM_THIN_MSL, .entries = &kg_nax.GEMM_THIN_ENTRIES },
        .{ .msl = kg_nax.SDPA_MSL, .entries = &kg_nax.SDPA_ENTRIES },
        .{ .msl = kg_nax.QMM_MSL, .entries = &kg_nax.QMM_ENTRIES },
    };

    var seen = std.StringHashMap(void).init(std.testing.allocator);
    defer seen.deinit();
    var buf: [160]u8 = undefined;
    for (units) |u| {
        for (u.entries) |entry| {
            const gop = try seen.getOrPut(entry);
            try std.testing.expect(!gop.found_existing);
            try std.testing.expect(try hasKernelDef(u.msl, entry, &buf));
        }
    }
    // KGDAG-generated nax_ops entries are precompiled in metal_units (Metal 4.0, mlx_safe & mlx_stock).
    for (kg_nax.NAX_OPS_ENTRIES) |entry| {
        const gop = try seen.getOrPut(entry);
        try std.testing.expect(!gop.found_existing);
        const fu = qs.metal_units.findFusion(entry) orelse return error.MissingGeneratedFusionUnit;
        try std.testing.expect(fu.is_generated);
        try std.testing.expectEqual(qs.metal_units.MetalStd.metal4_0, fu.metal_std);
        try std.testing.expectEqual(@as(usize, 2), fu.modes.len);
        try std.testing.expectEqual(qs.MathMode.mlx_safe, fu.modes[0]);
        try std.testing.expectEqual(qs.MathMode.mlx_stock, fu.modes[1]);
        try std.testing.expect(try hasKernelDef(fu.source, entry, &buf));
    }
    try std.testing.expectEqual(@as(usize, 65), seen.count());
    try std.testing.expect(!try hasKernelDef(kg_nax.SDPA_MSL, "row_reduce", &buf));

    // Pin NaxOpsGemmParams layout and buffer slots to the KGDAG graph ABI.
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(nax_graphs.NaxOpsGemmParams));
    const nt_abi = comptime fusion.params.deriveRootAbiLayout(nax_graphs.graph_nax_bf16_gemm_nt_nax.single, .metal);
    try std.testing.expectEqual(@as(usize, 3), nt_abi.buffers.len);
    try std.testing.expectEqual(@as(u8, 3), nt_abi.params_buffer_index);
    const q4_abi = comptime fusion.params.deriveRootAbiLayout(nax_graphs.graph_nax_q4_g64_gemm_nax_bf16.single, .metal);
    try std.testing.expectEqual(@as(usize, 5), q4_abi.buffers.len);
    try std.testing.expectEqual(@as(u8, 5), q4_abi.params_buffer_index);
}

test "quickgroup-nax: all NAX launch ABI structs are single-owner Zig-generated (#519 D1)" {
    try std.testing.expect(qs.ops.QsGemmParams == kg_nax.QsGemmParams);
    try std.testing.expect(qs.mlx_nax_qmm.QsGemmParams == kg_nax.QsGemmParams);
    try std.testing.expect(qs.mlx_nax_gemm.QsMlxGemmParams == kg_nax.gemm_abi.QsMlxGemmParams);
    try std.testing.expect(qs.mlx_nax_gemm.QsMlxSplitKParams == kg_nax.gemm_abi.QsMlxSplitKParams);
    try std.testing.expect(qs.mlx_nax_gemm.QsMlxSplitKAccumParams == kg_nax.gemm_abi.QsMlxSplitKAccumParams);
    try std.testing.expect(qs.mlx_nax_qmm.QsMlxQmmParams == kg_nax.qmm_abi.QsMlxQmmParams);
    try std.testing.expect(qs.mlx_nax_qmm.QsMlxQmmSplitKAccumParams == kg_nax.qmm_abi.QsMlxQmmSplitKAccumParams);
    try std.testing.expect(qs.mlx_nax_qmm.QsMlxQuantizeRowsParams == kg_nax.qmm_abi.QsMlxQuantizeRowsParams);
    try std.testing.expect(qs.mlx_nax_qmm.QsMlxQmvParams == kg_nax.qmm_abi.QsMlxQmvParams);
    try std.testing.expect(qs.mlx_nax_qmm.QsMlxCopyParams == kg_nax.qmm_abi.QsMlxCopyParams);
    try std.testing.expect(qs.mlx_nax_sdpa.QsMlxAttnParams == kg_nax.sdpa_abi.QsMlxAttnParams);
    try std.testing.expect(qs.mlx_nax_sdpa.QsMlxSplitReduceParams == kg_nax.sdpa_abi.QsMlxSplitReduceParams);

    // Raw `.metal` sources contain zero hand-copied parameter struct definitions.
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.NAX_OPS_SOURCE, "struct QsGemmParams") == null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.GEMM_COMMON_SOURCE, "struct QsMlxGemmParams") == null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.GEMM_COMMON_SOURCE, "struct QsMlxSplitKParams") == null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.GEMM_COMMON_SOURCE, "struct QsMlxSplitKAccumParams") == null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.GEMM_THIN_SOURCE, "struct QsMlxGemmParams") == null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.SPLITK_ACCUM_SOURCE, "struct QsMlxSplitKAccumParams") == null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.QMM_SOURCE, "struct QsMlxQmmParams") == null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.QMM_SOURCE, "struct QsMlxQmvParams") == null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.SDPA_SOURCE, "struct QsMlxAttnParams") == null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.SDPA_SOURCE, "struct QsMlxSplitReduceParams") == null);

    // Assembled MSL carries the generated headers inside the exact required namespaces.
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.NAX_OPS_MSL, kg_nax.shared_abi.MSL_HEADER) != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.GEMM_COMMON_MSL, kg_nax.gemm_abi.COMMON_MSL_HEADER) != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.GEMM_THIN_MSL, kg_nax.gemm_abi.THIN_MSL_HEADER) != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.SPLITK_ACCUM_MSL, kg_nax.gemm_abi.SPLITK_ACCUM_MSL_HEADER) != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.QMM_MSL, kg_nax.qmm_abi.MSL_HEADER) != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.SDPA_MSL, kg_nax.sdpa_abi.MSL_HEADER) != null);
}
