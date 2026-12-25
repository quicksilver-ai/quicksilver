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

fn hasKernelDef(msl: []const u8, entry: []const u8, buf: []u8) !bool {
    const sig = try std.fmt.bufPrint(buf, "kernel void {s}(", .{entry});
    if (std.mem.indexOf(u8, msl, sig) != null) return true;
    const attr_sig = try std.fmt.bufPrint(buf, "]]\nvoid {s}(", .{entry});
    if (std.mem.indexOf(u8, msl, attr_sig) != null) return true;
    const inst = try std.fmt.bufPrint(buf, "QS_INSTANTIATE_KERNEL(\"{s}\",", .{entry});
    if (std.mem.indexOf(u8, msl, inst) != null) return true;
    const qmm_inst = try std.fmt.bufPrint(buf, "QS_QMM_INSTANTIATE(\"{s}\",", .{entry});
    return std.mem.indexOf(u8, msl, qmm_inst) != null;
}

test "quickgroup-nax: all 65 static NAX entries, manifests, templates, and host bindings are single-owner" {
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.PACKAGE_MANIFEST, "name: quickgroup-nax") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.BACKENDS_MANIFEST, "kernels/qs_nax_ops.metal\tmetal\tmlx_safe") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.BACKENDS_MANIFEST, "kernels/qs_mlx_nax_gemm.metal\tmetal\tprecise") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.BACKENDS_MANIFEST, "kernels/qs_mlx_nax_gemm_thin.metal\tmetal\tprecise") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.BACKENDS_MANIFEST, "kernels/qs_mlx_nax_gemm_splitk.metal\tmetal\tprecise") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.BACKENDS_MANIFEST, "kernels/qs_mlx_nax_gemm_fused.metal\tmetal\tprecise") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.BACKENDS_MANIFEST, "kernels/qs_mlx_nax_sdpa.metal\tmetal\tprecise") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.BACKENDS_MANIFEST, "kernels/qs_mlx_nax_qmm.metal\tmetal\tprecise") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.BACKENDS_MANIFEST, "kernels/qs_mxfp.metal\tmetal\tmlx_safe") != null);

    // Host modules embed the exact single-owner bytes from quickgroup-nax / metal_units.
    try std.testing.expectEqualStrings(kg_nax.NAX_OPS_MSL, qs.ops.NAX_OPS_MSL);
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
    try std.testing.expectEqualStrings(kg_nax.MXFP_MSL, qs.mlx_mxfp.SOURCE);

    // Single-owner AOT precompile table points directly at quickgroup-nax bytes.
    try std.testing.expectEqualStrings(kg_nax.NAX_OPS_MSL, qs.metal_units.get(.qs_nax_ops).source);
    try std.testing.expectEqualStrings(kg_nax.GEMM_THIN_MSL, qs.metal_units.get(.qs_mlx_nax_gemm_thin).source);
    try std.testing.expectEqualStrings(kg_nax.SDPA_MSL, qs.metal_units.get(.qs_mlx_nax_sdpa).source);
    try std.testing.expectEqualStrings(kg_nax.QMM_MSL, qs.metal_units.get(.qs_mlx_nax_qmm).source);
    try std.testing.expectEqualStrings(kg_nax.MXFP_MSL, qs.metal_units.get(.qs_mxfp).source);

    // Template files contain their shared primitives and entry templates.
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.GEMM_COMMON_MSL, "#define QS_INSTANTIATE_KERNEL") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.GEMM_SPLITK_MSL, "qs_mlx_gemm_splitk_nax_impl") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.GEMM_FUSED_MSL, "qs_mlx_gemm_fused_nax_impl") != null);

    const Unit = struct {
        msl: []const u8,
        entries: []const [:0]const u8,
    };
    const units = [_]Unit{
        .{ .msl = kg_nax.NAX_OPS_MSL, .entries = &kg_nax.NAX_OPS_ENTRIES },
        .{ .msl = kg_nax.GEMM_THIN_MSL, .entries = &kg_nax.GEMM_THIN_ENTRIES },
        .{ .msl = kg_nax.SDPA_MSL, .entries = &kg_nax.SDPA_ENTRIES },
        .{ .msl = kg_nax.QMM_MSL, .entries = &kg_nax.QMM_ENTRIES },
        .{ .msl = kg_nax.MXFP_MSL, .entries = &kg_nax.MXFP_ENTRIES },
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
    try std.testing.expectEqual(@as(usize, 82), seen.count());
    try std.testing.expect(!try hasKernelDef(kg_nax.SDPA_MSL, "row_reduce", &buf));
}

test "quickgroup-nax: qs_mxfp launch ABI is single-owner Zig-generated into MXFP_MSL (#519 D1)" {
    // Host re-exports are identical types to the single-owner leaf (no second copy).
    try std.testing.expect(qs.mlx_mxfp.QsMxfpDtype == kg_nax.mxfp_abi.QsMxfpDtype);
    try std.testing.expect(qs.mlx_mxfp.QsMxfpQmvParams == kg_nax.mxfp_abi.QsMxfpQmvParams);
    try std.testing.expect(qs.mlx_mxfp.QsMxfpQmmNaxParams == kg_nax.mxfp_abi.QsMxfpQmmNaxParams);
    try std.testing.expect(qs.mlx_mxfp.QsMxfpGatherQmmParams == kg_nax.mxfp_abi.QsMxfpGatherQmmParams);
    try std.testing.expect(qs.mlx_mxfp.QsGemmNtWidenParams == kg_nax.mxfp_abi.QsGemmNtWidenParams);
    try std.testing.expectEqual(@as(usize, 4), kg_nax.mxfp_abi.PARAMS_TYPES.len);

    // Raw `.metal` source contains zero hand-copied parameter struct definitions.
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.MXFP_SOURCE, "struct QsMxfpQmvParams") == null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.MXFP_SOURCE, "struct QsMxfpQmmNaxParams") == null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.MXFP_SOURCE, "struct QsMxfpGatherQmmParams") == null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.MXFP_SOURCE, "struct QsGemmNtWidenParams") == null);

    // Assembled `MXFP_MSL` carries the generated header with structs, static_asserts, and dtype constants.
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.MXFP_MSL, kg_nax.mxfp_abi.MSL_HEADER) != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.MXFP_MSL, "static_assert(sizeof(QsMxfpQmvParams) == 48, \"\");") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.MXFP_MSL, "static_assert(sizeof(QsMxfpQmmNaxParams) == 32, \"\");") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.MXFP_MSL, "static_assert(sizeof(QsMxfpGatherQmmParams) == 48, \"\");") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.MXFP_MSL, "static_assert(sizeof(QsGemmNtWidenParams) == 32, \"\");") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.MXFP_MSL, "__attribute__((unused)) constant constexpr uint QS_MXFP_DTYPE_F32 = 0u;") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.MXFP_MSL, "__attribute__((unused)) constant constexpr uint QS_MXFP_DTYPE_BF16 = 1u;") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_nax.MXFP_MSL, "__attribute__((unused)) constant constexpr uint QS_MXFP_DTYPE_F16 = 2u;") != null);
    try std.testing.expectEqualStrings(kg_nax.MXFP_MSL, qs.metal_units.get(.qs_mxfp).source);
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
