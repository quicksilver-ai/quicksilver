// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-nax-bf16` — Composable Apple Metal 4.0 NAX BF16 MatmulCore and dense/quantized
//! swappable weight-loader architecture.

const std = @import("std");
const kg_common = @import("quickgroup_common");
const fusion = @import("quickgroup_fusion");

pub const NAX_BF16_CORE_SOURCE: []const u8 = @embedFile("nax_bf16_matmul_core.qkh.hpp");
pub const NAX_BF16_MLX_AFFINE_LOADERS_SOURCE: []const u8 = @embedFile("nax_bf16_mlx_affine_loaders.qkh.hpp");
pub const NAX_BF16_EPILOGUES_SOURCE: []const u8 = @embedFile("nax_bf16_epilogues.qkh.hpp");
pub const NAX_BF16_FORMATS_LOADERS_SOURCE: []const u8 = @embedFile("nax_bf16_formats_loaders.qkh.hpp");
pub const BACKENDS_TSV: []const u8 = @embedFile("backends.tsv");

pub const EXPECTED_DEV_GRAPH_COUNT: usize = 13;
pub const EXPECTED_AOT_GRAPH_COUNT: usize = 13;

pub const graph_gemm_nt_bf16 = fusion.graphs.graph_nax_bf16_gemm_nt_bf16;
pub const graph_gemm_nn_bf16 = fusion.graphs.graph_nax_bf16_gemm_nn_bf16;
pub const graph_gemm_q4_g64_bf16 = fusion.graphs.graph_nax_bf16_gemm_q4_g64_bf16;
pub const graph_gemm_q8_g64_bf16 = fusion.graphs.graph_nax_bf16_gemm_q8_g64_bf16;
pub const graph_gemm_q2_g64_bf16 = fusion.graphs.graph_nax_bf16_gemm_q2_g64_bf16;
pub const graph_gemm_nt_residual_bf16 = fusion.graphs.graph_nax_bf16_gemm_nt_residual_bf16;
pub const graph_gemm_nt_bias_bf16 = fusion.graphs.graph_nax_bf16_gemm_nt_bias_bf16;
pub const graph_gemm_q4_g64_residual_bf16 = fusion.graphs.graph_nax_bf16_gemm_q4_g64_residual_bf16;
pub const graph_gemm_q4_g64_silu_bf16 = fusion.graphs.graph_nax_bf16_gemm_q4_g64_silu_bf16;
pub const graph_gemm_fp8_e4m3_bf16 = fusion.graphs.graph_nax_bf16_gemm_fp8_e4m3_bf16;
pub const graph_gemm_q4_0_bf16 = fusion.graphs.graph_nax_bf16_gemm_q4_0_bf16;
pub const graph_gemm_q8_0_bf16 = fusion.graphs.graph_nax_bf16_gemm_q8_0_bf16;
pub const graph_gemm_mxfp4_bf16 = fusion.graphs.graph_nax_bf16_gemm_mxfp4_bf16;
pub const NaxBf16GemmParams = fusion.graphs.NaxBf16GemmParams;

/// Single-owner Metal dispatch geometry for `NaxBf16MatmulCore` (zero defaults).
pub const LaunchGeometry = struct {
    grid_x: u32,
    grid_y: u32,
    grid_z: u32,
    tg_x: u32,
    tg_y: u32,
    tg_z: u32,
};

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

/// Compute exact Metal threadgroup grid and threadgroup dimensions for any `NaxBf16MatmulCore` tile.
pub fn launchGeometry(tile: fusion.contract.MatmulTileConfig, m: u32, n: u32) LaunchGeometry {
    const tm = ceilDiv(m, @as(u32, tile.bm));
    const tn = ceilDiv(n, @as(u32, tile.bn));
    const tg_x: u32 = @as(u32, tile.nsg) * 32;
    if (tile.swz > 0) {
        return .{
            .grid_x = tm * tn * @as(u32, tile.split_k),
            .grid_y = 1,
            .grid_z = 1,
            .tg_x = tg_x,
            .tg_y = 1,
            .tg_z = 1,
        };
    }
    return .{
        .grid_x = tn,
        .grid_y = tm,
        .grid_z = @as(u32, tile.split_k),
        .tg_x = tg_x,
        .tg_y = 1,
        .tg_z = 1,
    };
}

comptime {
    if (@sizeOf(NaxBf16GemmParams) != 12) @compileError("NaxBf16GemmParams ABI size mismatch");
    if (@offsetOf(NaxBf16GemmParams, "m_dim") != 0) @compileError("NaxBf16GemmParams.m_dim offset mismatch");
    if (@offsetOf(NaxBf16GemmParams, "n_dim") != 4) @compileError("NaxBf16GemmParams.n_dim offset mismatch");
    if (@offsetOf(NaxBf16GemmParams, "k_dim") != 8) @compileError("NaxBf16GemmParams.k_dim offset mismatch");
}

test "quickgroup-nax-bf16: zero defaults on exported contract and ABI structs" {
    inline for (.{ LaunchGeometry, NaxBf16GemmParams, fusion.contract.Bf16TileLayout }) |T| {
        const si = @typeInfo(T).@"struct";
        inline for (si.field_attrs) |fa| {
            try std.testing.expect(fa.default_value_ptr == null);
        }
    }
}

test "quickgroup-nax-bf16: NT and NN graphs validate on Metal, refuse non-Metal, and follow global MathOrder" {
    try std.testing.expectEqual(@as(?fusion.contract.MathMode, null), fusion.contract.groupMathMode(.nax_bf16));
    try std.testing.expectEqual(fusion.contract.KernelGroup.nax_bf16, fusion.graphs.graphGroup("nax_bf16_gemm_nt_bf16"));
    try std.testing.expectEqual(fusion.contract.KernelGroup.nax_bf16, fusion.graphs.graphGroup("nax_bf16_gemm_nn_bf16"));

    var dev_nax_bf16: usize = 0;
    inline for (fusion.graphs.DEVICE_SMOKE_GRAPHS) |entry| {
        if (entry.group == .nax_bf16) dev_nax_bf16 += 1;
    }
    try std.testing.expectEqual(EXPECTED_DEV_GRAPH_COUNT, dev_nax_bf16);

    var aot_nax_bf16: usize = 0;
    inline for (fusion.graphs.PHASE1_AOT_MATRIX) |entry| {
        if (entry.group == .nax_bf16) aot_nax_bf16 += 1;
    }
    try std.testing.expectEqual(EXPECTED_AOT_GRAPH_COUNT, aot_nax_bf16);

    inline for (.{ graph_gemm_nt_bf16, graph_gemm_nn_bf16 }) |g| {
        switch (fusion.tree.validateGraph(g, .fast_lossless, .metal)) {
            .ok => {},
            .err => return error.UnexpectedValidationFailure,
        }
        inline for (.{ fusion.contract.BackendKind.cuda, fusion.contract.BackendKind.hip, fusion.contract.BackendKind.rdna4_hsa }) |be| {
            switch (fusion.tree.checkBackendAvailability(g, be)) {
                .missing => {},
                .ok => return error.ExpectedMetalOnlyRefusal,
            }
        }
    }
}

test "quickgroup-nax-bf16: ABI layout, codegen Binding::Tile traits, and identity k_fold" {
    const nt_root = graph_gemm_nt_bf16.single;
    const nn_root = graph_gemm_nn_bf16.single;

    const nt_abi = comptime fusion.params.deriveRootAbiLayout(nt_root, .metal);
    const nn_abi = comptime fusion.params.deriveRootAbiLayout(nn_root, .metal);

    try std.testing.expectEqual(@as(usize, 12), nt_abi.params_size);
    try std.testing.expectEqual(@as(usize, 3), nt_abi.buffers.len);
    try std.testing.expectEqualStrings("x_in", nt_abi.buffers[0].name);
    try std.testing.expectEqual(@as(u8, 0), nt_abi.buffers[0].index);
    try std.testing.expectEqualStrings("w_in", nt_abi.buffers[1].name);
    try std.testing.expectEqual(@as(u8, 1), nt_abi.buffers[1].index);
    try std.testing.expectEqualStrings("y_out", nt_abi.buffers[2].name);
    try std.testing.expectEqual(@as(u8, 2), nt_abi.buffers[2].index);
    try std.testing.expectEqual(@as(u8, 3), nt_abi.params_buffer_index);
    try std.testing.expectEqual(nt_abi.params_size, nn_abi.params_size);
    try std.testing.expectEqual(nt_abi.buffers.len, nn_abi.buffers.len);

    const nt_hdr = try fusion.codegen.emitRootHeaderBody(std.testing.allocator, nt_root, nt_abi, .fast_lossless, .metal);
    defer std.testing.allocator.free(nt_hdr);
    try std.testing.expect(std.mem.indexOf(u8, nt_hdr, "QS_STATIC_CONSTEXPR bool TRANSPOSE_B = true;") != null);
    try std.testing.expect(std.mem.indexOf(u8, nt_hdr, "QS_STATIC_CONSTEXPR bool ALIGN_M = false;") != null);
    try std.testing.expect(std.mem.indexOf(u8, nt_hdr, "QS_STATIC_CONSTEXPR bool ALIGN_N = false;") != null);
    try std.testing.expect(std.mem.indexOf(u8, nt_hdr, "QS_STATIC_CONSTEXPR bool ALIGN_K = false;") != null);
    try std.testing.expect(std.mem.indexOf(u8, nt_hdr, "QS_STATIC_CONSTEXPR qs_u32 BM = 64u;") != null);
    try std.testing.expect(std.mem.indexOf(u8, nt_hdr, "QS_STATIC_CONSTEXPR qs_u32 BN = 64u;") != null);
    try std.testing.expect(std.mem.indexOf(u8, nt_hdr, "QS_STATIC_CONSTEXPR qs_u32 FG = 32u;") != null);
    try std.testing.expect(std.mem.indexOf(u8, nt_hdr, "QS_STATIC_CONSTEXPR qs_u32 NSG = 4u;") != null);
    try std.testing.expect(std.mem.indexOf(u8, nt_hdr, "QS_STATIC_CONSTEXPR qs_u32 WM = 2u;") != null);
    try std.testing.expect(std.mem.indexOf(u8, nt_hdr, "QS_STATIC_CONSTEXPR qs_u32 WN = 2u;") != null);
    try std.testing.expect(std.mem.indexOf(u8, nt_hdr, "KS_IN_TG") == null);
    try std.testing.expect(std.mem.indexOf(u8, nt_hdr, "::QsIdentityHook") != null);

    const nn_hdr = try fusion.codegen.emitRootHeaderBody(std.testing.allocator, nn_root, nn_abi, .fast_lossless, .metal);
    defer std.testing.allocator.free(nn_hdr);
    try std.testing.expect(std.mem.indexOf(u8, nn_hdr, "QS_STATIC_CONSTEXPR bool TRANSPOSE_B = false;") != null);
    try std.testing.expect(std.mem.indexOf(u8, nn_hdr, "QS_STATIC_CONSTEXPR qs_u32 WM = 2u;") != null);
    try std.testing.expect(std.mem.indexOf(u8, nn_hdr, "QS_STATIC_CONSTEXPR qs_u32 WN = 2u;") != null);
    try std.testing.expect(std.mem.indexOf(u8, nn_hdr, "KS_IN_TG") == null);
    try std.testing.expect(std.mem.indexOf(u8, nn_hdr, "::QsIdentityHook") != null);

    // Single-owner guarantee: INT8 MatmulCore graphs must emit ZERO BF16-only Tile traits.
    const i8_root = fusion.graphs.graph_nax_gemm_i8_b256f_bf16.single;
    const i8_abi = comptime fusion.params.deriveRootAbiLayout(i8_root, .metal);
    const i8_hdr = try fusion.codegen.emitRootHeaderBody(std.testing.allocator, i8_root, i8_abi, .fast_lossless, .metal);
    defer std.testing.allocator.free(i8_hdr);
    try std.testing.expect(std.mem.indexOf(u8, i8_hdr, "TRANSPOSE_B") == null);
    try std.testing.expect(std.mem.indexOf(u8, i8_hdr, "ALIGN_M") == null);
    try std.testing.expect(std.mem.indexOf(u8, i8_hdr, "WM =") == null);
    try std.testing.expect(std.mem.indexOf(u8, i8_hdr, "WN =") == null);
    try std.testing.expect(std.mem.indexOf(u8, i8_hdr, "KS_IN_TG") == null);
}

test "quickgroup-nax-bf16: launchGeometry and embedded kernel hygiene" {
    const nt_tile = graph_gemm_nt_bf16.single.matmul.tile_config;

    const g_aligned = launchGeometry(nt_tile, 64, 128);
    try std.testing.expectEqual(@as(u32, 2), g_aligned.grid_x);
    try std.testing.expectEqual(@as(u32, 1), g_aligned.grid_y);
    try std.testing.expectEqual(@as(u32, 1), g_aligned.grid_z);
    try std.testing.expectEqual(@as(u32, 128), g_aligned.tg_x);

    const g_odd = launchGeometry(nt_tile, 37, 71);
    try std.testing.expectEqual(@as(u32, 2), g_odd.grid_x);
    try std.testing.expectEqual(@as(u32, 1), g_odd.grid_y);
    try std.testing.expectEqual(@as(u32, 128), g_odd.tg_x);

    const g_m1 = launchGeometry(nt_tile, 1, 64);
    try std.testing.expectEqual(@as(u32, 1), g_m1.grid_x);
    try std.testing.expectEqual(@as(u32, 1), g_m1.grid_y);

    var swz_tile = nt_tile;
    swz_tile.swz = 2;
    const g_swz = launchGeometry(swz_tile, 129, 193);
    try std.testing.expectEqual(@as(u32, 3 * 4), g_swz.grid_x);
    try std.testing.expectEqual(@as(u32, 1), g_swz.grid_y);

    try std.testing.expect(std.mem.indexOf(u8, NAX_BF16_CORE_SOURCE, "struct NaxBf16MatmulCore") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_BF16_CORE_SOURCE, "struct NaxBf16ActLoader") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_BF16_CORE_SOURCE, "struct Bf16DenseWeightLoader") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_BF16_CORE_SOURCE, "struct NaxBf16StoreBf16") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_BF16_CORE_SOURCE, "QS_FP_CONTRACT_ON") == null);
    try std.testing.expect(std.mem.indexOf(u8, BACKENDS_TSV, "kernels/nax_bf16_matmul_core.qkh.hpp\tmetal\tprecise") != null);
    try std.testing.expect(std.mem.indexOf(u8, BACKENDS_TSV, "kernels/nax_bf16_mlx_affine_loaders.qkh.hpp\tmetal\tprecise") != null);
    try std.testing.expect(std.mem.indexOf(u8, BACKENDS_TSV, "kernels/nax_bf16_epilogues.qkh.hpp\tmetal\tprecise") != null);
    try std.testing.expect(std.mem.indexOf(u8, BACKENDS_TSV, "kernels/nax_bf16_formats_loaders.qkh.hpp\tmetal\tprecise") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_BF16_MLX_AFFINE_LOADERS_SOURCE, "struct MlxAffineQ4G64WeightLoader") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_BF16_MLX_AFFINE_LOADERS_SOURCE, "struct MlxAffineQ8G64WeightLoader") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_BF16_MLX_AFFINE_LOADERS_SOURCE, "struct MlxAffineQ2G64WeightLoader") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_BF16_MLX_AFFINE_LOADERS_SOURCE, "QS_FP_CONTRACT_ON") == null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_BF16_EPILOGUES_SOURCE, "struct NaxBf16ResidualAddStore") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_BF16_EPILOGUES_SOURCE, "struct NaxBf16BiasAddStore") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_BF16_EPILOGUES_SOURCE, "struct NaxBf16SiluStore") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_BF16_EPILOGUES_SOURCE, "QS_FP_CONTRACT_ON") == null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_BF16_FORMATS_LOADERS_SOURCE, "struct Fp8E4m3WeightLoader") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_BF16_FORMATS_LOADERS_SOURCE, "struct GgufQ40WeightLoader") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_BF16_FORMATS_LOADERS_SOURCE, "struct GgufQ80WeightLoader") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_BF16_FORMATS_LOADERS_SOURCE, "struct Mxfp4WeightLoader") != null);
    // Single-owner GGUF Q4_0 / Q8_0 decode helpers live in qs_kernel.h (shared with quickgroup-formats).
    try std.testing.expect(std.mem.indexOf(u8, NAX_BF16_FORMATS_LOADERS_SOURCE, "qs_gguf_q4_0_decode_pair(") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_BF16_FORMATS_LOADERS_SOURCE, "qs_gguf_q8_0_decode_val(") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_BF16_FORMATS_LOADERS_SOURCE, "qs_fmt_read_u16_le_unaligned") == null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_BF16_FORMATS_LOADERS_SOURCE, "QS_FP_CONTRACT_ON") == null);
    try std.testing.expect(kg_common.QS_KERNEL_HEADER.len > 0);
}

test "quickgroup-nax-bf16: swappable MLX affine Q4/Q8/Q2 weight loaders validate, share ABI, and emit Tile FG=32" {
    const quant_graphs = .{
        .{ .g = graph_gemm_q4_g64_bf16, .id = "nax_bf16_gemm_q4_g64_bf16", .sym = "MlxAffineQ4G64WeightLoader" },
        .{ .g = graph_gemm_q8_g64_bf16, .id = "nax_bf16_gemm_q8_g64_bf16", .sym = "MlxAffineQ8G64WeightLoader" },
        .{ .g = graph_gemm_q2_g64_bf16, .id = "nax_bf16_gemm_q2_g64_bf16", .sym = "MlxAffineQ2G64WeightLoader" },
    };

    inline for (quant_graphs) |entry| {
        try std.testing.expectEqual(fusion.contract.KernelGroup.nax_bf16, fusion.graphs.graphGroup(entry.id));
        switch (fusion.tree.validateGraph(entry.g, .fast_lossless, .metal)) {
            .ok => {},
            .err => return error.UnexpectedValidationFailure,
        }
        inline for (.{ fusion.contract.BackendKind.cuda, fusion.contract.BackendKind.hip, fusion.contract.BackendKind.rdna4_hsa }) |be| {
            switch (fusion.tree.checkBackendAvailability(entry.g, be)) {
                .missing => {},
                .ok => return error.ExpectedMetalOnlyRefusal,
            }
        }

        const abi = comptime fusion.params.deriveRootAbiLayout(entry.g.single, .metal);
        try std.testing.expectEqual(@as(usize, 12), abi.params_size);
        try std.testing.expectEqual(@as(usize, 5), abi.buffers.len);
        try std.testing.expectEqualStrings("x_in", abi.buffers[0].name);
        try std.testing.expectEqual(@as(u8, 0), abi.buffers[0].index);
        try std.testing.expectEqualStrings("w_q", abi.buffers[1].name);
        try std.testing.expectEqual(@as(u8, 1), abi.buffers[1].index);
        try std.testing.expectEqualStrings("w_scales", abi.buffers[2].name);
        try std.testing.expectEqual(@as(u8, 2), abi.buffers[2].index);
        try std.testing.expectEqualStrings("w_biases", abi.buffers[3].name);
        try std.testing.expectEqual(@as(u8, 3), abi.buffers[3].index);
        try std.testing.expectEqualStrings("y_out", abi.buffers[4].name);
        try std.testing.expectEqual(@as(u8, 4), abi.buffers[4].index);
        try std.testing.expectEqual(@as(u8, 5), abi.params_buffer_index);

        const hdr = try fusion.codegen.emitRootHeaderBody(std.testing.allocator, entry.g.single, abi, .fast_lossless, .metal);
        defer std.testing.allocator.free(hdr);
        try std.testing.expect(std.mem.indexOf(u8, hdr, "QS_STATIC_CONSTEXPR bool TRANSPOSE_B = true;") != null);
        try std.testing.expect(std.mem.indexOf(u8, hdr, "QS_STATIC_CONSTEXPR qs_u32 BM = 64u;") != null);
        try std.testing.expect(std.mem.indexOf(u8, hdr, "QS_STATIC_CONSTEXPR qs_u32 BN = 64u;") != null);
        try std.testing.expect(std.mem.indexOf(u8, hdr, "QS_STATIC_CONSTEXPR qs_u32 FG = 32u;") != null);
        try std.testing.expect(std.mem.indexOf(u8, hdr, "QS_STATIC_CONSTEXPR qs_u32 NSG = 4u;") != null);
        try std.testing.expect(std.mem.indexOf(u8, hdr, "::QsIdentityHook") != null);
        try std.testing.expect(std.mem.indexOf(u8, hdr, "NaxBf16ActLoader") != null);
        try std.testing.expect(std.mem.indexOf(u8, hdr, entry.sym) != null);
    }
}

test "quickgroup-nax-bf16: cross-axis weight and epilogue graphs validate, derive exact ABI, and emit composed symbols" {
    const composed_graphs = .{
        .{
            .g = graph_gemm_nt_residual_bf16,
            .id = "nax_bf16_gemm_nt_residual_bf16",
            .weight_sym = "Bf16DenseWeightLoader",
            .store_sym = "NaxBf16ResidualAddStore",
            .bufs = &[_][]const u8{ "x_in", "w_in", "residual", "y_out" },
        },
        .{
            .g = graph_gemm_nt_bias_bf16,
            .id = "nax_bf16_gemm_nt_bias_bf16",
            .weight_sym = "Bf16DenseWeightLoader",
            .store_sym = "NaxBf16BiasAddStore",
            .bufs = &[_][]const u8{ "x_in", "w_in", "bias", "y_out" },
        },
        .{
            .g = graph_gemm_q4_g64_residual_bf16,
            .id = "nax_bf16_gemm_q4_g64_residual_bf16",
            .weight_sym = "MlxAffineQ4G64WeightLoader",
            .store_sym = "NaxBf16ResidualAddStore",
            .bufs = &[_][]const u8{ "x_in", "w_q", "w_scales", "w_biases", "residual", "y_out" },
        },
        .{
            .g = graph_gemm_q4_g64_silu_bf16,
            .id = "nax_bf16_gemm_q4_g64_silu_bf16",
            .weight_sym = "MlxAffineQ4G64WeightLoader",
            .store_sym = "NaxBf16SiluStore",
            .bufs = &[_][]const u8{ "x_in", "w_q", "w_scales", "w_biases", "y_out" },
        },
    };

    inline for (composed_graphs) |entry| {
        try std.testing.expectEqual(fusion.contract.KernelGroup.nax_bf16, fusion.graphs.graphGroup(entry.id));
        switch (fusion.tree.validateGraph(entry.g, .fast_lossless, .metal)) {
            .ok => {},
            .err => return error.UnexpectedValidationFailure,
        }
        inline for (.{ fusion.contract.BackendKind.cuda, fusion.contract.BackendKind.hip, fusion.contract.BackendKind.rdna4_hsa }) |be| {
            switch (fusion.tree.checkBackendAvailability(entry.g, be)) {
                .missing => {},
                .ok => return error.ExpectedMetalOnlyRefusal,
            }
        }

        const abi = comptime fusion.params.deriveRootAbiLayout(entry.g.single, .metal);
        try std.testing.expectEqual(@as(usize, 12), abi.params_size);
        try std.testing.expectEqual(entry.bufs.len, abi.buffers.len);
        for (entry.bufs, 0..) |bname, idx| {
            try std.testing.expectEqualStrings(bname, abi.buffers[idx].name);
            try std.testing.expectEqual(@as(u8, @intCast(idx)), abi.buffers[idx].index);
        }
        try std.testing.expectEqual(@as(u8, @intCast(entry.bufs.len)), abi.params_buffer_index);
        try std.testing.expectEqual(fusion.contract.OperandRole.buffer_wo, abi.buffers[entry.bufs.len - 1].role);

        const hdr = try fusion.codegen.emitRootHeaderBody(std.testing.allocator, entry.g.single, abi, .fast_lossless, .metal);
        defer std.testing.allocator.free(hdr);
        try std.testing.expect(std.mem.indexOf(u8, hdr, "QS_STATIC_CONSTEXPR bool TRANSPOSE_B = true;") != null);
        try std.testing.expect(std.mem.indexOf(u8, hdr, "::QsIdentityHook") != null);
        try std.testing.expect(std.mem.indexOf(u8, hdr, "NaxBf16ActLoader") != null);
        try std.testing.expect(std.mem.indexOf(u8, hdr, entry.weight_sym) != null);
        try std.testing.expect(std.mem.indexOf(u8, hdr, entry.store_sym) != null);
    }
}

test "quickgroup-nax-bf16: swappable format loader graphs validate Metal-only and derive exact ABI layouts" {
    const quant_graphs = .{
        .{ "nax_bf16_gemm_fp8_e4m3_bf16", graph_gemm_fp8_e4m3_bf16, 4, "w_fp8" },
        .{ "nax_bf16_gemm_q4_0_bf16", graph_gemm_q4_0_bf16, 3, "w_blocks" },
        .{ "nax_bf16_gemm_q8_0_bf16", graph_gemm_q8_0_bf16, 3, "w_blocks" },
        .{ "nax_bf16_gemm_mxfp4_bf16", graph_gemm_mxfp4_bf16, 3, "w_blocks" },
    };

    inline for (quant_graphs) |entry| {
        const gid = entry[0];
        const g = entry[1];
        const want_bufs: usize = entry[2];
        const want_w_name = entry[3];

        try std.testing.expectEqual(fusion.contract.KernelGroup.nax_bf16, fusion.graphs.graphGroup(gid));
        switch (fusion.tree.validateGraph(g, .fast_lossless, .metal)) {
            .ok => {},
            .err => return error.UnexpectedValidationFailure,
        }
        inline for (.{ fusion.contract.BackendKind.cuda, fusion.contract.BackendKind.hip, fusion.contract.BackendKind.rdna4_hsa }) |be| {
            switch (fusion.tree.checkBackendAvailability(g, be)) {
                .missing => {},
                .ok => return error.ExpectedMetalOnlyRefusal,
            }
        }

        const abi = comptime fusion.params.deriveRootAbiLayout(g.single, .metal);
        try std.testing.expectEqual(@as(usize, 12), abi.params_size);
        try std.testing.expectEqual(want_bufs, abi.buffers.len);
        try std.testing.expectEqualStrings("x_in", abi.buffers[0].name);
        try std.testing.expectEqualStrings(want_w_name, abi.buffers[1].name);
        try std.testing.expectEqualStrings("y_out", abi.buffers[want_bufs - 1].name);
        try std.testing.expectEqual(@as(u8, @intCast(want_bufs)), abi.params_buffer_index);

        const hdr = try fusion.codegen.emitRootHeaderBody(std.testing.allocator, g.single, abi, .fast_lossless, .metal);
        defer std.testing.allocator.free(hdr);
        try std.testing.expect(std.mem.indexOf(u8, hdr, "QS_STATIC_CONSTEXPR bool TRANSPOSE_B = true;") != null);
        try std.testing.expect(std.mem.indexOf(u8, hdr, "::QsIdentityHook") != null);
        try std.testing.expect(std.mem.indexOf(u8, hdr, "NaxBf16ActLoader") != null);
    }
}
