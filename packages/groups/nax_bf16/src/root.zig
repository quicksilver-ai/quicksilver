// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-nax-bf16` — Composable Apple Metal 4.0 NAX BF16 MatmulCore and dense/quantized
//! swappable weight-loader architecture.

const std = @import("std");
const kg_common = @import("quickgroup_common");
const fusion = @import("quickgroup_fusion");
const units = @import("units");

pub const graphs = @import("graphs.zig");

pub const KERNEL_UNITS = units.KERNEL_UNITS;

pub const KERNEL_SOURCES: [KERNEL_UNITS.len][]const u8 = blk: {
    var out: [KERNEL_UNITS.len][]const u8 = undefined;
    for (KERNEL_UNITS, 0..) |name, i| {
        out[i] = @embedFile(name);
    }
    break :blk out;
};

pub fn source(comptime name: []const u8) []const u8 {
    inline for (KERNEL_UNITS, 0..) |u, i| {
        if (comptime std.mem.eql(u8, u, name)) return KERNEL_SOURCES[i];
    }
    @compileError("kernel unit not in KERNEL_UNITS: " ++ name);
}

pub const EXPECTED_DEV_GRAPH_COUNT: usize = 6;
pub const EXPECTED_AOT_GRAPH_COUNT: usize = 6;

pub const graph_gemm_nt_residual_bf16 = graphs.graph_nax_bf16_gemm_nt_residual_bf16;
pub const graph_gemm_nt_bias_bf16 = graphs.graph_nax_bf16_gemm_nt_bias_bf16;
pub const graph_gemm_q4_g64_residual_bf16 = graphs.graph_nax_bf16_gemm_q4_g64_residual_bf16;
pub const graph_gemm_q4_g64_silu_bf16 = graphs.graph_nax_bf16_gemm_q4_g64_silu_bf16;
pub const graph_narrow_nt_residual_bf16 = graphs.graph_nax_bf16_narrow_nt_residual_bf16;
pub const graph_narrow_q4_g64_silu_bf16 = graphs.graph_nax_bf16_narrow_q4_g64_silu_bf16;
pub const NaxBf16GemmParams = graphs.NaxBf16GemmParams;
pub const dispatch = @import("dispatch.zig");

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

/// Compute exact Metal threadgroup grid for `NaxBf16NarrowDecodeCore` (in-TG Split-K => `grid_z = 1`).
pub fn narrowLaunchGeometry(tile: fusion.contract.MatmulTileConfig, m: u32, n: u32) LaunchGeometry {
    return .{
        .grid_x = ceilDiv(n, @as(u32, tile.bn)),
        .grid_y = ceilDiv(m, @as(u32, tile.bm)),
        .grid_z = 1,
        .tg_x = @as(u32, tile.nsg) * 32,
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

test "quickgroup-nax-bf16: matrix counts and Metal-only validation" {
    try std.testing.expectEqual(@as(?fusion.contract.MathMode, null), fusion.contract.groupMathMode(.nax_bf16));

    var dev_nax_bf16: usize = 0;
    inline for (graphs.DEVICE_SMOKE_GRAPHS) |entry| {
        if (entry.group == .nax_bf16) dev_nax_bf16 += 1;
    }
    try std.testing.expectEqual(EXPECTED_DEV_GRAPH_COUNT, dev_nax_bf16);

    var aot_nax_bf16: usize = 0;
    inline for (graphs.PHASE1_AOT_MATRIX) |entry| {
        if (entry.group == .nax_bf16) aot_nax_bf16 += 1;
    }
    try std.testing.expectEqual(EXPECTED_AOT_GRAPH_COUNT, aot_nax_bf16);
}

test "quickgroup-nax-bf16: ABI layout, codegen Binding::Tile traits, and identity k_fold" {
    const nt_root = graph_gemm_nt_residual_bf16.single;
    const nt_abi = comptime fusion.params.deriveRootAbiLayout(nt_root, .metal);

    try std.testing.expectEqual(@as(usize, 12), nt_abi.params_size);
    try std.testing.expectEqual(@as(usize, 4), nt_abi.buffers.len);
    try std.testing.expectEqualStrings("x_in", nt_abi.buffers[0].name);
    try std.testing.expectEqual(@as(u8, 0), nt_abi.buffers[0].index);
    try std.testing.expectEqualStrings("w_in", nt_abi.buffers[1].name);
    try std.testing.expectEqual(@as(u8, 1), nt_abi.buffers[1].index);
    try std.testing.expectEqualStrings("residual", nt_abi.buffers[2].name);
    try std.testing.expectEqual(@as(u8, 2), nt_abi.buffers[2].index);
    try std.testing.expectEqualStrings("y_out", nt_abi.buffers[3].name);
    try std.testing.expectEqual(@as(u8, 3), nt_abi.buffers[3].index);
    try std.testing.expectEqual(@as(u8, 4), nt_abi.params_buffer_index);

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
}

test "quickgroup-nax-bf16: launchGeometry and embedded kernel hygiene" {
    const nt_tile = graph_gemm_nt_residual_bf16.single.matmul.tile_config;

    const g_aligned = launchGeometry(nt_tile, 64, 128);
    try std.testing.expectEqual(@as(u32, 2), g_aligned.grid_x);
    try std.testing.expectEqual(@as(u32, 1), g_aligned.grid_y);
    try std.testing.expectEqual(@as(u32, 1), g_aligned.grid_z);
    try std.testing.expectEqual(@as(u32, 128), g_aligned.tg_x);

    const g_odd = launchGeometry(nt_tile, 37, 71);
    try std.testing.expectEqual(@as(u32, 2), g_odd.grid_x);
    try std.testing.expectEqual(@as(u32, 1), g_odd.grid_y);
    try std.testing.expectEqual(@as(u32, 128), g_odd.tg_x);

    var swz_tile = nt_tile;
    swz_tile.swz = 2;
    const g_swz = launchGeometry(swz_tile, 129, 193);
    try std.testing.expectEqual(@as(u32, 3 * 4), g_swz.grid_x);
    try std.testing.expectEqual(@as(u32, 1), g_swz.grid_y);

    for (KERNEL_SOURCES) |src| {
        try std.testing.expect(std.mem.startsWith(u8, src, "// SPDX-License-Identifier: Apache-2.0\n"));
        try std.testing.expect(std.mem.indexOf(u8, src, "QS_FP_CONTRACT_ON") == null);
    }

    const core_src = source("nax_bf16_matmul_core.qkh.hpp");
    const mlx_affine_src = source("nax_bf16_mlx_affine_loaders.qkh.hpp");
    const epilogues_src = source("nax_bf16_epilogues.qkh.hpp");
    const narrow_src = source("nax_bf16_narrow_core.qkh.hpp");

    try std.testing.expect(std.mem.indexOf(u8, core_src, "struct NaxBf16MatmulCore") != null);
    try std.testing.expect(std.mem.indexOf(u8, core_src, "struct NaxBf16ActLoader") != null);
    try std.testing.expect(std.mem.indexOf(u8, core_src, "struct Bf16DenseWeightLoader") != null);
    try std.testing.expect(std.mem.indexOf(u8, mlx_affine_src, "struct MlxAffineQ4G64WeightLoader") != null);
    try std.testing.expect(std.mem.indexOf(u8, epilogues_src, "struct NaxBf16ResidualAddStore") != null);
    try std.testing.expect(std.mem.indexOf(u8, epilogues_src, "struct NaxBf16BiasAddStore") != null);
    try std.testing.expect(std.mem.indexOf(u8, epilogues_src, "struct NaxBf16SiluStore") != null);
    try std.testing.expect(std.mem.indexOf(u8, narrow_src, "struct NaxBf16NarrowDecodeCore") != null);
    try std.testing.expect(kg_common.QS_KERNEL_HEADER.len > 0);
}

test "quickgroup-nax-bf16: all 6 Step.linear graphs validate Metal-only, derive exact ABI, and emit composed symbols" {
    const composed_graphs = .{
        .{
            .g = graph_gemm_nt_residual_bf16,
            .id = "nax_bf16_gemm_nt_residual_bf16",
            .weight_sym = "Bf16DenseWeightLoader",
            .store_sym = "NaxBf16ResidualAddStore",
            .bufs = &[_][]const u8{ "x_in", "w_in", "residual", "y_out" },
            .bm_str = "QS_STATIC_CONSTEXPR qs_u32 BM = 64u;",
            .sk_str = "QS_STATIC_CONSTEXPR qs_u32 SPLIT_K = 1u;",
        },
        .{
            .g = graph_gemm_nt_bias_bf16,
            .id = "nax_bf16_gemm_nt_bias_bf16",
            .weight_sym = "Bf16DenseWeightLoader",
            .store_sym = "NaxBf16BiasAddStore",
            .bufs = &[_][]const u8{ "x_in", "w_in", "bias", "y_out" },
            .bm_str = "QS_STATIC_CONSTEXPR qs_u32 BM = 64u;",
            .sk_str = "QS_STATIC_CONSTEXPR qs_u32 SPLIT_K = 1u;",
        },
        .{
            .g = graph_gemm_q4_g64_residual_bf16,
            .id = "nax_bf16_gemm_q4_g64_residual_bf16",
            .weight_sym = "MlxAffineQ4G64WeightLoader",
            .store_sym = "NaxBf16ResidualAddStore",
            .bufs = &[_][]const u8{ "x_in", "w_q", "w_scales", "w_biases", "residual", "y_out" },
            .bm_str = "QS_STATIC_CONSTEXPR qs_u32 BM = 64u;",
            .sk_str = "QS_STATIC_CONSTEXPR qs_u32 SPLIT_K = 1u;",
        },
        .{
            .g = graph_gemm_q4_g64_silu_bf16,
            .id = "nax_bf16_gemm_q4_g64_silu_bf16",
            .weight_sym = "MlxAffineQ4G64WeightLoader",
            .store_sym = "NaxBf16SiluStore",
            .bufs = &[_][]const u8{ "x_in", "w_q", "w_scales", "w_biases", "y_out" },
            .bm_str = "QS_STATIC_CONSTEXPR qs_u32 BM = 64u;",
            .sk_str = "QS_STATIC_CONSTEXPR qs_u32 SPLIT_K = 1u;",
        },
        .{
            .g = graph_narrow_nt_residual_bf16,
            .id = "nax_bf16_narrow_nt_residual_bf16",
            .weight_sym = "Bf16DenseWeightLoader",
            .store_sym = "NaxBf16ResidualAddStore",
            .bufs = &[_][]const u8{ "x_in", "w_in", "residual", "y_out" },
            .bm_str = "QS_STATIC_CONSTEXPR qs_u32 BM = 16u;",
            .sk_str = "QS_STATIC_CONSTEXPR qs_u32 SPLIT_K = 2u;",
        },
        .{
            .g = graph_narrow_q4_g64_silu_bf16,
            .id = "nax_bf16_narrow_q4_g64_silu_bf16",
            .weight_sym = "MlxAffineQ4G64WeightLoader",
            .store_sym = "NaxBf16SiluStore",
            .bufs = &[_][]const u8{ "x_in", "w_q", "w_scales", "w_biases", "y_out" },
            .bm_str = "QS_STATIC_CONSTEXPR qs_u32 BM = 16u;",
            .sk_str = "QS_STATIC_CONSTEXPR qs_u32 SPLIT_K = 2u;",
        },
    };

    inline for (composed_graphs) |entry| {
        try std.testing.expectEqual(fusion.contract.KernelGroup.nax_bf16, graphs.graphGroup(entry.id));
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
        try std.testing.expect(std.mem.indexOf(u8, hdr, entry.bm_str) != null);
        try std.testing.expect(std.mem.indexOf(u8, hdr, entry.sk_str) != null);
        try std.testing.expect(std.mem.indexOf(u8, hdr, "::QsIdentityHook") != null);
        try std.testing.expect(std.mem.indexOf(u8, hdr, "NaxBf16ActLoader") != null);
        try std.testing.expect(std.mem.indexOf(u8, hdr, entry.weight_sym) != null);
        try std.testing.expect(std.mem.indexOf(u8, hdr, entry.store_sym) != null);
    }

    const narrow_tile = graph_narrow_nt_residual_bf16.single.matmul.tile_config;
    const ng = narrowLaunchGeometry(narrow_tile, 17, 135);
    try std.testing.expectEqual(@as(u32, 3), ng.grid_x);
    try std.testing.expectEqual(@as(u32, 2), ng.grid_y);
    try std.testing.expectEqual(@as(u32, 1), ng.grid_z);
    try std.testing.expectEqual(@as(u32, 128), ng.tg_x);
}

test {
    _ = graphs;
    _ = dispatch;
}
