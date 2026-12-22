// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-nax-int8` — Composable Apple Metal 4.0 NAX INT8 MatmulCore, activation/weight
//! tile loaders, K-block scale folds, and epilogue stores.
//!
//! Single-owner header and graph package: hosts `packages/groups/nax_int8/kernels/*.qkh.hpp`
//! (loaded by `qs-fusion-gen --device-msl` under the `nax_int8/` include prefix) and owns the
//! canonical NAX INT8 composable nodes, graphs, HostParams, and AOT matrices (`graphs.zig`).

const std = @import("std");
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

pub const EXPECTED_DEV_GRAPH_COUNT: usize = 26;
pub const EXPECTED_AOT_GRAPH_COUNT: usize = 26;

// Single-owner exports of canonical NAX INT8 nodes and graphs.
pub const node_int8_dense_act_loader = graphs.node_int8_dense_act_loader;
pub const node_bf16_dense_act_loader = graphs.node_bf16_dense_act_loader;
pub const node_bf16_gemv_m1_act_loader = graphs.node_bf16_gemv_m1_act_loader;
pub const node_bf16_gemv_m4_act_loader = graphs.node_bf16_gemv_m4_act_loader;
pub const node_int8_tile_weight_loader = graphs.node_int8_tile_weight_loader;
pub const node_w8a16_int8_weight_loader = graphs.node_w8a16_int8_weight_loader;
pub const node_int8_paired_gate_up_loader = graphs.node_int8_paired_gate_up_loader;
pub const node_hint4l_g16_tgp_weight_loader = graphs.node_hint4l_g16_tgp_weight_loader;
pub const node_hint4m_g32_tgp_weight_loader = graphs.node_hint4m_g32_tgp_weight_loader;
pub const node_hint8_packed_tgp_weight_loader = graphs.node_hint8_packed_tgp_weight_loader;
pub const node_hint8_inline_scale_fold = graphs.node_hint8_inline_scale_fold;
pub const node_hint8_gemv_scale_fold = graphs.node_hint8_gemv_scale_fold;
pub const node_mxfp4_int8_tgp_weight_loader = graphs.node_mxfp4_int8_tgp_weight_loader;
pub const node_mxfp4_int8_inline_scale_fold = graphs.node_mxfp4_int8_inline_scale_fold;
pub const node_mxfp4_gemv_scale_fold = graphs.node_mxfp4_gemv_scale_fold;
pub const node_mxfp4_split_int8_tgp_weight_loader = graphs.node_mxfp4_split_int8_tgp_weight_loader;
pub const node_mxfp4_split_int8_inline_scale_fold = graphs.node_mxfp4_split_int8_inline_scale_fold;
pub const node_mxfp4_split_gemv_scale_fold = graphs.node_mxfp4_split_gemv_scale_fold;
pub const node_gguf_q8_0_int8_tgp_weight_loader = graphs.node_gguf_q8_0_int8_tgp_weight_loader;
pub const node_gguf_q8_0_inline_scale_fold = graphs.node_gguf_q8_0_inline_scale_fold;
pub const node_b256f_scale_fold = graphs.node_b256f_scale_fold;
pub const node_row_scale_fold = graphs.node_row_scale_fold;
pub const node_b256f_paired_scale_fold = graphs.node_b256f_paired_scale_fold;
pub const node_b256f_row_major_scale_fold = graphs.node_b256f_row_major_scale_fold;
pub const node_b256f_mixed_scale_fold = graphs.node_b256f_mixed_scale_fold;
pub const node_b256f_blk_major_direct_scale_fold = graphs.node_b256f_blk_major_direct_scale_fold;
pub const node_w8a16_b256f_scale_fold = graphs.node_w8a16_b256f_scale_fold;
pub const node_nax_store_bf16 = graphs.node_nax_store_bf16;
pub const node_nax_row_scale_store_bf16 = graphs.node_nax_row_scale_store_bf16;
pub const node_nax_residual_add_store_bf16 = graphs.node_nax_residual_add_store_bf16;
pub const node_nax_bias_add_store_bf16 = graphs.node_nax_bias_add_store_bf16;
pub const node_nax_int8_moe_weighted_scatter_store = graphs.node_nax_int8_moe_weighted_scatter_store;
pub const node_nax_store_splitk_partials = graphs.node_nax_store_splitk_partials;
pub const node_splitk_reduce_loader = graphs.node_splitk_reduce_loader;
pub const node_nax_swiglu_fwht_scale = graphs.node_nax_swiglu_fwht_scale;
pub const node_nax_swiglu_fwht_quant_store = graphs.node_nax_swiglu_fwht_quant_store;
pub const dispatch = @import("dispatch.zig");

pub const NAX_INT8_SINGLE_GRAPHS = [_]fusion.tree.Graph{
    graphs.graph_nax_gemm_i8_b256f_bf16,
    graphs.graph_nax_gemm_i8_b256f_128x64_bf16,
    graphs.graph_nax_gemm_i8_b256f_128x64_n9856_k2048_bf16,
    graphs.graph_nax_gemm_i8_b256f_64x128_n12288_k2048_bf16,
    graphs.graph_nax_gemm_i8_br_bf16,
    graphs.graph_nax_gemm_i8_br_n2048_k4096_bf16,
    graphs.graph_nax_gemm_i8_swiglu_fwht_quant,
    graphs.graph_nax_gemm_i8_swiglu_fwht_quant_i1024_k2048,
    graphs.graph_nax_gemm_i8_narrow_b256f_bf16,
    graphs.graph_nax_gemm_i8_narrow_m16_bn64_bf16,
    graphs.graph_nax_gemm_i8_narrow_m16_bn32_bf16,
    graphs.graph_nax_gemm_i8_narrow_m16_bn64_xsbm_bf16,
    graphs.graph_nax_gemm_i8_narrow_m16_bn32_xsbm_bf16,
    graphs.graph_nax_w8a16_b256f_bf16,
    graphs.graph_nax_w8a16_b256f_bn32_ks4_bf16,
    graphs.graph_nax_int8_gemm_hint4l_g16_bf16,
    graphs.graph_nax_int8_gemm_hint8_packed_bf16,
    graphs.graph_nax_int8_gemm_q8_0_bf16,
    graphs.graph_nax_int8_gemm_hint4l_g16_residual_bf16,
    graphs.graph_nax_int8_gemm_b256f_bias_bf16,
    graphs.graph_nax_int8_gemm_hint4m_g32_bf16,
    graphs.graph_nax_int8_gemm_mxfp4_bf16,
    graphs.graph_nax_int8_gemm_mxfp4_split_bf16,
    graphs.graph_nax_int8_moe_i8_b256f_bf16,
    graphs.graph_nax_int8_moe_i8_b256f_scatter_f32,
    graphs.graph_nax_int8_moe_hint4l_g16_bf16,
    graphs.graph_nax_int8_moe_hint4l_g16_scatter_f32,
    graphs.graph_nax_int8_moe_hint4m_g32_bf16,
    graphs.graph_nax_int8_moe_hint8_packed_bf16,
    graphs.graph_nax_int8_moe_mxfp4_bf16,
    graphs.graph_nax_int8_moe_mxfp4_scatter_f32,
    graphs.graph_nax_int8_moe_mxfp4_split_bf16,
    graphs.graph_nax_int8_moe_mxfp4_split_scatter_f32,
    graphs.graph_nax_int8_gemv_i8_b256f_m1_bf16,
    graphs.graph_nax_int8_gemv_i8_b256f_m4_bf16,
    graphs.graph_nax_int8_gemv_hint8_packed_m1_bf16,
    graphs.graph_nax_int8_gemv_hint4l_g16_m1_bf16,
    graphs.graph_nax_int8_gemv_hint4l_g16_m1_residual_bf16,
    graphs.graph_nax_int8_gemv_hint4m_g32_m1_bf16,
    graphs.graph_nax_int8_gemv_mxfp4_m1_bf16,
    graphs.graph_nax_int8_gemv_mxfp4_split_m1_bf16,
};

test "quickgroup-nax-int8: kernel headers have SPDX, zero hardcoded operand pointers, and real slot policy traits" {
    for (KERNEL_SOURCES) |src| {
        try std.testing.expect(std.mem.startsWith(u8, src, "// SPDX-License-Identifier: Apache-2.0\n"));
        try std.testing.expect(std.mem.indexOf(u8, src, "#define QS_FP_CONTRACT_ON") == null);
    }

    const matmul_core = source("nax_int8_matmul_core.qkh.hpp");
    const k_fold_hooks = source("nax_int8_k_fold_hooks.qkh.hpp");
    const hint_loaders = source("nax_int8_hint_loaders.qkh.hpp");
    const mxfp4_loader = source("nax_int8_mxfp4_loader.qkh.hpp");
    const moe_core = source("nax_int8_moe_core.qkh.hpp");
    const gemv_core = source("nax_int8_gemv_core.qkh.hpp");
    const q80_loader = source("nax_int8_q80_loader.qkh.hpp");
    const epilogues = source("nax_int8_epilogues.qkh.hpp");

    // Core dispatches must route activation, weight, and output stores through Binding slot traits.
    try std.testing.expect(std.mem.indexOf(u8, matmul_core, "b.qs__op_x_q") == null);
    try std.testing.expect(std.mem.indexOf(u8, matmul_core, "b.qs__op_x_rot") == null);
    try std.testing.expect(std.mem.indexOf(u8, matmul_core, "b.qs__op_w_q") == null);
    try std.testing.expect(std.mem.indexOf(u8, matmul_core, "b.qs__op_w_gu") == null);
    try std.testing.expect(std.mem.indexOf(u8, matmul_core, "b.qs__op_y_out") == null);

    try std.testing.expect(std.mem.indexOf(u8, matmul_core, "typedef typename Binding::act_t ActLoader;") != null);
    try std.testing.expect(std.mem.indexOf(u8, matmul_core, "typedef typename Binding::weight_t WeightLoader;") != null);
    try std.testing.expect(std.mem.indexOf(u8, matmul_core, "Store::template store_tile<CAP>(") != null);

    // Narrow dispatch enforces FG == 256u and all cores enforce WeightLoader::k_quantum == T::FG.
    try std.testing.expect(std.mem.indexOf(u8, matmul_core, "T::BM == 16u && FG == 256u") != null);
    try std.testing.expect(std.mem.indexOf(u8, matmul_core, "WeightLoader::k_quantum == T::FG") != null);
    try std.testing.expect(std.mem.indexOf(u8, matmul_core, "constexpr qs_u32 STEPS = FG / 32u;") != null);

    // Loader hooks expose real compile-time policy traits and tensor/ptr builders.
    try std.testing.expect(std.mem.indexOf(u8, k_fold_hooks, "struct Int8DenseActLoader") != null);
    try std.testing.expect(std.mem.indexOf(u8, k_fold_hooks, "struct Bf16DenseActLoader") != null);
    try std.testing.expect(std.mem.indexOf(u8, k_fold_hooks, "QS_STATIC_CONSTEXPR bool is_direct_tensor = true;") != null);
    try std.testing.expect(std.mem.indexOf(u8, k_fold_hooks, "QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;") != null);
    try std.testing.expect(std.mem.indexOf(u8, k_fold_hooks, "QS_STATIC_CONSTEXPR qs_u32 k_quantum = 256u;") != null);

    // Swappable in-TGP quant weight loaders expose uses_tgp_staging=true and reuse single-owner LUTs.
    try std.testing.expect(std.mem.indexOf(u8, hint_loaders, "struct Hint4lG16TgpWeightLoader") != null);
    try std.testing.expect(std.mem.indexOf(u8, hint_loaders, "struct Hint4mG32TgpWeightLoader") != null);
    try std.testing.expect(std.mem.indexOf(u8, hint_loaders, "struct Hint8PackedTgpWeightLoader") != null);
    try std.testing.expect(std.mem.indexOf(u8, hint_loaders, "struct Hint8InlineScaleFold") != null);
    try std.testing.expect(std.mem.indexOf(u8, hint_loaders, "struct Hint8GemvScaleFold") != null);
    try std.testing.expect(std.mem.indexOf(u8, hint_loaders, "QS_STATIC_CONSTEXPR bool is_direct_tensor = false;") != null);
    try std.testing.expect(std.mem.indexOf(u8, hint_loaders, "QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;") != null);
    try std.testing.expect(std.mem.indexOf(u8, hint_loaders, "qs_hint4_lut_g16") != null);
    try std.testing.expect(std.mem.indexOf(u8, hint_loaders, "qs_hint4_lut_g32") != null);

    // Vectorized 17B & zero-copy split OCP MXFP4 -> INT8 loaders, MoE grouped-GEMM core, and Wave-31B GEMV core.
    try std.testing.expect(std.mem.indexOf(u8, mxfp4_loader, "struct Mxfp4Int8TgpWeightLoader") != null);
    try std.testing.expect(std.mem.indexOf(u8, mxfp4_loader, "struct Mxfp4Int8InlineScaleFold") != null);
    try std.testing.expect(std.mem.indexOf(u8, mxfp4_loader, "struct Mxfp4GemvScaleFold") != null);
    try std.testing.expect(std.mem.indexOf(u8, mxfp4_loader, "struct Mxfp4SplitInt8TgpWeightLoader") != null);
    try std.testing.expect(std.mem.indexOf(u8, mxfp4_loader, "struct Mxfp4SplitInt8InlineScaleFold") != null);
    try std.testing.expect(std.mem.indexOf(u8, mxfp4_loader, "struct Mxfp4SplitGemvScaleFold") != null);
    try std.testing.expect(std.mem.indexOf(u8, mxfp4_loader, "qs_mxfp4_byte_to_i8x2") != null);
    try std.testing.expect(std.mem.indexOf(u8, mxfp4_loader, "qs_mxfp4_load_u64") != null);
    try std.testing.expect(std.mem.indexOf(u8, mxfp4_loader, "qs_fmt_mxfp4_e8m0_to_sw_x4") != null);
    try std.testing.expect(std.mem.indexOf(u8, moe_core, "struct NaxInt8MoeCore") != null);
    try std.testing.expect(std.mem.indexOf(u8, moe_core, "struct NaxInt8MoeWeightedScatterStore") != null);
    try std.testing.expect(std.mem.indexOf(u8, gemv_core, "struct NaxInt8GemvCore") != null);

    // Native INT8 GGUF Q8_0 (FG=32) loader and inline f16 scale fold + swappable epilogues.
    try std.testing.expect(std.mem.indexOf(u8, q80_loader, "struct GgufQ80Int8TgpWeightLoader") != null);
    try std.testing.expect(std.mem.indexOf(u8, q80_loader, "QS_STATIC_CONSTEXPR qs_u32 k_quantum = 32u;") != null);
    try std.testing.expect(std.mem.indexOf(u8, k_fold_hooks, "struct GgufQ80InlineScaleFold") != null);
    try std.testing.expect(std.mem.indexOf(u8, k_fold_hooks, "qs_gguf_q8_0_read_scale") != null);
    try std.testing.expect(std.mem.indexOf(u8, epilogues, "struct NaxResidualAddStoreBf16") != null);
    try std.testing.expect(std.mem.indexOf(u8, epilogues, "struct NaxBiasAddStoreBf16") != null);
}

test "quickgroup-nax-int8: all NAX INT8 graphs bind .act source_loader, use nax_int8/ headers, and preserve ABI slots" {
    const a = std.testing.allocator;

    // W8A16 weight loader uses true int8 -> int8 type pair (no fake int8 -> f32).
    try std.testing.expectEqual(@as(usize, 1), node_w8a16_int8_weight_loader.contract.type_pairs.len);
    try std.testing.expectEqual(fusion.contract.DType.int8, node_w8a16_int8_weight_loader.contract.type_pairs[0].in.dtype);
    try std.testing.expectEqual(fusion.contract.DType.int8, node_w8a16_int8_weight_loader.contract.type_pairs[0].out.dtype);

    // NAX_MATMUL_SLOT_CONTRACTS.act accepts .tile_2d source_loader.
    try std.testing.expectEqual(fusion.contract.Granularity.tile_2d, graphs.NAX_MATMUL_SLOT_CONTRACTS.act.accepted_granularity);

    inline for (NAX_INT8_SINGLE_GRAPHS) |g| {
        const mm = g.single.matmul;
        switch (fusion.tree.validateGraph(g, .fast_lossless, .metal)) {
            .ok => {},
            .err => return error.UnexpectedNaxInt8ValidationFailure,
        }
        try std.testing.expect(mm.slots.act != null);
        try std.testing.expectEqual(fusion.contract.NodeRole.source_loader, mm.slots.act.?.contract.role);
        try std.testing.expect(std.mem.startsWith(u8, mm.contract.cpp_header, "nax_int8/"));

        const hdrs = try fusion.codegen.collectUniqueHeaders(a, g.single);
        defer a.free(hdrs);
        for (hdrs) |hdr| {
            try std.testing.expect(std.mem.startsWith(u8, hdr, "nax_int8/"));
        }

        const abi = comptime fusion.params.deriveRootAbiLayout(g.single, .metal);
        try std.testing.expect(abi.buffers.len >= 3);
        const act_slot: usize = if (std.mem.eql(u8, mm.contract.cpp_symbol, "NaxInt8MoeCore")) blk: {
            try std.testing.expectEqualStrings("expert_offsets", abi.buffers[0].name);
            try std.testing.expectEqualStrings("token_indices", abi.buffers[1].name);
            break :blk 2;
        } else 0;
        const first_buf = abi.buffers[act_slot].name;
        try std.testing.expect(std.mem.eql(u8, first_buf, "x_q") or std.mem.eql(u8, first_buf, "x_rot"));
        const second_buf = abi.buffers[act_slot + 1].name;
        try std.testing.expect(std.mem.eql(u8, second_buf, "w_q") or std.mem.eql(u8, second_buf, "w_gu") or std.mem.eql(u8, second_buf, "w_packed") or std.mem.eql(u8, second_buf, "w_nibbles"));
    }

    // Swappable in-TGP quant, MoE, Wave-31B GEMV, and epilogue graphs belong to KernelGroup.nax_int8.
    const expected_nax_int8_ids = [_][]const u8{
        "nax_int8_gemm_hint4l_g16_bf16",
        "nax_int8_gemm_hint8_packed_bf16",
        "nax_int8_gemm_q8_0_bf16",
        "nax_int8_gemm_hint4l_g16_residual_bf16",
        "nax_int8_gemm_b256f_bias_bf16",
        "nax_int8_gemm_hint4m_g32_bf16",
        "nax_int8_gemm_mxfp4_bf16",
        "nax_int8_gemm_mxfp4_split_bf16",
        "nax_int8_moe_i8_b256f_bf16",
        "nax_int8_moe_i8_b256f_scatter_f32",
        "nax_int8_moe_hint4l_g16_bf16",
        "nax_int8_moe_hint4l_g16_scatter_f32",
        "nax_int8_moe_hint4m_g32_bf16",
        "nax_int8_moe_hint8_packed_bf16",
        "nax_int8_moe_mxfp4_bf16",
        "nax_int8_moe_mxfp4_scatter_f32",
        "nax_int8_moe_mxfp4_split_bf16",
        "nax_int8_moe_mxfp4_split_scatter_f32",
        "nax_int8_gemv_i8_b256f_m1_bf16",
        "nax_int8_gemv_i8_b256f_m4_bf16",
        "nax_int8_gemv_hint8_packed_m1_bf16",
        "nax_int8_gemv_hint4l_g16_m1_bf16",
        "nax_int8_gemv_hint4l_g16_m1_residual_bf16",
        "nax_int8_gemv_hint4m_g32_m1_bf16",
        "nax_int8_gemv_mxfp4_m1_bf16",
        "nax_int8_gemv_mxfp4_split_m1_bf16",
    };
    inline for (expected_nax_int8_ids) |gid| {
        try std.testing.expectEqual(fusion.contract.KernelGroup.nax_int8, graphs.graphGroup(gid));
    }

    var dev_nax_int8: usize = 0;
    inline for (graphs.DEVICE_SMOKE_GRAPHS) |entry| {
        if (entry.group == .nax_int8) dev_nax_int8 += 1;
    }
    try std.testing.expectEqual(EXPECTED_DEV_GRAPH_COUNT, dev_nax_int8);

    var aot_nax_int8: usize = 0;
    inline for (graphs.PHASE1_AOT_MATRIX) |entry| {
        if (entry.group == .nax_int8) aot_nax_int8 += 1;
    }
    try std.testing.expectEqual(EXPECTED_AOT_GRAPH_COUNT, aot_nax_int8);

    // Two-stage Split-K graph stage 1 also binds .act and uses nax_int8/ headers.
    const s1 = graphs.graph_nax_gemm_i8_b256f_splitk2.two_stage.stage1;
    try std.testing.expect(s1.matmul.slots.act != null);
    try std.testing.expectEqualStrings("int8_dense_act_loader", s1.matmul.slots.act.?.id);
    const s1_abi = comptime fusion.params.deriveRootAbiLayout(s1, .metal);
    try std.testing.expectEqualStrings("x_q", s1_abi.buffers[0].name);
    try std.testing.expectEqualStrings("w_q", s1_abi.buffers[1].name);
}

test "quickgroup-nax-int8: MatmulCore tile_config validation, X7 TwoStage validation, and NAX HostParams layout" {
    const contract = fusion.contract;
    const tree = fusion.tree;

    // Valid NAX MatmulCore and TwoStage graphs pass validation on Metal and refuse unsupported CUDA.
    switch (tree.validateGraph(graphs.graph_nax_gemm_i8_b256f_bf16, .fast_lossless, .metal)) {
        .ok => |s| {
            try std.testing.expectEqual(@as(u8, 1), s.stage_count);
            try std.testing.expect(s.available_backends.metal);
            try std.testing.expect(!s.available_backends.cuda);
        },
        .err => return error.UnexpectedValidationFailure,
    }
    switch (tree.checkBackendAvailability(graphs.graph_nax_gemm_i8_b256f_bf16, .cuda)) {
        .missing => {},
        .ok => return error.ExpectedMetalOnlyAvailabilityFailure,
    }
    switch (tree.validateGraph(graphs.graph_nax_gemm_i8_b256f_splitk2, .fast_lossless, .metal)) {
        .ok => |s| {
            try std.testing.expectEqual(@as(u8, 2), s.stage_count);
            try std.testing.expect(s.available_backends.metal);
            try std.testing.expect(!s.available_backends.cuda);
        },
        .err => return error.UnexpectedValidationFailure,
    }

    // Invalid tile_config checks (every guard in MatmulTileConfig.isValid refused by Rule 2).
    const bad_tiles = [_]contract.MatmulTileConfig{
        .{ .bm = 0, .bn = 128, .fg = 256, .nsg = 8, .sg_b = 8, .mode2_pipe = true, .paired_n = false, .split_k = 1, .swz = 2, .comptime_n = 0, .comptime_k = 0, .bf16_layout = null },
        .{ .bm = 64, .bn = 0, .fg = 256, .nsg = 8, .sg_b = 8, .mode2_pipe = true, .paired_n = false, .split_k = 1, .swz = 2, .comptime_n = 0, .comptime_k = 0, .bf16_layout = null },
        .{ .bm = 64, .bn = 128, .fg = 0, .nsg = 8, .sg_b = 8, .mode2_pipe = true, .paired_n = false, .split_k = 1, .swz = 2, .comptime_n = 0, .comptime_k = 0, .bf16_layout = null },
        .{ .bm = 64, .bn = 128, .fg = 256, .nsg = 0, .sg_b = 8, .mode2_pipe = true, .paired_n = false, .split_k = 1, .swz = 2, .comptime_n = 0, .comptime_k = 0, .bf16_layout = null },
        .{ .bm = 64, .bn = 128, .fg = 256, .nsg = 8, .sg_b = 0, .mode2_pipe = true, .paired_n = false, .split_k = 1, .swz = 2, .comptime_n = 0, .comptime_k = 0, .bf16_layout = null },
        .{ .bm = 64, .bn = 128, .fg = 256, .nsg = 8, .sg_b = 8, .mode2_pipe = true, .paired_n = false, .split_k = 0, .swz = 2, .comptime_n = 0, .comptime_k = 0, .bf16_layout = null },
        .{ .bm = 64, .bn = 128, .fg = 256, .nsg = 8, .sg_b = 8, .mode2_pipe = true, .paired_n = false, .split_k = 1, .swz = 5, .comptime_n = 0, .comptime_k = 0, .bf16_layout = null },
        .{ .bm = 30, .bn = 30, .fg = 256, .nsg = 8, .sg_b = 8, .mode2_pipe = true, .paired_n = false, .split_k = 1, .swz = 0, .comptime_n = 0, .comptime_k = 0, .bf16_layout = null },
        .{ .bm = 256, .bn = 256, .fg = 256, .nsg = 8, .sg_b = 8, .mode2_pipe = true, .paired_n = false, .split_k = 1, .swz = 0, .comptime_n = 0, .comptime_k = 0, .bf16_layout = null },
        .{ .bm = 64, .bn = 128, .fg = 256, .nsg = 8, .sg_b = 8, .mode2_pipe = true, .paired_n = false, .split_k = 1, .swz = 2, .comptime_n = 0, .comptime_k = 128, .bf16_layout = null },
        .{ .bm = 32, .bn = 256, .fg = 256, .nsg = 8, .sg_b = 4, .mode2_pipe = false, .paired_n = true, .split_k = 1, .swz = 0, .comptime_n = 128, .comptime_k = 2048, .bf16_layout = null },
        .{ .bm = 64, .bn = 64, .fg = 32, .nsg = 4, .sg_b = 1, .mode2_pipe = false, .paired_n = false, .split_k = 1, .swz = 0, .comptime_n = 0, .comptime_k = 0, .bf16_layout = .{ .transpose_b = true, .align_m = false, .align_n = false, .align_k = false, .wm = 0, .wn = 4 } },
        .{ .bm = 64, .bn = 64, .fg = 32, .nsg = 4, .sg_b = 1, .mode2_pipe = false, .paired_n = false, .split_k = 1, .swz = 0, .comptime_n = 0, .comptime_k = 0, .bf16_layout = .{ .transpose_b = true, .align_m = false, .align_n = false, .align_k = false, .wm = 4, .wn = 0 } },
        .{ .bm = 64, .bn = 64, .fg = 32, .nsg = 4, .sg_b = 1, .mode2_pipe = false, .paired_n = false, .split_k = 1, .swz = 0, .comptime_n = 0, .comptime_k = 0, .bf16_layout = .{ .transpose_b = true, .align_m = false, .align_n = false, .align_k = false, .wm = 2, .wn = 1 } },
        .{ .bm = 30, .bn = 64, .fg = 32, .nsg = 4, .sg_b = 1, .mode2_pipe = false, .paired_n = false, .split_k = 1, .swz = 0, .comptime_n = 0, .comptime_k = 0, .bf16_layout = .{ .transpose_b = true, .align_m = false, .align_n = false, .align_k = false, .wm = 4, .wn = 1 } },
        .{ .bm = 64, .bn = 30, .fg = 32, .nsg = 4, .sg_b = 1, .mode2_pipe = false, .paired_n = false, .split_k = 1, .swz = 0, .comptime_n = 0, .comptime_k = 0, .bf16_layout = .{ .transpose_b = true, .align_m = false, .align_n = false, .align_k = false, .wm = 1, .wn = 4 } },
    };
    for (bad_tiles) |tc| {
        try std.testing.expect(!tc.isValid());
        var bad_tile = graphs.graph_nax_gemm_i8_b256f_bf16;
        bad_tile.single.matmul.tile_config = tc;
        switch (tree.validateGraph(bad_tile, .fast_lossless, .metal)) {
            .err => |f| try std.testing.expectEqual(tree.RuleId.rule2_granularity_and_tile, f.rule),
            .ok => return error.ExpectedInvalidTileConfigRefusal,
        }
    }

    // TwoStage validation: invalid id, duplicate stage ids, split_k < 2, stage1 split_k mismatch, backend availability.
    var bad_ts_id = graphs.graph_nax_gemm_i8_b256f_splitk2;
    bad_ts_id.two_stage.id = "bad-id";
    switch (tree.validateGraph(bad_ts_id, .fast_lossless, .metal)) {
        .err => |f| try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, f.rule),
        .ok => return error.ExpectedBadTwoStageIdRefusal,
    }
    var dup_stage_ids = graphs.graph_nax_gemm_i8_b256f_splitk2;
    dup_stage_ids.two_stage.stage2.map.id = dup_stage_ids.two_stage.stage1.id();
    switch (tree.validateGraph(dup_stage_ids, .fast_lossless, .metal)) {
        .err => |f| try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, f.rule),
        .ok => return error.ExpectedDuplicateTwoStageIdRefusal,
    }
    var bad_split_lt2 = graphs.graph_nax_gemm_i8_b256f_splitk2;
    bad_split_lt2.two_stage.partials.split_k = 1;
    switch (tree.validateGraph(bad_split_lt2, .fast_lossless, .metal)) {
        .err => |f| try std.testing.expectEqual(tree.RuleId.rule2_granularity_and_tile, f.rule),
        .ok => return error.ExpectedSplitKLt2Refusal,
    }
    var bad_split_mismatch = graphs.graph_nax_gemm_i8_b256f_splitk2;
    bad_split_mismatch.two_stage.partials.split_k = 4;
    switch (tree.validateGraph(bad_split_mismatch, .fast_lossless, .metal)) {
        .err => |f| try std.testing.expectEqual(tree.RuleId.rule2_granularity_and_tile, f.rule),
        .ok => return error.ExpectedSplitKMismatchRefusal,
    }
    switch (tree.checkBackendAvailability(graphs.graph_nax_gemm_i8_b256f_splitk2, .cuda)) {
        .missing => {},
        .ok => return error.ExpectedTwoStageMetalOnlyAvailabilityFailure,
    }
    var ts_trace: std.ArrayList([]const u8) = .empty;
    defer ts_trace.deinit(std.testing.allocator);
    var ts_vals = [_]f32{ 1.0, 2.0 };
    var ts_ctx: tree.CpuRefContext = .{
        .trace = &ts_trace,
        .allocator = std.testing.allocator,
        .values = &ts_vals,
        .aux = &.{},
        .weights = &.{},
        .rows = 1,
        .cols = 2,
        .math_order = .fast_lossless,
    };
    try tree.runComposedCpuRef(graphs.graph_nax_gemm_i8_b256f_splitk2, &ts_ctx);
    try std.testing.expect(ts_trace.items.len >= 4);

    // Single-owner guarantee: INT8 MatmulCore graphs must emit ZERO BF16-only Tile traits.
    const i8_root = graphs.graph_nax_gemm_i8_b256f_bf16.single;
    const i8_abi = comptime fusion.params.deriveRootAbiLayout(i8_root, .metal);
    const i8_hdr = try fusion.codegen.emitRootHeaderBody(std.testing.allocator, i8_root, i8_abi, .fast_lossless, .metal);
    defer std.testing.allocator.free(i8_hdr);
    try std.testing.expect(std.mem.indexOf(u8, i8_hdr, "TRANSPOSE_B") == null);
    try std.testing.expect(std.mem.indexOf(u8, i8_hdr, "ALIGN_M") == null);
    try std.testing.expect(std.mem.indexOf(u8, i8_hdr, "WM =") == null);
    try std.testing.expect(std.mem.indexOf(u8, i8_hdr, "WN =") == null);
    try std.testing.expect(std.mem.indexOf(u8, i8_hdr, "KS_IN_TG") == null);

    // NAX HostParams layouts match C++ static_assert ABI expectations.
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(graphs.NaxGemmI8B256fBf16Params));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(graphs.NaxGemmI8B256f128x64Bf16Params));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(graphs.NaxGemmI8BrBf16Params));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(graphs.NaxGemmI8B256fSplitK2S1Params));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(graphs.NaxGemmI8B256fSplitK2S2Params));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(graphs.NaxGemmI8SwigluFwhtQuantParams));
    try std.testing.expectEqual(@as(usize, 12), @offsetOf(graphs.NaxGemmI8SwigluFwhtQuantParams, "floor_s"));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(graphs.NaxGemmI8NarrowB256fBf16Params));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(graphs.NaxW8a16B256fBf16Params));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(graphs.NaxW8a16B256fBn32Ks4Bf16Params));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(graphs.NaxGemmI8NarrowM16Bn64Bf16Params));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(graphs.NaxGemmI8NarrowM16Bn32Bf16Params));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(graphs.NaxGemmI8NarrowM16Bn64XsbmBf16Params));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(graphs.NaxGemmI8NarrowM16Bn32XsbmBf16Params));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(graphs.NaxInt8GemmHint4lG16Bf16Params));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(graphs.NaxInt8GemmHint8PackedBf16Params));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(graphs.NaxInt8GemmQ80Bf16Params));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(graphs.NaxInt8GemmHint4lG16ResidualBf16Params));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(graphs.NaxInt8GemmB256fBiasBf16Params));
}

test "quickgroup-nax-int8: .tile_2d .act source_loader and MatmulCore weight_value_type" {
    const contract = fusion.contract;
    const tree = fusion.tree;

    // 1. .act slot accepts role=.source_loader (in_arity == 0) only on .tile_2d slots,
    //    and refuses source_loader with in_arity != 0.
    const act_loader = tree.KernelNode.init(
        "test_i8_act_loader",
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .tile_2d,
            .supported_tiles = graphs.graph_nax_gemm_i8_b256f_bf16.single.matmul.contract.supported_tiles,
            .type_pairs = &.{.{ .in = .{ .dtype = .int8 }, .out = .{ .dtype = .int8 } }},
            .width_ratio = .{ .in_width = 1, .out_width = 1 },
            .output_transform = .none,
            .operands = &.{},
            .needs_context = contract.ContextMask.empty,
            .load_schedule = .default,
            .block_m = 16,
            .block_k = 32,
            .cpp_symbol = "TestI8ActLoader",
            .cpp_header = "nax_int8/nax_int8_matmul_core.qkh.hpp",
        },
        graphs.graph_nax_gemm_i8_b256f_bf16.single.matmul.cpu_ref,
        graphs.graph_nax_gemm_i8_b256f_bf16.single.matmul.impls,
        null,
        null,
    );
    var act_slot = graphs.graph_nax_gemm_i8_b256f_bf16.single.matmul.slot_contracts.act;
    act_slot.accepted_granularity = .tile_2d;
    act_slot.accepted_tiles = graphs.graph_nax_gemm_i8_b256f_bf16.single.matmul.contract.supported_tiles;
    act_slot.accepted_type_pairs = &.{.{ .in = .{ .dtype = .int8 }, .out = .{ .dtype = .int8 } }};
    try std.testing.expect(tree.validateEdge("nax_act", .act, act_slot, &act_loader, .fast_lossless) == null);

    var bad_act_loader = act_loader;
    bad_act_loader.contract.in_arity = 1;
    try std.testing.expectEqual(
        tree.RuleId.rule1_role_and_arity,
        (tree.validateEdge("nax_act_bad", .act, act_slot, &bad_act_loader, .fast_lossless) orelse return error.ExpectedFailure).rule,
    );

    // 2. MatmulCore weight_value_type governs mixed-precision W8A16 compatibility.
    const i8_vt: contract.ValueType = .{ .dtype = .int8 };
    const bf16_vt: contract.ValueType = .{ .dtype = .bfloat16 };
    const f32_vt: contract.ValueType = .{ .dtype = .float32 };

    try std.testing.expect(graphs.graph_nax_w8a16_b256f_bf16.single.matmul.weight_value_type != null);
    try std.testing.expect(graphs.graph_nax_w8a16_b256f_bf16.single.matmul.weight_value_type.?.eql(i8_vt));
    switch (tree.validateGraph(graphs.graph_nax_w8a16_b256f_bf16, .fast_lossless, .metal)) {
        .ok => {},
        .err => return error.UnexpectedValidationFailure,
    }

    {
        var g = graphs.graph_nax_w8a16_b256f_bf16;
        g.single.matmul.weight_value_type = null;
        switch (tree.validateGraph(g, .fast_lossless, .metal)) {
            .err => |f| {
                try std.testing.expectEqual(tree.RuleId.rule3_type_pair_width_transform, f.rule);
                try std.testing.expectEqual(contract.SlotKind.weight, f.slot);
            },
            .ok => return error.ExpectedFailure,
        }
    }

    {
        var w_bf16 = graphs.node_w8a16_int8_weight_loader;
        w_bf16.contract.type_pairs = &.{.{ .in = bf16_vt, .out = f32_vt }};
        var g = graphs.graph_nax_w8a16_b256f_bf16;
        g.single.matmul.slot_contracts.weight.accepted_type_pairs = &.{.{ .in = bf16_vt, .out = f32_vt }};
        g.single.matmul.slots.weight = &w_bf16;
        switch (tree.validateGraph(g, .fast_lossless, .metal)) {
            .err => |f| {
                try std.testing.expectEqual(tree.RuleId.rule3_type_pair_width_transform, f.rule);
                try std.testing.expectEqual(contract.SlotKind.weight, f.slot);
            },
            .ok => return error.ExpectedFailure,
        }
    }
}

test {
    _ = graphs;
    _ = dispatch;
}
