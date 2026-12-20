// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-nax-int8` — Composable Apple Metal 4.0 NAX INT8 MatmulCore, activation/weight
//! tile loaders, K-block scale folds, and epilogue stores.
//!
//! Single-owner header package: hosts `packages/groups/nax_int8/kernels/*.qkh.hpp` (loaded by
//! `qs-fusion-gen --device-msl` under the `nax_int8/` include prefix) and re-exports the
//! canonical NAX INT8 composable nodes and graphs from `quickgroup_fusion`.

const std = @import("std");
const fusion = @import("quickgroup_fusion");

pub const NAX_INT8_MATMUL_CORE_HEADER: []const u8 = "nax_int8/nax_int8_matmul_core.qkh.hpp";
pub const NAX_INT8_MOE_CORE_HEADER: []const u8 = "nax_int8/nax_int8_moe_core.qkh.hpp";
pub const NAX_INT8_GEMV_CORE_HEADER: []const u8 = "nax_int8/nax_int8_gemv_core.qkh.hpp";
pub const NAX_INT8_K_FOLD_HOOKS_HEADER: []const u8 = "nax_int8/nax_int8_k_fold_hooks.qkh.hpp";
pub const NAX_INT8_HINT_LOADERS_HEADER: []const u8 = "nax_int8/nax_int8_hint_loaders.qkh.hpp";
pub const NAX_INT8_MXFP4_LOADER_HEADER: []const u8 = "nax_int8/nax_int8_mxfp4_loader.qkh.hpp";
pub const NAX_INT8_Q80_LOADER_HEADER: []const u8 = "nax_int8/nax_int8_q80_loader.qkh.hpp";
pub const NAX_INT8_EPILOGUES_HEADER: []const u8 = "nax_int8/nax_int8_epilogues.qkh.hpp";

pub const KERNEL_HEADERS = [_][]const u8{
    NAX_INT8_MATMUL_CORE_HEADER,
    NAX_INT8_MOE_CORE_HEADER,
    NAX_INT8_GEMV_CORE_HEADER,
    NAX_INT8_K_FOLD_HOOKS_HEADER,
    NAX_INT8_HINT_LOADERS_HEADER,
    NAX_INT8_MXFP4_LOADER_HEADER,
    NAX_INT8_Q80_LOADER_HEADER,
    NAX_INT8_EPILOGUES_HEADER,
};

pub const NAX_INT8_MATMUL_CORE_SOURCE: []const u8 = @embedFile("nax_int8_matmul_core.qkh.hpp");
pub const NAX_INT8_MOE_CORE_SOURCE: []const u8 = @embedFile("nax_int8_moe_core.qkh.hpp");
pub const NAX_INT8_GEMV_CORE_SOURCE: []const u8 = @embedFile("nax_int8_gemv_core.qkh.hpp");
pub const NAX_INT8_K_FOLD_HOOKS_SOURCE: []const u8 = @embedFile("nax_int8_k_fold_hooks.qkh.hpp");
pub const NAX_INT8_HINT_LOADERS_SOURCE: []const u8 = @embedFile("nax_int8_hint_loaders.qkh.hpp");
pub const NAX_INT8_MXFP4_LOADER_SOURCE: []const u8 = @embedFile("nax_int8_mxfp4_loader.qkh.hpp");
pub const NAX_INT8_Q80_LOADER_SOURCE: []const u8 = @embedFile("nax_int8_q80_loader.qkh.hpp");
pub const NAX_INT8_EPILOGUES_SOURCE: []const u8 = @embedFile("nax_int8_epilogues.qkh.hpp");
pub const BACKENDS_TSV_SOURCE: []const u8 = @embedFile("backends.tsv");

pub const EXPECTED_DEV_GRAPH_COUNT: usize = 22;
pub const EXPECTED_AOT_GRAPH_COUNT: usize = 22;

// Single-owner re-exports of canonical NAX INT8 nodes and graphs.
pub const node_int8_dense_act_loader = fusion.graphs.node_int8_dense_act_loader;
pub const node_bf16_dense_act_loader = fusion.graphs.node_bf16_dense_act_loader;
pub const node_bf16_gemv_m1_act_loader = fusion.graphs.node_bf16_gemv_m1_act_loader;
pub const node_bf16_gemv_m4_act_loader = fusion.graphs.node_bf16_gemv_m4_act_loader;
pub const node_int8_tile_weight_loader = fusion.graphs.node_int8_tile_weight_loader;
pub const node_w8a16_int8_weight_loader = fusion.graphs.node_w8a16_int8_weight_loader;
pub const node_int8_paired_gate_up_loader = fusion.graphs.node_int8_paired_gate_up_loader;
pub const node_hint4l_g16_tgp_weight_loader = fusion.graphs.node_hint4l_g16_tgp_weight_loader;
pub const node_hint4m_g32_tgp_weight_loader = fusion.graphs.node_hint4m_g32_tgp_weight_loader;
pub const node_hint8_packed_tgp_weight_loader = fusion.graphs.node_hint8_packed_tgp_weight_loader;
pub const node_hint8_inline_scale_fold = fusion.graphs.node_hint8_inline_scale_fold;
pub const node_hint8_gemv_scale_fold = fusion.graphs.node_hint8_gemv_scale_fold;
pub const node_mxfp4_int8_tgp_weight_loader = fusion.graphs.node_mxfp4_int8_tgp_weight_loader;
pub const node_mxfp4_int8_inline_scale_fold = fusion.graphs.node_mxfp4_int8_inline_scale_fold;
pub const node_mxfp4_gemv_scale_fold = fusion.graphs.node_mxfp4_gemv_scale_fold;
pub const node_gguf_q8_0_int8_tgp_weight_loader = fusion.graphs.node_gguf_q8_0_int8_tgp_weight_loader;
pub const node_gguf_q8_0_inline_scale_fold = fusion.graphs.node_gguf_q8_0_inline_scale_fold;
pub const node_b256f_scale_fold = fusion.graphs.node_b256f_scale_fold;
pub const node_row_scale_fold = fusion.graphs.node_row_scale_fold;
pub const node_b256f_paired_scale_fold = fusion.graphs.node_b256f_paired_scale_fold;
pub const node_b256f_row_major_scale_fold = fusion.graphs.node_b256f_row_major_scale_fold;
pub const node_b256f_mixed_scale_fold = fusion.graphs.node_b256f_mixed_scale_fold;
pub const node_b256f_blk_major_direct_scale_fold = fusion.graphs.node_b256f_blk_major_direct_scale_fold;
pub const node_w8a16_b256f_scale_fold = fusion.graphs.node_w8a16_b256f_scale_fold;
pub const node_nax_store_bf16 = fusion.graphs.node_nax_store_bf16;
pub const node_nax_row_scale_store_bf16 = fusion.graphs.node_nax_row_scale_store_bf16;
pub const node_nax_residual_add_store_bf16 = fusion.graphs.node_nax_residual_add_store_bf16;
pub const node_nax_bias_add_store_bf16 = fusion.graphs.node_nax_bias_add_store_bf16;
pub const node_nax_int8_moe_weighted_scatter_store = fusion.graphs.node_nax_int8_moe_weighted_scatter_store;
pub const node_nax_store_splitk_partials = fusion.graphs.node_nax_store_splitk_partials;
pub const node_splitk_reduce_loader = fusion.graphs.node_splitk_reduce_loader;
pub const node_nax_swiglu_fwht_scale = fusion.graphs.node_nax_swiglu_fwht_scale;
pub const node_nax_swiglu_fwht_quant_store = fusion.graphs.node_nax_swiglu_fwht_quant_store;
pub const dispatch = @import("dispatch.zig");

pub const NAX_INT8_SINGLE_GRAPHS = [_]fusion.tree.Graph{
    fusion.graphs.graph_nax_gemm_i8_b256f_bf16,
    fusion.graphs.graph_nax_gemm_i8_b256f_128x64_bf16,
    fusion.graphs.graph_nax_gemm_i8_b256f_128x64_n9856_k2048_bf16,
    fusion.graphs.graph_nax_gemm_i8_b256f_64x128_n12288_k2048_bf16,
    fusion.graphs.graph_nax_gemm_i8_br_bf16,
    fusion.graphs.graph_nax_gemm_i8_br_n2048_k4096_bf16,
    fusion.graphs.graph_nax_gemm_i8_swiglu_fwht_quant,
    fusion.graphs.graph_nax_gemm_i8_swiglu_fwht_quant_i1024_k2048,
    fusion.graphs.graph_nax_gemm_i8_narrow_b256f_bf16,
    fusion.graphs.graph_nax_gemm_i8_narrow_m16_bn64_bf16,
    fusion.graphs.graph_nax_gemm_i8_narrow_m16_bn32_bf16,
    fusion.graphs.graph_nax_gemm_i8_narrow_m16_bn64_xsbm_bf16,
    fusion.graphs.graph_nax_gemm_i8_narrow_m16_bn32_xsbm_bf16,
    fusion.graphs.graph_nax_w8a16_b256f_bf16,
    fusion.graphs.graph_nax_w8a16_b256f_bn32_ks4_bf16,
    fusion.graphs.graph_nax_int8_gemm_hint4l_g16_bf16,
    fusion.graphs.graph_nax_int8_gemm_hint8_packed_bf16,
    fusion.graphs.graph_nax_int8_gemm_q8_0_bf16,
    fusion.graphs.graph_nax_int8_gemm_hint4l_g16_residual_bf16,
    fusion.graphs.graph_nax_int8_gemm_b256f_bias_bf16,
    fusion.graphs.graph_nax_int8_gemm_hint4m_g32_bf16,
    fusion.graphs.graph_nax_int8_gemm_mxfp4_bf16,
    fusion.graphs.graph_nax_int8_moe_i8_b256f_bf16,
    fusion.graphs.graph_nax_int8_moe_i8_b256f_scatter_f32,
    fusion.graphs.graph_nax_int8_moe_hint4l_g16_bf16,
    fusion.graphs.graph_nax_int8_moe_hint4l_g16_scatter_f32,
    fusion.graphs.graph_nax_int8_moe_hint4m_g32_bf16,
    fusion.graphs.graph_nax_int8_moe_hint8_packed_bf16,
    fusion.graphs.graph_nax_int8_moe_mxfp4_bf16,
    fusion.graphs.graph_nax_int8_moe_mxfp4_scatter_f32,
    fusion.graphs.graph_nax_int8_gemv_i8_b256f_m1_bf16,
    fusion.graphs.graph_nax_int8_gemv_i8_b256f_m4_bf16,
    fusion.graphs.graph_nax_int8_gemv_hint8_packed_m1_bf16,
    fusion.graphs.graph_nax_int8_gemv_hint4l_g16_m1_bf16,
    fusion.graphs.graph_nax_int8_gemv_hint4l_g16_m1_residual_bf16,
    fusion.graphs.graph_nax_int8_gemv_hint4m_g32_m1_bf16,
    fusion.graphs.graph_nax_int8_gemv_mxfp4_m1_bf16,
};

test "quickgroup-nax-int8: kernel headers have SPDX, zero hardcoded operand pointers, and real slot policy traits" {
    const sources = [_][]const u8{
        NAX_INT8_MATMUL_CORE_SOURCE,
        NAX_INT8_MOE_CORE_SOURCE,
        NAX_INT8_GEMV_CORE_SOURCE,
        NAX_INT8_K_FOLD_HOOKS_SOURCE,
        NAX_INT8_HINT_LOADERS_SOURCE,
        NAX_INT8_MXFP4_LOADER_SOURCE,
        NAX_INT8_Q80_LOADER_SOURCE,
        NAX_INT8_EPILOGUES_SOURCE,
    };
    for (sources) |src| {
        try std.testing.expect(std.mem.startsWith(u8, src, "// SPDX-License-Identifier: Apache-2.0\n"));
        try std.testing.expect(std.mem.indexOf(u8, src, "#define QS_FP_CONTRACT_ON") == null);
    }

    // Core dispatches must route activation, weight, and output stores through Binding slot traits.
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_MATMUL_CORE_SOURCE, "b.qs__op_x_q") == null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_MATMUL_CORE_SOURCE, "b.qs__op_x_rot") == null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_MATMUL_CORE_SOURCE, "b.qs__op_w_q") == null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_MATMUL_CORE_SOURCE, "b.qs__op_w_gu") == null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_MATMUL_CORE_SOURCE, "b.qs__op_y_out") == null);

    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_MATMUL_CORE_SOURCE, "typedef typename Binding::act_t ActLoader;") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_MATMUL_CORE_SOURCE, "typedef typename Binding::weight_t WeightLoader;") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_MATMUL_CORE_SOURCE, "Store::template store_tile<CAP>(") != null);

    // Narrow dispatch enforces FG == 256u and all cores enforce WeightLoader::k_quantum == T::FG.
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_MATMUL_CORE_SOURCE, "T::BM == 16u && FG == 256u") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_MATMUL_CORE_SOURCE, "WeightLoader::k_quantum == T::FG") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_MATMUL_CORE_SOURCE, "constexpr qs_u32 STEPS = FG / 32u;") != null);

    // Loader hooks expose real compile-time policy traits and tensor/ptr builders.
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_K_FOLD_HOOKS_SOURCE, "struct Int8DenseActLoader") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_K_FOLD_HOOKS_SOURCE, "struct Bf16DenseActLoader") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_K_FOLD_HOOKS_SOURCE, "QS_STATIC_CONSTEXPR bool is_direct_tensor = true;") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_K_FOLD_HOOKS_SOURCE, "QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_K_FOLD_HOOKS_SOURCE, "QS_STATIC_CONSTEXPR qs_u32 k_quantum = 256u;") != null);

    // Swappable in-TGP quant weight loaders expose uses_tgp_staging=true and reuse single-owner LUTs.
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_HINT_LOADERS_SOURCE, "struct Hint4lG16TgpWeightLoader") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_HINT_LOADERS_SOURCE, "struct Hint4mG32TgpWeightLoader") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_HINT_LOADERS_SOURCE, "struct Hint8PackedTgpWeightLoader") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_HINT_LOADERS_SOURCE, "struct Hint8InlineScaleFold") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_HINT_LOADERS_SOURCE, "struct Hint8GemvScaleFold") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_HINT_LOADERS_SOURCE, "QS_STATIC_CONSTEXPR bool is_direct_tensor = false;") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_HINT_LOADERS_SOURCE, "QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_HINT_LOADERS_SOURCE, "qs_hint4_lut_g16") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_HINT_LOADERS_SOURCE, "qs_hint4_lut_g32") != null);

    // Vectorized 17B OCP MXFP4 -> INT8 loader, MoE grouped-GEMM core, and Wave-31B GEMV core.
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_MXFP4_LOADER_SOURCE, "struct Mxfp4Int8TgpWeightLoader") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_MXFP4_LOADER_SOURCE, "struct Mxfp4Int8InlineScaleFold") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_MXFP4_LOADER_SOURCE, "struct Mxfp4GemvScaleFold") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_MXFP4_LOADER_SOURCE, "qs_mxfp4_byte_to_i8x2") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_MXFP4_LOADER_SOURCE, "qs_mxfp4_load_u64") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_MXFP4_LOADER_SOURCE, "qs_mxfp4_e8m0_to_sw_x4") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_MOE_CORE_SOURCE, "struct NaxInt8MoeCore") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_MOE_CORE_SOURCE, "struct NaxInt8MoeWeightedScatterStore") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_GEMV_CORE_SOURCE, "struct NaxInt8GemvCore") != null);

    // Native INT8 GGUF Q8_0 (FG=32) loader and inline f16 scale fold + swappable epilogues.
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_Q80_LOADER_SOURCE, "struct GgufQ80Int8TgpWeightLoader") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_Q80_LOADER_SOURCE, "QS_STATIC_CONSTEXPR qs_u32 k_quantum = 32u;") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_K_FOLD_HOOKS_SOURCE, "struct GgufQ80InlineScaleFold") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_K_FOLD_HOOKS_SOURCE, "qs_f16_to_f32") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_EPILOGUES_SOURCE, "struct NaxResidualAddStoreBf16") != null);
    try std.testing.expect(std.mem.indexOf(u8, NAX_INT8_EPILOGUES_SOURCE, "struct NaxBiasAddStoreBf16") != null);

    // backends.tsv declares all eight kernel headers.
    try std.testing.expect(std.mem.indexOf(u8, BACKENDS_TSV_SOURCE, "kernels/nax_int8_matmul_core.qkh.hpp\tmetal\tprecise\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, BACKENDS_TSV_SOURCE, "kernels/nax_int8_k_fold_hooks.qkh.hpp\tmetal\tprecise\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, BACKENDS_TSV_SOURCE, "kernels/nax_int8_hint_loaders.qkh.hpp\tmetal\tprecise\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, BACKENDS_TSV_SOURCE, "kernels/nax_int8_mxfp4_loader.qkh.hpp\tmetal\tprecise\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, BACKENDS_TSV_SOURCE, "kernels/nax_int8_moe_core.qkh.hpp\tmetal\tprecise\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, BACKENDS_TSV_SOURCE, "kernels/nax_int8_gemv_core.qkh.hpp\tmetal\tprecise\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, BACKENDS_TSV_SOURCE, "kernels/nax_int8_q80_loader.qkh.hpp\tmetal\tprecise\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, BACKENDS_TSV_SOURCE, "kernels/nax_int8_epilogues.qkh.hpp\tmetal,cuda,hip,rdna4_hsa\tprecise\n") != null);
}

test "quickgroup-nax-int8: all NAX INT8 graphs bind .act source_loader, use nax_int8/ headers, and preserve ABI slots" {
    const a = std.testing.allocator;

    // W8A16 weight loader uses true int8 -> int8 type pair (no fake int8 -> f32).
    try std.testing.expectEqual(@as(usize, 1), node_w8a16_int8_weight_loader.contract.type_pairs.len);
    try std.testing.expectEqual(fusion.contract.DType.int8, node_w8a16_int8_weight_loader.contract.type_pairs[0].in.dtype);
    try std.testing.expectEqual(fusion.contract.DType.int8, node_w8a16_int8_weight_loader.contract.type_pairs[0].out.dtype);

    // NAX_MATMUL_SLOT_CONTRACTS.act accepts .tile_2d source_loader.
    try std.testing.expectEqual(fusion.contract.Granularity.tile_2d, fusion.graphs.NAX_MATMUL_SLOT_CONTRACTS.act.accepted_granularity);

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
        try std.testing.expect(std.mem.eql(u8, second_buf, "w_q") or std.mem.eql(u8, second_buf, "w_gu") or std.mem.eql(u8, second_buf, "w_packed"));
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
        "nax_int8_moe_i8_b256f_bf16",
        "nax_int8_moe_i8_b256f_scatter_f32",
        "nax_int8_moe_hint4l_g16_bf16",
        "nax_int8_moe_hint4l_g16_scatter_f32",
        "nax_int8_moe_hint4m_g32_bf16",
        "nax_int8_moe_hint8_packed_bf16",
        "nax_int8_moe_mxfp4_bf16",
        "nax_int8_moe_mxfp4_scatter_f32",
        "nax_int8_gemv_i8_b256f_m1_bf16",
        "nax_int8_gemv_i8_b256f_m4_bf16",
        "nax_int8_gemv_hint8_packed_m1_bf16",
        "nax_int8_gemv_hint4l_g16_m1_bf16",
        "nax_int8_gemv_hint4l_g16_m1_residual_bf16",
        "nax_int8_gemv_hint4m_g32_m1_bf16",
        "nax_int8_gemv_mxfp4_m1_bf16",
    };
    inline for (expected_nax_int8_ids) |gid| {
        try std.testing.expectEqual(fusion.contract.KernelGroup.nax_int8, fusion.graphs.graphGroup(gid));
    }

    var dev_nax_int8: usize = 0;
    inline for (fusion.graphs.DEVICE_SMOKE_GRAPHS) |entry| {
        if (entry.group == .nax_int8) dev_nax_int8 += 1;
    }
    try std.testing.expectEqual(EXPECTED_DEV_GRAPH_COUNT, dev_nax_int8);

    var aot_nax_int8: usize = 0;
    inline for (fusion.graphs.PHASE1_AOT_MATRIX) |entry| {
        if (entry.group == .nax_int8) aot_nax_int8 += 1;
    }
    try std.testing.expectEqual(EXPECTED_AOT_GRAPH_COUNT, aot_nax_int8);

    // Two-stage Split-K graph stage 1 also binds .act and uses nax_int8/ headers.
    const s1 = fusion.graphs.graph_nax_gemm_i8_b256f_splitk2.two_stage.stage1;
    try std.testing.expect(s1.matmul.slots.act != null);
    try std.testing.expectEqualStrings("int8_dense_act_loader", s1.matmul.slots.act.?.id);
    const s1_abi = comptime fusion.params.deriveRootAbiLayout(s1, .metal);
    try std.testing.expectEqualStrings("x_q", s1_abi.buffers[0].name);
    try std.testing.expectEqualStrings("w_q", s1_abi.buffers[1].name);
}

test {
    _ = dispatch;
}
