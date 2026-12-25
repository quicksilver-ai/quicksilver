// SPDX-License-Identifier: Apache-2.0
//! Composable Apple Metal 4.0 NAX INT8 fusion nodes, graphs, HostParams types, and AOT matrices
//! owned directly by `quickgroup-nax-int8` (#905).

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;
const fus_graphs = fusion.graphs;

const ALL_BACKENDS = fus_graphs.ALL_BACKENDS;
const ALL_VT = fus_graphs.ALL_VT;
const ALL_ADDR = fus_graphs.ALL_ADDR;
const ALL_DOMAINS = fus_graphs.ALL_DOMAINS;
const ALL_DOMAINS_WITH_INDEXED = fus_graphs.ALL_DOMAINS_WITH_INDEXED;
const TILE_1x64x16 = fus_graphs.TILE_1x64x16;
const RATIO_1_1 = fus_graphs.RATIO_1_1;
const METAL_ONLY_BACKEND = fus_graphs.METAL_ONLY_BACKEND;
const ROOT_OPERAND_CONSTRAINTS = fus_graphs.ROOT_OPERAND_CONSTRAINTS;
const GEMV_SLOT_CONTRACTS = fus_graphs.GEMV_SLOT_CONTRACTS;
const refMapCore = fus_graphs.refMapCore;
const node_store_bf16_elem = fus_graphs.node_store_bf16_elem;
const graph_smoke_map_identity = fus_graphs.graph_smoke_map_identity;

const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_I8: c.ValueType = .{ .dtype = .int8 };
const VT_U8: c.ValueType = .{ .dtype = .uint8 };
const VT_U32: c.ValueType = .{ .dtype = .uint32 };
const VT_U64: c.ValueType = .{ .dtype = .uint64 };
const VT_HINT8: c.ValueType = .{ .quant = .hint8_h256 };
const VT_HINT4L: c.ValueType = .{ .quant = .hint4l_g16_h256 };
const VT_HINT4M: c.ValueType = .{ .quant = .hint4m_g32_h256 };
const VT_Q8_0: c.ValueType = .{ .quant = .gguf_q8_0 };
const VT_MXFP4: c.ValueType = .{ .quant = .mxfp4 };

pub const AotMatrixEntry = fus_graphs.AotMatrixEntry;

const TILE_NAX_I8 = [_]c.TileShape{
    .{ .m = 64, .n = 128, .k = 256 },
    .{ .m = 128, .n = 64, .k = 256 },
    .{ .m = 64, .n = 64, .k = 256 },
    .{ .m = 64, .n = 64, .k = 32 },
    .{ .m = 32, .n = 64, .k = 256 },
    .{ .m = 16, .n = 64, .k = 256 },
    .{ .m = 16, .n = 32, .k = 256 },
    .{ .m = 32, .n = 256, .k = 256 },
    .{ .m = 64, .n = 256, .k = 256 },
    .{ .m = 16, .n = 16, .k = 16 },
};

fn refNaxMatmulCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_matmul_core");
}

fn refInt8DenseActLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("int8_dense_act_loader");
}

fn refBf16DenseActLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("bf16_dense_act_loader");
}

fn refInt8TileWeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("int8_tile_weight_loader");
}

fn refInt8PairedGateUpLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("int8_paired_gate_up_loader");
}

fn refHint4lG16TgpWeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("hint4l_g16_tgp_weight_loader");
}

fn refHint4mG32TgpWeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("hint4m_g32_tgp_weight_loader");
}

fn refHint8PackedTgpWeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("hint8_packed_tgp_weight_loader");
}

fn refHint8InlineScaleFold(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("hint8_inline_scale_fold");
}

fn refHint8GemvScaleFold(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("hint8_gemv_scale_fold");
}

fn refMxfp4Int8TgpWeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("mxfp4_int8_tgp_weight_loader");
}

fn refMxfp4Int8InlineScaleFold(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("mxfp4_int8_inline_scale_fold");
}

fn refMxfp4GemvScaleFold(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("mxfp4_gemv_scale_fold");
}

fn refMxfp4SplitInt8TgpWeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("mxfp4_split_int8_tgp_weight_loader");
}

fn refMxfp4SplitInt8InlineScaleFold(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("mxfp4_split_int8_inline_scale_fold");
}

fn refMxfp4SplitGemvScaleFold(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("mxfp4_split_gemv_scale_fold");
}

fn refNaxInt8MoeCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_int8_moe_core");
}

fn refNaxInt8GemvCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_int8_gemv_core");
}

fn refBf16GemvM1ActLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("bf16_gemv_m1_act_loader");
}

fn refBf16GemvM4ActLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("bf16_gemv_m4_act_loader");
}

fn refNaxInt8MoeWeightedScatterStore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_int8_moe_weighted_scatter_store");
}

fn refGgufQ80Int8TgpWeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("gguf_q8_0_int8_tgp_weight_loader");
}

fn refGgufQ80InlineScaleFold(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("gguf_q8_0_inline_scale_fold");
}

fn refNaxResidualAddStoreBf16(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_residual_add_store_bf16");
}

fn refNaxBiasAddStoreBf16(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_bias_add_store_bf16");
}

fn refB256fScaleFold(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("b256f_scale_fold");
}

fn refRowScaleFold(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("row_scale_fold");
}

fn refB256fPairedScaleFold(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("b256f_paired_scale_fold");
}

fn refB256fRowMajorScaleFold(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("b256f_row_major_scale_fold");
}

fn refW8a16Int8WeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("w8a16_int8_weight_loader");
}

fn refW8a16B256fScaleFold(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("w8a16_b256f_scale_fold");
}

fn refNaxStoreBf16(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_store_bf16");
}

fn refNaxRowScaleStoreBf16(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_row_scale_store_bf16");
}

fn refNaxStoreSplitKPartials(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_store_splitk_partials");
}

fn refSplitKReduceLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("splitk_reduce_loader");
}

fn refNaxSwigluFwhtScale(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_swiglu_fwht_scale");
}

fn refNaxSwigluFwhtQuantStore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_swiglu_fwht_quant_store");
}

// ── FUS-4 Apple Metal 4.0 NAX Fused GEMM Nodes & Graphs (LIN-04, MOE-11) ────

pub const node_int8_dense_act_loader: tree.KernelNode = tree.KernelNode.init(
    "int8_dense_act_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_q", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 16,
        .block_k = 32,
        .cpp_symbol = "Int8DenseActLoader",
        .cpp_header = "nax_int8/nax_int8_k_fold_hooks.qkh.hpp",
    },
    refInt8DenseActLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_bf16_dense_act_loader: tree.KernelNode = tree.KernelNode.init(
    "bf16_dense_act_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_rot", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 8,
        .block_k = 32,
        .cpp_symbol = "Bf16DenseActLoader",
        .cpp_header = "nax_int8/nax_int8_k_fold_hooks.qkh.hpp",
    },
    refBf16DenseActLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_bf16_gemv_m1_act_loader: tree.KernelNode = tree.KernelNode.init(
    "bf16_gemv_m1_act_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_rot", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "Bf16GemvM1ActLoader",
        .cpp_header = "nax_int8/nax_int8_gemv_core.qkh.hpp",
    },
    refBf16GemvM1ActLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_bf16_gemv_m4_act_loader: tree.KernelNode = tree.KernelNode.init(
    "bf16_gemv_m4_act_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_rot", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 4,
        .block_k = 32,
        .cpp_symbol = "Bf16GemvM4ActLoader",
        .cpp_header = "nax_int8/nax_int8_gemv_core.qkh.hpp",
    },
    refBf16GemvM4ActLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_int8_tile_weight_loader: tree.KernelNode = .{
    .id = "int8_tile_weight_loader",
    .contract = .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_q", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{ .row_idx = false, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 256,
        .cpp_symbol = "Int8TileWeightLoader",
        .cpp_header = "nax_int8/nax_int8_k_fold_hooks.qkh.hpp",
    },
    .cpu_ref = refInt8TileWeightLoader,
    .impls = METAL_ONLY_BACKEND,
    .prologue = null,
    .epilogue = null,
};

pub const node_int8_paired_gate_up_loader: tree.KernelNode = .{
    .id = "int8_paired_gate_up_loader",
    .contract = .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_gu", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{ .row_idx = false, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 256,
        .cpp_symbol = "Int8PairedGateUpLoader",
        .cpp_header = "nax_int8/nax_int8_k_fold_hooks.qkh.hpp",
    },
    .cpu_ref = refInt8PairedGateUpLoader,
    .impls = METAL_ONLY_BACKEND,
    .prologue = null,
    .epilogue = null,
};

pub const node_hint4l_g16_tgp_weight_loader: tree.KernelNode = tree.KernelNode.init(
    "hint4l_g16_tgp_weight_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_HINT4L, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_packed", .spec = .{ .buffer_ro = .{ .value_type = VT_HINT4L, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "mscales", .spec = .{ .buffer_ro = .{ .value_type = VT_U64, .addr_space = .device_global, .index_domain = .block } }, .required = true },
        },
        .needs_context = .{ .row_idx = false, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 256,
        .cpp_symbol = "Hint4lG16TgpWeightLoader",
        .cpp_header = "nax_int8/nax_int8_hint_loaders.qkh.hpp",
    },
    refHint4lG16TgpWeightLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_hint8_packed_tgp_weight_loader: tree.KernelNode = tree.KernelNode.init(
    "hint8_packed_tgp_weight_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_HINT8, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_packed", .spec = .{ .buffer_ro = .{ .value_type = VT_HINT8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{ .row_idx = false, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 256,
        .cpp_symbol = "Hint8PackedTgpWeightLoader",
        .cpp_header = "nax_int8/nax_int8_hint_loaders.qkh.hpp",
    },
    refHint8PackedTgpWeightLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_hint8_inline_scale_fold: tree.KernelNode = tree.KernelNode.init(
    "hint8_inline_scale_fold",
    .{
        .role = .k_fold,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .block_1d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_s", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = false, .k_idx = false, .batch_idx = false, .group_idx = true, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 256,
        .cpp_symbol = "Hint8InlineScaleFold",
        .cpp_header = "nax_int8/nax_int8_hint_loaders.qkh.hpp",
    },
    refHint8InlineScaleFold,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_hint4m_g32_tgp_weight_loader: tree.KernelNode = tree.KernelNode.init(
    "hint4m_g32_tgp_weight_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_HINT4M, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_packed", .spec = .{ .buffer_ro = .{ .value_type = VT_HINT4M, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "mscales", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .block } }, .required = true },
        },
        .needs_context = .{ .row_idx = false, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 256,
        .cpp_symbol = "Hint4mG32TgpWeightLoader",
        .cpp_header = "nax_int8/nax_int8_hint_loaders.qkh.hpp",
    },
    refHint4mG32TgpWeightLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_hint8_gemv_scale_fold: tree.KernelNode = tree.KernelNode.init(
    "hint8_gemv_scale_fold",
    .{
        .role = .k_fold,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .block_1d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{},
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "Hint8GemvScaleFold",
        .cpp_header = "nax_int8/nax_int8_hint_loaders.qkh.hpp",
    },
    refHint8GemvScaleFold,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_mxfp4_int8_tgp_weight_loader: tree.KernelNode = tree.KernelNode.init(
    "mxfp4_int8_tgp_weight_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_MXFP4, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_packed", .spec = .{ .buffer_ro = .{ .value_type = VT_MXFP4, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{ .row_idx = false, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 32,
        .cpp_symbol = "Mxfp4Int8TgpWeightLoader",
        .cpp_header = "nax_int8/nax_int8_mxfp4_loader.qkh.hpp",
    },
    refMxfp4Int8TgpWeightLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_mxfp4_int8_inline_scale_fold: tree.KernelNode = tree.KernelNode.init(
    "mxfp4_int8_inline_scale_fold",
    .{
        .role = .k_fold,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .block_1d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_scale", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = false, .k_idx = false, .batch_idx = false, .group_idx = true, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 32,
        .cpp_symbol = "Mxfp4Int8InlineScaleFold",
        .cpp_header = "nax_int8/nax_int8_mxfp4_loader.qkh.hpp",
    },
    refMxfp4Int8InlineScaleFold,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_mxfp4_gemv_scale_fold: tree.KernelNode = tree.KernelNode.init(
    "mxfp4_gemv_scale_fold",
    .{
        .role = .k_fold,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .block_1d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{},
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "Mxfp4GemvScaleFold",
        .cpp_header = "nax_int8/nax_int8_mxfp4_loader.qkh.hpp",
    },
    refMxfp4GemvScaleFold,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_mxfp4_split_int8_tgp_weight_loader: tree.KernelNode = tree.KernelNode.init(
    "mxfp4_split_int8_tgp_weight_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_MXFP4, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_nibbles", .spec = .{ .buffer_ro = .{ .value_type = VT_MXFP4, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "w_scales", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .group } }, .required = true },
        },
        .needs_context = .{ .row_idx = false, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = true, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 32,
        .cpp_symbol = "Mxfp4SplitInt8TgpWeightLoader",
        .cpp_header = "nax_int8/nax_int8_mxfp4_loader.qkh.hpp",
    },
    refMxfp4SplitInt8TgpWeightLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_mxfp4_split_int8_inline_scale_fold: tree.KernelNode = tree.KernelNode.init(
    "mxfp4_split_int8_inline_scale_fold",
    .{
        .role = .k_fold,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .block_1d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_scale", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = false, .k_idx = false, .batch_idx = false, .group_idx = true, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 32,
        .cpp_symbol = "Mxfp4SplitInt8InlineScaleFold",
        .cpp_header = "nax_int8/nax_int8_mxfp4_loader.qkh.hpp",
    },
    refMxfp4SplitInt8InlineScaleFold,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_mxfp4_split_gemv_scale_fold: tree.KernelNode = tree.KernelNode.init(
    "mxfp4_split_gemv_scale_fold",
    .{
        .role = .k_fold,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .block_1d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{},
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 32,
        .cpp_symbol = "Mxfp4SplitGemvScaleFold",
        .cpp_header = "nax_int8/nax_int8_mxfp4_loader.qkh.hpp",
    },
    refMxfp4SplitGemvScaleFold,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_gguf_q8_0_int8_tgp_weight_loader: tree.KernelNode = tree.KernelNode.init(
    "gguf_q8_0_int8_tgp_weight_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_Q8_0, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_packed", .spec = .{ .buffer_ro = .{ .value_type = VT_Q8_0, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{ .row_idx = false, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 32,
        .cpp_symbol = "GgufQ80Int8TgpWeightLoader",
        .cpp_header = "nax_int8/nax_int8_q80_loader.qkh.hpp",
    },
    refGgufQ80Int8TgpWeightLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_gguf_q8_0_inline_scale_fold: tree.KernelNode = tree.KernelNode.init(
    "gguf_q8_0_inline_scale_fold",
    .{
        .role = .k_fold,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .block_1d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_scale", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = false, .k_idx = false, .batch_idx = false, .group_idx = true, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 32,
        .cpp_symbol = "GgufQ80InlineScaleFold",
        .cpp_header = "nax_int8/nax_int8_k_fold_hooks.qkh.hpp",
    },
    refGgufQ80InlineScaleFold,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_b256f_scale_fold: tree.KernelNode = .{
    .id = "b256f_scale_fold",
    .contract = .{
        .role = .k_fold,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .block_1d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_s", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "w_s", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = true, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 256,
        .cpp_symbol = "B256fScaleFold",
        .cpp_header = "nax_int8/nax_int8_k_fold_hooks.qkh.hpp",
    },
    .cpu_ref = refB256fScaleFold,
    .impls = METAL_ONLY_BACKEND,
    .prologue = null,
    .epilogue = null,
};

pub const node_row_scale_fold: tree.KernelNode = .{
    .id = "row_scale_fold",
    .contract = .{
        .role = .k_fold,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .block_1d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_s", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = false, .k_idx = false, .batch_idx = false, .group_idx = true, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 256,
        .cpp_symbol = "RowScaleFold",
        .cpp_header = "nax_int8/nax_int8_k_fold_hooks.qkh.hpp",
    },
    .cpu_ref = refRowScaleFold,
    .impls = METAL_ONLY_BACKEND,
    .prologue = null,
    .epilogue = null,
};

pub const node_b256f_paired_scale_fold: tree.KernelNode = .{
    .id = "b256f_paired_scale_fold",
    .contract = .{
        .role = .k_fold,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .block_1d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_s", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "ws_gu", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = true, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 256,
        .cpp_symbol = "B256fPairedScaleFold",
        .cpp_header = "nax_int8/nax_int8_k_fold_hooks.qkh.hpp",
    },
    .cpu_ref = refB256fPairedScaleFold,
    .impls = METAL_ONLY_BACKEND,
    .prologue = null,
    .epilogue = null,
};

pub const node_b256f_row_major_scale_fold: tree.KernelNode = .{
    .id = "b256f_row_major_scale_fold",
    .contract = .{
        .role = .k_fold,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .block_1d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_s", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "w_s", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = true, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 32,
        .block_k = 256,
        .cpp_symbol = "B256fRowMajorScaleFold",
        .cpp_header = "nax_int8/nax_int8_k_fold_hooks.qkh.hpp",
    },
    .cpu_ref = refB256fRowMajorScaleFold,
    .impls = METAL_ONLY_BACKEND,
    .prologue = null,
    .epilogue = null,
};

pub const node_b256f_mixed_scale_fold: tree.KernelNode = .{
    .id = "b256f_mixed_scale_fold",
    .contract = .{
        .role = .k_fold,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .block_1d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_s", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "w_s", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = true, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 16,
        .block_k = 256,
        .cpp_symbol = "B256fMixedScaleFold",
        .cpp_header = "nax_int8/nax_int8_k_fold_hooks.qkh.hpp",
    },
    .cpu_ref = refB256fRowMajorScaleFold,
    .impls = METAL_ONLY_BACKEND,
    .prologue = null,
    .epilogue = null,
};

pub const node_b256f_blk_major_direct_scale_fold: tree.KernelNode = .{
    .id = "b256f_blk_major_direct_scale_fold",
    .contract = .{
        .role = .k_fold,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .block_1d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_s", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "w_s", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = true, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 16,
        .block_k = 256,
        .cpp_symbol = "B256fBlkMajorDirectScaleFold",
        .cpp_header = "nax_int8/nax_int8_k_fold_hooks.qkh.hpp",
    },
    .cpu_ref = refB256fScaleFold,
    .impls = METAL_ONLY_BACKEND,
    .prologue = null,
    .epilogue = null,
};

pub const node_w8a16_int8_weight_loader: tree.KernelNode = .{
    .id = "w8a16_int8_weight_loader",
    .contract = .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_I8, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_q", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{ .row_idx = false, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 16,
        .block_k = 256,
        .cpp_symbol = "W8a16Int8WeightLoader",
        .cpp_header = "nax_int8/nax_int8_k_fold_hooks.qkh.hpp",
    },
    .cpu_ref = refW8a16Int8WeightLoader,
    .impls = METAL_ONLY_BACKEND,
    .prologue = null,
    .epilogue = null,
};

pub const node_w8a16_b256f_scale_fold: tree.KernelNode = .{
    .id = "w8a16_b256f_scale_fold",
    .contract = .{
        .role = .k_fold,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .block_1d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_s", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
        },
        .needs_context = .{ .row_idx = false, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = true, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 16,
        .block_k = 256,
        .cpp_symbol = "W8a16B256fScaleFold",
        .cpp_header = "nax_int8/nax_int8_k_fold_hooks.qkh.hpp",
    },
    .cpu_ref = refW8a16B256fScaleFold,
    .impls = METAL_ONLY_BACKEND,
    .prologue = null,
    .epilogue = null,
};

pub const node_nax_store_bf16: tree.KernelNode = .{
    .id = "nax_store_bf16",
    .contract = .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 256,
        .cpp_symbol = "NaxStoreBf16",
        .cpp_header = "nax_int8/nax_int8_epilogues.qkh.hpp",
    },
    .cpu_ref = refNaxStoreBf16,
    .impls = METAL_ONLY_BACKEND,
    .prologue = null,
    .epilogue = null,
};

pub const node_nax_row_scale_store_bf16: tree.KernelNode = .{
    .id = "nax_row_scale_store_bf16",
    .contract = .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_s", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .col } }, .required = true },
            .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 256,
        .cpp_symbol = "NaxRowScaleStoreBf16",
        .cpp_header = "nax_int8/nax_int8_epilogues.qkh.hpp",
    },
    .cpu_ref = refNaxRowScaleStoreBf16,
    .impls = METAL_ONLY_BACKEND,
    .prologue = null,
    .epilogue = null,
};

pub const node_nax_residual_add_store_bf16: tree.KernelNode = tree.KernelNode.init(
    "nax_residual_add_store_bf16",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "residual", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 256,
        .cpp_symbol = "NaxResidualAddStoreBf16",
        .cpp_header = "nax_int8/nax_int8_epilogues.qkh.hpp",
    },
    refNaxResidualAddStoreBf16,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_nax_bias_add_store_bf16: tree.KernelNode = tree.KernelNode.init(
    "nax_bias_add_store_bf16",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "bias", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .col } }, .required = true },
            .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 256,
        .cpp_symbol = "NaxBiasAddStoreBf16",
        .cpp_header = "nax_int8/nax_int8_epilogues.qkh.hpp",
    },
    refNaxBiasAddStoreBf16,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_nax_int8_moe_weighted_scatter_store: tree.KernelNode = tree.KernelNode.init(
    "nax_int8_moe_weighted_scatter_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "scatter_indices", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
            .{ .name = "route_weights", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "y_out", .spec = .{ .buffer_rw = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 32,
        .block_k = 32,
        .cpp_symbol = "NaxInt8MoeWeightedScatterStore",
        .cpp_header = "nax_int8/nax_int8_moe_core.qkh.hpp",
    },
    refNaxInt8MoeWeightedScatterStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_nax_store_splitk_partials: tree.KernelNode = .{
    .id = "nax_store_splitk_partials",
    .contract = .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y_part", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 256,
        .cpp_symbol = "NaxStoreSplitKPartials",
        .cpp_header = "nax_int8/nax_int8_epilogues.qkh.hpp",
    },
    .cpu_ref = refNaxStoreSplitKPartials,
    .impls = METAL_ONLY_BACKEND,
    .prologue = null,
    .epilogue = null,
};

pub const node_splitk_reduce_loader: tree.KernelNode = .{
    .id = "splitk_reduce_loader",
    .contract = .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "part_in", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "split_k", .spec = .scalar_u32, .required = true },
        },
        .needs_context = .{ .row_idx = false, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = true, .head_idx = false },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "SplitKReduceLoader",
        .cpp_header = "nax_int8/nax_int8_epilogues.qkh.hpp",
    },
    .cpu_ref = refSplitKReduceLoader,
    .impls = ALL_BACKENDS,
    .prologue = null,
    .epilogue = null,
};

pub const node_nax_swiglu_fwht_quant_store: tree.KernelNode = .{
    .id = "nax_swiglu_fwht_quant_store",
    .contract = .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "act_q", .spec = .{ .buffer_wo = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 256,
        .cpp_symbol = "NaxSwigluFwhtQuantStore",
        .cpp_header = "nax_int8/nax_int8_epilogues.qkh.hpp",
    },
    .cpu_ref = refNaxSwigluFwhtQuantStore,
    .impls = METAL_ONLY_BACKEND,
    .prologue = null,
    .epilogue = null,
};

pub const node_nax_swiglu_fwht_scale: tree.KernelNode = .{
    .id = "nax_swiglu_fwht_scale",
    .contract = .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_I8,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "act_s", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "floor_s", .spec = .scalar_f32, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 256,
        .cpp_symbol = "NaxSwigluFwhtScale",
        .cpp_header = "nax_int8/nax_int8_epilogues.qkh.hpp",
    },
    .cpu_ref = refNaxSwigluFwhtScale,
    .impls = METAL_ONLY_BACKEND,
    .prologue = null,
    .epilogue = &node_nax_swiglu_fwht_quant_store,
};

pub const NAX_MATMUL_SLOT_CONTRACTS: tree.GemvSlotContracts = .{
    .act_prepass = GEMV_SLOT_CONTRACTS.act_prepass,
    .act = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_NAX_I8,
        .accepted_type_pairs = &.{
            .{ .in = VT_I8, .out = VT_I8 },
            .{ .in = VT_BF16, .out = VT_BF16 },
        },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = true, .lane_idx = true, .warp_idx = true, .row_len = false, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 4 },
        .supports_load_before_prologue = false,
    },
    .weight = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_NAX_I8,
        .accepted_type_pairs = &.{
            .{ .in = VT_I8, .out = VT_I8 },
            .{ .in = VT_HINT4L, .out = VT_I8 },
            .{ .in = VT_HINT4M, .out = VT_I8 },
            .{ .in = VT_HINT8, .out = VT_I8 },
            .{ .in = VT_Q8_0, .out = VT_I8 },
            .{ .in = VT_MXFP4, .out = VT_I8 },
        },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = false, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = true, .lane_idx = true, .warp_idx = true, .row_len = false, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 4 },
        .supports_load_before_prologue = false,
    },
    .k_fold = .{
        .accepted_granularity = .block_1d,
        .accepted_tiles = &TILE_NAX_I8,
        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = true, .lane_idx = true, .warp_idx = true, .row_len = false, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 4 },
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_NAX_I8,
        .accepted_type_pairs = &.{
            .{ .in = VT_F32, .out = VT_BF16 },
            .{ .in = VT_F32, .out = VT_F32 },
            .{ .in = VT_F32, .out = VT_I8 },
        },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = true, .group_idx = false, .lane_idx = true, .warp_idx = true, .row_len = true, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS_WITH_INDEXED, .max_buffers = 4 },
        .supports_load_before_prologue = false,
    },
};

const NAX_INT8_MOE_OPERAND_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS_WITH_INDEXED,
    .max_buffers = 16,
};

const NAX_INT8_MOE_CORE_CONTRACT: c.NodeContract = .{
    .role = .core_matmul,
    .in_arity = 2,
    .out_arity = 1,
    .granularity = .tile_2d,
    .supported_tiles = &TILE_NAX_I8,
    .type_pairs = &.{.{ .in = VT_I8, .out = VT_F32 }},
    .width_ratio = RATIO_1_1,
    .output_transform = .none,
    .operands = &.{
        .{ .name = "expert_offsets", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        .{ .name = "token_indices", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        .{ .name = "num_experts", .spec = .scalar_u32, .required = true },
        .{ .name = "num_tokens", .spec = .scalar_u32, .required = true },
        .{ .name = "total_assignments", .spec = .scalar_u32, .required = true },
        .{ .name = "n_dim", .spec = .scalar_u32, .required = true },
        .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
    },
    .needs_context = c.ContextMask.empty,
    .load_schedule = .default,
    .block_m = 32,
    .block_k = 32,
    .cpp_symbol = "NaxInt8MoeCore",
    .cpp_header = "nax_int8/nax_int8_moe_core.qkh.hpp",
};

const NAX_INT8_GEMV_CORE_CONTRACT: c.NodeContract = .{
    .role = .core_matmul,
    .in_arity = 2,
    .out_arity = 1,
    .granularity = .tile_2d,
    .supported_tiles = &TILE_NAX_I8,
    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
    .width_ratio = RATIO_1_1,
    .output_transform = .none,
    .operands = &.{
        .{ .name = "m_dim", .spec = .scalar_u32, .required = true },
        .{ .name = "n_dim", .spec = .scalar_u32, .required = true },
        .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
    },
    .needs_context = c.ContextMask.empty,
    .load_schedule = .default,
    .block_m = 1,
    .block_k = 32,
    .cpp_symbol = "NaxInt8GemvCore",
    .cpp_header = "nax_int8/nax_int8_gemv_core.qkh.hpp",
};

const NAX_MATMUL_CORE_CONTRACT: c.NodeContract = .{
    .role = .core_matmul,
    .in_arity = 2,
    .out_arity = 1,
    .granularity = .tile_2d,
    .supported_tiles = &TILE_NAX_I8,
    .type_pairs = &.{.{ .in = VT_I8, .out = VT_F32 }},
    .width_ratio = RATIO_1_1,
    .output_transform = .none,
    .operands = &.{
        .{ .name = "m_dim", .spec = .scalar_u32, .required = true },
        .{ .name = "n_dim", .spec = .scalar_u32, .required = true },
        .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
    },
    .needs_context = c.ContextMask.empty,
    .load_schedule = .default,
    .block_m = 64,
    .block_k = 256,
    .cpp_symbol = "NaxMatmulCore",
    .cpp_header = "nax_int8/nax_int8_matmul_core.qkh.hpp",
};

/// FUS-4 `LIN-04` (WROW=0, B256F, MODE2_PIPE): 64x128x256 INT8 block-scaled NAX GEMM -> BF16.
pub const graph_nax_gemm_i8_b256f_bf16: tree.Graph = .{
    .single = .{
        .matmul = .{
            .id = "nax_gemm_i8_b256f_bf16",
            .contract = NAX_MATMUL_CORE_CONTRACT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .tile_config = .{
                .bm = 64,
                .bn = 128,
                .fg = 256,
                .nsg = 8,
                .sg_b = 8,
                .mode2_pipe = true,
                .paired_n = false,
                .split_k = 1,
                .swz = 2,
                .comptime_n = 0,
                .comptime_k = 0,
                .bf16_layout = null,
            },
            .weight_value_type = null,
            .cpu_ref = refNaxMatmulCore,
            .impls = METAL_ONLY_BACKEND,
            .consumed_slots = tree.GemvConsumedSlots.standard,
            .index_slots = tree.GemvIndexSlots.none,
            .index_slot_contracts = tree.GemvIndexSlotContracts.default_contracts,
            .slots = .{
                .act_prepass = null,
                .act = &node_int8_dense_act_loader,
                .weight = &node_int8_tile_weight_loader,
                .k_fold = &node_b256f_scale_fold,
                .store = &node_nax_store_bf16,
            },
            .slot_contracts = NAX_MATMUL_SLOT_CONTRACTS,
        },
    },
};

/// FUS-4 `LIN-04` (WROW=0, B256F, MODE2_PIPE, Qwen4 served 128x64 tile): 128x64x256 NSG=8 SWZ=3 -> BF16.
pub const graph_nax_gemm_i8_b256f_128x64_bf16: tree.Graph = .{
    .single = .{
        .matmul = .{
            .id = "nax_gemm_i8_b256f_128x64_bf16",
            .contract = NAX_MATMUL_CORE_CONTRACT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .tile_config = .{
                .bm = 128,
                .bn = 64,
                .fg = 256,
                .nsg = 8,
                .sg_b = 8,
                .mode2_pipe = true,
                .paired_n = false,
                .split_k = 1,
                .swz = 3,
                .comptime_n = 0,
                .comptime_k = 0,
                .bf16_layout = null,
            },
            .weight_value_type = null,
            .cpu_ref = refNaxMatmulCore,
            .impls = METAL_ONLY_BACKEND,
            .consumed_slots = tree.GemvConsumedSlots.standard,
            .index_slots = tree.GemvIndexSlots.none,
            .index_slot_contracts = tree.GemvIndexSlotContracts.default_contracts,
            .slots = .{
                .act_prepass = null,
                .act = &node_int8_dense_act_loader,
                .weight = &node_int8_tile_weight_loader,
                .k_fold = &node_b256f_scale_fold,
                .store = &node_nax_store_bf16,
            },
            .slot_contracts = NAX_MATMUL_SLOT_CONTRACTS,
        },
    },
};

/// FUS-4 `LIN-04` (WROW=0, B256F, MODE2_PIPE, Qwen4 served 128x64 tile, N=9856 K=2048 Attn QKV).
pub const graph_nax_gemm_i8_b256f_128x64_n9856_k2048_bf16: tree.Graph = .{
    .single = .{
        .matmul = .{
            .id = "nax_gemm_i8_b256f_128x64_n9856_k2048_bf16",
            .contract = NAX_MATMUL_CORE_CONTRACT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .tile_config = .{
                .bm = 128,
                .bn = 64,
                .fg = 256,
                .nsg = 8,
                .sg_b = 8,
                .mode2_pipe = true,
                .paired_n = false,
                .split_k = 1,
                .swz = 3,
                .comptime_n = 9856,
                .comptime_k = 2048,
                .bf16_layout = null,
            },
            .weight_value_type = null,
            .cpu_ref = refNaxMatmulCore,
            .impls = METAL_ONLY_BACKEND,
            .consumed_slots = tree.GemvConsumedSlots.standard,
            .index_slots = tree.GemvIndexSlots.none,
            .index_slot_contracts = tree.GemvIndexSlotContracts.default_contracts,
            .slots = graph_nax_gemm_i8_b256f_128x64_bf16.single.matmul.slots,
            .slot_contracts = NAX_MATMUL_SLOT_CONTRACTS,
        },
    },
};

/// FUS-4 `LIN-04` (WROW=0, B256F, MODE2_PIPE, Qwen4 served 64x128 tile, N=12288 K=2048 GDN QKVZ).
pub const graph_nax_gemm_i8_b256f_64x128_n12288_k2048_bf16: tree.Graph = .{
    .single = .{
        .matmul = .{
            .id = "nax_gemm_i8_b256f_64x128_n12288_k2048_bf16",
            .contract = NAX_MATMUL_CORE_CONTRACT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .tile_config = .{
                .bm = 64,
                .bn = 128,
                .fg = 256,
                .nsg = 8,
                .sg_b = 8,
                .mode2_pipe = true,
                .paired_n = false,
                .split_k = 1,
                .swz = 2,
                .comptime_n = 12288,
                .comptime_k = 2048,
                .bf16_layout = null,
            },
            .weight_value_type = null,
            .cpu_ref = refNaxMatmulCore,
            .impls = METAL_ONLY_BACKEND,
            .consumed_slots = tree.GemvConsumedSlots.standard,
            .index_slots = tree.GemvIndexSlots.none,
            .index_slot_contracts = tree.GemvIndexSlotContracts.default_contracts,
            .slots = graph_nax_gemm_i8_b256f_bf16.single.matmul.slots,
            .slot_contracts = NAX_MATMUL_SLOT_CONTRACTS,
        },
    },
};

/// FUS-4 `LIN-04` (WROW=1, B/R, MODE2_PIPE): 64x128x256 INT8 per-row-weight NAX GEMM -> BF16.
pub const graph_nax_gemm_i8_br_bf16: tree.Graph = .{
    .single = .{
        .matmul = .{
            .id = "nax_gemm_i8_br_bf16",
            .contract = NAX_MATMUL_CORE_CONTRACT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .tile_config = .{
                .bm = 64,
                .bn = 128,
                .fg = 256,
                .nsg = 8,
                .sg_b = 8,
                .mode2_pipe = true,
                .paired_n = false,
                .split_k = 1,
                .swz = 2,
                .comptime_n = 0,
                .comptime_k = 0,
                .bf16_layout = null,
            },
            .weight_value_type = null,
            .cpu_ref = refNaxMatmulCore,
            .impls = METAL_ONLY_BACKEND,
            .consumed_slots = tree.GemvConsumedSlots.standard,
            .index_slots = tree.GemvIndexSlots.none,
            .index_slot_contracts = tree.GemvIndexSlotContracts.default_contracts,
            .slots = .{
                .act_prepass = null,
                .act = &node_int8_dense_act_loader,
                .weight = &node_int8_tile_weight_loader,
                .k_fold = &node_row_scale_fold,
                .store = &node_nax_row_scale_store_bf16,
            },
            .slot_contracts = NAX_MATMUL_SLOT_CONTRACTS,
        },
    },
};

/// FUS-4 `LIN-04` (WROW=1, B/R, MODE2_PIPE, Qwen4 served N=2048 K=4096 Attn o_proj).
pub const graph_nax_gemm_i8_br_n2048_k4096_bf16: tree.Graph = .{
    .single = .{
        .matmul = .{
            .id = "nax_gemm_i8_br_n2048_k4096_bf16",
            .contract = NAX_MATMUL_CORE_CONTRACT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .tile_config = .{
                .bm = 64,
                .bn = 128,
                .fg = 256,
                .nsg = 8,
                .sg_b = 16,
                .mode2_pipe = true,
                .paired_n = false,
                .split_k = 1,
                .swz = 2,
                .comptime_n = 2048,
                .comptime_k = 4096,
                .bf16_layout = null,
            },
            .weight_value_type = null,
            .cpu_ref = refNaxMatmulCore,
            .impls = METAL_ONLY_BACKEND,
            .consumed_slots = tree.GemvConsumedSlots.standard,
            .index_slots = tree.GemvIndexSlots.none,
            .index_slot_contracts = tree.GemvIndexSlotContracts.default_contracts,
            .slots = graph_nax_gemm_i8_br_bf16.single.matmul.slots,
            .slot_contracts = NAX_MATMUL_SLOT_CONTRACTS,
        },
    },
};

/// FUS-4 `LIN-04` (X7 TwoStage Split-K = 2): Stage 1 NAX GEMM -> f32 partials, Stage 2 MapCore reduce -> BF16.
pub const graph_nax_gemm_i8_b256f_splitk2: tree.Graph = .{
    .two_stage = .{
        .id = "nax_gemm_i8_b256f_splitk2",
        .partials = .{
            .dtype = .float32,
            .split_k = 2,
        },
        .stage1 = .{
            .matmul = .{
                .id = "nax_gemm_i8_b256f_splitk2_s1",
                .contract = NAX_MATMUL_CORE_CONTRACT,
                .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
                .tile_config = .{
                    .bm = 64,
                    .bn = 128,
                    .fg = 256,
                    .nsg = 8,
                    .sg_b = 8,
                    .mode2_pipe = true,
                    .paired_n = false,
                    .split_k = 2,
                    .swz = 2,
                    .comptime_n = 0,
                    .comptime_k = 0,
                    .bf16_layout = null,
                },
                .weight_value_type = null,
                .cpu_ref = refNaxMatmulCore,
                .impls = METAL_ONLY_BACKEND,
                .consumed_slots = tree.GemvConsumedSlots.standard,
                .index_slots = tree.GemvIndexSlots.none,
                .index_slot_contracts = tree.GemvIndexSlotContracts.default_contracts,
                .slots = .{
                    .act_prepass = null,
                    .act = &node_int8_dense_act_loader,
                    .weight = &node_int8_tile_weight_loader,
                    .k_fold = &node_b256f_scale_fold,
                    .store = &node_nax_store_splitk_partials,
                },
                .slot_contracts = NAX_MATMUL_SLOT_CONTRACTS,
            },
        },
        .stage2 = .{
            .map = .{
                .id = "nax_gemm_i8_b256f_splitk2_s2",
                .contract = graph_smoke_map_identity.single.map.contract,
                .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
                .smem_bytes = 0,
                .smem_decls = &.{},
                .metal_attrs = .full,
                .metal_std = .metal3_2,
                .cpu_ref = refMapCore,
                .impls = ALL_BACKENDS,
                .consumed_slots = tree.MapConsumedSlots.standard,
                .index_slots = tree.MapIndexSlots.none,
                .index_slot_contracts = tree.MapIndexSlotContracts.default_contracts,
                .slots = .{
                    .in = &node_splitk_reduce_loader,
                    .store = &node_store_bf16_elem,
                },
                .slot_contracts = graph_smoke_map_identity.single.map.slot_contracts,
            },
        },
    },
};

/// FUS-4 `MOE-11`: Paired Gate/Up NAX INT8 GEMM + B256F fold + SwiGLU + Splitmix64 + FWHT256 + INT8 Quant.
pub const graph_nax_gemm_i8_swiglu_fwht_quant: tree.Graph = .{
    .single = .{
        .matmul = .{
            .id = "nax_gemm_i8_swiglu_fwht_quant",
            .contract = NAX_MATMUL_CORE_CONTRACT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .tile_config = .{
                .bm = 32,
                .bn = 256,
                .fg = 256,
                .nsg = 8,
                .sg_b = 4,
                .mode2_pipe = false,
                .paired_n = true,
                .split_k = 1,
                .swz = 0,
                .comptime_n = 0,
                .comptime_k = 0,
                .bf16_layout = null,
            },
            .weight_value_type = null,
            .cpu_ref = refNaxMatmulCore,
            .impls = METAL_ONLY_BACKEND,
            .consumed_slots = tree.GemvConsumedSlots.standard,
            .index_slots = tree.GemvIndexSlots.none,
            .index_slot_contracts = tree.GemvIndexSlotContracts.default_contracts,
            .slots = .{
                .act_prepass = null,
                .act = &node_int8_dense_act_loader,
                .weight = &node_int8_paired_gate_up_loader,
                .k_fold = &node_b256f_paired_scale_fold,
                .store = &node_nax_swiglu_fwht_scale,
            },
            .slot_contracts = NAX_MATMUL_SLOT_CONTRACTS,
        },
    },
};

/// FUS-4 `MOE-11` (Qwen4 served INTER=1024 K=2048 shared expert & DFlash2 dense MLP).
pub const graph_nax_gemm_i8_swiglu_fwht_quant_i1024_k2048: tree.Graph = .{
    .single = .{
        .matmul = .{
            .id = "nax_gemm_i8_swiglu_fwht_quant_i1024_k2048",
            .contract = NAX_MATMUL_CORE_CONTRACT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .tile_config = .{
                .bm = 32,
                .bn = 256,
                .fg = 256,
                .nsg = 8,
                .sg_b = 4,
                .mode2_pipe = false,
                .paired_n = true,
                .split_k = 1,
                .swz = 0,
                .comptime_n = 1024,
                .comptime_k = 2048,
                .bf16_layout = null,
            },
            .weight_value_type = null,
            .cpu_ref = refNaxMatmulCore,
            .impls = METAL_ONLY_BACKEND,
            .consumed_slots = tree.GemvConsumedSlots.standard,
            .index_slots = tree.GemvIndexSlots.none,
            .index_slot_contracts = tree.GemvIndexSlotContracts.default_contracts,
            .slots = graph_nax_gemm_i8_swiglu_fwht_quant.single.matmul.slots,
            .slot_contracts = NAX_MATMUL_SLOT_CONTRACTS,
        },
    },
};

/// FUS-4 `LIN-02` (Narrow decode/verify B256F): 32x64x256 NSG=4 INT8 NAX GEMM with row-major [M, K/256] scales.
pub const graph_nax_gemm_i8_narrow_b256f_bf16: tree.Graph = .{
    .single = .{
        .matmul = .{
            .id = "nax_gemm_i8_narrow_b256f_bf16",
            .contract = NAX_MATMUL_CORE_CONTRACT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .tile_config = .{
                .bm = 32,
                .bn = 64,
                .fg = 256,
                .nsg = 4,
                .sg_b = 4,
                .mode2_pipe = false,
                .paired_n = false,
                .split_k = 1,
                .swz = 0,
                .comptime_n = 0,
                .comptime_k = 0,
                .bf16_layout = null,
            },
            .weight_value_type = null,
            .cpu_ref = refNaxMatmulCore,
            .impls = METAL_ONLY_BACKEND,
            .consumed_slots = tree.GemvConsumedSlots.standard,
            .index_slots = tree.GemvIndexSlots.none,
            .index_slot_contracts = tree.GemvIndexSlotContracts.default_contracts,
            .slots = .{
                .act_prepass = null,
                .act = &node_int8_dense_act_loader,
                .weight = &node_int8_tile_weight_loader,
                .k_fold = &node_b256f_row_major_scale_fold,
                .store = &node_nax_store_bf16,
            },
            .slot_contracts = NAX_MATMUL_SLOT_CONTRACTS,
        },
    },
};

/// FUS-4 served `LIN-02` (`gemmI8NarrowB256F`, `BN=64`, `NSG=4`, `WS_BLK_MAJOR=1`):
/// 16x64x256 `execution_simdgroup` NAX GEMM with 4-SG K-block split and TG SRAM reduction.
pub const graph_nax_gemm_i8_narrow_m16_bn64_bf16: tree.Graph = .{
    .single = .{
        .matmul = .{
            .id = "nax_gemm_i8_narrow_m16_bn64_bf16",
            .contract = NAX_MATMUL_CORE_CONTRACT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .tile_config = .{
                .bm = 16,
                .bn = 64,
                .fg = 256,
                .nsg = 4,
                .sg_b = 1,
                .mode2_pipe = false,
                .paired_n = false,
                .split_k = 1,
                .swz = 0,
                .comptime_n = 0,
                .comptime_k = 0,
                .bf16_layout = null,
            },
            .weight_value_type = null,
            .cpu_ref = refNaxMatmulCore,
            .impls = METAL_ONLY_BACKEND,
            .consumed_slots = tree.GemvConsumedSlots.standard,
            .index_slots = tree.GemvIndexSlots.none,
            .index_slot_contracts = tree.GemvIndexSlotContracts.default_contracts,
            .slots = .{
                .act_prepass = null,
                .act = &node_int8_dense_act_loader,
                .weight = &node_int8_tile_weight_loader,
                .k_fold = &node_b256f_mixed_scale_fold,
                .store = &node_nax_store_bf16,
            },
            .slot_contracts = NAX_MATMUL_SLOT_CONTRACTS,
        },
    },
};

/// FUS-4 served `LIN-02` (`gemmI8NarrowB256F`, `BN=32`, `NSG=4`, `WS_BLK_MAJOR=1`, `N <= 2048`).
pub const graph_nax_gemm_i8_narrow_m16_bn32_bf16: tree.Graph = .{
    .single = .{
        .matmul = .{
            .id = "nax_gemm_i8_narrow_m16_bn32_bf16",
            .contract = NAX_MATMUL_CORE_CONTRACT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .tile_config = .{
                .bm = 16,
                .bn = 32,
                .fg = 256,
                .nsg = 4,
                .sg_b = 1,
                .mode2_pipe = false,
                .paired_n = false,
                .split_k = 1,
                .swz = 0,
                .comptime_n = 0,
                .comptime_k = 0,
                .bf16_layout = null,
            },
            .weight_value_type = null,
            .cpu_ref = refNaxMatmulCore,
            .impls = METAL_ONLY_BACKEND,
            .consumed_slots = tree.GemvConsumedSlots.standard,
            .index_slots = tree.GemvIndexSlots.none,
            .index_slot_contracts = tree.GemvIndexSlotContracts.default_contracts,
            .slots = .{
                .act_prepass = null,
                .act = &node_int8_dense_act_loader,
                .weight = &node_int8_tile_weight_loader,
                .k_fold = &node_b256f_mixed_scale_fold,
                .store = &node_nax_store_bf16,
            },
            .slot_contracts = NAX_MATMUL_SLOT_CONTRACTS,
        },
    },
};

/// FUS-4 served `LIN-02` (`gemmI8NarrowB256FBlkMajorXs`, `BN=64`, `NSG=4`, `XS_BLK_MAJOR=1`, `WS_BLK_MAJOR=1`).
pub const graph_nax_gemm_i8_narrow_m16_bn64_xsbm_bf16: tree.Graph = .{
    .single = .{
        .matmul = .{
            .id = "nax_gemm_i8_narrow_m16_bn64_xsbm_bf16",
            .contract = NAX_MATMUL_CORE_CONTRACT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .tile_config = .{
                .bm = 16,
                .bn = 64,
                .fg = 256,
                .nsg = 4,
                .sg_b = 1,
                .mode2_pipe = false,
                .paired_n = false,
                .split_k = 1,
                .swz = 0,
                .comptime_n = 0,
                .comptime_k = 0,
                .bf16_layout = null,
            },
            .weight_value_type = null,
            .cpu_ref = refNaxMatmulCore,
            .impls = METAL_ONLY_BACKEND,
            .consumed_slots = tree.GemvConsumedSlots.standard,
            .index_slots = tree.GemvIndexSlots.none,
            .index_slot_contracts = tree.GemvIndexSlotContracts.default_contracts,
            .slots = .{
                .act_prepass = null,
                .act = &node_int8_dense_act_loader,
                .weight = &node_int8_tile_weight_loader,
                .k_fold = &node_b256f_blk_major_direct_scale_fold,
                .store = &node_nax_store_bf16,
            },
            .slot_contracts = NAX_MATMUL_SLOT_CONTRACTS,
        },
    },
};

/// FUS-4 served `LIN-02` (`gemmI8NarrowB256FBlkMajorXs`, `BN=32`, `NSG=4`, `XS_BLK_MAJOR=1`, `WS_BLK_MAJOR=1`).
pub const graph_nax_gemm_i8_narrow_m16_bn32_xsbm_bf16: tree.Graph = .{
    .single = .{
        .matmul = .{
            .id = "nax_gemm_i8_narrow_m16_bn32_xsbm_bf16",
            .contract = NAX_MATMUL_CORE_CONTRACT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .tile_config = .{
                .bm = 16,
                .bn = 32,
                .fg = 256,
                .nsg = 4,
                .sg_b = 1,
                .mode2_pipe = false,
                .paired_n = false,
                .split_k = 1,
                .swz = 0,
                .comptime_n = 0,
                .comptime_k = 0,
                .bf16_layout = null,
            },
            .weight_value_type = null,
            .cpu_ref = refNaxMatmulCore,
            .impls = METAL_ONLY_BACKEND,
            .consumed_slots = tree.GemvConsumedSlots.standard,
            .index_slots = tree.GemvIndexSlots.none,
            .index_slot_contracts = tree.GemvIndexSlotContracts.default_contracts,
            .slots = .{
                .act_prepass = null,
                .act = &node_int8_dense_act_loader,
                .weight = &node_int8_tile_weight_loader,
                .k_fold = &node_b256f_blk_major_direct_scale_fold,
                .store = &node_nax_store_bf16,
            },
            .slot_contracts = NAX_MATMUL_SLOT_CONTRACTS,
        },
    },
};

/// FUS-2 PR 3 / FUS-4 `LIN-03` (W8A16 pre-rotated NAX GEMV/GEMM): 16x64x256 NSG=4 (CB=2, KS=2) bf16 x int8 -> bf16.
pub const graph_nax_w8a16_b256f_bf16: tree.Graph = .{
    .single = .{
        .matmul = .{
            .id = "nax_w8a16_b256f_bf16",
            .contract = .{
                .role = .core_matmul,
                .in_arity = 2,
                .out_arity = 1,
                .granularity = .tile_2d,
                .supported_tiles = &TILE_NAX_I8,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "m_dim", .spec = .scalar_u32, .required = true },
                    .{ .name = "n_dim", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 16,
                .block_k = 256,
                .cpp_symbol = "NaxW8a16Core",
                .cpp_header = "nax_int8/nax_int8_matmul_core.qkh.hpp",
            },
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .tile_config = .{
                .bm = 16,
                .bn = 64,
                .fg = 256,
                .nsg = 4,
                .sg_b = 1,
                .mode2_pipe = false,
                .paired_n = false,
                .split_k = 1,
                .swz = 0,
                .comptime_n = 0,
                .comptime_k = 0,
                .bf16_layout = null,
            },
            .weight_value_type = VT_I8,
            .cpu_ref = refNaxMatmulCore,
            .impls = METAL_ONLY_BACKEND,
            .consumed_slots = tree.GemvConsumedSlots.standard,
            .index_slots = tree.GemvIndexSlots.none,
            .index_slot_contracts = tree.GemvIndexSlotContracts.default_contracts,
            .slots = .{
                .act_prepass = null,
                .act = &node_bf16_dense_act_loader,
                .weight = &node_w8a16_int8_weight_loader,
                .k_fold = &node_w8a16_b256f_scale_fold,
                .store = &node_nax_store_bf16,
            },
            .slot_contracts = NAX_MATMUL_SLOT_CONTRACTS,
        },
    },
};

/// FUS-2 PR 3 / FUS-4 `LIN-03` (W8A16 narrow N <= 4096): 16x32x256 NSG=4 (CB=1, KS=4) bf16 x int8 -> bf16.
pub const graph_nax_w8a16_b256f_bn32_ks4_bf16: tree.Graph = .{
    .single = .{
        .matmul = .{
            .id = "nax_w8a16_b256f_bn32_ks4_bf16",
            .contract = graph_nax_w8a16_b256f_bf16.single.matmul.contract,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .tile_config = .{
                .bm = 16,
                .bn = 32,
                .fg = 256,
                .nsg = 4,
                .sg_b = 1,
                .mode2_pipe = false,
                .paired_n = false,
                .split_k = 1,
                .swz = 0,
                .comptime_n = 0,
                .comptime_k = 0,
                .bf16_layout = null,
            },
            .weight_value_type = VT_I8,
            .cpu_ref = refNaxMatmulCore,
            .impls = METAL_ONLY_BACKEND,
            .consumed_slots = tree.GemvConsumedSlots.standard,
            .index_slots = tree.GemvIndexSlots.none,
            .index_slot_contracts = tree.GemvIndexSlotContracts.default_contracts,
            .slots = graph_nax_w8a16_b256f_bf16.single.matmul.slots,
            .slot_contracts = NAX_MATMUL_SLOT_CONTRACTS,
        },
    },
};

/// Composable NAX INT8 GEMM with swappable in-TGP HINT4L_G16 weight loader (64x64x256, NSG=4, 14 KiB SMEM).
/// Unpacks nibbles + 4-bit moduli directly into padded double-buffered threadgroup int8 tiles
/// inside `NaxMatmulCore`, reusing `B256fScaleFold` and `NaxStoreBf16` unchanged.
pub const graph_nax_int8_gemm_hint4l_g16_bf16: tree.Graph = .{
    .single = .{
        .matmul = tree.MatmulCore.init(
            "nax_int8_gemm_hint4l_g16_bf16",
            NAX_MATMUL_CORE_CONTRACT,
            ROOT_OPERAND_CONSTRAINTS,
            .{
                .bm = 64,
                .bn = 64,
                .fg = 256,
                .nsg = 4,
                .sg_b = 4,
                .mode2_pipe = false,
                .paired_n = false,
                .split_k = 1,
                .swz = 2,
                .comptime_n = 0,
                .comptime_k = 0,
                .bf16_layout = null,
            },
            null,
            refNaxMatmulCore,
            METAL_ONLY_BACKEND,
            .{
                .act_prepass = null,
                .act = &node_int8_dense_act_loader,
                .weight = &node_hint4l_g16_tgp_weight_loader,
                .k_fold = &node_b256f_scale_fold,
                .store = &node_nax_store_bf16,
            },
            NAX_MATMUL_SLOT_CONTRACTS,
        ),
    },
};

/// Composable NAX INT8 GEMM with swappable in-TGP HINT8_H256 packed 260-byte block loader (64x64x256, NSG=4, 14 KiB SMEM).
/// Reads 256B int8 payloads into padded double-buffered threadgroup tiles and folds inline f32 scales
/// via `Hint8InlineScaleFold`, reusing `NaxMatmulCore` and `NaxStoreBf16` unchanged.
pub const graph_nax_int8_gemm_hint8_packed_bf16: tree.Graph = .{
    .single = .{
        .matmul = tree.MatmulCore.init(
            "nax_int8_gemm_hint8_packed_bf16",
            NAX_MATMUL_CORE_CONTRACT,
            ROOT_OPERAND_CONSTRAINTS,
            .{
                .bm = 64,
                .bn = 64,
                .fg = 256,
                .nsg = 4,
                .sg_b = 4,
                .mode2_pipe = false,
                .paired_n = false,
                .split_k = 1,
                .swz = 2,
                .comptime_n = 0,
                .comptime_k = 0,
                .bf16_layout = null,
            },
            null,
            refNaxMatmulCore,
            METAL_ONLY_BACKEND,
            .{
                .act_prepass = null,
                .act = &node_int8_dense_act_loader,
                .weight = &node_hint8_packed_tgp_weight_loader,
                .k_fold = &node_hint8_inline_scale_fold,
                .store = &node_nax_store_bf16,
            },
            NAX_MATMUL_SLOT_CONTRACTS,
        ),
    },
};

/// Composable NAX INT8 GEMM with swappable in-TGP native INT8 GGUF Q8_0 (FG=32) weight loader
/// (64x64x32, NSG=4, 14 KiB SMEM). Stages raw 32-byte int8 payloads from 34-byte Q8_0 blocks into
/// padded double-buffered threadgroup memory and folds inline f16 block scales via
/// `GgufQ80InlineScaleFold`, reusing `NaxMatmulCore` and `NaxStoreBf16` unchanged.
pub const graph_nax_int8_gemm_q8_0_bf16: tree.Graph = .{
    .single = .{
        .matmul = tree.MatmulCore.init(
            "nax_int8_gemm_q8_0_bf16",
            NAX_MATMUL_CORE_CONTRACT,
            ROOT_OPERAND_CONSTRAINTS,
            .{
                .bm = 64,
                .bn = 64,
                .fg = 32,
                .nsg = 4,
                .sg_b = 4,
                .mode2_pipe = false,
                .paired_n = false,
                .split_k = 1,
                .swz = 2,
                .comptime_n = 0,
                .comptime_k = 0,
                .bf16_layout = null,
            },
            null,
            refNaxMatmulCore,
            METAL_ONLY_BACKEND,
            .{
                .act_prepass = null,
                .act = &node_int8_dense_act_loader,
                .weight = &node_gguf_q8_0_int8_tgp_weight_loader,
                .k_fold = &node_gguf_q8_0_inline_scale_fold,
                .store = &node_nax_store_bf16,
            },
            NAX_MATMUL_SLOT_CONTRACTS,
        ),
    },
};

/// Composable NAX INT8 GEMM composing swappable in-TGP HINT4L_G16 weight loader with swappable
/// `NaxResidualAddStoreBf16` epilogue (`y_out = bf16(acc + float(residual))`), zero new matmul loops.
pub const graph_nax_int8_gemm_hint4l_g16_residual_bf16: tree.Graph = .{
    .single = .{
        .matmul = tree.MatmulCore.init(
            "nax_int8_gemm_hint4l_g16_residual_bf16",
            NAX_MATMUL_CORE_CONTRACT,
            ROOT_OPERAND_CONSTRAINTS,
            .{
                .bm = 64,
                .bn = 64,
                .fg = 256,
                .nsg = 4,
                .sg_b = 4,
                .mode2_pipe = false,
                .paired_n = false,
                .split_k = 1,
                .swz = 2,
                .comptime_n = 0,
                .comptime_k = 0,
                .bf16_layout = null,
            },
            null,
            refNaxMatmulCore,
            METAL_ONLY_BACKEND,
            .{
                .act_prepass = null,
                .act = &node_int8_dense_act_loader,
                .weight = &node_hint4l_g16_tgp_weight_loader,
                .k_fold = &node_b256f_scale_fold,
                .store = &node_nax_residual_add_store_bf16,
            },
            NAX_MATMUL_SLOT_CONTRACTS,
        ),
    },
};

/// Composable NAX INT8 GEMM composing direct B256f INT8 tile weight loader with swappable
/// `NaxBiasAddStoreBf16` epilogue (`y_out = bf16(acc + float(bias[c]))`), using the 64x64 NSG=4
/// `mode2_pipe=false` tile config to avoid the Apple10 +64 regs/thread occupancy cliff.
pub const graph_nax_int8_gemm_b256f_bias_bf16: tree.Graph = .{
    .single = .{
        .matmul = tree.MatmulCore.init(
            "nax_int8_gemm_b256f_bias_bf16",
            NAX_MATMUL_CORE_CONTRACT,
            ROOT_OPERAND_CONSTRAINTS,
            .{
                .bm = 64,
                .bn = 64,
                .fg = 256,
                .nsg = 4,
                .sg_b = 8,
                .mode2_pipe = false,
                .paired_n = false,
                .split_k = 1,
                .swz = 2,
                .comptime_n = 0,
                .comptime_k = 0,
                .bf16_layout = null,
            },
            null,
            refNaxMatmulCore,
            METAL_ONLY_BACKEND,
            .{
                .act_prepass = null,
                .act = &node_int8_dense_act_loader,
                .weight = &node_int8_tile_weight_loader,
                .k_fold = &node_b256f_scale_fold,
                .store = &node_nax_bias_add_store_bf16,
            },
            NAX_MATMUL_SLOT_CONTRACTS,
        ),
    },
};

/// Composable NAX INT8 GEMM composing swappable in-TGP HINT4M_G32 weight loader (`w_packed` + u32
/// `mscales`, 32-element LUT groups) with `B256fScaleFold` and `NaxStoreBf16`.
pub const graph_nax_int8_gemm_hint4m_g32_bf16: tree.Graph = .{
    .single = .{
        .matmul = tree.MatmulCore.init(
            "nax_int8_gemm_hint4m_g32_bf16",
            NAX_MATMUL_CORE_CONTRACT,
            ROOT_OPERAND_CONSTRAINTS,
            .{
                .bm = 64,
                .bn = 64,
                .fg = 256,
                .nsg = 4,
                .sg_b = 4,
                .mode2_pipe = false,
                .paired_n = false,
                .split_k = 1,
                .swz = 2,
                .comptime_n = 0,
                .comptime_k = 0,
                .bf16_layout = null,
            },
            null,
            refNaxMatmulCore,
            METAL_ONLY_BACKEND,
            .{
                .act_prepass = null,
                .act = &node_int8_dense_act_loader,
                .weight = &node_hint4m_g32_tgp_weight_loader,
                .k_fold = &node_b256f_scale_fold,
                .store = &node_nax_store_bf16,
            },
            NAX_MATMUL_SLOT_CONTRACTS,
        ),
    },
};

/// Composable NAX INT8 GEMM composing vectorized 17-byte OCP MXFP4 -> INT8 (FG=32) loader
/// (`qs_mxfp4_byte_to_i8x2[256]`, aligned 64-bit loads, branchless FTZ-safe E8M0 fold) with
/// `NaxStoreBf16`.
pub const graph_nax_int8_gemm_mxfp4_bf16: tree.Graph = .{
    .single = .{
        .matmul = tree.MatmulCore.init(
            "nax_int8_gemm_mxfp4_bf16",
            NAX_MATMUL_CORE_CONTRACT,
            ROOT_OPERAND_CONSTRAINTS,
            .{
                .bm = 64,
                .bn = 64,
                .fg = 32,
                .nsg = 4,
                .sg_b = 4,
                .mode2_pipe = false,
                .paired_n = false,
                .split_k = 1,
                .swz = 2,
                .comptime_n = 0,
                .comptime_k = 0,
                .bf16_layout = null,
            },
            null,
            refNaxMatmulCore,
            METAL_ONLY_BACKEND,
            .{
                .act_prepass = null,
                .act = &node_int8_dense_act_loader,
                .weight = &node_mxfp4_int8_tgp_weight_loader,
                .k_fold = &node_mxfp4_int8_inline_scale_fold,
                .store = &node_nax_store_bf16,
            },
            NAX_MATMUL_SLOT_CONTRACTS,
        ),
    },
};

/// Composable NAX INT8 GEMM composing zero-copy split OCP MXFP4 -> INT8 (FG=32) loader
/// (`w_nibbles [N, K/2]` u8 / `[N, K/8]` u32 + `w_scales [N, K/32]` u8 UE8M0) with `NaxStoreBf16`.
pub const graph_nax_int8_gemm_mxfp4_split_bf16: tree.Graph = .{
    .single = .{
        .matmul = tree.MatmulCore.init(
            "nax_int8_gemm_mxfp4_split_bf16",
            NAX_MATMUL_CORE_CONTRACT,
            ROOT_OPERAND_CONSTRAINTS,
            .{
                .bm = 64,
                .bn = 64,
                .fg = 32,
                .nsg = 4,
                .sg_b = 4,
                .mode2_pipe = false,
                .paired_n = false,
                .split_k = 1,
                .swz = 2,
                .comptime_n = 0,
                .comptime_k = 0,
                .bf16_layout = null,
            },
            null,
            refNaxMatmulCore,
            METAL_ONLY_BACKEND,
            .{
                .act_prepass = null,
                .act = &node_int8_dense_act_loader,
                .weight = &node_mxfp4_split_int8_tgp_weight_loader,
                .k_fold = &node_mxfp4_split_int8_inline_scale_fold,
                .store = &node_nax_store_bf16,
            },
            NAX_MATMUL_SLOT_CONTRACTS,
        ),
    },
};

fn makeNaxInt8MoeGraph(
    comptime id: []const u8,
    comptime fg: u16,
    comptime weight: *const tree.KernelNode,
    comptime k_fold: *const tree.KernelNode,
    comptime store: *const tree.KernelNode,
) tree.Graph {
    return .{
        .single = .{
            .matmul = tree.MatmulCore.init(
                id,
                NAX_INT8_MOE_CORE_CONTRACT,
                NAX_INT8_MOE_OPERAND_CONSTRAINTS,
                .{
                    .bm = 32,
                    .bn = 64,
                    .fg = fg,
                    .nsg = 4,
                    .sg_b = 4,
                    .mode2_pipe = false,
                    .paired_n = false,
                    .split_k = 1,
                    .swz = 0,
                    .comptime_n = 0,
                    .comptime_k = 0,
                    .bf16_layout = null,
                },
                null,
                refNaxInt8MoeCore,
                METAL_ONLY_BACKEND,
                .{
                    .act_prepass = null,
                    .act = &node_int8_dense_act_loader,
                    .weight = weight,
                    .k_fold = k_fold,
                    .store = store,
                },
                NAX_MATMUL_SLOT_CONTRACTS,
            ),
        },
    };
}

fn makeNaxInt8GemvGraph(
    comptime id: []const u8,
    comptime act: *const tree.KernelNode,
    comptime bn: u16,
    comptime fg: u16,
    comptime weight: *const tree.KernelNode,
    comptime k_fold: *const tree.KernelNode,
    comptime store: *const tree.KernelNode,
) tree.Graph {
    // Tile::BM stores lanes-per-row (lpr = fg / 16) for Wave-31B GEMV; decode batch size
    // (1 or 4) is carried on ActLoader::gemv_bm so M tiles over gid.y cleanly.
    const lpr: u16 = fg / 16;
    return .{
        .single = .{
            .matmul = tree.MatmulCore.init(
                id,
                NAX_INT8_GEMV_CORE_CONTRACT,
                ROOT_OPERAND_CONSTRAINTS,
                .{
                    .bm = lpr,
                    .bn = bn,
                    .fg = fg,
                    .nsg = 4,
                    .sg_b = 1,
                    .mode2_pipe = false,
                    .paired_n = false,
                    .split_k = 1,
                    .swz = 0,
                    .comptime_n = 0,
                    .comptime_k = 0,
                    .bf16_layout = null,
                },
                VT_I8,
                refNaxInt8GemvCore,
                METAL_ONLY_BACKEND,
                .{
                    .act_prepass = null,
                    .act = act,
                    .weight = weight,
                    .k_fold = k_fold,
                    .store = store,
                },
                NAX_MATMUL_SLOT_CONTRACTS,
            ),
        },
    };
}

// Composable NAX INT8 MoE Grouped-GEMM graphs (10).
pub const graph_nax_int8_moe_i8_b256f_bf16 = makeNaxInt8MoeGraph("nax_int8_moe_i8_b256f_bf16", 256, &node_int8_tile_weight_loader, &node_b256f_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_moe_i8_b256f_scatter_f32 = makeNaxInt8MoeGraph("nax_int8_moe_i8_b256f_scatter_f32", 256, &node_int8_tile_weight_loader, &node_b256f_scale_fold, &node_nax_int8_moe_weighted_scatter_store);
pub const graph_nax_int8_moe_hint4l_g16_bf16 = makeNaxInt8MoeGraph("nax_int8_moe_hint4l_g16_bf16", 256, &node_hint4l_g16_tgp_weight_loader, &node_b256f_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_moe_hint4l_g16_scatter_f32 = makeNaxInt8MoeGraph("nax_int8_moe_hint4l_g16_scatter_f32", 256, &node_hint4l_g16_tgp_weight_loader, &node_b256f_scale_fold, &node_nax_int8_moe_weighted_scatter_store);
pub const graph_nax_int8_moe_hint4m_g32_bf16 = makeNaxInt8MoeGraph("nax_int8_moe_hint4m_g32_bf16", 256, &node_hint4m_g32_tgp_weight_loader, &node_b256f_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_moe_hint8_packed_bf16 = makeNaxInt8MoeGraph("nax_int8_moe_hint8_packed_bf16", 256, &node_hint8_packed_tgp_weight_loader, &node_hint8_inline_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_moe_mxfp4_bf16 = makeNaxInt8MoeGraph("nax_int8_moe_mxfp4_bf16", 32, &node_mxfp4_int8_tgp_weight_loader, &node_mxfp4_int8_inline_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_moe_mxfp4_scatter_f32 = makeNaxInt8MoeGraph("nax_int8_moe_mxfp4_scatter_f32", 32, &node_mxfp4_int8_tgp_weight_loader, &node_mxfp4_int8_inline_scale_fold, &node_nax_int8_moe_weighted_scatter_store);
pub const graph_nax_int8_moe_mxfp4_split_bf16 = makeNaxInt8MoeGraph("nax_int8_moe_mxfp4_split_bf16", 32, &node_mxfp4_split_int8_tgp_weight_loader, &node_mxfp4_split_int8_inline_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_moe_mxfp4_split_scatter_f32 = makeNaxInt8MoeGraph("nax_int8_moe_mxfp4_split_scatter_f32", 32, &node_mxfp4_split_int8_tgp_weight_loader, &node_mxfp4_split_int8_inline_scale_fold, &node_nax_int8_moe_weighted_scatter_store);

// Composable Wave-31B 0-ULP Decode GEMV graphs (8).
pub const graph_nax_int8_gemv_i8_b256f_m1_bf16 = makeNaxInt8GemvGraph("nax_int8_gemv_i8_b256f_m1_bf16", &node_bf16_gemv_m1_act_loader, 8, 256, &node_int8_tile_weight_loader, &node_w8a16_b256f_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_gemv_i8_b256f_m4_bf16 = makeNaxInt8GemvGraph("nax_int8_gemv_i8_b256f_m4_bf16", &node_bf16_gemv_m4_act_loader, 8, 256, &node_int8_tile_weight_loader, &node_w8a16_b256f_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_gemv_hint8_packed_m1_bf16 = makeNaxInt8GemvGraph("nax_int8_gemv_hint8_packed_m1_bf16", &node_bf16_gemv_m1_act_loader, 8, 256, &node_hint8_packed_tgp_weight_loader, &node_hint8_gemv_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_gemv_hint4l_g16_m1_bf16 = makeNaxInt8GemvGraph("nax_int8_gemv_hint4l_g16_m1_bf16", &node_bf16_gemv_m1_act_loader, 8, 256, &node_hint4l_g16_tgp_weight_loader, &node_w8a16_b256f_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_gemv_hint4l_g16_m1_residual_bf16 = makeNaxInt8GemvGraph("nax_int8_gemv_hint4l_g16_m1_residual_bf16", &node_bf16_gemv_m1_act_loader, 8, 256, &node_hint4l_g16_tgp_weight_loader, &node_w8a16_b256f_scale_fold, &node_nax_residual_add_store_bf16);
pub const graph_nax_int8_gemv_hint4m_g32_m1_bf16 = makeNaxInt8GemvGraph("nax_int8_gemv_hint4m_g32_m1_bf16", &node_bf16_gemv_m1_act_loader, 8, 256, &node_hint4m_g32_tgp_weight_loader, &node_w8a16_b256f_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_gemv_mxfp4_m1_bf16 = makeNaxInt8GemvGraph("nax_int8_gemv_mxfp4_m1_bf16", &node_bf16_gemv_m1_act_loader, 64, 32, &node_mxfp4_int8_tgp_weight_loader, &node_mxfp4_gemv_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_gemv_mxfp4_split_m1_bf16 = makeNaxInt8GemvGraph("nax_int8_gemv_mxfp4_split_m1_bf16", &node_bf16_gemv_m1_act_loader, 64, 32, &node_mxfp4_split_int8_tgp_weight_loader, &node_mxfp4_split_gemv_scale_fold, &node_nax_store_bf16);

// ── FUS-2 PR 3a: LIN-01 (rotateH8X + gemvH8PreRotated), MOE-06, MOE-15 ───────


pub const DEVICE_SMOKE_GRAPHS = [_]AotMatrixEntry{
    .{ .graph = graph_nax_gemm_i8_b256f_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_gemm_i8_b256f_128x64_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_gemm_i8_b256f_128x64_n9856_k2048_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_gemm_i8_b256f_64x128_n12288_k2048_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_gemm_i8_br_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_gemm_i8_br_n2048_k4096_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_gemm_i8_b256f_splitk2, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_gemm_i8_swiglu_fwht_quant, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_gemm_i8_swiglu_fwht_quant_i1024_k2048, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_gemm_i8_narrow_b256f_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_gemm_i8_narrow_m16_bn64_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_gemm_i8_narrow_m16_bn32_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_gemm_i8_narrow_m16_bn64_xsbm_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_gemm_i8_narrow_m16_bn32_xsbm_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_w8a16_b256f_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_w8a16_b256f_bn32_ks4_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_hint4l_g16_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_hint8_packed_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_q8_0_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_hint4l_g16_residual_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_b256f_bias_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_hint4m_g32_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_mxfp4_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_mxfp4_split_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_i8_b256f_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_i8_b256f_scatter_f32, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_hint4l_g16_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_hint4l_g16_scatter_f32, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_hint4m_g32_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_hint8_packed_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_mxfp4_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_mxfp4_scatter_f32, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_mxfp4_split_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_mxfp4_split_scatter_f32, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_i8_b256f_m1_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_i8_b256f_m4_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_hint8_packed_m1_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_hint4l_g16_m1_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_hint4l_g16_m1_residual_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_hint4m_g32_m1_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_mxfp4_m1_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_mxfp4_split_m1_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
};

pub const PHASE1_AOT_MATRIX = [_]AotMatrixEntry{
    .{ .graph = graph_nax_gemm_i8_b256f_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_gemm_i8_b256f_128x64_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_gemm_i8_b256f_128x64_n9856_k2048_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_gemm_i8_b256f_64x128_n12288_k2048_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_gemm_i8_br_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_gemm_i8_br_n2048_k4096_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_gemm_i8_b256f_splitk2, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_gemm_i8_swiglu_fwht_quant, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_gemm_i8_swiglu_fwht_quant_i1024_k2048, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_gemm_i8_narrow_b256f_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_gemm_i8_narrow_m16_bn64_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_gemm_i8_narrow_m16_bn32_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_gemm_i8_narrow_m16_bn64_xsbm_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_gemm_i8_narrow_m16_bn32_xsbm_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_w8a16_b256f_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_w8a16_b256f_bn32_ks4_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_hint4l_g16_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_hint8_packed_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_q8_0_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_hint4l_g16_residual_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_b256f_bias_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_hint4m_g32_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_mxfp4_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_mxfp4_split_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_i8_b256f_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_i8_b256f_scatter_f32, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_hint4l_g16_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_hint4l_g16_scatter_f32, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_hint4m_g32_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_hint8_packed_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_mxfp4_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_mxfp4_scatter_f32, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_mxfp4_split_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_mxfp4_split_scatter_f32, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_i8_b256f_m1_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_i8_b256f_m4_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_hint8_packed_m1_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_hint4l_g16_m1_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_hint4l_g16_m1_residual_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_hint4m_g32_m1_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_mxfp4_m1_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_mxfp4_split_m1_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
};

pub fn graphGroup(comptime root_id: []const u8) c.KernelGroup {
    return fus_graphs.graphGroupIn(&DEVICE_SMOKE_GRAPHS, root_id);
}

comptime {
    fus_graphs.validateMatrices(&PHASE1_AOT_MATRIX, &DEVICE_SMOKE_GRAPHS);
}

pub const NaxGemmI8B256fBf16Params = params.HostParamsType(graph_nax_gemm_i8_b256f_bf16.single);
pub const NaxGemmI8B256f128x64Bf16Params = params.HostParamsType(graph_nax_gemm_i8_b256f_128x64_bf16.single);
pub const NaxGemmI8B256f128x64N9856K2048Bf16Params = params.HostParamsType(graph_nax_gemm_i8_b256f_128x64_n9856_k2048_bf16.single);
pub const NaxGemmI8B256f64x128N12288K2048Bf16Params = params.HostParamsType(graph_nax_gemm_i8_b256f_64x128_n12288_k2048_bf16.single);
pub const NaxGemmI8BrBf16Params = params.HostParamsType(graph_nax_gemm_i8_br_bf16.single);
pub const NaxGemmI8BrN2048K4096Bf16Params = params.HostParamsType(graph_nax_gemm_i8_br_n2048_k4096_bf16.single);
pub const NaxGemmI8B256fSplitK2S1Params = params.HostParamsType(graph_nax_gemm_i8_b256f_splitk2.two_stage.stage1);
pub const NaxGemmI8B256fSplitK2S2Params = params.HostParamsType(graph_nax_gemm_i8_b256f_splitk2.two_stage.stage2);
pub const NaxGemmI8SwigluFwhtQuantParams = params.HostParamsType(graph_nax_gemm_i8_swiglu_fwht_quant.single);
pub const NaxGemmI8SwigluFwhtQuantI1024K2048Params = params.HostParamsType(graph_nax_gemm_i8_swiglu_fwht_quant_i1024_k2048.single);
pub const NaxGemmI8NarrowB256fBf16Params = params.HostParamsType(graph_nax_gemm_i8_narrow_b256f_bf16.single);
pub const NaxGemmI8NarrowM16Bn64Bf16Params = params.HostParamsType(graph_nax_gemm_i8_narrow_m16_bn64_bf16.single);
pub const NaxGemmI8NarrowM16Bn32Bf16Params = params.HostParamsType(graph_nax_gemm_i8_narrow_m16_bn32_bf16.single);
pub const NaxGemmI8NarrowM16Bn64XsbmBf16Params = params.HostParamsType(graph_nax_gemm_i8_narrow_m16_bn64_xsbm_bf16.single);
pub const NaxGemmI8NarrowM16Bn32XsbmBf16Params = params.HostParamsType(graph_nax_gemm_i8_narrow_m16_bn32_xsbm_bf16.single);
pub const NaxW8a16B256fBf16Params = params.HostParamsType(graph_nax_w8a16_b256f_bf16.single);
pub const NaxW8a16B256fBn32Ks4Bf16Params = params.HostParamsType(graph_nax_w8a16_b256f_bn32_ks4_bf16.single);
pub const NaxInt8GemmHint4lG16Bf16Params = params.HostParamsType(graph_nax_int8_gemm_hint4l_g16_bf16.single);
pub const NaxInt8GemmHint8PackedBf16Params = params.HostParamsType(graph_nax_int8_gemm_hint8_packed_bf16.single);
pub const NaxInt8GemmQ80Bf16Params = params.HostParamsType(graph_nax_int8_gemm_q8_0_bf16.single);
pub const NaxInt8GemmHint4lG16ResidualBf16Params = params.HostParamsType(graph_nax_int8_gemm_hint4l_g16_residual_bf16.single);
pub const NaxInt8GemmB256fBiasBf16Params = params.HostParamsType(graph_nax_int8_gemm_b256f_bias_bf16.single);
pub const NaxInt8GemmHint4mG32Bf16Params = params.HostParamsType(graph_nax_int8_gemm_hint4m_g32_bf16.single);
pub const NaxInt8GemmMxfp4Bf16Params = params.HostParamsType(graph_nax_int8_gemm_mxfp4_bf16.single);
pub const NaxInt8GemmMxfp4SplitBf16Params = params.HostParamsType(graph_nax_int8_gemm_mxfp4_split_bf16.single);
pub const NaxInt8MoeParams = params.HostParamsType(graph_nax_int8_moe_i8_b256f_bf16.single);
pub const NaxInt8GemvParams = params.HostParamsType(graph_nax_int8_gemv_i8_b256f_m1_bf16.single);
