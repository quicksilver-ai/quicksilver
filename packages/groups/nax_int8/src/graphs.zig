// SPDX-License-Identifier: Apache-2.0
//! Composable Apple Metal 4.0 NAX INT8 fusion nodes, graphs, HostParams types, and AOT matrices
//! owned directly by `quickgroup-nax-int8` (#905).

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;
const fus_graphs = fusion.graphs;

const ALL_VT = fus_graphs.ALL_VT;
const ALL_ADDR = fus_graphs.ALL_ADDR;
const ALL_DOMAINS = fus_graphs.ALL_DOMAINS;
const ALL_DOMAINS_WITH_INDEXED = fus_graphs.ALL_DOMAINS_WITH_INDEXED;
const RATIO_1_1 = fus_graphs.RATIO_1_1;
const METAL_ONLY_BACKEND = fus_graphs.METAL_ONLY_BACKEND;
const ROOT_OPERAND_CONSTRAINTS = fus_graphs.ROOT_OPERAND_CONSTRAINTS;
const GEMV_SLOT_CONTRACTS = fus_graphs.GEMV_SLOT_CONTRACTS;

const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_I8: c.ValueType = .{ .dtype = .int8 };
const VT_U64: c.ValueType = .{ .dtype = .uint64 };
const VT_HINT4L: c.ValueType = .{ .quant = .hint4l_g16_h256 };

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

fn refNaxInt8GemvCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_int8_gemv_core");
}

fn refInt8DenseActLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("int8_dense_act_loader");
}

fn refBf16DenseActLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("bf16_dense_act_loader");
}

fn refBf16GemvM1ActLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("bf16_gemv_m1_act_loader");
}

fn refInt8TileWeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("int8_tile_weight_loader");
}

fn refW8a16Int8WeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("w8a16_int8_weight_loader");
}

fn refHint4lG16TgpWeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("hint4l_g16_tgp_weight_loader");
}

fn refB256fScaleFold(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("b256f_scale_fold");
}

fn refW8a16B256fScaleFold(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("w8a16_b256f_scale_fold");
}

fn refNaxStoreBf16(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_store_bf16");
}

fn refNaxResidualAddStoreBf16(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_residual_add_store_bf16");
}

fn refNaxBiasAddStoreBf16(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_bias_add_store_bf16");
}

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

pub const node_int8_tile_weight_loader: tree.KernelNode = tree.KernelNode.init(
    "int8_tile_weight_loader",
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
            .{ .name = "w_q", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{ .row_idx = false, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 256,
        .cpp_symbol = "Int8TileWeightLoader",
        .cpp_header = "nax_int8/nax_int8_k_fold_hooks.qkh.hpp",
    },
    refInt8TileWeightLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_w8a16_int8_weight_loader: tree.KernelNode = tree.KernelNode.init(
    "w8a16_int8_weight_loader",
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
            .{ .name = "w_q", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{ .row_idx = false, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 16,
        .block_k = 256,
        .cpp_symbol = "W8a16Int8WeightLoader",
        .cpp_header = "nax_int8/nax_int8_k_fold_hooks.qkh.hpp",
    },
    refW8a16Int8WeightLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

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

pub const node_b256f_scale_fold: tree.KernelNode = tree.KernelNode.init(
    "b256f_scale_fold",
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
            .{ .name = "w_s", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = true, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 256,
        .cpp_symbol = "B256fScaleFold",
        .cpp_header = "nax_int8/nax_int8_k_fold_hooks.qkh.hpp",
    },
    refB256fScaleFold,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_w8a16_b256f_scale_fold: tree.KernelNode = tree.KernelNode.init(
    "w8a16_b256f_scale_fold",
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
            .{ .name = "w_s", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
        },
        .needs_context = .{ .row_idx = false, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = true, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 16,
        .block_k = 256,
        .cpp_symbol = "W8a16B256fScaleFold",
        .cpp_header = "nax_int8/nax_int8_k_fold_hooks.qkh.hpp",
    },
    refW8a16B256fScaleFold,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_nax_store_bf16: tree.KernelNode = tree.KernelNode.init(
    "nax_store_bf16",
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
            .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 64,
        .block_k = 256,
        .cpp_symbol = "NaxStoreBf16",
        .cpp_header = "nax_int8/nax_int8_epilogues.qkh.hpp",
    },
    refNaxStoreBf16,
    METAL_ONLY_BACKEND,
    null,
    null,
);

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
        },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = true, .group_idx = false, .lane_idx = true, .warp_idx = true, .row_len = true, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS_WITH_INDEXED, .max_buffers = 4 },
        .supports_load_before_prologue = false,
    },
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

/// 64x128x256 INT8 block-scaled NAX GEMM -> BF16.
pub const graph_nax_gemm_i8_b256f_bf16: tree.Graph = .{
    .single = .{
        .matmul = tree.MatmulCore.init(
            "nax_gemm_i8_b256f_bf16",
            NAX_MATMUL_CORE_CONTRACT,
            ROOT_OPERAND_CONSTRAINTS,
            .{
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
            null,
            refNaxMatmulCore,
            METAL_ONLY_BACKEND,
            .{
                .act_prepass = null,
                .act = &node_int8_dense_act_loader,
                .weight = &node_int8_tile_weight_loader,
                .k_fold = &node_b256f_scale_fold,
                .store = &node_nax_store_bf16,
            },
            NAX_MATMUL_SLOT_CONTRACTS,
        ),
    },
};

/// W8A16 pre-rotated NAX GEMV/GEMM: 16x64x256 NSG=4 (CB=2, KS=2) bf16 x int8 -> bf16.
pub const graph_nax_w8a16_b256f_bf16: tree.Graph = .{
    .single = .{
        .matmul = tree.MatmulCore.init(
            "nax_w8a16_b256f_bf16",
            .{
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
            ROOT_OPERAND_CONSTRAINTS,
            .{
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
            VT_I8,
            refNaxMatmulCore,
            METAL_ONLY_BACKEND,
            .{
                .act_prepass = null,
                .act = &node_bf16_dense_act_loader,
                .weight = &node_w8a16_int8_weight_loader,
                .k_fold = &node_w8a16_b256f_scale_fold,
                .store = &node_nax_store_bf16,
            },
            NAX_MATMUL_SLOT_CONTRACTS,
        ),
    },
};

/// Composable NAX INT8 GEMM with swappable in-TGP HINT4L_G16 weight loader (64x64x256, NSG=4).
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

/// Composable NAX INT8 GEMM with HINT4L_G16 weight loader + residual add epilogue.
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

/// Composable NAX INT8 GEMM with direct B256f weight loader + bias add epilogue.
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

fn makeNaxInt8GemvGraph(
    comptime id: []const u8,
    comptime act: *const tree.KernelNode,
    comptime bn: u16,
    comptime fg: u16,
    comptime weight: *const tree.KernelNode,
    comptime k_fold: *const tree.KernelNode,
    comptime store: *const tree.KernelNode,
) tree.Graph {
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

pub const graph_nax_int8_gemv_hint4l_g16_m1_bf16 = makeNaxInt8GemvGraph("nax_int8_gemv_hint4l_g16_m1_bf16", &node_bf16_gemv_m1_act_loader, 8, 256, &node_hint4l_g16_tgp_weight_loader, &node_w8a16_b256f_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_gemv_hint4l_g16_m1_residual_bf16 = makeNaxInt8GemvGraph("nax_int8_gemv_hint4l_g16_m1_residual_bf16", &node_bf16_gemv_m1_act_loader, 8, 256, &node_hint4l_g16_tgp_weight_loader, &node_w8a16_b256f_scale_fold, &node_nax_residual_add_store_bf16);

pub const DEVICE_SMOKE_GRAPHS = [_]AotMatrixEntry{
    .{ .graph = graph_nax_gemm_i8_b256f_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_w8a16_b256f_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_hint4l_g16_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_hint4l_g16_residual_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_b256f_bias_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_hint4l_g16_m1_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_hint4l_g16_m1_residual_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
};

pub const PHASE1_AOT_MATRIX = [_]AotMatrixEntry{
    .{ .graph = graph_nax_gemm_i8_b256f_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_w8a16_b256f_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_hint4l_g16_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_hint4l_g16_residual_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_b256f_bias_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_hint4l_g16_m1_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_hint4l_g16_m1_residual_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
};

pub fn graphGroup(comptime root_id: []const u8) c.KernelGroup {
    return fus_graphs.graphGroupIn(&DEVICE_SMOKE_GRAPHS, root_id);
}

comptime {
    fus_graphs.validateMatrices(&PHASE1_AOT_MATRIX, &DEVICE_SMOKE_GRAPHS);
}

pub const NaxGemmI8B256fBf16Params = params.HostParamsType(graph_nax_gemm_i8_b256f_bf16.single);
pub const NaxW8a16B256fBf16Params = params.HostParamsType(graph_nax_w8a16_b256f_bf16.single);
pub const NaxInt8GemmHint4lG16Bf16Params = params.HostParamsType(graph_nax_int8_gemm_hint4l_g16_bf16.single);
pub const NaxInt8GemmHint4lG16ResidualBf16Params = params.HostParamsType(graph_nax_int8_gemm_hint4l_g16_residual_bf16.single);
pub const NaxInt8GemmB256fBiasBf16Params = params.HostParamsType(graph_nax_int8_gemm_b256f_bias_bf16.single);
pub const NaxInt8GemvParams = params.HostParamsType(graph_nax_int8_gemv_hint4l_g16_m1_bf16.single);
