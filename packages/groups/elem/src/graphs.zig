// SPDX-License-Identifier: Apache-2.0
//! Composable KGDAG nodes, graphs, HostParams types, and AOT matrices owned by `quickgroup-elem`.

const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;
const fus_graphs = fusion.graphs;

const ALL_VT = fus_graphs.ALL_VT;
const ALL_ADDR = fus_graphs.ALL_ADDR;
const ALL_DOMAINS = fus_graphs.ALL_DOMAINS;
const RATIO_1_1 = fus_graphs.RATIO_1_1;
const METAL_ONLY_BACKEND = fus_graphs.METAL_ONLY_BACKEND;
const ROOT_OPERAND_CONSTRAINTS = fus_graphs.ROOT_OPERAND_CONSTRAINTS;
const GEMV_SLOT_CONTRACTS = fus_graphs.GEMV_SLOT_CONTRACTS;

const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_U32: c.ValueType = .{ .dtype = .uint32 };

pub const AotMatrixEntry = fus_graphs.AotMatrixEntry;

const TILE_ELEM_GATHER = [_]c.TileShape{
    .{ .m = 1, .n = 8, .k = 8 },
};

const ELEM_INDEX_TILES = [_]c.TileShape{
    .{ .m = 1, .n = 8, .k = 8 },
    .{ .m = 1, .n = 64, .k = 16 },
};

fn refElemGatherLhsIndex(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("elem_gather_lhs_index");
}

fn refElemGatherRhsIndex(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("elem_gather_rhs_index");
}

fn refElemBf16ActLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("elem_bf16_act_loader");
}

fn refElemBf16WeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("elem_bf16_weight_loader");
}

fn refElemAffineGenWeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("elem_affine_gen_weight_loader");
}

fn refElemBf16Store(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("elem_bf16_store");
}

fn refElemGatherMmCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("elem_gather_mm_core");
}

pub const node_elem_gather_lhs_index: tree.KernelNode = tree.KernelNode.init(
    "elem_gather_lhs_index",
    .{
        .role = .index_map,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &ELEM_INDEX_TILES,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "lhs_idx", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
            .{ .name = "lhs_rows", .spec = .scalar_u32, .required = true },
            .{ .name = "has_lhs_idx", .spec = .scalar_u32, .required = true },
            .{ .name = "lhs_is_u32", .spec = .scalar_u32, .required = true },
        },
        .needs_context = .{
            .row_idx = true,
            .col_idx = false,
            .k_idx = false,
            .batch_idx = false,
            .group_idx = false,
            .lane_idx = false,
            .warp_idx = false,
            .row_len = true,
            .head_idx = false,
        },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "ElemGatherLhsIndex",
        .cpp_header = "elem/elem_gather_mm_core.qkh.hpp",
    },
    refElemGatherLhsIndex,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_elem_gather_rhs_index: tree.KernelNode = tree.KernelNode.init(
    "elem_gather_rhs_index",
    .{
        .role = .index_map,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &ELEM_INDEX_TILES,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "rhs_idx", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
            .{ .name = "num_experts", .spec = .scalar_u32, .required = true },
            .{ .name = "has_rhs_idx", .spec = .scalar_u32, .required = true },
            .{ .name = "rhs_is_u32", .spec = .scalar_u32, .required = true },
        },
        .needs_context = .{
            .row_idx = true,
            .col_idx = false,
            .k_idx = false,
            .batch_idx = false,
            .group_idx = false,
            .lane_idx = false,
            .warp_idx = false,
            .row_len = false,
            .head_idx = false,
        },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "ElemGatherRhsIndex",
        .cpp_header = "elem/elem_gather_mm_core.qkh.hpp",
    },
    refElemGatherRhsIndex,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_elem_bf16_act_loader: tree.KernelNode = tree.KernelNode.init(
    "elem_bf16_act_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_ELEM_GATHER,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{
            .row_idx = true,
            .col_idx = false,
            .k_idx = true,
            .batch_idx = false,
            .group_idx = false,
            .lane_idx = false,
            .warp_idx = false,
            .row_len = false,
            .head_idx = false,
        },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 8,
        .cpp_symbol = "ElemBf16ActLoader",
        .cpp_header = "elem/elem_gather_mm_core.qkh.hpp",
    },
    refElemBf16ActLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_elem_bf16_weight_loader: tree.KernelNode = tree.KernelNode.init(
    "elem_bf16_weight_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_ELEM_GATHER,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "transpose_w", .spec = .scalar_u32, .required = true },
        },
        .needs_context = .{
            .row_idx = false,
            .col_idx = true,
            .k_idx = true,
            .batch_idx = false,
            .group_idx = false,
            .lane_idx = false,
            .warp_idx = false,
            .row_len = false,
            .head_idx = false,
        },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 8,
        .cpp_symbol = "ElemBf16WeightLoader",
        .cpp_header = "elem/elem_gather_mm_core.qkh.hpp",
    },
    refElemBf16WeightLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_elem_affine_gen_weight_loader: tree.KernelNode = tree.KernelNode.init(
    "elem_affine_gen_weight_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_ELEM_GATHER,
        .type_pairs = &.{.{ .in = .{ .quant = .mlx_q4_g64 }, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_q", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "w_scales", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "w_biases", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "group_size", .spec = .scalar_u32, .required = true },
            .{ .name = "bits", .spec = .scalar_u32, .required = true },
        },
        .needs_context = .{
            .row_idx = false,
            .col_idx = true,
            .k_idx = true,
            .batch_idx = false,
            .group_idx = true,
            .lane_idx = false,
            .warp_idx = false,
            .row_len = false,
            .head_idx = false,
        },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 8,
        .cpp_symbol = "ElemAffineGenWeightLoader",
        .cpp_header = "elem/elem_gather_mm_core.qkh.hpp",
    },
    refElemAffineGenWeightLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_elem_bf16_store: tree.KernelNode = tree.KernelNode.init(
    "elem_bf16_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_ELEM_GATHER,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{
            .row_idx = true,
            .col_idx = true,
            .k_idx = false,
            .batch_idx = false,
            .group_idx = false,
            .lane_idx = false,
            .warp_idx = false,
            .row_len = false,
            .head_idx = false,
        },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 8,
        .cpp_symbol = "ElemBf16Store",
        .cpp_header = "elem/elem_gather_mm_core.qkh.hpp",
    },
    refElemBf16Store,
    METAL_ONLY_BACKEND,
    null,
    null,
);

const ELEM_GATHER_CONSUMED: tree.GemvConsumedSlots = .{
    .act_prepass = false,
    .act = true,
    .k_fold = false,
    .store_chain = false,
    .lhs_index = true,
    .rhs_index = true,
};

const ELEM_GATHER_INDEX_SLOT_CONTRACTS: tree.GemvIndexSlotContracts = tree.GemvIndexSlotContracts.default_contracts;

pub const ELEM_GATHER_SLOT_CONTRACTS: tree.GemvSlotContracts = .{
    .act_prepass = GEMV_SLOT_CONTRACTS.act_prepass,
    .act = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_ELEM_GATHER,
        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = false, .lane_idx = true, .warp_idx = true, .row_len = false, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 2 },
        .supports_load_before_prologue = false,
    },
    .weight = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_ELEM_GATHER,
        .accepted_type_pairs = &.{
            .{ .in = VT_BF16, .out = VT_BF16 },
            .{ .in = .{ .quant = .mlx_q4_g64 }, .out = VT_BF16 },
        },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = false, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = true, .lane_idx = true, .warp_idx = true, .row_len = false, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 4 },
        .supports_load_before_prologue = false,
    },
    .k_fold = .{
        .accepted_granularity = .block_1d,
        .accepted_tiles = &TILE_ELEM_GATHER,
        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = false, .lane_idx = true, .warp_idx = true, .row_len = false, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 2 },
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_ELEM_GATHER,
        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = true, .warp_idx = true, .row_len = false, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 2 },
        .supports_load_before_prologue = false,
    },
};

const ELEM_GATHER_CORE_SCALARS = [_]c.OperandDecl{
    .{ .name = "m_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "n_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
};

fn makeElemGatherGraph(
    comptime id: []const u8,
    comptime index_slots: tree.GemvIndexSlots,
    comptime weight_loader: *const tree.KernelNode,
) tree.Graph {
    return .{
        .single = .{
            .gemv = tree.GemvCore.initWithIndex(
                id,
                .{
                    .role = .core_gemv,
                    .in_arity = 2,
                    .out_arity = 1,
                    .granularity = .tile_2d,
                    .supported_tiles = &TILE_ELEM_GATHER,
                    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &ELEM_GATHER_CORE_SCALARS,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 8,
                    .cpp_symbol = "ElemGatherMmCore",
                    .cpp_header = "elem/elem_gather_mm_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                .metal3_2,
                ELEM_GATHER_CONSUMED,
                refElemGatherMmCore,
                METAL_ONLY_BACKEND,
                index_slots,
                ELEM_GATHER_INDEX_SLOT_CONTRACTS,
                .{
                    .act_prepass = null,
                    .act = &node_elem_bf16_act_loader,
                    .weight = weight_loader,
                    .k_fold = null,
                    .store = &node_elem_bf16_store,
                },
                ELEM_GATHER_SLOT_CONTRACTS,
            ).withMetalAttrs(.tg2_lane_sg),
        },
    };
}

pub const graph_elem_gather_mm_bf16: tree.Graph = makeElemGatherGraph(
    "elem_gather_mm_bf16",
    .{ .lhs_index = &node_elem_gather_lhs_index, .rhs_index = &node_elem_gather_rhs_index },
    &node_elem_bf16_weight_loader,
);

pub const graph_elem_gather_qmm_affine_bf16: tree.Graph = makeElemGatherGraph(
    "elem_gather_qmm_affine_bf16",
    .{ .lhs_index = &node_elem_gather_lhs_index, .rhs_index = &node_elem_gather_rhs_index },
    &node_elem_affine_gen_weight_loader,
);

const MODES_MLX_SAFE_AND_MLX_STOCK = [_]c.MathMode{ .mlx_safe, .mlx_stock };
const GROUP_DEFAULTS: fusion.gen_table.GroupDefaults = .{
    .group = .qwen4,
    .modes = &MODES_MLX_SAFE_AND_MLX_STOCK,
};

pub const DEVICE_SMOKE_GRAPHS = fusion.gen_table.collectDeviceGraphs(@This(), GROUP_DEFAULTS);
pub const PHASE1_AOT_MATRIX = fusion.gen_table.collectAotMatrix(@This(), GROUP_DEFAULTS);

pub fn graphGroup(comptime root_id: []const u8) c.KernelGroup {
    return fus_graphs.graphGroupIn(&DEVICE_SMOKE_GRAPHS, root_id);
}

comptime {
    fus_graphs.validateMatrices(&PHASE1_AOT_MATRIX, &DEVICE_SMOKE_GRAPHS);
}

pub const ElemGatherMmParams = params.HostParamsType(graph_elem_gather_mm_bf16.single);
pub const ElemGatherQmmAffineParams = params.HostParamsType(graph_elem_gather_qmm_affine_bf16.single);
