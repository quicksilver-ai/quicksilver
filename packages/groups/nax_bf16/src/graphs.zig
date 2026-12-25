// SPDX-License-Identifier: Apache-2.0
//! Composable Apple Metal 4.0 NAX BF16 fusion nodes, graphs, HostParams types, and AOT matrices
//! owned directly by `quickgroup-nax-bf16` (#905).

const std = @import("std");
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

// ── Composable NAX BF16 MatmulCore Nodes & Graphs (quickgroup-nax-bf16) ───────

const TILE_NAX_BF16 = [_]c.TileShape{
    .{ .m = 64, .n = 64, .k = 32 },
    .{ .m = 64, .n = 64, .k = 64 },
    .{ .m = 64, .n = 128, .k = 32 },
    .{ .m = 128, .n = 64, .k = 32 },
    .{ .m = 32, .n = 64, .k = 32 },
    .{ .m = 16, .n = 64, .k = 32 },
    .{ .m = 16, .n = 32, .k = 32 },
    .{ .m = 16, .n = 16, .k = 16 },
};

fn refNaxBf16MatmulCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_bf16_matmul_core");
}

fn refNaxBf16NarrowDecodeCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_bf16_narrow_decode_core");
}

fn refNaxBf16ActLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_bf16_act_loader");
}

fn refBf16DenseWeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("bf16_dense_weight_loader");
}

fn refMlxAffineQ4G64WeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("mlx_affine_q4_g64_weight_loader");
}

fn refNaxBf16ResidualAddStore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_bf16_residual_add_store");
}

fn refNaxBf16BiasAddStore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_bf16_bias_add_store");
}

fn refNaxBf16SiluStore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_bf16_silu_store");
}

pub const node_nax_bf16_act_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_bf16_act_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_BF16,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        },
        .needs_context = .{
            .row_idx = true,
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
        .block_m = 16,
        .block_k = 16,
        .cpp_symbol = "NaxBf16ActLoader",
        .cpp_header = "nax_bf16/nax_bf16_matmul_core.qkh.hpp",
    },
    refNaxBf16ActLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_bf16_dense_weight_loader: tree.KernelNode = tree.KernelNode.init(
    "bf16_dense_weight_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_BF16,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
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
        .block_m = 16,
        .block_k = 16,
        .cpp_symbol = "Bf16DenseWeightLoader",
        .cpp_header = "nax_bf16/nax_bf16_matmul_core.qkh.hpp",
    },
    refBf16DenseWeightLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_mlx_affine_q4_g64_weight_loader: tree.KernelNode = tree.KernelNode.init(
    "mlx_affine_q4_g64_weight_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_BF16,
        .type_pairs = &.{.{ .in = .{ .quant = .mlx_q4_g64 }, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_q", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "w_scales", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "w_biases", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .group } }, .required = true },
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
        .block_m = 16,
        .block_k = 32,
        .cpp_symbol = "MlxAffineQ4G64WeightLoader",
        .cpp_header = "nax_bf16/nax_bf16_mlx_affine_loaders.qkh.hpp",
    },
    refMlxAffineQ4G64WeightLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

fn makeNaxBf16EpilogueNode(
    comptime id: []const u8,
    comptime operands: []const c.OperandDecl,
    comptime cpp_symbol: []const u8,
    comptime cpu_ref: tree.CpuRefFn,
) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .tile_2d,
            .supported_tiles = &TILE_NAX_BF16,
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = operands,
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
            .block_m = 16,
            .block_k = 16,
            .cpp_symbol = cpp_symbol,
            .cpp_header = "nax_bf16/nax_bf16_epilogues.qkh.hpp",
        },
        cpu_ref,
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

pub const node_nax_bf16_residual_add_store: tree.KernelNode = makeNaxBf16EpilogueNode(
    "nax_bf16_residual_add_store",
    &.{
        .{ .name = "residual", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    },
    "NaxBf16ResidualAddStore",
    refNaxBf16ResidualAddStore,
);

pub const node_nax_bf16_bias_add_store: tree.KernelNode = makeNaxBf16EpilogueNode(
    "nax_bf16_bias_add_store",
    &.{
        .{ .name = "bias", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .col } }, .required = true },
        .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    },
    "NaxBf16BiasAddStore",
    refNaxBf16BiasAddStore,
);

pub const node_nax_bf16_silu_store: tree.KernelNode = makeNaxBf16EpilogueNode(
    "nax_bf16_silu_store",
    &.{
        .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    },
    "NaxBf16SiluStore",
    refNaxBf16SiluStore,
);

pub const NAX_BF16_MATMUL_SLOT_CONTRACTS: tree.GemvSlotContracts = .{
    .act_prepass = GEMV_SLOT_CONTRACTS.act_prepass,
    .act = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_NAX_BF16,
        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = true, .batch_idx = true, .group_idx = true, .lane_idx = true, .warp_idx = true, .row_len = true, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 4 },
        .supports_load_before_prologue = false,
    },
    .weight = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_NAX_BF16,
        .accepted_type_pairs = &.{
            .{ .in = VT_BF16, .out = VT_BF16 },
            .{ .in = .{ .quant = .mlx_q4_g64 }, .out = VT_BF16 },
        },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = false, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = true, .lane_idx = true, .warp_idx = true, .row_len = false, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 6 },
        .supports_load_before_prologue = false,
    },
    .k_fold = .{
        .accepted_granularity = .block_1d,
        .accepted_tiles = &TILE_NAX_BF16,
        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = true, .lane_idx = true, .warp_idx = true, .row_len = false, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 4 },
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_NAX_BF16,
        .accepted_type_pairs = &.{ .{ .in = VT_F32, .out = VT_BF16 }, .{ .in = VT_F32, .out = VT_F32 } },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = true, .group_idx = false, .lane_idx = true, .warp_idx = true, .row_len = true, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 4 },
        .supports_load_before_prologue = false,
    },
};

const NAX_BF16_MATMUL_CORE_CONTRACT: c.NodeContract = .{
    .role = .core_matmul,
    .in_arity = 2,
    .out_arity = 1,
    .granularity = .tile_2d,
    .supported_tiles = &TILE_NAX_BF16,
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
    .block_m = 64,
    .block_k = 32,
    .cpp_symbol = "NaxBf16MatmulCore",
    .cpp_header = "nax_bf16/nax_bf16_matmul_core.qkh.hpp",
};

fn makeNaxBf16ComposedGraph(
    comptime id: []const u8,
    comptime weight_loader: *const tree.KernelNode,
    comptime store_hook: *const tree.KernelNode,
) tree.Graph {
    return .{
        .single = .{
            .matmul = tree.MatmulCore.init(
                id,
                NAX_BF16_MATMUL_CORE_CONTRACT,
                ROOT_OPERAND_CONSTRAINTS,
                .{
                    .bm = 64,
                    .bn = 64,
                    .fg = 32,
                    .nsg = 4,
                    .sg_b = 1,
                    .mode2_pipe = false,
                    .paired_n = false,
                    .split_k = 1,
                    .swz = 0,
                    .comptime_n = 0,
                    .comptime_k = 0,
                    .bf16_layout = .{
                        .transpose_b = true,
                        .align_m = false,
                        .align_n = false,
                        .align_k = false,
                        .wm = 2,
                        .wn = 2,
                    },
                },
                null,
                refNaxBf16MatmulCore,
                METAL_ONLY_BACKEND,
                .{
                    .act_prepass = null,
                    .act = &node_nax_bf16_act_loader,
                    .weight = weight_loader,
                    .k_fold = null,
                    .store = store_hook,
                },
                NAX_BF16_MATMUL_SLOT_CONTRACTS,
            ),
        },
    };
}

/// Composable Metal 4.0 NAX dense BF16 NT GEMM + residual add (`Y = bf16(X @ W^T + residual)`).
pub const graph_nax_bf16_gemm_nt_residual_bf16: tree.Graph = makeNaxBf16ComposedGraph(
    "nax_bf16_gemm_nt_residual_bf16",
    &node_bf16_dense_weight_loader,
    &node_nax_bf16_residual_add_store,
);

/// Composable Metal 4.0 NAX dense BF16 NT GEMM + column bias (`Y = bf16(X @ W^T + bias)`).
pub const graph_nax_bf16_gemm_nt_bias_bf16: tree.Graph = makeNaxBf16ComposedGraph(
    "nax_bf16_gemm_nt_bias_bf16",
    &node_bf16_dense_weight_loader,
    &node_nax_bf16_bias_add_store,
);

/// Composable Metal 4.0 NAX BF16 GEMM with MLX affine Q4_G64 weights + residual add.
pub const graph_nax_bf16_gemm_q4_g64_residual_bf16: tree.Graph = makeNaxBf16ComposedGraph(
    "nax_bf16_gemm_q4_g64_residual_bf16",
    &node_mlx_affine_q4_g64_weight_loader,
    &node_nax_bf16_residual_add_store,
);

/// Composable Metal 4.0 NAX BF16 GEMM with MLX affine Q4_G64 weights + SiLU activation.
pub const graph_nax_bf16_gemm_q4_g64_silu_bf16: tree.Graph = makeNaxBf16ComposedGraph(
    "nax_bf16_gemm_q4_g64_silu_bf16",
    &node_mlx_affine_q4_g64_weight_loader,
    &node_nax_bf16_silu_store,
);

const NAX_BF16_NARROW_CORE_CONTRACT: c.NodeContract = .{
    .role = .core_matmul,
    .in_arity = 2,
    .out_arity = 1,
    .granularity = .tile_2d,
    .supported_tiles = &TILE_NAX_BF16,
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
    .block_k = 32,
    .cpp_symbol = "NaxBf16NarrowDecodeCore",
    .cpp_header = "nax_bf16/nax_bf16_narrow_core.qkh.hpp",
};

const NAX_BF16_NARROW_TILE_CONFIG: c.MatmulTileConfig = .{
    .bm = 16,
    .bn = 64,
    .fg = 32,
    .nsg = 4,
    .sg_b = 1,
    .mode2_pipe = false,
    .paired_n = false,
    .split_k = 2,
    .swz = 0,
    .comptime_n = 0,
    .comptime_k = 0,
    .bf16_layout = .{
        .transpose_b = true,
        .align_m = false,
        .align_n = false,
        .align_k = false,
        .wm = 1,
        .wn = 2,
    },
};

fn makeNaxBf16NarrowGraph(
    comptime id: []const u8,
    comptime weight_loader: *const tree.KernelNode,
    comptime store_hook: *const tree.KernelNode,
) tree.Graph {
    return .{
        .single = .{
            .matmul = tree.MatmulCore.init(
                id,
                NAX_BF16_NARROW_CORE_CONTRACT,
                ROOT_OPERAND_CONSTRAINTS,
                NAX_BF16_NARROW_TILE_CONFIG,
                null,
                refNaxBf16NarrowDecodeCore,
                METAL_ONLY_BACKEND,
                .{
                    .act_prepass = null,
                    .act = &node_nax_bf16_act_loader,
                    .weight = weight_loader,
                    .k_fold = null,
                    .store = store_hook,
                },
                NAX_BF16_MATMUL_SLOT_CONTRACTS,
            ),
        },
    };
}

/// Composable Metal 4.0 NAX BF16 narrow small-M / Split-K decode GEMM (dense BF16 NT + residual add).
pub const graph_nax_bf16_narrow_nt_residual_bf16: tree.Graph = makeNaxBf16NarrowGraph(
    "nax_bf16_narrow_nt_residual_bf16",
    &node_bf16_dense_weight_loader,
    &node_nax_bf16_residual_add_store,
);

/// Composable Metal 4.0 NAX BF16 narrow small-M / Split-K decode GEMM (MLX affine Q4_G64 + SiLU).
pub const graph_nax_bf16_narrow_q4_g64_silu_bf16: tree.Graph = makeNaxBf16NarrowGraph(
    "nax_bf16_narrow_q4_g64_silu_bf16",
    &node_mlx_affine_q4_g64_weight_loader,
    &node_nax_bf16_silu_store,
);

pub const DEVICE_SMOKE_GRAPHS = [_]AotMatrixEntry{
    .{ .graph = graph_nax_bf16_gemm_nt_residual_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_gemm_nt_bias_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_gemm_q4_g64_residual_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_gemm_q4_g64_silu_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_narrow_nt_residual_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_narrow_q4_g64_silu_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
};

pub const PHASE1_AOT_MATRIX = [_]AotMatrixEntry{
    .{ .graph = graph_nax_bf16_gemm_nt_residual_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_gemm_nt_bias_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_gemm_q4_g64_residual_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_gemm_q4_g64_silu_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_narrow_nt_residual_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_narrow_q4_g64_silu_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
};

pub fn graphGroup(comptime root_id: []const u8) c.KernelGroup {
    return fus_graphs.graphGroupIn(&DEVICE_SMOKE_GRAPHS, root_id);
}

comptime {
    fus_graphs.validateMatrices(&PHASE1_AOT_MATRIX, &DEVICE_SMOKE_GRAPHS);
}

pub const NaxBf16GemmParams = params.HostParamsType(graph_nax_bf16_gemm_nt_residual_bf16.single);
