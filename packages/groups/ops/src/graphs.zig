// SPDX-License-Identifier: Apache-2.0
//! Composable KGDAG nodes, graphs, HostParams types, and AOT matrices owned by `quickgroup-ops`.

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
const VT_F16: c.ValueType = .{ .dtype = .float16 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_U32: c.ValueType = .{ .dtype = .uint32 };
const VT_I32: c.ValueType = .{ .dtype = .int32 };

pub const AotMatrixEntry = fus_graphs.AotMatrixEntry;

// ── Deterministic BF16 / Q4-G64 / Q2-G64 Matmul & GEMV Graphs ───────────────

const TILE_OPS_MATMUL = [_]c.TileShape{
    .{ .m = 1, .n = 8, .k = 64 },
    .{ .m = 4, .n = 4, .k = 64 },
    .{ .m = 4, .n = 32, .k = 64 },
    .{ .m = 8, .n = 1, .k = 256 },
    .{ .m = 8, .n = 4, .k = 64 },
    .{ .m = 8, .n = 8, .k = 64 },
    .{ .m = 8, .n = 16, .k = 64 },
    .{ .m = 1, .n = 1, .k = 256 },
    .{ .m = 32, .n = 32, .k = 32 },
};

fn refOpsBf16ActLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("ops_bf16_act_loader");
}

fn refOpsBf16NtWeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("ops_bf16_nt_weight_loader");
}

fn refOpsBf16NnWeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("ops_bf16_nn_weight_loader");
}

fn refOpsAffineQ4G64WeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("ops_affine_q4_g64_weight_loader");
}

fn refOpsAffineQ2G64WeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("ops_affine_q2_g64_weight_loader");
}

fn refOpsBf16MatmulStore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("ops_bf16_matmul_store");
}

fn refOpsGemvBaseCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("ops_gemv_base_core");
}

fn refOpsGemvBm8SplitCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("ops_gemv_bm8_split_core");
}

fn refOpsGemvSmallNCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("ops_gemv_small_n_core");
}

fn refOpsBf16GemvN1Core(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("ops_bf16_gemv_n1_core");
}

fn refOpsQuantGemvBm4Core(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("ops_quant_gemv_bm4_core");
}

fn refOpsQuantGemvBm8Core(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("ops_quant_gemv_bm8_core");
}

fn refOpsBf16TiledNnMatmulCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("ops_bf16_tiled_nn_matmul_core");
}

pub const node_ops_bf16_act_loader: tree.KernelNode = tree.KernelNode.init(
    "ops_bf16_act_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_OPS_MATMUL,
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
        .block_m = 8,
        .block_k = 64,
        .cpp_symbol = "OpsBf16ActLoader",
        .cpp_header = "ops/ops_matmul_core.qkh.hpp",
    },
    refOpsBf16ActLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_ops_bf16_nt_weight_loader: tree.KernelNode = tree.KernelNode.init(
    "ops_bf16_nt_weight_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_OPS_MATMUL,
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
        .block_m = 8,
        .block_k = 64,
        .cpp_symbol = "OpsBf16NtWeightLoader",
        .cpp_header = "ops/ops_matmul_core.qkh.hpp",
    },
    refOpsBf16NtWeightLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_ops_bf16_nn_weight_loader: tree.KernelNode = tree.KernelNode.init(
    "ops_bf16_nn_weight_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_OPS_MATMUL,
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
        .block_m = 8,
        .block_k = 64,
        .cpp_symbol = "OpsBf16NnWeightLoader",
        .cpp_header = "ops/ops_matmul_core.qkh.hpp",
    },
    refOpsBf16NnWeightLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

fn makeOpsAffineQuantWeightLoader(
    comptime id: []const u8,
    comptime quant: c.QuantFormat,
    comptime cpp_symbol: []const u8,
    comptime cpu_ref: tree.CpuRefFn,
) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .tile_2d,
            .supported_tiles = &TILE_OPS_MATMUL,
            .type_pairs = &.{.{ .in = .{ .quant = quant }, .out = VT_BF16 }},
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
            .block_m = 8,
            .block_k = 64,
            .cpp_symbol = cpp_symbol,
            .cpp_header = "ops/ops_matmul_core.qkh.hpp",
        },
        cpu_ref,
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

pub const node_ops_affine_q4_g64_weight_loader: tree.KernelNode = makeOpsAffineQuantWeightLoader(
    "ops_affine_q4_g64_weight_loader",
    .mlx_q4_g64,
    "OpsAffineQ4G64WeightLoader",
    refOpsAffineQ4G64WeightLoader,
);

pub const node_ops_affine_q2_g64_weight_loader: tree.KernelNode = makeOpsAffineQuantWeightLoader(
    "ops_affine_q2_g64_weight_loader",
    .mlx_q2_g64,
    "OpsAffineQ2G64WeightLoader",
    refOpsAffineQ2G64WeightLoader,
);

pub const node_ops_bf16_matmul_store: tree.KernelNode = tree.KernelNode.init(
    "ops_bf16_matmul_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_OPS_MATMUL,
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
        .block_m = 8,
        .block_k = 64,
        .cpp_symbol = "OpsBf16MatmulStore",
        .cpp_header = "ops/ops_matmul_core.qkh.hpp",
    },
    refOpsBf16MatmulStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const OPS_MATMUL_SLOT_CONTRACTS: tree.GemvSlotContracts = .{
    .act_prepass = GEMV_SLOT_CONTRACTS.act_prepass,
    .act = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_OPS_MATMUL,
        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = true, .lane_idx = true, .warp_idx = true, .row_len = false, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 2 },
        .supports_load_before_prologue = false,
    },
    .weight = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_OPS_MATMUL,
        .accepted_type_pairs = &.{
            .{ .in = VT_BF16, .out = VT_BF16 },
            .{ .in = .{ .quant = .mlx_q4_g64 }, .out = VT_BF16 },
            .{ .in = .{ .quant = .mlx_q2_g64 }, .out = VT_BF16 },
        },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = false, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = true, .lane_idx = true, .warp_idx = true, .row_len = false, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 4 },
        .supports_load_before_prologue = false,
    },
    .k_fold = .{
        .accepted_granularity = .block_1d,
        .accepted_tiles = &TILE_OPS_MATMUL,
        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = true, .lane_idx = true, .warp_idx = true, .row_len = false, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 2 },
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_OPS_MATMUL,
        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = true, .warp_idx = true, .row_len = false, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 2 },
        .supports_load_before_prologue = false,
    },
};

const OPS_MATMUL_SCALAR_OPERANDS = [_]c.OperandDecl{
    .{ .name = "m_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "n_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
};

fn makeOpsGemvGraph(
    comptime id: []const u8,
    comptime core_symbol: []const u8,
    comptime block_m: u32,
    comptime block_k: u32,
    comptime smem_bytes: u32,
    comptime cpu_ref: tree.CpuRefFn,
    comptime weight_loader: *const tree.KernelNode,
) tree.Graph {
    return .{
        .single = .{
            .gemv = tree.GemvCore.initWithSmem(
                id,
                .{
                    .role = .core_gemv,
                    .in_arity = 2,
                    .out_arity = 1,
                    .granularity = .tile_2d,
                    .supported_tiles = &TILE_OPS_MATMUL,
                    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &OPS_MATMUL_SCALAR_OPERANDS,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = block_m,
                    .block_k = block_k,
                    .cpp_symbol = core_symbol,
                    .cpp_header = "ops/ops_matmul_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                smem_bytes,
                .metal3_2,
                tree.GemvConsumedSlots.direct_matmul,
                cpu_ref,
                METAL_ONLY_BACKEND,
                .{
                    .act_prepass = null,
                    .act = &node_ops_bf16_act_loader,
                    .weight = weight_loader,
                    .k_fold = null,
                    .store = &node_ops_bf16_matmul_store,
                },
                OPS_MATMUL_SLOT_CONTRACTS,
            ),
        },
    };
}

pub const graph_ops_bf16_gemm_nt: tree.Graph = makeOpsGemvGraph(
    "ops_bf16_gemm_nt",
    "OpsGemvBaseCore",
    1,
    64,
    0,
    refOpsGemvBaseCore,
    &node_ops_bf16_nt_weight_loader,
);

pub const graph_ops_bf16_gemm_nt_bm8: tree.Graph = makeOpsGemvGraph(
    "ops_bf16_gemm_nt_bm8",
    "OpsGemvBm8SplitCore",
    8,
    64,
    0,
    refOpsGemvBm8SplitCore,
    &node_ops_bf16_nt_weight_loader,
);

pub const graph_ops_bf16_gemm_nt_small_n_bm8: tree.Graph = makeOpsGemvGraph(
    "ops_bf16_gemm_nt_small_n_bm8",
    "OpsGemvSmallNtCore",
    8,
    256,
    0,
    refOpsGemvSmallNCore,
    &node_ops_bf16_nt_weight_loader,
);

pub const graph_ops_bf16_gemm_nn: tree.Graph = makeOpsGemvGraph(
    "ops_bf16_gemm_nn",
    "OpsGemvBaseCore",
    1,
    64,
    0,
    refOpsGemvBaseCore,
    &node_ops_bf16_nn_weight_loader,
);

pub const graph_ops_bf16_gemm_nn_bm8: tree.Graph = makeOpsGemvGraph(
    "ops_bf16_gemm_nn_bm8",
    "OpsGemvBm8SplitCore",
    8,
    64,
    0,
    refOpsGemvBm8SplitCore,
    &node_ops_bf16_nn_weight_loader,
);

pub const graph_ops_bf16_gemm_nn_small_n_bm8: tree.Graph = makeOpsGemvGraph(
    "ops_bf16_gemm_nn_small_n_bm8",
    "OpsGemvSmallNnCore",
    4,
    128,
    256,
    refOpsGemvSmallNCore,
    &node_ops_bf16_nn_weight_loader,
);

pub const graph_ops_bf16_gemv_n1: tree.Graph = makeOpsGemvGraph(
    "ops_bf16_gemv_n1",
    "OpsBf16GemvN1Core",
    1,
    256,
    32,
    refOpsBf16GemvN1Core,
    &node_ops_bf16_nn_weight_loader,
);

pub const graph_ops_q4_g64_gemm_bf16: tree.Graph = makeOpsGemvGraph(
    "ops_q4_g64_gemm_bf16",
    "OpsGemvBaseCore",
    1,
    64,
    0,
    refOpsGemvBaseCore,
    &node_ops_affine_q4_g64_weight_loader,
);

pub const graph_ops_q4_g64_gemm_bm4_bf16: tree.Graph = makeOpsGemvGraph(
    "ops_q4_g64_gemm_bm4_bf16",
    "OpsQuantGemvBm4Core",
    4,
    64,
    0,
    refOpsQuantGemvBm4Core,
    &node_ops_affine_q4_g64_weight_loader,
);

pub const graph_ops_q4_g64_gemm_bm8_bf16: tree.Graph = makeOpsGemvGraph(
    "ops_q4_g64_gemm_bm8_bf16",
    "OpsQuantGemvBm8Core",
    8,
    64,
    0,
    refOpsQuantGemvBm8Core,
    &node_ops_affine_q4_g64_weight_loader,
);

pub const graph_ops_q2_g64_gemm_bm4_bf16: tree.Graph = makeOpsGemvGraph(
    "ops_q2_g64_gemm_bm4_bf16",
    "OpsQuantGemvBm4Core",
    4,
    64,
    0,
    refOpsQuantGemvBm4Core,
    &node_ops_affine_q2_g64_weight_loader,
);

pub const graph_ops_q2_g64_gemm_bm8_bf16: tree.Graph = makeOpsGemvGraph(
    "ops_q2_g64_gemm_bm8_bf16",
    "OpsQuantGemvBm8Core",
    8,
    64,
    0,
    refOpsQuantGemvBm8Core,
    &node_ops_affine_q2_g64_weight_loader,
);

pub const graph_ops_bf16_gemm_nn_tiled: tree.Graph = makeOpsGemvGraph(
    "ops_bf16_gemm_nn_tiled",
    "OpsBf16TiledNnMatmulCore",
    32,
    32,
    9216,
    refOpsBf16TiledNnMatmulCore,
    &node_ops_bf16_nn_weight_loader,
);

// ── Deterministic RMSNorm / RoPE / Axis-Reduce / Axis-Softmax Graphs ─────────

const TILE_OPS_NORM_REDUCE = [_]c.TileShape{
    .{ .m = 1, .n = 64, .k = 16 },
};

const FULL_CONTEXT: c.ContextMask = .{
    .row_idx = true,
    .col_idx = true,
    .k_idx = true,
    .batch_idx = true,
    .group_idx = true,
    .lane_idx = true,
    .warp_idx = true,
    .row_len = true,
    .head_idx = true,
};

const NORM_REDUCE_SLOT_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS,
    .max_buffers = 2,
};

fn refOpsNormReduce(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("ops_norm_reduce");
}

fn makeNormInputLoader(comptime id: []const u8, comptime vt: c.ValueType, comptime sym: []const u8) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .block_1d,
            .supported_tiles = &TILE_OPS_NORM_REDUCE,
            .type_pairs = &.{.{ .in = vt, .out = vt }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            .needs_context = c.ContextMask.empty,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 1,
            .cpp_symbol = sym,
            .cpp_header = "ops/ops_norm_reduce_core.qkh.hpp",
        },
        refOpsNormReduce,
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

fn makeNormWeightedStore(comptime id: []const u8, comptime vt: c.ValueType, comptime sym: []const u8) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .block_1d,
            .supported_tiles = &TILE_OPS_NORM_REDUCE,
            .type_pairs = &.{.{ .in = vt, .out = vt }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = "w_in", .spec = .{ .buffer_ro = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            .needs_context = c.ContextMask.empty,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 1,
            .cpp_symbol = sym,
            .cpp_header = "ops/ops_norm_reduce_core.qkh.hpp",
        },
        refOpsNormReduce,
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

fn makeDirectStore(comptime id: []const u8, comptime vt: c.ValueType, comptime sym: []const u8) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .block_1d,
            .supported_tiles = &TILE_OPS_NORM_REDUCE,
            .type_pairs = &.{.{ .in = vt, .out = vt }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            .needs_context = c.ContextMask.empty,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 1,
            .cpp_symbol = sym,
            .cpp_header = "ops/ops_norm_reduce_core.qkh.hpp",
        },
        refOpsNormReduce,
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

pub const node_ops_norm_bf16_in: tree.KernelNode = makeNormInputLoader("ops_norm_bf16_in", VT_BF16, "OpsNormBf16InputLoader");
pub const node_ops_norm_f16_in: tree.KernelNode = makeNormInputLoader("ops_norm_f16_in", VT_F16, "OpsNormF16InputLoader");
pub const node_ops_norm_f32_in: tree.KernelNode = makeNormInputLoader("ops_norm_f32_in", VT_F32, "OpsNormF32InputLoader");
pub const node_ops_reduce_i32_in: tree.KernelNode = makeNormInputLoader("ops_reduce_i32_in", VT_I32, "OpsReduceI32InputLoader");

pub const node_ops_norm_bf16_wstore: tree.KernelNode = makeNormWeightedStore("ops_norm_bf16_wstore", VT_BF16, "OpsNormBf16WeightedStore");
pub const node_ops_norm_f16_wstore: tree.KernelNode = makeNormWeightedStore("ops_norm_f16_wstore", VT_F16, "OpsNormF16WeightedStore");
pub const node_ops_norm_f32_wstore: tree.KernelNode = makeNormWeightedStore("ops_norm_f32_wstore", VT_F32, "OpsNormF32WeightedStore");

pub const node_ops_direct_bf16_store: tree.KernelNode = makeDirectStore("ops_direct_bf16_store", VT_BF16, "OpsDirectBf16Store");
pub const node_ops_direct_f32_store: tree.KernelNode = makeDirectStore("ops_direct_f32_store", VT_F32, "OpsDirectF32Store");
pub const node_ops_direct_i32_store: tree.KernelNode = makeDirectStore("ops_direct_i32_store", VT_I32, "OpsDirectI32Store");

pub const node_ops_rope_static_offset_index: tree.KernelNode = tree.KernelNode.init(
    "ops_rope_static_offset_index",
    .{
        .role = .index_map,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_OPS_NORM_REDUCE,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_I32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "static_offset", .spec = .scalar_i32, .required = true },
        },
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "OpsRopeStaticOffsetIndex",
        .cpp_header = "ops/ops_norm_reduce_core.qkh.hpp",
    },
    refOpsNormReduce,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_ops_rope_dynamic_offset_index: tree.KernelNode = tree.KernelNode.init(
    "ops_rope_dynamic_offset_index",
    .{
        .role = .index_map,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_OPS_NORM_REDUCE,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_I32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "offsets", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "offset_stride_b", .spec = .scalar_u32, .required = true },
        },
        .needs_context = .{
            .row_idx = false,
            .col_idx = false,
            .k_idx = false,
            .batch_idx = true,
            .group_idx = false,
            .lane_idx = false,
            .warp_idx = false,
            .row_len = false,
            .head_idx = false,
        },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "OpsRopeDynamicOffsetIndex",
        .cpp_header = "ops/ops_norm_reduce_core.qkh.hpp",
    },
    refOpsNormReduce,
    METAL_ONLY_BACKEND,
    null,
    null,
);

const OPS_RMS_NORM_SCALARS = [_]c.OperandDecl{
    .{ .name = "m_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "h_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "eps", .spec = .scalar_f32, .required = true },
    .{ .name = "has_weight", .spec = .scalar_u32, .required = true },
};

const OPS_ROPE_SCALARS = [_]c.OperandDecl{
    .{ .name = "b_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "h_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "s_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "d_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "dims", .spec = .scalar_u32, .required = true },
    .{ .name = "traditional", .spec = .scalar_u32, .required = true },
    .{ .name = "scale", .spec = .scalar_f32, .required = true },
    .{ .name = "inv_freq_scale", .spec = .scalar_f32, .required = true },
    .{ .name = "log2_base", .spec = .scalar_f32, .required = true },
    .{ .name = "inv_freq_scale_lo", .spec = .scalar_f32, .required = true },
    .{ .name = "x_sb_lo", .spec = .scalar_u32, .required = true },
    .{ .name = "x_sb_hi", .spec = .scalar_u32, .required = true },
    .{ .name = "x_sh_lo", .spec = .scalar_u32, .required = true },
    .{ .name = "x_sh_hi", .spec = .scalar_u32, .required = true },
    .{ .name = "x_ss_lo", .spec = .scalar_u32, .required = true },
    .{ .name = "x_ss_hi", .spec = .scalar_u32, .required = true },
};

const OPS_REDUCE_SCALARS = [_]c.OperandDecl{
    .{ .name = "outer", .spec = .scalar_u32, .required = true },
    .{ .name = "reduce_len", .spec = .scalar_u32, .required = true },
    .{ .name = "inner", .spec = .scalar_u32, .required = true },
    .{ .name = "op_kind", .spec = .scalar_u32, .required = true },
};

const SMEM_SG_SUMS_8 = [_]c.SmemArrayDecl{
    .{ .name = "sg_sums", .elem_type = .f32, .count = 8 },
};
const SMEM_MLX_RMS = [_]c.SmemArrayDecl{
    .{ .name = "local_sums", .elem_type = .f32, .count = 32 },
    .{ .name = "local_inv_rms", .elem_type = .f32, .count = 1 },
};
const SMEM_SG_BUF_F32_8 = [_]c.SmemArrayDecl{
    .{ .name = "sg_buf", .elem_type = .f32, .count = 8 },
};
const SMEM_SG_BUF_I32_8 = [_]c.SmemArrayDecl{
    .{ .name = "sg_buf", .elem_type = .i32, .count = 8 },
};

fn block1dSlotContract(comptime vt: c.ValueType) c.SlotContract {
    return .{
        .accepted_granularity = .block_1d,
        .accepted_tiles = &TILE_OPS_NORM_REDUCE,
        .accepted_type_pairs = &.{.{ .in = vt, .out = vt }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = NORM_REDUCE_SLOT_CONSTRAINTS,
        .supports_load_before_prologue = false,
    };
}

fn makeOpsMapGraph(
    comptime id: []const u8,
    comptime core_symbol: []const u8,
    comptime in_vt: c.ValueType,
    comptime out_vt: c.ValueType,
    comptime scalars: []const c.OperandDecl,
    comptime smem_decls: []const c.SmemArrayDecl,
    comptime metal_attrs: c.MetalAttrProfile,
    comptime src_index: ?*const tree.KernelNode,
    comptime in_node: *const tree.KernelNode,
    comptime store_node: *const tree.KernelNode,
) tree.Graph {
    const consumed: tree.MapConsumedSlots = .{
        .src_index = src_index != null,
        .dst_index = false,
        .store_chain = false,
    };
    return .{
        .single = .{
            .map = tree.MapCore.initWithIndex(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .block_1d,
                    .supported_tiles = &TILE_OPS_NORM_REDUCE,
                    .type_pairs = &.{.{ .in = in_vt, .out = out_vt }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = scalars,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 1,
                    .cpp_symbol = core_symbol,
                    .cpp_header = "ops/ops_norm_reduce_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                0,
                smem_decls,
                metal_attrs,
                .metal3_2,
                consumed,
                refOpsNormReduce,
                METAL_ONLY_BACKEND,
                .{ .src_index = src_index, .dst_index = null },
                tree.MapIndexSlotContracts.default_contracts,
                .{ .in = in_node, .store = store_node },
                .{
                    .in = comptime block1dSlotContract(in_vt),
                    .store = comptime block1dSlotContract(out_vt),
                },
            ),
        },
    };
}

// 1. RMSNorm (6 graphs)
pub const graph_ops_rms_norm_bf16: tree.Graph = makeOpsMapGraph("ops_rms_norm_bf16", "OpsRmsNormNativeBf16Core", VT_BF16, VT_BF16, &OPS_RMS_NORM_SCALARS, &SMEM_SG_SUMS_8, .minimal_tidx, null, &node_ops_norm_bf16_in, &node_ops_norm_bf16_wstore);
pub const graph_ops_rms_norm_mlx_bf16: tree.Graph = makeOpsMapGraph("ops_rms_norm_mlx_bf16", "OpsRmsNormMlxBf16Core", VT_BF16, VT_BF16, &OPS_RMS_NORM_SCALARS, &SMEM_MLX_RMS, .full, null, &node_ops_norm_bf16_in, &node_ops_norm_bf16_wstore);
pub const graph_ops_rms_norm_f16: tree.Graph = makeOpsMapGraph("ops_rms_norm_f16", "OpsRmsNormNativeF16Core", VT_F16, VT_F16, &OPS_RMS_NORM_SCALARS, &SMEM_SG_SUMS_8, .minimal_tidx, null, &node_ops_norm_f16_in, &node_ops_norm_f16_wstore);
pub const graph_ops_rms_norm_mlx_f16: tree.Graph = makeOpsMapGraph("ops_rms_norm_mlx_f16", "OpsRmsNormMlxF16Core", VT_F16, VT_F16, &OPS_RMS_NORM_SCALARS, &SMEM_MLX_RMS, .full, null, &node_ops_norm_f16_in, &node_ops_norm_f16_wstore);
pub const graph_ops_rms_norm_f32: tree.Graph = makeOpsMapGraph("ops_rms_norm_f32", "OpsRmsNormNativeF32Core", VT_F32, VT_F32, &OPS_RMS_NORM_SCALARS, &SMEM_SG_SUMS_8, .minimal_tidx, null, &node_ops_norm_f32_in, &node_ops_norm_f32_wstore);
pub const graph_ops_rms_norm_mlx_f32: tree.Graph = makeOpsMapGraph("ops_rms_norm_mlx_f32", "OpsRmsNormMlxF32Core", VT_F32, VT_F32, &OPS_RMS_NORM_SCALARS, &SMEM_MLX_RMS, .full, null, &node_ops_norm_f32_in, &node_ops_norm_f32_wstore);

// 2. RoPE (8 graphs: 4 cores x 2 swappable `.src_index` offset hooks)
pub const graph_ops_rope_bf16: tree.Graph = makeOpsMapGraph("ops_rope_bf16", "OpsRopeNativeBf16Core", VT_BF16, VT_BF16, &OPS_ROPE_SCALARS, &.{}, .grid_3d, &node_ops_rope_static_offset_index, &node_ops_norm_bf16_in, &node_ops_direct_bf16_store);
pub const graph_ops_rope_f32: tree.Graph = makeOpsMapGraph("ops_rope_f32", "OpsRopeNativeF32Core", VT_F32, VT_F32, &OPS_ROPE_SCALARS, &.{}, .grid_3d, &node_ops_rope_static_offset_index, &node_ops_norm_f32_in, &node_ops_direct_f32_store);
pub const graph_ops_rope_dynamic_bf16: tree.Graph = makeOpsMapGraph("ops_rope_dynamic_bf16", "OpsRopeNativeBf16Core", VT_BF16, VT_BF16, &OPS_ROPE_SCALARS, &.{}, .grid_3d, &node_ops_rope_dynamic_offset_index, &node_ops_norm_bf16_in, &node_ops_direct_bf16_store);
pub const graph_ops_rope_dynamic_f32: tree.Graph = makeOpsMapGraph("ops_rope_dynamic_f32", "OpsRopeNativeF32Core", VT_F32, VT_F32, &OPS_ROPE_SCALARS, &.{}, .grid_3d, &node_ops_rope_dynamic_offset_index, &node_ops_norm_f32_in, &node_ops_direct_f32_store);
pub const graph_ops_rope_mlx_bf16: tree.Graph = makeOpsMapGraph("ops_rope_mlx_bf16", "OpsRopeMlxBf16Core", VT_BF16, VT_BF16, &OPS_ROPE_SCALARS, &.{}, .grid_3d, &node_ops_rope_static_offset_index, &node_ops_norm_bf16_in, &node_ops_direct_bf16_store);
pub const graph_ops_rope_mlx_f32: tree.Graph = makeOpsMapGraph("ops_rope_mlx_f32", "OpsRopeMlxF32Core", VT_F32, VT_F32, &OPS_ROPE_SCALARS, &.{}, .grid_3d, &node_ops_rope_static_offset_index, &node_ops_norm_f32_in, &node_ops_direct_f32_store);
pub const graph_ops_rope_dynamic_mlx_bf16: tree.Graph = makeOpsMapGraph("ops_rope_dynamic_mlx_bf16", "OpsRopeMlxBf16Core", VT_BF16, VT_BF16, &OPS_ROPE_SCALARS, &.{}, .grid_3d, &node_ops_rope_dynamic_offset_index, &node_ops_norm_bf16_in, &node_ops_direct_bf16_store);
pub const graph_ops_rope_dynamic_mlx_f32: tree.Graph = makeOpsMapGraph("ops_rope_dynamic_mlx_f32", "OpsRopeMlxF32Core", VT_F32, VT_F32, &OPS_ROPE_SCALARS, &.{}, .grid_3d, &node_ops_rope_dynamic_offset_index, &node_ops_norm_f32_in, &node_ops_direct_f32_store);

// 3. Axis Reductions (10 graphs: 5 small + 5 tree)
pub const graph_ops_reduce_axis_small_bf16: tree.Graph = makeOpsMapGraph("ops_reduce_axis_small_bf16", "OpsReduceSmallBf16Core", VT_BF16, VT_BF16, &OPS_REDUCE_SCALARS, &.{}, .grid_3d, null, &node_ops_norm_bf16_in, &node_ops_direct_bf16_store);
pub const graph_ops_reduce_axis_small_minmax_bf16: tree.Graph = makeOpsMapGraph("ops_reduce_axis_small_minmax_bf16", "OpsReduceSmallMinMaxBf16Core", VT_BF16, VT_BF16, &OPS_REDUCE_SCALARS, &.{}, .grid_3d, null, &node_ops_norm_bf16_in, &node_ops_direct_bf16_store);
pub const graph_ops_reduce_axis_small_bf16_to_f32: tree.Graph = makeOpsMapGraph("ops_reduce_axis_small_bf16_to_f32", "OpsReduceSmallBf16ToF32Core", VT_BF16, VT_F32, &OPS_REDUCE_SCALARS, &.{}, .grid_3d, null, &node_ops_norm_bf16_in, &node_ops_direct_f32_store);
pub const graph_ops_reduce_axis_small_f32: tree.Graph = makeOpsMapGraph("ops_reduce_axis_small_f32", "OpsReduceSmallF32Core", VT_F32, VT_F32, &OPS_REDUCE_SCALARS, &.{}, .grid_3d, null, &node_ops_norm_f32_in, &node_ops_direct_f32_store);
pub const graph_ops_reduce_axis_small_i32: tree.Graph = makeOpsMapGraph("ops_reduce_axis_small_i32", "OpsReduceSmallI32Core", VT_I32, VT_I32, &OPS_REDUCE_SCALARS, &.{}, .grid_3d, null, &node_ops_reduce_i32_in, &node_ops_direct_i32_store);
pub const graph_ops_reduce_axis_bf16: tree.Graph = makeOpsMapGraph("ops_reduce_axis_bf16", "OpsReduceTreeBf16Core", VT_BF16, VT_BF16, &OPS_REDUCE_SCALARS, &SMEM_SG_BUF_F32_8, .minimal_tidx, null, &node_ops_norm_bf16_in, &node_ops_direct_bf16_store);
pub const graph_ops_reduce_axis_minmax_bf16: tree.Graph = makeOpsMapGraph("ops_reduce_axis_minmax_bf16", "OpsReduceTreeMinMaxBf16Core", VT_BF16, VT_BF16, &OPS_REDUCE_SCALARS, &SMEM_SG_BUF_F32_8, .minimal_tidx, null, &node_ops_norm_bf16_in, &node_ops_direct_bf16_store);
pub const graph_ops_reduce_axis_bf16_to_f32: tree.Graph = makeOpsMapGraph("ops_reduce_axis_bf16_to_f32", "OpsReduceTreeBf16ToF32Core", VT_BF16, VT_F32, &OPS_REDUCE_SCALARS, &SMEM_SG_BUF_F32_8, .minimal_tidx, null, &node_ops_norm_bf16_in, &node_ops_direct_f32_store);
pub const graph_ops_reduce_axis_f32: tree.Graph = makeOpsMapGraph("ops_reduce_axis_f32", "OpsReduceTreeF32Core", VT_F32, VT_F32, &OPS_REDUCE_SCALARS, &SMEM_SG_BUF_F32_8, .minimal_tidx, null, &node_ops_norm_f32_in, &node_ops_direct_f32_store);
pub const graph_ops_reduce_axis_i32: tree.Graph = makeOpsMapGraph("ops_reduce_axis_i32", "OpsReduceTreeI32Core", VT_I32, VT_I32, &OPS_REDUCE_SCALARS, &SMEM_SG_BUF_I32_8, .minimal_tidx, null, &node_ops_reduce_i32_in, &node_ops_direct_i32_store);

// 4. Axis Softmax (6 graphs: 3 small + 3 tree)
pub const graph_ops_softmax_axis_small_bf16: tree.Graph = makeOpsMapGraph("ops_softmax_axis_small_bf16", "OpsSoftmaxSmallBf16Core", VT_BF16, VT_BF16, &OPS_REDUCE_SCALARS, &.{}, .grid_3d, null, &node_ops_norm_bf16_in, &node_ops_direct_bf16_store);
pub const graph_ops_softmax_axis_small_bf16_to_f32: tree.Graph = makeOpsMapGraph("ops_softmax_axis_small_bf16_to_f32", "OpsSoftmaxSmallBf16ToF32Core", VT_BF16, VT_F32, &OPS_REDUCE_SCALARS, &.{}, .grid_3d, null, &node_ops_norm_bf16_in, &node_ops_direct_f32_store);
pub const graph_ops_softmax_axis_small_f32: tree.Graph = makeOpsMapGraph("ops_softmax_axis_small_f32", "OpsSoftmaxSmallF32Core", VT_F32, VT_F32, &OPS_REDUCE_SCALARS, &.{}, .grid_3d, null, &node_ops_norm_f32_in, &node_ops_direct_f32_store);
pub const graph_ops_softmax_axis_bf16: tree.Graph = makeOpsMapGraph("ops_softmax_axis_bf16", "OpsSoftmaxTreeBf16Core", VT_BF16, VT_BF16, &OPS_REDUCE_SCALARS, &SMEM_SG_BUF_F32_8, .minimal_tidx, null, &node_ops_norm_bf16_in, &node_ops_direct_bf16_store);
pub const graph_ops_softmax_axis_bf16_to_f32: tree.Graph = makeOpsMapGraph("ops_softmax_axis_bf16_to_f32", "OpsSoftmaxTreeBf16ToF32Core", VT_BF16, VT_F32, &OPS_REDUCE_SCALARS, &SMEM_SG_BUF_F32_8, .minimal_tidx, null, &node_ops_norm_bf16_in, &node_ops_direct_f32_store);
pub const graph_ops_softmax_axis_f32: tree.Graph = makeOpsMapGraph("ops_softmax_axis_f32", "OpsSoftmaxTreeF32Core", VT_F32, VT_F32, &OPS_REDUCE_SCALARS, &SMEM_SG_BUF_F32_8, .minimal_tidx, null, &node_ops_norm_f32_in, &node_ops_direct_f32_store);

pub const DEVICE_SMOKE_GRAPHS = [_]AotMatrixEntry{
    .{ .graph = graph_ops_bf16_gemm_nt, .math_order = .fast_lossless, .backend = .metal, .group = .native_precise },
    .{ .graph = graph_ops_bf16_gemm_nt_bm8, .math_order = .fast_lossless, .backend = .metal, .group = .native_precise },
    .{ .graph = graph_ops_bf16_gemm_nt_small_n_bm8, .math_order = .fast_lossless, .backend = .metal, .group = .native_precise },
    .{ .graph = graph_ops_bf16_gemm_nn, .math_order = .fast_lossless, .backend = .metal, .group = .native_precise },
    .{ .graph = graph_ops_bf16_gemm_nn_bm8, .math_order = .fast_lossless, .backend = .metal, .group = .native_precise },
    .{ .graph = graph_ops_bf16_gemm_nn_small_n_bm8, .math_order = .fast_lossless, .backend = .metal, .group = .native_precise },
    .{ .graph = graph_ops_bf16_gemv_n1, .math_order = .fast_lossless, .backend = .metal, .group = .native_precise },
    .{ .graph = graph_ops_q4_g64_gemm_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .native_precise },
    .{ .graph = graph_ops_q4_g64_gemm_bm4_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .native_precise },
    .{ .graph = graph_ops_q4_g64_gemm_bm8_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .native_precise },
    .{ .graph = graph_ops_q2_g64_gemm_bm4_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .native_precise },
    .{ .graph = graph_ops_q2_g64_gemm_bm8_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .native_precise },
    .{ .graph = graph_ops_bf16_gemm_nn_tiled, .math_order = .fast_lossless, .backend = .metal, .group = .native_precise },
    .{ .graph = graph_ops_rms_norm_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .mlx_abi },
    .{ .graph = graph_ops_rms_norm_mlx_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .mlx_abi },
    .{ .graph = graph_ops_rms_norm_f16, .math_order = .fast_lossless, .backend = .metal, .group = .mlx_abi },
    .{ .graph = graph_ops_rms_norm_mlx_f16, .math_order = .fast_lossless, .backend = .metal, .group = .mlx_abi },
    .{ .graph = graph_ops_rms_norm_f32, .math_order = .fast_lossless, .backend = .metal, .group = .mlx_abi },
    .{ .graph = graph_ops_rms_norm_mlx_f32, .math_order = .fast_lossless, .backend = .metal, .group = .mlx_abi },
    .{ .graph = graph_ops_rope_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .mlx_abi },
    .{ .graph = graph_ops_rope_f32, .math_order = .fast_lossless, .backend = .metal, .group = .mlx_abi },
    .{ .graph = graph_ops_rope_dynamic_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .mlx_abi },
    .{ .graph = graph_ops_rope_dynamic_f32, .math_order = .fast_lossless, .backend = .metal, .group = .mlx_abi },
    .{ .graph = graph_ops_rope_mlx_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .mlx_abi },
    .{ .graph = graph_ops_rope_mlx_f32, .math_order = .fast_lossless, .backend = .metal, .group = .mlx_abi },
    .{ .graph = graph_ops_rope_dynamic_mlx_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .mlx_abi },
    .{ .graph = graph_ops_rope_dynamic_mlx_f32, .math_order = .fast_lossless, .backend = .metal, .group = .mlx_abi },
    .{ .graph = graph_ops_reduce_axis_small_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .mlx_abi },
    .{ .graph = graph_ops_reduce_axis_small_minmax_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .mlx_abi },
    .{ .graph = graph_ops_reduce_axis_small_bf16_to_f32, .math_order = .fast_lossless, .backend = .metal, .group = .mlx_abi },
    .{ .graph = graph_ops_reduce_axis_small_f32, .math_order = .fast_lossless, .backend = .metal, .group = .mlx_abi },
    .{ .graph = graph_ops_reduce_axis_small_i32, .math_order = .fast_lossless, .backend = .metal, .group = .mlx_abi },
    .{ .graph = graph_ops_reduce_axis_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .mlx_abi },
    .{ .graph = graph_ops_reduce_axis_minmax_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .mlx_abi },
    .{ .graph = graph_ops_reduce_axis_bf16_to_f32, .math_order = .fast_lossless, .backend = .metal, .group = .mlx_abi },
    .{ .graph = graph_ops_reduce_axis_f32, .math_order = .fast_lossless, .backend = .metal, .group = .mlx_abi },
    .{ .graph = graph_ops_reduce_axis_i32, .math_order = .fast_lossless, .backend = .metal, .group = .mlx_abi },
    .{ .graph = graph_ops_softmax_axis_small_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .mlx_abi },
    .{ .graph = graph_ops_softmax_axis_small_bf16_to_f32, .math_order = .fast_lossless, .backend = .metal, .group = .mlx_abi },
    .{ .graph = graph_ops_softmax_axis_small_f32, .math_order = .fast_lossless, .backend = .metal, .group = .mlx_abi },
    .{ .graph = graph_ops_softmax_axis_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .mlx_abi },
    .{ .graph = graph_ops_softmax_axis_bf16_to_f32, .math_order = .fast_lossless, .backend = .metal, .group = .mlx_abi },
    .{ .graph = graph_ops_softmax_axis_f32, .math_order = .fast_lossless, .backend = .metal, .group = .mlx_abi },
};

pub const PHASE1_AOT_MATRIX = DEVICE_SMOKE_GRAPHS;

pub fn graphGroup(comptime root_id: []const u8) c.KernelGroup {
    return fus_graphs.graphGroupIn(&DEVICE_SMOKE_GRAPHS, root_id);
}

comptime {
    fus_graphs.validateMatrices(&PHASE1_AOT_MATRIX, &DEVICE_SMOKE_GRAPHS);
}

pub const OpsMatmulParams = params.HostParamsType(graph_ops_bf16_gemm_nt.single);
pub const OpsRmsNormParams = params.HostParamsType(graph_ops_rms_norm_bf16.single);
pub const OpsRopeStaticParams = params.HostParamsType(graph_ops_rope_bf16.single);
pub const OpsRopeDynamicParams = params.HostParamsType(graph_ops_rope_dynamic_bf16.single);
pub const OpsReduceParams = params.HostParamsType(graph_ops_reduce_axis_small_bf16.single);
