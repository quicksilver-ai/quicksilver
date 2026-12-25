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
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_U32: c.ValueType = .{ .dtype = .uint32 };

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
};

pub const PHASE1_AOT_MATRIX = DEVICE_SMOKE_GRAPHS;

pub fn graphGroup(comptime root_id: []const u8) c.KernelGroup {
    return fus_graphs.graphGroupIn(&DEVICE_SMOKE_GRAPHS, root_id);
}

comptime {
    fus_graphs.validateMatrices(&PHASE1_AOT_MATRIX, &DEVICE_SMOKE_GRAPHS);
}

pub const OpsMatmulParams = params.HostParamsType(graph_ops_bf16_gemm_nt.single);
