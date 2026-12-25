// SPDX-License-Identifier: Apache-2.0
//! Composable Metal 4.0 NAX KGDAG nodes, graphs, HostParams types, and AOT matrices owned by `quickgroup-nax`.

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

const TILE_NAX_OPS = [_]c.TileShape{
    .{ .m = 64, .n = 64, .k = 32 },
    .{ .m = 64, .n = 64, .k = 64 },
    .{ .m = 16, .n = 16, .k = 64 },
    .{ .m = 16, .n = 32, .k = 128 },
    .{ .m = 8, .n = 32, .k = 128 },
};

fn refNaxOpsBf16ActLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_ops_bf16_act_loader");
}

fn refNaxOpsBf16NtWeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_ops_bf16_nt_weight_loader");
}

fn refNaxOpsBf16NnWeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_ops_bf16_nn_weight_loader");
}

fn refNaxOpsAffineQ4G64WeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_ops_affine_q4_g64_weight_loader");
}

fn refNaxOpsBf16Store(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_ops_bf16_store");
}

fn refNaxOpsGemm64Core(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_ops_gemm64_core");
}

fn refNaxOpsQ4SmallMCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_ops_q4_smallm_core");
}

fn refNaxOpsQ4QmvCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_ops_q4_qmv_core");
}

pub const node_nax_ops_bf16_act_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_ops_bf16_act_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_OPS,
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
        .block_m = 16,
        .block_k = 64,
        .cpp_symbol = "NaxOpsBf16ActLoader",
        .cpp_header = "nax/nax_ops_core.qkh.hpp",
    },
    refNaxOpsBf16ActLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_nax_ops_bf16_nt_weight_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_ops_bf16_nt_weight_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_OPS,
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
        .block_k = 64,
        .cpp_symbol = "NaxOpsBf16NtWeightLoader",
        .cpp_header = "nax/nax_ops_core.qkh.hpp",
    },
    refNaxOpsBf16NtWeightLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_nax_ops_bf16_nn_weight_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_ops_bf16_nn_weight_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_OPS,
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
        .block_k = 32,
        .cpp_symbol = "NaxOpsBf16NnWeightLoader",
        .cpp_header = "nax/nax_ops_core.qkh.hpp",
    },
    refNaxOpsBf16NnWeightLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_nax_ops_affine_q4_g64_weight_loader: tree.KernelNode = tree.KernelNode.init(
    "nax_ops_affine_q4_g64_weight_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_OPS,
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
        .block_k = 64,
        .cpp_symbol = "NaxOpsAffineQ4G64WeightLoader",
        .cpp_header = "nax/nax_ops_core.qkh.hpp",
    },
    refNaxOpsAffineQ4G64WeightLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_nax_ops_bf16_store: tree.KernelNode = tree.KernelNode.init(
    "nax_ops_bf16_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_OPS,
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
        .block_m = 16,
        .block_k = 64,
        .cpp_symbol = "NaxOpsBf16Store",
        .cpp_header = "nax/nax_ops_core.qkh.hpp",
    },
    refNaxOpsBf16Store,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const NAX_OPS_SLOT_CONTRACTS: tree.GemvSlotContracts = .{
    .act_prepass = GEMV_SLOT_CONTRACTS.act_prepass,
    .act = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_NAX_OPS,
        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = true, .lane_idx = true, .warp_idx = true, .row_len = false, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 2 },
        .supports_load_before_prologue = false,
    },
    .weight = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_NAX_OPS,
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
        .accepted_tiles = &TILE_NAX_OPS,
        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = true, .lane_idx = true, .warp_idx = true, .row_len = false, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 2 },
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_NAX_OPS,
        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = true, .warp_idx = true, .row_len = false, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 2 },
        .supports_load_before_prologue = false,
    },
};

const NAX_OPS_SCALAR_OPERANDS = [_]c.OperandDecl{
    .{ .name = "m_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "n_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "swizzle_log", .spec = .scalar_u32, .required = true },
};

fn makeNaxOpsMatmulGraph(
    comptime id: []const u8,
    comptime core_symbol: []const u8,
    comptime tile_config: c.MatmulTileConfig,
    comptime cpu_ref: tree.CpuRefFn,
    comptime weight_loader: *const tree.KernelNode,
) tree.Graph {
    return .{
        .single = .{
            .matmul = tree.MatmulCore.initWithConsumed(
                id,
                .{
                    .role = .core_matmul,
                    .in_arity = 2,
                    .out_arity = 1,
                    .granularity = .tile_2d,
                    .supported_tiles = &TILE_NAX_OPS,
                    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &NAX_OPS_SCALAR_OPERANDS,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = tile_config.bm,
                    .block_k = tile_config.fg,
                    .cpp_symbol = core_symbol,
                    .cpp_header = "nax/nax_ops_core.qkh.hpp",
                },
                ROOT_OPERAND_CONSTRAINTS,
                tile_config,
                null,
                tree.GemvConsumedSlots.direct_matmul,
                cpu_ref,
                METAL_ONLY_BACKEND,
                .{
                    .act_prepass = null,
                    .act = &node_nax_ops_bf16_act_loader,
                    .weight = weight_loader,
                    .k_fold = null,
                    .store = &node_nax_ops_bf16_store,
                },
                NAX_OPS_SLOT_CONTRACTS,
            ),
        },
    };
}

pub const graph_nax_bf16_gemm_nt_nax: tree.Graph = makeNaxOpsMatmulGraph(
    "nax_bf16_gemm_nt_nax",
    "NaxOpsGemm64Core",
    .{
        .bm = 64,
        .bn = 64,
        .fg = 64,
        .nsg = 4,
        .sg_b = 1,
        .mode2_pipe = false,
        .paired_n = false,
        .split_k = 1,
        .swz = 0,
        .comptime_n = 0,
        .comptime_k = 0,
        .bf16_layout = .{ .transpose_b = true, .align_m = false, .align_n = false, .align_k = false, .wm = 2, .wn = 2 },
    },
    refNaxOpsGemm64Core,
    &node_nax_ops_bf16_nt_weight_loader,
);

pub const graph_nax_bf16_gemm_nn_nax: tree.Graph = makeNaxOpsMatmulGraph(
    "nax_bf16_gemm_nn_nax",
    "NaxOpsGemm64Core",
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
        .bf16_layout = .{ .transpose_b = false, .align_m = false, .align_n = false, .align_k = false, .wm = 2, .wn = 2 },
    },
    refNaxOpsGemm64Core,
    &node_nax_ops_bf16_nn_weight_loader,
);

pub const graph_nax_q4_g64_gemm_nax_bf16: tree.Graph = makeNaxOpsMatmulGraph(
    "nax_q4_g64_gemm_nax_bf16",
    "NaxOpsGemm64Core",
    .{
        .bm = 64,
        .bn = 64,
        .fg = 64,
        .nsg = 4,
        .sg_b = 1,
        .mode2_pipe = false,
        .paired_n = false,
        .split_k = 1,
        .swz = 0,
        .comptime_n = 0,
        .comptime_k = 0,
        .bf16_layout = .{ .transpose_b = true, .align_m = false, .align_n = false, .align_k = false, .wm = 2, .wn = 2 },
    },
    refNaxOpsGemm64Core,
    &node_nax_ops_affine_q4_g64_weight_loader,
);

pub const graph_nax_q4_g64_gemm_nax_smallm_bf16: tree.Graph = makeNaxOpsMatmulGraph(
    "nax_q4_g64_gemm_nax_smallm_bf16",
    "NaxOpsQ4SmallMCore",
    .{
        .bm = 16,
        .bn = 16,
        .fg = 64,
        .nsg = 1,
        .sg_b = 1,
        .mode2_pipe = false,
        .paired_n = false,
        .split_k = 1,
        .swz = 0,
        .comptime_n = 0,
        .comptime_k = 0,
        .bf16_layout = null,
    },
    refNaxOpsQ4SmallMCore,
    &node_nax_ops_affine_q4_g64_weight_loader,
);

pub const graph_nax_q4_g64_mlx_qmv_nax_bf16: tree.Graph = makeNaxOpsMatmulGraph(
    "nax_q4_g64_mlx_qmv_nax_bf16",
    "NaxOpsQ4QmvCore",
    .{
        .bm = 16,
        .bn = 32,
        .fg = 128,
        .nsg = 8,
        .sg_b = 1,
        .mode2_pipe = false,
        .paired_n = false,
        .split_k = 1,
        .swz = 0,
        .comptime_n = 0,
        .comptime_k = 0,
        .bf16_layout = null,
    },
    refNaxOpsQ4QmvCore,
    &node_nax_ops_affine_q4_g64_weight_loader,
);

pub const graph_nax_q4_g64_mlx_qmv_nax_m8_bf16: tree.Graph = makeNaxOpsMatmulGraph(
    "nax_q4_g64_mlx_qmv_nax_m8_bf16",
    "NaxOpsQ4QmvCore",
    .{
        .bm = 8,
        .bn = 32,
        .fg = 128,
        .nsg = 8,
        .sg_b = 1,
        .mode2_pipe = false,
        .paired_n = false,
        .split_k = 1,
        .swz = 0,
        .comptime_n = 0,
        .comptime_k = 0,
        .bf16_layout = null,
    },
    refNaxOpsQ4QmvCore,
    &node_nax_ops_affine_q4_g64_weight_loader,
);

pub const DEVICE_SMOKE_GRAPHS = [_]AotMatrixEntry{
    .{ .graph = graph_nax_bf16_gemm_nt_nax, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_gemm_nn_nax, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_q4_g64_gemm_nax_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_q4_g64_gemm_nax_smallm_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_q4_g64_mlx_qmv_nax_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_q4_g64_mlx_qmv_nax_m8_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
};

pub const PHASE1_AOT_MATRIX = DEVICE_SMOKE_GRAPHS;

pub fn graphGroup(comptime root_id: []const u8) c.KernelGroup {
    return fus_graphs.graphGroupIn(&DEVICE_SMOKE_GRAPHS, root_id);
}

comptime {
    fus_graphs.validateMatrices(&PHASE1_AOT_MATRIX, &DEVICE_SMOKE_GRAPHS);
}

pub const NaxOpsGemmParams = params.HostParamsType(graph_nax_bf16_gemm_nt_nax.single);
