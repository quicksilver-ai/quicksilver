// SPDX-License-Identifier: Apache-2.0
//! Wave 2B Composable KGDAG Graphs — Remaining 23 Qwen4 + DeepSeek-V4.1 Model Ops.
//!
//! Completes 100% (52/52) legacy `gpu_ops.zig` helper coverage plus deterministic zero-atomic
//! `MoeWeightedGatherReduce` (50 total Wave 2 graphs) with ZERO standalone kernels:
//! - Family 4 (11 graphs): Split / Norm / RoPE / MLA-Pack (`StridedLayoutCore`, `RowNormQuantCore`, `RopeSplitCore`)
//! - Family 5 (5 graphs): MoE Router / CSR Pack / Weighted Scatter / Grouped-Linear / Weighted Gather-Reduce (`MoeRouterScatterCore`)
//! - Family 6 (6 graphs): Causal Conv1D / Block-Pool / 2x Compress / Masked SDPA / Chunked MLA (`SeqPoolConvAttnCore`)
//! - Family 7 (1 graph): Table Gather & Quantized Lookup-Gate (`TableLookupGateCore` + HINT4XL loader)
//! Every node & core uses `tree.KernelNode.init` / `tree.MapCore.initMinimalMetal` with zero
//! default field values and full portable `ALL_BACKENDS` (Metal/CUDA/HIP/RDNA4).

const c = @import("contract.zig");
const tree = @import("tree.zig");
const params = @import("params.zig");
const w2_mod = @import("wave2_graphs.zig");

const ALL_BACKENDS: c.BackendImpls = .{
    .metal = .{ .entry_symbol = "qs_fusion_metal", .source_file = "fusion_metal.qk.hpp" },
    .cuda = .{ .entry_symbol = "qs_fusion_cuda", .source_file = "fusion_cuda.qk.hpp" },
    .hip = .{ .entry_symbol = "qs_fusion_hip", .source_file = "fusion_hip.qk.hpp" },
    .rdna4_hsa = .{ .entry_symbol = "qs_fusion_rdna4", .source_file = "fusion_rdna4.qk.hpp" },
};

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16, .float16, .int8, .uint8, .uint32, .int32, .uint64 };
const ALL_QUANTS = [_]c.QuantFormat{ .bf16, .fp16, .hint8_h256, .hint4l_g16_h256, .hint4m_g32_h256, .gguf_q8_0, .mxfp4, .mlx_q4_g64 };

const ALL_VT: c.ValueTypeSet = .{
    .dtypes = &ALL_DTYPES,
    .quants = &ALL_QUANTS,
};

const ALL_ADDR: c.AddrSpaceSet = .{
    .device_global = true,
    .constant = true,
    .threadgroup = false,
};

const ALL_DOMAINS_EXT: c.IndexDomainSet = .{
    .element = true,
    .row = true,
    .col = true,
    .block = true,
    .group = true,
    .tile = true,
    .flat_param = true,
    .indexed_list = true,
    .mask = true,
    .stencil_state = true,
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

const CTX_COL_ONLY: c.ContextMask = .{
    .row_idx = false,
    .col_idx = true,
    .k_idx = false,
    .batch_idx = false,
    .group_idx = false,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = false,
    .head_idx = false,
};

const CTX_ROW_COL: c.ContextMask = .{
    .row_idx = true,
    .col_idx = true,
    .k_idx = false,
    .batch_idx = false,
    .group_idx = false,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = false,
    .head_idx = false,
};

const CTX_ROW_COL_LEN: c.ContextMask = .{
    .row_idx = true,
    .col_idx = true,
    .k_idx = false,
    .batch_idx = false,
    .group_idx = false,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = true,
    .head_idx = false,
};

const CTX_COL_K: c.ContextMask = .{
    .row_idx = false,
    .col_idx = true,
    .k_idx = true,
    .batch_idx = false,
    .group_idx = false,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = false,
    .head_idx = false,
};

const CTX_PACK_Q: c.ContextMask = .{
    .row_idx = true,
    .col_idx = true,
    .k_idx = false,
    .batch_idx = true,
    .group_idx = false,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = false,
    .head_idx = true,
};

const CTX_UNPACK_O_LOAD: c.ContextMask = .{
    .row_idx = true,
    .col_idx = true,
    .k_idx = false,
    .batch_idx = false,
    .group_idx = true,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = false,
    .head_idx = true,
};

const CTX_ND_BHSD: c.ContextMask = .{
    .row_idx = true,
    .col_idx = true,
    .k_idx = false,
    .batch_idx = true,
    .group_idx = false,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = true,
    .head_idx = true,
};

const CTX_ATTN_GATE_ROT: c.ContextMask = .{
    .row_idx = true,
    .col_idx = true,
    .k_idx = true,
    .batch_idx = true,
    .group_idx = false,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = true,
    .head_idx = true,
};

const CTX_SPLIT_IDX_STORE: c.ContextMask = .{
    .row_idx = true,
    .col_idx = true,
    .k_idx = false,
    .batch_idx = true,
    .group_idx = true,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = true,
    .head_idx = true,
};

const CTX_SPLIT_Q_GATE_LOAD: c.ContextMask = .{
    .row_idx = true,
    .col_idx = true,
    .k_idx = true,
    .batch_idx = true,
    .group_idx = false,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = true,
    .head_idx = true,
};

const CTX_SPLIT_Q_GATE_STORE: c.ContextMask = .{
    .row_idx = true,
    .col_idx = true,
    .k_idx = true,
    .batch_idx = true,
    .group_idx = true,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = true,
    .head_idx = true,
};

const CTX_GDN_SPLIT: c.ContextMask = .{
    .row_idx = true,
    .col_idx = true,
    .k_idx = true,
    .batch_idx = true,
    .group_idx = true,
    .lane_idx = false,
    .warp_idx = true,
    .row_len = true,
    .head_idx = true,
};

const CTX_ROPE_SPLIT_LOAD: c.ContextMask = .{
    .row_idx = true,
    .col_idx = true,
    .k_idx = true,
    .batch_idx = true,
    .group_idx = true,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = true,
    .head_idx = true,
};

const CTX_ROPE_SPLIT_STORE: c.ContextMask = .{
    .row_idx = true,
    .col_idx = true,
    .k_idx = true,
    .batch_idx = true,
    .group_idx = false,
    .lane_idx = false,
    .warp_idx = true,
    .row_len = true,
    .head_idx = true,
};

const CTX_MOE_ROUTER_SCORE: c.ContextMask = .{
    .row_idx = true,
    .col_idx = true,
    .k_idx = true,
    .batch_idx = false,
    .group_idx = false,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = true,
    .head_idx = false,
};

const CTX_SCATTER_LOAD: c.ContextMask = .{
    .row_idx = false,
    .col_idx = true,
    .k_idx = true,
    .batch_idx = false,
    .group_idx = false,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = true,
    .head_idx = false,
};

const CTX_MOE_CSR_STORE: c.ContextMask = .{
    .row_idx = true,
    .col_idx = true,
    .k_idx = true,
    .batch_idx = false,
    .group_idx = true,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = false,
    .head_idx = false,
};

const CTX_CONV_LOAD: c.ContextMask = .{
    .row_idx = false,
    .col_idx = true,
    .k_idx = true,
    .batch_idx = false,
    .group_idx = true,
    .lane_idx = false,
    .warp_idx = true,
    .row_len = true,
    .head_idx = true,
};

const CTX_CONV_STORE: c.ContextMask = .{
    .row_idx = true,
    .col_idx = true,
    .k_idx = false,
    .batch_idx = false,
    .group_idx = false,
    .lane_idx = false,
    .warp_idx = true,
    .row_len = true,
    .head_idx = false,
};

const CTX_COMPRESS_KV: c.ContextMask = .{
    .row_idx = true,
    .col_idx = true,
    .k_idx = false,
    .batch_idx = true,
    .group_idx = true,
    .lane_idx = false,
    .warp_idx = true,
    .row_len = false,
    .head_idx = false,
};

const CTX_SDPA_STORE: c.ContextMask = .{
    .row_idx = true,
    .col_idx = true,
    .k_idx = false,
    .batch_idx = true,
    .group_idx = false,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = true,
    .head_idx = true,
};

const TILE_1x64x16 = [_]c.TileShape{ .{ .m = 1, .n = 64, .k = 16 }, .{ .m = 16, .n = 16, .k = 16 } };
const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };

const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_I8: c.ValueType = .{ .dtype = .int8 };
const VT_U8: c.ValueType = .{ .dtype = .uint8 };
const VT_U32: c.ValueType = .{ .dtype = .uint32 };
const VT_I32: c.ValueType = .{ .dtype = .int32 };

const ROOT_OPERAND_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS_EXT,
    .max_buffers = 28,
};

const WAVE2B_LAYOUT_IN_SLOT: c.SlotContract = .{
    .accepted_granularity = .element,
    .accepted_tiles = &TILE_1x64x16,
    .accepted_type_pairs = &.{
        .{ .in = VT_BF16, .out = VT_BF16 },
        .{ .in = VT_BF16, .out = VT_F32 },
        .{ .in = VT_F32, .out = VT_F32 },
    },
    .accepted_width_ratio = RATIO_1_1,
    .accepted_transforms = c.TransformSet.only_none,
    .available_context = FULL_CONTEXT,
    .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS_EXT, .max_buffers = 8 },
    .supports_load_before_prologue = false,
};

const WAVE2B_LAYOUT_STORE_SLOT: c.SlotContract = .{
    .accepted_granularity = .element,
    .accepted_tiles = &TILE_1x64x16,
    .accepted_type_pairs = &.{
        .{ .in = VT_BF16, .out = VT_BF16 },
        .{ .in = VT_F32, .out = VT_BF16 },
    },
    .accepted_width_ratio = RATIO_1_1,
    .accepted_transforms = c.TransformSet.only_none,
    .available_context = FULL_CONTEXT,
    .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS_EXT, .max_buffers = 8 },
    .supports_load_before_prologue = false,
};

const WAVE2B_F32_IN_SLOT: c.SlotContract = .{
    .accepted_granularity = .element,
    .accepted_tiles = &TILE_1x64x16,
    .accepted_type_pairs = &.{
        .{ .in = VT_BF16, .out = VT_F32 },
        .{ .in = VT_F32, .out = VT_F32 },
        .{ .in = VT_U8, .out = VT_F32 },
    },
    .accepted_width_ratio = RATIO_1_1,
    .accepted_transforms = c.TransformSet.only_none,
    .available_context = FULL_CONTEXT,
    .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS_EXT, .max_buffers = 8 },
    .supports_load_before_prologue = false,
};

const WAVE2B_F32_STORE_SLOT: c.SlotContract = .{
    .accepted_granularity = .element,
    .accepted_tiles = &TILE_1x64x16,
    .accepted_type_pairs = &.{
        .{ .in = VT_F32, .out = VT_BF16 },
        .{ .in = VT_F32, .out = VT_F32 },
        .{ .in = VT_U32, .out = VT_F32 },
    },
    .accepted_width_ratio = RATIO_1_1,
    .accepted_transforms = c.TransformSet.only_none,
    .available_context = FULL_CONTEXT,
    .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS_EXT, .max_buffers = 8 },
    .supports_load_before_prologue = false,
};

fn refWave2bTrace(comptime name: []const u8) tree.CpuRefFn {
    return struct {
        fn run(ctx: *tree.CpuRefContext) anyerror!void {
            try ctx.record(name);
        }
    }.run;
}

const LAYOUT_HDR = "fusion/wave2_strided_layout_core.qkh.hpp";
const ROW_HDR = "fusion/wave2_row_norm_quant_core.qkh.hpp";
const ROPE_SPLIT_HDR = "fusion/wave2_rope_split_core.qkh.hpp";
const MOE_HDR = "fusion/wave2_moe_router_scatter_core.qkh.hpp";
const SEQ_HDR = "fusion/wave2_seq_pool_conv_attn_core.qkh.hpp";
const TABLE_HDR = "fusion/wave2_table_lookup_gate_core.qkh.hpp";

// ── Core Contracts ───────────────────────────────────────────────────────────

pub const ROW_GDN_SPLIT_CORE_CONTRACT: c.NodeContract = .{
    .role = .core_map,
    .in_arity = 1,
    .out_arity = 1,
    .granularity = .element,
    .supported_tiles = &TILE_1x64x16,
    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
    .width_ratio = RATIO_1_1,
    .output_transform = .none,
    .operands = &.{
        .{ .name = "s_len", .spec = .scalar_u32, .required = true },
        .{ .name = "hk", .spec = .scalar_u32, .required = true },
        .{ .name = "hv", .spec = .scalar_u32, .required = true },
        .{ .name = "dk", .spec = .scalar_u32, .required = true },
        .{ .name = "dv", .spec = .scalar_u32, .required = true },
        .{ .name = "eps", .spec = .scalar_f32, .required = true },
    },
    .needs_context = c.ContextMask.empty,
    .load_schedule = .default,
    .block_m = 1,
    .block_k = 1,
    .cpp_symbol = "RowNormQuantCore",
    .cpp_header = ROW_HDR,
};

pub const ROPE_SPLIT_CORE_CONTRACT: c.NodeContract = .{
    .role = .core_map,
    .in_arity = 1,
    .out_arity = 1,
    .granularity = .element,
    .supported_tiles = &TILE_1x64x16,
    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
    .width_ratio = RATIO_1_1,
    .output_transform = .none,
    .operands = &.{
        .{ .name = "pos_ids", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        .{ .name = "inv_freq", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .col } }, .required = true },
        .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
        .{ .name = "n_heads", .spec = .scalar_u32, .required = true },
        .{ .name = "dn", .spec = .scalar_u32, .required = true },
        .{ .name = "dr", .spec = .scalar_u32, .required = true },
        .{ .name = "dst_stride", .spec = .scalar_u32, .required = true },
    },
    .needs_context = c.ContextMask.empty,
    .load_schedule = .default,
    .block_m = 1,
    .block_k = 1,
    .cpp_symbol = "RopeSplitCore",
    .cpp_header = ROPE_SPLIT_HDR,
};

pub const MOE_Q4_ROUTER_CORE_CONTRACT: c.NodeContract = .{
    .role = .core_map,
    .in_arity = 1,
    .out_arity = 1,
    .granularity = .element,
    .supported_tiles = &TILE_1x64x16,
    .type_pairs = &.{.{ .in = VT_F32, .out = VT_U32 }},
    .width_ratio = RATIO_1_1,
    .output_transform = .none,
    .operands = &.{
        .{ .name = "expert_offsets", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        .{ .name = "token_indices", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        .{ .name = "id_indices", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        .{ .name = "scatter_indices", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        .{ .name = "tok_sorted_slots", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
        .{ .name = "num_experts", .spec = .scalar_u32, .required = true },
        .{ .name = "top_k", .spec = .scalar_u32, .required = true },
    },
    .needs_context = c.ContextMask.empty,
    .load_schedule = .default,
    .block_m = 1,
    .block_k = 1,
    .cpp_symbol = "MoeRouterScatterCore",
    .cpp_header = MOE_HDR,
};

pub const MOE_DS41_ROUTER_CORE_CONTRACT: c.NodeContract = .{
    .role = .core_map,
    .in_arity = 1,
    .out_arity = 1,
    .granularity = .element,
    .supported_tiles = &TILE_1x64x16,
    .type_pairs = &.{.{ .in = VT_F32, .out = VT_U32 }},
    .width_ratio = RATIO_1_1,
    .output_transform = .none,
    .operands = &.{
        .{ .name = "expert_offsets", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        .{ .name = "token_indices", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        .{ .name = "id_indices", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        .{ .name = "scatter_indices", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        .{ .name = "tok_sorted_slots", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
        .{ .name = "num_experts", .spec = .scalar_u32, .required = true },
        .{ .name = "top_k", .spec = .scalar_u32, .required = true },
        .{ .name = "n_group", .spec = .scalar_u32, .required = true },
        .{ .name = "topk_group", .spec = .scalar_u32, .required = true },
        .{ .name = "scoring_func", .spec = .scalar_u32, .required = true },
        .{ .name = "norm_topk_prob", .spec = .scalar_u32, .required = true },
        .{ .name = "routed_scaling_factor", .spec = .scalar_f32, .required = true },
    },
    .needs_context = c.ContextMask.empty,
    .load_schedule = .default,
    .block_m = 1,
    .block_k = 1,
    .cpp_symbol = "MoeRouterScatterCore",
    .cpp_header = MOE_HDR,
};

pub const MOE_SCATTER_CORE_CONTRACT: c.NodeContract = .{
    .role = .core_map,
    .in_arity = 1,
    .out_arity = 1,
    .granularity = .element,
    .supported_tiles = &TILE_1x64x16,
    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
    .width_ratio = RATIO_1_1,
    .output_transform = .none,
    .operands = &.{
        .{ .name = "scatter_indices", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        .{ .name = "route_weights", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
        .{ .name = "d_dim", .spec = .scalar_u32, .required = true },
        .{ .name = "total_assign", .spec = .scalar_u32, .required = true },
    },
    .needs_context = c.ContextMask.empty,
    .load_schedule = .default,
    .block_m = 1,
    .block_k = 1,
    .cpp_symbol = "MoeRouterScatterCore",
    .cpp_header = MOE_HDR,
};

pub const MOE_WOA_CORE_CONTRACT: c.NodeContract = .{
    .role = .core_map,
    .in_arity = 1,
    .out_arity = 1,
    .granularity = .element,
    .supported_tiles = &TILE_1x64x16,
    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
    .width_ratio = RATIO_1_1,
    .output_transform = .none,
    .operands = &.{
        .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
        .{ .name = "og", .spec = .scalar_u32, .required = true },
        .{ .name = "ol", .spec = .scalar_u32, .required = true },
        .{ .name = "group_in", .spec = .scalar_u32, .required = true },
    },
    .needs_context = c.ContextMask.empty,
    .load_schedule = .default,
    .block_m = 1,
    .block_k = 1,
    .cpp_symbol = "MoeRouterScatterCore",
    .cpp_header = MOE_HDR,
};

pub const MOE_GATHER_REDUCE_CORE_CONTRACT: c.NodeContract = .{
    .role = .core_map,
    .in_arity = 1,
    .out_arity = 1,
    .granularity = .element,
    .supported_tiles = &TILE_1x64x16,
    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
    .width_ratio = RATIO_1_1,
    .output_transform = .none,
    .operands = &.{
        .{ .name = "tok_sorted_slots", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        .{ .name = "tok_route_weights", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        .{ .name = "m_rows", .spec = .scalar_u32, .required = true },
        .{ .name = "d_dim", .spec = .scalar_u32, .required = true },
        .{ .name = "top_k", .spec = .scalar_u32, .required = true },
        .{ .name = "total_assign", .spec = .scalar_u32, .required = true },
    },
    .needs_context = c.ContextMask.empty,
    .load_schedule = .default,
    .block_m = 1,
    .block_k = 1,
    .cpp_symbol = "MoeRouterScatterCore",
    .cpp_header = MOE_HDR,
};

pub const SEQ_CONV1D_CORE_CONTRACT: c.NodeContract = .{
    .role = .core_map,
    .in_arity = 1,
    .out_arity = 1,
    .granularity = .element,
    .supported_tiles = &TILE_1x64x16,
    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
    .width_ratio = RATIO_1_1,
    .output_transform = .none,
    .operands = &.{
        .{ .name = "s_len", .spec = .scalar_u32, .required = true },
        .{ .name = "conv_dim", .spec = .scalar_u32, .required = true },
        .{ .name = "k_conv", .spec = .scalar_u32, .required = true },
    },
    .needs_context = c.ContextMask.empty,
    .load_schedule = .default,
    .block_m = 1,
    .block_k = 1,
    .cpp_symbol = "SeqPoolConvAttnCore",
    .cpp_header = SEQ_HDR,
};

pub const SEQ_MEAN_POOL_CORE_CONTRACT: c.NodeContract = .{
    .role = .core_map,
    .in_arity = 1,
    .out_arity = 1,
    .granularity = .element,
    .supported_tiles = &TILE_1x64x16,
    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
    .width_ratio = RATIO_1_1,
    .output_transform = .none,
    .operands = &.{
        .{ .name = "kv_len", .spec = .scalar_u32, .required = true },
        .{ .name = "blk_size", .spec = .scalar_u32, .required = true },
        .{ .name = "d_idx", .spec = .scalar_u32, .required = true },
        .{ .name = "b_start", .spec = .scalar_u32, .required = true },
        .{ .name = "nb", .spec = .scalar_u32, .required = true },
    },
    .needs_context = c.ContextMask.empty,
    .load_schedule = .default,
    .block_m = 1,
    .block_k = 1,
    .cpp_symbol = "SeqPoolConvAttnCore",
    .cpp_header = SEQ_HDR,
};

pub const SEQ_COMPRESS2X_MEAN_CORE_CONTRACT: c.NodeContract = .{
    .role = .core_map,
    .in_arity = 1,
    .out_arity = 1,
    .granularity = .element,
    .supported_tiles = &TILE_1x64x16,
    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
    .width_ratio = RATIO_1_1,
    .output_transform = .none,
    .operands = &.{
        .{ .name = "g_start", .spec = .scalar_u32, .required = true },
        .{ .name = "g_end", .spec = .scalar_u32, .required = true },
        .{ .name = "dim", .spec = .scalar_u32, .required = true },
    },
    .needs_context = c.ContextMask.empty,
    .load_schedule = .default,
    .block_m = 1,
    .block_k = 1,
    .cpp_symbol = "SeqPoolConvAttnCore",
    .cpp_header = SEQ_HDR,
};

pub const SEQ_COMPRESS2X_KV_CORE_CONTRACT: c.NodeContract = .{
    .role = .core_map,
    .in_arity = 1,
    .out_arity = 1,
    .granularity = .element,
    .supported_tiles = &TILE_1x64x16,
    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
    .width_ratio = RATIO_1_1,
    .output_transform = .none,
    .operands = &.{
        .{ .name = "g_start", .spec = .scalar_u32, .required = true },
        .{ .name = "g_end", .spec = .scalar_u32, .required = true },
        .{ .name = "kvr", .spec = .scalar_u32, .required = true },
        .{ .name = "dr", .spec = .scalar_u32, .required = true },
        .{ .name = "eps", .spec = .scalar_f32, .required = true },
    },
    .needs_context = c.ContextMask.empty,
    .load_schedule = .default,
    .block_m = 1,
    .block_k = 1,
    .cpp_symbol = "SeqPoolConvAttnCore",
    .cpp_header = SEQ_HDR,
};

pub const SEQ_MASKED_SDPA_CORE_CONTRACT: c.NodeContract = .{
    .role = .core_map,
    .in_arity = 1,
    .out_arity = 1,
    .granularity = .element,
    .supported_tiles = &TILE_1x64x16,
    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
    .width_ratio = RATIO_1_1,
    .output_transform = .none,
    .operands = &.{
        .{ .name = "hq", .spec = .scalar_u32, .required = true },
        .{ .name = "hkv", .spec = .scalar_u32, .required = true },
        .{ .name = "sq", .spec = .scalar_u32, .required = true },
        .{ .name = "sk", .spec = .scalar_u32, .required = true },
        .{ .name = "d_head", .spec = .scalar_u32, .required = true },
        .{ .name = "scale", .spec = .scalar_f32, .required = true },
    },
    .needs_context = c.ContextMask.empty,
    .load_schedule = .default,
    .block_m = 1,
    .block_k = 1,
    .cpp_symbol = "SeqPoolConvAttnCore",
    .cpp_header = SEQ_HDR,
};

pub const SEQ_CHUNKED_MLA_CORE_CONTRACT: c.NodeContract = .{
    .role = .core_map,
    .in_arity = 1,
    .out_arity = 1,
    .granularity = .element,
    .supported_tiles = &TILE_1x64x16,
    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
    .width_ratio = RATIO_1_1,
    .output_transform = .none,
    .operands = &.{
        .{ .name = "topk_ids", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        .{ .name = "n_heads", .spec = .scalar_u32, .required = true },
        .{ .name = "l_b", .spec = .scalar_u32, .required = true },
        .{ .name = "row_off", .spec = .scalar_u32, .required = true },
        .{ .name = "pos_off", .spec = .scalar_u32, .required = true },
        .{ .name = "kv_len", .spec = .scalar_u32, .required = true },
        .{ .name = "kvr", .spec = .scalar_u32, .required = true },
        .{ .name = "dr", .spec = .scalar_u32, .required = true },
        .{ .name = "ktop", .spec = .scalar_u32, .required = true },
        .{ .name = "use_topk", .spec = .scalar_u32, .required = true },
        .{ .name = "ratio", .spec = .scalar_u32, .required = true },
        .{ .name = "scale", .spec = .scalar_f32, .required = true },
    },
    .needs_context = c.ContextMask.empty,
    .load_schedule = .default,
    .block_m = 1,
    .block_k = 1,
    .cpp_symbol = "SeqPoolConvAttnCore",
    .cpp_header = SEQ_HDR,
};

pub const TABLE_LOOKUP_GATE_CORE_CONTRACT: c.NodeContract = .{
    .role = .core_map,
    .in_arity = 1,
    .out_arity = 1,
    .granularity = .element,
    .supported_tiles = &TILE_1x64x16,
    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
    .width_ratio = RATIO_1_1,
    .output_transform = .none,
    .operands = &.{
        .{ .name = "row_ids", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        .{ .name = "qk_w", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .col } }, .required = true },
        .{ .name = "l_rows", .spec = .scalar_u32, .required = true },
        .{ .name = "hc", .spec = .scalar_u32, .required = true },
        .{ .name = "d_dim", .spec = .scalar_u32, .required = true },
        .{ .name = "n_slots", .spec = .scalar_u32, .required = true },
        .{ .name = "table_rows", .spec = .scalar_u32, .required = true },
        .{ .name = "width", .spec = .scalar_u32, .required = true },
        .{ .name = "eps", .spec = .scalar_f32, .required = true },
    },
    .needs_context = c.ContextMask.empty,
    .load_schedule = .default,
    .block_m = 1,
    .block_k = 1,
    .cpp_symbol = "TableLookupGateCore",
    .cpp_header = TABLE_HDR,
};

fn makeNode(
    comptime id: []const u8,
    comptime role: c.NodeRole,
    comptime in_arity: u8,
    comptime out_arity: u8,
    comptime tp: c.TypePair,
    comptime operands: []const c.OperandDecl,
    comptime needs_context: c.ContextMask,
    comptime cpp_symbol: []const u8,
    comptime cpp_header: []const u8,
    comptime pro: ?*const tree.KernelNode,
) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = role,
            .in_arity = in_arity,
            .out_arity = out_arity,
            .granularity = .element,
            .supported_tiles = &TILE_1x64x16,
            .type_pairs = &.{tp},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = operands,
            .needs_context = needs_context,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 1,
            .cpp_symbol = cpp_symbol,
            .cpp_header = cpp_header,
        },
        refWave2bTrace(id),
        ALL_BACKENDS,
        pro,
        null,
    );
}

pub fn build(
    comptime node_wave2_flat_store_bf16: *const tree.KernelNode,
    comptime node_wave2_row2d_store_bf16: *const tree.KernelNode,
) type {
    return struct {
        fn makeLayoutGraph(comptime id: []const u8, comptime in_node: *const tree.KernelNode, comptime store_node: *const tree.KernelNode) tree.Graph {
            return .{
                .single = .{
                    .map = tree.MapCore.initMinimalMetal(
                        id,
                        w2_mod.STRIDED_LAYOUT_CORE_CONTRACT,
                        ROOT_OPERAND_CONSTRAINTS,
                        0,
                        refWave2bTrace(id),
                        ALL_BACKENDS,
                        .{ .in = in_node, .store = store_node },
                        .{ .in = WAVE2B_LAYOUT_IN_SLOT, .store = WAVE2B_LAYOUT_STORE_SLOT },
                    ),
                },
            };
        }

        fn makeF32Graph(
            comptime id: []const u8,
            comptime core_contract: c.NodeContract,
            comptime smem_bytes: u32,
            comptime in_node: *const tree.KernelNode,
            comptime store_node: *const tree.KernelNode,
        ) tree.Graph {
            return .{
                .single = .{
                    .map = tree.MapCore.initMinimalMetal(
                        id,
                        core_contract,
                        ROOT_OPERAND_CONSTRAINTS,
                        smem_bytes,
                        refWave2bTrace(id),
                        ALL_BACKENDS,
                        .{ .in = in_node, .store = store_node },
                        .{ .in = WAVE2B_F32_IN_SLOT, .store = WAVE2B_F32_STORE_SLOT },
                    ),
                },
            };
        }

        // ── Family 4A: SplitKV / MLA Pack-Unpack on `StridedLayoutCore` (4 graphs) ──

        pub const node_wave2_split_kv_load_bf16: tree.KernelNode = makeNode(
            "wave2_split_kv_load_bf16",
            .source_loader,
            0,
            1,
            .{ .in = VT_BF16, .out = VT_BF16 },
            &.{
                .{ .name = "kv_a", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "in_stride", .spec = .scalar_u32, .required = true },
                .{ .name = "src_kvr", .spec = .scalar_u32, .required = true },
                .{ .name = "pe_off", .spec = .scalar_u32, .required = true },
            },
            CTX_ROW_COL,
            "Wave2SplitKvLoadBf16",
            LAYOUT_HDR,
            null,
        );

        pub const node_wave2_split_kv_tee_store_bf16: tree.KernelNode = makeNode(
            "wave2_split_kv_tee_store_bf16",
            .tee_store,
            1,
            2,
            .{ .in = VT_BF16, .out = VT_BF16 },
            &.{
                .{ .name = "c_kv_raw", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "k_pe_raw", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "dst_kvr", .spec = .scalar_u32, .required = true },
                .{ .name = "dst_dr", .spec = .scalar_u32, .required = true },
            },
            CTX_ROW_COL,
            "Wave2SplitKvTeeStoreBf16",
            LAYOUT_HDR,
            null,
        );

        pub const node_wave2_pack_q_mla_load_bf16: tree.KernelNode = makeNode(
            "wave2_pack_q_mla_load_bf16",
            .source_loader,
            0,
            1,
            .{ .in = VT_BF16, .out = VT_BF16 },
            &.{
                .{ .name = "q_absorb", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "q_pe", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "src_row_off", .spec = .scalar_u32, .required = true },
                .{ .name = "kvr", .spec = .scalar_u32, .required = true },
                .{ .name = "dr", .spec = .scalar_u32, .required = true },
            },
            CTX_PACK_Q,
            "Wave2PackQMlaLoadBf16",
            LAYOUT_HDR,
            null,
        );

        pub const node_wave2_pack_kv_mla_load_bf16: tree.KernelNode = makeNode(
            "wave2_pack_kv_mla_load_bf16",
            .source_loader,
            0,
            1,
            .{ .in = VT_BF16, .out = VT_BF16 },
            &.{
                .{ .name = "src_kv", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "src_pe", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "kvr", .spec = .scalar_u32, .required = true },
                .{ .name = "dr", .spec = .scalar_u32, .required = true },
            },
            CTX_ROW_COL,
            "Wave2PackKvMlaLoadBf16",
            LAYOUT_HDR,
            null,
        );

        pub const node_wave2_pack_kv_mla_tee_store_bf16: tree.KernelNode = makeNode(
            "wave2_pack_kv_mla_tee_store_bf16",
            .tee_store,
            1,
            2,
            .{ .in = VT_BF16, .out = VT_BF16 },
            &.{
                .{ .name = "k_mla", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "v_mla", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "v_kvr", .spec = .scalar_u32, .required = true },
            },
            CTX_COL_K,
            "Wave2PackKvMlaTeeStoreBf16",
            LAYOUT_HDR,
            null,
        );

        pub const node_wave2_unpack_o_mla_load_bf16: tree.KernelNode = makeNode(
            "wave2_unpack_o_mla_load_bf16",
            .source_loader,
            0,
            1,
            .{ .in = VT_BF16, .out = VT_BF16 },
            &.{
                .{ .name = "o_mla", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "dk_mla", .spec = .scalar_u32, .required = true },
            },
            CTX_UNPACK_O_LOAD,
            "Wave2UnpackOMlaLoadBf16",
            LAYOUT_HDR,
            null,
        );

        pub const node_wave2_unpack_o_mla_store_bf16: tree.KernelNode = makeNode(
            "wave2_unpack_o_mla_store_bf16",
            .hook_epilogue,
            1,
            1,
            .{ .in = VT_BF16, .out = VT_BF16 },
            &.{
                .{ .name = "o_lat", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "dst_row_off", .spec = .scalar_u32, .required = true },
            },
            CTX_ND_BHSD,
            "Wave2UnpackOMlaStoreBf16",
            LAYOUT_HDR,
            null,
        );

        pub const graph_wave2_ds41_split_kv = makeLayoutGraph("wave2_ds41_split_kv", &node_wave2_split_kv_load_bf16, &node_wave2_split_kv_tee_store_bf16);
        pub const graph_wave2_ds41_pack_q_mla = makeLayoutGraph("wave2_ds41_pack_q_mla", &node_wave2_pack_q_mla_load_bf16, node_wave2_flat_store_bf16);
        pub const graph_wave2_ds41_pack_kv_mla = makeLayoutGraph("wave2_ds41_pack_kv_mla", &node_wave2_pack_kv_mla_load_bf16, &node_wave2_pack_kv_mla_tee_store_bf16);
        pub const graph_wave2_ds41_unpack_o_mla = makeLayoutGraph("wave2_ds41_unpack_o_mla", &node_wave2_unpack_o_mla_load_bf16, &node_wave2_unpack_o_mla_store_bf16);

        // ── Family 4B: Split / Norm / FWHT-Gate on `RowNormQuantCore` (5 graphs) ──

        pub const node_wave2_attn_gate_rot_load_f32: tree.KernelNode = makeNode(
            "wave2_attn_gate_rot_load_f32",
            .source_loader,
            0,
            1,
            .{ .in = VT_BF16, .out = VT_F32 },
            &.{
                .{ .name = "attn_out", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "gate_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            CTX_ATTN_GATE_ROT,
            "Wave2AttnGateRotLoadF32",
            ROW_HDR,
            null,
        );

        pub const node_wave2_attn_gate_splitmix_hook: tree.KernelNode = makeNode(
            "wave2_attn_gate_splitmix_hook",
            .hook_prologue,
            1,
            1,
            .{ .in = VT_F32, .out = VT_F32 },
            &.{},
            CTX_COL_ONLY,
            "Wave2SplitmixRowSignHook",
            ROW_HDR,
            &node_wave2_attn_gate_rot_load_f32,
        );

        pub const node_wave2_qsa_split_idx_qk_load_f32: tree.KernelNode = makeNode(
            "wave2_qsa_split_idx_qk_load_f32",
            .source_loader,
            0,
            1,
            .{ .in = VT_BF16, .out = VT_F32 },
            &.{
                .{ .name = "idx_qk", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            CTX_ND_BHSD,
            "Wave2QsaSplitIdxQkLoadF32",
            ROW_HDR,
            null,
        );

        pub const node_wave2_qsa_split_idx_qk_tee_store_bf16: tree.KernelNode = makeNode(
            "wave2_qsa_split_idx_qk_tee_store_bf16",
            .tee_store,
            1,
            2,
            .{ .in = VT_F32, .out = VT_BF16 },
            &.{
                .{ .name = "q_norm", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .col } }, .required = true },
                .{ .name = "k_norm", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .col } }, .required = true },
                .{ .name = "q_idx_bhsd", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "k_idx_bhsd", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            CTX_SPLIT_IDX_STORE,
            "Wave2QsaSplitIdxQkTeeStoreBf16",
            ROW_HDR,
            null,
        );

        pub const node_wave2_qsa_split_q_gate_load_f32: tree.KernelNode = makeNode(
            "wave2_qsa_split_q_gate_load_f32",
            .source_loader,
            0,
            1,
            .{ .in = VT_BF16, .out = VT_F32 },
            &.{
                .{ .name = "q_proj", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            CTX_SPLIT_Q_GATE_LOAD,
            "Wave2QsaSplitQGateLoadF32",
            ROW_HDR,
            null,
        );

        pub const node_wave2_qsa_split_q_gate_tee_store_bf16: tree.KernelNode = makeNode(
            "wave2_qsa_split_q_gate_tee_store_bf16",
            .tee_store,
            1,
            2,
            .{ .in = VT_F32, .out = VT_BF16 },
            &.{
                .{ .name = "q_norm", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .col } }, .required = true },
                .{ .name = "q_bhsd", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "gate_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            CTX_SPLIT_Q_GATE_STORE,
            "Wave2QsaSplitQGateTeeStoreBf16",
            ROW_HDR,
            null,
        );

        pub const node_wave2_gdn_hf_split_load_f32: tree.KernelNode = makeNode(
            "wave2_gdn_hf_split_load_f32",
            .source_loader,
            0,
            1,
            .{ .in = VT_BF16, .out = VT_F32 },
            &.{
                .{ .name = "conv_out", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            CTX_GDN_SPLIT,
            "Wave2GdnHfSplitLoadF32",
            ROW_HDR,
            null,
        );

        pub const node_wave2_gdn_hf_split_tee_store_bf16: tree.KernelNode = makeNode(
            "wave2_gdn_hf_split_tee_store_bf16",
            .tee_store,
            1,
            2,
            .{ .in = VT_F32, .out = VT_BF16 },
            &.{
                .{ .name = "q_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "k_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "v_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            CTX_GDN_SPLIT,
            "Wave2GdnHfSplitTeeStoreBf16",
            ROW_HDR,
            null,
        );

        pub const node_wave2_ple_hf_gate_load_f32: tree.KernelNode = makeNode(
            "wave2_ple_hf_gate_load_f32",
            .source_loader,
            0,
            1,
            .{ .in = VT_BF16, .out = VT_F32 },
            &.{
                .{ .name = "key_raw", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "val_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "stream_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "norm_key", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "norm_query", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            CTX_SPLIT_Q_GATE_LOAD,
            "Wave2PleHfGateLoadF32",
            ROW_HDR,
            null,
        );

        pub const node_wave2_ple_hf_gate_tee_store_bf16: tree.KernelNode = makeNode(
            "wave2_ple_hf_gate_tee_store_bf16",
            .tee_store,
            1,
            2,
            .{ .in = VT_F32, .out = VT_BF16 },
            &.{
                .{ .name = "norm_conv", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "gv_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "gvn_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            CTX_SPLIT_Q_GATE_LOAD,
            "Wave2PleHfGateTeeStoreBf16",
            ROW_HDR,
            null,
        );

        pub const graph_wave2_attn_gate_mul_h256_rot_bf16 = makeF32Graph(
            "wave2_attn_gate_mul_h256_rot_bf16",
            w2_mod.ROW_NORM_QUANT_CORE_CONTRACT,
            0,
            &node_wave2_attn_gate_splitmix_hook,
            node_wave2_row2d_store_bf16,
        );
        pub const graph_wave2_qsa_split_idx_qk = makeF32Graph(
            "wave2_qsa_split_idx_qk",
            w2_mod.ROW_NORM_QUANT_CORE_CONTRACT,
            0,
            &node_wave2_qsa_split_idx_qk_load_f32,
            &node_wave2_qsa_split_idx_qk_tee_store_bf16,
        );
        pub const graph_wave2_qsa_split_q_gate_norm = makeF32Graph(
            "wave2_qsa_split_q_gate_norm",
            w2_mod.ROW_NORM_QUANT_CORE_CONTRACT,
            0,
            &node_wave2_qsa_split_q_gate_load_f32,
            &node_wave2_qsa_split_q_gate_tee_store_bf16,
        );
        pub const graph_wave2_gdn_hf_split_qk_norm_v = makeF32Graph(
            "wave2_gdn_hf_split_qk_norm_v",
            ROW_GDN_SPLIT_CORE_CONTRACT,
            0,
            &node_wave2_gdn_hf_split_load_f32,
            &node_wave2_gdn_hf_split_tee_store_bf16,
        );
        pub const graph_wave2_ple_hf_gate_norm = makeF32Graph(
            "wave2_ple_hf_gate_norm",
            w2_mod.ROW_NORM_QUANT_CORE_CONTRACT,
            96,
            &node_wave2_ple_hf_gate_load_f32,
            &node_wave2_ple_hf_gate_tee_store_bf16,
        );

        // ── Family 4C: RoPE + Split on `RopeSplitCore` (2 graphs) ────────────

        pub const node_wave2_split_q_yarn_rope_load_f32: tree.KernelNode = makeNode(
            "wave2_split_q_yarn_rope_load_f32",
            .source_loader,
            0,
            1,
            .{ .in = VT_BF16, .out = VT_F32 },
            &.{
                .{ .name = "q_b", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            CTX_ROPE_SPLIT_LOAD,
            "Wave2SplitQYarnRopeLoadF32",
            ROPE_SPLIT_HDR,
            null,
        );

        pub const node_wave2_split_q_yarn_rope_tee_store_bf16: tree.KernelNode = makeNode(
            "wave2_split_q_yarn_rope_tee_store_bf16",
            .tee_store,
            1,
            2,
            .{ .in = VT_F32, .out = VT_BF16 },
            &.{
                .{ .name = "q_nope", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "q_pe", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            CTX_ROPE_SPLIT_STORE,
            "Wave2SplitQYarnRopeTeeStoreBf16",
            ROPE_SPLIT_HDR,
            null,
        );

        pub const node_wave2_yarn_rope_1h_load_f32: tree.KernelNode = makeNode(
            "wave2_yarn_rope_1h_load_f32",
            .source_loader,
            0,
            1,
            .{ .in = VT_BF16, .out = VT_F32 },
            &.{
                .{ .name = "src_buf", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            CTX_ROW_COL_LEN,
            "Wave2YarnRope1hLoadF32",
            ROPE_SPLIT_HDR,
            null,
        );

        pub const node_wave2_yarn_rope_1h_store_bf16: tree.KernelNode = makeNode(
            "wave2_yarn_rope_1h_store_bf16",
            .hook_epilogue,
            1,
            1,
            .{ .in = VT_F32, .out = VT_BF16 },
            &.{
                .{ .name = "dst_buf", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            CTX_ROW_COL_LEN,
            "Wave2YarnRope1hStoreBf16",
            ROPE_SPLIT_HDR,
            null,
        );

        pub const graph_wave2_ds41_split_q_yarn_rope = makeF32Graph(
            "wave2_ds41_split_q_yarn_rope",
            ROPE_SPLIT_CORE_CONTRACT,
            0,
            &node_wave2_split_q_yarn_rope_load_f32,
            &node_wave2_split_q_yarn_rope_tee_store_bf16,
        );
        pub const graph_wave2_ds41_yarn_rope_1h = makeF32Graph(
            "wave2_ds41_yarn_rope_1h",
            ROPE_SPLIT_CORE_CONTRACT,
            0,
            &node_wave2_yarn_rope_1h_load_f32,
            &node_wave2_yarn_rope_1h_store_bf16,
        );

        // ── Family 5: MoE Router / CSR / Scatter / Grouped-Linear (`MoeRouterScatterCore`, 4 graphs) ──

        pub const node_wave2_q4_moe_prob_score_hook: tree.KernelNode = makeNode(
            "wave2_q4_moe_prob_score_hook",
            .source_loader,
            0,
            1,
            .{ .in = VT_BF16, .out = VT_F32 },
            &.{
                .{ .name = "probs", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            CTX_ROW_COL_LEN,
            "Wave2Q4MoeProbScoreHook",
            MOE_HDR,
            null,
        );

        pub const node_wave2_ds41_moe_score_hook: tree.KernelNode = makeNode(
            "wave2_ds41_moe_score_hook",
            .source_loader,
            0,
            1,
            .{ .in = VT_BF16, .out = VT_F32 },
            &.{
                .{ .name = "router_bf16", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "router_bias", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .col } }, .required = true },
                .{ .name = "scoring_mode", .spec = .scalar_u32, .required = true },
                .{ .name = "has_bias", .spec = .scalar_u32, .required = true },
            },
            CTX_MOE_ROUTER_SCORE,
            "Wave2Ds41MoeScoreHook",
            MOE_HDR,
            null,
        );

        pub const node_wave2_moe_csr_store_hook: tree.KernelNode = makeNode(
            "wave2_moe_csr_store_hook",
            .tee_store,
            1,
            2,
            .{ .in = VT_U32, .out = VT_F32 },
            &.{
                .{ .name = "route_weights", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
                .{ .name = "tok_route_weights", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            },
            CTX_MOE_CSR_STORE,
            "Wave2MoeCsrStoreHook",
            MOE_HDR,
            null,
        );

        pub const node_wave2_weighted_scatter_load_f32: tree.KernelNode = makeNode(
            "wave2_weighted_scatter_load_f32",
            .source_loader,
            0,
            1,
            .{ .in = VT_BF16, .out = VT_F32 },
            &.{
                .{ .name = "down_grp", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            CTX_SCATTER_LOAD,
            "Wave2WeightedScatterLoadF32",
            MOE_HDR,
            null,
        );

        pub const node_wave2_weighted_scatter_store_f32: tree.KernelNode = makeNode(
            "wave2_weighted_scatter_store_f32",
            .hook_epilogue,
            1,
            1,
            .{ .in = VT_F32, .out = VT_F32 },
            &.{
                .{ .name = "out_f32", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            CTX_ROW_COL_LEN,
            "Wave2WeightedScatterStoreF32",
            MOE_HDR,
            null,
        );

        pub const node_wave2_grouped_woa_load_f32: tree.KernelNode = makeNode(
            "wave2_grouped_woa_load_f32",
            .source_loader,
            0,
            1,
            .{ .in = VT_BF16, .out = VT_F32 },
            &.{
                .{ .name = "o_heads", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "wo_a", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            CTX_GDN_SPLIT,
            "Wave2GroupedWoaLoadF32",
            MOE_HDR,
            null,
        );

        pub const node_wave2_grouped_woa_store_bf16: tree.KernelNode = makeNode(
            "wave2_grouped_woa_store_bf16",
            .hook_epilogue,
            1,
            1,
            .{ .in = VT_F32, .out = VT_BF16 },
            &.{
                .{ .name = "o_lora", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            CTX_SPLIT_IDX_STORE,
            "Wave2GroupedWoaStoreBf16",
            MOE_HDR,
            null,
        );

        pub const node_wave2_moe_weighted_gather_load_f32: tree.KernelNode = makeNode(
            "wave2_moe_weighted_gather_load_f32",
            .source_loader,
            0,
            1,
            .{ .in = VT_BF16, .out = VT_F32 },
            &.{
                .{ .name = "moe_down_out", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            CTX_SCATTER_LOAD,
            "Wave2MoeWeightedGatherLoadF32",
            MOE_HDR,
            null,
        );

        pub const node_wave2_moe_weighted_gather_store_bf16: tree.KernelNode = makeNode(
            "wave2_moe_weighted_gather_store_bf16",
            .hook_epilogue,
            1,
            1,
            .{ .in = VT_F32, .out = VT_BF16 },
            &.{
                .{ .name = "out_bf16", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            CTX_ROW_COL_LEN,
            "Wave2MoeWeightedGatherStoreBf16",
            MOE_HDR,
            null,
        );

        pub const graph_wave2_q4_moe_topk_csr_pack = makeF32Graph(
            "wave2_q4_moe_topk_csr_pack",
            MOE_Q4_ROUTER_CORE_CONTRACT,
            8704,
            &node_wave2_q4_moe_prob_score_hook,
            &node_wave2_moe_csr_store_hook,
        );
        pub const graph_wave2_ds41_moe_router_csr = makeF32Graph(
            "wave2_ds41_moe_router_csr",
            MOE_DS41_ROUTER_CORE_CONTRACT,
            8704,
            &node_wave2_ds41_moe_score_hook,
            &node_wave2_moe_csr_store_hook,
        );
        pub const graph_wave2_ds41_weighted_scatter_add = makeF32Graph(
            "wave2_ds41_weighted_scatter_add",
            MOE_SCATTER_CORE_CONTRACT,
            0,
            &node_wave2_weighted_scatter_load_f32,
            &node_wave2_weighted_scatter_store_f32,
        );
        pub const graph_wave2_ds41_grouped_woa = makeF32Graph(
            "wave2_ds41_grouped_woa",
            MOE_WOA_CORE_CONTRACT,
            0,
            &node_wave2_grouped_woa_load_f32,
            &node_wave2_grouped_woa_store_bf16,
        );
        pub const graph_wave2_moe_weighted_gather_reduce = makeF32Graph(
            "wave2_moe_weighted_gather_reduce",
            MOE_GATHER_REDUCE_CORE_CONTRACT,
            0,
            &node_wave2_moe_weighted_gather_load_f32,
            &node_wave2_moe_weighted_gather_store_bf16,
        );

        // ── Family 6: Seq Conv / Block-Pool / Attention (`SeqPoolConvAttnCore`, 6 graphs) ──

        pub const node_wave2_gdn_causal_conv_load_f32: tree.KernelNode = makeNode(
            "wave2_gdn_causal_conv_load_f32",
            .source_loader,
            0,
            1,
            .{ .in = VT_BF16, .out = VT_F32 },
            &.{
                .{ .name = "qkv_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "prev_state", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .stencil_state } }, .required = true },
                .{ .name = "conv_w", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "has_prev", .spec = .scalar_u32, .required = true },
            },
            CTX_CONV_LOAD,
            "Wave2GdnCausalConvLoadF32",
            SEQ_HDR,
            null,
        );

        pub const node_wave2_gdn_causal_conv_tee_store_bf16: tree.KernelNode = makeNode(
            "wave2_gdn_causal_conv_tee_store_bf16",
            .tee_store,
            1,
            2,
            .{ .in = VT_F32, .out = VT_BF16 },
            &.{
                .{ .name = "conv_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "next_state", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            CTX_CONV_STORE,
            "Wave2GdnCausalConvTeeStoreBf16",
            SEQ_HDR,
            null,
        );

        pub const node_wave2_seq_row_load_f32: tree.KernelNode = makeNode(
            "wave2_seq_row_load_f32",
            .source_loader,
            0,
            1,
            .{ .in = VT_BF16, .out = VT_F32 },
            &.{
                .{ .name = "raw_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            CTX_ROW_COL_LEN,
            "Wave2SeqRowLoadF32",
            SEQ_HDR,
            null,
        );

        pub const node_wave2_qsa_mean_pool_store_bf16: tree.KernelNode = makeNode(
            "wave2_qsa_mean_pool_store_bf16",
            .hook_epilogue,
            1,
            1,
            .{ .in = VT_F32, .out = VT_BF16 },
            &.{
                .{ .name = "pool_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            CTX_ROW_COL_LEN,
            "Wave2QsaMeanPoolStoreBf16",
            SEQ_HDR,
            null,
        );

        pub const node_wave2_compress2x_mean_store_bf16: tree.KernelNode = makeNode(
            "wave2_compress2x_mean_store_bf16",
            .hook_epilogue,
            1,
            1,
            .{ .in = VT_F32, .out = VT_BF16 },
            &.{
                .{ .name = "comp_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            CTX_ROW_COL_LEN,
            "Wave2Compress2xMeanStoreBf16",
            SEQ_HDR,
            null,
        );

        pub const node_wave2_compress2x_kv_load_f32: tree.KernelNode = makeNode(
            "wave2_compress2x_kv_load_f32",
            .source_loader,
            0,
            1,
            .{ .in = VT_BF16, .out = VT_F32 },
            &.{
                .{ .name = "raw_kv", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "raw_gate", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "raw_pe", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "has_gate", .spec = .scalar_u32, .required = true },
            },
            CTX_COMPRESS_KV,
            "Wave2Compress2xKvLoadF32",
            SEQ_HDR,
            null,
        );

        pub const node_wave2_compress2x_kv_tee_store_bf16: tree.KernelNode = makeNode(
            "wave2_compress2x_kv_tee_store_bf16",
            .tee_store,
            1,
            2,
            .{ .in = VT_F32, .out = VT_BF16 },
            &.{
                .{ .name = "comp_norm", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .col } }, .required = true },
                .{ .name = "comp_kv", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "comp_pe", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            CTX_COMPRESS_KV,
            "Wave2Compress2xKvTeeStoreBf16",
            SEQ_HDR,
            null,
        );

        pub const node_wave2_masked_sdpa_load_f32: tree.KernelNode = makeNode(
            "wave2_masked_sdpa_load_f32",
            .source_loader,
            0,
            1,
            .{ .in = VT_BF16, .out = VT_F32 },
            &.{
                .{ .name = "q_buf", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "k_buf", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "v_buf", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "mask_buf", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .mask } }, .required = true },
            },
            CTX_GDN_SPLIT,
            "Wave2MaskedSdpaLoadF32",
            SEQ_HDR,
            null,
        );

        pub const node_wave2_masked_sdpa_store_bf16: tree.KernelNode = makeNode(
            "wave2_masked_sdpa_store_bf16",
            .hook_epilogue,
            1,
            1,
            .{ .in = VT_F32, .out = VT_BF16 },
            &.{
                .{ .name = "out_buf", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            CTX_SDPA_STORE,
            "Wave2MaskedSdpaStoreBf16",
            SEQ_HDR,
            null,
        );

        pub const node_wave2_chunked_mla_load_f32: tree.KernelNode = makeNode(
            "wave2_chunked_mla_load_f32",
            .source_loader,
            0,
            1,
            .{ .in = VT_BF16, .out = VT_F32 },
            &.{
                .{ .name = "q_absorb", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "q_pe", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "src_kv", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "src_pe", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "raw_kv", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "raw_pe", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            CTX_GDN_SPLIT,
            "Wave2ChunkedMlaLoadF32",
            SEQ_HDR,
            null,
        );

        pub const node_wave2_chunked_mla_store_bf16: tree.KernelNode = makeNode(
            "wave2_chunked_mla_store_bf16",
            .hook_epilogue,
            1,
            1,
            .{ .in = VT_F32, .out = VT_BF16 },
            &.{
                .{ .name = "o_lat", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            CTX_SDPA_STORE,
            "Wave2ChunkedMlaStoreBf16",
            SEQ_HDR,
            null,
        );

        pub const graph_wave2_gdn_causal_conv1d_silu = makeF32Graph(
            "wave2_gdn_causal_conv1d_silu",
            SEQ_CONV1D_CORE_CONTRACT,
            0,
            &node_wave2_gdn_causal_conv_load_f32,
            &node_wave2_gdn_causal_conv_tee_store_bf16,
        );
        pub const graph_wave2_qsa_mean_pool = makeF32Graph(
            "wave2_qsa_mean_pool",
            SEQ_MEAN_POOL_CORE_CONTRACT,
            0,
            &node_wave2_seq_row_load_f32,
            &node_wave2_qsa_mean_pool_store_bf16,
        );
        pub const graph_wave2_ds41_compress2x_mean = makeF32Graph(
            "wave2_ds41_compress2x_mean",
            SEQ_COMPRESS2X_MEAN_CORE_CONTRACT,
            0,
            &node_wave2_seq_row_load_f32,
            &node_wave2_compress2x_mean_store_bf16,
        );
        pub const graph_wave2_ds41_compress2x_kv = makeF32Graph(
            "wave2_ds41_compress2x_kv",
            SEQ_COMPRESS2X_KV_CORE_CONTRACT,
            0,
            &node_wave2_compress2x_kv_load_f32,
            &node_wave2_compress2x_kv_tee_store_bf16,
        );
        pub const graph_wave2_q4_masked_sdpa_bf16 = makeF32Graph(
            "wave2_q4_masked_sdpa_bf16",
            SEQ_MASKED_SDPA_CORE_CONTRACT,
            0,
            &node_wave2_masked_sdpa_load_f32,
            &node_wave2_masked_sdpa_store_bf16,
        );
        pub const graph_wave2_ds41_chunked_mla_attn = makeF32Graph(
            "wave2_ds41_chunked_mla_attn",
            SEQ_CHUNKED_MLA_CORE_CONTRACT,
            0,
            &node_wave2_chunked_mla_load_f32,
            &node_wave2_chunked_mla_store_bf16,
        );

        // ── Family 7: Table Gather & Quantized Lookup-Gate (`TableLookupGateCore`, 1 graph) ──

        pub const node_wave2_hint4xl_record_loader: tree.KernelNode = makeNode(
            "wave2_hint4xl_record_loader",
            .source_loader,
            0,
            1,
            .{ .in = VT_U8, .out = VT_F32 },
            &.{
                .{ .name = "records", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "lut", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .constant, .index_domain = .flat_param } }, .required = true },
            },
            CTX_COL_K,
            "Wave2Hint4xlRecordLoader",
            TABLE_HDR,
            null,
        );

        pub const node_wave2_table_lookup_gate_store_bf16: tree.KernelNode = makeNode(
            "wave2_table_lookup_gate_store_bf16",
            .hook_epilogue,
            1,
            1,
            .{ .in = VT_F32, .out = VT_BF16 },
            &.{
                .{ .name = "out_buf", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            CTX_SDPA_STORE,
            "Wave2TableLookupGateStoreBf16",
            TABLE_HDR,
            null,
        );

        pub const graph_wave2_ds41_engram_hint4xl_lookup_gate = makeF32Graph(
            "wave2_ds41_engram_hint4xl_lookup_gate",
            TABLE_LOOKUP_GATE_CORE_CONTRACT,
            96,
            &node_wave2_hint4xl_record_loader,
            &node_wave2_table_lookup_gate_store_bf16,
        );

        /// Complete ordered table of all 23 Wave 2B KGDAG graphs (bringing Wave 2A + 2B to 50 graphs covering 52/52 legacy helpers + deterministic zero-atomic MoE gather-reduce).
        pub const ALL_WAVE2B_GRAPHS = [_]tree.Graph{
            // Family 4: Split / Norm / RoPE / MLA-Pack (11 graphs)
            graph_wave2_ds41_split_kv,
            graph_wave2_ds41_pack_q_mla,
            graph_wave2_ds41_pack_kv_mla,
            graph_wave2_ds41_unpack_o_mla,
            graph_wave2_attn_gate_mul_h256_rot_bf16,
            graph_wave2_qsa_split_idx_qk,
            graph_wave2_qsa_split_q_gate_norm,
            graph_wave2_gdn_hf_split_qk_norm_v,
            graph_wave2_ple_hf_gate_norm,
            graph_wave2_ds41_split_q_yarn_rope,
            graph_wave2_ds41_yarn_rope_1h,
            // Family 5: MoE Router / CSR / Scatter / Grouped-Linear / Weighted Gather-Reduce (5 graphs)
            graph_wave2_q4_moe_topk_csr_pack,
            graph_wave2_ds41_moe_router_csr,
            graph_wave2_ds41_weighted_scatter_add,
            graph_wave2_ds41_grouped_woa,
            graph_wave2_moe_weighted_gather_reduce,
            // Family 6: Seq Conv / Block-Pool / Attention (6 graphs)
            graph_wave2_gdn_causal_conv1d_silu,
            graph_wave2_qsa_mean_pool,
            graph_wave2_ds41_compress2x_mean,
            graph_wave2_ds41_compress2x_kv,
            graph_wave2_q4_masked_sdpa_bf16,
            graph_wave2_ds41_chunked_mla_attn,
            // Family 7: Table Gather & Quantized Lookup-Gate (1 graph)
            graph_wave2_ds41_engram_hint4xl_lookup_gate,
        };

        // HostParamsType aliases derived from single-source KGDAG roots.
        pub const Wave2Ds41SplitKvParams = params.HostParamsType(graph_wave2_ds41_split_kv.single);
        pub const Wave2Ds41PackQMlaParams = params.HostParamsType(graph_wave2_ds41_pack_q_mla.single);
        pub const Wave2Ds41PackKvMlaParams = params.HostParamsType(graph_wave2_ds41_pack_kv_mla.single);
        pub const Wave2Ds41UnpackOMlaParams = params.HostParamsType(graph_wave2_ds41_unpack_o_mla.single);
        pub const Wave2AttnGateMulH256RotBf16Params = params.HostParamsType(graph_wave2_attn_gate_mul_h256_rot_bf16.single);
        pub const Wave2QsaSplitIdxQkParams = params.HostParamsType(graph_wave2_qsa_split_idx_qk.single);
        pub const Wave2QsaSplitQGateNormParams = params.HostParamsType(graph_wave2_qsa_split_q_gate_norm.single);
        pub const Wave2GdnHfSplitQkNormVParams = params.HostParamsType(graph_wave2_gdn_hf_split_qk_norm_v.single);
        pub const Wave2PleHfGateNormParams = params.HostParamsType(graph_wave2_ple_hf_gate_norm.single);
        pub const Wave2Ds41SplitQYarnRopeParams = params.HostParamsType(graph_wave2_ds41_split_q_yarn_rope.single);
        pub const Wave2Ds41YarnRope1hParams = params.HostParamsType(graph_wave2_ds41_yarn_rope_1h.single);
        pub const Wave2Q4MoeTopkCsrPackParams = params.HostParamsType(graph_wave2_q4_moe_topk_csr_pack.single);
        pub const Wave2Ds41MoeRouterCsrParams = params.HostParamsType(graph_wave2_ds41_moe_router_csr.single);
        pub const Wave2Ds41WeightedScatterAddParams = params.HostParamsType(graph_wave2_ds41_weighted_scatter_add.single);
        pub const Wave2Ds41GroupedWoaParams = params.HostParamsType(graph_wave2_ds41_grouped_woa.single);
        pub const Wave2MoeWeightedGatherReduceParams = params.HostParamsType(graph_wave2_moe_weighted_gather_reduce.single);
        pub const Wave2GdnCausalConv1dSiluParams = params.HostParamsType(graph_wave2_gdn_causal_conv1d_silu.single);
        pub const Wave2QsaMeanPoolParams = params.HostParamsType(graph_wave2_qsa_mean_pool.single);
        pub const Wave2Ds41Compress2xMeanParams = params.HostParamsType(graph_wave2_ds41_compress2x_mean.single);
        pub const Wave2Ds41Compress2xKvParams = params.HostParamsType(graph_wave2_ds41_compress2x_kv.single);
        pub const Wave2Q4MaskedSdpaBf16Params = params.HostParamsType(graph_wave2_q4_masked_sdpa_bf16.single);
        pub const Wave2Ds41ChunkedMlaAttnParams = params.HostParamsType(graph_wave2_ds41_chunked_mla_attn.single);
        pub const Wave2Ds41EngramHint4xlLookupGateParams = params.HostParamsType(graph_wave2_ds41_engram_hint4xl_lookup_gate.single);
    };
}
