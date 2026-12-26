// SPDX-License-Identifier: Apache-2.0
//! Composable KGDAG nodes, graphs, HostParams types, and AOT matrices owned by `quickgroup-llm`.

const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;
const fus_graphs = fusion.graphs;

const ALL_VT = fus_graphs.ALL_VT;
const ALL_ADDR = fus_graphs.ALL_ADDR;
const ALL_DOMAINS_WITH_INDEXED = fus_graphs.ALL_DOMAINS_WITH_INDEXED;
const RATIO_1_1 = fus_graphs.RATIO_1_1;
const ALL_BACKENDS = fus_graphs.ALL_BACKENDS;
const METAL_ONLY_BACKEND = fus_graphs.METAL_ONLY_BACKEND;
const ROOT_OPERAND_CONSTRAINTS = fus_graphs.ROOT_OPERAND_CONSTRAINTS;

const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_I32: c.ValueType = .{ .dtype = .int32 };
const VT_U32: c.ValueType = .{ .dtype = .uint32 };

pub const AotMatrixEntry = fus_graphs.AotMatrixEntry;

/// Shared max head dimension mirrored by `QS_LLM_MAX_HEAD_DIM` in `llm_transcendental_core.qkh.hpp`.
pub const MAX_HEAD_DIM: u32 = 256;

const TILE_LLM = [_]c.TileShape{
    .{ .m = 1, .n = 64, .k = 16 },
};

const LLM_CORE_HDR = "llm/llm_core.qkh.hpp";
const LLM_TRANS_HDR = "llm/llm_transcendental_core.qkh.hpp";

fn makeRef(comptime name: []const u8) tree.CpuRefFn {
    return struct {
        fn run(ctx: *tree.CpuRefContext) anyerror!void {
            try ctx.record(name);
        }
    }.run;
}

const LLM_MAP_NO_INDEX: tree.MapConsumedSlots = .{
    .store_chain = false,
    .src_index = false,
    .dst_index = false,
};

const LLM_MAP_WITH_DST_INDEX: tree.MapConsumedSlots = .{
    .store_chain = false,
    .src_index = false,
    .dst_index = true,
};

fn llmMapSlotContracts(
    comptime in_gran: c.Granularity,
    comptime in_pairs: []const c.TypePair,
    comptime store_gran: c.Granularity,
    comptime store_pairs: []const c.TypePair,
) tree.MapSlotContracts {
    return .{
        .in = .{
            .accepted_granularity = in_gran,
            .accepted_tiles = &TILE_LLM,
            .accepted_type_pairs = in_pairs,
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = .{
                .row_idx = true,
                .col_idx = true,
                .k_idx = false,
                .batch_idx = true,
                .group_idx = false,
                .lane_idx = true,
                .warp_idx = true,
                .row_len = true,
                .head_idx = true,
            },
            .operand_constraints = .{
                .allowed_value_types = ALL_VT,
                .allowed_addr_spaces = ALL_ADDR,
                .allowed_index_domains = ALL_DOMAINS_WITH_INDEXED,
                .max_buffers = 6,
            },
            .supports_load_before_prologue = false,
        },
        .store = .{
            .accepted_granularity = store_gran,
            .accepted_tiles = &TILE_LLM,
            .accepted_type_pairs = store_pairs,
            .accepted_width_ratio = RATIO_1_1,
            .accepted_transforms = c.TransformSet.only_none,
            .available_context = .{
                .row_idx = true,
                .col_idx = true,
                .k_idx = false,
                .batch_idx = true,
                .group_idx = false,
                .lane_idx = true,
                .warp_idx = true,
                .row_len = true,
                .head_idx = true,
            },
            .operand_constraints = .{
                .allowed_value_types = ALL_VT,
                .allowed_addr_spaces = ALL_ADDR,
                .allowed_index_domains = ALL_DOMAINS_WITH_INDEXED,
                .max_buffers = 4,
            },
            .supports_load_before_prologue = false,
        },
    };
}

// ============================================================================
// PART 1: Portable Core Graphs (`llm_core.qkh.hpp`, `.native_precise` -> `.precise`)
// ============================================================================

// ── 1. Greedy Argmax (`llm_greedy_argmax_bf16`, `llm_greedy_argmax_f32`) ────

pub const node_llm_bf16_logits_loader: tree.KernelNode = tree.KernelNode.init(
    "llm_bf16_logits_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_LLM,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "logits", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "LlmBf16LogitsLoader",
        .cpp_header = LLM_CORE_HDR,
    },
    makeRef("llm_bf16_logits_loader"),
    ALL_BACKENDS,
    null,
    null,
);

pub const node_llm_f32_logits_loader: tree.KernelNode = tree.KernelNode.init(
    "llm_f32_logits_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_LLM,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "logits", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "LlmF32LogitsLoader",
        .cpp_header = LLM_CORE_HDR,
    },
    makeRef("llm_f32_logits_loader"),
    ALL_BACKENDS,
    null,
    null,
);

pub const node_llm_argmax_tee_store: tree.KernelNode = tree.KernelNode.init(
    "llm_argmax_tee_store",
    .{
        .role = .tee_store,
        .in_arity = 1,
        .out_arity = 2,
        .granularity = .element,
        .supported_tiles = &TILE_LLM,
        .type_pairs = &.{
            .{ .in = VT_I32, .out = VT_I32 },
            .{ .in = VT_F32, .out = VT_F32 },
        },
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "out_ids", .spec = .{ .buffer_wo = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "out_vals", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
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
        .block_k = 16,
        .cpp_symbol = "LlmArgmaxTeeStore",
        .cpp_header = LLM_CORE_HDR,
    },
    makeRef("llm_argmax_tee_store"),
    ALL_BACKENDS,
    null,
    null,
);

const ARGMAX_SMEM = [_]c.SmemArrayDecl{
    .{ .name = "tg_val", .elem_type = .f32, .count = 256 },
    .{ .name = "tg_idx", .elem_type = .u32, .count = 256 },
};

const ARGMAX_SCALARS = [_]c.OperandDecl{
    .{ .name = "batch_size", .spec = .scalar_u32, .required = true },
    .{ .name = "vocab_size", .spec = .scalar_u32, .required = true },
};

fn makeArgmaxGraph(
    comptime id: []const u8,
    comptime loader: *const tree.KernelNode,
    comptime in_vt: c.ValueType,
) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initWithIndex(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILE_LLM,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &ARGMAX_SCALARS,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 16,
                    .cpp_symbol = "LlmGreedyArgmaxCore",
                    .cpp_header = LLM_CORE_HDR,
                },
                ROOT_OPERAND_CONSTRAINTS,
                0,
                &ARGMAX_SMEM,
                .tg1_tid,
                .metal3_2,
                LLM_MAP_NO_INDEX,
                makeRef(id),
                ALL_BACKENDS,
                tree.MapIndexSlots.none,
                tree.MapIndexSlotContracts.default_contracts,
                .{ .in = loader, .store = &node_llm_argmax_tee_store },
                llmMapSlotContracts(
                    .row_segment,
                    &.{.{ .in = in_vt, .out = VT_F32 }},
                    .element,
                    &.{.{ .in = VT_F32, .out = VT_F32 }},
                ),
            ),
        },
    };
}

pub const graph_llm_greedy_argmax_bf16: tree.Graph = makeArgmaxGraph("llm_greedy_argmax_bf16", &node_llm_bf16_logits_loader, VT_BF16);
pub const graph_llm_greedy_argmax_f32: tree.Graph = makeArgmaxGraph("llm_greedy_argmax_f32", &node_llm_f32_logits_loader, VT_F32);

// ── 2. GDN Step (`llm_gdn_step_bf16`) ───────────────────────────────────────

pub const node_llm_gdn_inputs_loader: tree.KernelNode = tree.KernelNode.init(
    "llm_gdn_inputs_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_LLM,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "q_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "k_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "v_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "decay_in", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "beta_in", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "LlmGdnInputsLoader",
        .cpp_header = LLM_CORE_HDR,
    },
    makeRef("llm_gdn_inputs_loader"),
    ALL_BACKENDS,
    null,
    null,
);

pub const node_llm_gdn_tee_store: tree.KernelNode = tree.KernelNode.init(
    "llm_gdn_tee_store",
    .{
        .role = .tee_store,
        .in_arity = 1,
        .out_arity = 2,
        .granularity = .row_segment,
        .supported_tiles = &TILE_LLM,
        .type_pairs = &.{
            .{ .in = VT_F32, .out = VT_F32 },
            .{ .in = VT_F32, .out = VT_BF16 },
        },
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "state_io", .spec = .{ .buffer_rw = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "LlmGdnTeeStore",
        .cpp_header = LLM_CORE_HDR,
    },
    makeRef("llm_gdn_tee_store"),
    ALL_BACKENDS,
    null,
    null,
);

pub const graph_llm_gdn_step_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initWithIndex(
            "llm_gdn_step_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_LLM,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "batch_size", .spec = .scalar_u32, .required = true },
                    .{ .name = "num_heads", .spec = .scalar_u32, .required = true },
                    .{ .name = "dk_dim", .spec = .scalar_u32, .required = true },
                    .{ .name = "dv_dim", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 16,
                .cpp_symbol = "LlmGdnStepCore",
                .cpp_header = LLM_CORE_HDR,
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            &.{},
            .minimal,
            .metal3_2,
            LLM_MAP_NO_INDEX,
            makeRef("llm_gdn_step_bf16"),
            ALL_BACKENDS,
            tree.MapIndexSlots.none,
            tree.MapIndexSlotContracts.default_contracts,
            .{ .in = &node_llm_gdn_inputs_loader, .store = &node_llm_gdn_tee_store },
            llmMapSlotContracts(
                .row_segment,
                &.{.{ .in = VT_BF16, .out = VT_F32 }},
                .row_segment,
                &.{.{ .in = VT_F32, .out = VT_F32 }},
            ),
        ),
    },
};

// ── 3. Deterministic MoE Route Combine (`llm_combine_bf16`) ─────────────────

pub const node_llm_combine_route_loader: tree.KernelNode = tree.KernelNode.init(
    "llm_combine_route_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_LLM,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "weights_in", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "LlmCombineRouteLoader",
        .cpp_header = LLM_CORE_HDR,
    },
    makeRef("llm_combine_route_loader"),
    ALL_BACKENDS,
    null,
    null,
);

pub const node_llm_bf16_out_store: tree.KernelNode = tree.KernelNode.init(
    "llm_bf16_out_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_LLM,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "LlmBf16OutStore",
        .cpp_header = LLM_CORE_HDR,
    },
    makeRef("llm_bf16_out_store"),
    ALL_BACKENDS,
    null,
    null,
);

pub const graph_llm_combine_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initWithIndex(
            "llm_combine_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_LLM,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "tokens_dim", .spec = .scalar_u32, .required = true },
                    .{ .name = "routes_dim", .spec = .scalar_u32, .required = true },
                    .{ .name = "width_dim", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 16,
                .cpp_symbol = "LlmCombineCore",
                .cpp_header = LLM_CORE_HDR,
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            &.{},
            .grid_2d,
            .metal3_2,
            LLM_MAP_NO_INDEX,
            makeRef("llm_combine_bf16"),
            ALL_BACKENDS,
            tree.MapIndexSlots.none,
            tree.MapIndexSlotContracts.default_contracts,
            .{ .in = &node_llm_combine_route_loader, .store = &node_llm_bf16_out_store },
            llmMapSlotContracts(
                .row_segment,
                &.{.{ .in = VT_BF16, .out = VT_F32 }},
                .row_segment,
                &.{.{ .in = VT_F32, .out = VT_BF16 }},
            ),
        ),
    },
};

// ── 4. Paged KV Append & CoW Page Prefix Copy (`LlmPagedKvCopyCore`) ────────

pub const node_llm_slot_mapping_index: tree.KernelNode = tree.KernelNode.init(
    "llm_slot_mapping_index",
    .{
        .role = .index_map,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_LLM,
        .type_pairs = &.{.{ .in = VT_U32, .out = VT_I32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "slot_mapping", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
            .{ .name = "m_dim", .spec = .scalar_u32, .required = true },
            .{ .name = "total_slots", .spec = .scalar_u32, .required = true },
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
        .block_k = 16,
        .cpp_symbol = "LlmSlotMappingIndex",
        .cpp_header = LLM_CORE_HDR,
    },
    makeRef("llm_slot_mapping_index"),
    ALL_BACKENDS,
    null,
    null,
);

pub const node_llm_kv_pair_loader: tree.KernelNode = tree.KernelNode.init(
    "llm_kv_pair_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_LLM,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "k_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "v_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "LlmKvPairLoader",
        .cpp_header = LLM_CORE_HDR,
    },
    makeRef("llm_kv_pair_loader"),
    ALL_BACKENDS,
    null,
    null,
);

pub const node_llm_kv_cow_src_loader: tree.KernelNode = tree.KernelNode.init(
    "llm_kv_cow_src_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_LLM,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "src_page", .spec = .scalar_u32, .required = true },
            .{ .name = "dst_page", .spec = .scalar_u32, .required = true },
            .{ .name = "copy_tokens", .spec = .scalar_u32, .required = true },
            .{ .name = "page_size", .spec = .scalar_u32, .required = true },
            .{ .name = "num_pages", .spec = .scalar_u32, .required = true },
        },
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "LlmKvCowSrcLoader",
        .cpp_header = LLM_CORE_HDR,
    },
    makeRef("llm_kv_cow_src_loader"),
    ALL_BACKENDS,
    null,
    null,
);

pub const node_llm_kv_cache_pair_store: tree.KernelNode = tree.KernelNode.init(
    "llm_kv_cache_pair_store",
    .{
        .role = .tee_store,
        .in_arity = 1,
        .out_arity = 2,
        .granularity = .row_segment,
        .supported_tiles = &TILE_LLM,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "k_cache", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "v_cache", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "LlmKvCachePairStore",
        .cpp_header = LLM_CORE_HDR,
    },
    makeRef("llm_kv_cache_pair_store"),
    ALL_BACKENDS,
    null,
    null,
);

fn makePagedKvCopyGraph(
    comptime id: []const u8,
    comptime dst_idx: ?*const tree.KernelNode,
    comptime loader: *const tree.KernelNode,
) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initWithIndex(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILE_LLM,
                    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &.{
                        .{ .name = "hkv_dim", .spec = .scalar_u32, .required = true },
                        .{ .name = "head_dim", .spec = .scalar_u32, .required = true },
                    },
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 16,
                    .cpp_symbol = "LlmPagedKvCopyCore",
                    .cpp_header = LLM_CORE_HDR,
                },
                ROOT_OPERAND_CONSTRAINTS,
                0,
                &.{},
                .tg2_lane,
                .metal3_2,
                LLM_MAP_WITH_DST_INDEX,
                makeRef(id),
                ALL_BACKENDS,
                .{ .src_index = null, .dst_index = dst_idx },
                tree.MapIndexSlotContracts.default_contracts,
                .{ .in = loader, .store = &node_llm_kv_cache_pair_store },
                llmMapSlotContracts(
                    .row_segment,
                    &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                    .row_segment,
                    &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                ),
            ),
        },
    };
}

pub const graph_llm_paged_kv_append_bf16: tree.Graph = makePagedKvCopyGraph("llm_paged_kv_append_bf16", &node_llm_slot_mapping_index, &node_llm_kv_pair_loader);
pub const graph_llm_kv_cow_copy_bf16: tree.Graph = makePagedKvCopyGraph("llm_kv_cow_copy_bf16", null, &node_llm_kv_cow_src_loader);

// ============================================================================
// PART 2: Metal-Only Transcendental Graphs (`llm_transcendental_core.qkh.hpp`, `.qwen4` -> `.mlx_safe`)
// ============================================================================

// ── 5. Fused Gate+Up SwiGLU / GeGLU (`llm_fused_gate_up_bf16`) ──────────────

pub const node_llm_gate_up_split_loader: tree.KernelNode = tree.KernelNode.init(
    "llm_gate_up_split_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_LLM,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "gate_up", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "LlmGateUpSplitLoader",
        .cpp_header = LLM_TRANS_HDR,
    },
    makeRef("llm_gate_up_split_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_llm_native_bf16_out_store: tree.KernelNode = tree.KernelNode.init(
    "llm_native_bf16_out_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_LLM,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "LlmNativeBf16OutStore",
        .cpp_header = LLM_TRANS_HDR,
    },
    makeRef("llm_native_bf16_out_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_llm_fused_gate_up_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initWithIndex(
            "llm_fused_gate_up_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_LLM,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "m_dim", .spec = .scalar_u32, .required = true },
                    .{ .name = "inter_dim", .spec = .scalar_u32, .required = true },
                    .{ .name = "mode", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 16,
                .cpp_symbol = "LlmFusedGateUpCore",
                .cpp_header = LLM_TRANS_HDR,
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            &.{},
            .grid_2d,
            .metal3_2,
            LLM_MAP_NO_INDEX,
            makeRef("llm_fused_gate_up_bf16"),
            METAL_ONLY_BACKEND,
            tree.MapIndexSlots.none,
            tree.MapIndexSlotContracts.default_contracts,
            .{ .in = &node_llm_gate_up_split_loader, .store = &node_llm_native_bf16_out_store },
            llmMapSlotContracts(
                .row_segment,
                &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                .row_segment,
                &.{.{ .in = VT_BF16, .out = VT_BF16 }},
            ),
        ),
    },
};

// ── 6. Deterministic MoE Top-K Router (`llm_moe_route_topk_bf16`, `_out_bf16`) ─

pub const node_llm_moe_logits_bias_loader: tree.KernelNode = tree.KernelNode.init(
    "llm_moe_logits_bias_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_LLM,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "logits", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "bias", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "LlmMoeLogitsBiasLoader",
        .cpp_header = LLM_TRANS_HDR,
    },
    makeRef("llm_moe_logits_bias_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_llm_moe_route_f32_store: tree.KernelNode = tree.KernelNode.init(
    "llm_moe_route_f32_store",
    .{
        .role = .tee_store,
        .in_arity = 1,
        .out_arity = 2,
        .granularity = .row_segment,
        .supported_tiles = &TILE_LLM,
        .type_pairs = &.{
            .{ .in = VT_I32, .out = VT_I32 },
            .{ .in = VT_F32, .out = VT_F32 },
        },
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "out_ids", .spec = .{ .buffer_wo = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "out_weights", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "use_sigmoid", .spec = .scalar_u32, .required = true },
        },
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "LlmMoeRouteF32Store",
        .cpp_header = LLM_TRANS_HDR,
    },
    makeRef("llm_moe_route_f32_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_llm_moe_route_bf16_store: tree.KernelNode = tree.KernelNode.init(
    "llm_moe_route_bf16_store",
    .{
        .role = .tee_store,
        .in_arity = 1,
        .out_arity = 2,
        .granularity = .row_segment,
        .supported_tiles = &TILE_LLM,
        .type_pairs = &.{
            .{ .in = VT_I32, .out = VT_I32 },
            .{ .in = VT_F32, .out = VT_BF16 },
        },
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "out_ids", .spec = .{ .buffer_wo = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "out_weights", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "LlmMoeRouteBf16Store",
        .cpp_header = LLM_TRANS_HDR,
    },
    makeRef("llm_moe_route_bf16_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const MOE_ROUTE_SMEM = [_]c.SmemArrayDecl{
    .{ .name = "scratch", .elem_type = .f32, .count = 512 },
    .{ .name = "sel_ids", .elem_type = .i32, .count = 16 },
};

const MOE_ROUTE_SCALARS = [_]c.OperandDecl{
    .{ .name = "m_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "num_experts", .spec = .scalar_u32, .required = true },
    .{ .name = "top_k", .spec = .scalar_u32, .required = true },
    .{ .name = "has_bias", .spec = .scalar_u32, .required = true },
    .{ .name = "renorm", .spec = .scalar_u32, .required = true },
    .{ .name = "route_scale", .spec = .scalar_f32, .required = true },
};

fn makeMoeRouteGraph(
    comptime id: []const u8,
    comptime store_node: *const tree.KernelNode,
    comptime weight_vt: c.ValueType,
) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initWithIndex(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILE_LLM,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &MOE_ROUTE_SCALARS,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 16,
                    .cpp_symbol = "LlmMoeRouteTopKCore",
                    .cpp_header = LLM_TRANS_HDR,
                },
                ROOT_OPERAND_CONSTRAINTS,
                0,
                &MOE_ROUTE_SMEM,
                .minimal,
                .metal3_2,
                LLM_MAP_NO_INDEX,
                makeRef(id),
                METAL_ONLY_BACKEND,
                tree.MapIndexSlots.none,
                tree.MapIndexSlotContracts.default_contracts,
                .{ .in = &node_llm_moe_logits_bias_loader, .store = store_node },
                llmMapSlotContracts(
                    .row_segment,
                    &.{.{ .in = VT_BF16, .out = VT_F32 }},
                    .row_segment,
                    &.{.{ .in = VT_F32, .out = weight_vt }},
                ),
            ),
        },
    };
}

pub const graph_llm_moe_route_topk_bf16: tree.Graph = makeMoeRouteGraph("llm_moe_route_topk_bf16", &node_llm_moe_route_f32_store, VT_F32);
pub const graph_llm_moe_route_topk_bf16_out_bf16: tree.Graph = makeMoeRouteGraph("llm_moe_route_topk_bf16_out_bf16", &node_llm_moe_route_bf16_store, VT_BF16);

// ── 7. Fused QK-RMSNorm + RoPE + Paged KV Append (`llm_rope_paged_kv_bf16`) ─

pub const node_llm_rope_paged_kv_loader: tree.KernelNode = tree.KernelNode.init(
    "llm_rope_paged_kv_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_LLM,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "qkv", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "q_norm_w", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "k_norm_w", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "positions", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
            .{ .name = "slot_mapping", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        },
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "LlmRopePagedKvLoader",
        .cpp_header = LLM_TRANS_HDR,
    },
    makeRef("llm_rope_paged_kv_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_llm_rope_paged_kv_store: tree.KernelNode = tree.KernelNode.init(
    "llm_rope_paged_kv_store",
    .{
        .role = .tee_store,
        .in_arity = 1,
        .out_arity = 3,
        .granularity = .row_segment,
        .supported_tiles = &TILE_LLM,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "q_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "k_cache", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "v_cache", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "LlmRopePagedKvStore",
        .cpp_header = LLM_TRANS_HDR,
    },
    makeRef("llm_rope_paged_kv_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const ROPE_PAGED_KV_SMEM = [_]c.SmemArrayDecl{
    .{ .name = "buf", .elem_type = .f32, .count = MAX_HEAD_DIM },
};

pub const graph_llm_rope_paged_kv_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initWithIndex(
            "llm_rope_paged_kv_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_LLM,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "m_dim", .spec = .scalar_u32, .required = true },
                    .{ .name = "hq_dim", .spec = .scalar_u32, .required = true },
                    .{ .name = "hkv_dim", .spec = .scalar_u32, .required = true },
                    .{ .name = "head_dim", .spec = .scalar_u32, .required = true },
                    .{ .name = "rope_dims", .spec = .scalar_u32, .required = true },
                    .{ .name = "traditional", .spec = .scalar_u32, .required = true },
                    .{ .name = "has_qk_norm", .spec = .scalar_u32, .required = true },
                    .{ .name = "total_slots", .spec = .scalar_u32, .required = true },
                    .{ .name = "eps", .spec = .scalar_f32, .required = true },
                    .{ .name = "inv_freq_scale", .spec = .scalar_f32, .required = true },
                    .{ .name = "pos_scale", .spec = .scalar_f32, .required = true },
                    .{ .name = "inv_freq_scale_lo", .spec = .scalar_f32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 16,
                .cpp_symbol = "LlmRopePagedKvCore",
                .cpp_header = LLM_TRANS_HDR,
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            &ROPE_PAGED_KV_SMEM,
            .minimal,
            .metal3_2,
            LLM_MAP_NO_INDEX,
            makeRef("llm_rope_paged_kv_bf16"),
            METAL_ONLY_BACKEND,
            tree.MapIndexSlots.none,
            tree.MapIndexSlotContracts.default_contracts,
            .{ .in = &node_llm_rope_paged_kv_loader, .store = &node_llm_rope_paged_kv_store },
            llmMapSlotContracts(
                .row_segment,
                &.{.{ .in = VT_BF16, .out = VT_F32 }},
                .row_segment,
                &.{.{ .in = VT_F32, .out = VT_BF16 }},
            ),
        ),
    },
};

// ── 8. Per-Token Position RoPE (`llm_rope_positions_bf16`, `_f32`) ──────────

pub const node_llm_bf16_pos_rope_loader: tree.KernelNode = tree.KernelNode.init(
    "llm_bf16_pos_rope_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_LLM,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "positions", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        },
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "LlmBf16PosRopeLoader",
        .cpp_header = LLM_TRANS_HDR,
    },
    makeRef("llm_bf16_pos_rope_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_llm_bf16_pos_rope_store: tree.KernelNode = tree.KernelNode.init(
    "llm_bf16_pos_rope_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_LLM,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y_out", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "LlmBf16PosRopeStore",
        .cpp_header = LLM_TRANS_HDR,
    },
    makeRef("llm_bf16_pos_rope_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_llm_f32_pos_rope_loader: tree.KernelNode = tree.KernelNode.init(
    "llm_f32_pos_rope_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_LLM,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "positions", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        },
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "LlmF32PosRopeLoader",
        .cpp_header = LLM_TRANS_HDR,
    },
    makeRef("llm_f32_pos_rope_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_llm_f32_pos_rope_store: tree.KernelNode = tree.KernelNode.init(
    "llm_f32_pos_rope_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_LLM,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y_out", .spec = .{ .buffer_rw = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "LlmF32PosRopeStore",
        .cpp_header = LLM_TRANS_HDR,
    },
    makeRef("llm_f32_pos_rope_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const ROPE_POS_SCALARS = [_]c.OperandDecl{
    .{ .name = "batch_size", .spec = .scalar_u32, .required = true },
    .{ .name = "num_heads", .spec = .scalar_u32, .required = true },
    .{ .name = "seq_len", .spec = .scalar_u32, .required = true },
    .{ .name = "head_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "rope_dims", .spec = .scalar_u32, .required = true },
    .{ .name = "traditional", .spec = .scalar_u32, .required = true },
    .{ .name = "scale", .spec = .scalar_f32, .required = true },
    .{ .name = "inv_freq_scale", .spec = .scalar_f32, .required = true },
    .{ .name = "inv_freq_scale_lo", .spec = .scalar_f32, .required = true },
    .{ .name = "x_sb", .spec = .scalar_u32, .required = true },
    .{ .name = "x_sh", .spec = .scalar_u32, .required = true },
    .{ .name = "x_ss", .spec = .scalar_u32, .required = true },
    .{ .name = "o_sb", .spec = .scalar_u32, .required = true },
    .{ .name = "o_sh", .spec = .scalar_u32, .required = true },
    .{ .name = "o_ss", .spec = .scalar_u32, .required = true },
    .{ .name = "pos_sb", .spec = .scalar_u32, .required = true },
};

fn makeRopePositionsGraph(
    comptime id: []const u8,
    comptime loader: *const tree.KernelNode,
    comptime store: *const tree.KernelNode,
    comptime elem_vt: c.ValueType,
) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initWithIndex(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILE_LLM,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &ROPE_POS_SCALARS,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 16,
                    .cpp_symbol = "LlmRopePositionsCore",
                    .cpp_header = LLM_TRANS_HDR,
                },
                ROOT_OPERAND_CONSTRAINTS,
                0,
                &.{},
                .grid_3d,
                .metal3_2,
                LLM_MAP_NO_INDEX,
                makeRef(id),
                METAL_ONLY_BACKEND,
                tree.MapIndexSlots.none,
                tree.MapIndexSlotContracts.default_contracts,
                .{ .in = loader, .store = store },
                llmMapSlotContracts(
                    .row_segment,
                    &.{.{ .in = elem_vt, .out = VT_F32 }},
                    .row_segment,
                    &.{.{ .in = VT_F32, .out = elem_vt }},
                ),
            ),
        },
    };
}

pub const graph_llm_rope_positions_bf16: tree.Graph = makeRopePositionsGraph(
    "llm_rope_positions_bf16",
    &node_llm_bf16_pos_rope_loader,
    &node_llm_bf16_pos_rope_store,
    VT_BF16,
);

pub const graph_llm_rope_positions_f32: tree.Graph = makeRopePositionsGraph(
    "llm_rope_positions_f32",
    &node_llm_f32_pos_rope_loader,
    &node_llm_f32_pos_rope_store,
    VT_F32,
);

// ── 9. Shared Paged & Dense GQA FlashAttention (`LlmGqaFlashAttnCore`) ──────

pub const node_llm_paged_kv_attn_loader: tree.KernelNode = tree.KernelNode.init(
    "llm_paged_kv_attn_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_LLM,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "q_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "k_cache", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "v_cache", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "block_tables", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
            .{ .name = "seq_lens", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
            .{ .name = "page_size", .spec = .scalar_u32, .required = true },
            .{ .name = "max_pages", .spec = .scalar_u32, .required = true },
            .{ .name = "num_pages", .spec = .scalar_u32, .required = true },
        },
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "LlmPagedKvAttnLoader",
        .cpp_header = LLM_TRANS_HDR,
    },
    makeRef("llm_paged_kv_attn_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_llm_dense_kv_attn_loader: tree.KernelNode = tree.KernelNode.init(
    "llm_dense_kv_attn_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_LLM,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "q_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "k_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "v_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "sk_dim", .spec = .scalar_u32, .required = true },
            .{ .name = "causal_offset", .spec = .scalar_u32, .required = true },
            .{ .name = "k_sb", .spec = .scalar_u32, .required = true },
            .{ .name = "k_sh", .spec = .scalar_u32, .required = true },
            .{ .name = "k_ss", .spec = .scalar_u32, .required = true },
            .{ .name = "v_sb", .spec = .scalar_u32, .required = true },
            .{ .name = "v_sh", .spec = .scalar_u32, .required = true },
            .{ .name = "v_ss", .spec = .scalar_u32, .required = true },
        },
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "LlmDenseKvAttnLoader",
        .cpp_header = LLM_TRANS_HDR,
    },
    makeRef("llm_dense_kv_attn_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const GQA_ATTN_CORE_SCALARS = [_]c.OperandDecl{
    .{ .name = "batch_size", .spec = .scalar_u32, .required = true },
    .{ .name = "sq_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "hq_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "hkv_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "head_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "is_causal", .spec = .scalar_u32, .required = true },
    .{ .name = "window_size", .spec = .scalar_u32, .required = true },
    .{ .name = "scale", .spec = .scalar_f32, .required = true },
    .{ .name = "softcap", .spec = .scalar_f32, .required = true },
};

fn makeGqaAttnGraph(
    comptime id: []const u8,
    comptime loader: *const tree.KernelNode,
) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initWithIndex(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILE_LLM,
                    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = &GQA_ATTN_CORE_SCALARS,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 16,
                    .cpp_symbol = "LlmGqaFlashAttnCore",
                    .cpp_header = LLM_TRANS_HDR,
                },
                ROOT_OPERAND_CONSTRAINTS,
                0,
                &.{},
                .tg3_lane,
                .metal3_2,
                LLM_MAP_NO_INDEX,
                makeRef(id),
                METAL_ONLY_BACKEND,
                tree.MapIndexSlots.none,
                tree.MapIndexSlotContracts.default_contracts,
                .{ .in = loader, .store = &node_llm_native_bf16_out_store },
                llmMapSlotContracts(
                    .row_segment,
                    &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                    .row_segment,
                    &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                ),
            ),
        },
    };
}

pub const graph_llm_paged_gqa_attn_bf16: tree.Graph = makeGqaAttnGraph("llm_paged_gqa_attn_bf16", &node_llm_paged_kv_attn_loader);
pub const graph_llm_dense_gqa_attn_bf16: tree.Graph = makeGqaAttnGraph("llm_dense_gqa_attn_bf16", &node_llm_dense_kv_attn_loader);

// ── 10. Fused Add-Residual + RMSNorm (`llm_rmsnorm_residual_bf16`) ──────────

pub const node_llm_rms_res_input_loader: tree.KernelNode = tree.KernelNode.init(
    "llm_rms_res_input_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_LLM,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "residual_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "weight_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "LlmRmsResInputLoader",
        .cpp_header = LLM_TRANS_HDR,
    },
    makeRef("llm_rms_res_input_loader"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_llm_rms_res_tee_store: tree.KernelNode = tree.KernelNode.init(
    "llm_rms_res_tee_store",
    .{
        .role = .tee_store,
        .in_arity = 1,
        .out_arity = 2,
        .granularity = .row_segment,
        .supported_tiles = &TILE_LLM,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_out", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "normed", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "LlmRmsResTeeStore",
        .cpp_header = LLM_TRANS_HDR,
    },
    makeRef("llm_rms_res_tee_store"),
    METAL_ONLY_BACKEND,
    null,
    null,
);

const RMS_RES_SMEM = [_]c.SmemArrayDecl{
    .{ .name = "sg_sums", .elem_type = .f32, .count = 8 },
};

pub const graph_llm_rmsnorm_residual_bf16: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initWithIndex(
            "llm_rmsnorm_residual_bf16",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_LLM,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "m_dim", .spec = .scalar_u32, .required = true },
                    .{ .name = "hidden_dim", .spec = .scalar_u32, .required = true },
                    .{ .name = "eps", .spec = .scalar_f32, .required = true },
                    .{ .name = "has_weight", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 16,
                .cpp_symbol = "LlmRmsNormResidualCore",
                .cpp_header = LLM_TRANS_HDR,
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            &RMS_RES_SMEM,
            .minimal_tidx,
            .metal3_2,
            LLM_MAP_NO_INDEX,
            makeRef("llm_rmsnorm_residual_bf16"),
            METAL_ONLY_BACKEND,
            tree.MapIndexSlots.none,
            tree.MapIndexSlotContracts.default_contracts,
            .{ .in = &node_llm_rms_res_input_loader, .store = &node_llm_rms_res_tee_store },
            llmMapSlotContracts(
                .row_segment,
                &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                .row_segment,
                &.{.{ .in = VT_BF16, .out = VT_BF16 }},
            ),
        ),
    },
};

// ============================================================================
// AOT Matrices & HostParams Types (auto-collected via `fusion.gen_table`)
// ============================================================================

pub const meta_llm_greedy_argmax_bf16: fusion.gen_table.GraphMeta = .{ .group = .native_precise };
pub const meta_llm_greedy_argmax_f32: fusion.gen_table.GraphMeta = .{ .group = .native_precise };
pub const meta_llm_gdn_step_bf16: fusion.gen_table.GraphMeta = .{ .group = .native_precise };
pub const meta_llm_combine_bf16: fusion.gen_table.GraphMeta = .{ .group = .native_precise };
pub const meta_llm_paged_kv_append_bf16: fusion.gen_table.GraphMeta = .{ .group = .native_precise };
pub const meta_llm_kv_cow_copy_bf16: fusion.gen_table.GraphMeta = .{ .group = .native_precise };

const GROUP_DEFAULTS: fusion.gen_table.GroupDefaults = .{
    .group = .qwen4,
};

pub const DEVICE_SMOKE_GRAPHS = fusion.gen_table.collectDeviceGraphs(@This(), GROUP_DEFAULTS);
pub const PHASE1_AOT_MATRIX = fusion.gen_table.collectAotMatrix(@This(), GROUP_DEFAULTS);

pub fn graphGroup(comptime root_id: []const u8) c.KernelGroup {
    return fus_graphs.graphGroupIn(&DEVICE_SMOKE_GRAPHS, root_id);
}

comptime {
    fus_graphs.validateMatrices(&PHASE1_AOT_MATRIX, &DEVICE_SMOKE_GRAPHS);
}

pub const LlmArgmaxParams = params.HostParamsType(graph_llm_greedy_argmax_bf16.single);
pub const LlmGdnStepParams = params.HostParamsType(graph_llm_gdn_step_bf16.single);
pub const LlmCombineParams = params.HostParamsType(graph_llm_combine_bf16.single);
pub const LlmPagedAppendParams = params.HostParamsType(graph_llm_paged_kv_append_bf16.single);
pub const LlmKvCowCopyParams = params.HostParamsType(graph_llm_kv_cow_copy_bf16.single);
pub const LlmGateUpParams = params.HostParamsType(graph_llm_fused_gate_up_bf16.single);
pub const LlmMoeRouteF32Params = params.HostParamsType(graph_llm_moe_route_topk_bf16.single);
pub const LlmMoeRouteBf16Params = params.HostParamsType(graph_llm_moe_route_topk_bf16_out_bf16.single);
pub const LlmRopePagedKvParams = params.HostParamsType(graph_llm_rope_paged_kv_bf16.single);
pub const LlmRopePositionsParams = params.HostParamsType(graph_llm_rope_positions_bf16.single);
pub const LlmPagedGqaAttnParams = params.HostParamsType(graph_llm_paged_gqa_attn_bf16.single);
pub const LlmDenseGqaAttnParams = params.HostParamsType(graph_llm_dense_gqa_attn_bf16.single);
pub const LlmRmsNormResidualParams = params.HostParamsType(graph_llm_rmsnorm_residual_bf16.single);
