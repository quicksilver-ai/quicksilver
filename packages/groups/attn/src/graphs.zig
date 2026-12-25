// SPDX-License-Identifier: Apache-2.0
//! Composable KGDAG attention graphs & AOT build matrices (`packages/groups/attn/`).
//!
//! Single owner of all 29 attention KGDAG graphs across the mirrored `shared/`, `bf16/`, and `int8/`
//! sub-lanes (zero standalone Metal files remain):
//!   - Relocated PR-9b Qwen4 attention shims (`kit02`, `att17` — `.qwen4` -> `.mlx_safe`, byte-identical)
//!   - Shared split-KV / lane online-softmax merges (`lane_merge_d256`, `split_merge_d128`,
//!     `split_merge_d256`, `pml_split_merge_d256` — `.attn` -> `.mlx_safe`, Metal 3.2)
//!   - BF16 Dense NAX SDPA (`dk128_dv128_wn{1,2}`, `dk192_dv128_wn{1,2}`, `dk256_dv256_wn2` — `.attn_precise` -> `.precise`, Metal 4.0)
//!   - BF16 Split-KV Lane Attention (`partial_d256`, `tail_d256` — `.attn` -> `.mlx_safe`, Metal 4.0, `#488`, hoisted `qT`)
//!   - BF16 Packed-Page Affine KV Attention (`d128_b{4,8}`, `d256_b{4,8}` — `.attn` -> `.mlx_safe`, Metal 4.0, `#488`)
//!   - PR-10 BF16 Batched Sparse+Dense Block Attention (`b10_d256` `b_cap<=10`, `b5_strided_d256` —
//!     `.attn` -> `.mlx_safe`, Metal 3.2)
//!   - PR-11 256-Q8 NAX SDPA (`wm4_bq64`, `wm2_bq32` — `.attn` -> `.mlx_safe`, Metal 4.0)
//!   - PR-11 INT8 Block Quant & V-Prep (`q1_d128`, `k32_d128_mean`, `q64_d256`, `q32_d256`,
//!     `k32_d256_mean`, `vprep_d128` — `.attn` -> `.mlx_safe`, Metal 3.2)
//!   - PR-11 General Flash-INT8 D=128 (`bf16`, `f16` — `.attn` -> `.mlx_safe`, Metal 4.0)

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;
const fusion_graphs = fusion.graphs;

pub const AotMatrixEntry = fusion_graphs.AotMatrixEntry;

fn refNoop(_: *tree.CpuRefContext) anyerror!void {}

const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_F16: c.ValueType = .{ .dtype = .float16 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_I8: c.ValueType = .{ .dtype = .int8 };
const VT_I32: c.ValueType = .{ .dtype = .int32 };
const VT_U32: c.ValueType = .{ .dtype = .uint32 };

const ALL_DTYPES = [_]c.DType{ .float32, .float16, .bfloat16, .int8, .int32, .uint32 };
const ALL_QUANTS = [_]c.QuantFormat{ .bf16, .fp16 };

const ALL_VT: c.ValueTypeSet = .{
    .dtypes = &ALL_DTYPES,
    .quants = &ALL_QUANTS,
};

const ALL_ADDR: c.AddrSpaceSet = .{
    .device_global = true,
    .constant = true,
    .threadgroup = false,
};

const ALL_DOMAINS: c.IndexDomainSet = .{
    .element = true,
    .row = true,
    .col = true,
    .block = true,
    .group = true,
    .tile = true,
    .flat_param = true,
    .indexed_list = false,
    .mask = false,
    .stencil_state = true,
};

const ROOT_OPERAND_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS,
    .max_buffers = 30,
};

const ONE_TILE = [_]c.TileShape{.{ .m = 1, .n = 1, .k = 1 }};
const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };

const NO_CTX: c.ContextMask = c.ContextMask.empty;

const COL_CTX: c.ContextMask = .{
    .batch_idx = false,
    .head_idx = false,
    .row_idx = false,
    .col_idx = true,
    .k_idx = false,
    .group_idx = false,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = false,
};

const ALL_CTX: c.ContextMask = .{
    .batch_idx = true,
    .head_idx = true,
    .row_idx = true,
    .col_idx = true,
    .k_idx = true,
    .group_idx = true,
    .lane_idx = true,
    .warp_idx = true,
    .row_len = true,
};

fn metalOnly(comptime entry: []const u8, comptime source_file: []const u8) c.BackendImpls {
    return .{
        .metal = .{ .entry_symbol = entry, .source_file = source_file },
        .cuda = null,
        .hip = null,
        .rdna4_hsa = null,
    };
}

const NO_SCALARS = [_]c.OperandDecl{};

fn bufRo(comptime name: []const u8, comptime vt: c.ValueType) c.OperandDecl {
    return .{
        .name = name,
        .spec = .{ .buffer_ro = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .element } },
        .required = true,
    };
}

fn bufWo(comptime name: []const u8, comptime vt: c.ValueType) c.OperandDecl {
    return .{
        .name = name,
        .spec = .{ .buffer_wo = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .element } },
        .required = true,
    };
}

fn bufRw(comptime name: []const u8, comptime vt: c.ValueType) c.OperandDecl {
    return .{
        .name = name,
        .spec = .{ .buffer_rw = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .element } },
        .required = true,
    };
}

fn scalarI32(comptime name: []const u8) c.OperandDecl {
    return .{ .name = name, .spec = .scalar_i32, .required = true };
}

fn scalarU32(comptime name: []const u8) c.OperandDecl {
    return .{ .name = name, .spec = .scalar_u32, .required = true };
}

fn scalarF32(comptime name: []const u8) c.OperandDecl {
    return .{ .name = name, .spec = .scalar_f32, .required = true };
}

fn makeSlot(
    comptime pairs: []const c.TypePair,
    comptime max_bufs: u8,
) c.SlotContract {
    return .{
        .accepted_granularity = .element,
        .accepted_tiles = &ONE_TILE,
        .accepted_type_pairs = pairs,
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = ALL_CTX,
        .operand_constraints = .{
            .allowed_value_types = ALL_VT,
            .allowed_addr_spaces = ALL_ADDR,
            .allowed_index_domains = ALL_DOMAINS,
            .max_buffers = max_bufs,
        },
        .supports_load_before_prologue = true,
    };
}

fn makeHookNode(
    comptime id: []const u8,
    comptime role: c.NodeRole,
    comptime in_arity: u8,
    comptime tp: c.TypePair,
    comptime needs_ctx: c.ContextMask,
    comptime ops: []const c.OperandDecl,
    comptime cpp_symbol: []const u8,
    comptime cpp_header: []const u8,
    comptime pro: ?*const tree.KernelNode,
    comptime epi: ?*const tree.KernelNode,
) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = role,
            .in_arity = in_arity,
            .out_arity = 1,
            .granularity = .element,
            .supported_tiles = &ONE_TILE,
            .type_pairs = &.{tp},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = ops,
            .needs_context = needs_ctx,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 1,
            .cpp_symbol = cpp_symbol,
            .cpp_header = cpp_header,
        },
        refNoop,
        metalOnly(cpp_symbol, cpp_header),
        pro,
        epi,
    );
}

fn makeMapGraph(
    comptime id: []const u8,
    comptime core_sym: []const u8,
    comptime core_hdr: []const u8,
    comptime core_tp: c.TypePair,
    comptime core_ops: []const c.OperandDecl,
    comptime smem_bytes: u32,
    comptime metal_attrs: c.MetalAttrProfile,
    comptime metal_std: c.MetalStd,
    comptime loader: *const tree.KernelNode,
    comptime store: *const tree.KernelNode,
    comptime in_pairs: []const c.TypePair,
    comptime in_max_ops: u8,
    comptime store_pairs: []const c.TypePair,
    comptime store_max_ops: u8,
) tree.Graph {
    return .{
        .single = .{
            .map = .{
                .id = id,
                .contract = .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .element,
                    .supported_tiles = &ONE_TILE,
                    .type_pairs = &.{core_tp},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = core_ops,
                    .needs_context = NO_CTX,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 1,
                    .cpp_symbol = core_sym,
                    .cpp_header = core_hdr,
                },
                .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
                .smem_bytes = smem_bytes,
                .smem_decls = &.{},
                .metal_attrs = metal_attrs,
                .metal_std = metal_std,
                .cpu_ref = refNoop,
                .impls = metalOnly(core_sym, core_hdr),
                .consumed_slots = tree.MapConsumedSlots.standard,
                .index_slots = tree.MapIndexSlots.none,
                .index_slot_contracts = tree.MapIndexSlotContracts.default_contracts,
                .slots = .{ .in = loader, .store = store },
                .slot_contracts = .{
                    .in = makeSlot(in_pairs, in_max_ops),
                    .store = makeSlot(store_pairs, store_max_ops),
                },
            },
        },
    };
}

// ============================================================================
// 0. Shared NAX Tile & Score/Path Hook Nodes
// ============================================================================

pub const node_attn_nax_tile_prologue = makeHookNode(
    "attn_nax_tile_prologue",
    .source_loader,
    0,
    .{ .in = VT_BF16, .out = VT_BF16 },
    NO_CTX,
    &NO_SCALARS,
    "AttnNaxTilePrologue",
    "attn/shared/attn_tiles.qkh.hpp",
    null,
    null,
);

pub const node_attn_nax_tile_i8_prologue = makeHookNode(
    "attn_nax_tile_i8_prologue",
    .source_loader,
    0,
    .{ .in = VT_I8, .out = VT_I8 },
    NO_CTX,
    &NO_SCALARS,
    "AttnNaxTileI8Prologue",
    "attn/shared/attn_tiles.qkh.hpp",
    null,
    null,
);

pub const node_attn_causal_window_score_hook = makeHookNode(
    "attn_causal_window_score_hook",
    .hook_epilogue,
    1,
    .{ .in = VT_BF16, .out = VT_BF16 },
    NO_CTX,
    &NO_SCALARS,
    "CausalWindowScoreHook",
    "attn/shared/attn_score_hooks.qkh.hpp",
    null,
    null,
);

pub const node_attn_causal_window_score_i8_hook = makeHookNode(
    "attn_causal_window_score_i8_hook",
    .hook_epilogue,
    1,
    .{ .in = VT_I8, .out = VT_I8 },
    NO_CTX,
    &NO_SCALARS,
    "CausalWindowScoreI8Hook",
    "attn/shared/attn_score_hooks.qkh.hpp",
    null,
    null,
);

pub const node_attn_tree_path_resolver_hook = makeHookNode(
    "attn_tree_path_resolver_hook",
    .hook_epilogue,
    1,
    .{ .in = VT_BF16, .out = VT_BF16 },
    NO_CTX,
    &NO_SCALARS,
    "TreePathResolverHook",
    "attn/shared/attn_score_hooks.qkh.hpp",
    null,
    null,
);

// ============================================================================
// 1. Relocated PR-9b Qwen4 Shims (`kit02`, `att17` — byte-identical generated Metal)
// ============================================================================

const node_kit02_loader = makeHookNode(
    "kit02_kv_pair_loader_d256",
    .source_loader,
    0,
    .{ .in = VT_BF16, .out = VT_BF16 },
    COL_CTX,
    &.{ bufRo("k_new", VT_BF16), bufRo("v_new", VT_BF16) },
    "KvPairAppendLoaderD256",
    "attn/shared/pr2_kv_append_core.qkh.hpp",
    null,
    null,
);

const node_kit02_store = makeHookNode(
    "kit02_kv_pair_store_d256",
    .hook_epilogue,
    1,
    .{ .in = VT_BF16, .out = VT_BF16 },
    COL_CTX,
    &.{ bufRw("k_cache", VT_BF16), bufRw("v_cache", VT_BF16) },
    "KvPairAppendStoreD256",
    "attn/shared/pr2_kv_append_core.qkh.hpp",
    null,
    null,
);

pub const graph_qwen4_kit02_kv_pair_append_d256: tree.Graph = makeMapGraph(
    "qwen4_kit02_kv_pair_append_d256",
    "KvPairAppendCore",
    "attn/shared/pr2_kv_append_core.qkh.hpp",
    .{ .in = VT_BF16, .out = VT_BF16 },
    &.{ scalarU32("bh_cnt"), scalarU32("new_len"), scalarU32("cap"), scalarU32("seq_off") },
    0,
    .full,
    .metal3_2,
    &node_kit02_loader,
    &node_kit02_store,
    &.{.{ .in = VT_BF16, .out = VT_BF16 }},
    4,
    &.{.{ .in = VT_BF16, .out = VT_BF16 }},
    4,
);

const ATT17_IN_OPS = [_]c.OperandDecl{
    bufRo("raw_k_all", VT_BF16),
    .{ .name = "meta", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
    bufRo("tail0", VT_BF16),  bufRo("tail1", VT_BF16),  bufRo("tail2", VT_BF16),  bufRo("tail3", VT_BF16),
    bufRo("tail4", VT_BF16),  bufRo("tail5", VT_BF16),  bufRo("tail6", VT_BF16),  bufRo("tail7", VT_BF16),
    bufRo("tail8", VT_BF16),  bufRo("tail9", VT_BF16),  bufRo("tail10", VT_BF16), bufRo("tail11", VT_BF16),
    bufRo("tail12", VT_BF16), bufRo("tail13", VT_BF16), bufRo("tail14", VT_BF16), bufRo("tail15", VT_BF16),
    bufRo("tail16", VT_BF16), bufRo("tail17", VT_BF16), bufRo("tail18", VT_BF16), bufRo("tail19", VT_BF16),
    bufRo("tail20", VT_BF16), bufRo("tail21", VT_BF16), bufRo("tail22", VT_BF16), bufRo("tail23", VT_BF16),
};
const ATT17_OUT_OPS = [_]c.OperandDecl{
    bufWo("full_k_out", VT_BF16),
    bufWo("new_tails_out", VT_BF16),
};
const node_att17_loader = makeHookNode(
    "att17_tail_commit_loader",
    .source_loader,
    0,
    .{ .in = VT_BF16, .out = VT_BF16 },
    COL_CTX,
    &ATT17_IN_OPS,
    "TailCommitBatchLoader",
    "attn/shared/pr3b_qsa_tail_commit_core.qkh.hpp",
    null,
    null,
);
const node_att17_store = makeHookNode(
    "att17_tail_commit_store",
    .hook_epilogue,
    1,
    .{ .in = VT_BF16, .out = VT_BF16 },
    COL_CTX,
    &ATT17_OUT_OPS,
    "TailCommitBatchStore",
    "attn/shared/pr3b_qsa_tail_commit_core.qkh.hpp",
    null,
    null,
);
pub const graph_qwen4_att17_qsa_tail_commit_batch_d128_r4: tree.Graph = makeMapGraph(
    "qwen4_att17_qsa_tail_commit_batch_d128_r4",
    "TailCommitBatchCore",
    "attn/shared/pr3b_qsa_tail_commit_core.qkh.hpp",
    .{ .in = VT_BF16, .out = VT_BF16 },
    &NO_SCALARS,
    0,
    .minimal,
    .metal3_2,
    &node_att17_loader,
    &node_att17_store,
    &.{.{ .in = VT_BF16, .out = VT_BF16 }},
    26,
    &.{.{ .in = VT_BF16, .out = VT_BF16 }},
    2,
);

// ============================================================================
// 2. Shared Online-Softmax Merge Graphs (`attn_merge_core.qkh.hpp`, 0 B SMEM)
// ============================================================================

const MERGE_HDR = "attn/shared/attn_merge_core.qkh.hpp";

const node_attn_merge_bf16_store = makeHookNode(
    "attn_merge_bf16_store",
    .hook_epilogue,
    1,
    .{ .in = VT_F32, .out = VT_BF16 },
    COL_CTX,
    &.{bufWo("out", VT_BF16)},
    "AttnMergeBf16Store",
    MERGE_HDR,
    null,
    null,
);

const node_attn_lane_merge_d256_loader = makeHookNode(
    "attn_lane_merge_d256_loader",
    .source_loader,
    0,
    .{ .in = VT_F32, .out = VT_F32 },
    COL_CTX,
    &.{
        bufRo("poa", VT_F32), bufRo("pma", VT_F32), bufRo("pla", VT_F32),
        bufRo("pob", VT_F32), bufRo("pmb", VT_F32), bufRo("plb", VT_F32),
    },
    "AttnLaneMergeD256Loader",
    MERGE_HDR,
    null,
    null,
);

pub const graph_attn_lane_merge_d256_bf16: tree.Graph = makeMapGraph(
    "attn_lane_merge_d256_bf16",
    "AttnLaneMergeCore",
    MERGE_HDR,
    .{ .in = VT_F32, .out = VT_F32 },
    &.{
        scalarI32("gqa"), scalarI32("ck"),  scalarI32("pt"),  scalarI32("w"),
        scalarI32("ncb"), scalarI32("ca"),  scalarI32("rpa"), scalarI32("hkv"),
    },
    0,
    .minimal,
    .metal3_2,
    &node_attn_lane_merge_d256_loader,
    &node_attn_merge_bf16_store,
    &.{.{ .in = VT_F32, .out = VT_F32 }},
    8,
    &.{.{ .in = VT_F32, .out = VT_BF16 }},
    2,
);

fn makeSplitMergeLoader(comptime id: []const u8, comptime sym: []const u8) tree.KernelNode {
    return makeHookNode(
        id,
        .source_loader,
        0,
        .{ .in = VT_F32, .out = VT_F32 },
        COL_CTX,
        &.{ bufRo("po", VT_F32), bufRo("pm", VT_F32), bufRo("pl", VT_F32) },
        sym,
        MERGE_HDR,
        null,
        null,
    );
}

const node_attn_split_merge_d128_loader = makeSplitMergeLoader("attn_split_merge_d128_loader", "AttnSplitMergeD128Loader");
const node_attn_split_merge_d256_loader = makeSplitMergeLoader("attn_split_merge_d256_loader", "AttnSplitMergeD256Loader");

const SPLIT_MERGE_SCALARS = [_]c.OperandDecl{
    scalarI32("hkv"), scalarI32("m_pad"), scalarI32("gqa"),
    scalarI32("tq"),  scalarI32("nsplit"), scalarI32("head_dim"),
};

pub const graph_attn_split_merge_d128_bf16: tree.Graph = makeMapGraph(
    "attn_split_merge_d128_bf16",
    "AttnSplitMergeCore",
    MERGE_HDR,
    .{ .in = VT_F32, .out = VT_F32 },
    &SPLIT_MERGE_SCALARS,
    0,
    .minimal,
    .metal3_2,
    &node_attn_split_merge_d128_loader,
    &node_attn_merge_bf16_store,
    &.{.{ .in = VT_F32, .out = VT_F32 }},
    4,
    &.{.{ .in = VT_F32, .out = VT_BF16 }},
    2,
);

pub const graph_attn_split_merge_d256_bf16: tree.Graph = makeMapGraph(
    "attn_split_merge_d256_bf16",
    "AttnSplitMergeCore",
    MERGE_HDR,
    .{ .in = VT_F32, .out = VT_F32 },
    &SPLIT_MERGE_SCALARS,
    0,
    .minimal,
    .metal3_2,
    &node_attn_split_merge_d256_loader,
    &node_attn_merge_bf16_store,
    &.{.{ .in = VT_F32, .out = VT_F32 }},
    4,
    &.{.{ .in = VT_F32, .out = VT_BF16 }},
    2,
);

const node_attn_pml_split_merge_d256_loader = makeHookNode(
    "attn_pml_split_merge_d256_loader",
    .source_loader,
    0,
    .{ .in = VT_F32, .out = VT_F32 },
    COL_CTX,
    &.{ bufRo("pacc", VT_F32), bufRo("pml", VT_F32) },
    "AttnPmlSplitMergeD256Loader",
    MERGE_HDR,
    null,
    null,
);

pub const graph_attn_pml_split_merge_d256_bf16: tree.Graph = makeMapGraph(
    "attn_pml_split_merge_d256_bf16",
    "AttnSplitMergeCore",
    MERGE_HDR,
    .{ .in = VT_F32, .out = VT_F32 },
    &.{ scalarI32("h_total"), scalarI32("m_chunk"), scalarI32("nsplit") },
    0,
    .minimal,
    .metal3_2,
    &node_attn_pml_split_merge_d256_loader,
    &node_attn_merge_bf16_store,
    &.{.{ .in = VT_F32, .out = VT_F32 }},
    4,
    &.{.{ .in = VT_F32, .out = VT_BF16 }},
    2,
);

// ============================================================================
// 3. BF16 Dense NAX SDPA Graphs (`attn_dense_nax_bf16_core.qkh.hpp`, Metal 4.0)
// ============================================================================

const DENSE_BF16_HDR = "attn/bf16/attn_dense_nax_bf16_core.qkh.hpp";

const DENSE_BF16_IN_OPS = [_]c.OperandDecl{
    bufRo("q", VT_BF16),
    bufRo("k", VT_BF16),
    bufRo("v", VT_BF16),
    bufRo("sinks", VT_BF16),
    bufRo("state_in", VT_F32),
};

const DENSE_BF16_OUT_OPS = [_]c.OperandDecl{
    bufWo("out", VT_BF16),
    .{ .name = "state_out", .spec = .{ .buffer_rw = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .stencil_state } }, .required = true },
};

const DENSE_BF16_SCALARS = [_]c.OperandDecl{
    scalarI32("B"),          scalarI32("H"),          scalarI32("DK"),        scalarI32("DV"),
    scalarI32("qL"),         scalarI32("kL"),         scalarI32("gqa_factor"), scalarF32("scale"),
    scalarI32("NQ"),         scalarI32("NK"),         scalarI32("NQ_aligned"), scalarI32("NK_aligned"),
    scalarI32("qL_rem"),     scalarI32("kL_rem"),     scalarI32("qL_off"),    scalarI32("kb_begin"),
    scalarI32("kb_end"),     scalarI32("window"),     scalarU32("flags"),
    scalarU32("q_str0_lo"),  scalarU32("q_str0_hi"),  scalarU32("q_str1_lo"), scalarU32("q_str1_hi"),
    scalarU32("q_str2_lo"),  scalarU32("q_str2_hi"),
    scalarU32("k_str0_lo"),  scalarU32("k_str0_hi"),  scalarU32("k_str1_lo"), scalarU32("k_str1_hi"),
    scalarU32("k_str2_lo"),  scalarU32("k_str2_hi"),
    scalarU32("v_str0_lo"),  scalarU32("v_str0_hi"),  scalarU32("v_str1_lo"), scalarU32("v_str1_hi"),
    scalarU32("v_str2_lo"),  scalarU32("v_str2_hi"),
    scalarU32("o_str0_lo"),  scalarU32("o_str0_hi"),  scalarU32("o_str1_lo"), scalarU32("o_str1_hi"),
    scalarU32("o_str2_lo"),  scalarU32("o_str2_hi"),
};

const node_attn_dense_nax_bf16_store = makeHookNode(
    "attn_dense_nax_bf16_store",
    .hook_epilogue,
    1,
    .{ .in = VT_F32, .out = VT_BF16 },
    COL_CTX,
    &DENSE_BF16_OUT_OPS,
    "AttnDenseNaxBf16Store",
    DENSE_BF16_HDR,
    null,
    null,
);

fn makeDenseNaxBf16Loader(comptime id: []const u8, comptime sym: []const u8) tree.KernelNode {
    return makeHookNode(
        id,
        .hook_prologue,
        1,
        .{ .in = VT_BF16, .out = VT_BF16 },
        COL_CTX,
        &DENSE_BF16_IN_OPS,
        sym,
        DENSE_BF16_HDR,
        &node_attn_nax_tile_prologue,
        &node_attn_causal_window_score_hook,
    );
}

const node_dense_dk128_dv128_wn1_loader = makeDenseNaxBf16Loader("attn_dense_dk128_dv128_wn1_loader", "AttnDenseNaxBf16Dk128Dv128Wn1Loader");
const node_dense_dk128_dv128_wn2_loader = makeDenseNaxBf16Loader("attn_dense_dk128_dv128_wn2_loader", "AttnDenseNaxBf16Dk128Dv128Wn2Loader");
const node_dense_dk192_dv128_wn1_loader = makeDenseNaxBf16Loader("attn_dense_dk192_dv128_wn1_loader", "AttnDenseNaxBf16Dk192Dv128Wn1Loader");
const node_dense_dk192_dv128_wn2_loader = makeDenseNaxBf16Loader("attn_dense_dk192_dv128_wn2_loader", "AttnDenseNaxBf16Dk192Dv128Wn2Loader");
const node_dense_dk256_dv256_wn2_loader = makeDenseNaxBf16Loader("attn_dense_dk256_dv256_wn2_loader", "AttnDenseNaxBf16Dk256Dv256Wn2Loader");

fn makeDenseNaxBf16Graph(comptime id: []const u8, comptime loader: *const tree.KernelNode, comptime smem_bytes: u32, comptime metal_attrs: c.MetalAttrProfile) tree.Graph {
    return makeMapGraph(
        id,
        "AttnDenseNaxBf16Core",
        DENSE_BF16_HDR,
        .{ .in = VT_BF16, .out = VT_F32 },
        &DENSE_BF16_SCALARS,
        smem_bytes,
        metal_attrs,
        .metal4_0,
        loader,
        &node_attn_dense_nax_bf16_store,
        &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        8,
        &.{.{ .in = VT_F32, .out = VT_BF16 }},
        4,
    );
}

pub const graph_attn_dense_nax_bf16_dk128_dv128_wn1 = makeDenseNaxBf16Graph("attn_dense_nax_bf16_dk128_dv128_wn1", &node_dense_dk128_dv128_wn1_loader, 0, .minimal);
pub const graph_attn_dense_nax_bf16_dk128_dv128_wn2 = makeDenseNaxBf16Graph("attn_dense_nax_bf16_dk128_dv128_wn2", &node_dense_dk128_dv128_wn2_loader, 8192, .minimal);
pub const graph_attn_dense_nax_bf16_dk192_dv128_wn1 = makeDenseNaxBf16Graph("attn_dense_nax_bf16_dk192_dv128_wn1", &node_dense_dk192_dv128_wn1_loader, 0, .minimal);
pub const graph_attn_dense_nax_bf16_dk192_dv128_wn2 = makeDenseNaxBf16Graph("attn_dense_nax_bf16_dk192_dv128_wn2", &node_dense_dk192_dv128_wn2_loader, 8192, .minimal_u16);
pub const graph_attn_dense_nax_bf16_dk256_dv256_wn2 = makeDenseNaxBf16Graph("attn_dense_nax_bf16_dk256_dv256_wn2", &node_dense_dk256_dv256_wn2_loader, 8192, .minimal_u16);

// ============================================================================
// 4. BF16 Split-KV Lane Attention Graphs (`attn_lane_bf16_core.qkh.hpp`, Metal 4.0)
// ============================================================================

const LANE_HDR = "attn/bf16/attn_lane_bf16_core.qkh.hpp";

const node_attn_lane_partial_loader = makeHookNode(
    "attn_lane_partial_loader_d256",
    .hook_prologue,
    1,
    .{ .in = VT_BF16, .out = VT_BF16 },
    COL_CTX,
    &.{ bufRo("q", VT_BF16), bufRo("k", VT_BF16), bufRo("v", VT_BF16) },
    "AttnLanePartialLoaderD256",
    LANE_HDR,
    &node_attn_nax_tile_prologue,
    null,
);

const node_attn_lane_tail_loader = makeHookNode(
    "attn_lane_tail_loader_d256",
    .hook_prologue,
    1,
    .{ .in = VT_BF16, .out = VT_BF16 },
    COL_CTX,
    &.{
        bufRo("q", VT_BF16),     bufRo("k", VT_BF16),   bufRo("v", VT_BF16),
        bufRo("paths", VT_I32),  bufRo("depths", VT_I32),
        bufRo("poa", VT_F32),    bufRo("pma", VT_F32),  bufRo("pla", VT_F32),
    },
    "AttnLaneTailLoaderD256",
    LANE_HDR,
    &node_attn_nax_tile_prologue,
    &node_attn_tree_path_resolver_hook,
);

const node_attn_lane_partial_store = makeHookNode(
    "attn_lane_partial_store",
    .hook_epilogue,
    1,
    .{ .in = VT_F32, .out = VT_F32 },
    NO_CTX,
    &.{ bufWo("po", VT_F32), bufWo("pm", VT_F32), bufWo("pl", VT_F32) },
    "AttnLanePartialStore",
    LANE_HDR,
    null,
    null,
);

pub const graph_attn_lane_partial_d256_bf16: tree.Graph = makeMapGraph(
    "attn_lane_partial_d256_bf16",
    "AttnLanePartialBf16Core",
    LANE_HDR,
    .{ .in = VT_BF16, .out = VT_F32 },
    &.{
        scalarI32("L"),       scalarI32("nch"),     scalarI32("nq"),      scalarI32("sga"),
        scalarI32("gqa"),     scalarI32("sg"),      scalarF32("scale"),
        scalarU32("k_sh_lo"), scalarU32("k_sh_hi"), scalarU32("k_ss_lo"), scalarU32("k_ss_hi"),
        scalarU32("v_sh_lo"), scalarU32("v_sh_hi"), scalarU32("v_ss_lo"), scalarU32("v_ss_hi"),
    },
    0,
    .minimal_u16,
    .metal4_0,
    &node_attn_lane_partial_loader,
    &node_attn_lane_partial_store,
    &.{.{ .in = VT_BF16, .out = VT_BF16 }},
    4,
    &.{.{ .in = VT_F32, .out = VT_F32 }},
    4,
);

pub const graph_attn_lane_tail_d256_bf16: tree.Graph = makeMapGraph(
    "attn_lane_tail_d256_bf16",
    "AttnLaneTailBf16Core",
    LANE_HDR,
    .{ .in = VT_BF16, .out = VT_F32 },
    &.{
        scalarI32("P"),       scalarI32("PT"),      scalarI32("W"),       scalarI32("ncb"),
        scalarI32("ca"),      scalarI32("rpa"),     scalarI32("gqa"),     scalarI32("maxd"),
        scalarI32("tsg"),     scalarF32("scale"),
        scalarU32("k_sh_lo"), scalarU32("k_sh_hi"), scalarU32("k_ss_lo"), scalarU32("k_ss_hi"),
        scalarU32("v_sh_lo"), scalarU32("v_sh_hi"), scalarU32("v_ss_lo"), scalarU32("v_ss_hi"),
    },
    10240,
    .minimal_tidx,
    .metal4_0,
    &node_attn_lane_tail_loader,
    &node_attn_lane_partial_store,
    &.{.{ .in = VT_BF16, .out = VT_BF16 }},
    10,
    &.{.{ .in = VT_F32, .out = VT_F32 }},
    4,
);

// ============================================================================
// 5. BF16 Packed-Page Affine KV Attention (`attn_qkv_packed_bf16_core.qkh.hpp`, Metal 4.0)
// ============================================================================

const QKV_HDR = "attn/bf16/attn_qkv_packed_bf16_core.qkh.hpp";

const QKV_IN_OPS = [_]c.OperandDecl{
    bufRo("q", VT_BF16),
    bufRo("kq", VT_U32), bufRo("ksc", VT_BF16), bufRo("kbi", VT_BF16),
    bufRo("vq", VT_U32), bufRo("vsc", VT_BF16), bufRo("vbi", VT_BF16),
};

const QKV_SCALARS = [_]c.OperandDecl{
    scalarI32("hkv"),      scalarI32("gqa"),      scalarI32("tq"),       scalarI32("tk"),
    scalarI32("nsplit"),   scalarF32("scale"),
    scalarU32("kq_sh_lo"), scalarU32("kq_sh_hi"), scalarU32("kq_ss_lo"), scalarU32("kq_ss_hi"),
    scalarU32("ks_sh_lo"), scalarU32("ks_sh_hi"), scalarU32("ks_ss_lo"), scalarU32("ks_ss_hi"),
    scalarU32("vq_sh_lo"), scalarU32("vq_sh_hi"), scalarU32("vq_ss_lo"), scalarU32("vq_ss_hi"),
    scalarU32("vs_sh_lo"), scalarU32("vs_sh_hi"), scalarU32("vs_ss_lo"), scalarU32("vs_ss_hi"),
};

const node_attn_qkv_packed_store = makeHookNode(
    "attn_qkv_packed_partial_store",
    .hook_epilogue,
    1,
    .{ .in = VT_F32, .out = VT_F32 },
    NO_CTX,
    &.{ bufWo("o_out", VT_F32), bufWo("m_out", VT_F32), bufWo("l_out", VT_F32) },
    "AttnQkvPackedPartialStore",
    QKV_HDR,
    null,
    null,
);

fn makeQkvPackedLoader(comptime id: []const u8, comptime sym: []const u8) tree.KernelNode {
    return makeHookNode(
        id,
        .hook_prologue,
        1,
        .{ .in = VT_BF16, .out = VT_BF16 },
        COL_CTX,
        &QKV_IN_OPS,
        sym,
        QKV_HDR,
        &node_attn_nax_tile_prologue,
        null,
    );
}

const node_qkv_d128_b4_loader = makeQkvPackedLoader("attn_qkv_d128_b4_loader", "AttnQkvPackedD128B4G64Loader");
const node_qkv_d128_b8_loader = makeQkvPackedLoader("attn_qkv_d128_b8_loader", "AttnQkvPackedD128B8G64Loader");
const node_qkv_d256_b4_loader = makeQkvPackedLoader("attn_qkv_d256_b4_loader", "AttnQkvPackedD256B4G64Loader");
const node_qkv_d256_b8_loader = makeQkvPackedLoader("attn_qkv_d256_b8_loader", "AttnQkvPackedD256B8G64Loader");

fn makeQkvPackedGraph(comptime id: []const u8, comptime loader: *const tree.KernelNode, comptime smem_bytes: u32) tree.Graph {
    return makeMapGraph(
        id,
        "AttnQkvPackedBf16Core",
        QKV_HDR,
        .{ .in = VT_BF16, .out = VT_F32 },
        &QKV_SCALARS,
        smem_bytes,
        .minimal_tidx,
        .metal4_0,
        loader,
        &node_attn_qkv_packed_store,
        &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        8,
        &.{.{ .in = VT_F32, .out = VT_F32 }},
        4,
    );
}

pub const graph_attn_qkv_packed_d128_b4_g64_bf16 = makeQkvPackedGraph("attn_qkv_packed_d128_b4_g64_bf16", &node_qkv_d128_b4_loader, 12480);
pub const graph_attn_qkv_packed_d128_b8_g64_bf16 = makeQkvPackedGraph("attn_qkv_packed_d128_b8_g64_bf16", &node_qkv_d128_b8_loader, 12480);
pub const graph_attn_qkv_packed_d256_b4_g64_bf16 = makeQkvPackedGraph("attn_qkv_packed_d256_b4_g64_bf16", &node_qkv_d256_b4_loader, 10432);
pub const graph_attn_qkv_packed_d256_b8_g64_bf16 = makeQkvPackedGraph("attn_qkv_packed_d256_b8_g64_bf16", &node_qkv_d256_b8_loader, 10432);

// ============================================================================
// 6. PR-10 BF16 Batched Sparse+Dense Block Attention (`b_cap <= 10`, Metal 3.2)
// ============================================================================

const SPARSE_HDR = "attn/bf16/attn_sparse_block_batch_bf16_core.qkh.hpp";

const SPARSE_B10_IN_OPS = [_]c.OperandDecl{
    bufRo("qb", VT_BF16),  bufRo("nkb", VT_BF16), bufRo("nvb", VT_BF16),
    bufRo("blkb", VT_I32), bufRo("metab", VT_I32),
    bufRo("tk0", VT_BF16), bufRo("tk1", VT_BF16), bufRo("tk2", VT_BF16), bufRo("tk3", VT_BF16), bufRo("tk4", VT_BF16),
    bufRo("tk5", VT_BF16), bufRo("tk6", VT_BF16), bufRo("tk7", VT_BF16), bufRo("tk8", VT_BF16), bufRo("tk9", VT_BF16),
    bufRo("tv0", VT_BF16), bufRo("tv1", VT_BF16), bufRo("tv2", VT_BF16), bufRo("tv3", VT_BF16), bufRo("tv4", VT_BF16),
    bufRo("tv5", VT_BF16), bufRo("tv6", VT_BF16), bufRo("tv7", VT_BF16), bufRo("tv8", VT_BF16), bufRo("tv9", VT_BF16),
};

const SPARSE_B5_IN_OPS = [_]c.OperandDecl{
    bufRo("qb", VT_BF16),  bufRo("nkb", VT_BF16), bufRo("nvb", VT_BF16),
    bufRo("blkb", VT_I32), bufRo("ancb", VT_U32), bufRo("metab", VT_I32),
    bufRo("hk0", VT_BF16), bufRo("hk1", VT_BF16), bufRo("hk2", VT_BF16), bufRo("hk3", VT_BF16), bufRo("hk4", VT_BF16),
    bufRo("hv0", VT_BF16), bufRo("hv1", VT_BF16), bufRo("hv2", VT_BF16), bufRo("hv3", VT_BF16), bufRo("hv4", VT_BF16),
};

const node_sparse_b10_loader = makeHookNode(
    "attn_sparse_block_b10_loader",
    .source_loader,
    0,
    .{ .in = VT_BF16, .out = VT_BF16 },
    COL_CTX,
    &SPARSE_B10_IN_OPS,
    "AttnSparseBlockB10Loader",
    SPARSE_HDR,
    null,
    null,
);

const node_sparse_b5_loader = makeHookNode(
    "attn_sparse_block_b5_strided_loader",
    .source_loader,
    0,
    .{ .in = VT_BF16, .out = VT_BF16 },
    COL_CTX,
    &SPARSE_B5_IN_OPS,
    "AttnSparseBlockB5StridedLoader",
    SPARSE_HDR,
    null,
    null,
);

const node_sparse_pml_store = makeHookNode(
    "attn_sparse_block_pml_store",
    .hook_epilogue,
    1,
    .{ .in = VT_F32, .out = VT_F32 },
    NO_CTX,
    &.{ bufWo("pacc", VT_F32), bufWo("pml", VT_F32) },
    "AttnSparseBlockPmlStore",
    SPARSE_HDR,
    null,
    null,
);

pub const graph_attn_sparse_block_batch_b10_d256_bf16: tree.Graph = makeMapGraph(
    "attn_sparse_block_batch_b10_d256_bf16",
    "AttnSparseBlockBatchBf16Core",
    SPARSE_HDR,
    .{ .in = VT_BF16, .out = VT_F32 },
    &.{ scalarI32("ns"), scalarI32("ch") },
    8288,
    .minimal_tidx,
    .metal3_2,
    &node_sparse_b10_loader,
    &node_sparse_pml_store,
    &.{.{ .in = VT_BF16, .out = VT_BF16 }},
    26,
    &.{.{ .in = VT_F32, .out = VT_F32 }},
    2,
);

pub const graph_attn_sparse_block_batch_b5_strided_d256_bf16: tree.Graph = makeMapGraph(
    "attn_sparse_block_batch_b5_strided_d256_bf16",
    "AttnSparseBlockBatchBf16Core",
    SPARSE_HDR,
    .{ .in = VT_BF16, .out = VT_F32 },
    &.{ scalarI32("ns"), scalarI32("ch") },
    8288,
    .minimal_tidx,
    .metal3_2,
    &node_sparse_b5_loader,
    &node_sparse_pml_store,
    &.{.{ .in = VT_BF16, .out = VT_BF16 }},
    18,
    &.{.{ .in = VT_F32, .out = VT_F32 }},
    2,
);

// ============================================================================
// 7. PR-11 256-Q8 NAX SDPA (`attn_dense_nax_256q8_core.qkh.hpp`, Metal 4.0)
// ============================================================================

const Q256_HDR = "attn/int8/attn_dense_nax_256q8_core.qkh.hpp";

const Q256_IN_OPS = [_]c.OperandDecl{
    bufRo("qi", VT_I8),
    bufRo("ki", VT_I8),
    bufRo("qs", VT_F32),
    bufRo("ks", VT_F32),
    bufRo("v", VT_BF16),
    bufRo("sinks", VT_BF16),
    bufRo("state_in", VT_F32),
};

const Q256_SCALARS = [_]c.OperandDecl{
    scalarI32("B"),          scalarI32("H"),          scalarI32("qL"),         scalarI32("kL"),
    scalarI32("gqa_factor"), scalarF32("scale"),      scalarI32("NQ"),         scalarI32("NK"),
    scalarI32("NQ_aligned"), scalarI32("NK_aligned"), scalarI32("qL_rem"),     scalarI32("kL_rem"),
    scalarI32("qL_off"),     scalarI32("kb_begin"),   scalarI32("kb_end"),     scalarI32("window"),
    scalarU32("flags"),
    scalarU32("v_str0_lo"),  scalarU32("v_str0_hi"),  scalarU32("v_str1_lo"),  scalarU32("v_str1_hi"),
    scalarU32("v_str2_lo"),  scalarU32("v_str2_hi"),
    scalarU32("o_str0_lo"),  scalarU32("o_str0_hi"),  scalarU32("o_str1_lo"),  scalarU32("o_str1_hi"),
    scalarU32("o_str2_lo"),  scalarU32("o_str2_hi"),
};

const node_attn_256q8_store = makeHookNode(
    "attn_dense_nax_256q8_bf16_store",
    .hook_epilogue,
    1,
    .{ .in = VT_F32, .out = VT_BF16 },
    COL_CTX,
    &.{
        bufWo("out", VT_BF16),
        .{ .name = "state_out", .spec = .{ .buffer_rw = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .stencil_state } }, .required = true },
    },
    "AttnDenseNax256Q8Bf16Store",
    Q256_HDR,
    null,
    null,
);

fn make256Q8Loader(comptime id: []const u8, comptime sym: []const u8) tree.KernelNode {
    return makeHookNode(
        id,
        .hook_prologue,
        1,
        .{ .in = VT_I8, .out = VT_I8 },
        COL_CTX,
        &Q256_IN_OPS,
        sym,
        Q256_HDR,
        &node_attn_nax_tile_i8_prologue,
        &node_attn_causal_window_score_i8_hook,
    );
}

const node_256q8_wm4_loader = make256Q8Loader("attn_256q8_wm4_loader", "AttnDenseNax256Q8Wm4Loader");
const node_256q8_wm2_loader = make256Q8Loader("attn_256q8_wm2_loader", "AttnDenseNax256Q8Wm2Loader");

pub const graph_attn_dense_nax_256q8_wm4_bf16: tree.Graph = makeMapGraph(
    "attn_dense_nax_256q8_wm4_bf16",
    "AttnDenseNax256Q8Core",
    Q256_HDR,
    .{ .in = VT_I8, .out = VT_F32 },
    &Q256_SCALARS,
    16384,
    .minimal,
    .metal4_0,
    &node_256q8_wm4_loader,
    &node_attn_256q8_store,
    &.{.{ .in = VT_I8, .out = VT_I8 }},
    8,
    &.{.{ .in = VT_F32, .out = VT_BF16 }},
    4,
);

pub const graph_attn_dense_nax_256q8_wm2_bf16: tree.Graph = makeMapGraph(
    "attn_dense_nax_256q8_wm2_bf16",
    "AttnDenseNax256Q8Core",
    Q256_HDR,
    .{ .in = VT_I8, .out = VT_F32 },
    &Q256_SCALARS,
    8192,
    .minimal,
    .metal4_0,
    &node_256q8_wm2_loader,
    &node_attn_256q8_store,
    &.{.{ .in = VT_I8, .out = VT_I8 }},
    8,
    &.{.{ .in = VT_F32, .out = VT_BF16 }},
    4,
);

// ============================================================================
// 8. PR-11 INT8 Block Quant & V-Prep (`attn_int8_quant_core`, `attn_int8_vprep_core`, Metal 3.2)
// ============================================================================

const I8_QUANT_HDR = "attn/int8/attn_int8_quant_core.qkh.hpp";

const I8_QUANT_SCALARS = [_]c.OperandDecl{
    scalarU32("B"),         scalarU32("H"),        scalarU32("L"),
    scalarU32("sg_per_tg"), scalarU32("contig"),   scalarF32("eps"),
    scalarU32("s0_lo"),     scalarU32("s0_hi"),    scalarU32("s1_lo"), scalarU32("s1_hi"),
    scalarU32("s2_lo"),     scalarU32("s2_hi"),    scalarU32("s3_lo"), scalarU32("s3_hi"),
};

const node_i8_quant_store = makeHookNode(
    "attn_int8_quant_store",
    .hook_epilogue,
    1,
    .{ .in = VT_F32, .out = VT_I8 },
    COL_CTX,
    &.{
        bufWo("q", VT_I8),
        .{ .name = "scales", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .stencil_state } }, .required = true },
    },
    "AttnInt8QuantStore",
    I8_QUANT_HDR,
    null,
    null,
);

fn makeI8QuantLoader(comptime id: []const u8, comptime sym: []const u8, comptime has_mean: bool) tree.KernelNode {
    const ops: []const c.OperandDecl = if (has_mean)
        &.{ bufRo("x", VT_BF16), bufRo("mean", VT_BF16) }
    else
        &.{bufRo("x", VT_BF16)};
    return makeHookNode(
        id,
        .source_loader,
        0,
        .{ .in = VT_F32, .out = VT_F32 },
        COL_CTX,
        ops,
        sym,
        I8_QUANT_HDR,
        null,
        null,
    );
}

const node_i8_q1_d128_loader = makeI8QuantLoader("attn_i8_quant_q1_d128_loader", "AttnInt8QuantQ1D128Loader", false);
const node_i8_k32_d128_mean_loader = makeI8QuantLoader("attn_i8_quant_k32_d128_mean_loader", "AttnInt8QuantK32D128MeanLoader", true);
const node_i8_q64_d256_loader = makeI8QuantLoader("attn_i8_quant_q64_d256_loader", "AttnInt8QuantQ64D256Loader", false);
const node_i8_q32_d256_loader = makeI8QuantLoader("attn_i8_quant_q32_d256_loader", "AttnInt8QuantQ32D256Loader", false);
const node_i8_k32_d256_mean_loader = makeI8QuantLoader("attn_i8_quant_k32_d256_mean_loader", "AttnInt8QuantK32D256MeanLoader", true);

fn makeI8QuantGraph(comptime id: []const u8, comptime loader: *const tree.KernelNode) tree.Graph {
    return makeMapGraph(
        id,
        "AttnInt8QuantCore",
        I8_QUANT_HDR,
        .{ .in = VT_F32, .out = VT_F32 },
        &I8_QUANT_SCALARS,
        0,
        .minimal,
        .metal3_2,
        loader,
        &node_i8_quant_store,
        &.{.{ .in = VT_F32, .out = VT_F32 }},
        4,
        &.{.{ .in = VT_F32, .out = VT_I8 }},
        4,
    );
}

pub const graph_attn_int8_quant_q1_d128 = makeI8QuantGraph("attn_int8_quant_q1_d128", &node_i8_q1_d128_loader);
pub const graph_attn_int8_quant_k32_d128_mean = makeI8QuantGraph("attn_int8_quant_k32_d128_mean", &node_i8_k32_d128_mean_loader);
pub const graph_attn_int8_quant_q64_d256 = makeI8QuantGraph("attn_int8_quant_q64_d256", &node_i8_q64_d256_loader);
pub const graph_attn_int8_quant_q32_d256 = makeI8QuantGraph("attn_int8_quant_q32_d256", &node_i8_q32_d256_loader);
pub const graph_attn_int8_quant_k32_d256_mean = makeI8QuantGraph("attn_int8_quant_k32_d256_mean", &node_i8_k32_d256_mean_loader);

const I8_VPREP_HDR = "attn/int8/attn_int8_vprep_core.qkh.hpp";

const node_i8_vprep_d128_loader = makeHookNode(
    "attn_int8_vprep_d128_loader",
    .source_loader,
    0,
    .{ .in = VT_F32, .out = VT_F32 },
    COL_CTX,
    &.{ bufRo("v", VT_BF16), bufRo("vm", VT_F32) },
    "AttnInt8VprepD128Loader",
    I8_VPREP_HDR,
    null,
    null,
);

const node_i8_vprep_store = makeHookNode(
    "attn_int8_vprep_store",
    .hook_epilogue,
    1,
    .{ .in = VT_F32, .out = VT_I8 },
    COL_CTX,
    &.{bufWo("vi", VT_I8)},
    "AttnInt8VprepStore",
    I8_VPREP_HDR,
    null,
    null,
);

pub const graph_attn_int8_vprep_d128: tree.Graph = makeMapGraph(
    "attn_int8_vprep_d128",
    "AttnInt8VprepCore",
    I8_VPREP_HDR,
    .{ .in = VT_F32, .out = VT_F32 },
    &.{ scalarU32("kvh"), scalarU32("L") },
    0,
    .minimal,
    .metal3_2,
    &node_i8_vprep_d128_loader,
    &node_i8_vprep_store,
    &.{.{ .in = VT_F32, .out = VT_F32 }},
    4,
    &.{.{ .in = VT_F32, .out = VT_I8 }},
    2,
);

// ============================================================================
// 9. PR-11 General Flash-INT8 D=128 (`attn_flash_int8_d128_core.qkh.hpp`, Metal 4.0)
// ============================================================================

const FLASH_I8_HDR = "attn/int8/attn_flash_int8_d128_core.qkh.hpp";

const node_flash_i8_loader = makeHookNode(
    "attn_flash_int8_d128_loader",
    .hook_prologue,
    1,
    .{ .in = VT_I8, .out = VT_I8 },
    COL_CTX,
    &.{
        bufRo("qi", VT_I8),  bufRo("ki", VT_I8),  bufRo("vi", VT_I8),
        bufRo("qs", VT_F32), bufRo("ks", VT_F32), bufRo("vm", VT_F32),
    },
    "AttnFlashInt8D128QkvLoader",
    FLASH_I8_HDR,
    &node_attn_nax_tile_i8_prologue,
    null,
);

const node_flash_i8_bf16_store = makeHookNode(
    "attn_flash_int8_bf16_store",
    .hook_epilogue,
    1,
    .{ .in = VT_F32, .out = VT_BF16 },
    COL_CTX,
    &.{bufWo("out", VT_BF16)},
    "AttnFlashInt8Bf16Store",
    FLASH_I8_HDR,
    null,
    null,
);

const node_flash_i8_f16_store = makeHookNode(
    "attn_flash_int8_f16_store",
    .hook_epilogue,
    1,
    .{ .in = VT_F32, .out = VT_F16 },
    COL_CTX,
    &.{bufWo("out", VT_F16)},
    "AttnFlashInt8F16Store",
    FLASH_I8_HDR,
    null,
    null,
);

const FLASH_I8_SCALARS = [_]c.OperandDecl{
    scalarI32("H"), scalarI32("LQ"), scalarI32("L"), scalarI32("KVH"), scalarF32("scale_log2e"),
};

pub const graph_attn_flash_int8_d128_bf16: tree.Graph = makeMapGraph(
    "attn_flash_int8_d128_bf16",
    "AttnFlashInt8D128Core",
    FLASH_I8_HDR,
    .{ .in = VT_I8, .out = VT_F32 },
    &FLASH_I8_SCALARS,
    0,
    .minimal,
    .metal4_0,
    &node_flash_i8_loader,
    &node_flash_i8_bf16_store,
    &.{.{ .in = VT_I8, .out = VT_I8 }},
    8,
    &.{.{ .in = VT_F32, .out = VT_BF16 }},
    2,
);

pub const graph_attn_flash_int8_d128_f16: tree.Graph = makeMapGraph(
    "attn_flash_int8_d128_f16",
    "AttnFlashInt8D128Core",
    FLASH_I8_HDR,
    .{ .in = VT_I8, .out = VT_F32 },
    &FLASH_I8_SCALARS,
    0,
    .minimal,
    .metal4_0,
    &node_flash_i8_loader,
    &node_flash_i8_f16_store,
    &.{.{ .in = VT_I8, .out = VT_I8 }},
    8,
    &.{.{ .in = VT_F32, .out = VT_F16 }},
    2,
);

// ============================================================================
// Matrices & Derived Host Params Types
// ============================================================================

pub const DEVICE_SMOKE_GRAPHS = [_]AotMatrixEntry{
    // Relocated PR-9b Qwen4 attention shims
    .{ .graph = graph_qwen4_kit02_kv_pair_append_d256, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_att17_qsa_tail_commit_batch_d128_r4, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    // Shared online-softmax merges
    .{ .graph = graph_attn_lane_merge_d256_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .attn },
    .{ .graph = graph_attn_split_merge_d128_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .attn },
    .{ .graph = graph_attn_split_merge_d256_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .attn },
    .{ .graph = graph_attn_pml_split_merge_d256_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .attn },
    // BF16 dense NAX SDPA (exact `.precise` mode)
    .{ .graph = graph_attn_dense_nax_bf16_dk128_dv128_wn1, .math_order = .fast_lossless, .backend = .metal, .group = .attn_precise },
    .{ .graph = graph_attn_dense_nax_bf16_dk128_dv128_wn2, .math_order = .fast_lossless, .backend = .metal, .group = .attn_precise },
    .{ .graph = graph_attn_dense_nax_bf16_dk192_dv128_wn1, .math_order = .fast_lossless, .backend = .metal, .group = .attn_precise },
    .{ .graph = graph_attn_dense_nax_bf16_dk192_dv128_wn2, .math_order = .fast_lossless, .backend = .metal, .group = .attn_precise },
    .{ .graph = graph_attn_dense_nax_bf16_dk256_dv256_wn2, .math_order = .fast_lossless, .backend = .metal, .group = .attn_precise },
    // BF16 split-KV lane attention (`.minimal_u16` partial + hoisted `#488` tail)
    .{ .graph = graph_attn_lane_partial_d256_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .attn },
    .{ .graph = graph_attn_lane_tail_d256_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .attn },
    // BF16 packed-page affine KV attention
    .{ .graph = graph_attn_qkv_packed_d128_b4_g64_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .attn },
    .{ .graph = graph_attn_qkv_packed_d128_b8_g64_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .attn },
    .{ .graph = graph_attn_qkv_packed_d256_b4_g64_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .attn },
    .{ .graph = graph_attn_qkv_packed_d256_b8_g64_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .attn },
    // PR-10 BF16 batched sparse+dense block attention (b_cap <= 10)
    .{ .graph = graph_attn_sparse_block_batch_b10_d256_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .attn },
    .{ .graph = graph_attn_sparse_block_batch_b5_strided_d256_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .attn },
    // PR-11 256-Q8 NAX SDPA
    .{ .graph = graph_attn_dense_nax_256q8_wm4_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .attn },
    .{ .graph = graph_attn_dense_nax_256q8_wm2_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .attn },
    // PR-11 INT8 block quant & V-prep
    .{ .graph = graph_attn_int8_quant_q1_d128, .math_order = .fast_lossless, .backend = .metal, .group = .attn },
    .{ .graph = graph_attn_int8_quant_k32_d128_mean, .math_order = .fast_lossless, .backend = .metal, .group = .attn },
    .{ .graph = graph_attn_int8_quant_q64_d256, .math_order = .fast_lossless, .backend = .metal, .group = .attn },
    .{ .graph = graph_attn_int8_quant_q32_d256, .math_order = .fast_lossless, .backend = .metal, .group = .attn },
    .{ .graph = graph_attn_int8_quant_k32_d256_mean, .math_order = .fast_lossless, .backend = .metal, .group = .attn },
    .{ .graph = graph_attn_int8_vprep_d128, .math_order = .fast_lossless, .backend = .metal, .group = .attn },
    // PR-11 General Flash-INT8 D=128
    .{ .graph = graph_attn_flash_int8_d128_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .attn },
    .{ .graph = graph_attn_flash_int8_d128_f16, .math_order = .fast_lossless, .backend = .metal, .group = .attn },
};

pub const PHASE1_AOT_MATRIX = DEVICE_SMOKE_GRAPHS;

pub fn graphGroup(comptime root_id: []const u8) c.KernelGroup {
    return fusion_graphs.graphGroupIn(&DEVICE_SMOKE_GRAPHS, root_id);
}

comptime {
    @setEvalBranchQuota(2_000_000);
    fusion_graphs.validateMatrices(&DEVICE_SMOKE_GRAPHS, &PHASE1_AOT_MATRIX);
}

pub const Qwen4Kit02KvPairAppendD256Params = params.HostParamsType(graph_qwen4_kit02_kv_pair_append_d256.single);
pub const Qwen4Att17QsaTailCommitBatchParams = params.HostParamsType(graph_qwen4_att17_qsa_tail_commit_batch_d128_r4.single);
pub const AttnLaneMergeParams = params.HostParamsType(graph_attn_lane_merge_d256_bf16.single);
pub const AttnSplitMergeParams = params.HostParamsType(graph_attn_split_merge_d128_bf16.single);
pub const AttnPmlSplitMergeParams = params.HostParamsType(graph_attn_pml_split_merge_d256_bf16.single);
pub const AttnDenseNaxBf16Params = params.HostParamsType(graph_attn_dense_nax_bf16_dk128_dv128_wn1.single);
pub const AttnLanePartialParams = params.HostParamsType(graph_attn_lane_partial_d256_bf16.single);
pub const AttnLaneTailParams = params.HostParamsType(graph_attn_lane_tail_d256_bf16.single);
pub const AttnQkvPackedParams = params.HostParamsType(graph_attn_qkv_packed_d128_b4_g64_bf16.single);
pub const AttnSparseBlockBatchParams = params.HostParamsType(graph_attn_sparse_block_batch_b10_d256_bf16.single);
pub const AttnDenseNax256Q8Params = params.HostParamsType(graph_attn_dense_nax_256q8_wm4_bf16.single);
pub const AttnInt8QuantParams = params.HostParamsType(graph_attn_int8_quant_q1_d128.single);
pub const AttnInt8VprepParams = params.HostParamsType(graph_attn_int8_vprep_d128.single);
pub const AttnFlashInt8D128Params = params.HostParamsType(graph_attn_flash_int8_d128_bf16.single);
