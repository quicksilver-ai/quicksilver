// SPDX-License-Identifier: Apache-2.0
//! Phase 1 canonical KernelGroup fusion graphs & AOT build matrix (`quickgroup-fusion`, FUS-1).
//!
//! Every graph here is validated at Zig `comptime` via `tree.assertValidGraph` in
//! `.fast_lossless` order (zero `.mlx` entries until OpContract dtypes and ledger-recorded
//! parity evidence exist) and derives its host `Params` `extern struct` and C++14 generated
//! headers from the single Zig source.

const std = @import("std");
const c = @import("contract.zig");
const tree = @import("tree.zig");
const params = @import("params.zig");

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
    .stencil_state = false,
};

const ALL_DOMAINS_WITH_INDEXED: c.IndexDomainSet = .{
    .element = true,
    .row = true,
    .col = true,
    .block = true,
    .group = true,
    .tile = true,
    .flat_param = true,
    .indexed_list = true,
    .mask = false,
    .stencil_state = false,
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

const TILE_16x16x16 = [_]c.TileShape{.{ .m = 16, .n = 16, .k = 16 }};
const TILE_1x64x16 = [_]c.TileShape{ .{ .m = 1, .n = 64, .k = 16 }, .{ .m = 16, .n = 16, .k = 16 } };
const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };

const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_I8: c.ValueType = .{ .dtype = .int8 };
const VT_U8: c.ValueType = .{ .dtype = .uint8 };
const VT_U32: c.ValueType = .{ .dtype = .uint32 };
const VT_U64: c.ValueType = .{ .dtype = .uint64 };
const VT_I32: c.ValueType = .{ .dtype = .int32 };
const VT_HINT8: c.ValueType = .{ .quant = .hint8_h256 };
const VT_HINT4L: c.ValueType = .{ .quant = .hint4l_g16_h256 };
const VT_HINT4M: c.ValueType = .{ .quant = .hint4m_g32_h256 };
const VT_Q8_0: c.ValueType = .{ .quant = .gguf_q8_0 };

const METAL_ONLY_BACKEND: c.BackendImpls = .{
    .metal = .{ .entry_symbol = "qs_fusion_metal", .source_file = "fusion_metal.qk.hpp" },
    .cuda = null,
    .hip = null,
    .rdna4_hsa = null,
};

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

// ── Composition-order CPU trace stubs (real device/CPU numeric references land in FUS-2) ──

fn refHint8Loader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("hint8_loader_16x16");
}

fn refFwhtBlock(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("fwht_block_16x16");
}

fn refDequantF32(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("dequant_f32");
}

fn refBf16Loader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("bf16_weight_loader");
}

fn refRmsScale(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("rms_scale_prologue");
    for (ctx.values, 0..) |*v, i| {
        const s = if (i < ctx.aux.len) ctx.aux[i] else 1.0;
        v.* = v.* * s;
    }
}

fn refGemv(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("gemv_core");
    for (ctx.values, 0..) |*v, i| {
        const w = if (i < ctx.weights.len) ctx.weights[i] else 1.0;
        v.* = v.* * w;
    }
}

fn refResidualAdd(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("residual_add");
    for (ctx.values, 0..) |*v, i| {
        const r = if (i < ctx.aux.len) ctx.aux[i] else 0.0;
        v.* = v.* + r;
    }
}

fn refMapCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("map_core");
}

fn refStoreBf16(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("store_bf16");
}

fn refStoreBf16Elem(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("store_bf16_elem");
}

fn refBf16ElemLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("bf16_elem_loader");
}

fn refScaleF32Hook(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("scale_f32_hook");
}

fn refRopeCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("rope_core");
}

fn refAppendKv(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("append_kv");
}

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

// ── Reusable Leaf & Chain Nodes ──────────────────────────────────────────────

pub const node_hint8_loader: tree.KernelNode = .{
    .id = "hint8_loader_16x16",
    .contract = .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_16x16x16,
        .type_pairs = &.{.{ .in = VT_HINT8, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .fwht_256,
        .operands = &.{
            .{ .name = "w_packed", .spec = .{ .buffer_ro = .{ .value_type = VT_HINT8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "hint_codebook", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .constant, .index_domain = .flat_param } }, .required = true },
            .{ .name = "hint_bpw", .spec = .scalar_u32, .required = true },
        },
        .needs_context = .{
            .row_idx = false,
            .col_idx = true,
            .k_idx = true,
            .batch_idx = false,
            .group_idx = false,
            .lane_idx = true,
            .warp_idx = false,
            .row_len = false,
            .head_idx = false,
        },
        .load_schedule = .default,
        .block_m = 16,
        .block_k = 16,
        .cpp_symbol = "Hint8Loader16x16",
        .cpp_header = "quickformats/hint8_loader.qk.hpp",
    },
    .cpu_ref = refHint8Loader,
    .impls = ALL_BACKENDS,
    .prologue = null,
    .epilogue = null,
};

pub const node_fwht_block: tree.KernelNode = .{
    .id = "fwht_block_16x16",
    .contract = .{
        .role = .hook_prologue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_16x16x16,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .fwht_block,
        .operands = &.{},
        .needs_context = .{
            .row_idx = false,
            .col_idx = false,
            .k_idx = false,
            .batch_idx = false,
            .group_idx = false,
            .lane_idx = true,
            .warp_idx = false,
            .row_len = false,
            .head_idx = false,
        },
        .load_schedule = .default,
        .block_m = 16,
        .block_k = 16,
        .cpp_symbol = "FwhtBlock16x16",
        .cpp_header = "quickformats/fwht_block.qk.hpp",
    },
    .cpu_ref = refFwhtBlock,
    .impls = ALL_BACKENDS,
    .prologue = &node_hint8_loader,
    .epilogue = null,
};

pub const node_dequant_f32: tree.KernelNode = .{
    .id = "dequant_f32",
    .contract = .{
        .role = .hook_prologue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_16x16x16,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_scales", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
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
        .block_k = 16,
        .cpp_symbol = "DequantF32",
        .cpp_header = "quickformats/dequant_f32.qk.hpp",
    },
    .cpu_ref = refDequantF32,
    .impls = ALL_BACKENDS,
    .prologue = &node_fwht_block,
    .epilogue = null,
};

pub const node_bf16_weight_loader: tree.KernelNode = .{
    .id = "bf16_weight_loader",
    .contract = .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "weights_bf16", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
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
        .block_k = 16,
        .cpp_symbol = "Bf16WeightLoader",
        .cpp_header = "quickformats/bf16_loader.qk.hpp",
    },
    .cpu_ref = refBf16Loader,
    .impls = ALL_BACKENDS,
    .prologue = null,
    .epilogue = null,
};

/// Multi-TypePair node (`f32->f32` at index 0, `bf16->bf16` at index 1).
/// `GEMV_SLOT_CONTRACTS.act` accepts only `bf16->bf16`, verifying that codegen emits
/// `CheckSig` for the validator-matched second pair rather than `type_pairs[0]`.
pub const node_rms_scale_prologue: tree.KernelNode = .{
    .id = "rms_scale_prologue",
    .contract = .{
        .role = .hook_prologue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{
            .{ .in = VT_F32, .out = VT_F32 },
            .{ .in = VT_BF16, .out = VT_BF16 },
        },
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "inv_rms", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "rms_weight", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .col } }, .required = true },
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
        .block_k = 1,
        .cpp_symbol = "RmsScalePrologue",
        .cpp_header = "fusion/rms_scale_prologue.qk.hpp",
    },
    .cpu_ref = refRmsScale,
    .impls = ALL_BACKENDS,
    .prologue = null,
    .epilogue = null,
};

/// Element-wise residual-add + BF16 store epilogue (sole owner of `out_buf` on residual GEMVs).
pub const node_residual_add: tree.KernelNode = .{
    .id = "residual_add",
    .contract = .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "residual_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "out_buf", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "residual_alpha", .spec = .scalar_f32, .required = true },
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
        .block_k = 1,
        .cpp_symbol = "ResidualAddEpilogue",
        .cpp_header = "fusion/residual_add.qk.hpp",
    },
    .cpu_ref = refResidualAdd,
    .impls = ALL_BACKENDS,
    .prologue = null,
    .epilogue = null,
};

/// Element-wise BF16 store epilogue (sole owner of `out_buf` on non-residual GEMVs).
pub const node_store_bf16_elem: tree.KernelNode = .{
    .id = "store_bf16_elem",
    .contract = .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "out_buf", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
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
        .block_k = 1,
        .cpp_symbol = "StoreBf16Elem",
        .cpp_header = "fusion/smoke_bf16_hooks.qkh.hpp",
    },
    .cpu_ref = refStoreBf16Elem,
    .impls = ALL_BACKENDS,
    .prologue = null,
    .epilogue = null,
};

/// Portable element-wise BF16 source loader (`in_arity = 0`, reads `x_in[col_idx]` as `f32`).
pub const node_bf16_elem_loader: tree.KernelNode = .{
    .id = "bf16_elem_loader",
    .contract = .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = .{
            .row_idx = false,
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
        .block_k = 1,
        .cpp_symbol = "Bf16ElemLoader",
        .cpp_header = "fusion/smoke_bf16_hooks.qkh.hpp",
    },
    .cpu_ref = refBf16ElemLoader,
    .impls = ALL_BACKENDS,
    .prologue = null,
    .epilogue = null,
};

/// Portable element-wise F32 scale hook chained after `bf16_elem_loader` (`x * scale`).
pub const node_scale_f32_hook: tree.KernelNode = .{
    .id = "scale_f32_hook",
    .contract = .{
        .role = .hook_prologue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "scale", .spec = .scalar_f32, .required = true },
        },
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "ScaleF32Hook",
        .cpp_header = "fusion/smoke_bf16_hooks.qkh.hpp",
    },
    .cpu_ref = refScaleF32Hook,
    .impls = ALL_BACKENDS,
    .prologue = &node_bf16_elem_loader,
    .epilogue = null,
};

pub const node_store_bf16: tree.KernelNode = .{
    .id = "store_bf16",
    .contract = .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_16x16x16,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "dst_bf16", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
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
        .block_k = 16,
        .cpp_symbol = "StoreBf16",
        .cpp_header = "fusion/store_bf16.qk.hpp",
    },
    .cpu_ref = refStoreBf16,
    .impls = ALL_BACKENDS,
    .prologue = null,
    .epilogue = null,
};

pub const node_append_kv: tree.KernelNode = .{
    .id = "append_kv",
    .contract = .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "kv_cache_dst", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "slot_mapping", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = .{
            .row_idx = true,
            .col_idx = true,
            .k_idx = false,
            .batch_idx = true,
            .group_idx = false,
            .lane_idx = false,
            .warp_idx = false,
            .row_len = false,
            .head_idx = true,
        },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "AppendKvEpilogue",
        .cpp_header = "fusion/append_kv.qk.hpp",
    },
    .cpu_ref = refAppendKv,
    .impls = ALL_BACKENDS,
    .prologue = null,
    .epilogue = null,
};

// ── Shared Core Slot Contracts ───────────────────────────────────────────────

pub const GEMV_SLOT_CONTRACTS: tree.GemvSlotContracts = .{
    .act_prepass = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILE_1x64x16,
        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = true, .col_idx = false, .k_idx = true, .batch_idx = true, .group_idx = false, .lane_idx = true, .warp_idx = true, .row_len = true, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 4 },
        .supports_load_before_prologue = true,
    },
    .act = .{
        .accepted_granularity = .element,
        .accepted_tiles = &TILE_1x64x16,
        // Accepts only bf16->bf16 so multi-pair `node_rms_scale_prologue` matches index 1.
        .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = true, .batch_idx = true, .group_idx = true, .lane_idx = true, .warp_idx = true, .row_len = true, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 4 },
        .supports_load_before_prologue = true,
    },
    .weight = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_1x64x16,
        .accepted_type_pairs = &.{
            .{ .in = VT_BF16, .out = VT_F32 },
            .{ .in = VT_F32, .out = VT_F32 },
            .{ .in = VT_HINT8, .out = VT_F32 },
        },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = .{ .none = true, .fwht_256 = true, .fwht_block = true, .g_idx_perm = false },
        .available_context = .{ .row_idx = false, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = true, .lane_idx = true, .warp_idx = true, .row_len = false, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 6 },
        .supports_load_before_prologue = false,
    },
    .k_fold = .{
        .accepted_granularity = .block_1d,
        .accepted_tiles = &TILE_1x64x16,
        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = true, .lane_idx = true, .warp_idx = true, .row_len = false, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 2 },
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .element,
        .accepted_tiles = &TILE_1x64x16,
        .accepted_type_pairs = &.{ .{ .in = VT_F32, .out = VT_BF16 }, .{ .in = VT_F32, .out = VT_F32 } },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = true, .group_idx = false, .lane_idx = true, .warp_idx = true, .row_len = true, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 4 },
        .supports_load_before_prologue = false,
    },
};

const ROOT_OPERAND_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS,
    .max_buffers = 28,
};

/// GEMV core takes `bf16` activation input and produces `f32` accumulator output consumed by the
/// required `.store` epilogue (which owns the destination `out_buf` buffer).
const GEMV_CORE_CONTRACT: c.NodeContract = .{
    .role = .core_gemv,
    .in_arity = 2,
    .out_arity = 1,
    .granularity = .tile_2d,
    .supported_tiles = &TILE_1x64x16,
    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
    .width_ratio = RATIO_1_1,
    .output_transform = .none,
    .operands = &.{
        .{ .name = "act_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        .{ .name = "m_dim", .spec = .scalar_u32, .required = true },
        .{ .name = "n_dim", .spec = .scalar_u32, .required = true },
        .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
    },
    .needs_context = c.ContextMask.empty,
    .load_schedule = .default,
    .block_m = 1,
    .block_k = 16,
    .cpp_symbol = "GemvCore",
    .cpp_header = "fusion/gemv_core.qk.hpp",
};

// ── Phase 1 Canonical Graphs ─────────────────────────────────────────────────

/// 5-node decode chain: GEMV(down_proj, .weight = DequantF32 <- FwhtBlock <- Hint8Loader, .store = ResidualAdd).
pub const graph_down_proj_hint8_residual: tree.Graph = .{
    .single = .{
        .gemv = .{
            .id = "down_proj_hint8_residual",
            .contract = GEMV_CORE_CONTRACT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .cpu_ref = refGemv,
            .impls = ALL_BACKENDS,
            .slots = .{
                .act_prepass = null,
                .act = null,
                .weight = &node_dequant_f32,
                .k_fold = null,
                .store = &node_residual_add,
            },
            .slot_contracts = GEMV_SLOT_CONTRACTS,
        },
    },
};

/// Standalone quickformats decode = MapCore{ .in = LoaderTree, .store = StoreBf16 }.
/// MapCore passes `f32` from `.in` loader to `.store` epilogue (`store_bf16` rounds to `bf16`).
pub const graph_map_hint8_to_bf16: tree.Graph = .{
    .single = .{
        .map = .{
            .id = "map_hint8_to_bf16",
            .contract = .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .tile_2d,
                .supported_tiles = &TILE_16x16x16,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "total_tiles", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 16,
                .block_k = 16,
                .cpp_symbol = "MapCore",
                .cpp_header = "fusion/map_core.qkh.hpp",
            },
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .smem_bytes = 0,
            .minimal_metal_attrs = false,
            .cpu_ref = refMapCore,
            .impls = ALL_BACKENDS,
            .slots = .{
                .in = &node_dequant_f32,
                .store = &node_store_bf16,
            },
            .slot_contracts = .{
                .in = GEMV_SLOT_CONTRACTS.weight,
                .store = .{
                    .accepted_granularity = .tile_2d,
                    .accepted_tiles = &TILE_16x16x16,
                    .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = true, .warp_idx = true, .row_len = false, .head_idx = false },
                    .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 2 },
                    .supports_load_before_prologue = false,
                },
            },
        },
    },
};

/// Phase 1 fusion (1): `Linear(.act = RmsScalePrologue, .weight = Bf16Loader, .store = StoreBf16Elem)`.
pub const graph_linear_rms_scale: tree.Graph = .{
    .single = .{
        .gemv = .{
            .id = "linear_rms_scale",
            .contract = GEMV_CORE_CONTRACT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .cpu_ref = refGemv,
            .impls = ALL_BACKENDS,
            .slots = .{
                .act_prepass = null,
                .act = &node_rms_scale_prologue,
                .weight = &node_bf16_weight_loader,
                .k_fold = null,
                .store = &node_store_bf16_elem,
            },
            .slot_contracts = GEMV_SLOT_CONTRACTS,
        },
    },
};

/// Phase 1 fusion (2): `Linear(down, .store = ResidualAdd)`.
pub const graph_linear_down_residual: tree.Graph = .{
    .single = .{
        .gemv = .{
            .id = "linear_down_residual",
            .contract = GEMV_CORE_CONTRACT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .cpu_ref = refGemv,
            .impls = ALL_BACKENDS,
            .slots = .{
                .act_prepass = null,
                .act = null,
                .weight = &node_bf16_weight_loader,
                .k_fold = null,
                .store = &node_residual_add,
            },
            .slot_contracts = GEMV_SLOT_CONTRACTS,
        },
    },
};

/// Phase 1 fusion (3): `RoPE(.epilogue = AppendKV)`.
pub const graph_rope_append_kv: tree.Graph = .{
    .single = .{
        .rope = .{
            .id = "rope_append_kv",
            .contract = .{
                .role = .core_rope,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .element,
                .supported_tiles = &TILE_1x64x16,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "qk_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                    .{ .name = "cos_sin_table", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
                    .{ .name = "head_dim", .spec = .scalar_u32, .required = true },
                    .{ .name = "seq_len", .spec = .scalar_u32, .required = true },
                    .{ .name = "pos_offset", .spec = .scalar_i32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "RopeCore",
                .cpp_header = "fusion/rope_core.qk.hpp",
            },
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .cpu_ref = refRopeCore,
            .impls = ALL_BACKENDS,
            .slots = .{
                .epilogue = &node_append_kv,
            },
            .slot_contracts = .{
                .epilogue = .{
                    .accepted_granularity = .element,
                    .accepted_tiles = &TILE_1x64x16,
                    .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = true, .group_idx = false, .lane_idx = true, .warp_idx = true, .row_len = true, .head_idx = true },
                    .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 4 },
                    .supports_load_before_prologue = false,
                },
            },
        },
    },
};

/// Portable device smoke graph 1 (empty-hook zero-overhead proof):
/// `MapCore(.in = Bf16ElemLoader, .store = StoreBf16Elem)` with all prologue/epilogue chains null.
pub const graph_smoke_map_identity: tree.Graph = .{
    .single = .{
        .map = .{
            .id = "smoke_map_identity",
            .contract = .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .element,
                .supported_tiles = &TILE_1x64x16,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "total_elems", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "MapCore",
                .cpp_header = "fusion/map_core.qkh.hpp",
            },
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .smem_bytes = 0,
            .minimal_metal_attrs = false,
            .cpu_ref = refMapCore,
            .impls = ALL_BACKENDS,
            .slots = .{
                .in = &node_bf16_elem_loader,
                .store = &node_store_bf16_elem,
            },
            .slot_contracts = .{
                .in = .{
                    .accepted_granularity = .element,
                    .accepted_tiles = &TILE_1x64x16,
                    .accepted_type_pairs = &.{ .{ .in = VT_BF16, .out = VT_F32 }, .{ .in = VT_F32, .out = VT_F32 } },
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = true, .warp_idx = true, .row_len = true, .head_idx = false },
                    .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 2 },
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .element,
                    .accepted_tiles = &TILE_1x64x16,
                    .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = true, .warp_idx = true, .row_len = true, .head_idx = false },
                    .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 2 },
                    .supports_load_before_prologue = false,
                },
            },
        },
    },
};

/// Portable device smoke graph 2 (chained prologue hook + `scalar_f32` param):
/// `MapCore(.in = ScaleF32Hook <- Bf16ElemLoader, .store = StoreBf16Elem)`.
pub const graph_smoke_map_scaled: tree.Graph = .{
    .single = .{
        .map = .{
            .id = "smoke_map_scaled",
            .contract = graph_smoke_map_identity.single.map.contract,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .smem_bytes = 0,
            .minimal_metal_attrs = false,
            .cpu_ref = refMapCore,
            .impls = ALL_BACKENDS,
            .slots = .{
                .in = &node_scale_f32_hook,
                .store = &node_store_bf16_elem,
            },
            .slot_contracts = graph_smoke_map_identity.single.map.slot_contracts,
        },
    },
};

/// Portable device smoke graph 3 (empty optional slot zero-overhead proof):
/// `RopeCore(.epilogue = null)` exercises the empty-slot identity evaluator (`eval_epilogue`).
pub const graph_smoke_rope_empty: tree.Graph = .{
    .single = .{
        .rope = .{
            .id = "smoke_rope_empty",
            .contract = .{
                .role = .core_rope,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .element,
                .supported_tiles = &TILE_1x64x16,
                .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "q_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                    .{ .name = "q_out", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                    .{ .name = "total_elems", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "RopeCore",
                .cpp_header = "fusion/rope_core.qkh.hpp",
            },
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .cpu_ref = refRopeCore,
            .impls = ALL_BACKENDS,
            .slots = .{
                .epilogue = null,
            },
            .slot_contracts = .{
                .epilogue = .{
                    .accepted_granularity = .element,
                    .accepted_tiles = &TILE_1x64x16,
                    .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = true, .warp_idx = true, .row_len = true, .head_idx = false },
                    .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 2 },
                    .supports_load_before_prologue = false,
                },
            },
        },
    },
};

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
                .minimal_metal_attrs = false,
                .cpu_ref = refMapCore,
                .impls = ALL_BACKENDS,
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

// Composable NAX INT8 MoE Grouped-GEMM graphs (8).
pub const graph_nax_int8_moe_i8_b256f_bf16 = makeNaxInt8MoeGraph("nax_int8_moe_i8_b256f_bf16", 256, &node_int8_tile_weight_loader, &node_b256f_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_moe_i8_b256f_scatter_f32 = makeNaxInt8MoeGraph("nax_int8_moe_i8_b256f_scatter_f32", 256, &node_int8_tile_weight_loader, &node_b256f_scale_fold, &node_nax_int8_moe_weighted_scatter_store);
pub const graph_nax_int8_moe_hint4l_g16_bf16 = makeNaxInt8MoeGraph("nax_int8_moe_hint4l_g16_bf16", 256, &node_hint4l_g16_tgp_weight_loader, &node_b256f_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_moe_hint4l_g16_scatter_f32 = makeNaxInt8MoeGraph("nax_int8_moe_hint4l_g16_scatter_f32", 256, &node_hint4l_g16_tgp_weight_loader, &node_b256f_scale_fold, &node_nax_int8_moe_weighted_scatter_store);
pub const graph_nax_int8_moe_hint4m_g32_bf16 = makeNaxInt8MoeGraph("nax_int8_moe_hint4m_g32_bf16", 256, &node_hint4m_g32_tgp_weight_loader, &node_b256f_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_moe_hint8_packed_bf16 = makeNaxInt8MoeGraph("nax_int8_moe_hint8_packed_bf16", 256, &node_hint8_packed_tgp_weight_loader, &node_hint8_inline_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_moe_mxfp4_bf16 = makeNaxInt8MoeGraph("nax_int8_moe_mxfp4_bf16", 32, &node_mxfp4_int8_tgp_weight_loader, &node_mxfp4_int8_inline_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_moe_mxfp4_scatter_f32 = makeNaxInt8MoeGraph("nax_int8_moe_mxfp4_scatter_f32", 32, &node_mxfp4_int8_tgp_weight_loader, &node_mxfp4_int8_inline_scale_fold, &node_nax_int8_moe_weighted_scatter_store);

// Composable Wave-31B 0-ULP Decode GEMV graphs (7).
pub const graph_nax_int8_gemv_i8_b256f_m1_bf16 = makeNaxInt8GemvGraph("nax_int8_gemv_i8_b256f_m1_bf16", &node_bf16_gemv_m1_act_loader, 8, 256, &node_int8_tile_weight_loader, &node_w8a16_b256f_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_gemv_i8_b256f_m4_bf16 = makeNaxInt8GemvGraph("nax_int8_gemv_i8_b256f_m4_bf16", &node_bf16_gemv_m4_act_loader, 8, 256, &node_int8_tile_weight_loader, &node_w8a16_b256f_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_gemv_hint8_packed_m1_bf16 = makeNaxInt8GemvGraph("nax_int8_gemv_hint8_packed_m1_bf16", &node_bf16_gemv_m1_act_loader, 8, 256, &node_hint8_packed_tgp_weight_loader, &node_hint8_gemv_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_gemv_hint4l_g16_m1_bf16 = makeNaxInt8GemvGraph("nax_int8_gemv_hint4l_g16_m1_bf16", &node_bf16_gemv_m1_act_loader, 8, 256, &node_hint4l_g16_tgp_weight_loader, &node_w8a16_b256f_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_gemv_hint4l_g16_m1_residual_bf16 = makeNaxInt8GemvGraph("nax_int8_gemv_hint4l_g16_m1_residual_bf16", &node_bf16_gemv_m1_act_loader, 8, 256, &node_hint4l_g16_tgp_weight_loader, &node_w8a16_b256f_scale_fold, &node_nax_residual_add_store_bf16);
pub const graph_nax_int8_gemv_hint4m_g32_m1_bf16 = makeNaxInt8GemvGraph("nax_int8_gemv_hint4m_g32_m1_bf16", &node_bf16_gemv_m1_act_loader, 8, 256, &node_hint4m_g32_tgp_weight_loader, &node_w8a16_b256f_scale_fold, &node_nax_store_bf16);
pub const graph_nax_int8_gemv_mxfp4_m1_bf16 = makeNaxInt8GemvGraph("nax_int8_gemv_mxfp4_m1_bf16", &node_bf16_gemv_m1_act_loader, 64, 32, &node_mxfp4_int8_tgp_weight_loader, &node_mxfp4_gemv_scale_fold, &node_nax_store_bf16);

// ── FUS-2 PR 3a: LIN-01 (rotateH8X + gemvH8PreRotated), MOE-06, MOE-15 ───────

const PR3A_OP_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS,
    .max_buffers = 16,
};

const PR3A_CTX: c.ContextMask = .{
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

fn pr3aHookNode(
    comptime id: []const u8,
    comptime role: c.NodeRole,
    comptime in_arity: u8,
    comptime tp: c.TypePair,
    comptime ops: []const c.OperandDecl,
    comptime cpp_symbol: []const u8,
    comptime header_path: []const u8,
) tree.KernelNode {
    return .{
        .id = id,
        .contract = .{
            .role = role,
            .in_arity = in_arity,
            .out_arity = 1,
            .granularity = .element,
            .supported_tiles = &TILE_1x64x16,
            .type_pairs = &.{tp},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = ops,
            .needs_context = PR3A_CTX,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 1,
            .cpp_symbol = cpp_symbol,
            .cpp_header = header_path,
        },
        .cpu_ref = refMapCore,
        .impls = METAL_ONLY_BACKEND,
        .prologue = null,
        .epilogue = null,
    };
}

fn pr3aSlotContract(comptime pairs: []const c.TypePair, comptime max_bufs: u8) c.SlotContract {
    return .{
        .accepted_granularity = .element,
        .accepted_tiles = &TILE_1x64x16,
        .accepted_type_pairs = pairs,
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = true, .warp_idx = true, .row_len = true, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = max_bufs },
        .supports_load_before_prologue = false,
    };
}

fn makePr3aMapGraph(
    comptime id: []const u8,
    comptime core_sym: []const u8,
    comptime core_hdr: []const u8,
    comptime core_ops: []const c.OperandDecl,
    comptime loader: *const tree.KernelNode,
    comptime store: *const tree.KernelNode,
    comptime in_max_ops: u8,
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
                    .supported_tiles = &TILE_1x64x16,
                    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = core_ops,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 1,
                    .cpp_symbol = core_sym,
                    .cpp_header = core_hdr,
                },
                .operand_constraints = PR3A_OP_CONSTRAINTS,
                .smem_bytes = 0,
                .minimal_metal_attrs = true,
                .cpu_ref = refMapCore,
                .impls = METAL_ONLY_BACKEND,
                .slots = .{ .in = loader, .store = store },
                .slot_contracts = .{
                    .in = pr3aSlotContract(&.{.{ .in = VT_BF16, .out = VT_BF16 }}, in_max_ops),
                    .store = pr3aSlotContract(&.{.{ .in = VT_BF16, .out = VT_BF16 }}, store_max_ops),
                },
            },
        },
    };
}

const PR3A_NO_SCALARS = [_]c.OperandDecl{};

// LIN-01 Part A: rotateH8X (K in {1024, 2048, 4096})
const LIN01_ROT_IN_OPS = [_]c.OperandDecl{
    .{ .name = "x", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
};
const LIN01_ROT_OUT_OPS = [_]c.OperandDecl{
    .{ .name = "x_rot", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
};
const node_lin01_rot_k1024_loader = pr3aHookNode("lin01_rot_k1024_loader", .source_loader, 0, .{ .in = VT_BF16, .out = VT_BF16 }, &LIN01_ROT_IN_OPS, "Hint8RotateK1024Loader", "fusion/pr3a_hint8_gemv_core.qkh.hpp");
const node_lin01_rot_k2048_loader = pr3aHookNode("lin01_rot_k2048_loader", .source_loader, 0, .{ .in = VT_BF16, .out = VT_BF16 }, &LIN01_ROT_IN_OPS, "Hint8RotateK2048Loader", "fusion/pr3a_hint8_gemv_core.qkh.hpp");
const node_lin01_rot_k4096_loader = pr3aHookNode("lin01_rot_k4096_loader", .source_loader, 0, .{ .in = VT_BF16, .out = VT_BF16 }, &LIN01_ROT_IN_OPS, "Hint8RotateK4096Loader", "fusion/pr3a_hint8_gemv_core.qkh.hpp");
const node_lin01_rot_store = pr3aHookNode("lin01_rot_store", .hook_epilogue, 1, .{ .in = VT_BF16, .out = VT_BF16 }, &LIN01_ROT_OUT_OPS, "Hint8RotateStore", "fusion/pr3a_hint8_gemv_core.qkh.hpp");

pub const graph_qwen4_lin01_rotate_k1024 = makePr3aMapGraph("qwen4_lin01_rotate_k1024", "Hint8RotateCore", "fusion/pr3a_hint8_gemv_core.qkh.hpp", &PR3A_NO_SCALARS, &node_lin01_rot_k1024_loader, &node_lin01_rot_store, 2, 2);
pub const graph_qwen4_lin01_rotate_k2048 = makePr3aMapGraph("qwen4_lin01_rotate_k2048", "Hint8RotateCore", "fusion/pr3a_hint8_gemv_core.qkh.hpp", &PR3A_NO_SCALARS, &node_lin01_rot_k2048_loader, &node_lin01_rot_store, 2, 2);
pub const graph_qwen4_lin01_rotate_k4096 = makePr3aMapGraph("qwen4_lin01_rotate_k4096", "Hint8RotateCore", "fusion/pr3a_hint8_gemv_core.qkh.hpp", &PR3A_NO_SCALARS, &node_lin01_rot_k4096_loader, &node_lin01_rot_store, 2, 2);

// LIN-01 Part B: gemvH8PreRotated served FAST=4 variants (comptime N/K, zero scalars)
const LIN01_GEMV_IN_OPS = [_]c.OperandDecl{
    .{ .name = "x_rot", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "wq", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "ws", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .block } }, .required = true },
};
const LIN01_GEMV_OUT_OPS = [_]c.OperandDecl{
    .{ .name = "y", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
};
const node_lin01_gemv_store = pr3aHookNode("lin01_gemv_store", .hook_epilogue, 1, .{ .in = VT_BF16, .out = VT_BF16 }, &LIN01_GEMV_OUT_OPS, "Hint8GemvStore", "fusion/pr3a_hint8_gemv_core.qkh.hpp");

fn makeLin01GemvGraph(comptime id: []const u8, comptime loader_id: []const u8, comptime loader_sym: []const u8) tree.Graph {
    const loader = pr3aHookNode(loader_id, .source_loader, 0, .{ .in = VT_BF16, .out = VT_BF16 }, &LIN01_GEMV_IN_OPS, loader_sym, "fusion/pr3a_hint8_gemv_core.qkh.hpp");
    return makePr3aMapGraph(id, "Hint8GemvCore", "fusion/pr3a_hint8_gemv_core.qkh.hpp", &PR3A_NO_SCALARS, &loader, &node_lin01_gemv_store, 4, 2);
}

pub const graph_qwen4_lin01_gemv_qkvi_m1 = makeLin01GemvGraph("qwen4_lin01_gemv_qkvi_m1", "lin01_qkvi_m1_loader", "Hint8GemvQkviM1PairLoader");
pub const graph_qwen4_lin01_gemv_qkvi_m8 = makeLin01GemvGraph("qwen4_lin01_gemv_qkvi_m8", "lin01_qkvi_m8_loader", "Hint8GemvQkviM8BaseLoader");
pub const graph_qwen4_lin01_gemv_qkvi_m16 = makeLin01GemvGraph("qwen4_lin01_gemv_qkvi_m16", "lin01_qkvi_m16_loader", "Hint8GemvQkviM16BaseLoader");
pub const graph_qwen4_lin01_gemv_qkvz_m1 = makeLin01GemvGraph("qwen4_lin01_gemv_qkvz_m1", "lin01_qkvz_m1_loader", "Hint8GemvQkvzM1PairLoader");
pub const graph_qwen4_lin01_gemv_qkvz_m8 = makeLin01GemvGraph("qwen4_lin01_gemv_qkvz_m8", "lin01_qkvz_m8_loader", "Hint8GemvQkvzM8BaseLoader");
pub const graph_qwen4_lin01_gemv_qkvz_m16 = makeLin01GemvGraph("qwen4_lin01_gemv_qkvz_m16", "lin01_qkvz_m16_loader", "Hint8GemvQkvzM16BaseLoader");
pub const graph_qwen4_lin01_gemv_oproj_m1 = makeLin01GemvGraph("qwen4_lin01_gemv_oproj_m1", "lin01_oproj_m1_loader", "Hint8GemvOprojM1PairLoader");
pub const graph_qwen4_lin01_gemv_oproj_m8 = makeLin01GemvGraph("qwen4_lin01_gemv_oproj_m8", "lin01_oproj_m8_loader", "Hint8GemvOprojM8BaseLoader");
pub const graph_qwen4_lin01_gemv_oproj_m16 = makeLin01GemvGraph("qwen4_lin01_gemv_oproj_m16", "lin01_oproj_m16_loader", "Hint8GemvOprojM16BaseLoader");
pub const graph_qwen4_lin01_gemv_oproj_rf_m1 = makeLin01GemvGraph("qwen4_lin01_gemv_oproj_rf_m1", "lin01_oproj_rf_m1_loader", "Hint8GemvOprojRfM1PairLoader");
pub const graph_qwen4_lin01_gemv_oproj_rf_m8 = makeLin01GemvGraph("qwen4_lin01_gemv_oproj_rf_m8", "lin01_oproj_rf_m8_loader", "Hint8GemvOprojRfM8B128Loader");
pub const graph_qwen4_lin01_gemv_ple_kv_m1 = makeLin01GemvGraph("qwen4_lin01_gemv_ple_kv_m1", "lin01_ple_kv_m1_loader", "Hint8GemvPleKvM1BaseLoader");
pub const graph_qwen4_lin01_gemv_ple_kv_m8 = makeLin01GemvGraph("qwen4_lin01_gemv_ple_kv_m8", "lin01_ple_kv_m8_loader", "Hint8GemvPleKvM8BaseLoader");
pub const graph_qwen4_lin01_gemv_ple_kv_m16 = makeLin01GemvGraph("qwen4_lin01_gemv_ple_kv_m16", "lin01_ple_kv_m16_loader", "Hint8GemvPleKvM16BaseLoader");
pub const graph_qwen4_lin01_gemv_mtp_fc_m1 = makeLin01GemvGraph("qwen4_lin01_gemv_mtp_fc_m1", "lin01_mtp_fc_m1_loader", "Hint8GemvMtpFcM1PairLoader");
pub const graph_qwen4_lin01_gemv_mtp_fc_m2 = makeLin01GemvGraph("qwen4_lin01_gemv_mtp_fc_m2", "lin01_mtp_fc_m2_loader", "Hint8GemvMtpFcM2BaseLoader");

// MOE-06: moeGemvStage1B256 (NSG=8, ROWS_SG=1, N=1024, K=2048, TOPK=8)
const MOE06_IN_OPS = [_]c.OperandDecl{
    .{ .name = "x_rot", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "w_gu", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "ws_gu", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .block } }, .required = true },
    .{ .name = "inds", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
};
const MOE06_OUT_OPS = [_]c.OperandDecl{
    .{ .name = "y1", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
};
const node_moe06_loader = pr3aHookNode("moe06_stage1_n1024_k2048_loader", .source_loader, 0, .{ .in = VT_BF16, .out = VT_BF16 }, &MOE06_IN_OPS, "MoeStage1N1024K2048Tk8Loader", "fusion/pr3a_moe_stage1_core.qkh.hpp");
const node_moe06_store = pr3aHookNode("moe06_stage1_store", .hook_epilogue, 1, .{ .in = VT_BF16, .out = VT_BF16 }, &MOE06_OUT_OPS, "MoeStage1B256Store", "fusion/pr3a_moe_stage1_core.qkh.hpp");
pub const graph_qwen4_moe06_stage1_b256_n1024_k2048_tk8 = makePr3aMapGraph("qwen4_moe06_stage1_b256_n1024_k2048_tk8", "MoeStage1B256Core", "fusion/pr3a_moe_stage1_core.qkh.hpp", &PR3A_NO_SCALARS, &node_moe06_loader, &node_moe06_store, 6, 2);

// MOE-15: moeGroupedGemvHint4lB256 (Stage-1 N=1024 K=2048; Stage-2 N=2048 K=512 REUSE=2)
const MOE15_S1_IN_OPS = [_]c.OperandDecl{
    .{ .name = "x_rot", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "w", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "ms", .spec = .{ .buffer_ro = .{ .value_type = VT_U64, .addr_space = .device_global, .index_domain = .block } }, .required = true },
    .{ .name = "ws", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .block } }, .required = true },
    .{ .name = "active_exp", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
    .{ .name = "exp_off", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
    .{ .name = "num_active", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
    .{ .name = "sorted_pair", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
};
const MOE15_S2_IN_OPS = [_]c.OperandDecl{
    .{ .name = "x_rot", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "w", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "ms", .spec = .{ .buffer_ro = .{ .value_type = VT_U64, .addr_space = .device_global, .index_domain = .block } }, .required = true },
    .{ .name = "ws", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .block } }, .required = true },
    .{ .name = "active_exp", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
    .{ .name = "exp_off", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
    .{ .name = "num_active", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
    .{ .name = "sorted_pair", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
    .{ .name = "scores", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
};
const MOE15_OUT_OPS = [_]c.OperandDecl{
    .{ .name = "y", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
};
const node_moe15_s1_loader = pr3aHookNode("moe15_h4l_s1_n1024_k2048_loader", .source_loader, 0, .{ .in = VT_BF16, .out = VT_BF16 }, &MOE15_S1_IN_OPS, "Hint4lMoeS1N1024K2048Loader", "fusion/pr3a_hint4l_moe_core.qkh.hpp");
const node_moe15_s2_loader = pr3aHookNode("moe15_h4l_s2_n2048_k512_loader", .source_loader, 0, .{ .in = VT_BF16, .out = VT_BF16 }, &MOE15_S2_IN_OPS, "Hint4lMoeS2N2048K512I2Loader", "fusion/pr3a_hint4l_moe_core.qkh.hpp");
const node_moe15_store = pr3aHookNode("moe15_h4l_store", .hook_epilogue, 1, .{ .in = VT_BF16, .out = VT_BF16 }, &MOE15_OUT_OPS, "Hint4lMoeStore", "fusion/pr3a_hint4l_moe_core.qkh.hpp");

pub const graph_qwen4_moe15_h4l_s1_n1024_k2048 = makePr3aMapGraph("qwen4_moe15_h4l_s1_n1024_k2048", "Hint4lMoeS1Core", "fusion/pr3a_hint4l_moe_core.qkh.hpp", &PR3A_NO_SCALARS, &node_moe15_s1_loader, &node_moe15_store, 10, 2);
pub const graph_qwen4_moe15_h4l_s2_n2048_k512_r2 = makePr3aMapGraph("qwen4_moe15_h4l_s2_n2048_k512_r2", "Hint4lMoeS2Reuse2Core", "fusion/pr3a_hint4l_moe_core.qkh.hpp", &PR3A_NO_SCALARS, &node_moe15_s2_loader, &node_moe15_store, 12, 2);

pub const AotMatrixEntry = struct {
    graph: tree.Graph,
    math_order: c.MathOrder,
    backend: c.BackendKind,
    /// First-class kernel group tag; `contract.pipelineMathMode(math_order, group)` is the single
    /// owner of the compile `MathMode` (zero copied mode fields across matrix entries).
    group: c.KernelGroup,
};

// ── FUS-2 PR 1b: First 7 Non-Quantized `.fast_lossless` Class-A Rows ──
// Rows: DRF-04, DRF-05, DRF-06 (split/unified/ring), DRF-07 (ring_copy_sync/ring_export),
//       ATT-02, ATT-04, EPI-01.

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

const PR1B_IN_SLOT_BF16: c.SlotContract = .{
    .accepted_granularity = .element,
    .accepted_tiles = &TILE_1x64x16,
    .accepted_type_pairs = &.{ .{ .in = VT_BF16, .out = VT_F32 }, .{ .in = VT_F32, .out = VT_F32 } },
    .accepted_width_ratio = RATIO_1_1,
    .accepted_transforms = c.TransformSet.only_none,
    .available_context = FULL_CONTEXT,
    .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 4 },
    .supports_load_before_prologue = false,
};

const PR1B_STORE_SLOT_BF16: c.SlotContract = .{
    .accepted_granularity = .element,
    .accepted_tiles = &TILE_1x64x16,
    .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
    .accepted_width_ratio = RATIO_1_1,
    .accepted_transforms = c.TransformSet.only_none,
    .available_context = FULL_CONTEXT,
    .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 4 },
    .supports_load_before_prologue = false,
};

// DRF-04: MapCore + SplitGateUpSwigluLoader + StoreBf16HwElem
pub const node_split_gate_up_swiglu: tree.KernelNode = .{
    .id = "split_gate_up_swiglu",
    .contract = .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "gu", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "inter", .spec = .scalar_u32, .required = true },
        },
        .needs_context = .{ .row_idx = false, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "SplitGateUpSwigluLoader",
        .cpp_header = "fusion/drf04_hooks.qkh.hpp",
    },
    .cpu_ref = refMapCore,
    .impls = METAL_ONLY_BACKEND,
    .prologue = null,
    .epilogue = null,
};

pub const node_store_bf16_hw_elem: tree.KernelNode = .{
    .id = "store_bf16_hw_elem",
    .contract = .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "act", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = .{ .row_idx = false, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "StoreBf16HwElem",
        .cpp_header = "fusion/drf04_hooks.qkh.hpp",
    },
    .cpu_ref = refStoreBf16,
    .impls = ALL_BACKENDS,
    .prologue = null,
    .epilogue = null,
};

pub const graph_drf04_swiglu: tree.Graph = .{
    .single = .{
        .map = .{
            .id = "drf04_swiglu",
            .contract = graph_smoke_map_identity.single.map.contract,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .smem_bytes = 0,
            .minimal_metal_attrs = false,
            .cpu_ref = refMapCore,
            .impls = METAL_ONLY_BACKEND,
            .slots = .{
                .in = &node_split_gate_up_swiglu,
                .store = &node_store_bf16_hw_elem,
            },
            .slot_contracts = .{ .in = PR1B_IN_SLOT_BF16, .store = PR1B_STORE_SLOT_BF16 },
        },
    },
};

// EPI-01: Fwht256Core + (TransposedAttnGateLoader -> SplitmixSignHook) + StoreBf16RowElem
pub const node_transposed_attn_gate_loader: tree.KernelNode = .{
    .id = "transposed_attn_gate_loader",
    .contract = .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "attn_out", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "q_proj", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "q_stride", .spec = .scalar_u32, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = true },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "TransposedAttnGateLoader",
        .cpp_header = "fusion/drf04_hooks.qkh.hpp",
    },
    .cpu_ref = refMapCore,
    .impls = ALL_BACKENDS,
    .prologue = null,
    .epilogue = null,
};

pub const node_splitmix_sign_hook: tree.KernelNode = .{
    .id = "splitmix_sign_hook",
    .contract = .{
        .role = .hook_prologue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{},
        .needs_context = .{ .row_idx = false, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = true },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "SplitmixSignHook",
        .cpp_header = "fusion/fwht256_core.qkh.hpp",
    },
    .cpu_ref = refMapCore,
    .impls = ALL_BACKENDS,
    .prologue = &node_transposed_attn_gate_loader,
    .epilogue = null,
};

pub const node_store_bf16_row_elem: tree.KernelNode = .{
    .id = "store_bf16_row_elem",
    .contract = .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_rot", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = true, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = true },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "StoreBf16RowElem",
        .cpp_header = "fusion/fwht256_core.qkh.hpp",
    },
    .cpu_ref = refStoreBf16,
    .impls = ALL_BACKENDS,
    .prologue = null,
    .epilogue = null,
};

pub const graph_epi01_attn_gate_mul_rot: tree.Graph = .{
    .single = .{
        .map = .{
            .id = "epi01_attn_gate_mul_rot",
            .contract = .{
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
                    .{ .name = "h_count", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "Fwht256Core",
                .cpp_header = "fusion/fwht256_core.qkh.hpp",
            },
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .smem_bytes = 0,
            .minimal_metal_attrs = false,
            .cpu_ref = refMapCore,
            .impls = METAL_ONLY_BACKEND,
            .slots = .{
                .in = &node_splitmix_sign_hook,
                .store = &node_store_bf16_row_elem,
            },
            .slot_contracts = .{ .in = PR1B_IN_SLOT_BF16, .store = PR1B_STORE_SLOT_BF16 },
        },
    },
};

// ATT-04: RowQuantCore (out=f32, owns scales: f32) + PooledKLoader + StoreQuantI8 (out=i8, owns q_out: i8)
pub const node_pooled_k_loader: tree.KernelNode = .{
    .id = "pooled_k_loader",
    .contract = .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "PooledKLoader",
        .cpp_header = "fusion/row_quant_core.qkh.hpp",
    },
    .cpu_ref = refMapCore,
    .impls = ALL_BACKENDS,
    .prologue = null,
    .epilogue = null,
};

pub const node_store_quant_i8: tree.KernelNode = .{
    .id = "store_quant_i8",
    .contract = .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "q_out", .spec = .{ .buffer_rw = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "StoreQuantI8",
        .cpp_header = "fusion/row_quant_core.qkh.hpp",
    },
    .cpu_ref = refMapCore,
    .impls = ALL_BACKENDS,
    .prologue = null,
    .epilogue = null,
};

pub const graph_att04_row_quant_i8: tree.Graph = .{
    .single = .{
        .map = .{
            .id = "att04_row_quant_i8",
            .contract = .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .element,
                .supported_tiles = &TILE_1x64x16,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "scales", .spec = .{ .buffer_rw = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
                    .{ .name = "num_rows", .spec = .scalar_u32, .required = true },
                    .{ .name = "use_divide", .spec = .scalar_u32, .required = true },
                    .{ .name = "eps", .spec = .scalar_f32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "RowQuantCore",
                .cpp_header = "fusion/row_quant_core.qkh.hpp",
            },
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .smem_bytes = 0,
            .minimal_metal_attrs = false,
            .cpu_ref = refMapCore,
            .impls = ALL_BACKENDS,
            .slots = .{
                .in = &node_pooled_k_loader,
                .store = &node_store_quant_i8,
            },
            .slot_contracts = .{
                .in = PR1B_IN_SLOT_BF16,
                .store = .{
                    .accepted_granularity = .element,
                    .accepted_tiles = &TILE_1x64x16,
                    .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_I8 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = FULL_CONTEXT,
                    .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 2 },
                    .supports_load_before_prologue = false,
                },
            },
        },
    },
};

// DRF-05 & DRF-06: HeadNormRopeCore + PackedHeadLoader + {QkvSplitStore, KvSplitStore, KvUnifiedStore, KvRingStore}
const HEAD_NORM_ROPE_CONTRACT: c.NodeContract = .{
    .role = .core_map,
    .in_arity = 1,
    .out_arity = 1,
    .granularity = .element,
    .supported_tiles = &TILE_1x64x16,
    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
    .width_ratio = RATIO_1_1,
    .output_transform = .none,
    .operands = &.{
        .{ .name = "q_norm", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .col } }, .required = true },
        .{ .name = "k_norm", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .col } }, .required = true },
        .{ .name = "pos_arr", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        .{ .name = "hq", .spec = .scalar_u32, .required = true },
        .{ .name = "hkv", .spec = .scalar_u32, .required = true },
        .{ .name = "seq_len", .spec = .scalar_u32, .required = true },
        .{ .name = "head_dim", .spec = .scalar_u32, .required = true },
        .{ .name = "pos_is_array", .spec = .scalar_u32, .required = true },
        .{ .name = "trad", .spec = .scalar_u32, .required = true },
        .{ .name = "eps", .spec = .scalar_f32, .required = true },
        .{ .name = "log_theta", .spec = .scalar_f32, .required = true },
    },
    .needs_context = c.ContextMask.empty,
    .load_schedule = .default,
    .block_m = 1,
    .block_k = 1,
    .cpp_symbol = "HeadNormRopeCore",
    .cpp_header = "fusion/head_norm_rope_core.qkh.hpp",
};

pub const node_packed_head_loader: tree.KernelNode = .{
    .id = "packed_head_loader",
    .contract = .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "packed_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = true, .batch_idx = true, .group_idx = true, .lane_idx = false, .warp_idx = true, .row_len = true, .head_idx = true },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "PackedHeadLoader",
        .cpp_header = "fusion/head_norm_rope_core.qkh.hpp",
    },
    .cpu_ref = refMapCore,
    .impls = ALL_BACKENDS,
    .prologue = null,
    .epilogue = null,
};

pub const node_qkv_split_store: tree.KernelNode = .{
    .id = "qkv_split_store",
    .contract = .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "q_out", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "k_out", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "v_out", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = true, .batch_idx = true, .group_idx = true, .lane_idx = false, .warp_idx = true, .row_len = true, .head_idx = true },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "QkvSplitStore",
        .cpp_header = "fusion/head_norm_rope_core.qkh.hpp",
    },
    .cpu_ref = refStoreBf16,
    .impls = ALL_BACKENDS,
    .prologue = null,
    .epilogue = null,
};

pub const node_kv_split_store: tree.KernelNode = .{
    .id = "kv_split_store",
    .contract = .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "k_out", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "v_out", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = true, .row_len = true, .head_idx = true },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "KvSplitStore",
        .cpp_header = "fusion/head_norm_rope_core.qkh.hpp",
    },
    .cpu_ref = refStoreBf16,
    .impls = ALL_BACKENDS,
    .prologue = null,
    .epilogue = null,
};

pub const node_kv_unified_store: tree.KernelNode = .{
    .id = "kv_unified_store",
    .contract = .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "kv_out", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = true, .head_idx = true },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "KvUnifiedStore",
        .cpp_header = "fusion/head_norm_rope_core.qkh.hpp",
    },
    .cpu_ref = refStoreBf16,
    .impls = ALL_BACKENDS,
    .prologue = null,
    .epilogue = null,
};

pub const node_kv_ring_store: tree.KernelNode = .{
    .id = "kv_ring_store",
    .contract = .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "ring_meta", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
            .{ .name = "kv_ring", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = true, .head_idx = true },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "KvRingStore",
        .cpp_header = "fusion/head_norm_rope_core.qkh.hpp",
    },
    .cpu_ref = refStoreBf16,
    .impls = ALL_BACKENDS,
    .prologue = null,
    .epilogue = null,
};

pub const graph_drf05_qkv_norm_rope: tree.Graph = .{
    .single = .{
        .map = .{
            .id = "drf05_qkv_norm_rope",
            .contract = HEAD_NORM_ROPE_CONTRACT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .smem_bytes = 0,
            .minimal_metal_attrs = false,
            .cpu_ref = refMapCore,
            .impls = METAL_ONLY_BACKEND,
            .slots = .{ .in = &node_packed_head_loader, .store = &node_qkv_split_store },
            .slot_contracts = .{ .in = PR1B_IN_SLOT_BF16, .store = PR1B_STORE_SLOT_BF16 },
        },
    },
};

pub const graph_drf06_kv_norm_rope_split: tree.Graph = .{
    .single = .{
        .map = .{
            .id = "drf06_kv_norm_rope_split",
            .contract = HEAD_NORM_ROPE_CONTRACT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .smem_bytes = 0,
            .minimal_metal_attrs = false,
            .cpu_ref = refMapCore,
            .impls = METAL_ONLY_BACKEND,
            .slots = .{ .in = &node_packed_head_loader, .store = &node_kv_split_store },
            .slot_contracts = .{ .in = PR1B_IN_SLOT_BF16, .store = PR1B_STORE_SLOT_BF16 },
        },
    },
};

pub const graph_drf06_kv_norm_rope_unified: tree.Graph = .{
    .single = .{
        .map = .{
            .id = "drf06_kv_norm_rope_unified",
            .contract = HEAD_NORM_ROPE_CONTRACT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .smem_bytes = 0,
            .minimal_metal_attrs = false,
            .cpu_ref = refMapCore,
            .impls = METAL_ONLY_BACKEND,
            .slots = .{ .in = &node_packed_head_loader, .store = &node_kv_unified_store },
            .slot_contracts = .{ .in = PR1B_IN_SLOT_BF16, .store = PR1B_STORE_SLOT_BF16 },
        },
    },
};

pub const graph_drf06_kv_norm_rope_ring: tree.Graph = .{
    .single = .{
        .map = .{
            .id = "drf06_kv_norm_rope_ring",
            .contract = HEAD_NORM_ROPE_CONTRACT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .smem_bytes = 0,
            .minimal_metal_attrs = false,
            .cpu_ref = refMapCore,
            .impls = METAL_ONLY_BACKEND,
            .slots = .{ .in = &node_packed_head_loader, .store = &node_kv_ring_store },
            .slot_contracts = .{ .in = PR1B_IN_SLOT_BF16, .store = PR1B_STORE_SLOT_BF16 },
        },
    },
};

// ATT-02: IdxQNormRopeCore + IdxQHeadLoader + TransposedHeadStore
pub const node_idx_q_head_loader: tree.KernelNode = .{
    .id = "idx_q_head_loader",
    .contract = .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "qk_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "qk_stride", .spec = .scalar_u32, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = true },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "IdxQHeadLoader",
        .cpp_header = "fusion/head_norm_rope_core.qkh.hpp",
    },
    .cpu_ref = refMapCore,
    .impls = ALL_BACKENDS,
    .prologue = null,
    .epilogue = null,
};

pub const node_transposed_head_store: tree.KernelNode = .{
    .id = "transposed_head_store",
    .contract = .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "idx_q_out", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = true },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "TransposedHeadStore",
        .cpp_header = "fusion/head_norm_rope_core.qkh.hpp",
    },
    .cpu_ref = refStoreBf16,
    .impls = ALL_BACKENDS,
    .prologue = null,
    .epilogue = null,
};

pub const graph_att02_idx_q_norm_rope: tree.Graph = .{
    .single = .{
        .map = .{
            .id = "att02_idx_q_norm_rope",
            .contract = .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .element,
                .supported_tiles = &TILE_1x64x16,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "q_norm", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .col } }, .required = true },
                    .{ .name = "pos_arr", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
                    .{ .name = "n_q", .spec = .scalar_u32, .required = true },
                    .{ .name = "rope_dims", .spec = .scalar_u32, .required = true },
                    .{ .name = "use_offset", .spec = .scalar_u32, .required = true },
                    .{ .name = "offset", .spec = .scalar_i32, .required = true },
                    .{ .name = "rope_theta", .spec = .scalar_f32, .required = true },
                    .{ .name = "eps", .spec = .scalar_f32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "IdxQNormRopeCore",
                .cpp_header = "fusion/head_norm_rope_core.qkh.hpp",
            },
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .smem_bytes = 0,
            .minimal_metal_attrs = false,
            .cpu_ref = refMapCore,
            .impls = METAL_ONLY_BACKEND,
            .slots = .{ .in = &node_idx_q_head_loader, .store = &node_transposed_head_store },
            .slot_contracts = .{ .in = PR1B_IN_SLOT_BF16, .store = PR1B_STORE_SLOT_BF16 },
        },
    },
};

// DRF-07 / DRF-06 ring copy: RingCopyCore + single-mode raw-BF16 loaders + RingKvStore (-> optional DepSyncEpilogue out=i32)
const RING_COPY_CONTRACT: c.NodeContract = .{
    .role = .core_map,
    .in_arity = 1,
    .out_arity = 1,
    .granularity = .element,
    .supported_tiles = &TILE_1x64x16,
    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
    .width_ratio = RATIO_1_1,
    .output_transform = .none,
    .operands = &.{
        .{ .name = "ring_meta", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
        .{ .name = "d_dim", .spec = .scalar_u32, .required = true },
        .{ .name = "hkv", .spec = .scalar_u32, .required = true },
        .{ .name = "m_limit", .spec = .scalar_u32, .required = true },
        .{ .name = "ring_cap", .spec = .scalar_u32, .required = true },
        .{ .name = "mode", .spec = .scalar_u32, .required = true },
    },
    .needs_context = c.ContextMask.empty,
    .load_schedule = .default,
    .block_m = 1,
    .block_k = 1,
    .cpp_symbol = "RingCopyCore",
    .cpp_header = "fusion/drf07_hooks.qkh.hpp",
};

const RING_COPY_IN_SLOT: c.SlotContract = .{
    .accepted_granularity = .element,
    .accepted_tiles = &TILE_1x64x16,
    .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
    .accepted_width_ratio = RATIO_1_1,
    .accepted_transforms = c.TransformSet.only_none,
    .available_context = FULL_CONTEXT,
    .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 4 },
    .supports_load_before_prologue = true,
};

const RING_COPY_STORE_SLOT: c.SlotContract = .{
    .accepted_granularity = .element,
    .accepted_tiles = &TILE_1x64x16,
    .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
    .accepted_width_ratio = RATIO_1_1,
    .accepted_transforms = c.TransformSet.only_none,
    .available_context = FULL_CONTEXT,
    .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 4 },
    .supports_load_before_prologue = false,
};

const RING_COPY_STORE_SYNC_SLOT: c.SlotContract = .{
    .accepted_granularity = .element,
    .accepted_tiles = &TILE_1x64x16,
    .accepted_type_pairs = &.{ .{ .in = VT_BF16, .out = VT_BF16 }, .{ .in = VT_BF16, .out = VT_I32 } },
    .accepted_width_ratio = RATIO_1_1,
    .accepted_transforms = c.TransformSet.only_none,
    .available_context = FULL_CONTEXT,
    .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 4 },
    .supports_load_before_prologue = false,
};

fn ringLoaderContract(comptime sym: []const u8) c.NodeContract {
    return .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "src_kv", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = .{ .row_idx = false, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = true, .lane_idx = false, .warp_idx = false, .row_len = true, .head_idx = false },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = sym,
        .cpp_header = "fusion/drf07_hooks.qkh.hpp",
    };
}

pub const node_ring_kv_loader: tree.KernelNode = .{
    .id = "ring_kv_loader",
    .contract = ringLoaderContract("RingKvLoader"),
    .cpu_ref = refMapCore,
    .impls = ALL_BACKENDS,
    .prologue = null,
    .epilogue = null,
};

pub const node_ring_import_loader: tree.KernelNode = .{
    .id = "ring_import_loader",
    .contract = ringLoaderContract("RingPoolImportLoader"),
    .cpu_ref = refMapCore,
    .impls = ALL_BACKENDS,
    .prologue = null,
    .epilogue = null,
};

pub const node_ring_export_loader: tree.KernelNode = .{
    .id = "ring_export_loader",
    .contract = ringLoaderContract("RingPoolExportLoader"),
    .cpu_ref = refMapCore,
    .impls = ALL_BACKENDS,
    .prologue = null,
    .epilogue = null,
};

pub const node_ring_inplace_loader: tree.KernelNode = .{
    .id = "ring_inplace_loader",
    .contract = ringLoaderContract("RingWriteInplaceLoader"),
    .cpu_ref = refMapCore,
    .impls = ALL_BACKENDS,
    .prologue = null,
    .epilogue = null,
};

pub const node_dep_sync_epilogue: tree.KernelNode = .{
    .id = "dep_sync_epilogue",
    .contract = .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_I32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "dep", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
            .{ .name = "sync_out", .spec = .{ .buffer_rw = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = true },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "DepSyncEpilogue",
        .cpp_header = "fusion/drf07_hooks.qkh.hpp",
    },
    .cpu_ref = refMapCore,
    .impls = ALL_BACKENDS,
    .prologue = null,
    .epilogue = null,
};

pub const node_ring_kv_store: tree.KernelNode = .{
    .id = "ring_kv_store",
    .contract = .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "dst_kv", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = .{ .row_idx = false, .col_idx = true, .k_idx = false, .batch_idx = true, .group_idx = false, .lane_idx = true, .warp_idx = false, .row_len = true, .head_idx = false },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "RingKvStore",
        .cpp_header = "fusion/drf07_hooks.qkh.hpp",
    },
    .cpu_ref = refStoreBf16,
    .impls = ALL_BACKENDS,
    .prologue = null,
    .epilogue = null,
};

pub const node_ring_kv_store_with_sync: tree.KernelNode = .{
    .id = "ring_kv_store_sync",
    .contract = node_ring_kv_store.contract,
    .cpu_ref = refStoreBf16,
    .impls = ALL_BACKENDS,
    .prologue = null,
    .epilogue = &node_dep_sync_epilogue,
};

pub const graph_drf07_ring_copy_sync: tree.Graph = .{
    .single = .{
        .map = .{
            .id = "drf07_ring_copy_sync",
            .contract = RING_COPY_CONTRACT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .smem_bytes = 0,
            .minimal_metal_attrs = false,
            .cpu_ref = refMapCore,
            .impls = ALL_BACKENDS,
            .slots = .{ .in = &node_ring_kv_loader, .store = &node_ring_kv_store_with_sync },
            .slot_contracts = .{ .in = RING_COPY_IN_SLOT, .store = RING_COPY_STORE_SYNC_SLOT },
        },
    },
};

pub const graph_drf07_pool_import: tree.Graph = .{
    .single = .{
        .map = .{
            .id = "drf07_pool_import",
            .contract = RING_COPY_CONTRACT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .smem_bytes = 0,
            .minimal_metal_attrs = false,
            .cpu_ref = refMapCore,
            .impls = ALL_BACKENDS,
            .slots = .{ .in = &node_ring_import_loader, .store = &node_ring_kv_store_with_sync },
            .slot_contracts = .{ .in = RING_COPY_IN_SLOT, .store = RING_COPY_STORE_SYNC_SLOT },
        },
    },
};

pub const graph_drf07_ring_export: tree.Graph = .{
    .single = .{
        .map = .{
            .id = "drf07_ring_export",
            .contract = RING_COPY_CONTRACT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .smem_bytes = 0,
            .minimal_metal_attrs = false,
            .cpu_ref = refMapCore,
            .impls = ALL_BACKENDS,
            .slots = .{ .in = &node_ring_export_loader, .store = &node_ring_kv_store },
            .slot_contracts = .{ .in = RING_COPY_IN_SLOT, .store = RING_COPY_STORE_SLOT },
        },
    },
};

pub const graph_drf06_ring_write_inplace: tree.Graph = .{
    .single = .{
        .map = .{
            .id = "drf06_ring_write_inplace",
            .contract = RING_COPY_CONTRACT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .smem_bytes = 0,
            .minimal_metal_attrs = false,
            .cpu_ref = refMapCore,
            .impls = ALL_BACKENDS,
            .slots = .{ .in = &node_ring_inplace_loader, .store = &node_ring_kv_store_with_sync },
            .slot_contracts = .{ .in = RING_COPY_IN_SLOT, .store = RING_COPY_STORE_SYNC_SLOT },
        },
    },
};

// ── FUS-2 PR 2 Graphs: Sampling (SMP-05/06/07), Load-Time Format (MOE-19, HEAD-04), Cache (KIT-02) ──

const PR2_DTYPES = [_]c.DType{ .bool_, .float32, .bfloat16, .float16, .int8, .uint8, .uint32, .int32, .uint64 };
const PR2_VT: c.ValueTypeSet = .{ .dtypes = &PR2_DTYPES, .quants = &ALL_QUANTS };
const PR2_OPERAND_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = PR2_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS,
    .max_buffers = 28,
};
const PR2_CTX: c.ContextMask = .{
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
const VT_F16: c.ValueType = .{ .dtype = .float16 };
const VT_BOOL: c.ValueType = .{ .dtype = .bool_ };

fn pr2MapCoreContract(
    comptime sym: []const u8,
    comptime hdr: []const u8,
    comptime tp: c.TypePair,
    comptime ops: []const c.OperandDecl,
) c.NodeContract {
    return .{
        .role = .core_map,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{tp},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = ops,
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = sym,
        .cpp_header = hdr,
    };
}

fn pr2SlotContract(comptime pairs: []const c.TypePair, comptime max_bufs: u8) c.SlotContract {
    return .{
        .accepted_granularity = .element,
        .accepted_tiles = &TILE_1x64x16,
        .accepted_type_pairs = pairs,
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = true, .warp_idx = true, .row_len = true, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = PR2_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = max_bufs },
        .supports_load_before_prologue = false,
    };
}

fn pr2HookNode(
    comptime id: []const u8,
    comptime role: c.NodeRole,
    comptime in_arity: u8,
    comptime tp: c.TypePair,
    comptime ops: []const c.OperandDecl,
    comptime sym: []const u8,
    comptime hdr: []const u8,
    comptime next_hook: ?*const tree.KernelNode,
) tree.KernelNode {
    return .{
        .id = id,
        .contract = .{
            .role = role,
            .in_arity = in_arity,
            .out_arity = 1,
            .granularity = .element,
            .supported_tiles = &TILE_1x64x16,
            .type_pairs = &.{tp},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = ops,
            .needs_context = PR2_CTX,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 1,
            .cpp_symbol = sym,
            .cpp_header = hdr,
        },
        .cpu_ref = refMapCore,
        .impls = METAL_ONLY_BACKEND,
        .prologue = null,
        .epilogue = next_hook,
    };
}

fn makePr2MapGraph(
    comptime id: []const u8,
    comptime core_sym: []const u8,
    comptime core_hdr: []const u8,
    comptime core_tp: c.TypePair,
    comptime core_ops: []const c.OperandDecl,
    comptime smem_bytes: u32,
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
                .contract = pr2MapCoreContract(core_sym, core_hdr, core_tp, core_ops),
                .operand_constraints = PR2_OPERAND_CONSTRAINTS,
                .smem_bytes = smem_bytes,
                .minimal_metal_attrs = false,
                .cpu_ref = refMapCore,
                .impls = METAL_ONLY_BACKEND,
                .slots = .{ .in = loader, .store = store },
                .slot_contracts = .{
                    .in = pr2SlotContract(in_pairs, in_max_ops),
                    .store = pr2SlotContract(store_pairs, store_max_ops),
                },
            },
        },
    };
}

// ── KIT-02: Fused K+V 4D slice-update append (1 dispatch, uint4 D=256) ──
const node_kit02_loader = pr2HookNode(
    "kit02_kv_pair_loader_d256",
    .source_loader,
    0,
    .{ .in = VT_BF16, .out = VT_BF16 },
    &.{
        .{ .name = "k_new", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        .{ .name = "v_new", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    },
    "KvPairAppendLoaderD256",
    "fusion/pr2_kv_append_core.qkh.hpp",
    null,
);
const node_kit02_store = pr2HookNode(
    "kit02_kv_pair_store_d256",
    .hook_epilogue,
    1,
    .{ .in = VT_BF16, .out = VT_BF16 },
    &.{
        .{ .name = "k_cache", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        .{ .name = "v_cache", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    },
    "KvPairAppendStoreD256",
    "fusion/pr2_kv_append_core.qkh.hpp",
    null,
);
pub const graph_qwen4_kit02_kv_pair_append_d256: tree.Graph = makePr2MapGraph(
    "qwen4_kit02_kv_pair_append_d256",
    "KvPairAppendCore",
    "fusion/pr2_kv_append_core.qkh.hpp",
    .{ .in = VT_BF16, .out = VT_BF16 },
    &.{
        .{ .name = "bh_cnt", .spec = .scalar_u32, .required = true },
        .{ .name = "new_len", .spec = .scalar_u32, .required = true },
        .{ .name = "cap", .spec = .scalar_u32, .required = true },
        .{ .name = "seq_off", .spec = .scalar_u32, .required = true },
    },
    0,
    &node_kit02_loader,
    &node_kit02_store,
    &.{.{ .in = VT_BF16, .out = VT_BF16 }},
    4,
    &.{.{ .in = VT_BF16, .out = VT_BF16 }},
    4,
);

// ── MOE-19: HINT4L MoE -> INT8 unpack (UNPACK_V4=3, 8 KiB TG lut_u16) ──
const node_moe19_loader = pr2HookNode(
    "moe19_hint4l_g16_loader",
    .source_loader,
    0,
    .{ .in = VT_I8, .out = VT_I8 },
    &.{
        .{ .name = "w_packed", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        .{ .name = "mscales", .spec = .{ .buffer_ro = .{ .value_type = VT_U64, .addr_space = .device_global, .index_domain = .block } }, .required = true },
    },
    "Hint4lMoeG16Loader",
    "fusion/pr2_hint4l_unpack_core.qkh.hpp",
    null,
);
const node_moe19_store = pr2HookNode(
    "moe19_hint4l_store_i8",
    .hook_epilogue,
    1,
    .{ .in = VT_I8, .out = VT_I8 },
    &.{
        .{ .name = "q_out", .spec = .{ .buffer_wo = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    },
    "StoreHint4lMoeI8",
    "fusion/pr2_hint4l_unpack_core.qkh.hpp",
    null,
);
pub const graph_qwen4_moe19_unpack_hint4l_g16_v4_3: tree.Graph = makePr2MapGraph(
    "qwen4_moe19_unpack_hint4l_g16_v4_3",
    "Hint4lUnpackV43Core",
    "fusion/pr2_hint4l_unpack_core.qkh.hpp",
    .{ .in = VT_I8, .out = VT_I8 },
    &.{
        .{ .name = "total_chunks16", .spec = .scalar_u32, .required = true },
    },
    8192,
    &node_moe19_loader,
    &node_moe19_store,
    &.{.{ .in = VT_I8, .out = VT_I8 }},
    4,
    &.{.{ .in = VT_I8, .out = VT_I8 }},
    2,
);

// ── HEAD-04: HINT8 -> Q2-G64 & Q4-G64 block quantizer (comptime K=2048) ──
const HEAD04_IN_OPS = [_]c.OperandDecl{
    .{ .name = "w_q", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "w_s", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .block } }, .required = true },
};
const HEAD04_CORE_OPS = [_]c.OperandDecl{
    .{ .name = "n_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
};
const node_head04_q2_loader = pr2HookNode("head04_q2_k2048_loader", .source_loader, 0, .{ .in = VT_F16, .out = VT_F16 }, &HEAD04_IN_OPS, "Hint8Block64Q2K2048Loader", "fusion/pr2_block_quant_core.qkh.hpp", null);
const node_head04_q2_packed = pr2HookNode("head04_q2_packed_u8", .hook_epilogue, 1, .{ .in = VT_F16, .out = VT_U8 }, &.{.{ .name = "wq_q2", .spec = .{ .buffer_wo = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .block } }, .required = true }}, "StoreQ2PackedU8", "fusion/pr2_block_quant_core.qkh.hpp", null);
const node_head04_q2_scales = pr2HookNode("head04_q2_scales_f16", .hook_epilogue, 1, .{ .in = VT_F16, .out = VT_F16 }, &.{
    .{ .name = "ws_q2", .spec = .{ .buffer_wo = .{ .value_type = VT_F16, .addr_space = .device_global, .index_domain = .block } }, .required = true },
    .{ .name = "wb_q2", .spec = .{ .buffer_wo = .{ .value_type = VT_F16, .addr_space = .device_global, .index_domain = .block } }, .required = true },
}, "StoreQ2ScalesF16", "fusion/pr2_block_quant_core.qkh.hpp", &node_head04_q2_packed);

pub const graph_qwen4_head04_hint8_to_q2_g64_k2048: tree.Graph = makePr2MapGraph(
    "qwen4_head04_hint8_to_q2_g64_k2048",
    "BlockQuantConvCore",
    "fusion/pr2_block_quant_core.qkh.hpp",
    .{ .in = VT_F16, .out = VT_F16 },
    &HEAD04_CORE_OPS,
    0,
    &node_head04_q2_loader,
    &node_head04_q2_scales,
    &.{.{ .in = VT_F16, .out = VT_F16 }},
    4,
    &.{ .{ .in = VT_F16, .out = VT_F16 }, .{ .in = VT_F16, .out = VT_U8 } },
    4,
);

const node_head04_q4_loader = pr2HookNode("head04_q4_k2048_loader", .source_loader, 0, .{ .in = VT_F16, .out = VT_F16 }, &HEAD04_IN_OPS, "Hint8Block64Q4K2048Loader", "fusion/pr2_block_quant_core.qkh.hpp", null);
const node_head04_q4_packed = pr2HookNode("head04_q4_packed_u8", .hook_epilogue, 1, .{ .in = VT_F16, .out = VT_U8 }, &.{.{ .name = "wq_q4", .spec = .{ .buffer_wo = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .block } }, .required = true }}, "StoreQ4PackedU8", "fusion/pr2_block_quant_core.qkh.hpp", null);
const node_head04_q4_scales = pr2HookNode("head04_q4_scales_f16", .hook_epilogue, 1, .{ .in = VT_F16, .out = VT_F16 }, &.{
    .{ .name = "ws_q4", .spec = .{ .buffer_wo = .{ .value_type = VT_F16, .addr_space = .device_global, .index_domain = .block } }, .required = true },
}, "StoreQ4ScalesF16", "fusion/pr2_block_quant_core.qkh.hpp", &node_head04_q4_packed);

pub const graph_qwen4_head04_hint8_to_q4_g64_k2048: tree.Graph = makePr2MapGraph(
    "qwen4_head04_hint8_to_q4_g64_k2048",
    "BlockQuantConvCore",
    "fusion/pr2_block_quant_core.qkh.hpp",
    .{ .in = VT_F16, .out = VT_F16 },
    &HEAD04_CORE_OPS,
    0,
    &node_head04_q4_loader,
    &node_head04_q4_scales,
    &.{.{ .in = VT_F16, .out = VT_F16 }},
    4,
    &.{ .{ .in = VT_F16, .out = VT_F16 }, .{ .in = VT_F16, .out = VT_U8 } },
    4,
);

// ── SMP-05 / SMP-06 / SMP-07: Sampling tree kernels (served-shape comptime specialization) ──
const SMP_LOGITS_BF16_OPS = [_]c.OperandDecl{
    .{ .name = "logits", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "suppress", .spec = .{ .buffer_ro = .{ .value_type = VT_BOOL, .addr_space = .device_global, .index_domain = .col } }, .required = true },
    .{ .name = "lparams", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
};
const SMP_LOGITS_F32_OPS = [_]c.OperandDecl{
    .{ .name = "logits", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "suppress", .spec = .{ .buffer_ro = .{ .value_type = VT_BOOL, .addr_space = .device_global, .index_domain = .col } }, .required = true },
    .{ .name = "lparams", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
};
const SMP_NO_SCALARS = [_]c.OperandDecl{};

const node_smp_bf16_w1_m0 = pr2HookNode("smp_logits_bf16_w1_m0", .source_loader, 0, .{ .in = VT_F32, .out = VT_F32 }, &SMP_LOGITS_BF16_OPS, "SampleLogitsBf16W1M0Loader", "fusion/pr2_sampling_cores.qkh.hpp", null);
const node_smp_bf16_w8_m1 = pr2HookNode("smp_logits_bf16_w8_m1", .source_loader, 0, .{ .in = VT_F32, .out = VT_F32 }, &SMP_LOGITS_BF16_OPS, "SampleLogitsBf16W8M1Loader", "fusion/pr2_sampling_cores.qkh.hpp", null);
const node_smp_f32_w1_m0 = pr2HookNode("smp_logits_f32_w1_m0", .source_loader, 0, .{ .in = VT_F32, .out = VT_F32 }, &SMP_LOGITS_F32_OPS, "SampleLogitsF32W1M0Loader", "fusion/pr2_sampling_cores.qkh.hpp", null);
const node_smp_f32_w8_m1 = pr2HookNode("smp_logits_f32_w8_m1", .source_loader, 0, .{ .in = VT_F32, .out = VT_F32 }, &SMP_LOGITS_F32_OPS, "SampleLogitsF32W8M1Loader", "fusion/pr2_sampling_cores.qkh.hpp", null);

const node_smp05_store_ids = pr2HookNode("smp05_store_shard_ids", .hook_epilogue, 1, .{ .in = VT_F32, .out = VT_I32 }, &.{.{ .name = "shard_ids", .spec = .{ .buffer_wo = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .element } }, .required = true }}, "StoreShardIdsI32", "fusion/pr2_sampling_cores.qkh.hpp", null);
const node_smp05_store_vals = pr2HookNode("smp05_store_shard_vals", .hook_epilogue, 1, .{ .in = VT_F32, .out = VT_F32 }, &.{.{ .name = "shard_vals", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .element } }, .required = true }}, "StoreShardValsF32", "fusion/pr2_sampling_cores.qkh.hpp", &node_smp05_store_ids);

fn makeSmp05Graph(comptime id: []const u8, comptime loader: *const tree.KernelNode) tree.Graph {
    return makePr2MapGraph(
        id,
        "SamplingTopkShardCore",
        "fusion/pr2_sampling_cores.qkh.hpp",
        .{ .in = VT_F32, .out = VT_F32 },
        &SMP_NO_SCALARS,
        3056,
        loader,
        &node_smp05_store_vals,
        &.{.{ .in = VT_F32, .out = VT_F32 }},
        4,
        &.{ .{ .in = VT_F32, .out = VT_F32 }, .{ .in = VT_F32, .out = VT_I32 } },
        4,
    );
}

pub const graph_qwen4_smp05_bf16_w1_m0 = makeSmp05Graph("qwen4_smp05_bf16_w1_m0", &node_smp_bf16_w1_m0);
pub const graph_qwen4_smp05_bf16_w8_m1 = makeSmp05Graph("qwen4_smp05_bf16_w8_m1", &node_smp_bf16_w8_m1);
pub const graph_qwen4_smp05_f32_w1_m0 = makeSmp05Graph("qwen4_smp05_f32_w1_m0", &node_smp_f32_w1_m0);
pub const graph_qwen4_smp05_f32_w8_m1 = makeSmp05Graph("qwen4_smp05_f32_w8_m1", &node_smp_f32_w8_m1);

const SMP06_IN_OPS = [_]c.OperandDecl{
    .{ .name = "shard_vals", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "shard_ids", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "lparams", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
    .{ .name = "draft_toks", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
};
const node_smp06_w1_d0 = pr2HookNode("smp06_merge_w1_d0_loader", .source_loader, 0, .{ .in = VT_F32, .out = VT_F32 }, &SMP06_IN_OPS, "SampleMergeW1D0Loader", "fusion/pr2_sampling_cores.qkh.hpp", null);
const node_smp06_w8_d1 = pr2HookNode("smp06_merge_w8_d1_loader", .source_loader, 0, .{ .in = VT_F32, .out = VT_F32 }, &SMP06_IN_OPS, "SampleMergeW8D1Loader", "fusion/pr2_sampling_cores.qkh.hpp", null);
const node_smp06_store_ids = pr2HookNode("smp06_store_topk_ids", .hook_epilogue, 1, .{ .in = VT_F32, .out = VT_I32 }, &.{.{ .name = "topk_ids", .spec = .{ .buffer_wo = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .element } }, .required = true }}, "StoreMergeIdsI32", "fusion/pr2_sampling_cores.qkh.hpp", null);
const node_smp06_store_probs = pr2HookNode("smp06_store_topk_probs", .hook_epilogue, 1, .{ .in = VT_F32, .out = VT_F32 }, &.{
    .{ .name = "topk_probs", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "accept_p", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
}, "StoreMergeProbsF32", "fusion/pr2_sampling_cores.qkh.hpp", &node_smp06_store_ids);

fn makeSmp06Graph(comptime id: []const u8, comptime loader: *const tree.KernelNode) tree.Graph {
    return makePr2MapGraph(
        id,
        "SamplingTopkMergeCore",
        "fusion/pr2_sampling_cores.qkh.hpp",
        .{ .in = VT_F32, .out = VT_F32 },
        &SMP_NO_SCALARS,
        512,
        loader,
        &node_smp06_store_probs,
        &.{.{ .in = VT_F32, .out = VT_F32 }},
        4,
        &.{ .{ .in = VT_F32, .out = VT_F32 }, .{ .in = VT_F32, .out = VT_I32 } },
        4,
    );
}

pub const graph_qwen4_smp06_w1_d0 = makeSmp06Graph("qwen4_smp06_w1_d0", &node_smp06_w1_d0);
pub const graph_qwen4_smp06_w8_d1 = makeSmp06Graph("qwen4_smp06_w8_d1", &node_smp06_w8_d1);

const node_smp07_store_pmass = pr2HookNode("smp07_store_pmass", .hook_epilogue, 1, .{ .in = VT_F32, .out = VT_F32 }, &.{.{ .name = "pmass", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .element } }, .required = true }}, "StorePmassF32", "fusion/pr2_sampling_cores.qkh.hpp", null);

fn makeSmp07Graph(comptime id: []const u8, comptime loader: *const tree.KernelNode) tree.Graph {
    return makePr2MapGraph(
        id,
        "SamplingMassCore",
        "fusion/pr2_sampling_cores.qkh.hpp",
        .{ .in = VT_F32, .out = VT_F32 },
        &SMP_NO_SCALARS,
        128,
        loader,
        &node_smp07_store_pmass,
        &.{.{ .in = VT_F32, .out = VT_F32 }},
        4,
        &.{.{ .in = VT_F32, .out = VT_F32 }},
        2,
    );
}

pub const graph_qwen4_smp07_bf16_w1_m0 = makeSmp07Graph("qwen4_smp07_bf16_w1_m0", &node_smp_bf16_w1_m0);
pub const graph_qwen4_smp07_bf16_w8_m1 = makeSmp07Graph("qwen4_smp07_bf16_w8_m1", &node_smp_bf16_w8_m1);
pub const graph_qwen4_smp07_f32_w8_m1 = makeSmp07Graph("qwen4_smp07_f32_w8_m1", &node_smp_f32_w8_m1);

// ── FUS-2 PR 3b: MOE-02 (moeRouterTopK) & ATT-17 (qsaTailCommitBatch) ────────

const PR3B_NO_SCALARS = [_]c.OperandDecl{};

// MOE-02: router softmax top-K (no gate, 1056 B SMEM; with gate, 1088 B SMEM)
const MOE02_IN_OPS = [_]c.OperandDecl{
    .{ .name = "logits", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
};
const MOE02_GATE_IN_OPS = [_]c.OperandDecl{
    .{ .name = "logits", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
    .{ .name = "gx", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
    .{ .name = "gw", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .col } }, .required = true },
};
const MOE02_INDS_OPS = [_]c.OperandDecl{
    .{ .name = "inds", .spec = .{ .buffer_wo = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
};
const MOE02_SCORES_OPS = [_]c.OperandDecl{
    .{ .name = "scores", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
};
const MOE02_GATE_SCORES_OPS = [_]c.OperandDecl{
    .{ .name = "scores", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
    .{ .name = "glogit", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
};
const node_moe02_loader = pr2HookNode("moe02_router_softmax_loader", .source_loader, 0, .{ .in = VT_BF16, .out = VT_BF16 }, &MOE02_IN_OPS, "MoeRouterSoftmaxLoader", "fusion/pr3b_moe_router_core.qkh.hpp", null);
const node_moe02_store_inds = pr2HookNode("moe02_router_store_inds", .hook_epilogue, 1, .{ .in = VT_BF16, .out = VT_U32 }, &MOE02_INDS_OPS, "MoeRouterStoreInds", "fusion/pr3b_moe_router_core.qkh.hpp", null);
const node_moe02_store = pr2HookNode("moe02_router_store", .hook_epilogue, 1, .{ .in = VT_BF16, .out = VT_BF16 }, &MOE02_SCORES_OPS, "MoeRouterStore", "fusion/pr3b_moe_router_core.qkh.hpp", &node_moe02_store_inds);
const node_moe02_gate_loader = pr2HookNode("moe02_router_softmax_gate_loader", .source_loader, 0, .{ .in = VT_BF16, .out = VT_BF16 }, &MOE02_GATE_IN_OPS, "MoeRouterSoftmaxGateLoader", "fusion/pr3b_moe_router_core.qkh.hpp", null);
const node_moe02_gate_store = pr2HookNode("moe02_router_gate_store", .hook_epilogue, 1, .{ .in = VT_BF16, .out = VT_BF16 }, &MOE02_GATE_SCORES_OPS, "MoeRouterGateStore", "fusion/pr3b_moe_router_core.qkh.hpp", &node_moe02_store_inds);

fn makePr3bMapGraph(
    comptime id: []const u8,
    comptime core_sym: []const u8,
    comptime core_hdr: []const u8,
    comptime core_tp: c.TypePair,
    comptime core_ops: []const c.OperandDecl,
    comptime smem_bytes: u32,
    comptime loader: *const tree.KernelNode,
    comptime store: *const tree.KernelNode,
    comptime in_pairs: []const c.TypePair,
    comptime in_max_ops: u8,
    comptime store_pairs: []const c.TypePair,
    comptime store_max_ops: u8,
) tree.Graph {
    var g = makePr2MapGraph(id, core_sym, core_hdr, core_tp, core_ops, smem_bytes, loader, store, in_pairs, in_max_ops, store_pairs, store_max_ops);
    g.single.map.minimal_metal_attrs = true;
    return g;
}

pub const graph_qwen4_moe02_router_topk_e256_k8 = makePr3bMapGraph(
    "qwen4_moe02_router_topk_e256_k8",
    "MoeRouterTopKCore",
    "fusion/pr3b_moe_router_core.qkh.hpp",
    .{ .in = VT_BF16, .out = VT_BF16 },
    &PR3B_NO_SCALARS,
    1056,
    &node_moe02_loader,
    &node_moe02_store,
    &.{.{ .in = VT_BF16, .out = VT_BF16 }},
    2,
    &.{ .{ .in = VT_BF16, .out = VT_BF16 }, .{ .in = VT_BF16, .out = VT_U32 } },
    4,
);
pub const graph_qwen4_moe02_router_topk_gate_e256_k8_gk2048 = makePr3bMapGraph(
    "qwen4_moe02_router_topk_gate_e256_k8_gk2048",
    "MoeRouterTopKGateCore",
    "fusion/pr3b_moe_router_core.qkh.hpp",
    .{ .in = VT_BF16, .out = VT_BF16 },
    &PR3B_NO_SCALARS,
    1088,
    &node_moe02_gate_loader,
    &node_moe02_gate_store,
    &.{.{ .in = VT_BF16, .out = VT_BF16 }},
    4,
    &.{ .{ .in = VT_BF16, .out = VT_BF16 }, .{ .in = VT_BF16, .out = VT_U32 } },
    4,
);

// ATT-17: qsaTailCommitBatch (26 RO buffers + 2 WO buffers = 28 <= 31, 0 B SMEM, 0 scalars)
const ATT17_IN_OPS = [_]c.OperandDecl{
    .{ .name = "raw_k_all", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "meta", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
    .{ .name = "tail0", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "tail1", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "tail2", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "tail3", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "tail4", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "tail5", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "tail6", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "tail7", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "tail8", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "tail9", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "tail10", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "tail11", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "tail12", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "tail13", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "tail14", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "tail15", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "tail16", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "tail17", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "tail18", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "tail19", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "tail20", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "tail21", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "tail22", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "tail23", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
};
const ATT17_OUT_OPS = [_]c.OperandDecl{
    .{ .name = "full_k_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    .{ .name = "new_tails_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
};
const node_att17_loader = pr2HookNode("att17_tail_commit_loader", .source_loader, 0, .{ .in = VT_BF16, .out = VT_BF16 }, &ATT17_IN_OPS, "TailCommitBatchLoader", "fusion/pr3b_qsa_tail_commit_core.qkh.hpp", null);
const node_att17_store = pr2HookNode("att17_tail_commit_store", .hook_epilogue, 1, .{ .in = VT_BF16, .out = VT_BF16 }, &ATT17_OUT_OPS, "TailCommitBatchStore", "fusion/pr3b_qsa_tail_commit_core.qkh.hpp", null);

pub const graph_qwen4_att17_qsa_tail_commit_batch_d128_r4 = makePr3bMapGraph(
    "qwen4_att17_qsa_tail_commit_batch_d128_r4",
    "TailCommitBatchCore",
    "fusion/pr3b_qsa_tail_commit_core.qkh.hpp",
    .{ .in = VT_BF16, .out = VT_BF16 },
    &PR3B_NO_SCALARS,
    0,
    &node_att17_loader,
    &node_att17_store,
    &.{.{ .in = VT_BF16, .out = VT_BF16 }},
    26,
    &.{.{ .in = VT_BF16, .out = VT_BF16 }},
    2,
);

/// Graphs with complete portable device core + hook `.qkh.hpp` implementations emitted by
/// `qs-fusion-gen --device-msl` into the build-time generated `qs_fusion_generated` module.
pub const DEVICE_SMOKE_GRAPHS = [_]AotMatrixEntry{
    .{ .graph = graph_smoke_map_identity, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_smoke_map_scaled, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_smoke_rope_empty, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_nax_gemm_i8_b256f_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_nax_gemm_i8_b256f_128x64_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_nax_gemm_i8_b256f_128x64_n9856_k2048_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_nax_gemm_i8_b256f_64x128_n12288_k2048_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_nax_gemm_i8_br_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_nax_gemm_i8_br_n2048_k4096_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_nax_gemm_i8_b256f_splitk2, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_nax_gemm_i8_swiglu_fwht_quant, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_nax_gemm_i8_swiglu_fwht_quant_i1024_k2048, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_nax_gemm_i8_narrow_b256f_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_nax_gemm_i8_narrow_m16_bn64_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_nax_gemm_i8_narrow_m16_bn32_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_nax_gemm_i8_narrow_m16_bn64_xsbm_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_nax_gemm_i8_narrow_m16_bn32_xsbm_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_nax_w8a16_b256f_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_nax_w8a16_b256f_bn32_ks4_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_nax_int8_gemm_hint4l_g16_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_hint8_packed_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_q8_0_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_hint4l_g16_residual_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_b256f_bias_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_hint4m_g32_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_mxfp4_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_i8_b256f_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_i8_b256f_scatter_f32, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_hint4l_g16_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_hint4l_g16_scatter_f32, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_hint4m_g32_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_hint8_packed_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_mxfp4_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_mxfp4_scatter_f32, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_i8_b256f_m1_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_i8_b256f_m4_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_hint8_packed_m1_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_hint4l_g16_m1_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_hint4l_g16_m1_residual_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_hint4m_g32_m1_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_mxfp4_m1_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_drf04_swiglu, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_epi01_attn_gate_mul_rot, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_att04_row_quant_i8, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_drf05_qkv_norm_rope, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_drf06_kv_norm_rope_split, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_drf06_kv_norm_rope_unified, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_drf06_kv_norm_rope_ring, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_att02_idx_q_norm_rope, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_drf07_ring_copy_sync, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_drf07_pool_import, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_drf07_ring_export, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_drf06_ring_write_inplace, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_kit02_kv_pair_append_d256, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_moe19_unpack_hint4l_g16_v4_3, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_head04_hint8_to_q2_g64_k2048, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_head04_hint8_to_q4_g64_k2048, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_smp05_bf16_w1_m0, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_smp05_bf16_w8_m1, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_smp05_f32_w1_m0, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_smp05_f32_w8_m1, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_smp06_w1_d0, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_smp06_w8_d1, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_smp07_bf16_w1_m0, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_smp07_bf16_w8_m1, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_smp07_f32_w8_m1, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_rotate_k1024, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_rotate_k2048, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_rotate_k4096, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_gemv_qkvi_m1, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_gemv_qkvi_m8, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_gemv_qkvi_m16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_gemv_qkvz_m1, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_gemv_qkvz_m8, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_gemv_qkvz_m16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_gemv_oproj_m1, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_gemv_oproj_m8, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_gemv_oproj_m16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_gemv_oproj_rf_m1, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_gemv_oproj_rf_m8, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_gemv_ple_kv_m1, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_gemv_ple_kv_m8, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_gemv_ple_kv_m16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_gemv_mtp_fc_m1, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_gemv_mtp_fc_m2, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_moe06_stage1_b256_n1024_k2048_tk8, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_moe15_h4l_s1_n1024_k2048, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_moe15_h4l_s2_n2048_k512_r2, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_moe02_router_topk_e256_k8, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_moe02_router_topk_gate_e256_k8_gk2048, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_att17_qsa_tail_commit_batch_d128_r4, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_x1_fwht256_quant_i8, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_x2_row_prepass_rmsnorm, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_x3_tee_store, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_x3_horizontal_sibling, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_x4_indexed_gather_scatter, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_x5_grouped_combine, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_x8_route_histogram, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_x9_fixed_point_scatter, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_x11_tree_window_mask, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_x12_causal_conv_stencil, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_x13_dual_stream_loader, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_x14_row_argmax, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_x15_bounded_topk, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_x16_int8_per_channel, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_nax_bf16_gemm_nt_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_gemm_nn_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_gemm_q4_g64_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_gemm_q8_g64_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_gemm_q2_g64_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_gemm_nt_residual_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_gemm_nt_bias_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_gemm_q4_g64_residual_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_gemm_q4_g64_silu_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_gemm_fp8_e4m3_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_gemm_q4_0_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_gemm_q8_0_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_gemm_mxfp4_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_gemm_fp8_b128_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_narrow_nt_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_narrow_nt_residual_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_narrow_q4_g64_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_narrow_q4_g64_silu_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_narrow_fp8_b128_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_narrow_mxfp4_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_moe_nt_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_moe_nt_scatter_f32, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_moe_q4_g64_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_moe_q4_g64_scatter_f32, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_moe_fp8_b128_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_moe_mxfp4_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_moe_mxfp4_scatter_f32, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
};

/// Single-source Phase 1 AOT build matrix (strictly `.fast_lossless`; `.mlx` entries require
/// OpContract unfused output dtypes and verdict-ledger parity evidence).
/// `qs-fusion-gen --all` consumes this table directly to emit all headers and `all_matrix_headers.hpp`.
pub const PHASE1_AOT_MATRIX = [_]AotMatrixEntry{
    .{ .graph = graph_down_proj_hint8_residual, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_down_proj_hint8_residual, .math_order = .fast_lossless, .backend = .cuda, .group = .smoke },
    .{ .graph = graph_down_proj_hint8_residual, .math_order = .fast_lossless, .backend = .hip, .group = .smoke },
    .{ .graph = graph_down_proj_hint8_residual, .math_order = .fast_lossless, .backend = .rdna4_hsa, .group = .smoke },
    .{ .graph = graph_map_hint8_to_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_map_hint8_to_bf16, .math_order = .fast_lossless, .backend = .cuda, .group = .smoke },
    .{ .graph = graph_linear_rms_scale, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_linear_rms_scale, .math_order = .fast_lossless, .backend = .cuda, .group = .smoke },
    .{ .graph = graph_linear_down_residual, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_linear_down_residual, .math_order = .fast_lossless, .backend = .rdna4_hsa, .group = .smoke },
    .{ .graph = graph_rope_append_kv, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_rope_append_kv, .math_order = .fast_lossless, .backend = .hip, .group = .smoke },
    .{ .graph = graph_smoke_map_identity, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_smoke_map_identity, .math_order = .fast_lossless, .backend = .cuda, .group = .smoke },
    .{ .graph = graph_smoke_map_scaled, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_smoke_map_scaled, .math_order = .fast_lossless, .backend = .cuda, .group = .smoke },
    .{ .graph = graph_smoke_rope_empty, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_smoke_rope_empty, .math_order = .fast_lossless, .backend = .cuda, .group = .smoke },
    .{ .graph = graph_nax_gemm_i8_b256f_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_nax_gemm_i8_b256f_128x64_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_nax_gemm_i8_b256f_128x64_n9856_k2048_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_nax_gemm_i8_b256f_64x128_n12288_k2048_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_nax_gemm_i8_br_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_nax_gemm_i8_br_n2048_k4096_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_nax_gemm_i8_b256f_splitk2, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_nax_gemm_i8_swiglu_fwht_quant, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_nax_gemm_i8_swiglu_fwht_quant_i1024_k2048, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_nax_gemm_i8_narrow_b256f_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_nax_gemm_i8_narrow_m16_bn64_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_nax_gemm_i8_narrow_m16_bn32_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_nax_gemm_i8_narrow_m16_bn64_xsbm_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_nax_gemm_i8_narrow_m16_bn32_xsbm_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_nax_w8a16_b256f_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_nax_w8a16_b256f_bn32_ks4_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_nax_int8_gemm_hint4l_g16_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_hint8_packed_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_q8_0_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_hint4l_g16_residual_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_b256f_bias_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_hint4m_g32_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemm_mxfp4_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_i8_b256f_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_i8_b256f_scatter_f32, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_hint4l_g16_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_hint4l_g16_scatter_f32, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_hint4m_g32_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_hint8_packed_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_mxfp4_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_moe_mxfp4_scatter_f32, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_i8_b256f_m1_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_i8_b256f_m4_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_hint8_packed_m1_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_hint4l_g16_m1_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_hint4l_g16_m1_residual_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_hint4m_g32_m1_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_nax_int8_gemv_mxfp4_m1_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_int8 },
    .{ .graph = graph_drf04_swiglu, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_epi01_attn_gate_mul_rot, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_att04_row_quant_i8, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_drf05_qkv_norm_rope, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_drf06_kv_norm_rope_split, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_drf06_kv_norm_rope_unified, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_drf06_kv_norm_rope_ring, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_att02_idx_q_norm_rope, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_drf07_ring_copy_sync, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_drf07_pool_import, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_drf07_ring_export, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_drf06_ring_write_inplace, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_kit02_kv_pair_append_d256, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_moe19_unpack_hint4l_g16_v4_3, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_head04_hint8_to_q2_g64_k2048, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_head04_hint8_to_q4_g64_k2048, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_smp05_bf16_w1_m0, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_smp05_bf16_w8_m1, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_smp05_f32_w1_m0, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_smp05_f32_w8_m1, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_smp06_w1_d0, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_smp06_w8_d1, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_smp07_bf16_w1_m0, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_smp07_bf16_w8_m1, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_smp07_f32_w8_m1, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_rotate_k1024, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_rotate_k2048, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_rotate_k4096, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_gemv_qkvi_m1, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_gemv_qkvi_m8, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_gemv_qkvi_m16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_gemv_qkvz_m1, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_gemv_qkvz_m8, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_gemv_qkvz_m16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_gemv_oproj_m1, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_gemv_oproj_m8, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_gemv_oproj_m16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_gemv_oproj_rf_m1, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_gemv_oproj_rf_m8, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_gemv_ple_kv_m1, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_gemv_ple_kv_m8, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_gemv_ple_kv_m16, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_gemv_mtp_fc_m1, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_lin01_gemv_mtp_fc_m2, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_moe06_stage1_b256_n1024_k2048_tk8, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_moe15_h4l_s1_n1024_k2048, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_moe15_h4l_s2_n2048_k512_r2, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_moe02_router_topk_e256_k8, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_moe02_router_topk_gate_e256_k8_gk2048, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    .{ .graph = graph_qwen4_att17_qsa_tail_commit_batch_d128_r4, .math_order = .fast_lossless, .backend = .metal, .group = .qwen4 },
    // Class-B Fusion Extensions X1-X5 — portable across Metal, CUDA, HIP, RDNA4
    .{ .graph = graph_x1_fwht256_quant_i8, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_x1_fwht256_quant_i8, .math_order = .fast_lossless, .backend = .cuda, .group = .smoke },
    .{ .graph = graph_x2_row_prepass_rmsnorm, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_x2_row_prepass_rmsnorm, .math_order = .fast_lossless, .backend = .cuda, .group = .smoke },
    .{ .graph = graph_x3_tee_store, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_x3_tee_store, .math_order = .fast_lossless, .backend = .cuda, .group = .smoke },
    .{ .graph = graph_x3_horizontal_sibling, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_x3_horizontal_sibling, .math_order = .fast_lossless, .backend = .cuda, .group = .smoke },
    .{ .graph = graph_x4_indexed_gather_scatter, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_x4_indexed_gather_scatter, .math_order = .fast_lossless, .backend = .cuda, .group = .smoke },
    .{ .graph = graph_x5_grouped_combine, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_x5_grouped_combine, .math_order = .fast_lossless, .backend = .cuda, .group = .smoke },
    // Class-B Fusion Extensions X8, X9, X11-X16 — Metal-only until non-Metal execution exists
    .{ .graph = graph_x8_route_histogram, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_x9_fixed_point_scatter, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_x11_tree_window_mask, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_x12_causal_conv_stencil, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_x13_dual_stream_loader, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_x14_row_argmax, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_x15_bounded_topk, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_x16_int8_per_channel, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },

    // Composable NAX BF16 MatmulCore (quickgroup-nax-bf16, Metal 4.0 only)
    .{ .graph = graph_nax_bf16_gemm_nt_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_gemm_nn_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_gemm_q4_g64_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_gemm_q8_g64_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_gemm_q2_g64_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_gemm_nt_residual_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_gemm_nt_bias_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_gemm_q4_g64_residual_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_gemm_q4_g64_silu_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_gemm_fp8_e4m3_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_gemm_q4_0_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_gemm_q8_0_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_gemm_mxfp4_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_gemm_fp8_b128_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_narrow_nt_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_narrow_nt_residual_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_narrow_q4_g64_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_narrow_q4_g64_silu_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_narrow_fp8_b128_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_narrow_mxfp4_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_moe_nt_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_moe_nt_scatter_f32, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_moe_q4_g64_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_moe_q4_g64_scatter_f32, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_moe_fp8_b128_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_moe_mxfp4_bf16, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
    .{ .graph = graph_nax_bf16_moe_mxfp4_scatter_f32, .math_order = .fast_lossless, .backend = .metal, .group = .nax_bf16 },
};

pub fn graphRootId(graph: tree.Graph) []const u8 {
    return switch (graph) {
        .single => |r| r.id(),
        .two_stage => |ts| ts.id,
        .horizontal => |h| h.id,
    };
}

/// Comptime lookup of a device graph's `KernelGroup` by graph root ID (single source of truth).
pub fn graphGroup(comptime root_id: []const u8) c.KernelGroup {
    @setEvalBranchQuota(20_000);
    return comptime blk: {
        @setEvalBranchQuota(20_000);
        for (DEVICE_SMOKE_GRAPHS) |entry| {
            if (std.mem.eql(u8, graphRootId(entry.graph), root_id)) {
                break :blk entry.group;
            }
        }
        @compileError("graph root id not found in DEVICE_SMOKE_GRAPHS: " ++ root_id);
    };
}

// Comptime proof that every Phase 1 AOT matrix entry satisfies all Phase 1 rules & backend
// availability, and that every DEVICE_SMOKE_GRAPHS entry agrees on `.group` with PHASE1_AOT_MATRIX.
comptime {
    @setEvalBranchQuota(1_500_000);
    for (PHASE1_AOT_MATRIX) |entry| {
        _ = tree.assertValidGraph(entry.graph, entry.math_order, entry.backend);
    }
    for (DEVICE_SMOKE_GRAPHS) |dev_entry| {
        const dev_id = graphRootId(dev_entry.graph);
        var found = false;
        for (PHASE1_AOT_MATRIX) |aot_entry| {
            if (std.mem.eql(u8, graphRootId(aot_entry.graph), dev_id) and aot_entry.backend == dev_entry.backend) {
                if (aot_entry.group != dev_entry.group) {
                    @compileError("KernelGroup mismatch between DEVICE_SMOKE_GRAPHS and PHASE1_AOT_MATRIX for " ++ dev_id);
                }
                found = true;
            }
        }
        if (!found) {
            @compileError("DEVICE_SMOKE_GRAPHS entry missing from PHASE1_AOT_MATRIX: " ++ dev_id);
        }
    }
}

pub const DownProjHint8Params = params.HostParamsType(graph_down_proj_hint8_residual.single);
pub const MapHint8Params = params.HostParamsType(graph_map_hint8_to_bf16.single);
pub const LinearRmsScaleParams = params.HostParamsType(graph_linear_rms_scale.single);
pub const LinearDownResidualParams = params.HostParamsType(graph_linear_down_residual.single);
pub const RopeAppendKvParams = params.HostParamsType(graph_rope_append_kv.single);
pub const SmokeMapIdentityParams = params.HostParamsType(graph_smoke_map_identity.single);
pub const SmokeMapScaledParams = params.HostParamsType(graph_smoke_map_scaled.single);
pub const SmokeRopeEmptyParams = params.HostParamsType(graph_smoke_rope_empty.single);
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
pub const NaxInt8MoeParams = params.HostParamsType(graph_nax_int8_moe_i8_b256f_bf16.single);
pub const NaxInt8GemvParams = params.HostParamsType(graph_nax_int8_gemv_i8_b256f_m1_bf16.single);
pub const Drf04SwigluParams = params.HostParamsType(graph_drf04_swiglu.single);
pub const Drf05QkvNormRopeParams = params.HostParamsType(graph_drf05_qkv_norm_rope.single);
pub const Drf06KvNormRopeSplitParams = params.HostParamsType(graph_drf06_kv_norm_rope_split.single);
pub const Drf06KvNormRopeUnifiedParams = params.HostParamsType(graph_drf06_kv_norm_rope_unified.single);
pub const Drf06KvNormRopeRingParams = params.HostParamsType(graph_drf06_kv_norm_rope_ring.single);
pub const Drf07RingCopySyncParams = params.HostParamsType(graph_drf07_ring_copy_sync.single);
pub const Drf07PoolImportParams = params.HostParamsType(graph_drf07_pool_import.single);
pub const Drf07RingExportParams = params.HostParamsType(graph_drf07_ring_export.single);
pub const Drf06RingWriteInplaceParams = params.HostParamsType(graph_drf06_ring_write_inplace.single);
pub const Att02IdxQNormRopeParams = params.HostParamsType(graph_att02_idx_q_norm_rope.single);
pub const Att04RowQuantI8Params = params.HostParamsType(graph_att04_row_quant_i8.single);
pub const Epi01AttnGateMulRotParams = params.HostParamsType(graph_epi01_attn_gate_mul_rot.single);
pub const Qwen4Kit02KvPairAppendD256Params = params.HostParamsType(graph_qwen4_kit02_kv_pair_append_d256.single);
pub const Qwen4Moe19UnpackHint4lG16V43Params = params.HostParamsType(graph_qwen4_moe19_unpack_hint4l_g16_v4_3.single);
pub const Qwen4Head04Hint8ToQ2G64K2048Params = params.HostParamsType(graph_qwen4_head04_hint8_to_q2_g64_k2048.single);
pub const Qwen4Head04Hint8ToQ4G64K2048Params = params.HostParamsType(graph_qwen4_head04_hint8_to_q4_g64_k2048.single);
pub const Qwen4Smp05Bf16W1M0Params = params.HostParamsType(graph_qwen4_smp05_bf16_w1_m0.single);
pub const Qwen4Smp05Bf16W8M1Params = params.HostParamsType(graph_qwen4_smp05_bf16_w8_m1.single);
pub const Qwen4Smp05F32W1M0Params = params.HostParamsType(graph_qwen4_smp05_f32_w1_m0.single);
pub const Qwen4Smp05F32W8M1Params = params.HostParamsType(graph_qwen4_smp05_f32_w8_m1.single);
pub const Qwen4Smp06W1D0Params = params.HostParamsType(graph_qwen4_smp06_w1_d0.single);
pub const Qwen4Smp06W8D1Params = params.HostParamsType(graph_qwen4_smp06_w8_d1.single);
pub const Qwen4Smp07Bf16W1M0Params = params.HostParamsType(graph_qwen4_smp07_bf16_w1_m0.single);
pub const Qwen4Smp07Bf16W8M1Params = params.HostParamsType(graph_qwen4_smp07_bf16_w8_m1.single);
pub const Qwen4Smp07F32W8M1Params = params.HostParamsType(graph_qwen4_smp07_f32_w8_m1.single);
pub const Qwen4Lin01RotateK1024Params = params.HostParamsType(graph_qwen4_lin01_rotate_k1024.single);
pub const Qwen4Lin01RotateK2048Params = params.HostParamsType(graph_qwen4_lin01_rotate_k2048.single);
pub const Qwen4Lin01RotateK4096Params = params.HostParamsType(graph_qwen4_lin01_rotate_k4096.single);
pub const Qwen4Lin01GemvQkviM1Params = params.HostParamsType(graph_qwen4_lin01_gemv_qkvi_m1.single);
pub const Qwen4Lin01GemvQkviM8Params = params.HostParamsType(graph_qwen4_lin01_gemv_qkvi_m8.single);
pub const Qwen4Lin01GemvQkviM16Params = params.HostParamsType(graph_qwen4_lin01_gemv_qkvi_m16.single);
pub const Qwen4Lin01GemvQkvzM1Params = params.HostParamsType(graph_qwen4_lin01_gemv_qkvz_m1.single);
pub const Qwen4Lin01GemvQkvzM8Params = params.HostParamsType(graph_qwen4_lin01_gemv_qkvz_m8.single);
pub const Qwen4Lin01GemvQkvzM16Params = params.HostParamsType(graph_qwen4_lin01_gemv_qkvz_m16.single);
pub const Qwen4Lin01GemvOprojM1Params = params.HostParamsType(graph_qwen4_lin01_gemv_oproj_m1.single);
pub const Qwen4Lin01GemvOprojM8Params = params.HostParamsType(graph_qwen4_lin01_gemv_oproj_m8.single);
pub const Qwen4Lin01GemvOprojM16Params = params.HostParamsType(graph_qwen4_lin01_gemv_oproj_m16.single);
pub const Qwen4Lin01GemvOprojRfM1Params = params.HostParamsType(graph_qwen4_lin01_gemv_oproj_rf_m1.single);
pub const Qwen4Lin01GemvOprojRfM8Params = params.HostParamsType(graph_qwen4_lin01_gemv_oproj_rf_m8.single);
pub const Qwen4Lin01GemvPleKvM1Params = params.HostParamsType(graph_qwen4_lin01_gemv_ple_kv_m1.single);
pub const Qwen4Lin01GemvPleKvM8Params = params.HostParamsType(graph_qwen4_lin01_gemv_ple_kv_m8.single);
pub const Qwen4Lin01GemvPleKvM16Params = params.HostParamsType(graph_qwen4_lin01_gemv_ple_kv_m16.single);
pub const Qwen4Lin01GemvMtpFcM1Params = params.HostParamsType(graph_qwen4_lin01_gemv_mtp_fc_m1.single);
pub const Qwen4Lin01GemvMtpFcM2Params = params.HostParamsType(graph_qwen4_lin01_gemv_mtp_fc_m2.single);
pub const Qwen4Moe06Stage1B256Params = params.HostParamsType(graph_qwen4_moe06_stage1_b256_n1024_k2048_tk8.single);
pub const Qwen4Moe15H4lS1Params = params.HostParamsType(graph_qwen4_moe15_h4l_s1_n1024_k2048.single);
pub const Qwen4Moe15H4lS2Params = params.HostParamsType(graph_qwen4_moe15_h4l_s2_n2048_k512_r2.single);
pub const Qwen4Moe02RouterTopKParams = params.HostParamsType(graph_qwen4_moe02_router_topk_e256_k8.single);
pub const Qwen4Moe02RouterTopKGateParams = params.HostParamsType(graph_qwen4_moe02_router_topk_gate_e256_k8_gk2048.single);
pub const Qwen4Att17QsaTailCommitBatchParams = params.HostParamsType(graph_qwen4_att17_qsa_tail_commit_batch_d128_r4.single);
pub const X1Fwht256QuantI8Params = params.HostParamsType(graph_x1_fwht256_quant_i8.single);
pub const X2RowPrepassRmsNormParams = params.HostParamsType(graph_x2_row_prepass_rmsnorm.single);
pub const X3TeeStoreParams = params.HostParamsType(graph_x3_tee_store.single);
pub const X3HorizontalSiblingParams = params.HorizontalHostParamsType(graph_x3_horizontal_sibling.horizontal);
pub fn x3HorizontalSiblingGridX(total_elems: u32, bdx: u32) u32 {
    return params.horizontalGridX(graph_x3_horizontal_sibling.horizontal, total_elems, bdx);
}
pub const X4IndexedGatherScatterParams = params.HostParamsType(graph_x4_indexed_gather_scatter.single);
pub const X5GroupedCombineParams = params.HostParamsType(graph_x5_grouped_combine.single);
pub const X8RouteHistogramParams = params.HostParamsType(graph_x8_route_histogram.single);
pub const X9FixedPointScatterParams = params.HostParamsType(graph_x9_fixed_point_scatter.single);
pub const X11TreeWindowMaskParams = params.HostParamsType(graph_x11_tree_window_mask.single);
pub const X12CausalConvStencilParams = params.HostParamsType(graph_x12_causal_conv_stencil.single);
pub const X13DualStreamLoaderParams = params.HostParamsType(graph_x13_dual_stream_loader.single);
pub const X14RowArgmaxParams = params.HostParamsType(graph_x14_row_argmax.single);
pub const X15BoundedTopKParams = params.HostParamsType(graph_x15_bounded_topk.single);
pub const X16Int8PerChannelParams = params.HostParamsType(graph_x16_int8_per_channel.single);
pub const NaxBf16GemmParams = params.HostParamsType(graph_nax_bf16_gemm_nt_bf16.single);
pub const NaxBf16MoeParams = params.HostParamsType(graph_nax_bf16_moe_nt_bf16.single);

// ── Class-B Fusion Extensions X1-X5 Nodes & Graphs ───────────────

const TILE_1x256x256 = [_]c.TileShape{.{ .m = 1, .n = 256, .k = 256 }};

pub fn splitmix64Sign(k_global: u64) f32 {
    var z: u64 = k_global +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z = z ^ (z >> 31);
    return if ((z & 1) == 0) 1.0 else -1.0;
}

fn refX1SplitmixSign(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("x1_splitmix_block_sign");
    const row_stride: usize = if (ctx.cols > 0) ctx.cols else ctx.values.len;
    if (row_stride == 0) return;
    for (ctx.values, 0..) |*v, i| {
        const k_col: u64 = @intCast(i % row_stride);
        v.* *= splitmix64Sign(k_col);
    }
}

fn refX1Fwht256Block(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("x1_fwht256_block_encoder");
    if (ctx.values.len == 0 or (ctx.values.len % 256) != 0) return;
    var blk_off: usize = 0;
    while (blk_off < ctx.values.len) : (blk_off += 256) {
        const slice = ctx.values[blk_off .. blk_off + 256];
        var stride: usize = 1;
        while (stride < 256) : (stride <<= 1) {
            var i: usize = 0;
            while (i < 256) : (i += stride * 2) {
                var j: usize = 0;
                while (j < stride) : (j += 1) {
                    const a = slice[i + j];
                    const b = slice[i + j + stride];
                    slice[i + j] = a + b;
                    slice[i + j + stride] = a - b;
                }
            }
        }
        for (slice) |*v| v.* *= 0.0625;
    }
}

fn refX1QuantI8Store(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("x1_quant_i8_block256_store");
}

fn refX2RmsRowLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("x2_rms_row_elem_loader");
}

fn refX2RmsInvPrepass(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("x2_rms_inv_row_prepass");
}

fn refX2RmsRowStore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("x2_rms_row_store_bf16");
}

fn refX3TeeStore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("x3_bf16_tee_store");
}

fn refX4IndexedGather(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("x4_indexed_gather_bf16");
}

fn refX4IndexedScatter(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("x4_indexed_scatter_bf16");
}

fn refX5GroupedRouteLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("x5_grouped_bf16_route_loader");
}

fn refX5GroupedCombine(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("x5_grouped_weighted_combine_bf16");
}

pub const node_x1_bf16_block_loader: tree.KernelNode = tree.KernelNode.init(
    "x1_bf16_block_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .block_1d,
        .supported_tiles = &TILE_1x256x256,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .block } }, .required = true },
        },
        .needs_context = .{
            .row_idx = false,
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
        .block_k = 1,
        .cpp_symbol = "Bf16ElemLoader",
        .cpp_header = "fusion/smoke_bf16_hooks.qkh.hpp",
    },
    refBf16ElemLoader,
    ALL_BACKENDS,
    null,
    null,
);

/// Declared SplitMix64 sign prologue option for X1 block-256 streams (shared helper in `fwht256_core.qkh.hpp`).
pub const node_x1_splitmix_sign: tree.KernelNode = tree.KernelNode.init(
    "x1_splitmix_block_sign",
    .{
        .role = .hook_prologue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .block_1d,
        .supported_tiles = &TILE_1x256x256,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "blocks_per_row", .spec = .scalar_u32, .required = true },
        },
        .needs_context = .{
            .row_idx = false,
            .col_idx = false,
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
        .block_k = 256,
        .cpp_symbol = "SplitmixBlockSignHook",
        .cpp_header = "fusion/fwht256_core.qkh.hpp",
    },
    refX1SplitmixSign,
    ALL_BACKENDS,
    &node_x1_bf16_block_loader,
    null,
);

pub const node_x1_quant_i8_store: tree.KernelNode = tree.KernelNode.init(
    "x1_quant_i8_block256_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .block_1d,
        .supported_tiles = &TILE_1x256x256,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_I8 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "out_i8", .spec = .{ .buffer_rw = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .block } }, .required = true },
        },
        .needs_context = .{
            .row_idx = false,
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
        .block_k = 256,
        .cpp_symbol = "QuantI8Block256Store",
        .cpp_header = "fusion/fwht256_core.qkh.hpp",
    },
    refX1QuantI8Store,
    ALL_BACKENDS,
    null,
    null,
);

pub const node_x1_fwht_scale: tree.KernelNode = tree.KernelNode.init(
    "x1_fwht256_block_encoder",
    .{
        .role = .block_encoder,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .block_1d,
        .supported_tiles = &TILE_1x256x256,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{},
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 256,
        .cpp_symbol = "Fwht256BlockEncoder",
        .cpp_header = "fusion/fwht256_core.qkh.hpp",
    },
    refX1Fwht256Block,
    ALL_BACKENDS,
    null,
    &node_x1_quant_i8_store,
);

/// X1: Single-owner SplitMix64 sign + orthonormal H256 FWHT + in-block absmax (`out_scales`) + RNE int8 store.
pub const graph_x1_fwht256_quant_i8: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "x1_fwht256_quant_i8",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .block_1d,
                .supported_tiles = &TILE_1x256x256,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "out_scales", .spec = .{ .buffer_rw = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .block } }, .required = true },
                    .{ .name = "total_elems", .spec = .scalar_u32, .required = true },
                    .{ .name = "floor_s", .spec = .scalar_f32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 256,
                .cpp_symbol = "Block256MapCore",
                .cpp_header = "fusion/fwht256_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            refMapCore,
            ALL_BACKENDS,
            .{
                .in = &node_x1_splitmix_sign,
                .store = &node_x1_fwht_scale,
            },
            .{
                .in = .{
                    .accepted_granularity = .block_1d,
                    .accepted_tiles = &TILE_1x256x256,
                    .accepted_type_pairs = &.{ .{ .in = VT_BF16, .out = VT_F32 }, .{ .in = VT_F32, .out = VT_F32 } },
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = true, .lane_idx = true, .warp_idx = true, .row_len = true, .head_idx = true },
                    .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 2 },
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .block_1d,
                    .accepted_tiles = &TILE_1x256x256,
                    .accepted_type_pairs = &.{ .{ .in = VT_F32, .out = VT_F32 }, .{ .in = VT_F32, .out = VT_I8 } },
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = true, .lane_idx = true, .warp_idx = true, .row_len = true, .head_idx = true },
                    .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 4 },
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

pub const node_x2_rms_row_loader: tree.KernelNode = tree.KernelNode.init(
    "x2_rms_row_elem_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "row_x", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = .{
            .row_idx = true,
            .col_idx = true,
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
        .block_k = 16,
        .cpp_symbol = "RmsRowElemLoader",
        .cpp_header = "fusion/x1_x5_extensions.qkh.hpp",
    },
    refX2RmsRowLoader,
    ALL_BACKENDS,
    null,
    null,
);

pub const node_x2_rms_row_store: tree.KernelNode = tree.KernelNode.init(
    "x2_rms_row_store_bf16",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "out_buf", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = .{
            .row_idx = true,
            .col_idx = true,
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
        .block_k = 16,
        .cpp_symbol = "RmsRowStoreBf16",
        .cpp_header = "fusion/x1_x5_extensions.qkh.hpp",
    },
    refX2RmsRowStore,
    ALL_BACKENDS,
    null,
    null,
);

pub const node_x2_rms_inv_prepass: tree.KernelNode = tree.KernelNode.init(
    "x2_rms_inv_row_prepass",
    .{
        .role = .prepass_reduce,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "rms_weight", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = .{
            .row_idx = true,
            .col_idx = true,
            .k_idx = false,
            .batch_idx = false,
            .group_idx = false,
            .lane_idx = true,
            .warp_idx = true,
            .row_len = true,
            .head_idx = false,
        },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "RmsWeightScalePrepass",
        .cpp_header = "fusion/x1_x5_extensions.qkh.hpp",
    },
    refX2RmsInvPrepass,
    ALL_BACKENDS,
    null,
    &node_x2_rms_row_store,
);

/// X2: O(row_len) 256-thread (8x32) warp-tree RMSNorm row prepass + weight scale + BF16 store.
pub const graph_x2_row_prepass_rmsnorm: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "x2_row_prepass_rmsnorm",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .row_segment,
                .supported_tiles = &TILE_1x64x16,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "num_rows", .spec = .scalar_u32, .required = true },
                    .{ .name = "row_len", .spec = .scalar_u32, .required = true },
                    .{ .name = "rms_eps", .spec = .scalar_f32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 16,
                .cpp_symbol = "RowPrepassMapCore",
                .cpp_header = "fusion/x1_x5_extensions.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            32,
            refMapCore,
            ALL_BACKENDS,
            .{
                .in = &node_x2_rms_row_loader,
                .store = &node_x2_rms_inv_prepass,
            },
            .{
                .in = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1x64x16,
                    .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = true, .warp_idx = true, .row_len = true, .head_idx = false },
                    .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 2 },
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .row_segment,
                    .accepted_tiles = &TILE_1x64x16,
                    .accepted_type_pairs = &.{ .{ .in = VT_F32, .out = VT_F32 }, .{ .in = VT_F32, .out = VT_BF16 } },
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = true, .warp_idx = true, .row_len = true, .head_idx = false },
                    .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 4 },
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

pub const node_x3_bf16_tee_store: tree.KernelNode = tree.KernelNode.init(
    "x3_bf16_tee_store",
    .{
        .role = .tee_store,
        .in_arity = 1,
        .out_arity = 2,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "out_primary", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "out_secondary", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = .{
            .row_idx = false,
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
        .block_k = 1,
        .cpp_symbol = "Bf16TeeStore",
        .cpp_header = "fusion/x1_x5_extensions.qkh.hpp",
    },
    refX3TeeStore,
    ALL_BACKENDS,
    null,
    null,
);

const SMOKE_MAP_SLOT_CONTRACTS: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .element,
        .accepted_tiles = &TILE_1x64x16,
        .accepted_type_pairs = &.{ .{ .in = VT_BF16, .out = VT_F32 }, .{ .in = VT_F32, .out = VT_F32 } },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = true, .warp_idx = true, .row_len = true, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 2 },
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .element,
        .accepted_tiles = &TILE_1x64x16,
        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = true, .warp_idx = true, .row_len = true, .head_idx = false },
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 2 },
        .supports_load_before_prologue = false,
    },
};

/// X3 part 1: Multi-output TeeStore writing `out_primary` and `out_secondary` in 1 launch.
pub const graph_x3_tee_store: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.init(
            "x3_tee_store",
            graph_smoke_map_identity.single.map.contract,
            ROOT_OPERAND_CONSTRAINTS,
            refMapCore,
            ALL_BACKENDS,
            .{
                .in = &node_scale_f32_hook,
                .store = &node_x3_bf16_tee_store,
            },
            SMOKE_MAP_SLOT_CONTRACTS,
        ),
    },
};

/// X3 part 2: Horizontal sibling fusion — TG 0 runs scaled map (`out_buf`), TG 1 runs
/// dual-output TeeStore (`out_primary` + `out_secondary`), sharing read-only `x_in` in 1 launch.
pub const graph_x3_horizontal_sibling: tree.Graph = .{
    .horizontal = .{
        .id = "x3_horizontal_sibling",
        .branches = &.{
            .{
                .tg_offset = 0,
                .tg_count = 1,
                .root = .{
                    .map = tree.MapCore.init(
                        "x3_horiz_branch_scaled",
                        graph_smoke_map_identity.single.map.contract,
                        ROOT_OPERAND_CONSTRAINTS,
                        refMapCore,
                        ALL_BACKENDS,
                        .{
                            .in = &node_scale_f32_hook,
                            .store = &node_store_bf16_elem,
                        },
                        SMOKE_MAP_SLOT_CONTRACTS,
                    ),
                },
            },
            .{
                .tg_offset = 1,
                .tg_count = 1,
                .root = .{
                    .map = tree.MapCore.init(
                        "x3_horiz_branch_tee",
                        graph_smoke_map_identity.single.map.contract,
                        ROOT_OPERAND_CONSTRAINTS,
                        refMapCore,
                        ALL_BACKENDS,
                        .{
                            .in = &node_bf16_elem_loader,
                            .store = &node_x3_bf16_tee_store,
                        },
                        SMOKE_MAP_SLOT_CONTRACTS,
                    ),
                },
            },
        },
    },
};

pub const node_x4_indexed_gather: tree.KernelNode = tree.KernelNode.init(
    "x4_indexed_gather_bf16",
    .{
        .role = .indexed_gather,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "src_table", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "gather_idx", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
            .{ .name = "src_table_len", .spec = .scalar_u32, .required = true },
        },
        .needs_context = .{
            .row_idx = false,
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
        .block_k = 1,
        .cpp_symbol = "IndexedGatherBf16",
        .cpp_header = "fusion/x1_x5_extensions.qkh.hpp",
    },
    refX4IndexedGather,
    ALL_BACKENDS,
    null,
    null,
);

pub const node_x4_indexed_scatter: tree.KernelNode = tree.KernelNode.init(
    "x4_indexed_scatter_bf16",
    .{
        .role = .indexed_scatter,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "scatter_idx", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
            .{ .name = "dst_table", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "dst_table_len", .spec = .scalar_u32, .required = true },
        },
        .needs_context = .{
            .row_idx = false,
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
        .block_k = 1,
        .cpp_symbol = "IndexedScatterBf16",
        .cpp_header = "fusion/x1_x5_extensions.qkh.hpp",
    },
    refX4IndexedScatter,
    ALL_BACKENDS,
    null,
    null,
);

/// X4: Bounds-checked indirect index-list gather loader + index-list scatter epilogue.
pub const graph_x4_indexed_gather_scatter: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.init(
            "x4_indexed_gather_scatter",
            graph_smoke_map_identity.single.map.contract,
            ROOT_OPERAND_CONSTRAINTS,
            refMapCore,
            ALL_BACKENDS,
            .{
                .in = &node_x4_indexed_gather,
                .store = &node_x4_indexed_scatter,
            },
            .{
                .in = .{
                    .accepted_granularity = .element,
                    .accepted_tiles = &TILE_1x64x16,
                    .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = true, .warp_idx = true, .row_len = true, .head_idx = false },
                    .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS_WITH_INDEXED, .max_buffers = 4 },
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .element,
                    .accepted_tiles = &TILE_1x64x16,
                    .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = true, .warp_idx = true, .row_len = true, .head_idx = false },
                    .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS_WITH_INDEXED, .max_buffers = 4 },
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

pub const node_x5_grouped_route_loader: tree.KernelNode = tree.KernelNode.init(
    "x5_grouped_bf16_route_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "grouped_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "num_groups", .spec = .scalar_u32, .required = true },
        },
        .needs_context = .{
            .row_idx = true,
            .col_idx = true,
            .k_idx = false,
            .batch_idx = false,
            .group_idx = true,
            .lane_idx = false,
            .warp_idx = false,
            .row_len = true,
            .head_idx = false,
        },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "GroupedBf16RouteLoader",
        .cpp_header = "fusion/x1_x5_extensions.qkh.hpp",
    },
    refX5GroupedRouteLoader,
    ALL_BACKENDS,
    null,
    null,
);

pub const node_x5_grouped_combine: tree.KernelNode = tree.KernelNode.init(
    "x5_grouped_weighted_combine_bf16",
    .{
        .role = .grouped_reduce,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "group_weights", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "out_combined", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = .{
            .row_idx = true,
            .col_idx = true,
            .k_idx = false,
            .batch_idx = false,
            .group_idx = true,
            .lane_idx = false,
            .warp_idx = false,
            .row_len = true,
            .head_idx = false,
        },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "GroupedWeightedCombineBf16",
        .cpp_header = "fusion/x1_x5_extensions.qkh.hpp",
    },
    refX5GroupedCombine,
    ALL_BACKENDS,
    null,
    null,
);

/// X5: Grouped-output FMA weighted reduction (bit-exact with production `qs_llm_combine_bf16`).
pub const graph_x5_grouped_combine: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "x5_grouped_combine",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .element,
                .supported_tiles = &TILE_1x64x16,
                .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{
                    .{ .name = "num_rows", .spec = .scalar_u32, .required = true },
                    .{ .name = "hidden_dim", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "GroupedReduceMapCore",
                .cpp_header = "fusion/x1_x5_extensions.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            refMapCore,
            ALL_BACKENDS,
            .{
                .in = &node_x5_grouped_route_loader,
                .store = &node_x5_grouped_combine,
            },
            .{
                .in = .{
                    .accepted_granularity = .element,
                    .accepted_tiles = &TILE_1x64x16,
                    .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = true, .lane_idx = true, .warp_idx = true, .row_len = true, .head_idx = false },
                    .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 2 },
                    .supports_load_before_prologue = false,
                },
                .store = .{
                    .accepted_granularity = .element,
                    .accepted_tiles = &TILE_1x64x16,
                    .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
                    .accepted_width_ratio = RATIO_1_1,
                    .accepted_transforms = c.TransformSet.only_none,
                    .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = true, .lane_idx = true, .warp_idx = true, .row_len = true, .head_idx = false },
                    .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 4 },
                    .supports_load_before_prologue = false,
                },
            },
        ),
    },
};

// ── Class-B Fusion Extensions X8, X9, X11-X16 Nodes & Graphs ─────

fn refX8RouteHistogram(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("x8_route_histogram");
}

fn refX9FixedPointScatter(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("x9_fixed_point_scatter_u32");
}

fn refX11TreeWindowMask(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("x11_tree_window_mask");
}

fn refX12CausalConvStencil(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("x12_causal_conv_stencil");
}

fn refX13DualStreamLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("x13_dual_stream_loader");
}

fn refX14RowArgmax(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("x14_row_argmax");
}

fn refX15BoundedTopK(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("x15_bounded_topk");
}

fn refX16Int8Dequant(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("x16_int8_per_channel_dequant");
}

const EXT_SLOT_CTX: c.ContextMask = .{
    .row_idx = true,
    .col_idx = true,
    .k_idx = false,
    .batch_idx = false,
    .group_idx = true,
    .lane_idx = true,
    .warp_idx = true,
    .row_len = true,
    .head_idx = false,
};

const EXT_SLOT_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS_EXT,
    .max_buffers = 6,
};

// X8: O(N) per-expert route histogram (one coalesced load + atomic increment per route).
pub const node_x8_route_histogram_loader: tree.KernelNode = tree.KernelNode.init(
    "x8_route_histogram_loader",
    .{
        .role = .route_histogram,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_I32, .out = VT_I32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "route_ids", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        },
        .needs_context = .{ .row_idx = false, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "RouteHistogramLoader",
        .cpp_header = "fusion/x8_x17_extensions.qkh.hpp",
    },
    refX8RouteHistogram,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_x8_route_histogram_store: tree.KernelNode = tree.KernelNode.init(
    "x8_route_histogram_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_I32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "expert_counts", .spec = .{ .buffer_rw = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
            .{ .name = "num_experts", .spec = .scalar_u32, .required = true },
        },
        .needs_context = .{ .row_idx = false, .col_idx = false, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "RouteHistogramStore",
        .cpp_header = "fusion/x8_x17_extensions.qkh.hpp",
    },
    refX8RouteHistogram,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_x8_route_histogram: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "x8_route_histogram",
            .{
                .role = .core_map,
                .in_arity = 1,
                .out_arity = 1,
                .granularity = .element,
                .supported_tiles = &TILE_1x64x16,
                .type_pairs = &.{.{ .in = VT_I32, .out = VT_I32 }},
                .width_ratio = RATIO_1_1,
                .output_transform = .none,
                .operands = &.{.{ .name = "total_elems", .spec = .scalar_u32, .required = true }},
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "IntMapCore",
                .cpp_header = "fusion/x8_x17_extensions.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            0,
            refMapCore,
            METAL_ONLY_BACKEND,
            .{ .in = &node_x8_route_histogram_loader, .store = &node_x8_route_histogram_store },
            .{
                .in = .{ .accepted_granularity = .element, .accepted_tiles = &TILE_1x64x16, .accepted_type_pairs = &.{.{ .in = VT_I32, .out = VT_I32 }}, .accepted_width_ratio = RATIO_1_1, .accepted_transforms = c.TransformSet.only_none, .available_context = EXT_SLOT_CTX, .operand_constraints = EXT_SLOT_CONSTRAINTS, .supports_load_before_prologue = false },
                .store = .{ .accepted_granularity = .element, .accepted_tiles = &TILE_1x64x16, .accepted_type_pairs = &.{.{ .in = VT_I32, .out = VT_U32 }}, .accepted_width_ratio = RATIO_1_1, .accepted_transforms = c.TransformSet.only_none, .available_context = EXT_SLOT_CTX, .operand_constraints = EXT_SLOT_CONSTRAINTS, .supports_load_before_prologue = false },
            },
        ),
    },
};

// X9: Served DET_I32_MODE == 2 Q31.22 fixed-point atomic scatter epilogue (hi/lo split + per-row ovf bitmask).
pub const node_x9_fixed_point_scatter: tree.KernelNode = tree.KernelNode.init(
    "x9_fixed_point_scatter_u32",
    .{
        .role = .fixed_point_scatter,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_U32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "scatter_idx", .spec = .{ .buffer_ro = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
            .{ .name = "dst_fp_acc", .spec = .{ .buffer_rw = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "dst_fp_hi", .spec = .{ .buffer_rw = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "dst_ovf_flags", .spec = .{ .buffer_rw = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .flat_param } }, .required = true },
            .{ .name = "dst_row_ovf", .spec = .{ .buffer_rw = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "dst_table_len", .spec = .scalar_u32, .required = true },
            .{ .name = "n_out", .spec = .scalar_u32, .required = true },
        },
        .needs_context = .{ .row_idx = false, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "FixedPointScatterU32",
        .cpp_header = "fusion/x8_x17_extensions.qkh.hpp",
    },
    refX9FixedPointScatter,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_x9_fixed_point_scatter: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.init(
            "x9_fixed_point_scatter",
            graph_smoke_map_identity.single.map.contract,
            ROOT_OPERAND_CONSTRAINTS,
            refMapCore,
            METAL_ONLY_BACKEND,
            .{ .in = &node_bf16_elem_loader, .store = &node_x9_fixed_point_scatter },
            .{
                .in = SMOKE_MAP_SLOT_CONTRACTS.in,
                .store = .{ .accepted_granularity = .element, .accepted_tiles = &TILE_1x64x16, .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_U32 }}, .accepted_width_ratio = RATIO_1_1, .accepted_transforms = c.TransformSet.only_none, .available_context = EXT_SLOT_CTX, .operand_constraints = EXT_SLOT_CONSTRAINTS, .supports_load_before_prologue = false },
            },
        ),
    },
};

const MASKED_ROW_SOFTMAX_CORE_CONTRACT: c.NodeContract = .{
    .role = .core_map,
    .in_arity = 1,
    .out_arity = 1,
    .granularity = .row_segment,
    .supported_tiles = &TILE_1x64x16,
    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
    .width_ratio = RATIO_1_1,
    .output_transform = .none,
    .operands = &.{
        .{ .name = "num_rows", .spec = .scalar_u32, .required = true },
        .{ .name = "row_width", .spec = .scalar_u32, .required = true },
    },
    .needs_context = c.ContextMask.empty,
    .load_schedule = .default,
    .block_m = 1,
    .block_k = 16,
    .cpp_symbol = "MaskedRowSoftmaxCore",
    .cpp_header = "fusion/x8_x17_extensions.qkh.hpp",
};

// X11: Dense u8 mask predicate hook (copy pending elem migration of `qs_sdpa_mask_active`), wired into
// 2-D `MaskedRowSoftmaxCore` (weight 0 on masked keys, unmasked NaN propagates, exact 0.0f on fully masked rows).
pub const node_x11_tree_window_mask: tree.KernelNode = tree.KernelNode.init(
    "x11_tree_window_mask",
    .{
        .role = .mask_hook,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "attn_mask", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .mask } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = true, .head_idx = false },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "TreeWindowMaskHook",
        .cpp_header = "fusion/x8_x17_extensions.qkh.hpp",
    },
    refX11TreeWindowMask,
    METAL_ONLY_BACKEND,
    &node_x2_rms_row_loader,
    null,
);

pub const graph_x11_tree_window_mask: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "x11_tree_window_mask",
            MASKED_ROW_SOFTMAX_CORE_CONTRACT,
            ROOT_OPERAND_CONSTRAINTS,
            256,
            refMapCore,
            METAL_ONLY_BACKEND,
            .{ .in = &node_x11_tree_window_mask, .store = &node_x2_rms_row_store },
            .{
                .in = .{ .accepted_granularity = .row_segment, .accepted_tiles = &TILE_1x64x16, .accepted_type_pairs = &.{ .{ .in = VT_BF16, .out = VT_F32 }, .{ .in = VT_F32, .out = VT_F32 } }, .accepted_width_ratio = RATIO_1_1, .accepted_transforms = c.TransformSet.only_none, .available_context = EXT_SLOT_CTX, .operand_constraints = EXT_SLOT_CONSTRAINTS, .supports_load_before_prologue = false },
                .store = .{ .accepted_granularity = .row_segment, .accepted_tiles = &TILE_1x64x16, .accepted_type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }}, .accepted_width_ratio = RATIO_1_1, .accepted_transforms = c.TransformSet.only_none, .available_context = EXT_SLOT_CTX, .operand_constraints = EXT_SLOT_CONSTRAINTS, .supports_load_before_prologue = false },
            },
        ),
    },
};

// X12: Causal-conv stencil operand (k=4, channel-major [C, 4] weights + time-major BF16 [3, C] state carry).
pub const node_x12_causal_conv_stencil: tree.KernelNode = tree.KernelNode.init(
    "x12_causal_conv_stencil",
    .{
        .role = .stencil_conv,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "conv_w", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "conv_state", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .stencil_state } }, .required = true },
        },
        .needs_context = .{ .row_idx = false, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = true, .head_idx = false },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "CausalConvStencilLoader",
        .cpp_header = "fusion/x8_x17_extensions.qkh.hpp",
    },
    refX12CausalConvStencil,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_x12_causal_conv_stencil: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.init(
            "x12_causal_conv_stencil",
            graph_smoke_map_identity.single.map.contract,
            ROOT_OPERAND_CONSTRAINTS,
            refMapCore,
            METAL_ONLY_BACKEND,
            .{ .in = &node_x12_causal_conv_stencil, .store = &node_store_bf16_elem },
            .{
                .in = .{ .accepted_granularity = .element, .accepted_tiles = &TILE_1x64x16, .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }}, .accepted_width_ratio = RATIO_1_1, .accepted_transforms = c.TransformSet.only_none, .available_context = EXT_SLOT_CTX, .operand_constraints = EXT_SLOT_CONSTRAINTS, .supports_load_before_prologue = false },
                .store = SMOKE_MAP_SLOT_CONTRACTS.store,
            },
        ),
    },
};

// X13: Two loaders in one grouped launch.
pub const node_x13_dual_stream_loader: tree.KernelNode = tree.KernelNode.init(
    "x13_dual_stream_loader",
    .{
        .role = .dual_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "stream_a", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "stream_b", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "alpha", .spec = .scalar_f32, .required = true },
            .{ .name = "beta", .spec = .scalar_f32, .required = true },
        },
        .needs_context = .{ .row_idx = false, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "DualStreamLoaderBf16",
        .cpp_header = "fusion/x8_x17_extensions.qkh.hpp",
    },
    refX13DualStreamLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_x13_dual_stream_loader: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.init(
            "x13_dual_stream_loader",
            graph_smoke_map_identity.single.map.contract,
            ROOT_OPERAND_CONSTRAINTS,
            refMapCore,
            METAL_ONLY_BACKEND,
            .{ .in = &node_x13_dual_stream_loader, .store = &node_store_bf16_elem },
            .{
                .in = .{ .accepted_granularity = .element, .accepted_tiles = &TILE_1x64x16, .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }}, .accepted_width_ratio = RATIO_1_1, .accepted_transforms = c.TransformSet.only_none, .available_context = EXT_SLOT_CTX, .operand_constraints = EXT_SLOT_CONSTRAINTS, .supports_load_before_prologue = false },
                .store = SMOKE_MAP_SLOT_CONTRACTS.store,
            },
        ),
    },
};

const ROW_ARGMAX_CORE_CONTRACT: c.NodeContract = .{
    .role = .core_map,
    .in_arity = 1,
    .out_arity = 1,
    .granularity = .row_segment,
    .supported_tiles = &TILE_1x64x16,
    .type_pairs = &.{.{ .in = VT_F32, .out = VT_I32 }},
    .width_ratio = RATIO_1_1,
    .output_transform = .none,
    .operands = &.{
        .{ .name = "num_rows", .spec = .scalar_u32, .required = true },
        .{ .name = "row_width", .spec = .scalar_u32, .required = true },
    },
    .needs_context = c.ContextMask.empty,
    .load_schedule = .default,
    .block_m = 1,
    .block_k = 16,
    .cpp_symbol = "RowArgmaxMapCore",
    .cpp_header = "fusion/x8_x17_extensions.qkh.hpp",
};

const ROW_BOUNDED_TOPK_CORE_CONTRACT: c.NodeContract = .{
    .role = .core_map,
    .in_arity = 1,
    .out_arity = 1,
    .granularity = .row_segment,
    .supported_tiles = &TILE_1x64x16,
    .type_pairs = &.{.{ .in = VT_F32, .out = VT_I32 }},
    .width_ratio = RATIO_1_1,
    .output_transform = .none,
    .operands = &.{
        .{ .name = "num_rows", .spec = .scalar_u32, .required = true },
        .{ .name = "row_width", .spec = .scalar_u32, .required = true },
    },
    .needs_context = c.ContextMask.empty,
    .load_schedule = .default,
    .block_m = 1,
    .block_k = 16,
    .cpp_symbol = "RowBoundedTopKMapCore",
    .cpp_header = "fusion/x8_x17_extensions.qkh.hpp",
};

// X14: Deterministic lowest-index-wins Argmax epilogue across N (calls single-owner `QS_GREEDY_ARGMAX_REDUCE_TG256`).
pub const node_x14_row_argmax: tree.KernelNode = tree.KernelNode.init(
    "x14_row_argmax_store",
    .{
        .role = .row_select_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_I32, .out = VT_I32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "argmax_ids", .spec = .{ .buffer_rw = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = false, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = true, .head_idx = false },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "RowArgmaxStore",
        .cpp_header = "fusion/x8_x17_extensions.qkh.hpp",
    },
    refX14RowArgmax,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_x14_row_argmax: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "x14_row_argmax",
            ROW_ARGMAX_CORE_CONTRACT,
            ROOT_OPERAND_CONSTRAINTS,
            2048,
            refMapCore,
            METAL_ONLY_BACKEND,
            .{ .in = &node_x2_rms_row_loader, .store = &node_x14_row_argmax },
            .{
                .in = .{ .accepted_granularity = .row_segment, .accepted_tiles = &TILE_1x64x16, .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }}, .accepted_width_ratio = RATIO_1_1, .accepted_transforms = c.TransformSet.only_none, .available_context = EXT_SLOT_CTX, .operand_constraints = EXT_SLOT_CONSTRAINTS, .supports_load_before_prologue = false },
                .store = .{ .accepted_granularity = .row_segment, .accepted_tiles = &TILE_1x64x16, .accepted_type_pairs = &.{.{ .in = VT_I32, .out = VT_I32 }}, .accepted_width_ratio = RATIO_1_1, .accepted_transforms = c.TransformSet.only_none, .available_context = EXT_SLOT_CTX, .operand_constraints = EXT_SLOT_CONSTRAINTS, .supports_load_before_prologue = false },
            },
        ),
    },
};

// X15: Per-row bounded top-k store (`max_k <= 64`, O(max_k * ceil(width/256)) selection passes;
// calls single-owner `qs_f32_to_ord`, skips NaN and -inf). For large-k use SMP-05 `SamplingTopkShardCore`.
pub const X15_MAX_BOUNDED_K: u32 = 64;
pub const node_x15_bounded_topk: tree.KernelNode = tree.KernelNode.init(
    "x15_bounded_topk_store",
    .{
        .role = .bounded_topk,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_I32, .out = VT_I32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "row_k_bounds", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "topk_ids", .spec = .{ .buffer_rw = .{ .value_type = VT_I32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "max_k", .spec = .scalar_u32, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = false, .k_idx = true, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = true, .head_idx = false },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 16,
        .cpp_symbol = "BoundedTopKStore",
        .cpp_header = "fusion/x8_x17_extensions.qkh.hpp",
    },
    refX15BoundedTopK,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_x15_bounded_topk: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initMinimalMetal(
            "x15_bounded_topk",
            ROW_BOUNDED_TOPK_CORE_CONTRACT,
            ROOT_OPERAND_CONSTRAINTS,
            2048,
            refMapCore,
            METAL_ONLY_BACKEND,
            .{ .in = &node_x2_rms_row_loader, .store = &node_x15_bounded_topk },
            .{
                .in = .{ .accepted_granularity = .row_segment, .accepted_tiles = &TILE_1x64x16, .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }}, .accepted_width_ratio = RATIO_1_1, .accepted_transforms = c.TransformSet.only_none, .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = true, .lane_idx = true, .warp_idx = true, .row_len = true, .head_idx = false }, .operand_constraints = EXT_SLOT_CONSTRAINTS, .supports_load_before_prologue = false },
                .store = .{ .accepted_granularity = .row_segment, .accepted_tiles = &TILE_1x64x16, .accepted_type_pairs = &.{.{ .in = VT_I32, .out = VT_I32 }}, .accepted_width_ratio = RATIO_1_1, .accepted_transforms = c.TransformSet.only_none, .available_context = .{ .row_idx = true, .col_idx = true, .k_idx = true, .batch_idx = false, .group_idx = true, .lane_idx = true, .warp_idx = true, .row_len = true, .head_idx = false }, .operand_constraints = EXT_SLOT_CONSTRAINTS, .supports_load_before_prologue = false },
            },
        ),
    },
};

// X16: int8 attention operand with per-head per-channel scale and mean.
pub const node_x16_int8_dequant: tree.KernelNode = tree.KernelNode.init(
    "x16_int8_per_channel_dequant",
    .{
        .role = .int8_attn_quant,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &TILE_1x64x16,
        .type_pairs = &.{.{ .in = VT_I8, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "q_i8", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            .{ .name = "ch_scales", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .col } }, .required = true },
            .{ .name = "ch_means", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .col } }, .required = true },
            .{ .name = "head_dim", .spec = .scalar_u32, .required = true },
            .{ .name = "num_heads", .spec = .scalar_u32, .required = true },
        },
        .needs_context = .{ .row_idx = false, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "Int8PerChannelDequantLoader",
        .cpp_header = "fusion/x8_x17_extensions.qkh.hpp",
    },
    refX16Int8Dequant,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const graph_x16_int8_per_channel: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.init(
            "x16_int8_per_channel",
            graph_smoke_map_identity.single.map.contract,
            ROOT_OPERAND_CONSTRAINTS,
            refMapCore,
            METAL_ONLY_BACKEND,
            .{ .in = &node_x16_int8_dequant, .store = &node_store_bf16_elem },
            .{
                .in = .{ .accepted_granularity = .element, .accepted_tiles = &TILE_1x64x16, .accepted_type_pairs = &.{.{ .in = VT_I8, .out = VT_F32 }}, .accepted_width_ratio = RATIO_1_1, .accepted_transforms = c.TransformSet.only_none, .available_context = EXT_SLOT_CTX, .operand_constraints = EXT_SLOT_CONSTRAINTS, .supports_load_before_prologue = false },
                .store = SMOKE_MAP_SLOT_CONTRACTS.store,
            },
        ),
    },
};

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

fn refNaxBf16ActLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_bf16_act_loader");
}

fn refBf16DenseWeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("bf16_dense_weight_loader");
}

fn refNaxBf16StoreBf16(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_bf16_store_bf16");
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

pub const node_nax_bf16_store_bf16: tree.KernelNode = tree.KernelNode.init(
    "nax_bf16_store_bf16",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_BF16,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "y_out", .spec = .{ .buffer_rw = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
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
        .block_k = 16,
        .cpp_symbol = "NaxBf16StoreBf16",
        .cpp_header = "nax_bf16/nax_bf16_matmul_core.qkh.hpp",
    },
    refNaxBf16StoreBf16,
    METAL_ONLY_BACKEND,
    null,
    null,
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
            .{ .in = .{ .quant = .mlx_q8_g64 }, .out = VT_BF16 },
            .{ .in = .{ .quant = .mlx_q2_g64 }, .out = VT_BF16 },
            .{ .in = .{ .quant = .fp8_e4m3 }, .out = VT_BF16 },
            .{ .in = .{ .quant = .gguf_q4_0 }, .out = VT_BF16 },
            .{ .in = .{ .quant = .gguf_q8_0 }, .out = VT_BF16 },
            .{ .in = .{ .quant = .mxfp4 }, .out = VT_BF16 },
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

/// Composable Metal 4.0 NAX dense BF16 NT GEMM (`Y[M, N] = X[M, K] @ W[N, K]^T`, `k_fold = null`).
pub const graph_nax_bf16_gemm_nt_bf16: tree.Graph = .{
    .single = .{
        .matmul = tree.MatmulCore.init(
            "nax_bf16_gemm_nt_bf16",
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
                .weight = &node_bf16_dense_weight_loader,
                .k_fold = null,
                .store = &node_nax_bf16_store_bf16,
            },
            NAX_BF16_MATMUL_SLOT_CONTRACTS,
        ),
    },
};

/// Composable Metal 4.0 NAX dense BF16 NN GEMM (`Y[M, N] = X[M, K] @ W[K, N]`, `k_fold = null`).
pub const graph_nax_bf16_gemm_nn_bf16: tree.Graph = .{
    .single = .{
        .matmul = tree.MatmulCore.init(
            "nax_bf16_gemm_nn_bf16",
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
                    .transpose_b = false,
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
                .weight = &node_bf16_dense_weight_loader,
                .k_fold = null,
                .store = &node_nax_bf16_store_bf16,
            },
            NAX_BF16_MATMUL_SLOT_CONTRACTS,
        ),
    },
};

fn refMlxAffineQ4G64WeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("mlx_affine_q4_g64_weight_loader");
}

fn refMlxAffineQ8G64WeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("mlx_affine_q8_g64_weight_loader");
}

fn refMlxAffineQ2G64WeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("mlx_affine_q2_g64_weight_loader");
}

fn makeMlxAffineG64WeightLoaderNode(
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
            .supported_tiles = &TILE_NAX_BF16,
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
            .block_m = 16,
            .block_k = 32,
            .cpp_symbol = cpp_symbol,
            .cpp_header = "nax_bf16/nax_bf16_mlx_affine_loaders.qkh.hpp",
        },
        cpu_ref,
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

pub const node_mlx_affine_q4_g64_weight_loader: tree.KernelNode = makeMlxAffineG64WeightLoaderNode(
    "mlx_affine_q4_g64_weight_loader",
    .mlx_q4_g64,
    "MlxAffineQ4G64WeightLoader",
    refMlxAffineQ4G64WeightLoader,
);

pub const node_mlx_affine_q8_g64_weight_loader: tree.KernelNode = makeMlxAffineG64WeightLoaderNode(
    "mlx_affine_q8_g64_weight_loader",
    .mlx_q8_g64,
    "MlxAffineQ8G64WeightLoader",
    refMlxAffineQ8G64WeightLoader,
);

pub const node_mlx_affine_q2_g64_weight_loader: tree.KernelNode = makeMlxAffineG64WeightLoaderNode(
    "mlx_affine_q2_g64_weight_loader",
    .mlx_q2_g64,
    "MlxAffineQ2G64WeightLoader",
    refMlxAffineQ2G64WeightLoader,
);

fn makeNaxBf16QuantGraph(
    comptime id: []const u8,
    comptime weight_loader: *const tree.KernelNode,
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
                    .store = &node_nax_bf16_store_bf16,
                },
                NAX_BF16_MATMUL_SLOT_CONTRACTS,
            ),
        },
    };
}

/// Composable Metal 4.0 NAX BF16 GEMM with swappable MLX affine Q4_G64 weight loader.
pub const graph_nax_bf16_gemm_q4_g64_bf16: tree.Graph = makeNaxBf16QuantGraph(
    "nax_bf16_gemm_q4_g64_bf16",
    &node_mlx_affine_q4_g64_weight_loader,
);

/// Composable Metal 4.0 NAX BF16 GEMM with swappable MLX affine Q8_G64 weight loader.
pub const graph_nax_bf16_gemm_q8_g64_bf16: tree.Graph = makeNaxBf16QuantGraph(
    "nax_bf16_gemm_q8_g64_bf16",
    &node_mlx_affine_q8_g64_weight_loader,
);

/// Composable Metal 4.0 NAX BF16 GEMM with swappable MLX affine Q2_G64 weight loader.
pub const graph_nax_bf16_gemm_q2_g64_bf16: tree.Graph = makeNaxBf16QuantGraph(
    "nax_bf16_gemm_q2_g64_bf16",
    &node_mlx_affine_q2_g64_weight_loader,
);

fn refNaxBf16ResidualAddStore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_bf16_residual_add_store");
}

fn refNaxBf16BiasAddStore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_bf16_bias_add_store");
}

fn refNaxBf16SiluStore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_bf16_silu_store");
}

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

const TILE_NAX_BF16_K32 = [_]c.TileShape{
    .{ .m = 64, .n = 64, .k = 32 },
    .{ .m = 64, .n = 64, .k = 64 },
    .{ .m = 64, .n = 128, .k = 32 },
    .{ .m = 128, .n = 64, .k = 32 },
    .{ .m = 32, .n = 64, .k = 32 },
    .{ .m = 16, .n = 64, .k = 32 },
    .{ .m = 16, .n = 32, .k = 32 },
};

const VT_FP8_E4M3: c.ValueType = .{ .quant = .fp8_e4m3 };
const VT_GGUF_Q4_0: c.ValueType = .{ .quant = .gguf_q4_0 };
const VT_GGUF_Q8_0: c.ValueType = .{ .quant = .gguf_q8_0 };
const VT_MXFP4: c.ValueType = .{ .quant = .mxfp4 };

fn refFp8E4m3WeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("fp8_e4m3_weight_loader");
}

fn refGgufQ40WeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("gguf_q4_0_weight_loader");
}

fn refGgufQ80WeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("gguf_q8_0_weight_loader");
}

fn refMxfp4WeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("mxfp4_weight_loader");
}

pub const node_fp8_e4m3_weight_loader: tree.KernelNode = tree.KernelNode.init(
    "fp8_e4m3_weight_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_BF16_K32,
        .type_pairs = &.{.{ .in = VT_FP8_E4M3, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_fp8", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "w_scales", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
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
        .cpp_symbol = "Fp8E4m3WeightLoader",
        .cpp_header = "nax_bf16/nax_bf16_formats_loaders.qkh.hpp",
    },
    refFp8E4m3WeightLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_gguf_q4_0_weight_loader: tree.KernelNode = tree.KernelNode.init(
    "gguf_q4_0_weight_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_BF16_K32,
        .type_pairs = &.{.{ .in = VT_GGUF_Q4_0, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_blocks", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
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
        .cpp_symbol = "GgufQ40WeightLoader",
        .cpp_header = "nax_bf16/nax_bf16_formats_loaders.qkh.hpp",
    },
    refGgufQ40WeightLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_gguf_q8_0_weight_loader: tree.KernelNode = tree.KernelNode.init(
    "gguf_q8_0_weight_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_BF16_K32,
        .type_pairs = &.{.{ .in = VT_GGUF_Q8_0, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_blocks", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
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
        .cpp_symbol = "GgufQ80WeightLoader",
        .cpp_header = "nax_bf16/nax_bf16_formats_loaders.qkh.hpp",
    },
    refGgufQ80WeightLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

pub const node_mxfp4_weight_loader: tree.KernelNode = tree.KernelNode.init(
    "mxfp4_weight_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_BF16_K32,
        .type_pairs = &.{.{ .in = VT_MXFP4, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_blocks", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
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
        .cpp_symbol = "Mxfp4WeightLoader",
        .cpp_header = "nax_bf16/nax_bf16_formats_loaders.qkh.hpp",
    },
    refMxfp4WeightLoader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

/// Composable Metal 4.0 NAX BF16 GEMM with swappable FP8 E4M3 weight loader (`k_fold = null`).
pub const graph_nax_bf16_gemm_fp8_e4m3_bf16: tree.Graph = makeNaxBf16QuantGraph(
    "nax_bf16_gemm_fp8_e4m3_bf16",
    &node_fp8_e4m3_weight_loader,
);

/// Composable Metal 4.0 NAX BF16 GEMM with swappable GGUF Q4_0 weight loader (`k_fold = null`).
pub const graph_nax_bf16_gemm_q4_0_bf16: tree.Graph = makeNaxBf16QuantGraph(
    "nax_bf16_gemm_q4_0_bf16",
    &node_gguf_q4_0_weight_loader,
);

/// Composable Metal 4.0 NAX BF16 GEMM with swappable GGUF Q8_0 weight loader (`k_fold = null`).
pub const graph_nax_bf16_gemm_q8_0_bf16: tree.Graph = makeNaxBf16QuantGraph(
    "nax_bf16_gemm_q8_0_bf16",
    &node_gguf_q8_0_weight_loader,
);

/// Composable Metal 4.0 NAX BF16 GEMM with swappable OCP MXFP4 weight loader (`k_fold = null`).
pub const graph_nax_bf16_gemm_mxfp4_bf16: tree.Graph = makeNaxBf16QuantGraph(
    "nax_bf16_gemm_mxfp4_bf16",
    &node_mxfp4_weight_loader,
);

// ── 2D 128x128 Block-Scale FP8 E4M3 Weight Loader, Narrow Decode Core & MoE Core ──

fn refFp8Block128Bf16Loader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("fp8_block128_bf16_loader");
}

fn refNaxBf16NarrowDecodeCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_bf16_narrow_decode_core");
}

fn refNaxBf16MoeCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_bf16_moe_core");
}

fn refNaxBf16MoeWeightedScatterStore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("nax_bf16_moe_weighted_scatter_store");
}

pub const node_fp8_block128_bf16_loader: tree.KernelNode = tree.KernelNode.init(
    "fp8_block128_bf16_loader",
    .{
        .role = .source_loader,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_BF16_K32,
        .type_pairs = &.{.{ .in = VT_FP8_E4M3, .out = VT_BF16 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "w_fp8", .spec = .{ .buffer_ro = .{ .value_type = VT_U8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
            .{ .name = "w_scales", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .group } }, .required = true },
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
        .cpp_symbol = "Fp8Block128Bf16Loader",
        .cpp_header = "nax_bf16/nax_bf16_fp8_block128_loader.qkh.hpp",
    },
    refFp8Block128Bf16Loader,
    METAL_ONLY_BACKEND,
    null,
    null,
);

/// Composable Metal 4.0 NAX BF16 GEMM with swappable 2D 128x128 block-scale FP8 E4M3 loader (`k_fold = null`).
pub const graph_nax_bf16_gemm_fp8_b128_bf16: tree.Graph = makeNaxBf16QuantGraph(
    "nax_bf16_gemm_fp8_b128_bf16",
    &node_fp8_block128_bf16_loader,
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

/// Composable Metal 4.0 NAX BF16 narrow small-M / Split-K decode GEMM (dense BF16 NT).
pub const graph_nax_bf16_narrow_nt_bf16: tree.Graph = makeNaxBf16NarrowGraph(
    "nax_bf16_narrow_nt_bf16",
    &node_bf16_dense_weight_loader,
    &node_nax_bf16_store_bf16,
);

/// Composable Metal 4.0 NAX BF16 narrow small-M / Split-K decode GEMM (dense BF16 NT + residual add).
pub const graph_nax_bf16_narrow_nt_residual_bf16: tree.Graph = makeNaxBf16NarrowGraph(
    "nax_bf16_narrow_nt_residual_bf16",
    &node_bf16_dense_weight_loader,
    &node_nax_bf16_residual_add_store,
);

/// Composable Metal 4.0 NAX BF16 narrow small-M / Split-K decode GEMM (MLX affine Q4_G64).
pub const graph_nax_bf16_narrow_q4_g64_bf16: tree.Graph = makeNaxBf16NarrowGraph(
    "nax_bf16_narrow_q4_g64_bf16",
    &node_mlx_affine_q4_g64_weight_loader,
    &node_nax_bf16_store_bf16,
);

/// Composable Metal 4.0 NAX BF16 narrow small-M / Split-K decode GEMM (MLX affine Q4_G64 + SiLU).
pub const graph_nax_bf16_narrow_q4_g64_silu_bf16: tree.Graph = makeNaxBf16NarrowGraph(
    "nax_bf16_narrow_q4_g64_silu_bf16",
    &node_mlx_affine_q4_g64_weight_loader,
    &node_nax_bf16_silu_store,
);

/// Composable Metal 4.0 NAX BF16 narrow small-M / Split-K decode GEMM (2D 128x128 FP8 E4M3).
pub const graph_nax_bf16_narrow_fp8_b128_bf16: tree.Graph = makeNaxBf16NarrowGraph(
    "nax_bf16_narrow_fp8_b128_bf16",
    &node_fp8_block128_bf16_loader,
    &node_nax_bf16_store_bf16,
);

/// Composable Metal 4.0 NAX BF16 narrow small-M / Split-K decode GEMM (OCP MXFP4).
pub const graph_nax_bf16_narrow_mxfp4_bf16: tree.Graph = makeNaxBf16NarrowGraph(
    "nax_bf16_narrow_mxfp4_bf16",
    &node_mxfp4_weight_loader,
    &node_nax_bf16_store_bf16,
);

pub const node_nax_bf16_moe_weighted_scatter_store: tree.KernelNode = tree.KernelNode.init(
    "nax_bf16_moe_weighted_scatter_store",
    .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = &TILE_NAX_BF16,
        .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
        .width_ratio = RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "scatter_indices", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
            .{ .name = "route_weights", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "y_out", .spec = .{ .buffer_rw = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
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
        .block_k = 16,
        .cpp_symbol = "NaxBf16MoeWeightedScatterStore",
        .cpp_header = "nax_bf16/nax_bf16_moe_core.qkh.hpp",
    },
    refNaxBf16MoeWeightedScatterStore,
    METAL_ONLY_BACKEND,
    null,
    null,
);

const NAX_BF16_MOE_OPERAND_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS_WITH_INDEXED,
    .max_buffers = 8,
};

pub const NAX_BF16_MOE_SLOT_CONTRACTS: tree.GemvSlotContracts = .{
    .act_prepass = NAX_BF16_MATMUL_SLOT_CONTRACTS.act_prepass,
    .act = NAX_BF16_MATMUL_SLOT_CONTRACTS.act,
    .weight = NAX_BF16_MATMUL_SLOT_CONTRACTS.weight,
    .k_fold = NAX_BF16_MATMUL_SLOT_CONTRACTS.k_fold,
    .store = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_NAX_BF16,
        .accepted_type_pairs = &.{ .{ .in = VT_F32, .out = VT_BF16 }, .{ .in = VT_F32, .out = VT_F32 } },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = NAX_BF16_MATMUL_SLOT_CONTRACTS.store.available_context,
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS_WITH_INDEXED, .max_buffers = 4 },
        .supports_load_before_prologue = false,
    },
};

const NAX_BF16_MOE_CORE_CONTRACT: c.NodeContract = .{
    .role = .core_matmul,
    .in_arity = 2,
    .out_arity = 1,
    .granularity = .tile_2d,
    .supported_tiles = &TILE_NAX_BF16,
    .type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
    .width_ratio = RATIO_1_1,
    .output_transform = .none,
    .operands = &.{
        .{ .name = "expert_offsets", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        .{ .name = "token_indices", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        .{ .name = "num_experts", .spec = .scalar_u32, .required = true },
        .{ .name = "total_assignments", .spec = .scalar_u32, .required = true },
        .{ .name = "n_dim", .spec = .scalar_u32, .required = true },
        .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
    },
    .needs_context = c.ContextMask.empty,
    .load_schedule = .default,
    .block_m = 32,
    .block_k = 32,
    .cpp_symbol = "NaxBf16MoeCore",
    .cpp_header = "nax_bf16/nax_bf16_moe_core.qkh.hpp",
};

const NAX_BF16_MOE_TILE_CONFIG: c.MatmulTileConfig = .{
    .bm = 32,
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
};

fn makeNaxBf16MoeGraph(
    comptime id: []const u8,
    comptime weight_loader: *const tree.KernelNode,
    comptime store_hook: *const tree.KernelNode,
) tree.Graph {
    return .{
        .single = .{
            .matmul = tree.MatmulCore.init(
                id,
                NAX_BF16_MOE_CORE_CONTRACT,
                NAX_BF16_MOE_OPERAND_CONSTRAINTS,
                NAX_BF16_MOE_TILE_CONFIG,
                null,
                refNaxBf16MoeCore,
                METAL_ONLY_BACKEND,
                .{
                    .act_prepass = null,
                    .act = &node_nax_bf16_act_loader,
                    .weight = weight_loader,
                    .k_fold = null,
                    .store = store_hook,
                },
                NAX_BF16_MOE_SLOT_CONTRACTS,
            ),
        },
    };
}

/// Composable Metal 4.0 NAX BF16 MoE grouped GEMM (direct BF16 NT, grouped BF16 output).
pub const graph_nax_bf16_moe_nt_bf16: tree.Graph = makeNaxBf16MoeGraph(
    "nax_bf16_moe_nt_bf16",
    &node_bf16_dense_weight_loader,
    &node_nax_bf16_store_bf16,
);

/// Composable Metal 4.0 NAX BF16 MoE grouped GEMM (direct BF16 NT, weighted f32 scatter-add).
pub const graph_nax_bf16_moe_nt_scatter_f32: tree.Graph = makeNaxBf16MoeGraph(
    "nax_bf16_moe_nt_scatter_f32",
    &node_bf16_dense_weight_loader,
    &node_nax_bf16_moe_weighted_scatter_store,
);

/// Composable Metal 4.0 NAX BF16 MoE grouped GEMM (swappable MLX affine Q4_G64, grouped BF16 output).
pub const graph_nax_bf16_moe_q4_g64_bf16: tree.Graph = makeNaxBf16MoeGraph(
    "nax_bf16_moe_q4_g64_bf16",
    &node_mlx_affine_q4_g64_weight_loader,
    &node_nax_bf16_store_bf16,
);

/// Composable Metal 4.0 NAX BF16 MoE grouped GEMM (swappable MLX affine Q4_G64, weighted f32 scatter-add).
pub const graph_nax_bf16_moe_q4_g64_scatter_f32: tree.Graph = makeNaxBf16MoeGraph(
    "nax_bf16_moe_q4_g64_scatter_f32",
    &node_mlx_affine_q4_g64_weight_loader,
    &node_nax_bf16_moe_weighted_scatter_store,
);

/// Composable Metal 4.0 NAX BF16 MoE grouped GEMM (swappable 2D 128x128 FP8 E4M3, grouped BF16 output).
pub const graph_nax_bf16_moe_fp8_b128_bf16: tree.Graph = makeNaxBf16MoeGraph(
    "nax_bf16_moe_fp8_b128_bf16",
    &node_fp8_block128_bf16_loader,
    &node_nax_bf16_store_bf16,
);

/// Composable Metal 4.0 NAX BF16 MoE grouped GEMM (swappable OCP MXFP4, grouped BF16 output).
pub const graph_nax_bf16_moe_mxfp4_bf16: tree.Graph = makeNaxBf16MoeGraph(
    "nax_bf16_moe_mxfp4_bf16",
    &node_mxfp4_weight_loader,
    &node_nax_bf16_store_bf16,
);

/// Composable Metal 4.0 NAX BF16 MoE grouped GEMM (swappable OCP MXFP4, weighted f32 scatter-add).
pub const graph_nax_bf16_moe_mxfp4_scatter_f32: tree.Graph = makeNaxBf16MoeGraph(
    "nax_bf16_moe_mxfp4_scatter_f32",
    &node_mxfp4_weight_loader,
    &node_nax_bf16_moe_weighted_scatter_store,
);
