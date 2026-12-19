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

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16, .float16, .int8, .uint8, .uint32, .int32 };
const ALL_QUANTS = [_]c.QuantFormat{ .bf16, .fp16, .hint8_h256, .mlx_q4_g64 };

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
};

const TILE_16x16x16 = [_]c.TileShape{.{ .m = 16, .n = 16, .k = 16 }};
const TILE_1x64x16 = [_]c.TileShape{ .{ .m = 1, .n = 64, .k = 16 }, .{ .m = 16, .n = 16, .k = 16 } };
const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };

const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_I8: c.ValueType = .{ .dtype = .int8 };
const VT_I32: c.ValueType = .{ .dtype = .int32 };
const VT_HINT8: c.ValueType = .{ .quant = .hint8_h256 };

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

fn refInt8TileWeightLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("int8_tile_weight_loader");
}

fn refInt8PairedGateUpLoader(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("int8_paired_gate_up_loader");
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
        .cpp_header = "fusion/nax_k_fold_hooks.qkh.hpp",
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
        .cpp_header = "fusion/nax_k_fold_hooks.qkh.hpp",
    },
    .cpu_ref = refInt8PairedGateUpLoader,
    .impls = METAL_ONLY_BACKEND,
    .prologue = null,
    .epilogue = null,
};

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
        .cpp_header = "fusion/nax_k_fold_hooks.qkh.hpp",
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
        .cpp_header = "fusion/nax_k_fold_hooks.qkh.hpp",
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
        .cpp_header = "fusion/nax_k_fold_hooks.qkh.hpp",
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
        .cpp_header = "fusion/nax_k_fold_hooks.qkh.hpp",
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
        .cpp_header = "fusion/nax_k_fold_hooks.qkh.hpp",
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
        .cpp_header = "fusion/nax_k_fold_hooks.qkh.hpp",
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
        .type_pairs = &.{.{ .in = VT_I8, .out = VT_F32 }},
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
        .cpp_header = "fusion/nax_k_fold_hooks.qkh.hpp",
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
        .cpp_header = "fusion/nax_k_fold_hooks.qkh.hpp",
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
        .cpp_header = "fusion/nax_gemm_epilogues.qkh.hpp",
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
        .cpp_header = "fusion/nax_gemm_epilogues.qkh.hpp",
    },
    .cpu_ref = refNaxRowScaleStoreBf16,
    .impls = METAL_ONLY_BACKEND,
    .prologue = null,
    .epilogue = null,
};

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
        .cpp_header = "fusion/nax_gemm_epilogues.qkh.hpp",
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
        .cpp_header = "fusion/nax_gemm_epilogues.qkh.hpp",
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
        .cpp_header = "fusion/nax_gemm_epilogues.qkh.hpp",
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
        .cpp_header = "fusion/nax_gemm_epilogues.qkh.hpp",
    },
    .cpu_ref = refNaxSwigluFwhtScale,
    .impls = METAL_ONLY_BACKEND,
    .prologue = null,
    .epilogue = &node_nax_swiglu_fwht_quant_store,
};

pub const NAX_MATMUL_SLOT_CONTRACTS: tree.GemvSlotContracts = .{
    .act_prepass = GEMV_SLOT_CONTRACTS.act_prepass,
    .act = GEMV_SLOT_CONTRACTS.act,
    .weight = .{
        .accepted_granularity = .tile_2d,
        .accepted_tiles = &TILE_NAX_I8,
        .accepted_type_pairs = &.{ .{ .in = VT_I8, .out = VT_I8 }, .{ .in = VT_I8, .out = VT_F32 } },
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
        .operand_constraints = .{ .allowed_value_types = ALL_VT, .allowed_addr_spaces = ALL_ADDR, .allowed_index_domains = ALL_DOMAINS, .max_buffers = 4 },
        .supports_load_before_prologue = false,
    },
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
        .{ .name = "x_q", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        .{ .name = "m_dim", .spec = .scalar_u32, .required = true },
        .{ .name = "n_dim", .spec = .scalar_u32, .required = true },
        .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
    },
    .needs_context = c.ContextMask.empty,
    .load_schedule = .default,
    .block_m = 64,
    .block_k = 256,
    .cpp_symbol = "NaxMatmulCore",
    .cpp_header = "fusion/nax_matmul_core.qkh.hpp",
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
            },
            .cpu_ref = refNaxMatmulCore,
            .impls = METAL_ONLY_BACKEND,
            .slots = .{
                .act_prepass = null,
                .act = null,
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
            },
            .cpu_ref = refNaxMatmulCore,
            .impls = METAL_ONLY_BACKEND,
            .slots = .{
                .act_prepass = null,
                .act = null,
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
            },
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
            },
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
            },
            .cpu_ref = refNaxMatmulCore,
            .impls = METAL_ONLY_BACKEND,
            .slots = .{
                .act_prepass = null,
                .act = null,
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
            },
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
                },
                .cpu_ref = refNaxMatmulCore,
                .impls = METAL_ONLY_BACKEND,
                .slots = .{
                    .act_prepass = null,
                    .act = null,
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
            },
            .cpu_ref = refNaxMatmulCore,
            .impls = METAL_ONLY_BACKEND,
            .slots = .{
                .act_prepass = null,
                .act = null,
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
            },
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
            },
            .cpu_ref = refNaxMatmulCore,
            .impls = METAL_ONLY_BACKEND,
            .slots = .{
                .act_prepass = null,
                .act = null,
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
            },
            .cpu_ref = refNaxMatmulCore,
            .impls = METAL_ONLY_BACKEND,
            .slots = .{
                .act_prepass = null,
                .act = null,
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
            },
            .cpu_ref = refNaxMatmulCore,
            .impls = METAL_ONLY_BACKEND,
            .slots = .{
                .act_prepass = null,
                .act = null,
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
            },
            .cpu_ref = refNaxMatmulCore,
            .impls = METAL_ONLY_BACKEND,
            .slots = .{
                .act_prepass = null,
                .act = null,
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
            },
            .cpu_ref = refNaxMatmulCore,
            .impls = METAL_ONLY_BACKEND,
            .slots = .{
                .act_prepass = null,
                .act = null,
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
                    .{ .name = "x_rot", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
                    .{ .name = "m_dim", .spec = .scalar_u32, .required = true },
                    .{ .name = "n_dim", .spec = .scalar_u32, .required = true },
                    .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 16,
                .block_k = 256,
                .cpp_symbol = "NaxW8a16Core",
                .cpp_header = "fusion/nax_matmul_core.qkh.hpp",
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
            },
            .cpu_ref = refNaxMatmulCore,
            .impls = METAL_ONLY_BACKEND,
            .slots = .{
                .act_prepass = null,
                .act = null,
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
            },
            .cpu_ref = refNaxMatmulCore,
            .impls = METAL_ONLY_BACKEND,
            .slots = graph_nax_w8a16_b256f_bf16.single.matmul.slots,
            .slot_contracts = NAX_MATMUL_SLOT_CONTRACTS,
        },
    },
};

pub const AotMatrixEntry = struct {
    graph: tree.Graph,
    math_order: c.MathOrder,
    backend: c.BackendKind,
    /// First-class kernel group tag; `contract.pipelineMathMode(math_order, group)` is the single
    /// owner of the compile `MathMode` (zero copied mode fields across matrix entries).
    group: c.KernelGroup,
};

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
};

pub fn graphRootId(graph: tree.Graph) []const u8 {
    return switch (graph) {
        .single => |r| r.id(),
        .two_stage => |ts| ts.id,
    };
}

/// Comptime lookup of a device graph's `KernelGroup` by graph root ID (single source of truth).
pub fn graphGroup(comptime root_id: []const u8) c.KernelGroup {
    return comptime blk: {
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
    @setEvalBranchQuota(200_000);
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
