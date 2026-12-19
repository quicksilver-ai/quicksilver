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
const VT_I32: c.ValueType = .{ .dtype = .int32 };
const VT_HINT8: c.ValueType = .{ .quant = .hint8_h256 };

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

pub const AotMatrixEntry = struct {
    graph: tree.Graph,
    math_order: c.MathOrder,
    backend: c.BackendKind,
    group: c.KernelGroup,
};

/// Graphs with complete portable device core + hook `.qkh.hpp` implementations emitted by
/// `qs-fusion-gen --device-msl` into the build-time generated `qs_fusion_generated` module.
pub const DEVICE_SMOKE_GRAPHS = [_]AotMatrixEntry{
    .{ .graph = graph_smoke_map_identity, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_smoke_map_scaled, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    .{ .graph = graph_smoke_rope_empty, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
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
};

pub fn graphRootId(graph: tree.Graph) []const u8 {
    return switch (graph) {
        .single => |r| r.id(),
    };
}

/// Comptime lookup of a device graph's `KernelGroup` by graph root ID (single source of truth).
pub fn graphGroup(comptime root_id: []const u8) c.KernelGroup {
    inline for (DEVICE_SMOKE_GRAPHS) |entry| {
        if (comptime std.mem.eql(u8, graphRootId(entry.graph), root_id)) {
            return entry.group;
        }
    }
    @compileError("graph root id not found in DEVICE_SMOKE_GRAPHS: " ++ root_id);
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
