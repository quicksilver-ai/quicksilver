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
const gen_table = @import("gen_table.zig");
pub const mlx = @import("mlx_graphs.zig");
pub const mlx_compiled = @import("mlx_compiled_graphs.zig");

pub const ALL_BACKENDS: c.BackendImpls = .{
    .metal = .{ .entry_symbol = "qs_fusion_metal", .source_file = "fusion_metal.qk.hpp" },
    .cuda = .{ .entry_symbol = "qs_fusion_cuda", .source_file = "fusion_cuda.qk.hpp" },
    .hip = .{ .entry_symbol = "qs_fusion_hip", .source_file = "fusion_hip.qk.hpp" },
    .rdna4_hsa = .{ .entry_symbol = "qs_fusion_rdna4", .source_file = "fusion_rdna4.qk.hpp" },
};

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16, .float16, .int8, .uint8, .uint32, .int32, .uint64 };
const ALL_QUANTS = [_]c.QuantFormat{ .bf16, .fp16, .hint8_h256, .hint4l_g16_h256, .hint4m_g32_h256, .gguf_q8_0, .mxfp4, .mlx_q4_g64 };

pub const ALL_VT: c.ValueTypeSet = .{
    .dtypes = &ALL_DTYPES,
    .quants = &ALL_QUANTS,
};

pub const ALL_ADDR: c.AddrSpaceSet = .{
    .device_global = true,
    .constant = true,
    .threadgroup = false,
};

pub const ALL_DOMAINS: c.IndexDomainSet = .{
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

pub const ALL_DOMAINS_WITH_INDEXED: c.IndexDomainSet = .{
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
pub const TILE_1x64x16 = [_]c.TileShape{ .{ .m = 1, .n = 64, .k = 16 }, .{ .m = 16, .n = 16, .k = 16 } };
pub const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };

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

pub const METAL_ONLY_BACKEND: c.BackendImpls = .{
    .metal = .{ .entry_symbol = "qs_fusion_metal", .source_file = "fusion_metal.qk.hpp" },
    .cuda = null,
    .hip = null,
    .rdna4_hsa = null,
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

pub fn refMapCore(ctx: *tree.CpuRefContext) anyerror!void {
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

pub const ROOT_OPERAND_CONSTRAINTS: c.OperandConstraints = .{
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
pub const meta_down_proj_hint8_residual: gen_table.GraphMeta = .{
    .aot_backends = &.{ .metal, .cuda, .hip, .rdna4_hsa },
    .emit_device = false,
    .group = .smoke,
};
pub const graph_down_proj_hint8_residual: tree.Graph = .{
    .single = .{
        .gemv = .{
            .id = "down_proj_hint8_residual",
            .contract = GEMV_CORE_CONTRACT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .smem_bytes = 0,
            .metal_attrs = .full,
            .fn_const_params = &.{},
            .cpu_ref = refGemv,
            .impls = ALL_BACKENDS,
            .metal_std = .metal3_2,
            .consumed_slots = tree.GemvConsumedSlots.standard,
            .index_slots = tree.GemvIndexSlots.none,
            .index_slot_contracts = tree.GemvIndexSlotContracts.default_contracts,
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
pub const meta_map_hint8_to_bf16: gen_table.GraphMeta = .{
    .aot_backends = &.{ .metal, .cuda },
    .emit_device = false,
    .group = .smoke,
};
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
            .smem_decls = &.{},
            .metal_attrs = .full,
            .metal_std = .metal3_2,
            .fn_const_params = &.{},
            .cpu_ref = refMapCore,
            .impls = ALL_BACKENDS,
            .consumed_slots = tree.MapConsumedSlots.standard,
            .index_slots = tree.MapIndexSlots.none,
            .index_slot_contracts = tree.MapIndexSlotContracts.default_contracts,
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
pub const meta_linear_rms_scale: gen_table.GraphMeta = .{
    .aot_backends = &.{ .metal, .cuda },
    .emit_device = false,
    .group = .smoke,
};
pub const graph_linear_rms_scale: tree.Graph = .{
    .single = .{
        .gemv = .{
            .id = "linear_rms_scale",
            .contract = GEMV_CORE_CONTRACT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .smem_bytes = 0,
            .metal_attrs = .full,
            .fn_const_params = &.{},
            .cpu_ref = refGemv,
            .impls = ALL_BACKENDS,
            .metal_std = .metal3_2,
            .consumed_slots = tree.GemvConsumedSlots.standard,
            .index_slots = tree.GemvIndexSlots.none,
            .index_slot_contracts = tree.GemvIndexSlotContracts.default_contracts,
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
pub const meta_linear_down_residual: gen_table.GraphMeta = .{
    .aot_backends = &.{ .metal, .rdna4_hsa },
    .emit_device = false,
    .group = .smoke,
};
pub const graph_linear_down_residual: tree.Graph = .{
    .single = .{
        .gemv = .{
            .id = "linear_down_residual",
            .contract = GEMV_CORE_CONTRACT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .smem_bytes = 0,
            .metal_attrs = .full,
            .fn_const_params = &.{},
            .cpu_ref = refGemv,
            .impls = ALL_BACKENDS,
            .metal_std = .metal3_2,
            .consumed_slots = tree.GemvConsumedSlots.standard,
            .index_slots = tree.GemvIndexSlots.none,
            .index_slot_contracts = tree.GemvIndexSlotContracts.default_contracts,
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
pub const meta_rope_append_kv: gen_table.GraphMeta = .{
    .aot_backends = &.{ .metal, .hip },
    .emit_device = false,
    .group = .smoke,
};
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
            .fn_const_params = &.{},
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
pub const meta_smoke_map_identity: gen_table.GraphMeta = .{ .aot_backends = &.{ .metal, .cuda }, .group = .smoke };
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
            .smem_decls = &.{},
            .metal_attrs = .full,
            .metal_std = .metal3_2,
            .fn_const_params = &.{},
            .cpu_ref = refMapCore,
            .impls = ALL_BACKENDS,
            .consumed_slots = tree.MapConsumedSlots.standard,
            .index_slots = tree.MapIndexSlots.none,
            .index_slot_contracts = tree.MapIndexSlotContracts.default_contracts,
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
pub const meta_smoke_map_scaled: gen_table.GraphMeta = .{ .aot_backends = &.{ .metal, .cuda }, .group = .smoke };
pub const graph_smoke_map_scaled: tree.Graph = .{
    .single = .{
        .map = .{
            .id = "smoke_map_scaled",
            .contract = graph_smoke_map_identity.single.map.contract,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .smem_bytes = 0,
            .smem_decls = &.{},
            .metal_attrs = .full,
            .metal_std = .metal3_2,
            .fn_const_params = &.{},
            .cpu_ref = refMapCore,
            .impls = ALL_BACKENDS,
            .consumed_slots = tree.MapConsumedSlots.standard,
            .index_slots = tree.MapIndexSlots.none,
            .index_slot_contracts = tree.MapIndexSlotContracts.default_contracts,
            .slots = .{
                .in = &node_scale_f32_hook,
                .store = &node_store_bf16_elem,
            },
            .slot_contracts = graph_smoke_map_identity.single.map.slot_contracts,
        },
    },
};

/// Portable device smoke graph 2b (typed `smem_decls` covering all 9 `SmemElemType` variants
/// + `MetalAttrProfile.minimal_tidx`, compiled by both Metal AIR and CUDA/NVPTX CI checks).
pub const SMOKE_TYPED_SMEM_DECLS = [_]c.SmemArrayDecl{
    .{ .name = "s_u8", .elem_type = .u8, .count = 32 },
    .{ .name = "s_i8", .elem_type = .i8, .count = 32 },
    .{ .name = "s_u16", .elem_type = .u16, .count = 32 },
    .{ .name = "s_f16", .elem_type = .f16, .count = 32 },
    .{ .name = "s_bf16", .elem_type = .bf16, .count = 32 },
    .{ .name = "s_u32", .elem_type = .u32, .count = 32 },
    .{ .name = "s_i32", .elem_type = .i32, .count = 32 },
    .{ .name = "s_f32", .elem_type = .f32, .count = 32 },
    .{ .name = "s_au32", .elem_type = .atomic_u32, .count = 32 },
};

pub const meta_smoke_map_typed_smem_tidx: gen_table.GraphMeta = .{ .aot_backends = &.{ .metal, .cuda }, .group = .smoke };
pub const graph_smoke_map_typed_smem_tidx: tree.Graph = .{
    .single = .{
        .map = tree.MapCore.initTypedSmem(
            "smoke_map_typed_smem_tidx",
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
                    .{ .name = "total_elems", .spec = .scalar_u32, .required = true },
                },
                .needs_context = c.ContextMask.empty,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = 1,
                .cpp_symbol = "TypedSmemMapCore",
                .cpp_header = "fusion/map_core.qkh.hpp",
            },
            ROOT_OPERAND_CONSTRAINTS,
            &SMOKE_TYPED_SMEM_DECLS,
            .minimal_tidx,
            refMapCore,
            ALL_BACKENDS,
            .{
                .in = &node_bf16_elem_loader,
                .store = &node_store_bf16_elem,
            },
            .{
                .in = .{
                    .accepted_granularity = .element,
                    .accepted_tiles = &TILE_1x64x16,
                    .accepted_type_pairs = &.{.{ .in = VT_BF16, .out = VT_F32 }},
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
        ),
    },
};

/// Portable device smoke graph 3 (empty optional slot zero-overhead proof):
/// `RopeCore(.epilogue = null)` exercises the empty-slot identity evaluator (`eval_epilogue`).
pub const meta_smoke_rope_empty: gen_table.GraphMeta = .{ .aot_backends = &.{ .metal, .cuda }, .group = .smoke };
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
            .fn_const_params = &.{},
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
    /// First-class kernel group tag; `contract.pipelineMathMode(math_order, group)` is the single
    /// owner of the compile `MathMode` (zero copied mode fields across matrix entries).
    group: c.KernelGroup,
    /// Optional explicit multi-mode AOT list for `mlx_*`-reachable native graphs; `null` uses
    /// `contract.pipelineMathMode(math_order, group)`.
    modes: ?[]const c.MathMode,
};

/// Explicit multi-mode AOT entry for `mlx_*`-reachable native graphs that precompile in more
/// than one `MathMode` (zero defaults). `.mlx_stock` admission is fail-closed in `fusion_gen_main.zig`.
pub const GraphModeSpec = struct {
    graph_id: []const u8,
    modes: []const c.MathMode,
};

/// Graphs with complete portable device core + hook `.qkh.hpp` implementations emitted by
/// `qs-fusion-gen --device-msl` into the build-time generated `qs_fusion_generated` module.
/// Auto-collected from every `pub const graph_*: tree.Graph` in this module plus
/// `mlx_compiled.MATRIX` and `mlx.MATRIX` (single source of truth; no hand-kept lists).
const GROUP_DEFAULTS: gen_table.GroupDefaults = .{ .group = .qwen4 };

// External downstream consumer declarations (turbonax `groups/dflash2`):
// kept as graph/node definitions without emitting in-repo AOT or Metal units (#1644).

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

pub const meta_drf04_swiglu: gen_table.GraphMeta = .{
    .aot_backends = &.{},
    .emit_device = false,
    .group = .qwen4,
};
pub const graph_drf04_swiglu: tree.Graph = .{
    .single = .{
        .map = .{
            .id = "drf04_swiglu",
            .contract = graph_smoke_map_identity.single.map.contract,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .smem_bytes = 0,
            .smem_decls = &.{},
            .metal_attrs = .full,
            .metal_std = .metal3_2,
            .fn_const_params = &.{},
            .cpu_ref = refMapCore,
            .impls = METAL_ONLY_BACKEND,
            .consumed_slots = tree.MapConsumedSlots.standard,
            .index_slots = tree.MapIndexSlots.none,
            .index_slot_contracts = tree.MapIndexSlotContracts.default_contracts,
            .slots = .{
                .in = &node_split_gate_up_swiglu,
                .store = &node_store_bf16_hw_elem,
            },
            .slot_contracts = .{ .in = PR1B_IN_SLOT_BF16, .store = PR1B_STORE_SLOT_BF16 },
        },
    },
};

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

pub const meta_drf05_qkv_norm_rope: gen_table.GraphMeta = .{
    .aot_backends = &.{},
    .emit_device = false,
    .group = .qwen4,
};
pub const graph_drf05_qkv_norm_rope: tree.Graph = .{
    .single = .{
        .map = .{
            .id = "drf05_qkv_norm_rope",
            .contract = HEAD_NORM_ROPE_CONTRACT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .smem_bytes = 0,
            .smem_decls = &.{},
            .metal_attrs = .full,
            .metal_std = .metal3_2,
            .fn_const_params = &.{},
            .cpu_ref = refMapCore,
            .impls = METAL_ONLY_BACKEND,
            .consumed_slots = tree.MapConsumedSlots.standard,
            .index_slots = tree.MapIndexSlots.none,
            .index_slot_contracts = tree.MapIndexSlotContracts.default_contracts,
            .slots = .{ .in = &node_packed_head_loader, .store = &node_qkv_split_store },
            .slot_contracts = .{ .in = PR1B_IN_SLOT_BF16, .store = PR1B_STORE_SLOT_BF16 },
        },
    },
};

pub const HEAD_NORM_ROPE_MLX_CONTRACT: c.NodeContract = .{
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
        .{ .name = "log2_theta", .spec = .scalar_f32, .required = true },
    },
    .needs_context = c.ContextMask.empty,
    .load_schedule = .default,
    .block_m = 1,
    .block_k = 1,
    .cpp_symbol = "HeadNormRopeMlxCore",
    .cpp_header = "fusion/head_norm_rope_core.qkh.hpp",
};

pub const meta_drf05_qkv_norm_rope_mlx: gen_table.GraphMeta = .{
    .aot_backends = &.{},
    .emit_device = false,
    .group = .qwen4,
};
pub const graph_drf05_qkv_norm_rope_mlx: tree.Graph = .{
    .single = .{
        .map = .{
            .id = "drf05_qkv_norm_rope_mlx",
            .contract = HEAD_NORM_ROPE_MLX_CONTRACT,
            .operand_constraints = ROOT_OPERAND_CONSTRAINTS,
            .smem_bytes = 0,
            .smem_decls = &.{},
            .metal_attrs = .full,
            .metal_std = .metal3_2,
            .fn_const_params = &.{},
            .cpu_ref = refMapCore,
            .impls = METAL_ONLY_BACKEND,
            .consumed_slots = tree.MapConsumedSlots.standard,
            .index_slots = tree.MapIndexSlots.none,
            .index_slot_contracts = tree.MapIndexSlotContracts.default_contracts,
            .slots = .{ .in = &node_packed_head_loader, .store = &node_qkv_split_store },
            .slot_contracts = .{ .in = PR1B_IN_SLOT_BF16, .store = PR1B_STORE_SLOT_BF16 },
        },
    },
};

/// Refuses any contract that does not bind the additive MLX 0.33.0 core (`HeadNormRopeMlxCore`
/// with `log2_theta` and without legacy `log_theta`), preventing silent fallback to legacy
/// `HeadNormRopeCore`.
pub fn requireHeadNormRopeMlxContract(node_contract: c.NodeContract) error{LegacyHeadNormRopeContract}!void {
    if (!std.mem.eql(u8, node_contract.cpp_symbol, "HeadNormRopeMlxCore")) {
        return error.LegacyHeadNormRopeContract;
    }
    var has_log2_theta = false;
    for (node_contract.operands) |op| {
        if (std.mem.eql(u8, op.name, "log_theta")) {
            return error.LegacyHeadNormRopeContract;
        }
        if (std.mem.eql(u8, op.name, "log2_theta") and op.spec == .scalar_f32 and op.required) {
            has_log2_theta = true;
        }
    }
    if (!has_log2_theta) {
        return error.LegacyHeadNormRopeContract;
    }
}

pub const DEVICE_SMOKE_GRAPHS =
    gen_table.collectDeviceGraphs(@This(), GROUP_DEFAULTS) ++
    mlx_compiled.MATRIX ++
    mlx.MATRIX;

/// Single-source Phase 1 AOT build matrix, auto-collected from every `pub const graph_*: tree.Graph`
/// declaration with per-graph backend/group/mode metadata standing beside each graph.
pub const PHASE1_AOT_MATRIX =
    gen_table.collectAotMatrix(@This(), GROUP_DEFAULTS) ++
    mlx_compiled.MATRIX ++
    mlx.MATRIX;

pub fn graphRootId(graph: tree.Graph) []const u8 {
    return switch (graph) {
        .single => |r| r.id(),
        .horizontal => |h| h.id,
    };
}

/// Comptime lookup of a device graph's `KernelGroup` by graph root ID inside `dev_matrix`.
pub fn graphGroupIn(comptime dev_matrix: []const AotMatrixEntry, comptime root_id: []const u8) c.KernelGroup {
    @setEvalBranchQuota(250_000);
    return comptime blk: {
        @setEvalBranchQuota(250_000);
        for (dev_matrix) |entry| {
            if (std.mem.eql(u8, graphRootId(entry.graph), root_id)) {
                break :blk entry.group;
            }
        }
        @compileError("graph root id not found in DEVICE_SMOKE_GRAPHS: " ++ root_id);
    };
}

/// Comptime lookup of a fusion-owned device graph's `KernelGroup` by graph root ID.
pub fn graphGroup(comptime root_id: []const u8) c.KernelGroup {
    return graphGroupIn(&DEVICE_SMOKE_GRAPHS, root_id);
}

/// Comptime proof that every AOT matrix entry satisfies all Phase 1 rules & backend
/// availability, and that every device-matrix entry agrees on `.group` with the AOT matrix.
pub fn validateMatrices(comptime aot_matrix: []const AotMatrixEntry, comptime dev_matrix: []const AotMatrixEntry) void {
    @setEvalBranchQuota(30_000_000);
    for (aot_matrix) |entry| {
        _ = tree.assertValidGraph(entry.graph, entry.math_order, entry.backend);
    }
    for (dev_matrix) |dev_entry| {
        const dev_id = graphRootId(dev_entry.graph);
        var found = false;
        for (aot_matrix) |aot_entry| {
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

comptime {
    validateMatrices(&PHASE1_AOT_MATRIX, &DEVICE_SMOKE_GRAPHS);
}

pub const DownProjHint8Params = params.HostParamsType(graph_down_proj_hint8_residual.single);
pub const MapHint8Params = params.HostParamsType(graph_map_hint8_to_bf16.single);
pub const LinearRmsScaleParams = params.HostParamsType(graph_linear_rms_scale.single);
pub const LinearDownResidualParams = params.HostParamsType(graph_linear_down_residual.single);
pub const RopeAppendKvParams = params.HostParamsType(graph_rope_append_kv.single);
pub const SmokeMapIdentityParams = params.HostParamsType(graph_smoke_map_identity.single);
pub const SmokeMapScaledParams = params.HostParamsType(graph_smoke_map_scaled.single);
pub const SmokeRopeEmptyParams = params.HostParamsType(graph_smoke_rope_empty.single);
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

// ── Class-B Fusion Extensions X1-X5 Nodes & Graphs ───────────────

const TILE_1x256x256 = [_]c.TileShape{.{ .m = 1, .n = 256, .k = 256 }};

pub fn splitmix64Sign(k_global: u64) f32 {
    var z: u64 = k_global +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z = z ^ (z >> 31);
    return if ((z & 1) == 0) 1.0 else -1.0;
}

/// Apply device-identical X1 SplitMix64 block sign flips in place (`SplitmixBlockSignHook`:
/// `blk_in_row = (blocks_per_row != 0) ? (blk % blocks_per_row) : 0`, `k_in_row = blk_in_row * 256 + k_idx`).
pub fn applyX1SplitmixBlockSign(values: []f32, blocks_per_row: u32) void {
    for (values, 0..) |*v, i| {
        const blk: u32 = @intCast(i / 256);
        const k_idx: u32 = @intCast(i % 256);
        const blk_in_row: u32 = if (blocks_per_row != 0) (blk % blocks_per_row) else 0;
        const k_in_row: u64 = @as(u64, blk_in_row) * 256 + @as(u64, k_idx);
        v.* *= splitmix64Sign(k_in_row);
    }
}

fn refX1SplitmixSign(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("x1_splitmix_block_sign");
    const row_stride: usize = if (ctx.cols > 0) ctx.cols else ctx.values.len;
    if (row_stride == 0) return;
    if ((row_stride % 256) != 0) return error.InvalidShape;
    const blocks_per_row: u32 = @intCast(row_stride / 256);
    applyX1SplitmixBlockSign(ctx.values, blocks_per_row);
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
pub const meta_x1_fwht256_quant_i8: gen_table.GraphMeta = .{ .aot_backends = &.{ .metal, .cuda }, .group = .smoke };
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
pub const meta_x2_row_prepass_rmsnorm: gen_table.GraphMeta = .{ .aot_backends = &.{ .metal, .cuda }, .group = .smoke };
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
pub const meta_x3_tee_store: gen_table.GraphMeta = .{ .aot_backends = &.{ .metal, .cuda }, .group = .smoke };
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
pub const meta_x3_horizontal_sibling: gen_table.GraphMeta = .{ .aot_backends = &.{ .metal, .cuda }, .group = .smoke };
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
pub const meta_x4_indexed_gather_scatter: gen_table.GraphMeta = .{ .aot_backends = &.{ .metal, .cuda }, .group = .smoke };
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
pub const meta_x5_grouped_combine: gen_table.GraphMeta = .{ .aot_backends = &.{ .metal, .cuda }, .group = .smoke };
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

pub const meta_x8_route_histogram: gen_table.GraphMeta = .{ .group = .smoke };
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

pub const meta_x9_fixed_point_scatter: gen_table.GraphMeta = .{ .group = .smoke };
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

pub const meta_x11_tree_window_mask: gen_table.GraphMeta = .{ .group = .smoke };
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

pub const meta_x12_causal_conv_stencil: gen_table.GraphMeta = .{ .group = .smoke };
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

pub const meta_x13_dual_stream_loader: gen_table.GraphMeta = .{ .group = .smoke };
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

pub const meta_x14_row_argmax: gen_table.GraphMeta = .{ .group = .smoke };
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

pub const meta_x15_bounded_topk: gen_table.GraphMeta = .{ .group = .smoke };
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

pub const meta_x16_int8_per_channel: gen_table.GraphMeta = .{ .group = .smoke };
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
