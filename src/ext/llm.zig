//! `quicksilver.ext.llm` — High-Level Deterministic LLM Inference Primitives.
//!
//! Portable across Metal, CUDA, Direct RDNA 4 HSA-AQL, and HIP via `KernelBundle`.
//! Covers the exact fused operations every modern LLM engine needs (and MLX lacks):
//!   - `rmsNormResidual`: fused `x += residual; normed = rms_norm(x, w, eps)`
//!   - `fusedSwiglu` / `fusedGeglu`: fused split-projection activation
//!   - `ropePagedKvAppendForTest`: test-only fused QK-RMSNorm + RoPE + in-place Paged KV Cache append (fenced from public API until backed by `kv.Ledger`)
//!   - `pagedGqaAttentionForTest`: test-only deterministic Paged GQA FlashAttention (fenced from public API until backed by `kv.Ledger`)
//!   - `moeRouteTopK`: deterministic Softmax / Sigmoid+Bias MoE Top-K router
//!   - `greedyArgmax`: deterministic parallel `[B, V]` argmax (lowest-index tie breaking)
//!   - `gdnStep`: fused DeltaNet / GDN in-place recurrent state step
//!   - `QuantWeight` + `quantLinear`: unified multi-format quantized linear dispatch

const std = @import("std");
const op_contract = @import("op_contract");
const kg_llm = @import("quickgroup_llm");
const kg_elem = @import("quickgroup_elem");
const metal_units = @import("metal_units");
const types = @import("../types.zig");
const device = @import("../device.zig");
const encoder = @import("../encoder.zig");
const ops = @import("../ops.zig");
const Error = types.Error;
const Tensor = types.Tensor;
const Device = device.Device;
const Pipeline = device.Pipeline;
const PipelineCache = device.PipelineCache;
const Encoder = encoder.Encoder;
const KernelBundle = device.KernelBundle;

const gate_up_entry = "qs_llm_fused_gate_up_bf16";

fn resolveGroupMathMode(kind: device.BackendKind, declared: kg_llm.UnitMathMode) types.MathMode {
    return metal_units.llmUnitMathMode(kind == .metal, declared);
}

pub fn groupLlmCoreBundle(kind: device.BackendKind, fn_name_z: [:0]const u8) KernelBundle {
    return .{
        .fn_name_z = fn_name_z,
        .msl_source = kg_llm.CORE_MSL,
        .math_mode = resolveGroupMathMode(kind, kg_llm.CORE_MATH_MODE),
    };
}

pub fn groupLlmArgmaxPartialsBundle(kind: device.BackendKind, fn_name_z: [:0]const u8) KernelBundle {
    return .{
        .fn_name_z = fn_name_z,
        .msl_source = kg_llm.ARGMAX_PARTIALS_MSL,
        .math_mode = resolveGroupMathMode(kind, kg_llm.ARGMAX_PARTIALS_MATH_MODE),
    };
}

fn getGroupLlmPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8) Error!Pipeline {
    const bundle = groupLlmCoreBundle(dev.vt.kind, fn_name_z);
    return cache.getOrCompileBundle(dev, bundle);
}

pub fn groupLlmTranscendentalBundle(kind: device.BackendKind, fn_name_z: [:0]const u8) KernelBundle {
    return .{
        .fn_name_z = fn_name_z,
        .msl_source = kg_llm.TRANSCENDENTAL_MSL,
        .cuda_source = if (std.mem.eql(u8, fn_name_z, gate_up_entry)) @embedFile("../cuda/fused_gate_up.cu") else null,
        .math_mode = resolveGroupMathMode(kind, kg_llm.TRANSCENDENTAL_MATH_MODE),
    };
}

fn getGroupLlmTranscendentalPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8) Error!Pipeline {
    const bundle = groupLlmTranscendentalBundle(dev.vt.kind, fn_name_z);
    return cache.getOrCompileBundle(dev, bundle);
}

pub const RmsNormResidualArg = enum(u8) {
    x = 0,
    residual = 1,
    weight = 2,
    x_out = 3,
    normed = 4,
};

pub const RmsNormResidualRoute = enum(u8) {
    metal = 0,
};

pub const RmsNormResidualDims = struct {
    M: u32,
    H: u32,
};

fn rmsNormResidualDims(
    facts: *const op_contract.Facts(RmsNormResidualArg),
    _: void,
) op_contract.Error!op_contract.Need(RmsNormResidualArg, RmsNormResidualDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    if (xf.ndim == 0) return error.InvalidShape;
    const H = try op_contract.checkedPosDimU32(xf.shape[xf.ndim - 1]);
    const total = try op_contract.checkedElemCount(xf);
    const M_u64 = total / H;
    if (M_u64 > op_contract.index_limit) return error.InvalidShape;
    return .{
        .dims = .{ .M = @intCast(M_u64), .H = H },
        .elems = .init(.{
            .x = total,
            .residual = total,
            .weight = H,
            .x_out = total,
            .normed = total,
        }),
    };
}

/// Argument contract for `rmsNormResidual` (`packages/groups/llm/kernels/qs_llm_core.qk.hpp`):
/// - `x_out` is `buffer_rw` (stores `xo[h]` then loads `xo[h]`) with `in_place_with = .x`.
/// - `normed` is `buffer_wo` (stores `no[h]` only, never loads it).
/// - `weight` is optional, `row_contiguous` on `.metal` (reads `w[h]`), with `extent = .at_least`.
pub const rms_norm_residual_contract: op_contract.OpContract(
    RmsNormResidualArg,
    RmsNormResidualRoute,
    void,
    RmsNormResidualDims,
) = .{
    .args = .init(.{
        .x = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.at_least_1,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .residual = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(RmsNormResidualArg.x),
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .weight = .{
            .role = .buffer_ro,
            .required = false,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(RmsNormResidualArg.x),
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .x_out = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(RmsNormResidualArg.x),
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = @intFromEnum(RmsNormResidualArg.x),
        },
        .normed = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(RmsNormResidualArg.x),
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal = &.{"qs_llm_rmsnorm_residual_bf16"},
    }),
    .dims = rmsNormResidualDims,
};

fn rmsNormResidualRoute(dev: Device) Error!RmsNormResidualRoute {
    return switch (dev.vt.kind) {
        .metal => .metal,
        .cuda, .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

fn dispatchRmsNormResidualMetal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    residual: Tensor,
    weight: ?Tensor,
    x_out: Tensor,
    normed: Tensor,
    eps: f32,
    v: op_contract.Validated(RmsNormResidualRoute, RmsNormResidualDims),
) Error!void {
    if (v.dims.M == 0) return;
    const params: kg_llm.RmsResParams = .{
        .M = v.dims.M,
        .H = v.dims.H,
        .eps = eps,
        .has_weight = if (weight != null) 1 else 0,
    };
    const pso = try getGroupLlmTranscendentalPso(dev, cache, rms_norm_residual_contract.kernels.get(v.route)[0]);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(residual, 1);
    try enc.setTensorReadOnly(weight orelse x, 2);
    try enc.setTensor(x_out, 3);
    try enc.setTensor(normed, 4);
    try enc.setValue(kg_llm.RmsResParams, &params, 5);
    try enc.launchThreadgroups(ticket, .{ v.dims.M, 1, 1 }, .{ 256, 1, 1 });
}

/// Fused residual add + RMSNorm: `x_out = x + residual; normed = rms_norm(x_out, weight, eps)`.
/// In-place safe when `x_out` aliases `x` identically; all other output overlaps are refused.
pub fn rmsNormResidual(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    residual: Tensor,
    weight: ?Tensor,
    x_out: Tensor,
    normed: Tensor,
    eps: f32,
) Error!void {
    const r = try rmsNormResidualRoute(dev);
    const facts: op_contract.Facts(RmsNormResidualArg) = .init(.{
        .x = x.facts(),
        .residual = residual.facts(),
        .weight = if (weight) |w| w.facts() else null,
        .x_out = x_out.facts(),
        .normed = normed.facts(),
    });
    const v = try op_contract.validate(&rms_norm_residual_contract, r, &facts, {});
    switch (v.route) {
        .metal => try dispatchRmsNormResidualMetal(dev, cache, enc, x, residual, weight, x_out, normed, eps, v),
    }
}

pub const MetalOnlyRoute = enum(u8) {
    metal = 0,
};

fn metalOnlyRoute(dev: Device) Error!MetalOnlyRoute {
    return switch (dev.vt.kind) {
        .metal => .metal,
        .cuda, .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

pub const GateUpKind = enum(u32) {
    swiglu = 0,
    geglu = 1,
};

pub const FusedGateUpArg = enum(u8) {
    gate_up = 0,
    out = 1,
};

pub const FusedGateUpRoute = enum(u8) {
    metal = 0,
    cuda = 1,
};

pub const FusedGateUpDims = struct {
    M: u32,
    I: u32,
};

fn fusedGateUpDims(
    facts: *const op_contract.Facts(FusedGateUpArg),
    route: FusedGateUpRoute,
) op_contract.Error!op_contract.Need(FusedGateUpArg, FusedGateUpDims) {
    const gf = facts.get(.gate_up) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;
    const two_i = try op_contract.checkedPosDimU32(gf.shape[gf.ndim - 1]);
    if ((two_i & 1) != 0) return error.InvalidShape;
    const I = two_i >> 1;
    const total_in = try op_contract.checkedElemCount(gf);
    const M_u64 = total_in / two_i;
    if (M_u64 > op_contract.index_limit) return error.InvalidShape;
    const expected_out = try op_contract.checkedMulU64(M_u64, I);
    if (route == .cuda) {
        const last = gf.ndim - 1;
        if (of.ndim != gf.ndim or of.shape[last] != @as(i32, @intCast(I)) or
            !std.mem.eql(i32, gf.shape[0..last], of.shape[0..last]))
        {
            return error.InvalidShape;
        }
        if (!op_contract.isByteOffsetAligned(gf, 2) or !op_contract.isByteOffsetAligned(of, 2)) {
            return error.InvalidShape;
        }
    }
    return .{
        .dims = .{ .M = @intCast(M_u64), .I = I },
        .elems = .init(.{
            .gate_up = total_in,
            .out = expected_out,
        }),
    };
}

pub const fused_gate_up_contract: op_contract.OpContract(
    FusedGateUpArg,
    FusedGateUpRoute,
    FusedGateUpRoute,
    FusedGateUpDims,
) = .{
    .args = .init(.{
        .gate_up = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.at_least_1,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous, .cuda = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.at_least_1,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(FusedGateUpArg.gate_up),
            .layout = .init(.{ .metal = .row_contiguous, .cuda = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal = &.{gate_up_entry},
        .cuda = &.{gate_up_entry},
    }),
    .dims = fusedGateUpDims,
};

fn fusedGateUpRoute(dev: Device) Error!FusedGateUpRoute {
    return switch (dev.vt.kind) {
        .metal => .metal,
        .cuda => .cuda,
        .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

fn dispatchFusedGateUpImpl(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    gate_up: Tensor,
    out: Tensor,
    kind: GateUpKind,
    v: op_contract.Validated(FusedGateUpRoute, FusedGateUpDims),
) Error!void {
    if (v.dims.M == 0) return;
    if (v.route == .cuda) {
        comptime std.debug.assert(@sizeOf(kg_llm.GateUpParams) == 16);
        // The shared dispatch maps flattened rows to CUDA grid.y.
        if (v.dims.M > 65535) return Error.UnsupportedOperation;
        if (gate_up.mtlBuf() == null or out.mtlBuf() == null) return Error.UnsupportedOperation;
    }
    const params: kg_llm.GateUpParams = .{ .M = v.dims.M, .I = v.dims.I, .mode = @backingInt(kind), ._pad = 0 };
    const pso = try getGroupLlmTranscendentalPso(dev, cache, fused_gate_up_contract.kernels.get(v.route)[0]);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(gate_up, 0);
    try enc.setTensor(out, 1);
    try enc.setValue(kg_llm.GateUpParams, &params, 2);
    try enc.launchThreads(ticket, .{ v.dims.I, v.dims.M, 1 }, .{ @min(v.dims.I, 256), 1, 1 });
}

/// Fused split Gate+Up activation (`gate_up [..., 2*I]` -> `out [..., I]`).
pub fn fusedGateUp(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    gate_up: Tensor,
    out: Tensor,
    kind: GateUpKind,
) Error!void {
    const r = try fusedGateUpRoute(dev);
    const facts: op_contract.Facts(FusedGateUpArg) = .init(.{
        .gate_up = gate_up.facts(),
        .out = out.facts(),
    });
    const v = try op_contract.validate(&fused_gate_up_contract, r, &facts, r);
    switch (v.route) {
        .metal, .cuda => try dispatchFusedGateUpImpl(dev, cache, enc, gate_up, out, kind, v),
    }
}

pub fn fusedSwiglu(dev: Device, cache: *PipelineCache, enc: *Encoder, gate_up: Tensor, out: Tensor) Error!void {
    return fusedGateUp(dev, cache, enc, gate_up, out, .swiglu);
}

pub fn fusedGeglu(dev: Device, cache: *PipelineCache, enc: *Encoder, gate_up: Tensor, out: Tensor) Error!void {
    return fusedGateUp(dev, cache, enc, gate_up, out, .geglu);
}

pub const RopeConfig = struct {
    hq: u32,
    hkv: u32,
    head_dim: u32,
    rope_dims: u32,
    rope_theta: f64 = 10000.0,
    pos_scale: f32 = 1.0,
    traditional: bool = false,
    eps: f32 = 1e-6,
};

pub const RopePagedKvArg = enum(u8) {
    qkv = 0,
    q_norm_w = 1,
    k_norm_w = 2,
    positions = 3,
    slot_mapping = 4,
    q_out = 5,
    k_cache = 6,
    v_cache = 7,
};

pub const RopePagedKvDims = struct {
    M: u32,
    total_qk_heads: u32,
    total_slots: u32,
    has_norm: bool,
};

fn ropePagedKvDims(
    facts: *const op_contract.Facts(RopePagedKvArg),
    cfg: RopeConfig,
) op_contract.Error!op_contract.Need(RopePagedKvArg, RopePagedKvDims) {
    if (cfg.hq == 0 or cfg.hkv == 0 or cfg.head_dim == 0 or cfg.head_dim > kg_llm.MAX_HEAD_DIM or
        cfg.rope_dims > cfg.head_dim or (cfg.rope_dims & 1) != 0 or
        !std.math.isFinite(cfg.rope_theta) or cfg.rope_theta <= 0.0 or
        !std.math.isFinite(cfg.pos_scale) or !std.math.isFinite(cfg.eps))
    {
        return error.InvalidShape;
    }
    const total_qk_heads = std.math.add(u32, cfg.hq, cfg.hkv) catch return error.InvalidShape;
    const qnw = facts.get(.q_norm_w);
    const knw = facts.get(.k_norm_w);
    if ((qnw == null) != (knw == null)) return error.InvalidShape;
    const has_norm = (qnw != null);

    const pos_f = facts.get(.positions) orelse return error.InvalidShape;
    const kc_f = facts.get(.k_cache) orelse return error.InvalidShape;
    const vc_f = facts.get(.v_cache) orelse return error.InvalidShape;
    const M_u64 = try op_contract.checkedElemCount(pos_f);

    const two_hkv = try op_contract.checkedMulU64(2, cfg.hkv);
    const total_heads = try op_contract.checkedAddU64(cfg.hq, two_hkv);
    const qkv_row = try op_contract.checkedMulU64(total_heads, cfg.head_dim);
    const need_qkv = try op_contract.checkedMulU64(M_u64, qkv_row);
    const q_row = try op_contract.checkedMulU64(cfg.hq, cfg.head_dim);
    const need_q = try op_contract.checkedMulU64(M_u64, q_row);

    const slot_stride = try op_contract.checkedMulU64(cfg.hkv, cfg.head_dim);
    const k_slots = (try op_contract.checkedElemCount(kc_f)) / slot_stride;
    const v_slots = (try op_contract.checkedElemCount(vc_f)) / slot_stride;
    const total_slots_u64 = @min(k_slots, v_slots);
    if (total_slots_u64 > op_contract.index_limit) return error.InvalidShape;

    return .{
        .dims = .{
            .M = @intCast(M_u64),
            .total_qk_heads = total_qk_heads,
            .total_slots = @intCast(total_slots_u64),
            .has_norm = has_norm,
        },
        .elems = .init(.{
            .qkv = need_qkv,
            .q_norm_w = cfg.head_dim,
            .k_norm_w = cfg.head_dim,
            .positions = M_u64,
            .slot_mapping = M_u64,
            .q_out = need_q,
            .k_cache = 0,
            .v_cache = 0,
        }),
    };
}

pub const rope_paged_kv_contract: op_contract.OpContract(
    RopePagedKvArg,
    MetalOnlyRoute,
    RopeConfig,
    RopePagedKvDims,
) = .{
    .args = .init(.{
        .qkv = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .q_norm_w = .{
            .role = .buffer_ro,
            .required = false,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .k_norm_w = .{
            .role = .buffer_ro,
            .required = false,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .positions = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.int32),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .slot_mapping = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.int32),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .q_out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .k_cache = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.range(3, op_contract.MAX_DIMS),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .v_cache = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.range(3, op_contract.MAX_DIMS),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal = &.{"qs_llm_rope_paged_kv_bf16"},
    }),
    .dims = ropePagedKvDims,
};

fn dispatchRopePagedKvMetal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    qkv: Tensor,
    q_norm_w: ?Tensor,
    k_norm_w: ?Tensor,
    positions: Tensor,
    slot_mapping: Tensor,
    q_out: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    cfg: RopeConfig,
    v: op_contract.Validated(MetalOnlyRoute, RopePagedKvDims),
) Error!void {
    if (v.dims.M == 0) return;
    const inv_freq_scale_f64: f64 = if (cfg.rope_dims > 0)
        -2.0 * std.math.log2(cfg.rope_theta) / @as(f64, @floatFromInt(cfg.rope_dims))
    else
        0.0;
    const inv_freq_scale: f32 = @floatCast(inv_freq_scale_f64);
    const inv_freq_scale_lo: f32 = @floatCast(inv_freq_scale_f64 - @as(f64, inv_freq_scale));
    const params: kg_llm.RopeKvParams = .{
        .M = v.dims.M,
        .HQ = cfg.hq,
        .HKV = cfg.hkv,
        .D = cfg.head_dim,
        .rope_dims = cfg.rope_dims,
        .traditional = if (cfg.traditional) 1 else 0,
        .has_qk_norm = if (v.dims.has_norm) 1 else 0,
        .total_slots = v.dims.total_slots,
        .eps = cfg.eps,
        .inv_freq_scale = inv_freq_scale,
        .pos_scale = cfg.pos_scale,
        .inv_freq_scale_lo = inv_freq_scale_lo,
    };
    const pso = try getGroupLlmTranscendentalPso(dev, cache, rope_paged_kv_contract.kernels.get(v.route)[0]);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensor(qkv, 0);
    try enc.setTensor(q_norm_w orelse qkv, 1);
    try enc.setTensor(k_norm_w orelse qkv, 2);
    try enc.setTensor(positions, 3);
    try enc.setTensor(slot_mapping, 4);
    try enc.setTensor(q_out, 5);
    try enc.setTensor(k_cache, 6);
    try enc.setTensor(v_cache, 7);
    try enc.setValue(kg_llm.RopeKvParams, &params, 8);
    try enc.launchThreadgroups(ticket, .{ v.dims.total_qk_heads, v.dims.M, 1 }, .{ 32, 1, 1 });
}

/// Test-only fused QK-RMSNorm + RoPE + in-place Paged KV Cache append (`qkv [M, (HQ+2*HKV)*D]` -> `q_out [M, HQ, D]`, updates `k_cache`, `v_cache`).
/// Fenced from the public API (`#409` step 1) until a single `kv.Ledger`-backed GPU pool supplies lease-derived slot mappings.
pub fn ropePagedKvAppendForTest(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    qkv: Tensor,
    q_norm_w: ?Tensor,
    k_norm_w: ?Tensor,
    positions: Tensor,
    slot_mapping: Tensor,
    q_out: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    cfg: RopeConfig,
) Error!void {
    if (comptime !@import("builtin").is_test) @compileError("ropePagedKvAppendForTest is test-only; wait for single kv.Ledger-backed GPU pool");
    const r = try metalOnlyRoute(dev);
    const facts: op_contract.Facts(RopePagedKvArg) = .init(.{
        .qkv = qkv.facts(),
        .q_norm_w = if (q_norm_w) |t| t.facts() else null,
        .k_norm_w = if (k_norm_w) |t| t.facts() else null,
        .positions = positions.facts(),
        .slot_mapping = slot_mapping.facts(),
        .q_out = q_out.facts(),
        .k_cache = k_cache.facts(),
        .v_cache = v_cache.facts(),
    });
    const v = try op_contract.validate(&rope_paged_kv_contract, r, &facts, cfg);
    switch (v.route) {
        .metal => try dispatchRopePagedKvMetal(dev, cache, enc, qkv, q_norm_w, k_norm_w, positions, slot_mapping, q_out, k_cache, v_cache, cfg, v),
    }
}

pub const PagedAttnConfig = struct {
    page_size: u32,
    scale: f32,
    is_causal: bool = true,
    window_size: u32 = 0,
    softcap: f32 = 0.0,
};

pub const PagedGqaAttnArg = enum(u8) {
    q = 0,
    k_cache = 1,
    v_cache = 2,
    block_tables = 3,
    seq_lens = 4,
    out = 5,
};

pub const PagedGqaAttnDims = struct {
    B: u32,
    SQ: u32,
    HQ: u32,
    HKV: u32,
    D: u32,
    num_pages: u32,
    max_pages: u32,
};

fn pagedGqaAttnDims(
    facts: *const op_contract.Facts(PagedGqaAttnArg),
    cfg: PagedAttnConfig,
) op_contract.Error!op_contract.Need(PagedGqaAttnArg, PagedGqaAttnDims) {
    if (cfg.page_size == 0 or !std.math.isFinite(cfg.scale) or !std.math.isFinite(cfg.softcap) or cfg.softcap < 0.0) {
        return error.InvalidShape;
    }
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const kcf = facts.get(.k_cache) orelse return error.InvalidShape;
    const vcf = facts.get(.v_cache) orelse return error.InvalidShape;
    const btf = facts.get(.block_tables) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;

    const B = try op_contract.checkedDimU32(qf.shape[0]);
    const SQ = try op_contract.checkedDimU32(qf.shape[1]);
    const HQ = try op_contract.checkedPosDimU32(qf.shape[2]);
    const D = try op_contract.checkedPosDimU32(qf.shape[3]);
    const num_pages = try op_contract.checkedDimU32(kcf.shape[0]);
    const HKV = try op_contract.checkedPosDimU32(kcf.shape[2]);
    const max_pages = try op_contract.checkedDimU32(btf.shape[1]);

    const page_size_i32 = std.math.cast(i32, cfg.page_size) orelse return error.InvalidShape;
    if (D > kg_llm.MAX_HEAD_DIM or (HQ % HKV) != 0) return error.InvalidShape;
    if (kcf.shape[1] != page_size_i32 or kcf.shape[3] != qf.shape[3]) return error.InvalidShape;
    if (!std.mem.eql(i32, kcf.shape[0..4], vcf.shape[0..4])) return error.InvalidShape;
    if (!std.mem.eql(i32, qf.shape[0..4], of.shape[0..4])) return error.InvalidShape;
    if (btf.shape[0] < qf.shape[0]) return error.InvalidShape;

    const q_elems = try op_contract.checkedElemCount(qf);
    const kc_elems = try op_contract.checkedElemCount(kcf);
    const bt_elems = try op_contract.checkedMulU64(B, max_pages);

    return .{
        .dims = .{
            .B = B,
            .SQ = SQ,
            .HQ = HQ,
            .HKV = HKV,
            .D = D,
            .num_pages = num_pages,
            .max_pages = max_pages,
        },
        .elems = .init(.{
            .q = q_elems,
            .k_cache = kc_elems,
            .v_cache = kc_elems,
            .block_tables = bt_elems,
            .seq_lens = B,
            .out = q_elems,
        }),
    };
}

pub const paged_gqa_attn_contract: op_contract.OpContract(
    PagedGqaAttnArg,
    MetalOnlyRoute,
    PagedAttnConfig,
    PagedGqaAttnDims,
) = .{
    .args = .init(.{
        .q = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .k_cache = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .v_cache = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .block_tables = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(2),
            .dtypes = op_contract.DTypeSet.only(.int32),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .seq_lens = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.int32),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal = &.{"qs_llm_paged_gqa_attn_bf16"},
    }),
    .dims = pagedGqaAttnDims,
};

fn dispatchPagedGqaAttnMetal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_tables: Tensor,
    seq_lens: Tensor,
    out: Tensor,
    cfg: PagedAttnConfig,
    v: op_contract.Validated(MetalOnlyRoute, PagedGqaAttnDims),
) Error!void {
    if (v.dims.B == 0 or v.dims.SQ == 0) return;
    const params: kg_llm.PagedAttnParams = .{
        .B = v.dims.B,
        .SQ = v.dims.SQ,
        .HQ = v.dims.HQ,
        .HKV = v.dims.HKV,
        .D = v.dims.D,
        .page_size = cfg.page_size,
        .max_pages = v.dims.max_pages,
        .is_causal = if (cfg.is_causal) 1 else 0,
        .window_size = cfg.window_size,
        .scale = cfg.scale,
        .softcap = cfg.softcap,
        .num_pages = v.dims.num_pages,
    };
    const pso = try getGroupLlmTranscendentalPso(dev, cache, paged_gqa_attn_contract.kernels.get(v.route)[0]);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensor(q, 0);
    try enc.setTensor(k_cache, 1);
    try enc.setTensor(v_cache, 2);
    try enc.setTensor(block_tables, 3);
    try enc.setTensor(seq_lens, 4);
    try enc.setTensor(out, 5);
    try enc.setValue(kg_llm.PagedAttnParams, &params, 6);
    try enc.launchThreadgroups(ticket, .{ v.dims.SQ, v.dims.HQ, v.dims.B }, .{ 32, 1, 1 });
}

/// Test-only deterministic Paged GQA FlashAttention (`Q [B, SQ, HQ, D]`, paged `k_cache`/`v_cache` -> `O [B, SQ, HQ, D]`).
/// Fenced from the public API (`#409` step 1) until a single `kv.Ledger`-backed GPU pool supplies lease-derived block tables.
pub fn pagedGqaAttentionForTest(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_tables: Tensor,
    seq_lens: Tensor,
    out: Tensor,
    cfg: PagedAttnConfig,
) Error!void {
    if (comptime !@import("builtin").is_test) @compileError("pagedGqaAttentionForTest is test-only; wait for single kv.Ledger-backed GPU pool");
    const r = try metalOnlyRoute(dev);
    const facts: op_contract.Facts(PagedGqaAttnArg) = .init(.{
        .q = q.facts(),
        .k_cache = k_cache.facts(),
        .v_cache = v_cache.facts(),
        .block_tables = block_tables.facts(),
        .seq_lens = seq_lens.facts(),
        .out = out.facts(),
    });
    const v = try op_contract.validate(&paged_gqa_attn_contract, r, &facts, cfg);
    switch (v.route) {
        .metal => try dispatchPagedGqaAttnMetal(dev, cache, enc, q, k_cache, v_cache, block_tables, seq_lens, out, cfg, v),
    }
}

pub const MoeRouteConfig = struct {
    top_k: u32,
    use_sigmoid: bool = false,
    renorm: bool = true,
    route_scale: f32 = 1.0,
};

pub const MoeRouteTopKArg = enum(u8) {
    logits = 0,
    bias = 1,
    out_ids = 2,
    out_weights = 3,
};

pub const MoeRouteTopKRoute = enum(u8) {
    metal_f32 = 0,
    metal_bf16 = 1,
};

pub const MoeRouteTopKDims = struct {
    M: u32,
    E: u32,
};

fn moeRouteTopKDims(
    facts: *const op_contract.Facts(MoeRouteTopKArg),
    cfg: MoeRouteConfig,
) op_contract.Error!op_contract.Need(MoeRouteTopKArg, MoeRouteTopKDims) {
    const lf = facts.get(.logits) orelse return error.InvalidShape;
    const owf = facts.get(.out_weights) orelse return error.InvalidShape;
    if (owf.dtype == .bfloat16 and cfg.use_sigmoid) return error.InvalidDType;

    const M = try op_contract.checkedDimU32(lf.shape[0]);
    const E = try op_contract.checkedPosDimU32(lf.shape[1]);
    if (E > 512 or cfg.top_k == 0 or cfg.top_k > 16 or cfg.top_k > E) return error.InvalidShape;
    const need_out = try op_contract.checkedMulU64(M, cfg.top_k);

    return .{
        .dims = .{ .M = M, .E = E },
        .elems = .init(.{
            .logits = try op_contract.checkedMulU64(M, E),
            .bias = E,
            .out_ids = need_out,
            .out_weights = need_out,
        }),
    };
}

pub const moe_route_topk_contract: op_contract.OpContract(
    MoeRouteTopKArg,
    MoeRouteTopKRoute,
    MoeRouteConfig,
    MoeRouteTopKDims,
) = .{
    .args = .init(.{
        .logits = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(2),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal_f32 = .row_contiguous, .metal_bf16 = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .bias = .{
            .role = .buffer_ro,
            .required = false,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.float32),
            .dtype_as = null,
            .layout = .init(.{ .metal_f32 = .row_contiguous, .metal_bf16 = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .out_ids = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.int32),
            .dtype_as = null,
            .layout = .init(.{ .metal_f32 = .row_contiguous, .metal_bf16 = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .out_weights = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .float32, .bfloat16 }),
            .dtype_as = null,
            .layout = .init(.{ .metal_f32 = .row_contiguous, .metal_bf16 = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal_f32 = &.{"qs_llm_moe_route_topk_bf16"},
        .metal_bf16 = &.{"qs_llm_moe_route_topk_bf16_out_bf16"},
    }),
    .dims = moeRouteTopKDims,
};

fn moeRouteTopKRoute(dev: Device, out_weights: Tensor) Error!MoeRouteTopKRoute {
    return switch (dev.vt.kind) {
        .metal => switch (out_weights.dtype) {
            .bfloat16 => .metal_bf16,
            .float32 => .metal_f32,
            else => Error.InvalidDType,
        },
        .cuda, .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

fn dispatchMoeRouteTopKMetal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    logits: Tensor,
    bias: ?Tensor,
    out_ids: Tensor,
    out_weights: Tensor,
    cfg: MoeRouteConfig,
    v: op_contract.Validated(MoeRouteTopKRoute, MoeRouteTopKDims),
) Error!void {
    if (v.dims.M == 0) return;
    const params: kg_llm.MoeRouteParams = .{
        .M = v.dims.M,
        .E = v.dims.E,
        .K = cfg.top_k,
        .use_sigmoid = if (cfg.use_sigmoid) 1 else 0,
        .has_bias = if (bias != null) 1 else 0,
        .renorm = if (cfg.renorm) 1 else 0,
        .route_scale = cfg.route_scale,
        ._pad = 0,
    };
    const pso = try getGroupLlmTranscendentalPso(dev, cache, moe_route_topk_contract.kernels.get(v.route)[0]);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(logits, 0);
    try enc.setTensorReadOnly(bias orelse logits, 1);
    try enc.setTensor(out_ids, 2);
    try enc.setTensor(out_weights, 3);
    try enc.setValue(kg_llm.MoeRouteParams, &params, 4);
    try enc.launchThreadgroups(ticket, .{ v.dims.M, 1, 1 }, .{ 32, 1, 1 });
}

/// Deterministic Fused MoE Router (`logits [M, E]` -> `out_ids [M, K] i32`, `out_weights [M, K] f32|bf16`).
pub fn moeRouteTopK(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    logits: Tensor,
    bias: ?Tensor,
    out_ids: Tensor,
    out_weights: Tensor,
    cfg: MoeRouteConfig,
) Error!void {
    const r = try moeRouteTopKRoute(dev, out_weights);
    const facts: op_contract.Facts(MoeRouteTopKArg) = .init(.{
        .logits = logits.facts(),
        .bias = if (bias) |b_t| b_t.facts() else null,
        .out_ids = out_ids.facts(),
        .out_weights = out_weights.facts(),
    });
    const v = try op_contract.validate(&moe_route_topk_contract, r, &facts, cfg);
    switch (v.route) {
        .metal_f32, .metal_bf16 => try dispatchMoeRouteTopKMetal(dev, cache, enc, logits, bias, out_ids, out_weights, cfg, v),
    }
}

pub const GreedyArgmaxArg = enum(u8) {
    logits = 0,
    out_ids = 1,
    out_vals = 2,
};

pub const GreedyArgmaxRoute = enum(u8) {
    metal_bf16 = 0,
    metal_f32 = 1,
};

pub const GreedyArgmaxDims = struct {
    B: u32,
    V: u32,
};

fn greedyArgmaxDims(
    facts: *const op_contract.Facts(GreedyArgmaxArg),
    _: void,
) op_contract.Error!op_contract.Need(GreedyArgmaxArg, GreedyArgmaxDims) {
    const lf = facts.get(.logits) orelse return error.InvalidShape;
    const V = try op_contract.checkedPosDimU32(lf.shape[lf.ndim - 1]);
    const total = try op_contract.checkedElemCount(lf);
    const B_u64 = total / V;
    if (B_u64 > op_contract.index_limit) return error.InvalidShape;
    return .{
        .dims = .{ .B = @intCast(B_u64), .V = V },
        .elems = .init(.{
            .logits = total,
            .out_ids = B_u64,
            .out_vals = B_u64,
        }),
    };
}

pub const greedy_argmax_contract: op_contract.OpContract(
    GreedyArgmaxArg,
    GreedyArgmaxRoute,
    void,
    GreedyArgmaxDims,
) = .{
    .args = .init(.{
        .logits = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.range(2, op_contract.MAX_DIMS),
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 }),
            .dtype_as = null,
            .layout = .init(.{ .metal_bf16 = .row_contiguous, .metal_f32 = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .out_ids = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.int32),
            .dtype_as = null,
            .layout = .init(.{ .metal_bf16 = .row_contiguous, .metal_f32 = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .out_vals = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.float32),
            .dtype_as = null,
            .layout = .init(.{ .metal_bf16 = .row_contiguous, .metal_f32 = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal_bf16 = &.{"qs_llm_greedy_argmax_bf16"},
        .metal_f32 = &.{"qs_llm_greedy_argmax_f32"},
    }),
    .dims = greedyArgmaxDims,
};

fn greedyArgmaxRoute(dev: Device, logits: Tensor) Error!GreedyArgmaxRoute {
    return switch (dev.vt.kind) {
        .metal => switch (logits.dtype) {
            .bfloat16 => .metal_bf16,
            .float32 => .metal_f32,
            else => Error.InvalidDType,
        },
        .cuda, .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

fn dispatchGreedyArgmaxMetal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    logits: Tensor,
    out_ids: Tensor,
    out_vals: Tensor,
    v: op_contract.Validated(GreedyArgmaxRoute, GreedyArgmaxDims),
) Error!void {
    if (v.dims.B == 0) return;
    const params: kg_llm.ArgmaxParams = .{ .B = v.dims.B, .V = v.dims.V };
    const pso = try getGroupLlmPso(dev, cache, greedy_argmax_contract.kernels.get(v.route)[0]);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(logits, 0);
    try enc.setTensor(out_ids, 1);
    try enc.setTensor(out_vals, 2);
    try enc.setValue(kg_llm.ArgmaxParams, &params, 3);
    try enc.launchThreadgroups(ticket, .{ v.dims.B, 1, 1 }, .{ 256, 1, 1 });
}

/// Deterministic Parallel Greedy Argmax (`logits [B, V]` -> `out_ids [B] i32`, `out_vals [B] f32`).
pub fn greedyArgmax(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    logits: Tensor,
    out_ids: Tensor,
    out_vals: Tensor,
) Error!void {
    const r = try greedyArgmaxRoute(dev, logits);
    const facts: op_contract.Facts(GreedyArgmaxArg) = .init(.{
        .logits = logits.facts(),
        .out_ids = out_ids.facts(),
        .out_vals = out_vals.facts(),
    });
    const v = try op_contract.validate(&greedy_argmax_contract, r, &facts, {});
    switch (v.route) {
        .metal_bf16, .metal_f32 => try dispatchGreedyArgmaxMetal(dev, cache, enc, logits, out_ids, out_vals, v),
    }
}

pub const GdnStepArg = enum(u8) {
    q = 0,
    k = 1,
    v = 2,
    decay = 3,
    beta = 4,
    state = 5,
    out = 6,
};

pub const GdnStepDims = struct {
    B: u32,
    H: u32,
    DK: u32,
    DV: u32,
};

fn gdnStepDims(
    facts: *const op_contract.Facts(GdnStepArg),
    _: void,
) op_contract.Error!op_contract.Need(GdnStepArg, GdnStepDims) {
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const kf = facts.get(.k) orelse return error.InvalidShape;
    const vf = facts.get(.v) orelse return error.InvalidShape;
    const sf = facts.get(.state) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;

    const B = try op_contract.checkedDimU32(qf.shape[0]);
    const H = try op_contract.checkedDimU32(qf.shape[1]);
    const DK = try op_contract.checkedDimU32(qf.shape[2]);
    const DV = try op_contract.checkedDimU32(vf.shape[2]);

    if (!std.mem.eql(i32, kf.shape[0..3], qf.shape[0..3])) return error.InvalidShape;
    if (vf.shape[0] != qf.shape[0] or vf.shape[1] != qf.shape[1]) return error.InvalidShape;
    if (sf.shape[0] != qf.shape[0] or sf.shape[1] != qf.shape[1] or sf.shape[2] != vf.shape[2] or sf.shape[3] != qf.shape[2]) {
        return error.InvalidShape;
    }
    if (of.shape[0] != qf.shape[0] or of.shape[1] != qf.shape[1] or of.shape[2] != vf.shape[2]) return error.InvalidShape;

    const bh = try op_contract.checkedMulU64(B, H);
    const q_elems = try op_contract.checkedMulU64(bh, DK);
    const v_elems = try op_contract.checkedMulU64(bh, DV);
    const s_elems = try op_contract.checkedMulU64(v_elems, DK);

    return .{
        .dims = .{ .B = B, .H = H, .DK = DK, .DV = DV },
        .elems = .init(.{
            .q = q_elems,
            .k = q_elems,
            .v = v_elems,
            .decay = bh,
            .beta = bh,
            .state = s_elems,
            .out = v_elems,
        }),
    };
}

pub const gdn_step_contract: op_contract.OpContract(
    GdnStepArg,
    MetalOnlyRoute,
    void,
    GdnStepDims,
) = .{
    .args = .init(.{
        .q = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(3),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .k = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(3),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .v = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(3),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .decay = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.float32),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .beta = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.float32),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .state = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.float32),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.exact(3),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal = &.{"qs_llm_gdn_step_bf16"},
    }),
    .dims = gdnStepDims,
};

fn dispatchGdnStepMetal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v_t: Tensor,
    decay: Tensor,
    beta: Tensor,
    state: Tensor,
    out: Tensor,
    v: op_contract.Validated(MetalOnlyRoute, GdnStepDims),
) Error!void {
    if (v.dims.B == 0 or v.dims.H == 0 or v.dims.DK == 0 or v.dims.DV == 0) return;
    const params: kg_llm.GdnStepParams = .{ .B = v.dims.B, .H = v.dims.H, .DK = v.dims.DK, .DV = v.dims.DV };
    const pso = try getGroupLlmPso(dev, cache, gdn_step_contract.kernels.get(v.route)[0]);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensor(q, 0);
    try enc.setTensor(k, 1);
    try enc.setTensor(v_t, 2);
    try enc.setTensor(decay, 3);
    try enc.setTensor(beta, 4);
    try enc.setTensor(state, 5);
    try enc.setTensor(out, 6);
    try enc.setValue(kg_llm.GdnStepParams, &params, 7);
    try enc.launchThreadgroups(ticket, .{ v.dims.DV, v.dims.H, v.dims.B }, .{ 32, 1, 1 });
}

/// Fused DeltaNet / GDN single-token recurrent state update (mutates `state [B, H, DV, DK] f32` in-place).
pub fn gdnStep(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    decay: Tensor,
    beta: Tensor,
    state: Tensor,
    out: Tensor,
) Error!void {
    const r = try metalOnlyRoute(dev);
    const facts: op_contract.Facts(GdnStepArg) = .init(.{
        .q = q.facts(),
        .k = k.facts(),
        .v = v.facts(),
        .decay = decay.facts(),
        .beta = beta.facts(),
        .state = state.facts(),
        .out = out.facts(),
    });
    const val = try op_contract.validate(&gdn_step_contract, r, &facts, {});
    switch (val.route) {
        .metal => try dispatchGdnStepMetal(dev, cache, enc, q, k, v, decay, beta, state, out, val),
    }
}

/// Unified Multi-Format Quantized Linear Descriptor (single high-level linear interface across formats).
pub const QuantFormat = enum(u8) {
    bf16_nt = 0,
    bf16_nn = 1,
    q4_g64_affine = 2,
};

pub const QuantWeight = struct {
    format: QuantFormat,
    weight: Tensor,
    scales: ?Tensor = null,
    biases: ?Tensor = null,
};

pub const QuantLinearArg = enum(u8) {
    x = 0,
    weight = 1,
    scales = 2,
    biases = 3,
    y = 4,
};

pub const QuantLinearRoute = enum(u8) {
    bf16_nt = 0,
    bf16_nn = 1,
    q4_g64_affine = 2,
};

pub const QuantLinearDims = struct {
    M: u32,
    N: u32,
    K: u32,
};

fn quantLinearDims(
    facts: *const op_contract.Facts(QuantLinearArg),
    format: QuantFormat,
) op_contract.Error!op_contract.Need(QuantLinearArg, QuantLinearDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const wf = facts.get(.weight) orelse return error.InvalidShape;

    const w0 = try op_contract.checkedDimU32(wf.shape[0]);
    const w1 = try op_contract.checkedDimU32(wf.shape[1]);
    var N: u32 = 0;
    var K: u32 = 0;
    var expected_sb: u64 = 0;

    switch (format) {
        .bf16_nt => {
            if (wf.dtype != .bfloat16) return error.InvalidDType;
            N = w0;
            K = w1;
            if (K == 0) return error.InvalidShape;
        },
        .bf16_nn => {
            if (wf.dtype != .bfloat16) return error.InvalidDType;
            K = w0;
            N = w1;
            if (K == 0) return error.InvalidShape;
        },
        .q4_g64_affine => {
            if (wf.dtype != .uint32) return error.InvalidDType;
            if (facts.get(.scales) == null or facts.get(.biases) == null) return error.InvalidShape;
            N = w0;
            const K_u64 = try op_contract.checkedMulU64(w1, 8);
            if (K_u64 == 0 or K_u64 > op_contract.index_limit or (K_u64 % 64) != 0) return error.InvalidShape;
            K = @intCast(K_u64);
            expected_sb = try op_contract.checkedMulU64(N, @as(u64, K) / 64);
        },
    }

    if (xf.shape[xf.ndim - 1] != @as(i32, @intCast(K))) return error.InvalidShape;
    const total_x = try op_contract.checkedElemCount(xf);
    const total_w = try op_contract.checkedElemCount(wf);
    const m_u64 = total_x / @as(u64, K);
    if (m_u64 > op_contract.index_limit) return error.InvalidShape;
    const M: u32 = @intCast(m_u64);
    const expected_y = try op_contract.checkedMulU64(M, N);

    return .{
        .dims = .{ .M = M, .N = N, .K = K },
        .elems = .init(.{
            .x = total_x,
            .weight = total_w,
            .scales = expected_sb,
            .biases = expected_sb,
            .y = expected_y,
        }),
    };
}

pub const quant_linear_contract: op_contract.OpContract(
    QuantLinearArg,
    QuantLinearRoute,
    QuantFormat,
    QuantLinearDims,
) = .{
    .args = .init(.{
        .x = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.range(2, op_contract.MAX_DIMS),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = op_contract.LayoutCap(QuantLinearRoute).initFill(.row_contiguous),
            .extent = .exact,
            .in_place_with = null,
        },
        .weight = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(2),
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .uint32 }),
            .dtype_as = null,
            .layout = op_contract.LayoutCap(QuantLinearRoute).initFill(.row_contiguous),
            .extent = .exact,
            .in_place_with = null,
        },
        .scales = .{
            .role = .buffer_ro,
            .required = false,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(QuantLinearArg.x),
            .layout = op_contract.LayoutCap(QuantLinearRoute).initFill(.row_contiguous),
            .extent = .at_least,
            .in_place_with = null,
        },
        .biases = .{
            .role = .buffer_ro,
            .required = false,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(QuantLinearArg.x),
            .layout = op_contract.LayoutCap(QuantLinearRoute).initFill(.row_contiguous),
            .extent = .at_least,
            .in_place_with = null,
        },
        .y = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(QuantLinearArg.x),
            .layout = op_contract.LayoutCap(QuantLinearRoute).initFill(.row_contiguous),
            .extent = .at_least,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .bf16_nt = &ops.BF16_GEMM_NT_ALL_KERNELS,
        .bf16_nn = &ops.BF16_GEMM_NN_ALL_KERNELS,
        .q4_g64_affine = &ops.Q4_G64_GEMM_ALL_KERNELS,
    }),
    .dims = quantLinearDims,
};

fn quantLinearRoute(dev: Device, w: QuantWeight) Error!QuantLinearRoute {
    return switch (dev.vt.kind) {
        .metal => switch (w.format) {
            .bf16_nt => .bf16_nt,
            .bf16_nn => .bf16_nn,
            .q4_g64_affine => .q4_g64_affine,
        },
        .cuda, .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

pub fn quantLinear(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w: QuantWeight,
    y: Tensor,
    order: types.MathOrder,
) Error!void {
    const r = try quantLinearRoute(dev, w);
    const facts: op_contract.Facts(QuantLinearArg) = .init(.{
        .x = x.facts(),
        .weight = w.weight.facts(),
        .scales = if (w.format == .q4_g64_affine) (if (w.scales) |s| s.facts() else null) else null,
        .biases = if (w.format == .q4_g64_affine) (if (w.biases) |b| b.facts() else null) else null,
        .y = y.facts(),
    });
    const v = try op_contract.validate(&quant_linear_contract, r, &facts, w.format);
    switch (v.route) {
        .bf16_nt => try ops.bf16GemmNt(dev, cache, enc, x, w.weight, y, order),
        .bf16_nn => try ops.bf16GemmNn(dev, cache, enc, x, w.weight, y, order),
        .q4_g64_affine => try ops.q4G64Gemm(dev, cache, enc, x, w.weight, w.scales.?, w.biases.?, y, order),
    }
}

pub const QsGatherMmParams = extern struct {
    M: u32,
    N: u32,
    K: u32,
    E: u32,
    lhs_rows: u32,
    has_lhs_idx: u32,
    has_rhs_idx: u32,
    transpose_w: u32,
    group_size: u32,
    bits: u32,
    lhs_is_u32: u32,
    rhs_is_u32: u32,
};

pub const GroupedArg = enum(u8) {
    x = 0,
    weight = 1,
    scales = 2,
    biases = 3,
    ids = 4,
    out = 5,
};

pub const GroupedRoute = enum(u8) {
    metal_bf16 = 0,
    metal_q4 = 1,
};

pub const GroupedDims = struct {
    M: u32,
    N: u32,
    K: u32,
    E: u32,
    lhs_rows: u32,
    has_lhs_idx: u32,
    transpose_w: u32,
};

fn groupedDims(
    facts: *const op_contract.Facts(GroupedArg),
    format: QuantFormat,
) op_contract.Error!op_contract.Need(GroupedArg, GroupedDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const wf = facts.get(.weight) orelse return error.InvalidShape;
    const idf = facts.get(.ids) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;

    if (xf.shape[0] != idf.shape[0]) return error.InvalidShape;
    if (xf.ndim == 3 and xf.shape[1] != idf.shape[1]) return error.InvalidShape;
    if (of.shape[0] != idf.shape[0] or of.shape[1] != idf.shape[1]) return error.InvalidShape;

    const M_u64 = try op_contract.checkedElemCount(idf);
    const N = try op_contract.checkedDimU32(of.shape[2]);
    const K = try op_contract.checkedDimU32(xf.shape[xf.ndim - 1]);
    const E = try op_contract.checkedPosDimU32(wf.shape[0]);
    const lhs_rows: u32 = if (xf.ndim == 2) try op_contract.checkedDimU32(xf.shape[0]) else @intCast(M_u64);
    const has_lhs_idx: u32 = if (xf.ndim == 2) 2 else 0;
    const transpose_w: u32 = @intFromBool(format != .bf16_nn);

    const x_elems = try op_contract.checkedElemCount(xf);
    const out_elems = try op_contract.checkedMulU64(M_u64, N);

    var w_elems: u64 = 0;
    var sb_elems: u64 = 0;
    switch (format) {
        .bf16_nt => {
            if (wf.dtype != .bfloat16) return error.InvalidDType;
            if (wf.shape[1] != @as(i32, @intCast(N)) or wf.shape[2] != @as(i32, @intCast(K))) return error.InvalidShape;
            w_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(E, N), K);
        },
        .bf16_nn => {
            if (wf.dtype != .bfloat16) return error.InvalidDType;
            if (wf.shape[1] != @as(i32, @intCast(K)) or wf.shape[2] != @as(i32, @intCast(N))) return error.InvalidShape;
            w_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(E, K), N);
        },
        .q4_g64_affine => {
            if (wf.dtype != .uint32) return error.InvalidDType;
            const sf = facts.get(.scales) orelse return error.InvalidShape;
            const bf = facts.get(.biases) orelse return error.InvalidShape;
            if (K == 0 or (K % 64) != 0) return error.InvalidShape;
            const words_per_row = K / 8;
            const ng = K / 64;
            if (wf.shape[1] != @as(i32, @intCast(N)) or wf.shape[2] != @as(i32, @intCast(words_per_row))) return error.InvalidShape;
            if (sf.shape[0] != wf.shape[0] or sf.shape[1] != @as(i32, @intCast(N)) or sf.shape[2] != @as(i32, @intCast(ng))) return error.InvalidShape;
            if (bf.shape[0] != wf.shape[0] or bf.shape[1] != @as(i32, @intCast(N)) or bf.shape[2] != @as(i32, @intCast(ng))) return error.InvalidShape;
            w_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(E, N), words_per_row);
            sb_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(E, N), ng);
        },
    }

    return .{
        .dims = .{
            .M = @intCast(M_u64),
            .N = N,
            .K = K,
            .E = E,
            .lhs_rows = lhs_rows,
            .has_lhs_idx = has_lhs_idx,
            .transpose_w = transpose_w,
        },
        .elems = .init(.{
            .x = x_elems,
            .weight = w_elems,
            .scales = sb_elems,
            .biases = sb_elems,
            .ids = M_u64,
            .out = out_elems,
        }),
    };
}

pub const grouped_contract: op_contract.OpContract(
    GroupedArg,
    GroupedRoute,
    QuantFormat,
    GroupedDims,
) = .{
    .args = .init(.{
        .x = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.range(2, 3),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal_bf16 = .row_contiguous, .metal_q4 = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .weight = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(3),
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .uint32 }),
            .dtype_as = null,
            .layout = .init(.{ .metal_bf16 = .row_contiguous, .metal_q4 = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .scales = .{
            .role = .buffer_ro,
            .required = false,
            .rank = op_contract.Rank.exact(3),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal_bf16 = .row_contiguous, .metal_q4 = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .biases = .{
            .role = .buffer_ro,
            .required = false,
            .rank = op_contract.Rank.exact(3),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal_bf16 = .row_contiguous, .metal_q4 = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .ids = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(2),
            .dtypes = op_contract.DTypeSet.only(.int32),
            .dtype_as = null,
            .layout = .init(.{ .metal_bf16 = .row_contiguous, .metal_q4 = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.exact(3),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal_bf16 = .row_contiguous, .metal_q4 = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal_bf16 = &.{"qs_gather_mm_bf16"},
        .metal_q4 = &.{"qs_gather_qmm_affine_bf16"},
    }),
    .dims = groupedDims,
};

fn groupedRoute(dev: Device, bank: QuantWeight) Error!GroupedRoute {
    return switch (dev.vt.kind) {
        .metal => if (bank.format == .q4_g64_affine) .metal_q4 else .metal_bf16,
        .cuda, .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

fn dispatchGroupedMetal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    bank: QuantWeight,
    ids: Tensor,
    out: Tensor,
    v: op_contract.Validated(GroupedRoute, GroupedDims),
) Error!void {
    if (v.dims.M == 0 or v.dims.N == 0) return;
    const q4 = v.route == .metal_q4;
    const p: QsGatherMmParams = .{
        .M = v.dims.M,
        .N = v.dims.N,
        .K = v.dims.K,
        .E = v.dims.E,
        .lhs_rows = v.dims.lhs_rows,
        .has_lhs_idx = v.dims.has_lhs_idx,
        .has_rhs_idx = 1,
        .transpose_w = v.dims.transpose_w,
        .group_size = 64,
        .bits = 4,
        .lhs_is_u32 = 0,
        .rhs_is_u32 = 0,
    };
    const pipe = try cache.getOrCompileBundle(dev, .{
        .msl_source = kg_elem.INDEX_SORT_QUANT_MSL,
        .fn_name_z = grouped_contract.kernels.get(v.route)[0],
        .math_mode = metal_units.primaryMode(.kg_elem_index_sort_quant),
    });
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pipe);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(bank.weight, 1);
    if (q4) {
        try enc.setTensorReadOnly(bank.scales.?, 2);
        try enc.setTensorReadOnly(bank.biases.?, 3);
    }
    const base: u32 = if (q4) 4 else 2;
    try enc.setTensorReadOnly(ids, base);
    try enc.setTensorReadOnly(ids, base + 1);
    try enc.setTensor(out, base + 2);
    try enc.setValue(QsGatherMmParams, &p, base + 3);
    try enc.launchThreadgroups(ticket, .{ p.M, (p.N + 7) / 8, 1 }, .{ 64, 1, 1 });
}

/// Token-major grouped expert projection reusing the MLX gather kernel ABI.
pub fn dispatchGrouped(dev: Device, cache: *PipelineCache, enc: *Encoder, x: Tensor, bank: QuantWeight, ids: Tensor, out: Tensor) Error!void {
    const r = try groupedRoute(dev, bank);
    const facts: op_contract.Facts(GroupedArg) = .init(.{
        .x = x.facts(),
        .weight = bank.weight.facts(),
        .scales = if (bank.scales) |t| t.facts() else null,
        .biases = if (bank.biases) |t| t.facts() else null,
        .ids = ids.facts(),
        .out = out.facts(),
    });
    const v = try op_contract.validate(&grouped_contract, r, &facts, bank.format);
    switch (v.route) {
        .metal_bf16, .metal_q4 => try dispatchGroupedMetal(dev, cache, enc, x, bank, ids, out, v),
    }
}

pub const CombineArg = enum(u8) {
    x = 0,
    weights = 1,
    out = 2,
};

pub const CombineDims = struct {
    tokens: u32,
    routes: u32,
    width: u32,
};

fn combineDims(
    facts: *const op_contract.Facts(CombineArg),
    _: void,
) op_contract.Error!op_contract.Need(CombineArg, CombineDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const wf = facts.get(.weights) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;

    const tokens = try op_contract.checkedDimU32(xf.shape[0]);
    const routes = try op_contract.checkedDimU32(xf.shape[1]);
    const width = try op_contract.checkedDimU32(xf.shape[2]);

    if (wf.shape[0] != xf.shape[0] or wf.shape[1] != xf.shape[1]) return error.InvalidShape;
    if (of.shape[0] != xf.shape[0] or of.shape[1] != xf.shape[2]) return error.InvalidShape;

    const tr = try op_contract.checkedMulU64(tokens, routes);
    return .{
        .dims = .{ .tokens = tokens, .routes = routes, .width = width },
        .elems = .init(.{
            .x = try op_contract.checkedMulU64(tr, width),
            .weights = tr,
            .out = try op_contract.checkedMulU64(tokens, width),
        }),
    };
}

pub const combine_contract: op_contract.OpContract(
    CombineArg,
    MetalOnlyRoute,
    void,
    CombineDims,
) = .{
    .args = .init(.{
        .x = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(3),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .weights = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(2),
            .dtypes = op_contract.DTypeSet.only(.float32),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.exact(2),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal = &.{"qs_llm_combine_bf16"},
    }),
    .dims = combineDims,
};

fn dispatchCombineMetal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    weights: Tensor,
    out: Tensor,
    v: op_contract.Validated(MetalOnlyRoute, CombineDims),
) Error!void {
    if (v.dims.tokens == 0 or v.dims.width == 0) return;
    const dims = [_]u32{ v.dims.tokens, v.dims.routes, v.dims.width };
    const pso = try getGroupLlmPso(dev, cache, combine_contract.kernels.get(v.route)[0]);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(weights, 1);
    try enc.setTensor(out, 2);
    try enc.setValue([3]u32, &dims, 3);
    try enc.launchThreads(ticket, .{ dims[2], dims[0], 1 }, .{ @min(256, dims[2]), 1, 1 });
}

pub fn dispatchCombine(dev: Device, cache: *PipelineCache, enc: *Encoder, x: Tensor, weights: Tensor, out: Tensor) Error!void {
    const r = try metalOnlyRoute(dev);
    const facts: op_contract.Facts(CombineArg) = .init(.{
        .x = x.facts(),
        .weights = weights.facts(),
        .out = out.facts(),
    });
    const v = try op_contract.validate(&combine_contract, r, &facts, {});
    switch (v.route) {
        .metal => try dispatchCombineMetal(dev, cache, enc, x, weights, out, v),
    }
}

pub const RopeLayoutKind = enum(u8) {
    /// `[B, H, S, D]` (head-major, matching contiguous `KV` and `ops.rope`).
    bhsd = 0,
    /// `[B, S, H, D]` (token-major).
    bshd = 1,
};

pub const RopePositionsConfig = struct {
    dims: u32,
    traditional: bool = false,
    base: f32 = 10000.0,
    scale: f32 = 1.0,
    layout: RopeLayoutKind = .bhsd,
};

pub const RopePositionsArg = enum(u8) {
    x = 0,
    positions = 1,
    out = 2,
};

pub const RopePositionsRoute = enum(u8) {
    metal_bf16 = 0,
    metal_f32 = 1,
};

pub const RopePositionsDims = struct {
    B: u32,
    H: u32,
    S: u32,
    D: u32,
    total_bh: u32,
    total_work: u32,
    x_sb: u64,
    x_sh: u64,
    x_ss: u64,
    o_sb: u64,
    o_sh: u64,
    o_ss: u64,
    pos_sb: u64,
};

fn ropePositionsDims(
    facts: *const op_contract.Facts(RopePositionsArg),
    cfg: RopePositionsConfig,
) op_contract.Error!op_contract.Need(RopePositionsArg, RopePositionsDims) {
    if (!std.math.isFinite(cfg.base) or cfg.base <= 0.0 or !std.math.isFinite(cfg.scale)) return error.InvalidShape;
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const pf = facts.get(.positions) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;

    if (of.ndim != xf.ndim or !std.mem.eql(i32, xf.shape[0..xf.ndim], of.shape[0..of.ndim])) return error.InvalidShape;
    if (xf.strides[xf.ndim - 1] != 1) return error.InvalidShape;

    var B: u32 = 1;
    var H: u32 = 1;
    var S: u32 = 0;
    var D: u32 = 0;
    var x_sb: i64 = 0;
    var x_sh: i64 = 0;
    var x_ss: i64 = 0;
    var o_sb: i64 = 0;
    var o_sh: i64 = 0;
    var o_ss: i64 = 0;
    switch (xf.ndim) {
        2 => {
            S = try op_contract.checkedDimU32(xf.shape[0]);
            D = try op_contract.checkedDimU32(xf.shape[1]);
            x_ss = xf.strides[0];
            o_ss = of.strides[0];
        },
        3 => switch (cfg.layout) {
            .bhsd => {
                H = try op_contract.checkedDimU32(xf.shape[0]);
                S = try op_contract.checkedDimU32(xf.shape[1]);
                D = try op_contract.checkedDimU32(xf.shape[2]);
                x_sh = xf.strides[0];
                x_ss = xf.strides[1];
                o_sh = of.strides[0];
                o_ss = of.strides[1];
            },
            .bshd => {
                S = try op_contract.checkedDimU32(xf.shape[0]);
                H = try op_contract.checkedDimU32(xf.shape[1]);
                D = try op_contract.checkedDimU32(xf.shape[2]);
                x_ss = xf.strides[0];
                x_sh = xf.strides[1];
                o_ss = of.strides[0];
                o_sh = of.strides[1];
            },
        },
        4 => switch (cfg.layout) {
            .bhsd => {
                B = try op_contract.checkedDimU32(xf.shape[0]);
                H = try op_contract.checkedDimU32(xf.shape[1]);
                S = try op_contract.checkedDimU32(xf.shape[2]);
                D = try op_contract.checkedDimU32(xf.shape[3]);
                x_sb = xf.strides[0];
                x_sh = xf.strides[1];
                x_ss = xf.strides[2];
                o_sb = of.strides[0];
                o_sh = of.strides[1];
                o_ss = of.strides[2];
            },
            .bshd => {
                B = try op_contract.checkedDimU32(xf.shape[0]);
                S = try op_contract.checkedDimU32(xf.shape[1]);
                H = try op_contract.checkedDimU32(xf.shape[2]);
                D = try op_contract.checkedDimU32(xf.shape[3]);
                x_sb = xf.strides[0];
                x_ss = xf.strides[1];
                x_sh = xf.strides[2];
                o_sb = of.strides[0];
                o_ss = of.strides[1];
                o_sh = of.strides[2];
            },
        },
        else => return error.InvalidShape,
    }
    if (x_sb < 0 or x_sh < 0 or x_ss < 0 or o_sb < 0 or o_sh < 0 or o_ss < 0) return error.InvalidShape;
    if (cfg.dims > D or (cfg.dims & 1) != 0) return error.InvalidShape;

    const pos_sb: u64 = if (pf.ndim == 1) blk: {
        if (pf.shape[0] != @as(i32, @intCast(S))) return error.InvalidShape;
        break :blk 0;
    } else if (pf.ndim == 2) blk: {
        if (pf.shape[0] != @as(i32, @intCast(B)) or pf.shape[1] != @as(i32, @intCast(S))) return error.InvalidShape;
        break :blk @intCast(S);
    } else return error.InvalidShape;

    const total_bh = std.math.mul(u32, B, H) catch return error.InvalidShape;
    const total_work: u32 = (cfg.dims >> 1) + (D - cfg.dims);
    const x_elems = try op_contract.checkedElemCount(xf);
    const pos_elems: u64 = if (pf.ndim == 1) S else try op_contract.checkedMulU64(B, S);

    return .{
        .dims = .{
            .B = B,
            .H = H,
            .S = S,
            .D = D,
            .total_bh = total_bh,
            .total_work = total_work,
            .x_sb = @intCast(x_sb),
            .x_sh = @intCast(x_sh),
            .x_ss = @intCast(x_ss),
            .o_sb = @intCast(o_sb),
            .o_sh = @intCast(o_sh),
            .o_ss = @intCast(o_ss),
            .pos_sb = pos_sb,
        },
        .elems = .init(.{
            .x = x_elems,
            .positions = pos_elems,
            .out = x_elems,
        }),
    };
}

pub const rope_positions_contract: op_contract.OpContract(
    RopePositionsArg,
    RopePositionsRoute,
    RopePositionsConfig,
    RopePositionsDims,
) = .{
    .args = .init(.{
        .x = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.range(2, 4),
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 }),
            .dtype_as = null,
            .layout = .init(.{ .metal_bf16 = .inner_unit, .metal_f32 = .inner_unit }),
            .extent = .exact,
            .in_place_with = null,
        },
        .positions = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.range(1, 2),
            .dtypes = op_contract.DTypeSet.only(.int32),
            .dtype_as = null,
            .layout = .init(.{ .metal_bf16 = .row_contiguous, .metal_f32 = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .out = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.range(2, 4),
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 }),
            .dtype_as = @intFromEnum(RopePositionsArg.x),
            .layout = .init(.{ .metal_bf16 = .row_contiguous, .metal_f32 = .row_contiguous }),
            .extent = .exact,
            .in_place_with = @intFromEnum(RopePositionsArg.x),
        },
    }),
    .kernels = .init(.{
        .metal_bf16 = &.{"qs_llm_rope_positions_bf16"},
        .metal_f32 = &.{"qs_llm_rope_positions_f32"},
    }),
    .dims = ropePositionsDims,
};

fn ropePositionsRoute(dev: Device, x: Tensor) Error!RopePositionsRoute {
    return switch (dev.vt.kind) {
        .metal => switch (x.dtype) {
            .bfloat16 => .metal_bf16,
            .float32 => .metal_f32,
            else => Error.InvalidDType,
        },
        .cuda, .hip, .rdna4_hsa => Error.UnsupportedOperation,
    };
}

fn dispatchRopePositionsMetal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    positions: Tensor,
    out: Tensor,
    cfg: RopePositionsConfig,
    v: op_contract.Validated(RopePositionsRoute, RopePositionsDims),
) Error!void {
    if (v.dims.B == 0 or v.dims.H == 0 or v.dims.S == 0 or v.dims.D == 0 or v.dims.total_work == 0) return;
    const inv_freq_scale_f64: f64 = if (cfg.dims > 0)
        -2.0 * std.math.log2(@as(f64, cfg.base)) / @as(f64, @floatFromInt(cfg.dims))
    else
        0.0;
    const inv_freq_scale: f32 = @floatCast(inv_freq_scale_f64);
    const inv_freq_scale_lo: f32 = @floatCast(inv_freq_scale_f64 - @as(f64, inv_freq_scale));
    const params: kg_llm.RopePositionsParams = .{
        .B = v.dims.B,
        .H = v.dims.H,
        .S = v.dims.S,
        .D = v.dims.D,
        .dims = cfg.dims,
        .traditional = if (cfg.traditional) 1 else 0,
        .scale = cfg.scale,
        .inv_freq_scale = inv_freq_scale,
        .x_sb = v.dims.x_sb,
        .x_sh = v.dims.x_sh,
        .x_ss = v.dims.x_ss,
        .o_sb = v.dims.o_sb,
        .o_sh = v.dims.o_sh,
        .o_ss = v.dims.o_ss,
        .pos_sb = v.dims.pos_sb,
        .inv_freq_scale_lo = inv_freq_scale_lo,
        ._pad = 0,
    };
    const pso = try getGroupLlmTranscendentalPso(dev, cache, rope_positions_contract.kernels.get(v.route)[0]);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(positions, 1);
    try enc.setTensor(out, 2);
    try enc.setValue(kg_llm.RopePositionsParams, &params, 3);
    const tg_x: u32 = @min(v.dims.total_work, 64);
    const tg_y: u32 = @min(v.dims.S, 256 / tg_x);
    try enc.launchThreads(ticket, .{ v.dims.total_work, v.dims.S, v.dims.total_bh }, .{ tg_x, tg_y, 1 });
}

/// Deterministic RoPE with explicit per-token `positions` (`[B, S]` or `[S]` int32).
/// Supports `bf16` and `f32`, 2D `[S, D]`, 3D `[H, S, D]` / `[S, H, D]`, or 4D `[B, H, S, D]` / `[B, S, H, D]`.
pub fn ropePositions(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    positions: Tensor,
    out: Tensor,
    cfg: RopePositionsConfig,
) Error!void {
    const r = try ropePositionsRoute(dev, x);
    const facts: op_contract.Facts(RopePositionsArg) = .init(.{
        .x = x.facts(),
        .positions = positions.facts(),
        .out = out.facts(),
    });
    const v = try op_contract.validate(&rope_positions_contract, r, &facts, cfg);
    switch (v.route) {
        .metal_bf16, .metal_f32 => try dispatchRopePositionsMetal(dev, cache, enc, x, positions, out, cfg, v),
    }
}

pub const DenseAttnConfig = struct {
    scale: f32,
    is_causal: bool = true,
    causal_offset: u32 = 0,
    window_size: u32 = 0,
    softcap: f32 = 0.0,
};

pub const DenseGqaAttnArg = enum(u8) {
    q = 0,
    k = 1,
    v = 2,
    out = 3,
};

pub const DenseGqaAttnDims = struct {
    B: u32,
    HQ: u32,
    HKV: u32,
    SQ: u32,
    SK: u32,
    D: u32,
    k_sb: u64,
    k_sh: u64,
    k_ss: u64,
    v_sb: u64,
    v_sh: u64,
    v_ss: u64,
};

fn denseGqaAttnDims(
    facts: *const op_contract.Facts(DenseGqaAttnArg),
    cfg: DenseAttnConfig,
) op_contract.Error!op_contract.Need(DenseGqaAttnArg, DenseGqaAttnDims) {
    if (!std.math.isFinite(cfg.scale) or !std.math.isFinite(cfg.softcap) or cfg.softcap < 0.0) return error.InvalidShape;
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const kf = facts.get(.k) orelse return error.InvalidShape;
    const vf = facts.get(.v) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;

    const sd = try op_contract.sdpaDims(qf, kf, vf, of);
    if (kf.strides[3] != 1 or vf.strides[3] != 1) return error.InvalidShape;
    if (kf.strides[0] < 0 or kf.strides[1] < 0 or kf.strides[2] < 0) return error.InvalidShape;
    if (vf.strides[0] < 0 or vf.strides[1] < 0 or vf.strides[2] < 0) return error.InvalidShape;
    if (sd.HQ == 0 or sd.D == 0 or sd.D > kg_llm.MAX_HEAD_DIM) return error.InvalidShape;
    if (!cfg.is_causal and cfg.window_size > 0 and sd.SQ > 1) return error.InvalidShape;

    return .{
        .dims = .{
            .B = sd.B,
            .HQ = sd.HQ,
            .HKV = sd.HKV,
            .SQ = sd.SQ,
            .SK = sd.SK,
            .D = sd.D,
            .k_sb = @intCast(kf.strides[0]),
            .k_sh = @intCast(kf.strides[1]),
            .k_ss = @intCast(kf.strides[2]),
            .v_sb = @intCast(vf.strides[0]),
            .v_sh = @intCast(vf.strides[1]),
            .v_ss = @intCast(vf.strides[2]),
        },
        .elems = .init(.{
            .q = sd.q_elems,
            .k = sd.k_elems,
            .v = sd.k_elems,
            .out = sd.q_elems,
        }),
    };
}

pub const dense_gqa_attn_contract: op_contract.OpContract(
    DenseGqaAttnArg,
    MetalOnlyRoute,
    DenseAttnConfig,
    DenseGqaAttnDims,
) = .{
    .args = .init(.{
        .q = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .k = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .inner_unit }),
            .extent = .exact,
            .in_place_with = null,
        },
        .v = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .inner_unit }),
            .extent = .exact,
            .in_place_with = null,
        },
        .out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal = &.{"qs_llm_dense_gqa_attn_bf16"},
    }),
    .dims = denseGqaAttnDims,
};

fn dispatchDenseGqaAttnMetal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v_t: Tensor,
    out: Tensor,
    cfg: DenseAttnConfig,
    val: op_contract.Validated(MetalOnlyRoute, DenseGqaAttnDims),
) Error!void {
    if (val.dims.B == 0 or val.dims.SQ == 0 or val.dims.SK == 0) return;
    const params: kg_llm.DenseAttnParams = .{
        .B = val.dims.B,
        .HQ = val.dims.HQ,
        .HKV = val.dims.HKV,
        .SQ = val.dims.SQ,
        .SK = val.dims.SK,
        .D = val.dims.D,
        .causal_offset = cfg.causal_offset,
        .is_causal = if (cfg.is_causal) 1 else 0,
        .window_size = cfg.window_size,
        .scale = cfg.scale,
        .softcap = cfg.softcap,
        ._pad = 0,
        .k_sb = val.dims.k_sb,
        .k_sh = val.dims.k_sh,
        .k_ss = val.dims.k_ss,
        .v_sb = val.dims.v_sb,
        .v_sh = val.dims.v_sh,
        .v_ss = val.dims.v_ss,
    };
    const pso = try getGroupLlmTranscendentalPso(dev, cache, dense_gqa_attn_contract.kernels.get(val.route)[0]);
    const ticket = val.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(q, 0);
    try enc.setTensorReadOnly(k, 1);
    try enc.setTensorReadOnly(v_t, 2);
    try enc.setTensor(out, 3);
    try enc.setValue(kg_llm.DenseAttnParams, &params, 4);
    try enc.launchThreadgroups(ticket, .{ val.dims.SQ, val.dims.HQ, val.dims.B }, .{ 32, 1, 1 });
}

/// Deterministic Dense GQA Attention with causal masking, sliding window, and logit softcap.
/// `Q [B, HQ, SQ, D]`, strided `K/V [B, HKV, SK, D]` (`stride[3] == 1`) -> `O [B, HQ, SQ, D]`, `D <= 256`.
/// Sliding window (`window_size > 0`) requires `is_causal == true` or `SQ == 1`.
pub fn denseGqaAttention(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    out: Tensor,
    cfg: DenseAttnConfig,
) Error!void {
    const r = try metalOnlyRoute(dev);
    const facts: op_contract.Facts(DenseGqaAttnArg) = .init(.{
        .q = q.facts(),
        .k = k.facts(),
        .v = v.facts(),
        .out = out.facts(),
    });
    const val = try op_contract.validate(&dense_gqa_attn_contract, r, &facts, cfg);
    switch (val.route) {
        .metal => try dispatchDenseGqaAttnMetal(dev, cache, enc, q, k, v, out, cfg, val),
    }
}

test "ext.llm: resolveGroupMathMode delegates to metal_units.llmUnitMathMode" {
    try std.testing.expectEqual(types.MathMode.precise, resolveGroupMathMode(.metal, .precise));
    try std.testing.expectEqual(types.MathMode.mlx_safe, resolveGroupMathMode(.metal, .mlx_safe));
    try std.testing.expectEqual(types.MathMode.precise, resolveGroupMathMode(.cuda, .precise));
    try std.testing.expectEqual(types.MathMode.precise, resolveGroupMathMode(.cuda, .mlx_safe));
    try std.testing.expectEqual(types.MathMode.precise, resolveGroupMathMode(.hip, .mlx_safe));
    try std.testing.expectEqual(types.MathMode.precise, resolveGroupMathMode(.rdna4_hsa, .mlx_safe));
}

test "ext.llm: every dispatched kernel literal matches quickgroup-llm or quickgroup-elem entries" {
    const sources = [_]struct { label: []const u8, src: [:0]const u8 }{
        .{ .label = "ext/llm.zig", .src = @embedFile("llm.zig") },
        .{ .label = "kv/kernels.zig", .src = @embedFile("../kv/kernels.zig") },
    };
    var known = std.StringHashMap(void).init(std.testing.allocator);
    defer known.deinit();
    for (kg_llm.CORE_ENTRIES) |e| try known.put(e, {});
    for (kg_llm.TRANSCENDENTAL_ENTRIES) |e| try known.put(e, {});
    for (kg_elem.INDEX_SORT_QUANT_ENTRIES) |e| try known.put(e, {});

    var dispatched = std.StringHashMap(void).init(std.testing.allocator);
    defer dispatched.deinit();
    const prefix = "qs" ++ "_";
    for (sources) |item| {
        var tok = std.zig.Tokenizer.init(item.src);
        while (true) {
            const t = tok.next();
            if (t.tag == .eof) break;
            if (t.tag != .string_literal) continue;
            const raw = item.src[t.loc.start..t.loc.end];
            if (raw.len < 2 + prefix.len) continue;
            const inner = raw[1 .. raw.len - 1];
            if (!std.mem.startsWith(u8, inner, prefix)) continue;
            if (!known.contains(inner)) {
                std.debug.print("{s}: unknown kernel literal '{s}'\n", .{ item.label, inner });
                return error.UnknownKernelLiteral;
            }
            try dispatched.put(inner, {});
        }
    }
    for (kg_llm.CORE_ENTRIES) |e| {
        if (!dispatched.contains(e)) {
            std.debug.print("ext/llm.zig+kv/kernels.zig: unused quickgroup-llm core entry '{s}'\n", .{e});
            return error.UnusedKernelEntry;
        }
    }
    for (kg_llm.TRANSCENDENTAL_ENTRIES) |e| {
        if (!dispatched.contains(e)) {
            std.debug.print("ext/llm.zig+kv/kernels.zig: unused quickgroup-llm transcendental entry '{s}'\n", .{e});
            return error.UnusedKernelEntry;
        }
    }
}
