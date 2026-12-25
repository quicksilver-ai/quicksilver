//! `quicksilver.ext.llm` — High-Level Deterministic LLM Inference Primitives.
//!
//! Portable across Metal, CUDA, Direct RDNA 4 HSA-AQL, and HIP via `KernelBundle`.
//! Covers the exact fused operations every modern LLM engine needs (and MLX lacks):
//!   - `rmsNormResidual`: fused `x += residual; normed = rms_norm(x, w, eps)`
//!   - `fusedSwiglu` / `fusedGeglu`: fused split-projection activation
//!   - `moeRouteTopK`: deterministic Softmax / Sigmoid+Bias MoE Top-K router
//!   - `greedyArgmax`: deterministic parallel `[B, V]` argmax (lowest-index tie breaking)
//!   - `gdnStep`: fused DeltaNet / GDN in-place recurrent state step
//!   - `QuantWeight` + `quantLinear`: unified multi-format quantized linear dispatch
//!
//! Paged KV append and attention live behind `quickllm.kv_pool.KvPool` + `quickllm.llm.Step` (`src/kv/kernels.zig`).

const std = @import("std");
const op_contract = @import("op_contract");
const kg_llm = @import("quickgroup_llm");
const kg_elem = @import("quickgroup_elem");
const metal_units = @import("metal_units");
const ext_llm_kernels = metal_units.ext_llm_kernels;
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

const gate_up_metal_entry: [:0]const u8 = "qs_fus__llm_fused_gate_up_bf16";
const gate_up_cuda_entry: [:0]const u8 = "qs_llm_fused_gate_up_bf16";

fn resolveGroupMathMode(kind: device.BackendKind, declared: kg_llm.UnitMathMode) types.MathMode {
    return metal_units.llmUnitMathMode(kind == .metal, declared);
}

pub fn groupLlmCoreBundle(kind: device.BackendKind, fn_name_z: [:0]const u8) Error!KernelBundle {
    const u = metal_units.findDeclared(&ext_llm_kernels.LLM_CORE, fn_name_z) orelse return Error.FunctionNotFound;
    return .{
        .fn_name_z = fn_name_z,
        .msl_source = u.source,
        .math_mode = if (kind == .metal) u.modes[0] else .precise,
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
    const bundle = try groupLlmCoreBundle(dev.vt.kind, fn_name_z);
    return cache.getOrCompileBundle(dev, bundle);
}

pub fn groupLlmTranscendentalBundle(kind: device.BackendKind, fn_name_z: [:0]const u8) Error!KernelBundle {
    if (kind == .cuda and std.mem.eql(u8, fn_name_z, gate_up_cuda_entry)) {
        return .{
            .fn_name_z = fn_name_z,
            .cuda_source = @embedFile("../cuda/fused_gate_up.cu"),
            .math_mode = .precise,
        };
    }
    const u = metal_units.findDeclared(&ext_llm_kernels.LLM_TRANSCENDENTAL, fn_name_z) orelse return Error.FunctionNotFound;
    return .{
        .fn_name_z = fn_name_z,
        .msl_source = u.source,
        .math_mode = if (kind == .metal) u.modes[0] else .precise,
    };
}

fn getGroupLlmTranscendentalPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8) Error!Pipeline {
    const bundle = try groupLlmTranscendentalBundle(dev.vt.kind, fn_name_z);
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
            .dtype_as = @backingInt(RmsNormResidualArg.x),
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .weight = .{
            .role = .buffer_ro,
            .required = false,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @backingInt(RmsNormResidualArg.x),
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .x_out = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @backingInt(RmsNormResidualArg.x),
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = @backingInt(RmsNormResidualArg.x),
        },
        .normed = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @backingInt(RmsNormResidualArg.x),
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal = &.{"qs_fus__llm_rmsnorm_residual_bf16"},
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
    const params: metal_units.LlmRmsNormResidualParams = .{
        .m_dim = v.dims.M,
        .hidden_dim = v.dims.H,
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
    try enc.setValue(metal_units.LlmRmsNormResidualParams, &params, 5);
    try enc.launchThreadgroups(ticket, .{ v.dims.M, 1, 1 }, .{ kg_llm.TG_WIDTH, 1, 1 });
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
            .dtype_as = @backingInt(FusedGateUpArg.gate_up),
            .layout = .init(.{ .metal = .row_contiguous, .cuda = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal = &.{gate_up_metal_entry},
        .cuda = &.{gate_up_cuda_entry},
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
        const pso = try getGroupLlmTranscendentalPso(dev, cache, fused_gate_up_contract.kernels.get(v.route)[0]);
        const ticket = v.ticket();
        const params: kg_llm.GateUpParams = .{ .M = v.dims.M, .I = v.dims.I, .mode = @backingInt(kind), ._pad = 0 };
        try enc.bindPipeline(ticket, pso);
        try enc.setTensorReadOnly(gate_up, 0);
        try enc.setTensor(out, 1);
        try enc.setValue(kg_llm.GateUpParams, &params, 2);
        try enc.launchThreads(ticket, .{ v.dims.I, v.dims.M, 1 }, .{ @min(v.dims.I, 256), 1, 1 });
        return;
    }
    const pso = try getGroupLlmTranscendentalPso(dev, cache, fused_gate_up_contract.kernels.get(v.route)[0]);
    const ticket = v.ticket();
    const params: metal_units.LlmGateUpParams = .{ .m_dim = v.dims.M, .inter_dim = v.dims.I, .mode = @backingInt(kind) };
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(gate_up, 0);
    try enc.setTensor(out, 1);
    try enc.setValue(metal_units.LlmGateUpParams, &params, 2);
    const tg_x: u32 = @min(v.dims.I, 256);
    try enc.launchThreadgroups(ticket, .{ (v.dims.I + tg_x - 1) / tg_x, v.dims.M, 1 }, .{ tg_x, 1, 1 });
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
        .metal_f32 = &.{"qs_fus__llm_moe_route_topk_bf16"},
        .metal_bf16 = &.{"qs_fus__llm_moe_route_topk_bf16_out_bf16"},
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
    const pso = try getGroupLlmTranscendentalPso(dev, cache, moe_route_topk_contract.kernels.get(v.route)[0]);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(logits, 0);
    try enc.setTensorReadOnly(bias orelse logits, 1);
    try enc.setTensor(out_ids, 2);
    try enc.setTensor(out_weights, 3);
    if (v.route == .metal_f32) {
        const params: metal_units.LlmMoeRouteF32Params = .{
            .m_dim = v.dims.M,
            .num_experts = v.dims.E,
            .top_k = cfg.top_k,
            .has_bias = if (bias != null) 1 else 0,
            .renorm = if (cfg.renorm) 1 else 0,
            .route_scale = cfg.route_scale,
            .use_sigmoid = if (cfg.use_sigmoid) 1 else 0,
        };
        try enc.setValue(metal_units.LlmMoeRouteF32Params, &params, 4);
    } else {
        const params: metal_units.LlmMoeRouteBf16Params = .{
            .m_dim = v.dims.M,
            .num_experts = v.dims.E,
            .top_k = cfg.top_k,
            .has_bias = if (bias != null) 1 else 0,
            .renorm = if (cfg.renorm) 1 else 0,
            .route_scale = cfg.route_scale,
        };
        try enc.setValue(metal_units.LlmMoeRouteBf16Params, &params, 4);
    }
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
        .metal_bf16 = &.{"qs_fus__llm_greedy_argmax_bf16"},
        .metal_f32 = &.{"qs_fus__llm_greedy_argmax_f32"},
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
    const params: metal_units.LlmArgmaxParams = .{ .batch_size = v.dims.B, .vocab_size = v.dims.V };
    const pso = try getGroupLlmPso(dev, cache, greedy_argmax_contract.kernels.get(v.route)[0]);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(logits, 0);
    try enc.setTensor(out_ids, 1);
    try enc.setTensor(out_vals, 2);
    try enc.setValue(metal_units.LlmArgmaxParams, &params, 3);
    try enc.launchThreadgroups(ticket, .{ v.dims.B, 1, 1 }, .{ kg_llm.TG_WIDTH, 1, 1 });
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
        .metal = &.{"qs_fus__llm_gdn_step_bf16"},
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
    const params: metal_units.LlmGdnStepParams = .{ .batch_size = v.dims.B, .num_heads = v.dims.H, .dk_dim = v.dims.DK, .dv_dim = v.dims.DV };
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
    try enc.setValue(metal_units.LlmGdnStepParams, &params, 7);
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
    int8_b256f = 3,
    hint4l_g16_h256 = 4,
};

pub const QuantWeight = struct {
    format: QuantFormat,
    weight: Tensor,
    scales: ?Tensor = null,
    biases: ?Tensor = null,
    mscales: ?Tensor = null,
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
        .int8_b256f, .hint4l_g16_h256 => return error.InvalidShape,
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
            .dtype_as = @backingInt(QuantLinearArg.x),
            .layout = op_contract.LayoutCap(QuantLinearRoute).initFill(.row_contiguous),
            .extent = .at_least,
            .in_place_with = null,
        },
        .biases = .{
            .role = .buffer_ro,
            .required = false,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @backingInt(QuantLinearArg.x),
            .layout = op_contract.LayoutCap(QuantLinearRoute).initFill(.row_contiguous),
            .extent = .at_least,
            .in_place_with = null,
        },
        .y = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @backingInt(QuantLinearArg.x),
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
            .int8_b256f, .hint4l_g16_h256 => Error.UnsupportedOperation,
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

pub const QsGatherMmParams = kg_elem.QsGatherMmParams;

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
        .int8_b256f, .hint4l_g16_h256 => return error.InvalidShape,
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
        .metal_bf16 = &.{"qs_fus__elem_gather_mm_bf16"},
        .metal_q4 = &.{"qs_fus__elem_gather_qmm_affine_bf16"},
    }),
    .dims = groupedDims,
};

fn groupedRoute(dev: Device, bank: QuantWeight) Error!GroupedRoute {
    return switch (dev.vt.kind) {
        .metal => switch (bank.format) {
            .bf16_nt, .bf16_nn => .metal_bf16,
            .q4_g64_affine => .metal_q4,
            .int8_b256f, .hint4l_g16_h256 => Error.UnsupportedOperation,
        },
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
    const fn_name_z = grouped_contract.kernels.get(v.route)[0];
    const u = metal_units.findDeclared(&ext_llm_kernels.ELEM_GATHER, fn_name_z) orelse return Error.FunctionNotFound;
    const pipe = try cache.getOrCompileBundle(dev, .{
        .msl_source = u.source,
        .fn_name_z = fn_name_z,
        .math_mode = u.modes[0],
    });
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pipe);
    try enc.setTensorReadOnly(ids, 0);
    try enc.setTensorReadOnly(ids, 1);
    try enc.setTensorReadOnly(x, 2);
    try enc.setTensorReadOnly(bank.weight, 3);
    if (q4) {
        const p: metal_units.ElemGatherQmmAffineParams = .{
            .m_dim = v.dims.M,
            .n_dim = v.dims.N,
            .k_dim = v.dims.K,
            .lhs_rows = v.dims.lhs_rows,
            .has_lhs_idx = v.dims.has_lhs_idx,
            .lhs_is_u32 = 0,
            .num_experts = v.dims.E,
            .has_rhs_idx = 1,
            .rhs_is_u32 = 0,
            .group_size = 64,
            .bits = 4,
        };
        try enc.setTensorReadOnly(bank.scales.?, 4);
        try enc.setTensorReadOnly(bank.biases.?, 5);
        try enc.setTensor(out, 6);
        try enc.setValue(metal_units.ElemGatherQmmAffineParams, &p, 7);
    } else {
        const p: metal_units.ElemGatherMmParams = .{
            .m_dim = v.dims.M,
            .n_dim = v.dims.N,
            .k_dim = v.dims.K,
            .lhs_rows = v.dims.lhs_rows,
            .has_lhs_idx = v.dims.has_lhs_idx,
            .lhs_is_u32 = 0,
            .num_experts = v.dims.E,
            .has_rhs_idx = 1,
            .rhs_is_u32 = 0,
            .transpose_w = v.dims.transpose_w,
        };
        try enc.setTensor(out, 4);
        try enc.setValue(metal_units.ElemGatherMmParams, &p, 5);
    }
    try enc.launchThreadgroups(ticket, .{ v.dims.M, (v.dims.N + 7) / 8, 1 }, .{ 64, 1, 1 });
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
        .metal = &.{"qs_fus__llm_combine_bf16"},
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
    const params: metal_units.LlmCombineParams = .{
        .tokens_dim = v.dims.tokens,
        .routes_dim = v.dims.routes,
        .width_dim = v.dims.width,
    };
    const pso = try getGroupLlmPso(dev, cache, combine_contract.kernels.get(v.route)[0]);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(weights, 1);
    try enc.setTensor(out, 2);
    try enc.setValue(metal_units.LlmCombineParams, &params, 3);
    const tg_x: u32 = @min(256, v.dims.width);
    try enc.launchThreadgroups(ticket, .{ (v.dims.width + tg_x - 1) / tg_x, v.dims.tokens, 1 }, .{ tg_x, 1, 1 });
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
    const u32_max_i64: i64 = std.math.maxInt(u32);
    if (x_sb > u32_max_i64 or x_sh > u32_max_i64 or x_ss > u32_max_i64 or
        o_sb > u32_max_i64 or o_sh > u32_max_i64 or o_ss > u32_max_i64)
    {
        return error.InvalidShape;
    }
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
            .dtype_as = @backingInt(RopePositionsArg.x),
            .layout = .init(.{ .metal_bf16 = .row_contiguous, .metal_f32 = .row_contiguous }),
            .extent = .exact,
            .in_place_with = @backingInt(RopePositionsArg.x),
        },
    }),
    .kernels = .init(.{
        .metal_bf16 = &.{"qs_fus__llm_rope_positions_bf16"},
        .metal_f32 = &.{"qs_fus__llm_rope_positions_f32"},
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
    const params: metal_units.LlmRopePositionsParams = .{
        .batch_size = v.dims.B,
        .num_heads = v.dims.H,
        .seq_len = v.dims.S,
        .head_dim = v.dims.D,
        .rope_dims = cfg.dims,
        .traditional = if (cfg.traditional) 1 else 0,
        .scale = cfg.scale,
        .inv_freq_scale = inv_freq_scale,
        .inv_freq_scale_lo = inv_freq_scale_lo,
        .x_sb = @intCast(v.dims.x_sb),
        .x_sh = @intCast(v.dims.x_sh),
        .x_ss = @intCast(v.dims.x_ss),
        .o_sb = @intCast(v.dims.o_sb),
        .o_sh = @intCast(v.dims.o_sh),
        .o_ss = @intCast(v.dims.o_ss),
        .pos_sb = @intCast(v.dims.pos_sb),
    };
    const pso = try getGroupLlmTranscendentalPso(dev, cache, rope_positions_contract.kernels.get(v.route)[0]);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(positions, 1);
    try enc.setTensor(out, 2);
    try enc.setValue(metal_units.LlmRopePositionsParams, &params, 3);
    const tg_x: u32 = @min(v.dims.total_work, 64);
    const tg_y: u32 = @min(v.dims.S, 256 / tg_x);
    try enc.launchThreadgroups(
        ticket,
        .{ (v.dims.total_work + tg_x - 1) / tg_x, (v.dims.S + tg_y - 1) / tg_y, v.dims.total_bh },
        .{ tg_x, tg_y, 1 },
    );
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
    const u32_max_i64: i64 = std.math.maxInt(u32);
    if (kf.strides[0] > u32_max_i64 or kf.strides[1] > u32_max_i64 or kf.strides[2] > u32_max_i64 or
        vf.strides[0] > u32_max_i64 or vf.strides[1] > u32_max_i64 or vf.strides[2] > u32_max_i64)
    {
        return error.InvalidShape;
    }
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
        .metal = &.{"qs_fus__llm_dense_gqa_attn_bf16"},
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
    const params: metal_units.LlmDenseGqaAttnParams = .{
        .batch_size = val.dims.B,
        .sq_dim = val.dims.SQ,
        .hq_dim = val.dims.HQ,
        .hkv_dim = val.dims.HKV,
        .head_dim = val.dims.D,
        .is_causal = if (cfg.is_causal) 1 else 0,
        .window_size = cfg.window_size,
        .scale = cfg.scale,
        .softcap = cfg.softcap,
        .sk_dim = val.dims.SK,
        .causal_offset = cfg.causal_offset,
        .k_sb = @intCast(val.dims.k_sb),
        .k_sh = @intCast(val.dims.k_sh),
        .k_ss = @intCast(val.dims.k_ss),
        .v_sb = @intCast(val.dims.v_sb),
        .v_sh = @intCast(val.dims.v_sh),
        .v_ss = @intCast(val.dims.v_ss),
    };
    const pso = try getGroupLlmTranscendentalPso(dev, cache, dense_gqa_attn_contract.kernels.get(val.route)[0]);
    const ticket = val.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(q, 0);
    try enc.setTensorReadOnly(k, 1);
    try enc.setTensorReadOnly(v_t, 2);
    try enc.setTensor(out, 3);
    try enc.setValue(metal_units.LlmDenseGqaAttnParams, &params, 4);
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
    for (kg_elem.GATHER_MM_ENTRIES) |e| try known.put(e, {});
    try known.put(gate_up_cuda_entry, {});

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
