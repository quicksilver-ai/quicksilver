//! `quicksilver.ext.llm` — High-Level Deterministic LLM Inference Primitives.
//!
//! Portable across Metal, CUDA, Direct RDNA 4 HSA-AQL, and HIP via `KernelBundle`.
//! Covers the exact fused operations every modern LLM engine needs (and MLX lacks):
//!   - `rmsNormResidual`: fused `x += residual; normed = rms_norm(x, w, eps)`
//!   - `fusedSwiglu` / `fusedGeglu`: fused split-projection activation
//!   - `ropePagedKvAppend`: fused QK-RMSNorm + RoPE + in-place Paged KV Cache append
//!   - `pagedGqaAttention`: deterministic Paged GQA FlashAttention (causal, sliding window, softcap)
//!   - `moeRouteTopK`: deterministic Softmax / Sigmoid+Bias MoE Top-K router
//!   - `greedyArgmax`: deterministic parallel `[B, V]` argmax (lowest-index tie breaking)
//!   - `gdnStep`: fused DeltaNet / GDN in-place recurrent state step
//!   - `QuantWeight` + `quantLinear`: unified multi-format quantized linear dispatch

const std = @import("std");
const op_contract = @import("op_contract");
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

pub const LLM_MSL = @embedFile("../metal/qs_llm.metal");

const gate_up_entry = "qs_llm_fused_gate_up_bf16";

fn getLlmPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8) Error!Pipeline {
    const bundle: KernelBundle = .{
        .fn_name_z = fn_name_z,
        .msl_source = LLM_MSL,
        .cuda_source = if (std.mem.eql(u8, fn_name_z, gate_up_entry)) @embedFile("../cuda/fused_gate_up.cu") else null,
        .math_mode = .precise,
    };
    return cache.getOrCompileBundle(dev, bundle);
}

const QsRmsResParams = extern struct {
    M: u32,
    H: u32,
    eps: f32,
    has_weight: u32,
};

const QsGateUpParams = extern struct {
    M: u32,
    I: u32,
    mode: u32,
    _pad: u32 = 0,
};

const QsRopeKvParams = extern struct {
    M: u32,
    HQ: u32,
    HKV: u32,
    D: u32,
    rope_dims: u32,
    traditional: u32,
    has_qk_norm: u32,
    total_slots: u32,
    eps: f32,
    log_theta: f32,
    pos_scale: f32,
    _pad: u32 = 0,
};

const QsPagedAttnParams = extern struct {
    B: u32,
    SQ: u32,
    HQ: u32,
    HKV: u32,
    D: u32,
    page_size: u32,
    max_pages: u32,
    is_causal: u32,
    window_size: u32,
    scale: f32,
    softcap: f32,
    num_pages: u32,
};

const QsMoeRouteParams = extern struct {
    M: u32,
    E: u32,
    K: u32,
    use_sigmoid: u32,
    has_bias: u32,
    renorm: u32,
    route_scale: f32,
    _pad: u32 = 0,
};

const QsArgmaxParams = extern struct {
    B: u32,
    V: u32,
};

const QsGdnStepParams = extern struct {
    B: u32,
    H: u32,
    DK: u32,
    DV: u32,
};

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

/// Kernel entry points dispatched by each `RmsNormResidualRoute` (verified by the route-to-kernel table test).
pub const rms_norm_residual_route_kernels = std.enums.EnumArray(RmsNormResidualRoute, []const [:0]const u8).init(.{
    .metal = &.{"qs_llm_rmsnorm_residual_bf16"},
});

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

/// Argument contract for `rmsNormResidual` (`src/metal/qs_llm.metal:24-72`):
/// - `x_out` is `buffer_rw` (`qs_llm.metal:47` stores `xo[h]`, `:65/:69` loads `xo[h]`) with `in_place_with = .x`.
/// - `normed` is `buffer_wo` (`qs_llm.metal:65, :69` stores `no[h]` only, never loads it).
/// - `weight` is optional, `row_contiguous` on `.metal` (`qs_llm.metal:65` reads `w[h]`), with `extent = .at_least`.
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
    const params: QsRmsResParams = .{
        .M = v.dims.M,
        .H = v.dims.H,
        .eps = eps,
        .has_weight = if (weight != null) 1 else 0,
    };
    const pso = try getLlmPso(dev, cache, rms_norm_residual_route_kernels.get(v.route)[0]);
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(residual, 1);
    try enc.setTensorReadOnly(weight orelse x, 2);
    try enc.setTensor(x_out, 3);
    try enc.setTensor(normed, 4);
    try enc.setValue(QsRmsResParams, &params, 5);
    try enc.dispatchThreadgroups(.{ v.dims.M, 1, 1 }, .{ 256, 1, 1 });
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

/// Fused split Gate+Up activation (`gate_up [..., 2*I]` -> `out [..., I]`).
pub fn fusedGateUp(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    gate_up: Tensor,
    out: Tensor,
    kind: enum(u32) { swiglu = 0, geglu = 1 },
) Error!void {
    if (gate_up.dtype != .bfloat16 or out.dtype != .bfloat16) return Error.InvalidDType;
    if (gate_up.ndim == 0 or out.ndim == 0 or !gate_up.isRowContiguous() or !out.isRowContiguous()) return Error.InvalidShape;
    const two_i: u32 = @intCast(gate_up.shape[gate_up.ndim - 1]);
    if (two_i == 0 or (two_i & 1) != 0) return Error.InvalidShape;
    const I = two_i >> 1;
    if (dev.vt.kind == .cuda) {
        comptime std.debug.assert(@sizeOf(QsGateUpParams) == 16);
        const last = gate_up.ndim - 1;
        if (out.ndim != gate_up.ndim or out.shape[last] != I or
            !std.mem.eql(i32, gate_up.shape[0..last], out.shape[0..last])) return Error.InvalidShape;
        if (gate_up.elemCount() == 0) return;
        // The shared dispatch maps flattened rows to CUDA grid.y.
        if (gate_up.elemCount() / two_i > 65535) return Error.UnsupportedOperation;
        for ([_]Tensor{ gate_up, out }) |t| {
            if (t.mtl_buf == null) return Error.UnsupportedOperation;
            if (t.byte_offset % 2 != 0) return Error.InvalidShape;
        }
        // Compact output can overwrite another block's unread gate or up values.
        if (gate_up.mtl_buf == out.mtl_buf and
            gate_up.byte_offset < out.byte_offset +| out.nbytes() and
            out.byte_offset < gate_up.byte_offset +| gate_up.nbytes()) return Error.UnsupportedOperation;
    }
    const M: u32 = @intCast(gate_up.elemCount() / two_i);
    if (M == 0) return;
    const expected_out = std.math.mul(usize, @as(usize, M), @as(usize, I)) catch return Error.InvalidShape;
    if (out.elemCount() < expected_out) return Error.InvalidShape;

    const params: QsGateUpParams = .{ .M = M, .I = I, .mode = @backingInt(kind) };
    const pso = try getLlmPso(dev, cache, gate_up_entry);
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(gate_up, 0);
    try enc.setTensor(out, 1);
    try enc.setValue(QsGateUpParams, &params, 2);
    try enc.dispatchThreads(.{ I, M, 1 }, .{ @min(I, 256), 1, 1 });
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

/// Fused QK-RMSNorm + RoPE + in-place Paged KV Cache append (`qkv [M, (HQ+2*HKV)*D]` -> `q_out [M, HQ, D]`, updates `k_cache`, `v_cache`).
pub fn ropePagedKvAppend(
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
    if (qkv.dtype != .bfloat16 or q_out.dtype != .bfloat16 or k_cache.dtype != .bfloat16 or v_cache.dtype != .bfloat16) {
        return Error.InvalidDType;
    }
    if (positions.dtype != .int32 or slot_mapping.dtype != .int32) return Error.InvalidDType;
    if (!qkv.isRowContiguous() or !q_out.isRowContiguous() or !k_cache.isRowContiguous() or !v_cache.isRowContiguous()) {
        return Error.InvalidShape;
    }
    if (cfg.hq == 0 or cfg.hkv == 0 or cfg.head_dim == 0 or cfg.head_dim > 256 or
        cfg.rope_dims > cfg.head_dim or (cfg.rope_dims & 1) != 0 or cfg.rope_theta <= 0.0)
    {
        return Error.InvalidShape;
    }
    if ((q_norm_w == null) != (k_norm_w == null)) return Error.InvalidShape;
    const has_norm: bool = (q_norm_w != null and k_norm_w != null);
    if (has_norm) {
        if (q_norm_w.?.dtype != .bfloat16 or k_norm_w.?.dtype != .bfloat16) return Error.InvalidDType;
        if (q_norm_w.?.elemCount() < cfg.head_dim or k_norm_w.?.elemCount() < cfg.head_dim) return Error.InvalidShape;
    }
    const M: u32 = std.math.cast(u32, positions.elemCount()) orelse return Error.InvalidShape;
    if (M == 0) return;
    if (slot_mapping.elemCount() < M) return Error.InvalidShape;
    const need_qkv = @as(usize, M) * @as(usize, cfg.hq + 2 * cfg.hkv) * @as(usize, cfg.head_dim);
    const need_q = @as(usize, M) * @as(usize, cfg.hq) * @as(usize, cfg.head_dim);
    if (qkv.elemCount() < need_qkv or q_out.elemCount() < need_q) return Error.InvalidShape;
    if (k_cache.ndim < 3 or v_cache.ndim < 3) return Error.InvalidShape;
    const slot_stride = @as(usize, cfg.hkv) * @as(usize, cfg.head_dim);
    const k_slots = k_cache.elemCount() / slot_stride;
    const v_slots = v_cache.elemCount() / slot_stride;
    const total_slots: u32 = std.math.cast(u32, @min(k_slots, v_slots)) orelse return Error.InvalidShape;

    const params: QsRopeKvParams = .{
        .M = M,
        .HQ = cfg.hq,
        .HKV = cfg.hkv,
        .D = cfg.head_dim,
        .rope_dims = cfg.rope_dims,
        .traditional = if (cfg.traditional) 1 else 0,
        .has_qk_norm = if (has_norm) 1 else 0,
        .total_slots = total_slots,
        .eps = cfg.eps,
        .log_theta = @floatCast(@log(cfg.rope_theta)),
        .pos_scale = cfg.pos_scale,
    };
    const pso = try getLlmPso(dev, cache, "qs_llm_rope_paged_kv_bf16");
    enc.setPipeline(pso);
    try enc.setTensor(qkv, 0);
    try enc.setTensor(q_norm_w orelse qkv, 1);
    try enc.setTensor(k_norm_w orelse qkv, 2);
    try enc.setTensor(positions, 3);
    try enc.setTensor(slot_mapping, 4);
    try enc.setTensor(q_out, 5);
    try enc.setTensor(k_cache, 6);
    try enc.setTensor(v_cache, 7);
    try enc.setValue(QsRopeKvParams, &params, 8);
    try enc.dispatchThreadgroups(.{ cfg.hq + cfg.hkv, M, 1 }, .{ 32, 1, 1 });
}

pub const PagedAttnConfig = struct {
    page_size: u32,
    scale: f32,
    is_causal: bool = true,
    window_size: u32 = 0,
    softcap: f32 = 0.0,
};

/// Deterministic Paged GQA FlashAttention (`Q [B, SQ, HQ, D]`, paged `k_cache`/`v_cache` -> `O [B, SQ, HQ, D]`).
pub fn pagedGqaAttention(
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
    if (q.dtype != .bfloat16 or k_cache.dtype != .bfloat16 or v_cache.dtype != .bfloat16 or out.dtype != .bfloat16) {
        return Error.InvalidDType;
    }
    if (block_tables.dtype != .int32 or seq_lens.dtype != .int32) return Error.InvalidDType;
    if (q.ndim != 4 or out.ndim != 4 or block_tables.ndim != 2 or k_cache.ndim != 4 or v_cache.ndim != 4) return Error.InvalidShape;
    if (!q.isRowContiguous() or !k_cache.isRowContiguous() or !v_cache.isRowContiguous() or !out.isRowContiguous()) {
        return Error.InvalidShape;
    }

    const B: u32 = @intCast(q.shape[0]);
    const SQ: u32 = @intCast(q.shape[1]);
    const HQ: u32 = @intCast(q.shape[2]);
    const D: u32 = @intCast(q.shape[3]);
    const num_pages: u32 = @intCast(k_cache.shape[0]);
    const HKV: u32 = @intCast(k_cache.shape[2]);
    const max_pages: u32 = @intCast(block_tables.shape[1]);
    if (D == 0 or D > 256 or HQ == 0 or HKV == 0 or (HQ % HKV) != 0 or cfg.page_size == 0) return Error.InvalidShape;
    if (k_cache.shape[1] != @as(i32, @intCast(cfg.page_size)) or k_cache.shape[3] != q.shape[3]) return Error.InvalidShape;
    if (!std.mem.eql(i32, k_cache.shape[0..4], v_cache.shape[0..4])) return Error.InvalidShape;
    if (!std.mem.eql(i32, q.shape[0..4], out.shape[0..4])) return Error.InvalidShape;
    if (block_tables.shape[0] < q.shape[0] or seq_lens.elemCount() < B) return Error.InvalidShape;
    if (B == 0 or SQ == 0) return;

    const params: QsPagedAttnParams = .{
        .B = B,
        .SQ = SQ,
        .HQ = HQ,
        .HKV = HKV,
        .D = D,
        .page_size = cfg.page_size,
        .max_pages = max_pages,
        .is_causal = if (cfg.is_causal) 1 else 0,
        .window_size = cfg.window_size,
        .scale = cfg.scale,
        .softcap = cfg.softcap,
        .num_pages = num_pages,
    };
    const pso = try getLlmPso(dev, cache, "qs_llm_paged_gqa_attn_bf16");
    enc.setPipeline(pso);
    try enc.setTensor(q, 0);
    try enc.setTensor(k_cache, 1);
    try enc.setTensor(v_cache, 2);
    try enc.setTensor(block_tables, 3);
    try enc.setTensor(seq_lens, 4);
    try enc.setTensor(out, 5);
    try enc.setValue(QsPagedAttnParams, &params, 6);
    try enc.dispatchThreadgroups(.{ SQ, HQ, B }, .{ 32, 1, 1 });
}

pub const MoeRouteConfig = struct {
    top_k: u32,
    use_sigmoid: bool = false,
    renorm: bool = true,
    route_scale: f32 = 1.0,
};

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
    if (logits.dtype != .bfloat16 or out_ids.dtype != .int32 or
        (out_weights.dtype != .float32 and out_weights.dtype != .bfloat16))
    {
        return Error.InvalidDType;
    }
    if (out_weights.dtype == .bfloat16 and cfg.use_sigmoid) return Error.InvalidDType;
    if (logits.ndim != 2 or !logits.isRowContiguous() or !out_ids.isRowContiguous() or !out_weights.isRowContiguous()) {
        return Error.InvalidShape;
    }
    const M: u32 = @intCast(logits.shape[0]);
    const E: u32 = @intCast(logits.shape[1]);
    if (E == 0 or E > 512 or cfg.top_k == 0 or cfg.top_k > 16 or cfg.top_k > E) return Error.InvalidShape;
    if (M == 0) return;
    if (out_ids.elemCount() < @as(usize, M) * @as(usize, cfg.top_k) or out_weights.elemCount() < @as(usize, M) * @as(usize, cfg.top_k)) {
        return Error.InvalidShape;
    }
    if (bias) |b_t| {
        if (b_t.dtype != .float32) return Error.InvalidDType;
        if (!b_t.isRowContiguous() or b_t.elemCount() < E) return Error.InvalidShape;
    }

    const params: QsMoeRouteParams = .{
        .M = M,
        .E = E,
        .K = cfg.top_k,
        .use_sigmoid = if (cfg.use_sigmoid) 1 else 0,
        .has_bias = if (bias != null) 1 else 0,
        .renorm = if (cfg.renorm) 1 else 0,
        .route_scale = cfg.route_scale,
    };
    const fn_name: [:0]const u8 = if (out_weights.dtype == .bfloat16)
        "qs_llm_moe_route_topk_bf16_out_bf16"
    else
        "qs_llm_moe_route_topk_bf16";
    const pso = try getLlmPso(dev, cache, fn_name);
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(logits, 0);
    try enc.setTensorReadOnly(bias orelse logits, 1);
    try enc.setTensor(out_ids, 2);
    try enc.setTensor(out_weights, 3);
    try enc.setValue(QsMoeRouteParams, &params, 4);
    try enc.dispatchThreadgroups(.{ M, 1, 1 }, .{ 32, 1, 1 });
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
    if (out_ids.dtype != .int32 or out_vals.dtype != .float32) return Error.InvalidDType;
    if (logits.ndim < 2 or !logits.isRowContiguous() or !out_ids.isRowContiguous() or !out_vals.isRowContiguous()) return Error.InvalidShape;
    const V: u32 = @intCast(logits.shape[logits.ndim - 1]);
    if (V == 0) return Error.InvalidShape;
    const B: u32 = @intCast(logits.elemCount() / V);
    if (B == 0) return;
    if (out_ids.elemCount() < B or out_vals.elemCount() < B) return Error.InvalidShape;

    const fn_name: [:0]const u8 = switch (logits.dtype) {
        .bfloat16 => "qs_llm_greedy_argmax_bf16",
        .float32 => "qs_llm_greedy_argmax_f32",
        else => return Error.InvalidDType,
    };
    const params: QsArgmaxParams = .{ .B = B, .V = V };
    const pso = try getLlmPso(dev, cache, fn_name);
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(logits, 0);
    try enc.setTensor(out_ids, 1);
    try enc.setTensor(out_vals, 2);
    try enc.setValue(QsArgmaxParams, &params, 3);
    try enc.dispatchThreadgroups(.{ B, 1, 1 }, .{ 256, 1, 1 });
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
    if (q.dtype != .bfloat16 or k.dtype != .bfloat16 or v.dtype != .bfloat16 or out.dtype != .bfloat16 or
        decay.dtype != .float32 or beta.dtype != .float32 or state.dtype != .float32) return Error.InvalidDType;
    if (q.ndim != 3 or k.ndim != 3 or v.ndim != 3 or state.ndim != 4 or out.ndim != 3) return Error.InvalidShape;
    if (!q.isRowContiguous() or !k.isRowContiguous() or !v.isRowContiguous() or !state.isRowContiguous() or !out.isRowContiguous()) {
        return Error.InvalidShape;
    }
    const B: u32 = @intCast(q.shape[0]);
    const H: u32 = @intCast(q.shape[1]);
    const DK: u32 = @intCast(q.shape[2]);
    const DV: u32 = @intCast(v.shape[2]);
    if (k.shape[0] != q.shape[0] or k.shape[1] != q.shape[1] or k.shape[2] != q.shape[2]) return Error.InvalidShape;
    if (v.shape[0] != q.shape[0] or v.shape[1] != q.shape[1]) return Error.InvalidShape;
    if (state.shape[0] != q.shape[0] or state.shape[1] != q.shape[1] or state.shape[2] != v.shape[2] or state.shape[3] != q.shape[2]) return Error.InvalidShape;
    if (out.shape[0] != q.shape[0] or out.shape[1] != q.shape[1] or out.shape[2] != v.shape[2]) return Error.InvalidShape;
    if (decay.elemCount() < @as(usize, B) * @as(usize, H) or beta.elemCount() < @as(usize, B) * @as(usize, H)) return Error.InvalidShape;
    if (B == 0 or H == 0 or DK == 0 or DV == 0) return;

    const params: QsGdnStepParams = .{ .B = B, .H = H, .DK = DK, .DV = DV };
    const pso = try getLlmPso(dev, cache, "qs_llm_gdn_step_bf16");
    enc.setPipeline(pso);
    try enc.setTensor(q, 0);
    try enc.setTensor(k, 1);
    try enc.setTensor(v, 2);
    try enc.setTensor(decay, 3);
    try enc.setTensor(beta, 4);
    try enc.setTensor(state, 5);
    try enc.setTensor(out, 6);
    try enc.setValue(QsGdnStepParams, &params, 7);
    try enc.dispatchThreadgroups(.{ DV, H, B }, .{ 32, 1, 1 });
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

pub fn quantLinear(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w: QuantWeight,
    y: Tensor,
) Error!void {
    return switch (w.format) {
        .bf16_nt => ops.bf16GemmNt(dev, cache, enc, x, w.weight, y),
        .bf16_nn => ops.bf16GemmNn(dev, cache, enc, x, w.weight, y),
        .q4_g64_affine => ops.q4G64Gemm(
            dev,
            cache,
            enc,
            x,
            w.weight,
            w.scales orelse return Error.InvalidShape,
            w.biases orelse return Error.InvalidShape,
            y,
        ),
    };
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

/// Derive the gather kernels' row-mapping mode (`has_lhs_idx`) from operand shapes.
/// `x` is the activation shape; `lhs_indices` and `rhs_indices` are the index operand shapes
/// (null when absent or empty). One derivation for every caller of `qs_gather_mm_*` and
/// `qs_gather_qmm_affine_*`:
///   - 1: explicit left-hand indices select the input row (`lhs_idx[m]`).
///   - 2: no left-hand indices, and the right-hand indices expand each input row into
///        `routes = out_rows / lhs_rows` output rows in token-major order (`m / routes`).
///   - 0: one output row per input row (cyclic index equals the input row).
pub fn gatherRowMode(x_shape: []const i32, lhs_indices_shape: ?[]const i32, rhs_indices_shape: ?[]const i32) u32 {
    if (lhs_indices_shape != null) return 1;
    if (x_shape.len < 2) return 0;
    var lhs_rows: usize = 1;
    for (x_shape[0 .. x_shape.len - 1]) |d| {
        if (d <= 0) return 0;
        lhs_rows = std.math.mul(usize, lhs_rows, @intCast(d)) catch return 0;
    }
    if (lhs_rows == 0) return 0;
    const rhs_shape = rhs_indices_shape orelse return 0;
    var out_rows: usize = 1;
    for (rhs_shape) |d| {
        if (d <= 0) return 0;
        out_rows = std.math.mul(usize, out_rows, @intCast(d)) catch return 0;
    }
    if (out_rows > lhs_rows and out_rows % lhs_rows == 0) return 2;
    return 0;
}

/// Internal encoding for prevalidated token-major assignments. Reuse the MLX gather kernel ABI.
pub fn dispatchGrouped(dev: Device, cache: *PipelineCache, enc: *Encoder, x: Tensor, bank: QuantWeight, ids: Tensor, out: Tensor) Error!void {
    const q4 = bank.format == .q4_g64_affine;
    const p: QsGatherMmParams = .{
        .M = @intCast(ids.elemCount()),
        .N = @intCast(out.shape[2]),
        .K = @intCast(x.shape[x.ndim - 1]),
        .E = @intCast(bank.weight.shape[0]),
        .lhs_rows = @intCast(if (x.ndim == 2) @as(usize, @intCast(x.shape[0])) else ids.elemCount()),
        .has_lhs_idx = gatherRowMode(x.shapeSlice(), null, ids.shapeSlice()),
        .has_rhs_idx = 1,
        .transpose_w = @intFromBool(bank.format != .bf16_nn),
        .group_size = 64,
        .bits = 4,
        .lhs_is_u32 = 0,
        .rhs_is_u32 = 0,
    };
    const pipe = try cache.getOrCompileBundle(dev, .{
        .msl_source = @embedFile("../metal/qs_elem_ops.metal"),
        .fn_name_z = if (q4) "qs_gather_qmm_affine_bf16" else "qs_gather_mm_bf16",
        .math_mode = .precise,
    });
    enc.setPipeline(pipe);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(bank.weight, 1);
    if (q4) {
        try enc.setTensorReadOnly(bank.scales orelse return error.InvalidShape, 2);
        try enc.setTensorReadOnly(bank.biases orelse return error.InvalidShape, 3);
    }
    const base: u32 = if (q4) 4 else 2;
    try enc.setTensorReadOnly(ids, base);
    try enc.setTensorReadOnly(ids, base + 1);
    try enc.setTensor(out, base + 2);
    try enc.setValue(QsGatherMmParams, &p, base + 3);
    try enc.dispatchThreadgroups(.{ p.M, (p.N + 7) / 8, 1 }, .{ 64, 1, 1 });
}

pub fn dispatchCombine(dev: Device, cache: *PipelineCache, enc: *Encoder, x: Tensor, weights: Tensor, out: Tensor) Error!void {
    const dims = [_]u32{ @intCast(x.shape[0]), @intCast(x.shape[1]), @intCast(x.shape[2]) };
    enc.setPipeline(try getLlmPso(dev, cache, "qs_llm_combine_bf16"));
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(weights, 1);
    try enc.setTensor(out, 2);
    try enc.setValue([3]u32, &dims, 3);
    try enc.dispatchThreads(.{ dims[2], dims[0], 1 }, .{ @min(256, dims[2]), 1, 1 });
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

const QsRopePositionsParams = extern struct {
    B: u32,
    H: u32,
    S: u32,
    D: u32,
    dims: u32,
    traditional: u32,
    scale: f32,
    inv_freq_scale: f32,
    x_sb: u64,
    x_sh: u64,
    x_ss: u64,
    o_sb: u64,
    o_sh: u64,
    o_ss: u64,
    pos_sb: u64,
};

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
    if (x.dtype != .bfloat16 and x.dtype != .float32) return Error.InvalidDType;
    if (out.dtype != x.dtype or positions.dtype != .int32) return Error.InvalidDType;
    if (!std.math.isFinite(cfg.base) or cfg.base <= 0.0 or !std.math.isFinite(cfg.scale)) return Error.InvalidShape;
    if (x.ndim < 2 or x.ndim > 4 or out.ndim != x.ndim) return Error.InvalidShape;
    if (!std.mem.eql(i32, x.shapeSlice(), out.shapeSlice())) return Error.InvalidShape;
    if (!out.isRowContiguous() or !positions.isRowContiguous()) return Error.InvalidShape;
    if (x.strides[x.ndim - 1] != 1) return Error.InvalidShape;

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
    switch (x.ndim) {
        2 => {
            S = std.math.cast(u32, x.shape[0]) orelse return Error.InvalidShape;
            D = std.math.cast(u32, x.shape[1]) orelse return Error.InvalidShape;
            x_ss = x.strides[0];
            o_ss = out.strides[0];
        },
        3 => switch (cfg.layout) {
            .bhsd => {
                H = std.math.cast(u32, x.shape[0]) orelse return Error.InvalidShape;
                S = std.math.cast(u32, x.shape[1]) orelse return Error.InvalidShape;
                D = std.math.cast(u32, x.shape[2]) orelse return Error.InvalidShape;
                x_sh = x.strides[0];
                x_ss = x.strides[1];
                o_sh = out.strides[0];
                o_ss = out.strides[1];
            },
            .bshd => {
                S = std.math.cast(u32, x.shape[0]) orelse return Error.InvalidShape;
                H = std.math.cast(u32, x.shape[1]) orelse return Error.InvalidShape;
                D = std.math.cast(u32, x.shape[2]) orelse return Error.InvalidShape;
                x_ss = x.strides[0];
                x_sh = x.strides[1];
                o_ss = out.strides[0];
                o_sh = out.strides[1];
            },
        },
        4 => switch (cfg.layout) {
            .bhsd => {
                B = std.math.cast(u32, x.shape[0]) orelse return Error.InvalidShape;
                H = std.math.cast(u32, x.shape[1]) orelse return Error.InvalidShape;
                S = std.math.cast(u32, x.shape[2]) orelse return Error.InvalidShape;
                D = std.math.cast(u32, x.shape[3]) orelse return Error.InvalidShape;
                x_sb = x.strides[0];
                x_sh = x.strides[1];
                x_ss = x.strides[2];
                o_sb = out.strides[0];
                o_sh = out.strides[1];
                o_ss = out.strides[2];
            },
            .bshd => {
                B = std.math.cast(u32, x.shape[0]) orelse return Error.InvalidShape;
                S = std.math.cast(u32, x.shape[1]) orelse return Error.InvalidShape;
                H = std.math.cast(u32, x.shape[2]) orelse return Error.InvalidShape;
                D = std.math.cast(u32, x.shape[3]) orelse return Error.InvalidShape;
                x_sb = x.strides[0];
                x_ss = x.strides[1];
                x_sh = x.strides[2];
                o_sb = out.strides[0];
                o_ss = out.strides[1];
                o_sh = out.strides[2];
            },
        },
        else => unreachable,
    }
    if (x_sb < 0 or x_sh < 0 or x_ss < 0 or o_sb < 0 or o_sh < 0 or o_ss < 0) return Error.InvalidShape;
    if (cfg.dims > D or (cfg.dims & 1) != 0) return Error.InvalidShape;

    const pos_sb: u64 = if (positions.ndim == 1) blk: {
        if (positions.shape[0] != @as(i32, @intCast(S))) return Error.InvalidShape;
        break :blk 0;
    } else if (positions.ndim == 2) blk: {
        if (positions.shape[0] != @as(i32, @intCast(B)) or positions.shape[1] != @as(i32, @intCast(S))) return Error.InvalidShape;
        break :blk @intCast(S);
    } else return Error.InvalidShape;

    if (B == 0 or H == 0 or S == 0 or D == 0) return;
    const total_bh = std.math.mul(u32, B, H) catch return Error.InvalidShape;
    const total_work: u32 = (cfg.dims >> 1) + (D - cfg.dims);
    if (total_work == 0) return;

    const inv_freq_scale: f32 = if (cfg.dims > 0)
        @floatCast(-2.0 * std.math.log2(@as(f64, cfg.base)) / @as(f64, @floatFromInt(cfg.dims)))
    else
        0.0;
    const params: QsRopePositionsParams = .{
        .B = B,
        .H = H,
        .S = S,
        .D = D,
        .dims = cfg.dims,
        .traditional = if (cfg.traditional) 1 else 0,
        .scale = cfg.scale,
        .inv_freq_scale = inv_freq_scale,
        .x_sb = @intCast(x_sb),
        .x_sh = @intCast(x_sh),
        .x_ss = @intCast(x_ss),
        .o_sb = @intCast(o_sb),
        .o_sh = @intCast(o_sh),
        .o_ss = @intCast(o_ss),
        .pos_sb = pos_sb,
    };
    const fn_name: [:0]const u8 = switch (x.dtype) {
        .bfloat16 => "qs_llm_rope_positions_bf16",
        .float32 => "qs_llm_rope_positions_f32",
        else => unreachable,
    };
    const pso = try getLlmPso(dev, cache, fn_name);
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(positions, 1);
    try enc.setTensor(out, 2);
    try enc.setValue(QsRopePositionsParams, &params, 3);
    const tg_x: u32 = @min(total_work, 64);
    const tg_y: u32 = @min(S, 256 / tg_x);
    try enc.dispatchThreads(.{ total_work, S, total_bh }, .{ tg_x, tg_y, 1 });
}

pub const DenseAttnConfig = struct {
    scale: f32,
    is_causal: bool = true,
    causal_offset: u32 = 0,
    window_size: u32 = 0,
    softcap: f32 = 0.0,
};

const QsDenseAttnParams = extern struct {
    B: u32,
    HQ: u32,
    HKV: u32,
    SQ: u32,
    SK: u32,
    D: u32,
    causal_offset: u32,
    is_causal: u32,
    window_size: u32,
    scale: f32,
    softcap: f32,
    _pad: u32 = 0,
    k_sb: u64,
    k_sh: u64,
    k_ss: u64,
    v_sb: u64,
    v_sh: u64,
    v_ss: u64,
};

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
    if (q.dtype != .bfloat16 or k.dtype != .bfloat16 or v.dtype != .bfloat16 or out.dtype != .bfloat16) {
        return Error.InvalidDType;
    }
    if (!std.math.isFinite(cfg.scale) or !std.math.isFinite(cfg.softcap) or cfg.softcap < 0.0) return Error.InvalidShape;
    if (q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or out.ndim != 4) return Error.InvalidShape;
    if (!q.isRowContiguous() or !out.isRowContiguous()) return Error.InvalidShape;
    if (k.strides[3] != 1 or v.strides[3] != 1) return Error.InvalidShape;
    if (k.strides[0] < 0 or k.strides[1] < 0 or k.strides[2] < 0) return Error.InvalidShape;
    if (v.strides[0] < 0 or v.strides[1] < 0 or v.strides[2] < 0) return Error.InvalidShape;
    if (!std.mem.eql(i32, q.shapeSlice(), out.shapeSlice()) or !std.mem.eql(i32, k.shapeSlice(), v.shapeSlice())) {
        return Error.InvalidShape;
    }
    const B: u32 = std.math.cast(u32, q.shape[0]) orelse return Error.InvalidShape;
    const HQ: u32 = std.math.cast(u32, q.shape[1]) orelse return Error.InvalidShape;
    const SQ: u32 = std.math.cast(u32, q.shape[2]) orelse return Error.InvalidShape;
    const D: u32 = std.math.cast(u32, q.shape[3]) orelse return Error.InvalidShape;
    const HKV: u32 = std.math.cast(u32, k.shape[1]) orelse return Error.InvalidShape;
    const SK: u32 = std.math.cast(u32, k.shape[2]) orelse return Error.InvalidShape;
    if (k.shape[0] != q.shape[0] or k.shape[3] != q.shape[3]) return Error.InvalidShape;
    if (D == 0 or D > 256 or HQ == 0 or HKV == 0 or (HQ % HKV) != 0) return Error.InvalidShape;
    if (!cfg.is_causal and cfg.window_size > 0 and SQ > 1) return Error.InvalidShape;
    if (B == 0 or SQ == 0 or SK == 0) return;

    const params: QsDenseAttnParams = .{
        .B = B,
        .HQ = HQ,
        .HKV = HKV,
        .SQ = SQ,
        .SK = SK,
        .D = D,
        .causal_offset = cfg.causal_offset,
        .is_causal = if (cfg.is_causal) 1 else 0,
        .window_size = cfg.window_size,
        .scale = cfg.scale,
        .softcap = cfg.softcap,
        .k_sb = @intCast(k.strides[0]),
        .k_sh = @intCast(k.strides[1]),
        .k_ss = @intCast(k.strides[2]),
        .v_sb = @intCast(v.strides[0]),
        .v_sh = @intCast(v.strides[1]),
        .v_ss = @intCast(v.strides[2]),
    };
    const pso = try getLlmPso(dev, cache, "qs_llm_dense_gqa_attn_bf16");
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(q, 0);
    try enc.setTensorReadOnly(k, 1);
    try enc.setTensorReadOnly(v, 2);
    try enc.setTensor(out, 3);
    try enc.setValue(QsDenseAttnParams, &params, 4);
    try enc.dispatchThreadgroups(.{ SQ, HQ, B }, .{ 32, 1, 1 });
}
