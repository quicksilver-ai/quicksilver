// SPDX-License-Identifier: Apache-2.0
//! Layer 1 explicit fusion contracts & Layer 2 step-recording fusion matcher for `qs.llm`.
//!
//! Design invariants:
//! - Zero heap allocations on the step-recording path.
//! - Zero compilation on the token path: every fused dispatch targets prebuilt / cached pipelines
//!   through `qs.PipelineCache`.
//! - Fail-closed matching: illegal hook/slot combinations produce an explicit `FusionDiagnostic`
//!   naming the rule, slot, and mismatch reason rather than silently dispatching wrong math.
//! - Exact accounting: `FusionStats` tracks `launches_before`, `launches_after`,
//!   `global_bytes_saved`, `fusions_applied`, and `fusions_refused`.

const std = @import("std");
const qs = @import("root.zig");
const llm = @import("llm.zig");
const Tensor = qs.Tensor;

pub const FusionRuleId = enum {
    add_rms_norm_residual,
    linear_rms_pre_op,
    linear_residual_post_op,
    linear_gated_post_op,
    map_elemwise_chain,
};

pub const FusionSlot = enum {
    input_hook,
    output_hook,
    map_chain,
    step_peephole,
};

pub const FusionRefusalReason = enum {
    unsupported_backend,
    unsupported_math_order,
    unsupported_dtype,
    unsupported_weight_format,
    unsupported_shape,
    missing_weight,
    aliasing_tensors,
    invalid_parameter,
    empty_chain,
    no_prebuilt_kernel,
};

/// Explicit diagnostic returned when a fusion request does not match a prebuilt kernel contract.
pub const FusionDiagnostic = struct {
    rule: FusionRuleId,
    slot: FusionSlot,
    reason: FusionRefusalReason,
    detail: []const u8,
};

/// Caller policy when a requested Layer 1 fusion does not match a prebuilt kernel contract.
pub const FusionPolicy = enum {
    /// Fail closed with `error.UnsupportedOperation` and record `last_refusal`.
    require_fused,
    /// Record `last_refusal` and execute the exact unfused sequence instead.
    allow_unfused_fallback,
};

pub const FusionMatch = union(enum) {
    matched: struct {
        rule: FusionRuleId,
        kernel_id: []const u8,
        launches_before: u32,
        launches_after: u32,
        global_bytes_saved: u64,
    },
    refused: FusionDiagnostic,
};

pub const FusionStats = struct {
    launches_before: u32,
    launches_after: u32,
    global_bytes_saved: u64,
    fusions_applied: u32,
    fusions_refused: u32,
    last_refusal: ?FusionDiagnostic,

    pub const empty: FusionStats = .{
        .launches_before = 0,
        .launches_after = 0,
        .global_bytes_saved = 0,
        .fusions_applied = 0,
        .fusions_refused = 0,
        .last_refusal = null,
    };

    pub fn recordUnfused(self: *FusionStats, launches: u32) void {
        self.launches_before += launches;
        self.launches_after += launches;
    }

    pub fn recordFused(self: *FusionStats, launches_before: u32, launches_after: u32, bytes_saved: u64) void {
        self.launches_before += launches_before;
        self.launches_after += launches_after;
        self.global_bytes_saved += bytes_saved;
        self.fusions_applied += 1;
    }

    pub fn recordRefusal(self: *FusionStats, diag: FusionDiagnostic) void {
        self.fusions_refused += 1;
        self.last_refusal = diag;
    }
};

pub const LinearPreOp = union(enum) {
    none,
    rms_norm: struct {
        weight: ?Tensor,
        eps: f32,
    },
};

pub const LinearPostOp = union(enum) {
    none,
    residual_add: Tensor,
    gated: llm.Activation,
};

pub const LinearFusionOpts = struct {
    pre_op: LinearPreOp,
    post_op: LinearPostOp,
    policy: FusionPolicy,
};

pub const MapOp = union(enum) {
    add: Tensor,
    mul: Tensor,
    silu_mul: Tensor,
    rms_norm: struct {
        weight: Tensor,
        eps: f32,
    },
    gated: llm.Activation,
};

pub fn tensorIdenticalView(a: Tensor, b: Tensor) bool {
    if (a.mtl_buf == null or a.mtl_buf != b.mtl_buf) return false;
    if (a.byte_offset != b.byte_offset) return false;
    if (a.dtype != b.dtype or a.ndim != b.ndim) return false;
    return std.mem.eql(i32, a.shapeSlice(), b.shapeSlice());
}

pub fn rangesOverlap(a: Tensor, b: Tensor) bool {
    if (a.mtl_buf == null or a.mtl_buf != b.mtl_buf) return false;
    return a.byte_offset < b.byte_offset +| b.nbytes() and b.byte_offset < a.byte_offset +| a.nbytes();
}

/// Pure, zero-device contract check for `add(x, residual)` + `rmsNorm(sum, weight, eps)`
/// -> single-launch `qs_llm_rmsnorm_residual_bf16`.
///
/// Exact memory traffic saved: eliminates one full global read of the intermediate `[M, H]`
/// residual-sum buffer (`x.nbytes()`) and one kernel launch.
pub fn matchAddRmsNormResidual(
    backend: qs.BackendKind,
    order: qs.MathOrder,
    x: Tensor,
    residual: Tensor,
    weight: ?Tensor,
    eps: f32,
    slot: FusionSlot,
) FusionMatch {
    if (backend != .metal) {
        return .{ .refused = .{
            .rule = .add_rms_norm_residual,
            .slot = slot,
            .reason = .unsupported_backend,
            .detail = "fused rmsnorm_residual requires Metal backend",
        } };
    }
    if (order == .mlx) {
        return .{ .refused = .{
            .rule = .add_rms_norm_residual,
            .slot = slot,
            .reason = .unsupported_math_order,
            .detail = "fused rmsnorm_residual uses fast_lossless reduction tree; unfused path required for MathOrder.mlx",
        } };
    }
    if (!std.math.isFinite(eps) or eps < 0) {
        return .{ .refused = .{
            .rule = .add_rms_norm_residual,
            .slot = slot,
            .reason = .invalid_parameter,
            .detail = "eps must be finite and non-negative",
        } };
    }
    if (x.dtype != .bfloat16 or residual.dtype != .bfloat16) {
        return .{ .refused = .{
            .rule = .add_rms_norm_residual,
            .slot = slot,
            .reason = .unsupported_dtype,
            .detail = "fused rmsnorm_residual requires bfloat16 activations",
        } };
    }
    if (x.ndim != 2 or residual.ndim != 2 or
        x.shape[0] <= 0 or x.shape[1] <= 0 or
        !std.mem.eql(i32, x.shapeSlice(), residual.shapeSlice()))
    {
        return .{ .refused = .{
            .rule = .add_rms_norm_residual,
            .slot = slot,
            .reason = .unsupported_shape,
            .detail = "fused rmsnorm_residual requires matching 2D [M, H] tensors",
        } };
    }
    const w = weight orelse {
        return .{ .refused = .{
            .rule = .add_rms_norm_residual,
            .slot = slot,
            .reason = .missing_weight,
            .detail = "fused rmsnorm_residual requires a 1D [H] bfloat16 weight tensor",
        } };
    };
    if (w.dtype != .bfloat16) {
        return .{ .refused = .{
            .rule = .add_rms_norm_residual,
            .slot = slot,
            .reason = .unsupported_dtype,
            .detail = "fused rmsnorm_residual weight must be bfloat16",
        } };
    }
    if (w.ndim != 1 or w.shape[0] != x.shape[1]) {
        return .{ .refused = .{
            .rule = .add_rms_norm_residual,
            .slot = slot,
            .reason = .unsupported_shape,
            .detail = "fused rmsnorm_residual weight shape must be [H]",
        } };
    }
    if (!x.isRowContiguous() or !residual.isRowContiguous() or !w.isRowContiguous()) {
        return .{ .refused = .{
            .rule = .add_rms_norm_residual,
            .slot = slot,
            .reason = .unsupported_shape,
            .detail = "fused rmsnorm_residual requires contiguous tensors",
        } };
    }
    if (rangesOverlap(x, w) or rangesOverlap(residual, w)) {
        return .{ .refused = .{
            .rule = .add_rms_norm_residual,
            .slot = slot,
            .reason = .aliasing_tensors,
            .detail = "weight tensor must not alias input activations",
        } };
    }
    return .{ .matched = .{
        .rule = .add_rms_norm_residual,
        .kernel_id = "qs_llm_rmsnorm_residual_bf16",
        .launches_before = 2,
        .launches_after = 1,
        .global_bytes_saved = x.nbytes(),
    } };
}

/// Pure, zero-device contract check for Layer 1 `Step.linearFused(x, w, opts)`.
/// Fails closed when no prebuilt fused kernel matches the requested `(backend, order, weight, pre_op, post_op)`.
pub fn matchLinearFusion(
    backend: qs.BackendKind,
    order: qs.MathOrder,
    x: Tensor,
    w: llm.Weight,
    opts: LinearFusionOpts,
) FusionMatch {
    if (opts.pre_op == .none and opts.post_op == .none) {
        return .{ .matched = .{
            .rule = .linear_rms_pre_op,
            .kernel_id = "qs_quant_linear",
            .launches_before = 1,
            .launches_after = 1,
            .global_bytes_saved = 0,
        } };
    }
    if (backend != .metal) {
        return .{ .refused = .{
            .rule = if (opts.pre_op != .none) .linear_rms_pre_op else .linear_residual_post_op,
            .slot = if (opts.pre_op != .none) .input_hook else .output_hook,
            .reason = .unsupported_backend,
            .detail = "fused linear hooks require Metal backend",
        } };
    }
    if (order == .mlx) {
        return .{ .refused = .{
            .rule = if (opts.pre_op != .none) .linear_rms_pre_op else .linear_residual_post_op,
            .slot = if (opts.pre_op != .none) .input_hook else .output_hook,
            .reason = .unsupported_math_order,
            .detail = "fused linear hooks require fast_lossless math order until MLX-order G-AIR proof lands",
        } };
    }
    if (x.dtype != .bfloat16) {
        return .{ .refused = .{
            .rule = if (opts.pre_op != .none) .linear_rms_pre_op else .linear_residual_post_op,
            .slot = if (opts.pre_op != .none) .input_hook else .output_hook,
            .reason = .unsupported_dtype,
            .detail = "fused linear requires bfloat16 activations",
        } };
    }
    _ = w;
    // Prebuilt qs.llm Metal linear fusions for arbitrary bf16/q4 weights are currently served
    // by unfused Step dispatch (or Qwen4 HINT8 MatmulCore AOT graphs in packages/groups/qwen4/).
    // Fail closed with an explicit slot diagnostic so `.require_fused` refuses and
    // `.allow_unfused_fallback` runs the exact unfused sequence.
    if (opts.pre_op != .none) {
        return .{ .refused = .{
            .rule = .linear_rms_pre_op,
            .slot = .input_hook,
            .reason = .no_prebuilt_kernel,
            .detail = "no prebuilt fused rms_norm+linear kernel registered for this Weight format; use unfused fallback or Qwen4 HINT8 MatmulCore",
        } };
    }
    return .{ .refused = .{
        .rule = switch (opts.post_op) {
            .residual_add => .linear_residual_post_op,
            .gated => .linear_gated_post_op,
            .none => unreachable,
        },
        .slot = .output_hook,
        .reason = .no_prebuilt_kernel,
        .detail = "no prebuilt fused linear+post_op kernel registered for this Weight format; use unfused fallback or Qwen4 HINT8 MatmulCore",
    } };
}

/// Pure, zero-device contract check for Layer 1 `Step.map(x, chain, policy)`.
pub fn matchMapChain(
    backend: qs.BackendKind,
    order: qs.MathOrder,
    x: Tensor,
    chain: []const MapOp,
) FusionMatch {
    if (chain.len == 0) {
        return .{ .refused = .{
            .rule = .map_elemwise_chain,
            .slot = .map_chain,
            .reason = .empty_chain,
            .detail = "map chain must contain at least one operation",
        } };
    }
    if (chain.len == 2 and chain[0] == .add and chain[1] == .rms_norm) {
        return matchAddRmsNormResidual(
            backend,
            order,
            x,
            chain[0].add,
            chain[1].rms_norm.weight,
            chain[1].rms_norm.eps,
            .map_chain,
        );
    }
    if (chain.len == 1) {
        return .{ .matched = .{
            .rule = .map_elemwise_chain,
            .kernel_id = switch (chain[0]) {
                .add => "qs_elemwise_bf16_v8_add",
                .mul => "qs_elemwise_bf16_v8_mul",
                .silu_mul => "qs_elemwise_bf16_v8_silu_mul",
                .rms_norm => "qs_rms_norm_bf16",
                .gated => "qs_llm_fused_gate_up_bf16",
            },
            .launches_before = 1,
            .launches_after = 1,
            .global_bytes_saved = 0,
        } };
    }
    return .{ .refused = .{
        .rule = .map_elemwise_chain,
        .slot = .map_chain,
        .reason = .no_prebuilt_kernel,
        .detail = "no single-pass prebuilt kernel matches this multi-op map chain",
    } };
}
