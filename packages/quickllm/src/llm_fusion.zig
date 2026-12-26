// SPDX-License-Identifier: Apache-2.0
//! Single-owner fusion contract matcher and accounting for `llm.Step`.
//!
//! Design invariants:
//! - Zero heap allocations and zero shader compilation on the step-recording path.
//! - Single fusability owner: all tensor rank, dtype, layout, extent, and overlap checks
//!   delegate to `op_contract.validate(&quickgroup_llm_host.llm.rms_norm_residual_contract, ...)`.
//! - Fail-closed matching: unmatched multi-op chains return an explicit `FusionDiagnostic`
//!   with zero silent runtime fallback.
//! - Exact launch accounting: `FusionStats` records `launches_before`, `launches_after`,
//!   `fusions_applied`, `fusions_refused`, and `last_refusal`.

const std = @import("std");
const qs = @import("quicksilver");
const llm = @import("llm.zig");
const op_contract = qs.op_contract;
const fused = @import("quickgroup_llm_host").llm;
const Tensor = qs.Tensor;

pub const FusionRuleId = enum {
    add_rms_norm_residual,
    map_elemwise_chain,
    linear_kgdag,
};

pub const FusionSlot = enum {
    map_chain,
    step_peephole,
    linear_options,
};

pub const FusionRefusalReason = enum {
    unsupported_backend,
    unsupported_math_order,
    unsupported_dtype,
    unsupported_shape,
    aliasing_tensors,
    invalid_parameter,
    empty_chain,
    no_prebuilt_kernel,
};

/// Explicit diagnostic recorded when a fusion candidate does not match a prebuilt kernel contract.
pub const FusionDiagnostic = struct {
    rule: FusionRuleId,
    slot: FusionSlot,
    reason: FusionRefusalReason,
    detail: []const u8,
};

/// Observational launch and fusion accounting for a `llm.Step`.
pub const FusionStats = struct {
    launches_before: u32,
    launches_after: u32,
    fusions_applied: u32,
    fusions_refused: u32,
    last_refusal: ?FusionDiagnostic,

    pub const empty: FusionStats = .{
        .launches_before = 0,
        .launches_after = 0,
        .fusions_applied = 0,
        .fusions_refused = 0,
        .last_refusal = null,
    };

    pub fn recordUnfused(self: *FusionStats, launches: u32) void {
        self.launches_before += launches;
        self.launches_after += launches;
    }

    pub fn recordFused(self: *FusionStats, launches_before: u32, launches_after: u32) void {
        self.launches_before += launches_before;
        self.launches_after += launches_after;
        self.fusions_applied += 1;
    }

    pub fn recordRefusal(self: *FusionStats, diag: FusionDiagnostic) void {
        self.fusions_refused += 1;
        self.last_refusal = diag;
    }
};

pub const MapOp = union(enum) {
    add: Tensor,
    mul: Tensor,
    silu_mul: Tensor,
    rms_norm: struct {
        weight: ?Tensor,
        eps: f32,
    },
    gated: llm.Activation,
};

pub const FusionMatch = union(enum) {
    matched: struct {
        rule: FusionRuleId,
        kernel_id: []const u8,
        launches_before: u32,
        launches_after: u32,
    },
    refused: FusionDiagnostic,
};

pub const MapPlan = union(enum) {
    single: MapOp,
    fused_add_rms_norm: struct {
        residual: Tensor,
        weight: ?Tensor,
        eps: f32,
    },
    refused: FusionDiagnostic,
};

/// Single owner for deciding whether `Step.add` may defer encoding into the peephole slot.
/// Checks only the backend, math order, and BF16 dtype preconditions; full contract validation
/// happens through `matchAddRmsNormResidual` if a matching `rmsNorm` immediately follows.
pub fn canDeferAdd(
    backend: qs.BackendKind,
    order: qs.MathOrder,
    a: Tensor,
    b: Tensor,
) bool {
    if (backend != .metal) return false;
    if (order == .mlx) return false;
    return a.dtype == .bfloat16 and b.dtype == .bfloat16;
}

/// True iff `a` and `b` denote the exact same backing buffer, offset, dtype, rank, shape, and strides.
pub fn isSameView(a: Tensor, b: Tensor) bool {
    return op_contract.isExactSameView(a.facts(), b.facts());
}

/// Single owner for deciding whether `add(x, residual)` + `rmsNorm(x_out, weight, eps)` can
/// dispatch the prebuilt `qs_llm_rmsnorm_residual_bf16` kernel with 0-ULP bit-exact parity.
///
/// Delegates all tensor layout, dtype, rank, extent, and overlap checks to
/// `op_contract.validate(&quickgroup_llm_host.llm.rms_norm_residual_contract, ...)`.
pub fn matchAddRmsNormResidual(
    backend: qs.BackendKind,
    order: qs.MathOrder,
    x: Tensor,
    residual: Tensor,
    weight: ?Tensor,
    x_out: Tensor,
    normed: Tensor,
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
    if (x.ndim != residual.ndim or !std.mem.eql(i32, x.shapeSlice(), residual.shapeSlice())) {
        return .{ .refused = .{
            .rule = .add_rms_norm_residual,
            .slot = slot,
            .reason = .unsupported_shape,
            .detail = "fused rmsnorm_residual requires matching x and residual shapes",
        } };
    }
    if (weight) |w| {
        if (w.ndim != 1 or x.ndim == 0 or w.shape[0] != x.shape[x.ndim - 1]) {
            return .{ .refused = .{
                .rule = .add_rms_norm_residual,
                .slot = slot,
                .reason = .unsupported_shape,
                .detail = "fused rmsnorm_residual weight shape must be [H]",
            } };
        }
    }

    const facts: op_contract.Facts(fused.RmsNormResidualArg) = .init(.{
        .x = x.facts(),
        .residual = residual.facts(),
        .weight = if (weight) |w| w.facts() else null,
        .x_out = x_out.facts(),
        .normed = normed.facts(),
    });
    _ = op_contract.validate(&fused.rms_norm_residual_contract, .metal, &facts, {}) catch |err| {
        const reason: FusionRefusalReason = switch (err) {
            error.InvalidDType => .unsupported_dtype,
            error.InvalidShape, error.ElementLimitExceeded => classifyContractShapeOrAlias(x, residual, weight, x_out, normed),
        };
        return .{ .refused = .{
            .rule = .add_rms_norm_residual,
            .slot = slot,
            .reason = reason,
            .detail = switch (reason) {
                .aliasing_tensors => "fused rmsnorm_residual operands have disallowed buffer overlap",
                .unsupported_dtype => "fused rmsnorm_residual requires bfloat16 operands",
                else => "fused rmsnorm_residual contract shape or layout mismatch",
            },
        } };
    };

    return .{ .matched = .{
        .rule = .add_rms_norm_residual,
        .kernel_id = fused.rms_norm_residual_contract.kernels.get(.metal)[0],
        .launches_before = 2,
        .launches_after = 1,
    } };
}

fn classifyContractShapeOrAlias(
    x: Tensor,
    residual: Tensor,
    weight: ?Tensor,
    x_out: Tensor,
    normed: Tensor,
) FusionRefusalReason {
    const xf = x.facts();
    const rf = residual.facts();
    const xof = x_out.facts();
    const nf = normed.facts();
    if ((op_contract.overlaps(rf, xof) catch false) or
        (op_contract.overlaps(xf, nf) catch false) or
        (op_contract.overlaps(rf, nf) catch false) or
        (op_contract.overlaps(xof, nf) catch false))
    {
        return .aliasing_tensors;
    }
    if (weight) |w| {
        const wf = w.facts();
        if ((op_contract.overlaps(wf, xof) catch false) or
            (op_contract.overlaps(wf, nf) catch false))
        {
            return .aliasing_tensors;
        }
    }
    if ((op_contract.overlaps(xf, xof) catch false) and !op_contract.isExactSameView(xf, xof)) {
        return .aliasing_tensors;
    }
    return .unsupported_shape;
}

/// Single owner for planning `Step.map(x, chain)`.
/// Never returns a mixed refuse+fuse plan: every multi-op chain either maps to one
/// prebuilt fused kernel or fails closed with a diagnostic.
pub fn planMapChain(chain: []const MapOp) MapPlan {
    if (chain.len == 0) {
        return .{ .refused = .{
            .rule = .map_elemwise_chain,
            .slot = .map_chain,
            .reason = .empty_chain,
            .detail = "map chain must contain at least one operation",
        } };
    }
    if (chain.len == 1) {
        return .{ .single = chain[0] };
    }
    if (chain.len == 2 and chain[0] == .add and chain[1] == .rms_norm) {
        return .{ .fused_add_rms_norm = .{
            .residual = chain[0].add,
            .weight = chain[1].rms_norm.weight,
            .eps = chain[1].rms_norm.eps,
        } };
    }
    return .{ .refused = .{
        .rule = .map_elemwise_chain,
        .slot = .map_chain,
        .reason = .no_prebuilt_kernel,
        .detail = "no single-pass prebuilt kernel matches this multi-op map chain",
    } };
}
