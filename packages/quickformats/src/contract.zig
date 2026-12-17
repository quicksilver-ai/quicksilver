//! Backend-neutral decode contract and execution-plan resolution for `quickformats` (`#181`).
//!
//! Aligns with `#111` (`qs.llm`) `resolveExecutionPlan` and the three-backend model
//! (Metal, CUDA, RDNA via HIP/ROCm and RDNA4 HSA; Vulkan excluded / on hold).

const std = @import("std");
const desc_mod = @import("descriptor.zig");

pub const WeightDescriptor = desc_mod.WeightDescriptor;
pub const Diagnostic = desc_mod.Diagnostic;
pub const FormatId = desc_mod.FormatId;
pub const Int8Policy = desc_mod.Int8Policy;

pub const BackendKind = enum {
    cpu,
    metal,
    cuda,
    rdna_hip,
    rdna4_hsa,
};

pub const OpKind = enum {
    linear,
    grouped_linear,
    gather,
};

pub const MathOrder = enum {
    fast_lossless,
    mlx,
};

pub const OutputPolicy = enum {
    /// Prefer direct packed execution when supported by the backend, else decode to BF16.
    prefer_direct_packed,
    /// Require BF16 logical decode (conversion, inspection, or BF16 fallback).
    require_bf16,
    /// Require symmetric scaled INT8 (zero-copy passthrough if exact match, else decode).
    require_int8_sym,
    /// Prefer direct packed execution; if unavailable, fall back to symmetric INT8 when permitted, else BF16.
    prefer_direct_or_int8,
};

pub const MathPolicy = struct {
    math_order: MathOrder = .fast_lossless,
    output_policy: OutputPolicy = .prefer_direct_packed,
    int8_policy: Int8Policy = .{},
};

pub const DecodeForm = enum {
    row,
    tile,
    expert_batch,
};

pub const DirectKernelKind = enum {
    dense,
    affine_q2_q4_q8,
    scaled_int8_sym,
    external_fused,
};

pub const DecodePlan = struct {
    target: enum { bf16, int8_sym },
    form: DecodeForm,
    group_size: u32 = 0,
    zero_copy_passthrough: bool = false,
};

/// Four-variant execution plan locked between `#181` (`quickformats`) and `#111` (`qs.llm`).
pub const ExecutionPlan = union(enum) {
    direct_packed: DirectKernelKind,
    decoded_bf16: DecodePlan,
    decoded_int8: DecodePlan,
    unsupported: Diagnostic,
};

/// Backend capability declaration passed to `resolveExecutionPlan`.
pub const CapabilitySet = struct {
    supports_dense_bf16: bool = true,
    supports_dense_f16: bool = true,
    supports_dense_f32: bool = true,
    supports_affine_q2_g64: bool = false,
    supports_affine_q4_g64: bool = false,
    supports_affine_q4_g128: bool = false,
    supports_affine_q8_g64: bool = false,
    supports_scaled_int8_sym: bool = false,
    supports_math_order_mlx: bool = false,
    supports_external_fused: bool = false,
    supports_decode_bf16: bool = true,
    supports_decode_int8: bool = true,

    pub fn forBackend(backend: BackendKind) CapabilitySet {
        return switch (backend) {
            .cpu => .{
                .supports_dense_bf16 = true,
                .supports_dense_f16 = true,
                .supports_dense_f32 = true,
                .supports_math_order_mlx = true,
                .supports_decode_bf16 = true,
                .supports_decode_int8 = true,
            },
            .metal => .{
                .supports_dense_bf16 = true,
                .supports_dense_f16 = true,
                .supports_dense_f32 = true,
                .supports_affine_q2_g64 = true,
                .supports_affine_q4_g64 = true,
                .supports_affine_q8_g64 = false,
                .supports_scaled_int8_sym = false,
                .supports_math_order_mlx = true,
                .supports_decode_bf16 = true,
                .supports_decode_int8 = true,
            },
            .cuda => .{
                .supports_dense_bf16 = true,
                .supports_dense_f16 = false,
                .supports_dense_f32 = true,
                .supports_math_order_mlx = true,
                .supports_decode_bf16 = false,
                .supports_decode_int8 = false,
            },
            .rdna_hip, .rdna4_hsa => .{
                .supports_dense_bf16 = false,
                .supports_dense_f16 = false,
                .supports_dense_f32 = false,
                .supports_math_order_mlx = false,
                .supports_decode_bf16 = false,
                .supports_decode_int8 = false,
            },
        };
    }
};

/// Validate symmetric INT8 group size against the locked `#181` <-> `#111` contract:
/// `0` (per-row `[N]`) or `G in {32, 64, 128, 256}` (per-group `[N, ceil(K/G)]`, arbitrary `K >= 1`).
pub fn isValidInt8GroupSize(group_size: u32) bool {
    return group_size == 0 or group_size == 32 or group_size == 64 or group_size == 128 or group_size == 256;
}

/// Number of `f32` scale elements per logical row of width `k` (`k >= 1`).
pub fn int8ScalesPerRow(k: usize, group_size: u32) !usize {
    if (k == 0) return error.InvalidShape;
    if (group_size == 0) return 1;
    const g: usize = group_size;
    return (k - 1) / g + 1;
}

fn defaultDecodeForm(op: OpKind) DecodeForm {
    return switch (op) {
        .grouped_linear => .expert_batch,
        .linear => .tile,
        .gather => .row,
    };
}

fn canDirectPackedDense(fmt: FormatId, caps: CapabilitySet) bool {
    return switch (fmt) {
        .bf16 => caps.supports_dense_bf16,
        .fp16 => caps.supports_dense_f16,
        .f32 => caps.supports_dense_f32,
        else => false,
    };
}

fn canDirectPackedAffine(desc: WeightDescriptor, caps: CapabilitySet) bool {
    if (desc.encoding.transform != .none) return false;
    if (desc.encoding.storage_layout != .split_companion) return false;
    return switch (desc.encoding.format) {
        .mlx_q2_g64 => caps.supports_affine_q2_g64 and desc.encoding.group_size == 64,
        .mlx_q4_g64 => (caps.supports_affine_q4_g64 and desc.encoding.group_size == 64) or
            (caps.supports_affine_q4_g128 and desc.encoding.group_size == 128),
        .mlx_q8_g64 => caps.supports_affine_q8_g64 and desc.encoding.group_size == 64,
        else => false,
    };
}

/// Resolve how a validated `WeightDescriptor` should execute on `backend` for `op` under `math_policy`.
pub fn resolveExecutionPlan(
    desc: WeightDescriptor,
    backend: BackendKind,
    op: OpKind,
    math_policy: MathPolicy,
    caps: CapabilitySet,
) ExecutionPlan {
    _ = backend;
    if (desc.validate()) |diag| return .{ .unsupported = diag };

    if (math_policy.math_order == .mlx and !caps.supports_math_order_mlx) {
        return .{ .unsupported = .{
            .tensor_name = desc.name,
            .field = "math_policy.math_order",
            .reason = "backend does not support MLX math_order",
        } };
    }

    if ((math_policy.output_policy == .require_int8_sym or math_policy.output_policy == .prefer_direct_or_int8) and
        !isValidInt8GroupSize(math_policy.int8_policy.group_size))
    {
        return .{ .unsupported = .{
            .tensor_name = desc.name,
            .field = "math_policy.int8_policy.group_size",
            .reason = "INT8 group_size must be 0 (per-row) or one of {32, 64, 128, 256}",
        } };
    }

    const form = defaultDecodeForm(op);
    const exact_int8 = desc.isExactInt8Match(math_policy.int8_policy);

    switch (math_policy.output_policy) {
        .require_bf16 => {
            if (desc.encoding.format == .bf16 and desc.encoding.transform == .none and caps.supports_dense_bf16) {
                return .{ .direct_packed = .dense };
            }
            if (caps.supports_decode_bf16) {
                return .{ .decoded_bf16 = .{ .target = .bf16, .form = form } };
            }
            return .{ .unsupported = .{
                .tensor_name = desc.name,
                .field = "backend.decode_bf16",
                .reason = "backend has no BF16 decoder for this encoding",
            } };
        },
        .require_int8_sym => {
            if (exact_int8) {
                if (caps.supports_scaled_int8_sym) {
                    return .{ .direct_packed = .scaled_int8_sym };
                }
                return .{ .decoded_int8 = .{
                    .target = .int8_sym,
                    .form = form,
                    .group_size = math_policy.int8_policy.group_size,
                    .zero_copy_passthrough = true,
                } };
            }
            if (desc.encoding.precision_sensitive and !math_policy.int8_policy.allow_precision_sensitive) {
                return .{ .unsupported = .{
                    .tensor_name = desc.name,
                    .field = "encoding.precision_sensitive",
                    .reason = "refusing to requantize precision-sensitive tensor to INT8",
                } };
            }
            if (caps.supports_decode_int8) {
                return .{ .decoded_int8 = .{
                    .target = .int8_sym,
                    .form = form,
                    .group_size = math_policy.int8_policy.group_size,
                    .zero_copy_passthrough = false,
                } };
            }
            return .{ .unsupported = .{
                .tensor_name = desc.name,
                .field = "backend.decode_int8",
                .reason = "backend has no symmetric INT8 decoder for this encoding",
            } };
        },
        .prefer_direct_packed, .prefer_direct_or_int8 => {
            // 1. Dense direct path (unrotated float weights).
            if (desc.encoding.transform == .none and canDirectPackedDense(desc.encoding.format, caps)) {
                return .{ .direct_packed = .dense };
            }
            // 2. Generic core affine direct path.
            if (canDirectPackedAffine(desc, caps)) {
                return .{ .direct_packed = .affine_q2_q4_q8 };
            }
            // 3. Exact unrotated symmetric INT8 direct path (never matches rotated INT8 like HINT8!).
            if (desc.encoding.format == .int8_sym and desc.encoding.transform == .none and
                desc.encoding.scale_contract.symmetric and desc.encoding.scale_contract.dtype == .f32 and
                caps.supports_scaled_int8_sym)
            {
                return .{ .direct_packed = .scaled_int8_sym };
            }
            // 4. External fused-kernel library override (e.g. turbonax / turboexl3 when registered).
            if (caps.supports_external_fused) {
                return .{ .direct_packed = .external_fused };
            }
            // 5. Fallback to quickformats decode: INT8 if requested and allowed, else BF16.
            if (math_policy.output_policy == .prefer_direct_or_int8) {
                if (exact_int8) {
                    return .{ .decoded_int8 = .{
                        .target = .int8_sym,
                        .form = form,
                        .group_size = math_policy.int8_policy.group_size,
                        .zero_copy_passthrough = true,
                    } };
                }
                if ((!desc.encoding.precision_sensitive or math_policy.int8_policy.allow_precision_sensitive) and caps.supports_decode_int8) {
                    return .{ .decoded_int8 = .{
                        .target = .int8_sym,
                        .form = form,
                        .group_size = math_policy.int8_policy.group_size,
                        .zero_copy_passthrough = false,
                    } };
                }
            }
            if (caps.supports_decode_bf16) {
                return .{ .decoded_bf16 = .{ .target = .bf16, .form = form } };
            }
            return .{ .unsupported = .{
                .tensor_name = desc.name,
                .field = "encoding.format",
                .reason = "no direct kernel or backend decoder available for this encoding",
            } };
        },
    }
}
