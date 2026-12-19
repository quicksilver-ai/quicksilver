// SPDX-License-Identifier: Apache-2.0
//! Registry- and `DeviceProfile`-driven LLM preflight (`quicksilver.llm`).
//!
//! Replaces hardcoded backend switches in `llm.preflight()` with frozen `ext.Registry`
//! kernel-group capability lookups matched against `devmatch.MatchProfile` / `DeviceProfile`.
//! Built-in Metal and CUDA LLM kernels are declared in one static table and registered into
//! `ext.Registry` via `registerBuiltinKernels`, so custom/plugin backends (e.g. RDNA4 or
//! specialized CUDA/Metal variants) participate identically without branching on backend kind.

const std = @import("std");
const op_contract = @import("op_contract");
const qs = @import("root.zig");
const llm = @import("llm.zig");
const kg = qs.kernel_groups;
const devmatch = kg.devmatch;
const Error = qs.Error;

pub const LLM_CONTRACT_VERSION: kg.ContractVersion = .{ .major = 1, .minor = 0 };

/// Canonical kernel-group `op_id` for each `llm.Op`.
pub fn opId(op: llm.Op) []const u8 {
    return switch (op) {
        .gather => "llm.gather",
        .rms_norm => "llm.rms_norm",
        .linear => "llm.linear",
        .gated => "llm.gated",
        .add => "llm.add",
        .rope => "llm.rope",
        .attention => "llm.attention",
        .append_kv => "llm.append_kv",
        .top_k => "llm.top_k",
        .grouped_linear => "llm.grouped_linear",
        .combine => "llm.combine",
        .recurrent => "llm.recurrent",
        .cast => "llm.cast",
    };
}

pub fn dtypeBit(dt: qs.DType) u32 {
    return @as(u32, 1) << @intCast(@intFromEnum(dt));
}

pub fn mathOrderBit(order: qs.MathOrder) u8 {
    return @as(u8, 1) << @intCast(@intFromEnum(order));
}

pub fn weightFormatBit(wf: qs.ext.llm.QuantFormat) u16 {
    return @as(u16, 1) << @intCast(@intFromEnum(wf));
}

pub fn stateModeBit(sm: llm.StateMode) u8 {
    return @as(u8, 1) << @intCast(@intFromEnum(sm));
}

const DT_BF16: u32 = dtypeBit(.bfloat16);
const DT_BF16_F32: u32 = dtypeBit(.bfloat16) | dtypeBit(.float32);
const MO_ALL: u8 = mathOrderBit(.fast_lossless) | mathOrderBit(.mlx);
const MO_FAST: u8 = mathOrderBit(.fast_lossless);
const WF_NONE: u16 = 0;
const WF_METAL_LINEAR: u16 = weightFormatBit(.bf16_nt) | weightFormatBit(.bf16_nn) | weightFormatBit(.q4_g64_affine);
const SM_NONE: u8 = stateModeBit(.none);
const SM_KV: u8 = stateModeBit(.none) | stateModeBit(.contiguous_kv) | stateModeBit(.paged_kv);
const SM_RECURRENT: u8 = stateModeBit(.none) | stateModeBit(.recurrent);

const BuiltinKernelSpec = struct {
    op: llm.Op,
    backend: qs.BackendKind,
    group_name: []const u8,
    entry_name: []const u8,
    fn_name_z: [:0]const u8,
    capabilities: kg.KernelCapabilities,
};

fn metalSpec(op: llm.Op, entry_name: []const u8, fn_name_z: [:0]const u8, caps: kg.KernelCapabilities) BuiltinKernelSpec {
    return .{
        .op = op,
        .backend = .metal,
        .group_name = "builtin.llm.metal",
        .entry_name = entry_name,
        .fn_name_z = fn_name_z,
        .capabilities = caps,
    };
}

fn cudaSpec(op: llm.Op, entry_name: []const u8, fn_name_z: [:0]const u8, caps: kg.KernelCapabilities) BuiltinKernelSpec {
    return .{
        .op = op,
        .backend = .cuda,
        .group_name = "builtin.llm.cuda",
        .entry_name = entry_name,
        .fn_name_z = fn_name_z,
        .capabilities = caps,
    };
}

/// Single-source declarative capability table for built-in LLM kernels.
pub const BUILTIN_LLM_KERNELS = [_]BuiltinKernelSpec{
    // Built-in Metal LLM operations (13 ops)
    metalSpec(.gather, "metal.llm.gather", "qs_embed_take", .{
        .dtypes_mask = DT_BF16_F32,
        .math_orders_mask = MO_ALL,
        .weight_formats_mask = WF_NONE,
        .state_modes_mask = SM_NONE,
    }),
    metalSpec(.rms_norm, "metal.llm.rms_norm", "qs_rms_norm", .{
        .dtypes_mask = DT_BF16_F32,
        .math_orders_mask = MO_ALL,
        .weight_formats_mask = WF_NONE,
        .state_modes_mask = SM_NONE,
    }),
    metalSpec(.linear, "metal.llm.linear", "qs_quant_linear", .{
        .dtypes_mask = DT_BF16,
        .math_orders_mask = MO_ALL,
        .weight_formats_mask = WF_METAL_LINEAR,
        .state_modes_mask = SM_NONE,
    }),
    metalSpec(.gated, "metal.llm.gated", "qs_fused_gate_up", .{
        .dtypes_mask = DT_BF16,
        .math_orders_mask = MO_ALL,
        .weight_formats_mask = WF_NONE,
        .state_modes_mask = SM_NONE,
    }),
    metalSpec(.add, "metal.llm.add", "qs_elemwise_add", .{
        .dtypes_mask = DT_BF16,
        .math_orders_mask = MO_ALL,
        .weight_formats_mask = WF_NONE,
        .state_modes_mask = SM_NONE,
    }),
    metalSpec(.rope, "metal.llm.rope", "qs_rope", .{
        .dtypes_mask = DT_BF16_F32,
        .math_orders_mask = MO_ALL,
        .weight_formats_mask = WF_NONE,
        .state_modes_mask = SM_NONE,
    }),
    metalSpec(.attention, "metal.llm.attention", "qs_sdpa", .{
        .dtypes_mask = DT_BF16,
        .math_orders_mask = MO_ALL,
        .weight_formats_mask = WF_NONE,
        .state_modes_mask = SM_KV,
    }),
    metalSpec(.append_kv, "metal.llm.append_kv", "qs_kv_append_pair", .{
        .dtypes_mask = DT_BF16,
        .math_orders_mask = MO_ALL,
        .weight_formats_mask = WF_NONE,
        .state_modes_mask = SM_KV,
    }),
    metalSpec(.top_k, "metal.llm.top_k", "qs_moe_route_topk", .{
        .dtypes_mask = DT_BF16,
        .math_orders_mask = MO_ALL,
        .weight_formats_mask = WF_NONE,
        .state_modes_mask = SM_NONE,
    }),
    metalSpec(.grouped_linear, "metal.llm.grouped_linear", "qs_grouped_linear", .{
        .dtypes_mask = DT_BF16,
        .math_orders_mask = MO_ALL,
        .weight_formats_mask = WF_METAL_LINEAR,
        .state_modes_mask = SM_NONE,
    }),
    metalSpec(.combine, "metal.llm.combine", "qs_moe_combine", .{
        .dtypes_mask = DT_BF16,
        .math_orders_mask = MO_ALL,
        .weight_formats_mask = WF_NONE,
        .state_modes_mask = SM_NONE,
    }),
    metalSpec(.recurrent, "metal.llm.recurrent", "qs_gdn_step", .{
        .dtypes_mask = DT_BF16,
        .math_orders_mask = MO_ALL,
        .weight_formats_mask = WF_NONE,
        .state_modes_mask = SM_RECURRENT,
    }),
    metalSpec(.cast, "metal.llm.cast", "qs_cast", .{
        .dtypes_mask = DT_BF16_F32,
        .math_orders_mask = MO_ALL,
        .weight_formats_mask = WF_NONE,
        .state_modes_mask = SM_NONE,
    }),

    // Built-in CUDA LLM operations (2 ops)
    cudaSpec(.rms_norm, "cuda.llm.rms_norm", "qs_cuda_rms_norm", .{
        .dtypes_mask = DT_BF16_F32,
        .math_orders_mask = MO_FAST,
        .weight_formats_mask = WF_NONE,
        .state_modes_mask = SM_NONE,
    }),
    cudaSpec(.gated, "cuda.llm.gated", "qs_cuda_fused_gate_up", .{
        .dtypes_mask = DT_BF16,
        .math_orders_mask = MO_FAST,
        .weight_formats_mask = WF_NONE,
        .state_modes_mask = SM_NONE,
    }),
};

fn builtinBundle(spec: BuiltinKernelSpec) qs.KernelBundle {
    return .{
        .fn_name_z = spec.fn_name_z,
        .msl_source = if (spec.backend == .metal) "builtin:metal" else null,
        .cuda_source = if (spec.backend == .cuda) "builtin:cuda" else null,
        .hip_source = if (spec.backend == .hip) "builtin:hip" else null,
        .hsaco_binary = if (spec.backend == .rdna4_hsa) "builtin:rdna4" else null,
        .math_mode = .fast,
    };
}

/// Registers all built-in LLM kernel descriptors into a `.building` `ext.Registry`.
pub fn registerBuiltinKernels(reg: *qs.ext.Registry) Error!void {
    for (BUILTIN_LLM_KERNELS) |spec| {
        try reg.registerKernel(.{
            .op_id = opId(spec.op),
            .contract_version = LLM_CONTRACT_VERSION,
            .backend = spec.backend,
            .group_name = spec.group_name,
            .entry = .{
                .name = spec.entry_name,
                .target = .{ .endpoint = spec.backend.endpointName() },
            },
            .bundle = builtinBundle(spec),
            .capabilities = spec.capabilities,
        });
    }
}

fn fail(req: llm.Requirement, be: qs.BackendKind, reason: llm.PreflightReason, detail: []const u8) llm.PreflightError {
    return .{
        .layer = req.layer,
        .op = req.op,
        .reason = reason,
        .backend = be,
        .detail = detail,
    };
}

fn validateMaxShape(backend: qs.BackendKind, r: llm.Requirement) ?llm.PreflightError {
    if (r.max_shape.ndim == 0) return null;
    if (r.max_shape.ndim > qs.types.MAX_DIMS) {
        return fail(r, backend, .shape_exceeds_limit, "shape rank exceeds the maximum dimension count");
    }
    var elems: u64 = 1;
    for (r.max_shape.slice()) |d| {
        if (d <= 0) return fail(r, backend, .shape_exceeds_limit, "shape dimensions must be positive");
        elems = std.math.mul(u64, elems, @intCast(d)) catch {
            return fail(r, backend, .shape_exceeds_limit, "shape element count overflows");
        };
        if (elems > op_contract.index_limit) {
            return fail(r, backend, .shape_exceeds_limit, "shape element count exceeds the 32-bit kernel index limit");
        }
    }
    return null;
}

/// Validate model requirements against a frozen `ext.Registry` and `devmatch.MatchProfile`.
/// Zero allocations, zero hardcoded backend switches: all backend, op, math-order, dtype,
/// weight-format, and state-mode decisions come from `devmatch`-resolved registry entries.
/// Returns `Error.NotFrozen` if `reg` is not frozen or `Error.Closed` if `reg` was shut down.
pub fn preflightWithRegistry(
    reg: *qs.ext.Registry,
    profile: *const devmatch.MatchProfile,
    backend: qs.BackendKind,
    order: qs.MathOrder,
    required: []const llm.Requirement,
) Error!?llm.PreflightError {
    // Always enforce frozen/closed lifecycle even when `required` is empty.
    const has_backend = try reg.hasMatchingBackend(profile, null, backend);
    if (required.len == 0) return null;

    if (!has_backend) {
        return fail(
            required[0],
            backend,
            .unsupported_backend,
            "no native LLM kernels match this backend and device profile in the frozen registry",
        );
    }

    const order_bit = mathOrderBit(order);
    for (required) |r| {
        const probe = (try reg.probeKernel(profile, null, .{
            .op_id = opId(r.op),
            .min_contract = LLM_CONTRACT_VERSION,
            .backend = backend,
        })) orelse {
            return fail(
                r,
                backend,
                .unsupported_op,
                "no matching kernel is registered for this operation on this backend and device profile",
            );
        };

        const caps = probe.capabilities;
        if (caps.math_orders_mask != 0 and (caps.math_orders_mask & order_bit) == 0) {
            return fail(r, backend, .unsupported_math_order, "resolved kernel does not support the requested math order");
        }
        if (caps.dtypes_mask != 0 and (caps.dtypes_mask & dtypeBit(r.dtype)) == 0) {
            return fail(r, backend, .unsupported_dtype, "resolved kernel does not support the requested activation dtype");
        }
        if (r.weight_format) |wf| {
            if ((caps.weight_formats_mask & weightFormatBit(wf)) == 0) {
                return fail(r, backend, .unsupported_weight_format, "resolved kernel does not support the requested weight format");
            }
        }
        const effective_state_mask: u8 = if (caps.state_modes_mask == 0) SM_NONE else caps.state_modes_mask;
        if ((effective_state_mask & stateModeBit(r.state_mode)) == 0) {
            return fail(r, backend, .unsupported_state_mode, "resolved kernel does not support the requested state mode");
        }
        if (validateMaxShape(backend, r)) |shape_err| return shape_err;
    }
    return null;
}

/// Convenience overload accepting a full `devmatch.DeviceProfile`.
pub fn preflightWithDeviceProfile(
    reg: *qs.ext.Registry,
    profile: *const devmatch.DeviceProfile,
    backend: qs.BackendKind,
    order: qs.MathOrder,
    required: []const llm.Requirement,
) Error!?llm.PreflightError {
    const match_profile = devmatch.MatchProfile.fromDeviceProfile(profile);
    return preflightWithRegistry(reg, &match_profile, backend, order, required);
}

// ── Lazily-Initialized Frozen Built-in Registry for `llm.preflight()` ────────

var g_builtin_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_builtin_reg: std.atomic.Value(?*qs.ext.Registry) = .init(null);

fn builtinRegistry() Error!*qs.ext.Registry {
    if (g_builtin_reg.load(.acquire)) |reg| return reg;

    _ = std.c.pthread_mutex_lock(&g_builtin_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_builtin_mu);

    if (g_builtin_reg.load(.acquire)) |reg| return reg;

    const reg = qs.ext.Registry.create(std.heap.c_allocator) catch return Error.OutOfMemory;
    errdefer reg.deinit();
    try registerBuiltinKernels(reg);
    try reg.freeze();
    g_builtin_reg.store(reg, .release);
    return reg;
}

/// Drives `llm.preflight(backend, order, required)` from the frozen built-in registry
/// and a canonical `MatchProfile` for `backend.endpointName()`.
pub fn preflightBuiltin(
    backend: qs.BackendKind,
    order: qs.MathOrder,
    required: []const llm.Requirement,
) ?llm.PreflightError {
    if (required.len == 0) return null;
    const reg = builtinRegistry() catch {
        return fail(required[0], backend, .unsupported_backend, "builtin kernel registry unavailable");
    };
    const profile: devmatch.MatchProfile = .{
        .endpoint = backend.endpointName(),
    };
    return preflightWithRegistry(reg, &profile, backend, order, required) catch {
        return fail(required[0], backend, .unsupported_backend, "builtin kernel registry unavailable");
    };
}
