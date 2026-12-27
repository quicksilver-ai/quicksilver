// SPDX-License-Identifier: Apache-2.0
//! Registry- and `DeviceProfile`-driven LLM preflight (`quickllm.llm`).
//!
//! Replaces hardcoded backend switches in `llm.preflight()` with frozen `ext.Registry`
//! kernel-group capability lookups matched against `devmatch.MatchProfile` / `DeviceProfile`.
//! Built-in Metal and CUDA LLM capability records are declared in one static table and
//! registered into `ext.Registry` via `registerBuiltinKernels` with `.kind = .capability_only`,
//! so `resolveDispatchTable()` never picks them as dispatchable kernels and custom/plugin
//! backends (e.g. RDNA4 or specialized CUDA/Metal variants) participate identically.

const std = @import("std");
const op_contract = @import("op_contract");
const qs = @import("quicksilver");
const llm = @import("llm.zig");
const llm_linear = @import("llm_linear.zig");
const fused = @import("quickgroup_llm_host").llm;
const kg = qs.kernel_groups;
const devmatch = kg.devmatch;
const Error = qs.Error;

pub const LLM_CONTRACT_VERSION: kg.ContractVersion = .{ .major = 1, .minor = 0 };

comptime {
    if (std.enums.values(qs.MathOrder).len > 8) {
        @compileError("MathOrder exceeds u8 capability bitmask width");
    }
    if (std.enums.values(fused.QuantFormat).len > 16) {
        @compileError("QuantFormat exceeds u16 capability bitmask width");
    }
    if (std.enums.values(llm.StateMode).len > 8) {
        @compileError("StateMode exceeds u8 capability bitmask width");
    }
}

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

pub fn mathOrderBit(order: qs.MathOrder) u8 {
    return @as(u8, 1) << @intCast(@backingInt(order));
}

pub fn weightFormatBit(wf: fused.QuantFormat) u16 {
    return @as(u16, 1) << @intCast(@backingInt(wf));
}

pub fn stateModeBit(sm: llm.StateMode) u8 {
    return @as(u8, 1) << @intCast(@backingInt(sm));
}

const DT_BF16: op_contract.DTypeSet = op_contract.DTypeSet.only(.bfloat16);
const DT_BF16_F32: op_contract.DTypeSet = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 });
const MO_ALL: u8 = mathOrderBit(.fast_lossless) | mathOrderBit(.mlx);
const MO_FAST: u8 = mathOrderBit(.fast_lossless);
const WF_NONE: u16 = 0;
const WF_METAL_LINEAR: u16 = weightFormatBit(.bf16_nt) | weightFormatBit(.bf16_nn) | weightFormatBit(.q4_g64_affine);
const SM_NONE: u8 = stateModeBit(.none);
// #225 Lane A: Ledger-backed KvPool + Step paged KV is live on Metal, so built-in
// .attention / .append_kv advertise both contiguous and paged KV state modes.
const SM_KV: u8 = stateModeBit(.none) | stateModeBit(.contiguous_kv) | stateModeBit(.paged_kv);
const SM_RECURRENT: u8 = stateModeBit(.none) | stateModeBit(.recurrent);

const BuiltinCapabilitySpec = struct {
    op: llm.Op,
    backend: qs.BackendKind,
    group_name: []const u8,
    entry_name: [:0]const u8,
    capabilities: kg.KernelCapabilities,
};

fn metalSpec(op: llm.Op, entry_name: [:0]const u8, caps: kg.KernelCapabilities) BuiltinCapabilitySpec {
    return .{
        .op = op,
        .backend = .metal,
        .group_name = "builtin.llm.metal",
        .entry_name = entry_name,
        .capabilities = caps,
    };
}

fn cudaSpec(op: llm.Op, entry_name: [:0]const u8, caps: kg.KernelCapabilities) BuiltinCapabilitySpec {
    return .{
        .op = op,
        .backend = .cuda,
        .group_name = "builtin.llm.cuda",
        .entry_name = entry_name,
        .capabilities = caps,
    };
}

/// Single-source declarative capability table for built-in LLM operations.
/// Registered as `.capability_only` entries (never dispatchable through `DispatchTable`).
pub const BUILTIN_LLM_KERNELS = [_]BuiltinCapabilitySpec{
    // Built-in Metal LLM operations (13 ops)
    metalSpec(.gather, "metal.llm.gather", .{
        .dtypes = DT_BF16_F32,
        .math_orders_mask = MO_ALL,
        .weight_formats_mask = WF_NONE,
        .state_modes_mask = SM_NONE,
    }),
    metalSpec(.rms_norm, "metal.llm.rms_norm", .{
        .dtypes = DT_BF16_F32,
        .math_orders_mask = MO_ALL,
        .weight_formats_mask = WF_NONE,
        .state_modes_mask = SM_NONE,
    }),
    metalSpec(.linear, "metal.llm.linear", .{
        .dtypes = DT_BF16,
        .math_orders_mask = MO_ALL,
        .weight_formats_mask = WF_METAL_LINEAR,
        .state_modes_mask = SM_NONE,
    }),
    metalSpec(.gated, "metal.llm.gated", .{
        .dtypes = DT_BF16,
        .math_orders_mask = MO_ALL,
        .weight_formats_mask = WF_NONE,
        .state_modes_mask = SM_NONE,
    }),
    metalSpec(.add, "metal.llm.add", .{
        .dtypes = DT_BF16,
        .math_orders_mask = MO_ALL,
        .weight_formats_mask = WF_NONE,
        .state_modes_mask = SM_NONE,
    }),
    metalSpec(.rope, "metal.llm.rope", .{
        .dtypes = DT_BF16_F32,
        .math_orders_mask = MO_ALL,
        .weight_formats_mask = WF_NONE,
        .state_modes_mask = SM_NONE,
    }),
    metalSpec(.attention, "metal.llm.attention", .{
        .dtypes = DT_BF16,
        .math_orders_mask = MO_ALL,
        .weight_formats_mask = WF_NONE,
        .state_modes_mask = SM_KV,
    }),
    metalSpec(.append_kv, "metal.llm.append_kv", .{
        .dtypes = DT_BF16,
        .math_orders_mask = MO_ALL,
        .weight_formats_mask = WF_NONE,
        .state_modes_mask = SM_KV,
    }),
    metalSpec(.top_k, "metal.llm.top_k", .{
        .dtypes = DT_BF16,
        .math_orders_mask = MO_ALL,
        .weight_formats_mask = WF_NONE,
        .state_modes_mask = SM_NONE,
    }),
    metalSpec(.grouped_linear, "metal.llm.grouped_linear", .{
        .dtypes = DT_BF16,
        .math_orders_mask = MO_ALL,
        .weight_formats_mask = WF_METAL_LINEAR,
        .state_modes_mask = SM_NONE,
    }),
    metalSpec(.combine, "metal.llm.combine", .{
        .dtypes = DT_BF16,
        .math_orders_mask = MO_ALL,
        .weight_formats_mask = WF_NONE,
        .state_modes_mask = SM_NONE,
    }),
    metalSpec(.recurrent, "metal.llm.recurrent", .{
        .dtypes = DT_BF16,
        .math_orders_mask = MO_ALL,
        .weight_formats_mask = WF_NONE,
        .state_modes_mask = SM_RECURRENT,
    }),
    metalSpec(.cast, "metal.llm.cast", .{
        .dtypes = DT_BF16_F32,
        .math_orders_mask = MO_ALL,
        .weight_formats_mask = WF_NONE,
        .state_modes_mask = SM_NONE,
    }),

    // Built-in CUDA LLM operations (2 ops)
    cudaSpec(.rms_norm, "cuda.llm.rms_norm", .{
        .dtypes = DT_BF16_F32,
        .math_orders_mask = MO_FAST,
        .weight_formats_mask = WF_NONE,
        .state_modes_mask = SM_NONE,
    }),
    cudaSpec(.gated, "cuda.llm.gated", .{
        .dtypes = DT_BF16,
        .math_orders_mask = MO_FAST,
        .weight_formats_mask = WF_NONE,
        .state_modes_mask = SM_NONE,
    }),
};

/// Canonical kernel-group `op_id` for each reachable fused KGDAG linear kernel.
pub fn kgdagLinearOpId(id: llm_linear.KgdagLinearId) []const u8 {
    return switch (id) {
        inline else => |tag| "llm.linear.kgdag." ++ @tagName(tag),
    };
}

const NAX_BF16_FEATURES = [_][]const u8{"nax_bf16"};
const NAX_INT8_FEATURES = [_][]const u8{"nax_int8"};

/// Registers all built-in LLM capability records (including the 13 reachable KGDAG linear
/// kernels with their required `nax_bf16` / `nax_int8` device features) into a `.building`
/// `ext.Registry`. Every entry is `.capability_only` with no kernel source/binary so
/// `resolveDispatchTable()` refuses them and real `.dispatchable` plugins are never shadowed.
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
            .kind = .capability_only,
            .bundle = .{
                .fn_name_z = spec.entry_name,
                .math_mode = .fast,
            },
            .capabilities = spec.capabilities,
        });
    }
    for (llm_linear.KGDAG_LINEAR_KERNELS) |k| {
        try reg.registerKernel(.{
            .op_id = kgdagLinearOpId(k.id),
            .contract_version = LLM_CONTRACT_VERSION,
            .backend = .metal,
            .group_name = switch (k.group) {
                .nax_bf16 => "builtin.llm.metal.nax_bf16",
                .nax_int8 => "builtin.llm.metal.nax_int8",
            },
            .entry = .{
                .name = k.fn_name,
                .target = .{
                    .endpoint = "metal",
                    .features = switch (k.group) {
                        .nax_bf16 => &NAX_BF16_FEATURES,
                        .nax_int8 => &NAX_INT8_FEATURES,
                    },
                },
            },
            .kind = .capability_only,
            .bundle = .{
                .fn_name_z = k.fn_name,
                .math_mode = .fast,
            },
            .capabilities = .{
                .dtypes = if (k.prologue == .int8_scales) op_contract.DTypeSet.only(.int8) else DT_BF16,
                .math_orders_mask = MO_FAST,
                .weight_formats_mask = weightFormatBit(k.format),
                .state_modes_mask = SM_NONE,
            },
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
/// Every capability field fails closed on empty/zero.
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
        const is_kgdag_linear = r.op == .linear and
            (r.linear_prologue != .none or r.linear_epilogue != .none or
                r.weight_format == .int8_b256f or r.weight_format == .hint4l_g16_h256);
        if (!is_kgdag_linear and (r.linear_prologue != .none or r.linear_epilogue != .none)) {
            return fail(r, backend, .unsupported_op, "linear prologue and epilogue options are only valid on Op.linear");
        }
        const req_op_id: []const u8 = if (is_kgdag_linear) blk: {
            const wf = r.weight_format orelse if (r.linear_prologue == .int8_scales)
                fused.QuantFormat.int8_b256f
            else
                fused.QuantFormat.bf16_nt;
            const meta = llm_linear.lookupLinearKernel(wf, r.linear_prologue, r.linear_epilogue, false) orelse {
                return fail(r, backend, .unsupported_op, "no fused KGDAG linear kernel matches this (weight_format, prologue, epilogue) combination");
            };
            break :blk kgdagLinearOpId(meta.id);
        } else opId(r.op);

        const probe = (try reg.probeKernel(profile, null, .{
            .op_id = req_op_id,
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
        if ((caps.math_orders_mask & order_bit) == 0) {
            return fail(r, backend, .unsupported_math_order, "resolved kernel does not support the requested math order");
        }
        if (!caps.dtypes.contains(r.dtype)) {
            return fail(r, backend, .unsupported_dtype, "resolved kernel does not support the requested activation dtype");
        }
        if (r.weight_format) |wf| {
            if ((caps.weight_formats_mask & weightFormatBit(wf)) == 0) {
                return fail(r, backend, .unsupported_weight_format, "resolved kernel does not support the requested weight format");
            }
        }
        if ((caps.state_modes_mask & stateModeBit(r.state_mode)) == 0) {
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
    errdefer {
        if (reg.shutdown()) |_| {
            reg.deinit();
        } else |_| {}
    }
    try registerBuiltinKernels(reg);
    try reg.freeze();
    g_builtin_reg.store(reg, .release);
    return reg;
}

/// Checked built-in preflight that propagates registry initialization errors (e.g. `OutOfMemory`)
/// instead of folding them into a `PreflightError`.
pub fn preflightBuiltinChecked(
    backend: qs.BackendKind,
    order: qs.MathOrder,
    required: []const llm.Requirement,
) Error!?llm.PreflightError {
    if (required.len == 0) return null;
    const reg = try builtinRegistry();
    const profile: devmatch.MatchProfile = .{
        .endpoint = backend.endpointName(),
    };
    return preflightWithRegistry(reg, &profile, backend, order, required);
}

/// Drives `llm.preflight(backend, order, required)` from the frozen built-in registry
/// and a canonical `MatchProfile` for `backend.endpointName()`.
pub fn preflightBuiltin(
    backend: qs.BackendKind,
    order: qs.MathOrder,
    required: []const llm.Requirement,
) ?llm.PreflightError {
    if (required.len == 0) return null;
    return preflightBuiltinChecked(backend, order, required) catch {
        return fail(required[0], backend, .unsupported_backend, "builtin kernel registry initialization failed");
    };
}
