// SPDX-License-Identifier: Apache-2.0
//! Comptime-resolved KGDAG fused linear dispatch for `qs.llm.Step.linear`.
//!
//! Resolves `(QuantFormat, LinearPrologueKind, LinearEpilogueKind, narrow)` at compile time
//! onto existing precompiled `quickgroup-nax-bf16` and `quickgroup-nax-int8` Metal 4.0 KGDAG
//! kernels registered in `metal_units.units`. Buffer binding slots and `Params` slot indices
//! are derived at build time by `qs-fusion-gen` and resolved at comptime via
//! `metal_units.bufferSlot` (zero hand-typed slot numbers, zero silent slow paths).

const std = @import("std");
const op_contract = @import("op_contract");
const metal_units = @import("metal_units");
const qs = @import("root.zig");
const fusion = @import("llm_fusion.zig");
const fused = qs.ext.llm;
const Tensor = qs.Tensor;
const Error = qs.Error;

pub const SIMD_WIDTH: u32 = 32;
pub const MAX_STATIC_TG_SRAM_BYTES: u32 = 16384;

pub const LinearPrologueKind = enum(u8) {
    none,
    /// Pre-quantized block-256 INT8 activation scales (`[K/256, M]` float32) paired with
    /// `int8` activations `x` for `nax_int8` fused KGDAG GEMM kernels.
    int8_scales,
    /// Fused RMSNorm activation prologue. Declared so callers can request it explicitly;
    /// refused fail-closed today because no KGDAG linear kernel implements an RMSNorm prologue.
    rms_norm,
};

pub const LinearRmsNormPrologue = struct {
    weight: ?Tensor = null,
    eps: f32 = 1e-6,
};

pub const LinearPrologue = union(LinearPrologueKind) {
    none,
    int8_scales: Tensor,
    rms_norm: LinearRmsNormPrologue,
};

pub const LinearEpilogueKind = enum(u8) {
    none,
    residual_add,
    bias_add,
    silu,
};

pub const LinearEpilogue = union(LinearEpilogueKind) {
    none,
    residual_add: Tensor,
    bias_add: Tensor,
    silu,
};

pub const LinearOptions = struct {
    prologue: LinearPrologue = .none,
    epilogue: LinearEpilogue = .none,
};

pub const LinearKernelGroup = enum(u8) {
    nax_bf16,
    nax_int8,
};

pub const KgdagLinearId = enum(u8) {
    // nax_bf16 (standard BM=64 & narrow BM=16)
    bf16_gemm_nt,
    bf16_narrow_nt,
    bf16_gemm_nt_residual,
    bf16_narrow_nt_residual,
    bf16_gemm_nt_bias,
    bf16_gemm_nn,
    bf16_gemm_q4,
    bf16_narrow_q4,
    bf16_gemm_q4_residual,
    bf16_gemm_q4_silu,
    bf16_narrow_q4_silu,
    // nax_int8 (dense GEMM, W8A16, and Wave-31B decode GEMV)
    int8_gemm_b256f,
    int8_gemm_b256f_bias,
    int8_w8a16_b256f,
    int8_gemm_hint4l,
    int8_gemm_hint4l_residual,
    int8_gemv_hint4l,
    int8_gemv_hint4l_residual,
};

pub const LinearKernelMeta = struct {
    id: KgdagLinearId,
    group: LinearKernelGroup,
    format: fused.QuantFormat,
    prologue: LinearPrologueKind,
    epilogue: LinearEpilogueKind,
    narrow: bool,
    fn_name: [:0]const u8,
    bm: u32,
    bn: u32,
    nsg: u32,
    swz: u32,
    k_quantum: u32,
    /// `true` for 2D `(32, nsg, 1)` threadgroup (`nax_bf16`); `false` for 1D `(nsg*32, 1, 1)` (`nax_int8`).
    tg_2d: bool,
};

pub const KGDAG_LINEAR_KERNELS = [_]LinearKernelMeta{
    // nax_bf16
    .{
        .id = .bf16_gemm_nt,
        .group = .nax_bf16,
        .format = .bf16_nt,
        .prologue = .none,
        .epilogue = .none,
        .narrow = false,
        .fn_name = "qs_fus__nax_bf16_gemm_nt_bf16",
        .bm = 64,
        .bn = 64,
        .nsg = 4,
        .swz = 0,
        .k_quantum = 1,
        .tg_2d = true,
    },
    .{
        .id = .bf16_narrow_nt,
        .group = .nax_bf16,
        .format = .bf16_nt,
        .prologue = .none,
        .epilogue = .none,
        .narrow = true,
        .fn_name = "qs_fus__nax_bf16_narrow_nt_bf16",
        .bm = 16,
        .bn = 64,
        .nsg = 4,
        .swz = 0,
        .k_quantum = 1,
        .tg_2d = true,
    },
    .{
        .id = .bf16_gemm_nt_residual,
        .group = .nax_bf16,
        .format = .bf16_nt,
        .prologue = .none,
        .epilogue = .residual_add,
        .narrow = false,
        .fn_name = "qs_fus__nax_bf16_gemm_nt_residual_bf16",
        .bm = 64,
        .bn = 64,
        .nsg = 4,
        .swz = 0,
        .k_quantum = 1,
        .tg_2d = true,
    },
    .{
        .id = .bf16_narrow_nt_residual,
        .group = .nax_bf16,
        .format = .bf16_nt,
        .prologue = .none,
        .epilogue = .residual_add,
        .narrow = true,
        .fn_name = "qs_fus__nax_bf16_narrow_nt_residual_bf16",
        .bm = 16,
        .bn = 64,
        .nsg = 4,
        .swz = 0,
        .k_quantum = 1,
        .tg_2d = true,
    },
    .{
        .id = .bf16_gemm_nt_bias,
        .group = .nax_bf16,
        .format = .bf16_nt,
        .prologue = .none,
        .epilogue = .bias_add,
        .narrow = false,
        .fn_name = "qs_fus__nax_bf16_gemm_nt_bias_bf16",
        .bm = 64,
        .bn = 64,
        .nsg = 4,
        .swz = 0,
        .k_quantum = 1,
        .tg_2d = true,
    },
    .{
        .id = .bf16_gemm_nn,
        .group = .nax_bf16,
        .format = .bf16_nn,
        .prologue = .none,
        .epilogue = .none,
        .narrow = false,
        .fn_name = "qs_fus__nax_bf16_gemm_nn_bf16",
        .bm = 64,
        .bn = 64,
        .nsg = 4,
        .swz = 0,
        .k_quantum = 1,
        .tg_2d = true,
    },
    .{
        .id = .bf16_gemm_q4,
        .group = .nax_bf16,
        .format = .q4_g64_affine,
        .prologue = .none,
        .epilogue = .none,
        .narrow = false,
        .fn_name = "qs_fus__nax_bf16_gemm_q4_g64_bf16",
        .bm = 64,
        .bn = 64,
        .nsg = 4,
        .swz = 0,
        .k_quantum = 64,
        .tg_2d = true,
    },
    .{
        .id = .bf16_narrow_q4,
        .group = .nax_bf16,
        .format = .q4_g64_affine,
        .prologue = .none,
        .epilogue = .none,
        .narrow = true,
        .fn_name = "qs_fus__nax_bf16_narrow_q4_g64_bf16",
        .bm = 16,
        .bn = 64,
        .nsg = 4,
        .swz = 0,
        .k_quantum = 64,
        .tg_2d = true,
    },
    .{
        .id = .bf16_gemm_q4_residual,
        .group = .nax_bf16,
        .format = .q4_g64_affine,
        .prologue = .none,
        .epilogue = .residual_add,
        .narrow = false,
        .fn_name = "qs_fus__nax_bf16_gemm_q4_g64_residual_bf16",
        .bm = 64,
        .bn = 64,
        .nsg = 4,
        .swz = 0,
        .k_quantum = 64,
        .tg_2d = true,
    },
    .{
        .id = .bf16_gemm_q4_silu,
        .group = .nax_bf16,
        .format = .q4_g64_affine,
        .prologue = .none,
        .epilogue = .silu,
        .narrow = false,
        .fn_name = "qs_fus__nax_bf16_gemm_q4_g64_silu_bf16",
        .bm = 64,
        .bn = 64,
        .nsg = 4,
        .swz = 0,
        .k_quantum = 64,
        .tg_2d = true,
    },
    .{
        .id = .bf16_narrow_q4_silu,
        .group = .nax_bf16,
        .format = .q4_g64_affine,
        .prologue = .none,
        .epilogue = .silu,
        .narrow = true,
        .fn_name = "qs_fus__nax_bf16_narrow_q4_g64_silu_bf16",
        .bm = 16,
        .bn = 64,
        .nsg = 4,
        .swz = 0,
        .k_quantum = 64,
        .tg_2d = true,
    },
    // nax_int8
    .{
        .id = .int8_gemm_b256f,
        .group = .nax_int8,
        .format = .int8_b256f,
        .prologue = .int8_scales,
        .epilogue = .none,
        .narrow = false,
        .fn_name = "qs_fus__nax_gemm_i8_b256f_bf16",
        .bm = 64,
        .bn = 128,
        .nsg = 8,
        .swz = 2,
        .k_quantum = 256,
        .tg_2d = false,
    },
    .{
        .id = .int8_gemm_b256f_bias,
        .group = .nax_int8,
        .format = .int8_b256f,
        .prologue = .int8_scales,
        .epilogue = .bias_add,
        .narrow = false,
        .fn_name = "qs_fus__nax_int8_gemm_b256f_bias_bf16",
        .bm = 64,
        .bn = 64,
        .nsg = 4,
        .swz = 2,
        .k_quantum = 256,
        .tg_2d = false,
    },
    .{
        .id = .int8_w8a16_b256f,
        .group = .nax_int8,
        .format = .int8_b256f,
        .prologue = .none,
        .epilogue = .none,
        .narrow = false,
        .fn_name = "qs_fus__nax_w8a16_b256f_bf16",
        .bm = 16,
        .bn = 64,
        .nsg = 4,
        .swz = 0,
        .k_quantum = 256,
        .tg_2d = false,
    },
    .{
        .id = .int8_gemm_hint4l,
        .group = .nax_int8,
        .format = .hint4l_g16_h256,
        .prologue = .int8_scales,
        .epilogue = .none,
        .narrow = false,
        .fn_name = "qs_fus__nax_int8_gemm_hint4l_g16_bf16",
        .bm = 64,
        .bn = 64,
        .nsg = 4,
        .swz = 2,
        .k_quantum = 256,
        .tg_2d = false,
    },
    .{
        .id = .int8_gemm_hint4l_residual,
        .group = .nax_int8,
        .format = .hint4l_g16_h256,
        .prologue = .int8_scales,
        .epilogue = .residual_add,
        .narrow = false,
        .fn_name = "qs_fus__nax_int8_gemm_hint4l_g16_residual_bf16",
        .bm = 64,
        .bn = 64,
        .nsg = 4,
        .swz = 2,
        .k_quantum = 256,
        .tg_2d = false,
    },
    .{
        .id = .int8_gemv_hint4l,
        .group = .nax_int8,
        .format = .hint4l_g16_h256,
        .prologue = .none,
        .epilogue = .none,
        .narrow = false,
        .fn_name = "qs_fus__nax_int8_gemv_hint4l_g16_m1_bf16",
        .bm = 1,
        .bn = 8,
        .nsg = 4,
        .swz = 0,
        .k_quantum = 256,
        .tg_2d = false,
    },
    .{
        .id = .int8_gemv_hint4l_residual,
        .group = .nax_int8,
        .format = .hint4l_g16_h256,
        .prologue = .none,
        .epilogue = .residual_add,
        .narrow = false,
        .fn_name = "qs_fus__nax_int8_gemv_hint4l_g16_m1_residual_bf16",
        .bm = 1,
        .bn = 8,
        .nsg = 4,
        .swz = 0,
        .k_quantum = 256,
        .tg_2d = false,
    },
};

comptime {
    if (std.enums.values(KgdagLinearId).len != KGDAG_LINEAR_KERNELS.len) {
        @compileError("KgdagLinearId enum and KGDAG_LINEAR_KERNELS length mismatch");
    }
    for (KGDAG_LINEAR_KERNELS, 0..) |entry, idx| {
        if (@intFromEnum(entry.id) != idx) {
            @compileError("KGDAG_LINEAR_KERNELS index must match @intFromEnum(entry.id)");
        }
    }
}

/// Comptime kernel resolution for `(format, prologue, epilogue, prefer_narrow)`.
/// Returns the exact fused KGDAG kernel metadata when a precompiled kernel exists in
/// `nax_bf16` or `nax_int8`, or `null` when no kernel supports that combination.
pub fn resolveLinearKernel(
    comptime format: fused.QuantFormat,
    comptime prologue: LinearPrologueKind,
    comptime epilogue: LinearEpilogueKind,
    comptime prefer_narrow: bool,
) ?LinearKernelMeta {
    comptime {
        if (prefer_narrow) {
            for (KGDAG_LINEAR_KERNELS) |k| {
                if (k.format == format and k.prologue == prologue and k.epilogue == epilogue and k.narrow) {
                    return k;
                }
            }
        }
        for (KGDAG_LINEAR_KERNELS) |k| {
            if (k.format == format and k.prologue == prologue and k.epilogue == epilogue and !k.narrow) {
                return k;
            }
        }
        return null;
    }
}

/// Runtime lookup over the exact same comptime table (`resolveLinearKernel`).
pub fn lookupLinearKernel(
    format: fused.QuantFormat,
    prologue: LinearPrologueKind,
    epilogue: LinearEpilogueKind,
    prefer_narrow: bool,
) ?LinearKernelMeta {
    if (prefer_narrow) {
        inline for (KGDAG_LINEAR_KERNELS) |k| {
            if (k.narrow and k.format == format and k.prologue == prologue and k.epilogue == epilogue) {
                return k;
            }
        }
    }
    inline for (KGDAG_LINEAR_KERNELS) |k| {
        if (!k.narrow and k.format == format and k.prologue == prologue and k.epilogue == epilogue) {
            return k;
        }
    }
    return null;
}

/// True iff at least one KGDAG linear kernel supports `(prologue, epilogue)` for any weight format.
pub fn hasKernelForOptions(
    comptime prologue: LinearPrologueKind,
    comptime epilogue: LinearEpilogueKind,
) bool {
    comptime {
        for (KGDAG_LINEAR_KERNELS) |k| {
            if (k.prologue == prologue and k.epilogue == epilogue) return true;
        }
        return false;
    }
}

pub const ComptimeOptionTags = struct {
    prologue: ?LinearPrologueKind,
    epilogue: ?LinearEpilogueKind,
};

fn comptimePrologueStructTag(comptime T: type) ?LinearPrologueKind {
    comptime {
        switch (@typeInfo(T)) {
            .@"union", .@"enum", .enum_literal => return null,
            .@"struct" => |s| {
                if (s.field_names.len != 1) {
                    @compileError("linear .prologue struct must specify exactly one variant field");
                }
                const fname = s.field_names[0];
                if (std.mem.eql(u8, fname, "int8_scales")) return .int8_scales;
                if (std.mem.eql(u8, fname, "rms_norm")) return .rms_norm;
                @compileError("unknown linear .prologue field: ." ++ fname);
            },
            else => @compileError("invalid linear .prologue type: " ++ @typeName(T)),
        }
    }
}

fn comptimeEpilogueStructTag(comptime T: type) ?LinearEpilogueKind {
    comptime {
        switch (@typeInfo(T)) {
            .@"union", .@"enum", .enum_literal => return null,
            .@"struct" => |s| {
                if (s.field_names.len != 1) {
                    @compileError("linear .epilogue struct must specify exactly one variant field");
                }
                const fname = s.field_names[0];
                if (std.mem.eql(u8, fname, "residual_add")) return .residual_add;
                if (std.mem.eql(u8, fname, "bias_add")) return .bias_add;
                @compileError("unknown linear .epilogue field: ." ++ fname);
            },
            else => @compileError("invalid linear .epilogue type: " ++ @typeName(T)),
        }
    }
}

fn coerceRmsNormPayload(comptime SubT: type, sub: SubT) LinearRmsNormPrologue {
    if (SubT == LinearRmsNormPrologue) return sub;
    return .{
        .weight = if (@hasField(SubT, "weight")) sub.weight else null,
        .eps = if (@hasField(SubT, "eps")) sub.eps else 1e-6,
    };
}

fn coercePrologueTyped(comptime T: type, raw: T) LinearPrologue {
    if (T == LinearPrologue) return raw;
    switch (@typeInfo(T)) {
        .enum_literal => {
            if (raw == .none) return .none;
            if (raw == .rms_norm) return .{ .rms_norm = .{} };
            @compileError("prologue enum literal must be .none or .rms_norm (use .{ .int8_scales = tensor } for int8_scales)");
        },
        .@"struct" => |s| {
            if (s.field_names.len != 1) {
                @compileError("linear .prologue struct must contain exactly one field (.int8_scales or .rms_norm)");
            }
            const fname = s.field_names[0];
            if (comptime std.mem.eql(u8, fname, "int8_scales")) {
                return .{ .int8_scales = raw.int8_scales };
            }
            if (comptime std.mem.eql(u8, fname, "rms_norm")) {
                return .{ .rms_norm = coerceRmsNormPayload(@TypeOf(raw.rms_norm), raw.rms_norm) };
            }
            @compileError("unknown linear .prologue field: ." ++ fname);
        },
        else => @compileError("invalid linear .prologue type: " ++ @typeName(T)),
    }
}

fn coerceEpilogueTyped(comptime T: type, raw: T) LinearEpilogue {
    if (T == LinearEpilogue) return raw;
    switch (@typeInfo(T)) {
        .enum_literal => {
            if (raw == .none) return .none;
            if (raw == .silu) return .silu;
            @compileError("epilogue enum literal must be .none or .silu (use .{ .residual_add = tensor } or .{ .bias_add = tensor })");
        },
        .@"struct" => |s| {
            if (s.field_names.len != 1) {
                @compileError("linear .epilogue struct must contain exactly one field (.residual_add or .bias_add)");
            }
            const fname = s.field_names[0];
            if (comptime std.mem.eql(u8, fname, "residual_add")) {
                return .{ .residual_add = raw.residual_add };
            }
            if (comptime std.mem.eql(u8, fname, "bias_add")) {
                return .{ .bias_add = raw.bias_add };
            }
            @compileError("unknown linear .epilogue field: ." ++ fname);
        },
        else => @compileError("invalid linear .epilogue type: " ++ @typeName(T)),
    }
}

fn parseLinearOptionsTyped(comptime T: type, opts: T) LinearOptions {
    if (T == LinearOptions) return opts;
    const ti = @typeInfo(T);
    if (ti != .@"struct") {
        @compileError("Step.linear options must be LinearOptions or a struct literal .{ .prologue = ..., .epilogue = ... }");
    }
    inline for (ti.@"struct".field_names) |fname| {
        if (!comptime (std.mem.eql(u8, fname, "prologue") or std.mem.eql(u8, fname, "epilogue"))) {
            @compileError("unknown Step.linear option field: ." ++ fname ++ " (allowed: .prologue, .epilogue)");
        }
    }
    return .{
        .prologue = if (@hasField(T, "prologue")) coercePrologueTyped(@FieldType(T, "prologue"), opts.prologue) else .none,
        .epilogue = if (@hasField(T, "epilogue")) coerceEpilogueTyped(@FieldType(T, "epilogue"), opts.epilogue) else .none,
    };
}

/// Comptime-checked coercion of `step.linear(x, w, opts)` options.
/// Accepts `LinearOptions` or an anonymous options struct `.{ .prologue = ..., .epilogue = ... }`.
/// Unknown fields or malformed option shapes fail at compile time.
pub fn parseLinearOptions(opts: anytype) LinearOptions {
    return parseLinearOptionsTyped(@TypeOf(opts), opts);
}

/// Extract comptime-known `(prologue, epilogue)` tags from an options struct type `T`,
/// enabling compile-time kernel table checks and dead-branch elimination in `Step.linear`.
pub fn comptimeOptionTags(comptime T: type) ComptimeOptionTags {
    comptime {
        if (T == LinearOptions) return .{ .prologue = null, .epilogue = null };
        const ti = @typeInfo(T);
        if (ti != .@"struct") return .{ .prologue = null, .epilogue = null };
        const pro: ?LinearPrologueKind = if (@hasField(T, "prologue")) blk: {
            const FT = @FieldType(T, "prologue");
            if (FT == LinearPrologue or @typeInfo(FT) == .enum_literal) break :blk null;
            break :blk comptimePrologueStructTag(FT);
        } else .none;
        const epi: ?LinearEpilogueKind = if (@hasField(T, "epilogue")) blk: {
            const FT = @FieldType(T, "epilogue");
            if (FT == LinearEpilogue or @typeInfo(FT) == .enum_literal) break :blk null;
            break :blk comptimeEpilogueStructTag(FT);
        } else .none;
        return .{ .prologue = pro, .epilogue = epi };
    }
}

// ── op_contract Validation & Metal Dispatch for KGDAG Linear Kernels ─────────

const GemmParams = extern struct {
    m_dim: u32,
    n_dim: u32,
    k_dim: u32,
};

comptime {
    if (@sizeOf(GemmParams) != 12 or
        @offsetOf(GemmParams, "m_dim") != 0 or
        @offsetOf(GemmParams, "n_dim") != 4 or
        @offsetOf(GemmParams, "k_dim") != 8)
    {
        @compileError("GemmParams ABI layout drifted from (m_dim, n_dim, k_dim)");
    }
}

const KgdagLinearArg = enum(u8) {
    x_main = 0,
    x_scales = 1,
    w0 = 2,
    w1 = 3,
    w2 = 4,
    epilogue_buf = 5,
    y_out = 6,
};

const KgdagLinearRoute = enum(u8) {
    metal = 0,
};

const KgdagLinearDims = struct {
    m: u32,
    n: u32,
    k: u32,
};

fn ceilDivPos(a: u32, b: u32) u32 {
    return ((a - 1) / b) + 1;
}

fn kgdagLinearDims(
    facts: *const op_contract.Facts(KgdagLinearArg),
    meta: LinearKernelMeta,
) op_contract.Error!op_contract.Need(KgdagLinearArg, KgdagLinearDims) {
    const xf = facts.get(.x_main) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;
    const w0f = facts.get(.w0) orelse return error.InvalidShape;
    if (xf.ndim != 2 or yf.ndim != 2) return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const ym = try op_contract.checkedPosDimU32(yf.shape[0]);
    const n = try op_contract.checkedPosDimU32(yf.shape[1]);
    if (ym != m) return error.InvalidShape;
    if ((k % meta.k_quantum) != 0) return error.InvalidShape;

    const m64: u64 = m;
    const n64: u64 = n;
    const k64: u64 = k;
    const x_elems = try op_contract.checkedMulU64(m64, k64);
    const y_elems = try op_contract.checkedMulU64(m64, n64);

    var xs_elems: u64 = 0;
    switch (meta.prologue) {
        .none => {
            if (xf.dtype != .bfloat16) return error.InvalidDType;
            if (facts.get(.x_scales) != null) return error.InvalidShape;
        },
        .int8_scales => {
            if (xf.dtype != .int8) return error.InvalidDType;
            if ((k % 256) != 0) return error.InvalidShape;
            const nb: u32 = k / 256;
            const xsf = facts.get(.x_scales) orelse return error.InvalidShape;
            if (xsf.dtype != .float32) return error.InvalidDType;
            if (xsf.ndim != 2) return error.InvalidShape;
            if (try op_contract.checkedPosDimU32(xsf.shape[0]) != nb or
                try op_contract.checkedPosDimU32(xsf.shape[1]) != m)
            {
                return error.InvalidShape;
            }
            xs_elems = try op_contract.checkedMulU64(nb, m64);
        },
        .rms_norm => return error.InvalidShape,
    }

    var w0_elems: u64 = 0;
    var w1_elems: u64 = 0;
    var w2_elems: u64 = 0;
    switch (meta.format) {
        .bf16_nt => {
            if (facts.get(.w1) != null or facts.get(.w2) != null) return error.InvalidShape;
            if (w0f.dtype != .bfloat16) return error.InvalidDType;
            if (w0f.ndim != 2) return error.InvalidShape;
            if (try op_contract.checkedPosDimU32(w0f.shape[0]) != n or
                try op_contract.checkedPosDimU32(w0f.shape[1]) != k)
            {
                return error.InvalidShape;
            }
            w0_elems = try op_contract.checkedMulU64(n64, k64);
        },
        .bf16_nn => {
            if (facts.get(.w1) != null or facts.get(.w2) != null) return error.InvalidShape;
            if (w0f.dtype != .bfloat16) return error.InvalidDType;
            if (w0f.ndim != 2) return error.InvalidShape;
            if (try op_contract.checkedPosDimU32(w0f.shape[0]) != k or
                try op_contract.checkedPosDimU32(w0f.shape[1]) != n)
            {
                return error.InvalidShape;
            }
            w0_elems = try op_contract.checkedMulU64(k64, n64);
        },
        .q4_g64_affine => {
            if ((k % 64) != 0) return error.InvalidShape;
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            const w2f = facts.get(.w2) orelse return error.InvalidShape;
            if (w0f.dtype != .uint32 or w1f.dtype != .bfloat16 or w2f.dtype != .bfloat16) {
                return error.InvalidDType;
            }
            if (w0f.ndim != 2 or w1f.ndim != 2 or w2f.ndim != 2) return error.InvalidShape;
            const words_per_row: u32 = k / 8;
            const ng64: u32 = k / 64;
            if (try op_contract.checkedPosDimU32(w0f.shape[0]) != n or
                try op_contract.checkedPosDimU32(w0f.shape[1]) != words_per_row or
                try op_contract.checkedPosDimU32(w1f.shape[0]) != n or
                try op_contract.checkedPosDimU32(w1f.shape[1]) != ng64 or
                try op_contract.checkedPosDimU32(w2f.shape[0]) != n or
                try op_contract.checkedPosDimU32(w2f.shape[1]) != ng64)
            {
                return error.InvalidShape;
            }
            w0_elems = try op_contract.checkedMulU64(n64, words_per_row);
            w1_elems = try op_contract.checkedMulU64(n64, ng64);
            w2_elems = w1_elems;
        },
        .int8_b256f => {
            if ((k % 256) != 0) return error.InvalidShape;
            if (facts.get(.w2) != null) return error.InvalidShape;
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            if (w0f.dtype != .int8 or w1f.dtype != .float32) return error.InvalidDType;
            if (w0f.ndim != 2 or w1f.ndim != 2) return error.InvalidShape;
            const nb: u32 = k / 256;
            if (try op_contract.checkedPosDimU32(w0f.shape[0]) != n or
                try op_contract.checkedPosDimU32(w0f.shape[1]) != k or
                try op_contract.checkedPosDimU32(w1f.shape[0]) != nb or
                try op_contract.checkedPosDimU32(w1f.shape[1]) != n)
            {
                return error.InvalidShape;
            }
            w0_elems = try op_contract.checkedMulU64(n64, k64);
            w1_elems = try op_contract.checkedMulU64(nb, n64);
        },
        .hint4l_g16_h256 => {
            if ((k % 256) != 0) return error.InvalidShape;
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            const w2f = facts.get(.w2) orelse return error.InvalidShape;
            if (w0f.dtype != .uint8 or w1f.dtype != .uint64 or w2f.dtype != .float32) {
                return error.InvalidDType;
            }
            if (w0f.ndim != 2 or w1f.ndim != 2 or w2f.ndim != 2) return error.InvalidShape;
            const nb: u32 = k / 256;
            const half_k: u32 = k / 2;
            if (try op_contract.checkedPosDimU32(w0f.shape[0]) != n or
                try op_contract.checkedPosDimU32(w0f.shape[1]) != half_k or
                try op_contract.checkedPosDimU32(w1f.shape[0]) != n or
                try op_contract.checkedPosDimU32(w1f.shape[1]) != nb or
                try op_contract.checkedPosDimU32(w2f.shape[0]) != nb or
                try op_contract.checkedPosDimU32(w2f.shape[1]) != n)
            {
                return error.InvalidShape;
            }
            w0_elems = try op_contract.checkedMulU64(n64, half_k);
            w1_elems = try op_contract.checkedMulU64(n64, nb);
            w2_elems = try op_contract.checkedMulU64(nb, n64);
        },
    }

    var epi_elems: u64 = 0;
    switch (meta.epilogue) {
        .none, .silu => {
            if (facts.get(.epilogue_buf) != null) return error.InvalidShape;
        },
        .residual_add => {
            const ef = facts.get(.epilogue_buf) orelse return error.InvalidShape;
            if (ef.dtype != .bfloat16) return error.InvalidDType;
            if (ef.ndim != 2 or
                try op_contract.checkedPosDimU32(ef.shape[0]) != m or
                try op_contract.checkedPosDimU32(ef.shape[1]) != n)
            {
                return error.InvalidShape;
            }
            epi_elems = y_elems;
        },
        .bias_add => {
            const ef = facts.get(.epilogue_buf) orelse return error.InvalidShape;
            if (ef.dtype != .bfloat16) return error.InvalidDType;
            if (ef.ndim != 1 or try op_contract.checkedPosDimU32(ef.shape[0]) != n) {
                return error.InvalidShape;
            }
            epi_elems = n64;
        },
    }

    return .{
        .dims = .{ .m = m, .n = n, .k = k },
        .elems = .init(.{
            .x_main = x_elems,
            .x_scales = xs_elems,
            .w0 = w0_elems,
            .w1 = w1_elems,
            .w2 = w2_elems,
            .epilogue_buf = epi_elems,
            .y_out = y_elems,
        }),
    };
}

const KGDAG_LINEAR_ARGS: std.enums.EnumArray(KgdagLinearArg, op_contract.ArgContract(KgdagLinearRoute)) = .init(.{
    .x_main = .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.exact(2),
        .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .int8 }),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .x_scales = .{
        .role = .buffer_ro,
        .required = false,
        .rank = op_contract.Rank.exact(2),
        .dtypes = op_contract.DTypeSet.only(.float32),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .w0 = .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.exact(2),
        .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .uint32, .int8, .uint8 }),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .w1 = .{
        .role = .buffer_ro,
        .required = false,
        .rank = op_contract.Rank.exact(2),
        .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32, .uint64 }),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .w2 = .{
        .role = .buffer_ro,
        .required = false,
        .rank = op_contract.Rank.exact(2),
        .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 }),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .epilogue_buf = .{
        .role = .buffer_ro,
        .required = false,
        .rank = op_contract.Rank.range(1, 2),
        .dtypes = op_contract.DTypeSet.only(.bfloat16),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .y_out = .{
        .role = .buffer_wo,
        .required = true,
        .rank = op_contract.Rank.exact(2),
        .dtypes = op_contract.DTypeSet.only(.bfloat16),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
});

fn kgdagLinearContract(comptime id: KgdagLinearId) op_contract.OpContract(
    KgdagLinearArg,
    KgdagLinearRoute,
    LinearKernelMeta,
    KgdagLinearDims,
) {
    const meta = KGDAG_LINEAR_KERNELS[@intFromEnum(id)];
    return .{
        .args = KGDAG_LINEAR_ARGS,
        .kernels = .init(.{ .metal = &.{meta.fn_name} }),
        .dims = kgdagLinearDims,
    };
}

comptime {
    @setEvalBranchQuota(100_000);
    for (std.enums.values(KgdagLinearId)) |kid| {
        const c = kgdagLinearContract(kid);
        op_contract.assertValidDecl(&c);
    }
}

fn checkPsoOccupancy(pso: qs.Pipeline, nsg: u32) Error!void {
    const req_threads = nsg * SIMD_WIDTH;
    const tew = pso.threadExecutionWidth();
    if (tew == 0 or (req_threads % tew) != 0 or (req_threads / tew) != nsg) {
        return error.UnsupportedOperation;
    }
    if (pso.maxTotalThreadsPerThreadgroup() < req_threads) {
        return error.UnsupportedOperation;
    }
    const static_tg = pso.staticThreadgroupMemoryLength() orelse return error.UnsupportedOperation;
    if (static_tg > MAX_STATIC_TG_SRAM_BYTES) {
        return error.UnsupportedOperation;
    }
}

fn encodeKernel(
    comptime id: KgdagLinearId,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    x_2d: Tensor,
    w: fused.QuantWeight,
    opts: LinearOptions,
    epi_2d: ?Tensor,
    y_2d: Tensor,
) Error!void {
    const meta = KGDAG_LINEAR_KERNELS[@intFromEnum(id)];
    const maybe_unit = comptime metal_units.findGeneratedUnit(meta.fn_name);
    const unit = comptime maybe_unit orelse {
        return error.UnsupportedOperation;
    };
    const params_slot = comptime unit.params_buffer_index orelse @compileError("KGDAG linear kernel missing params_buffer_index: " ++ meta.fn_name);

    const w1_tensor: ?Tensor = switch (meta.format) {
        .bf16_nt, .bf16_nn => null,
        .q4_g64_affine, .int8_b256f => w.scales,
        .hint4l_g16_h256 => w.mscales,
    };
    const w2_tensor: ?Tensor = switch (meta.format) {
        .bf16_nt, .bf16_nn, .int8_b256f => null,
        .q4_g64_affine => w.biases,
        .hint4l_g16_h256 => w.scales,
    };

    const facts: op_contract.Facts(KgdagLinearArg) = .init(.{
        .x_main = x_2d.facts(),
        .x_scales = switch (opts.prologue) {
            .int8_scales => |s| s.facts(),
            .none, .rms_norm => null,
        },
        .w0 = w.weight.facts(),
        .w1 = if (w1_tensor) |t| t.facts() else null,
        .w2 = if (w2_tensor) |t| t.facts() else null,
        .epilogue_buf = if (epi_2d) |t| t.facts() else null,
        .y_out = y_2d.facts(),
    });
    const c = comptime kgdagLinearContract(id);
    const v = try op_contract.validate(&c, .metal, &facts, meta);

    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = meta.fn_name,
        .msl_source = unit.source,
        .math_mode = unit.modes[0],
    });
    try checkPsoOccupancy(pso, meta.nsg);

    const params: GemmParams = .{
        .m_dim = v.dims.m,
        .n_dim = v.dims.n,
        .k_dim = v.dims.k,
    };
    const tm = ceilDivPos(v.dims.m, meta.bm);
    const tn = ceilDivPos(v.dims.n, meta.bn);
    const grid: [3]u32 = if (meta.swz > 0) blk: {
        const flat_tiles = std.math.mul(u32, tm, tn) catch return error.InvalidShape;
        break :blk .{ flat_tiles, 1, 1 };
    } else .{ tn, tm, 1 };
    const tg: [3]u32 = if (meta.tg_2d)
        .{ SIMD_WIDTH, meta.nsg, 1 }
    else
        .{ meta.nsg * SIMD_WIDTH, 1, 1 };

    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);

    // Bind activation + optional activation scales from build-derived ABI slots.
    if (comptime meta.group == .nax_bf16) {
        try enc.setTensorReadOnly(x_2d, comptime metal_units.bufferSlot(unit, "x_in"));
    } else if (comptime meta.prologue == .int8_scales) {
        try enc.setTensorReadOnly(x_2d, comptime metal_units.bufferSlot(unit, "x_q"));
        try enc.setTensorReadOnly(opts.prologue.int8_scales, comptime metal_units.bufferSlot(unit, "x_s"));
    } else {
        try enc.setTensorReadOnly(x_2d, comptime metal_units.bufferSlot(unit, "x_rot"));
    }

    // Bind weights from build-derived ABI slots.
    switch (comptime meta.format) {
        .bf16_nt, .bf16_nn => {
            try enc.setTensorReadOnly(w.weight, comptime metal_units.bufferSlot(unit, "w_in"));
        },
        .q4_g64_affine => {
            try enc.setTensorReadOnly(w.weight, comptime metal_units.bufferSlot(unit, "w_q"));
            try enc.setTensorReadOnly(w.scales.?, comptime metal_units.bufferSlot(unit, "w_scales"));
            try enc.setTensorReadOnly(w.biases.?, comptime metal_units.bufferSlot(unit, "w_biases"));
        },
        .int8_b256f => {
            try enc.setTensorReadOnly(w.weight, comptime metal_units.bufferSlot(unit, "w_q"));
            try enc.setTensorReadOnly(w.scales.?, comptime metal_units.bufferSlot(unit, "w_s"));
        },
        .hint4l_g16_h256 => {
            try enc.setTensorReadOnly(w.weight, comptime metal_units.bufferSlot(unit, "w_packed"));
            try enc.setTensorReadOnly(w.mscales.?, comptime metal_units.bufferSlot(unit, "mscales"));
            try enc.setTensorReadOnly(w.scales.?, comptime metal_units.bufferSlot(unit, "w_s"));
        },
    }

    // Bind epilogue operand (if any) from build-derived ABI slot.
    switch (comptime meta.epilogue) {
        .none, .silu => {},
        .residual_add => try enc.setTensorReadOnly(epi_2d.?, comptime metal_units.bufferSlot(unit, "residual")),
        .bias_add => try enc.setTensorReadOnly(epi_2d.?, comptime metal_units.bufferSlot(unit, "bias")),
    }

    try enc.setTensor(y_2d, comptime metal_units.bufferSlot(unit, "y_out"));
    try enc.setValue(GemmParams, &params, params_slot);
    try enc.launchThreadgroups(ticket, grid, tg);
}

/// Dispatch a fused KGDAG linear kernel (`nax_bf16` or `nax_int8`) with fail-closed refusal.
/// Records refusal diagnostics into `stats` on every unsupported composition, backend, or math
/// order without allocating output scratch or emitting any fallback dispatch.
pub fn dispatchKgdagLinear(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    order: qs.MathOrder,
    stats: *fusion.FusionStats,
    x_2d: Tensor,
    w: fused.QuantWeight,
    opts: LinearOptions,
    epi_2d: ?Tensor,
    y_2d: Tensor,
    prefer_narrow: bool,
) Error!void {
    const meta = lookupLinearKernel(w.format, std.meta.activeTag(opts.prologue), std.meta.activeTag(opts.epilogue), prefer_narrow) orelse {
        stats.recordRefusal(.{
            .rule = .linear_kgdag,
            .slot = .linear_options,
            .reason = .no_prebuilt_kernel,
            .detail = "no fused KGDAG linear kernel matches this (weight_format, prologue, epilogue) combination",
        });
        return error.UnsupportedOperation;
    };
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) {
        stats.recordRefusal(.{
            .rule = .linear_kgdag,
            .slot = .linear_options,
            .reason = .unsupported_backend,
            .detail = "fused KGDAG linear kernels require Metal with Apple10+ NAX support",
        });
        return error.UnsupportedOperation;
    }
    if (order != .fast_lossless) {
        stats.recordRefusal(.{
            .rule = .linear_kgdag,
            .slot = .linear_options,
            .reason = .unsupported_math_order,
            .detail = "fused KGDAG linear kernels require MathOrder.fast_lossless",
        });
        return error.UnsupportedOperation;
    }
    switch (meta.id) {
        inline else => |kid| try encodeKernel(kid, dev, cache, enc, x_2d, w, opts, epi_2d, y_2d),
    }
    if (meta.epilogue != .none) {
        stats.recordFused(2, 1);
    } else {
        stats.recordUnfused(1);
    }
}
