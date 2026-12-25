// SPDX-License-Identifier: Apache-2.0
//! Single route & `op_contract` encoder owner for KGDAG-generated `mlx_*` compiled elementwise
//! fusions (`packages/groups/fusion/src/mlx_compiled_graphs.zig`, `#1351`).
//!
//! Every kernel dispatched here is precompiled AOT into the single `.metallib` via `metal_units`
//! under `.mlx_safe` and executes verbatim stock MLX 0.33.0 functors (0-ULP bit parity).

const std = @import("std");
const metal_units = @import("metal_units");
const op_contract = @import("op_contract");
const ext = @import("../ext/root.zig");
const root = @import("../root.zig");
const compile_fuse = @import("compile_fuse.zig");
const stock_binary = @import("stock_binary.zig");

pub const WPT_THRESHOLD: u32 = 1 << 16;

pub const UnaryKind = enum {
    silu,
    gelu_approx,
    hc_act,
    gelu,
    gelu_approx_plain,
    gelu_fast_approx,
    relu,
    relu2,
    relu6,
    softplus,
    log_sigmoid,
    softsign,
    mish,
    hardswish,
    hard_tanh,
    celu1,

    pub fn fromChainKind(kind: compile_fuse.ChainKind) ?UnaryKind {
        return switch (kind) {
            .silu => .silu,
            .gelu_approx => .gelu_approx,
            .hc_act => .hc_act,
            .gelu => .gelu,
            .gelu_approx_plain => .gelu_approx_plain,
            .gelu_fast_approx => .gelu_fast_approx,
            .relu => .relu,
            .relu2 => .relu2,
            .relu6 => .relu6,
            .softplus => .softplus,
            .log_sigmoid => .log_sigmoid,
            .softsign => .softsign,
            .mish => .mish,
            .hardswish => .hardswish,
            .hard_tanh => .hard_tanh,
            .celu1 => .celu1,
            else => null,
        };
    }

    pub fn id(comptime self: UnaryKind) []const u8 {
        return @tagName(self);
    }
};

pub const BinaryKind = enum {
    swiglu,
    geglu,
    geglu_plain,
    geglu_exact,
    geglu_fast,
    swiglu_f32,
    swiglu_oai,

    pub fn fromChainKind(kind: compile_fuse.ChainKind) ?BinaryKind {
        return switch (kind) {
            .swiglu => .swiglu,
            .geglu => .geglu,
            .geglu_plain => .geglu_plain,
            .geglu_exact => .geglu_exact,
            .geglu_fast => .geglu_fast,
            .swiglu_f32 => .swiglu_f32,
            .swiglu_oai => .swiglu_oai,
            else => null,
        };
    }

    pub fn id(comptime self: BinaryKind) []const u8 {
        return @tagName(self);
    }

    pub fn supports(comptime self: BinaryKind, comptime dt: ext.DType) bool {
        return switch (self) {
            .swiglu_f32 => dt == .bfloat16 or dt == .float16,
            else => dt == .bfloat16 or dt == .float16 or dt == .float32,
        };
    }
};

fn dtSuffix(comptime dt: ext.DType) []const u8 {
    return switch (dt) {
        .bfloat16 => "bf16",
        .float16 => "f16",
        .float32 => "f32",
        else => @compileError("kgdag_compiled: unsupported float dtype"),
    };
}

fn wptFor(comptime dt: ext.DType, wide: bool) u32 {
    if (!wide) return 1;
    return switch (dt) {
        .bfloat16, .float16 => 4,
        .float32 => 2,
        else => @compileError("kgdag_compiled: unsupported float dtype"),
    };
}

fn unaryFnName(comptime kind: UnaryKind, comptime wide: bool, comptime dt: ext.DType) [:0]const u8 {
    return "qs_fus__mlx_u1_" ++ kind.id() ++ "_" ++ (if (wide) "vn" else "v") ++ "_" ++ dtSuffix(dt);
}

fn binaryFnName(comptime kind: BinaryKind, comptime wide: bool, comptime dt: ext.DType) [:0]const u8 {
    return "qs_fus__mlx_b2_" ++ kind.id() ++ "_" ++ (if (wide) "vvn" else "vv") ++ "_" ++ dtSuffix(dt);
}

fn gdnGFnName(comptime a_dt: ext.DType, comptime a_log_dt: ext.DType) [:0]const u8 {
    return "qs_fus__mlx_gdn_g_" ++ dtSuffix(a_dt) ++ "_" ++ dtSuffix(a_log_dt);
}

fn gdnGBetaFnName(comptime a_dt: ext.DType, comptime a_log_dt: ext.DType) [:0]const u8 {
    return "qs_fus__mlx_gdn_g_beta_" ++ dtSuffix(a_dt) ++ "_" ++ dtSuffix(a_log_dt);
}

fn requireFusionUnit(comptime fn_name: [:0]const u8) metal_units.Unit {
    comptime {
        @setEvalBranchQuota(200_000);
        return metal_units.fusionUnitFor(fn_name) orelse
            @compileError("kgdag_compiled: missing AOT fusion unit for '" ++ fn_name ++ "'");
    }
}

pub const ContigParams = extern struct {
    total_elems: u32,
};

pub const SwigluOaiParams = extern struct {
    total_elems: u32,
    alpha_bits: u32,
    limit_bits: u32,
    neg_limit_bits: u32,
};

pub const GdnGParams = extern struct {
    total_elems: u32,
    heads: u32,
};

// ── 1-input contiguous dispatch ──────────────────────────────────────────────

const U1Arg = enum { x_in, y_out };
const Route = enum { kgdag };
const ElemDims = struct { total: u32 };

fn u1Dims(_: *const op_contract.Facts(U1Arg), d: ElemDims) op_contract.Error!op_contract.Need(U1Arg, ElemDims) {
    if (d.total == 0) return op_contract.Error.InvalidShape;
    return .{ .dims = d, .elems = .init(.{ .x_in = d.total, .y_out = d.total }) };
}

fn u1Contract(comptime kind: UnaryKind, comptime wide: bool, comptime dt: ext.DType) op_contract.OpContract(U1Arg, Route, ElemDims, ElemDims) {
    const fn_name = comptime unaryFnName(kind, wide, dt);
    return .{
        .args = .init(.{
            .x_in = .{
                .role = .buffer_ro,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(dt),
                .dtype_as = null,
                .layout = .init(.{ .kgdag = .strided }),
                .extent = .at_least,
                .in_place_with = null,
            },
            .y_out = .{
                .role = .buffer_wo,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(dt),
                .dtype_as = null,
                .layout = .init(.{ .kgdag = .strided }),
                .extent = .at_least,
                .in_place_with = null,
            },
        }),
        .kernels = .init(.{ .kgdag = &.{fn_name} }),
        .dims = u1Dims,
    };
}

fn encodeUnaryContigTyped(
    comptime kind: UnaryKind,
    comptime wide: bool,
    comptime dt: ext.DType,
    ctx: *root.Context,
    enc: *ext.Encoder,
    in_t: ext.Tensor,
    out_t: ext.Tensor,
    total: u32,
) ext.Error!void {
    const contract = comptime u1Contract(kind, wide, dt);
    const facts: op_contract.Facts(U1Arg) = .init(.{ .x_in = in_t.facts(), .y_out = out_t.facts() });
    const v = try op_contract.validate(&contract, .kgdag, &facts, .{ .total = total });
    const ticket = v.ticket();

    const fn_name = comptime unaryFnName(kind, wide, dt);
    const unit = comptime requireFusionUnit(fn_name);
    const pso = try ctx.pipelines.getOrCompileStatic(ctx.dev, .msl, unit.source, fn_name, .mlx_safe);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(in_t, 0);
    try enc.setTensor(out_t, 1);
    var p: ContigParams = .{ .total_elems = total };
    try enc.setValue(ContigParams, &p, 2);

    const wpt = comptime wptFor(dt, wide);
    const nthreads: u32 = @intCast((@as(u64, total) + wpt - 1) / wpt);
    const tg: u32 = @min(nthreads, @min(@as(u32, 256), pso.max_tg_threads));
    const tgs: u32 = @intCast((@as(u64, nthreads) + tg - 1) / tg);
    try enc.launchThreadgroups(ticket, .{ tgs, 1, 1 }, .{ tg, 1, 1 });
}

pub fn encodeUnaryContig(
    ctx: *root.Context,
    enc: *ext.Encoder,
    kind: UnaryKind,
    dt: ext.DType,
    in_t: ext.Tensor,
    out_t: ext.Tensor,
    total: u32,
) ext.Error!void {
    const wide = total >= WPT_THRESHOLD;
    switch (kind) {
        inline else => |k| switch (dt) {
            inline .bfloat16, .float16, .float32 => |d| {
                if (wide) {
                    return encodeUnaryContigTyped(k, true, d, ctx, enc, in_t, out_t, total);
                } else {
                    return encodeUnaryContigTyped(k, false, d, ctx, enc, in_t, out_t, total);
                }
            },
            else => return ext.Error.InvalidDType,
        },
    }
}

// ── 2-input contiguous dispatch ──────────────────────────────────────────────

const B2Arg = enum { x_in, b_in, y_out };

fn b2Dims(_: *const op_contract.Facts(B2Arg), d: ElemDims) op_contract.Error!op_contract.Need(B2Arg, ElemDims) {
    if (d.total == 0) return op_contract.Error.InvalidShape;
    return .{ .dims = d, .elems = .init(.{ .x_in = d.total, .b_in = d.total, .y_out = d.total }) };
}

fn b2Contract(comptime kind: BinaryKind, comptime wide: bool, comptime dt: ext.DType) op_contract.OpContract(B2Arg, Route, ElemDims, ElemDims) {
    const fn_name = comptime binaryFnName(kind, wide, dt);
    return .{
        .args = .init(.{
            .x_in = .{
                .role = .buffer_ro,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(dt),
                .dtype_as = null,
                .layout = .init(.{ .kgdag = .strided }),
                .extent = .at_least,
                .in_place_with = null,
            },
            .b_in = .{
                .role = .buffer_ro,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(dt),
                .dtype_as = @backingInt(B2Arg.x_in),
                .layout = .init(.{ .kgdag = .strided }),
                .extent = .at_least,
                .in_place_with = null,
            },
            .y_out = .{
                .role = .buffer_wo,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(dt),
                .dtype_as = null,
                .layout = .init(.{ .kgdag = .strided }),
                .extent = .at_least,
                .in_place_with = null,
            },
        }),
        .kernels = .init(.{ .kgdag = &.{fn_name} }),
        .dims = b2Dims,
    };
}

fn encodeBinaryContigTyped(
    comptime kind: BinaryKind,
    comptime wide: bool,
    comptime dt: ext.DType,
    ctx: *root.Context,
    enc: *ext.Encoder,
    a_t: ext.Tensor,
    b_t: ext.Tensor,
    out_t: ext.Tensor,
    total: u32,
    extra: stock_binary.BinaryExtraParams,
) ext.Error!void {
    const contract = comptime b2Contract(kind, wide, dt);
    const facts: op_contract.Facts(B2Arg) = .init(.{ .x_in = a_t.facts(), .b_in = b_t.facts(), .y_out = out_t.facts() });
    const v = try op_contract.validate(&contract, .kgdag, &facts, .{ .total = total });
    const ticket = v.ticket();

    const fn_name = comptime binaryFnName(kind, wide, dt);
    const unit = comptime requireFusionUnit(fn_name);
    const pso = try ctx.pipelines.getOrCompileStatic(ctx.dev, .msl, unit.source, fn_name, .mlx_safe);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(a_t, 0);
    try enc.setTensorReadOnly(b_t, 1);
    try enc.setTensor(out_t, 2);
    if (comptime kind == .swiglu_oai) {
        var p: SwigluOaiParams = .{
            .total_elems = total,
            .alpha_bits = extra.p0,
            .limit_bits = extra.p1,
            .neg_limit_bits = extra.p2,
        };
        try enc.setValue(SwigluOaiParams, &p, 3);
    } else {
        var p: ContigParams = .{ .total_elems = total };
        try enc.setValue(ContigParams, &p, 3);
    }

    const wpt = comptime wptFor(dt, wide);
    const nthreads: u32 = @intCast((@as(u64, total) + wpt - 1) / wpt);
    const tg: u32 = @min(nthreads, @min(@as(u32, 256), pso.max_tg_threads));
    const tgs: u32 = @intCast((@as(u64, nthreads) + tg - 1) / tg);
    try enc.launchThreadgroups(ticket, .{ tgs, 1, 1 }, .{ tg, 1, 1 });
}

pub fn encodeBinaryContig(
    ctx: *root.Context,
    enc: *ext.Encoder,
    kind: BinaryKind,
    dt: ext.DType,
    a_t: ext.Tensor,
    b_t: ext.Tensor,
    out_t: ext.Tensor,
    total: u32,
    extra: stock_binary.BinaryExtraParams,
) ext.Error!void {
    const wide = total >= WPT_THRESHOLD;
    switch (kind) {
        inline else => |k| switch (dt) {
            inline .bfloat16, .float16, .float32 => |d| {
                if (comptime !k.supports(d)) return ext.Error.InvalidDType;
                if (wide) {
                    return encodeBinaryContigTyped(k, true, d, ctx, enc, a_t, b_t, out_t, total, extra);
                } else {
                    return encodeBinaryContigTyped(k, false, d, ctx, enc, a_t, b_t, out_t, total, extra);
                }
            },
            else => return ext.Error.InvalidDType,
        },
    }
}

/// Static pipeline key for eager `gelu_approx(a) * b` (`fusion_match.zig`).
pub fn pipelineKeyGeglu(dt: ext.DType, total: u32) ?root.PipelineCache.StaticKey {
    const wide = total >= WPT_THRESHOLD;
    return switch (dt) {
        inline .bfloat16, .float16 => |d| blk: {
            if (wide) {
                const fn_name = comptime binaryFnName(.geglu, true, d);
                const unit = comptime requireFusionUnit(fn_name);
                break :blk .{ .source = unit.source, .name = fn_name, .math_mode = .mlx_safe };
            } else {
                const fn_name = comptime binaryFnName(.geglu, false, d);
                const unit = comptime requireFusionUnit(fn_name);
                break :blk .{ .source = unit.source, .name = fn_name, .math_mode = .mlx_safe };
            }
        },
        else => null,
    };
}

// ── GDN decay `compute_g` dispatch ───────────────────────────────────────────

const GdnGArg = enum { a_log, a_in, dt_bias, y_out };
const GdnGDims = struct { total: u32, heads: u32 };

fn gdnGDims(_: *const op_contract.Facts(GdnGArg), d: GdnGDims) op_contract.Error!op_contract.Need(GdnGArg, GdnGDims) {
    if (d.total == 0 or d.heads == 0) return op_contract.Error.InvalidShape;
    return .{
        .dims = d,
        .elems = .init(.{
            .a_log = d.heads,
            .a_in = d.total,
            .dt_bias = d.heads,
            .y_out = d.total,
        }),
    };
}

fn gdnGContract(comptime a_dt: ext.DType, comptime a_log_dt: ext.DType) op_contract.OpContract(GdnGArg, Route, GdnGDims, GdnGDims) {
    const fn_name = comptime gdnGFnName(a_dt, a_log_dt);
    return .{
        .args = .init(.{
            .a_log = .{
                .role = .buffer_ro,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(a_log_dt),
                .dtype_as = null,
                .layout = .init(.{ .kgdag = .row_contiguous }),
                .extent = .exact,
                .in_place_with = null,
            },
            .a_in = .{
                .role = .buffer_ro,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(a_dt),
                .dtype_as = null,
                .layout = .init(.{ .kgdag = .row_contiguous }),
                .extent = .exact,
                .in_place_with = null,
            },
            .dt_bias = .{
                .role = .buffer_ro,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(a_dt),
                .dtype_as = null,
                .layout = .init(.{ .kgdag = .row_contiguous }),
                .extent = .exact,
                .in_place_with = null,
            },
            .y_out = .{
                .role = .buffer_wo,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(.float32),
                .dtype_as = null,
                .layout = .init(.{ .kgdag = .row_contiguous }),
                .extent = .exact,
                .in_place_with = null,
            },
        }),
        .kernels = .init(.{ .kgdag = &.{fn_name} }),
        .dims = gdnGDims,
    };
}

fn encodeGdnGTyped(
    comptime a_dt: ext.DType,
    comptime a_log_dt: ext.DType,
    ctx: *root.Context,
    enc: *ext.Encoder,
    a_log_t: ext.Tensor,
    a_t: ext.Tensor,
    dt_bias_t: ext.Tensor,
    out_t: ext.Tensor,
    total: u32,
    heads: u32,
) ext.Error!void {
    const contract = comptime gdnGContract(a_dt, a_log_dt);
    const facts: op_contract.Facts(GdnGArg) = .init(.{
        .a_log = a_log_t.facts(),
        .a_in = a_t.facts(),
        .dt_bias = dt_bias_t.facts(),
        .y_out = out_t.facts(),
    });
    const v = try op_contract.validate(&contract, .kgdag, &facts, .{ .total = total, .heads = heads });
    const ticket = v.ticket();

    const fn_name = comptime gdnGFnName(a_dt, a_log_dt);
    const unit = comptime requireFusionUnit(fn_name);
    const pso = try ctx.pipelines.getOrCompileStatic(ctx.dev, .msl, unit.source, fn_name, .mlx_safe);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(a_log_t, 0);
    try enc.setTensorReadOnly(a_t, 1);
    try enc.setTensorReadOnly(dt_bias_t, 2);
    try enc.setTensor(out_t, 3);
    var p: GdnGParams = .{ .total_elems = total, .heads = heads };
    try enc.setValue(GdnGParams, &p, 4);

    const tg: u32 = @min(total, @min(@as(u32, 256), pso.max_tg_threads));
    const tgs: u32 = @intCast((@as(u64, total) + tg - 1) / tg);
    try enc.launchThreadgroups(ticket, .{ tgs, 1, 1 }, .{ tg, 1, 1 });
}

pub fn encodeGdnG(
    ctx: *root.Context,
    enc: *ext.Encoder,
    a_dt: ext.DType,
    a_log_dt: ext.DType,
    a_log_t: ext.Tensor,
    a_t: ext.Tensor,
    dt_bias_t: ext.Tensor,
    out_t: ext.Tensor,
    total: u32,
    heads: u32,
) ext.Error!void {
    return switch (a_dt) {
        .bfloat16 => switch (a_log_dt) {
            .bfloat16 => encodeGdnGTyped(.bfloat16, .bfloat16, ctx, enc, a_log_t, a_t, dt_bias_t, out_t, total, heads),
            .float32 => encodeGdnGTyped(.bfloat16, .float32, ctx, enc, a_log_t, a_t, dt_bias_t, out_t, total, heads),
            else => ext.Error.UnsupportedDType,
        },
        .float16 => switch (a_log_dt) {
            .float16 => encodeGdnGTyped(.float16, .float16, ctx, enc, a_log_t, a_t, dt_bias_t, out_t, total, heads),
            .float32 => encodeGdnGTyped(.float16, .float32, ctx, enc, a_log_t, a_t, dt_bias_t, out_t, total, heads),
            else => ext.Error.UnsupportedDType,
        },
        .float32 => if (a_log_dt == .float32)
            encodeGdnGTyped(.float32, .float32, ctx, enc, a_log_t, a_t, dt_bias_t, out_t, total, heads)
        else
            ext.Error.UnsupportedDType,
        else => ext.Error.UnsupportedDType,
    };
}

// ── GDN decay + beta `_compute_g_beta` dispatch ──────────────────────────────

const GdnGBetaArg = enum { a_log, a_in, dt_bias, y_out, b_in, beta_out };

fn gdnGBetaDims(_: *const op_contract.Facts(GdnGBetaArg), d: GdnGDims) op_contract.Error!op_contract.Need(GdnGBetaArg, GdnGDims) {
    if (d.total == 0 or d.heads == 0) return op_contract.Error.InvalidShape;
    return .{
        .dims = d,
        .elems = .init(.{
            .a_log = d.heads,
            .a_in = d.total,
            .dt_bias = d.heads,
            .y_out = d.total,
            .b_in = d.total,
            .beta_out = d.total,
        }),
    };
}

fn gdnGBetaContract(comptime a_dt: ext.DType, comptime a_log_dt: ext.DType) op_contract.OpContract(GdnGBetaArg, Route, GdnGDims, GdnGDims) {
    const fn_name = comptime gdnGBetaFnName(a_dt, a_log_dt);
    const arg = struct {
        fn of(comptime role: op_contract.OperandRole, comptime dt: ext.DType) op_contract.ArgContract(Route) {
            return .{
                .role = role,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(dt),
                .dtype_as = null,
                .layout = .init(.{ .kgdag = .row_contiguous }),
                .extent = .exact,
                .in_place_with = null,
            };
        }
    }.of;
    return .{
        .args = .init(.{
            .a_log = arg(.buffer_ro, a_log_dt),
            .a_in = arg(.buffer_ro, a_dt),
            .dt_bias = arg(.buffer_ro, a_dt),
            .y_out = arg(.buffer_wo, .float32),
            .b_in = arg(.buffer_ro, a_dt),
            .beta_out = arg(.buffer_wo, a_dt),
        }),
        .kernels = .init(.{ .kgdag = &.{fn_name} }),
        .dims = gdnGBetaDims,
    };
}

fn encodeGdnGBetaTyped(
    comptime a_dt: ext.DType,
    comptime a_log_dt: ext.DType,
    ctx: *root.Context,
    enc: *ext.Encoder,
    a_log_t: ext.Tensor,
    a_t: ext.Tensor,
    b_t: ext.Tensor,
    dt_bias_t: ext.Tensor,
    g_out_t: ext.Tensor,
    beta_out_t: ext.Tensor,
    total: u32,
    heads: u32,
) ext.Error!void {
    const contract = comptime gdnGBetaContract(a_dt, a_log_dt);
    const facts: op_contract.Facts(GdnGBetaArg) = .init(.{
        .a_log = a_log_t.facts(),
        .a_in = a_t.facts(),
        .dt_bias = dt_bias_t.facts(),
        .y_out = g_out_t.facts(),
        .b_in = b_t.facts(),
        .beta_out = beta_out_t.facts(),
    });
    const v = try op_contract.validate(&contract, .kgdag, &facts, .{ .total = total, .heads = heads });
    const ticket = v.ticket();

    const fn_name = comptime gdnGBetaFnName(a_dt, a_log_dt);
    const unit = comptime requireFusionUnit(fn_name);
    const pso = try ctx.pipelines.getOrCompileStatic(ctx.dev, .msl, unit.source, fn_name, .mlx_safe);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(a_log_t, 0);
    try enc.setTensorReadOnly(a_t, 1);
    try enc.setTensorReadOnly(dt_bias_t, 2);
    try enc.setTensor(g_out_t, 3);
    try enc.setTensorReadOnly(b_t, 4);
    try enc.setTensor(beta_out_t, 5);
    var p: GdnGParams = .{ .total_elems = total, .heads = heads };
    try enc.setValue(GdnGParams, &p, 6);

    const tg: u32 = @min(total, @min(@as(u32, 256), pso.max_tg_threads));
    const tgs: u32 = @intCast((@as(u64, total) + tg - 1) / tg);
    try enc.launchThreadgroups(ticket, .{ tgs, 1, 1 }, .{ tg, 1, 1 });
}

pub fn encodeGdnGBeta(
    ctx: *root.Context,
    enc: *ext.Encoder,
    a_dt: ext.DType,
    a_log_dt: ext.DType,
    a_log_t: ext.Tensor,
    a_t: ext.Tensor,
    b_t: ext.Tensor,
    dt_bias_t: ext.Tensor,
    g_out_t: ext.Tensor,
    beta_out_t: ext.Tensor,
    total: u32,
    heads: u32,
) ext.Error!void {
    return switch (a_dt) {
        .bfloat16 => switch (a_log_dt) {
            .bfloat16 => encodeGdnGBetaTyped(.bfloat16, .bfloat16, ctx, enc, a_log_t, a_t, b_t, dt_bias_t, g_out_t, beta_out_t, total, heads),
            .float32 => encodeGdnGBetaTyped(.bfloat16, .float32, ctx, enc, a_log_t, a_t, b_t, dt_bias_t, g_out_t, beta_out_t, total, heads),
            else => ext.Error.UnsupportedDType,
        },
        .float16 => switch (a_log_dt) {
            .float16 => encodeGdnGBetaTyped(.float16, .float16, ctx, enc, a_log_t, a_t, b_t, dt_bias_t, g_out_t, beta_out_t, total, heads),
            .float32 => encodeGdnGBetaTyped(.float16, .float32, ctx, enc, a_log_t, a_t, b_t, dt_bias_t, g_out_t, beta_out_t, total, heads),
            else => ext.Error.UnsupportedDType,
        },
        .float32 => if (a_log_dt == .float32)
            encodeGdnGBetaTyped(.float32, .float32, ctx, enc, a_log_t, a_t, b_t, dt_bias_t, g_out_t, beta_out_t, total, heads)
        else
            ext.Error.UnsupportedDType,
        else => ext.Error.UnsupportedDType,
    };
}
