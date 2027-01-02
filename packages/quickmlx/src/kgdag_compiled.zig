// SPDX-License-Identifier: Apache-2.0
//! Single route & `op_contract` encoder owner for KGDAG-generated `mlx_*` compiled elementwise
//! fusions (`packages/quickgroup-fusion/src/mlx_compiled_graphs.zig`, `#1351`).
//!
//! Every kernel dispatched here is precompiled AOT into the single `.metallib` via `metal_units`
//! under `.mlx_safe` and executes verbatim stock MLX 0.33.0 functors (0-ULP bit parity).
//! Covers all 214 compiled elementwise + GDN graphs (contiguous, strided 1D..8D, and broadcast).

const std = @import("std");
const qs_image_opts = @import("qs_image_opts");
const metal_units = @import("metal_units");
const compiled_kernels = metal_units.compiled_kernels;
const op_contract = @import("op_contract");
const ext = @import("quicksilver").ext;
const root = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const compile_fuse = @import("compile_fuse.zig");
const stock_binary = @import("stock_binary.zig");
const stock_kernel = @import("stock_kernel.zig");

pub const WPT_THRESHOLD: u32 = 1 << 16;

/// Upper bound on total elements handled by 32-bit KGDAG index math (`base + WPT` never wraps `u32`).
/// Larger tensors fall through cleanly to `compile_kernel.zig`'s 64-bit kernel.
pub const MAX_CONTIG_ELEMS: u32 = std.math.maxInt(u32) - 4;

/// Extra 32-bit bit-packed scalar parameters (e.g. `swiglu_oai` alpha/limit/neg_limit).
pub const ExtraParams = struct {
    p0: u32 = 0,
    p1: u32 = 0,
    p2: u32 = 0,
};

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

fn isUnitOrBroadcast(stride: i32) bool {
    return stride >= -1 and stride <= 1;
}

/// Picks work-per-thread along collapsed innermost axis `dim0`. Non-unit innermost strides
/// (`|a0| > 1` or `|b0| > 1`, e.g., 2D/ND transposes) always use `wpt = 1` so each 32x32
/// threadgroup preserves L1 cache-line locality and takes the zero-loop `ndim <= 2` fast path.
pub fn stridedWptFor(dt: ext.DType, dim0: u32, total: u32, a0: i32, b0: i32) u32 {
    if (!isUnitOrBroadcast(a0) or !isUnitOrBroadcast(b0)) return 1;
    if (dim0 >= WPT_THRESHOLD) return @max(@as(u32, 1), 8 / @as(u32, @intCast(dt.byteSize())));
    if (total >= WPT_THRESHOLD and dim0 >= 4) return 2;
    return 1;
}

fn unaryFnName(comptime kind: UnaryKind, comptime wide: bool, comptime dt: ext.DType) [:0]const u8 {
    return "qs_fus__mlx_u1_" ++ kind.id() ++ "_" ++ (if (wide) "vn" else "v") ++ "_" ++ dtSuffix(dt);
}

fn unaryStridedFnName(comptime kind: UnaryKind, comptime dt: ext.DType) [:0]const u8 {
    return "qs_fus__mlx_u1_" ++ kind.id() ++ "_g_" ++ dtSuffix(dt);
}

fn binaryFnName(comptime kind: BinaryKind, comptime wide: bool, comptime dt: ext.DType) [:0]const u8 {
    return "qs_fus__mlx_b2_" ++ kind.id() ++ "_" ++ (if (wide) "vvn" else "vv") ++ "_" ++ dtSuffix(dt);
}

fn binaryStridedFnName(comptime kind: BinaryKind, comptime dt: ext.DType) [:0]const u8 {
    return "qs_fus__mlx_b2_" ++ kind.id() ++ "_g_" ++ dtSuffix(dt);
}

fn gdnGFnName(comptime a_dt: ext.DType, comptime a_log_dt: ext.DType) [:0]const u8 {
    return "qs_fus__mlx_gdn_g_" ++ dtSuffix(a_dt) ++ "_" ++ dtSuffix(a_log_dt);
}

fn gdnGBetaFnName(comptime a_dt: ext.DType, comptime a_log_dt: ext.DType) [:0]const u8 {
    return "qs_fus__mlx_gdn_g_beta_" ++ dtSuffix(a_dt) ++ "_" ++ dtSuffix(a_log_dt);
}

fn lookupDeclaredUnit(comptime fn_name: [:0]const u8) ?metal_units.Unit {
    if (comptime compiled_kernels.isDeclared(fn_name)) {
        if (comptime !qs_image_opts.include_mlx_fusions) return null;
        return metal_units.getDeclared(&compiled_kernels.USED_KERNELS, fn_name);
    }
    // Non-declared variants are omitted from production builds (falling through to
    // `compile_kernel.zig` single-flight JIT), while full test builds keep all 214 graphs
    // available for exhaustive `fusion_mlx` parity tests.
    if (comptime qs_image_opts.include_all_test_fusions) {
        return metal_units.getFusion(fn_name);
    }
    return null;
}

/// Launch parameter structs generated directly at build time by `qs-fusion-gen` from
/// `quickgroup_fusion.mlx_compiled_graphs` single-owner `HostParamsType`s (zero hand-written structs).
pub const ContigParams = metal_units.MlxElemContigParams;
pub const SwigluOaiParams = metal_units.MlxSwigluOaiContigParams;
pub const GdnGParams = metal_units.MlxGdnGParams;
pub const Strided1Params = metal_units.MlxStrided1Params;
pub const Strided2Params = metal_units.MlxStrided2Params;
pub const SwigluOaiStridedParams = metal_units.MlxSwigluOaiStridedParams;

/// Returns true iff every element offset reachable over `shape[0..ndim]` with `strides[0..ndim]`
/// fits inside signed 32-bit `i32` (and every individual stride fits in `i32`). Uses `i128`
/// throughout so large shapes or negative strides never overflow or narrow.
pub fn offsetsFitI32(shape: []const i32, strides: []const i64) bool {
    if (shape.len == 0 or shape.len > 8 or shape.len != strides.len) return false;
    var min_off: i128 = 0;
    var max_off: i128 = 0;
    for (shape, strides) |dim_i32, st| {
        if (dim_i32 <= 0) return false;
        if (st < std.math.minInt(i32) or st > std.math.maxInt(i32)) return false;
        const span: i128 = @as(i128, dim_i32 - 1) * @as(i128, st);
        if (span < 0) {
            min_off += span;
        } else {
            max_off += span;
        }
    }
    return min_off >= std.math.minInt(i32) and max_off <= std.math.maxInt(i32);
}

pub const StridedPlan1 = struct {
    total: u32,
    params: Strided1Params,
};

pub const StridedPlan2 = struct {
    total: u32,
    params: Strided2Params,
};

/// Builds a 1-input strided KGDAG plan after collapsing contiguous dims. Returns `null` when
/// total elements exceed `u32` or any signed input offset exceeds `i32` (caller falls through to
/// `compile_kernel.zig`'s 64-bit kernel).
pub fn planUnaryStrided(dt: ext.DType, shape: []const i32, strides: []const i64, total_u64: u64) ?StridedPlan1 {
    if (total_u64 == 0 or total_u64 > MAX_CONTIG_ELEMS or shape.len > 8) return null;
    const total: u32 = @intCast(total_u64);
    if (shape.len == 0) {
        return .{
            .total = total,
            .params = .{
                .ndim = 1,
                .dim0 = total,
                .dim1 = 1,
                .rest = 1,
                .wpt = stridedWptFor(dt, total, total, 0, 0),
                .s2 = 1,
                .s3 = 1,
                .s4 = 1,
                .s5 = 1,
                .s6 = 1,
                .a0 = 0,
                .a1 = 0,
                .a2 = 0,
                .a3 = 0,
                .a4 = 0,
                .a5 = 0,
                .a6 = 0,
                .a7 = 0,
            },
        };
    }
    const c = stock_kernel.collapse_contiguous_dims_1(shape, strides, std.math.maxInt(i32));
    const nd = c.len;
    if (nd == 0 or nd > 8) return null;
    if (!offsetsFitI32(c.shape[0..nd], c.strides[0..nd])) return null;

    const dim0: u32 = @intCast(c.shape[nd - 1]);
    const dim1: u32 = if (nd >= 2) @intCast(c.shape[nd - 2]) else 1;
    const rest: u32 = @intCast(total_u64 / (@as(u64, dim0) * @as(u64, dim1)));
    var a: [8]i32 = @splat(0);
    for (0..nd) |k| a[k] = @intCast(c.strides[nd - 1 - k]);
    return .{
        .total = total,
        .params = .{
            .ndim = @intCast(nd),
            .dim0 = dim0,
            .dim1 = dim1,
            .rest = rest,
            .wpt = stridedWptFor(dt, dim0, total, a[0], 0),
            .s2 = if (nd >= 3) @intCast(c.shape[nd - 3]) else 1,
            .s3 = if (nd >= 4) @intCast(c.shape[nd - 4]) else 1,
            .s4 = if (nd >= 5) @intCast(c.shape[nd - 5]) else 1,
            .s5 = if (nd >= 6) @intCast(c.shape[nd - 6]) else 1,
            .s6 = if (nd >= 7) @intCast(c.shape[nd - 7]) else 1,
            .a0 = a[0],
            .a1 = a[1],
            .a2 = a[2],
            .a3 = a[3],
            .a4 = a[4],
            .a5 = a[5],
            .a6 = a[6],
            .a7 = a[7],
        },
    };
}

/// Builds a 2-input strided/broadcast KGDAG plan covering `ScalarVector`, `VectorScalar`,
/// `ScalarScalar`, and `General` (1D..8D strided/transposed/flipped/broadcast). Returns `null`
/// when total elements exceed `u32` or any signed input offset exceeds `i32`.
pub fn planBinaryStrided(
    dt: ext.DType,
    bopt: stock_binary.BinaryOpType,
    shape: []const i32,
    a_strides: []const i64,
    b_strides: []const i64,
    total_u64: u64,
) ?StridedPlan2 {
    if (total_u64 == 0 or total_u64 > MAX_CONTIG_ELEMS or shape.len > 8) return null;
    const total: u32 = @intCast(total_u64);

    switch (bopt) {
        .ScalarScalar, .ScalarVector, .VectorScalar => {
            // Output preserves the contiguous operand's memory order (or 1-element scalar),
            // so in linear output element order `0..total`, strides are `(0,0)`, `(0,1)`, or `(1,0)`.
            if (bopt != .ScalarScalar and total_u64 - 1 > std.math.maxInt(i32)) return null;
            const a0: i32 = if (bopt == .VectorScalar) 1 else 0;
            const b0: i32 = if (bopt == .ScalarVector) 1 else 0;
            return .{
                .total = total,
                .params = .{
                    .ndim = 1,
                    .dim0 = total,
                    .dim1 = 1,
                    .rest = 1,
                    .wpt = stridedWptFor(dt, total, total, a0, b0),
                    .s2 = 1,
                    .s3 = 1,
                    .s4 = 1,
                    .s5 = 1,
                    .s6 = 1,
                    .a0 = a0,
                    .a1 = 0,
                    .a2 = 0,
                    .a3 = 0,
                    .a4 = 0,
                    .a5 = 0,
                    .a6 = 0,
                    .a7 = 0,
                    .b0 = b0,
                    .b1 = 0,
                    .b2 = 0,
                    .b3 = 0,
                    .b4 = 0,
                    .b5 = 0,
                    .b6 = 0,
                    .b7 = 0,
                },
            };
        },
        .VectorVector => return null,
        .General => {},
    }

    if (shape.len == 0) return null;
    var out_strides: [8]i64 = @splat(0);
    var acc: i64 = 1;
    var idx = shape.len;
    while (idx > 0) {
        idx -= 1;
        out_strides[idx] = acc;
        acc *= shape[idx];
    }
    const c = stock_binary.collapse_contiguous_dims(shape, a_strides, b_strides, out_strides[0..shape.len], std.math.maxInt(i32));
    const nd = c.ndim;
    if (nd == 0 or nd > 8) return null;
    if (!offsetsFitI32(c.shape[0..nd], c.a_strides[0..nd])) return null;
    if (!offsetsFitI32(c.shape[0..nd], c.b_strides[0..nd])) return null;

    const dim0: u32 = @intCast(c.shape[nd - 1]);
    const dim1: u32 = if (nd >= 2) @intCast(c.shape[nd - 2]) else 1;
    const rest: u32 = @intCast(total_u64 / (@as(u64, dim0) * @as(u64, dim1)));
    var a: [8]i32 = @splat(0);
    var b: [8]i32 = @splat(0);
    for (0..nd) |k| {
        a[k] = @intCast(c.a_strides[nd - 1 - k]);
        b[k] = @intCast(c.b_strides[nd - 1 - k]);
    }
    return .{
        .total = total,
        .params = .{
            .ndim = @intCast(nd),
            .dim0 = dim0,
            .dim1 = dim1,
            .rest = rest,
            .wpt = stridedWptFor(dt, dim0, total, a[0], b[0]),
            .s2 = if (nd >= 3) @intCast(c.shape[nd - 3]) else 1,
            .s3 = if (nd >= 4) @intCast(c.shape[nd - 4]) else 1,
            .s4 = if (nd >= 5) @intCast(c.shape[nd - 5]) else 1,
            .s5 = if (nd >= 6) @intCast(c.shape[nd - 6]) else 1,
            .s6 = if (nd >= 7) @intCast(c.shape[nd - 7]) else 1,
            .a0 = a[0],
            .a1 = a[1],
            .a2 = a[2],
            .a3 = a[3],
            .a4 = a[4],
            .a5 = a[5],
            .a6 = a[6],
            .a7 = a[7],
            .b0 = b[0],
            .b1 = b[1],
            .b2 = b[2],
            .b3 = b[3],
            .b4 = b[4],
            .b5 = b[5],
            .b6 = b[6],
            .b7 = b[7],
        },
    };
}

// ── 1-input contiguous & strided dispatch ────────────────────────────────────

const U1Arg = enum { x_in, y_out };
const Route = enum { kgdag };
const ElemDims = struct { total: u32 };

fn u1ContigDims(_: *const op_contract.Facts(U1Arg), d: ElemDims) op_contract.Error!op_contract.Need(U1Arg, ElemDims) {
    if (d.total == 0) return op_contract.Error.InvalidShape;
    return .{ .dims = d, .elems = .init(.{ .x_in = d.total, .y_out = d.total }) };
}

fn u1StridedDims(_: *const op_contract.Facts(U1Arg), d: ElemDims) op_contract.Error!op_contract.Need(U1Arg, ElemDims) {
    if (d.total == 0) return op_contract.Error.InvalidShape;
    return .{ .dims = d, .elems = .init(.{ .x_in = 1, .y_out = d.total }) };
}

fn u1Contract(comptime fn_name: [:0]const u8, comptime dt: ext.DType, comptime strided: bool) op_contract.OpContract(U1Arg, Route, ElemDims, ElemDims) {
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
        .dims = if (strided) u1StridedDims else u1ContigDims,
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
    const fn_name = comptime unaryFnName(kind, wide, dt);
    const contract = comptime u1Contract(fn_name, dt, false);
    const facts: op_contract.Facts(U1Arg) = .init(.{ .x_in = in_t.facts(), .y_out = out_t.facts() });
    const v = try op_contract.validate(&contract, .kgdag, &facts, .{ .total = total });
    const ticket = v.ticket();

    const unit = lookupDeclaredUnit(fn_name) orelse return ext.Error.UnsupportedOperation;
    const pso = try catalog.precompiled_catalog.compileUnit(&ctx.pipelines, ctx.dev, .msl, unit.source, fn_name, .mlx_safe);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(in_t, 0);
    try enc.setTensor(out_t, 1);
    var p: ContigParams = .{ .total_elems = total };
    try enc.setValue(ContigParams, &p, 2);

    const wpt = comptime wptFor(dt, wide);
    const nthreads: u32 = @intCast((@as(u64, total) + wpt - 1) / wpt);
    const tg: u32 = @min(nthreads, pso.max_tg_threads);
    try enc.launchThreads(ticket, .{ nthreads, 1, 1 }, .{ tg, 1, 1 });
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

fn encodeUnaryStridedTyped(
    comptime kind: UnaryKind,
    comptime dt: ext.DType,
    ctx: *root.Context,
    enc: *ext.Encoder,
    in_t: ext.Tensor,
    out_t: ext.Tensor,
    plan: StridedPlan1,
) ext.Error!void {
    const fn_name = comptime unaryStridedFnName(kind, dt);
    const contract = comptime u1Contract(fn_name, dt, true);
    const facts: op_contract.Facts(U1Arg) = .init(.{ .x_in = in_t.facts(), .y_out = out_t.facts() });
    const v = try op_contract.validate(&contract, .kgdag, &facts, .{ .total = plan.total });
    const ticket = v.ticket();

    const unit = lookupDeclaredUnit(fn_name) orelse return ext.Error.UnsupportedOperation;
    const pso = try catalog.precompiled_catalog.compileUnit(&ctx.pipelines, ctx.dev, .msl, unit.source, fn_name, .mlx_safe);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(in_t, 0);
    try enc.setTensor(out_t, 1);
    var p = plan.params;
    try enc.setValue(Strided1Params, &p, 2);

    const gx_threads: u32 = @intCast((@as(u64, p.dim0) + p.wpt - 1) / p.wpt);
    const pow2: u5 = @intCast(std.math.log2_int(u32, @max(@as(u32, 1), @min(pso.max_tg_threads, @as(u32, 1024)))));
    const tg = stock_binary.get_block_dims_common(gx_threads, p.dim1, p.rest, pow2);
    try enc.launchThreads(ticket, .{ gx_threads, p.dim1, p.rest }, tg);
}

pub fn encodeUnaryStrided(
    ctx: *root.Context,
    enc: *ext.Encoder,
    kind: UnaryKind,
    dt: ext.DType,
    in_t: ext.Tensor,
    out_t: ext.Tensor,
    plan: StridedPlan1,
) ext.Error!void {
    switch (kind) {
        inline else => |k| switch (dt) {
            inline .bfloat16, .float16, .float32 => |d| return encodeUnaryStridedTyped(k, d, ctx, enc, in_t, out_t, plan),
            else => return ext.Error.InvalidDType,
        },
    }
}

// ── 2-input contiguous & strided/broadcast dispatch ──────────────────────────

const B2Arg = enum { x_in, b_in, y_out };

fn b2ContigDims(_: *const op_contract.Facts(B2Arg), d: ElemDims) op_contract.Error!op_contract.Need(B2Arg, ElemDims) {
    if (d.total == 0) return op_contract.Error.InvalidShape;
    return .{ .dims = d, .elems = .init(.{ .x_in = d.total, .b_in = d.total, .y_out = d.total }) };
}

fn b2StridedDims(_: *const op_contract.Facts(B2Arg), d: ElemDims) op_contract.Error!op_contract.Need(B2Arg, ElemDims) {
    if (d.total == 0) return op_contract.Error.InvalidShape;
    return .{ .dims = d, .elems = .init(.{ .x_in = 1, .b_in = 1, .y_out = d.total }) };
}

fn b2Contract(comptime fn_name: [:0]const u8, comptime dt: ext.DType, comptime strided: bool) op_contract.OpContract(B2Arg, Route, ElemDims, ElemDims) {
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
        .dims = if (strided) b2StridedDims else b2ContigDims,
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
    extra: ExtraParams,
) ext.Error!void {
    const fn_name = comptime binaryFnName(kind, wide, dt);
    const contract = comptime b2Contract(fn_name, dt, false);
    const facts: op_contract.Facts(B2Arg) = .init(.{ .x_in = a_t.facts(), .b_in = b_t.facts(), .y_out = out_t.facts() });
    const v = try op_contract.validate(&contract, .kgdag, &facts, .{ .total = total });
    const ticket = v.ticket();

    const unit = lookupDeclaredUnit(fn_name) orelse return ext.Error.UnsupportedOperation;
    const pso = try catalog.precompiled_catalog.compileUnit(&ctx.pipelines, ctx.dev, .msl, unit.source, fn_name, .mlx_safe);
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
    const tg: u32 = @min(nthreads, pso.max_tg_threads);
    try enc.launchThreads(ticket, .{ nthreads, 1, 1 }, .{ tg, 1, 1 });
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
    extra: ExtraParams,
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

fn encodeBinaryStridedTyped(
    comptime kind: BinaryKind,
    comptime dt: ext.DType,
    ctx: *root.Context,
    enc: *ext.Encoder,
    a_t: ext.Tensor,
    b_t: ext.Tensor,
    out_t: ext.Tensor,
    plan: StridedPlan2,
    extra: ExtraParams,
) ext.Error!void {
    const fn_name = comptime binaryStridedFnName(kind, dt);
    const contract = comptime b2Contract(fn_name, dt, true);
    const facts: op_contract.Facts(B2Arg) = .init(.{ .x_in = a_t.facts(), .b_in = b_t.facts(), .y_out = out_t.facts() });
    const v = try op_contract.validate(&contract, .kgdag, &facts, .{ .total = plan.total });
    const ticket = v.ticket();

    const unit = lookupDeclaredUnit(fn_name) orelse return ext.Error.UnsupportedOperation;
    const pso = try catalog.precompiled_catalog.compileUnit(&ctx.pipelines, ctx.dev, .msl, unit.source, fn_name, .mlx_safe);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(a_t, 0);
    try enc.setTensorReadOnly(b_t, 1);
    try enc.setTensor(out_t, 2);
    const sp = plan.params;
    if (comptime kind == .swiglu_oai) {
        var p: SwigluOaiStridedParams = .{
            .ndim = sp.ndim,
            .dim0 = sp.dim0,
            .dim1 = sp.dim1,
            .rest = sp.rest,
            .wpt = sp.wpt,
            .s2 = sp.s2,
            .s3 = sp.s3,
            .s4 = sp.s4,
            .s5 = sp.s5,
            .s6 = sp.s6,
            .a0 = sp.a0,
            .a1 = sp.a1,
            .a2 = sp.a2,
            .a3 = sp.a3,
            .a4 = sp.a4,
            .a5 = sp.a5,
            .a6 = sp.a6,
            .a7 = sp.a7,
            .b0 = sp.b0,
            .b1 = sp.b1,
            .b2 = sp.b2,
            .b3 = sp.b3,
            .b4 = sp.b4,
            .b5 = sp.b5,
            .b6 = sp.b6,
            .b7 = sp.b7,
            .alpha_bits = extra.p0,
            .limit_bits = extra.p1,
            .neg_limit_bits = extra.p2,
        };
        try enc.setValue(SwigluOaiStridedParams, &p, 3);
    } else {
        var p = sp;
        try enc.setValue(Strided2Params, &p, 3);
    }

    const gx_threads: u32 = @intCast((@as(u64, sp.dim0) + sp.wpt - 1) / sp.wpt);
    const pow2: u5 = @intCast(std.math.log2_int(u32, @max(@as(u32, 1), @min(pso.max_tg_threads, @as(u32, 1024)))));
    const tg = stock_binary.get_block_dims_common(gx_threads, sp.dim1, sp.rest, pow2);
    try enc.launchThreads(ticket, .{ gx_threads, sp.dim1, sp.rest }, tg);
}

pub fn encodeBinaryStrided(
    ctx: *root.Context,
    enc: *ext.Encoder,
    kind: BinaryKind,
    dt: ext.DType,
    a_t: ext.Tensor,
    b_t: ext.Tensor,
    out_t: ext.Tensor,
    plan: StridedPlan2,
    extra: ExtraParams,
) ext.Error!void {
    switch (kind) {
        inline else => |k| switch (dt) {
            inline .bfloat16, .float16, .float32 => |d| {
                if (comptime !k.supports(d)) return ext.Error.InvalidDType;
                return encodeBinaryStridedTyped(k, d, ctx, enc, a_t, b_t, out_t, plan, extra);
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
                const unit = lookupDeclaredUnit(fn_name) orelse break :blk null;
                break :blk .{ .source = unit.source, .name = fn_name, .math_mode = .mlx_safe };
            } else {
                const fn_name = comptime binaryFnName(.geglu, false, d);
                const unit = lookupDeclaredUnit(fn_name) orelse break :blk null;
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
    const unit = lookupDeclaredUnit(fn_name) orelse return ext.Error.UnsupportedOperation;
    const pso = try catalog.precompiled_catalog.compileUnit(&ctx.pipelines, ctx.dev, .msl, unit.source, fn_name, .mlx_safe);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(a_log_t, 0);
    try enc.setTensorReadOnly(a_t, 1);
    try enc.setTensorReadOnly(dt_bias_t, 2);
    try enc.setTensor(out_t, 3);
    var p: GdnGParams = .{ .total_elems = total, .heads = heads };
    try enc.setValue(GdnGParams, &p, 4);

    const tg: u32 = @min(total, pso.max_tg_threads);
    try enc.launchThreads(ticket, .{ total, 1, 1 }, .{ tg, 1, 1 });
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
    const unit = lookupDeclaredUnit(fn_name) orelse return ext.Error.UnsupportedOperation;
    const pso = try catalog.precompiled_catalog.compileUnit(&ctx.pipelines, ctx.dev, .msl, unit.source, fn_name, .mlx_safe);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(a_log_t, 0);
    try enc.setTensorReadOnly(a_t, 1);
    try enc.setTensorReadOnly(dt_bias_t, 2);
    try enc.setTensor(g_out_t, 3);
    try enc.setTensorReadOnly(b_t, 4);
    try enc.setTensor(beta_out_t, 5);
    var p: GdnGParams = .{ .total_elems = total, .heads = heads };
    try enc.setValue(GdnGParams, &p, 6);

    const tg: u32 = @min(total, pso.max_tg_threads);
    try enc.launchThreads(ticket, .{ total, 1, 1 }, .{ tg, 1, 1 });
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
