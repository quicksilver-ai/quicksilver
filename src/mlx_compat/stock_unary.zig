// SPDX-License-Identifier: Apache-2.0
//! Route and encoder owner for stock MLX v0.33.0's unary Metal kernels (`unary.metal`, #1369).
//!
//! `planUnary` is stock's `unary_op_gpu_inplace` (`mlx/backend/metal/unary.cpp:16-96`): the same kernel name,
//! collapsed shape and grid. `encodeUnary` runs that kernel in `.mlx_stock`.

const std = @import("std");
const metal_units = @import("metal_units");
const op_contract = @import("op_contract");
const ext = @import("../ext/root.zig");
const root = @import("../root.zig");
const stock_binary = @import("stock_binary.zig");

/// The tag is stock's primitive name, which is also the kernel's name part.
pub const UnaryOp = enum {
    Abs,
    ArcCos,
    ArcCosh,
    ArcSin,
    ArcSinh,
    ArcTan,
    ArcTanh,
    BitwiseInvert,
    Ceil,
    Cos,
    Cosh,
    Erf,
    ErfInv,
    Exp,
    Expm1,
    Floor,
    Log,
    Log10,
    Log1p,
    Log2,
    LogicalNot,
    Negative,
    Round,
    Rsqrt,
    Sigmoid,
    Sign,
    Sin,
    Sinh,
    Sqrt,
    Square,
    Tan,
    Tanh,
    ToFP8,
    FromFP8,
    // Chains of `mlx_compile` fused into one kernel (`qs_mlx_compiled_act.metal`, #1351), run by the same rules.
    FusedSilu,
    FusedGelu,
    FusedGeluApprox,
    FusedGeluApproxPlain,
    FusedGeluFastApprox,
    // (`qs_mlx_compiled_extra.metal`)
    FusedRelu,
    FusedRelu2,
    FusedRelu6,
    FusedSoftplus,
    FusedLogSigmoid,
    FusedSoftsign,
    FusedMish,
    FusedHardswish,
    FusedHardTanh,
    FusedCelu1,
    FusedHcAct,

    pub fn isFusedCompiled(op: UnaryOp) bool {
        return switch (op) {
            .FusedSilu, .FusedGelu, .FusedGeluApprox, .FusedGeluApproxPlain, .FusedGeluFastApprox => true,
            else => op.isFusedExtra(),
        };
    }

    fn isFusedExtra(op: UnaryOp) bool {
        return switch (op) {
            .FusedRelu, .FusedRelu2, .FusedRelu6, .FusedSoftplus, .FusedLogSigmoid, .FusedSoftsign, .FusedMish, .FusedHardswish, .FusedHardTanh, .FusedCelu1, .FusedHcAct => true,
            else => false,
        };
    }

    /// The dtypes stock instantiates (`mlx/backend/metal/kernels/unary.metal:49-116`).
    pub fn supports(op: UnaryOp, dt: ext.DType) bool {
        const float = dt == .float16 or dt == .bfloat16 or dt == .float32;
        return switch (op) {
            .Abs, .Ceil, .Floor, .Negative, .Sign, .Square => true,
            .BitwiseInvert => !float and dt != .bool_,
            .LogicalNot => dt == .bool_,
            .ToFP8, .FromFP8 => false,
            else => float,
        };
    }

    pub fn supportsPair(op: UnaryOp, in_dt: ext.DType, out_dt: ext.DType) bool {
        return switch (op) {
            .ToFP8 => (in_dt == .float16 or in_dt == .bfloat16 or in_dt == .float32) and out_dt == .uint8,
            .FromFP8 => in_dt == .uint8 and (out_dt == .float16 or out_dt == .bfloat16 or out_dt == .float32),
            else => in_dt == out_dt and op.supports(in_dt),
        };
    }
};

pub const UnaryPlan = struct {
    op: UnaryOp,
    dt: ext.DType,
    out_dt: ext.DType,
    contiguous: bool,
    large: bool,
    /// Elements the kernel covers: `data_size` for a contiguous input, `size` otherwise.
    total: u64,
    wpt: u32,
    ndim: u32 = 0,
    shape: [8]i32 = @splat(0),
    strides: [8]i64 = @splat(0),
    grid: [3]u32,
    fn_buf: [48]u8 = @splat(0),
    fn_len: u8 = 0,

    pub fn fnNameZ(self: *const UnaryPlan) [:0]const u8 {
        return self.fn_buf[0..self.fn_len :0];
    }
};

/// Stock's `unary_op_gpu_inplace` (`mlx/backend/metal/unary.cpp:16-96`). The input is not empty.
pub fn planUnary(
    op: UnaryOp,
    dt: ext.DType,
    shape: []const i32,
    strides: []const i64,
    size: u64,
    data_size: u64,
    contiguous: bool,
) ext.Error!UnaryPlan {
    return planUnaryPair(op, dt, dt, shape, strides, size, data_size, contiguous);
}

/// Stock's `unary_op_gpu_inplace` (`mlx/backend/metal/unary.cpp:16-96`) for ops whose output dtype
/// differs from the input dtype (`ToFP8`, `FromFP8`). `work_per_thread` follows `in_dt`.
pub fn planUnaryPair(
    op: UnaryOp,
    in_dt: ext.DType,
    out_dt: ext.DType,
    shape: []const i32,
    strides: []const i64,
    size: u64,
    data_size: u64,
    contiguous: bool,
) ext.Error!UnaryPlan {
    if (!op.supportsPair(in_dt, out_dt)) return ext.Error.InvalidDType;
    if (shape.len > ext.types.MAX_DIMS or size == 0 or data_size == 0) return ext.Error.InvalidShape;
    var plan: UnaryPlan = .{
        .op = op,
        .dt = in_dt,
        .out_dt = out_dt,
        .contiguous = contiguous,
        .large = false,
        .total = if (contiguous) data_size else size,
        .wpt = 1,
        .grid = .{ 1, 1, 1 },
    };
    var prefix: []const u8 = undefined;
    if (contiguous) {
        plan.large = data_size > std.math.maxInt(u32);
        plan.wpt = if (data_size < 1 << 16) 1 else @max(1, 8 / @as(u32, @intCast(in_dt.byteSize())));
        prefix = if (plan.large) "v2" else if (plan.wpt > 1) "vn" else "v";
        if (plan.large) {
            const g = computeUnaryV2Grid(shape, strides, plan.wpt) orelse return ext.Error.InvalidShape;
            plan.grid = .{ g[0], g[1], 1 };
        } else {
            plan.grid[0] = @intCast((data_size + plan.wpt - 1) / plan.wpt);
        }
    } else {
        const c = stock_binary.collapse_contiguous_dims(shape, strides, strides, strides, std.math.maxInt(i32));
        plan.large = data_size > std.math.maxInt(i32) or size > std.math.maxInt(i32);
        plan.wpt = if (plan.large) 4 else 1;
        prefix = if (plan.large) "gn4large" else "gn1";
        const nd = c.ndim;
        const dim0: u64 = if (nd > 0) @intCast(c.shape[nd - 1]) else 1;
        const dim1: u64 = if (nd > 1) @intCast(c.shape[nd - 2]) else 1;
        plan.grid = .{
            @intCast((dim0 + plan.wpt - 1) / plan.wpt),
            @intCast(dim1),
            std.math.cast(u32, size / (dim0 * dim1)) orelse return ext.Error.InvalidShape,
        };
        // `elem_to_loc` reads `strides[ndim - 2]`; stock lets it read before the buffer (times 0) for one dimension.
        const pad: usize = if (nd < 2) 2 - nd else 0;
        plan.ndim = @intCast(nd + pad);
        @memset(plan.shape[0..pad], 1);
        @memcpy(plan.shape[pad..][0..nd], c.shape[0..nd]);
        @memcpy(plan.strides[pad..][0..nd], c.a_strides[0..nd]);
    }
    const ti = stock_binary.type_to_name(in_dt);
    const to = stock_binary.type_to_name(out_dt);
    const name = std.fmt.bufPrint(plan.fn_buf[0..47], "{s}_{s}{s}{s}", .{ prefix, @tagName(op), ti, to }) catch
        return ext.Error.InvalidShape;
    plan.fn_len = @intCast(name.len);
    return plan;
}

/// Mirrors Stock MLX 0.33.0 `get_2d_grid_dims_common(shape, strides, divisor)` for `unary_v2`.
/// When `work_per_thread == 1` (`int64`/`uint64`), `unary_v2` performs no bounds check, so this
/// either factors `shape` into an exact `(gx, gy)` with `gx * gy == total` or returns `null`
/// (refusing to launch out-of-bounds threads). When `work_per_thread > 1`, `unary_v2` guards
/// `offset + N > size`, so non-divisible shapes may round `gx` up safely within `u32` bounds.
pub fn computeUnaryV2Grid(shape: []const i32, strides: []const i64, work_per_thread: u64) ?[2]u32 {
    if (work_per_thread == 0 or shape.len != strides.len or shape.len > ext.types.MAX_DIMS) return null;
    var divided: [ext.types.MAX_DIMS]u64 = undefined;
    var rem_div: u64 = work_per_thread;
    var total: u64 = 1;
    for (shape, strides, 0..) |dim_i, st, i| {
        if (dim_i <= 0) return null;
        const dim: u64 = @intCast(dim_i);
        divided[i] = dim;
        if (st == 0) continue;
        total = std.math.mul(u64, total, dim) catch return null;
        const g = std.math.gcd(dim, rem_div);
        divided[i] = @divExact(dim, g);
        rem_div = @divExact(rem_div, g);
    }
    if (rem_div == 1) {
        var gx: u64 = 1;
        var gy: u64 = 1;
        for (divided[0..shape.len], strides) |dim, st| {
            if (st == 0) continue;
            const prod_x = std.math.mul(u64, gx, dim) catch null;
            if (prod_x != null and prod_x.? <= std.math.maxInt(u32)) {
                gx = prod_x.?;
            } else {
                gy = std.math.mul(u64, gy, dim) catch return null;
            }
        }
        if (gx > std.math.maxInt(u32) or gy > std.math.maxInt(u32)) return null;
        if (gy > gx) std.mem.swap(u64, &gx, &gy);
        const cov = std.math.mul(u64, gx * gy, work_per_thread) catch return null;
        if (cov != total) return null;
        return .{ @intCast(gx), @intCast(gy) };
    }
    // `work_per_thread > 1` (since `rem_div == 1` whenever `work_per_thread == 1`).
    var gx: u64 = 1;
    var gy: u64 = 1;
    var div_left: u64 = work_per_thread;
    for (shape, strides) |dim_i, st| {
        if (st == 0) continue;
        const dim: u64 = @intCast(dim_i);
        if (div_left % dim == 0) {
            div_left /= dim;
            continue;
        }
        const prod_x = std.math.mul(u64, gx, dim) catch null;
        if (prod_x != null and prod_x.? <= std.math.maxInt(u32)) {
            gx = prod_x.?;
        } else {
            gy = std.math.mul(u64, gy, dim) catch return null;
        }
        if (div_left > 1) {
            if (gx % div_left == 0) {
                gx /= div_left;
                div_left = 1;
            } else if (gy % div_left == 0) {
                gy /= div_left;
                div_left = 1;
            }
        }
    }
    if (div_left > 1) {
        gx = (gx + div_left - 1) / div_left;
    }
    if (gx == 0 or gy == 0 or gx > std.math.maxInt(u32) or gy > std.math.maxInt(u32)) return null;
    if (gy > gx) std.mem.swap(u64, &gx, &gy);
    const cov_elems = std.math.mul(u64, gx * gy, work_per_thread) catch return null;
    if (cov_elems < total or cov_elems > @as(u64, @intCast(std.math.maxInt(i64)))) return null;
    return .{ @intCast(gx), @intCast(gy) };
}

const Arg = enum { in, out };
const Route = enum { stock };
const Dims = struct { total: u64 };

fn dims(_: *const op_contract.Facts(Arg), d: Dims) op_contract.Error!op_contract.Need(Arg, Dims) {
    if (d.total == 0) return op_contract.Error.InvalidShape;
    return .{ .dims = d, .elems = .init(.{ .in = 1, .out = 1 }) };
}

fn kernelNamesPair(comptime op: UnaryOp, comptime in_dt: ext.DType, comptime out_dt: ext.DType) []const [:0]const u8 {
    comptime {
        const ti = stock_binary.type_to_name(in_dt);
        const to = stock_binary.type_to_name(out_dt);
        var list: []const [:0]const u8 = &.{};
        for ([_][]const u8{ "v", "v2", "gn1", "gn4large" }) |p| list = list ++ &[_][:0]const u8{p ++ "_" ++ @tagName(op) ++ ti ++ to};
        if (in_dt.byteSize() < 8) list = list ++ &[_][:0]const u8{"vn_" ++ @tagName(op) ++ ti ++ to};
        return list;
    }
}

fn contractForPair(comptime op: UnaryOp, comptime in_dt: ext.DType, comptime out_dt: ext.DType) op_contract.OpContract(Arg, Route, Dims, Dims) {
    const arg_in: op_contract.ArgContract(Route) = .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.any,
        .dtypes = op_contract.DTypeSet.only(in_dt),
        .dtype_as = null,
        .layout = .init(.{ .stock = .strided }),
        .extent = .at_least,
        .in_place_with = null,
    };
    const arg_out: op_contract.ArgContract(Route) = .{
        .role = .buffer_wo,
        .required = true,
        .rank = op_contract.Rank.any,
        .dtypes = op_contract.DTypeSet.only(out_dt),
        .dtype_as = null,
        .layout = .init(.{ .stock = .strided }),
        .extent = .at_least,
        .in_place_with = null,
    };
    return .{
        .args = .init(.{ .in = arg_in, .out = arg_out }),
        .kernels = .init(.{ .stock = kernelNamesPair(op, in_dt, out_dt) }),
        .dims = dims,
    };
}

pub fn encodeUnary(ctx: *root.Context, enc: *ext.Encoder, in: ext.Tensor, out: ext.Tensor, plan: *const UnaryPlan) ext.Error!void {
    switch (plan.op) {
        .ToFP8 => {
            if (plan.out_dt != .uint8) return ext.Error.InvalidDType;
            switch (plan.dt) {
                inline .float16, .bfloat16, .float32 => |dt| {
                    const contract = comptime contractForPair(.ToFP8, dt, .uint8);
                    const facts: op_contract.Facts(Arg) = .init(.{ .in = in.facts(), .out = out.facts() });
                    const v = try op_contract.validate(&contract, .stock, &facts, .{ .total = plan.total });
                    return dispatch(ctx, enc, in, out, plan, v.ticket());
                },
                else => return ext.Error.InvalidDType,
            }
        },
        .FromFP8 => {
            if (plan.dt != .uint8) return ext.Error.InvalidDType;
            switch (plan.out_dt) {
                inline .float16, .bfloat16, .float32 => |dt| {
                    const contract = comptime contractForPair(.FromFP8, .uint8, dt);
                    const facts: op_contract.Facts(Arg) = .init(.{ .in = in.facts(), .out = out.facts() });
                    const v = try op_contract.validate(&contract, .stock, &facts, .{ .total = plan.total });
                    return dispatch(ctx, enc, in, out, plan, v.ticket());
                },
                else => return ext.Error.InvalidDType,
            }
        },
        inline else => |op| switch (plan.dt) {
            inline else => |dt| {
                if (comptime !op.supports(dt)) return ext.Error.InvalidDType;
                @setEvalBranchQuota(100_000);
                const contract = comptime contractForPair(op, dt, dt);
                const facts: op_contract.Facts(Arg) = .init(.{ .in = in.facts(), .out = out.facts() });
                const v = try op_contract.validate(&contract, .stock, &facts, .{ .total = plan.total });
                return dispatch(ctx, enc, in, out, plan, v.ticket());
            },
        },
    }
}

fn dispatch(ctx: *root.Context, enc: *ext.Encoder, in: ext.Tensor, out: ext.Tensor, plan: *const UnaryPlan, ticket: anytype) ext.Error!void {
    const pso = try ctx.pipelines.getOrCompileStaticFc(
        ctx.dev,
        .msl,
        metal_units.get(if (plan.op.isFusedExtra()) .kg_ops_mlx_compiled_extra else if (plan.op.isFusedCompiled()) .kg_ops_mlx_compiled_act else .kg_ops_mlx_all_unary).source,
        plan.fnNameZ(),
        if (plan.op.isFusedCompiled()) .mlx_safe else .mlx_stock,
        &.none,
    );
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(in, 0);
    try enc.setTensor(out, 1);
    if (!plan.contiguous) {
        try enc.setBytes(@ptrCast(&plan.shape), plan.ndim * @sizeOf(i32), 2);
        try enc.setBytes(@ptrCast(&plan.strides), plan.ndim * @sizeOf(i64), 3);
        var nd: i32 = @intCast(plan.ndim);
        try enc.setValue(i32, &nd, 4);
        try enc.launchThreads(ticket, plan.grid, stock_binary.get_block_dims_common(plan.grid[0], plan.grid[1], plan.grid[2], 10));
        return;
    }
    if (plan.large) {
        var sz: i64 = @intCast(plan.total);
        try enc.setValue(i64, &sz, 2);
    } else {
        var sz: u32 = @intCast(plan.total);
        try enc.setValue(u32, &sz, 2);
    }
    try enc.launchThreads(ticket, plan.grid, .{ @min(plan.grid[0], pso.max_tg_threads), 1, 1 });
}
