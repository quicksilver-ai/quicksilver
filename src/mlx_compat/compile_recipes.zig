// SPDX-License-Identifier: Apache-2.0
//! The operations that MLX 0.33.0 builds for each exported function (#1351).
//!
//! Only `compile_trace` uses them, inside compiled functions, because they decide what MLX fuses with what and which shapes a
//! shapeless function takes. A direct call keeps its own kernel. Every recorded function is in `operations`, if it is one
//! operation that never shares a kernel, or has a recipe here with its name; `compile_trace` refuses to build otherwise.
//! The recipes follow their namesakes in `mlx/ops.cpp`, `random.cpp`, `linalg.cpp` and `fft.cpp`.

const std = @import("std");
const m = @import("mlx.zig");
const compile_trace = @import("compile_trace.zig");
const host_libm = @import("host_libm.zig");
const h = m.compile_host;
const declared = compile_trace.declared;
const Trace = compile_trace.Trace;
const Node = compile_trace.Node;
const Result = compile_trace.Result;
const Primitive = compile_trace.Primitive;

const mlx_array = m.mlx_array;
const mlx_vector_array = m.mlx_vector_array;
const mlx_stream = m.mlx_stream;
const Dtype = m.mlx_dtype;
const Ints = ?[*]const c_int;
const NONE: mlx_array = .{ .ctx = null };
const MAX_DIMS = h.MAX_DIMS;

/// Functions that are one operation with a kernel of its own. The name is that of the first primitive without a shape rule, if
/// MLX builds several, since that one refuses a shapeless call.
pub const operations = .{
    .{ .AddMM, .{} },
    .{ .Arange, .{"mlx_arange"} },
    .{ .ArgPartition, .{"mlx_argpartition_axis"} },
    .{ .ArgReduce, .{ "mlx_argmax", "mlx_argmin", "mlx_argmax_axis", "mlx_argmin_axis" } },
    .{ .ArgSort, .{"mlx_argsort_axis"} },
    .{ .AsStrided, .{"mlx_as_strided"} },
    .{ .Contiguous, .{"mlx_contiguous"} },
    .{ .Depends, .{"mlx_depends"} },
    .{ .ExpandDims, .{ "mlx_expand_dims", "mlx_expand_dims_axes" } },
    .{ .FFT, .{ "mlx_fft_fftn", "mlx_fft_ifftn", "mlx_fft_rfftn", "mlx_fft_irfftn" } },
    .{ .Flatten, .{"mlx_flatten"} },
    .{ .Full, .{ "mlx_ones", "mlx_ones_like", "mlx_ones_like_dtype", "mlx_zeros", "mlx_zeros_like", "mlx_zeros_like_dtype", "qs_mlx_empty_exact" } },
    .{ .Gather, .{"mlx_gather"} },
    .{ .GatherAxis, .{"mlx_take_along_axis"} },
    .{ .GatherQQMM, .{"mlx_gather_qqmm"} },
    .{ .QQMatmul, .{"mlx_qqmm"} },
    .{ .Partition, .{"mlx_partition_axis"} },
    .{ .RandomBits, .{} },
    .{ .Reshape, .{ "mlx_atleast_1d", "mlx_atleast_2d", "mlx_atleast_3d", "mlx_einsum" } },
    .{ .Scan, .{ "mlx_cummax", "mlx_cummax_axis", "mlx_cummin", "mlx_cummin_axis" } },
    .{ .Scatter, .{ "mlx_eye", "mlx_identity", "mlx_unique" } },
    .{ .Slice, .{ "mlx_slice", "mlx_flip", "mlx_flip_axes", "mlx_flip_axis", "mlx_topk", "mlx_topk_axis" } },
    .{ .DynamicSlice, .{"mlx_slice_dynamic"} },
    .{ .Sort, .{"mlx_sort_axis"} },
    .{ .Split, .{ "mlx_split", "mlx_split_sections", "mlx_roll", "mlx_roll_axes", "mlx_roll_axis", "mlx_fft_fftshift", "mlx_fft_ifftshift" } },
    .{ .Transpose, .{ "mlx_transpose", "mlx_transpose_axes", "mlx_swapaxes", "mlx_matrix_transpose" } },
    .{ .Unflatten, .{} },
    .{ .View, .{"mlx_view"} },
    .{ .QRF, .{"mlx_linalg_qr"} },
    .{ .SVD, .{ "mlx_linalg_svd", "mlx_linalg_pinv" } },
    .{ .Inverse, .{ "mlx_linalg_inv", "mlx_linalg_tri_inv", "mlx_linalg_cholesky_inv", "mlx_linalg_solve_triangular" } },
    .{ .Cholesky, .{"mlx_linalg_cholesky"} },
    .{ .Eig, .{ "mlx_linalg_eig", "mlx_linalg_eigvals" } },
    .{ .Eigh, .{ "mlx_linalg_eigh", "mlx_linalg_eigvalsh" } },
    .{ .LUF, .{ "mlx_linalg_lu", "mlx_linalg_lu_factor", "mlx_linalg_solve", "mlx_linalg_det", "mlx_linalg_slogdet" } },
    .{ .Custom, .{
        "mlx_quantize",                "mlx_dequantize",                        "mlx_fast_cross_entropy",
        "mlx_fast_gated_delta_update", "mlx_fast_gated_delta_update_states",    "mlx_fast_rope",
        "mlx_fast_rope_dynamic",       "mlx_fast_scaled_dot_product_attention", "mlx_fast_scaled_dot_product_attention_window",
        "mlx_from_fp8",                "mlx_to_fp8",
    } },
    // Not in MLX.
    .{ .Custom, .{ "mlx_embed_take_tile", "mlx_empty", "qsAllocUninit", "qsGemmNtWiden", "qsRowQmv", "qsSliceUpdateDonate", "testRunBlockedSdpaD512", "testRunGatedDeltaNonNax" } },
    // MLX's CustomKernel has no shape rule.
    .{ .CustomTransforms, .{"mlx_fast_cuda_kernel_apply"} },
};

/// Intermediate arrays of one recipe. After a failed call the others do nothing, and `rc` is what the recipe returns.
const Ops = struct {
    t: *Trace,
    s: mlx_stream,
    rc: c_int = 0,
    made: std.ArrayListUnmanaged(*mlx_array) = .empty,
    /// What `next` gives when there is no memory; `rc` is set then.
    nowhere: mlx_array = NONE,

    fn deinit(self: *Ops) void {
        for (self.made.items) |a| _ = m.mlx_array_free(a.*);
        _ = m.mlx_array_free(self.nowhere);
    }

    fn arena(self: *const Ops) std.mem.Allocator {
        return self.t.graph.arena;
    }

    /// A handle for a result. It stays where it is until `deinit`.
    fn next(self: *Ops) *mlx_array {
        return self.tryNext() catch {
            self.rc = m.failErr("out of memory");
            return &self.nowhere;
        };
    }
    fn tryNext(self: *Ops) !*mlx_array {
        const out = try self.arena().create(mlx_array);
        out.* = NONE;
        try self.made.append(self.arena(), out);
        return out;
    }

    /// Calls an exported function and records what MLX builds for it. The result and the stream are not in `args`.
    fn do(self: *Ops, comptime name: []const u8, args: anytype) mlx_array {
        if (self.rc != 0) return NONE;
        const out = self.next();
        const impl = declared(m, name);
        var full: std.meta.ArgsTuple(@TypeOf(impl)) = undefined;
        full[0] = out;
        inline for (args, 1..) |a, i| full[i] = a;
        full[args.len + 1] = self.s;
        self.rc = self.t.recordInner(name, impl, full);
        return out.*;
    }

    fn one(self: *Ops, comptime impl: anytype, args: std.meta.ArgsTuple(@TypeOf(impl)), node: Node) void {
        if (self.rc == 0) self.rc = self.t.call(impl, args, node);
    }

    fn astype(self: *Ops, a: mlx_array, dt: Dtype) mlx_array {
        if (self.rc != 0 or !h.isArray(a) or dtypeOf(a) == dt) return a;
        const out = self.next();
        self.one(m.mlx_astype, .{ out, a, dt, self.s }, .{ .primitive = .AsType });
        return out.*;
    }

    /// `array(value, dt)`: a constant.
    fn num(self: *Ops, value: f64, dt: Dtype) mlx_array {
        if (self.rc != 0) return NONE;
        const out = self.next();
        out.* = h.scalarArray(value, dt);
        if (out.ctx == null) self.rc = m.failErr("out of memory");
        return out.*;
    }

    fn promote(self: *Ops, comptime N: usize, arrays: *[N]mlx_array) Dtype {
        var dt = dtypeOf(arrays[0]);
        for (arrays[1..]) |a| dt = h.promote(dt, dtypeOf(a));
        for (arrays) |*a| a.* = self.astype(a.*, dt);
        return dt;
    }

    /// `broadcast_arrays`. In a shapeless trace each array goes through a `Broadcast` that reads the others, for their shape.
    fn broadcast(self: *Ops, arrays: []mlx_array) void {
        if (self.rc != 0 or arrays.len < 2) return;
        const shape = h.commonShape(arrays) orelse return; // the operation itself refuses them
        if (!self.t.shapeless) {
            for (arrays) |*a| {
                if (std.mem.eql(i32, h.shapeOf(a.*), shape.slice())) continue;
                const out = self.next();
                self.one(m.mlx_broadcast_to, .{ out, a.*, shape.slice().ptr, shape.slice().len, self.s }, .{ .primitive = .Broadcast });
                a.* = out.*;
            }
            return;
        }
        self.broadcastShapeless(arrays) catch {
            self.rc = m.failErr("out of memory");
        };
    }

    fn broadcastShapeless(self: *Ops, arrays: []mlx_array) !void {
        const from = try self.arena().dupe(mlx_array, arrays);
        const for_shape = try self.arena().alloc(mlx_array, arrays.len);
        const in = try self.arena().alloc(mlx_array, arrays.len);
        for (from, for_shape) |a, *sg| {
            const out = self.next();
            self.one(m.mlx_stop_gradient, .{ out, a, self.s }, .{ .primitive = .StopGradient });
            sg.* = out.*;
        }
        for (arrays, 0..) |*a, i| {
            in[0] = from[i];
            var n: usize = 1;
            for (for_shape, 0..) |sg, j| if (j != i) {
                in[n] = sg;
                n += 1;
            };
            var vec = h.borrowedVector(in[0..n]);
            const out = self.next();
            self.one(broadcastFirst, .{ out, .{ .ctx = @ptrCast(&vec) }, self.s }, .{ .primitive = .Broadcast });
            a.* = out.*;
        }
    }

    fn give(self: *Ops, res: *mlx_array, a: mlx_array) c_int {
        return if (self.rc != 0) self.rc else m.mlx_array_set(res, a);
    }
};

/// The first array in the shape that all of them have together.
fn broadcastFirst(res: *mlx_array, arrays: mlx_vector_array, s: mlx_stream) callconv(.c) c_int {
    const items = h.vectorItems(arrays);
    const shape = h.commonShape(items) orelse return m.failErr("[broadcast_shapes] Shapes cannot be broadcast.");
    return m.mlx_broadcast_to(res, items[0], shape.slice().ptr, shape.slice().len, s);
}

fn dtypeOf(a: mlx_array) Dtype {
    return if (h.isArray(a)) m.mlx_array_dtype(a) else .float32;
}

fn floating(dt: Dtype) Dtype {
    return if (h.isInexact(dt)) dt else .float32;
}

fn sizeOf(a: mlx_array) u64 {
    var n: u64 = 1;
    for (h.shapeOf(a)) |d| n *= @intCast(d);
    return n;
}

fn allAxes(buf: *[MAX_DIMS]c_int, a: mlx_array) usize {
    const nd = h.shapeOf(a).len;
    for (buf[0..nd], 0..) |*x, i| x.* = @intCast(i);
    return nd;
}

fn axisOf(axis: c_int, nd: usize) usize {
    return @intCast(if (axis < 0) axis + @as(c_int, @intCast(nd)) else axis);
}

const Unary = fn (*Trace, *mlx_array, mlx_array, mlx_stream) c_int;

const Cast = enum { as_is, to_float, to_bool };

fn unary(comptime impl: anytype, comptime node: Node, comptime cast: Cast) Unary {
    return struct {
        fn f(t: *Trace, res: *mlx_array, a: mlx_array, s: mlx_stream) c_int {
            var o: Ops = .{ .t = t, .s = s };
            defer o.deinit();
            const x = switch (cast) {
                .as_is => a,
                .to_float => o.astype(a, floating(dtypeOf(a))),
                .to_bool => o.astype(a, .bool_),
            };
            o.one(impl, .{ res, x, s }, node);
            return o.rc;
        }
    }.f;
}

const Binary = fn (*Trace, *mlx_array, mlx_array, mlx_array, mlx_stream) c_int;

fn binary(comptime impl: anytype, comptime node: Node, comptime cast: Cast) Binary {
    return struct {
        fn f(t: *Trace, res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) c_int {
            var o: Ops = .{ .t = t, .s = s };
            defer o.deinit();
            const both = h.promote(dtypeOf(a), dtypeOf(b));
            const dt = switch (cast) {
                .as_is => both,
                .to_float => floating(both),
                .to_bool => .bool_,
            };
            var in = [2]mlx_array{ o.astype(a, dt), o.astype(b, dt) };
            o.broadcast(&in);
            o.one(impl, .{ res, in[0], in[1], s }, node);
            return o.rc;
        }
    }.f;
}

pub const mlx_exp = unary(m.mlx_exp, .{ .primitive = .Exp }, .to_float);
pub const mlx_log1p = unary(m.mlx_log1p, .{ .primitive = .Log1p }, .to_float);
pub const mlx_tanh = unary(m.mlx_tanh, .{ .primitive = .Tanh }, .to_float);
pub const mlx_cos = unary(m.mlx_cos, .{ .primitive = .Cos }, .to_float);
pub const mlx_sin = unary(m.mlx_sin, .{ .primitive = .Sin }, .to_float);
pub const mlx_tan = unary(m.mlx_tan, .{ .primitive = .Tan }, .to_float);
pub const mlx_erf = unary(m.mlx_erf, .{ .primitive = .Erf }, .to_float);
pub const mlx_erfinv = unary(m.mlx_erfinv, .{ .primitive = .ErfInv }, .to_float);
pub const mlx_expm1 = unary(m.mlx_expm1, .{ .primitive = .Expm1 }, .to_float);
pub const mlx_arcsin = unary(m.mlx_arcsin, .{ .primitive = .ArcSin }, .to_float);
pub const mlx_arccos = unary(m.mlx_arccos, .{ .primitive = .ArcCos }, .to_float);
pub const mlx_arctan = unary(m.mlx_arctan, .{ .primitive = .ArcTan }, .to_float);
pub const mlx_sinh = unary(m.mlx_sinh, .{ .primitive = .Sinh }, .to_float);
pub const mlx_cosh = unary(m.mlx_cosh, .{ .primitive = .Cosh }, .to_float);
pub const mlx_arcsinh = unary(m.mlx_arcsinh, .{ .primitive = .ArcSinh }, .to_float);
pub const mlx_arccosh = unary(m.mlx_arccosh, .{ .primitive = .ArcCosh }, .to_float);
pub const mlx_arctanh = unary(m.mlx_arctanh, .{ .primitive = .ArcTanh }, .to_float);
pub const mlx_sigmoid = unary(m.mlx_sigmoid, .{ .primitive = .Sigmoid }, .to_float);
pub const mlx_log = unary(m.mlx_log, .{ .primitive = .Log, .name = "Log" }, .to_float);
pub const mlx_log2 = unary(m.mlx_log2, .{ .primitive = .Log, .name = "Log2" }, .to_float);
pub const mlx_log10 = unary(m.mlx_log10, .{ .primitive = .Log, .name = "Log10" }, .to_float);
pub const mlx_sqrt = unary(m.mlx_sqrt, .{ .primitive = .Sqrt, .name = "Sqrt" }, .to_float);
pub const mlx_rsqrt = unary(m.mlx_rsqrt, .{ .primitive = .Sqrt, .name = "Rsqrt" }, .to_float);
pub const mlx_sign = unary(m.mlx_sign, .{ .primitive = .Sign }, .as_is);
pub const mlx_negative = unary(m.mlx_negative, .{ .primitive = .Negative }, .as_is);
pub const mlx_square = unary(m.mlx_square, .{ .primitive = .Square }, .as_is);
pub const mlx_floor = unary(m.mlx_floor, .{ .primitive = .Floor }, .as_is);
pub const mlx_ceil = unary(m.mlx_ceil, .{ .primitive = .Ceil }, .as_is);
pub const mlx_stop_gradient = unary(m.mlx_stop_gradient, .{ .primitive = .StopGradient }, .as_is);
pub const mlx_copy = unary(m.mlx_copy, .{ .primitive = .Copy }, .as_is);
pub const mlx_logical_not = unary(m.mlx_logical_not, .{ .primitive = .LogicalNot }, .to_bool);

pub const mlx_add = binary(m.mlx_add, .{ .primitive = .Add }, .as_is);
pub const mlx_subtract = binary(m.mlx_subtract, .{ .primitive = .Subtract }, .as_is);
pub const mlx_multiply = binary(m.mlx_multiply, .{ .primitive = .Multiply }, .as_is);
pub const mlx_divide = binary(m.mlx_divide, .{ .primitive = .Divide }, .to_float);
pub const mlx_maximum = binary(m.mlx_maximum, .{ .primitive = .Maximum }, .as_is);
pub const mlx_minimum = binary(m.mlx_minimum, .{ .primitive = .Minimum }, .as_is);
pub const mlx_logaddexp = binary(m.mlx_logaddexp, .{ .primitive = .LogAddExp }, .to_float);
pub const mlx_floor_divide = binary(m.mlx_floor_divide, .{ .primitive = .FloorDivide }, .as_is);
pub const mlx_remainder = binary(m.mlx_remainder, .{ .primitive = .Remainder }, .as_is);
pub const mlx_arctan2 = binary(m.mlx_arctan2, .{ .primitive = .ArcTan2 }, .to_float);
pub const mlx_not_equal = binary(m.mlx_not_equal, .{ .primitive = .NotEqual }, .as_is);
pub const mlx_greater = binary(m.mlx_greater, .{ .primitive = .Greater }, .as_is);
pub const mlx_greater_equal = binary(m.mlx_greater_equal, .{ .primitive = .GreaterEqual }, .as_is);
pub const mlx_less = binary(m.mlx_less, .{ .primitive = .Less }, .as_is);
pub const mlx_less_equal = binary(m.mlx_less_equal, .{ .primitive = .LessEqual }, .as_is);
pub const mlx_logical_and = binary(m.mlx_logical_and, .{ .primitive = .LogicalAnd }, .to_bool);
pub const mlx_logical_or = binary(m.mlx_logical_or, .{ .primitive = .LogicalOr }, .to_bool);
pub const mlx_equal = binary(m.mlx_equal, .{ .primitive = .Equal, .name = "Equal" }, .as_is);
pub const mlx_bitwise_and = binary(m.mlx_bitwise_and, .{ .primitive = .BitwiseBinary, .name = "BitwiseAnd" }, .as_is);
pub const mlx_bitwise_or = binary(m.mlx_bitwise_or, .{ .primitive = .BitwiseBinary, .name = "BitwiseOr" }, .as_is);
pub const mlx_bitwise_xor = binary(m.mlx_bitwise_xor, .{ .primitive = .BitwiseBinary, .name = "BitwiseXor" }, .as_is);

/// Unlike the others, `power` broadcasts only arrays of different shapes, which shows in a shapeless trace.
pub fn mlx_power(t: *Trace, res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    var in = [2]mlx_array{ a, b };
    _ = o.promote(2, &in);
    if (!std.mem.eql(i32, h.shapeOf(a), h.shapeOf(b))) o.broadcast(&in);
    o.one(m.mlx_power, .{ res, in[0], in[1], s }, .{ .primitive = .Power });
    return o.rc;
}

fn shift(comptime impl: anytype, comptime node: Node) Binary {
    return struct {
        fn f(t: *Trace, res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) c_int {
            var o: Ops = .{ .t = t, .s = s };
            defer o.deinit();
            var dt = h.promote(dtypeOf(a), dtypeOf(b));
            if (dt == .bool_) dt = .uint8;
            var in = [2]mlx_array{ o.astype(a, dt), o.astype(b, dt) };
            o.broadcast(&in);
            o.one(impl, .{ res, in[0], in[1], s }, node);
            return o.rc;
        }
    }.f;
}
pub const mlx_left_shift = shift(m.mlx_left_shift, .{ .primitive = .BitwiseBinary, .name = "LeftShift" });
pub const mlx_right_shift = shift(m.mlx_right_shift, .{ .primitive = .BitwiseBinary, .name = "RightShift" });

pub fn mlx_astype(t: *Trace, res: *mlx_array, a: mlx_array, dt: Dtype, s: mlx_stream) c_int {
    if (dtypeOf(a) == dt) return m.mlx_array_set(res, a);
    return t.call(m.mlx_astype, .{ res, a, dt, s }, .{ .primitive = .AsType });
}

pub fn mlx_abs(t: *Trace, res: *mlx_array, a: mlx_array, s: mlx_stream) c_int {
    if (dtypeOf(a) != .complex64) return t.call(m.mlx_abs, .{ res, a, s }, .{ .primitive = .Abs });
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const size = o.next();
    o.one(h.complexMagnitude, .{ size, a, s }, .{ .primitive = .Abs });
    return o.give(res, o.do("mlx_real", .{size.*}));
}

/// For real input the array itself, as MLX's `conjugate`, `real` and `positive`.
fn complexOnly(comptime impl: anytype, comptime p: Primitive) Unary {
    return struct {
        fn f(t: *Trace, res: *mlx_array, a: mlx_array, s: mlx_stream) c_int {
            if (dtypeOf(a) != .complex64) return m.mlx_array_set(res, a);
            return t.call(impl, .{ res, a, s }, .{ .primitive = p });
        }
    }.f;
}
pub const mlx_conjugate = complexOnly(m.mlx_conjugate, .Conjugate);
pub const mlx_real = complexOnly(m.mlx_real, .Real);

pub fn mlx_positive(_: *Trace, res: *mlx_array, a: mlx_array, _: mlx_stream) c_int {
    return m.mlx_array_set(res, a);
}

pub fn mlx_imag(t: *Trace, res: *mlx_array, a: mlx_array, s: mlx_stream) c_int {
    return t.call(m.mlx_imag, .{ res, a, s }, .{ .primitive = if (dtypeOf(a) == .complex64) .Imag else .Full });
}

pub fn mlx_bitwise_invert(t: *Trace, res: *mlx_array, a: mlx_array, s: mlx_stream) c_int {
    return t.call(m.mlx_bitwise_invert, .{ res, a, s }, .{ .primitive = if (dtypeOf(a) == .bool_) .LogicalNot else .BitwiseInvert });
}

pub fn mlx_where(t: *Trace, res: *mlx_array, c: mlx_array, x: mlx_array, y: mlx_array, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    var values = [2]mlx_array{ x, y };
    const cond = o.astype(c, .bool_);
    _ = o.promote(2, &values);
    var in = [3]mlx_array{ cond, values[0], values[1] };
    o.broadcast(&in);
    o.one(m.mlx_where, .{ res, in[0], in[1], in[2], s }, .{ .primitive = .Select });
    return o.rc;
}

pub fn mlx_clip(t: *Trace, res: *mlx_array, a: mlx_array, lo: mlx_array, hi: mlx_array, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    var x = a;
    if (h.isArray(lo)) x = o.do("mlx_maximum", .{ x, lo });
    if (h.isArray(hi)) x = o.do("mlx_minimum", .{ x, hi });
    return o.give(res, x);
}

pub fn mlx_round(t: *Trace, res: *mlx_array, a: mlx_array, decimals: c_int, s: mlx_stream) c_int {
    if (decimals == 0) return t.call(m.mlx_round, .{ res, a, 0, s }, .{ .primitive = .Round });
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const dt = floating(dtypeOf(a));
    const scale: f32 = @floatCast(host_libm.powF64(10, @floatFromInt(decimals)));
    var x = o.do("mlx_multiply", .{ a, o.num(scale, dt) });
    x = o.do("mlx_round", .{ x, 0 });
    x = o.do("mlx_multiply", .{ x, o.num(1 / scale, dt) });
    return o.give(res, o.astype(x, dtypeOf(a)));
}

fn isReal(a: mlx_array) bool {
    return h.isInexact(dtypeOf(a));
}

/// `isnan` and the like are false for integers, and the array of falses has the shape of the trace.
fn allOf(o: *Ops, a: mlx_array, value: f64) mlx_array {
    const shape = h.shapeOf(a);
    return o.do("mlx_full", .{ shape.ptr, shape.len, o.num(value, .bool_), .bool_ });
}

pub fn mlx_isnan(t: *Trace, res: *mlx_array, a: mlx_array, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    return o.give(res, if (isReal(a)) o.do("mlx_not_equal", .{ a, a }) else allOf(&o, a, 0));
}

fn isInfinity(comptime value: f64) Unary {
    return struct {
        fn f(t: *Trace, res: *mlx_array, a: mlx_array, s: mlx_stream) c_int {
            var o: Ops = .{ .t = t, .s = s };
            defer o.deinit();
            return o.give(res, if (isReal(a)) o.do("mlx_equal", .{ a, o.num(value, dtypeOf(a)) }) else allOf(&o, a, 0));
        }
    }.f;
}
pub const mlx_isposinf = isInfinity(std.math.inf(f64));
pub const mlx_isneginf = isInfinity(-std.math.inf(f64));

pub fn mlx_isinf(t: *Trace, res: *mlx_array, a: mlx_array, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    if (!isReal(a)) return o.give(res, allOf(&o, a, 0));
    if (dtypeOf(a) == .complex64) {
        const re = o.do("mlx_isinf", .{o.do("mlx_real", .{a})});
        return o.give(res, o.do("mlx_logical_or", .{ re, o.do("mlx_isinf", .{o.do("mlx_imag", .{a})}) }));
    }
    const pos = o.do("mlx_isposinf", .{a});
    return o.give(res, o.do("mlx_logical_or", .{ pos, o.do("mlx_isneginf", .{a}) }));
}

pub fn mlx_isfinite(t: *Trace, res: *mlx_array, a: mlx_array, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    if (!isReal(a)) return o.give(res, allOf(&o, a, 1));
    const inf = o.do("mlx_isinf", .{a});
    return o.give(res, o.do("mlx_logical_not", .{o.do("mlx_logical_or", .{ inf, o.do("mlx_isnan", .{a}) })}));
}

/// A constant is filled in at once. A value that the function computes is broadcast and cast first, and those operations can
/// share a kernel with the ones before them.
pub fn mlx_full(t: *Trace, res: *mlx_array, shape: Ints, n: usize, value: mlx_array, dt: Dtype, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const from = if (t.isTraced(value)) o.astype(o.do("mlx_broadcast_to", .{ value, shape, n }), dt) else value;
    o.one(m.mlx_full, .{ res, shape, n, from, dt, s }, .{ .primitive = .Full });
    return o.rc;
}
pub fn mlx_full_like(t: *Trace, res: *mlx_array, a: mlx_array, value: mlx_array, dt: Dtype, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    var in = [2]mlx_array{ a, value };
    if (t.isTraced(value)) {
        o.broadcast(&in);
        in[1] = o.astype(in[1], dt);
    }
    o.one(m.mlx_full_like, .{ res, a, in[1], dt, s }, .{ .primitive = .Full });
    return o.rc;
}

/// A kernel that says that it writes into its inputs would write into the arguments and constants of every call.
pub fn mlx_fast_metal_kernel_apply(t: *Trace, res: *mlx_vector_array, kernel: m.mlx_fast_metal_kernel, inputs: mlx_vector_array, config: m.mlx_fast_metal_kernel_config, s: mlx_stream) c_int {
    if (h.kernelWritesInputs(kernel)) return m.failErr("[compile] A kernel that writes into its inputs cannot be part of a compiled function.");
    return t.call(m.mlx_fast_metal_kernel_apply, .{ res, kernel, inputs, config, s }, .{ .primitive = .CustomTransforms });
}

pub fn mlx_nan_to_num(t: *Trace, res: *mlx_array, a: mlx_array, nan: f32, posinf: m.mlx_optional_float, neginf: m.mlx_optional_float, s: mlx_stream) c_int {
    const dt = dtypeOf(a);
    if (!h.isInexact(dt)) return m.mlx_array_set(res, a);
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const max: f64 = switch (dt) {
        .float64 => std.math.floatMax(f64),
        .float32 => std.math.floatMax(f32),
        .bfloat16 => 0x1.fep127,
        .float16 => 65504,
        else => unreachable, // the direct call has refused complex64
    };
    var out = o.do("mlx_where", .{ o.do("mlx_isnan", .{a}), o.num(nan, dt), a });
    out = o.do("mlx_where", .{ o.do("mlx_isposinf", .{a}), o.num(if (posinf.has_value) posinf.value else max, dt), out });
    out = o.do("mlx_where", .{ o.do("mlx_isneginf", .{a}), o.num(if (neginf.has_value) neginf.value else -max, dt), out });
    return o.give(res, out);
}

pub fn mlx_trunc(t: *Trace, res: *mlx_array, a: mlx_array, s: mlx_stream) c_int {
    const dt = dtypeOf(a);
    if (!h.isInexact(dt) and dt != .bool_) return m.mlx_array_set(res, a);
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const negative = o.do("mlx_less", .{ a, o.num(0, dt) });
    const up = o.do("mlx_ceil", .{a});
    return o.give(res, o.do("mlx_where", .{ negative, up, o.do("mlx_floor", .{a}) }));
}

fn scaled(comptime factor: f64) Unary {
    return struct {
        fn f(t: *Trace, res: *mlx_array, a: mlx_array, s: mlx_stream) c_int {
            var o: Ops = .{ .t = t, .s = s };
            defer o.deinit();
            return o.give(res, o.do("mlx_multiply", .{ a, o.num(factor, floating(dtypeOf(a))) }));
        }
    }.f;
}
pub const mlx_degrees = scaled(180.0 / std.math.pi);
pub const mlx_radians = scaled(std.math.pi / 180.0);

pub fn mlx_reciprocal(t: *Trace, res: *mlx_array, a: mlx_array, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    return o.give(res, o.do("mlx_divide", .{ o.num(1, floating(dtypeOf(a))), a }));
}

pub fn mlx_logical_xor(t: *Trace, res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    return o.give(res, o.do("mlx_not_equal", .{ o.astype(a, .bool_), o.astype(b, .bool_) }));
}

pub fn mlx_isclose(t: *Trace, res: *mlx_array, a: mlx_array, b: mlx_array, rtol: f64, atol: f64, equal_nan: bool, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const rhs = o.do("mlx_add", .{ o.num(atol, .float32), o.do("mlx_multiply", .{ o.num(rtol, .float32), o.do("mlx_abs", .{b}) }) });
    const lhs = o.do("mlx_abs", .{o.do("mlx_subtract", .{ a, b })});
    var out = o.do("mlx_less_equal", .{ lhs, rhs });
    const a_pos = o.do("mlx_isposinf", .{a});
    const b_pos = o.do("mlx_isposinf", .{b});
    const a_neg = o.do("mlx_isneginf", .{a});
    const b_neg = o.do("mlx_isneginf", .{b});
    const any = o.do("mlx_logical_or", .{ o.do("mlx_logical_or", .{ a_pos, a_neg }), o.do("mlx_logical_or", .{ b_pos, b_neg }) });
    const both = o.do("mlx_logical_or", .{ o.do("mlx_logical_and", .{ a_pos, b_pos }), o.do("mlx_logical_and", .{ a_neg, b_neg }) });
    out = o.do("mlx_logical_and", .{ out, o.do("mlx_logical_not", .{any}) });
    out = o.do("mlx_logical_or", .{ out, both });
    if (equal_nan) out = o.do("mlx_logical_or", .{ out, o.do("mlx_logical_and", .{ o.do("mlx_isnan", .{a}), o.do("mlx_isnan", .{b}) }) });
    return o.give(res, out);
}

pub fn mlx_allclose(t: *Trace, res: *mlx_array, a: mlx_array, b: mlx_array, rtol: f64, atol: f64, equal_nan: bool, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    return o.give(res, o.do("mlx_all", .{ o.do("mlx_isclose", .{ a, b, rtol, atol, equal_nan }), false }));
}

/// `Equal` with `equal_nan`, which no exported function has on its own.
fn equalNan(res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int {
    var parts: [3]mlx_array = @splat(NONE);
    defer for (parts) |p| {
        _ = m.mlx_array_free(p);
    };
    var both = NONE;
    defer _ = m.mlx_array_free(both);
    if (m.mlx_equal(&parts[0], a, b, s) != 0 or m.mlx_isnan(&parts[1], a, s) != 0 or m.mlx_isnan(&parts[2], b, s) != 0 or
        m.mlx_logical_and(&both, parts[1], parts[2], s) != 0) return 1; // the call that failed has given the text
    return m.mlx_logical_or(res, parts[0], both, s);
}

pub fn mlx_array_equal(t: *Trace, res: *mlx_array, a: mlx_array, b: mlx_array, equal_nan: bool, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    if (!std.mem.eql(i32, h.shapeOf(a), h.shapeOf(b))) return o.give(res, o.num(0, .bool_));
    var in = [2]mlx_array{ a, b };
    const dt = o.promote(2, &in);
    if (o.rc != 0) return o.rc;
    const eq = o.next();
    if (equal_nan and h.isInexact(dt)) {
        o.one(equalNan, .{ eq, in[0], in[1], s }, .{ .primitive = .Equal, .name = "NaNEqual" });
    } else o.one(m.mlx_equal, .{ eq, in[0], in[1], s }, .{ .primitive = .Equal, .name = "Equal" });
    return o.give(res, o.do("mlx_all", .{ eq.*, false }));
}

// ── Reductions ───────────────────────────────────────────────────────────────

/// `compute_reduce_shape`: a reduction over axes of size 1 is no operation, except in a shapeless trace.
fn reducesNothing(t: *const Trace, a: mlx_array, axes: []const c_int) bool {
    const shape = h.shapeOf(a);
    for (axes) |x| if (shape[axisOf(x, shape.len)] != 1) return false;
    return axes.len == 0 or !t.shapeless;
}

fn intSum(dt: Dtype) Dtype {
    return switch (dt) {
        .bool_, .int8, .int16, .int32 => .int32,
        .uint8, .uint16, .uint32 => .uint32,
        else => dt,
    };
}

const Reduction = enum { sum, prod, max, min, all, any };

fn reduce(comptime kind: Reduction) type {
    const impl = declared(m, "mlx_" ++ @tagName(kind) ++ "_axes");
    return struct {
        fn overAxes(t: *Trace, res: *mlx_array, a: mlx_array, axes: Ints, n: usize, keepdims: bool, s: mlx_stream) c_int {
            if (n == 0 and (kind == .sum or kind == .prod)) return m.mlx_array_set(res, a);
            const list = if (n > 0) axes.?[0..n] else &.{};
            if (!reducesNothing(t, a, list)) return t.call(impl, .{ res, a, axes, n, keepdims, s }, .{ .primitive = .Reduce });
            var o: Ops = .{ .t = t, .s = s };
            defer o.deinit();
            var x = switch (kind) {
                .sum, .prod => o.astype(a, intSum(dtypeOf(a))),
                .all, .any => o.astype(a, .bool_),
                .max, .min => a,
            };
            if (!keepdims and n > 0) x = o.do("mlx_squeeze_axes", .{ x, axes, n });
            return o.give(res, x);
        }
        fn overAxis(t: *Trace, res: *mlx_array, a: mlx_array, axis: c_int, keepdims: bool, s: mlx_stream) c_int {
            return overAxes(t, res, a, @ptrCast(&axis), 1, keepdims, s);
        }
        fn overAll(t: *Trace, res: *mlx_array, a: mlx_array, keepdims: bool, s: mlx_stream) c_int {
            var axes: [MAX_DIMS]c_int = undefined;
            const n = allAxes(&axes, a);
            return overAxes(t, res, a, &axes, n, keepdims, s);
        }
    };
}
pub const mlx_sum_axes = reduce(.sum).overAxes;
pub const mlx_sum_axis = reduce(.sum).overAxis;
pub const mlx_sum = reduce(.sum).overAll;
pub const mlx_prod_axes = reduce(.prod).overAxes;
pub const mlx_prod_axis = reduce(.prod).overAxis;
pub const mlx_prod = reduce(.prod).overAll;
pub const mlx_max_axes = reduce(.max).overAxes;
pub const mlx_max_axis = reduce(.max).overAxis;
pub const mlx_max = reduce(.max).overAll;
pub const mlx_min_axes = reduce(.min).overAxes;
pub const mlx_min_axis = reduce(.min).overAxis;
pub const mlx_min = reduce(.min).overAll;
pub const mlx_all_axes = reduce(.all).overAxes;
pub const mlx_all_axis = reduce(.all).overAxis;
pub const mlx_all = reduce(.all).overAll;
pub const mlx_any_axes = reduce(.any).overAxes;
pub const mlx_any_axis = reduce(.any).overAxis;
pub const mlx_any = reduce(.any).overAll;

/// `number_of_elements`: a constant, except in a shapeless trace.
fn countOf(o: *Ops, a: mlx_array, axes: []const c_int, inverted: bool, dt: Dtype) mlx_array {
    if (o.rc != 0) return NONE;
    if (!o.t.shapeless) {
        const shape = h.shapeOf(a);
        var n: f64 = 1;
        for (axes) |x| n *= @floatFromInt(shape[axisOf(x, shape.len)]);
        return o.num(if (inverted) 1.0 / n else n, dt);
    }
    const out = o.next();
    o.one(m.mlx_number_of_elements, .{ out, a, axes.ptr, axes.len, inverted, dt, o.s }, .{ .primitive = .NumberOfElements });
    return out.*;
}

pub fn mlx_number_of_elements(t: *Trace, res: *mlx_array, a: mlx_array, axes: Ints, n: usize, inverted: bool, dt: Dtype, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    return o.give(res, countOf(&o, a, if (n > 0) axes.?[0..n] else &.{}, inverted, dt));
}

pub fn mlx_mean_axes(t: *Trace, res: *mlx_array, a: mlx_array, axes: Ints, n: usize, keepdims: bool, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const count = countOf(&o, a, if (n > 0) axes.?[0..n] else &.{}, true, floating(dtypeOf(a)));
    return o.give(res, o.do("mlx_multiply", .{ o.do("mlx_sum_axes", .{ a, axes, n, keepdims }), count }));
}

pub fn mlx_var_axes(t: *Trace, res: *mlx_array, a: mlx_array, axes: Ints, n: usize, keepdims: bool, ddof: c_int, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const list = if (n > 0) axes.?[0..n] else &.{};
    const is_complex = dtypeOf(a) == .complex64;
    const dt: Dtype = if (is_complex) .float32 else floating(dtypeOf(a));
    const d = o.do("mlx_subtract", .{ a, o.do("mlx_mean_axes", .{ a, axes, n, true }) });
    const sq = if (is_complex) o.do("mlx_real", .{o.do("mlx_multiply", .{ d, o.do("mlx_conjugate", .{d}) })}) else o.do("mlx_square", .{d});
    const v = o.do("mlx_sum_axes", .{ sq, axes, n, keepdims });
    if (ddof == 0) return o.give(res, o.do("mlx_multiply", .{ v, countOf(&o, a, list, true, dt) }));
    const left = o.do("mlx_subtract", .{ countOf(&o, a, list, false, dt), o.num(@floatFromInt(ddof), dt) });
    return o.give(res, o.do("mlx_divide", .{ v, o.do("mlx_maximum", .{ left, o.num(0, dt) }) }));
}

pub fn mlx_std_axes(t: *Trace, res: *mlx_array, a: mlx_array, axes: Ints, n: usize, keepdims: bool, ddof: c_int, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    return o.give(res, o.do("mlx_sqrt", .{o.do("mlx_var_axes", .{ a, axes, n, keepdims, ddof })}));
}

pub fn mlx_mean_axis(t: *Trace, res: *mlx_array, a: mlx_array, axis: c_int, keepdims: bool, s: mlx_stream) c_int {
    return mlx_mean_axes(t, res, a, @ptrCast(&axis), 1, keepdims, s);
}
pub fn mlx_mean(t: *Trace, res: *mlx_array, a: mlx_array, keepdims: bool, s: mlx_stream) c_int {
    var axes: [MAX_DIMS]c_int = undefined;
    const n = allAxes(&axes, a);
    return mlx_mean_axes(t, res, a, &axes, n, keepdims, s);
}

fn spread(comptime overAxes: anytype) type {
    return struct {
        fn overAxis(t: *Trace, res: *mlx_array, a: mlx_array, axis: c_int, keepdims: bool, ddof: c_int, s: mlx_stream) c_int {
            return overAxes(t, res, a, @ptrCast(&axis), 1, keepdims, ddof, s);
        }
        fn overAll(t: *Trace, res: *mlx_array, a: mlx_array, keepdims: bool, ddof: c_int, s: mlx_stream) c_int {
            var axes: [MAX_DIMS]c_int = undefined;
            const n = allAxes(&axes, a);
            return overAxes(t, res, a, &axes, n, keepdims, ddof, s);
        }
    };
}
pub const mlx_var_axis = spread(mlx_var_axes).overAxis;
pub const mlx_var = spread(mlx_var_axes).overAll;
pub const mlx_std_axis = spread(mlx_std_axes).overAxis;
pub const mlx_std = spread(mlx_std_axes).overAll;

pub fn mlx_count_nonzero_axes(t: *Trace, res: *mlx_array, a: mlx_array, axes: Ints, n: usize, keepdims: bool, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const nz = o.astype(o.do("mlx_not_equal", .{ a, o.num(0, dtypeOf(a)) }), .int32);
    return o.give(res, o.do("mlx_sum_axes", .{ nz, axes, n, keepdims }));
}
pub fn mlx_count_nonzero_axis(t: *Trace, res: *mlx_array, a: mlx_array, axis: c_int, keepdims: bool, s: mlx_stream) c_int {
    return mlx_count_nonzero_axes(t, res, a, @ptrCast(&axis), 1, keepdims, s);
}
pub fn mlx_count_nonzero(t: *Trace, res: *mlx_array, a: mlx_array, keepdims: bool, s: mlx_stream) c_int {
    var axes: [MAX_DIMS]c_int = undefined;
    const n = allAxes(&axes, a);
    return mlx_count_nonzero_axes(t, res, a, &axes, n, keepdims, s);
}

/// Whether `softmax` and `logsumexp` have one kernel for these axes.
fn endsInLastAxis(a: mlx_array, axes: []const c_int) bool {
    const shape = h.shapeOf(a);
    if (axes.len == 0 or dtypeOf(a) == .complex64) return false;
    const last = axes[axes.len - 1];
    if (last != -1 and last != @as(c_int, @intCast(shape.len)) - 1) return false;
    for (axes[0 .. axes.len - 1], axes[1..]) |x, after| if (x + 1 != after or shape[axisOf(x, shape.len)] != 1) return false;
    return true;
}

pub fn mlx_softmax_axes(t: *Trace, res: *mlx_array, a: mlx_array, axes: Ints, n: usize, precise: bool, s: mlx_stream) c_int {
    if (sizeOf(a) == 0) return m.mlx_array_set(res, a);
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const dt = dtypeOf(a);
    if (endsInLastAxis(a, if (n > 0) axes.?[0..n] else &.{})) {
        o.one(m.mlx_softmax_axes, .{ res, o.astype(a, floating(dt)), axes, n, precise, s }, .{ .primitive = .Softmax });
        return o.rc;
    }
    const in = if (precise and dt != .complex64) o.astype(a, .float32) else a;
    const max = o.do("mlx_stop_gradient", .{o.do("mlx_max_axes", .{ in, axes, n, true })});
    const ex = o.do("mlx_exp", .{o.do("mlx_subtract", .{ in, max })});
    return o.give(res, o.astype(o.do("mlx_divide", .{ ex, o.do("mlx_sum_axes", .{ ex, axes, n, true }) }), dt));
}
pub fn mlx_softmax_axis(t: *Trace, res: *mlx_array, a: mlx_array, axis: c_int, precise: bool, s: mlx_stream) c_int {
    return mlx_softmax_axes(t, res, a, @ptrCast(&axis), 1, precise, s);
}
pub fn mlx_softmax(t: *Trace, res: *mlx_array, a: mlx_array, precise: bool, s: mlx_stream) c_int {
    var axes: [MAX_DIMS]c_int = undefined;
    const n = allAxes(&axes, a);
    return mlx_softmax_axes(t, res, a, &axes, n, precise, s);
}

pub fn mlx_logsumexp_axes(t: *Trace, res: *mlx_array, a: mlx_array, axes: Ints, n: usize, keepdims: bool, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    if (endsInLastAxis(a, if (n > 0) axes.?[0..n] else &.{})) {
        const out = o.next();
        o.one(m.mlx_logsumexp_axes, .{ out, o.astype(a, floating(dtypeOf(a))), axes, n, true, s }, .{ .primitive = .LogSumExp });
        return o.give(res, if (keepdims) out.* else o.do("mlx_squeeze_axes", .{ out.*, axes, n }));
    }
    var max = o.do("mlx_stop_gradient", .{o.do("mlx_max_axes", .{ a, axes, n, true })});
    var out = o.do("mlx_log", .{o.do("mlx_sum_axes", .{ o.do("mlx_exp", .{o.do("mlx_subtract", .{ a, max })}), axes, n, keepdims })});
    if (o.rc != 0) return o.rc;
    const shape = h.shapeOf(out);
    out = o.do("mlx_add", .{ out, o.do("mlx_reshape", .{ max, shape.ptr, shape.len }) });
    if (!keepdims) max = o.do("mlx_squeeze_axes", .{ max, axes, n });
    return o.give(res, o.do("mlx_where", .{ o.do("mlx_isinf", .{max}), max, out }));
}
pub fn mlx_logsumexp_axis(t: *Trace, res: *mlx_array, a: mlx_array, axis: c_int, keepdims: bool, s: mlx_stream) c_int {
    return mlx_logsumexp_axes(t, res, a, @ptrCast(&axis), 1, keepdims, s);
}
pub fn mlx_logsumexp(t: *Trace, res: *mlx_array, a: mlx_array, keepdims: bool, s: mlx_stream) c_int {
    var axes: [MAX_DIMS]c_int = undefined;
    const n = allAxes(&axes, a);
    return mlx_logsumexp_axes(t, res, a, &axes, n, keepdims, s);
}

pub fn mlx_median_axes(t: *Trace, res: *mlx_array, a: mlx_array, axes: Ints, n: usize, keepdims: bool, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const shape = h.shapeOf(a);
    const dt = floating(dtypeOf(a));
    var is_reduced: [MAX_DIMS]bool = @splat(false);
    for (if (n > 0) axes.?[0..n] else &.{}) |x| is_reduced[axisOf(x, shape.len)] = true;
    var order: [MAX_DIMS]c_int = undefined;
    var sorted: [MAX_DIMS]c_int = undefined;
    var kept: usize = 0;
    var gone: usize = 0;
    for (0..shape.len) |i| if (!is_reduced[i]) {
        order[kept] = @intCast(i);
        kept += 1;
    };
    for (0..shape.len) |i| if (is_reduced[i]) {
        order[kept + gone] = @intCast(i);
        sorted[gone] = @intCast(i);
        gone += 1;
    };
    const flat = o.do("mlx_flatten", .{ o.do("mlx_transpose_axes", .{ a, &order, shape.len }), @as(c_int, @intCast(kept)), @as(c_int, @intCast(shape.len)) });
    const in_order = o.do("mlx_sort_axis", .{ flat, -1 });
    if (o.rc != 0) return o.rc;
    const full = h.shapeOf(in_order);
    const size = full[full.len - 1];
    const Part = struct {
        fn at(ops: *Ops, x: mlx_array, dims: []const i32, i: c_int, to: Dtype) mlx_array {
            var start: [MAX_DIMS]c_int = @splat(0);
            var stop: [MAX_DIMS]c_int = undefined;
            const ones: [MAX_DIMS]c_int = @splat(1);
            @memcpy(stop[0..dims.len], dims);
            start[dims.len - 1] = i;
            stop[dims.len - 1] = i + 1;
            return ops.astype(ops.do("mlx_slice", .{ x, &start, dims.len, &stop, dims.len, &ones, dims.len }), to);
        }
    };
    const middle = @divTrunc(size, 2);
    var out = Part.at(&o, in_order, full, middle, dt);
    if (@mod(size, 2) == 0) out = o.do("mlx_multiply", .{ o.do("mlx_add", .{ out, Part.at(&o, in_order, full, middle - 1, dt) }), o.num(0.5, dt) });
    if (isReal(a)) out = o.do("mlx_where", .{ o.do("mlx_any_axis", .{ o.do("mlx_isnan", .{flat}), -1, true }), o.num(std.math.nan(f64), dt), out });
    out = o.do("mlx_squeeze_axis", .{ out, -1 });
    if (keepdims) out = o.do("mlx_expand_dims_axes", .{ out, &sorted, gone });
    return o.give(res, out);
}
pub fn mlx_median_axis(t: *Trace, res: *mlx_array, a: mlx_array, axis: c_int, keepdims: bool, s: mlx_stream) c_int {
    return mlx_median_axes(t, res, a, @ptrCast(&axis), 1, keepdims, s);
}
pub fn mlx_median(t: *Trace, res: *mlx_array, a: mlx_array, keepdims: bool, s: mlx_stream) c_int {
    var axes: [MAX_DIMS]c_int = undefined;
    const n = allAxes(&axes, a);
    return mlx_median_axes(t, res, a, &axes, n, keepdims, s);
}

fn scan(comptime kind: []const u8) type {
    return struct {
        fn overAxis(t: *Trace, res: *mlx_array, a: mlx_array, axis: c_int, reverse: bool, inclusive: bool, dt: m.mlx_optional_dtype, s: mlx_stream) c_int {
            var o: Ops = .{ .t = t, .s = s };
            defer o.deinit();
            const x = if (dt.has_value) o.astype(a, dt.value) else a;
            o.one(declared(m, "mlx_" ++ kind ++ "_axis"), .{ res, x, axis, reverse, inclusive, .{}, s }, .{ .primitive = .Scan });
            return o.rc;
        }
        fn overAll(t: *Trace, res: *mlx_array, a: mlx_array, reverse: bool, inclusive: bool, dt: m.mlx_optional_dtype, s: mlx_stream) c_int {
            var o: Ops = .{ .t = t, .s = s };
            defer o.deinit();
            const flat = o.do("mlx_flatten", .{ a, 0, -1 });
            return o.give(res, o.do("mlx_" ++ kind ++ "_axis", .{ flat, 0, reverse, inclusive, dt }));
        }
    };
}
pub const mlx_cumsum_axis = scan("cumsum").overAxis;
pub const mlx_cumsum = scan("cumsum").overAll;
pub const mlx_cumprod_axis = scan("cumprod").overAxis;
pub const mlx_cumprod = scan("cumprod").overAll;

pub fn mlx_logcumsumexp_axis(t: *Trace, res: *mlx_array, a: mlx_array, axis: c_int, reverse: bool, inclusive: bool, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    o.one(m.mlx_logcumsumexp_axis, .{ res, o.astype(a, floating(dtypeOf(a))), axis, reverse, inclusive, s }, .{ .primitive = .Scan });
    return o.rc;
}
pub fn mlx_logcumsumexp(t: *Trace, res: *mlx_array, a: mlx_array, reverse: bool, inclusive: bool, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    return o.give(res, o.do("mlx_logcumsumexp_axis", .{ o.do("mlx_flatten", .{ a, 0, -1 }), 0, reverse, inclusive }));
}

// ── Shapes ───────────────────────────────────────────────────────────────────

pub fn mlx_broadcast_to(t: *Trace, res: *mlx_array, a: mlx_array, shape: Ints, n: usize, s: mlx_stream) c_int {
    if (std.mem.eql(i32, h.shapeOf(a), if (n > 0) shape.?[0..n] else &.{})) return m.mlx_array_set(res, a);
    return t.call(m.mlx_broadcast_to, .{ res, a, shape, n, s }, .{ .primitive = .Broadcast });
}

pub fn mlx_broadcast_arrays(t: *Trace, res: *mlx_vector_array, arrays: mlx_vector_array, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const items = h.vectorItems(arrays);
    const out = t.graph.arena.dupe(mlx_array, items) catch return m.failErr("out of memory");
    o.broadcast(out);
    return if (o.rc != 0) o.rc else h.setVector(res, out);
}

pub fn mlx_meshgrid(t: *Trace, res: *mlx_vector_array, arrays: mlx_vector_array, sparse: bool, indexing: ?[*:0]const u8, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const items = h.vectorItems(arrays);
    const n = items.len;
    const by_xy = std.mem.eql(u8, std.mem.span(indexing.?), "xy") and n > 1;
    var out: [MAX_DIMS]mlx_array = undefined;
    for (items, out[0..n], 0..) |a, *x, i| {
        var shape: [MAX_DIMS]c_int = @splat(1);
        const at = if (by_xy and i < 2) 1 - i else i;
        shape[at] = if (by_xy and i < 2) @intCast(sizeOf(a)) else -1;
        x.* = o.do("mlx_reshape", .{ a, &shape, n });
    }
    if (!sparse) o.broadcast(out[0..n]);
    return if (o.rc != 0) o.rc else h.setVector(res, out[0..n]);
}

pub fn mlx_reshape(t: *Trace, res: *mlx_array, a: mlx_array, shape: Ints, n: usize, s: mlx_stream) c_int {
    if (std.mem.eql(i32, h.shapeOf(a), if (n > 0) shape.?[0..n] else &.{})) return m.mlx_array_set(res, a);
    return t.call(m.mlx_reshape, .{ res, a, shape, n, s }, .{ .primitive = .Reshape });
}

pub fn mlx_unflatten(t: *Trace, res: *mlx_array, a: mlx_array, axis: c_int, shape: Ints, n: usize, s: mlx_stream) c_int {
    if (n == 1 and (shape.?[0] == -1 or !t.shapeless)) return m.mlx_array_set(res, a);
    return t.call(m.mlx_unflatten, .{ res, a, axis, shape, n, s }, .{ .primitive = .Unflatten });
}

pub fn mlx_squeeze_axes(t: *Trace, res: *mlx_array, a: mlx_array, axes: Ints, n: usize, s: mlx_stream) c_int {
    if (n == 0) return m.mlx_array_set(res, a);
    return t.call(m.mlx_squeeze_axes, .{ res, a, axes, n, s }, .{ .primitive = .Squeeze });
}
pub fn mlx_squeeze_axis(t: *Trace, res: *mlx_array, a: mlx_array, axis: c_int, s: mlx_stream) c_int {
    return mlx_squeeze_axes(t, res, a, @ptrCast(&axis), 1, s);
}
pub fn mlx_squeeze(t: *Trace, res: *mlx_array, a: mlx_array, s: mlx_stream) c_int {
    var axes: [MAX_DIMS]c_int = undefined;
    var n: usize = 0;
    for (h.shapeOf(a), 0..) |d, i| if (d == 1) {
        axes[n] = @intCast(i);
        n += 1;
    };
    return t.call(m.mlx_squeeze_axes, .{ res, a, &axes, n, s }, .{ .primitive = .Squeeze });
}

pub fn mlx_moveaxis(t: *Trace, res: *mlx_array, a: mlx_array, from: c_int, to: c_int, s: mlx_stream) c_int {
    const nd = h.shapeOf(a).len;
    if (axisOf(from, nd) == axisOf(to, nd)) return m.mlx_array_set(res, a);
    return t.call(m.mlx_moveaxis, .{ res, a, from, to, s }, .{ .primitive = .Transpose });
}

/// `sort(a)` and the like: the array in one dimension of the size at trace time.
fn flattened(comptime name: []const u8, comptime has_k: bool) type {
    return struct {
        fn plain(t: *Trace, res: *mlx_array, a: mlx_array, s: mlx_stream) c_int {
            return with(t, res, a, {}, s);
        }
        fn withK(t: *Trace, res: *mlx_array, a: mlx_array, k: c_int, s: mlx_stream) c_int {
            return with(t, res, a, k, s);
        }
        fn with(t: *Trace, res: *mlx_array, a: mlx_array, k: if (has_k) c_int else void, s: mlx_stream) c_int {
            var o: Ops = .{ .t = t, .s = s };
            defer o.deinit();
            const size: c_int = @intCast(sizeOf(a));
            const x = o.do("mlx_reshape", .{ a, @as(Ints, @ptrCast(&size)), 1 });
            return o.give(res, o.do(name, if (has_k) .{ x, k, 0 } else .{ x, 0 }));
        }
    };
}
pub const mlx_sort = flattened("mlx_sort_axis", false).plain;
pub const mlx_argsort = flattened("mlx_argsort_axis", false).plain;
pub const mlx_partition = flattened("mlx_partition_axis", true).withK;
pub const mlx_argpartition = flattened("mlx_argpartition_axis", true).withK;

pub fn mlx_repeat_axis(t: *Trace, res: *mlx_array, a: mlx_array, repeats: c_int, axis: c_int, s: mlx_stream) c_int {
    if (repeats == 1) return m.mlx_array_set(res, a);
    if (repeats == 0) return t.call(m.mlx_repeat_axis, .{ res, a, 0, axis, s }, .{ .primitive = .Full });
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const from = h.shapeOf(a);
    const ax = axisOf(axis, from.len);
    if (from.len + 1 > MAX_DIMS) return t.call(m.mlx_repeat_axis, .{ res, a, repeats, axis, s }, .{ .primitive = .Reshape });
    var wide: [MAX_DIMS]c_int = undefined;
    @memcpy(wide[0 .. ax + 1], from[0 .. ax + 1]);
    wide[ax + 1] = repeats;
    @memcpy(wide[ax + 2 .. from.len + 1], from[ax + 1 ..]);
    var shape: [MAX_DIMS]c_int = undefined;
    @memcpy(shape[0..from.len], from);
    shape[ax] *= repeats;
    const n = from.len;
    const x = o.do("mlx_broadcast_to", .{ o.do("mlx_expand_dims", .{ a, @as(c_int, @intCast(ax + 1)) }), &wide, n + 1 });
    return o.give(res, o.do("mlx_reshape", .{ x, &shape, n }));
}
pub fn mlx_repeat(t: *Trace, res: *mlx_array, a: mlx_array, repeats: c_int, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    return o.give(res, o.do("mlx_repeat_axis", .{ o.do("mlx_flatten", .{ a, 0, -1 }), repeats, 0 }));
}

pub fn mlx_tile(t: *Trace, res: *mlx_array, a: mlx_array, reps: Ints, n: usize, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const from = h.shapeOf(a);
    const nd = @max(from.len, n);
    var thin: [MAX_DIMS]c_int = undefined;
    var wide: [MAX_DIMS]c_int = undefined;
    var shape: [MAX_DIMS]c_int = undefined;
    var k: usize = 0;
    for (0..nd) |i| {
        const d = if (i + from.len >= nd) from[i + from.len - nd] else 1;
        const r = if (i + n >= nd) reps.?[i + n - nd] else 1;
        shape[i] = r * d;
        // More dimensions than an array here can have: the kernels do it as one operation.
        if (k + 2 > MAX_DIMS) return t.call(m.mlx_tile, .{ res, a, reps, n, s }, .{ .primitive = .Reshape });
        if (r != 1) {
            thin[k] = 1;
            wide[k] = r;
            k += 1;
        }
        thin[k] = d;
        wide[k] = d;
        k += 1;
    }
    const x = o.do("mlx_broadcast_to", .{ o.do("mlx_reshape", .{ a, &thin, k }), &wide, k });
    return o.give(res, o.do("mlx_reshape", .{ x, &shape, nd }));
}

pub fn mlx_take_axis(t: *Trace, res: *mlx_array, a: mlx_array, ids: mlx_array, axis: c_int, s: mlx_stream) c_int {
    if (!t.shapeless) return t.call(m.mlx_take_axis, .{ res, a, ids, axis, s }, .{ .primitive = .Gather });
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const from = h.shapeOf(a);
    const nd = from.len;
    const ax = axisOf(axis, nd);
    const n_ids = h.shapeOf(ids).len;
    var sizes: [MAX_DIMS]c_int = undefined;
    @memcpy(sizes[0..nd], from);
    sizes[ax] = 1;
    if (n_ids + nd > MAX_DIMS) return t.call(m.mlx_take_axis, .{ res, a, ids, axis, s }, .{ .primitive = .Gather });
    var vec = h.borrowedVector(&.{ids});
    const at: c_int = @intCast(ax);
    var out = o.do("mlx_gather", .{ a, mlx_vector_array{ .ctx = @ptrCast(&vec) }, @as(Ints, @ptrCast(&at)), 1, &sizes, nd });
    if (ax != 0) {
        var order: [MAX_DIMS]c_int = undefined;
        for (0..n_ids + nd) |i| order[i] = @intCast(if (i < ax) n_ids + i else if (i < ax + n_ids) i - ax else i);
        out = o.do("mlx_transpose_axes", .{ out, &order, n_ids + nd });
    }
    return o.give(res, o.do("mlx_squeeze_axis", .{ out, @as(c_int, @intCast(n_ids + ax)) }));
}
pub fn mlx_take(t: *Trace, res: *mlx_array, a: mlx_array, ids: mlx_array, s: mlx_stream) c_int {
    if (!t.shapeless) return t.call(m.mlx_take, .{ res, a, ids, s }, .{ .primitive = .Gather });
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    return o.give(res, o.do("mlx_take_axis", .{ o.do("mlx_flatten", .{ a, 0, -1 }), ids, 0 }));
}

pub fn mlx_diag(t: *Trace, res: *mlx_array, a: mlx_array, k: c_int, s: mlx_stream) c_int {
    if (h.shapeOf(a).len == 2) return mlx_diagonal(t, res, a, k, 0, 1, s);
    return t.call(m.mlx_diag, .{ res, a, k, s }, .{ .primitive = if (sizeOf(a) == 0) .Full else .Scatter });
}
/// `split`, which builds nothing for one part, and a `squeeze` of each part.
pub fn mlx_unstack_axis(t: *Trace, res: *mlx_vector_array, a: mlx_array, axis: c_int, s: mlx_stream) c_int {
    const dims = h.shapeOf(a);
    const n = dims[axisOf(axis, dims.len)];
    if (n > 1) return t.call(m.mlx_unstack_axis, .{ res, a, axis, s }, .{ .primitive = .Split });
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const parts: []const mlx_array = if (n == 0) &.{} else &.{o.do("mlx_squeeze_axis", .{ a, axis })};
    return if (o.rc != 0) o.rc else h.setVector(res, parts);
}
pub fn mlx_unstack(t: *Trace, res: *mlx_vector_array, a: mlx_array, s: mlx_stream) c_int {
    return mlx_unstack_axis(t, res, a, 0, s);
}
pub fn mlx_diagonal(t: *Trace, res: *mlx_array, a: mlx_array, offset: c_int, axis1: c_int, axis2: c_int, s: mlx_stream) c_int {
    if (!t.shapeless) return t.call(m.mlx_diagonal, .{ res, a, offset, axis1, axis2, s }, .{ .primitive = .Gather });
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const from = h.shapeOf(a);
    const ax1 = axisOf(axis1, from.len);
    const ax2 = axisOf(axis2, from.len);
    const off1 = @max(-offset, 0);
    const off2 = @max(offset, 0);
    const size = @max(@min(from[ax1] - off1, from[ax2] - off2), 0);
    var ids = [2]mlx_array{ arange(&o, off1, off1 + size, .int32), arange(&o, off2, off2 + size, .int32) };
    var vec = h.borrowedVector(&ids);
    var sizes: [MAX_DIMS]c_int = undefined;
    @memcpy(sizes[0..from.len], from);
    sizes[ax1] = 1;
    sizes[ax2] = 1;
    const axes = [2]c_int{ @intCast(ax1), @intCast(ax2) };
    const gone = [2]c_int{ @intCast(ax1 + 1), @intCast(ax2 + 1) };
    const out = o.do("mlx_gather", .{ a, mlx_vector_array{ .ctx = @ptrCast(&vec) }, &axes, 2, &sizes, from.len });
    return o.give(res, o.do("mlx_moveaxis", .{ o.do("mlx_squeeze_axes", .{ out, &gone, 2 }), 0, -1 }));
}

pub fn mlx_trace_axes(t: *Trace, res: *mlx_array, a: mlx_array, offset: c_int, axis1: c_int, axis2: c_int, dt: Dtype, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    return o.give(res, o.do("mlx_sum_axis", .{ o.astype(o.do("mlx_diagonal", .{ a, offset, axis1, axis2 }), dt), -1, false }));
}
pub fn mlx_trace(t: *Trace, res: *mlx_array, a: mlx_array, s: mlx_stream) c_int {
    return mlx_trace_axes(t, res, a, 0, 0, 1, dtypeOf(a), s);
}

fn arange(o: *Ops, start: c_int, stop: c_int, dt: Dtype) mlx_array {
    return o.do("mlx_arange", .{ @as(f64, @floatFromInt(start)), @as(f64, @floatFromInt(stop)), 1, dt });
}

pub fn mlx_tri(t: *Trace, res: *mlx_array, n: c_int, cols: c_int, k: c_int, dt: Dtype, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const l = o.do("mlx_expand_dims", .{ arange(&o, 0, n, .int32), 1 });
    const r = o.do("mlx_expand_dims", .{ arange(&o, -k, cols - k, .int32), 0 });
    return o.give(res, o.astype(o.do("mlx_greater_equal", .{ l, r }), dt));
}
pub fn mlx_tril(t: *Trace, res: *mlx_array, x: mlx_array, k: c_int, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const d = h.shapeOf(x);
    const mask = o.do("mlx_tri", .{ d[d.len - 2], d[d.len - 1], k, .bool_ });
    return o.give(res, o.do("mlx_where", .{ mask, x, o.num(0, dtypeOf(x)) }));
}
pub fn mlx_triu(t: *Trace, res: *mlx_array, x: mlx_array, k: c_int, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const d = h.shapeOf(x);
    const mask = o.do("mlx_tri", .{ d[d.len - 2], d[d.len - 1], k - 1, .bool_ });
    return o.give(res, o.do("mlx_where", .{ mask, o.num(0, dtypeOf(x)), x }));
}

pub fn mlx_diff(t: *Trace, res: *mlx_array, a: mlx_array, n: c_int, axis: c_int, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    var x = a;
    for (0..@intCast(n)) |i| {
        if (o.rc != 0) return o.rc;
        // Three arrays for each order.
        if (i >= 20) return t.call(m.mlx_diff, .{ res, a, n, axis, s }, .{ .primitive = .Slice });
        const d = h.shapeOf(x);
        const ones: [MAX_DIMS]c_int = @splat(1);
        const zeros: [MAX_DIMS]c_int = @splat(0);
        var start = zeros;
        var stop: [MAX_DIMS]c_int = undefined;
        @memcpy(stop[0..d.len], d);
        const ax = axisOf(axis, d.len);
        start[ax] = 1;
        const upper = o.do("mlx_slice", .{ x, &start, d.len, &stop, d.len, &ones, d.len });
        stop[ax] -= 1;
        x = o.do("mlx_subtract", .{ upper, o.do("mlx_slice", .{ x, &zeros, d.len, &stop, d.len, &ones, d.len }) });
    }
    return o.give(res, x);
}

// ── Products ─────────────────────────────────────────────────────────────────

pub fn mlx_matmul(t: *Trace, res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    var in = [2]mlx_array{ a, b };
    _ = o.promote(2, &in);
    o.one(m.mlx_matmul, .{ res, in[0], in[1], s }, .{ .primitive = .Matmul });
    return o.rc;
}

pub fn mlx_addmm(t: *Trace, res: *mlx_array, c: mlx_array, a: mlx_array, b: mlx_array, alpha: f32, beta: f32, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    var in = [3]mlx_array{ a, b, c };
    const dt = o.promote(3, &in);
    if (dt == .complex64) {
        const ab = o.do("mlx_multiply", .{ o.do("mlx_matmul", .{ a, b }), o.num(alpha, .float32) });
        return o.give(res, o.do("mlx_add", .{ ab, o.do("mlx_multiply", .{ o.num(beta, .float32), c }) }));
    }
    var shape: [MAX_DIMS]c_int = undefined;
    // The added array has the product's shape, which a shapeless trace fixes.
    const n = h.matmulShape(a, b, &shape);
    in[2] = o.do("mlx_broadcast_to", .{ in[2], &shape, n });
    o.one(m.mlx_addmm, .{ res, in[2], in[0], in[1], alpha, beta, s }, .{ .primitive = .AddMM });
    return o.rc;
}

pub fn mlx_gather_mm(t: *Trace, res: *mlx_array, a: mlx_array, b: mlx_array, lhs: mlx_array, rhs: mlx_array, sorted: bool, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    if (!h.isArray(lhs) and !h.isArray(rhs)) return o.give(res, o.do("mlx_matmul", .{ a, b }));
    var in = [2]mlx_array{ a, b };
    _ = o.promote(2, &in);
    const at = indices(&o, lhs, rhs);
    o.one(m.mlx_gather_mm, .{ res, in[0], in[1], at[0], at[1], sorted, s }, .{ .primitive = .GatherMM });
    return o.rc;
}

/// Indices are uint32. One that is not given stays so, since that also says which side is sorted.
fn indices(o: *Ops, lhs: mlx_array, rhs: mlx_array) [2]mlx_array {
    var both = [2]mlx_array{ o.astype(lhs, .uint32), o.astype(rhs, .uint32) };
    if (h.isArray(lhs) and h.isArray(rhs)) o.broadcast(&both);
    return both;
}

pub fn mlx_gather_qmm(t: *Trace, res: *mlx_array, x: mlx_array, w: mlx_array, scales: mlx_array, biases: mlx_array, lhs: mlx_array, rhs: mlx_array, transpose: bool, group_size: m.mlx_optional_int, bits: m.mlx_optional_int, mode: ?[*:0]const u8, global_scale: mlx_array, sorted: bool, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    var in = [3]mlx_array{ x, scales, biases };
    if (affine(mode)) _ = o.promote(3, &in);
    const at = indices(&o, lhs, rhs);
    o.one(m.mlx_gather_qmm, .{ res, in[0], w, in[1], in[2], at[0], at[1], transpose, group_size, bits, mode, global_scale, sorted, s }, .{ .primitive = .GatherQMM });
    return o.rc;
}

pub fn mlx_segmented_mm(t: *Trace, res: *mlx_array, a: mlx_array, b: mlx_array, segments: mlx_array, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    var in = [2]mlx_array{ a, b };
    _ = o.promote(2, &in);
    o.one(m.mlx_segmented_mm, .{ res, in[0], in[1], o.astype(segments, .uint32), s }, .{ .primitive = .SegmentedMM });
    return o.rc;
}

pub fn mlx_block_masked_mm(t: *Trace, res: *mlx_array, a: mlx_array, b: mlx_array, block: c_int, om: mlx_array, lm: mlx_array, rm: mlx_array, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    if (!h.isArray(om) and !h.isArray(lm) and !h.isArray(rm)) return o.give(res, o.do("mlx_matmul", .{ a, b }));
    var in = [2]mlx_array{ a, b };
    _ = o.promote(2, &in);
    const dt = dtypeOf(in[0]);
    const isBool = struct {
        fn f(x: mlx_array) bool {
            return !h.isArray(x) or dtypeOf(x) == .bool_;
        }
    }.f;
    const out_mask = if (isBool(om)) om else o.astype(om, dt);
    const as_bool = isBool(lm) and isBool(rm);
    const left = if (as_bool) lm else o.astype(lm, dt);
    const right = if (as_bool) rm else o.astype(rm, dt);
    o.one(m.mlx_block_masked_mm, .{ res, in[0], in[1], block, out_mask, left, right, s }, .{ .primitive = .BlockMaskedMM });
    return o.rc;
}

fn affine(mode: ?[*:0]const u8) bool {
    return mode == null or std.mem.eql(u8, std.mem.span(mode.?), "affine");
}

pub fn mlx_quantized_matmul(t: *Trace, res: *mlx_array, x: mlx_array, w: mlx_array, scales: mlx_array, biases: mlx_array, transpose: bool, group_size: m.mlx_optional_int, bits: m.mlx_optional_int, mode: ?[*:0]const u8, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    var in = [3]mlx_array{ x, scales, biases };
    if (affine(mode)) _ = o.promote(3, &in);
    o.one(m.mlx_quantized_matmul, .{ res, in[0], w, in[1], in[2], transpose, group_size, bits, mode, s }, .{ .primitive = .QuantizedMatmul });
    return o.rc;
}

pub fn mlx_quantized_matmul_global_scale(t: *Trace, res: *mlx_array, x: mlx_array, w: mlx_array, scales: mlx_array, biases: mlx_array, transpose: bool, group_size: m.mlx_optional_int, bits: m.mlx_optional_int, mode: ?[*:0]const u8, global_scale: mlx_array, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    var in = [3]mlx_array{ x, scales, biases };
    if (affine(mode)) _ = o.promote(3, &in);
    o.one(m.mlx_quantized_matmul_global_scale, .{ res, in[0], w, in[1], in[2], transpose, group_size, bits, mode, global_scale, s }, .{ .primitive = .QuantizedMatmul });
    return o.rc;
}

pub fn mlx_outer(t: *Trace, res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const shape = [2]c_int{ @intCast(sizeOf(a)), 1 };
    return o.give(res, o.do("mlx_multiply", .{ o.do("mlx_reshape", .{ a, &shape, 2 }), o.do("mlx_flatten", .{ b, 0, -1 }) }));
}

pub fn mlx_tensordot(t: *Trace, res: *mlx_array, a: mlx_array, b: mlx_array, axes_a: Ints, na: usize, axes_b: Ints, nb: usize, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    var out: [MAX_DIMS * 2]c_int = undefined;
    var n_out: usize = 0;
    var common: c_int = 1;
    const Side = struct {
        fn order(shape: []const i32, axes: []const c_int, first: bool, to: *[MAX_DIMS]c_int, rest: *[MAX_DIMS * 2]c_int, n_rest: *usize) c_int {
            var gone: [MAX_DIMS]bool = @splat(false);
            for (axes) |x| gone[axisOf(x, shape.len)] = true;
            var k: usize = 0;
            var size: c_int = 1;
            if (!first) for (axes) |x| {
                to[k] = x;
                k += 1;
            };
            for (shape, 0..) |d, i| if (!gone[i]) {
                to[k] = @intCast(i);
                k += 1;
                size *= d;
                rest[n_rest.*] = d;
                n_rest.* += 1;
            };
            if (first) for (axes) |x| {
                to[k] = x;
                k += 1;
            };
            return size;
        }
    };
    const sa = h.shapeOf(a);
    const sb = h.shapeOf(b);
    const la = if (na > 0) axes_a.?[0..na] else &.{};
    for (la) |x| common *= sa[axisOf(x, sa.len)];
    var ta: [MAX_DIMS]c_int = undefined;
    var tb: [MAX_DIMS]c_int = undefined;
    const size1 = Side.order(sa, la, true, &ta, &out, &n_out);
    const size2 = Side.order(sb, if (nb > 0) axes_b.?[0..nb] else &.{}, false, &tb, &out, &n_out);
    const x = o.do("mlx_reshape", .{ o.do("mlx_transpose_axes", .{ a, &ta, sa.len }), &[2]c_int{ size1, common }, 2 });
    const y = o.do("mlx_reshape", .{ o.do("mlx_transpose_axes", .{ b, &tb, sb.len }), &[2]c_int{ common, size2 }, 2 });
    return o.give(res, o.do("mlx_reshape", .{ o.do("mlx_matmul", .{ x, y }), &out, n_out }));
}
pub fn mlx_tensordot_axis(t: *Trace, res: *mlx_array, a: mlx_array, b: mlx_array, axis: c_int, s: mlx_stream) c_int {
    var axes_a: [MAX_DIMS]c_int = undefined;
    var axes_b: [MAX_DIMS]c_int = undefined;
    const n: usize = @intCast(axis);
    for (0..n) |i| {
        axes_a[i] = @as(c_int, @intCast(i)) - axis;
        axes_b[i] = @intCast(i);
    }
    return mlx_tensordot(t, res, a, b, &axes_a, n, &axes_b, n, s);
}
pub fn mlx_inner(t: *Trace, res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) c_int {
    if (h.shapeOf(a).len == 0 or h.shapeOf(b).len == 0) return mlx_multiply(t, res, a, b, s);
    const last: c_int = -1;
    return mlx_tensordot(t, res, a, b, @ptrCast(&last), 1, @ptrCast(&last), 1, s);
}
pub fn mlx_vecdot(t: *Trace, res: *mlx_array, a: mlx_array, b: mlx_array, axis: c_int, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const ax: c_int = @intCast(axisOf(axis, h.shapeOf(a).len));
    return o.give(res, o.do("mlx_sum_axis", .{ o.do("mlx_multiply", .{ o.do("mlx_conjugate", .{a}), b }), ax, false }));
}
pub fn mlx_kron(t: *Trace, res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const sa = h.shapeOf(a);
    const sb = h.shapeOf(b);
    const nd = @max(sa.len, sb.len);
    if (2 * nd > MAX_DIMS) return t.call(m.mlx_kron, .{ res, a, b, s }, .{ .primitive = .Reshape });
    var ra: [MAX_DIMS]c_int = @splat(1);
    var rb: [MAX_DIMS]c_int = @splat(1);
    var out: [MAX_DIMS]c_int = @splat(1);
    for (sa, nd - sa.len..) |d, i| {
        ra[2 * i] = d;
        out[i] *= d;
    }
    for (sb, nd - sb.len..) |d, i| {
        rb[2 * i + 1] = d;
        out[i] *= d;
    }
    const x = o.do("mlx_multiply", .{ o.do("mlx_reshape", .{ a, &ra, 2 * nd }), o.do("mlx_reshape", .{ b, &rb, 2 * nd }) });
    return o.give(res, o.do("mlx_reshape", .{ x, &out, nd }));
}

pub fn mlx_conv_general(t: *Trace, res: *mlx_array, input: mlx_array, weight: mlx_array, stride: Ints, n1: usize, lo: Ints, n2: usize, hi: Ints, n3: usize, kd: Ints, n4: usize, id: Ints, n5: usize, groups: c_int, flip: bool, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    var in = [2]mlx_array{ input, weight };
    _ = o.promote(2, &in);
    o.one(m.mlx_conv_general, .{ res, in[0], in[1], stride, n1, lo, n2, hi, n3, kd, n4, id, n5, groups, flip, s }, .{ .primitive = .Convolution });
    return o.rc;
}

fn Conv(comptime impl: anytype) type {
    const A = std.meta.ArgsTuple(@TypeOf(impl));
    return struct {
        pub fn run(t: *Trace, args: A) c_int {
            var o: Ops = .{ .t = t, .s = args[args.len - 1] };
            defer o.deinit();
            var in = [2]mlx_array{ args[1], args[2] };
            _ = o.promote(2, &in);
            var full = args;
            full[1] = in[0];
            full[2] = in[1];
            o.one(impl, full, .{ .primitive = .Convolution });
            return o.rc;
        }
    };
}
/// Functions whose arguments are too many to write out again: `compile_trace` calls these with the tuple.
pub const by_tuple = struct {
    pub const mlx_conv1d = Conv(m.mlx_conv1d);
    pub const mlx_conv2d = Conv(m.mlx_conv2d);
    pub const mlx_conv3d = Conv(m.mlx_conv3d);
    pub const mlx_conv_transpose1d = Conv(m.mlx_conv_transpose1d);
    pub const mlx_conv_transpose2d = Conv(m.mlx_conv_transpose2d);
    pub const mlx_conv_transpose3d = Conv(m.mlx_conv_transpose3d);
};

pub fn mlx_fast_layer_norm(t: *Trace, res: *mlx_array, x: mlx_array, w: mlx_array, b: mlx_array, eps: f32, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    var dt = dtypeOf(x);
    if (h.isArray(w)) dt = h.promote(dt, dtypeOf(w));
    if (h.isArray(w) and h.isArray(b)) dt = h.promote(dt, dtypeOf(b));
    o.one(m.mlx_fast_layer_norm, .{ res, o.astype(x, dt), o.astype(w, dt), o.astype(b, dt), eps, s }, .{ .primitive = .Custom });
    return o.rc;
}
pub fn mlx_fast_rms_norm(t: *Trace, res: *mlx_array, x: mlx_array, w: mlx_array, eps: f32, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const dt = if (h.isArray(w)) h.promote(dtypeOf(x), dtypeOf(w)) else dtypeOf(x);
    o.one(m.mlx_fast_rms_norm, .{ res, o.astype(x, dt), o.astype(w, dt), eps, s }, .{ .primitive = .Custom });
    return o.rc;
}

pub fn mlx_hadamard_transform(t: *Trace, res: *mlx_array, a: mlx_array, scale_: m.mlx_optional_float, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const shape = h.shapeOf(a);
    const n: f32 = if (shape.len > 0) @floatFromInt(shape[shape.len - 1]) else 1;
    const scale: f32 = if (scale_.has_value) scale_.value else @as(f32, @floatCast(1.0 / @sqrt(@as(f64, n))));
    const dt: Dtype = if (isReal(a)) dtypeOf(a) else .float32;
    if (n == 1) return o.give(res, if (scale == 1) a else o.do("mlx_multiply", .{ a, o.num(scale, dt) }));
    // The scale is that of the size at trace time.
    o.one(m.mlx_hadamard_transform, .{ res, o.astype(a, dt), if (t.shapeless) .{ .value = scale, .has_value = true } else scale_, s }, .{ .primitive = .Hadamard });
    return o.rc;
}

pub fn mlx_searchsorted(t: *Trace, res: *mlx_array, sorted: mlx_array, values: mlx_array, side: ?[*:0]const u8, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    var in = [2]mlx_array{ sorted, values };
    _ = o.promote(2, &in);
    o.one(m.mlx_searchsorted, .{ res, in[0], in[1], side, s }, .{ .primitive = .SearchSorted });
    return o.rc;
}

pub fn mlx_divmod(t: *Trace, res: *mlx_vector_array, a: mlx_array, b: mlx_array, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    var in = [2]mlx_array{ a, b };
    const dt = o.promote(2, &in);
    _ = dt;
    o.broadcast(&in);
    o.one(m.mlx_divmod, .{ res, in[0], in[1], s }, .{ .primitive = .DivMod });
    return o.rc;
}

// ── Joining and writing ──────────────────────────────────────────────────────

pub fn mlx_concatenate_axis(t: *Trace, res: *mlx_array, arrays: mlx_vector_array, axis: c_int, s: mlx_stream) c_int {
    const items = h.vectorItems(arrays);
    if (items.len == 1) return m.mlx_array_set(res, items[0]);
    var dt = dtypeOf(items[0]);
    var same = true;
    for (items[1..]) |a| {
        same = same and dtypeOf(a) == dt;
        dt = h.promote(dt, dtypeOf(a));
    }
    const node: Node = .{ .primitive = .Concatenate };
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    if (same) return t.call(m.mlx_concatenate_axis, .{ res, arrays, axis, s }, node);
    const in = t.graph.arena.alloc(mlx_array, items.len) catch return m.failErr("out of memory");
    for (items, in) |a, *x| x.* = o.astype(a, dt);
    var vec = h.borrowedVector(in);
    o.one(m.mlx_concatenate_axis, .{ res, .{ .ctx = @ptrCast(&vec) }, axis, s }, node);
    return o.rc;
}

fn eachThenJoin(t: *Trace, res: *mlx_array, arrays: mlx_vector_array, axis: c_int, stack: bool, s: mlx_stream) c_int {
    const a = std.heap.c_allocator;
    const items = h.vectorItems(arrays);
    const parts = a.alloc(mlx_array, items.len) catch return m.failErr("out of memory");
    defer a.free(parts);
    @memset(parts, NONE);
    defer for (parts) |p| {
        _ = m.mlx_array_free(p);
    };
    const nd: c_int = @intCast(h.shapeOf(items[0]).len + 1);
    for (items, parts) |x, *p| {
        const rc = if (stack)
            t.call(m.mlx_expand_dims, .{ p, x, if (axis < 0) axis + nd else axis, s }, .{ .primitive = .ExpandDims })
        else if (h.shapeOf(x).len == 1)
            m.mlx_array_set(p, x)
        else
            t.call(m.mlx_flatten, .{ p, x, 0, -1, s }, .{ .primitive = .Flatten });
        if (rc != 0) return rc;
    }
    var vec = h.borrowedVector(parts);
    return mlx_concatenate_axis(t, res, .{ .ctx = @ptrCast(&vec) }, axis, s);
}
pub fn mlx_concatenate(t: *Trace, res: *mlx_array, arrays: mlx_vector_array, s: mlx_stream) c_int {
    return eachThenJoin(t, res, arrays, 0, false, s);
}
pub fn mlx_stack_axis(t: *Trace, res: *mlx_array, arrays: mlx_vector_array, axis: c_int, s: mlx_stream) c_int {
    return eachThenJoin(t, res, arrays, axis, true, s);
}
pub fn mlx_stack(t: *Trace, res: *mlx_array, arrays: mlx_vector_array, s: mlx_stream) c_int {
    return eachThenJoin(t, res, arrays, 0, true, s);
}

const Write = enum { none, add, prod, max, min };

fn sliceUpdate(comptime impl: anytype, comptime mode: Write) fn (*Trace, *mlx_array, mlx_array, mlx_array, Ints, usize, Ints, usize, Ints, usize, mlx_stream) c_int {
    return struct {
        fn f(t: *Trace, res: *mlx_array, src: mlx_array, update: mlx_array, start: Ints, n1: usize, stop: Ints, n2: usize, strides: Ints, n3: usize, s: mlx_stream) c_int {
            var o: Ops = .{ .t = t, .s = s };
            defer o.deinit();
            const shape = h.shapeOf(src);
            const part = t.resultOf(m.mlx_slice, .{ res, src, start, n1, stop, n2, strides, n3, s }) orelse return m.failErr("[slice_update] invalid slice");
            const reversed = n3 > 0 and std.mem.min(c_int, strides.?[0..n3]) < 0;
            const upd = o.do("mlx_broadcast_to", .{ o.astype(update, dtypeOf(src)), &part.dims, shape.len });
            if (!reversed and std.mem.eql(i32, part.dims[0..shape.len], shape)) return o.give(res, switch (mode) {
                .none => upd,
                .add => o.do("mlx_add", .{ src, upd }),
                .prod => o.do("mlx_multiply", .{ src, upd }),
                .max => o.do("mlx_maximum", .{ src, upd }),
                .min => o.do("mlx_minimum", .{ src, upd }),
            });
            o.one(impl, .{ res, src, upd, start, n1, stop, n2, strides, n3, s }, .{ .primitive = .SliceUpdate });
            return o.rc;
        }
    }.f;
}
pub const mlx_slice_update = sliceUpdate(m.mlx_slice_update, .none);
pub const mlx_slice_update_add = sliceUpdate(m.mlx_slice_update_add, .add);
pub const mlx_slice_update_prod = sliceUpdate(m.mlx_slice_update_prod, .prod);
pub const mlx_slice_update_max = sliceUpdate(m.mlx_slice_update_max, .max);
pub const mlx_slice_update_min = sliceUpdate(m.mlx_slice_update_min, .min);

pub fn mlx_slice_update_dynamic(t: *Trace, res: *mlx_array, src: mlx_array, update: mlx_array, start: mlx_array, axes: Ints, n: usize, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    o.one(m.mlx_slice_update_dynamic, .{ res, src, o.astype(update, dtypeOf(src)), start, axes, n, s }, .{ .primitive = .DynamicSliceUpdate });
    return o.rc;
}

fn alongAxis(comptime impl: anytype) fn (*Trace, *mlx_array, mlx_array, mlx_array, mlx_array, c_int, mlx_stream) c_int {
    return struct {
        fn f(t: *Trace, res: *mlx_array, a: mlx_array, ids: mlx_array, values: mlx_array, axis: c_int, s: mlx_stream) c_int {
            var o: Ops = .{ .t = t, .s = s };
            defer o.deinit();
            const upd = o.astype(values, dtypeOf(a));
            if (sizeOf(a) == 0) return o.give(res, a);
            o.one(impl, .{ res, a, ids, upd, axis, s }, .{ .primitive = .ScatterAxis });
            return o.rc;
        }
    }.f;
}
pub const mlx_put_along_axis = alongAxis(m.mlx_put_along_axis);
pub const mlx_scatter_add_axis = alongAxis(m.mlx_scatter_add_axis);

fn scatter(comptime impl: anytype) fn (*Trace, *mlx_array, mlx_array, mlx_vector_array, mlx_array, Ints, usize, mlx_stream) c_int {
    return struct {
        fn f(t: *Trace, res: *mlx_array, a: mlx_array, ids: mlx_vector_array, updates: mlx_array, axes: Ints, n: usize, s: mlx_stream) c_int {
            var o: Ops = .{ .t = t, .s = s };
            defer o.deinit();
            o.one(impl, .{ res, a, ids, o.astype(updates, dtypeOf(a)), axes, n, s }, .{ .primitive = .Scatter });
            return o.rc;
        }
    }.f;
}
pub const mlx_scatter = scatter(m.mlx_scatter);
pub const mlx_scatter_add = scatter(m.mlx_scatter_add);
pub const mlx_scatter_max = scatter(m.mlx_scatter_max);
pub const mlx_scatter_min = scatter(m.mlx_scatter_min);
pub const mlx_scatter_prod = scatter(m.mlx_scatter_prod);

pub fn mlx_masked_scatter(t: *Trace, res: *mlx_array, a: mlx_array, mask: mlx_array, values: mlx_array, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    o.one(m.mlx_masked_scatter, .{ res, a, mask, o.astype(values, dtypeOf(a)), s }, .{ .primitive = .MaskedScatter });
    return o.rc;
}

pub fn mlx_pad(t: *Trace, res: *mlx_array, a: mlx_array, axes: Ints, n1: usize, lo: Ints, n2: usize, hi: Ints, n3: usize, value: mlx_array, mode: ?[*:0]const u8, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const constant = mode == null or std.mem.eql(u8, std.mem.span(mode.?), "constant");
    if (!constant) {
        // `edge_pad` and `reflect_pad` copy slices of the result, and without widths they build nothing.
        const any = for (0..n1) |i| {
            if (lo.?[i] != 0 or hi.?[i] != 0) break true;
        } else false;
        if (!any) return m.mlx_array_set(res, a);
        return t.call(m.mlx_pad, .{ res, a, axes, n1, lo, n2, hi, n3, value, mode, s }, .{ .primitive = .Slice });
    }
    o.one(m.mlx_pad, .{ res, a, axes, n1, lo, n2, hi, n3, o.astype(value, dtypeOf(a)), mode, s }, .{ .primitive = .Pad });
    return o.rc;
}
pub fn mlx_pad_symmetric(t: *Trace, res: *mlx_array, a: mlx_array, width: c_int, value: mlx_array, mode: ?[*:0]const u8, s: mlx_stream) c_int {
    var axes: [MAX_DIMS]c_int = undefined;
    const n = allAxes(&axes, a);
    const widths: [MAX_DIMS]c_int = @splat(width);
    return mlx_pad(t, res, a, &axes, n, &widths, n, &widths, n, value, mode, s);
}

// ── Series ───────────────────────────────────────────────────────────────────

pub fn mlx_linspace_endpoint(t: *Trace, res: *mlx_array, start: f64, stop: f64, num: c_int, endpoint: bool, dt: Dtype, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const inner: Dtype = if (dt == .float64) .float64 else .float32;
    if (num == 1) { // one constant, cast
        const first = o.next();
        o.rc = m.mlx_linspace_endpoint(first, start, stop, 1, endpoint, inner, s);
        return o.give(res, o.astype(first.*, dt));
    }
    const x = o.do("mlx_divide", .{ arange(&o, 0, num, inner), o.num(@floatFromInt(if (endpoint) num - 1 else num), inner) });
    const rest = o.do("mlx_subtract", .{ o.num(1, inner), x });
    const from = o.do("mlx_multiply", .{ rest, o.num(start, inner) });
    return o.give(res, o.astype(o.do("mlx_add", .{ from, o.do("mlx_multiply", .{ x, o.num(stop, inner) }) }), dt));
}
pub fn mlx_linspace(t: *Trace, res: *mlx_array, start: f64, stop: f64, num: c_int, dt: Dtype, s: mlx_stream) c_int {
    return mlx_linspace_endpoint(t, res, start, stop, num, true, dt, s);
}

const Window = fn (*Trace, *mlx_array, c_int, mlx_stream) c_int;

fn window(comptime impl: anytype, comptime shape: anytype) Window {
    return struct {
        fn f(t: *Trace, res: *mlx_array, n: c_int, s: mlx_stream) c_int {
            if (n <= 1) return t.call(impl, .{ res, n, s }, .{ .primitive = .Full });
            var o: Ops = .{ .t = t, .s = s };
            defer o.deinit();
            return o.give(res, shape(&o, arange(&o, 0, n, .float32), @as(f64, @floatFromInt(n - 1))));
        }
    }.f;
}
/// A constant that MLX computes in double and rounds to `float`.
fn f32num(o: *Ops, v: f64) mlx_array {
    return o.num(@as(f32, @floatCast(v)), .float32);
}
fn hamming(o: *Ops, n: mlx_array, last: f64) mlx_array {
    const cos = o.do("mlx_cos", .{o.do("mlx_multiply", .{ f32num(o, 2.0 * std.math.pi / last), n })});
    return o.do("mlx_subtract", .{ f32num(o, 0.54), o.do("mlx_multiply", .{ f32num(o, 0.46), cos }) });
}
fn hanning(o: *Ops, n: mlx_array, last: f64) mlx_array {
    return o.do("mlx_square", .{o.do("mlx_sin", .{o.do("mlx_multiply", .{ f32num(o, std.math.pi / last), n })})});
}
fn bartlett(o: *Ops, n: mlx_array, last: f64) mlx_array {
    const factor = o.num(@as(f32, 2.0) / @as(f32, @floatCast(last)), .float32);
    const term = o.do("mlx_subtract", .{ o.do("mlx_multiply", .{ factor, n }), f32num(o, 1) });
    return o.do("mlx_subtract", .{ f32num(o, 1), o.do("mlx_abs", .{term}) });
}
fn blackman(o: *Ops, n: mlx_array, last: f64) mlx_array {
    const cos = o.do("mlx_cos", .{o.do("mlx_multiply", .{ f32num(o, 2.0 * std.math.pi / last), n })});
    const term1 = o.do("mlx_multiply", .{ f32num(o, 0.5), cos });
    const term2 = o.do("mlx_multiply", .{ f32num(o, 0.16), o.do("mlx_square", .{cos}) });
    return o.do("mlx_add", .{ o.do("mlx_subtract", .{ f32num(o, 0.34), term1 }), term2 });
}
pub const mlx_hamming = window(m.mlx_hamming, hamming);
pub const mlx_hanning = window(m.mlx_hanning, hanning);
pub const mlx_bartlett = window(m.mlx_bartlett, bartlett);
pub const mlx_blackman = window(m.mlx_blackman, blackman);

pub fn mlx_fft_fftfreq(t: *Trace, res: *mlx_array, n: c_int, d: f64, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    var parts = [2]mlx_array{ arange(&o, 0, @divTrunc(n + 1, 2), .float32), arange(&o, -@divTrunc(n, 2), 0, .float32) };
    var vec = h.borrowedVector(&parts);
    const freqs = o.do("mlx_concatenate", .{mlx_vector_array{ .ctx = @ptrCast(&vec) }});
    return o.give(res, o.do("mlx_multiply", .{ freqs, o.num(1.0 / (@as(f64, @floatFromInt(n)) * d), .float32) }));
}
pub fn mlx_fft_rfftfreq(t: *Trace, res: *mlx_array, n: c_int, d: f64, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    return o.give(res, o.do("mlx_multiply", .{ arange(&o, 0, @divTrunc(n, 2) + 1, .float32), o.num(1.0 / (@as(f64, @floatFromInt(n)) * d), .float32) }));
}

// ── Random numbers ───────────────────────────────────────────────────────────

const BELOW_ONE = 0x1.fffffep-1;

/// Bits from a key. Without a key it takes the next one of the default sequence now, so every call has the same, as in MLX.
fn randomBits(o: *Ops, shape: []const c_int, width: c_int, key: mlx_array) mlx_array {
    if (o.rc != 0) return NONE;
    var k = key;
    if (!h.isArray(key)) {
        const next = o.next();
        next.* = h.nextRandomKey();
        if (next.ctx == null) o.rc = m.failErr("out of memory");
        k = next.*;
    }
    const out = o.next();
    o.one(m.mlx_random_bits, .{ out, shape.ptr, shape.len, width, k, o.s }, .{ .primitive = .RandomBits });
    return out.*;
}

pub fn mlx_random_bits(t: *Trace, res: *mlx_array, shape: Ints, n: usize, width: c_int, key: mlx_array, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    return o.give(res, randomBits(&o, dimsOf(shape, n), width, key));
}

fn dimsOf(shape: Ints, n: usize) []const c_int {
    return if (n > 0) shape.?[0..n] else &.{};
}

fn uniform(o: *Ops, low: mlx_array, high: mlx_array, shape: []const c_int, dt: Dtype, key: mlx_array) mlx_array {
    const lo = o.astype(low, dt);
    const range = o.do("mlx_subtract", .{ o.astype(high, dt), lo });
    const upper: f64 = switch (dt) {
        .float16 => 0x1.ffcp-1,
        .bfloat16 => 0x1.fep-1,
        else => BELOW_ONE,
    };
    var out = o.do("mlx_divide", .{ randomBits(o, shape, 4, key), o.num(4294967295, .float32) });
    out = o.astype(o.do("mlx_minimum", .{ out, o.num(upper, .float32) }), dt);
    return o.do("mlx_add", .{ o.do("mlx_multiply", .{ range, out }), lo });
}

pub fn mlx_random_uniform(t: *Trace, res: *mlx_array, low: mlx_array, high: mlx_array, shape: Ints, n: usize, dt: Dtype, key: mlx_array, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    return o.give(res, uniform(&o, low, high, dimsOf(shape, n), dt, key));
}

/// Between -1 and 1, as `normal` and `laplace` use it.
fn aroundZero(o: *Ops, shape: []const c_int, key: mlx_array) mlx_array {
    return uniform(o, o.num(-BELOW_ONE, .float32), o.num(1, .float32), shape, .float32, key);
}

pub fn mlx_random_normal_broadcast(t: *Trace, res: *mlx_array, shape: Ints, n: usize, dt: Dtype, loc: mlx_array, scale: mlx_array, key: mlx_array, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    if (dt == .complex64) {
        if (n >= MAX_DIMS) return t.call(m.mlx_random_normal_broadcast, .{ res, shape, n, dt, loc, scale, key, s }, .{ .primitive = .RandomBits });
        var pairs: [MAX_DIMS]c_int = undefined;
        @memcpy(pairs[0..n], dimsOf(shape, n));
        pairs[n] = 2;
        const parts = o.do("mlx_erfinv", .{aroundZero(&o, pairs[0 .. n + 1], key)});
        var z = o.do("mlx_squeeze_axis", .{ o.do("mlx_view", .{ parts, .complex64 }), -1 });
        if (h.isArray(scale)) z = o.do("mlx_multiply", .{ scale, z });
        if (h.isArray(loc)) z = o.do("mlx_add", .{ loc, z });
        return o.give(res, z);
    }
    const u = aroundZero(&o, dimsOf(shape, n), key);
    var by = o.num(@sqrt(2.0), dt);
    if (h.isArray(scale)) by = o.do("mlx_multiply", .{ by, o.astype(scale, dt) });
    var out = o.do("mlx_multiply", .{ by, o.astype(o.do("mlx_erfinv", .{u}), dt) });
    if (h.isArray(loc)) out = o.do("mlx_add", .{ o.astype(loc, dt), out });
    return o.give(res, out);
}

pub fn mlx_random_normal(t: *Trace, res: *mlx_array, shape: Ints, n: usize, dt: Dtype, loc: f32, scale: f32, key: mlx_array, s: mlx_stream) c_int {
    // `normal(shape, dtype, float loc, float scale)` of random.h leaves out a loc of 0 and a scale of 1.
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const l = if (loc == 0) NONE else o.num(loc, dt);
    const by = if (scale == 1) NONE else o.num(scale, dt);
    return if (o.rc != 0) o.rc else mlx_random_normal_broadcast(t, res, shape, n, dt, l, by, key, s);
}

pub fn mlx_random_truncated_normal(t: *Trace, res: *mlx_array, lower: mlx_array, upper: mlx_array, shape: Ints, n: usize, dt: Dtype, key: mlx_array, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const root2 = o.num(@sqrt(2.0), dt);
    const lo = o.astype(lower, dt);
    const hi = o.astype(upper, dt);
    const a = o.do("mlx_erf", .{o.do("mlx_divide", .{ lo, root2 })});
    const b = o.do("mlx_erf", .{o.do("mlx_divide", .{ hi, root2 })});
    const u = uniform(&o, a, b, dimsOf(shape, n), dt, key);
    const out = o.do("mlx_multiply", .{ root2, o.do("mlx_erfinv", .{u}) });
    return o.give(res, o.do("mlx_maximum", .{ o.do("mlx_minimum", .{ hi, out }), lo }));
}

pub fn mlx_random_bernoulli(t: *Trace, res: *mlx_array, p: mlx_array, shape: Ints, n: usize, key: mlx_array, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const bits = randomBits(&o, dimsOf(shape, n), 4, key);
    // One step above the largest uint32 as a float.
    return o.give(res, o.do("mlx_less", .{ bits, o.do("mlx_multiply", .{ p, o.num(4294967808, .float32) }) }));
}

pub fn mlx_random_randint(t: *Trace, res: *mlx_array, low: mlx_array, high: mlx_array, shape: Ints, n: usize, dt: Dtype, key: mlx_array, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const out = o.astype(o.do("mlx_floor", .{uniform(&o, low, high, dimsOf(shape, n), .float32, key)}), dt);
    const hi = o.astype(o.do("mlx_subtract", .{ high, o.num(1, dtypeOf(high)) }), dt);
    return o.give(res, o.do("mlx_maximum", .{ o.do("mlx_minimum", .{ out, hi }), o.astype(low, dt) }));
}

fn gumbel(o: *Ops, shape: []const c_int, dt: Dtype, key: mlx_array) mlx_array {
    const u = uniform(o, o.num(0, dt), o.num(1, dt), shape, dt, key);
    return o.do("mlx_negative", .{o.do("mlx_log", .{o.do("mlx_negative", .{o.do("mlx_log", .{u})})})});
}

pub fn mlx_random_gumbel(t: *Trace, res: *mlx_array, shape: Ints, n: usize, dt: Dtype, key: mlx_array, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    return o.give(res, gumbel(&o, dimsOf(shape, n), dt, key));
}

pub fn mlx_random_laplace(t: *Trace, res: *mlx_array, shape: Ints, n: usize, dt: Dtype, loc: f32, scale: f32, key: mlx_array, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const u = aroundZero(&o, dimsOf(shape, n), key);
    const size = o.do("mlx_log1p", .{o.do("mlx_multiply", .{ o.num(-1, dt), o.do("mlx_abs", .{u}) })});
    var out = o.astype(o.do("mlx_multiply", .{ o.do("mlx_sign", .{u}), size }), dt);
    if (scale != 1) out = o.do("mlx_multiply", .{ o.num(scale, dt), out });
    if (loc != 0) out = o.do("mlx_add", .{ o.num(loc, dt), out });
    return o.give(res, out);
}

pub fn mlx_random_permutation_arange(t: *Trace, res: *mlx_array, n: c_int, key: mlx_array, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    return o.give(res, o.do("mlx_argsort", .{randomBits(&o, &.{n}, 4, key)}));
}
pub fn mlx_random_permutation(t: *Trace, res: *mlx_array, x: mlx_array, axis: c_int, key: mlx_array, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const shape = h.shapeOf(x);
    const order = o.do("mlx_random_permutation_arange", .{ shape[axisOf(axis, shape.len)], key });
    return o.give(res, o.do("mlx_take_axis", .{ x, order, axis }));
}

pub fn mlx_random_categorical_shape(t: *Trace, res: *mlx_array, logits: mlx_array, axis_: c_int, shape: Ints, n: usize, key: mlx_array, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const from = h.shapeOf(logits);
    const axis = axisOf(axis_, from.len);
    const count = from[axis];
    if (count > 0 and sizeOf(logits) == @as(u64, @intCast(count)) and n > 0) {
        const flat_logits = o.do("mlx_reshape", .{ logits, @as(Ints, @ptrCast(&count)), 1 });
        const dt = h.promote(dtypeOf(logits), .float32);
        const x = o.astype(flat_logits, dt);
        const top = o.do("mlx_max", .{ x, false });
        const w = o.do("mlx_where", .{ o.do("mlx_isinf", .{top}), o.astype(o.do("mlx_equal", .{ x, top }), dt), o.do("mlx_exp", .{o.do("mlx_subtract", .{ x, top })}) });
        const cdf = o.do("mlx_cumsum_axis", .{ w, 0, false, false, m.mlx_optional_dtype{} });
        const u = o.do("mlx_multiply", .{ uniform(&o, o.num(0, .float32), o.num(1, .float32), dimsOf(shape, n), .float32, key), o.do("mlx_sum", .{ w, false }) });
        return o.give(res, o.do("mlx_subtract", .{ o.do("mlx_searchsorted", .{ cdf, u, "right" }), o.num(1, .uint32) }));
    }
    var wide: [MAX_DIMS + 1]c_int = undefined;
    const at = axis + n + 1 - from.len;
    @memcpy(wide[0..at], dimsOf(shape, n)[0..at]);
    wide[at] = count;
    @memcpy(wide[at + 1 .. n + 1], dimsOf(shape, n)[at..]);
    const g = gumbel(&o, wide[0 .. n + 1], .float32, key);
    return o.give(res, o.do("mlx_argmax_axis", .{ o.do("mlx_add", .{ g, logits }), @as(c_int, @intCast(at)), false }));
}
pub fn mlx_random_categorical(t: *Trace, res: *mlx_array, logits: mlx_array, axis: c_int, key: mlx_array, s: mlx_stream) c_int {
    const from = h.shapeOf(logits);
    var shape: [MAX_DIMS]c_int = undefined;
    const ax = axisOf(axis, from.len);
    @memcpy(shape[0..ax], from[0..ax]);
    @memcpy(shape[ax .. from.len - 1], from[ax + 1 ..]);
    return mlx_random_categorical_shape(t, res, logits, axis, &shape, from.len - 1, key, s);
}
pub fn mlx_random_categorical_num_samples(t: *Trace, res: *mlx_array, logits: mlx_array, axis: c_int, samples: c_int, key: mlx_array, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const from = h.shapeOf(logits);
    const ax = axisOf(axis, from.len);
    var shape: [MAX_DIMS]c_int = undefined;
    @memcpy(shape[0..ax], from[0..ax]);
    @memcpy(shape[ax .. from.len - 1], from[ax + 1 ..]);
    shape[from.len - 1] = samples;
    const wide = o.do("mlx_expand_dims", .{ logits, -1 });
    return o.give(res, o.do("mlx_random_categorical_shape", .{ wide, @as(c_int, @intCast(ax)), &shape, from.len, key }));
}

pub fn mlx_random_multivariate_normal(t: *Trace, res: *mlx_array, mean: mlx_array, cov: mlx_array, shape: Ints, n: usize, dt: Dtype, key: mlx_array, s: mlx_stream) c_int {
    // The samples go through the covariance's SVD on the CPU, and a shapeless call has no shape for either.
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    var k = key;
    if (!h.isArray(key)) {
        const next = o.next();
        next.* = h.nextRandomKey();
        k = next.*;
    }
    o.one(m.mlx_random_multivariate_normal, .{ res, mean, cov, shape, n, dt, k, s }, .{ .primitive = .RandomBits });
    return o.rc;
}

/// `split(key)` and `split(key, num)` are bits and slices of them.
pub fn mlx_random_split(t: *Trace, res_0: *mlx_array, res_1: *mlx_array, key: mlx_array, s: mlx_stream) c_int {
    return t.call(m.mlx_random_split, .{ res_0, res_1, key, s }, .{ .primitive = .RandomBits });
}
pub fn mlx_random_split_num(t: *Trace, res: *mlx_array, key: mlx_array, num: c_int, s: mlx_stream) c_int {
    return t.call(m.mlx_random_split_num, .{ res, key, num, s }, .{ .primitive = .RandomBits });
}
pub fn mlx_random_key(_: *Trace, res: *mlx_array, seed: u64) c_int {
    return m.mlx_random_key(res, seed);
}

// ── Norms ────────────────────────────────────────────────────────────────────

fn l2(o: *Ops, a: mlx_array, axes: Ints, n: usize, keepdims: bool) mlx_array {
    const sq = if (dtypeOf(a) == .complex64) blk: {
        const size = o.do("mlx_abs", .{a});
        break :blk o.do("mlx_multiply", .{ size, size });
    } else o.do("mlx_square", .{o.astype(a, floating(dtypeOf(a)))});
    return o.do("mlx_sqrt", .{o.do("mlx_sum_axes", .{ sq, axes, n, keepdims })});
}

pub fn mlx_linalg_norm_l2(t: *Trace, res: *mlx_array, a: mlx_array, axes: Ints, n: usize, keepdims: bool, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    if (axes != null) return o.give(res, l2(&o, a, axes, n, keepdims));
    const first: c_int = 0;
    var out = l2(&o, o.do("mlx_flatten", .{ a, 0, -1 }), @ptrCast(&first), 1, keepdims);
    const ones: [MAX_DIMS]c_int = @splat(1);
    if (keepdims) out = o.do("mlx_reshape", .{ out, &ones, h.shapeOf(a).len });
    return o.give(res, out);
}

pub fn mlx_linalg_norm(t: *Trace, res: *mlx_array, a: mlx_array, ord: f64, axes_: Ints, n_: usize, keepdims: bool, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    var every: [MAX_DIMS]c_int = undefined;
    const n_every = allAxes(&every, a);
    const axes: [*]const c_int = axes_ orelse &every;
    const n = if (axes_ == null) n_every else n_;
    const dt: Dtype = if (dtypeOf(a) == .complex64) .float32 else floating(dtypeOf(a));
    if (n == 1) {
        const x = o.astype(a, if (isReal(a)) dtypeOf(a) else dt);
        if (ord == 0) return o.give(res, o.astype(o.do("mlx_sum_axes", .{ o.do("mlx_not_equal", .{ x, o.num(0, dtypeOf(x)) }), axes, n, keepdims }), dt));
        if (ord == 2) return o.give(res, l2(&o, x, axes, n, keepdims));
        const size = o.do("mlx_abs", .{x});
        if (ord == 1 or (std.math.isInf(ord) and ord > 0 and sizeOf(a) == 0)) return o.give(res, o.do("mlx_sum_axes", .{ size, axes, n, keepdims }));
        if (std.math.isInf(ord)) return o.give(res, if (ord > 0) o.do("mlx_max_axes", .{ size, axes, n, keepdims }) else o.do("mlx_min_axes", .{ size, axes, n, keepdims }));
        const sum = o.do("mlx_sum_axes", .{ o.do("mlx_power", .{ size, o.num(ord, dt) }), axes, n, keepdims });
        return o.give(res, o.do("mlx_power", .{ sum, o.num(1.0 / ord, dt) }));
    }
    const nd: c_int = @intCast(h.shapeOf(a).len);
    const row = if (axes[0] < 0) axes[0] + nd else axes[0];
    const col = if (axes[1] < 0) axes[1] + nd else axes[1];
    if (@abs(ord) == 2) { // through the singular values
        o.one(m.mlx_linalg_norm, .{ res, a, ord, axes_, n_, keepdims, s }, .{ .primitive = .SVD });
        return o.rc;
    }
    const by_row = @abs(ord) == 1;
    const first = if (by_row) row else col;
    var second = if (by_row) col else row;
    if (!keepdims and second > first and second > 0) second -= 1;
    const sums = o.do("mlx_sum_axis", .{ o.do("mlx_abs", .{a}), first, keepdims });
    return o.give(res, o.astype(if (ord > 0) o.do("mlx_max_axis", .{ sums, second, keepdims }) else o.do("mlx_min_axis", .{ sums, second, keepdims }), dt));
}

pub fn mlx_linalg_norm_matrix(t: *Trace, res: *mlx_array, a: mlx_array, ord: ?[*:0]const u8, axes: Ints, n: usize, keepdims: bool, s: mlx_stream) c_int {
    const name = std.mem.span(ord.?);
    if (std.mem.eql(u8, name, "nuc")) return t.call(m.mlx_linalg_norm_matrix, .{ res, a, ord, axes, n, keepdims, s }, .{ .primitive = .SVD });
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    var every: [MAX_DIMS]c_int = undefined;
    const n_every = allAxes(&every, a);
    return o.give(res, l2(&o, a, axes orelse &every, if (axes == null) n_every else n, keepdims));
}

pub fn mlx_linalg_cross(t: *Trace, res: *mlx_array, a: mlx_array, b: mlx_array, axis_: c_int, s: mlx_stream) c_int {
    var o: Ops = .{ .t = t, .s = s };
    defer o.deinit();
    const sa = h.shapeOf(a);
    const sb = h.shapeOf(b);
    const a_2d = sa[axisOf(axis_, sa.len)] == 2;
    const b_2d = sb[axisOf(axis_, sb.len)] == 2;
    var in = [2]mlx_array{ a, b };
    _ = o.promote(2, &in);
    const nd = @max(sa.len, sb.len);
    const axis: usize = if (axis_ < 0) axisOf(axis_, nd) else @intCast(axis_);
    var shape: [MAX_DIMS]c_int = @splat(1);
    for ([_][]const i32{ sa, sb }) |from| for (from, nd - from.len..) |d, i| if (d != 1) {
        shape[i] = d;
    };
    const ax: c_int = @intCast(axis);
    var parts: [2][3]mlx_array = undefined;
    for (&parts, in, [2]bool{ a_2d, b_2d }) |*p, x, is_2d| {
        const n: c_int = if (is_2d) 2 else 3;
        shape[axis] = n;
        const wide = o.do("mlx_broadcast_to", .{ x, &shape, nd });
        if (o.rc != 0) return o.rc;
        var out: mlx_vector_array = .{ .ctx = null };
        defer if (out.ctx != null) {
            _ = m.mlx_vector_array_free(out);
        };
        o.one(m.mlx_split, .{ &out, wide, n, ax, s }, .{ .primitive = .Split });
        if (o.rc != 0) return o.rc;
        for (h.vectorItems(out), 0..) |item, i| {
            const keep = o.next();
            _ = m.mlx_array_set(keep, item);
            p[i] = keep.*;
        }
    }
    const x = parts[0];
    const y = parts[1];
    var out: [3]mlx_array = undefined;
    if (a_2d and b_2d) {
        out[0] = o.do("mlx_zeros_like", .{x[0]});
        out[1] = out[0];
    } else if (b_2d) {
        out[0] = o.do("mlx_negative", .{o.do("mlx_multiply", .{ x[2], y[1] })});
        out[1] = o.do("mlx_multiply", .{ x[2], y[0] });
    } else if (a_2d) {
        out[0] = o.do("mlx_multiply", .{ x[1], y[2] });
        out[1] = o.do("mlx_negative", .{o.do("mlx_multiply", .{ x[0], y[2] })});
    } else {
        out[0] = o.do("mlx_subtract", .{ o.do("mlx_multiply", .{ x[1], y[2] }), o.do("mlx_multiply", .{ x[2], y[1] }) });
        out[1] = o.do("mlx_subtract", .{ o.do("mlx_multiply", .{ x[2], y[0] }), o.do("mlx_multiply", .{ x[0], y[2] }) });
    }
    out[2] = o.do("mlx_subtract", .{ o.do("mlx_multiply", .{ x[0], y[1] }), o.do("mlx_multiply", .{ x[1], y[0] }) });
    var vec = h.borrowedVector(&out);
    return o.give(res, o.do("mlx_concatenate_axis", .{ mlx_vector_array{ .ctx = @ptrCast(&vec) }, ax }));
}

// ── Shapes of calls whose results come from the CPU ──────────────────────────

/// The results of a call that needs the bytes of its input to find them, from the input's shape alone. The rules are those of
/// `linalg.cpp`. Null if there is none: then `compile_trace` runs the call once on zeros, which only calls that no value can
/// make fail may do.
pub fn resultsOf(comptime impl: anytype, args: std.meta.ArgsTuple(@TypeOf(impl)), out: *[3]Result) ?usize {
    const is = struct {
        fn any(comptime names: []const []const u8) bool {
            for (names) |n| if (@TypeOf(impl) == @TypeOf(declared(m, n)) and &impl == &declared(m, n)) return true;
            return false;
        }
    };
    if (comptime is.any(&.{ "mlx_linalg_cholesky", "mlx_linalg_inv", "mlx_linalg_tri_inv", "mlx_linalg_cholesky_inv" })) {
        out[0] = .of(dtypeOf(args[1]), h.shapeOf(args[1]));
        return 1;
    }
    if (comptime is.any(&.{ "mlx_linalg_solve", "mlx_linalg_solve_triangular" })) {
        var shape: [MAX_DIMS]c_int = undefined;
        const n = h.matmulShape(args[1], args[2], &shape);
        out[0] = .of(h.promote(dtypeOf(args[1]), dtypeOf(args[2])), shape[0..n]);
        return 1;
    }
    if (comptime is.any(&.{ "mlx_linalg_pinv", "mlx_linalg_det", "mlx_linalg_eigvals", "mlx_linalg_eigvalsh" })) {
        const from = h.shapeOf(args[1]);
        const dt = dtypeOf(args[1]);
        if (comptime is.any(&.{"mlx_linalg_pinv"})) {
            out[0] = .of(dt, from);
            std.mem.swap(i32, &out[0].dims[from.len - 1], &out[0].dims[from.len - 2]);
        } else if (comptime is.any(&.{"mlx_linalg_det"})) {
            out[0] = .of(floating(dt), from[0 .. from.len - 2]);
        } else out[0] = .of(if (comptime is.any(&.{"mlx_linalg_eigvals"})) .complex64 else realOf(dt), from[0 .. from.len - 1]);
        return 1;
    }
    if (comptime is.any(&.{ "mlx_linalg_eig", "mlx_linalg_eigh" })) {
        const from = h.shapeOf(args[2]);
        const dt = dtypeOf(args[2]);
        const general = comptime is.any(&.{"mlx_linalg_eig"});
        out[0] = .of(if (general) .complex64 else realOf(dt), from[0 .. from.len - 1]);
        out[1] = .of(if (general) .complex64 else dt, from);
        return 2;
    }
    if (comptime is.any(&.{"mlx_linalg_slogdet"})) {
        const from = h.shapeOf(args[2]);
        for (out[0..2]) |*o| o.* = .of(floating(dtypeOf(args[2])), from[0 .. from.len - 2]);
        return 2;
    }
    if (comptime is.any(&.{ "mlx_linalg_qr", "mlx_linalg_lu_factor" })) {
        const from = h.shapeOf(args[2]);
        const dt = dtypeOf(args[2]);
        const k = @min(from[from.len - 1], from[from.len - 2]);
        out[0] = .of(dt, from);
        if (comptime is.any(&.{"mlx_linalg_qr"})) {
            out[0].dims[from.len - 1] = k;
            out[1] = .of(dt, from);
            out[1].dims[from.len - 2] = k;
        } else {
            out[1] = .of(.uint32, from[0 .. from.len - 1]);
            out[1].dims[from.len - 2] = k;
        }
        return 2;
    }
    if (comptime is.any(&.{ "mlx_linalg_lu", "mlx_linalg_svd" })) {
        const from = h.shapeOf(args[1]);
        const dt = dtypeOf(args[1]);
        const nd = from.len;
        const rows = from[nd - 2];
        const k = @min(rows, from[nd - 1]);
        if (comptime is.any(&.{"mlx_linalg_lu"})) {
            out[0] = .of(.uint32, from[0 .. nd - 1]);
            out[1] = .of(dt, from);
            out[1].dims[nd - 1] = k;
            out[2] = .of(dt, from);
            out[2].dims[nd - 2] = k;
            return 3;
        }
        var s: Result = .of(realOf(dt), from[0 .. nd - 1]);
        s.dims[nd - 2] = k;
        if (!args[2]) {
            out[0] = s;
            return 1;
        }
        out[0] = .of(dt, from);
        out[0].dims[nd - 1] = rows;
        out[1] = s;
        out[2] = .of(dt, from);
        out[2].dims[nd - 2] = from[nd - 1];
        return 3;
    }
    if (comptime is.any(&.{ "mlx_linalg_norm", "mlx_linalg_norm_matrix" })) {
        const from = h.shapeOf(args[1]);
        const axes: Ints = args[3];
        const keepdims = args[5];
        out[0] = .{ .dtype = realOf(floating(dtypeOf(args[1]))) };
        for (from, 0..) |d, i| {
            const gone = axes == null or for (axes.?[0..args[4]]) |x| {
                if (axisOf(x, from.len) == i) break true;
            } else false;
            if (gone and !keepdims) continue;
            out[0].dims[out[0].ndim] = if (gone) 1 else d;
            out[0].ndim += 1;
        }
        return 1;
    }
    if (comptime is.any(&.{"mlx_random_multivariate_normal"})) {
        const mean = h.shapeOf(args[1]);
        const cov = h.shapeOf(args[2]);
        out[0] = .{ .dtype = args[5] };
        const shape = dimsOf(args[3], args[4]);
        const all = [_][]const i32{ mean[0 .. mean.len - 1], cov[0 .. cov.len - 2], shape };
        for (all) |x| out[0].ndim = @max(out[0].ndim, x.len);
        for (all) |x| for (x, out[0].dims[out[0].ndim - x.len .. out[0].ndim]) |d, *o| if (d != 1) {
            o.* = d;
        };
        out[0].dims[out[0].ndim] = mean[mean.len - 1];
        out[0].ndim += 1;
        return 1;
    }
    return null;
}

fn realOf(dt: Dtype) Dtype {
    return if (dt == .complex64) .float32 else dt;
}
