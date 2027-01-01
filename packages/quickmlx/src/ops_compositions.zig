//! Stock MLX 0.33.0 `ops.cpp` & `einsum.cpp` composition exports (`#1369`).
//!
//! Covers all 24 assigned ops compositions in `bindings/mlx/unexported.tsv`:
//! `identity`, `full_like`, `concatenate` (no-axis), `stack` (no-axis), `unstack`,
//! `unstack_axis`, `pad_symmetric`, `isclose`, `allclose`, `count_nonzero`,
//! `count_nonzero_axis`, `count_nonzero_axes`, `number_of_elements`, `bartlett`,
//! `hanning`, `hamming`, `blackman`, `kron`, `tensordot`, `tensordot_axis`,
//! `inner`, `vecdot`, `unique`, `einsum`.

const std = @import("std");
const mlx = @import("mlx.zig");

const mlx_array = mlx.mlx_array;
const mlx_vector_array = mlx.mlx_vector_array;
const mlx_dtype = mlx.mlx_dtype;
const mlx_stream = mlx.mlx_stream;
const MAX_DIMS = 16;

fn normAxis(axis: c_int, ndim: usize) ?usize {
    const nd: i64 = @intCast(ndim);
    const ax: i64 = if (axis < 0) @as(i64, axis) + nd else @as(i64, axis);
    if (ax < 0 or ax >= nd) return null;
    return @intCast(ax);
}

fn scalarZero(dt: mlx_dtype, s: mlx_stream) ?mlx_array {
    const z_i = mlx.mlx_array_new_int(0);
    defer _ = mlx.mlx_array_free(z_i);
    if (dt == .int32) {
        var out = mlx.mlx_array_new();
        if (mlx.mlx_array_set(&out, z_i) != 0) return null;
        return out;
    }
    var out = mlx.mlx_array_new();
    if (mlx.mlx_astype(&out, z_i, dt, s) != 0) {
        _ = mlx.mlx_array_free(out);
        return null;
    }
    return out;
}

fn scalarU32(val: u32) mlx_array {
    var v = val;
    return mlx.mlx_array_new_data(&v, null, 0, .uint32);
}

fn emptyF32Array() mlx_array {
    const sh = [_]c_int{0};
    var dummy: f32 = 0.0;
    return mlx.mlx_array_new_data(&dummy, &sh, 1, .float32);
}

// ── Simple creations & shape/stack/pad compositions ──────────────────────────

pub fn mlx_identity(res: *mlx_array, n: c_int, dtype: mlx_dtype, s: mlx_stream) callconv(.c) c_int {
    return mlx.mlx_eye(res, n, n, 0, dtype, s);
}

pub fn mlx_full_like(res: *mlx_array, a: mlx_array, vals: mlx_array, dtype: mlx_dtype, s: mlx_stream) callconv(.c) c_int {
    if (a.ctx == null or vals.ctx == null) return mlx.failErr("[full_like] null input");
    const pair = [_]mlx_array{ a, vals };
    const in_vec = mlx.mlx_vector_array_new_data(&pair, 2);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var bc_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(bc_vec);
    if (mlx.mlx_broadcast_arrays(&bc_vec, in_vec, s) != 0) return mlx.failOpInner("mlx_full_like", &.{ a, vals });
    var bc_val = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bc_val);
    if (mlx.mlx_vector_array_get(&bc_val, bc_vec, 1) != 0) return mlx.failOpInner("mlx_full_like", &.{ a, vals });
    const nd = mlx.mlx_array_ndim(bc_val);
    if (nd > MAX_DIMS) return mlx.failErr("[full_like] rank exceeds MAX_DIMS");
    var sh: [MAX_DIMS]c_int = @splat(0);
    for (0..nd) |i| sh[i] = mlx.mlx_array_dim(bc_val, @intCast(i));
    return mlx.mlx_full(res, if (nd > 0) &sh else null, nd, bc_val, dtype, s);
}

pub fn mlx_concatenate(res: *mlx_array, arrays: mlx_vector_array, s: mlx_stream) callconv(.c) c_int {
    const n = mlx.mlx_vector_array_size(arrays);
    if (n == 0) return mlx.failErr("[concatenate] No arrays provided for concatenation");
    const flat_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(flat_vec);
    for (0..n) |i| {
        var elem = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(elem);
        if (mlx.mlx_vector_array_get(&elem, arrays, i) != 0) return mlx.failOpInner("mlx_concatenate", &.{});
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        if (mlx.mlx_flatten(&flat, elem, 0, -1, s) != 0) return mlx.failOpInner("mlx_concatenate", &.{});
        if (mlx.mlx_vector_array_append_value(flat_vec, flat) != 0) return mlx.failOpInner("mlx_concatenate", &.{});
    }
    return mlx.mlx_concatenate_axis(res, flat_vec, 0, s);
}

pub fn mlx_stack(res: *mlx_array, arrays: mlx_vector_array, s: mlx_stream) callconv(.c) c_int {
    return mlx.mlx_stack_axis(res, arrays, 0, s);
}

pub fn mlx_unstack_axis(res: *mlx_vector_array, a: mlx_array, axis: c_int, s: mlx_stream) callconv(.c) c_int {
    if (a.ctx == null) return mlx.failErr("[unstack] null input");
    const nd = mlx.mlx_array_ndim(a);
    const ax_u = normAxis(axis, nd) orelse return mlx.failErr("[unstack] axis out of bounds");
    const ax: c_int = @intCast(ax_u);
    const n = mlx.mlx_array_dim(a, ax);
    const out_vec = mlx.mlx_vector_array_new();
    if (out_vec.ctx == null) return mlx.failErr("out of memory");
    if (n > 0) {
        var parts = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(parts);
        if (mlx.mlx_split(&parts, a, n, ax, s) != 0) {
            _ = mlx.mlx_vector_array_free(out_vec);
            return mlx.failOp("mlx_unstack_axis", "invalid argument", &.{a});
        }
        const count = mlx.mlx_vector_array_size(parts);
        for (0..count) |i| {
            var part = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(part);
            if (mlx.mlx_vector_array_get(&part, parts, i) != 0) {
                _ = mlx.mlx_vector_array_free(out_vec);
                return mlx.failOp("mlx_unstack_axis", "invalid argument", &.{a});
            }
            var sq = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sq);
            if (mlx.mlx_squeeze_axis(&sq, part, ax, s) != 0) {
                _ = mlx.mlx_vector_array_free(out_vec);
                return mlx.failOp("mlx_unstack_axis", "invalid argument", &.{a});
            }
            if (mlx.mlx_vector_array_append_value(out_vec, sq) != 0) {
                _ = mlx.mlx_vector_array_free(out_vec);
                return mlx.failOp("mlx_unstack_axis", "invalid argument", &.{a});
            }
        }
    }
    if (res.ctx != null) _ = mlx.mlx_vector_array_free(res.*);
    res.* = out_vec;
    return 0;
}

pub fn mlx_unstack(res: *mlx_vector_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    return mlx_unstack_axis(res, a, 0, s);
}

pub fn mlx_pad_symmetric(
    res: *mlx_array,
    a: mlx_array,
    pad_width: c_int,
    pad_value: mlx_array,
    mode: ?[*:0]const u8,
    s: mlx_stream,
) callconv(.c) c_int {
    if (a.ctx == null) return mlx.failErr("[pad] null input");
    const nd = mlx.mlx_array_ndim(a);
    if (nd > MAX_DIMS) return mlx.failErr("[pad] rank exceeds MAX_DIMS");
    var axes: [MAX_DIMS]c_int = @splat(0);
    var pads: [MAX_DIMS]c_int = @splat(pad_width);
    for (0..nd) |i| axes[i] = @intCast(i);
    return mlx.mlx_pad(
        res,
        a,
        if (nd > 0) &axes else null,
        nd,
        if (nd > 0) &pads else null,
        nd,
        if (nd > 0) &pads else null,
        nd,
        pad_value,
        mode,
        s,
    );
}

// ── isclose / allclose ───────────────────────────────────────────────────────

pub fn mlx_isclose(
    res: *mlx_array,
    a: mlx_array,
    b: mlx_array,
    rtol: f64,
    atol: f64,
    equal_nan: bool,
    s: mlx_stream,
) callconv(.c) c_int {
    if (a.ctx == null or b.ctx == null) return mlx.failErr("[isclose] null input");
    const is_f64 = (mlx.mlx_array_dtype(a) == .float64 or mlx.mlx_array_dtype(b) == .float64);
    if (is_f64 and !mlx.isCpuStream(s)) return mlx.failErr("[isclose] float64 is not supported on the GPU");
    // Match Stock MLX `ops.cpp:3651-3653`: `atol` and `rtol` are created as `float32` scalars even
    // for `float64` inputs (promotes with `a`/`b` after f32 rounding).
    const atol_arr = mlx.mlx_array_new_float(@floatCast(atol));
    defer _ = mlx.mlx_array_free(atol_arr);
    const rtol_arr = mlx.mlx_array_new_float(@floatCast(rtol));
    defer _ = mlx.mlx_array_free(rtol_arr);

    var abs_b = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(abs_b);
    if (mlx.mlx_abs(&abs_b, b, s) != 0) return mlx.failOpInner("mlx_isclose", &.{ a, b });

    var rtol_b = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rtol_b);
    if (mlx.mlx_multiply(&rtol_b, rtol_arr, abs_b, s) != 0) return mlx.failOpInner("mlx_isclose", &.{ a, b });

    var rhs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rhs);
    if (mlx.mlx_add(&rhs, atol_arr, rtol_b, s) != 0) return mlx.failOpInner("mlx_isclose", &.{ a, b });

    var diff = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(diff);
    if (mlx.mlx_subtract(&diff, a, b, s) != 0) return mlx.failOpInner("mlx_isclose", &.{ a, b });

    var lhs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lhs);
    if (mlx.mlx_abs(&lhs, diff, s) != 0) return mlx.failOpInner("mlx_isclose", &.{ a, b });

    var out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out);
    if (mlx.mlx_less_equal(&out, lhs, rhs, s) != 0) return mlx.failOpInner("mlx_isclose", &.{ a, b });

    var a_pos = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a_pos);
    var b_pos = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_pos);
    var a_neg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a_neg);
    var b_neg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_neg);
    if (mlx.mlx_isposinf(&a_pos, a, s) != 0) return mlx.failOpInner("mlx_isclose", &.{ a, b });
    if (mlx.mlx_isposinf(&b_pos, b, s) != 0) return mlx.failOpInner("mlx_isclose", &.{ a, b });
    if (mlx.mlx_isneginf(&a_neg, a, s) != 0) return mlx.failOpInner("mlx_isclose", &.{ a, b });
    if (mlx.mlx_isneginf(&b_neg, b, s) != 0) return mlx.failOpInner("mlx_isclose", &.{ a, b });

    var a_inf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a_inf);
    var b_inf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_inf);
    var any_inf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(any_inf);
    if (mlx.mlx_logical_or(&a_inf, a_pos, a_neg, s) != 0) return mlx.failOpInner("mlx_isclose", &.{ a, b });
    if (mlx.mlx_logical_or(&b_inf, b_pos, b_neg, s) != 0) return mlx.failOpInner("mlx_isclose", &.{ a, b });
    if (mlx.mlx_logical_or(&any_inf, a_inf, b_inf, s) != 0) return mlx.failOpInner("mlx_isclose", &.{ a, b });

    var both_pos = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(both_pos);
    var both_neg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(both_neg);
    var both_inf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(both_inf);
    if (mlx.mlx_logical_and(&both_pos, a_pos, b_pos, s) != 0) return mlx.failOpInner("mlx_isclose", &.{ a, b });
    if (mlx.mlx_logical_and(&both_neg, a_neg, b_neg, s) != 0) return mlx.failOpInner("mlx_isclose", &.{ a, b });
    if (mlx.mlx_logical_or(&both_inf, both_pos, both_neg, s) != 0) return mlx.failOpInner("mlx_isclose", &.{ a, b });

    var not_any_inf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(not_any_inf);
    if (mlx.mlx_logical_not(&not_any_inf, any_inf, s) != 0) return mlx.failOpInner("mlx_isclose", &.{ a, b });

    var masked = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(masked);
    if (mlx.mlx_logical_and(&masked, out, not_any_inf, s) != 0) return mlx.failOpInner("mlx_isclose", &.{ a, b });

    var res_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(res_arr);
    if (mlx.mlx_logical_or(&res_arr, masked, both_inf, s) != 0) return mlx.failOpInner("mlx_isclose", &.{ a, b });

    if (equal_nan) {
        var na = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(na);
        var nb = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(nb);
        var both_nan = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(both_nan);
        if (mlx.mlx_isnan(&na, a, s) != 0) return mlx.failOpInner("mlx_isclose", &.{ a, b });
        if (mlx.mlx_isnan(&nb, b, s) != 0) return mlx.failOpInner("mlx_isclose", &.{ a, b });
        if (mlx.mlx_logical_and(&both_nan, na, nb, s) != 0) return mlx.failOpInner("mlx_isclose", &.{ a, b });
        return mlx.mlx_logical_or(res, res_arr, both_nan, s);
    }
    return mlx.mlx_array_set(res, res_arr);
}

pub fn mlx_allclose(
    res: *mlx_array,
    a: mlx_array,
    b: mlx_array,
    rtol: f64,
    atol: f64,
    equal_nan: bool,
    s: mlx_stream,
) callconv(.c) c_int {
    var ic = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ic);
    if (mlx_isclose(&ic, a, b, rtol, atol, equal_nan, s) != 0) return mlx.failOpInner("mlx_allclose", &.{ a, b });
    return mlx.mlx_all(res, ic, false, s);
}

// ── count_nonzero* & number_of_elements ──────────────────────────────────────

pub fn mlx_count_nonzero_axes(
    res: *mlx_array,
    a: mlx_array,
    axes: ?[*]const c_int,
    axes_num: usize,
    keepdims: bool,
    s: mlx_stream,
) callconv(.c) c_int {
    if (a.ctx == null) return mlx.failErr("[count_nonzero] null input");
    const zero = scalarZero(mlx.mlx_array_dtype(a), s) orelse return mlx.failOp("mlx_count_nonzero_axes", "invalid argument", &.{a});
    defer _ = mlx.mlx_array_free(zero);
    var neq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(neq);
    if (mlx.mlx_not_equal(&neq, a, zero, s) != 0) return mlx.failOpInner("mlx_count_nonzero_axes", &.{a});
    var nz = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(nz);
    if (mlx.mlx_astype(&nz, neq, .int32, s) != 0) return mlx.failOpInner("mlx_count_nonzero_axes", &.{a});
    if (axes_num == 0) {
        return mlx.mlx_array_set(res, nz);
    }
    return mlx.mlx_sum_axes(res, nz, axes, axes_num, keepdims, s);
}

pub fn mlx_count_nonzero_axis(
    res: *mlx_array,
    a: mlx_array,
    axis: c_int,
    keepdims: bool,
    s: mlx_stream,
) callconv(.c) c_int {
    const ax = [_]c_int{axis};
    return mlx_count_nonzero_axes(res, a, &ax, 1, keepdims, s);
}

pub fn mlx_count_nonzero(
    res: *mlx_array,
    a: mlx_array,
    keepdims: bool,
    s: mlx_stream,
) callconv(.c) c_int {
    if (a.ctx == null) return mlx.failErr("[count_nonzero] null input");
    const nd = mlx.mlx_array_ndim(a);
    if (nd > MAX_DIMS) return mlx.failErr("[count_nonzero] rank exceeds MAX_DIMS");
    var axes: [MAX_DIMS]c_int = @splat(0);
    for (0..nd) |i| axes[i] = @intCast(i);
    return mlx_count_nonzero_axes(res, a, if (nd > 0) &axes else null, nd, keepdims, s);
}

pub fn mlx_number_of_elements(
    res: *mlx_array,
    a: mlx_array,
    axes: ?[*]const c_int,
    axes_num: usize,
    inverted: bool,
    dtype: mlx_dtype,
    s: mlx_stream,
) callconv(.c) c_int {
    if (a.ctx == null) return mlx.failErr("[number_of_elements] null input");
    const nd = mlx.mlx_array_ndim(a);
    var numel: f64 = 1.0;
    if (axes_num > 0) {
        const ap = axes orelse return mlx.failErr("[number_of_elements] null axes");
        if (nd == 0) return mlx.failErr("[number_of_elements] invalid axis for 0-D array");
        for (0..axes_num) |i| {
            const ax = normAxis(ap[i], nd) orelse return mlx.failErr("[number_of_elements] axis out of bounds");
            numel *= @floatFromInt(mlx.mlx_array_dim(a, @intCast(ax)));
        }
    }
    const val: f64 = if (inverted) 1.0 / numel else numel;
    if (dtype == .float64) {
        const d = mlx.mlx_array_new_double(val);
        defer _ = mlx.mlx_array_free(d);
        return mlx.mlx_array_set(res, d);
    }
    if (dtype == .float16) {
        // Match Stock MLX `NumberOfElements::eval` (`common.cpp:104`): single f64 -> f16 rounding.
        var h: f16 = @floatCast(val);
        const src = mlx.mlx_array_new_data(&h, null, 0, .float16);
        defer _ = mlx.mlx_array_free(src);
        return mlx.mlx_array_set(res, src);
    }
    if (dtype == .int32 or dtype == .int64 or dtype == .uint32 or dtype == .uint64 or dtype == .int16 or dtype == .uint16 or dtype == .int8 or dtype == .uint8 or dtype == .bool_) {
        var v_i64: i64 = @intFromFloat(val);
        const src = mlx.mlx_array_new_data(&v_i64, null, 0, .int64);
        defer _ = mlx.mlx_array_free(src);
        return mlx.mlx_astype(res, src, dtype, s);
    }
    const src = mlx.mlx_array_new_float(@floatCast(val));
    defer _ = mlx.mlx_array_free(src);
    if (dtype == .float32) return mlx.mlx_array_set(res, src);
    return mlx.mlx_astype(res, src, dtype, s);
}

// ── 4 Window functions (`ops.cpp:2805-2880`) ─────────────────────────────────

pub fn mlx_bartlett(res: *mlx_array, M: c_int, s: mlx_stream) callconv(.c) c_int {
    if (M < 1) {
        const e = emptyF32Array();
        defer _ = mlx.mlx_array_free(e);
        return mlx.mlx_array_set(res, e);
    }
    if (M == 1) {
        const sh = [_]c_int{1};
        return mlx.mlx_ones(res, &sh, 1, .float32, s);
    }
    var n = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(n);
    if (mlx.mlx_arange(&n, 0.0, @floatFromInt(M), 1.0, .float32, s) != 0) return mlx.failOpInner("mlx_bartlett", &.{});

    const factor = mlx.mlx_array_new_float(2.0 / @as(f32, @floatFromInt(M - 1)));
    defer _ = mlx.mlx_array_free(factor);
    const one = mlx.mlx_array_new_float(1.0);
    defer _ = mlx.mlx_array_free(one);

    var prod = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prod);
    if (mlx.mlx_multiply(&prod, factor, n, s) != 0) return mlx.failOpInner("mlx_bartlett", &.{});

    var term = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(term);
    if (mlx.mlx_subtract(&term, prod, one, s) != 0) return mlx.failOpInner("mlx_bartlett", &.{});

    var ab = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ab);
    if (mlx.mlx_abs(&ab, term, s) != 0) return mlx.failOpInner("mlx_bartlett", &.{});

    return mlx.mlx_subtract(res, one, ab, s);
}

pub fn mlx_hanning(res: *mlx_array, M: c_int, s: mlx_stream) callconv(.c) c_int {
    if (M < 1) {
        const e = emptyF32Array();
        defer _ = mlx.mlx_array_free(e);
        return mlx.mlx_array_set(res, e);
    }
    if (M == 1) {
        const sh = [_]c_int{1};
        return mlx.mlx_ones(res, &sh, 1, .float32, s);
    }
    var n = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(n);
    if (mlx.mlx_arange(&n, 0.0, @floatFromInt(M), 1.0, .float32, s) != 0) return mlx.failOpInner("mlx_hanning", &.{});

    const factor = mlx.mlx_array_new_float(@floatCast(std.math.pi / @as(f64, @floatFromInt(M - 1))));
    defer _ = mlx.mlx_array_free(factor);

    var arg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(arg);
    if (mlx.mlx_multiply(&arg, factor, n, s) != 0) return mlx.failOpInner("mlx_hanning", &.{});

    var sn = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sn);
    if (mlx.mlx_sin(&sn, arg, s) != 0) return mlx.failOpInner("mlx_hanning", &.{});

    return mlx.mlx_square(res, sn, s);
}

pub fn mlx_hamming(res: *mlx_array, M: c_int, s: mlx_stream) callconv(.c) c_int {
    if (M < 1) {
        const e = emptyF32Array();
        defer _ = mlx.mlx_array_free(e);
        return mlx.mlx_array_set(res, e);
    }
    if (M == 1) {
        const sh = [_]c_int{1};
        return mlx.mlx_ones(res, &sh, 1, .float32, s);
    }
    var n = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(n);
    if (mlx.mlx_arange(&n, 0.0, @floatFromInt(M), 1.0, .float32, s) != 0) return mlx.failOpInner("mlx_hamming", &.{});

    const factor = mlx.mlx_array_new_float(@floatCast((2.0 * std.math.pi) / @as(f64, @floatFromInt(M - 1))));
    defer _ = mlx.mlx_array_free(factor);
    const c_left = mlx.mlx_array_new_float(0.54);
    defer _ = mlx.mlx_array_free(c_left);
    const c_right = mlx.mlx_array_new_float(0.46);
    defer _ = mlx.mlx_array_free(c_right);

    var arg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(arg);
    if (mlx.mlx_multiply(&arg, factor, n, s) != 0) return mlx.failOpInner("mlx_hamming", &.{});

    var cs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cs);
    if (mlx.mlx_cos(&cs, arg, s) != 0) return mlx.failOpInner("mlx_hamming", &.{});

    var prod = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prod);
    if (mlx.mlx_multiply(&prod, c_right, cs, s) != 0) return mlx.failOpInner("mlx_hamming", &.{});

    return mlx.mlx_subtract(res, c_left, prod, s);
}

pub fn mlx_blackman(res: *mlx_array, M: c_int, s: mlx_stream) callconv(.c) c_int {
    if (M < 1) {
        const e = emptyF32Array();
        defer _ = mlx.mlx_array_free(e);
        return mlx.mlx_array_set(res, e);
    }
    if (M == 1) {
        const sh = [_]c_int{1};
        return mlx.mlx_ones(res, &sh, 1, .float32, s);
    }
    var n = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(n);
    if (mlx.mlx_arange(&n, 0.0, @floatFromInt(M), 1.0, .float32, s) != 0) return mlx.failOpInner("mlx_blackman", &.{});

    const factor = mlx.mlx_array_new_float(@floatCast((2.0 * std.math.pi) / @as(f64, @floatFromInt(M - 1))));
    defer _ = mlx.mlx_array_free(factor);
    const alpha = mlx.mlx_array_new_float(0.34);
    defer _ = mlx.mlx_array_free(alpha);
    const beta = mlx.mlx_array_new_float(0.5);
    defer _ = mlx.mlx_array_free(beta);
    const gamma = mlx.mlx_array_new_float(0.16);
    defer _ = mlx.mlx_array_free(gamma);

    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    if (mlx.mlx_multiply(&x, factor, n, s) != 0) return mlx.failOpInner("mlx_blackman", &.{});

    var cos_x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cos_x);
    if (mlx.mlx_cos(&cos_x, x, s) != 0) return mlx.failOpInner("mlx_blackman", &.{});

    var term1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(term1);
    if (mlx.mlx_multiply(&term1, beta, cos_x, s) != 0) return mlx.failOpInner("mlx_blackman", &.{});

    var cos_sq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cos_sq);
    if (mlx.mlx_square(&cos_sq, cos_x, s) != 0) return mlx.failOpInner("mlx_blackman", &.{});

    var term2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(term2);
    if (mlx.mlx_multiply(&term2, gamma, cos_sq, s) != 0) return mlx.failOpInner("mlx_blackman", &.{});

    var diff = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(diff);
    if (mlx.mlx_subtract(&diff, alpha, term1, s) != 0) return mlx.failOpInner("mlx_blackman", &.{});

    return mlx.mlx_add(res, diff, term2, s);
}

// ── kron / tensordot / inner / vecdot ────────────────────────────────────────

pub fn mlx_kron(res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int {
    if (a.ctx == null or b.ctx == null) return mlx.failErr("[kron] null input");
    if (mlx.mlx_array_size(a) == 0 or mlx.mlx_array_size(b) == 0) {
        return mlx.failErr("[kron] Input arrays cannot be empty.");
    }
    const a_nd = mlx.mlx_array_ndim(a);
    const b_nd = mlx.mlx_array_ndim(b);
    const nd = @max(a_nd, b_nd);
    if (2 * nd > MAX_DIMS) return mlx.failErr("[kron] rank exceeds MAX_DIMS");

    var a_sh: [MAX_DIMS]c_int = @splat(1);
    var b_sh: [MAX_DIMS]c_int = @splat(1);
    var out_sh: [MAX_DIMS]c_int = @splat(1);

    var i_a: isize = @intCast(nd);
    var j_a: isize = @intCast(a_nd);
    while (j_a > 0) {
        j_a -= 1;
        i_a -= 1;
        const d = mlx.mlx_array_dim(a, @intCast(j_a));
        a_sh[@intCast(2 * i_a)] = d;
        const wide: i64 = @as(i64, out_sh[@intCast(i_a)]) * d;
        out_sh[@intCast(i_a)] = std.math.cast(c_int, wide) orelse return mlx.failShapeDim("kron", wide);
    }
    var i_b: isize = @intCast(nd);
    var j_b: isize = @intCast(b_nd);
    while (j_b > 0) {
        j_b -= 1;
        i_b -= 1;
        const d = mlx.mlx_array_dim(b, @intCast(j_b));
        b_sh[@intCast(2 * i_b + 1)] = d;
        const wide: i64 = @as(i64, out_sh[@intCast(i_b)]) * d;
        out_sh[@intCast(i_b)] = std.math.cast(c_int, wide) orelse return mlx.failShapeDim("kron", wide);
    }

    var ra = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ra);
    if (mlx.mlx_reshape(&ra, a, if (nd > 0) &a_sh else null, 2 * nd, s) != 0) return mlx.failOpInner("mlx_kron", &.{ a, b });

    var rb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rb);
    if (mlx.mlx_reshape(&rb, b, if (nd > 0) &b_sh else null, 2 * nd, s) != 0) return mlx.failOpInner("mlx_kron", &.{ a, b });

    var prod = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prod);
    if (mlx.mlx_multiply(&prod, ra, rb, s) != 0) return mlx.failOpInner("mlx_kron", &.{ a, b });

    return mlx.mlx_reshape(res, prod, if (nd > 0) &out_sh else null, nd, s);
}

pub fn mlx_tensordot(
    res: *mlx_array,
    a: mlx_array,
    b: mlx_array,
    axes_a: ?[*]const c_int,
    axes_a_num: usize,
    axes_b: ?[*]const c_int,
    axes_b_num: usize,
    s: mlx_stream,
) callconv(.c) c_int {
    if (a.ctx == null or b.ctx == null) return mlx.failErr("[tensordot] null input");
    if (axes_a_num != axes_b_num) {
        return mlx.failErr("[tensordot] axes must have the same size.");
    }
    const a_nd = mlx.mlx_array_ndim(a);
    const b_nd = mlx.mlx_array_ndim(b);
    if (a_nd > MAX_DIMS or b_nd > MAX_DIMS) return mlx.failErr("[tensordot] rank exceeds MAX_DIMS");

    var cdims1: [MAX_DIMS]bool = @splat(false);
    var cdims2: [MAX_DIMS]bool = @splat(false);
    var na_buf: [MAX_DIMS]c_int = @splat(0);
    var nb_buf: [MAX_DIMS]c_int = @splat(0);
    var csize: i64 = 1;

    if (axes_a_num > 0) {
        const ap = axes_a orelse return mlx.failErr("[tensordot] null axes_a");
        const bp = axes_b orelse return mlx.failErr("[tensordot] null axes_b");
        for (0..axes_a_num) |i| {
            const ax_a = normAxis(ap[i], a_nd) orelse return mlx.failErr("[tensordot] axis_a out of bounds");
            const ax_b = normAxis(bp[i], b_nd) orelse return mlx.failErr("[tensordot] axis_b out of bounds");
            const da = mlx.mlx_array_dim(a, @intCast(ax_a));
            const db = mlx.mlx_array_dim(b, @intCast(ax_b));
            if (da != db) {
                return mlx.failErr("[tensordot] a and b must have the same shape on the contracted axes.");
            }
            csize *= da;
            cdims1[ax_a] = true;
            cdims2[ax_b] = true;
            na_buf[i] = @intCast(ax_a);
            nb_buf[i] = @intCast(ax_b);
        }
    }

    var t1: [MAX_DIMS]c_int = @splat(0);
    var t1_len: usize = 0;
    var t2: [MAX_DIMS]c_int = @splat(0);
    var t2_len: usize = 0;
    var rshape: [MAX_DIMS]c_int = @splat(0);
    var r_len: usize = 0;
    var size1: i64 = 1;
    var size2: i64 = 1;

    for (0..a_nd) |i| {
        if (!cdims1[i]) {
            t1[t1_len] = @intCast(i);
            t1_len += 1;
            const d = mlx.mlx_array_dim(a, @intCast(i));
            size1 *= d;
            if (r_len >= MAX_DIMS) return mlx.failErr("[tensordot] output rank exceeds MAX_DIMS");
            rshape[r_len] = d;
            r_len += 1;
        }
    }
    for (0..axes_a_num) |i| {
        t1[t1_len] = na_buf[i];
        t1_len += 1;
    }
    for (0..axes_b_num) |i| {
        t2[t2_len] = nb_buf[i];
        t2_len += 1;
    }
    for (0..b_nd) |i| {
        if (!cdims2[i]) {
            t2[t2_len] = @intCast(i);
            t2_len += 1;
            const d = mlx.mlx_array_dim(b, @intCast(i));
            size2 *= d;
            if (r_len >= MAX_DIMS) return mlx.failErr("[tensordot] output rank exceeds MAX_DIMS");
            rshape[r_len] = d;
            r_len += 1;
        }
    }

    const common = std.math.cast(c_int, csize) orelse return mlx.failShapeDim("tensordot", csize);
    const x_sh = [_]c_int{ std.math.cast(c_int, size1) orelse return mlx.failShapeDim("tensordot", size1), common };
    const y_sh = [_]c_int{ common, std.math.cast(c_int, size2) orelse return mlx.failShapeDim("tensordot", size2) };

    var xt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xt);
    if (a_nd > 0) {
        if (mlx.mlx_transpose_axes(&xt, a, &t1, t1_len, s) != 0) return mlx.failOpInner("mlx_tensordot", &.{ a, b });
    } else {
        if (mlx.mlx_array_set(&xt, a) != 0) return mlx.failOpInner("mlx_tensordot", &.{ a, b });
    }
    var xr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xr);
    if (mlx.mlx_reshape(&xr, xt, &x_sh, 2, s) != 0) return mlx.failOpInner("mlx_tensordot", &.{ a, b });

    var yt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(yt);
    if (b_nd > 0) {
        if (mlx.mlx_transpose_axes(&yt, b, &t2, t2_len, s) != 0) return mlx.failOpInner("mlx_tensordot", &.{ a, b });
    } else {
        if (mlx.mlx_array_set(&yt, b) != 0) return mlx.failOpInner("mlx_tensordot", &.{ a, b });
    }
    var yr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(yr);
    if (mlx.mlx_reshape(&yr, yt, &y_sh, 2, s) != 0) return mlx.failOpInner("mlx_tensordot", &.{ a, b });

    var mm = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mm);
    if (mlx.mlx_matmul(&mm, xr, yr, s) != 0) return mlx.failOpInner("mlx_tensordot", &.{ a, b });

    return mlx.mlx_reshape(res, mm, if (r_len > 0) &rshape else null, r_len, s);
}

pub fn mlx_tensordot_axis(
    res: *mlx_array,
    a: mlx_array,
    b: mlx_array,
    axis: c_int,
    s: mlx_stream,
) callconv(.c) c_int {
    if (a.ctx == null or b.ctx == null) return mlx.failErr("[tensordot] null input");
    if (axis < 0) return mlx.failErr("[tensordot] axis must be greater or equal to 0.");
    const min_nd: c_int = @intCast(@min(mlx.mlx_array_ndim(a), mlx.mlx_array_ndim(b)));
    if (axis > min_nd) {
        return mlx.failErr("[tensordot] axis must be less than the number of dimensions of a and b.");
    }
    const n: usize = @intCast(axis);
    var adims: [MAX_DIMS]c_int = @splat(0);
    var bdims: [MAX_DIMS]c_int = @splat(0);
    for (0..n) |i| {
        bdims[i] = @intCast(i);
        adims[i] = @as(c_int, @intCast(i)) - axis;
    }
    return mlx_tensordot(res, a, b, if (n > 0) &adims else null, n, if (n > 0) &bdims else null, n, s);
}

pub fn mlx_inner(res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int {
    if (a.ctx == null or b.ctx == null) return mlx.failErr("[inner] null input");
    const a_nd = mlx.mlx_array_ndim(a);
    const b_nd = mlx.mlx_array_ndim(b);
    if (a_nd == 0 or b_nd == 0) return mlx.mlx_multiply(res, a, b, s);
    if (mlx.mlx_array_dim(a, @intCast(a_nd - 1)) != mlx.mlx_array_dim(b, @intCast(b_nd - 1))) {
        return mlx.failErr("[inner] a and b must have the same last dimension.");
    }
    const ax = [_]c_int{-1};
    return mlx_tensordot(res, a, b, &ax, 1, &ax, 1, s);
}

pub fn mlx_vecdot(res: *mlx_array, a: mlx_array, b: mlx_array, axis: c_int, s: mlx_stream) callconv(.c) c_int {
    if (a.ctx == null or b.ctx == null) return mlx.failErr("[vecdot] null input");
    const a_nd = mlx.mlx_array_ndim(a);
    const b_nd = mlx.mlx_array_ndim(b);
    if (a_nd == 0 or b_nd == 0) return mlx.failErr("[vecdot] inputs must be at least 1D.");
    const ax = normAxis(axis, a_nd) orelse return mlx.failErr("[vecdot] axis is out of bounds.");
    if (axis < 0) {
        if (@as(i64, axis) + @as(i64, @intCast(b_nd)) != @as(i64, @intCast(ax))) {
            return mlx.failErr("[vecdot] axis is out of bounds.");
        }
    } else {
        if (@as(usize, @intCast(axis)) >= b_nd) {
            return mlx.failErr("[vecdot] axis is out of bounds.");
        }
    }
    if (mlx.mlx_array_dim(a, @intCast(ax)) != mlx.mlx_array_dim(b, @intCast(ax))) {
        return mlx.failErr("[vecdot] a and b must have the same size along axis.");
    }
    var prod = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prod);
    if (mlx.mlx_array_dtype(a) == .complex64) {
        var conj_a = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(conj_a);
        if (mlx.mlx_conjugate(&conj_a, a, s) != 0) return mlx.failOpInner("mlx_vecdot", &.{ a, b });
        if (mlx.mlx_multiply(&prod, conj_a, b, s) != 0) return mlx.failOpInner("mlx_vecdot", &.{ a, b });
    } else {
        if (mlx.mlx_multiply(&prod, a, b, s) != 0) return mlx.failOpInner("mlx_vecdot", &.{ a, b });
    }
    return mlx.mlx_sum_axis(res, prod, @intCast(ax), false, s);
}

// ── unique (`ops.cpp:3063-3185`) ─────────────────────────────────────────────

pub fn mlx_unique(
    res: *mlx_vector_array,
    a: mlx_array,
    size: c_int,
    return_index: bool,
    return_inverse: bool,
    return_counts: bool,
    fill_value: mlx_array,
    s: mlx_stream,
) callconv(.c) c_int {
    if (a.ctx == null) return mlx.failErr("[unique] null input");
    if (size < 0) return mlx.failErr("[unique] Received negative size.");
    const has_fill = (fill_value.ctx != null);
    if (has_fill and mlx.mlx_array_size(fill_value) != 1) {
        return mlx.failErr("[unique] Fill value must have one element.");
    }

    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    if (mlx.mlx_flatten(&flat, a, 0, -1, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });
    const n: c_int = @intCast(mlx.mlx_array_size(flat));
    const flat_dt = mlx.mlx_array_dtype(flat);

    const a_nd = mlx.mlx_array_ndim(a);
    if (a_nd > MAX_DIMS) return mlx.failErr("[unique] rank exceeds MAX_DIMS");
    var a_sh: [MAX_DIMS]c_int = @splat(0);
    for (0..a_nd) |i| a_sh[i] = mlx.mlx_array_dim(a, @intCast(i));

    const out_vec = mlx.mlx_vector_array_new();
    var ok = false;
    defer if (!ok) {
        _ = mlx.mlx_vector_array_free(out_vec);
    };

    if (n == 0) {
        if (size > 0 and !has_fill) {
            return mlx.failErr("[unique] A fill value is required for an empty input with a non-zero size.");
        }
        if (size == 0) {
            if (mlx.mlx_vector_array_append_value(out_vec, flat) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });
        } else {
            var fv0 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(fv0);
            if (mlx.mlx_reshape(&fv0, fill_value, null, 0, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });
            var fv_cast = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(fv_cast);
            if (mlx.mlx_astype(&fv_cast, fv0, flat_dt, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });
            const sh = [_]c_int{size};
            var vals = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(vals);
            if (mlx.mlx_full(&vals, &sh, 1, fv_cast, flat_dt, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });
            if (mlx.mlx_vector_array_append_value(out_vec, vals) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });
        }
        const sz_sh = [_]c_int{size};
        if (return_index) {
            var idx = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(idx);
            if (mlx.mlx_zeros(&idx, &sz_sh, 1, .uint32, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });
            if (mlx.mlx_vector_array_append_value(out_vec, idx) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });
        }
        if (return_inverse) {
            var inv = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(inv);
            if (mlx.mlx_zeros(&inv, if (a_nd > 0) &a_sh else null, a_nd, .uint32, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });
            if (mlx.mlx_vector_array_append_value(out_vec, inv) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });
        }
        if (return_counts) {
            var cnt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cnt);
            if (mlx.mlx_zeros(&cnt, &sz_sh, 1, .int32, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });
            if (mlx.mlx_vector_array_append_value(out_vec, cnt) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });
        }
        ok = true;
        if (res.ctx != null) _ = mlx.mlx_vector_array_free(res.*);
        res.* = out_vec;
        return 0;
    }

    var order = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(order);
    var sorted = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sorted);
    if (return_index or return_inverse) {
        if (mlx.mlx_argsort_axis(&order, flat, 0, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });
        if (mlx.mlx_take_axis(&sorted, flat, order, 0, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });
    } else {
        if (mlx.mlx_sort_axis(&sorted, flat, 0, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });
    }

    // boundary = concat({[true], sorted[1..n] != sorted[0..n-1]}, axis=0)
    var true_val = true;
    const sh1 = [_]c_int{1};
    const first_true = mlx.mlx_array_new_data(&true_val, &sh1, 1, .bool_);
    defer _ = mlx.mlx_array_free(first_true);

    var boundary = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(boundary);
    if (n == 1) {
        if (mlx.mlx_array_set(&boundary, first_true) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });
    } else {
        const st1 = [_]c_int{1};
        const sp1 = [_]c_int{n};
        const st0 = [_]c_int{0};
        const sp0 = [_]c_int{n - 1};
        const str1 = [_]c_int{1};
        var s_hi = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(s_hi);
        var s_lo = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(s_lo);
        if (mlx.mlx_slice(&s_hi, sorted, &st1, 1, &sp1, 1, &str1, 1, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });
        if (mlx.mlx_slice(&s_lo, sorted, &st0, 1, &sp0, 1, &str1, 1, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });
        var neq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(neq);
        if (mlx.mlx_not_equal(&neq, s_hi, s_lo, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });
        const pair = [_]mlx_array{ first_true, neq };
        const pvec = mlx.mlx_vector_array_new_data(&pair, 2);
        defer _ = mlx.mlx_vector_array_free(pvec);
        if (mlx.mlx_concatenate_axis(&boundary, pvec, 0, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });
    }

    // group = cumsum(astype(boundary, uint32), axis=0, reverse=false, inclusive=true) - 1
    var b_u32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_u32);
    if (mlx.mlx_astype(&b_u32, boundary, .uint32, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });

    var cs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cs);
    if (mlx.mlx_cumsum_axis(&cs, b_u32, 0, false, true, .{ .value = .uint32, .has_value = false }, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });

    const one_u32 = scalarU32(1);
    defer _ = mlx.mlx_array_free(one_u32);
    var group = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(group);
    if (mlx.mlx_subtract(&group, cs, one_u32, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });

    var fill = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(fill);
    if (has_fill) {
        var fv0 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(fv0);
        if (mlx.mlx_reshape(&fv0, fill_value, null, 0, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });
        if (mlx.mlx_astype(&fill, fv0, flat_dt, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });
    } else {
        const st0 = [_]c_int{0};
        const sp1 = [_]c_int{1};
        const str1 = [_]c_int{1};
        if (mlx.mlx_slice(&fill, sorted, &st0, 1, &sp1, 1, &str1, 1, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });
    }

    // Stock `mlx/ops.cpp:3147-3167`: scatter_max on uint32 (no int32 cast, uses Scatter kernels).
    const buffer_size: c_int = @max(n, size);
    const buf_sh = [_]c_int{buffer_size};
    var z_buf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(z_buf);
    if (mlx.mlx_zeros(&z_buf, &buf_sh, 1, .uint32, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });

    var ar_u32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ar_u32);
    if (mlx.mlx_arange(&ar_u32, 0.0, @floatFromInt(n), 1.0, .uint32, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });

    var ar_p1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ar_p1);
    if (mlx.mlx_add(&ar_p1, ar_u32, one_u32, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });

    const zero_u32 = scalarU32(0);
    defer _ = mlx.mlx_array_free(zero_u32);
    var cand = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cand);
    if (mlx.mlx_where(&cand, boundary, ar_p1, zero_u32, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });

    var cand_exp = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cand_exp);
    if (mlx.mlx_expand_dims(&cand_exp, cand, 1, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });

    const group_arrs = [_]mlx_array{group};
    const group_vec = mlx.mlx_vector_array_new_data(&group_arrs, 1);
    defer _ = mlx.mlx_vector_array_free(group_vec);
    const ax0 = [_]c_int{0};

    var slots_full = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(slots_full);
    if (mlx.mlx_scatter_max(&slots_full, z_buf, group_vec, cand_exp, &ax0, 1, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });

    const sl_st = [_]c_int{0};
    const sl_sp = [_]c_int{size};
    const sl_str = [_]c_int{1};
    var slots = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(slots);
    if (mlx.mlx_slice(&slots, slots_full, &sl_st, 1, &sl_sp, 1, &sl_str, 1, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });

    var used = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(used);
    if (mlx.mlx_greater(&used, slots, zero_u32, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });

    var slots_clamped = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(slots_clamped);
    if (mlx.mlx_maximum(&slots_clamped, slots, one_u32, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });

    var positions = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(positions);
    if (mlx.mlx_subtract(&positions, slots_clamped, one_u32, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });

    var taken_vals = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(taken_vals);
    if (mlx.mlx_take_axis(&taken_vals, sorted, positions, 0, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });

    var unique_vals = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(unique_vals);
    if (mlx.mlx_where(&unique_vals, used, taken_vals, fill, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });
    if (mlx.mlx_vector_array_append_value(out_vec, unique_vals) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });

    if (return_index) {
        var idx_out = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(idx_out);
        if (mlx.mlx_take_axis(&idx_out, order, positions, 0, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });
        if (mlx.mlx_vector_array_append_value(out_vec, idx_out) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });
    }

    if (return_inverse) {
        const max_g = scalarU32(@intCast(@max(size - 1, 0)));
        defer _ = mlx.mlx_array_free(max_g);
        var clamped = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(clamped);
        if (mlx.mlx_minimum(&clamped, group, max_g, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });

        var clamped_exp = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(clamped_exp);
        if (mlx.mlx_expand_dims(&clamped_exp, clamped, 1, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });

        const n_sh = [_]c_int{n};
        var z_inv = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(z_inv);
        if (mlx.mlx_zeros(&z_inv, &n_sh, 1, .uint32, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });

        const order_arrs = [_]mlx_array{order};
        const order_vec = mlx.mlx_vector_array_new_data(&order_arrs, 1);
        defer _ = mlx.mlx_vector_array_free(order_vec);

        var inv_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(inv_flat);
        if (mlx.mlx_scatter(&inv_flat, z_inv, order_vec, clamped_exp, &ax0, 1, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });

        var inv_out = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(inv_out);
        if (mlx.mlx_reshape(&inv_out, inv_flat, if (a_nd > 0) &a_sh else null, a_nd, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });
        if (mlx.mlx_vector_array_append_value(out_vec, inv_out) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });
    }

    if (return_counts) {
        var z_cnt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(z_cnt);
        if (mlx.mlx_zeros(&z_cnt, &buf_sh, 1, .int32, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });

        const n1_sh = [_]c_int{ n, 1 };
        var ones_n1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ones_n1);
        if (mlx.mlx_ones(&ones_n1, &n1_sh, 2, .int32, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });

        var cnt_full = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cnt_full);
        if (mlx.mlx_scatter_add(&cnt_full, z_cnt, group_vec, ones_n1, &ax0, 1, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });

        var cnt_out = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cnt_out);
        if (mlx.mlx_slice(&cnt_out, cnt_full, &sl_st, 1, &sl_sp, 1, &sl_str, 1, s) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });
        if (mlx.mlx_vector_array_append_value(out_vec, cnt_out) != 0) return mlx.failOpInner("mlx_unique", &.{ a, fill_value });
    }

    ok = true;
    if (res.ctx != null) _ = mlx.mlx_vector_array_free(res.*);
    res.* = out_vec;
    return 0;
}

// ── einsum (`mlx/einsum.cpp` 1:1 port) ───────────────────────────────────────

const CharMask = u64; // bit 0..25 = 'a'..'z', bit 26..51 = 'A'..'Z'

fn charBit(c: u8) ?u6 {
    if (c >= 'a' and c <= 'z') return @intCast(c - 'a');
    if (c >= 'A' and c <= 'Z') return @intCast(26 + (c - 'A'));
    return null;
}

fn bitChar(bit: u6) u8 {
    return if (bit < 26) 'a' + @as(u8, bit) else 'A' + @as(u8, bit - 26);
}

fn maskOf(str: []const u8) CharMask {
    var m: CharMask = 0;
    for (str) |c| {
        if (charBit(c)) |b| m |= (@as(CharMask, 1) << b);
    }
    return m;
}

fn hasBit(m: CharMask, c: u8) bool {
    const b = charBit(c) orelse return false;
    return (m & (@as(CharMask, 1) << b)) != 0;
}

const EinsumSub = struct {
    buf: [MAX_DIMS]u8 = undefined,
    len: usize = 0,
    mask: CharMask = 0,

    fn slice(self: *const EinsumSub) []const u8 {
        return self.buf[0..self.len];
    }

    fn setFrom(str: []const u8) !EinsumSub {
        if (str.len > MAX_DIMS) return error.InvalidShape;
        var s: EinsumSub = .{};
        @memcpy(s.buf[0..str.len], str);
        s.len = str.len;
        s.mask = maskOf(str);
        return s;
    }

    fn indexOf(self: *const EinsumSub, c: u8) ?usize {
        for (self.buf[0..self.len], 0..) |ch, i| {
            if (ch == c) return i;
        }
        return null;
    }
};

fn termSizeMask(mask: CharMask, dim_map: *const [52]u64) u64 {
    var sz: u64 = 1;
    var m = mask;
    while (m != 0) {
        const b: u6 = @intCast(@ctz(m));
        sz = std.math.mul(u64, sz, dim_map[b]) catch std.math.maxInt(u64);
        m &= m - 1;
    }
    return sz;
}

fn flopCount(term: CharMask, inner: bool, num_terms: usize, dim_map: *const [52]u64) u64 {
    const sz = termSizeMask(term, dim_map);
    var op_factor: u64 = 1;
    if (num_terms > 1 and (num_terms - 1) > op_factor) op_factor = num_terms - 1;
    if (inner) op_factor += 1;
    return std.math.mul(u64, sz, op_factor) catch std.math.maxInt(u64);
}

fn collapseRepeats(in_arr: mlx_array, sub: *EinsumSub, s: mlx_stream) !mlx_array {
    const str = sub.slice();
    var counts: [52]u32 = @splat(0);
    for (str) |c| counts[charBit(c).?] += 1;

    var repeat_chars: [MAX_DIMS]u8 = undefined;
    var repeat_counts: [MAX_DIMS]u32 = undefined;
    var n_rep: usize = 0;
    var seen_rep: CharMask = 0;
    for (str) |c| {
        const b = charBit(c).?;
        if (counts[b] > 1 and (seen_rep & (@as(CharMask, 1) << b)) == 0) {
            seen_rep |= (@as(CharMask, 1) << b);
            repeat_chars[n_rep] = c;
            repeat_counts[n_rep] = counts[b];
            n_rep += 1;
        }
    }

    var new_buf: [MAX_DIMS]u8 = undefined;
    var new_len: usize = 0;
    for (0..n_rep) |i| {
        new_buf[new_len] = repeat_chars[i];
        new_len += 1;
    }
    for (str) |c| {
        if (counts[charBit(c).?] == 1) {
            new_buf[new_len] = c;
            new_len += 1;
        }
    }

    const nd = mlx.mlx_array_ndim(in_arr);
    var slice_sizes: [MAX_DIMS]c_int = @splat(0);
    for (0..nd) |i| slice_sizes[i] = mlx.mlx_array_dim(in_arr, @intCast(i));

    var axes: [MAX_DIMS]c_int = @splat(0);
    var axes_len: usize = 0;
    const idx_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(idx_vec);

    var n_expand: usize = n_rep;
    for (0..n_rep) |ri| {
        const c = repeat_chars[ri];
        const v = repeat_counts[ri];
        var last_ax: c_int = 0;
        for (str, 0..) |ch, i| {
            if (ch == c) {
                slice_sizes[i] = 1;
                axes[axes_len] = @intCast(i);
                axes_len += 1;
                last_ax = @intCast(i);
            }
        }
        var idx_sh: [MAX_DIMS]c_int = @splat(1);
        idx_sh[0] = mlx.mlx_array_dim(in_arr, last_ax);
        var ar = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ar);
        if (mlx.mlx_arange(&ar, 0.0, @floatFromInt(idx_sh[0]), 1.0, .int32, s) != 0) return error.Failed;
        var idx_r = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(idx_r);
        if (mlx.mlx_reshape(&idx_r, ar, &idx_sh, n_expand, s) != 0) return error.Failed;
        n_expand -= 1;
        for (0..v) |_| {
            if (mlx.mlx_vector_array_append_value(idx_vec, idx_r) != 0) return error.Failed;
        }
    }

    var gathered = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gathered);
    if (mlx.mlx_gather(&gathered, in_arr, idx_vec, &axes, axes_len, &slice_sizes, nd, s) != 0) return error.Failed;

    var idx0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(idx0);
    if (mlx.mlx_vector_array_get(&idx0, idx_vec, 0) != 0) return error.Failed;
    const idx0_nd: c_int = @intCast(mlx.mlx_array_ndim(idx0));
    for (0..axes_len) |i| axes[i] += idx0_nd;

    var out = mlx.mlx_array_new();
    if (mlx.mlx_squeeze_axes(&out, gathered, &axes, axes_len, s) != 0) {
        _ = mlx.mlx_array_free(out);
        return error.Failed;
    }
    @memcpy(sub.buf[0..new_len], new_buf[0..new_len]);
    sub.len = new_len;
    sub.mask = maskOf(new_buf[0..new_len]);
    return out;
}

fn einsumTransposeReshape(
    x: mlx_array,
    i_ax: []const c_int,
    j_ax: []const c_int,
    k_ax: []const c_int,
    s: mlx_stream,
) !mlx_array {
    var reorder: [MAX_DIMS]c_int = @splat(0);
    var rlen: usize = 0;
    for (i_ax) |a| {
        reorder[rlen] = a;
        rlen += 1;
    }
    for (j_ax) |a| {
        reorder[rlen] = a;
        rlen += 1;
    }
    for (k_ax) |a| {
        reorder[rlen] = a;
        rlen += 1;
    }

    var sizes: [2]c_int = undefined;
    for ([_][]const c_int{ j_ax, k_ax }, &sizes) |axes, *size| {
        var wide: i64 = 1;
        for (axes) |a| wide *|= mlx.mlx_array_dim(x, a);
        size.* = std.math.cast(c_int, wide) orelse {
            _ = mlx.failShapeDim("einsum", wide);
            return error.Failed;
        };
    }

    var sh: [MAX_DIMS]c_int = @splat(0);
    var sh_len: usize = 0;
    for (i_ax) |a| {
        sh[sh_len] = mlx.mlx_array_dim(x, a);
        sh_len += 1;
    }
    for (sizes) |size| {
        sh[sh_len] = size;
        sh_len += 1;
    }

    var tr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tr);
    if (rlen > 0) {
        if (mlx.mlx_transpose_axes(&tr, x, &reorder, rlen, s) != 0) return error.Failed;
    } else {
        if (mlx.mlx_array_set(&tr, x) != 0) return error.Failed;
    }
    var out = mlx.mlx_array_new();
    if (mlx.mlx_reshape(&out, tr, &sh, sh_len, s) != 0) {
        _ = mlx.mlx_array_free(out);
        return error.Failed;
    }
    return out;
}

fn batchTensordot(
    a_in: mlx_array,
    b_in: mlx_array,
    a_contract: []const c_int,
    a_batch: []const c_int,
    a_concat: []const c_int,
    b_contract: []const c_int,
    b_batch: []const c_int,
    b_concat: []const c_int,
    s: mlx_stream,
) !mlx_array {
    const a_nd = mlx.mlx_array_ndim(a_in);
    const b_nd = mlx.mlx_array_ndim(b_in);
    var a_sh: [MAX_DIMS]c_int = @splat(0);
    var b_sh: [MAX_DIMS]c_int = @splat(0);
    for (0..a_nd) |i| a_sh[i] = mlx.mlx_array_dim(a_in, @intCast(i));
    for (0..b_nd) |i| b_sh[i] = mlx.mlx_array_dim(b_in, @intCast(i));

    for (0..a_contract.len) |i| {
        const d = @max(a_sh[@intCast(a_contract[i])], b_sh[@intCast(b_contract[i])]);
        a_sh[@intCast(a_contract[i])] = d;
        b_sh[@intCast(b_contract[i])] = d;
    }
    for (0..a_batch.len) |i| {
        const d = @max(a_sh[@intCast(a_batch[i])], b_sh[@intCast(b_batch[i])]);
        a_sh[@intCast(a_batch[i])] = d;
        b_sh[@intCast(b_batch[i])] = d;
    }

    var a_bc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a_bc);
    if (mlx.mlx_broadcast_to(&a_bc, a_in, if (a_nd > 0) &a_sh else null, a_nd, s) != 0) return error.Failed;

    var b_bc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_bc);
    if (mlx.mlx_broadcast_to(&b_bc, b_in, if (b_nd > 0) &b_sh else null, b_nd, s) != 0) return error.Failed;

    var out_sh: [MAX_DIMS]c_int = @splat(0);
    var out_nd: usize = 0;
    for (a_batch) |ax| {
        out_sh[out_nd] = a_sh[@intCast(ax)];
        out_nd += 1;
    }
    for (a_concat) |ax| {
        out_sh[out_nd] = a_sh[@intCast(ax)];
        out_nd += 1;
    }
    for (b_concat) |ax| {
        out_sh[out_nd] = b_sh[@intCast(ax)];
        out_nd += 1;
    }

    const a_mat = try einsumTransposeReshape(a_bc, a_batch, a_concat, a_contract, s);
    defer _ = mlx.mlx_array_free(a_mat);
    const b_mat = try einsumTransposeReshape(b_bc, b_batch, b_contract, b_concat, s);
    defer _ = mlx.mlx_array_free(b_mat);

    var mm = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mm);
    if (mlx.mlx_matmul(&mm, a_mat, b_mat, s) != 0) return error.Failed;

    var out = mlx.mlx_array_new();
    if (mlx.mlx_reshape(&out, mm, if (out_nd > 0) &out_sh else null, out_nd, s) != 0) {
        _ = mlx.mlx_array_free(out);
        return error.Failed;
    }
    return out;
}

fn einsumNaive(
    in_subs: []const EinsumSub,
    out_sub: *const EinsumSub,
    in_arrs: []const mlx_array,
    s: mlx_stream,
) !mlx_array {
    var char_order: [MAX_DIMS]u8 = undefined;
    var char_to_ax: [52]i32 = @splat(-1);
    var total_axes: usize = 0;
    for (in_subs) |*sub| {
        for (sub.slice()) |c| {
            const b = charBit(c).?;
            if (char_to_ax[b] < 0) {
                if (total_axes >= MAX_DIMS) return error.InvalidShape;
                char_to_ax[b] = @intCast(total_axes);
                char_order[total_axes] = c;
                total_axes += 1;
            }
        }
    }

    var aligned: [32]mlx_array = undefined;
    var aligned_len: usize = 0;
    defer for (aligned[0..aligned_len]) |arr| {
        _ = mlx.mlx_array_free(arr);
    };
    if (in_subs.len > aligned.len) return error.InvalidShape;

    for (in_subs, 0..) |*sub, i| {
        var op = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(op);
        if (mlx.mlx_array_set(&op, in_arrs[i]) != 0) return error.Failed;
        const cur_nd = mlx.mlx_array_ndim(op);
        if (cur_nd != total_axes) {
            var sh: [MAX_DIMS]c_int = @splat(1);
            for (0..cur_nd) |d| sh[d] = mlx.mlx_array_dim(op, @intCast(d));
            var r = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(r);
            if (mlx.mlx_reshape(&r, op, if (total_axes > 0) &sh else null, total_axes, s) != 0) return error.Failed;
            if (mlx.mlx_array_set(&op, r) != 0) return error.Failed;
        }
        // Build (canonical_ax, current_ax) pairs, sort by canonical_ax.
        var cur_ax_for_canon: [MAX_DIMS]c_int = @splat(0);
        var next_pos: c_int = 0;
        for (sub.slice()) |c| {
            cur_ax_for_canon[@intCast(char_to_ax[charBit(c).?])] = next_pos;
            next_pos += 1;
        }
        for (0..total_axes) |ci| {
            const c = char_order[ci];
            if (!hasBit(sub.mask, c)) {
                cur_ax_for_canon[ci] = next_pos;
                next_pos += 1;
            }
        }
        var is_identity = true;
        for (0..total_axes) |ci| {
            if (cur_ax_for_canon[ci] != @as(c_int, @intCast(ci))) {
                is_identity = false;
                break;
            }
        }
        if (!is_identity and total_axes > 0) {
            var tr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(tr);
            if (mlx.mlx_transpose_axes(&tr, op, &cur_ax_for_canon, total_axes, s) != 0) return error.Failed;
            if (mlx.mlx_array_set(&op, tr) != 0) return error.Failed;
        }
        aligned[aligned_len] = op;
        aligned_len += 1;
    }

    var acc = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(acc);
    if (mlx.mlx_array_set(&acc, aligned[0]) != 0) return error.Failed;
    for (1..aligned_len) |i| {
        var next = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(next);
        if (mlx.mlx_multiply(&next, acc, aligned[i], s) != 0) return error.Failed;
        if (mlx.mlx_array_set(&acc, next) != 0) return error.Failed;
    }

    var sum_axes: [MAX_DIMS]c_int = @splat(0);
    var sum_len: usize = 0;
    for (0..total_axes) |ci| {
        if (!hasBit(out_sub.mask, char_order[ci])) {
            sum_axes[sum_len] = @intCast(ci);
            sum_len += 1;
        }
    }
    if (sum_len > 0) {
        var summed = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(summed);
        if (mlx.mlx_sum_axes(&summed, acc, &sum_axes, sum_len, false, s) != 0) return error.Failed;
        if (mlx.mlx_array_set(&acc, summed) != 0) return error.Failed;
    }

    if (out_sub.len > 0) {
        var reorder: [MAX_DIMS]c_int = @splat(0);
        for (out_sub.slice(), 0..) |c, i| {
            var r = char_to_ax[charBit(c).?];
            var off: i32 = 0;
            for (sum_axes[0..sum_len]) |sa| {
                if (r > sa) off += 1;
            }
            r -= off;
            reorder[i] = @intCast(r);
        }
        var tr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tr);
        if (mlx.mlx_transpose_axes(&tr, acc, &reorder, out_sub.len, s) != 0) return error.Failed;
        if (mlx.mlx_array_set(&acc, tr) != 0) return error.Failed;
    }
    return acc;
}

pub fn mlx_einsum(
    res: *mlx_array,
    subscripts_c: ?[*:0]const u8,
    operands: mlx_vector_array,
    s: mlx_stream,
) callconv(.c) c_int {
    const sub_ptr = subscripts_c orelse return mlx.failErr("[einsum] null subscripts");
    const n_ops = mlx.mlx_vector_array_size(operands);
    if (n_ops == 0) return mlx.failErr("[einsum] At least one operand is required.");
    if (n_ops > 32) return mlx.failErr("[einsum] too many operands");

    // Strip whitespace from subscripts.
    var clean_buf: [512]u8 = undefined;
    var clean_len: usize = 0;
    for (std.mem.span(sub_ptr)) |c| {
        if (c != ' ') {
            if (clean_len >= clean_buf.len) return mlx.failErr("[einsum] subscript too long");
            clean_buf[clean_len] = c;
            clean_len += 1;
        }
    }
    const clean = clean_buf[0..clean_len];

    var lhs: []const u8 = clean;
    var rhs_buf: [64]u8 = undefined;
    var rhs_len: usize = 0;
    if (std.mem.indexOf(u8, clean, "->")) |pos| {
        lhs = clean[0..pos];
        const rhs_slice = clean[pos + 2 ..];
        if (rhs_slice.len > rhs_buf.len) return mlx.failErr("[einsum] output subscript too long");
        @memcpy(rhs_buf[0..rhs_slice.len], rhs_slice);
        rhs_len = rhs_slice.len;
    } else {
        // Implicit mode: repeats are summed, ellipsis placed first, remaining sorted ASCII.
        var counts: [256]u32 = @splat(0);
        var has_ell = false;
        for (clean) |c| {
            if (c == ',') continue;
            if (c == '.') {
                has_ell = true;
                continue;
            }
            counts[c] += 1;
        }
        if (has_ell) {
            @memcpy(rhs_buf[0..3], "...");
            rhs_len = 3;
        }
        // ASCII order: 'A'..'Z' then 'a'..'z' (matches std::sort on rhs where '.' < 'A' < 'a').
        for ('A'..'Z' + 1) |ch| {
            if (counts[ch] == 1) {
                rhs_buf[rhs_len] = @intCast(ch);
                rhs_len += 1;
            }
        }
        for ('a'..'z' + 1) |ch| {
            if (counts[ch] == 1) {
                rhs_buf[rhs_len] = @intCast(ch);
                rhs_len += 1;
            }
        }
    }

    // Split lhs on ','.
    var raw_ins: [32][]const u8 = undefined;
    var n_ins: usize = 0;
    var start: usize = 0;
    while (true) {
        if (n_ins >= raw_ins.len) return mlx.failErr("[einsum] too many operands");
        if (std.mem.indexOfScalarPos(u8, lhs, start, ',')) |p| {
            raw_ins[n_ins] = lhs[start..p];
            n_ins += 1;
            start = p + 1;
        } else {
            raw_ins[n_ins] = lhs[start..];
            n_ins += 1;
            break;
        }
    }
    if (n_ins != n_ops) return mlx.failErr("[einsum] Number of operands does not match number of input subscripts.");

    // Collect unused letters for ellipsis expansion (a..z then A..Z, taking from end).
    const used_mask = maskOf(clean);
    var rem: [52]u8 = undefined;
    var rem_len: usize = 0;
    for (0..52) |bi| {
        if ((used_mask & (@as(CharMask, 1) << @intCast(bi))) == 0) {
            rem[rem_len] = bitChar(@intCast(bi));
            rem_len += 1;
        }
    }

    var op_arrs: [64]mlx_array = undefined;
    var op_len: usize = 0;
    defer for (op_arrs[0..op_len]) |arr| {
        _ = mlx.mlx_array_free(arr);
    };
    for (0..n_ops) |i| {
        var tmp = mlx.mlx_array_new();
        if (mlx.mlx_vector_array_get(&tmp, operands, i) != 0) return mlx.failOpInner("mlx_einsum", &.{});
        op_arrs[op_len] = tmp;
        op_len += 1;
    }

    const expandEll = struct {
        fn f(raw: []const u8, op_nd: ?usize, max_ell: *usize, rem_chars: []const u8) !EinsumSub {
            var have_ell = false;
            var cnt_before: usize = 0;
            var cnt_after: usize = 0;
            var i: usize = 0;
            while (i < raw.len) : (i += 1) {
                if (charBit(raw[i]) == null) {
                    if (i + 2 >= raw.len or raw[i] != '.' or raw[i + 1] != '.' or raw[i + 2] != '.') {
                        return error.InvalidChar;
                    }
                    if (have_ell) return error.MultiEllipsis;
                    have_ell = true;
                    i += 2;
                    continue;
                }
                if (have_ell) cnt_after += 1 else cnt_before += 1;
            }
            if (!have_ell) return EinsumSub.setFrom(raw);
            const ell_len: usize = if (op_nd) |nd| blk: {
                if (nd < cnt_before + cnt_after) return error.InsufficientDims;
                const el = nd - cnt_before - cnt_after;
                if (el > max_ell.*) max_ell.* = el;
                break :blk el;
            } else max_ell.*;
            if (ell_len > rem_chars.len or cnt_before + ell_len + cnt_after > MAX_DIMS) return error.InvalidShape;
            var buf: [MAX_DIMS]u8 = undefined;
            @memcpy(buf[0..cnt_before], raw[0..cnt_before]);
            @memcpy(buf[cnt_before .. cnt_before + ell_len], rem_chars[rem_chars.len - ell_len ..]);
            @memcpy(buf[cnt_before + ell_len .. cnt_before + ell_len + cnt_after], raw[cnt_before + 3 ..]);
            return EinsumSub.setFrom(buf[0 .. cnt_before + ell_len + cnt_after]);
        }
    }.f;

    var max_ell: usize = 0;
    var subs: [64]EinsumSub = undefined;
    var sub_len: usize = 0;
    for (0..n_ops) |i| {
        subs[sub_len] = expandEll(raw_ins[i], mlx.mlx_array_ndim(op_arrs[i]), &max_ell, rem[0..rem_len]) catch {
            return mlx.failErr("[einsum] invalid input subscript");
        };
        sub_len += 1;
    }
    const final_out = expandEll(rhs_buf[0..rhs_len], null, &max_ell, rem[0..rem_len]) catch {
        return mlx.failErr("[einsum] invalid output subscript");
    };
    if (@popCount(final_out.mask) != final_out.len) {
        return mlx.failErr("[einsum] Repeat indices not allowed in output.");
    }

    var dim_map: [52]u64 = @splat(0);
    var dim_set: CharMask = 0;
    for (0..n_ops) |i| {
        const sub = subs[i];
        const nd = mlx.mlx_array_ndim(op_arrs[i]);
        if (sub.len != nd) return mlx.failErr("[einsum] Invalid number of subscripts for input.");
        var local_dims: [52]i64 = @splat(-1);
        for (sub.slice(), 0..) |c, j| {
            const b = charBit(c).?;
            const d: i64 = mlx.mlx_array_dim(op_arrs[i], @intCast(j));
            if (local_dims[b] >= 0 and local_dims[b] != d) {
                return mlx.failErr("[einsum] Dimensions of repeated subscripts do not have the same size.");
            }
            local_dims[b] = d;
            const d_u64: u64 = @intCast(d);
            if ((dim_set & (@as(CharMask, 1) << b)) == 0) {
                dim_set |= (@as(CharMask, 1) << b);
                dim_map[b] = d_u64;
            } else {
                const prev = dim_map[b];
                if (d_u64 != 1 and prev != 1 and prev != d_u64) {
                    return mlx.failErr("[einsum] Cannot broadcast dimension.");
                }
                dim_map[b] = @max(prev, d_u64);
            }
        }
    }

    // Build contraction path (direct for <= 2 operands; greedy_path for >= 3).
    const PathStep = struct {
        in_subs: [32]EinsumSub = undefined,
        in_len: usize = 0,
        out_sub: EinsumSub = .{},
        pos: [32]usize = undefined,
        pos_len: usize = 0,
    };
    var steps: [32]PathStep = undefined;
    var n_steps: usize = 0;

    if (n_ops <= 2) {
        var st: PathStep = .{};
        for (0..n_ops) |i| {
            st.in_subs[i] = subs[i];
            st.pos[i] = i;
        }
        st.in_len = n_ops;
        st.pos_len = n_ops;
        st.out_sub = final_out;
        steps[0] = st;
        n_steps = 1;
    } else {
        var max_size: u64 = termSizeMask(final_out.mask, &dim_map);
        var all_mask: CharMask = 0;
        for (0..n_ops) |i| {
            max_size = @max(max_size, termSizeMask(subs[i].mask, &dim_map));
            all_mask |= subs[i].mask;
        }
        const naive_inner = (all_mask & ~final_out.mask) != 0;
        const cost_limit = flopCount(all_mask, naive_inner, n_ops, &dim_map);

        var cur_subs: [64]EinsumSub = undefined;
        var cur_len: usize = n_ops;
        @memcpy(cur_subs[0..n_ops], subs[0..n_ops]);
        var path_cost: u64 = 0;

        // greedy_path (einsum.cpp:172-345). A candidate keeps the size, cost and output it had when it was added,
        // and later rounds add only pairs with the newest term. Both decide which pair is contracted next.
        const Candidate = struct { removed: i128, cost: u64, mask: CharMask, x: usize, y: usize };
        var cands: [32 * 31 / 2]Candidate = undefined;
        var n_cands: usize = 0;
        var first_round = true;

        while (cur_len > 1) {
            for (0..2) |pass| {
                if (pass == 1 and n_cands > 0) break; // outer products only when nothing else is left
                const last = cur_len - 1;
                for (0..last) |p1| {
                    for ((if (first_round) p1 + 1 else last)..cur_len) |p2| {
                        const shared = (cur_subs[p1].mask & cur_subs[p2].mask) != 0;
                        if (pass == 0 and !shared) continue;
                        const contractions = cur_subs[p1].mask | cur_subs[p2].mask;
                        var new_mask: CharMask = contractions & final_out.mask;
                        for (0..cur_len) |k| {
                            if (k == p1 or k == p2) continue;
                            new_mask |= (contractions & cur_subs[k].mask);
                        }
                        const new_size = termSizeMask(new_mask, &dim_map);
                        if (new_size > max_size) continue;
                        const inner = @popCount(contractions) > @popCount(new_mask);
                        const cost = flopCount(contractions, inner, 2, &dim_map);
                        if (path_cost +| cost > cost_limit) continue;
                        const s1: i128 = termSizeMask(cur_subs[p1].mask, &dim_map);
                        const s2: i128 = termSizeMask(cur_subs[p2].mask, &dim_map);
                        cands[n_cands] = .{ .removed = s1 + s2 - @as(i128, new_size), .cost = cost, .mask = new_mask, .x = p1, .y = p2 };
                        n_cands += 1;
                    }
                }
            }
            first_round = false;

            const found = n_cands > 0;
            var best: Candidate = undefined;
            if (found) {
                best = cands[0];
                for (cands[1..n_cands]) |c| {
                    if (c.removed > best.removed or (c.removed == best.removed and c.cost < best.cost)) best = c;
                }
            }

            if (!found) {
                var st: PathStep = .{};
                for (0..cur_len) |k| {
                    st.in_subs[k] = cur_subs[k];
                    st.pos[k] = k;
                }
                st.in_len = cur_len;
                st.pos_len = cur_len;
                st.out_sub = final_out;
                steps[n_steps] = st;
                n_steps += 1;
                break;
            }

            // Build sorted output subscript for intermediate term (sorted by dim_map[c] ascending).
            var obuf: [MAX_DIMS]u8 = undefined;
            var olen: usize = 0;
            var mm = best.mask;
            while (mm != 0) {
                const b: u6 = @intCast(@ctz(mm));
                obuf[olen] = bitChar(b);
                olen += 1;
                mm &= mm - 1;
            }
            // Insertion sort by dim_map[c]
            // `@max`: a scalar intermediate has no letters, and `1..0` runs past the buffer in release builds.
            for (1..@max(olen, 1)) |k| {
                const key_c = obuf[k];
                const key_d = dim_map[charBit(key_c).?];
                var j = k;
                while (j > 0 and dim_map[charBit(obuf[j - 1]).?] > key_d) : (j -= 1) {
                    obuf[j] = obuf[j - 1];
                }
                obuf[j] = key_c;
            }
            const new_out = EinsumSub.setFrom(obuf[0..olen]) catch return mlx.failErr("[einsum] intermediate rank exceeds MAX_DIMS");

            var st: PathStep = .{};
            st.in_subs[0] = cur_subs[best.x];
            st.in_subs[1] = cur_subs[best.y];
            st.in_len = 2;
            st.pos[0] = best.x;
            st.pos[1] = best.y;
            st.pos_len = 2;
            st.out_sub = new_out;
            steps[n_steps] = st;
            n_steps += 1;

            // Remove best.y then best.x, append new_out.
            var write: usize = 0;
            for (0..cur_len) |k| {
                if (k == best.x or k == best.y) continue;
                cur_subs[write] = cur_subs[k];
                write += 1;
            }
            cur_subs[write] = new_out;
            cur_len = write + 1;
            path_cost +|= best.cost;

            // Drop the candidates that used a contracted term and renumber the rest.
            var kept: usize = 0;
            for (cands[0..n_cands]) |c| {
                if (c.x == best.x or c.x == best.y or c.y == best.x or c.y == best.y) continue;
                var moved = c;
                moved.x -= @as(usize, @intFromBool(c.x > best.x)) + @intFromBool(c.x > best.y);
                moved.y -= @as(usize, @intFromBool(c.y > best.x)) + @intFromBool(c.y > best.y);
                cands[kept] = moved;
                kept += 1;
            }
            n_cands = kept;
        }
        steps[n_steps - 1].out_sub = final_out;
    }

    // Execute path steps.
    var active: [64]mlx_array = undefined;
    var active_len: usize = n_ops;
    for (0..n_ops) |i| {
        active[i] = mlx.mlx_array_new();
        if (mlx.mlx_array_set(&active[i], op_arrs[i]) != 0) return mlx.failOpInner("mlx_einsum", &.{});
    }
    defer for (active[0..active_len]) |arr| {
        _ = mlx.mlx_array_free(arr);
    };

    for (0..n_steps) |si| {
        var st = steps[si];
        // preprocess_einsum_inputs: collapse repeats
        for (0..st.in_len) |i| {
            if (@popCount(st.in_subs[i].mask) < st.in_subs[i].len) {
                const p = st.pos[i];
                const collapsed = collapseRepeats(active[p], &st.in_subs[i], s) catch |err_val| return mlx.failOpErr("mlx_einsum", err_val, &.{});
                _ = mlx.mlx_array_free(active[p]);
                active[p] = collapsed;
            }
        }
        // preprocess_einsum_inputs: sum single-input indices not in output
        var counts: [52]u32 = @splat(0);
        for (0..st.in_len) |i| {
            var m = st.in_subs[i].mask;
            while (m != 0) {
                const b: u6 = @intCast(@ctz(m));
                counts[b] += 1;
                m &= m - 1;
            }
        }
        {
            var m = st.out_sub.mask;
            while (m != 0) {
                const b: u6 = @intCast(@ctz(m));
                counts[b] += 1;
                m &= m - 1;
            }
        }
        for (0..st.in_len) |i| {
            var sum_ax: [MAX_DIMS]c_int = @splat(0);
            var sum_len: usize = 0;
            var new_buf: [MAX_DIMS]u8 = undefined;
            var new_len: usize = 0;
            for (st.in_subs[i].slice(), 0..) |c, ax| {
                if (counts[charBit(c).?] == 1) {
                    sum_ax[sum_len] = @intCast(ax);
                    sum_len += 1;
                } else {
                    new_buf[new_len] = c;
                    new_len += 1;
                }
            }
            if (sum_len > 0) {
                const p = st.pos[i];
                var summed = mlx.mlx_array_new();
                if (mlx.mlx_sum_axes(&summed, active[p], &sum_ax, sum_len, false, s) != 0) {
                    _ = mlx.mlx_array_free(summed);
                    return mlx.failOp("mlx_einsum", "invalid argument", &.{});
                }
                _ = mlx.mlx_array_free(active[p]);
                active[p] = summed;
                @memcpy(st.in_subs[i].buf[0..new_len], new_buf[0..new_len]);
                st.in_subs[i].len = new_len;
                st.in_subs[i].mask = maskOf(new_buf[0..new_len]);
            }
        }

        const can_dot_step = (st.in_len == 2) and ((st.in_subs[0].mask & ~st.out_sub.mask) != 0);
        var step_res = mlx.mlx_array_new();
        var step_ok = false;
        defer if (!step_ok) {
            _ = mlx.mlx_array_free(step_res);
        };

        if (can_dot_step) {
            const in_a = st.in_subs[0];
            const in_b = st.in_subs[1];
            const out_s = st.out_sub;
            var a_contract: [MAX_DIMS]c_int = undefined;
            var ac_len: usize = 0;
            var a_batch: [MAX_DIMS]c_int = undefined;
            var ab_len: usize = 0;
            var a_concat: [MAX_DIMS]c_int = undefined;
            var ak_len: usize = 0;
            for (in_a.slice(), 0..) |c, i| {
                if (!hasBit(out_s.mask, c)) {
                    a_contract[ac_len] = @intCast(i);
                    ac_len += 1;
                } else if (hasBit(in_b.mask, c)) {
                    a_batch[ab_len] = @intCast(i);
                    ab_len += 1;
                } else {
                    a_concat[ak_len] = @intCast(i);
                    ak_len += 1;
                }
            }
            var b_contract: [MAX_DIMS]c_int = undefined;
            for (0..ac_len) |i| b_contract[i] = @intCast(in_b.indexOf(in_a.buf[@intCast(a_contract[i])]).?);
            var b_batch: [MAX_DIMS]c_int = undefined;
            for (0..ab_len) |i| b_batch[i] = @intCast(in_b.indexOf(in_a.buf[@intCast(a_batch[i])]).?);
            var b_concat: [MAX_DIMS]c_int = undefined;
            var bk_len: usize = 0;
            for (in_b.slice(), 0..) |c, i| {
                if (hasBit(out_s.mask, c) and !hasBit(in_a.mask, c)) {
                    b_concat[bk_len] = @intCast(i);
                    bk_len += 1;
                }
            }

            var char_map: [52]c_int = @splat(-1);
            var cm_idx: c_int = 0;
            for (a_batch[0..ab_len]) |ax| {
                char_map[charBit(in_a.buf[@intCast(ax)]).?] = cm_idx;
                cm_idx += 1;
            }
            for (a_concat[0..ak_len]) |ax| {
                char_map[charBit(in_a.buf[@intCast(ax)]).?] = cm_idx;
                cm_idx += 1;
            }
            for (b_concat[0..bk_len]) |ax| {
                char_map[charBit(in_b.buf[@intCast(ax)]).?] = cm_idx;
                cm_idx += 1;
            }

            const td = batchTensordot(
                active[st.pos[0]],
                active[st.pos[1]],
                a_contract[0..ac_len],
                a_batch[0..ab_len],
                a_concat[0..ak_len],
                b_contract[0..ac_len],
                b_batch[0..ab_len],
                b_concat[0..bk_len],
                s,
            ) catch |err_val| return mlx.failOpErr("mlx_einsum", err_val, &.{});
            defer _ = mlx.mlx_array_free(td);

            if (out_s.len > 0) {
                var reorder: [MAX_DIMS]c_int = @splat(0);
                for (out_s.slice(), 0..) |c, i| reorder[i] = char_map[charBit(c).?];
                if (mlx.mlx_transpose_axes(&step_res, td, &reorder, out_s.len, s) != 0) return mlx.failOpInner("mlx_einsum", &.{});
            } else {
                if (mlx.mlx_array_set(&step_res, td) != 0) return mlx.failOpInner("mlx_einsum", &.{});
            }
        } else {
            var step_arrs: [32]mlx_array = undefined;
            for (0..st.in_len) |i| step_arrs[i] = active[st.pos[i]];
            const naive = einsumNaive(st.in_subs[0..st.in_len], &st.out_sub, step_arrs[0..st.in_len], s) catch |err_val| return mlx.failOpErr("mlx_einsum", err_val, &.{});
            _ = mlx.mlx_array_free(step_res);
            step_res = naive;
        }

        // Remove used positions (sorted increasing) and append step_res.
        var write: usize = 0;
        for (0..active_len) |k| {
            var drop = false;
            for (st.pos[0..st.pos_len]) |p| {
                if (k == p) {
                    drop = true;
                    break;
                }
            }
            if (drop) {
                _ = mlx.mlx_array_free(active[k]);
            } else {
                active[write] = active[k];
                write += 1;
            }
        }
        step_ok = true;
        active[write] = step_res;
        active_len = write + 1;
    }

    return mlx.mlx_array_set(res, active[0]);
}
