//! Stock MLX 0.33.0 `random.cpp` composition exports (`#1369`).
//!
//! Each function mirrors the exact operation order, scalar promotions, and error
//! validation of `mlx/random.cpp` in MLX v0.33.0 so outputs are bit-identical
//! (0-ULP) to Stock MLX.

const std = @import("std");
const mlx = @import("mlx.zig");

const mlx_array = mlx.mlx_array;
const mlx_dtype = mlx.mlx_dtype;
const mlx_stream = mlx.mlx_stream;
const MAX_DIMS = 16;

fn isRealFloat(dt: mlx_dtype) bool {
    return dt == .float16 or dt == .bfloat16 or dt == .float32 or dt == .float64;
}

fn scalarOfF64(val: f64, dt: mlx_dtype, s: mlx_stream) ?mlx_array {
    var out = mlx.mlx_array_new();
    const src = mlx.mlx_array_new_float(@floatCast(val));
    defer _ = mlx.mlx_array_free(src);
    if (dt == .float32) {
        if (mlx.mlx_array_set(&out, src) != 0) return null;
        return out;
    }
    if (dt == .float64) {
        const d = mlx.mlx_array_new_double(val);
        return d;
    }
    if (mlx.mlx_astype(&out, src, dt, s) != 0) {
        _ = mlx.mlx_array_free(out);
        return null;
    }
    return out;
}

/// `mlx/random.cpp:324-345`: `less(bits(shape, 4, key, s), multiply(p, nextafter(float(UINT32_MAX), FLT_MAX), s), s)`.
pub fn mlx_random_bernoulli(
    res: *mlx_array,
    p: mlx_array,
    shape: ?[*]const c_int,
    shape_num: usize,
    key: mlx_array,
    s: mlx_stream,
) callconv(.c) c_int {
    if (p.ctx == null) return mlx.failErr("[bernoulli] null probability array");
    if (!isRealFloat(mlx.mlx_array_dtype(p))) {
        return mlx.failErr("[bernoulli] bernoulli probability `p` must be a float type.");
    }
    if (shape_num > MAX_DIMS) return mlx.failErr("[bernoulli] rank exceeds MAX_DIMS");
    var sh_buf: [MAX_DIMS]c_int = @splat(0);
    if (shape_num > 0) {
        const sp = shape orelse return mlx.failErr("[bernoulli] null shape pointer");
        for (0..shape_num) |i| {
            if (sp[i] < 0) return mlx.failErr("[bernoulli] Negative dimensions not allowed.");
            sh_buf[i] = sp[i];
        }
    }

    var bits_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bits_arr);
    if (mlx.mlx_random_bits(&bits_arr, if (shape_num > 0) &sh_buf else null, shape_num, 4, key, s) != 0) return -1;

    // `std::nextafter(static_cast<float>(UINT32_MAX), FLT_MAX)` == 0x4F800001 (4294967808.0f).
    const upper_f32: f32 = @bitCast(@as(u32, 0x4F80_0001));
    const upper = mlx.mlx_array_new_float(upper_f32);
    defer _ = mlx.mlx_array_free(upper);

    var thresh = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(thresh);
    if (mlx.mlx_multiply(&thresh, p, upper, s) != 0) return -1;

    var out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out);
    if (mlx.mlx_less(&out, bits_arr, thresh, s) != 0) return -1;

    if (mlx.mlx_array_ndim(out) != shape_num) {
        return mlx.failErr("[bernoulli] shape of `p` is incompatible with argument `shape`.");
    }
    for (0..shape_num) |i| {
        if (mlx.mlx_array_dim(out, @intCast(i)) != sh_buf[i]) {
            return mlx.failErr("[bernoulli] shape of `p` is incompatible with argument `shape`.");
        }
    }
    return mlx.mlx_array_set(res, out);
}

/// `mlx/random.cpp:395-402`: `-log(-log(uniform(0, 1, shape, dtype, key, s)))`.
pub fn mlx_random_gumbel(
    res: *mlx_array,
    shape: ?[*]const c_int,
    shape_num: usize,
    dtype: mlx_dtype,
    key: mlx_array,
    s: mlx_stream,
) callconv(.c) c_int {
    if (!isRealFloat(dtype)) {
        return mlx.failErr("[uniform] Can only generate uniform numbers with real floating point type.");
    }
    const lo = scalarOfF64(0.0, dtype, s) orelse return -1;
    defer _ = mlx.mlx_array_free(lo);
    const hi = scalarOfF64(1.0, dtype, s) orelse return -1;
    defer _ = mlx.mlx_array_free(hi);

    var u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(u);
    if (mlx.mlx_random_uniform(&u, lo, hi, shape, shape_num, dtype, key, s) != 0) return -1;

    var l1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(l1);
    if (mlx.mlx_log(&l1, u, s) != 0) return -1;

    var n1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(n1);
    if (mlx.mlx_negative(&n1, l1, s) != 0) return -1;

    var l2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(l2);
    if (mlx.mlx_log(&l2, n1, s) != 0) return -1;

    return mlx.mlx_negative(res, l2, s);
}

/// `mlx/random.cpp:504-534`: inverse-CDF Laplace noise in float32, cast to `dtype`, then scale & loc.
pub fn mlx_random_laplace(
    res: *mlx_array,
    shape: ?[*]const c_int,
    shape_num: usize,
    dtype: mlx_dtype,
    loc: f32,
    scale: f32,
    key: mlx_array,
    s: mlx_stream,
) callconv(.c) c_int {
    if (!isRealFloat(dtype)) {
        return mlx.failErr("[laplace] Only real floating point types are supported.");
    }
    // `std::nextafter(-1.0f, 0.0f)` == 0xBF7FFFFF.
    const low_f32: f32 = @bitCast(@as(u32, 0xBF7F_FFFF));
    const low = mlx.mlx_array_new_float(low_f32);
    defer _ = mlx.mlx_array_free(low);
    const high = mlx.mlx_array_new_float(1.0);
    defer _ = mlx.mlx_array_free(high);

    var samples = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(samples);
    if (mlx.mlx_random_uniform(&samples, low, high, shape, shape_num, .float32, key, s) != 0) return -1;

    var sgn = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sgn);
    if (mlx.mlx_sign(&sgn, samples, s) != 0) return -1;

    var ab = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ab);
    if (mlx.mlx_abs(&ab, samples, s) != 0) return -1;

    const neg1 = scalarOfF64(-1.0, dtype, s) orelse return -1;
    defer _ = mlx.mlx_array_free(neg1);

    var neg_ab = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(neg_ab);
    if (mlx.mlx_multiply(&neg_ab, neg1, ab, s) != 0) return -1;

    var lp = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lp);
    if (mlx.mlx_log1p(&lp, neg_ab, s) != 0) return -1;

    var raw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(raw);
    if (mlx.mlx_multiply(&raw, sgn, lp, s) != 0) return -1;

    var cur = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cur);
    if (mlx.mlx_astype(&cur, raw, dtype, s) != 0) return -1;

    if (scale != 1.0) {
        const sc = scalarOfF64(@floatCast(scale), dtype, s) orelse return -1;
        defer _ = mlx.mlx_array_free(sc);
        var next = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(next);
        if (mlx.mlx_multiply(&next, sc, cur, s) != 0) return -1;
        if (mlx.mlx_array_set(&cur, next) != 0) return -1;
    }
    if (loc != 0.0) {
        const lc = scalarOfF64(@floatCast(loc), dtype, s) orelse return -1;
        defer _ = mlx.mlx_array_free(lc);
        var next = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(next);
        if (mlx.mlx_add(&next, lc, cur, s) != 0) return -1;
        if (mlx.mlx_array_set(&cur, next) != 0) return -1;
    }
    return mlx.mlx_array_set(res, cur);
}

/// `mlx/random.cpp:360-385`: `clamp(sqrt2 * erfinv(uniform(erf(lo/sqrt2), erf(hi/sqrt2))), lo, hi)`.
pub fn mlx_random_truncated_normal(
    res: *mlx_array,
    lower: mlx_array,
    upper: mlx_array,
    shape: ?[*]const c_int,
    shape_num: usize,
    dtype: mlx_dtype,
    key: mlx_array,
    s: mlx_stream,
) callconv(.c) c_int {
    if (!isRealFloat(dtype)) {
        return mlx.failErr("[trunc_normal] trunc_normal only accepts floating point dtypes.");
    }
    const sqrt2 = scalarOfF64(@sqrt(2.0), dtype, s) orelse return -1;
    defer _ = mlx.mlx_array_free(sqrt2);

    var lower_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lower_t);
    if (mlx.mlx_astype(&lower_t, lower, dtype, s) != 0) return -1;

    var upper_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(upper_t);
    if (mlx.mlx_astype(&upper_t, upper, dtype, s) != 0) return -1;

    var lo_div = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lo_div);
    if (mlx.mlx_divide(&lo_div, lower_t, sqrt2, s) != 0) return -1;

    var hi_div = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(hi_div);
    if (mlx.mlx_divide(&hi_div, upper_t, sqrt2, s) != 0) return -1;

    var a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a);
    if (mlx.mlx_erf(&a, lo_div, s) != 0) return -1;

    var b = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b);
    if (mlx.mlx_erf(&b, hi_div, s) != 0) return -1;

    var u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(u);
    if (mlx.mlx_random_uniform(&u, a, b, shape, shape_num, dtype, key, s) != 0) return -1;

    var inv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inv);
    if (mlx.mlx_erfinv(&inv, u, s) != 0) return -1;

    var out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out);
    if (mlx.mlx_multiply(&out, sqrt2, inv, s) != 0) return -1;

    var hi_clamped = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(hi_clamped);
    if (mlx.mlx_minimum(&hi_clamped, upper_t, out, s) != 0) return -1;

    return mlx.mlx_maximum(res, hi_clamped, lower_t, s);
}

/// `mlx/random.cpp:544-550`: `argsort(bits({x}, 4, key, s), 0, s)`.
pub fn mlx_random_permutation_arange(
    res: *mlx_array,
    x: c_int,
    key: mlx_array,
    s: mlx_stream,
) callconv(.c) c_int {
    if (x < 0) return mlx.failErr("[bits] Negative dimensions not allowed.");
    const sh = [_]c_int{x};
    var b = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b);
    if (mlx.mlx_random_bits(&b, &sh, 1, 4, key, s) != 0) return -1;
    return mlx.mlx_argsort_axis(res, b, 0, s);
}

/// `mlx/random.cpp:536-542`: `take(x, permutation(x.shape(axis), key, s), axis, s)`.
pub fn mlx_random_permutation(
    res: *mlx_array,
    x: mlx_array,
    axis: c_int,
    key: mlx_array,
    s: mlx_stream,
) callconv(.c) c_int {
    if (x.ctx == null) return mlx.failErr("[permutation] null input");
    const nd: c_int = @intCast(mlx.mlx_array_ndim(x));
    const ax: c_int = if (axis < 0) axis + nd else axis;
    if (ax < 0 or ax >= nd) return mlx.failErr("[permutation] invalid axis");
    const n = mlx.mlx_array_dim(x, ax);
    var idx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(idx);
    if (mlx_random_permutation_arange(&idx, n, key, s) != 0) return -1;
    return mlx.mlx_take_axis(res, x, idx, ax, s);
}

/// `mlx/random.cpp:235-298`: SVD-based multivariate normal sampling (CPU stream via `linalg::svd`).
pub fn mlx_random_multivariate_normal(
    res: *mlx_array,
    mean: mlx_array,
    cov: mlx_array,
    shape: ?[*]const c_int,
    shape_num: usize,
    dtype: mlx_dtype,
    key: mlx_array,
    s: mlx_stream,
) callconv(.c) c_int {
    const linalg = @import("linalg.zig");
    if (dtype != .float32) {
        return mlx.failErr("[multivariate_normal] dtype must be float32.");
    }
    const nd_mean = mlx.mlx_array_ndim(mean);
    if (nd_mean < 1) {
        return mlx.failErr("[multivariate_normal] mean must have at least one dimension.");
    }
    const nd_cov = mlx.mlx_array_ndim(cov);
    if (nd_cov < 2) {
        return mlx.failErr("[multivariate_normal] cov must have at least two dimensions.");
    }
    const n = mlx.mlx_array_dim(mean, @intCast(nd_mean - 1));
    if (mlx.mlx_array_dim(cov, @intCast(nd_cov - 1)) != mlx.mlx_array_dim(cov, @intCast(nd_cov - 2))) {
        return mlx.failErr("[multivariate_normal] last two dimensions of cov must be equal.");
    }
    if (n != mlx.mlx_array_dim(cov, @intCast(nd_cov - 1))) {
        return mlx.failErr("[multivariate_normal] mean and cov must have compatible shapes.");
    }

    var mean_trunc: [8]c_int = @splat(0);
    for (0..nd_mean - 1) |i| mean_trunc[i] = mlx.mlx_array_dim(mean, @intCast(i));
    var cov_trunc: [8]c_int = @splat(0);
    for (0..nd_cov - 2) |i| cov_trunc[i] = mlx.mlx_array_dim(cov, @intCast(i));
    var bc1: [8]c_int = @splat(0);
    const bc1_nd = linalg.broadcastShapes(cov_trunc[0 .. nd_cov - 2], mean_trunc[0 .. nd_mean - 1], &bc1) catch
        return mlx.failErr("[multivariate_normal] incompatible batch shapes.");
    var user_shape: [8]c_int = @splat(0);
    if (shape_num > 8) return mlx.failErr("[multivariate_normal] shape rank exceeds MAX_DIMS.");
    if (shape) |sp| {
        for (0..shape_num) |i| user_shape[i] = sp[i];
    }
    var out_shape: [8]c_int = @splat(0);
    const bc2_nd = linalg.broadcastShapes(bc1[0..bc1_nd], user_shape[0..shape_num], &out_shape) catch
        return mlx.failErr("[multivariate_normal] incompatible output shape.");
    if (bc2_nd + 1 > 8) return mlx.failErr("[multivariate_normal] output rank exceeds MAX_DIMS.");
    out_shape[bc2_nd] = n;
    const out_nd = bc2_nd + 1;

    var covariance = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(covariance);
    if (mlx.mlx_astype(&covariance, cov, .float32, s) != 0) return -1;

    var svd_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(svd_vec);
    if (linalg.mlx_linalg_svd(&svd_vec, covariance, true, s) != 0) return -1;

    var svd_u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(svd_u);
    var svd_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(svd_s);
    var svd_vt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(svd_vt);
    if (mlx.mlx_vector_array_get(&svd_u, svd_vec, 0) != 0) return -1;
    if (mlx.mlx_vector_array_get(&svd_s, svd_vec, 1) != 0) return -1;
    if (mlx.mlx_vector_array_get(&svd_vt, svd_vec, 2) != 0) return -1;

    var sqrt_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sqrt_s);
    if (mlx.mlx_sqrt(&sqrt_s, svd_s, s) != 0) return -1;
    var sqrt_s_exp = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sqrt_s_exp);
    if (mlx.mlx_expand_dims(&sqrt_s_exp, sqrt_s, -2, s) != 0) return -1;
    var u_scaled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(u_scaled);
    if (mlx.mlx_multiply(&u_scaled, svd_u, sqrt_s_exp, s) != 0) return -1;

    // CPU CBLAS matmul matching Stock MLX CPU stream: std_mat = (U * sqrt(S)) @ Vt
    const alloc = std.heap.c_allocator;
    const us_buf = linalg.readContiguousHost(f32, u_scaled, s, alloc) catch return -1;
    defer alloc.free(us_buf);
    const vt_buf = linalg.readContiguousHost(f32, svd_vt, s, alloc) catch return -1;
    defer alloc.free(vt_buf);
    var us_dims: [8]c_int = @splat(0);
    const us_nd = mlx.mlx_array_ndim(u_scaled);
    for (0..us_nd) |i| us_dims[i] = mlx.mlx_array_dim(u_scaled, @intCast(i));
    var vt_dims: [8]c_int = @splat(0);
    const vt_nd = mlx.mlx_array_ndim(svd_vt);
    for (0..vt_nd) |i| vt_dims[i] = mlx.mlx_array_dim(svd_vt, @intCast(i));

    const std_mat = linalg.batchedMatmulHost(f32, us_buf, us_dims[0..us_nd], vt_buf, vt_dims[0..vt_nd], alloc) catch return -1;
    defer alloc.free(std_mat.data);

    // CPU standard_normal matching `mlx/random.cpp:218-230` (exact CPU `erfinv` + `_simd_log_f4`).
    const lo_u = mlx.mlx_array_new_float(std.math.nextAfter(f32, -1.0, 0.0));
    defer _ = mlx.mlx_array_free(lo_u);
    const hi_u = mlx.mlx_array_new_float(1.0);
    defer _ = mlx.mlx_array_free(hi_u);
    var u_samples = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(u_samples);
    if (mlx.mlx_random_uniform(&u_samples, lo_u, hi_u, &out_shape, out_nd, .float32, key, s) != 0) return -1;

    // scaled_out = squeeze(expand_dims(standard_normal, -2) @ std_mat, -2)
    var sn_exp_dims: [8]c_int = @splat(0);
    if (out_nd + 1 > 8) return mlx.failErr("[multivariate_normal] expanded rank exceeds MAX_DIMS.");
    for (0..out_nd - 1) |i| sn_exp_dims[i] = out_shape[i];
    sn_exp_dims[out_nd - 1] = 1;
    sn_exp_dims[out_nd] = n;
    const u_buf = linalg.readContiguousHost(f32, u_samples, s, alloc) catch return -1;
    defer alloc.free(u_buf);
    const sn_buf = alloc.alloc(f32, u_buf.len) catch return -1;
    defer alloc.free(sn_buf);
    linalg.cpuErfinvF32(sn_buf, u_buf);
    const sqrt2_f32: f32 = @floatCast(@sqrt(2.0));
    for (sn_buf) |*v| v.* *= sqrt2_f32;
    const scaled = linalg.batchedMatmulHost(f32, sn_buf, sn_exp_dims[0 .. out_nd + 1], std_mat.data, std_mat.dims[0..std_mat.nd], alloc) catch return -1;
    defer alloc.free(scaled.data);

    const scaled_arr = mlx.mlx_array_new_data(if (scaled.data.len > 0) @ptrCast(scaled.data.ptr) else null, &out_shape, @intCast(out_nd), .float32);
    if (scaled_arr.ctx == null) return -1;
    defer _ = mlx.mlx_array_free(scaled_arr);

    return mlx.mlx_add(res, mean, scaled_arr, s);
}
