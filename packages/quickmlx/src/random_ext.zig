const std = @import("std");
const mlx = @import("mlx.zig");
const linalg = @import("linalg.zig");

const mlx_array = mlx.mlx_array;
const mlx_dtype = mlx.mlx_dtype;
const mlx_stream = mlx.mlx_stream;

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
    if (mlx.mlx_astype(&covariance, cov, .float32, s) != 0) return mlx.failOpInner("mlx_random_multivariate_normal", &.{ mean, cov, key });

    var svd_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(svd_vec);
    if (linalg.mlx_linalg_svd(&svd_vec, covariance, true, s) != 0) return mlx.failOpInner("mlx_random_multivariate_normal", &.{ mean, cov, key });

    var svd_u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(svd_u);
    var svd_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(svd_s);
    var svd_vt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(svd_vt);
    if (mlx.mlx_vector_array_get(&svd_u, svd_vec, 0) != 0) return mlx.failOpInner("mlx_random_multivariate_normal", &.{ mean, cov, key });
    if (mlx.mlx_vector_array_get(&svd_s, svd_vec, 1) != 0) return mlx.failOpInner("mlx_random_multivariate_normal", &.{ mean, cov, key });
    if (mlx.mlx_vector_array_get(&svd_vt, svd_vec, 2) != 0) return mlx.failOpInner("mlx_random_multivariate_normal", &.{ mean, cov, key });

    var sqrt_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sqrt_s);
    if (mlx.mlx_sqrt(&sqrt_s, svd_s, s) != 0) return mlx.failOpInner("mlx_random_multivariate_normal", &.{ mean, cov, key });
    var sqrt_s_exp = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sqrt_s_exp);
    if (mlx.mlx_expand_dims(&sqrt_s_exp, sqrt_s, -2, s) != 0) return mlx.failOpInner("mlx_random_multivariate_normal", &.{ mean, cov, key });
    var u_scaled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(u_scaled);
    if (mlx.mlx_multiply(&u_scaled, svd_u, sqrt_s_exp, s) != 0) return mlx.failOpInner("mlx_random_multivariate_normal", &.{ mean, cov, key });

    // CPU CBLAS matmul matching Stock MLX CPU stream: std_mat = (U * sqrt(S)) @ Vt
    const alloc = std.heap.c_allocator;
    const us_buf = linalg.readContiguousHost(f32, u_scaled, s, alloc) catch |err_val| return mlx.failOpErr("mlx_random_multivariate_normal", err_val, &.{ mean, cov, key });
    defer alloc.free(us_buf);
    const vt_buf = linalg.readContiguousHost(f32, svd_vt, s, alloc) catch |err_val| return mlx.failOpErr("mlx_random_multivariate_normal", err_val, &.{ mean, cov, key });
    defer alloc.free(vt_buf);
    var us_dims: [8]c_int = @splat(0);
    const us_nd = mlx.mlx_array_ndim(u_scaled);
    for (0..us_nd) |i| us_dims[i] = mlx.mlx_array_dim(u_scaled, @intCast(i));
    var vt_dims: [8]c_int = @splat(0);
    const vt_nd = mlx.mlx_array_ndim(svd_vt);
    for (0..vt_nd) |i| vt_dims[i] = mlx.mlx_array_dim(svd_vt, @intCast(i));

    const std_mat = linalg.batchedMatmulHost(f32, us_buf, us_dims[0..us_nd], vt_buf, vt_dims[0..vt_nd], alloc) catch |err_val| return mlx.failOpErr("mlx_random_multivariate_normal", err_val, &.{ mean, cov, key });
    defer alloc.free(std_mat.data);

    // CPU standard_normal matching `mlx/random.cpp:218-230` (exact CPU `erfinv` + `_simd_log_f4`).
    const lo_u = mlx.mlx_array_new_float(std.math.nextAfter(f32, -1.0, 0.0));
    defer _ = mlx.mlx_array_free(lo_u);
    const hi_u = mlx.mlx_array_new_float(1.0);
    defer _ = mlx.mlx_array_free(hi_u);
    var u_samples = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(u_samples);
    if (mlx.mlx_random_uniform(&u_samples, lo_u, hi_u, &out_shape, out_nd, .float32, key, s) != 0) return mlx.failOpInner("mlx_random_multivariate_normal", &.{ mean, cov, key });

    // scaled_out = squeeze(expand_dims(standard_normal, -2) @ std_mat, -2)
    var sn_exp_dims: [8]c_int = @splat(0);
    if (out_nd + 1 > 8) return mlx.failErr("[multivariate_normal] expanded rank exceeds MAX_DIMS.");
    for (0..out_nd - 1) |i| sn_exp_dims[i] = out_shape[i];
    sn_exp_dims[out_nd - 1] = 1;
    sn_exp_dims[out_nd] = n;
    const u_buf = linalg.readContiguousHost(f32, u_samples, s, alloc) catch |err_val| return mlx.failOpErr("mlx_random_multivariate_normal", err_val, &.{ mean, cov, key });
    defer alloc.free(u_buf);
    const sn_buf = alloc.alloc(f32, u_buf.len) catch |err_val| return mlx.failOpErr("mlx_random_multivariate_normal", err_val, &.{ mean, cov, key });
    defer alloc.free(sn_buf);
    linalg.cpuErfinvF32(sn_buf, u_buf);
    const sqrt2_f32: f32 = @floatCast(@sqrt(2.0));
    for (sn_buf) |*v| v.* *= sqrt2_f32;
    const scaled = linalg.batchedMatmulHost(f32, sn_buf, sn_exp_dims[0 .. out_nd + 1], std_mat.data, std_mat.dims[0..std_mat.nd], alloc) catch |err_val| return mlx.failOpErr("mlx_random_multivariate_normal", err_val, &.{ mean, cov, key });
    defer alloc.free(scaled.data);

    const scaled_arr = mlx.mlx_array_new_data(if (scaled.data.len > 0) @ptrCast(scaled.data.ptr) else null, &out_shape, @intCast(out_nd), .float32);
    if (scaled_arr.ctx == null) return mlx.failOp("mlx_random_multivariate_normal", "invalid argument", &.{ mean, cov, key });
    defer _ = mlx.mlx_array_free(scaled_arr);

    return mlx.mlx_add(res, mean, scaled_arr, s);
}
