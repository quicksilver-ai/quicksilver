const std = @import("std");
const builtin = @import("builtin");
const mlx = @import("mlx.zig");
const host_libm = @import("host_libm.zig");
const host_view = @import("host_view.zig");
const HostView = host_view.HostView;

const mlx_array = mlx.mlx_array;
const mlx_vector_array = mlx.mlx_vector_array;
const mlx_dtype = mlx.mlx_dtype;
const mlx_stream = mlx.mlx_stream;
const MAX_DIMS = 8;

pub const C64 = host_libm.C64;

// Apple Accelerate NEWLAPACK + CBLAS symbols (exact same routines Stock MLX 0.33.0 links on macOS).
const accel = if (builtin.os.tag == .macos) struct {
    const CBLAS_ROW_MAJOR: c_int = 101;
    const CBLAS_NO_TRANS: c_int = 111;
    const CBLAS_TRANS: c_int = 112;

    extern "c" fn @"spotrf$NEWLAPACK"(uplo: *const u8, n: *const c_int, a: ?[*]f32, lda: *const c_int, info: *c_int) void;
    extern "c" fn @"dpotrf$NEWLAPACK"(uplo: *const u8, n: *const c_int, a: ?[*]f64, lda: *const c_int, info: *c_int) void;

    extern "c" fn @"sgetrf$NEWLAPACK"(m: *const c_int, n: *const c_int, a: ?[*]f32, lda: *const c_int, ipiv: ?[*]c_int, info: *c_int) void;
    extern "c" fn @"dgetrf$NEWLAPACK"(m: *const c_int, n: *const c_int, a: ?[*]f64, lda: *const c_int, ipiv: ?[*]c_int, info: *c_int) void;

    extern "c" fn @"sgetri$NEWLAPACK"(n: *const c_int, a: ?[*]f32, lda: *const c_int, ipiv: ?[*]const c_int, work: ?[*]f32, lwork: *const c_int, info: *c_int) void;
    extern "c" fn @"dgetri$NEWLAPACK"(n: *const c_int, a: ?[*]f64, lda: *const c_int, ipiv: ?[*]const c_int, work: ?[*]f64, lwork: *const c_int, info: *c_int) void;

    extern "c" fn @"strtri$NEWLAPACK"(uplo: *const u8, diag: *const u8, n: *const c_int, a: ?[*]f32, lda: *const c_int, info: *c_int) void;
    extern "c" fn @"dtrtri$NEWLAPACK"(uplo: *const u8, diag: *const u8, n: *const c_int, a: ?[*]f64, lda: *const c_int, info: *c_int) void;

    extern "c" fn @"sgeqrf$NEWLAPACK"(m: *const c_int, n: *const c_int, a: ?[*]f32, lda: *const c_int, tau: ?[*]f32, work: ?[*]f32, lwork: *const c_int, info: *c_int) void;
    extern "c" fn @"dgeqrf$NEWLAPACK"(m: *const c_int, n: *const c_int, a: ?[*]f64, lda: *const c_int, tau: ?[*]f64, work: ?[*]f64, lwork: *const c_int, info: *c_int) void;

    extern "c" fn @"sorgqr$NEWLAPACK"(m: *const c_int, n: *const c_int, k: *const c_int, a: ?[*]f32, lda: *const c_int, tau: ?[*]const f32, work: ?[*]f32, lwork: *const c_int, info: *c_int) void;
    extern "c" fn @"dorgqr$NEWLAPACK"(m: *const c_int, n: *const c_int, k: *const c_int, a: ?[*]f64, lda: *const c_int, tau: ?[*]const f64, work: ?[*]f64, lwork: *const c_int, info: *c_int) void;

    extern "c" fn @"sgesdd$NEWLAPACK"(jobz: *const u8, m: *const c_int, n: *const c_int, a: ?[*]f32, lda: *const c_int, s: ?[*]f32, u: ?[*]f32, ldu: *const c_int, vt: ?[*]f32, ldvt: *const c_int, work: ?[*]f32, lwork: *const c_int, iwork: ?[*]c_int, info: *c_int) void;
    extern "c" fn @"dgesdd$NEWLAPACK"(jobz: *const u8, m: *const c_int, n: *const c_int, a: ?[*]f64, lda: *const c_int, s: ?[*]f64, u: ?[*]f64, ldu: *const c_int, vt: ?[*]f64, ldvt: *const c_int, work: ?[*]f64, lwork: *const c_int, iwork: ?[*]c_int, info: *c_int) void;
    extern "c" fn @"cgesdd$NEWLAPACK"(jobz: *const u8, m: *const c_int, n: *const c_int, a: ?[*]C64, lda: *const c_int, s: ?[*]f32, u: ?[*]C64, ldu: *const c_int, vt: ?[*]C64, ldvt: *const c_int, work: ?[*]C64, lwork: *const c_int, rwork: ?[*]f32, iwork: ?[*]c_int, info: *c_int) void;

    extern "c" fn @"ssyevd$NEWLAPACK"(jobz: *const u8, uplo: *const u8, n: *const c_int, a: ?[*]f32, lda: *const c_int, w: ?[*]f32, work: ?[*]f32, lwork: *const c_int, iwork: ?[*]c_int, liwork: *const c_int, info: *c_int) void;
    extern "c" fn @"dsyevd$NEWLAPACK"(jobz: *const u8, uplo: *const u8, n: *const c_int, a: ?[*]f64, lda: *const c_int, w: ?[*]f64, work: ?[*]f64, lwork: *const c_int, iwork: ?[*]c_int, liwork: *const c_int, info: *c_int) void;
    extern "c" fn @"cheevd$NEWLAPACK"(jobz: *const u8, uplo: *const u8, n: *const c_int, a: ?[*]C64, lda: *const c_int, w: ?[*]f32, work: ?[*]C64, lwork: *const c_int, rwork: ?[*]f32, lrwork: *const c_int, iwork: ?[*]c_int, liwork: *const c_int, info: *c_int) void;

    extern "c" fn @"sgeev$NEWLAPACK"(jobvl: *const u8, jobvr: *const u8, n: *const c_int, a: ?[*]f32, lda: *const c_int, wr: ?[*]f32, wi: ?[*]f32, vl: ?[*]f32, ldvl: *const c_int, vr: ?[*]f32, ldvr: *const c_int, work: ?[*]f32, lwork: *const c_int, info: *c_int) void;
    extern "c" fn @"dgeev$NEWLAPACK"(jobvl: *const u8, jobvr: *const u8, n: *const c_int, a: ?[*]f64, lda: *const c_int, wr: ?[*]f64, wi: ?[*]f64, vl: ?[*]f64, ldvl: *const c_int, vr: ?[*]f64, ldvr: *const c_int, work: ?[*]f64, lwork: *const c_int, info: *c_int) void;
    extern "c" fn @"cgeev$NEWLAPACK"(jobvl: *const u8, jobvr: *const u8, n: *const c_int, a: ?[*]C64, lda: *const c_int, w: ?[*]C64, vl: ?[*]C64, ldvl: *const c_int, vr: ?[*]C64, ldvr: *const c_int, work: ?[*]C64, lwork: *const c_int, rwork: ?[*]f32, info: *c_int) void;

    extern "c" fn @"cblas_sgemm$NEWLAPACK"(order: c_int, transA: c_int, transB: c_int, m: c_int, n: c_int, k: c_int, alpha: f32, a: [*]const f32, lda: c_int, b: [*]const f32, ldb: c_int, beta: f32, c: [*]f32, ldc: c_int) void;
    extern "c" fn @"cblas_dgemm$NEWLAPACK"(order: c_int, transA: c_int, transB: c_int, m: c_int, n: c_int, k: c_int, alpha: f64, a: [*]const f64, lda: c_int, b: [*]const f64, ldb: c_int, beta: f64, c: [*]f64, ldc: c_int) void;
    extern "c" fn @"cblas_cgemm$NEWLAPACK"(order: c_int, transA: c_int, transB: c_int, m: c_int, n: c_int, k: c_int, alpha: *const C64, a: [*]const C64, lda: c_int, b: [*]const C64, ldb: c_int, beta: *const C64, c: [*]C64, ldc: c_int) void;
} else struct {};

fn checkCpuStream(comptime prefix: []const u8, s: mlx_stream) bool {
    if (mlx.isCpuStream(s)) return true;
    _ = mlx.failErr(prefix ++ " This op is not yet supported on the GPU. Explicitly pass a CPU stream to run it.");
    return false;
}

fn checkFloat(comptime prefix: []const u8, dt: mlx_dtype) bool {
    if (dt == .float32 or dt == .float64) return true;
    _ = mlx.failErr(prefix ++ " Arrays must have type float32 or float64.");
    return false;
}

fn checkFloatOrComplex(comptime prefix: []const u8, dt: mlx_dtype) bool {
    if (dt == .float32 or dt == .float64 or dt == .complex64) return true;
    _ = mlx.failErr(prefix ++ " Arrays must have type float32, float64 or complex64.");
    return false;
}

fn isInexact(dt: mlx_dtype) bool {
    return dt == .float16 or dt == .bfloat16 or dt == .float32 or dt == .float64 or dt == .complex64;
}

fn atLeastFloat(dt: mlx_dtype) mlx_dtype {
    return if (isInexact(dt)) dt else .float32;
}

fn shapeOf(a: mlx_array, out: *[MAX_DIMS]c_int) usize {
    const nd = mlx.mlx_array_ndim(a);
    for (0..nd) |i| out[i] = mlx.mlx_array_dim(a, @intCast(i));
    return nd;
}

fn batchCount(dims: []const c_int) usize {
    var n: usize = 1;
    for (dims) |d| n *= @intCast(d);
    return n;
}

/// Read any strided `f32`/`f64`/`C64` array as a freshly allocated row-contiguous host slice.
pub fn readContiguousHost(comptime T: type, a: mlx_array, s: mlx_stream, alloc: std.mem.Allocator) ![]T {
    const total = mlx.mlx_array_size(a);
    const out = try alloc.alloc(T, total);
    errdefer alloc.free(out);
    if (total == 0) return out;

    var dense = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dense);
    if (mlx.mlx_contiguous(&dense, a, false, s) != 0) return error.ContiguousFailed;
    const raw = mlx.mlx_array_data_uint8(dense) orelse return error.DataNull;
    const nbytes = total * @sizeOf(T);
    @memcpy(std.mem.sliceAsBytes(out), raw[0..nbytes]);
    return out;
}

fn newRowContiguousArray(comptime T: type, data: []const T, dims: []const c_int, dt: mlx_dtype) !mlx_array {
    if (dt == .complex64) {
        var dims_i32: [MAX_DIMS]i32 = @splat(0);
        for (0..dims.len) |i| dims_i32[i] = @intCast(dims[i]);
        const bytes: ?[*]const u8 = if (data.len > 0) @ptrCast(data.ptr) else null;
        return mlx.makeHostComplex64Array(dims_i32[0..dims.len], false, bytes) catch return error.AllocFailed;
    }
    const ptr: ?*const anyopaque = if (data.len > 0) @ptrCast(data.ptr) else null;
    const arr = mlx.mlx_array_new_data(ptr, if (dims.len > 0) dims.ptr else null, @intCast(dims.len), dt);
    if (arr.ctx == null) return error.AllocFailed;
    return arr;
}

/// Build an array with shape `dims` whose last two axes are column-major (strides swapped), matching
/// Stock MLX `LUF`, `Eigh`, and `Eig` output layout. `col_major_buf` stores each matrix in
/// column-major order of shape `(..., N, M)` so swapping axes `-1` and `-2` yields logical `(..., M, N)`.
fn newColMajorLast2Array(comptime T: type, col_major_buf: []const T, dims: []const c_int, dt: mlx_dtype, s: mlx_stream) !mlx_array {
    if (dt == .complex64) {
        var dims_i32: [MAX_DIMS]i32 = @splat(0);
        for (0..dims.len) |i| dims_i32[i] = @intCast(dims[i]);
        const bytes: ?[*]const u8 = if (col_major_buf.len > 0) @ptrCast(col_major_buf.ptr) else null;
        return mlx.makeHostComplex64Array(dims_i32[0..dims.len], true, bytes) catch return error.AllocFailed;
    }
    var swapped: [MAX_DIMS]c_int = @splat(0);
    @memcpy(swapped[0..dims.len], dims);
    std.mem.swap(c_int, &swapped[dims.len - 2], &swapped[dims.len - 1]);
    const tmp = try newRowContiguousArray(T, col_major_buf, swapped[0..dims.len], dt);
    defer _ = mlx.mlx_array_free(tmp);
    var out = mlx.mlx_array_new();
    if (mlx.mlx_swapaxes(&out, tmp, -1, -2, s) != 0) return error.SwapAxesFailed;
    return out;
}

/// Row-major CBLAS GEMM with explicit `alpha` and `beta` matching Stock MLX CPU
/// `matmul` / `addmm` (`cblas_sgemm$NEWLAPACK` / `cblas_dgemm$NEWLAPACK`).
pub fn cblasGemmRowMajorAlphaBeta(
    comptime T: type,
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: T,
    a: []const T,
    lda: usize,
    b: []const T,
    ldb: usize,
    beta: T,
    c: []T,
    ldc: usize,
) void {
    if (m == 0 or n == 0) return;
    if (k == 0) {
        if (beta == 0) {
            @memset(c[0 .. m * ldc], 0);
        } else {
            for (0..m) |i| {
                for (0..n) |j| c[i * ldc + j] *= beta;
            }
        }
        return;
    }
    if (comptime builtin.os.tag == .macos) {
        const ta = if (trans_a) accel.CBLAS_TRANS else accel.CBLAS_NO_TRANS;
        const tb = if (trans_b) accel.CBLAS_TRANS else accel.CBLAS_NO_TRANS;
        if (T == f32) {
            accel.@"cblas_sgemm$NEWLAPACK"(accel.CBLAS_ROW_MAJOR, ta, tb, @intCast(m), @intCast(n), @intCast(k), alpha, a.ptr, @intCast(lda), b.ptr, @intCast(ldb), beta, c.ptr, @intCast(ldc));
        } else if (T == f64) {
            accel.@"cblas_dgemm$NEWLAPACK"(accel.CBLAS_ROW_MAJOR, ta, tb, @intCast(m), @intCast(n), @intCast(k), alpha, a.ptr, @intCast(lda), b.ptr, @intCast(ldb), beta, c.ptr, @intCast(ldc));
        } else @compileError("unsupported cblasGemmRowMajorAlphaBeta type");
    } else {
        for (0..m) |i| {
            for (0..n) |j| {
                var acc: T = 0;
                for (0..k) |p| {
                    const av = if (trans_a) a[p * lda + i] else a[i * lda + p];
                    const bv = if (trans_b) b[j * ldb + p] else b[p * ldb + j];
                    acc += av * bv;
                }
                c[i * ldc + j] = if (beta == 0) alpha * acc else alpha * acc + beta * c[i * ldc + j];
            }
        }
    }
}

/// Row-major CBLAS GEMM matching Stock MLX CPU `matmul` (`cblas_sgemm$NEWLAPACK` / `cblas_dgemm$NEWLAPACK`).
pub fn cblasGemmRowMajor(
    comptime T: type,
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    a: []const T,
    lda: usize,
    b: []const T,
    ldb: usize,
    c: []T,
    ldc: usize,
) void {
    cblasGemmRowMajorAlphaBeta(T, trans_a, trans_b, m, n, k, 1.0, a, lda, b, ldb, 0.0, c, ldc);
}

/// Row-major CBLAS complex64 GEMM matching Stock MLX CPU `matmul<complex64_t>`
/// (`mlx/backend/cpu/gemms/cblas.cpp:92-128`).
pub fn cblasCgemmRowMajorPtr(
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: [*]const u64,
    lda: usize,
    b: [*]const u64,
    ldb: usize,
    beta: f32,
    c: [*]u64,
    ldc: usize,
) void {
    const a_c: [*]const C64 = @ptrCast(@alignCast(a));
    const b_c: [*]const C64 = @ptrCast(@alignCast(b));
    const c_c: [*]C64 = @ptrCast(@alignCast(c));
    const a_rows = if (trans_a) k else m;
    const b_rows = if (trans_b) n else k;
    cblasCgemmRowMajor(
        trans_a,
        trans_b,
        m,
        n,
        k,
        alpha,
        a_c[0 .. a_rows * lda],
        lda,
        b_c[0 .. b_rows * ldb],
        ldb,
        beta,
        c_c[0 .. m * ldc],
        ldc,
    );
}

pub fn cblasCgemmRowMajor(
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: []const C64,
    lda: usize,
    b: []const C64,
    ldb: usize,
    beta: f32,
    c: []C64,
    ldc: usize,
) void {
    if (m == 0 or n == 0) return;
    if (k == 0) {
        for (0..m) |i| {
            for (0..n) |j| {
                if (beta == 0.0) {
                    c[i * ldc + j] = .{ .re = 0, .im = 0 };
                } else {
                    c[i * ldc + j] = .{ .re = c[i * ldc + j].re * beta, .im = c[i * ldc + j].im * beta };
                }
            }
        }
        return;
    }
    if (comptime builtin.os.tag == .macos) {
        const ta = if (trans_a) accel.CBLAS_TRANS else accel.CBLAS_NO_TRANS;
        const tb = if (trans_b) accel.CBLAS_TRANS else accel.CBLAS_NO_TRANS;
        const calpha: C64 = .{ .re = alpha, .im = 0 };
        const cbeta: C64 = .{ .re = beta, .im = 0 };
        accel.@"cblas_cgemm$NEWLAPACK"(accel.CBLAS_ROW_MAJOR, ta, tb, @intCast(m), @intCast(n), @intCast(k), &calpha, a.ptr, @intCast(lda), b.ptr, @intCast(ldb), &cbeta, c.ptr, @intCast(ldc));
    } else {
        for (0..m) |i| {
            for (0..n) |j| {
                var ar: f32 = 0;
                var ai: f32 = 0;
                for (0..k) |p| {
                    const av = if (trans_a) a[p * lda + i] else a[i * lda + p];
                    const bv = if (trans_b) b[j * ldb + p] else b[p * ldb + j];
                    ar += av.re * bv.re - av.im * bv.im;
                    ai += av.re * bv.im + av.im * bv.re;
                }
                const prev = if (beta == 0.0) C64{ .re = 0, .im = 0 } else c[i * ldc + j];
                c[i * ldc + j] = .{
                    .re = alpha * ar + beta * prev.re,
                    .im = alpha * ai + beta * prev.im,
                };
            }
        }
    }
}

inline fn libmExpF32(x: f32) f32 {
    return host_libm.expF32(x);
}

inline fn libmLogF32(x: f32) f32 {
    return host_libm.logF32(x);
}

inline fn libmSincosF32(x: f32) host_libm.SincosF32 {
    return host_libm.sincosF32(x);
}

inline fn libmHypotF32(x: f32, y: f32) f32 {
    return host_libm.hypotF32(x, y);
}

inline fn libmAtan2F32(y: f32, x: f32) f32 {
    return host_libm.atan2F32(y, x);
}

inline fn libmSinhF32(x: f32) f32 {
    return host_libm.sinhF32(x);
}

inline fn libmCoshF32(x: f32) f32 {
    return host_libm.coshF32(x);
}

inline fn libmLog1pF32(x: f32) f32 {
    return host_libm.log1pF32(x);
}

inline fn rintF32(x: f32) f32 {
    return host_libm.rintF32(x);
}

pub const CpuComplexUnaryOp = enum {
    Abs,
    ArcCos,
    ArcCosh,
    ArcSin,
    ArcSinh,
    ArcTan,
    ArcTanh,
    Conjugate,
    Cos,
    Cosh,
    Exp,
    Log,
    Log1p,
    Log2,
    Log10,
    Negative,
    Sign,
    Sin,
    Sinh,
    Square,
    Sqrt,
    Rsqrt,
    Tan,
    Tanh,
    Round,
};

inline fn cMul(a: C64, b: C64) C64 {
    return host_libm.mulComplex64(a, b);
}

inline fn cDiv(a: C64, b: C64) C64 {
    return host_libm.divComplex64(a, b);
}

/// libc++ `std::polar<float>` (`<complex>`).
inline fn cPolar(rho: f32, theta: f32) C64 {
    const qnan = std.math.nan(f32);
    if (std.math.isNan(rho) or std.math.signbit(rho)) return .{ .re = qnan, .im = qnan };
    if (std.math.isNan(theta)) {
        if (std.math.isInf(rho)) return .{ .re = rho, .im = theta };
        return .{ .re = theta, .im = theta };
    }
    if (std.math.isInf(theta)) {
        if (std.math.isInf(rho)) return .{ .re = rho, .im = qnan };
        return .{ .re = qnan, .im = qnan };
    }
    const sc = libmSincosF32(theta);
    var x = rho * sc.c;
    if (std.math.isNan(x)) x = 0.0;
    var y = rho * sc.s;
    if (std.math.isNan(y)) y = 0.0;
    return .{ .re = x, .im = y };
}

/// libc++ `std::log<float>` (`<complex>`).
inline fn c64Log(z: C64) C64 {
    return .{ .re = libmLogF32(libmHypotF32(z.re, z.im)), .im = libmAtan2F32(z.im, z.re) };
}

/// libc++ `std::sqrt<float>` (`<complex>`).
inline fn cSqrt(z: C64) C64 {
    if (std.math.isInf(z.im)) return .{ .re = std.math.inf(f32), .im = z.im };
    if (std.math.isInf(z.re)) {
        if (z.re > 0.0) {
            return .{ .re = z.re, .im = if (std.math.isNan(z.im)) z.im else std.math.copysign(@as(f32, 0.0), z.im) };
        }
        return .{ .re = if (std.math.isNan(z.im)) z.im else 0.0, .im = std.math.copysign(z.re, z.im) };
    }
    return cPolar(@sqrt(libmHypotF32(z.re, z.im)), libmAtan2F32(z.im, z.re) / 2.0);
}

/// libc++ `std::exp<float>` (`<complex>`).
inline fn cExp64(z: C64) C64 {
    var im = z.im;
    if (im == 0.0) {
        return .{ .re = libmExpF32(z.re), .im = std.math.copysign(@as(f32, 0.0), z.im) };
    }
    if (std.math.isInf(z.re)) {
        if (z.re < 0.0) {
            if (!std.math.isFinite(im)) im = 1.0;
        } else if (im == 0.0 or !std.math.isFinite(im)) {
            if (std.math.isInf(im)) im = std.math.nan(f32);
            return .{ .re = z.re, .im = im };
        }
    }
    const e = libmExpF32(z.re);
    const sc = libmSincosF32(im);
    return .{ .re = e * sc.c, .im = e * sc.s };
}

/// libc++ `std::__sqr<float>` (`<complex>`).
inline fn cSqr(z: C64) C64 {
    return .{ .re = (z.re - z.im) * (z.re + z.im), .im = 2.0 * z.re * z.im };
}

/// libc++ `std::sinh<float>` (`<complex>`).
inline fn cSinh(z: C64) C64 {
    if (std.math.isInf(z.re) and !std.math.isFinite(z.im)) return .{ .re = z.re, .im = std.math.nan(f32) };
    if (z.re == 0.0 and !std.math.isFinite(z.im)) return .{ .re = z.re, .im = std.math.nan(f32) };
    if (z.im == 0.0 and !std.math.isFinite(z.re)) return z;
    const sc = libmSincosF32(z.im);
    return .{ .re = libmSinhF32(z.re) * sc.c, .im = libmCoshF32(z.re) * sc.s };
}

/// libc++ `std::cosh<float>` (`<complex>`).
inline fn cCosh(z: C64) C64 {
    if (std.math.isInf(z.re) and !std.math.isFinite(z.im)) return .{ .re = @abs(z.re), .im = std.math.nan(f32) };
    if (z.re == 0.0 and !std.math.isFinite(z.im)) return .{ .re = std.math.nan(f32), .im = z.re };
    if (z.re == 0.0 and z.im == 0.0) return .{ .re = 1.0, .im = z.im };
    if (z.im == 0.0 and !std.math.isFinite(z.re)) return .{ .re = @abs(z.re), .im = z.im };
    const sc = libmSincosF32(z.im);
    return .{ .re = libmCoshF32(z.re) * sc.c, .im = libmSinhF32(z.re) * sc.s };
}

/// libc++ `std::tanh<float>` (`<complex>`).
/// Note: Apple clang++ `-O3` calls scalar `cosf`/`sinf` here (separated by the inf branch).
inline fn cTanh(z: C64) C64 {
    if (std.math.isInf(z.re)) {
        if (!std.math.isFinite(z.im)) return .{ .re = std.math.copysign(@as(f32, 1.0), z.re), .im = 0.0 };
        return .{
            .re = std.math.copysign(@as(f32, 1.0), z.re),
            .im = std.math.copysign(@as(f32, 0.0), host_libm.sinF32(2.0 * z.im)),
        };
    }
    if (std.math.isNan(z.re) and z.im == 0.0) return z;
    const re2 = 2.0 * z.re;
    const im2 = 2.0 * z.im;
    const d = libmCoshF32(re2) + host_libm.cosF32(im2);
    const rsh = libmSinhF32(re2);
    if (std.math.isInf(rsh) and std.math.isInf(d)) {
        return .{ .re = if (rsh > 0.0) 1.0 else -1.0, .im = if (im2 > 0.0) 0.0 else -0.0 };
    }
    return .{ .re = rsh / d, .im = host_libm.sinF32(im2) / d };
}

/// libc++ `std::asinh<float>` (`<complex>`).
fn cAsinh(z: C64) C64 {
    const pi: f32 = @floatCast(std.math.pi);
    if (std.math.isInf(z.re)) {
        if (std.math.isNan(z.im)) return z;
        if (std.math.isInf(z.im)) return .{ .re = z.re, .im = std.math.copysign(pi * 0.25, z.im) };
        return .{ .re = z.re, .im = std.math.copysign(@as(f32, 0.0), z.im) };
    }
    if (std.math.isNan(z.re)) {
        if (std.math.isInf(z.im)) return .{ .re = z.im, .im = z.re };
        if (z.im == 0.0) return z;
        return .{ .re = z.re, .im = z.re };
    }
    if (std.math.isInf(z.im)) {
        return .{ .re = std.math.copysign(z.im, z.re), .im = std.math.copysign(pi / 2.0, z.im) };
    }
    const sq0 = cSqr(z);
    const root = cSqrt(.{ .re = sq0.re + 1.0, .im = sq0.im });
    const w = c64Log(.{ .re = z.re + root.re, .im = z.im + root.im });
    return .{ .re = std.math.copysign(w.re, z.re), .im = std.math.copysign(w.im, z.im) };
}

/// libc++ `std::acosh<float>` (`<complex>`).
fn cAcosh(z: C64) C64 {
    const pi: f32 = @floatCast(std.math.pi);
    if (std.math.isInf(z.re)) {
        if (std.math.isNan(z.im)) return .{ .re = @abs(z.re), .im = z.im };
        if (std.math.isInf(z.im)) {
            if (z.re > 0.0) return .{ .re = z.re, .im = std.math.copysign(pi * 0.25, z.im) };
            return .{ .re = -z.re, .im = std.math.copysign(pi * 0.75, z.im) };
        }
        if (z.re < 0.0) return .{ .re = -z.re, .im = std.math.copysign(pi, z.im) };
        return .{ .re = z.re, .im = std.math.copysign(@as(f32, 0.0), z.im) };
    }
    if (std.math.isNan(z.re)) {
        if (std.math.isInf(z.im)) return .{ .re = @abs(z.im), .im = z.re };
        return .{ .re = z.re, .im = z.re };
    }
    if (std.math.isInf(z.im)) {
        return .{ .re = @abs(z.im), .im = std.math.copysign(pi / 2.0, z.im) };
    }
    const sq0 = cSqr(z);
    const root = cSqrt(.{ .re = sq0.re - 1.0, .im = sq0.im });
    const w = c64Log(.{ .re = z.re + root.re, .im = z.im + root.im });
    return .{ .re = std.math.copysign(w.re, @as(f32, 0.0)), .im = std.math.copysign(w.im, z.im) };
}

/// libc++ `std::atanh<float>` (`<complex>`).
fn cAtanh(z: C64) C64 {
    const pi: f32 = @floatCast(std.math.pi);
    if (std.math.isInf(z.im)) {
        return .{ .re = std.math.copysign(@as(f32, 0.0), z.re), .im = std.math.copysign(pi / 2.0, z.im) };
    }
    if (std.math.isNan(z.im)) {
        if (std.math.isInf(z.re) or z.re == 0.0) {
            return .{ .re = std.math.copysign(@as(f32, 0.0), z.re), .im = z.im };
        }
        return .{ .re = z.im, .im = z.im };
    }
    if (std.math.isNan(z.re)) return .{ .re = z.re, .im = z.re };
    if (std.math.isInf(z.re)) {
        return .{ .re = std.math.copysign(@as(f32, 0.0), z.re), .im = std.math.copysign(pi / 2.0, z.im) };
    }
    if (@abs(z.re) == 1.0 and z.im == 0.0) {
        return .{ .re = std.math.copysign(std.math.inf(f32), z.re), .im = std.math.copysign(@as(f32, 0.0), z.im) };
    }
    const q = cDiv(.{ .re = 1.0 + z.re, .im = z.im }, .{ .re = 1.0 - z.re, .im = -z.im });
    const l = c64Log(q);
    const w: C64 = .{ .re = l.re / 2.0, .im = l.im / 2.0 };
    return .{ .re = std.math.copysign(w.re, z.re), .im = std.math.copysign(w.im, z.im) };
}

/// libc++ `std::acos<float>` (`<complex>`).
inline fn cAcos(z: C64) C64 {
    const pi: f32 = @floatCast(std.math.pi);
    if (std.math.isInf(z.re)) {
        if (std.math.isNan(z.im)) return .{ .re = z.im, .im = z.re };
        if (std.math.isInf(z.im)) {
            return .{ .re = (if (z.re < 0.0) @as(f32, 0.75) else @as(f32, 0.25)) * pi, .im = -z.im };
        }
        if (z.re < 0.0) {
            return .{ .re = pi, .im = if (std.math.signbit(z.im)) -z.re else z.re };
        }
        return .{ .re = 0.0, .im = if (std.math.signbit(z.im)) z.re else -z.re };
    }
    if (std.math.isNan(z.re)) {
        if (std.math.isInf(z.im)) return .{ .re = z.re, .im = -z.im };
        return .{ .re = z.re, .im = z.re };
    }
    if (std.math.isInf(z.im)) return .{ .re = pi / 2.0, .im = -z.im };
    if (z.re == 0.0 and (z.im == 0.0 or std.math.isNan(z.im))) return .{ .re = pi / 2.0, .im = -z.im };
    const sq0 = cSqr(z);
    const root = cSqrt(.{ .re = sq0.re - 1.0, .im = sq0.im });
    const w = c64Log(.{ .re = z.re + root.re, .im = z.im + root.im });
    if (std.math.signbit(z.im)) return .{ .re = @abs(w.im), .im = @abs(w.re) };
    return .{ .re = @abs(w.im), .im = -@abs(w.re) };
}

/// Stock MLX `simd::log1p<complex64_t>` (`mlx/backend/cpu/simd/base_simd.h:141-160`).
inline fn cLog1p(z: C64) C64 {
    const zabs = libmHypotF32(z.re, z.im);
    const theta = libmAtan2F32(z.im, z.re + 1.0);
    if (zabs < 0.5) {
        const r = z.re * (2.0 + z.re) + z.im * z.im;
        if (r == 0.0) return .{ .re = z.re, .im = theta };
        return .{ .re = 0.5 * libmLog1pF32(r), .im = theta };
    }
    const z0 = libmHypotF32(z.re + 1.0, z.im);
    return .{ .re = libmLogF32(z0), .im = theta };
}

/// CPU complex64 unary math matching Stock MLX `unary_ops.h` + libc++ `std::complex<float>` (`#1484`).
pub fn evalComplexUnaryCpu(op: CpuComplexUnaryOp, z: C64) C64 {
    @setEvalBranchQuota(10_000);
    return switch (op) {
        .Abs => .{ .re = libmHypotF32(z.re, z.im), .im = 0 },
        .Conjugate => .{ .re = z.re, .im = -z.im },
        .Negative => .{ .re = -z.re, .im = -z.im },
        .Square => cMul(z, z),
        .Sqrt => cSqrt(z),
        .Rsqrt => cDiv(.{ .re = 1.0, .im = 0.0 }, cSqrt(z)),
        .Exp => cExp64(z),
        .Log => c64Log(z),
        .Log2 => blk: {
            const y = c64Log(z);
            const ln2: f32 = @floatCast(std.math.ln2);
            break :blk .{ .re = y.re / ln2, .im = y.im / ln2 };
        },
        .Log10 => blk: {
            const y = c64Log(z);
            const ln10 = libmLogF32(10.0);
            break :blk .{ .re = y.re / ln10, .im = y.im / ln10 };
        },
        .Log1p => cLog1p(z),
        .Sin => blk: {
            const w = cSinh(.{ .re = -z.im, .im = z.re });
            break :blk .{ .re = w.im, .im = -w.re };
        },
        .Cos => cCosh(.{ .re = -z.im, .im = z.re }),
        .Tan => blk: {
            const w = cTanh(.{ .re = -z.im, .im = z.re });
            break :blk .{ .re = w.im, .im = -w.re };
        },
        .Sinh => cSinh(z),
        .Cosh => cCosh(z),
        .Tanh => cTanh(z),
        .ArcCos => cAcos(z),
        .ArcCosh => cAcosh(z),
        .ArcSin => blk: {
            const w = cAsinh(.{ .re = -z.im, .im = z.re });
            break :blk .{ .re = w.im, .im = -w.re };
        },
        .ArcSinh => cAsinh(z),
        .ArcTan => blk: {
            const w = cAtanh(.{ .re = -z.im, .im = z.re });
            break :blk .{ .re = w.im, .im = -w.re };
        },
        .ArcTanh => cAtanh(z),
        .Sign => blk: {
            if (z.re == 0.0 and z.im == 0.0) break :blk z;
            const r = libmHypotF32(z.re, z.im);
            // Stock's `x / simd::abs(x)` (cpu/unary_ops.h) divides by the complex number `(r, 0)`.
            break :blk cDiv(z, .{ .re = r, .im = 0.0 });
        },
        .Round => .{ .re = rintF32(z.re), .im = rintF32(z.im) },
    };
}

/// Stock MLX `complex64_t` comparison (`a < b`, lexicographic `(re, im)`).
pub inline fn complexLess(a: C64, b: C64) bool {
    return a.re < b.re or (a.re == b.re and a.im < b.im);
}

/// Stock MLX `complex64_t` comparison (`a > b`, lexicographic `(re, im)`).
pub inline fn complexGreater(a: C64, b: C64) bool {
    return a.re > b.re or (a.re == b.re and a.im > b.im);
}

/// Stock MLX `Min<complex64_t>` (`reduction/ops.h:217-232`) with component-wise NaN propagation.
pub inline fn complexMin(a: C64, b: C64) C64 {
    const rn = std.math.isNan(a.re) or std.math.isNan(b.re);
    const in_ = std.math.isNan(a.im) or std.math.isNan(b.im);
    if (!rn and !in_) return if (complexLess(a, b)) a else b;
    if (rn and !in_) return .{ .re = std.math.nan(f32), .im = if (a.im < b.im) a.im else b.im };
    if (!rn and in_) return .{ .re = if (a.re < b.re) a.re else b.re, .im = std.math.nan(f32) };
    return .{ .re = std.math.nan(f32), .im = std.math.nan(f32) };
}

/// Stock MLX `Max<complex64_t>` (`reduction/ops.h:277-292`) with component-wise NaN propagation.
pub inline fn complexMax(a: C64, b: C64) C64 {
    const rn = std.math.isNan(a.re) or std.math.isNan(b.re);
    const in_ = std.math.isNan(a.im) or std.math.isNan(b.im);
    if (!rn and !in_) return if (complexGreater(a, b)) a else b;
    if (rn and !in_) return .{ .re = std.math.nan(f32), .im = if (a.im > b.im) a.im else b.im };
    if (!rn and in_) return .{ .re = if (a.re > b.re) a.re else b.re, .im = std.math.nan(f32) };
    return .{ .re = std.math.nan(f32), .im = std.math.nan(f32) };
}

/// Stock MLX `detail::LogAddExp<complex64_t>` (`mlx/backend/cpu/binary_ops.h:72-80`).
pub inline fn complexLogAddExp(x: C64, y: C64) C64 {
    const x_nan = std.math.isNan(x.re) or std.math.isNan(x.im);
    const maxval = if (x_nan) x else if (complexGreater(x, y)) x else y;
    const minval = if (x_nan) x else if (complexLess(x, y)) x else y;
    const inf = std.math.inf(f32);
    if ((minval.re == -inf and minval.im == 0.0) or (maxval.re == inf and maxval.im == 0.0)) {
        return maxval;
    }
    const dexp = cExp64(.{ .re = minval.re - maxval.re, .im = minval.im - maxval.im });
    const lp = cLog1p(dexp);
    return .{ .re = maxval.re + lp.re, .im = maxval.im + lp.im };
}

/// Stock MLX `sort.h:49-57` strict weak ordering for `complex64_t` (any NaN component sorts last).
pub inline fn complexSortLess(a: C64, b: C64) bool {
    const an = std.math.isNan(a.re) or std.math.isNan(a.im);
    const bn = std.math.isNan(b.re) or std.math.isNan(b.im);
    if (an or bn) return (!an) and bn;
    return complexLess(a, b);
}

/// Stock MLX `complex64` truthiness (`bool(z)`): nonzero real or nonzero imag (including NaN).
pub inline fn complexTruthy(z: C64) bool {
    return (z.re != 0.0) or (z.im != 0.0);
}

pub inline fn complexMul(a: C64, b: C64) C64 {
    return cMul(a, b);
}

pub inline fn complexDiv(a: C64, b: C64) C64 {
    return cDiv(a, b);
}

pub fn broadcastShapes(a: []const c_int, b: []const c_int, out: *[MAX_DIMS]c_int) !usize {
    const nd = @max(a.len, b.len);
    if (nd > MAX_DIMS) return error.TooManyDims;
    for (0..nd) |i| {
        const da: c_int = if (i + a.len >= nd) a[i + a.len - nd] else 1;
        const db: c_int = if (i + b.len >= nd) b[i + b.len - nd] else 1;
        if (da == db) {
            out[i] = da;
        } else if (da == 1) {
            out[i] = db;
        } else if (db == 1) {
            out[i] = da;
        } else {
            return error.BroadcastMismatch;
        }
    }
    return nd;
}

fn batchIndexFromLinear(linear: usize, out_batch: []const c_int, in_batch: []const c_int) usize {
    var rem = linear;
    var in_idx: usize = 0;
    var in_stride: usize = 1;
    var i: usize = out_batch.len;
    while (i > 0) {
        i -= 1;
        const od: usize = @intCast(out_batch[i]);
        const coord = rem % od;
        rem /= od;
        if (i + in_batch.len >= out_batch.len) {
            const j = i + in_batch.len - out_batch.len;
            const id: usize = @intCast(in_batch[j]);
            const ic = if (id == 1) 0 else coord;
            in_idx += ic * in_stride;
            in_stride *= id;
        }
    }
    return in_idx;
}

// ---------------------------------------------------------------------------
// 1. Cholesky: mlx_linalg_cholesky
// ---------------------------------------------------------------------------
fn choleskyTyped(comptime T: type, a: mlx_array, upper: bool, s: mlx_stream) !mlx_array {
    const alloc = std.heap.c_allocator;
    var dims: [MAX_DIMS]c_int = @splat(0);
    const nd = shapeOf(a, &dims);
    const n: usize = @intCast(dims[nd - 1]);
    const dt: mlx_dtype = if (T == f32) .float32 else .float64;
    if (n == 0) return newRowContiguousArray(T, &.{}, dims[0..nd], dt);

    const buf = try readContiguousHost(T, a, s, alloc);
    defer alloc.free(buf);

    const batches = batchCount(dims[0 .. nd - 2]);
    const uplo: u8 = if (upper) 'L' else 'U';
    const n_c: c_int = @intCast(n);
    for (0..batches) |b| {
        const mat = buf[b * n * n ..][0 .. n * n];
        var info: c_int = 0;
        if (comptime builtin.os.tag == .macos) {
            if (T == f32) accel.@"spotrf$NEWLAPACK"(&uplo, &n_c, mat.ptr, &n_c, &info) else accel.@"dpotrf$NEWLAPACK"(&uplo, &n_c, mat.ptr, &n_c, &info);
        } else return error.UnsupportedPlatform;
        // Stock (cpu/cholesky.cpp:50-58) throws only for info < 0; a matrix that is not positive
        // definite (info > 0) keeps what potrf left, with the other triangle zeroed.
        if (info < 0) return error.LapackFailed;
        if (upper) {
            for (1..n) |i| {
                for (0..i) |j| mat[i * n + j] = 0;
            }
        } else {
            for (0..n) |i| {
                for (i + 1..n) |j| mat[i * n + j] = 0;
            }
        }
    }
    return newRowContiguousArray(T, buf, dims[0..nd], dt);
}

pub fn mlx_linalg_cholesky(res: *mlx_array, a: mlx_array, upper: bool, s: mlx_stream) callconv(.c) c_int {
    if (!checkCpuStream("[linalg::cholesky]", s)) return mlx.failOp("mlx_linalg_cholesky", "invalid argument", &.{a});
    const dt = mlx.mlx_array_dtype(a);
    if (!checkFloat("[linalg::cholesky]", dt)) return mlx.failOp("mlx_linalg_cholesky", "invalid argument", &.{a});
    const nd = mlx.mlx_array_ndim(a);
    if (nd < 2) return mlx.failErr("[linalg::cholesky] Arrays must have >= 2 dimensions.");
    if (mlx.mlx_array_dim(a, @intCast(nd - 1)) != mlx.mlx_array_dim(a, @intCast(nd - 2))) {
        return mlx.failErr("[linalg::cholesky] Cholesky decomposition is only defined for square matrices.");
    }
    const out = (if (dt == .float32) choleskyTyped(f32, a, upper, s) else choleskyTyped(f64, a, upper, s)) catch
        return mlx.failErr("[Cholesky::eval_cpu] Cholesky decomposition failed.");
    _ = mlx.mlx_array_set(res, out);
    _ = mlx.mlx_array_free(out);
    return 0;
}

// ---------------------------------------------------------------------------
// 2. Inverse / TriInv: mlx_linalg_inv, mlx_linalg_tri_inv
// ---------------------------------------------------------------------------
fn invTyped(comptime T: type, a: mlx_array, tri: bool, upper: bool, s: mlx_stream) !mlx_array {
    const alloc = std.heap.c_allocator;
    var dims: [MAX_DIMS]c_int = @splat(0);
    const nd = shapeOf(a, &dims);
    const n: usize = @intCast(dims[nd - 1]);
    const dt: mlx_dtype = if (T == f32) .float32 else .float64;
    if (n == 0) return newRowContiguousArray(T, &.{}, dims[0..nd], dt);

    const buf = try readContiguousHost(T, a, s, alloc);
    defer alloc.free(buf);
    const batches = batchCount(dims[0 .. nd - 2]);
    const n_c: c_int = @intCast(n);

    if (comptime builtin.os.tag != .macos) return error.UnsupportedPlatform;

    if (tri) {
        const uplo: u8 = if (upper) 'L' else 'U';
        const diag: u8 = 'N';
        for (0..batches) |b| {
            const mat = buf[b * n * n ..][0 .. n * n];
            if (upper) {
                for (1..n) |i| {
                    for (0..i) |j| mat[i * n + j] = 0;
                }
            } else {
                for (0..n) |i| {
                    for (i + 1..n) |j| mat[i * n + j] = 0;
                }
            }
            var info: c_int = 0;
            if (T == f32) accel.@"strtri$NEWLAPACK"(&uplo, &diag, &n_c, mat.ptr, &n_c, &info) else accel.@"dtrtri$NEWLAPACK"(&uplo, &diag, &n_c, mat.ptr, &n_c, &info);
            if (info != 0) return error.LapackFailed;
        }
    } else {
        const ipiv = try alloc.alloc(c_int, n);
        defer alloc.free(ipiv);
        var lwork_query: c_int = -1;
        var work_dim: T = 0;
        var info: c_int = 0;
        if (T == f32) accel.@"sgetri$NEWLAPACK"(&n_c, null, &n_c, null, @ptrCast(&work_dim), &lwork_query, &info) else accel.@"dgetri$NEWLAPACK"(&n_c, null, &n_c, null, @ptrCast(&work_dim), &lwork_query, &info);
        if (info != 0) return error.LapackFailed;
        const lwork_usize: usize = @max(@as(usize, 1), @as(usize, @intFromFloat(work_dim)));
        const lwork: c_int = @intCast(lwork_usize);
        const work = try alloc.alloc(T, lwork_usize);
        defer alloc.free(work);

        for (0..batches) |b| {
            const mat = buf[b * n * n ..][0 .. n * n];
            if (T == f32) {
                accel.@"sgetrf$NEWLAPACK"(&n_c, &n_c, mat.ptr, &n_c, ipiv.ptr, &info);
                if (info != 0) return error.LapackFailed;
                accel.@"sgetri$NEWLAPACK"(&n_c, mat.ptr, &n_c, ipiv.ptr, work.ptr, &lwork, &info);
                if (info != 0) return error.LapackFailed;
            } else {
                accel.@"dgetrf$NEWLAPACK"(&n_c, &n_c, mat.ptr, &n_c, ipiv.ptr, &info);
                if (info != 0) return error.LapackFailed;
                accel.@"dgetri$NEWLAPACK"(&n_c, mat.ptr, &n_c, ipiv.ptr, work.ptr, &lwork, &info);
                if (info != 0) return error.LapackFailed;
            }
        }
    }
    return newRowContiguousArray(T, buf, dims[0..nd], dt);
}

fn invImpl(res: *mlx_array, a: mlx_array, tri: bool, upper: bool, s: mlx_stream) c_int {
    if (!checkCpuStream("[linalg::inv]", s)) return mlx.failOp("invImpl", "invalid argument", &.{a});
    const dt = mlx.mlx_array_dtype(a);
    if (!checkFloat("[linalg::inv]", dt)) return mlx.failOp("invImpl", "invalid argument", &.{a});
    const nd = mlx.mlx_array_ndim(a);
    if (nd < 2) return mlx.failErr("[linalg::inv] Arrays must have >= 2 dimensions.");
    if (mlx.mlx_array_dim(a, @intCast(nd - 1)) != mlx.mlx_array_dim(a, @intCast(nd - 2))) {
        return mlx.failErr("[linalg::inv] Inverses are only defined for square matrices.");
    }
    const out = (if (dt == .float32) invTyped(f32, a, tri, upper, s) else invTyped(f64, a, tri, upper, s)) catch
        return mlx.failErr("[Inverse::eval_cpu] Inversion failed.");
    _ = mlx.mlx_array_set(res, out);
    _ = mlx.mlx_array_free(out);
    return 0;
}

pub fn mlx_linalg_inv(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    return invImpl(res, a, false, true, s);
}

pub fn mlx_linalg_tri_inv(res: *mlx_array, a: mlx_array, upper: bool, s: mlx_stream) callconv(.c) c_int {
    return invImpl(res, a, true, upper, s);
}

// ---------------------------------------------------------------------------
// 3. CholeskyInv: mlx_linalg_cholesky_inv
// ---------------------------------------------------------------------------
fn choleskyInvTyped(comptime T: type, a: mlx_array, upper: bool, s: mlx_stream) !mlx_array {
    const alloc = std.heap.c_allocator;
    var dims: [MAX_DIMS]c_int = @splat(0);
    const nd = shapeOf(a, &dims);
    const n: usize = @intCast(dims[nd - 1]);
    const dt: mlx_dtype = if (T == f32) .float32 else .float64;
    if (n == 0) return newRowContiguousArray(T, &.{}, dims[0..nd], dt);

    const l_inv = try invTyped(T, a, true, upper, s);
    defer _ = mlx.mlx_array_free(l_inv);
    const linv_buf = try readContiguousHost(T, l_inv, s, alloc);
    defer alloc.free(linv_buf);

    const batches = batchCount(dims[0 .. nd - 2]);
    const out_buf = try alloc.alloc(T, batches * n * n);
    defer alloc.free(out_buf);
    for (0..batches) |b| {
        const m = linv_buf[b * n * n ..][0 .. n * n];
        const o = out_buf[b * n * n ..][0 .. n * n];
        if (upper) {
            // L_inv @ L_inv^T
            cblasGemmRowMajor(T, false, true, n, n, n, m, n, m, n, o, n);
        } else {
            // L_inv^T @ L_inv
            cblasGemmRowMajor(T, true, false, n, n, n, m, n, m, n, o, n);
        }
    }
    return newRowContiguousArray(T, out_buf, dims[0..nd], dt);
}

pub fn mlx_linalg_cholesky_inv(res: *mlx_array, a: mlx_array, upper: bool, s: mlx_stream) callconv(.c) c_int {
    if (!checkCpuStream("[linalg::cholesky_inv]", s)) return mlx.failOp("mlx_linalg_cholesky_inv", "invalid argument", &.{a});
    const dt = mlx.mlx_array_dtype(a);
    if (!checkFloat("[linalg::cholesky_inv]", dt)) return mlx.failOp("mlx_linalg_cholesky_inv", "invalid argument", &.{a});
    const nd = mlx.mlx_array_ndim(a);
    if (nd < 2) return mlx.failErr("[linalg::cholesky_inv] Arrays must have >= 2 dimensions.");
    if (mlx.mlx_array_dim(a, @intCast(nd - 1)) != mlx.mlx_array_dim(a, @intCast(nd - 2))) {
        return mlx.failErr("[linalg::cholesky_inv] Cholesky inverse is only defined for square matrices.");
    }
    const out = (if (dt == .float32) choleskyInvTyped(f32, a, upper, s) else choleskyInvTyped(f64, a, upper, s)) catch
        return mlx.failErr("[linalg::cholesky_inv] failed.");
    _ = mlx.mlx_array_set(res, out);
    _ = mlx.mlx_array_free(out);
    return 0;
}

// ---------------------------------------------------------------------------
// 4. QR: mlx_linalg_qr
// ---------------------------------------------------------------------------
fn qrTyped(comptime T: type, a: mlx_array, s: mlx_stream) !struct { q: mlx_array, r: mlx_array } {
    const alloc = std.heap.c_allocator;
    var dims: [MAX_DIMS]c_int = @splat(0);
    const nd = shapeOf(a, &dims);
    const m: usize = @intCast(dims[nd - 2]);
    const n: usize = @intCast(dims[nd - 1]);
    const k: usize = @min(m, n);
    const dt: mlx_dtype = if (T == f32) .float32 else .float64;

    var q_dims = dims;
    q_dims[nd - 1] = @intCast(k);
    var r_dims = dims;
    r_dims[nd - 2] = @intCast(k);

    if (m == 0 or n == 0) {
        const q = try newRowContiguousArray(T, &.{}, q_dims[0..nd], dt);
        errdefer _ = mlx.mlx_array_free(q);
        const r = try newRowContiguousArray(T, &.{}, r_dims[0..nd], dt);
        return .{ .q = q, .r = r };
    }
    if (comptime builtin.os.tag != .macos) return error.UnsupportedPlatform;

    const src = try readContiguousHost(T, a, s, alloc);
    defer alloc.free(src);
    const batches = batchCount(dims[0 .. nd - 2]);
    const q_buf = try alloc.alloc(T, batches * m * k);
    defer alloc.free(q_buf);
    const r_buf = try alloc.alloc(T, batches * k * n);
    defer alloc.free(r_buf);
    const col_buf = try alloc.alloc(T, m * n);
    defer alloc.free(col_buf);
    const tau = try alloc.alloc(T, k);
    defer alloc.free(tau);

    const m_c: c_int = @intCast(m);
    const n_c: c_int = @intCast(n);
    const k_c: c_int = @intCast(k);
    var lwork_q: c_int = -1;
    var w1: T = 0;
    var w2: T = 0;
    var info: c_int = 0;
    if (T == f32) {
        accel.@"sgeqrf$NEWLAPACK"(&m_c, &n_c, null, &m_c, null, @ptrCast(&w1), &lwork_q, &info);
        if (info != 0) return error.LapackFailed;
        accel.@"sorgqr$NEWLAPACK"(&m_c, &k_c, &k_c, null, &m_c, null, @ptrCast(&w2), &lwork_q, &info);
        if (info != 0) return error.LapackFailed;
    } else {
        accel.@"dgeqrf$NEWLAPACK"(&m_c, &n_c, null, &m_c, null, @ptrCast(&w1), &lwork_q, &info);
        if (info != 0) return error.LapackFailed;
        accel.@"dorgqr$NEWLAPACK"(&m_c, &k_c, &k_c, null, &m_c, null, @ptrCast(&w2), &lwork_q, &info);
        if (info != 0) return error.LapackFailed;
    }
    const lwork_usize: usize = @max(@as(usize, 1), @max(@as(usize, @intFromFloat(w1)), @as(usize, @intFromFloat(w2))));
    const lwork: c_int = @intCast(lwork_usize);
    const work = try alloc.alloc(T, lwork_usize);
    defer alloc.free(work);

    for (0..batches) |b| {
        const s_mat = src[b * m * n ..][0 .. m * n];
        for (0..m) |i| {
            for (0..n) |j| col_buf[j * m + i] = s_mat[i * n + j];
        }
        if (T == f32) {
            accel.@"sgeqrf$NEWLAPACK"(&m_c, &n_c, col_buf.ptr, &m_c, tau.ptr, work.ptr, &lwork, &info);
        } else {
            accel.@"dgeqrf$NEWLAPACK"(&m_c, &n_c, col_buf.ptr, &m_c, tau.ptr, work.ptr, &lwork, &info);
        }
        if (info != 0) return error.LapackFailed;

        // Extract upper-triangular R (K x N, row-major)
        const r_mat = r_buf[b * k * n ..][0 .. k * n];
        for (0..k) |i| {
            for (0..n) |j| {
                r_mat[i * n + j] = if (j >= i) col_buf[j * m + i] else 0;
            }
        }
        if (T == f32) {
            accel.@"sorgqr$NEWLAPACK"(&m_c, &k_c, &k_c, col_buf.ptr, &m_c, tau.ptr, work.ptr, &lwork, &info);
        } else {
            accel.@"dorgqr$NEWLAPACK"(&m_c, &k_c, &k_c, col_buf.ptr, &m_c, tau.ptr, work.ptr, &lwork, &info);
        }
        if (info != 0) return error.LapackFailed;

        // Transpose Q (M x K, row-major)
        const q_mat = q_buf[b * m * k ..][0 .. m * k];
        for (0..m) |i| {
            for (0..k) |j| q_mat[i * k + j] = col_buf[j * m + i];
        }
    }

    const q = try newRowContiguousArray(T, q_buf, q_dims[0..nd], dt);
    errdefer _ = mlx.mlx_array_free(q);
    const r = try newRowContiguousArray(T, r_buf, r_dims[0..nd], dt);
    return .{ .q = q, .r = r };
}

pub fn mlx_linalg_qr(res_0: *mlx_array, res_1: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    if (!checkCpuStream("[linalg::qr]", s)) return mlx.failOp("mlx_linalg_qr", "invalid argument", &.{a});
    const dt = mlx.mlx_array_dtype(a);
    if (!checkFloat("[linalg::qr]", dt)) return mlx.failOp("mlx_linalg_qr", "invalid argument", &.{a});
    if (mlx.mlx_array_ndim(a) < 2) return mlx.failErr("[linalg::qr] Arrays must have >= 2 dimensions.");
    const out = (if (dt == .float32) qrTyped(f32, a, s) else qrTyped(f64, a, s)) catch
        return mlx.failErr("[QRF::eval_cpu] QR decomposition failed.");
    _ = mlx.mlx_array_set(res_0, out.q);
    _ = mlx.mlx_array_set(res_1, out.r);
    _ = mlx.mlx_array_free(out.q);
    _ = mlx.mlx_array_free(out.r);
    return 0;
}

// ---------------------------------------------------------------------------
// 5. LUF / LU: mlx_linalg_lu_factor, mlx_linalg_lu
// ---------------------------------------------------------------------------
fn luRawTyped(comptime T: type, a: mlx_array, s: mlx_stream, alloc: std.mem.Allocator) !struct {
    lu_col: []T,
    pivots: []u32,
    row_pivots: []u32,
    dims: [MAX_DIMS]c_int,
    nd: usize,
} {
    var dims: [MAX_DIMS]c_int = @splat(0);
    const nd = shapeOf(a, &dims);
    const m: usize = @intCast(dims[nd - 2]);
    const n: usize = @intCast(dims[nd - 1]);
    const k: usize = @min(m, n);
    const batches = batchCount(dims[0 .. nd - 2]);

    const lu_col = try alloc.alloc(T, batches * m * n);
    errdefer alloc.free(lu_col);
    const pivots = try alloc.alloc(u32, batches * k);
    errdefer alloc.free(pivots);
    const row_pivots = try alloc.alloc(u32, batches * m);
    errdefer alloc.free(row_pivots);

    for (0..batches) |b| {
        const rp = row_pivots[b * m ..][0..m];
        for (0..m) |i| rp[i] = @intCast(i);
    }
    if (m == 0 or n == 0) {
        return .{ .lu_col = lu_col, .pivots = pivots, .row_pivots = row_pivots, .dims = dims, .nd = nd };
    }
    if (comptime builtin.os.tag != .macos) return error.UnsupportedPlatform;

    const src = try readContiguousHost(T, a, s, alloc);
    defer alloc.free(src);
    const ipiv = try alloc.alloc(c_int, k);
    defer alloc.free(ipiv);
    const m_c: c_int = @intCast(m);
    const n_c: c_int = @intCast(n);

    for (0..batches) |b| {
        const s_mat = src[b * m * n ..][0 .. m * n];
        const l_mat = lu_col[b * m * n ..][0 .. m * n];
        for (0..m) |i| {
            for (0..n) |j| l_mat[j * m + i] = s_mat[i * n + j];
        }
        var info: c_int = 0;
        if (T == f32) {
            accel.@"sgetrf$NEWLAPACK"(&m_c, &n_c, l_mat.ptr, &m_c, ipiv.ptr, &info);
        } else {
            accel.@"dgetrf$NEWLAPACK"(&m_c, &n_c, l_mat.ptr, &m_c, ipiv.ptr, &info);
        }
        if (info < 0) return error.LapackFailed;
        const pv = pivots[b * k ..][0..k];
        const rp = row_pivots[b * m ..][0..m];
        for (0..k) |i| {
            pv[i] = @intCast(ipiv[i] - 1);
        }
        // Match `mlx/backend/cpu/luf.cpp:91-97`: apply pivot swaps in reverse order.
        var j: usize = k;
        while (j > 0) {
            j -= 1;
            std.mem.swap(u32, &rp[j], &rp[pv[j]]);
        }
    }
    return .{ .lu_col = lu_col, .pivots = pivots, .row_pivots = row_pivots, .dims = dims, .nd = nd };
}

fn luFactorTyped(comptime T: type, a: mlx_array, s: mlx_stream) !struct { lu: mlx_array, piv: mlx_array } {
    const alloc = std.heap.c_allocator;
    const raw = try luRawTyped(T, a, s, alloc);
    defer alloc.free(raw.lu_col);
    defer alloc.free(raw.pivots);
    defer alloc.free(raw.row_pivots);

    const nd = raw.nd;
    const m = raw.dims[nd - 2];
    const n = raw.dims[nd - 1];
    var piv_dims = raw.dims;
    piv_dims[nd - 2] = @min(m, n);
    const dt: mlx_dtype = if (T == f32) .float32 else .float64;

    const lu = try newColMajorLast2Array(T, raw.lu_col, raw.dims[0..nd], dt, s);
    errdefer _ = mlx.mlx_array_free(lu);
    const piv = try newRowContiguousArray(u32, raw.pivots, piv_dims[0 .. nd - 1], .uint32);
    return .{ .lu = lu, .piv = piv };
}

fn luTyped(comptime T: type, a: mlx_array, s: mlx_stream) !struct { p: mlx_array, l: mlx_array, u: mlx_array } {
    const alloc = std.heap.c_allocator;
    const raw = try luRawTyped(T, a, s, alloc);
    defer alloc.free(raw.lu_col);
    defer alloc.free(raw.pivots);
    defer alloc.free(raw.row_pivots);

    const nd = raw.nd;
    const m: usize = @intCast(raw.dims[nd - 2]);
    const n: usize = @intCast(raw.dims[nd - 1]);
    const k: usize = @min(m, n);
    const batches = batchCount(raw.dims[0 .. nd - 2]);
    const dt: mlx_dtype = if (T == f32) .float32 else .float64;

    const l_buf = try alloc.alloc(T, batches * m * k);
    defer alloc.free(l_buf);
    const u_buf = try alloc.alloc(T, batches * k * n);
    defer alloc.free(u_buf);

    for (0..batches) |b| {
        const lu_mat = raw.lu_col[b * m * n ..][0 .. m * n];
        const l_mat = l_buf[b * m * k ..][0 .. m * k];
        const u_mat = u_buf[b * k * n ..][0 .. k * n];
        for (0..m) |i| {
            for (0..k) |j| {
                // linalg.cpp:664 adds eye(M, K), so a -0.0 below the diagonal becomes 0.0.
                l_mat[i * k + j] = if (i > j) lu_mat[j * m + i] + 0.0 else if (i == j) 1.0 else 0.0;
            }
        }
        for (0..k) |i| {
            for (0..n) |j| {
                u_mat[i * n + j] = if (j >= i) lu_mat[j * m + i] else 0.0;
            }
        }
    }

    var p_dims = raw.dims;
    var l_dims = raw.dims;
    l_dims[nd - 1] = @intCast(k);
    var u_dims = raw.dims;
    u_dims[nd - 2] = @intCast(k);

    const p = try newRowContiguousArray(u32, raw.row_pivots, p_dims[0 .. nd - 1], .uint32);
    errdefer _ = mlx.mlx_array_free(p);
    const l = try newRowContiguousArray(T, l_buf, l_dims[0..nd], dt);
    errdefer _ = mlx.mlx_array_free(l);
    const u = try newRowContiguousArray(T, u_buf, u_dims[0..nd], dt);
    return .{ .p = p, .l = l, .u = u };
}

pub fn mlx_linalg_lu_factor(res_0: *mlx_array, res_1: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    if (!checkCpuStream("[linalg::lu_factor]", s)) return mlx.failOp("mlx_linalg_lu_factor", "invalid argument", &.{a});
    const dt = mlx.mlx_array_dtype(a);
    if (!checkFloat("[linalg::lu_factor]", dt)) return mlx.failOp("mlx_linalg_lu_factor", "invalid argument", &.{a});
    if (mlx.mlx_array_ndim(a) < 2) return mlx.failErr("[linalg::lu_factor] Arrays must have >= 2 dimensions.");
    const out = (if (dt == .float32) luFactorTyped(f32, a, s) else luFactorTyped(f64, a, s)) catch
        return mlx.failErr("[LUF::eval_cpu] LU factorization failed.");
    _ = mlx.mlx_array_set(res_0, out.lu);
    _ = mlx.mlx_array_set(res_1, out.piv);
    _ = mlx.mlx_array_free(out.lu);
    _ = mlx.mlx_array_free(out.piv);
    return 0;
}

pub fn mlx_linalg_lu(res: *mlx_vector_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    if (!checkCpuStream("[linalg::lu]", s)) return mlx.failOp("mlx_linalg_lu", "invalid argument", &.{a});
    const dt = mlx.mlx_array_dtype(a);
    if (!checkFloat("[linalg::lu]", dt)) return mlx.failOp("mlx_linalg_lu", "invalid argument", &.{a});
    if (mlx.mlx_array_ndim(a) < 2) return mlx.failErr("[linalg::lu] Arrays must have >= 2 dimensions.");
    const out = (if (dt == .float32) luTyped(f32, a, s) else luTyped(f64, a, s)) catch
        return mlx.failErr("[linalg::lu] LU decomposition failed.");
    defer {
        _ = mlx.mlx_array_free(out.p);
        _ = mlx.mlx_array_free(out.l);
        _ = mlx.mlx_array_free(out.u);
    }
    const items = [_]mlx_array{ out.p, out.l, out.u };
    const vec = mlx.mlx_vector_array_new_data(&items, 3);
    if (vec.ctx == null) return mlx.failErr("out of memory");
    if (res.ctx != null) _ = mlx.mlx_vector_array_free(res.*);
    res.* = vec;
    return 0;
}

// ---------------------------------------------------------------------------
// 6. SVD: mlx_linalg_svd
// ---------------------------------------------------------------------------
fn svdTyped(comptime T: type, a: mlx_array, compute_uv: bool, s: mlx_stream) !struct {
    u: ?mlx_array,
    s_arr: mlx_array,
    vt: ?mlx_array,
} {
    const R = if (T == C64) f32 else T;
    const dt: mlx_dtype = if (T == f32) .float32 else if (T == f64) .float64 else .complex64;
    const r_dt: mlx_dtype = if (R == f32) .float32 else .float64;
    const alloc = std.heap.c_allocator;

    var dims: [MAX_DIMS]c_int = @splat(0);
    const nd = shapeOf(a, &dims);
    const m: usize = @intCast(dims[nd - 2]);
    const n: usize = @intCast(dims[nd - 1]);
    const k: usize = @min(m, n);
    const batches = batchCount(dims[0 .. nd - 2]);

    var s_dims = dims;
    s_dims[nd - 2] = @intCast(k);
    var u_dims = dims;
    u_dims[nd - 1] = @intCast(m);
    var vt_dims = dims;
    vt_dims[nd - 2] = @intCast(n);

    if (m == 0 or n == 0) {
        const s_arr = try newRowContiguousArray(R, &.{}, s_dims[0 .. nd - 1], r_dt);
        errdefer _ = mlx.mlx_array_free(s_arr);
        if (!compute_uv) return .{ .u = null, .s_arr = s_arr, .vt = null };
        const u_buf = try alloc.alloc(T, batches * m * m);
        defer alloc.free(u_buf);
        const zero_v: T = if (T == C64) .{ .re = 0, .im = 0 } else 0;
        const one_v: T = if (T == C64) .{ .re = 1, .im = 0 } else 1;
        @memset(u_buf, zero_v);
        for (0..batches) |b| {
            for (0..m) |j| u_buf[b * m * m + j * m + j] = one_v;
        }
        const vt_buf = try alloc.alloc(T, batches * n * n);
        defer alloc.free(vt_buf);
        @memset(vt_buf, zero_v);
        for (0..batches) |b| {
            for (0..n) |j| vt_buf[b * n * n + j * n + j] = one_v;
        }
        const u = try newRowContiguousArray(T, u_buf, u_dims[0..nd], dt);
        errdefer _ = mlx.mlx_array_free(u);
        const vt = try newRowContiguousArray(T, vt_buf, vt_dims[0..nd], dt);
        return .{ .u = u, .s_arr = s_arr, .vt = vt };
    }
    if (comptime builtin.os.tag != .macos) return error.UnsupportedPlatform;

    const in_buf = try readContiguousHost(T, a, s, alloc);
    defer alloc.free(in_buf);
    const s_buf = try alloc.alloc(R, batches * k);
    defer alloc.free(s_buf);
    const u_buf: []T = if (compute_uv) try alloc.alloc(T, batches * m * m) else &.{};
    defer if (compute_uv) alloc.free(u_buf);
    const vt_buf: []T = if (compute_uv) try alloc.alloc(T, batches * n * n) else &.{};
    defer if (compute_uv) alloc.free(vt_buf);

    const jobz: u8 = if (compute_uv) 'A' else 'N';
    const n_c: c_int = @intCast(n);
    const m_c: c_int = @intCast(m);
    const iwork = try alloc.alloc(c_int, 8 * k);
    defer alloc.free(iwork);
    const lrwork: usize = if (T == C64) (if (jobz == 'A') @max(@as(usize, 1), 5 * k * k + 5 * k) else @max(@as(usize, 1), 7 * k)) else 0;
    const rwork: []f32 = if (T == C64) try alloc.alloc(f32, lrwork) else &.{};
    defer if (T == C64) alloc.free(rwork);

    var lwork_q: c_int = -1;
    var work_dim: T = if (T == C64) .{ .re = 0, .im = 0 } else 0;
    var info: c_int = 0;
    if (T == f32) {
        accel.@"sgesdd$NEWLAPACK"(&jobz, &n_c, &m_c, null, &n_c, null, null, &n_c, null, &m_c, @ptrCast(&work_dim), &lwork_q, iwork.ptr, &info);
    } else if (T == f64) {
        accel.@"dgesdd$NEWLAPACK"(&jobz, &n_c, &m_c, null, &n_c, null, null, &n_c, null, &m_c, @ptrCast(&work_dim), &lwork_q, iwork.ptr, &info);
    } else {
        accel.@"cgesdd$NEWLAPACK"(&jobz, &n_c, &m_c, null, &n_c, null, null, &n_c, null, &m_c, @ptrCast(&work_dim), &lwork_q, rwork.ptr, iwork.ptr, &info);
    }
    if (info != 0) return error.LapackFailed;
    const lwork_f: f64 = if (T == C64) @floatCast(work_dim.re) else @floatCast(work_dim);
    const lwork_usize: usize = @max(@as(usize, 1), @as(usize, @intFromFloat(lwork_f)));
    const lwork: c_int = @intCast(lwork_usize);
    const work = try alloc.alloc(T, lwork_usize);
    defer alloc.free(work);

    for (0..batches) |b| {
        const a_ptr = in_buf[b * m * n ..].ptr;
        const s_ptr = s_buf[b * k ..].ptr;
        const u_arg: ?[*]T = if (compute_uv) vt_buf[b * n * n ..].ptr else null;
        const vt_arg: ?[*]T = if (compute_uv) u_buf[b * m * m ..].ptr else null;
        if (T == f32) {
            accel.@"sgesdd$NEWLAPACK"(&jobz, &n_c, &m_c, a_ptr, &n_c, s_ptr, u_arg, &n_c, vt_arg, &m_c, work.ptr, &lwork, iwork.ptr, &info);
        } else if (T == f64) {
            accel.@"dgesdd$NEWLAPACK"(&jobz, &n_c, &m_c, a_ptr, &n_c, s_ptr, u_arg, &n_c, vt_arg, &m_c, work.ptr, &lwork, iwork.ptr, &info);
        } else {
            accel.@"cgesdd$NEWLAPACK"(&jobz, &n_c, &m_c, a_ptr, &n_c, s_ptr, u_arg, &n_c, vt_arg, &m_c, work.ptr, &lwork, rwork.ptr, iwork.ptr, &info);
        }
        if (info != 0) return error.LapackFailed;
    }

    const s_arr = try newRowContiguousArray(R, s_buf, s_dims[0 .. nd - 1], r_dt);
    errdefer _ = mlx.mlx_array_free(s_arr);
    if (!compute_uv) return .{ .u = null, .s_arr = s_arr, .vt = null };
    const u = try newRowContiguousArray(T, u_buf, u_dims[0..nd], dt);
    errdefer _ = mlx.mlx_array_free(u);
    const vt = try newRowContiguousArray(T, vt_buf, vt_dims[0..nd], dt);
    return .{ .u = u, .s_arr = s_arr, .vt = vt };
}

pub fn mlx_linalg_svd(res: *mlx_vector_array, a: mlx_array, compute_uv: bool, s: mlx_stream) callconv(.c) c_int {
    if (!checkCpuStream("[linalg::svd]", s)) return mlx.failOp("mlx_linalg_svd", "invalid argument", &.{a});
    const dt = mlx.mlx_array_dtype(a);
    if (!checkFloatOrComplex("[linalg::svd]", dt)) return mlx.failOp("mlx_linalg_svd", "invalid argument", &.{a});
    if (mlx.mlx_array_ndim(a) < 2) return mlx.failErr("[linalg::svd] Input array must have >= 2 dimensions.");
    const out = (switch (dt) {
        .float32 => svdTyped(f32, a, compute_uv, s),
        .float64 => svdTyped(f64, a, compute_uv, s),
        .complex64 => svdTyped(C64, a, compute_uv, s),
        else => unreachable,
    }) catch return mlx.failErr("[SVD::eval_cpu] SVD failed.");
    defer {
        if (out.u) |u| _ = mlx.mlx_array_free(u);
        _ = mlx.mlx_array_free(out.s_arr);
        if (out.vt) |vt| _ = mlx.mlx_array_free(vt);
    }
    const vec = if (compute_uv) blk: {
        const items = [_]mlx_array{ out.u.?, out.s_arr, out.vt.? };
        break :blk mlx.mlx_vector_array_new_data(&items, 3);
    } else blk: {
        const items = [_]mlx_array{out.s_arr};
        break :blk mlx.mlx_vector_array_new_data(&items, 1);
    };
    if (vec.ctx == null) return mlx.failErr("out of memory");
    if (res.ctx != null) _ = mlx.mlx_vector_array_free(res.*);
    res.* = vec;
    return 0;
}

// ---------------------------------------------------------------------------
// 7. Eigh / Eigvalsh: mlx_linalg_eigh, mlx_linalg_eigvalsh
// ---------------------------------------------------------------------------
fn eighTyped(comptime T: type, a: mlx_array, uplo_in: u8, compute_vecs: bool, s: mlx_stream) !struct { vals: mlx_array, vecs: ?mlx_array } {
    const R = if (T == C64) f32 else T;
    const dt: mlx_dtype = if (T == f32) .float32 else if (T == f64) .float64 else .complex64;
    const r_dt: mlx_dtype = if (R == f32) .float32 else .float64;
    const alloc = std.heap.c_allocator;

    var dims: [MAX_DIMS]c_int = @splat(0);
    const nd = shapeOf(a, &dims);
    const n: usize = @intCast(dims[nd - 1]);
    const batches = batchCount(dims[0 .. nd - 2]);

    if (n == 0) {
        const vals = try newRowContiguousArray(R, &.{}, dims[0 .. nd - 1], r_dt);
        errdefer _ = mlx.mlx_array_free(vals);
        const vecs = if (compute_vecs) try newRowContiguousArray(T, &.{}, dims[0..nd], dt) else null;
        return .{ .vals = vals, .vecs = vecs };
    }
    if (comptime builtin.os.tag != .macos) return error.UnsupportedPlatform;

    const vec_buf = try readContiguousHost(T, a, s, alloc);
    defer alloc.free(vec_buf);
    const val_buf = try alloc.alloc(R, batches * n);
    defer alloc.free(val_buf);

    const jobz: u8 = if (compute_vecs) 'V' else 'N';
    const uplo: u8 = if (uplo_in == 'L') 'U' else 'L';
    const n_c: c_int = @intCast(n);
    var lwork_q: c_int = -1;
    var lrwork_q: c_int = -1;
    var liwork_q: c_int = -1;
    var work_dim: T = if (T == C64) .{ .re = 0, .im = 0 } else 0;
    var rwork_dim: f32 = 0;
    var iwork_dim: c_int = 0;
    var info: c_int = 0;

    if (T == f32) {
        accel.@"ssyevd$NEWLAPACK"(&jobz, &uplo, &n_c, null, &n_c, null, @ptrCast(&work_dim), &lwork_q, @ptrCast(&iwork_dim), &liwork_q, &info);
    } else if (T == f64) {
        accel.@"dsyevd$NEWLAPACK"(&jobz, &uplo, &n_c, null, &n_c, null, @ptrCast(&work_dim), &lwork_q, @ptrCast(&iwork_dim), &liwork_q, &info);
    } else {
        accel.@"cheevd$NEWLAPACK"(&jobz, &uplo, &n_c, null, &n_c, null, @ptrCast(&work_dim), &lwork_q, @ptrCast(&rwork_dim), &lrwork_q, @ptrCast(&iwork_dim), &liwork_q, &info);
    }
    const lwork_f: f64 = if (T == C64) @floatCast(work_dim.re) else @floatCast(work_dim);
    const lwork_usize: usize = @max(@as(usize, 1), @as(usize, @intFromFloat(lwork_f)));
    const liwork_usize: usize = @max(@as(usize, 1), @as(usize, @intCast(iwork_dim)));
    const lrwork_usize: usize = if (T == C64) @max(@as(usize, 1), @as(usize, @intFromFloat(rwork_dim))) else 0;
    const lwork: c_int = @intCast(lwork_usize);
    const liwork: c_int = @intCast(liwork_usize);
    const lrwork: c_int = @intCast(lrwork_usize);

    const work = try alloc.alloc(T, lwork_usize);
    defer alloc.free(work);
    const iwork = try alloc.alloc(c_int, liwork_usize);
    defer alloc.free(iwork);
    const rwork: []f32 = if (T == C64) try alloc.alloc(f32, lrwork_usize) else &.{};
    defer if (T == C64) alloc.free(rwork);

    for (0..batches) |b| {
        const vp = vec_buf[b * n * n ..][0 .. n * n];
        const ep = val_buf[b * n ..][0..n];
        if (T == f32) {
            accel.@"ssyevd$NEWLAPACK"(&jobz, &uplo, &n_c, vp.ptr, &n_c, ep.ptr, work.ptr, &lwork, iwork.ptr, &liwork, &info);
        } else if (T == f64) {
            accel.@"dsyevd$NEWLAPACK"(&jobz, &uplo, &n_c, vp.ptr, &n_c, ep.ptr, work.ptr, &lwork, iwork.ptr, &liwork, &info);
        } else {
            accel.@"cheevd$NEWLAPACK"(&jobz, &uplo, &n_c, vp.ptr, &n_c, ep.ptr, work.ptr, &lwork, rwork.ptr, &lrwork, iwork.ptr, &liwork, &info);
            if (compute_vecs) {
                for (vp) |*el| el.im = -el.im;
            }
        }
        if (info != 0) return error.LapackFailed;
    }

    const vals = try newRowContiguousArray(R, val_buf, dims[0 .. nd - 1], r_dt);
    errdefer _ = mlx.mlx_array_free(vals);
    const vecs = if (compute_vecs) try newColMajorLast2Array(T, vec_buf, dims[0..nd], dt, s) else null;
    return .{ .vals = vals, .vecs = vecs };
}

fn validateEig(comptime prefix: []const u8, a: mlx_array, s: mlx_stream) bool {
    if (!checkCpuStream(prefix, s)) return false;
    const dt = mlx.mlx_array_dtype(a);
    if (!checkFloatOrComplex(prefix, dt)) return false;
    const nd = mlx.mlx_array_ndim(a);
    if (nd < 2) {
        _ = mlx.failErr(prefix ++ " Arrays must have >= 2 dimensions.");
        return false;
    }
    if (mlx.mlx_array_dim(a, @intCast(nd - 1)) != mlx.mlx_array_dim(a, @intCast(nd - 2))) {
        _ = mlx.failErr(prefix ++ " Only defined for square matrices.");
        return false;
    }
    return true;
}

pub fn mlx_linalg_eigvalsh(res: *mlx_array, a: mlx_array, UPLO: ?[*:0]const u8, s: mlx_stream) callconv(.c) c_int {
    if (!validateEig("[linalg::eigvalsh]", a, s)) return mlx.failOp("mlx_linalg_eigvalsh", "invalid argument", &.{a});
    const uplo_c: u8 = if (UPLO) |u| (if (u[0] != 0) u[0] else 'L') else 'L';
    const dt = mlx.mlx_array_dtype(a);
    const out = (switch (dt) {
        .float32 => eighTyped(f32, a, uplo_c, false, s),
        .float64 => eighTyped(f64, a, uplo_c, false, s),
        .complex64 => eighTyped(C64, a, uplo_c, false, s),
        else => unreachable,
    }) catch return mlx.failErr("[Eigh::eval_cpu] Eigenvalue decomposition failed.");
    _ = mlx.mlx_array_set(res, out.vals);
    _ = mlx.mlx_array_free(out.vals);
    return 0;
}

pub fn mlx_linalg_eigh(res_0: *mlx_array, res_1: *mlx_array, a: mlx_array, UPLO: ?[*:0]const u8, s: mlx_stream) callconv(.c) c_int {
    if (!validateEig("[linalg::eigh]", a, s)) return mlx.failOp("mlx_linalg_eigh", "invalid argument", &.{a});
    const uplo_c: u8 = if (UPLO) |u| (if (u[0] != 0) u[0] else 'L') else 'L';
    const dt = mlx.mlx_array_dtype(a);
    const out = (switch (dt) {
        .float32 => eighTyped(f32, a, uplo_c, true, s),
        .float64 => eighTyped(f64, a, uplo_c, true, s),
        .complex64 => eighTyped(C64, a, uplo_c, true, s),
        else => unreachable,
    }) catch return mlx.failErr("[Eigh::eval_cpu] Eigenvalue decomposition failed.");
    _ = mlx.mlx_array_set(res_0, out.vals);
    _ = mlx.mlx_array_set(res_1, out.vecs.?);
    _ = mlx.mlx_array_free(out.vals);
    _ = mlx.mlx_array_free(out.vecs.?);
    return 0;
}

// ---------------------------------------------------------------------------
// 8. Eig / Eigvals: mlx_linalg_eig, mlx_linalg_eigvals
// ---------------------------------------------------------------------------
fn eigTyped(comptime T: type, a: mlx_array, compute_vecs: bool, s: mlx_stream) !struct { vals: mlx_array, vecs: ?mlx_array } {
    const alloc = std.heap.c_allocator;
    var dims: [MAX_DIMS]c_int = @splat(0);
    const nd = shapeOf(a, &dims);
    const n: usize = @intCast(dims[nd - 1]);
    const batches = batchCount(dims[0 .. nd - 2]);

    if (n == 0) {
        const vals = try newRowContiguousArray(C64, &.{}, dims[0 .. nd - 1], .complex64);
        errdefer _ = mlx.mlx_array_free(vals);
        const vecs = if (compute_vecs) try newRowContiguousArray(C64, &.{}, dims[0..nd], .complex64) else null;
        return .{ .vals = vals, .vecs = vecs };
    }
    if (comptime builtin.os.tag != .macos) return error.UnsupportedPlatform;

    const a_buf = try readContiguousHost(T, a, s, alloc);
    defer alloc.free(a_buf);
    const val_buf = try alloc.alloc(C64, batches * n);
    defer alloc.free(val_buf);
    const vec_buf: []C64 = if (compute_vecs) try alloc.alloc(C64, batches * n * n) else &.{};
    defer if (compute_vecs) alloc.free(vec_buf);

    const jobl: u8 = if (compute_vecs) 'V' else 'N';
    const jobr: u8 = 'N';
    const n_c: c_int = @intCast(n);
    const n_vecs_l: c_int = if (compute_vecs) n_c else 1;
    const n_vecs_r: c_int = 1;
    var lwork_q: c_int = -1;
    var work_dim: T = if (T == C64) .{ .re = 0, .im = 0 } else 0;
    var rwork_dummy: f32 = 0;
    var info: c_int = 0;

    if (T == f32) {
        accel.@"sgeev$NEWLAPACK"(&jobl, &jobr, &n_c, null, &n_c, null, null, null, &n_vecs_l, null, &n_vecs_r, @ptrCast(&work_dim), &lwork_q, &info);
    } else if (T == f64) {
        accel.@"dgeev$NEWLAPACK"(&jobl, &jobr, &n_c, null, &n_c, null, null, null, &n_vecs_l, null, &n_vecs_r, @ptrCast(&work_dim), &lwork_q, &info);
    } else {
        accel.@"cgeev$NEWLAPACK"(&jobl, &jobr, &n_c, null, &n_c, null, null, &n_vecs_l, null, &n_vecs_r, @ptrCast(&work_dim), &lwork_q, @ptrCast(&rwork_dummy), &info);
    }
    const lwork_f: f64 = if (T == C64) @floatCast(work_dim.re) else @floatCast(work_dim);
    const lwork_usize: usize = @max(@as(usize, 1), @as(usize, @intFromFloat(lwork_f)));
    const lwork: c_int = @intCast(lwork_usize);
    const work = try alloc.alloc(T, lwork_usize);
    defer alloc.free(work);

    if (T == C64) {
        const rwork = try alloc.alloc(f32, 2 * n);
        defer alloc.free(rwork);
        for (0..batches) |b| {
            const ap = a_buf[b * n * n ..].ptr;
            const vp = val_buf[b * n ..].ptr;
            const vecp: ?[*]C64 = if (compute_vecs) vec_buf[b * n * n ..].ptr else null;
            accel.@"cgeev$NEWLAPACK"(&jobl, &jobr, &n_c, ap, &n_c, vp, vecp, &n_vecs_l, null, &n_vecs_r, work.ptr, &lwork, rwork.ptr, &info);
            if (info != 0) return error.LapackFailed;
        }
    } else {
        const eig_tmp = try alloc.alloc(T, 2 * n);
        defer alloc.free(eig_tmp);
        const vec_tmp: []T = if (compute_vecs) try alloc.alloc(T, 2 * n * n) else &.{};
        defer if (compute_vecs) alloc.free(vec_tmp);
        for (0..batches) |b| {
            const ap = a_buf[b * n * n ..].ptr;
            const wr = eig_tmp[0..n].ptr;
            const wi = eig_tmp[n .. 2 * n].ptr;
            const vl: ?[*]T = if (compute_vecs) vec_tmp.ptr else null;
            if (T == f32) {
                accel.@"sgeev$NEWLAPACK"(&jobl, &jobr, &n_c, ap, &n_c, wr, wi, vl, &n_vecs_l, null, &n_vecs_r, work.ptr, &lwork, &info);
            } else {
                accel.@"dgeev$NEWLAPACK"(&jobl, &jobr, &n_c, ap, &n_c, wr, wi, vl, &n_vecs_l, null, &n_vecs_r, work.ptr, &lwork, &info);
            }
            if (info != 0) return error.LapackFailed;
            const vp = val_buf[b * n ..][0..n];
            for (0..n) |i| {
                vp[i] = .{ .re = @floatCast(eig_tmp[i]), .im = @floatCast(eig_tmp[n + i]) };
            }
            if (compute_vecs) {
                const vo = vec_buf[b * n * n ..][0 .. n * n];
                var i: usize = 0;
                while (i < n) : (i += 1) {
                    if (vp[i].im != 0) {
                        for (0..n) |j| {
                            const re_v: f32 = @floatCast(vec_tmp[i * n + j]);
                            const im_v: f32 = @floatCast(vec_tmp[(i + 1) * n + j]);
                            vo[i * n + j] = .{ .re = re_v, .im = -im_v };
                            vo[(i + 1) * n + j] = .{ .re = re_v, .im = im_v };
                        }
                        i += 1;
                    } else {
                        for (0..n) |j| {
                            vo[i * n + j] = .{ .re = @floatCast(vec_tmp[i * n + j]), .im = 0.0 };
                        }
                    }
                }
            }
        }
    }

    const vals = try newRowContiguousArray(C64, val_buf, dims[0 .. nd - 1], .complex64);
    errdefer _ = mlx.mlx_array_free(vals);
    const vecs = if (compute_vecs) try newColMajorLast2Array(C64, vec_buf, dims[0..nd], .complex64, s) else null;
    return .{ .vals = vals, .vecs = vecs };
}

pub fn mlx_linalg_eigvals(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    if (!validateEig("[linalg::eigvals]", a, s)) return mlx.failOp("mlx_linalg_eigvals", "invalid argument", &.{a});
    const dt = mlx.mlx_array_dtype(a);
    const out = (switch (dt) {
        .float32 => eigTyped(f32, a, false, s),
        .float64 => eigTyped(f64, a, false, s),
        .complex64 => eigTyped(C64, a, false, s),
        else => unreachable,
    }) catch return mlx.failErr("[Eig::eval_cpu] Eigenvalue decomposition failed.");
    _ = mlx.mlx_array_set(res, out.vals);
    _ = mlx.mlx_array_free(out.vals);
    return 0;
}

pub fn mlx_linalg_eig(res_0: *mlx_array, res_1: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    if (!validateEig("[linalg::eig]", a, s)) return mlx.failOp("mlx_linalg_eig", "invalid argument", &.{a});
    const dt = mlx.mlx_array_dtype(a);
    const out = (switch (dt) {
        .float32 => eigTyped(f32, a, true, s),
        .float64 => eigTyped(f64, a, true, s),
        .complex64 => eigTyped(C64, a, true, s),
        else => unreachable,
    }) catch return mlx.failErr("[Eig::eval_cpu] Eigenvalue decomposition failed.");
    _ = mlx.mlx_array_set(res_0, out.vals);
    _ = mlx.mlx_array_set(res_1, out.vecs.?);
    _ = mlx.mlx_array_free(out.vals);
    _ = mlx.mlx_array_free(out.vecs.?);
    return 0;
}

// ---------------------------------------------------------------------------
// 9. Pinv: mlx_linalg_pinv
// ---------------------------------------------------------------------------
fn pinvTyped(comptime T: type, a: mlx_array, s: mlx_stream) !mlx_array {
    const alloc = std.heap.c_allocator;
    const dt: mlx_dtype = if (T == f32) .float32 else .float64;
    var dims: [MAX_DIMS]c_int = @splat(0);
    const nd = shapeOf(a, &dims);
    const m: usize = @intCast(dims[nd - 2]);
    const n: usize = @intCast(dims[nd - 1]);
    var out_dims = dims;
    std.mem.swap(c_int, &out_dims[nd - 2], &out_dims[nd - 1]);

    if (mlx.mlx_array_size(a) == 0) {
        const z = try alloc.alloc(T, batchCount(out_dims[0..nd]));
        defer alloc.free(z);
        @memset(z, 0);
        return newRowContiguousArray(T, z, out_dims[0..nd], dt);
    }

    const k: usize = @min(m, n);
    const batches = batchCount(dims[0 .. nd - 2]);
    const svd_out = try svdTyped(T, a, true, s);
    defer {
        _ = mlx.mlx_array_free(svd_out.u.?);
        _ = mlx.mlx_array_free(svd_out.s_arr);
        _ = mlx.mlx_array_free(svd_out.vt.?);
    }
    const u_buf = try readContiguousHost(T, svd_out.u.?, s, alloc);
    defer alloc.free(u_buf);
    const s_buf = try readContiguousHost(T, svd_out.s_arr, s, alloc);
    defer alloc.free(s_buf);
    const vt_buf = try readContiguousHost(T, svd_out.vt.?, s, alloc);
    defer alloc.free(vt_buf);

    const out_buf = try alloc.alloc(T, batches * n * m);
    defer alloc.free(out_buf);
    const v_scaled = try alloc.alloc(T, n * k);
    defer alloc.free(v_scaled);
    const ut_buf: []T = if (k < m) try alloc.alloc(T, k * m) else &.{};
    defer if (k < m) alloc.free(ut_buf);

    const eps: f64 = if (T == f32) @floatCast(std.math.floatEps(f32)) else std.math.floatEps(f64);
    const rcond: T = @floatCast(10.0 * @as(f64, @floatFromInt(@max(m, n))) * eps);

    for (0..batches) |b| {
        const u_mat = u_buf[b * m * m ..][0 .. m * m];
        const s_vec = s_buf[b * k ..][0..k];
        const vt_mat = vt_buf[b * n * n ..][0 .. n * n];

        var s_max: T = s_vec[0];
        for (s_vec[1..]) |v| {
            if (v > s_max) s_max = v;
        }
        const cutoff = rcond * s_max;

        // V = Vt[:k, :]^T (N x K), scaled by rS (1/S if S > cutoff else 0)
        for (0..n) |i| {
            for (0..k) |j| {
                const sv = s_vec[j];
                const rs: T = if (sv > cutoff) (@as(T, 1.0) / sv) else 0.0;
                v_scaled[i * k + j] = vt_mat[j * n + i] * rs;
            }
        }
        // Match Stock MLX mlx/linalg.cpp:426-444 + mlx/backend/cpu/matmul.cpp:83:
        // when k == m (square or wide), swapaxes(U, -1, -2) passes trans_b=true directly to
        // cblas_sgemm without copying U; when k < m (tall), Stock copies U[:, :k]^T row-major.
        if (k == m) {
            cblasGemmRowMajor(T, false, true, n, m, k, v_scaled, k, u_mat, m, out_buf[b * n * m ..][0 .. n * m], m);
        } else {
            // U^T = U[:, :k]^T (K x M)
            for (0..k) |i| {
                for (0..m) |j| {
                    ut_buf[i * m + j] = u_mat[j * m + i];
                }
            }
            cblasGemmRowMajor(T, false, false, n, m, k, v_scaled, k, ut_buf, m, out_buf[b * n * m ..][0 .. n * m], m);
        }
    }
    return newRowContiguousArray(T, out_buf, out_dims[0..nd], dt);
}

pub fn mlx_linalg_pinv(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    if (!checkCpuStream("[linalg::pinv]", s)) return mlx.failOp("mlx_linalg_pinv", "invalid argument", &.{a});
    const dt = mlx.mlx_array_dtype(a);
    if (!checkFloat("[linalg::pinv]", dt)) return mlx.failOp("mlx_linalg_pinv", "invalid argument", &.{a});
    if (mlx.mlx_array_ndim(a) < 2) return mlx.failErr("[linalg::pinv] Arrays must have >= 2 dimensions.");
    const out = (if (dt == .float32) pinvTyped(f32, a, s) else pinvTyped(f64, a, s)) catch
        return mlx.failErr("[linalg::pinv] failed.");
    _ = mlx.mlx_array_set(res, out);
    _ = mlx.mlx_array_free(out);
    return 0;
}

// ---------------------------------------------------------------------------
// 10. Solve & SolveTriangular: mlx_linalg_solve_triangular, mlx_linalg_solve
// ---------------------------------------------------------------------------
fn promoteFloatDType(a: mlx_dtype, b: mlx_dtype) ?mlx_dtype {
    if (a == .complex64 or b == .complex64) return null;
    if (a == .float64 or b == .float64) return .float64;
    if (a == .float32 or b == .float32) return .float32;
    return null;
}

fn validateSolve(comptime prefix: []const u8, a: mlx_array, b: mlx_array, s: mlx_stream) ?mlx_dtype {
    if (!checkCpuStream(prefix, s)) return null;
    const nd_a = mlx.mlx_array_ndim(a);
    const nd_b = mlx.mlx_array_ndim(b);
    if (nd_a < 2) {
        _ = mlx.failErr(prefix ++ " First input must have >= 2 dimensions.");
        return null;
    }
    if (nd_b < 1) {
        _ = mlx.failErr(prefix ++ " Second input must have >= 1 dimensions.");
        return null;
    }
    const n = mlx.mlx_array_dim(a, @intCast(nd_a - 1));
    if (n != mlx.mlx_array_dim(a, @intCast(nd_a - 2))) {
        _ = mlx.failErr(prefix ++ " First input must be a square matrix.");
        return null;
    }
    const b_row_dim = if (nd_b > 1) mlx.mlx_array_dim(b, @intCast(nd_b - 2)) else mlx.mlx_array_dim(b, @intCast(nd_b - 1));
    if (n != b_row_dim) {
        _ = mlx.failErr(prefix ++ " Last dimension of first input must match second to last dimension of second input.");
        return null;
    }
    const dt = promoteFloatDType(mlx.mlx_array_dtype(a), mlx.mlx_array_dtype(b)) orelse {
        _ = mlx.failErr(prefix ++ " Input arrays must promote to float32 or float64.");
        return null;
    };
    return dt;
}

fn castToHostFloat(comptime T: type, arr: mlx_array, s: mlx_stream, alloc: std.mem.Allocator) ![]T {
    const dt: mlx_dtype = if (T == f32) .float32 else .float64;
    if (mlx.mlx_array_dtype(arr) == dt) return readContiguousHost(T, arr, s, alloc);
    var casted = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(casted);
    if (mlx.mlx_astype(&casted, arr, dt, s) != 0) return error.CastFailed;
    return readContiguousHost(T, casted, s, alloc);
}

pub fn batchedMatmulHost(
    comptime T: type,
    a_buf: []const T,
    a_dims: []const c_int,
    b_buf: []const T,
    b_dims: []const c_int,
    alloc: std.mem.Allocator,
) !struct { data: []T, dims: [MAX_DIMS]c_int, nd: usize } {
    const b_is_1d = b_dims.len == 1;
    const m: usize = @intCast(a_dims[a_dims.len - 2]);
    const k: usize = @intCast(a_dims[a_dims.len - 1]);
    const n: usize = if (b_is_1d) 1 else @intCast(b_dims[b_dims.len - 1]);

    const a_batch = a_dims[0 .. a_dims.len - 2];
    const b_batch: []const c_int = if (b_is_1d) &.{} else b_dims[0 .. b_dims.len - 2];
    var out_batch: [MAX_DIMS]c_int = @splat(0);
    const out_batch_nd = try broadcastShapes(a_batch, b_batch, &out_batch);

    var out_dims: [MAX_DIMS]c_int = @splat(0);
    for (0..out_batch_nd) |i| out_dims[i] = out_batch[i];
    out_dims[out_batch_nd] = @intCast(m);
    const out_nd = if (b_is_1d) out_batch_nd + 1 else out_batch_nd + 2;
    if (!b_is_1d) out_dims[out_batch_nd + 1] = @intCast(n);

    const batches = batchCount(out_batch[0..out_batch_nd]);
    const out_buf = try alloc.alloc(T, batches * m * n);
    errdefer alloc.free(out_buf);

    for (0..batches) |bi| {
        const ai = batchIndexFromLinear(bi, out_batch[0..out_batch_nd], a_batch);
        const bi_in = batchIndexFromLinear(bi, out_batch[0..out_batch_nd], b_batch);
        cblasGemmRowMajor(
            T,
            false,
            false,
            m,
            n,
            k,
            a_buf[ai * m * k ..][0 .. m * k],
            k,
            b_buf[bi_in * k * n ..][0 .. k * n],
            n,
            out_buf[bi * m * n ..][0 .. m * n],
            n,
        );
    }
    return .{ .data = out_buf, .dims = out_dims, .nd = out_nd };
}

fn solveTriangularTyped(comptime A_T: type, comptime OutT: type, a: mlx_array, b: mlx_array, upper: bool, s: mlx_stream) !mlx_array {
    const alloc = std.heap.c_allocator;
    const out_dt: mlx_dtype = if (OutT == f32) .float32 else .float64;

    // Stock `linalg.cpp:747-755`: invert `a` in `a.dtype()` and promote only in the matmul with `b`.
    const a_inv = try invTyped(A_T, a, true, upper, s);
    defer _ = mlx.mlx_array_free(a_inv);

    var a_dims: [MAX_DIMS]c_int = @splat(0);
    const nd_a = shapeOf(a_inv, &a_dims);
    var b_dims: [MAX_DIMS]c_int = @splat(0);
    const nd_b = shapeOf(b, &b_dims);

    const a_inv_raw = try readContiguousHost(A_T, a_inv, s, alloc);
    defer alloc.free(a_inv_raw);

    var a_inv_promoted: ?[]OutT = null;
    defer if (a_inv_promoted) |buf| alloc.free(buf);
    const a_inv_buf: []const OutT = if (A_T == OutT) a_inv_raw else blk: {
        const wide = try alloc.alloc(OutT, a_inv_raw.len);
        a_inv_promoted = wide;
        for (a_inv_raw, 0..) |v, i| wide[i] = @floatCast(v);
        break :blk wide;
    };

    const b_buf = try castToHostFloat(OutT, b, s, alloc);
    defer alloc.free(b_buf);

    const prod = try batchedMatmulHost(OutT, a_inv_buf, a_dims[0..nd_a], b_buf, b_dims[0..nd_b], alloc);
    defer alloc.free(prod.data);
    return newRowContiguousArray(OutT, prod.data, prod.dims[0..prod.nd], out_dt);
}

pub fn mlx_linalg_solve_triangular(res: *mlx_array, a: mlx_array, b: mlx_array, upper: bool, s: mlx_stream) callconv(.c) c_int {
    const out_dt = validateSolve("[linalg::solve_triangular]", a, b, s) orelse return mlx.failOp("mlx_linalg_solve_triangular", "invalid argument", &.{ a, b });
    const a_dt = mlx.mlx_array_dtype(a);
    if (!checkFloat("[linalg::inv]", a_dt)) return mlx.failOp("mlx_linalg_solve_triangular", "invalid argument", &.{ a, b });
    const out = (if (a_dt == .float32 and out_dt == .float32)
        solveTriangularTyped(f32, f32, a, b, upper, s)
    else if (a_dt == .float32 and out_dt == .float64)
        solveTriangularTyped(f32, f64, a, b, upper, s)
    else
        solveTriangularTyped(f64, f64, a, b, upper, s)) catch
        return mlx.failErr("[linalg::solve_triangular] failed.");
    _ = mlx.mlx_array_set(res, out);
    _ = mlx.mlx_array_free(out);
    return 0;
}

fn solveTyped(comptime A_T: type, comptime OutT: type, a: mlx_array, b: mlx_array, s: mlx_stream) !mlx_array {
    const alloc = std.heap.c_allocator;
    const out_dt: mlx_dtype = if (OutT == f32) .float32 else .float64;

    // Stock `linalg.cpp:721-745`: LU-factor `a` in `a.dtype()` and promote only in the triangular solves.
    const lu_out = try luTyped(A_T, a, s);
    defer {
        _ = mlx.mlx_array_free(lu_out.p);
        _ = mlx.mlx_array_free(lu_out.l);
        _ = mlx.mlx_array_free(lu_out.u);
    }

    var a_dims: [MAX_DIMS]c_int = @splat(0);
    const nd_a = shapeOf(a, &a_dims);
    var b_dims: [MAX_DIMS]c_int = @splat(0);
    const nd_b = shapeOf(b, &b_dims);
    const n: usize = @intCast(a_dims[nd_a - 1]);
    const b_is_1d = nd_b == 1;
    const nrhs: usize = if (b_is_1d) 1 else @intCast(b_dims[nd_b - 1]);

    const p_buf = try readContiguousHost(u32, lu_out.p, s, alloc);
    defer alloc.free(p_buf);
    const b_buf = try castToHostFloat(OutT, b, s, alloc);
    defer alloc.free(b_buf);

    // perm = argsort(row_pivots), then pb = take_along_axis(b, perm, take_axis)
    const a_batch = a_dims[0 .. nd_a - 2];
    const b_batch: []const c_int = if (b_is_1d) &.{} else b_dims[0 .. nd_b - 2];
    var out_batch: [MAX_DIMS]c_int = @splat(0);
    const out_batch_nd = try broadcastShapes(a_batch, b_batch, &out_batch);
    const batches = batchCount(out_batch[0..out_batch_nd]);

    var pb_dims: [MAX_DIMS]c_int = @splat(0);
    for (0..out_batch_nd) |i| pb_dims[i] = out_batch[i];
    pb_dims[out_batch_nd] = @intCast(n);
    const pb_nd = if (b_is_1d) out_batch_nd + 1 else out_batch_nd + 2;
    if (!b_is_1d) pb_dims[out_batch_nd + 1] = @intCast(nrhs);

    const pb_buf = try alloc.alloc(OutT, batches * n * nrhs);
    defer alloc.free(pb_buf);
    const inv_perm = try alloc.alloc(usize, n);
    defer alloc.free(inv_perm);

    for (0..batches) |bi| {
        const ai = batchIndexFromLinear(bi, out_batch[0..out_batch_nd], a_batch);
        const bi_in = batchIndexFromLinear(bi, out_batch[0..out_batch_nd], b_batch);
        const rp = p_buf[ai * n ..][0..n];
        for (0..n) |i| inv_perm[rp[i]] = i;
        const b_mat = b_buf[bi_in * n * nrhs ..][0 .. n * nrhs];
        const pb_mat = pb_buf[bi * n * nrhs ..][0 .. n * nrhs];
        for (0..n) |row| {
            const src_row = inv_perm[row];
            @memcpy(pb_mat[row * nrhs ..][0..nrhs], b_mat[src_row * nrhs ..][0..nrhs]);
        }
    }

    const pb_arr = try newRowContiguousArray(OutT, pb_buf, pb_dims[0..pb_nd], out_dt);
    defer _ = mlx.mlx_array_free(pb_arr);
    const y_arr = try solveTriangularTyped(A_T, OutT, lu_out.l, pb_arr, false, s);
    defer _ = mlx.mlx_array_free(y_arr);
    return solveTriangularTyped(A_T, OutT, lu_out.u, y_arr, true, s);
}

pub fn mlx_linalg_solve(res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const out_dt = validateSolve("[linalg::solve]", a, b, s) orelse return mlx.failOp("mlx_linalg_solve", "invalid argument", &.{ a, b });
    const a_dt = mlx.mlx_array_dtype(a);
    if (!checkFloat("[linalg::lu]", a_dt)) return mlx.failOp("mlx_linalg_solve", "invalid argument", &.{ a, b });
    // Stock (linalg.cpp:726-732) gathers b's rows with take_along_axis(b, perm, axis), where perm
    // has a's shape without the last axis, plus a trailing axis when b.ndim >= 2; take_along_axis
    // requires the two ranks to match (ops.cpp:4027-4031).
    const nd_a = mlx.mlx_array_ndim(a);
    const nd_b = mlx.mlx_array_ndim(b);
    const perm_nd = nd_a - 1 + @as(usize, @intFromBool(nd_b >= 2));
    if (perm_nd != nd_b) return mlx.failErrFmt("[take_along_axis] Indices of dimension {d} does not match array of dimension {d}.", .{ perm_nd, nd_b });
    const out = (if (a_dt == .float32 and out_dt == .float32)
        solveTyped(f32, f32, a, b, s)
    else if (a_dt == .float32 and out_dt == .float64)
        solveTyped(f32, f64, a, b, s)
    else
        solveTyped(f64, f64, a, b, s)) catch
        return mlx.failErr("[linalg::solve] failed.");
    _ = mlx.mlx_array_set(res, out);
    _ = mlx.mlx_array_free(out);
    return 0;
}

// ---------------------------------------------------------------------------
// 11. Det & Slogdet: mlx_linalg_det, mlx_linalg_slogdet
// ---------------------------------------------------------------------------
fn validateDet(comptime prefix: []const u8, a: mlx_array, s: mlx_stream) bool {
    if (!checkCpuStream(prefix, s)) return false;
    if (mlx.mlx_array_dtype(a) == .complex64) {
        _ = mlx.failErr(prefix ++ " Complex inputs are not supported.");
        return false;
    }
    const nd = mlx.mlx_array_ndim(a);
    if (nd < 2) {
        _ = mlx.failErr(prefix ++ " Arrays must have >= 2 dimensions.");
        return false;
    }
    if (mlx.mlx_array_dim(a, @intCast(nd - 1)) != mlx.mlx_array_dim(a, @intCast(nd - 2))) {
        _ = mlx.failErr(prefix ++ " Only defined for square matrices.");
        return false;
    }
    return true;
}

fn cLog(comptime T: type, x: T) T {
    if (std.math.isNan(x)) return x;
    return if (T == f32) host_libm.logF32(x) else host_libm.logF64(x);
}

fn cExp(comptime T: type, x: T) T {
    return if (T == f32) host_libm.expF32(x) else host_libm.expF64(x);
}

pub fn cpuExpF64(x: f64) f64 {
    return host_libm.expF64(x);
}

pub fn cpuSinF64(x: f64) f64 {
    return host_libm.sinF64(x);
}

pub fn cpuCosF64(x: f64) f64 {
    return host_libm.cosF64(x);
}

pub fn cpuErfF64(x: f64) f64 {
    return host_libm.erfF64(x);
}

pub fn cpuLogF64(x: f64) f64 {
    return host_libm.logF64(x);
}

pub fn cpuLog1pF64(x: f64) f64 {
    return host_libm.log1pF64(x);
}

/// Stock MLX `detail::LogAddExp` (`mlx/backend/cpu/binary_ops.h:72-80`) scalar (`Simd<double, 1>`).
pub fn cpuLogAddExpF64(a: f64, b: f64) f64 {
    @setFloatMode(.strict);
    const maxval = if (std.math.isNan(a)) a else if (a > b) a else b;
    const minval = if (std.math.isNan(a)) a else if (a < b) a else b;
    if (minval == -std.math.inf(f64) or maxval == std.math.inf(f64)) return maxval;
    return maxval + host_libm.log1pF64(host_libm.expF64(minval - maxval));
}

pub const CpuF64UnarySimdOp = enum {
    arccos,
    arccosh,
    arcsin,
    arcsinh,
    arctan,
    arctanh,
    cosh,
    expm1,
    log,
    log2,
    log10,
    log1p,
    sinh,
    tan,
    tanh,
};

inline fn evalSimdD2Op(comptime op: CpuF64UnarySimdOp, v: @Vector(2, f64)) @Vector(2, f64) {
    return switch (op) {
        .arccos => host_libm.simdAcosD2(v),
        .arccosh => host_libm.simdAcoshD2(v),
        .arcsin => host_libm.simdAsinD2(v),
        .arcsinh => host_libm.simdAsinhD2(v),
        .arctan => host_libm.simdAtanD2(v),
        .arctanh => host_libm.simdAtanhD2(v),
        .cosh => host_libm.simdCoshD2(v),
        .expm1 => host_libm.simdExpm1D2(v),
        .log => host_libm.simdLogD2(v),
        .log2 => host_libm.simdLog2D2(v),
        .log10 => host_libm.simdLog10D2(v),
        .log1p => host_libm.simdLog1pD2(v),
        .sinh => host_libm.simdSinhD2(v),
        .tan => host_libm.simdTanD2(v),
        .tanh => host_libm.simdTanhD2(v),
    };
}

pub inline fn evalScalarSimdOpF64(comptime op: CpuF64UnarySimdOp, v: f64) f64 {
    return switch (op) {
        .arccos => host_libm.acosF64(v),
        .arccosh => host_libm.acoshF64(v),
        .arcsin => host_libm.asinF64(v),
        .arcsinh => host_libm.asinhF64(v),
        .arctan => host_libm.atanF64(v),
        .arctanh => host_libm.atanhF64(v),
        .cosh => host_libm.coshF64(v),
        .expm1 => host_libm.expm1F64(v),
        .log => host_libm.logF64(v),
        .log2 => host_libm.log2F64(v),
        .log10 => host_libm.log10F64(v),
        .log1p => host_libm.log1pF64(v),
        .sinh => host_libm.sinhF64(v),
        .tan => host_libm.tanF64(v),
        .tanh => host_libm.tanhF64(v),
    };
}

/// Apply Stock MLX CPU `Simd<double, 4>` (two `_simd_*_d2` calls per 4-wide chunk + scalar libm
/// tail) on contiguous `src` into `dst`, matching `mlx/backend/cpu/simd/accelerate_simd.h` 0-ULP.
pub fn cpuUnarySimdF64Slice(comptime op: CpuF64UnarySimdOp, dst: []f64, src: []const f64) void {
    var i: usize = 0;
    if (comptime builtin.os.tag == .macos) {
        while (i + 4 <= src.len) : (i += 4) {
            const r0 = evalSimdD2Op(op, .{ src[i], src[i + 1] });
            const r1 = evalSimdD2Op(op, .{ src[i + 2], src[i + 3] });
            dst[i] = r0[0];
            dst[i + 1] = r0[1];
            dst[i + 2] = r1[0];
            dst[i + 3] = r1[1];
        }
    }
    while (i < src.len) : (i += 1) dst[i] = evalScalarSimdOpF64(op, src[i]);
}

inline fn erfinvJuffaPoly(a: f32, t: f32) f64 {
    @setFloatMode(.strict);
    const p: f32 = if (@abs(t) > 6.125) blk_l: {
        var v: f32 = 3.03697567e-10;
        v = @mulAdd(f32, v, t, 2.93243101e-8);
        v = @mulAdd(f32, v, t, 1.22150334e-6);
        v = @mulAdd(f32, v, t, 2.84108955e-5);
        v = @mulAdd(f32, v, t, 3.93552968e-4);
        v = @mulAdd(f32, v, t, 3.02698812e-3);
        v = @mulAdd(f32, v, t, 4.83185798e-3);
        v = @mulAdd(f32, v, t, -2.64646143e-1);
        break :blk_l @mulAdd(f32, v, t, 8.40016484e-1);
    } else blk_r: {
        var v: f32 = 5.43877832e-9;
        v = @mulAdd(f32, v, t, 1.43285448e-7);
        v = @mulAdd(f32, v, t, 1.22774793e-6);
        v = @mulAdd(f32, v, t, 1.12963626e-7);
        v = @mulAdd(f32, v, t, -5.61530760e-5);
        v = @mulAdd(f32, v, t, -1.47697632e-4);
        v = @mulAdd(f32, v, t, 2.31468678e-3);
        v = @mulAdd(f32, v, t, 1.15392581e-2);
        v = @mulAdd(f32, v, t, -2.32015476e-1);
        break :blk_r @mulAdd(f32, v, t, 8.86226892e-1);
    };
    return @floatCast(p * a);
}

/// Scalar Stock MLX CPU `erfinv` for strided/non-contiguous `float64` inputs (uses scalar `logf`).
pub fn cpuErfinvF64Scalar(x: f64) f64 {
    @setFloatMode(.strict);
    const a: f32 = @floatCast(x);
    const u: f32 = @mulAdd(f32, a, 0.0 - a, 1.0);
    return erfinvJuffaPoly(a, cLog(f32, u));
}

/// Exact Stock MLX CPU `erfinv` for contiguous `float64`: Norbert Juffa float32 FMA polynomial
/// using 4-wide Apple libSystem `_simd_log_f4` chunks and scalar `cLog` tail, matching Stock 0-ULP.
pub fn cpuErfinvF64Slice(dst: []f64, src: []const f64) void {
    @setFloatMode(.strict);
    var i: usize = 0;
    if (comptime builtin.os.tag == .macos) {
        while (i + 4 <= src.len) : (i += 4) {
            const a0: f32 = @floatCast(src[i]);
            const a1: f32 = @floatCast(src[i + 1]);
            const a2: f32 = @floatCast(src[i + 2]);
            const a3: f32 = @floatCast(src[i + 3]);
            const u: @Vector(4, f32) = .{
                @mulAdd(f32, a0, 0.0 - a0, 1.0),
                @mulAdd(f32, a1, 0.0 - a1, 1.0),
                @mulAdd(f32, a2, 0.0 - a2, 1.0),
                @mulAdd(f32, a3, 0.0 - a3, 1.0),
            };
            const t = host_libm.simdLogF4(u);
            dst[i] = erfinvJuffaPoly(a0, if (std.math.isNan(t[0])) std.math.nan(f32) else t[0]);
            dst[i + 1] = erfinvJuffaPoly(a1, if (std.math.isNan(t[1])) std.math.nan(f32) else t[1]);
            dst[i + 2] = erfinvJuffaPoly(a2, if (std.math.isNan(t[2])) std.math.nan(f32) else t[2]);
            dst[i + 3] = erfinvJuffaPoly(a3, if (std.math.isNan(t[3])) std.math.nan(f32) else t[3]);
        }
    }
    while (i < src.len) : (i += 1) {
        dst[i] = cpuErfinvF64Scalar(src[i]);
    }
}

/// Exact Stock MLX CPU `astype(erfinv(src_f32), float64)`: Norbert Juffa float32 FMA polynomial
/// using 8-wide Apple libSystem `_simd_log_f4` chunks (`max_size<float> == 8`) and scalar `logf`
/// tail, matching Stock `random::normal` CPU 0-ULP without touching Metal GPU `erfinv`.
pub fn cpuErfinvF32ToF64Slice(dst: []f64, src: []const f32) void {
    @setFloatMode(.strict);
    var i: usize = 0;
    if (comptime builtin.os.tag == .macos) {
        while (i + 8 <= src.len) : (i += 8) {
            inline for (0..2) |half| {
                const base = i + half * 4;
                const a0 = src[base];
                const a1 = src[base + 1];
                const a2 = src[base + 2];
                const a3 = src[base + 3];
                const u: @Vector(4, f32) = .{
                    @mulAdd(f32, a0, 0.0 - a0, 1.0),
                    @mulAdd(f32, a1, 0.0 - a1, 1.0),
                    @mulAdd(f32, a2, 0.0 - a2, 1.0),
                    @mulAdd(f32, a3, 0.0 - a3, 1.0),
                };
                const t = host_libm.simdLogF4(u);
                dst[base] = erfinvJuffaPoly(a0, if (std.math.isNan(t[0])) std.math.nan(f32) else t[0]);
                dst[base + 1] = erfinvJuffaPoly(a1, if (std.math.isNan(t[1])) std.math.nan(f32) else t[1]);
                dst[base + 2] = erfinvJuffaPoly(a2, if (std.math.isNan(t[2])) std.math.nan(f32) else t[2]);
                dst[base + 3] = erfinvJuffaPoly(a3, if (std.math.isNan(t[3])) std.math.nan(f32) else t[3]);
            }
        }
    }
    while (i < src.len) : (i += 1) {
        const a = src[i];
        const u: f32 = @mulAdd(f32, a, 0.0 - a, 1.0);
        dst[i] = erfinvJuffaPoly(a, cLog(f32, u));
    }
}

/// Apply Stock MLX CPU `simd::log` (`max_size<float>=8` via two `_simd_log_f4`,
/// `max_size<double>=4` via two `_simd_log_d2`, scalar `logf`/`log` tail) on `src` into `dst`.
pub fn cpuLogSlice(comptime T: type, dst: []T, src: []const T) void {
    var i: usize = 0;
    if (comptime builtin.os.tag == .macos) {
        if (T == f32) {
            while (i + 8 <= src.len) : (i += 8) {
                const v0: @Vector(4, f32) = .{ src[i], src[i + 1], src[i + 2], src[i + 3] };
                const v1: @Vector(4, f32) = .{ src[i + 4], src[i + 5], src[i + 6], src[i + 7] };
                const r0 = host_libm.simdLogF4(v0);
                const r1 = host_libm.simdLogF4(v1);
                dst[i] = r0[0];
                dst[i + 1] = r0[1];
                dst[i + 2] = r0[2];
                dst[i + 3] = r0[3];
                dst[i + 4] = r1[0];
                dst[i + 5] = r1[1];
                dst[i + 6] = r1[2];
                dst[i + 7] = r1[3];
            }
        } else if (T == f64) {
            while (i + 4 <= src.len) : (i += 4) {
                const v0: @Vector(2, f64) = .{ src[i], src[i + 1] };
                const v1: @Vector(2, f64) = .{ src[i + 2], src[i + 3] };
                const r0 = host_libm.simdLogD2(v0);
                const r1 = host_libm.simdLogD2(v1);
                dst[i] = r0[0];
                dst[i + 1] = r0[1];
                dst[i + 2] = r1[0];
                dst[i + 3] = r1[1];
            }
        }
    }
    while (i < src.len) : (i += 1) dst[i] = cLog(T, src[i]);
}

/// Exact Stock MLX CPU `simd::exp<float>` (`mlx/backend/cpu/simd/math.h:51-76`):
/// Cody-Waite range reduction with `1.442695f + 1.925963e-8f`, 6-term Horner FMA polynomial,
/// and `2**ipart` via `ipart + 12582912.0f` integer bit-shift.
pub fn cpuExpF32Scalar(x_init: f32) f32 {
    @setFloatMode(.strict);
    const ipart: f32 = @floor(x_init * 1.442695 + 0.5);
    var fpart: f32 = @mulAdd(f32, x_init, 1.442695, -ipart);
    fpart = @mulAdd(f32, x_init, 1.925963e-8, fpart);
    var x: f32 = 1.535336188319500e-4;
    x = @mulAdd(f32, x, fpart, 1.339887440266574e-3);
    x = @mulAdd(f32, x, fpart, 9.618437357674640e-3);
    x = @mulAdd(f32, x, fpart, 5.550332471162809e-2);
    x = @mulAdd(f32, x, fpart, 2.402264791363012e-1);
    x = @mulAdd(f32, x, fpart, 6.931472028550421e-1);
    x = @mulAdd(f32, x, fpart, 1.000000000000000);
    const ibits: u32 = @bitCast(ipart + 12582912.0);
    const bias: u32 = @as(u32, 127) -% 0x4B400000;
    const epart: u32 = (ibits +% bias) << 23;
    const efloat: f32 = @bitCast(epart);
    var result: f32 = if (std.math.isNan(x_init)) x_init else efloat * x;
    if (x_init > 88.0) result = std.math.inf(f32);
    if (x_init < -88.0) result = 0.0;
    return result;
}

/// Match Stock MLX CPU `simd::sum` reduction order (`max_size<float>=8`, `max_size<double>=4`,
/// ARM64 NEON `simd::reduce_add` pairwise lane fold + scalar left-to-right tail).
fn cpuSumReduce(comptime T: type, vals: []const T) T {
    @setFloatMode(.strict);
    if (T == f32) {
        var i: usize = 0;
        var acc: T = 0.0;
        if (vals.len >= 8) {
            var v: @Vector(8, f32) = @splat(0.0);
            while (i + 8 <= vals.len) : (i += 8) {
                const chunk: @Vector(8, f32) = vals[i..][0..8].*;
                v = v + chunk;
            }
            const lo: @Vector(4, f32) = .{ v[0], v[1], v[2], v[3] };
            const hi: @Vector(4, f32) = .{ v[4], v[5], v[6], v[7] };
            const s4 = lo + hi;
            acc = (s4[0] + s4[2]) + (s4[1] + s4[3]);
        }
        while (i < vals.len) : (i += 1) acc = acc + vals[i];
        return acc;
    } else {
        var i: usize = 0;
        var acc: T = 0.0;
        if (vals.len >= 4) {
            var v: @Vector(4, f64) = @splat(0.0);
            while (i + 4 <= vals.len) : (i += 4) {
                const chunk: @Vector(4, f64) = vals[i..][0..4].*;
                v = v + chunk;
            }
            // ARM64 `simd::reduce_add(simd_double4)`: `vaddq_f64([0,1], [2,3])` then `vaddvq_f64`.
            acc = (v[0] + v[2]) + (v[1] + v[3]);
        }
        while (i < vals.len) : (i += 1) acc = acc + vals[i];
        return acc;
    }
}

/// Exact port of `mlx/backend/cpu/simd/math.h:213` (`erfinv<float>`) using CPU `simd::log` + FMA.
pub fn cpuErfinvF32(dst: []f32, src: []const f32) void {
    @setFloatMode(.strict);
    var i: usize = 0;
    while (i < src.len) {
        const rem = src.len - i;
        const n_chunk = @min(rem, 8);
        var t_arr: [8]f32 = @splat(1.0);
        for (0..n_chunk) |k| {
            const a = src[i + k];
            t_arr[k] = @mulAdd(f32, a, -a, 1.0);
        }
        var log_arr: [8]f32 = undefined;
        cpuLogSlice(f32, log_arr[0..n_chunk], t_arr[0..n_chunk]);
        for (0..n_chunk) |k| {
            const a = src[i + k];
            const t = log_arr[k];
            const p = if (@abs(t) > 6.125) blk: {
                var q: f32 = 3.03697567e-10;
                q = @mulAdd(f32, q, t, 2.93243101e-8);
                q = @mulAdd(f32, q, t, 1.22150334e-6);
                q = @mulAdd(f32, q, t, 2.84108955e-5);
                q = @mulAdd(f32, q, t, 3.93552968e-4);
                q = @mulAdd(f32, q, t, 3.02698812e-3);
                q = @mulAdd(f32, q, t, 4.83185798e-3);
                q = @mulAdd(f32, q, t, -2.64646143e-1);
                break :blk @mulAdd(f32, q, t, 8.40016484e-1);
            } else blk: {
                var q: f32 = 5.43877832e-9;
                q = @mulAdd(f32, q, t, 1.43285448e-7);
                q = @mulAdd(f32, q, t, 1.22774793e-6);
                q = @mulAdd(f32, q, t, 1.12963626e-7);
                q = @mulAdd(f32, q, t, -5.61530760e-5);
                q = @mulAdd(f32, q, t, -1.47697632e-4);
                q = @mulAdd(f32, q, t, 2.31468678e-3);
                q = @mulAdd(f32, q, t, 1.15392581e-2);
                q = @mulAdd(f32, q, t, -2.32015476e-1);
                break :blk @mulAdd(f32, q, t, 8.86226892e-1);
            };
            dst[i + k] = a * p;
        }
        i += n_chunk;
    }
}

fn detSmallTyped(comptime T: type, src: []const T, n: usize, batches: usize, out: []T) void {
    @setFloatMode(.strict);
    if (n == 0) {
        @memset(out, 1.0);
        return;
    }
    for (0..batches) |b| {
        const m = src[b * n * n ..][0 .. n * n];
        if (n == 1) {
            out[b] = m[0];
        } else if (n == 2) {
            out[b] = m[0] * m[3] - m[1] * m[2];
        } else {
            // Exact Stock MLX order: a00*(a11*a22 - a12*a21) - a01*(a10*a22 - a12*a20) + a02*(a10*a21 - a11*a20)
            const t0 = m[0] * (m[4] * m[8] - m[5] * m[7]);
            const t1 = m[1] * (m[3] * m[8] - m[5] * m[6]);
            const t2 = m[2] * (m[3] * m[7] - m[4] * m[6]);
            out[b] = (t0 - t1) + t2;
        }
    }
}

fn slogdetTyped(comptime T: type, a: mlx_array, s: mlx_stream) !struct { sign: mlx_array, logabsdet: mlx_array } {
    const alloc = std.heap.c_allocator;
    const dt: mlx_dtype = if (T == f32) .float32 else .float64;
    var dims: [MAX_DIMS]c_int = @splat(0);
    const nd = shapeOf(a, &dims);
    const n: usize = @intCast(dims[nd - 1]);
    const batches = batchCount(dims[0 .. nd - 2]);

    const sign_buf = try alloc.alloc(T, batches);
    defer alloc.free(sign_buf);
    const log_buf = try alloc.alloc(T, batches);
    defer alloc.free(log_buf);

    if (n <= 3) {
        const src = if (n > 0) try readContiguousHost(T, a, s, alloc) else &.{};
        defer if (n > 0) alloc.free(src);
        const raw_buf = try alloc.alloc(T, batches);
        defer alloc.free(raw_buf);
        detSmallTyped(T, src, n, batches, raw_buf);
        for (0..batches) |b| {
            const v = raw_buf[b];
            // Match Stock MLX `linalg.cpp:811` (`sign(raw)` -> `cpu/unary_ops.h:98`): NaN yields 0.
            sign_buf[b] = if (v > 0) 1.0 else if (v < 0) -1.0 else 0.0;
            log_buf[b] = cLog(T, @abs(v));
        }
    } else {
        const raw = try luRawTyped(T, a, s, alloc);
        defer alloc.free(raw.lu_col);
        defer alloc.free(raw.pivots);
        defer alloc.free(raw.row_pivots);

        const abs_diag = try alloc.alloc(T, n);
        defer alloc.free(abs_diag);
        const log_diag = try alloc.alloc(T, n);
        defer alloc.free(log_diag);
        for (0..batches) |b| {
            const lu_mat = raw.lu_col[b * n * n ..][0 .. n * n];
            const pv = raw.pivots[b * n ..][0..n];
            var parity: usize = 0;
            var num_neg: usize = 0;
            var is_zero = false;
            for (0..n) |i| {
                if (pv[i] != i) parity += 1;
                const d = lu_mat[i * n + i];
                if (d < 0.0) num_neg += 1;
                if (d == 0.0) is_zero = true;
                abs_diag[i] = @abs(d);
            }
            if (is_zero) {
                sign_buf[b] = 0.0;
                log_buf[b] = -std.math.inf(T);
            } else {
                cpuLogSlice(T, log_diag, abs_diag);
                sign_buf[b] = if ((parity + num_neg) % 2 == 0) 1.0 else -1.0;
                log_buf[b] = cpuSumReduce(T, log_diag);
            }
        }
    }

    const s_arr = try newRowContiguousArray(T, sign_buf, dims[0 .. nd - 2], dt);
    errdefer _ = mlx.mlx_array_free(s_arr);
    const l_arr = try newRowContiguousArray(T, log_buf, dims[0 .. nd - 2], dt);
    return .{ .sign = s_arr, .logabsdet = l_arr };
}

fn detSmallDevice(a: mlx_array, s: mlx_stream) !mlx_array {
    var dims: [MAX_DIMS]c_int = @splat(0);
    const nd = shapeOf(a, &dims);
    const n = dims[nd - 1];
    const dt = mlx.mlx_array_dtype(a);
    if (n == 0) {
        const one = mlx.mlx_array_new_float(1.0);
        defer _ = mlx.mlx_array_free(one);
        var one_dt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(one_dt);
        if (mlx.mlx_astype(&one_dt, one, dt, s) != 0) return error.OpFailed;
        var out = mlx.mlx_array_new();
        if (mlx.mlx_broadcast_to(&out, one_dt, if (nd > 2) &dims else null, nd - 2, s) != 0) return error.OpFailed;
        return out;
    }
    const elem = struct {
        fn get(arr: mlx_array, d: []const c_int, i: c_int, j: c_int, st: mlx_stream) !mlx_array {
            var starts: [MAX_DIMS]c_int = @splat(0);
            var stops: [MAX_DIMS]c_int = @splat(0);
            var strides: [MAX_DIMS]c_int = @splat(1);
            @memcpy(stops[0..d.len], d);
            starts[d.len - 2] = i;
            stops[d.len - 2] = i + 1;
            starts[d.len - 1] = j;
            stops[d.len - 1] = j + 1;
            var sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sl);
            if (mlx.mlx_slice(&sl, arr, &starts, d.len, &stops, d.len, &strides, d.len, st) != 0) return error.OpFailed;
            var sq1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sq1);
            if (mlx.mlx_squeeze_axis(&sq1, sl, -1, st) != 0) return error.OpFailed;
            var sq2 = mlx.mlx_array_new();
            if (mlx.mlx_squeeze_axis(&sq2, sq1, -1, st) != 0) return error.OpFailed;
            return sq2;
        }
    }.get;
    if (n == 1) return elem(a, dims[0..nd], 0, 0, s);
    if (n == 2) {
        const a00 = try elem(a, dims[0..nd], 0, 0, s);
        defer _ = mlx.mlx_array_free(a00);
        const a01 = try elem(a, dims[0..nd], 0, 1, s);
        defer _ = mlx.mlx_array_free(a01);
        const a10 = try elem(a, dims[0..nd], 1, 0, s);
        defer _ = mlx.mlx_array_free(a10);
        const a11 = try elem(a, dims[0..nd], 1, 1, s);
        defer _ = mlx.mlx_array_free(a11);
        var p0 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(p0);
        var p1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(p1);
        if (mlx.mlx_multiply(&p0, a00, a11, s) != 0) return error.OpFailed;
        if (mlx.mlx_multiply(&p1, a01, a10, s) != 0) return error.OpFailed;
        var out = mlx.mlx_array_new();
        if (mlx.mlx_subtract(&out, p0, p1, s) != 0) return error.OpFailed;
        return out;
    }
    // n == 3
    const a00 = try elem(a, dims[0..nd], 0, 0, s);
    defer _ = mlx.mlx_array_free(a00);
    const a01 = try elem(a, dims[0..nd], 0, 1, s);
    defer _ = mlx.mlx_array_free(a01);
    const a02 = try elem(a, dims[0..nd], 0, 2, s);
    defer _ = mlx.mlx_array_free(a02);
    const a10 = try elem(a, dims[0..nd], 1, 0, s);
    defer _ = mlx.mlx_array_free(a10);
    const a11 = try elem(a, dims[0..nd], 1, 1, s);
    defer _ = mlx.mlx_array_free(a11);
    const a12 = try elem(a, dims[0..nd], 1, 2, s);
    defer _ = mlx.mlx_array_free(a12);
    const a20 = try elem(a, dims[0..nd], 2, 0, s);
    defer _ = mlx.mlx_array_free(a20);
    const a21 = try elem(a, dims[0..nd], 2, 1, s);
    defer _ = mlx.mlx_array_free(a21);
    const a22 = try elem(a, dims[0..nd], 2, 2, s);
    defer _ = mlx.mlx_array_free(a22);

    var m0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(m0);
    var m1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(m1);
    var d0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(d0);
    var t0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(t0);
    if (mlx.mlx_multiply(&m0, a11, a22, s) != 0 or mlx.mlx_multiply(&m1, a12, a21, s) != 0 or mlx.mlx_subtract(&d0, m0, m1, s) != 0 or mlx.mlx_multiply(&t0, a00, d0, s) != 0) return error.OpFailed;

    var m2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(m2);
    var m3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(m3);
    var d1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(d1);
    var t1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(t1);
    if (mlx.mlx_multiply(&m2, a10, a22, s) != 0 or mlx.mlx_multiply(&m3, a12, a20, s) != 0 or mlx.mlx_subtract(&d1, m2, m3, s) != 0 or mlx.mlx_multiply(&t1, a01, d1, s) != 0) return error.OpFailed;

    var m4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(m4);
    var m5 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(m5);
    var d2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(d2);
    var t2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(t2);
    if (mlx.mlx_multiply(&m4, a10, a21, s) != 0 or mlx.mlx_multiply(&m5, a11, a20, s) != 0 or mlx.mlx_subtract(&d2, m4, m5, s) != 0 or mlx.mlx_multiply(&t2, a02, d2, s) != 0) return error.OpFailed;

    var sub01 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sub01);
    if (mlx.mlx_subtract(&sub01, t0, t1, s) != 0) return error.OpFailed;
    var out = mlx.mlx_array_new();
    if (mlx.mlx_add(&out, sub01, t2, s) != 0) return error.OpFailed;
    return out;
}

pub fn mlx_linalg_slogdet(res_0: *mlx_array, res_1: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    if (!validateDet("[linalg::slogdet]", a, s)) return mlx.failOp("mlx_linalg_slogdet", "invalid argument", &.{a});
    const dt = atLeastFloat(mlx.mlx_array_dtype(a));
    var input = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(input);
    if (mlx.mlx_astype(&input, a, dt, s) != 0) return mlx.failOpInner("mlx_linalg_slogdet", &.{a});

    const nd = mlx.mlx_array_ndim(input);
    const n = mlx.mlx_array_dim(input, @intCast(nd - 1));
    if (n <= 3 and (dt == .float16 or dt == .bfloat16)) {
        const raw = detSmallDevice(input, s) catch return mlx.failErr("[linalg::slogdet] failed.");
        defer _ = mlx.mlx_array_free(raw);
        var abs_raw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(abs_raw);
        if (mlx.mlx_abs(&abs_raw, raw, s) != 0) return mlx.failOpInner("mlx_linalg_slogdet", &.{a});
        var sign = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sign);
        var logdet = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(logdet);
        if (mlx.mlx_sign(&sign, raw, s) != 0) return mlx.failOpInner("mlx_linalg_slogdet", &.{a});
        if (mlx.mlx_log(&logdet, abs_raw, s) != 0) return mlx.failOpInner("mlx_linalg_slogdet", &.{a});
        if (mlx.mlx_array_set(res_0, sign) != 0) return mlx.failOpInner("mlx_linalg_slogdet", &.{a});
        if (mlx.mlx_array_set(res_1, logdet) != 0) return mlx.failOpInner("mlx_linalg_slogdet", &.{a});
        return 0;
    }
    if (!checkFloat("[linalg::lu_factor]", dt)) return mlx.failOp("mlx_linalg_slogdet", "invalid argument", &.{a});
    const out = (if (dt == .float32) slogdetTyped(f32, input, s) else slogdetTyped(f64, input, s)) catch
        return mlx.failErr("[linalg::slogdet] failed.");
    _ = mlx.mlx_array_set(res_0, out.sign);
    _ = mlx.mlx_array_set(res_1, out.logabsdet);
    _ = mlx.mlx_array_free(out.sign);
    _ = mlx.mlx_array_free(out.logabsdet);
    return 0;
}

pub fn mlx_linalg_det(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    if (!validateDet("[linalg::det]", a, s)) return mlx.failOp("mlx_linalg_det", "invalid argument", &.{a});
    const dt = atLeastFloat(mlx.mlx_array_dtype(a));
    var input = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(input);
    if (mlx.mlx_astype(&input, a, dt, s) != 0) return mlx.failOpInner("mlx_linalg_det", &.{a});

    const nd = mlx.mlx_array_ndim(input);
    const n: usize = @intCast(mlx.mlx_array_dim(input, @intCast(nd - 1)));
    if (n <= 3) {
        if (dt == .float16 or dt == .bfloat16) {
            const raw = detSmallDevice(input, s) catch return mlx.failErr("[linalg::det] failed.");
            _ = mlx.mlx_array_set(res, raw);
            _ = mlx.mlx_array_free(raw);
            return 0;
        }
        const alloc = std.heap.c_allocator;
        var dims: [MAX_DIMS]c_int = @splat(0);
        _ = shapeOf(input, &dims);
        const batches = batchCount(dims[0 .. nd - 2]);
        const out = (if (dt == .float32) blk: {
            const src = if (n > 0) readContiguousHost(f32, input, s, alloc) catch break :blk error.Fail else &.{};
            defer if (n > 0) alloc.free(src);
            const dst = alloc.alloc(f32, batches) catch break :blk error.Fail;
            defer alloc.free(dst);
            detSmallTyped(f32, src, n, batches, dst);
            break :blk newRowContiguousArray(f32, dst, dims[0 .. nd - 2], .float32) catch error.Fail;
        } else blk: {
            const src = if (n > 0) readContiguousHost(f64, input, s, alloc) catch break :blk error.Fail else &.{};
            defer if (n > 0) alloc.free(src);
            const dst = alloc.alloc(f64, batches) catch break :blk error.Fail;
            defer alloc.free(dst);
            detSmallTyped(f64, src, n, batches, dst);
            break :blk newRowContiguousArray(f64, dst, dims[0 .. nd - 2], .float64) catch error.Fail;
        }) catch return mlx.failErr("[linalg::det] failed.");
        _ = mlx.mlx_array_set(res, out);
        _ = mlx.mlx_array_free(out);
        return 0;
    }

    if (!checkFloat("[linalg::lu_factor]", dt)) return mlx.failOp("mlx_linalg_det", "invalid argument", &.{a});
    const alloc = std.heap.c_allocator;
    const out = (if (dt == .float32) blk: {
        const sl = slogdetTyped(f32, input, s) catch break :blk error.Fail;
        defer {
            _ = mlx.mlx_array_free(sl.sign);
            _ = mlx.mlx_array_free(sl.logabsdet);
        }
        var dims: [MAX_DIMS]c_int = @splat(0);
        const dnd = shapeOf(sl.sign, &dims);
        const sv = readContiguousHost(f32, sl.sign, s, alloc) catch break :blk error.Fail;
        defer alloc.free(sv);
        const lv = readContiguousHost(f32, sl.logabsdet, s, alloc) catch break :blk error.Fail;
        defer alloc.free(lv);
        for (0..sv.len) |i| sv[i] = sv[i] * cExp(f32, lv[i]);
        break :blk newRowContiguousArray(f32, sv, dims[0..dnd], .float32) catch error.Fail;
    } else blk: {
        const sl = slogdetTyped(f64, input, s) catch break :blk error.Fail;
        defer {
            _ = mlx.mlx_array_free(sl.sign);
            _ = mlx.mlx_array_free(sl.logabsdet);
        }
        var dims: [MAX_DIMS]c_int = @splat(0);
        const dnd = shapeOf(sl.sign, &dims);
        const sv = readContiguousHost(f64, sl.sign, s, alloc) catch break :blk error.Fail;
        defer alloc.free(sv);
        const lv = readContiguousHost(f64, sl.logabsdet, s, alloc) catch break :blk error.Fail;
        defer alloc.free(lv);
        for (0..sv.len) |i| sv[i] = sv[i] * cExp(f64, lv[i]);
        break :blk newRowContiguousArray(f64, sv, dims[0..dnd], .float64) catch error.Fail;
    }) catch return mlx.failErr("[linalg::det] failed.");
    _ = mlx.mlx_array_set(res, out);
    _ = mlx.mlx_array_free(out);
    return 0;
}

// ---------------------------------------------------------------------------
// 12. Norm: mlx_linalg_norm_l2, mlx_linalg_norm, mlx_linalg_norm_matrix
// ---------------------------------------------------------------------------
fn l2Norm(res: *mlx_array, a: mlx_array, axes: []const c_int, keepdims: bool, s: mlx_stream) c_int {
    const dt = mlx.mlx_array_dtype(a);
    var x = a;
    var x_owned = false;
    if (!isInexact(dt)) {
        x = mlx.mlx_array_new();
        if (mlx.mlx_astype(&x, a, atLeastFloat(dt), s) != 0) return mlx.failOpInner("l2Norm", &.{a});
        x_owned = true;
    }
    defer if (x_owned) {
        _ = mlx.mlx_array_free(x);
    };
    var sq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sq);
    if (dt == .complex64) { // linalg.cpp:61: abs(a) * abs(a)
        var mag = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mag);
        if (mlx.mlx_abs(&mag, a, s) != 0) return mlx.failOpInner("l2Norm", &.{a});
        if (mlx.mlx_multiply(&sq, mag, mag, s) != 0) return mlx.failOpInner("l2Norm", &.{a});
    } else if (mlx.mlx_square(&sq, x, s) != 0) return mlx.failOpInner("l2Norm", &.{a});
    var sm = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sm);
    if (mlx.mlx_sum_axes(&sm, sq, axes.ptr, axes.len, keepdims, s) != 0) return mlx.failOpInner("l2Norm", &.{a});
    return mlx.mlx_sqrt(res, sm, s);
}

fn scalarOfDType(val: f64, dt: mlx_dtype, s: mlx_stream) !mlx_array {
    const tmp = if (dt == .float64) mlx.mlx_array_new_double(val) else mlx.mlx_array_new_float(@floatCast(val));
    if (dt == .float64 or dt == .float32) return tmp;
    defer _ = mlx.mlx_array_free(tmp);
    var out = mlx.mlx_array_new();
    if (mlx.mlx_astype(&out, tmp, dt, s) != 0) return error.CastFailed;
    return out;
}

fn vectorNorm(res: *mlx_array, a: mlx_array, ord: f64, axes: []const c_int, keepdims: bool, s: mlx_stream) c_int {
    const orig_dt = mlx.mlx_array_dtype(a);
    const dt: mlx_dtype = if (orig_dt == .complex64) .float32 else atLeastFloat(orig_dt);
    var x = a;
    var x_owned = false;
    if (!isInexact(orig_dt)) {
        x = mlx.mlx_array_new();
        if (mlx.mlx_astype(&x, a, dt, s) != 0) return mlx.failOpInner("vectorNorm", &.{a});
        x_owned = true;
    }
    defer if (x_owned) {
        _ = mlx.mlx_array_free(x);
    };

    if (ord == 0.0) {
        const zero = scalarOfDType(0.0, mlx.mlx_array_dtype(x), s) catch |err_val| return mlx.failOpErr("vectorNorm", err_val, &.{a});
        defer _ = mlx.mlx_array_free(zero);
        var neq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(neq);
        if (mlx.mlx_not_equal(&neq, x, zero, s) != 0) return mlx.failOpInner("vectorNorm", &.{a});
        var sm = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sm);
        if (mlx.mlx_sum_axes(&sm, neq, axes.ptr, axes.len, keepdims, s) != 0) return mlx.failOpInner("vectorNorm", &.{a});
        return mlx.mlx_astype(res, sm, dt, s);
    } else if (ord == 1.0) {
        var ab = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ab);
        if (mlx.mlx_abs(&ab, x, s) != 0) return mlx.failOpInner("vectorNorm", &.{a});
        return mlx.mlx_sum_axes(res, ab, axes.ptr, axes.len, keepdims, s);
    } else if (ord == 2.0) {
        return l2Norm(res, x, axes, keepdims, s);
    } else if (std.math.isPositiveInf(ord)) {
        var ab = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ab);
        if (mlx.mlx_abs(&ab, x, s) != 0) return mlx.failOpInner("vectorNorm", &.{a});
        if (mlx.mlx_array_size(a) == 0) {
            return mlx.mlx_sum_axes(res, ab, axes.ptr, axes.len, keepdims, s);
        }
        return mlx.mlx_max_axes(res, ab, axes.ptr, axes.len, keepdims, s);
    } else if (std.math.isNegativeInf(ord)) {
        var ab = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ab);
        if (mlx.mlx_abs(&ab, x, s) != 0) return mlx.failOpInner("vectorNorm", &.{a});
        return mlx.mlx_min_axes(res, ab, axes.ptr, axes.len, keepdims, s);
    } else {
        var ab = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ab);
        if (mlx.mlx_abs(&ab, x, s) != 0) return mlx.failOpInner("vectorNorm", &.{a});
        const p_ord = scalarOfDType(ord, dt, s) catch |err_val| return mlx.failOpErr("vectorNorm", err_val, &.{a});
        defer _ = mlx.mlx_array_free(p_ord);
        var pw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pw);
        if (mlx.mlx_power(&pw, ab, p_ord, s) != 0) return mlx.failOpInner("vectorNorm", &.{a});
        var sm = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sm);
        if (mlx.mlx_sum_axes(&sm, pw, axes.ptr, axes.len, keepdims, s) != 0) return mlx.failOpInner("vectorNorm", &.{a});
        const inv_ord = scalarOfDType(1.0 / ord, dt, s) catch |err_val| return mlx.failOpErr("vectorNorm", err_val, &.{a});
        defer _ = mlx.mlx_array_free(inv_ord);
        return mlx.mlx_power(res, sm, inv_ord, s);
    }
}

fn matrixNormOrd(res: *mlx_array, a: mlx_array, ord: f64, axes: [2]c_int, keepdims: bool, s: mlx_stream) c_int {
    const nd: c_int = @intCast(mlx.mlx_array_ndim(a));
    const orig_dt = mlx.mlx_array_dtype(a);
    const dt: mlx_dtype = if (orig_dt == .complex64) .float32 else atLeastFloat(orig_dt);
    var row_axis = if (axes[0] < 0) axes[0] + nd else axes[0];
    var col_axis = if (axes[1] < 0) axes[1] + nd else axes[1];

    if (ord == -1.0 or ord == 1.0) {
        if (!keepdims and col_axis > row_axis and col_axis > 0) col_axis -= 1;
        var ab = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ab);
        if (mlx.mlx_abs(&ab, a, s) != 0) return mlx.failOpInner("matrixNormOrd", &.{a});
        var sm = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sm);
        if (mlx.mlx_sum_axis(&sm, ab, row_axis, keepdims, s) != 0) return mlx.failOpInner("matrixNormOrd", &.{a});
        var red = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(red);
        if (ord == -1.0) {
            if (mlx.mlx_min_axis(&red, sm, col_axis, keepdims, s) != 0) return mlx.failOpInner("matrixNormOrd", &.{a});
        } else {
            if (mlx.mlx_max_axis(&red, sm, col_axis, keepdims, s) != 0) return mlx.failOpInner("matrixNormOrd", &.{a});
        }
        return mlx.mlx_astype(res, red, dt, s);
    } else if (std.math.isPositiveInf(ord) or std.math.isNegativeInf(ord)) {
        if (!keepdims and row_axis > col_axis and row_axis > 0) row_axis -= 1;
        var ab = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ab);
        if (mlx.mlx_abs(&ab, a, s) != 0) return mlx.failOpInner("matrixNormOrd", &.{a});
        var sm = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sm);
        if (mlx.mlx_sum_axis(&sm, ab, col_axis, keepdims, s) != 0) return mlx.failOpInner("matrixNormOrd", &.{a});
        var red = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(red);
        if (std.math.isPositiveInf(ord)) {
            if (mlx.mlx_max_axis(&red, sm, row_axis, keepdims, s) != 0) return mlx.failOpInner("matrixNormOrd", &.{a});
        } else {
            if (mlx.mlx_min_axis(&red, sm, row_axis, keepdims, s) != 0) return mlx.failOpInner("matrixNormOrd", &.{a});
        }
        return mlx.mlx_astype(res, red, dt, s);
    } else if (ord == 2.0 or ord == -2.0) {
        var t1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(t1);
        var a_mat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(a_mat);
        if (row_axis > col_axis) {
            if (mlx.mlx_moveaxis(&t1, a, row_axis, -1, s) != 0) return mlx.failOpInner("matrixNormOrd", &.{a});
            if (mlx.mlx_moveaxis(&a_mat, t1, col_axis, -1, s) != 0) return mlx.failOpInner("matrixNormOrd", &.{a});
        } else {
            if (mlx.mlx_moveaxis(&t1, a, col_axis, -1, s) != 0) return mlx.failOpInner("matrixNormOrd", &.{a});
            if (mlx.mlx_moveaxis(&a_mat, t1, row_axis, -2, s) != 0) return mlx.failOpInner("matrixNormOrd", &.{a});
        }
        var svd_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(svd_vec);
        if (mlx_linalg_svd(&svd_vec, a_mat, false, s) != 0) return mlx.failOpInner("matrixNormOrd", &.{a});
        var sv = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sv);
        if (mlx.mlx_vector_array_get(&sv, svd_vec, 0) != 0) return mlx.failOpInner("matrixNormOrd", &.{a});
        var red = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(red);
        if (ord == 2.0) {
            if (mlx.mlx_max_axis(&red, sv, -1, false, s) != 0) return mlx.failOpInner("matrixNormOrd", &.{a});
        } else {
            if (mlx.mlx_min_axis(&red, sv, -1, false, s) != 0) return mlx.failOpInner("matrixNormOrd", &.{a});
        }
        if (keepdims) {
            const sorted = if (row_axis < col_axis) [2]c_int{ row_axis, col_axis } else [2]c_int{ col_axis, row_axis };
            var expd = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(expd);
            if (mlx.mlx_expand_dims_axes(&expd, red, &sorted, 2, s) != 0) return mlx.failOpInner("matrixNormOrd", &.{a});
            return mlx.mlx_astype(res, expd, dt, s);
        }
        return mlx.mlx_astype(res, red, dt, s);
    } else {
        return mlx.failErr("[linalg::norm] Invalid ord for matrix norm.");
    }
}

pub fn mlx_linalg_norm_l2(
    res: *mlx_array,
    a: mlx_array,
    axis: ?[*]const c_int,
    axis_num: usize,
    keepdims: bool,
    s: mlx_stream,
) callconv(.c) c_int {
    if (axis == null) {
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        if (mlx.mlx_array_dtype(a) == .complex64) { // the norm of the magnitudes: reshape takes no complex64
            var mag = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(mag);
            if (mlx.mlx_abs(&mag, a, s) != 0) return mlx.failOpInner("mlx_linalg_norm_l2", &.{a});
            if (mlx.mlx_flatten(&flat, mag, 0, -1, s) != 0) return mlx.failOpInner("mlx_linalg_norm_l2", &.{a});
        } else if (mlx.mlx_flatten(&flat, a, 0, -1, s) != 0) return mlx.failOpInner("mlx_linalg_norm_l2", &.{a});
        const ax0 = [_]c_int{0};
        var out = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(out);
        if (l2Norm(&out, flat, &ax0, keepdims, s) != 0) return mlx.failOpInner("mlx_linalg_norm_l2", &.{a});
        if (keepdims) {
            const nd = mlx.mlx_array_ndim(a);
            var ones: [MAX_DIMS]c_int = @splat(1);
            return mlx.mlx_reshape(res, out, if (nd > 0) &ones else null, nd, s);
        }
        return mlx.mlx_array_set(res, out);
    }
    if (axis_num > 2) return mlx.failErr("[linalg::norm] Received too many axes for norm.");
    return l2Norm(res, a, axis.?[0..axis_num], keepdims, s);
}

pub fn mlx_linalg_norm(
    res: *mlx_array,
    a: mlx_array,
    ord: f64,
    axis: ?[*]const c_int,
    axis_num: usize,
    keepdims: bool,
    s: mlx_stream,
) callconv(.c) c_int {
    var ax_buf: [MAX_DIMS]c_int = @splat(0);
    var ax_len: usize = 0;
    if (axis) |ap| {
        if (axis_num > MAX_DIMS) return mlx.failErr("[linalg::norm] Received too many axes for norm.");
        for (0..axis_num) |i| ax_buf[i] = ap[i];
        ax_len = axis_num;
    } else {
        ax_len = mlx.mlx_array_ndim(a);
        for (0..ax_len) |i| ax_buf[i] = @intCast(i);
    }
    if (ax_len == 1) {
        return vectorNorm(res, a, ord, ax_buf[0..1], keepdims, s);
    } else if (ax_len == 2) {
        return matrixNormOrd(res, a, ord, .{ ax_buf[0], ax_buf[1] }, keepdims, s);
    } else {
        return mlx.failErr("[linalg::norm] Received too many axes for norm.");
    }
}

pub fn mlx_linalg_norm_matrix(
    res: *mlx_array,
    a: mlx_array,
    ord: ?[*:0]const u8,
    axis: ?[*]const c_int,
    axis_num: usize,
    keepdims: bool,
    s: mlx_stream,
) callconv(.c) c_int {
    var ax_buf: [MAX_DIMS]c_int = @splat(0);
    var ax_len: usize = 0;
    if (axis) |ap| {
        if (axis_num > MAX_DIMS) return mlx.failErr("[linalg::norm] Received too many axes for norm.");
        for (0..axis_num) |i| ax_buf[i] = ap[i];
        ax_len = axis_num;
    } else {
        ax_len = mlx.mlx_array_ndim(a);
        for (0..ax_len) |i| ax_buf[i] = @intCast(i);
    }
    if (ax_len != 2) return mlx.failErr("[linalg::norm] Norm only supported for matrices.");
    const ord_s = std.mem.span(ord orelse return mlx.failErr("[linalg::norm] Invalid ord value for matrix norm."));
    if (std.mem.eql(u8, ord_s, "f") or std.mem.eql(u8, ord_s, "fro")) {
        return l2Norm(res, a, ax_buf[0..2], keepdims, s);
    } else if (std.mem.eql(u8, ord_s, "nuc")) {
        const nd: c_int = @intCast(mlx.mlx_array_ndim(a));
        const row_axis = if (ax_buf[0] < 0) ax_buf[0] + nd else ax_buf[0];
        const col_axis = if (ax_buf[1] < 0) ax_buf[1] + nd else ax_buf[1];
        var t1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(t1);
        var a_mat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(a_mat);
        if (row_axis > col_axis) {
            if (mlx.mlx_moveaxis(&t1, a, row_axis, -1, s) != 0) return mlx.failOpInner("mlx_linalg_norm_matrix", &.{a});
            if (mlx.mlx_moveaxis(&a_mat, t1, col_axis, -1, s) != 0) return mlx.failOpInner("mlx_linalg_norm_matrix", &.{a});
        } else {
            if (mlx.mlx_moveaxis(&t1, a, col_axis, -1, s) != 0) return mlx.failOpInner("mlx_linalg_norm_matrix", &.{a});
            if (mlx.mlx_moveaxis(&a_mat, t1, row_axis, -2, s) != 0) return mlx.failOpInner("mlx_linalg_norm_matrix", &.{a});
        }
        var svd_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(svd_vec);
        if (mlx_linalg_svd(&svd_vec, a_mat, false, s) != 0) return mlx.failOpInner("mlx_linalg_norm_matrix", &.{a});
        var sv = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sv);
        if (mlx.mlx_vector_array_get(&sv, svd_vec, 0) != 0) return mlx.failOpInner("mlx_linalg_norm_matrix", &.{a});
        var sm = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sm);
        if (mlx.mlx_sum_axis(&sm, sv, -1, false, s) != 0) return mlx.failOpInner("mlx_linalg_norm_matrix", &.{a});
        if (keepdims) {
            const sorted = if (row_axis < col_axis) [2]c_int{ row_axis, col_axis } else [2]c_int{ col_axis, row_axis };
            return mlx.mlx_expand_dims_axes(res, sm, &sorted, 2, s);
        }
        return mlx.mlx_array_set(res, sm);
    }
    return mlx.failErr("[linalg::norm] Invalid ord value for matrix norm.");
}

// ---------------------------------------------------------------------------
// 13. Cross: mlx_linalg_cross
// ---------------------------------------------------------------------------
pub fn mlx_linalg_cross(res: *mlx_array, a: mlx_array, b: mlx_array, axis: c_int, s: mlx_stream) callconv(.c) c_int {
    var a_dims: [MAX_DIMS]c_int = @splat(0);
    const nd_a = shapeOf(a, &a_dims);
    var b_dims: [MAX_DIMS]c_int = @splat(0);
    const nd_b = shapeOf(b, &b_dims);

    const ax_a_i = if (axis < 0) axis + @as(c_int, @intCast(nd_a)) else axis;
    const ax_b_i = if (axis < 0) axis + @as(c_int, @intCast(nd_b)) else axis;
    if (ax_a_i < 0 or ax_a_i >= @as(c_int, @intCast(nd_a)) or ax_b_i < 0 or ax_b_i >= @as(c_int, @intCast(nd_b))) {
        const nd = if (ax_a_i < 0 or ax_a_i >= @as(c_int, @intCast(nd_a))) nd_a else nd_b;
        return mlx.failErrFmt("[linalg::cross] Axis {d} is out of bounds for array with {d} dimensions.", .{ axis, nd });
    }
    const ax_a: usize = @intCast(ax_a_i);
    const ax_b: usize = @intCast(ax_b_i);
    if (a_dims[ax_a] < 2 or a_dims[ax_a] > 3 or b_dims[ax_b] < 2 or b_dims[ax_b] > 3) {
        return mlx.failErr("[linalg::cross] The specified axis must have size 2 or 3.");
    }
    const a_2d = a_dims[ax_a] == 2;
    const b_2d = b_dims[ax_b] == 2;

    const out_type = mlx.dtype_rules.promoteMlx(mlx.mlx_array_dtype(a), mlx.mlx_array_dtype(b));
    a_dims[ax_a] = 3;
    b_dims[ax_b] = 3;
    var out_shape: [MAX_DIMS]c_int = @splat(0);
    const out_nd = broadcastShapes(a_dims[0..nd_a], b_dims[0..nd_b], &out_shape) catch
        return mlx.failErr("[linalg::cross] Incompatible shapes.");
    const out_ax_i = if (axis < 0) axis + @as(c_int, @intCast(out_nd)) else axis;
    const out_ax: usize = @intCast(out_ax_i);

    var a_cast = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a_cast);
    var b_cast = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_cast);
    if (mlx.mlx_astype(&a_cast, a, out_type, s) != 0) return mlx.failOpInner("mlx_linalg_cross", &.{ a, b });
    if (mlx.mlx_astype(&b_cast, b, out_type, s) != 0) return mlx.failOpInner("mlx_linalg_cross", &.{ a, b });

    out_shape[out_ax] = if (a_2d) 2 else 3;
    var a_bc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a_bc);
    if (mlx.mlx_broadcast_to(&a_bc, a_cast, &out_shape, out_nd, s) != 0) return mlx.failOpInner("mlx_linalg_cross", &.{ a, b });

    out_shape[out_ax] = if (b_2d) 2 else 3;
    var b_bc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_bc);
    if (mlx.mlx_broadcast_to(&b_bc, b_cast, &out_shape, out_nd, s) != 0) return mlx.failOpInner("mlx_linalg_cross", &.{ a, b });

    var a_sp = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(a_sp);
    var b_sp = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(b_sp);
    if (mlx.mlx_split(&a_sp, a_bc, if (a_2d) 2 else 3, out_ax_i, s) != 0) return mlx.failOpInner("mlx_linalg_cross", &.{ a, b });
    if (mlx.mlx_split(&b_sp, b_bc, if (b_2d) 2 else 3, out_ax_i, s) != 0) return mlx.failOpInner("mlx_linalg_cross", &.{ a, b });

    var a0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a0);
    var a1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a1);
    var a2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a2);
    var b0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b0);
    var b1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b1);
    var b2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b2);
    if (mlx.mlx_vector_array_get(&a0, a_sp, 0) != 0 or mlx.mlx_vector_array_get(&a1, a_sp, 1) != 0) return mlx.failOpInner("mlx_linalg_cross", &.{ a, b });
    if (!a_2d and mlx.mlx_vector_array_get(&a2, a_sp, 2) != 0) return mlx.failOpInner("mlx_linalg_cross", &.{ a, b });
    if (mlx.mlx_vector_array_get(&b0, b_sp, 0) != 0 or mlx.mlx_vector_array_get(&b1, b_sp, 1) != 0) return mlx.failOpInner("mlx_linalg_cross", &.{ a, b });
    if (!b_2d and mlx.mlx_vector_array_get(&b2, b_sp, 2) != 0) return mlx.failOpInner("mlx_linalg_cross", &.{ a, b });

    var c0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c0);
    var c1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c1);
    var c2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c2);

    if (a_2d and b_2d) {
        if (mlx.mlx_zeros_like(&c0, a0, s) != 0) return mlx.failOpInner("mlx_linalg_cross", &.{ a, b });
        if (mlx.mlx_array_set(&c1, c0) != 0) return mlx.failOpInner("mlx_linalg_cross", &.{ a, b });
    } else if (b_2d) {
        var tmp = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tmp);
        if (mlx.mlx_multiply(&tmp, a2, b1, s) != 0) return mlx.failOpInner("mlx_linalg_cross", &.{ a, b });
        if (mlx.mlx_negative(&c0, tmp, s) != 0) return mlx.failOpInner("mlx_linalg_cross", &.{ a, b });
        if (mlx.mlx_multiply(&c1, a2, b0, s) != 0) return mlx.failOpInner("mlx_linalg_cross", &.{ a, b });
    } else if (a_2d) {
        var tmp = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tmp);
        if (mlx.mlx_multiply(&c0, a1, b2, s) != 0) return mlx.failOpInner("mlx_linalg_cross", &.{ a, b });
        if (mlx.mlx_multiply(&tmp, a0, b2, s) != 0) return mlx.failOpInner("mlx_linalg_cross", &.{ a, b });
        if (mlx.mlx_negative(&c1, tmp, s) != 0) return mlx.failOpInner("mlx_linalg_cross", &.{ a, b });
    } else {
        var p0 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(p0);
        var p1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(p1);
        if (mlx.mlx_multiply(&p0, a1, b2, s) != 0 or mlx.mlx_multiply(&p1, a2, b1, s) != 0 or mlx.mlx_subtract(&c0, p0, p1, s) != 0) return mlx.failOpInner("mlx_linalg_cross", &.{ a, b });
        var p2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(p2);
        var p3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(p3);
        if (mlx.mlx_multiply(&p2, a2, b0, s) != 0 or mlx.mlx_multiply(&p3, a0, b2, s) != 0 or mlx.mlx_subtract(&c1, p2, p3, s) != 0) return mlx.failOpInner("mlx_linalg_cross", &.{ a, b });
    }
    {
        var p4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(p4);
        var p5 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(p5);
        if (mlx.mlx_multiply(&p4, a0, b1, s) != 0 or mlx.mlx_multiply(&p5, a1, b0, s) != 0 or mlx.mlx_subtract(&c2, p4, p5, s) != 0) return mlx.failOpInner("mlx_linalg_cross", &.{ a, b });
    }
    const outs = [_]mlx_array{ c0, c1, c2 };
    const vec = mlx.mlx_vector_array_new_data(&outs, 3);
    if (vec.ctx == null) return mlx.failOp("mlx_linalg_cross", "invalid argument", &.{ a, b });
    defer _ = mlx.mlx_vector_array_free(vec);
    return mlx.mlx_concatenate_axis(res, vec, out_ax_i, s);
}

// ── CPU-stream Complex64 Indexing Helpers (Stock `mlx/backend/cpu/indexing.cpp`) ─

pub const CpuIndexView = struct {
    view: HostView,
    dtype: mlx_dtype,
};

fn readIndexPtr(dt: mlx_dtype, p: [*]const u8) i64 {
    return switch (dt) {
        .uint8 => @as(i64, p[0]),
        .uint16 => @as(i64, std.mem.readInt(u16, p[0..2], .little)),
        .uint32 => @as(i64, std.mem.readInt(u32, p[0..4], .little)),
        .uint64 => @intCast(std.mem.readInt(u64, p[0..8], .little)),
        .int8 => @as(i64, @as(i8, @bitCast(p[0]))),
        .int16 => @as(i64, std.mem.readInt(i16, p[0..2], .little)),
        .int32 => @as(i64, std.mem.readInt(i32, p[0..4], .little)),
        .int64 => std.mem.readInt(i64, p[0..8], .little),
        .bool_ => if (p[0] != 0) 1 else 0,
        .float32 => @intFromFloat(@as(f32, @bitCast(std.mem.readInt(u32, p[0..4], .little)))),
        else => 0,
    };
}

fn clampAxisIdx(raw: i64, dim_size: i64, slice_size: i64) i64 {
    var v = if (raw < 0) raw + dim_size else raw;
    const hi = dim_size - slice_size;
    if (v < 0) v = 0 else if (v > hi) v = hi;
    return v;
}

pub fn evalGatherComplex64Cpu(
    src: HostView,
    indices: []const CpuIndexView,
    axes: []const i32,
    slice_sizes: []const i32,
    dst: HostView,
    ind_size: usize,
    slice_size: usize,
) void {
    const nd = src.ndim;
    var slice_i64: [MAX_DIMS]i64 = @splat(0);
    for (0..nd) |d| slice_i64[d] = slice_sizes[d];
    var out_idx: usize = 0;
    for (0..ind_size) |i| {
        var origin: [MAX_DIMS]i64 = @splat(0);
        for (indices, 0..) |iv, k| {
            const ax: usize = @intCast(axes[k]);
            const raw = readIndexPtr(iv.dtype, iv.view.bytes(i));
            origin[ax] = clampAxisIdx(raw, src.shape[ax], slice_i64[ax]);
        }
        if (slice_size == 1) {
            dst.set(u64, out_idx, src.getAt(u64, origin[0..nd]));
            out_idx += 1;
        } else {
            const win = src.window(origin[0..nd], slice_i64[0..nd]) catch unreachable;
            var it = win.iter();
            while (it.next()) |sp| {
                dst.set(u64, out_idx, @as(*const u64, @ptrCast(@alignCast(sp))).*);
                out_idx += 1;
            }
        }
    }
}

pub fn evalGatherAxisComplex64Cpu(
    src: HostView,
    idx_view: CpuIndexView,
    axis: usize,
    dst: HostView,
    out_elems: usize,
) void {
    const nd = src.ndim;
    const ax_size = src.shape[axis];
    var coords: [MAX_DIMS]i64 = @splat(0);
    for (0..out_elems) |linear| {
        idx_view.view.coordsOf(linear, coords[0..nd]);
        const raw = readIndexPtr(idx_view.dtype, idx_view.view.bytes(linear));
        coords[axis] = clampAxisIdx(raw, ax_size, 1);
        dst.set(u64, linear, src.getAt(u64, coords[0..nd]));
    }
}

pub const CpuScatterOp = enum { none, sum, prod, max, min };

inline fn c64FromBits(bits: u64) C64 {
    return .{
        .re = @bitCast(@as(u32, @truncate(bits))),
        .im = @bitCast(@as(u32, @truncate(bits >> 32))),
    };
}

inline fn bitsFromC64(c: C64) u64 {
    return @as(u64, @as(u32, @bitCast(c.re))) | (@as(u64, @as(u32, @bitCast(c.im))) << 32);
}

fn applyComplexScatterOp(op: CpuScatterOp, dst: *u64, val_bits: u64) void {
    if (op == .none) {
        dst.* = val_bits;
        return;
    }
    const a = c64FromBits(dst.*);
    const b = c64FromBits(val_bits);
    const r: C64 = switch (op) {
        .none => b,
        .sum => .{ .re = a.re + b.re, .im = a.im + b.im },
        .prod => .{ .re = a.re * b.re - a.im * b.im, .im = a.re * b.im + a.im * b.re },
        .max => if (complexGreater(a, b)) a else b,
        .min => if (complexLess(a, b)) a else b,
    };
    dst.* = bitsFromC64(r);
}

pub fn evalScatterComplex64Cpu(
    upd: HostView,
    indices: []const CpuIndexView,
    axes: []const i32,
    out: HostView,
    idx_ndim: usize,
    op: CpuScatterOp,
) void {
    const out_nd = out.ndim;
    const upd_nd = upd.ndim;
    var ind_size: usize = 1;
    for (0..idx_ndim) |d| ind_size *= @intCast(upd.shape[d]);
    var upd_slice_size: usize = 1;
    var slice_shape: [MAX_DIMS]i64 = @splat(0);
    for (0..out_nd) |d| {
        slice_shape[d] = upd.shape[idx_ndim + d];
        upd_slice_size *= @intCast(slice_shape[d]);
    }
    var upd_coords: [MAX_DIMS]i64 = @splat(0);
    var out_coords: [MAX_DIMS]i64 = @splat(0);
    var slice_coords: [MAX_DIMS]i64 = @splat(0);

    for (0..ind_size) |i| {
        var origin: [MAX_DIMS]i64 = @splat(0);
        for (indices, 0..) |iv, k| {
            const ax: usize = @intCast(axes[k]);
            const raw = readIndexPtr(iv.dtype, iv.view.bytes(i));
            origin[ax] = clampAxisIdx(raw, out.shape[ax], slice_shape[ax]);
        }
        // Prefix coordinates for `i` along `0..idx_ndim`.
        var rem_i = i;
        var kd = idx_ndim;
        while (kd > 0) {
            kd -= 1;
            const dim: usize = @intCast(upd.shape[kd]);
            upd_coords[kd] = @intCast(rem_i % dim);
            rem_i /= dim;
        }
        for (0..upd_slice_size) |j| {
            var rem = j;
            var d = out_nd;
            while (d > 0) {
                d -= 1;
                const dim: usize = @intCast(slice_shape[d]);
                slice_coords[d] = @intCast(rem % dim);
                rem /= dim;
                out_coords[d] = origin[d] + slice_coords[d];
                upd_coords[idx_ndim + d] = slice_coords[d];
            }
            const dst_ptr: *u64 = @ptrCast(@alignCast(out.bytesAt(out_coords[0..out_nd])));
            applyComplexScatterOp(op, dst_ptr, upd.getAt(u64, upd_coords[0..upd_nd]));
        }
    }
}

pub fn evalScatterAxisComplex64Cpu(
    upd: HostView,
    idx_view: CpuIndexView,
    out: HostView,
    axis: usize,
    upd_elems: usize,
    op: CpuScatterOp,
) void {
    const nd = out.ndim;
    const ax_size = out.shape[axis];
    var coords: [MAX_DIMS]i64 = @splat(0);
    for (0..upd_elems) |linear| {
        idx_view.view.coordsOf(linear, coords[0..nd]);
        const val = upd.getAt(u64, coords[0..nd]);
        const raw = readIndexPtr(idx_view.dtype, idx_view.view.bytes(linear));
        coords[axis] = clampAxisIdx(raw, ax_size, 1);
        const dst_ptr: *u64 = @ptrCast(@alignCast(out.bytesAt(coords[0..nd])));
        applyComplexScatterOp(op, dst_ptr, val);
    }
}

/// Strict weak ordering for `float64` matching Stock MLX `SearchSorted` (`NaN` sorts last).
inline fn searchSortedLessF64(a: f64, b: f64) bool {
    const an = std.math.isNan(a);
    const bn = std.math.isNan(b);
    if (an or bn) return (!an) and bn;
    return a < b;
}

fn cpuSinCosF32Cephes(x_in: f32) host_libm.SincosF32 {
    @setFloatMode(.strict);
    var sign_sin = x_in < 0.0;
    var x = @abs(x_in);
    const y_raw = x * 1.27323954473516;
    var emm2: u32 = @intFromFloat(y_raw);
    emm2 = (emm2 +% 1) & ~@as(u32, 1);
    const y: f32 = @floatFromInt(emm2);
    const poly_mask = (emm2 & 2) != 0;
    x = @mulAdd(f32, y, -0.78515625, x);
    x = @mulAdd(f32, y, -2.4187564849853515625e-4, x);
    x = @mulAdd(f32, y, -3.77489497744594108e-8, x);
    sign_sin = sign_sin != ((emm2 & 4) != 0);
    const sign_cos = ((emm2 -% 2) & 4) != 0;
    const z = x * x;
    var y1 = @mulAdd(f32, z, 2.443315711809948e-5, -1.388731625493765e-3);
    var y2 = @mulAdd(f32, z, -1.9515295891e-4, 8.3321608736e-3);
    y1 = @mulAdd(f32, y1, z, 4.166664568298827e-2);
    y2 = @mulAdd(f32, y2, z, -1.6666654611e-1);
    y1 = y1 * z;
    y2 = y2 * z;
    y1 = y1 * z;
    y2 = @mulAdd(f32, x, y2, x);
    y1 = @mulAdd(f32, z, -0.5, y1);
    y1 = y1 + 1.0;
    const ys = if (poly_mask) y1 else y2;
    const yc = if (poly_mask) y2 else y1;
    return .{
        .s = if (sign_sin) -ys else ys,
        .c = if (sign_cos) yc else -yc,
    };
}

pub fn cpuSinCosF32Scalar(x_in: f32) host_libm.SincosF32 {
    @setFloatMode(.strict);
    // Exact Stock MLX CPU `simd::sincos_checked` (`mlx/backend/cpu/simd/math.h:88-165`).
    if (@abs(x_in) > 8388608.0) {
        return .{ .s = host_libm.sinF32(x_in), .c = host_libm.cosF32(x_in) };
    }
    return cpuSinCosF32Cephes(x_in);
}

/// Stock MLX CPU `unary_op` `sin`/`cos` over a contiguous `f32` slice (`mlx/backend/cpu/unary.h:26`
/// + `simd/math.h:161`): processes 8-wide chunks where ANY lane with `|x| > 8388608.0` sends ALL 8
/// lanes in that chunk through scalar `sinf`/`cosf`, and processes the `< 8` tail per-element.
pub fn cpuSinCosF32Slice(sins: []f32, coss: []f32, thetas: []const f32) void {
    @setFloatMode(.strict);
    std.debug.assert(sins.len == thetas.len and coss.len == thetas.len);
    var i: usize = 0;
    while (i + 8 <= thetas.len) : (i += 8) {
        var any_large = false;
        for (0..8) |k| {
            if (@abs(thetas[i + k]) > 8388608.0) {
                any_large = true;
                break;
            }
        }
        if (any_large) {
            for (0..8) |k| {
                sins[i + k] = host_libm.sinF32(thetas[i + k]);
                coss[i + k] = host_libm.cosF32(thetas[i + k]);
            }
        } else {
            for (0..8) |k| {
                const sc = cpuSinCosF32Cephes(thetas[i + k]);
                sins[i + k] = sc.s;
                coss[i + k] = sc.c;
            }
        }
    }
    while (i < thetas.len) : (i += 1) {
        const sc = cpuSinCosF32Scalar(thetas[i]);
        sins[i] = sc.s;
        coss[i] = sc.c;
    }
}

/// Stock MLX CPU `unary_op` `rsqrt` over a contiguous `f32` slice (`mlx/backend/cpu/unary.h:26`
/// + `accelerate_simd.h:126`): 8-wide chunks go through Apple `simd_precise_rsqrt` (two 4-wide
/// vectors) and the `< 8` tail uses scalar `1.0f / sqrtf(x)`.
pub fn cpuRsqrtF32Slice(dst: []f32, src: []const f32) void {
    @setFloatMode(.strict);
    std.debug.assert(dst.len == src.len);
    var i: usize = 0;
    while (i + 8 <= src.len) : (i += 8) {
        const r0 = host_libm.simdPreciseRsqrtF4(.{ src[i + 0], src[i + 1], src[i + 2], src[i + 3] });
        const r1 = host_libm.simdPreciseRsqrtF4(.{ src[i + 4], src[i + 5], src[i + 6], src[i + 7] });
        inline for (0..4) |k| dst[i + k] = r0[k];
        inline for (0..4) |k| dst[i + 4 + k] = r1[k];
    }
    while (i < src.len) : (i += 1) {
        dst[i] = 1.0 / @sqrt(src[i]);
    }
}

/// Stock MLX `SearchSorted::eval_cpu` for `float64` over `HostView` inputs.
pub fn evalSearchSortedF64Cpu(seq: HostView, vals: HostView, dst: HostView, right: bool) void {
    const seq_len: usize = @intCast(seq.shape[0]);
    const total = vals.count;
    for (0..total) |i| {
        const v = vals.get(f64, i);
        var lo: usize = 0;
        var hi: usize = seq_len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const s = seq.get(f64, mid);
            const go_right = if (right) !searchSortedLessF64(v, s) else searchSortedLessF64(s, v);
            if (go_right) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        dst.set(u32, i, @intCast(lo));
    }
}

/// Stock MLX `SearchSorted::eval_cpu` for `complex64` over `HostView` inputs.
pub fn evalSearchSortedC64Cpu(seq: HostView, vals: HostView, dst: HostView, right: bool) void {
    const seq_len: usize = @intCast(seq.shape[0]);
    const total = vals.count;
    for (0..total) |i| {
        const vp = vals.bytes(i);
        const v: C64 = .{
            .re = @bitCast(std.mem.readInt(u32, vp[0..4], .little)),
            .im = @bitCast(std.mem.readInt(u32, vp[4..8], .little)),
        };
        var lo: usize = 0;
        var hi: usize = seq_len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const sp = seq.bytes(mid);
            const s: C64 = .{
                .re = @bitCast(std.mem.readInt(u32, sp[0..4], .little)),
                .im = @bitCast(std.mem.readInt(u32, sp[4..8], .little)),
            };
            const go_right = if (right) !complexSortLess(v, s) else complexSortLess(s, v);
            if (go_right) lo = mid + 1 else hi = mid;
        }
        dst.set(u32, i, @intCast(lo));
    }
}

/// Stock MLX CPU `Scatter` reduction rule for `float64` (strict ternary matching `cpu/indexing.cpp`:
/// on ties or NaN in `dst`, `dst > val` / `dst < val` is false so `val` wins).
pub inline fn applyF64ScatterOp(op: CpuScatterOp, dst: *f64, val: f64) void {
    @setFloatMode(.strict);
    switch (op) {
        .none => dst.* = val,
        .sum => dst.* += val,
        .prod => dst.* *= val,
        .max => dst.* = if (dst.* > val) dst.* else val,
        .min => dst.* = if (dst.* < val) dst.* else val,
    }
}

/// Stock MLX CPU `SliceUpdate` reduction rule for `float64` (`cpu/indexing.cpp:740-748`,
/// `detail::Maximum` / `detail::Minimum` in `cpu/simd/base_simd.h:291-315`): unlike `Scatter`,
/// `SliceUpdate` preserves `NaN` in `dst` (`if (isnan(dst)) return dst; return (dst > val) ? dst : val;`).
pub inline fn applyF64SliceUpdateOp(op: CpuScatterOp, dst: *f64, val: f64) void {
    @setFloatMode(.strict);
    switch (op) {
        .none => dst.* = val,
        .sum => dst.* += val,
        .prod => dst.* *= val,
        .max => dst.* = if (std.math.isNan(dst.*) or dst.* > val) dst.* else val,
        .min => dst.* = if (std.math.isNan(dst.*) or dst.* < val) dst.* else val,
    }
}

pub fn evalScatterHostF64Cpu(
    upd: HostView,
    indices: []const CpuIndexView,
    axes: []const i32,
    out: HostView,
    idx_ndim: usize,
    op: CpuScatterOp,
) void {
    const out_nd = out.ndim;
    const upd_nd = upd.ndim;
    var ind_size: usize = 1;
    for (0..idx_ndim) |d| ind_size *= @intCast(upd.shape[d]);
    var upd_slice_size: usize = 1;
    var slice_shape: [MAX_DIMS]i64 = @splat(0);
    for (0..out_nd) |d| {
        slice_shape[d] = upd.shape[idx_ndim + d];
        upd_slice_size *= @intCast(slice_shape[d]);
    }
    var upd_coords: [MAX_DIMS]i64 = @splat(0);
    var out_coords: [MAX_DIMS]i64 = @splat(0);
    var slice_coords: [MAX_DIMS]i64 = @splat(0);

    for (0..ind_size) |i| {
        var origin: [MAX_DIMS]i64 = @splat(0);
        for (indices, 0..) |iv, k| {
            const ax: usize = @intCast(axes[k]);
            const raw = readIndexPtr(iv.dtype, iv.view.bytes(i));
            origin[ax] = clampAxisIdx(raw, out.shape[ax], slice_shape[ax]);
        }
        var rem_i = i;
        var kd = idx_ndim;
        while (kd > 0) {
            kd -= 1;
            const dim: usize = @intCast(upd.shape[kd]);
            upd_coords[kd] = @intCast(rem_i % dim);
            rem_i /= dim;
        }
        for (0..upd_slice_size) |j| {
            var rem = j;
            var d = out_nd;
            while (d > 0) {
                d -= 1;
                const dim: usize = @intCast(slice_shape[d]);
                slice_coords[d] = @intCast(rem % dim);
                rem /= dim;
                out_coords[d] = origin[d] + slice_coords[d];
                upd_coords[idx_ndim + d] = slice_coords[d];
            }
            const dst_ptr: *f64 = @ptrCast(@alignCast(out.bytesAt(out_coords[0..out_nd])));
            applyF64ScatterOp(op, dst_ptr, upd.getAt(f64, upd_coords[0..upd_nd]));
        }
    }
}

pub fn evalScatterAxisHostF64Cpu(
    upd: HostView,
    idx_view: CpuIndexView,
    out: HostView,
    axis: usize,
    upd_elems: usize,
    op: CpuScatterOp,
) void {
    const nd = out.ndim;
    const ax_size = out.shape[axis];
    var coords: [MAX_DIMS]i64 = @splat(0);
    for (0..upd_elems) |linear| {
        idx_view.view.coordsOf(linear, coords[0..nd]);
        const val = upd.getAt(f64, coords[0..nd]);
        const raw = readIndexPtr(idx_view.dtype, idx_view.view.bytes(linear));
        coords[axis] = clampAxisIdx(raw, ax_size, 1);
        const dst_ptr: *f64 = @ptrCast(@alignCast(out.bytesAt(coords[0..nd])));
        applyF64ScatterOp(op, dst_ptr, val);
    }
}
