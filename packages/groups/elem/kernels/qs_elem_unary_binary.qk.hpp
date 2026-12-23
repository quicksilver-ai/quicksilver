// SPDX-License-Identifier: Apache-2.0
// quickgroup-elem Slice 1: Unary, IsFinite, Binary, Compare, Logical, Cast, CopyStrided Metal kernels.
// Moved verbatim from src/metal/qs_elem_ops.metal.
#include "qs_kernel.h"

typedef bfloat bfloat16_t;
typedef half float16_t;

// ---------------------------------------------------------------------------
// Helpers: coordinate decoding & numeric utilities
// ---------------------------------------------------------------------------
inline int64_t qs_elem_offset(uint tid, uint ndim, constant const int* shape, constant const int64_t* strides) {
    uint rem = tid;
    int64_t off = 0;
    for (int d = int(ndim) - 1; d >= 0; --d) {
        const uint dim = uint(shape[d]);
        const uint idx = rem % dim;
        rem /= dim;
        off += int64_t(idx) * strides[d];
    }
    return off;
}

// Matches Stock MLX `utils.h:55-70, 315-325` (`Limits<T>::max == infinity()`) + `binary_ops.h:129-141` (`LogAddExp<float>`) bit-for-bit.
inline float qs_log1p(float x) {
    const float xp1 = 1.0f + x;
    if (xp1 == metal::numeric_limits<float>::infinity()) {
        return metal::numeric_limits<float>::infinity();
    }
    if (xp1 == 1.0f) return x;
    return x * (metal::precise::log(xp1) / (xp1 - 1.0f));
}

inline float qs_logaddexp(float a, float b) {
    if (metal::isnan(a) || metal::isnan(b)) return NAN;
    const float maxval = metal::fmax(a, b);
    const float minval = metal::fmin(a, b);
    if (minval == -INFINITY || maxval == INFINITY) return maxval;
    return maxval + qs_log1p(metal::exp(minval - maxval));
}

// Matches Stock MLX `utils.h:55-70, 327-337` (`Limits<T>::max == infinity()`) + `binary_ops.h:129-141` (`LogAddExp<bfloat16_t>`) bit-for-bit.
inline bfloat16_t qs_log1p_bf16(bfloat16_t x) {
    const float xp1 = 1.0f + static_cast<float>(x);
    if (xp1 == metal::numeric_limits<float>::infinity()) {
        return metal::numeric_limits<bfloat16_t>::infinity();
    }
    if (xp1 == 1.0f) return x;
    return bfloat16_t(static_cast<float>(x) * (metal::precise::log(xp1) / (xp1 - 1.0f)));
}

inline bfloat16_t qs_logaddexp_bf16(bfloat16_t x, bfloat16_t y) {
    const float xf = static_cast<float>(x);
    const float yf = static_cast<float>(y);
    if (metal::isnan(xf) || metal::isnan(yf)) return bfloat16_t(NAN);
    const float inf = metal::numeric_limits<float>::infinity();
    const bfloat16_t maxval = (xf >= yf) ? x : y;
    const bfloat16_t minval = (xf <= yf) ? x : y;
    if (static_cast<float>(minval) == -inf || static_cast<float>(maxval) == inf) {
        return maxval;
    }
    const bfloat16_t diff = bfloat16_t(static_cast<float>(minval) - static_cast<float>(maxval));
    const bfloat16_t ex = bfloat16_t(metal::exp(static_cast<float>(diff)));
    return bfloat16_t(static_cast<float>(maxval) + static_cast<float>(qs_log1p_bf16(ex)));
}

// ---------------------------------------------------------------------------
// 1. IsFinite (bf16, f32, f16; all unary ops run Stock MLX qs_mlx_unary.metal)
// ---------------------------------------------------------------------------
struct QsUnaryParams {
    uint total;
    uint ndim;
    uint op;
    uint is_contig;
    float aux_f;
    int aux_i;
    int shape[8];
    int64_t strides[8];
};

kernel void qs_isfinite_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    device uchar* out          [[buffer(1)]],
    constant QsUnaryParams& p  [[buffer(2)]],
    uint tid                   [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    const int64_t off = (p.is_contig != 0u) ? int64_t(tid) : qs_elem_offset(tid, p.ndim, p.shape, p.strides);
    out[tid] = uchar(metal::isfinite(float(x[off])));
}

kernel void qs_isfinite_f32(
    const device float* x     [[buffer(0)]],
    device uchar* out         [[buffer(1)]],
    constant QsUnaryParams& p [[buffer(2)]],
    uint tid                  [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    const int64_t off = (p.is_contig != 0u) ? int64_t(tid) : qs_elem_offset(tid, p.ndim, p.shape, p.strides);
    out[tid] = uchar(metal::isfinite(x[off]));
}

kernel void qs_isfinite_f16(
    const device half* x      [[buffer(0)]],
    device uchar* out         [[buffer(1)]],
    constant QsUnaryParams& p [[buffer(2)]],
    uint tid                  [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    const int64_t off = (p.is_contig != 0u) ? int64_t(tid) : qs_elem_offset(tid, p.ndim, p.shape, p.strides);
    out[tid] = uchar(metal::isfinite(float(x[off])));
}

// ---------------------------------------------------------------------------
// 2. Table-Driven Broadcasting Binary & Comparison Ops (up to 8 dims)
// ---------------------------------------------------------------------------
struct QsBinaryParams {
    uint total;
    uint ndim;
    uint op;
    uint is_contig;
    int shape[8];
    int64_t a_strides[8];
    int64_t b_strides[8];
};

// Stock calls fmod in the dtype: half has Metal's own half fmod (-6 % 3 is +0 there), bfloat16 and
// float use the float one.
template <typename T>
inline float qs_fmod(float a, float b) {
    return metal::precise::fmod(a, b);
}
template <>
inline float qs_fmod<half>(float a, float b) {
    return float(metal::fmod(half(a), half(b)));
}
// Float ops computed in float for an output stored as T. Stock's floor_divide is floor(divide(a, b)),
// so the quotient rounds to T before the floor. Remainder is stock binary_ops.h Remainder: fmod, then
// + b when the result is nonzero and differs from b in sign.
template <typename T>
inline float qs_apply_bin_f(float a, float b, uint op) {
    switch (op) {
        case 0u: return a + b;
        case 1u: return a - b;
        case 2u: return a * b;
        case 3u: return a / b;
        case 4u: return metal::floor(float(T(a / b)));
        case 5u: return qs_fmax_mlx_gt(a, b);
        case 6u: return qs_fmin_mlx_lt(a, b);
        case 7u: return qs_logaddexp(a, b);
        case 8u: return metal::precise::pow(a, b);
        case 9u: {
            float r = qs_fmod<T>(a, b);
            if (r != 0 && (r < 0) != (b < 0)) {
                r += b;
            }
            return r;
        }
        default: return NAN;
    }
}

inline void qs_decode_bcast2(
    uint tid,
    constant QsBinaryParams& p,
    thread int64_t& oa,
    thread int64_t& ob) {
    if (p.is_contig != 0u) {
        oa = int64_t(tid);
        ob = int64_t(tid);
        return;
    }
    uint rem = tid;
    oa = 0;
    ob = 0;
    for (int d = int(p.ndim) - 1; d >= 0; --d) {
        const uint dim = uint(p.shape[d]);
        const uint idx = rem % dim;
        rem /= dim;
        oa += int64_t(idx) * p.a_strides[d];
        ob += int64_t(idx) * p.b_strides[d];
    }
}

kernel void qs_bin_bf16(
    const device bfloat16_t* a [[buffer(0)]],
    const device bfloat16_t* b [[buffer(1)]],
    device bfloat16_t* out     [[buffer(2)]],
    constant QsBinaryParams& p [[buffer(3)]],
    uint tid                   [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    int64_t oa, ob;
    qs_decode_bcast2(tid, p, oa, ob);
    const bfloat16_t va = a[oa];
    const bfloat16_t vb = b[ob];
    if (p.op == 5u) {
        out[tid] = qs_fmax_mlx_gt_bf16(va, vb);
    } else if (p.op == 6u) {
        out[tid] = qs_fmin_mlx_lt_bf16(va, vb);
    } else if (p.op == 7u) {
        out[tid] = qs_logaddexp_bf16(va, vb);
    } else {
        out[tid] = bfloat16_t(qs_apply_bin_f<bfloat16_t>(float(va), float(vb), p.op));
    }
}

struct QsBinBf16BcastV8Params {
    uint cols_v8;
    uint outer_rows;
    uint outer_ndim;
    uint op;
    uint a_stride_last;
    uint b_stride_last;
    int shape[8];
    int64_t a_strides[8];
    int64_t b_strides[8];
};

// 128-bit coalesced (8 bfloat16/thread) binary op for contiguous or row/col broadcast bf16.
// Runs the exact same per-lane float math as qs_bin_bf16 -> 0-ULP bit-exact.
kernel void qs_bin_bf16_bcast_v8(
    const device bfloat16_t* a         [[buffer(0)]],
    const device bfloat16_t* b         [[buffer(1)]],
    device bfloat16_t* out             [[buffer(2)]],
    constant QsBinBf16BcastV8Params& p [[buffer(3)]],
    uint2 gid                          [[thread_position_in_grid]]) {
    const uint col_v8 = gid.x;
    const uint row = gid.y;
    if (col_v8 >= p.cols_v8 || row >= p.outer_rows) return;

    uint rem = row;
    int64_t oa_row = 0;
    int64_t ob_row = 0;
    for (int d = int(p.outer_ndim) - 1; d >= 0; --d) {
        const uint dim = uint(p.shape[d]);
        const uint idx = rem % dim;
        rem /= dim;
        oa_row += int64_t(idx) * p.a_strides[d];
        ob_row += int64_t(idx) * p.b_strides[d];
    }

    const int64_t col8 = int64_t(col_v8) * 8;
    vec<bfloat16_t, 4> a0, a1, b0, b1;
    if (p.a_stride_last != 0u) {
        a0 = *(const device vec<bfloat16_t, 4>*)(a + oa_row + col8);
        a1 = *(const device vec<bfloat16_t, 4>*)(a + oa_row + col8 + 4);
    } else {
        const bfloat16_t av = a[oa_row];
        a0 = vec<bfloat16_t, 4>(av);
        a1 = vec<bfloat16_t, 4>(av);
    }
    if (p.b_stride_last != 0u) {
        b0 = *(const device vec<bfloat16_t, 4>*)(b + ob_row + col8);
        b1 = *(const device vec<bfloat16_t, 4>*)(b + ob_row + col8 + 4);
    } else {
        const bfloat16_t bv = b[ob_row];
        b0 = vec<bfloat16_t, 4>(bv);
        b1 = vec<bfloat16_t, 4>(bv);
    }

    vec<bfloat16_t, 4> r0, r1;
    if (p.op == 5u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            r0[i] = qs_fmax_mlx_gt_bf16(a0[i], b0[i]);
            r1[i] = qs_fmax_mlx_gt_bf16(a1[i], b1[i]);
        }
    } else if (p.op == 6u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            r0[i] = qs_fmin_mlx_lt_bf16(a0[i], b0[i]);
            r1[i] = qs_fmin_mlx_lt_bf16(a1[i], b1[i]);
        }
    } else if (p.op == 7u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            r0[i] = qs_logaddexp_bf16(a0[i], b0[i]);
            r1[i] = qs_logaddexp_bf16(a1[i], b1[i]);
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            r0[i] = bfloat16_t(qs_apply_bin_f<bfloat16_t>(float(a0[i]), float(b0[i]), p.op));
            r1[i] = bfloat16_t(qs_apply_bin_f<bfloat16_t>(float(a1[i]), float(b1[i]), p.op));
        }
    }
    const uint64_t out_off = (uint64_t(row) * uint64_t(p.cols_v8) + uint64_t(col_v8)) * 8ul;
    *(device vec<bfloat16_t, 4>*)(out + out_off) = r0;
    *(device vec<bfloat16_t, 4>*)(out + out_off + 4ul) = r1;
}

kernel void qs_bin_f32(
    const device float* a      [[buffer(0)]],
    const device float* b      [[buffer(1)]],
    device float* out          [[buffer(2)]],
    constant QsBinaryParams& p [[buffer(3)]],
    uint tid                   [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    int64_t oa, ob;
    qs_decode_bcast2(tid, p, oa, ob);
    out[tid] = qs_apply_bin_f<float>(a[oa], b[ob], p.op);
}

kernel void qs_bin_f16(
    const device half* a       [[buffer(0)]],
    const device half* b       [[buffer(1)]],
    device half* out           [[buffer(2)]],
    constant QsBinaryParams& p [[buffer(3)]],
    uint tid                   [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    int64_t oa, ob;
    qs_decode_bcast2(tid, p, oa, ob);
    if (p.op == 5u) {
        out[tid] = as_type<half>(qs_fmax_mlx_gt_f16_bits(as_type<ushort>(a[oa]), as_type<ushort>(b[ob])));
        return;
    }
    if (p.op == 6u) {
        out[tid] = as_type<half>(qs_fmin_mlx_lt_f16_bits(as_type<ushort>(a[oa]), as_type<ushort>(b[ob])));
        return;
    }
    out[tid] = half(qs_apply_bin_f<half>(float(a[oa]), float(b[ob]), p.op));
}

// Integer and bool binary ops: stock MLX's binary_ops.h functors, computed in the output dtype T.
// The expressions are stock's, with no guards of our own, so a divisor of 0, INT_MIN / -1, an
// overflowing power and a shift count outside [0, bits) give stock's bits on the same GPU. Op codes
// follow runBinaryOp; divide (3) and logaddexp (7) never come here, their result is a float.
template <typename T>
inline metal::enable_if_t<metal::is_signed_v<T>, T> qs_int_floor_divide(T x, T y) {
    auto q = x / y;
    if (x % y != 0 && (x < 0) != (y < 0)) {
        q -= 1;
    }
    return q;
}
template <typename T>
inline metal::enable_if_t<!metal::is_signed_v<T>, T> qs_int_floor_divide(T x, T y) {
    return x / y;
}
template <typename T>
inline metal::enable_if_t<metal::is_signed_v<T>, T> qs_int_remainder(T x, T y) {
    auto r = x % y;
    if (r != 0 && (r < 0 != y < 0)) {
        r += y;
    }
    return r;
}
template <typename T>
inline metal::enable_if_t<!metal::is_signed_v<T>, T> qs_int_remainder(T x, T y) {
    return x % y;
}
template <typename T>
inline T qs_int_power(T base, T exp) {
    T res = 1;
    // Stock: undefined to raise an integer to a negative power; it returns 0.
    if (exp < 0) {
        return 0;
    }
    while (exp) {
        if (exp & 1) {
            res *= base;
        }
        exp >>= 1;
        base *= base;
    }
    return res;
}
template <typename T>
inline T qs_apply_bin_int(T x, T y, uint op) {
    switch (op) {
        case 0u: return x + y;
        case 1u: return x - y;
        case 2u: return x * y;
        case 4u: return qs_int_floor_divide(x, y);
        case 5u: return metal::max(x, y);
        case 6u: return metal::min(x, y);
        case 8u: return qs_int_power(x, y);
        case 9u: return qs_int_remainder(x, y);
        case 10u: return x & y;
        case 11u: return x ^ y;
        case 12u: {
            auto valid = y >= 0 && y < static_cast<T>(sizeof(T) * 8);
            return valid ? x << y : T(0);
        }
        case 13u: {
            auto valid = y >= 0 && y < static_cast<T>(sizeof(T) * 8);
            return valid ? x >> y : (x < 0) ? T(-1) : T(0);
        }
        case 14u: return x | y;
        default: return T(0);
    }
}
template <typename T>
inline void qs_bin_int(const device T* a, const device T* b, device T* out, constant QsBinaryParams& p, uint tid) {
    if (tid >= p.total) return;
    int64_t oa, ob;
    qs_decode_bcast2(tid, p, oa, ob);
    out[tid] = qs_apply_bin_int(a[oa], b[ob], p.op);
}
kernel void qs_bin_bool(const device bool* a [[buffer(0)]], const device bool* b [[buffer(1)]], device bool* out [[buffer(2)]], constant QsBinaryParams& p [[buffer(3)]], uint tid [[thread_position_in_grid]]) { qs_bin_int(a, b, out, p, tid); }
kernel void qs_bin_u8(const device uchar* a [[buffer(0)]], const device uchar* b [[buffer(1)]], device uchar* out [[buffer(2)]], constant QsBinaryParams& p [[buffer(3)]], uint tid [[thread_position_in_grid]]) { qs_bin_int(a, b, out, p, tid); }
kernel void qs_bin_i8(const device char* a [[buffer(0)]], const device char* b [[buffer(1)]], device char* out [[buffer(2)]], constant QsBinaryParams& p [[buffer(3)]], uint tid [[thread_position_in_grid]]) { qs_bin_int(a, b, out, p, tid); }
kernel void qs_bin_u16(const device ushort* a [[buffer(0)]], const device ushort* b [[buffer(1)]], device ushort* out [[buffer(2)]], constant QsBinaryParams& p [[buffer(3)]], uint tid [[thread_position_in_grid]]) { qs_bin_int(a, b, out, p, tid); }
kernel void qs_bin_i16(const device short* a [[buffer(0)]], const device short* b [[buffer(1)]], device short* out [[buffer(2)]], constant QsBinaryParams& p [[buffer(3)]], uint tid [[thread_position_in_grid]]) { qs_bin_int(a, b, out, p, tid); }
kernel void qs_bin_i32(const device int* a [[buffer(0)]], const device int* b [[buffer(1)]], device int* out [[buffer(2)]], constant QsBinaryParams& p [[buffer(3)]], uint tid [[thread_position_in_grid]]) { qs_bin_int(a, b, out, p, tid); }
kernel void qs_bin_u32(const device uint* a [[buffer(0)]], const device uint* b [[buffer(1)]], device uint* out [[buffer(2)]], constant QsBinaryParams& p [[buffer(3)]], uint tid [[thread_position_in_grid]]) { qs_bin_int(a, b, out, p, tid); }
kernel void qs_bin_i64(const device long* a [[buffer(0)]], const device long* b [[buffer(1)]], device long* out [[buffer(2)]], constant QsBinaryParams& p [[buffer(3)]], uint tid [[thread_position_in_grid]]) { qs_bin_int(a, b, out, p, tid); }
kernel void qs_bin_u64(const device ulong* a [[buffer(0)]], const device ulong* b [[buffer(1)]], device ulong* out [[buffer(2)]], constant QsBinaryParams& p [[buffer(3)]], uint tid [[thread_position_in_grid]]) { qs_bin_int(a, b, out, p, tid); }

inline bool qs_apply_cmp_f(float a, float b, uint op) {
    switch (op) {
        case 0u: return a == b;
        case 1u: return a > b;
        case 2u: return a >= b;
        case 3u: return a < b;
        case 4u: return a <= b;
        case 5u: return a != b;
        case 6u: return (a == b) || (metal::isnan(a) && metal::isnan(b)); // equal_nan
        default: return false;
    }
}

kernel void qs_cmp_bf16(
    const device bfloat16_t* a [[buffer(0)]],
    const device bfloat16_t* b [[buffer(1)]],
    device uchar* out          [[buffer(2)]],
    constant QsBinaryParams& p [[buffer(3)]],
    uint tid                   [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    int64_t oa, ob;
    qs_decode_bcast2(tid, p, oa, ob);
    out[tid] = uchar(qs_apply_cmp_f(float(a[oa]), float(b[ob]), p.op));
}

kernel void qs_cmp_f32(
    const device float* a      [[buffer(0)]],
    const device float* b      [[buffer(1)]],
    device uchar* out          [[buffer(2)]],
    constant QsBinaryParams& p [[buffer(3)]],
    uint tid                   [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    int64_t oa, ob;
    qs_decode_bcast2(tid, p, oa, ob);
    out[tid] = uchar(qs_apply_cmp_f(a[oa], b[ob], p.op));
}

kernel void qs_cmp_f16(
    const device half* a       [[buffer(0)]],
    const device half* b       [[buffer(1)]],
    device uchar* out          [[buffer(2)]],
    constant QsBinaryParams& p [[buffer(3)]],
    uint tid                   [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    int64_t oa, ob;
    qs_decode_bcast2(tid, p, oa, ob);
    out[tid] = uchar(qs_apply_cmp_f(float(a[oa]), float(b[ob]), p.op));
}

kernel void qs_cmp_i32(
    const device int* a        [[buffer(0)]],
    const device int* b        [[buffer(1)]],
    device uchar* out          [[buffer(2)]],
    constant QsBinaryParams& p [[buffer(3)]],
    uint tid                   [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    int64_t oa, ob;
    qs_decode_bcast2(tid, p, oa, ob);
    const int x = a[oa], y = b[ob];
    bool r = false;
    switch (p.op) {
        case 0u: case 6u: r = (x == y); break;
        case 1u: r = (x > y); break;
        case 2u: r = (x >= y); break;
        case 3u: r = (x < y); break;
        case 4u: r = (x <= y); break;
        case 5u: r = (x != y); break;
        default: break;
    }
    out[tid] = uchar(r);
}

kernel void qs_cmp_u32(
    const device uint* a       [[buffer(0)]],
    const device uint* b       [[buffer(1)]],
    device uchar* out          [[buffer(2)]],
    constant QsBinaryParams& p [[buffer(3)]],
    uint tid                   [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    int64_t oa, ob;
    qs_decode_bcast2(tid, p, oa, ob);
    const uint x = a[oa], y = b[ob];
    bool r = false;
    switch (p.op) {
        case 0u: case 6u: r = (x == y); break;
        case 1u: r = (x > y); break;
        case 2u: r = (x >= y); break;
        case 3u: r = (x < y); break;
        case 4u: r = (x <= y); break;
        case 5u: r = (x != y); break;
        default: break;
    }
    out[tid] = uchar(r);
}

kernel void qs_cmp_i64(
    const device int64_t* a    [[buffer(0)]],
    const device int64_t* b    [[buffer(1)]],
    device uchar* out          [[buffer(2)]],
    constant QsBinaryParams& p [[buffer(3)]],
    uint tid                   [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    int64_t oa, ob;
    qs_decode_bcast2(tid, p, oa, ob);
    const int64_t x = a[oa], y = b[ob];
    bool r = false;
    switch (p.op) {
        case 0u: case 6u: r = (x == y); break;
        case 1u: r = (x > y); break;
        case 2u: r = (x >= y); break;
        case 3u: r = (x < y); break;
        case 4u: r = (x <= y); break;
        case 5u: r = (x != y); break;
        default: break;
    }
    out[tid] = uchar(r);
}

kernel void qs_cmp_u64(
    const device uint64_t* a   [[buffer(0)]],
    const device uint64_t* b   [[buffer(1)]],
    device uchar* out          [[buffer(2)]],
    constant QsBinaryParams& p [[buffer(3)]],
    uint tid                   [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    int64_t oa, ob;
    qs_decode_bcast2(tid, p, oa, ob);
    const uint64_t x = a[oa], y = b[ob];
    bool r = false;
    switch (p.op) {
        case 0u: case 6u: r = (x == y); break;
        case 1u: r = (x > y); break;
        case 2u: r = (x >= y); break;
        case 3u: r = (x < y); break;
        case 4u: r = (x <= y); break;
        case 5u: r = (x != y); break;
        default: break;
    }
    out[tid] = uchar(r);
}

kernel void qs_cmp_u8(
    const device uchar* a      [[buffer(0)]],
    const device uchar* b      [[buffer(1)]],
    device uchar* out          [[buffer(2)]],
    constant QsBinaryParams& p [[buffer(3)]],
    uint tid                   [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    int64_t oa, ob;
    qs_decode_bcast2(tid, p, oa, ob);
    const uchar x = a[oa], y = b[ob];
    bool r = false;
    switch (p.op) {
        case 0u: case 6u: r = (x == y); break;
        case 1u: r = (x > y); break;
        case 2u: r = (x >= y); break;
        case 3u: r = (x < y); break;
        case 4u: r = (x <= y); break;
        case 5u: r = (x != y); break;
        default: break;
    }
    out[tid] = uchar(r);
}

kernel void qs_logical_bool(
    const device uchar* a      [[buffer(0)]],
    const device uchar* b      [[buffer(1)]],
    device uchar* out          [[buffer(2)]],
    constant QsBinaryParams& p [[buffer(3)]],
    uint tid                   [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    int64_t oa, ob;
    qs_decode_bcast2(tid, p, oa, ob);
    const bool x = (a[oa] != 0u);
    const bool y = (b[ob] != 0u);
    bool r = false;
    if (p.op == 0u) r = x && y;
    else if (p.op == 1u) r = x || y;
    else r = (x != y);
    out[tid] = uchar(r);
}

// ---------------------------------------------------------------------------
// 4. Universal Strided Type Cast (`qs_cast_any`) covering all 12 QsDTypes
//    DType enum matches `types.zig`:
//    0=bool, 1=u8, 2=u16, 3=u32, 4=u64, 5=i8, 6=i16, 7=i32, 8=i64, 9=f16, 10=f32, 11=bf16
// ---------------------------------------------------------------------------
struct QsCastAnyParams {
    uint total;
    uint ndim;
    uint src_dt;
    uint dst_dt;
    uint is_contig;
    uint _pad;
    int shape[8];
    int64_t strides[8];
};

kernel void qs_cast_any(
    const device uchar* src     [[buffer(0)]],
    device uchar* dst           [[buffer(1)]],
    constant QsCastAnyParams& p [[buffer(2)]],
    uint tid                    [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    const int64_t off = (p.is_contig != 0u) ? int64_t(tid) : qs_elem_offset(tid, p.ndim, p.shape, p.strides);
    float vf = 0.0f;
    int64_t vi = 0;
    uint64_t vu = 0;
    bool is_signed = false;
    bool is_float = false;

    switch (p.src_dt) {
        case 0u: vu = (src[off] != 0u) ? 1ul : 0ul; vf = float(vu); vi = int64_t(vu); break;
        case 1u: vu = uint64_t(src[off]); vf = float(vu); vi = int64_t(vu); break;
        case 2u: vu = uint64_t((reinterpret_cast<const device ushort*>(src))[off]); vf = float(vu); vi = int64_t(vu); break;
        case 3u: vu = uint64_t((reinterpret_cast<const device uint*>(src))[off]); vf = float(vu); vi = int64_t(vu); break;
        case 4u: vu = (reinterpret_cast<const device uint64_t*>(src))[off]; vf = float(vu); vi = int64_t(vu); break;
        case 5u: vi = int64_t((reinterpret_cast<const device char*>(src))[off]); vf = float(vi); vu = uint64_t(vi); is_signed = true; break;
        case 6u: vi = int64_t((reinterpret_cast<const device short*>(src))[off]); vf = float(vi); vu = uint64_t(vi); is_signed = true; break;
        case 7u: vi = int64_t((reinterpret_cast<const device int*>(src))[off]); vf = float(vi); vu = uint64_t(vi); is_signed = true; break;
        case 8u: vi = (reinterpret_cast<const device int64_t*>(src))[off]; vf = float(vi); vu = uint64_t(vi); is_signed = true; break;
        case 9u: vf = float((reinterpret_cast<const device half*>(src))[off]); vi = int64_t(vf); vu = uint64_t(vi); is_float = true; break;
        case 10u: vf = (reinterpret_cast<const device float*>(src))[off]; vi = int64_t(vf); vu = uint64_t(vi); is_float = true; break;
        case 11u: vf = float((reinterpret_cast<const device bfloat16_t*>(src))[off]); vi = int64_t(vf); vu = uint64_t(vi); is_float = true; break;
        default: break;
    }

    switch (p.dst_dt) {
        case 0u: dst[tid] = uchar(is_float ? (vf != 0.0f) : (is_signed ? (vi != 0) : (vu != 0ul))); break;
        case 1u: dst[tid] = is_float ? uchar(vf) : uchar(vu); break;
        case 2u: (reinterpret_cast<device ushort*>(dst))[tid] = is_float ? ushort(vf) : ushort(vu); break;
        case 3u: (reinterpret_cast<device uint*>(dst))[tid] = is_float ? uint(vf) : uint(vu); break;
        case 4u: (reinterpret_cast<device uint64_t*>(dst))[tid] = is_float ? uint64_t(vf) : vu; break;
        case 5u: (reinterpret_cast<device char*>(dst))[tid] = is_float ? char(vf) : char(vi); break;
        case 6u: (reinterpret_cast<device short*>(dst))[tid] = is_float ? short(vf) : short(vi); break;
        case 7u: (reinterpret_cast<device int*>(dst))[tid] = is_float ? int(vf) : int(vi); break;
        case 8u: (reinterpret_cast<device int64_t*>(dst))[tid] = is_float ? int64_t(vf) : vi; break;
        case 9u: (reinterpret_cast<device half*>(dst))[tid] = half(vf); break;
        case 10u: (reinterpret_cast<device float*>(dst))[tid] = vf; break;
        case 11u: (reinterpret_cast<device bfloat16_t*>(dst))[tid] = bfloat16_t(vf); break;
        default: break;
    }
}

struct QsStrided64Params {
    uint total;
    uint ndim;
    int shape[8];
    int64_t strides[8];
};

kernel void qs_copy_strided_u64(
    const device uint64_t* src       [[buffer(0)]],
    device uint64_t* dst             [[buffer(1)]],
    constant QsStrided64Params& p    [[buffer(2)]],
    uint tid                         [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    dst[tid] = src[qs_elem_offset(tid, p.ndim, p.shape, p.strides)];
}

