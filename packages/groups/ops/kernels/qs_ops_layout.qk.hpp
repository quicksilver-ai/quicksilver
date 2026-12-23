// SPDX-License-Identifier: Apache-2.0
// Single-owner foundation elementwise/sigmoid/slice-update/kv-append/concat-place/strided-copy kernels
// (migrated verbatim from src/metal/qs_ops.metal).
#include "qs_kernel.h"
#include <metal_stdlib>
#include <metal_math>

using namespace metal;

typedef bfloat bfloat16_t;
typedef half float16_t;

// ---------------------------------------------------------------------------
// 7. Elementwise & Buffer Utility Kernels (add, mul, silu_mul, fill)
// ---------------------------------------------------------------------------
struct QsElemParams {
    uint count;
    uint op;     // 0=add, 1=mul, 2=silu_mul
    float val_f;
    uint val_u;
};

inline float qs_ops_safe_sigmoid(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + metal::exp(-x));
    const float ex = metal::exp(x);
    return ex / (1.0f + ex);
}

// Native bfloat contiguous add/mul (0 runtime float->bfloat fptrunc, matching Stock MLX vv_Add/vv_Multiply).
kernel void qs_elemwise_bf16(
    const device bfloat16_t* a [[buffer(0)]],
    const device bfloat16_t* b [[buffer(1)]],
    device bfloat16_t* out     [[buffer(2)]],
    constant QsElemParams& p   [[buffer(3)]],
    uint tid                   [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    const bfloat16_t va = a[tid];
    const bfloat16_t vb = b[tid];
    out[tid] = (p.op == 0u) ? (va + vb) : (va * vb);
}

// Native-only fused silu_mul (scalar fallback; matches main's fa * qs_ops_safe_sigmoid(fa)).
kernel void qs_elemwise_gate_mul_bf16(
    const device bfloat16_t* a [[buffer(0)]],
    const device bfloat16_t* b [[buffer(1)]],
    device bfloat16_t* out     [[buffer(2)]],
    constant QsElemParams& p   [[buffer(3)]],
    uint tid                   [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    const float fa = float(a[tid]);
    const float s = (fa < -80.0f) ? 0.0f : (fa * qs_ops_safe_sigmoid(fa));
    out[tid] = bfloat16_t(s * float(b[tid]));
}

// 128-bit coalesced (8 bfloat16/thread) contiguous elementwise add/mul in native bfloat (0 fptrunc).
kernel void qs_elemwise_bf16_v8(
    const device bfloat16_t* a [[buffer(0)]],
    const device bfloat16_t* b [[buffer(1)]],
    device bfloat16_t* out     [[buffer(2)]],
    constant QsElemParams& p   [[buffer(3)]],
    uint tid                   [[thread_position_in_grid]]) {
    const uint base = tid * 8u;
    if (base >= p.count) return;
    if (p.count - base >= 8u) {
        const vec<bfloat16_t, 4> a0 = *(const device vec<bfloat16_t, 4>*)(a + base);
        const vec<bfloat16_t, 4> a1 = *(const device vec<bfloat16_t, 4>*)(a + base + 4u);
        const vec<bfloat16_t, 4> b0 = *(const device vec<bfloat16_t, 4>*)(b + base);
        const vec<bfloat16_t, 4> b1 = *(const device vec<bfloat16_t, 4>*)(b + base + 4u);
        const vec<bfloat16_t, 4> r0 = (p.op == 0u) ? (a0 + b0) : (a0 * b0);
        const vec<bfloat16_t, 4> r1 = (p.op == 0u) ? (a1 + b1) : (a1 * b1);
        *(device vec<bfloat16_t, 4>*)(out + base) = r0;
        *(device vec<bfloat16_t, 4>*)(out + base + 4u) = r1;
    } else {
        for (uint idx = base; idx < p.count; ++idx) {
            const bfloat16_t va = a[idx];
            const bfloat16_t vb = b[idx];
            out[idx] = (p.op == 0u) ? (va + vb) : (va * vb);
        }
    }
}

// 128-bit coalesced (8 bfloat16/thread) native-only fused silu_mul (matches main's fa * qs_ops_safe_sigmoid(fa)).
kernel void qs_elemwise_gate_mul_bf16_v8(
    const device bfloat16_t* a [[buffer(0)]],
    const device bfloat16_t* b [[buffer(1)]],
    device bfloat16_t* out     [[buffer(2)]],
    constant QsElemParams& p   [[buffer(3)]],
    uint tid                   [[thread_position_in_grid]]) {
    const uint base = tid * 8u;
    if (base >= p.count) return;
    if (p.count - base >= 8u) {
        const vec<bfloat16_t, 4> a0 = *(const device vec<bfloat16_t, 4>*)(a + base);
        const vec<bfloat16_t, 4> a1 = *(const device vec<bfloat16_t, 4>*)(a + base + 4u);
        const vec<bfloat16_t, 4> b0 = *(const device vec<bfloat16_t, 4>*)(b + base);
        const vec<bfloat16_t, 4> b1 = *(const device vec<bfloat16_t, 4>*)(b + base + 4u);
        vec<bfloat16_t, 4> r0, r1;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            const float fa0 = float(a0[i]);
            const float s0 = (fa0 < -80.0f) ? 0.0f : (fa0 * qs_ops_safe_sigmoid(fa0));
            r0[i] = bfloat16_t(s0 * float(b0[i]));
            const float fa1 = float(a1[i]);
            const float s1 = (fa1 < -80.0f) ? 0.0f : (fa1 * qs_ops_safe_sigmoid(fa1));
            r1[i] = bfloat16_t(s1 * float(b1[i]));
        }
        *(device vec<bfloat16_t, 4>*)(out + base) = r0;
        *(device vec<bfloat16_t, 4>*)(out + base + 4u) = r1;
    } else {
        for (uint idx = base; idx < p.count; ++idx) {
            const float fa = float(a[idx]);
            const float s = (fa < -80.0f) ? 0.0f : (fa * qs_ops_safe_sigmoid(fa));
            out[idx] = bfloat16_t(s * float(b[idx]));
        }
    }
}

kernel void qs_sigmoid_bf16(
    const device bfloat16_t* src [[buffer(0)]],
    device bfloat16_t* dst       [[buffer(1)]],
    constant QsElemParams& p     [[buffer(2)]],
    uint tid                     [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    const float v = float(src[tid]);
    dst[tid] = bfloat16_t(qs_ops_safe_sigmoid(v));
}

// Exact MLX `Sigmoid<bfloat16_t>` bit-for-bit across all 65,536 BF16 bit patterns (incl. NaN/Inf).
kernel void qs_sigmoid_mlx_bf16(
    const device bfloat16_t* src [[buffer(0)]],
    device bfloat16_t* dst       [[buffer(1)]],
    constant QsElemParams& p     [[buffer(2)]],
    uint tid                     [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    const bfloat16_t x = src[tid];
    const bfloat16_t ax = bfloat16_t(metal::fabs(float(x)));
    const bfloat16_t ex = bfloat16_t(metal::precise::exp(float(ax)));
    const bfloat16_t den = bfloat16_t(1.0f + float(ex));
    const bfloat16_t y = bfloat16_t(1.0f / float(den));
    dst[tid] = (float(x) < 0.0f) ? y : bfloat16_t(1.0f - float(y));
}

kernel void qs_ops_sigmoid_f32(
    const device float* src  [[buffer(0)]],
    device float* dst        [[buffer(1)]],
    constant QsElemParams& p [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    dst[tid] = qs_ops_safe_sigmoid(src[tid]);
}

kernel void qs_sigmoid_mlx_f32(
    const device float* src  [[buffer(0)]],
    device float* dst        [[buffer(1)]],
    constant QsElemParams& p [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    const float x = src[tid];
    const float tail = 1.f / (1.f + metal::precise::exp(abs(x)));
    dst[tid] = x < 0.f ? tail : 1.f - tail;
}

struct QsStridedCopyParams {
    uint total;
    uint ndim;
    int shape[8];
    int64_t strides[8];
};

struct QsBcastElemParams {
    uint total;
    uint ndim;
    uint op; // 0=add, 1=mul, 2=silu_mul, 3=sub, 4=div
    uint _pad;
    int shape[8];
    int64_t a_strides[8];
    int64_t b_strides[8];
};

inline float qs_apply_elem(float fa, float fb, uint op) {
    if (op == 0u) return fa + fb;
    if (op == 1u) return fa * fb;
    if (op == 2u) return ((fa < -80.0f) ? 0.0f : (fa * qs_ops_safe_sigmoid(fa))) * fb;
    if (op == 3u) return fa - fb;
    return fa / fb;
}

// Native bfloat broadcast add/mul/sub/div (0 runtime float->bfloat fptrunc).
kernel void qs_elemwise_bcast_bf16(
    const device bfloat16_t* a       [[buffer(0)]],
    const device bfloat16_t* b       [[buffer(1)]],
    device bfloat16_t* out           [[buffer(2)]],
    constant QsBcastElemParams& p    [[buffer(3)]],
    uint tid                         [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    uint rem = tid;
    int64_t oa = 0;
    int64_t ob = 0;
    for (int d = int(p.ndim) - 1; d >= 0; --d) {
        const uint dim = uint(p.shape[d]);
        const uint idx = rem % dim;
        rem /= dim;
        oa += int64_t(idx) * p.a_strides[d];
        ob += int64_t(idx) * p.b_strides[d];
    }
    const bfloat16_t va = a[oa];
    const bfloat16_t vb = b[ob];
    if (p.op == 0u) out[tid] = va + vb;
    else if (p.op == 1u) out[tid] = va * vb;
    else if (p.op == 3u) out[tid] = va - vb;
    else out[tid] = va / vb;
}

// Native-only broadcast fused silu_mul (matches main's fa * qs_ops_safe_sigmoid(fa)).
kernel void qs_elemwise_bcast_gate_mul_bf16(
    const device bfloat16_t* a       [[buffer(0)]],
    const device bfloat16_t* b       [[buffer(1)]],
    device bfloat16_t* out           [[buffer(2)]],
    constant QsBcastElemParams& p    [[buffer(3)]],
    uint tid                         [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    uint rem = tid;
    int64_t oa = 0;
    int64_t ob = 0;
    for (int d = int(p.ndim) - 1; d >= 0; --d) {
        const uint dim = uint(p.shape[d]);
        const uint idx = rem % dim;
        rem /= dim;
        oa += int64_t(idx) * p.a_strides[d];
        ob += int64_t(idx) * p.b_strides[d];
    }
    const float fa = float(a[oa]);
    const float s = (fa < -80.0f) ? 0.0f : (fa * qs_ops_safe_sigmoid(fa));
    out[tid] = bfloat16_t(s * float(b[ob]));
}

kernel void qs_elemwise_bcast_f32(
    const device float* a            [[buffer(0)]],
    const device float* b            [[buffer(1)]],
    device float* out                [[buffer(2)]],
    constant QsBcastElemParams& p    [[buffer(3)]],
    uint tid                         [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    uint rem = tid;
    int64_t oa = 0;
    int64_t ob = 0;
    for (int d = int(p.ndim) - 1; d >= 0; --d) {
        const uint dim = uint(p.shape[d]);
        const uint idx = rem % dim;
        rem /= dim;
        oa += int64_t(idx) * p.a_strides[d];
        ob += int64_t(idx) * p.b_strides[d];
    }
    out[tid] = qs_apply_elem(a[oa], b[ob], p.op);
}

// ---------------------------------------------------------------------------
// 12. In-Place Slice Update (`qs_slice_update_*`) & KV Append (`qs_kv_append_bf16`)
//     Vectorized 128-bit `uint4` fast path when inner bytes and row strides are 16B-aligned.
// ---------------------------------------------------------------------------
struct QsSliceUpdateParams {
    uint total;
    uint ndim;
    uint inner_len;
    uint outer_rows;
    int upd_shape[8];
    int starts[8];
    int64_t upd_strides[8];
    int64_t dst_strides[8];
};

kernel void qs_slice_update_vec16(
    const device uint4* update       [[buffer(0)]],
    device uint4* dst                [[buffer(1)]],
    constant QsSliceUpdateParams& p  [[buffer(2)]],
    uint2 gid                        [[thread_position_in_grid]]) {
    const uint vx = gid.x;
    const uint row = gid.y;
    if (vx >= p.inner_len || row >= p.outer_rows) return;

    uint rem = row;
    int64_t src_off = int64_t(vx);
    int64_t dst_off = int64_t(p.starts[p.ndim - 1u]) + int64_t(vx);
    for (int d = int(p.ndim) - 2; d >= 0; --d) {
        const uint dim = uint(p.upd_shape[d]);
        const uint idx = rem % dim;
        rem /= dim;
        src_off += int64_t(idx) * p.upd_strides[d];
        dst_off += (int64_t(idx) + int64_t(p.starts[d])) * p.dst_strides[d];
    }
    dst[dst_off] = update[src_off];
}

template <typename T>
inline void qs_slice_update_scalar_impl(
    const device T* update,
    device T* dst,
    constant QsSliceUpdateParams& p,
    uint tid) {
    if (tid >= p.total) return;
    uint rem = tid;
    int64_t src_off = 0;
    int64_t dst_off = 0;
    for (int d = int(p.ndim) - 1; d >= 0; --d) {
        const uint dim = uint(p.upd_shape[d]);
        const uint idx = rem % dim;
        rem /= dim;
        src_off += int64_t(idx) * p.upd_strides[d];
        dst_off += (int64_t(idx) + int64_t(p.starts[d])) * p.dst_strides[d];
    }
    dst[dst_off] = update[src_off];
}

kernel void qs_slice_update_u8(
    const device uchar* update      [[buffer(0)]],
    device uchar* dst               [[buffer(1)]],
    constant QsSliceUpdateParams& p [[buffer(2)]],
    uint tid                        [[thread_position_in_grid]]) {
    qs_slice_update_scalar_impl(update, dst, p, tid);
}

kernel void qs_slice_update_u16(
    const device ushort* update     [[buffer(0)]],
    device ushort* dst              [[buffer(1)]],
    constant QsSliceUpdateParams& p [[buffer(2)]],
    uint tid                        [[thread_position_in_grid]]) {
    qs_slice_update_scalar_impl(update, dst, p, tid);
}

kernel void qs_slice_update_u32(
    const device uint* update       [[buffer(0)]],
    device uint* dst                [[buffer(1)]],
    constant QsSliceUpdateParams& p [[buffer(2)]],
    uint tid                        [[thread_position_in_grid]]) {
    qs_slice_update_scalar_impl(update, dst, p, tid);
}

struct QsKvAppendParams {
    uint B;
    uint HKV;
    uint S_new;
    uint D;
    uint step;
    uint _pad;
    ulong src_sb;
    ulong src_sh;
    ulong src_ss;
    ulong dst_sb;
    ulong dst_sh;
    ulong dst_ss;
};

// Shape-optimized in-place KV append: [B, HKV, S_new, D] -> [B, HKV, Cap, D] at step offset.
// Grid: (ceil(D/8), S_new, B * HKV) — eliminates 4x per-thread integer div/mod on S_new and HKV.
kernel void qs_kv_append_bf16(
    const device bfloat16_t* src   [[buffer(0)]],
    device bfloat16_t* dst         [[buffer(1)]],
    constant QsKvAppendParams& p   [[buffer(2)]],
    uint3 gid                      [[thread_position_in_grid]]) {
    const uint d_base = gid.x * 8u;
    const uint s = gid.y;
    const uint bh = gid.z;
    if (s >= p.S_new || d_base >= p.D || bh >= p.B * p.HKV) return;

    const uint h = (p.B == 1u) ? bh : (bh % p.HKV);
    const uint b = (p.B == 1u) ? 0u : (bh / p.HKV);

    const device bfloat16_t* sp = src + (size_t(b) * size_t(p.src_sb) + size_t(h) * size_t(p.src_sh) + size_t(s) * size_t(p.src_ss)) + d_base;
    device bfloat16_t* dp = dst + (size_t(b) * size_t(p.dst_sb) + size_t(h) * size_t(p.dst_sh) + size_t(p.step + s) * size_t(p.dst_ss)) + d_base;

    if (d_base + 8u <= p.D &&
        ((reinterpret_cast<ulong>(sp) & 15ul) == 0ul) &&
        ((reinterpret_cast<ulong>(dp) & 15ul) == 0ul)) {
        *(device uint4*)dp = *(const device uint4*)sp;
    } else {
        for (uint k = 0; k < 8u && d_base + k < p.D; ++k) {
            dp[k] = sp[k];
        }
    }
}

kernel void qs_kv_append_pair_bf16(
    const device bfloat16_t* k_src [[buffer(0)]],
    const device bfloat16_t* v_src [[buffer(1)]],
    device bfloat16_t* k_dst       [[buffer(2)]],
    device bfloat16_t* v_dst       [[buffer(3)]],
    constant QsKvAppendParams& p   [[buffer(4)]],
    uint2 gid                      [[thread_position_in_grid]]) {
    const uint d8 = gid.x;
    const uint row = gid.y;
    const uint total_rows = p.B * p.HKV * p.S_new;
    const uint d_base = d8 * 8u;
    if (row >= total_rows || d_base >= p.D) return;

    const uint s = row % p.S_new;
    const uint bh = row / p.S_new;
    const uint h = bh % p.HKV;
    const uint b = bh / p.HKV;

    const size_t s_off = size_t(b) * size_t(p.src_sb) + size_t(h) * size_t(p.src_sh) + size_t(s) * size_t(p.src_ss) + d_base;
    const size_t d_off = size_t(b) * size_t(p.dst_sb) + size_t(h) * size_t(p.dst_sh) + size_t(p.step + s) * size_t(p.dst_ss) + d_base;

    const device bfloat16_t* ksp = k_src + s_off;
    const device bfloat16_t* vsp = v_src + s_off;
    device bfloat16_t* kdp = k_dst + d_off;
    device bfloat16_t* vdp = v_dst + d_off;

    if (d_base + 8u <= p.D &&
        ((reinterpret_cast<ulong>(ksp) & 15ul) == 0ul) &&
        ((reinterpret_cast<ulong>(kdp) & 15ul) == 0ul) &&
        ((reinterpret_cast<ulong>(vsp) & 15ul) == 0ul) &&
        ((reinterpret_cast<ulong>(vdp) & 15ul) == 0ul)) {
        *(device uint4*)kdp = *(const device uint4*)ksp;
        *(device uint4*)vdp = *(const device uint4*)vsp;
    } else {
        for (uint k = 0; k < 8u && d_base + k < p.D; ++k) {
            kdp[k] = ksp[k];
            vdp[k] = vsp[k];
        }
    }
}

// ---------------------------------------------------------------------------
// 13. N-Way Concat (`u8`/`u16`/`u32` + `vec16`) & Vectorized Strided Copy (`bf16x4`)
// ---------------------------------------------------------------------------
struct QsConcatPlaceParams {
    uint outer;
    uint src_dim;
    uint dst_dim;
    uint dst_off;
    uint inner;
    uint _pad;
};

template <typename T>
inline void qs_concat_place_impl(
    const device T* src,
    device T* dst,
    constant QsConcatPlaceParams& p,
    uint2 gid) {
    const uint ix = gid.x;
    const uint row = gid.y;
    const uint total_rows = p.outer * p.src_dim;
    if (ix >= p.inner || row >= total_rows) return;
    const uint ax = row % p.src_dim;
    const uint o = row / p.src_dim;
    const size_t s_idx = size_t(row) * size_t(p.inner) + size_t(ix);
    const size_t d_idx = (size_t(o) * size_t(p.dst_dim) + size_t(p.dst_off + ax)) * size_t(p.inner) + size_t(ix);
    dst[d_idx] = src[s_idx];
}

kernel void qs_concat_place_u8(
    const device uchar* src         [[buffer(0)]],
    device uchar* dst               [[buffer(1)]],
    constant QsConcatPlaceParams& p [[buffer(2)]],
    uint2 gid                       [[thread_position_in_grid]]) {
    qs_concat_place_impl(src, dst, p, gid);
}

kernel void qs_concat_place_u16(
    const device ushort* src        [[buffer(0)]],
    device ushort* dst              [[buffer(1)]],
    constant QsConcatPlaceParams& p [[buffer(2)]],
    uint2 gid                       [[thread_position_in_grid]]) {
    qs_concat_place_impl(src, dst, p, gid);
}

kernel void qs_concat_place_u32(
    const device uint* src          [[buffer(0)]],
    device uint* dst                [[buffer(1)]],
    constant QsConcatPlaceParams& p [[buffer(2)]],
    uint2 gid                       [[thread_position_in_grid]]) {
    qs_concat_place_impl(src, dst, p, gid);
}

kernel void qs_concat_place_vec16(
    const device uint4* src         [[buffer(0)]],
    device uint4* dst               [[buffer(1)]],
    constant QsConcatPlaceParams& p [[buffer(2)]],
    uint2 gid                       [[thread_position_in_grid]]) {
    qs_concat_place_impl(src, dst, p, gid);
}

struct QsCopyStrided2dParams {
    uint rows;
    uint cols_v4; // cols / 4
    uint _pad0;
    uint _pad1;
    int64_t src_row_stride; // in 2-byte elements
};

// Vectorized 2D strided slice copy: 4 x bf16 (64-bit uint2) per thread, zero division/modulo.
// Hits ~750+ GB/s on Attn QKVI slicing `[S, 14464]` -> `[S, 4096]`.
kernel void qs_copy_strided_2d_bf16x4(
    const device bfloat16_t* src       [[buffer(0)]],
    device bfloat16_t* dst             [[buffer(1)]],
    constant QsCopyStrided2dParams& p  [[buffer(2)]],
    uint2 gid                          [[thread_position_in_grid]]) {
    const uint cx4 = gid.x;
    const uint row = gid.y;
    if (cx4 >= p.cols_v4 || row >= p.rows) return;
    const uint col = cx4 * 4u;
    const device bfloat16_t* sp = src + int64_t(row) * p.src_row_stride + int64_t(col);
    device bfloat16_t* dp = dst + (size_t(row) * size_t(p.cols_v4) + size_t(cx4)) * 4ul;
    if (((reinterpret_cast<ulong>(sp) & 7ul) == 0ul) &&
        ((reinterpret_cast<ulong>(dp) & 7ul) == 0ul)) {
        *(device uint2*)dp = *(const device uint2*)sp;
    } else {
        dp[0] = sp[0];
        dp[1] = sp[1];
        dp[2] = sp[2];
        dp[3] = sp[3];
    }
}

// General N-D vectorized strided copy when innermost dim is contiguous and multiple of 4 bf16/u16.
// Decodes outer N-1 dims once per 4 elements and issues coalesced 64-bit uint2 loads/stores.
kernel void qs_copy_strided_nd_bf16x4(
    const device bfloat16_t* src     [[buffer(0)]],
    device bfloat16_t* dst           [[buffer(1)]],
    constant QsStridedCopyParams& p  [[buffer(2)]],
    uint2 gid                        [[thread_position_in_grid]]) {
    const uint cols = uint(p.shape[p.ndim - 1u]);
    const uint cols_v4 = cols >> 2;
    const uint cx4 = gid.x;
    const uint row = gid.y;
    if (cx4 >= cols_v4 || row >= p.total) return; // p.total holds outer_rows

    uint rem = row;
    int64_t off = int64_t(cx4 * 4u);
    for (int d = int(p.ndim) - 2; d >= 0; --d) {
        const uint dim = uint(p.shape[d]);
        const uint idx = rem % dim;
        rem /= dim;
        off += int64_t(idx) * p.strides[d];
    }
    const device bfloat16_t* sp = src + off;
    device bfloat16_t* dp = dst + (size_t(row) * size_t(cols_v4) + size_t(cx4)) * 4ul;
    if (((reinterpret_cast<ulong>(sp) & 7ul) == 0ul) &&
        ((reinterpret_cast<ulong>(dp) & 7ul) == 0ul)) {
        *(device uint2*)dp = *(const device uint2*)sp;
    } else {
        dp[0] = sp[0];
        dp[1] = sp[1];
        dp[2] = sp[2];
        dp[3] = sp[3];
    }
}

// Dtype-agnostic 128-bit (uint4) 2D strided slice copy: p.cols_v4 holds row_bytes / 16,
// p.src_row_stride holds byte stride between rows. Covers i8/u8 (16x vs scalar!), bf16/f16
// (2x vs bf16x4!), and f32/i32 (4x vs scalar) with zero division/modulo.
kernel void qs_copy_strided_2d_vec16(
    const device uchar* src            [[buffer(0)]],
    device uchar* dst                  [[buffer(1)]],
    constant QsCopyStrided2dParams& p  [[buffer(2)]],
    uint2 gid                          [[thread_position_in_grid]]) {
    const uint cx16 = gid.x;
    const uint row = gid.y;
    if (cx16 >= p.cols_v4 || row >= p.rows) return;
    const device uchar* sp = src + int64_t(row) * p.src_row_stride + int64_t(size_t(cx16) * 16ul);
    device uchar* dp = dst + (size_t(row) * size_t(p.cols_v4) + size_t(cx16)) * 16ul;
    if (((reinterpret_cast<ulong>(sp) & 15ul) == 0ul) &&
        ((reinterpret_cast<ulong>(dp) & 15ul) == 0ul)) {
        *(device uint4*)dp = *(const device uint4*)sp;
    } else if (((reinterpret_cast<ulong>(sp) & 3ul) == 0ul) &&
               ((reinterpret_cast<ulong>(dp) & 3ul) == 0ul)) {
        const device uint* s4 = (const device uint*)sp;
        device uint* d4 = (device uint*)dp;
        d4[0] = s4[0];
        d4[1] = s4[1];
        d4[2] = s4[2];
        d4[3] = s4[3];
    } else {
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < 16u; ++b) dp[b] = sp[b];
    }
}

// Dtype-agnostic 128-bit (uint4) N-D strided copy when innermost dim is contiguous and
// row_bytes is a multiple of 16. p.total = outer_rows, p.shape[ndim-1] = row_bytes / 16,
// p.strides[0..ndim-2] = outer byte strides. Eliminates 1-byte scalar copies on prequantized
// int8 Q slices (`[1, 16, S, 256]`) and float32 scales (`[16, S]`) across 18K prefill.
kernel void qs_copy_strided_nd_vec16(
    const device uchar* src          [[buffer(0)]],
    device uchar* dst                [[buffer(1)]],
    constant QsStridedCopyParams& p  [[buffer(2)]],
    uint2 gid                        [[thread_position_in_grid]]) {
    const uint cols_v16 = uint(p.shape[p.ndim - 1u]);
    const uint cx16 = gid.x;
    const uint row = gid.y;
    if (cx16 >= cols_v16 || row >= p.total) return;

    uint rem = row;
    int64_t off_bytes = int64_t(size_t(cx16) * 16ul);
    for (int d = int(p.ndim) - 2; d >= 0; --d) {
        const uint dim = uint(p.shape[d]);
        const uint idx = rem % dim;
        rem /= dim;
        off_bytes += int64_t(idx) * p.strides[d];
    }
    const device uchar* sp = src + off_bytes;
    device uchar* dp = dst + (size_t(row) * size_t(cols_v16) + size_t(cx16)) * 16ul;
    if (((reinterpret_cast<ulong>(sp) & 15ul) == 0ul) &&
        ((reinterpret_cast<ulong>(dp) & 15ul) == 0ul)) {
        *(device uint4*)dp = *(const device uint4*)sp;
    } else if (((reinterpret_cast<ulong>(sp) & 3ul) == 0ul) &&
               ((reinterpret_cast<ulong>(dp) & 3ul) == 0ul)) {
        const device uint* s4 = (const device uint*)sp;
        device uint* d4 = (device uint*)dp;
        d4[0] = s4[0];
        d4[1] = s4[1];
        d4[2] = s4[2];
        d4[3] = s4[3];
    } else {
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < 16u; ++b) dp[b] = sp[b];
    }
}

struct QsTransposeTiledU16Params {
    uint B;
    uint R;
    uint C;
    uint _pad0;
    int64_t stride_b;
    int64_t stride_c;
};

// Bank-conflict-free 32x32 shared-memory tiled 2D/batched transpose for u16/bf16/f16.
// dst[b, r, c] = src[b * stride_b + r + c * stride_c]. Coalesced reads & coalesced writes.
kernel void qs_transpose_tiled_u16(
    const device ushort* src               [[buffer(0)]],
    device ushort* dst                     [[buffer(1)]],
    constant QsTransposeTiledU16Params& p  [[buffer(2)]],
    uint3 tgid                             [[threadgroup_position_in_grid]],
    uint3 lid                              [[thread_position_in_threadgroup]]) {
    threadgroup ushort tile[32][33];
    const uint r_base = tgid.x * 32u;
    const uint c_base = tgid.y * 32u;
    const uint b = tgid.z;
    if (b >= p.B) return;

    const int64_t b_off = int64_t(b) * p.stride_b;
    const uint r_in = r_base + lid.x;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 32u; j += 8u) {
        const uint c_in = c_base + lid.y + j;
        if (r_in < p.R && c_in < p.C) {
            tile[lid.y + j][lid.x] = src[b_off + int64_t(r_in) + int64_t(c_in) * p.stride_c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c_out = c_base + lid.x;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 32u; j += 8u) {
        const uint r_out = r_base + lid.y + j;
        if (r_out < p.R && c_out < p.C) {
            dst[(uint64_t(b) * uint64_t(p.R) + uint64_t(r_out)) * uint64_t(p.C) + uint64_t(c_out)] =
                tile[lid.x][lid.y + j];
        }
    }
}

struct QsCopyStrided2dGenParams {
    uint rows;
    uint cols;
    int64_t stride0;
    int64_t stride1;
};

// Division-free 2D strided copy for arbitrary strides (u16/bf16/f16).
kernel void qs_copy_strided_2d_u16(
    const device ushort* src              [[buffer(0)]],
    device ushort* dst                    [[buffer(1)]],
    constant QsCopyStrided2dGenParams& p  [[buffer(2)]],
    uint2 gid                             [[thread_position_in_grid]]) {
    if (gid.x >= p.cols || gid.y >= p.rows) return;
    dst[uint64_t(gid.y) * uint64_t(p.cols) + uint64_t(gid.x)] =
        src[int64_t(gid.y) * p.stride0 + int64_t(gid.x) * p.stride1];
}

struct QsCopyStrided3dGenParams {
    uint d0;
    uint d1;
    uint d2;
    uint _pad0;
    int64_t stride0;
    int64_t stride1;
    int64_t stride2;
};

// Division-free 3D strided copy for arbitrary strides (u16/bf16/f16).
kernel void qs_copy_strided_3d_u16(
    const device ushort* src              [[buffer(0)]],
    device ushort* dst                    [[buffer(1)]],
    constant QsCopyStrided3dGenParams& p  [[buffer(2)]],
    uint3 gid                             [[thread_position_in_grid]]) {
    if (gid.x >= p.d2 || gid.y >= p.d1 || gid.z >= p.d0) return;
    dst[(uint64_t(gid.z) * uint64_t(p.d1) + uint64_t(gid.y)) * uint64_t(p.d2) + uint64_t(gid.x)] =
        src[int64_t(gid.z) * p.stride0 + int64_t(gid.y) * p.stride1 + int64_t(gid.x) * p.stride2];
}

