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

inline float qs_safe_sigmoid(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + metal::exp(-x));
    const float ex = metal::exp(x);
    return ex / (1.0f + ex);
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

// Adapted from MLX 266a9bd01, kernels/erf.h and expm1f.h.
/*
MIT License

Copyright © 2023 Apple Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
// Original license copied below:
//  Copyright (c) 2015-2023 Norbert Juffa
//  All rights reserved.
//
//  Redistribution and use in source and binary forms, with or without
//  modification, are permitted provided that the following conditions
//  are met:
//
//  1. Redistributions of source code must retain the above copyright
//     notice, this list of conditions and the following disclaimer.
//
//  2. Redistributions in binary form must reproduce the above copyright
//     notice, this list of conditions and the following disclaimer in the
//     documentation and/or other materials provided with the distribution.
//
//  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
//  "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
//  LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
//  A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
//  HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
//  SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
//  LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
//  DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
//  THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
//  (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
//  OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

/* Compute exponential base e minus 1. Maximum ulp error = 0.997458

   i = rint(a/log(2)), f = a-i*log(2). Then expm1(a) = 2**i * (expm1(f)+1) - 1.
   Compute r = expm1(f). Then expm1(a)= 2 * (0.5 * 2**i * r + 0.5 * 2**i - 0.5).
   With t = 0.5*2**i, expm1(a) = 2*(r * t + t-0.5). However, for best accuracy,
   when i == 1, expm1(a)= 2*(r + 0.5), and when i == 0, expm1(a) = r.

   NOTE: Scale factor b is only applied if i < 0 or i > 1 (should be power of 2)
*/
float qs_expm1f_scaled_unchecked(float a, float b) {
  float f, j, r, s, t, u, v, x, y;
  int i;

  // exp(a) = 2**i * exp(f); i = rintf (a / log(2))
  j = fma(1.442695f, a, 12582912.f); // 0x1.715476p0, 0x1.8p23
  j = j - 12582912.0f; // 0x1.8p23
  i = (int)j;
  f = fma(j, -6.93145752e-1f, a);
  f = fma(j, -1.42860677e-6f, f);

  // approximate r = exp(f)-1 on interval [-log(2)/2, +log(2)/2]
  s = f * f;
  if (a == 0.0f)
    s = a; // ensure -0 is passed through
  // err = 0.997458  ulp1 = 11081805
  r = 1.97350979e-4f; // 0x1.9de000p-13
  r = fma(r, f, 1.39309070e-3f); // 0x1.6d30bcp-10
  r = fma(r, f, 8.33343994e-3f); // 0x1.1111f6p-7
  r = fma(r, f, 4.16668020e-2f); // 0x1.55559ep-5
  r = fma(r, f, 1.66666716e-1f); // 0x1.55555cp-3
  r = fma(r, f, 4.99999970e-1f); // 0x1.fffffep-2
  u = (j == 1) ? (f + 0.5f) : f;
  v = fma(r, s, u);
  s = 0.5f * b;
  t = ldexp(s, i);
  y = t - s;
  x = (t - y) - s; // double-float canonicalization of difference
  r = fma(v, t, x) + y;
  r = r + r;
  if (j == 0)
    r = v;
  if (j == 1)
    r = v + v;
  return r;
}

/* Compute exponential base e minus 1. max ulp err = 0.99746 */
float qs_expm1f(float a) {
  float r;

  r = qs_expm1f_scaled_unchecked(a, 1.0f);
  /* handle severe overflow and underflow */
  if (abs(a - 1.0f) > 88.0f) {
    r = pow(2, a);
    r = fma(r, r, -1.0f);
  }
  return r;
}

/*
 * Approximation to the error function.
 * Based on code from:
 * https://stackoverflow.com/questions/35148198/efficient-faithfully-rounded-implementation-of-error-function-erff#answer-35148199
 */
inline float qs_erf(float a) {
  float r, s, t, u;
  t = metal::abs(a);
  s = a * a;
  if (t > 0.927734375f) {
    // maximum error 0.99527 ulp
    r = metal::fma(
        -1.72853470e-5f, t, 3.83197126e-4f); // -0x1.220000p-16,0x1.91cfb2p-12
    u = metal::fma(
        -3.88396438e-3f, t, 2.42546219e-2f); // -0x1.fd1438p-9, 0x1.8d6342p-6
    r = metal::fma(r, s, u);
    r = metal::fma(r, t, -1.06777877e-1f); // -0x1.b55cb8p-4
    r = metal::fma(r, t, -6.34846687e-1f); // -0x1.450aa0p-1
    r = metal::fma(r, t, -1.28717512e-1f); // -0x1.079d0cp-3
    r = metal::fma(r, t, -t);
    r = -qs_expm1f(r);
    r = metal::copysign(r, a);
  } else {
    // maximum error 0.98929 ulp
    r = -5.96761703e-4f; // -0x1.38e000p-11
    r = metal::fma(r, s, 4.99119423e-3f); //  0x1.471a58p-8
    r = metal::fma(r, s, -2.67681349e-2f); // -0x1.b691b2p-6
    r = metal::fma(r, s, 1.12819925e-1f); //  0x1.ce1c44p-4
    r = metal::fma(r, s, -3.76125336e-1f); // -0x1.812700p-2
    r = metal::fma(r, s, 1.28379166e-1f); //  0x1.06eba8p-3
    r = metal::fma(r, a, a);
  }
  return r;
}

#include "qs_erfinv.h"

inline float qs_apply_unary_f(float x, uint op, float aux_f, int aux_i) {
    switch (op) {
        case 0u: return metal::precise::exp(x);
        case 1u: return metal::precise::log(x);
        case 2u: return qs_log1p(x);
        case 3u: return metal::precise::tanh(x);
        case 4u: return metal::fabs(x);
        case 5u: return metal::precise::sqrt(x);
        case 6u: return metal::precise::rsqrt(x);
        case 7u: return metal::isnan(x) ? x : ((x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f));
        case 8u: return -x;
        case 9u: return metal::precise::cos(x);
        case 10u: return metal::precise::sin(x);
        case 11u: return x * x;
        case 12u: return metal::floor(x);
        case 13u: return metal::ceil(x);
        case 14u: {
            if (aux_i == 0) return metal::rint(x);
            return metal::rint(x * aux_f) * (1.0f / aux_f);
        }
        case 16u: return metal::log2(x);
        case 17u: return qs_safe_sigmoid(x);
        case 18u: return qs_erf(x);
        case 19u: return qs_expm1f(x);
        case 21u: return qs_erfinv(x);
        default: return x;
    }
}

// ---------------------------------------------------------------------------
// 1. Table-Driven Unary Ops (bf16, f32, f16, i32, u32, bool, isfinite)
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

kernel void qs_unary_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    device bfloat16_t* out     [[buffer(1)]],
    constant QsUnaryParams& p  [[buffer(2)]],
    uint tid                   [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    const int64_t off = (p.is_contig != 0u) ? int64_t(tid) : qs_elem_offset(tid, p.ndim, p.shape, p.strides);
    out[tid] = bfloat16_t(qs_apply_unary_f(float(x[off]), p.op, p.aux_f, p.aux_i));
}

kernel void qs_unary_f32(
    const device float* x     [[buffer(0)]],
    device float* out         [[buffer(1)]],
    constant QsUnaryParams& p [[buffer(2)]],
    uint tid                  [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    const int64_t off = (p.is_contig != 0u) ? int64_t(tid) : qs_elem_offset(tid, p.ndim, p.shape, p.strides);
    out[tid] = qs_apply_unary_f(x[off], p.op, p.aux_f, p.aux_i);
}

kernel void qs_unary_f16(
    const device half* x      [[buffer(0)]],
    device half* out          [[buffer(1)]],
    constant QsUnaryParams& p [[buffer(2)]],
    uint tid                  [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    const int64_t off = (p.is_contig != 0u) ? int64_t(tid) : qs_elem_offset(tid, p.ndim, p.shape, p.strides);
    out[tid] = half(qs_apply_unary_f(float(x[off]), p.op, p.aux_f, p.aux_i));
}

// Stock's unary_ops.h Abs, Sign, Negative, Square and BitwiseInvert in T; codes follow runUnaryOp.
template <typename T>
inline metal::enable_if_t<metal::is_signed_v<T>, T> qs_int_abs(T x) {
    return metal::abs(x);
}
template <typename T>
inline metal::enable_if_t<!metal::is_signed_v<T>, T> qs_int_abs(T x) {
    return x;
}
template <typename T>
inline T qs_apply_unary_int(T x, uint op) {
    switch (op) {
        case 4u: return qs_int_abs(x);
        case 7u: return (x > T(0)) - (x < T(0));
        case 8u: return -x;
        case 11u: return x * x;
        case 20u: return ~x;
        default: return x;
    }
}
template <typename T>
inline void qs_unary_int(const device T* x, device T* out, constant QsUnaryParams& p, uint tid) {
    if (tid >= p.total) return;
    const int64_t off = (p.is_contig != 0u) ? int64_t(tid) : qs_elem_offset(tid, p.ndim, p.shape, p.strides);
    out[tid] = qs_apply_unary_int(x[off], p.op);
}
kernel void qs_unary_u8(const device uchar* x [[buffer(0)]], device uchar* out [[buffer(1)]], constant QsUnaryParams& p [[buffer(2)]], uint tid [[thread_position_in_grid]]) { qs_unary_int(x, out, p, tid); }
kernel void qs_unary_i8(const device char* x [[buffer(0)]], device char* out [[buffer(1)]], constant QsUnaryParams& p [[buffer(2)]], uint tid [[thread_position_in_grid]]) { qs_unary_int(x, out, p, tid); }
kernel void qs_unary_u16(const device ushort* x [[buffer(0)]], device ushort* out [[buffer(1)]], constant QsUnaryParams& p [[buffer(2)]], uint tid [[thread_position_in_grid]]) { qs_unary_int(x, out, p, tid); }
kernel void qs_unary_i16(const device short* x [[buffer(0)]], device short* out [[buffer(1)]], constant QsUnaryParams& p [[buffer(2)]], uint tid [[thread_position_in_grid]]) { qs_unary_int(x, out, p, tid); }
kernel void qs_unary_i32(const device int* x [[buffer(0)]], device int* out [[buffer(1)]], constant QsUnaryParams& p [[buffer(2)]], uint tid [[thread_position_in_grid]]) { qs_unary_int(x, out, p, tid); }
kernel void qs_unary_u32(const device uint* x [[buffer(0)]], device uint* out [[buffer(1)]], constant QsUnaryParams& p [[buffer(2)]], uint tid [[thread_position_in_grid]]) { qs_unary_int(x, out, p, tid); }
kernel void qs_unary_i64(const device long* x [[buffer(0)]], device long* out [[buffer(1)]], constant QsUnaryParams& p [[buffer(2)]], uint tid [[thread_position_in_grid]]) { qs_unary_int(x, out, p, tid); }
kernel void qs_unary_u64(const device ulong* x [[buffer(0)]], device ulong* out [[buffer(1)]], constant QsUnaryParams& p [[buffer(2)]], uint tid [[thread_position_in_grid]]) { qs_unary_int(x, out, p, tid); }

kernel void qs_unary_bool(
    const device uchar* x     [[buffer(0)]],
    device uchar* out         [[buffer(1)]],
    constant QsUnaryParams& p [[buffer(2)]],
    uint tid                  [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    const int64_t off = (p.is_contig != 0u) ? int64_t(tid) : qs_elem_offset(tid, p.ndim, p.shape, p.strides);
    const bool b = (x[off] != 0u);
    out[tid] = (p.op == 15u) ? uchar(!b) : uchar(b);
}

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

