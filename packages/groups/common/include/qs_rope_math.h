// SPDX-License-Identifier: Apache-2.0
// Single-owner chip-independent deterministic RoPE math (double-float IEEE-754).
//
// Computes `inv_freq = 2^(i * inv_freq_scale)`, `theta = pos * inv_freq`,
// `(cos(theta), sin(theta))`, pair rotation `(x0*c - x1*s, x0*s + x1*c)`, and
// single-rounded `bf16`/`f32` conversion using ONLY IEEE-754 mandated 0-ULP
// operations (`+`, `-`, `*`, explicit `fma`, `rint`, bit-casts).
//
// ZERO hardware `exp2`, `sin`, `cos`, `ldexp`, or `fast::*` calls.
// `#pragma clang fp contract(off)` prevents compiler FMA contraction drift.
// Portable across Metal Shading Language and C++14 (CUDA/HIP/host validation).

#ifndef QS_ROPE_MATH_H
#define QS_ROPE_MATH_H

// Function-scoped contraction guard so including `qs_rope_math.h` inside a multi-kernel
// translation unit (e.g. `qs_llm_transcendental.qk.hpp` under `mlx_safe` or
// `qs_ops_norm_reduce.qk.hpp`) never alters FP contraction for unrelated kernels.
#if defined(__clang__) || defined(__METAL_VERSION__)
#define QS_ROPE_NO_CONTRACT() _Pragma("clang fp contract(off)")
#else
#define QS_ROPE_NO_CONTRACT()
#endif

#if defined(QS_KERNEL_H)
// Reuse `qs_kernel.h` portable primitives when included alongside `qs_kernel.h`.
#define QS_ROPE_FN QS_FUNC QS_FORCEINLINE
#define QS_ROPE_U32 qs_u32
#define QS_ROPE_U16 qs_u16
#define QS_ROPE_I32 qs_i32
QS_ROPE_FN float       qs_rope_fma(float a, float b, float c) { return qs_fma(a, b, c); }
QS_ROPE_FN float       qs_rope_rint(float x)                  { return qs_rint_rne(x); }
QS_ROPE_FN QS_ROPE_U32 qs_rope_f32_to_bits(float x)           { return qs_f32_to_bits(x); }
QS_ROPE_FN float       qs_rope_bits_to_f32(QS_ROPE_U32 b)     { return qs_bits_to_f32(b); }
#elif defined(__METAL_VERSION__)
#define QS_ROPE_FN inline
#define QS_ROPE_U32 uint
#define QS_ROPE_U16 ushort
#define QS_ROPE_I32 int
QS_ROPE_FN float       qs_rope_fma(float a, float b, float c) { return metal::fma(a, b, c); }
QS_ROPE_FN float       qs_rope_rint(float x)                  { return metal::rint(x); }
QS_ROPE_FN QS_ROPE_U32 qs_rope_f32_to_bits(float x)           { return as_type<uint>(x); }
QS_ROPE_FN float       qs_rope_bits_to_f32(QS_ROPE_U32 b)     { return as_type<float>(b); }
#else
#error "qs_rope_math.h requires either qs_kernel.h or Metal Shading Language"
#endif

struct QsRopeDf {
    float hi;
    float lo;
};

struct QsRopeDfPair {
    QsRopeDf a;
    QsRopeDf b;
};

QS_ROPE_FN QsRopeDf qs_rope_df_make(float hi, float lo) {
    QsRopeDf r;
    r.hi = hi;
    r.lo = lo;
    return r;
}

QS_ROPE_FN QsRopeDf qs_rope_df_two_sum(float a, float b) {
    QS_ROPE_NO_CONTRACT()
    const float s = a + b;
    const float v = s - a;
    const float e = (a - (s - v)) + (b - v);
    return qs_rope_df_make(s, e);
}

QS_ROPE_FN QsRopeDf qs_rope_df_quick_two_sum(float a, float b) {
    QS_ROPE_NO_CONTRACT()
    const float s = a + b;
    const float e = b - (s - a);
    return qs_rope_df_make(s, e);
}

QS_ROPE_FN QsRopeDf qs_rope_df_two_prod(float a, float b) {
    QS_ROPE_NO_CONTRACT()
    const float p = a * b;
    const float e = qs_rope_fma(a, b, -p);
    return qs_rope_df_make(p, e);
}

QS_ROPE_FN QsRopeDf qs_rope_df_add(QsRopeDf a, QsRopeDf b) {
    QS_ROPE_NO_CONTRACT()
    QsRopeDf s = qs_rope_df_two_sum(a.hi, b.hi);
    const QsRopeDf t = qs_rope_df_two_sum(a.lo, b.lo);
    s = qs_rope_df_quick_two_sum(s.hi, s.lo + t.hi);
    return qs_rope_df_quick_two_sum(s.hi, s.lo + t.lo);
}

QS_ROPE_FN QsRopeDf qs_rope_df_sub(QsRopeDf a, QsRopeDf b) {
    QS_ROPE_NO_CONTRACT()
    return qs_rope_df_add(a, qs_rope_df_make(-b.hi, -b.lo));
}

QS_ROPE_FN QsRopeDf qs_rope_df_neg(QsRopeDf a) {
    return qs_rope_df_make(-a.hi, -a.lo);
}

QS_ROPE_FN QsRopeDf qs_rope_df_mul(QsRopeDf a, QsRopeDf b) {
    QS_ROPE_NO_CONTRACT()
    const QsRopeDf p = qs_rope_df_two_prod(a.hi, b.hi);
    const float lo = qs_rope_fma(a.hi, b.lo, qs_rope_fma(a.lo, b.hi, p.lo));
    return qs_rope_df_quick_two_sum(p.hi, lo);
}

QS_ROPE_FN QsRopeDf qs_rope_df_mul_f(QsRopeDf a, float b) {
    QS_ROPE_NO_CONTRACT()
    const QsRopeDf p = qs_rope_df_two_prod(a.hi, b);
    const float lo = qs_rope_fma(a.lo, b, p.lo);
    return qs_rope_df_quick_two_sum(p.hi, lo);
}

/// Exact signed 32-bit integer to double-float (exact for all `i32`, including `INT32_MIN`).
QS_ROPE_FN QsRopeDf qs_rope_df_from_i32(QS_ROPE_I32 v) {
    QS_ROPE_NO_CONTRACT()
    const QS_ROPE_I32 hi_i = v / 65536;
    const QS_ROPE_I32 lo_i = v - hi_i * 65536;
    return qs_rope_df_two_sum((float)hi_i * 65536.0f, (float)lo_i);
}

/// Exact power-of-two scaling without hardware `ldexp`.
QS_ROPE_FN QsRopeDf qs_rope_df_ldexp(QsRopeDf v, QS_ROPE_I32 k) {
    QS_ROPE_NO_CONTRACT()
    if (k == 0) return v;
    if (k >= -126 && k <= 127) {
        const float sc = qs_rope_bits_to_f32((QS_ROPE_U32)(k + 127) << 23);
        return qs_rope_df_make(v.hi * sc, v.lo * sc);
    }
    if (k < -126) {
        const float sc1 = qs_rope_bits_to_f32(1u << 23); // 2^-126
        const QS_ROPE_I32 k2 = k + 126;
        if (k2 < -126) return qs_rope_df_make(0.0f, 0.0f);
        const float sc2 = qs_rope_bits_to_f32((QS_ROPE_U32)(k2 + 127) << 23);
        return qs_rope_df_make((v.hi * sc1) * sc2, (v.lo * sc1) * sc2);
    }
    return qs_rope_df_make(qs_rope_bits_to_f32(0x7f800000u), 0.0f);
}

/// Pure IEEE-754 double-float `2^x` using Estrin tree evaluation (ZERO hardware `exp2`).
QS_ROPE_FN QsRopeDf qs_rope_df_exp2(QsRopeDf x) {
    QS_ROPE_NO_CONTRACT()
    if (x.hi <= -149.0f) return qs_rope_df_make(0.0f, 0.0f);
    if (x.hi >= 127.5f) return qs_rope_df_make(qs_rope_bits_to_f32(0x7f800000u), 0.0f);

    const float kf = qs_rope_rint(x.hi);
    const QS_ROPE_I32 k = (QS_ROPE_I32)kf;
    const QsRopeDf f = qs_rope_df_sub(x, qs_rope_df_make(kf, 0.0f));

    // ln(2) in 48-bit double-float.
    const QsRopeDf ln2 = qs_rope_df_make(0x1.62e430p-1f, -0x1.05c610p-29f);
    const QsRopeDf u = qs_rope_df_mul(f, ln2); // |u| <= 0.3466

    // Horner n=12..7 in f32 (|u|^7 / 7! < 1.2e-7 -> tail contribution < 1e-14).
    const float uf = u.hi;
    float tail = 0x1.1eed8ep-29f;                       // 1/12!
    tail = qs_rope_fma(tail, uf, 0x1.ae6456p-26f);      // 1/11!
    tail = qs_rope_fma(tail, uf, 0x1.27e4fcp-22f);      // 1/10!
    tail = qs_rope_fma(tail, uf, 0x1.71de3ap-19f);      // 1/9!
    tail = qs_rope_fma(tail, uf, 0x1.a01a02p-16f);      // 1/8!
    tail = qs_rope_fma(tail, uf, 0x1.a01a02p-13f);      // 1/7!

    // Estrin tree for n=0..6 in double-float (48-bit accurate, half the serial latency of Horner).
    const QsRopeDf u2 = qs_rope_df_mul(u, u);
    const QsRopeDf u4 = qs_rope_df_mul(u2, u2);
    const QsRopeDf p0 = qs_rope_df_add(qs_rope_df_make(1.0f, 0.0f), u);
    const QsRopeDf p1 = qs_rope_df_add(
        qs_rope_df_make(0x1.000000p-1f, 0.0f),
        qs_rope_df_mul(u, qs_rope_df_make(0x1.555556p-3f, -0x1.555556p-28f))); // 1/2! + u/3!
    const QsRopeDf p2 = qs_rope_df_add(
        qs_rope_df_make(0x1.555556p-5f, -0x1.555556p-30f),
        qs_rope_df_mul(u, qs_rope_df_make(0x1.111112p-7f, -0x1.dddddep-32f))); // 1/4! + u/5!
    const QsRopeDf p3 = qs_rope_df_add(
        qs_rope_df_make(0x1.6c16c2p-10f, -0x1.27d27ep-35f),
        qs_rope_df_make(uf * tail, 0.0f)); // 1/6! + u*tail
    const QsRopeDf lo_half = qs_rope_df_add(p0, qs_rope_df_mul(u2, p1));
    const QsRopeDf hi_half = qs_rope_df_add(p2, qs_rope_df_mul(u2, p3));
    const QsRopeDf acc = qs_rope_df_add(lo_half, qs_rope_df_mul(u4, hi_half));
    return qs_rope_df_ldexp(acc, k);
}

/// Pure IEEE-754 double-float `(cos(th), sin(th))` (ZERO hardware `sin`/`cos`).
/// Uses 76-bit Cody-Waite reduction modulo `pi/2` + split double-float / f32-tail degree-15/14 polynomials.
QS_ROPE_FN QsRopeDfPair qs_rope_df_sincos(QsRopeDf th) {
    QS_ROPE_NO_CONTRACT()
    const float kf = qs_rope_rint(th.hi * 0x1.45f306p-1f); // 2/pi
    const QS_ROPE_I32 k = (QS_ROPE_I32)kf;
    const QsRopeDf k_df = qs_rope_df_from_i32(k);

    // pi/2 split into 3 exact f32 parts (residual ~1.056e-23, >76 bits).
    const QsRopeDf p01 = qs_rope_df_mul(k_df, qs_rope_df_make(0x1.921fb6p+0f, -0x1.777a5cp-25f));
    const QsRopeDf p2  = qs_rope_df_two_prod(k_df.hi, -0x1.ee59dap-50f);
    const QsRopeDf r   = qs_rope_df_sub(qs_rope_df_sub(th, p01), p2);

    const QsRopeDf r2 = qs_rope_df_mul(r, r); // |r| <= pi/4, r2 <= 0.6169
    const float r2f = r2.hi;
    const QsRopeDf r4 = qs_rope_df_mul(r2, r2);

    // sin(r) = r * (1 - r^2/3! + r^4 * (1/5! + r^2 * (-1/7! + ... - r^8/15!)))
    // |r|^6 / 7! <= 4.7e-5 -> f32 tail contributes < 3e-12 error (>38 bits accurate).
    float st = -0x1.ae7f3ep-41f;                       // -1/15!
    st = qs_rope_fma(st, r2f,  0x1.612462p-33f);       // +1/13!
    st = qs_rope_fma(st, r2f, -0x1.ae6456p-26f);       // -1/11!
    st = qs_rope_fma(st, r2f,  0x1.71de3ap-19f);       // +1/9!
    st = qs_rope_fma(st, r2f, -0x1.a01a02p-13f);       // -1/7!
    const QsRopeDf sc4 = qs_rope_df_add(
        qs_rope_df_make(0x1.111112p-7f, -0x1.dddddep-32f),
        qs_rope_df_make(r2f * st, 0.0f));
    QsRopeDf sa = qs_rope_df_add(
        qs_rope_df_make(1.0f, 0.0f),
        qs_rope_df_mul(r2, qs_rope_df_make(-0x1.555556p-3f, 0x1.555556p-28f)));
    sa = qs_rope_df_add(sa, qs_rope_df_mul(r4, sc4));
    const QsRopeDf s = qs_rope_df_mul(r, sa);

    // cos(r) = 1 - r^2/2! + r^4 * (1/4! + r^2 * (-1/6! + ... - r^8/14!))
    // |r|^6 / 6! <= 3.3e-4 -> f32 tail contributes < 2e-11 error (>36 bits accurate).
    float ct = -0x1.93974ap-37f;                       // -1/14!
    ct = qs_rope_fma(ct, r2f,  0x1.1eed8ep-29f);       // +1/12!
    ct = qs_rope_fma(ct, r2f, -0x1.27e4fcp-22f);       // -1/10!
    ct = qs_rope_fma(ct, r2f,  0x1.a01a02p-16f);       // +1/8!
    ct = qs_rope_fma(ct, r2f, -0x1.6c16c2p-10f);       // -1/6!
    const QsRopeDf cc4 = qs_rope_df_add(
        qs_rope_df_make(0x1.555556p-5f, -0x1.555556p-30f),
        qs_rope_df_make(r2f * ct, 0.0f));
    QsRopeDf c = qs_rope_df_add(
        qs_rope_df_make(1.0f, 0.0f),
        qs_rope_df_make(-0.5f * r2.hi, -0.5f * r2.lo));
    c = qs_rope_df_add(c, qs_rope_df_mul(r4, cc4));

    QsRopeDfPair res;
    const QS_ROPE_U32 q = ((QS_ROPE_U32)k) & 3u;
    if (q == 0u) {
        res.a = c;
        res.b = s;
    } else if (q == 1u) {
        res.a = qs_rope_df_neg(s);
        res.b = c;
    } else if (q == 2u) {
        res.a = qs_rope_df_neg(c);
        res.b = qs_rope_df_neg(s);
    } else {
        res.a = s;
        res.b = qs_rope_df_neg(c);
    }
    return res;
}

/// Compute `(cos(theta), sin(theta))` once for `(pos_i, pair_idx)` so multi-head kernels
/// can amortize `exp2` + `sincos` across heads.
QS_ROPE_FN QsRopeDfPair qs_rope_df_angle_cs(
    QS_ROPE_I32 pos_i,
    float scale,
    float inv_freq_scale_hi,
    float inv_freq_scale_lo,
    QS_ROPE_U32 pair_idx) {
    QS_ROPE_NO_CONTRACT()
    const QsRopeDf pos_df = qs_rope_df_mul_f(qs_rope_df_from_i32(pos_i), scale);
    const QsRopeDf exp_arg = qs_rope_df_mul_f(qs_rope_df_make(inv_freq_scale_hi, inv_freq_scale_lo), (float)pair_idx);
    const QsRopeDf inv_freq = qs_rope_df_exp2(exp_arg);
    const QsRopeDf th = qs_rope_df_mul(pos_df, inv_freq);
    return qs_rope_df_sincos(th);
}

/// Apply precomputed `(cos, sin)` pair `cs` to `(x0, x1)` in double-float.
QS_ROPE_FN QsRopeDfPair qs_rope_df_apply_cs(QsRopeDfPair cs, float x0, float x1) {
    QS_ROPE_NO_CONTRACT()
    QsRopeDfPair out;
    out.a = qs_rope_df_sub(qs_rope_df_mul_f(cs.a, x0), qs_rope_df_mul_f(cs.b, x1));
    out.b = qs_rope_df_add(qs_rope_df_mul_f(cs.b, x0), qs_rope_df_mul_f(cs.a, x1));
    return out;
}

/// Rotate one `(x0, x1)` pair at exact integer position `pos_i`, returning `(y0, y1)` in double-float.
QS_ROPE_FN QsRopeDfPair qs_rope_df_rotate_pair(
    QS_ROPE_I32 pos_i,
    float scale,
    float inv_freq_scale_hi,
    float inv_freq_scale_lo,
    QS_ROPE_U32 pair_idx,
    float x0,
    float x1) {
    QS_ROPE_NO_CONTRACT()
    const QsRopeDfPair cs = qs_rope_df_angle_cs(pos_i, scale, inv_freq_scale_hi, inv_freq_scale_lo, pair_idx);
    return qs_rope_df_apply_cs(cs, x0, x1);
}

/// Exact single-rounded IEEE-754 RNE conversion from normalized double-float to BF16 raw bits.
/// Uses `v.lo` as the exact tie-breaker when `v.hi` falls on a bf16 midpoint (`low16 == 0x8000`).
QS_ROPE_FN QS_ROPE_U16 qs_rope_df_to_bf16_bits(QsRopeDf v) {
    const QS_ROPE_U32 u = qs_rope_f32_to_bits(v.hi);
    const QS_ROPE_U32 mag = u & 0x7fffffffu;
    if (mag > 0x7f800000u) return (QS_ROPE_U16)((u >> 16) | 0x0040u);
    if (mag == 0x7f800000u || mag == 0u) return (QS_ROPE_U16)(u >> 16);
    const QS_ROPE_U32 low16 = u & 0xffffu;
    if (low16 == 0x8000u && v.lo != 0.0f) {
        const QS_ROPE_U32 hi_sign = u >> 31;
        const QS_ROPE_U32 lo_sign = qs_rope_f32_to_bits(v.lo) >> 31;
        return (QS_ROPE_U16)((u >> 16) + ((hi_sign == lo_sign) ? 1u : 0u));
    }
    const QS_ROPE_U32 r = u + 0x7fffu + ((u >> 16) & 1u);
    return (QS_ROPE_U16)(r >> 16);
}

QS_ROPE_FN float qs_rope_df_to_f32(QsRopeDf v) {
    return v.hi;
}

#if defined(QS_KERNEL_H)
QS_ROPE_FN qs_native_bf16 qs_rope_df_to_nbf16(QsRopeDf v) {
    const qs_u16 bits = qs_rope_df_to_bf16_bits(v);
#if defined(__METAL_VERSION__)
    return as_type<bfloat>(bits);
#else
    qs_bf16 out;
    out.bits = bits;
    return out;
#endif
}
#elif defined(__METAL_VERSION__)
QS_ROPE_FN bfloat qs_rope_df_to_bf16(QsRopeDf v) {
    return as_type<bfloat>(qs_rope_df_to_bf16_bits(v));
}
#endif

#endif // QS_ROPE_MATH_H
