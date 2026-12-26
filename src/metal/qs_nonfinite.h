// SPDX-License-Identifier: Apache-2.0
// Quicksilver Single-Owner Non-Finite Propagation Header (`src/metal/qs_nonfinite.h`).
//
// Invariant: a NaN or Inf entering a GPU kernel is either passed on in its output
// or sets the kernel's overflow/non-finite flag; it never silently becomes a finite value.
//
// All predicates and scalar min/max/clamp/relu primitives operate strictly on raw IEEE-754
// integer bit patterns so behavior is identical under Metal 3.2/4.0 safe math (`MTLMathModeSafe`),
// Metal fast math (`-fmetal-math-mode=fast`), and portable C++14/C host/CUDA/HIP builds:
//   - Immune to `-ffast-math` `nnan`/`ninf`/`nsz` elision of `isnan`/`isfinite`/comparisons.
//   - Immune to Metal 4.0 lowering `metal::max`/`metal::min` to NaN-dropping `@air.fast_fmax`/`@air.fast_fmin`.
//
// Strictly C++14 (and C11 on host) compatible; zero RTTI, exceptions, or stack allocas.

#ifndef QS_NONFINITE_H
#define QS_NONFINITE_H

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_atomic>

typedef uint qs_nf_u32;
typedef int  qs_nf_i32;

#define QS_NF_FUNC static inline __attribute__((always_inline)) __attribute__((unused))

QS_NF_FUNC qs_nf_u32 qs_nf_f32_to_bits(float x) {
    return as_type<uint>(x);
}

QS_NF_FUNC float qs_nf_bits_to_f32(qs_nf_u32 b) {
    return as_type<float>(b);
}

#elif defined(QS_KERNEL_H)

typedef qs_u32 qs_nf_u32;
typedef qs_i32 qs_nf_i32;

#define QS_NF_FUNC QS_FUNC QS_FORCEINLINE

QS_NF_FUNC qs_nf_u32 qs_nf_f32_to_bits(float x) {
    return qs_f32_to_bits(x);
}

QS_NF_FUNC float qs_nf_bits_to_f32(qs_nf_u32 b) {
    return qs_bits_to_f32(b);
}

#else
// Standalone host C / C++14 target (e.g. CPU reference or unit test harnesses).
#include <stdint.h>
#if !defined(__cplusplus)
#include <stdbool.h>
#endif

typedef uint32_t qs_nf_u32;
typedef int32_t  qs_nf_i32;

#if defined(__clang__) || defined(__GNUC__)
#define QS_NF_FUNC static inline __attribute__((always_inline)) __attribute__((unused))
#else
#define QS_NF_FUNC static inline
#endif

QS_NF_FUNC qs_nf_u32 qs_nf_f32_to_bits(float x) {
    qs_nf_u32 u = 0u;
#if defined(__has_builtin)
#if __has_builtin(__builtin_memcpy)
    __builtin_memcpy(&u, &x, sizeof(u));
    return u;
#endif
#endif
    union { float f; qs_nf_u32 u; } cvt;
    cvt.f = x;
    return cvt.u;
}

QS_NF_FUNC float qs_nf_bits_to_f32(qs_nf_u32 b) {
    float f = 0.0f;
#if defined(__has_builtin)
#if __has_builtin(__builtin_memcpy)
    __builtin_memcpy(&f, &b, sizeof(f));
    return f;
#endif
#endif
    union { qs_nf_u32 u; float f; } cvt;
    cvt.u = b;
    return cvt.f;
}

#endif

#define QS_NF_EXP_MASK_F32   0x7F800000u
#define QS_NF_ABS_MASK_F32   0x7FFFFFFFu
#define QS_NF_QNAN_BITS_F32  0x7FC00000u

// DET_I32=2 MoE overflow/poison flag bits on `y_ovf[0]`:
//   - bit 0 (`1u`): finite fixed-point accumulator overflow
//   - bit 1 (`2u`): non-finite (NaN/Inf) poison so finalize propagates NaN instead of clamping
#define QS_DET2_OVERFLOW_BIT 1u
#define QS_DET2_POISON_BIT   2u

// Map IEEE-754 float bits (for any non-NaN value, including +/-0.0 and +/-Inf)
// monotonically onto signed 32-bit integers (`-Inf < -1 < -0.0 < +0.0 < +1 < +Inf`).
QS_NF_FUNC qs_nf_i32 qs_nf_f32_ord_key(qs_nf_u32 u) {
    const qs_nf_u32 sign_mask = ((u & 0x80000000u) != 0u) ? 0x7FFFFFFFu : 0u;
    return (qs_nf_i32)(u ^ sign_mask);
}

// True iff `x` is IEEE-754 NaN (quiet or signaling, either sign).
QS_NF_FUNC bool qs_is_nan_f32(float x) {
    return (qs_nf_f32_to_bits(x) & QS_NF_ABS_MASK_F32) > QS_NF_EXP_MASK_F32;
}

// True iff `x` is IEEE-754 +/-Inf or NaN.
QS_NF_FUNC bool qs_is_nonfinite_f32(float x) {
    return (qs_nf_f32_to_bits(x) & QS_NF_ABS_MASK_F32) >= QS_NF_EXP_MASK_F32;
}

// True iff `x` is IEEE-754 +/-Inf.
QS_NF_FUNC bool qs_is_inf_f32(float x) {
    return (qs_nf_f32_to_bits(x) & QS_NF_ABS_MASK_F32) == QS_NF_EXP_MASK_F32;
}

// NaN-propagating maximum over raw IEEE-754 bits (zero FP instructions).
// Returns `a` if `a` is NaN, `b` if `b` is NaN, else the larger value (+0.0 > -0.0).
QS_NF_FUNC float qs_max_nan_f32(float a, float b) {
    const qs_nf_u32 ua = qs_nf_f32_to_bits(a);
    const qs_nf_u32 ub = qs_nf_f32_to_bits(b);
    const qs_nf_i32 ka = qs_nf_f32_ord_key(ua);
    const qs_nf_i32 kb = qs_nf_f32_ord_key(ub);
    qs_nf_u32 res = (ka >= kb) ? ua : ub;
    if ((ub & QS_NF_ABS_MASK_F32) > QS_NF_EXP_MASK_F32) res = ub;
    if ((ua & QS_NF_ABS_MASK_F32) > QS_NF_EXP_MASK_F32) res = ua;
    return qs_nf_bits_to_f32(res);
}

// NaN-propagating minimum over raw IEEE-754 bits (zero FP instructions).
// Returns `a` if `a` is NaN, `b` if `b` is NaN, else the smaller value (-0.0 < +0.0).
QS_NF_FUNC float qs_min_nan_f32(float a, float b) {
    const qs_nf_u32 ua = qs_nf_f32_to_bits(a);
    const qs_nf_u32 ub = qs_nf_f32_to_bits(b);
    const qs_nf_i32 ka = qs_nf_f32_ord_key(ua);
    const qs_nf_i32 kb = qs_nf_f32_ord_key(ub);
    qs_nf_u32 res = (ka <= kb) ? ua : ub;
    if ((ub & QS_NF_ABS_MASK_F32) > QS_NF_EXP_MASK_F32) res = ub;
    if ((ua & QS_NF_ABS_MASK_F32) > QS_NF_EXP_MASK_F32) res = ua;
    return qs_nf_bits_to_f32(res);
}

// NaN-propagating clamp over raw IEEE-754 bits (zero FP instructions).
// Clamps finite/Inf values to `[lo, hi]` and passes NaN through unchanged.
QS_NF_FUNC float qs_clamp_nan_f32(float x, float lo, float hi) {
    const qs_nf_u32 ux = qs_nf_f32_to_bits(x);
    const qs_nf_u32 ulo = qs_nf_f32_to_bits(lo);
    const qs_nf_u32 uhi = qs_nf_f32_to_bits(hi);
    const qs_nf_i32 kx = qs_nf_f32_ord_key(ux);
    const qs_nf_i32 klo = qs_nf_f32_ord_key(ulo);
    const qs_nf_i32 khi = qs_nf_f32_ord_key(uhi);
    const bool ge_lo = (kx >= klo);
    const qs_nf_i32 k_lo = ge_lo ? kx : klo;
    qs_nf_u32 res = ge_lo ? ux : ulo;
    res = (k_lo <= khi) ? res : uhi;
    if ((uhi & QS_NF_ABS_MASK_F32) > QS_NF_EXP_MASK_F32) res = uhi;
    if ((ulo & QS_NF_ABS_MASK_F32) > QS_NF_EXP_MASK_F32) res = ulo;
    if ((ux & QS_NF_ABS_MASK_F32) > QS_NF_EXP_MASK_F32) res = ux;
    return qs_nf_bits_to_f32(res);
}

// NaN-propagating ReLU over raw IEEE-754 bits (zero FP instructions).
// Zeroes strictly negative values (`x < 0.0f`, including `-Inf`), and passes
// `>= 0.0f` (`+0.0f`, `-0.0f`, positive finite, `+Inf`) and all `+/-NaN` unchanged.
QS_NF_FUNC float qs_relu_nan_f32(float x) {
    const qs_nf_u32 u = qs_nf_f32_to_bits(x);
    const qs_nf_u32 res = ((u - 0x80000001u) < QS_NF_EXP_MASK_F32) ? 0u : u;
    return qs_nf_bits_to_f32(res);
}

// Safe division for masked-empty denominators: zeroes exact `+/-0.0f` denominator
// via raw bit test while allowing NaN and +/-Inf denominators to propagate through.
QS_NF_FUNC float qs_safe_div_or_zero_f32(float num, float denom) {
    const qs_nf_u32 ud = qs_nf_f32_to_bits(denom);
    const bool is_zero = (ud & QS_NF_ABS_MASK_F32) == 0u;
    const qs_nf_u32 uq = qs_nf_f32_to_bits(num / denom);
    return qs_nf_bits_to_f32(is_zero ? 0u : uq);
}

#if defined(__METAL_VERSION__)

// NaN-propagating simdgroup maximum (safe under both MTLMathModeSafe and fast math).
QS_NF_FUNC float qs_simd_max_nan_f32(float v) {
    const bool any_nan = metal::simd_any(qs_is_nan_f32(v));
    const qs_nf_u32 umax = qs_nf_f32_to_bits(metal::simd_max(v));
    return qs_nf_bits_to_f32(any_nan ? QS_NF_QNAN_BITS_F32 : umax);
}

// NaN-propagating simdgroup minimum (safe under both MTLMathModeSafe and fast math).
QS_NF_FUNC float qs_simd_min_nan_f32(float v) {
    const bool any_nan = metal::simd_any(qs_is_nan_f32(v));
    const qs_nf_u32 umin = qs_nf_f32_to_bits(metal::simd_min(v));
    return qs_nf_bits_to_f32(any_nan ? QS_NF_QNAN_BITS_F32 : umin);
}

// Atomically OR `QS_DET2_POISON_BIT` into `y_ovf[0]` (device `atomic_uint*` or `uint*`).
QS_NF_FUNC void qs_det2_mark_poison(device metal::atomic_uint* ovf_flag) {
    metal::atomic_fetch_or_explicit(ovf_flag, QS_DET2_POISON_BIT, metal::memory_order_relaxed);
}

QS_NF_FUNC void qs_det2_mark_poison(device uint* ovf_flag) {
    metal::atomic_fetch_or_explicit(
        reinterpret_cast<device metal::atomic_uint*>(ovf_flag),
        QS_DET2_POISON_BIT,
        metal::memory_order_relaxed);
}

#elif defined(QS_KERNEL_H) && !defined(QS_HOST_ABI_CHECK)

QS_NF_FUNC void qs_det2_mark_poison(QS_GLOBAL_PTR(qs_u32) ovf_flag) {
    (void)qs_atomic_or_u32(ovf_flag, QS_DET2_POISON_BIT);
}

#else

QS_NF_FUNC void qs_det2_mark_poison(qs_nf_u32* ovf_flag) {
    *ovf_flag |= QS_DET2_POISON_BIT;
}

#endif

#endif // QS_NONFINITE_H
