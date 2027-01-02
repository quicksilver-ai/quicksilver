// SPDX-License-Identifier: Apache-2.0
// Copyright © 2023-2026 Apple Inc.
// The max, min, clamp and relu helpers follow MLX v0.33.0 binary_ops.h and its reductions (MIT, see NOTICE). Changes: rewritten on the bits of the numbers; all else is Quicksilver-authored.
// Quicksilver Single-Owner Non-Finite Propagation & MLX Float-Ordering Header
// (`src/metal/qs_nonfinite.h`).
//
// Invariant: a NaN or Inf entering a GPU kernel is either passed on in its output
// or sets the kernel's overflow/non-finite flag; it never silently becomes a finite value.
//
// Single authoritative owner (included by `packages/quickgroup-common/include/qs_kernel.h`
// and directly usable by standalone Metal 3.2/4.0, CUDA/HIP, and host C/C++14 code):
//   - Bitwise NaN/Inf/finite predicates & canonical qNaN (`qs_isnan_f32_bits`,
//     `qs_isnan_f32`, `qs_is_nan_f32`, `qs_isfinite`, `qs_is_nonfinite_f32`,
//     `qs_is_inf_f32`, `qs_qnan_f32`).
//   - Single MLX 0.33.0 float order key (`qs_f32_bits_to_order_key`), where -0.0, +0.0,
//     and all f32 subnormals (`(u & 0x7F800000u) == 0u`) collapse to `0x80000000u` to
//     match Apple GPU hardware DAZ/FTZ identically across `precise`, `mlx_safe`, and `fast`.
//   - MLX 0.33.0 scalar max/min/clamp/relu helpers built strictly on that one order key:
//       * `qs_fmax_mlx_ge` / `qs_fmin_mlx_le` -> MLX CumMax/CumMin & Reduce Max/Min
//       * `qs_fmax_mlx_gt` / `qs_fmin_mlx_lt` (and `qs_max_nan_f32` / `qs_min_nan_f32`)
//         -> MLX binary_ops.h Maximum / Minimum
//       * `qs_clamp_nan_f32` -> MLX clip(x, lo, hi) = Minimum(Maximum(x, lo), hi)
//       * `qs_relu_nan_f32`  -> MLX nn.relu(x) = Maximum(x, 0.0f)
//       * `qs_floor_nonfinite_f32` -> positive-floor clamp letting NaN and -Inf pass through
//   - Safe masked-empty division (`qs_safe_div_or_zero_f32`) preserving non-finite
//     numerators (including NaN from `V` on fully masked rows where `denom == +/-0.0f`).
//   - Metal simdgroup NaN-propagating reductions (`qs_simd_max_nan_f32`,
//     `qs_simd_min_nan_f32`) returning canonical `0x7FC00000u` qNaN (matching MLX
//     reduce max/min).
//   - Scale of a symmetric int8 block: max of |x| and floor on the bits (`qs_abs_bits_f32`,
//     `qs_absmax_bits_f32`, `qs_simd_absmax_f32` on Metal, `qs_floor_scale_f32`).
//   - DET_I32=2 poison flag (`QS_DET2_POISON_BIT` / `qs_det2_mark_poison`).
//
// Strictly C++14 (and C11 on host) compatible; zero RTTI, exceptions, or stack allocas.

#ifndef QS_NONFINITE_H
#define QS_NONFINITE_H

#if defined(QS_KERNEL_H)

typedef qs_u32 qs_nf_u32;
typedef qs_i32 qs_nf_i32;

#define QS_NF_FUNC QS_FUNC QS_FORCEINLINE

QS_NF_FUNC qs_nf_u32 qs_nf_f32_to_bits(float x) {
    return qs_f32_to_bits(x);
}

QS_NF_FUNC float qs_nf_bits_to_f32(qs_nf_u32 b) {
    return qs_bits_to_f32(b);
}

#elif defined(__METAL_VERSION__)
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

// ── Single-owner bitwise IEEE-754 predicates & canonical qNaN (#922, #1190) ──

// True iff raw IEEE-754 f32 bits `b` encode any NaN (quiet or signaling, either sign).
QS_NF_FUNC bool qs_isnan_f32_bits(qs_nf_u32 b) {
    return (b & QS_NF_ABS_MASK_F32) > QS_NF_EXP_MASK_F32;
}

// True iff `x` is IEEE-754 NaN (quiet or signaling, either sign); immune to `-ffast-math`.
QS_NF_FUNC bool qs_isnan_f32(float x) {
    return qs_isnan_f32_bits(qs_nf_f32_to_bits(x));
}

// Alias for `qs_isnan_f32(x)` sharing the single bit predicate.
QS_NF_FUNC bool qs_is_nan_f32(float x) {
    return qs_isnan_f32(x);
}

// True iff `x` is finite (neither +/-Inf nor NaN); raw bit mask, immune to `-ffast-math`.
QS_NF_FUNC bool qs_isfinite(float x) {
    return (qs_nf_f32_to_bits(x) & QS_NF_EXP_MASK_F32) != QS_NF_EXP_MASK_F32;
}

// True iff `x` is +/-Inf or NaN; exact logical complement of `qs_isfinite(x)`.
QS_NF_FUNC bool qs_is_nonfinite_f32(float x) {
    return !qs_isfinite(x);
}

// True iff `x` is +/-Inf.
QS_NF_FUNC bool qs_is_inf_f32(float x) {
    return (qs_nf_f32_to_bits(x) & QS_NF_ABS_MASK_F32) == QS_NF_EXP_MASK_F32;
}

// Canonical IEEE-754 quiet NaN (`0x7FC00000u`).
QS_NF_FUNC float qs_qnan_f32(void) {
    return qs_nf_bits_to_f32(QS_NF_QNAN_BITS_F32);
}

// ── Single-owner MLX 0.33.0 float order key & scalar max/min (#922, #1190) ──
//
// Bit-level NaN detection (`qs_isnan_f32_bits`) and integer order-key comparison
// (`qs_f32_bits_to_order_key`) keep semantics identical across `precise`, `mlx_safe`,
// and `fast` and independent of hardware DAZ/FTZ:
//   - -0.0, +0.0, and all f32 subnormals (`(u & 0x7F800000u) == 0u`) collapse to `0x80000000u`.
//   - Normal and +/-Inf values preserve exact IEEE-754 ascending unsigned order.
QS_NF_FUNC qs_nf_u32 qs_f32_bits_to_order_key(qs_nf_u32 u) {
    if ((u & QS_NF_EXP_MASK_F32) == 0u) return 0x80000000u;
    return ((u & 0x80000000u) != 0u) ? (~u) : (u ^ 0x80000000u);
}

// Maximum matching MLX 0.33.0 `CumMax::combine(cur, prev)` and `Reduce Max::operator()(acc, val)`:
//   - NaN payload: returns canonical quiet NaN `0x7FC00000u` (`qs_qnan_f32()`) if either arg is NaN.
//   - +/-0, subnormals, ties: all zeros/subnormals share key `0x80000000u`; ties select first arg `a` (`>=`).
QS_NF_FUNC float qs_fmax_mlx_ge(float a, float b) {
    const qs_nf_u32 ua = qs_nf_f32_to_bits(a);
    const qs_nf_u32 ub = qs_nf_f32_to_bits(b);
    if (qs_isnan_f32_bits(ua) || qs_isnan_f32_bits(ub)) return qs_qnan_f32();
    return qs_nf_bits_to_f32((qs_f32_bits_to_order_key(ua) >= qs_f32_bits_to_order_key(ub)) ? ua : ub);
}

// Minimum matching MLX 0.33.0 `CumMin::combine(cur, prev)` and `Reduce Min::operator()(acc, val)`:
//   - NaN payload: returns canonical quiet NaN `0x7FC00000u` (`qs_qnan_f32()`) if either arg is NaN.
//   - +/-0, subnormals, ties: all zeros/subnormals share key `0x80000000u`; ties select first arg `a` (`<=`).
QS_NF_FUNC float qs_fmin_mlx_le(float a, float b) {
    const qs_nf_u32 ua = qs_nf_f32_to_bits(a);
    const qs_nf_u32 ub = qs_nf_f32_to_bits(b);
    if (qs_isnan_f32_bits(ua) || qs_isnan_f32_bits(ub)) return qs_qnan_f32();
    return qs_nf_bits_to_f32((qs_f32_bits_to_order_key(ua) <= qs_f32_bits_to_order_key(ub)) ? ua : ub);
}

// Binary elementwise max matching MLX 0.33.0 `binary_ops.h Maximum(a, b)` and `clip`:
//   - NaN payload: preserves `a`'s exact NaN bits if `a` is NaN, else `b`'s exact NaN bits if `b` is NaN.
//   - +/-0, subnormals, ties: all zeros/subnormals share key `0x80000000u`; ties select second arg `b` (`>`).
QS_NF_FUNC float qs_fmax_mlx_gt(float a, float b) {
    const qs_nf_u32 ua = qs_nf_f32_to_bits(a);
    const qs_nf_u32 ub = qs_nf_f32_to_bits(b);
    if (qs_isnan_f32_bits(ua)) return qs_nf_bits_to_f32(ua);
    if (qs_isnan_f32_bits(ub)) return qs_nf_bits_to_f32(ub);
    return qs_nf_bits_to_f32((qs_f32_bits_to_order_key(ua) > qs_f32_bits_to_order_key(ub)) ? ua : ub);
}

// Binary elementwise min matching MLX 0.33.0 `binary_ops.h Minimum(a, b)` and `clip`:
//   - NaN payload: preserves `a`'s exact NaN bits if `a` is NaN, else `b`'s exact NaN bits if `b` is NaN.
//   - +/-0, subnormals, ties: all zeros/subnormals share key `0x80000000u`; ties select second arg `b` (`<`).
QS_NF_FUNC float qs_fmin_mlx_lt(float a, float b) {
    const qs_nf_u32 ua = qs_nf_f32_to_bits(a);
    const qs_nf_u32 ub = qs_nf_f32_to_bits(b);
    if (qs_isnan_f32_bits(ua)) return qs_nf_bits_to_f32(ua);
    if (qs_isnan_f32_bits(ub)) return qs_nf_bits_to_f32(ub);
    return qs_nf_bits_to_f32((qs_f32_bits_to_order_key(ua) < qs_f32_bits_to_order_key(ub)) ? ua : ub);
}

// Convenience aliases delegating directly to `qs_fmax_mlx_gt` / `qs_fmin_mlx_lt`
// (MLX `binary_ops.h Maximum` / `Minimum`: preserves `a`-then-`b` NaN payload, ties select `b`,
// +/-0 and subnormals share key `0x80000000u`).
QS_NF_FUNC float qs_max_nan_f32(float a, float b) {
    return qs_fmax_mlx_gt(a, b);
}

QS_NF_FUNC float qs_min_nan_f32(float a, float b) {
    return qs_fmin_mlx_lt(a, b);
}

// NaN-propagating clamp matching MLX 0.33.0 `clip(x, lo, hi)` = `Minimum(Maximum(x, lo), hi)`:
//   - NaN payload: preserves exact NaN bits (`x` first, then `lo`, then `hi`).
//   - +/-0, subnormals, ties: shares `qs_f32_bits_to_order_key` (`0x80000000u`); ties select `lo`
//     on the lower bound and `hi` on the upper bound.
QS_NF_FUNC float qs_clamp_nan_f32(float x, float lo, float hi) {
    return qs_fmin_mlx_lt(qs_fmax_mlx_gt(x, lo), hi);
}

// NaN-propagating ReLU matching MLX 0.33.0 `nn.relu(x)` = `Maximum(x, 0.0f)`:
//   - NaN payload: preserves `x`'s exact NaN bit pattern verbatim.
//   - +/-0, subnormals, ties: -0.0, all f32 subnormals (DAZ/FTZ), and values < 0 map to +0.0f.
//   - On Apple Metal safe math (`precise`, `mlx_safe`, `mlx_stock` — all define
//     `QS_REQUIRE_PRECISE=1` with `-fmetal-math-mode=safe` and no fast-math), `fcmp ole` +
//     `select` is bit-identical (Apple GPU hardware DAZ/FTZ flushes positive subnormals to
//     `+0.0f` before the compare) while avoiding bitcast/integer overhead; `.fast` and host
//     targets keep the bitwise order-key path.
QS_NF_FUNC float qs_relu_nan_f32(float x) {
#if defined(__METAL_VERSION__) && defined(QS_REQUIRE_PRECISE) && !defined(__FAST_MATH__) && !defined(QS_FAST_MATH)
    return (!(x <= 0.0f)) ? x : 0.0f;
#else
    return qs_fmax_mlx_gt(x, 0.0f);
#endif
}

// Non-finite-preserving floor (e.g. `max(v, 1e-20f)` on positive scale/variance denominators):
//   - Unlike MLX `Maximum(x, lo)` (`qs_max_nan_f32`), which maps `-Inf` to `lo`, this helper
//     lets BOTH `NaN` and `-Inf` (as well as `+Inf`) pass through verbatim so negative-infinity
//     scale inputs are never silently clamped to a finite floor.
//   - NaN payload: preserves `x`'s exact NaN bits if `x` is NaN, else `lo`'s if `lo` is NaN.
//   - Finite `x` with non-NaN `lo`: matches `qs_fmax_mlx_gt(x, lo)`.
QS_NF_FUNC float qs_floor_nonfinite_f32(float x, float lo) {
#if defined(__METAL_VERSION__) && defined(QS_REQUIRE_PRECISE) && !defined(__FAST_MATH__) && !defined(QS_FAST_MATH)
    if (qs_isnan_f32(lo)) return qs_isnan_f32(x) ? x : lo;
    return ((x > lo) || !(x >= -3.402823466e+38f)) ? x : lo;
#else
    const qs_nf_u32 ux = qs_nf_f32_to_bits(x);
    const qs_nf_u32 ulo = qs_nf_f32_to_bits(lo);
    if (qs_isnan_f32_bits(ux)) return qs_nf_bits_to_f32(ux);
    if (qs_isnan_f32_bits(ulo)) return qs_nf_bits_to_f32(ulo);
    if (qs_is_inf_f32(x)) return qs_nf_bits_to_f32(ux);
    return qs_fmax_mlx_gt(x, lo);
#endif
}

// ── Max of |x| and the floor of a symmetric int8 scale, on the bits ──
//
// For non-negative floats the order of the bits as uint is the order of the values, and every NaN sorts above
// +Inf, which sorts above every finite value. So one integer max keeps a NaN or an Inf without a test of its own,
// where `max(float, float)` and `simd_max(float)` drop a NaN. Fast math cannot change it.
//
//     uint m = qs_abs_bits_f32(v0);                // the first value: no max
//     m = qs_absmax_bits_f32(m, v1);               // one call for each further value
//     const float a = qs_simd_absmax_f32(m);       // Metal: over the simdgroup
//     const float s = qs_floor_scale_f32(a / 127.0f, 1e-20f);

// Bits of |x|: the start of a max. (The Metal compiler does not remove a max with 0u.)
QS_NF_FUNC qs_nf_u32 qs_abs_bits_f32(float x) {
    return qs_nf_f32_to_bits(x) & QS_NF_ABS_MASK_F32;
}

// Max of `acc` (bits of a max of |x|) and the bits of |x|.
QS_NF_FUNC qs_nf_u32 qs_absmax_bits_f32(qs_nf_u32 acc, float x) {
    const qs_nf_u32 u = qs_abs_bits_f32(x);
#if defined(__METAL_VERSION__)
    return metal::max(acc, u);
#else
    return (acc > u) ? acc : u;
#endif
}

// `max(q, lo)` for a scale `q` that is +0, positive or NaN, and a floor `lo` that is a positive normal number.
//   - A NaN or +Inf in `q` passes through.
//   - Finite `q`: the bits of the float max. A subnormal `q` is below every allowed `lo`, so it does not matter
//     whether the hardware flushes subnormals.
//   - `lo` must not be 0 or subnormal: then a subnormal `q` would pass here where a flushing float max returns `lo`.
QS_NF_FUNC float qs_floor_scale_f32(float q, float lo) {
    const qs_nf_u32 uq = qs_nf_f32_to_bits(q);
    const qs_nf_u32 ulo = qs_nf_f32_to_bits(lo);
#if defined(__METAL_VERSION__)
    return qs_nf_bits_to_f32(metal::max(uq, ulo));
#else
    return qs_nf_bits_to_f32((uq > ulo) ? uq : ulo);
#endif
}

// Safe division for masked-empty attention/softmax rows where `denom` may be exact +/-0.0f:
//   - All NaN, +/-Inf, and +/-0.0f denominator cases are resolved purely on raw IEEE-754
//     `uint32_t` bits BEFORE `num / denom`, so `-ffast-math` (`nnan`/`ninf`/`arcp`) can never
//     fold `1.0f / NaN`, `Inf / Inf`, or `NaN / 0.0f` to finite values on any CPU or GPU.
//   - Returns +0.0f ONLY when `denom` is +/-0.0f AND `qs_isfinite(num)` is true.
//   - If `num` is NaN (including fully masked rows where `denom == +/-0.0f` and `V` has NaN),
//     preserves `num`'s exact NaN bit pattern.
//   - If `denom` is NaN, preserves `denom`'s exact NaN bit pattern.
//   - If `num` and `denom` are both +/-Inf, returns canonical `0x7FC00000u` qNaN.
//   - If `num` is +/-Inf and `denom` is finite (including +/-0.0f), returns +/-Inf with XOR sign.
//   - If `num` is finite and `denom` is +/-Inf, returns +/-0.0f with XOR sign.
//   - Note: under `-ffast-math` (`arcp`), the final `num / denom` may lower to a reciprocal
//     multiply (fine for `mlx_safe`, which keeps precise division).
QS_NF_FUNC float qs_safe_div_or_zero_f32(float num, float denom) {
    const qs_nf_u32 un = qs_nf_f32_to_bits(num);
    const qs_nf_u32 ud = qs_nf_f32_to_bits(denom);
    const bool num_nan = qs_isnan_f32_bits(un);
    const bool den_nan = qs_isnan_f32_bits(ud);
    const bool num_inf = (un & QS_NF_ABS_MASK_F32) == QS_NF_EXP_MASK_F32;
    const bool den_inf = (ud & QS_NF_ABS_MASK_F32) == QS_NF_EXP_MASK_F32;
    const bool den_zero = (ud & QS_NF_ABS_MASK_F32) == 0u;
    const qs_nf_u32 sign = (un ^ ud) & 0x80000000u;
    if (num_nan) return qs_nf_bits_to_f32(un);
    if (den_nan) return qs_nf_bits_to_f32(ud);
    if (num_inf && den_inf) return qs_qnan_f32();
    if (num_inf) return qs_nf_bits_to_f32(sign | QS_NF_EXP_MASK_F32);
    if (den_inf) return qs_nf_bits_to_f32(sign);
    if (den_zero) return 0.0f;
    return num / denom;
}

#if defined(__METAL_VERSION__)

// NaN-propagating 32-lane simdgroup max matching MLX 0.33.0 `Reduce Max`:
//   - NaN payload: returns canonical quiet NaN `0x7FC00000u` (`qs_qnan_f32()`) if ANY lane is NaN.
//   - When all lanes are non-NaN, delegates to hardware `metal::simd_max(v)` (safe under both
//     `MTLMathModeSafe` and `-fmetal-math-mode=fast`).
QS_NF_FUNC float qs_simd_max_nan_f32(float v) {
    const bool any_nan = metal::simd_any(qs_isnan_f32(v));
    const qs_nf_u32 umax = qs_nf_f32_to_bits(metal::simd_max(v));
    return qs_nf_bits_to_f32(any_nan ? QS_NF_QNAN_BITS_F32 : umax);
}

// NaN-propagating 32-lane simdgroup min matching MLX 0.33.0 `Reduce Min`:
//   - NaN payload: returns canonical quiet NaN `0x7FC00000u` (`qs_qnan_f32()`) if ANY lane is NaN.
//   - When all lanes are non-NaN, delegates to hardware `metal::simd_min(v)` (safe under both
//     `MTLMathModeSafe` and `-fmetal-math-mode=fast`).
QS_NF_FUNC float qs_simd_min_nan_f32(float v) {
    const bool any_nan = metal::simd_any(qs_isnan_f32(v));
    const qs_nf_u32 umin = qs_nf_f32_to_bits(metal::simd_min(v));
    return qs_nf_bits_to_f32(any_nan ? QS_NF_QNAN_BITS_F32 : umin);
}

// Max over the simdgroup of the bits that `qs_absmax_bits_f32` gives, as a float. NaN in any lane gives NaN.
QS_NF_FUNC float qs_simd_absmax_f32(qs_nf_u32 lane_bits) {
    return qs_nf_bits_to_f32(metal::simd_max(lane_bits));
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
