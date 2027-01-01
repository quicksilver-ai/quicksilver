// SPDX-License-Identifier: Apache-2.0
// Host C++14 bit-exact unit tests for `packages/qs_nonfinite/qs_nonfinite.h`.
// Compiled and run under BOTH strict IEEE (`-O2`) and aggressive FP (`-fno-honor-nans` /
// `-ffast-math`) modes to prove zero NaN-dropping or fast-math folding on every helper.

#include "qs_nonfinite.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint32_t f2u(float f) {
    return qs_nf_f32_to_bits(f);
}

static float u2f(uint32_t u) {
    return qs_nf_bits_to_f32(u);
}

static void fail_at(const char* expr, int line, uint32_t got, uint32_t want) {
    fprintf(stderr, "qs_nonfinite_host_test FAIL line %d: %s (got=0x%08x want=0x%08x)\n",
            line, expr, got, want);
    exit(1);
}

#define CHECK_BOOL(expr, want) \
    do { \
        const bool _g = (expr); \
        const bool _w = (want); \
        if (_g != _w) fail_at(#expr, __LINE__, _g ? 1u : 0u, _w ? 1u : 0u); \
    } while (0)

#define CHECK_U32(expr, want) \
    do { \
        const uint32_t _g = (expr); \
        const uint32_t _w = (want); \
        if (_g != _w) fail_at(#expr, __LINE__, _g, _w); \
    } while (0)

#define CHECK_BITS(expr, want_bits) \
    do { \
        const uint32_t _g = f2u((expr)); \
        const uint32_t _w = (want_bits); \
        if (_g != _w) fail_at(#expr, __LINE__, _g, _w); \
    } while (0)

#define CHECK_IS_NAN(expr) \
    do { \
        const float _v = (expr); \
        if (!qs_isnan_f32(_v)) fail_at(#expr, __LINE__, f2u(_v), QS_NF_QNAN_BITS_F32); \
    } while (0)

// Volatile barrier prevents constant-folding inputs at compile time so the
// compiled helper code itself executes under both strict and fast-math flags.
static float hide(float x) {
    volatile float v = x;
    return v;
}

int main() {
    const float pos_zero = hide(u2f(0x00000000u));
    const float neg_zero = hide(u2f(0x80000000u));
    const float pos_sub  = hide(u2f(0x00000001u));
    const float neg_sub  = hide(u2f(0x80000001u));
    const float pos_norm = hide(u2f(0x00800000u));
    const float neg_norm = hide(u2f(0x80800000u));
    const float pos_one  = hide(1.0f);
    const float neg_one  = hide(-1.0f);
    const float pos_two  = hide(2.0f);
    const float neg_two  = hide(-2.0f);
    const float pos_max  = hide(u2f(0x7F7FFFFFu));
    const float neg_max  = hide(u2f(0xFF7FFFFFu));
    const float pos_inf  = hide(u2f(0x7F800000u));
    const float neg_inf  = hide(u2f(0xFF800000u));
    const float pos_qnan = hide(u2f(0x7FC00000u));
    const float neg_qnan = hide(u2f(0xFFC00000u));
    const float pos_snan = hide(u2f(0x7F800001u));
    const float neg_snan = hide(u2f(0xFF800001u));
    const float pay_nan  = hide(u2f(0x7FC12345u));

    // 1. Single-owner predicates & canonical qNaN
    CHECK_BITS(qs_qnan_f32(), 0x7FC00000u);
    const float finites[] = { pos_zero, neg_zero, pos_sub, neg_sub, pos_norm, neg_norm, pos_one, neg_one, pos_max, neg_max };
    for (size_t i = 0; i < sizeof(finites) / sizeof(finites[0]); ++i) {
        CHECK_BOOL(qs_isnan_f32_bits(f2u(finites[i])), false);
        CHECK_BOOL(qs_isnan_f32(finites[i]), false);
        CHECK_BOOL(qs_is_nan_f32(finites[i]), false);
        CHECK_BOOL(qs_isfinite(finites[i]), true);
        CHECK_BOOL(qs_is_nonfinite_f32(finites[i]), false);
        CHECK_BOOL(qs_is_inf_f32(finites[i]), false);
    }
    CHECK_BOOL(qs_isnan_f32(pos_inf), false);
    CHECK_BOOL(qs_isnan_f32(neg_inf), false);
    CHECK_BOOL(qs_isfinite(pos_inf), false);
    CHECK_BOOL(qs_isfinite(neg_inf), false);
    CHECK_BOOL(qs_is_nonfinite_f32(pos_inf), true);
    CHECK_BOOL(qs_is_nonfinite_f32(neg_inf), true);
    CHECK_BOOL(qs_is_inf_f32(pos_inf), true);
    CHECK_BOOL(qs_is_inf_f32(neg_inf), true);

    const float nans[] = { pos_qnan, neg_qnan, pos_snan, neg_snan, pay_nan };
    for (size_t i = 0; i < sizeof(nans) / sizeof(nans[0]); ++i) {
        CHECK_BOOL(qs_isnan_f32_bits(f2u(nans[i])), true);
        CHECK_BOOL(qs_isnan_f32(nans[i]), true);
        CHECK_BOOL(qs_is_nan_f32(nans[i]), true);
        CHECK_BOOL(qs_isfinite(nans[i]), false);
        CHECK_BOOL(qs_is_nonfinite_f32(nans[i]), true);
        CHECK_BOOL(qs_is_inf_f32(nans[i]), false);
    }

    // 2. Single-owner MLX order key (DAZ/FTZ: +/-0 and all f32 subnormals collapse to 0x80000000u)
    CHECK_U32(qs_f32_bits_to_order_key(0x00000000u), 0x80000000u);
    CHECK_U32(qs_f32_bits_to_order_key(0x80000000u), 0x80000000u);
    CHECK_U32(qs_f32_bits_to_order_key(0x00000001u), 0x80000000u);
    CHECK_U32(qs_f32_bits_to_order_key(0x80000001u), 0x80000000u);
    CHECK_U32(qs_f32_bits_to_order_key(0x007FFFFFu), 0x80000000u);
    CHECK_U32(qs_f32_bits_to_order_key(0x807FFFFFu), 0x80000000u);
    CHECK_BOOL(qs_f32_bits_to_order_key(0xFF800000u) < qs_f32_bits_to_order_key(0x80800000u), true);
    CHECK_BOOL(qs_f32_bits_to_order_key(0x80800000u) < 0x80000000u, true);
    CHECK_BOOL(0x80000000u < qs_f32_bits_to_order_key(0x00800000u), true);
    CHECK_BOOL(qs_f32_bits_to_order_key(0x00800000u) < qs_f32_bits_to_order_key(0x7F800000u), true);

    // 3. MLX Reduce/CumMax/CumMin helpers: qs_fmax_mlx_ge / qs_fmin_mlx_le
    //    (canonical 0x7FC00000u qNaN; ties including +/-0 and subnormals select first arg `a`).
    CHECK_BITS(qs_fmax_mlx_ge(pos_one, neg_two), f2u(pos_one));
    CHECK_BITS(qs_fmax_mlx_ge(neg_zero, pos_zero), 0x80000000u);
    CHECK_BITS(qs_fmax_mlx_ge(pos_zero, neg_zero), 0x00000000u);
    CHECK_BITS(qs_fmax_mlx_ge(neg_sub, pos_zero), 0x80000001u);
    CHECK_BITS(qs_fmax_mlx_ge(pay_nan, pos_inf), 0x7FC00000u);
    CHECK_BITS(qs_fmax_mlx_ge(pos_inf, pay_nan), 0x7FC00000u);

    CHECK_BITS(qs_fmin_mlx_le(pos_one, neg_two), f2u(neg_two));
    CHECK_BITS(qs_fmin_mlx_le(pos_zero, neg_zero), 0x00000000u);
    CHECK_BITS(qs_fmin_mlx_le(neg_zero, pos_zero), 0x80000000u);
    CHECK_BITS(qs_fmin_mlx_le(pay_nan, neg_inf), 0x7FC00000u);
    CHECK_BITS(qs_fmin_mlx_le(neg_inf, pay_nan), 0x7FC00000u);

    // 4. MLX binary Maximum/Minimum helpers: qs_fmax_mlx_gt / qs_fmin_mlx_lt & qs_max_nan_f32 / qs_min_nan_f32
    //    (preserves `a` then `b` NaN payload; ties including +/-0 and subnormals select second arg `b`).
    CHECK_BITS(qs_max_nan_f32(pos_one, neg_two), f2u(pos_one));
    CHECK_BITS(qs_max_nan_f32(neg_two, pos_one), f2u(pos_one));
    CHECK_BITS(qs_max_nan_f32(neg_one, neg_two), f2u(neg_one));
    CHECK_BITS(qs_max_nan_f32(neg_zero, pos_zero), 0x00000000u);
    CHECK_BITS(qs_max_nan_f32(pos_zero, neg_zero), 0x80000000u);
    CHECK_BITS(qs_max_nan_f32(pos_sub, pos_zero), 0x00000000u);
    CHECK_BITS(qs_max_nan_f32(pos_inf, neg_inf), 0x7F800000u);
    CHECK_BITS(qs_max_nan_f32(pay_nan, pos_inf), 0x7FC12345u);
    CHECK_BITS(qs_max_nan_f32(pos_inf, pay_nan), 0x7FC12345u);
    CHECK_BITS(qs_max_nan_f32(neg_qnan, pos_one), 0xFFC00000u);
    CHECK_BITS(qs_max_nan_f32(pos_one, neg_snan), 0xFF800001u);
    CHECK_BITS(qs_max_nan_f32(pay_nan, neg_qnan), 0x7FC12345u);

    CHECK_BITS(qs_min_nan_f32(pos_one, neg_two), f2u(neg_two));
    CHECK_BITS(qs_min_nan_f32(neg_two, pos_one), f2u(neg_two));
    CHECK_BITS(qs_min_nan_f32(neg_one, neg_two), f2u(neg_two));
    CHECK_BITS(qs_min_nan_f32(pos_zero, neg_zero), 0x80000000u);
    CHECK_BITS(qs_min_nan_f32(neg_zero, pos_zero), 0x00000000u);
    CHECK_BITS(qs_min_nan_f32(pos_inf, neg_inf), 0xFF800000u);
    CHECK_BITS(qs_min_nan_f32(pay_nan, neg_inf), 0x7FC12345u);
    CHECK_BITS(qs_min_nan_f32(neg_inf, pay_nan), 0x7FC12345u);
    CHECK_BITS(qs_min_nan_f32(neg_qnan, pos_one), 0xFFC00000u);
    CHECK_BITS(qs_min_nan_f32(pos_one, pos_snan), 0x7F800001u);

    // 5. qs_clamp_nan_f32 (MLX clip = Minimum(Maximum(x, lo), hi))
    CHECK_BITS(qs_clamp_nan_f32(pos_zero, neg_one, pos_one), 0x00000000u);
    CHECK_BITS(qs_clamp_nan_f32(neg_zero, pos_zero, pos_one), 0x00000000u);
    CHECK_BITS(qs_clamp_nan_f32(neg_two, neg_one, pos_one), f2u(neg_one));
    CHECK_BITS(qs_clamp_nan_f32(pos_two, neg_one, pos_one), f2u(pos_one));
    CHECK_BITS(qs_clamp_nan_f32(neg_inf, neg_one, pos_one), f2u(neg_one));
    CHECK_BITS(qs_clamp_nan_f32(pos_inf, neg_one, pos_one), f2u(pos_one));
    CHECK_BITS(qs_clamp_nan_f32(pay_nan, neg_one, pos_one), 0x7FC12345u);
    CHECK_BITS(qs_clamp_nan_f32(neg_qnan, neg_one, pos_one), 0xFFC00000u);
    CHECK_BITS(qs_clamp_nan_f32(pos_snan, neg_one, pos_one), 0x7F800001u);
    CHECK_BITS(qs_clamp_nan_f32(pos_zero, pay_nan, pos_one), 0x7FC12345u);
    CHECK_BITS(qs_clamp_nan_f32(pos_zero, neg_one, neg_qnan), 0xFFC00000u);

    // 6. qs_relu_nan_f32 (MLX nn.relu = Maximum(x, 0.0f))
    CHECK_BITS(qs_relu_nan_f32(neg_inf), 0x00000000u);
    CHECK_BITS(qs_relu_nan_f32(neg_max), 0x00000000u);
    CHECK_BITS(qs_relu_nan_f32(neg_one), 0x00000000u);
    CHECK_BITS(qs_relu_nan_f32(neg_norm), 0x00000000u);
    CHECK_BITS(qs_relu_nan_f32(neg_sub), 0x00000000u);
    CHECK_BITS(qs_relu_nan_f32(neg_zero), 0x00000000u);
    CHECK_BITS(qs_relu_nan_f32(pos_zero), 0x00000000u);
    CHECK_BITS(qs_relu_nan_f32(pos_sub), 0x00000000u);
    CHECK_BITS(qs_relu_nan_f32(pos_norm), 0x00800000u);
    CHECK_BITS(qs_relu_nan_f32(pos_one), f2u(pos_one));
    CHECK_BITS(qs_relu_nan_f32(pos_max), 0x7F7FFFFFu);
    CHECK_BITS(qs_relu_nan_f32(pos_inf), 0x7F800000u);
    CHECK_BITS(qs_relu_nan_f32(pos_qnan), 0x7FC00000u);
    CHECK_BITS(qs_relu_nan_f32(neg_qnan), 0xFFC00000u);
    CHECK_BITS(qs_relu_nan_f32(pos_snan), 0x7F800001u);
    CHECK_BITS(qs_relu_nan_f32(neg_snan), 0xFF800001u);
    CHECK_BITS(qs_relu_nan_f32(pay_nan), 0x7FC12345u);

    // 6b. qs_floor_nonfinite_f32 (lets NaN and -Inf pass through instead of clamping -Inf to lo)
    const float eps_lo = hide(1e-20f);
    CHECK_BITS(qs_floor_nonfinite_f32(neg_inf, eps_lo), 0xFF800000u);
    CHECK_BITS(qs_floor_nonfinite_f32(neg_max, eps_lo), f2u(eps_lo));
    CHECK_BITS(qs_floor_nonfinite_f32(neg_one, eps_lo), f2u(eps_lo));
    CHECK_BITS(qs_floor_nonfinite_f32(neg_zero, eps_lo), f2u(eps_lo));
    CHECK_BITS(qs_floor_nonfinite_f32(pos_zero, eps_lo), f2u(eps_lo));
    CHECK_BITS(qs_floor_nonfinite_f32(pos_sub, eps_lo), f2u(eps_lo));
    CHECK_BITS(qs_floor_nonfinite_f32(pos_norm, eps_lo), f2u(eps_lo));
    CHECK_BITS(qs_floor_nonfinite_f32(pos_one, eps_lo), f2u(pos_one));
    CHECK_BITS(qs_floor_nonfinite_f32(pos_max, eps_lo), 0x7F7FFFFFu);
    CHECK_BITS(qs_floor_nonfinite_f32(pos_inf, eps_lo), 0x7F800000u);
    CHECK_BITS(qs_floor_nonfinite_f32(pos_qnan, eps_lo), 0x7FC00000u);
    CHECK_BITS(qs_floor_nonfinite_f32(neg_qnan, eps_lo), 0xFFC00000u);
    CHECK_BITS(qs_floor_nonfinite_f32(pos_snan, eps_lo), 0x7F800001u);
    CHECK_BITS(qs_floor_nonfinite_f32(pay_nan, eps_lo), 0x7FC12345u);
    CHECK_BITS(qs_floor_nonfinite_f32(neg_inf, pay_nan), 0x7FC12345u);
    CHECK_BITS(qs_floor_nonfinite_f32(pos_inf, pay_nan), 0x7FC12345u);
    CHECK_BITS(qs_floor_nonfinite_f32(pos_qnan, pay_nan), 0x7FC00000u);
    CHECK_BITS(qs_floor_nonfinite_f32(neg_zero, pos_zero), 0x00000000u);
    CHECK_BITS(qs_floor_nonfinite_f32(pos_sub, pos_zero), 0x00000000u);

    // 6c. qs_abs_bits_f32 / qs_absmax_bits_f32: |x| on the bits; NaN > Inf > finite, in any order of the calls
    CHECK_U32(qs_abs_bits_f32(neg_zero), 0x00000000u);
    CHECK_U32(qs_abs_bits_f32(neg_sub), 0x00000001u);
    CHECK_U32(qs_abs_bits_f32(neg_two), 0x40000000u);
    CHECK_U32(qs_abs_bits_f32(neg_inf), 0x7F800000u);
    CHECK_U32(qs_absmax_bits_f32(qs_abs_bits_f32(neg_two), pos_one), 0x40000000u);
    CHECK_U32(qs_absmax_bits_f32(qs_abs_bits_f32(pos_one), neg_two), 0x40000000u);
    CHECK_U32(qs_absmax_bits_f32(qs_abs_bits_f32(pos_max), neg_inf), 0x7F800000u);
    CHECK_U32(qs_absmax_bits_f32(qs_abs_bits_f32(neg_inf), pos_max), 0x7F800000u);
    for (size_t i = 0; i < sizeof(nans) / sizeof(nans[0]); ++i) {
        const uint32_t nan_abs = f2u(nans[i]) & 0x7FFFFFFFu;
        CHECK_U32(qs_abs_bits_f32(nans[i]), nan_abs);
        CHECK_U32(qs_absmax_bits_f32(qs_abs_bits_f32(nans[i]), pos_inf), nan_abs);
        CHECK_U32(qs_absmax_bits_f32(qs_abs_bits_f32(neg_inf), nans[i]), nan_abs);
        CHECK_U32(qs_absmax_bits_f32(qs_abs_bits_f32(pos_one), nans[i]), nan_abs);
    }

    // 6d. qs_floor_scale_f32: the float max for a finite scale and a positive normal floor; NaN and +Inf pass
    const float floors[] = { pos_norm, eps_lo, pos_one, pos_max };
    const float scales[] = { pos_zero, pos_sub, hide(u2f(0x007FFFFFu)), pos_norm, eps_lo, pos_one, pos_two, pos_max };
    for (size_t i = 0; i < sizeof(floors) / sizeof(floors[0]); ++i) {
        for (size_t j = 0; j < sizeof(scales) / sizeof(scales[0]); ++j) {
            CHECK_BITS(qs_floor_scale_f32(scales[j], floors[i]), f2u(qs_fmax_mlx_ge(floors[i], scales[j])));
        }
        CHECK_BITS(qs_floor_scale_f32(pos_inf, floors[i]), 0x7F800000u);
        CHECK_BITS(qs_floor_scale_f32(pos_qnan, floors[i]), 0x7FC00000u);
        CHECK_BITS(qs_floor_scale_f32(pay_nan, floors[i]), 0x7FC12345u);
    }

    // 7. qs_safe_div_or_zero_f32
    //    - Finite num / +/-0.0f -> +0.0f (valid fully masked attention row).
    CHECK_BITS(qs_safe_div_or_zero_f32(pos_two, pos_zero), 0x00000000u);
    CHECK_BITS(qs_safe_div_or_zero_f32(pos_zero, pos_zero), 0x00000000u);
    CHECK_BITS(qs_safe_div_or_zero_f32(pos_two, neg_zero), 0x00000000u);
    CHECK_BITS(qs_safe_div_or_zero_f32(neg_zero, neg_zero), 0x00000000u);
    //    - Fully masked row (`denom = +/-0.0f`) with NaN numerator from `V`: MUST preserve NaN!
    CHECK_BITS(qs_safe_div_or_zero_f32(pay_nan, pos_zero), 0x7FC12345u);
    CHECK_BITS(qs_safe_div_or_zero_f32(pay_nan, neg_zero), 0x7FC12345u);
    CHECK_BITS(qs_safe_div_or_zero_f32(neg_qnan, pos_zero), 0xFFC00000u);
    CHECK_BITS(qs_safe_div_or_zero_f32(pos_snan, neg_zero), 0x7F800001u);
    //    - Non-finite +/-Inf numerator with +/-0.0f denominator: MUST stay non-finite (+/-Inf), never 0.0f!
    CHECK_BOOL(qs_is_inf_f32(qs_safe_div_or_zero_f32(pos_inf, pos_zero)), true);
    CHECK_BOOL(qs_is_inf_f32(qs_safe_div_or_zero_f32(neg_inf, pos_zero)), true);
    CHECK_BOOL(qs_is_inf_f32(qs_safe_div_or_zero_f32(pos_inf, neg_zero)), true);
    CHECK_BOOL(qs_is_inf_f32(qs_safe_div_or_zero_f32(neg_inf, neg_zero)), true);
    //    - Standard divisions and NaN/Inf propagation.
    CHECK_BITS(qs_safe_div_or_zero_f32(pos_two, pos_two), f2u(pos_one));
    CHECK_BITS(qs_safe_div_or_zero_f32(pos_one, pos_inf), 0x00000000u);
    CHECK_IS_NAN(qs_safe_div_or_zero_f32(pos_one, pos_qnan));
    CHECK_IS_NAN(qs_safe_div_or_zero_f32(pay_nan, pos_one));
    CHECK_IS_NAN(qs_safe_div_or_zero_f32(pos_inf, hide(u2f(0x7F800000u))));

    // 8. DET2 poison bit helper
    qs_nf_u32 ovf = QS_DET2_OVERFLOW_BIT;
    qs_det2_mark_poison(&ovf);
    if (ovf != (QS_DET2_OVERFLOW_BIT | QS_DET2_POISON_BIT) || QS_DET2_POISON_BIT != 2u) {
        fail_at("qs_det2_mark_poison", __LINE__, ovf, 3u);
    }

    return 0;
}
