// SPDX-License-Identifier: Apache-2.0
// Host C++14 bit-exact unit tests for `src/metal/qs_nonfinite.h`.
// Compiled and run under BOTH `-O2` (precise) and `-O2 -ffast-math` to prove
// zero NaN-dropping or fast-math folding on every helper.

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

#define CHECK_BITS(expr, want_bits) \
    do { \
        const uint32_t _g = f2u((expr)); \
        const uint32_t _w = (want_bits); \
        if (_g != _w) fail_at(#expr, __LINE__, _g, _w); \
    } while (0)

#define CHECK_IS_NAN(expr) \
    do { \
        const float _v = (expr); \
        if (!qs_is_nan_f32(_v)) fail_at(#expr, __LINE__, f2u(_v), QS_NF_QNAN_BITS_F32); \
    } while (0)

// Volatile barrier prevents constant-folding inputs at compile time so the
// compiled helper code itself executes under both `-O2` and `-O2 -ffast-math`.
static float hide(float x) {
    volatile float v = x;
    return v;
}

int main() {
    const float pos_zero = hide(u2f(0x00000000u));
    const float neg_zero = hide(u2f(0x80000000u));
    const float pos_sub  = hide(u2f(0x00000001u));
    const float neg_sub  = hide(u2f(0x80000001u));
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

    // 1. Predicates: qs_is_nan_f32 / qs_is_nonfinite_f32 / qs_is_inf_f32
    const float finites[] = { pos_zero, neg_zero, pos_sub, neg_sub, pos_one, neg_one, pos_max, neg_max };
    for (size_t i = 0; i < sizeof(finites) / sizeof(finites[0]); ++i) {
        CHECK_BOOL(qs_is_nan_f32(finites[i]), false);
        CHECK_BOOL(qs_is_nonfinite_f32(finites[i]), false);
        CHECK_BOOL(qs_is_inf_f32(finites[i]), false);
    }
    CHECK_BOOL(qs_is_nan_f32(pos_inf), false);
    CHECK_BOOL(qs_is_nan_f32(neg_inf), false);
    CHECK_BOOL(qs_is_nonfinite_f32(pos_inf), true);
    CHECK_BOOL(qs_is_nonfinite_f32(neg_inf), true);
    CHECK_BOOL(qs_is_inf_f32(pos_inf), true);
    CHECK_BOOL(qs_is_inf_f32(neg_inf), true);

    const float nans[] = { pos_qnan, neg_qnan, pos_snan, neg_snan, pay_nan };
    for (size_t i = 0; i < sizeof(nans) / sizeof(nans[0]); ++i) {
        CHECK_BOOL(qs_is_nan_f32(nans[i]), true);
        CHECK_BOOL(qs_is_nonfinite_f32(nans[i]), true);
        CHECK_BOOL(qs_is_inf_f32(nans[i]), false);
    }

    // 2. qs_max_nan_f32 / qs_min_nan_f32
    CHECK_BITS(qs_max_nan_f32(pos_one, neg_two), f2u(pos_one));
    CHECK_BITS(qs_max_nan_f32(neg_two, pos_one), f2u(pos_one));
    CHECK_BITS(qs_max_nan_f32(neg_one, neg_two), f2u(neg_one));
    CHECK_BITS(qs_max_nan_f32(pos_zero, neg_zero), 0x00000000u);
    CHECK_BITS(qs_max_nan_f32(neg_zero, pos_zero), 0x00000000u);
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
    CHECK_BITS(qs_min_nan_f32(neg_zero, pos_zero), 0x80000000u);
    CHECK_BITS(qs_min_nan_f32(pos_inf, neg_inf), 0xFF800000u);
    CHECK_BITS(qs_min_nan_f32(pay_nan, neg_inf), 0x7FC12345u);
    CHECK_BITS(qs_min_nan_f32(neg_inf, pay_nan), 0x7FC12345u);
    CHECK_BITS(qs_min_nan_f32(neg_qnan, pos_one), 0xFFC00000u);
    CHECK_BITS(qs_min_nan_f32(pos_one, pos_snan), 0x7F800001u);

    // 3. qs_clamp_nan_f32
    CHECK_BITS(qs_clamp_nan_f32(pos_zero, neg_one, pos_one), 0x00000000u);
    CHECK_BITS(qs_clamp_nan_f32(neg_two, neg_one, pos_one), f2u(neg_one));
    CHECK_BITS(qs_clamp_nan_f32(pos_two, neg_one, pos_one), f2u(pos_one));
    CHECK_BITS(qs_clamp_nan_f32(neg_inf, neg_one, pos_one), f2u(neg_one));
    CHECK_BITS(qs_clamp_nan_f32(pos_inf, neg_one, pos_one), f2u(pos_one));
    CHECK_BITS(qs_clamp_nan_f32(pay_nan, neg_one, pos_one), 0x7FC12345u);
    CHECK_BITS(qs_clamp_nan_f32(neg_qnan, neg_one, pos_one), 0xFFC00000u);
    CHECK_BITS(qs_clamp_nan_f32(pos_snan, neg_one, pos_one), 0x7F800001u);
    CHECK_BITS(qs_clamp_nan_f32(pos_zero, pay_nan, pos_one), 0x7FC12345u);
    CHECK_BITS(qs_clamp_nan_f32(pos_zero, neg_one, neg_qnan), 0xFFC00000u);

    // 4. qs_relu_nan_f32
    CHECK_BITS(qs_relu_nan_f32(neg_inf), 0x00000000u);
    CHECK_BITS(qs_relu_nan_f32(neg_max), 0x00000000u);
    CHECK_BITS(qs_relu_nan_f32(neg_one), 0x00000000u);
    CHECK_BITS(qs_relu_nan_f32(neg_sub), 0x00000000u);
    CHECK_BITS(qs_relu_nan_f32(neg_zero), 0x80000000u);
    CHECK_BITS(qs_relu_nan_f32(pos_zero), 0x00000000u);
    CHECK_BITS(qs_relu_nan_f32(pos_sub), 0x00000001u);
    CHECK_BITS(qs_relu_nan_f32(pos_one), f2u(pos_one));
    CHECK_BITS(qs_relu_nan_f32(pos_max), 0x7F7FFFFFu);
    CHECK_BITS(qs_relu_nan_f32(pos_inf), 0x7F800000u);
    CHECK_BITS(qs_relu_nan_f32(pos_qnan), 0x7FC00000u);
    CHECK_BITS(qs_relu_nan_f32(neg_qnan), 0xFFC00000u);
    CHECK_BITS(qs_relu_nan_f32(pos_snan), 0x7F800001u);
    CHECK_BITS(qs_relu_nan_f32(neg_snan), 0xFF800001u);
    CHECK_BITS(qs_relu_nan_f32(pay_nan), 0x7FC12345u);

    // 5. qs_safe_div_or_zero_f32
    CHECK_BITS(qs_safe_div_or_zero_f32(pos_two, pos_zero), 0x00000000u);
    CHECK_BITS(qs_safe_div_or_zero_f32(pos_zero, pos_zero), 0x00000000u);
    CHECK_BITS(qs_safe_div_or_zero_f32(pos_two, neg_zero), 0x00000000u);
    CHECK_BITS(qs_safe_div_or_zero_f32(pos_two, pos_two), f2u(pos_one));
    CHECK_BITS(qs_safe_div_or_zero_f32(pos_one, pos_inf), 0x00000000u);
    CHECK_IS_NAN(qs_safe_div_or_zero_f32(pos_one, pos_qnan));
    CHECK_IS_NAN(qs_safe_div_or_zero_f32(pay_nan, pos_one));
    CHECK_IS_NAN(qs_safe_div_or_zero_f32(pos_inf, hide(u2f(0x7F800000u))));

    // 6. DET2 poison bit helper
    qs_nf_u32 ovf = QS_DET2_OVERFLOW_BIT;
    qs_det2_mark_poison(&ovf);
    if (ovf != (QS_DET2_OVERFLOW_BIT | QS_DET2_POISON_BIT) || QS_DET2_POISON_BIT != 2u) {
        fail_at("qs_det2_mark_poison", __LINE__, ovf, 3u);
    }

    return 0;
}
