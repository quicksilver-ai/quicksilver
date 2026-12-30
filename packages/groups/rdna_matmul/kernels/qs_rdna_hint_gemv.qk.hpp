// SPDX-License-Identifier: Apache-2.0
// Unified AMD RDNA HINT{4,5,6,8} Decode/Verify Dense GEMV (`M = 1..16`, `K % 256 == 0`).
//
// Consumes:
//   - `x_rot`: `[M, K]` F32 H256-rotated activations (strided by `x_stride`)
//   - `w_q`:   `I8 [N, K]` (HINT8) or `U8 [N, K * B / 8]` (`b256-plane`, HINT4/5/6)
//   - `w_ms`:  `U8 [N, K / 16]` row-major `-RM-V2` selectors (unused for HINT8)
//   - `w_s`:   `F32 [K / 256, N]` block-major scales (also matches 1-D `[N]` when `K == 256`)
//   - `y`:     `[M, N]` F32 output (strided by `y_stride`, offset by `y_col_off`)
//
// Exact deterministic reduction order (`hint8.md` four 4-wide dots, 0-ULP `M=1 == M=2..16`):
//   - 16 lanes per output row (`lk = tid & 15`, 2 rows per wave32, 8 rows per 128-thread WG).
//   - Each lane `lk` owns columns `lk*16 .. lk*16 + 15` of every 256-weight block `g = 0..K/256-1`.
//   - 4-wide dot order per lane per block:
//       d0 = fma(w3, x3, fma(w2, x2, fma(w1, x1, w0*x0)))  (implemented from +0.0f ascending!)
//       partial = (d0 + d1) + (d2 + d3)
//       acc[m] = fma(partial, ws[g * N + n], acc[m])  from +0.0f in ascending g = 0..n_blk-1.
//   - Cross-lane wave sum: `QS_SHFL_XOR_F32` masks 1, 2, 4, 8 (all 16 lanes hold identical bits;
//     `lk == 0` writes `y[m * y_stride + y_col_off + n]`).
//
// AMDGPU compile requirement: `-fdenormal-fp-math=ieee` (`float_denorm_mode_16_64 == 3`).

#include "qs_rdna_hint_dec.h"

struct QsRdnaHintGemvParams {
    qs_u32 M;
    qs_u32 N;
    qs_u32 K;
    qs_u32 x_stride;
    qs_u32 y_stride;
    qs_u32 y_col_off;
};
QS_STATIC_ASSERT(sizeof(QsRdnaHintGemvParams) == 24, "");

namespace qs_rdna_hint {

using qs_rdna_hint_dec::dot16_4x4_f32;
using qs_rdna_hint_dec::reduce16_f32;
using qs_rdna_hint_dec::LoadDecode16;
using qs_rdna_hint_dec::row_bytes_codes;
using qs_rdna_hint_dec::row_bytes_mscales;
#if defined(__HIP__) && defined(__AMDGCN__)
using qs_rdna_hint_dec::qs_f4;
using qs_rdna_hint_dec::qs_u4;
QS_FUNC QS_FORCEINLINE float gemv_fast_sigmoid(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + __builtin_amdgcn_exp2f(-x * 1.4426950408889634f));
    const float e = __builtin_amdgcn_exp2f(x * 1.4426950408889634f);
    return e / (1.0f + e);
}
#else
QS_FUNC QS_FORCEINLINE float gemv_fast_sigmoid(float x) { return qs_sigmoid_freestanding_f32(x); }
#endif

template <qs_u32 Bits, qs_u32 MaxB, qs_u32 RowsPerWg = 8u>
QS_FUNC QS_FORCEINLINE void gemv_batched_body(
    QS_GLOBAL_CONST_PTR(float) x_rot,
    QS_GLOBAL_CONST_PTR(qs_u8) w_q,
    QS_GLOBAL_CONST_PTR(qs_u8) w_ms,
    QS_GLOBAL_CONST_PTR(float) w_s,
    QS_GLOBAL_PTR(float) y_out,
    const QsRdnaHintGemvParams& p,
    qs_u32 tgid,
    qs_u32 tid
) {
    const qs_u32 row_in_wg = tid >> 4u; // 0..(RowsPerWg-1) for tg_x = RowsPerWg * 16
    const qs_u32 lk = tid & 15u;
    const qs_u32 n = tgid * RowsPerWg + row_in_wg;
    if (n >= p.N || p.M == 0u || p.K == 0u) return;
    if (MaxB == 1u && p.M != 1u) return; // fail-closed: _m1 variant refuses M > 1

    const qs_u32 n_blk = p.K >> 8u;
    QS_GLOBAL_CONST_PTR(qs_u8) w_row = w_q + (qs_u64)n * (qs_u64)row_bytes_codes<Bits>(p.K);
    QS_GLOBAL_CONST_PTR(qs_u8) ms_row = (Bits == 8u) ? (QS_GLOBAL_CONST_PTR(qs_u8))0
        : (w_ms + (qs_u64)n * (qs_u64)row_bytes_mscales<Bits>(p.K));

    if (MaxB == 1u || p.M == 1u) {
        float acc = 0.0f;
        for (qs_u32 g = 0u; g < n_blk; ++g) {
            float w[16];
            LoadDecode16<Bits>::run(w_row, ms_row, g, lk, w);
            const float ws = w_s[(qs_u64)g * (qs_u64)p.N + (qs_u64)n];
            const float part = dot16_4x4_f32(w, x_rot + (qs_u64)(g * 256u + lk * 16u));
            acc = qs_fma(part, ws, acc);
        }
        const float sum = reduce16_f32(acc);
        if (lk == 0u) {
            y_out[(qs_u64)p.y_col_off + (qs_u64)n] = sum;
        }
        return;
    }

    // Batched M in [2..MaxB]: tile in chunks of <= 4 rows so VGPRs stay low and zero-spill.
    for (qs_u32 m0 = 0u; m0 < p.M; m0 += 4u) {
        const qs_u32 rem = p.M - m0;
        const qs_u32 cnt = (rem < 4u) ? rem : 4u;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;
        const qs_u64 x0_base = (qs_u64)(m0 + 0u) * (qs_u64)p.x_stride;
        const qs_u64 x1_base = (cnt > 1u) ? ((qs_u64)(m0 + 1u) * (qs_u64)p.x_stride) : x0_base;
        const qs_u64 x2_base = (cnt > 2u) ? ((qs_u64)(m0 + 2u) * (qs_u64)p.x_stride) : x0_base;
        const qs_u64 x3_base = (cnt > 3u) ? ((qs_u64)(m0 + 3u) * (qs_u64)p.x_stride) : x0_base;

        for (qs_u32 g = 0u; g < n_blk; ++g) {
            float w[16];
            LoadDecode16<Bits>::run(w_row, ms_row, g, lk, w);
            const float ws = w_s[(qs_u64)g * (qs_u64)p.N + (qs_u64)n];
            const qs_u64 col = (qs_u64)(g * 256u + lk * 16u);
            acc0 = qs_fma(dot16_4x4_f32(w, x_rot + x0_base + col), ws, acc0);
            if (cnt > 1u) acc1 = qs_fma(dot16_4x4_f32(w, x_rot + x1_base + col), ws, acc1);
            if (cnt > 2u) acc2 = qs_fma(dot16_4x4_f32(w, x_rot + x2_base + col), ws, acc2);
            if (cnt > 3u) acc3 = qs_fma(dot16_4x4_f32(w, x_rot + x3_base + col), ws, acc3);
        }
        const float s0 = reduce16_f32(acc0);
        const float s1 = (cnt > 1u) ? reduce16_f32(acc1) : 0.0f;
        const float s2 = (cnt > 2u) ? reduce16_f32(acc2) : 0.0f;
        const float s3 = (cnt > 3u) ? reduce16_f32(acc3) : 0.0f;
        if (lk == 0u) {
            y_out[(qs_u64)(m0 + 0u) * (qs_u64)p.y_stride + (qs_u64)p.y_col_off + (qs_u64)n] = s0;
            if (cnt > 1u) y_out[(qs_u64)(m0 + 1u) * (qs_u64)p.y_stride + (qs_u64)p.y_col_off + (qs_u64)n] = s1;
            if (cnt > 2u) y_out[(qs_u64)(m0 + 2u) * (qs_u64)p.y_stride + (qs_u64)p.y_col_off + (qs_u64)n] = s2;
            if (cnt > 3u) y_out[(qs_u64)(m0 + 3u) * (qs_u64)p.y_stride + (qs_u64)p.y_col_off + (qs_u64)n] = s3;
        }
    }
}

} // namespace qs_rdna_hint

// Launch: `tg_x = 128`, `grid_x = ceil(N / 8)`.
QS_KERNEL qs_rdna_hint_gemv_b4_f32(
    QS_BUF_IN(float, x_rot, 0),
    QS_BUF_IN(qs_u8, w_q, 1),
    QS_BUF_IN(qs_u8, w_ms, 2),
    QS_BUF_IN(float, w_s, 3),
    QS_BUF_OUT(float, y_out, 4),
    QS_PARAM(QsRdnaHintGemvParams, p, 5)
    QS_METAL_TG1_TID_ATTRS
) {
    qs_rdna_hint::gemv_batched_body<4u, 16u>(x_rot, w_q, w_ms, w_s, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT());
}

QS_KERNEL qs_rdna_hint_gemv_b5_f32(
    QS_BUF_IN(float, x_rot, 0),
    QS_BUF_IN(qs_u8, w_q, 1),
    QS_BUF_IN(qs_u8, w_ms, 2),
    QS_BUF_IN(float, w_s, 3),
    QS_BUF_OUT(float, y_out, 4),
    QS_PARAM(QsRdnaHintGemvParams, p, 5)
    QS_METAL_TG1_TID_ATTRS
) {
    qs_rdna_hint::gemv_batched_body<5u, 16u>(x_rot, w_q, w_ms, w_s, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT());
}

QS_KERNEL qs_rdna_hint_gemv_b6_f32(
    QS_BUF_IN(float, x_rot, 0),
    QS_BUF_IN(qs_u8, w_q, 1),
    QS_BUF_IN(qs_u8, w_ms, 2),
    QS_BUF_IN(float, w_s, 3),
    QS_BUF_OUT(float, y_out, 4),
    QS_PARAM(QsRdnaHintGemvParams, p, 5)
    QS_METAL_TG1_TID_ATTRS
) {
    qs_rdna_hint::gemv_batched_body<6u, 16u>(x_rot, w_q, w_ms, w_s, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT());
}

QS_KERNEL qs_rdna_hint_gemv_b8_f32(
    QS_BUF_IN(float, x_rot, 0),
    QS_BUF_IN(qs_u8, w_q, 1),
    QS_BUF_IN(qs_u8, w_ms, 2),
    QS_BUF_IN(float, w_s, 3),
    QS_BUF_OUT(float, y_out, 4),
    QS_PARAM(QsRdnaHintGemvParams, p, 5)
    QS_METAL_TG1_TID_ATTRS
) {
    qs_rdna_hint::gemv_batched_body<8u, 16u, 8u>(x_rot, w_q, w_ms, w_s, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT());
}

// Dedicated low-VGPR 1-wave `M=1` decode variants (`MaxB = 1`, `tg_x = 32`, `grid_x = ceil(N / 2)`):
// doubles WG count on small-N (`hc_dn`: 128 WGs, `shexp`: 256 WGs, `gdn_out`: 1024 WGs) while
// sharing the exact 0-ULP `gemv_batched_body` reduction order (`M=1 == M=2..16`).
#define QS_DEFINE_HINT_GEMV_M1(BITS) \
QS_KERNEL qs_rdna_hint_gemv_b##BITS##_m1_f32( \
    QS_BUF_IN(float, x_rot, 0), \
    QS_BUF_IN(qs_u8, w_q, 1), \
    QS_BUF_IN(qs_u8, w_ms, 2), \
    QS_BUF_IN(float, w_s, 3), \
    QS_BUF_OUT(float, y_out, 4), \
    QS_PARAM(QsRdnaHintGemvParams, p, 5) \
    QS_METAL_TG1_TID_ATTRS \
) { \
    qs_rdna_hint::gemv_batched_body<BITS##u, 1u, 2u>(x_rot, w_q, w_ms, w_s, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
}

QS_DEFINE_HINT_GEMV_M1(4)
QS_DEFINE_HINT_GEMV_M1(5)
QS_DEFINE_HINT_GEMV_M1(6)
QS_DEFINE_HINT_GEMV_M1(8)
#undef QS_DEFINE_HINT_GEMV_M1

// ---------------------------------------------------------------------------
// Fused HC Up-Projection (`K = 256`, `N_total = 4 * dim`) + Sigmoid Gate Pre-Mix GEMV (`M = 1..16`)
//   Reads `x_rot[m, 0..255]` ONCE across all 4 streams `c = 0..3`, fuses `xn[m,c,n] * sigmoid(gate)`
//   in registers, writes `cur_f32[m, n]` directly (eliminates `hc_gate` DRAM + 80 dispatches/step!).
//   `m1`: `tg_x = 32`, `grid_x = dim / 2` (1024 WGs). `batched`: `tg_x = 128`, `grid_x = dim / 8` (256 WGs).
// ---------------------------------------------------------------------------
struct QsRdnaHintHcUpMixGemvParams {
    qs_u32 M;
    qs_u32 dim; // 2048 (`K = 256`, `N_total = 8192`)
};
QS_STATIC_ASSERT(sizeof(QsRdnaHintHcUpMixGemvParams) == 8, "");

namespace qs_rdna_hint {

template <qs_u32 Bits, qs_u32 MaxB, qs_u32 RowsPerWg>
QS_FUNC QS_FORCEINLINE void hc_up_mix_gemv_body(
    QS_GLOBAL_CONST_PTR(float) x_rot,
    QS_GLOBAL_CONST_PTR(qs_u8) w_q,
    QS_GLOBAL_CONST_PTR(qs_u8) w_ms,
    QS_GLOBAL_CONST_PTR(float) w_s,
    QS_GLOBAL_CONST_PTR(float) xn_in,
    QS_GLOBAL_PTR(float) cur_f32,
    const QsRdnaHintHcUpMixGemvParams& p,
    qs_u32 tgid,
    qs_u32 tid
) {
    const qs_u32 row_in_wg = tid >> 4u;
    const qs_u32 lk = tid & 15u;
    const qs_u32 n = tgid * RowsPerWg + row_in_wg;
    if (n >= p.dim || p.M == 0u) return;
    if (MaxB == 1u && p.M != 1u) return; // fail-closed: _m1 variant refuses M > 1

    const qs_u64 c_bytes = (qs_u64)row_bytes_codes<Bits>(256u);
    const qs_u64 m_bytes = (qs_u64)row_bytes_mscales<Bits>(256u);
    const qs_u64 dim64 = (qs_u64)p.dim;
    const qs_u64 n_total = 4ull * dim64;

    if (MaxB == 1u || p.M == 1u) {
        QS_GLOBAL_CONST_PTR(float) xp = x_rot + (qs_u64)(lk * 16u);
        float mix = 0.0f;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 c = 0u; c < 4u; ++c) {
            const qs_u64 gn = (qs_u64)c * dim64 + (qs_u64)n;
            float w[16];
            LoadDecode16<Bits>::run(w_q + gn * c_bytes, (Bits == 8u) ? (QS_GLOBAL_CONST_PTR(qs_u8))0 : (w_ms + gn * m_bytes), 0u, lk, w);
            const float gate = reduce16_f32(dot16_4x4_f32(w, xp) * w_s[gn]);
            if (lk == 0u) {
                mix = qs_fma(xn_in[gn], gemv_fast_sigmoid(gate), mix);
            }
        }
        if (lk == 0u) cur_f32[n] = mix * 0.25f;
        return;
    }

    // Batched M in [2..MaxB]: tile in chunks of <= 4 rows so weights are read ONCE across all M rows!
    for (qs_u32 m0 = 0u; m0 < p.M; m0 += 4u) {
        const qs_u32 rem = p.M - m0;
        const qs_u32 cnt = (rem < 4u) ? rem : 4u;
        QS_GLOBAL_CONST_PTR(float) xp0 = x_rot + (qs_u64)(m0 + 0u) * 256ull + (qs_u64)(lk * 16u);
        QS_GLOBAL_CONST_PTR(float) xp1 = (cnt > 1u) ? (x_rot + (qs_u64)(m0 + 1u) * 256ull + (qs_u64)(lk * 16u)) : xp0;
        QS_GLOBAL_CONST_PTR(float) xp2 = (cnt > 2u) ? (x_rot + (qs_u64)(m0 + 2u) * 256ull + (qs_u64)(lk * 16u)) : xp0;
        QS_GLOBAL_CONST_PTR(float) xp3 = (cnt > 3u) ? (x_rot + (qs_u64)(m0 + 3u) * 256ull + (qs_u64)(lk * 16u)) : xp0;
        float mix0 = 0.0f, mix1 = 0.0f, mix2 = 0.0f, mix3 = 0.0f;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 c = 0u; c < 4u; ++c) {
            const qs_u64 gn = (qs_u64)c * dim64 + (qs_u64)n;
            float w[16];
            LoadDecode16<Bits>::run(w_q + gn * c_bytes, (Bits == 8u) ? (QS_GLOBAL_CONST_PTR(qs_u8))0 : (w_ms + gn * m_bytes), 0u, lk, w);
            const float ws = w_s[gn];
            const float g0 = reduce16_f32(dot16_4x4_f32(w, xp0) * ws);
            const float g1 = (cnt > 1u) ? reduce16_f32(dot16_4x4_f32(w, xp1) * ws) : 0.0f;
            const float g2 = (cnt > 2u) ? reduce16_f32(dot16_4x4_f32(w, xp2) * ws) : 0.0f;
            const float g3 = (cnt > 3u) ? reduce16_f32(dot16_4x4_f32(w, xp3) * ws) : 0.0f;
            if (lk == 0u) {
                mix0 = qs_fma(xn_in[(qs_u64)(m0 + 0u) * n_total + gn], gemv_fast_sigmoid(g0), mix0);
                if (cnt > 1u) mix1 = qs_fma(xn_in[(qs_u64)(m0 + 1u) * n_total + gn], gemv_fast_sigmoid(g1), mix1);
                if (cnt > 2u) mix2 = qs_fma(xn_in[(qs_u64)(m0 + 2u) * n_total + gn], gemv_fast_sigmoid(g2), mix2);
                if (cnt > 3u) mix3 = qs_fma(xn_in[(qs_u64)(m0 + 3u) * n_total + gn], gemv_fast_sigmoid(g3), mix3);
            }
        }
        if (lk == 0u) {
            cur_f32[(qs_u64)(m0 + 0u) * dim64 + (qs_u64)n] = mix0 * 0.25f;
            if (cnt > 1u) cur_f32[(qs_u64)(m0 + 1u) * dim64 + (qs_u64)n] = mix1 * 0.25f;
            if (cnt > 2u) cur_f32[(qs_u64)(m0 + 2u) * dim64 + (qs_u64)n] = mix2 * 0.25f;
            if (cnt > 3u) cur_f32[(qs_u64)(m0 + 3u) * dim64 + (qs_u64)n] = mix3 * 0.25f;
        }
    }
}

} // namespace qs_rdna_hint

#define QS_DEFINE_HC_UP_MIX_GEMV(BITS) \
QS_KERNEL qs_rdna_hint_hc_up_mix_b##BITS##_m1_f32( \
    QS_BUF_IN(float, x_rot, 0), \
    QS_BUF_IN(qs_u8, w_q, 1), \
    QS_BUF_IN(qs_u8, w_ms, 2), \
    QS_BUF_IN(float, w_s, 3), \
    QS_BUF_IN(float, xn_in, 4), \
    QS_BUF_OUT(float, cur_f32, 5), \
    QS_PARAM(QsRdnaHintHcUpMixGemvParams, p, 6) \
    QS_METAL_TG1_TID_ATTRS \
) { \
    qs_rdna_hint::hc_up_mix_gemv_body<BITS##u, 1u, 2u>(x_rot, w_q, w_ms, w_s, xn_in, cur_f32, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
} \
QS_KERNEL qs_rdna_hint_hc_up_mix_b##BITS##_f32( \
    QS_BUF_IN(float, x_rot, 0), \
    QS_BUF_IN(qs_u8, w_q, 1), \
    QS_BUF_IN(qs_u8, w_ms, 2), \
    QS_BUF_IN(float, w_s, 3), \
    QS_BUF_IN(float, xn_in, 4), \
    QS_BUF_OUT(float, cur_f32, 5), \
    QS_PARAM(QsRdnaHintHcUpMixGemvParams, p, 6) \
    QS_METAL_TG1_TID_ATTRS \
) { \
    qs_rdna_hint::hc_up_mix_gemv_body<BITS##u, 16u, 8u>(x_rot, w_q, w_ms, w_s, xn_in, cur_f32, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
}

QS_DEFINE_HC_UP_MIX_GEMV(4)
QS_DEFINE_HC_UP_MIX_GEMV(5)
QS_DEFINE_HC_UP_MIX_GEMV(6)
QS_DEFINE_HC_UP_MIX_GEMV(8)
#undef QS_DEFINE_HC_UP_MIX_GEMV

// 1-wave (`RowsPerWg = 2, tg_x = 32`) batched `M <= 4` verify GEMV & HC up-mix kernels:
// 4x more WGs on small-N projections (`hc_dn`, `shexp`, `qsa_k/v`) + single weight read across M <= 4!
#define QS_DEFINE_HINT_M4_W1(BITS) \
QS_KERNEL qs_rdna_hint_gemv_b##BITS##_m4_f32( \
    QS_BUF_IN(float, x_rot, 0), \
    QS_BUF_IN(qs_u8, w_q, 1), \
    QS_BUF_IN(qs_u8, w_ms, 2), \
    QS_BUF_IN(float, w_s, 3), \
    QS_BUF_OUT(float, y_out, 4), \
    QS_PARAM(QsRdnaHintGemvParams, p, 5) \
    QS_METAL_TG1_TID_ATTRS \
) { \
    qs_rdna_hint::gemv_batched_body<BITS##u, 4u, 2u>(x_rot, w_q, w_ms, w_s, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
} \
QS_KERNEL qs_rdna_hint_hc_up_mix_b##BITS##_m4_f32( \
    QS_BUF_IN(float, x_rot, 0), \
    QS_BUF_IN(qs_u8, w_q, 1), \
    QS_BUF_IN(qs_u8, w_ms, 2), \
    QS_BUF_IN(float, w_s, 3), \
    QS_BUF_IN(float, xn_in, 4), \
    QS_BUF_OUT(float, cur_f32, 5), \
    QS_PARAM(QsRdnaHintHcUpMixGemvParams, p, 6) \
    QS_METAL_TG1_TID_ATTRS \
) { \
    qs_rdna_hint::hc_up_mix_gemv_body<BITS##u, 4u, 2u>(x_rot, w_q, w_ms, w_s, xn_in, cur_f32, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
}

QS_DEFINE_HINT_M4_W1(4)
QS_DEFINE_HINT_M4_W1(5)
QS_DEFINE_HINT_M4_W1(6)
QS_DEFINE_HINT_M4_W1(8)
#undef QS_DEFINE_HINT_M4_W1

// ===========================================================================
// Native RDNA3.5/4 `v_dot4_i32_iu8` (`W8A8` `I8-H256-B256F`) Decode & Verify!
//   - Consumes `x_q [M, K] i8` + `x_s [M, K/256] f32` (exact match with prefill WMMA!)
//   - 4x less activation L1/L2 traffic + 12x less ALU on HINT8 (`4x v_dot4_i32_iu8` vs 48 scalar ops)
//   - Exact int32 16-lane reduction per 256-block -> 0-ULP `M=1 == M=2..8` & 0-ULP `decode == prefill`!
// ===========================================================================
#if defined(QS_RDNA_SUDOT4)

namespace qs_rdna_hint_q8 {

using qs_rdna_hint_dec::sdot4_16_vec;
using qs_rdna_hint_dec::sdot4_16;
using qs_rdna_hint_dec::shfl_xor_i32;
using qs_rdna_hint_dec::reduce16_i32;
using qs_rdna_hint_dec::reduce16_i32_x4;
using qs_rdna_hint_dec::LoadPack16;

template <qs_u32 Bits, qs_u32 MaxB, qs_u32 RowsPerWg>
QS_FUNC QS_FORCEINLINE void gemv_q8_body(
    QS_GLOBAL_CONST_PTR(qs_i8) x_q,
    QS_GLOBAL_CONST_PTR(float) x_s,
    QS_GLOBAL_CONST_PTR(qs_u8) w_q,
    QS_GLOBAL_CONST_PTR(qs_u8) w_ms,
    QS_GLOBAL_CONST_PTR(float) w_s,
    QS_GLOBAL_PTR(float) y_out,
    const QsRdnaHintGemvParams& p,
    qs_u32 tgid,
    qs_u32 tid
) {
    const qs_u32 row_in_wg = tid >> 4u;
    const qs_u32 lk = tid & 15u;
    const qs_u32 n = tgid * RowsPerWg + row_in_wg;
    if (n >= p.N || p.M == 0u || p.K == 0u) return;
    if (MaxB == 1u && p.M != 1u) return; // fail-closed: _m1 variant refuses M > 1

    const qs_u32 n_blk = p.K >> 8u;
    QS_GLOBAL_CONST_PTR(qs_u8) w_row = w_q + (qs_u64)n * (qs_u64)qs_rdna_hint::row_bytes_codes<Bits>(p.K);
    QS_GLOBAL_CONST_PTR(qs_u8) ms_row = (Bits == 8u) ? (QS_GLOBAL_CONST_PTR(qs_u8))0
        : (w_ms + (qs_u64)n * (qs_u64)qs_rdna_hint::row_bytes_mscales<Bits>(p.K));

    if (MaxB == 1u || p.M == 1u) {
        float acc = 0.0f;
        for (qs_u32 g = 0u; g < n_blk; ++g) {
            qs_u32 w4[4];
            LoadPack16<Bits>::run(w_row, ms_row, g, lk, w4);
            const qs_i32 dot = reduce16_i32(sdot4_16(w4, x_q + (qs_u64)(g * 256u + lk * 16u)));
            if (lk == 0u) {
                const float pg = x_s[g] * w_s[(qs_u64)g * (qs_u64)p.N + (qs_u64)n];
                acc = qs_fma((float)dot, pg, acc);
            }
        }
        if (lk == 0u) {
            y_out[(qs_u64)p.y_col_off + (qs_u64)n] = acc;
        }
        return;
    }

    for (qs_u32 m0 = 0u; m0 < p.M; m0 += 4u) {
        const qs_u32 rem = p.M - m0;
        const qs_u32 cnt = (rem < 4u) ? rem : 4u;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        const qs_u64 x0_base = (qs_u64)(m0 + 0u) * (qs_u64)p.x_stride;
        const qs_u64 x1_base = (cnt > 1u) ? ((qs_u64)(m0 + 1u) * (qs_u64)p.x_stride) : x0_base;
        const qs_u64 x2_base = (cnt > 2u) ? ((qs_u64)(m0 + 2u) * (qs_u64)p.x_stride) : x0_base;
        const qs_u64 x3_base = (cnt > 3u) ? ((qs_u64)(m0 + 3u) * (qs_u64)p.x_stride) : x0_base;
        const qs_u64 xs0_base = (qs_u64)(m0 + 0u) * (qs_u64)n_blk;
        const qs_u64 xs1_base = (cnt > 1u) ? ((qs_u64)(m0 + 1u) * (qs_u64)n_blk) : xs0_base;
        const qs_u64 xs2_base = (cnt > 2u) ? ((qs_u64)(m0 + 2u) * (qs_u64)n_blk) : xs0_base;
        const qs_u64 xs3_base = (cnt > 3u) ? ((qs_u64)(m0 + 3u) * (qs_u64)n_blk) : xs0_base;

        for (qs_u32 g = 0u; g < n_blk; ++g) {
            qs_u32 w4[4];
            LoadPack16<Bits>::run(w_row, ms_row, g, lk, w4);
            const qs_u64 col = (qs_u64)(g * 256u + lk * 16u);
            // Issue all 4 x_q loads up front so L1/L2 memory latency overlaps, then interleave shfl_xor!
            const qs_rdna_hint::qs_u4 xv0 = *reinterpret_cast<const qs_rdna_hint::qs_u4*>(x_q + x0_base + col);
            const qs_rdna_hint::qs_u4 xv1 = *reinterpret_cast<const qs_rdna_hint::qs_u4*>(x_q + x1_base + col);
            const qs_rdna_hint::qs_u4 xv2 = *reinterpret_cast<const qs_rdna_hint::qs_u4*>(x_q + x2_base + col);
            const qs_rdna_hint::qs_u4 xv3 = *reinterpret_cast<const qs_rdna_hint::qs_u4*>(x_q + x3_base + col);
            qs_i32 d0 = sdot4_16_vec(w4, xv0);
            qs_i32 d1 = sdot4_16_vec(w4, xv1);
            qs_i32 d2 = sdot4_16_vec(w4, xv2);
            qs_i32 d3 = sdot4_16_vec(w4, xv3);
            reduce16_i32_x4(d0, d1, d2, d3);
            if (lk == 0u) {
                const float ws = w_s[(qs_u64)g * (qs_u64)p.N + (qs_u64)n];
                acc0 = qs_fma((float)d0, x_s[xs0_base + g] * ws, acc0);
                if (cnt > 1u) acc1 = qs_fma((float)d1, x_s[xs1_base + g] * ws, acc1);
                if (cnt > 2u) acc2 = qs_fma((float)d2, x_s[xs2_base + g] * ws, acc2);
                if (cnt > 3u) acc3 = qs_fma((float)d3, x_s[xs3_base + g] * ws, acc3);
            }
        }
        if (lk == 0u) {
            y_out[(qs_u64)(m0 + 0u) * (qs_u64)p.y_stride + (qs_u64)p.y_col_off + (qs_u64)n] = acc0;
            if (cnt > 1u) y_out[(qs_u64)(m0 + 1u) * (qs_u64)p.y_stride + (qs_u64)p.y_col_off + (qs_u64)n] = acc1;
            if (cnt > 2u) y_out[(qs_u64)(m0 + 2u) * (qs_u64)p.y_stride + (qs_u64)p.y_col_off + (qs_u64)n] = acc2;
            if (cnt > 3u) y_out[(qs_u64)(m0 + 3u) * (qs_u64)p.y_stride + (qs_u64)p.y_col_off + (qs_u64)n] = acc3;
        }
    }
}

// High-K / Small-N 64-thread (`4 x 16` lanes = 4 blocks of 256 in parallel per WG, 1 row/WG):
// Designed for `hc_dn` (`N = 256, K = 8192`) & `shexp` (`N = 512, K = 2048`):
//   - Launches `N` WGs (`256` WGs on `hc_dn`, saturating ALL 40 CUs Halo & 64 CUs R9700!)
//   - 4x fewer sequential `g` iterations per lane + exact `M=1 == M=2..8` row invariance!
template <qs_u32 Bits>
QS_FUNC QS_FORCEINLINE void gemv_q8_k64_body(
    QS_GLOBAL_CONST_PTR(qs_i8) x_q,
    QS_GLOBAL_CONST_PTR(float) x_s,
    QS_GLOBAL_CONST_PTR(qs_u8) w_q,
    QS_GLOBAL_CONST_PTR(qs_u8) w_ms,
    QS_GLOBAL_CONST_PTR(float) w_s,
    QS_GLOBAL_PTR(float) y_out,
    const QsRdnaHintGemvParams& p,
    qs_u32 tgid,
    qs_u32 tid
) {
    const qs_u32 n = tgid;
    if (n >= p.N || p.M == 0u || p.K == 0u) return;

    // Stagger starting 256-block stripe by `n & 3` to destroy power-of-2 row-stride DRAM/L2 bank
    // conflicts (`1024 B`, `2048 B`, `4096 B`, `8192 B`), while storing into `s_part[grp * 4]`
    // so the final reduction order `0 + 1 + 2 + 3` is 0-ULP bit-identical across all `n` and `M`!
    const qs_u32 grp = ((tid >> 4u) + n) & 3u;
    const qs_u32 lk = tid & 15u;
    const qs_u32 n_blk = p.K >> 8u;
    QS_GLOBAL_CONST_PTR(qs_u8) w_row = w_q + (qs_u64)n * (qs_u64)qs_rdna_hint::row_bytes_codes<Bits>(p.K);
    QS_GLOBAL_CONST_PTR(qs_u8) ms_row = (Bits == 8u) ? (QS_GLOBAL_CONST_PTR(qs_u8))0
        : (w_ms + (qs_u64)n * (qs_u64)qs_rdna_hint::row_bytes_mscales<Bits>(p.K));

    QS_SHARED(float, s_part, 16); // [4 groups][4 rows]

    if (p.M == 1u) {
        float acc = 0.0f;
        for (qs_u32 g = grp; g < n_blk; g += 4u) {
            qs_u32 w4[4];
            LoadPack16<Bits>::run(w_row, ms_row, g, lk, w4);
            const qs_i32 d0 = reduce16_i32(sdot4_16(w4, x_q + (qs_u64)(g * 256u + lk * 16u)));
            if (lk == 0u) {
                acc = qs_fma((float)d0, x_s[g] * w_s[(qs_u64)g * (qs_u64)p.N + (qs_u64)n], acc);
            }
        }
        if (lk == 0u) s_part[grp] = acc;
        QS_BARRIER_TG();
        if (tid == 0u) {
            y_out[(qs_u64)p.y_col_off + (qs_u64)n] = (s_part[0] + s_part[1]) + (s_part[2] + s_part[3]);
        }
        return;
    }

    for (qs_u32 m0 = 0u; m0 < p.M; m0 += 4u) {
        const qs_u32 rem = p.M - m0;
        const qs_u32 cnt = (rem < 4u) ? rem : 4u;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        const qs_u64 x0_base = (qs_u64)(m0 + 0u) * (qs_u64)p.x_stride;
        const qs_u64 x1_base = (cnt > 1u) ? ((qs_u64)(m0 + 1u) * (qs_u64)p.x_stride) : x0_base;
        const qs_u64 x2_base = (cnt > 2u) ? ((qs_u64)(m0 + 2u) * (qs_u64)p.x_stride) : x0_base;
        const qs_u64 x3_base = (cnt > 3u) ? ((qs_u64)(m0 + 3u) * (qs_u64)p.x_stride) : x0_base;
        const qs_u64 xs0_base = (qs_u64)(m0 + 0u) * (qs_u64)n_blk;
        const qs_u64 xs1_base = (cnt > 1u) ? ((qs_u64)(m0 + 1u) * (qs_u64)n_blk) : xs0_base;
        const qs_u64 xs2_base = (cnt > 2u) ? ((qs_u64)(m0 + 2u) * (qs_u64)n_blk) : xs0_base;
        const qs_u64 xs3_base = (cnt > 3u) ? ((qs_u64)(m0 + 3u) * (qs_u64)n_blk) : xs0_base;

        for (qs_u32 g = grp; g < n_blk; g += 4u) {
            qs_u32 w4[4];
            LoadPack16<Bits>::run(w_row, ms_row, g, lk, w4);
            const qs_u64 col = (qs_u64)(g * 256u + lk * 16u);
            const qs_rdna_hint::qs_u4 xv0 = *reinterpret_cast<const qs_rdna_hint::qs_u4*>(x_q + x0_base + col);
            const qs_rdna_hint::qs_u4 xv1 = *reinterpret_cast<const qs_rdna_hint::qs_u4*>(x_q + x1_base + col);
            const qs_rdna_hint::qs_u4 xv2 = *reinterpret_cast<const qs_rdna_hint::qs_u4*>(x_q + x2_base + col);
            const qs_rdna_hint::qs_u4 xv3 = *reinterpret_cast<const qs_rdna_hint::qs_u4*>(x_q + x3_base + col);
            qs_i32 d0 = sdot4_16_vec(w4, xv0);
            qs_i32 d1 = sdot4_16_vec(w4, xv1);
            qs_i32 d2 = sdot4_16_vec(w4, xv2);
            qs_i32 d3 = sdot4_16_vec(w4, xv3);
            reduce16_i32_x4(d0, d1, d2, d3);
            if (lk == 0u) {
                const float ws = w_s[(qs_u64)g * (qs_u64)p.N + (qs_u64)n];
                acc0 = qs_fma((float)d0, x_s[xs0_base + g] * ws, acc0);
                if (cnt > 1u) acc1 = qs_fma((float)d1, x_s[xs1_base + g] * ws, acc1);
                if (cnt > 2u) acc2 = qs_fma((float)d2, x_s[xs2_base + g] * ws, acc2);
                if (cnt > 3u) acc3 = qs_fma((float)d3, x_s[xs3_base + g] * ws, acc3);
            }
        }
        if (lk == 0u) {
            s_part[grp * 4u + 0u] = acc0;
            s_part[grp * 4u + 1u] = acc1;
            s_part[grp * 4u + 2u] = acc2;
            s_part[grp * 4u + 3u] = acc3;
        }
        QS_BARRIER_TG();
        if (tid < cnt) {
            const float sum = (s_part[0u + tid] + s_part[4u + tid]) + (s_part[8u + tid] + s_part[12u + tid]);
            y_out[(qs_u64)(m0 + tid) * (qs_u64)p.y_stride + (qs_u64)p.y_col_off + (qs_u64)n] = sum;
        }
        QS_BARRIER_TG();
    }
}

// Fused HC Up-Projection (`K = 256, N_total = 4 * dim`) + Sigmoid Gate Pre-Mix using `W8A8` `v_dot4_i32_iu8`:
// Reads `hc_up` weights ONCE across `M <= 4` tokens!
template <qs_u32 Bits, qs_u32 MaxB, qs_u32 RowsPerWg>
QS_FUNC QS_FORCEINLINE void hc_up_mix_q8_body(
    QS_GLOBAL_CONST_PTR(qs_i8) x_q,
    QS_GLOBAL_CONST_PTR(float) x_s,
    QS_GLOBAL_CONST_PTR(qs_u8) w_q,
    QS_GLOBAL_CONST_PTR(qs_u8) w_ms,
    QS_GLOBAL_CONST_PTR(float) w_s,
    QS_GLOBAL_CONST_PTR(float) xn_in,
    QS_GLOBAL_PTR(float) cur_f32,
    const QsRdnaHintHcUpMixGemvParams& p,
    qs_u32 tgid,
    qs_u32 tid
) {
    const qs_u32 row_in_wg = tid >> 4u;
    const qs_u32 lk = tid & 15u;
    const qs_u32 n = tgid * RowsPerWg + row_in_wg;
    if (n >= p.dim || p.M == 0u) return;
    if (MaxB == 1u && p.M != 1u) return; // fail-closed: _m1 variant refuses M > 1

    const qs_u64 c_bytes = (qs_u64)qs_rdna_hint::row_bytes_codes<Bits>(256u);
    const qs_u64 m_bytes = (qs_u64)qs_rdna_hint::row_bytes_mscales<Bits>(256u);
    const qs_u64 dim64 = (qs_u64)p.dim;
    const qs_u64 n_total = 4ull * dim64;

    if (MaxB == 1u || p.M == 1u) {
        QS_GLOBAL_CONST_PTR(qs_i8) xp = x_q + (qs_u64)(lk * 16u);
        const float xs0 = x_s[0];
        float mix = 0.0f;
#pragma clang loop unroll(full)
        for (qs_u32 c = 0u; c < 4u; ++c) {
            const qs_u64 gn = (qs_u64)c * dim64 + (qs_u64)n;
            qs_u32 w4[4];
            LoadPack16<Bits>::run(w_q + gn * c_bytes, (Bits == 8u) ? (QS_GLOBAL_CONST_PTR(qs_u8))0 : (w_ms + gn * m_bytes), 0u, lk, w4);
            const qs_i32 dot = reduce16_i32(sdot4_16(w4, xp));
            if (lk == 0u) {
                const float gate = (float)dot * (xs0 * w_s[gn]);
                mix = qs_fma(xn_in[gn], qs_rdna_hint::gemv_fast_sigmoid(gate), mix);
            }
        }
        if (lk == 0u) cur_f32[n] = mix * 0.25f;
        return;
    }

    for (qs_u32 m0 = 0u; m0 < p.M; m0 += 4u) {
        const qs_u32 rem = p.M - m0;
        const qs_u32 cnt = (rem < 4u) ? rem : 4u;
        QS_GLOBAL_CONST_PTR(qs_i8) xp0 = x_q + (qs_u64)(m0 + 0u) * 256ull + (qs_u64)(lk * 16u);
        QS_GLOBAL_CONST_PTR(qs_i8) xp1 = (cnt > 1u) ? (x_q + (qs_u64)(m0 + 1u) * 256ull + (qs_u64)(lk * 16u)) : xp0;
        QS_GLOBAL_CONST_PTR(qs_i8) xp2 = (cnt > 2u) ? (x_q + (qs_u64)(m0 + 2u) * 256ull + (qs_u64)(lk * 16u)) : xp0;
        QS_GLOBAL_CONST_PTR(qs_i8) xp3 = (cnt > 3u) ? (x_q + (qs_u64)(m0 + 3u) * 256ull + (qs_u64)(lk * 16u)) : xp0;
        const float xs0 = x_s[m0 + 0u];
        const float xs1 = (cnt > 1u) ? x_s[m0 + 1u] : 0.0f;
        const float xs2 = (cnt > 2u) ? x_s[m0 + 2u] : 0.0f;
        const float xs3 = (cnt > 3u) ? x_s[m0 + 3u] : 0.0f;
        float mix0 = 0.0f, mix1 = 0.0f, mix2 = 0.0f, mix3 = 0.0f;
#pragma clang loop unroll(full)
        for (qs_u32 c = 0u; c < 4u; ++c) {
            const qs_u64 gn = (qs_u64)c * dim64 + (qs_u64)n;
            qs_u32 w4[4];
            LoadPack16<Bits>::run(w_q + gn * c_bytes, (Bits == 8u) ? (QS_GLOBAL_CONST_PTR(qs_u8))0 : (w_ms + gn * m_bytes), 0u, lk, w4);
            const qs_rdna_hint::qs_u4 xv0 = *reinterpret_cast<const qs_rdna_hint::qs_u4*>(xp0);
            const qs_rdna_hint::qs_u4 xv1 = *reinterpret_cast<const qs_rdna_hint::qs_u4*>(xp1);
            const qs_rdna_hint::qs_u4 xv2 = *reinterpret_cast<const qs_rdna_hint::qs_u4*>(xp2);
            const qs_rdna_hint::qs_u4 xv3 = *reinterpret_cast<const qs_rdna_hint::qs_u4*>(xp3);
            qs_i32 d0 = sdot4_16_vec(w4, xv0);
            qs_i32 d1 = sdot4_16_vec(w4, xv1);
            qs_i32 d2 = sdot4_16_vec(w4, xv2);
            qs_i32 d3 = sdot4_16_vec(w4, xv3);
            reduce16_i32_x4(d0, d1, d2, d3);
            if (lk == 0u) {
                const float ws = w_s[gn];
                mix0 = qs_fma(xn_in[(qs_u64)(m0 + 0u) * n_total + gn], qs_rdna_hint::gemv_fast_sigmoid((float)d0 * (xs0 * ws)), mix0);
                if (cnt > 1u) mix1 = qs_fma(xn_in[(qs_u64)(m0 + 1u) * n_total + gn], qs_rdna_hint::gemv_fast_sigmoid((float)d1 * (xs1 * ws)), mix1);
                if (cnt > 2u) mix2 = qs_fma(xn_in[(qs_u64)(m0 + 2u) * n_total + gn], qs_rdna_hint::gemv_fast_sigmoid((float)d2 * (xs2 * ws)), mix2);
                if (cnt > 3u) mix3 = qs_fma(xn_in[(qs_u64)(m0 + 3u) * n_total + gn], qs_rdna_hint::gemv_fast_sigmoid((float)d3 * (xs3 * ws)), mix3);
            }
        }
        if (lk == 0u) {
            cur_f32[(qs_u64)(m0 + 0u) * dim64 + (qs_u64)n] = mix0 * 0.25f;
            if (cnt > 1u) cur_f32[(qs_u64)(m0 + 1u) * dim64 + (qs_u64)n] = mix1 * 0.25f;
            if (cnt > 2u) cur_f32[(qs_u64)(m0 + 2u) * dim64 + (qs_u64)n] = mix2 * 0.25f;
            if (cnt > 3u) cur_f32[(qs_u64)(m0 + 3u) * dim64 + (qs_u64)n] = mix3 * 0.25f;
        }
    }
}

} // namespace qs_rdna_hint_q8

#define QS_DEFINE_HINT_GEMV_Q8(BITS) \
QS_KERNEL qs_rdna_hint_gemv_q8_b##BITS##_m1( \
    QS_BUF_IN(qs_i8, x_q, 0), \
    QS_BUF_IN(float, x_s, 1), \
    QS_BUF_IN(qs_u8, w_q, 2), \
    QS_BUF_IN(qs_u8, w_ms, 3), \
    QS_BUF_IN(float, w_s, 4), \
    QS_BUF_OUT(float, y_out, 5), \
    QS_PARAM(QsRdnaHintGemvParams, p, 6) \
    QS_METAL_TG1_TID_ATTRS \
) { \
    qs_rdna_hint_q8::gemv_q8_body<BITS##u, 1u, 2u>(x_q, x_s, w_q, w_ms, w_s, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
} \
QS_KERNEL qs_rdna_hint_gemv_q8_b##BITS##_f32( \
    QS_BUF_IN(qs_i8, x_q, 0), \
    QS_BUF_IN(float, x_s, 1), \
    QS_BUF_IN(qs_u8, w_q, 2), \
    QS_BUF_IN(qs_u8, w_ms, 3), \
    QS_BUF_IN(float, w_s, 4), \
    QS_BUF_OUT(float, y_out, 5), \
    QS_PARAM(QsRdnaHintGemvParams, p, 6) \
    QS_METAL_TG1_TID_ATTRS \
) { \
    qs_rdna_hint_q8::gemv_q8_body<BITS##u, 16u, 8u>(x_q, x_s, w_q, w_ms, w_s, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
} \
QS_KERNEL qs_rdna_hint_gemv_q8_b##BITS##_k64( \
    QS_BUF_IN(qs_i8, x_q, 0), \
    QS_BUF_IN(float, x_s, 1), \
    QS_BUF_IN(qs_u8, w_q, 2), \
    QS_BUF_IN(qs_u8, w_ms, 3), \
    QS_BUF_IN(float, w_s, 4), \
    QS_BUF_OUT(float, y_out, 5), \
    QS_PARAM(QsRdnaHintGemvParams, p, 6) \
    QS_METAL_TG1_TID_ATTRS \
) { \
    qs_rdna_hint_q8::gemv_q8_k64_body<BITS##u>(x_q, x_s, w_q, w_ms, w_s, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
} \
QS_KERNEL qs_rdna_hint_hc_up_mix_q8_b##BITS##_m1( \
    QS_BUF_IN(qs_i8, x_q, 0), \
    QS_BUF_IN(float, x_s, 1), \
    QS_BUF_IN(qs_u8, w_q, 2), \
    QS_BUF_IN(qs_u8, w_ms, 3), \
    QS_BUF_IN(float, w_s, 4), \
    QS_BUF_IN(float, xn_in, 5), \
    QS_BUF_OUT(float, cur_f32, 6), \
    QS_PARAM(QsRdnaHintHcUpMixGemvParams, p, 7) \
    QS_METAL_TG1_TID_ATTRS \
) { \
    qs_rdna_hint_q8::hc_up_mix_q8_body<BITS##u, 1u, 2u>(x_q, x_s, w_q, w_ms, w_s, xn_in, cur_f32, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
} \
QS_KERNEL qs_rdna_hint_hc_up_mix_q8_b##BITS##_m4( \
    QS_BUF_IN(qs_i8, x_q, 0), \
    QS_BUF_IN(float, x_s, 1), \
    QS_BUF_IN(qs_u8, w_q, 2), \
    QS_BUF_IN(qs_u8, w_ms, 3), \
    QS_BUF_IN(float, w_s, 4), \
    QS_BUF_IN(float, xn_in, 5), \
    QS_BUF_OUT(float, cur_f32, 6), \
    QS_PARAM(QsRdnaHintHcUpMixGemvParams, p, 7) \
    QS_METAL_TG1_TID_ATTRS \
) { \
    qs_rdna_hint_q8::hc_up_mix_q8_body<BITS##u, 4u, 2u>(x_q, x_s, w_q, w_ms, w_s, xn_in, cur_f32, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
} \
QS_KERNEL qs_rdna_hint_hc_up_mix_q8_b##BITS##_f32( \
    QS_BUF_IN(qs_i8, x_q, 0), \
    QS_BUF_IN(float, x_s, 1), \
    QS_BUF_IN(qs_u8, w_q, 2), \
    QS_BUF_IN(qs_u8, w_ms, 3), \
    QS_BUF_IN(float, w_s, 4), \
    QS_BUF_IN(float, xn_in, 5), \
    QS_BUF_OUT(float, cur_f32, 6), \
    QS_PARAM(QsRdnaHintHcUpMixGemvParams, p, 7) \
    QS_METAL_TG1_TID_ATTRS \
) { \
    qs_rdna_hint_q8::hc_up_mix_q8_body<BITS##u, 16u, 8u>(x_q, x_s, w_q, w_ms, w_s, xn_in, cur_f32, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
}

QS_DEFINE_HINT_GEMV_Q8(4)
QS_DEFINE_HINT_GEMV_Q8(5)
QS_DEFINE_HINT_GEMV_Q8(6)
QS_DEFINE_HINT_GEMV_Q8(8)
#undef QS_DEFINE_HINT_GEMV_Q8

// ---------------------------------------------------------------------------
// MTP Draft-Only 4-Bit Symmetric (`S4`, biased +8 in [1..15]) 64K LM Head (`K == 2048`):
//   - Cuts MTP draft LM-head DRAM in HALF on HINT8 packs (`134 MB -> 67 MB` per draft step).
//   - Target verification ALWAYS uses the untouched full-vocab HINT8 LM head (100% lossless).
//   - `qs_rdna_hint_pack_lmh_s4`: load-time GPU packer from HINT8 `(w_q [N, K] i8, w_s [K/256, N] f32)`
//     to `(w_q4 [N, K/2] u8, w_s4 [K/256, N] f32)` where `u = clamp(round(w_i8 * 7 / 127), -7, 7) + 8`.
//     Grid: `(N, 1, 1)`, TG: `(128, 1, 1)` (8 lanes/row × 16 lanes = 16 bytes/lane across K=2048).
//   - `qs_rdna_hint_lmh_draft_s4_m1`: `M=1` biased-u4 `v_dot4_i32_iu8` GEMV (`2` rows/WG, `tg_x = 32`,
//     `grid_x = ceil(N / 2)`, 0 LDS, 0 barriers, exact `dot - 8 * sum_x`).
// ---------------------------------------------------------------------------
struct QsRdnaHintLmhS4Params {
    qs_u32 N;
    qs_u32 K;
    qs_u32 src_n; // full vocab stride of `w_s8` (`[K/256, src_n]`); unused by `lmh_draft_s4_m1`
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsRdnaHintLmhS4Params) == 16, "");

QS_KERNEL qs_rdna_hint_pack_lmh_s4(
    QS_BUF_IN(qs_i8, w_q8, 0),
    QS_BUF_IN(float, w_s8, 1),
    QS_BUF_OUT(qs_u8, w_q4, 2),
    QS_BUF_OUT(float, w_s4, 3),
    QS_PARAM(QsRdnaHintLmhS4Params, p, 4)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 n = QS_TG1_IDX();
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (n >= p.N || p.K == 0u || (p.K & 255u) != 0u) return;

    const qs_u32 n_blk = p.K >> 8u;
    const qs_u32 g = tid >> 4u;
    const qs_u32 lk = tid & 15u;
    if (g >= n_blk) return;

    // Pack 16 i8 weights -> 8 u8 bytes (2 biased-u4 nibbles per byte: lo = even, hi = odd).
    // Even-index weight in low nibble, odd-index weight in high nibble, so `lo = v & 0x0F0F0F0F`
    // matches `x_even` and `hi = (v >> 4) & 0x0F0F0F0F` matches `x_odd` — wait: packing
    // `w[0..3]` in low nibbles of bytes 0..3 and `w[4..7]` in high nibbles of bytes 0..3 means
    // `lo = u0 & 0x0F0F0F0F` directly dots contiguous `x[0..3]` (`xv[0]`) and
    // `hi = (u0 >> 4) & 0x0F0F0F0F` directly dots contiguous `x[4..7]` (`xv[1]`)! ZERO shuffle!
    QS_GLOBAL_CONST_PTR(qs_i8) src = w_q8 + (qs_u64)n * (qs_u64)p.K + (qs_u64)(g * 256u + lk * 16u);
    QS_GLOBAL_PTR(qs_u8) dst = w_q4 + (qs_u64)n * (qs_u64)(p.K >> 1u) + (qs_u64)(g * 128u + lk * 8u);

    auto quant4 = [](qs_i8 v) -> qs_u32 {
        const qs_i32 iv = (qs_i32)v;
        const qs_i32 q = (iv >= 0) ? ((iv * 7 + 63) / 127) : -(((-iv) * 7 + 63) / 127);
        const qs_i32 qc = (q < -7) ? -7 : ((q > 7) ? 7 : q);
        return (qs_u32)(qc + 8);
    };

#pragma clang loop unroll(full)
    for (qs_u32 half = 0u; half < 2u; ++half) {
        const qs_u32 base_in = half * 8u;
        const qs_u32 base_out = half * 4u;
#pragma clang loop unroll(full)
        for (qs_u32 i = 0u; i < 4u; ++i) {
            const qs_u32 lo = quant4(src[base_in + i]);
            const qs_u32 hi = quant4(src[base_in + 4u + i]);
            dst[base_out + i] = (qs_u8)(lo | (hi << 4u));
        }
    }
    if (lk == 0u) {
        w_s4[(qs_u64)g * (qs_u64)p.N + (qs_u64)n] = w_s8[(qs_u64)g * (qs_u64)p.src_n + (qs_u64)n] * (127.0f / 7.0f);
    }
}

QS_KERNEL qs_rdna_hint_lmh_draft_s4_m1(
    QS_BUF_IN(qs_i8, x_q, 0),
    QS_BUF_IN(float, x_s, 1),
    QS_BUF_IN(qs_u8, w_q4, 2),
    QS_BUF_IN(float, w_s4, 3),
    QS_BUF_OUT(float, y_out, 4),
    QS_PARAM(QsRdnaHintLmhS4Params, p, 5)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    const qs_u32 row_in_wg = tid >> 4u; // 0..1 (2 rows per wave32)
    const qs_u32 lk = tid & 15u;
    const qs_u32 n = QS_TG1_IDX() * 2u + row_in_wg;
    if (n >= p.N || p.K == 0u) return;

    const qs_u32 n_blk = p.K >> 8u;
    QS_GLOBAL_CONST_PTR(qs_u8) w_row = w_q4 + (qs_u64)n * (qs_u64)(p.K >> 1u);

    float acc = 0.0f;
    for (qs_u32 g = 0u; g < n_blk; ++g) {
        const qs_u32 p0 = *reinterpret_cast<const qs_u32*>(w_row + (qs_u64)(g * 128u + lk * 8u + 0u));
        const qs_u32 p1 = *reinterpret_cast<const qs_u32*>(w_row + (qs_u64)(g * 128u + lk * 8u + 4u));
        const qs_rdna_hint::qs_u4 xv = *reinterpret_cast<const qs_rdna_hint::qs_u4*>(
            x_q + (qs_u64)(g * 256u + lk * 16u)
        );
        const qs_u32 w0 = p0 & 0x0F0F0F0Fu;
        const qs_u32 w1 = (p0 >> 4u) & 0x0F0F0F0Fu;
        const qs_u32 w2 = p1 & 0x0F0F0F0Fu;
        const qs_u32 w3 = (p1 >> 4u) & 0x0F0F0F0Fu;

        qs_i32 udot = 0;
        udot = __builtin_amdgcn_sudot4(false, (qs_i32)w0, true, (qs_i32)xv[0], udot, false);
        udot = __builtin_amdgcn_sudot4(false, (qs_i32)w1, true, (qs_i32)xv[1], udot, false);
        udot = __builtin_amdgcn_sudot4(false, (qs_i32)w2, true, (qs_i32)xv[2], udot, false);
        udot = __builtin_amdgcn_sudot4(false, (qs_i32)w3, true, (qs_i32)xv[3], udot, false);

        qs_i32 xsum = 0;
        xsum = __builtin_amdgcn_sudot4(false, (qs_i32)0x01010101u, true, (qs_i32)xv[0], xsum, false);
        xsum = __builtin_amdgcn_sudot4(false, (qs_i32)0x01010101u, true, (qs_i32)xv[1], xsum, false);
        xsum = __builtin_amdgcn_sudot4(false, (qs_i32)0x01010101u, true, (qs_i32)xv[2], xsum, false);
        xsum = __builtin_amdgcn_sudot4(false, (qs_i32)0x01010101u, true, (qs_i32)xv[3], xsum, false);

        const qs_i32 dot = qs_rdna_hint_q8::reduce16_i32(udot - (xsum << 3));
        if (lk == 0u) {
            acc = qs_fma((float)dot, x_s[g] * w_s4[(qs_u64)g * (qs_u64)p.N + (qs_u64)n], acc);
        }
    }
    if (lk == 0u) {
        y_out[n] = acc;
    }
}

#endif // QS_RDNA_SUDOT4
