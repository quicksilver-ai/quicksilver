// SPDX-License-Identifier: Apache-2.0
// Unified AMD RDNA HINT{4,5,6,8} Decode/Verify W8A8 (`v_dot4_i32_iu8`) Dense GEMV,
// Fused HC Up-Mix, and MTP Draft S4 LM-Head (`M = 1..16`, `K % 256 == 0`).
//
// Consumes `x_q [M, K] i8` + `x_s [M, K/256] f32` (`I8-H256-B256F`) matching prefill WMMA:
//   - Exact int32 16-lane reduction per 256-block -> 0-ULP `M=1 == M=2..8` row-invariant
//     (`_m1`/`_f32` also match prefill WMMA at 0 ULP; `_k64` sums 4 K-stripes in tree order `(s0+s1)+(s2+s3)`).
//   - AMDGPU compile requirement: `-fdenormal-fp-math=ieee` (`float_denorm_mode_16_64 == 3`).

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

struct QsRdnaHintHcUpMixGemvParams {
    qs_u32 M;
    qs_u32 dim; // 2048 (`K = 256`, `N_total = 8192`)
};
QS_STATIC_ASSERT(sizeof(QsRdnaHintHcUpMixGemvParams) == 8, "");

struct QsRdnaHintLmhS4Params {
    qs_u32 N;
    qs_u32 K;
    qs_u32 src_n; // full vocab stride of `w_s8` (`[K/256, src_n]`); unused by `lmh_draft_s4_m1`
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsRdnaHintLmhS4Params) == 16, "");

#if defined(QS_RDNA_SUDOT4)

namespace qs_rdna_hint_q8 {

using qs_rdna_hint_dec::qs_u4;
using qs_rdna_hint_dec::row_bytes_codes;
using qs_rdna_hint_dec::row_bytes_mscales;
using qs_rdna_hint_dec::sdot4_16_vec;
using qs_rdna_hint_dec::sdot4_16;
using qs_rdna_hint_dec::sdot4_32_vec;
using qs_rdna_hint_dec::reduce16_i32;
using qs_rdna_hint_dec::reduce16_i32_x4;
using qs_rdna_hint_dec::reduce8_i32;
using qs_rdna_hint_dec::reduce8_i32_x4;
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
    QS_GLOBAL_CONST_PTR(qs_u8) w_row = w_q + (qs_u64)n * row_bytes_codes<Bits>(p.K);
    QS_GLOBAL_CONST_PTR(qs_u8) ms_row = (Bits == 8u) ? (QS_GLOBAL_CONST_PTR(qs_u8))0
        : (w_ms + (qs_u64)n * row_bytes_mscales<Bits>(p.K));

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

    if (p.M == 4u) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        const qs_u64 xs = (qs_u64)p.x_stride;
        const qs_u64 x1_base = xs;
        const qs_u64 x2_base = xs * 2ull;
        const qs_u64 x3_base = xs * 3ull;
        const qs_u64 s1_base = (qs_u64)n_blk;
        const qs_u64 s2_base = (qs_u64)n_blk * 2ull;
        const qs_u64 s3_base = (qs_u64)n_blk * 3ull;

        for (qs_u32 g = 0u; g < n_blk; ++g) {
            qs_u32 w4[4];
            LoadPack16<Bits>::run(w_row, ms_row, g, lk, w4);
            const qs_u64 col = (qs_u64)(g * 256u + lk * 16u);
            const qs_u4 xv0 = *reinterpret_cast<const qs_u4*>(x_q + col);
            const qs_u4 xv1 = *reinterpret_cast<const qs_u4*>(x_q + x1_base + col);
            qs_i32 d0 = sdot4_16_vec(w4, xv0);
            const qs_u4 xv2 = *reinterpret_cast<const qs_u4*>(x_q + x2_base + col);
            qs_i32 d1 = sdot4_16_vec(w4, xv1);
            const qs_u4 xv3 = *reinterpret_cast<const qs_u4*>(x_q + x3_base + col);
            qs_i32 d2 = sdot4_16_vec(w4, xv2);
            qs_i32 d3 = sdot4_16_vec(w4, xv3);
            reduce16_i32_x4(d0, d1, d2, d3);
            if (lk == 0u) {
                const float ws = w_s[(qs_u64)g * (qs_u64)p.N + (qs_u64)n];
                acc0 = qs_fma((float)d0, x_s[g] * ws, acc0);
                acc1 = qs_fma((float)d1, x_s[s1_base + g] * ws, acc1);
                acc2 = qs_fma((float)d2, x_s[s2_base + g] * ws, acc2);
                acc3 = qs_fma((float)d3, x_s[s3_base + g] * ws, acc3);
            }
        }
        if (lk == 0u) {
            const qs_u64 ys = (qs_u64)p.y_stride;
            const qs_u64 yc = (qs_u64)p.y_col_off + (qs_u64)n;
            y_out[yc] = acc0;
            y_out[ys + yc] = acc1;
            y_out[ys * 2ull + yc] = acc2;
            y_out[ys * 3ull + yc] = acc3;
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
            const qs_u4 xv0 = *reinterpret_cast<const qs_u4*>(x_q + x0_base + col);
            const qs_u4 xv1 = *reinterpret_cast<const qs_u4*>(x_q + x1_base + col);
            const qs_u4 xv2 = *reinterpret_cast<const qs_u4*>(x_q + x2_base + col);
            const qs_u4 xv3 = *reinterpret_cast<const qs_u4*>(x_q + x3_base + col);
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

// High-K 64-thread GEMV (`tg_x = 64`, `1` row/WG):
//   - When `n_blk % 8 == 0` (`K = 2048, 4096, 8192`): `8` groups x `8` lanes (`32` weights/lane) =
//     `K_step = 2048` (ONE iteration for `K = 2048`!), pure 3-step DPP `reduce8_i32` (zero ds_bpermute),
//     interleaved x loads, ONE barrier, and exact `M=1 == M=2..8` 0-ULP 8-stripe tree sum!
//   - Otherwise (`K < 2048` or non-mult-of-2048): `4` groups x `16` lanes (`16` weights/lane).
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

    const qs_u32 n_blk = p.K >> 8u;
    QS_GLOBAL_CONST_PTR(qs_u8) w_row = w_q + (qs_u64)n * row_bytes_codes<Bits>(p.K);
    QS_GLOBAL_CONST_PTR(qs_u8) ms_row = (Bits == 8u) ? (QS_GLOBAL_CONST_PTR(qs_u8))0
        : (w_ms + (qs_u64)n * row_bytes_mscales<Bits>(p.K));

    QS_SHARED(float, s_part, 32); // [8 groups][4 rows]

    if ((n_blk & 7u) == 0u) {
        const qs_u32 grp = ((tid >> 3u) + n) & 7u;
        const qs_u32 lk8 = tid & 7u;
        const qs_u32 sub0 = lk8 * 2u;
        const qs_u32 sub1 = sub0 + 1u;

        if (p.M == 1u) {
            float acc = 0.0f;
            for (qs_u32 g = grp; g < n_blk; g += 8u) {
                qs_u32 wa[4], wb[4];
                LoadPack16<Bits>::run(w_row, ms_row, g, sub0, wa);
                LoadPack16<Bits>::run(w_row, ms_row, g, sub1, wb);
                const qs_u64 col0 = (qs_u64)(g * 256u + sub0 * 16u);
                const qs_u4 xa = *reinterpret_cast<const qs_u4*>(x_q + col0);
                const qs_u4 xb = *reinterpret_cast<const qs_u4*>(x_q + col0 + 16ull);
                const qs_i32 d0 = reduce8_i32(sdot4_32_vec(wa, wb, xa, xb));
                if (lk8 == 0u) {
                    acc = qs_fma((float)d0, x_s[g] * w_s[(qs_u64)g * (qs_u64)p.N + (qs_u64)n], acc);
                }
            }
            if (lk8 == 0u) s_part[grp] = acc;
            QS_BARRIER_TG();
            if (tid == 0u) {
                const float lo = (s_part[0] + s_part[1]) + (s_part[2] + s_part[3]);
                const float hi = (s_part[4] + s_part[5]) + (s_part[6] + s_part[7]);
                y_out[(qs_u64)p.y_col_off + (qs_u64)n] = lo + hi;
            }
            return;
        }

        if (p.M == 4u) {
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            const qs_u64 xs = (qs_u64)p.x_stride;
            const qs_u64 x1_base = xs;
            const qs_u64 x2_base = xs * 2ull;
            const qs_u64 x3_base = xs * 3ull;
            const qs_u64 s1_base = (qs_u64)n_blk;
            const qs_u64 s2_base = (qs_u64)n_blk * 2ull;
            const qs_u64 s3_base = (qs_u64)n_blk * 3ull;

            for (qs_u32 g = grp; g < n_blk; g += 8u) {
                qs_u32 wa[4], wb[4];
                LoadPack16<Bits>::run(w_row, ms_row, g, sub0, wa);
                LoadPack16<Bits>::run(w_row, ms_row, g, sub1, wb);
                const qs_u64 col0 = (qs_u64)(g * 256u + sub0 * 16u);
                const qs_u4 xa0 = *reinterpret_cast<const qs_u4*>(x_q + col0);
                const qs_u4 xb0 = *reinterpret_cast<const qs_u4*>(x_q + col0 + 16ull);
                const qs_u4 xa1 = *reinterpret_cast<const qs_u4*>(x_q + x1_base + col0);
                const qs_u4 xb1 = *reinterpret_cast<const qs_u4*>(x_q + x1_base + col0 + 16ull);
                qs_i32 d0 = sdot4_32_vec(wa, wb, xa0, xb0);
                const qs_u4 xa2 = *reinterpret_cast<const qs_u4*>(x_q + x2_base + col0);
                const qs_u4 xb2 = *reinterpret_cast<const qs_u4*>(x_q + x2_base + col0 + 16ull);
                qs_i32 d1 = sdot4_32_vec(wa, wb, xa1, xb1);
                const qs_u4 xa3 = *reinterpret_cast<const qs_u4*>(x_q + x3_base + col0);
                const qs_u4 xb3 = *reinterpret_cast<const qs_u4*>(x_q + x3_base + col0 + 16ull);
                qs_i32 d2 = sdot4_32_vec(wa, wb, xa2, xb2);
                qs_i32 d3 = sdot4_32_vec(wa, wb, xa3, xb3);
                reduce8_i32_x4(d0, d1, d2, d3);
                if (lk8 == 0u) {
                    const float ws = w_s[(qs_u64)g * (qs_u64)p.N + (qs_u64)n];
                    acc0 = qs_fma((float)d0, x_s[g] * ws, acc0);
                    acc1 = qs_fma((float)d1, x_s[s1_base + g] * ws, acc1);
                    acc2 = qs_fma((float)d2, x_s[s2_base + g] * ws, acc2);
                    acc3 = qs_fma((float)d3, x_s[s3_base + g] * ws, acc3);
                }
            }
            if (lk8 == 0u) {
                s_part[grp * 4u + 0u] = acc0;
                s_part[grp * 4u + 1u] = acc1;
                s_part[grp * 4u + 2u] = acc2;
                s_part[grp * 4u + 3u] = acc3;
            }
            QS_BARRIER_TG();
            if (tid < 4u) {
                const float lo = (s_part[0u + tid] + s_part[4u + tid]) + (s_part[8u + tid] + s_part[12u + tid]);
                const float hi = (s_part[16u + tid] + s_part[20u + tid]) + (s_part[24u + tid] + s_part[28u + tid]);
                y_out[(qs_u64)tid * (qs_u64)p.y_stride + (qs_u64)p.y_col_off + (qs_u64)n] = lo + hi;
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

            for (qs_u32 g = grp; g < n_blk; g += 8u) {
                qs_u32 wa[4], wb[4];
                LoadPack16<Bits>::run(w_row, ms_row, g, sub0, wa);
                LoadPack16<Bits>::run(w_row, ms_row, g, sub1, wb);
                const qs_u64 col0 = (qs_u64)(g * 256u + sub0 * 16u);
                const qs_u4 xa0 = *reinterpret_cast<const qs_u4*>(x_q + x0_base + col0);
                const qs_u4 xb0 = *reinterpret_cast<const qs_u4*>(x_q + x0_base + col0 + 16ull);
                const qs_u4 xa1 = *reinterpret_cast<const qs_u4*>(x_q + x1_base + col0);
                const qs_u4 xb1 = *reinterpret_cast<const qs_u4*>(x_q + x1_base + col0 + 16ull);
                const qs_u4 xa2 = *reinterpret_cast<const qs_u4*>(x_q + x2_base + col0);
                const qs_u4 xb2 = *reinterpret_cast<const qs_u4*>(x_q + x2_base + col0 + 16ull);
                const qs_u4 xa3 = *reinterpret_cast<const qs_u4*>(x_q + x3_base + col0);
                const qs_u4 xb3 = *reinterpret_cast<const qs_u4*>(x_q + x3_base + col0 + 16ull);
                qs_i32 d0 = sdot4_32_vec(wa, wb, xa0, xb0);
                qs_i32 d1 = sdot4_32_vec(wa, wb, xa1, xb1);
                qs_i32 d2 = sdot4_32_vec(wa, wb, xa2, xb2);
                qs_i32 d3 = sdot4_32_vec(wa, wb, xa3, xb3);
                reduce8_i32_x4(d0, d1, d2, d3);
                if (lk8 == 0u) {
                    const float ws = w_s[(qs_u64)g * (qs_u64)p.N + (qs_u64)n];
                    acc0 = qs_fma((float)d0, x_s[xs0_base + g] * ws, acc0);
                    if (cnt > 1u) acc1 = qs_fma((float)d1, x_s[xs1_base + g] * ws, acc1);
                    if (cnt > 2u) acc2 = qs_fma((float)d2, x_s[xs2_base + g] * ws, acc2);
                    if (cnt > 3u) acc3 = qs_fma((float)d3, x_s[xs3_base + g] * ws, acc3);
                }
            }
            if (lk8 == 0u) {
                s_part[grp * 4u + 0u] = acc0;
                s_part[grp * 4u + 1u] = acc1;
                s_part[grp * 4u + 2u] = acc2;
                s_part[grp * 4u + 3u] = acc3;
            }
            QS_BARRIER_TG();
            if (tid < cnt) {
                const float lo = (s_part[0u + tid] + s_part[4u + tid]) + (s_part[8u + tid] + s_part[12u + tid]);
                const float hi = (s_part[16u + tid] + s_part[20u + tid]) + (s_part[24u + tid] + s_part[28u + tid]);
                y_out[(qs_u64)(m0 + tid) * (qs_u64)p.y_stride + (qs_u64)p.y_col_off + (qs_u64)n] = lo + hi;
            }
            if (m0 + 4u < p.M) QS_BARRIER_TG();
        }
        return;
    }

    const qs_u32 grp = ((tid >> 4u) + n) & 3u;
    const qs_u32 lk = tid & 15u;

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
            const qs_u4 xv0 = *reinterpret_cast<const qs_u4*>(x_q + x0_base + col);
            const qs_u4 xv1 = *reinterpret_cast<const qs_u4*>(x_q + x1_base + col);
            const qs_u4 xv2 = *reinterpret_cast<const qs_u4*>(x_q + x2_base + col);
            const qs_u4 xv3 = *reinterpret_cast<const qs_u4*>(x_q + x3_base + col);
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
        if (m0 + 4u < p.M) QS_BARRIER_TG();
    }
}

// Fused HC Up-Projection (`K = 256, N_total = 4 * dim`) + Sigmoid Gate Pre-Mix using `W8A8` `v_dot4_i32_iu8`.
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

    const qs_u64 c_bytes = row_bytes_codes<Bits>(256u);
    const qs_u64 m_bytes = row_bytes_mscales<Bits>(256u);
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
                mix = qs_fma(xn_in[gn], qs_sigmoid_amdgpu_exp2_f32(gate), mix);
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
            const qs_u4 xv0 = *reinterpret_cast<const qs_u4*>(xp0);
            const qs_u4 xv1 = *reinterpret_cast<const qs_u4*>(xp1);
            const qs_u4 xv2 = *reinterpret_cast<const qs_u4*>(xp2);
            const qs_u4 xv3 = *reinterpret_cast<const qs_u4*>(xp3);
            qs_i32 d0 = sdot4_16_vec(w4, xv0);
            qs_i32 d1 = sdot4_16_vec(w4, xv1);
            qs_i32 d2 = sdot4_16_vec(w4, xv2);
            qs_i32 d3 = sdot4_16_vec(w4, xv3);
            reduce16_i32_x4(d0, d1, d2, d3);
            if (lk == 0u) {
                const float ws = w_s[gn];
                mix0 = qs_fma(xn_in[(qs_u64)(m0 + 0u) * n_total + gn], qs_sigmoid_amdgpu_exp2_f32((float)d0 * (xs0 * ws)), mix0);
                if (cnt > 1u) mix1 = qs_fma(xn_in[(qs_u64)(m0 + 1u) * n_total + gn], qs_sigmoid_amdgpu_exp2_f32((float)d1 * (xs1 * ws)), mix1);
                if (cnt > 2u) mix2 = qs_fma(xn_in[(qs_u64)(m0 + 2u) * n_total + gn], qs_sigmoid_amdgpu_exp2_f32((float)d2 * (xs2 * ws)), mix2);
                if (cnt > 3u) mix3 = qs_fma(xn_in[(qs_u64)(m0 + 3u) * n_total + gn], qs_sigmoid_amdgpu_exp2_f32((float)d3 * (xs3 * ws)), mix3);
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

// MTP Draft-Only 4-Bit Symmetric (`S4`, biased +8 in [1..15]) 64K LM Head (`K == 2048`):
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
    const qs_u32 row_in_wg = tid >> 4u;
    const qs_u32 lk = tid & 15u;
    const qs_u32 n = QS_TG1_IDX() * 2u + row_in_wg;
    if (n >= p.N || p.K == 0u) return;

    const qs_u32 n_blk = p.K >> 8u;
    QS_GLOBAL_CONST_PTR(qs_u8) w_row = w_q4 + (qs_u64)n * (qs_u64)(p.K >> 1u);

    float acc = 0.0f;
    for (qs_u32 g = 0u; g < n_blk; ++g) {
        const qs_u32 p0 = *reinterpret_cast<const qs_u32*>(w_row + (qs_u64)(g * 128u + lk * 8u + 0u));
        const qs_u32 p1 = *reinterpret_cast<const qs_u32*>(w_row + (qs_u64)(g * 128u + lk * 8u + 4u));
        const qs_rdna_hint_q8::qs_u4 xv = *reinterpret_cast<const qs_rdna_hint_q8::qs_u4*>(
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

// Generic HINT{4,5,6}v2 -> S4 64K draft LM-head packer (so HINT4/5/6 also use fast 4-bit draft!).
template <qs_u32 Bits>
QS_FUNC QS_FORCEINLINE void pack_lmh_s4_hint_body(
    QS_GLOBAL_CONST_PTR(qs_u8) w_q,
    QS_GLOBAL_CONST_PTR(qs_u8) w_ms,
    QS_GLOBAL_CONST_PTR(float) w_s,
    QS_GLOBAL_PTR(qs_u8) w_q4,
    QS_GLOBAL_PTR(float) w_s4,
    const QsRdnaHintLmhS4Params& p,
    qs_u32 n,
    qs_u32 tid
) {
    if (n >= p.N || p.K == 0u || (p.K & 255u) != 0u) return;
    const qs_u32 n_blk = p.K >> 8u;
    const qs_u32 g = tid >> 4u;
    const qs_u32 lk = tid & 15u;
    if (g >= n_blk) return;

    QS_GLOBAL_CONST_PTR(qs_u8) w_row = w_q + (qs_u64)n * qs_rdna_hint_dec::row_bytes_codes<Bits>(p.K);
    QS_GLOBAL_CONST_PTR(qs_u8) ms_row = w_ms + (qs_u64)n * qs_rdna_hint_dec::row_bytes_mscales<Bits>(p.K);
    qs_u32 w4[4];
    qs_rdna_hint_dec::LoadPack16<Bits>::run(w_row, ms_row, g, lk, w4);

    qs_i8 vals[16];
#pragma clang loop unroll(full)
    for (qs_u32 i = 0u; i < 4u; ++i) {
        const qs_u32 u = w4[i];
        vals[i * 4u + 0u] = (qs_i8)(qs_u8)(u & 0xFFu);
        vals[i * 4u + 1u] = (qs_i8)(qs_u8)((u >> 8u) & 0xFFu);
        vals[i * 4u + 2u] = (qs_i8)(qs_u8)((u >> 16u) & 0xFFu);
        vals[i * 4u + 3u] = (qs_i8)(qs_u8)((u >> 24u) & 0xFFu);
    }

    auto quant4 = [](qs_i8 v) -> qs_u32 {
        const qs_i32 iv = (qs_i32)v;
        const qs_i32 q = (iv >= 0) ? ((iv * 7 + 63) / 127) : -(((-iv) * 7 + 63) / 127);
        const qs_i32 qc = (q < -7) ? -7 : ((q > 7) ? 7 : q);
        return (qs_u32)(qc + 8);
    };

    QS_GLOBAL_PTR(qs_u8) dst = w_q4 + (qs_u64)n * (qs_u64)(p.K >> 1u) + (qs_u64)(g * 128u + lk * 8u);
#pragma clang loop unroll(full)
    for (qs_u32 half = 0u; half < 2u; ++half) {
        const qs_u32 base_in = half * 8u;
        const qs_u32 base_out = half * 4u;
#pragma clang loop unroll(full)
        for (qs_u32 i = 0u; i < 4u; ++i) {
            const qs_u32 lo = quant4(vals[base_in + i]);
            const qs_u32 hi = quant4(vals[base_in + 4u + i]);
            dst[base_out + i] = (qs_u8)(lo | (hi << 4u));
        }
    }
    if (lk == 0u) {
        w_s4[(qs_u64)g * (qs_u64)p.N + (qs_u64)n] = w_s[(qs_u64)g * (qs_u64)p.src_n + (qs_u64)n] * (127.0f / 7.0f);
    }
}

#define QS_DEFINE_PACK_LMH_S4_HINT(BITS) \
QS_KERNEL qs_rdna_hint_pack_lmh_s4_b##BITS( \
    QS_BUF_IN(qs_u8, w_q, 0), \
    QS_BUF_IN(qs_u8, w_ms, 1), \
    QS_BUF_IN(float, w_s, 2), \
    QS_BUF_OUT(qs_u8, w_q4, 3), \
    QS_BUF_OUT(float, w_s4, 4), \
    QS_PARAM(QsRdnaHintLmhS4Params, p, 5) \
    QS_METAL_TG1_TID_ATTRS \
) { \
    pack_lmh_s4_hint_body<BITS##u>(w_q, w_ms, w_s, w_q4, w_s4, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
}

QS_DEFINE_PACK_LMH_S4_HINT(4)
QS_DEFINE_PACK_LMH_S4_HINT(5)
QS_DEFINE_PACK_LMH_S4_HINT(6)
#undef QS_DEFINE_PACK_LMH_S4_HINT

// 2-Stage Fused Target LM-Head + Partial Argmax (`M = 1..4`, `tg_x = 128`, `RowsPerWg = 32`):
struct QsRdnaHintLmhArgmaxParams {
    qs_u32 M;
    qs_u32 N;
    qs_u32 K;
    qs_u32 n_parts;
};
QS_STATIC_ASSERT(sizeof(QsRdnaHintLmhArgmaxParams) == 16, "");

namespace qs_rdna_hint_q8 {

template <qs_u32 Bits>
QS_FUNC QS_FORCEINLINE void lmhead_stage1_body(
    QS_GLOBAL_CONST_PTR(qs_i8) x_q,
    QS_GLOBAL_CONST_PTR(float) x_s,
    QS_GLOBAL_CONST_PTR(qs_u8) w_q,
    QS_GLOBAL_CONST_PTR(qs_u8) w_ms,
    QS_GLOBAL_CONST_PTR(float) w_s,
    QS_GLOBAL_PTR(float) part_val,
    QS_GLOBAL_PTR(qs_i32) part_idx,
    const QsRdnaHintLmhArgmaxParams& p,
    qs_u32 tgid,
    qs_u32 tid
) {
    if (p.M == 0u || p.M > 4u || p.N == 0u || p.K == 0u) return;
    const qs_u32 row_slot = tid >> 4u;
    const qs_u32 lk = tid & 15u;
    const qs_u32 n_blk = p.K >> 8u;
    const qs_u64 c_stride = row_bytes_codes<Bits>(p.K);
    const qs_u64 m_stride = row_bytes_mscales<Bits>(p.K);
    const qs_u64 xs = (qs_u64)p.K;

    float bv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    qs_u32 bi[4] = { 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu };

    for (qs_u32 pass = 0u; pass < 4u; ++pass) {
        const qs_u32 n = tgid * 32u + pass * 8u + row_slot;
        if (n >= p.N) break;
        QS_GLOBAL_CONST_PTR(qs_u8) w_row = w_q + (qs_u64)n * c_stride;
        QS_GLOBAL_CONST_PTR(qs_u8) ms_row = (Bits == 8u) ? (QS_GLOBAL_CONST_PTR(qs_u8))0
            : (w_ms + (qs_u64)n * m_stride);

        if (p.M == 1u) {
            float acc = 0.0f;
            for (qs_u32 g = 0u; g < n_blk; ++g) {
                qs_u32 w4[4];
                LoadPack16<Bits>::run(w_row, ms_row, g, lk, w4);
                const qs_i32 dot = reduce16_i32(sdot4_16(w4, x_q + (qs_u64)(g * 256u + lk * 16u)));
                if (lk == 0u) acc = qs_fma((float)dot, x_s[g] * w_s[(qs_u64)g * (qs_u64)p.N + (qs_u64)n], acc);
            }
            if (lk == 0u && (bi[0] == 0xffffffffu || qs_argmax_better_mlx(acc, n, bv[0], bi[0]))) {
                bv[0] = acc; bi[0] = n;
            }
        } else {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            const qs_u64 x1 = (p.M > 1u) ? xs : 0ull;
            const qs_u64 x2 = (p.M > 2u) ? (xs * 2ull) : 0ull;
            const qs_u64 x3 = (p.M > 3u) ? (xs * 3ull) : 0ull;
            const qs_u64 s1 = (p.M > 1u) ? (qs_u64)n_blk : 0ull;
            const qs_u64 s2 = (p.M > 2u) ? ((qs_u64)n_blk * 2ull) : 0ull;
            const qs_u64 s3 = (p.M > 3u) ? ((qs_u64)n_blk * 3ull) : 0ull;
            for (qs_u32 g = 0u; g < n_blk; ++g) {
                qs_u32 w4[4];
                LoadPack16<Bits>::run(w_row, ms_row, g, lk, w4);
                const qs_u64 col = (qs_u64)(g * 256u + lk * 16u);
                const qs_u4 xv0 = *reinterpret_cast<const qs_u4*>(x_q + col);
                const qs_u4 xv1 = *reinterpret_cast<const qs_u4*>(x_q + x1 + col);
                qs_i32 d0 = sdot4_16_vec(w4, xv0);
                const qs_u4 xv2 = *reinterpret_cast<const qs_u4*>(x_q + x2 + col);
                qs_i32 d1 = sdot4_16_vec(w4, xv1);
                const qs_u4 xv3 = *reinterpret_cast<const qs_u4*>(x_q + x3 + col);
                qs_i32 d2 = sdot4_16_vec(w4, xv2);
                qs_i32 d3 = sdot4_16_vec(w4, xv3);
                reduce16_i32_x4(d0, d1, d2, d3);
                if (lk == 0u) {
                    const float ws = w_s[(qs_u64)g * (qs_u64)p.N + (qs_u64)n];
                    a0 = qs_fma((float)d0, x_s[g] * ws, a0);
                    if (p.M > 1u) a1 = qs_fma((float)d1, x_s[s1 + g] * ws, a1);
                    if (p.M > 2u) a2 = qs_fma((float)d2, x_s[s2 + g] * ws, a2);
                    if (p.M > 3u) a3 = qs_fma((float)d3, x_s[s3 + g] * ws, a3);
                }
            }
            if (lk == 0u) {
                if (bi[0] == 0xffffffffu || qs_argmax_better_mlx(a0, n, bv[0], bi[0])) { bv[0] = a0; bi[0] = n; }
                if (p.M > 1u && (bi[1] == 0xffffffffu || qs_argmax_better_mlx(a1, n, bv[1], bi[1]))) { bv[1] = a1; bi[1] = n; }
                if (p.M > 2u && (bi[2] == 0xffffffffu || qs_argmax_better_mlx(a2, n, bv[2], bi[2]))) { bv[2] = a2; bi[2] = n; }
                if (p.M > 3u && (bi[3] == 0xffffffffu || qs_argmax_better_mlx(a3, n, bv[3], bi[3]))) { bv[3] = a3; bi[3] = n; }
            }
        }
    }

    QS_SHARED(float, s_val, 32);
    QS_SHARED(qs_u32, s_idx, 32);
    if (lk == 0u) {
        for (qs_u32 m = 0u; m < p.M; ++m) {
            s_val[m * 8u + row_slot] = bv[m];
            s_idx[m * 8u + row_slot] = bi[m];
        }
    }
    QS_BARRIER_TG();
    if (tid < p.M) {
        float best_v = s_val[tid * 8u + 0u];
        qs_u32 best_i = s_idx[tid * 8u + 0u];
        for (qs_u32 s = 1u; s < 8u; ++s) {
            const float vv = s_val[tid * 8u + s];
            const qs_u32 ii = s_idx[tid * 8u + s];
            if (ii != 0xffffffffu && (best_i == 0xffffffffu || qs_argmax_better_mlx(vv, ii, best_v, best_i))) {
                best_v = vv; best_i = ii;
            }
        }
        part_val[(qs_u64)tid * (qs_u64)p.n_parts + (qs_u64)tgid] = best_v;
        part_idx[(qs_u64)tid * (qs_u64)p.n_parts + (qs_u64)tgid] = (qs_i32)best_i;
    }
}

} // namespace qs_rdna_hint_q8

#define QS_DEFINE_LMH_STAGE1(BITS) \
QS_KERNEL qs_rdna_hint_lmhead_argmax_b##BITS( \
    QS_BUF_IN(qs_i8, x_q, 0), \
    QS_BUF_IN(float, x_s, 1), \
    QS_BUF_IN(qs_u8, w_q, 2), \
    QS_BUF_IN(qs_u8, w_ms, 3), \
    QS_BUF_IN(float, w_s, 4), \
    QS_BUF_OUT(float, part_val, 5), \
    QS_BUF_OUT(qs_i32, part_idx, 6), \
    QS_PARAM(QsRdnaHintLmhArgmaxParams, p, 7) \
    QS_METAL_TG1_TID_ATTRS \
) { \
    qs_rdna_hint_q8::lmhead_stage1_body<BITS##u>(x_q, x_s, w_q, w_ms, w_s, part_val, part_idx, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
}

QS_DEFINE_LMH_STAGE1(4)
QS_DEFINE_LMH_STAGE1(5)
QS_DEFINE_LMH_STAGE1(6)
QS_DEFINE_LMH_STAGE1(8)
#undef QS_DEFINE_LMH_STAGE1

QS_KERNEL qs_rdna_hint_lmhead_argmax_reduce(
    QS_BUF_IN(float, part_val, 0),
    QS_BUF_IN(qs_i32, part_idx, 1),
    QS_BUF_OUT(qs_i32, out_idx, 2),
    QS_BUF_OUT(float, out_val, 3),
    QS_PARAM(QsRdnaHintLmhArgmaxParams, p, 4)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 m = QS_TG1_IDX();
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (m >= p.M || tid >= 256u) return;

    const qs_u64 base = (qs_u64)m * (qs_u64)p.n_parts;
    bool have = false;
    float best_v = 0.0f;
    qs_u32 best_i = 0xffffffffu;
    for (qs_u32 i = tid; i < p.n_parts; i += 256u) {
        const float vv = part_val[base + (qs_u64)i];
        const qs_u32 ii = (qs_u32)part_idx[base + (qs_u64)i];
        if (ii != 0xffffffffu && (!have || qs_argmax_better_mlx(vv, ii, best_v, best_i))) {
            have = true; best_v = vv; best_i = ii;
        }
    }

    QS_SHARED(float, sv, 256);
    QS_SHARED(qs_u32, si, 256);
    QS_GREEDY_ARGMAX_REDUCE_TG256(have, best_v, best_i, tid, sv, si);
    if (tid == 0u) {
        out_idx[m] = (qs_i32)si[0];
        out_val[m] = sv[0];
    }
}

QS_KERNEL qs_rdna_hint_lmh_draft_s4_argmax_m1(
    QS_BUF_IN(qs_i8, x_q, 0),
    QS_BUF_IN(float, x_s, 1),
    QS_BUF_IN(qs_u8, w_q4, 2),
    QS_BUF_IN(float, w_s4, 3),
    QS_BUF_OUT(float, part_val, 4),
    QS_BUF_OUT(qs_i32, part_idx, 5),
    QS_PARAM(QsRdnaHintLmhArgmaxParams, p, 6)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 tgid = QS_TG1_IDX();
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    const qs_u32 row_slot = tid >> 4u;
    const qs_u32 lk = tid & 15u;
    const qs_u32 n_blk = p.K >> 8u;

    float best_v = 0.0f;
    qs_u32 best_i = 0xffffffffu;
    for (qs_u32 pass = 0u; pass < 4u; ++pass) {
        const qs_u32 n = tgid * 32u + pass * 8u + row_slot;
        if (n >= p.N) break;
        QS_GLOBAL_CONST_PTR(qs_u8) w_row = w_q4 + (qs_u64)n * (qs_u64)(p.K >> 1u);
        float acc = 0.0f;
        for (qs_u32 g = 0u; g < n_blk; ++g) {
            const qs_u32 p0 = *reinterpret_cast<const qs_u32*>(w_row + (qs_u64)(g * 128u + lk * 8u + 0u));
            const qs_u32 p1 = *reinterpret_cast<const qs_u32*>(w_row + (qs_u64)(g * 128u + lk * 8u + 4u));
            const qs_rdna_hint_q8::qs_u4 xv = *reinterpret_cast<const qs_rdna_hint_q8::qs_u4*>(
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
        if (lk == 0u && (best_i == 0xffffffffu || qs_argmax_better_mlx(acc, n, best_v, best_i))) {
            best_v = acc; best_i = n;
        }
    }

    QS_SHARED(float, sv, 8);
    QS_SHARED(qs_u32, si, 8);
    if (lk == 0u) { sv[row_slot] = best_v; si[row_slot] = best_i; }
    QS_BARRIER_TG();
    if (tid == 0u) {
        float bv = sv[0]; qs_u32 bi = si[0];
        for (qs_u32 s = 1u; s < 8u; ++s) {
            if (si[s] != 0xffffffffu && (bi == 0xffffffffu || qs_argmax_better_mlx(sv[s], si[s], bv, bi))) {
                bv = sv[s]; bi = si[s];
            }
        }
        part_val[tgid] = bv;
        part_idx[tgid] = (qs_i32)bi;
    }
}

// Zero-LDS, zero-barrier 4-row/WG pipelined Dense GEMV (`M = 1..4`, `tg_x = 128`, `grid_x = ceil(N / 4)`):
//   - 4 waves/WG (1 wave32 per output row), 4 stripes x 8 lanes (`32` weights/lane -> `2` iters for K=2048!)
//   - Software-pipelined `g -> g + 4` weight prefetch hides DRAM latency behind `sdot4 + reduce8`!
//   - ZERO LDS, ZERO barriers, 4x fewer WGs than `k64`, 0-ULP `M=1 == M=2 == M=3 == M=4`!
namespace qs_rdna_hint_q8 {

template <qs_u32 Bits>
QS_FUNC QS_FORCEINLINE void gemv_q8_r4_body(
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
    const qs_u32 wave = tid >> 5u; // 0..3
    const qs_u32 lane = tid & 31u;
    const qs_u32 n = tgid * 4u + wave;
    if (n >= p.N || p.M == 0u || p.M > 4u || p.K == 0u) return;

    const qs_u32 grp = lane >> 3u; // 0..3 (fixed stripe order -> 0-ULP deterministic!)
    const qs_u32 lk8 = lane & 7u;
    const qs_u32 sub0 = lk8 * 2u;
    const qs_u32 sub1 = sub0 + 1u;
    const qs_u32 n_blk = p.K >> 8u;
    const qs_u64 c_stride = row_bytes_codes<Bits>(p.K);
    const qs_u64 m_stride = row_bytes_mscales<Bits>(p.K);
    const qs_u64 xs = (qs_u64)p.x_stride;
    const qs_u64 ys = (qs_u64)p.y_stride;
    const qs_u64 ycol = (qs_u64)p.y_col_off + (qs_u64)n;

    QS_GLOBAL_CONST_PTR(qs_u8) w_row = w_q + (qs_u64)n * c_stride;
    QS_GLOBAL_CONST_PTR(qs_u8) ms_row = (Bits == 8u) ? (QS_GLOBAL_CONST_PTR(qs_u8))0
        : (w_ms + (qs_u64)n * m_stride);

    qs_u32 wa[4], wb[4];
    if (grp < n_blk) {
        LoadPack16<Bits>::run(w_row, ms_row, grp, sub0, wa);
        LoadPack16<Bits>::run(w_row, ms_row, grp, sub1, wb);
    }

    if (p.M == 1u) {
        float acc = 0.0f;
        for (qs_u32 g = grp; g < n_blk; g += 4u) {
            const qs_u64 col0 = (qs_u64)(g * 256u + sub0 * 16u);
            const qs_u4 xa = *reinterpret_cast<const qs_u4*>(x_q + col0);
            const qs_u4 xb = *reinterpret_cast<const qs_u4*>(x_q + col0 + 16ull);
            const qs_i32 raw_dot = sdot4_32_vec(wa, wb, xa, xb);
            if (g + 4u < n_blk) {
                LoadPack16<Bits>::run(w_row, ms_row, g + 4u, sub0, wa);
                LoadPack16<Bits>::run(w_row, ms_row, g + 4u, sub1, wb);
            }
            const qs_i32 dot = reduce8_i32(raw_dot);
            if (lk8 == 0u) {
                acc = qs_fma((float)dot, x_s[g] * w_s[(qs_u64)g * (qs_u64)p.N + (qs_u64)n], acc);
            }
        }
        acc += QS_SHFL_XOR_F32(acc, 8u);
        acc += QS_SHFL_XOR_F32(acc, 16u);
        if (lane == 0u) y_out[ycol] = acc;
        return;
    }

    const qs_u64 x1 = (p.M > 1u) ? xs : 0ull;
    const qs_u64 x2 = (p.M > 2u) ? (xs * 2ull) : 0ull;
    const qs_u64 x3 = (p.M > 3u) ? (xs * 3ull) : 0ull;
    const qs_u64 s1 = (p.M > 1u) ? (qs_u64)n_blk : 0ull;
    const qs_u64 s2 = (p.M > 2u) ? ((qs_u64)n_blk * 2ull) : 0ull;
    const qs_u64 s3 = (p.M > 3u) ? ((qs_u64)n_blk * 3ull) : 0ull;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (qs_u32 g = grp; g < n_blk; g += 4u) {
        const qs_u64 col0 = (qs_u64)(g * 256u + sub0 * 16u);
        const qs_u4 xa0 = *reinterpret_cast<const qs_u4*>(x_q + col0);
        const qs_u4 xb0 = *reinterpret_cast<const qs_u4*>(x_q + col0 + 16ull);
        const qs_u4 xa1 = *reinterpret_cast<const qs_u4*>(x_q + x1 + col0);
        const qs_u4 xb1 = *reinterpret_cast<const qs_u4*>(x_q + x1 + col0 + 16ull);
        const qs_u4 xa2 = *reinterpret_cast<const qs_u4*>(x_q + x2 + col0);
        const qs_u4 xb2 = *reinterpret_cast<const qs_u4*>(x_q + x2 + col0 + 16ull);
        const qs_u4 xa3 = *reinterpret_cast<const qs_u4*>(x_q + x3 + col0);
        const qs_u4 xb3 = *reinterpret_cast<const qs_u4*>(x_q + x3 + col0 + 16ull);
        qs_i32 d0 = sdot4_32_vec(wa, wb, xa0, xb0);
        qs_i32 d1 = sdot4_32_vec(wa, wb, xa1, xb1);
        qs_i32 d2 = sdot4_32_vec(wa, wb, xa2, xb2);
        qs_i32 d3 = sdot4_32_vec(wa, wb, xa3, xb3);
        if (g + 4u < n_blk) {
            LoadPack16<Bits>::run(w_row, ms_row, g + 4u, sub0, wa);
            LoadPack16<Bits>::run(w_row, ms_row, g + 4u, sub1, wb);
        }
        reduce8_i32_x4(d0, d1, d2, d3);
        if (lk8 == 0u) {
            const float ws = w_s[(qs_u64)g * (qs_u64)p.N + (qs_u64)n];
            a0 = qs_fma((float)d0, x_s[g] * ws, a0);
            if (p.M > 1u) a1 = qs_fma((float)d1, x_s[s1 + g] * ws, a1);
            if (p.M > 2u) a2 = qs_fma((float)d2, x_s[s2 + g] * ws, a2);
            if (p.M > 3u) a3 = qs_fma((float)d3, x_s[s3 + g] * ws, a3);
        }
    }
    a0 += QS_SHFL_XOR_F32(a0, 8u); a0 += QS_SHFL_XOR_F32(a0, 16u);
    a1 += QS_SHFL_XOR_F32(a1, 8u); a1 += QS_SHFL_XOR_F32(a1, 16u);
    a2 += QS_SHFL_XOR_F32(a2, 8u); a2 += QS_SHFL_XOR_F32(a2, 16u);
    a3 += QS_SHFL_XOR_F32(a3, 8u); a3 += QS_SHFL_XOR_F32(a3, 16u);
    if (lane == 0u) {
        y_out[ycol] = a0;
        if (p.M > 1u) y_out[ys + ycol] = a1;
        if (p.M > 2u) y_out[ys * 2ull + ycol] = a2;
        if (p.M > 3u) y_out[ys * 3ull + ycol] = a3;
    }
}

} // namespace qs_rdna_hint_q8

#define QS_DEFINE_GEMV_R4(BITS) \
QS_KERNEL qs_rdna_hint_gemv_q8_b##BITS##_r4( \
    QS_BUF_IN(qs_i8, x_q, 0), \
    QS_BUF_IN(float, x_s, 1), \
    QS_BUF_IN(qs_u8, w_q, 2), \
    QS_BUF_IN(qs_u8, w_ms, 3), \
    QS_BUF_IN(float, w_s, 4), \
    QS_BUF_OUT(float, y_out, 5), \
    QS_PARAM(QsRdnaHintGemvParams, p, 6) \
    QS_METAL_TG1_TID_ATTRS \
) { \
    qs_rdna_hint_q8::gemv_q8_r4_body<BITS##u>(x_q, x_s, w_q, w_ms, w_s, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
}

QS_DEFINE_GEMV_R4(4)
QS_DEFINE_GEMV_R4(5)
QS_DEFINE_GEMV_R4(6)
QS_DEFINE_GEMV_R4(8)
#undef QS_DEFINE_GEMV_R4

#endif // QS_RDNA_SUDOT4
