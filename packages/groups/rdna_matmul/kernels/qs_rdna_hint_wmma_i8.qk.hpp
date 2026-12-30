// SPDX-License-Identifier: Apache-2.0
// Universal AMD RDNA INT8 WMMA (`v_wmma_i32_16x16x16_iu8`) Prefill GEMM for ALL HINT2–8 widths!
//
// Targets BOTH RDNA 3.5 (`gfx1151`, `v4i` operands) AND RDNA 4 (`gfx1201`, `v2i` operands)
// from a single freestanding source with zero `libamdhip64`, zero runtime JIT, and 0 stack spills.
//
// Exact `I8-H256-B256F` numerics (`turbonax/docs/formats/hint8.md`):
//   - For each 256-column K-block `g = 0 .. K/256 - 1`:
//       * Zero exact int32 WMMA fragment accumulators `C_g[2][2]` (`|C_g| <= 256 * 127^2 < 2^24`).
//       * Loop `256 / BK` sub-tiles (16 WMMA `16x16x16` steps across K=256):
//           - Load `A[BM, BK]` `int8` activations (`x_q`) into LDS.
//           - Load `B[BN, BK]` `int8` weights directly (Bits==8) OR decode inline via
//             `qs_hint_v2::unpack16_i8<Bits>` (Bits in {4,5,6}, no unpack buffer) into LDS.
//           - Each wave computes a `32x32` part of the output tile = `2x2` of `16x16` WMMA tiles.
//       * Fold ONCE per 256-block:
//           `p_g = xs[m, g] * ws[g, n]` (rounded to f32)
//           `acc[m, n] = fma(float(C_g[m, n]), p_g, acc[m, n])` from `+0.0f` in ascending `g`.
//
// Launch geometry of a `BM x BN` tile: `tg_x = BM * BN / 32`, `grid_x = ceil(N / BN) * ceil(M / BM)`.
//   - `*_i8`:           64x64, BK 64, 128 threads, 8.5 KiB LDS.
//   - `*_i8_t128`:      128x128, BK 64, 512 threads, 17 KiB LDS; reads each weight and activation half as often.
//   - `b4_i8_m128_k256`: 128x64, BK 256, 256 threads, 48.8 KiB LDS; HINT4 on `gfx1151` only. Loads of 64
//     columns are 2x slower there when a row is a power of two long (1024 B for HINT4 with K = 2048).
//     This tile reads whole 256-weight blocks. The other widths and `gfx1201` lose more by its large LDS.
// AMDGPU compile requirement: `-fdenormal-fp-math=ieee` (`float_denorm_mode_16_64 == 3`).

#include "qs_rdna_hint_wmma.h"

struct QsRdnaHintWmmaParams {
    qs_u32 M;
    qs_u32 N;
    qs_u32 K;
    qs_u32 y_stride;
    qs_u32 y_col_off;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsRdnaHintWmmaParams) == 24, "");

#if defined(QS_RDNA_WMMA_I8)

namespace qs_rdna_wmma {

// One workgroup computes a `BM x BN` output tile with one wave per `32x32` part.
// `BK` columns are loaded between two barriers: 64, or a whole block of 256.
template <qs_u32 Bits, qs_u32 BM, qs_u32 BN, qs_u32 BK>
QS_FUNC QS_FORCEINLINE void gemm_wmma_i8_body(
    QS_GLOBAL_CONST_PTR(qs_i8) x_q,
    QS_GLOBAL_CONST_PTR(float) x_s,
    QS_GLOBAL_CONST_PTR(qs_u8) w_q,
    QS_GLOBAL_CONST_PTR(qs_u8) w_ms,
    QS_GLOBAL_CONST_PTR(float) w_s,
    QS_GLOBAL_PTR(float) y_out,
    const QsRdnaHintWmmaParams& p,
    qs_u32 tgid,
    qs_u32 tid
) {
    constexpr qs_u32 kWavesN = BN / 32u;
    constexpr qs_u32 kThreads = (BM / 32u) * kWavesN * 32u;
    constexpr qs_u32 kLdsRowU32 = LdsRow<BK>::kU32;
    constexpr qs_u32 kSubs = BK / 16u; // groups of 16 columns per row
    constexpr qs_u32 kPassesA = BM * kSubs / kThreads;
    constexpr qs_u32 kUnrollA = kPassesA < 4u ? kPassesA : 4u;
    QS_STATIC_ASSERT(kPassesA * kThreads == BM * kSubs, "every thread loads the same number of activation groups");
    QS_STATIC_ASSERT(kPassesA % kUnrollA == 0u, "the activation passes split into whole unrolled groups");
    QS_STATIC_ASSERT(BK == 64u || BK == 256u, "a block of 256 columns is loaded in 4 parts or whole");

    if (p.M == 0u || p.N == 0u || p.K == 0u) return;
    const qs_u32 n_tiles = (p.N + BN - 1u) / BN;
    const qs_u32 m_tiles = (p.M + BM - 1u) / BM;
    if (tgid >= n_tiles * m_tiles) return;

    const qs_u32 tm = tgid / n_tiles;
    const qs_u32 tn = tgid - tm * n_tiles;
    const qs_u32 tile_m = tm * BM;
    const qs_u32 tile_n = tn * BN;

    const qs_u32 wave = tid >> 5u;
    const qs_u32 lane = tid & 31u;
    const qs_u32 l16 = lane & 15u;
    const qs_u32 hi = lane >> 4u;
    const qs_u32 wm = (wave / kWavesN) * 32u;
    const qs_u32 wn = (wave % kWavesN) * 32u;
    // With 128 rows, a wave whose whole part lies outside the matrix only loads and waits.
    // The 64-row tiles have no such test: with it, the 64x64 HINT8 kernel spills on gfx1151.
    const bool live = BM == 64u || (tile_m + wm < p.M && tile_n + wn < p.N);

    // Double-buffer 128x128 (`BM==128, BK==64`: 34.8 KiB LDS, cuts barriers in half).
    // Keep 64x64 single-buffered (`8.7 KiB` LDS -> max CU occupancy, lowest VGPRs!) and BK==256 single-buffered.
    constexpr qs_u32 kBufs = (BM == 128u && BK == 64u) ? 2u : 1u;
    constexpr qs_u32 kLdsASize = BM * kLdsRowU32;
    constexpr qs_u32 kLdsBSize = BN * kLdsRowU32;
    QS_SHARED(qs_u32, lds_a_mem, kBufs * kLdsASize);
    QS_SHARED(qs_u32, lds_b_mem, kBufs * kLdsBSize);

    // 4 tiles (2x2 of 16x16) x 8 elems per lane = 32 f32 running accumulators.
    float acc00[8], acc01[8], acc10[8], acc11[8];
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 e = 0u; e < 8u; ++e) {
        acc00[e] = 0.0f;
        acc01[e] = 0.0f;
        acc10[e] = 0.0f;
        acc11[e] = 0.0f;
    }

    const qs_u32 n_blk = p.K >> 8u;
    const qs_u32 a_sub = tid % kSubs;
    const qs_u32 a_r0 = tid / kSubs;

    auto load_a_buf = [&](qs_u32* lds_a, qs_u32 g_idx, qs_u32 part_idx) {
        const qs_u32 k_byte = g_idx * 256u + part_idx * BK + a_sub * 16u;
        for (qs_u32 pass0 = 0u; pass0 < kPassesA; pass0 += kUnrollA) {
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
            for (qs_u32 u = 0u; u < kUnrollA; ++u) {
                const qs_u32 lr = a_r0 + (pass0 + u) * (kThreads / kSubs);
                const qs_u32 gm = tile_m + lr;
                const qs_u32 dst = lr * kLdsRowU32 + a_sub * 4u;
                if (gm < p.M) {
                    const qs_u4 v = *reinterpret_cast<const qs_u4*>(
                        x_q + (qs_u64)gm * (qs_u64)p.K + (qs_u64)k_byte
                    );
                    lds_a[dst + 0u] = v[0];
                    lds_a[dst + 1u] = v[1];
                    lds_a[dst + 2u] = v[2];
                    lds_a[dst + 3u] = v[3];
                } else {
                    lds_a[dst + 0u] = 0u;
                    lds_a[dst + 1u] = 0u;
                    lds_a[dst + 2u] = 0u;
                    lds_a[dst + 3u] = 0u;
                }
            }
        }
    };

    if (kBufs == 2u) {
        // Ping-pong double-buffered LDS (`BK == 64`): 1 barrier per K=64 sub-tile (halves WG syncs!)
        qs_u32 cur_buf = 0u;
        load_a_buf(lds_a_mem, 0u, 0u);
        load_b_tile<Bits, BN, BK, kThreads>(lds_b_mem, w_q, w_ms, tile_n, p.N, p.K, 0u, 0u, tid);
        QS_BARRIER_TG();

        for (qs_u32 g = 0u; g < n_blk; ++g) {
            qs_v8i c00 = {0, 0, 0, 0, 0, 0, 0, 0};
            qs_v8i c01 = {0, 0, 0, 0, 0, 0, 0, 0};
            qs_v8i c10 = {0, 0, 0, 0, 0, 0, 0, 0};
            qs_v8i c11 = {0, 0, 0, 0, 0, 0, 0, 0};

            for (qs_u32 part = 0u; part < 4u; ++part) {
                const qs_u32* la_cur = lds_a_mem + cur_buf * kLdsASize;
                const qs_u32* lb_cur = lds_b_mem + cur_buf * kLdsBSize;
                const qs_u32 next_buf = cur_buf ^ 1u;
                const bool has_next = (part + 1u < 4u) || (g + 1u < n_blk);
                const qs_u32 ng = (part + 1u < 4u) ? g : (g + 1u);
                const qs_u32 np = (part + 1u < 4u) ? (part + 1u) : 0u;

                if (live) {
#if defined(__clang__)
#pragma clang loop unroll_count(2)
#endif
                    for (qs_u32 ks = 0u; ks < 4u; ++ks) {
                        const qs_u32 k0_u32 = ks * 4u;
                        wmma_2x2_k16<BK>(la_cur, lb_cur, wm, wn, k0_u32, k0_u32, lane, c00, c01, c10, c11);
                    }
                }
                if (has_next) {
                    load_a_buf(lds_a_mem + next_buf * kLdsASize, ng, np);
                    load_b_tile<Bits, BN, BK, kThreads>(lds_b_mem + next_buf * kLdsBSize, w_q, w_ms, tile_n, p.N, p.K, ng, np, tid);
                    QS_BARRIER_TG();
                }
                cur_buf = next_buf;
            }

            // Exact B256F fold: p_g = xs[m, g] * ws[g, n] rounded to f32 before fma(float(C_g), p_g, acc).
            const qs_u32 gn0 = tile_n + wn + l16;
            const qs_u32 gn1 = tile_n + wn + 16u + l16;
            const float ws0 = (gn0 < p.N) ? w_s[(qs_u64)g * (qs_u64)p.N + (qs_u64)gn0] : 0.0f;
            const float ws1 = (gn1 < p.N) ? w_s[(qs_u64)g * (qs_u64)p.N + (qs_u64)gn1] : 0.0f;

#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
            for (qs_u32 e = 0u; e < 8u; ++e) {
                const qs_u32 r_off = wmma_row_of(hi, e);
                const qs_u32 gm0 = tile_m + wm + r_off;
                const qs_u32 gm1 = tile_m + wm + 16u + r_off;
                const float xs0 = (gm0 < p.M) ? x_s[(qs_u64)gm0 * (qs_u64)n_blk + (qs_u64)g] : 0.0f;
                const float xs1 = (gm1 < p.M) ? x_s[(qs_u64)gm1 * (qs_u64)n_blk + (qs_u64)g] : 0.0f;

                const float p00 = xs0 * ws0;
                const float p01 = xs0 * ws1;
                const float p10 = xs1 * ws0;
                const float p11 = xs1 * ws1;
                acc00[e] = qs_fma((float)c00[e], p00, acc00[e]);
                acc01[e] = qs_fma((float)c01[e], p01, acc01[e]);
                acc10[e] = qs_fma((float)c10[e], p10, acc10[e]);
                acc11[e] = qs_fma((float)c11[e], p11, acc11[e]);
            }
        }
    } else {
        for (qs_u32 g = 0u; g < n_blk; ++g) {
            qs_v8i c00 = {0, 0, 0, 0, 0, 0, 0, 0};
            qs_v8i c01 = {0, 0, 0, 0, 0, 0, 0, 0};
            qs_v8i c10 = {0, 0, 0, 0, 0, 0, 0, 0};
            qs_v8i c11 = {0, 0, 0, 0, 0, 0, 0, 0};

            for (qs_u32 part = 0u; part < 256u / BK; ++part) {
                load_a_buf(lds_a_mem, g, part);
                load_b_tile<Bits, BN, BK, kThreads>(lds_b_mem, w_q, w_ms, tile_n, p.N, p.K, g, part, tid);
                QS_BARRIER_TG();

                if (live) {
                    for (qs_u32 k64 = 0u; k64 < BK / 64u; ++k64) {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
                        for (qs_u32 ks = 0u; ks < 4u; ++ks) {
                            const qs_u32 k0_u32 = k64 * 16u + ks * 4u;
                            wmma_2x2_k16<BK>(lds_a_mem, lds_b_mem, wm, wn, k0_u32, k0_u32, lane, c00, c01, c10, c11);
                        }
                    }
                }
                QS_BARRIER_TG();
            }

            // Exact B256F fold: p_g = xs[m, g] * ws[g, n] rounded to f32 before fma(float(C_g), p_g, acc).
            const qs_u32 gn0 = tile_n + wn + l16;
            const qs_u32 gn1 = tile_n + wn + 16u + l16;
            const float ws0 = (gn0 < p.N) ? w_s[(qs_u64)g * (qs_u64)p.N + (qs_u64)gn0] : 0.0f;
            const float ws1 = (gn1 < p.N) ? w_s[(qs_u64)g * (qs_u64)p.N + (qs_u64)gn1] : 0.0f;

#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
            for (qs_u32 e = 0u; e < 8u; ++e) {
                const qs_u32 r_off = wmma_row_of(hi, e);
                const qs_u32 gm0 = tile_m + wm + r_off;
                const qs_u32 gm1 = tile_m + wm + 16u + r_off;
                const float xs0 = (gm0 < p.M) ? x_s[(qs_u64)gm0 * (qs_u64)n_blk + (qs_u64)g] : 0.0f;
                const float xs1 = (gm1 < p.M) ? x_s[(qs_u64)gm1 * (qs_u64)n_blk + (qs_u64)g] : 0.0f;

                const float p00 = xs0 * ws0;
                const float p01 = xs0 * ws1;
                const float p10 = xs1 * ws0;
                const float p11 = xs1 * ws1;
                acc00[e] = qs_fma((float)c00[e], p00, acc00[e]);
                acc01[e] = qs_fma((float)c01[e], p01, acc01[e]);
                acc10[e] = qs_fma((float)c10[e], p10, acc10[e]);
                acc11[e] = qs_fma((float)c11[e], p11, acc11[e]);
            }
        }
    }

    // Store output tile `[M, N]` F32.
    const qs_u32 gn0 = tile_n + wn + l16;
    const qs_u32 gn1 = tile_n + wn + 16u + l16;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 e = 0u; e < 8u; ++e) {
        const qs_u32 r_off = wmma_row_of(hi, e);
        const qs_u32 gm0 = tile_m + wm + r_off;
        const qs_u32 gm1 = tile_m + wm + 16u + r_off;
        if (gm0 < p.M) {
            if (gn0 < p.N) y_out[(qs_u64)gm0 * (qs_u64)p.y_stride + (qs_u64)p.y_col_off + (qs_u64)gn0] = acc00[e];
            if (gn1 < p.N) y_out[(qs_u64)gm0 * (qs_u64)p.y_stride + (qs_u64)p.y_col_off + (qs_u64)gn1] = acc01[e];
        }
        if (gm1 < p.M) {
            if (gn0 < p.N) y_out[(qs_u64)gm1 * (qs_u64)p.y_stride + (qs_u64)p.y_col_off + (qs_u64)gn0] = acc10[e];
            if (gn1 < p.N) y_out[(qs_u64)gm1 * (qs_u64)p.y_stride + (qs_u64)p.y_col_off + (qs_u64)gn1] = acc11[e];
        }
    }
}

} // namespace qs_rdna_wmma

#define QS_DEFINE_WMMA_GEMM_KERNEL(NAME, BITS, BM, BN, BK) \
QS_KERNEL NAME( \
    QS_BUF_IN(qs_i8, x_q, 0), \
    QS_BUF_IN(float, x_s, 1), \
    QS_BUF_IN(qs_u8, w_q, 2), \
    QS_BUF_IN(qs_u8, w_ms, 3), \
    QS_BUF_IN(float, w_s, 4), \
    QS_BUF_OUT(float, y_out, 5), \
    QS_PARAM(QsRdnaHintWmmaParams, p, 6) \
    QS_METAL_TG1_TID_ATTRS \
) { \
    qs_rdna_wmma::gemm_wmma_i8_body<BITS##u, BM##u, BN##u, BK##u>(x_q, x_s, w_q, w_ms, w_s, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
}

QS_DEFINE_WMMA_GEMM_KERNEL(qs_rdna_hint_gemm_wmma_b4_i8, 4, 64, 64, 64)
QS_DEFINE_WMMA_GEMM_KERNEL(qs_rdna_hint_gemm_wmma_b5_i8, 5, 64, 64, 64)
QS_DEFINE_WMMA_GEMM_KERNEL(qs_rdna_hint_gemm_wmma_b6_i8, 6, 64, 64, 64)
QS_DEFINE_WMMA_GEMM_KERNEL(qs_rdna_hint_gemm_wmma_b8_i8, 8, 64, 64, 64)
QS_DEFINE_WMMA_GEMM_KERNEL(qs_rdna_hint_gemm_wmma_b4_i8_t128, 4, 128, 128, 64)
QS_DEFINE_WMMA_GEMM_KERNEL(qs_rdna_hint_gemm_wmma_b5_i8_t128, 5, 128, 128, 64)
QS_DEFINE_WMMA_GEMM_KERNEL(qs_rdna_hint_gemm_wmma_b6_i8_t128, 6, 128, 128, 64)
QS_DEFINE_WMMA_GEMM_KERNEL(qs_rdna_hint_gemm_wmma_b8_i8_t128, 8, 128, 128, 64)
QS_DEFINE_WMMA_GEMM_KERNEL(qs_rdna_hint_gemm_wmma_b4_i8_m128_k256, 4, 128, 64, 256)
#undef QS_DEFINE_WMMA_GEMM_KERNEL

// ---------------------------------------------------------------------------
// Fused HC Up-Projection (`K = 256`, `N_total = 4 * dim`) + Sigmoid Gate Pre-Mix
//   Eliminates the `[M, 8192]` F32 `hc_gate` buffer (`10.74 GB` DRAM traffic per chunk!)
//   AND reuses `lds_a[64, 256]` 4x across all 4 HC streams `c = 0..3`!
//   Computes: `cur_f32[m, n] = 0.25f * sum_{c=0..3} xn[m, c, n] * sigmoid(gate[m, c, n])`.
//   Launch: `tg_x = 128` (4 waves, BM=64, BN=64, BK=256), `grid_x = ceil(M / 64) * (dim / 64)`.
// ---------------------------------------------------------------------------
struct QsRdnaHintHcUpMixParams {
    qs_u32 M;
    qs_u32 dim; // 2048 (`N_total = 4 * dim = 8192`, `K = 256`)
};
QS_STATIC_ASSERT(sizeof(QsRdnaHintHcUpMixParams) == 8, "");

namespace qs_rdna_wmma {

QS_FUNC QS_FORCEINLINE float hc_fast_sigmoid_f32(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + __builtin_amdgcn_exp2f(-x * 1.4426950408889634f));
    }
    const float e = __builtin_amdgcn_exp2f(x * 1.4426950408889634f);
    return e / (1.0f + e);
}

template <qs_u32 Bits>
QS_FUNC QS_FORCEINLINE void hc_up_mix_wmma_body(
    QS_GLOBAL_CONST_PTR(qs_i8) x_q,
    QS_GLOBAL_CONST_PTR(float) x_s,
    QS_GLOBAL_CONST_PTR(qs_u8) w_q,
    QS_GLOBAL_CONST_PTR(qs_u8) w_ms,
    QS_GLOBAL_CONST_PTR(float) w_s,
    QS_GLOBAL_CONST_PTR(float) xn_in,
    QS_GLOBAL_PTR(float) cur_f32,
    const QsRdnaHintHcUpMixParams& p,
    qs_u32 tgid,
    qs_u32 tid
) {
    constexpr qs_u32 BM = 64u;
    constexpr qs_u32 BN = 64u;
    constexpr qs_u32 BK_B = 64u;
    constexpr qs_u32 kThreads = 128u;
    constexpr qs_u32 kLdsAStride = LdsRow<256u>::kU32; // 65 u32 -> 16.6 KiB: load x_q[64, 256] ONCE for all 4 streams!
    constexpr qs_u32 kLdsBStride = LdsRow<BK_B>::kU32; // 17 u32 -> 4.3 KiB x 2 double-buffered = 8.7 KiB (25.6 KiB total -> 2 WGs/CU!)

    if (p.M == 0u || p.dim == 0u) return;
    const qs_u32 n_tiles = (p.dim + BN - 1u) / BN;
    const qs_u32 m_tiles = (p.M + BM - 1u) / BM;
    if (tgid >= n_tiles * m_tiles) return;

    const qs_u32 tm = tgid / n_tiles;
    const qs_u32 tn = tgid - tm * n_tiles;
    const qs_u32 tile_m = tm * BM;
    const qs_u32 tile_n = tn * BN;

    const qs_u32 wave = tid >> 5u;
    const qs_u32 lane = tid & 31u;
    const qs_u32 l16 = lane & 15u;
    const qs_u32 hi = lane >> 4u;
    const qs_u32 wm = (wave >> 1u) * 32u;
    const qs_u32 wn = (wave & 1u) * 32u;

    QS_SHARED(qs_u32, lds_a, BM * kLdsAStride);
    QS_SHARED(qs_u32, lds_b_mem, 2u * BN * kLdsBStride);
    QS_SHARED(float, lds_xs, BM);

    if (tid < BM) {
        const qs_u32 gm = tile_m + tid;
        lds_xs[tid] = (gm < p.M) ? x_s[gm] : 0.0f;
    }

    // Load entire A[64, 256] int8 ONCE into lds_a (8 passes x 16 rows/pass, 4x less global A traffic!).
    {
        const qs_u32 a_sub = tid & 15u; // 16 x 16B = 256B per row
        const qs_u32 a_r0 = tid >> 4u;  // 8 rows per pass, 8 passes = 64 rows
#if defined(__clang__)
#pragma clang loop unroll_count(4)
#endif
        for (qs_u32 pass = 0u; pass < 8u; ++pass) {
            const qs_u32 lr = a_r0 + pass * 8u;
            const qs_u32 gm = tile_m + lr;
            const qs_u32 dst = lr * kLdsAStride + a_sub * 4u;
            if (gm < p.M) {
                const qs_u4 v = *reinterpret_cast<const qs_u4*>(
                    x_q + (qs_u64)gm * 256ull + (qs_u64)(a_sub * 16u)
                );
                lds_a[dst + 0u] = v[0];
                lds_a[dst + 1u] = v[1];
                lds_a[dst + 2u] = v[2];
                lds_a[dst + 3u] = v[3];
            } else {
                lds_a[dst + 0u] = 0u;
                lds_a[dst + 1u] = 0u;
                lds_a[dst + 2u] = 0u;
                lds_a[dst + 3u] = 0u;
            }
        }
    }

    float mix00[8], mix01[8], mix10[8], mix11[8];
#pragma clang loop unroll(full)
    for (qs_u32 e = 0u; e < 8u; ++e) {
        mix00[e] = 0.0f; mix01[e] = 0.0f; mix10[e] = 0.0f; mix11[e] = 0.0f;
    }

    const qs_u32 N_total = p.dim * 4u;
    const qs_u32 gn0_local = tile_n + wn + l16;
    const qs_u32 gn1_local = tile_n + wn + 16u + l16;
    constexpr qs_u32 kLdsBSize = BN * kLdsBStride;

    // Preload stream 0, part 0 into buf 0.
    qs_u32 cur_buf = 0u;
    load_b_tile<Bits, BN, BK_B, kThreads>(lds_b_mem, w_q, w_ms, tile_n, N_total, 256u, 0u, 0u, tid);
    QS_BARRIER_TG();

#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (qs_u32 c = 0u; c < 4u; ++c) {
        qs_v8i c00 = {0, 0, 0, 0, 0, 0, 0, 0};
        qs_v8i c01 = {0, 0, 0, 0, 0, 0, 0, 0};
        qs_v8i c10 = {0, 0, 0, 0, 0, 0, 0, 0};
        qs_v8i c11 = {0, 0, 0, 0, 0, 0, 0, 0};

#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (qs_u32 part = 0u; part < 4u; ++part) {
            const qs_u32* lb_cur = lds_b_mem + cur_buf * kLdsBSize;
            const qs_u32 next_buf = cur_buf ^ 1u;
            const bool has_next = (part + 1u < 4u) || (c + 1u < 4u);
            const qs_u32 nc = (part + 1u < 4u) ? c : (c + 1u);
            const qs_u32 np = (part + 1u < 4u) ? (part + 1u) : 0u;

#if defined(__clang__)
#pragma clang loop unroll_count(2)
#endif
            for (qs_u32 ks = 0u; ks < 4u; ++ks) {
                const qs_u32 k0_a = part * 16u + ks * 4u;
                const qs_u32 k0_b = ks * 4u;
                wmma_2x2_k16<256u, BK_B>(lds_a, lb_cur, wm, wn, k0_a, k0_b, lane, c00, c01, c10, c11);
            }
            if (has_next) {
                load_b_tile<Bits, BN, BK_B, kThreads>(lds_b_mem + next_buf * kLdsBSize, w_q, w_ms, nc * p.dim + tile_n, N_total, 256u, 0u, np, tid);
                QS_BARRIER_TG();
            }
            cur_buf = next_buf;
        }

        const qs_u32 gn0 = c * p.dim + gn0_local;
        const qs_u32 gn1 = c * p.dim + gn1_local;
        const float ws0 = (gn0_local < p.dim) ? w_s[gn0] : 0.0f;
        const float ws1 = (gn1_local < p.dim) ? w_s[gn1] : 0.0f;
        const qs_u64 c_off = (qs_u64)c * (qs_u64)p.dim;
        const qs_u64 row_stride = (qs_u64)N_total;

#pragma clang loop unroll(full)
        for (qs_u32 e = 0u; e < 8u; ++e) {
            const qs_u32 r_off = wmma_row_of(hi, e);
            const qs_u32 gm0 = tile_m + wm + r_off;
            const qs_u32 gm1 = tile_m + wm + 16u + r_off;
            if (gm0 < p.M) {
                const float xs0 = lds_xs[wm + r_off];
                const qs_u64 base0 = (qs_u64)gm0 * row_stride + c_off;
                if (gn0_local < p.dim) mix00[e] = qs_fma(xn_in[base0 + gn0_local], hc_fast_sigmoid_f32((float)c00[e] * (xs0 * ws0)), mix00[e]);
                if (gn1_local < p.dim) mix01[e] = qs_fma(xn_in[base0 + gn1_local], hc_fast_sigmoid_f32((float)c01[e] * (xs0 * ws1)), mix01[e]);
            }
            if (gm1 < p.M) {
                const float xs1 = lds_xs[wm + 16u + r_off];
                const qs_u64 base1 = (qs_u64)gm1 * row_stride + c_off;
                if (gn0_local < p.dim) mix10[e] = qs_fma(xn_in[base1 + gn0_local], hc_fast_sigmoid_f32((float)c10[e] * (xs1 * ws0)), mix10[e]);
                if (gn1_local < p.dim) mix11[e] = qs_fma(xn_in[base1 + gn1_local], hc_fast_sigmoid_f32((float)c11[e] * (xs1 * ws1)), mix11[e]);
            }
        }
    }

#pragma clang loop unroll(full)
    for (qs_u32 e = 0u; e < 8u; ++e) {
        const qs_u32 r_off = wmma_row_of(hi, e);
        const qs_u32 gm0 = tile_m + wm + r_off;
        const qs_u32 gm1 = tile_m + wm + 16u + r_off;
        if (gm0 < p.M) {
            if (gn0_local < p.dim) cur_f32[(qs_u64)gm0 * (qs_u64)p.dim + (qs_u64)gn0_local] = mix00[e] * 0.25f;
            if (gn1_local < p.dim) cur_f32[(qs_u64)gm0 * (qs_u64)p.dim + (qs_u64)gn1_local] = mix01[e] * 0.25f;
        }
        if (gm1 < p.M) {
            if (gn0_local < p.dim) cur_f32[(qs_u64)gm1 * (qs_u64)p.dim + (qs_u64)gn0_local] = mix10[e] * 0.25f;
            if (gn1_local < p.dim) cur_f32[(qs_u64)gm1 * (qs_u64)p.dim + (qs_u64)gn1_local] = mix11[e] * 0.25f;
        }
    }
}

} // namespace qs_rdna_wmma

#define QS_DEFINE_HC_UP_MIX_WMMA(BITS) \
QS_KERNEL qs_rdna_hint_hc_up_mix_b##BITS##_i8( \
    QS_BUF_IN(qs_i8, x_q, 0), \
    QS_BUF_IN(float, x_s, 1), \
    QS_BUF_IN(qs_u8, w_q, 2), \
    QS_BUF_IN(qs_u8, w_ms, 3), \
    QS_BUF_IN(float, w_s, 4), \
    QS_BUF_IN(float, xn_in, 5), \
    QS_BUF_OUT(float, cur_f32, 6), \
    QS_PARAM(QsRdnaHintHcUpMixParams, p, 7) \
    QS_METAL_TG1_TID_ATTRS \
) { \
    qs_rdna_wmma::hc_up_mix_wmma_body<BITS##u>(x_q, x_s, w_q, w_ms, w_s, xn_in, cur_f32, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
}

QS_DEFINE_HC_UP_MIX_WMMA(4)
QS_DEFINE_HC_UP_MIX_WMMA(5)
QS_DEFINE_HC_UP_MIX_WMMA(6)
QS_DEFINE_HC_UP_MIX_WMMA(8)
#undef QS_DEFINE_HC_UP_MIX_WMMA

#endif // QS_RDNA_WMMA_I8
