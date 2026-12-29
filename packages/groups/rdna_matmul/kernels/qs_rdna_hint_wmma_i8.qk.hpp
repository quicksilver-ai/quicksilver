// SPDX-License-Identifier: Apache-2.0
// Universal AMD RDNA INT8 WMMA (`v_wmma_i32_16x16x16_iu8`) Prefill GEMM for ALL HINT2–8 widths!
//
// Targets BOTH RDNA 3.5 (`gfx1151`, `v4i` operands) AND RDNA 4 (`gfx1201`, `v2i` operands)
// from a single freestanding source with zero `libamdhip64`, zero runtime JIT, and 0 stack spills.
//
// Exact `I8-H256-B256F` numerics (`turbonax/docs/formats/hint8.md`):
//   - For each 256-column K-block `g = 0 .. K/256 - 1`:
//       * Zero exact int32 WMMA fragment accumulators `C_g[2][2]` (`|C_g| <= 256 * 127^2 < 2^24`).
//       * Loop 4 sub-tiles of `BK = 64` (16 WMMA `16x16x16` steps across K=256):
//           - Load `A[BM, 64]` `int8` activations (`x_q`) into LDS.
//           - Load `B[BN, 64]` `int8` weights directly (Bits==8) OR decode inline via
//             `qs_hint_v2::unpack16_i8<Bits>` (Bits in {4,5,6}, no unpack buffer) into LDS.
//           - Each wave computes a `32x32` part of the output tile = `2x2` of `16x16` WMMA tiles.
//       * Fold ONCE per 256-block:
//           `p_g = xs[m, g] * ws[g, n]` (rounded to f32)
//           `acc[m, n] = fma(float(C_g[m, n]), p_g, acc[m, n])` from `+0.0f` in ascending `g`.
//
// Launch geometry of a `BM x BN` tile: `tg_x = BM * BN / 32`, `grid_x = ceil(N / BN) * ceil(M / BM)`.
//   - `*_i8`:      64x64, 128 threads, 8.5 KiB LDS.
//   - `*_i8_t128`: 128x128, 512 threads, 17 KiB LDS; reads each weight and activation half as often.
// AMDGPU compile requirement: `-fdenormal-fp-math=ieee` (`float_denorm_mode_16_64 == 3`).

#include "qs_kernel.h"
#include "qs_hint_v2_decode.qkh.hpp"

struct QsRdnaHintWmmaParams {
    qs_u32 M;
    qs_u32 N;
    qs_u32 K;
    qs_u32 y_stride;
    qs_u32 y_col_off;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsRdnaHintWmmaParams) == 24, "");

#if defined(__HIP__) && defined(__AMDGCN__)

namespace qs_rdna_wmma {

typedef int qs_v2i __attribute__((ext_vector_type(2)));
typedef int qs_v4i __attribute__((ext_vector_type(4)));
typedef int qs_v8i __attribute__((ext_vector_type(8)));

// Padded LDS stride (68 B = 17 u32s per 64-byte row) eliminates bank conflicts on 32-bank LDS.
static constexpr qs_u32 kLdsRowU32 = 17u;

// Single 16x16x16 signed int8 WMMA step:
//   Computes `D[16, 16] += A_tile[16, 16] * B_tile[16, 16]^T`
//   where `A_tile` sits at `lds_a[(m0 + r) * 17 + k0_u32 ..]`
//   and   `B_tile` sits at `lds_b[(n0 + c) * 17 + k0_u32 ..]`.
//
// Lane mapping (`lane in 0..31`, `l16 = lane & 15`, `hi = lane >> 4`):
//   In AMD's `v_wmma_i32_16x16x16_iu8(A_signed, a, B_signed, b, c, clamp)`:
//   `D[row, col]` puts `a`'s matrix index `l16` on `row` and `b`'s matrix index `l16` on `col`?
//   NO! On RDNA3/4 WMMA: `D[i, j] = sum_k A[i, k] * B[j, k]`, and in wave32:
//     - Operand A (`16x16`): lane `l` provides **row `l & 15`** (all 16 k on gfx11, 8 k on gfx12).
//     - Operand B (`16x16`): lane `l` provides **col `l & 15`** (all 16 k on gfx11, 8 k on gfx12).
//     - Output D (`16x16`): lane `l` holds **col `j = l & 15`** and 8 rows `i`:
//         * `gfx1151` (RDNA 3.5): `row = 2 * elem + (lane >> 4)` (interleaved even/odd rows)
//         * `gfx1201` (RDNA 4):   `row = 8 * (lane >> 4) + elem` (contiguous top/bottom 8 rows)
//   Note: Passing `(A, B)` gives `D[m, n]` with `n = lane & 15` and 8 `m` values per lane!
QS_FUNC QS_FORCEINLINE qs_v8i wmma_step_16x16x16(
    const qs_u32* lds_a,
    const qs_u32* lds_b,
    qs_u32 m0,
    qs_u32 n0,
    qs_u32 k0_u32,
    qs_u32 lane,
    qs_v8i acc
) {
    const qs_u32 l16 = lane & 15u;
    const qs_u32 hi = lane >> 4u;
#if defined(__gfx1201__)
    const qs_u32 a_base = (m0 + l16) * kLdsRowU32 + k0_u32 + hi * 2u;
    const qs_u32 b_base = (n0 + l16) * kLdsRowU32 + k0_u32 + hi * 2u;
    qs_v2i va = { (int)lds_a[a_base + 0u], (int)lds_a[a_base + 1u] };
    qs_v2i vb = { (int)lds_b[b_base + 0u], (int)lds_b[b_base + 1u] };
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va, true, vb, acc, false);
#else
    (void)hi;
    const qs_u32 a_base = (m0 + l16) * kLdsRowU32 + k0_u32;
    const qs_u32 b_base = (n0 + l16) * kLdsRowU32 + k0_u32;
    qs_v4i va = {
        (int)lds_a[a_base + 0u], (int)lds_a[a_base + 1u],
        (int)lds_a[a_base + 2u], (int)lds_a[a_base + 3u]
    };
    qs_v4i vb = {
        (int)lds_b[b_base + 0u], (int)lds_b[b_base + 1u],
        (int)lds_b[b_base + 2u], (int)lds_b[b_base + 3u]
    };
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, va, true, vb, acc, false);
#endif
}

QS_FUNC QS_FORCEINLINE qs_u32 wmma_row_of(qs_u32 hi, qs_u32 elem) {
#if defined(__gfx1201__)
    return hi * 8u + elem;
#else
    return elem * 2u + hi;
#endif
}

template <qs_u32 Bits>
QS_FUNC QS_FORCEINLINE qs_u64 row_bytes_codes(qs_u32 K) {
    return (qs_u64)(K >> 8u) * (qs_u64)((Bits == 8u) ? 256u : (Bits * 32u));
}

template <qs_u32 Bits>
QS_FUNC QS_FORCEINLINE qs_u64 row_bytes_mscales(qs_u32 K) {
    return (Bits == 8u) ? 0ull : ((qs_u64)(K >> 8u) * (qs_u64)((Bits == 2u) ? 20u : 16u));
}

template <qs_u32 Bits>
struct LoadB16 {
    static QS_DEVICE QS_FORCEINLINE void run(
        qs_u32* lds_b,
        qs_u32 dst,
        QS_GLOBAL_CONST_PTR(qs_u8) w_q,
        QS_GLOBAL_CONST_PTR(qs_u8) w_ms,
        qs_u32 gn,
        qs_u64 c_stride,
        qs_u64 m_stride,
        qs_u32 g,
        qs_u32 sub_in_256
    ) {
        const qs_u64 c_off = (qs_u64)gn * c_stride + (qs_u64)g * (qs_u64)(Bits * 32u);
        const qs_u64 m_off = (qs_u64)gn * m_stride + (qs_u64)g * (qs_u64)((Bits == 2u) ? 20u : 16u);
        qs_u32 p4[4];
        qs_hint_v2::unpack16_i8<Bits>(w_q + c_off, w_ms + m_off, sub_in_256, p4);
        lds_b[dst + 0u] = p4[0];
        lds_b[dst + 1u] = p4[1];
        lds_b[dst + 2u] = p4[2];
        lds_b[dst + 3u] = p4[3];
    }
};

template <>
struct LoadB16<8u> {
    static QS_DEVICE QS_FORCEINLINE void run(
        qs_u32* lds_b,
        qs_u32 dst,
        QS_GLOBAL_CONST_PTR(qs_u8) w_q,
        QS_GLOBAL_CONST_PTR(qs_u8) w_ms,
        qs_u32 gn,
        qs_u64 c_stride,
        qs_u64 m_stride,
        qs_u32 g,
        qs_u32 sub_in_256
    ) {
        (void)w_ms;
        (void)m_stride;
        QS_GLOBAL_CONST_PTR(qs_u32) src = (QS_GLOBAL_CONST_PTR(qs_u32))(
            w_q + (qs_u64)gn * c_stride + (qs_u64)g * 256ull + (qs_u64)sub_in_256 * 16ull
        );
        lds_b[dst + 0u] = src[0];
        lds_b[dst + 1u] = src[1];
        lds_b[dst + 2u] = src[2];
        lds_b[dst + 3u] = src[3];
    }
};

// Loads the `int8` weight tile `B[tile_n .. tile_n + BN - 1, g*256 + sub64*64 .. +63]` into `lds_b`:
// `BN * 4` groups of 16 weights, spread over the `Threads` threads of the workgroup.
template <qs_u32 Bits, qs_u32 BN, qs_u32 Threads>
QS_FUNC QS_FORCEINLINE void load_b_tile(
    qs_u32* lds_b,
    QS_GLOBAL_CONST_PTR(qs_u8) w_q,
    QS_GLOBAL_CONST_PTR(qs_u8) w_ms,
    qs_u32 tile_n,
    qs_u32 N,
    qs_u32 K,
    qs_u32 g,
    qs_u32 sub64,
    qs_u32 tid
) {
    const qs_u64 c_stride = row_bytes_codes<Bits>(K);
    const qs_u64 m_stride = row_bytes_mscales<Bits>(K);
    const qs_u32 sub_in_64 = tid & 3u;       // 0..3 (4 x 16 = 64 cols)
    const qs_u32 sub_in_256 = sub64 * 4u + sub_in_64;
    const qs_u32 r0 = tid >> 2u;
    constexpr qs_u32 kPasses = BN * 4u / Threads;
    QS_STATIC_ASSERT(kPasses * Threads == BN * 4u, "every thread loads the same number of weight groups");

#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 pass = 0u; pass < kPasses; ++pass) {
        const qs_u32 lr = r0 + pass * (Threads / 4u);
        const qs_u32 gn = tile_n + lr;
        const qs_u32 dst = lr * kLdsRowU32 + sub_in_64 * 4u;
        if (gn < N) {
            LoadB16<Bits>::run(lds_b, dst, w_q, w_ms, gn, c_stride, m_stride, g, sub_in_256);
        } else {
            lds_b[dst + 0u] = 0u;
            lds_b[dst + 1u] = 0u;
            lds_b[dst + 2u] = 0u;
            lds_b[dst + 3u] = 0u;
        }
    }
}

// One workgroup computes a `BM x BN` output tile with one wave per `32x32` part.
template <qs_u32 Bits, qs_u32 BM, qs_u32 BN>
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
    constexpr qs_u32 kPassesA = BM * 4u / kThreads;
    QS_STATIC_ASSERT(kPassesA * kThreads == BM * 4u, "every thread loads the same number of activation groups");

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
    // In the large tile, a wave whose whole part lies outside the matrix only loads and waits.
    // The 64x64 tile has no such test: with it, the HINT8 kernel spills on gfx1151.
    const bool live = BM == 64u || (tile_m + wm < p.M && tile_n + wn < p.N);

    QS_SHARED(qs_u32, lds_a, BM * kLdsRowU32);
    QS_SHARED(qs_u32, lds_b, BN * kLdsRowU32);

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
    const qs_u32 a_sub_in_64 = tid & 3u;
    const qs_u32 a_r0 = tid >> 2u;

    for (qs_u32 g = 0u; g < n_blk; ++g) {
        qs_v8i c00 = {0, 0, 0, 0, 0, 0, 0, 0};
        qs_v8i c01 = {0, 0, 0, 0, 0, 0, 0, 0};
        qs_v8i c10 = {0, 0, 0, 0, 0, 0, 0, 0};
        qs_v8i c11 = {0, 0, 0, 0, 0, 0, 0, 0};

        for (qs_u32 sub64 = 0u; sub64 < 4u; ++sub64) {
            // Load A[BM, 64] int8 into lds_a, 16 B per thread and pass.
            const qs_u32 k_byte = g * 256u + sub64 * 64u + a_sub_in_64 * 16u;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
            for (qs_u32 pass = 0u; pass < kPassesA; ++pass) {
                const qs_u32 lr = a_r0 + pass * (kThreads / 4u);
                const qs_u32 gm = tile_m + lr;
                const qs_u32 dst = lr * kLdsRowU32 + a_sub_in_64 * 4u;
                if (gm < p.M) {
                    QS_GLOBAL_CONST_PTR(qs_u32) src = (QS_GLOBAL_CONST_PTR(qs_u32))(
                        x_q + (qs_u64)gm * (qs_u64)p.K + (qs_u64)k_byte
                    );
                    lds_a[dst + 0u] = src[0];
                    lds_a[dst + 1u] = src[1];
                    lds_a[dst + 2u] = src[2];
                    lds_a[dst + 3u] = src[3];
                } else {
                    lds_a[dst + 0u] = 0u;
                    lds_a[dst + 1u] = 0u;
                    lds_a[dst + 2u] = 0u;
                    lds_a[dst + 3u] = 0u;
                }
            }

            // Load/decode B[BN, 64] int8 into lds_b.
            load_b_tile<Bits, BN, kThreads>(lds_b, w_q, w_ms, tile_n, p.N, p.K, g, sub64, tid);
            QS_BARRIER_TG();

            // 4 x K=16 WMMA steps per BK=64 sub-tile.
            if (live) {
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
                for (qs_u32 ks = 0u; ks < 4u; ++ks) {
                    const qs_u32 k0_u32 = ks * 4u;
                    c00 = wmma_step_16x16x16(lds_a, lds_b, wm + 0u,  wn + 0u,  k0_u32, lane, c00);
                    c01 = wmma_step_16x16x16(lds_a, lds_b, wm + 0u,  wn + 16u, k0_u32, lane, c01);
                    c10 = wmma_step_16x16x16(lds_a, lds_b, wm + 16u, wn + 0u,  k0_u32, lane, c10);
                    c11 = wmma_step_16x16x16(lds_a, lds_b, wm + 16u, wn + 16u, k0_u32, lane, c11);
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

#define QS_DEFINE_WMMA_GEMM_KERNEL(NAME, BITS, BM, BN) \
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
    qs_rdna_wmma::gemm_wmma_i8_body<BITS##u, BM##u, BN##u>(x_q, x_s, w_q, w_ms, w_s, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
}

QS_DEFINE_WMMA_GEMM_KERNEL(qs_rdna_hint_gemm_wmma_b4_i8, 4, 64, 64)
QS_DEFINE_WMMA_GEMM_KERNEL(qs_rdna_hint_gemm_wmma_b5_i8, 5, 64, 64)
QS_DEFINE_WMMA_GEMM_KERNEL(qs_rdna_hint_gemm_wmma_b6_i8, 6, 64, 64)
QS_DEFINE_WMMA_GEMM_KERNEL(qs_rdna_hint_gemm_wmma_b8_i8, 8, 64, 64)
QS_DEFINE_WMMA_GEMM_KERNEL(qs_rdna_hint_gemm_wmma_b4_i8_t128, 4, 128, 128)
QS_DEFINE_WMMA_GEMM_KERNEL(qs_rdna_hint_gemm_wmma_b5_i8_t128, 5, 128, 128)
QS_DEFINE_WMMA_GEMM_KERNEL(qs_rdna_hint_gemm_wmma_b6_i8_t128, 6, 128, 128)
QS_DEFINE_WMMA_GEMM_KERNEL(qs_rdna_hint_gemm_wmma_b8_i8_t128, 8, 128, 128)
#undef QS_DEFINE_WMMA_GEMM_KERNEL

#endif // __HIP__ && __AMDGCN__
