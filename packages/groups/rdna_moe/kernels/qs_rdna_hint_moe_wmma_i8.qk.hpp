// SPDX-License-Identifier: Apache-2.0
// Universal AMD RDNA INT8 WMMA (`v_wmma_i32_16x16x16_iu8`) Grouped MoE Prefill for ALL HINT2–8!
//
// Targets BOTH RDNA 3.5 (`gfx1151`, `v4i`) AND RDNA 4 (`gfx1201`, `v2i`) with ZERO unpacked-expert
// scratch VRAM (`0 B` — inline-LDS decode of int8 weight tiles via `qs_hint_v2::unpack16_i8<Bits>`).
//
// The GEMM kernels walk a worklist `{ u32 exp_id, u32 row0, u32 R, u32 0 }[tile_count[0]]` with
// `1 <= R <= BM` rows per tile. Two kernels write such a list:
//   - `pf_gemm_moe_group_c512` / `qs_fusion_pf_gemm_moe_group_u32` for chunks of at most 512 tokens
//     (`einfo` +0x800/+0x1000 for `BM = 16`, +0x804/+0x3000 for `BM = 32`).
//   - `qs_rdna_hint_moe_tiles` below, for any chunk. `pf_moe_group` (`gfx1151`, chunks above 512)
//     writes only `{ off, cnt }[256]`, so its output needs this kernel.
//
// Tile geometry: `BM` rows x 64 columns, 4 waves = 128 threads, one `BM x 16` part per wave.
//   - `*_i8_k256`:     `BM = 16`, 20.4 KiB LDS; the faster one up to 16 rows per expert.
//   - `*_i8_t32_k256`: `BM = 32`, 24.5 KiB LDS; reads the weights of an expert half as often when it has
//     more than 16 rows.
// Each load phase reads whole blocks of 256 weights. Loads of 64 columns are much slower when the rows
// lie a power of two apart: 3.1x on `gfx1151` for HINT4 with `K = 2048` (1024 B per row).
// Launch geometry: `tg_x = 128`, `grid_x = max_tiles * ceil(N / 64)` (exits when `tile_idx >= tile_count[0]`).
//
// AMDGPU compile requirement: `-fdenormal-fp-math=ieee` (`float_denorm_mode_16_64 == 3`).

#include "qs_rdna_hint_wmma.h"

struct QsRdnaHintMoeWmmaParams {
    qs_u32 N;
    qs_u32 K;
    qs_u32 max_tiles;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsRdnaHintMoeWmmaParams) == 16, "");

struct QsRdnaHintMoeTilesParams {
    qs_u32 n_experts; // 1..256
    qs_u32 bm;        // rows per tile of the GEMM kernel: 16, 32, or 64
    qs_u32 max_tiles; // room in `tiles`; n_experts + n_slots / bm always suffices
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsRdnaHintMoeTilesParams) == 16, "");

#if defined(QS_RDNA_WMMA_I8)

namespace qs_rdna_moe_wmma {

using qs_rdna_wmma::qs_v8i;
using qs_rdna_wmma::qs_u4;
using qs_rdna_wmma::wmma_row_of;
using qs_rdna_wmma::row_bytes_codes;
using qs_rdna_wmma::row_bytes_mscales;

static constexpr qs_u32 kBN = 64u;   // columns of the output tile
static constexpr qs_u32 kSubs = 16u; // groups of 16 values in a row of 256
static constexpr qs_u32 kLdsRowU32 = qs_rdna_wmma::LdsRow<256u>::kU32; // 65 u32

QS_FUNC QS_FORCEINLINE qs_v8i wmma_step_16x16x16(
    const qs_u32* lds_a,
    const qs_u32* lds_b,
    qs_u32 m0,
    qs_u32 n0,
    qs_u32 k0_u32,
    qs_u32 lane,
    qs_v8i acc
) {
    return qs_rdna_wmma::wmma_step_16x16x16<256u>(lds_a, lds_b, m0, n0, k0_u32, lane, acc);
}

template <qs_u32 Bits>
using LoadExpB16 = qs_rdna_wmma::LoadB16<Bits>;

// Loads the weights `[tile_n .. tile_n + kBN - 1, g*256 .. g*256 + 255]`, 16 per thread and pass.
template <qs_u32 Bits>
QS_FUNC QS_FORCEINLINE void load_expert_b_tile(
    qs_u32* lds_b,
    QS_GLOBAL_CONST_PTR(qs_u8) w_q_exp,
    QS_GLOBAL_CONST_PTR(qs_u8) w_ms_exp,
    qs_u32 tile_n,
    qs_u32 N,
    qs_u32 K,
    qs_u32 g,
    qs_u32 tid
) {
    qs_rdna_wmma::load_b_tile<Bits, kBN, 256u, 128u>(lds_b, w_q_exp, w_ms_exp, tile_n, N, K, g, 0u, tid);
}

// `GatherBySlotTok == true`  -> Stage 1 (`gate_up_proj`): reads `x_q[slot_tok[row0 + r]]`, writes `y_out[row0 + r, n]`.
// `GatherBySlotTok == false` -> Stage 2 (`down_proj`): reads contiguous `x_q[row0 + r]`, scales by `slot_w[row0 + r]`,
//                               writes `y_out[row0 + r, n]`.
// Each of the 4 waves computes `BM x 16` outputs (`TM` WMMA tiles).
template <qs_u32 Bits, bool GatherBySlotTok, qs_u32 BM>
QS_FUNC QS_FORCEINLINE void moe_wmma_i8_body(
    QS_GLOBAL_CONST_PTR(qs_i8) x_q,
    QS_GLOBAL_CONST_PTR(float) x_s,
    QS_GLOBAL_CONST_PTR(qs_u8) w_q,
    QS_GLOBAL_CONST_PTR(qs_u8) w_ms,
    QS_GLOBAL_CONST_PTR(float) w_s,
    QS_GLOBAL_CONST_PTR(qs_u32) tile_count,
    QS_GLOBAL_CONST_PTR(qs_u32) tiles,
    QS_GLOBAL_CONST_PTR(qs_u32) slot_tok,
    QS_GLOBAL_CONST_PTR(float) slot_w,
    QS_GLOBAL_PTR(float) y_out,
    const QsRdnaHintMoeWmmaParams& p,
    qs_u32 tgid,
    qs_u32 tid
) {
    constexpr qs_u32 TM = BM / 16u;
    constexpr qs_u32 kPassesA = BM * kSubs / 128u; // groups of 16 activations per thread
    QS_STATIC_ASSERT(BM == 16u || BM == 32u, "a wave holds 1 or 2 WMMA tiles");

    const qs_u32 n_tiles = (p.N + kBN - 1u) / kBN;
    if (n_tiles == 0u || p.K == 0u) return;

    const qs_u32 tile_idx = tgid / n_tiles;
    const qs_u32 tn = tgid - tile_idx * n_tiles;
    if (tile_idx >= tile_count[0] || tile_idx >= p.max_tiles) return;

    const qs_u32 exp_id = tiles[tile_idx * 4u + 0u];
    const qs_u32 row0 = tiles[tile_idx * 4u + 1u];
    const qs_u32 R = tiles[tile_idx * 4u + 2u]; // 1..BM
    if (R == 0u) return;

    const qs_u32 tile_n = tn * kBN;
    const qs_u32 wave = tid >> 5u;
    const qs_u32 lane = tid & 31u;
    const qs_u32 l16 = lane & 15u;
    const qs_u32 hi = lane >> 4u;
    const qs_u32 wn = wave * 16u;
    const qs_u32 gn = tile_n + wn + l16; // the output column of this thread

    QS_SHARED(qs_u32, lds_a, BM * kLdsRowU32);
    QS_SHARED(qs_u32, lds_b, kBN * kLdsRowU32);
    QS_SHARED(qs_u32, lds_src_row, BM);

    if (tid < BM) {
        if (tid < R) {
            lds_src_row[tid] = GatherBySlotTok ? slot_tok[row0 + tid] : (row0 + tid);
        } else {
            lds_src_row[tid] = 0u;
        }
    }
    QS_BARRIER_TG();

    const qs_u32 n_blk = p.K >> 8u;
    const qs_u64 exp_c_off = (qs_u64)exp_id * (qs_u64)p.N * row_bytes_codes<Bits>(p.K);
    const qs_u64 exp_m_off = (Bits == 8u) ? 0ull : ((qs_u64)exp_id * (qs_u64)p.N * row_bytes_mscales<Bits>(p.K));
    const qs_u64 exp_s_off = (qs_u64)exp_id * (qs_u64)p.N * (qs_u64)n_blk;

    QS_GLOBAL_CONST_PTR(qs_u8) w_q_exp = w_q + exp_c_off;
    QS_GLOBAL_CONST_PTR(qs_u8) w_ms_exp = (Bits == 8u) ? (QS_GLOBAL_CONST_PTR(qs_u8))0 : (w_ms + exp_m_off);
    QS_GLOBAL_CONST_PTR(float) w_s_exp = w_s + exp_s_off;

    float acc[TM][8];
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 i = 0u; i < TM * 8u; ++i) acc[i / 8u][i % 8u] = 0.0f;

    for (qs_u32 g = 0u; g < n_blk; ++g) {
        qs_v8i c[TM];
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 mt = 0u; mt < TM; ++mt) c[mt] = qs_v8i{0, 0, 0, 0, 0, 0, 0, 0};

        // Load A[BM, 256] int8 into lds_a, 16 B per thread and pass.
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 pass = 0u; pass < kPassesA; ++pass) {
            const qs_u32 group = tid + pass * 128u;
            const qs_u32 lr = group / kSubs;
            const qs_u32 sub = group % kSubs;
            const qs_u32 dst = lr * kLdsRowU32 + sub * 4u;
            if (lr < R) {
                const qs_u32 src_r = lds_src_row[lr];
                const qs_u32 k_byte = g * 256u + sub * 16u;
                const qs_u4 v = *reinterpret_cast<const qs_u4*>(
                    x_q + (qs_u64)src_r * (qs_u64)p.K + (qs_u64)k_byte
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

        load_expert_b_tile<Bits>(lds_b, w_q_exp, w_ms_exp, tile_n, p.N, p.K, g, tid);
        QS_BARRIER_TG();

        for (qs_u32 k64 = 0u; k64 < 4u; ++k64) {
#if defined(__clang__)
#pragma clang loop unroll_count(2)
#endif
            for (qs_u32 ks = 0u; ks < 4u; ++ks) {
                const qs_u32 k0 = k64 * 16u + ks * 4u;
                if (TM == 2u && 16u < R) {
                    qs_rdna_wmma::wmma_2x1_k16<256u>(lds_a, lds_b, 0u, wn, k0, lane, c[0], c[1]);
                } else {
                    c[0] = wmma_step_16x16x16(lds_a, lds_b, 0u, wn, k0, lane, c[0]);
                }
            }
        }
        QS_BARRIER_TG();

        // Expert scales layout: `[E, N, K/256]` (row-major per expert, verified from live HF headers).
        const float ws = (gn < p.N) ? w_s_exp[(qs_u64)gn * (qs_u64)n_blk + (qs_u64)g] : 0.0f;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 i = 0u; i < TM * 8u; ++i) {
            const qs_u32 mt = i / 8u;
            const qs_u32 e = i % 8u;
            const qs_u32 lr = mt * 16u + wmma_row_of(hi, e);
            const float xs = (lr < R) ? x_s[(qs_u64)lds_src_row[lr] * (qs_u64)n_blk + (qs_u64)g] : 0.0f;
            const float pg = xs * ws;
            acc[mt][e] = qs_fma((float)c[mt][e], pg, acc[mt][e]);
        }
    }

#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 i = 0u; i < TM * 8u; ++i) {
        const qs_u32 mt = i / 8u;
        const qs_u32 e = i % 8u;
        const qs_u32 lr = mt * 16u + wmma_row_of(hi, e);
        if (gn < p.N && lr < R) {
            const qs_u32 slot = row0 + lr;
            float val = acc[mt][e];
            if (!GatherBySlotTok) {
                val = val * slot_w[slot];
            }
            y_out[(qs_u64)slot * (qs_u64)p.N + (qs_u64)gn] = val;
        }
    }
}

// Large-chunk (`BM = 64, BN = 128`, 256 threads = 8 waves of `32 x 32` = 2x2 WMMA tiles/wave):
//   - For `Bits == 4 || Bits == 8` (power-of-two row bytes 1024B/2048B on K=2048): `BK = 256`
//     reads full 256-column blocks contiguously (destroys Halo 64B half-block bank cliff!).
//   - For `Bits == 2, 3, 5, 6` (non-power-of-two row bytes): `BK = 128` (`25.0 KiB` LDS -> 2 WGs/CU!).
//   - Both use shared-fragment `wmma_2x2_k16<BK>` (2x higher WMMA/LDS ratio!).
template <qs_u32 Bits, bool GatherBySlotTok>
QS_FUNC QS_FORCEINLINE void moe_wmma_t64_n128_body(
    QS_GLOBAL_CONST_PTR(qs_i8) x_q,
    QS_GLOBAL_CONST_PTR(float) x_s,
    QS_GLOBAL_CONST_PTR(qs_u8) w_q,
    QS_GLOBAL_CONST_PTR(qs_u8) w_ms,
    QS_GLOBAL_CONST_PTR(float) w_s,
    QS_GLOBAL_CONST_PTR(qs_u32) tile_count,
    QS_GLOBAL_CONST_PTR(qs_u32) tiles,
    QS_GLOBAL_CONST_PTR(qs_u32) slot_tok,
    QS_GLOBAL_CONST_PTR(float) slot_w,
    QS_GLOBAL_PTR(float) y_out,
    const QsRdnaHintMoeWmmaParams& p,
    qs_u32 tgid,
    qs_u32 tid
) {
    constexpr qs_u32 BM = 64u;
    constexpr qs_u32 BN = 128u;
    constexpr qs_u32 BK = 128u; // 25.0 KiB total LDS -> 2 WGs/CU (16 waves/CU) across all HINT2-8 widths!
    constexpr qs_u32 kParts = 256u / BK;
    constexpr qs_u32 kSubs = BK / 16u;
    constexpr qs_u32 kRowsPerPass = 256u / kSubs;
    constexpr qs_u32 kPassesA = BM / kRowsPerPass;
    constexpr qs_u32 kPassesB = BN / kRowsPerPass;
    constexpr qs_u32 kLdsStride = qs_rdna_wmma::LdsRow<BK>::kU32;

    const qs_u32 n_tiles = (p.N + BN - 1u) / BN;
    if (n_tiles == 0u || p.K == 0u) return;

    const qs_u32 tile_idx = tgid / n_tiles;
    const qs_u32 tn = tgid - tile_idx * n_tiles;
    if (tile_idx >= tile_count[0] || tile_idx >= p.max_tiles) return;

    const qs_u32 exp_id = tiles[tile_idx * 4u + 0u];
    const qs_u32 row0 = tiles[tile_idx * 4u + 1u];
    const qs_u32 R = tiles[tile_idx * 4u + 2u]; // 1..64
    if (R == 0u) return;

    const qs_u32 tile_n = tn * BN;
    const qs_u32 wave = tid >> 5u; // 0..7 (2 M-waves x 4 N-waves)
    const qs_u32 lane = tid & 31u;
    const qs_u32 l16 = lane & 15u;
    const qs_u32 hi = lane >> 4u;
    const qs_u32 wm = (wave >> 2u) * 32u;  // 0 or 32
    const qs_u32 wn = (wave & 3u) * 32u;   // 0, 32, 64, 96
    const qs_u32 gn0 = tile_n + wn + l16;
    const qs_u32 gn1 = tile_n + wn + 16u + l16;
    const bool wave_live = (wm < R);

    QS_SHARED(qs_u32, lds_a, BM * kLdsStride);
    QS_SHARED(qs_u32, lds_b, BN * kLdsStride);
    QS_SHARED(qs_u32, lds_src_row, BM);

    if (tid < BM) {
        lds_src_row[tid] = (tid < R) ? (GatherBySlotTok ? slot_tok[row0 + tid] : (row0 + tid)) : 0u;
    }
    QS_BARRIER_TG();

    const qs_u32 n_blk = p.K >> 8u;
    const qs_u64 c_stride = row_bytes_codes<Bits>(p.K);
    const qs_u64 m_stride = row_bytes_mscales<Bits>(p.K);
    const qs_u64 exp_c_off = (qs_u64)exp_id * (qs_u64)p.N * c_stride;
    const qs_u64 exp_m_off = (Bits == 8u) ? 0ull : ((qs_u64)exp_id * (qs_u64)p.N * m_stride);
    const qs_u64 exp_s_off = (qs_u64)exp_id * (qs_u64)p.N * (qs_u64)n_blk;

    QS_GLOBAL_CONST_PTR(qs_u8) w_q_exp = w_q + exp_c_off;
    QS_GLOBAL_CONST_PTR(qs_u8) w_ms_exp = (Bits == 8u) ? (QS_GLOBAL_CONST_PTR(qs_u8))0 : (w_ms + exp_m_off);
    QS_GLOBAL_CONST_PTR(float) w_s_exp = w_s + exp_s_off;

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

    const qs_u32 sub_base = tid & (kSubs - 1u);
    const qs_u32 r0 = tid / kSubs;

    for (qs_u32 g = 0u; g < n_blk; ++g) {
        qs_v8i c00 = {0, 0, 0, 0, 0, 0, 0, 0};
        qs_v8i c01 = {0, 0, 0, 0, 0, 0, 0, 0};
        qs_v8i c10 = {0, 0, 0, 0, 0, 0, 0, 0};
        qs_v8i c11 = {0, 0, 0, 0, 0, 0, 0, 0};

        for (qs_u32 part = 0u; part < kParts; ++part) {
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
            for (qs_u32 pass = 0u; pass < kPassesA; ++pass) {
                const qs_u32 lr = r0 + pass * kRowsPerPass;
                const qs_u32 sub = sub_base;
                const qs_u32 dst = lr * kLdsStride + sub * 4u;
                if (lr < R) {
                    const qs_u32 src_r = lds_src_row[lr];
                    const qs_u4 v = *reinterpret_cast<const qs_u4*>(
                        x_q + (qs_u64)src_r * (qs_u64)p.K + (qs_u64)(g * 256u + part * BK + sub * 16u)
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
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
            for (qs_u32 pass = 0u; pass < kPassesB; ++pass) {
                const qs_u32 lr = r0 + pass * kRowsPerPass;
                const qs_u32 gn = tile_n + lr;
                const qs_u32 sub = sub_base;
                const qs_u32 dst = lr * kLdsStride + sub * 4u;
                if (gn < p.N) {
                    LoadExpB16<Bits>::run(lds_b, dst, w_q_exp, w_ms_exp, gn, c_stride, m_stride, g, part * kSubs + sub);
                } else {
                    lds_b[dst + 0u] = 0u;
                    lds_b[dst + 1u] = 0u;
                    lds_b[dst + 2u] = 0u;
                    lds_b[dst + 3u] = 0u;
                }
            }
            QS_BARRIER_TG();

            if (wave_live) {
                for (qs_u32 k64 = 0u; k64 < BK / 64u; ++k64) {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
                    for (qs_u32 ks = 0u; ks < 4u; ++ks) {
                        const qs_u32 k0 = k64 * 16u + ks * 4u;
                        qs_rdna_wmma::wmma_2x2_k16<BK>(lds_a, lds_b, wm, wn, k0, k0, lane, c00, c01, c10, c11);
                    }
                }
            }
            QS_BARRIER_TG();
        }

        if (wave_live) {
            const float ws0 = (gn0 < p.N) ? w_s_exp[(qs_u64)gn0 * (qs_u64)n_blk + (qs_u64)g] : 0.0f;
            const float ws1 = (gn1 < p.N) ? w_s_exp[(qs_u64)gn1 * (qs_u64)n_blk + (qs_u64)g] : 0.0f;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
            for (qs_u32 e = 0u; e < 8u; ++e) {
                const qs_u32 r_off = wmma_row_of(hi, e);
                const qs_u32 lr0 = wm + r_off;
                const qs_u32 lr1 = wm + 16u + r_off;
                const float xs0 = (lr0 < R) ? x_s[(qs_u64)lds_src_row[lr0] * (qs_u64)n_blk + (qs_u64)g] : 0.0f;
                const float xs1 = (lr1 < R) ? x_s[(qs_u64)lds_src_row[lr1] * (qs_u64)n_blk + (qs_u64)g] : 0.0f;
                acc00[e] = qs_fma((float)c00[e], xs0 * ws0, acc00[e]);
                acc01[e] = qs_fma((float)c01[e], xs0 * ws1, acc01[e]);
                acc10[e] = qs_fma((float)c10[e], xs1 * ws0, acc10[e]);
                acc11[e] = qs_fma((float)c11[e], xs1 * ws1, acc11[e]);
            }
        }
    }

    if (wave_live) {
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 e = 0u; e < 8u; ++e) {
            const qs_u32 r_off = wmma_row_of(hi, e);
            const qs_u32 lr0 = wm + r_off;
            const qs_u32 lr1 = wm + 16u + r_off;
            if (lr0 < R) {
                const qs_u32 slot0 = row0 + lr0;
                const float rw0 = GatherBySlotTok ? 1.0f : slot_w[slot0];
                if (gn0 < p.N) y_out[(qs_u64)slot0 * (qs_u64)p.N + (qs_u64)gn0] = acc00[e] * rw0;
                if (gn1 < p.N) y_out[(qs_u64)slot0 * (qs_u64)p.N + (qs_u64)gn1] = acc01[e] * rw0;
            }
            if (lr1 < R) {
                const qs_u32 slot1 = row0 + lr1;
                const float rw1 = GatherBySlotTok ? 1.0f : slot_w[slot1];
                if (gn0 < p.N) y_out[(qs_u64)slot1 * (qs_u64)p.N + (qs_u64)gn0] = acc10[e] * rw1;
                if (gn1 < p.N) y_out[(qs_u64)slot1 * (qs_u64)p.N + (qs_u64)gn1] = acc11[e] * rw1;
            }
        }
    }
}

} // namespace qs_rdna_moe_wmma

// Turns `{ off, cnt }` per expert into the worklist, in ascending expert and row order.
// One workgroup of 256 threads, one thread per expert.
QS_KERNEL qs_rdna_hint_moe_tiles(
    QS_BUF_IN(qs_u32, einfo, 0),
    QS_BUF_OUT(qs_u32, tile_count, 1),
    QS_BUF_OUT(qs_u32, tiles, 2),
    QS_PARAM(QsRdnaHintMoeTilesParams, p, 3)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 e = QS_THREAD_IDX_FLAT();
    const qs_u32 off = (e < p.n_experts) ? einfo[e * 2u + 0u] : 0u;
    const qs_u32 cnt = (e < p.n_experts) ? einfo[e * 2u + 1u] : 0u;
    const qs_u32 n = (cnt + p.bm - 1u) / p.bm;

    // First tile of each expert: the sum over whole blocks of 16 experts, then within the block.
    QS_SHARED(qs_u32, lds_n, 256u);
    QS_SHARED(qs_u32, lds_block, 16u);
    lds_n[e] = n;
    QS_BARRIER_TG();
    if (e < 16u) {
        qs_u32 sum = 0u;
        for (qs_u32 i = 0u; i < 16u; ++i) sum += lds_n[e * 16u + i];
        lds_block[e] = sum;
    }
    QS_BARRIER_TG();
    qs_u32 first = 0u;
    for (qs_u32 b = 0u; b < (e >> 4u); ++b) first += lds_block[b];
    for (qs_u32 i = e & ~15u; i < e; ++i) first += lds_n[i];

    for (qs_u32 i = 0u; i < n && first + i < p.max_tiles; ++i) {
        const qs_u32 done = i * p.bm;
        const qs_u32 left = cnt - done;
        tiles[(first + i) * 4u + 0u] = e;
        tiles[(first + i) * 4u + 1u] = off + done;
        tiles[(first + i) * 4u + 2u] = (left < p.bm) ? left : p.bm;
        tiles[(first + i) * 4u + 3u] = 0u;
    }
    if (e == 255u) tile_count[0] = first + n;
}

// Deterministic MoE grouping for ANY `C >= 1` (e.g., 1024/2048/4096/8192) on both gfx1151 & gfx1201:
// 1 WG of 256 threads (1 thread per expert), scans `topk_ids` in 256-token LDS stripes (zero atomics,
// strict ascending token order per expert). Writes `einfo[256*2]`, `slot_tok`, `slot_w`, `tok_slot`.
struct QsRdnaHintMoeGroupAnyParams {
    qs_u32 C;
    qs_u32 K;
    qs_u32 E;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsRdnaHintMoeGroupAnyParams) == 16, "");

QS_KERNEL qs_rdna_hint_moe_group_any(
    QS_BUF_IN(qs_u32, topk_ids, 0),
    QS_BUF_IN(float, topk_w, 1),
    QS_BUF_OUT(qs_u32, einfo, 2),
    QS_BUF_OUT(qs_u32, slot_tok, 3),
    QS_BUF_OUT(float, slot_w, 4),
    QS_BUF_OUT(qs_u32, tok_slot, 5),
    QS_PARAM(QsRdnaHintMoeGroupAnyParams, p, 6)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 e = QS_THREAD_IDX_FLAT();
    if (QS_TG1_IDX() != 0u || p.C == 0u || p.K == 0u || p.K > 8u || p.E == 0u || p.E > 256u) return;

    // 256 tokens * 8 experts = 2048 u32 = 8 KiB LDS stripe.
    QS_SHARED(qs_u32, s_ids, 2048u);
    QS_SHARED(qs_u32, s_cnt, 256u);
    QS_SHARED(qs_u32, s_blk, 16u);

    // Pass 1: count matches per expert across 256-token stripes.
    qs_u32 cnt = 0u;
    for (qs_u32 t0 = 0u; t0 < p.C; t0 += 256u) {
        const qs_u32 nt = ((p.C - t0) < 256u) ? (p.C - t0) : 256u;
        const qs_u32 elems = nt * p.K;
        const qs_u32 base = t0 * p.K;
        for (qs_u32 i = e; i < elems; i += 256u) s_ids[i] = topk_ids[base + i];
        QS_BARRIER_TG();
        if (e < p.E) {
            for (qs_u32 i = 0u; i < elems; ++i) {
                if (s_ids[i] == e) ++cnt;
            }
        }
        QS_BARRIER_TG();
    }

    // Prefix sum across 256 experts (16-expert block scan, zero bank conflicts).
    s_cnt[e] = (e < p.E) ? cnt : 0u;
    QS_BARRIER_TG();
    if (e < 16u) {
        qs_u32 sum = 0u;
        for (qs_u32 i = 0u; i < 16u; ++i) sum += s_cnt[e * 16u + i];
        s_blk[e] = sum;
    }
    QS_BARRIER_TG();
    qs_u32 off = 0u;
    for (qs_u32 b = 0u; b < (e >> 4u); ++b) off += s_blk[b];
    for (qs_u32 i = e & ~15u; i < e; ++i) off += s_cnt[i];
    if (e < p.E) {
        einfo[e * 2u + 0u] = off;
        einfo[e * 2u + 1u] = cnt;
    }

    // Pass 2: scatter in strictly ascending token order per expert.
    qs_u32 cursor = off;
    for (qs_u32 t0 = 0u; t0 < p.C; t0 += 256u) {
        const qs_u32 nt = ((p.C - t0) < 256u) ? (p.C - t0) : 256u;
        const qs_u32 elems = nt * p.K;
        const qs_u32 base = t0 * p.K;
        for (qs_u32 i = e; i < elems; i += 256u) s_ids[i] = topk_ids[base + i];
        QS_BARRIER_TG();
        if (e < p.E && cnt > 0u) {
            for (qs_u32 i = 0u; i < elems; ++i) {
                if (s_ids[i] == e) {
                    const qs_u32 idx = base + i;
                    const qs_u32 tok = idx / p.K;
                    const qs_u32 slot = cursor++;
                    tok_slot[idx] = slot;
                    slot_tok[slot] = tok;
                    slot_w[slot] = topk_w[idx];
                }
            }
        }
        QS_BARRIER_TG();
    }
}

#define QS_DEFINE_MOE_WMMA_KERNELS(BITS, SUFFIX, BM) \
QS_KERNEL qs_rdna_hint_moe_gu_wmma_b##BITS##SUFFIX( \
    QS_BUF_IN(qs_i8, x_q, 0), \
    QS_BUF_IN(float, x_s, 1), \
    QS_BUF_IN(qs_u8, w_q, 2), \
    QS_BUF_IN(qs_u8, w_ms, 3), \
    QS_BUF_IN(float, w_s, 4), \
    QS_BUF_IN(qs_u32, tile_count, 5), \
    QS_BUF_IN(qs_u32, tiles, 6), \
    QS_BUF_IN(qs_u32, slot_tok, 7), \
    QS_BUF_OUT(float, y_out, 8), \
    QS_PARAM(QsRdnaHintMoeWmmaParams, p, 9) \
    QS_METAL_TG1_TID_ATTRS \
) { \
    qs_rdna_moe_wmma::moe_wmma_i8_body<BITS##u, true, BM##u>(x_q, x_s, w_q, w_ms, w_s, tile_count, tiles, slot_tok, (QS_GLOBAL_CONST_PTR(float))0, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
} \
QS_KERNEL qs_rdna_hint_moe_dn_wmma_b##BITS##SUFFIX( \
    QS_BUF_IN(qs_i8, x_q, 0), \
    QS_BUF_IN(float, x_s, 1), \
    QS_BUF_IN(qs_u8, w_q, 2), \
    QS_BUF_IN(qs_u8, w_ms, 3), \
    QS_BUF_IN(float, w_s, 4), \
    QS_BUF_IN(qs_u32, tile_count, 5), \
    QS_BUF_IN(qs_u32, tiles, 6), \
    QS_BUF_IN(float, slot_w, 7), \
    QS_BUF_OUT(float, y_out, 8), \
    QS_PARAM(QsRdnaHintMoeWmmaParams, p, 9) \
    QS_METAL_TG1_TID_ATTRS \
) { \
    qs_rdna_moe_wmma::moe_wmma_i8_body<BITS##u, false, BM##u>(x_q, x_s, w_q, w_ms, w_s, tile_count, tiles, (QS_GLOBAL_CONST_PTR(qs_u32))0, slot_w, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
}

QS_DEFINE_MOE_WMMA_KERNELS(2, _i8_k256, 16)
QS_DEFINE_MOE_WMMA_KERNELS(3, _i8_k256, 16)
QS_DEFINE_MOE_WMMA_KERNELS(4, _i8_k256, 16)
QS_DEFINE_MOE_WMMA_KERNELS(5, _i8_k256, 16)
QS_DEFINE_MOE_WMMA_KERNELS(6, _i8_k256, 16)
QS_DEFINE_MOE_WMMA_KERNELS(8, _i8_k256, 16)
QS_DEFINE_MOE_WMMA_KERNELS(2, _i8_t32_k256, 32)
QS_DEFINE_MOE_WMMA_KERNELS(3, _i8_t32_k256, 32)
QS_DEFINE_MOE_WMMA_KERNELS(4, _i8_t32_k256, 32)
QS_DEFINE_MOE_WMMA_KERNELS(5, _i8_t32_k256, 32)
QS_DEFINE_MOE_WMMA_KERNELS(6, _i8_t32_k256, 32)
QS_DEFINE_MOE_WMMA_KERNELS(8, _i8_t32_k256, 32)
#undef QS_DEFINE_MOE_WMMA_KERNELS

#define QS_DEFINE_MOE_WMMA_T64_N128(BITS) \
QS_KERNEL qs_rdna_hint_moe_gu_wmma_b##BITS##_i8_t64_n128_k256( \
    QS_BUF_IN(qs_i8, x_q, 0), \
    QS_BUF_IN(float, x_s, 1), \
    QS_BUF_IN(qs_u8, w_q, 2), \
    QS_BUF_IN(qs_u8, w_ms, 3), \
    QS_BUF_IN(float, w_s, 4), \
    QS_BUF_IN(qs_u32, tile_count, 5), \
    QS_BUF_IN(qs_u32, tiles, 6), \
    QS_BUF_IN(qs_u32, slot_tok, 7), \
    QS_BUF_OUT(float, y_out, 8), \
    QS_PARAM(QsRdnaHintMoeWmmaParams, p, 9) \
    QS_METAL_TG1_TID_ATTRS \
) { \
    qs_rdna_moe_wmma::moe_wmma_t64_n128_body<BITS##u, true>(x_q, x_s, w_q, w_ms, w_s, tile_count, tiles, slot_tok, (QS_GLOBAL_CONST_PTR(float))0, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
} \
QS_KERNEL qs_rdna_hint_moe_dn_wmma_b##BITS##_i8_t64_n128_k256( \
    QS_BUF_IN(qs_i8, x_q, 0), \
    QS_BUF_IN(float, x_s, 1), \
    QS_BUF_IN(qs_u8, w_q, 2), \
    QS_BUF_IN(qs_u8, w_ms, 3), \
    QS_BUF_IN(float, w_s, 4), \
    QS_BUF_IN(qs_u32, tile_count, 5), \
    QS_BUF_IN(qs_u32, tiles, 6), \
    QS_BUF_IN(float, slot_w, 7), \
    QS_BUF_OUT(float, y_out, 8), \
    QS_PARAM(QsRdnaHintMoeWmmaParams, p, 9) \
    QS_METAL_TG1_TID_ATTRS \
) { \
    qs_rdna_moe_wmma::moe_wmma_t64_n128_body<BITS##u, false>(x_q, x_s, w_q, w_ms, w_s, tile_count, tiles, (QS_GLOBAL_CONST_PTR(qs_u32))0, slot_w, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
}

QS_DEFINE_MOE_WMMA_T64_N128(2)
QS_DEFINE_MOE_WMMA_T64_N128(3)
QS_DEFINE_MOE_WMMA_T64_N128(4)
QS_DEFINE_MOE_WMMA_T64_N128(5)
QS_DEFINE_MOE_WMMA_T64_N128(6)
QS_DEFINE_MOE_WMMA_T64_N128(8)
#undef QS_DEFINE_MOE_WMMA_T64_N128

#endif // QS_RDNA_WMMA_I8
