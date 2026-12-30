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
// Tile geometry (4 waves = 128 threads):
//   - `*_i8_k256`:     `BM = 16, BN = 64, BK = 256`, one `16x16` WMMA tile per wave, 20.4 KiB LDS; each
//     load phase reads whole 256-weight blocks. 1.5x to 3.5x faster than `BK = 64` up to 16 rows.
//   - `*_i8_t32`:      `BM = 32, BN = 128, BK = 64`, 2x2 WMMA tiles per wave, 10.9 KiB LDS; reads the
//     weights of an expert half as often when it has more than 16 rows.
//   - `*_i8_t32_k256`: `BM = 32, BN = 64, BK = 256`, 2x1 WMMA tiles per wave, 24.5 KiB LDS; both.
// Launch geometry: `tg_x = 128`, `grid_x = max_tiles * ceil(N / BN)` (exits when `tile_idx >= tile_count[0]`).
//
// AMDGPU compile requirement: `-fdenormal-fp-math=ieee` (`float_denorm_mode_16_64 == 3`).

#include "qs_kernel.h"
#include "qs_hint_v2_decode.qkh.hpp"

struct QsRdnaHintMoeWmmaParams {
    qs_u32 N;
    qs_u32 K;
    qs_u32 max_tiles;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsRdnaHintMoeWmmaParams) == 16, "");

struct QsRdnaHintMoeTilesParams {
    qs_u32 n_experts; // 1..256
    qs_u32 bm;        // rows per tile of the GEMM kernel: 16 or 32
    qs_u32 max_tiles; // room in `tiles`; n_experts + n_slots / bm always suffices
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsRdnaHintMoeTilesParams) == 16, "");

#if defined(__HIP__) && defined(__AMDGCN__)

namespace qs_rdna_moe_wmma {

typedef int qs_v2i __attribute__((ext_vector_type(2)));
typedef int qs_v4i __attribute__((ext_vector_type(4)));
typedef int qs_v8i __attribute__((ext_vector_type(8)));

// LDS words per tile row of `BK` int8 values. The extra word keeps the rows off the same LDS bank.
template <qs_u32 BK>
struct LdsRow {
    static constexpr qs_u32 kU32 = BK / 4u + 1u;
};

template <qs_u32 BK>
QS_FUNC QS_FORCEINLINE qs_v8i wmma_step_16x16x16(
    const qs_u32* lds_a,
    const qs_u32* lds_b,
    qs_u32 m0,
    qs_u32 n0,
    qs_u32 k0_u32,
    qs_u32 lane,
    qs_v8i acc
) {
    constexpr qs_u32 kLdsRowU32 = LdsRow<BK>::kU32;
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
struct LoadExpB16 {
    static QS_DEVICE QS_FORCEINLINE void run(
        qs_u32* lds_b,
        qs_u32 dst,
        QS_GLOBAL_CONST_PTR(qs_u8) w_q_exp,
        QS_GLOBAL_CONST_PTR(qs_u8) w_ms_exp,
        qs_u32 gn,
        qs_u64 c_stride,
        qs_u64 m_stride,
        qs_u32 g,
        qs_u32 sub_in_256
    ) {
        const qs_u64 c_off = (qs_u64)gn * c_stride + (qs_u64)g * (qs_u64)(Bits * 32u);
        const qs_u64 m_off = (qs_u64)gn * m_stride + (qs_u64)g * (qs_u64)((Bits == 2u) ? 20u : 16u);
        qs_u32 p4[4];
        qs_hint_v2::unpack16_i8<Bits>(w_q_exp + c_off, w_ms_exp + m_off, sub_in_256, p4);
        lds_b[dst + 0u] = p4[0];
        lds_b[dst + 1u] = p4[1];
        lds_b[dst + 2u] = p4[2];
        lds_b[dst + 3u] = p4[3];
    }
};

template <>
struct LoadExpB16<8u> {
    static QS_DEVICE QS_FORCEINLINE void run(
        qs_u32* lds_b,
        qs_u32 dst,
        QS_GLOBAL_CONST_PTR(qs_u8) w_q_exp,
        QS_GLOBAL_CONST_PTR(qs_u8) w_ms_exp,
        qs_u32 gn,
        qs_u64 c_stride,
        qs_u64 m_stride,
        qs_u32 g,
        qs_u32 sub_in_256
    ) {
        (void)w_ms_exp;
        (void)m_stride;
        QS_GLOBAL_CONST_PTR(qs_u32) src = (QS_GLOBAL_CONST_PTR(qs_u32))(
            w_q_exp + (qs_u64)gn * c_stride + (qs_u64)g * 256ull + (qs_u64)sub_in_256 * 16ull
        );
        lds_b[dst + 0u] = src[0];
        lds_b[dst + 1u] = src[1];
        lds_b[dst + 2u] = src[2];
        lds_b[dst + 3u] = src[3];
    }
};

// Loads the weights `[tile_n .. tile_n + BN - 1, g*256 + part*BK .. +BK-1]`, 16 per thread and pass.
template <qs_u32 Bits, qs_u32 BN, qs_u32 BK>
QS_FUNC QS_FORCEINLINE void load_expert_b_tile(
    qs_u32* lds_b,
    QS_GLOBAL_CONST_PTR(qs_u8) w_q_exp,
    QS_GLOBAL_CONST_PTR(qs_u8) w_ms_exp,
    qs_u32 tile_n,
    qs_u32 N,
    qs_u32 K,
    qs_u32 g,
    qs_u32 part,
    qs_u32 tid
) {
    constexpr qs_u32 kSubs = BK / 16u;         // groups of 16 weights per row
    constexpr qs_u32 kRowsPerPass = 128u / kSubs;
    const qs_u64 c_stride = row_bytes_codes<Bits>(K);
    const qs_u64 m_stride = row_bytes_mscales<Bits>(K);
    const qs_u32 sub = tid % kSubs;
    const qs_u32 sub_in_256 = part * kSubs + sub;
    const qs_u32 r0 = tid / kSubs;

#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 pass = 0u; pass < BN / kRowsPerPass; ++pass) {
        const qs_u32 lr = r0 + pass * kRowsPerPass;
        const qs_u32 gn = tile_n + lr;
        const qs_u32 dst = lr * LdsRow<BK>::kU32 + sub * 4u;
        if (gn < N) {
            LoadExpB16<Bits>::run(lds_b, dst, w_q_exp, w_ms_exp, gn, c_stride, m_stride, g, sub_in_256);
        } else {
            lds_b[dst + 0u] = 0u;
            lds_b[dst + 1u] = 0u;
            lds_b[dst + 2u] = 0u;
            lds_b[dst + 3u] = 0u;
        }
    }
}

// `GatherBySlotTok == true`  -> Stage 1 (`gate_up_proj`): reads `x_q[slot_tok[row0 + r]]`, writes `y_out[row0 + r, n]`.
// `GatherBySlotTok == false` -> Stage 2 (`down_proj`): reads contiguous `x_q[row0 + r]`, scales by `slot_w[row0 + r]`,
//                               writes `y_out[row0 + r, n]`.
// Each of the 4 waves computes `BM x BN/4` outputs (`TM x TN` WMMA tiles).
// `BK` columns are loaded between two barriers: 64, or a whole block of 256.
template <qs_u32 Bits, bool GatherBySlotTok, qs_u32 BM, qs_u32 BN, qs_u32 BK>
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
    constexpr qs_u32 TN = BN / 64u;
    constexpr qs_u32 kLdsRowU32 = LdsRow<BK>::kU32;
    constexpr qs_u32 kSubs = BK / 16u;             // groups of 16 columns per row
    constexpr qs_u32 kGroupsA = BM * kSubs;        // groups of 16 activations per tile
    constexpr qs_u32 kPassesA = (kGroupsA + 127u) / 128u;
    QS_STATIC_ASSERT(BM == 16u || BM == 32u, "a wave holds 1 or 2 WMMA tiles of rows");
    QS_STATIC_ASSERT(BN == 64u || BN == 128u, "a wave holds 1 or 2 WMMA tiles of columns");
    QS_STATIC_ASSERT(BK == 64u || BK == 256u, "a block of 256 columns is loaded in 4 parts or whole");

    const qs_u32 n_tiles = (p.N + BN - 1u) / BN;
    if (n_tiles == 0u || p.K == 0u) return;

    const qs_u32 tile_idx = tgid / n_tiles;
    const qs_u32 tn = tgid - tile_idx * n_tiles;
    if (tile_idx >= tile_count[0] || tile_idx >= p.max_tiles) return;

    const qs_u32 exp_id = tiles[tile_idx * 4u + 0u];
    const qs_u32 row0 = tiles[tile_idx * 4u + 1u];
    const qs_u32 R = tiles[tile_idx * 4u + 2u]; // 1..BM
    if (R == 0u) return;

    const qs_u32 tile_n = tn * BN;
    const qs_u32 wave = tid >> 5u;
    const qs_u32 lane = tid & 31u;
    const qs_u32 l16 = lane & 15u;
    const qs_u32 hi = lane >> 4u;
    const qs_u32 wn = wave * (BN / 4u);

    QS_SHARED(qs_u32, lds_a, BM * kLdsRowU32);
    QS_SHARED(qs_u32, lds_b, BN * kLdsRowU32);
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

    float acc[TM][TN][8];
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 i = 0u; i < TM * TN * 8u; ++i) acc[i / (TN * 8u)][(i / 8u) % TN][i % 8u] = 0.0f;

    for (qs_u32 g = 0u; g < n_blk; ++g) {
        qs_v8i c[TM][TN];
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 i = 0u; i < TM * TN; ++i) c[i / TN][i % TN] = qs_v8i{0, 0, 0, 0, 0, 0, 0, 0};

        for (qs_u32 part = 0u; part < 256u / BK; ++part) {
            // Load A[BM, BK] int8 into lds_a, 16 B per thread and pass.
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
            for (qs_u32 pass = 0u; pass < kPassesA; ++pass) {
                const qs_u32 group = tid + pass * 128u;
                if (group >= kGroupsA) continue;
                const qs_u32 lr = group / kSubs;
                const qs_u32 sub = group % kSubs;
                const qs_u32 dst = lr * kLdsRowU32 + sub * 4u;
                if (lr < R) {
                    const qs_u32 src_r = lds_src_row[lr];
                    const qs_u32 k_byte = g * 256u + part * BK + sub * 16u;
                    QS_GLOBAL_CONST_PTR(qs_u32) src = (QS_GLOBAL_CONST_PTR(qs_u32))(
                        x_q + (qs_u64)src_r * (qs_u64)p.K + (qs_u64)k_byte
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

            load_expert_b_tile<Bits, BN, BK>(lds_b, w_q_exp, w_ms_exp, tile_n, p.N, p.K, g, part, tid);
            QS_BARRIER_TG();

            // Only 64 columns are unrolled, so that the operands of a whole block do not fill the registers.
            for (qs_u32 k64 = 0u; k64 < BK / 64u; ++k64) {
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
                for (qs_u32 mt = 0u; mt < TM; ++mt) {
                    if (mt * 16u >= R) continue;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
                    for (qs_u32 i = 0u; i < 4u * TN; ++i) {
                        const qs_u32 nt = i % TN;
                        const qs_u32 k0_u32 = k64 * 16u + (i / TN) * 4u;
                        c[mt][nt] = wmma_step_16x16x16<BK>(lds_a, lds_b, mt * 16u, wn + nt * 16u, k0_u32, lane, c[mt][nt]);
                    }
                }
            }
            QS_BARRIER_TG();
        }

        // Expert scales layout: `[E, N, K/256]` (row-major per expert, verified from live HF headers).
        float ws[TN];
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 nt = 0u; nt < TN; ++nt) {
            const qs_u32 gn = tile_n + wn + nt * 16u + l16;
            ws[nt] = (gn < p.N) ? w_s_exp[(qs_u64)gn * (qs_u64)n_blk + (qs_u64)g] : 0.0f;
        }
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 i = 0u; i < TM * 8u; ++i) {
            const qs_u32 mt = i / 8u;
            const qs_u32 e = i % 8u;
            const qs_u32 lr = mt * 16u + wmma_row_of(hi, e);
            const float xs = (lr < R) ? x_s[(qs_u64)lds_src_row[lr] * (qs_u64)n_blk + (qs_u64)g] : 0.0f;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
            for (qs_u32 nt = 0u; nt < TN; ++nt) {
                const float pg = xs * ws[nt];
                acc[mt][nt][e] = qs_fma((float)c[mt][nt][e], pg, acc[mt][nt][e]);
            }
        }
    }

#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 i = 0u; i < TM * TN * 8u; ++i) {
        const qs_u32 mt = i / (TN * 8u);
        const qs_u32 nt = (i / 8u) % TN;
        const qs_u32 e = i % 8u;
        const qs_u32 gn = tile_n + wn + nt * 16u + l16;
        const qs_u32 lr = mt * 16u + wmma_row_of(hi, e);
        if (gn < p.N && lr < R) {
            const qs_u32 slot = row0 + lr;
            float val = acc[mt][nt][e];
            if (!GatherBySlotTok) {
                val = val * slot_w[slot];
            }
            y_out[(qs_u64)slot * (qs_u64)p.N + (qs_u64)gn] = val;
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

#define QS_DEFINE_MOE_WMMA_KERNELS(BITS, SUFFIX, BM, BN, BK) \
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
    qs_rdna_moe_wmma::moe_wmma_i8_body<BITS##u, true, BM##u, BN##u, BK##u>(x_q, x_s, w_q, w_ms, w_s, tile_count, tiles, slot_tok, (QS_GLOBAL_CONST_PTR(float))0, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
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
    qs_rdna_moe_wmma::moe_wmma_i8_body<BITS##u, false, BM##u, BN##u, BK##u>(x_q, x_s, w_q, w_ms, w_s, tile_count, tiles, (QS_GLOBAL_CONST_PTR(qs_u32))0, slot_w, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
}

QS_DEFINE_MOE_WMMA_KERNELS(2, _i8_k256, 16, 64, 256)
QS_DEFINE_MOE_WMMA_KERNELS(3, _i8_k256, 16, 64, 256)
QS_DEFINE_MOE_WMMA_KERNELS(4, _i8_k256, 16, 64, 256)
QS_DEFINE_MOE_WMMA_KERNELS(5, _i8_k256, 16, 64, 256)
QS_DEFINE_MOE_WMMA_KERNELS(6, _i8_k256, 16, 64, 256)
QS_DEFINE_MOE_WMMA_KERNELS(8, _i8_k256, 16, 64, 256)
QS_DEFINE_MOE_WMMA_KERNELS(2, _i8_t32, 32, 128, 64)
QS_DEFINE_MOE_WMMA_KERNELS(3, _i8_t32, 32, 128, 64)
QS_DEFINE_MOE_WMMA_KERNELS(4, _i8_t32, 32, 128, 64)
QS_DEFINE_MOE_WMMA_KERNELS(5, _i8_t32, 32, 128, 64)
QS_DEFINE_MOE_WMMA_KERNELS(6, _i8_t32, 32, 128, 64)
QS_DEFINE_MOE_WMMA_KERNELS(8, _i8_t32, 32, 128, 64)
QS_DEFINE_MOE_WMMA_KERNELS(2, _i8_t32_k256, 32, 64, 256)
QS_DEFINE_MOE_WMMA_KERNELS(3, _i8_t32_k256, 32, 64, 256)
QS_DEFINE_MOE_WMMA_KERNELS(4, _i8_t32_k256, 32, 64, 256)
QS_DEFINE_MOE_WMMA_KERNELS(5, _i8_t32_k256, 32, 64, 256)
QS_DEFINE_MOE_WMMA_KERNELS(6, _i8_t32_k256, 32, 64, 256)
QS_DEFINE_MOE_WMMA_KERNELS(8, _i8_t32_k256, 32, 64, 256)
#undef QS_DEFINE_MOE_WMMA_KERNELS

#endif // __HIP__ && __AMDGCN__
