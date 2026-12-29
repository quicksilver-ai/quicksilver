// SPDX-License-Identifier: Apache-2.0
// Universal AMD RDNA INT8 WMMA (`v_wmma_i32_16x16x16_iu8`) Grouped MoE Prefill for ALL HINT2–8!
//
// Targets BOTH RDNA 3.5 (`gfx1151`, `v4i`) AND RDNA 4 (`gfx1201`, `v2i`) with ZERO unpacked-expert
// scratch VRAM (`0 B` — inline-LDS decode of `64x64` int8 weight tiles via `qs_hint_v2::unpack16_i8<Bits>`).
//
// Walks the exact existing `einfo` `tiles_16` worklist (`+0x800` u32 `n_tiles_16`, `+0x1000`
// `{ u32 exp_id, u32 row0, u32 R, u32 pad }[n_tiles_16]`) emitted by lifted `pf_moe_group`
// (`gfx1151`) and `qs_fusion_pf_gemm_moe_group_u32` (`gfx1201`).
//
// Tile geometry: `BM = 16, BN = 64, BK = 64` (4 waves = 128 threads; each wave owns one `16x16`
// WMMA tile across N -> 64 output cols/WG; total LDS = 5.4 KiB -> high occupancy).
// Launch geometry: `tg_x = 128`, `grid_x = max_tiles_16 * (N / 64)` (early-exits when `tile_idx >= n_tiles_16`).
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

#if defined(__HIP__) && defined(__AMDGCN__)

namespace qs_rdna_moe_wmma {

typedef int qs_v2i __attribute__((ext_vector_type(2)));
typedef int qs_v4i __attribute__((ext_vector_type(4)));
typedef int qs_v8i __attribute__((ext_vector_type(8)));

static constexpr qs_u32 kLdsRowU32 = 17u;
static constexpr qs_u32 kEinfoNTiles16U32 = 0x0800u / 4u;
static constexpr qs_u32 kEinfoTiles16U32 = 0x1000u / 4u;

QS_FUNC QS_FORCEINLINE qs_v8i wmma_step_16x16x16(
    const qs_u32* lds_a,
    const qs_u32* lds_b,
    qs_u32 n0,
    qs_u32 k0_u32,
    qs_u32 lane,
    qs_v8i acc
) {
    const qs_u32 l16 = lane & 15u;
    const qs_u32 hi = lane >> 4u;
#if defined(__gfx1201__)
    const qs_u32 a_base = l16 * kLdsRowU32 + k0_u32 + hi * 2u;
    const qs_u32 b_base = (n0 + l16) * kLdsRowU32 + k0_u32 + hi * 2u;
    qs_v2i va = { (int)lds_a[a_base + 0u], (int)lds_a[a_base + 1u] };
    qs_v2i vb = { (int)lds_b[b_base + 0u], (int)lds_b[b_base + 1u] };
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, va, true, vb, acc, false);
#else
    (void)hi;
    const qs_u32 a_base = l16 * kLdsRowU32 + k0_u32;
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

template <qs_u32 Bits>
QS_FUNC QS_FORCEINLINE void load_expert_b_tile_64x64(
    qs_u32* lds_b,
    QS_GLOBAL_CONST_PTR(qs_u8) w_q_exp,
    QS_GLOBAL_CONST_PTR(qs_u8) w_ms_exp,
    qs_u32 tile_n,
    qs_u32 N,
    qs_u32 K,
    qs_u32 g,
    qs_u32 sub64,
    qs_u32 tid
) {
    const qs_u64 c_stride = row_bytes_codes<Bits>(K);
    const qs_u64 m_stride = row_bytes_mscales<Bits>(K);
    const qs_u32 sub_in_64 = tid & 3u;
    const qs_u32 sub_in_256 = sub64 * 4u + sub_in_64;
    const qs_u32 r0 = tid >> 2u;

#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 pass = 0u; pass < 2u; ++pass) {
        const qs_u32 lr = r0 + pass * 32u;
        const qs_u32 gn = tile_n + lr;
        const qs_u32 dst = lr * kLdsRowU32 + sub_in_64 * 4u;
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
template <qs_u32 Bits, bool GatherBySlotTok>
QS_FUNC QS_FORCEINLINE void moe_wmma_i8_body(
    QS_GLOBAL_CONST_PTR(qs_i8) x_q,
    QS_GLOBAL_CONST_PTR(float) x_s,
    QS_GLOBAL_CONST_PTR(qs_u8) w_q,
    QS_GLOBAL_CONST_PTR(qs_u8) w_ms,
    QS_GLOBAL_CONST_PTR(float) w_s,
    QS_GLOBAL_CONST_PTR(qs_u32) einfo,
    QS_GLOBAL_CONST_PTR(qs_u32) slot_tok,
    QS_GLOBAL_CONST_PTR(float) slot_w,
    QS_GLOBAL_PTR(float) y_out,
    const QsRdnaHintMoeWmmaParams& p,
    qs_u32 tgid,
    qs_u32 tid
) {
    const qs_u32 n_tiles = (p.N + 63u) >> 6u;
    if (n_tiles == 0u || p.K == 0u) return;

    const qs_u32 tile_idx = tgid / n_tiles;
    const qs_u32 tn = tgid - tile_idx * n_tiles;
    const qs_u32 n_active_tiles = einfo[kEinfoNTiles16U32];
    if (tile_idx >= n_active_tiles || tile_idx >= p.max_tiles) return;

    const qs_u32 desc_off = kEinfoTiles16U32 + tile_idx * 4u;
    const qs_u32 exp_id = einfo[desc_off + 0u];
    const qs_u32 row0 = einfo[desc_off + 1u];
    const qs_u32 R = einfo[desc_off + 2u]; // 1..16
    if (R == 0u) return;

    const qs_u32 tile_n = tn * 64u;
    const qs_u32 wave = tid >> 5u; // 0..3 -> N sub-tile wave*16
    const qs_u32 lane = tid & 31u;
    const qs_u32 l16 = lane & 15u;
    const qs_u32 hi = lane >> 4u;
    const qs_u32 wn = wave * 16u;

    QS_SHARED(qs_u32, lds_a, 16u * kLdsRowU32);
    QS_SHARED(qs_u32, lds_b, 64u * kLdsRowU32);
    QS_SHARED(qs_u32, lds_src_row, 16u);

    if (tid < 16u) {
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

    float acc[8];
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 e = 0u; e < 8u; ++e) acc[e] = 0.0f;

    const qs_u32 gn = tile_n + wn + l16;

    for (qs_u32 g = 0u; g < n_blk; ++g) {
        qs_v8i c = {0, 0, 0, 0, 0, 0, 0, 0};

        for (qs_u32 sub64 = 0u; sub64 < 4u; ++sub64) {
            // Load A[16, 64] int8 into lds_a: first 64 threads load 16 rows x 4 chunks of 16 B.
            if (tid < 64u) {
                const qs_u32 lr = tid >> 2u;     // 0..15
                const qs_u32 sub_in_64 = tid & 3u;
                const qs_u32 dst = lr * kLdsRowU32 + sub_in_64 * 4u;
                if (lr < R) {
                    const qs_u32 src_r = lds_src_row[lr];
                    const qs_u32 k_byte = g * 256u + sub64 * 64u + sub_in_64 * 16u;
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

            load_expert_b_tile_64x64<Bits>(lds_b, w_q_exp, w_ms_exp, tile_n, p.N, p.K, g, sub64, tid);
            QS_BARRIER_TG();

#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
            for (qs_u32 ks = 0u; ks < 4u; ++ks) {
                c = wmma_step_16x16x16(lds_a, lds_b, wn, ks * 4u, lane, c);
            }
            QS_BARRIER_TG();
        }

        // Expert scales layout: `[E, N, K/256]` (row-major per expert, verified from live HF headers).
        const float ws = (gn < p.N) ? w_s_exp[(qs_u64)gn * (qs_u64)n_blk + (qs_u64)g] : 0.0f;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 e = 0u; e < 8u; ++e) {
            const qs_u32 lr = wmma_row_of(hi, e);
            const float xs = (lr < R) ? x_s[(qs_u64)lds_src_row[lr] * (qs_u64)n_blk + (qs_u64)g] : 0.0f;
            const float pg = xs * ws;
            acc[e] = qs_fma((float)c[e], pg, acc[e]);
        }
    }

    if (gn < p.N) {
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 e = 0u; e < 8u; ++e) {
            const qs_u32 lr = wmma_row_of(hi, e);
            if (lr < R) {
                const qs_u32 slot = row0 + lr;
                float val = acc[e];
                if (!GatherBySlotTok) {
                    val = val * slot_w[slot];
                }
                y_out[(qs_u64)slot * (qs_u64)p.N + (qs_u64)gn] = val;
            }
        }
    }
}

} // namespace qs_rdna_moe_wmma

#define QS_DEFINE_MOE_WMMA_KERNELS(BITS) \
QS_KERNEL qs_rdna_hint_moe_gu_wmma_b##BITS##_i8( \
    QS_BUF_IN(qs_i8, x_q, 0), \
    QS_BUF_IN(float, x_s, 1), \
    QS_BUF_IN(qs_u8, w_q, 2), \
    QS_BUF_IN(qs_u8, w_ms, 3), \
    QS_BUF_IN(float, w_s, 4), \
    QS_BUF_IN(qs_u32, einfo, 5), \
    QS_BUF_IN(qs_u32, slot_tok, 6), \
    QS_BUF_OUT(float, y_out, 7), \
    QS_PARAM(QsRdnaHintMoeWmmaParams, p, 8) \
    QS_METAL_TG1_TID_ATTRS \
) { \
    qs_rdna_moe_wmma::moe_wmma_i8_body<BITS##u, true>(x_q, x_s, w_q, w_ms, w_s, einfo, slot_tok, (QS_GLOBAL_CONST_PTR(float))0, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
} \
QS_KERNEL qs_rdna_hint_moe_dn_wmma_b##BITS##_i8( \
    QS_BUF_IN(qs_i8, x_q, 0), \
    QS_BUF_IN(float, x_s, 1), \
    QS_BUF_IN(qs_u8, w_q, 2), \
    QS_BUF_IN(qs_u8, w_ms, 3), \
    QS_BUF_IN(float, w_s, 4), \
    QS_BUF_IN(qs_u32, einfo, 5), \
    QS_BUF_IN(float, slot_w, 6), \
    QS_BUF_OUT(float, y_out, 7), \
    QS_PARAM(QsRdnaHintMoeWmmaParams, p, 8) \
    QS_METAL_TG1_TID_ATTRS \
) { \
    qs_rdna_moe_wmma::moe_wmma_i8_body<BITS##u, false>(x_q, x_s, w_q, w_ms, w_s, einfo, (QS_GLOBAL_CONST_PTR(qs_u32))0, slot_w, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
}

QS_DEFINE_MOE_WMMA_KERNELS(2)
QS_DEFINE_MOE_WMMA_KERNELS(3)
QS_DEFINE_MOE_WMMA_KERNELS(4)
QS_DEFINE_MOE_WMMA_KERNELS(5)
QS_DEFINE_MOE_WMMA_KERNELS(6)
QS_DEFINE_MOE_WMMA_KERNELS(8)
#undef QS_DEFINE_MOE_WMMA_KERNELS

#endif // __HIP__ && __AMDGCN__
