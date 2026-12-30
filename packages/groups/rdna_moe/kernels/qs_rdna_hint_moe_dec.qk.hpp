// SPDX-License-Identifier: Apache-2.0
// Unified AMD RDNA HINT{2,3,4,5,6,8} Decode/Verify W8A8 (`v_dot4_i32_iu8`) Routed MoE (`M = 1..8`, `K % 256 == 0`).
//
// Consumes stacked 3D expert banks matching live `OpensourceWTF` HF headers:
//   - `gate_up_proj`: `U8/I8 [E, N_gu, K*B/8]`, `mscales U8 [E, N_gu, (K/256)*M_B]`, `scales F32 [E, N_gu, K/256]`
//   - `down_proj`:    `U8/I8 [E, N_dn, I*B/8]`, `mscales U8 [E, N_dn, (I/256)*M_B]`, `scales F32 [E, N_dn, I/256]`
//
// AMDGPU compile requirement: `-fdenormal-fp-math=ieee` (`float_denorm_mode_16_64 == 3`).

#include "qs_rdna_hint_dec.h"

struct QsRdnaHintMoeDecParams {
    qs_u32 M;
    qs_u32 N;
    qs_u32 K;
    qs_u32 top_k;
    qs_u32 x_stride;
    qs_u32 y_stride;
};
QS_STATIC_ASSERT(sizeof(QsRdnaHintMoeDecParams) == 24, "");

#if defined(QS_RDNA_SUDOT4)

namespace qs_rdna_hint_moe_q8 {

using qs_rdna_hint_dec::qs_u4;
using qs_rdna_hint_dec::row_bytes_codes;
using qs_rdna_hint_dec::row_bytes_mscales;
using qs_rdna_hint_dec::sdot4_16_vec;
using qs_rdna_hint_dec::sdot4_16;
using qs_rdna_hint_dec::sdot4_32_vec;
using qs_rdna_hint_dec::shfl_xor_i32;
using qs_rdna_hint_dec::reduce16_i32;
using qs_rdna_hint_dec::reduce16_i32_x4;
using qs_rdna_hint_dec::reduce8_i32;
using qs_rdna_hint_dec::reduce8_i32_x4;
using qs_rdna_hint_dec::LoadPack16;

// Bank-conflict-free 64-thread (`4 x 16` staggered K-stripes, 1 row/WG) MoE Gate+Up (`M = 1..8`).
template <qs_u32 Bits>
QS_FUNC QS_FORCEINLINE void moe_gu_q8_k64_body(
    QS_GLOBAL_CONST_PTR(qs_i8) x_q,
    QS_GLOBAL_CONST_PTR(float) x_s,
    QS_GLOBAL_CONST_PTR(qs_u32) topk_ids,
    QS_GLOBAL_CONST_PTR(qs_u8) w_q,
    QS_GLOBAL_CONST_PTR(qs_u8) w_ms,
    QS_GLOBAL_CONST_PTR(float) w_s,
    QS_GLOBAL_PTR(float) y_out,
    const QsRdnaHintMoeDecParams& p,
    qs_u32 tgid,
    qs_u32 tid
) {
    const qs_u32 total_slots = p.M * p.top_k;
    if (p.N == 0u || total_slots == 0u || p.K == 0u) return;

    const qs_u32 slot = tgid / p.N;
    const qs_u32 n = tgid - slot * p.N;
    if (slot >= total_slots) return;

    const qs_u32 grp = ((tid >> 4u) + n) & 3u;
    const qs_u32 lk = tid & 15u;
    const qs_u32 m = slot / p.top_k;
    const qs_u32 exp_id = topk_ids[slot];
    const qs_u32 n_blk = p.K >> 8u;
    const qs_u64 row_idx = (qs_u64)exp_id * (qs_u64)p.N + (qs_u64)n;

    QS_GLOBAL_CONST_PTR(qs_u8) w_row = w_q + row_idx * row_bytes_codes<Bits>(p.K);
    QS_GLOBAL_CONST_PTR(qs_u8) ms_row = (Bits == 8u) ? (QS_GLOBAL_CONST_PTR(qs_u8))0
        : (w_ms + row_idx * row_bytes_mscales<Bits>(p.K));
    QS_GLOBAL_CONST_PTR(float) s_row = w_s + row_idx * (qs_u64)n_blk;
    QS_GLOBAL_CONST_PTR(qs_i8) x_row = x_q + (qs_u64)m * (qs_u64)p.x_stride;
    QS_GLOBAL_CONST_PTR(float) xs_row = x_s + (qs_u64)m * (qs_u64)n_blk;

    float acc = 0.0f;
    for (qs_u32 g = grp; g < n_blk; g += 4u) {
        qs_u32 w4[4];
        LoadPack16<Bits>::run(w_row, ms_row, g, lk, w4);
        const qs_i32 dot = reduce16_i32(sdot4_16(w4, x_row + (qs_u64)(g * 256u + lk * 16u)));
        if (lk == 0u) {
            acc = qs_fma((float)dot, xs_row[g] * s_row[g], acc);
        }
    }

    QS_SHARED(float, s_part, 4);
    if (lk == 0u) s_part[grp] = acc;
    QS_BARRIER_TG();
    if (tid == 0u) {
        y_out[(qs_u64)slot * (qs_u64)p.y_stride + (qs_u64)n] = (s_part[0] + s_part[1]) + (s_part[2] + s_part[3]);
    }
}

// 1-wave (`RowsPerWg = 2, tg_x = 32`) MoE Down + Weighted Combine (`M = 1..8`).
template <qs_u32 Bits>
QS_FUNC QS_FORCEINLINE void moe_dn_q8_w1_body(
    QS_GLOBAL_CONST_PTR(qs_i8) x_mid_q,
    QS_GLOBAL_CONST_PTR(float) x_mid_s,
    QS_GLOBAL_CONST_PTR(qs_u32) topk_ids,
    QS_GLOBAL_CONST_PTR(float) topk_w,
    QS_GLOBAL_CONST_PTR(qs_u8) w_q,
    QS_GLOBAL_CONST_PTR(qs_u8) w_ms,
    QS_GLOBAL_CONST_PTR(float) w_s,
    QS_GLOBAL_PTR(float) y_out,
    const QsRdnaHintMoeDecParams& p,
    qs_u32 tgid,
    qs_u32 tid
) {
    constexpr qs_u32 RowsPerWg = 2u;
    const qs_u32 n_tiles = (p.N + RowsPerWg - 1u) / RowsPerWg;
    if (n_tiles == 0u || p.M == 0u || p.K == 0u || p.top_k == 0u) return;

    const qs_u32 m = tgid / n_tiles;
    const qs_u32 tile_n = tgid - m * n_tiles;
    if (m >= p.M) return;

    const qs_u32 row_in_wg = tid >> 4u;
    const qs_u32 lk = tid & 15u;
    const qs_u32 n = tile_n * RowsPerWg + row_in_wg;
    if (n >= p.N) return;

    const qs_u32 n_blk = p.K >> 8u;
    const qs_u64 c_stride = row_bytes_codes<Bits>(p.K);
    const qs_u64 m_stride = row_bytes_mscales<Bits>(p.K);

    float combined = 0.0f;
    for (qs_u32 s = 0u; s < p.top_k; ++s) {
        const qs_u32 slot = m * p.top_k + s;
        const qs_u32 exp_id = topk_ids[slot];
        const float rw = topk_w[slot];
        const qs_u64 row_idx = (qs_u64)exp_id * (qs_u64)p.N + (qs_u64)n;

        QS_GLOBAL_CONST_PTR(qs_u8) w_row = w_q + row_idx * c_stride;
        QS_GLOBAL_CONST_PTR(qs_u8) ms_row = (Bits == 8u) ? (QS_GLOBAL_CONST_PTR(qs_u8))0
            : (w_ms + row_idx * m_stride);
        QS_GLOBAL_CONST_PTR(float) s_row = w_s + row_idx * (qs_u64)n_blk;
        QS_GLOBAL_CONST_PTR(qs_i8) x_row = x_mid_q + (qs_u64)slot * (qs_u64)p.x_stride;
        QS_GLOBAL_CONST_PTR(float) xs_row = x_mid_s + (qs_u64)slot * (qs_u64)n_blk;

        float acc = 0.0f;
        if (n_blk == 2u) {
            const qs_u32 g0 = n & 1u;
            const qs_u32 g1 = g0 ^ 1u;
            qs_u32 w4_0[4], w4_1[4];
            LoadPack16<Bits>::run(w_row, ms_row, g0, lk, w4_0);
            const qs_i32 d0 = reduce16_i32(sdot4_16(w4_0, x_row + (qs_u64)(g0 * 256u + lk * 16u)));
            LoadPack16<Bits>::run(w_row, ms_row, g1, lk, w4_1);
            const qs_i32 d1 = reduce16_i32(sdot4_16(w4_1, x_row + (qs_u64)(g1 * 256u + lk * 16u)));
            if (lk == 0u) {
                const float df0 = (g0 == 0u) ? (float)d0 : (float)d1;
                const float df1 = (g0 == 0u) ? (float)d1 : (float)d0;
                const float a0 = qs_fma(df0, xs_row[0] * s_row[0], 0.0f);
                acc = qs_fma(df1, xs_row[1] * s_row[1], a0);
            }
        } else {
            for (qs_u32 g = 0u; g < n_blk; ++g) {
                qs_u32 w4[4];
                LoadPack16<Bits>::run(w_row, ms_row, g, lk, w4);
                const qs_i32 dot = reduce16_i32(sdot4_16(w4, x_row + (qs_u64)(g * 256u + lk * 16u)));
                if (lk == 0u) {
                    acc = qs_fma((float)dot, xs_row[g] * s_row[g], acc);
                }
            }
        }
        if (lk == 0u) {
            combined = qs_fma(acc, rw, combined);
        }
    }
    if (lk == 0u) {
        y_out[(qs_u64)m * (qs_u64)p.y_stride + (qs_u64)n] = combined;
    }
}

// Zero-LDS, zero-barrier deduplicated `M = 1..4` MoE Gate+Up (`tg_x = 32`, `grid_x = (M * top_k) * N`):
// 0-ULP bit-identical `M=1 == M=2 == M=3 == M=4`!
template <qs_u32 Bits>
QS_FUNC QS_FORCEINLINE void moe_gu_dedup_q8_k32_body(
    QS_GLOBAL_CONST_PTR(qs_i8) x_q,
    QS_GLOBAL_CONST_PTR(float) x_s,
    QS_GLOBAL_CONST_PTR(qs_u32) uniq_ids,
    QS_GLOBAL_CONST_PTR(qs_u32) uniq_mask,
    QS_GLOBAL_CONST_PTR(qs_u32) uniq_slots,
    QS_GLOBAL_CONST_PTR(qs_u32) uniq_count,
    QS_GLOBAL_CONST_PTR(qs_u8) w_q,
    QS_GLOBAL_CONST_PTR(qs_u8) w_ms,
    QS_GLOBAL_CONST_PTR(float) w_s,
    QS_GLOBAL_PTR(float) y_out,
    const QsRdnaHintMoeDecParams& p,
    qs_u32 tgid,
    qs_u32 tid
) {
    if (p.N == 0u || p.M == 0u || p.M > 4u || p.K == 0u || p.top_k == 0u) return;
    const qs_u32 u = tgid / p.N;
    const qs_u32 n = tgid - u * p.N;
    if (u >= uniq_count[0]) return;

    const qs_u32 exp_id = uniq_ids[u];
    const qs_u32 mask = uniq_mask[u];
    const qs_u32 slots_nib = uniq_slots[u];
    if (mask == 0u) return;

    const qs_u32 half = (tid >> 4u) ^ (n & 1u);
    const qs_u32 lk = tid & 15u;
    const qs_u32 n_blk = p.K >> 8u;
    const qs_u64 c_stride = row_bytes_codes<Bits>(p.K);
    const qs_u64 m_stride = row_bytes_mscales<Bits>(p.K);
    const qs_u64 row_idx = (qs_u64)exp_id * (qs_u64)p.N + (qs_u64)n;

    QS_GLOBAL_CONST_PTR(qs_u8) w_row = w_q + row_idx * c_stride;
    QS_GLOBAL_CONST_PTR(qs_u8) ms_row = (Bits == 8u) ? (QS_GLOBAL_CONST_PTR(qs_u8))0
        : (w_ms + row_idx * m_stride);
    QS_GLOBAL_CONST_PTR(float) s_row = w_s + row_idx * (qs_u64)n_blk;

    if ((mask & (mask - 1u)) == 0u) {
        const qs_u32 t = (mask == 1u) ? 0u : ((mask == 2u) ? 1u : ((mask == 4u) ? 2u : 3u));
        const qs_u64 x_base = (qs_u64)t * (qs_u64)p.x_stride;
        const qs_u64 xs_base = (qs_u64)t * (qs_u64)n_blk;
        float acc = 0.0f;
        for (qs_u32 g = half; g < n_blk; g += 2u) {
            qs_u32 w4[4];
            LoadPack16<Bits>::run(w_row, ms_row, g, lk, w4);
            const qs_i32 dot = reduce16_i32(sdot4_16(w4, x_q + x_base + (qs_u64)(g * 256u + lk * 16u)));
            if (lk == 0u) {
                acc = qs_fma((float)dot, x_s[xs_base + g] * s_row[g], acc);
            }
        }
        const float other = QS_SHFL_XOR_F32(acc, 16u);
        if (tid == 0u) {
            const qs_u32 slot = t * p.top_k + ((slots_nib >> (t * 4u)) & 0xFu);
            y_out[(qs_u64)slot * (qs_u64)p.y_stride + (qs_u64)n] = acc + other;
        }
    } else {
        const bool m0 = (mask & 1u) != 0u;
        const bool m1 = (mask & 2u) != 0u;
        const bool m2 = (mask & 4u) != 0u;
        const bool m3 = (mask & 8u) != 0u;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (qs_u32 g = half; g < n_blk; g += 2u) {
            qs_u32 w4[4];
            LoadPack16<Bits>::run(w_row, ms_row, g, lk, w4);
            const qs_u64 col = (qs_u64)(g * 256u + lk * 16u);
            const qs_u4 xv0 = m0 ? *reinterpret_cast<const qs_u4*>(x_q + 0ull * (qs_u64)p.x_stride + col) : qs_u4{0u,0u,0u,0u};
            const qs_u4 xv1 = m1 ? *reinterpret_cast<const qs_u4*>(x_q + 1ull * (qs_u64)p.x_stride + col) : qs_u4{0u,0u,0u,0u};
            const qs_u4 xv2 = m2 ? *reinterpret_cast<const qs_u4*>(x_q + 2ull * (qs_u64)p.x_stride + col) : qs_u4{0u,0u,0u,0u};
            const qs_u4 xv3 = m3 ? *reinterpret_cast<const qs_u4*>(x_q + 3ull * (qs_u64)p.x_stride + col) : qs_u4{0u,0u,0u,0u};
            qs_i32 d0 = m0 ? sdot4_16_vec(w4, xv0) : 0;
            qs_i32 d1 = m1 ? sdot4_16_vec(w4, xv1) : 0;
            qs_i32 d2 = m2 ? sdot4_16_vec(w4, xv2) : 0;
            qs_i32 d3 = m3 ? sdot4_16_vec(w4, xv3) : 0;
            reduce16_i32_x4(d0, d1, d2, d3);
            if (lk == 0u) {
                const float ws = s_row[g];
                if (m0) a0 = qs_fma((float)d0, x_s[0ull * (qs_u64)n_blk + (qs_u64)g] * ws, a0);
                if (m1) a1 = qs_fma((float)d1, x_s[1ull * (qs_u64)n_blk + (qs_u64)g] * ws, a1);
                if (m2) a2 = qs_fma((float)d2, x_s[2ull * (qs_u64)n_blk + (qs_u64)g] * ws, a2);
                if (m3) a3 = qs_fma((float)d3, x_s[3ull * (qs_u64)n_blk + (qs_u64)g] * ws, a3);
            }
        }
        const float o0 = QS_SHFL_XOR_F32(a0, 16u);
        const float o1 = QS_SHFL_XOR_F32(a1, 16u);
        const float o2 = QS_SHFL_XOR_F32(a2, 16u);
        const float o3 = QS_SHFL_XOR_F32(a3, 16u);
        if (tid == 0u) {
            if (m0) {
                const qs_u32 s0 = 0u * p.top_k + (slots_nib & 0xFu);
                y_out[(qs_u64)s0 * (qs_u64)p.y_stride + (qs_u64)n] = a0 + o0;
            }
            if (m1) {
                const qs_u32 s1 = 1u * p.top_k + ((slots_nib >> 4u) & 0xFu);
                y_out[(qs_u64)s1 * (qs_u64)p.y_stride + (qs_u64)n] = a1 + o1;
            }
            if (m2) {
                const qs_u32 s2 = 2u * p.top_k + ((slots_nib >> 8u) & 0xFu);
                y_out[(qs_u64)s2 * (qs_u64)p.y_stride + (qs_u64)n] = a2 + o2;
            }
            if (m3) {
                const qs_u32 s3 = 3u * p.top_k + ((slots_nib >> 12u) & 0xFu);
                y_out[(qs_u64)s3 * (qs_u64)p.y_stride + (qs_u64)n] = a3 + o3;
            }
        }
    }
}

// Zero-LDS, zero-barrier deduplicated `M = 1..4` MoE Down + Weighted Combine (`K == 512`, `tg_x = 32`, `grid_x = N`):
// 0-ULP bit-identical `M=1 == M=2 == M=3 == M=4`!
template <qs_u32 Bits>
QS_FUNC QS_FORCEINLINE void moe_dn_dedup_q8_k32_body(
    QS_GLOBAL_CONST_PTR(qs_i8) x_mid_q,
    QS_GLOBAL_CONST_PTR(float) x_mid_s,
    QS_GLOBAL_CONST_PTR(qs_u32) uniq_ids,
    QS_GLOBAL_CONST_PTR(qs_u32) uniq_mask,
    QS_GLOBAL_CONST_PTR(qs_u32) uniq_slots,
    QS_GLOBAL_CONST_PTR(qs_u32) uniq_count,
    QS_GLOBAL_CONST_PTR(float) topk_w,
    QS_GLOBAL_CONST_PTR(qs_u8) w_q,
    QS_GLOBAL_CONST_PTR(qs_u8) w_ms,
    QS_GLOBAL_CONST_PTR(float) w_s,
    QS_GLOBAL_PTR(float) y_out,
    const QsRdnaHintMoeDecParams& p,
    qs_u32 tgid,
    qs_u32 tid
) {
    const qs_u32 n = tgid;
    if (n >= p.N || p.M == 0u || p.M > 4u || p.K != 512u || p.top_k == 0u) return;

    const qs_u32 g_lane = (tid >> 4u) ^ (n & 1u);
    const qs_u32 lk = tid & 15u;
    const qs_u64 c_stride = row_bytes_codes<Bits>(512u);
    const qs_u64 m_stride = row_bytes_mscales<Bits>(512u);
    const qs_u32 raw_u = (uniq_count != (QS_GLOBAL_CONST_PTR(qs_u32))0) ? uniq_count[0] : 0u;
    const qs_u32 n_uniq = (raw_u != 0u) ? raw_u : (p.M * p.top_k);
    const qs_u64 col_off = (qs_u64)(g_lane * 256u + lk * 16u);
    const bool g0_is_me = (g_lane == 0u);

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    // Software-pipelined expert loop (`u -> u + 1`): preloads next expert's weight row BEFORE
    // running `sdot4 + reduce16 + shfl_xor + FMA` on current expert, hiding cold DRAM latency!
    qs_u32 cur_exp = (n_uniq > 0u) ? uniq_ids[0] : 0xFFFFFFFFu;
    qs_u32 cur_mask = (cur_exp != 0xFFFFFFFFu) ? uniq_mask[0] : 0u;
    qs_u32 cur_slots = (cur_exp != 0xFFFFFFFFu) ? uniq_slots[0] : 0u;
    qs_u64 cur_row = (cur_exp != 0xFFFFFFFFu) ? ((qs_u64)cur_exp * (qs_u64)p.N + (qs_u64)n) : 0ull;
    qs_u32 cur_w4[4] = { 0u, 0u, 0u, 0u };
    if (cur_exp != 0xFFFFFFFFu && cur_mask != 0u) {
        LoadPack16<Bits>::run(
            w_q + cur_row * c_stride,
            (Bits == 8u) ? (QS_GLOBAL_CONST_PTR(qs_u8))0 : (w_ms + cur_row * m_stride),
            g_lane, lk, cur_w4
        );
    }

    for (qs_u32 u = 0u; u < n_uniq && cur_exp != 0xFFFFFFFFu; ++u) {
        const qs_u32 mask = cur_mask;
        const qs_u32 slots_nib = cur_slots;
        const qs_u64 row_idx = cur_row;
        qs_u32 w4[4] = { cur_w4[0], cur_w4[1], cur_w4[2], cur_w4[3] };

        // Prefetch next expert `u + 1` BEFORE computing dot/reduce for expert `u`!
        const qs_u32 nu = u + 1u;
        cur_exp = (nu < n_uniq) ? uniq_ids[nu] : 0xFFFFFFFFu;
        cur_mask = (cur_exp != 0xFFFFFFFFu) ? uniq_mask[nu] : 0u;
        cur_slots = (cur_exp != 0xFFFFFFFFu) ? uniq_slots[nu] : 0u;
        cur_row = (cur_exp != 0xFFFFFFFFu) ? ((qs_u64)cur_exp * (qs_u64)p.N + (qs_u64)n) : 0ull;
        if (cur_exp != 0xFFFFFFFFu && cur_mask != 0u) {
            LoadPack16<Bits>::run(
                w_q + cur_row * c_stride,
                (Bits == 8u) ? (QS_GLOBAL_CONST_PTR(qs_u8))0 : (w_ms + cur_row * m_stride),
                g_lane, lk, cur_w4
            );
        }

        if (mask == 0u) continue;

        if ((mask & (mask - 1u)) == 0u) {
            const qs_u32 t = (mask == 1u) ? 0u : ((mask == 2u) ? 1u : ((mask == 4u) ? 2u : 3u));
            const qs_u32 st = t * p.top_k + ((slots_nib >> (t * 4u)) & 0xFu);
            const qs_u4 xv = *reinterpret_cast<const qs_u4*>(x_mid_q + (qs_u64)st * (qs_u64)p.x_stride + col_off);
            const qs_i32 dt = reduce16_i32(sdot4_16_vec(w4, xv));
            const qs_i32 ot = shfl_xor_i32(dt, 16u);
            if (tid == 0u) {
                const float ws0 = w_s[row_idx * 2ull + 0ull];
                const float ws1 = w_s[row_idx * 2ull + 1ull];
                const float df0 = g0_is_me ? (float)dt : (float)ot;
                const float df1 = g0_is_me ? (float)ot : (float)dt;
                const float et = qs_fma(df1, x_mid_s[(qs_u64)st * 2ull + 1ull] * ws1,
                                        qs_fma(df0, x_mid_s[(qs_u64)st * 2ull + 0ull] * ws0, 0.0f));
                const float rw = topk_w[st];
                if (t == 0u) c0 = qs_fma(et, rw, c0);
                else if (t == 1u) c1 = qs_fma(et, rw, c1);
                else if (t == 2u) c2 = qs_fma(et, rw, c2);
                else c3 = qs_fma(et, rw, c3);
            }
            continue;
        }

        const bool m0 = (mask & 1u) != 0u;
        const bool m1 = (mask & 2u) != 0u;
        const bool m2 = (mask & 4u) != 0u;
        const bool m3 = (mask & 8u) != 0u;

        const qs_u32 s0 = 0u * p.top_k + (slots_nib & 0xFu);
        const qs_u32 s1 = 1u * p.top_k + ((slots_nib >> 4u) & 0xFu);
        const qs_u32 s2 = 2u * p.top_k + ((slots_nib >> 8u) & 0xFu);
        const qs_u32 s3 = 3u * p.top_k + ((slots_nib >> 12u) & 0xFu);

        const qs_u4 xv0 = m0 ? *reinterpret_cast<const qs_u4*>(x_mid_q + (qs_u64)s0 * (qs_u64)p.x_stride + col_off) : qs_u4{0u,0u,0u,0u};
        const qs_u4 xv1 = m1 ? *reinterpret_cast<const qs_u4*>(x_mid_q + (qs_u64)s1 * (qs_u64)p.x_stride + col_off) : qs_u4{0u,0u,0u,0u};
        const qs_u4 xv2 = m2 ? *reinterpret_cast<const qs_u4*>(x_mid_q + (qs_u64)s2 * (qs_u64)p.x_stride + col_off) : qs_u4{0u,0u,0u,0u};
        const qs_u4 xv3 = m3 ? *reinterpret_cast<const qs_u4*>(x_mid_q + (qs_u64)s3 * (qs_u64)p.x_stride + col_off) : qs_u4{0u,0u,0u,0u};

        qs_i32 d0 = m0 ? sdot4_16_vec(w4, xv0) : 0;
        qs_i32 d1 = m1 ? sdot4_16_vec(w4, xv1) : 0;
        qs_i32 d2 = m2 ? sdot4_16_vec(w4, xv2) : 0;
        qs_i32 d3 = m3 ? sdot4_16_vec(w4, xv3) : 0;
        reduce16_i32_x4(d0, d1, d2, d3);

        const qs_i32 o0 = shfl_xor_i32(d0, 16u);
        const qs_i32 o1 = shfl_xor_i32(d1, 16u);
        const qs_i32 o2 = shfl_xor_i32(d2, 16u);
        const qs_i32 o3 = shfl_xor_i32(d3, 16u);

        if (tid == 0u) {
            const float ws0 = w_s[row_idx * 2ull + 0ull];
            const float ws1 = w_s[row_idx * 2ull + 1ull];
            if (m0) {
                const float df0 = g0_is_me ? (float)d0 : (float)o0;
                const float df1 = g0_is_me ? (float)o0 : (float)d0;
                const float e0 = qs_fma(df1, x_mid_s[(qs_u64)s0 * 2ull + 1ull] * ws1,
                                        qs_fma(df0, x_mid_s[(qs_u64)s0 * 2ull + 0ull] * ws0, 0.0f));
                c0 = qs_fma(e0, topk_w[s0], c0);
            }
            if (m1) {
                const float df0 = g0_is_me ? (float)d1 : (float)o1;
                const float df1 = g0_is_me ? (float)o1 : (float)d1;
                const float e1 = qs_fma(df1, x_mid_s[(qs_u64)s1 * 2ull + 1ull] * ws1,
                                        qs_fma(df0, x_mid_s[(qs_u64)s1 * 2ull + 0ull] * ws0, 0.0f));
                c1 = qs_fma(e1, topk_w[s1], c1);
            }
            if (m2) {
                const float df0 = g0_is_me ? (float)d2 : (float)o2;
                const float df1 = g0_is_me ? (float)o2 : (float)d2;
                const float e2 = qs_fma(df1, x_mid_s[(qs_u64)s2 * 2ull + 1ull] * ws1,
                                        qs_fma(df0, x_mid_s[(qs_u64)s2 * 2ull + 0ull] * ws0, 0.0f));
                c2 = qs_fma(e2, topk_w[s2], c2);
            }
            if (m3) {
                const float df0 = g0_is_me ? (float)d3 : (float)o3;
                const float df1 = g0_is_me ? (float)o3 : (float)d3;
                const float e3 = qs_fma(df1, x_mid_s[(qs_u64)s3 * 2ull + 1ull] * ws1,
                                        qs_fma(df0, x_mid_s[(qs_u64)s3 * 2ull + 0ull] * ws0, 0.0f));
                c3 = qs_fma(e3, topk_w[s3], c3);
            }
        }
    }

    if (tid == 0u) {
        y_out[0ull * (qs_u64)p.y_stride + (qs_u64)n] = c0;
        if (p.M > 1u) y_out[1ull * (qs_u64)p.y_stride + (qs_u64)n] = c1;
        if (p.M > 2u) y_out[2ull * (qs_u64)p.y_stride + (qs_u64)n] = c2;
        if (p.M > 3u) y_out[3ull * (qs_u64)p.y_stride + (qs_u64)n] = c3;
    }
}

// Zero-LDS, zero-barrier 4-row/WG deduplicated `M = 1..4` MoE Gate+Up (`tg_x = 128`, `grid_x = (M * top_k) * (N / 4)`):
//   - 4x fewer WGs (`8,192` vs `32,768`) -> eliminates tiny-WG launch & early-exit storm!
//   - Each wave32 owns 1 output row with `4` groups x `8` lanes (`32` weights/lane -> `2` iters for K=2048,
//     pure 3-step DPP `reduce8_i32`, final 4-group combine via `shfl_xor(8, 16)` in registers, ZERO LDS!).
//   - Sentinel-safe (`exp_id == 0xFFFFFFFFu`) so it works directly with `k_router_dedup_b8` (4.7 us)!
//   - 0-ULP bit-identical `M=1 == M=2 == M=3 == M=4`!
template <qs_u32 Bits>
QS_FUNC QS_FORCEINLINE void moe_gu_dedup_q8_r4_body(
    QS_GLOBAL_CONST_PTR(qs_i8) x_q,
    QS_GLOBAL_CONST_PTR(float) x_s,
    QS_GLOBAL_CONST_PTR(qs_u32) uniq_ids,
    QS_GLOBAL_CONST_PTR(qs_u32) uniq_mask,
    QS_GLOBAL_CONST_PTR(qs_u32) uniq_slots,
    QS_GLOBAL_CONST_PTR(qs_u32) uniq_count,
    QS_GLOBAL_CONST_PTR(qs_u8) w_q,
    QS_GLOBAL_CONST_PTR(qs_u8) w_ms,
    QS_GLOBAL_CONST_PTR(float) w_s,
    QS_GLOBAL_PTR(float) y_out,
    const QsRdnaHintMoeDecParams& p,
    qs_u32 tgid,
    qs_u32 tid
) {
    if (p.N == 0u || p.M == 0u || p.M > 4u || p.K == 0u || p.top_k == 0u) return;
    const qs_u32 n_tiles = (p.N + 3u) >> 2u;
    const qs_u32 u = (n_tiles == 256u) ? (tgid >> 8u) : (tgid / n_tiles);
    const qs_u32 tn = (n_tiles == 256u) ? (tgid & 255u) : (tgid - u * n_tiles);
    const qs_u32 raw_u = (uniq_count != (QS_GLOBAL_CONST_PTR(qs_u32))0) ? uniq_count[0] : 0u;
    const qs_u32 max_u = (raw_u != 0u) ? raw_u : (p.M * p.top_k);
    if (u >= max_u) return;

    const qs_u32 exp_id = uniq_ids[u];
    if (exp_id == 0xFFFFFFFFu) return;
    const qs_u32 mask = uniq_mask[u];
    const qs_u32 slots_nib = uniq_slots[u];
    if (mask == 0u) return;

    const qs_u32 wave = tid >> 5u; // 0..3
    const qs_u32 lane = tid & 31u;
    const qs_u32 n = tn * 4u + wave;
    if (n >= p.N) return;

    const qs_u32 grp = ((lane >> 3u) + n) & 3u; // 4 x 8-lane stripes per wave32!
    const qs_u32 lk8 = lane & 7u;
    const qs_u32 sub0 = lk8 * 2u;
    const qs_u32 sub1 = sub0 + 1u;
    const qs_u32 n_blk = p.K >> 8u;
    const qs_u64 c_stride = row_bytes_codes<Bits>(p.K);
    const qs_u64 m_stride = row_bytes_mscales<Bits>(p.K);
    const qs_u64 row_idx = (qs_u64)exp_id * (qs_u64)p.N + (qs_u64)n;

    QS_GLOBAL_CONST_PTR(qs_u8) w_row = w_q + row_idx * c_stride;
    QS_GLOBAL_CONST_PTR(qs_u8) ms_row = (Bits == 8u) ? (QS_GLOBAL_CONST_PTR(qs_u8))0
        : (w_ms + row_idx * m_stride);
    QS_GLOBAL_CONST_PTR(float) s_row = w_s + row_idx * (qs_u64)n_blk;

    if ((mask & (mask - 1u)) == 0u) {
        const qs_u32 t = (mask == 1u) ? 0u : ((mask == 2u) ? 1u : ((mask == 4u) ? 2u : 3u));
        const qs_u64 x_base = (qs_u64)t * (qs_u64)p.x_stride;
        const qs_u64 xs_base = (qs_u64)t * (qs_u64)n_blk;
        float acc = 0.0f;
        qs_u32 wa[4], wb[4];
        if (grp < n_blk) {
            LoadPack16<Bits>::run(w_row, ms_row, grp, sub0, wa);
            LoadPack16<Bits>::run(w_row, ms_row, grp, sub1, wb);
        }
        for (qs_u32 g = grp; g < n_blk; g += 4u) {
            const qs_u64 col0 = (qs_u64)(g * 256u + sub0 * 16u);
            const qs_u4 xa = *reinterpret_cast<const qs_u4*>(x_q + x_base + col0);
            const qs_u4 xb = *reinterpret_cast<const qs_u4*>(x_q + x_base + col0 + 16ull);
            const qs_i32 raw_dot = sdot4_32_vec(wa, wb, xa, xb);
            if (g + 4u < n_blk) {
                LoadPack16<Bits>::run(w_row, ms_row, g + 4u, sub0, wa);
                LoadPack16<Bits>::run(w_row, ms_row, g + 4u, sub1, wb);
            }
            const qs_i32 dot = reduce8_i32(raw_dot);
            if (lk8 == 0u) {
                acc = qs_fma((float)dot, x_s[xs_base + g] * s_row[g], acc);
            }
        }
        acc += QS_SHFL_XOR_F32(acc, 8u);
        acc += QS_SHFL_XOR_F32(acc, 16u);
        if (lane == 0u) {
            const qs_u32 slot = t * p.top_k + ((slots_nib >> (t * 4u)) & 0xFu);
            y_out[(qs_u64)slot * (qs_u64)p.y_stride + (qs_u64)n] = acc;
        }
    } else {
        const bool m0 = (mask & 1u) != 0u;
        const bool m1 = (mask & 2u) != 0u;
        const bool m2 = (mask & 4u) != 0u;
        const bool m3 = (mask & 8u) != 0u;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        const qs_u64 x1 = (p.M > 1u) ? (qs_u64)p.x_stride : 0ull;
        const qs_u64 x2 = (p.M > 2u) ? (2ull * (qs_u64)p.x_stride) : 0ull;
        const qs_u64 x3 = (p.M > 3u) ? (3ull * (qs_u64)p.x_stride) : 0ull;

        qs_u32 wa[4], wb[4];
        if (grp < n_blk) {
            LoadPack16<Bits>::run(w_row, ms_row, grp, sub0, wa);
            LoadPack16<Bits>::run(w_row, ms_row, grp, sub1, wb);
        }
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
                const float ws = s_row[g];
                if (m0) a0 = qs_fma((float)d0, x_s[g] * ws, a0);
                if (m1) a1 = qs_fma((float)d1, x_s[(qs_u64)n_blk + (qs_u64)g] * ws, a1);
                if (m2) a2 = qs_fma((float)d2, x_s[2ull * (qs_u64)n_blk + (qs_u64)g] * ws, a2);
                if (m3) a3 = qs_fma((float)d3, x_s[3ull * (qs_u64)n_blk + (qs_u64)g] * ws, a3);
            }
        }
        a0 += QS_SHFL_XOR_F32(a0, 8u); a0 += QS_SHFL_XOR_F32(a0, 16u);
        a1 += QS_SHFL_XOR_F32(a1, 8u); a1 += QS_SHFL_XOR_F32(a1, 16u);
        a2 += QS_SHFL_XOR_F32(a2, 8u); a2 += QS_SHFL_XOR_F32(a2, 16u);
        a3 += QS_SHFL_XOR_F32(a3, 8u); a3 += QS_SHFL_XOR_F32(a3, 16u);
        if (lane == 0u) {
            if (m0) {
                const qs_u32 s0 = 0u * p.top_k + (slots_nib & 0xFu);
                y_out[(qs_u64)s0 * (qs_u64)p.y_stride + (qs_u64)n] = a0;
            }
            if (m1) {
                const qs_u32 s1 = 1u * p.top_k + ((slots_nib >> 4u) & 0xFu);
                y_out[(qs_u64)s1 * (qs_u64)p.y_stride + (qs_u64)n] = a1;
            }
            if (m2) {
                const qs_u32 s2 = 2u * p.top_k + ((slots_nib >> 8u) & 0xFu);
                y_out[(qs_u64)s2 * (qs_u64)p.y_stride + (qs_u64)n] = a2;
            }
            if (m3) {
                const qs_u32 s3 = 3u * p.top_k + ((slots_nib >> 12u) & 0xFu);
                y_out[(qs_u64)s3 * (qs_u64)p.y_stride + (qs_u64)n] = a3;
            }
        }
    }
}

} // namespace qs_rdna_hint_moe_q8

#define QS_DEFINE_MOE_DEC_Q8_KERNELS(BITS) \
QS_KERNEL qs_rdna_hint_moe_gu_q8_b##BITS##_k64( \
    QS_BUF_IN(qs_i8, x_q, 0), \
    QS_BUF_IN(float, x_s, 1), \
    QS_BUF_IN(qs_u32, topk_ids, 2), \
    QS_BUF_IN(qs_u8, w_q, 3), \
    QS_BUF_IN(qs_u8, w_ms, 4), \
    QS_BUF_IN(float, w_s, 5), \
    QS_BUF_OUT(float, y_out, 6), \
    QS_PARAM(QsRdnaHintMoeDecParams, p, 7) \
    QS_METAL_TG1_TID_ATTRS \
) { \
    qs_rdna_hint_moe_q8::moe_gu_q8_k64_body<BITS##u>(x_q, x_s, topk_ids, w_q, w_ms, w_s, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
} \
QS_KERNEL qs_rdna_hint_moe_dn_q8_b##BITS##_w1( \
    QS_BUF_IN(qs_i8, x_mid_q, 0), \
    QS_BUF_IN(float, x_mid_s, 1), \
    QS_BUF_IN(qs_u32, topk_ids, 2), \
    QS_BUF_IN(float, topk_w, 3), \
    QS_BUF_IN(qs_u8, w_q, 4), \
    QS_BUF_IN(qs_u8, w_ms, 5), \
    QS_BUF_IN(float, w_s, 6), \
    QS_BUF_OUT(float, y_out, 7), \
    QS_PARAM(QsRdnaHintMoeDecParams, p, 8) \
    QS_METAL_TG1_TID_ATTRS \
) { \
    qs_rdna_hint_moe_q8::moe_dn_q8_w1_body<BITS##u>(x_mid_q, x_mid_s, topk_ids, topk_w, w_q, w_ms, w_s, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
} \
QS_KERNEL qs_rdna_hint_moe_gu_dedup_q8_b##BITS##_k32( \
    QS_BUF_IN(qs_i8, x_q, 0), \
    QS_BUF_IN(float, x_s, 1), \
    QS_BUF_IN(qs_u32, uniq_ids, 2), \
    QS_BUF_IN(qs_u32, uniq_mask, 3), \
    QS_BUF_IN(qs_u32, uniq_slots, 4), \
    QS_BUF_IN(qs_u32, uniq_count, 5), \
    QS_BUF_IN(qs_u8, w_q, 6), \
    QS_BUF_IN(qs_u8, w_ms, 7), \
    QS_BUF_IN(float, w_s, 8), \
    QS_BUF_OUT(float, y_out, 9), \
    QS_PARAM(QsRdnaHintMoeDecParams, p, 10) \
    QS_METAL_TG1_TID_ATTRS \
) { \
    qs_rdna_hint_moe_q8::moe_gu_dedup_q8_k32_body<BITS##u>(x_q, x_s, uniq_ids, uniq_mask, uniq_slots, uniq_count, w_q, w_ms, w_s, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
} \
QS_KERNEL qs_rdna_hint_moe_dn_dedup_q8_b##BITS##_k32( \
    QS_BUF_IN(qs_i8, x_mid_q, 0), \
    QS_BUF_IN(float, x_mid_s, 1), \
    QS_BUF_IN(qs_u32, uniq_ids, 2), \
    QS_BUF_IN(qs_u32, uniq_mask, 3), \
    QS_BUF_IN(qs_u32, uniq_slots, 4), \
    QS_BUF_IN(qs_u32, uniq_count, 5), \
    QS_BUF_IN(float, topk_w, 6), \
    QS_BUF_IN(qs_u8, w_q, 7), \
    QS_BUF_IN(qs_u8, w_ms, 8), \
    QS_BUF_IN(float, w_s, 9), \
    QS_BUF_OUT(float, y_out, 10), \
    QS_PARAM(QsRdnaHintMoeDecParams, p, 11) \
    QS_METAL_TG1_TID_ATTRS \
) { \
    qs_rdna_hint_moe_q8::moe_dn_dedup_q8_k32_body<BITS##u>(x_mid_q, x_mid_s, uniq_ids, uniq_mask, uniq_slots, uniq_count, topk_w, w_q, w_ms, w_s, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
} \
QS_KERNEL qs_rdna_hint_moe_gu_dedup_q8_b##BITS##_r4( \
    QS_BUF_IN(qs_i8, x_q, 0), \
    QS_BUF_IN(float, x_s, 1), \
    QS_BUF_IN(qs_u32, uniq_ids, 2), \
    QS_BUF_IN(qs_u32, uniq_mask, 3), \
    QS_BUF_IN(qs_u32, uniq_slots, 4), \
    QS_BUF_IN(qs_u32, uniq_count, 5), \
    QS_BUF_IN(qs_u8, w_q, 6), \
    QS_BUF_IN(qs_u8, w_ms, 7), \
    QS_BUF_IN(float, w_s, 8), \
    QS_BUF_OUT(float, y_out, 9), \
    QS_PARAM(QsRdnaHintMoeDecParams, p, 10) \
    QS_METAL_TG1_TID_ATTRS \
) { \
    qs_rdna_hint_moe_q8::moe_gu_dedup_q8_r4_body<BITS##u>(x_q, x_s, uniq_ids, uniq_mask, uniq_slots, uniq_count, w_q, w_ms, w_s, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
}

QS_DEFINE_MOE_DEC_Q8_KERNELS(2)
QS_DEFINE_MOE_DEC_Q8_KERNELS(3)
QS_DEFINE_MOE_DEC_Q8_KERNELS(4)
QS_DEFINE_MOE_DEC_Q8_KERNELS(5)
QS_DEFINE_MOE_DEC_Q8_KERNELS(6)
QS_DEFINE_MOE_DEC_Q8_KERNELS(8)
#undef QS_DEFINE_MOE_DEC_Q8_KERNELS

#endif // QS_RDNA_SUDOT4
