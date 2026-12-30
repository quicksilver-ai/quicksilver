// SPDX-License-Identifier: Apache-2.0
// Unified AMD RDNA HINT{2,3,4,5,6,8} Decode/Verify Routed MoE (`M = 1..8`, `K % 256 == 0`).
//
// Consumes stacked 3D expert banks matching live `OpensourceWTF` HF headers:
//   - `gate_up_proj`: `U8/I8 [E, N_gu, K*B/8]`, `mscales U8 [E, N_gu, (K/256)*M_B]`, `scales F32 [E, N_gu, K/256]`
//   - `down_proj`:    `U8/I8 [E, N_dn, I*B/8]`, `mscales U8 [E, N_dn, (I/256)*M_B]`, `scales F32 [E, N_dn, I/256]`
//
// Reduction order matches `qs_rdna_hint_gemv.qk.hpp` (`dot16_4x4_f32` + `reduce16_f32`):
//   - 0-ULP `M=1 == M=2..8` row invariance.
//   - `down_proj` accumulates the 8 routed experts in fixed ascending slot order `s = 0..top_k-1`
//     (`acc = fma(y_s, topk_w[m*top_k + s], acc)` from `+0.0f`; zero float atomics).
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

namespace qs_rdna_hint_moe {

using qs_rdna_hint_dec::dot16_4x4_f32;
using qs_rdna_hint_dec::reduce16_f32;
using qs_rdna_hint_dec::LoadDecode16;
using qs_rdna_hint_dec::row_bytes_codes;
using qs_rdna_hint_dec::row_bytes_mscales;
#if defined(__HIP__) && defined(__AMDGCN__)
using qs_rdna_hint_dec::qs_f4;
using qs_rdna_hint_dec::qs_u4;
#endif

// Stage 1 (`gate_up_proj`):
//   Launch: `tg_x = 128` (8 output rows/WG), `grid_x = ceil(N / 8) * (M * top_k)`
//   Writes `y_out[(m * top_k + s) * y_stride + n]`.
template <qs_u32 Bits, qs_u32 RowsPerWg = 8u>
QS_FUNC QS_FORCEINLINE void moe_gu_body(
    QS_GLOBAL_CONST_PTR(float) x_rot,
    QS_GLOBAL_CONST_PTR(qs_u32) topk_ids,
    QS_GLOBAL_CONST_PTR(qs_u8) w_q,
    QS_GLOBAL_CONST_PTR(qs_u8) w_ms,
    QS_GLOBAL_CONST_PTR(float) w_s,
    QS_GLOBAL_PTR(float) y_out,
    const QsRdnaHintMoeDecParams& p,
    qs_u32 tgid,
    qs_u32 tid
) {
    const qs_u32 n_tiles = (p.N + RowsPerWg - 1u) / RowsPerWg;
    const qs_u32 total_slots = p.M * p.top_k;
    if (n_tiles == 0u || total_slots == 0u || p.K == 0u) return;

    const qs_u32 slot = tgid / n_tiles;
    const qs_u32 tile_n = tgid - slot * n_tiles;
    if (slot >= total_slots) return;

    const qs_u32 row_in_wg = tid >> 4u;
    const qs_u32 lk = tid & 15u;
    const qs_u32 n = tile_n * RowsPerWg + row_in_wg;
    if (n >= p.N) return;

    const qs_u32 m = slot / p.top_k;
    const qs_u32 exp_id = topk_ids[slot];
    const qs_u32 n_blk = p.K >> 8u;
    const qs_u64 row_idx = (qs_u64)exp_id * (qs_u64)p.N + (qs_u64)n;

    QS_GLOBAL_CONST_PTR(qs_u8) w_row = w_q + row_idx * row_bytes_codes<Bits>(p.K);
    QS_GLOBAL_CONST_PTR(qs_u8) ms_row = (Bits == 8u) ? (QS_GLOBAL_CONST_PTR(qs_u8))0
        : (w_ms + row_idx * row_bytes_mscales<Bits>(p.K));
    QS_GLOBAL_CONST_PTR(float) s_row = w_s + row_idx * (qs_u64)n_blk;
    QS_GLOBAL_CONST_PTR(float) x_row = x_rot + (qs_u64)m * (qs_u64)p.x_stride;

    float acc = 0.0f;
    for (qs_u32 g = 0u; g < n_blk; ++g) {
        float w[16];
        LoadDecode16<Bits>::run(w_row, ms_row, g, lk, w);
        const float part = dot16_4x4_f32(w, x_row + (qs_u64)(g * 256u + lk * 16u));
        acc = qs_fma(part, s_row[g], acc);
    }
    const float sum = reduce16_f32(acc);
    if (lk == 0u) {
        y_out[(qs_u64)slot * (qs_u64)p.y_stride + (qs_u64)n] = sum;
    }
}

// Stage 2 (`down_proj` + deterministic weighted combine across `s = 0..top_k-1`):
//   Launch: `tg_x = 128` (8 output rows/WG), `grid_x = ceil(N / 8) * M`
//   Reads `x_mid_rot[(m * top_k + s) * x_stride + k]`, writes `y_out[m * y_stride + n]`.
template <qs_u32 Bits, qs_u32 RowsPerWg = 8u>
QS_FUNC QS_FORCEINLINE void moe_dn_body(
    QS_GLOBAL_CONST_PTR(float) x_mid_rot,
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
        QS_GLOBAL_CONST_PTR(float) x_row = x_mid_rot + (qs_u64)slot * (qs_u64)p.x_stride;

        float acc = 0.0f;
        for (qs_u32 g = 0u; g < n_blk; ++g) {
            float w[16];
            LoadDecode16<Bits>::run(w_row, ms_row, g, lk, w);
            const float part = dot16_4x4_f32(w, x_row + (qs_u64)(g * 256u + lk * 16u));
            acc = qs_fma(part, s_row[g], acc);
        }
        const float expert_sum = reduce16_f32(acc);
        combined = qs_fma(expert_sum, rw, combined);
    }
    if (lk == 0u) {
        y_out[(qs_u64)m * (qs_u64)p.y_stride + (qs_u64)n] = combined;
    }
}

} // namespace qs_rdna_hint_moe

#define QS_DEFINE_MOE_DEC_KERNELS(BITS) \
QS_KERNEL qs_rdna_hint_moe_gu_b##BITS##_f32( \
    QS_BUF_IN(float, x_rot, 0), \
    QS_BUF_IN(qs_u32, topk_ids, 1), \
    QS_BUF_IN(qs_u8, w_q, 2), \
    QS_BUF_IN(qs_u8, w_ms, 3), \
    QS_BUF_IN(float, w_s, 4), \
    QS_BUF_OUT(float, y_out, 5), \
    QS_PARAM(QsRdnaHintMoeDecParams, p, 6) \
    QS_METAL_TG1_TID_ATTRS \
) { \
    qs_rdna_hint_moe::moe_gu_body<BITS##u>(x_rot, topk_ids, w_q, w_ms, w_s, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
} \
QS_KERNEL qs_rdna_hint_moe_dn_b##BITS##_f32( \
    QS_BUF_IN(float, x_mid_rot, 0), \
    QS_BUF_IN(qs_u32, topk_ids, 1), \
    QS_BUF_IN(float, topk_w, 2), \
    QS_BUF_IN(qs_u8, w_q, 3), \
    QS_BUF_IN(qs_u8, w_ms, 4), \
    QS_BUF_IN(float, w_s, 5), \
    QS_BUF_OUT(float, y_out, 6), \
    QS_PARAM(QsRdnaHintMoeDecParams, p, 7) \
    QS_METAL_TG1_TID_ATTRS \
) { \
    qs_rdna_hint_moe::moe_dn_body<BITS##u>(x_mid_rot, topk_ids, topk_w, w_q, w_ms, w_s, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
}

QS_DEFINE_MOE_DEC_KERNELS(2)
QS_DEFINE_MOE_DEC_KERNELS(3)
QS_DEFINE_MOE_DEC_KERNELS(4)
QS_DEFINE_MOE_DEC_KERNELS(5)
QS_DEFINE_MOE_DEC_KERNELS(6)
QS_DEFINE_MOE_DEC_KERNELS(8)
#undef QS_DEFINE_MOE_DEC_KERNELS

// Dedicated 1-wave (`RowsPerWg = 2`, `tg_x = 32`) decode variants: 4x more WGs on `moe_dn` (`1024` WGs on 40 CUs)
// and 0-ULP bit-identical reduction order to `RowsPerWg = 8`.
#define QS_DEFINE_MOE_DEC_W1_KERNELS(BITS) \
QS_KERNEL qs_rdna_hint_moe_gu_b##BITS##_w1_f32( \
    QS_BUF_IN(float, x_rot, 0), \
    QS_BUF_IN(qs_u32, topk_ids, 1), \
    QS_BUF_IN(qs_u8, w_q, 2), \
    QS_BUF_IN(qs_u8, w_ms, 3), \
    QS_BUF_IN(float, w_s, 4), \
    QS_BUF_OUT(float, y_out, 5), \
    QS_PARAM(QsRdnaHintMoeDecParams, p, 6) \
    QS_METAL_TG1_TID_ATTRS \
) { \
    qs_rdna_hint_moe::moe_gu_body<BITS##u, 2u>(x_rot, topk_ids, w_q, w_ms, w_s, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
} \
QS_KERNEL qs_rdna_hint_moe_dn_b##BITS##_w1_f32( \
    QS_BUF_IN(float, x_mid_rot, 0), \
    QS_BUF_IN(qs_u32, topk_ids, 1), \
    QS_BUF_IN(float, topk_w, 2), \
    QS_BUF_IN(qs_u8, w_q, 3), \
    QS_BUF_IN(qs_u8, w_ms, 4), \
    QS_BUF_IN(float, w_s, 5), \
    QS_BUF_OUT(float, y_out, 6), \
    QS_PARAM(QsRdnaHintMoeDecParams, p, 7) \
    QS_METAL_TG1_TID_ATTRS \
) { \
    qs_rdna_hint_moe::moe_dn_body<BITS##u, 2u>(x_mid_rot, topk_ids, topk_w, w_q, w_ms, w_s, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
}

QS_DEFINE_MOE_DEC_W1_KERNELS(2)
QS_DEFINE_MOE_DEC_W1_KERNELS(3)
QS_DEFINE_MOE_DEC_W1_KERNELS(4)
QS_DEFINE_MOE_DEC_W1_KERNELS(5)
QS_DEFINE_MOE_DEC_W1_KERNELS(6)
QS_DEFINE_MOE_DEC_W1_KERNELS(8)
#undef QS_DEFINE_MOE_DEC_W1_KERNELS

// Deduplicated `M = 2..4` Verify Routed MoE Gate+Up (`RowsPerWg = 2, tg_x = 32`):
// Consumes `qs_fusion_moe_dedup_u32` (`uniq_ids`, `uniq_mask`, `uniq_slots`, `uniq_count`),
// reading each shared expert's weights ONCE across all tokens in `0..M-1` (0-ULP bit-identical
// to `moe_gu_body`, cuts verify MoE gate+up DRAM by 35-50%!).
namespace qs_rdna_hint_moe {

template <qs_u32 Bits>
QS_FUNC QS_FORCEINLINE void moe_gu_dedup_m4_body(
    QS_GLOBAL_CONST_PTR(float) x_rot,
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
    constexpr qs_u32 RowsPerWg = 2u;
    const qs_u32 n_tiles = (p.N + RowsPerWg - 1u) / RowsPerWg;
    if (n_tiles == 0u || p.K == 0u) return;

    const qs_u32 u = tgid / n_tiles;
    const qs_u32 tile_n = tgid - u * n_tiles;
    if (u >= uniq_count[0]) return;

    const qs_u32 row_in_wg = tid >> 4u;
    const qs_u32 lk = tid & 15u;
    const qs_u32 n = tile_n * RowsPerWg + row_in_wg;
    if (n >= p.N) return;

    const qs_u32 exp_id = uniq_ids[u];
    const qs_u32 mask = uniq_mask[u];
    const qs_u32 slots_nib = uniq_slots[u];
    if (mask == 0u) return;

    const qs_u32 n_blk = p.K >> 8u;
    const qs_u64 row_idx = (qs_u64)exp_id * (qs_u64)p.N + (qs_u64)n;
    QS_GLOBAL_CONST_PTR(qs_u8) w_row = w_q + row_idx * row_bytes_codes<Bits>(p.K);
    QS_GLOBAL_CONST_PTR(qs_u8) ms_row = (Bits == 8u) ? (QS_GLOBAL_CONST_PTR(qs_u8))0
        : (w_ms + row_idx * row_bytes_mscales<Bits>(p.K));
    QS_GLOBAL_CONST_PTR(float) s_row = w_s + row_idx * (qs_u64)n_blk;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (qs_u32 g = 0u; g < n_blk; ++g) {
        float w[16];
        LoadDecode16<Bits>::run(w_row, ms_row, g, lk, w);
        const float ws = s_row[g];
        const qs_u64 col = (qs_u64)(g * 256u + lk * 16u);
        if ((mask & 1u) != 0u) a0 = qs_fma(dot16_4x4_f32(w, x_rot + 0ull * (qs_u64)p.x_stride + col), ws, a0);
        if ((mask & 2u) != 0u) a1 = qs_fma(dot16_4x4_f32(w, x_rot + 1ull * (qs_u64)p.x_stride + col), ws, a1);
        if ((mask & 4u) != 0u) a2 = qs_fma(dot16_4x4_f32(w, x_rot + 2ull * (qs_u64)p.x_stride + col), ws, a2);
        if ((mask & 8u) != 0u) a3 = qs_fma(dot16_4x4_f32(w, x_rot + 3ull * (qs_u64)p.x_stride + col), ws, a3);
    }
    if ((mask & 1u) != 0u) {
        const float s0 = reduce16_f32(a0);
        if (lk == 0u) {
            const qs_u32 slot = 0u * p.top_k + (slots_nib & 0xFu);
            y_out[(qs_u64)slot * (qs_u64)p.y_stride + (qs_u64)n] = s0;
        }
    }
    if ((mask & 2u) != 0u) {
        const float s1 = reduce16_f32(a1);
        if (lk == 0u) {
            const qs_u32 slot = 1u * p.top_k + ((slots_nib >> 4u) & 0xFu);
            y_out[(qs_u64)slot * (qs_u64)p.y_stride + (qs_u64)n] = s1;
        }
    }
    if ((mask & 4u) != 0u) {
        const float s2 = reduce16_f32(a2);
        if (lk == 0u) {
            const qs_u32 slot = 2u * p.top_k + ((slots_nib >> 8u) & 0xFu);
            y_out[(qs_u64)slot * (qs_u64)p.y_stride + (qs_u64)n] = s2;
        }
    }
    if ((mask & 8u) != 0u) {
        const float s3 = reduce16_f32(a3);
        if (lk == 0u) {
            const qs_u32 slot = 3u * p.top_k + ((slots_nib >> 12u) & 0xFu);
            y_out[(qs_u64)slot * (qs_u64)p.y_stride + (qs_u64)n] = s3;
        }
    }
}

} // namespace qs_rdna_hint_moe

#define QS_DEFINE_MOE_GU_DEDUP_M4(BITS) \
QS_KERNEL qs_rdna_hint_moe_gu_dedup_b##BITS##_w1_f32( \
    QS_BUF_IN(float, x_rot, 0), \
    QS_BUF_IN(qs_u32, uniq_ids, 1), \
    QS_BUF_IN(qs_u32, uniq_mask, 2), \
    QS_BUF_IN(qs_u32, uniq_slots, 3), \
    QS_BUF_IN(qs_u32, uniq_count, 4), \
    QS_BUF_IN(qs_u8, w_q, 5), \
    QS_BUF_IN(qs_u8, w_ms, 6), \
    QS_BUF_IN(float, w_s, 7), \
    QS_BUF_OUT(float, y_out, 8), \
    QS_PARAM(QsRdnaHintMoeDecParams, p, 9) \
    QS_METAL_TG1_TID_ATTRS \
) { \
    qs_rdna_hint_moe::moe_gu_dedup_m4_body<BITS##u>(x_rot, uniq_ids, uniq_mask, uniq_slots, uniq_count, w_q, w_ms, w_s, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
}

QS_DEFINE_MOE_GU_DEDUP_M4(2)
QS_DEFINE_MOE_GU_DEDUP_M4(3)
QS_DEFINE_MOE_GU_DEDUP_M4(4)
QS_DEFINE_MOE_GU_DEDUP_M4(5)
QS_DEFINE_MOE_GU_DEDUP_M4(6)
QS_DEFINE_MOE_GU_DEDUP_M4(8)
#undef QS_DEFINE_MOE_GU_DEDUP_M4

// ===========================================================================
// Native RDNA3.5/4 `v_dot4_i32_iu8` (`W8A8` `I8-H256-B256F`) MoE Decode/Verify!
// ===========================================================================
#if defined(QS_RDNA_SUDOT4)

namespace qs_rdna_hint_moe_q8 {

using qs_rdna_hint_dec::sdot4_16_vec;
using qs_rdna_hint_dec::sdot4_16;
using qs_rdna_hint_dec::shfl_xor_i32;
using qs_rdna_hint_dec::reduce16_i32;
using qs_rdna_hint_dec::reduce16_i32_x4;
using qs_rdna_hint_dec::LoadPack16;

template <qs_u32 Bits, qs_u32 RowsPerWg>
QS_FUNC QS_FORCEINLINE void moe_gu_q8_body(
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
    const qs_u32 n_tiles = (p.N + RowsPerWg - 1u) / RowsPerWg;
    const qs_u32 total_slots = p.M * p.top_k;
    if (n_tiles == 0u || total_slots == 0u || p.K == 0u) return;

    const qs_u32 slot = tgid / n_tiles;
    const qs_u32 tile_n = tgid - slot * n_tiles;
    if (slot >= total_slots) return;

    const qs_u32 row_in_wg = tid >> 4u;
    const qs_u32 lk = tid & 15u;
    const qs_u32 n = tile_n * RowsPerWg + row_in_wg;
    if (n >= p.N) return;

    const qs_u32 m = slot / p.top_k;
    const qs_u32 exp_id = topk_ids[slot];
    const qs_u32 n_blk = p.K >> 8u;
    const qs_u64 row_idx = (qs_u64)exp_id * (qs_u64)p.N + (qs_u64)n;

    QS_GLOBAL_CONST_PTR(qs_u8) w_row = w_q + row_idx * qs_rdna_hint_moe::row_bytes_codes<Bits>(p.K);
    QS_GLOBAL_CONST_PTR(qs_u8) ms_row = (Bits == 8u) ? (QS_GLOBAL_CONST_PTR(qs_u8))0
        : (w_ms + row_idx * qs_rdna_hint_moe::row_bytes_mscales<Bits>(p.K));
    QS_GLOBAL_CONST_PTR(float) s_row = w_s + row_idx * (qs_u64)n_blk;
    QS_GLOBAL_CONST_PTR(qs_i8) x_row = x_q + (qs_u64)m * (qs_u64)p.x_stride;
    QS_GLOBAL_CONST_PTR(float) xs_row = x_s + (qs_u64)m * (qs_u64)n_blk;

    float acc = 0.0f;
    for (qs_u32 g = 0u; g < n_blk; ++g) {
        qs_u32 w4[4];
        LoadPack16<Bits>::run(w_row, ms_row, g, lk, w4);
        const qs_i32 dot = reduce16_i32(sdot4_16(w4, x_row + (qs_u64)(g * 256u + lk * 16u)));
        if (lk == 0u) {
            acc = qs_fma((float)dot, xs_row[g] * s_row[g], acc);
        }
    }
    if (lk == 0u) {
        y_out[(qs_u64)slot * (qs_u64)p.y_stride + (qs_u64)n] = acc;
    }
}

template <qs_u32 Bits, qs_u32 RowsPerWg>
QS_FUNC QS_FORCEINLINE void moe_dn_q8_body(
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
    const qs_u64 c_stride = qs_rdna_hint_moe::row_bytes_codes<Bits>(p.K);
    const qs_u64 m_stride = qs_rdna_hint_moe::row_bytes_mscales<Bits>(p.K);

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
            // Stagger block memory reads by `n & 1` to eliminate 256B/512B power-of-2 bank aliasing,
            // then fold in exact ascending `(g=0, g=1)` FMA order from `+0.0f` for 0-ULP bit-exactness!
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

// Bank-conflict-free 64-thread (`4 x 16` staggered K-stripes, 1 row/WG) MoE Gate+Up (`M=1..8`)
// AND deduplicated `M=2..4` MoE Gate+Up (reads each unique expert ONCE across `M=2..4` verify tokens!).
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

    QS_GLOBAL_CONST_PTR(qs_u8) w_row = w_q + row_idx * qs_rdna_hint_moe::row_bytes_codes<Bits>(p.K);
    QS_GLOBAL_CONST_PTR(qs_u8) ms_row = (Bits == 8u) ? (QS_GLOBAL_CONST_PTR(qs_u8))0
        : (w_ms + row_idx * qs_rdna_hint_moe::row_bytes_mscales<Bits>(p.K));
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

template <qs_u32 Bits>
QS_FUNC QS_FORCEINLINE void moe_gu_dedup_q8_k64_body(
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
    if (p.N == 0u || p.K == 0u) return;
    const qs_u32 u = tgid / p.N;
    const qs_u32 n = tgid - u * p.N;
    if (u >= uniq_count[0]) return;

    const qs_u32 grp = ((tid >> 4u) + n) & 3u;
    const qs_u32 lk = tid & 15u;
    const qs_u32 exp_id = uniq_ids[u];
    const qs_u32 mask = uniq_mask[u];
    const qs_u32 slots_nib = uniq_slots[u];
    const qs_u32 n_blk = p.K >> 8u;
    const qs_u64 row_idx = (qs_u64)exp_id * (qs_u64)p.N + (qs_u64)n;

    QS_GLOBAL_CONST_PTR(qs_u8) w_row = w_q + row_idx * qs_rdna_hint_moe::row_bytes_codes<Bits>(p.K);
    QS_GLOBAL_CONST_PTR(qs_u8) ms_row = (Bits == 8u) ? (QS_GLOBAL_CONST_PTR(qs_u8))0
        : (w_ms + row_idx * qs_rdna_hint_moe::row_bytes_mscales<Bits>(p.K));
    QS_GLOBAL_CONST_PTR(float) s_row = w_s + row_idx * (qs_u64)n_blk;

    const bool m0 = (mask & 1u) != 0u;
    const bool m1 = (mask & 2u) != 0u;
    const bool m2 = (mask & 4u) != 0u;
    const bool m3 = (mask & 8u) != 0u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (qs_u32 g = grp; g < n_blk; g += 4u) {
        qs_u32 w4[4];
        LoadPack16<Bits>::run(w_row, ms_row, g, lk, w4);
        const qs_u64 col = (qs_u64)(g * 256u + lk * 16u);
        const qs_rdna_hint_moe::qs_u4 xv0 = m0 ? *reinterpret_cast<const qs_rdna_hint_moe::qs_u4*>(x_q + 0ull * (qs_u64)p.x_stride + col) : qs_rdna_hint_moe::qs_u4{0u,0u,0u,0u};
        const qs_rdna_hint_moe::qs_u4 xv1 = m1 ? *reinterpret_cast<const qs_rdna_hint_moe::qs_u4*>(x_q + 1ull * (qs_u64)p.x_stride + col) : qs_rdna_hint_moe::qs_u4{0u,0u,0u,0u};
        const qs_rdna_hint_moe::qs_u4 xv2 = m2 ? *reinterpret_cast<const qs_rdna_hint_moe::qs_u4*>(x_q + 2ull * (qs_u64)p.x_stride + col) : qs_rdna_hint_moe::qs_u4{0u,0u,0u,0u};
        const qs_rdna_hint_moe::qs_u4 xv3 = m3 ? *reinterpret_cast<const qs_rdna_hint_moe::qs_u4*>(x_q + 3ull * (qs_u64)p.x_stride + col) : qs_rdna_hint_moe::qs_u4{0u,0u,0u,0u};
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

    QS_SHARED(float, s_part, 16);
    if (lk == 0u) {
        s_part[grp * 4u + 0u] = a0;
        s_part[grp * 4u + 1u] = a1;
        s_part[grp * 4u + 2u] = a2;
        s_part[grp * 4u + 3u] = a3;
    }
    QS_BARRIER_TG();
    if (tid < 4u && ((mask >> tid) & 1u) != 0u) {
        const qs_u32 slot = tid * p.top_k + ((slots_nib >> (tid * 4u)) & 0xFu);
        const float sum = (s_part[0u + tid] + s_part[4u + tid]) + (s_part[8u + tid] + s_part[12u + tid]);
        y_out[(qs_u64)slot * (qs_u64)p.y_stride + (qs_u64)n] = sum;
    }
}

// Zero-LDS, zero-barrier deduplicated `M = 1..4` MoE Gate+Up (`tg_x = 32`, `grid_x = (M * top_k) * N`):
//   - 1 wave32 per `(u, n)` output row (`8,192` WGs at `M=1`, `~20,000` active WGs at `M=4`):
//     saturates ALL 64 CUs on R9700 AND ALL 40 CUs on Halo with 0 LDS and 0 barriers!
//   - Half-wave 0 and half-wave 1 process even/odd 256-blocks in parallel (`n & 1` bank-staggered),
//     combining via 1 `QS_SHFL_XOR_F32(..., 16u)`.
//   - Uniform fast 1-token path when `(mask & (mask - 1u)) == 0u` (~65% of verify experts).
//   - 0-ULP bit-identical `M=1 == M=2 == M=3 == M=4`!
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
    const qs_u64 c_stride = qs_rdna_hint_moe::row_bytes_codes<Bits>(p.K);
    const qs_u64 m_stride = qs_rdna_hint_moe::row_bytes_mscales<Bits>(p.K);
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
            const qs_rdna_hint_moe::qs_u4 xv0 = m0 ? *reinterpret_cast<const qs_rdna_hint_moe::qs_u4*>(x_q + 0ull * (qs_u64)p.x_stride + col) : qs_rdna_hint_moe::qs_u4{0u,0u,0u,0u};
            const qs_rdna_hint_moe::qs_u4 xv1 = m1 ? *reinterpret_cast<const qs_rdna_hint_moe::qs_u4*>(x_q + 1ull * (qs_u64)p.x_stride + col) : qs_rdna_hint_moe::qs_u4{0u,0u,0u,0u};
            const qs_rdna_hint_moe::qs_u4 xv2 = m2 ? *reinterpret_cast<const qs_rdna_hint_moe::qs_u4*>(x_q + 2ull * (qs_u64)p.x_stride + col) : qs_rdna_hint_moe::qs_u4{0u,0u,0u,0u};
            const qs_rdna_hint_moe::qs_u4 xv3 = m3 ? *reinterpret_cast<const qs_rdna_hint_moe::qs_u4*>(x_q + 3ull * (qs_u64)p.x_stride + col) : qs_rdna_hint_moe::qs_u4{0u,0u,0u,0u};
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
//   - Half-wave 0 (`tid 0..15`) and half-wave 1 (`tid 16..31`) read `g = 0` and `g = 1` SIMULTANEOUSLY
//     with `n & 1` bank-staggering, then combine via 1 `shfl_xor_i32(..., 16u)`!
//   - Loops `u = 0..uniq_count[0]-1` (ascending `exp_id` order) inside 1 WG, loading each unique expert's
//     `down_proj` row ONCE across all active verify tokens (`M = 1..4`), accumulating directly in `c0..c3` VGPRs!
//   - Zero intermediate `y_pair` memory, zero combine dispatch, 0-ULP bit-identical `M=1 == M=2 == M=3 == M=4`!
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
    const qs_u64 c_stride = qs_rdna_hint_moe::row_bytes_codes<Bits>(512u);
    const qs_u64 m_stride = qs_rdna_hint_moe::row_bytes_mscales<Bits>(512u);
    const qs_u32 n_uniq = uniq_count[0];
    const qs_u64 col_off = (qs_u64)(g_lane * 256u + lk * 16u);
    const bool g0_is_me = (g_lane == 0u);

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    for (qs_u32 u = 0u; u < n_uniq; ++u) {
        const qs_u32 exp_id = uniq_ids[u];
        const qs_u32 mask = uniq_mask[u];
        const qs_u32 slots_nib = uniq_slots[u];
        const qs_u64 row_idx = (qs_u64)exp_id * (qs_u64)p.N + (qs_u64)n;

        qs_u32 w4[4];
        LoadPack16<Bits>::run(
            w_q + row_idx * c_stride,
            (Bits == 8u) ? (QS_GLOBAL_CONST_PTR(qs_u8))0 : (w_ms + row_idx * m_stride),
            g_lane, lk, w4
        );

        const bool m0 = (mask & 1u) != 0u;
        const bool m1 = (mask & 2u) != 0u;
        const bool m2 = (mask & 4u) != 0u;
        const bool m3 = (mask & 8u) != 0u;

        const qs_u32 s0 = 0u * p.top_k + (slots_nib & 0xFu);
        const qs_u32 s1 = 1u * p.top_k + ((slots_nib >> 4u) & 0xFu);
        const qs_u32 s2 = 2u * p.top_k + ((slots_nib >> 8u) & 0xFu);
        const qs_u32 s3 = 3u * p.top_k + ((slots_nib >> 12u) & 0xFu);

        const qs_rdna_hint_moe::qs_u4 xv0 = m0 ? *reinterpret_cast<const qs_rdna_hint_moe::qs_u4*>(x_mid_q + (qs_u64)s0 * (qs_u64)p.x_stride + col_off) : qs_rdna_hint_moe::qs_u4{0u,0u,0u,0u};
        const qs_rdna_hint_moe::qs_u4 xv1 = m1 ? *reinterpret_cast<const qs_rdna_hint_moe::qs_u4*>(x_mid_q + (qs_u64)s1 * (qs_u64)p.x_stride + col_off) : qs_rdna_hint_moe::qs_u4{0u,0u,0u,0u};
        const qs_rdna_hint_moe::qs_u4 xv2 = m2 ? *reinterpret_cast<const qs_rdna_hint_moe::qs_u4*>(x_mid_q + (qs_u64)s2 * (qs_u64)p.x_stride + col_off) : qs_rdna_hint_moe::qs_u4{0u,0u,0u,0u};
        const qs_rdna_hint_moe::qs_u4 xv3 = m3 ? *reinterpret_cast<const qs_rdna_hint_moe::qs_u4*>(x_mid_q + (qs_u64)s3 * (qs_u64)p.x_stride + col_off) : qs_rdna_hint_moe::qs_u4{0u,0u,0u,0u};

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
QS_KERNEL qs_rdna_hint_moe_gu_dedup_q8_b##BITS##_k64( \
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
    qs_rdna_hint_moe_q8::moe_gu_dedup_q8_k64_body<BITS##u>(x_q, x_s, uniq_ids, uniq_mask, uniq_slots, uniq_count, w_q, w_ms, w_s, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
} \
QS_KERNEL qs_rdna_hint_moe_gu_q8_b##BITS##_w1( \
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
    qs_rdna_hint_moe_q8::moe_gu_q8_body<BITS##u, 2u>(x_q, x_s, topk_ids, w_q, w_ms, w_s, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
} \
QS_KERNEL qs_rdna_hint_moe_gu_q8_b##BITS##_f32( \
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
    qs_rdna_hint_moe_q8::moe_gu_q8_body<BITS##u, 8u>(x_q, x_s, topk_ids, w_q, w_ms, w_s, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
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
    qs_rdna_hint_moe_q8::moe_dn_q8_body<BITS##u, 2u>(x_mid_q, x_mid_s, topk_ids, topk_w, w_q, w_ms, w_s, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
} \
QS_KERNEL qs_rdna_hint_moe_dn_q8_b##BITS##_f32( \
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
    qs_rdna_hint_moe_q8::moe_dn_q8_body<BITS##u, 8u>(x_mid_q, x_mid_s, topk_ids, topk_w, w_q, w_ms, w_s, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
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
}

QS_DEFINE_MOE_DEC_Q8_KERNELS(2)
QS_DEFINE_MOE_DEC_Q8_KERNELS(3)
QS_DEFINE_MOE_DEC_Q8_KERNELS(4)
QS_DEFINE_MOE_DEC_Q8_KERNELS(5)
QS_DEFINE_MOE_DEC_Q8_KERNELS(6)
QS_DEFINE_MOE_DEC_Q8_KERNELS(8)
#undef QS_DEFINE_MOE_DEC_Q8_KERNELS

#endif // QS_RDNA_SUDOT4
