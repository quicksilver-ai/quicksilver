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

#include "qs_kernel.h"
#include "qs_hint_v2_decode.qkh.hpp"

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

QS_FUNC QS_FORCEINLINE float dot16_4x4_f32(const float (&w)[16], QS_GLOBAL_CONST_PTR(float) x) {
    float d0 = 0.0f;
    float d1 = 0.0f;
    float d2 = 0.0f;
    float d3 = 0.0f;
    d0 = qs_fma(w[0], x[0], d0);
    d1 = qs_fma(w[4], x[4], d1);
    d2 = qs_fma(w[8], x[8], d2);
    d3 = qs_fma(w[12], x[12], d3);

    d0 = qs_fma(w[1], x[1], d0);
    d1 = qs_fma(w[5], x[5], d1);
    d2 = qs_fma(w[9], x[9], d2);
    d3 = qs_fma(w[13], x[13], d3);

    d0 = qs_fma(w[2], x[2], d0);
    d1 = qs_fma(w[6], x[6], d1);
    d2 = qs_fma(w[10], x[10], d2);
    d3 = qs_fma(w[14], x[14], d3);

    d0 = qs_fma(w[3], x[3], d0);
    d1 = qs_fma(w[7], x[7], d1);
    d2 = qs_fma(w[11], x[11], d2);
    d3 = qs_fma(w[15], x[15], d3);

    return (d0 + d1) + (d2 + d3);
}

QS_FUNC QS_FORCEINLINE float reduce16_f32(float v) {
    v = v + QS_SHFL_XOR_F32(v, 1u);
    v = v + QS_SHFL_XOR_F32(v, 2u);
    v = v + QS_SHFL_XOR_F32(v, 4u);
    v = v + QS_SHFL_XOR_F32(v, 8u);
    return v;
}

template <qs_u32 Bits>
struct LoadDecode16 {
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_GLOBAL_CONST_PTR(qs_u8) w_row,
        QS_GLOBAL_CONST_PTR(qs_u8) ms_row,
        qs_u32 blk,
        qs_u32 lk,
        float (&w)[16]
    ) {
        const qs_u64 c_off = (qs_u64)blk * (qs_u64)qs_hint_v2::QsHintV2Decoder<Bits>::kBlockBytes;
        const qs_u64 m_off = (qs_u64)blk * (qs_u64)qs_hint_v2::QsHintV2Decoder<Bits>::kMscalesBytes;
        qs_hint_v2::decode16_canonical<Bits>(w_row + c_off, ms_row + m_off, lk, w);
    }
};

template <>
struct LoadDecode16<8u> {
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_GLOBAL_CONST_PTR(qs_u8) w_row,
        QS_GLOBAL_CONST_PTR(qs_u8) ms_row,
        qs_u32 blk,
        qs_u32 lk,
        float (&w)[16]
    ) {
        (void)ms_row;
        QS_GLOBAL_CONST_PTR(qs_u32) p32 = (QS_GLOBAL_CONST_PTR(qs_u32))(w_row + (qs_u64)blk * 256ull + (qs_u64)lk * 16ull);
        const qs_u32 u0 = p32[0];
        const qs_u32 u1 = p32[1];
        const qs_u32 u2 = p32[2];
        const qs_u32 u3 = p32[3];
        w[0]  = (float)(qs_i8)(u0 & 0xFFu);
        w[1]  = (float)(qs_i8)((u0 >> 8u) & 0xFFu);
        w[2]  = (float)(qs_i8)((u0 >> 16u) & 0xFFu);
        w[3]  = (float)(qs_i8)(u0 >> 24u);
        w[4]  = (float)(qs_i8)(u1 & 0xFFu);
        w[5]  = (float)(qs_i8)((u1 >> 8u) & 0xFFu);
        w[6]  = (float)(qs_i8)((u1 >> 16u) & 0xFFu);
        w[7]  = (float)(qs_i8)(u1 >> 24u);
        w[8]  = (float)(qs_i8)(u2 & 0xFFu);
        w[9]  = (float)(qs_i8)((u2 >> 8u) & 0xFFu);
        w[10] = (float)(qs_i8)((u2 >> 16u) & 0xFFu);
        w[11] = (float)(qs_i8)(u2 >> 24u);
        w[12] = (float)(qs_i8)(u3 & 0xFFu);
        w[13] = (float)(qs_i8)((u3 >> 8u) & 0xFFu);
        w[14] = (float)(qs_i8)((u3 >> 16u) & 0xFFu);
        w[15] = (float)(qs_i8)(u3 >> 24u);
    }
};

template <qs_u32 Bits>
QS_FUNC QS_FORCEINLINE qs_u64 row_bytes_codes(qs_u32 K) {
    return (qs_u64)(K >> 8u) * (qs_u64)((Bits == 8u) ? 256u : (Bits * 32u));
}

template <qs_u32 Bits>
QS_FUNC QS_FORCEINLINE qs_u64 row_bytes_mscales(qs_u32 K) {
    return (Bits == 8u) ? 0ull : ((qs_u64)(K >> 8u) * (qs_u64)((Bits == 2u) ? 20u : 16u));
}

// Stage 1 (`gate_up_proj`):
//   Launch: `tg_x = 128` (8 output rows/WG), `grid_x = ceil(N / 8) * (M * top_k)`
//   Writes `y_out[(m * top_k + s) * y_stride + n]`.
template <qs_u32 Bits>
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
    const qs_u32 n_tiles = (p.N + 7u) >> 3u;
    const qs_u32 total_slots = p.M * p.top_k;
    if (n_tiles == 0u || total_slots == 0u || p.K == 0u) return;

    const qs_u32 slot = tgid / n_tiles;
    const qs_u32 tile_n = tgid - slot * n_tiles;
    if (slot >= total_slots) return;

    const qs_u32 row_in_wg = tid >> 4u;
    const qs_u32 lk = tid & 15u;
    const qs_u32 n = tile_n * 8u + row_in_wg;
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
template <qs_u32 Bits>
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
    const qs_u32 n_tiles = (p.N + 7u) >> 3u;
    if (n_tiles == 0u || p.M == 0u || p.K == 0u || p.top_k == 0u) return;

    const qs_u32 m = tgid / n_tiles;
    const qs_u32 tile_n = tgid - m * n_tiles;
    if (m >= p.M) return;

    const qs_u32 row_in_wg = tid >> 4u;
    const qs_u32 lk = tid & 15u;
    const qs_u32 n = tile_n * 8u + row_in_wg;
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
