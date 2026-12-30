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

#include "qs_kernel.h"
#include "qs_hint_v2_decode.qkh.hpp"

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

// Exact four 4-wide F32 dots from `+0.0f` (matches `hint8.md` + hides 4-cycle RDNA FMA latency;
// bit-identical across `M=1` and `M=2..16`).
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
QS_FUNC QS_FORCEINLINE qs_u32 row_bytes_codes(qs_u32 K) {
    return (K >> 8u) * ((Bits == 8u) ? 256u : (Bits * 32u));
}

template <qs_u32 Bits>
QS_FUNC QS_FORCEINLINE qs_u32 row_bytes_mscales(qs_u32 K) {
    return (Bits == 8u) ? 0u : ((K >> 8u) * ((Bits == 2u) ? 20u : 16u));
}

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

// Dedicated low-VGPR `M=1` decode variants (`MaxB = 1`, `tg_x = 64`, `grid_x = ceil(N / 4)`):
// drops VGPRs from 86..92 down to ~42 (2x wave occupancy) and doubles WG count on small-N,
// while sharing the exact 0-ULP `gemv_batched_body` reduction order (`M=1 == M=2..16`).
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
    qs_rdna_hint::gemv_batched_body<BITS##u, 1u, 4u>(x_rot, w_q, w_ms, w_s, y_out, p, QS_TG1_IDX(), QS_THREAD_IDX_FLAT()); \
}

QS_DEFINE_HINT_GEMV_M1(4)
QS_DEFINE_HINT_GEMV_M1(5)
QS_DEFINE_HINT_GEMV_M1(6)
QS_DEFINE_HINT_GEMV_M1(8)
#undef QS_DEFINE_HINT_GEMV_M1
