// SPDX-License-Identifier: Apache-2.0
// Shared decode/verify helpers for HINT2-8 GEMV (`qs_rdna_hint_gemv.qk.hpp`) and routed MoE
// (`qs_rdna_hint_moe_dec.qk.hpp`): exact 4x4 F32 dot, 16-lane wave reductions, weight row strides,
// canonical `LoadDecode16`, and RDNA3.5/4 wave32 `v_dot4_i32_iu8` (`LoadPack16`, `sdot4_16`).

#ifndef QS_RDNA_HINT_DEC_H
#define QS_RDNA_HINT_DEC_H

#include "qs_kernel.h"
#include "qs_hint_v2_decode.h"

#if defined(__HIP__) && defined(__AMDGCN__) && (defined(__gfx1151__) || defined(__gfx1201__))
#if __has_builtin(__builtin_amdgcn_sudot4)
#define QS_RDNA_SUDOT4 1
#endif
#endif

namespace qs_rdna_hint_dec {

#if defined(__HIP__) && defined(__AMDGCN__)
typedef float qs_f4 __attribute__((ext_vector_type(4)));
typedef qs_u32 qs_u4 __attribute__((ext_vector_type(4)));
#endif

template <qs_u32 Bits>
QS_FUNC QS_FORCEINLINE qs_u64 row_bytes_codes(qs_u32 K) {
    return (qs_u64)(K >> 8u) * (qs_u64)((Bits == 8u) ? 256u : (Bits * 32u));
}

template <qs_u32 Bits>
QS_FUNC QS_FORCEINLINE qs_u64 row_bytes_mscales(qs_u32 K) {
    return (Bits == 8u) ? 0ull : ((qs_u64)(K >> 8u) * (qs_u64)((Bits == 2u) ? 20u : 16u));
}

// Exact four 4-wide F32 dots from `+0.0f` (`hint8.md`, 0-ULP `M=1 == M=2..16`).
QS_FUNC QS_FORCEINLINE float dot16_4x4_f32(const float (&w)[16], QS_GLOBAL_CONST_PTR(float) x) {
#if defined(__HIP__) && defined(__AMDGCN__)
    const qs_f4 x0 = *reinterpret_cast<const qs_f4*>(x + 0u);
    const qs_f4 x1 = *reinterpret_cast<const qs_f4*>(x + 4u);
    const qs_f4 x2 = *reinterpret_cast<const qs_f4*>(x + 8u);
    const qs_f4 x3 = *reinterpret_cast<const qs_f4*>(x + 12u);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    d0 = qs_fma(w[0],  x0[0], d0); d1 = qs_fma(w[4],  x1[0], d1); d2 = qs_fma(w[8],  x2[0], d2); d3 = qs_fma(w[12], x3[0], d3);
    d0 = qs_fma(w[1],  x0[1], d0); d1 = qs_fma(w[5],  x1[1], d1); d2 = qs_fma(w[9],  x2[1], d2); d3 = qs_fma(w[13], x3[1], d3);
    d0 = qs_fma(w[2],  x0[2], d0); d1 = qs_fma(w[6],  x1[2], d1); d2 = qs_fma(w[10], x2[2], d2); d3 = qs_fma(w[14], x3[2], d3);
    d0 = qs_fma(w[3],  x0[3], d0); d1 = qs_fma(w[7],  x1[3], d1); d2 = qs_fma(w[11], x2[3], d2); d3 = qs_fma(w[15], x3[3], d3);
    return (d0 + d1) + (d2 + d3);
#else
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    d0 = qs_fma(w[0],  x[0],  d0); d1 = qs_fma(w[4],  x[4],  d1); d2 = qs_fma(w[8],  x[8],  d2); d3 = qs_fma(w[12], x[12], d3);
    d0 = qs_fma(w[1],  x[1],  d0); d1 = qs_fma(w[5],  x[5],  d1); d2 = qs_fma(w[9],  x[9],  d2); d3 = qs_fma(w[13], x[13], d3);
    d0 = qs_fma(w[2],  x[2],  d0); d1 = qs_fma(w[6],  x[6],  d1); d2 = qs_fma(w[10], x[10], d2); d3 = qs_fma(w[14], x[14], d3);
    d0 = qs_fma(w[3],  x[3],  d0); d1 = qs_fma(w[7],  x[7],  d1); d2 = qs_fma(w[11], x[11], d2); d3 = qs_fma(w[15], x[15], d3);
    return (d0 + d1) + (d2 + d3);
#endif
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
#if defined(__HIP__) && defined(__AMDGCN__)
        const qs_u4 uv = *reinterpret_cast<const qs_u4*>(w_row + (qs_u64)blk * 256ull + (qs_u64)lk * 16ull);
        const qs_u32 u0 = uv[0], u1 = uv[1], u2 = uv[2], u3 = uv[3];
#else
        QS_GLOBAL_CONST_PTR(qs_u32) p32 = (QS_GLOBAL_CONST_PTR(qs_u32))(w_row + (qs_u64)blk * 256ull + (qs_u64)lk * 16ull);
        const qs_u32 u0 = p32[0], u1 = p32[1], u2 = p32[2], u3 = p32[3];
#endif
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

#if defined(QS_RDNA_SUDOT4)

QS_FUNC QS_FORCEINLINE qs_i32 sdot4_16_vec(const qs_u32 (&w)[4], const qs_u4& xv) {
    qs_i32 acc = 0;
    acc = __builtin_amdgcn_sudot4(true, (qs_i32)w[0], true, (qs_i32)xv[0], acc, false);
    acc = __builtin_amdgcn_sudot4(true, (qs_i32)w[1], true, (qs_i32)xv[1], acc, false);
    acc = __builtin_amdgcn_sudot4(true, (qs_i32)w[2], true, (qs_i32)xv[2], acc, false);
    acc = __builtin_amdgcn_sudot4(true, (qs_i32)w[3], true, (qs_i32)xv[3], acc, false);
    return acc;
}

QS_FUNC QS_FORCEINLINE qs_i32 sdot4_16(const qs_u32 (&w)[4], QS_GLOBAL_CONST_PTR(qs_i8) x) {
    const qs_u4 xv = *reinterpret_cast<const qs_u4*>(x);
    return sdot4_16_vec(w, xv);
}

QS_FUNC QS_FORCEINLINE qs_i32 shfl_xor_i32(qs_i32 v, qs_u32 mask) {
    return (qs_i32)qs_f32_to_bits(QS_SHFL_XOR_F32(qs_bits_to_f32((qs_u32)v), mask));
}

QS_FUNC QS_FORCEINLINE qs_i32 reduce16_i32(qs_i32 v) {
    v += shfl_xor_i32(v, 1u);
    v += shfl_xor_i32(v, 2u);
    v += shfl_xor_i32(v, 4u);
    v += shfl_xor_i32(v, 8u);
    return v;
}

QS_FUNC QS_FORCEINLINE void reduce16_i32_x4(qs_i32& v0, qs_i32& v1, qs_i32& v2, qs_i32& v3) {
    v0 += shfl_xor_i32(v0, 1u); v1 += shfl_xor_i32(v1, 1u); v2 += shfl_xor_i32(v2, 1u); v3 += shfl_xor_i32(v3, 1u);
    v0 += shfl_xor_i32(v0, 2u); v1 += shfl_xor_i32(v1, 2u); v2 += shfl_xor_i32(v2, 2u); v3 += shfl_xor_i32(v3, 2u);
    v0 += shfl_xor_i32(v0, 4u); v1 += shfl_xor_i32(v1, 4u); v2 += shfl_xor_i32(v2, 4u); v3 += shfl_xor_i32(v3, 4u);
    v0 += shfl_xor_i32(v0, 8u); v1 += shfl_xor_i32(v1, 8u); v2 += shfl_xor_i32(v2, 8u); v3 += shfl_xor_i32(v3, 8u);
}

template <qs_u32 Bits>
struct LoadPack16 {
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_GLOBAL_CONST_PTR(qs_u8) w_row,
        QS_GLOBAL_CONST_PTR(qs_u8) ms_row,
        qs_u32 blk,
        qs_u32 lk,
        qs_u32 (&w4)[4]
    ) {
        const qs_u64 c_off = (qs_u64)blk * (qs_u64)qs_hint_v2::QsHintV2Decoder<Bits>::kBlockBytes;
        const qs_u64 m_off = (qs_u64)blk * (qs_u64)qs_hint_v2::QsHintV2Decoder<Bits>::kMscalesBytes;
        qs_hint_v2::unpack16_i8<Bits>(w_row + c_off, ms_row + m_off, lk, w4);
    }
};

template <>
struct LoadPack16<8u> {
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_GLOBAL_CONST_PTR(qs_u8) w_row,
        QS_GLOBAL_CONST_PTR(qs_u8) ms_row,
        qs_u32 blk,
        qs_u32 lk,
        qs_u32 (&w4)[4]
    ) {
        (void)ms_row;
        const qs_u4 uv = *reinterpret_cast<const qs_u4*>(
            w_row + (qs_u64)blk * 256ull + (qs_u64)lk * 16ull
        );
        w4[0] = uv[0]; w4[1] = uv[1]; w4[2] = uv[2]; w4[3] = uv[3];
    }
};

#endif // QS_RDNA_SUDOT4

} // namespace qs_rdna_hint_dec

#endif // QS_RDNA_HINT_DEC_H
