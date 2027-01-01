// SPDX-License-Identifier: Apache-2.0
// Shared W8A8 (`v_dot4_i32_iu8`) decode/verify helpers for HINT2-8 GEMV (`qs_rdna_hint_gemv.qk.hpp`)
// and routed MoE (`qs_rdna_hint_moe_dec.qk.hpp`): 16-lane wave32 int32 reductions, `sdot4_16`,
// and `LoadPack16`. Row byte strides come from single-owner `qs_hint_v2_decode.h`.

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

using qs_hint_v2::row_bytes_codes;
using qs_hint_v2::row_bytes_mscales;

#if defined(QS_RDNA_SUDOT4)

typedef qs_u32 qs_u4 __attribute__((ext_vector_type(4)));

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

// 8-lane (3-step DPP, zero ds_bpermute) int32 reductions for 32-weight/lane 256-block stripes.
QS_FUNC QS_FORCEINLINE qs_i32 reduce8_i32(qs_i32 v) {
    v += shfl_xor_i32(v, 1u);
    v += shfl_xor_i32(v, 2u);
    v += shfl_xor_i32(v, 4u);
    return v;
}

QS_FUNC QS_FORCEINLINE void reduce8_i32_x4(qs_i32& v0, qs_i32& v1, qs_i32& v2, qs_i32& v3) {
    v0 += shfl_xor_i32(v0, 1u); v1 += shfl_xor_i32(v1, 1u); v2 += shfl_xor_i32(v2, 1u); v3 += shfl_xor_i32(v3, 1u);
    v0 += shfl_xor_i32(v0, 2u); v1 += shfl_xor_i32(v1, 2u); v2 += shfl_xor_i32(v2, 2u); v3 += shfl_xor_i32(v3, 2u);
    v0 += shfl_xor_i32(v0, 4u); v1 += shfl_xor_i32(v1, 4u); v2 += shfl_xor_i32(v2, 4u); v3 += shfl_xor_i32(v3, 4u);
}

QS_FUNC QS_FORCEINLINE qs_i32 sdot4_32_vec(
    const qs_u32 (&wa)[4], const qs_u32 (&wb)[4],
    const qs_u4& xa, const qs_u4& xb
) {
    qs_i32 acc = 0;
    acc = __builtin_amdgcn_sudot4(true, (qs_i32)wa[0], true, (qs_i32)xa[0], acc, false);
    acc = __builtin_amdgcn_sudot4(true, (qs_i32)wa[1], true, (qs_i32)xa[1], acc, false);
    acc = __builtin_amdgcn_sudot4(true, (qs_i32)wa[2], true, (qs_i32)xa[2], acc, false);
    acc = __builtin_amdgcn_sudot4(true, (qs_i32)wa[3], true, (qs_i32)xa[3], acc, false);
    acc = __builtin_amdgcn_sudot4(true, (qs_i32)wb[0], true, (qs_i32)xb[0], acc, false);
    acc = __builtin_amdgcn_sudot4(true, (qs_i32)wb[1], true, (qs_i32)xb[1], acc, false);
    acc = __builtin_amdgcn_sudot4(true, (qs_i32)wb[2], true, (qs_i32)xb[2], acc, false);
    acc = __builtin_amdgcn_sudot4(true, (qs_i32)wb[3], true, (qs_i32)xb[3], acc, false);
    return acc;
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
