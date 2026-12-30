// SPDX-License-Identifier: Apache-2.0
// Shared parts of the INT8 WMMA prompt kernels for HINT2-8 weights: the 16x16x16 step, its lane
// mapping, the LDS row layout and the weight tile loader. Used by `qs_rdna_hint_wmma_i8.qk.hpp`
// (dense) and `qs_rdna_hint_moe_wmma_i8.qk.hpp` (grouped MoE).
//
// `QS_RDNA_WMMA_I8` is defined only for `gfx1151` and `gfx1201` with wave32. Other targets have no
// such instruction form, so the kernels in both files are left out there.

#ifndef QS_RDNA_HINT_WMMA_H
#define QS_RDNA_HINT_WMMA_H

#include "qs_kernel.h"
#include "qs_hint_v2_decode.qkh.hpp"

#if defined(__HIP__) && defined(__AMDGCN__)
#if defined(__gfx1201__)
#if __has_builtin(__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12)
#define QS_RDNA_WMMA_I8 1
#endif
#elif defined(__gfx1151__)
#if __has_builtin(__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32)
#define QS_RDNA_WMMA_I8 1
#endif
#endif
#endif

#if defined(QS_RDNA_WMMA_I8)

namespace qs_rdna_wmma {

typedef int qs_v2i __attribute__((ext_vector_type(2)));
typedef int qs_v4i __attribute__((ext_vector_type(4)));
typedef int qs_v8i __attribute__((ext_vector_type(8)));

// LDS words per tile row of `BK` int8 values. The extra word avoids bank conflicts on 32-bank LDS.
template <qs_u32 BK>
struct LdsRow {
    static constexpr qs_u32 kU32 = BK / 4u + 1u;
};

// One 16x16x16 signed int8 WMMA step: `D[i, j] += sum_k A[i, k] * B[j, k]`, where
//   `A` sits at `lds_a[(m0 + i) * LdsRow<BK>::kU32 + k0_u32 ..]`
//   and `B` at `lds_b[(n0 + j) * LdsRow<BK>::kU32 + k0_u32 ..]`.
//
// Lane mapping in wave32:
//   - Operands: lane `l` provides row `l & 15` of `A` and of `B` (all 16 k on gfx11, 8 k on gfx12).
//   - Result: lane `l` holds column `j = l & 15` and the 8 rows `i` that `wmma_row_of` gives.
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

// Row of result element `elem` in a lane with `hi = lane >> 4`: the top or bottom 8 rows on
// `gfx1201`, the even or odd rows on `gfx1151`.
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

// Loads the `int8` weight tile `B[tile_n .. tile_n + BN - 1, g*256 + part*BK .. +BK-1]` into `lds_b`:
// `BN * BK / 16` groups of 16 weights, spread over the `Threads` threads of the workgroup.
template <qs_u32 Bits, qs_u32 BN, qs_u32 BK, qs_u32 Threads>
QS_FUNC QS_FORCEINLINE void load_b_tile(
    qs_u32* lds_b,
    QS_GLOBAL_CONST_PTR(qs_u8) w_q,
    QS_GLOBAL_CONST_PTR(qs_u8) w_ms,
    qs_u32 tile_n,
    qs_u32 N,
    qs_u32 K,
    qs_u32 g,
    qs_u32 part,
    qs_u32 tid
) {
    constexpr qs_u32 kSubs = BK / 16u; // groups of 16 weights per row
    constexpr qs_u32 kPasses = BN * kSubs / Threads;
    QS_STATIC_ASSERT(kPasses * Threads == BN * kSubs, "every thread loads the same number of weight groups");
    const qs_u64 c_stride = row_bytes_codes<Bits>(K);
    const qs_u64 m_stride = row_bytes_mscales<Bits>(K);
    const qs_u32 sub = tid % kSubs;
    const qs_u32 sub_in_256 = part * kSubs + sub;
    const qs_u32 r0 = tid / kSubs;

#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 pass = 0u; pass < kPasses; ++pass) {
        const qs_u32 lr = r0 + pass * (Threads / kSubs);
        const qs_u32 gn = tile_n + lr;
        const qs_u32 dst = lr * LdsRow<BK>::kU32 + sub * 4u;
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

} // namespace qs_rdna_wmma

#endif // QS_RDNA_WMMA_I8

#endif // QS_RDNA_HINT_WMMA_H
