// SPDX-License-Identifier: Apache-2.0
// Single-owner width-parameterized HINT2–HINT6 v2 (`b256-plane`, zero-LUT half-bits formula)
// portable C++14 decoder header.
//
// Pinned upstream references:
//   - `davidtai/turbonax#301/#311` (`66db5817`): `formula_lut.py`, `block_lut.py`, `docs/formats/hint-v2.md`
//   - `davidtai/turbonax#310` (`9b7f0490`): `hint4v2_halfbits_decode.qkh.hpp` (B=3..6 bit-unpacking)
//
// All format constants come strictly from `qs_hint_v2_params.h` (generated from `hint_v2.zig`).
//
// IMPORTANT (AMDGPU subnormal binary16 contract):
//   HINT3–HINT6 smallest codes (`off = 320, 192, 80, 40`) are IEEE binary16 subnormals.
//   Every AMDGPU kernel using this decoder MUST be compiled with `-fdenormal-fp-math=ieee`
//   so every kernel descriptor carries `.amdhsa_float_denorm_mode_16_64 3` (IEEE preserve).

#ifndef QS_HINT_V2_DECODE_QKH_HPP
#define QS_HINT_V2_DECODE_QKH_HPP

#include "qs_kernel.h"
#include "qs_hint_v2_params.h"

namespace qs_hint_v2 {

// Single-owner row byte strides for HINT2-8 weights (`K % 256 == 0`).
template <qs_u32 Bits>
QS_FUNC QS_FORCEINLINE qs_u64 row_bytes_codes(qs_u32 K) {
    return (qs_u64)(K >> 8u) * (qs_u64)((Bits == 8u) ? 256u : (Bits * 32u));
}

template <qs_u32 Bits>
QS_FUNC QS_FORCEINLINE qs_u64 row_bytes_mscales(qs_u32 K) {
    return (Bits == 8u) ? 0ull : ((qs_u64)(K >> 8u) * (qs_u64)((Bits == 2u) ? 20u : 16u));
}

// Hardware IEEE binary16 bit-pattern -> binary32 conversion preserving subnormals.
// On AMDGPU with `-fdenormal-fp-math=ieee` (`float_denorm_mode_16_64 == 3`), emits one
// `v_cvt_f32_f16` instruction; on Metal emits native `float(as_type<half>(u))`.
QS_FUNC QS_FORCEINLINE float f16_bits_to_f32(qs_u16 bits) {
#if defined(__METAL_VERSION__)
    return float(as_type<half>(bits));
#elif defined(__HIP__) && defined(__AMDGCN__)
    union { qs_u16 u; __fp16 h; } cvt;
    cvt.u = bits;
    return (float)cvt.h;
#else
    return qs_f16_bits_to_f32_sw(bits);
#endif
}

QS_FUNC QS_FORCEINLINE qs_u32 pack4_i8_from_f32(float a, float b, float c, float d) {
#if defined(__HIP__) && defined(__AMDGCN__)
    const qs_u32 i0 = (qs_u32)(qs_i32)a;
    const qs_u32 i1 = (qs_u32)(qs_i32)b;
    const qs_u32 i2 = (qs_u32)(qs_i32)c;
    const qs_u32 i3 = (qs_u32)(qs_i32)d;
    const qs_u32 p01 = __builtin_amdgcn_perm(i1, i0, 0x00000400u);
    const qs_u32 p23 = __builtin_amdgcn_perm(i3, i2, 0x04000000u);
    return __builtin_amdgcn_perm(p23, p01, 0x07060100u);
#else
    const qs_u32 b0 = (qs_u32)(qs_u8)(qs_i8)(qs_i32)a;
    const qs_u32 b1 = (qs_u32)(qs_u8)(qs_i8)(qs_i32)b;
    const qs_u32 b2 = (qs_u32)(qs_u8)(qs_i8)(qs_i32)c;
    const qs_u32 b3 = (qs_u32)(qs_u8)(qs_i8)(qs_i32)d;
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
#endif
}

QS_FUNC QS_FORCEINLINE float decode_halfbits_raw(qs_u16 hbits, float s, float d) {
    return qs_rint_rne(qs_fma(f16_bits_to_f32(hbits), s, d));
}

// Decode 2 half-bit values packed in a single u32 (`lo16` -> `out_lo`, `hi16` -> `out_hi`).
QS_FUNC QS_FORCEINLINE void decode_pair_raw(
    qs_u32 hpair, float s, float d, float& out_lo, float& out_hi
) {
    out_lo = decode_halfbits_raw((qs_u16)(hpair & 0xFFFFu), s, d);
    out_hi = decode_halfbits_raw((qs_u16)(hpair >> 16u), s, d);
}

// Decode 4 packed u32 pairs (`p0..p3`, where lo16 = w0..w3 and hi16 = w4..w7) into `w[0..7]`.
QS_FUNC QS_FORCEINLINE void decode8_pairs_raw(
    qs_u32 h0, qs_u32 h1, qs_u32 h2, qs_u32 h3,
    float s, float d,
    float& w0, float& w1, float& w2, float& w3,
    float& w4, float& w5, float& w6, float& w7
) {
    decode_pair_raw(h0, s, d, w0, w4);
    decode_pair_raw(h1, s, d, w1, w5);
    decode_pair_raw(h2, s, d, w2, w6);
    decode_pair_raw(h3, s, d, w3, w7);
}

// Unaligned-safe little-endian helpers for byte-addressed `b256-plane` blocks.
QS_FUNC QS_FORCEINLINE qs_u16 load_u16_le(QS_GLOBAL_CONST_PTR(qs_u8) p) {
    return (qs_u16)p[0] | ((qs_u16)p[1] << 8u);
}

QS_FUNC QS_FORCEINLINE qs_u32 load_u32_le(QS_GLOBAL_CONST_PTR(qs_u8) p) {
    return (qs_u32)p[0] | ((qs_u32)p[1] << 8u) | ((qs_u32)p[2] << 16u) | ((qs_u32)p[3] << 24u);
}

// ---------------------------------------------------------------------------
// Width-parameterized HINT v2 (`Bits in {2, 3, 4, 5, 6}`) block-256 decoder.
// Every specialization decodes sub-group `sub in 0..15` (weights `sub*16 .. sub*16+15`)
// of a 256-weight block `blk_ptr` with `mscales` pointer `ms_blk`.
// ---------------------------------------------------------------------------
template <qs_u32 Bits>
struct QsHintV2Decoder;

// ---- HINT2 v2 (G8 4s x 8d, 64 B codes + 20 B split-plane mscales) ----
template <>
struct QsHintV2Decoder<2u> {
    QS_STATIC_CONSTEXPR qs_u32 kBits = 2u;
    QS_STATIC_CONSTEXPR qs_u32 kBlockBytes = QS_HINT_V2_B2_BLOCK_BYTES;
    QS_STATIC_CONSTEXPR qs_u32 kMscalesBytes = QS_HINT_V2_B2_MSCALES_BYTES;

    static QS_DEVICE QS_FORCEINLINE void decode_sd(qs_u32 sel, float& s, float& d) {
        const float kScale = qs_bits_to_f32(QS_HINT_V2_B2_K_SCALE_BITS);
        const float kShift = qs_bits_to_f32(QS_HINT_V2_B2_K_SHIFT_BITS);
        s = (float)((sel & 3u) + QS_HINT_V2_B2_B_OFF) * kScale;
        d = qs_fma((float)(sel >> 2u), 2.0f * kShift, -7.0f * kShift);
    }

    // Decodes 16 weights (`sub * 16 .. sub * 16 + 15` = G8 groups `2*sub` and `2*sub+1`).
    static QS_DEVICE QS_FORCEINLINE void decode16_raw(
        QS_GLOBAL_CONST_PTR(qs_u8) blk_ptr,
        QS_GLOBAL_CONST_PTR(qs_u8) ms_blk,
        qs_u32 sub,
        float (&w)[16]
    ) {
        // 2-bit pair-interleaved u32 word:
        //   bits  0.. 7: w0..w3,   bits  8..15: w8..w11,
        //   bits 16..23: w4..w7,   bits 24..31: w12..w15.
        const qs_u32 lo = ((QS_GLOBAL_CONST_PTR(qs_u32))blk_ptr)[sub];
        const qs_u32 mbyte = (qs_u32)ms_blk[sub];
        // `kMscalesBytes == 20` is 4-byte aligned, so `ms_blk + 16u` is always 4-byte aligned.
        const qs_u32 hi_mask = *((QS_GLOBAL_CONST_PTR(qs_u32))(ms_blk + 16u));
        const qs_u32 sel0 = (mbyte & 0x0Fu) | (((hi_mask >> (sub * 2u)) & 1u) << 4u);
        const qs_u32 sel1 = (mbyte >> 4u) | (((hi_mask >> (sub * 2u + 1u)) & 1u) << 4u);

        float s0, d0, s1, d1;
        decode_sd(sel0, s0, d0);
        decode_sd(sel1, s1, d1);

        const qs_u32 r0 = lo;
        const qs_u32 r1 = lo >> 2u;
        const qs_u32 r2 = lo >> 4u;
        const qs_u32 r3 = lo >> 6u;
        const qs_u32 h0 = ((r0 & 0x00010001u) * QS_HINT_V2_B2_STEP + QS_HINT_V2_B2_OFF_PAIR) | ((r0 & 0x00020002u) << 14u);
        const qs_u32 h1 = ((r1 & 0x00010001u) * QS_HINT_V2_B2_STEP + QS_HINT_V2_B2_OFF_PAIR) | ((r1 & 0x00020002u) << 14u);
        const qs_u32 h2 = ((r2 & 0x00010001u) * QS_HINT_V2_B2_STEP + QS_HINT_V2_B2_OFF_PAIR) | ((r2 & 0x00020002u) << 14u);
        const qs_u32 h3 = ((r3 & 0x00010001u) * QS_HINT_V2_B2_STEP + QS_HINT_V2_B2_OFF_PAIR) | ((r3 & 0x00020002u) << 14u);
        decode8_pairs_raw(h0, h1, h2, h3, s0, d0, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);

        const qs_u32 q0 = lo >> 8u;
        const qs_u32 q1 = lo >> 10u;
        const qs_u32 q2 = lo >> 12u;
        const qs_u32 q3 = lo >> 14u;
        const qs_u32 g0 = ((q0 & 0x00010001u) * QS_HINT_V2_B2_STEP + QS_HINT_V2_B2_OFF_PAIR) | ((q0 & 0x00020002u) << 14u);
        const qs_u32 g1 = ((q1 & 0x00010001u) * QS_HINT_V2_B2_STEP + QS_HINT_V2_B2_OFF_PAIR) | ((q1 & 0x00020002u) << 14u);
        const qs_u32 g2 = ((q2 & 0x00010001u) * QS_HINT_V2_B2_STEP + QS_HINT_V2_B2_OFF_PAIR) | ((q2 & 0x00020002u) << 14u);
        const qs_u32 g3 = ((q3 & 0x00010001u) * QS_HINT_V2_B2_STEP + QS_HINT_V2_B2_OFF_PAIR) | ((q3 & 0x00020002u) << 14u);
        decode8_pairs_raw(g0, g1, g2, g3, s1, d1, w[8], w[9], w[10], w[11], w[12], w[13], w[14], w[15]);
    }
};

// ---- HINT3 v2 (G16 16s x 16d, 64 B 2-bit lo + 32 B 1-bit sign hi + 16 B u8 mscales) ----
template <>
struct QsHintV2Decoder<3u> {
    QS_STATIC_CONSTEXPR qs_u32 kBits = 3u;
    QS_STATIC_CONSTEXPR qs_u32 kBlockBytes = QS_HINT_V2_B3_BLOCK_BYTES;
    QS_STATIC_CONSTEXPR qs_u32 kMscalesBytes = QS_HINT_V2_B3_MSCALES_BYTES;

    static QS_DEVICE QS_FORCEINLINE void decode_sd(qs_u32 sel, float& s, float& d) {
        const float kScale = qs_bits_to_f32(QS_HINT_V2_B3_K_SCALE_BITS);
        const float kShift = qs_bits_to_f32(QS_HINT_V2_B3_K_SHIFT_BITS);
        s = (float)((sel & 0x0Fu) + QS_HINT_V2_B3_B_OFF) * kScale;
        d = qs_fma((float)(sel >> 4u), 2.0f * kShift, -15.0f * kShift);
    }

    static QS_DEVICE QS_FORCEINLINE void decode16_raw(
        QS_GLOBAL_CONST_PTR(qs_u8) blk_ptr,
        QS_GLOBAL_CONST_PTR(qs_u8) ms_blk,
        qs_u32 sub,
        float (&w)[16]
    ) {
        const qs_u32 lo = ((QS_GLOBAL_CONST_PTR(qs_u32))blk_ptr)[sub];
        const qs_u32 su = (qs_u32)((QS_GLOBAL_CONST_PTR(qs_u16))(blk_ptr + QS_HINT_V2_B3_HI_PLANE_OFF))[sub];
        const qs_u32 sel = (qs_u32)ms_blk[sub];
        float s, d;
        decode_sd(sel, s, d);

        const qs_u32 s01 = su | (su << 12u);
        const qs_u32 s23 = (su >> 8u) | (su << 4u);

        const qs_u32 h0 = (((lo >> 0u) & 0x00030003u) * QS_HINT_V2_B3_STEP + QS_HINT_V2_B3_OFF_PAIR) | ((s01 << 15u) & 0x80008000u);
        const qs_u32 h1 = (((lo >> 2u) & 0x00030003u) * QS_HINT_V2_B3_STEP + QS_HINT_V2_B3_OFF_PAIR) | ((s01 << 14u) & 0x80008000u);
        const qs_u32 h2 = (((lo >> 4u) & 0x00030003u) * QS_HINT_V2_B3_STEP + QS_HINT_V2_B3_OFF_PAIR) | ((s01 << 13u) & 0x80008000u);
        const qs_u32 h3 = (((lo >> 6u) & 0x00030003u) * QS_HINT_V2_B3_STEP + QS_HINT_V2_B3_OFF_PAIR) | ((s01 << 12u) & 0x80008000u);
        decode8_pairs_raw(h0, h1, h2, h3, s, d, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);

        const qs_u32 g0 = (((lo >> 8u) & 0x00030003u) * QS_HINT_V2_B3_STEP + QS_HINT_V2_B3_OFF_PAIR) | ((s23 << 15u) & 0x80008000u);
        const qs_u32 g1 = (((lo >> 10u) & 0x00030003u) * QS_HINT_V2_B3_STEP + QS_HINT_V2_B3_OFF_PAIR) | ((s23 << 14u) & 0x80008000u);
        const qs_u32 g2 = (((lo >> 12u) & 0x00030003u) * QS_HINT_V2_B3_STEP + QS_HINT_V2_B3_OFF_PAIR) | ((s23 << 13u) & 0x80008000u);
        const qs_u32 g3 = (((lo >> 14u) & 0x00030003u) * QS_HINT_V2_B3_STEP + QS_HINT_V2_B3_OFF_PAIR) | ((s23 << 12u) & 0x80008000u);
        decode8_pairs_raw(g0, g1, g2, g3, s, d, w[8], w[9], w[10], w[11], w[12], w[13], w[14], w[15]);
    }
};

// ---- HINT4 v2 (G16 16s x 16d, 128 B 4-bit nibbles + 16 B u8 mscales, locked) ----
template <>
struct QsHintV2Decoder<4u> {
    QS_STATIC_CONSTEXPR qs_u32 kBits = 4u;
    QS_STATIC_CONSTEXPR qs_u32 kBlockBytes = QS_HINT_V2_B4_BLOCK_BYTES;
    QS_STATIC_CONSTEXPR qs_u32 kMscalesBytes = QS_HINT_V2_B4_MSCALES_BYTES;

    static QS_DEVICE QS_FORCEINLINE void decode_sd(qs_u32 sel, float& s, float& d) {
        const float kScale = qs_bits_to_f32(QS_HINT_V2_B4_K_SCALE_BITS);
        const float kShift = qs_bits_to_f32(QS_HINT_V2_B4_K_SHIFT_BITS);
        s = (float)((sel & 0x0Fu) + QS_HINT_V2_B4_B_OFF) * kScale;
        d = qs_fma((float)(sel >> 4u), 2.0f * kShift, -15.0f * kShift);
    }

    static QS_DEVICE QS_FORCEINLINE void decode16_raw(
        QS_GLOBAL_CONST_PTR(qs_u8) blk_ptr,
        QS_GLOBAL_CONST_PTR(qs_u8) ms_blk,
        qs_u32 sub,
        float (&w)[16]
    ) {
        const qs_u32 w_lo = ((QS_GLOBAL_CONST_PTR(qs_u32))blk_ptr)[sub * 2u + 0u];
        const qs_u32 w_hi = ((QS_GLOBAL_CONST_PTR(qs_u32))blk_ptr)[sub * 2u + 1u];
        const qs_u32 sel = (qs_u32)ms_blk[sub];
        float s, d;
        decode_sd(sel, s, d);

        const qs_u32 t0 = w_lo;
        const qs_u32 t1 = w_lo >> 4u;
        const qs_u32 t2 = w_lo >> 8u;
        const qs_u32 t3 = w_lo >> 12u;
        const qs_u32 h0 = ((t0 & 0x00070007u) * QS_HINT_V2_B4_STEP + QS_HINT_V2_B4_OFF_PAIR) | ((t0 & 0x00080008u) << 12u);
        const qs_u32 h1 = ((t1 & 0x00070007u) * QS_HINT_V2_B4_STEP + QS_HINT_V2_B4_OFF_PAIR) | ((t1 & 0x00080008u) << 12u);
        const qs_u32 h2 = ((t2 & 0x00070007u) * QS_HINT_V2_B4_STEP + QS_HINT_V2_B4_OFF_PAIR) | ((t2 & 0x00080008u) << 12u);
        const qs_u32 h3 = ((t3 & 0x00070007u) * QS_HINT_V2_B4_STEP + QS_HINT_V2_B4_OFF_PAIR) | ((t3 & 0x00080008u) << 12u);
        decode8_pairs_raw(h0, h1, h2, h3, s, d, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);

        const qs_u32 u0 = w_hi;
        const qs_u32 u1 = w_hi >> 4u;
        const qs_u32 u2 = w_hi >> 8u;
        const qs_u32 u3 = w_hi >> 12u;
        const qs_u32 g0 = ((u0 & 0x00070007u) * QS_HINT_V2_B4_STEP + QS_HINT_V2_B4_OFF_PAIR) | ((u0 & 0x00080008u) << 12u);
        const qs_u32 g1 = ((u1 & 0x00070007u) * QS_HINT_V2_B4_STEP + QS_HINT_V2_B4_OFF_PAIR) | ((u1 & 0x00080008u) << 12u);
        const qs_u32 g2 = ((u2 & 0x00070007u) * QS_HINT_V2_B4_STEP + QS_HINT_V2_B4_OFF_PAIR) | ((u2 & 0x00080008u) << 12u);
        const qs_u32 g3 = ((u3 & 0x00070007u) * QS_HINT_V2_B4_STEP + QS_HINT_V2_B4_OFF_PAIR) | ((u3 & 0x00080008u) << 12u);
        decode8_pairs_raw(g0, g1, g2, g3, s, d, w[8], w[9], w[10], w[11], w[12], w[13], w[14], w[15]);
    }
};

// ---- HINT5 v2 (G16 16s x 16d, 128 B 4-bit lo + 32 B 1-bit sign hi + 16 B u8 mscales) ----
template <>
struct QsHintV2Decoder<5u> {
    QS_STATIC_CONSTEXPR qs_u32 kBits = 5u;
    QS_STATIC_CONSTEXPR qs_u32 kBlockBytes = QS_HINT_V2_B5_BLOCK_BYTES;
    QS_STATIC_CONSTEXPR qs_u32 kMscalesBytes = QS_HINT_V2_B5_MSCALES_BYTES;

    static QS_DEVICE QS_FORCEINLINE void decode_sd(qs_u32 sel, float& s, float& d) {
        const float kScale = qs_bits_to_f32(QS_HINT_V2_B5_K_SCALE_BITS);
        const float kShift = qs_bits_to_f32(QS_HINT_V2_B5_K_SHIFT_BITS);
        s = (float)((sel & 0x0Fu) + QS_HINT_V2_B5_B_OFF) * kScale;
        d = qs_fma((float)(sel >> 4u), 2.0f * kShift, -15.0f * kShift);
    }

    static QS_DEVICE QS_FORCEINLINE void decode16_raw(
        QS_GLOBAL_CONST_PTR(qs_u8) blk_ptr,
        QS_GLOBAL_CONST_PTR(qs_u8) ms_blk,
        qs_u32 sub,
        float (&w)[16]
    ) {
        const qs_u32 w_lo = ((QS_GLOBAL_CONST_PTR(qs_u32))blk_ptr)[sub * 2u + 0u];
        const qs_u32 w_hi = ((QS_GLOBAL_CONST_PTR(qs_u32))blk_ptr)[sub * 2u + 1u];
        const qs_u32 su = (qs_u32)((QS_GLOBAL_CONST_PTR(qs_u16))(blk_ptr + QS_HINT_V2_B5_HI_PLANE_OFF))[sub];
        const qs_u32 sel = (qs_u32)ms_blk[sub];
        float s, d;
        decode_sd(sel, s, d);

        const qs_u32 s01 = su | (su << 12u);
        const qs_u32 s23 = (su >> 8u) | (su << 4u);

        const qs_u32 h0 = (((w_lo >> 0u) & 0x000F000Fu) * QS_HINT_V2_B5_STEP + QS_HINT_V2_B5_OFF_PAIR) | ((s01 << 15u) & 0x80008000u);
        const qs_u32 h1 = (((w_lo >> 4u) & 0x000F000Fu) * QS_HINT_V2_B5_STEP + QS_HINT_V2_B5_OFF_PAIR) | ((s01 << 14u) & 0x80008000u);
        const qs_u32 h2 = (((w_lo >> 8u) & 0x000F000Fu) * QS_HINT_V2_B5_STEP + QS_HINT_V2_B5_OFF_PAIR) | ((s01 << 13u) & 0x80008000u);
        const qs_u32 h3 = (((w_lo >> 12u) & 0x000F000Fu) * QS_HINT_V2_B5_STEP + QS_HINT_V2_B5_OFF_PAIR) | ((s01 << 12u) & 0x80008000u);
        decode8_pairs_raw(h0, h1, h2, h3, s, d, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);

        const qs_u32 g0 = (((w_hi >> 0u) & 0x000F000Fu) * QS_HINT_V2_B5_STEP + QS_HINT_V2_B5_OFF_PAIR) | ((s23 << 15u) & 0x80008000u);
        const qs_u32 g1 = (((w_hi >> 4u) & 0x000F000Fu) * QS_HINT_V2_B5_STEP + QS_HINT_V2_B5_OFF_PAIR) | ((s23 << 14u) & 0x80008000u);
        const qs_u32 g2 = (((w_hi >> 8u) & 0x000F000Fu) * QS_HINT_V2_B5_STEP + QS_HINT_V2_B5_OFF_PAIR) | ((s23 << 13u) & 0x80008000u);
        const qs_u32 g3 = (((w_hi >> 12u) & 0x000F000Fu) * QS_HINT_V2_B5_STEP + QS_HINT_V2_B5_OFF_PAIR) | ((s23 << 12u) & 0x80008000u);
        decode8_pairs_raw(g0, g1, g2, g3, s, d, w[8], w[9], w[10], w[11], w[12], w[13], w[14], w[15]);
    }
};

// ---- HINT6 v2 (G16 16s x 16d, 128 B 4-bit lo + 64 B 2-bit hi + 16 B u8 mscales) ----
template <>
struct QsHintV2Decoder<6u> {
    QS_STATIC_CONSTEXPR qs_u32 kBits = 6u;
    QS_STATIC_CONSTEXPR qs_u32 kBlockBytes = QS_HINT_V2_B6_BLOCK_BYTES;
    QS_STATIC_CONSTEXPR qs_u32 kMscalesBytes = QS_HINT_V2_B6_MSCALES_BYTES;

    static QS_DEVICE QS_FORCEINLINE void decode_sd(qs_u32 sel, float& s, float& d) {
        const float kScale = qs_bits_to_f32(QS_HINT_V2_B6_K_SCALE_BITS);
        const float kShift = qs_bits_to_f32(QS_HINT_V2_B6_K_SHIFT_BITS);
        s = (float)((sel & 0x0Fu) + QS_HINT_V2_B6_B_OFF) * kScale;
        d = qs_fma((float)(sel >> 4u), 2.0f * kShift, -15.0f * kShift);
    }

    static QS_DEVICE QS_FORCEINLINE void decode16_raw(
        QS_GLOBAL_CONST_PTR(qs_u8) blk_ptr,
        QS_GLOBAL_CONST_PTR(qs_u8) ms_blk,
        qs_u32 sub,
        float (&w)[16]
    ) {
        const qs_u32 w_lo = ((QS_GLOBAL_CONST_PTR(qs_u32))blk_ptr)[sub * 2u + 0u];
        const qs_u32 w_hi = ((QS_GLOBAL_CONST_PTR(qs_u32))blk_ptr)[sub * 2u + 1u];
        const qs_u32 hi = ((QS_GLOBAL_CONST_PTR(qs_u32))(blk_ptr + QS_HINT_V2_B6_HI_PLANE_OFF))[sub];
        const qs_u32 sel = (qs_u32)ms_blk[sub];
        float s, d;
        decode_sd(sel, s, d);

        const qs_u32 hi0 = hi >> 0u;
        const qs_u32 hi1 = hi >> 2u;
        const qs_u32 hi2 = hi >> 4u;
        const qs_u32 hi3 = hi >> 6u;
        const qs_u32 t0 = ((w_lo >> 0u) & 0x000F000Fu) | ((hi0 & 0x00010001u) << 4u);
        const qs_u32 t1 = ((w_lo >> 4u) & 0x000F000Fu) | ((hi1 & 0x00010001u) << 4u);
        const qs_u32 t2 = ((w_lo >> 8u) & 0x000F000Fu) | ((hi2 & 0x00010001u) << 4u);
        const qs_u32 t3 = ((w_lo >> 12u) & 0x000F000Fu) | ((hi3 & 0x00010001u) << 4u);
        const qs_u32 h0 = (t0 * QS_HINT_V2_B6_STEP + QS_HINT_V2_B6_OFF_PAIR) | ((hi0 & 0x00020002u) << 14u);
        const qs_u32 h1 = (t1 * QS_HINT_V2_B6_STEP + QS_HINT_V2_B6_OFF_PAIR) | ((hi1 & 0x00020002u) << 14u);
        const qs_u32 h2 = (t2 * QS_HINT_V2_B6_STEP + QS_HINT_V2_B6_OFF_PAIR) | ((hi2 & 0x00020002u) << 14u);
        const qs_u32 h3 = (t3 * QS_HINT_V2_B6_STEP + QS_HINT_V2_B6_OFF_PAIR) | ((hi3 & 0x00020002u) << 14u);
        decode8_pairs_raw(h0, h1, h2, h3, s, d, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);

        const qs_u32 hj0 = hi >> 8u;
        const qs_u32 hj1 = hi >> 10u;
        const qs_u32 hj2 = hi >> 12u;
        const qs_u32 hj3 = hi >> 14u;
        const qs_u32 u0 = ((w_hi >> 0u) & 0x000F000Fu) | ((hj0 & 0x00010001u) << 4u);
        const qs_u32 u1 = ((w_hi >> 4u) & 0x000F000Fu) | ((hj1 & 0x00010001u) << 4u);
        const qs_u32 u2 = ((w_hi >> 8u) & 0x000F000Fu) | ((hj2 & 0x00010001u) << 4u);
        const qs_u32 u3 = ((w_hi >> 12u) & 0x000F000Fu) | ((hj3 & 0x00010001u) << 4u);
        const qs_u32 g0 = (u0 * QS_HINT_V2_B6_STEP + QS_HINT_V2_B6_OFF_PAIR) | ((hj0 & 0x00020002u) << 14u);
        const qs_u32 g1 = (u1 * QS_HINT_V2_B6_STEP + QS_HINT_V2_B6_OFF_PAIR) | ((hj1 & 0x00020002u) << 14u);
        const qs_u32 g2 = (u2 * QS_HINT_V2_B6_STEP + QS_HINT_V2_B6_OFF_PAIR) | ((hj2 & 0x00020002u) << 14u);
        const qs_u32 g3 = (u3 * QS_HINT_V2_B6_STEP + QS_HINT_V2_B6_OFF_PAIR) | ((hj3 & 0x00020002u) << 14u);
        decode8_pairs_raw(g0, g1, g2, g3, s, d, w[8], w[9], w[10], w[11], w[12], w[13], w[14], w[15]);
    }
};

// Strict `+0.0`-canonical 16-weight float decode (matching integer `0` across all `-0.0` pairs).
template <qs_u32 Bits>
QS_FUNC QS_FORCEINLINE void decode16_canonical(
    QS_GLOBAL_CONST_PTR(qs_u8) blk_ptr,
    QS_GLOBAL_CONST_PTR(qs_u8) ms_blk,
    qs_u32 sub,
    float (&w)[16]
) {
    QsHintV2Decoder<Bits>::decode16_raw(blk_ptr, ms_blk, sub, w);
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 i = 0u; i < 16u; ++i) {
        w[i] += 0.0f;
    }
}

template <qs_u32 Bits>
struct Unpack16I8Impl {
    QS_FUNC QS_FORCEINLINE void run(
        QS_GLOBAL_CONST_PTR(qs_u8) blk_ptr,
        QS_GLOBAL_CONST_PTR(qs_u8) ms_blk,
        qs_u32 sub,
        qs_u32 (&out_u32)[4]
    ) {
        float w[16];
        QsHintV2Decoder<Bits>::decode16_raw(blk_ptr, ms_blk, sub, w);
        out_u32[0] = pack4_i8_from_f32(w[0], w[1], w[2], w[3]);
        out_u32[1] = pack4_i8_from_f32(w[4], w[5], w[6], w[7]);
        out_u32[2] = pack4_i8_from_f32(w[8], w[9], w[10], w[11]);
        out_u32[3] = pack4_i8_from_f32(w[12], w[13], w[14], w[15]);
    }
};

#if defined(__HIP__) && defined(__AMDGCN__)
// 0-ULP 4-level `v_perm_b32` LUT specialization for HINT2: each 8-weight sub-group only has
// 4 possible codes {0, 1, 2, 3}. Computing those 4 i8 bytes once halves f16->f32/fma/rint/cvt
// VALU instructions across ALL HINT2 decode and prefill kernels with bit-exact 0-ULP parity.
template <>
struct Unpack16I8Impl<2u> {
    QS_FUNC QS_FORCEINLINE qs_u32 perm4(qs_u32 lut, qs_u32 byte_codes) {
        const qs_u32 sel = (byte_codes & 0x03u)
            | ((byte_codes & 0x0Cu) << 6u)
            | ((byte_codes & 0x30u) << 12u)
            | ((byte_codes & 0xC0u) << 18u);
        return __builtin_amdgcn_perm(0u, lut, sel);
    }

    QS_FUNC QS_FORCEINLINE void run(
        QS_GLOBAL_CONST_PTR(qs_u8) blk_ptr,
        QS_GLOBAL_CONST_PTR(qs_u8) ms_blk,
        qs_u32 sub,
        qs_u32 (&out_u32)[4]
    ) {
        const qs_u32 lo = ((QS_GLOBAL_CONST_PTR(qs_u32))blk_ptr)[sub];
        const qs_u32 mbyte = (qs_u32)ms_blk[sub];
        const qs_u32 hi_mask = *((QS_GLOBAL_CONST_PTR(qs_u32))(ms_blk + 16u));
        const qs_u32 sel0 = (mbyte & 0x0Fu) | (((hi_mask >> (sub * 2u)) & 1u) << 4u);
        const qs_u32 sel1 = (mbyte >> 4u) | (((hi_mask >> (sub * 2u + 1u)) & 1u) << 4u);

        float s0, d0, s1, d1;
        QsHintV2Decoder<2u>::decode_sd(sel0, s0, d0);
        QsHintV2Decoder<2u>::decode_sd(sel1, s1, d1);

        // 4 possible half-bit patterns for 2-bit codes 0, 1, 2, 3:
        //   code 0: OFF,  code 1: OFF + STEP,  code 2: OFF | 0x8000,  code 3: (OFF + STEP) | 0x8000
        const float v_pos0 = f16_bits_to_f32((qs_u16)QS_HINT_V2_B2_OFF);
        const float v_pos1 = f16_bits_to_f32((qs_u16)(QS_HINT_V2_B2_OFF + QS_HINT_V2_B2_STEP));
        const float v_neg0 = -v_pos0;
        const float v_neg1 = -v_pos1;

        const qs_u32 lut0 = pack4_i8_from_f32(
            qs_rint_rne(qs_fma(v_pos0, s0, d0)),
            qs_rint_rne(qs_fma(v_pos1, s0, d0)),
            qs_rint_rne(qs_fma(v_neg0, s0, d0)),
            qs_rint_rne(qs_fma(v_neg1, s0, d0))
        );
        const qs_u32 lut1 = pack4_i8_from_f32(
            qs_rint_rne(qs_fma(v_pos0, s1, d1)),
            qs_rint_rne(qs_fma(v_pos1, s1, d1)),
            qs_rint_rne(qs_fma(v_neg0, s1, d1)),
            qs_rint_rne(qs_fma(v_neg1, s1, d1))
        );

        // Bit layout of `lo`: [0..7]=w0..w3, [16..23]=w4..w7, [8..15]=w8..w11, [24..31]=w12..w15.
        out_u32[0] = perm4(lut0, lo);
        out_u32[1] = perm4(lut0, lo >> 16u);
        out_u32[2] = perm4(lut1, lo >> 8u);
        out_u32[3] = perm4(lut1, lo >> 24u);
    }
};
#endif

template <>
struct Unpack16I8Impl<8u> {
    QS_FUNC QS_FORCEINLINE void run(
        QS_GLOBAL_CONST_PTR(qs_u8) blk_ptr,
        QS_GLOBAL_CONST_PTR(qs_u8) ms_blk,
        qs_u32 sub,
        qs_u32 (&out_u32)[4]
    ) {
        (void)ms_blk;
        QS_GLOBAL_CONST_PTR(qs_u32) p32 = (QS_GLOBAL_CONST_PTR(qs_u32))(blk_ptr + sub * 16u);
        out_u32[0] = p32[0];
        out_u32[1] = p32[1];
        out_u32[2] = p32[2];
        out_u32[3] = p32[3];
    }
};

// Unpacks 16 weights (`sub * 16 .. sub * 16 + 15`) into 4 packed u32 words (`16 x int8`).
template <qs_u32 Bits>
QS_FUNC QS_FORCEINLINE void unpack16_i8(
    QS_GLOBAL_CONST_PTR(qs_u8) blk_ptr,
    QS_GLOBAL_CONST_PTR(qs_u8) ms_blk,
    qs_u32 sub,
    qs_u32 (&out_u32)[4]
) {
    Unpack16I8Impl<Bits>::run(blk_ptr, ms_blk, sub, out_u32);
}

} // namespace qs_hint_v2

#endif // QS_HINT_V2_DECODE_QKH_HPP
