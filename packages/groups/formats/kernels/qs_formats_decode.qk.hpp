// SPDX-License-Identifier: Apache-2.0
// Portable C++14 quickformats BF16 and scaled-INT8 decode kernels.
// Compiles from one source to Metal MSL, CUDA PTX (sm_86/sm_121), NVRTC, and AMDGPU COv6 (gfx1151/gfx1201)
// with zero external libcalls and zero register spills.
//
// Formats covered:
//   - OCP FP8 E4M3FN (BF16 & symmetric scaled-INT8), OCP FP8 E5M2 (BF16)
//   - MLX Affine Q4-G64 & Q8-G64 (BF16)
//   - GGUF Q4_0, Q8_0, Q4_K (BF16)
//   - HINT8-H256 (inverse H256 FWHT -> BF16) & HINT4L-G16 (unpack -> scaled-INT8)
#include "qs_kernel.h"

struct QsFormatDecodeParams {
    qs_u32 num_elems;
    qs_u32 cols;
    qs_u32 group_size;
    qs_u32 num_experts;
};
QS_STATIC_ASSERT(sizeof(QsFormatDecodeParams) == 16, "QsFormatDecodeParams size");
QS_STATIC_ASSERT(QS_OFFSETOF(QsFormatDecodeParams, num_elems) == 0, "QsFormatDecodeParams.num_elems offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsFormatDecodeParams, cols) == 4, "QsFormatDecodeParams.cols offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsFormatDecodeParams, group_size) == 8, "QsFormatDecodeParams.group_size offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsFormatDecodeParams, num_experts) == 12, "QsFormatDecodeParams.num_experts offset");

QS_FUNC QS_FORCEINLINE qs_u16 qs_fmt_read_u16_le(QS_GLOBAL_CONST_PTR(qs_u8) p) {
    return (qs_u16)((qs_u32)p[0] | ((qs_u32)p[1] << 8u));
}

QS_FUNC QS_FORCEINLINE float qs_fmt_ldexp_pow2(qs_i32 exp_signed) {
    const qs_u32 bits = (qs_u32)(exp_signed + 127) << 23u;
    return qs_bits_to_f32(bits);
}

// ── OCP FP8 E4M3FN & E5M2 scalar decoders (bit-exact with quickformats/src/codecs/float_fp8.zig) ──

QS_FUNC QS_FORCEINLINE float qs_fmt_decode_fp8_e4m3_scalar(qs_u8 bits) {
    const float sign = ((bits & 0x80u) != 0u) ? -1.0f : 1.0f;
    const qs_u32 exp = (qs_u32)((bits >> 3u) & 0x0Fu);
    const qs_u32 mant = (qs_u32)(bits & 0x07u);
    if (exp == 0x0Fu && mant == 0x07u) return qs_bits_to_f32(0x7fc00000u);
    if (exp == 0u) {
        return sign * ((float)mant * qs_fmt_ldexp_pow2(-9));
    }
    const float val = (1.0f + (float)mant * 0.125f) * qs_fmt_ldexp_pow2((qs_i32)exp - 7);
    return sign * val;
}

QS_FUNC QS_FORCEINLINE float qs_fmt_decode_fp8_e5m2_scalar(qs_u8 bits) {
    const qs_u32 sign = ((qs_u32)(bits & 0x80u)) << 24u;
    const qs_u32 exp = (qs_u32)((bits >> 2u) & 0x1Fu);
    const qs_u32 mant = (qs_u32)(bits & 0x03u);
    if (exp == 0x1Fu) {
        if (mant == 0u) return qs_bits_to_f32(sign | 0x7f800000u);
        return qs_bits_to_f32(sign | 0x7fc00000u | (mant << 21u));
    }
    if (exp == 0u) {
        const float s = (sign != 0u) ? -1.0f : 1.0f;
        return s * ((float)mant * qs_fmt_ldexp_pow2(-16));
    }
    const qs_u32 f32_exp = (exp + 112u) << 23u;
    return qs_bits_to_f32(sign | f32_exp | (mant << 21u));
}

// ── Prologue Loader Hooks ──

struct QsFmtFp8E4M3Loader {
    struct Params {
        QS_GLOBAL_CONST_PTR(qs_u8) raw;
        QS_GLOBAL_CONST_PTR(float) scales;
        qs_u32 group_size;
    };
    static QS_DEVICE QS_FORCEINLINE float load(qs_u32 idx, QS_CONST_REF(Params) p) {
        const float v = qs_fmt_decode_fp8_e4m3_scalar(p.raw[idx]);
        return v * p.scales[idx / p.group_size];
    }
};

// ── 1. FP8 E4M3FN -> BF16 ──
QS_KERNEL qs_fmt_decode_fp8_e4m3_bf16(
    QS_BUF_IN(qs_u8, raw, 0),
    QS_BUF_IN(float, scales, 1),
    QS_BUF_OUT(qs_bf16, out, 2),
    QS_PARAM(QsFormatDecodeParams, p, 3)
    QS_METAL_ATTRS
) {
    if (p.group_size == 0u) return;
    const qs_u32 idx = QS_BLOCK_IDX_X() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X();
    if (idx >= p.num_elems) return;
    QsFmtFp8E4M3Loader::Params lp;
    lp.raw = raw;
    lp.scales = scales;
    lp.group_size = p.group_size;
    out[idx] = qs_f32_to_bf16_rne(QsFmtFp8E4M3Loader::load(idx, lp));
}

// ── 2. FP8 E4M3FN -> symmetric scaled-INT8 (1 threadgroup per group_size block, 32 lanes) ──
QS_KERNEL qs_fmt_decode_fp8_e4m3_i8(
    QS_BUF_IN(qs_u8, raw, 0),
    QS_BUF_IN(float, scales, 1),
    QS_BUF_OUT(qs_i8, q_out, 2),
    QS_BUF_OUT(float, out_scales, 3),
    QS_PARAM(QsFormatDecodeParams, p, 4)
    QS_METAL_ATTRS
) {
    if (p.group_size == 0u) return;
    const qs_u32 gs = p.group_size;
    const qs_u32 blk = QS_BLOCK_IDX_X();
    const qs_u32 base = blk * gs;
    if (base >= p.num_elems) return;
    const qs_u32 lane = QS_LANE_ID();
    const qs_u32 limit = (base + gs <= p.num_elems) ? gs : (p.num_elems - base);
    const float sc = scales[blk];

    float local_amax = 0.0f;
    for (qs_u32 i = lane; i < limit; i += 32u) {
        const float v = qs_fmt_decode_fp8_e4m3_scalar(raw[base + i]) * sc;
        if (qs_isfinite(v)) local_amax = qs_fmax(local_amax, qs_fabs(v));
    }
    const float amax = qs_simd32_max_precise(local_amax);
    const float q_scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv_s = (q_scale > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0u) out_scales[blk] = q_scale;

    for (qs_u32 i = lane; i < limit; i += 32u) {
        const float v = qs_fmt_decode_fp8_e4m3_scalar(raw[base + i]) * sc;
        q_out[base + i] = qs_round_rne_clamp_i8(v * inv_s);
    }
}

// ── 3. FP8 E5M2 -> BF16 ──
QS_KERNEL qs_fmt_decode_fp8_e5m2_bf16(
    QS_BUF_IN(qs_u8, raw, 0),
    QS_BUF_IN(float, scales, 1),
    QS_BUF_OUT(qs_bf16, out, 2),
    QS_PARAM(QsFormatDecodeParams, p, 3)
    QS_METAL_ATTRS
) {
    if (p.group_size == 0u) return;
    const qs_u32 idx = QS_BLOCK_IDX_X() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X();
    if (idx >= p.num_elems) return;
    const float v = qs_fmt_decode_fp8_e5m2_scalar(raw[idx]) * scales[idx / p.group_size];
    out[idx] = qs_f32_to_bf16_rne(v);
}

// ── 4. MLX Affine Q4-G64 (36-byte interleaved blocks: 32B nibbles + bf16 scale + bf16 bias) -> BF16 ──
QS_KERNEL qs_fmt_decode_mlx_q4_g64_bf16(
    QS_BUF_IN(qs_u8, blocks, 0),
    QS_BUF_OUT(qs_bf16, out, 1),
    QS_PARAM(QsFormatDecodeParams, p, 2)
    QS_METAL_ATTRS
) {
    const qs_u32 idx = QS_BLOCK_IDX_X() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X();
    if (idx >= p.num_elems) return;
    const qs_u32 blk = idx >> 6u;
    const qs_u32 elem = idx & 63u;
    const qs_u64 boff = (qs_u64)blk * 36u;
    const qs_u8 pk = blocks[boff + (elem >> 1u)];
    const qs_u32 q4 = (qs_u32)((pk >> ((elem & 1u) * 4u)) & 0x0Fu);
    qs_bf16 s_bf;
    s_bf.bits = qs_fmt_read_u16_le(&blocks[boff + 32u]);
    qs_bf16 b_bf;
    b_bf.bits = qs_fmt_read_u16_le(&blocks[boff + 34u]);
    out[idx] = qs_f32_to_bf16_rne((float)q4 * qs_bf16_to_f32(s_bf) + qs_bf16_to_f32(b_bf));
}

// ── 5. MLX Affine Q8-G64 (68-byte interleaved blocks: 64B u8 + bf16 scale + bf16 bias) -> BF16 ──
QS_KERNEL qs_fmt_decode_mlx_q8_g64_bf16(
    QS_BUF_IN(qs_u8, blocks, 0),
    QS_BUF_OUT(qs_bf16, out, 1),
    QS_PARAM(QsFormatDecodeParams, p, 2)
    QS_METAL_ATTRS
) {
    const qs_u32 idx = QS_BLOCK_IDX_X() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X();
    if (idx >= p.num_elems) return;
    const qs_u32 blk = idx >> 6u;
    const qs_u32 elem = idx & 63u;
    const qs_u64 boff = (qs_u64)blk * 68u;
    const qs_u32 q8 = (qs_u32)blocks[boff + elem];
    qs_bf16 s_bf;
    s_bf.bits = qs_fmt_read_u16_le(&blocks[boff + 64u]);
    qs_bf16 b_bf;
    b_bf.bits = qs_fmt_read_u16_le(&blocks[boff + 66u]);
    out[idx] = qs_f32_to_bf16_rne((float)q8 * qs_bf16_to_f32(s_bf) + qs_bf16_to_f32(b_bf));
}

// ── 6. GGUF Q4_0 (18-byte blocks: f16 d + 16B split-half nibbles) -> BF16 ──
QS_KERNEL qs_fmt_decode_gguf_q4_0_bf16(
    QS_BUF_IN(qs_u8, blocks, 0),
    QS_BUF_OUT(qs_bf16, out, 1),
    QS_PARAM(QsFormatDecodeParams, p, 2)
    QS_METAL_ATTRS
) {
    const qs_u32 idx = QS_BLOCK_IDX_X() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X();
    if (idx >= p.num_elems) return;
    const qs_u32 blk = idx >> 5u;
    const qs_u32 elem = idx & 31u;
    const qs_u64 boff = (qs_u64)blk * 18u;
    qs_f16 d_f16;
    d_f16.bits = qs_fmt_read_u16_le(&blocks[boff]);
    const float d = qs_f16_to_f32(d_f16);
    const qs_u8 byte = blocks[boff + 2u + (elem & 15u)];
    const qs_i32 q = (elem < 16u) ? ((qs_i32)(byte & 0x0Fu) - 8) : ((qs_i32)((byte >> 4u) & 0x0Fu) - 8);
    out[idx] = qs_f32_to_bf16_rne((float)q * d);
}

// ── 7. GGUF Q8_0 (34-byte blocks: f16 d + 32B i8) -> BF16 ──
QS_KERNEL qs_fmt_decode_gguf_q8_0_bf16(
    QS_BUF_IN(qs_u8, blocks, 0),
    QS_BUF_OUT(qs_bf16, out, 1),
    QS_PARAM(QsFormatDecodeParams, p, 2)
    QS_METAL_ATTRS
) {
    const qs_u32 idx = QS_BLOCK_IDX_X() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X();
    if (idx >= p.num_elems) return;
    const qs_u32 blk = idx >> 5u;
    const qs_u32 elem = idx & 31u;
    const qs_u64 boff = (qs_u64)blk * 34u;
    qs_f16 d_f16;
    d_f16.bits = qs_fmt_read_u16_le(&blocks[boff]);
    const float d = qs_f16_to_f32(d_f16);
    const qs_i8 q = (qs_i8)blocks[boff + 2u + elem];
    out[idx] = qs_f32_to_bf16_rne((float)q * d);
}

// ── 8. GGUF Q4_K (144-byte super-blocks: 256 weights = 8 sub-blocks of 32) -> BF16 ──
QS_KERNEL qs_fmt_decode_gguf_q4_k_bf16(
    QS_BUF_IN(qs_u8, blocks, 0),
    QS_BUF_OUT(qs_bf16, out, 1),
    QS_PARAM(QsFormatDecodeParams, p, 2)
    QS_METAL_ATTRS
) {
    const qs_u32 idx = QS_BLOCK_IDX_X() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X();
    if (idx >= p.num_elems) return;
    const qs_u32 sb = idx >> 8u;
    const qs_u32 elem = idx & 255u;
    const qs_u64 boff = (qs_u64)sb * 144u;
    qs_f16 d_h, dmin_h;
    d_h.bits = qs_fmt_read_u16_le(&blocks[boff + 0u]);
    dmin_h.bits = qs_fmt_read_u16_le(&blocks[boff + 2u]);
    const float d = qs_f16_to_f32(d_h);
    const float dmin = qs_f16_to_f32(dmin_h);

    const qs_u32 j = elem >> 5u; // sub-block 0..7
    qs_u32 sc_u = 0u;
    qs_u32 mn_u = 0u;
    if (j < 4u) {
        sc_u = (qs_u32)(blocks[boff + 4u + j] & 63u);
        mn_u = (qs_u32)(blocks[boff + 4u + j + 4u] & 63u);
    } else {
        sc_u = (qs_u32)((blocks[boff + 4u + j + 4u] & 0x0Fu) | ((blocks[boff + 4u + j - 4u] >> 6u) << 4u));
        mn_u = (qs_u32)((blocks[boff + 4u + j + 4u] >> 4u) | ((blocks[boff + 4u + j] >> 6u) << 4u));
    }
    const qs_u32 chunk64 = elem >> 6u; // 0..3
    const qs_u32 in64 = elem & 63u;
    const qs_u8 qbyte = blocks[boff + 16u + chunk64 * 32u + (in64 & 31u)];
    const qs_u32 q4 = (in64 < 32u) ? (qs_u32)(qbyte & 0x0Fu) : (qs_u32)((qbyte >> 4u) & 0x0Fu);
    const float val = d * (float)sc_u * (float)q4 - dmin * (float)mn_u;
    out[idx] = qs_f32_to_bf16_rne(val);
}

// ── 9. HINT8-H256 (1-warp register-resident inverse FWHT-256, zero shared memory) -> BF16 ──
QS_KERNEL qs_fmt_decode_hint8_h256_bf16(
    QS_BUF_IN(qs_i8, w_q, 0),
    QS_BUF_IN(float, w_s, 1),
    QS_BUF_OUT(qs_bf16, out, 2),
    QS_PARAM(QsFormatDecodeParams, p, 3)
    QS_METAL_ATTRS
) {
    const qs_u32 blk = QS_BLOCK_IDX_X();
    const qs_u32 base = blk * 256u;
    if (base >= p.num_elems) return;
    const qs_u32 lane = QS_LANE_ID();
    const float sc = w_s[blk];
    const float inv_sqrt_256 = 0.0625f;

    float v0 = (float)w_q[base + lane * 8u + 0u] * sc;
    float v1 = (float)w_q[base + lane * 8u + 1u] * sc;
    float v2 = (float)w_q[base + lane * 8u + 2u] * sc;
    float v3 = (float)w_q[base + lane * 8u + 3u] * sc;
    float v4 = (float)w_q[base + lane * 8u + 4u] * sc;
    float v5 = (float)w_q[base + lane * 8u + 5u] * sc;
    float v6 = (float)w_q[base + lane * 8u + 6u] * sc;
    float v7 = (float)w_q[base + lane * 8u + 7u] * sc;

    // Intra-lane H8 butterflies (strides 1, 2, 4)
    { float a = v0 + v1, b = v0 - v1; v0 = a; v1 = b; }
    { float a = v2 + v3, b = v2 - v3; v2 = a; v3 = b; }
    { float a = v4 + v5, b = v4 - v5; v4 = a; v5 = b; }
    { float a = v6 + v7, b = v6 - v7; v6 = a; v7 = b; }

    { float a = v0 + v2, b = v0 - v2; v0 = a; v2 = b; }
    { float a = v1 + v3, b = v1 - v3; v1 = a; v3 = b; }
    { float a = v4 + v6, b = v4 - v6; v4 = a; v6 = b; }
    { float a = v5 + v7, b = v5 - v7; v5 = a; v7 = b; }

    { float a = v0 + v4, b = v0 - v4; v0 = a; v4 = b; }
    { float a = v1 + v5, b = v1 - v5; v1 = a; v5 = b; }
    { float a = v2 + v6, b = v2 - v6; v2 = a; v6 = b; }
    { float a = v3 + v7, b = v3 - v7; v3 = a; v7 = b; }

    // Cross-lane H32 butterflies (strides 8, 16, 32, 64, 128 -> lane xor masks 1, 2, 4, 8, 16)
    for (qs_u32 mask = 1u; mask <= 16u; mask <<= 1u) {
        const bool hi = (lane & mask) != 0u;
        float p0 = QS_SHFL_XOR_F32(v0, mask); v0 = hi ? (p0 - v0) : (v0 + p0);
        float p1 = QS_SHFL_XOR_F32(v1, mask); v1 = hi ? (p1 - v1) : (v1 + p1);
        float p2 = QS_SHFL_XOR_F32(v2, mask); v2 = hi ? (p2 - v2) : (v2 + p2);
        float p3 = QS_SHFL_XOR_F32(v3, mask); v3 = hi ? (p3 - v3) : (v3 + p3);
        float p4 = QS_SHFL_XOR_F32(v4, mask); v4 = hi ? (p4 - v4) : (v4 + p4);
        float p5 = QS_SHFL_XOR_F32(v5, mask); v5 = hi ? (p5 - v5) : (v5 + p5);
        float p6 = QS_SHFL_XOR_F32(v6, mask); v6 = hi ? (p6 - v6) : (v6 + p6);
        float p7 = QS_SHFL_XOR_F32(v7, mask); v7 = hi ? (p7 - v7) : (v7 + p7);
    }

    out[base + lane * 8u + 0u] = qs_f32_to_bf16_rne(v0 * inv_sqrt_256);
    out[base + lane * 8u + 1u] = qs_f32_to_bf16_rne(v1 * inv_sqrt_256);
    out[base + lane * 8u + 2u] = qs_f32_to_bf16_rne(v2 * inv_sqrt_256);
    out[base + lane * 8u + 3u] = qs_f32_to_bf16_rne(v3 * inv_sqrt_256);
    out[base + lane * 8u + 4u] = qs_f32_to_bf16_rne(v4 * inv_sqrt_256);
    out[base + lane * 8u + 5u] = qs_f32_to_bf16_rne(v5 * inv_sqrt_256);
    out[base + lane * 8u + 6u] = qs_f32_to_bf16_rne(v6 * inv_sqrt_256);
    out[base + lane * 8u + 7u] = qs_f32_to_bf16_rne(v7 * inv_sqrt_256);
}

// ── 10. HINT4L-G16 unpack (4-bit signed nibble + per-16 group scale -> scaled-INT8) ──
QS_KERNEL qs_fmt_decode_hint4l_g16_i8(
    QS_BUF_IN(qs_u8, w_packed, 0),
    QS_BUF_IN(qs_u8, group_scales, 1),
    QS_BUF_OUT(qs_i8, q_out, 2),
    QS_PARAM(QsFormatDecodeParams, p, 3)
    QS_METAL_ATTRS
) {
    const qs_u32 idx = QS_BLOCK_IDX_X() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X();
    if (idx >= p.num_elems) return;
    const qs_u8 pk = w_packed[idx >> 1u];
    const qs_i32 q4 = (qs_i32)((pk >> ((idx & 1u) * 4u)) & 0x0Fu) - 8;
    const qs_i32 gs = (qs_i32)group_scales[idx >> 4u];
    qs_i32 scaled = q4 * gs;
    if (scaled > 127) scaled = 127;
    if (scaled < -127) scaled = -127;
    q_out[idx] = (qs_i8)scaled;
}
