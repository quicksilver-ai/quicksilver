// SPDX-License-Identifier: Apache-2.0
// Swappable quantized weight loaders for NaxBf16MatmulCore (quickgroup-nax-bf16):
//   - Fp8E4m3WeightLoader (row-major [N, K] OCP FP8 E4M3FN + per-row f32 scale)
//   - GgufQ40WeightLoader (row-major [N, K/32] 18-byte GGUF Q4_0 blocks)
//   - GgufQ80WeightLoader (row-major [N, K/32] 34-byte GGUF Q8_0 blocks)
//   - Mxfp4WeightLoader   (row-major [N, K/32] 17-byte OCP MXFP4 blocks with e8m0 == 0 exact bit-decode)
// Requires `qs_kernel.h` to be concatenated/included before this unit.

// ── Format-specific inline scalar/block decoders (GGUF Q4_0 / Q8_0 live in qs_kernel.h) ──

// OCP FP8 E4M3FN (1 sign, 4 exp bias=7, 3 mant, no Inf, 0x7F/0xFF=NaN) -> f32.
QS_FUNC QS_FORCEINLINE float qs_fmt_fp8_e4m3_to_f32(qs_u8 bits) {
    const qs_u32 sign = ((qs_u32)(bits & 0x80u)) << 24u;
    const qs_u32 exp = (qs_u32)((bits >> 3u) & 0x0Fu);
    const qs_u32 mant = (qs_u32)(bits & 0x07u);
    if (exp == 0x0Fu && mant == 0x07u) {
        return qs_bits_to_f32(0x7fc00000u);
    }
    if (exp == 0u) {
        const qs_u32 mag_bits = qs_f32_to_bits((float)mant * 0.001953125f);
        return qs_bits_to_f32(sign | mag_bits);
    }
    return qs_bits_to_f32(sign | ((exp + 120u) << 23u) | (mant << 20u));
}

// OCP FP4 E2M1 nibble (bit 3 = sign, bits 0..2 = {0, 0.5, 1, 1.5, 2, 3, 4, 6}) -> f32.
QS_FUNC QS_FORCEINLINE float qs_fmt_e2m1_to_f32(qs_u8 nib) {
    const qs_u32 sign = ((qs_u32)(nib & 0x08u)) << 28u;
    const qs_u32 m = (qs_u32)(nib & 0x07u);
    qs_u32 mag_bits = 0x00000000u;
    switch (m) {
        case 0u: mag_bits = 0x00000000u; break; // 0.0
        case 1u: mag_bits = 0x3f000000u; break; // 0.5
        case 2u: mag_bits = 0x3f800000u; break; // 1.0
        case 3u: mag_bits = 0x3fc00000u; break; // 1.5
        case 4u: mag_bits = 0x40000000u; break; // 2.0
        case 5u: mag_bits = 0x40400000u; break; // 3.0
        case 6u: mag_bits = 0x40800000u; break; // 4.0
        default: mag_bits = 0x40c00000u; break; // 6.0
    }
    return qs_bits_to_f32(sign | mag_bits);
}

// OCP MXFP4 scaled nibble decoder with exact bit-decode for e8m0 == 0.
// For e8m0 == 0, ((qs_u32)e8m0 << 23u) yields +0.0f rather than 2^-127 (FP32 subnormal), so
// e8m0 == 0 must be decoded explicitly: codes 4..7 ({2,3,4,6} * 2^-127) yield normal FP32/BF16
// values ({2^-126, 1.5*2^-126, 2^-125, 1.5*2^-125}), while codes 1..3 yield FP32 subnormals
// (as does e8m0 == 1 with code 1 on the multiply path).
QS_FUNC QS_FORCEINLINE float qs_fmt_mxfp4_scale_nib_f32(qs_u8 nib, qs_u8 e8m0) {
    if (e8m0 == 255u) {
        return qs_bits_to_f32(0x7fc00000u);
    }
    if (e8m0 == 0u) {
        const qs_u32 sign = ((qs_u32)(nib & 0x08u)) << 28u;
        const qs_u32 m = (qs_u32)(nib & 0x07u);
        qs_u32 mag_bits = 0x00000000u;
        switch (m) {
            case 0u: mag_bits = 0x00000000u; break; // 0.0
            case 1u: mag_bits = 0x00200000u; break; // 0.5 * 2^-127
            case 2u: mag_bits = 0x00400000u; break; // 1.0 * 2^-127
            case 3u: mag_bits = 0x00600000u; break; // 1.5 * 2^-127
            case 4u: mag_bits = 0x00800000u; break; // 2.0 * 2^-127 = 2^-126 (normal)
            case 5u: mag_bits = 0x00c00000u; break; // 3.0 * 2^-127 = 1.5 * 2^-126 (normal)
            case 6u: mag_bits = 0x01000000u; break; // 4.0 * 2^-127 = 2^-125 (normal)
            default: mag_bits = 0x01400000u; break; // 6.0 * 2^-127 = 1.5 * 2^-125 (normal)
        }
        return qs_bits_to_f32(sign | mag_bits);
    }
    const float scale = qs_bits_to_f32(((qs_u32)e8m0) << 23u);
    return qs_fmt_e2m1_to_f32(nib) * scale;
}

// OCP MXFP4 element decoder: 17-byte block (16B interleaved E2M1 pairs [0..15] + u8 e8m0 at [16]).
QS_FUNC QS_FORCEINLINE float qs_fmt_mxfp4_elem_to_f32(
    QS_GLOBAL_CONST_PTR(qs_u8) blk_ptr,
    qs_u32 elem_in_blk
) {
    const qs_u8 packed = blk_ptr[elem_in_blk >> 1u];
    const qs_u8 nib = ((elem_in_blk & 1u) == 0u) ? (qs_u8)(packed & 0x0Fu) : (qs_u8)((packed >> 4u) & 0x0Fu);
    return qs_fmt_mxfp4_scale_nib_f32(nib, blk_ptr[16u]);
}

namespace qs_hooks {

/// Swappable FP8 E4M3 weight loader (`.weight` slot, `in_arity = 0`, `fp8_e4m3 -> bf16`).
/// Layout: row-major `[N, K]` FP8 E4M3FN `u8` weights + per-row `f32` scale `w_scales[N]`.
struct Fp8E4m3WeightLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = false;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR qs_u32 k_quantum = 32u;

    static constexpr qs_u32 tgp_stride(qs_u32 bk) {
        return bk + 8u;
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        const float v = qs_fmt_fp8_e4m3_to_f32(ctx.qs__op_w_fp8[ctx.k_idx]) * ctx.qs__op_w_scales[ctx.col_idx];
        return qs_f32_to_bf16_rne(v);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    struct State {
        int row;
        int col_base;
        size_t row_off;
        float row_scale;
        bool valid;
    };

    struct Reg {
        qs_u8 q[16];
    };

    template <qs_u32 BM, qs_u32 BN, qs_u32 BK, qs_u32 NT, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE State init(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params),
        int n0,
        int N,
        int K,
        int tid
    ) {
        QS_STATIC_ASSERT(BK == 32u, "Fp8E4m3WeightLoader requires BK == 32");
        QS_STATIC_ASSERT(NT == BN * 2u, "Fp8E4m3WeightLoader requires NT == 2 * BN");
        (void)BM;
        State s;
        s.row = tid >> 1;
        s.col_base = (tid & 1) << 4;
        const int global_n = n0 + s.row;
        s.valid = (global_n < N);
        s.row_off = s.valid ? ((size_t)global_n * (size_t)K + (size_t)s.col_base) : 0u;
        s.row_scale = s.valid ? b.qs__op_w_scales[global_n] : 0.0f;
        return s;
    }

    template <qs_u32 BM, qs_u32 BN, qs_u32 BK, qs_u32 NT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE Reg fetch(
        const thread State& s,
        QS_CONST_REF(Bindings) b,
        int step
    ) {
        (void)BM;
        (void)BN;
        (void)NT;
        Reg r;
        if (s.valid) {
            const device qs_u8* src = b.qs__op_w_fp8 + s.row_off + (size_t)step * (size_t)BK;
#pragma clang loop unroll(full)
            for (int j = 0; j < 16; ++j) {
                r.q[j] = src[j];
            }
        } else {
#pragma clang loop unroll(full)
            for (int j = 0; j < 16; ++j) {
                r.q[j] = 0u;
            }
        }
        return r;
    }

    template <qs_u32 BM, qs_u32 BN, qs_u32 BK, qs_u32 SMB_STRIDE, qs_u32 NT>
    static QS_DEVICE QS_FORCEINLINE void store_tgp(
        const thread State& s,
        const thread Reg& r,
        threadgroup bfloat* smB
    ) {
        (void)BM;
        (void)BN;
        (void)BK;
        (void)NT;
        threadgroup bfloat* dst = smB + (size_t)s.row * (size_t)SMB_STRIDE + (size_t)s.col_base;
        if (s.valid) {
            const float sc = s.row_scale;
#pragma clang loop unroll(full)
            for (int j = 0; j < 16; ++j) {
                dst[j] = bfloat(qs_fmt_fp8_e4m3_to_f32(r.q[j]) * sc);
            }
        } else {
#pragma clang loop unroll(full)
            for (int j = 0; j < 16; ++j) {
                dst[j] = bfloat(0.0f);
            }
        }
    }
#endif
};

/// Swappable GGUF Q4_0 weight loader (`.weight` slot, `in_arity = 0`, `gguf_q4_0 -> bf16`).
/// Layout: row-major `[N, K/32]` 18-byte `Q4_0` blocks packed as `u8` (`f16 d` + 16B split-half nibbles).
struct GgufQ40WeightLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = false;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR qs_u32 k_quantum = 32u;

    static constexpr qs_u32 tgp_stride(qs_u32 bk) {
        return bk + 8u;
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 blk = ctx.k_idx >> 5u;
        const qs_u32 elem = ctx.k_idx & 31u;
        const float v = qs_gguf_q4_0_decode_elem(ctx.qs__op_w_blocks + (qs_u64)blk * 18u, elem);
        return qs_f32_to_bf16_rne(v);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    struct State {
        int row;
        int half_idx;
        size_t row_blk_off;
        bool valid;
    };

    struct Reg {
        qs_u16 d_bits;
        qs_u8 q[8];
    };

    template <qs_u32 BM, qs_u32 BN, qs_u32 BK, qs_u32 NT, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE State init(
        QS_CONST_REF(Bindings),
        QS_PARAM_REF(Params),
        int n0,
        int N,
        int K,
        int tid
    ) {
        QS_STATIC_ASSERT(BK == 32u, "GgufQ40WeightLoader requires BK == 32");
        QS_STATIC_ASSERT(NT == BN * 2u, "GgufQ40WeightLoader requires NT == 2 * BN");
        (void)BM;
        State s;
        s.row = tid >> 1;
        s.half_idx = tid & 1;
        const int global_n = n0 + s.row;
        const size_t k_blocks = (size_t)K >> 5u;
        s.valid = (global_n < N);
        s.row_blk_off = s.valid ? ((size_t)global_n * k_blocks * 18u) : 0u;
        return s;
    }

    template <qs_u32 BM, qs_u32 BN, qs_u32 BK, qs_u32 NT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE Reg fetch(
        const thread State& s,
        QS_CONST_REF(Bindings) b,
        int step
    ) {
        (void)BM;
        (void)BN;
        (void)BK;
        (void)NT;
        Reg r;
        if (s.valid) {
            const device qs_u8* blk = b.qs__op_w_blocks + s.row_blk_off + (size_t)step * 18u;
            r.d_bits = qs_fmt_read_u16_le(blk);
            const device qs_u8* qsrc = blk + 2u + (size_t)(s.half_idx << 3);
#pragma clang loop unroll(full)
            for (int j = 0; j < 8; ++j) {
                r.q[j] = qsrc[j];
            }
        } else {
            r.d_bits = 0u;
#pragma clang loop unroll(full)
            for (int j = 0; j < 8; ++j) {
                r.q[j] = 0u;
            }
        }
        return r;
    }

    template <qs_u32 BM, qs_u32 BN, qs_u32 BK, qs_u32 SMB_STRIDE, qs_u32 NT>
    static QS_DEVICE QS_FORCEINLINE void store_tgp(
        const thread State& s,
        const thread Reg& r,
        threadgroup bfloat* smB
    ) {
        (void)BM;
        (void)BN;
        (void)BK;
        (void)NT;
        const size_t lo_off = (size_t)s.row * (size_t)SMB_STRIDE + (size_t)(s.half_idx << 3);
        threadgroup bfloat* dst_lo = smB + lo_off;
        threadgroup bfloat* dst_hi = dst_lo + 16u;
        if (s.valid) {
            const float d = qs_fmt_f16_bits_to_f32(r.d_bits);
#pragma clang loop unroll(full)
            for (int j = 0; j < 8; ++j) {
                const QsGgufQ40Pair pair = qs_gguf_q4_0_decode_pair(r.q[j], d);
                dst_lo[j] = bfloat(pair.lo);
                dst_hi[j] = bfloat(pair.hi);
            }
        } else {
#pragma clang loop unroll(full)
            for (int j = 0; j < 8; ++j) {
                dst_lo[j] = bfloat(0.0f);
                dst_hi[j] = bfloat(0.0f);
            }
        }
    }
#endif
};

/// Swappable GGUF Q8_0 weight loader (`.weight` slot, `in_arity = 0`, `gguf_q8_0 -> bf16`).
/// Layout: row-major `[N, K/32]` 34-byte `Q8_0` blocks packed as `u8` (`f16 d` + 32B signed `i8`).
struct GgufQ80WeightLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = false;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR qs_u32 k_quantum = 32u;

    static constexpr qs_u32 tgp_stride(qs_u32 bk) {
        return bk + 8u;
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 blk = ctx.k_idx >> 5u;
        const qs_u32 elem = ctx.k_idx & 31u;
        const float v = qs_gguf_q8_0_decode_elem(ctx.qs__op_w_blocks + (qs_u64)blk * 34u, elem);
        return qs_f32_to_bf16_rne(v);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    struct State {
        int row;
        int col_base;
        size_t row_blk_off;
        bool valid;
    };

    struct Reg {
        qs_u16 d_bits;
        qs_i8 q[16];
    };

    template <qs_u32 BM, qs_u32 BN, qs_u32 BK, qs_u32 NT, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE State init(
        QS_CONST_REF(Bindings),
        QS_PARAM_REF(Params),
        int n0,
        int N,
        int K,
        int tid
    ) {
        QS_STATIC_ASSERT(BK == 32u, "GgufQ80WeightLoader requires BK == 32");
        QS_STATIC_ASSERT(NT == BN * 2u, "GgufQ80WeightLoader requires NT == 2 * BN");
        (void)BM;
        State s;
        s.row = tid >> 1;
        s.col_base = (tid & 1) << 4;
        const int global_n = n0 + s.row;
        const size_t k_blocks = (size_t)K >> 5u;
        s.valid = (global_n < N);
        s.row_blk_off = s.valid ? ((size_t)global_n * k_blocks * 34u) : 0u;
        return s;
    }

    template <qs_u32 BM, qs_u32 BN, qs_u32 BK, qs_u32 NT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE Reg fetch(
        const thread State& s,
        QS_CONST_REF(Bindings) b,
        int step
    ) {
        (void)BM;
        (void)BN;
        (void)BK;
        (void)NT;
        Reg r;
        if (s.valid) {
            const device qs_u8* blk = b.qs__op_w_blocks + s.row_blk_off + (size_t)step * 34u;
            r.d_bits = qs_fmt_read_u16_le(blk);
            const device qs_u8* qsrc = blk + 2u + (size_t)s.col_base;
#pragma clang loop unroll(full)
            for (int j = 0; j < 16; ++j) {
                r.q[j] = (qs_i8)qsrc[j];
            }
        } else {
            r.d_bits = 0u;
#pragma clang loop unroll(full)
            for (int j = 0; j < 16; ++j) {
                r.q[j] = 0;
            }
        }
        return r;
    }

    template <qs_u32 BM, qs_u32 BN, qs_u32 BK, qs_u32 SMB_STRIDE, qs_u32 NT>
    static QS_DEVICE QS_FORCEINLINE void store_tgp(
        const thread State& s,
        const thread Reg& r,
        threadgroup bfloat* smB
    ) {
        (void)BM;
        (void)BN;
        (void)BK;
        (void)NT;
        threadgroup bfloat* dst = smB + (size_t)s.row * (size_t)SMB_STRIDE + (size_t)s.col_base;
        if (s.valid) {
            const float d = qs_fmt_f16_bits_to_f32(r.d_bits);
#pragma clang loop unroll(full)
            for (int j = 0; j < 16; ++j) {
                dst[j] = bfloat(qs_gguf_q8_0_decode_val(r.q[j], d));
            }
        } else {
#pragma clang loop unroll(full)
            for (int j = 0; j < 16; ++j) {
                dst[j] = bfloat(0.0f);
            }
        }
    }
#endif
};

/// Swappable OCP MXFP4 weight loader (`.weight` slot, `in_arity = 0`, `mxfp4 -> bf16`).
/// Layout: row-major `[N, K/32]` 17-byte blocks (16B interleaved E2M1 pairs `[0..15]` + `u8 e8m0` at `[16]`).
struct Mxfp4WeightLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = false;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR qs_u32 k_quantum = 32u;

    static constexpr qs_u32 tgp_stride(qs_u32 bk) {
        return bk + 8u;
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 blk = ctx.k_idx >> 5u;
        const qs_u32 elem = ctx.k_idx & 31u;
        const float v = qs_fmt_mxfp4_elem_to_f32(ctx.qs__op_w_blocks + (qs_u64)blk * 17u, elem);
        return qs_f32_to_bf16_rne(v);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    struct State {
        int row;
        int half_idx;
        size_t row_blk_off;
        bool valid;
    };

    struct Reg {
        qs_u8 e8m0;
        qs_u8 q[8];
    };

    template <qs_u32 BM, qs_u32 BN, qs_u32 BK, qs_u32 NT, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE State init(
        QS_CONST_REF(Bindings),
        QS_PARAM_REF(Params),
        int n0,
        int N,
        int K,
        int tid
    ) {
        QS_STATIC_ASSERT(BK == 32u, "Mxfp4WeightLoader requires BK == 32");
        QS_STATIC_ASSERT(NT == BN * 2u, "Mxfp4WeightLoader requires NT == 2 * BN");
        (void)BM;
        State s;
        s.row = tid >> 1;
        s.half_idx = tid & 1;
        const int global_n = n0 + s.row;
        const size_t k_blocks = (size_t)K >> 5u;
        s.valid = (global_n < N);
        s.row_blk_off = s.valid ? ((size_t)global_n * k_blocks * 17u) : 0u;
        return s;
    }

    template <qs_u32 BM, qs_u32 BN, qs_u32 BK, qs_u32 NT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE Reg fetch(
        const thread State& s,
        QS_CONST_REF(Bindings) b,
        int step
    ) {
        (void)BM;
        (void)BN;
        (void)BK;
        (void)NT;
        Reg r;
        if (s.valid) {
            const device qs_u8* blk = b.qs__op_w_blocks + s.row_blk_off + (size_t)step * 17u;
            r.e8m0 = blk[16u];
            const device qs_u8* qsrc = blk + (size_t)(s.half_idx << 3);
#pragma clang loop unroll(full)
            for (int j = 0; j < 8; ++j) {
                r.q[j] = qsrc[j];
            }
        } else {
            r.e8m0 = 127u;
#pragma clang loop unroll(full)
            for (int j = 0; j < 8; ++j) {
                r.q[j] = 0u;
            }
        }
        return r;
    }

    template <qs_u32 BM, qs_u32 BN, qs_u32 BK, qs_u32 SMB_STRIDE, qs_u32 NT>
    static QS_DEVICE QS_FORCEINLINE void store_tgp(
        const thread State& s,
        const thread Reg& r,
        threadgroup bfloat* smB
    ) {
        (void)BM;
        (void)BN;
        (void)BK;
        (void)NT;
        threadgroup bfloat* dst = smB + (size_t)s.row * (size_t)SMB_STRIDE + (size_t)(s.half_idx << 4);
        if (s.valid) {
            if (r.e8m0 == 0u || r.e8m0 == 255u) {
#pragma clang loop unroll(full)
                for (int j = 0; j < 8; ++j) {
                    const qs_u8 packed = r.q[j];
                    dst[j * 2 + 0] = bfloat(qs_fmt_mxfp4_scale_nib_f32((qs_u8)(packed & 0x0Fu), r.e8m0));
                    dst[j * 2 + 1] = bfloat(qs_fmt_mxfp4_scale_nib_f32((qs_u8)((packed >> 4u) & 0x0Fu), r.e8m0));
                }
            } else {
                const float scale = qs_bits_to_f32(((qs_u32)r.e8m0) << 23u);
#pragma clang loop unroll(full)
                for (int j = 0; j < 8; ++j) {
                    const qs_u8 packed = r.q[j];
                    dst[j * 2 + 0] = bfloat(qs_fmt_e2m1_to_f32((qs_u8)(packed & 0x0Fu)) * scale);
                    dst[j * 2 + 1] = bfloat(qs_fmt_e2m1_to_f32((qs_u8)((packed >> 4u) & 0x0Fu)) * scale);
                }
            }
        } else {
#pragma clang loop unroll(full)
            for (int j = 0; j < 16; ++j) {
                dst[j] = bfloat(0.0f);
            }
        }
    }
#endif
};

} // namespace qs_hooks
