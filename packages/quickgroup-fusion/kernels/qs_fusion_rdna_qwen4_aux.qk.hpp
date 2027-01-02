// SPDX-License-Identifier: Apache-2.0
// Portable C++14 `quickgroup-fusion` Qwen4 RDNA Form A auxiliary kernels (#207):
// Closes every non-WMMA row/elementwise/prep op required for the complete end-to-end
// Qwen4 125B-A6B + QSA + DFlash-2 forward pass on AMD RDNA (gfx1151, gfx1201) and Metal/CUDA:
//   1. `qs_fusion_init_hc_f32`         : broadcast emb[B, H] -> res_hc[B, 4, H]
//   2. `qs_fusion_hc_norm_q8_f32`      : grouped RMSNorm[B, 4, H] -> f32 + optional Q8_1
//   3. `qs_fusion_hc_pre_mix_q8_f32`   : 0.25 * sum_{c=0..3} xn[c] * sigmoid(gate[c]) -> f32 + Q8_1
//   4. `qs_fusion_scale_silu_q8_f32`   : silu(0.25 * x) -> Q8_1 (HC bottleneck)
//   5. `qs_fusion_conv4_silu_f32`      : GDN causal depthwise conv1d (k=4, hist=3) + SiLU + B=1..8 ckpts
//   6. `qs_fusion_ple_gate_f32`        : PLE Layer-1 signed-sqrt-sigmoid gate
//   7. `qs_fusion_qsa_qk_rope_f32`     : Q/gate split + QK RMSNorm (D=256) + partial NeoX RoPE (64, llama.cpp theta=1e7) + KV append
//   8. `qs_fusion_qsa_iprep_f32`       : QSA indexer Q RMSNorm (D=128) + partial RoPE (64, llama.cpp theta=1e7) + raw K cache append
//   9. `qs_fusion_qsa_pool_f16`        : QSA indexer 4-key mean -> RMSNorm (D=128) -> partial RoPE (64, llama.cpp theta=1e7) -> f16 bits
//  10. `qs_fusion_moe_router_f32`      : softmax[256] + deterministic top-8 + weight renorm
//  11. `qs_fusion_swiglu_q8_f32`       : silu(gate) * up -> f32 or Q8_1
//  12. `qs_fusion_rowdot_f32`          : row dot product [B, K] . w[K] -> out[B] (shared expert gate)
//  13. `qs_fusion_gemv_bf16_f32`       : batched BF16 [M, K] x F32 [B, K] GEMV (B=1..8, single weight read)
//  14. `qs_fusion_rmsnorm_q8_f32`      : RMSNorm[B, H] -> f32 + optional Q8_1 (final norm & DFlash-2)
//  15. `qs_fusion_df_qk_norm_rope_f32` : DFlash-2 QK RMSNorm (D=128) + full NeoX RoPE (half=64, MLX 0.33.0 theta=1e7) + 2048-ring inject
//  16. `qs_fusion_gemv_f32_f32`        : batched F32 [M, K] x F32 [B, K] GEMV (any B >= 1 in 8-token chunks)
//  17. `qs_fusion_copy_strided_f32`    : 2D strided F32 row copy (DFlash-2 tap capture & GPU checkpoint copy)
//
// Zero backend-specific namespaces, zero external libcalls (`-nogpulib -nogpuinc`), zero spills.
#include "qs_kernel.h"
#include "qs_rdna_qwen4_aux_abi.h"

// ABI Parameter Structs are generated from `packages/quickgroup-fusion/qs_rdna_qwen4_aux_abi.zig` (`qs_rdna_qwen4_aux_abi.h`).

// ---------------------------------------------------------------------------
// Freestanding IEEE-754 Math Helpers (zero external libcalls, 0-ULP portable)
// ---------------------------------------------------------------------------

// Uses single-owner freestanding `qs_exp_freestanding_f32`, `qs_sigmoid_freestanding_f32`,
// `qs_silu_freestanding_f32`, and `qs_swiglu_freestanding_f32` from `qs_kernel.h`.

// ---------------------------------------------------------------------------
// Single-owner RoPE helpers (#389)
// - QSA (`ROPE_DIM=64`): llama.cpp ggml-cuda/rope.cu (`theta_scale = powf(1e7, -2/64)`,
//   `freq[i] = powf(theta_scale, i)`), matching `packages/quickgroup-rdna-attn/kernels/gfx1151/qsa_qk_rope_kv16.s`.
// - DFlash2 (`ROPE_DIM=128`): MLX 0.33.0 RoPE (`inv_freq[i] = exp2(-(i/64) * log2(1e7))`,
//   NeoX order `a*c - b*s` and `a*s + b*c`), matching Metal `#388`.
// Both share `qs_aux_sincos_df_fma_f32` and refuse any `rope_theta != 1e7` at callers (`Error.UnsupportedRopeTheta`).
// ---------------------------------------------------------------------------

struct QsAuxSinCos {
    float s;
    float c;
};

struct QsAuxTwoSum {
    float s;
    float e;
};

QS_FUNC QS_FORCEINLINE QsAuxTwoSum qs_aux_two_sum_f32(float a, float b) {
    QsAuxTwoSum r;
    const float s = a + b;
    const float v = s - a;
    r.s = s;
    r.e = (a - (s - v)) + (b - v);
    return r;
}

// Freestanding double-float FMA Cody-Waite sincos (0 double, 0 libcalls, 0 spills,
// <= 1 ULP vs libm sinf/cosf across |x| <= 16M, 0-ULP portable across Metal/CUDA/HIP/CPU).
QS_FUNC QS_FORCEINLINE QsAuxSinCos qs_aux_sincos_df_fma_f32(float x) {
    const float inv_hi = qs_bits_to_f32(0x3f22f983u); // hi(2/pi)
    const float inv_lo = qs_bits_to_f32(0x32dc9c88u); // lo(2/pi)
    const float c1 = qs_bits_to_f32(0x3fc90fdbu);     // hi(pi/2)
    const float c2 = qs_bits_to_f32(0xb33bbd2eu);     // mid(pi/2)
    const float c3 = qs_bits_to_f32(0xa6f72cedu);     // lo(pi/2)

    const float q_hi = x * inv_hi;
    const float k0 = qs_rint_rne(q_hi);
    const float q_lo = qs_fma(x, inv_hi, -q_hi);
    const float rem = (q_hi - k0) + qs_fma(x, inv_lo, q_lo);
    const float dk = qs_rint_rne(rem);
    const float kf = k0 + dk;
    const qs_i32 q = (qs_i32)kf;

    const float p1_hi = kf * c1;
    const float p1_lo = qs_fma(kf, c1, -p1_hi);
    const QsAuxTwoSum ts1 = qs_aux_two_sum_f32(x, -p1_hi);
    const QsAuxTwoSum ts2 = qs_aux_two_sum_f32(ts1.s, -p1_lo);
    float e = ts1.e + ts2.e;

    const float p2_hi = kf * c2;
    const float p2_lo = qs_fma(kf, c2, -p2_hi);
    const QsAuxTwoSum ts3 = qs_aux_two_sum_f32(ts2.s, -p2_hi);
    e = e + (ts3.e - p2_lo);

    const QsAuxTwoSum ts4 = qs_aux_two_sum_f32(ts3.s, -(kf * c3));
    e = e + ts4.e;

    const QsAuxTwoSum tsr = qs_aux_two_sum_f32(ts4.s, e);
    const float r = tsr.s;
    const float dr = tsr.e;
    const float r2 = r * r;

    float sp = qs_bits_to_f32(0xb2d7322bu);           // -1/11!
    sp = qs_fma(sp, r2, qs_bits_to_f32(0x3638ef1du)); // +1/9!
    sp = qs_fma(sp, r2, qs_bits_to_f32(0xb9500d01u)); // -1/7!
    sp = qs_fma(sp, r2, qs_bits_to_f32(0x3c088889u)); // +1/5!
    sp = qs_fma(sp, r2, qs_bits_to_f32(0xbe2aaaabu)); // -1/3!
    const float s = qs_fma(r * r2, sp, r);

    float cp = qs_bits_to_f32(0xb493f27eu);           // -1/10!
    cp = qs_fma(cp, r2, qs_bits_to_f32(0x37d00d01u)); // +1/8!
    cp = qs_fma(cp, r2, qs_bits_to_f32(0xbab60b61u)); // -1/6!
    cp = qs_fma(cp, r2, qs_bits_to_f32(0x3d2aaaabu)); // +1/4!
    cp = qs_fma(cp, r2, qs_bits_to_f32(0xbf000000u)); // -1/2!
    const float c = qs_fma(r2, cp, 1.0f);

    const float s_out = qs_fma(dr, c, s);
    const float c_out = qs_fma(-dr, s, c);

    QsAuxSinCos res;
    const qs_u32 quad = (qs_u32)q & 3u;
    if (quad == 0u) {
        res.s = s_out;
        res.c = c_out;
    } else if (quad == 1u) {
        res.s = c_out;
        res.c = -s_out;
    } else if (quad == 2u) {
        res.s = -s_out;
        res.c = -c_out;
    } else {
        res.s = -c_out;
        res.c = s_out;
    }
    return res;
}

// Exact bits of powf(powf(1e7, -2/64), i) for i = 0..31 (matches qsa_qk_rope_kv16.s .Ltab).
#if defined(__METAL_VERSION__)
QS_UNUSED constant qs_u32 qs_aux_llama_rope_freq_bits_d64[32] = {
#elif defined(__CUDACC_RTC__)
static __constant__ const qs_u32 qs_aux_llama_rope_freq_bits_d64[32] = {
#elif defined(__CUDA__) || (defined(__HIP__) && defined(__AMDGCN__))
QS_UNUSED __attribute__((constant)) static const qs_u32 qs_aux_llama_rope_freq_bits_d64[32] = {
#else
QS_UNUSED static constexpr qs_u32 qs_aux_llama_rope_freq_bits_d64[32] = {
#endif
    0x3f800000u, 0x3f1ab32bu, 0x3ebaf81au, 0x3e61f835u,
    0x3e088d77u, 0x3da50956u, 0x3d47763eu, 0x3cf11175u,
    0x3c91ad38u, 0x3c301051u, 0x3bd4ca13u, 0x3b80967du,
    0x3b1b690cu, 0x3abbd3ebu, 0x3a6301e0u, 0x3a092e01u,
    0x39a5cb5eu, 0x394860bfu, 0x38f22ce1u, 0x3892587du,
    0x3830df50u, 0x37d5c440u, 0x37812daau, 0x371c1fc2u,
    0x36bcb0bfu, 0x36640cc4u, 0x3609cf49u, 0x35a68e4au,
    0x35494c54u, 0x34f34999u, 0x3493048cu, 0x3431af42u
};

template <qs_u32 ROPE_DIM>
QS_FUNC QS_FORCEINLINE float qs_aux_llama_rope_freq_f32(qs_u32 pair) {
    QS_STATIC_ASSERT(ROPE_DIM == 64u, "unsupported rope_dim for llama.cpp 1e7 frequency table");
    return qs_bits_to_f32(qs_aux_llama_rope_freq_bits_d64[pair]);
}

template <qs_u32 ROPE_DIM>
QS_FUNC QS_FORCEINLINE float qs_aux_llama_rope_rotate_neox_f32(qs_u32 pos, qs_u32 d, float a, float b) {
    const qs_u32 half_dim = ROPE_DIM >> 1u;
    const qs_u32 pair = (d < half_dim) ? d : (d - half_dim);
    const float angle = (float)pos * qs_aux_llama_rope_freq_f32<ROPE_DIM>(pair);
    const QsAuxSinCos sc = qs_aux_sincos_df_fma_f32(angle);
    return (d < half_dim)
        ? qs_fma(a, sc.c, -(b * sc.s))
        : qs_fma(a, sc.s, b * sc.c);
}


// Exact bits of Apple Silicon exp2(-((float)i / 64.0f) * log2f(1e7)) for i = 0..63
// (matches MLX 0.33.0 RoPE; 25 entries are +1 ULP vs IEEE-754 exp2f).
#if defined(__METAL_VERSION__)
QS_UNUSED constant qs_u32 qs_aux_mlx_rope_freq_bits_d128[64] = {
#elif defined(__CUDACC_RTC__)
static __constant__ const qs_u32 qs_aux_mlx_rope_freq_bits_d128[64] = {
#elif defined(__CUDA__) || (defined(__HIP__) && defined(__AMDGCN__))
QS_UNUSED __attribute__((constant)) static const qs_u32 qs_aux_mlx_rope_freq_bits_d128[64] = {
#else
QS_UNUSED static constexpr qs_u32 qs_aux_mlx_rope_freq_bits_d128[64] = {
#endif
    0x3f800000u, 0x3f470165u, 0x3f1ab32bu, 0x3ef0843du,
    0x3ebaf81bu, 0x3e9157e2u, 0x3e61f836u, 0x3e2fa92du,
    0x3e088d78u, 0x3dd44d6du, 0x3da50958u, 0x3d804b2au,
    0x3d47763fu, 0x3d1b0e03u, 0x3cf11177u, 0x3cbb65e6u,
    0x3c91ad3au, 0x3c627ce4u, 0x3c301054u, 0x3c08dda5u,
    0x3bd4ca17u, 0x3ba56a40u, 0x3b809680u, 0x3b47eb64u,
    0x3b1b690cu, 0x3af19f06u, 0x3abbd3f1u, 0x3a9202c2u,
    0x3a6301e3u, 0x3a3077b6u, 0x3a092e07u, 0x39d54706u,
    0x39a5cb62u, 0x3980e202u, 0x394860c0u, 0x391bc44fu,
    0x38f22ce7u, 0x38bc423cu, 0x3892587fu, 0x38638730u,
    0x3830df56u, 0x38097e8eu, 0x37d5c443u, 0x37a62cbdu,
    0x37812db0u, 0x3748d66au, 0x371c1fcdu, 0x36f2bb1du,
    0x36bcb0c0u, 0x3692ae75u, 0x36640ccbu, 0x3631472bu,
    0x3609cf51u, 0x35d641cau, 0x35a68e4au, 0x3581798bu,
    0x35494c59u, 0x351c7b6du, 0x34f349a5u, 0x34bd1f8du,
    0x34930497u, 0x346492b5u, 0x3431af44u, 0x340a203du
};

template <qs_u32 ROPE_DIM>
QS_FUNC QS_FORCEINLINE float qs_aux_mlx_rope_freq_f32(qs_u32 pair) {
    QS_STATIC_ASSERT(ROPE_DIM == 128u, "unsupported rope_dim for MLX 1e7 frequency table");
    return qs_bits_to_f32(qs_aux_mlx_rope_freq_bits_d128[pair]);
}

template <qs_u32 ROPE_DIM>
QS_FUNC QS_FORCEINLINE float qs_aux_mlx_rope_rotate_neox_f32(qs_u32 pos, qs_u32 d, float a, float b) {
    const qs_u32 half_dim = ROPE_DIM >> 1u;
    const qs_u32 pair = (d < half_dim) ? d : (d - half_dim);
    const float angle = (float)pos * qs_aux_mlx_rope_freq_f32<ROPE_DIM>(pair);
    const QsAuxSinCos sc = qs_aux_sincos_df_fma_f32(angle);
    return (d < half_dim)
        ? qs_fma(a, sc.c, -(b * sc.s))
        : qs_fma(a, sc.s, b * sc.c);
}

QS_FUNC QS_FORCEINLINE qs_u16 qs_aux_f32_to_f16_bits(float v) {
    const qs_u32 x = qs_f32_to_bits(v);
    const qs_u32 sign = (x >> 16u) & 0x8000u;
    const qs_u32 mag = x & 0x7FFFFFFFu;
    if (mag >= 0x7F800000u) {
        return (qs_u16)(sign | 0x7C00u | ((mag > 0x7F800000u) ? 0x0200u : 0u));
    }
    if (mag > 0x477FEFFFu) {
        return (qs_u16)(sign | 0x7C00u);
    }
    if (mag < 0x38800000u) {
        if (mag < 0x33000000u) return (qs_u16)sign;
        const qs_u32 exp = (mag >> 23u);
        const qs_u32 mant = (mag & 0x007FFFFFu) | 0x00800000u;
        const qs_u32 shift = 113u - exp;
        const qs_u32 round_bit = 1u << (shift + 12u);
        const qs_u32 sticky = ((mant & ((1u << (shift + 12u)) - 1u)) != 0u) ? 1u : 0u;
        const qs_u32 q = mant >> (shift + 13u);
        const qs_u32 inc = ((mant & round_bit) != 0u && (sticky != 0u || (q & 1u) != 0u)) ? 1u : 0u;
        return (qs_u16)(sign | (q + inc));
    }
    const qs_u32 bias = mag - 0x38000000u;
    const qs_u32 lsb = (bias >> 13u) & 1u;
    const qs_u32 rounded = bias + 0x00000FFFu + lsb;
    return (qs_u16)(sign | (rounded >> 13u));
}

// Uses single-owner `qs_tg_reduce_{sum,max,argmax}_f32` and `qs_tg_store_q8_1_f32_block` from `qs_kernel.h`.

// ---------------------------------------------------------------------------
// 1. Broadcast Embedding -> 4 HC Streams (`qs_fusion_init_hc_f32`)
//    Grid: (ceil(B * dim / 256), 1, 1), TG: (256, 1, 1)
// ---------------------------------------------------------------------------
QS_KERNEL qs_fusion_init_hc_f32(
    QS_BUF_OUT(float, res_hc, 0),
    QS_BUF_IN(float, emb, 1),
    QS_PARAM(QsInitHcParams, p, 2)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 gid = QS_TG1_IDX() * 256u + QS_THREAD_IDX_FLAT();
    const qs_u32 total = p.B * p.dim;
    if (gid >= total || p.dim == 0u) return;
    const qs_u32 tok = gid / p.dim;
    const qs_u32 col = gid - tok * p.dim;
    const float v = emb[(qs_u64)gid];
    const qs_u64 base = (qs_u64)tok * 4u * (qs_u64)p.dim + (qs_u64)col;
    res_hc[base + 0u * (qs_u64)p.dim] = v;
    res_hc[base + 1u * (qs_u64)p.dim] = v;
    res_hc[base + 2u * (qs_u64)p.dim] = v;
    res_hc[base + 3u * (qs_u64)p.dim] = v;
}

// ---------------------------------------------------------------------------
// 2. Grouped HC RMSNorm + Optional Q8_1 (`qs_fusion_hc_norm_q8_f32`)
//    Grid: (B * 4, 1, 1), TG: (256, 1, 1). Supports dim multiple of 256 (2048).
// ---------------------------------------------------------------------------
QS_KERNEL qs_fusion_hc_norm_q8_f32(
    QS_BUF_OUT(float, out_f32, 0),
    QS_BUF_IN(float, x_in, 1),
    QS_BUF_IN(float, w_in, 2),
    QS_BUF_OUT(qs_u8, out_q8, 3),
    QS_PARAM(QsHcNormQ8Params, p, 4)
    QS_METAL_TG1_TID_ATTRS
) {
    QS_SHARED(float, s_red, 256);

    const qs_u32 tgid = QS_TG1_IDX();
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (tgid >= p.B * 4u || tid >= 256u || p.dim == 0u || (p.dim & 255u) != 0u) return;

    const qs_u32 c = tgid & 3u;
    const qs_u64 x_base = (qs_u64)tgid * (qs_u64)p.dim;
    const qs_u64 w_base = (qs_u64)c * (qs_u64)p.dim;

    float sq = 0.0f;
    for (qs_u32 col = tid; col < p.dim; col += 256u) {
        const float v = x_in[x_base + (qs_u64)col];
        sq = sq + v * v;
    }
    const float sum_sq = qs_tg_reduce_sum_f32(s_red, tid, 256u, sq);
    const float inv_rms = qs_rsqrt_precise(sum_sq / (float)p.dim + p.eps);

    const qs_u32 grp = tid >> 5u;
    const qs_u32 lane = tid & 31u;
    const qs_u64 q8_base = (qs_u64)tgid * (qs_u64)(p.dim >> 5u) * (qs_u64)QS_BLOCK_BYTES_Q8_1_F32;

    for (qs_u32 base_col = 0u; base_col < p.dim; base_col += 256u) {
        const qs_u32 col = base_col + tid;
        const float y = (x_in[x_base + (qs_u64)col] * inv_rms) * w_in[w_base + (qs_u64)col];
        out_f32[x_base + (qs_u64)col] = y;
        if (p.write_q8 != 0u) {
            const qs_u64 boff = q8_base + (qs_u64)((base_col >> 5u) + grp) * (qs_u64)QS_BLOCK_BYTES_Q8_1_F32;
            qs_tg_store_q8_1_f32_block(out_q8, boff, lane, y, &s_red[grp * 32u], true);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. HC Pre-Mix + Inline Q8_1 (`qs_fusion_hc_pre_mix_q8_f32`)
//    cur[tok, i] = 0.25 * sum_{c=0..3} xn[tok, c, i] * sigmoid(gate[tok, c, i])
//    Grid: (B * (dim / 256), 1, 1), TG: (256, 1, 1)
// ---------------------------------------------------------------------------
QS_KERNEL qs_fusion_hc_pre_mix_q8_f32(
    QS_BUF_OUT(float, cur_out, 0),
    QS_BUF_IN(float, xn_in, 1),
    QS_BUF_IN(float, gate_in, 2),
    QS_BUF_OUT(qs_u8, cur_q8, 3),
    QS_PARAM(QsHcPreMixQ8Params, p, 4)
    QS_METAL_TG1_TID_ATTRS
) {
    QS_SHARED(float, s_qbuf, 256);

    const qs_u32 wgs_per_tok = p.dim >> 8u;
    const qs_u32 tgid = QS_TG1_IDX();
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (wgs_per_tok == 0u || (p.dim & 255u) != 0u || tid >= 256u) return;
    const qs_u32 tok = tgid / wgs_per_tok;
    const qs_u32 wg = tgid - tok * wgs_per_tok;
    if (tok >= p.B) return;

    const qs_u32 col = wg * 256u + tid;
    const qs_u64 sbase = (qs_u64)tok * 4u * (qs_u64)p.dim + (qs_u64)col;
    float acc = 0.0f;
    acc = acc + xn_in[sbase + 0u * (qs_u64)p.dim] * qs_sigmoid_freestanding_f32(gate_in[sbase + 0u * (qs_u64)p.dim]);
    acc = acc + xn_in[sbase + 1u * (qs_u64)p.dim] * qs_sigmoid_freestanding_f32(gate_in[sbase + 1u * (qs_u64)p.dim]);
    acc = acc + xn_in[sbase + 2u * (qs_u64)p.dim] * qs_sigmoid_freestanding_f32(gate_in[sbase + 2u * (qs_u64)p.dim]);
    acc = acc + xn_in[sbase + 3u * (qs_u64)p.dim] * qs_sigmoid_freestanding_f32(gate_in[sbase + 3u * (qs_u64)p.dim]);
    const float y = acc * 0.25f;
    cur_out[(qs_u64)tok * (qs_u64)p.dim + (qs_u64)col] = y;

    const qs_u32 grp = tid >> 5u;
    const qs_u32 lane = tid & 31u;
    const qs_u64 boff = ((qs_u64)tok * (qs_u64)(p.dim >> 5u) + (qs_u64)(wg * 8u + grp)) * (qs_u64)QS_BLOCK_BYTES_Q8_1_F32;
    qs_tg_store_q8_1_f32_block(cur_q8, boff, lane, y, &s_qbuf[grp * 32u], true);
}

// ---------------------------------------------------------------------------
// 4. HC Bottleneck Scale(0.25) + SiLU -> Q8_1 (`qs_fusion_scale_silu_q8_f32`)
//    Grid: (B, 1, 1), TG: (256, 1, 1). n_elems in {32, 64, ..., 256}.
// ---------------------------------------------------------------------------
QS_KERNEL qs_fusion_scale_silu_q8_f32(
    QS_BUF_OUT(qs_u8, out_q8, 0),
    QS_BUF_IN(float, in_f32, 1),
    QS_PARAM(QsScaleSiluQ8Params, p, 2)
    QS_METAL_TG1_TID_ATTRS
) {
    QS_SHARED(float, s_qbuf, 256);

    const qs_u32 tok = QS_TG1_IDX();
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (tok >= p.B || tid >= 256u || p.n_elems == 0u || (p.n_elems & 31u) != 0u || p.n_elems > 256u) return;

    const bool active = (tid < p.n_elems);
    const float y = active
        ? qs_silu_freestanding_f32(in_f32[(qs_u64)tok * (qs_u64)p.in_stride_elems + (qs_u64)tid] * 0.25f)
        : 0.0f;
    const qs_u32 grp = tid >> 5u;
    const qs_u32 lane = tid & 31u;
    const qs_u64 boff = ((qs_u64)tok * (qs_u64)(p.n_elems >> 5u) + (qs_u64)grp) * (qs_u64)QS_BLOCK_BYTES_Q8_1_F32;
    qs_tg_store_q8_1_f32_block(out_q8, boff, lane, y, &s_qbuf[grp * 32u], active);
}

// ---------------------------------------------------------------------------
// 5. GDN Causal Depthwise Conv1d (k=4, hist=3) + SiLU (`qs_fusion_conv4_silu_f32`)
//    Supports B=1..512 (prefill) or B=1..8 with per-token rollback checkpoints,
//    plus independent `in_row_stride` / `out_row_stride` (e.g. 12288 QKVZ -> 8192 QKV).
//    Grid: (ceil(channels / 256), 1, 1), TG: (256, 1, 1)
// ---------------------------------------------------------------------------
QS_KERNEL qs_fusion_conv4_silu_f32(
    QS_BUF_OUT(float, qkv_out, 0),
    QS_BUF_IN(float, qkv_in, 1),
    QS_BUF_IN(float, state_in, 2),
    QS_BUF_IN(float, w_f32, 3),
    QS_BUF_OUT(float, state_out, 4),
    QS_PARAM(QsConv4SiluParams, p, 5)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 ch = QS_TG1_IDX() * 256u + QS_THREAD_IDX_FLAT();
    if (ch >= p.channels) return;

    const qs_u64 C = (qs_u64)p.channels;
    const qs_u64 in_stride = (p.in_row_stride != 0u) ? (qs_u64)p.in_row_stride : C;
    const qs_u64 out_stride = (p.out_row_stride != 0u) ? (qs_u64)p.out_row_stride : C;
    const float w0 = w_f32[(qs_u64)ch * 4u + 0u];
    const float w1 = w_f32[(qs_u64)ch * 4u + 1u];
    const float w2 = w_f32[(qs_u64)ch * 4u + 2u];
    const float w3 = w_f32[(qs_u64)ch * 4u + 3u];

    float s0 = state_in[0u * C + (qs_u64)ch];
    float s1 = state_in[1u * C + (qs_u64)ch];
    float s2 = state_in[2u * C + (qs_u64)ch];

    for (qs_u32 t = 0u; t < p.B; ++t) {
        const float x = qkv_in[(qs_u64)t * in_stride + (qs_u64)ch];
        const float y = ((w0 * s0 + w1 * s1) + w2 * s2) + w3 * x;
        qkv_out[(qs_u64)t * out_stride + (qs_u64)ch] = qs_silu_freestanding_f32(y);
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (p.write_checkpoints != 0u) {
            const qs_u64 cbase = (qs_u64)t * 3u * C + (qs_u64)ch;
            state_out[cbase + 0u * C] = s0;
            state_out[cbase + 1u * C] = s1;
            state_out[cbase + 2u * C] = s2;
        }
    }
    if (p.write_checkpoints == 0u) {
        state_out[0u * C + (qs_u64)ch] = s0;
        state_out[1u * C + (qs_u64)ch] = s1;
        state_out[2u * C + (qs_u64)ch] = s2;
    }
}

// ---------------------------------------------------------------------------
// 6. PLE Layer-1 Signed-Sqrt-Sigmoid Gate (`qs_fusion_ple_gate_f32`)
//    Grid: (B * 4, 1, 1), TG: (256, 1, 1). dim = 2048.
// ---------------------------------------------------------------------------
QS_KERNEL qs_fusion_ple_gate_f32(
    QS_BUF_OUT(float, gated_out, 0),
    QS_BUF_IN(float, key_n, 1),
    QS_BUF_IN(float, query_n, 2),
    QS_BUF_IN(float, value_in, 3),
    QS_PARAM(QsPleGateParams, p, 4)
    QS_METAL_TG1_TID_ATTRS
) {
    QS_SHARED(float, s_red, 256);

    const qs_u32 tgid = QS_TG1_IDX();
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (tgid >= p.B * 4u || tid >= 256u || p.dim == 0u) return;

    const qs_u32 tok = tgid >> 2u;
    const qs_u64 s_base = (qs_u64)tgid * (qs_u64)p.dim;
    const qs_u64 v_base = (qs_u64)tok * (qs_u64)p.dim;

    float dot = 0.0f;
    for (qs_u32 col = tid; col < p.dim; col += 256u) {
        dot = dot + key_n[s_base + (qs_u64)col] * query_n[s_base + (qs_u64)col];
    }
    const float sum_dot = qs_tg_reduce_sum_f32(s_red, tid, 256u, dot);
    const float s = sum_dot * qs_rsqrt_precise((float)p.dim);
    const float abs_s = qs_fabs(s);
    const float clamped = (abs_s > 1e-6f) ? abs_s : 1e-6f;
    const float mag = clamped * qs_rsqrt_precise(clamped);
    const float signed_mag = (s > 0.0f) ? mag : ((s < 0.0f) ? -mag : 0.0f);
    const float gate = qs_sigmoid_freestanding_f32(signed_mag);

    for (qs_u32 col = tid; col < p.dim; col += 256u) {
        gated_out[s_base + (qs_u64)col] = value_in[v_base + (qs_u64)col] * gate;
    }
}

// ---------------------------------------------------------------------------
// 7. QSA Q/Gate Split + QK RMSNorm (D=256) + Partial NeoX RoPE (64) + KV Store
//    (`qs_fusion_qsa_qk_rope_f32`)
//    Reference: llama.cpp ggml-cuda/rope.cu (`theta = 1e7`, `rope_dim = 64`),
//    matching `k_qsa_qk_rope_kv16.s`. Callers must refuse `rope_theta != 1e7`.
//    Grid: (B * 18, 1, 1), TG: (256, 1, 1).
// ---------------------------------------------------------------------------
QS_KERNEL qs_fusion_qsa_qk_rope_f32(
    QS_BUF_OUT(float, q_out, 0),
    QS_BUF_OUT(float, gate_out, 1),
    QS_BUF_IN(float, q_full, 2),
    QS_BUF_IN(float, k_in, 3),
    QS_BUF_IN(float, v_in, 4),
    QS_BUF_OUT(float, k_cache, 5),
    QS_BUF_OUT(float, v_cache, 6),
    QS_BUF_IN(float, q_norm, 7),
    QS_BUF_IN(float, k_norm, 8),
    QS_PARAM(QsQsaQkRopeParams, p, 9)
    QS_METAL_TG1_TID_ATTRS
) {
    QS_SHARED(float, s_red, 256);
    QS_SHARED(float, s_normed, 256);

    const qs_u32 tgid = QS_TG1_IDX();
    const qs_u32 d = QS_THREAD_IDX_FLAT();
    if (d >= 256u) return;
    const qs_u32 tok = tgid / 18u;
    const qs_u32 wg = tgid - tok * 18u;
    if (tok >= p.B) return;

    const qs_u32 pos = p.pos0 + tok;
    float x = 0.0f;
    float w = 0.0f;
    if (wg < 16u) {
        const qs_u64 qf_base = (qs_u64)tok * 8192u + (qs_u64)wg * 512u;
        const qs_u64 q_base = (qs_u64)tok * 4096u + (qs_u64)wg * 256u;
        x = q_full[qf_base + (qs_u64)d];
        gate_out[q_base + (qs_u64)d] = q_full[qf_base + 256u + (qs_u64)d];
        w = q_norm[d];
    } else {
        const qs_u32 kvh = wg - 16u;
        const qs_u64 in_base = (qs_u64)tok * 512u + (qs_u64)kvh * 256u;
        const qs_u64 c_base = ((qs_u64)pos * 2u + (qs_u64)kvh) * 256u;
        x = k_in[in_base + (qs_u64)d];
        v_cache[c_base + (qs_u64)d] = v_in[in_base + (qs_u64)d];
        w = k_norm[d];
    }

    const float sum_sq = qs_tg_reduce_sum_f32(s_red, d, 256u, x * x);
    const float inv_rms = qs_rsqrt_precise(sum_sq * (1.0f / 256.0f) + p.eps);
    const float yn = (x * inv_rms) * w;
    s_normed[d] = yn;
    QS_BARRIER_TG();

    float out_v = yn;
    if (d < 64u) {
        const qs_u32 pair = (d < 32u) ? d : (d - 32u);
        out_v = qs_aux_llama_rope_rotate_neox_f32<64u>(pos, d, s_normed[pair], s_normed[pair + 32u]);
    }

    if (wg < 16u) {
        q_out[(qs_u64)tok * 4096u + (qs_u64)wg * 256u + (qs_u64)d] = out_v;
    } else {
        const qs_u32 kvh = wg - 16u;
        k_cache[((qs_u64)pos * 2u + (qs_u64)kvh) * 256u + (qs_u64)d] = out_v;
    }
}

// ---------------------------------------------------------------------------
// 8. QSA Indexer Q RMSNorm (D=128) + Partial RoPE (64) + Raw K Cache Append
//    (`qs_fusion_qsa_iprep_f32`)
//    Reference: llama.cpp ggml-cuda/rope.cu (`theta = 1e7`, `rope_dim = 64`),
//    matching `k_qsa_qk_rope_kv16.s`. Callers must refuse `rope_theta != 1e7`.
//    Query heads 0..3: RMSNorm(q_norm) -> partial NeoX RoPE(64) at `pos = p.pos0 + tok`.
//    Key head 4: store raw (pre-norm, pre-RoPE) key to `ik_cache[pos]`; norm and
//    RoPE run once per 4-token block in `qs_fusion_qsa_pool_f16` after averaging.
//    Grid: (B * 5, 1, 1), TG: (128, 1, 1)
// ---------------------------------------------------------------------------
QS_KERNEL qs_fusion_qsa_iprep_f32(
    QS_BUF_IN(float, iqk_in, 0),
    QS_BUF_OUT(float, iq_out, 1),
    QS_BUF_OUT(float, ik_cache, 2),
    QS_BUF_IN(float, q_norm, 3),
    QS_PARAM(QsQsaIprepParams, p, 4)
    QS_METAL_TG1_TID_ATTRS
) {
    QS_SHARED(float, s_red, 128);
    QS_SHARED(float, s_normed, 128);

    const qs_u32 tgid = QS_TG1_IDX();
    const qs_u32 d = QS_THREAD_IDX_FLAT();
    if (d >= 128u) return;
    const qs_u32 tok = tgid / 5u;
    const qs_u32 h = tgid - tok * 5u;
    if (tok >= p.B) return;

    const qs_u32 pos = p.pos0 + tok;
    const float x = iqk_in[((qs_u64)tok * 5u + (qs_u64)h) * 128u + (qs_u64)d];
    if (h == 4u) {
        // `h` is uniform across all 128 threads in the threadgroup (barrier-safe).
        ik_cache[(qs_u64)pos * 128u + (qs_u64)d] = x;
        return;
    }

    const float w = q_norm[d];
    const float sum_sq = qs_tg_reduce_sum_f32(s_red, d, 128u, x * x);
    const float inv_rms = qs_rsqrt_precise(sum_sq * (1.0f / 128.0f) + p.eps);
    const float yn = (x * inv_rms) * w;
    s_normed[d] = yn;
    QS_BARRIER_TG();

    float out_v = yn;
    if (d < 64u) {
        const qs_u32 pair = (d < 32u) ? d : (d - 32u);
        out_v = qs_aux_llama_rope_rotate_neox_f32<64u>(pos, d, s_normed[pair], s_normed[pair + 32u]);
    }

    iq_out[((qs_u64)tok * 4u + (qs_u64)h) * 128u + (qs_u64)d] = out_v;
}

// ---------------------------------------------------------------------------
// 9. QSA Indexer 4-Key Mean -> RMSNorm (D=128) -> Partial RoPE (64) -> F16 Bits
//    (`qs_fusion_qsa_pool_f16`)
//    Reference: llama.cpp ggml-cuda/rope.cu (`theta = 1e7`, `rope_dim = 64`),
//    matching `k_qsa_qk_rope_kv16.s`. Callers must refuse `rope_theta != 1e7`.
//    Matches HF / llama.cpp / mlx-serve / Metal order: mean 4 raw keys in block `blk`,
//    RMSNorm once with `k_norm`, then partial NeoX RoPE(64) at first member `4 * blk`.
//    Grid: (n_blocks, 1, 1), TG: (128, 1, 1)
// ---------------------------------------------------------------------------
QS_KERNEL qs_fusion_qsa_pool_f16(
    QS_BUF_OUT(qs_u16, ip_f16, 0),
    QS_BUF_IN(float, ik_cache, 1),
    QS_BUF_IN(float, k_norm, 2),
    QS_PARAM(QsQsaPoolF16Params, p, 3)
    QS_METAL_TG1_TID_ATTRS
) {
    QS_SHARED(float, s_red, 128);
    QS_SHARED(float, s_normed, 128);

    const qs_u32 bi = QS_TG1_IDX();
    const qs_u32 d = QS_THREAD_IDX_FLAT();
    if (bi >= p.n_blocks || d >= 128u) return;

    const qs_u32 blk = p.first_block + bi;
    const qs_u64 t0 = (qs_u64)blk * 4u;
    const float sum = (ik_cache[(t0 + 0u) * 128u + (qs_u64)d] + ik_cache[(t0 + 1u) * 128u + (qs_u64)d]) +
                      (ik_cache[(t0 + 2u) * 128u + (qs_u64)d] + ik_cache[(t0 + 3u) * 128u + (qs_u64)d]);
    const float mean = sum * 0.25f;

    const float sum_sq = qs_tg_reduce_sum_f32(s_red, d, 128u, mean * mean);
    const float inv_rms = qs_rsqrt_precise(sum_sq * (1.0f / 128.0f) + p.eps);
    const float yn = (mean * inv_rms) * k_norm[d];
    s_normed[d] = yn;
    QS_BARRIER_TG();

    float out_v = yn;
    if (d < 64u) {
        const qs_u32 pair = (d < 32u) ? d : (d - 32u);
        out_v = qs_aux_llama_rope_rotate_neox_f32<64u>((qs_u32)t0, d, s_normed[pair], s_normed[pair + 32u]);
    }

    ip_f16[(qs_u64)blk * 128u + (qs_u64)d] = qs_aux_f32_to_f16_bits(out_v);
}

// ---------------------------------------------------------------------------
// 10. MoE Softmax[256] + Deterministic Top-8 + Weight Renorm (`qs_fusion_moe_router_f32`)
//     Grid: (B, 1, 1), TG: (256, 1, 1)
// ---------------------------------------------------------------------------
QS_KERNEL qs_fusion_moe_router_f32(
    QS_BUF_OUT(qs_u32, topk_ids, 0),
    QS_BUF_OUT(float, topk_w, 1),
    QS_BUF_IN(float, logits, 2),
    QS_PARAM(QsMoeRouterParams, p, 3)
    QS_METAL_TG1_TID_ATTRS
) {
    QS_SHARED(float, s_prob, 256);
    QS_SHARED(float, s_val, 256);
    QS_SHARED(qs_u32, s_idx, 256);

    const qs_u32 tok = QS_TG1_IDX();
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (tok >= p.B || tid >= 256u) return;

    const float v = logits[(qs_u64)tok * 256u + (qs_u64)tid];
    const float max_v = qs_tg_reduce_max_f32(s_val, tid, 256u, v);

    const float ev = qs_exp_freestanding_f32(v - max_v);
    // Safe: `QS_BARRIER_TG()` below runs after writing `s_prob` and before `s_val` is written in the loop.
    const float sum_e = qs_tg_reduce_sum_f32_last_use(s_val, tid, 256u, ev);
    const float inv_sum = 1.0f / sum_e;
    s_prob[tid] = ev * inv_sum;
    QS_BARRIER_TG();

    float w_sum = 0.0f;
    for (qs_u32 k = 0u; k < 8u; ++k) {
        // Safe: `QS_BARRIER_TG()` at loop end runs before the next iteration writes `s_val`/`s_idx`.
        const QsTgArgmaxF32 best = qs_tg_reduce_argmax_f32_last_use(s_val, s_idx, tid, 256u, s_prob[tid], tid);
        if (tid == 0u) {
            topk_ids[(qs_u64)tok * 8u + (qs_u64)k] = best.idx;
            topk_w[(qs_u64)tok * 8u + (qs_u64)k] = best.val;
            w_sum = w_sum + best.val;
            s_prob[best.idx] = -1.0f;
        }
        QS_BARRIER_TG();
    }
    if (tid == 0u && w_sum > 0.0f) {
        const float inv_w = 1.0f / w_sum;
        for (qs_u32 k = 0u; k < 8u; ++k) {
            topk_w[(qs_u64)tok * 8u + (qs_u64)k] = topk_w[(qs_u64)tok * 8u + (qs_u64)k] * inv_w;
        }
    }
}

// ---------------------------------------------------------------------------
// 11. SwiGLU + Optional Inline Q8_1 (`qs_fusion_swiglu_q8_f32`)
//     Grid: (ceil(n_elems / 256), 1, 1), TG: (256, 1, 1)
// ---------------------------------------------------------------------------
QS_KERNEL qs_fusion_swiglu_q8_f32(
    QS_BUF_OUT(float, out_f32, 0),
    QS_BUF_IN(float, gate_in, 1),
    QS_BUF_IN(float, up_in, 2),
    QS_BUF_OUT(qs_u8, out_q8, 3),
    QS_PARAM(QsSwigluQ8Params, p, 4)
    QS_METAL_TG1_TID_ATTRS
) {
    QS_SHARED(float, s_qbuf, 256);

    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (tid >= 256u) return;
    const qs_u32 gid = QS_TG1_IDX() * 256u + tid;
    const float y = (gid < p.n_elems)
        ? qs_swiglu_freestanding_f32(gate_in[(qs_u64)gid], up_in[(qs_u64)gid])
        : 0.0f;
    if (p.write_q8 == 0u) {
        if (gid < p.n_elems) out_f32[(qs_u64)gid] = y;
    } else {
        const qs_u32 grp = tid >> 5u;
        const qs_u32 lane = tid & 31u;
        const qs_u32 blk = QS_TG1_IDX() * 8u + grp;
        const bool active_blk = (blk * 32u < p.n_elems);
        qs_tg_store_q8_1_f32_block(out_q8, (qs_u64)blk * (qs_u64)QS_BLOCK_BYTES_Q8_1_F32, lane, y, &s_qbuf[grp * 32u], active_blk);
    }
}

// ---------------------------------------------------------------------------
// 12. Row Dot Product (`qs_fusion_rowdot_f32`) — Shared Expert Gate
//     Grid: (B, 1, 1), TG: (256, 1, 1)
// ---------------------------------------------------------------------------
QS_KERNEL qs_fusion_rowdot_f32(
    QS_BUF_OUT(float, out_scalar, 0),
    QS_BUF_IN(float, x_in, 1),
    QS_BUF_IN(float, w_in, 2),
    QS_PARAM(QsRowDotParams, p, 3)
    QS_METAL_TG1_TID_ATTRS
) {
    QS_SHARED(float, s_red, 256);

    const qs_u32 tok = QS_TG1_IDX();
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (tok >= p.B || tid >= 256u) return;

    const qs_u64 x_base = (qs_u64)tok * (qs_u64)p.K;
    float acc = 0.0f;
    for (qs_u32 k = tid; k < p.K; k += 256u) {
        acc = acc + x_in[x_base + (qs_u64)k] * w_in[(qs_u64)k];
    }
    const float sum_acc = qs_tg_reduce_sum_f32(s_red, tid, 256u, acc);
    if (tid == 0u) {
        out_scalar[(qs_u64)tok * (qs_u64)p.out_stride_elems] = sum_acc;
    }
}

// ---------------------------------------------------------------------------
// 13. Batched BF16 GEMV (`qs_fusion_gemv_bf16_f32`) — B=1..8, single weight read
//     Grid: (M, 1, 1), TG: (32, 1, 1). Reads W_bf16[row, K] ONCE across B rows!
// ---------------------------------------------------------------------------
QS_KERNEL qs_fusion_gemv_bf16_f32(
    QS_BUF_OUT(float, y_out, 0),
    QS_BUF_IN(qs_u16, w_bf16, 1),
    QS_BUF_IN(float, x_in, 2),
    QS_PARAM(QsGemvBf16Params, p, 3)
    QS_METAL_TG1_TID_ATTRS
) {
    QS_SHARED(float, s_acc, 32);

    const qs_u32 row = QS_TG1_IDX();
    const qs_u32 lane = QS_THREAD_IDX_FLAT();
    if (row >= p.M || lane >= 32u || p.B == 0u || p.B > 8u) return;

    const qs_u64 w_base = (qs_u64)row * (qs_u64)p.K;
    const qs_u64 xs = (qs_u64)p.x_stride_elems;
    const qs_u64 ys = (qs_u64)p.y_stride_elems;

    if (p.B == 1u) {
        float acc = 0.0f;
        const qs_u32 k_end = p.K & ~127u;
        const qs_u64 lane_off = (qs_u64)lane;
        for (qs_u32 k0 = 0u; k0 < k_end; k0 += 128u) {
            const qs_u64 wk = w_base + (qs_u64)k0 + lane_off;
            const qs_u64 xk = (qs_u64)k0 + lane_off;
            const float w0 = qs_bits_to_f32((qs_u32)w_bf16[wk + 0u] << 16u);
            const float x0 = x_in[xk + 0u];
            const float w1 = qs_bits_to_f32((qs_u32)w_bf16[wk + 32u] << 16u);
            const float x1 = x_in[xk + 32u];
            const float w2 = qs_bits_to_f32((qs_u32)w_bf16[wk + 64u] << 16u);
            const float x2 = x_in[xk + 64u];
            const float w3 = qs_bits_to_f32((qs_u32)w_bf16[wk + 96u] << 16u);
            const float x3 = x_in[xk + 96u];
            acc = acc + w0 * x0;
            acc = acc + w1 * x1;
            acc = acc + w2 * x2;
            acc = acc + w3 * x3;
        }
        for (qs_u32 k = k_end + lane; k < p.K; k += 32u) {
            const float w = qs_bits_to_f32((qs_u32)w_bf16[w_base + (qs_u64)k] << 16u);
            acc = acc + w * x_in[(qs_u64)k];
        }
        const float sum_acc = qs_tg_reduce_sum_f32(s_acc, lane, 32u, acc);
        if (lane == 0u) {
            y_out[(qs_u64)row] = sum_acc;
        }
        return;
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (qs_u32 k = lane; k < p.K; k += 32u) {
        const float w = qs_bits_to_f32((qs_u32)w_bf16[w_base + (qs_u64)k] << 16u);
        a0 = a0 + w * x_in[0u * xs + (qs_u64)k];
        if (p.B > 1u) a1 = a1 + w * x_in[1u * xs + (qs_u64)k];
        if (p.B > 2u) a2 = a2 + w * x_in[2u * xs + (qs_u64)k];
        if (p.B > 3u) a3 = a3 + w * x_in[3u * xs + (qs_u64)k];
        if (p.B > 4u) a4 = a4 + w * x_in[4u * xs + (qs_u64)k];
        if (p.B > 5u) a5 = a5 + w * x_in[5u * xs + (qs_u64)k];
        if (p.B > 6u) a6 = a6 + w * x_in[6u * xs + (qs_u64)k];
        if (p.B > 7u) a7 = a7 + w * x_in[7u * xs + (qs_u64)k];
    }

    for (qs_u32 b = 0u; b < p.B; ++b) {
        float v = a0;
        if (b == 1u) v = a1;
        else if (b == 2u) v = a2;
        else if (b == 3u) v = a3;
        else if (b == 4u) v = a4;
        else if (b == 5u) v = a5;
        else if (b == 6u) v = a6;
        else if (b == 7u) v = a7;
        const float sum_v = qs_tg_reduce_sum_f32(s_acc, lane, 32u, v);
        if (lane == 0u) {
            y_out[(qs_u64)b * ys + (qs_u64)row] = sum_v;
        }
    }
}

// ---------------------------------------------------------------------------
// 14. RMSNorm + Optional Q8_1 (`qs_fusion_rmsnorm_q8_f32`) — Final Norm & DFlash-2
//     Grid: (B, 1, 1), TG: (256, 1, 1). dim multiple of 256.
// ---------------------------------------------------------------------------
QS_KERNEL qs_fusion_rmsnorm_q8_f32(
    QS_BUF_OUT(float, out_f32, 0),
    QS_BUF_IN(float, x_in, 1),
    QS_BUF_IN(float, w_in, 2),
    QS_BUF_OUT(qs_u8, out_q8, 3),
    QS_PARAM(QsRmsNormQ8Params, p, 4)
    QS_METAL_TG1_TID_ATTRS
) {
    QS_SHARED(float, s_red, 256);

    const qs_u32 tok = QS_TG1_IDX();
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (tok >= p.B || tid >= 256u || p.dim == 0u || (p.dim & 255u) != 0u) return;

    const qs_u64 x_base = (qs_u64)tok * (qs_u64)p.dim;
    float sq = 0.0f;
    for (qs_u32 col = tid; col < p.dim; col += 256u) {
        const float v = x_in[x_base + (qs_u64)col];
        sq = sq + v * v;
    }
    const float sum_sq = qs_tg_reduce_sum_f32(s_red, tid, 256u, sq);
    const float inv_rms = qs_rsqrt_precise(sum_sq / (float)p.dim + p.eps);

    const qs_u32 grp = tid >> 5u;
    const qs_u32 lane = tid & 31u;
    const qs_u64 q8_base = (qs_u64)tok * (qs_u64)(p.dim >> 5u) * (qs_u64)QS_BLOCK_BYTES_Q8_1_F32;

    for (qs_u32 base_col = 0u; base_col < p.dim; base_col += 256u) {
        const qs_u32 col = base_col + tid;
        const float y = (x_in[x_base + (qs_u64)col] * inv_rms) * w_in[(qs_u64)col];
        out_f32[x_base + (qs_u64)col] = y;
        if (p.write_q8 != 0u) {
            const qs_u64 boff = q8_base + (qs_u64)((base_col >> 5u) + grp) * (qs_u64)QS_BLOCK_BYTES_Q8_1_F32;
            qs_tg_store_q8_1_f32_block(out_q8, boff, lane, y, &s_red[grp * 32u], true);
        }
    }
}

// ---------------------------------------------------------------------------
// 15. DFlash-2 QK RMSNorm (D=128) + Full NeoX RoPE (half=64) + 2048 Ring Inject
//     (`qs_fusion_df_qk_norm_rope_f32`)
//     mode == 0: grid = B * 18, TG = 128 (in-place Q[B, 16, 128] & K[B, 2, 128])
//     mode == 1: grid = B * 2,  TG = 128 (K/V -> K_ring/V_ring[(pos0 + tok) & 2047])
// ---------------------------------------------------------------------------
QS_KERNEL qs_fusion_df_qk_norm_rope_f32(
    QS_BUF_OUT(float, q_io, 0),
    QS_BUF_OUT(float, k_io, 1),
    QS_BUF_IN(float, v_in, 2),
    QS_BUF_OUT(float, k_ring, 3),
    QS_BUF_OUT(float, v_ring, 4),
    QS_BUF_IN(float, q_norm, 5),
    QS_BUF_IN(float, k_norm, 6),
    QS_PARAM(QsDfQkNormRopeParams, p, 7)
    QS_METAL_TG1_TID_ATTRS
) {
    QS_SHARED(float, s_red, 128);
    QS_SHARED(float, s_normed, 128);

    const qs_u32 tgid = QS_TG1_IDX();
    const qs_u32 d = QS_THREAD_IDX_FLAT();
    if (d >= 128u) return;
    const qs_u32 n_heads_per_tok = (p.mode == 0u) ? 18u : 2u;
    const qs_u32 tok = tgid / n_heads_per_tok;
    const qs_u32 h = tgid - tok * n_heads_per_tok;
    if (tok >= p.B) return;

    const qs_u32 pos = p.pos0 + tok;
    const bool is_q = (p.mode == 0u && h < 16u);
    const qs_u32 kvh = is_q ? 0u : ((p.mode == 0u) ? (h - 16u) : h);

    float x = 0.0f;
    float w = 0.0f;
    if (is_q) {
        x = q_io[((qs_u64)tok * 16u + (qs_u64)h) * 128u + (qs_u64)d];
        w = q_norm[d];
    } else {
        x = k_io[((qs_u64)tok * 2u + (qs_u64)kvh) * 128u + (qs_u64)d];
        w = k_norm[d];
        if (p.mode != 0u) {
            const qs_u32 slot = pos & 2047u;
            v_ring[((qs_u64)slot * 2u + (qs_u64)kvh) * 128u + (qs_u64)d] =
                v_in[((qs_u64)tok * 2u + (qs_u64)kvh) * 128u + (qs_u64)d];
        }
    }

    // MLX 0.33.0 RMSNorm sum order (4-contiguous FMA per lane, 32-lane pairwise tree).
    s_red[d] = x;
    QS_BARRIER_TG();
    float lane_acc = 0.0f;
    if (d < 32u) {
        const qs_u32 base = d << 2u;
        const float x0 = s_red[base + 0u];
        const float x1 = s_red[base + 1u];
        const float x2 = s_red[base + 2u];
        const float x3 = s_red[base + 3u];
        lane_acc = qs_fma(x0, x0, lane_acc);
        lane_acc = qs_fma(x1, x1, lane_acc);
        lane_acc = qs_fma(x2, x2, lane_acc);
        lane_acc = qs_fma(x3, x3, lane_acc);
    }
    QS_BARRIER_TG();
    if (d < 32u) s_red[d] = lane_acc;
    QS_BARRIER_TG();
    if (d < 16u) s_red[32u + d] = s_red[d * 2u] + s_red[d * 2u + 1u];
    QS_BARRIER_TG();
    if (d < 8u) s_red[d] = s_red[32u + d * 2u] + s_red[32u + d * 2u + 1u];
    QS_BARRIER_TG();
    if (d < 4u) s_red[32u + d] = s_red[d * 2u] + s_red[d * 2u + 1u];
    QS_BARRIER_TG();
    if (d < 2u) s_red[d] = s_red[32u + d * 2u] + s_red[32u + d * 2u + 1u];
    QS_BARRIER_TG();
    if (d == 0u) s_red[0] = s_red[0] + s_red[1];
    QS_BARRIER_TG();

    const float sum_sq = s_red[0];
    const float inv_rms = qs_rsqrt_precise(sum_sq * (1.0f / 128.0f) + p.eps);
    // MLX 0.33.0 rmsbfloat16: round normed Q/K to BF16 (`w * bfloat(x * inv_rms)`) before rotation.
    const float x_scaled_bf = qs_bf16_to_f32(qs_f32_to_bf16_rne(x * inv_rms));
    const float w_bf = qs_bf16_to_f32(qs_f32_to_bf16_rne(w));
    const float yn = qs_bf16_to_f32(qs_f32_to_bf16_rne(w_bf * x_scaled_bf));
    s_normed[d] = yn;
    QS_BARRIER_TG();

    const qs_u32 pair = (d < 64u) ? d : (d - 64u);
    const float a = s_normed[pair];
    const float b = s_normed[pair + 64u];
    const float out_v = qs_bf16_to_f32(qs_f32_to_bf16_rne(qs_aux_mlx_rope_rotate_neox_f32<128u>(pos, d, a, b)));

    if (is_q) {
        q_io[((qs_u64)tok * 16u + (qs_u64)h) * 128u + (qs_u64)d] = out_v;
    } else if (p.mode == 0u) {
        k_io[((qs_u64)tok * 2u + (qs_u64)kvh) * 128u + (qs_u64)d] = out_v;
    } else {
        const qs_u32 slot = pos & 2047u;
        k_ring[((qs_u64)slot * 2u + (qs_u64)kvh) * 128u + (qs_u64)d] = out_v;
    }
}

// ---------------------------------------------------------------------------
// 16. Batched F32 GEMV (`qs_fusion_gemv_f32_f32`) — lossless native F32 router
//     for both prefill and decode (any B >= 1 in 8-token chunks, single weight
//     read per 8 tokens). Grid: (M, 1, 1), TG: (32, 1, 1).
// ---------------------------------------------------------------------------
QS_KERNEL qs_fusion_gemv_f32_f32(
    QS_BUF_OUT(float, y_out, 0),
    QS_BUF_IN(float, w_f32, 1),
    QS_BUF_IN(float, x_in, 2),
    QS_PARAM(QsGemvBf16Params, p, 3)
    QS_METAL_TG1_TID_ATTRS
) {
    QS_SHARED(float, s_acc, 32);

    const qs_u32 row = QS_TG1_IDX();
    const qs_u32 lane = QS_THREAD_IDX_FLAT();
    if (row >= p.M || lane >= 32u || p.B == 0u) return;

    const qs_u64 w_base = (qs_u64)row * (qs_u64)p.K;
    const qs_u64 xs = (qs_u64)p.x_stride_elems;
    const qs_u64 ys = (qs_u64)p.y_stride_elems;

    if (p.B == 1u) {
        float acc = 0.0f;
        const qs_u32 k_end = p.K & ~127u;
        const qs_u64 lane_off = (qs_u64)lane;
        for (qs_u32 k0 = 0u; k0 < k_end; k0 += 128u) {
            const qs_u64 wk = w_base + (qs_u64)k0 + lane_off;
            const qs_u64 xk = (qs_u64)k0 + lane_off;
            const float w0 = w_f32[wk + 0u];
            const float x0 = x_in[xk + 0u];
            const float w1 = w_f32[wk + 32u];
            const float x1 = x_in[xk + 32u];
            const float w2 = w_f32[wk + 64u];
            const float x2 = x_in[xk + 64u];
            const float w3 = w_f32[wk + 96u];
            const float x3 = x_in[xk + 96u];
            acc = acc + w0 * x0;
            acc = acc + w1 * x1;
            acc = acc + w2 * x2;
            acc = acc + w3 * x3;
        }
        for (qs_u32 k = k_end + lane; k < p.K; k += 32u) {
            acc = acc + w_f32[w_base + (qs_u64)k] * x_in[(qs_u64)k];
        }
        const float sum_acc = qs_tg_reduce_sum_f32(s_acc, lane, 32u, acc);
        if (lane == 0u) {
            y_out[(qs_u64)row] = sum_acc;
        }
        return;
    }

    for (qs_u32 b0 = 0u; b0 < p.B; b0 += 8u) {
        const qs_u32 rem = p.B - b0;
        const qs_u32 bn = (rem < 8u) ? rem : 8u;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        for (qs_u32 k = lane; k < p.K; k += 32u) {
            const float w = w_f32[w_base + (qs_u64)k];
            a0 = a0 + w * x_in[(qs_u64)(b0 + 0u) * xs + (qs_u64)k];
            if (bn > 1u) a1 = a1 + w * x_in[(qs_u64)(b0 + 1u) * xs + (qs_u64)k];
            if (bn > 2u) a2 = a2 + w * x_in[(qs_u64)(b0 + 2u) * xs + (qs_u64)k];
            if (bn > 3u) a3 = a3 + w * x_in[(qs_u64)(b0 + 3u) * xs + (qs_u64)k];
            if (bn > 4u) a4 = a4 + w * x_in[(qs_u64)(b0 + 4u) * xs + (qs_u64)k];
            if (bn > 5u) a5 = a5 + w * x_in[(qs_u64)(b0 + 5u) * xs + (qs_u64)k];
            if (bn > 6u) a6 = a6 + w * x_in[(qs_u64)(b0 + 6u) * xs + (qs_u64)k];
            if (bn > 7u) a7 = a7 + w * x_in[(qs_u64)(b0 + 7u) * xs + (qs_u64)k];
        }

        for (qs_u32 bi = 0u; bi < bn; ++bi) {
            float v = a0;
            if (bi == 1u) v = a1;
            else if (bi == 2u) v = a2;
            else if (bi == 3u) v = a3;
            else if (bi == 4u) v = a4;
            else if (bi == 5u) v = a5;
            else if (bi == 6u) v = a6;
            else if (bi == 7u) v = a7;
            const float sum_v = qs_tg_reduce_sum_f32(s_acc, lane, 32u, v);
            if (lane == 0u) {
                y_out[(qs_u64)(b0 + bi) * ys + (qs_u64)row] = sum_v;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 17. 2D Strided F32 Row Copy (`qs_fusion_copy_strided_f32`)
//     Copies B rows of `cols` f32 values from `src[r * src_stride + c]` to
//     `dst[r * dst_stride + c]` (DFlash-2 target tap capture & fast D2D copy).
//     Grid: (B * ((cols + 255) / 256), 1, 1), TG: (256, 1, 1).
// ---------------------------------------------------------------------------
QS_KERNEL qs_fusion_copy_strided_f32(
    QS_BUF_OUT(float, dst, 0),
    QS_BUF_IN(float, src, 1),
    QS_PARAM(QsCopyStridedParams, p, 2)
    QS_METAL_TG1_TID_ATTRS
) {
    if (p.B == 0u || p.cols == 0u) return;
    const qs_u32 blocks_per_row = (p.cols + 255u) >> 8u;
    const qs_u32 tgid = QS_TG1_IDX();
    const qs_u32 row = tgid / blocks_per_row;
    const qs_u32 blk = tgid - row * blocks_per_row;
    const qs_u32 col = (blk << 8u) + QS_THREAD_IDX_FLAT();
    if (row >= p.B || col >= p.cols) return;
    dst[(qs_u64)row * (qs_u64)p.dst_stride + (qs_u64)col] =
        src[(qs_u64)row * (qs_u64)p.src_stride + (qs_u64)col];
}
