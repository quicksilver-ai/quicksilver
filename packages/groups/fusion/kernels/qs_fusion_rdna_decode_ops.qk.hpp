// SPDX-License-Identifier: Apache-2.0
// Portable C++14 `quickgroup-fusion` Qwen4 RDNA Form A decode kernels (#207):
//   - `qs_fusion_gdn_norm_gate_q8_f32`: GDN output RMSNorm (D=128) * sigmoid(z) -> Q8_1 F32
//   - `qs_fusion_ple_conv_add_f32`: PLE dilated causal depthwise conv1d (k=4, dil=3, hist=9, f16 w)
//     + SiLU + residual add + history shift / speculative checkpoints (B=1..8)
//   - `qs_fusion_hc_comb_norm_q8_f32`: Fused hyper-connection combine (optional shared expert)
//     + next grouped RMSNorm (D=2048) + inline Q8_1 F32 quantizer
//
// Compiles cleanly on Metal 3.2+, CUDA (NVRTC / Clang PTX), and AMDGPU COv6
// (gfx1151, gfx1201 Wave32/Wave64, gfx942 Wave64) via `qs_kernel.h` with zero backend-specific
// namespaces, zero atomics, zero external libcalls, and zero unused Metal attributes.
#include "qs_kernel.h"

// ---------------------------------------------------------------------------
// ABI Parameter Structs (mirrored by `packages/groups/fusion/src/rdna_decode_ops_ref.zig`)
// ---------------------------------------------------------------------------

struct QsGdnNormGateQ8Params {
    qs_u32 B;
    qs_u32 v_heads;
    qs_u32 out_row_stride_elems;
    qs_u32 out_offset_elems;
    qs_u32 z_row_stride_elems;
    qs_u32 out_q8_row_stride_bytes;
    float eps;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsGdnNormGateQ8Params) == 32, "QsGdnNormGateQ8Params size mismatch");
QS_STATIC_ASSERT(QS_OFFSETOF(QsGdnNormGateQ8Params, B) == 0, "QsGdnNormGateQ8Params.B offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsGdnNormGateQ8Params, v_heads) == 4, "QsGdnNormGateQ8Params.v_heads offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsGdnNormGateQ8Params, out_row_stride_elems) == 8, "QsGdnNormGateQ8Params.out_row_stride_elems offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsGdnNormGateQ8Params, out_offset_elems) == 12, "QsGdnNormGateQ8Params.out_offset_elems offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsGdnNormGateQ8Params, z_row_stride_elems) == 16, "QsGdnNormGateQ8Params.z_row_stride_elems offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsGdnNormGateQ8Params, out_q8_row_stride_bytes) == 20, "QsGdnNormGateQ8Params.out_q8_row_stride_bytes offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsGdnNormGateQ8Params, eps) == 24, "QsGdnNormGateQ8Params.eps offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsGdnNormGateQ8Params, _pad) == 28, "QsGdnNormGateQ8Params._pad offset");

struct QsPleConvAddParams {
    qs_u32 B;
    qs_u32 channels;
    qs_u32 write_checkpoints;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsPleConvAddParams) == 16, "QsPleConvAddParams size mismatch");
QS_STATIC_ASSERT(QS_OFFSETOF(QsPleConvAddParams, B) == 0, "QsPleConvAddParams.B offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsPleConvAddParams, channels) == 4, "QsPleConvAddParams.channels offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsPleConvAddParams, write_checkpoints) == 8, "QsPleConvAddParams.write_checkpoints offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsPleConvAddParams, _pad) == 12, "QsPleConvAddParams._pad offset");

struct QsHcCombNormQ8Params {
    qs_u32 B;
    qs_u32 dim;
    qs_u32 inject_stride_elems;
    qs_u32 shexp_gate_stride_elems;
    qs_u32 has_shexp;
    float eps;
    qs_u32 _pad0;
    qs_u32 _pad1;
};
QS_STATIC_ASSERT(sizeof(QsHcCombNormQ8Params) == 32, "QsHcCombNormQ8Params size mismatch");
QS_STATIC_ASSERT(QS_OFFSETOF(QsHcCombNormQ8Params, B) == 0, "QsHcCombNormQ8Params.B offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsHcCombNormQ8Params, dim) == 4, "QsHcCombNormQ8Params.dim offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsHcCombNormQ8Params, inject_stride_elems) == 8, "QsHcCombNormQ8Params.inject_stride_elems offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsHcCombNormQ8Params, shexp_gate_stride_elems) == 12, "QsHcCombNormQ8Params.shexp_gate_stride_elems offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsHcCombNormQ8Params, has_shexp) == 16, "QsHcCombNormQ8Params.has_shexp offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsHcCombNormQ8Params, eps) == 20, "QsHcCombNormQ8Params.eps offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsHcCombNormQ8Params, _pad0) == 24, "QsHcCombNormQ8Params._pad0 offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsHcCombNormQ8Params, _pad1) == 28, "QsHcCombNormQ8Params._pad1 offset");

// Self-contained freestanding IEEE-754 exp/sigmoid/silu (zero external libcalls, zero ocml/libdevice,
// bit-identical across Metal, CUDA, HIP, RDNA4, CDNA3, and CPU reference).
QS_FUNC QS_FORCEINLINE float qs_fusion_exp_f32(float x) {
    if (qs_isnan_f32(x)) return x;
    if (x <= -88.72283935546875f) return 0.0f;
    if (x >= 88.72283935546875f) return qs_bits_to_f32(0x7F800000u);
    const float kf = qs_rint_rne(x * QS_LOG2E_F);
    const int k = (int)kf;
    const float ln2_hi = 0.693145751953125f;
    const float ln2_lo = 1.428606765330187045e-6f;
    const float r = (x - kf * ln2_hi) - kf * ln2_lo;
    float p = 1.98412698e-4f;       // 1/5040
    p = p * r + 1.38888889e-3f;     // 1/720
    p = p * r + 8.33333333e-3f;     // 1/120
    p = p * r + 4.16666667e-2f;     // 1/24
    p = p * r + 1.66666667e-1f;     // 1/6
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    if (k < -126) {
        const float s1 = qs_bits_to_f32((qs_u32)(k + 191) << 23u);
        const float s2 = qs_bits_to_f32((qs_u32)(63) << 23u); // 2^-64
        return (p * s1) * s2;
    }
    if (k > 127) {
        const float s1 = qs_bits_to_f32((qs_u32)(k + 63) << 23u);
        const float s2 = qs_bits_to_f32((qs_u32)(191) << 23u); // 2^64
        return (p * s1) * s2;
    }
    const float scale = qs_bits_to_f32((qs_u32)(k + 127) << 23u);
    return p * scale;
}

QS_FUNC QS_FORCEINLINE float qs_fusion_sigmoid_f32(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + qs_fusion_exp_f32(-x));
    }
    const float e = qs_fusion_exp_f32(x);
    return e / (1.0f + e);
}

QS_FUNC QS_FORCEINLINE float qs_fusion_silu_f32(float x) {
    return x * qs_fusion_sigmoid_f32(x);
}

// ---------------------------------------------------------------------------
// 1. GDN Output RMSNorm * Sigmoid(z) -> Q8_1 F32 (`qs_fusion_gdn_norm_gate_q8_f32`)
//    Matches ROCm/plasm `k_gdn_norm_gate_q8`:
//      For each (tok, hv) with head_dim = 128:
//        inv_rms = rsqrt(mean(out[0..127]^2) + eps)
//        y[j] = out[j] * inv_rms * ssm_norm[j] * sigmoid(z[j])
//        Quantize 4 contiguous 32-element blocks -> 40-byte Q8_1 F32 blocks.
//    Launch: `tg_x = 32`, `grid_x = B * v_heads` (1 threadgroup per (tok, hv)).
// ---------------------------------------------------------------------------

QS_KERNEL qs_fusion_gdn_norm_gate_q8_f32(
    QS_BUF_IN(float, out_in, 0),
    QS_BUF_IN(float, ssm_norm, 1),
    QS_BUF_IN(float, z_in, 2),
    QS_BUF_OUT(qs_u8, out_q8, 3),
    QS_PARAM(QsGdnNormGateQ8Params, p, 4)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 tgid = QS_TG1_IDX();
    const qs_u32 lane = QS_THREAD_IDX_FLAT();
    if (lane >= 32u || p.B == 0u || p.v_heads == 0u) return;
    if (tgid >= p.B * p.v_heads) return;

    const qs_u32 tok = tgid / p.v_heads;
    const qs_u32 hv = tgid - tok * p.v_heads;

    const qs_u64 out_base = (qs_u64)tok * (qs_u64)p.out_row_stride_elems + (qs_u64)p.out_offset_elems + (qs_u64)hv * 128u;
    const qs_u64 z_base = (qs_u64)tok * (qs_u64)p.z_row_stride_elems + (qs_u64)hv * 128u;

    float v_out[4];
    float v_norm[4];
    float v_z[4];
    for (qs_u32 c = 0u; c < 4u; ++c) {
        const qs_u32 idx = c * 32u + lane;
        v_out[c] = out_in[out_base + idx];
        v_norm[c] = ssm_norm[idx];
        v_z[c] = z_in[z_base + idx];
    }

    QS_SHARED(float, smem, 32);
    const float local_sq = v_out[0] * v_out[0] + v_out[1] * v_out[1] + v_out[2] * v_out[2] + v_out[3] * v_out[3];
    smem[lane] = local_sq;
    QS_BARRIER_TG();
    for (qs_u32 stride = 16u; stride > 0u; stride >>= 1u) {
        if (lane < stride) {
            smem[lane] = smem[lane] + smem[lane + stride];
        }
        QS_BARRIER_TG();
    }

    const float inv_rms = qs_rsqrt_precise(smem[0] * (1.0f / 128.0f) + p.eps);
    const qs_u64 q8_head_base = (qs_u64)tok * (qs_u64)p.out_q8_row_stride_bytes + (qs_u64)hv * 4u * (qs_u64)QS_BLOCK_BYTES_Q8_1_F32;

    for (qs_u32 c = 0u; c < 4u; ++c) {
        const float y = v_out[c] * inv_rms * v_norm[c] * qs_fusion_sigmoid_f32(v_z[c]);
        const float xf = qs_q8_1_f32_sanitize_lane(y);

        smem[lane] = qs_fabs(xf);
        QS_BARRIER_TG();
        for (qs_u32 stride = 16u; stride > 0u; stride >>= 1u) {
            if (lane < stride) {
                const float o = smem[lane + stride];
                if (o > smem[lane]) smem[lane] = o;
            }
            QS_BARRIER_TG();
        }
        const QsQ8_1F32Scale sc = qs_q8_1_f32_compute_scale(smem[0]);
        const qs_i8 q_i = qs_round_rne_clamp_i8(xf * sc.inv);

        smem[lane] = (float)((int)q_i);
        QS_BARRIER_TG();
        for (qs_u32 stride = 16u; stride > 0u; stride >>= 1u) {
            if (lane < stride) {
                smem[lane] = smem[lane] + smem[lane + stride];
            }
            QS_BARRIER_TG();
        }

        const qs_u64 boff = q8_head_base + (qs_u64)c * (qs_u64)QS_BLOCK_BYTES_Q8_1_F32;
        if (lane == 0u) {
            QS_GLOBAL_PTR(float) hdr = (QS_GLOBAL_PTR(float))&out_q8[boff];
            hdr[0] = sc.d;
            hdr[1] = qs_q8_1_f32_compute_sum(sc.d, smem[0]);
        }
        out_q8[boff + 8u + (qs_u64)lane] = (qs_u8)q_i;
        QS_BARRIER_TG();
    }
}

// ---------------------------------------------------------------------------
// 2. PLE Dilated Causal Conv1d + SiLU + Residual Add (`qs_fusion_ple_conv_add_f32`)
//    Matches ROCm/plasm `k_ple_conv_add` (B=1) and `k_ple_conv_add_b8` (B<=8 checkpoints):
//      Dilated depthwise conv1d (k=4, dilation=3, history=9, F16 weights w_f16[channels, 4]):
//        win[0..8] = hist_in[0..8, ch]; win[9..9+B-1] = normed[0..B-1, ch]
//        for t in 0..B-1:
//          y = w0*win[t+0] + w1*win[t+3] + w2*win[t+6] + w3*win[t+9]
//          hidden[t, ch] += gated[t, ch] + silu(y)
//          if write_checkpoints != 0:
//            hist_out[(t*9 + h)*channels + ch] = win[t + 1 + h]  for h in 0..8
//        if write_checkpoints == 0:
//          hist_out[h*channels + ch] = win[B + h]  for h in 0..8
//    Launch: `tg_x = 256`, `grid_x = ceil(channels / 256)`.
// ---------------------------------------------------------------------------

QS_KERNEL qs_fusion_ple_conv_add_f32(
    QS_BUF_OUT(float, hidden, 0),
    QS_BUF_IN(float, gated, 1),
    QS_BUF_IN(float, normed, 2),
    QS_BUF_IN(float, hist_in, 3),
    QS_BUF_IN(qs_u16, w_f16, 4),
    QS_BUF_OUT(float, hist_out, 5),
    QS_PARAM(QsPleConvAddParams, p, 6)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 ch = QS_TG1_IDX() * 256u + QS_THREAD_IDX_FLAT();
    if (ch >= p.channels || p.B == 0u || p.B > 8u) return;

    const qs_u64 c64 = (qs_u64)ch;
    const qs_u64 ch_stride = (qs_u64)p.channels;

    const float w0 = qs_f16_bits_to_f32_sw(w_f16[c64 * 4u + 0u]);
    const float w1 = qs_f16_bits_to_f32_sw(w_f16[c64 * 4u + 1u]);
    const float w2 = qs_f16_bits_to_f32_sw(w_f16[c64 * 4u + 2u]);
    const float w3 = qs_f16_bits_to_f32_sw(w_f16[c64 * 4u + 3u]);

    float h0 = hist_in[0u * ch_stride + c64];
    float h1 = hist_in[1u * ch_stride + c64];
    float h2 = hist_in[2u * ch_stride + c64];
    float h3 = hist_in[3u * ch_stride + c64];
    float h4 = hist_in[4u * ch_stride + c64];
    float h5 = hist_in[5u * ch_stride + c64];
    float h6 = hist_in[6u * ch_stride + c64];
    float h7 = hist_in[7u * ch_stride + c64];
    float h8 = hist_in[8u * ch_stride + c64];

    for (qs_u32 t = 0u; t < p.B; ++t) {
        const qs_u64 toff = (qs_u64)t * ch_stride + c64;
        const float nt = normed[toff];
        const float y = ((w0 * h0 + w1 * h3) + w2 * h6) + w3 * nt;
        const float s = qs_fusion_silu_f32(y);
        hidden[toff] = (hidden[toff] + gated[toff]) + s;

        h0 = h1;
        h1 = h2;
        h2 = h3;
        h3 = h4;
        h4 = h5;
        h5 = h6;
        h6 = h7;
        h7 = h8;
        h8 = nt;

        if (p.write_checkpoints != 0u) {
            const qs_u64 ckpt_base = (qs_u64)t * 9u * ch_stride + c64;
            hist_out[ckpt_base + 0u * ch_stride] = h0;
            hist_out[ckpt_base + 1u * ch_stride] = h1;
            hist_out[ckpt_base + 2u * ch_stride] = h2;
            hist_out[ckpt_base + 3u * ch_stride] = h3;
            hist_out[ckpt_base + 4u * ch_stride] = h4;
            hist_out[ckpt_base + 5u * ch_stride] = h5;
            hist_out[ckpt_base + 6u * ch_stride] = h6;
            hist_out[ckpt_base + 7u * ch_stride] = h7;
            hist_out[ckpt_base + 8u * ch_stride] = h8;
        }
    }

    if (p.write_checkpoints == 0u) {
        hist_out[0u * ch_stride + c64] = h0;
        hist_out[1u * ch_stride + c64] = h1;
        hist_out[2u * ch_stride + c64] = h2;
        hist_out[3u * ch_stride + c64] = h3;
        hist_out[4u * ch_stride + c64] = h4;
        hist_out[5u * ch_stride + c64] = h5;
        hist_out[6u * ch_stride + c64] = h6;
        hist_out[7u * ch_stride + c64] = h7;
        hist_out[8u * ch_stride + c64] = h8;
    }
}

// ---------------------------------------------------------------------------
// 3. Fused HC Combine + Next Grouped RMSNorm + Q8_1 (`qs_fusion_hc_comb_norm_q8_f32`)
//    Matches ROCm/plasm `k_hc_comb_norm`:
//      For each (tok, c) with c in 0..3 and dim = 2048 (tgid = tok * 4 + c):
//        w_inj = 2.0f * sigmoid(inject[tok * inject_stride_elems + c] * 0.25f)
//        branch[j] = block_out[tok, j] + (has_shexp ? sigmoid(shexp_gate[tok * shexp_gate_stride_elems]) * shexp_out[tok, j] : 0)
//        res_hc[tgid, j] += w_inj * branch[j]  (updated in-place, kept in registers)
//        inv_rms = rsqrt(mean_j(res_hc[tgid, j]^2) + eps)
//        out_xn[tgid, j] = res_hc[tgid, j] * next_norm_w[c, j] * inv_rms
//        out_xn_q8[tgid, blk] = Q8_1_F32(out_xn[tgid, blk*32 .. blk*32+31])
//    Launch: `tg_x = 256`, `grid_x = B * 4` (1 threadgroup per (tok, stream)).
//    Precondition: `dim == 2048` (each of 256 threads owns 8 elements, stride 256).
// ---------------------------------------------------------------------------

QS_KERNEL qs_fusion_hc_comb_norm_q8_f32(
    QS_BUF_OUT(float, res_hc, 0),
    QS_BUF_IN(float, block_out, 1),
    QS_BUF_IN(float, inject, 2),
    QS_BUF_IN(float, shexp_out, 3),
    QS_BUF_IN(float, shexp_gate, 4),
    QS_BUF_IN(float, next_norm_w, 5),
    QS_BUF_OUT(float, out_xn, 6),
    QS_BUF_OUT(qs_u8, out_xn_q8, 7),
    QS_PARAM(QsHcCombNormQ8Params, p, 8)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 tgid = QS_TG1_IDX();
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (tid >= 256u || p.B == 0u || p.dim != 2048u) return;
    if (tgid >= p.B * 4u) return;

    const qs_u32 tok = tgid >> 2u;
    const qs_u32 c = tgid & 3u;
    const qs_u64 stream_base = (qs_u64)tgid * 2048u;
    const qs_u64 tok_base = (qs_u64)tok * 2048u;
    const qs_u64 norm_base = (qs_u64)c * 2048u;

    const float w_inj = 2.0f * qs_fusion_sigmoid_f32(inject[(qs_u64)tok * (qs_u64)p.inject_stride_elems + (qs_u64)c] * 0.25f);
    const float w_shexp = (p.has_shexp != 0u)
        ? qs_fusion_sigmoid_f32(shexp_gate[(qs_u64)tok * (qs_u64)p.shexp_gate_stride_elems])
        : 0.0f;

    float cached[8];
    float local_sq = 0.0f;
    for (qs_u32 k = 0u; k < 8u; ++k) {
        const qs_u32 col = k * 256u + tid;
        float br = block_out[tok_base + col];
        if (p.has_shexp != 0u) {
            br = br + shexp_out[tok_base + col] * w_shexp;
        }
        const float updated = res_hc[stream_base + col] + br * w_inj;
        res_hc[stream_base + col] = updated;
        cached[k] = updated;
        local_sq = local_sq + updated * updated;
    }

    QS_SHARED(float, s_red, 256);
    s_red[tid] = local_sq;
    QS_BARRIER_TG();
    for (qs_u32 stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            s_red[tid] = s_red[tid] + s_red[tid + stride];
        }
        QS_BARRIER_TG();
    }

    const float inv_rms = qs_rsqrt_precise(s_red[0] * (1.0f / 2048.0f) + p.eps);
    const qs_u64 q8_stream_base = (qs_u64)tgid * 64u * (qs_u64)QS_BLOCK_BYTES_Q8_1_F32;

    const qs_u32 sub_id = tid >> 5u;
    const qs_u32 sub_lane = tid & 31u;
    const qs_u32 sub_base = sub_id * 32u;

    for (qs_u32 k = 0u; k < 8u; ++k) {
        const qs_u32 col = k * 256u + tid;
        const float val = (cached[k] * next_norm_w[norm_base + col]) * inv_rms;
        out_xn[stream_base + col] = val;

        const float xf = qs_q8_1_f32_sanitize_lane(val);
        s_red[tid] = qs_fabs(xf);
        QS_BARRIER_TG();
        for (qs_u32 stride = 16u; stride > 0u; stride >>= 1u) {
            if (sub_lane < stride) {
                const float o = s_red[sub_base + sub_lane + stride];
                if (o > s_red[sub_base + sub_lane]) s_red[sub_base + sub_lane] = o;
            }
            QS_BARRIER_TG();
        }
        const QsQ8_1F32Scale sc = qs_q8_1_f32_compute_scale(s_red[sub_base]);
        const qs_i8 q_i = qs_round_rne_clamp_i8(xf * sc.inv);

        s_red[tid] = (float)((int)q_i);
        QS_BARRIER_TG();
        for (qs_u32 stride = 16u; stride > 0u; stride >>= 1u) {
            if (sub_lane < stride) {
                s_red[sub_base + sub_lane] = s_red[sub_base + sub_lane] + s_red[sub_base + sub_lane + stride];
            }
            QS_BARRIER_TG();
        }

        const qs_u32 blk = k * 8u + sub_id;
        const qs_u64 boff = q8_stream_base + (qs_u64)blk * (qs_u64)QS_BLOCK_BYTES_Q8_1_F32;
        if (sub_lane == 0u) {
            QS_GLOBAL_PTR(float) hdr = (QS_GLOBAL_PTR(float))&out_xn_q8[boff];
            hdr[0] = sc.d;
            hdr[1] = qs_q8_1_f32_compute_sum(sc.d, s_red[sub_base]);
        }
        out_xn_q8[boff + 8u + (qs_u64)sub_lane] = (qs_u8)q_i;
        QS_BARRIER_TG();
    }
}
