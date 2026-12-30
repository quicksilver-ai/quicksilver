// SPDX-License-Identifier: Apache-2.0
// Portable C++14 HINT2–HINT8 H256 activation rotation and B256F INT8 quantizer kernels.
//
// Wraps the single-owner `qs_fwht` primitives in `packages/groups/common/include/qs_kernel.h:1341-1482`
// (SplitMix64 sign flip, wave32 register FWHT-256 butterfly with 0 LDS, and NaN-preserving
// `block256_quant_scale` -> `qNaN` scale on any non-finite input lane). Zero duplicated math.
//
// Launch geometry:
//   - 1 wave32 (`tg_x = 32`) per `(row m, 256-element K-block g)`: `grid_x = M * (K / 256)`
//   - Preconditions: `K % 256 == 0`, `K > 0`.

#include "qs_kernel.h"

struct QsHintRotParams {
    qs_u32 M;
    qs_u32 K;
    qs_u32 x_row_stride;
    qs_u32 y_row_stride;
};
QS_STATIC_ASSERT(sizeof(QsHintRotParams) == 16, "");

// 1. `[M, K]` F32 -> `[M, K]` F32 `x_rot` (decode/verify W{2..8}A16).
QS_KERNEL qs_fmt_hint_fwht256_f32(
    QS_BUF_IN(float, x_in, 0),
    QS_BUF_OUT(float, x_rot, 1),
    QS_PARAM(QsHintRotParams, p, 2)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 lane = QS_THREAD_IDX_FLAT();
    if (lane >= 32u || p.M == 0u || p.K == 0u) return;
    const qs_u32 n_blk = p.K >> 8u;
    const qs_u32 tgid = QS_TG1_IDX();
    if (tgid >= p.M * n_blk) return;

    const qs_u32 m = tgid / n_blk;
    const qs_u32 g = tgid - m * n_blk;
    const qs_u32 k0 = (g << 8u) + (lane << 3u);
    const qs_u64 in_base = (qs_u64)m * (qs_u64)p.x_row_stride + (qs_u64)k0;
    const qs_u64 out_base = (qs_u64)m * (qs_u64)p.y_row_stride + (qs_u64)k0;

    float v[8];
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) {
        v[r] = x_in[in_base + r] * qs_fwht::splitmix64_sign((qs_u64)(k0 + r));
    }
    qs_fwht::fwht256_in_reg(v, lane);
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) {
        x_rot[out_base + r] = v[r];
    }
}

// 2. `[M, K]` F32 -> `[M, K]` `i8` + `[M, K/256]` `f32` `x_s` (`I8-H256-B256F`, prefill WMMA INT8).
QS_KERNEL qs_fmt_hint_fwht256_quant_i8(
    QS_BUF_IN(float, x_in, 0),
    QS_BUF_OUT(qs_i8, x_q, 1),
    QS_BUF_OUT(float, x_s, 2),
    QS_PARAM(QsHintRotParams, p, 3)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 lane = QS_THREAD_IDX_FLAT();
    if (lane >= 32u || p.M == 0u || p.K == 0u) return;
    const qs_u32 n_blk = p.K >> 8u;
    const qs_u32 tgid = QS_TG1_IDX();
    if (tgid >= p.M * n_blk) return;

    const qs_u32 m = tgid / n_blk;
    const qs_u32 g = tgid - m * n_blk;
    const qs_u32 k0 = (g << 8u) + (lane << 3u);
    const qs_u64 in_base = (qs_u64)m * (qs_u64)p.x_row_stride + (qs_u64)k0;
    const qs_u64 out_base = (qs_u64)m * (qs_u64)p.y_row_stride + (qs_u64)k0;

    float v[8];
    bool local_nonfinite = false;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) {
        const float xv = x_in[in_base + r];
        if (!qs_fwht::isfinite_f32(xv)) local_nonfinite = true;
        v[r] = xv * qs_fwht::splitmix64_sign((qs_u64)(k0 + r));
    }
    const bool row_nonfinite = (qs_simd32_or_u32_precise(local_nonfinite ? 1u : 0u) != 0u);

    qs_fwht::fwht256_in_reg(v, lane);
    const qs_fwht::Block256QuantScale q = qs_fwht::block256_quant_scale(v, 1.0e-20f, row_nonfinite);
    if (lane == 0u) {
        x_s[(qs_u64)m * (qs_u64)n_blk + (qs_u64)g] = q.sv;
    }
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) {
        const float s = v[r] * q.inv;
        const float clamped = (s > 127.0f) ? 127.0f : ((s < -127.0f) ? -127.0f : s);
        x_q[out_base + r] = (qs_i8)(qs_i32)qs_rint_rne(clamped);
    }
}

// 3. `[M, 2*K]` F32 (`gate[0..K-1] | up[0..K-1]`) -> `silu(gate) * up` -> FWHT-256 -> `[M, K]` F32 `x_rot`.
QS_KERNEL qs_fmt_hint_swiglu_fwht256_f32(
    QS_BUF_IN(float, gu_in, 0),
    QS_BUF_OUT(float, x_rot, 1),
    QS_PARAM(QsHintRotParams, p, 2)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 lane = QS_THREAD_IDX_FLAT();
    if (lane >= 32u || p.M == 0u || p.K == 0u) return;
    const qs_u32 n_blk = p.K >> 8u;
    const qs_u32 tgid = QS_TG1_IDX();
    if (tgid >= p.M * n_blk) return;

    const qs_u32 m = tgid / n_blk;
    const qs_u32 g = tgid - m * n_blk;
    const qs_u32 k0 = (g << 8u) + (lane << 3u);
    const qs_u64 gate_base = (qs_u64)m * (qs_u64)p.x_row_stride + (qs_u64)k0;
    const qs_u64 up_base = gate_base + (qs_u64)p.K;
    const qs_u64 out_base = (qs_u64)m * (qs_u64)p.y_row_stride + (qs_u64)k0;

    float v[8];
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) {
        const float gv = gu_in[gate_base + r];
        const float uv = gu_in[up_base + r];
        v[r] = (qs_silu_freestanding_f32(gv) * uv) * qs_fwht::splitmix64_sign((qs_u64)(k0 + r));
    }
    qs_fwht::fwht256_in_reg(v, lane);
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) {
        x_rot[out_base + r] = v[r];
    }
}

// 4. `[M, 2*K]` F32 (`gate|up`) -> `silu(gate) * up` -> FWHT-256 + `B256F` quant -> `[M, K]` `i8` + `[M, K/256]` `f32`.
QS_KERNEL qs_fmt_hint_swiglu_fwht256_quant_i8(
    QS_BUF_IN(float, gu_in, 0),
    QS_BUF_OUT(qs_i8, x_q, 1),
    QS_BUF_OUT(float, x_s, 2),
    QS_PARAM(QsHintRotParams, p, 3)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 lane = QS_THREAD_IDX_FLAT();
    if (lane >= 32u || p.M == 0u || p.K == 0u) return;
    const qs_u32 n_blk = p.K >> 8u;
    const qs_u32 tgid = QS_TG1_IDX();
    if (tgid >= p.M * n_blk) return;

    const qs_u32 m = tgid / n_blk;
    const qs_u32 g = tgid - m * n_blk;
    const qs_u32 k0 = (g << 8u) + (lane << 3u);
    const qs_u64 gate_base = (qs_u64)m * (qs_u64)p.x_row_stride + (qs_u64)k0;
    const qs_u64 up_base = gate_base + (qs_u64)p.K;
    const qs_u64 out_base = (qs_u64)m * (qs_u64)p.y_row_stride + (qs_u64)k0;

    float v[8];
    bool local_nonfinite = false;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) {
        const float gv = gu_in[gate_base + r];
        const float uv = gu_in[up_base + r];
        const float act = qs_silu_freestanding_f32(gv) * uv;
        if (!qs_fwht::isfinite_f32(act)) local_nonfinite = true;
        v[r] = act * qs_fwht::splitmix64_sign((qs_u64)(k0 + r));
    }
    const bool row_nonfinite = (qs_simd32_or_u32_precise(local_nonfinite ? 1u : 0u) != 0u);

    qs_fwht::fwht256_in_reg(v, lane);
    const qs_fwht::Block256QuantScale q = qs_fwht::block256_quant_scale(v, 1.0e-20f, row_nonfinite);
    if (lane == 0u) {
        x_s[(qs_u64)m * (qs_u64)n_blk + (qs_u64)g] = q.sv;
    }
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) {
        const float s = v[r] * q.inv;
        const float clamped = (s > 127.0f) ? 127.0f : ((s < -127.0f) ? -127.0f : s);
        x_q[out_base + r] = (qs_i8)(qs_i32)qs_rint_rne(clamped);
    }
}

// ---------------------------------------------------------------------------
// 5. HC Bottleneck `silu(0.25 * x)` -> FWHT-256 (`K = 256`, 1 wave32/row)
//    Launch: `tg_x = 32`, `grid_x = M`.
// ---------------------------------------------------------------------------
QS_KERNEL qs_fmt_hint_scale_silu_fwht256_f32(
    QS_BUF_IN(float, x_in, 0),
    QS_BUF_OUT(float, x_rot, 1),
    QS_PARAM(QsHintRotParams, p, 2)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 lane = QS_THREAD_IDX_FLAT();
    const qs_u32 m = QS_TG1_IDX();
    if (lane >= 32u || m >= p.M || p.K != 256u) return;

    const qs_u32 k0 = lane << 3u;
    const qs_u64 in_base = (qs_u64)m * (qs_u64)p.x_row_stride + (qs_u64)k0;
    const qs_u64 out_base = (qs_u64)m * (qs_u64)p.y_row_stride + (qs_u64)k0;

    float v[8];
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) {
        const float act = qs_silu_freestanding_f32(x_in[in_base + r] * 0.25f);
        v[r] = act * qs_fwht::splitmix64_sign((qs_u64)(k0 + r));
    }
    qs_fwht::fwht256_in_reg(v, lane);
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) {
        x_rot[out_base + r] = v[r];
    }
}

QS_KERNEL qs_fmt_hint_scale_silu_fwht256_quant_i8(
    QS_BUF_IN(float, x_in, 0),
    QS_BUF_OUT(qs_i8, x_q, 1),
    QS_BUF_OUT(float, x_s, 2),
    QS_PARAM(QsHintRotParams, p, 3)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 lane = QS_THREAD_IDX_FLAT();
    const qs_u32 m = QS_TG1_IDX();
    if (lane >= 32u || m >= p.M || p.K != 256u) return;

    const qs_u32 k0 = lane << 3u;
    const qs_u64 in_base = (qs_u64)m * (qs_u64)p.x_row_stride + (qs_u64)k0;
    const qs_u64 out_base = (qs_u64)m * (qs_u64)p.y_row_stride + (qs_u64)k0;

    float v[8];
    bool local_nonfinite = false;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) {
        const float act = qs_silu_freestanding_f32(x_in[in_base + r] * 0.25f);
        if (!qs_fwht::isfinite_f32(act)) local_nonfinite = true;
        v[r] = act * qs_fwht::splitmix64_sign((qs_u64)(k0 + r));
    }
    const bool row_nonfinite = (qs_simd32_or_u32_precise(local_nonfinite ? 1u : 0u) != 0u);

    qs_fwht::fwht256_in_reg(v, lane);
    const qs_fwht::Block256QuantScale q = qs_fwht::block256_quant_scale(v, 1.0e-20f, row_nonfinite);
    if (lane == 0u) {
        x_s[(qs_u64)m] = q.sv;
    }
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) {
        const float s = v[r] * q.inv;
        const float clamped = (s > 127.0f) ? 127.0f : ((s < -127.0f) ? -127.0f : s);
        x_q[out_base + r] = (qs_i8)(qs_i32)qs_rint_rne(clamped);
    }
}

// ---------------------------------------------------------------------------
// 6. Fused HC Pre-Mix -> F32 `cur_f32` + FWHT-256 (`cur_rot` or `cur_q/cur_s`)
//    cur[m, k] = 0.25 * sum_{c=0..3} xn[m, c, k] * sigmoid(gate[m, c, k])
//    Launch: `tg_x = 32`, `grid_x = M * (K / 256)`.
// ---------------------------------------------------------------------------
QS_KERNEL qs_fmt_hint_hc_pre_mix_fwht256_f32(
    QS_BUF_IN(float, xn_in, 0),
    QS_BUF_IN(float, gate_in, 1),
    QS_BUF_OUT(float, cur_f32, 2),
    QS_BUF_OUT(float, cur_rot, 3),
    QS_PARAM(QsHintRotParams, p, 4)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 lane = QS_THREAD_IDX_FLAT();
    if (lane >= 32u || p.M == 0u || p.K == 0u) return;
    const qs_u32 n_blk = p.K >> 8u;
    const qs_u32 tgid = QS_TG1_IDX();
    if (tgid >= p.M * n_blk) return;

    const qs_u32 m = tgid / n_blk;
    const qs_u32 g = tgid - m * n_blk;
    const qs_u32 k0 = (g << 8u) + (lane << 3u);
    const qs_u64 dim = (qs_u64)p.K;
    const qs_u64 sbase = (qs_u64)m * 4ull * dim + (qs_u64)k0;
    const qs_u64 out_base = (qs_u64)m * (qs_u64)p.y_row_stride + (qs_u64)k0;

    float v[8];
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) {
        const qs_u64 o = sbase + r;
        float acc = 0.0f;
        acc = acc + xn_in[o + 0ull * dim] * qs_sigmoid_freestanding_f32(gate_in[o + 0ull * dim]);
        acc = acc + xn_in[o + 1ull * dim] * qs_sigmoid_freestanding_f32(gate_in[o + 1ull * dim]);
        acc = acc + xn_in[o + 2ull * dim] * qs_sigmoid_freestanding_f32(gate_in[o + 2ull * dim]);
        acc = acc + xn_in[o + 3ull * dim] * qs_sigmoid_freestanding_f32(gate_in[o + 3ull * dim]);
        const float y = acc * 0.25f;
        cur_f32[out_base + r] = y;
        v[r] = y * qs_fwht::splitmix64_sign((qs_u64)(k0 + r));
    }
    qs_fwht::fwht256_in_reg(v, lane);
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) {
        cur_rot[out_base + r] = v[r];
    }
}

QS_KERNEL qs_fmt_hint_hc_pre_mix_fwht256_quant_i8(
    QS_BUF_IN(float, xn_in, 0),
    QS_BUF_IN(float, gate_in, 1),
    QS_BUF_OUT(float, cur_f32, 2),
    QS_BUF_OUT(qs_i8, cur_q, 3),
    QS_BUF_OUT(float, cur_s, 4),
    QS_PARAM(QsHintRotParams, p, 5)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 lane = QS_THREAD_IDX_FLAT();
    if (lane >= 32u || p.M == 0u || p.K == 0u) return;
    const qs_u32 n_blk = p.K >> 8u;
    const qs_u32 tgid = QS_TG1_IDX();
    if (tgid >= p.M * n_blk) return;

    const qs_u32 m = tgid / n_blk;
    const qs_u32 g = tgid - m * n_blk;
    const qs_u32 k0 = (g << 8u) + (lane << 3u);
    const qs_u64 dim = (qs_u64)p.K;
    const qs_u64 sbase = (qs_u64)m * 4ull * dim + (qs_u64)k0;
    const qs_u64 out_base = (qs_u64)m * (qs_u64)p.y_row_stride + (qs_u64)k0;

    float v[8];
    bool local_nonfinite = false;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) {
        const qs_u64 o = sbase + r;
        float acc = 0.0f;
        acc = acc + xn_in[o + 0ull * dim] * qs_sigmoid_freestanding_f32(gate_in[o + 0ull * dim]);
        acc = acc + xn_in[o + 1ull * dim] * qs_sigmoid_freestanding_f32(gate_in[o + 1ull * dim]);
        acc = acc + xn_in[o + 2ull * dim] * qs_sigmoid_freestanding_f32(gate_in[o + 2ull * dim]);
        acc = acc + xn_in[o + 3ull * dim] * qs_sigmoid_freestanding_f32(gate_in[o + 3ull * dim]);
        const float y = acc * 0.25f;
        cur_f32[out_base + r] = y;
        if (!qs_fwht::isfinite_f32(y)) local_nonfinite = true;
        v[r] = y * qs_fwht::splitmix64_sign((qs_u64)(k0 + r));
    }
    const bool row_nonfinite = (qs_simd32_or_u32_precise(local_nonfinite ? 1u : 0u) != 0u);

    qs_fwht::fwht256_in_reg(v, lane);
    const qs_fwht::Block256QuantScale q = qs_fwht::block256_quant_scale(v, 1.0e-20f, row_nonfinite);
    if (lane == 0u) {
        cur_s[(qs_u64)m * (qs_u64)n_blk + (qs_u64)g] = q.sv;
    }
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) {
        const float s = v[r] * q.inv;
        const float clamped = (s > 127.0f) ? 127.0f : ((s < -127.0f) ? -127.0f : s);
        cur_q[out_base + r] = (qs_i8)(qs_i32)qs_rint_rne(clamped);
    }
}

// ---------------------------------------------------------------------------
// 7. Pure-F32 GDN Output RMSNorm(D=128) * sigmoid(z) (`qs_fmt_hint_gdn_norm_gate_f32`)
//    Launch: `tg_x = 32`, `grid_x = B * v_heads`.
// ---------------------------------------------------------------------------
struct QsHintGdnNormGateParams {
    qs_u32 B;
    qs_u32 v_heads;
    qs_u32 out_row_stride_elems;
    qs_u32 out_offset_elems;
    qs_u32 z_row_stride_elems;
    qs_u32 dst_row_stride_elems;
    float eps;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsHintGdnNormGateParams) == 32, "");

QS_KERNEL qs_fmt_hint_gdn_norm_gate_f32(
    QS_BUF_IN(float, out_in, 0),
    QS_BUF_IN(float, ssm_norm, 1),
    QS_BUF_IN(float, z_in, 2),
    QS_BUF_OUT(float, out_f32, 3),
    QS_PARAM(QsHintGdnNormGateParams, p, 4)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 tgid = QS_TG1_IDX();
    const qs_u32 lane = QS_THREAD_IDX_FLAT();
    if (lane >= 32u || p.B == 0u || p.v_heads == 0u) return;
    if (tgid >= p.B * p.v_heads) return;

    const qs_u32 tok = tgid / p.v_heads;
    const qs_u32 hv = tgid - tok * p.v_heads;
    const qs_u64 out_base = (qs_u64)tok * (qs_u64)p.out_row_stride_elems + (qs_u64)p.out_offset_elems + (qs_u64)hv * 128ull;
    const qs_u64 z_base = (qs_u64)tok * (qs_u64)p.z_row_stride_elems + (qs_u64)hv * 128ull;
    const qs_u64 dst_base = (qs_u64)tok * (qs_u64)p.dst_row_stride_elems + (qs_u64)hv * 128ull;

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
    const float sum_sq = qs_tg_reduce_sum_f32(smem, lane, 32u, local_sq);
    const float inv_rms = qs_rsqrt_precise(sum_sq * (1.0f / 128.0f) + p.eps);
    for (qs_u32 c = 0u; c < 4u; ++c) {
        const qs_u32 idx = c * 32u + lane;
        out_f32[dst_base + idx] = v_out[c] * inv_rms * v_norm[c] * qs_sigmoid_freestanding_f32(v_z[c]);
    }
}

// ---------------------------------------------------------------------------
// 8. Pure-F32 HC Combine + Optional Next Grouped RMSNorm (`qs_fmt_hint_hc_comb_norm_f32`)
//    Matches `qs_fusion_hc_comb_norm_q8_f32` without Q8_1 store.
//    Launch: `tg_x = 256`, `grid_x = B * 4`.
// ---------------------------------------------------------------------------
struct QsHintHcCombNormParams {
    qs_u32 B;
    qs_u32 dim;
    qs_u32 inject_stride_elems;
    qs_u32 shexp_gate_stride_elems;
    qs_u32 has_shexp;
    qs_u32 write_norm;
    float eps;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsHintHcCombNormParams) == 32, "");

QS_KERNEL qs_fmt_hint_hc_comb_norm_f32(
    QS_BUF_OUT(float, res_hc, 0),
    QS_BUF_IN(float, block_out, 1),
    QS_BUF_IN(float, inject, 2),
    QS_BUF_IN(float, shexp_out, 3),
    QS_BUF_IN(float, shexp_gate, 4),
    QS_BUF_IN(float, next_norm_w, 5),
    QS_BUF_OUT(float, out_xn, 6),
    QS_PARAM(QsHintHcCombNormParams, p, 7)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 tgid = QS_TG1_IDX();
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (tid >= 256u || p.B == 0u || p.dim != 2048u) return;
    if (tgid >= p.B * 4u) return;

    const qs_u32 tok = tgid >> 2u;
    const qs_u32 c = tgid & 3u;
    const qs_u64 stream_base = (qs_u64)tgid * 2048ull;
    const qs_u64 tok_base = (qs_u64)tok * 2048ull;
    const qs_u64 norm_base = (qs_u64)c * 2048ull;

    const float w_inj = 2.0f * qs_sigmoid_freestanding_f32(inject[(qs_u64)tok * (qs_u64)p.inject_stride_elems + (qs_u64)c] * 0.25f);
    const float w_shexp = (p.has_shexp != 0u)
        ? qs_sigmoid_freestanding_f32(shexp_gate[(qs_u64)tok * (qs_u64)p.shexp_gate_stride_elems])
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

    if (p.write_norm == 0u) return;

    QS_SHARED(float, s_red, 256);
    const float sum_sq = qs_tg_reduce_sum_f32(s_red, tid, 256u, local_sq);
    const float inv_rms = qs_rsqrt_precise(sum_sq * (1.0f / 2048.0f) + p.eps);
    for (qs_u32 k = 0u; k < 8u; ++k) {
        const qs_u32 col = k * 256u + tid;
        out_xn[stream_base + col] = (cached[k] * next_norm_w[norm_base + col]) * inv_rms;
    }
}

// ---------------------------------------------------------------------------
// 9. 2D-Parallel F32 GEMM (`qs_fmt_hint_gemm_f32_f32`) for low-M F32 weights
//    (`block_inject_weight [4, 8192]`, `in_proj_ba [64, 2048]`) across both
//    decode (`B=1`) and prefill (`B=9..2048`).
//    Splits `B` into 8-row tiles across the grid so `M=4, B=512` launches 256
//    wave32 workgroups (full CU occupancy) instead of 4 serial waves!
//    Launch: `tg_x = 32`, `grid_x = M * ((B + 7) / 8)`. Precondition: `K % 128 == 0`.
// ---------------------------------------------------------------------------
struct QsHintGemmF32Params {
    qs_u32 B;
    qs_u32 M;
    qs_u32 K;
    qs_u32 y_stride_elems;
    qs_u32 x_stride_elems;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsHintGemmF32Params) == 24, "");

QS_KERNEL qs_fmt_hint_gemm_f32_f32(
    QS_BUF_OUT(float, y_out, 0),
    QS_BUF_IN(float, w_f32, 1),
    QS_BUF_IN(float, x_in, 2),
    QS_PARAM(QsHintGemmF32Params, p, 3)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 lane = QS_THREAD_IDX_FLAT();
    if (lane >= 32u || p.B == 0u || p.M == 0u || p.K == 0u) return;

    const qs_u32 n_btiles = (p.B + 7u) >> 3u;
    const qs_u32 tgid = QS_TG1_IDX();
    const qs_u32 row = tgid / n_btiles;
    const qs_u32 bt = tgid - row * n_btiles;
    if (row >= p.M) return;

    const qs_u32 b0 = bt << 3u;
    const qs_u32 rem = p.B - b0;
    const qs_u32 bn = (rem < 8u) ? rem : 8u;

    const qs_u64 w_base = (qs_u64)row * (qs_u64)p.K;
    const qs_u64 xs = (qs_u64)p.x_stride_elems;
    const qs_u64 ys = (qs_u64)p.y_stride_elems;

    if (bn == 1u) {
        float acc = 0.0f;
        const qs_u64 x0 = (qs_u64)b0 * xs;
        for (qs_u32 k = lane * 4u; k < p.K; k += 128u) {
            const qs_u64 wk = w_base + (qs_u64)k;
            const qs_u64 xk = x0 + (qs_u64)k;
            acc = qs_fma(w_f32[wk + 0u], x_in[xk + 0u], acc);
            acc = qs_fma(w_f32[wk + 1u], x_in[xk + 1u], acc);
            acc = qs_fma(w_f32[wk + 2u], x_in[xk + 2u], acc);
            acc = qs_fma(w_f32[wk + 3u], x_in[xk + 3u], acc);
        }
        acc = acc + QS_SHFL_XOR_F32(acc, 16u);
        acc = acc + QS_SHFL_XOR_F32(acc, 8u);
        acc = acc + QS_SHFL_XOR_F32(acc, 4u);
        acc = acc + QS_SHFL_XOR_F32(acc, 2u);
        acc = acc + QS_SHFL_XOR_F32(acc, 1u);
        if (lane == 0u) y_out[(qs_u64)b0 * ys + (qs_u64)row] = acc;
        return;
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    const qs_u64 xb0 = (qs_u64)(b0 + 0u) * xs;
    const qs_u64 xb1 = (bn > 1u) ? ((qs_u64)(b0 + 1u) * xs) : xb0;
    const qs_u64 xb2 = (bn > 2u) ? ((qs_u64)(b0 + 2u) * xs) : xb0;
    const qs_u64 xb3 = (bn > 3u) ? ((qs_u64)(b0 + 3u) * xs) : xb0;
    const qs_u64 xb4 = (bn > 4u) ? ((qs_u64)(b0 + 4u) * xs) : xb0;
    const qs_u64 xb5 = (bn > 5u) ? ((qs_u64)(b0 + 5u) * xs) : xb0;
    const qs_u64 xb6 = (bn > 6u) ? ((qs_u64)(b0 + 6u) * xs) : xb0;
    const qs_u64 xb7 = (bn > 7u) ? ((qs_u64)(b0 + 7u) * xs) : xb0;

    for (qs_u32 k = lane * 4u; k < p.K; k += 128u) {
        const qs_u64 wk = w_base + (qs_u64)k;
        const float w0 = w_f32[wk + 0u];
        const float w1 = w_f32[wk + 1u];
        const float w2 = w_f32[wk + 2u];
        const float w3 = w_f32[wk + 3u];
        a0 = qs_fma(w3, x_in[xb0 + k + 3u], qs_fma(w2, x_in[xb0 + k + 2u], qs_fma(w1, x_in[xb0 + k + 1u], qs_fma(w0, x_in[xb0 + k + 0u], a0))));
        if (bn > 1u) a1 = qs_fma(w3, x_in[xb1 + k + 3u], qs_fma(w2, x_in[xb1 + k + 2u], qs_fma(w1, x_in[xb1 + k + 1u], qs_fma(w0, x_in[xb1 + k + 0u], a1))));
        if (bn > 2u) a2 = qs_fma(w3, x_in[xb2 + k + 3u], qs_fma(w2, x_in[xb2 + k + 2u], qs_fma(w1, x_in[xb2 + k + 1u], qs_fma(w0, x_in[xb2 + k + 0u], a2))));
        if (bn > 3u) a3 = qs_fma(w3, x_in[xb3 + k + 3u], qs_fma(w2, x_in[xb3 + k + 2u], qs_fma(w1, x_in[xb3 + k + 1u], qs_fma(w0, x_in[xb3 + k + 0u], a3))));
        if (bn > 4u) a4 = qs_fma(w3, x_in[xb4 + k + 3u], qs_fma(w2, x_in[xb4 + k + 2u], qs_fma(w1, x_in[xb4 + k + 1u], qs_fma(w0, x_in[xb4 + k + 0u], a4))));
        if (bn > 5u) a5 = qs_fma(w3, x_in[xb5 + k + 3u], qs_fma(w2, x_in[xb5 + k + 2u], qs_fma(w1, x_in[xb5 + k + 1u], qs_fma(w0, x_in[xb5 + k + 0u], a5))));
        if (bn > 6u) a6 = qs_fma(w3, x_in[xb6 + k + 3u], qs_fma(w2, x_in[xb6 + k + 2u], qs_fma(w1, x_in[xb6 + k + 1u], qs_fma(w0, x_in[xb6 + k + 0u], a6))));
        if (bn > 7u) a7 = qs_fma(w3, x_in[xb7 + k + 3u], qs_fma(w2, x_in[xb7 + k + 2u], qs_fma(w1, x_in[xb7 + k + 1u], qs_fma(w0, x_in[xb7 + k + 0u], a7))));
    }

    float vals[8] = { a0, a1, a2, a3, a4, a5, a6, a7 };
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 bi = 0u; bi < 8u; ++bi) {
        if (bi < bn) {
            float v = vals[bi];
            v = v + QS_SHFL_XOR_F32(v, 16u);
            v = v + QS_SHFL_XOR_F32(v, 8u);
            v = v + QS_SHFL_XOR_F32(v, 4u);
            v = v + QS_SHFL_XOR_F32(v, 2u);
            v = v + QS_SHFL_XOR_F32(v, 1u);
            if (lane == 0u) y_out[(qs_u64)(b0 + bi) * ys + (qs_u64)row] = v;
        }
    }
}
