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
