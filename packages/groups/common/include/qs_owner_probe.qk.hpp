// SPDX-License-Identifier: Apache-2.0
// Test-only elementwise owner probe kernels for `qs_kernel.h` (#922 PR 0).
// Bits in, bits out; compiled across all caller math modes (precise, mlx_safe, fast)
// to verify exact device-vs-CPU-twin parity and mode invariance.
#include "qs_kernel.h"

struct QsOwnerProbeParams {
    qs_u32 count;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsOwnerProbeParams) == 8, "QsOwnerProbeParams ABI size");

QS_KERNEL qs_probe_fp8_e4m3_decode(
    QS_BUF_IN(qs_u8, in_codes, 0),
    QS_BUF_OUT(qs_u32, out_f32_bits, 1),
    QS_PARAM(QsOwnerProbeParams, p, 2)
    QS_METAL_GRID2_ATTRS
) {
    const qs_u32 idx = QS_GRID2_X();
    if (idx >= p.count) return;
    out_f32_bits[idx] = qs_f32_to_bits(qs_fmt_fp8_e4m3_to_f32(in_codes[idx]));
}

QS_KERNEL qs_probe_f16_to_f32(
    QS_BUF_IN(qs_u16, in_bits, 0),
    QS_BUF_OUT(qs_u32, out_f32_bits, 1),
    QS_PARAM(QsOwnerProbeParams, p, 2)
    QS_METAL_GRID2_ATTRS
) {
    const qs_u32 idx = QS_GRID2_X();
    if (idx >= p.count) return;
    qs_f16 h;
    h.bits = in_bits[idx];
    out_f32_bits[idx] = qs_f32_to_bits(qs_f16_to_f32(h));
}

QS_KERNEL qs_probe_f16_bits_to_f32_hw(
    QS_BUF_IN(qs_u16, in_bits, 0),
    QS_BUF_OUT(qs_u32, out_f32_bits, 1),
    QS_PARAM(QsOwnerProbeParams, p, 2)
    QS_METAL_GRID2_ATTRS
) {
    const qs_u32 idx = QS_GRID2_X();
    if (idx >= p.count) return;
    out_f32_bits[idx] = qs_f32_to_bits(qs_f16_bits_to_f32_hw(in_bits[idx]));
}

QS_KERNEL qs_probe_f32_to_bf16_rne(
    QS_BUF_IN(qs_u32, in_bits, 0),
    QS_BUF_OUT(qs_u16, out_bf16, 1),
    QS_PARAM(QsOwnerProbeParams, p, 2)
    QS_METAL_GRID2_ATTRS
) {
    const qs_u32 idx = QS_GRID2_X();
    if (idx >= p.count) return;
    out_bf16[idx] = qs_f32_to_bf16_rne(qs_bits_to_f32(in_bits[idx])).bits;
}

QS_KERNEL qs_probe_f32_to_bf16_hw(
    QS_BUF_IN(qs_u32, in_bits, 0),
    QS_BUF_OUT(qs_u16, out_bf16, 1),
    QS_PARAM(QsOwnerProbeParams, p, 2)
    QS_METAL_GRID2_ATTRS
) {
    const qs_u32 idx = QS_GRID2_X();
    if (idx >= p.count) return;
    out_bf16[idx] = qs_bf16_from_f32_hw(qs_bits_to_f32(in_bits[idx])).bits;
}

QS_KERNEL qs_probe_f32_to_ord(
    QS_BUF_IN(qs_u32, in_bits, 0),
    QS_BUF_OUT(qs_u32, out_ord, 1),
    QS_PARAM(QsOwnerProbeParams, p, 2)
    QS_METAL_GRID2_ATTRS
) {
    const qs_u32 idx = QS_GRID2_X();
    if (idx >= p.count) return;
    out_ord[idx] = qs_f32_to_ord(qs_bits_to_f32(in_bits[idx]));
}

QS_KERNEL qs_probe_round_rne_clamp_i8(
    QS_BUF_IN(qs_u32, in_bits, 0),
    QS_BUF_OUT(qs_i8, out_q, 1),
    QS_PARAM(QsOwnerProbeParams, p, 2)
    QS_METAL_GRID2_ATTRS
) {
    const qs_u32 idx = QS_GRID2_X();
    if (idx >= p.count) return;
    out_q[idx] = qs_round_rne_clamp_i8(qs_bits_to_f32(in_bits[idx]));
}

QS_KERNEL qs_probe_round_rne_clamp_i8_turbonax(
    QS_BUF_IN(qs_u32, in_bits, 0),
    QS_BUF_OUT(qs_i8, out_q, 1),
    QS_PARAM(QsOwnerProbeParams, p, 2)
    QS_METAL_GRID2_ATTRS
) {
    const qs_u32 idx = QS_GRID2_X();
    if (idx >= p.count) return;
    out_q[idx] = qs_round_rne_clamp_i8_turbonax(qs_bits_to_f32(in_bits[idx]));
}

QS_KERNEL qs_probe_quant_rne_u2(
    QS_BUF_IN(qs_u32, in_bits, 0),
    QS_BUF_OUT(qs_u32, out_q, 1),
    QS_PARAM(QsOwnerProbeParams, p, 2)
    QS_METAL_GRID2_ATTRS
) {
    const qs_u32 idx = QS_GRID2_X();
    if (idx >= p.count) return;
    out_q[idx] = qs_quant_rne_u2(qs_bits_to_f32(in_bits[idx]));
}

QS_KERNEL qs_probe_quant_rne_s4_bias8(
    QS_BUF_IN(qs_u32, in_bits, 0),
    QS_BUF_OUT(qs_u32, out_q, 1),
    QS_PARAM(QsOwnerProbeParams, p, 2)
    QS_METAL_GRID2_ATTRS
) {
    const qs_u32 idx = QS_GRID2_X();
    if (idx >= p.count) return;
    out_q[idx] = qs_quant_rne_s4_bias8(qs_bits_to_f32(in_bits[idx]));
}

QS_KERNEL qs_probe_i32_to_nbf16(
    QS_BUF_IN(qs_i32, in_i32, 0),
    QS_BUF_OUT(qs_u16, out_bf16, 1),
    QS_PARAM(QsOwnerProbeParams, p, 2)
    QS_METAL_GRID2_ATTRS
) {
    const qs_u32 idx = QS_GRID2_X();
    if (idx >= p.count) return;
    out_bf16[idx] = qs_nbf16_to_bf16(qs_i32_to_nbf16(in_i32[idx])).bits;
}

QS_KERNEL qs_probe_float_order_f32(
    QS_BUF_IN(qs_u32, in_a, 0),
    QS_BUF_IN(qs_u32, in_b, 1),
    QS_BUF_OUT(qs_u32, out_4, 2),
    QS_PARAM(QsOwnerProbeParams, p, 3)
    QS_METAL_GRID2_ATTRS
) {
    const qs_u32 idx = QS_GRID2_X();
    if (idx >= p.count) return;
    const float a = qs_bits_to_f32(in_a[idx]);
    const float b = qs_bits_to_f32(in_b[idx]);
    const qs_u32 base = idx * 4u;
    out_4[base + 0u] = qs_f32_to_bits(qs_fmax_mlx_ge(a, b));
    out_4[base + 1u] = qs_f32_to_bits(qs_fmin_mlx_le(a, b));
    out_4[base + 2u] = qs_f32_to_bits(qs_fmax_mlx_gt(a, b));
    out_4[base + 3u] = qs_f32_to_bits(qs_fmin_mlx_lt(a, b));
}

QS_KERNEL qs_probe_simd32_minmax_mlx_f32(
    QS_BUF_IN(qs_u32, in_rows, 0),
    QS_BUF_OUT(qs_u32, out_2, 1),
    QS_PARAM(QsOwnerProbeParams, p, 2)
    QS_METAL_ATTRS
) {
    const qs_u32 row = QS_BLOCK_IDX_X();
    const qs_u32 lane = QS_THREAD_IDX_X();
    if (row >= p.count || lane >= 32u) return;
    const float v = qs_bits_to_f32(in_rows[row * 32u + lane]);
    const float mx = qs_simd32_max_mlx_f32(v);
    const float mn = qs_simd32_min_mlx_f32(v);
    if (lane == 0u) {
        out_2[row * 2u + 0u] = qs_f32_to_bits(mx);
        out_2[row * 2u + 1u] = qs_f32_to_bits(mn);
    }
}

QS_KERNEL qs_probe_fp8_e4m3_encode(
    QS_BUF_IN(qs_u32, in_bits, 0),
    QS_BUF_OUT(qs_u8, out_codes, 1),
    QS_PARAM(QsOwnerProbeParams, p, 2)
    QS_METAL_GRID2_ATTRS
) {
    const qs_u32 idx = QS_GRID2_X();
    if (idx >= p.count) return;
    out_codes[idx] = qs_fmt_f32_to_fp8_e4m3(qs_bits_to_f32(in_bits[idx]));
}

QS_KERNEL qs_probe_fp8_e5m2_decode(
    QS_BUF_IN(qs_u8, in_codes, 0),
    QS_BUF_OUT(qs_u32, out_f32_bits, 1),
    QS_PARAM(QsOwnerProbeParams, p, 2)
    QS_METAL_GRID2_ATTRS
) {
    const qs_u32 idx = QS_GRID2_X();
    if (idx >= p.count) return;
    out_f32_bits[idx] = qs_f32_to_bits(qs_fmt_fp8_e5m2_to_f32(in_codes[idx]));
}

QS_KERNEL qs_probe_e2m1_decode(
    QS_BUF_IN(qs_u8, in_codes, 0),
    QS_BUF_OUT(qs_u32, out_f32_bits, 1),
    QS_PARAM(QsOwnerProbeParams, p, 2)
    QS_METAL_GRID2_ATTRS
) {
    const qs_u32 idx = QS_GRID2_X();
    if (idx >= p.count) return;
    out_f32_bits[idx] = qs_f32_to_bits(qs_fmt_e2m1_to_f32(in_codes[idx]));
}

QS_KERNEL qs_probe_e2m1_encode(
    QS_BUF_IN(qs_u32, in_bits, 0),
    QS_BUF_OUT(qs_u8, out_codes, 1),
    QS_PARAM(QsOwnerProbeParams, p, 2)
    QS_METAL_GRID2_ATTRS
) {
    const qs_u32 idx = QS_GRID2_X();
    if (idx >= p.count) return;
    out_codes[idx] = qs_fmt_f32_to_e2m1(qs_bits_to_f32(in_bits[idx]));
}

QS_KERNEL qs_probe_e8m0_decode(
    QS_BUF_IN(qs_u8, in_codes, 0),
    QS_BUF_OUT(qs_u32, out_f32_bits, 1),
    QS_PARAM(QsOwnerProbeParams, p, 2)
    QS_METAL_GRID2_ATTRS
) {
    const qs_u32 idx = QS_GRID2_X();
    if (idx >= p.count) return;
    out_f32_bits[idx] = qs_f32_to_bits(qs_fmt_e8m0_to_f32(in_codes[idx]));
}

QS_KERNEL qs_probe_choose_e8m0(
    QS_BUF_IN(qs_u32, in_bits, 0),
    QS_BUF_OUT(qs_u8, out_e8m0, 1),
    QS_PARAM(QsOwnerProbeParams, p, 2)
    QS_METAL_GRID2_ATTRS
) {
    const qs_u32 idx = QS_GRID2_X();
    if (idx >= p.count) return;
    out_e8m0[idx] = qs_fmt_choose_e8m0(qs_bits_to_f32(in_bits[idx]));
}

QS_KERNEL qs_probe_mxfp4_scale_nib(
    QS_BUF_IN(qs_u16, in_pairs, 0),
    QS_BUF_OUT(qs_u32, out_f32_bits, 1),
    QS_PARAM(QsOwnerProbeParams, p, 2)
    QS_METAL_GRID2_ATTRS
) {
    const qs_u32 idx = QS_GRID2_X();
    if (idx >= p.count) return;
    const qs_u16 packed = in_pairs[idx];
    const qs_u8 nib = (qs_u8)(packed & 0x0Fu);
    const qs_u8 e8m0 = (qs_u8)(packed >> 8u);
    out_f32_bits[idx] = qs_f32_to_bits(qs_fmt_mxfp4_scale_nib_f32(nib, e8m0));
}

QS_KERNEL qs_probe_mxfp4_e8m0_sw_x4(
    QS_BUF_IN(qs_u8, in_codes, 0),
    QS_BUF_OUT(qs_u32, out_f32_bits, 1),
    QS_PARAM(QsOwnerProbeParams, p, 2)
    QS_METAL_GRID2_ATTRS
) {
    const qs_u32 idx = QS_GRID2_X();
    if (idx >= p.count) return;
    out_f32_bits[idx] = qs_f32_to_bits(qs_fmt_mxfp4_e8m0_to_sw_x4(in_codes[idx]));
}

QS_KERNEL qs_probe_f32_sort_key_mlx(
    QS_BUF_IN(qs_u32, in_bits, 0),
    QS_BUF_OUT(qs_u32, out_key, 1),
    QS_PARAM(QsOwnerProbeParams, p, 2)
    QS_METAL_GRID2_ATTRS
) {
    const qs_u32 idx = QS_GRID2_X();
    if (idx >= p.count) return;
    out_key[idx] = qs_f32_sort_key_mlx(qs_bits_to_f32(in_bits[idx]));
}

QS_KERNEL qs_probe_argmax_better_mlx(
    QS_BUF_IN(qs_u32, in_cand_v, 0),
    QS_BUF_IN(qs_u32, in_cand_i, 1),
    QS_BUF_IN(qs_u32, in_best_v, 2),
    QS_BUF_IN(qs_u32, in_best_i, 3),
    QS_BUF_OUT(qs_u8, out_better, 4),
    QS_PARAM(QsOwnerProbeParams, p, 5)
    QS_METAL_GRID2_ATTRS
) {
    const qs_u32 idx = QS_GRID2_X();
    if (idx >= p.count) return;
    const float cv = qs_bits_to_f32(in_cand_v[idx]);
    const float bv = qs_bits_to_f32(in_best_v[idx]);
    out_better[idx] = qs_argmax_better_mlx(cv, in_cand_i[idx], bv, in_best_i[idx]) ? 1u : 0u;
}
