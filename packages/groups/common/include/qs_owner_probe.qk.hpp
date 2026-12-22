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

QS_KERNEL qs_probe_quant_i8_elem(
    QS_BUF_IN(qs_u32, in_bits, 0),
    QS_BUF_OUT(qs_i8, out_q, 1),
    QS_PARAM(QsOwnerProbeParams, p, 2)
    QS_METAL_GRID2_ATTRS
) {
    const qs_u32 idx = QS_GRID2_X();
    if (idx >= p.count) return;
    out_q[idx] = qs_fwht::quant_i8_elem(qs_bits_to_f32(in_bits[idx]));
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
