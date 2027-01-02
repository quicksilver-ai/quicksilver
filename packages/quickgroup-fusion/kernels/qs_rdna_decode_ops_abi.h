// SPDX-License-Identifier: Apache-2.0
// Generated from packages/quickgroup-fusion/qs_rdna_decode_ops_abi.zig (#519 D1). Do not edit by hand.
#ifndef QS_RDNA_DECODE_OPS_ABI_H
#define QS_RDNA_DECODE_OPS_ABI_H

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
QS_STATIC_ASSERT(sizeof(QsGdnNormGateQ8Params) == 32, "");

struct QsPleConvAddParams {
    qs_u32 B;
    qs_u32 channels;
    qs_u32 write_checkpoints;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsPleConvAddParams) == 16, "");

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
QS_STATIC_ASSERT(sizeof(QsHcCombNormQ8Params) == 32, "");

#endif
