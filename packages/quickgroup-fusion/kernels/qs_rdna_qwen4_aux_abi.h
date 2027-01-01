// SPDX-License-Identifier: Apache-2.0
// Generated from packages/quickgroup-fusion/qs_rdna_qwen4_aux_abi.zig (#519 D1). Do not edit by hand.
#ifndef QS_RDNA_QWEN4_AUX_ABI_H
#define QS_RDNA_QWEN4_AUX_ABI_H

struct QsInitHcParams {
    qs_u32 B;
    qs_u32 dim;
    qs_u32 _pad0;
    qs_u32 _pad1;
};
QS_STATIC_ASSERT(sizeof(QsInitHcParams) == 16, "");

struct QsHcNormQ8Params {
    qs_u32 B;
    qs_u32 dim;
    qs_u32 write_q8;
    float eps;
};
QS_STATIC_ASSERT(sizeof(QsHcNormQ8Params) == 16, "");

struct QsHcPreMixQ8Params {
    qs_u32 B;
    qs_u32 dim;
    qs_u32 _pad0;
    qs_u32 _pad1;
};
QS_STATIC_ASSERT(sizeof(QsHcPreMixQ8Params) == 16, "");

struct QsScaleSiluQ8Params {
    qs_u32 B;
    qs_u32 in_stride_elems;
    qs_u32 n_elems;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsScaleSiluQ8Params) == 16, "");

struct QsConv4SiluParams {
    qs_u32 B;
    qs_u32 channels;
    qs_u32 write_checkpoints;
    qs_u32 in_row_stride;
    qs_u32 out_row_stride;
    qs_u32 _pad0;
    qs_u32 _pad1;
    qs_u32 _pad2;
};
QS_STATIC_ASSERT(sizeof(QsConv4SiluParams) == 32, "");

struct QsPleGateParams {
    qs_u32 B;
    qs_u32 dim;
    qs_u32 _pad0;
    qs_u32 _pad1;
};
QS_STATIC_ASSERT(sizeof(QsPleGateParams) == 16, "");

struct QsQsaQkRopeParams {
    qs_u32 B;
    qs_u32 pos0;
    float rope_theta;
    float eps;
};
QS_STATIC_ASSERT(sizeof(QsQsaQkRopeParams) == 16, "");

struct QsQsaIprepParams {
    qs_u32 B;
    qs_u32 pos0;
    float rope_theta;
    float eps;
};
QS_STATIC_ASSERT(sizeof(QsQsaIprepParams) == 16, "");

struct QsQsaPoolF16Params {
    qs_u32 first_block;
    qs_u32 n_blocks;
    float rope_theta;
    float eps;
};
QS_STATIC_ASSERT(sizeof(QsQsaPoolF16Params) == 16, "");

struct QsMoeRouterParams {
    qs_u32 B;
    qs_u32 _pad0;
    qs_u32 _pad1;
    qs_u32 _pad2;
};
QS_STATIC_ASSERT(sizeof(QsMoeRouterParams) == 16, "");

struct QsSwigluQ8Params {
    qs_u32 n_elems;
    qs_u32 write_q8;
    qs_u32 _pad0;
    qs_u32 _pad1;
};
QS_STATIC_ASSERT(sizeof(QsSwigluQ8Params) == 16, "");

struct QsRowDotParams {
    qs_u32 B;
    qs_u32 K;
    qs_u32 out_stride_elems;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsRowDotParams) == 16, "");

struct QsGemvBf16Params {
    qs_u32 B;
    qs_u32 M;
    qs_u32 K;
    qs_u32 y_stride_elems;
    qs_u32 x_stride_elems;
    qs_u32 _pad0;
    qs_u32 _pad1;
    qs_u32 _pad2;
};
QS_STATIC_ASSERT(sizeof(QsGemvBf16Params) == 32, "");

struct QsRmsNormQ8Params {
    qs_u32 B;
    qs_u32 dim;
    qs_u32 write_q8;
    float eps;
};
QS_STATIC_ASSERT(sizeof(QsRmsNormQ8Params) == 16, "");

struct QsDfQkNormRopeParams {
    qs_u32 B;
    qs_u32 pos0;
    qs_u32 mode;
    float rope_theta;
    float eps;
    qs_u32 _pad0;
    qs_u32 _pad1;
    qs_u32 _pad2;
};
QS_STATIC_ASSERT(sizeof(QsDfQkNormRopeParams) == 32, "");

struct QsCopyStridedParams {
    qs_u32 B;
    qs_u32 cols;
    qs_u32 src_stride;
    qs_u32 dst_stride;
};
QS_STATIC_ASSERT(sizeof(QsCopyStridedParams) == 16, "");

#endif
