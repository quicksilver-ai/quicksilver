// SPDX-License-Identifier: Apache-2.0
// Generated from packages/groups/formats/qs_formats_abi.zig (#519 D1). Do not edit by hand.
#ifndef QS_FORMATS_ABI_H
#define QS_FORMATS_ABI_H

struct QsFp8E5M2DecodeParams {
    qs_u32 num_elems;
    qs_u32 group_size;
};
QS_STATIC_ASSERT(sizeof(QsFp8E5M2DecodeParams) == 8, "");

struct QsGgufDecodeParams {
    qs_u32 num_elems;
};
QS_STATIC_ASSERT(sizeof(QsGgufDecodeParams) == 4, "");

struct QsQ8_1F32QuantParams {
    qs_u32 num_elems;
};
QS_STATIC_ASSERT(sizeof(QsQ8_1F32QuantParams) == 4, "");

#endif
