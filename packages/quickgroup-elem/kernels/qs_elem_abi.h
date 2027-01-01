// SPDX-License-Identifier: Apache-2.0
// Generated from packages/quickgroup-elem/qs_elem_abi.zig (#519 D1). Do not edit by hand.
#ifndef QS_ELEM_ABI_H
#define QS_ELEM_ABI_H

struct QsGatherMmParams {
    qs_u32 M;
    qs_u32 N;
    qs_u32 K;
    qs_u32 E;
    qs_u32 lhs_rows;
    qs_u32 has_lhs_idx;
    qs_u32 has_rhs_idx;
    qs_u32 transpose_w;
    qs_u32 group_size;
    qs_u32 bits;
    qs_u32 lhs_is_u32;
    qs_u32 rhs_is_u32;
};
QS_STATIC_ASSERT(sizeof(QsGatherMmParams) == 48, "");

#endif
