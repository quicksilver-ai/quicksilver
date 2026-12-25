// SPDX-License-Identifier: Apache-2.0
// Generated from packages/groups/attn/qs_attn_abi.zig (#519 D1). Do not edit by hand.
#ifndef QS_ATTN_ABI_H
#define QS_ATTN_ABI_H

struct QsAttnLaneMergeParams {
    qs_i32 gqa;
    qs_i32 ck;
    qs_i32 pt;
    qs_i32 w;
    qs_i32 ncb;
    qs_i32 ca;
    qs_i32 rpa;
    qs_i32 hkv;
};
QS_STATIC_ASSERT(sizeof(QsAttnLaneMergeParams) == 32, "");

struct QsAttnSplitMergeParams {
    qs_i32 hkv;
    qs_i32 m_pad;
    qs_i32 gqa;
    qs_i32 tq;
    qs_i32 nsplit;
    qs_i32 head_dim;
    qs_i32 _pad0;
    qs_i32 _pad1;
};
QS_STATIC_ASSERT(sizeof(QsAttnSplitMergeParams) == 32, "");

#endif
