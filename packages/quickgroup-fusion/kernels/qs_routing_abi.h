// SPDX-License-Identifier: Apache-2.0
// Generated from packages/quickgroup-fusion/qs_routing_abi.zig (#519 D1). Do not edit by hand.
#ifndef QS_ROUTING_ABI_H
#define QS_ROUTING_ABI_H

struct QsMoeGroupParams {
    qs_u32 C;
    qs_u32 K;
    qs_u32 E;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsMoeGroupParams) == 16, "");

struct QsMoeDedupParams {
    qs_u32 B;
    qs_u32 K;
    qs_u32 out_cap;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsMoeDedupParams) == 16, "");

struct QsHeadPickTopHParams {
    qs_u32 B;
    qs_u32 n_chunks;
    qs_u32 H;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsHeadPickTopHParams) == 16, "");

struct QsHeadPickTop4x64Params {
    qs_u32 B;
    qs_u32 n_chunks;
};
QS_STATIC_ASSERT(sizeof(QsHeadPickTop4x64Params) == 8, "");

struct QsEmbedQ5kIdxParams {
    qs_u32 vocab;
    qs_u32 dim;
};
QS_STATIC_ASSERT(sizeof(QsEmbedQ5kIdxParams) == 8, "");

#endif
