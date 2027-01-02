// SPDX-License-Identifier: Apache-2.0
// Generated from packages/quickgroup-common/qs_smoke_abi.zig (#519 D1). Do not edit by hand.
#ifndef QS_SMOKE_ABI_H
#define QS_SMOKE_ABI_H

struct QsSmokeParams {
    qs_u32 rows;
    qs_u32 width;
    float scale;
    qs_u32 pad;
};
QS_STATIC_ASSERT(sizeof(QsSmokeParams) == 16, "");

struct QsOwnerProbeParams {
    qs_u32 count;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsOwnerProbeParams) == 8, "");

#endif
