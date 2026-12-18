// SPDX-License-Identifier: Apache-2.0
// Portable C++14 smoke loader/prologue/store hooks for quickgroup-fusion (PR 1a).
#pragma once
#include "qs_kernel.h"

namespace qs_hooks {

#ifdef QS_NODE_CTX__Bf16ElemLoader__DEFINED
struct Bf16ElemLoader {
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(Bf16ElemLoader__Ctx) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_x_in[ctx.col_idx]);
    }
};
#endif

#ifdef QS_NODE_CTX__ScaleF32Hook__DEFINED
struct ScaleF32Hook {
    static QS_DEVICE QS_FORCEINLINE float apply(float x, QS_CONST_REF(ScaleF32Hook__Ctx) ctx) {
        return x * ctx.qs__op_scale;
    }
};
#endif

#ifdef QS_NODE_CTX__StoreBf16Elem__DEFINED
struct StoreBf16Elem {
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float x, QS_CONST_REF(StoreBf16Elem__Ctx) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(x);
        ctx.qs__op_out_buf[ctx.col_idx] = out;
        return out;
    }
};
#endif

} // namespace qs_hooks
