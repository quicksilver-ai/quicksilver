// SPDX-License-Identifier: Apache-2.0
// Negative C++14 compile fixture: defines `QsRmsScalePrologue::apply` using `type_pairs[0]`
// (`float -> float`) instead of the validator-matched 2nd pair (`qs_bf16 -> qs_bf16`).
// Compilation MUST fail via `CheckSig`'s `QS_STATIC_ASSERT`.
#define QS_HOST_ABI_CHECK 1
#include "qs_kernel.h"
#include "linear_rms_scale_metal.hpp"

struct QsRmsScalePrologue {
    static float apply(float x, const QsRmsScalePrologue_Ctx& ctx) {
        (void)ctx.row_idx;
        (void)ctx.k_idx;
        return x;
    }
};

static const bool kMustFail =
    qs_gen_linear_rms_scale_metal::QsRmsScalePrologue_CheckSig<QsRmsScalePrologue>::ok;
