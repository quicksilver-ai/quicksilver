// SPDX-License-Identifier: Apache-2.0
// Negative C++14 compile fixture: defines every hook cleanly EXCEPT `QsFwhtBlock16x16::apply`
// (wrong return/parameter type `qs_i32` instead of `float`), then instantiates
// `QS_FUSION_VERIFY_ALL_MATRIX_ROWS()`. Compilation must fail via `CheckSig`, proving the
// umbrella macro instantiates signature checks for every bound hook in every matrix row.
#define QS_HOST_ABI_CHECK 1
#include "all_matrix_headers.hpp"

struct QsHint8Loader16x16 {
    static float apply(const QsHint8Loader16x16_Ctx& ctx) { return (float)ctx.col_idx; }
};
struct QsFwhtBlock16x16 {
    // Deliberately wrong signature: must be `float (float, const QsFwhtBlock16x16_Ctx&)`.
    static qs_i32 apply(qs_i32 x, const QsFwhtBlock16x16_Ctx& ctx) { return x + (qs_i32)ctx.lane_idx; }
};
struct QsDequantF32 {
    static float apply(float x, const QsDequantF32_Ctx& ctx) { return x + (float)ctx.group_idx; }
};
struct QsBf16WeightLoader {
    static float apply(const QsBf16WeightLoader_Ctx& ctx) { return (float)ctx.col_idx; }
};
struct QsRmsScalePrologue {
    static qs_bf16 apply(qs_bf16 x, const QsRmsScalePrologue_Ctx& ctx) { (void)ctx.row_idx; return x; }
};
struct QsResidualAddEpilogue {
    static qs_bf16 apply(float x, const QsResidualAddEpilogue_Ctx& ctx) { (void)ctx.row_idx; return qs_f32_to_bf16_rne(x); }
};
struct QsStoreBf16Elem {
    static qs_bf16 apply(float x, const QsStoreBf16Elem_Ctx& ctx) { (void)ctx.row_idx; return qs_f32_to_bf16_rne(x); }
};
struct QsStoreBf16 {
    static qs_bf16 apply(float x, const QsStoreBf16_Ctx& ctx) { (void)ctx.row_idx; return qs_f32_to_bf16_rne(x); }
};
struct QsAppendKvEpilogue {
    static qs_bf16 apply(qs_bf16 x, const QsAppendKvEpilogue_Ctx& ctx) { (void)ctx.row_idx; return x; }
};

static const bool kMustFail = QS_FUSION_VERIFY_ALL_MATRIX_ROWS();
