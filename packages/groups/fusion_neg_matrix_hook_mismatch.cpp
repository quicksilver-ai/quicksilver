// SPDX-License-Identifier: Apache-2.0
// Negative C++14 compile fixture: defines every hook cleanly EXCEPT `FwhtBlock16x16::apply`
// (wrong return/parameter type `qs_i32` instead of `float`), then instantiates
// `QS_FUSION_VERIFY_ALL_MATRIX_ROWS()`. Compilation must fail via `CheckSig`, proving the
// umbrella macro instantiates signature checks for every bound hook in every matrix row.
#define QS_HOST_ABI_CHECK 1
#include "all_matrix_headers.hpp"

namespace qs_hooks {
struct Hint8Loader16x16 {
    static float apply(const Hint8Loader16x16__Ctx& ctx) { return (float)ctx.col_idx; }
};
struct FwhtBlock16x16 {
    // Deliberately wrong signature: must be `float (float, const FwhtBlock16x16__Ctx&)`.
    static qs_i32 apply(qs_i32 x, const FwhtBlock16x16__Ctx& ctx) { return x + (qs_i32)ctx.lane_idx; }
};
struct DequantF32 {
    static float apply(float x, const DequantF32__Ctx& ctx) { return x + (float)ctx.group_idx; }
};
struct Bf16WeightLoader {
    static float apply(const Bf16WeightLoader__Ctx& ctx) { return (float)ctx.col_idx; }
};
struct RmsScalePrologue {
    static qs_bf16 apply(qs_bf16 x, const RmsScalePrologue__Ctx& ctx) { (void)ctx.row_idx; return x; }
};
struct ResidualAddEpilogue {
    static qs_bf16 apply(float x, const ResidualAddEpilogue__Ctx& ctx) { (void)ctx.row_idx; return qs_f32_to_bf16_rne(x); }
};
struct StoreBf16 {
    static qs_bf16 apply(float x, const StoreBf16__Ctx& ctx) { (void)ctx.row_idx; return qs_f32_to_bf16_rne(x); }
};
struct AppendKvEpilogue {
    static qs_bf16 apply(qs_bf16 x, const AppendKvEpilogue__Ctx& ctx) { (void)ctx.row_idx; return x; }
};
} // namespace qs_hooks

#include "fusion/kernels/smoke_bf16_hooks.qkh.hpp"
#include "nax_int8/kernels/nax_int8_k_fold_hooks.qkh.hpp"
#include "nax_int8/kernels/nax_int8_epilogues.qkh.hpp"
#include "nax_int8/kernels/nax_int8_matmul_core.qkh.hpp"
#include "fusion/kernels/drf04_hooks.qkh.hpp"
#include "fusion/kernels/fwht256_core.qkh.hpp"
#include "fusion/kernels/row_quant_core.qkh.hpp"
#include "fusion/kernels/head_norm_rope_core.qkh.hpp"
#include "fusion/kernels/drf07_hooks.qkh.hpp"

bool check_matrix_hooks() { return QS_FUSION_VERIFY_ALL_MATRIX_ROWS(); }
