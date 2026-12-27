// SPDX-License-Identifier: Apache-2.0
// Positive C++14 compile-time ABI and real-signature check across all matrix rows.
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>

#define QS_HOST_ABI_CHECK 1
#include "all_matrix_headers.hpp"

namespace qs_hooks {

struct Hint8Loader16x16 {
    static float apply(const Hint8Loader16x16__Ctx& ctx) {
        return (float)(ctx.col_idx + ctx.k_idx + ctx.lane_idx);
    }
};

struct FwhtBlock16x16 {
    static float apply(float x, const FwhtBlock16x16__Ctx& ctx) {
        return x + (float)ctx.lane_idx;
    }
};

struct DequantF32 {
    static float apply(float x, const DequantF32__Ctx& ctx) {
        return x + (float)(ctx.col_idx + ctx.k_idx + ctx.group_idx);
    }
};

struct Bf16WeightLoader {
    static float apply(const Bf16WeightLoader__Ctx& ctx) {
        return (float)(ctx.col_idx + ctx.k_idx);
    }
};

struct RmsScalePrologue {
    static qs_bf16 apply(qs_bf16 x, const RmsScalePrologue__Ctx& ctx) {
        (void)ctx.row_idx;
        (void)ctx.k_idx;
        return x;
    }
};

struct ResidualAddEpilogue {
    static qs_bf16 apply(float x, const ResidualAddEpilogue__Ctx& ctx) {
        (void)ctx.row_idx;
        (void)ctx.col_idx;
        return qs_f32_to_bf16_rne(x);
    }
};

struct StoreBf16 {
    static qs_bf16 apply(float x, const StoreBf16__Ctx& ctx) {
        (void)ctx.row_idx;
        (void)ctx.col_idx;
        return qs_f32_to_bf16_rne(x);
    }
};

struct AppendKvEpilogue {
    static qs_bf16 apply(qs_bf16 x, const AppendKvEpilogue__Ctx& ctx) {
        (void)ctx.row_idx;
        (void)ctx.col_idx;
        (void)ctx.batch_idx;
        (void)ctx.head_idx;
        return x;
    }
};

} // namespace qs_hooks

// Include the build-generated per-group umbrella headers derived from each group's `units.zig`
// `KERNEL_UNITS` (zero hand-copied lists): `CheckSig` and `VerifyHooks` verify the exact shipped
// definitions across every matrix row in this TU.
#include "elem_all_units.h"
#include "fusion_all_units.h"
#include "llm_all_units.h"
#include "nax_int8_all_units.h"
#include "nax_bf16_all_units.h"
#include "nax_all_units.h"
#include "ops_all_units.h"

static const bool kAllMatrixRowsOk = QS_FUSION_VERIFY_ALL_MATRIX_ROWS();

int main() {
    qs_gen__down_proj_hint8_residual__metal::Binding::act_t act_id;
    (void)act_id.is_identity;

    qs_gen__rope_append_kv__metal::Params rp;
    rp.qs__op_head_dim = 128u;
    rp.qs__op_seq_len = 64u;
    rp.qs__op_pos_offset = -4;

    return (kAllMatrixRowsOk && rp.qs__op_head_dim == 128u && rp.qs__op_pos_offset == -4) ? 0 : 1;
}
