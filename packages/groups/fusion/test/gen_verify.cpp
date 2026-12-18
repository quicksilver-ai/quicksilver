// SPDX-License-Identifier: Apache-2.0
// Positive C++14 compile-time ABI and real-signature check across all matrix rows.
#define QS_HOST_ABI_CHECK 1
#include "all_matrix_headers.hpp"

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

struct StoreBf16Elem {
    static qs_bf16 apply(float x, const StoreBf16Elem__Ctx& ctx) {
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

static const bool kAllMatrixRowsOk = QS_FUSION_VERIFY_ALL_MATRIX_ROWS();

int main() {
    qs_gen__down_proj_hint8_residual__metal::Binding::act_t act_id;
    (void)act_id.is_identity;

    qs_gen__rope_append_kv__metal::Params rp;
    rp.head_dim = 128u;
    rp.seq_len = 64u;
    rp.pos_offset = -4;
    rp.slot_mapping_ptr = 0x1000ull;

    return (kAllMatrixRowsOk && rp.head_dim == 128u && rp.pos_offset == -4 && rp.slot_mapping_ptr == 0x1000ull) ? 0 : 1;
}
