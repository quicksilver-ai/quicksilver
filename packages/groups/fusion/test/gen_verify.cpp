// SPDX-License-Identifier: Apache-2.0
// Positive C++14 compile-time ABI & real-signature verification for every (graph, backend)
// row emitted by `qs-fusion-gen --all` from `graphs.PHASE1_AOT_MATRIX`.
//
// Zero hand-defined scalar typedefs or helper macros: all base types come from `qs_kernel.h`.
// Zero hand-written per-row checks: `all_matrix_headers.hpp` and `QS_FUSION_VERIFY_ALL_MATRIX_ROWS()`
// are generated directly via `tree.walk` and verify every row's `Params` layout, scalar types,
// const vs writable buffers, dense binding indices, and real `HookT::apply` signatures.
#define QS_HOST_ABI_CHECK 1
#include "all_matrix_headers.hpp"

// Hook definitions with real C++14 `apply` signatures (zero typedef traits).
struct QsHint8Loader16x16 {
    static float apply(const QsHint8Loader16x16_Ctx& ctx) {
        return (float)(ctx.col_idx + ctx.k_idx + ctx.lane_idx);
    }
};

struct QsFwhtBlock16x16 {
    static float apply(float x, const QsFwhtBlock16x16_Ctx& ctx) {
        return x + (float)ctx.lane_idx;
    }
};

struct QsDequantF32 {
    static float apply(float x, const QsDequantF32_Ctx& ctx) {
        return x + (float)(ctx.col_idx + ctx.k_idx + ctx.group_idx);
    }
};

struct QsBf16WeightLoader {
    static float apply(const QsBf16WeightLoader_Ctx& ctx) {
        return (float)(ctx.col_idx + ctx.k_idx);
    }
};

// Multi-TypePair node: `node_rms_scale_prologue` lists (f32->f32) at index 0 and (bf16->bf16) at index 1.
// `linear_rms_scale`'s `.act` slot matches index 1 (bf16->bf16); this signature fails to compile if
// codegen regresses to `type_pairs[0]`.
struct QsRmsScalePrologue {
    static qs_bf16 apply(qs_bf16 x, const QsRmsScalePrologue_Ctx& ctx) {
        (void)ctx.row_idx;
        (void)ctx.k_idx;
        return x;
    }
};

struct QsResidualAddEpilogue {
    static qs_bf16 apply(float x, const QsResidualAddEpilogue_Ctx& ctx) {
        (void)ctx.row_idx;
        (void)ctx.col_idx;
        return qs_f32_to_bf16_rne(x);
    }
};

struct QsStoreBf16Elem {
    static qs_bf16 apply(float x, const QsStoreBf16Elem_Ctx& ctx) {
        (void)ctx.row_idx;
        (void)ctx.col_idx;
        return qs_f32_to_bf16_rne(x);
    }
};

struct QsStoreBf16 {
    static qs_bf16 apply(float x, const QsStoreBf16_Ctx& ctx) {
        (void)ctx.row_idx;
        (void)ctx.col_idx;
        return qs_f32_to_bf16_rne(x);
    }
};

struct QsAppendKvEpilogue {
    static qs_bf16 apply(qs_bf16 x, const QsAppendKvEpilogue_Ctx& ctx) {
        (void)ctx.row_idx;
        (void)ctx.col_idx;
        (void)ctx.batch_idx;
        (void)ctx.head_idx;
        return x;
    }
};

// Instantiate CheckSig and generated per-row ABI/const/writable/dense-slot/scalar verifiers
// for EVERY row in graphs.PHASE1_AOT_MATRIX (zero skipped rows or hooks).
static const bool kAllMatrixRowsOk = QS_FUSION_VERIFY_ALL_MATRIX_ROWS();

int main() {
    qs_gen_down_proj_hint8_residual_metal::Binding::act_t act_id;
    (void)act_id.is_identity;

    qs_gen_rope_append_kv_metal::Params rp;
    rp.head_dim = 128u;
    rp.seq_len = 64u;
    rp.pos_offset = -4;
    rp.slot_mapping_ptr = 0x1000ull;

    return (kAllMatrixRowsOk && rp.head_dim == 128u && rp.pos_offset == -4 && rp.slot_mapping_ptr == 0x1000ull) ? 0 : 1;
}
