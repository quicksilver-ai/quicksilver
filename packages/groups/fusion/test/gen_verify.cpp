// SPDX-License-Identifier: Apache-2.0
// Positive C++14 compile-time ABI & real-signature verification for EVERY (graph, backend)
// row emitted by `qs-fusion-gen --all` from `graphs.PHASE1_AOT_MATRIX`.
//
// Zero hand-defined scalar typedefs or helper macros: all base types come from `qs_kernel.h`.
// Zero hand-maintained header list: `all_matrix_headers.hpp` is generated directly from
// `graphs.PHASE1_AOT_MATRIX` and `QS_FUSION_VERIFY_ALL_MATRIX_HOOKS()` instantiates
// `CheckSig` on the real `HookT::apply` signature for EVERY bound hook in EVERY matrix row.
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

// M8: `node_rms_scale_prologue` has TypePairs[0]=(f32->f32) and TypePairs[1]=(bf16->bf16).
// `linear_rms_scale`'s `.act` slot matches index 1 (bf16->bf16); this signature fails to
// compile if codegen regresses to TypePairs[0].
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

// Instantiate CheckSig for EVERY bound hook in EVERY matrix row (zero skipped nodes).
static const bool kAllMatrixHooksOk = QS_FUSION_VERIFY_ALL_MATRIX_HOOKS();

// Exact C++14 scalar field type checks across all 4 scalar kinds (u32, i32, f32, u64).
QS_STATIC_ASSERT((qs_is_same<decltype(qs_gen_down_proj_hint8_residual_metal::Params::m_dim), qs_u32>::value), "m_dim must be qs_u32");
QS_STATIC_ASSERT((qs_is_same<decltype(qs_gen_down_proj_hint8_residual_metal::Params::residual_alpha), float>::value), "residual_alpha must be float");
QS_STATIC_ASSERT((qs_is_same<decltype(qs_gen_rope_append_kv_metal::Params::pos_offset), qs_i32>::value), "pos_offset must be qs_i32");
QS_STATIC_ASSERT((qs_is_same<decltype(qs_gen_rope_append_kv_metal::Params::slot_mapping_ptr), qs_u64>::value), "slot_mapping_ptr must be qs_u64");

// Exact dense binding slot checks (0..N-1 for buffers, N for Params).
QS_STATIC_ASSERT(qs_gen_down_proj_hint8_residual_metal::BindingSlots::slot_act_in == 0u, "act_in slot 0");
QS_STATIC_ASSERT(qs_gen_down_proj_hint8_residual_metal::BindingSlots::slot_out_buf == 1u, "out_buf slot 1");
QS_STATIC_ASSERT(qs_gen_down_proj_hint8_residual_metal::BindingSlots::slot_params == 6u, "params slot 6");
QS_STATIC_ASSERT(qs_gen_rope_append_kv_metal::BindingSlots::slot_qk_in == 0u, "qk_in slot 0");
QS_STATIC_ASSERT(qs_gen_rope_append_kv_metal::BindingSlots::slot_kv_cache_dst == 2u, "kv_cache_dst slot 2");
QS_STATIC_ASSERT(qs_gen_rope_append_kv_metal::BindingSlots::slot_params == 3u, "rope params slot 3");

// Verify generated _ARGS macros compile cleanly, enforce const vs mutable buffers, and allow writes to QS_BUF_OUT.
static void check_down_metal_args(down_proj_hint8_residual_metal_ARGS) {
    QS_STATIC_ASSERT((qs_is_same<decltype(act_in), const qs_bf16*>::value), "act_in must be const");
    QS_STATIC_ASSERT((qs_is_same<decltype(out_buf), qs_bf16*>::value), "out_buf must be writable");
    QS_STATIC_ASSERT((qs_is_same<decltype(w_packed), const qs_i8*>::value), "w_packed must be const");
    QS_STATIC_ASSERT((qs_is_same<decltype(hint_codebook), const float*>::value), "hint_codebook must be const");
    out_buf[0] = act_in[0];
    (void)w_packed;
    (void)hint_codebook;
    (void)w_scales;
    (void)residual_in;
    (void)params;
}

static void check_down_cuda_args(down_proj_hint8_residual_cuda_ARGS) {
    QS_STATIC_ASSERT((qs_is_same<decltype(out_buf), qs_bf16*>::value), "cuda out_buf must be writable");
    out_buf[0] = act_in[0];
    (void)w_packed;
    (void)hint_codebook;
    (void)w_scales;
    (void)residual_in;
    (void)params;
}

static void check_rms_scale_args(linear_rms_scale_metal_ARGS) {
    QS_STATIC_ASSERT((qs_is_same<decltype(out_buf), qs_bf16*>::value), "rms out_buf must be writable");
    out_buf[0] = act_in[0];
    (void)inv_rms;
    (void)rms_weight;
    (void)weights_bf16;
    (void)params;
}

static void check_rope_metal_args(rope_append_kv_metal_ARGS) {
    QS_STATIC_ASSERT((qs_is_same<decltype(qk_in), const qs_bf16*>::value), "qk_in must be const");
    QS_STATIC_ASSERT((qs_is_same<decltype(kv_cache_dst), qs_bf16*>::value), "kv_cache_dst must be writable");
    kv_cache_dst[0] = qk_in[0];
    (void)cos_sin_table;
    (void)params;
}

int main() {
    qs_gen_down_proj_hint8_residual_metal::Binding::act_t act_id;
    qs_gen_linear_rms_scale_metal::Binding::store_t store_id;
    (void)act_id.is_identity;
    (void)store_id.is_identity;

    qs_gen_rope_append_kv_metal::Params rp;
    rp.head_dim = 128u;
    rp.seq_len = 64u;
    rp.pos_offset = -4;
    rp.slot_mapping_ptr = 0x1000ull;

    (void)check_down_metal_args;
    (void)check_down_cuda_args;
    (void)check_rms_scale_args;
    (void)check_rope_metal_args;

    return (kAllMatrixHooksOk && rp.head_dim == 128u && rp.pos_offset == -4 && rp.slot_mapping_ptr == 0x1000ull) ? 0 : 1;
}
