// SPDX-License-Identifier: Apache-2.0
// Positive C++14 compile-time ABI & real-signature verification for EVERY (graph, backend)
// header emitted by `qs-fusion-gen` from `graphs.PHASE1_AOT_MATRIX`.
//
// Zero hand-defined scalar typedefs or helper macros: all base types come from `qs_kernel.h`.
// Zero hand-written `in_type`/`out_type` typedef traits: `CheckSig` validates the real
// C++14 `HookT::apply` signature against the validator-matched `TypePair`.
#define QS_HOST_ABI_CHECK 1
#include "qs_kernel.h"

#include "down_proj_hint8_residual_metal.hpp"
#include "down_proj_hint8_residual_cuda.hpp"
#include "down_proj_hint8_residual_hip.hpp"
#include "down_proj_hint8_residual_rdna4.hpp"
#include "map_hint8_to_bf16_metal.hpp"
#include "map_hint8_to_bf16_cuda.hpp"
#include "linear_rms_scale_metal.hpp"
#include "linear_rms_scale_cuda.hpp"
#include "linear_down_residual_metal.hpp"
#include "linear_down_residual_rdna4.hpp"
#include "rope_append_kv_metal.hpp"
#include "rope_append_kv_hip.hpp"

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

// Verify real-signature CheckSig across all 12 generated (graph, backend) headers.
static const bool kCheckDownMetal =
    qs_gen_down_proj_hint8_residual_metal::QsHint8Loader16x16_CheckSig<QsHint8Loader16x16>::ok &&
    qs_gen_down_proj_hint8_residual_metal::QsFwhtBlock16x16_CheckSig<QsFwhtBlock16x16>::ok &&
    qs_gen_down_proj_hint8_residual_metal::QsDequantF32_CheckSig<QsDequantF32>::ok &&
    qs_gen_down_proj_hint8_residual_metal::QsResidualAddEpilogue_CheckSig<QsResidualAddEpilogue>::ok;

static const bool kCheckDownCuda =
    qs_gen_down_proj_hint8_residual_cuda::QsHint8Loader16x16_CheckSig<QsHint8Loader16x16>::ok &&
    qs_gen_down_proj_hint8_residual_cuda::QsFwhtBlock16x16_CheckSig<QsFwhtBlock16x16>::ok &&
    qs_gen_down_proj_hint8_residual_cuda::QsDequantF32_CheckSig<QsDequantF32>::ok &&
    qs_gen_down_proj_hint8_residual_cuda::QsResidualAddEpilogue_CheckSig<QsResidualAddEpilogue>::ok;

static const bool kCheckDownHip =
    qs_gen_down_proj_hint8_residual_hip::QsHint8Loader16x16_CheckSig<QsHint8Loader16x16>::ok &&
    qs_gen_down_proj_hint8_residual_hip::QsDequantF32_CheckSig<QsDequantF32>::ok;

static const bool kCheckDownRdna4 =
    qs_gen_down_proj_hint8_residual_rdna4::QsHint8Loader16x16_CheckSig<QsHint8Loader16x16>::ok &&
    qs_gen_down_proj_hint8_residual_rdna4::QsDequantF32_CheckSig<QsDequantF32>::ok;

static const bool kCheckMap =
    qs_gen_map_hint8_to_bf16_metal::QsHint8Loader16x16_CheckSig<QsHint8Loader16x16>::ok &&
    qs_gen_map_hint8_to_bf16_metal::QsStoreBf16_CheckSig<QsStoreBf16>::ok &&
    qs_gen_map_hint8_to_bf16_cuda::QsStoreBf16_CheckSig<QsStoreBf16>::ok;

// M8 check on both Metal and CUDA headers for the 2nd TypePair (bf16 -> bf16).
static const bool kCheckRmsScale =
    qs_gen_linear_rms_scale_metal::QsRmsScalePrologue_CheckSig<QsRmsScalePrologue>::ok &&
    qs_gen_linear_rms_scale_metal::QsBf16WeightLoader_CheckSig<QsBf16WeightLoader>::ok &&
    qs_gen_linear_rms_scale_cuda::QsRmsScalePrologue_CheckSig<QsRmsScalePrologue>::ok &&
    qs_gen_linear_rms_scale_cuda::QsBf16WeightLoader_CheckSig<QsBf16WeightLoader>::ok;

static const bool kCheckDownRes =
    qs_gen_linear_down_residual_metal::QsBf16WeightLoader_CheckSig<QsBf16WeightLoader>::ok &&
    qs_gen_linear_down_residual_metal::QsResidualAddEpilogue_CheckSig<QsResidualAddEpilogue>::ok &&
    qs_gen_linear_down_residual_rdna4::QsResidualAddEpilogue_CheckSig<QsResidualAddEpilogue>::ok;

static const bool kCheckRope =
    qs_gen_rope_append_kv_metal::QsAppendKvEpilogue_CheckSig<QsAppendKvEpilogue>::ok &&
    qs_gen_rope_append_kv_hip::QsAppendKvEpilogue_CheckSig<QsAppendKvEpilogue>::ok;

// Verify generated _ARGS macros compile cleanly using qs_kernel.h macros.
static void check_down_metal_args(down_proj_hint8_residual_metal_ARGS) {
    (void)act_in;
    (void)out_buf;
    (void)w_packed;
    (void)hint_codebook;
    (void)w_scales;
    (void)residual_in;
    (void)params;
}

static void check_down_cuda_args(down_proj_hint8_residual_cuda_ARGS) {
    (void)act_in;
    (void)out_buf;
    (void)w_packed;
    (void)hint_codebook;
    (void)w_scales;
    (void)residual_in;
    (void)params;
}

static void check_rms_scale_args(linear_rms_scale_metal_ARGS) {
    (void)act_in;
    (void)out_buf;
    (void)inv_rms;
    (void)rms_weight;
    (void)weights_bf16;
    (void)params;
}

static void check_rope_metal_args(rope_append_kv_metal_ARGS) {
    (void)qk_in;
    (void)cos_sin_table;
    (void)kv_cache_dst;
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
    rp.slot_mapping_ptr = 0x1000ull;

    (void)check_down_metal_args;
    (void)check_down_cuda_args;
    (void)check_rms_scale_args;
    (void)check_rope_metal_args;

    const bool all_ok = kCheckDownMetal && kCheckDownCuda && kCheckDownHip &&
        kCheckDownRdna4 && kCheckMap && kCheckRmsScale && kCheckDownRes &&
        kCheckRope && rp.head_dim == 128u && rp.slot_mapping_ptr == 0x1000ull;
    return all_ok ? 0 : 1;
}
