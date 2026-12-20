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

// Include the real shipped portable C++14 cores and hooks (zero copies): `CheckSig` and
// `VerifyHooks` verify the exact shipped definitions across every matrix row in this TU.
#include "../kernels/map_core.qkh.hpp"
#include "../kernels/rope_core.qkh.hpp"
#include "../kernels/smoke_bf16_hooks.qkh.hpp"
#include "../../nax_int8/kernels/nax_int8_k_fold_hooks.qkh.hpp"
#include "../../nax_int8/kernels/nax_int8_hint_loaders.qkh.hpp"
#include "../../nax_int8/kernels/nax_int8_q80_loader.qkh.hpp"
#include "../../nax_int8/kernels/nax_int8_epilogues.qkh.hpp"
#include "../../nax_int8/kernels/nax_int8_matmul_core.qkh.hpp"
#include "../kernels/drf04_hooks.qkh.hpp"
#include "../kernels/fwht256_core.qkh.hpp"
#include "../kernels/row_quant_core.qkh.hpp"
#include "../kernels/head_norm_rope_core.qkh.hpp"
#include "../kernels/drf07_hooks.qkh.hpp"
#include "../kernels/pr2_kv_append_core.qkh.hpp"
#include "../kernels/pr2_hint4l_unpack_core.qkh.hpp"
#include "../kernels/pr2_block_quant_core.qkh.hpp"
#include "../kernels/pr2_sampling_cores.qkh.hpp"
#include "../kernels/pr3a_hint8_gemv_core.qkh.hpp"
#include "../kernels/pr3a_moe_stage1_core.qkh.hpp"
#include "../kernels/pr3a_hint4l_moe_core.qkh.hpp"
#include "../kernels/pr3b_moe_router_core.qkh.hpp"
#include "../kernels/pr3b_qsa_tail_commit_core.qkh.hpp"
#include "../kernels/x1_x5_extensions.qkh.hpp"
#include "../kernels/x8_x17_extensions.qkh.hpp"
#include "../../nax_bf16/kernels/nax_bf16_matmul_core.qkh.hpp"
#include "../../nax_bf16/kernels/nax_bf16_mlx_affine_loaders.qkh.hpp"
#include "../../nax_bf16/kernels/nax_bf16_epilogues.qkh.hpp"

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
