// SPDX-License-Identifier: Apache-2.0
// Portable C++14 RopeCore template for quickgroup-fusion (Metal MSL, CUDA/NVPTX, AMD HIP).
// Exercises the optional `.epilogue` slot (including `.epilogue = null` empty-slot zero-overhead proof).
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

namespace qs_cores {

struct RopeCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_ATTRS
    ) {
        const qs_u32 idx = QS_BLOCK_IDX_X() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X();
        if (idx >= p.qs__op_total_elems) return;
        typename Binding::Coord coord;
        coord.row_idx = 0u;
        coord.col_idx = idx;
        coord.k_idx = 0u;
        coord.batch_idx = 0u;
        coord.group_idx = 0u;
        coord.lane_idx = QS_LANE_ID();
        coord.warp_idx = QS_WARP_ID();
        coord.row_len = p.qs__op_total_elems;
        coord.head_idx = 0u;
        const qs_bf16 x = b.qs__op_q_in[idx];
        const qs_bf16 y = Binding::eval_epilogue(x, b, p, coord);
        b.qs__op_q_out[idx] = y;
    }
};

} // namespace qs_cores
