// SPDX-License-Identifier: Apache-2.0
// Portable C++14 MapCore template for quickgroup-fusion (Metal MSL, CUDA/NVPTX, AMD HIP).
// Strictly C++14: zero runtime branches, zero function pointers, zero-overhead empty hooks.
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

namespace qs_cores {

struct MapCore {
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
        const float v = Binding::eval_in(b, p, coord);
        (void)Binding::eval_store(v, b, p, coord);
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void runPartitioned(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        qs_u32 local_tg,
        qs_u32 branch_tgs
        QS_METAL_ATTRS
    ) {
        const qs_u32 bdx = QS_BLOCK_DIM_X();
        const qs_u64 stride = (qs_u64)branch_tgs * (qs_u64)bdx;
        if (stride == 0ull) return;
        const qs_u64 total = (qs_u64)p.qs__op_total_elems;
        for (qs_u64 idx64 = (qs_u64)local_tg * (qs_u64)bdx + (qs_u64)QS_THREAD_IDX_X();
             idx64 < total;
             idx64 += stride)
        {
            const qs_u32 idx = (qs_u32)idx64;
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
            const float v = Binding::eval_in(b, p, coord);
            (void)Binding::eval_store(v, b, p, coord);
        }
    }
};

} // namespace qs_cores
