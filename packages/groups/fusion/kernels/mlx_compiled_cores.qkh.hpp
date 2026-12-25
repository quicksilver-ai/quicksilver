// SPDX-License-Identifier: Apache-2.0
// Composable MapCore schedules for `mlx_*` compiled elementwise fusions (`#1351`).
// Assembled after the flattened stock MLX operator prelude, `qs_kernel.h`, and the generated ABI header.

#ifndef QS_MLX_COMPILED_CORES_QKH_HPP
#define QS_MLX_COMPILED_CORES_QKH_HPP

namespace qs_cores {

// 1-element-per-thread contiguous 1D schedule (matches MLX `unary_v<..., 1>` and `compiled_gdn_g`).
struct MlxElemContigCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_ATTRS
    ) {
        const qs_u32 idx = QS_BLOCK_IDX_X() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X();
        if (idx >= p.qs__op_total_elems) return;
        typename Binding::Coord coord;
        coord.row_idx = idx;
        coord.col_idx = idx;
        coord.k_idx = idx;
        coord.batch_idx = 0u;
        coord.group_idx = 0u;
        coord.lane_idx = 0u;
        coord.warp_idx = 0u;
        coord.row_len = p.qs__op_total_elems;
        coord.head_idx = 0u;
        const auto v = Binding::eval_in(b, p, coord);
        (void)Binding::eval_store(v, b, p, coord);
    }
};

// Multi-element-per-thread contiguous 1D schedule (matches MLX `unary_v<..., WorkPerThread<T>::n>`
// and `binary_vv<..., WorkPerThread<T>::n>`: WPT = 4 for bf16/f16, WPT = 2 for f32).
struct MlxElemContigWideCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_ATTRS
    ) {
        typedef typename Binding::store_t Store;
        constexpr qs_u32 WPT = Store::WPT;
        const qs_u32 tid = QS_BLOCK_IDX_X() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X();
        const qs_u32 total = p.qs__op_total_elems;
        const qs_u64 base64 = (qs_u64)tid * (qs_u64)WPT;
        if (base64 >= (qs_u64)total) return;
        const qs_u32 base = (qs_u32)base64;
        typename Binding::Coord coord;
        coord.row_idx = 0u;
        coord.col_idx = 0u;
        coord.k_idx = 0u;
        coord.batch_idx = 0u;
        coord.group_idx = 0u;
        coord.lane_idx = 0u;
        coord.warp_idx = 0u;
        coord.row_len = total;
        coord.head_idx = 0u;
        if ((qs_u64)(total - base) < (qs_u64)WPT) {
            for (qs_u32 i = 0u; base + i < total; ++i) {
                const qs_u32 idx = base + i;
                coord.row_idx = idx;
                coord.col_idx = idx;
                coord.k_idx = idx;
                const auto v = Binding::eval_in(b, p, coord);
                (void)Binding::eval_store(v, b, p, coord);
            }
        } else {
            for (qs_u32 i = 0u; i < WPT; ++i) {
                const qs_u32 idx = base + i;
                coord.row_idx = idx;
                coord.col_idx = idx;
                coord.k_idx = idx;
                const auto v = Binding::eval_in(b, p, coord);
                (void)Binding::eval_store(v, b, p, coord);
            }
        }
    }
};

} // namespace qs_cores

#endif // QS_MLX_COMPILED_CORES_QKH_HPP
