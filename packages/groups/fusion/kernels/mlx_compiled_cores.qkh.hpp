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
        QS_METAL_GRID3_ATTRS
    ) {
        const qs_u32 idx = QS_GRID3_X();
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
        QS_METAL_GRID3_ATTRS
    ) {
        typedef typename Binding::store_t Store;
        constexpr qs_u32 WPT = Store::WPT;
        const qs_u32 tid = QS_GRID3_X();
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

// General 1D..8D strided and broadcast 3D-grid schedule using composable `src_index` / `dst_index`
// (`NodeRole.index_map`) hooks. Zero divisions for collapsed ndim <= 3; decomposes `gz` once per
// thread for ndim in 4..8 and amortizes across `wpt` elements along the innermost axis `dim0`.
struct MlxElemStridedCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_GRID3_ATTRS
    ) {
        const qs_u32 wpt = p.qs__op_wpt;
        const qs_u32 dim0 = p.qs__op_dim0;
        const qs_u32 dim1 = p.qs__op_dim1;
        const qs_u64 gx64 = (qs_u64)QS_GRID3_X() * (qs_u64)wpt;
        const qs_u32 gy = QS_GRID3_Y();
        const qs_u32 gz = QS_GRID3_Z();
        if (gx64 >= (qs_u64)dim0 || gy >= dim1 || gz >= p.qs__op_rest) return;
        const qs_u32 gx_base = (qs_u32)gx64;
        const qs_u32 ndim = p.qs__op_ndim;

        typename Binding::Coord idx_coord;
        idx_coord.row_idx = gx_base;
        idx_coord.col_idx = gy;
        idx_coord.row_len = ndim;
        if (ndim <= 3u) {
            idx_coord.k_idx = gz;
            idx_coord.batch_idx = 0u;
            idx_coord.group_idx = 0u;
            idx_coord.lane_idx = 0u;
            idx_coord.warp_idx = 0u;
            idx_coord.head_idx = 0u;
        } else {
            qs_u32 rem = gz;
            idx_coord.k_idx = rem % p.qs__op_s2;
            rem /= p.qs__op_s2;
            idx_coord.batch_idx = rem % p.qs__op_s3;
            rem /= p.qs__op_s3;
            idx_coord.group_idx = (ndim > 4u) ? (rem % p.qs__op_s4) : 0u;
            if (ndim > 4u) rem /= p.qs__op_s4;
            idx_coord.lane_idx = (ndim > 5u) ? (rem % p.qs__op_s5) : 0u;
            if (ndim > 5u) rem /= p.qs__op_s5;
            idx_coord.warp_idx = (ndim > 6u) ? (rem % p.qs__op_s6) : 0u;
            if (ndim > 6u) rem /= p.qs__op_s6;
            idx_coord.head_idx = (ndim > 7u) ? rem : 0u;
        }

        const qs_u32 out_base = (gz * dim1 + gy) * dim0 + gx_base;
        typename Binding::Coord op_coord;
        op_coord.batch_idx = 0u;
        op_coord.group_idx = 0u;
        op_coord.lane_idx = 0u;
        op_coord.warp_idx = 0u;
        op_coord.row_len = dim0;
        op_coord.head_idx = 0u;

        const qs_u32 rem_x = dim0 - gx_base;
        const qs_u32 count = (rem_x < wpt) ? rem_x : wpt;
        for (qs_u32 i = 0u; i < count; ++i) {
            idx_coord.row_idx = gx_base + i;
            const qs_i32 a_off = Binding::eval_src_index((qs_i32)0, b, p, idx_coord);
            const qs_i32 b_off = Binding::eval_dst_index((qs_i32)0, b, p, idx_coord);
            op_coord.row_idx = out_base + i;
            op_coord.col_idx = (qs_u32)a_off;
            op_coord.k_idx = (qs_u32)b_off;
            const auto v = Binding::eval_in(b, p, op_coord);
            (void)Binding::eval_store(v, b, p, op_coord);
        }
    }
};

} // namespace qs_cores

#endif // QS_MLX_COMPILED_CORES_QKH_HPP
