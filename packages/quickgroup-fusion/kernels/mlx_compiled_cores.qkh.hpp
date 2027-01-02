// SPDX-License-Identifier: Apache-2.0
// Copyright © 2023-2024 Apple Inc.
// Adapts MLX v0.33.0 compiled Metal kernel grid schedules (MIT, see THIRD-PARTY-MLX.txt and packages/quickgroup-fusion/NOTICE).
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
        QS_METAL_GRID1_ATTRS
    ) {
        const qs_u32 idx = QS_GRID1_X();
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
// Host enforces `total_elems <= UINT32_MAX - 4` so `base + WPT` never wraps 32-bit unsigned arithmetic.
struct MlxElemContigWideCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_GRID1_ATTRS
    ) {
        typedef typename Binding::store_t Store;
        constexpr qs_u32 WPT = Store::WPT;
        const qs_u32 total = p.qs__op_total_elems;
        const qs_u32 base = QS_GRID1_X() * WPT;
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
        if (base + WPT > total) {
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
// (`NodeRole.index_map`) hooks. Fast path for collapsed `ndim <= 2 && wpt == 1` passes compile-time
// `row_len = 2u` so higher-dim loads/arithmetic fold away; `ndim > 3` uses a single-divide loop
// to keep register pressure low, and `wpt > 1` steps offsets incrementally along `dim0`.
struct MlxElemStridedCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_GRID3_ATTRS
    ) {
        const qs_u32 gx_raw = QS_GRID3_X();
        const qs_u32 gy = QS_GRID3_Y();
        const qs_u32 gz = QS_GRID3_Z();
        const qs_u32 wpt = p.qs__op_wpt;
        const qs_u32 dim0 = p.qs__op_dim0;
        const qs_u32 dim1 = p.qs__op_dim1;
        const qs_u32 ndim = p.qs__op_ndim;

        if (ndim <= 2u && wpt == 1u) {
            if (gx_raw >= dim0 || gy >= dim1) return;
            typename Binding::Coord idx_coord;
            idx_coord.row_idx = gx_raw;
            idx_coord.col_idx = gy;
            idx_coord.k_idx = 0u;
            idx_coord.batch_idx = 0u;
            idx_coord.group_idx = 0u;
            idx_coord.lane_idx = 0u;
            idx_coord.warp_idx = 0u;
            idx_coord.row_len = 2u;
            idx_coord.head_idx = 0u;
            const qs_i32 a_off = Binding::eval_src_index((qs_i32)0, b, p, idx_coord);
            const qs_i32 b_off = Binding::eval_dst_index((qs_i32)0, b, p, idx_coord);
            typename Binding::Coord op_coord;
            op_coord.row_idx = gy * dim0 + gx_raw;
            op_coord.col_idx = (qs_u32)a_off;
            op_coord.k_idx = (qs_u32)b_off;
            op_coord.batch_idx = 0u;
            op_coord.group_idx = 0u;
            op_coord.lane_idx = 0u;
            op_coord.warp_idx = 0u;
            op_coord.row_len = dim0;
            op_coord.head_idx = 0u;
            const auto v = Binding::eval_in(b, p, op_coord);
            (void)Binding::eval_store(v, b, p, op_coord);
            return;
        }

        const qs_u32 gx_base = gx_raw * wpt;
        if (gx_base >= dim0 || gy >= dim1 || gz >= p.qs__op_rest) return;

        typename Binding::Coord idx_coord;
        idx_coord.row_idx = gx_base;
        idx_coord.col_idx = gy;
        idx_coord.k_idx = 0u;
        idx_coord.batch_idx = 0u;
        idx_coord.group_idx = 0u;
        idx_coord.lane_idx = 0u;
        idx_coord.warp_idx = 0u;
        idx_coord.row_len = 4u;
        idx_coord.head_idx = 0u;

        qs_i32 a_base;
        qs_i32 b_base;
        if (ndim <= 2u) {
            idx_coord.row_len = 2u;
            a_base = Binding::eval_src_index((qs_i32)0, b, p, idx_coord);
            b_base = Binding::eval_dst_index((qs_i32)0, b, p, idx_coord);
        } else if (ndim == 3u) {
            idx_coord.k_idx = gz;
            idx_coord.row_len = 3u;
            a_base = Binding::eval_src_index((qs_i32)0, b, p, idx_coord);
            b_base = Binding::eval_dst_index((qs_i32)0, b, p, idx_coord);
        } else {
            const qs_u32 s2 = p.qs__op_s2;
            idx_coord.k_idx = gz % s2;
            qs_u32 rem = gz / s2;
            if (ndim == 4u) {
                idx_coord.batch_idx = rem;
                idx_coord.row_len = 4u;
                a_base = Binding::eval_src_index((qs_i32)0, b, p, idx_coord);
                b_base = Binding::eval_dst_index((qs_i32)0, b, p, idx_coord);
            } else {
                for (qs_u32 d = 3u; d < ndim; ++d) {
                    const qs_u32 dim_d = (d == 3u) ? p.qs__op_s3
                        : ((d == 4u) ? p.qs__op_s4 : ((d == 5u) ? p.qs__op_s5 : p.qs__op_s6));
                    const qs_u32 c_d = (d + 1u == ndim) ? rem : (rem % dim_d);
                    if (d + 1u < ndim) rem /= dim_d;
                    if (d == 3u) idx_coord.batch_idx = c_d;
                    else if (d == 4u) idx_coord.group_idx = c_d;
                    else if (d == 5u) idx_coord.lane_idx = c_d;
                    else if (d == 6u) idx_coord.warp_idx = c_d;
                    else idx_coord.head_idx = c_d;
                }
                idx_coord.row_len = ndim;
                a_base = Binding::eval_src_index((qs_i32)0, b, p, idx_coord);
                b_base = Binding::eval_dst_index((qs_i32)0, b, p, idx_coord);
            }
        }

        typename Binding::Coord step_coord;
        step_coord.row_idx = 1u;
        step_coord.col_idx = 0u;
        step_coord.k_idx = 0u;
        step_coord.batch_idx = 0u;
        step_coord.group_idx = 0u;
        step_coord.lane_idx = 0u;
        step_coord.warp_idx = 0u;
        step_coord.row_len = 1u;
        step_coord.head_idx = 0u;
        const qs_u32 a_step = (qs_u32)Binding::eval_src_index((qs_i32)0, b, p, step_coord);
        const qs_u32 b_step = (qs_u32)Binding::eval_dst_index((qs_i32)0, b, p, step_coord);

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
        qs_u32 a_cur = (qs_u32)a_base;
        qs_u32 b_cur = (qs_u32)b_base;
        for (qs_u32 i = 0u; i < count; ++i) {
            op_coord.row_idx = out_base + i;
            op_coord.col_idx = a_cur;
            op_coord.k_idx = b_cur;
            const auto v = Binding::eval_in(b, p, op_coord);
            (void)Binding::eval_store(v, b, p, op_coord);
            a_cur += a_step;
            b_cur += b_step;
        }
    }
};

} // namespace qs_cores

#endif // QS_MLX_COMPILED_CORES_QKH_HPP
