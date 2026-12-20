// SPDX-License-Identifier: Apache-2.0
// Portable C++14 RowQuantCore and ATT-04 (qsaQuantPooledK, D=128 symmetric INT8 per-row quant) hooks.
// Output dtype split: RowQuantCore (out=f32) owns `scales: f32`; StoreQuantI8 (in=f32 -> out=i8) owns `q_out: i8`.
// Hooks are templated on narrowed `CtxT` (zero `#ifdef` guards); `Coord` filled by field name.
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

namespace qs_cores {

struct RowQuantCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_ATTRS
    ) {
        const qs_u32 sg_per_tg = QS_BLOCK_DIM_X() >> 5u;
#if defined(__METAL_VERSION__)
        const qs_u32 id = QS_BLOCK_IDX_X() * sg_per_tg + QS_HW_WARP_ID();
        if (id >= p.qs__op_num_rows) return;
        const qs_u32 lane = QS_HW_LANE_ID();
#else
        // Non-Metal backends (incl. Wave64 under QS_FAST_MATH) always use fixed 32-lane sub-groups.
        const qs_u32 sg_id = QS_SUBGROUP32_ID();
        const qs_u32 id = QS_BLOCK_IDX_X() * sg_per_tg + sg_id;
        if (id >= p.qs__op_num_rows) return;
        const qs_u32 lane = QS_SUBGROUP32_LANE();
#endif
        const qs_u32 col0 = lane << 2u;

        float v[4];
        float amax = 0.0f;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 e = 0u; e < 4u; ++e) {
            typename Binding::Coord coord;
            coord.row_idx = id;
            coord.col_idx = col0 + e;
            coord.k_idx = 0u;
            coord.batch_idx = 0u;
            coord.group_idx = 0u;
            coord.lane_idx = lane;
#if defined(__METAL_VERSION__)
            coord.warp_idx = QS_HW_WARP_ID();
#else
            coord.warp_idx = sg_id;
#endif
            coord.row_len = 128u;
            coord.head_idx = 0u;
            const float val = Binding::eval_in(b, p, coord);
            v[e] = val;
            amax = qs_fmax(amax, qs_fabs(val));
        }

#if defined(__METAL_VERSION__)
        amax = qs_simd_max_fast(amax);
#else
        amax = qs_simd32_max_precise(amax);
#endif
        const float sc = qs_fmax(amax, p.qs__op_eps) / 127.0f;

        if (Binding::store_t::kUseDivideOnly || p.qs__op_use_divide != 0u) {
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
            for (qs_u32 e = 0u; e < 4u; ++e) {
                typename Binding::Coord coord;
                coord.row_idx = id;
                coord.col_idx = col0 + e;
                coord.k_idx = 0u;
                coord.batch_idx = 0u;
                coord.group_idx = 0u;
                coord.lane_idx = lane;
#if defined(__METAL_VERSION__)
                coord.warp_idx = QS_HW_WARP_ID();
#else
                coord.warp_idx = sg_id;
#endif
                coord.row_len = 128u;
                coord.head_idx = 0u;
                (void)Binding::eval_store(v[e] / sc, b, p, coord);
            }
        } else {
            const float inv = 1.0f / sc;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
            for (qs_u32 e = 0u; e < 4u; ++e) {
                typename Binding::Coord coord;
                coord.row_idx = id;
                coord.col_idx = col0 + e;
                coord.k_idx = 0u;
                coord.batch_idx = 0u;
                coord.group_idx = 0u;
                coord.lane_idx = lane;
#if defined(__METAL_VERSION__)
                coord.warp_idx = QS_HW_WARP_ID();
#else
                coord.warp_idx = sg_id;
#endif
                coord.row_len = 128u;
                coord.head_idx = 0u;
                (void)Binding::eval_store(v[e] * inv, b, p, coord);
            }
        }

        if (lane == 0u) {
            b.qs__op_scales[id] = sc;
        }
    }
};

} // namespace qs_cores

namespace qs_hooks {

struct PooledKLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u64 off = (qs_u64)ctx.row_idx * 128ull + (qs_u64)ctx.col_idx;
        return qs_f32_from_bf16_hw(ctx.qs__op_x_in[off]);
    }
};

struct StoreQuantI8 {
    enum { kUseDivideOnly = 1 };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(float scaled, QS_CONST_REF(CtxT) ctx) {
        const qs_i8 qv = qs_round_rne_clamp_i8(scaled);
        const qs_u64 off = (qs_u64)ctx.row_idx * 128ull + (qs_u64)ctx.col_idx;
        ctx.qs__op_q_out[off] = qv;
        return qv;
    }
};

} // namespace qs_hooks
