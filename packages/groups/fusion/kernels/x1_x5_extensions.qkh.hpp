// SPDX-License-Identifier: Apache-2.0
// Portable C++14 Class-B Fusion Extensions X2-X5 (Metal MSL, CUDA/NVPTX, AMD HIP, Host).
// - X2: RowPrepassMapCore + RmsWeightScalePrepass (O(row_len) 256-thread warp-tree RMSNorm prepass)
// - X3: Bf16TeeStore (multi-output tee store) + Horizontal sibling dispatch
// - X4: IndexedGatherBf16 + IndexedScatterBf16 (bounds-checked index-list gather/scatter)
// - X5: GroupedReduceMapCore + GroupedBf16RouteLoader + GroupedWeightedCombineBf16 (production FMA route combine)
// Note: X1 (`Block256MapCore`, `Fwht256BlockEncoder`, `SplitmixBlockSignHook`, `QuantI8Block256Store`)
// shares the single-owner FWHT-256 + SplitMix64 helpers in `fwht256_core.qkh.hpp`.
// All new cores in this header use minimal Metal system attributes (`QS_METAL_MIN_ATTRS`).
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

namespace qs_hooks {

// ── X2: Row-prepass weight-scaled RMSNorm element hook (paired with O(row_len) RowPrepassMapCore) ──

struct RmsRowElemLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_row_x[(qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx]);
    }
};

struct RmsWeightScalePrepass {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float x_normed, QS_CONST_REF(CtxT) ctx) {
        return x_normed * qs_bf16_to_f32(ctx.qs__op_rms_weight[ctx.col_idx]);
    }
};

struct RmsRowStoreBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_out_buf[(qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx] = out;
        return out;
    }
};

// ── X3: Multi-output TeeStore (writes one computed value to two output buffers) ──

struct Bf16TeeStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_out_primary[ctx.col_idx] = out;
        ctx.qs__op_out_secondary[ctx.col_idx] = out;
        return out;
    }
};

// ── X4: Bounds-checked indexed gather loader & indexed scatter epilogue ──
// Out-of-range contract (zero silent aliasing of index 0):
//   - Gather: `raw_idx < 0 || raw_idx >= src_table_len` returns `0.0f`.
//   - Scatter: `raw_idx < 0 || raw_idx >= dst_table_len` skips the store (no-op).
//   - Non-atomic scatter requires injective live indices (duplicate live writers use X9 fixed-point scatter).

struct IndexedGatherBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_i32 raw_idx = ctx.qs__op_gather_idx[ctx.col_idx];
        if (raw_idx < 0 || (qs_u32)raw_idx >= ctx.qs__op_src_table_len) {
            return 0.0f;
        }
        return qs_bf16_to_f32(ctx.qs__op_src_table[(qs_u32)raw_idx]);
    }
};

struct IndexedScatterBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        const qs_i32 raw_idx = ctx.qs__op_scatter_idx[ctx.col_idx];
        if (raw_idx >= 0 && (qs_u32)raw_idx < ctx.qs__op_dst_table_len) {
            ctx.qs__op_dst_table[(qs_u32)raw_idx] = out;
        }
        return out;
    }
};

// ── X5: Grouped-output route loader & FMA combine store (matches production `qs_llm_combine_bf16`) ──

struct GroupedBf16RouteLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u64 route = (qs_u64)ctx.row_idx * (qs_u64)ctx.qs__op_num_groups + (qs_u64)ctx.group_idx;
        return qs_f32_from_bf16_hw(ctx.qs__op_grouped_in[route * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx]);
    }
};

struct GroupedWeightedCombineBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float reduced_sum, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_bf16_from_f32_hw(reduced_sum);
        ctx.qs__op_out_combined[(qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx] = out;
        return out;
    }
};

} // namespace qs_hooks

namespace qs_cores {

// ── X2 RowPrepassMapCore: O(row_len) 256-thread (8x32) warp-tree RMSNorm prepass + element store ──
// Launch with grid_x = num_rows, tg_x = 256 (8 logical 32-lane sub-groups). Minimal Metal attrs.
struct RowPrepassMapCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
        const qs_u32 row = QS_BLOCK_IDX_X();
        if (row >= p.qs__op_num_rows) return;
        const qs_u32 row_len = p.qs__op_row_len;
        if (row_len == 0u) return;

        const qs_u32 tid = QS_HW_WARP_ID() * QS_HW_WARP_SIZE + QS_HW_LANE_ID();
        if (tid >= 256u) return;
        const qs_u32 sg32 = tid >> 5u;
        const qs_u32 lane32 = tid & 31u;

        typename Binding::Coord coord;
        coord.row_idx = row;
        coord.k_idx = 0u;
        coord.batch_idx = 0u;
        coord.group_idx = 0u;
        coord.lane_idx = lane32;
        coord.warp_idx = sg32;
        coord.row_len = row_len;
        coord.head_idx = 0u;

        // Pass 1 (O(row_len / 256)): accumulate sum-of-squares across the full row.
        float local_ss = 0.0f;
        for (qs_u32 col = tid; col < row_len; col += 256u) {
            coord.col_idx = col;
            const float xv = Binding::eval_in(b, p, coord);
            local_ss += xv * xv;
        }
        const float warp_ss = qs_simd32_sum_precise(local_ss);

        QS_SHARED_PTR(float) sm_warp = reinterpret_cast<QS_SHARED_PTR(float)>(smem);
        if (lane32 == 0u) {
            sm_warp[sg32] = warp_ss;
        }
        QS_BARRIER_TG();

        // Fixed 8-lane binary tree reduction across the 8 logical 32-lane sub-groups (256 threads).
        if (sg32 == 0u) {
            const float v = (lane32 < 8u) ? sm_warp[lane32] : 0.0f;
            const float total_ss = qs_simd32_sum_precise(v);
            if (lane32 == 0u) {
                sm_warp[0] = qs_rsqrt_precise(total_ss / (float)row_len + p.qs__op_rms_eps);
            }
        }
        QS_BARRIER_TG();
        const float inv_rms = sm_warp[0];

        // Pass 2 (O(row_len / 256)): apply prepass scale + declared store chain.
        for (qs_u32 col = tid; col < row_len; col += 256u) {
            coord.col_idx = col;
            const float xv = Binding::eval_in(b, p, coord);
            (void)Binding::eval_store(xv * inv_rms, b, p, coord);
        }
    }
};

// ── X5 GroupedReduceMapCore: Production-matching FMA route combine with minimal Metal attrs ──
// Launch with tg_x = 256, grid_x = ceil((num_rows * hidden_dim) / 256).
// Accumulates experts in route order via `qs_fma(x_g, group_weights[route], sum)` and passes `sum`
// directly to `Binding::eval_store(sum, ...)` (0-ULP bit-exact vs `qs_llm_combine_bf16`).
struct GroupedReduceMapCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
        const qs_u32 num_rows = p.qs__op_num_rows;
        const qs_u32 stride = p.qs__op_hidden_dim;
        if (num_rows == 0u || stride == 0u) return;
        const qs_u64 total = (qs_u64)num_rows * (qs_u64)stride;
        const qs_u32 tid = QS_HW_WARP_ID() * QS_HW_WARP_SIZE + QS_HW_LANE_ID();
        const qs_u64 idx = (qs_u64)QS_BLOCK_IDX_X() * 256ull + (qs_u64)tid;
        if (idx >= total) return;
        const qs_u32 k = p.qs__op_num_groups;
        const qs_u32 row = (qs_u32)(idx / (qs_u64)stride);
        const qs_u32 col = (qs_u32)(idx % (qs_u64)stride);

        typename Binding::Coord coord;
        coord.row_idx = row;
        coord.col_idx = col;
        coord.k_idx = 0u;
        coord.batch_idx = 0u;
        coord.group_idx = 0u;
        coord.lane_idx = tid & 31u;
        coord.warp_idx = tid >> 5u;
        coord.row_len = stride;
        coord.head_idx = 0u;

        float sum = 0.0f;
        for (qs_u32 g = 0u; g < k; ++g) {
            coord.group_idx = g;
            const qs_u64 route = (qs_u64)row * (qs_u64)k + (qs_u64)g;
            const float x_g = Binding::eval_in(b, p, coord);
            sum = qs_fma(x_g, b.qs__op_group_weights[route], sum);
        }
        coord.group_idx = 0u;
        (void)Binding::eval_store(sum, b, p, coord);
    }
};

} // namespace qs_cores
