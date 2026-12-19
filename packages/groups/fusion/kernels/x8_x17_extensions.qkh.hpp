// SPDX-License-Identifier: Apache-2.0
// Portable C++14 Class-B Fusion Extensions X8, X9, X11-X17 (Metal MSL, CUDA/NVPTX, AMD HIP, Host).
// - X8: RouteSortCountLoader + RouteSortCountStore + IntMapCore (minimal Metal attrs)
// - X9: FixedPointScatterU32 (bounds-checked deterministic fixed-point atomic scatter epilogue)
// - X11: TreeWindowMaskHook (tree-ancestor / sliding-window / block-causal mask operand)
// - X12: CausalConvStencilLoader (k=4 causal depthwise conv1d with persistent state carry)
// - X13: DualStreamLoaderBf16 (two read-only weight/activation loaders in one grouped launch)
// - X14: RowArgmaxMapCore + RowArgmaxStore (O(row_width) 256-thread 8x32 warp-tree lowest-index-wins argmax)
// - X15: RowTopKMapCore + RadixTopKBoundedStore (per-row bounded descending top-k consuming eval_in)
// - X16: Int8PerChannelDequantLoader (int8 attention operand with per-channel statistics)
// - X17: RingKvSegmentLoaderBf16 (ring / multi-segment KV loader with wraparound lane pointers)
// All new cores in this header use minimal Metal system attributes (`QS_METAL_MIN_ATTRS`).
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

namespace qs_hooks {

// ── X8: Route-sort schedule stage (deterministic counting sort per expert) ──

struct RouteSortCountLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 expert_id = ctx.col_idx;
        const qs_u32 n_tokens = ctx.qs__op_num_routes;
        qs_i32 cnt = 0;
        for (qs_u32 t = 0u; t < n_tokens; ++t) {
            if (ctx.qs__op_route_ids[t] == (qs_i32)expert_id) cnt += 1;
        }
        return cnt;
    }
};

struct RouteSortCountStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(qs_i32 count, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_expert_counts[ctx.col_idx] = count;
        return count;
    }
};

// ── X9: Bounds-checked deterministic fixed-point atomic scatter epilogue ──
// Out-of-range contract (zero silent aliasing of index 0):
//   `raw_idx < 0 || raw_idx >= dst_table_len` skips the atomic add (no-op).

struct FixedPointScatterU32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_i32 raw_idx = ctx.qs__op_scatter_idx[ctx.col_idx];
        if (raw_idx < 0 || (qs_u32)raw_idx >= ctx.qs__op_dst_table_len) {
            return 0u;
        }
        const float scaled = v * ctx.qs__op_fp_scale;
        const qs_i32 q = (qs_i32)qs_rint_rne(scaled);
        const qs_u32 q_bits = (qs_u32)q;
        (void)qs_atomic_add_u32(&ctx.qs__op_dst_fp_acc[(qs_u32)raw_idx], q_bits);
        return q_bits;
    }
};

// ── X11: Mask operand (tree ancestor / sliding window / block-causal) ──

struct TreeWindowMaskHook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_u64 mask_pos = (qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        const qs_u8 allow = ctx.qs__op_attn_mask[mask_pos];
        return (allow != 0u) ? v : -1.0e30f;
    }
};

// ── X12: Causal-conv stencil operand (k=4) with persistent state carry ──

struct CausalConvStencilLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 ch = ctx.col_idx;
        const qs_u32 stride = ctx.qs__op_conv_channels;
        if (stride == 0u || ch >= stride) return 0.0f;
        const float x_cur = qs_bf16_to_f32(ctx.qs__op_x_in[ch]);
        const float s0 = ctx.qs__op_conv_state[0u * stride + ch];
        const float s1 = ctx.qs__op_conv_state[1u * stride + ch];
        const float s2 = ctx.qs__op_conv_state[2u * stride + ch];
        const float w0 = qs_bf16_to_f32(ctx.qs__op_conv_w[0u * stride + ch]);
        const float w1 = qs_bf16_to_f32(ctx.qs__op_conv_w[1u * stride + ch]);
        const float w2 = qs_bf16_to_f32(ctx.qs__op_conv_w[2u * stride + ch]);
        const float w3 = qs_bf16_to_f32(ctx.qs__op_conv_w[3u * stride + ch]);
        const float acc = s0 * w0 + s1 * w1 + s2 * w2 + x_cur * w3;
        // Shift persistent FP32 causal state carry in place.
        ctx.qs__op_conv_state[0u * stride + ch] = s1;
        ctx.qs__op_conv_state[1u * stride + ch] = s2;
        ctx.qs__op_conv_state[2u * stride + ch] = x_cur;
        return acc;
    }
};

// ── X13: Two loaders in one grouped launch ──

struct DualStreamLoaderBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const float a = qs_bf16_to_f32(ctx.qs__op_stream_a[ctx.col_idx]);
        const float b = qs_bf16_to_f32(ctx.qs__op_stream_b[ctx.col_idx]);
        return a * ctx.qs__op_alpha + b * ctx.qs__op_beta;
    }
};

// ── X14: Deterministic lowest-index-wins Argmax store (consumes reduced index from RowArgmaxMapCore) ──

struct RowArgmaxStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(qs_i32 best_idx, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_argmax_ids[ctx.row_idx] = best_idx;
        return best_idx;
    }
};

// ── X15: Per-row bounded top-k store (consumes selected index per slot from RowTopKMapCore) ──

struct RadixTopKBoundedStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(qs_i32 selected_idx, QS_CONST_REF(CtxT) ctx) {
        const qs_u64 out_pos = (qs_u64)ctx.row_idx * (qs_u64)ctx.qs__op_max_k + (qs_u64)ctx.k_idx;
        ctx.qs__op_topk_ids[out_pos] = selected_idx;
        return selected_idx;
    }
};

// ── X16: int8 attention operand with per-channel statistics ──

struct Int8PerChannelDequantLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        if (ctx.qs__op_head_dim == 0u) return 0.0f;
        const qs_u32 idx = ctx.col_idx;
        const qs_u32 ch = idx % ctx.qs__op_head_dim;
        return (float)ctx.qs__op_q_i8[idx] * ctx.qs__op_ch_scales[ch];
    }
};

// ── X17: Ring / multi-segment KV loader with wraparound lane pointers ──

struct RingKvSegmentLoaderBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 cap = ctx.qs__op_ring_capacity;
        if (cap == 0u) return 0.0f;
        const qs_u32 phys = (ctx.qs__op_ring_head + ctx.col_idx) % cap;
        return qs_bf16_to_f32(ctx.qs__op_kv_ring[phys]);
    }
};

} // namespace qs_hooks

namespace qs_cores {

// ── Integer MapCore (X8 route-sort returning qs_i32; tg_x = 256, minimal Metal attrs) ──
struct IntMapCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
        const qs_u32 tid = QS_HW_WARP_ID() * QS_HW_WARP_SIZE + QS_HW_LANE_ID();
        const qs_u32 idx = QS_BLOCK_IDX_X() * 256u + tid;
        if (idx >= p.qs__op_total_elems) return;
        typename Binding::Coord coord;
        coord.row_idx = 0u;
        coord.col_idx = idx;
        coord.k_idx = 0u;
        coord.batch_idx = 0u;
        coord.group_idx = 0u;
        coord.lane_idx = QS_HW_LANE_ID();
        coord.warp_idx = QS_HW_WARP_ID();
        coord.row_len = p.qs__op_total_elems;
        coord.head_idx = 0u;
        const qs_i32 v = Binding::eval_in(b, p, coord);
        (void)Binding::eval_store(v, b, p, coord);
    }
};

// ── X14 RowArgmaxMapCore: O(row_width / 256) 8x32 warp-tree lowest-index-wins argmax ──
// Launch with grid_x = num_rows, tg_x = 256 (8 logical 32-lane sub-groups), smem_bytes = 64.
// Reads every element through `Binding::eval_in` so prologues compose, and passes `best_idx`
// directly into `Binding::eval_store` on lane 0.
struct RowArgmaxMapCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
        const qs_u32 row = QS_BLOCK_IDX_X();
        if (row >= p.qs__op_num_rows) return;
        const qs_u32 width = p.qs__op_row_width;
        if (width == 0u) return;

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
        coord.row_len = width;
        coord.head_idx = 0u;

        float best_val = -3.4028234e38f;
        qs_u32 best_idx = 0xFFFFFFFFu;
        for (qs_u32 col = tid; col < width; col += 256u) {
            coord.col_idx = col;
            const float cur = Binding::eval_in(b, p, coord);
            if (best_idx == 0xFFFFFFFFu || cur > best_val || (cur == best_val && col < best_idx)) {
                best_val = cur;
                best_idx = col;
            }
        }

        // 32-lane XOR-butterfly deterministic lowest-index-wins warp reduction.
        for (qs_u32 mask = 16u; mask >= 1u; mask >>= 1u) {
            const float ov = QS_SHFL_XOR_F32(best_val, mask);
            const qs_u32 oi = QS_SHFL_XOR_U32(best_idx, mask);
            if (oi != 0xFFFFFFFFu && (best_idx == 0xFFFFFFFFu || ov > best_val || (ov == best_val && oi < best_idx))) {
                best_val = ov;
                best_idx = oi;
            }
        }

        QS_SHARED_PTR(float) sm_val = reinterpret_cast<QS_SHARED_PTR(float)>(smem);
        QS_SHARED_PTR(qs_u32) sm_idx = reinterpret_cast<QS_SHARED_PTR(qs_u32)>(smem + 32u);
        if (lane32 == 0u) {
            sm_val[sg32] = best_val;
            sm_idx[sg32] = best_idx;
        }
        QS_BARRIER_TG();

        if (sg32 == 0u) {
            float wv = (lane32 < 8u) ? sm_val[lane32] : -3.4028234e38f;
            qs_u32 wi = (lane32 < 8u) ? sm_idx[lane32] : 0xFFFFFFFFu;
            for (qs_u32 mask = 4u; mask >= 1u; mask >>= 1u) {
                const float ov = QS_SHFL_XOR_F32(wv, mask);
                const qs_u32 oi = QS_SHFL_XOR_U32(wi, mask);
                if (oi != 0xFFFFFFFFu && (wi == 0xFFFFFFFFu || ov > wv || (ov == wv && oi < wi))) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane32 == 0u) {
                coord.col_idx = wi;
                (void)Binding::eval_store((qs_i32)wi, b, p, coord);
            }
        }
    }
};

// ── X15 RowTopKMapCore: Per-row bounded descending top-k consuming `eval_in` (minimal Metal attrs) ──
// Launch with tg_x = 256, grid_x = ceil(num_rows / 256).
struct RowTopKMapCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
        const qs_u32 tid = QS_HW_WARP_ID() * QS_HW_WARP_SIZE + QS_HW_LANE_ID();
        const qs_u32 row = QS_BLOCK_IDX_X() * 256u + tid;
        if (row >= p.qs__op_num_rows) return;
        const qs_u32 width = p.qs__op_row_width;
        const qs_u32 max_k = p.qs__op_max_k;
        const qs_u32 req_k = b.qs__op_row_k_bounds[row];
        const qs_u32 k = (req_k < max_k) ? req_k : max_k;

        typename Binding::Coord coord;
        coord.row_idx = row;
        coord.col_idx = 0u;
        coord.k_idx = 0u;
        coord.batch_idx = 0u;
        coord.group_idx = 0u;
        coord.lane_idx = QS_HW_LANE_ID();
        coord.warp_idx = QS_HW_WARP_ID();
        coord.row_len = width;
        coord.head_idx = 0u;

        float prev_max = 3.4028234e38f;
        qs_i32 prev_idx = -1;
        for (qs_u32 slot = 0u; slot < max_k; ++slot) {
            coord.k_idx = slot;
            if (slot >= k) {
                coord.col_idx = 0u;
                (void)Binding::eval_store((qs_i32)(-1), b, p, coord);
                continue;
            }
            qs_i32 best_idx = -1;
            float best_val = -3.4028234e38f;
            for (qs_u32 j = 0u; j < width; ++j) {
                coord.col_idx = j;
                const float cur = Binding::eval_in(b, p, coord);
                const bool below_prev = (cur < prev_max) || (cur == prev_max && (qs_i32)j > prev_idx);
                if (!below_prev) continue;
                if (best_idx < 0 || cur > best_val) {
                    best_val = cur;
                    best_idx = (qs_i32)j;
                }
            }
            coord.col_idx = (best_idx >= 0) ? (qs_u32)best_idx : 0u;
            (void)Binding::eval_store(best_idx, b, p, coord);
            prev_max = best_val;
            prev_idx = best_idx;
        }
    }
};

} // namespace qs_cores
