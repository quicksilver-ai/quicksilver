// SPDX-License-Identifier: Apache-2.0
// Portable C++14 Class-B Fusion Extensions X8, X9, X11-X17 (Metal MSL, CUDA/NVPTX, AMD HIP, Host).
// - X8: RouteHistogramLoader + RouteHistogramStore + IntMapCore (O(N) single atomic pass per route)
// - X9: FixedPointScatterU32 (served DET_I32 Q31.22 hi/lo split + NaN flag + OOB guard)
// - X11: TreeWindowMaskHook (tree-ancestor / sliding-window / block-causal -inf mask)
// - X12: CausalConvStencilLoader (k=4 channel-major [C, 4] weights + BF16 [C, 3] state carry)
// - X13: DualStreamLoaderBf16 (two read-only weight/activation loaders in one grouped launch)
// - X14: RowArgmaxMapCore + RowArgmaxStore (256-thread shared-memory tree matching qs_llm_greedy_argmax)
// - X15: RowTopKMapCore + BoundedTopKStore (256-thread parallel IEEE order-key top-k with +/-inf/NaN/exhaustion)
// - X16: Int8PerChannelDequantLoader (int8 attention operand with per-head per-channel scale & mean)
// - X17: RingKvSegmentLoaderBf16 (ring KV loader with wraparound and valid_len zero-fill guard)
// All new cores in this header use minimal Metal system attributes (`QS_METAL_MIN_ATTRS`).
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

namespace qs_ext {

QS_FUNC QS_FORCEINLINE bool qs_ext_is_nan(float x) {
    const qs_u32 b = qs_f32_to_bits(x);
    return ((b & 0x7F800000u) == 0x7F800000u) && ((b & 0x007FFFFFu) != 0u);
}

QS_FUNC QS_FORCEINLINE float qs_ext_neg_inf() {
    return qs_bits_to_f32(0xFF800000u);
}

// IEEE-754 order-preserving float32 -> u32 key (same bijection as `pr2_sampling_cores.qkh.hpp`):
// `-0.0f` normalizes to `+0.0f` so +/-0 tie-break strictly by lowest index; `-inf` -> 0x007FFFFF;
// `+inf` -> 0xFF800000. Callers filter NaNs with `qs_ext_is_nan` before ordering.
QS_FUNC QS_FORCEINLINE qs_u32 qs_ext_f32_to_ord(float x) {
    const float xn = (x == 0.0f) ? 0.0f : x;
    const qs_u32 b = qs_f32_to_bits(xn);
    return ((b & 0x80000000u) != 0u) ? (~b) : (b ^ 0x80000000u);
}

} // namespace qs_ext

namespace qs_hooks {

// ── X8: O(N) per-expert route histogram (one coalesced load + atomic increment per route) ──

struct RouteSortCountLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_route_ids[ctx.col_idx];
    }
};

struct RouteSortCountStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(qs_i32 route_id, QS_CONST_REF(CtxT) ctx) {
        if (route_id >= 0 && (qs_u32)route_id < ctx.qs__op_num_experts) {
            (void)qs_atomic_add_u32(&ctx.qs__op_expert_counts[(qs_u32)route_id], 1u);
            return 1u;
        }
        return 0u;
    }
};

// ── X9: Served DET_I32 Q31.22 fixed-point atomic scatter epilogue ──
// Matches served `hint8_moe_fused.metal:830-845, 910-922`:
//   - Out-of-range `raw_idx < 0 || raw_idx >= dst_table_len`: skipped (no-op).
//   - NaN: sets bit `0x80000000u` in `dst_ovf_flags[0]` without silent integer wrap.
//   - |v| < 32.0f: atomic_add `dst_fp_acc[idx]` by `(i32)rint(v * 2^22)`.
//   - |v| >= 32.0f (incl. +/-inf): clamps to [-2^31, 2^31], splits into `hi = (i32)trunc(fc / 32)`
//     and `lo = (i32)rint((fc - hi * 32) * 2^22)`, adds to `dst_fp_acc`/`dst_fp_hi`, sets bit `1u`.

struct FixedPointScatterU32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_i32 raw_idx = ctx.qs__op_scatter_idx[ctx.col_idx];
        if (raw_idx < 0 || (qs_u32)raw_idx >= ctx.qs__op_dst_table_len) {
            return 0u;
        }
        if (qs_ext::qs_ext_is_nan(v)) {
            (void)qs_atomic_or_u32(&ctx.qs__op_dst_ovf_flags[0], 0x80000000u);
            return 0u;
        }
        const qs_u32 idx = (qs_u32)raw_idx;
        if (qs_fabs(v) < 32.0f) {
            const qs_i32 q = (qs_i32)qs_rint_rne(v * 4194304.0f);
            const qs_u32 q_bits = (qs_u32)q;
            (void)qs_atomic_add_u32(&ctx.qs__op_dst_fp_acc[idx], q_bits);
            return q_bits;
        }
        const float fc = (v > 2147483648.0f) ? 2147483648.0f : ((v < -2147483648.0f) ? -2147483648.0f : v);
        const qs_i32 hi = (qs_i32)(fc * 0.03125f);
        const qs_i32 lo = (qs_i32)qs_rint_rne((fc - (float)hi * 32.0f) * 4194304.0f);
        (void)qs_atomic_add_u32(&ctx.qs__op_dst_fp_acc[idx], (qs_u32)lo);
        (void)qs_atomic_add_u32(&ctx.qs__op_dst_fp_hi[idx], (qs_u32)hi);
        (void)qs_atomic_or_u32(&ctx.qs__op_dst_ovf_flags[0], 1u);
        return (qs_u32)lo;
    }
};

// ── X11: Mask operand (tree ancestor / sliding window / block-causal, IEEE -inf fill) ──

struct TreeWindowMaskHook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_u64 mask_pos = (qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        const qs_u8 allow = ctx.qs__op_attn_mask[mask_pos];
        return (allow != 0u) ? v : qs_ext::qs_ext_neg_inf();
    }
};

// ── X12: Causal-conv stencil operand (k=4, channel-major [C, 4] weights + BF16 [C, 3] state) ──
// Matches production `qs_conv1d_bf16` channel-major weights `[C, K]` (`qs_elem_ops.metal:2950`)
// and activation-dtype BF16 persistent state carry `[C, 3]`; single channel count `ctx.row_len`.

struct CausalConvStencilLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 ch = ctx.col_idx;
        if (ch >= ctx.row_len) return 0.0f;
        const qs_bf16 x_cur_bf = ctx.qs__op_x_in[ch];
        const float x_cur = qs_bf16_to_f32(x_cur_bf);
        const qs_u64 st_base = (qs_u64)ch * 3ull;
        const qs_u64 w_base = (qs_u64)ch * 4ull;
        const qs_bf16 s0_bf = ctx.qs__op_conv_state[st_base + 0u];
        const qs_bf16 s1_bf = ctx.qs__op_conv_state[st_base + 1u];
        const qs_bf16 s2_bf = ctx.qs__op_conv_state[st_base + 2u];
        const float w0 = qs_bf16_to_f32(ctx.qs__op_conv_w[w_base + 0u]);
        const float w1 = qs_bf16_to_f32(ctx.qs__op_conv_w[w_base + 1u]);
        const float w2 = qs_bf16_to_f32(ctx.qs__op_conv_w[w_base + 2u]);
        const float w3 = qs_bf16_to_f32(ctx.qs__op_conv_w[w_base + 3u]);
        float acc = 0.0f;
        acc = qs_bf16_to_f32(s0_bf) * w0 + acc;
        acc = qs_bf16_to_f32(s1_bf) * w1 + acc;
        acc = qs_bf16_to_f32(s2_bf) * w2 + acc;
        acc = x_cur * w3 + acc;
        // Shift activation-dtype BF16 causal state carry in place.
        ctx.qs__op_conv_state[st_base + 0u] = s1_bf;
        ctx.qs__op_conv_state[st_base + 1u] = s2_bf;
        ctx.qs__op_conv_state[st_base + 2u] = x_cur_bf;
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

// ── X16: int8 attention operand with per-head per-channel scale and mean ──

struct Int8PerChannelDequantLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 hd = ctx.qs__op_head_dim;
        const qs_u32 nh = ctx.qs__op_num_heads;
        if (hd == 0u || nh == 0u) return 0.0f;
        const qs_u32 idx = ctx.col_idx;
        const qs_u32 ch = idx % hd;
        const qs_u32 head = (idx / hd) % nh;
        const qs_u64 stat_idx = (qs_u64)head * (qs_u64)hd + (qs_u64)ch;
        return (float)ctx.qs__op_q_i8[idx] * ctx.qs__op_ch_scales[stat_idx] + ctx.qs__op_ch_means[stat_idx];
    }
};

// ── X17: Ring KV loader with wraparound and valid_len zero-fill guard ──
// Matches served `RingCopyCore` export (`drf07_hooks.qkh.hpp:68-73`): elements at `col_idx >= valid_len`
// return `0.0f` rather than stale ring slots.

struct RingKvSegmentLoaderBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 cap = ctx.qs__op_ring_capacity;
        if (cap == 0u || ctx.col_idx >= ctx.qs__op_valid_len) return 0.0f;
        const qs_u32 phys = (ctx.qs__op_ring_head + ctx.col_idx) % cap;
        return qs_bf16_to_f32(ctx.qs__op_kv_ring[phys]);
    }
};

} // namespace qs_hooks

namespace qs_cores {

// ── Integer MapCore (X8 O(N) route histogram; tg_x = 256, minimal Metal attrs) ──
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

// ── X14 RowArgmaxMapCore: 256-thread shared-memory halving tree matching `qs_llm_greedy_argmax` ──
// Launch with grid_x = num_rows, tg_x = 256, smem_bytes = 2048 (`float[256] + u32[256]`).
// Exact same tree and NaN / tie-breaking semantics as `packages/groups/llm/kernels/qs_llm_core.qk.hpp:61-95`.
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

        typename Binding::Coord coord;
        coord.row_idx = row;
        coord.k_idx = 0u;
        coord.batch_idx = 0u;
        coord.group_idx = 0u;
        coord.lane_idx = tid & 31u;
        coord.warp_idx = tid >> 5u;
        coord.row_len = width;
        coord.head_idx = 0u;

        bool have = false;
        float best_v = 0.0f;
        qs_u32 best_i = 0u;
        for (qs_u32 col = tid; col < width; col += 256u) {
            coord.col_idx = col;
            const float fv = Binding::eval_in(b, p, coord);
            if (!have || fv > best_v || (fv == best_v && col < best_i)) {
                have = true;
                best_v = fv;
                best_i = col;
            }
        }

        QS_SHARED_PTR(float) tg_val = reinterpret_cast<QS_SHARED_PTR(float)>(smem);
        QS_SHARED_PTR(qs_u32) tg_idx = reinterpret_cast<QS_SHARED_PTR(qs_u32)>(smem + 1024u);
        tg_val[tid] = best_v;
        tg_idx[tid] = have ? best_i : 0xFFFFFFFFu;
        QS_BARRIER_TG();

        for (qs_u32 stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                const qs_u32 i_other = tg_idx[tid + stride];
                if (i_other != 0xFFFFFFFFu) {
                    const qs_u32 i_me = tg_idx[tid];
                    const float v_other = tg_val[tid + stride];
                    const float v_me = tg_val[tid];
                    if (i_me == 0xFFFFFFFFu || v_other > v_me || (v_other == v_me && i_other < i_me)) {
                        tg_val[tid] = v_other;
                        tg_idx[tid] = i_other;
                    }
                }
            }
            QS_BARRIER_TG();
        }

        if (tid == 0u) {
            const qs_u32 win = tg_idx[0];
            coord.col_idx = win;
            (void)Binding::eval_store((qs_i32)win, b, p, coord);
        }
    }
};

// ── X15 RowTopKMapCore: 256-thread parallel IEEE order-key top-k per row (minimal Metal attrs) ──
// Launch with grid_x = num_rows, tg_x = 256, smem_bytes = 2048 (`u32 ord[256] + u32 idx[256]`).
// Coalesced O(k * width / 256) parallel reduction per row; selects +inf first, handles -inf,
// skips NaNs, and stops emitting duplicates when valid items < bound (padding remaining slots with -1).
struct RowTopKMapCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
        const qs_u32 row = QS_BLOCK_IDX_X();
        if (row >= p.qs__op_num_rows) return;
        const qs_u32 tid = QS_HW_WARP_ID() * QS_HW_WARP_SIZE + QS_HW_LANE_ID();
        if (tid >= 256u) return;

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
        coord.lane_idx = tid & 31u;
        coord.warp_idx = tid >> 5u;
        coord.row_len = width;
        coord.head_idx = 0u;

        QS_SHARED_PTR(qs_u32) sm_ord = reinterpret_cast<QS_SHARED_PTR(qs_u32)>(smem);
        QS_SHARED_PTR(qs_u32) sm_idx = reinterpret_cast<QS_SHARED_PTR(qs_u32)>(smem + 1024u);

        bool have_prev = false;
        qs_u32 prev_ord = 0u;
        qs_u32 prev_idx = 0u;
        bool exhausted = false;

        for (qs_u32 slot = 0u; slot < max_k; ++slot) {
            coord.k_idx = slot;
            if (slot >= k || exhausted) {
                if (tid == 0u) {
                    coord.col_idx = 0u;
                    (void)Binding::eval_store((qs_i32)(-1), b, p, coord);
                }
                continue;
            }

            qs_u32 best_ord = 0u;
            qs_u32 best_idx = 0xFFFFFFFFu;
            for (qs_u32 j = tid; j < width; j += 256u) {
                coord.col_idx = j;
                const float cur = Binding::eval_in(b, p, coord);
                if (qs_ext::qs_ext_is_nan(cur)) continue;
                const qs_u32 ord = qs_ext::qs_ext_f32_to_ord(cur);
                if (have_prev) {
                    const bool below_prev = (ord < prev_ord) || (ord == prev_ord && j > prev_idx);
                    if (!below_prev) continue;
                }
                if (best_idx == 0xFFFFFFFFu || ord > best_ord || (ord == best_ord && j < best_idx)) {
                    best_ord = ord;
                    best_idx = j;
                }
            }

            sm_ord[tid] = best_ord;
            sm_idx[tid] = best_idx;
            QS_BARRIER_TG();

            for (qs_u32 stride = 128u; stride > 0u; stride >>= 1u) {
                if (tid < stride) {
                    const qs_u32 oi = sm_idx[tid + stride];
                    if (oi != 0xFFFFFFFFu) {
                        const qs_u32 mi = sm_idx[tid];
                        const qs_u32 oo = sm_ord[tid + stride];
                        const qs_u32 mo = sm_ord[tid];
                        if (mi == 0xFFFFFFFFu || oo > mo || (oo == mo && oi < mi)) {
                            sm_ord[tid] = oo;
                            sm_idx[tid] = oi;
                        }
                    }
                }
                QS_BARRIER_TG();
            }

            const qs_u32 win_idx = sm_idx[0];
            const qs_u32 win_ord = sm_ord[0];
            if (win_idx == 0xFFFFFFFFu) {
                exhausted = true;
                if (tid == 0u) {
                    coord.col_idx = 0u;
                    (void)Binding::eval_store((qs_i32)(-1), b, p, coord);
                }
            } else {
                have_prev = true;
                prev_ord = win_ord;
                prev_idx = win_idx;
                if (tid == 0u) {
                    coord.col_idx = win_idx;
                    (void)Binding::eval_store((qs_i32)win_idx, b, p, coord);
                }
            }
            QS_BARRIER_TG();
        }
    }
};

} // namespace qs_cores
