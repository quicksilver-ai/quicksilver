// SPDX-License-Identifier: Apache-2.0
// Metal MSL (METAL_ONLY_BACKEND) Class-B Fusion Extensions X8, X9, X11-X17.
// - X8: RouteHistogramLoader + RouteHistogramStore + IntMapCore (O(N) single atomic pass per route)
// - X9: FixedPointScatterU32 (served DET_I32_MODE == 2 Q31.22 hi/lo split + per-row ovf bitmask)
// - X11: TreeWindowMaskHook + MaskedRowSoftmaxCore (dense u8 bool mask copy pending elem migration; 0 on fully masked row)
// - X12: CausalConvStencilLoader (k=4 channel-major [C, 4] weights + time-major BF16 [3, C] state carry)
// - X13: DualStreamLoaderBf16 (two read-only weight/activation loaders in one grouped launch)
// - X14: RowArgmaxMapCore + RowArgmaxStore (calls single-owner `QS_GREEDY_ARGMAX_REDUCE_TG256` from `qs_kernel.h`)
// - X15: RowBoundedTopKMapCore + BoundedTopKStore (calls single-owner `qs_f32_to_ord`; capped `max_k <= 64`, skips NaN and -inf)
// - X16: Int8PerChannelDequantLoader (int8 attention operand with per-head per-channel scale & mean)
// - X17: RingKvSegmentLoaderBf16 (D=1 scalar ring slot loader; 64-bit wrap with `min(valid_len, ring_capacity)`)
// All new cores in this header use minimal Metal system attributes (`QS_METAL_MIN_ATTRS`).
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

namespace qs_ext {

QS_FUNC QS_FORCEINLINE bool qs_ext_is_nan(float x) {
    const qs_u32 b = qs_f32_to_bits(x);
    return ((b & 0x7F800000u) == 0x7F800000u) && ((b & 0x007FFFFFu) != 0u);
}

QS_FUNC QS_FORCEINLINE bool qs_ext_is_neg_inf(float x) {
    return qs_f32_to_bits(x) == 0xFF800000u;
}

// Local D=1 ring source slot wrap helper for X17 (64-bit safe, bounds-checked `[0, cap)`).
struct QsExtRingSrcPos {
    qs_i32 pos;
    bool valid;
};

QS_FUNC QS_FORCEINLINE QsExtRingSrcPos qs_ext_ring_src_pos(qs_i32 src_head, qs_u32 m, qs_i32 cap) {
    QsExtRingSrcPos out;
    if (cap <= 0) {
        out.pos = 0;
        out.valid = false;
        return out;
    }
    const qs_i64 sp = (qs_i64)src_head + (qs_i64)m;
    const qs_i64 wrapped = (sp >= (qs_i64)cap) ? (sp - (qs_i64)cap) : sp;
    out.pos = (qs_i32)wrapped;
    out.valid = (wrapped >= 0 && wrapped < (qs_i64)cap);
    return out;
}

} // namespace qs_ext

namespace qs_hooks {

// ── X8: O(N) per-expert route histogram (one coalesced load + atomic increment per route) ──

struct RouteHistogramLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_route_ids[ctx.col_idx];
    }
};

struct RouteHistogramStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(qs_i32 route_id, QS_CONST_REF(CtxT) ctx) {
        if (route_id >= 0 && (qs_u32)route_id < ctx.qs__op_num_experts) {
            (void)qs_atomic_add_u32(&ctx.qs__op_expert_counts[(qs_u32)route_id], 1u);
            return 1u;
        }
        return 0u;
    }
};

// ── X9: Served DET_I32_MODE == 2 Q31.22 fixed-point atomic scatter epilogue ──
// Matches served `hint8_moe_fused.metal:827-845` (DET_I32_MODE == 2) exactly:
//   - Out-of-range `raw_idx < 0 || raw_idx >= dst_table_len`: skipped (no-op).
//   - |v| < 32.0f: atomic_add `dst_fp_acc[idx]` by `(i32)rint(v * 2^22)`.
//   - else (|v| >= 32.0f or non-finite): clamp `[-2^31, 2^31]`, split `hi = (i32)trunc(fc * 2^-5)`,
//     `lo = (i32)rint((fc - hi * 32) * 2^22)`, atomic_add `dst_fp_acc[idx]` & `dst_fp_hi[idx]`,
//     set `dst_ovf_flags[0] |= 1u`, and set bit `(row_idx & 31)` in `dst_row_ovf[row_idx >> 5]`
//     where `row_idx = idx / n_out`.

struct FixedPointScatterU32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_i32 raw_idx = ctx.qs__op_scatter_idx[ctx.col_idx];
        if (raw_idx < 0 || (qs_u32)raw_idx >= ctx.qs__op_dst_table_len) {
            return 0u;
        }
        const qs_u32 idx = (qs_u32)raw_idx;
        if (qs_fabs(v) < 32.0f) {
            const qs_i32 q = (qs_i32)qs_rint_rne(v * 4194304.0f);
            const qs_u32 q_bits = (qs_u32)q;
            (void)qs_atomic_add_u32(&ctx.qs__op_dst_fp_acc[idx], q_bits);
            return q_bits;
        }
        const float fc = qs_clamp_f32(v, -2147483648.0f, 2147483648.0f);
        const qs_i32 hi = (qs_i32)(fc * 0.03125f);
        const qs_i32 lo = (qs_i32)qs_rint_rne((fc - (float)hi * 32.0f) * 4194304.0f);
        (void)qs_atomic_add_u32(&ctx.qs__op_dst_fp_acc[idx], (qs_u32)lo);
        (void)qs_atomic_add_u32(&ctx.qs__op_dst_fp_hi[idx], (qs_u32)hi);
        (void)qs_atomic_or_u32(&ctx.qs__op_dst_ovf_flags[0], 1u);
        const qs_u32 row_idx = (ctx.qs__op_n_out > 0u) ? (idx / ctx.qs__op_n_out) : 0u;
        (void)qs_atomic_or_u32(&ctx.qs__op_dst_row_ovf[row_idx >> 5u], 1u << (row_idx & 31u));
        return (qs_u32)lo;
    }
};

// ── X11: Dense u8 mask predicate hook (copy pending elem migration of `qs_sdpa_mask_active`) ──
// Returns `v` when active (`attn_mask[mask_pos] != 0`) and `-inf` when masked; paired with
// `MaskedRowSoftmaxCore` so masked keys get weight 0, unmasked NaN propagates like production SDPA,
// and fully masked rows yield exact 0.0f (never NaN).

struct TreeWindowMaskHook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_u64 mask_pos = (qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        return (ctx.qs__op_attn_mask[mask_pos] != 0u) ? v : qs_bits_to_f32(0xFF800000u);
    }
};

// ── X12: Causal-conv stencil operand (k=4, channel-major [C, 4] weights + time-major BF16 [3, C] state) ──
// Matches served GDN conv (`epilogue.metal:697-707`) and `qs_conv1d_bf16` (`qs_elem_ops.metal:2950`):
// weights `[C, 4]` (`ch * 4 + tap`), persistent state `[3, C]` (`w * C + ch`), channel count `ctx.row_len`.

struct CausalConvStencilLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 ch = ctx.col_idx;
        const qs_u64 c_stride = (qs_u64)ctx.row_len;
        const qs_bf16 x_cur_bf = ctx.qs__op_x_in[ch];
        const float x_cur = qs_bf16_to_f32(x_cur_bf);
        const qs_u64 w_base = (qs_u64)ch * 4ull;
        const qs_bf16 s0_bf = ctx.qs__op_conv_state[0ull * c_stride + (qs_u64)ch];
        const qs_bf16 s1_bf = ctx.qs__op_conv_state[1ull * c_stride + (qs_u64)ch];
        const qs_bf16 s2_bf = ctx.qs__op_conv_state[2ull * c_stride + (qs_u64)ch];
        const float w0 = qs_bf16_to_f32(ctx.qs__op_conv_w[w_base + 0u]);
        const float w1 = qs_bf16_to_f32(ctx.qs__op_conv_w[w_base + 1u]);
        const float w2 = qs_bf16_to_f32(ctx.qs__op_conv_w[w_base + 2u]);
        const float w3 = qs_bf16_to_f32(ctx.qs__op_conv_w[w_base + 3u]);
        float acc = 0.0f;
        acc = qs_bf16_to_f32(s0_bf) * w0 + acc;
        acc = qs_bf16_to_f32(s1_bf) * w1 + acc;
        acc = qs_bf16_to_f32(s2_bf) * w2 + acc;
        acc = x_cur * w3 + acc;
        // Shift time-major [3, C] activation-dtype BF16 causal state carry in place.
        ctx.qs__op_conv_state[0ull * c_stride + (qs_u64)ch] = s1_bf;
        ctx.qs__op_conv_state[1ull * c_stride + (qs_u64)ch] = s2_bf;
        ctx.qs__op_conv_state[2ull * c_stride + (qs_u64)ch] = x_cur_bf;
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

// ── X15: Per-row bounded top-k store (consumes selected index per slot from RowBoundedTopKMapCore) ──

struct BoundedTopKStore {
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

// ── X17: D=1 scalar ring KV loader with 64-bit wrap and bounded `valid_len` ──
// Reads one scalar element per ring slot (`kv_ring[cap]`, D=1 only).

struct RingKvSegmentLoaderBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 cap = ctx.qs__op_ring_capacity;
        const qs_u32 eff_valid = (ctx.qs__op_valid_len < cap) ? ctx.qs__op_valid_len : cap;
        if (cap == 0u || ctx.col_idx >= eff_valid) return 0.0f;
        const qs_ext::QsExtRingSrcPos sp = qs_ext::qs_ext_ring_src_pos((qs_i32)ctx.qs__op_ring_head, ctx.col_idx, (qs_i32)cap);
        if (!sp.valid) return 0.0f;
        return qs_bf16_to_f32(ctx.qs__op_kv_ring[(qs_u32)sp.pos]);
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

// ── X11 MaskedRowSoftmaxCore: 2-D per-row masked softmax matching `qs_sdpa_masked_bf16` ──
// Launch with grid_x = num_rows, tg_x = 256, smem_bytes = 256:
//   - sm_vals [0..31]:  per-SG max and broadcast `row_max`
//   - sm_any  [64..95]: per-SG active flag and broadcast `row_has_active`
//   - sm_sums [128..159]: per-SG exp sums and broadcast `inv_sum` (disjoint from `sm_vals` -> zero race)
// Skips masked (`-inf`) entries, lets unmasked NaN propagate like production SDPA, and emits exact
// `0.0f` across every column when a row is fully masked (never NaN).
struct MaskedRowSoftmaxCore {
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
        const qs_u32 sgi = tid >> 5u;
        const qs_u32 lane = tid & 31u;

        typename Binding::Coord coord;
        coord.row_idx = row;
        coord.k_idx = 0u;
        coord.batch_idx = 0u;
        coord.group_idx = 0u;
        coord.lane_idx = lane;
        coord.warp_idx = sgi;
        coord.row_len = width;
        coord.head_idx = 0u;

        // Pass 1: find max over unmasked (non-`-inf`) entries in this row.
        bool local_any = false;
        float local_max = qs_bits_to_f32(0xFF800000u);
        for (qs_u32 col = tid; col < width; col += 256u) {
            coord.col_idx = col;
            const float v = Binding::eval_in(b, p, coord);
            if (!qs_ext::qs_ext_is_neg_inf(v)) {
                if (!local_any || v > local_max) local_max = v;
                local_any = true;
            }
        }

        QS_SHARED_PTR(float) sm_vals = reinterpret_cast<QS_SHARED_PTR(float)>(smem);
        QS_SHARED_PTR(qs_u32) sm_any = reinterpret_cast<QS_SHARED_PTR(qs_u32)>(smem + 64u);
        QS_SHARED_PTR(float) sm_sums = reinterpret_cast<QS_SHARED_PTR(float)>(smem + 128u);
        const float sg_max = qs_simd_max_fast(local_max);
        const qs_u32 sg_any = qs_simd32_or_u32_precise(local_any ? 1u : 0u);
        if (lane == 0u) {
            sm_vals[sgi] = sg_max;
            sm_any[sgi] = sg_any;
        }
        QS_BARRIER_TG();

        if (tid == 0u) {
            bool any = false;
            float row_max = qs_bits_to_f32(0xFF800000u);
            for (qs_u32 s = 0u; s < 8u; ++s) {
                if (sm_any[s] != 0u) {
                    if (!any || sm_vals[s] > row_max) row_max = sm_vals[s];
                    any = true;
                }
            }
            sm_vals[0] = row_max;
            sm_any[0] = any ? 1u : 0u;
        }
        QS_BARRIER_TG();

        const bool row_has_active = (sm_any[0] != 0u);
        const float row_max = sm_vals[0];

        // Pass 2: sum exp(v - row_max) over unmasked entries (uses disjoint `sm_sums`).
        float local_sum = 0.0f;
        if (row_has_active) {
            for (qs_u32 col = tid; col < width; col += 256u) {
                coord.col_idx = col;
                const float v = Binding::eval_in(b, p, coord);
                if (!qs_ext::qs_ext_is_neg_inf(v)) {
                    local_sum += qs_exp_f32(v - row_max);
                }
            }
        }
        const float sg_sum = qs_simd_sum_fast(local_sum);
        if (lane == 0u) sm_sums[sgi] = sg_sum;
        QS_BARRIER_TG();

        if (tid == 0u) {
            float total = 0.0f;
            for (qs_u32 s = 0u; s < 8u; ++s) total += sm_sums[s];
            sm_sums[0] = row_has_active ? ((total == 0.0f) ? 0.0f : (1.0f / total)) : 0.0f;
        }
        QS_BARRIER_TG();
        const float inv_sum = sm_sums[0];

        // Pass 3: write normalized weights (exact 0.0f for masked keys and fully masked rows).
        for (qs_u32 col = tid; col < width; col += 256u) {
            coord.col_idx = col;
            float out_w = 0.0f;
            if (row_has_active) {
                const float v = Binding::eval_in(b, p, coord);
                if (!qs_ext::qs_ext_is_neg_inf(v)) {
                    out_w = qs_exp_f32(v - row_max) * inv_sum;
                }
            }
            (void)Binding::eval_store(out_w, b, p, coord);
        }
    }
};

// ── X14 RowArgmaxMapCore: calls single-owner `QS_GREEDY_ARGMAX_REDUCE_TG256` from `qs_kernel.h` ──
// Launch with grid_x = num_rows, tg_x = 256, smem_bytes = 2048 (`float[256] + u32[256]`).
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
        QS_GREEDY_ARGMAX_REDUCE_TG256(have, best_v, best_i, tid, tg_val, tg_idx);

        if (tid == 0u) {
            const qs_u32 win = tg_idx[0];
            coord.col_idx = win;
            (void)Binding::eval_store((qs_i32)win, b, p, coord);
        }
    }
};

// ── X15 RowBoundedTopKMapCore: 256-thread bounded top-k selection per row (max_k <= 64) ──
// Launch with grid_x = num_rows, tg_x = 256, smem_bytes = 2048 (`u32 ord[256] + u32 idx[256]`).
// Precondition & cost: `max_k` is capped at `kMaxBoundedK = 64` (remaining slots padded with `-1`);
// performs `min(row_k_bounds[row], min(max_k, 64))` passes of `O(ceil(width / 256))` with a 9-step
// barrier reduction per pass. For large vocab / large-k selection use `SamplingTopkShardCore` (SMP-05).
// Calls single-owner `qs_f32_to_ord` from `qs_kernel.h`, selects `+inf` first, skips both `NaN` and
// `-inf` (matching SMP-05), and pads remaining slots with `-1` on exhaustion.
struct RowBoundedTopKMapCore {
    enum { kMaxBoundedK = 64 };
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
        const qs_u32 cap_k = (max_k <= (qs_u32)kMaxBoundedK) ? max_k : (qs_u32)kMaxBoundedK;
        const qs_u32 req_k = b.qs__op_row_k_bounds[row];
        const qs_u32 k = (req_k < cap_k) ? req_k : cap_k;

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
                if (qs_ext::qs_ext_is_nan(cur) || qs_ext::qs_ext_is_neg_inf(cur)) continue;
                const qs_u32 ord = qs_f32_to_ord(cur);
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
