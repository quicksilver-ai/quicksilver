// SPDX-License-Identifier: Apache-2.0
// Portable C++14 Wave 2B MoE Router / CSR Pack / Weighted Scatter / Grouped-Linear KGDAG Core
// (`MoeRouterScatterCore`) plus swappable scoring, scatter, and grouped-linear hooks
// (Metal MSL, CUDA/NVPTX, AMD HIP, Host).
// Covers `q4_moe_topk_csr_pack`, `ds41_moe_router_csr`, `ds41_weighted_scatter_add`, `ds41_grouped_woa`,
// and deterministic zero-atomic `moe_weighted_gather_reduce`.
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

namespace qs_cores {

// Swappable MoE router scoring & normalization policy specialized on `InNode::kRouterMode`:
//   - Mode 0 (`q4_moe_topk_csr_pack`): raw probs, no bias, no group-top-K, inv_sum fallback 1/K.
//   - Mode 1 (`ds41_moe_router_csr`): sigmoid / softmax / exact sqrt(softplus(z)) with 2*atanh
//     series for y < 0.25, optional bias, optional DeepSeek group-top-K, optional norm_topk_prob
//     (w_sum + 1e-20f) * routed_scaling_factor, NaN/-INF sentinel guard.
template <qs_u32 RouterMode>
struct MoeRouterScorePolicy;

template <>
struct MoeRouterScorePolicy<0u> {
    template <typename Binding, typename Bindings, typename Params, typename CoordT>
    static QS_DEVICE QS_FORCEINLINE void score_token(
        qs_u32 tok,
        qs_u32 E,
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        CoordT coord,
        QS_SHARED_PTR(float) probs,
        QS_SHARED_PTR(float) sels
    ) {
        coord.row_idx = tok;
        coord.k_idx = 0u;
        for (qs_u32 e = 0u; e < E; ++e) {
            coord.col_idx = e;
            const float pr = Binding::eval_in(b, p, coord);
            probs[e] = pr;
            sels[e] = pr;
        }
    }

    template <typename Params>
    static QS_DEVICE QS_FORCEINLINE float route_weight(
        float pr,
        float w_sum,
        qs_u32 K,
        QS_PARAM_REF(Params) p
    ) {
        (void)p;
        const float clean = qs_isnan_f32(pr) ? 0.0f : pr;
        const float inv_sum = (w_sum > 0.0f) ? (1.0f / w_sum) : (1.0f / (float)K);
        return clean * inv_sum;
    }
};

template <>
struct MoeRouterScorePolicy<1u> {
    template <typename Binding, typename Bindings, typename Params, typename CoordT>
    static QS_DEVICE QS_FORCEINLINE void score_token(
        qs_u32 tok,
        qs_u32 E,
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        CoordT coord,
        QS_SHARED_PTR(float) probs,
        QS_SHARED_PTR(float) sels
    ) {
        const float neg_inf = qs_neg_inf_f32();
        coord.row_idx = tok;
        if (p.qs__op_scoring_func == 1u) {
            // Softmax scoring over raw logits loaded via hook (k_idx=0).
            float mx = neg_inf;
            coord.k_idx = 0u;
            for (qs_u32 e = 0u; e < E; ++e) {
                coord.col_idx = e;
                const float x = Binding::eval_in(b, p, coord);
                probs[e] = x;
                mx = qs_max_f32(mx, x);
            }
            float sm = 0.0f;
            for (qs_u32 e = 0u; e < E; ++e) {
                const float ev = qs_exp_f32(probs[e] - mx);
                probs[e] = ev;
                sm += ev;
            }
            const float inv_sm = 1.0f / sm;
            for (qs_u32 e = 0u; e < E; ++e) {
                probs[e] *= inv_sm;
                coord.col_idx = e;
                coord.k_idx = 1u;
                sels[e] = probs[e] + Binding::eval_in(b, p, coord);
            }
        } else {
            // Sigmoid (0) or exact sqrt(softplus(z)) (2) computed directly in swappable hook.
            for (qs_u32 e = 0u; e < E; ++e) {
                coord.col_idx = e;
                coord.k_idx = 0u;
                const float pr = Binding::eval_in(b, p, coord);
                probs[e] = pr;
                coord.k_idx = 1u;
                sels[e] = pr + Binding::eval_in(b, p, coord);
            }
        }

        // Optional DeepSeek group-top-K mask (`n_group > 1 && topk_group < n_group`).
        const qs_u32 n_group = p.qs__op_n_group;
        const qs_u32 topk_group = p.qs__op_topk_group;
        if (n_group > 1u && n_group <= 64u && topk_group < n_group && (E % n_group) == 0u) {
            const qs_u32 gsize = E / n_group;
            float gscore[64];
            bool gkeep[64];
            for (qs_u32 g = 0u; g < n_group; ++g) {
                gkeep[g] = false;
                float top1 = neg_inf;
                float top2 = neg_inf;
                for (qs_u32 j = 0u; j < gsize; ++j) {
                    const float v = sels[g * gsize + j];
                    if (v > top1) {
                        top2 = top1;
                        top1 = v;
                    } else if (v > top2) {
                        top2 = v;
                    }
                }
                gscore[g] = (gsize >= 2u) ? (top1 + top2) : top1;
            }
            for (qs_u32 k = 0u; k < topk_group; ++k) {
                qs_u32 bg = 0u;
                bool found_g = false;
                float bv = neg_inf;
                for (qs_u32 g = 0u; g < n_group; ++g) {
                    const float gs = gscore[g];
                    if (!gkeep[g] && !qs_isnan_f32(gs) && (!found_g || gs > bv)) {
                        bv = gs;
                        bg = g;
                        found_g = true;
                    }
                }
                if (!found_g) {
                    for (qs_u32 g = 0u; g < n_group; ++g) {
                        if (!gkeep[g]) {
                            bg = g;
                            break;
                        }
                    }
                }
                bg = (bg < n_group) ? bg : ((k < n_group) ? k : 0u);
                gkeep[bg] = true;
            }
            for (qs_u32 g = 0u; g < n_group; ++g) {
                if (!gkeep[g]) {
                    for (qs_u32 j = 0u; j < gsize; ++j) {
                        sels[g * gsize + j] = neg_inf;
                    }
                }
            }
        }
    }

    template <typename Params>
    static QS_DEVICE QS_FORCEINLINE float route_weight(
        float pr,
        float w_sum,
        qs_u32 K,
        QS_PARAM_REF(Params) p
    ) {
        (void)K;
        const float denom = (p.qs__op_norm_topk_prob != 0u) ? (w_sum + 1e-20f) : 1.0f;
        const float clean = qs_isnan_f32(pr) ? 0.0f : pr;
        return (clean / denom) * p.qs__op_routed_scaling_factor;
    }
};

template <qs_u32 OpKind>
struct MoeRouterScatterDispatch;

// OpKind 0: Deterministic single-TG MoE top-K router + CSR counting sort (`E <= 512, K <= 16`).
// Grid: (1, 1, 1), TG: (1, 1, 1), smem_bytes = 8704.
template <>
struct MoeRouterScatterDispatch<0u> {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
        typedef typename Binding::in_t InNode;
        const qs_u32 tid = QS_HW_WARP_ID() * QS_HW_WARP_SIZE + QS_HW_LANE_ID();
        if (tid != 0u) return;

        const qs_u32 M = p.qs__op_m_rows;
        const qs_u32 E = p.qs__op_num_experts;
        const qs_u32 K = p.qs__op_top_k;
        if (E == 0u || E > 512u || K == 0u || K > 16u || K > E) return;

        QS_SHARED_PTR(qs_u32) counts = reinterpret_cast<QS_SHARED_PTR(qs_u32)>(smem);
        QS_SHARED_PTR(qs_u32) write_pos = counts + 512u;
        QS_SHARED_PTR(float) probs = reinterpret_cast<QS_SHARED_PTR(float)>(smem + 4096u);
        QS_SHARED_PTR(float) sels = probs + 512u;
        QS_SHARED_PTR(qs_u8) used = smem + 8192u;
        qs_u32 chosen[16];
        const float neg_inf = qs_neg_inf_f32();

        typename Binding::Coord coord;
        coord.row_idx = 0u;
        coord.col_idx = 0u;
        coord.k_idx = 0u;
        coord.batch_idx = M;
        coord.group_idx = K;
        coord.lane_idx = 0u;
        coord.warp_idx = 0u;
        coord.row_len = E;
        coord.head_idx = 0u;

        for (qs_u32 e = 0u; e < E; ++e) counts[e] = 0u;

        // Pass 1: score + select top-K per token + histogram counts.
        for (qs_u32 tok = 0u; tok < M; ++tok) {
            MoeRouterScorePolicy<InNode::kRouterMode>::template score_token<Binding>(tok, E, b, p, coord, probs, sels);
            for (qs_u32 e = 0u; e < E; ++e) used[e] = 0u;
            for (qs_u32 k = 0u; k < K; ++k) {
                qs_u32 best_e = 0u;
                bool found = false;
                float best_v = neg_inf;
                for (qs_u32 e = 0u; e < E; ++e) {
                    const float v = sels[e];
                    if (used[e] == 0u && !qs_isnan_f32(v) && (!found || v > best_v)) {
                        best_v = v;
                        best_e = e;
                        found = true;
                    }
                }
                if (!found) {
                    for (qs_u32 e = 0u; e < E; ++e) {
                        if (used[e] == 0u) {
                            best_e = e;
                            break;
                        }
                    }
                }
                best_e = (best_e < E) ? best_e : ((k < E) ? k : 0u);
                used[best_e] = 1u;
                counts[best_e] += 1u;
            }
        }

        // Prefix sum for expert_offsets[0..E].
        qs_u32 running = 0u;
        for (qs_u32 e = 0u; e < E; ++e) {
            b.qs__op_expert_offsets[e] = running;
            write_pos[e] = running;
            running += counts[e];
        }
        b.qs__op_expert_offsets[E] = running;

        // Pass 2: scatter into expert-grouped CSR order; route_weights stored via swappable eval_store.
        for (qs_u32 tok = 0u; tok < M; ++tok) {
            MoeRouterScorePolicy<InNode::kRouterMode>::template score_token<Binding>(tok, E, b, p, coord, probs, sels);
            for (qs_u32 e = 0u; e < E; ++e) used[e] = 0u;
            float w_sum = 0.0f;
            for (qs_u32 k = 0u; k < K; ++k) {
                qs_u32 best_e = 0u;
                bool found = false;
                float best_v = neg_inf;
                for (qs_u32 e = 0u; e < E; ++e) {
                    const float v = sels[e];
                    if (used[e] == 0u && !qs_isnan_f32(v) && (!found || v > best_v)) {
                        best_v = v;
                        best_e = e;
                        found = true;
                    }
                }
                if (!found) {
                    for (qs_u32 e = 0u; e < E; ++e) {
                        if (used[e] == 0u) {
                            best_e = e;
                            break;
                        }
                    }
                }
                best_e = (best_e < E) ? best_e : ((k < E) ? k : 0u);
                used[best_e] = 1u;
                chosen[k] = best_e;
                const float pr = probs[best_e];
                w_sum += qs_isnan_f32(pr) ? 0.0f : pr;
            }
            for (qs_u32 k = 0u; k < K; ++k) {
                const qs_u32 e = chosen[k];
                const qs_u32 pos = write_pos[e];
                write_pos[e] = pos + 1u;
                b.qs__op_token_indices[pos] = tok;
                b.qs__op_scatter_indices[pos] = tok;
                b.qs__op_tok_sorted_slots[(qs_u64)tok * (qs_u64)K + (qs_u64)k] = pos;
                const float wt = MoeRouterScorePolicy<InNode::kRouterMode>::route_weight(probs[e], w_sum, K, p);
                coord.row_idx = tok;
                coord.col_idx = pos;
                coord.k_idx = k;
                (void)Binding::eval_store(qs_f32_to_bits(wt), b, p, coord);
            }
        }

        // Fill identity down_token_indices / id_indices[0..M*K-1].
        const qs_u32 total_assign = M * K;
        for (qs_u32 i = 0u; i < total_assign; ++i) {
            b.qs__op_id_indices[i] = i;
        }
    }
};

// OpKind 1: Deterministic atomic-free weighted scatter-add (`ds41_weighted_scatter_add`).
// Grid: (ceil(d_dim / 256), m_rows, 1), TG: (256, 1, 1), zero smem.
template <>
struct MoeRouterScatterDispatch<1u> {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
        (void)smem;
        const qs_u32 tid = QS_HW_WARP_ID() * QS_HW_WARP_SIZE + QS_HW_LANE_ID();
        const qs_u32 d = QS_BLOCK_IDX_X() * 256u + tid;
        const qs_u32 m = QS_BLOCK_IDX_Y();
        const qs_u32 m_rows = p.qs__op_m_rows;
        const qs_u32 d_dim = p.qs__op_d_dim;
        const qs_u32 total_assign = p.qs__op_total_assign;
        if (d >= d_dim || m >= m_rows) return;

        typename Binding::Coord coord;
        coord.row_idx = m;
        coord.col_idx = d;
        coord.k_idx = 0u;
        coord.batch_idx = m_rows;
        coord.group_idx = total_assign;
        coord.lane_idx = tid & 31u;
        coord.warp_idx = tid >> 5u;
        coord.row_len = d_dim;
        coord.head_idx = 0u;

        float acc = 0.0f;
        for (qs_u32 a = 0u; a < total_assign; ++a) {
            if (b.qs__op_scatter_indices[a] == m) {
                coord.k_idx = a;
                const float val = Binding::eval_in(b, p, coord);
                acc = qs_fma(val, b.qs__op_route_weights[a], acc);
            }
        }
        (void)Binding::eval_store(acc, b, p, coord);
    }
};

// OpKind 2: 1-warp grouped low-rank linear projection (`ds41_grouped_woa`).
// Grid: (ol, og, m_rows), TG: (32, 1, 1), zero smem.
template <>
struct MoeRouterScatterDispatch<2u> {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
        (void)smem;
        const qs_u32 l_idx = QS_BLOCK_IDX_X();
        const qs_u32 g = QS_BLOCK_IDX_Y();
        const qs_u32 m = QS_BLOCK_IDX_Z();
        const qs_u32 m_rows = p.qs__op_m_rows;
        const qs_u32 og = p.qs__op_og;
        const qs_u32 ol = p.qs__op_ol;
        const qs_u32 group_in = p.qs__op_group_in;
        if (l_idx >= ol || g >= og || m >= m_rows) return;
        const qs_u32 lane = QS_HW_LANE_ID();
        if (lane >= 32u) return;

        typename Binding::Coord coord;
        coord.row_idx = m;
        coord.col_idx = l_idx;
        coord.k_idx = 0u;
        coord.batch_idx = og;
        coord.group_idx = ol;
        coord.lane_idx = lane;
        coord.warp_idx = 0u;
        coord.row_len = group_in;
        coord.head_idx = g;

        float acc = 0.0f;
        for (qs_u32 k = lane; k < group_in; k += 32u) {
            coord.k_idx = k;
            coord.warp_idx = 0u;
            const float xv = Binding::eval_in(b, p, coord);
            coord.warp_idx = 1u;
            const float wv = Binding::eval_in(b, p, coord);
            acc = qs_fma(xv, wv, acc);
        }
        acc = qs_simd32_sum_precise(acc);
        if (lane == 0u) {
            (void)Binding::eval_store(acc, b, p, coord);
        }
    }
};

// OpKind 3: Deterministic atomic-free fixed-order weighted gather-reduce (`moe_weighted_gather_reduce`).
// Computes `out[m, h] = bfloat(sum_{ki=0..top_k-1} tok_route_weights[m, ki] * float(moe_down_out[tok_sorted_slots[m, ki], h]))`
// in strict rank order `ki = 0..top_k-1` in FP32 with ZERO float atomics, rounding once to BF16.
// Grid: (ceil(d_dim / 256), m_rows, 1), TG: (256, 1, 1), zero smem.
template <>
struct MoeRouterScatterDispatch<3u> {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
        (void)smem;
        const qs_u32 tid = QS_HW_WARP_ID() * QS_HW_WARP_SIZE + QS_HW_LANE_ID();
        const qs_u32 h = QS_BLOCK_IDX_X() * 256u + tid;
        const qs_u32 m = QS_BLOCK_IDX_Y();
        const qs_u32 m_rows = p.qs__op_m_rows;
        const qs_u32 d_dim = p.qs__op_d_dim;
        const qs_u32 top_k = p.qs__op_top_k;
        const qs_u32 total_assign = p.qs__op_total_assign;
        if (h >= d_dim || m >= m_rows) return;

        typename Binding::Coord coord;
        coord.row_idx = m;
        coord.col_idx = h;
        coord.k_idx = 0u;
        coord.batch_idx = m_rows;
        coord.group_idx = top_k;
        coord.lane_idx = tid & 31u;
        coord.warp_idx = tid >> 5u;
        coord.row_len = d_dim;
        coord.head_idx = 0u;

        const qs_u64 tok_base = (qs_u64)m * (qs_u64)top_k;
        float acc = 0.0f;
        for (qs_u32 ki = 0u; ki < top_k; ++ki) {
            const qs_u32 slot = b.qs__op_tok_sorted_slots[tok_base + (qs_u64)ki];
            const float wt = b.qs__op_tok_route_weights[tok_base + (qs_u64)ki];
            if (slot < total_assign) {
                coord.k_idx = slot;
                const float val = Binding::eval_in(b, p, coord);
                acc = qs_fma(wt, val, acc);
            }
        }
        (void)Binding::eval_store(acc, b, p, coord);
    }
};

struct MoeRouterScatterCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
        typedef typename Binding::store_t StoreNode;
        MoeRouterScatterDispatch<StoreNode::kMoeOp>::template run<Binding>(b, p, nullptr QS_METAL_MIN_PASS_ATTRS);
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
        typedef typename Binding::store_t StoreNode;
        MoeRouterScatterDispatch<StoreNode::kMoeOp>::template run<Binding>(b, p, smem QS_METAL_MIN_PASS_ATTRS);
    }
};

} // namespace qs_cores

namespace qs_hooks {

struct Wave2Q4MoeProbScoreHook {
    enum { kRouterMode = 0u };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u64 off = (qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        return qs_bf16_to_f32(ctx.qs__op_probs[off]);
    }
};

struct Wave2Ds41MoeScoreHook {
    enum { kRouterMode = 1u };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        if (ctx.k_idx != 0u) {
            return (ctx.qs__op_has_bias != 0u) ? ctx.qs__op_router_bias[ctx.col_idx] : 0.0f;
        }
        const qs_u64 off = (qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        const float x = qs_bf16_to_f32(ctx.qs__op_router_bf16[off]);
        if (ctx.qs__op_scoring_mode == 0u) {
            return 1.0f / (1.0f + qs_exp_f32(-x));
        }
        if (ctx.qs__op_scoring_mode == 1u) {
            return x;
        }
        // Exact DeepSeek-V4.1 sqrt(softplus(z)) with 2*atanh(y/(2+y)) series for y < 0.25.
        const float y = qs_exp_f32(-qs_fabs(x));
        const float lt = y / (2.0f + y);
        const float lt2 = lt * lt;
        const float lp = (y < 0.25f)
            ? 2.0f * lt * (1.0f + lt2 * (1.0f / 3.0f + lt2 * (0.2f + lt2 * (1.0f / 7.0f + lt2 * (1.0f / 9.0f + lt2 * (1.0f / 11.0f))))))
            : qs_log_f32(1.0f + y);
        return qs_sqrt_precise_f32(qs_max_f32(x, 0.0f) + lp);
    }
};

struct Wave2MoeCsrStoreHook {
    enum { kMoeOp = 0u };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(qs_u32 wt_bits, QS_CONST_REF(CtxT) ctx) {
        const float wt = qs_bits_to_f32(wt_bits);
        ctx.qs__op_route_weights[ctx.col_idx] = wt;
        const qs_u64 tok_slot = (qs_u64)ctx.row_idx * (qs_u64)ctx.group_idx + (qs_u64)ctx.k_idx;
        ctx.qs__op_tok_route_weights[tok_slot] = wt;
        return wt;
    }
};

struct Wave2WeightedScatterLoadF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_down_grp[(qs_u64)ctx.k_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx]);
    }
};

struct Wave2WeightedScatterStoreF32 {
    enum { kMoeOp = 1u };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float acc, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_out_f32[(qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx] = acc;
        return acc;
    }
};

struct Wave2GroupedWoaLoadF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        if (ctx.warp_idx == 0u) {
            const qs_u64 x_base = ((qs_u64)ctx.row_idx * (qs_u64)ctx.batch_idx + (qs_u64)ctx.head_idx) * (qs_u64)ctx.row_len;
            return qs_bf16_to_f32(ctx.qs__op_o_heads[x_base + (qs_u64)ctx.k_idx]);
        }
        const qs_u64 w_base = ((qs_u64)ctx.head_idx * (qs_u64)ctx.group_idx + (qs_u64)ctx.col_idx) * (qs_u64)ctx.row_len;
        return qs_bf16_to_f32(ctx.qs__op_wo_a[w_base + (qs_u64)ctx.k_idx]);
    }
};

struct Wave2GroupedWoaStoreBf16 {
    enum { kMoeOp = 2u };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float acc, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(acc);
        ctx.qs__op_o_lora[((qs_u64)ctx.row_idx * (qs_u64)ctx.batch_idx + (qs_u64)ctx.head_idx) * (qs_u64)ctx.group_idx + (qs_u64)ctx.col_idx] = out;
        return out;
    }
};

struct Wave2MoeWeightedGatherLoadF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_moe_down_out[(qs_u64)ctx.k_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx]);
    }
};

struct Wave2MoeWeightedGatherStoreBf16 {
    enum { kMoeOp = 3u };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float acc, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(acc);
        ctx.qs__op_out_bf16[(qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx] = out;
        return out;
    }
};

} // namespace qs_hooks
