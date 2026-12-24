// SPDX-License-Identifier: Apache-2.0
// Portable C++14 Wave 2B Sequence Conv / Block-Pool / Attention KGDAG Core (`SeqPoolConvAttnCore`)
// plus swappable window, mask, and score hooks (Metal MSL, CUDA/NVPTX, AMD HIP, Host).
// Covers `q4_gdn_causal_conv1d_silu`, `q4_qsa_mean_pool`, `ds41_compress2x_mean`,
// `ds41_compress2x_kv`, `q4_masked_sdpa_bf16`, and `ds41_chunked_mla_attn`.
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

namespace qs_cores {

template <qs_u32 OpKind>
struct SeqPoolConvAttnDispatch;

// OpKind 0: Depthwise causal Conv1D + SiLU + rolling conv_state update (`q4_gdn_causal_conv1d_silu`).
// Grid: (ceil(conv_dim / 128), max(s_len, k_conv - 1), 1), TG: (128, 1, 1).
template <>
struct SeqPoolConvAttnDispatch<0u> {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
        const qs_u32 tid = QS_HW_WARP_ID() * QS_HW_WARP_SIZE + QS_HW_LANE_ID();
        const qs_u32 c = QS_BLOCK_IDX_X() * 128u + tid;
        const qs_u32 t = QS_BLOCK_IDX_Y();
        const qs_u32 s_len = p.qs__op_s_len;
        const qs_u32 conv_dim = p.qs__op_conv_dim;
        const qs_u32 k_conv = p.qs__op_k_conv;
        if (c >= conv_dim || k_conv < 2u || k_conv > 8u) return;
        const qs_u32 state_len = k_conv - 1u;

        typename Binding::Coord coord;
        coord.row_idx = t;
        coord.col_idx = c;
        coord.k_idx = 0u;
        coord.batch_idx = s_len;
        coord.group_idx = k_conv;
        coord.lane_idx = tid & 31u;
        coord.warp_idx = 0u;
        coord.row_len = conv_dim;
        coord.head_idx = state_len;

        if (t < s_len) {
            float acc = 0.0f;
            for (qs_u32 k = 0u; k < k_conv; ++k) {
                coord.warp_idx = 0u;
                coord.k_idx = t + k;
                const float xv = Binding::eval_in(b, p, coord);
                coord.warp_idx = 1u;
                coord.k_idx = k;
                const float wv = Binding::eval_in(b, p, coord);
                acc = qs_fma(xv, wv, acc);
            }
            coord.warp_idx = 0u;
            (void)Binding::eval_store(qs_silu_precise_f32(acc), b, p, coord);
        }
        if (t < state_len) {
            coord.warp_idx = 0u;
            coord.k_idx = s_len + t;
            const float sv = Binding::eval_in(b, p, coord);
            coord.warp_idx = 1u;
            (void)Binding::eval_store(sv, b, p, coord);
        }
    }
};

// OpKind 1: Block mean-pool over variable `blk_size` (`q4_qsa_mean_pool`).
// Grid: (ceil((nb - b_start) * d_idx / 256), 1, 1), TG: (256, 1, 1).
template <>
struct SeqPoolConvAttnDispatch<1u> {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
        const qs_u32 nb = p.qs__op_nb;
        const qs_u32 b_start = p.qs__op_b_start;
        const qs_u32 d_idx = p.qs__op_d_idx;
        if (nb <= b_start || d_idx == 0u) return;
        const qs_u32 n_upd = nb - b_start;
        const qs_u32 tid = QS_HW_WARP_ID() * QS_HW_WARP_SIZE + QS_HW_LANE_ID();
        const qs_u64 gid64 = (qs_u64)QS_BLOCK_IDX_X() * 256ull + (qs_u64)tid;
        if (gid64 >= (qs_u64)n_upd * (qs_u64)d_idx) return;
        const qs_u32 gid = (qs_u32)gid64;
        const qs_u32 blk = b_start + (gid / d_idx);
        const qs_u32 d = gid % d_idx;
        const qs_u32 t0 = blk * p.qs__op_blk_size;
        const qs_u32 t1 = qs_min_u32(t0 + p.qs__op_blk_size, p.qs__op_kv_len);

        typename Binding::Coord coord;
        coord.row_idx = t0;
        coord.col_idx = d;
        coord.k_idx = 0u;
        coord.batch_idx = nb;
        coord.group_idx = p.qs__op_blk_size;
        coord.lane_idx = tid & 31u;
        coord.warp_idx = 0u;
        coord.row_len = d_idx;
        coord.head_idx = blk;

        float sum = 0.0f;
        for (qs_u32 t = t0; t < t1; ++t) {
            coord.row_idx = t;
            sum += Binding::eval_in(b, p, coord);
        }
        const float cnt = (float)qs_max_u32(1u, t1 - t0);
        coord.row_idx = blk;
        (void)Binding::eval_store(sum / cnt, b, p, coord);
    }
};

// OpKind 2: 2x pair mean compress (`ds41_compress2x_mean`).
// Grid: (ceil((g_end - g_start) * dim / 256), 1, 1), TG: (256, 1, 1).
template <>
struct SeqPoolConvAttnDispatch<2u> {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
        const qs_u32 g_start = p.qs__op_g_start;
        const qs_u32 g_end = p.qs__op_g_end;
        const qs_u32 dim = p.qs__op_dim;
        if (g_end <= g_start || dim == 0u) return;
        const qs_u32 n_g = g_end - g_start;
        const qs_u32 tid = QS_HW_WARP_ID() * QS_HW_WARP_SIZE + QS_HW_LANE_ID();
        const qs_u64 gid64 = (qs_u64)QS_BLOCK_IDX_X() * 256ull + (qs_u64)tid;
        if (gid64 >= (qs_u64)n_g * (qs_u64)dim) return;
        const qs_u32 gid = (qs_u32)gid64;
        const qs_u32 g = g_start + (gid / dim);
        const qs_u32 c = gid % dim;

        typename Binding::Coord coord;
        coord.col_idx = c;
        coord.k_idx = 0u;
        coord.batch_idx = g_end;
        coord.group_idx = g_start;
        coord.lane_idx = tid & 31u;
        coord.warp_idx = 0u;
        coord.row_len = dim;
        coord.head_idx = g;

        coord.row_idx = 2u * g;
        const float v0 = Binding::eval_in(b, p, coord);
        coord.row_idx = 2u * g + 1u;
        const float v1 = Binding::eval_in(b, p, coord);
        coord.row_idx = g;
        (void)Binding::eval_store(0.5f * (v0 + v1), b, p, coord);
    }
};

// OpKind 3: 1-warp 2x gated KV compression + RMSNorm + 2x PE mean (`ds41_compress2x_kv`).
// Grid: (g_end - g_start, 1, 1), TG: (32, 1, 1).
template <>
struct SeqPoolConvAttnDispatch<3u> {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
        const qs_u32 g = p.qs__op_g_start + QS_BLOCK_IDX_X();
        const qs_u32 kvr = p.qs__op_kvr;
        const qs_u32 dr = p.qs__op_dr;
        if (g >= p.qs__op_g_end || kvr == 0u) return;
        const qs_u32 lane = QS_HW_LANE_ID();
        if (lane >= 32u) return;

        typename Binding::Coord coord;
        coord.row_idx = g;
        coord.col_idx = 0u;
        coord.k_idx = 0u;
        coord.batch_idx = kvr;
        coord.group_idx = dr;
        coord.lane_idx = lane;
        coord.warp_idx = 0u;
        coord.row_len = kvr;
        coord.head_idx = 0u;

        float sq = 0.0f;
        for (qs_u32 c = lane; c < kvr; c += 32u) {
            coord.col_idx = c;
            const float v = Binding::eval_in(b, p, coord);
            sq = qs_fma(v, v, sq);
        }
        sq = qs_simd32_sum_precise(sq);
        const float inv_rms = qs_rsqrt_precise(sq / (float)kvr + p.qs__op_eps);

        for (qs_u32 c = lane; c < kvr; c += 32u) {
            coord.col_idx = c;
            const float v = Binding::eval_in(b, p, coord);
            (void)Binding::eval_store(v * inv_rms, b, p, coord);
        }

        coord.warp_idx = 1u;
        coord.row_len = dr;
        for (qs_u32 c = lane; c < dr; c += 32u) {
            coord.col_idx = c;
            const float pe_v = Binding::eval_in(b, p, coord);
            (void)Binding::eval_store(pe_v, b, p, coord);
        }
    }
};

// OpKind 4: 1-warp GQA SDPA with explicit [SQ, SK] u8 visibility mask (`q4_masked_sdpa_bf16`).
// Grid: (SQ, HQ, 1), TG: (32, 1, 1). Supports d_head multiple of 32 up to 256.
template <>
struct SeqPoolConvAttnDispatch<4u> {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
        const qs_u32 s = QS_BLOCK_IDX_X();
        const qs_u32 hq = QS_BLOCK_IDX_Y();
        const qs_u32 n_hq = p.qs__op_hq;
        const qs_u32 n_hkv = p.qs__op_hkv;
        const qs_u32 sq = p.qs__op_sq;
        const qs_u32 sk = p.qs__op_sk;
        const qs_u32 d_head = p.qs__op_d_head;
        if (s >= sq || hq >= n_hq || n_hkv == 0u) return;
        const qs_u32 lane = QS_HW_LANE_ID();
        if (lane >= 32u) return;
        const qs_u32 d_per_lane = d_head / 32u;
        if (d_per_lane == 0u || d_per_lane > 8u) return;
        const qs_u32 gqa = n_hq / n_hkv;
        const qs_u32 hk = (gqa > 0u) ? (hq / gqa) : 0u;
        const qs_u32 d_base = lane * d_per_lane;

        typename Binding::Coord coord;
        coord.row_idx = s;
        coord.col_idx = 0u;
        coord.k_idx = 0u;
        coord.batch_idx = sq;
        coord.group_idx = sk;
        coord.lane_idx = lane;
        coord.warp_idx = 0u;
        coord.row_len = d_head;
        coord.head_idx = hq;

        float q_reg[8];
        float o_reg[8];
        for (qs_u32 i = 0u; i < d_per_lane; ++i) {
            coord.col_idx = d_base + i;
            q_reg[i] = Binding::eval_in(b, p, coord);
            o_reg[i] = 0.0f;
        }

        const float neg_inf = qs_neg_inf_f32();
        float m = neg_inf;
        float l = 0.0f;

        for (qs_u32 kp = 0u; kp < sk; ++kp) {
            coord.warp_idx = 1u;
            coord.k_idx = kp;
            if (Binding::eval_in(b, p, coord) == 0.0f) continue;

            coord.head_idx = hk;
            coord.warp_idx = 2u;
            float dot = 0.0f;
            for (qs_u32 i = 0u; i < d_per_lane; ++i) {
                coord.col_idx = d_base + i;
                dot = qs_fma(q_reg[i], Binding::eval_in(b, p, coord), dot);
            }
            dot = qs_simd32_sum_precise(dot) * p.qs__op_scale;
            const float nm = qs_max_f32(m, dot);
            const float e1 = (m == neg_inf) ? 0.0f : qs_exp_precise_f32(m - nm);
            const float e2 = qs_exp_precise_f32(dot - nm);
            l = l * e1 + e2;

            coord.warp_idx = 3u;
            for (qs_u32 i = 0u; i < d_per_lane; ++i) {
                coord.col_idx = d_base + i;
                o_reg[i] = o_reg[i] * e1 + e2 * Binding::eval_in(b, p, coord);
            }
            m = nm;
        }

        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        coord.head_idx = hq;
        coord.warp_idx = 0u;
        for (qs_u32 i = 0u; i < d_per_lane; ++i) {
            coord.col_idx = d_base + i;
            (void)Binding::eval_store(o_reg[i] * inv_l, b, p, coord);
        }
    }
};

// OpKind 5: 1-warp register-chunked MLA absorbed attention (`ds41_chunked_mla_attn`).
// Supports dense causal, DSA top-K sparse gather, and ratio=2 compressed + unpaired odd-tail.
// Grid: (L_b, H, 1), TG: (32, 1, 1). Supports kvr <= 512, dr <= 128.
template <>
struct SeqPoolConvAttnDispatch<5u> {
    template <typename Binding, typename Bindings, typename Params, typename CoordT>
    static QS_DEVICE QS_FORCEINLINE void attend_pair(
        qs_u32 kv_pos,
        bool is_raw,
        qs_u32 lane,
        qs_u32 kvr,
        qs_u32 dr,
        qs_u32 kvr_per_lane,
        qs_u32 dr_per_lane,
        float scale,
#if defined(__METAL_VERSION__)
        const thread float (&q_lat)[16],
        const thread float (&q_rot)[4],
        thread float (&o_acc)[16],
        thread float& max_s,
        thread float& sum_e,
#else
        const float (&q_lat)[16],
        const float (&q_rot)[4],
        float (&o_acc)[16],
        float& max_s,
        float& sum_e,
#endif
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        CoordT coord
    ) {
        const float neg_inf = qs_neg_inf_f32();
        float dot = 0.0f;
        coord.k_idx = kv_pos;
        coord.warp_idx = is_raw ? 4u : 2u;
        for (qs_u32 i = 0u; i < kvr_per_lane; ++i) {
            const qs_u32 c = lane + i * 32u;
            if (c < kvr) {
                coord.col_idx = c;
                dot = qs_fma(q_lat[i], Binding::eval_in(b, p, coord), dot);
            }
        }
        coord.warp_idx = is_raw ? 5u : 3u;
        for (qs_u32 i = 0u; i < dr_per_lane; ++i) {
            const qs_u32 c = lane + i * 32u;
            if (c < dr) {
                coord.col_idx = c;
                dot = qs_fma(q_rot[i], Binding::eval_in(b, p, coord), dot);
            }
        }
        dot = qs_simd32_sum_precise(dot) * scale;
        const float nm = qs_max_f32(max_s, dot);
        const float e1 = (max_s == neg_inf) ? 0.0f : qs_exp_f32(max_s - nm);
        const float e2 = qs_exp_f32(dot - nm);
        sum_e = sum_e * e1 + e2;

        coord.warp_idx = is_raw ? 4u : 2u;
        for (qs_u32 i = 0u; i < kvr_per_lane; ++i) {
            const qs_u32 c = lane + i * 32u;
            float vv = 0.0f;
            if (c < kvr) {
                coord.col_idx = c;
                vv = Binding::eval_in(b, p, coord);
            }
            o_acc[i] = o_acc[i] * e1 + e2 * vv;
        }
        max_s = nm;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
        const qs_u32 r = QS_BLOCK_IDX_X();
        const qs_u32 h = QS_BLOCK_IDX_Y();
        const qs_u32 n_heads = p.qs__op_n_heads;
        const qs_u32 l_b = p.qs__op_l_b;
        const qs_u32 kvr = p.qs__op_kvr;
        const qs_u32 dr = p.qs__op_dr;
        if (r >= l_b || h >= n_heads) return;
        const qs_u32 lane = QS_HW_LANE_ID();
        if (lane >= 32u) return;

        const qs_u32 kvr_per_lane = (kvr + 31u) / 32u;
        const qs_u32 dr_per_lane = (dr + 31u) / 32u;
        if (kvr_per_lane > 16u || dr_per_lane > 4u) return;

        const qs_u32 m_row = p.qs__op_row_off + r;
        const qs_u32 q_pos = p.qs__op_pos_off + r;

        typename Binding::Coord coord;
        coord.row_idx = m_row;
        coord.col_idx = 0u;
        coord.k_idx = 0u;
        coord.batch_idx = n_heads;
        coord.group_idx = dr;
        coord.lane_idx = lane;
        coord.warp_idx = 0u;
        coord.row_len = kvr;
        coord.head_idx = h;

        float q_lat[16];
        float o_acc[16];
        float q_rot[4];
        coord.warp_idx = 0u;
        for (qs_u32 i = 0u; i < kvr_per_lane; ++i) {
            const qs_u32 c = lane + i * 32u;
            coord.col_idx = c;
            q_lat[i] = (c < kvr) ? Binding::eval_in(b, p, coord) : 0.0f;
            o_acc[i] = 0.0f;
        }
        coord.warp_idx = 1u;
        for (qs_u32 i = 0u; i < dr_per_lane; ++i) {
            const qs_u32 c = lane + i * 32u;
            coord.col_idx = c;
            q_rot[i] = (c < dr) ? Binding::eval_in(b, p, coord) : 0.0f;
        }

        float max_s = qs_neg_inf_f32();
        float sum_e = 0.0f;

        if (p.qs__op_use_topk != 0u) {
            for (qs_u32 bi = 0u; bi < p.qs__op_ktop; ++bi) {
                const qs_i32 bid = b.qs__op_topk_ids[(qs_u64)r * (qs_u64)p.qs__op_ktop + (qs_u64)bi];
                if (bid < 0) continue;
                const qs_u32 k = (qs_u32)bid;
                if (k >= p.qs__op_kv_len) continue;
                attend_pair<Binding>(k, false, lane, kvr, dr, kvr_per_lane, dr_per_lane, p.qs__op_scale, q_lat, q_rot, o_acc, max_s, sum_e, b, p, coord);
            }
            if (p.qs__op_ratio == 2u && ((q_pos & 1u) == 0u)) {
                attend_pair<Binding>(q_pos, true, lane, kvr, dr, kvr_per_lane, dr_per_lane, p.qs__op_scale, q_lat, q_rot, o_acc, max_s, sum_e, b, p, coord);
            }
        } else {
            const qs_u32 k_end = (p.qs__op_ratio == 2u)
                ? qs_min_u32((q_pos + 1u) / 2u, p.qs__op_kv_len)
                : qs_min_u32(q_pos + 1u, p.qs__op_kv_len);
            for (qs_u32 k = 0u; k < k_end; ++k) {
                attend_pair<Binding>(k, false, lane, kvr, dr, kvr_per_lane, dr_per_lane, p.qs__op_scale, q_lat, q_rot, o_acc, max_s, sum_e, b, p, coord);
            }
            if (p.qs__op_ratio == 2u && ((q_pos & 1u) == 0u)) {
                attend_pair<Binding>(q_pos, true, lane, kvr, dr, kvr_per_lane, dr_per_lane, p.qs__op_scale, q_lat, q_rot, o_acc, max_s, sum_e, b, p, coord);
            }
        }

        const float inv_l = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        for (qs_u32 i = 0u; i < kvr_per_lane; ++i) {
            const qs_u32 c = lane + i * 32u;
            if (c < kvr) {
                coord.col_idx = c;
                (void)Binding::eval_store(o_acc[i] * inv_l, b, p, coord);
            }
        }
    }
};

struct SeqPoolConvAttnCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
        typedef typename Binding::store_t StoreNode;
        SeqPoolConvAttnDispatch<StoreNode::kSeqOp>::template run<Binding>(b, p QS_METAL_MIN_PASS_ATTRS);
    }
};

} // namespace qs_cores

namespace qs_hooks {

struct Wave2GdnCausalConvLoadF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        if (ctx.warp_idx == 1u) {
            const qs_u64 wb = (qs_u64)ctx.col_idx * (qs_u64)ctx.group_idx;
            return qs_bf16_to_f32(ctx.qs__op_conv_w[wb + (qs_u64)ctx.k_idx]);
        }
        const qs_u32 state_len = ctx.head_idx;
        if (ctx.k_idx < state_len) {
            if (ctx.qs__op_has_prev == 0u) return 0.0f;
            return qs_bf16_to_f32(ctx.qs__op_prev_state[(qs_u64)ctx.k_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx]);
        }
        return qs_bf16_to_f32(ctx.qs__op_qkv_in[(qs_u64)(ctx.k_idx - state_len) * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx]);
    }
};

struct Wave2GdnCausalConvTeeStoreBf16 {
    enum { kSeqOp = 0u };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        const qs_u64 off = (qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        if (ctx.warp_idx == 0u) {
            ctx.qs__op_conv_out[off] = out;
        } else {
            ctx.qs__op_next_state[off] = out;
        }
        return out;
    }
};

struct Wave2SeqRowLoadF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_raw_in[(qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx]);
    }
};

struct Wave2QsaMeanPoolStoreBf16 {
    enum { kSeqOp = 1u };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_pool_out[(qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx] = out;
        return out;
    }
};

struct Wave2Compress2xMeanStoreBf16 {
    enum { kSeqOp = 2u };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_comp_out[(qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx] = out;
        return out;
    }
};

struct Wave2Compress2xKvLoadF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 p0 = 2u * ctx.row_idx;
        const qs_u32 p1 = p0 + 1u;
        if (ctx.warp_idx == 0u) {
            const qs_u64 off0 = (qs_u64)p0 * (qs_u64)ctx.batch_idx + (qs_u64)ctx.col_idx;
            const qs_u64 off1 = (qs_u64)p1 * (qs_u64)ctx.batch_idx + (qs_u64)ctx.col_idx;
            float w0 = 0.5f;
            if (ctx.qs__op_has_gate != 0u) {
                const float g0 = qs_bf16_to_f32(ctx.qs__op_raw_gate[off0]);
                const float g1 = qs_bf16_to_f32(ctx.qs__op_raw_gate[off1]);
                w0 = 1.0f / (1.0f + qs_exp_f32(g1 - g0));
            }
            const float w1 = 1.0f - w0;
            return w0 * qs_bf16_to_f32(ctx.qs__op_raw_kv[off0]) + w1 * qs_bf16_to_f32(ctx.qs__op_raw_kv[off1]);
        }
        const qs_u64 pe0 = (qs_u64)p0 * (qs_u64)ctx.group_idx + (qs_u64)ctx.col_idx;
        const qs_u64 pe1 = (qs_u64)p1 * (qs_u64)ctx.group_idx + (qs_u64)ctx.col_idx;
        return 0.5f * (qs_bf16_to_f32(ctx.qs__op_raw_pe[pe0]) + qs_bf16_to_f32(ctx.qs__op_raw_pe[pe1]));
    }
};

struct Wave2Compress2xKvTeeStoreBf16 {
    enum { kSeqOp = 3u };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        if (ctx.warp_idx == 0u) {
            const qs_bf16 out = qs_f32_to_bf16_rne(v * qs_bf16_to_f32(ctx.qs__op_comp_norm[ctx.col_idx]));
            ctx.qs__op_comp_kv[(qs_u64)ctx.row_idx * (qs_u64)ctx.batch_idx + (qs_u64)ctx.col_idx] = out;
            return out;
        }
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_comp_pe[(qs_u64)ctx.row_idx * (qs_u64)ctx.group_idx + (qs_u64)ctx.col_idx] = out;
        return out;
    }
};

struct Wave2MaskedSdpaLoadF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        if (ctx.warp_idx == 0u) {
            const qs_u64 q_off = ((qs_u64)ctx.head_idx * (qs_u64)ctx.batch_idx + (qs_u64)ctx.row_idx) * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
            return qs_bf16_to_f32(ctx.qs__op_q_buf[q_off]);
        }
        if (ctx.warp_idx == 1u) {
            return (ctx.qs__op_mask_buf[(qs_u64)ctx.row_idx * (qs_u64)ctx.group_idx + (qs_u64)ctx.k_idx] != 0u) ? 1.0f : 0.0f;
        }
        const qs_u64 kv_off = ((qs_u64)ctx.head_idx * (qs_u64)ctx.group_idx + (qs_u64)ctx.k_idx) * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        if (ctx.warp_idx == 2u) {
            return qs_bf16_to_f32(ctx.qs__op_k_buf[kv_off]);
        }
        return qs_bf16_to_f32(ctx.qs__op_v_buf[kv_off]);
    }
};

struct Wave2MaskedSdpaStoreBf16 {
    enum { kSeqOp = 4u };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        const qs_u64 off = ((qs_u64)ctx.head_idx * (qs_u64)ctx.batch_idx + (qs_u64)ctx.row_idx) * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        ctx.qs__op_out_buf[off] = out;
        return out;
    }
};

struct Wave2ChunkedMlaLoadF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        if (ctx.warp_idx == 0u) {
            const qs_u64 off = ((qs_u64)ctx.row_idx * (qs_u64)ctx.batch_idx + (qs_u64)ctx.head_idx) * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
            return qs_bf16_to_f32(ctx.qs__op_q_absorb[off]);
        }
        if (ctx.warp_idx == 1u) {
            const qs_u64 off = ((qs_u64)ctx.row_idx * (qs_u64)ctx.batch_idx + (qs_u64)ctx.head_idx) * (qs_u64)ctx.group_idx + (qs_u64)ctx.col_idx;
            return qs_bf16_to_f32(ctx.qs__op_q_pe[off]);
        }
        if (ctx.warp_idx == 2u) {
            return qs_bf16_to_f32(ctx.qs__op_src_kv[(qs_u64)ctx.k_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx]);
        }
        if (ctx.warp_idx == 3u) {
            return qs_bf16_to_f32(ctx.qs__op_src_pe[(qs_u64)ctx.k_idx * (qs_u64)ctx.group_idx + (qs_u64)ctx.col_idx]);
        }
        if (ctx.warp_idx == 4u) {
            return qs_bf16_to_f32(ctx.qs__op_raw_kv[(qs_u64)ctx.k_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx]);
        }
        return qs_bf16_to_f32(ctx.qs__op_raw_pe[(qs_u64)ctx.k_idx * (qs_u64)ctx.group_idx + (qs_u64)ctx.col_idx]);
    }
};

struct Wave2ChunkedMlaStoreBf16 {
    enum { kSeqOp = 5u };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        const qs_u64 off = ((qs_u64)ctx.row_idx * (qs_u64)ctx.batch_idx + (qs_u64)ctx.head_idx) * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        ctx.qs__op_o_lat[off] = out;
        return out;
    }
};

} // namespace qs_hooks
