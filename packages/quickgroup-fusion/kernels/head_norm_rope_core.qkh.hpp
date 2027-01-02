// SPDX-License-Identifier: Apache-2.0
// Portable C++14 HeadNormRopeCore (DRF-05, DRF-06) and IdxQNormRopeCore (ATT-02) plus hooks.
// Zero duplicated params: core passes `(seq_len, hq, hkv, head_dim)` through `Coord` fields
// `(k_idx, group_idx, warp_idx, row_len)`. Hooks are templated on narrowed `CtxT` (zero `#ifdef` guards).
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

namespace qs_cores {

template <typename CoordT>
static QS_DEVICE QS_FORCEINLINE CoordT qs_make_head_coord(
    qs_u32 row_idx,
    qs_u32 col_idx,
    qs_u32 k_idx,
    qs_u32 batch_idx,
    qs_u32 group_idx,
    qs_u32 lane_idx,
    qs_u32 warp_idx,
    qs_u32 row_len,
    qs_u32 head_idx
) {
    CoordT c;
    c.row_idx = row_idx;
    c.col_idx = col_idx;
    c.k_idx = k_idx;
    c.batch_idx = batch_idx;
    c.group_idx = group_idx;
    c.lane_idx = lane_idx;
    c.warp_idx = warp_idx;
    c.row_len = row_len;
    c.head_idx = head_idx;
    return c;
}

/// 1 simdgroup (32 lanes) per (token `t`, head `gh`) head RMSNorm + RoPE + V pass-through.
/// Grid: `(32, seq_len, batch * (hq + 2 * hkv))`, TG: `(32, 1, 1)`.
/// Supports QKV solo/batch (DRF-05) and KV-only seq/posarr/unified/ring modes (DRF-06, hq=0).
/// Compile-time policy tags on `Binding::store_t::node_t` (`kKvOnly`, `kTradZeroOnly`, `kPosMode`)
/// eliminate dead branches, runtime `bgh / nh` udiv on KV-only rows, and per-store head branches.
struct HeadNormRopeCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_ATTRS
    ) {
        typedef typename Binding::Coord Coord;
        typedef typename Binding::store_t StoreNode;
        const qs_u32 lane = QS_THREAD_IDX_X();
        const qs_u32 t = QS_BLOCK_IDX_Y();
        const qs_u32 bgh = QS_BLOCK_IDX_Z();
        const qs_u32 hq = StoreNode::kKvOnly ? 0u : ((StoreNode::kStaticHq != 0u) ? (qs_u32)StoreNode::kStaticHq : p.qs__op_hq);
        const qs_u32 hkv = (StoreNode::kStaticHkv != 0u) ? (qs_u32)StoreNode::kStaticHkv : p.qs__op_hkv;
        const qs_u32 seq_len = p.qs__op_seq_len;
        const qs_u32 head_dim = (StoreNode::kStaticHeadDim != 0u) ? (qs_u32)StoreNode::kStaticHeadDim : p.qs__op_head_dim;
        const qs_u32 nh = hq + 2u * hkv;
        const qs_u32 bi = StoreNode::kKvOnly ? 0u : (bgh / nh);
        const qs_u32 gh = StoreNode::kKvOnly ? bgh : (bgh - bi * nh);

        // V heads pass through directly without norm or RoPE.
        if (gh >= hq + hkv) {
            for (qs_u32 i = lane; i < head_dim; i += 32u) {
                const Coord coord = qs_make_head_coord<Coord>(t, i, seq_len, bi, hq, lane, hkv, head_dim, gh);
                const float v = Binding::eval_in(b, p, coord);
                (void)Binding::eval_store(v, b, p, coord);
            }
            return;
        }

        const qs_u32 is_q = StoreNode::kKvOnly ? 0u : ((gh < hq) ? 1u : 0u);
        float ss = 0.0f;
        for (qs_u32 i = lane; i < head_dim; i += 32u) {
            const Coord coord = qs_make_head_coord<Coord>(t, i, seq_len, bi, hq, lane, hkv, head_dim, gh);
            const float v = Binding::eval_in(b, p, coord);
            ss += v * v;
        }
        ss = qs_simd_sum_fast(ss);
        const float inv = qs_rsqrt_f32((StoreNode::kStaticHeadDim == 128u ? (ss * (1.0f / 128.0f)) : (StoreNode::kStaticHeadDim == 256u ? (ss * (1.0f / 256.0f)) : (ss / (float)head_dim))) + p.qs__op_eps);
        qs_i32 pos_i;
        if (StoreNode::kPosMode == 1) {
            pos_i = b.qs__op_pos_arr[t];
        } else if (StoreNode::kPosMode == 0) {
            pos_i = b.qs__op_pos_arr[bi] + (qs_i32)t;
        } else {
            pos_i = (p.qs__op_pos_is_array != 0u)
                ? b.qs__op_pos_arr[t]
                : (b.qs__op_pos_arr[bi] + (qs_i32)t);
        }
        const float pos = (float)pos_i;
        const float log_theta = p.qs__op_log_theta;
        const qs_u32 half_d = head_dim >> 1u;

        if (StoreNode::kTradZeroOnly || p.qs__op_trad == 0u) {
            if (!StoreNode::kKvOnly && is_q != 0u) {
                for (qs_u32 i = lane; i < half_d; i += 32u) {
                    const Coord c0 = qs_make_head_coord<Coord>(t, i, seq_len, bi, hq, lane, hkv, head_dim, gh);
                    const Coord c1 = qs_make_head_coord<Coord>(t, i + half_d, seq_len, bi, hq, lane, hkv, head_dim, gh);
                    const float nw0 = qs_f32_from_bf16_hw(b.qs__op_q_norm[i]);
                    const float nw1 = qs_f32_from_bf16_hw(b.qs__op_q_norm[i + half_d]);
                    const float a = Binding::eval_in(b, p, c0) * inv * nw0;
                    const float bv = Binding::eval_in(b, p, c1) * inv * nw1;
                    const float freq = qs_exp_f32(-log_theta * (StoreNode::kStaticHeadDim == 128u ? ((float)i * (1.0f / 64.0f)) : (StoreNode::kStaticHeadDim == 256u ? ((float)i * (1.0f / 128.0f)) : (2.0f * (float)i / (float)head_dim))));
                    const float ang = pos * freq;
                    const float ca = qs_cos_f32(ang);
                    const float sa = qs_sin_f32(ang);
                    (void)Binding::eval_store(a * ca - bv * sa, b, p, c0);
                    (void)Binding::eval_store(bv * ca + a * sa, b, p, c1);
                }
            } else {
                for (qs_u32 i = lane; i < half_d; i += 32u) {
                    const Coord c0 = qs_make_head_coord<Coord>(t, i, seq_len, bi, hq, lane, hkv, head_dim, gh);
                    const Coord c1 = qs_make_head_coord<Coord>(t, i + half_d, seq_len, bi, hq, lane, hkv, head_dim, gh);
                    const float nw0 = qs_f32_from_bf16_hw(b.qs__op_k_norm[i]);
                    const float nw1 = qs_f32_from_bf16_hw(b.qs__op_k_norm[i + half_d]);
                    const float a = Binding::eval_in(b, p, c0) * inv * nw0;
                    const float bv = Binding::eval_in(b, p, c1) * inv * nw1;
                    const float freq = qs_exp_f32(-log_theta * (StoreNode::kStaticHeadDim == 128u ? ((float)i * (1.0f / 64.0f)) : (StoreNode::kStaticHeadDim == 256u ? ((float)i * (1.0f / 128.0f)) : (2.0f * (float)i / (float)head_dim))));
                    const float ang = pos * freq;
                    const float ca = qs_cos_f32(ang);
                    const float sa = qs_sin_f32(ang);
                    (void)Binding::eval_store(a * ca - bv * sa, b, p, c0);
                    (void)Binding::eval_store(bv * ca + a * sa, b, p, c1);
                }
            }
        } else {
            for (qs_u32 p_idx = lane; p_idx < half_d; p_idx += 32u) {
                const qs_u32 i0 = 2u * p_idx;
                const qs_u32 i1 = i0 + 1u;
                const Coord c0 = qs_make_head_coord<Coord>(t, i0, seq_len, bi, hq, lane, hkv, head_dim, gh);
                const Coord c1 = qs_make_head_coord<Coord>(t, i1, seq_len, bi, hq, lane, hkv, head_dim, gh);
                const float nw0 = qs_f32_from_bf16_hw((is_q != 0u) ? b.qs__op_q_norm[i0] : b.qs__op_k_norm[i0]);
                const float nw1 = qs_f32_from_bf16_hw((is_q != 0u) ? b.qs__op_q_norm[i1] : b.qs__op_k_norm[i1]);
                const float a = Binding::eval_in(b, p, c0) * inv * nw0;
                const float bv = Binding::eval_in(b, p, c1) * inv * nw1;
                const float freq = qs_exp_f32(-log_theta * (2.0f * (float)p_idx / (float)head_dim));
                const float ang = pos * freq;
                const float ca = qs_cos_f32(ang);
                const float sa = qs_sin_f32(ang);
                (void)Binding::eval_store(a * ca - bv * sa, b, p, c0);
                (void)Binding::eval_store(bv * ca + a * sa, b, p, c1);
            }
        }
    }
};

/// 1 simdgroup (32 lanes) per (token `t`, head `gh`) head RMSNorm + RoPE + V pass-through,
/// matching MLX 0.33.0 `rms_single_row<bfloat, 4>` + `rope_impl<bfloat>` bit-for-bit (#2431).
/// Grid: `(32, seq_len, batch * (hq + 2 * hkv))`, TG: `(32, 1, 1)`.
struct HeadNormRopeMlxCore {
    // Matches MLX 0.33.0 `rms_single_row<bfloat, 4>` + `rope_impl<bfloat>` bit-for-bit:
    //   1) `w[i] * bfloat(x[i] * inv)` rounded to BF16 before rotation
    //   2) `inv_freq = exp2(-(freq_idx / half_d) * log2_theta)`
    //   3) `fast::cos(pos * inv_freq)`, `fast::sin(pos * inv_freq)`
    //   4) `rx1 = a * ca - bv * sa`, `rx2 = a * sa + bv * ca`
    template <typename Binding, typename Bindings, typename Params, typename Coord>
    static QS_DEVICE QS_FORCEINLINE void apply_norm_rope_pair(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        Coord c0,
        Coord c1,
        qs_bf16 w0,
        qs_bf16 w1,
        float inv,
        float pos,
        float log2_theta,
        qs_u32 freq_idx
    ) {
        const float n0 = qs_f32_from_bf16_hw(qs_bf16_from_f32_hw(Binding::eval_in(b, p, c0) * inv));
        const float n1 = qs_f32_from_bf16_hw(qs_bf16_from_f32_hw(Binding::eval_in(b, p, c1) * inv));
        const float a = qs_f32_from_bf16_hw(qs_bf16_from_f32_hw(qs_f32_from_bf16_hw(w0) * n0));
        const float bv = qs_f32_from_bf16_hw(qs_bf16_from_f32_hw(qs_f32_from_bf16_hw(w1) * n1));
        const float d_ratio = (float)freq_idx * (1.0f / 64.0f);
        const float freq = qs_exp2_f32(-d_ratio * log2_theta);
        const float ang = pos * freq;
        const float ca = qs_fast_cos_f32(ang);
        const float sa = qs_fast_sin_f32(ang);
        (void)Binding::eval_store(a * ca - bv * sa, b, p, c0);
        (void)Binding::eval_store(a * sa + bv * ca, b, p, c1);
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_ATTRS
    ) {
        typedef typename Binding::Coord Coord;
        typedef typename Binding::store_t StoreNode;
        QS_STATIC_ASSERT(
            StoreNode::kStaticHeadDim == 128u,
            "HeadNormRopeMlxCore requires kStaticHeadDim == 128 for bit-exact MLX 0.33.0 parity"
        );
        const qs_u32 lane = QS_THREAD_IDX_X();
        const qs_u32 t = QS_BLOCK_IDX_Y();
        const qs_u32 bgh = QS_BLOCK_IDX_Z();
        const qs_u32 hq = StoreNode::kKvOnly ? 0u : ((StoreNode::kStaticHq != 0u) ? (qs_u32)StoreNode::kStaticHq : p.qs__op_hq);
        const qs_u32 hkv = (StoreNode::kStaticHkv != 0u) ? (qs_u32)StoreNode::kStaticHkv : p.qs__op_hkv;
        const qs_u32 seq_len = p.qs__op_seq_len;
        const qs_u32 head_dim = 128u;
        const qs_u32 nh = hq + 2u * hkv;
        const qs_u32 bi = StoreNode::kKvOnly ? 0u : (bgh / nh);
        const qs_u32 gh = StoreNode::kKvOnly ? bgh : (bgh - bi * nh);

        // V heads pass through directly without norm or RoPE.
        if (gh >= hq + hkv) {
            for (qs_u32 i = lane; i < head_dim; i += 32u) {
                const Coord coord = qs_make_head_coord<Coord>(t, i, seq_len, bi, hq, lane, hkv, head_dim, gh);
                const float v = Binding::eval_in(b, p, coord);
                (void)Binding::eval_store(v, b, p, coord);
            }
            return;
        }

        const qs_u32 is_q = StoreNode::kKvOnly ? 0u : ((gh < hq) ? 1u : 0u);
        float ss = 0.0f;
        const qs_u32 base = lane * 4u;
        for (qs_u32 k = 0u; k < 4u; ++k) {
            const Coord coord = qs_make_head_coord<Coord>(t, base + k, seq_len, bi, hq, lane, hkv, head_dim, gh);
            const float v = Binding::eval_in(b, p, coord);
            ss += v * v;
        }
        ss = qs_simd_sum_fast(ss);
        const float inv = qs_hw_precise_rsqrt_f32(ss * (1.0f / 128.0f) + p.qs__op_eps);
        qs_i32 pos_i;
        if (StoreNode::kPosMode == 1) {
            pos_i = b.qs__op_pos_arr[t];
        } else if (StoreNode::kPosMode == 0) {
            pos_i = b.qs__op_pos_arr[bi] + (qs_i32)t;
        } else {
            pos_i = (p.qs__op_pos_is_array != 0u)
                ? b.qs__op_pos_arr[t]
                : (b.qs__op_pos_arr[bi] + (qs_i32)t);
        }
        const float pos = (float)pos_i;
        const float log2_theta = p.qs__op_log2_theta;
        const qs_u32 half_d = head_dim >> 1u;

        if (StoreNode::kTradZeroOnly || p.qs__op_trad == 0u) {
            if (!StoreNode::kKvOnly && is_q != 0u) {
                for (qs_u32 i = lane; i < half_d; i += 32u) {
                    const Coord c0 = qs_make_head_coord<Coord>(t, i, seq_len, bi, hq, lane, hkv, head_dim, gh);
                    const Coord c1 = qs_make_head_coord<Coord>(t, i + half_d, seq_len, bi, hq, lane, hkv, head_dim, gh);
                    apply_norm_rope_pair<Binding>(b, p, c0, c1, b.qs__op_q_norm[i], b.qs__op_q_norm[i + half_d], inv, pos, log2_theta, i);
                }
            } else {
                for (qs_u32 i = lane; i < half_d; i += 32u) {
                    const Coord c0 = qs_make_head_coord<Coord>(t, i, seq_len, bi, hq, lane, hkv, head_dim, gh);
                    const Coord c1 = qs_make_head_coord<Coord>(t, i + half_d, seq_len, bi, hq, lane, hkv, head_dim, gh);
                    apply_norm_rope_pair<Binding>(b, p, c0, c1, b.qs__op_k_norm[i], b.qs__op_k_norm[i + half_d], inv, pos, log2_theta, i);
                }
            }
        } else {
            for (qs_u32 p_idx = lane; p_idx < half_d; p_idx += 32u) {
                const qs_u32 i0 = 2u * p_idx;
                const qs_u32 i1 = i0 + 1u;
                const Coord c0 = qs_make_head_coord<Coord>(t, i0, seq_len, bi, hq, lane, hkv, head_dim, gh);
                const Coord c1 = qs_make_head_coord<Coord>(t, i1, seq_len, bi, hq, lane, hkv, head_dim, gh);
                const qs_bf16 w0 = (is_q != 0u) ? b.qs__op_q_norm[i0] : b.qs__op_k_norm[i0];
                const qs_bf16 w1 = (is_q != 0u) ? b.qs__op_q_norm[i1] : b.qs__op_k_norm[i1];
                apply_norm_rope_pair<Binding>(b, p, c0, c1, w0, w1, inv, pos, log2_theta, p_idx);
            }
        }
    }
};

/// 4 simdgroups / TG (128 threads), D=128 (4 elems/lane), explicit intermediate BF16 round
/// before partial RoPE (rope_dims=64) using precise transcendentals (ATT-02 `qsaPrepIdxQ`).
/// Grid: `(n_q * 128, 1, 1)`, TG: `(128, 1, 1)`.
struct IdxQNormRopeCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_ATTRS
    ) {
        typedef typename Binding::Coord Coord;
        const qs_u32 r = QS_BLOCK_IDX_X();
        const qs_u32 n_q = p.qs__op_n_q;
        if (r >= n_q) return;
        const qs_u32 h = QS_HW_WARP_ID();
        const qs_u32 lane = QS_HW_LANE_ID();

        const Coord c0 = qs_make_head_coord<Coord>(r, lane, n_q, 0u, 0u, lane, h, 128u, h);
        const Coord c1 = qs_make_head_coord<Coord>(r, lane + 32u, n_q, 0u, 0u, lane, h, 128u, h);
        const Coord c2 = qs_make_head_coord<Coord>(r, lane + 64u, n_q, 0u, 0u, lane, h, 128u, h);
        const Coord c3 = qs_make_head_coord<Coord>(r, lane + 96u, n_q, 0u, 0u, lane, h, 128u, h);

        float v0 = Binding::eval_in(b, p, c0);
        float v1 = Binding::eval_in(b, p, c1);
        float v2 = Binding::eval_in(b, p, c2);
        float v3 = Binding::eval_in(b, p, c3);

        const float ss = qs_simd_sum_fast(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
        const float inv_rms = qs_hw_precise_rsqrt_f32(ss * (1.0f / 128.0f) + p.qs__op_eps);

        // Exact intermediate BF16 round matching `qsa.metal:5837-5840`.
        v0 = qs_f32_from_bf16_hw(qs_bf16_from_f32_hw((v0 * inv_rms) * qs_f32_from_bf16_hw(b.qs__op_q_norm[lane])));
        v1 = qs_f32_from_bf16_hw(qs_bf16_from_f32_hw((v1 * inv_rms) * qs_f32_from_bf16_hw(b.qs__op_q_norm[lane + 32u])));
        v2 = qs_f32_from_bf16_hw(qs_bf16_from_f32_hw((v2 * inv_rms) * qs_f32_from_bf16_hw(b.qs__op_q_norm[lane + 64u])));
        v3 = qs_f32_from_bf16_hw(qs_bf16_from_f32_hw((v3 * inv_rms) * qs_f32_from_bf16_hw(b.qs__op_q_norm[lane + 96u])));

        if (p.qs__op_rope_dims == 64u) {
            const float pos = (p.qs__op_use_offset != 0u)
                ? (float)(p.qs__op_offset + (qs_i32)r)
                : (float)b.qs__op_pos_arr[r];
            const float inv_freq = qs_exp2_precise_f32((-((float)lane) * (1.0f / 32.0f)) * qs_log2_precise_f32(p.qs__op_rope_theta));
            const float ang = pos * inv_freq;
            const float cs = qs_cos_precise_f32(ang);
            const float sn = qs_sin_precise_f32(ang);
            const float r0 = v0 * cs - v1 * sn;
            const float r1 = v0 * sn + v1 * cs;
            v0 = r0;
            v1 = r1;
        }

        (void)Binding::eval_store(v0, b, p, c0);
        (void)Binding::eval_store(v1, b, p, c1);
        (void)Binding::eval_store(v2, b, p, c2);
        (void)Binding::eval_store(v3, b, p, c3);
    }
};

} // namespace qs_cores

namespace qs_hooks {

struct PackedHeadLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        // ctx.k_idx = seq_len, ctx.group_idx = hq, ctx.warp_idx = hkv, ctx.row_len = head_dim.
        const qs_u32 total_dim = (ctx.group_idx + 2u * ctx.warp_idx) * ctx.row_len;
        const qs_u64 off = ((qs_u64)ctx.batch_idx * (qs_u64)ctx.k_idx + (qs_u64)ctx.row_idx) * (qs_u64)total_dim
            + (qs_u64)ctx.head_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        return qs_f32_from_bf16_hw(ctx.qs__op_packed_in[off]);
    }
};

struct QkvSplitStore {
    enum { kKvOnly = 0, kTradZeroOnly = 1, kPosMode = 0, kStaticHeadDim = 128, kStaticHq = 16, kStaticHkv = 2 };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_bf16_from_f32_hw(v);
        const qs_u32 hq = ctx.group_idx;
        const qs_u32 hkv = ctx.warp_idx;
        const qs_u32 seq_len = ctx.k_idx;
        const qs_u32 d = ctx.row_len;
        if (ctx.head_idx < hq) {
            const qs_u64 off = (((qs_u64)ctx.batch_idx * (qs_u64)hq + (qs_u64)ctx.head_idx) * (qs_u64)seq_len + (qs_u64)ctx.row_idx) * (qs_u64)d + (qs_u64)ctx.col_idx;
            ctx.qs__op_q_out[off] = out;
        } else if (ctx.head_idx < hq + hkv) {
            const qs_u32 kh = ctx.head_idx - hq;
            const qs_u64 off = (((qs_u64)ctx.batch_idx * (qs_u64)hkv + (qs_u64)kh) * (qs_u64)seq_len + (qs_u64)ctx.row_idx) * (qs_u64)d + (qs_u64)ctx.col_idx;
            ctx.qs__op_k_out[off] = out;
        } else {
            const qs_u32 vh = ctx.head_idx - (hq + hkv);
            const qs_u64 off = (((qs_u64)ctx.batch_idx * (qs_u64)hkv + (qs_u64)vh) * (qs_u64)seq_len + (qs_u64)ctx.row_idx) * (qs_u64)d + (qs_u64)ctx.col_idx;
            ctx.qs__op_v_out[off] = out;
        }
        return out;
    }
};

struct KvSplitStore {
    enum { kKvOnly = 1, kTradZeroOnly = 1, kPosMode = 2, kStaticHeadDim = 128, kStaticHq = 0, kStaticHkv = 2 };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_bf16_from_f32_hw(v);
        const qs_u32 hkv = ctx.warp_idx;
        const qs_u32 seq_len = ctx.k_idx;
        const qs_u32 d = ctx.row_len;
        if (ctx.head_idx < hkv) {
            const qs_u64 off = ((qs_u64)ctx.head_idx * (qs_u64)seq_len + (qs_u64)ctx.row_idx) * (qs_u64)d + (qs_u64)ctx.col_idx;
            ctx.qs__op_k_out[off] = out;
        } else {
            const qs_u32 vh = ctx.head_idx - hkv;
            const qs_u64 off = ((qs_u64)vh * (qs_u64)seq_len + (qs_u64)ctx.row_idx) * (qs_u64)d + (qs_u64)ctx.col_idx;
            ctx.qs__op_v_out[off] = out;
        }
        return out;
    }
};

struct KvUnifiedStore {
    enum { kKvOnly = 1, kTradZeroOnly = 1, kPosMode = 1, kStaticHeadDim = 128, kStaticHq = 0, kStaticHkv = 2 };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_bf16_from_f32_hw(v);
        const qs_u64 off = ((qs_u64)ctx.head_idx * (qs_u64)ctx.k_idx + (qs_u64)ctx.row_idx) * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        ctx.qs__op_kv_out[off] = out;
        return out;
    }
};

struct KvRingStore {
    enum { kKvOnly = 1, kTradZeroOnly = 1, kPosMode = 1, kStaticHeadDim = 128, kStaticHq = 0, kStaticHkv = 2 };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_bf16_from_f32_hw(v);
        const qs_i32 ring_head = ctx.qs__op_ring_meta[0];
        const qs_i32 ring_cap = ctx.qs__op_ring_meta[2];
        const QsRingDstPos dst = qs_ring_dst_pos(ring_head, ctx.row_idx, ring_cap);
        if (dst.valid) {
            const qs_u64 off = ((qs_u64)ctx.head_idx * (qs_u64)ring_cap + (qs_u64)dst.pos) * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
            ctx.qs__op_kv_ring[off] = out;
        }
        return out;
    }
};

struct IdxQHeadLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u64 off = (qs_u64)ctx.row_idx * (qs_u64)ctx.qs__op_qk_stride
            + (qs_u64)ctx.head_idx * 128ull + (qs_u64)ctx.col_idx;
        return qs_f32_from_bf16_hw(ctx.qs__op_qk_in[off]);
    }
};

struct TransposedHeadStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        // ctx.k_idx = n_q, ctx.head_idx = h, ctx.row_idx = r, ctx.col_idx = col.
        const qs_bf16 out = qs_bf16_from_f32_hw(v);
        const qs_u64 off = ((qs_u64)ctx.head_idx * (qs_u64)ctx.k_idx + (qs_u64)ctx.row_idx) * 128ull + (qs_u64)ctx.col_idx;
        ctx.qs__op_idx_q_out[off] = out;
        return out;
    }
};

} // namespace qs_hooks
