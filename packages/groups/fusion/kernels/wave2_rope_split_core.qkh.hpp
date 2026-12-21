// SPDX-License-Identifier: Apache-2.0
// Portable C++14 Wave 2B RoPE + Split KGDAG Core (`RopeSplitCore`) plus swappable hooks
// (Metal MSL, CUDA/NVPTX, AMD HIP, Host).
// Covers `ds41_split_q_yarn_rope` (zero-padded Q_nope + YaRN RoPE Q_pe) and `ds41_yarn_rope_1h`
// (single-head YaRN RoPE, in-place safe) with compile-time `kHasNope` dead-branch elimination.
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

namespace qs_cores {

template <qs_u32 HasNope>
struct RopeSplitNopeStage {
    template <typename Binding, typename Bindings, typename Params, typename CoordT>
    static QS_DEVICE QS_FORCEINLINE void run(
        qs_u32 i,
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        CoordT coord
    ) {
        if (i < p.qs__op_dst_stride) {
            coord.k_idx = 0u;
            coord.col_idx = i;
            const float nv = Binding::eval_in(b, p, coord);
            (void)Binding::eval_store(nv, b, p, coord);
        }
    }
};

template <>
struct RopeSplitNopeStage<0u> {
    template <typename Binding, typename Bindings, typename Params, typename CoordT>
    static QS_DEVICE QS_FORCEINLINE void run(
        qs_u32 i,
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        CoordT coord
    ) {
        (void)i;
        (void)b;
        (void)p;
        (void)coord;
    }
};

/// 3D RoPE + optional Q_nope split core.
/// Launch with `tg_x = 64`, `grid = (ceil(max(dst_stride, dr/2) / 64), n_heads, m_rows)`.
/// Coord mapping:
///   - `row_idx = m`, `head_idx = h`, `batch_idx = n_heads`, `group_idx = dn`, `row_len = dr`, `warp_idx = dst_stride`
///   - `k_idx`: 0 = nope element, 1 = pe low half (`i`), 2 = pe high half (`i + dr/2`)
struct RopeSplitCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
        typedef typename Binding::store_t StoreNode;
        const qs_u32 tid = QS_HW_WARP_ID() * QS_HW_WARP_SIZE + QS_HW_LANE_ID();
        const qs_u32 i = QS_BLOCK_IDX_X() * 64u + tid;
        const qs_u32 h = QS_BLOCK_IDX_Y();
        const qs_u32 m = QS_BLOCK_IDX_Z();
        const qs_u32 m_rows = p.qs__op_m_rows;
        const qs_u32 n_heads = p.qs__op_n_heads;
        const qs_u32 dr = p.qs__op_dr;
        if (m >= m_rows || h >= n_heads) return;

        typename Binding::Coord coord;
        coord.row_idx = m;
        coord.col_idx = i;
        coord.k_idx = 0u;
        coord.batch_idx = n_heads;
        coord.group_idx = p.qs__op_dn;
        coord.lane_idx = tid & 31u;
        coord.warp_idx = p.qs__op_dst_stride;
        coord.row_len = dr;
        coord.head_idx = h;

        RopeSplitNopeStage<StoreNode::kHasNope>::template run<Binding>(i, b, p, coord);

        const qs_u32 half_dr = dr >> 1u;
        if (i < half_dr) {
            const float pos = (float)b.qs__op_pos_ids[m];
            const float ang = pos * b.qs__op_inv_freq[i];
            const float c = qs_cos_f32(ang);
            const float s = qs_sin_f32(ang);

            coord.k_idx = 1u;
            coord.col_idx = i;
            const float x0 = Binding::eval_in(b, p, coord);

            coord.k_idx = 2u;
            coord.col_idx = i + half_dr;
            const float x1 = Binding::eval_in(b, p, coord);

            coord.k_idx = 1u;
            coord.col_idx = i;
            (void)Binding::eval_store(x0 * c - x1 * s, b, p, coord);

            coord.k_idx = 2u;
            coord.col_idx = i + half_dr;
            (void)Binding::eval_store(x1 * c + x0 * s, b, p, coord);
        }
    }
};

} // namespace qs_cores

namespace qs_hooks {

struct Wave2SplitQYarnRopeLoadF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 dn = ctx.group_idx;
        const qs_u32 dr = ctx.row_len;
        const qs_u64 src_base = ((qs_u64)ctx.row_idx * (qs_u64)ctx.batch_idx + (qs_u64)ctx.head_idx) * (qs_u64)(dn + dr);
        if (ctx.k_idx == 0u) {
            return (ctx.col_idx < dn) ? qs_bf16_to_f32(ctx.qs__op_q_b[src_base + (qs_u64)ctx.col_idx]) : 0.0f;
        }
        return qs_bf16_to_f32(ctx.qs__op_q_b[src_base + (qs_u64)dn + (qs_u64)ctx.col_idx]);
    }
};

struct Wave2SplitQYarnRopeTeeStoreBf16 {
    enum { kHasNope = 1u };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        const qs_u64 mh = (qs_u64)ctx.row_idx * (qs_u64)ctx.batch_idx + (qs_u64)ctx.head_idx;
        if (ctx.k_idx == 0u) {
            ctx.qs__op_q_nope[mh * (qs_u64)ctx.warp_idx + (qs_u64)ctx.col_idx] = out;
        } else {
            ctx.qs__op_q_pe[mh * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx] = out;
        }
        return out;
    }
};

struct Wave2YarnRope1hLoadF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u64 off = (qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        return qs_bf16_to_f32(ctx.qs__op_src_buf[off]);
    }
};

struct Wave2YarnRope1hStoreBf16 {
    enum { kHasNope = 0u };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        const qs_u64 off = (qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        ctx.qs__op_dst_buf[off] = out;
        return out;
    }
};

} // namespace qs_hooks
