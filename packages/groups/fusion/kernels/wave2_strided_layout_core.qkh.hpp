// SPDX-License-Identifier: Apache-2.0
// Portable C++14 Wave 2A ND Strided Layout / Transpose / Ring-Write KGDAG Core (`StridedLayoutCore`)
// plus swappable index-map & element-transform hooks (Metal MSL, CUDA/NVPTX, AMD HIP, Host).
// Uses minimal Metal system attributes (`QS_METAL_MIN_ATTRS`) and auto-deduced value types so pure
// layout/copy graphs preserve raw `qs_bf16` bit patterns (0-ULP across all 65536 u16 values) while
// fused element-transform graphs (`AttnGateMulBhsdToBshd`, `HcWriteBf16`) compute in `float`.
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

namespace qs_cores {

/// 3D ND strided layout/transpose/ring-write core over `(dim0, dim1, dim2)`.
/// Launch with `tg_x = 256`, `grid_x = ceil((dim0 * dim1 * dim2) / 256)`.
/// Coord mapping:
///   - `row_idx = i0` (`0..dim0-1`), `head_idx = i1` (`0..dim1-1`), `col_idx = i2` (`0..dim2-1`)
///   - `k_idx = gid` (flat index in `[0, dim0*dim1*dim2)`)
///   - `batch_idx = dim0`, `group_idx = dim1`, `row_len = dim2`
struct StridedLayoutCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
        const qs_u32 d0 = p.qs__op_dim0;
        const qs_u32 d1 = p.qs__op_dim1;
        const qs_u32 d2 = p.qs__op_dim2;
        if (d0 == 0u || d1 == 0u || d2 == 0u) return;
        const qs_u64 total = (qs_u64)d0 * (qs_u64)d1 * (qs_u64)d2;
        const qs_u32 tid = QS_HW_WARP_ID() * QS_HW_WARP_SIZE + QS_HW_LANE_ID();
        const qs_u64 gid64 = (qs_u64)QS_BLOCK_IDX_X() * 256ull + (qs_u64)tid;
        if (gid64 >= total) return;
        const qs_u32 gid = (qs_u32)gid64;
        const qs_u32 i2 = gid % d2;
        const qs_u32 tmp = gid / d2;
        const qs_u32 i1 = tmp % d1;
        const qs_u32 i0 = tmp / d1;

        typename Binding::Coord coord;
        coord.row_idx = i0;
        coord.col_idx = i2;
        coord.k_idx = gid;
        coord.batch_idx = d0;
        coord.group_idx = d1;
        coord.lane_idx = tid & 31u;
        coord.warp_idx = tid >> 5u;
        coord.row_len = d2;
        coord.head_idx = i1;

        (void)Binding::eval_store(Binding::eval_in(b, p, coord), b, p, coord);
    }
};

} // namespace qs_cores

namespace qs_hooks {

struct Wave2FlatLoadBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_src_buf[ctx.k_idx];
    }
};

struct Wave2FlatStoreBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_dst_buf[ctx.k_idx] = v;
        return v;
    }
};

struct Wave2FlatStoreF32ToBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_dst_buf[ctx.k_idx] = out;
        return out;
    }
};

struct Wave2BhsdLoadBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u64 off = ((qs_u64)ctx.head_idx * (qs_u64)ctx.batch_idx + (qs_u64)ctx.row_idx) * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        return ctx.qs__op_src_buf[off];
    }
};

struct Wave2BhsdStoreBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        const qs_u64 off = ((qs_u64)ctx.head_idx * (qs_u64)ctx.batch_idx + (qs_u64)ctx.row_idx) * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        ctx.qs__op_dst_buf[off] = v;
        return v;
    }
};

struct Wave2BhsdLoadF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u64 off = ((qs_u64)ctx.head_idx * (qs_u64)ctx.batch_idx + (qs_u64)ctx.row_idx) * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        return qs_bf16_to_f32(ctx.qs__op_attn_bhsd[off]);
    }
};

struct Wave2AttnGateSigmoidMulHook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float av, QS_CONST_REF(CtxT) ctx) {
        const float gv = qs_bf16_to_f32(ctx.qs__op_gate_bshd[ctx.k_idx]);
        return av * qs_sigmoid_precise_f32(gv);
    }
};

struct Wave2Stream0LoadBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u64 off = ((qs_u64)ctx.row_idx * (qs_u64)ctx.qs__op_hc) * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        return ctx.qs__op_h_streams[off];
    }
};

struct Wave2Stream0StoreBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        const qs_u64 off = ((qs_u64)ctx.row_idx * (qs_u64)ctx.qs__op_hc) * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        ctx.qs__op_h_streams[off] = v;
        return v;
    }
};

struct Wave2BroadcastDim1LoadBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u64 off = (qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        return ctx.qs__op_src_buf[off];
    }
};

struct Wave2TapRowsStoreBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        const qs_u64 dst_off = (((qs_u64)ctx.qs__op_pos_offset + (qs_u64)ctx.row_idx) * (qs_u64)ctx.qs__op_n_taps + (qs_u64)ctx.qs__op_tap_idx) * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        ctx.qs__op_dst_buf[dst_off] = v;
        return v;
    }
};

struct Wave2Df2KvRingTeeStoreBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 kv, QS_CONST_REF(CtxT) ctx) {
        const qs_u32 ring_pos = (ctx.qs__op_sync_from + ctx.head_idx) % ctx.qs__op_cap;
        const qs_u64 dst_off = ((qs_u64)ctx.row_idx * (qs_u64)ctx.qs__op_cap + (qs_u64)ring_pos) * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        ctx.qs__op_dst_k[dst_off] = kv;
        ctx.qs__op_dst_v[dst_off] = ctx.qs__op_src_v[ctx.k_idx];
        return kv;
    }
};

struct Wave2KvStridedLoadBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u64 off = ((qs_u64)ctx.row_idx * (qs_u64)ctx.qs__op_cap + (qs_u64)ctx.head_idx) * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        return ctx.qs__op_src_cache[off];
    }
};

struct Wave2RowOffsetLoadBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u64 off = ((qs_u64)ctx.qs__op_src_row_off + (qs_u64)ctx.row_idx) * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        return ctx.qs__op_src_buf[off];
    }
};

struct Wave2RowOffsetStoreBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        const qs_u64 off = ((qs_u64)ctx.qs__op_dst_pos_off + (qs_u64)ctx.row_idx) * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        ctx.qs__op_dst_buf[off] = v;
        return v;
    }
};

struct Wave2HcWriteLoadF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const float h = qs_bf16_to_f32(ctx.qs__op_h_cur[ctx.k_idx]);
        const float b = qs_bf16_to_f32(ctx.qs__op_branch_out[(qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx]);
        const float w = qs_bf16_to_f32(ctx.qs__op_inj[(qs_u64)ctx.row_idx * (qs_u64)ctx.group_idx + (qs_u64)ctx.head_idx]);
        return h + b * w;
    }
};

// ── Wave 2B Family 4 Strided Split / MLA Pack-Unpack Hooks ──

struct Wave2SplitKvLoadBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u64 row_base = (qs_u64)ctx.row_idx * (qs_u64)ctx.qs__op_in_stride;
        if (ctx.col_idx < ctx.qs__op_src_kvr) {
            return ctx.qs__op_kv_a[row_base + (qs_u64)ctx.col_idx];
        }
        return ctx.qs__op_kv_a[row_base + (qs_u64)ctx.qs__op_pe_off + (qs_u64)(ctx.col_idx - ctx.qs__op_src_kvr)];
    }
};

struct Wave2SplitKvTeeStoreBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        if (ctx.col_idx < ctx.qs__op_dst_kvr) {
            ctx.qs__op_c_kv_raw[(qs_u64)ctx.row_idx * (qs_u64)ctx.qs__op_dst_kvr + (qs_u64)ctx.col_idx] = v;
        } else {
            ctx.qs__op_k_pe_raw[(qs_u64)ctx.row_idx * (qs_u64)ctx.qs__op_dst_dr + (qs_u64)(ctx.col_idx - ctx.qs__op_dst_kvr)] = v;
        }
        return v;
    }
};

struct Wave2PackQMlaLoadBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 h = ctx.row_idx;
        const qs_u32 r = ctx.head_idx;
        const qs_u32 m = ctx.qs__op_src_row_off + r;
        const qs_u64 mh = (qs_u64)m * (qs_u64)ctx.batch_idx + (qs_u64)h;
        if (ctx.col_idx < ctx.qs__op_kvr) {
            return ctx.qs__op_q_absorb[mh * (qs_u64)ctx.qs__op_kvr + (qs_u64)ctx.col_idx];
        }
        return ctx.qs__op_q_pe[mh * (qs_u64)ctx.qs__op_dr + (qs_u64)(ctx.col_idx - ctx.qs__op_kvr)];
    }
};

struct Wave2PackKvMlaLoadBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        if (ctx.col_idx < ctx.qs__op_kvr) {
            return ctx.qs__op_src_kv[(qs_u64)ctx.row_idx * (qs_u64)ctx.qs__op_kvr + (qs_u64)ctx.col_idx];
        }
        return ctx.qs__op_src_pe[(qs_u64)ctx.row_idx * (qs_u64)ctx.qs__op_dr + (qs_u64)(ctx.col_idx - ctx.qs__op_kvr)];
    }
};

struct Wave2PackKvMlaTeeStoreBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_k_mla[ctx.k_idx] = v;
        qs_bf16 zero_bf;
        zero_bf.bits = 0u;
        ctx.qs__op_v_mla[ctx.k_idx] = (ctx.col_idx < ctx.qs__op_v_kvr) ? v : zero_bf;
        return v;
    }
};

struct Wave2UnpackOMlaLoadBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u64 off = ((qs_u64)ctx.row_idx * (qs_u64)ctx.group_idx + (qs_u64)ctx.head_idx) * (qs_u64)ctx.qs__op_dk_mla + (qs_u64)ctx.col_idx;
        return ctx.qs__op_o_mla[off];
    }
};

struct Wave2UnpackOMlaStoreBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        const qs_u32 m = ctx.qs__op_dst_row_off + ctx.head_idx;
        const qs_u64 off = ((qs_u64)m * (qs_u64)ctx.batch_idx + (qs_u64)ctx.row_idx) * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        ctx.qs__op_o_lat[off] = v;
        return v;
    }
};

} // namespace qs_hooks
