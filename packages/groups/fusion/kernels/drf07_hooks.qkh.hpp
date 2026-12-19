// SPDX-License-Identifier: Apache-2.0
// Portable C++14 RingCopyCore and DRF-07 (DFlash2 KV ring pool write/import/export + dep sync) hooks.
// Output dtype split: BF16 store nodes own `pool_kv`/`out_kv` (out=bf16); chained `DepSyncEpilogue`
// (in=bf16 -> out=i32) owns `sync_out: i32` so `checkWritableBuffersMatchOutputType` stays strict.
// `ring_meta` is bound ONCE on `RingCopyCore`. Hooks are templated on narrowed `CtxT` (zero `#ifdef` guards).
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

namespace qs_cores {

/// 3D ring-pool copy core: `d = thread_idx_x`, `kh = block_idx_y`, `m = block_idx_z`.
/// Grid: `(d_dim, 2 * hkv, m_limit)`, TG: `(d_dim, 1, 1)`.
/// Compile-time `Binding::in_t::node_t::kRingMode` eliminates the 3 unused modes at compile time
/// (0=ring_write_batch, 1=pool_import_row, 2=pool_export_row, 3=ring_write_inplace, 4=runtime `p.qs__op_mode`),
/// and raw `qs_bf16` pass-through avoids any `bf16 -> f32 -> bf16` conversion overhead.
struct RingCopyCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_ATTRS
    ) {
        typedef typename Binding::in_t LoaderNode;
        const qs_u32 d = QS_THREAD_IDX_X();
        const qs_u32 kh = QS_BLOCK_IDX_Y();
        const qs_u32 m = QS_BLOCK_IDX_Z();
        const qs_u32 d_dim = (LoaderNode::kStaticD != 0u) ? (qs_u32)LoaderNode::kStaticD : p.qs__op_d_dim;
        const qs_u32 hkv2 = ((LoaderNode::kStaticHkv != 0u) ? (qs_u32)LoaderNode::kStaticHkv : p.qs__op_hkv) << 1u;
        const qs_u32 m_limit = p.qs__op_m_limit;
        if (d >= d_dim || m >= m_limit) return;

        const qs_u32 mode = (LoaderNode::kRingMode < 4u) ? LoaderNode::kRingMode : p.qs__op_mode;
        qs_u32 src_linear_row = 0u;
        qs_u32 dst_linear_row = 0u;
        qs_u32 valid_src = 0u;
        qs_u32 valid_dst = 0u;

        if (mode == 0u) {
            const qs_i32 dst_row = b.qs__op_ring_meta[m * 2u + 0u];
            const qs_i32 dst_pos = b.qs__op_ring_meta[m * 2u + 1u];
            const qs_u32 ring_cap = p.qs__op_ring_cap;
            if (dst_row >= 0 && dst_pos >= 0 && (qs_u32)dst_pos < ring_cap) {
                src_linear_row = kh * m_limit + m;
                dst_linear_row = ((qs_u32)dst_row * hkv2 + kh) * ring_cap + (qs_u32)dst_pos;
                valid_src = 1u;
                valid_dst = 1u;
            }
        } else if (mode == 1u) {
            const qs_i32 dst_row = b.qs__op_ring_meta[0];
            const qs_i32 src_head = b.qs__op_ring_meta[1];
            const qs_i32 src_len = b.qs__op_ring_meta[2];
            const qs_i32 src_cap = b.qs__op_ring_meta[3];
            const qs_i32 ring_cap = b.qs__op_ring_meta[4];
            if ((qs_i32)m >= src_len) return;
            const qs_i32 sp = src_head + (qs_i32)m;
            const qs_i32 src_pos = (sp >= src_cap) ? (sp - src_cap) : sp;
            src_linear_row = kh * (qs_u32)src_cap + (qs_u32)src_pos;
            dst_linear_row = ((qs_u32)dst_row * hkv2 + kh) * (qs_u32)ring_cap + m;
            valid_src = 1u;
            valid_dst = 1u;
        } else if (mode == 2u) {
            const qs_i32 src_row = b.qs__op_ring_meta[0];
            const qs_i32 src_head = b.qs__op_ring_meta[1];
            const qs_i32 src_len = b.qs__op_ring_meta[2];
            const qs_i32 ring_cap = b.qs__op_ring_meta[3];
            if ((qs_i32)m >= ring_cap) return;
            dst_linear_row = kh * (qs_u32)ring_cap + m;
            valid_dst = 1u;
            if ((qs_i32)m < src_len) {
                const qs_i32 sp = src_head + (qs_i32)m;
                const qs_i32 src_pos = (sp >= ring_cap) ? (sp - ring_cap) : sp;
                src_linear_row = ((qs_u32)src_row * hkv2 + kh) * (qs_u32)ring_cap + (qs_u32)src_pos;
                valid_src = 1u;
            }
        } else {
            const qs_i32 write_start = b.qs__op_ring_meta[0];
            const qs_i32 p_rows = b.qs__op_ring_meta[1];
            const qs_i32 cap = b.qs__op_ring_meta[2];
            if (kh >= hkv2 || (qs_i32)m >= p_rows) return;
            qs_i32 dst_pos = write_start + (qs_i32)m;
            if (dst_pos >= cap) dst_pos -= cap;
            if (dst_pos >= 0 && dst_pos < cap) {
                src_linear_row = kh * (qs_u32)p_rows + m;
                dst_linear_row = kh * (qs_u32)cap + (qs_u32)dst_pos;
                valid_src = 1u;
                valid_dst = 1u;
            }
        }

        typename Binding::Coord coord;
        coord.row_idx = m;
        coord.col_idx = d;
        coord.k_idx = src_linear_row;
        coord.batch_idx = dst_linear_row;
        coord.group_idx = valid_src;
        coord.lane_idx = valid_dst;
        coord.warp_idx = 0u;
        coord.row_len = d_dim;
        coord.head_idx = kh;
        const qs_bf16 v = Binding::eval_in(b, p, coord);
        (void)Binding::eval_store(v, b, p, coord);
    }
};

} // namespace qs_cores

namespace qs_hooks {

template <typename CtxT>
static QS_DEVICE QS_FORCEINLINE qs_bf16 qs_ring_kv_load(QS_CONST_REF(CtxT) ctx) {
    if (ctx.group_idx == 0u) {
        qs_bf16 z;
        z.bits = 0u;
        return z;
    }
    const qs_u64 off = (qs_u64)ctx.k_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
    return ctx.qs__op_src_kv[off];
}

struct RingKvLoader {
    enum { kRingMode = 0u, kStaticD = 128u, kStaticHkv = 2u };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) { return qs_ring_kv_load(ctx); }
};

struct RingPoolImportLoader {
    enum { kRingMode = 1u, kStaticD = 128u, kStaticHkv = 2u };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) { return qs_ring_kv_load(ctx); }
};

struct RingPoolExportLoader {
    enum { kRingMode = 2u, kStaticD = 128u, kStaticHkv = 2u };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) { return qs_ring_kv_load(ctx); }
};

struct RingWriteInplaceLoader {
    enum { kRingMode = 3u, kStaticD = 128u, kStaticHkv = 2u };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) { return qs_ring_kv_load(ctx); }
};

struct RingKvStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 out, QS_CONST_REF(CtxT) ctx) {
        if (ctx.lane_idx != 0u) {
            const qs_u64 off = (qs_u64)ctx.batch_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
            ctx.qs__op_dst_kv[off] = out;
        }
        return out;
    }
};

struct DepSyncEpilogue {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(qs_bf16, QS_CONST_REF(CtxT) ctx) {
        if ((ctx.row_idx | ctx.head_idx | ctx.col_idx) == 0u) {
            const qs_i32 next_dep = ctx.qs__op_dep[0] + 1;
            ctx.qs__op_sync_out[0] = next_dep;
            return next_dep;
        }
        return 0;
    }
};

} // namespace qs_hooks
