// SPDX-License-Identifier: Apache-2.0
// Portable C++14 FUS-2 PR 2 KV-pair append core and hooks (KIT-02: cacheOpsAppend).
// Fuses contiguous 4D K and V slice-update appends into 1 dispatch with 128-bit (uint4 = 8 bf16)
// vectorized raw-bit copies and comptime D=256 (32 uint4 vectors per row, zero D division).
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

namespace qs_hooks {

struct KvPairAppendLoaderD256 {
    QS_STATIC_CONSTEXPR qs_u32 kStaticD = 256u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_k_new[ctx.col_idx];
    }
};

struct KvPairAppendStoreD256 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_k_cache[ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

/// Fused K+V 4D slice-update append: writes `k_new, v_new [B*H, NEW_LEN, D]` into
/// `k_cache, v_cache [B*H, CAP, D]` starting at sequence offset `offset` in one launch.
/// Grid: `(ceil(B*H*NEW_LEN*(D/8) / 256), 1, 1)`, TG: `(256, 1, 1)`.
struct KvPairAppendCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t Loader;
        constexpr qs_u32 D_STATIC = Loader::kStaticD;
        constexpr qs_u32 V4_PER_ROW = D_STATIC / 8u; // 32 for D=256 (power of 2)

        const qs_u32 tid = QS_BLOCK_IDX_X() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X();
        const qs_u32 new_len = p.qs__op_new_len;
        const qs_u32 cap = p.qs__op_cap;
        const qs_u32 off = p.qs__op_seq_off;
        const qs_u32 bh_cnt = p.qs__op_bh_cnt;
        const qs_u32 total_v4 = bh_cnt * new_len * V4_PER_ROW;
        if (tid >= total_v4) return;

        const qs_u32 v4_col = tid & (V4_PER_ROW - 1u);
        const qs_u32 row = tid >> 5u; // V4_PER_ROW == 32
        const qs_u32 s = (new_len == 1u) ? 0u : (row % new_len);
        const qs_u32 bh = (new_len == 1u) ? row : (row / new_len);
        const qs_u32 dst_v4 = (bh * cap + (off + s)) * V4_PER_ROW + v4_col;

        const device uint4* k_src = reinterpret_cast<const device uint4*>(b.qs__op_k_new);
        const device uint4* v_src = reinterpret_cast<const device uint4*>(b.qs__op_v_new);
        device uint4* k_dst = reinterpret_cast<device uint4*>(b.qs__op_k_cache);
        device uint4* v_dst = reinterpret_cast<device uint4*>(b.qs__op_v_cache);

        k_dst[dst_v4] = k_src[tid];
        v_dst[dst_v4] = v_src[tid];
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores
