// SPDX-License-Identifier: Apache-2.0
// Portable C++14 FUS-2 PR 3b batched QSA tail + accepted raw-key block pack core (ATT-17).
// Packs up to 24 lane tails + raw_k_all into contiguous full_k_out blocks and new_tails_out
// in a single launch (`D=128, RATIO=4`, 28 Metal buffers <= 31, 0 B SMEM, 0 scalar params).
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

namespace qs_hooks {

struct TailCommitBatchLoader {
    QS_STATIC_CONSTEXPR int kD = 128;
    QS_STATIC_CONSTEXPR int kRatio = 4;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_raw_k_all[ctx.col_idx];
    }
};

struct TailCommitBatchStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_full_k_out[ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

/// ATT-17: Batched QSA tail commit + raw-key block pack (`D=128, RATIO=4`, 28 buffers, 0 B SMEM).
/// Grid: `(1, max(max_cat_len, RATIO - 1), k_cnt)` threadgroups, TG: `(128, 1, 1)`.
struct TailCommitBatchCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t Loader;
        constexpr int D = Loader::kD;
        constexpr int RATIO = Loader::kRatio;
        constexpr int TAIL_CAP = RATIO - 1;

        const int d = int(QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID());
        const int r = int(QS_BLOCK_IDX_Y());
        const int bi = int(qs_tgid3.z);
        if (d >= D) return;

        const device int* meta = reinterpret_cast<const device int*>(b.qs__op_meta);
        const int total_blk_rows = meta[0];
        const int k_cnt = meta[1];
        if (bi >= k_cnt) return;

        device bfloat* full_k_out = reinterpret_cast<device bfloat*>(b.qs__op_full_k_out);
        device bfloat* new_tails_out = reinterpret_cast<device bfloat*>(b.qs__op_new_tails_out);

        if (total_blk_rows == 0 && bi == 0 && r == 0) {
            full_k_out[d] = bfloat(0);
        }

        const int mb = 4 + bi * 6;
        const int qb = meta[mb + 0];
        const int l_c = meta[mb + 1];
        const int old_tail_len = meta[mb + 2];
        const int n_new_rows = meta[mb + 3];
        const int blk_row_off = meta[mb + 4];
        const int new_tail_len = meta[mb + 5];
        const int cat_len = old_tail_len + l_c;

        if (r < TAIL_CAP && r >= new_tail_len) {
            new_tails_out[(size_t(bi) * size_t(TAIL_CAP) + size_t(r)) * size_t(D) + size_t(d)] = bfloat(0);
        }
        if (r >= cat_len) return;

        bfloat val;
        if (r < old_tail_len) {
            const device bfloat* t_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tail0);
            switch (bi) {
                case 0:  t_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tail0); break;
                case 1:  t_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tail1); break;
                case 2:  t_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tail2); break;
                case 3:  t_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tail3); break;
                case 4:  t_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tail4); break;
                case 5:  t_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tail5); break;
                case 6:  t_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tail6); break;
                case 7:  t_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tail7); break;
                case 8:  t_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tail8); break;
                case 9:  t_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tail9); break;
                case 10: t_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tail10); break;
                case 11: t_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tail11); break;
                case 12: t_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tail12); break;
                case 13: t_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tail13); break;
                case 14: t_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tail14); break;
                case 15: t_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tail15); break;
                case 16: t_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tail16); break;
                case 17: t_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tail17); break;
                case 18: t_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tail18); break;
                case 19: t_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tail19); break;
                case 20: t_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tail20); break;
                case 21: t_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tail21); break;
                case 22: t_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tail22); break;
                default: t_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tail23); break;
            }
            val = t_ptr[size_t(r) * size_t(D) + size_t(d)];
        } else {
            const device bfloat* raw_k = reinterpret_cast<const device bfloat*>(b.qs__op_raw_k_all);
            val = raw_k[size_t(qb + (r - old_tail_len)) * size_t(D) + size_t(d)];
        }

        if (r < n_new_rows) {
            full_k_out[size_t(blk_row_off + r) * size_t(D) + size_t(d)] = val;
        } else {
            const int tr = r - n_new_rows;
            if (tr < new_tail_len) {
                new_tails_out[(size_t(bi) * size_t(TAIL_CAP) + size_t(tr)) * size_t(D) + size_t(d)] = val;
            }
        }
        (void)p;
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores
