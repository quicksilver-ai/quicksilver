// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 3.2+ BF16 Batched Sparse+Dense Block Attention Partials KGDAG core (`PR-10`, `b_cap <= 10`).
// Ported verbatim from turbonax `src/attention/qsa.metal` (`QSA_KERNEL == 34`, `tnx_qsa_tree_dec_batch`):
//   - `AttnSparseBlockB10Loader`: `B_CAP = 10` (`25 RO + 2 WO + 1 params = 28 <= 30` Metal buffers, packed strides & anc in `metab`)
//   - `AttnSparseBlockB5StridedLoader`: `B_CAP = 5` (`16 RO + 2 WO + 1 params = 19 <= 30` Metal buffers, strided KV fallback)
// Static threadgroup SRAM: 8,288 B <= 16 KiB (`k_tg[8][32] uint4` + `v_tg[8][32] uint4` + metadata).
// Writes `pacc [H, M_chunk, NS, 256]` f32 and `pml [H, M_chunk, NS, 2]` f32 (merged via `AttnSplitMergeCore` + `AttnPmlSplitMergeD256Loader`).
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

#ifndef QS_ATTN_SPARSE_BLOCK_BATCH_BF16_CORE_QKH_HPP
#define QS_ATTN_SPARSE_BLOCK_BATCH_BF16_CORE_QKH_HPP

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

namespace qs_hooks {

/// `b_cap = 10` contiguous-KV loader (25 RO buffers: `qb, nkb, nvb, blkb, metab, tk0..tk9, tv0..tv9`).
struct AttnSparseBlockB10Loader {
    QS_STATIC_CONSTEXPR int kBCap = 10;
    QS_STATIC_CONSTEXPR int kMetaLaneStride = 20;
    QS_STATIC_CONSTEXPR int kGqa = 8;
    QS_STATIC_CONSTEXPR bool kPackedAncInMeta = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_qb[(size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* qb_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_qb);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* nkb_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_nkb);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* nvb_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_nvb);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int* blkb_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device int*>(b.qs__op_blkb);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int* metab_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device int*>(b.qs__op_metab);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint load_anc_mask(
        QS_CONST_REF(Bindings) b,
        const device int* metab,
        int m_off,
        int row_off,
        int s_loc
    ) {
        (void)b;
        (void)row_off;
        return uint(metab[m_off + 12 + s_loc]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void select_hist_kv(
        QS_CONST_REF(Bindings) b,
        const device int* metab,
        int b_id,
        int m_off,
        thread const device bfloat*& hk_ptr,
        thread const device bfloat*& hv_ptr,
        thread long& hk_st1,
        thread long& hk_st2,
        thread long& hk_st3,
        thread long& hv_st1,
        thread long& hv_st2,
        thread long& hv_st3
    ) {
        hk_st1 = (long)(((ulong)(uint)metab[m_off + 5] << 32) | (ulong)(uint)metab[m_off + 4]);
        hk_st2 = 256l;
        hk_st3 = 1l;
        hv_st1 = (long)(((ulong)(uint)metab[m_off + 7] << 32) | (ulong)(uint)metab[m_off + 6]);
        hv_st2 = 256l;
        hv_st3 = 1l;
        switch (b_id) {
            case 0: hk_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tk0); hv_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tv0); break;
            case 1: hk_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tk1); hv_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tv1); break;
            case 2: hk_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tk2); hv_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tv2); break;
            case 3: hk_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tk3); hv_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tv3); break;
            case 4: hk_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tk4); hv_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tv4); break;
            case 5: hk_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tk5); hv_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tv5); break;
            case 6: hk_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tk6); hv_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tv6); break;
            case 7: hk_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tk7); hv_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tv7); break;
            case 8: hk_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tk8); hv_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tv8); break;
            default: hk_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tk9); hv_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_tv9); break;
        }
    }
#endif
};

/// `b_cap = 5` strided-KV loader (16 RO buffers: `qb, nkb, nvb, blkb, ancb, metab, hk0..hk4, hv0..hv4`).
/// Per-lane `hk_st2` / `hv_st2` live in `metab[m_off + 11..12]` (stride-3 is always 1).
struct AttnSparseBlockB5StridedLoader {
    QS_STATIC_CONSTEXPR int kBCap = 5;
    QS_STATIC_CONSTEXPR int kMetaLaneStride = 16;
    QS_STATIC_CONSTEXPR int kGqa = 8;
    QS_STATIC_CONSTEXPR bool kPackedAncInMeta = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_qb[(size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* qb_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_qb);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* nkb_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_nkb);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* nvb_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_nvb);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int* blkb_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device int*>(b.qs__op_blkb);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int* metab_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device int*>(b.qs__op_metab);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint load_anc_mask(
        QS_CONST_REF(Bindings) b,
        const device int* metab,
        int m_off,
        int row_off,
        int s_loc
    ) {
        (void)metab;
        (void)m_off;
        return reinterpret_cast<const device uint*>(b.qs__op_ancb)[row_off + s_loc];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void select_hist_kv(
        QS_CONST_REF(Bindings) b,
        const device int* metab,
        int b_id,
        int m_off,
        thread const device bfloat*& hk_ptr,
        thread const device bfloat*& hv_ptr,
        thread long& hk_st1,
        thread long& hk_st2,
        thread long& hk_st3,
        thread long& hv_st1,
        thread long& hv_st2,
        thread long& hv_st3
    ) {
        hk_st1 = (long)(((ulong)(uint)metab[m_off + 5] << 32) | (ulong)(uint)metab[m_off + 4]);
        hk_st2 = (long)(uint)metab[m_off + 11];
        hk_st3 = (long)(uint)metab[m_off + 13];
        hv_st1 = (long)(((ulong)(uint)metab[m_off + 7] << 32) | (ulong)(uint)metab[m_off + 6]);
        hv_st2 = (long)(uint)metab[m_off + 12];
        hv_st3 = (long)(uint)metab[m_off + 14];
        switch (b_id) {
            case 0: hk_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_hk0); hv_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_hv0); break;
            case 1: hk_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_hk1); hv_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_hv1); break;
            case 2: hk_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_hk2); hv_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_hv2); break;
            case 3: hk_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_hk3); hv_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_hv3); break;
            default: hk_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_hk4); hv_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_hv4); break;
        }
    }
#endif
};

struct AttnSparseBlockPmlStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device float* pacc_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device float*>(b.qs__op_pacc);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device float* pml_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device float*>(b.qs__op_pml);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

/// PR-10: Batched TG-shared BF16 sparse+dense (`KB==0`) block attention partials (`b_cap <= 10`, `D=256`, `GQA=8`).
/// Exact 0-ULP port of turbonax `src/attention/qsa.metal` (`QSA_KERNEL == 34`).
/// Grid: `(NS, Hk, M_chunk)`, TG: `(256, 1, 1)` (8 simdgroups = GQA 8).
/// Static threadgroup SRAM: `8,288 B <= 16 KiB`.
struct AttnSparseBlockBatchBf16Core {
#if defined(__METAL_VERSION__)
    static QS_DEVICE QS_FORCEINLINE float bf_lo(uint w) { return as_type<float>(w << 16); }
    static QS_DEVICE QS_FORCEINLINE float bf_hi(uint w) { return as_type<float>(w & 0xffff0000u); }

    static QS_DEVICE QS_FORCEINLINE void unpack8_f32(uint4 r, thread float* f) {
        f[0] = bf_lo(r.x); f[1] = bf_hi(r.x);
        f[2] = bf_lo(r.y); f[3] = bf_hi(r.y);
        f[4] = bf_lo(r.z); f[5] = bf_hi(r.z);
        f[6] = bf_lo(r.w); f[7] = bf_hi(r.w);
    }

    static QS_DEVICE QS_FORCEINLINE uint4 pack8_bf16(thread const bfloat* e) {
        return uint4(
            as_type<uint>(metal::vec<bfloat, 2>(e[0], e[1])),
            as_type<uint>(metal::vec<bfloat, 2>(e[2], e[3])),
            as_type<uint>(metal::vec<bfloat, 2>(e[4], e[5])),
            as_type<uint>(metal::vec<bfloat, 2>(e[6], e[7])));
    }

    static QS_DEVICE QS_FORCEINLINE float reduce8(thread float* v, ushort lane) {
        const bool b4 = (lane & 16u) != 0u;
        const bool b3 = (lane & 8u) != 0u;
        const bool b2 = (lane & 4u) != 0u;
        float w[4];
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            w[i] = (b4 ? v[i + 4] : v[i]) + metal::simd_shuffle_xor(b4 ? v[i] : v[i + 4], ushort(16));
        }
        float x[2];
        #pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
            x[i] = (b3 ? w[i + 2] : w[i]) + metal::simd_shuffle_xor(b3 ? w[i] : w[i + 2], ushort(8));
        }
        float y = (b2 ? x[1] : x[0]) + metal::simd_shuffle_xor(b2 ? x[0] : x[1], ushort(4));
        y += metal::simd_shuffle_xor(y, ushort(1));
        return y + metal::simd_shuffle_xor(y, ushort(2));
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_TIDX_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        using namespace metal;

        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        constexpr int B_CAP_TREE = Loader::kBCap;
        constexpr int META_LANE_STRIDE = Loader::kMetaLaneStride;
        constexpr int GQA = Loader::kGqa;

        struct SparseBatchSmem {
            uint4 k_tg[8][32];    // 4,096 B
            uint4 v_tg[8][32];    // 4,096 B
            int anc_pos[16];      //    64 B
            int nsel_tg;          //     4 B
            int n_anc_tg;         //     4 B
            uchar tok_ok_tg[8];   //     8 B
        };
        static_assert(sizeof(SparseBatchSmem) <= 8288u, "SparseBatchSmem exceeds declared 8288 B");
        static_assert(sizeof(SparseBatchSmem) <= 16384u, "SparseBatchSmem exceeds 16 KiB");
        threadgroup SparseBatchSmem& sm = *reinterpret_cast<threadgroup SparseBatchSmem*>(smem_raw);

        const int hk_id = int(qs_tgid3.y);
        const int s_glob = int(qs_tgid3.z);
        const int split = int(qs_tgid3.x);
        const ushort lane = ushort(QS_HW_LANE_ID());
        const int sgid = int(QS_HW_WARP_ID());
        const int tix = int(qs_tflat);
        const int head = hk_id * GQA + sgid;

        const int NS = p.qs__op_ns;
        const int CH = p.qs__op_ch;
        // Single-owner chunk/total row extents validated by host `validateSparseBlockBatchMeta` (#1643).
        const int M_chunk = p.qs__op_m_chunk;
        const int chunk_row0 = p.qs__op_chunk_row0;
        const long M_tot_l = long(p.qs__op_m_tot);
        const long bl_s2 = long(p.qs__op_bl_s2);

        const device bfloat* qb = Loader::qb_ptr(b);
        const device bfloat* nkb = Loader::nkb_ptr(b);
        const device bfloat* nvb = Loader::nvb_ptr(b);
        const device int* blkb = Loader::blkb_ptr(b);
        const device int* metab = Loader::metab_ptr(b);

        const int RATIO = metab[0];
        const float scale_log2e = as_type<float>(metab[1]) * 1.44269504088896340736f;
        const int n_act = metab[4];
        const long q_st1 = M_tot_l * 256l;
        const long q_st2 = 256l;
        const long q_st3 = 1l;
        const long nk_st1 = M_tot_l * 256l;
        const long nk_st2 = 256l;
        const long nk_st3 = 1l;
        const long nv_st1 = M_tot_l * 256l;
        const long nv_st2 = 256l;
        const long nv_st3 = 1l;

        int b_id = -1;
        int s_loc = 0;
        for (int bi = 0; bi < B_CAP_TREE; ++bi) {
            if (bi >= n_act) break;
            const int mb = 8 + bi * META_LANE_STRIDE;
            const int r0_loc = metab[mb + 0] - chunk_row0;
            const int wl = metab[mb + 1];
            if (s_glob >= r0_loc && s_glob < r0_loc + wl) {
                b_id = bi;
                s_loc = s_glob - r0_loc;
                break;
            }
        }
        if (b_id < 0 || s_glob >= M_chunk) return;

        const int m_off = 8 + b_id * META_LANE_STRIDE;
        const int row_off = metab[m_off + 0];
        const int qL = metab[m_off + 1];
        const int p0 = metab[m_off + 2];
        const int nb_blk_limit = metab[m_off + 3];
        const int nk_len = metab[m_off + 8];
        const int tree_mode = metab[m_off + 9];
        const int KB = metab[m_off + 10];
        if (row_off < 0 || qL < 0 || nk_len < 0 || s_loc < 0 ||
            row_off + s_loc >= int(M_tot_l) || row_off + nk_len > int(M_tot_l) ||
            (Loader::kPackedAncInMeta && tree_mode != 0 && s_loc >= 8))
        {
            return;
        }

        const device bfloat* hk_ptr = nullptr;
        const device bfloat* hv_ptr = nullptr;
        long hk_st1 = 0, hk_st2 = 0, hk_st3 = 1;
        long hv_st1 = 0, hv_st2 = 0, hv_st3 = 1;
        Loader::select_hist_kv(b, metab, b_id, m_off, hk_ptr, hv_ptr, hk_st1, hk_st2, hk_st3, hv_st1, hv_st2, hv_st3);

        const long bl_off = (long)(row_off + s_loc) * bl_s2;

        if (tix == 0) {
            int lo_b = 0;
            int hi_b = metal::min(metal::max(KB, 0), int(bl_s2));
            while (lo_b < hi_b) {
                const int mid_b = (lo_b + hi_b) >> 1;
                if (blkb[bl_off + (long)mid_b] != 0x7fffffff) {
                    lo_b = mid_b + 1;
                } else {
                    hi_b = mid_b;
                }
            }
            sm.nsel_tg = lo_b;
            if (tree_mode != 0) {
                const uint msk = Loader::load_anc_mask(b, metab, m_off, row_off, s_loc);
                int na = 0;
                const int lim = metal::min(nk_len, 16);
                for (int u = 0; u < lim; ++u) {
                    if ((msk >> u) & 1u) sm.anc_pos[na++] = p0 + u;
                }
                sm.n_anc_tg = na;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int nsel = sm.nsel_tg;
        const int sel_len = nsel * RATIO;

        int n_anc = 0;
        int hist_complete = 0;
        int n_htail = 0;
        int tail_start = 0;
        int tok_end = 0;
        int n_htail_eff = 0;
        int n_anc_tail_off = 0;
        int n_extra_node = 0;
        int L = 0;

        if (tree_mode != 0) {
            n_anc = sm.n_anc_tg;
            if (KB == 0) {
                hist_complete = 0;
                tail_start = 0;
                n_htail = p0;
                n_extra_node = 0;
                n_anc_tail_off = 0;
                n_htail_eff = p0;
                L = p0 + n_anc;
            } else {
                hist_complete = (p0 > 0) ? (p0 / RATIO) : 0;
                tail_start = hist_complete * RATIO;
                n_htail = (p0 > tail_start) ? (p0 - tail_start) : 0;
                n_extra_node = (nb_blk_limit > 0) ? ((n_htail + n_anc) / RATIO) : 0;
                if (n_extra_node > 0) {
                    n_anc_tail_off = n_extra_node * RATIO - n_htail;
                    n_htail_eff = 0;
                } else {
                    n_anc_tail_off = 0;
                    n_htail_eff = n_htail;
                }
                const int n_anc_tail = (n_anc > n_anc_tail_off) ? (n_anc - n_anc_tail_off) : 0;
                L = sel_len + n_htail_eff + n_anc_tail;
            }
        } else {
            const int pv = p0 + s_loc;
            const int complete = (pv + 1 > 0) ? ((pv + 1) / RATIO) : 0;
            tail_start = (KB == 0) ? 0 : (complete * RATIO);
            tok_end = metal::min(pv + 1, p0 + qL);
            const int ntail = (tok_end > tail_start) ? (tok_end - tail_start) : 0;
            L = (tok_end > 0) ? (sel_len + ntail) : 0;
        }

        const int j_lo = split * CH;
        const int j_hi = metal::min(j_lo + CH, L);

        const long q_base = (long)head * q_st1 + (long)(row_off + s_loc) * q_st2;
        const long hk_base = (long)hk_id * hk_st1;
        const long hv_base = (long)hk_id * hv_st1;
        const long nk_base = (long)hk_id * nk_st1 + (long)row_off * nk_st2;
        const long nv_base = (long)hk_id * nv_st1 + (long)row_off * nv_st2;
        const bool q_vec = (reinterpret_cast<ulong>(qb + q_base) & 15ul) == 0 && q_st3 == 1;
        const bool hk_vec = (p0 > 0) && (reinterpret_cast<ulong>(hk_ptr + hk_base) & 15ul) == 0 && hk_st3 == 1 && (hk_st2 & 7) == 0;
        const bool hv_vec = (p0 > 0) && (reinterpret_cast<ulong>(hv_ptr + hv_base) & 15ul) == 0 && hv_st3 == 1 && (hv_st2 & 7) == 0;
        const bool nk_vec = (reinterpret_cast<ulong>(nkb + nk_base) & 15ul) == 0 && nk_st3 == 1 && (nk_st2 & 7) == 0;
        const bool nv_vec = (reinterpret_cast<ulong>(nvb + nv_base) & 15ul) == 0 && nv_st3 == 1 && (nv_st2 & 7) == 0;

        float qf[8];
        if (q_vec) {
            unpack8_f32(*((const device uint4*)(qb + q_base) + lane), qf);
        } else {
            for (int d = 0; d < 8; ++d) qf[d] = float(qb[q_base + (long)(lane * 8 + d) * q_st3]);
        }
        #pragma clang loop unroll(full)
        for (int d = 0; d < 8; ++d) qf[d] *= scale_log2e;

        float m_acc = -3.0e38f;
        float l_acc = 0.0f;
        float acc[8];
        #pragma clang loop unroll(full)
        for (int d = 0; d < 8; ++d) acc[d] = 0.0f;

        const int kL_tot = p0 + nk_len;

        if (j_lo < j_hi) {
            const int n_batches = CH >> 3;
            for (int bi = 0; bi < n_batches; ++bi) {
                const int jb = j_lo + bi * 8;
                if (jb >= j_hi) break;
                if (bi > 0) threadgroup_barrier(mem_flags::mem_threadgroup);

                for (int i = sgid; i < 8; i += GQA) {
                    const int vi = jb + i;
                    int pos_raw = 0;
                    bool ok_t = false;
                    if (vi < j_hi) {
                        if (tree_mode != 0) {
                            if (vi < sel_len) {
                                const int b_i = vi / RATIO;
                                const int r_in_b = vi - b_i * RATIO;
                                const int b_id_val = blkb[bl_off + (long)b_i];
                                if (b_id_val >= hist_complete) {
                                    const int eb = b_id_val - hist_complete;
                                    if (eb < n_extra_node) {
                                        const int slot = eb * RATIO + r_in_b;
                                        if (slot < n_htail) {
                                            pos_raw = tail_start + slot;
                                            ok_t = (pos_raw >= 0 && pos_raw < p0);
                                        } else {
                                            const int ai = slot - n_htail;
                                            pos_raw = (ai < n_anc) ? sm.anc_pos[ai] : 0;
                                            ok_t = (ai < n_anc && pos_raw >= p0 && pos_raw < kL_tot);
                                        }
                                    } else {
                                        ok_t = false;
                                    }
                                } else {
                                    pos_raw = b_id_val * RATIO + r_in_b;
                                    ok_t = (pos_raw >= 0 && pos_raw < p0);
                                }
                            } else if (vi < sel_len + n_htail_eff) {
                                pos_raw = tail_start + (vi - sel_len);
                                ok_t = (pos_raw >= 0 && pos_raw < p0);
                            } else {
                                const int ai = n_anc_tail_off + (vi - sel_len - n_htail_eff);
                                pos_raw = (ai < n_anc) ? sm.anc_pos[ai] : 0;
                                ok_t = (ai < n_anc && pos_raw >= p0 && pos_raw < kL_tot);
                            }
                        } else {
                            if (vi < sel_len) {
                                const int b_i = vi / RATIO;
                                pos_raw = blkb[bl_off + (long)b_i] * RATIO + (vi - b_i * RATIO);
                            } else {
                                pos_raw = tail_start + (vi - sel_len);
                            }
                            ok_t = (pos_raw >= 0 && pos_raw < tok_end);
                        }
                    }
                    if (lane == 0u) sm.tok_ok_tg[i] = ok_t ? 1u : 0u;
                    if (ok_t) {
                        const int pos = (kL_tot > 0) ? metal::clamp(pos_raw, 0, kL_tot - 1) : 0;
                        if (pos < p0) {
                            const long rb_k = hk_base + (long)pos * hk_st2;
                            if (hk_vec) {
                                sm.k_tg[i][lane] = *((const device uint4*)(hk_ptr + rb_k) + lane);
                            } else {
                                bfloat ke[8];
                                for (int d = 0; d < 8; ++d) ke[d] = bfloat(hk_ptr[rb_k + (long)(lane * 8 + d) * hk_st3]);
                                sm.k_tg[i][lane] = pack8_bf16(ke);
                            }
                            const long rb_v = hv_base + (long)pos * hv_st2;
                            if (hv_vec) {
                                sm.v_tg[i][lane] = *((const device uint4*)(hv_ptr + rb_v) + lane);
                            } else {
                                bfloat ve[8];
                                for (int d = 0; d < 8; ++d) ve[d] = bfloat(hv_ptr[rb_v + (long)(lane * 8 + d) * hv_st3]);
                                sm.v_tg[i][lane] = pack8_bf16(ve);
                            }
                        } else {
                            const long rb_k = nk_base + (long)(pos - p0) * nk_st2;
                            if (nk_vec) {
                                sm.k_tg[i][lane] = *((const device uint4*)(nkb + rb_k) + lane);
                            } else {
                                bfloat ke[8];
                                for (int d = 0; d < 8; ++d) ke[d] = bfloat(nkb[rb_k + (long)(lane * 8 + d) * nk_st3]);
                                sm.k_tg[i][lane] = pack8_bf16(ke);
                            }
                            const long rb_v = nv_base + (long)(pos - p0) * nv_st2;
                            if (nv_vec) {
                                sm.v_tg[i][lane] = *((const device uint4*)(nvb + rb_v) + lane);
                            } else {
                                bfloat ve[8];
                                for (int d = 0; d < 8; ++d) ve[d] = bfloat(nvb[rb_v + (long)(lane * 8 + d) * nv_st3]);
                                sm.v_tg[i][lane] = pack8_bf16(ve);
                            }
                        }
                    } else {
                        sm.k_tg[i][lane] = uint4(0);
                        sm.v_tg[i][lane] = uint4(0);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float part[8];
                #pragma clang loop unroll(full)
                for (int i = 0; i < 8; ++i) {
                    float kf[8];
                    unpack8_f32(sm.k_tg[i][lane], kf);
                    float a0 = qf[0] * kf[0], a1 = qf[1] * kf[1];
                    a0 = fma(qf[2], kf[2], a0); a1 = fma(qf[3], kf[3], a1);
                    a0 = fma(qf[4], kf[4], a0); a1 = fma(qf[5], kf[5], a1);
                    a0 = fma(qf[6], kf[6], a0); a1 = fma(qf[7], kf[7], a1);
                    part[i] = a0 + a1;
                }
                const float total = reduce8(part, lane);
                const bool lane_valid = (sm.tok_ok_tg[lane >> 2] != 0u) && (jb + int(lane >> 2) < j_hi);
                const float y = lane_valid ? total : -INFINITY;
                float bm = metal::max(y, simd_shuffle_xor(y, ushort(4)));
                bm = metal::max(bm, simd_shuffle_xor(bm, ushort(8)));
                bm = metal::max(bm, simd_shuffle_xor(bm, ushort(16)));
                const float m_new = metal::max(m_acc, bm);
                const float factor = (m_acc == -3.0e38f) ? 0.0f : qs_softmax_rescale_zero_exp2_f32(m_acc, m_new);
                const float p_wt = (m_new == -INFINITY) ? 0.0f : qs_softmax_rescale_zero_exp2_f32(y, m_new);
                float lb = p_wt + simd_shuffle_xor(p_wt, ushort(4));
                lb += simd_shuffle_xor(lb, ushort(8));
                lb += simd_shuffle_xor(lb, ushort(16));
                l_acc = l_acc * factor + lb;
                m_acc = m_new;
                #pragma clang loop unroll(full)
                for (int d = 0; d < 8; ++d) acc[d] *= factor;
                #pragma clang loop unroll(full)
                for (int i = 0; i < 8; ++i) {
                    float vf[8];
                    unpack8_f32(sm.v_tg[i][lane], vf);
                    const float pi = simd_shuffle(p_wt, ushort(4 * i));
                    #pragma clang loop unroll(full)
                    for (int d = 0; d < 8; ++d) acc[d] = fma(pi, vf[d], acc[d]);
                }
            }
        }

        device float* pacc = Store::pacc_ptr(b);
        device float* pml = Store::pml_ptr(b);
        const long pidx = ((long)head * (long)M_chunk + (long)s_glob) * (long)NS + (long)split;
        device float* pa = pacc + pidx * 256 + (long)lane * 8;
        *((device float4*)pa) = float4(acc[0], acc[1], acc[2], acc[3]);
        *((device float4*)(pa + 4)) = float4(acc[4], acc[5], acc[6], acc[7]);
        if (lane == 0u) {
            const bool empty = (j_lo >= j_hi) || (l_acc <= 0.0f);
            pml[pidx * 2] = empty ? -INFINITY : m_acc;
            pml[pidx * 2 + 1] = empty ? 0.0f : l_acc;
        }
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // QS_ATTN_SPARSE_BLOCK_BATCH_BF16_CORE_QKH_HPP
