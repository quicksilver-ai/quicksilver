// SPDX-License-Identifier: Apache-2.0
// Portable C++14 FUS-2 PR 2 Qwen4 sampling cores and hooks (SMP-05, SMP-06, SMP-07).
// Preserves exact 64-bin histogram zoom + tie fallback (SMP-05), 16-lane warp-shuffle K-way
// merge + min_p/top_p truncation (SMP-06), and sharded online softmax/argmax (SMP-07), with
// comptime served-shape policy tags on `.in` loaders (`V=248320, SHARDS=16, K_CAP=64, W=1|8`).
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

namespace qs_hooks {

struct SampleLogitsBf16W1M0Loader {
    QS_STATIC_CONSTEXPR bool kIsBf16 = true;
    QS_STATIC_CONSTEXPR bool kUseMask = false;
    QS_STATIC_CONSTEXPR qs_u32 kStaticV = 248320u;
    QS_STATIC_CONSTEXPR qs_u32 kStaticStride = 248320u;
    QS_STATIC_CONSTEXPR qs_u32 kStaticShards = 16u;
    QS_STATIC_CONSTEXPR qs_u32 kStaticW = 1u;
    QS_STATIC_CONSTEXPR qs_u32 kStaticKCap = 64u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_logits[ctx.col_idx]) + ctx.qs__op_lparams[0] + float(ctx.qs__op_suppress[0]);
    }
};

struct SampleLogitsBf16W8M1Loader {
    QS_STATIC_CONSTEXPR bool kIsBf16 = true;
    QS_STATIC_CONSTEXPR bool kUseMask = true;
    QS_STATIC_CONSTEXPR qs_u32 kStaticV = 248320u;
    QS_STATIC_CONSTEXPR qs_u32 kStaticStride = 248320u;
    QS_STATIC_CONSTEXPR qs_u32 kStaticShards = 16u;
    QS_STATIC_CONSTEXPR qs_u32 kStaticW = 8u;
    QS_STATIC_CONSTEXPR qs_u32 kStaticKCap = 64u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_logits[ctx.col_idx]) + ctx.qs__op_lparams[0] + float(ctx.qs__op_suppress[0]);
    }
};

struct SampleLogitsF32W1M0Loader {
    QS_STATIC_CONSTEXPR bool kIsBf16 = false;
    QS_STATIC_CONSTEXPR bool kUseMask = false;
    QS_STATIC_CONSTEXPR qs_u32 kStaticV = 248320u;
    QS_STATIC_CONSTEXPR qs_u32 kStaticStride = 248320u;
    QS_STATIC_CONSTEXPR qs_u32 kStaticShards = 16u;
    QS_STATIC_CONSTEXPR qs_u32 kStaticW = 1u;
    QS_STATIC_CONSTEXPR qs_u32 kStaticKCap = 64u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_logits[ctx.col_idx] + ctx.qs__op_lparams[0] + float(ctx.qs__op_suppress[0]);
    }
};

struct SampleLogitsF32W8M1Loader {
    QS_STATIC_CONSTEXPR bool kIsBf16 = false;
    QS_STATIC_CONSTEXPR bool kUseMask = true;
    QS_STATIC_CONSTEXPR qs_u32 kStaticV = 248320u;
    QS_STATIC_CONSTEXPR qs_u32 kStaticStride = 248320u;
    QS_STATIC_CONSTEXPR qs_u32 kStaticShards = 16u;
    QS_STATIC_CONSTEXPR qs_u32 kStaticW = 8u;
    QS_STATIC_CONSTEXPR qs_u32 kStaticKCap = 64u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_logits[ctx.col_idx] + ctx.qs__op_lparams[0] + float(ctx.qs__op_suppress[0]);
    }
};

struct StoreShardValsF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_shard_vals[ctx.col_idx] = v;
        return v;
    }
};

struct StoreShardIdsI32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_i32 id = (qs_i32)v;
        ctx.qs__op_shard_ids[ctx.col_idx] = id;
        return id;
    }
};

struct SampleMergeW1D0Loader {
    QS_STATIC_CONSTEXPR qs_u32 kStaticShards = 16u;
    QS_STATIC_CONSTEXPR qs_u32 kStaticKCap = 64u;
    QS_STATIC_CONSTEXPR qs_u32 kStaticW = 1u;
    QS_STATIC_CONSTEXPR bool kHasDraft = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_shard_vals[ctx.col_idx] + float(ctx.qs__op_shard_ids[ctx.col_idx])
             + ctx.qs__op_lparams[0] + float(ctx.qs__op_draft_toks[0]);
    }
};

struct SampleMergeW8D1Loader {
    QS_STATIC_CONSTEXPR qs_u32 kStaticShards = 16u;
    QS_STATIC_CONSTEXPR qs_u32 kStaticKCap = 64u;
    QS_STATIC_CONSTEXPR qs_u32 kStaticW = 8u;
    QS_STATIC_CONSTEXPR bool kHasDraft = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_shard_vals[ctx.col_idx] + float(ctx.qs__op_shard_ids[ctx.col_idx])
             + ctx.qs__op_lparams[0] + float(ctx.qs__op_draft_toks[0]);
    }
};

struct StoreMergeProbsF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_topk_probs[ctx.col_idx] = v;
        ctx.qs__op_accept_p[0] = v;
        return v;
    }
};

struct StoreMergeIdsI32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_i32 id = (qs_i32)v;
        ctx.qs__op_topk_ids[ctx.col_idx] = id;
        return id;
    }
};

struct StorePmassF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_pmass[ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

#if defined(__METAL_VERSION__)
template <bool IsBf16>
struct QsLogitReader;

template <>
struct QsLogitReader<true> {
    typedef const device bfloat* ptr_t;
    static inline ptr_t rowPtr(const device qs_bf16* base, size_t row_off) {
        return reinterpret_cast<const device bfloat*>(base) + row_off;
    }
    static inline float load(ptr_t src, uint col) {
        return float(src[col]);
    }
};

template <>
struct QsLogitReader<false> {
    typedef const device float* ptr_t;
    static inline ptr_t rowPtr(const device float* base, size_t row_off) {
        return base + row_off;
    }
    static inline float load(ptr_t src, uint col) {
        return src[col];
    }
};

static inline void qs_smp05_sort_desc(threadgroup float* vals, threadgroup int* ids, uint n) {
    for (uint i = 1u; i < n; ++i) {
        const float vv = vals[i];
        const int ii = ids[i];
        int j = int(i) - 1;
        while (j >= 0 && (vv > vals[j] || (vv == vals[j] && ii < ids[j]))) {
            vals[j + 1] = vals[j];
            ids[j + 1] = ids[j];
            --j;
        }
        vals[j + 1] = vv;
        ids[j + 1] = ii;
    }
}

static inline void qs_smp05_sort_ids_asc(threadgroup int* ids, uint n) {
    for (uint i = 1u; i < n; ++i) {
        const int ii = ids[i];
        int j = int(i) - 1;
        while (j >= 0 && ids[j] > ii) {
            ids[j + 1] = ids[j];
            --j;
        }
        ids[j + 1] = ii;
    }
}

static inline uint qs_smp05_f32_to_ord(float x) {
    if (x == 0.0f) x = 0.0f;
    uint u = as_type<uint>(x);
    return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
}

static inline float qs_smp05_ord_to_f32(uint o) {
    uint u = (o & 0x80000000u) ? (o ^ 0x80000000u) : (~o);
    return as_type<float>(u);
}

struct QsSmp05Smem {
    float tg_mx[8];
    float tg_mn[8];
    int tg_id[8];
    uint tg_adm[8];
    float sh_mx;
    float sh_mn;
    int sh_id;
    uint sh_adm;
    atomic_uint bin_cnt[64];
    float a_val[64];
    int a_id[64];
    atomic_uint a_n;
    float b_val[256];
    int b_id[256];
    atomic_uint b_n;
    uint sh_ord_hi;
    uint sh_ord_lo;
    uint sh_use_lin;
    uint sh_mode;
    uint sh_cb;
    uint sh_tie_ord;
    uint sh_ccb;
    uint sh_col_lo;
    uint sh_col_hi;
    uint sh_col_done;
    uint sh_out_cnt;
    uint sg_cnt[8];
};
static_assert(sizeof(QsSmp05Smem) <= 3056u, "QsSmp05Smem exceeds 3056 bytes");

struct QsSmp06Smem {
    float top_v[64];
    int top_id[64];
};
static_assert(sizeof(QsSmp06Smem) <= 512u, "QsSmp06Smem exceeds 512 bytes");

struct QsSmp07Smem {
    float tg_mx[8];
    int tg_id[8];
    float tg_sum[8];
    uint tg_adm[8];
};
static_assert(sizeof(QsSmp07Smem) <= 128u, "QsSmp07Smem exceeds 128 bytes");
#endif

/// SMP-05: 80/16-shard top-K (K_CAP=64) selection core (`smem_bytes = 3200`).
/// Grid: `(SHARDS, B * W, 1)`, TG: `(256, 1, 1)`.
struct SamplingTopkShardCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t L;
        constexpr bool IS_BF16 = L::kIsBf16;
        constexpr bool USE_MASK = L::kUseMask;
        constexpr uint V = L::kStaticV;
        constexpr uint STRIDE = L::kStaticStride;
        constexpr uint SHARDS = L::kStaticShards;
        constexpr uint W = L::kStaticW;
        constexpr uint K_CAP = L::kStaticKCap;
        constexpr float MASKED = -INFINITY;
        (void)p;

        const uint row = QS_BLOCK_IDX_Y();
        const uint shard = QS_BLOCK_IDX_X();
        const uint tid = QS_THREAD_IDX_X();
        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        const uint b_idx = (W == 1u) ? row : (row / W);

        const device float* LPARAMS = b.qs__op_lparams;
        const device qs_u8* SUPPRESS = b.qs__op_suppress;
        device float* SHARD_VALS = b.qs__op_shard_vals;
        device int* SHARD_IDS = reinterpret_cast<device int*>(b.qs__op_shard_ids);

        const float temp = LPARAMS[b_idx * 4u + 0u];
        const uint top_k = uint(LPARAMS[b_idx * 4u + 1u]);
        const bool sampled = temp > 0.0f;
        const bool unit_t = (!sampled || temp == 1.0f);
        const uint k_lim = (!sampled || top_k == 1u) ? 1u : metal::min(metal::max(top_k, 1u), K_CAP);

        constexpr uint chunk = (V + SHARDS - 1u) / SHARDS;
        const uint lo = shard * chunk;
        const uint hi = metal::min(V, lo + chunk);
        const size_t row_off = size_t(row) * size_t(STRIDE);
        const typename QsLogitReader<IS_BF16>::ptr_t src = QsLogitReader<IS_BF16>::rowPtr(b.qs__op_logits, row_off);
        const size_t out_base = (size_t(row) * size_t(SHARDS) + size_t(shard)) * size_t(K_CAP);

        threadgroup QsSmp05Smem* sm = reinterpret_cast<threadgroup QsSmp05Smem*>(smem);

        // Pass 1: exact shard max, min, argmax, and valid count.
        float mx = MASKED;
        float mn = INFINITY;
        int best_id = int(V);
        uint adm = 0u;

        for (uint col = lo + tid; col < hi; col += 256u) {
            if (USE_MASK) {
                if (SUPPRESS[col]) continue;
            }
            const float raw = QsLogitReader<IS_BF16>::load(src, col);
            if (isnan(raw) || raw == MASKED) continue;
            const float v = unit_t ? raw : (raw / temp);
            if (isnan(v) || v == MASKED) continue;
            ++adm;
            if (v > mx || (v == mx && int(col) < best_id)) {
                mx = v;
                best_id = int(col);
            }
            if (v < mn) mn = v;
        }

        float lmx = mx;
        int lbi = best_id;
        for (uint off = 16u; off > 0u; off >>= 1) {
            const float om = simd_shuffle_xor(lmx, off);
            const int oi = simd_shuffle_xor(lbi, off);
            if (om > lmx || (om == lmx && oi < lbi)) { lmx = om; lbi = oi; }
        }
        const float lmn = simd_min(mn);
        const uint ladm = simd_sum(adm);

        if (lane == 0u) {
            sm->tg_mx[sg] = lmx;
            sm->tg_mn[sg] = lmn;
            sm->tg_id[sg] = lbi;
            sm->tg_adm[sg] = ladm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float gmx = MASKED;
            float gmn = INFINITY;
            int gid = int(V);
            uint gadm = 0u;
            for (uint s = 0u; s < 8u; ++s) {
                gadm += sm->tg_adm[s];
                if (sm->tg_mx[s] > gmx || (sm->tg_mx[s] == gmx && sm->tg_id[s] < gid)) {
                    gmx = sm->tg_mx[s];
                    gid = sm->tg_id[s];
                }
                if (sm->tg_mn[s] < gmn) gmn = sm->tg_mn[s];
            }
            sm->sh_mx = gmx;
            sm->sh_mn = gmn;
            sm->sh_id = gid;
            sm->sh_adm = gadm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float smx = sm->sh_mx;
        const float smin = sm->sh_mn;
        const int sbi = sm->sh_id;
        const uint sadm = sm->sh_adm;

        if (sadm == 0u || isnan(smx) || smx <= -1e30f) {
            for (uint i = tid; i < K_CAP; i += 256u) {
                SHARD_VALS[out_base + i] = MASKED;
                SHARD_IDS[out_base + i] = -1;
            }
            return;
        }

        if (k_lim == 1u) {
            for (uint i = tid; i < K_CAP; i += 256u) {
                SHARD_VALS[out_base + i] = (i == 0u) ? smx : MASKED;
                SHARD_IDS[out_base + i] = (i == 0u) ? sbi : -1;
            }
            return;
        }

        constexpr uint NBINS = 64u;
        constexpr uint BCAP = 256u;
        constexpr uint ACAP = 64u;
        constexpr float SPAN = 20.0f;
        constexpr float INV_STEP = float(NBINS - 1u) / SPAN;

        if (sadm <= BCAP) {
            if (tid == 0u) atomic_store_explicit(&sm->b_n, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint col = lo + tid; col < hi; col += 256u) {
                if (USE_MASK) if (SUPPRESS[col]) continue;
                const float raw = QsLogitReader<IS_BF16>::load(src, col);
                if (isnan(raw) || raw == MASKED) continue;
                const float v = unit_t ? raw : (raw / temp);
                if (isnan(v) || v == MASKED) continue;
                const uint bpos = atomic_fetch_add_explicit(&sm->b_n, 1u, memory_order_relaxed);
                if (bpos < BCAP) { sm->b_val[bpos] = v; sm->b_id[bpos] = int(col); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                const uint bn = metal::min(atomic_load_explicit(&sm->b_n, memory_order_relaxed), BCAP);
                qs_smp05_sort_desc(sm->b_val, sm->b_id, bn);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint out_n = metal::min(k_lim, sadm);
            for (uint i = tid; i < K_CAP; i += 256u) {
                SHARD_VALS[out_base + i] = (i < out_n) ? sm->b_val[i] : MASKED;
                SHARD_IDS[out_base + i] = (i < out_n) ? sm->b_id[i] : -1;
            }
            return;
        }

        const uint ord_rmax = qs_smp05_f32_to_ord(smx);
        const uint ord_rmin = qs_smp05_f32_to_ord(smin);

        if (tid == 0u) {
            sm->sh_ord_hi = ord_rmax;
            sm->sh_ord_lo = ord_rmin;
            sm->sh_use_lin = 1u;
            sm->sh_mode = (ord_rmin >= ord_rmax) ? 2u : 0u;
            sm->sh_cb = 0u;
            sm->sh_tie_ord = ord_rmax;
            sm->sh_out_cnt = k_lim;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sm->sh_mode == 0u) {
            for (uint zoom = 0u; zoom < 8u; ++zoom) {
                if (tid < NBINS) {
                    atomic_store_explicit(&sm->bin_cnt[tid], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint o_hi = sm->sh_ord_hi;
                const uint o_lo = sm->sh_ord_lo;
                const bool use_lin = (sm->sh_use_lin != 0u);
                const ulong span_u = ulong(o_hi) - ulong(o_lo) + 1ul;
                const ulong step_u = use_lin ? 1ul : ((span_u + ulong(NBINS) - 1ul) / ulong(NBINS));

                uint loc_above = 0u;
                for (uint col = lo + tid; col < hi; col += 256u) {
                    if (USE_MASK) if (SUPPRESS[col]) continue;
                    const float raw = QsLogitReader<IS_BF16>::load(src, col);
                    if (isnan(raw) || raw == MASKED) continue;
                    const float v = unit_t ? raw : (raw / temp);
                    if (isnan(v) || v == MASKED) continue;
                    const uint vo = qs_smp05_f32_to_ord(v);
                    if (vo > o_hi) {
                        ++loc_above;
                    } else if (vo >= o_lo) {
                        uint bin;
                        if (use_lin) {
                            const float diff = smx - v;
                            if (diff <= 0.0f) bin = 0u;
                            else if (diff >= SPAN) bin = NBINS - 1u;
                            else bin = metal::min(NBINS - 2u, uint(diff * INV_STEP));
                        } else {
                            bin = uint((ulong(o_hi) - ulong(vo)) / step_u);
                        }
                        atomic_fetch_add_explicit(&sm->bin_cnt[bin], 1u, memory_order_relaxed);
                    }
                }
                loc_above = simd_sum(loc_above);
                if (lane == 0u) sm->sg_cnt[sg] = loc_above;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tid == 0u) {
                    uint above_c = 0u;
                    for (uint s = 0u; s < 8u; ++s) above_c += sm->sg_cnt[s];

                    if (above_c >= k_lim) {
                        sm->sh_tie_ord = o_hi;
                        sm->sh_mode = 2u;
                    } else {
                        uint cc = above_c;
                        uint cb = NBINS - 1u;
                        uint cb_cnt = 0u;
                        for (uint i = 0u; i < NBINS; ++i) {
                            const uint bc = atomic_load_explicit(&sm->bin_cnt[i], memory_order_relaxed);
                            if (bc > 0u && cc + bc >= k_lim) {
                                cb = i;
                                cb_cnt = bc;
                                break;
                            }
                            cc += bc;
                        }

                        if (cb_cnt <= BCAP) {
                            sm->sh_cb = cb;
                            sm->sh_mode = 1u;
                        } else if (use_lin) {
                            if (cb == 0u) {
                                const float lo_f = smx - 1.0f / INV_STEP;
                                const uint o_lf = qs_smp05_f32_to_ord(lo_f);
                                const uint nl = metal::max(o_lo, (o_lf > 16u) ? (o_lf - 16u) : 0u);
                                if (nl >= o_hi) {
                                    sm->sh_tie_ord = o_hi;
                                    sm->sh_mode = 2u;
                                } else {
                                    sm->sh_ord_hi = o_hi;
                                    sm->sh_ord_lo = nl;
                                    sm->sh_use_lin = 0u;
                                }
                            } else if (cb == NBINS - 1u) {
                                const uint o_sp = qs_smp05_f32_to_ord(smx - SPAN);
                                const uint nh = metal::min(o_hi, (o_sp <= 0xFFFFFFEFu) ? (o_sp + 16u) : o_sp);
                                if (o_lo >= nh) {
                                    sm->sh_tie_ord = nh;
                                    sm->sh_mode = 2u;
                                } else {
                                    sm->sh_ord_hi = nh;
                                    sm->sh_ord_lo = o_lo;
                                    sm->sh_use_lin = 0u;
                                }
                            } else {
                                const float hi_f = smx - float(cb) / INV_STEP;
                                const float lo_f = (cb == NBINS - 2u) ? (smx - SPAN) : (smx - float(cb + 1u) / INV_STEP);
                                const uint o_hi_f = qs_smp05_f32_to_ord(hi_f);
                                const uint o_lo_f = qs_smp05_f32_to_ord(lo_f);
                                const uint nh = metal::min(o_hi, (o_hi_f <= 0xFFFFFFEFu) ? (o_hi_f + 16u) : o_hi_f);
                                const uint nl = metal::max(o_lo, (o_lo_f > 16u) ? (o_lo_f - 16u) : 0u);
                                if (nl >= nh) {
                                    sm->sh_tie_ord = nh;
                                    sm->sh_mode = 2u;
                                } else {
                                    sm->sh_ord_hi = nh;
                                    sm->sh_ord_lo = nl;
                                    sm->sh_use_lin = 0u;
                                }
                            }
                        } else {
                            const ulong nh = ulong(o_hi) - ulong(cb) * step_u;
                            const ulong cand_lo = ulong(o_hi) + 1ul;
                            const ulong sub_lo = ulong(cb + 1u) * step_u;
                            const ulong nl = (cand_lo > sub_lo) ? metal::max(ulong(o_lo), cand_lo - sub_lo) : ulong(o_lo);
                            if (nl >= nh || step_u == 1ul || zoom == 7u) {
                                sm->sh_tie_ord = uint(nh);
                                sm->sh_mode = 2u;
                            } else {
                                sm->sh_ord_hi = uint(nh);
                                sm->sh_ord_lo = uint(nl);
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sm->sh_mode != 0u) break;
            }
        }

        if (sm->sh_mode == 1u) {
            if (tid == 0u) {
                atomic_store_explicit(&sm->a_n, 0u, memory_order_relaxed);
                atomic_store_explicit(&sm->b_n, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint o_hi = sm->sh_ord_hi;
            const uint o_lo = sm->sh_ord_lo;
            const bool use_lin = (sm->sh_use_lin != 0u);
            const ulong span_u = ulong(o_hi) - ulong(o_lo) + 1ul;
            const ulong step_u = use_lin ? 1ul : ((span_u + ulong(NBINS) - 1ul) / ulong(NBINS));
            const uint cb = sm->sh_cb;

            for (uint col = lo + tid; col < hi; col += 256u) {
                if (USE_MASK) if (SUPPRESS[col]) continue;
                const float raw = QsLogitReader<IS_BF16>::load(src, col);
                if (isnan(raw) || raw == MASKED) continue;
                const float v = unit_t ? raw : (raw / temp);
                if (isnan(v) || v == MASKED) continue;
                const uint vo = qs_smp05_f32_to_ord(v);
                bool in_a = false;
                bool in_b = false;
                if (vo > o_hi) {
                    in_a = true;
                } else if (vo >= o_lo) {
                    uint bin;
                    if (use_lin) {
                        const float diff = smx - v;
                        if (diff <= 0.0f) bin = 0u;
                        else if (diff >= SPAN) bin = NBINS - 1u;
                        else bin = metal::min(NBINS - 2u, uint(diff * INV_STEP));
                    } else {
                        bin = uint((ulong(o_hi) - ulong(vo)) / step_u);
                    }
                    if (bin < cb) in_a = true;
                    else if (bin == cb) in_b = true;
                }
                if (in_a) {
                    const uint apos = atomic_fetch_add_explicit(&sm->a_n, 1u, memory_order_relaxed);
                    if (apos < ACAP) { sm->a_val[apos] = v; sm->a_id[apos] = int(col); }
                } else if (in_b) {
                    const uint bpos = atomic_fetch_add_explicit(&sm->b_n, 1u, memory_order_relaxed);
                    if (bpos < BCAP) { sm->b_val[bpos] = v; sm->b_id[bpos] = int(col); }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                const uint an = metal::min(atomic_load_explicit(&sm->a_n, memory_order_relaxed), ACAP);
                const uint bn = metal::min(atomic_load_explicit(&sm->b_n, memory_order_relaxed), BCAP);
                qs_smp05_sort_desc(sm->a_val, sm->a_id, an);
                qs_smp05_sort_desc(sm->b_val, sm->b_id, bn);
                const uint need = (k_lim > an) ? metal::min(k_lim - an, bn) : 0u;
                for (uint i = 0u; i < need; ++i) {
                    sm->a_val[an + i] = sm->b_val[i];
                    sm->a_id[an + i] = sm->b_id[i];
                }
                sm->sh_out_cnt = metal::min(k_lim, an + need);
            }
        } else {
            if (tid == 0u) {
                atomic_store_explicit(&sm->a_n, 0u, memory_order_relaxed);
                sm->sh_col_lo = lo;
                sm->sh_col_hi = hi;
                sm->sh_col_done = 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint tie_o = sm->sh_tie_ord;
            for (uint col = lo + tid; col < hi; col += 256u) {
                if (USE_MASK) if (SUPPRESS[col]) continue;
                const float raw = QsLogitReader<IS_BF16>::load(src, col);
                if (isnan(raw) || raw == MASKED) continue;
                const float v = unit_t ? raw : (raw / temp);
                if (isnan(v) || v == MASKED) continue;
                if (qs_smp05_f32_to_ord(v) > tie_o) {
                    const uint apos = atomic_fetch_add_explicit(&sm->a_n, 1u, memory_order_relaxed);
                    if (apos < ACAP) { sm->a_val[apos] = v; sm->a_id[apos] = int(col); }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint cz = 0u; cz < 3u; ++cz) {
                if (tid < NBINS) {
                    atomic_store_explicit(&sm->bin_cnt[tid], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint clo = sm->sh_col_lo;
                const uint chi = sm->sh_col_hi;
                const uint cspan = metal::max(1u, chi - clo);
                const uint an_cur = metal::min(atomic_load_explicit(&sm->a_n, memory_order_relaxed), ACAP);
                const uint need = (k_lim > an_cur) ? (k_lim - an_cur) : 0u;
                if (need == 0u) {
                    if (tid == 0u) sm->sh_col_done = 1u;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    break;
                }

                for (uint col = clo + tid; col < chi; col += 256u) {
                    if (USE_MASK) if (SUPPRESS[col]) continue;
                    const float raw = QsLogitReader<IS_BF16>::load(src, col);
                    if (isnan(raw) || raw == MASKED) continue;
                    const float v = unit_t ? raw : (raw / temp);
                    if (isnan(v) || v == MASKED) continue;
                    if (qs_smp05_f32_to_ord(v) == tie_o) {
                        const uint cbin = metal::min(NBINS - 1u, uint((ulong(col - clo) * ulong(NBINS)) / ulong(cspan)));
                        atomic_fetch_add_explicit(&sm->bin_cnt[cbin], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tid == 0u) {
                    uint cc = 0u;
                    uint ccb = NBINS - 1u;
                    uint ccb_cnt = 0u;
                    for (uint i = 0u; i < NBINS; ++i) {
                        const uint bc = atomic_load_explicit(&sm->bin_cnt[i], memory_order_relaxed);
                        if (bc > 0u && cc + bc >= need) {
                            ccb = i;
                            ccb_cnt = bc;
                            break;
                        }
                        cc += bc;
                    }
                    sm->sh_ccb = ccb;
                    if (ccb_cnt <= BCAP || cspan <= NBINS || cz == 2u) {
                        sm->sh_col_done = 1u;
                    } else {
                        const uint nlo = clo + uint((ulong(ccb) * ulong(cspan)) / ulong(NBINS));
                        const uint nhi = metal::min(chi, clo + uint(((ulong(ccb + 1u) * ulong(cspan)) + ulong(NBINS - 1u)) / ulong(NBINS)));
                        sm->sh_col_lo = nlo;
                        sm->sh_col_hi = metal::max(nlo + 1u, nhi);
                    }
                    atomic_store_explicit(&sm->b_n, 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint ccb = sm->sh_ccb;
                const bool collect_b = (sm->sh_col_done != 0u);
                for (uint col = clo + tid; col < chi; col += 256u) {
                    if (USE_MASK) if (SUPPRESS[col]) continue;
                    const float raw = QsLogitReader<IS_BF16>::load(src, col);
                    if (isnan(raw) || raw == MASKED) continue;
                    const float v = unit_t ? raw : (raw / temp);
                    if (isnan(v) || v == MASKED) continue;
                    if (qs_smp05_f32_to_ord(v) == tie_o) {
                        const uint cbin = metal::min(NBINS - 1u, uint((ulong(col - clo) * ulong(NBINS)) / ulong(cspan)));
                        if (cbin < ccb) {
                            const uint apos = atomic_fetch_add_explicit(&sm->a_n, 1u, memory_order_relaxed);
                            if (apos < ACAP) { sm->a_val[apos] = v; sm->a_id[apos] = int(col); }
                        } else if (collect_b && cbin == ccb) {
                            const uint bpos = atomic_fetch_add_explicit(&sm->b_n, 1u, memory_order_relaxed);
                            if (bpos < BCAP) sm->b_id[bpos] = int(col);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (collect_b) break;
            }

            if (tid == 0u) {
                const uint an = metal::min(atomic_load_explicit(&sm->a_n, memory_order_relaxed), ACAP);
                const uint bn = metal::min(atomic_load_explicit(&sm->b_n, memory_order_relaxed), BCAP);
                qs_smp05_sort_desc(sm->a_val, sm->a_id, an);
                qs_smp05_sort_ids_asc(sm->b_id, bn);
                const float tie_v = qs_smp05_ord_to_f32(tie_o);
                const uint need = (k_lim > an) ? metal::min(k_lim - an, bn) : 0u;
                for (uint i = 0u; i < need; ++i) {
                    sm->a_val[an + i] = tie_v;
                    sm->a_id[an + i] = sm->b_id[i];
                }
                sm->sh_out_cnt = metal::min(k_lim, an + need);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint out_n = sm->sh_out_cnt;
        for (uint i = tid; i < K_CAP; i += 256u) {
            SHARD_VALS[out_base + i] = (i < out_n) ? sm->a_val[i] : MASKED;
            SHARD_IDS[out_base + i] = (i < out_n) ? sm->a_id[i] : -1;
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

/// SMP-06: 16-lane warp-shuffle K-way merge + min_p/top_p truncation (`smem_bytes = 512`).
/// Grid: `(1, B * W, 1)`, TG: `(256, 1, 1)`.
struct SamplingTopkMergeCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t L;
        constexpr uint SHARDS = L::kStaticShards;
        constexpr uint K_CAP = L::kStaticKCap;
        constexpr uint W = L::kStaticW;
        constexpr bool HAS_DRAFT = L::kHasDraft;
        constexpr float MASKED = -INFINITY;
        (void)p;

        const uint row = QS_BLOCK_IDX_Y();
        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        if (sg != 0u) return;

        const device float* SHARD_VALS = b.qs__op_shard_vals;
        const device int* SHARD_IDS = reinterpret_cast<const device int*>(b.qs__op_shard_ids);
        const device float* LPARAMS = b.qs__op_lparams;
        const device int* DRAFT_TOKS = reinterpret_cast<const device int*>(b.qs__op_draft_toks);
        device int* TOPK_IDS = reinterpret_cast<device int*>(b.qs__op_topk_ids);
        device float* TOPK_PROBS = b.qs__op_topk_probs;
        device float* ACCEPT_P = b.qs__op_accept_p;

        const uint b_idx = (W == 1u) ? row : (row / W);
        const float temp = LPARAMS[b_idx * 4u + 0u];
        const uint top_k = uint(LPARAMS[b_idx * 4u + 1u]);
        const float top_p = LPARAMS[b_idx * 4u + 2u];
        const float min_p = LPARAMS[b_idx * 4u + 3u];
        const bool sampled = temp > 0.0f;
        const uint k_lim = (!sampled || top_k == 1u) ? 1u : metal::min(metal::max(top_k, 1u), K_CAP);

        const size_t row_shard_base = size_t(row) * size_t(SHARDS) * size_t(K_CAP);
        const size_t lane_base = row_shard_base + size_t(lane) * size_t(K_CAP);
        const device float* lane_vals = SHARD_VALS + lane_base;
        const device int* lane_ids = SHARD_IDS + lane_base;
        uint ptr = 0u;
        float v_cur = MASKED;
        int id_cur = 0x7FFFFFFF;
        if (lane < SHARDS) {
            const int lid = lane_ids[0];
            const float lv = lane_vals[0];
            if (lid >= 0 && lv > MASKED) {
                v_cur = lv;
                id_cur = lid;
            }
        }

        threadgroup QsSmp06Smem* sm = reinterpret_cast<threadgroup QsSmp06Smem*>(smem);
        uint k_cnt = 0u;

        for (uint step = 0u; step < k_lim; ++step) {
            float bv = v_cur;
            int bi = id_cur;
            uint bl = lane;
            for (uint off = 16u; off > 0u; off >>= 1) {
                const float ov = simd_shuffle_xor(bv, off);
                const int oi = simd_shuffle_xor(bi, off);
                const uint ol = simd_shuffle_xor(bl, off);
                if (ov > bv || (ov == bv && (oi < bi || (oi == bi && ol < bl)))) {
                    bv = ov;
                    bi = oi;
                    bl = ol;
                }
            }
            if (bi == 0x7FFFFFFF || bv == MASKED) break;
            if (lane == 0u) {
                sm->top_v[step] = bv;
                sm->top_id[step] = bi;
            }
            k_cnt = step + 1u;
            if (lane == bl) {
                ++ptr;
                v_cur = MASKED;
                id_cur = 0x7FFFFFFF;
                if (ptr < k_lim) {
                    const int lid = lane_ids[ptr];
                    const float lv = lane_vals[ptr];
                    if (lid >= 0 && lv > MASKED) {
                        v_cur = lv;
                        id_cur = lid;
                    }
                }
            }
        }

        const size_t out_base = size_t(row) * size_t(K_CAP);
        device int* out_ids = TOPK_IDS + out_base;
        device float* out_probs = TOPK_PROBS + out_base;
        if (lane == 0u) {
            if (k_cnt == 0u) {
                for (uint i = 0u; i < K_CAP; ++i) {
                    out_ids[i] = (i == 0u) ? 0 : -1;
                    out_probs[i] = (i == 0u) ? 1.0f : 0.0f;
                }
                ACCEPT_P[row] = 0.0f;
            } else if (!sampled || top_k == 1u) {
                const int best_tok = sm->top_id[0];
                for (uint i = 0u; i < K_CAP; ++i) {
                    out_ids[i] = (i == 0u) ? best_tok : -1;
                    out_probs[i] = (i == 0u) ? 1.0f : 0.0f;
                }
                float ap = 0.0f;
                if (HAS_DRAFT) {
                    if (DRAFT_TOKS[row] == best_tok) ap = 1.0f;
                }
                ACCEPT_P[row] = ap;
            } else {
                const float rmax = sm->top_v[0];
                const float min_p_cut = (min_p > 0.0f) ? (rmax + metal::log(min_p)) : MASKED;
                float topk_mass = 0.0f;
                for (uint i = 0u; i < k_cnt; ++i) {
                    topk_mass += metal::exp(sm->top_v[i] - rmax);
                }
                const bool has_p = (top_p > 0.0f && top_p < 1.0f);
                const float p_lim = top_p * topk_mass;
                float cm = 0.0f;
                uint kept_n = 0u;
                for (uint i = 0u; i < k_cnt; ++i) {
                    if (i > 0u && min_p > 0.0f && sm->top_v[i] < min_p_cut) break;
                    cm += metal::exp(sm->top_v[i] - rmax);
                    kept_n = i + 1u;
                    if (has_p && cm >= p_lim) break;
                }
                const float denom = (cm > 0.0f) ? cm : 1.0f;
                for (uint i = 0u; i < K_CAP; ++i) {
                    if (i < kept_n) {
                        out_ids[i] = sm->top_id[i];
                        out_probs[i] = metal::exp(sm->top_v[i] - rmax) / denom;
                    } else {
                        out_ids[i] = -1;
                        out_probs[i] = 0.0f;
                    }
                }
                float ap = 0.0f;
                if (HAS_DRAFT) {
                    const int dtok = DRAFT_TOKS[row];
                    if (dtok >= 0) {
                        for (uint i = 0u; i < kept_n; ++i) {
                            if (sm->top_id[i] == dtok) {
                                ap = metal::exp(sm->top_v[i] - rmax) / denom;
                                break;
                            }
                        }
                    }
                }
                ACCEPT_P[row] = ap;
            }
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

/// SMP-07: sharded online max / exp-mass / argmax core (`smem_bytes = 128`).
/// Grid: `(SHARDS, B * W, 1)`, TG: `(256, 1, 1)`.
struct SamplingMassCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t L;
        constexpr bool IS_BF16 = L::kIsBf16;
        constexpr bool USE_MASK = L::kUseMask;
        constexpr uint V = L::kStaticV;
        constexpr uint STRIDE = L::kStaticStride;
        constexpr uint SHARDS = L::kStaticShards;
        constexpr uint W = L::kStaticW;
        (void)p;

        const uint row = QS_BLOCK_IDX_Y();
        const uint shard = QS_BLOCK_IDX_X();
        const uint tid = QS_THREAD_IDX_X();
        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        const uint b_idx = (W == 1u) ? row : (row / W);

        const device float* LPARAMS = b.qs__op_lparams;
        const device qs_u8* SUPPRESS = b.qs__op_suppress;
        device float* PMASS = b.qs__op_pmass;

        const float temp = LPARAMS[b_idx * 4u + 0u];
        const bool sampled = temp > 0.0f;
        const bool unit_t = (!sampled || temp == 1.0f);

        constexpr uint chunk = (V + SHARDS - 1u) / SHARDS;
        const uint lo = shard * chunk;
        const uint hi = metal::min(V, lo + chunk);
        const size_t row_off = size_t(row) * size_t(STRIDE);
        const typename QsLogitReader<IS_BF16>::ptr_t src = QsLogitReader<IS_BF16>::rowPtr(b.qs__op_logits, row_off);

        float mx = -INFINITY;
        int best_id = int(V);
        float sum = 0.0f;
        uint adm = 0u;

        if (!sampled) {
            for (uint col = lo + tid; col < hi; col += 256u) {
                if (USE_MASK) {
                    if (SUPPRESS[col]) continue;
                }
                const float v = QsLogitReader<IS_BF16>::load(src, col);
                if (isnan(v) || v == -INFINITY) continue;
                ++adm;
                if (v > mx || (v == mx && int(col) < best_id)) {
                    mx = v;
                    best_id = int(col);
                }
            }
        } else if (unit_t) {
            for (uint col = lo + tid; col < hi; col += 256u) {
                if (USE_MASK) {
                    if (SUPPRESS[col]) continue;
                }
                const float v = QsLogitReader<IS_BF16>::load(src, col);
                if (isnan(v) || v == -INFINITY) continue;
                ++adm;
                if (v > mx || (v == mx && int(col) < best_id)) {
                    if (mx > -INFINITY && v > mx) sum *= metal::exp(mx - v);
                    mx = v;
                    best_id = int(col);
                }
                sum += metal::exp(v - mx);
            }
        } else {
            for (uint col = lo + tid; col < hi; col += 256u) {
                if (USE_MASK) {
                    if (SUPPRESS[col]) continue;
                }
                const float raw = QsLogitReader<IS_BF16>::load(src, col);
                if (isnan(raw) || raw == -INFINITY) continue;
                const float v = raw / temp;
                ++adm;
                if (v > mx || (v == mx && int(col) < best_id)) {
                    if (mx > -INFINITY && v > mx) sum *= metal::exp(mx - v);
                    mx = v;
                    best_id = int(col);
                }
                sum += metal::exp(v - mx);
            }
        }

        float smx = mx;
        int sbi = best_id;
        for (uint off = 16u; off > 0u; off >>= 1) {
            const float om = simd_shuffle_xor(smx, off);
            const int oi = simd_shuffle_xor(sbi, off);
            if (om > smx || (om == smx && oi < sbi)) { smx = om; sbi = oi; }
        }
        float ssum = sampled && mx > -INFINITY ? (sum * metal::exp(mx - smx)) : 0.0f;
        if (sampled) ssum = simd_sum(ssum);
        uint sadm = simd_sum(adm);

        threadgroup QsSmp07Smem* sm = reinterpret_cast<threadgroup QsSmp07Smem*>(smem);
        if (lane == 0u) {
            sm->tg_mx[sg] = smx;
            sm->tg_id[sg] = sbi;
            sm->tg_sum[sg] = ssum;
            sm->tg_adm[sg] = sadm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float gmx = sm->tg_mx[0];
            int gid = sm->tg_id[0];
            uint gadm = sm->tg_adm[0];
            for (uint s = 1u; s < 8u; ++s) {
                gadm += sm->tg_adm[s];
                if (sm->tg_mx[s] > gmx || (sm->tg_mx[s] == gmx && sm->tg_id[s] < gid)) {
                    gmx = sm->tg_mx[s];
                    gid = sm->tg_id[s];
                }
            }
            float gsum = 0.0f;
            if (sampled && gmx > -INFINITY) {
                for (uint s = 0u; s < 8u; ++s) {
                    if (sm->tg_mx[s] > -INFINITY) gsum += sm->tg_sum[s] * metal::exp(sm->tg_mx[s] - gmx);
                }
            }
            const size_t out = (size_t(row) * size_t(SHARDS) + size_t(shard)) * 4u;
            PMASS[out + 0u] = gmx;
            PMASS[out + 1u] = gsum;
            PMASS[out + 2u] = float(gadm);
            PMASS[out + 3u] = as_type<float>(gid);
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores
