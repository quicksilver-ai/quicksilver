// SPDX-License-Identifier: Apache-2.0
// Portable C++14 `quickgroup-fusion` deterministic integer MoE grouping and deduplication kernels
// (`qs_fusion_pf_gemm_moe_group_u32`, `qs_fusion_moe_dedup_u32`, #207).
// Compiles cleanly on Metal 3.2+, CUDA (NVRTC / Clang PTX), and AMDGPU COv6
// (gfx1151, gfx1201 Wave32/Wave64, gfx942 Wave64) via `qs_kernel.h` with zero backend-specific
// namespaces, zero atomics, zero external libcalls, and zero unused Metal attributes.
#include "qs_kernel.h"

// ---------------------------------------------------------------------------
// ABI Parameter Structs (mirrored by `packages/groups/fusion/src/rdna_routing_ref.zig`)
// ---------------------------------------------------------------------------

struct QsMoeGroupParams {
    qs_u32 C;
    qs_u32 K;
    qs_u32 E;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsMoeGroupParams) == 16, "QsMoeGroupParams size mismatch");
QS_STATIC_ASSERT(QS_OFFSETOF(QsMoeGroupParams, C) == 0, "QsMoeGroupParams.C offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsMoeGroupParams, K) == 4, "QsMoeGroupParams.K offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsMoeGroupParams, E) == 8, "QsMoeGroupParams.E offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsMoeGroupParams, _pad) == 12, "QsMoeGroupParams._pad offset");

struct QsMoeDedupParams {
    qs_u32 B;
    qs_u32 K;
    qs_u32 out_cap;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsMoeDedupParams) == 16, "QsMoeDedupParams size mismatch");
QS_STATIC_ASSERT(QS_OFFSETOF(QsMoeDedupParams, B) == 0, "QsMoeDedupParams.B offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsMoeDedupParams, K) == 4, "QsMoeDedupParams.K offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsMoeDedupParams, out_cap) == 8, "QsMoeDedupParams.out_cap offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsMoeDedupParams, _pad) == 12, "QsMoeDedupParams._pad offset");

QS_FUNC QS_FORCEINLINE qs_u32 qs_fusion_popc32(qs_u32 x) {
    x = x - ((x >> 1u) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2u) & 0x33333333u);
    x = (x + (x >> 4u)) & 0x0f0f0f0fu;
    return (x * 0x01010101u) >> 24u;
}

// ---------------------------------------------------------------------------
// 1. Deterministic MoE Grouping + M-Tile Worklists (`qs_fusion_pf_gemm_moe_group_u32`)
//    Groups `(token, expert)` pairs `topk_ids[C, K]` and raw `f32` weights `topk_w[C, K]`
//    into per-expert contiguous slots in strictly ascending token order (bitmap rank order),
//    and builds BM=16 and BM=32 M-tile descriptor lists `{ e, row0, R, 0 }`.
//
//    Contract:
//      - `1 <= C <= 512`, `1 <= K <= 8`, `1 <= E <= 256`, `C * K <= 4096`
//      - Each token's `K` expert IDs are distinct and `< E`
//      - Launch: `tg_x = 256`, `grid_x = 1` (single threadgroup; wave-size independent)
// ---------------------------------------------------------------------------

QS_KERNEL qs_fusion_pf_gemm_moe_group_u32(
    QS_BUF_IN(qs_u32, topk_ids, 0),
    QS_BUF_IN(float, topk_w, 1),
    QS_BUF_OUT(qs_u32, einfo, 2),
    QS_BUF_OUT(qs_u32, slot_tok, 3),
    QS_BUF_OUT(float, slot_w, 4),
    QS_BUF_OUT(qs_u32, tok_slot, 5),
    QS_BUF_OUT(qs_u32, tile_counts, 6),
    QS_BUF_OUT(qs_u32, tiles_16, 7),
    QS_BUF_OUT(qs_u32, tiles_32, 8),
    QS_PARAM(QsMoeGroupParams, p, 9)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 tgid = QS_TG1_IDX();
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (tgid != 0u) return;
    if (p.C == 0u || p.C > 512u || p.K == 0u || p.K > 8u || p.E == 0u || p.E > 256u) return;

    const qs_u32 total = p.C * p.K;
    const qs_u32 n_words = (p.C + 31u) >> 5u;

    QS_SHARED(qs_u32, s_ids, 4096);
    QS_SHARED(qs_u32, s_cnt, 256);
    QS_SHARED(qs_u32, s_scan_a, 256);
    QS_SHARED(qs_u32, s_scan_b, 256);

    for (qs_u32 i = tid; i < total; i += 256u) {
        s_ids[i] = topk_ids[i];
    }
    QS_BARRIER_TG();

    qs_u32 bm[16];
    for (qs_u32 w = 0u; w < 16u; ++w) bm[w] = 0u;

    qs_u32 cnt = 0u;
    if (tid < p.E) {
        for (qs_u32 idx = 0u; idx < total; ++idx) {
            if (s_ids[idx] == tid) {
                const qs_u32 tok = idx / p.K;
                bm[tok >> 5u] |= (1u << (tok & 31u));
            }
        }
        for (qs_u32 w = 0u; w < n_words; ++w) {
            cnt += qs_fusion_popc32(bm[w]);
        }
    }

    s_cnt[tid] = cnt;
    s_scan_a[tid] = cnt;
    QS_BARRIER_TG();

    // 8-step double-buffered Hillis-Steele inclusive prefix sum over 256 experts.
    for (qs_u32 step = 0u; step < 8u; ++step) {
        const qs_u32 d = 1u << step;
        if ((step & 1u) == 0u) {
            const qs_u32 add = (tid >= d) ? s_scan_a[tid - d] : 0u;
            s_scan_b[tid] = s_scan_a[tid] + add;
        } else {
            const qs_u32 add = (tid >= d) ? s_scan_b[tid - d] : 0u;
            s_scan_a[tid] = s_scan_b[tid] + add;
        }
        QS_BARRIER_TG();
    }

    const qs_u32 off_e = s_scan_a[tid] - cnt;
    if (tid < p.E) {
        einfo[2u * tid] = off_e;
        einfo[2u * tid + 1u] = cnt;

        for (qs_u32 idx = 0u; idx < total; ++idx) {
            if (s_ids[idx] == tid) {
                const qs_u32 tok = idx / p.K;
                const qs_u32 word = tok >> 5u;
                const qs_u32 bit = tok & 31u;
                qs_u32 rank = 0u;
                for (qs_u32 w = 0u; w < word; ++w) {
                    rank += qs_fusion_popc32(bm[w]);
                }
                const qs_u32 low_mask = (bit == 0u) ? 0u : ((1u << bit) - 1u);
                rank += qs_fusion_popc32(bm[word] & low_mask);
                const qs_u32 slot = off_e + rank;
                tok_slot[idx] = slot;
                slot_tok[slot] = tok;
                slot_w[slot] = qs_bits_to_f32(qs_f32_to_bits(topk_w[idx]));
            }
        }
    }

    // Dynamic M-tile worklists for BM = 16 (pass 0) and BM = 32 (pass 1).
    for (qs_u32 pass = 0u; pass < 2u; ++pass) {
        const qs_u32 bm_sz = (pass == 0u) ? 16u : 32u;
        const qs_u32 nt = (tid < p.E) ? ((cnt + bm_sz - 1u) / bm_sz) : 0u;
        s_scan_a[tid] = nt;
        QS_BARRIER_TG();

        for (qs_u32 step = 0u; step < 8u; ++step) {
            const qs_u32 d = 1u << step;
            if ((step & 1u) == 0u) {
                const qs_u32 add = (tid >= d) ? s_scan_a[tid - d] : 0u;
                s_scan_b[tid] = s_scan_a[tid] + add;
            } else {
                const qs_u32 add = (tid >= d) ? s_scan_b[tid - d] : 0u;
                s_scan_a[tid] = s_scan_b[tid] + add;
            }
            QS_BARRIER_TG();
        }

        const qs_u32 incl_t = s_scan_a[tid];
        const qs_u32 t0 = incl_t - nt;
        if (tid == p.E - 1u) {
            tile_counts[pass] = incl_t;
        }
        if (tid < p.E) {
            QS_GLOBAL_PTR(qs_u32) dst = (pass == 0u) ? tiles_16 : tiles_32;
            for (qs_u32 ti = 0u; ti < nt; ++ti) {
                const qs_u32 row_delta = ti * bm_sz;
                const qs_u32 rem = cnt - row_delta;
                const qs_u32 rows = (rem < bm_sz) ? rem : bm_sz;
                const qs_u32 base4 = 4u * (t0 + ti);
                dst[base4 + 0u] = tid;
                dst[base4 + 1u] = off_e + row_delta;
                dst[base4 + 2u] = rows;
                dst[base4 + 3u] = 0u;
            }
        }
        QS_BARRIER_TG();
    }
}

// ---------------------------------------------------------------------------
// 2. Deterministic MoE Expert Deduplicator (`qs_fusion_moe_dedup_u32`)
//    Deduplicates `topk_ids[B, K]` (`1 <= B <= 8`, `1 <= K <= 8`, `n_pairs = B * K <= 64`)
//    into ascending-sorted `uniq_ids[0..u_cnt-1]` (padded with `0xffffffffu`), per-expert
//    token bitmask `uniq_mask` (bit `t` = 1 if token `t` selected this expert), and packed
//    4-bit nibble slot map `uniq_slots` (nibble `t` = slot `0..K-1` for token `t`).
//
//    Contract:
//      - `1 <= B <= 8`, `1 <= K <= 8`, `1 <= out_cap <= 64`
//      - Each token's `K` expert IDs are distinct
//      - Launch: `tg_x = 32`, `grid_x = 1` (single threadgroup; wave-size independent)
// ---------------------------------------------------------------------------

QS_KERNEL qs_fusion_moe_dedup_u32(
    QS_BUF_IN(qs_u32, topk_ids, 0),
    QS_BUF_OUT(qs_u32, uniq_ids, 1),
    QS_BUF_OUT(qs_u32, uniq_mask, 2),
    QS_BUF_OUT(qs_u32, uniq_slots, 3),
    QS_BUF_OUT(qs_u32, out_count, 4),
    QS_PARAM(QsMoeDedupParams, p, 5)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 tgid = QS_TG1_IDX();
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (tgid != 0u) return;
    if (p.B == 0u || p.B > 8u || p.K == 0u || p.K > 8u || p.out_cap == 0u || p.out_cap > 64u) return;

    const qs_u32 n_pairs = p.B * p.K;

    QS_SHARED(qs_u32, s_topk, 64);
    QS_SHARED(qs_u32, s_uids, 64);
    QS_SHARED(qs_u32, s_umask, 64);
    QS_SHARED(qs_u32, s_uslots, 64);
    QS_SHARED(qs_u32, s_ucnt, 1);

    for (qs_u32 i = tid; i < 64u; i += 32u) {
        s_topk[i] = (i < n_pairs) ? topk_ids[i] : 0u;
        s_uids[i] = 0xffffffffu;
        s_umask[i] = 0u;
        s_uslots[i] = 0u;
    }
    QS_BARRIER_TG();

    if (tid == 0u) {
        qs_u32 u_cnt = 0u;
        for (qs_u32 i = 0u; i < n_pairs; ++i) {
            const qs_u32 e = s_topk[i];
            qs_u32 j = 0u;
            while (j < u_cnt && s_uids[j] != e) {
                ++j;
            }
            if (j == u_cnt) {
                s_uids[u_cnt] = e;
                ++u_cnt;
            }
            const qs_u32 tok = i / p.K;
            const qs_u32 slot = i - tok * p.K;
            s_umask[j] |= (1u << tok);
            s_uslots[j] |= (slot << (tok * 4u));
        }

        // Insertion sort ascending by `uniq_ids` (deterministic batch-invariant order).
        for (qs_u32 i = 1u; i < u_cnt; ++i) {
            qs_u32 j = i;
            while (j > 0u && s_uids[j] < s_uids[j - 1u]) {
                const qs_u32 ti = s_uids[j - 1u];
                const qs_u32 tm = s_umask[j - 1u];
                const qs_u32 ts = s_uslots[j - 1u];
                s_uids[j - 1u] = s_uids[j];
                s_umask[j - 1u] = s_umask[j];
                s_uslots[j - 1u] = s_uslots[j];
                s_uids[j] = ti;
                s_umask[j] = tm;
                s_uslots[j] = ts;
                --j;
            }
        }
        s_ucnt[0] = u_cnt;
    }
    QS_BARRIER_TG();

    for (qs_u32 j = tid; j < p.out_cap; j += 32u) {
        uniq_ids[j] = s_uids[j];
        uniq_mask[j] = s_umask[j];
        uniq_slots[j] = s_uslots[j];
    }
    if (tid == 0u) {
        out_count[0] = s_ucnt[0];
    }
}
