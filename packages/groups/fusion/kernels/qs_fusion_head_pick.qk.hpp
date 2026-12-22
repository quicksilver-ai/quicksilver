// SPDX-License-Identifier: Apache-2.0
// Portable C++14 `quickgroup-fusion` candidate-chunk / row picker kernels
// (`qs_fusion_head_pick_toph_f32`, `qs_fusion_head_pick_top4x64_f32`, #207).
// Compiles cleanly on Metal 3.2+, CUDA (NVRTC / Clang PTX), and AMDGPU COv6
// (gfx1151, gfx1201 Wave32/Wave64, gfx942 Wave64) via `qs_kernel.h` with zero backend-specific
// namespaces, zero external libcalls, and zero unused Metal attributes.
//
// Total, associative, commutative order on `(f32 bits, u32 chunk_idx)`
// (matches `quickgroup_fusion.rdna_routing_ref`):
//   1. Non-NaN beats every NaN (NaN maps to ord = 0; -inf maps to 0x007fffff).
//   2. Higher IEEE-754 value wins (`-inf < negative < -0.0 == +0.0 < positive < +inf`),
//      with subnormals preserved bit-for-bit via integer ordering on `qs_f32_to_bits(x)`.
//   3. Value ties (including `-0.0` vs `+0.0`, and all-NaN inputs) break to lowest `chunk_idx`.
//   4. Identical `(ord, chunk_idx)` tie-breaks by lowest raw `u32` bits.
#include "qs_kernel.h"

// ---------------------------------------------------------------------------
// ABI Parameter Structs (mirrored by `packages/groups/fusion/src/rdna_routing_ref.zig`)
// ---------------------------------------------------------------------------

struct QsHeadPickTopHParams {
    qs_u32 B;
    qs_u32 n_chunks;
    qs_u32 H;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsHeadPickTopHParams) == 16, "QsHeadPickTopHParams size mismatch");
QS_STATIC_ASSERT(QS_OFFSETOF(QsHeadPickTopHParams, B) == 0, "QsHeadPickTopHParams.B offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsHeadPickTopHParams, n_chunks) == 4, "QsHeadPickTopHParams.n_chunks offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsHeadPickTopHParams, H) == 8, "QsHeadPickTopHParams.H offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsHeadPickTopHParams, _pad) == 12, "QsHeadPickTopHParams._pad offset");

struct QsHeadPickTop4x64Params {
    qs_u32 B;
    qs_u32 n_chunks;
};
QS_STATIC_ASSERT(sizeof(QsHeadPickTop4x64Params) == 8, "QsHeadPickTop4x64Params size mismatch");
QS_STATIC_ASSERT(QS_OFFSETOF(QsHeadPickTop4x64Params, B) == 0, "QsHeadPickTop4x64Params.B offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsHeadPickTop4x64Params, n_chunks) == 4, "QsHeadPickTop4x64Params.n_chunks offset");

QS_FUNC QS_FORCEINLINE qs_u32 qs_head_pick_ord(qs_u32 bits) {
    const qs_u32 mag = bits & 0x7fffffffu;
    if (mag > 0x7f800000u) return 0u;
    if (mag == 0u) return 0x80000000u;
    return ((bits & 0x80000000u) != 0u) ? (~bits) : (bits ^ 0x80000000u);
}

QS_FUNC QS_FORCEINLINE bool qs_head_pick_beats(
    qs_u32 ord_a,
    qs_u32 idx_a,
    qs_u32 bits_a,
    qs_u32 ord_b,
    qs_u32 idx_b,
    qs_u32 bits_b
) {
    if (ord_a != ord_b) return ord_a > ord_b;
    if (idx_a != idx_b) return idx_a < idx_b;
    return bits_a < bits_b;
}

// ---------------------------------------------------------------------------
// 1. Exact Top-H Chunk Picker (`qs_fusion_head_pick_toph_f32`)
//    1 threadgroup (64 threads) per token `b = 0..B-1`. Selects the exact top-`H`
//    chunks without replacement in strict descending `(ord(val), ~chunk_idx)` order
//    using explicit `s_used` masking (zero float-sentinel collision on `-inf` or `NaN`).
//
//    Contract: `1 <= n_chunks <= 2048`, `1 <= H <= n_chunks`, `H <= 256`, `tg_x = 64`, `grid_x = B`.
// ---------------------------------------------------------------------------

QS_KERNEL qs_fusion_head_pick_toph_f32(
    QS_BUF_IN(float, partials_val, 0),
    QS_BUF_IN(qs_u32, partials_idx, 1),
    QS_BUF_OUT(qs_u32, hot_chunks, 2),
    QS_BUF_OUT(qs_u32, hot_rows, 3),
    QS_PARAM(QsHeadPickTopHParams, p, 4)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 tgid = QS_TG1_IDX();
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (tgid >= p.B || p.n_chunks == 0u || p.n_chunks > 2048u || p.H == 0u || p.H > p.n_chunks || p.H > 256u) {
        return;
    }

    const qs_u64 in_off = (qs_u64)tgid * (qs_u64)p.n_chunks;
    const qs_u64 out_off = (qs_u64)tgid * (qs_u64)p.H;
    QS_GLOBAL_CONST_PTR(float) row_val = partials_val + in_off;
    QS_GLOBAL_CONST_PTR(qs_u32) row_idx = partials_idx + in_off;
    QS_GLOBAL_PTR(qs_u32) out_c = hot_chunks + out_off;
    QS_GLOBAL_PTR(qs_u32) out_r = hot_rows + out_off;

    QS_SHARED(qs_u32, s_ord, 2048);
    QS_SHARED(qs_u32, s_bits, 2048);
    QS_SHARED(qs_u8, s_used, 2048);
    QS_SHARED(qs_u8, red_valid, 64);
    QS_SHARED(qs_u32, red_ord, 64);
    QS_SHARED(qs_u32, red_idx, 64);
    QS_SHARED(qs_u32, red_bits, 64);

    for (qs_u32 c = tid; c < p.n_chunks; c += 64u) {
        const qs_u32 bits = qs_f32_to_bits(row_val[c]);
        s_bits[c] = bits;
        s_ord[c] = qs_head_pick_ord(bits);
        s_used[c] = (qs_u8)0u;
    }
    QS_BARRIER_TG();

    for (qs_u32 h = 0u; h < p.H; ++h) {
        bool have = false;
        qs_u32 best_ord = 0u;
        qs_u32 best_idx = 0u;
        qs_u32 best_bits = 0u;

        for (qs_u32 c = tid; c < p.n_chunks; c += 64u) {
            if (s_used[c] != (qs_u8)0u) continue;
            const qs_u32 ord = s_ord[c];
            const qs_u32 bits = s_bits[c];
            if (!have || qs_head_pick_beats(ord, c, bits, best_ord, best_idx, best_bits)) {
                have = true;
                best_ord = ord;
                best_idx = c;
                best_bits = bits;
            }
        }

        red_valid[tid] = have ? (qs_u8)1u : (qs_u8)0u;
        red_ord[tid] = best_ord;
        red_idx[tid] = best_idx;
        red_bits[tid] = best_bits;
        QS_BARRIER_TG();

        for (qs_u32 stride = 32u; stride > 0u; stride >>= 1u) {
            if (tid < stride && red_valid[tid + stride] != (qs_u8)0u) {
                const qs_u32 o_ord = red_ord[tid + stride];
                const qs_u32 o_idx = red_idx[tid + stride];
                const qs_u32 o_bits = red_bits[tid + stride];
                if (red_valid[tid] == (qs_u8)0u ||
                    qs_head_pick_beats(o_ord, o_idx, o_bits, red_ord[tid], red_idx[tid], red_bits[tid])) {
                    red_valid[tid] = (qs_u8)1u;
                    red_ord[tid] = o_ord;
                    red_idx[tid] = o_idx;
                    red_bits[tid] = o_bits;
                }
            }
            QS_BARRIER_TG();
        }

        if (tid == 0u) {
            const qs_u32 win_chunk = red_idx[0];
            s_used[win_chunk] = (qs_u8)1u;
            out_c[h] = win_chunk;
            out_r[h] = row_idx[win_chunk];
        }
        QS_BARRIER_TG();
    }
}

// ---------------------------------------------------------------------------
// 2. Draft-Head Parallel 64x4 Candidate Picker (`qs_fusion_head_pick_top4x64_f32`)
//    Draft-head-only approximation: 64 lanes each scan their strided slice
//    `idx = tid, tid + 64, ... < n_chunks`, keep their exact local top-4 under
//    `qs_head_pick_beats`, and store 4 coalesced candidate row IDs at
//    `hot_rows[b * 256 + slot * 64 + tid]` (`slot = 0..3`). Zero shared memory,
//    zero barriers.
//
//    Contract: `n_chunks >= 1`, `tg_x = 64`, `grid_x = B`.
//    Padding note: when `n_chunks < 256`, unfilled output slots write row ID
//    `0u`, which is indistinguishable from a valid row 0; this kernel is
//    draft-only, and callers that need exact unpadded counts should either
//    dispatch with `n_chunks >= 256` or use `qs_fusion_head_pick_toph_f32`.
// ---------------------------------------------------------------------------

QS_KERNEL qs_fusion_head_pick_top4x64_f32(
    QS_BUF_IN(float, partials_val, 0),
    QS_BUF_IN(qs_u32, partials_idx, 1),
    QS_BUF_OUT(qs_u32, hot_rows, 2),
    QS_PARAM(QsHeadPickTop4x64Params, p, 3)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 tgid = QS_TG1_IDX();
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (tgid >= p.B || p.n_chunks == 0u) return;

    const qs_u64 in_off = (qs_u64)tgid * (qs_u64)p.n_chunks;
    const qs_u64 out_off = (qs_u64)tgid * 256u;
    QS_GLOBAL_CONST_PTR(float) row_val = partials_val + in_off;
    QS_GLOBAL_CONST_PTR(qs_u32) row_idx = partials_idx + in_off;
    QS_GLOBAL_PTR(qs_u32) out_r = hot_rows + out_off;

    bool vld[4];
    qs_u32 top_ord[4];
    qs_u32 top_idx[4];
    qs_u32 top_bits[4];
    qs_u32 top_row[4];
    for (qs_u32 s = 0u; s < 4u; ++s) {
        vld[s] = false;
        top_ord[s] = 0u;
        top_idx[s] = 0u;
        top_bits[s] = 0u;
        top_row[s] = 0u;
    }

    const qs_u64 n64 = (qs_u64)p.n_chunks;
    for (qs_u64 c = (qs_u64)tid; c < n64; c += 64u) {
        bool cur_vld = true;
        qs_u32 cur_bits = qs_f32_to_bits(row_val[c]);
        qs_u32 cur_ord = qs_head_pick_ord(cur_bits);
        qs_u32 cur_idx = (qs_u32)c;
        qs_u32 cur_row = row_idx[c];

        for (qs_u32 s = 0u; s < 4u; ++s) {
            if (!cur_vld) break;
            if (!vld[s] || qs_head_pick_beats(cur_ord, cur_idx, cur_bits, top_ord[s], top_idx[s], top_bits[s])) {
                const bool prev_vld = vld[s];
                const qs_u32 prev_ord = top_ord[s];
                const qs_u32 prev_idx = top_idx[s];
                const qs_u32 prev_bits = top_bits[s];
                const qs_u32 prev_row = top_row[s];

                vld[s] = true;
                top_ord[s] = cur_ord;
                top_idx[s] = cur_idx;
                top_bits[s] = cur_bits;
                top_row[s] = cur_row;

                cur_vld = prev_vld;
                cur_ord = prev_ord;
                cur_idx = prev_idx;
                cur_bits = prev_bits;
                cur_row = prev_row;
            }
        }
    }

    out_r[tid + 0u] = vld[0] ? top_row[0] : 0u;
    out_r[tid + 64u] = vld[1] ? top_row[1] : 0u;
    out_r[tid + 128u] = vld[2] ? top_row[2] : 0u;
    out_r[tid + 192u] = vld[3] ? top_row[3] : 0u;
}
