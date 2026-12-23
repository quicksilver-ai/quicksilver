// SPDX-License-Identifier: Apache-2.0
// Portable C++14 qs.llm kernel group (greedy_argmax, gdn_step, combine).
// Compiles cleanly on Metal 3.2+, CUDA (NVRTC / Clang PTX), and AMD HIP (Wave32 / Wave64)
// via `qs_kernel.h` with zero backend-specific namespaces and zero deleted transcendentals.
#include "qs_kernel.h"

// ---------------------------------------------------------------------------
// ABI Parameter Structs (mirrored by `packages/groups/llm/root.zig` with zero defaults)
// ---------------------------------------------------------------------------

struct QsArgmaxParams {
    qs_u32 B;
    qs_u32 V;
};
QS_STATIC_ASSERT(sizeof(QsArgmaxParams) == 8, "QsArgmaxParams size mismatch");
QS_STATIC_ASSERT(QS_OFFSETOF(QsArgmaxParams, B) == 0, "QsArgmaxParams.B offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsArgmaxParams, V) == 4, "QsArgmaxParams.V offset");

struct QsGdnStepParams {
    qs_u32 B;
    qs_u32 H;
    qs_u32 DK;
    qs_u32 DV;
};
QS_STATIC_ASSERT(sizeof(QsGdnStepParams) == 16, "QsGdnStepParams size mismatch");
QS_STATIC_ASSERT(QS_OFFSETOF(QsGdnStepParams, B) == 0, "QsGdnStepParams.B offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsGdnStepParams, H) == 4, "QsGdnStepParams.H offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsGdnStepParams, DK) == 8, "QsGdnStepParams.DK offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsGdnStepParams, DV) == 12, "QsGdnStepParams.DV offset");

struct QsPagedAppendParams {
    qs_u32 M;
    qs_u32 HKV;
    qs_u32 D;
    qs_u32 total_slots;
};
QS_STATIC_ASSERT(sizeof(QsPagedAppendParams) == 16, "QsPagedAppendParams size mismatch");
QS_STATIC_ASSERT(QS_OFFSETOF(QsPagedAppendParams, M) == 0, "QsPagedAppendParams.M offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsPagedAppendParams, HKV) == 4, "QsPagedAppendParams.HKV offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsPagedAppendParams, D) == 8, "QsPagedAppendParams.D offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsPagedAppendParams, total_slots) == 12, "QsPagedAppendParams.total_slots offset");

struct QsKvCowCopyParams {
    qs_u32 src_page;
    qs_u32 dst_page;
    qs_u32 copy_tokens;
    qs_u32 page_size;
    qs_u32 HKV;
    qs_u32 D;
    qs_u32 num_pages;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsKvCowCopyParams) == 32, "QsKvCowCopyParams size mismatch");
QS_STATIC_ASSERT(QS_OFFSETOF(QsKvCowCopyParams, src_page) == 0, "QsKvCowCopyParams.src_page offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsKvCowCopyParams, dst_page) == 4, "QsKvCowCopyParams.dst_page offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsKvCowCopyParams, copy_tokens) == 8, "QsKvCowCopyParams.copy_tokens offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsKvCowCopyParams, page_size) == 12, "QsKvCowCopyParams.page_size offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsKvCowCopyParams, HKV) == 16, "QsKvCowCopyParams.HKV offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsKvCowCopyParams, D) == 20, "QsKvCowCopyParams.D offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsKvCowCopyParams, num_pages) == 24, "QsKvCowCopyParams.num_pages offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsKvCowCopyParams, _pad) == 28, "QsKvCowCopyParams._pad offset");

// ---------------------------------------------------------------------------
// 1. Deterministic Parallel Greedy Argmax (`qs_llm_greedy_argmax_bf16`, `_f32`)
//    1 TG (256 threads) per row b; strict lowest-index tie breaking.
// ---------------------------------------------------------------------------

QS_KERNEL qs_llm_greedy_argmax_bf16(
    QS_BUF_IN(qs_native_bf16, logits, 0),
    QS_BUF_OUT(qs_i32, out_ids, 1),
    QS_BUF_OUT(float, out_vals, 2),
    QS_PARAM(QsArgmaxParams, p, 3)
    QS_METAL_TG1_TID_ATTRS) {
    const qs_u32 tgid = QS_TG1_IDX();
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (tgid >= p.B || p.V == 0u) return;
    QS_GLOBAL_CONST_PTR(qs_native_bf16) row = logits + (qs_u64)tgid * (qs_u64)p.V;

    QS_SHARED(float, tg_val, 256);
    QS_SHARED(qs_u32, tg_idx, 256);

    const bool have = (tid < p.V);
    float best_v = 0.0f;
    qs_u32 best_i = tid;
    if (have) {
        best_v = qs_nbf16_to_f32(row[tid]);
        qs_u32 max_mag = qs_f32_to_bits(best_v) & 0x7FFFFFFFu;
        for (qs_u32 v = tid + 256u; v < p.V; v += 256u) {
            const float fv = qs_nbf16_to_f32(row[v]);
            const qs_u32 mag = qs_f32_to_bits(fv) & 0x7FFFFFFFu;
            if (mag > max_mag) max_mag = mag;
            if (fv > best_v) {
                best_v = fv;
                best_i = v;
            }
        }
        if (max_mag > 0x7F800000u) {
            best_v = qs_nbf16_to_f32(row[tid]);
            best_i = tid;
            for (qs_u32 v = tid + 256u; v < p.V; v += 256u) {
                const float fv = qs_nbf16_to_f32(row[v]);
                if (qs_argmax_better_mlx(fv, v, best_v, best_i)) {
                    best_v = fv;
                    best_i = v;
                }
            }
        }
    }
    QS_GREEDY_ARGMAX_REDUCE_TG256(have, best_v, best_i, tid, tg_val, tg_idx);

    if (tid == 0u) {
        out_ids[tgid] = (qs_i32)tg_idx[0];
        out_vals[tgid] = tg_val[0];
    }
}

QS_KERNEL qs_llm_greedy_argmax_f32(
    QS_BUF_IN(float, logits, 0),
    QS_BUF_OUT(qs_i32, out_ids, 1),
    QS_BUF_OUT(float, out_vals, 2),
    QS_PARAM(QsArgmaxParams, p, 3)
    QS_METAL_TG1_TID_ATTRS) {
    const qs_u32 tgid = QS_TG1_IDX();
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (tgid >= p.B || p.V == 0u) return;
    QS_GLOBAL_CONST_PTR(float) row = logits + (qs_u64)tgid * (qs_u64)p.V;

    QS_SHARED(float, tg_val, 256);
    QS_SHARED(qs_u32, tg_idx, 256);

    const bool have = (tid < p.V);
    float best_v = 0.0f;
    qs_u32 best_i = tid;
    if (have) {
        best_v = row[tid];
        qs_u32 max_mag = qs_f32_to_bits(best_v) & 0x7FFFFFFFu;
        for (qs_u32 v = tid + 256u; v < p.V; v += 256u) {
            const float fv = row[v];
            const qs_u32 mag = qs_f32_to_bits(fv) & 0x7FFFFFFFu;
            if (mag > max_mag) max_mag = mag;
            if (fv > best_v) {
                best_v = fv;
                best_i = v;
            }
        }
        if (max_mag > 0x7F800000u) {
            best_v = row[tid];
            best_i = tid;
            for (qs_u32 v = tid + 256u; v < p.V; v += 256u) {
                const float fv = row[v];
                if (qs_argmax_better_mlx(fv, v, best_v, best_i)) {
                    best_v = fv;
                    best_i = v;
                }
            }
        }
    }
    QS_GREEDY_ARGMAX_REDUCE_TG256(have, best_v, best_i, tid, tg_val, tg_idx);

    if (tid == 0u) {
        out_ids[tgid] = (qs_i32)tg_idx[0];
        out_vals[tgid] = tg_val[0];
    }
}

// ---------------------------------------------------------------------------
// 2. GDN / DeltaNet Recurrent State Step (`qs_llm_gdn_step_bf16`)
//    Updates state [B, H, DV, DK] f32 in-place (row-major by dv for coalesced DK):
//      S = decay * S
//      pred = S @ k
//      S += (beta * (v - pred)) @ k^T
//      out = S @ q
//    1 TG (32 threads) per (dv, h, b).
// ---------------------------------------------------------------------------

QS_KERNEL qs_llm_gdn_step_bf16(
    QS_BUF_IN(qs_native_bf16, Q, 0),
    QS_BUF_IN(qs_native_bf16, K, 1),
    QS_BUF_IN(qs_native_bf16, V, 2),
    QS_BUF_IN(float, decay, 3),
    QS_BUF_IN(float, beta, 4),
    QS_BUF_OUT(float, state, 5),
    QS_BUF_OUT(qs_native_bf16, out, 6),
    QS_PARAM(QsGdnStepParams, p, 7)
    QS_METAL_TG3_LANE_ATTRS) {
    const qs_u32 dv = QS_TG3_X();
    const qs_u32 h = QS_TG3_Y();
    const qs_u32 b = QS_TG3_Z();
    const qs_u32 lane = QS_HW_LANE_ID();
    if (dv >= p.DV || h >= p.H || b >= p.B) return;

    const qs_u64 bh = (qs_u64)b * (qs_u64)p.H + (qs_u64)h;
    QS_GLOBAL_CONST_PTR(qs_native_bf16) q_ptr = Q + bh * (qs_u64)p.DK;
    QS_GLOBAL_CONST_PTR(qs_native_bf16) k_ptr = K + bh * (qs_u64)p.DK;
    const float v_val = qs_nbf16_to_f32(V[bh * (qs_u64)p.DV + (qs_u64)dv]);
    const float g_val = decay[bh];
    const float b_val = beta[bh];
    QS_GLOBAL_PTR(float) s_row = state + (bh * (qs_u64)p.DV + (qs_u64)dv) * (qs_u64)p.DK;

    float pred = 0.0f;
    for (qs_u32 dk = lane; dk < p.DK; dk += 32u) {
        const float s_dec = s_row[dk] * g_val;
        s_row[dk] = s_dec;
        pred = qs_fma(s_dec, qs_nbf16_to_f32(k_ptr[dk]), pred);
    }
    pred = qs_simd_sum_fast(pred);
    const float delta = b_val * (v_val - pred);

    float out_v = 0.0f;
    for (qs_u32 dk = lane; dk < p.DK; dk += 32u) {
        const float s_new = qs_fma(qs_nbf16_to_f32(k_ptr[dk]), delta, s_row[dk]);
        s_row[dk] = s_new;
        out_v = qs_fma(s_new, qs_nbf16_to_f32(q_ptr[dk]), out_v);
    }
    out_v = qs_simd_sum_fast(out_v);
    if (lane == 0u) {
        out[bh * (qs_u64)p.DV + (qs_u64)dv] = qs_f32_to_nbf16(out_v);
    }
}

// ---------------------------------------------------------------------------
// 3. Deterministic MoE Route Combine (`qs_llm_combine_bf16`)
//    One thread per output value (x [tokens, routes, width] bf16, weights [tokens, routes] f32).
//    Accumulates experts in route order with FMA and zero atomics.
// ---------------------------------------------------------------------------

QS_KERNEL qs_llm_combine_bf16(
    QS_BUF_IN(qs_native_bf16, x, 0),
    QS_BUF_IN(float, weights, 1),
    QS_BUF_OUT(qs_native_bf16, out, 2),
    QS_BUF_CONST(qs_u32, dims, 3)
    QS_METAL_GRID2_ATTRS) {
    if (QS_GRID2_X() >= dims[2] || QS_GRID2_Y() >= dims[0]) return;
    const qs_u32 col = QS_GRID2_X();
    const qs_u32 row = QS_GRID2_Y();
    float sum = 0.0f;
    for (qs_u32 i = 0u; i < dims[1]; ++i) {
        const qs_u64 route = (qs_u64)row * (qs_u64)dims[1] + (qs_u64)i;
        sum = qs_fma(qs_nbf16_to_f32(x[route * (qs_u64)dims[2] + (qs_u64)col]), weights[route], sum);
    }
    out[(qs_u64)row * (qs_u64)dims[2] + (qs_u64)col] = qs_f32_to_nbf16(sum);
}

// ---------------------------------------------------------------------------
// 4. Direct Paged KV Cache Append (`qs_llm_paged_kv_append_bf16`)
//    Copies pre-rotated K [M, HKV, D] and V [M, HKV, D] bf16 into paged
//    k_cache / v_cache [num_pages, page_size, HKV, D] at slot_mapping[m].
//    Grid: (HKV, M, 1) threadgroups of (32, 1, 1).
// ---------------------------------------------------------------------------

QS_KERNEL qs_llm_paged_kv_append_bf16(
    QS_BUF_IN(qs_native_bf16, k_in, 0),
    QS_BUF_IN(qs_native_bf16, v_in, 1),
    QS_BUF_IN(qs_i32, slot_mapping, 2),
    QS_BUF_OUT(qs_native_bf16, k_cache, 3),
    QS_BUF_OUT(qs_native_bf16, v_cache, 4),
    QS_PARAM(QsPagedAppendParams, p, 5)
    QS_METAL_TG2_LANE_ATTRS) {
    const qs_u32 hkv = QS_TG2_X();
    const qs_u32 m = QS_TG2_Y();
    const qs_u32 lane = QS_HW_LANE_ID();
    if (lane >= 32u || m >= p.M || hkv >= p.HKV) return;

    const qs_i32 slot = slot_mapping[m];
    if (slot < 0 || (qs_u32)slot >= p.total_slots) return;

    const qs_u64 src_off = ((qs_u64)m * (qs_u64)p.HKV + (qs_u64)hkv) * (qs_u64)p.D;
    const qs_u64 dst_off = ((qs_u64)(qs_u32)slot * (qs_u64)p.HKV + (qs_u64)hkv) * (qs_u64)p.D;
    QS_GLOBAL_CONST_PTR(qs_native_bf16) ks = k_in + src_off;
    QS_GLOBAL_CONST_PTR(qs_native_bf16) vs = v_in + src_off;
    QS_GLOBAL_PTR(qs_native_bf16) kd = k_cache + dst_off;
    QS_GLOBAL_PTR(qs_native_bf16) vd = v_cache + dst_off;

    for (qs_u32 d = lane; d < p.D; d += 32u) {
        kd[d] = ks[d];
        vd[d] = vs[d];
    }
}

// ---------------------------------------------------------------------------
// 5. Paged KV Copy-on-Write Page Prefix Copy (`qs_llm_kv_cow_copy_bf16`)
//    Copies [0, copy_tokens) of physical page `src_page` to `dst_page` in both
//    k_cache and v_cache [num_pages, page_size, HKV, D] bf16 bit-for-bit.
//    Grid: (HKV, copy_tokens, 1) threadgroups of (32, 1, 1).
// ---------------------------------------------------------------------------

QS_KERNEL qs_llm_kv_cow_copy_bf16(
    QS_BUF_OUT(qs_native_bf16, k_cache, 0),
    QS_BUF_OUT(qs_native_bf16, v_cache, 1),
    QS_PARAM(QsKvCowCopyParams, p, 2)
    QS_METAL_TG2_LANE_ATTRS) {
    const qs_u32 hkv = QS_TG2_X();
    const qs_u32 tok = QS_TG2_Y();
    const qs_u32 lane = QS_HW_LANE_ID();
    if (lane >= 32u || hkv >= p.HKV || tok >= p.copy_tokens) return;
    if (p.src_page >= p.num_pages || p.dst_page >= p.num_pages ||
        p.src_page == p.dst_page || p.copy_tokens > p.page_size) {
        return;
    }

    const qs_u64 src_slot = (qs_u64)p.src_page * (qs_u64)p.page_size + (qs_u64)tok;
    const qs_u64 dst_slot = (qs_u64)p.dst_page * (qs_u64)p.page_size + (qs_u64)tok;
    const qs_u64 src_off = (src_slot * (qs_u64)p.HKV + (qs_u64)hkv) * (qs_u64)p.D;
    const qs_u64 dst_off = (dst_slot * (qs_u64)p.HKV + (qs_u64)hkv) * (qs_u64)p.D;
    QS_GLOBAL_PTR(qs_native_bf16) ks = k_cache + src_off;
    QS_GLOBAL_PTR(qs_native_bf16) kd = k_cache + dst_off;
    QS_GLOBAL_PTR(qs_native_bf16) vs = v_cache + src_off;
    QS_GLOBAL_PTR(qs_native_bf16) vd = v_cache + dst_off;

    for (qs_u32 d = lane; d < p.D; d += 32u) {
        kd[d] = ks[d];
        vd[d] = vs[d];
    }
}
