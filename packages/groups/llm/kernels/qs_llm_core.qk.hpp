// SPDX-License-Identifier: Apache-2.0
// Portable C++14 qs.llm kernel group (Slice 1: greedy_argmax, gdn_step, combine).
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

struct QsCombineParams {
    qs_u32 tokens;
    qs_u32 routes;
    qs_u32 width;
};
QS_STATIC_ASSERT(sizeof(QsCombineParams) == 12, "QsCombineParams size mismatch");
QS_STATIC_ASSERT(QS_OFFSETOF(QsCombineParams, tokens) == 0, "QsCombineParams.tokens offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsCombineParams, routes) == 4, "QsCombineParams.routes offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsCombineParams, width) == 8, "QsCombineParams.width offset");

// ---------------------------------------------------------------------------
// 1. Deterministic Parallel Greedy Argmax (`qs_llm_greedy_argmax_bf16`, `_f32`)
//    1 TG (256 threads) per row b; strict lowest-index tie breaking.
// ---------------------------------------------------------------------------

QS_KERNEL qs_llm_greedy_argmax_bf16(
    QS_BUF_IN(qs_bf16, logits, 0),
    QS_BUF_OUT(qs_i32, out_ids, 1),
    QS_BUF_OUT(float, out_vals, 2),
    QS_PARAM(QsArgmaxParams, p, 3)
    QS_METAL_ATTRS) {
    const qs_u32 tgid = QS_BLOCK_IDX_X();
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (tgid >= p.B || p.V == 0u) return;
    QS_GLOBAL_CONST_PTR(qs_bf16) row = logits + (qs_u64)tgid * (qs_u64)p.V;

    QS_SHARED(float, tg_val, 256);
    QS_SHARED(qs_u32, tg_idx, 256);

    bool have = false;
    float best_v = 0.0f;
    qs_u32 best_i = 0u;
    for (qs_u32 v = tid; v < p.V; v += 256u) {
        const float fv = qs_f32_from_bf16_hw(row[v]);
        if (!have || fv > best_v || (fv == best_v && v < best_i)) {
            have = true;
            best_v = fv;
            best_i = v;
        }
    }
    tg_val[tid] = best_v;
    tg_idx[tid] = have ? best_i : 0xffffffffu;
    QS_BARRIER_TG();

    for (qs_u32 stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            const qs_u32 i_other = tg_idx[tid + stride];
            if (i_other != 0xffffffffu) {
                const qs_u32 i_me = tg_idx[tid];
                const float v_other = tg_val[tid + stride];
                const float v_me = tg_val[tid];
                if (i_me == 0xffffffffu || v_other > v_me || (v_other == v_me && i_other < i_me)) {
                    tg_val[tid] = v_other;
                    tg_idx[tid] = i_other;
                }
            }
        }
        QS_BARRIER_TG();
    }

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
    QS_METAL_ATTRS) {
    const qs_u32 tgid = QS_BLOCK_IDX_X();
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (tgid >= p.B || p.V == 0u) return;
    QS_GLOBAL_CONST_PTR(float) row = logits + (qs_u64)tgid * (qs_u64)p.V;

    QS_SHARED(float, tg_val, 256);
    QS_SHARED(qs_u32, tg_idx, 256);

    bool have = false;
    float best_v = 0.0f;
    qs_u32 best_i = 0u;
    for (qs_u32 v = tid; v < p.V; v += 256u) {
        const float fv = row[v];
        if (!have || fv > best_v || (fv == best_v && v < best_i)) {
            have = true;
            best_v = fv;
            best_i = v;
        }
    }
    tg_val[tid] = best_v;
    tg_idx[tid] = have ? best_i : 0xffffffffu;
    QS_BARRIER_TG();

    for (qs_u32 stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            const qs_u32 i_other = tg_idx[tid + stride];
            if (i_other != 0xffffffffu) {
                const qs_u32 i_me = tg_idx[tid];
                const float v_other = tg_val[tid + stride];
                const float v_me = tg_val[tid];
                if (i_me == 0xffffffffu || v_other > v_me || (v_other == v_me && i_other < i_me)) {
                    tg_val[tid] = v_other;
                    tg_idx[tid] = i_other;
                }
            }
        }
        QS_BARRIER_TG();
    }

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
    QS_BUF_IN(qs_bf16, Q, 0),
    QS_BUF_IN(qs_bf16, K, 1),
    QS_BUF_IN(qs_bf16, V, 2),
    QS_BUF_IN(float, decay, 3),
    QS_BUF_IN(float, beta, 4),
    QS_BUF_OUT(float, state, 5),
    QS_BUF_OUT(qs_bf16, out, 6),
    QS_PARAM(QsGdnStepParams, p, 7)
    QS_METAL_ATTRS) {
    const qs_u32 dv = QS_BLOCK_IDX_X();
    const qs_u32 h = QS_BLOCK_IDX_Y();
    const qs_u32 b = QS_BLOCK_IDX_Z();
    const qs_u32 lane = QS_LANE_ID();
    if (dv >= p.DV || h >= p.H || b >= p.B) return;

    const qs_u64 bh = (qs_u64)b * (qs_u64)p.H + (qs_u64)h;
    QS_GLOBAL_CONST_PTR(qs_bf16) q_ptr = Q + bh * (qs_u64)p.DK;
    QS_GLOBAL_CONST_PTR(qs_bf16) k_ptr = K + bh * (qs_u64)p.DK;
    const float v_val = qs_f32_from_bf16_hw(V[bh * (qs_u64)p.DV + (qs_u64)dv]);
    const float g_val = decay[bh];
    const float b_val = beta[bh];
    QS_GLOBAL_PTR(float) s_row = state + (bh * (qs_u64)p.DV + (qs_u64)dv) * (qs_u64)p.DK;

    float pred = 0.0f;
    for (qs_u32 dk = lane; dk < p.DK; dk += 32u) {
        const float s_dec = s_row[dk] * g_val;
        s_row[dk] = s_dec;
        pred = qs_fma(s_dec, qs_f32_from_bf16_hw(k_ptr[dk]), pred);
    }
    pred = qs_simd_sum_fast(pred);
    const float delta = b_val * (v_val - pred);

    float out_v = 0.0f;
    for (qs_u32 dk = lane; dk < p.DK; dk += 32u) {
        const float s_new = qs_fma(qs_f32_from_bf16_hw(k_ptr[dk]), delta, s_row[dk]);
        s_row[dk] = s_new;
        out_v = qs_fma(s_new, qs_f32_from_bf16_hw(q_ptr[dk]), out_v);
    }
    out_v = qs_simd_sum_fast(out_v);
    if (lane == 0u) {
        out[bh * (qs_u64)p.DV + (qs_u64)dv] = qs_bf16_from_f32_hw(out_v);
    }
}

// ---------------------------------------------------------------------------
// 3. Deterministic MoE Route Combine (`qs_llm_combine_bf16`)
//    One thread per output value (x [tokens, routes, width] bf16, weights [tokens, routes] f32).
//    Accumulates experts in route order with FMA and zero atomics.
// ---------------------------------------------------------------------------

QS_KERNEL qs_llm_combine_bf16(
    QS_BUF_IN(qs_bf16, x, 0),
    QS_BUF_IN(float, weights, 1),
    QS_BUF_OUT(qs_bf16, out, 2),
    QS_PARAM(QsCombineParams, p, 3)
    QS_METAL_ATTRS) {
    const qs_u32 col = QS_BLOCK_IDX_X() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X();
    const qs_u32 row = QS_BLOCK_IDX_Y() * QS_BLOCK_DIM_Y() + QS_THREAD_IDX_Y();
    if (col >= p.width || row >= p.tokens) return;
    float sum = 0.0f;
    for (qs_u32 i = 0u; i < p.routes; ++i) {
        const qs_u64 route = (qs_u64)row * (qs_u64)p.routes + (qs_u64)i;
        sum = qs_fma(qs_f32_from_bf16_hw(x[route * (qs_u64)p.width + (qs_u64)col]), weights[route], sum);
    }
    out[(qs_u64)row * (qs_u64)p.width + (qs_u64)col] = qs_bf16_from_f32_hw(sum);
}
