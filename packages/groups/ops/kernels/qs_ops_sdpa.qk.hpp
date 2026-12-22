// SPDX-License-Identifier: Apache-2.0
// Single-owner deterministic Dense GQA SDPA & Portable Flash SDPA Prefill kernels
// (migrated verbatim from src/metal/qs_ops.metal).
#include "qs_kernel.h"
#include <metal_stdlib>
#include <metal_math>
#include <metal_simdgroup>

using namespace metal;

typedef bfloat bfloat16_t;
typedef half float16_t;

// ---------------------------------------------------------------------------
// 8. Deterministic Dense GQA SDPA (`qs_dense_sdpa_mlx_bf16` + Split-K `bfloat4`)
//    Supports Q [B, HQ, SQ, D], strided K/V [B, HKV, SK, D] (D <= 256, stride_d == 1).
// ---------------------------------------------------------------------------
struct QsSdpaParams {
    uint B;
    uint HQ;
    uint HKV;
    uint SQ;
    uint SK;
    uint D;
    uint causal_offset; // if causal!=0, allow k <= causal_offset + sq
    uint is_causal;
    float scale;
    uint n_splits;      // number of K-splits (1..64)
    ulong k_sb;         // K strides in elements (dim 0, 1, 2; dim 3 == 1)
    ulong k_sh;
    ulong k_ss;
    ulong v_sb;         // V strides in elements (dim 0, 1, 2; dim 3 == 1)
    ulong v_sh;
    ulong v_ss;
};

// Single-owner Dense GQA SDPA (`qs_dense_sdpa_mlx_bf16`, shared by `fast_lossless` and `mlx`):
// Matches Stock MLX `sdpa_vector` (`sdpa_vector.h:25-211`) line-for-line for D <= 256:
// - TG = (1024, 1, 1) (BN = 32 simdgroups, BD = 32 lanes), Grid = (SQ, HQ, B).
// - Contiguous qk_per_thread = ceil(D / 32) elements per lane (d = lane * qk_per_thread + i).
// - Pre-scales q[i] = float(q_ptr[d]) * p.scale BEFORE dot product.
// - Loop k = sgi; k < max_k; k += 32: non-FMA score & output accumulation,
//   max_score init -FLT_MAX, metal::fast::exp, cross-simdgroup reduction via
//   max_scores[32], sum_exp_scores[32], outputs[32 * 32], direct division o[j] / sum_exp_score.
// Compiled with MathMode.precise, 100% deterministic, zero float atomics.
kernel void qs_dense_sdpa_mlx_bf16(
    const device bfloat16_t* Q [[buffer(0)]],
    const device bfloat16_t* K [[buffer(1)]],
    const device bfloat16_t* V [[buffer(2)]],
    device bfloat16_t* O       [[buffer(3)]],
    constant QsSdpaParams& p   [[buffer(4)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint sgi                   [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    const uint sq = tgid.x;
    const uint hq = tgid.y;
    const uint b = tgid.z;
    if (sq >= p.SQ || hq >= p.HQ || b >= p.B) return;

    constexpr uint BN = 32u;
    constexpr uint BD = 32u;

    const uint gqa = p.HQ / p.HKV;
    const uint hkv = hq / gqa;
    const uint D = p.D;
    const uint max_k = (p.is_causal != 0u)
        ? uint(min(ulong(p.SK), ulong(p.causal_offset) + ulong(sq) + 1ul))
        : p.SK;

    const device bfloat16_t* q_ptr = Q + (((size_t(b) * p.HQ + hq) * p.SQ + sq) * D);
    const device bfloat16_t* k_base = K + (size_t(b) * size_t(p.k_sb) + size_t(hkv) * size_t(p.k_sh));
    const device bfloat16_t* v_base = V + (size_t(b) * size_t(p.v_sb) + size_t(hkv) * size_t(p.v_sh));
    device bfloat16_t* o_ptr = O + (((size_t(b) * p.HQ + hq) * p.SQ + sq) * D);

    const uint qk_per_thread = (D + 31u) >> 5;
    const uint d_base = lane * qk_per_thread;

    threadgroup float outputs[BN * BD];
    threadgroup float max_scores[BN];
    threadgroup float sum_exp_scores[BN];

    float q[8];
    float o[8];
    for (uint i = 0u; i < qk_per_thread; ++i) {
        const uint d = d_base + i;
        q[i] = (d < D) ? (p.scale * float(q_ptr[d])) : 0.0f;
        o[i] = 0.0f;
    }

    float max_score = -metal::numeric_limits<float>::max();
    float sum_exp_score = 0.0f;

    if (D == 256u) {
        for (uint k = sgi; k < max_k; k += BN) {
            const device bfloat16_t* k_row = k_base + size_t(k) * size_t(p.k_ss) + d_base;
            const device bfloat16_t* v_row = v_base + size_t(k) * size_t(p.v_ss) + d_base;
            float score = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                score += q[j] * float(k_row[j]);
            }
            score = simd_sum(score);

            const float new_max = metal::max(max_score, score);
            const float factor = metal::fast::exp(max_score - new_max);
            const float exp_score = metal::fast::exp(score - new_max);
            max_score = new_max;
            sum_exp_score = sum_exp_score * factor + exp_score;

            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                o[j] = o[j] * factor + exp_score * float(v_row[j]);
            }
        }
    } else {
        for (uint k = sgi; k < max_k; k += BN) {
            const device bfloat16_t* k_row = k_base + size_t(k) * size_t(p.k_ss);
            const device bfloat16_t* v_row = v_base + size_t(k) * size_t(p.v_ss);
            float score = 0.0f;
            for (uint j = 0u; j < qk_per_thread; ++j) {
                const uint d = d_base + j;
                if (d < D) {
                    score += q[j] * float(k_row[d]);
                }
            }
            score = simd_sum(score);

            const float new_max = metal::max(max_score, score);
            const float factor = metal::fast::exp(max_score - new_max);
            const float exp_score = metal::fast::exp(score - new_max);
            max_score = new_max;
            sum_exp_score = sum_exp_score * factor + exp_score;

            for (uint j = 0u; j < qk_per_thread; ++j) {
                const uint d = d_base + j;
                if (d < D) {
                    o[j] = o[j] * factor + exp_score * float(v_row[d]);
                }
            }
        }
    }

    if (lane == 0u) {
        max_scores[sgi] = max_score;
        sum_exp_scores[sgi] = sum_exp_score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    max_score = max_scores[lane];
    const float new_max = simd_max(max_score);
    const float factor = metal::fast::exp(max_score - new_max);
    sum_exp_score = simd_sum(sum_exp_scores[lane] * factor);

    for (uint i = 0u; i < qk_per_thread; ++i) {
        outputs[lane * BD + sgi] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[sgi * BD + lane] * factor);
        o[i] = (sum_exp_score == 0.0f) ? o[i] : (o[i] / sum_exp_score);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) {
        const uint out_d_base = sgi * qk_per_thread;
        for (uint i = 0u; i < qk_per_thread; ++i) {
            const uint d = out_d_base + i;
            if (d < D) {
                o_ptr[d] = bfloat16_t(o[i]);
            }
        }
    }
}

// Exact MathOrder.mlx 2-Pass SDPA Pass 1 (`qs_dense_sdpa_mlx_2pass_1_bf16`):
// Matches Stock MLX `sdpa_vector_2pass_1` (`sdpa_vector.h:215-467`):
// - Strided block assignment `k = block_idx; k < max_k; k += blocks`.
// - Non-FMA score & output accumulation, max_score init -FLT_MAX, metal::fast::exp.
// - Truncates partial_o to bfloat16_t (matching MLX `out[i] = static_cast<T>(o[i])`).
// - Layout: partial_o [B * HQ, SQ, blocks, D] (bf16), partial_m/l [B * HQ, SQ, blocks] (f32).
// Grid: (HKV * (gqa / tg_y), B * SQ, blocks), TG: (32, tg_y, 1).
kernel void qs_dense_sdpa_mlx_2pass_1_bf16(
    const device bfloat16_t* Q [[buffer(0)]],
    const device bfloat16_t* K [[buffer(1)]],
    const device bfloat16_t* V [[buffer(2)]],
    device bfloat16_t* partial_o [[buffer(3)]],
    device float* partial_m    [[buffer(4)]],
    device float* partial_l    [[buffer(5)]],
    constant QsSdpaParams& p   [[buffer(6)]],
    uint3 tptg                 [[threads_per_threadgroup]],
    uint3 tidtg                [[thread_position_in_threadgroup]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    const uint hq = tgid.x * tptg.y + tidtg.y;
    const uint bs = tgid.y * tptg.z + tidtg.z;
    const uint block_idx = tgid.z;
    const uint b = bs / p.SQ;
    const uint sq = bs - b * p.SQ;
    if (hq >= p.HQ || b >= p.B || sq >= p.SQ || block_idx >= p.n_splits) return;

    const uint gqa = p.HQ / p.HKV;
    const uint hkv = hq / gqa;
    const uint D = p.D;
    const uint blocks = p.n_splits;
    const uint max_k = (p.is_causal != 0u)
        ? uint(min(ulong(p.SK), ulong(p.causal_offset) + ulong(sq) + 1ul))
        : p.SK;

    const uint bh = b * p.HQ + hq;
    const size_t q_off = size_t(bh) * size_t(p.SQ) + size_t(sq);
    const size_t slot = q_off * size_t(blocks) + size_t(block_idx);

    const device bfloat16_t* q_ptr = Q + q_off * size_t(D);
    const device bfloat16_t* k_base = K + (size_t(b) * size_t(p.k_sb) + size_t(hkv) * size_t(p.k_sh));
    const device bfloat16_t* v_base = V + (size_t(b) * size_t(p.v_sb) + size_t(hkv) * size_t(p.v_sh));
    device bfloat16_t* po_ptr = partial_o + slot * size_t(D);

    const uint qk_per_thread = (D + 31u) >> 5;
    const uint d_base = lane * qk_per_thread;

    float q[8];
    float o[8];
    for (uint i = 0u; i < qk_per_thread; ++i) {
        const uint d = d_base + i;
        q[i] = (d < D) ? (p.scale * float(q_ptr[d])) : 0.0f;
        o[i] = 0.0f;
    }

    float max_score = -metal::numeric_limits<float>::max();
    float sum_exp_score = 0.0f;

    if (D == 256u) {
        for (uint k = block_idx; k < max_k; k += blocks) {
            const device bfloat16_t* k_row = k_base + size_t(k) * size_t(p.k_ss) + d_base;
            const device bfloat16_t* v_row = v_base + size_t(k) * size_t(p.v_ss) + d_base;
            float score = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                score += q[j] * float(k_row[j]);
            }
            score = simd_sum(score);

            const float new_max = metal::max(max_score, score);
            const float factor = metal::fast::exp(max_score - new_max);
            const float exp_score = metal::fast::exp(score - new_max);
            max_score = new_max;
            sum_exp_score = sum_exp_score * factor + exp_score;

            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                o[j] = o[j] * factor + exp_score * float(v_row[j]);
            }
        }
        if (lane == 0u) {
            partial_m[slot] = max_score;
            partial_l[slot] = sum_exp_score;
        }
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            po_ptr[d_base + j] = bfloat16_t(o[j]);
        }
        return;
    }

    for (uint k = block_idx; k < max_k; k += blocks) {
        const device bfloat16_t* k_row = k_base + size_t(k) * size_t(p.k_ss);
        const device bfloat16_t* v_row = v_base + size_t(k) * size_t(p.v_ss);
        float score = 0.0f;
        for (uint j = 0u; j < qk_per_thread; ++j) {
            const uint d = d_base + j;
            if (d < D) {
                score += q[j] * float(k_row[d]);
            }
        }
        score = simd_sum(score);

        const float new_max = metal::max(max_score, score);
        const float factor = metal::fast::exp(max_score - new_max);
        const float exp_score = metal::fast::exp(score - new_max);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;

        for (uint j = 0u; j < qk_per_thread; ++j) {
            const uint d = d_base + j;
            if (d < D) {
                o[j] = o[j] * factor + exp_score * float(v_row[d]);
            }
        }
    }

    if (lane == 0u) {
        partial_m[slot] = max_score;
        partial_l[slot] = sum_exp_score;
    }
    for (uint j = 0u; j < qk_per_thread; ++j) {
        const uint d = d_base + j;
        if (d < D) {
            po_ptr[d] = bfloat16_t(o[j]);
        }
    }
}

// Exact MathOrder.mlx 2-Pass SDPA Pass 2 (`qs_dense_sdpa_mlx_2pass_2_bf16`):
// Matches Stock MLX `sdpa_vector_2pass_2` (`sdpa_vector.h:614-687`) line-for-line:
// - TG = (1024, 1, 1) (BN = 32 simdgroups, BD = 32 lanes), Grid = (SQ, HQ, B).
// - metal::fast::exp, bf16 partial_o cast to float, outputs[32 * 32] transpose, direct o[i] / sum_exp_score.
kernel void qs_dense_sdpa_mlx_2pass_2_bf16(
    const device bfloat16_t* partial_o [[buffer(0)]],
    const device float* partial_m      [[buffer(1)]],
    const device float* partial_l      [[buffer(2)]],
    device bfloat16_t* O               [[buffer(3)]],
    constant QsSdpaParams& p           [[buffer(4)]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint sgi                           [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]) {
    const uint sq = tgid.x;
    const uint hq = tgid.y;
    const uint b = tgid.z;
    if (sq >= p.SQ || hq >= p.HQ || b >= p.B) return;

    constexpr uint BN = 32u;
    constexpr uint BD = 32u;

    const uint D = p.D;
    const uint blocks = p.n_splits;
    const uint elem_per_thread = (D + 31u) >> 5;
    const uint d_base = lane * elem_per_thread;

    const uint bh = b * p.HQ + hq;
    const size_t q_off = size_t(bh) * size_t(p.SQ) + size_t(sq);
    const size_t base_slot = q_off * size_t(blocks);

    const device bfloat16_t* partials = partial_o + base_slot * size_t(D);
    const device float* maxs = partial_m + base_slot;
    const device float* sums = partial_l + base_slot;
    device bfloat16_t* o_ptr = O + q_off * size_t(D);

    threadgroup float outputs[BN * BD];

    float max_score = -metal::numeric_limits<float>::max();
    for (uint bi = lane; bi < blocks; bi += BN) {
        max_score = metal::max(max_score, maxs[bi]);
    }
    max_score = simd_max(max_score);

    float sum_exp_score = 0.0f;
    for (uint bi = lane; bi < blocks; bi += BN) {
        const float factor = metal::fast::exp(maxs[bi] - max_score);
        sum_exp_score += factor * sums[bi];
    }
    sum_exp_score = simd_sum(sum_exp_score);

    float o[8];
    for (uint i = 0u; i < elem_per_thread; ++i) {
        o[i] = 0.0f;
    }
    for (uint bi = sgi; bi < blocks; bi += BN) {
        const float factor = metal::fast::exp(maxs[bi] - max_score);
        const device bfloat16_t* p_row = partials + size_t(bi) * size_t(D);
        for (uint i = 0u; i < elem_per_thread; ++i) {
            const uint d = d_base + i;
            if (d < D) {
                o[i] += factor * float(p_row[d]);
            }
        }
    }

    for (uint i = 0u; i < elem_per_thread; ++i) {
        outputs[lane * BD + sgi] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[sgi * BD + lane]);
        o[i] = (sum_exp_score == 0.0f) ? o[i] : (o[i] / sum_exp_score);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) {
        const uint out_d_base = sgi * elem_per_thread;
        for (uint i = 0u; i < elem_per_thread; ++i) {
            const uint d = out_d_base + i;
            if (d < D) {
                o_ptr[d] = bfloat16_t(o[i]);
            }
        }
    }
}

// Stage 1 of Split-K GQA Flash SDPA: grid = { n_splits, SQ, B * HQ }, tg = { 32, 1, 1 }.
// Fills all 80 M5 Ultra GPU cores across K splits with coalesced bfloat4 loads!
kernel void qs_dense_sdpa_splitk_bf16(
    const device bfloat16_t* Q [[buffer(0)]],
    const device bfloat16_t* K [[buffer(1)]],
    const device bfloat16_t* V [[buffer(2)]],
    device float* partial_m    [[buffer(3)]],
    device float* partial_l    [[buffer(4)]],
    device float* partial_o    [[buffer(5)]],
    constant QsSdpaParams& p   [[buffer(6)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    const uint ns = tgid.x;
    const uint sq = tgid.y;
    const uint bh = tgid.z;
    const uint b = bh / p.HQ;
    const uint hq = bh - b * p.HQ;
    if (ns >= p.n_splits || sq >= p.SQ || b >= p.B) return;

    const uint gqa = p.HQ / p.HKV;
    const uint hkv = hq / gqa;
    const uint D = p.D;
    const uint max_k = (p.is_causal != 0u)
        ? uint(min(ulong(p.SK), ulong(p.causal_offset) + ulong(sq) + 1ul))
        : p.SK;

    const uint chunk = (p.SK + p.n_splits - 1u) / p.n_splits;
    const uint k_beg = ns * chunk;
    const uint k_end = min(k_beg + chunk, max_k);
    const size_t slot = ((size_t(bh) * p.SQ + sq) * p.n_splits) + ns;

    if (k_beg >= k_end) {
        if (lane == 0u) {
            partial_m[slot] = -INFINITY;
            partial_l[slot] = 0.0f;
        }
        return;
    }

    const device bfloat16_t* q_ptr = Q + (((size_t(b) * p.HQ + hq) * p.SQ + sq) * D);
    const device bfloat16_t* k_base = K + (size_t(b) * size_t(p.k_sb) + size_t(hkv) * size_t(p.k_sh));
    const device bfloat16_t* v_base = V + (size_t(b) * size_t(p.v_sb) + size_t(hkv) * size_t(p.v_sh));
    device float* po_ptr = partial_o + slot * D;

    const float scale_log2 = p.scale * 1.4426950408889634f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    if (D == 256u) {
        const device bfloat4* q4 = (const device bfloat4*)q_ptr;
        float4 q0 = float4(q4[lane]);
        float4 q1 = float4(q4[lane + 32u]);
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        const size_t k_ss4 = size_t(p.k_ss) >> 2;
        const size_t v_ss4 = size_t(p.v_ss) >> 2;
        const device bfloat4* k4_base = (const device bfloat4*)k_base;
        const device bfloat4* v4_base = (const device bfloat4*)v_base;

        for (uint k = k_beg; k < k_end; ++k) {
            const device bfloat4* k4 = k4_base + size_t(k) * k_ss4;
            const device bfloat4* v4 = v4_base + size_t(k) * v_ss4;
            float4 kv0 = float4(k4[lane]);
            float4 kv1 = float4(k4[lane + 32u]);
            float4 vv0 = float4(v4[lane]);
            float4 vv1 = float4(v4[lane + 32u]);
            float dot = metal::dot(q0, kv0) + metal::dot(q1, kv1);
            dot = simd_sum(dot) * scale_log2;

            const float m_new = metal::max(m_max, dot);
            const float alpha = (k == k_beg) ? 0.0f : metal::exp2(m_max - m_new);
            const float w_k = metal::exp2(dot - m_new);
            l_sum = l_sum * alpha + w_k;
            acc0 = metal::fma(float4(w_k), vv0, acc0 * alpha);
            acc1 = metal::fma(float4(w_k), vv1, acc1 * alpha);
            m_max = m_new;
        }
        if (lane == 0u) {
            partial_m[slot] = m_max;
            partial_l[slot] = l_sum;
        }
        device float4* po4 = (device float4*)po_ptr;
        po4[lane] = acc0;
        po4[lane + 32u] = acc1;
        return;
    }

    float q_reg[8];
    float acc[8];
    const uint n_elem = (D + 31u) >> 5;
    for (uint i = 0; i < n_elem; ++i) {
        const uint d = i * 32u + lane;
        q_reg[i] = (d < D) ? float(q_ptr[d]) : 0.0f;
        acc[i] = 0.0f;
    }
    for (uint k = k_beg; k < k_end; ++k) {
        const device bfloat16_t* k_ptr = k_base + size_t(k) * size_t(p.k_ss);
        const device bfloat16_t* v_ptr = v_base + size_t(k) * size_t(p.v_ss);
        float dot = 0.0f;
        for (uint i = 0; i < n_elem; ++i) {
            const uint d = i * 32u + lane;
            const float kv = (d < D) ? float(k_ptr[d]) : 0.0f;
            dot = metal::fma(q_reg[i], kv, dot);
        }
        dot = simd_sum(dot) * scale_log2;
        const float m_new = metal::max(m_max, dot);
        const float alpha = (k == k_beg) ? 0.0f : metal::exp2(m_max - m_new);
        const float w_k = metal::exp2(dot - m_new);
        l_sum = l_sum * alpha + w_k;
        for (uint i = 0; i < n_elem; ++i) {
            const uint d = i * 32u + lane;
            const float vv = (d < D) ? float(v_ptr[d]) : 0.0f;
            acc[i] = metal::fma(w_k, vv, acc[i] * alpha);
        }
        m_max = m_new;
    }
    if (lane == 0u) {
        partial_m[slot] = m_max;
        partial_l[slot] = l_sum;
    }
    for (uint i = 0; i < n_elem; ++i) {
        const uint d = i * 32u + lane;
        if (d < D) po_ptr[d] = acc[i];
    }
}

// Stage 2 of Split-K GQA Flash SDPA: deterministic fixed-order LSE merge across 0..n_splits-1.
// grid = { SQ, HQ, B }, tg = { 32, 1, 1 }.
kernel void qs_dense_sdpa_merge_bf16(
    const device float* partial_m [[buffer(0)]],
    const device float* partial_l [[buffer(1)]],
    const device float* partial_o [[buffer(2)]],
    device bfloat16_t* O          [[buffer(3)]],
    constant QsSdpaParams& p      [[buffer(4)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint lane                     [[thread_index_in_simdgroup]]) {
    const uint sq = tgid.x;
    const uint hq = tgid.y;
    const uint b = tgid.z;
    if (sq >= p.SQ || hq >= p.HQ || b >= p.B) return;

    const uint D = p.D;
    const uint bh = b * p.HQ + hq;
    const size_t base_slot = (size_t(bh) * p.SQ + sq) * p.n_splits;
    device bfloat16_t* o_ptr = O + (((size_t(b) * p.HQ + hq) * p.SQ + sq) * D);

    float m_tot = -INFINITY;
    for (uint ns = 0; ns < p.n_splits; ++ns) {
        const float l_s = partial_l[base_slot + ns];
        if (l_s > 0.0f) m_tot = metal::max(m_tot, partial_m[base_slot + ns]);
    }

    if (D == 256u) {
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        float l_tot = 0.0f;
        for (uint ns = 0; ns < p.n_splits; ++ns) {
            const float l_s = partial_l[base_slot + ns];
            if (l_s <= 0.0f) continue;
            const float w = metal::exp2(partial_m[base_slot + ns] - m_tot);
            l_tot += l_s * w;
            const device float4* po4 = (const device float4*)(partial_o + (base_slot + ns) * D);
            acc0 = metal::fma(float4(w), po4[lane], acc0);
            acc1 = metal::fma(float4(w), po4[lane + 32u], acc1);
        }
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        device bfloat4* o4 = (device bfloat4*)o_ptr;
        o4[lane] = bfloat4(acc0 * inv_l);
        o4[lane + 32u] = bfloat4(acc1 * inv_l);
        return;
    }

    float acc[8];
    const uint n_elem = (D + 31u) >> 5;
    for (uint i = 0; i < n_elem; ++i) acc[i] = 0.0f;
    float l_tot = 0.0f;
    for (uint ns = 0; ns < p.n_splits; ++ns) {
        const float l_s = partial_l[base_slot + ns];
        if (l_s <= 0.0f) continue;
        const float w = metal::exp2(partial_m[base_slot + ns] - m_tot);
        l_tot += l_s * w;
        const device float* po = partial_o + (base_slot + ns) * D;
        for (uint i = 0; i < n_elem; ++i) {
            const uint d = i * 32u + lane;
            if (d < D) acc[i] = metal::fma(w, po[d], acc[i]);
        }
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    for (uint i = 0; i < n_elem; ++i) {
        const uint d = i * 32u + lane;
        if (d < D) o_ptr[d] = bfloat16_t(acc[i] * inv_l);
    }
}

// ---------------------------------------------------------------------------
// 14. Portable Tiled Flash SDPA Prefill (`qs_flash_sdpa_prefill_portable_bf16`)
//     Apple7-Apple10 fallback when NAX is unavailable. 4 simdgroups (128 threads/TG)
//     share 16-key K/V tiles in 8 KiB TG SRAM -> 4x KV DRAM reuse, 100% deterministic.
//     Grid: (ceil(SQ / 4), HQ, B), TG: (128, 1, 1).
// ---------------------------------------------------------------------------
kernel void qs_flash_sdpa_prefill_portable_bf16(
    const device bfloat16_t* Q [[buffer(0)]],
    const device bfloat16_t* K [[buffer(1)]],
    const device bfloat16_t* V [[buffer(2)]],
    device bfloat16_t* O       [[buffer(3)]],
    constant QsSdpaParams& p   [[buffer(4)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sgi                   [[simdgroup_index_in_threadgroup]]) {
    const uint q0 = tgid.x * 4u;
    const uint hq = tgid.y;
    const uint b = tgid.z;
    if (q0 >= p.SQ || hq >= p.HQ || b >= p.B) return;

    const uint D = p.D;
    const uint sm_ld = (D + 7u) & ~7u;
    const uint gqa = p.HQ / p.HKV;
    const uint hkv = hq / gqa;
    const uint q_tg_len = min(4u, p.SQ - q0);
    const uint sq = q0 + sgi;
    const bool valid_q = (sq < p.SQ);

    const uint k_max_tg = (p.is_causal != 0u)
        ? uint(min(ulong(p.SK), ulong(p.causal_offset) + ulong(q0 + q_tg_len - 1u) + 1ul))
        : p.SK;
    const uint max_k = valid_q
        ? ((p.is_causal != 0u)
            ? uint(min(ulong(p.SK), ulong(p.causal_offset) + ulong(sq) + 1ul))
            : p.SK)
        : 0u;

    const device bfloat16_t* q_ptr = Q + (((size_t(b) * size_t(p.HQ) + size_t(hq)) * size_t(p.SQ) + size_t(min(sq, p.SQ - 1u))) * size_t(D));
    const device bfloat16_t* k_base = K + (size_t(b) * size_t(p.k_sb) + size_t(hkv) * size_t(p.k_sh));
    const device bfloat16_t* v_base = V + (size_t(b) * size_t(p.v_sb) + size_t(hkv) * size_t(p.v_sh));
    device bfloat16_t* o_ptr = O + (((size_t(b) * size_t(p.HQ) + size_t(hq)) * size_t(p.SQ) + size_t(min(sq, p.SQ - 1u))) * size_t(D));

    threadgroup uint4 smKV_u4[16 * 32]; // 8 KiB, 16-byte aligned
    threadgroup bfloat16_t* smKV = (threadgroup bfloat16_t*)smKV_u4;

    float q_reg[8];
    float acc[8];
    const uint n_elem = (D + 31u) >> 5;
    for (uint i = 0; i < n_elem; ++i) {
        const uint d = i * 32u + lane;
        q_reg[i] = (valid_q && d < D) ? float(q_ptr[d]) : 0.0f;
        acc[i] = 0.0f;
    }

    const float scale_log2 = p.scale * 1.4426950408889634f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    const bool k_vec8 = ((D & 7u) == 0u) &&
                        ((reinterpret_cast<ulong>(k_base) & 15ul) == 0ul) &&
                        ((p.k_ss & 7ul) == 0ul);
    const bool v_vec8 = ((D & 7u) == 0u) &&
                        ((reinterpret_cast<ulong>(v_base) & 15ul) == 0ul) &&
                        ((p.v_ss & 7ul) == 0ul);
    const uint d_vecs = D >> 3;
    const uint sm_ld_vecs = sm_ld >> 3;
    const uint total_vecs = 16u * d_vecs;
    const uint total_elems = 16u * D;

    for (uint kt = 0; kt < k_max_tg; kt += 16u) {
        // Load K[kt : kt+16, 0 : D] into smKV.
        if (k_vec8) {
            for (uint idx = tid; idx < total_vecs; idx += 128u) {
                const uint r = idx / d_vecs;
                const uint dv = idx - r * d_vecs;
                const uint k_idx = kt + r;
                if (k_idx < p.SK) {
                    const device uint4* src = (const device uint4*)(k_base + size_t(k_idx) * size_t(p.k_ss)) + dv;
                    smKV_u4[r * sm_ld_vecs + dv] = *src;
                } else {
                    smKV_u4[r * sm_ld_vecs + dv] = uint4(0u);
                }
            }
        } else {
            for (uint idx = tid; idx < total_elems; idx += 128u) {
                const uint r = idx / D;
                const uint d = idx - r * D;
                const uint k_idx = kt + r;
                smKV[r * sm_ld + d] = (k_idx < p.SK)
                    ? k_base[size_t(k_idx) * size_t(p.k_ss) + size_t(d)]
                    : bfloat16_t(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute 16 attention scores + online softmax weights in registers.
        float pw[16];
        float tile_alpha = 1.0f;
        const bool sg_active = valid_q && (kt < max_k);
        if (sg_active) {
            const uint k_cnt = min(16u, max_k - kt);
            float scores[16];
            float row_max = -INFINITY;
            for (uint r = 0; r < 16u; ++r) {
                if (r < k_cnt) {
                    const threadgroup bfloat16_t* kr = smKV + r * sm_ld;
                    float dot = 0.0f;
                    for (uint i = 0; i < n_elem; ++i) {
                        const uint d = i * 32u + lane;
                        const float kv = (d < D) ? float(kr[d]) : 0.0f;
                        dot = metal::fma(q_reg[i], kv, dot);
                    }
                    const float sc = simd_sum(dot) * scale_log2;
                    scores[r] = sc;
                    row_max = metal::max(row_max, sc);
                } else {
                    scores[r] = -INFINITY;
                }
            }
            const float m_new = metal::max(m_max, row_max);
            tile_alpha = (m_max == -INFINITY) ? 0.0f : metal::exp2(m_max - m_new);
            float row_sum = 0.0f;
            for (uint r = 0; r < 16u; ++r) {
                const float w = (r < k_cnt) ? metal::exp2(scores[r] - m_new) : 0.0f;
                pw[r] = w;
                row_sum += w;
            }
            l_sum = l_sum * tile_alpha + row_sum;
            m_max = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load V[kt : kt+16, 0 : D] into smKV.
        if (v_vec8) {
            for (uint idx = tid; idx < total_vecs; idx += 128u) {
                const uint r = idx / d_vecs;
                const uint dv = idx - r * d_vecs;
                const uint k_idx = kt + r;
                if (k_idx < p.SK) {
                    const device uint4* src = (const device uint4*)(v_base + size_t(k_idx) * size_t(p.v_ss)) + dv;
                    smKV_u4[r * sm_ld_vecs + dv] = *src;
                } else {
                    smKV_u4[r * sm_ld_vecs + dv] = uint4(0u);
                }
            }
        } else {
            for (uint idx = tid; idx < total_elems; idx += 128u) {
                const uint r = idx / D;
                const uint d = idx - r * D;
                const uint k_idx = kt + r;
                smKV[r * sm_ld + d] = (k_idx < p.SK)
                    ? v_base[size_t(k_idx) * size_t(p.v_ss) + size_t(d)]
                    : bfloat16_t(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            const uint k_cnt = min(16u, max_k - kt);
            for (uint i = 0; i < n_elem; ++i) {
                acc[i] *= tile_alpha;
            }
            for (uint r = 0; r < k_cnt; ++r) {
                const threadgroup bfloat16_t* vr = smKV + r * sm_ld;
                const float w = pw[r];
                for (uint i = 0; i < n_elem; ++i) {
                    const uint d = i * 32u + lane;
                    if (d < D) acc[i] = metal::fma(w, float(vr[d]), acc[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!valid_q) return;
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint i = 0; i < n_elem; ++i) {
        const uint d = i * 32u + lane;
        if (d < D) o_ptr[d] = bfloat16_t(acc[i] * inv_l);
    }
}
