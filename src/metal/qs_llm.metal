// Quicksilver High-Level LLM Compute Primitives (`quicksilver.ext.llm`).
// 100% deterministic (zero float atomics, fixed loop order, lowest-index tie breaking, no -INFINITY).
// Designed for Llama, Qwen, DeepSeek, Gemma, GLM, Mixtral, and Hybrid GDN/SSM architectures.
#include <metal_stdlib>
#include <metal_math>

using namespace metal;

typedef bfloat bfloat16_t;
typedef half float16_t;

// ---------------------------------------------------------------------------
// 1. Fused Add-Residual + RMSNorm (`qs_llm_rmsnorm_residual_bf16`)
//    Computes: x_out = x + residual; normed = rms_norm(x_out, weight, eps)
//    In-place safe when x_out == x. 1 TG (256 threads) per row m.
//    Uses the exact same `vec8` predicate and per-H reduction tree as
//    `qs_rms_norm_bf16` (`src/metal/qs_ops.metal`) so fused output is
//    0-ULP bit-identical to unfused `add` + `rmsNorm` across all H and alignments.
// ---------------------------------------------------------------------------
struct QsRmsResParams {
    uint M;
    uint H;
    float eps;
    uint has_weight;
};

inline void qs_load_add_bf16x8(
    const device bfloat16_t* xr,
    const device bfloat16_t* rr,
    uint v,
    bool inputs_aligned16,
    thread float4& x0,
    thread float4& x1,
    thread uint4& sum_packed) {
    if (inputs_aligned16) {
        const uint4 au = reinterpret_cast<const device uint4*>(xr)[v];
        const uint4 bu = reinterpret_cast<const device uint4*>(rr)[v];
        const bfloat4 s0 = bfloat4(float4(as_type<vec<bfloat16_t, 4>>(au.xy)) +
                                   float4(as_type<vec<bfloat16_t, 4>>(bu.xy)));
        const bfloat4 s1 = bfloat4(float4(as_type<vec<bfloat16_t, 4>>(au.zw)) +
                                   float4(as_type<vec<bfloat16_t, 4>>(bu.zw)));
        x0 = float4(s0);
        x1 = float4(s1);
        const uint2 lo = as_type<uint2>(s0);
        const uint2 hi = as_type<uint2>(s1);
        sum_packed = uint4(lo.x, lo.y, hi.x, hi.y);
    } else {
        const uint base = v << 3;
        bfloat4 s0, s1;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            s0[i] = bfloat16_t(float(xr[base + i]) + float(rr[base + i]));
            s1[i] = bfloat16_t(float(xr[base + 4u + i]) + float(rr[base + 4u + i]));
        }
        x0 = float4(s0);
        x1 = float4(s1);
        const uint2 lo = as_type<uint2>(s0);
        const uint2 hi = as_type<uint2>(s1);
        sum_packed = uint4(lo.x, lo.y, hi.x, hi.y);
    }
}

kernel void qs_llm_rmsnorm_residual_bf16(
    const device bfloat16_t* x        [[buffer(0)]],
    const device bfloat16_t* residual [[buffer(1)]],
    const device bfloat16_t* w        [[buffer(2)]],
    device bfloat16_t* x_out          [[buffer(3)]],
    device bfloat16_t* normed         [[buffer(4)]],
    constant QsRmsResParams& p        [[buffer(5)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]],
    uint sgi                          [[simdgroup_index_in_threadgroup]]) {
    if (tgid >= p.M) return;
    const size_t row_off = size_t(tgid) * size_t(p.H);
    const device bfloat16_t* xr = x + row_off;
    const device bfloat16_t* rr = residual + row_off;
    device bfloat16_t* xo = x_out + row_off;
    device bfloat16_t* no = normed + row_off;

    threadgroup float sg_sums[8];
    // Match `qs_rms_norm_bf16(x_out, w, normed, p)` predicate verbatim so the
    // reduction tree is selected identically for every H and row alignment.
    const bool vec8 = ((p.H & 7u) == 0u) &&
                      ((reinterpret_cast<ulong>(xo) & 15ul) == 0ul) &&
                      ((reinterpret_cast<ulong>(no) & 15ul) == 0ul) &&
                      ((p.has_weight == 0u) || ((reinterpret_cast<ulong>(w) & 15ul) == 0ul));

    if (vec8) {
        const uint h_v8 = p.H >> 3;
        const bool inputs_aligned16 = ((reinterpret_cast<ulong>(xr) & 15ul) == 0ul) &&
                                      ((reinterpret_cast<ulong>(rr) & 15ul) == 0ul);
        const device uint4* wv = reinterpret_cast<const device uint4*>(w);
        device uint4* xov = reinterpret_cast<device uint4*>(xo);
        device uint4* nov = reinterpret_cast<device uint4*>(no);

        if (h_v8 <= 256u) {
            float4 x0 = float4(0.0f);
            float4 x1 = float4(0.0f);
            float sum_sq = 0.0f;
            if (tid < h_v8) {
                uint4 sum_packed;
                qs_load_add_bf16x8(xr, rr, tid, inputs_aligned16, x0, x1, sum_packed);
                xov[tid] = sum_packed;
                float4 sq = x0 * x0;
                sq = metal::fma(x1, x1, sq);
                sum_sq = (sq.x + sq.y) + (sq.z + sq.w);
            }
            const float sg = simd_sum(sum_sq);
            if (lane == 0u) sg_sums[sgi] = sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                float total = 0.0f;
                for (uint s = 0u; s < 8u; ++s) total += sg_sums[s];
                sg_sums[0] = metal::rsqrt(total / float(p.H) + p.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv_rms = sg_sums[0];

            if (tid < h_v8) {
                if (p.has_weight != 0u) {
                    const uint4 wu = wv[tid];
                    const float4 w0 = float4(as_type<vec<bfloat16_t, 4>>(wu.xy));
                    const float4 w1 = float4(as_type<vec<bfloat16_t, 4>>(wu.zw));
                    const uint2 lo = as_type<uint2>(bfloat4(x0 * inv_rms * w0));
                    const uint2 hi = as_type<uint2>(bfloat4(x1 * inv_rms * w1));
                    nov[tid] = uint4(lo.x, lo.y, hi.x, hi.y);
                } else {
                    const uint2 lo = as_type<uint2>(bfloat4(x0 * inv_rms));
                    const uint2 hi = as_type<uint2>(bfloat4(x1 * inv_rms));
                    nov[tid] = uint4(lo.x, lo.y, hi.x, hi.y);
                }
            }
            return;
        }

        // Vectorized uint4 path for H > 2048.
        float4 sq_acc = float4(0.0f);
        for (uint v = tid; v < h_v8; v += 256u) {
            float4 x0, x1;
            uint4 sum_packed;
            qs_load_add_bf16x8(xr, rr, v, inputs_aligned16, x0, x1, sum_packed);
            xov[v] = sum_packed;
            sq_acc = metal::fma(x0, x0, sq_acc);
            sq_acc = metal::fma(x1, x1, sq_acc);
        }
        const float sum_sq = (sq_acc.x + sq_acc.y) + (sq_acc.z + sq_acc.w);
        const float sg = simd_sum(sum_sq);
        if (lane == 0u) sg_sums[sgi] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float total = 0.0f;
            for (uint s = 0u; s < 8u; ++s) total += sg_sums[s];
            sg_sums[0] = metal::rsqrt(total / float(p.H) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = sg_sums[0];

        if (p.has_weight != 0u) {
            for (uint v = tid; v < h_v8; v += 256u) {
                const uint4 xu = xov[v];
                const uint4 wu = wv[v];
                const float4 x0 = float4(as_type<vec<bfloat16_t, 4>>(xu.xy));
                const float4 x1 = float4(as_type<vec<bfloat16_t, 4>>(xu.zw));
                const float4 w0 = float4(as_type<vec<bfloat16_t, 4>>(wu.xy));
                const float4 w1 = float4(as_type<vec<bfloat16_t, 4>>(wu.zw));
                const uint2 lo = as_type<uint2>(bfloat4(x0 * inv_rms * w0));
                const uint2 hi = as_type<uint2>(bfloat4(x1 * inv_rms * w1));
                nov[v] = uint4(lo.x, lo.y, hi.x, hi.y);
            }
        } else {
            for (uint v = tid; v < h_v8; v += 256u) {
                const uint4 xu = xov[v];
                const float4 x0 = float4(as_type<vec<bfloat16_t, 4>>(xu.xy));
                const float4 x1 = float4(as_type<vec<bfloat16_t, 4>>(xu.zw));
                const uint2 lo = as_type<uint2>(bfloat4(x0 * inv_rms));
                const uint2 hi = as_type<uint2>(bfloat4(x1 * inv_rms));
                nov[v] = uint4(lo.x, lo.y, hi.x, hi.y);
            }
        }
        return;
    }

    float sum_sq = 0.0f;
    for (uint h = tid; h < p.H; h += 256u) {
        const float sum_v = float(xr[h]) + float(rr[h]);
        const bfloat16_t sum_bf = bfloat16_t(sum_v);
        xo[h] = sum_bf;
        const float fv = float(sum_bf);
        sum_sq = metal::fma(fv, fv, sum_sq);
    }
    const float sg = simd_sum(sum_sq);
    if (lane == 0u) sg_sums[sgi] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float total = 0.0f;
        for (uint s = 0; s < 8u; ++s) total += sg_sums[s];
        sg_sums[0] = metal::rsqrt(total / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_sums[0];

    if (p.has_weight != 0u) {
        for (uint h = tid; h < p.H; h += 256u) {
            no[h] = bfloat16_t(float(xo[h]) * inv_rms * float(w[h]));
        }
    } else {
        for (uint h = tid; h < p.H; h += 256u) {
            no[h] = bfloat16_t(float(xo[h]) * inv_rms);
        }
    }
}


// ---------------------------------------------------------------------------
// 4. Deterministic Paged GQA FlashAttention (`qs_llm_paged_gqa_attn_bf16`)
//    Q            [B, SQ, HQ, D] bf16
//    k_cache      [num_pages, page_size, HKV, D] bf16
//    v_cache      [num_pages, page_size, HKV, D] bf16
//    block_tables [B, max_pages] int32
//    seq_lens     [B] int32 (total valid KV length including current SQ tokens)
//    O            [B, SQ, HQ, D] bf16
//    1 simdgroup (32 threads) per (sq, hq, b). Supports causal, sliding window, and softcap.
// ---------------------------------------------------------------------------
struct QsPagedAttnParams {
    uint B;
    uint SQ;
    uint HQ;
    uint HKV;
    uint D;
    uint page_size;
    uint max_pages;
    uint is_causal;
    uint window_size; // 0 = unlimited
    float scale;
    float softcap;    // 0.0 = disabled (Gemma uses > 0)
    uint num_pages;
};

kernel void qs_llm_paged_gqa_attn_bf16(
    const device bfloat16_t* Q       [[buffer(0)]],
    const device bfloat16_t* k_cache [[buffer(1)]],
    const device bfloat16_t* v_cache [[buffer(2)]],
    const device int* block_tables   [[buffer(3)]],
    const device int* seq_lens       [[buffer(4)]],
    device bfloat16_t* O             [[buffer(5)]],
    constant QsPagedAttnParams& p    [[buffer(6)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]]) {
    const uint sq = tgid.x;
    const uint hq = tgid.y;
    const uint b = tgid.z;
    if (sq >= p.SQ || hq >= p.HQ || b >= p.B) return;

    const uint D = p.D;
    device bfloat16_t* o_ptr = O + (((size_t(b) * p.SQ + sq) * p.HQ + hq) * D);
    const uint n_elem = (D + 31u) >> 5;
    const int sl_raw = seq_lens[b];
    if (sl_raw <= 0) {
        for (uint i = 0; i < n_elem; ++i) {
            const uint d = i * 32u + lane;
            if (d < D) o_ptr[d] = bfloat16_t(0.0f);
        }
        return;
    }
    const uint seq_len = uint(sl_raw);
    const uint gqa = p.HQ / p.HKV;
    const uint hkv = hq / gqa;

    // For multi-token verify (SQ > 1), query sq sits at logical pos (seq_len - SQ + sq).
    const uint q_pos = (seq_len >= p.SQ) ? (seq_len - p.SQ + sq) : sq;
    const uint max_k = (p.is_causal != 0u) ? min(seq_len, q_pos + 1u) : seq_len;
    const uint min_k = (p.window_size > 0u && max_k > p.window_size) ? (max_k - p.window_size) : 0u;

    const device bfloat16_t* q_ptr = Q + (((size_t(b) * p.SQ + sq) * p.HQ + hq) * D);
    const device int* bt = block_tables + size_t(b) * size_t(p.max_pages);

    float q_reg[8];
    float acc[8];
    for (uint i = 0; i < n_elem; ++i) {
        const uint d = i * 32u + lane;
        q_reg[i] = (d < D) ? float(q_ptr[d]) : 0.0f;
        acc[i] = 0.0f;
    }

    float m_max = 0.0f;
    float l_sum = 0.0f;
    bool first = true;

    for (uint k = min_k; k < max_k; ++k) {
        const uint page_idx = k / p.page_size;
        if (page_idx >= p.max_pages) break;
        const uint page_off = k - page_idx * p.page_size;
        const int phys_page = bt[page_idx];
        if (phys_page < 0 || uint(phys_page) >= p.num_pages) continue;
        const size_t kv_slot = size_t(phys_page) * size_t(p.page_size) + size_t(page_off);
        const size_t kv_off = (kv_slot * size_t(p.HKV) + size_t(hkv)) * size_t(D);
        const device bfloat16_t* kp = k_cache + kv_off;
        const device bfloat16_t* vp = v_cache + kv_off;

        float dot = 0.0f;
        for (uint i = 0; i < n_elem; ++i) {
            const uint d = i * 32u + lane;
            const float kv = (d < D) ? float(kp[d]) : 0.0f;
            dot = metal::fma(q_reg[i], kv, dot);
        }
        dot = simd_sum(dot) * p.scale;
        if (p.softcap > 0.0f) {
            dot = p.softcap * metal::tanh(metal::clamp(dot / p.softcap, -15.0f, 15.0f));
        }

        const float m_new = first ? dot : metal::max(m_max, dot);
        const float alpha = first ? 0.0f : metal::exp(m_max - m_new);
        const float w_k = metal::exp(dot - m_new);
        l_sum = l_sum * alpha + w_k;
        for (uint i = 0; i < n_elem; ++i) {
            const uint d = i * 32u + lane;
            const float vv = (d < D) ? float(vp[d]) : 0.0f;
            acc[i] = metal::fma(w_k, vv, acc[i] * alpha);
        }
        m_max = m_new;
        first = false;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint i = 0; i < n_elem; ++i) {
        const uint d = i * 32u + lane;
        if (d < D) o_ptr[d] = bfloat16_t(acc[i] * inv_l);
    }
}

// ---------------------------------------------------------------------------
// 9. Dense GQA Attention with Causal, Sliding-Window, and Softcap (`qs_llm_dense_gqa_attn_bf16`)
//    Q [B, HQ, SQ, D], strided K/V [B, HKV, SK, D] -> O [B, HQ, SQ, D], D <= 256.
//    Matches `qs_llm_paged_gqa_attn_bf16` online-softmax math exactly.
// ---------------------------------------------------------------------------
struct QsDenseAttnParams {
    uint B;
    uint HQ;
    uint HKV;
    uint SQ;
    uint SK;
    uint D;
    uint causal_offset;
    uint is_causal;
    uint window_size;
    float scale;
    float softcap;
    uint _pad;
    ulong k_sb;
    ulong k_sh;
    ulong k_ss;
    ulong v_sb;
    ulong v_sh;
    ulong v_ss;
};

kernel void qs_llm_dense_gqa_attn_bf16(
    const device bfloat16_t* Q       [[buffer(0)]],
    const device bfloat16_t* K       [[buffer(1)]],
    const device bfloat16_t* V       [[buffer(2)]],
    device bfloat16_t* O             [[buffer(3)]],
    constant QsDenseAttnParams& p    [[buffer(4)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]]) {
    const uint sq = tgid.x;
    const uint hq = tgid.y;
    const uint b = tgid.z;
    if (sq >= p.SQ || hq >= p.HQ || b >= p.B) return;

    const uint D = p.D;
    const uint n_elem = (D + 31u) >> 5;
    const uint gqa = p.HQ / p.HKV;
    const uint hkv = hq / gqa;

    const uint q_pos = p.causal_offset + sq;
    const uint max_k = (p.is_causal != 0u) ? min(p.SK, q_pos + 1u) : p.SK;
    const uint min_k = (p.window_size > 0u && max_k > p.window_size) ? (max_k - p.window_size) : 0u;

    const device bfloat16_t* q_ptr = Q + (((size_t(b) * p.HQ + hq) * p.SQ + sq) * D);
    device bfloat16_t* o_ptr = O + (((size_t(b) * p.HQ + hq) * p.SQ + sq) * D);
    const device bfloat16_t* k_base = K + size_t(b) * size_t(p.k_sb) + size_t(hkv) * size_t(p.k_sh);
    const device bfloat16_t* v_base = V + size_t(b) * size_t(p.v_sb) + size_t(hkv) * size_t(p.v_sh);

    float q_reg[8];
    float acc[8];
    for (uint i = 0; i < n_elem; ++i) {
        const uint d = i * 32u + lane;
        q_reg[i] = (d < D) ? float(q_ptr[d]) : 0.0f;
        acc[i] = 0.0f;
    }

    float m_max = 0.0f;
    float l_sum = 0.0f;
    bool first = true;

    for (uint k = min_k; k < max_k; ++k) {
        const device bfloat16_t* kp = k_base + size_t(k) * size_t(p.k_ss);
        const device bfloat16_t* vp = v_base + size_t(k) * size_t(p.v_ss);

        float dot = 0.0f;
        for (uint i = 0; i < n_elem; ++i) {
            const uint d = i * 32u + lane;
            const float kv = (d < D) ? float(kp[d]) : 0.0f;
            dot = metal::fma(q_reg[i], kv, dot);
        }
        dot = simd_sum(dot) * p.scale;
        if (p.softcap > 0.0f) {
            dot = p.softcap * metal::tanh(metal::clamp(dot / p.softcap, -15.0f, 15.0f));
        }

        const float m_new = first ? dot : metal::max(m_max, dot);
        const float alpha = first ? 0.0f : metal::exp(m_max - m_new);
        const float w_k = metal::exp(dot - m_new);
        l_sum = l_sum * alpha + w_k;
        for (uint i = 0; i < n_elem; ++i) {
            const uint d = i * 32u + lane;
            const float vv = (d < D) ? float(vp[d]) : 0.0f;
            acc[i] = metal::fma(w_k, vv, acc[i] * alpha);
        }
        m_max = m_new;
        first = false;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint i = 0; i < n_elem; ++i) {
        const uint d = i * 32u + lane;
        if (d < D) o_ptr[d] = bfloat16_t(acc[i] * inv_l);
    }
}
