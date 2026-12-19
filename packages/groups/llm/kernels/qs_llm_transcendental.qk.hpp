// SPDX-License-Identifier: Apache-2.0
// Portable C++14 qs.llm transcendental kernel group (fused_gate_up, moe_route_topk, rope_paged_kv, rope_positions).
// Declared `metal`-only in `packages/groups/llm/backends.tsv` until freestanding CUDA/HIP
// math libraries (libdevice/ocml) are linked and verified on physical hardware.
// Match `src/metal/qs_llm.metal`'s `MTLMathModeSafe` default FP contraction while keeping
// strict division and transcendentals (`QS_REQUIRE_PRECISE`).
#define QS_FP_CONTRACT_ON 1
#include "qs_kernel.h"

// ---------------------------------------------------------------------------
// ABI Parameter Structs (mirrored by `packages/groups/llm/root.zig` with zero defaults)
// ---------------------------------------------------------------------------

struct QsGateUpParams {
    qs_u32 M;
    qs_u32 I;
    qs_u32 mode; // 0 = SwiGLU, 1 = GeGLU (tanh approx)
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsGateUpParams) == 16, "QsGateUpParams size mismatch");
QS_STATIC_ASSERT(QS_OFFSETOF(QsGateUpParams, M) == 0, "QsGateUpParams.M offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsGateUpParams, I) == 4, "QsGateUpParams.I offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsGateUpParams, mode) == 8, "QsGateUpParams.mode offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsGateUpParams, _pad) == 12, "QsGateUpParams._pad offset");

struct QsMoeRouteParams {
    qs_u32 M;
    qs_u32 E;
    qs_u32 K;
    qs_u32 use_sigmoid; // 0 = softmax, 1 = sigmoid
    qs_u32 has_bias;
    qs_u32 renorm;
    float route_scale;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsMoeRouteParams) == 32, "QsMoeRouteParams size mismatch");
QS_STATIC_ASSERT(QS_OFFSETOF(QsMoeRouteParams, M) == 0, "QsMoeRouteParams.M offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsMoeRouteParams, E) == 4, "QsMoeRouteParams.E offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsMoeRouteParams, K) == 8, "QsMoeRouteParams.K offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsMoeRouteParams, use_sigmoid) == 12, "QsMoeRouteParams.use_sigmoid offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsMoeRouteParams, has_bias) == 16, "QsMoeRouteParams.has_bias offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsMoeRouteParams, renorm) == 20, "QsMoeRouteParams.renorm offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsMoeRouteParams, route_scale) == 24, "QsMoeRouteParams.route_scale offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsMoeRouteParams, _pad) == 28, "QsMoeRouteParams._pad offset");

struct QsRopeKvParams {
    qs_u32 M;
    qs_u32 HQ;
    qs_u32 HKV;
    qs_u32 D;
    qs_u32 rope_dims;
    qs_u32 traditional;
    qs_u32 has_qk_norm;
    qs_u32 total_slots;
    float eps;
    float log_theta;
    float pos_scale;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsRopeKvParams) == 48, "QsRopeKvParams size mismatch");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRopeKvParams, M) == 0, "QsRopeKvParams.M offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRopeKvParams, HQ) == 4, "QsRopeKvParams.HQ offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRopeKvParams, HKV) == 8, "QsRopeKvParams.HKV offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRopeKvParams, D) == 12, "QsRopeKvParams.D offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRopeKvParams, rope_dims) == 16, "QsRopeKvParams.rope_dims offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRopeKvParams, traditional) == 20, "QsRopeKvParams.traditional offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRopeKvParams, has_qk_norm) == 24, "QsRopeKvParams.has_qk_norm offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRopeKvParams, total_slots) == 28, "QsRopeKvParams.total_slots offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRopeKvParams, eps) == 32, "QsRopeKvParams.eps offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRopeKvParams, log_theta) == 36, "QsRopeKvParams.log_theta offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRopeKvParams, pos_scale) == 40, "QsRopeKvParams.pos_scale offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRopeKvParams, _pad) == 44, "QsRopeKvParams._pad offset");

struct QsRopePositionsParams {
    qs_u32 B;
    qs_u32 H;
    qs_u32 S;
    qs_u32 D;
    qs_u32 dims;
    qs_u32 traditional;
    float scale;
    float inv_freq_scale;
    qs_u64 x_sb;
    qs_u64 x_sh;
    qs_u64 x_ss;
    qs_u64 o_sb;
    qs_u64 o_sh;
    qs_u64 o_ss;
    qs_u64 pos_sb;
};
QS_STATIC_ASSERT(sizeof(QsRopePositionsParams) == 88, "QsRopePositionsParams size mismatch");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRopePositionsParams, B) == 0, "QsRopePositionsParams.B offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRopePositionsParams, H) == 4, "QsRopePositionsParams.H offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRopePositionsParams, S) == 8, "QsRopePositionsParams.S offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRopePositionsParams, D) == 12, "QsRopePositionsParams.D offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRopePositionsParams, dims) == 16, "QsRopePositionsParams.dims offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRopePositionsParams, traditional) == 20, "QsRopePositionsParams.traditional offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRopePositionsParams, scale) == 24, "QsRopePositionsParams.scale offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRopePositionsParams, inv_freq_scale) == 28, "QsRopePositionsParams.inv_freq_scale offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRopePositionsParams, x_sb) == 32, "QsRopePositionsParams.x_sb offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRopePositionsParams, x_sh) == 40, "QsRopePositionsParams.x_sh offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRopePositionsParams, x_ss) == 48, "QsRopePositionsParams.x_ss offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRopePositionsParams, o_sb) == 56, "QsRopePositionsParams.o_sb offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRopePositionsParams, o_sh) == 64, "QsRopePositionsParams.o_sh offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRopePositionsParams, o_ss) == 72, "QsRopePositionsParams.o_ss offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRopePositionsParams, pos_sb) == 80, "QsRopePositionsParams.pos_sb offset");

QS_FUNC QS_FORCEINLINE float qs_safe_sigmoid(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + qs_exp_f32(-x));
    const float ex = qs_exp_f32(x);
    return ex / (1.0f + ex);
}

// ---------------------------------------------------------------------------
// 1. Fused Gate+Up SwiGLU / GeGLU (`qs_llm_fused_gate_up_bf16`)
//    Input: gate_up [M, 2 * I] (split layout [gate | up]); Output: out [M, I].
// ---------------------------------------------------------------------------

QS_KERNEL qs_llm_fused_gate_up_bf16(
    QS_BUF_IN(qs_native_bf16, gate_up, 0),
    QS_BUF_OUT(qs_native_bf16, out, 1),
    QS_PARAM(QsGateUpParams, p, 2)
    QS_METAL_GRID2_ATTRS) {
    const qs_u32 col = QS_GRID2_X();
    const qs_u32 m = QS_GRID2_Y();
    if (m >= p.M || col >= p.I) return;
    const qs_u64 in_row = (qs_u64)m * ((qs_u64)p.I * 2ull);
    const float g = qs_nbf16_to_f32(gate_up[in_row + col]);
    const float u = qs_nbf16_to_f32(gate_up[in_row + p.I + col]);
    float act = 0.0f;
    if (p.mode == 0u) {
        const float silu = (g < -80.0f) ? 0.0f : (g * qs_safe_sigmoid(g));
        act = silu * u;
    } else {
        const float gc = qs_clamp_f32(g, -20.0f, 20.0f);
        const float c = qs_clamp_f32(0.7978845608f * (gc + 0.044715f * gc * gc * gc), -15.0f, 15.0f);
        act = 0.5f * g * (1.0f + qs_tanh_f32(c)) * u;
    }
    out[(qs_u64)m * (qs_u64)p.I + col] = qs_f32_to_nbf16(act);
}

// ---------------------------------------------------------------------------
// 2. Deterministic MoE Top-K Router (`qs_llm_moe_route_topk_bf16`, `_out_bf16`)
//    1 TG (32 threads) per token row; parallel simdgroup register Top-K with
//    strict lowest-index tie breaking.
// ---------------------------------------------------------------------------

QS_KERNEL qs_llm_moe_route_topk_bf16(
    QS_BUF_IN(qs_native_bf16, logits, 0),
    QS_BUF_IN(float, bias, 1),
    QS_BUF_OUT(qs_i32, out_ids, 2),
    QS_BUF_OUT(float, out_weights, 3),
    QS_PARAM(QsMoeRouteParams, p, 4)
    QS_METAL_TG1_LANE_ATTRS) {
    const qs_u32 tgid = QS_TG1_IDX();
    const qs_u32 lane = QS_HW_SUBGROUP_LANE();
    if (tgid >= p.M) return;
    const qs_u32 E = p.E;
    QS_GLOBAL_CONST_PTR(qs_native_bf16) row = logits + (qs_u64)tgid * (qs_u64)E;

    QS_SHARED(float, probs, 512);
    QS_SHARED(qs_i32, sel_ids, 16);

    float mine[16];
    const qs_u32 epl = (E + 31u) >> 5;

    if (p.use_sigmoid != 0u) {
        for (qs_u32 i = 0u; i < epl; ++i) {
            const qs_u32 e = lane + (i << 5);
            if (e < E) {
                const float pr = qs_safe_sigmoid(qs_nbf16_to_f32(row[e]));
                probs[e] = pr;
                mine[i] = (p.has_bias != 0u) ? (pr + bias[e]) : pr;
            } else {
                mine[i] = -3.402823466e+38f;
            }
        }
    } else {
        // Numerically stable deterministic softmax.
        float local_max = (lane < E) ? qs_nbf16_to_f32(row[lane]) : qs_nbf16_to_f32(row[0]);
        for (qs_u32 e = lane; e < E; e += 32u) {
            local_max = qs_max_f32(local_max, qs_nbf16_to_f32(row[e]));
        }
        const float max_v = qs_simd_max_fast(local_max);
        float local_sum = 0.0f;
        for (qs_u32 e = lane; e < E; e += 32u) {
            const float ex = qs_exp_f32(qs_nbf16_to_f32(row[e]) - max_v);
            probs[e] = ex;
            local_sum += ex;
        }
        const float inv_sum = 1.0f / qs_simd_sum_fast(local_sum);
        for (qs_u32 i = 0u; i < epl; ++i) {
            const qs_u32 e = lane + (i << 5);
            if (e < E) {
                const float pr = probs[e] * inv_sum;
                probs[e] = pr;
                mine[i] = (p.has_bias != 0u) ? (pr + bias[e]) : pr;
            } else {
                mine[i] = -3.402823466e+38f;
            }
        }
    }
    QS_SIMD_BARRIER_TG();

    // Parallel simdgroup register Top-K (32 lanes in parallel, strict lowest-index tie break).
    qs_u16 used_mask = 0u;
    for (qs_u32 k = 0u; k < p.K; ++k) {
        float best = -3.402823466e+38f;
        qs_u32 bslot = 0xffffffffu;
        bool have = false;
        for (qs_u32 i = 0u; i < epl; ++i) {
            const qs_u32 e = lane + (i << 5);
            if (e < E && ((used_mask & (qs_u16)(1u << i)) == 0u)) {
                if (!have || mine[i] > best) {
                    have = true;
                    best = mine[i];
                    bslot = i;
                }
            }
        }
        const float gmax = qs_simd_max_fast(have ? best : -3.402823466e+38f);
        const qs_u32 cand = (have && best == gmax) ? (lane + (bslot << 5)) : 0xffffffffu;
        const qs_u32 gidx = qs_min_u32(qs_simd_min_u32_fast(cand), E - 1u);
        if ((gidx & 31u) == lane) {
            used_mask |= (qs_u16)(1u << (gidx >> 5));
        }
        if (lane == 0u) {
            sel_ids[k] = (qs_i32)gidx;
        }
    }
    QS_SIMD_BARRIER_TG();

    float w = 0.0f;
    qs_i32 my_id = 0;
    if (lane < p.K) {
        my_id = sel_ids[lane];
        w = probs[(qs_u32)my_id];
    }
    float w_sum = 0.0f;
    for (qs_u32 k = 0u; k < p.K; ++k) {
        w_sum += QS_SHFL_IDX_F32(w, k);
    }
    if (lane < p.K) {
        const float scale = (p.renorm != 0u && w_sum > 0.0f) ? (p.route_scale / w_sum) : p.route_scale;
        out_ids[(qs_u64)tgid * (qs_u64)p.K + (qs_u64)lane] = my_id;
        out_weights[(qs_u64)tgid * (qs_u64)p.K + (qs_u64)lane] = w * scale;
    }
}

// 0-ULP MLX-matched BF16-output Softmax Top-K Router (parallel simdgroup register Top-K).
QS_KERNEL qs_llm_moe_route_topk_bf16_out_bf16(
    QS_BUF_IN(qs_native_bf16, logits, 0),
    QS_BUF_IN(float, bias, 1),
    QS_BUF_OUT(qs_i32, out_ids, 2),
    QS_BUF_OUT(qs_native_bf16, out_weights, 3),
    QS_PARAM(QsMoeRouteParams, p, 4)
    QS_METAL_TG1_LANE_ATTRS) {
    const qs_u32 tgid = QS_TG1_IDX();
    const qs_u32 lane = QS_HW_SUBGROUP_LANE();
    if (tgid >= p.M) return;
    const qs_u32 E = p.E;
    QS_GLOBAL_CONST_PTR(qs_native_bf16) row = logits + (qs_u64)tgid * (qs_u64)E;

    QS_SHARED(float, rk, 512);
    QS_SHARED(qs_i32, sel_ids, 16);

    float mine[16];
    const qs_u32 epl = (E + 31u) >> 5;
    for (qs_u32 i = 0u; i < epl; ++i) {
        const qs_u32 e = lane + (i << 5);
        if (e < E) {
            const float v = qs_nbf16_to_f32(row[e]);
            rk[e] = v;
            mine[i] = (p.has_bias != 0u) ? (v + bias[e]) : v;
        } else {
            mine[i] = -3.402823466e+38f;
        }
    }
    QS_SIMD_BARRIER_TG();

    // Exact 4-wide virtual-thread softmax reduction tree matching MLX `softmax_single_row`.
    const qs_u32 vt_tot = (E + 3u) >> 2;
    const qs_u32 simds = (vt_tot + 31u) >> 5;
    float lane_max = -3.402823466e+38f;
    for (qs_u32 g = 0u; g < simds; ++g) {
        const qs_u32 vt = (g << 5) + lane;
        float m = -3.402823466e+38f;
        for (qs_u32 j = 0u; j < 4u; ++j) {
            const qs_u32 e = (vt << 2) + j;
            if (e < E) m = qs_max_f32(m, rk[e]);
        }
        const float mg = qs_simd_max_fast(m);
        if (lane == g) lane_max = mg;
    }
    const float smax = qs_simd_max_fast(lane_max);

    float lane_sum = 0.0f;
    for (qs_u32 g = 0u; g < simds; ++g) {
        const qs_u32 vt = (g << 5) + lane;
        float acc = 0.0f;
        for (qs_u32 j = 0u; j < 4u; ++j) {
            const qs_u32 e = (vt << 2) + j;
            acc += (e < E) ? qs_fast_exp_f32(rk[e] - smax) : 0.0f;
        }
        const float pg = qs_simd_sum_fast(acc);
        if (lane == g) lane_sum = pg;
    }
    const float snorm = 1.0f / qs_simd_sum_fast(lane_sum);

    // Parallel simdgroup register Top-K selection (32 lanes, strict lowest-index tie break).
    qs_u16 used_mask = 0u;
    for (qs_u32 k = 0u; k < p.K; ++k) {
        float best = -3.402823466e+38f;
        qs_u32 bslot = 0xffffffffu;
        bool have = false;
        for (qs_u32 i = 0u; i < epl; ++i) {
            const qs_u32 e = lane + (i << 5);
            if (e < E && ((used_mask & (qs_u16)(1u << i)) == 0u)) {
                if (!have || mine[i] > best) {
                    have = true;
                    best = mine[i];
                    bslot = i;
                }
            }
        }
        const float gmax = qs_simd_max_fast(have ? best : -3.402823466e+38f);
        const qs_u32 cand = (have && best == gmax) ? (lane + (bslot << 5)) : 0xffffffffu;
        const qs_u32 gidx = qs_min_u32(qs_simd_min_u32_fast(cand), E - 1u);
        if ((gidx & 31u) == lane) {
            used_mask |= (qs_u16)(1u << (gidx >> 5));
        }
        if (lane == 0u) {
            sel_ids[k] = (qs_i32)gidx;
        }
    }
    QS_SIMD_BARRIER_TG();

    float w = 0.0f;
    qs_i32 my_id = 0;
    if (lane < p.K) {
        my_id = sel_ids[lane];
        w = qs_nbf16_to_f32(qs_f32_to_nbf16(qs_fast_exp_f32(rk[(qs_u32)my_id] - smax) * snorm));
    }
    float tot = 0.0f;
    for (qs_u32 k = 0u; k < p.K; ++k) {
        tot = qs_nbf16_to_f32(qs_f32_to_nbf16(QS_SHFL_IDX_F32(w, k) + tot));
    }
    if (lane < p.K) {
        const float out_w = (p.renorm != 0u && tot > 0.0f) ? (w / qs_nbf16_to_f32(qs_f32_to_nbf16(tot))) * p.route_scale : (w * p.route_scale);
        out_ids[(qs_u64)tgid * (qs_u64)p.K + (qs_u64)lane] = my_id;
        out_weights[(qs_u64)tgid * (qs_u64)p.K + (qs_u64)lane] = qs_f32_to_nbf16(out_w);
    }
}

// ---------------------------------------------------------------------------
// 3. Fused QK-RMSNorm + RoPE + In-Place Paged KV Append (`qs_llm_rope_paged_kv_bf16`)
//    Grid: (HQ + HKV, M, 1) threadgroups of (32, 1, 1) (1 simdgroup per head per token).
// ---------------------------------------------------------------------------

QS_KERNEL qs_llm_rope_paged_kv_bf16(
    QS_BUF_IN(qs_native_bf16, qkv, 0),
    QS_BUF_IN(qs_native_bf16, q_norm_w, 1),
    QS_BUF_IN(qs_native_bf16, k_norm_w, 2),
    QS_BUF_IN(qs_i32, positions, 3),
    QS_BUF_IN(qs_i32, slot_mapping, 4),
    QS_BUF_OUT(qs_native_bf16, q_out, 5),
    QS_BUF_OUT(qs_native_bf16, k_cache, 6),
    QS_BUF_OUT(qs_native_bf16, v_cache, 7),
    QS_PARAM(QsRopeKvParams, p, 8)
    QS_METAL_TG2_LANE_ATTRS) {
    const qs_u32 head_idx = QS_TG2_X();
    const qs_u32 m = QS_TG2_Y();
    const qs_u32 lane = QS_HW_SUBGROUP_LANE();
    const qs_u32 total_qk_heads = p.HQ + p.HKV;
    if (m >= p.M || head_idx >= total_qk_heads) return;

    const qs_u32 D = p.D;
    const qs_u32 row_stride = (p.HQ + 2u * p.HKV) * D;
    QS_GLOBAL_CONST_PTR(qs_native_bf16) row = qkv + (qs_u64)m * (qs_u64)row_stride;
    const float pos = (float)positions[m] * p.pos_scale;
    const qs_u32 half_rot = p.rope_dims >> 1;

    const bool is_q = head_idx < p.HQ;
    const qs_u32 hkv = is_q ? 0u : (head_idx - p.HQ);
    const qs_i32 slot = slot_mapping[m];

    // If K head and slot is negative or out-of-range, skip writing KV cache.
    if (!is_q && (slot < 0 || (qs_u32)slot >= p.total_slots)) return;

    QS_GLOBAL_CONST_PTR(qs_native_bf16) src = is_q
        ? (row + (qs_u64)head_idx * (qs_u64)D)
        : (row + (qs_u64)(p.HQ + hkv) * (qs_u64)D);

    // Load up to 256 dims into threadgroup memory for clean norm + paired RoPE.
    QS_SHARED(float, buf, 256);
    float sum_sq = 0.0f;
    for (qs_u32 d = lane; d < D; d += 32u) {
        const float v = qs_nbf16_to_f32(src[d]);
        buf[d] = v;
        sum_sq = qs_fma(v, v, sum_sq);
    }
    if (p.has_qk_norm != 0u) {
        const float total_sq = qs_simd_sum_fast(sum_sq);
        const float inv_rms = qs_rsqrt_f32(total_sq / (float)D + p.eps);
        QS_GLOBAL_CONST_PTR(qs_native_bf16) nw = is_q ? q_norm_w : k_norm_w;
        for (qs_u32 d = lane; d < D; d += 32u) {
            buf[d] = buf[d] * inv_rms * qs_nbf16_to_f32(nw[d]);
        }
    }
    QS_SIMD_BARRIER_TG();

    QS_GLOBAL_PTR(qs_native_bf16) dst = is_q
        ? (q_out + ((qs_u64)m * p.HQ + head_idx) * D)
        : (k_cache + ((qs_u64)slot * p.HKV + hkv) * D);

    // Apply RoPE to rotary pairs.
    for (qs_u32 i = lane; i < half_rot; i += 32u) {
        const float freq = qs_exp_f32(-p.log_theta * ((float)(2u * i) / (float)p.rope_dims));
        const float angle = pos * freq;
        const float c = qs_cos_f32(angle);
        const float s = qs_sin_f32(angle);
        const qs_u32 d0 = (p.traditional != 0u) ? (2u * i) : i;
        const qs_u32 d1 = (p.traditional != 0u) ? (2u * i + 1u) : (i + half_rot);
        const float x0 = buf[d0];
        const float x1 = buf[d1];
        dst[d0] = qs_f32_to_nbf16(x0 * c - x1 * s);
        dst[d1] = qs_f32_to_nbf16(x0 * s + x1 * c);
    }
    // Copy pass-through non-rotary dimensions (for partial RoPE).
    for (qs_u32 d = p.rope_dims + lane; d < D; d += 32u) {
        dst[d] = qs_f32_to_nbf16(buf[d]);
    }

    // For KV heads, also copy V straight into v_cache[slot, hkv, :].
    if (!is_q) {
        QS_GLOBAL_CONST_PTR(qs_native_bf16) v_src = row + (qs_u64)(p.HQ + p.HKV + hkv) * D;
        QS_GLOBAL_PTR(qs_native_bf16) v_dst = v_cache + ((qs_u64)slot * p.HKV + hkv) * D;
        for (qs_u32 d = lane; d < D; d += 32u) {
            v_dst[d] = v_src[d];
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Per-Token Position RoPE (`qs_llm_rope_positions_bf16`, `_f32`)
//    Applies RoPE with explicit per-token `positions [B, S]` (or `[S]` when `pos_sb == 0`).
// ---------------------------------------------------------------------------

QS_KERNEL qs_llm_rope_positions_bf16(
    QS_BUF_IN(qs_native_bf16, x, 0),
    QS_BUF_IN(qs_i32, positions, 1),
    QS_BUF_OUT(qs_native_bf16, out, 2),
    QS_PARAM(QsRopePositionsParams, p, 3)
    QS_METAL_GRID3_ATTRS) {
    const qs_u32 d_idx = QS_GRID3_X();
    const qs_u32 s = QS_GRID3_Y();
    const qs_u32 bh = QS_GRID3_Z();
    const qs_u32 total_bh = p.B * p.H;
    if (s >= p.S || bh >= total_bh) return;
    const qs_u32 half_d = p.dims >> 1;
    const qs_u32 total_work = half_d + (p.D - p.dims);
    if (d_idx >= total_work) return;

    const qs_u32 b = bh / p.H;
    const qs_u32 h = bh - b * p.H;
    QS_GLOBAL_CONST_PTR(qs_native_bf16) src = x + ((qs_u64)b * p.x_sb + (qs_u64)h * p.x_sh + (qs_u64)s * p.x_ss);
    QS_GLOBAL_PTR(qs_native_bf16) dst = out + ((qs_u64)b * p.o_sb + (qs_u64)h * p.o_sh + (qs_u64)s * p.o_ss);

    if (d_idx < half_d) {
        const float pos = (float)positions[(qs_u64)b * p.pos_sb + (qs_u64)s] * p.scale;
        const float th = pos * qs_exp2_f32((float)d_idx * p.inv_freq_scale);
        const float c = qs_cos_f32(th);
        const float sn = qs_sin_f32(th);
        const qs_u32 d0 = (p.traditional != 0u) ? (2u * d_idx) : d_idx;
        const qs_u32 d1 = (p.traditional != 0u) ? (2u * d_idx + 1u) : (d_idx + half_d);
        const float x0 = qs_nbf16_to_f32(src[d0]);
        const float x1 = qs_nbf16_to_f32(src[d1]);
        dst[d0] = qs_f32_to_nbf16(x0 * c - x1 * sn);
        dst[d1] = qs_f32_to_nbf16(x0 * sn + x1 * c);
    } else {
        const qs_u32 d = p.dims + (d_idx - half_d);
        dst[d] = src[d];
    }
}

QS_KERNEL qs_llm_rope_positions_f32(
    QS_BUF_IN(float, x, 0),
    QS_BUF_IN(qs_i32, positions, 1),
    QS_BUF_OUT(float, out, 2),
    QS_PARAM(QsRopePositionsParams, p, 3)
    QS_METAL_GRID3_ATTRS) {
    const qs_u32 d_idx = QS_GRID3_X();
    const qs_u32 s = QS_GRID3_Y();
    const qs_u32 bh = QS_GRID3_Z();
    const qs_u32 total_bh = p.B * p.H;
    if (s >= p.S || bh >= total_bh) return;
    const qs_u32 half_d = p.dims >> 1;
    const qs_u32 total_work = half_d + (p.D - p.dims);
    if (d_idx >= total_work) return;

    const qs_u32 b = bh / p.H;
    const qs_u32 h = bh - b * p.H;
    QS_GLOBAL_CONST_PTR(float) src = x + ((qs_u64)b * p.x_sb + (qs_u64)h * p.x_sh + (qs_u64)s * p.x_ss);
    QS_GLOBAL_PTR(float) dst = out + ((qs_u64)b * p.o_sb + (qs_u64)h * p.o_sh + (qs_u64)s * p.o_ss);

    if (d_idx < half_d) {
        const float pos = (float)positions[(qs_u64)b * p.pos_sb + (qs_u64)s] * p.scale;
        const float th = pos * qs_exp2_f32((float)d_idx * p.inv_freq_scale);
        const float c = qs_cos_f32(th);
        const float sn = qs_sin_f32(th);
        const qs_u32 d0 = (p.traditional != 0u) ? (2u * d_idx) : d_idx;
        const qs_u32 d1 = (p.traditional != 0u) ? (2u * d_idx + 1u) : (d_idx + half_d);
        const float x0 = src[d0];
        const float x1 = src[d1];
        dst[d0] = x0 * c - x1 * sn;
        dst[d1] = x0 * sn + x1 * c;
    } else {
        const qs_u32 d = p.dims + (d_idx - half_d);
        dst[d] = src[d];
    }
}
