// SPDX-License-Identifier: Apache-2.0
// Portable C++14 qs.llm transcendental kernel group (fused_gate_up, moe_route_topk, rope_paged_kv, rope_positions, gqa_attn).
// Declared `metal`-only in `packages/groups/llm/backends.tsv` until freestanding CUDA/HIP
// math libraries (libdevice/ocml) are linked and verified on physical hardware.
// Compiled under `KernelBundle.math_mode = .mlx_safe` (AOT manifest `mlx_safe`), which supplies
// `MTLMathModeSafe` + `-DQS_REQUIRE_PRECISE=1 -DQS_FP_CONTRACT_ON=1` without source defines.
#include "qs_kernel.h"
#include "qs_rope_math.h"

// Single kernel-side mirror of `quickgroup_llm.MAX_HEAD_DIM` (pinned by `src/abi_facts_tests.zig`).
#define QS_LLM_MAX_HEAD_DIM 256u
QS_STATIC_ASSERT((QS_LLM_MAX_HEAD_DIM % 32u) == 0u, "QS_LLM_MAX_HEAD_DIM must be a multiple of 32");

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
    float inv_freq_scale;
    float pos_scale;
    float inv_freq_scale_lo;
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
QS_STATIC_ASSERT(QS_OFFSETOF(QsRopeKvParams, inv_freq_scale) == 36, "QsRopeKvParams.inv_freq_scale offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRopeKvParams, pos_scale) == 40, "QsRopeKvParams.pos_scale offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRopeKvParams, inv_freq_scale_lo) == 44, "QsRopeKvParams.inv_freq_scale_lo offset");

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
    float inv_freq_scale_lo;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsRopePositionsParams) == 96, "QsRopePositionsParams size mismatch");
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
QS_STATIC_ASSERT(QS_OFFSETOF(QsRopePositionsParams, inv_freq_scale_lo) == 88, "QsRopePositionsParams.inv_freq_scale_lo offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRopePositionsParams, _pad) == 92, "QsRopePositionsParams._pad offset");

struct QsPagedAttnParams {
    qs_u32 B;
    qs_u32 SQ;
    qs_u32 HQ;
    qs_u32 HKV;
    qs_u32 D;
    qs_u32 page_size;
    qs_u32 max_pages;
    qs_u32 is_causal;
    qs_u32 window_size;
    float scale;
    float softcap;
    qs_u32 num_pages;
};
QS_STATIC_ASSERT(sizeof(QsPagedAttnParams) == 48, "QsPagedAttnParams size mismatch");
QS_STATIC_ASSERT(QS_OFFSETOF(QsPagedAttnParams, B) == 0, "QsPagedAttnParams.B offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsPagedAttnParams, SQ) == 4, "QsPagedAttnParams.SQ offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsPagedAttnParams, HQ) == 8, "QsPagedAttnParams.HQ offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsPagedAttnParams, HKV) == 12, "QsPagedAttnParams.HKV offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsPagedAttnParams, D) == 16, "QsPagedAttnParams.D offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsPagedAttnParams, page_size) == 20, "QsPagedAttnParams.page_size offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsPagedAttnParams, max_pages) == 24, "QsPagedAttnParams.max_pages offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsPagedAttnParams, is_causal) == 28, "QsPagedAttnParams.is_causal offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsPagedAttnParams, window_size) == 32, "QsPagedAttnParams.window_size offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsPagedAttnParams, scale) == 36, "QsPagedAttnParams.scale offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsPagedAttnParams, softcap) == 40, "QsPagedAttnParams.softcap offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsPagedAttnParams, num_pages) == 44, "QsPagedAttnParams.num_pages offset");

struct QsDenseAttnParams {
    qs_u32 B;
    qs_u32 HQ;
    qs_u32 HKV;
    qs_u32 SQ;
    qs_u32 SK;
    qs_u32 D;
    qs_u32 causal_offset;
    qs_u32 is_causal;
    qs_u32 window_size;
    float scale;
    float softcap;
    qs_u32 _pad;
    qs_u64 k_sb;
    qs_u64 k_sh;
    qs_u64 k_ss;
    qs_u64 v_sb;
    qs_u64 v_sh;
    qs_u64 v_ss;
};
QS_STATIC_ASSERT(sizeof(QsDenseAttnParams) == 96, "QsDenseAttnParams size mismatch");
QS_STATIC_ASSERT(QS_OFFSETOF(QsDenseAttnParams, B) == 0, "QsDenseAttnParams.B offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsDenseAttnParams, HQ) == 4, "QsDenseAttnParams.HQ offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsDenseAttnParams, HKV) == 8, "QsDenseAttnParams.HKV offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsDenseAttnParams, SQ) == 12, "QsDenseAttnParams.SQ offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsDenseAttnParams, SK) == 16, "QsDenseAttnParams.SK offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsDenseAttnParams, D) == 20, "QsDenseAttnParams.D offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsDenseAttnParams, causal_offset) == 24, "QsDenseAttnParams.causal_offset offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsDenseAttnParams, is_causal) == 28, "QsDenseAttnParams.is_causal offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsDenseAttnParams, window_size) == 32, "QsDenseAttnParams.window_size offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsDenseAttnParams, scale) == 36, "QsDenseAttnParams.scale offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsDenseAttnParams, softcap) == 40, "QsDenseAttnParams.softcap offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsDenseAttnParams, _pad) == 44, "QsDenseAttnParams._pad offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsDenseAttnParams, k_sb) == 48, "QsDenseAttnParams.k_sb offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsDenseAttnParams, k_sh) == 56, "QsDenseAttnParams.k_sh offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsDenseAttnParams, k_ss) == 64, "QsDenseAttnParams.k_ss offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsDenseAttnParams, v_sb) == 72, "QsDenseAttnParams.v_sb offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsDenseAttnParams, v_sh) == 80, "QsDenseAttnParams.v_sh offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsDenseAttnParams, v_ss) == 88, "QsDenseAttnParams.v_ss offset");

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
    const qs_u32 lane = QS_HW_LANE_ID();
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
    const qs_u32 lane = QS_HW_LANE_ID();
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
    const qs_u32 lane = QS_HW_LANE_ID();
    const qs_u32 total_qk_heads = p.HQ + p.HKV;
    if (m >= p.M || head_idx >= total_qk_heads) return;

    const qs_u32 D = p.D;
    const qs_u32 row_stride = (p.HQ + 2u * p.HKV) * D;
    QS_GLOBAL_CONST_PTR(qs_native_bf16) row = qkv + (qs_u64)m * (qs_u64)row_stride;
    const qs_i32 pos_i = positions[m];
    const qs_u32 half_rot = p.rope_dims >> 1;

    const bool is_q = head_idx < p.HQ;
    const qs_u32 hkv = is_q ? 0u : (head_idx - p.HQ);
    const qs_i32 slot = slot_mapping[m];

    // If K head and slot is negative or out-of-range, skip writing KV cache.
    if (!is_q && (slot < 0 || (qs_u32)slot >= p.total_slots)) return;

    QS_GLOBAL_CONST_PTR(qs_native_bf16) src = is_q
        ? (row + (qs_u64)head_idx * (qs_u64)D)
        : (row + (qs_u64)(p.HQ + hkv) * (qs_u64)D);

    // Load up to QS_LLM_MAX_HEAD_DIM dims into threadgroup memory for clean norm + paired RoPE.
    QS_SHARED(float, buf, QS_LLM_MAX_HEAD_DIM);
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

    // Apply deterministic pure IEEE-754 double-float RoPE to rotary pairs.
    for (qs_u32 i = lane; i < half_rot; i += 32u) {
        const qs_u32 d0 = (p.traditional != 0u) ? (2u * i) : i;
        const qs_u32 d1 = (p.traditional != 0u) ? (2u * i + 1u) : (i + half_rot);
        const float x0 = buf[d0];
        const float x1 = buf[d1];
        const QsRopeDfPair r = qs_rope_df_rotate_pair(pos_i, p.pos_scale, p.inv_freq_scale, p.inv_freq_scale_lo, i, x0, x1);
        dst[d0] = qs_rope_df_to_nbf16(r.a);
        dst[d1] = qs_rope_df_to_nbf16(r.b);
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
        const qs_i32 pos_i = positions[(qs_u64)b * p.pos_sb + (qs_u64)s];
        const qs_u32 d0 = (p.traditional != 0u) ? (2u * d_idx) : d_idx;
        const qs_u32 d1 = (p.traditional != 0u) ? (2u * d_idx + 1u) : (d_idx + half_d);
        const float x0 = qs_nbf16_to_f32(src[d0]);
        const float x1 = qs_nbf16_to_f32(src[d1]);
        const QsRopeDfPair r = qs_rope_df_rotate_pair(pos_i, p.scale, p.inv_freq_scale, p.inv_freq_scale_lo, d_idx, x0, x1);
        dst[d0] = qs_rope_df_to_nbf16(r.a);
        dst[d1] = qs_rope_df_to_nbf16(r.b);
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
        const qs_i32 pos_i = positions[(qs_u64)b * p.pos_sb + (qs_u64)s];
        const qs_u32 d0 = (p.traditional != 0u) ? (2u * d_idx) : d_idx;
        const qs_u32 d1 = (p.traditional != 0u) ? (2u * d_idx + 1u) : (d_idx + half_d);
        const float x0 = src[d0];
        const float x1 = src[d1];
        const QsRopeDfPair r = qs_rope_df_rotate_pair(pos_i, p.scale, p.inv_freq_scale, p.inv_freq_scale_lo, d_idx, x0, x1);
        dst[d0] = qs_rope_df_to_f32(r.a);
        dst[d1] = qs_rope_df_to_f32(r.b);
    } else {
        const qs_u32 d = p.dims + (d_idx - half_d);
        dst[d] = src[d];
    }
}

// ---------------------------------------------------------------------------
// 5. Deterministic Paged GQA FlashAttention (`qs_llm_paged_gqa_attn_bf16`)
//    1 simdgroup (32 threads) per (sq, hq, b). Supports causal, sliding window, and softcap.
// ---------------------------------------------------------------------------

QS_KERNEL qs_llm_paged_gqa_attn_bf16(
    QS_BUF_IN(qs_native_bf16, Q, 0),
    QS_BUF_IN(qs_native_bf16, k_cache, 1),
    QS_BUF_IN(qs_native_bf16, v_cache, 2),
    QS_BUF_IN(qs_i32, block_tables, 3),
    QS_BUF_IN(qs_i32, seq_lens, 4),
    QS_BUF_OUT(qs_native_bf16, O, 5),
    QS_PARAM(QsPagedAttnParams, p, 6)
    QS_METAL_TG3_LANE_ATTRS) {
    const qs_u32 sq = QS_TG3_X();
    const qs_u32 hq = QS_TG3_Y();
    const qs_u32 b = QS_TG3_Z();
    const qs_u32 lane = QS_HW_LANE_ID();
    if (sq >= p.SQ || hq >= p.HQ || b >= p.B) return;

    const qs_u32 D = p.D;
    QS_GLOBAL_PTR(qs_native_bf16) o_ptr = O + ((((qs_u64)b * p.SQ + sq) * p.HQ + hq) * D);
    const qs_u32 n_elem = (D + 31u) >> 5;
    const qs_i32 sl_raw = seq_lens[b];
    if (sl_raw <= 0) {
        for (qs_u32 i = 0u; i < n_elem; ++i) {
            const qs_u32 d = i * 32u + lane;
            if (d < D) o_ptr[d] = qs_f32_to_nbf16(0.0f);
        }
        return;
    }
    const qs_u32 seq_len = (qs_u32)sl_raw;
    const qs_u32 gqa = p.HQ / p.HKV;
    const qs_u32 hkv = hq / gqa;

    // For multi-token verify (SQ > 1), query sq sits at logical pos (seq_len - SQ + sq).
    const qs_u32 q_pos = (seq_len >= p.SQ) ? (seq_len - p.SQ + sq) : sq;
    const qs_u32 max_k = (p.is_causal != 0u) ? qs_min_u32(seq_len, q_pos + 1u) : seq_len;
    const qs_u32 min_k = (p.window_size > 0u && max_k > p.window_size) ? (max_k - p.window_size) : 0u;

    QS_GLOBAL_CONST_PTR(qs_native_bf16) q_ptr = Q + ((((qs_u64)b * p.SQ + sq) * p.HQ + hq) * D);
    QS_GLOBAL_CONST_PTR(qs_i32) bt = block_tables + (qs_u64)b * p.max_pages;

    float q_reg[QS_LLM_MAX_HEAD_DIM / 32u];
    float acc[QS_LLM_MAX_HEAD_DIM / 32u];
    for (qs_u32 i = 0u; i < n_elem; ++i) {
        const qs_u32 d = i * 32u + lane;
        q_reg[i] = (d < D) ? qs_nbf16_to_f32(q_ptr[d]) : 0.0f;
        acc[i] = 0.0f;
    }

    float m_max = 0.0f;
    float l_sum = 0.0f;
    bool first = true;

    for (qs_u32 k = min_k; k < max_k; ++k) {
        const qs_u32 page_idx = k / p.page_size;
        if (page_idx >= p.max_pages) break;
        const qs_u32 page_off = k - page_idx * p.page_size;
        const qs_i32 phys_page = bt[page_idx];
        if (phys_page < 0 || (qs_u32)phys_page >= p.num_pages) continue;
        const qs_u64 kv_slot = (qs_u64)phys_page * p.page_size + page_off;
        const qs_u64 kv_off = (kv_slot * p.HKV + hkv) * D;
        QS_GLOBAL_CONST_PTR(qs_native_bf16) kp = k_cache + kv_off;
        QS_GLOBAL_CONST_PTR(qs_native_bf16) vp = v_cache + kv_off;

        float dot = 0.0f;
        for (qs_u32 i = 0u; i < n_elem; ++i) {
            const qs_u32 d = i * 32u + lane;
            const float kv = (d < D) ? qs_nbf16_to_f32(kp[d]) : 0.0f;
            dot = qs_fma(q_reg[i], kv, dot);
        }
        dot = qs_simd_sum_fast(dot) * p.scale;
        if (p.softcap > 0.0f) {
            dot = p.softcap * qs_tanh_f32(qs_clamp_f32(dot / p.softcap, -15.0f, 15.0f));
        }

        const float m_new = first ? dot : qs_max_f32(m_max, dot);
        const float alpha = first ? 0.0f : qs_exp_f32(m_max - m_new);
        const float w_k = qs_exp_f32(dot - m_new);
        l_sum = l_sum * alpha + w_k;
        for (qs_u32 i = 0u; i < n_elem; ++i) {
            const qs_u32 d = i * 32u + lane;
            const float vv = (d < D) ? qs_nbf16_to_f32(vp[d]) : 0.0f;
            acc[i] = qs_fma(w_k, vv, acc[i] * alpha);
        }
        m_max = m_new;
        first = false;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (qs_u32 i = 0u; i < n_elem; ++i) {
        const qs_u32 d = i * 32u + lane;
        if (d < D) o_ptr[d] = qs_f32_to_nbf16(acc[i] * inv_l);
    }
}
// ---------------------------------------------------------------------------
// 6. Dense GQA Attention with Causal, Sliding-Window, and Softcap (`qs_llm_dense_gqa_attn_bf16`)
//    Q [B, HQ, SQ, D], strided K/V [B, HKV, SK, D] -> O [B, HQ, SQ, D], D <= QS_LLM_MAX_HEAD_DIM.
// ---------------------------------------------------------------------------

QS_KERNEL qs_llm_dense_gqa_attn_bf16(
    QS_BUF_IN(qs_native_bf16, Q, 0),
    QS_BUF_IN(qs_native_bf16, K, 1),
    QS_BUF_IN(qs_native_bf16, V, 2),
    QS_BUF_OUT(qs_native_bf16, O, 3),
    QS_PARAM(QsDenseAttnParams, p, 4)
    QS_METAL_TG3_LANE_ATTRS) {
    const qs_u32 sq = QS_TG3_X();
    const qs_u32 hq = QS_TG3_Y();
    const qs_u32 b = QS_TG3_Z();
    const qs_u32 lane = QS_HW_LANE_ID();
    if (sq >= p.SQ || hq >= p.HQ || b >= p.B) return;

    const qs_u32 D = p.D;
    const qs_u32 n_elem = (D + 31u) >> 5;
    const qs_u32 gqa = p.HQ / p.HKV;
    const qs_u32 hkv = hq / gqa;

    const qs_u32 q_pos = p.causal_offset + sq;
    const qs_u32 max_k = (p.is_causal != 0u) ? qs_min_u32(p.SK, q_pos + 1u) : p.SK;
    const qs_u32 min_k = (p.window_size > 0u && max_k > p.window_size) ? (max_k - p.window_size) : 0u;

    QS_GLOBAL_CONST_PTR(qs_native_bf16) q_ptr = Q + ((((qs_u64)b * p.HQ + hq) * p.SQ + sq) * D);
    QS_GLOBAL_PTR(qs_native_bf16) o_ptr = O + ((((qs_u64)b * p.HQ + hq) * p.SQ + sq) * D);
    QS_GLOBAL_CONST_PTR(qs_native_bf16) k_base = K + (qs_u64)b * p.k_sb + (qs_u64)hkv * p.k_sh;
    QS_GLOBAL_CONST_PTR(qs_native_bf16) v_base = V + (qs_u64)b * p.v_sb + (qs_u64)hkv * p.v_sh;

    float q_reg[QS_LLM_MAX_HEAD_DIM / 32u];
    float acc[QS_LLM_MAX_HEAD_DIM / 32u];
    for (qs_u32 i = 0u; i < n_elem; ++i) {
        const qs_u32 d = i * 32u + lane;
        q_reg[i] = (d < D) ? qs_nbf16_to_f32(q_ptr[d]) : 0.0f;
        acc[i] = 0.0f;
    }

    float m_max = 0.0f;
    float l_sum = 0.0f;
    bool first = true;

    for (qs_u32 k = min_k; k < max_k; ++k) {
        QS_GLOBAL_CONST_PTR(qs_native_bf16) kp = k_base + (qs_u64)k * p.k_ss;
        QS_GLOBAL_CONST_PTR(qs_native_bf16) vp = v_base + (qs_u64)k * p.v_ss;

        float dot = 0.0f;
        for (qs_u32 i = 0u; i < n_elem; ++i) {
            const qs_u32 d = i * 32u + lane;
            const float kv = (d < D) ? qs_nbf16_to_f32(kp[d]) : 0.0f;
            dot = qs_fma(q_reg[i], kv, dot);
        }
        dot = qs_simd_sum_fast(dot) * p.scale;
        if (p.softcap > 0.0f) {
            dot = p.softcap * qs_tanh_f32(qs_clamp_f32(dot / p.softcap, -15.0f, 15.0f));
        }

        const float m_new = first ? dot : qs_max_f32(m_max, dot);
        const float alpha = first ? 0.0f : qs_exp_f32(m_max - m_new);
        const float w_k = qs_exp_f32(dot - m_new);
        l_sum = l_sum * alpha + w_k;
        for (qs_u32 i = 0u; i < n_elem; ++i) {
            const qs_u32 d = i * 32u + lane;
            const float vv = (d < D) ? qs_nbf16_to_f32(vp[d]) : 0.0f;
            acc[i] = qs_fma(w_k, vv, acc[i] * alpha);
        }
        m_max = m_new;
        first = false;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (qs_u32 i = 0u; i < n_elem; ++i) {
        const qs_u32 d = i * 32u + lane;
        if (d < D) o_ptr[d] = qs_f32_to_nbf16(acc[i] * inv_l);
    }
}

// ---------------------------------------------------------------------------
// 7. Fused Add-Residual + RMSNorm (`qs_llm_rmsnorm_residual_bf16`, Metal-only)
//    Computes: x_out = x + residual; normed = rms_norm(x_out, weight, eps)
//    In-place safe when x_out == x. 1 TG (256 threads) per row m.
//    Uses the exact `vec8` predicate and per-H reduction tree on Metal so
//    fused output is 0-ULP bit-identical to unfused `add` + `rmsNorm`.
// ---------------------------------------------------------------------------

struct QsRmsResParams {
    qs_u32 M;
    qs_u32 H;
    float eps;
    qs_u32 has_weight;
};
QS_STATIC_ASSERT(sizeof(QsRmsResParams) == 16, "QsRmsResParams size mismatch");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRmsResParams, M) == 0, "QsRmsResParams.M offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRmsResParams, H) == 4, "QsRmsResParams.H offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRmsResParams, eps) == 8, "QsRmsResParams.eps offset");
QS_STATIC_ASSERT(QS_OFFSETOF(QsRmsResParams, has_weight) == 12, "QsRmsResParams.has_weight offset");

inline void qs_load_add_bf16x8(
    const device qs_native_bf16* xr,
    const device qs_native_bf16* rr,
    uint v,
    bool inputs_aligned16,
    thread float4& x0,
    thread float4& x1,
    thread uint4& sum_packed) {
    if (inputs_aligned16) {
        const uint4 au = reinterpret_cast<const device uint4*>(xr)[v];
        const uint4 bu = reinterpret_cast<const device uint4*>(rr)[v];
        const bfloat4 s0 = bfloat4(float4(as_type<vec<qs_native_bf16, 4>>(au.xy)) +
                                   float4(as_type<vec<qs_native_bf16, 4>>(bu.xy)));
        const bfloat4 s1 = bfloat4(float4(as_type<vec<qs_native_bf16, 4>>(au.zw)) +
                                   float4(as_type<vec<qs_native_bf16, 4>>(bu.zw)));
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
            s0[i] = qs_native_bf16(float(xr[base + i]) + float(rr[base + i]));
            s1[i] = qs_native_bf16(float(xr[base + 4u + i]) + float(rr[base + 4u + i]));
        }
        x0 = float4(s0);
        x1 = float4(s1);
        const uint2 lo = as_type<uint2>(s0);
        const uint2 hi = as_type<uint2>(s1);
        sum_packed = uint4(lo.x, lo.y, hi.x, hi.y);
    }
}

QS_KERNEL qs_llm_rmsnorm_residual_bf16(
    QS_BUF_IN(qs_native_bf16, x, 0),
    QS_BUF_IN(qs_native_bf16, residual, 1),
    QS_BUF_IN(qs_native_bf16, w, 2),
    QS_BUF_OUT(qs_native_bf16, x_out, 3),
    QS_BUF_OUT(qs_native_bf16, normed, 4),
    QS_PARAM(QsRmsResParams, p, 5)
    QS_METAL_TG1_TID_LANE_SG_ATTRS) {
    const qs_u32 tgid = QS_TG1_IDX();
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    const qs_u32 lane = QS_HW_LANE_ID();
    const qs_u32 sgi = QS_HW_WARP_ID();
    if (tgid >= p.M) return;
    const qs_u64 row_off = (qs_u64)tgid * (qs_u64)p.H;
    QS_GLOBAL_CONST_PTR(qs_native_bf16) xr = x + row_off;
    QS_GLOBAL_CONST_PTR(qs_native_bf16) rr = residual + row_off;
    QS_GLOBAL_PTR(qs_native_bf16) xo = x_out + row_off;
    QS_GLOBAL_PTR(qs_native_bf16) no = normed + row_off;

    QS_SHARED(float, sg_sums, 8);
    const bool vec8 = ((p.H & 7u) == 0u) &&
                      ((reinterpret_cast<ulong>(xo) & 15ul) == 0ul) &&
                      ((reinterpret_cast<ulong>(no) & 15ul) == 0ul) &&
                      (p.has_weight == 0u || ((reinterpret_cast<ulong>(w) & 15ul) == 0ul));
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
                sq = fma(x1, x1, sq);
                sum_sq = (sq.x + sq.y) + (sq.z + sq.w);
            }
            const float sg = qs_simd_sum_fast(sum_sq);
            if (lane == 0u) sg_sums[sgi] = sg;
            QS_BARRIER_TG();

            if (tid == 0u) {
                float total = 0.0f;
                for (uint s = 0u; s < 8u; ++s) total += sg_sums[s];
                sg_sums[0] = qs_rsqrt_f32(total / float(p.H) + p.eps);
            }
            QS_BARRIER_TG();
            const float inv_rms = sg_sums[0];

            if (tid < h_v8) {
                if (p.has_weight != 0u) {
                    const uint4 wu = wv[tid];
                    const float4 w0 = float4(as_type<vec<qs_native_bf16, 4>>(wu.xy));
                    const float4 w1 = float4(as_type<vec<qs_native_bf16, 4>>(wu.zw));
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
            sq_acc = fma(x0, x0, sq_acc);
            sq_acc = fma(x1, x1, sq_acc);
        }
        const float sum_sq = (sq_acc.x + sq_acc.y) + (sq_acc.z + sq_acc.w);
        const float sg = qs_simd_sum_fast(sum_sq);
        if (lane == 0u) sg_sums[sgi] = sg;
        QS_BARRIER_TG();

        if (tid == 0u) {
            float total = 0.0f;
            for (uint s = 0u; s < 8u; ++s) total += sg_sums[s];
            sg_sums[0] = qs_rsqrt_f32(total / float(p.H) + p.eps);
        }
        QS_BARRIER_TG();
        const float inv_rms = sg_sums[0];

        if (p.has_weight != 0u) {
            for (uint v = tid; v < h_v8; v += 256u) {
                const uint4 xu = xov[v];
                const uint4 wu = wv[v];
                const float4 x0 = float4(as_type<vec<qs_native_bf16, 4>>(xu.xy));
                const float4 x1 = float4(as_type<vec<qs_native_bf16, 4>>(xu.zw));
                const float4 w0 = float4(as_type<vec<qs_native_bf16, 4>>(wu.xy));
                const float4 w1 = float4(as_type<vec<qs_native_bf16, 4>>(wu.zw));
                const uint2 lo = as_type<uint2>(bfloat4(x0 * inv_rms * w0));
                const uint2 hi = as_type<uint2>(bfloat4(x1 * inv_rms * w1));
                nov[v] = uint4(lo.x, lo.y, hi.x, hi.y);
            }
        } else {
            for (uint v = tid; v < h_v8; v += 256u) {
                const uint4 xu = xov[v];
                const float4 x0 = float4(as_type<vec<qs_native_bf16, 4>>(xu.xy));
                const float4 x1 = float4(as_type<vec<qs_native_bf16, 4>>(xu.zw));
                const uint2 lo = as_type<uint2>(bfloat4(x0 * inv_rms));
                const uint2 hi = as_type<uint2>(bfloat4(x1 * inv_rms));
                nov[v] = uint4(lo.x, lo.y, hi.x, hi.y);
            }
        }
        return;
    }

    // Scalar fallback for unaligned outputs or non-multiple-of-8 H.
    float sum_sq = 0.0f;
    for (qs_u32 h = tid; h < p.H; h += 256u) {
        const float sum_v = qs_nbf16_to_f32(xr[h]) + qs_nbf16_to_f32(rr[h]);
        const qs_native_bf16 sum_bf = qs_f32_to_nbf16(sum_v);
        xo[h] = sum_bf;
        const float fv = qs_nbf16_to_f32(sum_bf);
        sum_sq = qs_fma(fv, fv, sum_sq);
    }
    const float sg = qs_simd_sum_fast(sum_sq);
    if (lane == 0u) sg_sums[sgi] = sg;
    QS_BARRIER_TG();

    if (tid == 0u) {
        float total = 0.0f;
        for (qs_u32 s = 0u; s < 8u; ++s) total += sg_sums[s];
        sg_sums[0] = qs_rsqrt_f32(total / (float)p.H + p.eps);
    }
    QS_BARRIER_TG();
    const float inv_rms = sg_sums[0];

    if (p.has_weight != 0u) {
        for (qs_u32 h = tid; h < p.H; h += 256u) {
            no[h] = qs_f32_to_nbf16(qs_nbf16_to_f32(xo[h]) * inv_rms * qs_nbf16_to_f32(w[h]));
        }
    } else {
        for (qs_u32 h = tid; h < p.H; h += 256u) {
            no[h] = qs_f32_to_nbf16(qs_nbf16_to_f32(xo[h]) * inv_rms);
        }
    }
}
