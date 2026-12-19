// SPDX-License-Identifier: Apache-2.0
// Portable C++14 qs.llm kernel group (greedy_argmax, gdn_step, combine, rmsnorm_residual).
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

    bool have = false;
    float best_v = 0.0f;
    qs_u32 best_i = 0u;
    for (qs_u32 v = tid; v < p.V; v += 256u) {
        const float fv = qs_nbf16_to_f32(row[v]);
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
    QS_METAL_TG1_TID_ATTRS) {
    const qs_u32 tgid = QS_TG1_IDX();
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
    const qs_u32 lane = QS_HW_SUBGROUP_LANE();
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
    float sum = 0.0f;
    for (qs_u32 i = 0u; i < dims[1]; ++i) {
        const qs_u64 route = (qs_u64)QS_GRID2_Y() * dims[1] + i;
        sum = qs_fma(qs_nbf16_to_f32(x[route * dims[2] + QS_GRID2_X()]), weights[route], sum);
    }
    out[(qs_u64)QS_GRID2_Y() * dims[2] + QS_GRID2_X()] = qs_f32_to_nbf16(sum);
}

// ---------------------------------------------------------------------------
// 4. Fused Add-Residual + RMSNorm (`qs_llm_rmsnorm_residual_bf16`)
//    Computes: x_out = x + residual; normed = rms_norm(x_out, weight, eps)
//    In-place safe when x_out == x. 1 TG (256 threads) per row m.
//    Uses the exact `vec8` predicate and per-H reduction tree on Metal so
//    fused output is 0-ULP bit-identical to unfused `add` + `rmsNorm`.
// ---------------------------------------------------------------------------

#if defined(__METAL_VERSION__)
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
#endif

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
    const qs_u32 lane = QS_HW_SUBGROUP_LANE();
    const qs_u32 sgi = QS_HW_SUBGROUP_ID();
    if (tgid >= p.M) return;
    const qs_u64 row_off = (qs_u64)tgid * (qs_u64)p.H;
    QS_GLOBAL_CONST_PTR(qs_native_bf16) xr = x + row_off;
    QS_GLOBAL_CONST_PTR(qs_native_bf16) rr = residual + row_off;
    QS_GLOBAL_PTR(qs_native_bf16) xo = x_out + row_off;
    QS_GLOBAL_PTR(qs_native_bf16) no = normed + row_off;

    QS_SHARED(float, sg_sums, 8);
#if defined(__METAL_VERSION__)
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
#endif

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
