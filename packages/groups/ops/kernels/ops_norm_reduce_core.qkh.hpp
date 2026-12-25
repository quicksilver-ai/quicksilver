// SPDX-License-Identifier: Apache-2.0
// Copyright © 2023-2025 Apple Inc.
// From MLX v0.33.0 mlx/backend/metal/kernels/{rms_norm.metal,rope.metal,logsumexp.h} (MIT, see THIRD-PARTY-MLX.txt).
// Changes: OpsRmsNormMlxCore, OpsRopeMlxCore, and logsumexp reduction paths adapted for composable KGDAG Bindings/Params;
// remaining cores and hooks are Quicksilver-authored.
// Composable deterministic RMSNorm, RoPE, Axis-Reduce, and Axis-Softmax KGDAG cores and hooks for `quickgroup-ops`.
// Portable C++14 / Metal 3.2+ (`#if defined(__METAL_VERSION__)` guards device bodies so host C++14
// `QS_HOST_ABI_CHECK` verifies all bindings cleanly).
// QS_REQUIRES: qs_rope_math.h

#ifndef QS_OPS_NORM_REDUCE_CORE_QKH_HPP
#define QS_OPS_NORM_REDUCE_CORE_QKH_HPP

namespace qs_hooks {

// ── Typed input loaders (`.in` slot, `in_arity = 0`) ─────────────────────────

struct OpsNormBf16InputLoader {
#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_x_in);
    }
#endif
};

struct OpsNormF16InputLoader {
#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device half* ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device half*>(b.qs__op_x_in);
    }
#endif
};

struct OpsNormF32InputLoader {
#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* ptr(QS_CONST_REF(Bindings) b) {
        return b.qs__op_x_in;
    }
#endif
};

struct OpsReduceI32InputLoader {
#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int* ptr(QS_CONST_REF(Bindings) b) {
        return b.qs__op_x_in;
    }
#endif
};

// ── Typed output stores (`.store` slot, `in_arity = 1`) ──────────────────────

struct OpsNormBf16WeightedStore {
#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* w_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_w_in);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* out_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device bfloat*>(b.qs__op_y_out);
    }
#endif
};

struct OpsNormF16WeightedStore {
#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device half* w_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device half*>(b.qs__op_w_in);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device half* out_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device half*>(b.qs__op_y_out);
    }
#endif
};

struct OpsNormF32WeightedStore {
#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* w_ptr(QS_CONST_REF(Bindings) b) {
        return b.qs__op_w_in;
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device float* out_ptr(QS_CONST_REF(Bindings) b) {
        return b.qs__op_y_out;
    }
#endif
};

struct OpsDirectBf16Store {
#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* out_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device bfloat*>(b.qs__op_y_out);
    }
#endif
};

struct OpsDirectF32Store {
#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device float* out_ptr(QS_CONST_REF(Bindings) b) {
        return b.qs__op_y_out;
    }
#endif
};

struct OpsDirectI32Store {
#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int* out_ptr(QS_CONST_REF(Bindings) b) {
        return b.qs__op_y_out;
    }
#endif
};

// ── Composable RoPE offset index-map hooks (`.src_index` slot) ───────────────

/// Static scalar position offset for RoPE (`pos_i = static_offset + s`).
struct OpsRopeStaticOffsetIndex {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_static_offset;
    }
};

/// Dynamic per-batch device position offset for RoPE (`pos_i = offsets[b * offset_stride_b] + s`).
struct OpsRopeDynamicOffsetIndex {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_offsets[ctx.batch_idx * ctx.qs__op_offset_stride_b];
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct OpsNormReduceConst {
    QS_STATIC_CONSTEXPR qs_u32 kTgWidth = 256u;
    QS_STATIC_CONSTEXPR qs_u32 kReduceOpSum = 0u;
    QS_STATIC_CONSTEXPR qs_u32 kReduceOpMean = 1u;
    QS_STATIC_CONSTEXPR qs_u32 kReduceOpMax = 2u;
    QS_STATIC_CONSTEXPR qs_u32 kReduceOpMin = 3u;
    QS_STATIC_CONSTEXPR qs_u32 kReduceOpLogSumExp = 4u;
};

// ═════════════════════════════════════════════════════════════════════════════
// 1. Deterministic RMSNorm (Native + MLX-order, BF16 / FP16 / FP32)
// ═════════════════════════════════════════════════════════════════════════════

struct OpsRmsNormNativeBf16Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(float) sg_sums
        QS_METAL_MIN_TIDX_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        const uint tgid = qs_tgid3.x;
        const uint tid = qs_tflat;
        const uint lane = qs_lane;
        const uint sgi = qs_sgi;
        if (tgid >= p.qs__op_m_dim) return;

        const uint H = p.qs__op_h_dim;
        const device bfloat* x_row = Binding::in_t::ptr(b) + size_t(tgid) * size_t(H);
        const device bfloat* w = Binding::store_t::w_ptr(b);
        device bfloat* o_row = Binding::store_t::out_ptr(b) + size_t(tgid) * size_t(H);

        const bool vec8 = ((H & 7u) == 0u) &&
                          ((reinterpret_cast<ulong>(x_row) & 15ul) == 0ul) &&
                          ((reinterpret_cast<ulong>(o_row) & 15ul) == 0ul) &&
                          ((p.qs__op_has_weight == 0u) || ((reinterpret_cast<ulong>(w) & 15ul) == 0ul));

        if (vec8) {
            const uint h_v8 = H >> 3;
            const device uint4* xv = reinterpret_cast<const device uint4*>(x_row);
            const device uint4* wv = reinterpret_cast<const device uint4*>(w);
            device uint4* ov = reinterpret_cast<device uint4*>(o_row);

            if (h_v8 <= OpsNormReduceConst::kTgWidth) {
                float4 x0 = float4(0.0f);
                float4 x1 = float4(0.0f);
                float sum_sq = 0.0f;
                if (tid < h_v8) {
                    const uint4 xu = xv[tid];
                    x0 = float4(as_type<vec<bfloat, 4>>(xu.xy));
                    x1 = float4(as_type<vec<bfloat, 4>>(xu.zw));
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
                    sg_sums[0] = qs_rsqrt_f32(total / float(H) + p.qs__op_eps);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const float inv_rms = sg_sums[0];

                if (tid < h_v8) {
                    if (p.qs__op_has_weight != 0u) {
                        const uint4 wu = wv[tid];
                        const float4 w0 = float4(as_type<vec<bfloat, 4>>(wu.xy));
                        const float4 w1 = float4(as_type<vec<bfloat, 4>>(wu.zw));
                        const uint2 lo = as_type<uint2>(bfloat4(x0 * inv_rms * w0));
                        const uint2 hi = as_type<uint2>(bfloat4(x1 * inv_rms * w1));
                        ov[tid] = uint4(lo.x, lo.y, hi.x, hi.y);
                    } else {
                        const uint2 lo = as_type<uint2>(bfloat4(x0 * inv_rms));
                        const uint2 hi = as_type<uint2>(bfloat4(x1 * inv_rms));
                        ov[tid] = uint4(lo.x, lo.y, hi.x, hi.y);
                    }
                }
                return;
            }

            float4 sq_acc = float4(0.0f);
            for (uint v = tid; v < h_v8; v += OpsNormReduceConst::kTgWidth) {
                const uint4 xu = xv[v];
                const float4 x0 = float4(as_type<vec<bfloat, 4>>(xu.xy));
                const float4 x1 = float4(as_type<vec<bfloat, 4>>(xu.zw));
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
                sg_sums[0] = qs_rsqrt_f32(total / float(H) + p.qs__op_eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv_rms = sg_sums[0];

            if (p.qs__op_has_weight != 0u) {
                for (uint v = tid; v < h_v8; v += OpsNormReduceConst::kTgWidth) {
                    const uint4 xu = xv[v];
                    const uint4 wu = wv[v];
                    const float4 x0 = float4(as_type<vec<bfloat, 4>>(xu.xy));
                    const float4 x1 = float4(as_type<vec<bfloat, 4>>(xu.zw));
                    const float4 w0 = float4(as_type<vec<bfloat, 4>>(wu.xy));
                    const float4 w1 = float4(as_type<vec<bfloat, 4>>(wu.zw));
                    const uint2 lo = as_type<uint2>(bfloat4(x0 * inv_rms * w0));
                    const uint2 hi = as_type<uint2>(bfloat4(x1 * inv_rms * w1));
                    ov[v] = uint4(lo.x, lo.y, hi.x, hi.y);
                }
            } else {
                for (uint v = tid; v < h_v8; v += OpsNormReduceConst::kTgWidth) {
                    const uint4 xu = xv[v];
                    const float4 x0 = float4(as_type<vec<bfloat, 4>>(xu.xy));
                    const float4 x1 = float4(as_type<vec<bfloat, 4>>(xu.zw));
                    const uint2 lo = as_type<uint2>(bfloat4(x0 * inv_rms));
                    const uint2 hi = as_type<uint2>(bfloat4(x1 * inv_rms));
                    ov[v] = uint4(lo.x, lo.y, hi.x, hi.y);
                }
            }
            return;
        }

        float sum_sq = 0.0f;
        for (uint h = tid; h < H; h += OpsNormReduceConst::kTgWidth) {
            const float v = float(x_row[h]);
            sum_sq = metal::fma(v, v, sum_sq);
        }
        const float sg = simd_sum(sum_sq);
        if (lane == 0u) sg_sums[sgi] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float total = 0.0f;
            for (uint s = 0u; s < 8u; ++s) total += sg_sums[s];
            sg_sums[0] = qs_rsqrt_f32(total / float(H) + p.qs__op_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = sg_sums[0];

        if (p.qs__op_has_weight != 0u) {
            for (uint h = tid; h < H; h += OpsNormReduceConst::kTgWidth) {
                o_row[h] = bfloat(float(x_row[h]) * inv_rms * float(w[h]));
            }
        } else {
            for (uint h = tid; h < H; h += OpsNormReduceConst::kTgWidth) {
                o_row[h] = bfloat(float(x_row[h]) * inv_rms);
            }
        }
#else
        (void)b; (void)p; (void)sg_sums;
#endif
    }
};

struct OpsRmsNormMlxBf16Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(float) local_sums,
        QS_SHARED_PTR(float) local_inv_rms
        QS_METAL_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        (void)qs_tid3;
        const uint tgid = qs_tgid3.x;
        const uint tid = qs_tflat;
        const uint lsize = qs_lsize3.x;
        const uint lane = qs_lane;
        const uint sgi = qs_sgi;
        if (tgid >= p.qs__op_m_dim) return;

        const uint H = p.qs__op_h_dim;
        const device bfloat* x_row = Binding::in_t::ptr(b) + size_t(tgid) * size_t(H);
        const device bfloat* w = Binding::store_t::w_ptr(b);
        device bfloat* o_row = Binding::store_t::out_ptr(b) + size_t(tgid) * size_t(H);

        const uint stride = lsize * 4u;
        const bool single_pass = (H <= stride) && ((H & 3u) == 0u) &&
            ((reinterpret_cast<ulong>(x_row) & 7ul) == 0ul) &&
            ((reinterpret_cast<ulong>(o_row) & 7ul) == 0ul) &&
            ((p.qs__op_has_weight == 0u) || ((reinterpret_cast<ulong>(w) & 7ul) == 0ul));

        vec<bfloat, 4> cached_x = vec<bfloat, 4>(bfloat(0.0f));
        float acc = 0.0f;
        if (single_pass) {
            const uint base = tid * 4u;
            if (base < H) {
                cached_x = *(const device vec<bfloat, 4>*)(x_row + base);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 4u; ++i) {
                    const float v = float(cached_x[i]);
                    acc += v * v;
                }
            }
        } else {
            for (uint base = tid * 4u; base < H; base += stride) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const uint h = base + i;
                    if (h < H) {
                        const float v = float(x_row[h]);
                        acc += v * v;
                    }
                }
            }
        }
        acc = simd_sum(acc);
        float inv_rms;
        if (lsize <= 32u) {
            inv_rms = simd_broadcast(qs_hw_precise_rsqrt_f32(acc / float(H) + p.qs__op_eps), 0u);
        } else {
            if (sgi == 0u) local_sums[lane] = 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u) local_sums[sgi] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgi == 0u) {
                const float total = simd_sum(local_sums[lane]);
                if (lane == 0u) {
                    local_inv_rms[0] = qs_hw_precise_rsqrt_f32(total / float(H) + p.qs__op_eps);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            inv_rms = local_inv_rms[0];
        }

        if (single_pass) {
            const uint base = tid * 4u;
            if (base < H) {
                vec<bfloat, 4> ov;
                if (p.qs__op_has_weight != 0u) {
                    const vec<bfloat, 4> wv = *(const device vec<bfloat, 4>*)(w + base);
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i) {
                        ov[i] = wv[i] * bfloat(float(cached_x[i]) * inv_rms);
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i) {
                        ov[i] = bfloat(1.0f) * bfloat(float(cached_x[i]) * inv_rms);
                    }
                }
                *(device vec<bfloat, 4>*)(o_row + base) = ov;
            }
        } else if (p.qs__op_has_weight != 0u) {
            for (uint base = tid * 4u; base < H; base += stride) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const uint h = base + i;
                    if (h < H) {
                        o_row[h] = w[h] * bfloat(float(x_row[h]) * inv_rms);
                    }
                }
            }
        } else {
            for (uint base = tid * 4u; base < H; base += stride) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const uint h = base + i;
                    if (h < H) {
                        o_row[h] = bfloat(1.0f) * bfloat(float(x_row[h]) * inv_rms);
                    }
                }
            }
        }
#else
        (void)b; (void)p; (void)local_sums; (void)local_inv_rms;
#endif
    }
};

struct OpsRmsNormNativeF16Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(float) sg_sums
        QS_METAL_MIN_TIDX_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        const uint tgid = qs_tgid3.x;
        const uint tid = qs_tflat;
        const uint lane = qs_lane;
        const uint sgi = qs_sgi;
        if (tgid >= p.qs__op_m_dim) return;

        const uint H = p.qs__op_h_dim;
        const device half* x_row = Binding::in_t::ptr(b) + size_t(tgid) * size_t(H);
        const device half* w = Binding::store_t::w_ptr(b);
        device half* o_row = Binding::store_t::out_ptr(b) + size_t(tgid) * size_t(H);

        float sum_sq = 0.0f;
        for (uint h = tid; h < H; h += OpsNormReduceConst::kTgWidth) {
            const float v = float(x_row[h]);
            sum_sq = metal::fma(v, v, sum_sq);
        }
        const float sg = simd_sum(sum_sq);
        if (lane == 0u) sg_sums[sgi] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float total = 0.0f;
            for (uint s = 0u; s < 8u; ++s) total += sg_sums[s];
            sg_sums[0] = qs_rsqrt_f32(total / float(H) + p.qs__op_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = sg_sums[0];

        if (p.qs__op_has_weight != 0u) {
            for (uint h = tid; h < H; h += OpsNormReduceConst::kTgWidth) {
                o_row[h] = half(float(x_row[h]) * inv_rms * float(w[h]));
            }
        } else {
            for (uint h = tid; h < H; h += OpsNormReduceConst::kTgWidth) {
                o_row[h] = half(float(x_row[h]) * inv_rms);
            }
        }
#else
        (void)b; (void)p; (void)sg_sums;
#endif
    }
};

struct OpsRmsNormMlxF16Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(float) local_sums,
        QS_SHARED_PTR(float) local_inv_rms
        QS_METAL_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        (void)qs_tid3;
        const uint tgid = qs_tgid3.x;
        const uint tid = qs_tflat;
        const uint lsize = qs_lsize3.x;
        const uint lane = qs_lane;
        const uint sgi = qs_sgi;
        if (tgid >= p.qs__op_m_dim) return;

        const uint H = p.qs__op_h_dim;
        const device half* x_row = Binding::in_t::ptr(b) + size_t(tgid) * size_t(H);
        const device half* w = Binding::store_t::w_ptr(b);
        device half* o_row = Binding::store_t::out_ptr(b) + size_t(tgid) * size_t(H);

        const uint stride = lsize * 4u;
        float acc = 0.0f;
        for (uint base = tid * 4u; base < H; base += stride) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint h = base + i;
                if (h < H) {
                    const float v = float(x_row[h]);
                    acc += v * v;
                }
            }
        }
        acc = simd_sum(acc);
        float inv_rms;
        if (lsize <= 32u) {
            inv_rms = simd_broadcast(qs_hw_precise_rsqrt_f32(acc / float(H) + p.qs__op_eps), 0u);
        } else {
            if (sgi == 0u) local_sums[lane] = 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u) local_sums[sgi] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgi == 0u) {
                const float total = simd_sum(local_sums[lane]);
                if (lane == 0u) {
                    local_inv_rms[0] = qs_hw_precise_rsqrt_f32(total / float(H) + p.qs__op_eps);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            inv_rms = local_inv_rms[0];
        }

        if (p.qs__op_has_weight != 0u) {
            for (uint base = tid * 4u; base < H; base += stride) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const uint h = base + i;
                    if (h < H) {
                        o_row[h] = w[h] * half(float(x_row[h]) * inv_rms);
                    }
                }
            }
        } else {
            for (uint base = tid * 4u; base < H; base += stride) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const uint h = base + i;
                    if (h < H) {
                        o_row[h] = half(1.0f) * half(float(x_row[h]) * inv_rms);
                    }
                }
            }
        }
#else
        (void)b; (void)p; (void)local_sums; (void)local_inv_rms;
#endif
    }
};

struct OpsRmsNormNativeF32Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(float) sg_sums
        QS_METAL_MIN_TIDX_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        const uint tgid = qs_tgid3.x;
        const uint tid = qs_tflat;
        const uint lane = qs_lane;
        const uint sgi = qs_sgi;
        if (tgid >= p.qs__op_m_dim) return;

        const uint H = p.qs__op_h_dim;
        const device float* x_row = Binding::in_t::ptr(b) + size_t(tgid) * size_t(H);
        const device float* w = Binding::store_t::w_ptr(b);
        device float* o_row = Binding::store_t::out_ptr(b) + size_t(tgid) * size_t(H);

        float sum_sq = 0.0f;
        for (uint h = tid; h < H; h += OpsNormReduceConst::kTgWidth) {
            const float v = x_row[h];
            sum_sq = metal::fma(v, v, sum_sq);
        }
        const float sg = simd_sum(sum_sq);
        if (lane == 0u) sg_sums[sgi] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float total = 0.0f;
            for (uint s = 0u; s < 8u; ++s) total += sg_sums[s];
            sg_sums[0] = qs_rsqrt_f32(total / float(H) + p.qs__op_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = sg_sums[0];

        if (p.qs__op_has_weight != 0u) {
            for (uint h = tid; h < H; h += OpsNormReduceConst::kTgWidth) {
                o_row[h] = x_row[h] * inv_rms * w[h];
            }
        } else {
            for (uint h = tid; h < H; h += OpsNormReduceConst::kTgWidth) {
                o_row[h] = x_row[h] * inv_rms;
            }
        }
#else
        (void)b; (void)p; (void)sg_sums;
#endif
    }
};

struct OpsRmsNormMlxF32Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(float) local_sums,
        QS_SHARED_PTR(float) local_inv_rms
        QS_METAL_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        (void)qs_tid3;
        const uint tgid = qs_tgid3.x;
        const uint tid = qs_tflat;
        const uint lsize = qs_lsize3.x;
        const uint lane = qs_lane;
        const uint sgi = qs_sgi;
        if (tgid >= p.qs__op_m_dim) return;

        const uint H = p.qs__op_h_dim;
        const device float* x_row = Binding::in_t::ptr(b) + size_t(tgid) * size_t(H);
        const device float* w = Binding::store_t::w_ptr(b);
        device float* o_row = Binding::store_t::out_ptr(b) + size_t(tgid) * size_t(H);

        float acc = 0.0f;
        const uint stride = lsize * 4u;
        for (uint base = tid * 4u; base < H; base += stride) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint h = base + i;
                if (h < H) {
                    const float v = x_row[h];
                    acc += v * v;
                }
            }
        }
        acc = simd_sum(acc);
        if (sgi == 0u) local_sums[lane] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) local_sums[sgi] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi == 0u) {
            const float total = simd_sum(local_sums[lane]);
            if (lane == 0u) {
                local_inv_rms[0] = qs_hw_precise_rsqrt_f32(total / float(H) + p.qs__op_eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = local_inv_rms[0];

        if (p.qs__op_has_weight != 0u) {
            for (uint base = tid * 4u; base < H; base += stride) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const uint h = base + i;
                    if (h < H) {
                        o_row[h] = w[h] * (x_row[h] * inv_rms);
                    }
                }
            }
        } else {
            for (uint base = tid * 4u; base < H; base += stride) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const uint h = base + i;
                    if (h < H) {
                        o_row[h] = 1.0f * (x_row[h] * inv_rms);
                    }
                }
            }
        }
#else
        (void)b; (void)p; (void)local_sums; (void)local_inv_rms;
#endif
    }
};

// ═════════════════════════════════════════════════════════════════════════════
// 2. Composable RoPE (Native double-float + MLX-order, BF16 / FP32, static/dynamic via `.src_index`)
// ═════════════════════════════════════════════════════════════════════════════

struct OpsRopeNativeHelpers {
#if defined(__METAL_VERSION__)
    static QS_DEVICE QS_FORCEINLINE size_t unpack_u64(uint lo, uint hi) {
        return (size_t(hi) << 32) | size_t(lo);
    }

    static QS_DEVICE QS_FORCEINLINE bfloat df_to_out(QsRopeDf v, bfloat) {
        return qs_rope_df_to_bf16(v);
    }

    static QS_DEVICE QS_FORCEINLINE float df_to_out(QsRopeDf v, float) {
        return qs_rope_df_to_f32(v);
    }

    template <typename T, typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_native(
        QS_CONST_REF(Bindings) b_bind,
        QS_PARAM_REF(Params) p,
        uint3 gid
    ) {
        const uint d_idx = gid.x;
        const uint s = gid.y;
        const uint bt = gid.z;
        const uint dims = p.qs__op_dims;
        const uint D = p.qs__op_d_dim;
        const uint S = p.qs__op_s_dim;
        const uint H = p.qs__op_h_dim;
        const uint B = p.qs__op_b_dim;
        const uint half_d = dims >> 1;
        const uint total_x = half_d + ((D - dims + 1u) >> 1);
        if (s >= S || d_idx >= total_x) return;

        const uint h_tile = (S <= 4u) ? 1u : min(H, 8u);
        const uint h_chunks = (H + h_tile - 1u) / h_tile;
        const uint b_idx = bt / h_chunks;
        if (b_idx >= B) return;
        const uint h0 = (bt - b_idx * h_chunks) * h_tile;
        const uint h1 = min(h0 + h_tile, H);

        typename Binding::Coord coord = { 0u, 0u, 0u, b_idx, 0u, 0u, 0u, 0u, 0u };
        const int off = Binding::eval_src_index(0, b_bind, p, coord);
        const int pos_i = off + int(s);

        const device T* x = Binding::in_t::ptr(b_bind);
        device T* out = Binding::store_t::out_ptr(b_bind);
        const size_t x_sb = unpack_u64(p.qs__op_x_sb_lo, p.qs__op_x_sb_hi);
        const size_t x_sh = unpack_u64(p.qs__op_x_sh_lo, p.qs__op_x_sh_hi);
        const size_t x_ss = unpack_u64(p.qs__op_x_ss_lo, p.qs__op_x_ss_hi);
        const size_t x_bs = size_t(b_idx) * x_sb + size_t(s) * x_ss;
        const size_t o_b = size_t(b_idx) * size_t(H);

        if (d_idx < half_d) {
            const QsRopeDfPair cs = qs_rope_df_angle_cs(
                pos_i, p.qs__op_scale, p.qs__op_inv_freq_scale, p.qs__op_inv_freq_scale_lo, d_idx);
            const uint d0 = (p.qs__op_traditional != 0u) ? (2u * d_idx) : d_idx;
            const uint d1 = (p.qs__op_traditional != 0u) ? (2u * d_idx + 1u) : (d_idx + half_d);
            for (uint h = h0; h < h1; ++h) {
                const device T* src = x + (x_bs + size_t(h) * x_sh);
                device T* dst = out + (((o_b + size_t(h)) * size_t(S) + size_t(s)) * size_t(D));
                const QsRopeDfPair r = qs_rope_df_apply_cs(cs, float(src[d0]), float(src[d1]));
                dst[d0] = df_to_out(r.a, T(0));
                dst[d1] = df_to_out(r.b, T(0));
            }
        } else {
            const uint pt0 = dims + 2u * (d_idx - half_d);
            if (pt0 >= D) return;
            const bool has_pt1 = (pt0 + 1u < D);
            for (uint h = h0; h < h1; ++h) {
                const device T* src = x + (x_bs + size_t(h) * x_sh);
                device T* dst = out + (((o_b + size_t(h)) * size_t(S) + size_t(s)) * size_t(D));
                dst[pt0] = src[pt0];
                if (has_pt1) dst[pt0 + 1u] = src[pt0 + 1u];
            }
        }
    }
#endif
};

struct OpsRopeNativeBf16Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_GRID3_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        OpsRopeNativeHelpers::template run_native<bfloat, Binding>(b, p, qs_gid3);
#else
        (void)b; (void)p;
#endif
    }
};

struct OpsRopeNativeF32Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_GRID3_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        OpsRopeNativeHelpers::template run_native<float, Binding>(b, p, qs_gid3);
#else
        (void)b; (void)p;
#endif
    }
};

struct OpsRopeMlxHelpers {
#if defined(__METAL_VERSION__)
    static QS_DEVICE QS_FORCEINLINE size_t unpack_u64(uint lo, uint hi) {
        return (size_t(hi) << 32) | size_t(lo);
    }

    static QS_DEVICE QS_FORCEINLINE void copy_passthrough4(
        const device bfloat* src,
        device bfloat* dst,
        uint d0,
        uint D
    ) {
        if (d0 + 4u <= D &&
            ((reinterpret_cast<ulong>(src + d0) & 7ul) == 0ul) &&
            ((reinterpret_cast<ulong>(dst + d0) & 7ul) == 0ul)) {
            *(device uint2*)(dst + d0) = *(const device uint2*)(src + d0);
        } else {
            for (uint k = 0u; k < 4u && d0 + k < D; ++k) {
                dst[d0 + k] = src[d0 + k];
            }
        }
    }

    static QS_DEVICE QS_FORCEINLINE void copy_passthrough4(
        const device float* src,
        device float* dst,
        uint d0,
        uint D
    ) {
        if (d0 + 4u <= D &&
            ((reinterpret_cast<ulong>(src + d0) & 15ul) == 0ul) &&
            ((reinterpret_cast<ulong>(dst + d0) & 15ul) == 0ul)) {
            *(device float4*)(dst + d0) = *(const device float4*)(src + d0);
        } else {
            for (uint k = 0u; k < 4u && d0 + k < D; ++k) {
                dst[d0 + k] = src[d0 + k];
            }
        }
    }

    template <typename T, typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_mlx(
        QS_CONST_REF(Bindings) b_bind,
        QS_PARAM_REF(Params) p,
        uint3 gid
    ) {
        const uint q = gid.x;
        const uint s = gid.y;
        const uint bh = gid.z;
        const uint B = p.qs__op_b_dim;
        const uint H = p.qs__op_h_dim;
        const uint S = p.qs__op_s_dim;
        const uint D = p.qs__op_d_dim;
        const uint total_bh = B * H;
        if (s >= S || bh >= total_bh || q * 4u >= D) return;

        const uint b_idx = bh / H;
        const uint h = bh - b_idx * H;
        const size_t x_sb = unpack_u64(p.qs__op_x_sb_lo, p.qs__op_x_sb_hi);
        const size_t x_sh = unpack_u64(p.qs__op_x_sh_lo, p.qs__op_x_sh_hi);
        const size_t x_ss = unpack_u64(p.qs__op_x_ss_lo, p.qs__op_x_ss_hi);
        const device T* src = Binding::in_t::ptr(b_bind) + (size_t(b_idx) * x_sb + size_t(h) * x_sh + size_t(s) * x_ss);
        device T* dst = Binding::store_t::out_ptr(b_bind) + ((size_t(bh) * size_t(S) + size_t(s)) * size_t(D));

        typename Binding::Coord coord = { 0u, 0u, 0u, b_idx, 0u, 0u, 0u, 0u, 0u };
        const int off = Binding::eval_src_index(0, b_bind, p, coord);
        const float pos = p.qs__op_scale * float(int(s) + off);

        const uint d0 = q * 4u;
        const uint dims = p.qs__op_dims;
        if (d0 >= dims) {
            copy_passthrough4(src, dst, d0, D);
            return;
        }

        const uint half_d = dims >> 1;
        const float inv_half_denom = float(half_d);
        const uint i0 = q * 2u;
        const uint i1 = i0 + 1u;

        const float d_f0 = float(i0) / inv_half_denom;
        const float inv_freq0 = metal::exp2(-d_f0 * p.qs__op_log2_base);
        const float th0 = pos * inv_freq0;
        const float c0 = metal::fast::cos(th0);
        const float s0 = metal::fast::sin(th0);

        if (p.qs__op_traditional != 0u) {
            if (i1 < half_d) {
                const float d_f1 = float(i1) / inv_half_denom;
                const float inv_freq1 = metal::exp2(-d_f1 * p.qs__op_log2_base);
                const float th1 = pos * inv_freq1;
                const float c1 = metal::fast::cos(th1);
                const float s1 = metal::fast::sin(th1);
                const float x0a = float(src[d0 + 0u]);
                const float x0b = float(src[d0 + 1u]);
                const float x1a = float(src[d0 + 2u]);
                const float x1b = float(src[d0 + 3u]);
                dst[d0 + 0u] = T(x0a * c0 - x0b * s0);
                dst[d0 + 1u] = T(x0a * s0 + x0b * c0);
                dst[d0 + 2u] = T(x1a * c1 - x1b * s1);
                dst[d0 + 3u] = T(x1a * s1 + x1b * c1);
            } else {
                const float x0a = float(src[d0 + 0u]);
                const float x0b = float(src[d0 + 1u]);
                dst[d0 + 0u] = T(x0a * c0 - x0b * s0);
                dst[d0 + 1u] = T(x0a * s0 + x0b * c0);
                if (d0 + 2u < D) dst[d0 + 2u] = src[d0 + 2u];
                if (d0 + 3u < D) dst[d0 + 3u] = src[d0 + 3u];
            }
        } else {
            if (i1 < half_d) {
                const float d_f1 = float(i1) / inv_half_denom;
                const float inv_freq1 = metal::exp2(-d_f1 * p.qs__op_log2_base);
                const float th1 = pos * inv_freq1;
                const float c1 = metal::fast::cos(th1);
                const float s1 = metal::fast::sin(th1);
                const float x0a = float(src[i0]);
                const float x0b = float(src[i0 + half_d]);
                const float x1a = float(src[i1]);
                const float x1b = float(src[i1 + half_d]);
                dst[i0]          = T(x0a * c0 - x0b * s0);
                dst[i0 + half_d] = T(x0a * s0 + x0b * c0);
                dst[i1]          = T(x1a * c1 - x1b * s1);
                dst[i1 + half_d] = T(x1a * s1 + x1b * c1);
            } else {
                const float x0a = float(src[i0]);
                const float x0b = float(src[i0 + half_d]);
                dst[i0]          = T(x0a * c0 - x0b * s0);
                dst[i0 + half_d] = T(x0a * s0 + x0b * c0);
                const uint pt = dims;
                if (pt < D) dst[pt] = src[pt];
                if (pt + 1u < D) dst[pt + 1u] = src[pt + 1u];
            }
        }
    }
#endif
};

struct OpsRopeMlxBf16Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_GRID3_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        OpsRopeMlxHelpers::template run_mlx<bfloat, Binding>(b, p, qs_gid3);
#else
        (void)b; (void)p;
#endif
    }
};

struct OpsRopeMlxF32Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_GRID3_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        OpsRopeMlxHelpers::template run_mlx<float, Binding>(b, p, qs_gid3);
#else
        (void)b; (void)p;
#endif
    }
};

// ═════════════════════════════════════════════════════════════════════════════
// 3. Deterministic Axis Reductions (Small + Tree, BF16 / MinMax-BF16 / BF16->F32 / F32 / I32)
// ═════════════════════════════════════════════════════════════════════════════

struct OpsReduceHelpers {
#if defined(__METAL_VERSION__)
    static QS_DEVICE QS_FORCEINLINE bfloat store_mlx_order(float v, bfloat) {
        return as_type<bfloat>(qs_f32_to_bf16_mlx_qnan_bits(v));
    }

    static QS_DEVICE QS_FORCEINLINE float store_mlx_order(float v, float) {
        return v;
    }

    template <typename InT, typename OutT, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_small_minmax(
        const device InT* src,
        device OutT* dst,
        QS_PARAM_REF(Params) p,
        uint2 gid
    ) {
        const uint i = gid.x;
        const uint o = gid.y;
        const uint inner = p.qs__op_inner;
        const uint outer = p.qs__op_outer;
        if (i >= inner || o >= outer) return;

        const uint R = p.qs__op_reduce_len;
        const size_t base = size_t(o) * size_t(R) * size_t(inner) + size_t(i);
        const size_t step = size_t(inner);

        if (p.qs__op_op_kind == OpsNormReduceConst::kReduceOpMax) {
            float acc = -INFINITY;
            float nan_chk = 0.0f;
            for (uint r = 0u; r < R; ++r) {
                const float v = float(src[base + size_t(r) * step]);
                acc = metal::fmax(acc, v);
                nan_chk = metal::fma(v, 0.0f, nan_chk);
            }
            if (qs_isnan_f32(nan_chk) || acc == 0.0f) {
                acc = -INFINITY;
                for (uint r = 0u; r < R; ++r) {
                    acc = qs_fmax_mlx_ge(acc, float(src[base + size_t(r) * step]));
                }
            }
            dst[size_t(o) * size_t(inner) + size_t(i)] = store_mlx_order(acc, OutT(0));
        } else {
            float acc = INFINITY;
            float nan_chk = 0.0f;
            for (uint r = 0u; r < R; ++r) {
                const float v = float(src[base + size_t(r) * step]);
                acc = metal::fmin(acc, v);
                nan_chk = metal::fma(v, 0.0f, nan_chk);
            }
            if (qs_isnan_f32(nan_chk) || acc == 0.0f) {
                acc = INFINITY;
                for (uint r = 0u; r < R; ++r) {
                    acc = qs_fmin_mlx_le(acc, float(src[base + size_t(r) * step]));
                }
            }
            dst[size_t(o) * size_t(inner) + size_t(i)] = store_mlx_order(acc, OutT(0));
        }
    }

    template <typename InT, typename OutT, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_tree_minmax(
        const device InT* src,
        device OutT* dst,
        QS_PARAM_REF(Params) p,
        uint2 tgid,
        uint tid,
        uint lane,
        uint sgi,
        threadgroup float* sg_buf
    ) {
        const uint i = tgid.x;
        const uint o = tgid.y;
        const uint inner = p.qs__op_inner;
        const uint outer = p.qs__op_outer;
        if (i >= inner || o >= outer) return;

        const uint R = p.qs__op_reduce_len;
        const size_t base = size_t(o) * size_t(R) * size_t(inner) + size_t(i);
        const size_t step = size_t(inner);

        if (p.qs__op_op_kind == OpsNormReduceConst::kReduceOpMax) {
            float a0 = -INFINITY, a1 = -INFINITY, a2 = -INFINITY, a3 = -INFINITY;
            float nan_chk = 0.0f;
            uint r = tid;
            for (; r + 768u < R; r += 1024u) {
                const float v0 = float(src[base + size_t(r) * step]);
                const float v1 = float(src[base + size_t(r + OpsNormReduceConst::kTgWidth) * step]);
                const float v2 = float(src[base + size_t(r + 512u) * step]);
                const float v3 = float(src[base + size_t(r + 768u) * step]);
                a0 = metal::fmax(a0, v0);
                a1 = metal::fmax(a1, v1);
                a2 = metal::fmax(a2, v2);
                a3 = metal::fmax(a3, v3);
                nan_chk = metal::fma(v0, 0.0f, nan_chk);
                nan_chk = metal::fma(v1, 0.0f, nan_chk);
                nan_chk = metal::fma(v2, 0.0f, nan_chk);
                nan_chk = metal::fma(v3, 0.0f, nan_chk);
            }
            float acc = metal::fmax(metal::fmax(a0, a1), metal::fmax(a2, a3));
            for (; r < R; r += OpsNormReduceConst::kTgWidth) {
                const float v = float(src[base + size_t(r) * step]);
                acc = metal::fmax(acc, v);
                nan_chk = metal::fma(v, 0.0f, nan_chk);
            }
            if (qs_isnan_f32(nan_chk) || acc == 0.0f) {
                acc = -INFINITY;
                for (uint rk = tid; rk < R; rk += OpsNormReduceConst::kTgWidth) {
                    acc = qs_fmax_mlx_ge(acc, float(src[base + size_t(rk) * step]));
                }
            }
            const float sg = qs_simd32_max_mlx_f32(acc);
            if (lane == 0u) sg_buf[sgi] = sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float tot = sg_buf[0];
                for (uint s = 1u; s < 8u; ++s) tot = qs_fmax_mlx_ge(tot, sg_buf[s]);
                dst[size_t(o) * size_t(inner) + size_t(i)] = store_mlx_order(tot, OutT(0));
            }
        } else {
            float a0 = INFINITY, a1 = INFINITY, a2 = INFINITY, a3 = INFINITY;
            float nan_chk = 0.0f;
            uint r = tid;
            for (; r + 768u < R; r += 1024u) {
                const float v0 = float(src[base + size_t(r) * step]);
                const float v1 = float(src[base + size_t(r + OpsNormReduceConst::kTgWidth) * step]);
                const float v2 = float(src[base + size_t(r + 512u) * step]);
                const float v3 = float(src[base + size_t(r + 768u) * step]);
                a0 = metal::fmin(a0, v0);
                a1 = metal::fmin(a1, v1);
                a2 = metal::fmin(a2, v2);
                a3 = metal::fmin(a3, v3);
                nan_chk = metal::fma(v0, 0.0f, nan_chk);
                nan_chk = metal::fma(v1, 0.0f, nan_chk);
                nan_chk = metal::fma(v2, 0.0f, nan_chk);
                nan_chk = metal::fma(v3, 0.0f, nan_chk);
            }
            float acc = metal::fmin(metal::fmin(a0, a1), metal::fmin(a2, a3));
            for (; r < R; r += OpsNormReduceConst::kTgWidth) {
                const float v = float(src[base + size_t(r) * step]);
                acc = metal::fmin(acc, v);
                nan_chk = metal::fma(v, 0.0f, nan_chk);
            }
            if (qs_isnan_f32(nan_chk) || acc == 0.0f) {
                acc = INFINITY;
                for (uint rk = tid; rk < R; rk += OpsNormReduceConst::kTgWidth) {
                    acc = qs_fmin_mlx_le(acc, float(src[base + size_t(rk) * step]));
                }
            }
            const float sg = qs_simd32_min_mlx_f32(acc);
            if (lane == 0u) sg_buf[sgi] = sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float tot = sg_buf[0];
                for (uint s = 1u; s < 8u; ++s) tot = qs_fmin_mlx_le(tot, sg_buf[s]);
                dst[size_t(o) * size_t(inner) + size_t(i)] = store_mlx_order(tot, OutT(0));
            }
        }
    }

    template <typename InT, typename OutT, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_small_float(
        const device InT* src,
        device OutT* dst,
        QS_PARAM_REF(Params) p,
        uint2 gid
    ) {
        const uint i = gid.x;
        const uint o = gid.y;
        const uint inner = p.qs__op_inner;
        const uint outer = p.qs__op_outer;
        if (i >= inner || o >= outer) return;

        const uint R = p.qs__op_reduce_len;
        const size_t base = size_t(o) * size_t(R) * size_t(inner) + size_t(i);
        const size_t step = size_t(inner);

        float res = 0.0f;
        if (p.qs__op_op_kind <= OpsNormReduceConst::kReduceOpMean) {
            if (R == 4u) {
                const float v0 = float(src[base + 0ul * step]);
                const float v1 = float(src[base + 1ul * step]);
                const float v2 = float(src[base + 2ul * step]);
                const float v3 = float(src[base + 3ul * step]);
                res = ((v0 + v1) + v2) + v3;
            } else {
                float acc = 0.0f;
                for (uint r = 0u; r < R; ++r) {
                    acc += float(src[base + size_t(r) * step]);
                }
                res = acc;
            }
            if (p.qs__op_op_kind == OpsNormReduceConst::kReduceOpMean) res /= float(R);
        } else if (p.qs__op_op_kind == OpsNormReduceConst::kReduceOpMax) {
            float acc = -INFINITY;
            float nan_chk = 0.0f;
            for (uint r = 0u; r < R; ++r) {
                const float v = float(src[base + size_t(r) * step]);
                acc = metal::fmax(acc, v);
                nan_chk = metal::fma(v, 0.0f, nan_chk);
            }
            if (qs_isnan_f32(nan_chk) || acc == 0.0f) {
                acc = -INFINITY;
                for (uint r = 0u; r < R; ++r) {
                    acc = qs_fmax_mlx_ge(acc, float(src[base + size_t(r) * step]));
                }
            }
            dst[size_t(o) * size_t(inner) + size_t(i)] = store_mlx_order(acc, OutT(0));
            return;
        } else if (p.qs__op_op_kind == OpsNormReduceConst::kReduceOpMin) {
            float acc = INFINITY;
            float nan_chk = 0.0f;
            for (uint r = 0u; r < R; ++r) {
                const float v = float(src[base + size_t(r) * step]);
                acc = metal::fmin(acc, v);
                nan_chk = metal::fma(v, 0.0f, nan_chk);
            }
            if (qs_isnan_f32(nan_chk) || acc == 0.0f) {
                acc = INFINITY;
                for (uint r = 0u; r < R; ++r) {
                    acc = qs_fmin_mlx_le(acc, float(src[base + size_t(r) * step]));
                }
            }
            dst[size_t(o) * size_t(inner) + size_t(i)] = store_mlx_order(acc, OutT(0));
            return;
        } else {
            float m = QS_F32_LOWEST;
            for (uint r = 0u; r < R; ++r) {
                m = metal::max(m, float(src[base + size_t(r) * step]));
            }
            if (metal::isinf(m)) {
                res = m;
            } else {
                float s = 0.0f;
                for (uint r = 0u; r < R; ++r) {
                    s += metal::fast::exp(float(src[base + size_t(r) * step]) - m);
                }
                res = m + metal::precise::log(s);
            }
        }
        dst[size_t(o) * size_t(inner) + size_t(i)] = OutT(res);
    }

    template <typename InT, typename OutT, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_tree_float(
        const device InT* src,
        device OutT* dst,
        QS_PARAM_REF(Params) p,
        uint2 tgid,
        uint tid,
        uint lane,
        uint sgi,
        threadgroup float* sg_buf
    ) {
        const uint i = tgid.x;
        const uint o = tgid.y;
        const uint inner = p.qs__op_inner;
        const uint outer = p.qs__op_outer;
        if (i >= inner || o >= outer) return;

        const uint R = p.qs__op_reduce_len;
        const size_t base = size_t(o) * size_t(R) * size_t(inner) + size_t(i);
        const size_t step = size_t(inner);

        if (p.qs__op_op_kind <= OpsNormReduceConst::kReduceOpMean) {
            float acc = 0.0f;
            for (uint r = tid; r < R; r += OpsNormReduceConst::kTgWidth) {
                acc += float(src[base + size_t(r) * step]);
            }
            const float sg = simd_sum(acc);
            if (lane == 0u) sg_buf[sgi] = sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float tot = 0.0f;
                for (uint s = 0u; s < 8u; ++s) tot += sg_buf[s];
                if (p.qs__op_op_kind == OpsNormReduceConst::kReduceOpMean) tot /= float(R);
                dst[size_t(o) * size_t(inner) + size_t(i)] = OutT(tot);
            }
        } else if (p.qs__op_op_kind == OpsNormReduceConst::kReduceOpMax) {
            float a0 = -INFINITY, a1 = -INFINITY, a2 = -INFINITY, a3 = -INFINITY;
            float nan_chk = 0.0f;
            uint r = tid;
            for (; r + 768u < R; r += 1024u) {
                const float v0 = float(src[base + size_t(r) * step]);
                const float v1 = float(src[base + size_t(r + OpsNormReduceConst::kTgWidth) * step]);
                const float v2 = float(src[base + size_t(r + 512u) * step]);
                const float v3 = float(src[base + size_t(r + 768u) * step]);
                a0 = metal::fmax(a0, v0);
                a1 = metal::fmax(a1, v1);
                a2 = metal::fmax(a2, v2);
                a3 = metal::fmax(a3, v3);
                nan_chk = metal::fma(v0, 0.0f, nan_chk);
                nan_chk = metal::fma(v1, 0.0f, nan_chk);
                nan_chk = metal::fma(v2, 0.0f, nan_chk);
                nan_chk = metal::fma(v3, 0.0f, nan_chk);
            }
            float acc = metal::fmax(metal::fmax(a0, a1), metal::fmax(a2, a3));
            for (; r < R; r += OpsNormReduceConst::kTgWidth) {
                const float v = float(src[base + size_t(r) * step]);
                acc = metal::fmax(acc, v);
                nan_chk = metal::fma(v, 0.0f, nan_chk);
            }
            if (qs_isnan_f32(nan_chk) || acc == 0.0f) {
                acc = -INFINITY;
                for (uint rk = tid; rk < R; rk += OpsNormReduceConst::kTgWidth) {
                    acc = qs_fmax_mlx_ge(acc, float(src[base + size_t(rk) * step]));
                }
            }
            const float sg = qs_simd32_max_mlx_f32(acc);
            if (lane == 0u) sg_buf[sgi] = sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float tot = sg_buf[0];
                for (uint s = 1u; s < 8u; ++s) tot = qs_fmax_mlx_ge(tot, sg_buf[s]);
                dst[size_t(o) * size_t(inner) + size_t(i)] = store_mlx_order(tot, OutT(0));
            }
        } else if (p.qs__op_op_kind == OpsNormReduceConst::kReduceOpMin) {
            float a0 = INFINITY, a1 = INFINITY, a2 = INFINITY, a3 = INFINITY;
            float nan_chk = 0.0f;
            uint r = tid;
            for (; r + 768u < R; r += 1024u) {
                const float v0 = float(src[base + size_t(r) * step]);
                const float v1 = float(src[base + size_t(r + OpsNormReduceConst::kTgWidth) * step]);
                const float v2 = float(src[base + size_t(r + 512u) * step]);
                const float v3 = float(src[base + size_t(r + 768u) * step]);
                a0 = metal::fmin(a0, v0);
                a1 = metal::fmin(a1, v1);
                a2 = metal::fmin(a2, v2);
                a3 = metal::fmin(a3, v3);
                nan_chk = metal::fma(v0, 0.0f, nan_chk);
                nan_chk = metal::fma(v1, 0.0f, nan_chk);
                nan_chk = metal::fma(v2, 0.0f, nan_chk);
                nan_chk = metal::fma(v3, 0.0f, nan_chk);
            }
            float acc = metal::fmin(metal::fmin(a0, a1), metal::fmin(a2, a3));
            for (; r < R; r += OpsNormReduceConst::kTgWidth) {
                const float v = float(src[base + size_t(r) * step]);
                acc = metal::fmin(acc, v);
                nan_chk = metal::fma(v, 0.0f, nan_chk);
            }
            if (qs_isnan_f32(nan_chk) || acc == 0.0f) {
                acc = INFINITY;
                for (uint rk = tid; rk < R; rk += OpsNormReduceConst::kTgWidth) {
                    acc = qs_fmin_mlx_le(acc, float(src[base + size_t(rk) * step]));
                }
            }
            const float sg = qs_simd32_min_mlx_f32(acc);
            if (lane == 0u) sg_buf[sgi] = sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float tot = sg_buf[0];
                for (uint s = 1u; s < 8u; ++s) tot = qs_fmin_mlx_le(tot, sg_buf[s]);
                dst[size_t(o) * size_t(inner) + size_t(i)] = store_mlx_order(tot, OutT(0));
            }
        } else {
            float acc_m = QS_F32_LOWEST;
            for (uint r = tid; r < R; r += OpsNormReduceConst::kTgWidth) {
                acc_m = metal::max(acc_m, float(src[base + size_t(r) * step]));
            }
            const float sg_m = simd_max(acc_m);
            if (lane == 0u) sg_buf[sgi] = sg_m;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float m = sg_buf[0];
                for (uint s = 1u; s < 8u; ++s) m = metal::max(m, sg_buf[s]);
                sg_buf[0] = m;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float m_tot = sg_buf[0];
            if (metal::isinf(m_tot)) {
                if (tid == 0u) dst[size_t(o) * size_t(inner) + size_t(i)] = OutT(m_tot);
                return;
            }
            float acc_s = 0.0f;
            for (uint r = tid; r < R; r += OpsNormReduceConst::kTgWidth) {
                acc_s += metal::fast::exp(float(src[base + size_t(r) * step]) - m_tot);
            }
            const float sg_s = simd_sum(acc_s);
            if (lane == 0u) sg_buf[sgi] = sg_s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float tot = 0.0f;
                for (uint s = 0u; s < 8u; ++s) tot += sg_buf[s];
                dst[size_t(o) * size_t(inner) + size_t(i)] = OutT(m_tot + metal::precise::log(tot));
            }
        }
    }
#endif
};

struct OpsReduceSmallBf16Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(QS_CONST_REF(Bindings) b, QS_PARAM_REF(Params) p QS_METAL_GRID3_ATTRS) {
#if defined(__METAL_VERSION__)
        OpsReduceHelpers::run_small_float(Binding::in_t::ptr(b), Binding::store_t::out_ptr(b), p, qs_gid3.xy);
#else
        (void)b; (void)p;
#endif
    }
};

struct OpsReduceSmallMinMaxBf16Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(QS_CONST_REF(Bindings) b, QS_PARAM_REF(Params) p QS_METAL_GRID3_ATTRS) {
#if defined(__METAL_VERSION__)
        OpsReduceHelpers::run_small_minmax(Binding::in_t::ptr(b), Binding::store_t::out_ptr(b), p, qs_gid3.xy);
#else
        (void)b; (void)p;
#endif
    }
};

struct OpsReduceSmallBf16ToF32Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(QS_CONST_REF(Bindings) b, QS_PARAM_REF(Params) p QS_METAL_GRID3_ATTRS) {
#if defined(__METAL_VERSION__)
        OpsReduceHelpers::run_small_float(Binding::in_t::ptr(b), Binding::store_t::out_ptr(b), p, qs_gid3.xy);
#else
        (void)b; (void)p;
#endif
    }
};

struct OpsReduceSmallF32Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(QS_CONST_REF(Bindings) b, QS_PARAM_REF(Params) p QS_METAL_GRID3_ATTRS) {
#if defined(__METAL_VERSION__)
        OpsReduceHelpers::run_small_float(Binding::in_t::ptr(b), Binding::store_t::out_ptr(b), p, qs_gid3.xy);
#else
        (void)b; (void)p;
#endif
    }
};

struct OpsReduceSmallI32Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(QS_CONST_REF(Bindings) b, QS_PARAM_REF(Params) p QS_METAL_GRID3_ATTRS) {
#if defined(__METAL_VERSION__)
        const uint i = qs_gid3.x;
        const uint o = qs_gid3.y;
        const uint inner = p.qs__op_inner;
        const uint outer = p.qs__op_outer;
        if (i >= inner || o >= outer) return;

        const device int* src = Binding::in_t::ptr(b);
        device int* dst = Binding::store_t::out_ptr(b);
        const uint R = p.qs__op_reduce_len;
        const size_t base = size_t(o) * size_t(R) * size_t(inner) + size_t(i);
        const size_t step = size_t(inner);

        int res = 0;
        if (p.qs__op_op_kind <= OpsNormReduceConst::kReduceOpMean) {
            int64_t acc = 0;
            for (uint r = 0u; r < R; ++r) acc += int64_t(src[base + size_t(r) * step]);
            res = (p.qs__op_op_kind == OpsNormReduceConst::kReduceOpMean) ? int(acc / int64_t(R)) : int(acc);
        } else if (p.qs__op_op_kind == OpsNormReduceConst::kReduceOpMax) {
            int acc = metal::numeric_limits<int>::min();
            for (uint r = 0u; r < R; ++r) acc = metal::max(acc, src[base + size_t(r) * step]);
            res = acc;
        } else {
            int acc = metal::numeric_limits<int>::max();
            for (uint r = 0u; r < R; ++r) acc = metal::min(acc, src[base + size_t(r) * step]);
            res = acc;
        }
        dst[size_t(o) * size_t(inner) + size_t(i)] = res;
#else
        (void)b; (void)p;
#endif
    }
};

struct OpsReduceTreeBf16Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(float) sg_buf
        QS_METAL_MIN_TIDX_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        OpsReduceHelpers::run_tree_float(Binding::in_t::ptr(b), Binding::store_t::out_ptr(b), p, qs_tgid3.xy, qs_tflat, qs_lane, qs_sgi, sg_buf);
#else
        (void)b; (void)p; (void)sg_buf;
#endif
    }
};

struct OpsReduceTreeMinMaxBf16Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(float) sg_buf
        QS_METAL_MIN_TIDX_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        OpsReduceHelpers::run_tree_minmax(Binding::in_t::ptr(b), Binding::store_t::out_ptr(b), p, qs_tgid3.xy, qs_tflat, qs_lane, qs_sgi, sg_buf);
#else
        (void)b; (void)p; (void)sg_buf;
#endif
    }
};

struct OpsReduceTreeBf16ToF32Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(float) sg_buf
        QS_METAL_MIN_TIDX_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        OpsReduceHelpers::run_tree_float(Binding::in_t::ptr(b), Binding::store_t::out_ptr(b), p, qs_tgid3.xy, qs_tflat, qs_lane, qs_sgi, sg_buf);
#else
        (void)b; (void)p; (void)sg_buf;
#endif
    }
};

struct OpsReduceTreeF32Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(float) sg_buf
        QS_METAL_MIN_TIDX_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        OpsReduceHelpers::run_tree_float(Binding::in_t::ptr(b), Binding::store_t::out_ptr(b), p, qs_tgid3.xy, qs_tflat, qs_lane, qs_sgi, sg_buf);
#else
        (void)b; (void)p; (void)sg_buf;
#endif
    }
};

struct OpsReduceTreeI32Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_i32) sg_buf
        QS_METAL_MIN_TIDX_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        const uint i = qs_tgid3.x;
        const uint o = qs_tgid3.y;
        const uint inner = p.qs__op_inner;
        const uint outer = p.qs__op_outer;
        if (i >= inner || o >= outer) return;

        const device int* src = Binding::in_t::ptr(b);
        device int* dst = Binding::store_t::out_ptr(b);
        const uint R = p.qs__op_reduce_len;
        const size_t base = size_t(o) * size_t(R) * size_t(inner) + size_t(i);
        const size_t step = size_t(inner);

        if (p.qs__op_op_kind <= OpsNormReduceConst::kReduceOpMean) {
            int acc = 0;
            for (uint r = qs_tflat; r < R; r += OpsNormReduceConst::kTgWidth) acc += src[base + size_t(r) * step];
            const int sg = simd_sum(acc);
            if (qs_lane == 0u) sg_buf[qs_sgi] = sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (qs_tflat == 0u) {
                int64_t tot = 0;
                for (uint s = 0u; s < 8u; ++s) tot += int64_t(sg_buf[s]);
                dst[size_t(o) * size_t(inner) + size_t(i)] = (p.qs__op_op_kind == OpsNormReduceConst::kReduceOpMean) ? int(tot / int64_t(R)) : int(tot);
            }
        } else if (p.qs__op_op_kind == OpsNormReduceConst::kReduceOpMax) {
            int acc = metal::numeric_limits<int>::min();
            for (uint r = qs_tflat; r < R; r += OpsNormReduceConst::kTgWidth) acc = metal::max(acc, src[base + size_t(r) * step]);
            const int sg = simd_max(acc);
            if (qs_lane == 0u) sg_buf[qs_sgi] = sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (qs_tflat == 0u) {
                int tot = sg_buf[0];
                for (uint s = 1u; s < 8u; ++s) tot = metal::max(tot, sg_buf[s]);
                dst[size_t(o) * size_t(inner) + size_t(i)] = tot;
            }
        } else {
            int acc = metal::numeric_limits<int>::max();
            for (uint r = qs_tflat; r < R; r += OpsNormReduceConst::kTgWidth) acc = metal::min(acc, src[base + size_t(r) * step]);
            const int sg = simd_min(acc);
            if (qs_lane == 0u) sg_buf[qs_sgi] = sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (qs_tflat == 0u) {
                int tot = sg_buf[0];
                for (uint s = 1u; s < 8u; ++s) tot = metal::min(tot, sg_buf[s]);
                dst[size_t(o) * size_t(inner) + size_t(i)] = tot;
            }
        }
#else
        (void)b; (void)p; (void)sg_buf;
#endif
    }
};

// ═════════════════════════════════════════════════════════════════════════════
// 4. Deterministic Axis Softmax (Small + Tree, BF16 / BF16->F32 / F32)
// ═════════════════════════════════════════════════════════════════════════════

struct OpsSoftmaxHelpers {
#if defined(__METAL_VERSION__)
    template <typename InT, typename OutT, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_small(
        const device InT* src,
        device OutT* dst,
        QS_PARAM_REF(Params) p,
        uint2 gid
    ) {
        const uint i = gid.x;
        const uint o = gid.y;
        const uint inner = p.qs__op_inner;
        const uint outer = p.qs__op_outer;
        if (i >= inner || o >= outer) return;

        const uint R = p.qs__op_reduce_len;
        const size_t base = size_t(o) * size_t(R) * size_t(inner) + size_t(i);
        const size_t step = size_t(inner);

        float m = -metal::numeric_limits<float>::max();
        for (uint r = 0u; r < R; ++r) {
            m = qs_fmax_mlx_ge(m, float(src[base + size_t(r) * step]));
        }
        float s = 0.0f;
        for (uint r = 0u; r < R; ++r) {
            s += metal::exp(float(src[base + size_t(r) * step]) - m);
        }
        const float inv_s = 1.0f / s;
        for (uint r = 0u; r < R; ++r) {
            const float w = metal::exp(float(src[base + size_t(r) * step]) - m) * inv_s;
            dst[base + size_t(r) * step] = OutT(w);
        }
    }

    template <typename InT, typename OutT, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_tree(
        const device InT* src,
        device OutT* dst,
        QS_PARAM_REF(Params) p,
        uint2 tgid,
        uint tid,
        uint lane,
        uint sgi,
        threadgroup float* sg_buf
    ) {
        const uint i = tgid.x;
        const uint o = tgid.y;
        const uint inner = p.qs__op_inner;
        const uint outer = p.qs__op_outer;
        if (i >= inner || o >= outer) return;

        const uint R = p.qs__op_reduce_len;
        const size_t base = size_t(o) * size_t(R) * size_t(inner) + size_t(i);
        const size_t step = size_t(inner);

        float acc_m = -metal::numeric_limits<float>::max();
        for (uint r = tid; r < R; r += OpsNormReduceConst::kTgWidth) {
            acc_m = qs_fmax_mlx_ge(acc_m, float(src[base + size_t(r) * step]));
        }
        const float sg_m = qs_simd32_max_mlx_f32(acc_m);
        if (lane == 0u) sg_buf[sgi] = sg_m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float m = sg_buf[0];
            for (uint s = 1u; s < 8u; ++s) m = qs_fmax_mlx_ge(m, sg_buf[s]);
            sg_buf[0] = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float m_tot = sg_buf[0];

        float acc_s = 0.0f;
        for (uint r = tid; r < R; r += OpsNormReduceConst::kTgWidth) {
            acc_s += metal::exp(float(src[base + size_t(r) * step]) - m_tot);
        }
        const float sg_s = simd_sum(acc_s);
        if (lane == 0u) sg_buf[sgi] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = 0.0f;
            for (uint s = 0u; s < 8u; ++s) tot += sg_buf[s];
            sg_buf[0] = 1.0f / tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_s = sg_buf[0];

        for (uint r = tid; r < R; r += OpsNormReduceConst::kTgWidth) {
            const float w = metal::exp(float(src[base + size_t(r) * step]) - m_tot) * inv_s;
            dst[base + size_t(r) * step] = OutT(w);
        }
    }
#endif
};

struct OpsSoftmaxSmallBf16Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(QS_CONST_REF(Bindings) b, QS_PARAM_REF(Params) p QS_METAL_GRID3_ATTRS) {
#if defined(__METAL_VERSION__)
        OpsSoftmaxHelpers::run_small(Binding::in_t::ptr(b), Binding::store_t::out_ptr(b), p, qs_gid3.xy);
#else
        (void)b; (void)p;
#endif
    }
};

struct OpsSoftmaxSmallBf16ToF32Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(QS_CONST_REF(Bindings) b, QS_PARAM_REF(Params) p QS_METAL_GRID3_ATTRS) {
#if defined(__METAL_VERSION__)
        OpsSoftmaxHelpers::run_small(Binding::in_t::ptr(b), Binding::store_t::out_ptr(b), p, qs_gid3.xy);
#else
        (void)b; (void)p;
#endif
    }
};

struct OpsSoftmaxSmallF32Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(QS_CONST_REF(Bindings) b, QS_PARAM_REF(Params) p QS_METAL_GRID3_ATTRS) {
#if defined(__METAL_VERSION__)
        OpsSoftmaxHelpers::run_small(Binding::in_t::ptr(b), Binding::store_t::out_ptr(b), p, qs_gid3.xy);
#else
        (void)b; (void)p;
#endif
    }
};

struct OpsSoftmaxTreeBf16Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(float) sg_buf
        QS_METAL_MIN_TIDX_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        OpsSoftmaxHelpers::run_tree(Binding::in_t::ptr(b), Binding::store_t::out_ptr(b), p, qs_tgid3.xy, qs_tflat, qs_lane, qs_sgi, sg_buf);
#else
        (void)b; (void)p; (void)sg_buf;
#endif
    }
};

struct OpsSoftmaxTreeBf16ToF32Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(float) sg_buf
        QS_METAL_MIN_TIDX_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        OpsSoftmaxHelpers::run_tree(Binding::in_t::ptr(b), Binding::store_t::out_ptr(b), p, qs_tgid3.xy, qs_tflat, qs_lane, qs_sgi, sg_buf);
#else
        (void)b; (void)p; (void)sg_buf;
#endif
    }
};

struct OpsSoftmaxTreeF32Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(float) sg_buf
        QS_METAL_MIN_TIDX_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        OpsSoftmaxHelpers::run_tree(Binding::in_t::ptr(b), Binding::store_t::out_ptr(b), p, qs_tgid3.xy, qs_tflat, qs_lane, qs_sgi, sg_buf);
#else
        (void)b; (void)p; (void)sg_buf;
#endif
    }
};

} // namespace qs_cores

#endif // QS_OPS_NORM_REDUCE_CORE_QKH_HPP
