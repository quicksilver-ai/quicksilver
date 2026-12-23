// SPDX-License-Identifier: Apache-2.0
// Single-owner foundation RMSNorm/RoPE/Reduce/Softmax kernels
// (migrated verbatim from src/metal/qs_ops.metal).
#include "qs_kernel.h"

typedef bfloat bfloat16_t;
typedef half float16_t;

#include "qs_rope_math.h"

// ---------------------------------------------------------------------------
// 2. Deterministic RMSNorm (`qs_rms_norm_bf16`, `qs_rms_norm_f32`)
//    1 threadgroup (256 threads = 8 simdgroups) per row m.
//    Deterministic ascending thread order + simd_sum + 8-slot TG reduction.
// ---------------------------------------------------------------------------
struct QsRmsNormParams {
    uint M;
    uint H;
    float eps;
    uint has_weight;
};

kernel void qs_rms_norm_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    device bfloat16_t* out     [[buffer(2)]],
    constant QsRmsNormParams& p [[buffer(3)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sgi                   [[simdgroup_index_in_threadgroup]]) {
    if (tgid >= p.M) return;
    const device bfloat16_t* x_row = x + size_t(tgid) * size_t(p.H);
    device bfloat16_t* o_row = out + size_t(tgid) * size_t(p.H);

    threadgroup float sg_sums[8];
    const bool vec8 = ((p.H & 7u) == 0u) &&
                      ((reinterpret_cast<ulong>(x_row) & 15ul) == 0ul) &&
                      ((reinterpret_cast<ulong>(o_row) & 15ul) == 0ul) &&
                      ((p.has_weight == 0u) || ((reinterpret_cast<ulong>(w) & 15ul) == 0ul));

    if (vec8) {
        const uint h_v8 = p.H >> 3;
        const device uint4* xv = reinterpret_cast<const device uint4*>(x_row);
        const device uint4* wv = reinterpret_cast<const device uint4*>(w);
        device uint4* ov = reinterpret_cast<device uint4*>(o_row);

        if (h_v8 <= 256u) {
            // Single-pass register-cached uint4 fast path (e.g. H=2048 -> h_v8=256:
            // 1 uint4 load, 1 uint4 weight load, 1 uint4 store per thread, 0 loop overhead).
            float4 x0 = float4(0.0f);
            float4 x1 = float4(0.0f);
            float sum_sq = 0.0f;
            if (tid < h_v8) {
                const uint4 xu = xv[tid];
                x0 = float4(as_type<vec<bfloat16_t, 4>>(xu.xy));
                x1 = float4(as_type<vec<bfloat16_t, 4>>(xu.zw));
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
                    ov[tid] = uint4(lo.x, lo.y, hi.x, hi.y);
                } else {
                    const uint2 lo = as_type<uint2>(bfloat4(x0 * inv_rms));
                    const uint2 hi = as_type<uint2>(bfloat4(x1 * inv_rms));
                    ov[tid] = uint4(lo.x, lo.y, hi.x, hi.y);
                }
            }
            return;
        }

        // Vectorized uint4 path for H > 2048.
        float4 sq_acc = float4(0.0f);
        for (uint v = tid; v < h_v8; v += 256u) {
            const uint4 xu = xv[v];
            const float4 x0 = float4(as_type<vec<bfloat16_t, 4>>(xu.xy));
            const float4 x1 = float4(as_type<vec<bfloat16_t, 4>>(xu.zw));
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
                const uint4 xu = xv[v];
                const uint4 wu = wv[v];
                const float4 x0 = float4(as_type<vec<bfloat16_t, 4>>(xu.xy));
                const float4 x1 = float4(as_type<vec<bfloat16_t, 4>>(xu.zw));
                const float4 w0 = float4(as_type<vec<bfloat16_t, 4>>(wu.xy));
                const float4 w1 = float4(as_type<vec<bfloat16_t, 4>>(wu.zw));
                const uint2 lo = as_type<uint2>(bfloat4(x0 * inv_rms * w0));
                const uint2 hi = as_type<uint2>(bfloat4(x1 * inv_rms * w1));
                ov[v] = uint4(lo.x, lo.y, hi.x, hi.y);
            }
        } else {
            for (uint v = tid; v < h_v8; v += 256u) {
                const uint4 xu = xv[v];
                const float4 x0 = float4(as_type<vec<bfloat16_t, 4>>(xu.xy));
                const float4 x1 = float4(as_type<vec<bfloat16_t, 4>>(xu.zw));
                const uint2 lo = as_type<uint2>(bfloat4(x0 * inv_rms));
                const uint2 hi = as_type<uint2>(bfloat4(x1 * inv_rms));
                ov[v] = uint4(lo.x, lo.y, hi.x, hi.y);
            }
        }
        return;
    }

    float sum_sq = 0.0f;
    for (uint h = tid; h < p.H; h += 256u) {
        const float v = float(x_row[h]);
        sum_sq = metal::fma(v, v, sum_sq);
    }
    const float sg = simd_sum(sum_sq);
    if (lane == 0u) sg_sums[sgi] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    if (tid == 0u) {
        for (uint s = 0; s < 8u; ++s) total += sg_sums[s];
        sg_sums[0] = metal::rsqrt(total / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_sums[0];

    if (p.has_weight != 0u) {
        for (uint h = tid; h < p.H; h += 256u) {
            o_row[h] = bfloat16_t(float(x_row[h]) * inv_rms * float(w[h]));
        }
    } else {
        for (uint h = tid; h < p.H; h += 256u) {
            o_row[h] = bfloat16_t(float(x_row[h]) * inv_rms);
        }
    }
}

// Exact MLX-order RMSNorm for BF16 (`QUICKSILVER_MATH_ORDER=mlx`):
// matches MLX `rms_norm.metal` (`N_READS=4`, contiguous lane reads, `simd_sum`
// reduction tree, `metal::precise::rsqrt`, and BF16 cast before weight multiply).
// Single-pass `vec<bfloat16_t, 4>` register-cached fast path (when `H <= lsize * 4` and 8B-aligned)
// eliminates the second DRAM read of `x` and skips TG barriers when `lsize <= 32`, staying 0-ULP exact.
kernel void qs_rms_norm_mlx_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    device bfloat16_t* out     [[buffer(2)]],
    constant QsRmsNormParams& p [[buffer(3)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint lsize                 [[threads_per_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sgi                   [[simdgroup_index_in_threadgroup]]) {
    if (tgid >= p.M) return;
    const device bfloat16_t* x_row = x + size_t(tgid) * size_t(p.H);
    device bfloat16_t* o_row = out + size_t(tgid) * size_t(p.H);

    threadgroup float local_sums[32];
    threadgroup float local_inv_rms[1];

    const uint stride = lsize * 4u;
    const bool single_pass = (p.H <= stride) && ((p.H & 3u) == 0u) &&
        ((reinterpret_cast<ulong>(x_row) & 7ul) == 0ul) &&
        ((reinterpret_cast<ulong>(o_row) & 7ul) == 0ul) &&
        ((p.has_weight == 0u) || ((reinterpret_cast<ulong>(w) & 7ul) == 0ul));

    vec<bfloat16_t, 4> cached_x = vec<bfloat16_t, 4>(bfloat16_t(0.0f));
    float acc = 0.0f;
    if (single_pass) {
        const uint base = tid * 4u;
        if (base < p.H) {
            cached_x = *(const device vec<bfloat16_t, 4>*)(x_row + base);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                const float v = float(cached_x[i]);
                acc += v * v;
            }
        }
    } else {
        for (uint base = tid * 4u; base < p.H; base += stride) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint h = base + i;
                if (h < p.H) {
                    const float v = float(x_row[h]);
                    acc += v * v;
                }
            }
        }
    }
    acc = simd_sum(acc);
    float inv_rms;
    if (lsize <= 32u) {
        inv_rms = simd_broadcast(metal::precise::rsqrt(acc / float(p.H) + p.eps), 0u);
    } else {
        if (sgi == 0u) local_sums[lane] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) local_sums[sgi] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi == 0u) {
            const float total = simd_sum(local_sums[lane]);
            if (lane == 0u) {
                local_inv_rms[0] = metal::precise::rsqrt(total / float(p.H) + p.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        inv_rms = local_inv_rms[0];
    }

    if (single_pass) {
        const uint base = tid * 4u;
        if (base < p.H) {
            vec<bfloat16_t, 4> ov;
            if (p.has_weight != 0u) {
                const vec<bfloat16_t, 4> wv = *(const device vec<bfloat16_t, 4>*)(w + base);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 4u; ++i) {
                    ov[i] = wv[i] * bfloat16_t(float(cached_x[i]) * inv_rms);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 4u; ++i) {
                    ov[i] = bfloat16_t(1.0f) * bfloat16_t(float(cached_x[i]) * inv_rms);
                }
            }
            *(device vec<bfloat16_t, 4>*)(o_row + base) = ov;
        }
    } else if (p.has_weight != 0u) {
        for (uint base = tid * 4u; base < p.H; base += stride) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint h = base + i;
                if (h < p.H) {
                    o_row[h] = w[h] * bfloat16_t(float(x_row[h]) * inv_rms);
                }
            }
        }
    } else {
        for (uint base = tid * 4u; base < p.H; base += stride) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint h = base + i;
                if (h < p.H) {
                    o_row[h] = bfloat16_t(1.0f) * bfloat16_t(float(x_row[h]) * inv_rms);
                }
            }
        }
    }
}

kernel void qs_rms_norm_f16(
    const device float16_t* x   [[buffer(0)]],
    const device float16_t* w   [[buffer(1)]],
    device float16_t* out       [[buffer(2)]],
    constant QsRmsNormParams& p [[buffer(3)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint sgi                    [[simdgroup_index_in_threadgroup]]) {
    if (tgid >= p.M) return;
    const device float16_t* x_row = x + size_t(tgid) * size_t(p.H);
    device float16_t* o_row = out + size_t(tgid) * size_t(p.H);

    threadgroup float sg_sums[8];
    float sum_sq = 0.0f;
    for (uint h = tid; h < p.H; h += 256u) {
        const float v = float(x_row[h]);
        sum_sq = metal::fma(v, v, sum_sq);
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

    if (p.has_weight != 0u) {
        for (uint h = tid; h < p.H; h += 256u) {
            o_row[h] = float16_t(float(x_row[h]) * inv_rms * float(w[h]));
        }
    } else {
        for (uint h = tid; h < p.H; h += 256u) {
            o_row[h] = float16_t(float(x_row[h]) * inv_rms);
        }
    }
}

// Exact MLX-order RMSNorm for FP16 (`QUICKSILVER_MATH_ORDER=mlx`):
// matches MLX `rms_norm.metal` (`N_READS=4`, contiguous lane reads, non-FMA `acc += v * v`,
// `simd_sum` reduction tree, `metal::precise::rsqrt`, and FP16 cast before weight multiply;
// when `has_weight == 0`, multiplies by `float16_t(1.0f)` matching MLX's scalar-1 weight).
kernel void qs_rms_norm_mlx_f16(
    const device float16_t* x   [[buffer(0)]],
    const device float16_t* w   [[buffer(1)]],
    device float16_t* out       [[buffer(2)]],
    constant QsRmsNormParams& p [[buffer(3)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint lsize                  [[threads_per_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint sgi                    [[simdgroup_index_in_threadgroup]]) {
    if (tgid >= p.M) return;
    const device float16_t* x_row = x + size_t(tgid) * size_t(p.H);
    device float16_t* o_row = out + size_t(tgid) * size_t(p.H);

    threadgroup float local_sums[32];
    threadgroup float local_inv_rms[1];

    const uint stride = lsize * 4u;
    float acc = 0.0f;
    for (uint base = tid * 4u; base < p.H; base += stride) {
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint h = base + i;
            if (h < p.H) {
                const float v = float(x_row[h]);
                acc += v * v;
            }
        }
    }
    acc = simd_sum(acc);
    float inv_rms;
    if (lsize <= 32u) {
        inv_rms = simd_broadcast(metal::precise::rsqrt(acc / float(p.H) + p.eps), 0u);
    } else {
        if (sgi == 0u) local_sums[lane] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) local_sums[sgi] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi == 0u) {
            const float total = simd_sum(local_sums[lane]);
            if (lane == 0u) {
                local_inv_rms[0] = metal::precise::rsqrt(total / float(p.H) + p.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        inv_rms = local_inv_rms[0];
    }

    if (p.has_weight != 0u) {
        for (uint base = tid * 4u; base < p.H; base += stride) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint h = base + i;
                if (h < p.H) {
                    o_row[h] = w[h] * float16_t(float(x_row[h]) * inv_rms);
                }
            }
        }
    } else {
        for (uint base = tid * 4u; base < p.H; base += stride) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint h = base + i;
                if (h < p.H) {
                    o_row[h] = float16_t(1.0f) * float16_t(float(x_row[h]) * inv_rms);
                }
            }
        }
    }
}

kernel void qs_rms_norm_f32(
    const device float* x      [[buffer(0)]],
    const device float* w      [[buffer(1)]],
    device float* out          [[buffer(2)]],
    constant QsRmsNormParams& p [[buffer(3)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sgi                   [[simdgroup_index_in_threadgroup]]) {
    if (tgid >= p.M) return;
    const device float* x_row = x + size_t(tgid) * size_t(p.H);
    device float* o_row = out + size_t(tgid) * size_t(p.H);

    threadgroup float sg_sums[8];
    float sum_sq = 0.0f;
    for (uint h = tid; h < p.H; h += 256u) {
        const float v = x_row[h];
        sum_sq = metal::fma(v, v, sum_sq);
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
            o_row[h] = x_row[h] * inv_rms * w[h];
        }
    } else {
        for (uint h = tid; h < p.H; h += 256u) {
            o_row[h] = x_row[h] * inv_rms;
        }
    }
}

// Exact MLX-order RMSNorm for float32 (`QUICKSILVER_MATH_ORDER=mlx`):
// matches MLX `rms_norm.metal` (`N_READS=4`, contiguous lane reads, non-FMA `acc += v * v`,
// `simd_sum` reduction tree, `metal::precise::rsqrt`, `w[h] * (x_row[h] * inv_rms)`).
kernel void qs_rms_norm_mlx_f32(
    const device float* x      [[buffer(0)]],
    const device float* w      [[buffer(1)]],
    device float* out          [[buffer(2)]],
    constant QsRmsNormParams& p [[buffer(3)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint lsize                 [[threads_per_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sgi                   [[simdgroup_index_in_threadgroup]]) {
    if (tgid >= p.M) return;
    const device float* x_row = x + size_t(tgid) * size_t(p.H);
    device float* o_row = out + size_t(tgid) * size_t(p.H);

    threadgroup float local_sums[32];
    threadgroup float local_inv_rms[1];

    float acc = 0.0f;
    const uint stride = lsize * 4u;
    for (uint base = tid * 4u; base < p.H; base += stride) {
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint h = base + i;
            if (h < p.H) {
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
            local_inv_rms[0] = metal::precise::rsqrt(total / float(p.H) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = local_inv_rms[0];

    if (p.has_weight != 0u) {
        for (uint base = tid * 4u; base < p.H; base += stride) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint h = base + i;
                if (h < p.H) {
                    o_row[h] = w[h] * (x_row[h] * inv_rms);
                }
            }
        }
    } else {
        for (uint base = tid * 4u; base < p.H; base += stride) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint h = base + i;
                if (h < p.H) {
                    o_row[h] = 1.0f * (x_row[h] * inv_rms);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 10. Standalone RoPE (`qs_rope_bf16`, `qs_rope_f32`, `qs_rope_dynamic_*`)
//     Supports [B, H, S, D] (strided input with stride_d == 1, contiguous output),
//     traditional (interleaved 2i, 2i+1) & NeoX (split halves i, i + dims/2),
//     arbitrary even dims <= D with pass-through for d >= dims,
//     chip-independent IEEE-754 double-float trig/exp2 (zero hardware exp2/sin/cos)
//     and single-rounded BF16 conversion.
//     Grid: (dims/2 + ceil((D-dims)/2), S, B * ceil(H/h_tile)) — 1 pair/thread;
//     h_tile = 1 on decode (S <= 4), min(H, 8) on prefill (amortizes exp2/sincos across heads).
// ---------------------------------------------------------------------------
struct QsRopeParams {
    uint B;
    uint H;
    uint S;
    uint D;
    uint dims;              // rotated dims (even, <= D)
    uint traditional;       // 0 = NeoX (i, i+half), 1 = interleaved (2i, 2i+1)
    int static_offset;      // used by static qs_rope_*
    uint offset_stride_b;   // 0 = scalar offsets[0], 1 = per-batch offsets[b]
    float scale;            // pos = (off + s) * scale
    float inv_freq_scale;   // hi part of -2.0 * log2(base) / dims
    float log2_base;        // f32 log2(base) for exact MLX rope order
    float inv_freq_scale_lo;// lo part of -2.0 * log2(base) / dims
    ulong x_sb;
    ulong x_sh;
    ulong x_ss;
};

inline void qs_rope_exec_bf16(
    const device bfloat16_t* x,
    device bfloat16_t* out,
    constant QsRopeParams& p,
    uint b,
    uint h0,
    uint h1,
    uint s,
    int pos_i,
    uint d_idx) {
    const uint half_d = p.dims >> 1;
    const size_t x_bs = size_t(b) * size_t(p.x_sb) + size_t(s) * size_t(p.x_ss);
    const size_t o_b = size_t(b) * size_t(p.H);

    if (d_idx < half_d) {
        const QsRopeDfPair cs = qs_rope_df_angle_cs(
            pos_i, p.scale, p.inv_freq_scale, p.inv_freq_scale_lo, d_idx);
        const uint d0 = (p.traditional != 0u) ? (2u * d_idx) : d_idx;
        const uint d1 = (p.traditional != 0u) ? (2u * d_idx + 1u) : (d_idx + half_d);
        for (uint h = h0; h < h1; ++h) {
            const device bfloat16_t* src = x + (x_bs + size_t(h) * size_t(p.x_sh));
            device bfloat16_t* dst = out + (((o_b + size_t(h)) * size_t(p.S) + size_t(s)) * size_t(p.D));
            const QsRopeDfPair r = qs_rope_df_apply_cs(cs, float(src[d0]), float(src[d1]));
            dst[d0] = qs_rope_df_to_bf16(r.a);
            dst[d1] = qs_rope_df_to_bf16(r.b);
        }
    } else {
        const uint pt0 = p.dims + 2u * (d_idx - half_d);
        if (pt0 >= p.D) return;
        const bool has_pt1 = (pt0 + 1u < p.D);
        for (uint h = h0; h < h1; ++h) {
            const device bfloat16_t* src = x + (x_bs + size_t(h) * size_t(p.x_sh));
            device bfloat16_t* dst = out + (((o_b + size_t(h)) * size_t(p.S) + size_t(s)) * size_t(p.D));
            dst[pt0] = src[pt0];
            if (has_pt1) dst[pt0 + 1u] = src[pt0 + 1u];
        }
    }
}

inline void qs_rope_exec_f32(
    const device float* x,
    device float* out,
    constant QsRopeParams& p,
    uint b,
    uint h0,
    uint h1,
    uint s,
    int pos_i,
    uint d_idx) {
    const uint half_d = p.dims >> 1;
    const size_t x_bs = size_t(b) * size_t(p.x_sb) + size_t(s) * size_t(p.x_ss);
    const size_t o_b = size_t(b) * size_t(p.H);

    if (d_idx < half_d) {
        const QsRopeDfPair cs = qs_rope_df_angle_cs(
            pos_i, p.scale, p.inv_freq_scale, p.inv_freq_scale_lo, d_idx);
        const uint d0 = (p.traditional != 0u) ? (2u * d_idx) : d_idx;
        const uint d1 = (p.traditional != 0u) ? (2u * d_idx + 1u) : (d_idx + half_d);
        for (uint h = h0; h < h1; ++h) {
            const device float* src = x + (x_bs + size_t(h) * size_t(p.x_sh));
            device float* dst = out + (((o_b + size_t(h)) * size_t(p.S) + size_t(s)) * size_t(p.D));
            const QsRopeDfPair r = qs_rope_df_apply_cs(cs, src[d0], src[d1]);
            dst[d0] = qs_rope_df_to_f32(r.a);
            dst[d1] = qs_rope_df_to_f32(r.b);
        }
    } else {
        const uint pt0 = p.dims + 2u * (d_idx - half_d);
        if (pt0 >= p.D) return;
        const bool has_pt1 = (pt0 + 1u < p.D);
        for (uint h = h0; h < h1; ++h) {
            const device float* src = x + (x_bs + size_t(h) * size_t(p.x_sh));
            device float* dst = out + (((o_b + size_t(h)) * size_t(p.S) + size_t(s)) * size_t(p.D));
            dst[pt0] = src[pt0];
            if (has_pt1) dst[pt0 + 1u] = src[pt0 + 1u];
        }
    }
}

kernel void qs_rope_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    device bfloat16_t* out     [[buffer(1)]],
    constant QsRopeParams& p   [[buffer(2)]],
    uint3 gid                  [[thread_position_in_grid]]) {
    const uint d_idx = gid.x;
    const uint s = gid.y;
    const uint bt = gid.z;
    const uint half_d = p.dims >> 1;
    const uint total_x = half_d + ((p.D - p.dims + 1u) >> 1);
    if (s >= p.S || d_idx >= total_x) return;
    const uint h_tile = (p.S <= 4u) ? 1u : min(p.H, 8u);
    const uint h_chunks = (p.H + h_tile - 1u) / h_tile;
    const uint b = bt / h_chunks;
    if (b >= p.B) return;
    const uint h0 = (bt - b * h_chunks) * h_tile;
    const uint h1 = min(h0 + h_tile, p.H);
    const int pos_i = p.static_offset + int(s);
    qs_rope_exec_bf16(x, out, p, b, h0, h1, s, pos_i, d_idx);
}

kernel void qs_rope_f32(
    const device float* x    [[buffer(0)]],
    device float* out        [[buffer(1)]],
    constant QsRopeParams& p [[buffer(2)]],
    uint3 gid                [[thread_position_in_grid]]) {
    const uint d_idx = gid.x;
    const uint s = gid.y;
    const uint bt = gid.z;
    const uint half_d = p.dims >> 1;
    const uint total_x = half_d + ((p.D - p.dims + 1u) >> 1);
    if (s >= p.S || d_idx >= total_x) return;
    const uint h_tile = (p.S <= 4u) ? 1u : min(p.H, 8u);
    const uint h_chunks = (p.H + h_tile - 1u) / h_tile;
    const uint b = bt / h_chunks;
    if (b >= p.B) return;
    const uint h0 = (bt - b * h_chunks) * h_tile;
    const uint h1 = min(h0 + h_tile, p.H);
    const int pos_i = p.static_offset + int(s);
    qs_rope_exec_f32(x, out, p, b, h0, h1, s, pos_i, d_idx);
}

kernel void qs_rope_dynamic_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device int* offsets  [[buffer(1)]],
    device bfloat16_t* out     [[buffer(2)]],
    constant QsRopeParams& p   [[buffer(3)]],
    uint3 gid                  [[thread_position_in_grid]]) {
    const uint d_idx = gid.x;
    const uint s = gid.y;
    const uint bt = gid.z;
    const uint half_d = p.dims >> 1;
    const uint total_x = half_d + ((p.D - p.dims + 1u) >> 1);
    if (s >= p.S || d_idx >= total_x) return;
    const uint h_tile = (p.S <= 4u) ? 1u : min(p.H, 8u);
    const uint h_chunks = (p.H + h_tile - 1u) / h_tile;
    const uint b = bt / h_chunks;
    if (b >= p.B) return;
    const uint h0 = (bt - b * h_chunks) * h_tile;
    const uint h1 = min(h0 + h_tile, p.H);
    const int off = offsets[b * p.offset_stride_b];
    const int pos_i = off + int(s);
    qs_rope_exec_bf16(x, out, p, b, h0, h1, s, pos_i, d_idx);
}

kernel void qs_rope_dynamic_f32(
    const device float* x     [[buffer(0)]],
    const device int* offsets [[buffer(1)]],
    device float* out         [[buffer(2)]],
    constant QsRopeParams& p  [[buffer(3)]],
    uint3 gid                 [[thread_position_in_grid]]) {
    const uint d_idx = gid.x;
    const uint s = gid.y;
    const uint bt = gid.z;
    const uint half_d = p.dims >> 1;
    const uint total_x = half_d + ((p.D - p.dims + 1u) >> 1);
    if (s >= p.S || d_idx >= total_x) return;
    const uint h_tile = (p.S <= 4u) ? 1u : min(p.H, 8u);
    const uint h_chunks = (p.H + h_tile - 1u) / h_tile;
    const uint b = bt / h_chunks;
    if (b >= p.B) return;
    const uint h0 = (bt - b * h_chunks) * h_tile;
    const uint h1 = min(h0 + h_tile, p.H);
    const int off = offsets[b * p.offset_stride_b];
    const int pos_i = off + int(s);
    qs_rope_exec_f32(x, out, p, b, h0, h1, s, pos_i, d_idx);
}

// Exact MathOrder.mlx RoPE (`qs_rope_mlx_bf16`, `qs_rope_dynamic_mlx_bf16`):
// Matches Stock MLX `rope.metal:20-180` (`d = float(i) / float(half_d)`,
// `inv_freq = metal::exp2(-d * log2_base)`, `metal::fast::cos(theta)` / `metal::fast::sin(theta)`).
inline void qs_rope_exec_mlx_bf16(
    const device bfloat16_t* src,
    device bfloat16_t* dst,
    constant QsRopeParams& p,
    float pos,
    uint q) {
    const uint d0 = q * 4u;
    if (d0 >= p.D) return;

    if (d0 >= p.dims) {
        if (d0 + 4u <= p.D &&
            ((reinterpret_cast<ulong>(src + d0) & 7ul) == 0ul) &&
            ((reinterpret_cast<ulong>(dst + d0) & 7ul) == 0ul)) {
            *(device uint2*)(dst + d0) = *(const device uint2*)(src + d0);
        } else {
            for (uint k = 0; k < 4u && d0 + k < p.D; ++k) {
                dst[d0 + k] = src[d0 + k];
            }
        }
        return;
    }

    const uint half_d = p.dims >> 1;
    const float inv_half_denom = float(half_d);
    const uint i0 = q * 2u;
    const uint i1 = i0 + 1u;

    const float d_f0 = float(i0) / inv_half_denom;
    const float inv_freq0 = metal::exp2(-d_f0 * p.log2_base);
    const float th0 = pos * inv_freq0;
    const float c0 = metal::fast::cos(th0);
    const float s0 = metal::fast::sin(th0);

    if (p.traditional != 0u) {
        if (i1 < half_d) {
            const float d_f1 = float(i1) / inv_half_denom;
            const float inv_freq1 = metal::exp2(-d_f1 * p.log2_base);
            const float th1 = pos * inv_freq1;
            const float c1 = metal::fast::cos(th1);
            const float s1 = metal::fast::sin(th1);
            const float x0a = float(src[d0 + 0u]);
            const float x0b = float(src[d0 + 1u]);
            const float x1a = float(src[d0 + 2u]);
            const float x1b = float(src[d0 + 3u]);
            dst[d0 + 0u] = bfloat16_t(x0a * c0 - x0b * s0);
            dst[d0 + 1u] = bfloat16_t(x0a * s0 + x0b * c0);
            dst[d0 + 2u] = bfloat16_t(x1a * c1 - x1b * s1);
            dst[d0 + 3u] = bfloat16_t(x1a * s1 + x1b * c1);
        } else {
            const float x0a = float(src[d0 + 0u]);
            const float x0b = float(src[d0 + 1u]);
            dst[d0 + 0u] = bfloat16_t(x0a * c0 - x0b * s0);
            dst[d0 + 1u] = bfloat16_t(x0a * s0 + x0b * c0);
            if (d0 + 2u < p.D) dst[d0 + 2u] = src[d0 + 2u];
            if (d0 + 3u < p.D) dst[d0 + 3u] = src[d0 + 3u];
        }
    } else {
        if (i1 < half_d) {
            const float d_f1 = float(i1) / inv_half_denom;
            const float inv_freq1 = metal::exp2(-d_f1 * p.log2_base);
            const float th1 = pos * inv_freq1;
            const float c1 = metal::fast::cos(th1);
            const float s1 = metal::fast::sin(th1);
            const float x0a = float(src[i0]);
            const float x0b = float(src[i0 + half_d]);
            const float x1a = float(src[i1]);
            const float x1b = float(src[i1 + half_d]);
            dst[i0]          = bfloat16_t(x0a * c0 - x0b * s0);
            dst[i0 + half_d] = bfloat16_t(x0a * s0 + x0b * c0);
            dst[i1]          = bfloat16_t(x1a * c1 - x1b * s1);
            dst[i1 + half_d] = bfloat16_t(x1a * s1 + x1b * c1);
        } else {
            const float x0a = float(src[i0]);
            const float x0b = float(src[i0 + half_d]);
            dst[i0]          = bfloat16_t(x0a * c0 - x0b * s0);
            dst[i0 + half_d] = bfloat16_t(x0a * s0 + x0b * c0);
            const uint pt = p.dims;
            if (pt < p.D) dst[pt] = src[pt];
            if (pt + 1u < p.D) dst[pt + 1u] = src[pt + 1u];
        }
    }
}

kernel void qs_rope_mlx_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    device bfloat16_t* out     [[buffer(1)]],
    constant QsRopeParams& p   [[buffer(2)]],
    uint3 gid                  [[thread_position_in_grid]]) {
    const uint q = gid.x;
    const uint s = gid.y;
    const uint bh = gid.z;
    const uint total_bh = p.B * p.H;
    if (s >= p.S || bh >= total_bh || q * 4u >= p.D) return;
    const uint b = bh / p.H;
    const uint h = bh - b * p.H;
    const device bfloat16_t* src = x + (size_t(b) * size_t(p.x_sb) + size_t(h) * size_t(p.x_sh) + size_t(s) * size_t(p.x_ss));
    device bfloat16_t* dst = out + ((size_t(bh) * size_t(p.S) + size_t(s)) * size_t(p.D));
    const float pos = p.scale * float(int(s) + p.static_offset);
    qs_rope_exec_mlx_bf16(src, dst, p, pos, q);
}

kernel void qs_rope_dynamic_mlx_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device int* offsets  [[buffer(1)]],
    device bfloat16_t* out     [[buffer(2)]],
    constant QsRopeParams& p   [[buffer(3)]],
    uint3 gid                  [[thread_position_in_grid]]) {
    const uint q = gid.x;
    const uint s = gid.y;
    const uint bh = gid.z;
    const uint total_bh = p.B * p.H;
    if (s >= p.S || bh >= total_bh || q * 4u >= p.D) return;
    const uint b = bh / p.H;
    const uint h = bh - b * p.H;
    const device bfloat16_t* src = x + (size_t(b) * size_t(p.x_sb) + size_t(h) * size_t(p.x_sh) + size_t(s) * size_t(p.x_ss));
    device bfloat16_t* dst = out + ((size_t(bh) * size_t(p.S) + size_t(s)) * size_t(p.D));
    const int off = offsets[b * p.offset_stride_b];
    const float pos = p.scale * float(int(s) + off);
    qs_rope_exec_mlx_bf16(src, dst, p, pos, q);
}

inline void qs_rope_exec_mlx_f32(
    const device float* src,
    device float* dst,
    constant QsRopeParams& p,
    float pos,
    uint q) {
    const uint d0 = q * 4u;
    if (d0 >= p.D) return;

    if (d0 >= p.dims) {
        if (d0 + 4u <= p.D &&
            ((reinterpret_cast<ulong>(src + d0) & 15ul) == 0ul) &&
            ((reinterpret_cast<ulong>(dst + d0) & 15ul) == 0ul)) {
            *(device float4*)(dst + d0) = *(const device float4*)(src + d0);
        } else {
            for (uint k = 0; k < 4u && d0 + k < p.D; ++k) {
                dst[d0 + k] = src[d0 + k];
            }
        }
        return;
    }

    const uint half_d = p.dims >> 1;
    const float inv_half_denom = float(half_d);
    const uint i0 = q * 2u;
    const uint i1 = i0 + 1u;

    const float d_f0 = float(i0) / inv_half_denom;
    const float inv_freq0 = metal::exp2(-d_f0 * p.log2_base);
    const float th0 = pos * inv_freq0;
    const float c0 = metal::fast::cos(th0);
    const float s0 = metal::fast::sin(th0);

    if (p.traditional != 0u) {
        if (i1 < half_d) {
            const float d_f1 = float(i1) / inv_half_denom;
            const float inv_freq1 = metal::exp2(-d_f1 * p.log2_base);
            const float th1 = pos * inv_freq1;
            const float c1 = metal::fast::cos(th1);
            const float s1 = metal::fast::sin(th1);
            const float x0a = src[d0 + 0u];
            const float x0b = src[d0 + 1u];
            const float x1a = src[d0 + 2u];
            const float x1b = src[d0 + 3u];
            dst[d0 + 0u] = x0a * c0 - x0b * s0;
            dst[d0 + 1u] = x0a * s0 + x0b * c0;
            dst[d0 + 2u] = x1a * c1 - x1b * s1;
            dst[d0 + 3u] = x1a * s1 + x1b * c1;
        } else {
            const float x0a = src[d0 + 0u];
            const float x0b = src[d0 + 1u];
            dst[d0 + 0u] = x0a * c0 - x0b * s0;
            dst[d0 + 1u] = x0a * s0 + x0b * c0;
            if (d0 + 2u < p.D) dst[d0 + 2u] = src[d0 + 2u];
            if (d0 + 3u < p.D) dst[d0 + 3u] = src[d0 + 3u];
        }
    } else {
        if (i1 < half_d) {
            const float d_f1 = float(i1) / inv_half_denom;
            const float inv_freq1 = metal::exp2(-d_f1 * p.log2_base);
            const float th1 = pos * inv_freq1;
            const float c1 = metal::fast::cos(th1);
            const float s1 = metal::fast::sin(th1);
            const float x0a = src[i0];
            const float x0b = src[i0 + half_d];
            const float x1a = src[i1];
            const float x1b = src[i1 + half_d];
            dst[i0]          = x0a * c0 - x0b * s0;
            dst[i0 + half_d] = x0a * s0 + x0b * c0;
            dst[i1]          = x1a * c1 - x1b * s1;
            dst[i1 + half_d] = x1a * s1 + x1b * c1;
        } else {
            const float x0a = src[i0];
            const float x0b = src[i0 + half_d];
            dst[i0]          = x0a * c0 - x0b * s0;
            dst[i0 + half_d] = x0a * s0 + x0b * c0;
            const uint pt = p.dims;
            if (pt < p.D) dst[pt] = src[pt];
            if (pt + 1u < p.D) dst[pt + 1u] = src[pt + 1u];
        }
    }
}

kernel void qs_rope_mlx_f32(
    const device float* x    [[buffer(0)]],
    device float* out        [[buffer(1)]],
    constant QsRopeParams& p [[buffer(2)]],
    uint3 gid                [[thread_position_in_grid]]) {
    const uint q = gid.x;
    const uint s = gid.y;
    const uint bh = gid.z;
    const uint total_bh = p.B * p.H;
    if (s >= p.S || bh >= total_bh || q * 4u >= p.D) return;
    const uint b = bh / p.H;
    const uint h = bh - b * p.H;
    const device float* src = x + (size_t(b) * size_t(p.x_sb) + size_t(h) * size_t(p.x_sh) + size_t(s) * size_t(p.x_ss));
    device float* dst = out + ((size_t(bh) * size_t(p.S) + size_t(s)) * size_t(p.D));
    const float pos = p.scale * float(int(s) + p.static_offset);
    qs_rope_exec_mlx_f32(src, dst, p, pos, q);
}

kernel void qs_rope_dynamic_mlx_f32(
    const device float* x     [[buffer(0)]],
    const device int* offsets [[buffer(1)]],
    device float* out         [[buffer(2)]],
    constant QsRopeParams& p  [[buffer(3)]],
    uint3 gid                 [[thread_position_in_grid]]) {
    const uint q = gid.x;
    const uint s = gid.y;
    const uint bh = gid.z;
    const uint total_bh = p.B * p.H;
    if (s >= p.S || bh >= total_bh || q * 4u >= p.D) return;
    const uint b = bh / p.H;
    const uint h = bh - b * p.H;
    const device float* src = x + (size_t(b) * size_t(p.x_sb) + size_t(h) * size_t(p.x_sh) + size_t(s) * size_t(p.x_ss));
    device float* dst = out + ((size_t(bh) * size_t(p.S) + size_t(s)) * size_t(p.D));
    const int off = offsets[b * p.offset_stride_b];
    const float pos = p.scale * float(int(s) + off);
    qs_rope_exec_mlx_f32(src, dst, p, pos, q);
}

// ---------------------------------------------------------------------------
// 11. Deterministic Axis Reductions & Softmax (`qs_reduce_axis_*`, `qs_softmax_axis_*`)
//     Fast small-reduce path (reduce_len <= 32, e.g. QSA pooling reduce_len == 4):
//       1 thread per (outer, inner), deterministic serial loop in f32/i32.
//     General tree-reduce path (reduce_len > 32, e.g. vocab 248,320 or seq S):
//       1 TG (256 threads = 8 simdgroups) per (outer, inner), simd_sum/simd_max + 8-slot TG reduce.
//     Zero float atomics, 100% deterministic.
// ---------------------------------------------------------------------------
struct QsReduceParams {
    uint outer;
    uint reduce_len;
    uint inner;
    uint op; // 0=sum, 1=mean, 2=max, 3=min, 4=logsumexp
};

template <typename OutT>
inline OutT qs_store_reduce_mlx_order(float v) {
    return OutT(v);
}

template <>
inline bfloat16_t qs_store_reduce_mlx_order<bfloat16_t>(float v) {
    return as_type<bfloat16_t>(qs_f32_to_bf16_mlx_qnan_bits(v));
}

template <typename InT, typename OutT>
inline void qs_reduce_small_minmax_impl(
    const device InT* src,
    device OutT* dst,
    constant QsReduceParams& p,
    uint2 gid) {
    const uint i = gid.x;
    const uint o = gid.y;
    if (i >= p.inner || o >= p.outer) return;

    const size_t base = size_t(o) * size_t(p.reduce_len) * size_t(p.inner) + size_t(i);
    const size_t step = size_t(p.inner);
    const uint R = p.reduce_len;

    if (p.op == 2u) {
        float acc = -INFINITY;
        float nan_chk = 0.0f;
        for (uint r = 0; r < R; ++r) {
            const float v = float(src[base + size_t(r) * step]);
            acc = metal::fmax(acc, v);
            nan_chk = metal::fma(v, 0.0f, nan_chk);
        }
        if (qs_isnan_f32(nan_chk) || acc == 0.0f) {
            acc = -INFINITY;
            for (uint r = 0; r < R; ++r) {
                acc = qs_fmax_mlx_ge(acc, float(src[base + size_t(r) * step]));
            }
        }
        dst[size_t(o) * size_t(p.inner) + size_t(i)] = qs_store_reduce_mlx_order<OutT>(acc);
    } else {
        float acc = INFINITY;
        float nan_chk = 0.0f;
        for (uint r = 0; r < R; ++r) {
            const float v = float(src[base + size_t(r) * step]);
            acc = metal::fmin(acc, v);
            nan_chk = metal::fma(v, 0.0f, nan_chk);
        }
        if (qs_isnan_f32(nan_chk) || acc == 0.0f) {
            acc = INFINITY;
            for (uint r = 0; r < R; ++r) {
                acc = qs_fmin_mlx_le(acc, float(src[base + size_t(r) * step]));
            }
        }
        dst[size_t(o) * size_t(p.inner) + size_t(i)] = qs_store_reduce_mlx_order<OutT>(acc);
    }
}

template <typename InT, typename OutT>
inline void qs_reduce_tree_minmax_impl(
    const device InT* src,
    device OutT* dst,
    constant QsReduceParams& p,
    uint2 tgid,
    uint tid,
    uint lane,
    uint sgi,
    threadgroup float* sg_buf) {
    const uint i = tgid.x;
    const uint o = tgid.y;
    if (i >= p.inner || o >= p.outer) return;

    const size_t base = size_t(o) * size_t(p.reduce_len) * size_t(p.inner) + size_t(i);
    const size_t step = size_t(p.inner);
    const uint R = p.reduce_len;

    if (p.op == 2u) {
        float a0 = -INFINITY, a1 = -INFINITY, a2 = -INFINITY, a3 = -INFINITY;
        float nan_chk = 0.0f;
        uint r = tid;
        for (; r + 768u < R; r += 1024u) {
            const float v0 = float(src[base + size_t(r) * step]);
            const float v1 = float(src[base + size_t(r + 256u) * step]);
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
        for (; r < R; r += 256u) {
            const float v = float(src[base + size_t(r) * step]);
            acc = metal::fmax(acc, v);
            nan_chk = metal::fma(v, 0.0f, nan_chk);
        }
        if (qs_isnan_f32(nan_chk) || acc == 0.0f) {
            acc = -INFINITY;
            for (uint rk = tid; rk < R; rk += 256u) {
                acc = qs_fmax_mlx_ge(acc, float(src[base + size_t(rk) * step]));
            }
        }
        const float sg = qs_simd32_max_mlx_f32(acc);
        if (lane == 0u) sg_buf[sgi] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = sg_buf[0];
            for (uint s = 1u; s < 8u; ++s) tot = qs_fmax_mlx_ge(tot, sg_buf[s]);
            dst[size_t(o) * size_t(p.inner) + size_t(i)] = qs_store_reduce_mlx_order<OutT>(tot);
        }
    } else {
        float a0 = INFINITY, a1 = INFINITY, a2 = INFINITY, a3 = INFINITY;
        float nan_chk = 0.0f;
        uint r = tid;
        for (; r + 768u < R; r += 1024u) {
            const float v0 = float(src[base + size_t(r) * step]);
            const float v1 = float(src[base + size_t(r + 256u) * step]);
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
        for (; r < R; r += 256u) {
            const float v = float(src[base + size_t(r) * step]);
            acc = metal::fmin(acc, v);
            nan_chk = metal::fma(v, 0.0f, nan_chk);
        }
        if (qs_isnan_f32(nan_chk) || acc == 0.0f) {
            acc = INFINITY;
            for (uint rk = tid; rk < R; rk += 256u) {
                acc = qs_fmin_mlx_le(acc, float(src[base + size_t(rk) * step]));
            }
        }
        const float sg = qs_simd32_min_mlx_f32(acc);
        if (lane == 0u) sg_buf[sgi] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = sg_buf[0];
            for (uint s = 1u; s < 8u; ++s) tot = qs_fmin_mlx_le(tot, sg_buf[s]);
            dst[size_t(o) * size_t(p.inner) + size_t(i)] = qs_store_reduce_mlx_order<OutT>(tot);
        }
    }
}

template <typename InT, typename OutT>
inline void qs_reduce_small_float_impl(
    const device InT* src,
    device OutT* dst,
    constant QsReduceParams& p,
    uint2 gid) {
    const uint i = gid.x;
    const uint o = gid.y;
    if (i >= p.inner || o >= p.outer) return;

    const size_t base = size_t(o) * size_t(p.reduce_len) * size_t(p.inner) + size_t(i);
    const size_t step = size_t(p.inner);
    const uint R = p.reduce_len;

    float res = 0.0f;
    if (p.op <= 1u) {
        // Fast unrolled QSA pooling path for reduce_len == 4.
        if (R == 4u) {
            const float v0 = float(src[base + 0ul * step]);
            const float v1 = float(src[base + 1ul * step]);
            const float v2 = float(src[base + 2ul * step]);
            const float v3 = float(src[base + 3ul * step]);
            res = ((v0 + v1) + v2) + v3;
        } else {
            float acc = 0.0f;
            for (uint r = 0; r < R; ++r) {
                acc += float(src[base + size_t(r) * step]);
            }
            res = acc;
        }
        if (p.op == 1u) res /= float(R);
    } else if (p.op == 2u) {
        float acc = -INFINITY;
        float nan_chk = 0.0f;
        for (uint r = 0; r < R; ++r) {
            const float v = float(src[base + size_t(r) * step]);
            acc = metal::fmax(acc, v);
            nan_chk = metal::fma(v, 0.0f, nan_chk);
        }
        if (qs_isnan_f32(nan_chk) || acc == 0.0f) {
            acc = -INFINITY;
            for (uint r = 0; r < R; ++r) {
                acc = qs_fmax_mlx_ge(acc, float(src[base + size_t(r) * step]));
            }
        }
        dst[size_t(o) * size_t(p.inner) + size_t(i)] = qs_store_reduce_mlx_order<OutT>(acc);
        return;
    } else if (p.op == 3u) {
        float acc = INFINITY;
        float nan_chk = 0.0f;
        for (uint r = 0; r < R; ++r) {
            const float v = float(src[base + size_t(r) * step]);
            acc = metal::fmin(acc, v);
            nan_chk = metal::fma(v, 0.0f, nan_chk);
        }
        if (qs_isnan_f32(nan_chk) || acc == 0.0f) {
            acc = INFINITY;
            for (uint r = 0; r < R; ++r) {
                acc = qs_fmin_mlx_le(acc, float(src[base + size_t(r) * step]));
            }
        }
        dst[size_t(o) * size_t(p.inner) + size_t(i)] = qs_store_reduce_mlx_order<OutT>(acc);
        return;
    } else {
        // op == 4: logsumexp (matches stock logsumexp.h: finite_min max, fast::exp, precise log)
        float m = -3.402823466e+38f;
        for (uint r = 0; r < R; ++r) {
            m = metal::max(m, float(src[base + size_t(r) * step]));
        }
        if (metal::isinf(m)) {
            res = m;
        } else {
            float s = 0.0f;
            for (uint r = 0; r < R; ++r) {
                s += metal::fast::exp(float(src[base + size_t(r) * step]) - m);
            }
            res = m + metal::precise::log(s);
        }
    }
    dst[size_t(o) * size_t(p.inner) + size_t(i)] = OutT(res);
}

template <typename InT, typename OutT>
inline void qs_reduce_tree_float_impl(
    const device InT* src,
    device OutT* dst,
    constant QsReduceParams& p,
    uint2 tgid,
    uint tid,
    uint lane,
    uint sgi,
    threadgroup float* sg_buf) {
    const uint i = tgid.x;
    const uint o = tgid.y;
    if (i >= p.inner || o >= p.outer) return;

    const size_t base = size_t(o) * size_t(p.reduce_len) * size_t(p.inner) + size_t(i);
    const size_t step = size_t(p.inner);
    const uint R = p.reduce_len;

    if (p.op <= 1u) {
        float acc = 0.0f;
        for (uint r = tid; r < R; r += 256u) {
            acc += float(src[base + size_t(r) * step]);
        }
        const float sg = simd_sum(acc);
        if (lane == 0u) sg_buf[sgi] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = 0.0f;
            for (uint s = 0; s < 8u; ++s) tot += sg_buf[s];
            if (p.op == 1u) tot /= float(R);
            dst[size_t(o) * size_t(p.inner) + size_t(i)] = OutT(tot);
        }
    } else if (p.op == 2u) {
        // Fast branchless inner loop: 4-way unrolled hardware fmax + FMA NaN/inf probe.
        // For any finite non-zero maximum, max is associative and identical to `qs_fmax_mlx_ge`.
        // Only rows with NaN, +-inf (`nan_chk` becomes NaN), or +-0 max (`acc == 0.0f`) re-scan
        // with exact `qs_fmax_mlx_ge` to preserve MLX NaN propagation and earliest-element +-0 ties.
        float a0 = -INFINITY, a1 = -INFINITY, a2 = -INFINITY, a3 = -INFINITY;
        float nan_chk = 0.0f;
        uint r = tid;
        for (; r + 768u < R; r += 1024u) {
            const float v0 = float(src[base + size_t(r) * step]);
            const float v1 = float(src[base + size_t(r + 256u) * step]);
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
        for (; r < R; r += 256u) {
            const float v = float(src[base + size_t(r) * step]);
            acc = metal::fmax(acc, v);
            nan_chk = metal::fma(v, 0.0f, nan_chk);
        }
        if (qs_isnan_f32(nan_chk) || acc == 0.0f) {
            acc = -INFINITY;
            for (uint rk = tid; rk < R; rk += 256u) {
                acc = qs_fmax_mlx_ge(acc, float(src[base + size_t(rk) * step]));
            }
        }
        const float sg = qs_simd32_max_mlx_f32(acc);
        if (lane == 0u) sg_buf[sgi] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = sg_buf[0];
            for (uint s = 1u; s < 8u; ++s) tot = qs_fmax_mlx_ge(tot, sg_buf[s]);
            dst[size_t(o) * size_t(p.inner) + size_t(i)] = qs_store_reduce_mlx_order<OutT>(tot);
        }
    } else if (p.op == 3u) {
        float a0 = INFINITY, a1 = INFINITY, a2 = INFINITY, a3 = INFINITY;
        float nan_chk = 0.0f;
        uint r = tid;
        for (; r + 768u < R; r += 1024u) {
            const float v0 = float(src[base + size_t(r) * step]);
            const float v1 = float(src[base + size_t(r + 256u) * step]);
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
        for (; r < R; r += 256u) {
            const float v = float(src[base + size_t(r) * step]);
            acc = metal::fmin(acc, v);
            nan_chk = metal::fma(v, 0.0f, nan_chk);
        }
        if (qs_isnan_f32(nan_chk) || acc == 0.0f) {
            acc = INFINITY;
            for (uint rk = tid; rk < R; rk += 256u) {
                acc = qs_fmin_mlx_le(acc, float(src[base + size_t(rk) * step]));
            }
        }
        const float sg = qs_simd32_min_mlx_f32(acc);
        if (lane == 0u) sg_buf[sgi] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = sg_buf[0];
            for (uint s = 1u; s < 8u; ++s) tot = qs_fmin_mlx_le(tot, sg_buf[s]);
            dst[size_t(o) * size_t(p.inner) + size_t(i)] = qs_store_reduce_mlx_order<OutT>(tot);
        }
    } else {
        // op == 4: logsumexp (2-pass numerically stable deterministic reduction matching stock logsumexp.h)
        float acc_m = -3.402823466e+38f;
        for (uint r = tid; r < R; r += 256u) {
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
            if (tid == 0u) dst[size_t(o) * size_t(p.inner) + size_t(i)] = OutT(m_tot);
            return;
        }
        float acc_s = 0.0f;
        for (uint r = tid; r < R; r += 256u) {
            acc_s += metal::fast::exp(float(src[base + size_t(r) * step]) - m_tot);
        }
        const float sg_s = simd_sum(acc_s);
        if (lane == 0u) sg_buf[sgi] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = 0.0f;
            for (uint s = 0; s < 8u; ++s) tot += sg_buf[s];
            dst[size_t(o) * size_t(p.inner) + size_t(i)] = OutT(m_tot + metal::precise::log(tot));
        }
    }
}

kernel void qs_reduce_axis_small_bf16(
    const device bfloat16_t* src [[buffer(0)]],
    device bfloat16_t* dst       [[buffer(1)]],
    constant QsReduceParams& p   [[buffer(2)]],
    uint2 gid                    [[thread_position_in_grid]]) {
    qs_reduce_small_float_impl(src, dst, p, gid);
}

// Dedicated 0-fptrunc bf16 small max/min reduction (canonical 0x7FC0 on NaN).
kernel void qs_reduce_axis_small_minmax_bf16(
    const device bfloat16_t* src [[buffer(0)]],
    device bfloat16_t* dst       [[buffer(1)]],
    constant QsReduceParams& p   [[buffer(2)]],
    uint2 gid                    [[thread_position_in_grid]]) {
    qs_reduce_small_minmax_impl(src, dst, p, gid);
}

kernel void qs_reduce_axis_small_bf16_to_f32(
    const device bfloat16_t* src [[buffer(0)]],
    device float* dst            [[buffer(1)]],
    constant QsReduceParams& p   [[buffer(2)]],
    uint2 gid                    [[thread_position_in_grid]]) {
    qs_reduce_small_float_impl(src, dst, p, gid);
}

kernel void qs_reduce_axis_small_f32(
    const device float* src    [[buffer(0)]],
    device float* dst          [[buffer(1)]],
    constant QsReduceParams& p [[buffer(2)]],
    uint2 gid                  [[thread_position_in_grid]]) {
    qs_reduce_small_float_impl(src, dst, p, gid);
}

kernel void qs_reduce_axis_small_i32(
    const device int* src      [[buffer(0)]],
    device int* dst            [[buffer(1)]],
    constant QsReduceParams& p [[buffer(2)]],
    uint2 gid                  [[thread_position_in_grid]]) {
    const uint i = gid.x;
    const uint o = gid.y;
    if (i >= p.inner || o >= p.outer) return;

    const size_t base = size_t(o) * size_t(p.reduce_len) * size_t(p.inner) + size_t(i);
    const size_t step = size_t(p.inner);
    const uint R = p.reduce_len;

    int res = 0;
    if (p.op <= 1u) {
        int64_t acc = 0;
        for (uint r = 0; r < R; ++r) acc += int64_t(src[base + size_t(r) * step]);
        res = (p.op == 1u) ? int(acc / int64_t(R)) : int(acc);
    } else if (p.op == 2u) {
        int acc = metal::numeric_limits<int>::min();
        for (uint r = 0; r < R; ++r) acc = metal::max(acc, src[base + size_t(r) * step]);
        res = acc;
    } else {
        int acc = metal::numeric_limits<int>::max();
        for (uint r = 0; r < R; ++r) acc = metal::min(acc, src[base + size_t(r) * step]);
        res = acc;
    }
    dst[size_t(o) * size_t(p.inner) + size_t(i)] = res;
}

kernel void qs_reduce_axis_bf16(
    const device bfloat16_t* src [[buffer(0)]],
    device bfloat16_t* dst       [[buffer(1)]],
    constant QsReduceParams& p   [[buffer(2)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgi                     [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sg_buf[8];
    qs_reduce_tree_float_impl(src, dst, p, tgid, tid, lane, sgi, sg_buf);
}

// Dedicated 0-fptrunc bf16 tree max/min reduction (canonical 0x7FC0 on NaN).
kernel void qs_reduce_axis_minmax_bf16(
    const device bfloat16_t* src [[buffer(0)]],
    device bfloat16_t* dst       [[buffer(1)]],
    constant QsReduceParams& p   [[buffer(2)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgi                     [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sg_buf[8];
    qs_reduce_tree_minmax_impl(src, dst, p, tgid, tid, lane, sgi, sg_buf);
}

// Plan parameters computed by single owner `stockMlxReducePlan` in `src/ops.zig`
// (matching Stock MLX 0.33.0 `mlx/backend/metal/reduce.cpp`).
// Kernels execute the host-provided plan verbatim and never re-decide Stock MLX thresholds.
struct QsMlxReduceParams {
    uint outer;
    uint reduce_len;
    uint inner;
    uint op;           // 0=sum, 1=mean
    uint plan_kind;    // StockMlxReduceKind (0=identity_r1, 1=row_small, 2=col_small, 3=col_looped, 4=col_2pass, 5=col_longcolumn, 6=row_chunk, 7=all_1pass, 8=all_2pass)
    uint outer_blocks; // col_small: min(8,R); col_2pass: 32; col_longcolumn: 32|128; all_2pass: 128|4096
    uint chunk_len;    // all_2pass: row_size; else reduce_len
    uint blocks;       // row/all full-chunk block count: chunk_len / (tg_x * 4)
    uint extra;        // row/all full-chunk tail count: chunk_len - blocks * (tg_x * 4)
    uint tg2;          // all_2pass second-pass threadgroup size: 32|1024
};

inline bfloat16_t qs_mlx_reduce_add(bfloat16_t a, bfloat16_t b) {
    return a + b;
}
inline float qs_mlx_reduce_add(float a, float b) {
    return a + b;
}
inline bfloat16_t qs_mlx_reduce_mul(bfloat16_t a, bfloat16_t b) {
    return a * b;
}
inline float qs_mlx_reduce_mul(float a, float b) {
    return a * b;
}
template <typename T>
inline T qs_mlx_reduce_inv(uint n) {
    return T(1.0f / float(n));
}
template <>
inline bfloat16_t qs_mlx_reduce_inv<bfloat16_t>(uint n) {
    return as_type<bfloat16_t>(qs_f32_to_bf16_mlx_qnan_bits(1.0f / float(n)));
}
// Exact match to Stock MLX `bf16_math.h` (`instantiate_metal_simd_reduction_funcs(bfloat16_t, bfloat16_t, float)`),
// where `metal::simd_sum(bfloat16_t)` is defined as `static_cast<bfloat16_t>(__metal_simd_sum(static_cast<float>(data)))`.
inline bfloat16_t qs_mlx_reduce_simd_sum(bfloat16_t v) {
    return bfloat16_t(simd_sum(float(v)));
}
inline float qs_mlx_reduce_simd_sum(float v) {
    return simd_sum(v);
}

// Exact MathOrder.mlx Sum/Mean small row/column reduction (executes host `plan_kind` 0, 1, 2):
// - `plan_kind == 0` (`identity_r1`): identity copy (preserves -0.0, matching `Reduce::eval_gpu`).
// - `plan_kind == 2` (`col_small`): Stock MLX `col_reduce_small` (`reduce_col.h`, `lsize.y = p.outer_blocks`).
// - `plan_kind == 1` (`row_small`): Stock MLX `row_reduce_small` / `thread_reduce` (`reduce_row.h`).
template <typename T>
inline void qs_reduce_mlx_small_impl(
    const device T* src,
    device T* dst,
    constant QsMlxReduceParams& p,
    uint2 gid) {
    const uint i = gid.x;
    const uint o = gid.y;
    if (i >= p.inner || o >= p.outer) return;

    const size_t base = size_t(o) * size_t(p.reduce_len) * size_t(p.inner) + size_t(i);
    const size_t step = size_t(p.inner);
    const uint R = p.reduce_len;

    T acc;
    if (p.plan_kind == 0u) {
        acc = src[base];
    } else if (p.plan_kind == 2u) {
        const uint ly_count = p.outer_blocks;
        acc = T(0.0f);
        for (uint ly = 0u; ly < ly_count; ++ly) {
            T partial = T(0.0f);
            for (uint r = ly; r < R; r += ly_count) {
                partial = qs_mlx_reduce_add(src[base + size_t(r) * step], partial);
            }
            acc = (ly == 0u) ? partial : qs_mlx_reduce_add(partial, acc);
        }
    } else {
        acc = T(0.0f);
        for (uint r = 0u; r < R; ++r) {
            acc = qs_mlx_reduce_add(src[base + size_t(r)], acc);
        }
    }
    if (p.op == 1u) {
        const T inv = qs_mlx_reduce_inv<T>(R);
        acc = qs_mlx_reduce_mul(acc, inv);
    }
    dst[size_t(o) * size_t(p.inner) + size_t(i)] = acc;
}

inline float qs_mlx_add4_aligned(const device float* ptr, float total) {
    const float4 v = *(const device float4*)ptr;
    total = qs_mlx_reduce_add(v.x, total);
    total = qs_mlx_reduce_add(v.y, total);
    total = qs_mlx_reduce_add(v.z, total);
    total = qs_mlx_reduce_add(v.w, total);
    return total;
}
inline bfloat16_t qs_mlx_add4_aligned(const device bfloat16_t* ptr, bfloat16_t total) {
    const ushort4 v = *(const device ushort4*)ptr;
    total = qs_mlx_reduce_add(as_type<bfloat16_t>(v.x), total);
    total = qs_mlx_reduce_add(as_type<bfloat16_t>(v.y), total);
    total = qs_mlx_reduce_add(as_type<bfloat16_t>(v.z), total);
    total = qs_mlx_reduce_add(as_type<bfloat16_t>(v.w), total);
    return total;
}

// Exact MathOrder.mlx Sum/Mean non-contiguous column reduction (executes host `plan_kind` 3, 4, 5):
// - `plan_kind == 5` (`col_longcolumn`): `col_reduce_longcolumn` + 2nd-pass `col_reduce_looped<32, 32>`
//   dispatched as `(inner, outer, 1)` TGs of `(256, 1, 1)`.
// - `plan_kind == 4` (`col_2pass` pass 1): BN=32 coalesced multi-TG pass 1 dispatched as
//   `(ceilDiv(inner, 32), outer, outer_blocks)` TGs of `(1024, 1, 1)` writing `dst[o, b, i]`.
// - `plan_kind == 3` (`col_looped` / `col_2pass` pass 2): BN=32 coalesced `col_reduce_looped<32, 32>`
//   dispatched as `(ceilDiv(inner, 32), outer, 1)` TGs of `(1024, 1, 1)`; `op == 1` divides by `chunk_len`.
template <typename T>
inline void qs_reduce_mlx_col_impl(
    const device T* src,
    device T* dst,
    constant QsMlxReduceParams& p,
    uint3 tgid,
    uint lane,
    uint sgi,
    threadgroup T* tile) {
    const uint R = p.reduce_len;

    if (p.plan_kind == 5u) {
        const uint i = tgid.x;
        const uint o = tgid.y;
        if (i >= p.inner || o >= p.outer) return;
        const size_t base = size_t(o) * size_t(R) * size_t(p.inner) + size_t(i);
        const size_t step = size_t(p.inner);
        threadgroup T* ly_buf = tile;
        threadgroup T* inter = tile + 256u;
        const uint outer_blocks = p.outer_blocks;
        constexpr uint LY_COUNT = 32u;
        const size_t stride_r = size_t(LY_COUNT) * size_t(outer_blocks);
        for (uint bz = sgi; bz < outer_blocks; bz += 8u) {
            T total = T(0.0f);
            for (size_t r = size_t(bz) * size_t(LY_COUNT) + size_t(lane); r < size_t(R); r += stride_r) {
                total = qs_mlx_reduce_add(src[base + r * step], total);
            }
            ly_buf[sgi * 32u + lane] = total;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u) {
                T bz_tot = ly_buf[sgi * 32u];
                for (uint j = 1u; j < LY_COUNT; ++j) {
                    bz_tot = qs_mlx_reduce_add(bz_tot, ly_buf[sgi * 32u + j]);
                }
                inter[bz] = bz_tot;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi == 0u) {
            T acc = T(0.0f);
            for (uint bz = lane; bz < outer_blocks; bz += 32u) {
                acc = qs_mlx_reduce_add(inter[bz], acc);
            }
            T tot = qs_mlx_reduce_simd_sum(acc);
            if (lane == 0u) {
                if (p.op == 1u) {
                    tot = qs_mlx_reduce_mul(tot, qs_mlx_reduce_inv<T>(R));
                }
                dst[size_t(o) * size_t(p.inner) + size_t(i)] = tot;
            }
        }
        return;
    }

    const uint i0 = tgid.x * 32u;
    const uint o = tgid.y;
    if (o >= p.outer) return;
    const uint i = i0 + lane;
    const size_t base_o = size_t(o) * size_t(R) * size_t(p.inner);
    const size_t step = size_t(p.inner);

    if (p.plan_kind == 4u) {
        const uint b = tgid.z;
        if (b >= p.outer_blocks) return;
        T acc = T(0.0f);
        if (i < p.inner) {
            const device T* col_ptr = src + base_o + size_t(i);
            const size_t r_stride = size_t(p.outer_blocks) * 32ul;
            for (size_t r = size_t(sgi) + size_t(b) * 32ul; r < size_t(R); r += r_stride) {
                acc = qs_mlx_reduce_add(col_ptr[r * step], acc);
            }
        }
        tile[sgi * 33u + lane] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint i_out = i0 + sgi;
        if (i_out < p.inner) {
            const T blk = qs_mlx_reduce_simd_sum(tile[lane * 33u + sgi]);
            if (lane == 0u) {
                dst[(size_t(o) * size_t(p.outer_blocks) + size_t(b)) * size_t(p.inner) + size_t(i_out)] = blk;
            }
        }
    } else {
        T acc = T(0.0f);
        if (i < p.inner) {
            const device T* col_ptr = src + base_o + size_t(i);
            for (size_t r = size_t(sgi); r < size_t(R); r += 32ul) {
                acc = qs_mlx_reduce_add(col_ptr[r * step], acc);
            }
        }
        tile[sgi * 33u + lane] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint i_out = i0 + sgi;
        if (i_out < p.inner) {
            T tot = qs_mlx_reduce_simd_sum(tile[lane * 33u + sgi]);
            if (lane == 0u) {
                if (p.op == 1u) {
                    tot = qs_mlx_reduce_mul(tot, qs_mlx_reduce_inv<T>(p.chunk_len));
                }
                dst[size_t(o) * size_t(p.inner) + size_t(i_out)] = tot;
            }
        }
    }
}

template <typename T>
inline T qs_mlx_row_per_thread(
    const device T* row,
    uint blocks,
    uint extra,
    uint tid,
    uint lsize_x) {
    constexpr uint N_READS = 4u;
    const size_t stride = size_t(lsize_x) * size_t(N_READS);
    const device T* ptr = row + size_t(tid) * size_t(N_READS);
    const uint idx = tid * N_READS;
    T total = T(0.0f);
    if ((size_t(row) & (sizeof(T) * 4ul - 1ul)) == 0ul) {
        for (uint b = 0u; b < blocks; ++b) {
            total = qs_mlx_add4_aligned(ptr, total);
            ptr += stride;
        }
        if (idx + N_READS <= extra) {
            total = qs_mlx_add4_aligned(ptr, total);
        } else {
            for (uint j = 0u; idx + j < extra; ++j) {
                total = qs_mlx_reduce_add(ptr[j], total);
            }
        }
    } else {
        for (uint b = 0u; b < blocks; ++b) {
            for (uint j = 0u; j < N_READS; ++j) {
                total = qs_mlx_reduce_add(ptr[j], total);
            }
            ptr += stride;
        }
        if (idx + N_READS <= extra) {
            for (uint j = 0u; j < N_READS; ++j) {
                total = qs_mlx_reduce_add(ptr[j], total);
            }
        } else {
            for (uint j = 0u; idx + j < extra; ++j) {
                total = qs_mlx_reduce_add(ptr[j], total);
            }
        }
    }
    return total;
}

template <typename T>
inline T qs_mlx_row_chunk_reduce(
    const device T* row,
    uint blocks,
    uint extra,
    uint tid,
    uint lsize_x,
    uint lane,
    uint sgi,
    uint simds_per_tg,
    threadgroup T* shared_vals) {
    T total = qs_mlx_row_per_thread(row, blocks, extra, tid, lsize_x);
    total = qs_mlx_reduce_simd_sum(total);
    if (simds_per_tg > 1u) {
        if (lane == 0u) shared_vals[sgi] = total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const T v = (tid < simds_per_tg) ? shared_vals[tid] : T(0.0f);
        total = qs_mlx_reduce_simd_sum(v);
    }
    return total;
}

// Exact MathOrder.mlx Sum/Mean contiguous row reduction, 1D `all_reduce`, and 3D `{0, 2}` looped
// row reduction (executes host `plan_kind` 6, 7, 8, 9):
// - `plan_kind == 9` (`row_looped_nr`): Stock MLX `row_reduce_looped` over `[non_row, kept, row_len]`
//   (`outer_blocks = non_row`, `chunk_len = kept * row_len` stride).
// - `plan_kind == 8` (`all_2pass` pass 1): multi-threadgroup grid `(1, outer_blocks, 1)` where each
//   threadgroup `b = tgid.y` reduces its `chunk_len` slice of `src` and writes `dst[b]` (scratch).
// - `plan_kind == 6` (`row_chunk`) or `7` (`all_1pass` / `all_2pass` pass 2): each threadgroup
//   `o = tgid.y` reduces row `o` of length `reduce_len` and divides by `chunk_len` when `op == 1` (`mean`).
template <typename T>
inline void qs_reduce_mlx_row_impl(
    const device T* src,
    device T* dst,
    constant QsMlxReduceParams& p,
    uint2 tgid,
    uint tid,
    uint2 lsize,
    uint lane,
    uint sgi,
    uint simds_per_tg,
    threadgroup T* shared_vals) {
    if (p.plan_kind == 9u) {
        const uint o = tgid.y;
        if (o >= p.outer) return;
        const size_t row_stride = size_t(p.chunk_len);
        const device T* base_row = src + size_t(o) * size_t(p.reduce_len);
        T total = T(0.0f);
        for (uint nr = 0u; nr < p.outer_blocks; ++nr) {
            const T row_total = qs_mlx_row_per_thread(
                base_row + size_t(nr) * row_stride, p.blocks, p.extra, tid, lsize.x);
            total = qs_mlx_reduce_add(total, row_total);
        }
        total = qs_mlx_reduce_simd_sum(total);
        if (simds_per_tg > 1u) {
            if (lane == 0u) shared_vals[sgi] = total;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const T v = (tid < simds_per_tg) ? shared_vals[tid] : T(0.0f);
            total = qs_mlx_reduce_simd_sum(v);
        }
        if (tid == 0u) dst[o] = total;
        return;
    }
    if (p.plan_kind == 8u) {
        const uint b = tgid.y;
        if (b >= p.outer_blocks) return;
        const size_t R = size_t(p.reduce_len);
        const size_t row_size = size_t(p.chunk_len);
        const size_t start_idx = size_t(b) * row_size;
        uint c_blocks = p.blocks;
        uint c_extra = p.extra;
        if (start_idx + row_size > R) {
            const uint actual_row = (start_idx < R) ? uint(R - start_idx) : 0u;
            const uint stride = lsize.x * 4u;
            c_blocks = actual_row / stride;
            c_extra = actual_row - c_blocks * stride;
        }
        const T total = qs_mlx_row_chunk_reduce(
            src + start_idx, c_blocks, c_extra, tid, lsize.x, lane, sgi, simds_per_tg, shared_vals);
        if (tid == 0u) {
            dst[b] = total;
        }
        return;
    }

    const uint o = tgid.y;
    if (o >= p.outer) return;

    const device T* row = src + size_t(o) * size_t(p.reduce_len);
    T total = qs_mlx_row_chunk_reduce(
        row, p.blocks, p.extra, tid, lsize.x, lane, sgi, simds_per_tg, shared_vals);

    if (tid == 0u) {
        if (p.op == 1u) {
            const T inv = qs_mlx_reduce_inv<T>(p.chunk_len);
            total = qs_mlx_reduce_mul(total, inv);
        }
        dst[o] = total;
    }
}

kernel void qs_reduce_axis_mlx_small_bf16(
    const device bfloat16_t* src   [[buffer(0)]],
    device bfloat16_t* dst         [[buffer(1)]],
    constant QsMlxReduceParams& p  [[buffer(2)]],
    uint2 gid                      [[thread_position_in_grid]]) {
    qs_reduce_mlx_small_impl(src, dst, p, gid);
}

kernel void qs_reduce_axis_mlx_small_f32(
    const device float* src       [[buffer(0)]],
    device float* dst             [[buffer(1)]],
    constant QsMlxReduceParams& p [[buffer(2)]],
    uint2 gid                     [[thread_position_in_grid]]) {
    qs_reduce_mlx_small_impl(src, dst, p, gid);
}

kernel void qs_reduce_axis_mlx_col_bf16(
    const device bfloat16_t* src  [[buffer(0)]],
    device bfloat16_t* dst        [[buffer(1)]],
    constant QsMlxReduceParams& p [[buffer(2)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint sgi                      [[simdgroup_index_in_threadgroup]]) {
    threadgroup bfloat16_t tile[32 * 33];
    qs_reduce_mlx_col_impl(src, dst, p, tgid, lane, sgi, tile);
}

kernel void qs_reduce_axis_mlx_col_f32(
    const device float* src       [[buffer(0)]],
    device float* dst             [[buffer(1)]],
    constant QsMlxReduceParams& p [[buffer(2)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint sgi                      [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tile[32 * 33];
    qs_reduce_mlx_col_impl(src, dst, p, tgid, lane, sgi, tile);
}

kernel void qs_reduce_axis_mlx_row_bf16(
    const device bfloat16_t* src  [[buffer(0)]],
    device bfloat16_t* dst        [[buffer(1)]],
    constant QsMlxReduceParams& p [[buffer(2)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint2 lsize                   [[threads_per_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint sgi                      [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg             [[simdgroups_per_threadgroup]]) {
    threadgroup bfloat16_t shared_vals[32];
    qs_reduce_mlx_row_impl(src, dst, p, tgid, tid, lsize, lane, sgi, simds_per_tg, shared_vals);
}

kernel void qs_reduce_axis_mlx_row_f32(
    const device float* src       [[buffer(0)]],
    device float* dst             [[buffer(1)]],
    constant QsMlxReduceParams& p [[buffer(2)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint2 lsize                   [[threads_per_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint sgi                      [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg             [[simdgroups_per_threadgroup]]) {
    threadgroup float shared_vals[32];
    qs_reduce_mlx_row_impl(src, dst, p, tgid, tid, lsize, lane, sgi, simds_per_tg, shared_vals);
}

// Boolean All (`op == 5`) / Any (`op == 6`) reductions driven by the single-owner `stockMlxReducePlan`
// (zero separate block scheme). Uses `uchar4` vectorized loads on aligned contiguous rows and BN=32
// coalesced column tiling on strided reductions.
inline uint qs_bool_row_chunk_reduce(
    const device uchar* row,
    uint blocks,
    uint extra,
    uint op,
    uint tid,
    uint lsize_x,
    uint lane,
    uint sgi,
    uint simds_per_tg,
    threadgroup uint* shared_vals) {
    constexpr uint N_READS = 4u;
    const size_t stride = size_t(lsize_x) * size_t(N_READS);
    const device uchar* ptr = row + size_t(tid) * size_t(N_READS);
    const uint idx = tid * N_READS;
    const bool is_all = (op == 5u);
    uint acc = is_all ? 1u : 0u;
    if ((size_t(row) & 3ul) == 0ul) {
        if (is_all) {
            for (uint b = 0u; b < blocks; ++b) {
                const uchar4 v = *(const device uchar4*)ptr;
                if (v.x == 0u || v.y == 0u || v.z == 0u || v.w == 0u) acc = 0u;
                ptr += stride;
            }
            if (idx + N_READS <= extra) {
                const uchar4 v = *(const device uchar4*)ptr;
                if (v.x == 0u || v.y == 0u || v.z == 0u || v.w == 0u) acc = 0u;
            } else {
                for (uint j = 0u; idx + j < extra; ++j) {
                    if (ptr[j] == 0u) acc = 0u;
                }
            }
        } else {
            for (uint b = 0u; b < blocks; ++b) {
                const uchar4 v = *(const device uchar4*)ptr;
                if ((v.x | v.y | v.z | v.w) != 0u) acc = 1u;
                ptr += stride;
            }
            if (idx + N_READS <= extra) {
                const uchar4 v = *(const device uchar4*)ptr;
                if ((v.x | v.y | v.z | v.w) != 0u) acc = 1u;
            } else {
                for (uint j = 0u; idx + j < extra; ++j) {
                    if (ptr[j] != 0u) acc = 1u;
                }
            }
        }
    } else {
        if (is_all) {
            for (uint b = 0u; b < blocks; ++b) {
                for (uint j = 0u; j < N_READS; ++j) {
                    if (ptr[j] == 0u) acc = 0u;
                }
                ptr += stride;
            }
            for (uint j = 0u; j < N_READS && idx + j < extra; ++j) {
                if (ptr[j] == 0u) acc = 0u;
            }
        } else {
            for (uint b = 0u; b < blocks; ++b) {
                for (uint j = 0u; j < N_READS; ++j) {
                    if (ptr[j] != 0u) acc = 1u;
                }
                ptr += stride;
            }
            for (uint j = 0u; j < N_READS && idx + j < extra; ++j) {
                if (ptr[j] != 0u) acc = 1u;
            }
        }
    }
    acc = is_all ? simd_min(acc) : simd_max(acc);
    if (simds_per_tg > 1u) {
        if (lane == 0u) shared_vals[sgi] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint v = (tid < simds_per_tg) ? shared_vals[tid] : (is_all ? 1u : 0u);
        acc = is_all ? simd_min(v) : simd_max(v);
    }
    return acc;
}

kernel void qs_reduce_axis_bool_row(
    const device uchar* src       [[buffer(0)]],
    device uchar* dst             [[buffer(1)]],
    constant QsMlxReduceParams& p [[buffer(2)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint2 lsize                   [[threads_per_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint sgi                      [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg             [[simdgroups_per_threadgroup]]) {
    threadgroup uint shared_vals[32];
    if (p.plan_kind == 0u) {
        const uint o = tgid.y;
        if (o >= p.outer) return;
        if (tid == 0u) dst[o] = (src[o] != 0u) ? 1u : 0u;
        return;
    }
    if (p.plan_kind == 1u) {
        const uint o = tgid.y;
        if (o >= p.outer || tid != 0u) return;
        const device uchar* row = src + size_t(o) * size_t(p.reduce_len);
        if (p.op == 5u) {
            uchar acc = 1u;
            for (uint r = 0u; r < p.reduce_len; ++r) {
                if (row[r] == 0u) { acc = 0u; break; }
            }
            dst[o] = acc;
        } else {
            uchar acc = 0u;
            for (uint r = 0u; r < p.reduce_len; ++r) {
                if (row[r] != 0u) { acc = 1u; break; }
            }
            dst[o] = acc;
        }
        return;
    }
    if (p.plan_kind == 8u) {
        const uint b = tgid.y;
        if (b >= p.outer_blocks) return;
        const size_t R = size_t(p.reduce_len);
        const size_t row_size = size_t(p.chunk_len);
        const size_t start_idx = size_t(b) * row_size;
        uint c_blocks = p.blocks;
        uint c_extra = p.extra;
        if (start_idx + row_size > R) {
            const uint actual_row = (start_idx < R) ? uint(R - start_idx) : 0u;
            const uint stride = lsize.x * 4u;
            c_blocks = actual_row / stride;
            c_extra = actual_row - c_blocks * stride;
        }
        const uint tot = qs_bool_row_chunk_reduce(
            src + start_idx, c_blocks, c_extra, p.op, tid, lsize.x, lane, sgi, simds_per_tg, shared_vals);
        if (tid == 0u) dst[b] = uchar(tot);
        return;
    }
    const uint o = tgid.y;
    if (o >= p.outer) return;
    const device uchar* row = src + size_t(o) * size_t(p.reduce_len);
    const uint tot = qs_bool_row_chunk_reduce(
        row, p.blocks, p.extra, p.op, tid, lsize.x, lane, sgi, simds_per_tg, shared_vals);
    if (tid == 0u) dst[o] = uchar(tot);
}

kernel void qs_reduce_axis_bool_col(
    const device uchar* src       [[buffer(0)]],
    device uchar* dst             [[buffer(1)]],
    constant QsMlxReduceParams& p [[buffer(2)]],
    uint3 gid                     [[thread_position_in_grid]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint sgi                      [[simdgroup_index_in_threadgroup]]) {
    threadgroup uchar tile[32 * 33];
    const uint R = p.reduce_len;
    const bool is_all = (p.op == 5u);

    if (p.plan_kind == 0u || p.plan_kind == 2u) {
        const uint i = gid.x;
        const uint o = gid.y;
        if (i >= p.inner || o >= p.outer) return;
        const size_t base = size_t(o) * size_t(R) * size_t(p.inner) + size_t(i);
        const size_t step = size_t(p.inner);
        if (p.plan_kind == 0u) {
            dst[size_t(o) * size_t(p.inner) + size_t(i)] = (src[base] != 0u) ? 1u : 0u;
        } else if (is_all) {
            uchar acc = 1u;
            for (uint r = 0u; r < R; ++r) {
                if (src[base + size_t(r) * step] == 0u) { acc = 0u; break; }
            }
            dst[size_t(o) * size_t(p.inner) + size_t(i)] = acc;
        } else {
            uchar acc = 0u;
            for (uint r = 0u; r < R; ++r) {
                if (src[base + size_t(r) * step] != 0u) { acc = 1u; break; }
            }
            dst[size_t(o) * size_t(p.inner) + size_t(i)] = acc;
        }
        return;
    }

    if (p.plan_kind == 5u) {
        const uint i = tgid.x;
        const uint o = tgid.y;
        if (i >= p.inner || o >= p.outer) return;
        const size_t base = size_t(o) * size_t(R) * size_t(p.inner) + size_t(i);
        const size_t step = size_t(p.inner);
        uint acc = is_all ? 1u : 0u;
        const uint tid_l = sgi * 32u + lane;
        for (size_t r = size_t(tid_l); r < size_t(R); r += 256ul) {
            const uchar v = src[base + r * step];
            if (is_all) { if (v == 0u) acc = 0u; }
            else { if (v != 0u) acc = 1u; }
        }
        acc = is_all ? simd_min(acc) : simd_max(acc);
        if (lane == 0u) tile[sgi] = uchar(acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi == 0u) {
            const uint v = (lane < 8u) ? uint(tile[lane]) : (is_all ? 1u : 0u);
            const uint tot = is_all ? simd_min(v) : simd_max(v);
            if (lane == 0u) dst[size_t(o) * size_t(p.inner) + size_t(i)] = uchar(tot);
        }
        return;
    }

    const uint i0 = tgid.x * 32u;
    const uint o = tgid.y;
    if (o >= p.outer) return;
    const uint i = i0 + lane;
    const size_t base_o = size_t(o) * size_t(R) * size_t(p.inner);
    const size_t step = size_t(p.inner);

    if (p.plan_kind == 4u) {
        const uint b = tgid.z;
        if (b >= p.outer_blocks) return;
        uchar acc = is_all ? 1u : 0u;
        if (i < p.inner) {
            const device uchar* col_ptr = src + base_o + size_t(i);
            const size_t r_stride = size_t(p.outer_blocks) * 32ul;
            if (is_all) {
                for (size_t r = size_t(sgi) + size_t(b) * 32ul; r < size_t(R); r += r_stride) {
                    if (col_ptr[r * step] == 0u) { acc = 0u; break; }
                }
            } else {
                for (size_t r = size_t(sgi) + size_t(b) * 32ul; r < size_t(R); r += r_stride) {
                    if (col_ptr[r * step] != 0u) { acc = 1u; break; }
                }
            }
        }
        tile[sgi * 33u + lane] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint i_out = i0 + sgi;
        if (i_out < p.inner) {
            const uint v = uint(tile[lane * 33u + sgi]);
            const uint blk = is_all ? simd_min(v) : simd_max(v);
            if (lane == 0u) {
                dst[(size_t(o) * size_t(p.outer_blocks) + size_t(b)) * size_t(p.inner) + size_t(i_out)] = uchar(blk);
            }
        }
    } else {
        uchar acc = is_all ? 1u : 0u;
        if (i < p.inner) {
            const device uchar* col_ptr = src + base_o + size_t(i);
            if (is_all) {
                for (size_t r = size_t(sgi); r < size_t(R); r += 32ul) {
                    if (col_ptr[r * step] == 0u) { acc = 0u; break; }
                }
            } else {
                for (size_t r = size_t(sgi); r < size_t(R); r += 32ul) {
                    if (col_ptr[r * step] != 0u) { acc = 1u; break; }
                }
            }
        }
        tile[sgi * 33u + lane] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint i_out = i0 + sgi;
        if (i_out < p.inner) {
            const uint v = uint(tile[lane * 33u + sgi]);
            const uint tot = is_all ? simd_min(v) : simd_max(v);
            if (lane == 0u) {
                dst[size_t(o) * size_t(p.inner) + size_t(i_out)] = uchar(tot);
            }
        }
    }
}

// Fast simdgroup + multi-TG 2-pass ArgMax (tie-break: lowest index wins) driven by `stockMlxReducePlan`.
struct QsArgmaxParams {
    uint outer;
    uint reduce_len;
    uint inner;
    uint outer_blocks;
    uint chunk_len;
    uint blocks;
    uint extra;
};

template <typename V>
inline void qs_argmax_combine(thread V& bv, thread uint& bi, V ov, uint oi) {
    if (oi != 0xFFFFFFFFu) {
        if (bi == 0xFFFFFFFFu || ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
}

template <>
inline void qs_argmax_combine<float>(thread float& bv, thread uint& bi, float ov, uint oi) {
    if (oi != 0xFFFFFFFFu) {
        if (bi == 0xFFFFFFFFu || qs_argmax_better_mlx(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
}

inline void qs_argmax_fast_step_f32(float ov, uint oi, thread float& bv, thread uint& bi, thread uint& max_mag) {
    max_mag = metal::max(max_mag, as_type<uint>(ov) & 0x7FFFFFFFu);
    if (bi == 0xFFFFFFFFu || ov > bv) {
        bv = ov;
        bi = oi;
    }
}

inline void qs_argmax_fast_step_bf16(ushort raw, uint oi, thread float& bv, thread uint& bi, thread ushort& max_mag) {
    max_mag = metal::max(max_mag, ushort(raw & 0x7FFFu));
    const float ov = float(as_type<bfloat16_t>(raw));
    if (bi == 0xFFFFFFFFu || ov > bv) {
        bv = ov;
        bi = oi;
    }
}

template <typename V>
inline void qs_argmax_simd_reduce(thread V& bv, thread uint& bi, uint lane) {
    for (ushort delta = 16u; delta > 0u; delta >>= 1) {
        const V ov = simd_shuffle_down(bv, delta);
        const uint oi = simd_shuffle_down(bi, delta);
        if (lane + uint(delta) < 32u) {
            qs_argmax_combine(bv, bi, ov, oi);
        }
    }
}

template <typename V>
inline void qs_argmax_tg_reduce(
    thread V& bv,
    thread uint& bi,
    V init_v,
    uint lane,
    uint sgi,
    uint simds_per_tg,
    threadgroup V* sh_v,
    threadgroup uint* sh_i) {
    qs_argmax_simd_reduce(bv, bi, lane);
    if (simds_per_tg > 1u) {
        if (lane == 0u) {
            sh_v[sgi] = bv;
            sh_i[sgi] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi == 0u) {
            bv = (lane < simds_per_tg) ? sh_v[lane] : init_v;
            bi = (lane < simds_per_tg) ? sh_i[lane] : 0xFFFFFFFFu;
            qs_argmax_simd_reduce(bv, bi, lane);
        }
    }
}

inline void qs_argmax_scan4_f32_fast(const device float* ptr, uint base_idx, thread float& bv, thread uint& bi, thread uint& max_mag) {
    const float4 v = *(const device float4*)ptr;
    qs_argmax_fast_step_f32(v.x, base_idx, bv, bi, max_mag);
    qs_argmax_fast_step_f32(v.y, base_idx + 1u, bv, bi, max_mag);
    qs_argmax_fast_step_f32(v.z, base_idx + 2u, bv, bi, max_mag);
    qs_argmax_fast_step_f32(v.w, base_idx + 3u, bv, bi, max_mag);
}

inline void qs_argmax_scan4_bf16_fast(const device bfloat16_t* ptr, uint base_idx, thread float& bv, thread uint& bi, thread ushort& max_mag) {
    const ushort4 v = *(const device ushort4*)ptr;
    qs_argmax_fast_step_bf16(v.x, base_idx, bv, bi, max_mag);
    qs_argmax_fast_step_bf16(v.y, base_idx + 1u, bv, bi, max_mag);
    qs_argmax_fast_step_bf16(v.z, base_idx + 2u, bv, bi, max_mag);
    qs_argmax_fast_step_bf16(v.w, base_idx + 3u, bv, bi, max_mag);
}

inline void qs_argmax_scan4_i32(const device int* ptr, uint base_idx, thread int& bv, thread uint& bi) {
    const int4 v = *(const device int4*)ptr;
    qs_argmax_combine(bv, bi, v.x, base_idx);
    qs_argmax_combine(bv, bi, v.y, base_idx + 1u);
    qs_argmax_combine(bv, bi, v.z, base_idx + 2u);
    qs_argmax_combine(bv, bi, v.w, base_idx + 3u);
}

template <typename T, typename V>
inline void qs_argmax_scan_chunk(
    const device T* row,
    uint start_idx,
    uint blocks,
    uint extra,
    uint tid,
    uint lsize_x,
    thread V& bv,
    thread uint& bi);

template <>
inline void qs_argmax_scan_chunk<float, float>(
    const device float* row,
    uint start_idx,
    uint blocks,
    uint extra,
    uint tid,
    uint lsize_x,
    thread float& bv,
    thread uint& bi) {
    const uint stride = lsize_x * 4u;
    uint idx = tid * 4u;
    uint max_mag = 0u;
    if ((size_t(row) & 15ul) == 0ul) {
        for (uint b = 0u; b < blocks; ++b) {
            qs_argmax_scan4_f32_fast(row + idx, start_idx + idx, bv, bi, max_mag);
            idx += stride;
        }
        const uint tail_off = tid * 4u;
        if (tail_off + 4u <= extra) {
            qs_argmax_scan4_f32_fast(row + idx, start_idx + idx, bv, bi, max_mag);
        } else {
            for (uint j = 0u; tail_off + j < extra; ++j) {
                qs_argmax_fast_step_f32(row[idx + j], start_idx + idx + j, bv, bi, max_mag);
            }
        }
    } else {
        for (uint b = 0u; b < blocks; ++b) {
            for (uint j = 0u; j < 4u; ++j) {
                qs_argmax_fast_step_f32(row[idx + j], start_idx + idx + j, bv, bi, max_mag);
            }
            idx += stride;
        }
        const uint tail_off = tid * 4u;
        for (uint j = 0u; j < 4u && tail_off + j < extra; ++j) {
            qs_argmax_fast_step_f32(row[idx + j], start_idx + idx + j, bv, bi, max_mag);
        }
    }
    if (max_mag > 0x7F800000u) {
        bv = -INFINITY;
        bi = 0xFFFFFFFFu;
        idx = tid * 4u;
        for (uint b = 0u; b < blocks; ++b) {
            for (uint j = 0u; j < 4u; ++j) {
                qs_argmax_combine<float>(bv, bi, row[idx + j], start_idx + idx + j);
            }
            idx += stride;
        }
        const uint tail_off = tid * 4u;
        for (uint j = 0u; j < 4u && tail_off + j < extra; ++j) {
            qs_argmax_combine<float>(bv, bi, row[idx + j], start_idx + idx + j);
        }
    }
}

template <>
inline void qs_argmax_scan_chunk<bfloat16_t, float>(
    const device bfloat16_t* row,
    uint start_idx,
    uint blocks,
    uint extra,
    uint tid,
    uint lsize_x,
    thread float& bv,
    thread uint& bi) {
    const uint stride = lsize_x * 4u;
    uint idx = tid * 4u;
    ushort max_mag = 0u;
    if ((size_t(row) & 7ul) == 0ul) {
        for (uint b = 0u; b < blocks; ++b) {
            qs_argmax_scan4_bf16_fast(row + idx, start_idx + idx, bv, bi, max_mag);
            idx += stride;
        }
        const uint tail_off = tid * 4u;
        if (tail_off + 4u <= extra) {
            qs_argmax_scan4_bf16_fast(row + idx, start_idx + idx, bv, bi, max_mag);
        } else {
            for (uint j = 0u; tail_off + j < extra; ++j) {
                qs_argmax_fast_step_bf16(as_type<ushort>(row[idx + j]), start_idx + idx + j, bv, bi, max_mag);
            }
        }
    } else {
        for (uint b = 0u; b < blocks; ++b) {
            for (uint j = 0u; j < 4u; ++j) {
                qs_argmax_fast_step_bf16(as_type<ushort>(row[idx + j]), start_idx + idx + j, bv, bi, max_mag);
            }
            idx += stride;
        }
        const uint tail_off = tid * 4u;
        for (uint j = 0u; j < 4u && tail_off + j < extra; ++j) {
            qs_argmax_fast_step_bf16(as_type<ushort>(row[idx + j]), start_idx + idx + j, bv, bi, max_mag);
        }
    }
    if (max_mag > 0x7F80u) {
        bv = -INFINITY;
        bi = 0xFFFFFFFFu;
        idx = tid * 4u;
        for (uint b = 0u; b < blocks; ++b) {
            for (uint j = 0u; j < 4u; ++j) {
                qs_argmax_combine<float>(bv, bi, float(row[idx + j]), start_idx + idx + j);
            }
            idx += stride;
        }
        const uint tail_off = tid * 4u;
        for (uint j = 0u; j < 4u && tail_off + j < extra; ++j) {
            qs_argmax_combine<float>(bv, bi, float(row[idx + j]), start_idx + idx + j);
        }
    }
}

template <>
inline void qs_argmax_scan_chunk<int, int>(
    const device int* row,
    uint start_idx,
    uint blocks,
    uint extra,
    uint tid,
    uint lsize_x,
    thread int& bv,
    thread uint& bi) {
    const uint stride = lsize_x * 4u;
    uint idx = tid * 4u;
    if ((size_t(row) & 15ul) == 0ul) {
        for (uint b = 0u; b < blocks; ++b) {
            qs_argmax_scan4_i32(row + idx, start_idx + idx, bv, bi);
            idx += stride;
        }
        const uint tail_off = tid * 4u;
        if (tail_off + 4u <= extra) {
            qs_argmax_scan4_i32(row + idx, start_idx + idx, bv, bi);
        } else {
            for (uint j = 0u; tail_off + j < extra; ++j) {
                qs_argmax_combine(bv, bi, row[idx + j], start_idx + idx + j);
            }
        }
    } else {
        for (uint b = 0u; b < blocks; ++b) {
            for (uint j = 0u; j < 4u; ++j) {
                qs_argmax_combine(bv, bi, row[idx + j], start_idx + idx + j);
            }
            idx += stride;
        }
        const uint tail_off = tid * 4u;
        for (uint j = 0u; j < 4u && tail_off + j < extra; ++j) {
            qs_argmax_combine(bv, bi, row[idx + j], start_idx + idx + j);
        }
    }
}

template <typename T, typename V>
inline void qs_argmax_1p_impl(
    const device T* src,
    device uint* dst,
    constant QsArgmaxParams& p,
    V init_v,
    uint2 tgid,
    uint tid,
    uint2 lsize,
    uint lane,
    uint sgi,
    uint simds_per_tg,
    threadgroup V* sh_v,
    threadgroup uint* sh_i) {
    const uint inn = tgid.x;
    const uint o = tgid.y;
    if (inn >= p.inner || o >= p.outer) return;
    V bv = init_v;
    uint bi = 0xFFFFFFFFu;
    if (p.inner == 1u) {
        const device T* row = src + size_t(o) * size_t(p.reduce_len);
        qs_argmax_scan_chunk<T, V>(row, 0u, p.blocks, p.extra, tid, lsize.x, bv, bi);
    } else {
        const size_t base = size_t(o) * size_t(p.reduce_len) * size_t(p.inner) + size_t(inn);
        const size_t step = size_t(p.inner);
        for (uint k = tid; k < p.reduce_len; k += lsize.x) {
            qs_argmax_combine(bv, bi, V(src[base + size_t(k) * step]), k);
        }
    }
    qs_argmax_tg_reduce(bv, bi, init_v, lane, sgi, simds_per_tg, sh_v, sh_i);
    if (tid == 0u) {
        dst[size_t(o) * size_t(p.inner) + size_t(inn)] = (bi == 0xFFFFFFFFu) ? 0u : bi;
    }
}

template <typename T, typename V>
inline void qs_argmax_p1_impl(
    const device T* src,
    device uint* scratch,
    constant QsArgmaxParams& p,
    V init_v,
    uint3 tgid,
    uint tid,
    uint3 lsize,
    uint lane,
    uint sgi,
    uint simds_per_tg,
    threadgroup V* sh_v,
    threadgroup uint* sh_i) {
    const uint o = tgid.y;
    const uint b = tgid.z;
    if (o >= p.outer || b >= p.outer_blocks) return;
    const size_t R = size_t(p.reduce_len);
    const size_t row_size = size_t(p.chunk_len);
    const size_t start_idx = size_t(b) * row_size;
    uint c_blocks = p.blocks;
    uint c_extra = p.extra;
    if (start_idx + row_size > R) {
        const uint actual_row = (start_idx < R) ? uint(R - start_idx) : 0u;
        const uint stride = lsize.x * 4u;
        c_blocks = actual_row / stride;
        c_extra = actual_row - c_blocks * stride;
    }
    V bv = init_v;
    uint bi = 0xFFFFFFFFu;
    if (start_idx < R) {
        const device T* row = src + size_t(o) * R + start_idx;
        qs_argmax_scan_chunk<T, V>(row, uint(start_idx), c_blocks, c_extra, tid, lsize.x, bv, bi);
    }
    qs_argmax_tg_reduce(bv, bi, init_v, lane, sgi, simds_per_tg, sh_v, sh_i);
    if (tid == 0u) {
        const size_t total_slots = size_t(p.outer) * size_t(p.outer_blocks);
        const size_t slot = size_t(o) * size_t(p.outer_blocks) + size_t(b);
        scratch[slot] = as_type<uint>(bv);
        scratch[total_slots + slot] = bi;
    }
}

template <typename V>
inline void qs_argmax_p2_impl(
    const device uint* scratch,
    device uint* dst,
    constant QsArgmaxParams& p,
    V init_v,
    uint2 tgid,
    uint tid,
    uint2 lsize,
    uint lane,
    uint sgi,
    uint simds_per_tg,
    threadgroup V* sh_v,
    threadgroup uint* sh_i) {
    const uint o = tgid.y;
    if (o >= p.outer) return;
    const size_t total_slots = size_t(p.outer) * size_t(p.outer_blocks);
    const size_t row_off = size_t(o) * size_t(p.outer_blocks);
    V bv = init_v;
    uint bi = 0xFFFFFFFFu;
    for (uint k = tid; k < p.outer_blocks; k += lsize.x) {
        const V ov = as_type<V>(scratch[row_off + size_t(k)]);
        const uint oi = scratch[total_slots + row_off + size_t(k)];
        qs_argmax_combine(bv, bi, ov, oi);
    }
    qs_argmax_tg_reduce(bv, bi, init_v, lane, sgi, simds_per_tg, sh_v, sh_i);
    if (tid == 0u) {
        dst[o] = (bi == 0xFFFFFFFFu) ? 0u : bi;
    }
}

kernel void qs_argmax_axis_1p_f32(
    const device float* src      [[buffer(0)]],
    device uint* dst             [[buffer(1)]],
    constant QsArgmaxParams& p   [[buffer(2)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint2 lsize                  [[threads_per_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgi                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg            [[simdgroups_per_threadgroup]]) {
    threadgroup float sh_v[32];
    threadgroup uint sh_i[32];
    qs_argmax_1p_impl<float, float>(src, dst, p, -INFINITY, tgid, tid, lsize, lane, sgi, simds_per_tg, sh_v, sh_i);
}

kernel void qs_argmax_axis_1p_bf16(
    const device bfloat16_t* src [[buffer(0)]],
    device uint* dst             [[buffer(1)]],
    constant QsArgmaxParams& p   [[buffer(2)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint2 lsize                  [[threads_per_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgi                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg            [[simdgroups_per_threadgroup]]) {
    threadgroup float sh_v[32];
    threadgroup uint sh_i[32];
    qs_argmax_1p_impl<bfloat16_t, float>(src, dst, p, -INFINITY, tgid, tid, lsize, lane, sgi, simds_per_tg, sh_v, sh_i);
}

kernel void qs_argmax_axis_1p_i32(
    const device int* src        [[buffer(0)]],
    device uint* dst             [[buffer(1)]],
    constant QsArgmaxParams& p   [[buffer(2)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint2 lsize                  [[threads_per_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgi                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg            [[simdgroups_per_threadgroup]]) {
    threadgroup int sh_v[32];
    threadgroup uint sh_i[32];
    qs_argmax_1p_impl<int, int>(src, dst, p, metal::numeric_limits<int>::min(), tgid, tid, lsize, lane, sgi, simds_per_tg, sh_v, sh_i);
}

kernel void qs_argmax_axis_p1_f32(
    const device float* src      [[buffer(0)]],
    device uint* scratch         [[buffer(1)]],
    constant QsArgmaxParams& p   [[buffer(2)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint3 lsize                  [[threads_per_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgi                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg            [[simdgroups_per_threadgroup]]) {
    threadgroup float sh_v[32];
    threadgroup uint sh_i[32];
    qs_argmax_p1_impl<float, float>(src, scratch, p, -INFINITY, tgid, tid, lsize, lane, sgi, simds_per_tg, sh_v, sh_i);
}

kernel void qs_argmax_axis_p1_bf16(
    const device bfloat16_t* src [[buffer(0)]],
    device uint* scratch         [[buffer(1)]],
    constant QsArgmaxParams& p   [[buffer(2)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint3 lsize                  [[threads_per_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgi                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg            [[simdgroups_per_threadgroup]]) {
    threadgroup float sh_v[32];
    threadgroup uint sh_i[32];
    qs_argmax_p1_impl<bfloat16_t, float>(src, scratch, p, -INFINITY, tgid, tid, lsize, lane, sgi, simds_per_tg, sh_v, sh_i);
}

kernel void qs_argmax_axis_p1_i32(
    const device int* src        [[buffer(0)]],
    device uint* scratch         [[buffer(1)]],
    constant QsArgmaxParams& p   [[buffer(2)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint3 lsize                  [[threads_per_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgi                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg            [[simdgroups_per_threadgroup]]) {
    threadgroup int sh_v[32];
    threadgroup uint sh_i[32];
    qs_argmax_p1_impl<int, int>(src, scratch, p, metal::numeric_limits<int>::min(), tgid, tid, lsize, lane, sgi, simds_per_tg, sh_v, sh_i);
}

kernel void qs_argmax_axis_p2_f32(
    const device uint* scratch   [[buffer(0)]],
    device uint* dst             [[buffer(1)]],
    constant QsArgmaxParams& p   [[buffer(2)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint2 lsize                  [[threads_per_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgi                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg            [[simdgroups_per_threadgroup]]) {
    threadgroup float sh_v[32];
    threadgroup uint sh_i[32];
    qs_argmax_p2_impl<float>(scratch, dst, p, -INFINITY, tgid, tid, lsize, lane, sgi, simds_per_tg, sh_v, sh_i);
}

kernel void qs_argmax_axis_p2_i32(
    const device uint* scratch   [[buffer(0)]],
    device uint* dst             [[buffer(1)]],
    constant QsArgmaxParams& p   [[buffer(2)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint2 lsize                  [[threads_per_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgi                     [[simdgroup_index_in_threadgroup]],
    uint simds_per_tg            [[simdgroups_per_threadgroup]]) {
    threadgroup int sh_v[32];
    threadgroup uint sh_i[32];
    qs_argmax_p2_impl<int>(scratch, dst, p, metal::numeric_limits<int>::min(), tgid, tid, lsize, lane, sgi, simds_per_tg, sh_v, sh_i);
}

kernel void qs_reduce_axis_bf16_to_f32(
    const device bfloat16_t* src [[buffer(0)]],
    device float* dst            [[buffer(1)]],
    constant QsReduceParams& p   [[buffer(2)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgi                     [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sg_buf[8];
    qs_reduce_tree_float_impl(src, dst, p, tgid, tid, lane, sgi, sg_buf);
}

kernel void qs_reduce_axis_f32(
    const device float* src    [[buffer(0)]],
    device float* dst          [[buffer(1)]],
    constant QsReduceParams& p [[buffer(2)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sgi                   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sg_buf[8];
    qs_reduce_tree_float_impl(src, dst, p, tgid, tid, lane, sgi, sg_buf);
}

kernel void qs_reduce_axis_i32(
    const device int* src      [[buffer(0)]],
    device int* dst            [[buffer(1)]],
    constant QsReduceParams& p [[buffer(2)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sgi                   [[simdgroup_index_in_threadgroup]]) {
    const uint i = tgid.x;
    const uint o = tgid.y;
    if (i >= p.inner || o >= p.outer) return;

    const size_t base = size_t(o) * size_t(p.reduce_len) * size_t(p.inner) + size_t(i);
    const size_t step = size_t(p.inner);
    const uint R = p.reduce_len;

    threadgroup int sg_buf[8];
    if (p.op <= 1u) {
        int acc = 0;
        for (uint r = tid; r < R; r += 256u) acc += src[base + size_t(r) * step];
        const int sg = simd_sum(acc);
        if (lane == 0u) sg_buf[sgi] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            int64_t tot = 0;
            for (uint s = 0; s < 8u; ++s) tot += int64_t(sg_buf[s]);
            dst[size_t(o) * size_t(p.inner) + size_t(i)] = (p.op == 1u) ? int(tot / int64_t(R)) : int(tot);
        }
    } else if (p.op == 2u) {
        int acc = metal::numeric_limits<int>::min();
        for (uint r = tid; r < R; r += 256u) acc = metal::max(acc, src[base + size_t(r) * step]);
        const int sg = simd_max(acc);
        if (lane == 0u) sg_buf[sgi] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            int tot = sg_buf[0];
            for (uint s = 1u; s < 8u; ++s) tot = metal::max(tot, sg_buf[s]);
            dst[size_t(o) * size_t(p.inner) + size_t(i)] = tot;
        }
    } else {
        int acc = metal::numeric_limits<int>::max();
        for (uint r = tid; r < R; r += 256u) acc = metal::min(acc, src[base + size_t(r) * step]);
        const int sg = simd_min(acc);
        if (lane == 0u) sg_buf[sgi] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            int tot = sg_buf[0];
            for (uint s = 1u; s < 8u; ++s) tot = metal::min(tot, sg_buf[s]);
            dst[size_t(o) * size_t(p.inner) + size_t(i)] = tot;
        }
    }
}

template <typename InT, typename OutT>
inline void qs_softmax_small_impl(
    const device InT* src,
    device OutT* dst,
    constant QsReduceParams& p,
    uint2 gid) {
    const uint i = gid.x;
    const uint o = gid.y;
    if (i >= p.inner || o >= p.outer) return;

    const size_t base = size_t(o) * size_t(p.reduce_len) * size_t(p.inner) + size_t(i);
    const size_t step = size_t(p.inner);
    const uint R = p.reduce_len;

    float m = -metal::numeric_limits<float>::max();
    for (uint r = 0; r < R; ++r) {
        m = qs_fmax_mlx_ge(m, float(src[base + size_t(r) * step]));
    }
    float s = 0.0f;
    for (uint r = 0; r < R; ++r) {
        s += metal::exp(float(src[base + size_t(r) * step]) - m);
    }
    const float inv_s = 1.0f / s;
    for (uint r = 0; r < R; ++r) {
        const float w = metal::exp(float(src[base + size_t(r) * step]) - m) * inv_s;
        dst[base + size_t(r) * step] = OutT(w);
    }
}

template <typename InT, typename OutT>
inline void qs_softmax_tree_impl(
    const device InT* src,
    device OutT* dst,
    constant QsReduceParams& p,
    uint2 tgid,
    uint tid,
    uint lane,
    uint sgi,
    threadgroup float* sg_buf) {
    const uint i = tgid.x;
    const uint o = tgid.y;
    if (i >= p.inner || o >= p.outer) return;

    const size_t base = size_t(o) * size_t(p.reduce_len) * size_t(p.inner) + size_t(i);
    const size_t step = size_t(p.inner);
    const uint R = p.reduce_len;

    float acc_m = -metal::numeric_limits<float>::max();
    for (uint r = tid; r < R; r += 256u) {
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
    for (uint r = tid; r < R; r += 256u) {
        acc_s += metal::exp(float(src[base + size_t(r) * step]) - m_tot);
    }
    const float sg_s = simd_sum(acc_s);
    if (lane == 0u) sg_buf[sgi] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint s = 0; s < 8u; ++s) tot += sg_buf[s];
        sg_buf[0] = 1.0f / tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_s = sg_buf[0];

    for (uint r = tid; r < R; r += 256u) {
        const float w = metal::exp(float(src[base + size_t(r) * step]) - m_tot) * inv_s;
        dst[base + size_t(r) * step] = OutT(w);
    }
}

kernel void qs_softmax_axis_small_bf16(
    const device bfloat16_t* src [[buffer(0)]],
    device bfloat16_t* dst       [[buffer(1)]],
    constant QsReduceParams& p   [[buffer(2)]],
    uint2 gid                    [[thread_position_in_grid]]) {
    qs_softmax_small_impl(src, dst, p, gid);
}

kernel void qs_softmax_axis_small_bf16_to_f32(
    const device bfloat16_t* src [[buffer(0)]],
    device float* dst            [[buffer(1)]],
    constant QsReduceParams& p   [[buffer(2)]],
    uint2 gid                    [[thread_position_in_grid]]) {
    qs_softmax_small_impl(src, dst, p, gid);
}

kernel void qs_softmax_axis_small_f32(
    const device float* src    [[buffer(0)]],
    device float* dst          [[buffer(1)]],
    constant QsReduceParams& p [[buffer(2)]],
    uint2 gid                  [[thread_position_in_grid]]) {
    qs_softmax_small_impl(src, dst, p, gid);
}

kernel void qs_softmax_axis_bf16(
    const device bfloat16_t* src [[buffer(0)]],
    device bfloat16_t* dst       [[buffer(1)]],
    constant QsReduceParams& p   [[buffer(2)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgi                     [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sg_buf[8];
    qs_softmax_tree_impl(src, dst, p, tgid, tid, lane, sgi, sg_buf);
}

kernel void qs_softmax_axis_bf16_to_f32(
    const device bfloat16_t* src [[buffer(0)]],
    device float* dst            [[buffer(1)]],
    constant QsReduceParams& p   [[buffer(2)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgi                     [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sg_buf[8];
    qs_softmax_tree_impl(src, dst, p, tgid, tid, lane, sgi, sg_buf);
}

kernel void qs_softmax_axis_f32(
    const device float* src    [[buffer(0)]],
    device float* dst          [[buffer(1)]],
    constant QsReduceParams& p [[buffer(2)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sgi                   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sg_buf[8];
    qs_softmax_tree_impl(src, dst, p, tgid, tid, lane, sgi, sg_buf);
}

// Exact MathOrder.mlx Softmax (`qs_softmax_mlx_precise_bf16`, `qs_softmax_mlx_bf16`):
// Matches Stock MLX `softmax.h:1-190` (`N_READS=4`, `metal::fast::exp`, single-row block pass
// when `p.op == 0 && R <= 4 * lsize`, looped online max+normalizer otherwise; `precise` uses
// AccT=float, non-precise uses AccT=bfloat16_t).
// Grid: (outer, 1, 1), TG: mlxThreadgroupThreads(pso, R, 4, 4096, 32, MLX_LOCAL_REDUCE_MAX_THREADS).
template<typename T>
inline void qs_softmax_mlx_precise(
    const device T* src,
    device T* dst,
    constant QsReduceParams& p,
    uint gid,
    uint lid,
    uint lsize,
    uint lane,
    uint sgi, threadgroup float* local_max, threadgroup float* local_normalizer) {
    if (gid >= p.outer) return;
    const uint R = p.reduce_len;

    if (p.op == 0u && R <= 4u * lsize) {
        const device T* row_in = src + size_t(gid) * size_t(R) + size_t(lid) * 4ul;
        float ld[4];
        if (lid * 4u + 4u <= R) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) ld[i] = float(row_in[i]);
        } else {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                ld[i] = ((lid * 4u + uint(i)) < R) ? float(row_in[i]) : -INFINITY;
            }
        }
        if (sgi == 0u) {
            local_max[lane] = -INFINITY;
            local_normalizer[lane] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float maxval = -metal::numeric_limits<float>::max();
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) maxval = (maxval < ld[i]) ? ld[i] : maxval;
        maxval = simd_max(maxval);
        if (lane == 0u) local_max[sgi] = maxval;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi == 0u) {
            maxval = simd_max(local_max[lane]);
            if (lane == 0u) local_max[0] = maxval;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        maxval = local_max[0];

        float normalizer = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const float exp_x = metal::fast::exp(ld[i] - maxval);
            ld[i] = exp_x;
            normalizer += exp_x;
        }
        normalizer = simd_sum(normalizer);
        if (lane == 0u) local_normalizer[sgi] = normalizer;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi == 0u) {
            normalizer = simd_sum(local_normalizer[lane]);
            if (lane == 0u) local_normalizer[0] = normalizer;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        normalizer = 1.0f / local_normalizer[0];

        device T* row_out = dst + size_t(gid) * size_t(R) + size_t(lid) * 4ul;
        if (lid * 4u + 4u <= R) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) row_out[i] = T(ld[i] * normalizer);
        } else {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                if ((lid * 4u + uint(i)) < R) row_out[i] = T(ld[i] * normalizer);
            }
        }
        return;
    }

    // Looped path for p.op != 0u or R > 4u * lsize matching Stock MLX `softmax_looped` (`softmax.h:101-190`).
    const device T* row_in = src + size_t(gid) * size_t(R);
    device T* row_out = dst + size_t(gid) * size_t(R);
    if (sgi == 0u) {
        local_max[lane] = -INFINITY;
        local_normalizer[lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint chunk = 4u * lsize;
    const uint n_iters = (R + chunk - 1u) / chunk;
    float prevmax;
    float maxval = -metal::numeric_limits<float>::max();
    float normalizer = 0.0f;
    for (uint r = 0u; r < n_iters; ++r) {
        const uint offset = r * chunk + lid * 4u;
        float vals[4];
        if (offset + 4u <= R) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) vals[i] = float(row_in[offset + uint(i)]);
        } else {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                vals[i] = (offset + uint(i) < R) ? float(row_in[offset + uint(i)]) : -INFINITY;
            }
        }
        prevmax = maxval;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) maxval = (maxval < vals[i]) ? vals[i] : maxval;
        normalizer *= metal::fast::exp(prevmax - maxval);
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) normalizer += metal::fast::exp(vals[i] - maxval);
    }

    prevmax = maxval;
    maxval = simd_max(maxval);
    normalizer *= metal::fast::exp(prevmax - maxval);
    normalizer = simd_sum(normalizer);

    prevmax = maxval;
    if (lane == 0u) local_max[sgi] = maxval;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maxval = simd_max(local_max[lane]);
    normalizer *= metal::fast::exp(prevmax - maxval);
    if (lane == 0u) local_normalizer[sgi] = normalizer;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    normalizer = simd_sum(local_normalizer[lane]);
    normalizer = 1.0f / normalizer;

    for (uint r = 0u; r < n_iters; ++r) {
        const uint offset = r * chunk + lid * 4u;
        if (offset + 4u <= R) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                row_out[offset + uint(i)] = T(metal::fast::exp(float(row_in[offset + uint(i)]) - maxval) * normalizer);
            }
        } else {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                if (offset + uint(i) < R) {
                    row_out[offset + uint(i)] = T(metal::fast::exp(float(row_in[offset + uint(i)]) - maxval) * normalizer);
                }
            }
        }
    }
}

kernel void qs_softmax_mlx_precise_bf16(
    const device bfloat16_t* src [[buffer(0)]],
    device bfloat16_t* dst       [[buffer(1)]],
    constant QsReduceParams& p   [[buffer(2)]],
    uint gid                     [[threadgroup_position_in_grid]],
    uint lid                     [[thread_position_in_threadgroup]],
    uint lsize                   [[threads_per_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgi                     [[simdgroup_index_in_threadgroup]]) {
    threadgroup float maxima[32], sums[32];
    qs_softmax_mlx_precise(src,dst,p,gid,lid,lsize,lane,sgi,maxima,sums);
}

kernel void qs_softmax_mlx_precise_f32(
    const device float* src [[buffer(0)]],
    device float* dst       [[buffer(1)]],
    constant QsReduceParams& p   [[buffer(2)]],
    uint gid                     [[threadgroup_position_in_grid]],
    uint lid                     [[thread_position_in_threadgroup]],
    uint lsize                   [[threads_per_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgi                     [[simdgroup_index_in_threadgroup]]) {
    threadgroup float maxima[32], sums[32];
    qs_softmax_mlx_precise(src,dst,p,gid,lid,lsize,lane,sgi,maxima,sums);
}

kernel void qs_softmax_mlx_bf16(
    const device bfloat16_t* src [[buffer(0)]],
    device bfloat16_t* dst       [[buffer(1)]],
    constant QsReduceParams& p   [[buffer(2)]],
    uint gid                     [[threadgroup_position_in_grid]],
    uint lid                     [[thread_position_in_threadgroup]],
    uint lsize                   [[threads_per_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgi                     [[simdgroup_index_in_threadgroup]]) {
    if (gid >= p.outer) return;
    const uint R = p.reduce_len;

    const bfloat16_t bf_neg_inf = bfloat16_t(-INFINITY);
    const bfloat16_t bf_finite_min = as_type<bfloat16_t>(ushort(0xff7fu));

    threadgroup bfloat16_t local_max[32];
    threadgroup bfloat16_t local_normalizer[32];

    if (p.op == 0u && R <= 4u * lsize) {
        const device bfloat16_t* row_in = src + size_t(gid) * size_t(R) + size_t(lid) * 4ul;
        bfloat16_t ld[4];
        if (lid * 4u + 4u <= R) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) ld[i] = row_in[i];
        } else {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                ld[i] = ((lid * 4u + uint(i)) < R) ? row_in[i] : bf_neg_inf;
            }
        }
        if (sgi == 0u) {
            local_max[lane] = bf_neg_inf;
            local_normalizer[lane] = bfloat16_t(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bfloat16_t maxval = bf_finite_min;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) maxval = (maxval < ld[i]) ? ld[i] : maxval;
        maxval = bfloat16_t(simd_max(float(maxval)));
        if (lane == 0u) local_max[sgi] = maxval;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi == 0u) {
            maxval = bfloat16_t(simd_max(float(local_max[lane])));
            if (lane == 0u) local_max[0] = maxval;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        maxval = local_max[0];

        bfloat16_t normalizer = bfloat16_t(0.0f);
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const bfloat16_t diff = bfloat16_t(float(ld[i]) - float(maxval));
            const bfloat16_t exp_x = bfloat16_t(metal::fast::exp(float(diff)));
            ld[i] = exp_x;
            normalizer = bfloat16_t(float(normalizer) + float(exp_x));
        }
        normalizer = bfloat16_t(simd_sum(float(normalizer)));
        if (lane == 0u) local_normalizer[sgi] = normalizer;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi == 0u) {
            normalizer = bfloat16_t(simd_sum(float(local_normalizer[lane])));
            if (lane == 0u) local_normalizer[0] = normalizer;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        normalizer = bfloat16_t(1.0f / float(local_normalizer[0]));

        device bfloat16_t* row_out = dst + size_t(gid) * size_t(R) + size_t(lid) * 4ul;
        if (lid * 4u + 4u <= R) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) row_out[i] = bfloat16_t(float(ld[i]) * float(normalizer));
        } else {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                if ((lid * 4u + uint(i)) < R) row_out[i] = bfloat16_t(float(ld[i]) * float(normalizer));
            }
        }
        return;
    }

    const device bfloat16_t* row_in = src + size_t(gid) * size_t(R);
    device bfloat16_t* row_out = dst + size_t(gid) * size_t(R);
    if (sgi == 0u) {
        local_max[lane] = bf_neg_inf;
        local_normalizer[lane] = bfloat16_t(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint chunk = 4u * lsize;
    const uint n_iters = (R + chunk - 1u) / chunk;
    bfloat16_t prevmax;
    bfloat16_t maxval = bf_finite_min;
    bfloat16_t normalizer = bfloat16_t(0.0f);
    for (uint r = 0u; r < n_iters; ++r) {
        const uint offset = r * chunk + lid * 4u;
        bfloat16_t vals[4];
        if (offset + 4u <= R) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) vals[i] = row_in[offset + uint(i)];
        } else {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                vals[i] = (offset + uint(i) < R) ? row_in[offset + uint(i)] : bf_neg_inf;
            }
        }
        prevmax = maxval;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) maxval = (maxval < vals[i]) ? vals[i] : maxval;
        const bfloat16_t decay = bfloat16_t(metal::fast::exp(float(bfloat16_t(float(prevmax) - float(maxval)))));
        normalizer = bfloat16_t(float(normalizer) * float(decay));
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const bfloat16_t ex = bfloat16_t(metal::fast::exp(float(bfloat16_t(float(vals[i]) - float(maxval)))));
            normalizer = bfloat16_t(float(normalizer) + float(ex));
        }
    }

    prevmax = maxval;
    maxval = bfloat16_t(simd_max(float(maxval)));
    normalizer = bfloat16_t(float(normalizer) * float(bfloat16_t(metal::fast::exp(float(bfloat16_t(float(prevmax) - float(maxval)))))));
    normalizer = bfloat16_t(simd_sum(float(normalizer)));

    prevmax = maxval;
    if (lane == 0u) local_max[sgi] = maxval;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maxval = bfloat16_t(simd_max(float(local_max[lane])));
    normalizer = bfloat16_t(float(normalizer) * float(bfloat16_t(metal::fast::exp(float(bfloat16_t(float(prevmax) - float(maxval)))))));
    if (lane == 0u) local_normalizer[sgi] = normalizer;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    normalizer = bfloat16_t(simd_sum(float(local_normalizer[lane])));
    normalizer = bfloat16_t(1.0f / float(normalizer));

    for (uint r = 0u; r < n_iters; ++r) {
        const uint offset = r * chunk + lid * 4u;
        if (offset + 4u <= R) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                const bfloat16_t ex = bfloat16_t(metal::fast::exp(float(bfloat16_t(float(row_in[offset + uint(i)]) - float(maxval)))));
                row_out[offset + uint(i)] = bfloat16_t(float(ex) * float(normalizer));
            }
        } else {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                if (offset + uint(i) < R) {
                    const bfloat16_t ex = bfloat16_t(metal::fast::exp(float(bfloat16_t(float(row_in[offset + uint(i)]) - float(maxval)))));
                    row_out[offset + uint(i)] = bfloat16_t(float(ex) * float(normalizer));
                }
            }
        }
    }
}

// ============================================================================
// Stock MLX 0.33.0 block_logsumexp (axis_size <= 4096) & looped_logsumexp (axis_size > 4096)
// Mirrors mlx/backend/metal/kernels/logsumexp.h: N_READS = 4, AccT = float,
// single-pass online max + normalizer rescaling for wide rows (e.g. 248,320-entry logits).
// ============================================================================

template <typename T>
inline void qs_logsumexp_block_impl(
    const device T* in,
    device T* out,
    uint n_rows,
    uint axis_size,
    uint gid,
    uint lid,
    uint lane,
    uint sgi,
    threadgroup float* local_max,
    threadgroup float* local_normalizer) {
    if (gid >= n_rows) return;

    const device T* row = in + size_t(gid) * size_t(axis_size) + size_t(lid) * 4ul;
    float ld[4];
    if (lid * 4u + 4u <= axis_size) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) ld[i] = float(row[i]);
    } else {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            ld[i] = ((lid * 4u + uint(i)) < axis_size) ? float(row[i]) : -INFINITY;
        }
    }
    if (sgi == 0u) {
        local_max[lane] = -INFINITY;
        local_normalizer[lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float maxval = -3.402823466e+38f;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
        maxval = (maxval < ld[i]) ? ld[i] : maxval;
    }
    maxval = simd_max(maxval);
    if (lane == 0u) local_max[sgi] = maxval;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0u) {
        maxval = simd_max(local_max[lane]);
        if (lane == 0u) local_max[0] = maxval;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maxval = local_max[0];

    float normalizer = 0.0f;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
        normalizer += metal::fast::exp(ld[i] - maxval);
    }
    normalizer = simd_sum(normalizer);
    if (lane == 0u) local_normalizer[sgi] = normalizer;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0u) {
        normalizer = simd_sum(local_normalizer[lane]);
        if (lane == 0u) {
            out[gid] = metal::isinf(maxval) ? T(maxval) : T(metal::precise::log(normalizer) + maxval);
        }
    }
}

template <typename T>
inline void qs_logsumexp_looped_impl(
    const device T* in,
    device T* out,
    uint n_rows,
    uint axis_size,
    uint gid,
    uint lid,
    uint lsize,
    uint lane,
    uint sgi,
    threadgroup float* local_max,
    threadgroup float* local_normalizer) {
    if (gid >= n_rows) return;

    const device T* row = in + size_t(gid) * size_t(axis_size);
    if (sgi == 0u) {
        local_max[lane] = -INFINITY;
        local_normalizer[lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint chunk = 4u * lsize;
    const uint n_iters = (axis_size + chunk - 1u) / chunk;
    float prevmax;
    float maxval = -3.402823466e+38f;
    float normalizer = 0.0f;
    for (uint r = 0u; r < n_iters; ++r) {
        const uint offset = r * chunk + lid * 4u;
        float vals[4];
        if (offset + 4u <= axis_size) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) vals[i] = float(row[offset + uint(i)]);
        } else {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                vals[i] = (offset + uint(i) < axis_size) ? float(row[offset + uint(i)]) : -INFINITY;
            }
        }
        prevmax = maxval;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            maxval = (maxval < vals[i]) ? vals[i] : maxval;
        }
        normalizer *= metal::fast::exp(prevmax - maxval);
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            normalizer += metal::fast::exp(vals[i] - maxval);
        }
    }

    prevmax = maxval;
    maxval = simd_max(maxval);
    normalizer *= metal::fast::exp(prevmax - maxval);
    normalizer = simd_sum(normalizer);

    prevmax = maxval;
    if (lane == 0u) local_max[sgi] = maxval;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maxval = simd_max(local_max[lane]);
    normalizer *= metal::fast::exp(prevmax - maxval);
    if (lane == 0u) local_normalizer[sgi] = normalizer;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    normalizer = simd_sum(local_normalizer[lane]);

    if (lid == 0u) {
        out[gid] = metal::isinf(maxval) ? T(maxval) : T(metal::precise::log(normalizer) + maxval);
    }
}

kernel void qs_logsumexp_block_f32(
    const device float* src      [[buffer(0)]],
    device float* dst            [[buffer(1)]],
    constant QsReduceParams& p   [[buffer(2)]],
    uint gid                     [[threadgroup_position_in_grid]],
    uint lid                     [[thread_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgi                     [[simdgroup_index_in_threadgroup]]) {
    threadgroup float local_max[32];
    threadgroup float local_normalizer[32];
    qs_logsumexp_block_impl<float>(src, dst, p.outer, p.reduce_len, gid, lid, lane, sgi, local_max, local_normalizer);
}

kernel void qs_logsumexp_block_bf16(
    const device bfloat16_t* src [[buffer(0)]],
    device bfloat16_t* dst       [[buffer(1)]],
    constant QsReduceParams& p   [[buffer(2)]],
    uint gid                     [[threadgroup_position_in_grid]],
    uint lid                     [[thread_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgi                     [[simdgroup_index_in_threadgroup]]) {
    threadgroup float local_max[32];
    threadgroup float local_normalizer[32];
    qs_logsumexp_block_impl<bfloat16_t>(src, dst, p.outer, p.reduce_len, gid, lid, lane, sgi, local_max, local_normalizer);
}

kernel void qs_logsumexp_block_f16(
    const device half* src       [[buffer(0)]],
    device half* dst             [[buffer(1)]],
    constant QsReduceParams& p   [[buffer(2)]],
    uint gid                     [[threadgroup_position_in_grid]],
    uint lid                     [[thread_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgi                     [[simdgroup_index_in_threadgroup]]) {
    threadgroup float local_max[32];
    threadgroup float local_normalizer[32];
    qs_logsumexp_block_impl<half>(src, dst, p.outer, p.reduce_len, gid, lid, lane, sgi, local_max, local_normalizer);
}

kernel void qs_logsumexp_looped_f32(
    const device float* src      [[buffer(0)]],
    device float* dst            [[buffer(1)]],
    constant QsReduceParams& p   [[buffer(2)]],
    uint gid                     [[threadgroup_position_in_grid]],
    uint lid                     [[thread_index_in_threadgroup]],
    uint lsize                   [[threads_per_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgi                     [[simdgroup_index_in_threadgroup]]) {
    threadgroup float local_max[32];
    threadgroup float local_normalizer[32];
    qs_logsumexp_looped_impl<float>(src, dst, p.outer, p.reduce_len, gid, lid, lsize, lane, sgi, local_max, local_normalizer);
}

kernel void qs_logsumexp_looped_bf16(
    const device bfloat16_t* src [[buffer(0)]],
    device bfloat16_t* dst       [[buffer(1)]],
    constant QsReduceParams& p   [[buffer(2)]],
    uint gid                     [[threadgroup_position_in_grid]],
    uint lid                     [[thread_index_in_threadgroup]],
    uint lsize                   [[threads_per_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgi                     [[simdgroup_index_in_threadgroup]]) {
    threadgroup float local_max[32];
    threadgroup float local_normalizer[32];
    qs_logsumexp_looped_impl<bfloat16_t>(src, dst, p.outer, p.reduce_len, gid, lid, lsize, lane, sgi, local_max, local_normalizer);
}

kernel void qs_logsumexp_looped_f16(
    const device half* src       [[buffer(0)]],
    device half* dst             [[buffer(1)]],
    constant QsReduceParams& p   [[buffer(2)]],
    uint gid                     [[threadgroup_position_in_grid]],
    uint lid                     [[thread_index_in_threadgroup]],
    uint lsize                   [[threads_per_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgi                     [[simdgroup_index_in_threadgroup]]) {
    threadgroup float local_max[32];
    threadgroup float local_normalizer[32];
    qs_logsumexp_looped_impl<half>(src, dst, p.outer, p.reduce_len, gid, lid, lsize, lane, sgi, local_max, local_normalizer);
}

