// SPDX-License-Identifier: Apache-2.0
// Single-owner MathOrder.mlx BF16 GEMV / dot kernels
// (migrated verbatim from src/metal/qs_ops.metal).
#include "qs_kernel.h"
#include <metal_stdlib>
#include <metal_math>
#include <metal_simdgroup>

using namespace metal;

typedef bfloat bfloat16_t;
typedef half float16_t;

struct QsGemmParams {
    uint M;
    uint N;
    uint K;
    uint _pad;
};

// ---------------------------------------------------------------------------
// 3d. Exact MathOrder.mlx BF16 GEMV/GEMM (`qs_bf16_mlx_gemv_nt_*`, `qs_bf16_mlx_gemv_nn_bf16`)
//     Compiled with MathMode.precise, ZERO explicit metal::fma, matching Stock MLX `gemv.h`:
//     - `qs_bf16_mlx_gemv_nt_m1_bf16`: matches `GEMVKernel` (sn=32, tn=4, simd_shuffle_down)
//     - `qs_bf16_mlx_gemv_nn_bf16`: matches `GEMVTKernel` (SM=8, SN=4, TM=4, simd_shuffle_down(16,8,4))
// ---------------------------------------------------------------------------
kernel void qs_bf16_mlx_gemv_nt_m1_bf16(
    const device bfloat16_t* x [[buffer(0)]], // [M, K]
    const device bfloat16_t* w [[buffer(1)]], // [N, K]
    device bfloat16_t* y       [[buffer(2)]], // [M, N]
    constant QsGemmParams& p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sgi                   [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    const uint m = tgid.x;
    const uint out_row = tgid.y * 4u + sgi;
    if (m >= p.M) return;

    const uint safe_row = min(out_row, p.N - 1u);
    const device bfloat16_t* x_row = x + size_t(m) * size_t(p.K);
    const device bfloat16_t* w_row = w + size_t(safe_row) * size_t(p.K);

    const uint n_iter = p.K / 128u;
    const uint last_iter = n_iter * 128u;
    const uint leftover = p.K - last_iter;

    float acc = 0.0f;
    uint bn = lane * 4u;
    for (uint it = 0u; it < n_iter; ++it) {
        #pragma clang loop unroll(full)
        for (uint tn = 0u; tn < 4u; ++tn) {
            acc += float(w_row[bn + tn]) * float(x_row[bn + tn]);
        }
        bn += 128u;
    }
    if (leftover > 0u) {
        #pragma clang loop unroll(full)
        for (uint tn = 0u; tn < 4u; ++tn) {
            if (bn + tn < p.K) {
                acc += float(w_row[bn + tn]) * float(x_row[bn + tn]);
            }
        }
    }

    acc += simd_shuffle_down(acc, 16);
    acc += simd_shuffle_down(acc, 8);
    acc += simd_shuffle_down(acc, 4);
    acc += simd_shuffle_down(acc, 2);
    acc += simd_shuffle_down(acc, 1);

    if (lane == 0u && out_row < p.N) {
        y[size_t(m) * size_t(p.N) + size_t(out_row)] = bfloat16_t(acc);
    }
}

// Exact MathOrder.mlx BF16 NN GEMV (`Y[M, N] = X[M, K] @ W[K, N]`):
// Matches Stock MLX `GEMVTKernel` (SM=8, SN=4, TM=4, non-FMA, simd_shuffle_down(16,8,4)),
// reading each W[k, col] once across up to 4 rows of X.
// Grid: (ceil(M / 4), ceil(N / 16), 1), TG: (128, 1, 1).
kernel void qs_bf16_mlx_gemv_nn_bf16(
    const device bfloat16_t* x [[buffer(0)]], // [M, K]
    const device bfloat16_t* w [[buffer(1)]], // [K, N]
    device bfloat16_t* y       [[buffer(2)]], // [M, N]
    constant QsGemmParams& p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sgi                   [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    const uint m0 = tgid.x * 4u;
    const uint thrM = lane >> 2; // 0..7
    const uint thrN = lane & 3u; // 0..3
    const uint col = tgid.y * 16u + sgi * 4u + thrN;
    if (m0 >= p.M) return;

    const uint safe_col = min(col, p.N - 1u);
    const uint m_len = min(4u, p.M - m0);
    const size_t stride_k = size_t(p.K);
    const size_t stride_n = size_t(p.N);

    const device bfloat16_t* x_r0 = x + size_t(m0) * stride_k;
    const device bfloat16_t* x_r1 = x + size_t(min(m0 + 1u, p.M - 1u)) * stride_k;
    const device bfloat16_t* x_r2 = x + size_t(min(m0 + 2u, p.M - 1u)) * stride_k;
    const device bfloat16_t* x_r3 = x + size_t(min(m0 + 3u, p.M - 1u)) * stride_k;
    const device bfloat16_t* w_col = w + size_t(safe_col);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    const uint n_iter = p.K / 32u;
    const uint last_iter = n_iter * 32u;
    const uint leftover = p.K - last_iter;

    uint bm = thrM * 4u;
    for (uint it = 0u; it < n_iter; ++it) {
        const float w0 = float(w_col[size_t(bm + 0u) * stride_n]);
        const float w1 = float(w_col[size_t(bm + 1u) * stride_n]);
        const float w2 = float(w_col[size_t(bm + 2u) * stride_n]);
        const float w3 = float(w_col[size_t(bm + 3u) * stride_n]);

        acc0 += float(x_r0[bm + 0u]) * w0;
        acc0 += float(x_r0[bm + 1u]) * w1;
        acc0 += float(x_r0[bm + 2u]) * w2;
        acc0 += float(x_r0[bm + 3u]) * w3;
        if (m_len > 1u) {
            acc1 += float(x_r1[bm + 0u]) * w0;
            acc1 += float(x_r1[bm + 1u]) * w1;
            acc1 += float(x_r1[bm + 2u]) * w2;
            acc1 += float(x_r1[bm + 3u]) * w3;
        }
        if (m_len > 2u) {
            acc2 += float(x_r2[bm + 0u]) * w0;
            acc2 += float(x_r2[bm + 1u]) * w1;
            acc2 += float(x_r2[bm + 2u]) * w2;
            acc2 += float(x_r2[bm + 3u]) * w3;
        }
        if (m_len > 3u) {
            acc3 += float(x_r3[bm + 0u]) * w0;
            acc3 += float(x_r3[bm + 1u]) * w1;
            acc3 += float(x_r3[bm + 2u]) * w2;
            acc3 += float(x_r3[bm + 3u]) * w3;
        }
        bm += 32u;
    }
    if (leftover > 0u) {
        for (uint tm = 0u; tm < 4u && bm + tm < p.K; ++tm) {
            const float wv = float(w_col[size_t(bm + tm) * stride_n]);
            acc0 += float(x_r0[bm + tm]) * wv;
            if (m_len > 1u) acc1 += float(x_r1[bm + tm]) * wv;
            if (m_len > 2u) acc2 += float(x_r2[bm + tm]) * wv;
            if (m_len > 3u) acc3 += float(x_r3[bm + tm]) * wv;
        }
    }

    acc0 += simd_shuffle_down(acc0, 16);
    acc0 += simd_shuffle_down(acc0, 8);
    acc0 += simd_shuffle_down(acc0, 4);
    if (thrM == 0u && col < p.N) {
        y[size_t(m0 + 0u) * stride_n + size_t(col)] = bfloat16_t(acc0);
    }
    if (m_len > 1u) {
        acc1 += simd_shuffle_down(acc1, 16);
        acc1 += simd_shuffle_down(acc1, 8);
        acc1 += simd_shuffle_down(acc1, 4);
        if (thrM == 0u && col < p.N) {
            y[size_t(m0 + 1u) * stride_n + size_t(col)] = bfloat16_t(acc1);
        }
    }
    if (m_len > 2u) {
        acc2 += simd_shuffle_down(acc2, 16);
        acc2 += simd_shuffle_down(acc2, 8);
        acc2 += simd_shuffle_down(acc2, 4);
        if (thrM == 0u && col < p.N) {
            y[size_t(m0 + 2u) * stride_n + size_t(col)] = bfloat16_t(acc2);
        }
    }
    if (m_len > 3u) {
        acc3 += simd_shuffle_down(acc3, 16);
        acc3 += simd_shuffle_down(acc3, 8);
        acc3 += simd_shuffle_down(acc3, 4);
        if (thrM == 0u && col < p.N) {
            y[size_t(m0 + 3u) * stride_n + size_t(col)] = bfloat16_t(acc3);
        }
    }
}

// ---------------------------------------------------------------------------
// 3e. Exact Stock MLX 0.33.0 BF16 `dot_product`, Batched `GemvWide`,
//     `GEMVKernel` (all 7 variants), and `GEMVTKernel` (all 7 variants).
//     Compiled with MathMode.precise, ZERO explicit metal::fma.
// ---------------------------------------------------------------------------
#define QS_OPS_INSTANTIATE(name, func, ...) \
    template [[host_name(name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;

struct QsMlxDotParams {
    int K;
    int _pad;
};

// Exact port of Stock MLX `dot_product_<T>_it32_tg512_sg16` (`kernels/dot.h:14-68`).
// Grid: (1, 1, 1), TG: (512, 1, 1).
template <typename T>
[[kernel]] void qs_mlx_dot_product_impl(
    const device T* a [[buffer(0)]],
    const device T* b [[buffer(1)]],
    device T* out     [[buffer(2)]],
    constant QsMlxDotParams& p [[buffer(3)]],
    uint tid                   [[thread_position_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]]) {
    constexpr int ITEMS_PER_THREAD = 32;
    constexpr int TG_SIZE = 512;
    constexpr uint SIMD_GROUPS = 16u;
    constexpr int VEC = 16 / int(sizeof(T)); // 8 for bf16/f16, 4 for f32
    constexpr ulong al_mask = ulong(sizeof(vec<T, 4>) - 1);

    const int n = p.K;
    const int threads = (n + ITEMS_PER_THREAD - 1) / ITEMS_PER_THREAD;
    const int blocks = max(1, (threads + TG_SIZE - 1) / TG_SIZE);
    const bool al = ((reinterpret_cast<ulong>(a) & al_mask) == 0ul) &&
                    ((reinterpret_cast<ulong>(b) & al_mask) == 0ul);

    threadgroup float smem[SIMD_GROUPS];
    float total = 0.0f;

    for (int blk = 0; blk < blocks; ++blk) {
        const int start = (blk * TG_SIZE + int(simd_id) * 32) * ITEMS_PER_THREAD + int(lane) * VEC;
        float4 c = float4(0.0f);

        #pragma clang loop unroll(full)
        for (int i = 0; i < ITEMS_PER_THREAD; i += VEC) {
            const int idx = start + i * ITEMS_PER_THREAD;
            if (idx + VEC <= n) {
                if (al) {
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < VEC; j += 4) {
                        c += float4(*reinterpret_cast<const device vec<T, 4>*>(a + idx + j)) *
                             float4(*reinterpret_cast<const device vec<T, 4>*>(b + idx + j));
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < VEC; j += 4) {
                        const float4 va = float4(float(a[idx + j + 0]), float(a[idx + j + 1]),
                                                 float(a[idx + j + 2]), float(a[idx + j + 3]));
                        const float4 vb = float4(float(b[idx + j + 0]), float(b[idx + j + 1]),
                                                 float(b[idx + j + 2]), float(b[idx + j + 3]));
                        c += va * vb;
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                for (int j = 0; j < VEC; ++j) {
                    const int nidx = idx + j;
                    if (nidx < n) {
                        c[j & 3] += float(a[nidx]) * float(b[nidx]);
                    }
                }
            }
        }

        float sum = c[0] + c[1] + c[2] + c[3];
        sum = simd_sum(sum);
        if (lane == 0u) {
            smem[simd_id] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < SIMD_GROUPS) {
            sum = smem[tid];
            sum = simd_sum(sum);
            if (tid == 0u) {
                total = (blk == 0) ? sum : (total + sum);
            }
        }
        if (blocks > 1) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid == 0u) {
        out[0] = static_cast<T>(total);
    }
}

QS_OPS_INSTANTIATE("qs_bf16_mlx_dot_product_bf16", qs_mlx_dot_product_impl, bfloat16_t)
QS_OPS_INSTANTIATE("qs_f32_mlx_dot_product_f32", qs_mlx_dot_product_impl, float)
QS_OPS_INSTANTIATE("qs_f16_mlx_dot_product_f16", qs_mlx_dot_product_impl, float16_t)

struct QsMlxGemvWideParams {
    int M;
    int N;
    int K;
    int mat_ld;
    int vec_ld;
    int _pad;
    int64_t vec_batch_stride;
    int64_t mat_batch_stride;
    int64_t out_batch_stride;
};

// Exact port of Stock MLX `gemv_wide` (`kernels/gemv.h:782-965`) with full batching support.
template <typename T, int VECS_PER_TG, int K_LANES>
[[kernel, max_total_threads_per_threadgroup((K_LANES / 8) * 32)]] void qs_mlx_gemv_wide_impl(
    const device T* mat    [[buffer(0)]], // [..., N, K]
    const device T* in_vec [[buffer(1)]], // [..., M, K]
    device T* out_vec      [[buffer(2)]], // [..., M, N]
    constant QsMlxGemvWideParams& p [[buffer(3)]],
    uint3 tid                       [[threadgroup_position_in_grid]],
    uint3 tgpg                      [[threadgroups_per_grid]],
    uint simd_gid                   [[simdgroup_index_in_threadgroup]],
    uint simd_lid                   [[thread_index_in_simdgroup]]) {
    constexpr int UNROLL = 8;
    constexpr int NUM_SG = K_LANES / 8;
    constexpr int ROWS_PER_SG = 32 / K_LANES;
    constexpr int ROWS_PER_TG = ROWS_PER_SG * NUM_SG;

    in_vec += int64_t(tid.z) * p.vec_batch_stride;
    mat += int64_t(tid.z) * p.mat_batch_stride;
    out_vec += int64_t(tid.z) * p.out_batch_stride;

    const short k_lane = short(simd_lid % uint(K_LANES));
    const short sg_row = short(simd_lid / uint(K_LANES));
    const int out_row = int(tid.y) * ROWS_PER_TG + ROWS_PER_SG * int(simd_gid) + int(sg_row);

    const int row = min(out_row, p.N - 1);
    const device T* wrow = mat + int64_t(row) * int64_t(p.mat_ld);
    const device vec<T, 4>* w4 = reinterpret_cast<const device vec<T, 4>*>(wrow);
    const int n_v4 = p.K / 4;
    const int n_main = n_v4 - n_v4 % (K_LANES * UNROLL);

    const device vec<T, 4>* x4 = reinterpret_cast<const device vec<T, 4>*>(in_vec);
    const int64_t x_ld4 = int64_t(p.vec_ld / 4);
    const int n_chunks = (p.M + VECS_PER_TG - 1) / VECS_PER_TG;

    for (int chunk = int(tid.x); chunk < n_chunks; chunk += int(tgpg.x)) {
        const int vec0 = chunk * VECS_PER_TG;

        int64_t x_off4[VECS_PER_TG];
        #pragma clang loop unroll(full)
        for (int v = 0; v < VECS_PER_TG; ++v) {
            x_off4[v] = int64_t(min(vec0 + v, p.M - 1)) * x_ld4;
        }

        float result[VECS_PER_TG];
        #pragma clang loop unroll(full)
        for (int v = 0; v < VECS_PER_TG; ++v) {
            result[v] = 0.0f;
        }

        for (int base = 0; base < n_main; base += K_LANES * UNROLL) {
            // Stage bf16 weights as bf16 (64 B = 16 regs vs 128 B float4) to eliminate 64 B private stack spill
            // while executing the exact 0-ULP identical bf16->fp32 dot & accumulation order.
            vec<T, 4> wb[UNROLL];
            const device vec<T, 4>* wbase = w4 + base + int(k_lane);
            #pragma clang loop unroll(full)
            for (int i = 0; i < UNROLL; ++i) {
                wb[i] = wbase[i * K_LANES];
            }
            #pragma clang loop unroll(full)
            for (int v = 0; v < VECS_PER_TG; ++v) {
                const device vec<T, 4>* xv = x4 + x_off4[v] + int64_t(base + int(k_lane));
                float acc = 0.0f;
                #pragma clang loop unroll(full)
                for (int i = 0; i < UNROLL; ++i) {
                    acc += metal::dot(float4(wb[i]), float4(xv[i * K_LANES]));
                }
                result[v] += acc;
            }
        }
        for (int idx = n_main + int(k_lane); idx < n_v4; idx += K_LANES) {
            const float4 wf = float4(w4[idx]);
            #pragma clang loop unroll(full)
            for (int v = 0; v < VECS_PER_TG; ++v) {
                result[v] += metal::dot(wf, float4(x4[x_off4[v] + int64_t(idx)]));
            }
        }

        #pragma clang loop unroll(full)
        for (int v = 0; v < VECS_PER_TG; ++v) {
            #pragma clang loop unroll(full)
            for (ushort off = K_LANES / 2; off >= 1; off >>= 1) {
                result[v] += simd_shuffle_down(result[v], off);
            }
        }

        if (k_lane == 0 && out_row < p.N) {
            #pragma clang loop unroll(full)
            for (int v = 0; v < VECS_PER_TG; ++v) {
                if (vec0 + v < p.M) {
                    const int64_t out_idx = int64_t(vec0 + v) * int64_t(p.N) + int64_t(out_row);
                    out_vec[out_idx] = static_cast<T>(result[v]);
                }
            }
        }
    }
}

QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_wide_nv3_kl16_bf16", qs_mlx_gemv_wide_impl, bfloat16_t, 3, 16)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_wide_nv4_kl16_bf16", qs_mlx_gemv_wide_impl, bfloat16_t, 4, 16)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_wide_nv5_kl16_bf16", qs_mlx_gemv_wide_impl, bfloat16_t, 5, 16)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_wide_nv2_kl32_bf16", qs_mlx_gemv_wide_impl, bfloat16_t, 2, 32)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_wide_nv3_kl32_bf16", qs_mlx_gemv_wide_impl, bfloat16_t, 3, 32)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_wide_nv4_kl32_bf16", qs_mlx_gemv_wide_impl, bfloat16_t, 4, 32)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_wide_nv5_kl32_bf16", qs_mlx_gemv_wide_impl, bfloat16_t, 5, 32)
QS_OPS_INSTANTIATE("qs_f32_mlx_gemv_wide_nv3_kl16_f32", qs_mlx_gemv_wide_impl, float, 3, 16)
QS_OPS_INSTANTIATE("qs_f32_mlx_gemv_wide_nv4_kl16_f32", qs_mlx_gemv_wide_impl, float, 4, 16)
QS_OPS_INSTANTIATE("qs_f32_mlx_gemv_wide_nv2_kl32_f32", qs_mlx_gemv_wide_impl, float, 2, 32)
QS_OPS_INSTANTIATE("qs_f32_mlx_gemv_wide_nv3_kl32_f32", qs_mlx_gemv_wide_impl, float, 3, 32)
QS_OPS_INSTANTIATE("qs_f32_mlx_gemv_wide_nv4_kl32_f32", qs_mlx_gemv_wide_impl, float, 4, 32)

struct QsMlxGemvParams {
    int in_vec_size;
    int out_vec_size;
    int mat_ld;
    int bias_stride;
    int64_t vec_batch_stride;
    int64_t mat_batch_stride;
    int64_t out_batch_stride;
    int64_t c_batch_stride;
    float alpha;
    float beta;
    uint do_axpby;
    uint _pad;
};

// Exact port of Stock MLX `GEMVKernel` (`kernels/gemv.h:29-248`), with uniform TG barrier and optional axpby.
template <typename T, int BM, int BN, int SM, int SN, int TM, int TN>
[[kernel, max_total_threads_per_threadgroup(BM * BN * 32)]] void qs_mlx_gemv_impl(
    const device T* mat    [[buffer(0)]],
    const device T* in_vec [[buffer(1)]],
    device T* out_vec      [[buffer(2)]],
    constant QsMlxGemvParams& p [[buffer(3)]],
    const device T* bias   [[buffer(4)]],
    uint3 tid              [[threadgroup_position_in_grid]],
    uint simd_gid          [[simdgroup_index_in_threadgroup]],
    uint simd_lid          [[thread_index_in_simdgroup]]) {
    constexpr int threadsM = BM * SM;
    constexpr int threadsN = BN * SN;
    constexpr int blockM = threadsM * TM;
    constexpr int blockN = threadsN * TN;
    constexpr short tgp_mem_size = BN > 1 ? short(BN * (blockM + TM)) : short(1);
    constexpr ulong al_mask = ulong(sizeof(vec<T, 4>) - 1);

    threadgroup float tgp_memory[tgp_mem_size];

    in_vec += int64_t(tid.z) * p.vec_batch_stride;
    mat += int64_t(tid.z) * p.mat_batch_stride;
    out_vec += int64_t(tid.z) * p.out_batch_stride;
    bias += int64_t(tid.z) * p.c_batch_stride;

    float result[TM];
    #pragma clang loop unroll(full)
    for (int tm = 0; tm < TM; ++tm) result[tm] = 0.0f;

    const int thrM = SN != 32 ? int(simd_lid) / SN : 0;
    const int thrN = SN != 32 ? int(simd_lid) % SN : int(simd_lid);

    const int sgN = BN != 1 ? int(simd_gid) % BN : 0;
    const int simdM = BN != 1 ? SM * (int(simd_gid) / BN) : SM * int(simd_gid);
    const int simdN = BN != 1 ? SN * (int(simd_gid) % BN) : 0;

    const int bm = (simdM + thrM) * TM;
    int bn = (simdN + thrN) * TN;
    int out_row = int(tid.x) * blockM + bm;

    // Note: when BN > 1 (needs_tgp_reduction), BM=1 and SM=1 so bm==0 is threadgroup-uniform.
    if (out_row >= p.out_vec_size) return;
    out_row = (out_row + TM <= p.out_vec_size) ? out_row : (p.out_vec_size - TM);

    mat += size_t(out_row) * size_t(p.mat_ld);

    const int in_size = p.in_vec_size;
    const int n_iter = in_size / blockN;
    const int last_iter = blockN * n_iter;
    const int leftover = in_size - last_iter;

    if constexpr (TN == 4) {
        const bool x_al = ((reinterpret_cast<ulong>(in_vec) & al_mask) == 0ul);
        const bool m_al = ((reinterpret_cast<ulong>(mat) & al_mask) == 0ul) && ((p.mat_ld & 3) == 0);
        if (x_al && m_al) {
            for (int i = 0; i < n_iter; ++i) {
                const vec<T, 4> xv = *reinterpret_cast<const device vec<T, 4>*>(in_vec + bn);
                const float v0 = float(xv[0]);
                const float v1 = float(xv[1]);
                const float v2 = float(xv[2]);
                const float v3 = float(xv[3]);
                size_t mat_offset = 0;
                #pragma clang loop unroll(full)
                for (int tm = 0; tm < TM; ++tm) {
                    const vec<T, 4> wv = *reinterpret_cast<const device vec<T, 4>*>(mat + mat_offset + size_t(bn));
                    result[tm] += float(wv[0]) * v0;
                    result[tm] += float(wv[1]) * v1;
                    result[tm] += float(wv[2]) * v2;
                    result[tm] += float(wv[3]) * v3;
                    mat_offset += size_t(p.mat_ld);
                }
                bn += blockN;
            }
        } else {
            for (int i = 0; i < n_iter; ++i) {
                const float v0 = float(in_vec[bn + 0]);
                const float v1 = float(in_vec[bn + 1]);
                const float v2 = float(in_vec[bn + 2]);
                const float v3 = float(in_vec[bn + 3]);
                size_t mat_offset = 0;
                #pragma clang loop unroll(full)
                for (int tm = 0; tm < TM; ++tm) {
                    const device T* mp = mat + mat_offset + size_t(bn);
                    const T w0 = mp[0];
                    const T w1 = mp[1];
                    const T w2 = mp[2];
                    const T w3 = mp[3];
                    result[tm] += float(w0) * v0;
                    result[tm] += float(w1) * v1;
                    result[tm] += float(w2) * v2;
                    result[tm] += float(w3) * v3;
                    mat_offset += size_t(p.mat_ld);
                }
                bn += blockN;
            }
        }
    } else {
        T inter[TN];
        float v_coeff[TN];
        for (int i = 0; i < n_iter; ++i) {
            #pragma clang loop unroll(full)
            for (int tn = 0; tn < TN; ++tn) {
                v_coeff[tn] = float(in_vec[bn + tn]);
            }
            size_t mat_offset = 0;
            #pragma clang loop unroll(full)
            for (int tm = 0; tm < TM; ++tm) {
                #pragma clang loop unroll(full)
                for (int tn = 0; tn < TN; ++tn) {
                    inter[tn] = mat[mat_offset + size_t(bn + tn)];
                }
                #pragma clang loop unroll(full)
                for (int tn = 0; tn < TN; ++tn) {
                    result[tm] += float(inter[tn]) * v_coeff[tn];
                }
                mat_offset += size_t(p.mat_ld);
            }
            bn += blockN;
        }
    }

    if (leftover > 0) {
        float v_coeff[TN];
        T inter[TN];
        if (bn + TN <= in_size) {
            #pragma clang loop unroll(full)
            for (int tn = 0; tn < TN; ++tn) {
                v_coeff[tn] = float(in_vec[bn + tn]);
            }
        } else {
            #pragma clang loop unroll(full)
            for (int tn = 0; tn < TN; ++tn) {
                v_coeff[tn] = (bn + tn < in_size) ? float(in_vec[bn + tn]) : 0.0f;
            }
        }
        #pragma clang loop unroll(full)
        for (int tm = 0; tm < TM; ++tm) {
            const device T* row_ptr = mat + size_t(tm) * size_t(p.mat_ld);
            if (bn + TN <= in_size) {
                #pragma clang loop unroll(full)
                for (int tn = 0; tn < TN; ++tn) {
                    inter[tn] = row_ptr[bn + tn];
                }
            } else {
                #pragma clang loop unroll(full)
                for (int tn = 0; tn < TN; ++tn) {
                    inter[tn] = (bn + tn < in_size) ? row_ptr[bn + tn] : T(0.0f);
                }
            }
            #pragma clang loop unroll(full)
            for (int tn = 0; tn < TN; ++tn) {
                result[tm] += float(inter[tn]) * v_coeff[tn];
            }
        }
    }

    #pragma clang loop unroll(full)
    for (int tm = 0; tm < TM; ++tm) {
        #pragma clang loop unroll(full)
        for (ushort sn = (SN / 2); sn >= 1; sn >>= 1) {
            result[tm] += simd_shuffle_down(result[tm], sn);
        }
    }

    if constexpr (BN > 1) {
        threadgroup float* tgp_results = tgp_memory + sgN * (blockM + TM) + bm;
        if (thrN == 0) {
            #pragma clang loop unroll(full)
            for (int tm = 0; tm < TM; ++tm) {
                tgp_results[tm] = result[tm];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (thrN == 0 && sgN == 0) {
            #pragma clang loop unroll(full)
            for (int sgn = 1; sgn < BN; ++sgn) {
                #pragma clang loop unroll(full)
                for (int tm = 0; tm < TM; ++tm) {
                    result[tm] += tgp_results[sgn * (blockM + TM) + tm];
                }
            }
        }
    }

    if (simdN == 0 && thrN == 0) {
        #pragma clang loop unroll(full)
        for (int tm = 0; tm < TM; ++tm) {
            if (p.do_axpby != 0u) {
                out_vec[out_row + tm] = static_cast<T>(
                    p.alpha * result[tm] +
                    p.beta * float(bias[int64_t(out_row + tm) * int64_t(p.bias_stride)]));
            } else {
                out_vec[out_row + tm] = static_cast<T>(result[tm]);
            }
        }
    }
}

QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_bm1_bn8_sm1_sn32_tm4_tn4", qs_mlx_gemv_impl, bfloat16_t, 1, 8, 1, 32, 4, 4)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_bm1_bn8_sm1_sn32_tm1_tn4", qs_mlx_gemv_impl, bfloat16_t, 1, 8, 1, 32, 1, 4)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_bm1_bn1_sm8_sn4_tm4_tn4", qs_mlx_gemv_impl, bfloat16_t, 1, 1, 8, 4, 4, 4)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_bm1_bn1_sm8_sn4_tm1_tn4", qs_mlx_gemv_impl, bfloat16_t, 1, 1, 8, 4, 1, 4)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_bm4_bn1_sm1_sn32_tm4_tn4", qs_mlx_gemv_impl, bfloat16_t, 4, 1, 1, 32, 4, 4)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_bm8_bn1_sm1_sn32_tm4_tn4", qs_mlx_gemv_impl, bfloat16_t, 8, 1, 1, 32, 4, 4)
QS_OPS_INSTANTIATE("qs_f32_mlx_gemv_bm1_bn8_sm1_sn32_tm4_tn4", qs_mlx_gemv_impl, float, 1, 8, 1, 32, 4, 4)
QS_OPS_INSTANTIATE("qs_f32_mlx_gemv_bm1_bn8_sm1_sn32_tm1_tn4", qs_mlx_gemv_impl, float, 1, 8, 1, 32, 1, 4)
QS_OPS_INSTANTIATE("qs_f32_mlx_gemv_bm1_bn1_sm8_sn4_tm4_tn4", qs_mlx_gemv_impl, float, 1, 1, 8, 4, 4, 4)
QS_OPS_INSTANTIATE("qs_f32_mlx_gemv_bm1_bn1_sm8_sn4_tm1_tn4", qs_mlx_gemv_impl, float, 1, 1, 8, 4, 1, 4)
QS_OPS_INSTANTIATE("qs_f32_mlx_gemv_bm4_bn1_sm1_sn32_tm4_tn4", qs_mlx_gemv_impl, float, 4, 1, 1, 32, 4, 4)
QS_OPS_INSTANTIATE("qs_f32_mlx_gemv_bm8_bn1_sm1_sn32_tm4_tn4", qs_mlx_gemv_impl, float, 8, 1, 1, 32, 4, 4)
QS_OPS_INSTANTIATE("qs_f16_mlx_gemv_bm1_bn8_sm1_sn32_tm4_tn4", qs_mlx_gemv_impl, float16_t, 1, 8, 1, 32, 4, 4)
QS_OPS_INSTANTIATE("qs_f16_mlx_gemv_bm1_bn8_sm1_sn32_tm1_tn4", qs_mlx_gemv_impl, float16_t, 1, 8, 1, 32, 1, 4)
QS_OPS_INSTANTIATE("qs_f16_mlx_gemv_bm1_bn1_sm8_sn4_tm4_tn4", qs_mlx_gemv_impl, float16_t, 1, 1, 8, 4, 4, 4)
QS_OPS_INSTANTIATE("qs_f16_mlx_gemv_bm1_bn1_sm8_sn4_tm1_tn4", qs_mlx_gemv_impl, float16_t, 1, 1, 8, 4, 1, 4)
QS_OPS_INSTANTIATE("qs_f16_mlx_gemv_bm4_bn1_sm1_sn32_tm4_tn4", qs_mlx_gemv_impl, float16_t, 4, 1, 1, 32, 4, 4)
QS_OPS_INSTANTIATE("qs_f16_mlx_gemv_bm8_bn1_sm1_sn32_tm4_tn4", qs_mlx_gemv_impl, float16_t, 8, 1, 1, 32, 4, 4)

// Exact port of Stock MLX `GEMVTKernel` (`kernels/gemv.h:254-436`), with uniform TG barrier and optional axpby.
template <typename T, int BM, int BN, int SM, int SN, int TM, int TN>
[[kernel, max_total_threads_per_threadgroup(BM * BN * 32)]] void qs_mlx_gemv_t_impl(
    const device T* mat    [[buffer(0)]],
    const device T* in_vec [[buffer(1)]],
    device T* out_vec      [[buffer(2)]],
    constant QsMlxGemvParams& p [[buffer(3)]],
    const device T* bias   [[buffer(4)]],
    uint3 tid              [[threadgroup_position_in_grid]],
    uint simd_gid          [[simdgroup_index_in_threadgroup]],
    uint simd_lid          [[thread_index_in_simdgroup]]) {
    constexpr int threadsM = BM * SM;
    constexpr int threadsN = BN * SN;
    constexpr int blockM = threadsM * TM;
    constexpr int blockN = threadsN * TN;
    constexpr short tgp_mem_size = BM > 1 ? short(BM * (blockN + TN)) : short(1);
    constexpr ulong al_mask = ulong(sizeof(vec<T, 4>) - 1);

    threadgroup float tgp_memory[tgp_mem_size];

    in_vec += int64_t(tid.z) * p.vec_batch_stride;
    mat += int64_t(tid.z) * p.mat_batch_stride;
    out_vec += int64_t(tid.z) * p.out_batch_stride;
    bias += int64_t(tid.z) * p.c_batch_stride;

    float result[TN];
    #pragma clang loop unroll(full)
    for (int tn = 0; tn < TN; ++tn) result[tn] = 0.0f;

    const int thrM = SN != 32 ? int(simd_lid) / SN : 0;
    const int thrN = SN != 32 ? int(simd_lid) % SN : int(simd_lid);

    const int sgM = BN != 1 ? int(simd_gid) / BN : int(simd_gid);
    const int sgN = BN != 1 ? int(simd_gid) % BN : 0;

    const int simdM = SM * sgM;
    const int simdN = SN * sgN;

    const int cm = simdM + thrM;
    const int cn = simdN + thrN;

    int bm = cm * TM;
    const int bn = cn * TN;
    int out_col = int(tid.x) * blockN + bn;

    const int in_size = p.in_vec_size;
    const int n_iter = in_size / blockM;
    const int last_iter = blockM * n_iter;
    const int leftover = in_size - last_iter;

    if (out_col < p.out_vec_size) {
        out_col = (out_col + TN < p.out_vec_size) ? out_col : (p.out_vec_size - TN);

        if constexpr (TM == 4 && TN == 4) {
            const bool x_al = ((reinterpret_cast<ulong>(in_vec) & al_mask) == 0ul);
            const bool m_al = ((reinterpret_cast<ulong>(mat + out_col) & al_mask) == 0ul) && ((p.mat_ld & 3) == 0);
            if (x_al && m_al) {
                for (int i = 0; i < n_iter; ++i) {
                    const vec<T, 4> xv = *reinterpret_cast<const device vec<T, 4>*>(in_vec + bm);
                    const float vc0 = float(xv[0]);
                    const float vc1 = float(xv[1]);
                    const float vc2 = float(xv[2]);
                    const float vc3 = float(xv[3]);
                    const device T* mp = mat + size_t(bm) * size_t(p.mat_ld) + size_t(out_col);
                    const vec<T, 4> w0 = *reinterpret_cast<const device vec<T, 4>*>(mp);
                    result[0] += vc0 * float(w0[0]);
                    result[1] += vc0 * float(w0[1]);
                    result[2] += vc0 * float(w0[2]);
                    result[3] += vc0 * float(w0[3]);
                    mp += size_t(p.mat_ld);
                    const vec<T, 4> w1 = *reinterpret_cast<const device vec<T, 4>*>(mp);
                    result[0] += vc1 * float(w1[0]);
                    result[1] += vc1 * float(w1[1]);
                    result[2] += vc1 * float(w1[2]);
                    result[3] += vc1 * float(w1[3]);
                    mp += size_t(p.mat_ld);
                    const vec<T, 4> w2 = *reinterpret_cast<const device vec<T, 4>*>(mp);
                    result[0] += vc2 * float(w2[0]);
                    result[1] += vc2 * float(w2[1]);
                    result[2] += vc2 * float(w2[2]);
                    result[3] += vc2 * float(w2[3]);
                    mp += size_t(p.mat_ld);
                    const vec<T, 4> w3 = *reinterpret_cast<const device vec<T, 4>*>(mp);
                    result[0] += vc3 * float(w3[0]);
                    result[1] += vc3 * float(w3[1]);
                    result[2] += vc3 * float(w3[2]);
                    result[3] += vc3 * float(w3[3]);
                    bm += blockM;
                }
            } else {
                for (int i = 0; i < n_iter; ++i) {
                    const float v0 = float(in_vec[bm + 0]);
                    const float v1 = float(in_vec[bm + 1]);
                    const float v2 = float(in_vec[bm + 2]);
                    const float v3 = float(in_vec[bm + 3]);
                    const device T* mp = mat + size_t(bm) * size_t(p.mat_ld) + size_t(out_col);
                    result[0] += v0 * float(mp[0]);
                    result[1] += v0 * float(mp[1]);
                    result[2] += v0 * float(mp[2]);
                    result[3] += v0 * float(mp[3]);
                    mp += size_t(p.mat_ld);
                    result[0] += v1 * float(mp[0]);
                    result[1] += v1 * float(mp[1]);
                    result[2] += v1 * float(mp[2]);
                    result[3] += v1 * float(mp[3]);
                    mp += size_t(p.mat_ld);
                    result[0] += v2 * float(mp[0]);
                    result[1] += v2 * float(mp[1]);
                    result[2] += v2 * float(mp[2]);
                    result[3] += v2 * float(mp[3]);
                    mp += size_t(p.mat_ld);
                    result[0] += v3 * float(mp[0]);
                    result[1] += v3 * float(mp[1]);
                    result[2] += v3 * float(mp[2]);
                    result[3] += v3 * float(mp[3]);
                    bm += blockM;
                }
            }
        } else {
            T inter[TN];
            float v_coeff[TM];
            for (int i = 0; i < n_iter; ++i) {
                #pragma clang loop unroll(full)
                for (int tm = 0; tm < TM; ++tm) {
                    v_coeff[tm] = float(in_vec[bm + tm]);
                }
                #pragma clang loop unroll(full)
                for (int tm = 0; tm < TM; ++tm) {
                    const float vc = v_coeff[tm];
                    #pragma clang loop unroll(full)
                    for (int tn = 0; tn < TN; ++tn) {
                        inter[tn] = mat[size_t(bm + tm) * size_t(p.mat_ld) + size_t(out_col + tn)];
                    }
                    #pragma clang loop unroll(full)
                    for (int tn = 0; tn < TN; ++tn) {
                        result[tn] += vc * float(inter[tn]);
                    }
                }
                bm += blockM;
            }
        }

        if (leftover > 0) {
            T inter[TN];
            float v_coeff[TM];
            for (int tm = 0; tm < TM && bm + tm < in_size; ++tm) {
                v_coeff[tm] = float(in_vec[bm + tm]);
                #pragma clang loop unroll(full)
                for (int tn = 0; tn < TN; ++tn) {
                    inter[tn] = mat[size_t(bm + tm) * size_t(p.mat_ld) + size_t(out_col + tn)];
                }
                #pragma clang loop unroll(full)
                for (int tn = 0; tn < TN; ++tn) {
                    result[tn] += v_coeff[tm] * float(inter[tn]);
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (int tn = 0; tn < TN; ++tn) {
        #pragma clang loop unroll(full)
        for (ushort sm = (SM / 2); sm >= 1; sm >>= 1) {
            result[tn] += simd_shuffle_down(result[tn], SN * sm);
        }
    }

    if constexpr (BM > 1) {
        threadgroup float* tgp_results = tgp_memory + sgM * (blockN + TN) + bn;
        if (thrM == 0) {
            #pragma clang loop unroll(full)
            for (int tn = 0; tn < TN; ++tn) {
                tgp_results[tn] = result[tn];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (thrM == 0 && sgM == 0) {
            #pragma clang loop unroll(full)
            for (int sgm = 1; sgm < BM; ++sgm) {
                #pragma clang loop unroll(full)
                for (int tn = 0; tn < TN; ++tn) {
                    result[tn] += tgp_results[sgm * (blockN + TN) + tn];
                }
            }
        }
    }

    if (cm == 0 && out_col < p.out_vec_size) {
        #pragma clang loop unroll(full)
        for (int j = 0; j < TN; ++j) {
            if (p.do_axpby != 0u) {
                out_vec[out_col + j] = static_cast<T>(
                    p.alpha * result[j] +
                    p.beta * float(bias[int64_t(out_col + j) * int64_t(p.bias_stride)]));
            } else {
                out_vec[out_col + j] = static_cast<T>(result[j]);
            }
        }
    }
}

QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_t_bm1_bn2_sm8_sn4_tm4_tn1", qs_mlx_gemv_t_impl, bfloat16_t, 1, 2, 8, 4, 4, 1)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_t_bm1_bn2_sm8_sn4_tm4_tn4", qs_mlx_gemv_t_impl, bfloat16_t, 1, 2, 8, 4, 4, 4)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_t_bm1_bn4_sm8_sn4_tm4_tn4", qs_mlx_gemv_t_impl, bfloat16_t, 1, 4, 8, 4, 4, 4)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_t_bm1_bn8_sm8_sn4_tm4_tn4", qs_mlx_gemv_t_impl, bfloat16_t, 1, 8, 8, 4, 4, 4)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_t_bm1_bn16_sm8_sn4_tm4_tn4", qs_mlx_gemv_t_impl, bfloat16_t, 1, 16, 8, 4, 4, 4)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_t_bm1_bn16_sm4_sn8_tm4_tn4", qs_mlx_gemv_t_impl, bfloat16_t, 1, 16, 4, 8, 4, 4)
QS_OPS_INSTANTIATE("qs_bf16_mlx_gemv_t_bm4_bn2_sm8_sn4_tm4_tn4", qs_mlx_gemv_t_impl, bfloat16_t, 4, 2, 8, 4, 4, 4)
QS_OPS_INSTANTIATE("qs_f32_mlx_gemv_t_bm1_bn2_sm8_sn4_tm4_tn1", qs_mlx_gemv_t_impl, float, 1, 2, 8, 4, 4, 1)
QS_OPS_INSTANTIATE("qs_f32_mlx_gemv_t_bm1_bn2_sm8_sn4_tm4_tn4", qs_mlx_gemv_t_impl, float, 1, 2, 8, 4, 4, 4)
QS_OPS_INSTANTIATE("qs_f32_mlx_gemv_t_bm1_bn4_sm8_sn4_tm4_tn4", qs_mlx_gemv_t_impl, float, 1, 4, 8, 4, 4, 4)
QS_OPS_INSTANTIATE("qs_f32_mlx_gemv_t_bm1_bn8_sm8_sn4_tm4_tn4", qs_mlx_gemv_t_impl, float, 1, 8, 8, 4, 4, 4)
QS_OPS_INSTANTIATE("qs_f32_mlx_gemv_t_bm1_bn16_sm8_sn4_tm4_tn4", qs_mlx_gemv_t_impl, float, 1, 16, 8, 4, 4, 4)
QS_OPS_INSTANTIATE("qs_f32_mlx_gemv_t_bm1_bn16_sm4_sn8_tm4_tn4", qs_mlx_gemv_t_impl, float, 1, 16, 4, 8, 4, 4)
QS_OPS_INSTANTIATE("qs_f32_mlx_gemv_t_bm4_bn2_sm8_sn4_tm4_tn4", qs_mlx_gemv_t_impl, float, 4, 2, 8, 4, 4, 4)
QS_OPS_INSTANTIATE("qs_f16_mlx_gemv_t_bm1_bn2_sm8_sn4_tm4_tn1", qs_mlx_gemv_t_impl, float16_t, 1, 2, 8, 4, 4, 1)
QS_OPS_INSTANTIATE("qs_f16_mlx_gemv_t_bm1_bn2_sm8_sn4_tm4_tn4", qs_mlx_gemv_t_impl, float16_t, 1, 2, 8, 4, 4, 4)
QS_OPS_INSTANTIATE("qs_f16_mlx_gemv_t_bm1_bn4_sm8_sn4_tm4_tn4", qs_mlx_gemv_t_impl, float16_t, 1, 4, 8, 4, 4, 4)
QS_OPS_INSTANTIATE("qs_f16_mlx_gemv_t_bm1_bn8_sm8_sn4_tm4_tn4", qs_mlx_gemv_t_impl, float16_t, 1, 8, 8, 4, 4, 4)
QS_OPS_INSTANTIATE("qs_f16_mlx_gemv_t_bm1_bn16_sm8_sn4_tm4_tn4", qs_mlx_gemv_t_impl, float16_t, 1, 16, 8, 4, 4, 4)
QS_OPS_INSTANTIATE("qs_f16_mlx_gemv_t_bm1_bn16_sm4_sn8_tm4_tn4", qs_mlx_gemv_t_impl, float16_t, 1, 16, 4, 8, 4, 4)
QS_OPS_INSTANTIATE("qs_f16_mlx_gemv_t_bm4_bn2_sm8_sn4_tm4_tn4", qs_mlx_gemv_t_impl, float16_t, 4, 2, 8, 4, 4, 4)

