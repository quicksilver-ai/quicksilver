// Quicksilver Foundation Compute Kernels (100% deterministic, zero float atomics).
// Replaces all remaining stock MLX compute ops across DFlash2, 40L Trunk Decode, and Prefill.
#include <metal_stdlib>
#include <metal_math>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

using namespace metal;

typedef bfloat bfloat16_t;
typedef half float16_t;

// ---------------------------------------------------------------------------
// 3. Deterministic BF16 GEMV/GEMM (`qs_bf16_gemm_nt`, `qs_bf16_gemm_nt_bm8`,
//    `qs_bf16_gemm_nn`, `qs_bf16_gemm_nn_bm8`)
//    Row-invariant across M = 1..15: `bm8` kernels match `M=1` 0-ULP bit-for-bit.
// ---------------------------------------------------------------------------
struct QsGemmParams {
    uint M;
    uint N;
    uint K;
    uint _pad;
};

inline float qs_bf16_nt_acc8(
    const device bfloat16_t* x_row,
    uint k,
    bool x_al16,
    float4 w0,
    float4 w1,
    float acc) {
    float4 x0, x1;
    if (x_al16) {
        const uint4 xu = *(const device uint4*)(x_row + k);
        x0 = float4(as_type<vec<bfloat16_t, 4>>(xu.xy));
        x1 = float4(as_type<vec<bfloat16_t, 4>>(xu.zw));
    } else {
        x0 = float4(float(x_row[k + 0u]), float(x_row[k + 1u]), float(x_row[k + 2u]), float(x_row[k + 3u]));
        x1 = float4(float(x_row[k + 4u]), float(x_row[k + 5u]), float(x_row[k + 6u]), float(x_row[k + 7u]));
    }
    float4 dp = x0 * w0;
    dp = metal::fma(x1, w1, dp);
    return acc + ((dp.x + dp.y) + (dp.z + dp.w));
}

kernel void qs_bf16_gemm_nt(
    const device bfloat16_t* x [[buffer(0)]], // [M, K]
    const device bfloat16_t* w [[buffer(1)]], // [N, K]
    device bfloat16_t* y       [[buffer(2)]], // [M, N]
    constant QsGemmParams& p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sgi                   [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    const uint m = tgid.x;
    const uint n = tgid.y * 8u + sgi * 4u + (lane >> 3);
    const uint lk = lane & 7u;
    if (m >= p.M || n >= p.N) return;

    const device bfloat16_t* x_row = x + size_t(m) * size_t(p.K);
    const device bfloat16_t* w_row = w + size_t(n) * size_t(p.K);

    float acc = 0.0f;
    if ((p.K & 7u) == 0u) {
        const bool x_al16 = (reinterpret_cast<ulong>(x_row) & 15ul) == 0ul;
        const bool w_al16 = (reinterpret_cast<ulong>(w_row) & 15ul) == 0ul;
        for (uint k = lk * 8u; k < p.K; k += 64u) {
            float4 w0, w1;
            if (w_al16) {
                const uint4 wu = *(const device uint4*)(w_row + k);
                w0 = float4(as_type<vec<bfloat16_t, 4>>(wu.xy));
                w1 = float4(as_type<vec<bfloat16_t, 4>>(wu.zw));
            } else {
                w0 = float4(float(w_row[k + 0u]), float(w_row[k + 1u]), float(w_row[k + 2u]), float(w_row[k + 3u]));
                w1 = float4(float(w_row[k + 4u]), float(w_row[k + 5u]), float(w_row[k + 6u]), float(w_row[k + 7u]));
            }
            acc = qs_bf16_nt_acc8(x_row, k, x_al16, w0, w1, acc);
        }
    } else {
        for (uint k = lk; k < p.K; k += 8u) {
            acc = metal::fma(float(x_row[k]), float(w_row[k]), acc);
        }
    }
    // Deterministic 8-lane butterfly reduction.
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (lk == 0u) {
        y[size_t(m) * size_t(p.N) + size_t(n)] = bfloat16_t(acc);
    }
}

// 3b. Shape-Optimized Multi-Row BM=8 BF16 NT GEMM (`qs_bf16_gemm_nt_bm8`)
//     Matches `qs_bf16_gemm_nt` with exact 0-ULP bit-for-bit row invariance across M = 1..15
//     when (K % 8) == 0.
//     Tile: BM = 8 rows x BN = 8 cols, TG = 128 threads (4 simdgroups x 2 cols/sg).
//     Each 16-lane column slice splits rows into two lockstep 8-lane halves (rows 0..3 & 4..7)
//     coalescing onto ONE 128-byte BF16 weight load per 64-element K step (up to 8x DRAM reuse).
//     Grid: (ceil(M / 8), ceil(N / 8), 1) threadgroups, TG: (128, 1, 1).
kernel void qs_bf16_gemm_nt_bm8(
    const device bfloat16_t* x [[buffer(0)]], // [M, K]
    const device bfloat16_t* w [[buffer(1)]], // [N, K]
    device bfloat16_t* y       [[buffer(2)]], // [M, N]
    constant QsGemmParams& p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sgi                   [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    const uint m0 = tgid.x * 8u;
    const uint n = tgid.y * 8u + sgi * 2u + (lane >> 4);
    const uint sub = lane & 15u;
    const uint row_half = sub >> 3;
    const uint lk = sub & 7u;
    if (m0 >= p.M || n >= p.N) return;

    const uint m_len = min(8u, p.M - m0);
    const uint r_base = row_half * 4u;
    if (r_base >= m_len) return;
    const uint r_cnt = min(4u, m_len - r_base);
    const uint m_base = m0 + r_base;

    const device bfloat16_t* w_row = w + size_t(n) * size_t(p.K);
    const device bfloat16_t* x_r0 = x + size_t(m_base) * size_t(p.K);
    const device bfloat16_t* x_r1 = x + size_t(m_base + ((r_cnt > 1u) ? 1u : 0u)) * size_t(p.K);
    const device bfloat16_t* x_r2 = x + size_t(m_base + ((r_cnt > 2u) ? 2u : 0u)) * size_t(p.K);
    const device bfloat16_t* x_r3 = x + size_t(m_base + ((r_cnt > 3u) ? 3u : 0u)) * size_t(p.K);

    const bool x_al16 = ((reinterpret_cast<ulong>(x) & 15ul) == 0ul) && ((p.K & 7u) == 0u);
    const bool w_al16 = ((reinterpret_cast<ulong>(w_row) & 15ul) == 0ul);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    for (uint k = lk * 8u; k < p.K; k += 64u) {
        float4 w0, w1;
        if (w_al16) {
            const uint4 wu = *(const device uint4*)(w_row + k);
            w0 = float4(as_type<vec<bfloat16_t, 4>>(wu.xy));
            w1 = float4(as_type<vec<bfloat16_t, 4>>(wu.zw));
        } else {
            w0 = float4(float(w_row[k + 0u]), float(w_row[k + 1u]), float(w_row[k + 2u]), float(w_row[k + 3u]));
            w1 = float4(float(w_row[k + 4u]), float(w_row[k + 5u]), float(w_row[k + 6u]), float(w_row[k + 7u]));
        }

        acc0 = qs_bf16_nt_acc8(x_r0, k, x_al16, w0, w1, acc0);
        if (r_cnt > 1u) acc1 = qs_bf16_nt_acc8(x_r1, k, x_al16, w0, w1, acc1);
        if (r_cnt > 2u) acc2 = qs_bf16_nt_acc8(x_r2, k, x_al16, w0, w1, acc2);
        if (r_cnt > 3u) acc3 = qs_bf16_nt_acc8(x_r3, k, x_al16, w0, w1, acc3);
    }

    acc0 += simd_shuffle_xor(acc0, 4);
    acc0 += simd_shuffle_xor(acc0, 2);
    acc0 += simd_shuffle_xor(acc0, 1);
    if (lk == 0u) y[size_t(m_base + 0u) * size_t(p.N) + size_t(n)] = bfloat16_t(acc0);

    if (r_cnt > 1u) {
        acc1 += simd_shuffle_xor(acc1, 4);
        acc1 += simd_shuffle_xor(acc1, 2);
        acc1 += simd_shuffle_xor(acc1, 1);
        if (lk == 0u) y[size_t(m_base + 1u) * size_t(p.N) + size_t(n)] = bfloat16_t(acc1);
    }
    if (r_cnt > 2u) {
        acc2 += simd_shuffle_xor(acc2, 4);
        acc2 += simd_shuffle_xor(acc2, 2);
        acc2 += simd_shuffle_xor(acc2, 1);
        if (lk == 0u) y[size_t(m_base + 2u) * size_t(p.N) + size_t(n)] = bfloat16_t(acc2);
    }
    if (r_cnt > 3u) {
        acc3 += simd_shuffle_xor(acc3, 4);
        acc3 += simd_shuffle_xor(acc3, 2);
        acc3 += simd_shuffle_xor(acc3, 1);
        if (lk == 0u) y[size_t(m_base + 3u) * size_t(p.N) + size_t(n)] = bfloat16_t(acc3);
    }
}

// 3b-fast. High-Occupancy Small-N BM=8 BF16 NT GEMM (`qs_bf16_gemm_nt_small_n_bm8`)
//          Targeted at MoE router (M=4..8, N=256, K=2048 -> 256 TGs = 3.2 TGs/core on 80 cores)
//          and other small-N NT projections (2 <= M <= 15, N <= 1024, (K % 8) == 0).
//          Tile: BM = 8 rows x BN = 1 col, TG = 32 threads (1 simdgroup, all 32 lanes along K).
//          - Each lane loads 1 uint4 (8 bf16 = 16 B) -> 512 B/step across simdgroup (only 8 iters at K=2048).
//          - Software-pipelined w_row prefetch + float4 FMA accumulators (zero horizontal adds in loop).
//          - Loads w_row ONCE per up to 8 rows; 0 B TG SRAM; deterministic 32-lane simd_sum reduction.
//          Grid: (ceil(M / 8), N, 1) threadgroups, TG: (32, 1, 1).
inline float4 qs_bf16_nt_f4_fma8(
    const device bfloat16_t* x_ptr,
    float4 w0,
    float4 w1,
    float4 acc) {
    const uint4 xu = *(const device uint4*)(x_ptr);
    acc = metal::fma(float4(as_type<vec<bfloat16_t, 4>>(xu.xy)), w0, acc);
    return metal::fma(float4(as_type<vec<bfloat16_t, 4>>(xu.zw)), w1, acc);
}

inline float4 qs_bf16_nt_f4_fma8_unaligned(
    const device bfloat16_t* x_ptr,
    float4 w0,
    float4 w1,
    float4 acc) {
    const float4 x0 = float4(float(x_ptr[0]), float(x_ptr[1]), float(x_ptr[2]), float(x_ptr[3]));
    const float4 x1 = float4(float(x_ptr[4]), float(x_ptr[5]), float(x_ptr[6]), float(x_ptr[7]));
    acc = metal::fma(x0, w0, acc);
    return metal::fma(x1, w1, acc);
}

inline void qs_bf16_f4_reduce_store(
    float4 acc,
    uint lane,
    device bfloat16_t* dst) {
    const float s = simd_sum((acc.x + acc.y) + (acc.z + acc.w));
    if (lane == 0u) *dst = bfloat16_t(s);
}

kernel void qs_bf16_gemm_nt_small_n_bm8(
    const device bfloat16_t* x [[buffer(0)]], // [M, K]
    const device bfloat16_t* w [[buffer(1)]], // [N, K]
    device bfloat16_t* y       [[buffer(2)]], // [M, N]
    constant QsGemmParams& p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    const uint m0 = tgid.x * 8u;
    const uint n = tgid.y;
    if (m0 >= p.M || n >= p.N) return;

    const uint m_len = min(8u, p.M - m0);
    const size_t stride_k = size_t(p.K);
    const size_t stride_n = size_t(p.N);
    const device bfloat16_t* w_row = w + size_t(n) * stride_k;
    const device bfloat16_t* x_base = x + size_t(m0) * stride_k;
    device bfloat16_t* y_col = y + size_t(m0) * stride_n + size_t(n);

    const bool x_al16 = ((reinterpret_cast<ulong>(x) & 15ul) == 0ul) && ((p.K & 7u) == 0u);
    const bool w_al16 = ((reinterpret_cast<ulong>(w_row) & 15ul) == 0ul) && ((p.K & 7u) == 0u);
    const uint k_init = lane * 8u;

    if (x_al16 && w_al16 && m_len == 8u) {
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        float4 acc2 = float4(0.0f);
        float4 acc3 = float4(0.0f);
        float4 acc4 = float4(0.0f);
        float4 acc5 = float4(0.0f);
        float4 acc6 = float4(0.0f);
        float4 acc7 = float4(0.0f);
        if (k_init < p.K) {
            uint4 wu = *(const device uint4*)(w_row + k_init);
            #pragma clang loop unroll_count(2)
            for (uint k = k_init; k < p.K; k += 256u) {
                const float4 w0 = float4(as_type<vec<bfloat16_t, 4>>(wu.xy));
                const float4 w1 = float4(as_type<vec<bfloat16_t, 4>>(wu.zw));
                if (k + 256u < p.K) {
                    wu = *(const device uint4*)(w_row + k + 256u);
                }
                const device bfloat16_t* xk = x_base + size_t(k);
                acc0 = qs_bf16_nt_f4_fma8(xk + 0u * stride_k, w0, w1, acc0);
                acc1 = qs_bf16_nt_f4_fma8(xk + 1u * stride_k, w0, w1, acc1);
                acc2 = qs_bf16_nt_f4_fma8(xk + 2u * stride_k, w0, w1, acc2);
                acc3 = qs_bf16_nt_f4_fma8(xk + 3u * stride_k, w0, w1, acc3);
                acc4 = qs_bf16_nt_f4_fma8(xk + 4u * stride_k, w0, w1, acc4);
                acc5 = qs_bf16_nt_f4_fma8(xk + 5u * stride_k, w0, w1, acc5);
                acc6 = qs_bf16_nt_f4_fma8(xk + 6u * stride_k, w0, w1, acc6);
                acc7 = qs_bf16_nt_f4_fma8(xk + 7u * stride_k, w0, w1, acc7);
            }
        }
        qs_bf16_f4_reduce_store(acc0, lane, y_col + 0u * stride_n);
        qs_bf16_f4_reduce_store(acc1, lane, y_col + 1u * stride_n);
        qs_bf16_f4_reduce_store(acc2, lane, y_col + 2u * stride_n);
        qs_bf16_f4_reduce_store(acc3, lane, y_col + 3u * stride_n);
        qs_bf16_f4_reduce_store(acc4, lane, y_col + 4u * stride_n);
        qs_bf16_f4_reduce_store(acc5, lane, y_col + 5u * stride_n);
        qs_bf16_f4_reduce_store(acc6, lane, y_col + 6u * stride_n);
        qs_bf16_f4_reduce_store(acc7, lane, y_col + 7u * stride_n);
        return;
    }

    if (x_al16 && w_al16 && m_len == 4u) {
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        float4 acc2 = float4(0.0f);
        float4 acc3 = float4(0.0f);
        if (k_init < p.K) {
            uint4 wu = *(const device uint4*)(w_row + k_init);
            #pragma clang loop unroll_count(2)
            for (uint k = k_init; k < p.K; k += 256u) {
                const float4 w0 = float4(as_type<vec<bfloat16_t, 4>>(wu.xy));
                const float4 w1 = float4(as_type<vec<bfloat16_t, 4>>(wu.zw));
                if (k + 256u < p.K) {
                    wu = *(const device uint4*)(w_row + k + 256u);
                }
                const device bfloat16_t* xk = x_base + size_t(k);
                acc0 = qs_bf16_nt_f4_fma8(xk + 0u * stride_k, w0, w1, acc0);
                acc1 = qs_bf16_nt_f4_fma8(xk + 1u * stride_k, w0, w1, acc1);
                acc2 = qs_bf16_nt_f4_fma8(xk + 2u * stride_k, w0, w1, acc2);
                acc3 = qs_bf16_nt_f4_fma8(xk + 3u * stride_k, w0, w1, acc3);
            }
        }
        qs_bf16_f4_reduce_store(acc0, lane, y_col + 0u * stride_n);
        qs_bf16_f4_reduce_store(acc1, lane, y_col + 1u * stride_n);
        qs_bf16_f4_reduce_store(acc2, lane, y_col + 2u * stride_n);
        qs_bf16_f4_reduce_store(acc3, lane, y_col + 3u * stride_n);
        return;
    }

    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    float4 acc2 = float4(0.0f);
    float4 acc3 = float4(0.0f);
    float4 acc4 = float4(0.0f);
    float4 acc5 = float4(0.0f);
    float4 acc6 = float4(0.0f);
    float4 acc7 = float4(0.0f);

    if (x_al16 && w_al16) {
        if (k_init < p.K) {
            uint4 wu = *(const device uint4*)(w_row + k_init);
            for (uint k = k_init; k < p.K; k += 256u) {
                const float4 w0 = float4(as_type<vec<bfloat16_t, 4>>(wu.xy));
                const float4 w1 = float4(as_type<vec<bfloat16_t, 4>>(wu.zw));
                if (k + 256u < p.K) {
                    wu = *(const device uint4*)(w_row + k + 256u);
                }
                const device bfloat16_t* xk = x_base + size_t(k);
                acc0 = qs_bf16_nt_f4_fma8(xk + 0u * stride_k, w0, w1, acc0);
                if (m_len > 1u) acc1 = qs_bf16_nt_f4_fma8(xk + 1u * stride_k, w0, w1, acc1);
                if (m_len > 2u) acc2 = qs_bf16_nt_f4_fma8(xk + 2u * stride_k, w0, w1, acc2);
                if (m_len > 3u) acc3 = qs_bf16_nt_f4_fma8(xk + 3u * stride_k, w0, w1, acc3);
                if (m_len > 4u) acc4 = qs_bf16_nt_f4_fma8(xk + 4u * stride_k, w0, w1, acc4);
                if (m_len > 5u) acc5 = qs_bf16_nt_f4_fma8(xk + 5u * stride_k, w0, w1, acc5);
                if (m_len > 6u) acc6 = qs_bf16_nt_f4_fma8(xk + 6u * stride_k, w0, w1, acc6);
                if (m_len > 7u) acc7 = qs_bf16_nt_f4_fma8(xk + 7u * stride_k, w0, w1, acc7);
            }
        }
    } else {
        for (uint k = k_init; k < p.K; k += 256u) {
            const float4 w0 = float4(float(w_row[k + 0u]), float(w_row[k + 1u]), float(w_row[k + 2u]), float(w_row[k + 3u]));
            const float4 w1 = float4(float(w_row[k + 4u]), float(w_row[k + 5u]), float(w_row[k + 6u]), float(w_row[k + 7u]));
            const device bfloat16_t* xk = x_base + size_t(k);
            acc0 = qs_bf16_nt_f4_fma8_unaligned(xk + 0u * stride_k, w0, w1, acc0);
            if (m_len > 1u) acc1 = qs_bf16_nt_f4_fma8_unaligned(xk + 1u * stride_k, w0, w1, acc1);
            if (m_len > 2u) acc2 = qs_bf16_nt_f4_fma8_unaligned(xk + 2u * stride_k, w0, w1, acc2);
            if (m_len > 3u) acc3 = qs_bf16_nt_f4_fma8_unaligned(xk + 3u * stride_k, w0, w1, acc3);
            if (m_len > 4u) acc4 = qs_bf16_nt_f4_fma8_unaligned(xk + 4u * stride_k, w0, w1, acc4);
            if (m_len > 5u) acc5 = qs_bf16_nt_f4_fma8_unaligned(xk + 5u * stride_k, w0, w1, acc5);
            if (m_len > 6u) acc6 = qs_bf16_nt_f4_fma8_unaligned(xk + 6u * stride_k, w0, w1, acc6);
            if (m_len > 7u) acc7 = qs_bf16_nt_f4_fma8_unaligned(xk + 7u * stride_k, w0, w1, acc7);
        }
    }

    qs_bf16_f4_reduce_store(acc0, lane, y_col + 0u * stride_n);
    if (m_len > 1u) qs_bf16_f4_reduce_store(acc1, lane, y_col + 1u * stride_n);
    if (m_len > 2u) qs_bf16_f4_reduce_store(acc2, lane, y_col + 2u * stride_n);
    if (m_len > 3u) qs_bf16_f4_reduce_store(acc3, lane, y_col + 3u * stride_n);
    if (m_len > 4u) qs_bf16_f4_reduce_store(acc4, lane, y_col + 4u * stride_n);
    if (m_len > 5u) qs_bf16_f4_reduce_store(acc5, lane, y_col + 5u * stride_n);
    if (m_len > 6u) qs_bf16_f4_reduce_store(acc6, lane, y_col + 6u * stride_n);
    if (m_len > 7u) qs_bf16_f4_reduce_store(acc7, lane, y_col + 7u * stride_n);
}

kernel void qs_bf16_gemm_nn(
    const device bfloat16_t* x [[buffer(0)]], // [M, K]
    const device bfloat16_t* w [[buffer(1)]], // [K, N]
    device bfloat16_t* y       [[buffer(2)]], // [M, N]
    constant QsGemmParams& p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sgi                   [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    const uint m = tgid.x;
    const uint n = tgid.y * 8u + sgi * 4u + (lane >> 3);
    const uint lk = lane & 7u;
    if (m >= p.M || n >= p.N) return;

    const device bfloat16_t* x_row = x + size_t(m) * size_t(p.K);
    float acc = 0.0f;
    for (uint k = lk; k < p.K; k += 8u) {
        acc = metal::fma(float(x_row[k]), float(w[size_t(k) * size_t(p.N) + size_t(n)]), acc);
    }
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (lk == 0u) {
        y[size_t(m) * size_t(p.N) + size_t(n)] = bfloat16_t(acc);
    }
}

// 3c. Shape-Optimized Multi-Row BM=8 BF16 NN GEMM (`qs_bf16_gemm_nn_bm8`)
//     Matches `qs_bf16_gemm_nn` with exact 0-ULP bit-for-bit row invariance across M = 1..15.
//     Tile: BM = 8 rows x BN = 8 cols, TG = 128 threads (4 simdgroups x 2 cols/sg).
//     Each 16-lane column slice splits rows into two lockstep 8-lane halves (rows 0..3 & 4..7)
//     sharing the exact same `W[k, n]` load (up to 8x DRAM weight reuse, 4x unrolled K loop).
//     Grid: (ceil(M / 8), ceil(N / 8), 1) threadgroups, TG: (128, 1, 1).
kernel void qs_bf16_gemm_nn_bm8(
    const device bfloat16_t* x [[buffer(0)]], // [M, K]
    const device bfloat16_t* w [[buffer(1)]], // [K, N]
    device bfloat16_t* y       [[buffer(2)]], // [M, N]
    constant QsGemmParams& p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sgi                   [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    const uint m0 = tgid.x * 8u;
    const uint n = tgid.y * 8u + sgi * 2u + (lane >> 4);
    const uint sub = lane & 15u;
    const uint row_half = sub >> 3;
    const uint lk = sub & 7u;
    if (m0 >= p.M || n >= p.N) return;

    const uint m_len = min(8u, p.M - m0);
    const uint r_base = row_half * 4u;
    if (r_base >= m_len) return;
    const uint r_cnt = min(4u, m_len - r_base);
    const uint m_base = m0 + r_base;

    const device bfloat16_t* x_r0 = x + size_t(m_base) * size_t(p.K);
    const device bfloat16_t* x_r1 = x + size_t(m_base + ((r_cnt > 1u) ? 1u : 0u)) * size_t(p.K);
    const device bfloat16_t* x_r2 = x + size_t(m_base + ((r_cnt > 2u) ? 2u : 0u)) * size_t(p.K);
    const device bfloat16_t* x_r3 = x + size_t(m_base + ((r_cnt > 3u) ? 3u : 0u)) * size_t(p.K);
    const size_t stride_n = size_t(p.N);
    const device bfloat16_t* w_col = w + size_t(n);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    uint k = lk;
    for (; k + 24u < p.K; k += 32u) {
        const float wv0 = float(w_col[size_t(k +  0u) * stride_n]);
        const float wv1 = float(w_col[size_t(k +  8u) * stride_n]);
        const float wv2 = float(w_col[size_t(k + 16u) * stride_n]);
        const float wv3 = float(w_col[size_t(k + 24u) * stride_n]);

        acc0 = metal::fma(float(x_r0[k +  0u]), wv0, acc0);
        acc0 = metal::fma(float(x_r0[k +  8u]), wv1, acc0);
        acc0 = metal::fma(float(x_r0[k + 16u]), wv2, acc0);
        acc0 = metal::fma(float(x_r0[k + 24u]), wv3, acc0);
        if (r_cnt > 1u) {
            acc1 = metal::fma(float(x_r1[k +  0u]), wv0, acc1);
            acc1 = metal::fma(float(x_r1[k +  8u]), wv1, acc1);
            acc1 = metal::fma(float(x_r1[k + 16u]), wv2, acc1);
            acc1 = metal::fma(float(x_r1[k + 24u]), wv3, acc1);
        }
        if (r_cnt > 2u) {
            acc2 = metal::fma(float(x_r2[k +  0u]), wv0, acc2);
            acc2 = metal::fma(float(x_r2[k +  8u]), wv1, acc2);
            acc2 = metal::fma(float(x_r2[k + 16u]), wv2, acc2);
            acc2 = metal::fma(float(x_r2[k + 24u]), wv3, acc2);
        }
        if (r_cnt > 3u) {
            acc3 = metal::fma(float(x_r3[k +  0u]), wv0, acc3);
            acc3 = metal::fma(float(x_r3[k +  8u]), wv1, acc3);
            acc3 = metal::fma(float(x_r3[k + 16u]), wv2, acc3);
            acc3 = metal::fma(float(x_r3[k + 24u]), wv3, acc3);
        }
    }
    for (; k < p.K; k += 8u) {
        const float wv = float(w_col[size_t(k) * stride_n]);
        acc0 = metal::fma(float(x_r0[k]), wv, acc0);
        if (r_cnt > 1u) acc1 = metal::fma(float(x_r1[k]), wv, acc1);
        if (r_cnt > 2u) acc2 = metal::fma(float(x_r2[k]), wv, acc2);
        if (r_cnt > 3u) acc3 = metal::fma(float(x_r3[k]), wv, acc3);
    }

    acc0 += simd_shuffle_xor(acc0, 4);
    acc0 += simd_shuffle_xor(acc0, 2);
    acc0 += simd_shuffle_xor(acc0, 1);
    if (lk == 0u) y[size_t(m_base + 0u) * stride_n + size_t(n)] = bfloat16_t(acc0);

    if (r_cnt > 1u) {
        acc1 += simd_shuffle_xor(acc1, 4);
        acc1 += simd_shuffle_xor(acc1, 2);
        acc1 += simd_shuffle_xor(acc1, 1);
        if (lk == 0u) y[size_t(m_base + 1u) * stride_n + size_t(n)] = bfloat16_t(acc1);
    }
    if (r_cnt > 2u) {
        acc2 += simd_shuffle_xor(acc2, 4);
        acc2 += simd_shuffle_xor(acc2, 2);
        acc2 += simd_shuffle_xor(acc2, 1);
        if (lk == 0u) y[size_t(m_base + 2u) * stride_n + size_t(n)] = bfloat16_t(acc2);
    }
    if (r_cnt > 3u) {
        acc3 += simd_shuffle_xor(acc3, 4);
        acc3 += simd_shuffle_xor(acc3, 2);
        acc3 += simd_shuffle_xor(acc3, 1);
        if (lk == 0u) y[size_t(m_base + 3u) * stride_n + size_t(n)] = bfloat16_t(acc3);
    }
}

// 3c-fast. Coalesced High-Occupancy Small-N BF16 NN GEMM (`qs_bf16_gemm_nn_small_n_bm8`)
//          Computes `Y[M, N] = X[M, K] @ W[K, N]` for 2 <= M <= 15, N <= 1024 (e.g. MoE router
//          `X[4..8, 2048] @ W[2048, 256]` -> 64..128 TGs x 4 sgs = 256..512 sgs on 80 M5 Ultra cores).
//          Tile: BM = 4 rows x BN = 4 contiguous cols per TG, TG = (128, 1, 1) (4 sgs splitting K).
//          - Coalesced 64-bit `uint2` weight loads of `W[k, n0..n0+3]` (reused across all 4 rows -> 16 FMAs/iter).
//          - Software-pipelined `W` prefetch, zero horizontal adds in K-loop, 256 B TG SRAM.
//          - 100% deterministic (simd_sum + fixed 4-sg tree reduction), zero float atomics.
//          Grid: (ceil(M / 4), ceil(N / 4), 1) threadgroups, TG: (128, 1, 1).
kernel void qs_bf16_gemm_nn_small_n_bm8(
    const device bfloat16_t* x [[buffer(0)]], // [M, K]
    const device bfloat16_t* w [[buffer(1)]], // [K, N]
    device bfloat16_t* y       [[buffer(2)]], // [M, N]
    constant QsGemmParams& p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sgi                   [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    const uint m0 = tgid.x * 4u;
    const uint n0 = tgid.y * 4u;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint m_len = min(4u, p.M - m0);
    const size_t stride_k = size_t(p.K);
    const size_t stride_n = size_t(p.N);

    const device bfloat16_t* x_r0 = x + size_t(m0) * stride_k;
    const device bfloat16_t* x_r1 = x + size_t(m0 + ((m_len > 1u) ? 1u : 0u)) * stride_k;
    const device bfloat16_t* x_r2 = x + size_t(m0 + ((m_len > 2u) ? 2u : 0u)) * stride_k;
    const device bfloat16_t* x_r3 = x + size_t(m0 + ((m_len > 3u) ? 3u : 0u)) * stride_k;
    const device bfloat16_t* w_col = w + size_t(n0);

    const bool n_full = (n0 + 4u <= p.N);
    const bool w_al8 = n_full && ((p.N & 3u) == 0u) && ((reinterpret_cast<ulong>(w) & 7ul) == 0ul);

    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    float4 acc2 = float4(0.0f);
    float4 acc3 = float4(0.0f);

    if (w_al8 && m_len == 4u) {
        if (tid < p.K) {
            uint2 wu = *(const device uint2*)(w_col + size_t(tid) * stride_n);
            #pragma clang loop unroll_count(2)
            for (uint k = tid; k < p.K; k += 128u) {
                const float4 w4 = float4(as_type<vec<bfloat16_t, 4>>(wu));
                if (k + 128u < p.K) {
                    wu = *(const device uint2*)(w_col + size_t(k + 128u) * stride_n);
                }
                const float x0 = float(x_r0[k]);
                const float x1 = float(x_r1[k]);
                const float x2 = float(x_r2[k]);
                const float x3 = float(x_r3[k]);
                acc0 = metal::fma(float4(x0), w4, acc0);
                acc1 = metal::fma(float4(x1), w4, acc1);
                acc2 = metal::fma(float4(x2), w4, acc2);
                acc3 = metal::fma(float4(x3), w4, acc3);
            }
        }
    } else if (w_al8) {
        if (tid < p.K) {
            uint2 wu = *(const device uint2*)(w_col + size_t(tid) * stride_n);
            for (uint k = tid; k < p.K; k += 128u) {
                const float4 w4 = float4(as_type<vec<bfloat16_t, 4>>(wu));
                if (k + 128u < p.K) {
                    wu = *(const device uint2*)(w_col + size_t(k + 128u) * stride_n);
                }
                acc0 = metal::fma(float4(float(x_r0[k])), w4, acc0);
                if (m_len > 1u) acc1 = metal::fma(float4(float(x_r1[k])), w4, acc1);
                if (m_len > 2u) acc2 = metal::fma(float4(float(x_r2[k])), w4, acc2);
            }
        }
    } else {
        const uint n_len = min(4u, p.N - n0);
        for (uint k = tid; k < p.K; k += 128u) {
            const device bfloat16_t* wk = w_col + size_t(k) * stride_n;
            const float4 w4 = float4(
                float(wk[0]),
                (n_len > 1u) ? float(wk[1]) : 0.0f,
                (n_len > 2u) ? float(wk[2]) : 0.0f,
                (n_len > 3u) ? float(wk[3]) : 0.0f);
            acc0 = metal::fma(float4(float(x_r0[k])), w4, acc0);
            if (m_len > 1u) acc1 = metal::fma(float4(float(x_r1[k])), w4, acc1);
            if (m_len > 2u) acc2 = metal::fma(float4(float(x_r2[k])), w4, acc2);
            if (m_len > 3u) acc3 = metal::fma(float4(float(x_r3[k])), w4, acc3);
        }
    }

    threadgroup float sg_red[4][16];
    {
        const float c0 = simd_sum(acc0.x);
        const float c1 = simd_sum(acc0.y);
        const float c2 = simd_sum(acc0.z);
        const float c3 = simd_sum(acc0.w);
        if (lane == 0u) {
            sg_red[sgi][0] = c0;
            sg_red[sgi][1] = c1;
            sg_red[sgi][2] = c2;
            sg_red[sgi][3] = c3;
        }
    }
    if (m_len > 1u) {
        const float c0 = simd_sum(acc1.x);
        const float c1 = simd_sum(acc1.y);
        const float c2 = simd_sum(acc1.z);
        const float c3 = simd_sum(acc1.w);
        if (lane == 0u) {
            sg_red[sgi][4] = c0;
            sg_red[sgi][5] = c1;
            sg_red[sgi][6] = c2;
            sg_red[sgi][7] = c3;
        }
    }
    if (m_len > 2u) {
        const float c0 = simd_sum(acc2.x);
        const float c1 = simd_sum(acc2.y);
        const float c2 = simd_sum(acc2.z);
        const float c3 = simd_sum(acc2.w);
        if (lane == 0u) {
            sg_red[sgi][8] = c0;
            sg_red[sgi][9] = c1;
            sg_red[sgi][10] = c2;
            sg_red[sgi][11] = c3;
        }
    }
    if (m_len > 3u) {
        const float c0 = simd_sum(acc3.x);
        const float c1 = simd_sum(acc3.y);
        const float c2 = simd_sum(acc3.z);
        const float c3 = simd_sum(acc3.w);
        if (lane == 0u) {
            sg_red[sgi][12] = c0;
            sg_red[sgi][13] = c1;
            sg_red[sgi][14] = c2;
            sg_red[sgi][15] = c3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        const uint r = tid >> 2;
        const uint c = tid & 3u;
        if (r < m_len && (n0 + c) < p.N) {
            const float sum = (sg_red[0][tid] + sg_red[1][tid]) + (sg_red[2][tid] + sg_red[3][tid]);
            y[size_t(m0 + r) * stride_n + size_t(n0 + c)] = bfloat16_t(sum);
        }
    }
}

// Fast vectorized N==1 BF16 GEMV (`Y[M, 1] = X[M, K] @ W[K, 1]`, e.g. MoE shared_gate).
// 1 TG of 256 threads (8 simdgroups) per row m; vectorized uint4 loads (8 bf16/thread).
kernel void qs_bf16_gemv_n1(
    const device bfloat16_t* x [[buffer(0)]], // [M, K]
    const device bfloat16_t* w [[buffer(1)]], // [K, 1]
    device bfloat16_t* y       [[buffer(2)]], // [M, 1]
    constant QsGemmParams& p   [[buffer(3)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sgi                   [[simdgroup_index_in_threadgroup]]) {
    const uint m = tgid;
    if (m >= p.M) return;
    const device bfloat16_t* x_row = x + size_t(m) * size_t(p.K);

    threadgroup float sg_sums[8];
    float acc = 0.0f;
    const bool vec8 = ((p.K & 7u) == 0u) &&
                      ((reinterpret_cast<ulong>(x_row) & 15ul) == 0ul) &&
                      ((reinterpret_cast<ulong>(w) & 15ul) == 0ul);
    if (vec8) {
        for (uint k = tid * 8u; k < p.K; k += 2048u) {
            const uint4 xu = *(const device uint4*)(x_row + k);
            const uint4 wu = *(const device uint4*)(w + k);
            const float4 x0 = float4(as_type<vec<bfloat16_t, 4>>(xu.xy));
            const float4 x1 = float4(as_type<vec<bfloat16_t, 4>>(xu.zw));
            const float4 w0 = float4(as_type<vec<bfloat16_t, 4>>(wu.xy));
            const float4 w1 = float4(as_type<vec<bfloat16_t, 4>>(wu.zw));
            float4 dp = x0 * w0;
            dp = metal::fma(x1, w1, dp);
            acc += (dp.x + dp.y) + (dp.z + dp.w);
        }
    } else {
        for (uint k = tid; k < p.K; k += 256u) {
            acc = metal::fma(float(x_row[k]), float(w[k]), acc);
        }
    }
    const float sg = simd_sum(acc);
    if (lane == 0u) sg_sums[sgi] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint s = 0u; s < 8u; ++s) total += sg_sums[s];
        y[m] = bfloat16_t(total);
    }
}

// ---------------------------------------------------------------------------
// 4. Deterministic Row-Invariant Affine Q4-G64 GEMM (`qs_q4_g64_gemm_bf16`)
//    Matches MLX `quantized_matmul(x, w_q, scales, biases, transpose=true, group_size=64, bits=4)`.
//    Grid: (M, ceil(N / 8), 1) threadgroups, TG: (64, 1, 1).
// ---------------------------------------------------------------------------
kernel void qs_q4_g64_gemm_bf16(
    const device bfloat16_t* x      [[buffer(0)]], // [M, K]
    const device uint* w_q          [[buffer(1)]], // [N, K/8]
    const device bfloat16_t* scales [[buffer(2)]], // [N, K/64]
    const device bfloat16_t* biases [[buffer(3)]], // [N, K/64]
    device bfloat16_t* y            [[buffer(4)]], // [M, N]
    constant QsGemmParams& p        [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sgi                        [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]) {
    const uint m = tgid.x;
    const uint n = tgid.y * 8u + sgi * 4u + (lane >> 3);
    const uint lk = lane & 7u;
    if (m >= p.M || n >= p.N) return;

    const uint ng64 = p.K >> 6;
    const device bfloat16_t* x_row = x + size_t(m) * size_t(p.K);
    const device uint* w_row = w_q + size_t(n) * size_t(p.K >> 3);
    const device bfloat16_t* s_row = scales + size_t(n) * size_t(ng64);
    const device bfloat16_t* b_row = biases + size_t(n) * size_t(ng64);

    const ushort4 q4_mask = ushort4(0x6400u);
    const half4 q4_bias = half4(1024.0h);
    const bool x_al16 = (reinterpret_cast<ulong>(x_row) & 15ul) == 0ul;

    float acc = 0.0f;
    // 8 lanes cover one 64-element group (8 elements = 1 uint32 word per lane).
    for (uint g = 0; g < ng64; ++g) {
        const uint k = g * 64u + lk * 8u;
        const uint uv = w_row[g * 8u + lk];
        const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
        const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
        const float4 w0 = float4(as_type<half4>(nl | q4_mask) - q4_bias);
        const float4 w1 = float4(as_type<half4>(nh | q4_mask) - q4_bias);

        float4 x0, x1;
        if (x_al16) {
            const uint4 xu = *(const device uint4*)(x_row + k);
            x0 = float4(as_type<vec<bfloat16_t, 4>>(xu.xy));
            x1 = float4(as_type<vec<bfloat16_t, 4>>(xu.zw));
        } else {
            x0 = float4(float(x_row[k + 0]), float(x_row[k + 1]), float(x_row[k + 2]), float(x_row[k + 3]));
            x1 = float4(float(x_row[k + 4]), float(x_row[k + 5]), float(x_row[k + 6]), float(x_row[k + 7]));
        }
        float4 dp = metal::fma(x0, w0, float4(0.0f));
        dp = metal::fma(x1, w1, dp);
        const float4 xs = x0 + x1;
        const float d = (dp.x + dp.y) + (dp.z + dp.w);
        const float s_sum = (xs.x + xs.y) + (xs.z + xs.w);
        const float ws = float(s_row[g]);
        const float wb = float(b_row[g]);
        acc = metal::fma(d, ws, metal::fma(s_sum, wb, acc));
    }

    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (lk == 0u) {
        y[size_t(m) * size_t(p.N) + size_t(n)] = bfloat16_t(acc);
    }
}

// ---------------------------------------------------------------------------
// 4b. High-Occupancy Single-Dequant Multi-Row Affine Q4-G64 GEMM
//     (`qs_q4_g64_gemm_bm4_bf16`, `qs_q4_g64_gemm_bm8_bf16`)
//     Matches `qs_q4_g64_gemm_bf16` with exact 0-ULP bit-for-bit row invariance across M = 1..15
//     (zero BF16 weight truncation, identical 8-lane K-split, FP32 fma(d, ws, fma(s_sum, wb, acc)),
//     4/2/1 butterfly reduction).
//     Tile: BM = 4 or 8 rows x BN = 4 cols, TG = 32 threads (1 simdgroup = 4 cols x 8 lanes/col).
//     - 100% single weight/scale/bias load & single nibble-unpack shared across all BM rows
//       (eliminates the 2x redundant dequant & 50% idle lanes of the old 16-lane split-row BM=8).
//     - 4x higher TG count for small/medium N (N=512 -> 128 TGs, N=2048 -> 512 TGs on 80 M5 Ultra cores).
//     - Software-pipelined next-group Q4/scale/bias prefetch overlapped with row FMA chains.
//     Grid: (ceil(M / BM), ceil(N / 4), 1) threadgroups, TG: (32, 1, 1).
// ---------------------------------------------------------------------------
inline float qs_q4_g64_acc_row_al16(
    const device bfloat16_t* x_ptr,
    float4 w0,
    float4 w1,
    float ws,
    float wb,
    float acc) {
    const uint4 xu = *(const device uint4*)(x_ptr);
    const float4 x0 = float4(as_type<vec<bfloat16_t, 4>>(xu.xy));
    const float4 x1 = float4(as_type<vec<bfloat16_t, 4>>(xu.zw));
    float4 dp = metal::fma(x0, w0, float4(0.0f));
    dp = metal::fma(x1, w1, dp);
    const float4 xs = x0 + x1;
    const float d = (dp.x + dp.y) + (dp.z + dp.w);
    const float s_sum = (xs.x + xs.y) + (xs.z + xs.w);
    return metal::fma(d, ws, metal::fma(s_sum, wb, acc));
}

inline float qs_q4_g64_acc_row_unaligned(
    const device bfloat16_t* x_ptr,
    float4 w0,
    float4 w1,
    float ws,
    float wb,
    float acc) {
    const float4 x0 = float4(float(x_ptr[0]), float(x_ptr[1]), float(x_ptr[2]), float(x_ptr[3]));
    const float4 x1 = float4(float(x_ptr[4]), float(x_ptr[5]), float(x_ptr[6]), float(x_ptr[7]));
    float4 dp = metal::fma(x0, w0, float4(0.0f));
    dp = metal::fma(x1, w1, dp);
    const float4 xs = x0 + x1;
    const float d = (dp.x + dp.y) + (dp.z + dp.w);
    const float s_sum = (xs.x + xs.y) + (xs.z + xs.w);
    return metal::fma(d, ws, metal::fma(s_sum, wb, acc));
}

inline void qs_q4_g64_reduce_store(
    float acc,
    uint lk,
    device bfloat16_t* dst) {
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (lk == 0u) *dst = bfloat16_t(acc);
}

kernel void qs_q4_g64_gemm_bm4_bf16(
    const device bfloat16_t* x      [[buffer(0)]], // [M, K]
    const device uint* w_q          [[buffer(1)]], // [N, K/8]
    const device bfloat16_t* scales [[buffer(2)]], // [N, K/64]
    const device bfloat16_t* biases [[buffer(3)]], // [N, K/64]
    device bfloat16_t* y            [[buffer(4)]], // [M, N]
    constant QsGemmParams& p        [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]]) {
    const uint m0 = tgid.x * 4u;
    const uint n = tgid.y * 4u + (lane >> 3);
    const uint lk = lane & 7u;
    if (m0 >= p.M || n >= p.N) return;

    const uint m_len = min(4u, p.M - m0);
    const uint ng64 = p.K >> 6;
    const size_t stride_k = size_t(p.K);
    const device uint* w_ptr = w_q + size_t(n) * size_t(p.K >> 3) + size_t(lk);
    const device bfloat16_t* s_row = scales + size_t(n) * size_t(ng64);
    const device bfloat16_t* b_row = biases + size_t(n) * size_t(ng64);
    const device bfloat16_t* x_base = x + size_t(m0) * stride_k + size_t(lk) * 8u;

    const ushort4 q4_mask = ushort4(0x6400u);
    const half4 q4_bias = half4(1024.0h);
    const bool x_al16 = ((reinterpret_cast<ulong>(x) & 15ul) == 0ul) && ((p.K & 7u) == 0u);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    if (x_al16 && m_len == 4u) {
        if (ng64 > 0u) {
            uint uv = w_ptr[0];
            float ws = float(s_row[0]);
            float wb = float(b_row[0]);
            const uint ng_m1 = ng64 - 1u;
            #pragma clang loop unroll_count(2)
            for (uint g = 0u; g < ng_m1; ++g) {
                const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
                const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
                const float4 w0 = float4(as_type<half4>(nl | q4_mask) - q4_bias);
                const float4 w1 = float4(as_type<half4>(nh | q4_mask) - q4_bias);
                const float cur_ws = ws;
                const float cur_wb = wb;

                uv = w_ptr[size_t(g + 1u) * 8u];
                ws = float(s_row[g + 1u]);
                wb = float(b_row[g + 1u]);

                const device bfloat16_t* x_g = x_base + size_t(g) * 64u;
                acc0 = qs_q4_g64_acc_row_al16(x_g + 0u * stride_k, w0, w1, cur_ws, cur_wb, acc0);
                acc1 = qs_q4_g64_acc_row_al16(x_g + 1u * stride_k, w0, w1, cur_ws, cur_wb, acc1);
                acc2 = qs_q4_g64_acc_row_al16(x_g + 2u * stride_k, w0, w1, cur_ws, cur_wb, acc2);
                acc3 = qs_q4_g64_acc_row_al16(x_g + 3u * stride_k, w0, w1, cur_ws, cur_wb, acc3);
            }
            {
                const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
                const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
                const float4 w0 = float4(as_type<half4>(nl | q4_mask) - q4_bias);
                const float4 w1 = float4(as_type<half4>(nh | q4_mask) - q4_bias);
                const device bfloat16_t* x_g = x_base + size_t(ng_m1) * 64u;
                acc0 = qs_q4_g64_acc_row_al16(x_g + 0u * stride_k, w0, w1, ws, wb, acc0);
                acc1 = qs_q4_g64_acc_row_al16(x_g + 1u * stride_k, w0, w1, ws, wb, acc1);
                acc2 = qs_q4_g64_acc_row_al16(x_g + 2u * stride_k, w0, w1, ws, wb, acc2);
                acc3 = qs_q4_g64_acc_row_al16(x_g + 3u * stride_k, w0, w1, ws, wb, acc3);
            }
        }
    } else if (x_al16) {
        if (ng64 > 0u) {
            uint uv = w_ptr[0];
            float ws = float(s_row[0]);
            float wb = float(b_row[0]);
            const uint ng_m1 = ng64 - 1u;
            #pragma clang loop unroll_count(2)
            for (uint g = 0u; g < ng_m1; ++g) {
                const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
                const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
                const float4 w0 = float4(as_type<half4>(nl | q4_mask) - q4_bias);
                const float4 w1 = float4(as_type<half4>(nh | q4_mask) - q4_bias);
                const float cur_ws = ws;
                const float cur_wb = wb;

                uv = w_ptr[size_t(g + 1u) * 8u];
                ws = float(s_row[g + 1u]);
                wb = float(b_row[g + 1u]);

                const device bfloat16_t* x_g = x_base + size_t(g) * 64u;
                acc0 = qs_q4_g64_acc_row_al16(x_g + 0u * stride_k, w0, w1, cur_ws, cur_wb, acc0);
                if (m_len > 1u) acc1 = qs_q4_g64_acc_row_al16(x_g + 1u * stride_k, w0, w1, cur_ws, cur_wb, acc1);
                if (m_len > 2u) acc2 = qs_q4_g64_acc_row_al16(x_g + 2u * stride_k, w0, w1, cur_ws, cur_wb, acc2);
            }
            {
                const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
                const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
                const float4 w0 = float4(as_type<half4>(nl | q4_mask) - q4_bias);
                const float4 w1 = float4(as_type<half4>(nh | q4_mask) - q4_bias);
                const device bfloat16_t* x_g = x_base + size_t(ng_m1) * 64u;
                acc0 = qs_q4_g64_acc_row_al16(x_g + 0u * stride_k, w0, w1, ws, wb, acc0);
                if (m_len > 1u) acc1 = qs_q4_g64_acc_row_al16(x_g + 1u * stride_k, w0, w1, ws, wb, acc1);
                if (m_len > 2u) acc2 = qs_q4_g64_acc_row_al16(x_g + 2u * stride_k, w0, w1, ws, wb, acc2);
            }
        }
    } else {
        for (uint g = 0u; g < ng64; ++g) {
            const uint uv = w_ptr[size_t(g) * 8u];
            const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
            const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
            const float4 w0 = float4(as_type<half4>(nl | q4_mask) - q4_bias);
            const float4 w1 = float4(as_type<half4>(nh | q4_mask) - q4_bias);
            const float ws = float(s_row[g]);
            const float wb = float(b_row[g]);

            const device bfloat16_t* x_g = x_base + size_t(g) * 64u;
            acc0 = qs_q4_g64_acc_row_unaligned(x_g + 0u * stride_k, w0, w1, ws, wb, acc0);
            if (m_len > 1u) acc1 = qs_q4_g64_acc_row_unaligned(x_g + 1u * stride_k, w0, w1, ws, wb, acc1);
            if (m_len > 2u) acc2 = qs_q4_g64_acc_row_unaligned(x_g + 2u * stride_k, w0, w1, ws, wb, acc2);
            if (m_len > 3u) acc3 = qs_q4_g64_acc_row_unaligned(x_g + 3u * stride_k, w0, w1, ws, wb, acc3);
        }
    }

    const size_t stride_n = size_t(p.N);
    device bfloat16_t* y_col = y + size_t(m0) * stride_n + size_t(n);
    qs_q4_g64_reduce_store(acc0, lk, y_col + 0u * stride_n);
    if (m_len > 1u) qs_q4_g64_reduce_store(acc1, lk, y_col + 1u * stride_n);
    if (m_len > 2u) qs_q4_g64_reduce_store(acc2, lk, y_col + 2u * stride_n);
    if (m_len > 3u) qs_q4_g64_reduce_store(acc3, lk, y_col + 3u * stride_n);
}

kernel void qs_q4_g64_gemm_bm8_bf16(
    const device bfloat16_t* x      [[buffer(0)]], // [M, K]
    const device uint* w_q          [[buffer(1)]], // [N, K/8]
    const device bfloat16_t* scales [[buffer(2)]], // [N, K/64]
    const device bfloat16_t* biases [[buffer(3)]], // [N, K/64]
    device bfloat16_t* y            [[buffer(4)]], // [M, N]
    constant QsGemmParams& p        [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]]) {
    const uint m0 = tgid.x * 8u;
    const uint n = tgid.y * 4u + (lane >> 3);
    const uint lk = lane & 7u;
    if (m0 >= p.M || n >= p.N) return;

    const uint m_len = min(8u, p.M - m0);
    const uint ng64 = p.K >> 6;
    const size_t stride_k = size_t(p.K);
    const device uint* w_ptr = w_q + size_t(n) * size_t(p.K >> 3) + size_t(lk);
    const device bfloat16_t* s_row = scales + size_t(n) * size_t(ng64);
    const device bfloat16_t* b_row = biases + size_t(n) * size_t(ng64);
    const device bfloat16_t* x_base = x + size_t(m0) * stride_k + size_t(lk) * 8u;

    const ushort4 q4_mask = ushort4(0x6400u);
    const half4 q4_bias = half4(1024.0h);
    const bool x_al16 = ((reinterpret_cast<ulong>(x) & 15ul) == 0ul) && ((p.K & 7u) == 0u);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    float acc4 = 0.0f;
    float acc5 = 0.0f;
    float acc6 = 0.0f;
    float acc7 = 0.0f;

    if (x_al16 && m_len == 8u) {
        if (ng64 > 0u) {
            uint uv = w_ptr[0];
            float ws = float(s_row[0]);
            float wb = float(b_row[0]);
            const uint ng_m1 = ng64 - 1u;
            #pragma clang loop unroll_count(2)
            for (uint g = 0u; g < ng_m1; ++g) {
                const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
                const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
                const float4 w0 = float4(as_type<half4>(nl | q4_mask) - q4_bias);
                const float4 w1 = float4(as_type<half4>(nh | q4_mask) - q4_bias);
                const float cur_ws = ws;
                const float cur_wb = wb;

                uv = w_ptr[size_t(g + 1u) * 8u];
                ws = float(s_row[g + 1u]);
                wb = float(b_row[g + 1u]);

                const device bfloat16_t* x_g = x_base + size_t(g) * 64u;
                acc0 = qs_q4_g64_acc_row_al16(x_g + 0u * stride_k, w0, w1, cur_ws, cur_wb, acc0);
                acc1 = qs_q4_g64_acc_row_al16(x_g + 1u * stride_k, w0, w1, cur_ws, cur_wb, acc1);
                acc2 = qs_q4_g64_acc_row_al16(x_g + 2u * stride_k, w0, w1, cur_ws, cur_wb, acc2);
                acc3 = qs_q4_g64_acc_row_al16(x_g + 3u * stride_k, w0, w1, cur_ws, cur_wb, acc3);
                acc4 = qs_q4_g64_acc_row_al16(x_g + 4u * stride_k, w0, w1, cur_ws, cur_wb, acc4);
                acc5 = qs_q4_g64_acc_row_al16(x_g + 5u * stride_k, w0, w1, cur_ws, cur_wb, acc5);
                acc6 = qs_q4_g64_acc_row_al16(x_g + 6u * stride_k, w0, w1, cur_ws, cur_wb, acc6);
                acc7 = qs_q4_g64_acc_row_al16(x_g + 7u * stride_k, w0, w1, cur_ws, cur_wb, acc7);
            }
            {
                const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
                const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
                const float4 w0 = float4(as_type<half4>(nl | q4_mask) - q4_bias);
                const float4 w1 = float4(as_type<half4>(nh | q4_mask) - q4_bias);
                const device bfloat16_t* x_g = x_base + size_t(ng_m1) * 64u;
                acc0 = qs_q4_g64_acc_row_al16(x_g + 0u * stride_k, w0, w1, ws, wb, acc0);
                acc1 = qs_q4_g64_acc_row_al16(x_g + 1u * stride_k, w0, w1, ws, wb, acc1);
                acc2 = qs_q4_g64_acc_row_al16(x_g + 2u * stride_k, w0, w1, ws, wb, acc2);
                acc3 = qs_q4_g64_acc_row_al16(x_g + 3u * stride_k, w0, w1, ws, wb, acc3);
                acc4 = qs_q4_g64_acc_row_al16(x_g + 4u * stride_k, w0, w1, ws, wb, acc4);
                acc5 = qs_q4_g64_acc_row_al16(x_g + 5u * stride_k, w0, w1, ws, wb, acc5);
                acc6 = qs_q4_g64_acc_row_al16(x_g + 6u * stride_k, w0, w1, ws, wb, acc6);
                acc7 = qs_q4_g64_acc_row_al16(x_g + 7u * stride_k, w0, w1, ws, wb, acc7);
            }
        }
    } else if (x_al16) {
        if (ng64 > 0u) {
            uint uv = w_ptr[0];
            float ws = float(s_row[0]);
            float wb = float(b_row[0]);
            const uint ng_m1 = ng64 - 1u;
            #pragma clang loop unroll_count(2)
            for (uint g = 0u; g < ng_m1; ++g) {
                const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
                const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
                const float4 w0 = float4(as_type<half4>(nl | q4_mask) - q4_bias);
                const float4 w1 = float4(as_type<half4>(nh | q4_mask) - q4_bias);
                const float cur_ws = ws;
                const float cur_wb = wb;

                uv = w_ptr[size_t(g + 1u) * 8u];
                ws = float(s_row[g + 1u]);
                wb = float(b_row[g + 1u]);

                const device bfloat16_t* x_g = x_base + size_t(g) * 64u;
                acc0 = qs_q4_g64_acc_row_al16(x_g + 0u * stride_k, w0, w1, cur_ws, cur_wb, acc0);
                if (m_len > 1u) acc1 = qs_q4_g64_acc_row_al16(x_g + 1u * stride_k, w0, w1, cur_ws, cur_wb, acc1);
                if (m_len > 2u) acc2 = qs_q4_g64_acc_row_al16(x_g + 2u * stride_k, w0, w1, cur_ws, cur_wb, acc2);
                if (m_len > 3u) acc3 = qs_q4_g64_acc_row_al16(x_g + 3u * stride_k, w0, w1, cur_ws, cur_wb, acc3);
                if (m_len > 4u) acc4 = qs_q4_g64_acc_row_al16(x_g + 4u * stride_k, w0, w1, cur_ws, cur_wb, acc4);
                if (m_len > 5u) acc5 = qs_q4_g64_acc_row_al16(x_g + 5u * stride_k, w0, w1, cur_ws, cur_wb, acc5);
                if (m_len > 6u) acc6 = qs_q4_g64_acc_row_al16(x_g + 6u * stride_k, w0, w1, cur_ws, cur_wb, acc6);
            }
            {
                const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
                const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
                const float4 w0 = float4(as_type<half4>(nl | q4_mask) - q4_bias);
                const float4 w1 = float4(as_type<half4>(nh | q4_mask) - q4_bias);
                const device bfloat16_t* x_g = x_base + size_t(ng_m1) * 64u;
                acc0 = qs_q4_g64_acc_row_al16(x_g + 0u * stride_k, w0, w1, ws, wb, acc0);
                if (m_len > 1u) acc1 = qs_q4_g64_acc_row_al16(x_g + 1u * stride_k, w0, w1, ws, wb, acc1);
                if (m_len > 2u) acc2 = qs_q4_g64_acc_row_al16(x_g + 2u * stride_k, w0, w1, ws, wb, acc2);
                if (m_len > 3u) acc3 = qs_q4_g64_acc_row_al16(x_g + 3u * stride_k, w0, w1, ws, wb, acc3);
                if (m_len > 4u) acc4 = qs_q4_g64_acc_row_al16(x_g + 4u * stride_k, w0, w1, ws, wb, acc4);
                if (m_len > 5u) acc5 = qs_q4_g64_acc_row_al16(x_g + 5u * stride_k, w0, w1, ws, wb, acc5);
                if (m_len > 6u) acc6 = qs_q4_g64_acc_row_al16(x_g + 6u * stride_k, w0, w1, ws, wb, acc6);
            }
        }
    } else {
        for (uint g = 0u; g < ng64; ++g) {
            const uint uv = w_ptr[size_t(g) * 8u];
            const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
            const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
            const float4 w0 = float4(as_type<half4>(nl | q4_mask) - q4_bias);
            const float4 w1 = float4(as_type<half4>(nh | q4_mask) - q4_bias);
            const float ws = float(s_row[g]);
            const float wb = float(b_row[g]);

            const device bfloat16_t* x_g = x_base + size_t(g) * 64u;
            acc0 = qs_q4_g64_acc_row_unaligned(x_g + 0u * stride_k, w0, w1, ws, wb, acc0);
            if (m_len > 1u) acc1 = qs_q4_g64_acc_row_unaligned(x_g + 1u * stride_k, w0, w1, ws, wb, acc1);
            if (m_len > 2u) acc2 = qs_q4_g64_acc_row_unaligned(x_g + 2u * stride_k, w0, w1, ws, wb, acc2);
            if (m_len > 3u) acc3 = qs_q4_g64_acc_row_unaligned(x_g + 3u * stride_k, w0, w1, ws, wb, acc3);
            if (m_len > 4u) acc4 = qs_q4_g64_acc_row_unaligned(x_g + 4u * stride_k, w0, w1, ws, wb, acc4);
            if (m_len > 5u) acc5 = qs_q4_g64_acc_row_unaligned(x_g + 5u * stride_k, w0, w1, ws, wb, acc5);
            if (m_len > 6u) acc6 = qs_q4_g64_acc_row_unaligned(x_g + 6u * stride_k, w0, w1, ws, wb, acc6);
            if (m_len > 7u) acc7 = qs_q4_g64_acc_row_unaligned(x_g + 7u * stride_k, w0, w1, ws, wb, acc7);
        }
    }

    const size_t stride_n = size_t(p.N);
    device bfloat16_t* y_col = y + size_t(m0) * stride_n + size_t(n);
    qs_q4_g64_reduce_store(acc0, lk, y_col + 0u * stride_n);
    if (m_len > 1u) qs_q4_g64_reduce_store(acc1, lk, y_col + 1u * stride_n);
    if (m_len > 2u) qs_q4_g64_reduce_store(acc2, lk, y_col + 2u * stride_n);
    if (m_len > 3u) qs_q4_g64_reduce_store(acc3, lk, y_col + 3u * stride_n);
    if (m_len > 4u) qs_q4_g64_reduce_store(acc4, lk, y_col + 4u * stride_n);
    if (m_len > 5u) qs_q4_g64_reduce_store(acc5, lk, y_col + 5u * stride_n);
    if (m_len > 6u) qs_q4_g64_reduce_store(acc6, lk, y_col + 6u * stride_n);
    if (m_len > 7u) qs_q4_g64_reduce_store(acc7, lk, y_col + 7u * stride_n);
}

// ---------------------------------------------------------------------------
// 4c. Shape-Optimized Multi-Row Affine Q2-G64 GEMM (`qs_q2_g64_gemm_bm4_bf16`, `qs_q2_g64_gemm_bm8_bf16`)
//     Matches MLX `quantized_matmul(x, w_q, scales, biases, transpose=true, group_size=64, bits=2)`.
//     Each 64-element group packs into 4 uint32 words (16 x 2-bit unsigned ints per uint32).
//     4 lanes (lk = 0..3) cover one 64-element group: 1 uint32 (16 contiguous weights) per lane,
//     coalescing a full 16-byte uint4 weight group across 4 adjacent lanes, and 2x uint4 = 16
//     BF16 activations per lane.
//     Both kernels share `qs_q2_g64_acc_row` and 4-lane butterfly reduction (2, 1) -> exact 0-ULP
//     bit-for-bit row invariance across ALL M >= 1 (`M = 1` vs `M = 4` vs `M = 7` vs `M = 8` vs `M = 12`).
//     - `qs_q2_g64_gemm_bm4_bf16`: BM = 4, BN = 32, TG = 128 (4 sgs x 8 cols/sg x 4 lanes/col).
//       Zero idle lanes for M = 1..4 (grid: ceil(M / 4), ceil(N / 32), 1).
//     - `qs_q2_g64_gemm_bm8_bf16`: BM = 8, BN = 16, TG = 128 (4 sgs x 4 cols/sg x 2 lockstep row-halves x 4 lanes/col).
//       Up to 8x DRAM weight reuse for M >= 5 (safe for all M >= 1; grid: ceil(M / 8), ceil(N / 16), 1).
// ---------------------------------------------------------------------------
inline float qs_q2_g64_acc_row(
    const device bfloat16_t* x_row,
    uint k,
    bool x_al16,
    half4 w0,
    half4 w1,
    half4 w2,
    half4 w3,
    float ws,
    float wb,
    float acc) {
    float4 x0, x1, x2, x3;
    if (x_al16) {
        const uint4 xu0 = *(const device uint4*)(x_row + k);
        const uint4 xu1 = *(const device uint4*)(x_row + k + 8u);
        x0 = float4(as_type<vec<bfloat16_t, 4>>(xu0.xy));
        x1 = float4(as_type<vec<bfloat16_t, 4>>(xu0.zw));
        x2 = float4(as_type<vec<bfloat16_t, 4>>(xu1.xy));
        x3 = float4(as_type<vec<bfloat16_t, 4>>(xu1.zw));
    } else {
        x0 = float4(float(x_row[k +  0u]), float(x_row[k +  1u]), float(x_row[k +  2u]), float(x_row[k +  3u]));
        x1 = float4(float(x_row[k +  4u]), float(x_row[k +  5u]), float(x_row[k +  6u]), float(x_row[k +  7u]));
        x2 = float4(float(x_row[k +  8u]), float(x_row[k +  9u]), float(x_row[k + 10u]), float(x_row[k + 11u]));
        x3 = float4(float(x_row[k + 12u]), float(x_row[k + 13u]), float(x_row[k + 14u]), float(x_row[k + 15u]));
    }
    float4 dp = metal::fma(x0, float4(w0), float4(0.0f));
    dp = metal::fma(x1, float4(w1), dp);
    dp = metal::fma(x2, float4(w2), dp);
    dp = metal::fma(x3, float4(w3), dp);
    const float4 xs = (x0 + x1) + (x2 + x3);
    const float d = (dp.x + dp.y) + (dp.z + dp.w);
    const float s_sum = (xs.x + xs.y) + (xs.z + xs.w);
    return metal::fma(d, ws, metal::fma(s_sum, wb, acc));
}

kernel void qs_q2_g64_gemm_bm4_bf16(
    const device bfloat16_t* x      [[buffer(0)]], // [M, K]
    const device uint* w_q          [[buffer(1)]], // [N, K/16]
    const device bfloat16_t* scales [[buffer(2)]], // [N, K/64]
    const device bfloat16_t* biases [[buffer(3)]], // [N, K/64]
    device bfloat16_t* y            [[buffer(4)]], // [M, N]
    constant QsGemmParams& p        [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sgi                        [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]) {
    const uint m0 = tgid.x * 4u;
    const uint n = tgid.y * 32u + sgi * 8u + (lane >> 2);
    const uint lk = lane & 3u;
    if (m0 >= p.M || n >= p.N) return;

    const uint r_cnt = min(4u, p.M - m0);
    const uint ng64 = p.K >> 6;
    const device uint* w_row = w_q + size_t(n) * size_t(p.K >> 4);
    const device bfloat16_t* s_row = scales + size_t(n) * size_t(ng64);
    const device bfloat16_t* b_row = biases + size_t(n) * size_t(ng64);

    const device bfloat16_t* x_r0 = x + size_t(m0) * size_t(p.K);
    const device bfloat16_t* x_r1 = x + size_t(m0 + ((r_cnt > 1u) ? 1u : 0u)) * size_t(p.K);
    const device bfloat16_t* x_r2 = x + size_t(m0 + ((r_cnt > 2u) ? 2u : 0u)) * size_t(p.K);
    const device bfloat16_t* x_r3 = x + size_t(m0 + ((r_cnt > 3u) ? 3u : 0u)) * size_t(p.K);

    const ushort4 q2_mask = ushort4(0x6400u);
    const half4 q2_bias = half4(1024.0h);
    const bool x_al16 = ((reinterpret_cast<ulong>(x) & 15ul) == 0ul) && ((p.K & 7u) == 0u);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    for (uint g = 0; g < ng64; ++g) {
        const uint k = g * 64u + lk * 16u;
        const uint uv = w_row[g * 4u + lk];
        const ushort4 q0 = ushort4(uv,       uv >>  2, uv >>  4, uv >>  6) & ushort4(3u);
        const ushort4 q1 = ushort4(uv >>  8, uv >> 10, uv >> 12, uv >> 14) & ushort4(3u);
        const ushort4 q2 = ushort4(uv >> 16, uv >> 18, uv >> 20, uv >> 22) & ushort4(3u);
        const ushort4 q3 = ushort4(uv >> 24, uv >> 26, uv >> 28, uv >> 30) & ushort4(3u);
        const half4 w0 = as_type<half4>(q0 | q2_mask) - q2_bias;
        const half4 w1 = as_type<half4>(q1 | q2_mask) - q2_bias;
        const half4 w2 = as_type<half4>(q2 | q2_mask) - q2_bias;
        const half4 w3 = as_type<half4>(q3 | q2_mask) - q2_bias;
        const float ws = float(s_row[g]);
        const float wb = float(b_row[g]);

        acc0 = qs_q2_g64_acc_row(x_r0, k, x_al16, w0, w1, w2, w3, ws, wb, acc0);
        if (r_cnt > 1u) acc1 = qs_q2_g64_acc_row(x_r1, k, x_al16, w0, w1, w2, w3, ws, wb, acc1);
        if (r_cnt > 2u) acc2 = qs_q2_g64_acc_row(x_r2, k, x_al16, w0, w1, w2, w3, ws, wb, acc2);
        if (r_cnt > 3u) acc3 = qs_q2_g64_acc_row(x_r3, k, x_al16, w0, w1, w2, w3, ws, wb, acc3);
    }

    acc0 += simd_shuffle_xor(acc0, 2);
    acc0 += simd_shuffle_xor(acc0, 1);
    if (lk == 0u) y[size_t(m0 + 0u) * size_t(p.N) + size_t(n)] = bfloat16_t(acc0);

    if (r_cnt > 1u) {
        acc1 += simd_shuffle_xor(acc1, 2);
        acc1 += simd_shuffle_xor(acc1, 1);
        if (lk == 0u) y[size_t(m0 + 1u) * size_t(p.N) + size_t(n)] = bfloat16_t(acc1);
    }
    if (r_cnt > 2u) {
        acc2 += simd_shuffle_xor(acc2, 2);
        acc2 += simd_shuffle_xor(acc2, 1);
        if (lk == 0u) y[size_t(m0 + 2u) * size_t(p.N) + size_t(n)] = bfloat16_t(acc2);
    }
    if (r_cnt > 3u) {
        acc3 += simd_shuffle_xor(acc3, 2);
        acc3 += simd_shuffle_xor(acc3, 1);
        if (lk == 0u) y[size_t(m0 + 3u) * size_t(p.N) + size_t(n)] = bfloat16_t(acc3);
    }
}

kernel void qs_q2_g64_gemm_bm8_bf16(
    const device bfloat16_t* x      [[buffer(0)]], // [M, K]
    const device uint* w_q          [[buffer(1)]], // [N, K/16]
    const device bfloat16_t* scales [[buffer(2)]], // [N, K/64]
    const device bfloat16_t* biases [[buffer(3)]], // [N, K/64]
    device bfloat16_t* y            [[buffer(4)]], // [M, N]
    constant QsGemmParams& p        [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sgi                        [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]) {
    const uint m0 = tgid.x * 8u;
    const uint n = tgid.y * 16u + sgi * 4u + (lane >> 3);
    const uint sub = lane & 7u;
    const uint row_half = sub >> 2;
    const uint lk = sub & 3u;
    if (m0 >= p.M || n >= p.N) return;

    const uint m_len = min(8u, p.M - m0);
    const uint r_base = row_half * 4u;
    if (r_base >= m_len) return;
    const uint r_cnt = min(4u, m_len - r_base);
    const uint m_base = m0 + r_base;

    const uint ng64 = p.K >> 6;
    const device uint* w_row = w_q + size_t(n) * size_t(p.K >> 4);
    const device bfloat16_t* s_row = scales + size_t(n) * size_t(ng64);
    const device bfloat16_t* b_row = biases + size_t(n) * size_t(ng64);

    const device bfloat16_t* x_r0 = x + size_t(m_base) * size_t(p.K);
    const device bfloat16_t* x_r1 = x + size_t(m_base + ((r_cnt > 1u) ? 1u : 0u)) * size_t(p.K);
    const device bfloat16_t* x_r2 = x + size_t(m_base + ((r_cnt > 2u) ? 2u : 0u)) * size_t(p.K);
    const device bfloat16_t* x_r3 = x + size_t(m_base + ((r_cnt > 3u) ? 3u : 0u)) * size_t(p.K);

    const ushort4 q2_mask = ushort4(0x6400u);
    const half4 q2_bias = half4(1024.0h);
    const bool x_al16 = ((reinterpret_cast<ulong>(x) & 15ul) == 0ul) && ((p.K & 7u) == 0u);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    for (uint g = 0; g < ng64; ++g) {
        const uint k = g * 64u + lk * 16u;
        const uint uv = w_row[g * 4u + lk];
        const ushort4 q0 = ushort4(uv,       uv >>  2, uv >>  4, uv >>  6) & ushort4(3u);
        const ushort4 q1 = ushort4(uv >>  8, uv >> 10, uv >> 12, uv >> 14) & ushort4(3u);
        const ushort4 q2 = ushort4(uv >> 16, uv >> 18, uv >> 20, uv >> 22) & ushort4(3u);
        const ushort4 q3 = ushort4(uv >> 24, uv >> 26, uv >> 28, uv >> 30) & ushort4(3u);
        const half4 w0 = as_type<half4>(q0 | q2_mask) - q2_bias;
        const half4 w1 = as_type<half4>(q1 | q2_mask) - q2_bias;
        const half4 w2 = as_type<half4>(q2 | q2_mask) - q2_bias;
        const half4 w3 = as_type<half4>(q3 | q2_mask) - q2_bias;
        const float ws = float(s_row[g]);
        const float wb = float(b_row[g]);

        acc0 = qs_q2_g64_acc_row(x_r0, k, x_al16, w0, w1, w2, w3, ws, wb, acc0);
        if (r_cnt > 1u) acc1 = qs_q2_g64_acc_row(x_r1, k, x_al16, w0, w1, w2, w3, ws, wb, acc1);
        if (r_cnt > 2u) acc2 = qs_q2_g64_acc_row(x_r2, k, x_al16, w0, w1, w2, w3, ws, wb, acc2);
        if (r_cnt > 3u) acc3 = qs_q2_g64_acc_row(x_r3, k, x_al16, w0, w1, w2, w3, ws, wb, acc3);
    }

    acc0 += simd_shuffle_xor(acc0, 2);
    acc0 += simd_shuffle_xor(acc0, 1);
    if (lk == 0u) y[size_t(m_base + 0u) * size_t(p.N) + size_t(n)] = bfloat16_t(acc0);

    if (r_cnt > 1u) {
        acc1 += simd_shuffle_xor(acc1, 2);
        acc1 += simd_shuffle_xor(acc1, 1);
        if (lk == 0u) y[size_t(m_base + 1u) * size_t(p.N) + size_t(n)] = bfloat16_t(acc1);
    }
    if (r_cnt > 2u) {
        acc2 += simd_shuffle_xor(acc2, 2);
        acc2 += simd_shuffle_xor(acc2, 1);
        if (lk == 0u) y[size_t(m_base + 2u) * size_t(p.N) + size_t(n)] = bfloat16_t(acc2);
    }
    if (r_cnt > 3u) {
        acc3 += simd_shuffle_xor(acc3, 2);
        acc3 += simd_shuffle_xor(acc3, 1);
        if (lk == 0u) y[size_t(m_base + 3u) * size_t(p.N) + size_t(n)] = bfloat16_t(acc3);
    }
}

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
// 9. Portable Tiled BF16 NN GEMM (`qs_bf16_gemm_nn_tiled`)
//    Works on all Apple7 (M1) through Apple10 (M5) GPUs via `simdgroup_float8x8`.
//    Tile: BM = 32, BN = 32, BK = 32, 4 simdgroups (128 threads/TG), 9 KiB TG mem.
//    Grid: (ceil(M / 32), ceil(N / 32), 1), TG: (128, 1, 1). 100% deterministic.
// ---------------------------------------------------------------------------
kernel void qs_bf16_gemm_nn_tiled(
    const device bfloat16_t* x [[buffer(0)]], // [M, K]
    const device bfloat16_t* w [[buffer(1)]], // [K, N]
    device bfloat16_t* y       [[buffer(2)]], // [M, N]
    constant QsGemmParams& p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sgi                   [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgid.x * 32u;
    const uint n0 = tgid.y * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    // +4 padding eliminates 32-bank conflicts on Apple GPU threadgroup SRAM.
    threadgroup float smA[32][36];
    threadgroup float smB[32][36];

    const uint sgr = sgi >> 1; // 0..1 (16 rows per simdgroup)
    const uint sgc = sgi & 1u; // 0..1 (16 cols per simdgroup)

    simdgroup_float8x8 acc[2][2];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < 2u; ++r) {
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 2u; ++c) {
            acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k0 = 0; k0 < p.K; k0 += 32u) {
        // Cooperatively load 32x32 tiles of A and B (8 elements/thread = 1024 total).
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            const uint r = idx >> 5;
            const uint c = idx & 31u;
            const uint gm = m0 + r;
            const uint gk = k0 + c;
            smA[r][c] = (gm < p.M && gk < p.K)
                ? float(x[size_t(gm) * size_t(p.K) + size_t(gk)])
                : 0.0f;

            const uint bk = k0 + r;
            const uint gn = n0 + c;
            smB[r][c] = (bk < p.K && gn < p.N)
                ? float(w[size_t(bk) * size_t(p.N) + size_t(gn)])
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_float8x8 aM[2];
            simdgroup_float8x8 bM[2];
            simdgroup_load(aM[0], &smA[sgr * 16u + 0u][kk], 36);
            simdgroup_load(aM[1], &smA[sgr * 16u + 8u][kk], 36);
            simdgroup_load(bM[0], &smB[kk][sgc * 16u + 0u], 36);
            simdgroup_load(bM[1], &smB[kk][sgc * 16u + 8u], 36);
            simdgroup_multiply_accumulate(acc[0][0], aM[0], bM[0], acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], aM[0], bM[1], acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], aM[1], bM[0], acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], aM[1], bM[1], acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse smA as scratch for bounds-safe coalesced bf16 output write.
    simdgroup_store(acc[0][0], &smA[sgr * 16u + 0u][sgc * 16u + 0u], 36);
    simdgroup_store(acc[0][1], &smA[sgr * 16u + 0u][sgc * 16u + 8u], 36);
    simdgroup_store(acc[1][0], &smA[sgr * 16u + 8u][sgc * 16u + 0u], 36);
    simdgroup_store(acc[1][1], &smA[sgr * 16u + 8u][sgc * 16u + 8u], 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        const uint r = idx >> 5;
        const uint c = idx & 31u;
        const uint gm = m0 + r;
        const uint gn = n0 + c;
        if (gm < p.M && gn < p.N) {
            y[size_t(gm) * size_t(p.N) + size_t(gn)] = bfloat16_t(smA[r][c]);
        }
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
