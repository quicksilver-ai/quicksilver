// Quicksilver Metal 4.0 NAX (Apple Silicon M5 / Apple9+ MPP) Tiled Matrix Kernels.
// Compiled lazily ONLY when `dev.info.supportsNax()` is true (macOS 26+ / Metal 4.0).
// Bit-for-bit deterministic: fixed K-dimension reduction order, zero float atomics.
#include "qs_kernel.h"
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

typedef bfloat bfloat16_t;

struct QsGemmParams {
    uint M;
    uint N;
    uint K;
    uint swizzle_log;
};

// ---------------------------------------------------------------------------
// 1. Hardware-Accelerated NAX Tiled BF16 GEMM (`qs_bf16_gemm_nt_nax`)
//    Y[M, N] = X[M, K] @ W[N, K]^T
//    Tile: BM = 64, BN = 64, 4 simdgroups (128 threads/threadgroup).
//    Grid: (ceil(M / 64), ceil(N / 64), 1), TG: (128, 1, 1).
// ---------------------------------------------------------------------------
kernel void qs_bf16_gemm_nt_nax(
    device bfloat16_t* x       [[buffer(0)]], // [M, K]
    device bfloat16_t* w       [[buffer(1)]], // [N, K]
    device bfloat16_t* y       [[buffer(2)]], // [M, N]
    constant QsGemmParams& p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]]) {
    const int M = int(p.M);
    const int N = int(p.N);
    const int K = int(p.K);
    int m_tile = int(tgid.x);
    int n_tile = int(tgid.y);
    if (p.swizzle_log > 0u) {
        const uint s = p.swizzle_log;
        const uint tile = 1u << s;
        n_tile = int(tgid.x >> s);
        m_tile = int((tgid.y << s) + (tgid.x & (tile - 1u)));
    }
    const int m0 = m_tile * 64;
    const int n0 = n_tile * 64;
    if (m0 >= M || n0 >= N) return;

    const int m_len = min(64, M - m0);
    const int n_len = min(64, N - n0);

    // Note: metal::tensor dextents<int32_t, 2>(dim0, dim1) has dim0 = innermost (stride 1), dim1 = rows.
    auto tA = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        x + size_t(m0) * size_t(K),
        dextents<int32_t, 2>(K, m_len),
        array<int32_t, 2>({1, K}));
    auto tB = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        w + size_t(n0) * size_t(K),
        dextents<int32_t, 2>(K, n_len),
        array<int32_t, 2>({1, K}));

    constexpr auto desc = matmul2d_descriptor(
        64,
        64,
        static_cast<int>(dynamic_extent),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    op.run(tA, tB, cT);

    if (m_len == 64 && n_len == 64) {
        auto dT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), bfloat16_t>();
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                dT[i] = bfloat16_t(cT[i]);
            }
        }
        auto tC = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
            y + size_t(m0) * size_t(N) + size_t(n0),
            dextents<int32_t, 2>(64, 64),
            array<int32_t, 2>({1, N}));
        dT.store(tC);
    } else {
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                const auto ids = cT.get_multidimensional_index(i);
                const int col = int(ids[0]);
                const int row = int(ids[1]);
                if (row < m_len && col < n_len) {
                    y[size_t(m0 + row) * size_t(N) + size_t(n0 + col)] = bfloat16_t(cT[i]);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Hardware-Accelerated NAX Tiled Affine Q4-G64 GEMM (`qs_q4_g64_gemm_nax_bf16`)
//    Y[M, N] = X[M, K] @ dequant(W_q[N, K/8], scales[N, K/64], biases[N, K/64])^T
//    Tile: BM = 64, BN = 64, BK = 64 (exact 1 group_size=64 block per K-step),
//    4 simdgroups (128 threads/TG), 18 KiB padded double-buffered TG SRAM (stride 72 bf16 =
//    9 uint4 -> zero bank conflicts), software-pipelined dequant overlapped with NAX matmul2d.
//    Grid: (ceil(M / 64), ceil(N / 64), 1), TG: (128, 1, 1).
// ---------------------------------------------------------------------------
kernel void qs_q4_g64_gemm_nax_bf16(
    device bfloat16_t* x            [[buffer(0)]], // [M, K]
    const device uint* w_q          [[buffer(1)]], // [N, K/8]
    const device bfloat16_t* scales [[buffer(2)]], // [N, K/64]
    const device bfloat16_t* biases [[buffer(3)]], // [N, K/64]
    device bfloat16_t* y            [[buffer(4)]], // [M, N]
    constant QsGemmParams& p        [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]) {
    const int M = int(p.M);
    const int N = int(p.N);
    const int K = int(p.K);
    int m_tile = int(tgid.x);
    int n_tile = int(tgid.y);
    if (p.swizzle_log > 0u) {
        const uint s = p.swizzle_log;
        const uint tile = 1u << s;
        n_tile = int(tgid.x >> s);
        m_tile = int((tgid.y << s) + (tgid.x & (tile - 1u)));
    }
    const int m0 = m_tile * 64;
    const int n0 = n_tile * 64;
    if (m0 >= M || n0 >= N) return;

    const int m_len = min(64, M - m0);
    const int n_len = min(64, N - n0);
    const int ng64 = K >> 6;
    const int k_words = K >> 3;

    constexpr uint SMB_STRIDE = 72u;
    alignas(16) threadgroup bfloat16_t smB[2][64 * SMB_STRIDE];

    constexpr auto desc = matmul2d_descriptor(
        64,
        64,
        64,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA0 = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        x + size_t(m0) * size_t(K),
        dextents<int32_t, 2>(64, m_len),
        array<int32_t, 2>({1, K}));
    auto tB0 = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        smB[0],
        dextents<int32_t, 2>(64, 64),
        array<int32_t, 2>({1, int(SMB_STRIDE)}));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    const uint row_b = tid >> 1;      // 0..63
    const uint half_idx = tid & 1u;   // 0..1 (32 elements = 4 uint32 words)
    const int gn = n0 + int(row_b);
    const bool valid_n = (gn < N);
    const bool w_al16 = ((reinterpret_cast<ulong>(w_q) & 15ul) == 0ul);
    const ushort4 q4_mask = ushort4(0x6400u);
    const half4 q4_bias = half4(1024.0h);

    const device uint* w_row = w_q + size_t(gn) * size_t(k_words) + size_t(half_idx) * 4ul;
    const device bfloat16_t* s_row = scales + size_t(gn) * size_t(ng64);
    const device bfloat16_t* b_row = biases + size_t(gn) * size_t(ng64);
    device bfloat16_t* x_m0 = x + size_t(m0) * size_t(K);

    if (ng64 > 0) {
        // Prologue: cooperatively dequantize group g = 0 into smB[0].
        {
            threadgroup uint4* dst_u4 = (threadgroup uint4*)(smB[0] + row_b * SMB_STRIDE + half_idx * 32u);
            if (valid_n) {
                const float ws = float(s_row[0]);
                const float wb = float(b_row[0]);
                const uint4 w4 = w_al16 ? (*(const device uint4*)w_row) : uint4(w_row[0], w_row[1], w_row[2], w_row[3]);
                #pragma clang loop unroll(full)
                for (int wi = 0; wi < 4; ++wi) {
                    const uint uv = w4[wi];
                    const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
                    const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
                    const float4 q0 = float4(as_type<half4>(nl | q4_mask) - q4_bias);
                    const float4 q1 = float4(as_type<half4>(nh | q4_mask) - q4_bias);
                    const vec<bfloat16_t, 4> b0 = vec<bfloat16_t, 4>(metal::fma(q0, ws, wb));
                    const vec<bfloat16_t, 4> b1 = vec<bfloat16_t, 4>(metal::fma(q1, ws, wb));
                    dst_u4[wi] = uint4(as_type<uint2>(b0), as_type<uint2>(b1));
                }
            } else {
                #pragma clang loop unroll(full)
                for (int wi = 0; wi < 4; ++wi) {
                    dst_u4[wi] = uint4(0u);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int g = 0; g < ng64; ++g) {
            const int cur_buf = g & 1;
            const int nxt_buf = cur_buf ^ 1;
            const bool has_nxt = (g + 1 < ng64);

            // Software-pipelined dequant of group g + 1 into disjoint buffer smB[nxt_buf].
            if (has_nxt) {
                threadgroup uint4* dst_u4 = (threadgroup uint4*)(smB[nxt_buf] + row_b * SMB_STRIDE + half_idx * 32u);
                if (valid_n) {
                    const float ws = float(s_row[g + 1]);
                    const float wb = float(b_row[g + 1]);
                    const device uint* wp = w_row + size_t(g + 1) * 8ul;
                    const uint4 w4 = w_al16 ? (*(const device uint4*)wp) : uint4(wp[0], wp[1], wp[2], wp[3]);
                    #pragma clang loop unroll(full)
                    for (int wi = 0; wi < 4; ++wi) {
                        const uint uv = w4[wi];
                        const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
                        const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
                        const float4 q0 = float4(as_type<half4>(nl | q4_mask) - q4_bias);
                        const float4 q1 = float4(as_type<half4>(nh | q4_mask) - q4_bias);
                        const vec<bfloat16_t, 4> b0 = vec<bfloat16_t, 4>(metal::fma(q0, ws, wb));
                        const vec<bfloat16_t, 4> b1 = vec<bfloat16_t, 4>(metal::fma(q1, ws, wb));
                        dst_u4[wi] = uint4(as_type<uint2>(b0), as_type<uint2>(b1));
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (int wi = 0; wi < 4; ++wi) {
                        dst_u4[wi] = uint4(0u);
                    }
                }
            }

            auto tA = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
                x_m0 + size_t(g) * 64ul,
                dextents<int32_t, 2>(64, m_len),
                array<int32_t, 2>({1, K}));
            auto tB = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
                smB[cur_buf],
                dextents<int32_t, 2>(64, 64),
                array<int32_t, 2>({1, int(SMB_STRIDE)}));
            op.run(tA, tB, cT);

            if (has_nxt) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (m_len == 64 && n_len == 64) {
        auto dT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), bfloat16_t>();
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                dT[i] = bfloat16_t(cT[i]);
            }
        }
        auto tC = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
            y + size_t(m0) * size_t(N) + size_t(n0),
            dextents<int32_t, 2>(64, 64),
            array<int32_t, 2>({1, N}));
        dT.store(tC);
    } else {
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                const auto ids = cT.get_multidimensional_index(i);
                const int col = int(ids[0]);
                const int row = int(ids[1]);
                if (row < m_len && col < n_len) {
                    y[size_t(m0 + row) * size_t(N) + size_t(n0 + col)] = bfloat16_t(cT[i]);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2b. Shape-Optimized Small-M NAX Affine Q4-G64 GEMM (`qs_q4_g64_gemm_nax_smallm_bf16`)
//     Targeted at 2 <= M <= 15 (e.g. DFlash2 M=8 draft GEMMs N in {2048, 3072, 12288},
//     K in {2048, 6144}, and small-batch verify).
//     Tile: BM = 16, BN = 16, BK = 64 (1 group_size=64 block per K-step),
//     1 simdgroup (32 threads/TG), 4.5 KiB padded double-buffered TG SRAM (stride 72 bf16 =
//     9 uint4 -> zero 16-way bank conflicts), software-pipelined 128-bit uint4 weight prefetch
//     overlapped with hardware NAX matmul2d.
//     80-core M5 Ultra saturation: N=2048 -> 128 TGs, N=3072 -> 192 TGs, N=12288 -> 768 TGs.
//     Grid: (ceil(M / 16), ceil(N / 16), 1), TG: (32, 1, 1). 100% deterministic, zero atomics.
// ---------------------------------------------------------------------------
kernel void qs_q4_g64_gemm_nax_smallm_bf16(
    device bfloat16_t* x            [[buffer(0)]], // [M, K]
    const device uint* w_q          [[buffer(1)]], // [N, K/8]
    const device bfloat16_t* scales [[buffer(2)]], // [N, K/64]
    const device bfloat16_t* biases [[buffer(3)]], // [N, K/64]
    device bfloat16_t* y            [[buffer(4)]], // [M, N]
    constant QsGemmParams& p        [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]]) {
    const int M = int(p.M);
    const int N = int(p.N);
    const int K = int(p.K);
    const int m0 = int(tgid.x) * 16;
    const int n0 = int(tgid.y) * 16;
    if (m0 >= M || n0 >= N) return;

    const int m_len = min(16, M - m0);
    const int n_len = min(16, N - n0);
    const int ng64 = K >> 6;
    const int k_words = K >> 3;

    // 16 rows x (64 + 8 pad) bf16 = 16 x 9 uint4 per buffer -> 4.5 KiB total, zero bank conflicts.
    threadgroup uint4 smB_u4[2][16 * 9];

    constexpr auto desc = matmul2d_descriptor(
        16,
        16,
        64,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    auto tA0 = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        x + size_t(m0) * size_t(K),
        dextents<int32_t, 2>(64, m_len),
        array<int32_t, 2>({1, K}));
    auto tB0 = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        (threadgroup bfloat16_t*)smB_u4[0],
        dextents<int32_t, 2>(64, 16),
        array<int32_t, 2>({1, 72}));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    const uint row_b = lane >> 1;     // 0..15
    const uint half_idx = lane & 1u;  // 0..1 (32 elements = 4 uint32 words = 1 uint4)
    const int gn = n0 + int(row_b);
    const bool valid_n = (gn < N);
    const bool w_al16 = ((reinterpret_cast<ulong>(w_q) & 15ul) == 0ul);
    const ushort4 q4_mask = ushort4(0x6400u);
    const half4 q4_bias = half4(1024.0h);

    const device uint* w_row = w_q + size_t(gn) * size_t(k_words) + size_t(half_idx) * 4ul;
    const device bfloat16_t* s_row = scales + size_t(gn) * size_t(ng64);
    const device bfloat16_t* b_row = biases + size_t(gn) * size_t(ng64);
    device bfloat16_t* x_m0 = x + size_t(m0) * size_t(K);

    if (ng64 > 0) {
        // Prologue: load & cooperatively dequantize group g = 0 into smB_u4[0].
        {
            threadgroup uint4* dst_u4 = smB_u4[0] + row_b * 9u + half_idx * 4u;
            if (valid_n) {
                const float ws = float(s_row[0]);
                const float wb = float(b_row[0]);
                const uint4 w4 = w_al16
                    ? (*(const device uint4*)w_row)
                    : uint4(w_row[0], w_row[1], w_row[2], w_row[3]);
                #pragma clang loop unroll(full)
                for (int wi = 0; wi < 4; ++wi) {
                    const uint uv = w4[wi];
                    const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
                    const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
                    const float4 q0 = float4(as_type<half4>(nl | q4_mask) - q4_bias);
                    const float4 q1 = float4(as_type<half4>(nh | q4_mask) - q4_bias);
                    const vec<bfloat16_t, 4> b0 = vec<bfloat16_t, 4>(metal::fma(q0, ws, wb));
                    const vec<bfloat16_t, 4> b1 = vec<bfloat16_t, 4>(metal::fma(q1, ws, wb));
                    dst_u4[wi] = uint4(as_type<uint2>(b0), as_type<uint2>(b1));
                }
            } else {
                #pragma clang loop unroll(full)
                for (int wi = 0; wi < 4; ++wi) {
                    dst_u4[wi] = uint4(0u);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (int g = 0; g < ng64; ++g) {
            const int cur_buf = g & 1;
            const int nxt_buf = cur_buf ^ 1;
            const bool has_nxt = (g + 1 < ng64);

            // 1. Prefetch group g + 1 weights/scales/biases from DRAM before NAX MMA.
            uint4 nxt_w4 = uint4(0u);
            float nxt_ws = 0.0f;
            float nxt_wb = 0.0f;
            if (has_nxt && valid_n) {
                const device uint* wp = w_row + size_t(g + 1) * 8ul;
                nxt_w4 = w_al16 ? (*(const device uint4*)wp) : uint4(wp[0], wp[1], wp[2], wp[3]);
                nxt_ws = float(s_row[g + 1]);
                nxt_wb = float(b_row[g + 1]);
            }

            // 2. Hardware NAX 16x16x64 MMA on smB_u4[cur_buf] overlapped with g + 1 DRAM fetch.
            auto tA = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
                x_m0 + size_t(g) * 64ul,
                dextents<int32_t, 2>(64, m_len),
                array<int32_t, 2>({1, K}));
            auto tB = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
                (threadgroup bfloat16_t*)smB_u4[cur_buf],
                dextents<int32_t, 2>(64, 16),
                array<int32_t, 2>({1, 72}));
            op.run(tA, tB, cT);

            // 3. Unpack prefetched group g + 1 into smB_u4[nxt_buf].
            if (has_nxt) {
                threadgroup uint4* dst_u4 = smB_u4[nxt_buf] + row_b * 9u + half_idx * 4u;
                if (valid_n) {
                    #pragma clang loop unroll(full)
                    for (int wi = 0; wi < 4; ++wi) {
                        const uint uv = nxt_w4[wi];
                        const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
                        const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
                        const float4 q0 = float4(as_type<half4>(nl | q4_mask) - q4_bias);
                        const float4 q1 = float4(as_type<half4>(nh | q4_mask) - q4_bias);
                        const vec<bfloat16_t, 4> b0 = vec<bfloat16_t, 4>(metal::fma(q0, nxt_ws, nxt_wb));
                        const vec<bfloat16_t, 4> b1 = vec<bfloat16_t, 4>(metal::fma(q1, nxt_ws, nxt_wb));
                        dst_u4[wi] = uint4(as_type<uint2>(b0), as_type<uint2>(b1));
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (int wi = 0; wi < 4; ++wi) {
                        dst_u4[wi] = uint4(0u);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (m_len == 16 && n_len == 16) {
        auto dT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), bfloat16_t>();
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                dT[i] = bfloat16_t(cT[i]);
            }
        }
        auto tC = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
            y + size_t(m0) * size_t(N) + size_t(n0),
            dextents<int32_t, 2>(16, 16),
            array<int32_t, 2>({1, N}));
        dT.store(tC);
    } else {
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                const auto ids = cT.get_multidimensional_index(i);
                const int col = int(ids[0]);
                const int row = int(ids[1]);
                if (row < m_len && col < n_len) {
                    y[size_t(m0 + row) * size_t(N) + size_t(n0 + col)] = bfloat16_t(cT[i]);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Hardware-Accelerated NAX Tiled BF16 NN GEMM (`qs_bf16_gemm_nn_nax`)
//    Y[M, N] = X[M, K] @ W[K, N]   (transpose_right = false, e.g. GDN in_proj_ab [S, 2048] @ [2048, 64])
//    Tile: BM = 64, BN = 64, BK = 32, 4 simdgroups (128 threads/TG), f32 acc, bf16 out.
//    Grid: (ceil(M / 64), ceil(N / 64), 1), TG: (128, 1, 1).
//    100% deterministic fixed K-loop order, zero float atomics.
// ---------------------------------------------------------------------------
kernel void qs_bf16_gemm_nn_nax(
    device bfloat16_t* x       [[buffer(0)]], // [M, K]
    device bfloat16_t* w       [[buffer(1)]], // [K, N]
    device bfloat16_t* y       [[buffer(2)]], // [M, N]
    constant QsGemmParams& p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]]) {
    const int M = int(p.M);
    const int N = int(p.N);
    const int K = int(p.K);
    int m_tile = int(tgid.x);
    int n_tile = int(tgid.y);
    if (p.swizzle_log > 0u) {
        const uint s = p.swizzle_log;
        const uint tile = 1u << s;
        n_tile = int(tgid.x >> s);
        m_tile = int((tgid.y << s) + (tgid.x & (tile - 1u)));
    }
    const int m0 = m_tile * 64;
    const int n0 = n_tile * 64;
    if (m0 >= M || n0 >= N) return;

    const int m_len = min(64, M - m0);
    const int n_len = min(64, N - n0);

    constexpr auto desc = matmul2d_descriptor(
        64,
        64,
        32,
        false,
        false, // transpose_right = false (NN layout)
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    const int k0_len = min(32, K);
    auto tA0 = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        x + size_t(m0) * size_t(K),
        dextents<int32_t, 2>(k0_len, m_len),
        array<int32_t, 2>({1, K}));
    auto tB0 = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        w + size_t(n0),
        dextents<int32_t, 2>(n_len, k0_len),
        array<int32_t, 2>({1, N}));

    auto cT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    for (int k0 = 0; k0 < K; k0 += 32) {
        const int k_len = min(32, K - k0);
        auto tA = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
            x + size_t(m0) * size_t(K) + size_t(k0),
            dextents<int32_t, 2>(k_len, m_len),
            array<int32_t, 2>({1, K}));
        auto tB = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
            w + size_t(k0) * size_t(N) + size_t(n0),
            dextents<int32_t, 2>(n_len, k_len),
            array<int32_t, 2>({1, N}));
        op.run(tA, tB, cT);
    }

    if (m_len == 64 && n_len == 64) {
        auto dT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), bfloat16_t>();
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                dT[i] = bfloat16_t(cT[i]);
            }
        }
        auto tC = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
            y + size_t(m0) * size_t(N) + size_t(n0),
            dextents<int32_t, 2>(64, 64),
            array<int32_t, 2>({1, N}));
        dT.store(tC);
    } else {
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                const auto ids = cT.get_multidimensional_index(i);
                const int col = int(ids[0]);
                const int row = int(ids[1]);
                if (row < m_len && col < n_len) {
                    y[size_t(m0 + row) * size_t(N) + size_t(n0 + col)] = bfloat16_t(cT[i]);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Exact MathOrder.mlx NAX Q4-G64 Small-M GEMV (`qs_q4_g64_mlx_qmv_nax_bf16`)
//    Matches Stock MLX `affine_qmv_nax<bfloat16_t, 64, 4, WK=8, BN=32>` line-for-line
//    (`quantized_nax.h:2140-2286`, `steel/gemm/nax.h:27-59, 393-456`):
//    - Non-FMA BF16 dequant (`ss * float(q) + bs`, compiled with MathMode.precise)
//    - WK = 8 simdgroups (256 threads/TG), BN = 32, BK = 128, TK = 8, TN = 2
//    - Exact BaseNAXFrag 16x32x16 cooperative-tensor MMA + Ps[7*16*32] cross-sg sum
//    - Requires: 1 <= M <= 16, N >= 32 (N % 32 == 0), K >= 128 (K % 128 == 0), 16B-aligned x & w_q
//    Grid: (N / 32, 1, 1), TG: (256, 1, 1). 100% deterministic, zero float atomics.
// ---------------------------------------------------------------------------
kernel void qs_q4_g64_mlx_qmv_nax_bf16(
    const device bfloat16_t* x      [[buffer(0)]], // [M, K]
    const device uint* w_q          [[buffer(1)]], // [N, K/8]
    const device bfloat16_t* scales [[buffer(2)]], // [N, K/64]
    const device bfloat16_t* biases [[buffer(3)]], // [N, K/64]
    device bfloat16_t* y            [[buffer(4)]], // [M, N]
    constant QsGemmParams& p        [[buffer(5)]],
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint sgi                        [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]) {
    constexpr int WK = 8;
    constexpr int BN = 32;
    constexpr int BK = 128;
    constexpr short TK = BK / 16; // 8
    constexpr short TN = BN / 16; // 2

    const int M = int(p.M);
    const int N = int(p.N);
    const int K = int(p.K);
    const int y_col = int(tgid.x) * BN;
    if (y_col >= N) return;

    // BaseNAXFrag::get_coord()
    const ushort qid = ushort(lane) >> 2;
    const short fm = short((qid & 4u) | ((ushort(lane) >> 1) & 3u)); // 0..7
    const short fn = short(((qid & 2u) | (ushort(lane) & 1u)) * 4u); // 0, 4, 8, 12

    const int k_lane = 8 * int(fn); // 0, 32, 64, 96
    const int row_words = (K / 32) * 4;
    const int row_groups = K / 64;

    const device uint* w_base = w_q + size_t(y_col + int(fm)) * size_t(row_words) + size_t((k_lane / 32) * 4);
    const device bfloat16_t* s_base = scales + size_t(y_col + int(fm)) * size_t(row_groups);
    const device bfloat16_t* b_base = biases + size_t(y_col + int(fm)) * size_t(row_groups);
    const device bfloat16_t* x_base = x + size_t(fm) * size_t(K) + size_t(k_lane);
    device bfloat16_t* y_out = y + size_t(y_col);

    const bool x_row0 = int(fm) < M;
    const bool x_row1 = int(fm) + 8 < M;

    constexpr auto desc = matmul2d_descriptor(
        16,
        32,
        16,
        false,
        true,
        true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> gemm_op;
    auto ct_a = gemm_op.get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_b = gemm_op.get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_c = gemm_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>,
        float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) {
        ct_c[i] = 0.0f;
    }

    for (int k = int(sgi) * BK; k < K; k += WK * BK) {
        const size_t kw = size_t((k / 32) * 4);
        const uint4 v00 = *(const device uint4*)(w_base + kw);
        const uint4 v01 = *(const device uint4*)(w_base + 8ul * size_t(row_words) + kw);
        const uint4 v10 = *(const device uint4*)(w_base + 16ul * size_t(row_words) + kw);
        const uint4 v11 = *(const device uint4*)(w_base + 24ul * size_t(row_words) + kw);

        const int g = (k + k_lane) >> 6;
        const size_t g00 = size_t(g);
        const size_t g01 = 8ul * size_t(row_groups) + size_t(g);
        const size_t g10 = 16ul * size_t(row_groups) + size_t(g);
        const size_t g11 = 24ul * size_t(row_groups) + size_t(g);
        const float s00 = float(s_base[g00]), b00 = float(b_base[g00]);
        const float s01 = float(s_base[g01]), b01 = float(b_base[g01]);
        const float s10 = float(s_base[g10]), b10 = float(b_base[g10]);
        const float s11 = float(s_base[g11]), b11 = float(b_base[g11]);

        const device uint4* xp0 = (const device uint4*)(x_base + size_t(k));
        const device uint4* xp1 = (const device uint4*)(x_base + 8ul * size_t(K) + size_t(k));

        #pragma clang loop unroll(full)
        for (short word = 0; word < TK / 2; ++word) {
            const uint4 xv0 = x_row0 ? xp0[word] : uint4(0u);
            const uint4 xv1 = x_row1 ? xp1[word] : uint4(0u);
            const uint w00 = v00[word];
            const uint w01 = v01[word];
            const uint w10 = v10[word];
            const uint w11 = v11[word];

            #pragma clang loop unroll(full)
            for (short sub = 0; sub < 2; ++sub) {
                const vec<bfloat16_t, 4> a0 = as_type<vec<bfloat16_t, 4>>(sub == 0 ? xv0.xy : xv0.zw);
                const vec<bfloat16_t, 4> a1 = as_type<vec<bfloat16_t, 4>>(sub == 0 ? xv1.xy : xv1.zw);
                ct_a[0] = a0[0];
                ct_a[1] = a0[1];
                ct_a[2] = a0[2];
                ct_a[3] = a0[3];
                ct_a[4] = a1[0];
                ct_a[5] = a1[1];
                ct_a[6] = a1[2];
                ct_a[7] = a1[3];

                const short shift = sub ? 16 : 0;
                const uint q00 = w00 >> shift;
                const uint q01 = w01 >> shift;
                const uint q10 = w10 >> shift;
                const uint q11 = w11 >> shift;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    ct_b[0  + j] = bfloat16_t(s00 * float((q00 >> (4 * j)) & 0xFu) + b00);
                    ct_b[4  + j] = bfloat16_t(s01 * float((q01 >> (4 * j)) & 0xFu) + b01);
                    ct_b[8  + j] = bfloat16_t(s10 * float((q10 >> (4 * j)) & 0xFu) + b10);
                    ct_b[12 + j] = bfloat16_t(s11 * float((q11 >> (4 * j)) & 0xFu) + b11);
                }
                gemm_op.run(ct_a, ct_b, ct_c);
            }
        }
    }

    constexpr int BN_STRIDE = BN + 1;
    threadgroup float Ps[(WK - 1) * 16 * BN_STRIDE];
    if (sgi > 0u) {
        threadgroup float* dst = Ps + (sgi - 1u) * 16u * uint(BN_STRIDE);
        #pragma clang loop unroll(full)
        for (short r = 0; r < 2; ++r) {
            const int row = int(fm) + int(r) * 8;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                dst[row * BN_STRIDE + int(fn) + int(j)] = ct_c[r * 4 + j];
                dst[row * BN_STRIDE + 16 + int(fn) + int(j)] = ct_c[8 + r * 4 + j];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0u) {
        for (int i = 0; i < WK - 1; ++i) {
            const threadgroup float* src = Ps + i * 16 * BN_STRIDE;
            #pragma clang loop unroll(full)
            for (short r = 0; r < 2; ++r) {
                const int row = int(fm) + int(r) * 8;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    ct_c[r * 4 + j] += src[row * BN_STRIDE + int(fn) + int(j)];
                    ct_c[8 + r * 4 + j] += src[row * BN_STRIDE + 16 + int(fn) + int(j)];
                }
            }
        }
        #pragma clang loop unroll(full)
        for (short r = 0; r < 2; ++r) {
            const int out_r = int(fm) + int(r) * 8;
            if (out_r < M) {
                device bfloat16_t* yr = y_out + size_t(out_r) * size_t(N);
                vec<bfloat16_t, 4> o0, o1;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    o0[j] = bfloat16_t(ct_c[r * 4 + j]);
                    o1[j] = bfloat16_t(ct_c[8 + r * 4 + j]);
                }
                if ((reinterpret_cast<ulong>(yr) & 7ul) == 0ul) {
                    *(device vec<bfloat16_t, 4>*)(yr + int(fn)) = o0;
                    *(device vec<bfloat16_t, 4>*)(yr + 16 + int(fn)) = o1;
                } else {
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        yr[int(fn) + int(j)] = o0[j];
                        yr[16 + int(fn) + int(j)] = o1[j];
                    }
                }
            }
        }
    }
}

// Compact M <= 8 specialization (`qs_q4_g64_mlx_qmv_nax_m8_bf16`):
// Cuts TG SRAM in half (7,392 B vs 14,784 B) and skips upper 8 rows (r=1) for 0-ULP exact DFlash2 decode.
kernel void qs_q4_g64_mlx_qmv_nax_m8_bf16(
    const device bfloat16_t* x      [[buffer(0)]],
    const device uint* w_q          [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]],
    const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* y            [[buffer(4)]],
    constant QsGemmParams& p        [[buffer(5)]],
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint sgi                        [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]) {
    constexpr int WK = 8;
    constexpr int BN = 32;
    constexpr int BK = 128;
    constexpr short TK = BK / 16;

    const int M = int(p.M);
    const int N = int(p.N);
    const int K = int(p.K);
    const int y_col = int(tgid.x) * BN;
    if (y_col >= N) return;

    const ushort qid = ushort(lane) >> 2;
    const short fm = short((qid & 4u) | ((ushort(lane) >> 1) & 3u));
    const short fn = short(((qid & 2u) | (ushort(lane) & 1u)) * 4u);

    const int k_lane = 8 * int(fn);
    const int row_words = (K / 32) * 4;
    const int row_groups = K / 64;

    const device uint* w_base = w_q + size_t(y_col + int(fm)) * size_t(row_words) + size_t((k_lane / 32) * 4);
    const device bfloat16_t* s_base = scales + size_t(y_col + int(fm)) * size_t(row_groups);
    const device bfloat16_t* b_base = biases + size_t(y_col + int(fm)) * size_t(row_groups);
    const device bfloat16_t* x_base = x + size_t(fm) * size_t(K) + size_t(k_lane);
    device bfloat16_t* y_out = y + size_t(y_col);
    const bool x_row0 = int(fm) < M;

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> gemm_op;
    auto ct_a = gemm_op.get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_b = gemm_op.get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_c = gemm_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>,
        float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) ct_c[i] = 0.0f;

    for (int k = int(sgi) * BK; k < K; k += WK * BK) {
        const size_t kw = size_t((k / 32) * 4);
        const uint4 v00 = *(const device uint4*)(w_base + kw);
        const uint4 v01 = *(const device uint4*)(w_base + 8ul * size_t(row_words) + kw);
        const uint4 v10 = *(const device uint4*)(w_base + 16ul * size_t(row_words) + kw);
        const uint4 v11 = *(const device uint4*)(w_base + 24ul * size_t(row_words) + kw);

        const int g = (k + k_lane) >> 6;
        const size_t g00 = size_t(g);
        const size_t g01 = 8ul * size_t(row_groups) + size_t(g);
        const size_t g10 = 16ul * size_t(row_groups) + size_t(g);
        const size_t g11 = 24ul * size_t(row_groups) + size_t(g);
        const float s00 = float(s_base[g00]), b00 = float(b_base[g00]);
        const float s01 = float(s_base[g01]), b01 = float(b_base[g01]);
        const float s10 = float(s_base[g10]), b10 = float(b_base[g10]);
        const float s11 = float(s_base[g11]), b11 = float(b_base[g11]);

        const device uint4* xp0 = (const device uint4*)(x_base + size_t(k));
        #pragma clang loop unroll(full)
        for (short word = 0; word < TK / 2; ++word) {
            const uint4 xv0 = x_row0 ? xp0[word] : uint4(0u);
            const uint w00 = v00[word];
            const uint w01 = v01[word];
            const uint w10 = v10[word];
            const uint w11 = v11[word];

            #pragma clang loop unroll(full)
            for (short sub = 0; sub < 2; ++sub) {
                const vec<bfloat16_t, 4> a0 = as_type<vec<bfloat16_t, 4>>(sub == 0 ? xv0.xy : xv0.zw);
                ct_a[0] = a0[0]; ct_a[1] = a0[1]; ct_a[2] = a0[2]; ct_a[3] = a0[3];
                ct_a[4] = bfloat16_t(0.0f); ct_a[5] = bfloat16_t(0.0f);
                ct_a[6] = bfloat16_t(0.0f); ct_a[7] = bfloat16_t(0.0f);

                const short shift = sub ? 16 : 0;
                const uint q00 = w00 >> shift;
                const uint q01 = w01 >> shift;
                const uint q10 = w10 >> shift;
                const uint q11 = w11 >> shift;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    ct_b[0  + j] = bfloat16_t(s00 * float((q00 >> (4 * j)) & 0xFu) + b00);
                    ct_b[4  + j] = bfloat16_t(s01 * float((q01 >> (4 * j)) & 0xFu) + b01);
                    ct_b[8  + j] = bfloat16_t(s10 * float((q10 >> (4 * j)) & 0xFu) + b10);
                    ct_b[12 + j] = bfloat16_t(s11 * float((q11 >> (4 * j)) & 0xFu) + b11);
                }
                gemm_op.run(ct_a, ct_b, ct_c);
            }
        }
    }

    constexpr int BN_STRIDE = BN + 1;
    threadgroup float Ps[(WK - 1) * 8 * BN_STRIDE];
    if (sgi > 0u) {
        threadgroup float* dst = Ps + (sgi - 1u) * 8u * uint(BN_STRIDE) + uint(fm) * uint(BN_STRIDE);
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
            dst[int(fn) + int(j)] = ct_c[j];
            dst[16 + int(fn) + int(j)] = ct_c[8 + j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0u) {
        for (int i = 0; i < WK - 1; ++i) {
            const threadgroup float* src = Ps + i * 8 * BN_STRIDE + int(fm) * BN_STRIDE;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                ct_c[j] += src[int(fn) + int(j)];
                ct_c[8 + j] += src[16 + int(fn) + int(j)];
            }
        }
        if (int(fm) < M) {
            device bfloat16_t* yr = y_out + size_t(fm) * size_t(N);
            vec<bfloat16_t, 4> o0, o1;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                o0[j] = bfloat16_t(ct_c[j]);
                o1[j] = bfloat16_t(ct_c[8 + j]);
            }
            if ((reinterpret_cast<ulong>(yr) & 7ul) == 0ul) {
                *(device vec<bfloat16_t, 4>*)(yr + int(fn)) = o0;
                *(device vec<bfloat16_t, 4>*)(yr + 16 + int(fn)) = o1;
            } else {
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    yr[int(fn) + int(j)] = o0[j];
                    yr[16 + int(fn) + int(j)] = o1[j];
                }
            }
        }
    }
}
