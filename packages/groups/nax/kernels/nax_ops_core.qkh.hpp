// SPDX-License-Identifier: Apache-2.0
// Composable Metal 4.0 NAX (Apple Silicon MPP) BF16 and affine Q4-G64 GEMM/QMV KGDAG cores
// and slot hooks for `quickgroup-nax` (replaces standalone `qs_nax_ops.metal`).
// Bit-for-bit deterministic: fixed K-dimension reduction order, zero float atomics.
// Requires `qs_kernel.h` to be concatenated/included before this unit.

#ifndef QS_NAX_OPS_CORE_QKH_HPP
#define QS_NAX_OPS_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

namespace qs_hooks {

/// Dense BF16 activation tile loader (`.act` slot, `in_arity = 0`, `bf16 -> bf16`).
struct NaxOpsBf16ActLoader {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* ptr_mut(QS_CONST_REF(Bindings) b) {
        return const_cast<device bfloat*>(reinterpret_cast<const device bfloat*>(b.qs__op_x_in));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_x_in);
    }
#endif
};

/// Dense BF16 NT weight loader (`W[N, K]`, `.weight` slot).
struct NaxOpsBf16NtWeightLoader {
    QS_STATIC_CONSTEXPR bool kIsQuant = false;
    QS_STATIC_CONSTEXPR bool kIsNt = true;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* ptr_mut(QS_CONST_REF(Bindings) b) {
        return const_cast<device bfloat*>(reinterpret_cast<const device bfloat*>(b.qs__op_w_in));
    }
#endif
};

/// Dense BF16 NN weight loader (`W[K, N]`, `.weight` slot).
struct NaxOpsBf16NnWeightLoader {
    QS_STATIC_CONSTEXPR bool kIsQuant = false;
    QS_STATIC_CONSTEXPR bool kIsNt = false;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* ptr_mut(QS_CONST_REF(Bindings) b) {
        return const_cast<device bfloat*>(reinterpret_cast<const device bfloat*>(b.qs__op_w_in));
    }
#endif
};

/// Affine Q4-G64 weight loader (`W_q[N, K/8]`, `scales[N, K/64]`, `biases[N, K/64]`).
struct NaxOpsAffineQ4G64WeightLoader {
    QS_STATIC_CONSTEXPR bool kIsQuant = true;
    QS_STATIC_CONSTEXPR bool kIsNt = true;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device uint* wq_ptr(QS_CONST_REF(Bindings) b) {
        return b.qs__op_w_q;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* scales_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_w_scales);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* biases_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_w_biases);
    }
#endif
};

/// Cooperative-tensor / vectorized BF16 output store (`.store` slot, `f32 -> bf16`).
struct NaxOpsBf16Store {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device bfloat*>(b.qs__op_y_out);
    }

    template <int BM, int BN, typename Op, typename TA, typename TB, typename CT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_coop_tile(
        thread Op& op,
        const thread CT& cT,
        QS_CONST_REF(Bindings) b,
        int N,
        int m0,
        int n0,
        int m_len,
        int n_len
    ) {
        using namespace mpp::tensor_ops;
        device bfloat* y = ptr(b);
        if (m_len == BM && n_len == BN) {
            auto dT = op.template get_destination_cooperative_tensor<TA, TB, bfloat>();
            for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
                if (cT.is_valid_element(i)) {
                    dT[i] = bfloat(cT[i]);
                }
            }
            auto tC = metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
                y + size_t(m0) * size_t(N) + size_t(n0),
                metal::dextents<int32_t, 2>(BN, BM),
                metal::array<int32_t, 2>({1, N}));
            dT.store(tC);
        } else {
            for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
                if (cT.is_valid_element(i)) {
                    const auto ids = cT.get_multidimensional_index(i);
                    const int col = int(ids[0]);
                    const int row = int(ids[1]);
                    if (row < m_len && col < n_len) {
                        y[size_t(m0 + row) * size_t(N) + size_t(n0 + col)] = bfloat(cT[i]);
                    }
                }
            }
        }
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename StoreT>
struct qs_nax_ops_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_nax_ops_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

/// Composable 64x64 Metal 4.0 NAX GEMM core (`BM=64, BN=64, NSG=4`, 128 threads/TG):
/// - Direct BF16 NT (`mode::multiply`, `dynamic_extent`, 0 B real smem)
/// - Direct BF16 NN (`mode::multiply_accumulate`, `BK=32`, 0 B real smem)
/// - Double-buffered TGP-staged affine Q4-G64 (`BK=64`, `smB[2][64 * 72]` = 18,432 B)
struct NaxOpsGemm64Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return Binding::weight_t::kIsQuant ? (2u * 64u * 72u * 2u) : 16u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        using namespace mpp::tensor_ops;
        typedef typename Binding::act_t ActLoader;
        typedef typename Binding::weight_t WeightLoader;
        typedef typename qs_nax_ops_unwrap_store<typename Binding::store_t>::type Store;

        const int M = int(p.qs__op_m_dim);
        const int N = int(p.qs__op_n_dim);
        const int K = int(p.qs__op_k_dim);
        const uint tgid_x = QS_BLOCK_IDX_X();
        const uint tgid_y = QS_BLOCK_IDX_Y();
        int m_tile = int(tgid_x);
        int n_tile = int(tgid_y);
        if (p.qs__op_swizzle_log > 0u) {
            const uint s = p.qs__op_swizzle_log;
            const uint tile = 1u << s;
            n_tile = int(tgid_x >> s);
            m_tile = int((tgid_y << s) + (tgid_x & (tile - 1u)));
        }
        const int m0 = m_tile * 64;
        const int n0 = n_tile * 64;
        if (m0 >= M || n0 >= N) return;

        const int m_len = min(64, M - m0);
        const int n_len = min(64, N - n0);

        if constexpr (!WeightLoader::kIsQuant && WeightLoader::kIsNt) {
            (void)smem;
            device bfloat* x = ActLoader::ptr_mut(b);
            device bfloat* w = WeightLoader::ptr_mut(b);
            auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                x + size_t(m0) * size_t(K),
                dextents<int32_t, 2>(K, m_len),
                array<int32_t, 2>({1, K}));
            auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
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

            Store::template store_coop_tile<64, 64, decltype(op), decltype(tA), decltype(tB)>(
                op, cT, b, N, m0, n0, m_len, n_len
            );
        } else if constexpr (!WeightLoader::kIsQuant && !WeightLoader::kIsNt) {
            (void)smem;
            device bfloat* x = ActLoader::ptr_mut(b);
            device bfloat* w = WeightLoader::ptr_mut(b);

            constexpr auto desc = matmul2d_descriptor(
                64,
                64,
                32,
                false,
                false,
                false,
                matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc, execution_simdgroups<4>> op;

            const int k0_len = min(32, K);
            auto tA0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                x + size_t(m0) * size_t(K),
                dextents<int32_t, 2>(k0_len, m_len),
                array<int32_t, 2>({1, K}));
            auto tB0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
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
                auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                    x + size_t(m0) * size_t(K) + size_t(k0),
                    dextents<int32_t, 2>(k_len, m_len),
                    array<int32_t, 2>({1, K}));
                auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                    w + size_t(k0) * size_t(N) + size_t(n0),
                    dextents<int32_t, 2>(n_len, k_len),
                    array<int32_t, 2>({1, N}));
                op.run(tA, tB, cT);
            }

            Store::template store_coop_tile<64, 64, decltype(op), decltype(tA0), decltype(tB0)>(
                op, cT, b, N, m0, n0, m_len, n_len
            );
        } else {
            const uint tid = QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID();
            const int ng64 = K >> 6;
            const int k_words = K >> 3;

            constexpr uint SMB_STRIDE = 72u;
            threadgroup bfloat* smB0 = reinterpret_cast<threadgroup bfloat*>(smem);
            threadgroup bfloat* smB1 = smB0 + 64u * SMB_STRIDE;

            constexpr auto desc = matmul2d_descriptor(
                64,
                64,
                64,
                false,
                true,
                false,
                matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc, execution_simdgroups<4>> op;

            device bfloat* x = ActLoader::ptr_mut(b);
            const device uint* w_q = WeightLoader::wq_ptr(b);
            const device bfloat* scales = WeightLoader::scales_ptr(b);
            const device bfloat* biases = WeightLoader::biases_ptr(b);

            auto tA0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                x + size_t(m0) * size_t(K),
                dextents<int32_t, 2>(64, m_len),
                array<int32_t, 2>({1, K}));
            auto tB0 = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
                smB0,
                dextents<int32_t, 2>(64, 64),
                array<int32_t, 2>({1, int(SMB_STRIDE)}));
            auto cT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
            for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
                if (cT.is_valid_element(i)) {
                    cT[i] = 0.0f;
                }
            }

            const uint row_b = tid >> 1;
            const uint half_idx = tid & 1u;
            const int gn = n0 + int(row_b);
            const bool valid_n = (gn < N);
            const bool w_al16 = ((reinterpret_cast<ulong>(w_q) & 15ul) == 0ul);

            const device uint* w_row = w_q + size_t(gn) * size_t(k_words) + size_t(half_idx) * 4ul;
            const device bfloat* s_row = scales + size_t(gn) * size_t(ng64);
            const device bfloat* b_row = biases + size_t(gn) * size_t(ng64);
            device bfloat* x_m0 = x + size_t(m0) * size_t(K);

            if (ng64 > 0) {
                {
                    threadgroup uint4* dst_u4 = (threadgroup uint4*)(smB0 + row_b * SMB_STRIDE + half_idx * 32u);
                    if (valid_n) {
                        const float ws = float(s_row[0]);
                        const float wb = float(b_row[0]);
                        const uint4 w4 = w_al16 ? (*(const device uint4*)w_row) : uint4(w_row[0], w_row[1], w_row[2], w_row[3]);
                        #pragma clang loop unroll(full)
                        for (int wi = 0; wi < 4; ++wi) {
                            dst_u4[wi] = qs_affine_q4_u32_to_bf16_u4(w4[wi], ws, wb);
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
                    threadgroup bfloat* cur_smB = ((g & 1) == 0) ? smB0 : smB1;
                    threadgroup bfloat* nxt_smB = ((g & 1) == 0) ? smB1 : smB0;
                    const bool has_nxt = (g + 1 < ng64);

                    if (has_nxt) {
                        threadgroup uint4* dst_u4 = (threadgroup uint4*)(nxt_smB + row_b * SMB_STRIDE + half_idx * 32u);
                        if (valid_n) {
                            const float ws = float(s_row[g + 1]);
                            const float wb = float(b_row[g + 1]);
                            const device uint* wp = w_row + size_t(g + 1) * 8ul;
                            const uint4 w4 = w_al16 ? (*(const device uint4*)wp) : uint4(wp[0], wp[1], wp[2], wp[3]);
                            #pragma clang loop unroll(full)
                            for (int wi = 0; wi < 4; ++wi) {
                                dst_u4[wi] = qs_affine_q4_u32_to_bf16_u4(w4[wi], ws, wb);
                            }
                        } else {
                            #pragma clang loop unroll(full)
                            for (int wi = 0; wi < 4; ++wi) {
                                dst_u4[wi] = uint4(0u);
                            }
                        }
                    }

                    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                        x_m0 + size_t(g) * 64ul,
                        dextents<int32_t, 2>(64, m_len),
                        array<int32_t, 2>({1, K}));
                    auto tB = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
                        cur_smB,
                        dextents<int32_t, 2>(64, 64),
                        array<int32_t, 2>({1, int(SMB_STRIDE)}));
                    op.run(tA, tB, cT);

                    if (has_nxt) {
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }

            Store::template store_coop_tile<64, 64, decltype(op), decltype(tA0), decltype(tB0)>(
                op, cT, b, N, m0, n0, m_len, n_len
            );
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

/// Composable Small-M 16x16x64 Metal 4.0 NAX affine Q4-G64 GEMM core (1 simdgroup, 4.5 KiB TG SRAM).
struct NaxOpsQ4SmallMCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 2u * 16u * 9u * 16u; // 4608 bytes = smB_u4[2][16 * 9]
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        using namespace mpp::tensor_ops;
        typedef typename Binding::act_t ActLoader;
        typedef typename Binding::weight_t WeightLoader;
        typedef typename qs_nax_ops_unwrap_store<typename Binding::store_t>::type Store;

        const int M = int(p.qs__op_m_dim);
        const int N = int(p.qs__op_n_dim);
        const int K = int(p.qs__op_k_dim);
        const int m0 = int(QS_BLOCK_IDX_X()) * 16;
        const int n0 = int(QS_BLOCK_IDX_Y()) * 16;
        if (m0 >= M || n0 >= N) return;

        const uint lane = QS_HW_LANE_ID();
        const int m_len = min(16, M - m0);
        const int n_len = min(16, N - n0);
        const int ng64 = K >> 6;
        const int k_words = K >> 3;

        threadgroup uint4* smB0_u4 = reinterpret_cast<threadgroup uint4*>(smem);
        threadgroup uint4* smB1_u4 = smB0_u4 + 16u * 9u;

        constexpr auto desc = matmul2d_descriptor(
            16,
            16,
            64,
            false,
            true,
            false,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;

        device bfloat* x = ActLoader::ptr_mut(b);
        const device uint* w_q = WeightLoader::wq_ptr(b);
        const device bfloat* scales = WeightLoader::scales_ptr(b);
        const device bfloat* biases = WeightLoader::biases_ptr(b);

        auto tA0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            x + size_t(m0) * size_t(K),
            dextents<int32_t, 2>(64, m_len),
            array<int32_t, 2>({1, K}));
        auto tB0 = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
            reinterpret_cast<threadgroup bfloat*>(smB0_u4),
            dextents<int32_t, 2>(64, 16),
            array<int32_t, 2>({1, 72}));
        auto cT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                cT[i] = 0.0f;
            }
        }

        const uint row_b = lane >> 1;
        const uint half_idx = lane & 1u;
        const int gn = n0 + int(row_b);
        const bool valid_n = (gn < N);
        const bool w_al16 = ((reinterpret_cast<ulong>(w_q) & 15ul) == 0ul);

        const device uint* w_row = w_q + size_t(gn) * size_t(k_words) + size_t(half_idx) * 4ul;
        const device bfloat* s_row = scales + size_t(gn) * size_t(ng64);
        const device bfloat* b_row = biases + size_t(gn) * size_t(ng64);
        device bfloat* x_m0 = x + size_t(m0) * size_t(K);

        if (ng64 > 0) {
            {
                threadgroup uint4* dst_u4 = smB0_u4 + row_b * 9u + half_idx * 4u;
                if (valid_n) {
                    const float ws = float(s_row[0]);
                    const float wb = float(b_row[0]);
                    const uint4 w4 = w_al16
                        ? (*(const device uint4*)w_row)
                        : uint4(w_row[0], w_row[1], w_row[2], w_row[3]);
                    #pragma clang loop unroll(full)
                    for (int wi = 0; wi < 4; ++wi) {
                        dst_u4[wi] = qs_affine_q4_u32_to_bf16_u4(w4[wi], ws, wb);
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
                threadgroup uint4* cur_smB = ((g & 1) == 0) ? smB0_u4 : smB1_u4;
                threadgroup uint4* nxt_smB = ((g & 1) == 0) ? smB1_u4 : smB0_u4;
                const bool has_nxt = (g + 1 < ng64);

                uint4 nxt_w4 = uint4(0u);
                float nxt_ws = 0.0f;
                float nxt_wb = 0.0f;
                if (has_nxt && valid_n) {
                    const device uint* wp = w_row + size_t(g + 1) * 8ul;
                    nxt_w4 = w_al16 ? (*(const device uint4*)wp) : uint4(wp[0], wp[1], wp[2], wp[3]);
                    nxt_ws = float(s_row[g + 1]);
                    nxt_wb = float(b_row[g + 1]);
                }

                auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                    x_m0 + size_t(g) * 64ul,
                    dextents<int32_t, 2>(64, m_len),
                    array<int32_t, 2>({1, K}));
                auto tB = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
                    reinterpret_cast<threadgroup bfloat*>(cur_smB),
                    dextents<int32_t, 2>(64, 16),
                    array<int32_t, 2>({1, 72}));
                op.run(tA, tB, cT);

                if (has_nxt) {
                    threadgroup uint4* dst_u4 = nxt_smB + row_b * 9u + half_idx * 4u;
                    if (valid_n) {
                        #pragma clang loop unroll(full)
                        for (int wi = 0; wi < 4; ++wi) {
                            dst_u4[wi] = qs_affine_q4_u32_to_bf16_u4(nxt_w4[wi], nxt_ws, nxt_wb);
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

        Store::template store_coop_tile<16, 16, decltype(op), decltype(tA0), decltype(tB0)>(
            op, cT, b, N, m0, n0, m_len, n_len
        );
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

/// Composable MathOrder.mlx NAX Q4-G64 Small-M QMV core (`WK=8, BN=32, BK=128`, `BM` in `{8, 16}`):
/// Matches Stock MLX `affine_qmv_nax<bfloat16_t, 64, 4, WK=8, BN=32>` at 0-ULP.
struct NaxOpsQ4QmvCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 7u * Binding::Tile::BM * 33u * 4u; // 14784 B (BM=16) or 7392 B (BM=8)
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        using namespace mpp::tensor_ops;
        typedef typename Binding::Tile T;
        typedef typename Binding::act_t ActLoader;
        typedef typename Binding::weight_t WeightLoader;
        typedef typename qs_nax_ops_unwrap_store<typename Binding::store_t>::type Store;

        constexpr qs_u32 BM_VAL = T::BM;
        QS_STATIC_ASSERT(BM_VAL == 16u || BM_VAL == 8u, "NaxOpsQ4QmvCore requires Tile::BM == 16 or 8");

        constexpr int WK = 8;
        constexpr int BN = 32;
        constexpr int BK = 128;
        constexpr short TK = BK / 16;

        const int M = int(p.qs__op_m_dim);
        const int N = int(p.qs__op_n_dim);
        const int K = int(p.qs__op_k_dim);
        const uint sgi = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const int y_col = int(QS_BLOCK_IDX_X()) * BN;
        if (y_col >= N) return;

        const ushort qid = ushort(lane) >> 2;
        const short fm = short((qid & 4u) | ((ushort(lane) >> 1) & 3u));
        const short fn = short(((qid & 2u) | (ushort(lane) & 1u)) * 4u);

        const int k_lane = 8 * int(fn);
        const int row_words = (K / 32) * 4;
        const int row_groups = K / 64;

        const device bfloat* x = ActLoader::ptr(b);
        const device uint* w_q = WeightLoader::wq_ptr(b);
        const device bfloat* scales = WeightLoader::scales_ptr(b);
        const device bfloat* biases = WeightLoader::biases_ptr(b);
        device bfloat* y = Store::ptr(b);

        const device uint* w_base = w_q + size_t(y_col + int(fm)) * size_t(row_words) + size_t((k_lane / 32) * 4);
        const device bfloat* s_base = scales + size_t(y_col + int(fm)) * size_t(row_groups);
        const device bfloat* b_base = biases + size_t(y_col + int(fm)) * size_t(row_groups);
        const device bfloat* x_base = x + size_t(fm) * size_t(K) + size_t(k_lane);
        device bfloat* y_out = y + size_t(y_col);

        const bool x_row0 = int(fm) < M;
        const bool x_row1 = (BM_VAL == 16u) ? (int(fm) + 8 < M) : false;

        constexpr auto desc = matmul2d_descriptor(
            16,
            32,
            16,
            false,
            true,
            true,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> gemm_op;
        auto ct_a = gemm_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto ct_b = gemm_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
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
            const device uint4* xp1 = (BM_VAL == 16u) ? ((const device uint4*)(x_base + 8ul * size_t(K) + size_t(k))) : xp0;

            #pragma clang loop unroll(full)
            for (short word = 0; word < TK / 2; ++word) {
                const uint4 xv0 = x_row0 ? xp0[word] : uint4(0u);
                const uint4 xv1 = (BM_VAL == 16u && x_row1) ? xp1[word] : uint4(0u);
                const uint w00 = v00[word];
                const uint w01 = v01[word];
                const uint w10 = v10[word];
                const uint w11 = v11[word];

                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const vec<bfloat, 4> a0 = as_type<vec<bfloat, 4>>(sub == 0 ? xv0.xy : xv0.zw);
                    ct_a[0] = a0[0];
                    ct_a[1] = a0[1];
                    ct_a[2] = a0[2];
                    ct_a[3] = a0[3];
                    if constexpr (BM_VAL == 16u) {
                        const vec<bfloat, 4> a1 = as_type<vec<bfloat, 4>>(sub == 0 ? xv1.xy : xv1.zw);
                        ct_a[4] = a1[0];
                        ct_a[5] = a1[1];
                        ct_a[6] = a1[2];
                        ct_a[7] = a1[3];
                    } else {
                        ct_a[4] = bfloat(0.0f);
                        ct_a[5] = bfloat(0.0f);
                        ct_a[6] = bfloat(0.0f);
                        ct_a[7] = bfloat(0.0f);
                    }

                    const short shift = sub ? 16 : 0;
                    const uint q00 = w00 >> shift;
                    const uint q01 = w01 >> shift;
                    const uint q10 = w10 >> shift;
                    const uint q11 = w11 >> shift;
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        ct_b[0  + j] = bfloat(qs_affine_dequant_f32((q00 >> (4 * j)) & 0xFu, s00, b00));
                        ct_b[4  + j] = bfloat(qs_affine_dequant_f32((q01 >> (4 * j)) & 0xFu, s01, b01));
                        ct_b[8  + j] = bfloat(qs_affine_dequant_f32((q10 >> (4 * j)) & 0xFu, s10, b10));
                        ct_b[12 + j] = bfloat(qs_affine_dequant_f32((q11 >> (4 * j)) & 0xFu, s11, b11));
                    }
                    gemm_op.run(ct_a, ct_b, ct_c);
                }
            }
        }

        constexpr int BN_STRIDE = BN + 1;
        threadgroup float* Ps = reinterpret_cast<threadgroup float*>(smem);

        if constexpr (BM_VAL == 16u) {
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
                        device bfloat* yr = y_out + size_t(out_r) * size_t(N);
                        vec<bfloat, 4> o0, o1;
                        #pragma clang loop unroll(full)
                        for (short j = 0; j < 4; ++j) {
                            o0[j] = bfloat(ct_c[r * 4 + j]);
                            o1[j] = bfloat(ct_c[8 + r * 4 + j]);
                        }
                        if ((reinterpret_cast<ulong>(yr) & 7ul) == 0ul) {
                            *(device vec<bfloat, 4>*)(yr + int(fn)) = o0;
                            *(device vec<bfloat, 4>*)(yr + 16 + int(fn)) = o1;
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
        } else {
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
                    device bfloat* yr = y_out + size_t(fm) * size_t(N);
                    vec<bfloat, 4> o0, o1;
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        o0[j] = bfloat(ct_c[j]);
                        o1[j] = bfloat(ct_c[8 + j]);
                    }
                    if ((reinterpret_cast<ulong>(yr) & 7ul) == 0ul) {
                        *(device vec<bfloat, 4>*)(yr + int(fn)) = o0;
                        *(device vec<bfloat, 4>*)(yr + 16 + int(fn)) = o1;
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
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_NAX_OPS_CORE_QKH_HPP
