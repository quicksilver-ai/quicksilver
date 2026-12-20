// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 NAX MPP BF16 MatmulCore and dense BF16 slot hooks for quickgroup-nax-bf16.
// Supports both direct-tensor BF16 weights (NT and NN layouts, zero threadgroup SRAM) and a
// compile-time double-buffered threadgroup-staging scaffold for swappable quantized weight loaders.
// Requires `qs_kernel.h` to be concatenated/included before this unit.

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

namespace qs_hooks {

/// Dense BF16 activation tile source loader (`.act` slot, `in_arity = 0`, `bf16 -> bf16`).
struct NaxBf16ActLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_in[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE
    metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>
    make_tensor(
        QS_CONST_REF(Bindings) b,
        int m0,
        int k0,
        int m_len,
        int k_len,
        int K
    ) {
        return metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
            const_cast<device bfloat*>(reinterpret_cast<const device bfloat*>(b.qs__op_x_in)) +
                (size_t)m0 * (size_t)K + (size_t)k0,
            metal::dextents<int32_t, 2>((int32_t)k_len, (int32_t)m_len),
            metal::array<int32_t, 2>({1, (int32_t)K})
        );
    }
#endif
};

/// Dense BF16 weight tile source loader (`.weight` slot, `in_arity = 0`, `bf16 -> bf16`).
/// Direct-tensor path: zero threadgroup SRAM, supports both NT (`[N, K]`) and NN (`[K, N]`) layouts.
struct Bf16DenseWeightLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR qs_u32 k_quantum = 16u;

    static constexpr qs_u32 tgp_stride(qs_u32 bk) {
        return bk;
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_w_in[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <bool TRANSPOSE_B, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE
    metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>
    make_tensor(
        QS_CONST_REF(Bindings) b,
        int n0,
        int k0,
        int n_len,
        int k_len,
        int N,
        int K
    ) {
        device bfloat* w_ptr = const_cast<device bfloat*>(reinterpret_cast<const device bfloat*>(b.qs__op_w_in));
        if constexpr (TRANSPOSE_B) {
            return metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
                w_ptr + (size_t)n0 * (size_t)K + (size_t)k0,
                metal::dextents<int32_t, 2>((int32_t)k_len, (int32_t)n_len),
                metal::array<int32_t, 2>({1, (int32_t)K})
            );
        } else {
            return metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
                w_ptr + (size_t)k0 * (size_t)N + (size_t)n0,
                metal::dextents<int32_t, 2>((int32_t)n_len, (int32_t)k_len),
                metal::array<int32_t, 2>({1, (int32_t)N})
            );
        }
    }
#endif
};

/// Cooperative-tensor BF16 tile store epilogue (`.store` slot, `f32 -> bf16`).
/// Uses cooperative `dT.store` on full interior tiles and predicated element stores on partial edges.
struct NaxBf16StoreBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <qs_u32 BM, qs_u32 BN, bool ALIGN_M, bool ALIGN_N, typename Op, typename TA, typename TB, typename CT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_coop_tile(
        thread Op& op,
        thread TA&,
        thread TB&,
        const thread CT& cT,
        QS_CONST_REF(Bindings) b,
        int M,
        int N,
        int m0,
        int n0,
        int m_len,
        int n_len
    ) {
        using namespace mpp::tensor_ops;
        device bfloat* y_ptr = reinterpret_cast<device bfloat*>(b.qs__op_y_out);
        if constexpr (ALIGN_M && ALIGN_N) {
            auto dT = op.template get_destination_cooperative_tensor<TA, TB, bfloat>();
            for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
                if (cT.is_valid_element(i)) {
                    dT[i] = bfloat(cT[i]);
                }
            }
            metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tC(
                y_ptr + (size_t)m0 * (size_t)N + (size_t)n0,
                metal::dextents<int32_t, 2>((int32_t)BN, (int32_t)BM),
                metal::array<int32_t, 2>({1, (int32_t)N})
            );
            dT.store(tC);
        } else {
            if (m_len == (int)BM && n_len == (int)BN) {
                auto dT = op.template get_destination_cooperative_tensor<TA, TB, bfloat>();
                for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
                    if (cT.is_valid_element(i)) {
                        dT[i] = bfloat(cT[i]);
                    }
                }
                metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tC(
                    y_ptr + (size_t)m0 * (size_t)N + (size_t)n0,
                    metal::dextents<int32_t, 2>((int32_t)BN, (int32_t)BM),
                    metal::array<int32_t, 2>({1, (int32_t)N})
                );
                dT.store(tC);
            } else {
                for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
                    if (cT.is_valid_element(i)) {
                        const auto ids = cT.get_multidimensional_index(i);
                        const int col = (int)ids[0];
                        const int row = (int)ids[1];
                        if (row < m_len && col < n_len) {
                            y_ptr[(size_t)(m0 + row) * (size_t)N + (size_t)(n0 + col)] = bfloat(cT[i]);
                        }
                    }
                }
            }
        }
        (void)M;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename KFoldT>
struct qs_bf16_kfold_traits {
    QS_STATIC_CONSTEXPR bool is_identity = false;
};

template <>
struct qs_bf16_kfold_traits<::QsIdentityHook> {
    QS_STATIC_CONSTEXPR bool is_identity = true;
};

template <typename StoreT>
struct qs_bf16_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_bf16_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

/// Composable BF16 x BF16 -> F32 Metal 4.0 NAX MatmulCore driving dense BF16 NT/NN matmuls
/// (`is_direct_tensor == true`, `k_fold == null`, zero threadgroup SRAM) via compile-time
/// `Binding::Tile`, `Binding::act_t`, `Binding::weight_t`, `Binding::k_fold_t`, and `Binding::store_t`.
struct NaxBf16MatmulCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 16u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace mpp::tensor_ops;
        typedef typename Binding::Tile T;
        typedef typename Binding::act_t ActLoader;
        typedef typename Binding::weight_t WeightLoader;
        typedef typename Binding::k_fold_t KFold;
        typedef typename qs_bf16_unwrap_store<typename Binding::store_t>::type Store;

        constexpr qs_u32 BM = T::BM;
        constexpr qs_u32 BN = T::BN;
        constexpr qs_u32 BK = T::FG;
        constexpr qs_u32 NSG = T::NSG;
        constexpr qs_u32 NT = NSG * 32u;
        constexpr qs_u32 SWZ = T::SWZ;
        constexpr qs_u32 CN = T::COMPTIME_N;
        constexpr qs_u32 CK = T::COMPTIME_K;
        constexpr bool TRANSPOSE_B = T::TRANSPOSE_B;
        constexpr bool ALIGN_M = T::ALIGN_M;
        constexpr bool ALIGN_N = T::ALIGN_N;
        constexpr bool ALIGN_K = T::ALIGN_K;
        constexpr qs_u32 WM = T::WM;
        constexpr qs_u32 WN = T::WN;
        constexpr bool IS_IDENTITY_KFOLD = qs_bf16_kfold_traits<KFold>::is_identity;

        QS_STATIC_ASSERT(IS_IDENTITY_KFOLD, "NaxBf16MatmulCore currently requires identity k_fold (k_fold == null)");
        QS_STATIC_ASSERT(WeightLoader::is_direct_tensor && !WeightLoader::uses_tgp_staging, "NaxBf16MatmulCore requires a direct-tensor WeightLoader");
        QS_STATIC_ASSERT(WM * WN == NSG, "NaxBf16MatmulCore requires WM * WN == NSG");
        QS_STATIC_ASSERT((BM % WM) == 0u && (BN % WN) == 0u, "NaxBf16MatmulCore requires BM % WM == 0 and BN % WN == 0");

        const int M = (int)p.qs__op_m_dim;
        const int N = (CN > 0u) ? (int)CN : (int)p.qs__op_n_dim;
        const int K = (CK > 0u) ? (int)CK : (int)p.qs__op_k_dim;
        if (M <= 0 || N <= 0 || K <= 0) return;

        int m0 = 0;
        int n0 = 0;
        if constexpr (SWZ > 0u) {
            const qs_u32 uTM = ((qs_u32)M + BM - 1u) / BM;
            const qs_u32 uTN = (CN > 0u) ? ((CN + BN - 1u) / BN) : (((qs_u32)N + BN - 1u) / BN);
            const qs_u32 t = QS_BLOCK_IDX_X();
            constexpr qs_u32 GRP_MAX = 1u << SWZ;
            const qs_u32 GRP = (GRP_MAX < uTM) ? GRP_MAX : uTM;
            const qs_u32 full_m_tiles = (uTM / GRP) * GRP * uTN;
            qs_u32 tm_base = 0u;
            qs_u32 band_h = 0u;
            qs_u32 t_band = 0u;
            if (t < full_m_tiles) {
                const qs_u32 row_band = t / (GRP * uTN);
                tm_base = row_band * GRP;
                band_h = GRP;
                t_band = t - row_band * (GRP * uTN);
            } else {
                tm_base = (uTM / GRP) * GRP;
                band_h = uTM - tm_base;
                t_band = t - full_m_tiles;
            }
            const qs_u32 GC = (GRP_MAX < uTN) ? GRP_MAX : uTN;
            const qs_u32 BC_FULL = uTN / GC;
            const qs_u32 full_n_tiles = band_h * (BC_FULL * GC);
            qs_u32 tn_base = 0u;
            qs_u32 w_idx = 0u;
            if (t_band < full_n_tiles) {
                const qs_u32 col_blk = t_band / (band_h * GC);
                tn_base = col_blk * GC;
                w_idx = t_band - col_blk * (band_h * GC);
            } else {
                tn_base = BC_FULL * GC;
                w_idx = t_band - full_n_tiles;
            }
            const qs_u32 tm = tm_base + (w_idx % band_h);
            const qs_u32 tn = tn_base + (w_idx / band_h);
            m0 = (int)(tm * BM);
            n0 = (int)(tn * BN);
        } else {
            m0 = (int)QS_BLOCK_IDX_Y() * (int)BM;
            n0 = (int)QS_BLOCK_IDX_X() * (int)BN;
        }
        if (m0 >= M || n0 >= N) return;

        const int m_len = ALIGN_M ? (int)BM : (((M - m0) < (int)BM) ? (M - m0) : (int)BM);
        const int n_len = ALIGN_N ? (int)BN : (((N - n0) < (int)BN) ? (N - n0) : (int)BN);

        constexpr auto desc = matmul2d_descriptor(
            (int)BM,
            (int)BN,
            (int)BK,
            false,
            TRANSPOSE_B,
            false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<desc, execution_simdgroups<(int)NSG>> op;

        (void)smem;
        (void)NT;
        const int k0_len = ALIGN_K ? (int)BK : ((K < (int)BK) ? K : (int)BK);
        auto tA0 = ActLoader::make_tensor(b, m0, 0, m_len, k0_len, K);
        auto tB0 = WeightLoader::template make_tensor<TRANSPOSE_B>(b, n0, 0, n_len, k0_len, N, K);
        auto cT = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                cT[i] = 0.0f;
            }
        }

        for (int k0 = 0; k0 < K; k0 += (int)BK) {
            const int k_len = ALIGN_K ? (int)BK : (((K - k0) < (int)BK) ? (K - k0) : (int)BK);
            auto tA = ActLoader::make_tensor(b, m0, k0, m_len, k_len, K);
            auto tB = WeightLoader::template make_tensor<TRANSPOSE_B>(b, n0, k0, n_len, k_len, N, K);
            op.run(tA, tB, cT);
        }

        Store::template store_coop_tile<BM, BN, ALIGN_M, ALIGN_N>(
            op, tA0, tB0, cT, b, M, N, m0, n0, m_len, n_len
        );
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores
