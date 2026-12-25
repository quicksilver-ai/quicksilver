// SPDX-License-Identifier: Apache-2.0
// Invokes vendored MLX v0.33.0 quantized NAX matmul (`quantized_nax.h`).
// MLX is Copyright © 2023-2024 Apple Inc. (MIT License; see `NOTICE` and `THIRD-PARTY-MLX.txt`).
//
// Two of MLX's staged 4-bit matmuls with the same x in one dispatch (`affine_qmm_t_nax`, wm 4, wn 1).
// The second one stores through `Store::Elem`. Grid: (N / 64, ceil(M / 64), 1) threadgroups of 128 threads, as MLX's.
// Needs N % 64 == 0 and K % 64 == 0. The MLX prelude owns `qmm_t_nax_staged_impl`.

namespace qs_cores {

struct MlxQmmPairNaxCore {
    // MLX: threadgroup T Ws[2 * BN * (BK + 16 / sizeof(T))]
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 2u * Binding::Tile::BN * (Binding::Tile::FG + 8u) * 2u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(MTL_CONST)
        typedef typename Binding::weight_t Weight;
        typedef typename Binding::store_t Store;
        typedef typename Store::T T;
        typedef typename Store::Elem Elem;
        constexpr int BM = int(Binding::Tile::BM);
        constexpr int BN = int(Binding::Tile::BN);
        constexpr int BK = int(Binding::Tile::FG);
        constexpr int SM = BM / int(Binding::Tile::NSG);

        const device T* x = reinterpret_cast<const device T*>(b.qs__op_x_in);
        threadgroup T* ws = reinterpret_cast<threadgroup T*>(smem);
        qmm_t_nax_staged_impl<T, Weight::GROUP, Weight::BITS, T, BM, BK, BN, SM>(
            b.qs__op_gate_w,
            reinterpret_cast<const device T*>(b.qs__op_gate_scales),
            reinterpret_cast<const device T*>(b.qs__op_gate_biases),
            x,
            reinterpret_cast<device T*>(b.qs__op_y_out),
            ws, p.qs__op_k_dim, p.qs__op_n_dim, p.qs__op_m_dim, p.qs__op_k_dim,
            qs_tgid3, qs_sgi, qs_lane);
        // MLX's K loop ends with a barrier, so `ws` is free again.
        qmm_t_nax_staged_impl<T, Weight::GROUP, Weight::BITS, Elem, BM, BK, BN, SM>(
            b.qs__op_up_w,
            reinterpret_cast<const device T*>(b.qs__op_up_scales),
            reinterpret_cast<const device T*>(b.qs__op_up_biases),
            x,
            reinterpret_cast<device Elem*>(b.qs__op_y_out),
            ws, p.qs__op_k_dim, p.qs__op_n_dim, p.qs__op_m_dim, p.qs__op_k_dim,
            qs_tgid3, qs_sgi, qs_lane);
#elif defined(__METAL_VERSION__)
        static_assert(sizeof(Binding) == 0, "MLX quantized_nax prelude and Metal 4.0 required");
        (void)b;
        (void)p;
        (void)smem;
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores
