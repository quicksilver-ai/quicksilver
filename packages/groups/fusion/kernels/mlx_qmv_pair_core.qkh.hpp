// SPDX-License-Identifier: Apache-2.0
// Invokes vendored MLX v0.33.0 quantized matvec (`quantized.h`).
// MLX is Copyright © 2023-2024 Apple Inc. (MIT License; see `NOTICE` and `THIRD-PARTY-MLX.txt`).
//
// Two of MLX's one-row 4-bit matmuls with the same x in one dispatch (`affine_qmv_fast`).
// The second one stores through `Store::Elem`. MLX's function has one type for x, scales, biases and y, so all four are
// read as `Elem` there; MLX's 4-bit path converts them to float first, and so does `Elem`.
// Grid: (rows of x, N / 8, 1) threadgroups of (32, 2, 1) threads, as MLX's. Needs N % 8 == 0 and K % 512 == 0.
// The MLX prelude owns `qmv_fast_impl`.

namespace qs_cores {

struct MlxQmvPairCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_ATTRS
    ) {
#if defined(__METAL_VERSION__) && defined(MTL_CONST)
        typedef typename Binding::weight_t Weight;
        typedef typename Binding::store_t Store;
        typedef typename Store::T T;
        typedef typename Store::Elem Elem;
        qmv_fast_impl<T, Weight::GROUP, Weight::BITS>(
            b.qs__op_gate_w,
            reinterpret_cast<const device T*>(b.qs__op_gate_scales),
            reinterpret_cast<const device T*>(b.qs__op_gate_biases),
            reinterpret_cast<const device T*>(b.qs__op_x_in),
            reinterpret_cast<device T*>(b.qs__op_y_out),
            p.qs__op_k_dim, p.qs__op_n_dim, qs_tgid3, qs_sgi, qs_lane);
        qmv_fast_impl<Elem, Weight::GROUP, Weight::BITS>(
            b.qs__op_up_w,
            reinterpret_cast<const device Elem*>(b.qs__op_up_scales),
            reinterpret_cast<const device Elem*>(b.qs__op_up_biases),
            reinterpret_cast<const device Elem*>(b.qs__op_x_in),
            reinterpret_cast<device Elem*>(b.qs__op_y_out),
            p.qs__op_k_dim, p.qs__op_n_dim, qs_tgid3, qs_sgi, qs_lane);
#elif defined(__METAL_VERSION__)
        static_assert(sizeof(Binding) == 0, "MLX quantized prelude required");
        (void)b;
        (void)p;
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores
