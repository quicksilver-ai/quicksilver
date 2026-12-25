// SPDX-License-Identifier: Apache-2.0
// Invokes vendored MLX v0.33.0 operator functors (`unary_ops.h`, `binary_ops.h`).
// MLX is Copyright © 2023-2024 Apple Inc. (MIT License; see `NOTICE` and `THIRD-PARTY-MLX.txt`).
//
// Slot hooks of the MLX pair cores (`mlx_qmm_pair_nax_core.qkh.hpp`, `mlx_qmv_pair_core.qkh.hpp`).
// On Metal the unit follows a flattened MLX prelude, which owns `Sigmoid` and `Multiply`.
// The cores hand whole buffers to MLX's functions, so `apply` only states each hook's element signature.

namespace qs_hooks {

struct MlxActBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_in[ctx.k_idx];
    }
};

struct MlxActF16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_in[ctx.k_idx];
    }
};

// Weights of two matmuls with the same x: MLX affine, 4 bits, groups of 64.
struct MlxQ4G64PairBf16 {
    QS_STATIC_CONSTEXPR int BITS = 4;
    QS_STATIC_CONSTEXPR int GROUP = 64;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_gate_scales[ctx.group_idx];
    }
};

struct MlxQ4G64PairF16 {
    QS_STATIC_CONSTEXPR int BITS = 4;
    QS_STATIC_CONSTEXPR int GROUP = 64;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_gate_scales[ctx.group_idx];
    }
};

#if defined(__METAL_VERSION__) && defined(MTL_CONST)
// An element of the output buffer. It holds `gate` until `up` is assigned to it, then `silu(gate) * up`.
// Each step rounds to T, as in the kernel that MLX compiles for `silu(gate) * up`; `up` rounds to T first, where MLX's
// matmul stores it. Reading an element gives its exact float, so MLX's function can also take x, scales and biases as
// this type: its 4-bit path converts each of them to float before any arithmetic.
template <typename T>
struct MlxSwigluElem {
    T v;
    MlxSwigluElem() = default;
    METAL_FUNC MlxSwigluElem(float up) thread : v(static_cast<T>(up)) {}
    METAL_FUNC operator float() const device { return float(v); }
    METAL_FUNC void operator=(MlxSwigluElem up) device {
        T gate = v;
        T sigmoid = Sigmoid()(gate);
        T silu = Multiply()(gate, sigmoid);
        v = Multiply()(silu, up.v);
    }
};
#endif

struct MlxSwigluStoreBf16 {
#if defined(__METAL_VERSION__) && defined(MTL_CONST)
    typedef bfloat T;
    typedef MlxSwigluElem<bfloat> Elem;
#endif
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float up, QS_CONST_REF(CtxT) ctx) {
        (void)up;
        return ctx.qs__op_y_out[ctx.col_idx];
    }
};

struct MlxSwigluStoreF16 {
#if defined(__METAL_VERSION__) && defined(MTL_CONST)
    typedef half T;
    typedef MlxSwigluElem<half> Elem;
#endif
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(float up, QS_CONST_REF(CtxT) ctx) {
        (void)up;
        return ctx.qs__op_y_out[ctx.col_idx];
    }
};

} // namespace qs_hooks
