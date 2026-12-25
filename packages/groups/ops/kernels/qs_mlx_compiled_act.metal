// SPDX-License-Identifier: Apache-2.0
// Copyright © 2023-2024 Apple Inc.
// From MLX v0.33.0 mlx/backend/metal/kernels/{utils,unary_ops,binary_ops,unary,binary}.h (MIT, see THIRD-PARTY-MLX.txt). Changes: prebuilt fused activation functors and instantiations for mlx_compile.
// Prebuilt fused elementwise activation kernels for `mlx_compile` (#1351).
// Composes verbatim Stock MLX v0.33.0 `unary_ops.h` and `binary_ops.h` functors
// (same per-op intermediate dtype rounding and `.mlx_stock` math mode as Stock's
// `Compiled::eval_gpu` in `mlx/backend/metal/compiled.cpp`).

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/unary_ops.h"
#include "mlx/backend/metal/kernels/binary_ops.h"
#include "mlx/backend/metal/kernels/unary.h"
#include "mlx/backend/metal/kernels/binary.h"

// nn.silu(x): x * sigmoid(x)
struct FusedSilu {
  template <typename T>
  T operator()(T x) thread {
    T sg = Sigmoid()(x);
    return Multiply()(x, sg);
  }
};

// nn.gelu(x): x * (1 + erf(x / sqrt(2))) / 2
struct FusedGelu {
  template <typename T>
  T operator()(T x) thread {
    T c_sqrt2 = static_cast<T>(1.4142135623730951f);
    T c_1 = static_cast<T>(1.0f);
    T c_2 = static_cast<T>(2.0f);
    T t1 = Divide()(x, c_sqrt2);
    T t2 = Erf()(t1);
    T t3 = Add()(c_1, t2);
    T t4 = Multiply()(x, t3);
    return Divide()(t4, c_2);
  }
};

// nn.gelu_approx(x) (MLX v0.33.0 activations.py:187-190):
//   t = clip(x, -10, 10)
//   u = 1 + tanh(sqrt(2 / pi) * (t + 0.044715 * t**3))
//   v = stop_gradient(u)
//   return 0.5 * x * v + 0.5 * t * (u - v)
struct FusedGeluApprox {
  template <typename T>
  T operator()(T x) thread {
    T c_m10 = static_cast<T>(-10.0f);
    T c_p10 = static_cast<T>(10.0f);
    T c_3 = static_cast<T>(3.0f);
    T c_k = static_cast<T>(0.044715f);
    T c_s = static_cast<T>(0.7978845608028654f);
    T c_1 = static_cast<T>(1.0f);
    T c_half = static_cast<T>(0.5f);
    T t_lo = Maximum()(x, c_m10);
    T t = Minimum()(t_lo, c_p10);
    T t3 = Power()(t, c_3);
    T m1 = Multiply()(c_k, t3);
    T a1 = Add()(t, m1);
    T m2 = Multiply()(c_s, a1);
    T th = Tanh()(m2);
    T u = Add()(c_1, th);
    T v = u;
    T hx = Multiply()(c_half, x);
    T p1 = Multiply()(hx, v);
    T ht = Multiply()(c_half, t);
    T du = Subtract()(u, v);
    T p2 = Multiply()(ht, du);
    return Add()(p1, p2);
  }
};

// Classic tanh GELU without clip/stop_gradient:
//   0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x**3)))
struct FusedGeluApproxPlain {
  template <typename T>
  T operator()(T x) thread {
    T c_3 = static_cast<T>(3.0f);
    T c_k = static_cast<T>(0.044715f);
    T c_s = static_cast<T>(0.7978845608028654f);
    T c_1 = static_cast<T>(1.0f);
    T c_half = static_cast<T>(0.5f);
    T x3 = Power()(x, c_3);
    T m1 = Multiply()(c_k, x3);
    T a1 = Add()(x, m1);
    T m2 = Multiply()(c_s, a1);
    T th = Tanh()(m2);
    T u = Add()(c_1, th);
    T hx = Multiply()(c_half, x);
    return Multiply()(hx, u);
  }
};

// nn.gelu_fast_approx(x): x * sigmoid(1.702 * x)
struct FusedGeluFastApprox {
  template <typename T>
  T operator()(T x) thread {
    T c_k = static_cast<T>(1.702f);
    T m = Multiply()(c_k, x);
    T sg = Sigmoid()(m);
    return Multiply()(x, sg);
  }
};

// swiglu(gate, x): silu(gate) * x
struct FusedSwiglu {
  template <typename T>
  T operator()(T gate, T x) thread {
    T s = FusedSilu()(gate);
    return Multiply()(s, x);
  }
};

// geglu(gate, x): gelu_approx(gate) * x
struct FusedGeglu {
  template <typename T>
  T operator()(T gate, T x) thread {
    T g = FusedGeluApprox()(gate);
    return Multiply()(g, x);
  }
};

// geglu_plain(gate, x): gelu_approx_plain(gate) * x
struct FusedGegluPlain {
  template <typename T>
  T operator()(T gate, T x) thread {
    T g = FusedGeluApproxPlain()(gate);
    return Multiply()(g, x);
  }
};

// geglu_exact(gate, x): gelu(gate) * x
struct FusedGegluExact {
  template <typename T>
  T operator()(T gate, T x) thread {
    T g = FusedGelu()(gate);
    return Multiply()(g, x);
  }
};

// geglu_fast(gate, x): gelu_fast_approx(gate) * x
struct FusedGegluFast {
  template <typename T>
  T operator()(T gate, T x) thread {
    T g = FusedGeluFastApprox()(gate);
    return Multiply()(g, x);
  }
};

// Names and variants of MLX's unary.metal:8-21.
#define instantiate_compiled_u1_type(opname, op, tname, type)                                   \
  instantiate_kernel("vn_" #opname #tname #tname, unary_v, type, type, op)                      \
  instantiate_kernel("v_" #opname #tname #tname, unary_v, type, type, op, 1)                    \
  instantiate_kernel("v2_" #opname #tname #tname, unary_v2, type, type, op)                     \
  instantiate_kernel("gn1_" #opname #tname #tname, unary_g, type, type, op, 1, int)             \
  instantiate_kernel("gn4large_" #opname #tname #tname, unary_g, type, type, op, 4)

#define instantiate_compiled_u1_float(opname, op)                   \
  instantiate_compiled_u1_type(opname, op, bfloat16, bfloat16_t)    \
  instantiate_compiled_u1_type(opname, op, float16, float16_t)      \
  instantiate_compiled_u1_type(opname, op, float32, float)

#define instantiate_compiled_b2_type(op, tname, type)                       \
  instantiate_kernel("ss_" #op #tname, binary_ss, type, type, op)           \
  instantiate_kernel("sv_" #op #tname, binary_sv, type, type, op, 1)        \
  instantiate_kernel("vs_" #op #tname, binary_vs, type, type, op, 1)        \
  instantiate_kernel("vv_" #op #tname, binary_vv, type, type, op, 1)        \
  instantiate_kernel("svn_" #op #tname, binary_sv, type, type, op)          \
  instantiate_kernel("vsn_" #op #tname, binary_vs, type, type, op)          \
  instantiate_kernel("vvn_" #op #tname, binary_vv, type, type, op)          \
  instantiate_kernel("gn2_" #op #tname, binary_g, type, type, op, 2, int)   \
  instantiate_kernel("gn4large_" #op #tname, binary_g, type, type, op, 4)   \
  instantiate_kernel("g1_" #op #tname, binary_g_nd1, type, type, op, int)   \
  instantiate_kernel("g1large_" #op #tname, binary_g_nd1, type, type, op)   \
  instantiate_kernel("g2_" #op #tname, binary_g_nd2, type, type, op, int)   \
  instantiate_kernel("g2large_" #op #tname, binary_g_nd2, type, type, op)   \
  instantiate_kernel("g3_" #op #tname, binary_g_nd3, type, type, op, int)   \
  instantiate_kernel("g3large_" #op #tname, binary_g_nd3, type, type, op)

#define instantiate_compiled_b2_float(op)            \
  instantiate_compiled_b2_type(op, float16, half)    \
  instantiate_compiled_b2_type(op, float32, float)   \
  instantiate_compiled_b2_type(op, bfloat16, bfloat16_t)

instantiate_compiled_u1_float(FusedSilu, FusedSilu)
instantiate_compiled_u1_float(FusedGelu, FusedGelu)
instantiate_compiled_u1_float(FusedGeluApprox, FusedGeluApprox)
instantiate_compiled_u1_float(FusedGeluApproxPlain, FusedGeluApproxPlain)
instantiate_compiled_u1_float(FusedGeluFastApprox, FusedGeluFastApprox)

instantiate_compiled_b2_float(FusedSwiglu)
instantiate_compiled_b2_float(FusedGeglu)
instantiate_compiled_b2_float(FusedGegluPlain)
instantiate_compiled_b2_float(FusedGegluExact)
instantiate_compiled_b2_float(FusedGegluFast)
// clang-format on
