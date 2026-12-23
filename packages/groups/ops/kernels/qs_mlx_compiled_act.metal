// SPDX-License-Identifier: Apache-2.0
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

// Captured target-dtype scalar bits for parameterized compiled binary chains.
struct SwigluOaiParams {
  uint32_t alpha_bits;
  uint32_t limit_bits;
  uint32_t neg_limit_bits;
};

template <typename T>
inline T swiglu_oai_bits(uint32_t bits);
template <>
inline float swiglu_oai_bits<float>(uint32_t bits) {
  return as_type<float>(bits);
}
template <>
inline half swiglu_oai_bits<half>(uint32_t bits) {
  return as_type<half>(static_cast<uint16_t>(bits));
}
template <>
inline bfloat16_t swiglu_oai_bits<bfloat16_t>(uint32_t bits) {
  return as_type<bfloat16_t>(static_cast<uint16_t>(bits));
}

// GPT-OSS / MiniMax SwigluOAI(gate, x, alpha, limit):
//   gate = minimum(gate, limit)
//   x = clip(x, -limit, limit)  // minimum(maximum(x, -limit), limit)
//   return (x + 1.0) * (gate * sigmoid(alpha * gate))
struct FusedSwigluOai {
  template <typename T>
  T operator()(T gate, T x, SwigluOaiParams p) thread {
    T c_alpha = swiglu_oai_bits<T>(p.alpha_bits);
    T c_limit = swiglu_oai_bits<T>(p.limit_bits);
    T c_neg_limit = swiglu_oai_bits<T>(p.neg_limit_bits);
    T c_1 = static_cast<T>(1.0f);
    T x_lo = Maximum()(x, c_neg_limit);
    T x_cl = Minimum()(x_lo, c_limit);
    T x_p1 = Add()(x_cl, c_1);
    T g = Minimum()(gate, c_limit);
    T ag = Multiply()(c_alpha, g);
    T sg = Sigmoid()(ag);
    T glu = Multiply()(g, sg);
    return Multiply()(x_p1, glu);
  }
};

template <typename T, typename U, typename Op, typename P>
[[kernel]] void binary_param_ss(
    device const T* a,
    device const T* b,
    device U* c,
    constant const P& params,
    uint index [[thread_position_in_grid]]) {
  c[index] = Op()(a[0], b[0], params);
}

template <typename T, typename U, typename Op, typename P, int N = WorkPerThread<T>::n>
[[kernel]] void binary_param_sv(
    device const T* a,
    device const T* b,
    device U* c,
    constant uint& size,
    constant const P& params,
    uint index [[thread_position_in_grid]]) {
  index *= N;
  if (N > 1 && index + N > size) {
    for (int i = 0; index + i < size; ++i) {
      c[index + i] = Op()(a[0], b[index + i], params);
    }
  } else {
    for (int i = 0; i < N; ++i) {
      c[index + i] = Op()(a[0], b[index + i], params);
    }
  }
}

template <typename T, typename U, typename Op, typename P, int N = WorkPerThread<T>::n>
[[kernel]] void binary_param_vs(
    device const T* a,
    device const T* b,
    device U* c,
    constant uint& size,
    constant const P& params,
    uint index [[thread_position_in_grid]]) {
  index *= N;
  if (N > 1 && index + N > size) {
    for (int i = 0; index + i < size; ++i) {
      c[index + i] = Op()(a[index + i], b[0], params);
    }
  } else {
    for (int i = 0; i < N; ++i) {
      c[index + i] = Op()(a[index + i], b[0], params);
    }
  }
}

template <typename T, typename U, typename Op, typename P, int N = WorkPerThread<T>::n>
[[kernel]] void binary_param_vv(
    device const T* a,
    device const T* b,
    device U* c,
    constant uint& size,
    constant const P& params,
    uint index [[thread_position_in_grid]]) {
  index *= N;
  if (N > 1 && index + N > size) {
    for (int i = 0; index + i < size; ++i) {
      c[index + i] = Op()(a[index + i], b[index + i], params);
    }
  } else {
    for (int i = 0; i < N; ++i) {
      c[index + i] = Op()(a[index + i], b[index + i], params);
    }
  }
}

template <typename T, typename U, typename Op, typename P, typename IdxT = int64_t>
[[kernel]] void binary_param_g_nd1(
    device const T* a,
    device const T* b,
    device U* c,
    constant const int64_t& a_stride,
    constant const int64_t& b_stride,
    constant const P& params,
    uint index [[thread_position_in_grid]]) {
  auto a_idx = elem_to_loc_1<IdxT>(index, a_stride);
  auto b_idx = elem_to_loc_1<IdxT>(index, b_stride);
  c[index] = Op()(a[a_idx], b[b_idx], params);
}

template <typename T, typename U, typename Op, typename P, typename IdxT = int64_t>
[[kernel]] void binary_param_g_nd2(
    device const T* a,
    device const T* b,
    device U* c,
    constant const int64_t a_strides[2],
    constant const int64_t b_strides[2],
    constant const P& params,
    uint2 index [[thread_position_in_grid]],
    uint2 grid_dim [[threads_per_grid]]) {
  auto a_idx = elem_to_loc_2<IdxT>(index, a_strides);
  auto b_idx = elem_to_loc_2<IdxT>(index, b_strides);
  IdxT out_idx = index.x + IdxT(grid_dim.x) * index.y;
  c[out_idx] = Op()(a[a_idx], b[b_idx], params);
}

template <typename T, typename U, typename Op, typename P, typename IdxT = int64_t>
[[kernel]] void binary_param_g_nd3(
    device const T* a,
    device const T* b,
    device U* c,
    constant const int64_t a_strides[3],
    constant const int64_t b_strides[3],
    constant const P& params,
    uint3 index [[thread_position_in_grid]],
    uint3 grid_dim [[threads_per_grid]]) {
  auto a_idx = elem_to_loc_3<IdxT>(index, a_strides);
  auto b_idx = elem_to_loc_3<IdxT>(index, b_strides);
  IdxT out_idx = index.x + grid_dim.x * (index.y + IdxT(grid_dim.y) * index.z);
  c[out_idx] = Op()(a[a_idx], b[b_idx], params);
}

template <
    typename T,
    typename U,
    typename Op,
    typename P,
    int N = 1,
    typename IdxT = int64_t>
[[kernel]] void binary_param_g(
    device const T* a,
    device const T* b,
    device U* c,
    constant const int* shape,
    constant const int64_t* a_strides,
    constant const int64_t* b_strides,
    constant const int& ndim,
    constant const P& params,
    uint3 index [[thread_position_in_grid]],
    uint3 grid_dim [[threads_per_grid]]) {
  auto idx = elem_to_loc_2_nd<IdxT>(
      {N * index.x, index.y, index.z}, shape, a_strides, b_strides, ndim);
  auto xshape = shape[ndim - 1];
  IdxT out_idx = N * index.x + xshape * (index.y + IdxT(grid_dim.y) * index.z);
  IdxT a_xstride = a_strides[ndim - 1];
  IdxT b_xstride = b_strides[ndim - 1];
  for (int i = 0; i < N && (int(N * index.x) + i) < xshape; ++i) {
    c[out_idx++] = Op()(a[idx.x], b[idx.y], params);
    idx.x += a_xstride;
    idx.y += b_xstride;
  }
}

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

#define instantiate_compiled_b2_param_type(op, ptype, tname, type)                     \
  instantiate_kernel("ss_" #op #tname, binary_param_ss, type, type, op, ptype)         \
  instantiate_kernel("sv_" #op #tname, binary_param_sv, type, type, op, ptype, 1)      \
  instantiate_kernel("vs_" #op #tname, binary_param_vs, type, type, op, ptype, 1)      \
  instantiate_kernel("vv_" #op #tname, binary_param_vv, type, type, op, ptype, 1)      \
  instantiate_kernel("svn_" #op #tname, binary_param_sv, type, type, op, ptype)        \
  instantiate_kernel("vsn_" #op #tname, binary_param_vs, type, type, op, ptype)        \
  instantiate_kernel("vvn_" #op #tname, binary_param_vv, type, type, op, ptype)        \
  instantiate_kernel("gn2_" #op #tname, binary_param_g, type, type, op, ptype, 2, int) \
  instantiate_kernel("gn4large_" #op #tname, binary_param_g, type, type, op, ptype, 4) \
  instantiate_kernel("g1_" #op #tname, binary_param_g_nd1, type, type, op, ptype, int) \
  instantiate_kernel("g1large_" #op #tname, binary_param_g_nd1, type, type, op, ptype) \
  instantiate_kernel("g2_" #op #tname, binary_param_g_nd2, type, type, op, ptype, int) \
  instantiate_kernel("g2large_" #op #tname, binary_param_g_nd2, type, type, op, ptype) \
  instantiate_kernel("g3_" #op #tname, binary_param_g_nd3, type, type, op, ptype, int) \
  instantiate_kernel("g3large_" #op #tname, binary_param_g_nd3, type, type, op, ptype)

instantiate_compiled_b2_param_type(FusedSwigluOai, SwigluOaiParams, float16, half)
instantiate_compiled_b2_param_type(FusedSwigluOai, SwigluOaiParams, float32, float)
instantiate_compiled_b2_param_type(FusedSwigluOai, SwigluOaiParams, bfloat16, bfloat16_t)
// clang-format on
