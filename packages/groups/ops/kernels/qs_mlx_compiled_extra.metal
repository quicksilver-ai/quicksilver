// SPDX-License-Identifier: Apache-2.0
// Copyright © 2023-2024 Apple Inc.
// From MLX v0.33.0 mlx/backend/metal/kernels/{utils,unary_ops,binary_ops,unary,binary}.h (MIT, see THIRD-PARTY-MLX.txt). Changes: prebuilt fused activation chains, parameterized binary templates, and GDN helpers for mlx_compile.
// Prebuilt fused elementwise chains for `mlx_compile` (#1351 PR 2):
// remaining `nn` activations (`relu`, `relu2`, `relu6`, `softplus`, `log_sigmoid`,
// `softsign`, `mish`, `hardswish`, `hard_tanh`, `celu`), Qwen4 `hc_act`, and
// Qwen3.5 GDN `swiglu_f32` / `compute_g` / `_compute_g_beta`, and
// GPT-OSS / MiniMax `swiglu_oai(gate, x, alpha, limit)`.
// Composes verbatim Stock MLX v0.33.0 `unary_ops.h` and `binary_ops.h` functors
// under `.mlx_safe` (matching Stock's JIT `Compiled::eval_gpu`).

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/unary_ops.h"
#include "mlx/backend/metal/kernels/binary_ops.h"
#include "mlx/backend/metal/kernels/unary.h"
#include "mlx/backend/metal/kernels/binary.h"

// nn.relu(x): maximum(x, 0) (Broadcast(0) + Maximum for ndim >= 1)
struct FusedRelu {
  template <typename T>
  T operator()(T x) thread {
    return Maximum()(x, static_cast<T>(0.0f));
  }
};

// nn.relu2(x): square(maximum(x, 0))
struct FusedRelu2 {
  template <typename T>
  T operator()(T x) thread {
    T r = Maximum()(x, static_cast<T>(0.0f));
    return Square()(r);
  }
};

// nn.relu6(x): minimum(maximum(x, 0), 6)
struct FusedRelu6 {
  template <typename T>
  T operator()(T x) thread {
    T r = Maximum()(x, static_cast<T>(0.0f));
    return Minimum()(r, static_cast<T>(6.0f));
  }
};

// nn.softplus(x): logaddexp(x, 0) (Broadcast(0) + LogAddExp for ndim >= 1)
struct FusedSoftplus {
  template <typename T>
  T operator()(T x) thread {
    return LogAddExp()(x, static_cast<T>(0.0f));
  }
};

// nn.log_sigmoid(x): -logaddexp(-x, 0)
struct FusedLogSigmoid {
  template <typename T>
  T operator()(T x) thread {
    T nx = Negative()(x);
    T sp = LogAddExp()(nx, static_cast<T>(0.0f));
    return Negative()(sp);
  }
};

// nn.softsign(x): x / (1 + abs(x))
struct FusedSoftsign {
  template <typename T>
  T operator()(T x) thread {
    T ax = Abs()(x);
    T d = Add()(static_cast<T>(1.0f), ax);
    return Divide()(x, d);
  }
};

// nn.mish(x): x * tanh(logaddexp(x, 0))
struct FusedMish {
  template <typename T>
  T operator()(T x) thread {
    T sp = LogAddExp()(x, static_cast<T>(0.0f));
    T th = Tanh()(sp);
    return Multiply()(x, th);
  }
};

// nn.hardswish(x): x * minimum(maximum(x + 3, 0), 6) / 6
struct FusedHardswish {
  template <typename T>
  T operator()(T x) thread {
    T c_0 = static_cast<T>(0.0f);
    T c_3 = static_cast<T>(3.0f);
    T c_6 = static_cast<T>(6.0f);
    T s = Add()(x, c_3);
    T mx = Maximum()(s, c_0);
    T mn = Minimum()(mx, c_6);
    T prod = Multiply()(x, mn);
    return Divide()(prod, c_6);
  }
};

// nn.hard_tanh(x, -1, 1): minimum(maximum(x, -1), 1)
struct FusedHardTanh {
  template <typename T>
  T operator()(T x) thread {
    T lo = Maximum()(x, static_cast<T>(-1.0f));
    return Minimum()(lo, static_cast<T>(1.0f));
  }
};

// nn.celu(x, alpha=1.0): maximum(x, 0) + 1.0 * (exp(minimum(x, 0) / 1.0) - 1)
struct FusedCelu1 {
  template <typename T>
  T operator()(T x) thread {
    T c_0 = static_cast<T>(0.0f);
    T c_1 = static_cast<T>(1.0f);
    T pos = Maximum()(x, c_0);
    T neg = Minimum()(x, c_0);
    T d = Divide()(neg, c_1);
    T e = Exp()(d);
    T sub = Subtract()(e, c_1);
    T sc = Multiply()(c_1, sub);
    return Add()(pos, sc);
  }
};

// hc_act(y): silu(y / 4)
struct FusedHcAct {
  template <typename T>
  T operator()(T x) thread {
    T t = Divide()(x, static_cast<T>(4.0f));
    T sg = Sigmoid()(t);
    return Multiply()(t, sg);
  }
};

// Qwen3.5 GDN gated-RMSNorm: (silu(z.astype(float32)) * y.astype(float32)).astype(T)
struct FusedSwigluF32 {
  template <typename T>
  T operator()(T z, T y) thread {
    float z32 = static_cast<float>(z);
    float sg = Sigmoid()(z32);
    float s = Multiply()(z32, sg);
    float y32 = static_cast<float>(y);
    float prod = Multiply()(s, y32);
    return static_cast<T>(prod);
  }
};

// Captured target-dtype scalar bits for parameterized compiled binary chains.
// `SwigluOaiParams` is generated from `packages/groups/ops/qs_ops_abi.zig` (`#519 D1`).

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

// Qwen3.5 gated_delta compute_g(A_log, a, dt_bias):
//   exp(-exp(A_log.astype(float32)) * softplus(a + dt_bias))
template <typename T, typename T_alog>
[[kernel]] void compiled_gdn_g(
    device const T_alog* a_log [[buffer(0)]],
    device const T* a [[buffer(1)]],
    device const T* dt_bias [[buffer(2)]],
    device float* out_g [[buffer(3)]],
    constant const uint& total [[buffer(4)]],
    constant const uint& heads [[buffer(5)]],
    uint idx [[thread_position_in_grid]]) {
  if (idx >= total) return;
  uint h = idx % heads;
  float a32 = static_cast<float>(a_log[h]);
  float e = Exp()(a32);
  float ne = Negative()(e);
  T x = Add()(a[idx], dt_bias[h]);
  T sp = LogAddExp()(x, static_cast<T>(0.0f));
  float prod = Multiply()(ne, static_cast<float>(sp));
  out_g[idx] = Exp()(prod);
}

// Qwen3.5 gated_delta _compute_g_beta(A_log, a, b, dt_bias):
//   (compute_g(A_log, a, dt_bias), sigmoid(b))
template <typename T, typename T_alog>
[[kernel]] void compiled_gdn_g_beta(
    device const T_alog* a_log [[buffer(0)]],
    device const T* a [[buffer(1)]],
    device const T* b [[buffer(2)]],
    device const T* dt_bias [[buffer(3)]],
    device float* out_g [[buffer(4)]],
    device T* out_beta [[buffer(5)]],
    constant const uint& total [[buffer(6)]],
    constant const uint& heads [[buffer(7)]],
    uint idx [[thread_position_in_grid]]) {
  if (idx >= total) return;
  uint h = idx % heads;
  float a32 = static_cast<float>(a_log[h]);
  float e = Exp()(a32);
  float ne = Negative()(e);
  T x = Add()(a[idx], dt_bias[h]);
  T sp = LogAddExp()(x, static_cast<T>(0.0f));
  float prod = Multiply()(ne, static_cast<float>(sp));
  out_g[idx] = Exp()(prod);
  out_beta[idx] = Sigmoid()(b[idx]);
}

// Names and variants of MLX's unary.metal:8-21.
#define instantiate_extra_u1_type(opname, op, tname, type)                                      \
  instantiate_kernel("vn_" #opname #tname #tname, unary_v, type, type, op)                      \
  instantiate_kernel("v_" #opname #tname #tname, unary_v, type, type, op, 1)                    \
  instantiate_kernel("v2_" #opname #tname #tname, unary_v2, type, type, op)                     \
  instantiate_kernel("gn1_" #opname #tname #tname, unary_g, type, type, op, 1, int)             \
  instantiate_kernel("gn4large_" #opname #tname #tname, unary_g, type, type, op, 4)

#define instantiate_extra_u1_float(opname, op)                   \
  instantiate_extra_u1_type(opname, op, bfloat16, bfloat16_t)    \
  instantiate_extra_u1_type(opname, op, float16, float16_t)      \
  instantiate_extra_u1_type(opname, op, float32, float)

instantiate_extra_u1_float(FusedRelu, FusedRelu)
instantiate_extra_u1_float(FusedRelu2, FusedRelu2)
instantiate_extra_u1_float(FusedRelu6, FusedRelu6)
instantiate_extra_u1_float(FusedSoftplus, FusedSoftplus)
instantiate_extra_u1_float(FusedLogSigmoid, FusedLogSigmoid)
instantiate_extra_u1_float(FusedSoftsign, FusedSoftsign)
instantiate_extra_u1_float(FusedMish, FusedMish)
instantiate_extra_u1_float(FusedHardswish, FusedHardswish)
instantiate_extra_u1_float(FusedHardTanh, FusedHardTanh)
instantiate_extra_u1_float(FusedCelu1, FusedCelu1)
instantiate_extra_u1_float(FusedHcAct, FusedHcAct)

#define instantiate_extra_b2_type(op, tname, type)                          \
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

instantiate_extra_b2_type(FusedSwigluF32, float16, half)
instantiate_extra_b2_type(FusedSwigluF32, bfloat16, bfloat16_t)

#define instantiate_extra_b2_param_type(op, ptype, tname, type)                        \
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

instantiate_extra_b2_param_type(FusedSwigluOai, SwigluOaiParams, float16, half)
instantiate_extra_b2_param_type(FusedSwigluOai, SwigluOaiParams, float32, float)
instantiate_extra_b2_param_type(FusedSwigluOai, SwigluOaiParams, bfloat16, bfloat16_t)

instantiate_kernel("compiled_gdn_g_bfloat16_bfloat16", compiled_gdn_g, bfloat16_t, bfloat16_t)
instantiate_kernel("compiled_gdn_g_bfloat16_float32", compiled_gdn_g, bfloat16_t, float)
instantiate_kernel("compiled_gdn_g_float16_float16", compiled_gdn_g, float16_t, float16_t)
instantiate_kernel("compiled_gdn_g_float16_float32", compiled_gdn_g, float16_t, float)
instantiate_kernel("compiled_gdn_g_float32_float32", compiled_gdn_g, float, float)

instantiate_kernel("compiled_gdn_g_beta_bfloat16_bfloat16", compiled_gdn_g_beta, bfloat16_t, bfloat16_t)
instantiate_kernel("compiled_gdn_g_beta_bfloat16_float32", compiled_gdn_g_beta, bfloat16_t, float)
instantiate_kernel("compiled_gdn_g_beta_float16_float16", compiled_gdn_g_beta, float16_t, float16_t)
instantiate_kernel("compiled_gdn_g_beta_float16_float32", compiled_gdn_g_beta, float16_t, float)
instantiate_kernel("compiled_gdn_g_beta_float32_float32", compiled_gdn_g_beta, float, float)
// clang-format on
