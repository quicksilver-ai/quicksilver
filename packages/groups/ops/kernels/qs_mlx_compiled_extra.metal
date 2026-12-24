// SPDX-License-Identifier: Apache-2.0
// Prebuilt fused elementwise chains for `mlx_compile` (#1351 PR 2):
// remaining `nn` activations (`relu`, `relu2`, `relu6`, `softplus`, `log_sigmoid`,
// `softsign`, `mish`, `hardswish`, `hard_tanh`, `celu`), Qwen4 `hc_act`, and
// Qwen3.5 GDN `swiglu_f32` / `compute_g` / `_compute_g_beta`.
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
