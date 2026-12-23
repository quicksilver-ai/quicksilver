// Copyright © 2025-2026 Apple Inc.
// Instantiation macros from MLX v0.33.0 kernels/fp_quantized.metal (MIT), verbatim; kernel
// bodies come from vendored packages/mlx_stock_metal/mlx/backend/metal/kernels/fp_quantized.h.
// Non-NAX Metal 3.2 plain MXFP8 / MXFP4 quantized_matmul matrix kernels (qmm_t, qmm_t_splitk,
// qmm_n, qvm, qvm_splitk) across float, float16_t, and bfloat16_t (#1000, #562).

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/quantized_utils.h"
#include "mlx/backend/metal/kernels/fp_quantized.h"

#define instantiate_fp_qmm(name, type, mode, group_size, bits, aligned_n, batched, bm, bn) \
  instantiate_kernel(                                                                       \
      #mode "_" #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_alN_" #aligned_n     \
      "_batch_" #batched "_bm_" #bm "_bn_" #bn,                                             \
      fp_##name,                                                                            \
      type,                                                                                 \
      group_size,                                                                           \
      bits,                                                                                 \
      false,                                                                                \
      aligned_n,                                                                            \
      batched,                                                                              \
      bm,                                                                                   \
      32,                                                                                   \
      bn)

#define instantiate_fp_qmm_aligned(name, type, mode, group_size, bits, bm, bn) \
  instantiate_fp_qmm(name, type, mode, group_size, bits, 0, 0, bm, bn)         \
  instantiate_fp_qmm(name, type, mode, group_size, bits, 1, 0, bm, bn)

#define instantiate_fp_qvm(name, type, mode, group_size, bits, batched)            \
  instantiate_kernel(                                                              \
      #mode "_" #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_batch_"     \
      #batched,                                                                    \
      fp_##name,                                                                   \
      type,                                                                        \
      group_size,                                                                  \
      bits,                                                                        \
      false,                                                                       \
      batched)

#define instantiate_fp_qvm_splitk(name, type, mode, group_size, bits, split_k)     \
  instantiate_kernel(                                                              \
      #mode "_" #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_spk_"       \
      #split_k,                                                                    \
      fp_##name,                                                                   \
      type,                                                                        \
      group_size,                                                                  \
      bits,                                                                        \
      false,                                                                       \
      split_k)

#define qs_fp_qmm_mode(type, mode, group_size, bits)                                   \
  instantiate_fp_qmm_aligned(qmm_t, type, mode, group_size, bits, 32, 32)              \
  instantiate_fp_qmm_aligned(qmm_t_splitk, type, mode, group_size, bits, 32, 32)       \
  instantiate_fp_qmm(qmm_n, type, mode, group_size, bits, 0, 0, 32, 32)                \
  instantiate_fp_qvm(qvm, type, mode, group_size, bits, 0)                             \
  instantiate_fp_qvm_splitk(qvm_splitk, type, mode, group_size, bits, 8)               \
  instantiate_fp_qvm_splitk(qvm_splitk, type, mode, group_size, bits, 32)

#define qs_fp_qmm_all(type)                \
  qs_fp_qmm_mode(type, mxfp8, 32, 8)       \
  qs_fp_qmm_mode(type, mxfp4, 32, 4)

qs_fp_qmm_all(float)
qs_fp_qmm_all(float16_t)
qs_fp_qmm_all(bfloat16_t)

// Specializations for Fp4HalfLoader with 64x64 tiles (quantized.cpp:1350-1399).
instantiate_fp_qmm_aligned(qmm_t, float16_t, mxfp4, 32, 4, 64, 64) // clang-format on
