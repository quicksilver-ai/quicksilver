// Copyright © 2025-2026 Apple Inc.
// Instantiation macros from MLX v0.33.0 kernels/fp_quantized.metal (MIT), verbatim; kernel
// bodies come from vendored packages/mlx_stock_metal/mlx/backend/metal/kernels/fp_quantized.h.
// Non-NAX Metal 3.2 plain MXFP8 / MXFP4 quantized_matmul vector/few-row kernels (qmv, qmv_fast,
// qmv_wide, qmv_mma, qmv_quad) across float, float16_t, and bfloat16_t (#1000, #562).

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/quantized_utils.h"
#include "mlx/backend/metal/kernels/fp_quantized.h"

#define instantiate_fp_qmv(name, type, mode, group_size, bits, batched, partial_rows) \
  instantiate_kernel(                                                                  \
      #mode "_" #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_batch_"         \
      #batched "_pr_" #partial_rows "_r_4",                                            \
      fp_##name,                                                                       \
      type,                                                                            \
      group_size,                                                                      \
      bits,                                                                            \
      false,                                                                           \
      batched,                                                                         \
      partial_rows,                                                                    \
      4)

#define instantiate_fp_qmv_wide(type, mode, group_size, bits, vecs_per_tg)        \
  instantiate_kernel(                                                             \
      #mode "_qmv_wide_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_nv_"        \
      #vecs_per_tg "_kl_16_batch_0",                                              \
      fp_qmv_wide,                                                                \
      type,                                                                       \
      group_size,                                                                 \
      bits,                                                                       \
      false,                                                                      \
      vecs_per_tg,                                                                \
      16,                                                                         \
      false)

#define instantiate_fp_qmv_mma(type, mode, group_size, bits, wk, bn, tm)          \
  instantiate_kernel(                                                             \
      #mode "_qmv_mma_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_wk_" #wk     \
      "_bn_" #bn "_tm_" #tm,                                                      \
      fp_qmv_mma,                                                                 \
      type,                                                                       \
      group_size,                                                                 \
      bits,                                                                       \
      false,                                                                      \
      wk,                                                                         \
      bn,                                                                         \
      tm)

#define instantiate_fp_qmv_quad(type, mode, group_size, bits, d)                  \
  instantiate_kernel(                                                             \
      #mode "_qmv_quad_" #type "_gs_" #group_size "_b_" #bits "_d_" #d "_batch_0", \
      fp_qmv_quad,                                                                \
      type,                                                                       \
      group_size,                                                                 \
      bits,                                                                       \
      d,                                                                          \
      false)

#define qs_fp_qmv_mode(type, mode, group_size, bits)                       \
  instantiate_fp_qmv(qmv, type, mode, group_size, bits, 0, 0)              \
  instantiate_fp_qmv(qmv_fast, type, mode, group_size, bits, 0, 0)         \
  instantiate_fp_qmv(qmv_fast, type, mode, group_size, bits, 0, 1)         \
  instantiate_fp_qmv_wide(type, mode, group_size, bits, 2)                 \
  instantiate_fp_qmv_wide(type, mode, group_size, bits, 3)                 \
  instantiate_fp_qmv_wide(type, mode, group_size, bits, 4)                 \
  instantiate_fp_qmv_wide(type, mode, group_size, bits, 5)                 \
  instantiate_fp_qmv_mma(type, mode, group_size, bits, 4, 16, 1)           \
  instantiate_fp_qmv_mma(type, mode, group_size, bits, 4, 16, 2)           \
  instantiate_fp_qmv_mma(type, mode, group_size, bits, 8, 16, 1)           \
  instantiate_fp_qmv_mma(type, mode, group_size, bits, 8, 16, 2)           \
  instantiate_fp_qmv_quad(type, mode, group_size, bits, 64)                \
  instantiate_fp_qmv_quad(type, mode, group_size, bits, 128)

#define qs_fp_qmv_all(type)          \
  qs_fp_qmv_mode(type, mxfp8, 32, 8) \
  qs_fp_qmv_mode(type, mxfp4, 32, 4)

qs_fp_qmv_all(float)
qs_fp_qmv_all(float16_t)
qs_fp_qmv_all(bfloat16_t) // clang-format on
