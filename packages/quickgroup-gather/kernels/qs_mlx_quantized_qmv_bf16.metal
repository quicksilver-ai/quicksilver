// Copyright © 2023-2024 Apple Inc.
// Instantiation macros from MLX v0.33.0 kernels/quantized.metal (MIT), verbatim; the kernel bodies come
// from the vendored wheel headers. bfloat16 affine quantized_matmul vector/few-row kernels (qmv, qmv_fast,
// qmv_wide, qmv_mma, qmv_quad) for Metal 3.2+ (#579, #1358, #1360).

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/quantized_utils.h"
#include "mlx/backend/metal/kernels/quantized.h"

#define instantiate_qmv(name, type, group_size, bits, batched, partial_rows) \
  instantiate_kernel( \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_batch_" #batched "_pr_" #partial_rows "_r_4", \
      name,           \
      type,           \
      group_size,     \
      bits,           \
      false,          \
      batched,        \
      partial_rows,   \
      4)

#define instantiate_qmv_wide(name, type, group_size, bits, vecs_per_tg, k_lanes, batched) \
  instantiate_kernel( \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_nv_" #vecs_per_tg "_kl_" #k_lanes "_batch_" #batched, \
      name,           \
      type,           \
      group_size,     \
      bits,           \
      false,          \
      vecs_per_tg,    \
      k_lanes,        \
      batched)

#define instantiate_qmv_mma(name, type, group_size, bits, wk, bn, tm) \
  instantiate_kernel( \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_wk_" #wk "_bn_" #bn "_tm_" #tm, \
      name,           \
      type,           \
      group_size,     \
      bits,           \
      false,          \
      wk,             \
      bn,             \
      tm)

#define instantiate_qmv_quad(name, type, group_size, bits, d, batched) \
  instantiate_kernel( \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_d_" #d "_batch_" #batched, \
      name,           \
      type,           \
      group_size,     \
      bits,           \
      d,              \
      batched)

#define qs_qmv_bf16(group_size, bits)                                           \
  instantiate_qmv(affine_qmv, bfloat16_t, group_size, bits, 0, 0)               \
  instantiate_qmv(affine_qmv_fast, bfloat16_t, group_size, bits, 0, 0)          \
  instantiate_qmv(affine_qmv_fast, bfloat16_t, group_size, bits, 0, 1)          \
  instantiate_qmv_wide(affine_qmv_wide, bfloat16_t, group_size, bits, 2, 8, 0)  \
  instantiate_qmv_wide(affine_qmv_wide, bfloat16_t, group_size, bits, 3, 8, 0)  \
  instantiate_qmv_wide(affine_qmv_wide, bfloat16_t, group_size, bits, 4, 8, 0)  \
  instantiate_qmv_wide(affine_qmv_wide, bfloat16_t, group_size, bits, 5, 8, 0)  \
  instantiate_qmv_wide(affine_qmv_wide, bfloat16_t, group_size, bits, 6, 8, 0)  \
  instantiate_qmv_wide(affine_qmv_wide, bfloat16_t, group_size, bits, 7, 8, 0)  \
  instantiate_qmv_wide(affine_qmv_wide, bfloat16_t, group_size, bits, 8, 8, 0)  \
  instantiate_qmv_mma(affine_qmv_mma, bfloat16_t, group_size, bits, 4, 16, 1)   \
  instantiate_qmv_mma(affine_qmv_mma, bfloat16_t, group_size, bits, 4, 16, 2)   \
  instantiate_qmv_mma(affine_qmv_mma, bfloat16_t, group_size, bits, 4, 32, 1)

#define qs_qmv_bf16_all_bits(group_size) \
  qs_qmv_bf16(group_size, 2)             \
  qs_qmv_bf16(group_size, 3)             \
  qs_qmv_bf16(group_size, 4)             \
  qs_qmv_bf16(group_size, 5)             \
  qs_qmv_bf16(group_size, 6)             \
  qs_qmv_bf16(group_size, 8)

qs_qmv_bf16_all_bits(32)
qs_qmv_bf16_all_bits(64)
qs_qmv_bf16_all_bits(128)

// qmv_quad: K == 64 (bits >= 2, group_size <= 64) or K == 128, power-of-two bits {2, 4, 8}.
#define qs_qmv_quad_bf16_d(group_size, d)                               \
  instantiate_qmv_quad(affine_qmv_quad, bfloat16_t, group_size, 2, d, 0) \
  instantiate_qmv_quad(affine_qmv_quad, bfloat16_t, group_size, 4, d, 0) \
  instantiate_qmv_quad(affine_qmv_quad, bfloat16_t, group_size, 8, d, 0)

qs_qmv_quad_bf16_d(32, 64)
qs_qmv_quad_bf16_d(32, 128)
qs_qmv_quad_bf16_d(64, 64)
qs_qmv_quad_bf16_d(64, 128)
qs_qmv_quad_bf16_d(128, 128) // clang-format on
