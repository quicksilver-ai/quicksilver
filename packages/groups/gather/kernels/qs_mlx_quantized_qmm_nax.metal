// Copyright © 2023-2024 Apple Inc.
// Instantiation macros from MLX v0.33.0 kernels/quantized_nax.metal (MIT), verbatim; the kernel bodies
// come from the vendored wheel headers. bfloat16 affine quantized_matmul NAX kernels
// (qmm_t_nax incl. staged wm=4,wn=1, qmm_t_nax_splitk staged, qmm_n_nax, and qmv_nax) for Metal 4.0 (#579, #1358).

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"
#include "mlx/backend/metal/kernels/steel/gemm/loader.h"
#include "mlx/backend/metal/kernels/quantized_nax.h"

#define instantiate_qmm(name, type, group_size, bits, aligned_n, batch, bm, bn, wm, wn) \
  instantiate_kernel( \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_alN_" #aligned_n "_batch_" #batch "_bm_" #bm "_bn_" #bn "_wm_" #wm "_wn_" #wn, \
      name,       \
      type,       \
      group_size, \
      bits,       \
      false,      \
      aligned_n,  \
      batch,      \
      bm,         \
      64,         \
      bn,         \
      wm,         \
      wn)

#define instantiate_qmv_nax(type, group_size, bits)                                 \
  instantiate_kernel(                                                               \
      "affine_qmv_nax_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_wk_8_bn_32",   \
      affine_qmv_nax,                                                               \
      type,                                                                         \
      group_size,                                                                   \
      bits,                                                                         \
      false,                                                                        \
      8,                                                                            \
      32)

// Stock MLX 0.33.0 non-batched bfloat16 NAX kernels (quantized_nax.metal:44-101).
#define qs_qmm_bf16_nax(group_size, bits)                                                       \
  instantiate_qmm(affine_qmm_t_nax, bfloat16_t, group_size, bits, 0, 0, 32, 64, 2, 2)           \
  instantiate_qmm(affine_qmm_t_nax, bfloat16_t, group_size, bits, 1, 0, 32, 64, 2, 2)           \
  instantiate_qmm(affine_qmm_t_nax, bfloat16_t, group_size, bits, 0, 0, 64, 64, 2, 2)           \
  instantiate_qmm(affine_qmm_t_nax, bfloat16_t, group_size, bits, 1, 0, 64, 64, 2, 2)           \
  instantiate_qmm(affine_qmm_t_nax, bfloat16_t, group_size, bits, 1, 0, 64, 64, 4, 1)           \
  instantiate_qmm(affine_qmm_t_nax_splitk, bfloat16_t, group_size, bits, 1, 0, 64, 64, 4, 1)    \
  instantiate_qmm(affine_qmm_n_nax, bfloat16_t, group_size, bits, 0, 0, 64, 64, 2, 2)

#define qs_qmm_bf16_nax_all_bits(group_size)     \
  qs_qmm_bf16_nax(group_size, 2)                 \
  qs_qmm_bf16_nax(group_size, 3)                 \
  qs_qmm_bf16_nax(group_size, 4)                 \
  qs_qmm_bf16_nax(group_size, 5)                 \
  qs_qmm_bf16_nax(group_size, 6)                 \
  qs_qmm_bf16_nax(group_size, 8)                 \
  instantiate_qmv_nax(bfloat16_t, group_size, 3) \
  instantiate_qmv_nax(bfloat16_t, group_size, 4) \
  instantiate_qmv_nax(bfloat16_t, group_size, 5) \
  instantiate_qmv_nax(bfloat16_t, group_size, 6) \
  instantiate_qmv_nax(bfloat16_t, group_size, 8)

qs_qmm_bf16_nax_all_bits(32)
qs_qmm_bf16_nax_all_bits(64)
qs_qmm_bf16_nax_all_bits(128) // clang-format on
