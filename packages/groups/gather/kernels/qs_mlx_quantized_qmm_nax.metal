// Copyright © 2023-2024 Apple Inc.
// Instantiation macros from MLX v0.33.0 kernels/quantized_nax.metal (MIT), verbatim; the kernel bodies
// come from the vendored wheel headers. bf16 affine quantized_matmul, transpose=true: 8-bit matrices, and
// 6 to 16 rows at 6 and 8 bits (#579).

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

instantiate_qmv_nax(bfloat16_t, 64, 4)
instantiate_qmv_nax(bfloat16_t, 64, 6)
instantiate_qmv_nax(bfloat16_t, 64, 8)
instantiate_qmv_nax(bfloat16_t, 128, 6)
instantiate_qmv_nax(bfloat16_t, 128, 8)

// Non-batched kernels qmm_nax and qmm_splitk_nax pick for bf16 (quantized.cpp:1027-1132, 1557-1712).
#define qs_qmm_nax(type, group_size, bits)                                              \
  instantiate_qmm(affine_qmm_t_nax, type, group_size, bits, 0, 0, 32, 64, 2, 2)         \
  instantiate_qmm(affine_qmm_t_nax, type, group_size, bits, 1, 0, 32, 64, 2, 2)         \
  instantiate_qmm(affine_qmm_t_nax, type, group_size, bits, 0, 0, 64, 64, 2, 2)         \
  instantiate_qmm(affine_qmm_t_nax, type, group_size, bits, 1, 0, 64, 64, 2, 2)         \
  instantiate_qmm(affine_qmm_t_nax, type, group_size, bits, 1, 0, 64, 64, 4, 1)         \
  instantiate_qmm(affine_qmm_t_nax_splitk, type, group_size, bits, 1, 0, 64, 64, 4, 1)

qs_qmm_nax(bfloat16_t, 64, 2)
qs_qmm_nax(bfloat16_t, 64, 4)
qs_qmm_nax(bfloat16_t, 64, 8)
qs_qmm_nax(bfloat16_t, 128, 8) // clang-format on
