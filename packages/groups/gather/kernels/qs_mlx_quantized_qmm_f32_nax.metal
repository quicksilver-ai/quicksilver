// Copyright © 2023-2024 Apple Inc.
// Instantiation macros from MLX v0.33.0 kernels/quantized_nax.metal (MIT), verbatim; the kernel bodies
// come from the vendored wheel headers. float32 affine quantized_matmul NAX matrix kernels
// (qmm_t_nax, qmm_t_nax_splitk, qmm_n_nax) for Metal 4.0 (#579).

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

// Stock MLX 0.33.0 non-batched float32 NAX kernels (quantized_nax.metal:44-63).
// Float32 never uses the staged (wm=4, wn=1) schedule or qmv_nax.
#define qs_qmm_f32_nax(group_size, bits)                                                  \
  instantiate_qmm(affine_qmm_t_nax, float, group_size, bits, 0, 0, 32, 64, 2, 2)          \
  instantiate_qmm(affine_qmm_t_nax, float, group_size, bits, 1, 0, 32, 64, 2, 2)          \
  instantiate_qmm(affine_qmm_t_nax, float, group_size, bits, 0, 0, 64, 64, 2, 2)          \
  instantiate_qmm(affine_qmm_t_nax, float, group_size, bits, 1, 0, 64, 64, 2, 2)          \
  instantiate_qmm(affine_qmm_t_nax_splitk, float, group_size, bits, 1, 0, 32, 64, 2, 2)   \
  instantiate_qmm(affine_qmm_t_nax_splitk, float, group_size, bits, 1, 0, 64, 64, 2, 2)   \
  instantiate_qmm(affine_qmm_n_nax, float, group_size, bits, 0, 0, 64, 64, 2, 2)

#define qs_qmm_f32_nax_all_bits(group_size) \
  qs_qmm_f32_nax(group_size, 2)             \
  qs_qmm_f32_nax(group_size, 3)             \
  qs_qmm_f32_nax(group_size, 4)             \
  qs_qmm_f32_nax(group_size, 5)             \
  qs_qmm_f32_nax(group_size, 6)             \
  qs_qmm_f32_nax(group_size, 8)

qs_qmm_f32_nax_all_bits(32)
qs_qmm_f32_nax_all_bits(64)
qs_qmm_f32_nax_all_bits(128) // clang-format on
