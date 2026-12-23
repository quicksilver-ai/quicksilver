// Copyright © 2025-2026 Apple Inc.
// Instantiation macros from MLX v0.33.0 kernels/fp_quantized_nax.metal (MIT), verbatim; kernel
// bodies from the vendored wheel headers. Metal 4.0 NAX sorted bf16 mxfp8/mxfp4 gather_qmm_rhs.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/quantized_utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"
#include "mlx/backend/metal/kernels/fp_quantized_nax.h"

#define instantiate_grouped_qmm(name, type, mode, group_size, bits, has_global_scale, transpose, bm, bn) \
  instantiate_kernel(   \
      #mode "_" #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_" #has_global_scale "_t_" #transpose "_bm_" #bm "_bn_" #bn, \
      fp_ ## name,      \
      type,             \
      group_size,       \
      bits,             \
      has_global_scale, \
      transpose,        \
      bm,               \
      bn,               \
      64,               \
      2,                \
      2)

// gather_qmm_rhs_nax with transpose=true, bm 32 or 64 by B / E (quantized.cpp:2169-2193).
instantiate_grouped_qmm(gather_qmm_rhs_nax, bfloat16_t, mxfp8, 32, 8, 0, 1, 32, 64)
instantiate_grouped_qmm(gather_qmm_rhs_nax, bfloat16_t, mxfp8, 32, 8, 0, 1, 64, 64)
instantiate_grouped_qmm(gather_qmm_rhs_nax, bfloat16_t, mxfp4, 32, 4, 0, 1, 32, 64)
instantiate_grouped_qmm(gather_qmm_rhs_nax, bfloat16_t, mxfp4, 32, 4, 0, 1, 64, 64)
// clang-format on
