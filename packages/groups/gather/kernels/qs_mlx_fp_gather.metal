// Copyright © 2025-2026 Apple Inc.
// Instantiation macros from MLX v0.33.0 kernels/fp_quantized.metal (MIT), verbatim; kernel
// bodies from the vendored wheel headers. Metal 3.2 bf16 mxfp8/mxfp4 gather_qmm_rhs (non-NAX)
// and gather_qmv / gather_qmv_fast (both NAX and non-NAX).

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/quantized_utils.h"
#include "mlx/backend/metal/kernels/fp_quantized.h"

#define instantiate_grouped_qmm(name, type, mode, group_size, bits, has_global_scale, transpose) \
  instantiate_kernel(   \
      #mode "_" #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_" #has_global_scale "_t_" #transpose, \
      fp_ ## name,      \
      type,             \
      group_size,       \
      bits,             \
      has_global_scale, \
      transpose)

#define instantiate_simple(name, type, mode, group_size, bits, has_global_scale) \
  instantiate_kernel(   \
      #mode "_" #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_" #has_global_scale, \
      fp_ ## name,      \
      type,             \
      group_size,       \
      bits,             \
      has_global_scale)

// gather_qmm_rhs (non-NAX, BM=16, BN=32, BK=32, WM=1, WN=2; quantized.cpp:2324-2346)
instantiate_grouped_qmm(gather_qmm_rhs, bfloat16_t, mxfp8, 32, 8, 0, 1)
instantiate_grouped_qmm(gather_qmm_rhs, bfloat16_t, mxfp4, 32, 4, 0, 1)

// gather_qmv / gather_qmv_fast (Metal 3.2, both NAX and non-NAX; quantized.cpp:1977-2046)
instantiate_simple(gather_qmv_fast, bfloat16_t, mxfp8, 32, 8, 0)
instantiate_simple(gather_qmv, bfloat16_t, mxfp8, 32, 8, 0)
instantiate_simple(gather_qmv_fast, bfloat16_t, mxfp4, 32, 4, 0)
instantiate_simple(gather_qmv, bfloat16_t, mxfp4, 32, 4, 0)
// clang-format on
