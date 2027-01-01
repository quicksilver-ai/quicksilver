// Copyright © 2026 Apple Inc.
// Instantiation wrapper for MLX v0.33.0 bfloat16 NAX thin steel GEMM (steel_gemm_thin_nax; MIT).
// Kernel body comes verbatim from packages/mlx_stock_metal/.

// clang-format off
#include <metal_stdlib>

#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm_nax.h"
#include "mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_thin_nax.h"

#define instantiate_gemm_thin(tname, trans_b, um, un, sm, sn, ks) \
  instantiate_kernel(                                             \
      "steel_gemm_thin_nax_" #tname "_bfloat16"                     \
      "_um" #um "_un" #un "_sm" #sm "_sn" #sn "_ks" #ks,          \
      gemm_thin_nax, bfloat, um, un, sm, sn, ks, trans_b)

instantiate_gemm_thin(nn, false, 2, 2, 1, 1, 4)
instantiate_gemm_thin(nt, true,  2, 2, 1, 1, 4)
instantiate_gemm_thin(nn, false, 2, 2, 1, 2, 2)
instantiate_gemm_thin(nt, true,  2, 2, 1, 2, 2) // clang-format on
