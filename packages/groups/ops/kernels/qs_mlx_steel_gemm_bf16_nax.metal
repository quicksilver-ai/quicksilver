// Copyright © 2025 Apple Inc.
// Instantiation wrapper for MLX v0.33.0 bfloat16 NAX fused steel GEMM (MIT).
// Kernel body comes verbatim from packages/mlx_stock_metal/.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm_nax.h"
#include "mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_fused_nax.h"

#define instantiate_steel_fused_nax(tname, trans_a, trans_b, bm, bn, bk, wm, wn) \
  instantiate_kernel(                                                            \
      "steel_gemm_fused_nax_" #tname "_bfloat16_bfloat16"                          \
      "_bm" #bm "_bn" #bn "_bk" #bk "_wm" #wm "_wn" #wn,                         \
      gemm,                                                                      \
      bfloat,                                                                     \
      bm,                                                                        \
      bn,                                                                        \
      bk,                                                                        \
      wm,                                                                        \
      wn,                                                                        \
      trans_a,                                                                   \
      trans_b,                                                                   \
      float)

#define instantiate_steel_fused_nax_all_t(bm, bn, bk, wm, wn)        \
  instantiate_steel_fused_nax(nn, false, false, bm, bn, bk, wm, wn)  \
  instantiate_steel_fused_nax(nt, false, true,  bm, bn, bk, wm, wn)  \
  instantiate_steel_fused_nax(tn, true,  false, bm, bn, bk, wm, wn)  \
  instantiate_steel_fused_nax(tt, true,  true,  bm, bn, bk, wm, wn)

// All bfloat16 tile configs reachable from steel_matmul_regular_axpby_nax across device classes.
instantiate_steel_fused_nax_all_t(128, 128, 512, 4, 4)
instantiate_steel_fused_nax_all_t(64,  128, 256, 2, 4)
instantiate_steel_fused_nax_all_t(64,  128, 64,  2, 4)
instantiate_steel_fused_nax_all_t(128, 64,  512, 4, 2)
instantiate_steel_fused_nax_all_t(64,  128, 512, 2, 4) // clang-format on
