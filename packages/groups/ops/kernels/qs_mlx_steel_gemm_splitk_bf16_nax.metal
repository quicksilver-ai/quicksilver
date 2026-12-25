// Copyright © 2025-2026 Apple Inc.
// From MLX v0.33.0 mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_splitk_nax.metal (MIT, see THIRD-PARTY-MLX.txt). Changes: bfloat16-only split-K NAX instantiation unit.
// Separate translation unit from qs_mlx_steel_gemm_f32_nax.metal because both
// verbatim stock headers declare file-scope function_constant(200/201).

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm_nax.h"
#include "mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_splitk_nax.h"

#define instantiate_steel_splitk_nax(tname, trans_a, trans_b, bm, bn, bk, wm, wn) \
  instantiate_kernel(                                                             \
      "steel_gemm_splitk_nax_" #tname "_bfloat16_float32"                          \
      "_bm" #bm "_bn" #bn "_bk" #bk "_wm" #wm "_wn" #wn,                          \
      gemm_splitk_nax,                                                            \
      bfloat,                                                                      \
      bm,                                                                         \
      bn,                                                                         \
      bk,                                                                         \
      wm,                                                                         \
      wn,                                                                         \
      trans_a,                                                                    \
      trans_b,                                                                    \
      float)

#define instantiate_steel_splitk_nax_all_t(bm, bn, bk, wm, wn)        \
  instantiate_steel_splitk_nax(nn, false, false, bm, bn, bk, wm, wn)  \
  instantiate_steel_splitk_nax(nt, false, true,  bm, bn, bk, wm, wn)  \
  instantiate_steel_splitk_nax(tn, true,  false, bm, bn, bk, wm, wn)  \
  instantiate_steel_splitk_nax(tt, true,  true,  bm, bn, bk, wm, wn)

// All bfloat16 tile configs reachable from steel_gemm_splitk_axpby_nax across device classes.
instantiate_steel_splitk_nax_all_t(64,  64,  256, 2, 2)
instantiate_steel_splitk_nax_all_t(128, 128, 512, 4, 4)
instantiate_steel_splitk_nax_all_t(128, 64,  512, 4, 2)
instantiate_steel_splitk_nax_all_t(64,  128, 512, 2, 4) // clang-format on
