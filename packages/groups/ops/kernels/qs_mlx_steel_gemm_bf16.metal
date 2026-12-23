// Copyright © 2024 Apple Inc.
// Instantiation wrappers for MLX v0.33.0 bfloat16 non-NAX steel GEMM
// (steel_gemm_fused, steel_gemm_splitk, steel_gemm_splitk_accum; MIT).
// Kernel bodies come verbatim from packages/mlx_stock_metal/.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_fused.h"
#include "mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_splitk.h"

#define instantiate_steel_fused(tname, trans_a, trans_b, bm, bn, bk, wm, wn) \
  instantiate_kernel(                                                        \
      "steel_gemm_fused_" #tname "_bfloat16_bfloat16"                          \
      "_bm" #bm "_bn" #bn "_bk" #bk "_wm" #wm "_wn" #wn,                     \
      gemm,                                                                  \
      bfloat16_t,                                                                 \
      bm,                                                                    \
      bn,                                                                    \
      bk,                                                                    \
      wm,                                                                    \
      wn,                                                                    \
      trans_a,                                                               \
      trans_b,                                                               \
      float)

#define instantiate_steel_fused_all_t(bm, bn, bk, wm, wn)        \
  instantiate_steel_fused(nn, false, false, bm, bn, bk, wm, wn)  \
  instantiate_steel_fused(nt, false, true,  bm, bn, bk, wm, wn)  \
  instantiate_steel_fused(tn, true,  false, bm, bn, bk, wm, wn)  \
  instantiate_steel_fused(tt, true,  true,  bm, bn, bk, wm, wn)

// All bfloat16 tile configs reachable from GEMM_TPARAM_MACRO(devc) and the few-row M<=32 override.
instantiate_steel_fused_all_t(64, 64, 16, 2, 2)
instantiate_steel_fused_all_t(64, 64, 16, 1, 2)
instantiate_steel_fused_all_t(64, 32, 32, 2, 2)
instantiate_steel_fused_all_t(32, 64, 16, 1, 2)
instantiate_steel_fused_all_t(32, 32, 16, 2, 2)

#define instantiate_steel_splitk(                                   \
    tname, trans_a, trans_b, bm, bn, bk, wm, wn,                    \
    aname, mn_aligned, kname, k_aligned)                            \
  instantiate_kernel(                                               \
      "steel_gemm_splitk_" #tname "_bfloat16_float32"                \
      "_bm" #bm "_bn" #bn "_bk" #bk "_wm" #wm "_wn" #wn             \
      "_MN_" #aname "_K_" #kname,                                   \
      gemm_splitk,                                                  \
      bfloat16_t,                                                        \
      float,                                                        \
      bm,                                                           \
      bn,                                                           \
      bk,                                                           \
      wm,                                                           \
      wn,                                                           \
      trans_a,                                                      \
      trans_b,                                                      \
      mn_aligned,                                                   \
      k_aligned)

#define instantiate_steel_splitk_aligned(tname, trans_a, trans_b, bm, bn, bk, wm, wn)            \
  instantiate_steel_splitk(tname, trans_a, trans_b, bm, bn, bk, wm, wn, taligned, true,  taligned, true)  \
  instantiate_steel_splitk(tname, trans_a, trans_b, bm, bn, bk, wm, wn, taligned, true,  naligned, false) \
  instantiate_steel_splitk(tname, trans_a, trans_b, bm, bn, bk, wm, wn, naligned, false, taligned, true)  \
  instantiate_steel_splitk(tname, trans_a, trans_b, bm, bn, bk, wm, wn, naligned, false, naligned, false)

#define instantiate_steel_splitk_all_t(bm, bn, bk, wm, wn)             \
  instantiate_steel_splitk_aligned(nn, false, false, bm, bn, bk, wm, wn) \
  instantiate_steel_splitk_aligned(nt, false, true,  bm, bn, bk, wm, wn) \
  instantiate_steel_splitk_aligned(tn, true,  false, bm, bn, bk, wm, wn) \
  instantiate_steel_splitk_aligned(tt, true,  true,  bm, bn, bk, wm, wn)

instantiate_steel_splitk_all_t(16, 16, 16, 2, 2)
instantiate_steel_splitk_all_t(16, 32, 16, 2, 2)
instantiate_steel_splitk_all_t(32, 16, 16, 2, 2)
instantiate_steel_splitk_all_t(32, 32, 16, 2, 2)

// Shared split-K accumulation kernels (used by both non-NAX and NAX bfloat16 split-K).
instantiate_kernel(
    "steel_gemm_splitk_accum_bfloat16_float32",
    gemm_splitk_accum,
    float,
    bfloat16_t)
instantiate_kernel(
    "steel_gemm_splitk_accum_bfloat16_float32_axbpy",
    gemm_splitk_accum_axpby,
    float,
    bfloat16_t) // clang-format on
