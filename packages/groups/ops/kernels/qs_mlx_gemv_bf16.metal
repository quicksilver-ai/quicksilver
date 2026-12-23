// Copyright © 2023-2024 Apple Inc.
// Instantiation wrappers for MLX v0.33.0 bfloat16 GEMV / GEMVT / GEMV-wide
// (gemv_bfloat16, gemv_t_bfloat16, gemv_wide_bfloat16; MIT).
// Kernel bodies come verbatim from packages/mlx_stock_metal/.

// clang-format off
#include <metal_simdgroup>
#include <metal_stdlib>

#include "mlx/backend/metal/kernels/gemv.h"

using namespace metal;

#define instantiate_gemv_helper(                                      \
    name, itype, bm, bn, sm, sn, tm, tn, nc, axpby)                   \
  instantiate_kernel(                                                 \
      "gemv_" #name "_bm" #bm "_bn" #bn "_sm" #sm "_sn" #sn "_tm" #tm \
      "_tn" #tn "_nc" #nc "_axpby" #axpby,                            \
      gemv,                                                           \
      itype,                                                          \
      bm,                                                             \
      bn,                                                             \
      sm,                                                             \
      sn,                                                             \
      tm,                                                             \
      tn,                                                             \
      nc,                                                             \
      axpby)

#define instantiate_gemv_c(name, itype, bm, bn, sm, sn, tm, tn)      \
  instantiate_gemv_helper(name, itype, bm, bn, sm, sn, tm, tn, 0, 0) \
  instantiate_gemv_helper(name, itype, bm, bn, sm, sn, tm, tn, 0, 1) \
  instantiate_gemv_helper(name, itype, bm, bn, sm, sn, tm, tn, 1, 0) \
  instantiate_gemv_helper(name, itype, bm, bn, sm, sn, tm, tn, 1, 1)

instantiate_gemv_c(bfloat16, bfloat16_t, 1, 8, 1, 32, 4, 4)
instantiate_gemv_c(bfloat16, bfloat16_t, 1, 8, 1, 32, 1, 4)
instantiate_gemv_c(bfloat16, bfloat16_t, 1, 1, 8,  4, 4, 4)
instantiate_gemv_c(bfloat16, bfloat16_t, 1, 1, 8,  4, 1, 4)
instantiate_gemv_c(bfloat16, bfloat16_t, 4, 1, 1, 32, 1, 4)
instantiate_gemv_c(bfloat16, bfloat16_t, 4, 1, 1, 32, 4, 4)
instantiate_gemv_c(bfloat16, bfloat16_t, 8, 1, 1, 32, 4, 4)

#define instantiate_gemv_t_helper(                          \
    name, itype, bm, bn, sm, sn, tm, tn, nc, axpby)         \
  instantiate_kernel(                                       \
    "gemv_t_" #name "_bm" #bm "_bn" #bn "_sm" #sm "_sn" #sn \
       "_tm" #tm "_tn" #tn "_nc" #nc "_axpby" #axpby,       \
  gemv_t, itype, bm, bn, sm, sn, tm, tn, nc, axpby)

#define instantiate_gemv_t_c(name, itype, bm, bn, sm, sn, tm, tn)      \
  instantiate_gemv_t_helper(name, itype, bm, bn, sm, sn, tm, tn, 0, 0) \
  instantiate_gemv_t_helper(name, itype, bm, bn, sm, sn, tm, tn, 0, 1) \
  instantiate_gemv_t_helper(name, itype, bm, bn, sm, sn, tm, tn, 1, 0) \
  instantiate_gemv_t_helper(name, itype, bm, bn, sm, sn, tm, tn, 1, 1)

instantiate_gemv_t_c(bfloat16, bfloat16_t, 1,  2, 8, 4, 4, 1)
instantiate_gemv_t_c(bfloat16, bfloat16_t, 1,  2, 8, 4, 4, 4)
instantiate_gemv_t_c(bfloat16, bfloat16_t, 1,  4, 8, 4, 4, 4)
instantiate_gemv_t_c(bfloat16, bfloat16_t, 1,  8, 8, 4, 4, 4)
instantiate_gemv_t_c(bfloat16, bfloat16_t, 1, 16, 8, 4, 4, 4)
instantiate_gemv_t_c(bfloat16, bfloat16_t, 1, 16, 4, 8, 4, 4)
instantiate_gemv_t_c(bfloat16, bfloat16_t, 4,  2, 8, 4, 4, 4)

#define instantiate_gemv_wide_helper(name, itype, nv, kl) \
  instantiate_kernel(                                     \
      "gemv_wide_" #name "_nv" #nv "_kl" #kl,             \
      gemv_wide,                                          \
      itype,                                              \
      nv,                                                 \
      kl)

instantiate_gemv_wide_helper(bfloat16, bfloat16_t, 2, 32)
instantiate_gemv_wide_helper(bfloat16, bfloat16_t, 3, 32)
instantiate_gemv_wide_helper(bfloat16, bfloat16_t, 4, 32)
instantiate_gemv_wide_helper(bfloat16, bfloat16_t, 5, 32)
instantiate_gemv_wide_helper(bfloat16, bfloat16_t, 3, 16)
instantiate_gemv_wide_helper(bfloat16, bfloat16_t, 4, 16)
instantiate_gemv_wide_helper(bfloat16, bfloat16_t, 5, 16) // clang-format on
