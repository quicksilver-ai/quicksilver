// Copyright © 2024 Apple Inc.
// Instantiation macros from MLX v0.33.0 kernels/steel/gemm/kernels/steel_gemm_gather.metal (MIT),
// verbatim; kernel bodies from the vendored wheel headers. Only gather_mm_rhs is invoked: the
// generic gather_mm is an M > 1 route, refused in gather step 1a.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_gather.h"

#define instantiate_gather_mm_rhs(tname, trans_a, trans_b, iname, itype, oname, otype, bm, bn, bk, wm, wn) \
  instantiate_kernel(                                                         \
      "steel_gather_mm_rhs_" #tname "_" #iname "_" #oname "_bm" #bm "_bn" #bn \
      "_bk" #bk "_wm" #wm "_wn" #wn,                                          \
      gather_mm_rhs,                                                          \
      itype,                                                                  \
      bm,                                                                     \
      bn,                                                                     \
      bk,                                                                     \
      wm,                                                                     \
      wn,                                                                     \
      trans_a,                                                                \
      trans_b,                                                                \
      float)

#define instantiate_gather_mm_rhs_transpose_helper(iname, itype, oname, otype, bm, bn, bk, wm, wn) \
  instantiate_gather_mm_rhs(nn, false, false, iname, itype, oname, otype, bm, bn, bk, wm, wn)  \
  instantiate_gather_mm_rhs(nt, false,  true, iname, itype, oname, otype, bm, bn, bk, wm, wn)
// clang-format on

instantiate_gather_mm_rhs_transpose_helper(float16, half, float16, half, 16, 64, 16, 1, 2);
instantiate_gather_mm_rhs_transpose_helper(float32, float, float32, float, 16, 64, 16, 1, 2);
