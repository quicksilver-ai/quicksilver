// Copyright © 2023-2024 Apple Inc.
// Instantiation macro from MLX v0.33.0 kernels/quantized_nax.metal (MIT), verbatim; kernel
// bodies from the vendored wheel headers. Only the instantiations gather step 1a routes to are invoked.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"
#include "mlx/backend/metal/kernels/steel/gemm/loader.h"
#include "mlx/backend/metal/kernels/quantized_nax.h"

#define instantiate_grouped_qmm(name, type, group_size, bits, transpose, bm, bn) \
  instantiate_kernel( \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_t_" #transpose "_bm_" #bm "_bn_" #bn, \
      name,           \
      type,           \
      group_size,     \
      bits,           \
      false,          \
      transpose,      \
      bm,             \
      bn,             \
      64,             \
      2,              \
      2)

// gather_qmm_rhs_nax with transpose=true, bm 32 or 64 by M / E (quantized.cpp:2169-2193), for the
// group sizes and bits quantAdmit accepts.
#define qs_gather_1a(type, group_size, bits)                                          \
  instantiate_grouped_qmm(affine_gather_qmm_rhs_nax, type, group_size, bits, 1, 32, 64) \
  instantiate_grouped_qmm(affine_gather_qmm_rhs_nax, type, group_size, bits, 1, 64, 64)

#define qs_gather_1a_bits(type, group_size) \
  qs_gather_1a(type, group_size, 2)         \
  qs_gather_1a(type, group_size, 3)         \
  qs_gather_1a(type, group_size, 4)         \
  qs_gather_1a(type, group_size, 5)         \
  qs_gather_1a(type, group_size, 6)         \
  qs_gather_1a(type, group_size, 8)

#define qs_gather_1a_groups(type) \
  qs_gather_1a_bits(type, 32)     \
  qs_gather_1a_bits(type, 64)     \
  qs_gather_1a_bits(type, 128)

qs_gather_1a_groups(float)
qs_gather_1a_groups(float16_t) // clang-format on
