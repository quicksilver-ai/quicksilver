// Copyright © 2023-2024 Apple Inc.
// Instantiation macros from MLX v0.33.0 kernels/quantized.metal (MIT), verbatim; kernel bodies
// from the vendored wheel headers. Only the instantiations gather step 1a routes to are invoked.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/quantized_utils.h"
#include "mlx/backend/metal/kernels/quantized.h"

#define instantiate_simple(name, type, group_size, bits) \
  instantiate_kernel(   \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_0", \
      name,             \
      type,             \
      group_size,       \
      bits,             \
      false)

#define instantiate_grouped_qmm(name, type, group_size, bits, transpose) \
  instantiate_kernel( \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_t_" #transpose, \
      name,           \
      type,           \
      group_size,     \
      bits,           \
      false,          \
      transpose)

// gather_qmm at M == 1 with transpose=true: gather_qmv(_fast) (quantized.cpp:2004-2023) and
// gather_qmm_rhs off NAX (quantized.cpp:2339-2385), for the group sizes and bits quantAdmit accepts.
#define qs_gather_1a(type, group_size, bits)                           \
  instantiate_simple(affine_gather_qmv_fast, type, group_size, bits)  \
  instantiate_simple(affine_gather_qmv, type, group_size, bits)       \
  instantiate_grouped_qmm(affine_gather_qmm_rhs, type, group_size, bits, 1)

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
