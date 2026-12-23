// Copyright © 2023-2024 Apple Inc.
// Instantiation macro from MLX v0.33.0 kernels/quantized.metal (MIT), verbatim; kernel
// bodies from the vendored wheel headers. Route-class slice 3 (non-NAX sorted bf16 affine gather_qmm).

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/quantized_utils.h"
#include "mlx/backend/metal/kernels/quantized.h"

#define instantiate_grouped_qmm(name, type, group_size, bits, transpose) \
  instantiate_kernel( \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_t_" #transpose, \
      name,           \
      type,           \
      group_size,     \
      bits,           \
      false,          \
      transpose)

// gather_qmm_rhs (non-NAX, BM=16, BN=32, BK=32, WM=1, WN=2; quantized.cpp:2324-2346) with
// transpose=true for every group size and bit width quantAdmit accepts.
#define qs_s3_gather(type, group_size, bits) \
  instantiate_grouped_qmm(affine_gather_qmm_rhs, type, group_size, bits, 1)

#define instantiate_gather_qmv(name, type, group_size, bits) \
  instantiate_kernel( \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_0", \
      name,       \
      type,       \
      group_size, \
      bits,       \
      false)

// gather_qmv / gather_qmv_fast (Metal 3.2, both NAX and non-NAX; quantized.cpp:1977-2046)
// for every group size and bit width quantAdmit accepts.
#define qs_s3_gather_qmv(type, group_size, bits) \
  instantiate_gather_qmv(affine_gather_qmv_fast, type, group_size, bits) \
  instantiate_gather_qmv(affine_gather_qmv, type, group_size, bits)

#define qs_s3_gather_bits(type, group_size) \
  qs_s3_gather(type, group_size, 2)         \
  qs_s3_gather(type, group_size, 3)         \
  qs_s3_gather(type, group_size, 4)         \
  qs_s3_gather(type, group_size, 5)         \
  qs_s3_gather(type, group_size, 6)         \
  qs_s3_gather(type, group_size, 8)         \
  qs_s3_gather_qmv(type, group_size, 2)     \
  qs_s3_gather_qmv(type, group_size, 3)     \
  qs_s3_gather_qmv(type, group_size, 4)     \
  qs_s3_gather_qmv(type, group_size, 5)     \
  qs_s3_gather_qmv(type, group_size, 6)     \
  qs_s3_gather_qmv(type, group_size, 8)

#define qs_s3_gather_groups(type) \
  qs_s3_gather_bits(type, 32)     \
  qs_s3_gather_bits(type, 64)     \
  qs_s3_gather_bits(type, 128)

qs_s3_gather_groups(bfloat16_t) // clang-format on
