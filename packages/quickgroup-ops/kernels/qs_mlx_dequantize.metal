// Copyright © 2023-2024 Apple Inc.
// Instantiation macros from MLX v0.33.0 kernels/quantized.metal (MIT), verbatim; kernel
// bodies from the vendored wheel headers in packages/mlx_stock_metal/.
// Affine dequantize across float32/float16/bfloat16, group sizes {32, 64, 128}, bits {2, 3, 4, 5, 6, 8}.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/quantized_utils.h"
#include "mlx/backend/metal/kernels/quantized.h"

#define instantiate_affine_dequantize(type, group_size, bits) \
  instantiate_kernel( \
      "affine_dequantize_" #type "_gs_" #group_size "_b_" #bits "_hgs_0", \
      affine_dequantize, \
      type, \
      group_size, \
      bits, \
      false)

#define instantiate_affine_dequantize_bits(type, group_size) \
  instantiate_affine_dequantize(type, group_size, 2)         \
  instantiate_affine_dequantize(type, group_size, 3)         \
  instantiate_affine_dequantize(type, group_size, 4)         \
  instantiate_affine_dequantize(type, group_size, 5)         \
  instantiate_affine_dequantize(type, group_size, 6)         \
  instantiate_affine_dequantize(type, group_size, 8)

#define instantiate_affine_dequantize_type(type) \
  instantiate_affine_dequantize_bits(type, 32)   \
  instantiate_affine_dequantize_bits(type, 64)   \
  instantiate_affine_dequantize_bits(type, 128)

instantiate_affine_dequantize_type(float)
instantiate_affine_dequantize_type(half)
instantiate_affine_dequantize_type(bfloat16_t)
// clang-format on
