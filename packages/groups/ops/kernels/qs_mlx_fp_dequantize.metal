// Copyright © 2025-2026 Apple Inc.
// Instantiation macros from MLX v0.33.0 kernels/fp_quantized.metal (MIT), verbatim; kernel
// bodies from the vendored wheel headers in packages/mlx_stock_metal/.
// FP dequantize for mxfp4, mxfp8, and nvfp4 (with and without global_scale) across f32/f16/bf16.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/quantized_utils.h"
#include "mlx/backend/metal/kernels/fp_quantized.h"

#define instantiate_fp_dequantize(type, mode, group_size, bits, has_global_scale) \
  instantiate_kernel( \
      #mode "_dequantize_" #type "_gs_" #group_size "_b_" #bits "_hgs_" #has_global_scale, \
      fp_dequantize, \
      type, \
      group_size, \
      bits, \
      has_global_scale)

#define instantiate_fp_dequantize_type(type)       \
  instantiate_fp_dequantize(type, mxfp4, 32, 4, 0) \
  instantiate_fp_dequantize(type, mxfp8, 32, 8, 0) \
  instantiate_fp_dequantize(type, nvfp4, 16, 4, 0) \
  instantiate_fp_dequantize(type, nvfp4, 16, 4, 1)

instantiate_fp_dequantize_type(float)
instantiate_fp_dequantize_type(half)
instantiate_fp_dequantize_type(bfloat16_t)
// clang-format on
