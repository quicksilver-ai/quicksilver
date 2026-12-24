// Copyright © 2023-2025 Apple Inc.
// Precompiled Stock MLX v0.33.0 `masked_assign_impl` Metal kernels (MIT), verbatim from
// packages/mlx_stock_metal/mlx/backend/metal/kernels/indexing/masked_scatter.h (#1369).
// Covers all 12 data dtypes x src_contiguous in {true, false} (complete set: 24 kernels).

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/indexing/masked_scatter.h"

#define instantiate_masked_assign(tname, T) \
  instantiate_kernel("masked_assign_" #tname "_true", masked_assign_impl, T, true) \
  instantiate_kernel("masked_assign_" #tname "_false", masked_assign_impl, T, false)

instantiate_masked_assign(bool_, bool)
instantiate_masked_assign(uint8, uint8_t)
instantiate_masked_assign(uint16, uint16_t)
instantiate_masked_assign(uint32, uint32_t)
instantiate_masked_assign(uint64, uint64_t)
instantiate_masked_assign(int8, int8_t)
instantiate_masked_assign(int16, int16_t)
instantiate_masked_assign(int32, int32_t)
instantiate_masked_assign(int64, int64_t)
instantiate_masked_assign(float16, half)
instantiate_masked_assign(float32, float)
instantiate_masked_assign(bfloat16, bfloat16_t)
// clang-format on
