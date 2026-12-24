// Copyright © 2023-2025 Apple Inc.
// Precompiled Stock MLX v0.33.0 `gather_axis` Metal kernels (MIT), verbatim from
// packages/mlx_stock_metal/mlx/backend/metal/kernels/indexing/gather_axis.h (#1369).
// Covers all 12 data dtypes x all 8 integer index dtypes x {cc, cnc, ncc, ncnc} (LocT=int).

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/indexing/gather_axis.h"

#define instantiate_gather_axis_4(tname, T, iname, IdxT) \
  instantiate_kernel("gather_axis" #tname #iname "_intcc", gather_axis, T, IdxT, int, true, true) \
  instantiate_kernel("gather_axis" #tname #iname "_intcnc", gather_axis, T, IdxT, int, true, false) \
  instantiate_kernel("gather_axis" #tname #iname "_intncc", gather_axis, T, IdxT, int, false, true) \
  instantiate_kernel("gather_axis" #tname #iname "_intncnc", gather_axis, T, IdxT, int, false, false)

#define instantiate_gather_axis_idxs(tname, T) \
  instantiate_gather_axis_4(tname, T, uint8, uint8_t) \
  instantiate_gather_axis_4(tname, T, uint16, uint16_t) \
  instantiate_gather_axis_4(tname, T, uint32, uint32_t) \
  instantiate_gather_axis_4(tname, T, uint64, uint64_t) \
  instantiate_gather_axis_4(tname, T, int8, int8_t) \
  instantiate_gather_axis_4(tname, T, int16, int16_t) \
  instantiate_gather_axis_4(tname, T, int32, int32_t) \
  instantiate_gather_axis_4(tname, T, int64, int64_t)

instantiate_gather_axis_idxs(bool_, bool)
instantiate_gather_axis_idxs(uint8, uint8_t)
instantiate_gather_axis_idxs(uint16, uint16_t)
instantiate_gather_axis_idxs(uint32, uint32_t)
instantiate_gather_axis_idxs(uint64, uint64_t)
instantiate_gather_axis_idxs(int8, int8_t)
instantiate_gather_axis_idxs(int16, int16_t)
instantiate_gather_axis_idxs(int32, int32_t)
instantiate_gather_axis_idxs(int64, int64_t)
instantiate_gather_axis_idxs(float16, half)
instantiate_gather_axis_idxs(float32, float)
instantiate_gather_axis_idxs(bfloat16, bfloat16_t)
// clang-format on
