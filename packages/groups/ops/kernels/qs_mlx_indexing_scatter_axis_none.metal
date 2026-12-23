// Copyright © 2023-2025 Apple Inc.
// Precompiled Stock MLX v0.33.0 `scatter_axis` (`None`, backing `put_along_axis`) Metal kernels
// (MIT), verbatim from packages/mlx_stock_metal/mlx/backend/metal/kernels/indexing/scatter_axis.h (#1369).
// Covers all 10 GPU-supported (non-8-byte) data dtypes x all 8 integer index dtypes x {cc, cnc, ncc, ncnc}.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/reduce_utils.h"
#include "mlx/backend/metal/kernels/indexing/scatter_axis.h"

#define instantiate_scatter_axis_none_4(tname, T, iname, IdxT) \
  instantiate_kernel("scatter_axis" #tname #iname "_none_intcc", scatter_axis, T, IdxT, int, None, true, true) \
  instantiate_kernel("scatter_axis" #tname #iname "_none_intcnc", scatter_axis, T, IdxT, int, None, true, false) \
  instantiate_kernel("scatter_axis" #tname #iname "_none_intncc", scatter_axis, T, IdxT, int, None, false, true) \
  instantiate_kernel("scatter_axis" #tname #iname "_none_intncnc", scatter_axis, T, IdxT, int, None, false, false)

#define instantiate_scatter_axis_none_idxs(tname, T) \
  instantiate_scatter_axis_none_4(tname, T, uint8, uint8_t) \
  instantiate_scatter_axis_none_4(tname, T, uint16, uint16_t) \
  instantiate_scatter_axis_none_4(tname, T, uint32, uint32_t) \
  instantiate_scatter_axis_none_4(tname, T, uint64, uint64_t) \
  instantiate_scatter_axis_none_4(tname, T, int8, int8_t) \
  instantiate_scatter_axis_none_4(tname, T, int16, int16_t) \
  instantiate_scatter_axis_none_4(tname, T, int32, int32_t) \
  instantiate_scatter_axis_none_4(tname, T, int64, int64_t)

instantiate_scatter_axis_none_idxs(bool_, bool)
instantiate_scatter_axis_none_idxs(uint8, uint8_t)
instantiate_scatter_axis_none_idxs(uint16, uint16_t)
instantiate_scatter_axis_none_idxs(uint32, uint32_t)
instantiate_scatter_axis_none_idxs(int8, int8_t)
instantiate_scatter_axis_none_idxs(int16, int16_t)
instantiate_scatter_axis_none_idxs(int32, int32_t)
instantiate_scatter_axis_none_idxs(float16, half)
instantiate_scatter_axis_none_idxs(float32, float)
instantiate_scatter_axis_none_idxs(bfloat16, bfloat16_t)
// clang-format on
