// Copyright © 2023-2025 Apple Inc.
// Precompiled Stock MLX v0.33.0 `scatter_axis` (`Sum<T>`, backing `scatter_add_axis`) Metal kernels
// (MIT), verbatim from packages/mlx_stock_metal/mlx/backend/metal/kernels/indexing/scatter_axis.h (#1369).
// Covers all 10 GPU-supported (non-8-byte) data dtypes x all 8 integer index dtypes x {cc, cnc, ncc, ncnc}.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/reduce_utils.h"
#include "mlx/backend/metal/kernels/indexing/scatter_axis.h"

#define instantiate_scatter_axis_sum_4(tname, T, iname, IdxT) \
  instantiate_kernel("scatter_axis" #tname #iname "_sum_intcc", scatter_axis, T, IdxT, int, Sum<T>, true, true) \
  instantiate_kernel("scatter_axis" #tname #iname "_sum_intcnc", scatter_axis, T, IdxT, int, Sum<T>, true, false) \
  instantiate_kernel("scatter_axis" #tname #iname "_sum_intncc", scatter_axis, T, IdxT, int, Sum<T>, false, true) \
  instantiate_kernel("scatter_axis" #tname #iname "_sum_intncnc", scatter_axis, T, IdxT, int, Sum<T>, false, false)

#define instantiate_scatter_axis_sum_idxs(tname, T) \
  instantiate_scatter_axis_sum_4(tname, T, uint8, uint8_t) \
  instantiate_scatter_axis_sum_4(tname, T, uint16, uint16_t) \
  instantiate_scatter_axis_sum_4(tname, T, uint32, uint32_t) \
  instantiate_scatter_axis_sum_4(tname, T, uint64, uint64_t) \
  instantiate_scatter_axis_sum_4(tname, T, int8, int8_t) \
  instantiate_scatter_axis_sum_4(tname, T, int16, int16_t) \
  instantiate_scatter_axis_sum_4(tname, T, int32, int32_t) \
  instantiate_scatter_axis_sum_4(tname, T, int64, int64_t)

instantiate_scatter_axis_sum_idxs(bool_, bool)
instantiate_scatter_axis_sum_idxs(uint8, uint8_t)
instantiate_scatter_axis_sum_idxs(uint16, uint16_t)
instantiate_scatter_axis_sum_idxs(uint32, uint32_t)
instantiate_scatter_axis_sum_idxs(int8, int8_t)
instantiate_scatter_axis_sum_idxs(int16, int16_t)
instantiate_scatter_axis_sum_idxs(int32, int32_t)
instantiate_scatter_axis_sum_idxs(float16, half)
instantiate_scatter_axis_sum_idxs(float32, float)
instantiate_scatter_axis_sum_idxs(bfloat16, bfloat16_t)
instantiate_scatter_axis_sum_idxs(complex64, complex64_t)
// clang-format on
