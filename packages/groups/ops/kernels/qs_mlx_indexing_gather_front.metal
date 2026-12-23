// Copyright © 2023-2025 Apple Inc.
// Precompiled Stock MLX v0.33.0 `gather_front` Metal kernels (MIT), verbatim from
// packages/mlx_stock_metal/mlx/backend/metal/kernels/indexing/gather_front.h (#1369).
// Covers all 12 data dtypes x all 8 integer index dtypes x work_per_thread in {1, 2} (LocT=int).

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/indexing/gather_front.h"

#define instantiate_gather_front_1(tname, T, iname, IdxT) \
  instantiate_kernel("gather_front" #tname "_" #iname "_int_1", gather_front, T, IdxT, int, 1)

#define instantiate_gather_front_12(tname, T, iname, IdxT) \
  instantiate_kernel("gather_front" #tname "_" #iname "_int_1", gather_front, T, IdxT, int, 1) \
  instantiate_kernel("gather_front" #tname "_" #iname "_int_2", gather_front, T, IdxT, int, 2)

#define instantiate_gather_front_idxs_1(tname, T) \
  instantiate_gather_front_1(tname, T, uint8, uint8_t) \
  instantiate_gather_front_1(tname, T, uint16, uint16_t) \
  instantiate_gather_front_1(tname, T, uint32, uint32_t) \
  instantiate_gather_front_1(tname, T, uint64, uint64_t) \
  instantiate_gather_front_1(tname, T, int8, int8_t) \
  instantiate_gather_front_1(tname, T, int16, int16_t) \
  instantiate_gather_front_1(tname, T, int32, int32_t) \
  instantiate_gather_front_1(tname, T, int64, int64_t)

#define instantiate_gather_front_idxs_12(tname, T) \
  instantiate_gather_front_12(tname, T, uint8, uint8_t) \
  instantiate_gather_front_12(tname, T, uint16, uint16_t) \
  instantiate_gather_front_12(tname, T, uint32, uint32_t) \
  instantiate_gather_front_12(tname, T, uint64, uint64_t) \
  instantiate_gather_front_12(tname, T, int8, int8_t) \
  instantiate_gather_front_12(tname, T, int16, int16_t) \
  instantiate_gather_front_12(tname, T, int32, int32_t) \
  instantiate_gather_front_12(tname, T, int64, int64_t)

// sizeof(T) < 4: both work_per_thread=1 and work_per_thread=2
instantiate_gather_front_idxs_12(bool_, bool)
instantiate_gather_front_idxs_12(uint8, uint8_t)
instantiate_gather_front_idxs_12(uint16, uint16_t)
instantiate_gather_front_idxs_12(int8, int8_t)
instantiate_gather_front_idxs_12(int16, int16_t)
instantiate_gather_front_idxs_12(float16, half)
instantiate_gather_front_idxs_12(bfloat16, bfloat16_t)

// sizeof(T) >= 4: work_per_thread=1 only
instantiate_gather_front_idxs_1(uint32, uint32_t)
instantiate_gather_front_idxs_1(uint64, uint64_t)
instantiate_gather_front_idxs_1(int32, int32_t)
instantiate_gather_front_idxs_1(int64, int64_t)
instantiate_gather_front_idxs_1(float32, float)
// clang-format on
