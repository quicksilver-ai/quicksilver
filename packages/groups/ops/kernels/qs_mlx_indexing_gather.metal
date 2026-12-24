// Copyright © 2023-2025 Apple Inc.
// Precompiled Stock MLX v0.33.0 `gather` Metal kernels (MIT), verbatim from
// packages/mlx_stock_metal/mlx/backend/metal/kernels/indexing/gather.h and
// mlx/backend/metal/kernels/jit/indexing.h (#1369).
// Note: `gather_impl` only branches on IDX_NDIM == 0, IDX_NDIM == 1, and IDX_NDIM >= 2 (using
// runtime `indices.ndim` for all shape/stride math), so IDX_NDIM in {0, 1, 2} covers all ranks.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/indexing/gather.h"

#define instantiate_gather_0(tname, T) \
  [[kernel]] void gather##tname##_0_0_int( \
      const device T* src [[buffer(0)]], \
      device T* out [[buffer(1)]], \
      const constant int* src_shape [[buffer(2)]], \
      const constant int64_t* src_strides [[buffer(3)]], \
      const constant size_t& src_ndim [[buffer(4)]], \
      const constant int* slice_sizes [[buffer(5)]], \
      const constant int* axes [[buffer(6)]], \
      const constant int* idx_shapes [[buffer(7)]], \
      const constant int64_t* idx_strides [[buffer(8)]], \
      const constant bool* idx_contigs [[buffer(9)]], \
      const constant int& idx_ndim [[buffer(10)]], \
      uint3 index [[thread_position_in_grid]], \
      uint3 grid_dim [[threads_per_grid]]) { \
    Indices<bool, 0> idxs{ {}, idx_shapes, idx_strides, idx_contigs, idx_ndim }; \
    return gather_impl<T, bool, 0, 0, int>( \
        src, out, src_shape, src_strides, src_ndim, slice_sizes, axes, idxs, index, grid_dim); \
  }

#define instantiate_gather_1_nd(tname, T, iname, IdxT, ND) \
  [[kernel]] void gather##tname##iname##_1_##ND##_int( \
      const device T* src [[buffer(0)]], \
      device T* out [[buffer(1)]], \
      const constant int* src_shape [[buffer(2)]], \
      const constant int64_t* src_strides [[buffer(3)]], \
      const constant size_t& src_ndim [[buffer(4)]], \
      const constant int* slice_sizes [[buffer(5)]], \
      const constant int* axes [[buffer(6)]], \
      const constant int* idx_shapes [[buffer(7)]], \
      const constant int64_t* idx_strides [[buffer(8)]], \
      const constant bool* idx_contigs [[buffer(9)]], \
      const constant int& idx_ndim [[buffer(10)]], \
      const device IdxT* idx0 [[buffer(20)]], \
      uint3 index [[thread_position_in_grid]], \
      uint3 grid_dim [[threads_per_grid]]) { \
    Indices<IdxT, 1> idxs{ { idx0 }, idx_shapes, idx_strides, idx_contigs, idx_ndim }; \
    return gather_impl<T, IdxT, 1, ND, int>( \
        src, out, src_shape, src_strides, src_ndim, slice_sizes, axes, idxs, index, grid_dim); \
  }

#define instantiate_gather_2_nd(tname, T, iname, IdxT, ND) \
  [[kernel]] void gather##tname##iname##_2_##ND##_int( \
      const device T* src [[buffer(0)]], \
      device T* out [[buffer(1)]], \
      const constant int* src_shape [[buffer(2)]], \
      const constant int64_t* src_strides [[buffer(3)]], \
      const constant size_t& src_ndim [[buffer(4)]], \
      const constant int* slice_sizes [[buffer(5)]], \
      const constant int* axes [[buffer(6)]], \
      const constant int* idx_shapes [[buffer(7)]], \
      const constant int64_t* idx_strides [[buffer(8)]], \
      const constant bool* idx_contigs [[buffer(9)]], \
      const constant int& idx_ndim [[buffer(10)]], \
      const device IdxT* idx0 [[buffer(20)]], \
      const device IdxT* idx1 [[buffer(21)]], \
      uint3 index [[thread_position_in_grid]], \
      uint3 grid_dim [[threads_per_grid]]) { \
    Indices<IdxT, 2> idxs{ { idx0, idx1 }, idx_shapes, idx_strides, idx_contigs, idx_ndim }; \
    return gather_impl<T, IdxT, 2, ND, int>( \
        src, out, src_shape, src_strides, src_ndim, slice_sizes, axes, idxs, index, grid_dim); \
  }

#define instantiate_gather_3_nd(tname, T, iname, IdxT, ND) \
  [[kernel]] void gather##tname##iname##_3_##ND##_int( \
      const device T* src [[buffer(0)]], \
      device T* out [[buffer(1)]], \
      const constant int* src_shape [[buffer(2)]], \
      const constant int64_t* src_strides [[buffer(3)]], \
      const constant size_t& src_ndim [[buffer(4)]], \
      const constant int* slice_sizes [[buffer(5)]], \
      const constant int* axes [[buffer(6)]], \
      const constant int* idx_shapes [[buffer(7)]], \
      const constant int64_t* idx_strides [[buffer(8)]], \
      const constant bool* idx_contigs [[buffer(9)]], \
      const constant int& idx_ndim [[buffer(10)]], \
      const device IdxT* idx0 [[buffer(20)]], \
      const device IdxT* idx1 [[buffer(21)]], \
      const device IdxT* idx2 [[buffer(22)]], \
      uint3 index [[thread_position_in_grid]], \
      uint3 grid_dim [[threads_per_grid]]) { \
    Indices<IdxT, 3> idxs{ { idx0, idx1, idx2 }, idx_shapes, idx_strides, idx_contigs, idx_ndim }; \
    return gather_impl<T, IdxT, 3, ND, int>( \
        src, out, src_shape, src_strides, src_ndim, slice_sizes, axes, idxs, index, grid_dim); \
  }

#define instantiate_gather_1_all_nd(tname, T, iname, IdxT) \
  instantiate_gather_1_nd(tname, T, iname, IdxT, 0) \
  instantiate_gather_1_nd(tname, T, iname, IdxT, 1) \
  instantiate_gather_1_nd(tname, T, iname, IdxT, 2)

#define instantiate_gather_2_all_nd(tname, T, iname, IdxT) \
  instantiate_gather_2_nd(tname, T, iname, IdxT, 0) \
  instantiate_gather_2_nd(tname, T, iname, IdxT, 1) \
  instantiate_gather_2_nd(tname, T, iname, IdxT, 2)

#define instantiate_gather_3_all_nd(tname, T, iname, IdxT) \
  instantiate_gather_3_nd(tname, T, iname, IdxT, 0) \
  instantiate_gather_3_nd(tname, T, iname, IdxT, 1) \
  instantiate_gather_3_nd(tname, T, iname, IdxT, 2)

#define instantiate_gather_type(tname, T) \
  instantiate_gather_0(tname, T) \
  instantiate_gather_1_all_nd(tname, T, uint8, uint8_t) \
  instantiate_gather_1_all_nd(tname, T, uint16, uint16_t) \
  instantiate_gather_1_all_nd(tname, T, uint32, uint32_t) \
  instantiate_gather_1_all_nd(tname, T, uint64, uint64_t) \
  instantiate_gather_1_all_nd(tname, T, int8, int8_t) \
  instantiate_gather_1_all_nd(tname, T, int16, int16_t) \
  instantiate_gather_1_all_nd(tname, T, int32, int32_t) \
  instantiate_gather_1_all_nd(tname, T, int64, int64_t) \
  instantiate_gather_2_all_nd(tname, T, int16, int16_t) \
  instantiate_gather_2_all_nd(tname, T, int32, int32_t) \
  instantiate_gather_2_all_nd(tname, T, uint32, uint32_t) \
  instantiate_gather_2_all_nd(tname, T, int64, int64_t) \
  instantiate_gather_2_all_nd(tname, T, uint64, uint64_t) \
  instantiate_gather_3_all_nd(tname, T, int16, int16_t) \
  instantiate_gather_3_all_nd(tname, T, int32, int32_t) \
  instantiate_gather_3_all_nd(tname, T, uint32, uint32_t) \
  instantiate_gather_3_all_nd(tname, T, int64, int64_t) \
  instantiate_gather_3_all_nd(tname, T, uint64, uint64_t)

instantiate_gather_type(bool_, bool)
instantiate_gather_type(uint8, uint8_t)
instantiate_gather_type(uint16, uint16_t)
instantiate_gather_type(uint32, uint32_t)
instantiate_gather_type(uint64, uint64_t)
instantiate_gather_type(int8, int8_t)
instantiate_gather_type(int16, int16_t)
instantiate_gather_type(int32, int32_t)
instantiate_gather_type(int64, int64_t)
instantiate_gather_type(float16, half)
instantiate_gather_type(float32, float)
instantiate_gather_type(bfloat16, bfloat16_t)
// clang-format on
