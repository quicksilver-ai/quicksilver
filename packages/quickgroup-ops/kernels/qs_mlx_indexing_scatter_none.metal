// Copyright © 2023-2025 Apple Inc.
// Precompiled Stock MLX v0.33.0 `scatter` (`None`) Metal kernels (MIT), verbatim from
// packages/mlx_stock_metal/mlx/backend/metal/kernels/indexing/scatter.h and
// mlx/backend/metal/kernels/jit/indexing.h (#1369).

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/reduce_utils.h"
#include "mlx/backend/metal/kernels/indexing/scatter.h"

#define instantiate_scatter_none_0(tname, T, updc) \
  [[kernel]] void scatter##tname##_none_0_updc_##updc##_nwork1_int( \
      const device T* updates [[buffer(1)]], \
      device mlx_atomic<T>* out [[buffer(2)]], \
      const constant int* upd_shape [[buffer(3)]], \
      const constant int64_t* upd_strides [[buffer(4)]], \
      const constant size_t& upd_ndim [[buffer(5)]], \
      const constant size_t& upd_size [[buffer(6)]], \
      const constant int* out_shape [[buffer(7)]], \
      const constant int64_t* out_strides [[buffer(8)]], \
      const constant size_t& out_ndim [[buffer(9)]], \
      const constant int* axes [[buffer(10)]], \
      const constant int* idx_shapes [[buffer(11)]], \
      const constant int64_t* idx_strides [[buffer(12)]], \
      const constant bool* idx_contigs [[buffer(13)]], \
      const constant int& idx_ndim [[buffer(14)]], \
      const constant size_t& idx_size [[buffer(15)]], \
      uint2 gid [[thread_position_in_grid]]) { \
    Indices<bool, 0> idxs{ {}, idx_shapes, idx_strides, idx_contigs, idx_ndim }; \
    return scatter_impl<T, bool, None, 0, updc, 1, int>( \
        updates, out, upd_shape, upd_strides, upd_ndim, upd_size, out_shape, out_strides, out_ndim, axes, idx_size, idxs, gid); \
  }

#define instantiate_scatter_none_1(tname, T, iname, IdxT, updc, nw) \
  [[kernel]] void scatter##tname##iname##_none_1_updc_##updc##_nwork##nw##_int( \
      const device T* updates [[buffer(1)]], \
      device mlx_atomic<T>* out [[buffer(2)]], \
      const constant int* upd_shape [[buffer(3)]], \
      const constant int64_t* upd_strides [[buffer(4)]], \
      const constant size_t& upd_ndim [[buffer(5)]], \
      const constant size_t& upd_size [[buffer(6)]], \
      const constant int* out_shape [[buffer(7)]], \
      const constant int64_t* out_strides [[buffer(8)]], \
      const constant size_t& out_ndim [[buffer(9)]], \
      const constant int* axes [[buffer(10)]], \
      const constant int* idx_shapes [[buffer(11)]], \
      const constant int64_t* idx_strides [[buffer(12)]], \
      const constant bool* idx_contigs [[buffer(13)]], \
      const constant int& idx_ndim [[buffer(14)]], \
      const constant size_t& idx_size [[buffer(15)]], \
      const device IdxT* idx0 [[buffer(20)]], \
      uint2 gid [[thread_position_in_grid]]) { \
    Indices<IdxT, 1> idxs{ { idx0 }, idx_shapes, idx_strides, idx_contigs, idx_ndim }; \
    return scatter_impl<T, IdxT, None, 1, updc, nw, int>( \
        updates, out, upd_shape, upd_strides, upd_ndim, upd_size, out_shape, out_strides, out_ndim, axes, idx_size, idxs, gid); \
  }

#define instantiate_scatter_none_2(tname, T, iname, IdxT, updc) \
  [[kernel]] void scatter##tname##iname##_none_2_updc_##updc##_nwork1_int( \
      const device T* updates [[buffer(1)]], \
      device mlx_atomic<T>* out [[buffer(2)]], \
      const constant int* upd_shape [[buffer(3)]], \
      const constant int64_t* upd_strides [[buffer(4)]], \
      const constant size_t& upd_ndim [[buffer(5)]], \
      const constant size_t& upd_size [[buffer(6)]], \
      const constant int* out_shape [[buffer(7)]], \
      const constant int64_t* out_strides [[buffer(8)]], \
      const constant size_t& out_ndim [[buffer(9)]], \
      const constant int* axes [[buffer(10)]], \
      const constant int* idx_shapes [[buffer(11)]], \
      const constant int64_t* idx_strides [[buffer(12)]], \
      const constant bool* idx_contigs [[buffer(13)]], \
      const constant int& idx_ndim [[buffer(14)]], \
      const constant size_t& idx_size [[buffer(15)]], \
      const device IdxT* idx0 [[buffer(20)]], \
      const device IdxT* idx1 [[buffer(21)]], \
      uint2 gid [[thread_position_in_grid]]) { \
    Indices<IdxT, 2> idxs{ { idx0, idx1 }, idx_shapes, idx_strides, idx_contigs, idx_ndim }; \
    return scatter_impl<T, IdxT, None, 2, updc, 1, int>( \
        updates, out, upd_shape, upd_strides, upd_ndim, upd_size, out_shape, out_strides, out_ndim, axes, idx_size, idxs, gid); \
  }

#define instantiate_scatter_none_type(tname, T) \
  instantiate_scatter_none_0(tname, T, true) \
  instantiate_scatter_none_0(tname, T, false) \
  instantiate_scatter_none_1(tname, T, int32, int32_t, true, 1) \
  instantiate_scatter_none_1(tname, T, int32, int32_t, false, 1) \
  instantiate_scatter_none_1(tname, T, int32, int32_t, true, 4) \
  instantiate_scatter_none_1(tname, T, int32, int32_t, false, 4) \
  instantiate_scatter_none_1(tname, T, uint32, uint32_t, true, 1) \
  instantiate_scatter_none_1(tname, T, uint32, uint32_t, false, 1) \
  instantiate_scatter_none_1(tname, T, uint32, uint32_t, true, 4) \
  instantiate_scatter_none_1(tname, T, uint32, uint32_t, false, 4) \
  instantiate_scatter_none_1(tname, T, int64, int64_t, true, 1) \
  instantiate_scatter_none_1(tname, T, int64, int64_t, false, 1) \
  instantiate_scatter_none_1(tname, T, int64, int64_t, true, 4) \
  instantiate_scatter_none_1(tname, T, int64, int64_t, false, 4) \
  instantiate_scatter_none_2(tname, T, int32, int32_t, true) \
  instantiate_scatter_none_2(tname, T, int32, int32_t, false) \
  instantiate_scatter_none_2(tname, T, uint32, uint32_t, true) \
  instantiate_scatter_none_2(tname, T, uint32, uint32_t, false) \
  instantiate_scatter_none_2(tname, T, int64, int64_t, true) \
  instantiate_scatter_none_2(tname, T, int64, int64_t, false)

instantiate_scatter_none_type(bool_, bool)
instantiate_scatter_none_type(uint8, uint8_t)
instantiate_scatter_none_type(uint16, uint16_t)
instantiate_scatter_none_type(uint32, uint32_t)
instantiate_scatter_none_type(int8, int8_t)
instantiate_scatter_none_type(int16, int16_t)
instantiate_scatter_none_type(int32, int32_t)
instantiate_scatter_none_type(float16, half)
instantiate_scatter_none_type(float32, float)
instantiate_scatter_none_type(bfloat16, bfloat16_t)
// clang-format on
