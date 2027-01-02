// Copyright © 2023-2025 Apple Inc.
// Precompiled Stock MLX v0.33.0 `scatter` (`Sum`/`Prod`/`Max`/`Min`) Metal kernels (MIT), verbatim
// from packages/mlx_stock_metal/mlx/backend/metal/kernels/indexing/scatter.h and
// mlx/backend/metal/kernels/jit/indexing.h (#1369).

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/reduce_utils.h"
#include "mlx/backend/metal/kernels/indexing/scatter.h"

#define instantiate_scatter_op_0(tname, T, opname, Op, updc) \
  [[kernel]] void scatter##tname##_##opname##_0_updc_##updc##_nwork1_int( \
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
    return scatter_impl<T, bool, Op<T>, 0, updc, 1, int>( \
        updates, out, upd_shape, upd_strides, upd_ndim, upd_size, out_shape, out_strides, out_ndim, axes, idx_size, idxs, gid); \
  }

#define instantiate_scatter_op_1(tname, T, iname, IdxT, opname, Op, updc, nw) \
  [[kernel]] void scatter##tname##iname##_##opname##_1_updc_##updc##_nwork##nw##_int( \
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
    return scatter_impl<T, IdxT, Op<T>, 1, updc, nw, int>( \
        updates, out, upd_shape, upd_strides, upd_ndim, upd_size, out_shape, out_strides, out_ndim, axes, idx_size, idxs, gid); \
  }

#define instantiate_scatter_op_2(tname, T, iname, IdxT, opname, Op, updc) \
  [[kernel]] void scatter##tname##iname##_##opname##_2_updc_##updc##_nwork1_int( \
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
    return scatter_impl<T, IdxT, Op<T>, 2, updc, 1, int>( \
        updates, out, upd_shape, upd_strides, upd_ndim, upd_size, out_shape, out_strides, out_ndim, axes, idx_size, idxs, gid); \
  }

#define instantiate_scatter_op_for_type(tname, T, opname, Op) \
  instantiate_scatter_op_0(tname, T, opname, Op, true) \
  instantiate_scatter_op_0(tname, T, opname, Op, false) \
  instantiate_scatter_op_1(tname, T, int32, int32_t, opname, Op, true, 1) \
  instantiate_scatter_op_1(tname, T, int32, int32_t, opname, Op, false, 1) \
  instantiate_scatter_op_1(tname, T, int32, int32_t, opname, Op, true, 4) \
  instantiate_scatter_op_1(tname, T, int32, int32_t, opname, Op, false, 4) \
  instantiate_scatter_op_1(tname, T, uint32, uint32_t, opname, Op, true, 1) \
  instantiate_scatter_op_1(tname, T, uint32, uint32_t, opname, Op, false, 1) \
  instantiate_scatter_op_1(tname, T, uint32, uint32_t, opname, Op, true, 4) \
  instantiate_scatter_op_1(tname, T, uint32, uint32_t, opname, Op, false, 4) \
  instantiate_scatter_op_1(tname, T, int64, int64_t, opname, Op, true, 1) \
  instantiate_scatter_op_1(tname, T, int64, int64_t, opname, Op, false, 1) \
  instantiate_scatter_op_1(tname, T, int64, int64_t, opname, Op, true, 4) \
  instantiate_scatter_op_1(tname, T, int64, int64_t, opname, Op, false, 4) \
  instantiate_scatter_op_2(tname, T, int32, int32_t, opname, Op, true) \
  instantiate_scatter_op_2(tname, T, int32, int32_t, opname, Op, false) \
  instantiate_scatter_op_2(tname, T, uint32, uint32_t, opname, Op, true) \
  instantiate_scatter_op_2(tname, T, uint32, uint32_t, opname, Op, false) \
  instantiate_scatter_op_2(tname, T, int64, int64_t, opname, Op, true) \
  instantiate_scatter_op_2(tname, T, int64, int64_t, opname, Op, false)

#define instantiate_scatter_reduce_type(tname, T) \
  instantiate_scatter_op_for_type(tname, T, sum, Sum) \
  instantiate_scatter_op_for_type(tname, T, prod, Prod) \
  instantiate_scatter_op_for_type(tname, T, max, Max) \
  instantiate_scatter_op_for_type(tname, T, min, Min)

instantiate_scatter_reduce_type(bool_, bool)
instantiate_scatter_reduce_type(uint8, uint8_t)
instantiate_scatter_reduce_type(uint16, uint16_t)
instantiate_scatter_reduce_type(uint32, uint32_t)
instantiate_scatter_reduce_type(int8, int8_t)
instantiate_scatter_reduce_type(int16, int16_t)
instantiate_scatter_reduce_type(int32, int32_t)
instantiate_scatter_reduce_type(float16, half)
instantiate_scatter_reduce_type(float32, float)
instantiate_scatter_reduce_type(bfloat16, bfloat16_t)
instantiate_scatter_op_for_type(complex64, complex64_t, sum, Sum)

// `slice_update_op_kernel` (jit/indexing.h:78) for the float sums and products; the rest compiles at run time.
#define instantiate_slice_update_op(tname, T, opname, Op, oc, updc, upds, nw, nd) \
  template [[host_name("slice_update_" #opname "_" #tname "int_oc_" #oc "_updc_" #updc "_upds_" #upds "_nw" #nw "_nd" #nd)]] \
  [[kernel]] decltype(slice_update_op_impl<T, int, Op<T>, oc, updc, upds, nw, nd>) \
  slice_update_op_impl<T, int, Op<T>, oc, updc, upds, nw, nd>;

#define instantiate_slice_update_nd(tname, T, opname, Op, nw, nd) \
  instantiate_slice_update_op(tname, T, opname, Op, false, true, false, nw, nd) \
  instantiate_slice_update_op(tname, T, opname, Op, false, false, true, nw, nd) \
  instantiate_slice_update_op(tname, T, opname, Op, false, false, false, nw, nd)

#define instantiate_slice_update_nw(tname, T, opname, Op, nw) \
  instantiate_slice_update_op(tname, T, opname, Op, true, true, false, nw, 1) \
  instantiate_slice_update_op(tname, T, opname, Op, true, false, true, nw, 1) \
  instantiate_slice_update_nd(tname, T, opname, Op, nw, 0) \
  instantiate_slice_update_nd(tname, T, opname, Op, nw, 1) \
  instantiate_slice_update_nd(tname, T, opname, Op, nw, 2) \
  instantiate_slice_update_nd(tname, T, opname, Op, nw, 3)

#define instantiate_slice_update_type(tname, T) \
  instantiate_slice_update_nw(tname, T, sum, Sum, 1) \
  instantiate_slice_update_nw(tname, T, sum, Sum, 2) \
  instantiate_slice_update_nw(tname, T, sum, Sum, 4) \
  instantiate_slice_update_nw(tname, T, prod, Prod, 1) \
  instantiate_slice_update_nw(tname, T, prod, Prod, 2) \
  instantiate_slice_update_nw(tname, T, prod, Prod, 4)

instantiate_slice_update_type(float16, half)
instantiate_slice_update_type(float32, float)
instantiate_slice_update_type(bfloat16, bfloat16_t)
// clang-format on
