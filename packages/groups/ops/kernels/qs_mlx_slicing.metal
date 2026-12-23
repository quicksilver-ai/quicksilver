// Copyright © 2024 Apple Inc.
// MLX v0.33.0 `compute_dynamic_offset` (`mlx/backend/metal/slicing.cpp:67-86`, MIT).
// MLX generates one kernel per integer index dtype at run time; all 8 integer
// dtypes accepted by `normalize_dynamic_slice_inputs` (`mlx/ops.cpp:787`) are
// instantiated here and precompiled with the library (#1369).

#include "mlx/backend/metal/kernels/utils.h"

template <typename T>
[[kernel]] void compute_dynamic_offset(
    constant const T* indices [[buffer(0)]],
    device int64_t& offset [[buffer(1)]],
    constant const int64_t* strides [[buffer(2)]],
    constant const int* axes [[buffer(3)]],
    constant const int& n_axes [[buffer(4)]],
    uint index [[thread_position_in_grid]]) {
  int64_t acc = 0;
  for (int i = 0; i < n_axes; ++i) {
    acc += indices[i] * strides[axes[i]];
  }
  offset = acc;
}

// clang-format off
#define instantiate_compute_dynamic_offset(tname, type) \
  instantiate_kernel("compute_dynamic_offset_" #tname, compute_dynamic_offset, type)

instantiate_compute_dynamic_offset(uint8, uint8_t)
instantiate_compute_dynamic_offset(uint16, uint16_t)
instantiate_compute_dynamic_offset(uint32, uint32_t)
instantiate_compute_dynamic_offset(uint64, uint64_t)
instantiate_compute_dynamic_offset(int8, int8_t)
instantiate_compute_dynamic_offset(int16, int16_t)
instantiate_compute_dynamic_offset(int32, int32_t)
instantiate_compute_dynamic_offset(int64, int64_t)
// clang-format on
