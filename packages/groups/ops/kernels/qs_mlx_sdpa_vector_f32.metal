// Copyright © 2024 Apple Inc.
// Instantiation wrappers for MLX v0.33.0 float32 vector SDPA kernels
// (sdpa_vector, sdpa_vector_2pass_1, sdpa_vector_2pass_1_gqa, sdpa_vector_2pass_2,
// sdpa_split_reduce; MIT). Kernel bodies come verbatim from packages/mlx_stock_metal/.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/sdpa_vector.h"

#define instantiate_sdpa_vector_f32(D)                             \
  instantiate_kernel(                                              \
      "sdpa_vector_float_" #D "_" #D,                              \
      sdpa_vector,                                                 \
      float,                                                       \
      D,                                                           \
      D)                                                           \
  instantiate_kernel(                                              \
      "sdpa_vector_2pass_1_float_" #D "_" #D,                      \
      sdpa_vector_2pass_1,                                         \
      float,                                                       \
      D,                                                           \
      D)                                                           \
  instantiate_kernel(                                              \
      "sdpa_vector_2pass_2_float_" #D,                             \
      sdpa_vector_2pass_2,                                         \
      float,                                                       \
      D)

instantiate_sdpa_vector_f32(64)
instantiate_sdpa_vector_f32(96)
instantiate_sdpa_vector_f32(128)
instantiate_sdpa_vector_f32(192)
instantiate_sdpa_vector_f32(256)

instantiate_kernel(
    "sdpa_vector_2pass_1_float_192_192_tk1",
    sdpa_vector_2pass_1,
    float,
    192,
    192,
    1)
instantiate_kernel(
    "sdpa_vector_2pass_1_float_256_256_tk1",
    sdpa_vector_2pass_1,
    float,
    256,
    256,
    1)

instantiate_kernel(
    "sdpa_vector_2pass_1_gqa_8_float_64_64",
    sdpa_vector_2pass_1_gqa,
    float,
    64,
    64,
    8,
    8)
instantiate_kernel(
    "sdpa_vector_2pass_1_gqa_8_float_128_128",
    sdpa_vector_2pass_1_gqa,
    float,
    128,
    128,
    8,
    4)
instantiate_kernel(
    "sdpa_vector_2pass_1_gqa_12_float_128_128",
    sdpa_vector_2pass_1_gqa,
    float,
    128,
    128,
    12,
    4)
instantiate_kernel(
    "sdpa_vector_2pass_1_gqa_16_float_128_128",
    sdpa_vector_2pass_1_gqa,
    float,
    128,
    128,
    16,
    2)

#define instantiate_sdpa_split_reduce_f32(D)                       \
  instantiate_kernel(                                              \
      "sdpa_split_reduce_float_" #D,                               \
      sdpa_split_reduce,                                           \
      float,                                                       \
      D)

instantiate_sdpa_split_reduce_f32(64)
instantiate_sdpa_split_reduce_f32(72)
instantiate_sdpa_split_reduce_f32(80)
instantiate_sdpa_split_reduce_f32(96)
instantiate_sdpa_split_reduce_f32(128)
instantiate_sdpa_split_reduce_f32(192)
instantiate_sdpa_split_reduce_f32(256) // clang-format on
