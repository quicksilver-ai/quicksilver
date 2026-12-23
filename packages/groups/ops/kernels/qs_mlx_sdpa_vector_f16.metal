// Copyright © 2024 Apple Inc.
// Instantiation wrappers for MLX v0.33.0 float16 vector SDPA kernels
// (sdpa_vector, sdpa_vector_2pass_1, sdpa_vector_2pass_1_gqa, sdpa_vector_2pass_2,
// sdpa_split_reduce; MIT). Kernel bodies come verbatim from packages/mlx_stock_metal/.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/sdpa_vector.h"

#define instantiate_sdpa_vector_f16(D)                             \
  instantiate_kernel(                                              \
      "sdpa_vector_float16_t_" #D "_" #D,                          \
      sdpa_vector,                                                 \
      half,                                                        \
      D,                                                           \
      D)                                                           \
  instantiate_kernel(                                              \
      "sdpa_vector_2pass_1_float16_t_" #D "_" #D,                  \
      sdpa_vector_2pass_1,                                         \
      half,                                                        \
      D,                                                           \
      D)                                                           \
  instantiate_kernel(                                              \
      "sdpa_vector_2pass_2_float16_t_" #D,                         \
      sdpa_vector_2pass_2,                                         \
      half,                                                        \
      D)

instantiate_sdpa_vector_f16(64)
instantiate_sdpa_vector_f16(96)
instantiate_sdpa_vector_f16(128)
instantiate_sdpa_vector_f16(192)
instantiate_sdpa_vector_f16(256)

instantiate_kernel(
    "sdpa_vector_2pass_1_float16_t_256_256_tk1",
    sdpa_vector_2pass_1,
    half,
    256,
    256,
    1)

instantiate_kernel(
    "sdpa_vector_2pass_1_gqa_8_float16_t_64_64",
    sdpa_vector_2pass_1_gqa,
    half,
    64,
    64,
    8,
    8)
instantiate_kernel(
    "sdpa_vector_2pass_1_gqa_8_float16_t_128_128",
    sdpa_vector_2pass_1_gqa,
    half,
    128,
    128,
    8,
    4)
instantiate_kernel(
    "sdpa_vector_2pass_1_gqa_12_float16_t_128_128",
    sdpa_vector_2pass_1_gqa,
    half,
    128,
    128,
    12,
    4)
instantiate_kernel(
    "sdpa_vector_2pass_1_gqa_16_float16_t_128_128",
    sdpa_vector_2pass_1_gqa,
    half,
    128,
    128,
    16,
    2)

#define instantiate_sdpa_split_reduce_f16(D)                       \
  instantiate_kernel(                                              \
      "sdpa_split_reduce_float16_t_" #D,                           \
      sdpa_split_reduce,                                           \
      half,                                                        \
      D)

instantiate_sdpa_split_reduce_f16(64)
instantiate_sdpa_split_reduce_f16(72)
instantiate_sdpa_split_reduce_f16(80)
instantiate_sdpa_split_reduce_f16(96)
instantiate_sdpa_split_reduce_f16(128)
instantiate_sdpa_split_reduce_f16(192)
instantiate_sdpa_split_reduce_f16(256) // clang-format on
