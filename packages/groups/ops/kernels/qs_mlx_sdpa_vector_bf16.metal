// Copyright © 2024 Apple Inc.
// Instantiation wrappers for MLX v0.33.0 bfloat16 vector SDPA kernels
// (sdpa_vector, sdpa_vector_2pass_1, sdpa_vector_2pass_1_gqa, sdpa_vector_2pass_2; MIT).
// Kernel bodies come verbatim from packages/mlx_stock_metal/.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/sdpa_vector.h"

#define instantiate_sdpa_vector_bf16(D)                           \
  instantiate_kernel(                                             \
      "sdpa_vector_bfloat16_t_" #D "_" #D,                        \
      sdpa_vector,                                                \
      bfloat16_t,                                                 \
      D,                                                          \
      D)                                                          \
  instantiate_kernel(                                             \
      "sdpa_vector_2pass_1_bfloat16_t_" #D "_" #D,                \
      sdpa_vector_2pass_1,                                        \
      bfloat16_t,                                                 \
      D,                                                          \
      D)                                                          \
  instantiate_kernel(                                             \
      "sdpa_vector_2pass_2_bfloat16_t_" #D,                       \
      sdpa_vector_2pass_2,                                        \
      bfloat16_t,                                                 \
      D)

instantiate_sdpa_vector_bf16(64)
instantiate_sdpa_vector_bf16(96)
instantiate_sdpa_vector_bf16(128)
instantiate_sdpa_vector_bf16(256)

// TK=1 register-budget fallback for D=256 when maxTotalThreadsPerThreadgroup < 32 * gqa * SQ.
instantiate_kernel(
    "sdpa_vector_2pass_1_bfloat16_t_256_256_tk1",
    sdpa_vector_2pass_1,
    bfloat16_t,
    256,
    256,
    1)

// Duplication-free high-GQA single-token unmasked 2-pass pass 1 (SK >= 8192).
instantiate_kernel(
    "sdpa_vector_2pass_1_gqa_8_bfloat16_t_64_64",
    sdpa_vector_2pass_1_gqa,
    bfloat16_t,
    64,
    64,
    8,
    8)
instantiate_kernel(
    "sdpa_vector_2pass_1_gqa_8_bfloat16_t_128_128",
    sdpa_vector_2pass_1_gqa,
    bfloat16_t,
    128,
    128,
    8,
    4)
instantiate_kernel(
    "sdpa_vector_2pass_1_gqa_12_bfloat16_t_128_128",
    sdpa_vector_2pass_1_gqa,
    bfloat16_t,
    128,
    128,
    12,
    4)
instantiate_kernel(
    "sdpa_vector_2pass_1_gqa_16_bfloat16_t_128_128",
    sdpa_vector_2pass_1_gqa,
    bfloat16_t,
    128,
    128,
    16,
    2)

#define instantiate_sdpa_split_reduce_bf16(D)                       \
  instantiate_kernel(                                               \
      "sdpa_split_reduce_bfloat16_t_" #D,                           \
      sdpa_split_reduce,                                            \
      bfloat16_t,                                                   \
      D)

instantiate_sdpa_split_reduce_bf16(64)
instantiate_sdpa_split_reduce_bf16(72)
instantiate_sdpa_split_reduce_bf16(80)
instantiate_sdpa_split_reduce_bf16(96)
instantiate_sdpa_split_reduce_bf16(128)
instantiate_sdpa_split_reduce_bf16(192)
instantiate_sdpa_split_reduce_bf16(256) // clang-format on
