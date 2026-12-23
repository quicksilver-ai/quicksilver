// Copyright © 2024-26 Apple Inc.
// Instantiation wrappers for MLX v0.33.0 non-NAX bfloat16 steel attention kernels
// (attention + attention_split; MIT). Kernel bodies come verbatim from packages/mlx_stock_metal/.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/attn/kernels/steel_attention.h"

#define instantiate_attn_bf16(bq, bk, bd, wm, wn)                               \
  instantiate_kernel(                                                           \
      "steel_attention_bfloat16_bq" #bq "_bk" #bk "_bd" #bd "_bv" #bd           \
      "_wm" #wm "_wn" #wn "_maskbfloat16",                                      \
      attention, bfloat16_t, bq, bk, bd, bd, wm, wn, bfloat16_t, float)         \
  instantiate_kernel(                                                           \
      "steel_attention_bfloat16_bq" #bq "_bk" #bk "_bd" #bd "_bv" #bd           \
      "_wm" #wm "_wn" #wn "_maskbool_",                                         \
      attention, bfloat16_t, bq, bk, bd, bd, wm, wn, bool, float)

instantiate_attn_bf16(32, 32, 64, 4, 1)
instantiate_attn_bf16(32, 32, 72, 4, 1)
instantiate_attn_bf16(32, 32, 80, 4, 1)
instantiate_attn_bf16(32, 32, 96, 4, 1)
instantiate_attn_bf16(32, 16, 128, 4, 1)
instantiate_attn_bf16(32, 16, 192, 4, 1)
instantiate_attn_bf16(32, 16, 256, 4, 2)
instantiate_attn_bf16(32, 32, 256, 4, 2)

#define instantiate_attn_split_bf16(bq, bk, bd, wm, wn)                         \
  instantiate_kernel(                                                           \
      "steel_attention_split_bfloat16_bq" #bq "_bk" #bk "_bd" #bd               \
      "_wm" #wm "_wn" #wn,                                                      \
      attention_split, bfloat16_t, bq, bk, bd, wm, wn, float)

instantiate_attn_split_bf16(32, 32, 64, 4, 1)
instantiate_attn_split_bf16(32, 32, 72, 4, 1)
instantiate_attn_split_bf16(32, 32, 80, 4, 1)
instantiate_attn_split_bf16(32, 32, 96, 4, 1)
instantiate_attn_split_bf16(32, 32, 128, 4, 2)
instantiate_attn_split_bf16(32, 32, 192, 4, 2)
instantiate_attn_split_bf16(32, 16, 256, 4, 2)
instantiate_attn_split_bf16(32, 32, 256, 4, 2)
instantiate_attn_split_bf16(48, 32, 256, 6, 1)
instantiate_attn_split_bf16(48, 32, 256, 6, 2) // clang-format on
