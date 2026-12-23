// Copyright © 2024-26 Apple Inc.
// Instantiation wrappers for MLX v0.33.0 non-NAX float16 steel attention kernels
// (attention + attention_split; MIT). Kernel bodies come verbatim from packages/mlx_stock_metal/.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/attn/kernels/steel_attention.h"

#define instantiate_attn_f16(bq, bk, bd, wm, wn)                               \
  instantiate_kernel(                                                          \
      "steel_attention_float16_bq" #bq "_bk" #bk "_bd" #bd "_bv" #bd           \
      "_wm" #wm "_wn" #wn "_maskfloat16",                                      \
      attention, half, bq, bk, bd, bd, wm, wn, half, float)                    \
  instantiate_kernel(                                                          \
      "steel_attention_float16_bq" #bq "_bk" #bk "_bd" #bd "_bv" #bd           \
      "_wm" #wm "_wn" #wn "_maskbool_",                                        \
      attention, half, bq, bk, bd, bd, wm, wn, bool, float)

instantiate_attn_f16(32, 32, 64, 4, 1)
instantiate_attn_f16(32, 32, 72, 4, 1)
instantiate_attn_f16(32, 32, 80, 4, 1)
instantiate_attn_f16(32, 32, 96, 4, 1)
instantiate_attn_f16(32, 16, 128, 4, 1)
instantiate_attn_f16(32, 16, 192, 4, 1)
instantiate_attn_f16(32, 16, 256, 4, 2)
instantiate_attn_f16(32, 32, 256, 4, 2)

#define instantiate_attn_split_f16(bq, bk, bd, wm, wn)                         \
  instantiate_kernel(                                                          \
      "steel_attention_split_float16_bq" #bq "_bk" #bk "_bd" #bd               \
      "_wm" #wm "_wn" #wn,                                                     \
      attention_split, half, bq, bk, bd, wm, wn, float)

instantiate_attn_split_f16(32, 32, 64, 4, 1)
instantiate_attn_split_f16(32, 32, 72, 4, 1)
instantiate_attn_split_f16(32, 32, 80, 4, 1)
instantiate_attn_split_f16(32, 32, 96, 4, 1)
instantiate_attn_split_f16(32, 32, 128, 4, 2)
instantiate_attn_split_f16(32, 32, 192, 4, 2)
instantiate_attn_split_f16(32, 16, 256, 4, 2)
instantiate_attn_split_f16(32, 32, 256, 4, 2)
instantiate_attn_split_f16(48, 32, 256, 6, 1) // clang-format on
