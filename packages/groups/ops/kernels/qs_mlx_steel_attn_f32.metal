// Copyright © 2024-26 Apple Inc.
// Instantiation wrappers for MLX v0.33.0 non-NAX float32 steel attention kernels
// (attention + attention_split; MIT). Kernel bodies come verbatim from packages/mlx_stock_metal/.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/attn/kernels/steel_attention.h"

#define instantiate_attn_f32(bq, bk, bd, wm, wn)                               \
  instantiate_kernel(                                                          \
      "steel_attention_float32_bq" #bq "_bk" #bk "_bd" #bd "_bv" #bd           \
      "_wm" #wm "_wn" #wn "_maskfloat32",                                      \
      attention, float, bq, bk, bd, bd, wm, wn, float, float)                  \
  instantiate_kernel(                                                          \
      "steel_attention_float32_bq" #bq "_bk" #bk "_bd" #bd "_bv" #bd           \
      "_wm" #wm "_wn" #wn "_maskbool_",                                        \
      attention, float, bq, bk, bd, bd, wm, wn, bool, float)

instantiate_attn_f32(32, 32, 64, 4, 1)
instantiate_attn_f32(32, 32, 72, 4, 1)
instantiate_attn_f32(32, 32, 80, 4, 1)
instantiate_attn_f32(32, 32, 96, 4, 1)
instantiate_attn_f32(32, 16, 128, 4, 1)
instantiate_attn_f32(32, 16, 192, 4, 1)
instantiate_attn_f32(32, 16, 256, 4, 2)

#define instantiate_attn_split_f32(bq, bk, bd, wm, wn)                         \
  instantiate_kernel(                                                          \
      "steel_attention_split_float32_bq" #bq "_bk" #bk "_bd" #bd               \
      "_wm" #wm "_wn" #wn,                                                     \
      attention_split, float, bq, bk, bd, wm, wn, float)

instantiate_attn_split_f32(32, 32, 64, 4, 1)
instantiate_attn_split_f32(32, 32, 72, 4, 1)
instantiate_attn_split_f32(32, 32, 80, 4, 1)
instantiate_attn_split_f32(32, 32, 96, 4, 1)
instantiate_attn_split_f32(32, 32, 128, 4, 2)
instantiate_attn_split_f32(32, 32, 192, 4, 2)
instantiate_attn_split_f32(32, 16, 256, 4, 2) // clang-format on
