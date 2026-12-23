// Copyright © 2024-26 Apple Inc.
// Instantiation wrappers for MLX v0.33.0 Metal 4.0 NAX float32 steel attention kernels
// (attention_nax, attention_nax_dsplit, attention_split_nax; MIT).
// Kernel bodies come verbatim from packages/mlx_stock_metal/.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/attn/kernels/steel_attention_nax.h"

#define instantiate_attn_nax_f32(bd)                                           \
  instantiate_kernel(                                                          \
      "steel_attention_float32_bq64_bk32_bd" #bd "_bv" #bd                     \
      "_wm4_wn1_maskfloat32",                                                  \
      attention_nax, float, 64, 32, bd, bd, 4, 1, float, float)                \
  instantiate_kernel(                                                          \
      "steel_attention_float32_bq64_bk32_bd" #bd "_bv" #bd                     \
      "_wm4_wn1_maskbool_",                                                    \
      attention_nax, float, 64, 32, bd, bd, 4, 1, bool, float)

instantiate_attn_nax_f32(64)
instantiate_attn_nax_f32(96)
instantiate_attn_nax_f32(128)

instantiate_kernel(
    "steel_attention_dsplit_float32_bq64_bk32_bd256_bv256_wm4_wn2_maskfloat32",
    attention_nax_dsplit, float, 64, 32, 256, 4, 2, float, float)
instantiate_kernel(
    "steel_attention_dsplit_float32_bq64_bk32_bd256_bv256_wm4_wn2_maskbool_",
    attention_nax_dsplit, float, 64, 32, 256, 4, 2, bool, float)

instantiate_kernel(
    "steel_attention_split_float32_bk32_bd64_wn1",
    attention_split_nax, float, 32, 64, 1, float)
instantiate_kernel(
    "steel_attention_split_float32_bk32_bd96_wn1",
    attention_split_nax, float, 32, 96, 1, float)
instantiate_kernel(
    "steel_attention_split_float32_bk32_bd128_wn1",
    attention_split_nax, float, 32, 128, 1, float)
instantiate_kernel(
    "steel_attention_split_float32_bk32_bd192_wn1",
    attention_split_nax, float, 32, 192, 1, float)
instantiate_kernel(
    "steel_attention_split_float32_bk32_bd256_wn2",
    attention_split_nax, float, 32, 256, 2, float) // clang-format on
