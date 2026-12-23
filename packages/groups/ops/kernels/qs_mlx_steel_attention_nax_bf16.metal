// Copyright © 2024-26 Apple Inc.
// Instantiation wrapper for MLX v0.33.0 bfloat16 NAX steel attention (`attention_nax` for
// BD in {64, 96, 128} and `attention_nax_dsplit` for BD = 256) with bool, bfloat16, and float
// array mask support (MIT). Kernel bodies come verbatim from packages/mlx_stock_metal/.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/attn/kernels/steel_attention_nax.h"

#define instantiate_steel_attn_nax(bd, mname, mtype)                                    \
  instantiate_kernel(                                                                   \
      "steel_attention_nax_bfloat16_bq64_bk32_bd" #bd "_wm4_wn1_mask" #mname,           \
      attention_nax,                                                                    \
      bfloat16_t,                                                                       \
      64,                                                                               \
      32,                                                                               \
      bd,                                                                               \
      bd,                                                                               \
      4,                                                                                \
      1,                                                                                \
      mtype,                                                                            \
      float)

#define instantiate_steel_attn_nax_dsplit(bd, wn, mname, mtype)                         \
  instantiate_kernel(                                                                   \
      "steel_attention_dsplit_bfloat16_bq64_bk32_bd" #bd "_wm4_wn" #wn "_mask" #mname,  \
      attention_nax_dsplit,                                                             \
      bfloat16_t,                                                                       \
      64,                                                                               \
      32,                                                                               \
      bd,                                                                               \
      4,                                                                                \
      wn,                                                                               \
      mtype,                                                                            \
      float)

#define instantiate_steel_attn_nax_masks(bd)       \
  instantiate_steel_attn_nax(bd, bool, bool)       \
  instantiate_steel_attn_nax(bd, bfloat16, bfloat16_t) \
  instantiate_steel_attn_nax(bd, float, float)

instantiate_steel_attn_nax_masks(64)
instantiate_steel_attn_nax_masks(96)
instantiate_steel_attn_nax_masks(128)

instantiate_steel_attn_nax_dsplit(256, 2, bool, bool)
instantiate_steel_attn_nax_dsplit(256, 2, bfloat16, bfloat16_t)
instantiate_steel_attn_nax_dsplit(256, 2, float, float) // clang-format on
