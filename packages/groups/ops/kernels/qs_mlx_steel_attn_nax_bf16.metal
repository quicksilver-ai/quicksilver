// Copyright © 2025 Apple Inc.
// Instantiation wrappers for MLX v0.33.0 bfloat16 NAX steel attention (MIT).
// Kernel body comes verbatim from packages/mlx_stock_metal/.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/attn/kernels/steel_attention_nax.h"

instantiate_kernel(
    "steel_attention_bfloat16_bq64_bk32_bd64_bv64_wm4_wn1_maskbfloat16",
    attention_nax,
    bfloat16_t,
    64,
    32,
    64,
    64,
    4,
    1,
    bfloat16_t,
    float)

instantiate_kernel(
    "steel_attention_bfloat16_bq64_bk32_bd128_bv128_wm4_wn1_maskbfloat16",
    attention_nax,
    bfloat16_t,
    64,
    32,
    128,
    128,
    4,
    1,
    bfloat16_t,
    float)

instantiate_kernel(
    "steel_attention_dsplit_bfloat16_bq64_bk32_bd256_bv256_wm4_wn2_maskbfloat16",
    attention_nax_dsplit,
    bfloat16_t,
    64,
    32,
    256,
    4,
    2,
    bfloat16_t,
    float) // clang-format on
