// Copyright © 2024 Apple Inc.
// Instantiation wrappers from MLX v0.33.0 kernels/copy.metal (MIT) for cross-dtype casts
// into bfloat16 (the only copy unit that converts into bfloat16).
// Kernel bodies come verbatim from packages/mlx_stock_metal/.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/copy.h"

#define instantiate_copy_to_bf16(itname, itype)                                   \
  instantiate_kernel("s_copy" #itname "bfloat16", copy_s, itype, bfloat16_t, 1)   \
  instantiate_kernel("v_copy" #itname "bfloat16", copy_v, itype, bfloat16_t, 1)   \
  instantiate_kernel("sn_copy" #itname "bfloat16", copy_s, itype, bfloat16_t)     \
  instantiate_kernel("vn_copy" #itname "bfloat16", copy_v, itype, bfloat16_t)     \
  instantiate_kernel("s2_copy" #itname "bfloat16", copy_s2, itype, bfloat16_t)    \
  instantiate_kernel("v2_copy" #itname "bfloat16", copy_v2, itype, bfloat16_t)    \
  instantiate_kernel("g1_copy" #itname "bfloat16", copy_g_nd1, itype, bfloat16_t, int) \
  instantiate_kernel("g2_copy" #itname "bfloat16", copy_g_nd2, itype, bfloat16_t, int) \
  instantiate_kernel("g3_copy" #itname "bfloat16", copy_g_nd3, itype, bfloat16_t, int) \
  instantiate_kernel("gn2_copy" #itname "bfloat16", copy_g, itype, bfloat16_t, 2, int) \
  instantiate_kernel("g1large_copy" #itname "bfloat16", copy_g_nd1, itype, bfloat16_t) \
  instantiate_kernel("g2large_copy" #itname "bfloat16", copy_g_nd2, itype, bfloat16_t) \
  instantiate_kernel("g3large_copy" #itname "bfloat16", copy_g_nd3, itype, bfloat16_t) \
  instantiate_kernel("gn4large_copy" #itname "bfloat16", copy_g, itype, bfloat16_t, 4)

instantiate_copy_to_bf16(bool_, bool)
instantiate_copy_to_bf16(uint8, uint8_t)
instantiate_copy_to_bf16(uint16, uint16_t)
instantiate_copy_to_bf16(uint32, uint32_t)
instantiate_copy_to_bf16(uint64, uint64_t)
instantiate_copy_to_bf16(int8, int8_t)
instantiate_copy_to_bf16(int16, int16_t)
instantiate_copy_to_bf16(int32, int32_t)
instantiate_copy_to_bf16(int64, int64_t)
instantiate_copy_to_bf16(float16, half)
instantiate_copy_to_bf16(float32, float) // clang-format on
