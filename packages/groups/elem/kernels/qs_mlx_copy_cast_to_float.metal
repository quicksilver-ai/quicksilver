// Copyright © 2024 Apple Inc.
// Instantiation wrappers from MLX v0.33.0 kernels/copy.metal (MIT) for cross-dtype casts
// into float16 and float32.
// Kernel bodies come verbatim from packages/mlx_stock_metal/.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/copy.h"

#define instantiate_copy_all(tname, itype, otype)                     \
  instantiate_kernel("s_copy" #tname, copy_s, itype, otype, 1)        \
  instantiate_kernel("v_copy" #tname, copy_v, itype, otype, 1)        \
  instantiate_kernel("sn_copy" #tname, copy_s, itype, otype)          \
  instantiate_kernel("vn_copy" #tname, copy_v, itype, otype)          \
  instantiate_kernel("s2_copy" #tname, copy_s2, itype, otype)         \
  instantiate_kernel("v2_copy" #tname, copy_v2, itype, otype)         \
  instantiate_kernel("g1_copy" #tname, copy_g_nd1, itype, otype, int) \
  instantiate_kernel("g2_copy" #tname, copy_g_nd2, itype, otype, int) \
  instantiate_kernel("g3_copy" #tname, copy_g_nd3, itype, otype, int) \
  instantiate_kernel("gn2_copy" #tname, copy_g, itype, otype, 2, int) \
  instantiate_kernel("g1large_copy" #tname, copy_g_nd1, itype, otype) \
  instantiate_kernel("g2large_copy" #tname, copy_g_nd2, itype, otype) \
  instantiate_kernel("g3large_copy" #tname, copy_g_nd3, itype, otype) \
  instantiate_kernel("gn4large_copy" #tname, copy_g, itype, otype, 4)

#define instantiate_to_f16(itname, itype) instantiate_copy_all(itname ##float16, itype, half)
#define instantiate_to_f32(itname, itype) instantiate_copy_all(itname ##float32, itype, float)

instantiate_to_f16(bool_, bool)
instantiate_to_f16(uint8, uint8_t)
instantiate_to_f16(uint16, uint16_t)
instantiate_to_f16(uint32, uint32_t)
instantiate_to_f16(uint64, uint64_t)
instantiate_to_f16(int8, int8_t)
instantiate_to_f16(int16, int16_t)
instantiate_to_f16(int32, int32_t)
instantiate_to_f16(int64, int64_t)
instantiate_to_f16(float32, float)
instantiate_to_f16(bfloat16, bfloat16_t)

instantiate_to_f32(bool_, bool)
instantiate_to_f32(uint8, uint8_t)
instantiate_to_f32(uint16, uint16_t)
instantiate_to_f32(uint32, uint32_t)
instantiate_to_f32(uint64, uint64_t)
instantiate_to_f32(int8, int8_t)
instantiate_to_f32(int16, int16_t)
instantiate_to_f32(int32, int32_t)
instantiate_to_f32(int64, int64_t)
instantiate_to_f32(float16, half)
instantiate_to_f32(bfloat16, bfloat16_t) // clang-format on
