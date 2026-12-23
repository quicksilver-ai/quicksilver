// Copyright © 2024 Apple Inc.
// Instantiation wrappers from MLX v0.33.0 kernels/copy.metal (MIT) for cross-dtype casts
// into bool, uint8, and int8.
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

#define instantiate_to_bool(itname, itype) instantiate_copy_all(itname ##bool_, itype, bool)
#define instantiate_to_u8(itname, itype) instantiate_copy_all(itname ##uint8, itype, uint8_t)
#define instantiate_to_i8(itname, itype) instantiate_copy_all(itname ##int8, itype, int8_t)

instantiate_to_bool(uint8, uint8_t)
instantiate_to_bool(uint16, uint16_t)
instantiate_to_bool(uint32, uint32_t)
instantiate_to_bool(uint64, uint64_t)
instantiate_to_bool(int8, int8_t)
instantiate_to_bool(int16, int16_t)
instantiate_to_bool(int32, int32_t)
instantiate_to_bool(int64, int64_t)
instantiate_to_bool(float16, half)
instantiate_to_bool(float32, float)
instantiate_to_bool(bfloat16, bfloat16_t)

instantiate_to_u8(bool_, bool)
instantiate_to_u8(uint16, uint16_t)
instantiate_to_u8(uint32, uint32_t)
instantiate_to_u8(uint64, uint64_t)
instantiate_to_u8(int8, int8_t)
instantiate_to_u8(int16, int16_t)
instantiate_to_u8(int32, int32_t)
instantiate_to_u8(int64, int64_t)
instantiate_to_u8(float16, half)
instantiate_to_u8(float32, float)
instantiate_to_u8(bfloat16, bfloat16_t)

instantiate_to_i8(bool_, bool)
instantiate_to_i8(uint8, uint8_t)
instantiate_to_i8(uint16, uint16_t)
instantiate_to_i8(uint32, uint32_t)
instantiate_to_i8(uint64, uint64_t)
instantiate_to_i8(int16, int16_t)
instantiate_to_i8(int32, int32_t)
instantiate_to_i8(int64, int64_t)
instantiate_to_i8(float16, half)
instantiate_to_i8(float32, float)
instantiate_to_i8(bfloat16, bfloat16_t) // clang-format on
