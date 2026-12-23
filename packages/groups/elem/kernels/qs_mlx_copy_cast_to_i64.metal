// Copyright © 2024 Apple Inc.
// Instantiation wrappers from MLX v0.33.0 kernels/copy.metal (MIT) for cross-dtype casts
// into uint64 and int64 (WorkPerThread == 1, so base templates only).
// Kernel bodies come verbatim from packages/mlx_stock_metal/.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/copy.h"

#define instantiate_copy_base(tname, itype, otype)                    \
  instantiate_kernel("s_copy" #tname, copy_s, itype, otype, 1)        \
  instantiate_kernel("v_copy" #tname, copy_v, itype, otype, 1)        \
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

#define instantiate_to_u64(itname, itype) instantiate_copy_base(itname ##uint64, itype, uint64_t)
#define instantiate_to_i64(itname, itype) instantiate_copy_base(itname ##int64, itype, int64_t)

instantiate_to_u64(bool_, bool)
instantiate_to_u64(uint8, uint8_t)
instantiate_to_u64(uint16, uint16_t)
instantiate_to_u64(uint32, uint32_t)
instantiate_to_u64(int8, int8_t)
instantiate_to_u64(int16, int16_t)
instantiate_to_u64(int32, int32_t)
instantiate_to_u64(int64, int64_t)
instantiate_to_u64(float16, half)
instantiate_to_u64(float32, float)
instantiate_to_u64(bfloat16, bfloat16_t)

instantiate_to_i64(bool_, bool)
instantiate_to_i64(uint8, uint8_t)
instantiate_to_i64(uint16, uint16_t)
instantiate_to_i64(uint32, uint32_t)
instantiate_to_i64(uint64, uint64_t)
instantiate_to_i64(int8, int8_t)
instantiate_to_i64(int16, int16_t)
instantiate_to_i64(int32, int32_t)
instantiate_to_i64(float16, half)
instantiate_to_i64(float32, float)
instantiate_to_i64(bfloat16, bfloat16_t) // clang-format on
