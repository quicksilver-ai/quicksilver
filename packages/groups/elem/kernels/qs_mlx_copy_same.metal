// Copyright © 2024 Apple Inc.
// Instantiation wrappers from MLX v0.33.0 kernels/copy.metal (MIT) for same-dtype copies,
// fills, strided copies, slice updates, concats, and dynamic copies.
// Kernel bodies come verbatim from packages/mlx_stock_metal/.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/copy.h"

#define instantiate_copy_work_per_thread(tname, itype, otype)         \
  instantiate_kernel("sn_copy" #tname, copy_s, itype, otype)          \
  instantiate_kernel("vn_copy" #tname, copy_v, itype, otype)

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

#define instantiate_copy_same_gg(tname, type)                                         \
  instantiate_kernel("gg1_copy" #tname, copy_gg_nd1, type, type, int)                 \
  instantiate_kernel("gg2_copy" #tname, copy_gg_nd2, type, type, int)                 \
  instantiate_kernel("gg3_copy" #tname, copy_gg_nd3, type, type, int)                 \
  instantiate_kernel("ggn2_copy" #tname, copy_gg, type, type, 2, int)                 \
  instantiate_kernel("gg1large_copy" #tname, copy_gg_nd1, type, type)                 \
  instantiate_kernel("gg2large_copy" #tname, copy_gg_nd2, type, type)                 \
  instantiate_kernel("gg3large_copy" #tname, copy_gg_nd3, type, type)                 \
  instantiate_kernel("ggn4large_copy" #tname, copy_gg, type, type, 4)                 \
  instantiate_kernel("gg1_dynamic_copy" #tname, copy_gg_dynamic_nd1, type, type, int) \
  instantiate_kernel("gg2_dynamic_copy" #tname, copy_gg_dynamic_nd2, type, type, int) \
  instantiate_kernel("gg3_dynamic_copy" #tname, copy_gg_dynamic_nd3, type, type, int) \
  instantiate_kernel("ggn2_dynamic_copy" #tname, copy_gg_dynamic, type, type, 2, int) \
  instantiate_kernel("gg1large_dynamic_copy" #tname, copy_gg_dynamic_nd1, type, type) \
  instantiate_kernel("gg2large_dynamic_copy" #tname, copy_gg_dynamic_nd2, type, type) \
  instantiate_kernel("gg3large_dynamic_copy" #tname, copy_gg_dynamic_nd3, type, type) \
  instantiate_kernel("ggn4large_dynamic_copy" #tname, copy_gg_dynamic, type, type, 4)

#define instantiate_copy_same_all(tname, type) \
  instantiate_copy_base(tname ##tname, type, type) \
  instantiate_copy_work_per_thread(tname ##tname, type, type) \
  instantiate_copy_same_gg(tname ##tname, type)

#define instantiate_copy_same_base(tname, type) \
  instantiate_copy_base(tname ##tname, type, type) \
  instantiate_copy_same_gg(tname ##tname, type)

instantiate_copy_same_all(bool_, bool)
instantiate_copy_same_all(uint8, uint8_t)
instantiate_copy_same_all(uint16, uint16_t)
instantiate_copy_same_all(uint32, uint32_t)
instantiate_copy_same_base(uint64, uint64_t)
instantiate_copy_same_all(int8, int8_t)
instantiate_copy_same_all(int16, int16_t)
instantiate_copy_same_all(int32, int32_t)
instantiate_copy_same_base(int64, int64_t)
instantiate_copy_same_all(float16, half)
instantiate_copy_same_all(float32, float)
instantiate_copy_same_all(bfloat16, bfloat16_t) // clang-format on
