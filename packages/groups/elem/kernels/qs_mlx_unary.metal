// Copyright © 2024 Apple Inc.
// Instantiation wrappers for MLX v0.33.0 unary kernels (unary_v, unary_v2, unary_g; MIT).
// Kernel bodies come verbatim from packages/mlx_stock_metal/.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/unary_ops.h"
#include "mlx/backend/metal/kernels/unary.h"

#define instantiate_unary_op_type(opname, op, tname, type)                             \
  instantiate_kernel("v_" #opname "_" #tname, unary_v, type, type, op)                 \
  instantiate_kernel("v2_" #opname "_" #tname, unary_v2, type, type, op)               \
  instantiate_kernel("g_" #opname "_" #tname, unary_g, type, type, op, 1, int32_t)     \
  instantiate_kernel("gn_" #opname "_" #tname, unary_g, type, type, op, 1, int64_t)

#define instantiate_unary_float(opname, op)                   \
  instantiate_unary_op_type(opname, op, bfloat16, bfloat16_t) \
  instantiate_unary_op_type(opname, op, float16, float16_t)   \
  instantiate_unary_op_type(opname, op, float32, float)

#define instantiate_unary_int(opname, op)               \
  instantiate_unary_op_type(opname, op, uint8, uint8_t) \
  instantiate_unary_op_type(opname, op, int8, int8_t)   \
  instantiate_unary_op_type(opname, op, uint16, uint16_t) \
  instantiate_unary_op_type(opname, op, int16, int16_t) \
  instantiate_unary_op_type(opname, op, uint32, uint32_t) \
  instantiate_unary_op_type(opname, op, int32, int32_t) \
  instantiate_unary_op_type(opname, op, uint64, uint64_t) \
  instantiate_unary_op_type(opname, op, int64, int64_t)

instantiate_unary_float(Exp, Exp)
instantiate_unary_float(Log, Log)
instantiate_unary_float(Log1p, Log1p)
instantiate_unary_float(Tanh, Tanh)
instantiate_unary_float(Abs, Abs)
instantiate_unary_float(Sqrt, Sqrt)
instantiate_unary_float(Rsqrt, Rsqrt)
instantiate_unary_float(Sign, Sign)
instantiate_unary_float(Negative, Negative)
instantiate_unary_float(Cos, Cos)
instantiate_unary_float(Sin, Sin)
instantiate_unary_float(Square, Square)
instantiate_unary_float(Floor, Floor)
instantiate_unary_float(Ceil, Ceil)
instantiate_unary_float(Round, Round)
instantiate_unary_float(Log2, Log2)
instantiate_unary_float(Sigmoid, Sigmoid)
instantiate_unary_float(Erf, Erf)
instantiate_unary_float(Expm1, Expm1)
instantiate_unary_float(ErfInv, ErfInv)

instantiate_unary_int(Abs, Abs)
instantiate_unary_int(Sign, Sign)
instantiate_unary_int(Negative, Negative)
instantiate_unary_int(Square, Square)
instantiate_unary_int(BitwiseInvert, BitwiseInvert)
instantiate_unary_op_type(LogicalNot, LogicalNot, bool, bool) // clang-format on
