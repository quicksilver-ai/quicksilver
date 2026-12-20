// TypeToDtype<T>: the Dtype of each C++ element type (glue for MLX's dtype.h; see
// src/dtype_bridge.cpp). In its own file so no header instantiates it first.
#include "mlx/dtype.h"

namespace mlx::core {

#define MLX_BRIDGE_TYPE_TO_DTYPE(T, D) \
  template <>                          \
  MLX_API TypeToDtype<T>::operator Dtype() { return D; }
MLX_BRIDGE_TYPE_TO_DTYPE(bool, bool_)
MLX_BRIDGE_TYPE_TO_DTYPE(uint8_t, uint8)
MLX_BRIDGE_TYPE_TO_DTYPE(uint16_t, uint16)
MLX_BRIDGE_TYPE_TO_DTYPE(uint32_t, uint32)
MLX_BRIDGE_TYPE_TO_DTYPE(uint64_t, uint64)
MLX_BRIDGE_TYPE_TO_DTYPE(int8_t, int8)
MLX_BRIDGE_TYPE_TO_DTYPE(int16_t, int16)
MLX_BRIDGE_TYPE_TO_DTYPE(int32_t, int32)
MLX_BRIDGE_TYPE_TO_DTYPE(int64_t, int64)
MLX_BRIDGE_TYPE_TO_DTYPE(float16_t, float16)
MLX_BRIDGE_TYPE_TO_DTYPE(float, float32)
MLX_BRIDGE_TYPE_TO_DTYPE(double, float64)
MLX_BRIDGE_TYPE_TO_DTYPE(bfloat16_t, bfloat16)
MLX_BRIDGE_TYPE_TO_DTYPE(complex64_t, complex64)
#undef MLX_BRIDGE_TYPE_TO_DTYPE

} // namespace mlx::core
