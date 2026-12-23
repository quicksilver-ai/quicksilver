// Copyright © 2023 Apple Inc.
// Wrapper for MLX v0.33.0 ArgReduce Metal kernels (argmax_*, argmin_* across all 12 dtypes; MIT).
// Kernel bodies come verbatim from packages/mlx_stock_metal/.

#include "mlx/backend/metal/kernels/arg_reduce.metal"
