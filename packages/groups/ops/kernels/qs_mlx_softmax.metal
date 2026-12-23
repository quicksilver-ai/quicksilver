// Copyright © 2023-2024 Apple Inc.
// Wrapper for MLX v0.33.0 Softmax Metal kernels (block_softmax_*, looped_softmax_*,
// block_softmax_precise_*, looped_softmax_precise_*; MIT).
// Kernel bodies come verbatim from packages/mlx_stock_metal/.

#include "mlx/backend/metal/kernels/softmax.metal"
