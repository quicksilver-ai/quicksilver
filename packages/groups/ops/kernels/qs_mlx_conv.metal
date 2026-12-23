// Copyright © 2023-2024 Apple Inc.
// Wrapper for MLX v0.33.0 Convolution Metal kernels (depthwise_conv_1d_*, depthwise_conv_2d_*,
// naive_unfold_nd_*, naive_unfold_transpose_nd_*, winograd_conv_2d_*; MIT).
// Kernel bodies come verbatim from packages/mlx_stock_metal/.

#include "mlx/backend/metal/kernels/conv.metal"
