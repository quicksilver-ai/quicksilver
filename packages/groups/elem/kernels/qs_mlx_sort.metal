// Copyright © 2023-2024 Apple Inc.
// Wrapper for MLX v0.33.0 Sort Metal kernels (c/nc{arg}_block_sort_*,
// {sort,partition,merge}_mbsort_* across all 12 dtypes; MIT).
// Kernel bodies come verbatim from packages/mlx_stock_metal/.

#include "mlx/backend/metal/kernels/sort.metal"
