// Copyright © 2023-2025 Apple Inc.
// From MLX v0.33.0 mlx/backend/metal/kernels/{utils,reduce_utils,indexing/gather_front,indexing/gather,indexing/gather_axis,indexing/scatter_axis,indexing/scatter}.h (MIT, see THIRD-PARTY-MLX.txt). Changes: flattened preamble for runtime-compiled indexing tail specializations (#1369).

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/reduce_utils.h"
#include "mlx/backend/metal/kernels/indexing/gather_front.h"
#include "mlx/backend/metal/kernels/indexing/gather.h"
#include "mlx/backend/metal/kernels/indexing/gather_axis.h"
#include "mlx/backend/metal/kernels/indexing/scatter_axis.h"
#include "mlx/backend/metal/kernels/indexing/scatter.h"
// clang-format on
