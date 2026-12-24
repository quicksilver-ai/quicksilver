// SPDX-License-Identifier: Apache-2.0
//! Single owner of Stock MLX 0.33.0 verbatim Metal preamble bytes (`metal::utils()`).
//! Extracted directly from the pinned `mlx-metal` wheel and verified by
//! per-file `*.sha256` sidecars under `packages/mlx_stock_metal/` (`scripts/check-mlx-stock-metal.py`).

/// Verbatim `mlx::core::metal::utils()` preamble bytes from Stock MLX 0.33.0.
pub const UTILS_PREAMBLE_MSL: []const u8 = @embedFile("jit/utils_preamble.metal");
