// SPDX-License-Identifier: Apache-2.0
//! `quickgroup_ops_host`: the host code that dispatches the kernels of `quickgroup-ops` and `quickgroup-nax`.
//!   - `ops`: the general tensor operations.
//!   - `mlx_nax_gemm`, `mlx_nax_qmm`, `mlx_nax_sdpa`: MLX's operations on NAX.
//!   - `mlx_sdpa_stock`: MLX's attention with its own kernels.
//! They are one module because they import each other.

pub const ops = @import("ops.zig");
pub const mlx_nax_gemm = @import("mlx_nax_gemm.zig");
pub const mlx_nax_qmm = @import("mlx_nax_qmm.zig");
pub const mlx_nax_sdpa = @import("mlx_nax_sdpa.zig");
pub const mlx_sdpa_stock = @import("mlx_sdpa_stock.zig");

test {
    _ = ops;
    _ = mlx_nax_gemm;
    _ = mlx_nax_qmm;
    _ = @import("cuda_tuning.zig");
}
