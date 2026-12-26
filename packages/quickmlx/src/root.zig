// SPDX-License-Identifier: Apache-2.0
//! quickmlx: the `mlx-c` compatible runtime on Quicksilver, with the custom kernel and MXFP dispatchers it uses.

pub const mlx = @import("api.zig");
pub const custom_kernel = @import("custom_kernel.zig");
pub const mlx_mxfp = @import("mlx_mxfp.zig");

test {
    _ = mlx.host_f64_ops;
    _ = mlx.host_view;
    _ = mlx.compile_kernel;
    _ = mlx.compile_trace;
    _ = mlx.fusion_match;
    _ = mlx.stock_copy;
    _ = mlx.stock_reduce;
    _ = custom_kernel;
}
