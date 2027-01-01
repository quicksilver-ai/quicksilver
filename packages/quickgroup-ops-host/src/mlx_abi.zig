// SPDX-License-Identifier: Apache-2.0
//! `quickgroup_ops_mlx_abi`: the part of `quickgroup_ops_host` that the `mlx_*` ABI may call.
//! `quickmlx` imports this module and not `quickgroup_ops_host`. So a call to a native operation, which would
//! compile its kernel in a native math mode and not in `.mlx_stock`, does not compile there (#919).

const host = @import("quickgroup_ops_host");

pub const ops = host.ops.mlx_abi;
pub const mlx_sdpa_stock = host.mlx_sdpa_stock;
