// SPDX-License-Identifier: Apache-2.0
//! Single-owner composable kernel unit header list for `quickgroup-ops`.

pub const KERNEL_UNITS = [_][]const u8{
    "ops_matmul_core.qkh.hpp",
    "ops_norm_reduce_core.qkh.hpp",
};
