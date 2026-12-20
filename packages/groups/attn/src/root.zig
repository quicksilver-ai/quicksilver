// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-attn` — Generic composable attention kernel group with mirrored
//! `shared/`, `bf16/`, and `int8/` sub-lanes.

pub const msl = @import("quickgroup_attn_msl");
pub const shared = @import("shared.zig");
pub const bf16 = @import("bf16.zig");
pub const int8 = @import("int8.zig");

pub const PACKAGE_MANIFEST: []const u8 = @embedFile("quickpack.yaml");
pub const BACKENDS_MANIFEST: []const u8 = @embedFile("backends.tsv");
pub const NOTICE_TEXT: []const u8 = @embedFile("NOTICE");

pub const KERNEL_REL_PATHS = [_][]const u8{
    "kernels/shared/attn_merge.qk.hpp",
    "kernels/bf16/attn_dense_nax_bf16.metal",
    "kernels/bf16/attn_lane_bf16.metal",
    "kernels/bf16/attn_qkv_packed_bf16.metal",
};
