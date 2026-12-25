// SPDX-License-Identifier: Apache-2.0
//! Single-owner comptime Metal sources for the 3 standalone `#1590` M5 Ultra speed-exception
//! kernels in `quickgroup-attn` (`qs_attn_dense_nax_bf16_dk192_dv128_wn2`,
//! `qs_attn_dense_nax_bf16_dk256_dv256_wn2`, and `qs_attn_lane_partial_d256_bf16`).
//!
//! All other attention kernels (`dk128_dv128_wn1/2`, `dk192_dv128_wn1`, hoisted `#488`
//! `lane_tail`, `lane_merge`, `#488` `qkv_packed`, `split_merge`, PR-10 sparse block batch,
//! and PR-11 INT8 attention) are generated via `quickgroup-fusion` (`graphs.zig`).

const common_header = @import("quickgroup_common_header");
pub const attn_abi = @import("qs_attn_abi.zig");

pub const ATTN_TILES_SOURCE: []const u8 = @embedFile("kernels/shared/attn_tiles.h");
pub const ATTN_TILES_MSL: []const u8 = common_header.assembleStaticMsl(common_header.QS_KERNEL_HEADER, ATTN_TILES_SOURCE);
pub const ATTN_SCORE_HOOKS_MSL: []const u8 = @embedFile("kernels/shared/attn_score_hooks.h");
pub const ATTN_DENSE_NAX_BF16_SOURCE: []const u8 = @embedFile("kernels/bf16/attn_dense_nax_bf16.metal");
pub const ATTN_LANE_BF16_SOURCE: []const u8 = @embedFile("kernels/bf16/attn_lane_bf16.metal");

/// Self-contained Metal translation units composed at comptime (no filesystem `#include`).
pub const DENSE_NAX_UNIT_MSL: []const u8 =
    ATTN_TILES_MSL ++ "\n" ++ ATTN_SCORE_HOOKS_MSL ++ "\n" ++ attn_abi.DENSE_NAX_MSL_HEADER ++ "\n" ++ ATTN_DENSE_NAX_BF16_SOURCE;
pub const LANE_UNIT_MSL: []const u8 =
    ATTN_TILES_MSL ++ "\n" ++ ATTN_SCORE_HOOKS_MSL ++ "\n" ++ attn_abi.LANE_MSL_HEADER ++ "\n" ++ ATTN_LANE_BF16_SOURCE;
