// SPDX-License-Identifier: Apache-2.0
//! Single-owner comptime Metal sources for `quickgroup-attn`.
//!
//! Shared by `packages/groups/attn/src/bf16.zig` and `src/metal_units.zig` so AOT
//! precompilation (`qs-aot` / `precompile-metallibs`) and runtime dispatch hash and compile
//! byte-identical MSL translation units.

const common_header = @import("quickgroup_common_header");

pub const ATTN_TILES_SOURCE: []const u8 = @embedFile("kernels/shared/attn_tiles.h");
pub const ATTN_TILES_MSL: []const u8 = common_header.assembleStaticMsl(common_header.QS_KERNEL_HEADER, ATTN_TILES_SOURCE);
pub const ATTN_SCORE_HOOKS_MSL: []const u8 = @embedFile("kernels/shared/attn_score_hooks.h");
pub const ATTN_MERGE_SOURCE: []const u8 = @embedFile("kernels/shared/attn_merge.qk.hpp");
pub const ATTN_MERGE_MSL: []const u8 = common_header.assembleStaticMsl(common_header.QS_KERNEL_HEADER, ATTN_MERGE_SOURCE);
pub const ATTN_DENSE_NAX_BF16_SOURCE: []const u8 = @embedFile("kernels/bf16/attn_dense_nax_bf16.metal");
pub const ATTN_LANE_BF16_SOURCE: []const u8 = @embedFile("kernels/bf16/attn_lane_bf16.metal");
pub const ATTN_QKV_PACKED_BF16_SOURCE: []const u8 = @embedFile("kernels/bf16/attn_qkv_packed_bf16.metal");

/// Self-contained Metal translation units composed at comptime (no filesystem `#include`).
pub const MERGE_UNIT_MSL: []const u8 = ATTN_MERGE_MSL;
pub const DENSE_NAX_UNIT_MSL: []const u8 =
    ATTN_TILES_MSL ++ "\n" ++ ATTN_SCORE_HOOKS_MSL ++ "\n" ++ ATTN_DENSE_NAX_BF16_SOURCE;
pub const LANE_UNIT_MSL: []const u8 =
    ATTN_TILES_MSL ++ "\n" ++ ATTN_SCORE_HOOKS_MSL ++ "\n" ++ ATTN_LANE_BF16_SOURCE;
pub const QKV_PACKED_UNIT_MSL: []const u8 =
    ATTN_TILES_MSL ++ "\n" ++ ATTN_QKV_PACKED_BF16_SOURCE;
