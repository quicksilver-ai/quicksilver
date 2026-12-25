// SPDX-License-Identifier: Apache-2.0
//! Single-owner comptime Metal sources for `quickgroup-attn`.
//!
//! Shared by `packages/groups/attn/src/bf16.zig` and `src/metal_units.zig` so AOT
//! precompilation (`qs-aot` / `precompile-metallibs`) and runtime dispatch hash and compile
//! byte-identical MSL translation units.

const common_header = @import("quickgroup_common_header");
pub const attn_abi = @import("qs_attn_abi.zig");

pub const ATTN_ABI_HEADER_DISK: []const u8 = @embedFile("kernels/shared/qs_attn_abi.h");
pub const ATTN_TILES_SOURCE: []const u8 = @embedFile("kernels/shared/attn_tiles.h");
pub const ATTN_TILES_MSL: []const u8 = common_header.assembleStaticMsl(common_header.QS_KERNEL_HEADER, ATTN_TILES_SOURCE);
pub const ATTN_SCORE_HOOKS_MSL: []const u8 = @embedFile("kernels/shared/attn_score_hooks.h");
pub const ATTN_MERGE_SOURCE: []const u8 = @embedFile("kernels/shared/attn_merge.qk.hpp");
pub const ATTN_MERGE_MSL: []const u8 = common_header.inlineHeaderStatic(
    common_header.assembleStaticUnit(common_header.QS_KERNEL_HEADER_PATH, common_header.QS_KERNEL_HEADER, ATTN_MERGE_SOURCE),
    .{ .marker = attn_abi.HEADER_MARKER, .path = attn_abi.HEADER_PATH, .source = attn_abi.PORTABLE_HEADER },
).source;
pub const ATTN_DENSE_NAX_BF16_SOURCE: []const u8 = @embedFile("kernels/bf16/attn_dense_nax_bf16.metal");
pub const ATTN_LANE_BF16_SOURCE: []const u8 = @embedFile("kernels/bf16/attn_lane_bf16.metal");
pub const ATTN_QKV_PACKED_BF16_SOURCE: []const u8 = @embedFile("kernels/bf16/attn_qkv_packed_bf16.metal");

/// Self-contained Metal translation units composed at comptime (no filesystem `#include`).
pub const MERGE_UNIT_MSL: []const u8 = ATTN_MERGE_MSL;
pub const DENSE_NAX_UNIT_MSL: []const u8 =
    ATTN_TILES_MSL ++ "\n" ++ ATTN_SCORE_HOOKS_MSL ++ "\n" ++ attn_abi.DENSE_NAX_MSL_HEADER ++ "\n" ++ ATTN_DENSE_NAX_BF16_SOURCE;
pub const LANE_UNIT_MSL: []const u8 =
    ATTN_TILES_MSL ++ "\n" ++ ATTN_SCORE_HOOKS_MSL ++ "\n" ++ attn_abi.LANE_MSL_HEADER ++ "\n" ++ ATTN_LANE_BF16_SOURCE;
pub const QKV_PACKED_UNIT_MSL: []const u8 =
    ATTN_TILES_MSL ++ "\n" ++ attn_abi.QKV_PACKED_MSL_HEADER ++ "\n" ++ ATTN_QKV_PACKED_BF16_SOURCE;
