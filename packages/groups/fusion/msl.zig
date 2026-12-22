// SPDX-License-Identifier: Apache-2.0
//! Single-owner comptime Metal sources for standalone `.qk.hpp` units in `quickgroup-fusion` (#207).

const common_header = @import("quickgroup_common_header");

pub const BACKENDS_MANIFEST: []const u8 = @embedFile("backends.tsv");

pub const MOE_GROUP_DEDUP_SOURCE: []const u8 = @embedFile("kernels/qs_fusion_moe_group_dedup.qk.hpp");
pub const MOE_GROUP_DEDUP_MSL: []const u8 = common_header.assembleStaticMsl(
    common_header.QS_KERNEL_HEADER,
    MOE_GROUP_DEDUP_SOURCE,
);

pub const HEAD_PICK_SOURCE: []const u8 = @embedFile("kernels/qs_fusion_head_pick.qk.hpp");
pub const HEAD_PICK_MSL: []const u8 = common_header.assembleStaticMsl(
    common_header.QS_KERNEL_HEADER,
    HEAD_PICK_SOURCE,
);

pub const MOE_GROUP_DEDUP_ENTRIES = [_][:0]const u8{
    "qs_fusion_pf_gemm_moe_group_u32",
    "qs_fusion_moe_dedup_u32",
};

pub const HEAD_PICK_ENTRIES = [_][:0]const u8{
    "qs_fusion_head_pick_toph_f32",
    "qs_fusion_head_pick_top4x64_f32",
};
