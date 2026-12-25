// SPDX-License-Identifier: Apache-2.0
//! Single-owner comptime Metal sources for standalone `.qk.hpp` units in `quickgroup-fusion` (#207).

const common_header = @import("quickgroup_common_header");
pub const routing_abi = @import("qs_routing_abi.zig");
pub const rdna_decode_ops_abi = @import("qs_rdna_decode_ops_abi.zig");

pub const BACKENDS_MANIFEST: []const u8 = @embedFile("backends.tsv");
pub const ROUTING_ABI_HEADER_DISK: []const u8 = @embedFile("kernels/qs_routing_abi.h");
pub const RDNA_DECODE_OPS_ABI_HEADER_DISK: []const u8 = @embedFile("kernels/qs_rdna_decode_ops_abi.h");

pub const MOE_GROUP_DEDUP_SOURCE: []const u8 = @embedFile("kernels/qs_fusion_moe_group_dedup.qk.hpp");
pub const MOE_GROUP_DEDUP_MSL: []const u8 = common_header.inlineHeaderStatic(
    common_header.assembleStaticUnit(common_header.QS_KERNEL_HEADER_PATH, common_header.QS_KERNEL_HEADER, MOE_GROUP_DEDUP_SOURCE),
    .{ .marker = routing_abi.HEADER_MARKER, .path = routing_abi.HEADER_PATH, .source = routing_abi.PORTABLE_HEADER },
).source;

pub const HEAD_PICK_SOURCE: []const u8 = @embedFile("kernels/qs_fusion_head_pick.qk.hpp");
pub const HEAD_PICK_MSL: []const u8 = common_header.inlineHeaderStatic(
    common_header.assembleStaticUnit(common_header.QS_KERNEL_HEADER_PATH, common_header.QS_KERNEL_HEADER, HEAD_PICK_SOURCE),
    .{ .marker = routing_abi.HEADER_MARKER, .path = routing_abi.HEADER_PATH, .source = routing_abi.PORTABLE_HEADER },
).source;

pub const RDNA_DECODE_OPS_SOURCE: []const u8 = @embedFile("kernels/qs_fusion_rdna_decode_ops.qk.hpp");
pub const RDNA_DECODE_OPS_MSL: []const u8 = common_header.inlineHeaderStatic(
    common_header.assembleStaticUnit(common_header.QS_KERNEL_HEADER_PATH, common_header.QS_KERNEL_HEADER, RDNA_DECODE_OPS_SOURCE),
    .{ .marker = rdna_decode_ops_abi.HEADER_MARKER, .path = rdna_decode_ops_abi.HEADER_PATH, .source = rdna_decode_ops_abi.PORTABLE_HEADER },
).source;

pub const MOE_GROUP_DEDUP_ENTRIES = [_][:0]const u8{
    "qs_fusion_pf_gemm_moe_group_u32",
    "qs_fusion_moe_dedup_u32",
};

pub const HEAD_PICK_ENTRIES = [_][:0]const u8{
    "qs_fusion_head_pick_toph_f32",
    "qs_fusion_head_pick_top4x64_f32",
};

pub const RDNA_DECODE_OPS_ENTRIES = [_][:0]const u8{
    "qs_fusion_gdn_norm_gate_q8_f32",
    "qs_fusion_ple_conv_add_f32",
    "qs_fusion_hc_comb_norm_q8_f32",
};
