// SPDX-License-Identifier: Apache-2.0
//! Single-owner comptime Metal sources for `quickgroup-formats` decode and quantize kernels (`G03`, `#207`).

const common_header = @import("quickgroup_common_header");
pub const formats_abi = @import("qs_formats_abi.zig");

pub const FORMATS_ABI_HEADER_DISK: []const u8 = @embedFile("kernels/qs_formats_abi.h");
pub const FORMATS_DECODE_SOURCE: []const u8 = @embedFile("kernels/qs_formats_decode.qk.hpp");
pub const FORMATS_MSL: []const u8 = common_header.inlineHeaderStatic(
    common_header.assembleStaticUnit(common_header.QS_KERNEL_HEADER_PATH, common_header.QS_KERNEL_HEADER, FORMATS_DECODE_SOURCE),
    .{ .marker = formats_abi.HEADER_MARKER, .path = formats_abi.HEADER_PATH, .source = formats_abi.PORTABLE_HEADER },
).source;

pub const FORMATS_QUANT_SOURCE: []const u8 = @embedFile("kernels/qs_formats_quant.qk.hpp");
pub const FORMATS_QUANT_MSL: []const u8 = common_header.inlineHeaderStatic(
    common_header.assembleStaticUnit(common_header.QS_KERNEL_HEADER_PATH, common_header.QS_KERNEL_HEADER, FORMATS_QUANT_SOURCE),
    .{ .marker = formats_abi.HEADER_MARKER, .path = formats_abi.HEADER_PATH, .source = formats_abi.PORTABLE_HEADER },
).source;
