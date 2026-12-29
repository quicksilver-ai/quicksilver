// SPDX-License-Identifier: Apache-2.0
//! Single-owner comptime Metal sources for `quickgroup-formats` quantize kernels (`G03`, `#207`).

const common_header = @import("quickgroup_common_header");
pub const formats_abi = @import("qs_formats_abi.zig");
pub const hint_v2 = @import("hint_v2.zig");

pub const FORMATS_ABI_HEADER_DISK: []const u8 = @embedFile("kernels/qs_formats_abi.h");
pub const FORMATS_QUANT_SOURCE: []const u8 = @embedFile("kernels/qs_formats_quant.qk.hpp");
pub const FORMATS_QUANT_MSL: []const u8 = common_header.inlineHeaderStatic(
    common_header.assembleStaticUnit(common_header.QS_KERNEL_HEADER_PATH, common_header.QS_KERNEL_HEADER, FORMATS_QUANT_SOURCE),
    .{ .marker = formats_abi.HEADER_MARKER, .path = formats_abi.HEADER_PATH, .source = formats_abi.PORTABLE_HEADER },
).source;

pub const HINT_V2_PARAMS_HEADER_DISK: []const u8 = @embedFile("kernels/qs_hint_v2_params.h");
pub const HINT_V2_DECODE_HEADER_SOURCE: []const u8 = @embedFile("kernels/qs_hint_v2_decode.qkh.hpp");
pub const FORMATS_HINT_V2_UNPACK_SOURCE: []const u8 = @embedFile("kernels/qs_formats_hint_v2_unpack.qk.hpp");
pub const FORMATS_HINT_V2_UNPACK_MSL: []const u8 = common_header.inlineHeaderStatic(
    common_header.inlineHeaderStatic(
        common_header.assembleStaticUnit(
            common_header.QS_KERNEL_HEADER_PATH,
            common_header.QS_KERNEL_HEADER,
            FORMATS_HINT_V2_UNPACK_SOURCE,
        ),
        .{
            .marker = "#include \"qs_hint_v2_decode.qkh.hpp\"",
            .path = "packages/groups/formats/kernels/qs_hint_v2_decode.qkh.hpp",
            .source = HINT_V2_DECODE_HEADER_SOURCE,
        },
    ),
    .{
        .marker = hint_v2.HEADER_MARKER,
        .path = hint_v2.HEADER_PATH,
        .source = hint_v2.PORTABLE_HEADER,
    },
).source;
