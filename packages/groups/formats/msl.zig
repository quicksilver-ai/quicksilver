// SPDX-License-Identifier: Apache-2.0
//! Single-owner comptime Metal sources for `quickgroup-formats` decode and quantize kernels (`G03`, `#207`).

const common_header = @import("quickgroup_common_header");

pub const FORMATS_DECODE_SOURCE: []const u8 = @embedFile("kernels/qs_formats_decode.qk.hpp");
pub const FORMATS_MSL: []const u8 = common_header.assembleStaticMsl(
    common_header.QS_KERNEL_HEADER,
    FORMATS_DECODE_SOURCE,
);

pub const FORMATS_QUANT_SOURCE: []const u8 = @embedFile("kernels/qs_formats_quant.qk.hpp");
pub const FORMATS_QUANT_MSL: []const u8 = common_header.assembleStaticMsl(
    common_header.QS_KERNEL_HEADER,
    FORMATS_QUANT_SOURCE,
);
