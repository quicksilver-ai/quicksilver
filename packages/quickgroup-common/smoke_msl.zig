// SPDX-License-Identifier: Apache-2.0
//! Single-owner comptime Metal source for `quickgroup-common` smoke kernels (`G04`).

const common_header = @import("quickgroup_common_header");

pub const SMOKE_ABI_HEADER_FILE: []const u8 = @embedFile("include/qs_smoke_abi.h");
const SMOKE_ABI_INLINE_HEADER: common_header.InlineHeader = .{
    .marker = "#include \"qs_smoke_abi.h\"",
    .path = "packages/quickgroup-common/include/qs_smoke_abi.h",
    .source = common_header.smoke_abi.PORTABLE_HEADER,
};

pub const QS_SMOKE_KERNEL_SRC: []const u8 = @embedFile("include/qs_smoke_kernel.qk.hpp");
pub const SMOKE_MSL: []const u8 = common_header.inlineHeaderStatic(
    common_header.assembleStaticUnit(
        common_header.QS_KERNEL_HEADER_PATH,
        common_header.QS_KERNEL_HEADER,
        QS_SMOKE_KERNEL_SRC,
    ),
    SMOKE_ABI_INLINE_HEADER,
).source;

pub const QS_OWNER_PROBE_SRC: []const u8 = @embedFile("include/qs_owner_probe.qk.hpp");
pub const OWNER_PROBE_MSL: []const u8 = common_header.inlineHeaderStatic(
    common_header.assembleStaticUnit(
        common_header.QS_KERNEL_HEADER_PATH,
        common_header.QS_KERNEL_HEADER,
        QS_OWNER_PROBE_SRC,
    ),
    SMOKE_ABI_INLINE_HEADER,
).source;
