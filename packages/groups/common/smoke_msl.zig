// SPDX-License-Identifier: Apache-2.0
//! Single-owner comptime Metal source for `quickgroup-common` smoke kernels (`G04`).

const common_header = @import("quickgroup_common_header");

pub const QS_SMOKE_KERNEL_SRC: []const u8 = @embedFile("include/qs_smoke_kernel.qk.hpp");
pub const SMOKE_MSL: []const u8 = common_header.assembleStaticMsl(
    common_header.QS_KERNEL_HEADER,
    QS_SMOKE_KERNEL_SRC,
);

pub const QS_OWNER_PROBE_SRC: []const u8 = @embedFile("include/qs_owner_probe.qk.hpp");
pub const OWNER_PROBE_MSL: []const u8 = common_header.assembleStaticMsl(
    common_header.QS_KERNEL_HEADER,
    QS_OWNER_PROBE_SRC,
);
