// SPDX-License-Identifier: Apache-2.0
//! Verifies that the `qs_kernel_h` LazyPath exported by root `build.zig` is byte-identical
//! to `quickgroup_common_header.QS_KERNEL_HEADER`.

const std = @import("std");
const kg_common_hdr = @import("quickgroup_common_header");

test "exported qs_kernel_h LazyPath is byte-identical to QS_KERNEL_HEADER" {
    try std.testing.expectEqualStrings(
        kg_common_hdr.QS_KERNEL_HEADER,
        @embedFile("exported_qs_kernel_h"),
    );
}
