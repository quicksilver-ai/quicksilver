// SPDX-License-Identifier: Apache-2.0
//! C-ABI library entrypoint for `libquickdevice` (shared and static).
//! Kept separate from `root.zig` so Zig consumers importing the `quickdevice`
//! module (such as `libquicksilver`) do not re-export `qs_device_*` C symbols.

pub const quickdevice = @import("quickdevice");

comptime {
    quickdevice.c_abi.forceExports();
}
