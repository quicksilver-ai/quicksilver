// SPDX-License-Identifier: Apache-2.0
//! C11 ABI shared/static library root for `libquickdevice`.
//! Kept separate from `root.zig` so Zig consumers (such as `libquicksilver`) that import
//! `quickdevice` as a Zig module do not re-export `qs_device_*` C ABI symbols.

pub const quickdevice = @import("quickdevice");

comptime {
    quickdevice.c_abi.forceExports();
}
