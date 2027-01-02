// SPDX-License-Identifier: Apache-2.0

//! Build of `quickgroup-gather`. The group is only kernel files: the kernel catalog reads and compiles them.

const std = @import("std");

pub fn build(b: *std.Build) void {
    b.addNamedLazyPath("kernels", b.path("kernels"));
}
