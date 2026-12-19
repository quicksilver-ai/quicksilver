// SPDX-License-Identifier: Apache-2.0
//! Embedded portable C++14 kernel header (`qs_kernel.h`) shared by kernel group packages.

pub const QS_KERNEL_HEADER: []const u8 = @embedFile("include/qs_kernel.h");
