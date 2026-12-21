// SPDX-License-Identifier: Apache-2.0
//! Embedded portable C++14 kernel header (`qs_kernel.h`) and single-owner MSL
//! inlining helpers shared by kernel group packages.

const std = @import("std");

pub const backends_tsv = @import("backends_tsv.zig");

pub const QS_KERNEL_HEADER: []const u8 = @embedFile("include/qs_kernel.h");

pub const INCLUDE_MARKER: []const u8 = "#include \"qs_kernel.h\"";

pub const MslSplit = struct {
    prefix: []const u8,
    suffix: []const u8,
};

/// Split a portable `.qk.hpp` source around its `#include "qs_kernel.h"` marker.
pub fn splitPortableMsl(kernel_src: []const u8) MslSplit {
    if (std.mem.indexOf(u8, kernel_src, INCLUDE_MARKER)) |idx| {
        return .{
            .prefix = kernel_src[0..idx],
            .suffix = kernel_src[idx + INCLUDE_MARKER.len ..],
        };
    }
    return .{
        .prefix = "",
        .suffix = kernel_src,
    };
}

/// Compile-time inline `qs_kernel.h` into a portable `.qk.hpp` source for static
/// `.rodata` Metal pipeline sources (`PipelineCache.getOrCompileBundle`).
pub fn assembleStaticMsl(comptime header_src: []const u8, comptime kernel_src: []const u8) []const u8 {
    comptime {
        @setEvalBranchQuota(1_000_000);
        const parts = splitPortableMsl(kernel_src);
        return parts.prefix ++ header_src ++ "\n" ++ parts.suffix;
    }
}

/// Runtime wrapper over `splitPortableMsl` for dynamically loaded `.qk.hpp` sources.
pub fn assemblePortableMsl(
    allocator: std.mem.Allocator,
    header_src: []const u8,
    kernel_src: []const u8,
) error{OutOfMemory}![]u8 {
    const parts = splitPortableMsl(kernel_src);
    return std.fmt.allocPrint(allocator, "{s}{s}\n{s}", .{
        parts.prefix,
        header_src,
        parts.suffix,
    });
}
