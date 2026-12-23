// SPDX-License-Identifier: Apache-2.0
//! Embedded portable C++14 kernel header (`qs_kernel.h`) and single-owner MSL
//! inlining helpers shared by kernel group packages.

const std = @import("std");

pub const backends_tsv = @import("backends_tsv.zig");
pub const unit_file = @import("unit_file.zig");

pub const QS_KERNEL_HEADER: []const u8 = @embedFile("include/qs_kernel.h");
pub const QS_ROPE_MATH_HEADER: []const u8 = @embedFile("include/qs_rope_math.h");

pub const QS_KERNEL_HEADER_PATH: []const u8 = "packages/groups/common/include/qs_kernel.h";
pub const QS_ROPE_MATH_HEADER_PATH: []const u8 = "packages/groups/common/include/qs_rope_math.h";

pub const INCLUDE_MARKER: []const u8 = "#include \"qs_kernel.h\"";
pub const ROPE_MATH_INCLUDE_MARKER: []const u8 = "#include \"qs_rope_math.h\"";

pub const HeaderInput = struct {
    path: []const u8,
    source: []const u8,
};

pub const MslSplit = struct {
    prefix: []const u8,
    suffix: []const u8,
};

/// Split a portable `.qk.hpp` source around a local `#include "..."` marker.
pub fn splitOnMarker(kernel_src: []const u8, marker: []const u8) MslSplit {
    if (std.mem.indexOf(u8, kernel_src, marker)) |idx| {
        return .{
            .prefix = kernel_src[0..idx],
            .suffix = kernel_src[idx + marker.len ..],
        };
    }
    return .{
        .prefix = "",
        .suffix = kernel_src,
    };
}

/// Split a portable `.qk.hpp` source around its `#include "qs_kernel.h"` marker.
pub fn splitPortableMsl(kernel_src: []const u8) MslSplit {
    return splitOnMarker(kernel_src, INCLUDE_MARKER);
}

/// Compile-time inline `qs_rope_math.h` into a `.qk.hpp` source containing `#include "qs_rope_math.h"`.
pub fn inlineRopeMathStatic(comptime kernel_src: []const u8) []const u8 {
    comptime {
        @setEvalBranchQuota(1_000_000);
        if (std.mem.indexOf(u8, kernel_src, ROPE_MATH_INCLUDE_MARKER) == null) return kernel_src;
        const parts = splitOnMarker(kernel_src, ROPE_MATH_INCLUDE_MARKER);
        return parts.prefix ++ QS_ROPE_MATH_HEADER ++ "\n" ++ parts.suffix;
    }
}

/// Compile-time inline `qs_kernel.h` (and `qs_rope_math.h` if present) into a portable
/// `.qk.hpp` source for static `.rodata` Metal pipeline sources (`PipelineCache.getOrCompileBundle`).
pub fn assembleStaticMsl(comptime header_src: []const u8, comptime kernel_src: []const u8) []const u8 {
    comptime {
        @setEvalBranchQuota(1_000_000);
        const parts = splitPortableMsl(kernel_src);
        const with_kernel = parts.prefix ++ header_src ++ "\n" ++ parts.suffix;
        return inlineRopeMathStatic(with_kernel);
    }
}

/// Repo-relative shared headers inlined into `kernel_src` by `assembleStaticMsl`.
/// Single-owner companion to `assembleStaticMsl` so the unit dump (`qs-aot --dump-units`)
/// reports exact header membership without a second table or regex scan (#1340).
pub fn staticMslHeaders(comptime kernel_src: []const u8) []const HeaderInput {
    comptime {
        @setEvalBranchQuota(1_000_000);
        const parts = splitPortableMsl(kernel_src);
        const with_kernel = parts.prefix ++ QS_KERNEL_HEADER ++ "\n" ++ parts.suffix;
        if (std.mem.indexOf(u8, with_kernel, ROPE_MATH_INCLUDE_MARKER) != null) {
            return &.{
                .{ .path = QS_KERNEL_HEADER_PATH, .source = QS_KERNEL_HEADER },
                .{ .path = QS_ROPE_MATH_HEADER_PATH, .source = QS_ROPE_MATH_HEADER },
            };
        }
        return &.{
            .{ .path = QS_KERNEL_HEADER_PATH, .source = QS_KERNEL_HEADER },
        };
    }
}

/// Runtime wrapper over `splitPortableMsl` for dynamically loaded `.qk.hpp` sources.
pub fn assemblePortableMsl(
    allocator: std.mem.Allocator,
    header_src: []const u8,
    kernel_src: []const u8,
) error{OutOfMemory}![]u8 {
    const parts = splitPortableMsl(kernel_src);
    const with_kernel = try std.fmt.allocPrint(allocator, "{s}{s}\n{s}", .{
        parts.prefix,
        header_src,
        parts.suffix,
    });
    if (std.mem.indexOf(u8, with_kernel, ROPE_MATH_INCLUDE_MARKER) == null) return with_kernel;
    defer allocator.free(with_kernel);
    const rope_parts = splitOnMarker(with_kernel, ROPE_MATH_INCLUDE_MARKER);
    return std.fmt.allocPrint(allocator, "{s}{s}\n{s}", .{
        rope_parts.prefix,
        QS_ROPE_MATH_HEADER,
        rope_parts.suffix,
    });
}

pub const PortableUnit = struct {
    name: []const u8,
    source: []const u8,
};

pub const AssembleError = error{
    OutOfMemory,
    EmptyUnitName,
    InvalidUnitName,
    DuplicateUnitName,
    MissingTrailingNewline,
    TrailingBackslash,
    ForbiddenLocalInclude,
    ForbiddenPragmaOnce,
};

/// Concatenate pre-ordered portable C++14/Metal source units into a single self-contained
/// translation unit (no include flattener, no C preprocessor lexing).
/// Refuses empty/duplicate/malformed unit names, units without a trailing `\n` or ending in a
/// line-continuation `\`, and any raw occurrence of `#include "` or `#pragma once`.
pub fn assemblePortableUnits(
    allocator: std.mem.Allocator,
    units: []const PortableUnit,
) AssembleError![]u8 {
    for (units, 0..) |unit, i| {
        if (unit.name.len == 0) return AssembleError.EmptyUnitName;
        for (unit.name) |ch| {
            if (ch == '\\' or ch == '"' or ch == '\n' or ch == '\r') {
                return AssembleError.InvalidUnitName;
            }
        }
        for (units[0..i]) |prev| {
            if (std.mem.eql(u8, prev.name, unit.name)) return AssembleError.DuplicateUnitName;
        }
        if (unit.source.len == 0 or unit.source[unit.source.len - 1] != '\n') {
            return AssembleError.MissingTrailingNewline;
        }
        const line_end = if (unit.source.len >= 2 and unit.source[unit.source.len - 2] == '\r')
            unit.source.len - 2
        else
            unit.source.len - 1;
        if (line_end > 0 and unit.source[line_end - 1] == '\\') {
            return AssembleError.TrailingBackslash;
        }
        if (std.mem.indexOf(u8, unit.source, "#include \"") != null) {
            return AssembleError.ForbiddenLocalInclude;
        }
        if (std.mem.indexOf(u8, unit.source, "#pragma once") != null) {
            return AssembleError.ForbiddenPragmaOnce;
        }
    }

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    for (units) |unit| {
        try out.appendSlice(allocator, "#line 1 \"");
        try out.appendSlice(allocator, unit.name);
        try out.appendSlice(allocator, "\"\n");
        try out.appendSlice(allocator, unit.source);
    }
    return out.toOwnedSlice(allocator);
}

test {
    _ = backends_tsv;
    _ = unit_file;
}
