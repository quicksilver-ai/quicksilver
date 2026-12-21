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
