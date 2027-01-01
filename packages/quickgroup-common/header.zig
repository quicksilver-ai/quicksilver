// SPDX-License-Identifier: Apache-2.0
//! Embedded portable C++14 kernel header (`qs_kernel.h`) and single-owner MSL
//! inlining helpers shared by kernel group packages.

const std = @import("std");

pub const backends_tsv = @import("backends_tsv.zig");
pub const group_files = @import("group_files.zig");
pub const kernel_abi = @import("kernel_abi.zig");
pub const nonfinite_splice = @import("nonfinite_splice.zig");
pub const shared_abi = @import("shared_abi.zig");
pub const smoke_abi = @import("qs_smoke_abi.zig");

const QS_KERNEL_HEADER_RAW: []const u8 = @embedFile("include/qs_kernel.h");
pub const QS_NONFINITE_HEADER: []const u8 = @embedFile("qs_nonfinite_h");
pub const QS_ROPE_MATH_HEADER: []const u8 = @embedFile("include/qs_rope_math.h");

pub const QS_KERNEL_HEADER_PATH: []const u8 = "packages/quickgroup-common/include/qs_kernel.h";
pub const QS_NONFINITE_HEADER_PATH: []const u8 = "packages/qs_nonfinite/qs_nonfinite.h";
pub const QS_ROPE_MATH_HEADER_PATH: []const u8 = "packages/quickgroup-common/include/qs_rope_math.h";

pub const INCLUDE_MARKER: []const u8 = "#include \"qs_kernel.h\"";
pub const NONFINITE_INCLUDE_MARKER: []const u8 = nonfinite_splice.NONFINITE_INCLUDE_MARKER;
pub const NONFINITE_SPLICE_BEGIN: []const u8 = nonfinite_splice.BEGIN_MARKER;
pub const NONFINITE_SPLICE_END: []const u8 = nonfinite_splice.END_MARKER;
pub const ROPE_MATH_INCLUDE_MARKER: []const u8 = "#include \"qs_rope_math.h\"";

/// Single-owner flattened `qs_kernel.h` with the `QS_SPLICE_NONFINITE_BEGIN..END` guard
/// and `#include "qs_nonfinite.h"` spliced from `packages/qs_nonfinite/qs_nonfinite.h` at comptime
/// (zero `#include "` directives left behind, safe for `assemblePortableUnits` and static
/// `.rodata` MSL compilation).
pub const QS_KERNEL_HEADER: []const u8 = nonfinite_splice.flattenComptime(
    QS_KERNEL_HEADER_RAW,
    QS_NONFINITE_HEADER,
);

pub const HeaderInput = struct {
    path: []const u8,
    source: []const u8,
};

pub const InlineHeader = struct {
    marker: []const u8,
    path: []const u8,
    source: []const u8,
};

pub const StaticUnit = struct {
    source: []const u8,
    headers: []const HeaderInput,
};

pub const DEFAULT_SHARED_HEADERS = [_]InlineHeader{
    .{
        .marker = ROPE_MATH_INCLUDE_MARKER,
        .path = QS_ROPE_MATH_HEADER_PATH,
        .source = QS_ROPE_MATH_HEADER,
    },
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

/// Compile-time splice one `#include "..."` marker into `unit.source` and append its
/// `HeaderInput` to `unit.headers` in the same step. If `header.marker` does not appear
/// in `unit.source`, returns `unit` unchanged.
pub fn inlineHeaderStatic(comptime unit: StaticUnit, comptime header: InlineHeader) StaticUnit {
    return comptime blk: {
        @setEvalBranchQuota(1_000_000);
        if (std.mem.indexOf(u8, unit.source, header.marker) == null) break :blk unit;
        const parts = splitOnMarker(unit.source, header.marker);
        var next_headers: [unit.headers.len + 1]HeaderInput = undefined;
        for (unit.headers, 0..) |h, i| {
            next_headers[i] = h;
        }
        next_headers[unit.headers.len] = .{
            .path = header.path,
            .source = header.source,
        };
        const final_headers = next_headers;
        break :blk .{
            .source = parts.prefix ++ header.source ++ "\n" ++ parts.suffix,
            .headers = &final_headers,
        };
    };
}

/// Compile-time assemble a static `.rodata` MSL unit and its exact inlined-header list
/// from one sequence of splice steps: splices `header_src` at `INCLUDE_MARKER` (or prepends
/// it if absent) and records `header_path`, then applies each entry in `shared_headers`
/// through `inlineHeaderStatic`.
pub fn assembleStaticUnitWithHeaders(
    comptime header_path: []const u8,
    comptime header_src: []const u8,
    comptime kernel_src: []const u8,
    comptime shared_headers: []const InlineHeader,
) StaticUnit {
    return comptime blk: {
        @setEvalBranchQuota(1_000_000);
        const parts = splitPortableMsl(kernel_src);
        var unit: StaticUnit = .{
            .source = parts.prefix ++ header_src ++ "\n" ++ parts.suffix,
            .headers = &.{.{ .path = header_path, .source = header_src }},
        };
        for (shared_headers) |hdr| {
            unit = inlineHeaderStatic(unit, hdr);
        }
        break :blk unit;
    };
}

/// Compile-time assemble a static `.rodata` MSL unit and its exact inlined-header list
/// using `DEFAULT_SHARED_HEADERS` (`qs_rope_math.h`).
pub fn assembleStaticUnit(
    comptime header_path: []const u8,
    comptime header_src: []const u8,
    comptime kernel_src: []const u8,
) StaticUnit {
    return assembleStaticUnitWithHeaders(header_path, header_src, kernel_src, &DEFAULT_SHARED_HEADERS);
}

/// Compile-time inline `qs_kernel.h` (and `qs_rope_math.h` if present) into a portable
/// `.qk.hpp` source for static `.rodata` Metal pipeline sources (`PipelineCache.getOrCompileBundle`).
pub fn assembleStaticMsl(comptime header_src: []const u8, comptime kernel_src: []const u8) []const u8 {
    return assembleStaticUnit(QS_KERNEL_HEADER_PATH, header_src, kernel_src).source;
}

/// Compile-time inline `qs_kernel.h` followed immediately by a Zig-generated ABI prelude
/// (`#519` D1) into a static `.rodata` Metal pipeline source.
pub fn assembleStaticMslWithPrelude(
    comptime header_src: []const u8,
    comptime prelude_src: []const u8,
    comptime kernel_src: []const u8,
) []const u8 {
    return assembleStaticUnit(QS_KERNEL_HEADER_PATH, header_src ++ "\n" ++ prelude_src, kernel_src).source;
}

/// Compile-time insert `prelude_src` immediately after the first occurrence of `marker` in `src`.
/// Fails at comptime if `marker` is absent.
pub fn insertAfterMarker(
    comptime src: []const u8,
    comptime marker: []const u8,
    comptime prelude_src: []const u8,
) []const u8 {
    return comptime blk: {
        @setEvalBranchQuota(1_000_000);
        const idx = std.mem.indexOf(u8, src, marker) orelse
            @compileError("insertAfterMarker: marker not found: " ++ marker);
        const end = idx + marker.len;
        break :blk src[0..end] ++ "\n" ++ prelude_src ++ "\n" ++ src[end..];
    };
}

/// Runtime wrapper over `splitPortableMsl` for dynamically loaded `.qk.hpp` sources,
/// optionally splicing additional group-local headers alongside `DEFAULT_SHARED_HEADERS`.
pub fn assemblePortableMslWithHeaders(
    allocator: std.mem.Allocator,
    header_src: []const u8,
    kernel_src: []const u8,
    extra_headers: []const InlineHeader,
) error{OutOfMemory}![]u8 {
    const parts = splitPortableMsl(kernel_src);
    var current = try std.fmt.allocPrint(allocator, "{s}{s}\n{s}", .{
        parts.prefix,
        header_src,
        parts.suffix,
    });
    errdefer allocator.free(current);
    for (DEFAULT_SHARED_HEADERS) |hdr| {
        if (std.mem.indexOf(u8, current, hdr.marker) == null) continue;
        const hdr_parts = splitOnMarker(current, hdr.marker);
        const next = try std.fmt.allocPrint(allocator, "{s}{s}\n{s}", .{
            hdr_parts.prefix,
            hdr.source,
            hdr_parts.suffix,
        });
        allocator.free(current);
        current = next;
    }
    for (extra_headers) |hdr| {
        if (std.mem.indexOf(u8, current, hdr.marker) == null) continue;
        const hdr_parts = splitOnMarker(current, hdr.marker);
        const next = try std.fmt.allocPrint(allocator, "{s}{s}\n{s}", .{
            hdr_parts.prefix,
            hdr.source,
            hdr_parts.suffix,
        });
        allocator.free(current);
        current = next;
    }
    return current;
}

/// Runtime wrapper over `splitPortableMsl` for dynamically loaded `.qk.hpp` sources.
pub fn assemblePortableMsl(
    allocator: std.mem.Allocator,
    header_src: []const u8,
    kernel_src: []const u8,
) error{OutOfMemory}![]u8 {
    return assemblePortableMslWithHeaders(allocator, header_src, kernel_src, &.{});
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

test "assembleStaticUnit: single-owner source and headers pick up a third shared header" {
    const custom_kernel_path = "packages/quickgroup-common/include/test_custom_kernel.h";
    const custom_kernel_src = "// custom kernel header body\n";
    const third_path = "packages/quickgroup-common/include/test_third_shared.h";
    const third_src = "static inline float qs_test_third(float x) { return x + 1.0f; }\n";
    const third_hdr: InlineHeader = .{
        .marker = "#include \"test_third_shared.h\"",
        .path = third_path,
        .source = third_src,
    };
    const extended_shared = DEFAULT_SHARED_HEADERS ++ [_]InlineHeader{third_hdr};

    // 1. Default assembly without rope_math reports only the passed primary header.
    const base_src =
        \\#include "qs_kernel.h"
        \\kernel void k_base() {}
        \\
    ;
    const base_unit = assembleStaticUnit(custom_kernel_path, custom_kernel_src, base_src);
    try std.testing.expectEqual(@as(usize, 1), base_unit.headers.len);
    try std.testing.expectEqualStrings(custom_kernel_path, base_unit.headers[0].path);
    try std.testing.expectEqualStrings(custom_kernel_src, base_unit.headers[0].source);
    try std.testing.expect(std.mem.indexOf(u8, base_unit.source, custom_kernel_src) != null);
    try std.testing.expect(std.mem.indexOf(u8, base_unit.source, INCLUDE_MARKER) == null);
    try std.testing.expectEqualStrings(
        assembleStaticMsl(QS_KERNEL_HEADER, base_src),
        assembleStaticUnit(QS_KERNEL_HEADER_PATH, QS_KERNEL_HEADER, base_src).source,
    );

    // 2. Adding a third shared header to the splice list makes `.headers` pick it up automatically.
    const three_hdr_src =
        \\#include "qs_kernel.h"
        \\#include "qs_rope_math.h"
        \\#include "test_third_shared.h"
        \\kernel void k_three() {}
        \\
    ;
    const three_unit = assembleStaticUnitWithHeaders(
        QS_KERNEL_HEADER_PATH,
        QS_KERNEL_HEADER,
        three_hdr_src,
        &extended_shared,
    );
    try std.testing.expectEqual(@as(usize, 3), three_unit.headers.len);
    try std.testing.expectEqualStrings(QS_KERNEL_HEADER_PATH, three_unit.headers[0].path);
    try std.testing.expectEqualStrings(QS_KERNEL_HEADER, three_unit.headers[0].source);
    try std.testing.expectEqualStrings(QS_ROPE_MATH_HEADER_PATH, three_unit.headers[1].path);
    try std.testing.expectEqualStrings(QS_ROPE_MATH_HEADER, three_unit.headers[1].source);
    try std.testing.expectEqualStrings(third_path, three_unit.headers[2].path);
    try std.testing.expectEqualStrings(third_src, three_unit.headers[2].source);
    try std.testing.expect(std.mem.indexOf(u8, three_unit.source, third_src) != null);
    try std.testing.expect(std.mem.indexOf(u8, three_unit.source, third_hdr.marker) == null);

    // 3. A unit that does not include the third header omits it from `.headers`.
    const no_third_unit = assembleStaticUnitWithHeaders(
        QS_KERNEL_HEADER_PATH,
        QS_KERNEL_HEADER,
        base_src,
        &extended_shared,
    );
    try std.testing.expectEqual(@as(usize, 1), no_third_unit.headers.len);
    try std.testing.expectEqualStrings(QS_KERNEL_HEADER_PATH, no_third_unit.headers[0].path);

    // 4. A later group-specific splice via `inlineHeaderStatic` appends to `.headers` in the same step.
    const chained_unit = inlineHeaderStatic(
        assembleStaticUnit(QS_KERNEL_HEADER_PATH, QS_KERNEL_HEADER, three_hdr_src),
        third_hdr,
    );
    try std.testing.expectEqualStrings(three_unit.source, chained_unit.source);
    try std.testing.expectEqual(@as(usize, 3), chained_unit.headers.len);
    try std.testing.expectEqualStrings(third_path, chained_unit.headers[2].path);
    try std.testing.expectEqualStrings(third_src, chained_unit.headers[2].source);

    // 5. `QS_KERNEL_HEADER` splices `packages/qs_nonfinite/qs_nonfinite.h` cleanly, stripping the raw
    //    `__has_include` guard and leaving zero `#include "qs_nonfinite.h"`, and is
    //    byte-identical to `nonfinite_splice.flattenAlloc`.
    try std.testing.expect(std.mem.indexOf(u8, QS_KERNEL_HEADER, NONFINITE_INCLUDE_MARKER) == null);
    try std.testing.expect(std.mem.indexOf(u8, QS_KERNEL_HEADER, NONFINITE_SPLICE_BEGIN) == null);
    try std.testing.expect(std.mem.indexOf(u8, QS_KERNEL_HEADER, NONFINITE_SPLICE_END) == null);
    try std.testing.expect(std.mem.indexOf(u8, QS_KERNEL_HEADER, "raw packages/quickgroup-common/include/qs_kernel.h") == null);
    try std.testing.expect(std.mem.indexOf(u8, QS_KERNEL_HEADER, "QS_NONFINITE_H") != null);
    try std.testing.expect(std.mem.indexOf(u8, QS_KERNEL_HEADER, "qs_safe_div_or_zero_f32") != null);
    const rt_flat = try nonfinite_splice.flattenAlloc(std.testing.allocator, QS_KERNEL_HEADER_RAW, QS_NONFINITE_HEADER);
    defer std.testing.allocator.free(rt_flat);
    try std.testing.expectEqualStrings(QS_KERNEL_HEADER, rt_flat);
}

test {
    _ = backends_tsv;
    _ = group_files;
    _ = kernel_abi;
    _ = nonfinite_splice;
}
