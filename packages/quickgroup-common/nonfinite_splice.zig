// SPDX-License-Identifier: Apache-2.0
//! Single-owner splicer that flattens `packages/quickgroup-common/include/qs_kernel.h` by
//! replacing its `QS_SPLICE_NONFINITE_BEGIN..END` guard and `#include "qs_nonfinite.h"`
//! with `packages/qs_nonfinite/qs_nonfinite.h`.
//!
//! `std`-only so both `build.zig` (exporting `namedLazyPath("qs_kernel_h")` and
//! `zig build qs-kernel-h`) and `packages/quickgroup-common/header.zig` (`QS_KERNEL_HEADER`)
//! execute the exact same splice implementation with zero duplication.

const std = @import("std");

pub const BEGIN_MARKER: []const u8 = "// QS_SPLICE_NONFINITE_BEGIN";
pub const END_MARKER: []const u8 = "// QS_SPLICE_NONFINITE_END";
pub const NONFINITE_INCLUDE_MARKER: []const u8 = "#include \"qs_nonfinite.h\"";

pub const SpliceError = error{
    MissingBeginMarker,
    MissingEndMarker,
};

pub const SpliceRange = struct {
    begin: usize,
    end: usize,
};

pub fn findSpliceRange(raw: []const u8) SpliceError!SpliceRange {
    const begin = std.mem.indexOf(u8, raw, BEGIN_MARKER) orelse return error.MissingBeginMarker;
    const end_rel = std.mem.indexOf(u8, raw[begin..], END_MARKER) orelse return error.MissingEndMarker;
    return .{
        .begin = begin,
        .end = begin + end_rel + END_MARKER.len,
    };
}

pub fn flattenComptime(comptime raw: []const u8, comptime nf: []const u8) []const u8 {
    return comptime blk: {
        @setEvalBranchQuota(1_000_000);
        const range = findSpliceRange(raw) catch |err| switch (err) {
            error.MissingBeginMarker => @compileError("qs_kernel.h missing expected marker: " ++ BEGIN_MARKER),
            error.MissingEndMarker => @compileError("qs_kernel.h missing expected marker: " ++ END_MARKER),
        };
        break :blk raw[0..range.begin] ++ nf ++ "\n" ++ raw[range.end..];
    };
}

pub fn flattenAlloc(
    allocator: std.mem.Allocator,
    raw: []const u8,
    nf: []const u8,
) (SpliceError || error{OutOfMemory})![]u8 {
    const range = try findSpliceRange(raw);
    const out = try allocator.alloc(u8, range.begin + nf.len + 1 + (raw.len - range.end));
    var pos: usize = 0;
    @memcpy(out[pos .. pos + range.begin], raw[0..range.begin]);
    pos += range.begin;
    @memcpy(out[pos .. pos + nf.len], nf);
    pos += nf.len;
    out[pos] = '\n';
    pos += 1;
    @memcpy(out[pos..], raw[range.end..]);
    return out;
}

test "nonfinite_splice: flattenComptime and flattenAlloc are byte-identical and fail closed" {
    const sample_raw =
        \\// head
        \\// QS_SPLICE_NONFINITE_BEGIN
        \\#error "raw guard"
        \\#include "qs_nonfinite.h"
        \\// QS_SPLICE_NONFINITE_END
        \\// tail
        \\
    ;
    const sample_nf = "#define QS_NONFINITE_H 1\n";

    const ct = comptime flattenComptime(sample_raw, sample_nf);
    const rt = try flattenAlloc(std.testing.allocator, sample_raw, sample_nf);
    defer std.testing.allocator.free(rt);

    try std.testing.expectEqualStrings(ct, rt);
    try std.testing.expect(std.mem.indexOf(u8, ct, BEGIN_MARKER) == null);
    try std.testing.expect(std.mem.indexOf(u8, ct, END_MARKER) == null);
    try std.testing.expect(std.mem.indexOf(u8, ct, NONFINITE_INCLUDE_MARKER) == null);
    try std.testing.expect(std.mem.indexOf(u8, ct, "#error \"raw guard\"") == null);
    try std.testing.expect(std.mem.indexOf(u8, ct, sample_nf) != null);

    try std.testing.expectError(error.MissingBeginMarker, findSpliceRange("no markers here\n"));
    try std.testing.expectError(error.MissingEndMarker, findSpliceRange(BEGIN_MARKER ++ "\nmissing end\n"));
}
