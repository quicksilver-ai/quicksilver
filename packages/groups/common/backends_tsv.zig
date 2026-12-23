// SPDX-License-Identifier: Apache-2.0
//! Single-owner parser for kernel-group `backends.tsv` manifests.
//!
//! Row format: `<rel_path>\t<comma-separated backends: metal|cuda|hip|rdna4_hsa>\t<math_mode: precise|mlx_safe>`
//! Works at both comptime (for `quickgroup_llm` unit math modes) and runtime (for
//! `kernel-groups-check` and conformance tests). Fails closed on malformed rows,
//! unknown or duplicate backend tokens, unknown math modes, `mlx_safe` on any
//! non-Metal backend, and duplicate `rel_path` entries.

const std = @import("std");

/// Per-unit Metal math mode declared by `backends.tsv`.
pub const UnitMathMode = enum {
    precise,
    mlx_safe,
    /// MLX 0.33.0's own kernels, compiled with MLX's own options.
    mlx_stock,

    pub fn name(self: UnitMathMode) []const u8 {
        return @tagName(self);
    }
};

/// Bitmask of supported backends for a kernel unit or package.
pub const BackendMask = struct {
    metal: bool = false,
    cuda: bool = false,
    hip: bool = false,
    rdna4_hsa: bool = false,

    pub fn all() BackendMask {
        return .{ .metal = true, .cuda = true, .hip = true, .rdna4_hsa = true };
    }

    pub fn isEmpty(self: BackendMask) bool {
        return !self.metal and !self.cuda and !self.hip and !self.rdna4_hsa;
    }

    pub fn isMetalOnly(self: BackendMask) bool {
        return self.metal and !self.cuda and !self.hip and !self.rdna4_hsa;
    }

    pub fn merge(self: BackendMask, other: BackendMask) BackendMask {
        return .{
            .metal = self.metal or other.metal,
            .cuda = self.cuda or other.cuda,
            .hip = self.hip or other.hip,
            .rdna4_hsa = self.rdna4_hsa or other.rdna4_hsa,
        };
    }

    pub fn eql(a: BackendMask, b: BackendMask) bool {
        return a.metal == b.metal and
            a.cuda == b.cuda and
            a.hip == b.hip and
            a.rdna4_hsa == b.rdna4_hsa;
    }
};

pub const Row = struct {
    rel_path: []const u8,
    backends_raw: []const u8,
    backends: BackendMask,
    math_mode: UnitMathMode,
};

pub const ParseError = error{
    MalformedManifest,
    UnknownBackendToken,
    DuplicateBackendToken,
    UnknownMathMode,
    NonMetalMlxSafe,
    DuplicateManifestEntry,
    MissingManifestEntry,
};

/// Parse a comma-separated backend list (`metal|cuda|hip|rdna4_hsa`).
/// Fails closed on empty lists, empty tokens, unknown tokens, or duplicates.
pub fn parseBackendList(raw: []const u8) ParseError!BackendMask {
    if (raw.len == 0) return error.MalformedManifest;
    var mask: BackendMask = .{};
    var toks = std.mem.splitScalar(u8, raw, ',');
    while (toks.next()) |tok| {
        if (tok.len == 0) return error.MalformedManifest;
        if (std.mem.eql(u8, tok, "metal")) {
            if (mask.metal) return error.DuplicateBackendToken;
            mask.metal = true;
        } else if (std.mem.eql(u8, tok, "cuda")) {
            if (mask.cuda) return error.DuplicateBackendToken;
            mask.cuda = true;
        } else if (std.mem.eql(u8, tok, "hip")) {
            if (mask.hip) return error.DuplicateBackendToken;
            mask.hip = true;
        } else if (std.mem.eql(u8, tok, "rdna4_hsa")) {
            if (mask.rdna4_hsa) return error.DuplicateBackendToken;
            mask.rdna4_hsa = true;
        } else {
            return error.UnknownBackendToken;
        }
    }
    return mask;
}

/// Parse one non-empty, non-comment `backends.tsv` line.
pub fn parseRow(trimmed_line: []const u8) ParseError!Row {
    const tab1 = std.mem.indexOfScalar(u8, trimmed_line, '\t') orelse return error.MalformedManifest;
    const rel = trimmed_line[0..tab1];
    const rest = trimmed_line[tab1 + 1 ..];
    const tab2 = std.mem.indexOfScalar(u8, rest, '\t') orelse return error.MalformedManifest;
    const bes_raw = rest[0..tab2];
    const mm_str = rest[tab2 + 1 ..];
    if (rel.len == 0 or bes_raw.len == 0 or mm_str.len == 0) return error.MalformedManifest;
    if (std.mem.indexOfScalar(u8, mm_str, '\t') != null) return error.MalformedManifest;

    const backends = try parseBackendList(bes_raw);
    const mode: UnitMathMode = if (std.mem.eql(u8, mm_str, "precise"))
        .precise
    else if (std.mem.eql(u8, mm_str, "mlx_safe"))
        .mlx_safe
    else if (std.mem.eql(u8, mm_str, "mlx_stock"))
        .mlx_stock
    else
        return error.UnknownMathMode;

    if (mode != .precise and !backends.isMetalOnly()) return error.NonMetalMlxSafe;
    return .{
        .rel_path = rel,
        .backends_raw = bes_raw,
        .backends = backends,
        .math_mode = mode,
    };
}

/// Zero-allocation iterator over `backends.tsv` rows (skips blank lines and `#` comments).
pub const Iterator = struct {
    lines: std.mem.SplitIterator(u8, .scalar),

    pub fn init(manifest: []const u8) Iterator {
        return .{ .lines = std.mem.splitScalar(u8, manifest, '\n') };
    }

    pub fn next(self: *Iterator) ParseError!?Row {
        while (self.lines.next()) |raw_line| {
            const line = std.mem.trim(u8, raw_line, " \t\r");
            if (line.len == 0 or line[0] == '#') continue;
            return try parseRow(line);
        }
        return null;
    }
};

/// Parse all rows from `manifest` into an owned slice, failing closed on duplicate `rel_path`.
pub fn parseAllAlloc(allocator: std.mem.Allocator, manifest: []const u8) (ParseError || error{OutOfMemory})![]Row {
    var out: std.ArrayList(Row) = .empty;
    errdefer out.deinit(allocator);
    var it = Iterator.init(manifest);
    while (try it.next()) |row| {
        for (out.items) |prev| {
            if (std.mem.eql(u8, prev.rel_path, row.rel_path)) return error.DuplicateManifestEntry;
        }
        try out.append(allocator, row);
    }
    return out.toOwnedSlice(allocator);
}

/// Look up `target_rel_path`'s declared `UnitMathMode` in `manifest` (comptime- and runtime-safe).
/// Validates every row in `manifest` and fails closed on duplicates or missing entry.
pub fn lookupMathMode(manifest: []const u8, target_rel_path: []const u8) ParseError!UnitMathMode {
    if (@inComptime()) @setEvalBranchQuota(@max(10_000, manifest.len * 32));
    var found: ?UnitMathMode = null;
    var it = Iterator.init(manifest);
    while (try it.next()) |row| {
        if (std.mem.eql(u8, row.rel_path, target_rel_path)) {
            if (found != null) return error.DuplicateManifestEntry;
            found = row.math_mode;
        }
    }
    return found orelse error.MissingManifestEntry;
}

test "backends_tsv: parses valid rows, comments, and fails closed on malformed/duplicate/invalid input" {
    const sample =
        "# comment\n" ++
        "\n" ++
        "kernels/a.qk.hpp\tmetal,cuda,hip,rdna4_hsa\tprecise\n" ++
        "kernels/b.qk.hpp\tmetal\tmlx_safe\n";
    const rows = try parseAllAlloc(std.testing.allocator, sample);
    defer std.testing.allocator.free(rows);
    try std.testing.expectEqual(@as(usize, 2), rows.len);
    try std.testing.expectEqualStrings("kernels/a.qk.hpp", rows[0].rel_path);
    try std.testing.expect(rows[0].backends.eql(BackendMask.all()));
    try std.testing.expectEqual(UnitMathMode.precise, rows[0].math_mode);
    try std.testing.expectEqualStrings("kernels/b.qk.hpp", rows[1].rel_path);
    try std.testing.expect(rows[1].backends.isMetalOnly());
    try std.testing.expectEqual(UnitMathMode.mlx_safe, rows[1].math_mode);

    try std.testing.expectEqual(UnitMathMode.precise, try lookupMathMode(sample, "kernels/a.qk.hpp"));
    try std.testing.expectEqual(UnitMathMode.mlx_safe, try lookupMathMode(sample, "kernels/b.qk.hpp"));

    try std.testing.expectError(error.MalformedManifest, lookupMathMode("kernels/a.qk.hpp\tmetal\n", "kernels/a.qk.hpp"));
    try std.testing.expectError(error.MalformedManifest, lookupMathMode("kernels/a.qk.hpp\tmetal\tprecise\textra\n", "kernels/a.qk.hpp"));
    try std.testing.expectError(error.UnknownBackendToken, lookupMathMode("kernels/a.qk.hpp\tvulkan\tprecise\n", "kernels/a.qk.hpp"));
    try std.testing.expectError(error.DuplicateBackendToken, lookupMathMode("kernels/a.qk.hpp\tmetal,metal\tprecise\n", "kernels/a.qk.hpp"));
    try std.testing.expectError(error.UnknownMathMode, lookupMathMode("kernels/a.qk.hpp\tmetal\tfast\n", "kernels/a.qk.hpp"));
    try std.testing.expectError(error.NonMetalMlxSafe, lookupMathMode("kernels/a.qk.hpp\tmetal,cuda\tmlx_safe\n", "kernels/a.qk.hpp"));
    try std.testing.expectError(
        error.DuplicateManifestEntry,
        parseAllAlloc(std.testing.allocator, "kernels/a.qk.hpp\tmetal\tprecise\nkernels/a.qk.hpp\tmetal\tprecise\n"),
    );
    try std.testing.expectError(error.MissingManifestEntry, lookupMathMode("kernels/a.qk.hpp\tmetal\tprecise\n", "kernels/b.qk.hpp"));
}
