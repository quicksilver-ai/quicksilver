// SPDX-License-Identifier: Apache-2.0
//! Single-owner parser for per-unit `<kernel>.unit` metadata files (#1424).
//!
//! Each standalone kernel under `packages/groups/` owns one sibling `.unit` file
//! holding its backends, math modes, optional `metal_units` metadata (`id`,
//! `metal_std`, `source`, `entries`, `headers`), and any `bf16_fptrunc` allowlist
//! rows. A wildcard-only `.unit` file (`wildcard_unit = ...`) outside `kernels/`
//! holds allowlist rows for generated units (e.g., `*_metal.metal`).
//!
//! Used by both `scripts/metal_flatten.zig` (build-time list generation) and
//! `packages/groups/kernel_groups_check.zig` (R2/R2b/R3 invariant enforcement).

const std = @import("std");
const btsv = @import("backends_tsv.zig");

pub const Bf16AllowRow = struct {
    kernel: []const u8,
    category: []const u8,
    ref: []const u8,
};

pub const UnitFile = struct {
    wildcard_unit: ?[]const u8 = null,
    backends_raw: []const u8 = "",
    backends: btsv.BackendMask = .{},
    /// First mode in `modes` (`precise` or `mlx_safe`), used for `backends.tsv` and R2b.
    primary_mode: btsv.UnitMathMode = .precise,
    /// Full list of Metal math modes (`precise|mlx_safe`, optional `fast`, optional `mlx_stock`).
    modes: [][]const u8 = &.{},
    id: ?[]const u8 = null,
    metal_std: ?[]const u8 = null,
    source: ?[]const u8 = null,
    entries: ?[]const u8 = null,
    headers: ?[]const u8 = null,
    bf16_rows: []Bf16AllowRow = &.{},

    pub fn deinit(self: *UnitFile, a: std.mem.Allocator) void {
        if (self.modes.len > 0) a.free(self.modes);
        if (self.bf16_rows.len > 0) a.free(self.bf16_rows);
    }

    pub fn isMetalUnit(self: *const UnitFile) bool {
        return self.id != null;
    }

    pub fn isFlattenSource(self: *const UnitFile) bool {
        return if (self.source) |s| std.mem.eql(u8, s, "flatten") else false;
    }
};

pub const ParseError = error{
    MalformedUnitFile,
    DuplicateKey,
    UnknownKey,
    MissingRequiredKey,
    InvalidIdentifier,
    InvalidMetalStd,
    InvalidModes,
    InvalidBf16AllowRow,
    InvalidWildcardUnit,
    OutOfMemory,
} || btsv.ParseError;

fn isValidIdent(s: []const u8) bool {
    if (s.len == 0 or std.ascii.isDigit(s[0])) return false;
    for (s) |c| {
        if (!(std.ascii.isAlphanumeric(c) or c == '_')) return false;
    }
    return true;
}

fn isValidIssueRef(s: []const u8) bool {
    if (s.len < 2 or s[0] != '#' or s[1] == '0') return false;
    for (s[1..]) |c| {
        if (!std.ascii.isDigit(c)) return false;
    }
    return true;
}

fn parseBf16Row(val: []const u8) ParseError!Bf16AllowRow {
    var it = std.mem.tokenizeAny(u8, val, " \t");
    const kernel = it.next() orelse return error.InvalidBf16AllowRow;
    const category = it.next() orelse return error.InvalidBf16AllowRow;
    const ref = it.next() orelse return error.InvalidBf16AllowRow;
    if (it.next() != null) return error.InvalidBf16AllowRow;

    if (std.mem.eql(u8, category, "stock_converts")) {
        if (std.mem.eql(u8, ref, "-") or std.mem.startsWith(u8, ref, "#")) return error.InvalidBf16AllowRow;
    } else if (std.mem.eql(u8, category, "native_only")) {
        if (!std.mem.eql(u8, ref, "-")) return error.InvalidBf16AllowRow;
    } else if (std.mem.eql(u8, category, "to_be_replaced")) {
        if (!isValidIssueRef(ref)) return error.InvalidBf16AllowRow;
    } else {
        return error.InvalidBf16AllowRow;
    }
    return .{ .kernel = kernel, .category = category, .ref = ref };
}

/// Parse one `.unit` file. Returned string slices borrow from `bytes`.
pub fn parse(a: std.mem.Allocator, bytes: []const u8) ParseError!UnitFile {
    if (std.mem.indexOfScalar(u8, bytes, '\r') != null) return error.MalformedUnitFile;

    var out: UnitFile = .{};
    var modes_list: std.ArrayListUnmanaged([]const u8) = .empty;
    errdefer modes_list.deinit(a);
    var bf16_list: std.ArrayListUnmanaged(Bf16AllowRow) = .empty;
    errdefer bf16_list.deinit(a);

    var saw_backends = false;
    var saw_modes = false;

    var lines = std.mem.splitScalar(u8, bytes, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t");
        if (line.len == 0 or line[0] == '#') continue;

        const eq = std.mem.indexOfScalar(u8, line, '=') orelse return error.MalformedUnitFile;
        const key = std.mem.trim(u8, line[0..eq], " \t");
        const val = std.mem.trim(u8, line[eq + 1 ..], " \t");
        if (key.len == 0 or val.len == 0) return error.MalformedUnitFile;

        if (std.mem.eql(u8, key, "wildcard_unit")) {
            if (out.wildcard_unit != null) return error.DuplicateKey;
            out.wildcard_unit = val;
        } else if (std.mem.eql(u8, key, "backends")) {
            if (saw_backends) return error.DuplicateKey;
            saw_backends = true;
            out.backends_raw = val;
            out.backends = try btsv.parseBackendList(val);
        } else if (std.mem.eql(u8, key, "modes")) {
            if (saw_modes) return error.DuplicateKey;
            saw_modes = true;
            var toks = std.mem.splitScalar(u8, val, ',');
            while (toks.next()) |raw_tok| {
                const tok = std.mem.trim(u8, raw_tok, " \t");
                if (tok.len == 0) return error.InvalidModes;
                try modes_list.append(a, tok);
            }
            if (modes_list.items.len == 0) return error.InvalidModes;
        } else if (std.mem.eql(u8, key, "id")) {
            if (out.id != null) return error.DuplicateKey;
            if (!isValidIdent(val)) return error.InvalidIdentifier;
            out.id = val;
        } else if (std.mem.eql(u8, key, "metal_std")) {
            if (out.metal_std != null) return error.DuplicateKey;
            if (!std.mem.eql(u8, val, "metal3_2") and !std.mem.eql(u8, val, "metal4_0")) {
                return error.InvalidMetalStd;
            }
            out.metal_std = val;
        } else if (std.mem.eql(u8, key, "source")) {
            if (out.source != null) return error.DuplicateKey;
            out.source = val;
        } else if (std.mem.eql(u8, key, "entries")) {
            if (out.entries != null) return error.DuplicateKey;
            out.entries = val;
        } else if (std.mem.eql(u8, key, "headers")) {
            if (out.headers != null) return error.DuplicateKey;
            out.headers = val;
        } else if (std.mem.eql(u8, key, "bf16_fptrunc")) {
            try bf16_list.append(a, try parseBf16Row(val));
        } else {
            return error.UnknownKey;
        }
    }

    // Validate wildcard-only unit file vs real kernel unit file.
    if (out.wildcard_unit != null) {
        if (saw_backends or saw_modes or out.id != null or out.metal_std != null or
            out.source != null or out.entries != null or out.headers != null or bf16_list.items.len == 0)
        {
            return error.InvalidWildcardUnit;
        }
        out.bf16_rows = try bf16_list.toOwnedSlice(a);
        return out;
    }

    if (!saw_backends or !saw_modes) return error.MissingRequiredKey;

    // Validate modes[0] in {precise, mlx_safe}, optional fast, optional mlx_stock.
    const m0 = modes_list.items[0];
    if (std.mem.eql(u8, m0, "precise")) {
        out.primary_mode = .precise;
    } else if (std.mem.eql(u8, m0, "mlx_safe")) {
        out.primary_mode = .mlx_safe;
        if (!out.backends.isMetalOnly()) return error.NonMetalMlxSafe;
    } else {
        return error.UnknownMathMode;
    }

    var next: usize = 1;
    if (next < modes_list.items.len and std.mem.eql(u8, modes_list.items[next], "fast")) next += 1;
    if (next < modes_list.items.len and std.mem.eql(u8, modes_list.items[next], "mlx_stock")) next += 1;
    if (next != modes_list.items.len) return error.InvalidModes;
    if (modes_list.items.len > 1 and !out.backends.metal) return error.InvalidModes;

    if (out.id != null) {
        if (out.metal_std == null or out.source == null) return error.MissingRequiredKey;
        if (!out.backends.metal) return error.InvalidModes;
    } else {
        if (out.metal_std != null or out.source != null or out.entries != null or out.headers != null) {
            return error.MissingRequiredKey;
        }
    }

    // Disallow mixing `*` and explicit kernels in bf16_fptrunc rows for the same unit.
    var has_star = false;
    for (bf16_list.items) |r| {
        if (std.mem.eql(u8, r.kernel, "*")) has_star = true;
    }
    if (has_star and bf16_list.items.len > 1) return error.InvalidBf16AllowRow;
    for (bf16_list.items, 0..) |r, idx| {
        for (bf16_list.items[idx + 1 ..]) |o| {
            if (std.mem.eql(u8, r.kernel, o.kernel)) return error.InvalidBf16AllowRow;
        }
    }

    out.modes = try modes_list.toOwnedSlice(a);
    out.bf16_rows = try bf16_list.toOwnedSlice(a);
    return out;
}

test "unit_file: parses valid kernel unit, wildcard unit, and rejects invalid inputs" {
    const a = std.testing.allocator;
    {
        var u = try parse(a,
            \\# sample unit
            \\id = kg_ops_softmax_mlx
            \\backends = metal
            \\modes = mlx_safe, mlx_stock
            \\metal_std = metal3_2
            \\source = flatten
            \\bf16_fptrunc = * stock_converts block_softmax_bfloat16
            \\
        );
        defer u.deinit(a);
        try std.testing.expectEqualStrings("kg_ops_softmax_mlx", u.id.?);
        try std.testing.expect(u.backends.isMetalOnly());
        try std.testing.expectEqual(btsv.UnitMathMode.mlx_safe, u.primary_mode);
        try std.testing.expectEqual(@as(usize, 2), u.modes.len);
        try std.testing.expectEqualStrings("mlx_stock", u.modes[1]);
        try std.testing.expect(u.isFlattenSource());
        try std.testing.expectEqual(@as(usize, 1), u.bf16_rows.len);
    }
    {
        var w = try parse(a,
            \\wildcard_unit = *_metal.metal
            \\bf16_fptrunc = qs_fus__* native_only -
            \\
        );
        defer w.deinit(a);
        try std.testing.expectEqualStrings("*_metal.metal", w.wildcard_unit.?);
        try std.testing.expectEqual(@as(usize, 1), w.bf16_rows.len);
    }
    try std.testing.expectError(error.NonMetalMlxSafe, parse(a, "backends = metal,cuda\nmodes = mlx_safe\n"));
    try std.testing.expectError(error.InvalidModes, parse(a, "backends = metal\nmodes = mlx_stock\n"));
    try std.testing.expectError(error.MissingRequiredKey, parse(a, "id = foo\nbackends = metal\nmodes = precise\n"));
    try std.testing.expectError(error.UnknownKey, parse(a, "backends = metal\nmodes = precise\nbogus = 1\n"));
    try std.testing.expectError(
        error.InvalidBf16AllowRow,
        parse(a, "backends = metal\nmodes = precise\nbf16_fptrunc = * native_only -\nbf16_fptrunc = foo native_only -\n"),
    );
}
