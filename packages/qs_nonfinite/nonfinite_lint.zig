// SPDX-License-Identifier: Apache-2.0
//! Reusable static source-lint scanner and single-owner header export for
//! Quicksilver kernel non-finite propagation (`packages/qs_nonfinite/qs_nonfinite.h`).
//!
//! Enforces the kernel non-finite invariant statically over the C/C++/MSL
//! line-spliced, comment-stripped, `#define`-aware token stream:
//! raw `max`, `min`, `fmax`, `fmin`, `clamp`, `isnan`, `isfinite`, `simd_max`,
//! and `simd_min` calls (bare or namespace-qualified, e.g. `metal::max`,
//! `metal::fast::max`, `metal::clamp`, `metal::isnan`, `metal::simd_max`) are
//! refused outside an explicit, monotonically shrinking allowlist.
//!
//! Zero external dependencies (`std` only) so `quicksilver` (`kernel-groups-check` R6),
//! `turbonax` (`turbonax_air_check`), and `qwen4` (`qwen4_air_check`) share one
//! authoritative scanner and one authoritative header (`QS_NONFINITE_HEADER`).

const std = @import("std");

pub const QS_NONFINITE_HEADER_PATH: []const u8 = "packages/qs_nonfinite/qs_nonfinite.h";
pub const INCLUDE_MARKER: []const u8 = "#include \"qs_nonfinite.h\"";
pub const REQUIRE_MARKER: []const u8 = "// QS_REQUIRES: qs_nonfinite.h";

pub const UnsafeKind = enum {
    max,
    min,
    fmax,
    fmin,
    clamp,
    isnan,
    isfinite,
    simd_max,
    simd_min,
};

pub const AllowlistEntry = struct {
    rel_path: []const u8,
    max_calls: usize,
    reason: []const u8,
};

pub const ScanResult = struct {
    total: usize = 0,
    by_kind: [@typeInfo(UnsafeKind).@"enum".field_names.len]usize = @splat(0),
    first_line: u32 = 0,
    first_kind: UnsafeKind = .max,
    first_ident_buf: [64]u8 = undefined,
    first_ident_len: usize = 0,

    pub fn firstIdent(self: *const ScanResult) []const u8 {
        return self.first_ident_buf[0..self.first_ident_len];
    }

    pub fn countOf(self: *const ScanResult, kind: UnsafeKind) usize {
        return self.by_kind[@intFromEnum(kind)];
    }

    fn record(self: *ScanResult, line: u32, ident: []const u8, kind: UnsafeKind) void {
        if (self.total == 0) {
            self.first_line = line;
            self.first_kind = kind;
            const n = @min(ident.len, self.first_ident_buf.len);
            @memcpy(self.first_ident_buf[0..n], ident[0..n]);
            self.first_ident_len = n;
        }
        self.total += 1;
        self.by_kind[@intFromEnum(kind)] += 1;
    }
};

pub const FileVerdict = union(enum) {
    skipped_owner_header,
    ok: struct {
        count: usize,
        allowlist_idx: ?usize,
    },
    exceeded_allowlist: struct {
        rel_path: []const u8,
        observed: usize,
        allowed: usize,
        allowlist_idx: usize,
        scan: ScanResult,
    },
    stale_allowlist: struct {
        rel_path: []const u8,
        observed: usize,
        allowed: usize,
        allowlist_idx: usize,
    },
    unallowlisted: struct {
        rel_path: []const u8,
        scan: ScanResult,
    },
};

pub fn isKernelSourcePath(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".qkh.hpp") or
        std.mem.endsWith(u8, name, ".qk.hpp") or
        std.mem.endsWith(u8, name, ".metal") or
        std.mem.endsWith(u8, name, ".h") or
        std.mem.endsWith(u8, name, ".hpp");
}

pub fn isSkippedOwnerHeader(rel_path: []const u8) bool {
    return std.mem.eql(u8, rel_path, QS_NONFINITE_HEADER_PATH);
}

fn isIdentStart(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or c == '_';
}

fn isIdentCont(c: u8) bool {
    return isIdentStart(c) or (c >= '0' and c <= '9');
}

pub fn classifyUnsafeIdent(ident: []const u8) ?UnsafeKind {
    // Raw Metal / C / C++ primitives and NaN-dropping `qs_kernel.h` wrappers.
    if (std.mem.eql(u8, ident, "max") or
        std.mem.eql(u8, ident, "qs_max_f32"))
    {
        return .max;
    }
    if (std.mem.eql(u8, ident, "min") or
        std.mem.eql(u8, ident, "qs_min_f32"))
    {
        return .min;
    }
    if (std.mem.eql(u8, ident, "fmax") or
        std.mem.eql(u8, ident, "fmaxf") or
        std.mem.eql(u8, ident, "qs_fmax"))
    {
        return .fmax;
    }
    if (std.mem.eql(u8, ident, "fmin") or
        std.mem.eql(u8, ident, "fminf") or
        std.mem.eql(u8, ident, "qs_fmin"))
    {
        return .fmin;
    }
    if (std.mem.eql(u8, ident, "clamp") or
        std.mem.eql(u8, ident, "qs_clamp_f32"))
    {
        return .clamp;
    }
    if (std.mem.eql(u8, ident, "isnan")) return .isnan;
    if (std.mem.eql(u8, ident, "isfinite") or
        std.mem.eql(u8, ident, "isfinite_f32"))
    {
        return .isfinite;
    }
    if (std.mem.eql(u8, ident, "simd_max") or
        std.mem.eql(u8, ident, "qs_simd_max_fast") or
        std.mem.eql(u8, ident, "QS_SIMD_MAX") or
        std.mem.eql(u8, ident, "qs_simd32_max_precise") or
        std.mem.eql(u8, ident, "qs_simd_max_wave"))
    {
        return .simd_max;
    }
    if (std.mem.eql(u8, ident, "simd_min") or
        std.mem.eql(u8, ident, "qs_simd_min_fast") or
        std.mem.eql(u8, ident, "QS_SIMD_MIN") or
        std.mem.eql(u8, ident, "qs_simd32_min_precise") or
        std.mem.eql(u8, ident, "qs_simd_min_wave"))
    {
        return .simd_min;
    }
    return null;
}

fn isExprKeyword(tok: []const u8) bool {
    return std.mem.eql(u8, tok, "return") or
        std.mem.eql(u8, tok, "else") or
        std.mem.eql(u8, tok, "case") or
        std.mem.eql(u8, tok, "throw") or
        std.mem.eql(u8, tok, "and") or
        std.mem.eql(u8, tok, "or") or
        std.mem.eql(u8, tok, "not") or
        std.mem.eql(u8, tok, "xor");
}

const CppTokenKind = enum {
    hash_bol,
    newline,
    ident,
    lparen,
    rparen,
    scope_op,
    member_op,
    rangle,
    punct,
};

const CppToken = struct {
    kind: CppTokenKind,
    text: []const u8,
    line: u32,
    adjacent_to_prev: bool,
};

const SplicedSource = struct {
    bytes: []u8,
    lines: []u32,

    fn deinit(self: *SplicedSource, a: std.mem.Allocator) void {
        a.free(self.bytes);
        a.free(self.lines);
    }
};

/// C/C++ translation phase 2: fold physical line splices (`\` + `\r?\n`) while
/// preserving exact 1-based physical line numbers for diagnostics.
fn spliceCppLines(a: std.mem.Allocator, raw: []const u8) !SplicedSource {
    var out_bytes: std.ArrayList(u8) = .empty;
    errdefer out_bytes.deinit(a);
    var out_lines: std.ArrayList(u32) = .empty;
    errdefer out_lines.deinit(a);
    try out_bytes.ensureTotalCapacity(a, raw.len);
    try out_lines.ensureTotalCapacity(a, raw.len);

    var i: usize = 0;
    var line: u32 = 1;
    while (i < raw.len) {
        if (raw[i] == '\\' and i + 1 < raw.len and raw[i + 1] == '\n') {
            line += 1;
            i += 2;
            continue;
        }
        if (raw[i] == '\\' and i + 2 < raw.len and raw[i + 1] == '\r' and raw[i + 2] == '\n') {
            line += 1;
            i += 3;
            continue;
        }
        try out_bytes.append(a, raw[i]);
        try out_lines.append(a, line);
        if (raw[i] == '\n') line += 1;
        i += 1;
    }
    return .{
        .bytes = try out_bytes.toOwnedSlice(a),
        .lines = try out_lines.toOwnedSlice(a),
    };
}

/// C/C++ translation phase 3: strip comments and string/char literals and emit a
/// flat token stream so call detection never depends on whitespace/comment layout.
fn tokenizeCpp(a: std.mem.Allocator, bytes: []const u8, lines: []const u32) ![]CppToken {
    var toks: std.ArrayList(CppToken) = .empty;
    errdefer toks.deinit(a);

    var i: usize = 0;
    var at_bol = true;
    var saw_sep = true;
    while (i < bytes.len) {
        const c = bytes[i];
        const ln = lines[i];
        if (c == '\n') {
            try toks.append(a, .{ .kind = .newline, .text = bytes[i .. i + 1], .line = ln, .adjacent_to_prev = false });
            at_bol = true;
            saw_sep = true;
            i += 1;
            continue;
        }
        if (c == ' ' or c == '\t' or c == '\r') {
            saw_sep = true;
            i += 1;
            continue;
        }
        // Line comment.
        if (c == '/' and i + 1 < bytes.len and bytes[i + 1] == '/') {
            saw_sep = true;
            i += 2;
            while (i < bytes.len and bytes[i] != '\n') : (i += 1) {}
            continue;
        }
        // Block comment.
        if (c == '/' and i + 1 < bytes.len and bytes[i + 1] == '*') {
            saw_sep = true;
            i += 2;
            while (i + 1 < bytes.len) : (i += 1) {
                if (bytes[i] == '*' and bytes[i + 1] == '/') {
                    i += 2;
                    break;
                }
            } else {
                i = bytes.len;
            }
            continue;
        }
        // String or char literal.
        if (c == '"' or c == '\'') {
            const quote = c;
            const start = i;
            i += 1;
            while (i < bytes.len) {
                if (bytes[i] == '\\' and i + 1 < bytes.len) {
                    i += 2;
                    continue;
                }
                if (bytes[i] == quote) {
                    i += 1;
                    break;
                }
                i += 1;
            }
            try toks.append(a, .{ .kind = .punct, .text = bytes[start..i], .line = ln, .adjacent_to_prev = !saw_sep });
            at_bol = false;
            saw_sep = false;
            continue;
        }
        if (at_bol and c == '#') {
            try toks.append(a, .{ .kind = .hash_bol, .text = bytes[i .. i + 1], .line = ln, .adjacent_to_prev = false });
            at_bol = false;
            saw_sep = false;
            i += 1;
            continue;
        }
        if (c == ':' and i + 1 < bytes.len and bytes[i + 1] == ':') {
            try toks.append(a, .{ .kind = .scope_op, .text = bytes[i .. i + 2], .line = ln, .adjacent_to_prev = !saw_sep });
            at_bol = false;
            saw_sep = false;
            i += 2;
            continue;
        }
        if (c == '.') {
            try toks.append(a, .{ .kind = .member_op, .text = bytes[i .. i + 1], .line = ln, .adjacent_to_prev = !saw_sep });
            at_bol = false;
            saw_sep = false;
            i += 1;
            continue;
        }
        if (c == '-' and i + 1 < bytes.len and bytes[i + 1] == '>') {
            try toks.append(a, .{ .kind = .member_op, .text = bytes[i .. i + 2], .line = ln, .adjacent_to_prev = !saw_sep });
            at_bol = false;
            saw_sep = false;
            i += 2;
            continue;
        }
        if (c == '(') {
            try toks.append(a, .{ .kind = .lparen, .text = bytes[i .. i + 1], .line = ln, .adjacent_to_prev = !saw_sep });
            at_bol = false;
            saw_sep = false;
            i += 1;
            continue;
        }
        if (c == ')') {
            try toks.append(a, .{ .kind = .rparen, .text = bytes[i .. i + 1], .line = ln, .adjacent_to_prev = !saw_sep });
            at_bol = false;
            saw_sep = false;
            i += 1;
            continue;
        }
        if (c == '>') {
            try toks.append(a, .{ .kind = .rangle, .text = bytes[i .. i + 1], .line = ln, .adjacent_to_prev = !saw_sep });
            at_bol = false;
            saw_sep = false;
            i += 1;
            continue;
        }
        if (isIdentStart(c)) {
            const start = i;
            i += 1;
            while (i < bytes.len and isIdentCont(bytes[i])) : (i += 1) {}
            try toks.append(a, .{ .kind = .ident, .text = bytes[start..i], .line = ln, .adjacent_to_prev = !saw_sep });
            at_bol = false;
            saw_sep = false;
            continue;
        }
        try toks.append(a, .{ .kind = .punct, .text = bytes[i .. i + 1], .line = ln, .adjacent_to_prev = !saw_sep });
        at_bol = false;
        saw_sep = false;
        i += 1;
    }
    return toks.toOwnedSlice(a);
}

fn nextSignificantToken(tokens: []const CppToken, start: usize) ?usize {
    var j = start;
    while (j < tokens.len) : (j += 1) {
        if (tokens[j].kind != .newline) return j;
    }
    return null;
}

/// Returns the `UnsafeKind` if `body` is a pure scope-qualified reference to a
/// banned identifier or an existing macro alias (e.g. `max`, `metal::max`,
/// `metal::fast::min`, `MYMAX`).
fn classifyMacroAliasBody(
    body: []const CppToken,
    aliases: *const std.StringHashMap(UnsafeKind),
) ?UnsafeKind {
    if (body.len == 0) return null;
    const last = body[body.len - 1];
    if (last.kind != .ident) return null;
    const kind = classifyUnsafeIdent(last.text) orelse aliases.get(last.text) orelse return null;
    for (body[0 .. body.len - 1]) |tok| {
        if (tok.kind != .ident and tok.kind != .scope_op) return null;
    }
    return kind;
}

fn scanTokens(
    tokens: []const CppToken,
    aliases: *const std.StringHashMap(UnsafeKind),
    result: *ScanResult,
    is_macro_body: bool,
) void {
    var prev_was_type_ident = false;
    var prev_was_member_op = false;
    var prev_was_scope_op = false;
    var prev_was_rangle = false;
    var prev_was_template_scope_op = false;

    for (tokens, 0..) |tok, idx| {
        switch (tok.kind) {
            .newline => continue,
            .scope_op => {
                prev_was_template_scope_op = prev_was_rangle;
                prev_was_scope_op = true;
                prev_was_member_op = false;
                prev_was_type_ident = false;
                prev_was_rangle = false;
            },
            .member_op => {
                prev_was_member_op = true;
                prev_was_scope_op = false;
                prev_was_template_scope_op = false;
                prev_was_type_ident = false;
                prev_was_rangle = false;
            },
            .rangle => {
                prev_was_rangle = true;
                prev_was_member_op = false;
                prev_was_scope_op = false;
                prev_was_template_scope_op = false;
                prev_was_type_ident = false;
            },
            .ident => {
                const nxt = nextSignificantToken(tokens, idx + 1);
                const is_call_paren = nxt != null and tokens[nxt.?].kind == .lparen;
                const followed_by_scope = nxt != null and tokens[nxt.?].kind == .scope_op;
                const is_decl = !is_macro_body and prev_was_type_ident and !prev_was_scope_op;
                // Exclude template-id static methods such as `metal::numeric_limits<float>::max()`.
                if (is_call_paren and !prev_was_member_op and !prev_was_template_scope_op and !is_decl) {
                    if (classifyUnsafeIdent(tok.text) orelse aliases.get(tok.text)) |kind| {
                        result.record(tok.line, tok.text, kind);
                    }
                }
                prev_was_type_ident = !followed_by_scope and !is_call_paren and !isExprKeyword(tok.text);
                prev_was_member_op = false;
                prev_was_scope_op = false;
                prev_was_template_scope_op = false;
                prev_was_rangle = false;
            },
            .lparen, .rparen, .punct, .hash_bol => {
                prev_was_type_ident = false;
                prev_was_member_op = false;
                prev_was_scope_op = false;
                prev_was_template_scope_op = false;
                prev_was_rangle = false;
            },
        }
    }
}

/// Scan C++/MSL source over its line-spliced, comment-stripped, `#define`-aware
/// token stream for banned non-finite-unsafe calls (`max`/`min`/`fmax`/`fmin`/
/// `clamp`/`isnan`/`isfinite`/`simd_max`/`simd_min`).
pub fn scanSource(a: std.mem.Allocator, bytes: []const u8) !ScanResult {
    var spliced = try spliceCppLines(a, bytes);
    defer spliced.deinit(a);
    const tokens = try tokenizeCpp(a, spliced.bytes, spliced.lines);
    defer a.free(tokens);

    var aliases = std.StringHashMap(UnsafeKind).init(a);
    defer aliases.deinit();

    var result: ScanResult = .{};
    var i: usize = 0;
    while (i < tokens.len) {
        if (tokens[i].kind == .hash_bol) {
            var end_i = i + 1;
            while (end_i < tokens.len and tokens[end_i].kind != .newline) : (end_i += 1) {}
            const dir = tokens[i + 1 .. end_i];
            if (dir.len >= 2 and dir[0].kind == .ident and std.mem.eql(u8, dir[0].text, "define") and dir[1].kind == .ident) {
                const macro_name = dir[1].text;
                if (dir.len >= 3 and dir[2].kind == .lparen and dir[2].adjacent_to_prev) {
                    var p_idx: usize = 3;
                    while (p_idx < dir.len and dir[p_idx].kind != .rparen) : (p_idx += 1) {}
                    const body = if (p_idx < dir.len) dir[p_idx + 1 ..] else dir[dir.len..];
                    _ = aliases.remove(macro_name);
                    scanTokens(body, &aliases, &result, true);
                } else {
                    const body = dir[2..];
                    scanTokens(body, &aliases, &result, true);
                    if (classifyMacroAliasBody(body, &aliases)) |alias_kind| {
                        try aliases.put(macro_name, alias_kind);
                    } else {
                        _ = aliases.remove(macro_name);
                    }
                }
            } else if (dir.len >= 2 and dir[0].kind == .ident and std.mem.eql(u8, dir[0].text, "undef") and dir[1].kind == .ident) {
                _ = aliases.remove(dir[1].text);
            }
            i = if (end_i < tokens.len) end_i + 1 else tokens.len;
            continue;
        }
        var span_end = i;
        while (span_end < tokens.len and tokens[span_end].kind != .hash_bol) : (span_end += 1) {}
        scanTokens(tokens[i..span_end], &aliases, &result, false);
        i = span_end;
    }
    return result;
}

/// Evaluate a single kernel file against an explicit shrinking allowlist.
pub fn checkFile(
    a: std.mem.Allocator,
    rel_path: []const u8,
    bytes: []const u8,
    allowlist: []const AllowlistEntry,
    check_stale: bool,
) !FileVerdict {
    if (isSkippedOwnerHeader(rel_path)) return .skipped_owner_header;

    const scan = try scanSource(a, bytes);
    for (allowlist, 0..) |entry, idx| {
        if (std.mem.eql(u8, entry.rel_path, rel_path)) {
            if (scan.total > entry.max_calls) {
                return .{ .exceeded_allowlist = .{
                    .rel_path = rel_path,
                    .observed = scan.total,
                    .allowed = entry.max_calls,
                    .allowlist_idx = idx,
                    .scan = scan,
                } };
            }
            if (check_stale and scan.total < entry.max_calls) {
                return .{ .stale_allowlist = .{
                    .rel_path = rel_path,
                    .observed = scan.total,
                    .allowed = entry.max_calls,
                    .allowlist_idx = idx,
                } };
            }
            return .{ .ok = .{ .count = scan.total, .allowlist_idx = idx } };
        }
    }
    if (scan.total > 0) {
        return .{ .unallowlisted = .{
            .rel_path = rel_path,
            .scan = scan,
        } };
    }
    return .{ .ok = .{ .count = 0, .allowlist_idx = null } };
}

test "nonfinite_lint: rejects every banned primitive (qualified, bare, macro, spliced)" {
    const a = std.testing.allocator;
    const cases = [_]struct { src: []const u8, kind: UnsafeKind }{
        .{ .src = "kernel void k() { float y = metal::max(a, b); }\n", .kind = .max },
        .{ .src = "kernel void k() { float y = metal::min(a, b); }\n", .kind = .min },
        .{ .src = "kernel void k() { float y = metal::fmax(a, b); }\n", .kind = .fmax },
        .{ .src = "kernel void k() { float y = metal::fmin(a, b); }\n", .kind = .fmin },
        .{ .src = "kernel void k() { float y = metal::fast::max(a, b); }\n", .kind = .max },
        .{ .src = "kernel void k() { float y = metal::fast::min(a, b); }\n", .kind = .min },
        .{ .src = "kernel void k() { float y = metal::precise::max(a, b); }\n", .kind = .max },
        .{ .src = "kernel void k() { float y = metal::clamp(x, 0.0f, 1.0f); }\n", .kind = .clamp },
        .{ .src = "kernel void k() { bool b = metal::isnan(x); }\n", .kind = .isnan },
        .{ .src = "kernel void k() { bool b = metal::isfinite(x); }\n", .kind = .isfinite },
        .{ .src = "kernel void k() { float y = metal::simd_max(x); }\n", .kind = .simd_max },
        .{ .src = "kernel void k() { float y = metal::simd_min(x); }\n", .kind = .simd_min },
        .{ .src = "kernel void k() { float y = max(a, b); }\n", .kind = .max },
        .{ .src = "kernel void k() { float y = min(a, b); }\n", .kind = .min },
        .{ .src = "kernel void k() { float y = fmax(a, b); }\n", .kind = .fmax },
        .{ .src = "kernel void k() { float y = fmin(a, b); }\n", .kind = .fmin },
        .{ .src = "kernel void k() { float y = clamp(x, 0.0f, 1.0f); }\n", .kind = .clamp },
        .{ .src = "kernel void k() { bool b = isnan(x); }\n", .kind = .isnan },
        .{ .src = "kernel void k() { bool b = isfinite(x); }\n", .kind = .isfinite },
        .{ .src = "kernel void k() { float y = simd_max(x); }\n", .kind = .simd_max },
        .{ .src = "kernel void k() { float y = simd_min(x); }\n", .kind = .simd_min },
        .{ .src = "#define MYMAX metal::max\nkernel void k() { float y = MYMAX(a, b); }\n", .kind = .max },
        .{ .src = "#define CLAMP_X(x) clamp(x, 0.0f, 1.0f)\nkernel void k() { float y = CLAMP_X(v); }\n", .kind = .clamp },
        .{ .src = "kernel void k() { float y = metal::max /* split */ (a, b); }\n", .kind = .max },
        .{ .src = "kernel void k() { float y = ma\\\nx(a, b); }\n", .kind = .max },
        // One negative case per banned NaN-dropping `qs_kernel.h` wrapper:
        .{ .src = "kernel void k() { float y = qs_fmax(a, b); }\n", .kind = .fmax },
        .{ .src = "kernel void k() { float y = qs_fmin(a, b); }\n", .kind = .fmin },
        .{ .src = "kernel void k() { float y = qs_max_f32(a, b); }\n", .kind = .max },
        .{ .src = "kernel void k() { float y = qs_min_f32(a, b); }\n", .kind = .min },
        .{ .src = "kernel void k() { float y = qs_clamp_f32(x, 0.0f, 1.0f); }\n", .kind = .clamp },
        .{ .src = "kernel void k() { float y = qs_simd_max_fast(x); }\n", .kind = .simd_max },
        .{ .src = "kernel void k() { float y = qs_simd_min_fast(x); }\n", .kind = .simd_min },
        .{ .src = "kernel void k() { float y = QS_SIMD_MAX(x); }\n", .kind = .simd_max },
        .{ .src = "kernel void k() { float y = QS_SIMD_MIN(x); }\n", .kind = .simd_min },
        .{ .src = "kernel void k() { float y = qs_simd32_max_precise(x); }\n", .kind = .simd_max },
        .{ .src = "kernel void k() { float y = qs_simd32_min_precise(x); }\n", .kind = .simd_min },
        .{ .src = "kernel void k() { float y = qs_simd_max_wave(x); }\n", .kind = .simd_max },
        .{ .src = "kernel void k() { float y = qs_simd_min_wave(x); }\n", .kind = .simd_min },
        .{ .src = "kernel void k() { bool b = qs_fwht::isfinite_f32(x); }\n", .kind = .isfinite },
    };

    for (cases) |tc| {
        const verdict = try checkFile(a, "groups/test/kernels/bad.qkh.hpp", tc.src, &.{}, true);
        switch (verdict) {
            .unallowlisted => |u| {
                try std.testing.expect(u.scan.total >= 1);
                try std.testing.expectEqual(tc.kind, u.scan.first_kind);
            },
            else => return error.TestUnexpectedResult,
        }
    }
}

test "nonfinite_lint: ignores comments, strings, member ops, declarations, numeric_limits, and qs_nonfinite.h helpers" {
    const a = std.testing.allocator;
    const clean_src =
        \\// comment mentioning metal::max(a, b), clamp(x, 0, 1), isnan(x), isfinite(x), simd_max(v)
        \\/* block comment metal::fmin(a, b) metal::fast::max(a, b) */
        \\#define TEMP_MAX metal::max
        \\#undef TEMP_MAX
        \\float max(float a, float b);
        \\kernel void k(device float* out, float x, float y, uint i, uint n) {
        \\    const char* s = "metal::max(a, b) clamp(x, 0, 1) isnan(x)";
        \\    float neg_inf = -metal::numeric_limits<float>::max();
        \\    int lo_i = std::numeric_limits<int>::min();
        \\    float v = obj.max(x, y) + ptr->min(x, y) + TEMP_MAX(x, y);
        \\    uint idx = qs_min_u32(i, n);
        \\    bool nan_flag = qs_isnan_f32(x) || qs_is_nan_f32(x) || !qs_isfinite(y) || qs_is_nonfinite_f32(y);
        \\    float m = qs_fmax_mlx_ge(qs_fmax_mlx_gt(x, y), qs_max_nan_f32(x, y));
        \\    float mn = qs_fmin_mlx_le(qs_fmin_mlx_lt(x, y), qs_min_nan_f32(x, y));
        \\    float c = qs_clamp_nan_f32(m, -1.0f, 1.0f);
        \\    float r = qs_relu_nan_f32(c);
        \\    float fl = qs_floor_nonfinite_f32(r, 1e-20f);
        \\    float d = qs_safe_div_or_zero_f32(fl, mn);
        \\    float sm = qs_simd_max_nan_f32(qs_simd_min_nan_f32(d));
        \\    float sm2 = qs_simd32_max_mlx_f32(qs_simd32_min_mlx_f32(sm));
        \\    sm2 += qs_floor_scale_f32(qs_simd_absmax_f32(qs_absmax_bits_f32(qs_abs_bits_f32(x), y)), 1e-20f);
        \\    out[idx] = nan_flag ? neg_inf : sm2 + float(lo_i) + v;
        \\}
        \\
    ;
    const verdict = try checkFile(a, "groups/test/kernels/clean.qkh.hpp", clean_src, &.{}, true);
    switch (verdict) {
        .ok => |ok| {
            try std.testing.expectEqual(@as(usize, 0), ok.count);
            try std.testing.expectEqual(@as(?usize, null), ok.allowlist_idx);
        },
        else => return error.TestUnexpectedResult,
    }

    // Owner header itself is explicitly skipped.
    const owner_verdict = try checkFile(
        a,
        QS_NONFINITE_HEADER_PATH,
        "float qs_simd_max_nan_f32(float v) { return metal::simd_max(v); }\n",
        &.{},
        true,
    );
    try std.testing.expectEqual(FileVerdict.skipped_owner_header, owner_verdict);
}

test "nonfinite_lint: shrinking allowlist passes exact match, fails on growth, and fails on stale over-count" {
    const a = std.testing.allocator;
    const src = "kernel void k() { float y = metal::max(a, b) + metal::min(a, b); }\n";
    const rel = "packages/quickgroup-ops/kernels/sample.qkh.hpp";

    // Exact match (2 == 2) passes.
    {
        const allow = [_]AllowlistEntry{.{ .rel_path = rel, .max_calls = 2, .reason = "exact" }};
        const v = try checkFile(a, rel, src, &allow, true);
        switch (v) {
            .ok => |ok| {
                try std.testing.expectEqual(@as(usize, 2), ok.count);
                try std.testing.expectEqual(@as(?usize, 0), ok.allowlist_idx);
            },
            else => return error.TestUnexpectedResult,
        }
    }

    // Exceeding allowlist (2 > 1) fails closed.
    {
        const allow = [_]AllowlistEntry{.{ .rel_path = rel, .max_calls = 1, .reason = "too small" }};
        const v = try checkFile(a, rel, src, &allow, true);
        switch (v) {
            .exceeded_allowlist => |ex| {
                try std.testing.expectEqual(@as(usize, 2), ex.observed);
                try std.testing.expectEqual(@as(usize, 1), ex.allowed);
            },
            else => return error.TestUnexpectedResult,
        }
    }

    // Removing occurrences without shrinking allowlist (2 < 3) fails closed as stale.
    {
        const allow = [_]AllowlistEntry{.{ .rel_path = rel, .max_calls = 3, .reason = "stale" }};
        const v = try checkFile(a, rel, src, &allow, true);
        switch (v) {
            .stale_allowlist => |st| {
                try std.testing.expectEqual(@as(usize, 2), st.observed);
                try std.testing.expectEqual(@as(usize, 3), st.allowed);
            },
            else => return error.TestUnexpectedResult,
        }
    }
}
