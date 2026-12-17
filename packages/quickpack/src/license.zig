//! Mandatory License Compliance, Pinned ScanCode Root-License Identification & Attribution Preservation.
//!
//! Package license determination follows three deterministic rules (no per-file source scanning,
//! no hand-rolled SPDX text matching, no phrase/substring guessing, no 64 KiB truncation):
//!   1. If a standard license file exists at the package root (`LICENSE`, `LICENSE.md`,
//!      `LICENSE.txt`, `COPYING`, `COPYING.md`), it determines the package's license:
//!      identified either by an unambiguous `SPDX-License-Identifier:`-only root file, or by
//!      running the hash-pinned ScanCode Toolkit (`scancode-toolkit-mini==33.0.0`) on that single
//!      file and accepting ONLY a single full-text detection covering the whole file with top
//!      score (`score >= 99.0`, `match_coverage >= 99.0`, `rule_relevance == 100`, no clues, no
//!      `LicenseRef-scancode-*` or `AND`, no uncovered non-copyright lines). Any added clause,
//!      partial match, multiple detections, or missing/failing tool yields `UNKNOWN`.
//!   2. If no standard root license file exists, use the SPDX identifier declared in the
//!      package's manifest (`quickpack.yaml` or `.quickpack-adapted.yaml` `package.license`).
//!   3. If neither exists, the result is `UNKNOWN`.
//!
//! Policy evaluation against `licenses:` / `license_policy:` remains fail-closed by default
//! (`UNKNOWN` fails closed for packages), and root `LICENSE*`/`NOTICE*` attribution is preserved
//! across monorepo subdir extraction and `THIRD_PARTY_NOTICES.md`.

const std = @import("std");
const builtin = @import("builtin");
const yaml = @import("yaml.zig");

const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

extern "c" fn flock(fd: c_int, operation: c_int) c_int;
extern "c" fn rename(from: [*:0]const u8, to: [*:0]const u8) c_int;

/// Hard upper bound for reading a single root license/manifest/notice file without silent truncation.
const MAX_WHOLE_FILE_BYTES: usize = 4 * 1024 * 1024;
const MAX_SCANCODE_JSON_BYTES: usize = 16 * 1024 * 1024;

pub const SCANCODE_VERSION = "33.0.0";
pub const SCANCODE_PIN_SHA256 = "0e361d9ab0fdd7ac52b795b50a93134105431cb48a50a8e7c7ba16f03bfa9781";
pub const SCANCODE_PIN_MARKER = "scancode-toolkit-mini==" ++ SCANCODE_VERSION ++ " sha256=" ++ SCANCODE_PIN_SHA256;
pub const SCANCODE_PIN_REQUIREMENTS = @embedFile("fixtures/scancode-33.0.0-requirements.txt");

pub const LicenseCategory = enum {
    permissive,
    weak_copyleft,
    strong_copyleft,
    proprietary_or_nc,
    unknown_or_missing,

    pub fn asString(self: LicenseCategory) []const u8 {
        return switch (self) {
            .permissive => "permissive",
            .weak_copyleft => "weak_copyleft",
            .strong_copyleft => "strong_copyleft",
            .proprietary_or_nc => "proprietary",
            .unknown_or_missing => "unknown",
        };
    }

    fn restrictivenessRank(self: LicenseCategory) u8 {
        return switch (self) {
            .permissive => 0,
            .weak_copyleft => 1,
            .unknown_or_missing => 2,
            .strong_copyleft => 3,
            .proprietary_or_nc => 4,
        };
    }
};

pub const LicensePolicy = struct {
    check: bool = true,
    allow: std.ArrayListUnmanaged([]u8) = .empty,
    deny: std.ArrayListUnmanaged([]u8) = .empty,
    allow_unknown: bool = false,
    allow_copyleft: bool = false,

    pub fn deinit(self: *LicensePolicy, a: Allocator) void {
        for (self.allow.items) |s| a.free(s);
        self.allow.deinit(a);
        for (self.deny.items) |s| a.free(s);
        self.deny.deinit(a);
    }

    pub fn allowsWildcard(self: *const LicensePolicy) bool {
        for (self.allow.items) |s| {
            if (std.mem.eql(u8, s, "*")) return true;
        }
        return false;
    }

    pub fn parseFromMap(a: Allocator, map: *const yaml.Map) !LicensePolicy {
        var pol: LicensePolicy = .{};
        errdefer pol.deinit(a);

        if (map.get("check")) |ck| {
            if (!ck.isNull()) {
                pol.check = ck.asBool() orelse return error.InvalidLicensePolicy;
            }
        }

        if (map.get("allow")) |av| {
            if (!av.isNull()) {
                const arr = av.asList() orelse return error.InvalidLicensePolicy;
                for (arr) |item| {
                    const s = item.asString() orelse return error.InvalidLicensePolicy;
                    const trimmed = std.mem.trim(u8, s, " \t");
                    if (trimmed.len == 0) return error.InvalidLicensePolicy;
                    const dup = try a.dupe(u8, trimmed);
                    errdefer a.free(dup);
                    try pol.allow.append(a, dup);
                }
            }
        }
        if (map.get("deny")) |dv| {
            if (!dv.isNull()) {
                const arr = dv.asList() orelse return error.InvalidLicensePolicy;
                for (arr) |item| {
                    const s = item.asString() orelse return error.InvalidLicensePolicy;
                    const trimmed = std.mem.trim(u8, s, " \t");
                    if (trimmed.len == 0) return error.InvalidLicensePolicy;
                    const dup = try a.dupe(u8, trimmed);
                    errdefer a.free(dup);
                    try pol.deny.append(a, dup);
                }
            }
        }
        if (map.get("allow_unknown")) |uv| {
            if (!uv.isNull()) {
                pol.allow_unknown = uv.asBool() orelse return error.InvalidLicensePolicy;
            }
        }
        if (map.get("allow_copyleft")) |cv| {
            if (!cv.isNull()) {
                pol.allow_copyleft = cv.asBool() orelse return error.InvalidLicensePolicy;
            }
        }
        return pol;
    }

    pub fn serializeInto(self: *const LicensePolicy, w: *std.Io.Writer, a: Allocator) !void {
        try w.writeAll("\nlicenses:\n");
        if (!self.check) {
            try w.writeAll("  check: false\n");
        }
        if (self.allow_unknown) {
            try w.writeAll("  allow_unknown: true\n");
        }
        if (self.allow_copyleft) {
            try w.writeAll("  allow_copyleft: true\n");
        }
        if (self.allow.items.len > 0) {
            const order = try a.alloc(usize, self.allow.items.len);
            defer a.free(order);
            for (order, 0..) |*slot, i| slot.* = i;
            std.mem.sort(usize, order, self.allow.items, struct {
                fn lessThan(items: []const []u8, x: usize, y: usize) bool {
                    return std.mem.lessThan(u8, items[x], items[y]);
                }
            }.lessThan);
            try w.writeAll("  allow:\n");
            for (order) |idx| {
                try w.writeAll("    - ");
                try yaml.writeYamlString(w, self.allow.items[idx]);
                try w.writeByte('\n');
            }
        }
        if (self.deny.items.len > 0) {
            const order = try a.alloc(usize, self.deny.items.len);
            defer a.free(order);
            for (order, 0..) |*slot, i| slot.* = i;
            std.mem.sort(usize, order, self.deny.items, struct {
                fn lessThan(items: []const []u8, x: usize, y: usize) bool {
                    return std.mem.lessThan(u8, items[x], items[y]);
                }
            }.lessThan);
            try w.writeAll("  deny:\n");
            for (order) |idx| {
                try w.writeAll("    - ");
                try yaml.writeYamlString(w, self.deny.items[idx]);
                try w.writeByte('\n');
            }
        }
    }

    pub fn isExplicitlyAllowed(self: *const LicensePolicy, spdx: []const u8) bool {
        return spdxAllowedByList(spdx, self.allow.items);
    }

    pub fn isExplicitlyDenied(self: *const LicensePolicy, spdx: []const u8) bool {
        return spdxDeniedByList(spdx, self.deny.items);
    }
};

fn stripSpdxModifiers(raw: []const u8) []const u8 {
    var s = std.mem.trim(u8, raw, " \t\r\n()");
    if (indexOfIgnoreCase(s, " WITH ")) |w_idx| {
        s = std.mem.trimEnd(u8, s[0..w_idx], " \t");
    }
    if (std.ascii.endsWithIgnoreCase(s, "-only")) {
        s = s[0 .. s.len - "-only".len];
    } else if (std.ascii.endsWithIgnoreCase(s, "-or-later")) {
        s = s[0 .. s.len - "-or-later".len];
    } else if (s.len > 1 and s[s.len - 1] == '+') {
        s = s[0 .. s.len - 1];
    }
    return s;
}

fn spdxAtomMatchesRule(atom: []const u8, rule: []const u8) bool {
    const a_trim = std.mem.trim(u8, atom, " \t()");
    const r_trim = std.mem.trim(u8, rule, " \t()");
    if (std.mem.eql(u8, r_trim, "*")) return true;
    if (std.ascii.eqlIgnoreCase(a_trim, r_trim)) return true;
    return std.ascii.eqlIgnoreCase(stripSpdxModifiers(a_trim), stripSpdxModifiers(r_trim));
}

fn spdxAllowedByList(spdx: []const u8, list: []const []u8) bool {
    if (list.len == 0) return false;
    const trimmed = std.mem.trim(u8, spdx, " \t\r\n()");
    if (indexOfIgnoreCase(trimmed, " OR ")) |or_idx| {
        return spdxAllowedByList(trimmed[0..or_idx], list) or spdxAllowedByList(trimmed[or_idx + 4 ..], list);
    }
    if (indexOfIgnoreCase(trimmed, " AND ")) |and_idx| {
        return spdxAllowedByList(trimmed[0..and_idx], list) and spdxAllowedByList(trimmed[and_idx + 5 ..], list);
    }
    if (std.mem.indexOfScalar(u8, trimmed, '/')) |sl| {
        const lhs = trimmed[0..sl];
        const rhs = trimmed[sl + 1 ..];
        if (classifySingleSpdx(lhs) != .unknown_or_missing and classifySingleSpdx(rhs) != .unknown_or_missing) {
            return spdxAllowedByList(lhs, list) or spdxAllowedByList(rhs, list);
        }
    }
    for (list) |entry| {
        if (spdxAtomMatchesRule(trimmed, entry)) return true;
    }
    return false;
}

fn spdxDeniedByList(spdx: []const u8, list: []const []u8) bool {
    if (list.len == 0) return false;
    const trimmed = std.mem.trim(u8, spdx, " \t\r\n()");
    if (indexOfIgnoreCase(trimmed, " OR ")) |or_idx| {
        return spdxDeniedByList(trimmed[0..or_idx], list) and spdxDeniedByList(trimmed[or_idx + 4 ..], list);
    }
    if (indexOfIgnoreCase(trimmed, " AND ")) |and_idx| {
        return spdxDeniedByList(trimmed[0..and_idx], list) or spdxDeniedByList(trimmed[and_idx + 5 ..], list);
    }
    for (list) |entry| {
        if (spdxAtomMatchesRule(trimmed, entry)) return true;
    }
    return false;
}

fn indexOfIgnoreCase(haystack: []const u8, needle: []const u8) ?usize {
    if (needle.len == 0) return 0;
    if (needle.len > haystack.len) return null;
    const first_lo = std.ascii.toLower(needle[0]);
    var i: usize = 0;
    const limit = haystack.len - needle.len;
    while (i <= limit) : (i += 1) {
        if (std.ascii.toLower(haystack[i]) == first_lo and
            std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle))
        {
            return i;
        }
    }
    return null;
}

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    return indexOfIgnoreCase(haystack, needle) != null;
}

fn classifySingleSpdx(raw: []const u8) LicenseCategory {
    const base = stripSpdxModifiers(raw);
    if (base.len == 0) return .unknown_or_missing;

    const permissive_ids = [_][]const u8{
        "MIT",
        "MIT-0",
        "Apache-2.0",
        "BSD-1-Clause",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "BSD-3-Clause-Clear",
        "ISC",
        "Zlib",
        "0BSD",
        "Unlicense",
        "BSL-1.0",
        "CC0-1.0",
        "WTFPL",
        "BlueOak-1.0.0",
        "NCSA",
        "PostgreSQL",
        "JSON",
    };
    for (permissive_ids) |id| {
        if (std.ascii.eqlIgnoreCase(base, id)) return .permissive;
    }

    const weak_ids = [_][]const u8{
        "MPL-2.0",
        "MPL-1.1",
        "LGPL-2.0",
        "LGPL-2.1",
        "LGPL-3.0",
        "EPL-1.0",
        "EPL-2.0",
        "CDDL-1.0",
        "EUPL-1.2",
    };
    for (weak_ids) |id| {
        if (std.ascii.eqlIgnoreCase(base, id)) return .weak_copyleft;
    }

    const strong_ids = [_][]const u8{
        "GPL-1.0",
        "GPL-2.0",
        "GPL-3.0",
        "AGPL-3.0",
        "AGPL-1.0",
        "SSPL-1.0",
        "OSL-3.0",
        "CPAL-1.0",
    };
    for (strong_ids) |id| {
        if (std.ascii.eqlIgnoreCase(base, id)) return .strong_copyleft;
    }

    if (containsIgnoreCase(base, "NonCommercial") or
        containsIgnoreCase(base, "-NC") or
        containsIgnoreCase(base, "Proprietary") or
        std.ascii.eqlIgnoreCase(base, "BUSL-1.1") or
        std.ascii.eqlIgnoreCase(base, "Elastic-2.0"))
    {
        return .proprietary_or_nc;
    }

    return .unknown_or_missing;
}

/// Classifies an SPDX license ID or compound SPDX expression (`A OR B`, `A AND B`, `A WITH Exc`).
pub fn classifySpdx(expr: []const u8) LicenseCategory {
    const trimmed = std.mem.trim(u8, expr, " \t\r\n()");
    if (trimmed.len == 0) return .unknown_or_missing;

    if (indexOfIgnoreCase(trimmed, " OR ")) |or_idx| {
        const lhs = classifySpdx(trimmed[0..or_idx]);
        const rhs = classifySpdx(trimmed[or_idx + 4 ..]);
        return if (lhs.restrictivenessRank() <= rhs.restrictivenessRank()) lhs else rhs;
    }
    if (indexOfIgnoreCase(trimmed, " AND ")) |and_idx| {
        const lhs = classifySpdx(trimmed[0..and_idx]);
        const rhs = classifySpdx(trimmed[and_idx + 5 ..]);
        return if (lhs.restrictivenessRank() >= rhs.restrictivenessRank()) lhs else rhs;
    }
    if (std.mem.indexOfScalar(u8, trimmed, '/')) |sl| {
        const lhs = classifySpdx(trimmed[0..sl]);
        const rhs = classifySpdx(trimmed[sl + 1 ..]);
        if (lhs != .unknown_or_missing and rhs != .unknown_or_missing) {
            return if (lhs.restrictivenessRank() <= rhs.restrictivenessRank()) lhs else rhs;
        }
    }
    return classifySingleSpdx(trimmed);
}

pub fn spdxRequiresAttribution(spdx: []const u8) bool {
    const base = stripSpdxModifiers(spdx);
    if (std.ascii.eqlIgnoreCase(base, "Unlicense") or
        std.ascii.eqlIgnoreCase(base, "CC0-1.0") or
        std.ascii.eqlIgnoreCase(base, "0BSD") or
        std.ascii.eqlIgnoreCase(base, "WTFPL") or
        std.ascii.eqlIgnoreCase(base, "MIT-0") or
        std.ascii.eqlIgnoreCase(base, "UNKNOWN"))
    {
        return false;
    }
    return base.len > 0;
}

// ── Root License File Helpers & Pinned ScanCode Toolkit Integration ──────────

fn isLeadingCopyrightLine(line: []const u8) bool {
    return std.ascii.startsWithIgnoreCase(line, "copyright ") or
        std.ascii.startsWithIgnoreCase(line, "copyright (c)") or
        std.ascii.startsWithIgnoreCase(line, "copyright \xc2\xa9") or
        std.ascii.startsWithIgnoreCase(line, "portions copyright") or
        std.ascii.startsWithIgnoreCase(line, "(c) ") or
        std.mem.startsWith(u8, line, "\xc2\xa9 ");
}

fn isSpdxHeaderLine(raw_line: []const u8) bool {
    return indexOfIgnoreCase(raw_line, "SPDX-License-Identifier:") != null;
}

fn extractSpdxFromLine(raw_line: []const u8) ?[]const u8 {
    const marker = "SPDX-License-Identifier:";
    const idx = indexOfIgnoreCase(raw_line, marker) orelse return null;
    var rest = std.mem.trim(u8, raw_line[idx + marker.len ..], " \t\r");
    if (std.mem.indexOf(u8, rest, "*/")) |end| rest = rest[0..end];
    if (std.mem.indexOf(u8, rest, "-->")) |end| rest = rest[0..end];
    rest = std.mem.trim(u8, rest, " \t\r\"';,");
    if (rest.len > 0 and rest.len <= 128) return rest;
    return null;
}

/// Extracts an unambiguous `SPDX-License-Identifier:` value from `text`.
/// Returns `null` if no identifier is present or if multiple conflicting identifiers appear.
pub fn extractSpdxFromHeader(text: []const u8) ?[]const u8 {
    var found: ?[]const u8 = null;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw_line| {
        const id = extractSpdxFromLine(raw_line) orelse continue;
        if (found) |prev| {
            if (!std.ascii.eqlIgnoreCase(prev, id)) return null;
        } else {
            found = id;
        }
    }
    return found;
}

const SpdxHeaderScan = struct {
    has_any_spdx_line: bool = false,
    conflict: bool = false,
    id: ?[]const u8 = null,
    has_non_copyright_body: bool = false,
};

fn inspectSpdxHeaderLines(raw: []const u8) SpdxHeaderScan {
    var out: SpdxHeaderScan = .{};
    var src = raw;
    if (src.len >= 3 and src[0] == 0xEF and src[1] == 0xBB and src[2] == 0xBF) {
        src = src[3..];
    }
    var it = std.mem.splitScalar(u8, src, '\n');
    while (it.next()) |raw_line| {
        const trimmed = std.mem.trim(u8, raw_line, " \t\r");
        if (trimmed.len == 0) continue;
        if (isSpdxHeaderLine(raw_line)) {
            out.has_any_spdx_line = true;
            const id = extractSpdxFromLine(raw_line) orelse {
                out.conflict = true;
                continue;
            };
            if (out.id) |prev| {
                if (!std.ascii.eqlIgnoreCase(prev, id)) out.conflict = true;
            } else {
                out.id = id;
            }
            continue;
        }
        if (isLeadingCopyrightLine(trimmed) or std.ascii.eqlIgnoreCase(trimmed, "all rights reserved.")) {
            continue;
        }
        out.has_non_copyright_body = true;
    }
    return out;
}

const LineSpan = struct {
    start_line: usize,
    end_line: usize,
};

fn jsonNumberAsF64(val: std.json.Value) ?f64 {
    return switch (val) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

fn jsonNumberAsUsize(val: std.json.Value) ?usize {
    return switch (val) {
        .integer => |i| if (i >= 0) @intCast(i) else null,
        else => null,
    };
}

/// Evaluates ScanCode Toolkit JSON output for a single root license file against the strict
/// whole-file match rule:
/// - Exactly one scanned file entry, `license_clues` empty, `license_detections.len == 1`.
/// - Single recognized `detected_license_expression_spdx` with NO `LicenseRef-scancode-` and NO `AND`.
/// - Every match in `license_detections[0].matches` has `score >= 99.0`, `match_coverage >= 99.0`,
///   `rule_relevance >= 100.0`, and matches the same SPDX expression, with at least one full-text
///   rule (`.LICENSE` / `matched_length >= 50`) or `1-spdx-id` match.
/// - Every non-empty line in `file_text` is covered by some match `[start_line, end_line]` or is
///   a leading copyright line before the first matched line.
/// Returns an owned SPDX identifier, or `null` (`UNKNOWN`).
pub fn parseScanCodeResult(
    allocator: Allocator,
    json_bytes: []const u8,
    file_text: []const u8,
) Allocator.Error!?[]u8 {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    defer parsed.deinit();

    if (parsed.value != .object) return null;
    const files_val = parsed.value.object.get("files") orelse return null;
    if (files_val != .array or files_val.array.items.len != 1) return null;
    const file_obj = files_val.array.items[0];
    if (file_obj != .object) return null;

    if (file_obj.object.get("license_clues")) |clues_val| {
        if (clues_val != .array or clues_val.array.items.len != 0) return null;
    }

    const spdx_val = file_obj.object.get("detected_license_expression_spdx") orelse return null;
    if (spdx_val != .string) return null;
    const spdx = std.mem.trim(u8, spdx_val.string, " \t\r\n");
    if (spdx.len == 0) return null;
    if (containsIgnoreCase(spdx, "LicenseRef-scancode-")) return null;
    if (containsIgnoreCase(spdx, " AND ")) return null;
    if (classifySpdx(spdx) == .unknown_or_missing) return null;

    const dets_val = file_obj.object.get("license_detections") orelse return null;
    if (dets_val != .array or dets_val.array.items.len != 1) return null;
    const det_obj = dets_val.array.items[0];
    if (det_obj != .object) return null;

    const matches_val = det_obj.object.get("matches") orelse return null;
    if (matches_val != .array or matches_val.array.items.len == 0) return null;

    var spans: std.ArrayListUnmanaged(LineSpan) = .empty;
    defer spans.deinit(allocator);
    var first_body_match_line: usize = std.math.maxInt(usize);
    var has_full_or_spdx_match = false;

    for (matches_val.array.items) |m_val| {
        if (m_val != .object) return null;
        const m_obj = m_val.object;
        const score = jsonNumberAsF64(m_obj.get("score") orelse return null) orelse return null;
        const cov = jsonNumberAsF64(m_obj.get("match_coverage") orelse return null) orelse return null;
        const rel = jsonNumberAsF64(m_obj.get("rule_relevance") orelse return null) orelse return null;
        if (score < 99.0 or cov < 99.0 or rel < 100.0) return null;

        const m_spdx_val = m_obj.get("license_expression_spdx") orelse return null;
        if (m_spdx_val != .string) return null;
        if (!std.ascii.eqlIgnoreCase(std.mem.trim(u8, m_spdx_val.string, " \t"), spdx)) return null;

        const start_line = jsonNumberAsUsize(m_obj.get("start_line") orelse return null) orelse return null;
        const end_line = jsonNumberAsUsize(m_obj.get("end_line") orelse return null) orelse return null;
        if (start_line == 0 or end_line < start_line) return null;
        try spans.append(allocator, .{ .start_line = start_line, .end_line = end_line });

        const rule_id = if (m_obj.get("rule_identifier")) |v| (if (v == .string) v.string else "") else "";
        const matcher = if (m_obj.get("matcher")) |v| (if (v == .string) v.string else "") else "";
        const matched_len = if (m_obj.get("matched_length")) |v| (jsonNumberAsUsize(v) orelse 0) else 0;
        if (std.mem.endsWith(u8, rule_id, ".LICENSE") or matched_len >= 50 or std.mem.eql(u8, matcher, "1-spdx-id")) {
            has_full_or_spdx_match = true;
            if (start_line < first_body_match_line) first_body_match_line = start_line;
        }
    }

    if (!has_full_or_spdx_match) return null;

    // Whole-file line coverage check: every non-empty line must be inside a matched span,
    // except leading copyright notice lines appearing before the matched license body
    // (a title line such as "MIT License" may precede the copyright line).
    var src = file_text;
    if (src.len >= 3 and src[0] == 0xEF and src[1] == 0xBB and src[2] == 0xBF) {
        src = src[3..];
    }
    var lineno: usize = 0;
    var lines = std.mem.splitScalar(u8, src, '\n');
    while (lines.next()) |raw_line| {
        lineno += 1;
        const trimmed = std.mem.trim(u8, raw_line, " \t\r");
        if (trimmed.len == 0) continue;

        var covered = false;
        for (spans.items) |sp| {
            if (lineno >= sp.start_line and lineno <= sp.end_line) {
                covered = true;
                break;
            }
        }
        if (covered) continue;

        if (lineno < first_body_match_line and (isLeadingCopyrightLine(trimmed) or std.ascii.eqlIgnoreCase(trimmed, "all rights reserved."))) {
            continue;
        }
        return null;
    }

    return try allocator.dupe(u8, spdx);
}

fn pinMarkerValid(allocator: Allocator, venv_dir: []const u8) bool {
    const marker_path = std.fmt.allocPrint(allocator, "{s}/.qpk-scancode-pin", .{venv_dir}) catch return false;
    defer allocator.free(marker_path);
    const data = readWholeRegularFileAlloc(allocator, marker_path, 4096) orelse return false;
    defer allocator.free(data);
    return std.mem.eql(u8, std.mem.trim(u8, data, " \t\r\n"), SCANCODE_PIN_MARKER);
}

fn executableExists(allocator: Allocator, path: []const u8) bool {
    const pz = allocator.dupeSentinel(u8, path, 0) catch return false;
    defer allocator.free(pz);
    return std.c.access(pz.ptr, std.c.X_OK) == 0;
}

fn findVerifiedScanCodeInRoot(allocator: Allocator, qpk_home: []const u8) Allocator.Error!?[]u8 {
    const venv_dir = try std.fmt.allocPrint(allocator, "{s}/tools/scancode-{s}", .{ std.mem.trimEnd(u8, qpk_home, "/"), SCANCODE_VERSION });
    defer allocator.free(venv_dir);
    if (!pinMarkerValid(allocator, venv_dir)) return null;
    const bin = try std.fmt.allocPrint(allocator, "{s}/bin/scancode", .{venv_dir});
    errdefer allocator.free(bin);
    if (!executableExists(allocator, bin)) {
        allocator.free(bin);
        return null;
    }
    return bin;
}

fn findPython312Plus(allocator: Allocator, io: std.Io) Allocator.Error!?[]const u8 {
    const candidates = [_][]const u8{ "python3.12", "python3.13", "python3" };
    for (candidates) |cand| {
        const res = std.process.run(allocator, io, .{
            .argv = &.{ cand, "-c", "import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)" },
            .stdout_limit = .limited(256),
            .stderr_limit = .limited(256),
        }) catch continue;
        allocator.free(res.stdout);
        allocator.free(res.stderr);
        switch (res.term) {
            .exited => |code| if (code == 0) return cand,
            else => {},
        }
    }
    return null;
}

/// Ensures the hash-pinned `scancode-toolkit-mini==33.0.0` binary is installed under
/// `$QUICKPACK_HOME/tools/scancode-33.0.0/bin/scancode` (falling back to a verified
/// `$HOME/.quickpack/tools/scancode-33.0.0/bin/scancode` when `QUICKPACK_HOME` is overridden).
/// Installs automatically on first use with `pip install --require-hashes --only-binary=:all: --no-deps`.
pub fn ensurePinnedScanCodeBin(allocator: Allocator, io: std.Io) Allocator.Error!?[]u8 {
    var primary_home: ?[]u8 = null;
    defer if (primary_home) |h| allocator.free(h);
    var default_home: ?[]u8 = null;
    defer if (default_home) |h| allocator.free(h);

    if (std.c.getenv("QUICKPACK_HOME")) |qh| {
        const span = std.mem.span(qh);
        if (span.len > 0) primary_home = try allocator.dupe(u8, span);
    }
    if (std.c.getenv("HOME")) |home| {
        const span = std.mem.span(home);
        if (span.len > 0) default_home = try std.fmt.allocPrint(allocator, "{s}/.quickpack", .{span});
    }

    if (primary_home) |ph| {
        if (try findVerifiedScanCodeInRoot(allocator, ph)) |bin| return bin;
    }
    if (default_home) |dh| {
        if (try findVerifiedScanCodeInRoot(allocator, dh)) |bin| return bin;
    }

    const install_home = primary_home orelse default_home orelse {
        std.debug.print("qpk: [LICENSE] cannot install pinned ScanCode {s}: neither QUICKPACK_HOME nor HOME is set\n", .{SCANCODE_VERSION});
        return null;
    };

    // Verify embedded hash-pinned requirements digest before running pip.
    var req_digest: [32]u8 = undefined;
    Sha256.hash(SCANCODE_PIN_REQUIREMENTS, &req_digest, .{});
    const req_hex = std.fmt.bytesToHex(req_digest, .lower);
    if (!std.mem.eql(u8, &req_hex, SCANCODE_PIN_SHA256)) {
        std.debug.print("qpk: [LICENSE] embedded ScanCode requirements digest mismatch (fail-closed)\n", .{});
        return null;
    }

    const tools_dir = try std.fmt.allocPrint(allocator, "{s}/tools", .{std.mem.trimEnd(u8, install_home, "/")});
    defer allocator.free(tools_dir);
    std.Io.Dir.cwd().createDirPath(io, tools_dir) catch {
        std.debug.print("qpk: [LICENSE] failed to create tool directory '{s}' for pinned ScanCode {s}\n", .{ tools_dir, SCANCODE_VERSION });
        return null;
    };

    const lock_path = try std.fmt.allocPrintSentinel(allocator, "{s}/.scancode-{s}.lock", .{ tools_dir, SCANCODE_VERSION }, 0);
    defer allocator.free(lock_path);
    const lock_fd = std.posix.openatZ(
        std.posix.AT.FDCWD,
        lock_path.ptr,
        .{ .ACCMODE = .RDWR, .CREAT = true, .CLOEXEC = true },
        0o600,
    ) catch {
        std.debug.print("qpk: [LICENSE] failed to lock ScanCode install directory '{s}'\n", .{tools_dir});
        return null;
    };
    defer _ = std.c.close(lock_fd);
    if (flock(lock_fd, 2) != 0) {
        std.debug.print("qpk: [LICENSE] failed to acquire exclusive lock for ScanCode install\n", .{});
        return null;
    }

    // Re-check after acquiring lock in case a concurrent process finished installing.
    if (try findVerifiedScanCodeInRoot(allocator, install_home)) |bin| return bin;

    const py = (try findPython312Plus(allocator, io)) orelse {
        std.debug.print("qpk: [LICENSE] Python >= 3.12 is required to install pinned ScanCode {s}\n", .{SCANCODE_VERSION});
        return null;
    };

    const pid = std.c.getpid();
    const tmp_venv = try std.fmt.allocPrintSentinel(allocator, "{s}/scancode-{s}.tmp.{d}", .{ tools_dir, SCANCODE_VERSION, pid }, 0);
    defer allocator.free(tmp_venv);
    const final_venv = try std.fmt.allocPrintSentinel(allocator, "{s}/scancode-{s}", .{ tools_dir, SCANCODE_VERSION }, 0);
    defer allocator.free(final_venv);
    const req_file = try std.fmt.allocPrint(allocator, "{s}/scancode-{s}.req.{d}.txt", .{ tools_dir, SCANCODE_VERSION, pid });
    defer allocator.free(req_file);
    defer std.Io.Dir.cwd().deleteFile(io, req_file) catch {};

    std.Io.Dir.cwd().deleteTree(io, tmp_venv) catch {};
    var keep_tmp = false;
    defer if (!keep_tmp) std.Io.Dir.cwd().deleteTree(io, tmp_venv) catch {};

    std.Io.Dir.cwd().writeFile(io, .{ .sub_path = req_file, .data = SCANCODE_PIN_REQUIREMENTS }) catch {
        std.debug.print("qpk: [LICENSE] failed to write pinned ScanCode requirements file\n", .{});
        return null;
    };

    std.debug.print("qpk: installing pinned ScanCode Toolkit {s} into {s}...\n", .{ SCANCODE_VERSION, final_venv });

    const venv_res = std.process.run(allocator, io, .{
        .argv = &.{ py, "-m", "venv", tmp_venv },
        .stdout_limit = .limited(64 * 1024),
        .stderr_limit = .limited(64 * 1024),
    }) catch {
        std.debug.print("qpk: [LICENSE] failed to create Python venv for pinned ScanCode {s}\n", .{SCANCODE_VERSION});
        return null;
    };
    defer allocator.free(venv_res.stdout);
    defer allocator.free(venv_res.stderr);
    const venv_ok = switch (venv_res.term) {
        .exited => |c| c == 0,
        else => false,
    };
    if (!venv_ok) {
        std.debug.print("qpk: [LICENSE] `python3 -m venv` failed for ScanCode {s}: {s}\n", .{ SCANCODE_VERSION, std.mem.trim(u8, venv_res.stderr, " \t\r\n") });
        return null;
    }

    const pip_bin = try std.fmt.allocPrint(allocator, "{s}/bin/pip", .{tmp_venv});
    defer allocator.free(pip_bin);
    const pip_res = std.process.run(allocator, io, .{
        .argv = &.{ pip_bin, "install", "--quiet", "--disable-pip-version-check", "--require-hashes", "--only-binary=:all:", "--no-deps", "-r", req_file },
        .stdout_limit = .limited(128 * 1024),
        .stderr_limit = .limited(128 * 1024),
    }) catch {
        std.debug.print("qpk: [LICENSE] failed to run pip for pinned ScanCode {s}\n", .{SCANCODE_VERSION});
        return null;
    };
    defer allocator.free(pip_res.stdout);
    defer allocator.free(pip_res.stderr);
    const pip_ok = switch (pip_res.term) {
        .exited => |c| c == 0,
        else => false,
    };
    if (!pip_ok) {
        std.debug.print("qpk: [LICENSE] hash-pinned ScanCode {s} wheel install failed: {s}\n", .{ SCANCODE_VERSION, std.mem.trim(u8, pip_res.stderr, " \t\r\n") });
        return null;
    }

    const marker_path = try std.fmt.allocPrint(allocator, "{s}/.qpk-scancode-pin", .{tmp_venv});
    defer allocator.free(marker_path);
    std.Io.Dir.cwd().writeFile(io, .{ .sub_path = marker_path, .data = SCANCODE_PIN_MARKER ++ "\n" }) catch return null;

    std.Io.Dir.cwd().deleteTree(io, final_venv) catch {};
    if (rename(tmp_venv.ptr, final_venv.ptr) != 0) {
        std.debug.print("qpk: [LICENSE] failed to activate pinned ScanCode venv at '{s}'\n", .{final_venv});
        return null;
    }
    keep_tmp = true;

    return try findVerifiedScanCodeInRoot(allocator, install_home);
}

fn libmagicInstallHint() []const u8 {
    return if (builtin.os.tag == .macos)
        "install libmagic (`brew install libmagic`)"
    else
        "install libmagic (`sudo apt-get install -y libmagic1`)";
}

/// Identifies a single root license file at `file_path` (with already-read contents `raw`):
/// - Rejects NUL bytes.
/// - Pure `SPDX-License-Identifier:`-only root files (with optional leading copyright lines) are
///   accepted directly.
/// - Any full-text root license file (or `SPDX-License-Identifier:` accompanied by license body)
///   is identified via pinned ScanCode Toolkit `33.0.0` using the strict whole-file match rule.
/// - Missing/failing ScanCode or missing OS `libmagic` emits a clear message and returns `null` (`UNKNOWN`).
pub fn identifyLicenseFileWithBin(
    allocator: Allocator,
    io: std.Io,
    file_path: []const u8,
    raw: []const u8,
    scancode_bin_override: ?[]const u8,
) Allocator.Error!?[]u8 {
    if (std.mem.indexOfScalar(u8, raw, 0) != null) return null;

    const hdr = inspectSpdxHeaderLines(raw);
    if (hdr.has_any_spdx_line) {
        if (hdr.conflict) return null;
        const id = hdr.id orelse return null;
        if (classifySpdx(id) == .unknown_or_missing) return null;
        if (!hdr.has_non_copyright_body) {
            return try allocator.dupe(u8, id);
        }
    }

    var owned_bin: ?[]u8 = null;
    defer if (owned_bin) |b| allocator.free(b);
    const bin_path = scancode_bin_override orelse blk: {
        owned_bin = try ensurePinnedScanCodeBin(allocator, io);
        break :blk owned_bin orelse {
            std.debug.print("qpk: [LICENSE] ScanCode {s} unavailable for '{s}'; treating license as UNKNOWN ({s})\n", .{
                SCANCODE_VERSION,
                file_path,
                libmagicInstallHint(),
            });
            return null;
        };
    };

    const res = std.process.run(allocator, io, .{
        .argv = &.{
            bin_path,
            "--license",
            "--license-score",
            "0",
            "--unknown-licenses",
            "--processes",
            "0",
            "--quiet",
            "--json",
            "-",
            file_path,
        },
        .stdout_limit = .limited(MAX_SCANCODE_JSON_BYTES),
        .stderr_limit = .limited(256 * 1024),
    }) catch |err| {
        std.debug.print("qpk: [LICENSE] failed to execute ScanCode '{s}' on '{s}' ({s}); treating license as UNKNOWN\n", .{
            bin_path,
            file_path,
            @errorName(err),
        });
        return null;
    };
    defer allocator.free(res.stdout);
    defer allocator.free(res.stderr);

    const exited_ok = switch (res.term) {
        .exited => |code| code == 0,
        else => false,
    };
    if (!exited_ok) {
        if (containsIgnoreCase(res.stderr, "libmagic") or containsIgnoreCase(res.stderr, "magic.mgc") or containsIgnoreCase(res.stderr, "NoMagicLibError")) {
            std.debug.print("qpk: [LICENSE] ScanCode failed on '{s}' because OS libmagic is missing; {s} (treating license as UNKNOWN)\n", .{
                file_path,
                libmagicInstallHint(),
            });
        } else {
            const msg = std.mem.trim(u8, res.stderr, " \t\r\n");
            const snip = msg[0..@min(msg.len, 240)];
            std.debug.print("qpk: [LICENSE] ScanCode failed on '{s}': {s} (treating license as UNKNOWN)\n", .{
                file_path,
                if (snip.len > 0) snip else "non-zero exit",
            });
        }
        return null;
    }

    const matched = (try parseScanCodeResult(allocator, res.stdout, raw)) orelse return null;
    errdefer allocator.free(matched);

    if (hdr.has_any_spdx_line) {
        const id = hdr.id orelse {
            allocator.free(matched);
            return null;
        };
        if (!std.ascii.eqlIgnoreCase(stripSpdxModifiers(matched), stripSpdxModifiers(id))) {
            allocator.free(matched);
            return null;
        }
    }
    return matched;
}

// ── File Helpers (No-Follow, Whole-File Read Without Truncation) ─────────────

fn readWholeRegularFileAlloc(allocator: Allocator, path: []const u8, max_bytes: usize) ?[]u8 {
    const pz = allocator.dupeSentinel(u8, path, 0) catch return null;
    defer allocator.free(pz);

    const fd = std.posix.openatZ(
        std.posix.AT.FDCWD,
        pz.ptr,
        .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .NONBLOCK = true, .CLOEXEC = true },
        0,
    ) catch return null;
    defer _ = std.c.close(fd);

    if (builtin.os.tag == .linux) {
        var stx: std.os.linux.Statx = undefined;
        const rc = std.os.linux.statx(fd, "", std.os.linux.AT.EMPTY_PATH, .{ .TYPE = true }, &stx);
        if (std.os.linux.errno(rc) != .SUCCESS) return null;
        if ((stx.mode & std.c.S.IFMT) != std.c.S.IFREG) return null;
    } else {
        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0) return null;
        if ((@as(u32, @intCast(st.mode)) & std.c.S.IFMT) != std.c.S.IFREG) return null;
    }

    var buf: std.ArrayListUnmanaged(u8) = .empty;
    errdefer buf.deinit(allocator);
    var chunk: [16 * 1024]u8 = undefined;
    while (true) {
        const n = std.posix.read(fd, &chunk) catch return null;
        if (n == 0) break;
        if (buf.items.len + n > max_bytes) {
            buf.deinit(allocator);
            return null;
        }
        buf.appendSlice(allocator, chunk[0..n]) catch {
            buf.deinit(allocator);
            return null;
        };
    }
    return buf.toOwnedSlice(allocator) catch null;
}

const STANDARD_ROOT_LICENSE_FILENAMES = [_][]const u8{
    "LICENSE",
    "LICENSE.md",
    "LICENSE.txt",
    "COPYING",
    "COPYING.md",
};

const ATTRIBUTION_LICENSE_FILENAMES = [_][]const u8{
    "LICENSE",
    "LICENSE.txt",
    "LICENSE.md",
    "LICENSE-MIT",
    "LICENSE-APACHE",
    "LICENSE-APACHE-2.0",
    "COPYING",
    "COPYING.txt",
    "COPYING.md",
    "COPYING.LESSER",
    "UNLICENSE",
    "UNLICENSE.txt",
};

const NOTICE_FILENAMES = [_][]const u8{
    "NOTICE",
    "NOTICE.txt",
    "NOTICE.md",
};

pub fn isStandardRootLicenseFileName(name: []const u8) bool {
    for (STANDARD_ROOT_LICENSE_FILENAMES) |cand| {
        if (std.ascii.eqlIgnoreCase(name, cand)) return true;
    }
    return false;
}

pub fn isLicenseFileName(name: []const u8) bool {
    for (ATTRIBUTION_LICENSE_FILENAMES) |cand| {
        if (std.ascii.eqlIgnoreCase(name, cand)) return true;
    }
    return false;
}

pub fn isNoticeFileName(name: []const u8) bool {
    for (NOTICE_FILENAMES) |cand| {
        if (std.ascii.eqlIgnoreCase(name, cand)) return true;
    }
    return false;
}

// ── License Findings, Report & Compliance Evaluation ─────────────────────────

pub const LicenseFinding = struct {
    path: []u8,
    spdx: []u8,
    category: LicenseCategory,
    from_source_header: bool = false,

    pub fn deinit(self: *LicenseFinding, a: Allocator) void {
        a.free(self.path);
        a.free(self.spdx);
    }
};

pub const LicenseReport = struct {
    allocator: Allocator,
    primary_license: ?[]u8 = null,
    primary_category: LicenseCategory = .unknown_or_missing,
    requires_attribution: bool = false,
    has_license_file: bool = false,
    has_notice_file: bool = false,
    findings: std.ArrayListUnmanaged(LicenseFinding) = .empty,
    warnings: std.ArrayListUnmanaged([]u8) = .empty,
    blocked: bool = false,
    block_path: ?[]u8 = null,
    block_spdx: ?[]u8 = null,
    block_reason: ?[]u8 = null,

    pub fn init(allocator: Allocator) LicenseReport {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *LicenseReport) void {
        const a = self.allocator;
        if (self.primary_license) |s| a.free(s);
        for (self.findings.items) |*f| f.deinit(a);
        self.findings.deinit(a);
        for (self.warnings.items) |w| a.free(w);
        self.warnings.deinit(a);
        if (self.block_path) |s| a.free(s);
        if (self.block_spdx) |s| a.free(s);
        if (self.block_reason) |s| a.free(s);
    }

    fn addFinding(
        self: *LicenseReport,
        path: []const u8,
        spdx: []const u8,
    ) Allocator.Error!void {
        const a = self.allocator;
        const p_dup = try a.dupe(u8, path);
        errdefer a.free(p_dup);
        const s_dup = try a.dupe(u8, spdx);
        errdefer a.free(s_dup);
        try self.findings.append(a, .{
            .path = p_dup,
            .spdx = s_dup,
            .category = classifySpdx(spdx),
            .from_source_header = false,
        });
    }

    fn addWarning(self: *LicenseReport, msg: []const u8) Allocator.Error!void {
        const dup = try self.allocator.dupe(u8, msg);
        errdefer self.allocator.free(dup);
        try self.warnings.append(self.allocator, dup);
    }

    fn setBlocked(self: *LicenseReport, path: []const u8, spdx: []const u8, reason: []const u8) Allocator.Error!void {
        if (self.blocked) return;
        const a = self.allocator;
        self.block_path = try a.dupe(u8, path);
        self.block_spdx = try a.dupe(u8, spdx);
        self.block_reason = try a.dupe(u8, reason);
        self.blocked = true;
    }
};

fn readDirEntry(dir: *std.c.DIR) error{ReadDirFailed}!?*std.c.dirent {
    std.c._errno().* = 0;
    if (std.c.readdir(dir)) |ent| return ent;
    if (std.c._errno().* != 0) return error.ReadDirFailed;
    return null;
}

/// Identifies the license of `pkg_dir` using the 3-rule root-license / manifest model and
/// evaluates compliance against `policy_opt`.
pub fn checkPackageLicense(
    allocator: Allocator,
    io: std.Io,
    pkg_dir: []const u8,
    is_code_pkg: bool,
    policy_opt: ?*const LicensePolicy,
) Allocator.Error!LicenseReport {
    return checkPackageLicenseWithBin(allocator, io, pkg_dir, is_code_pkg, policy_opt, null);
}

pub fn checkPackageLicenseWithBin(
    allocator: Allocator,
    io: std.Io,
    pkg_dir: []const u8,
    is_code_pkg: bool,
    policy_opt: ?*const LicensePolicy,
    scancode_bin_override: ?[]const u8,
) Allocator.Error!LicenseReport {
    _ = is_code_pkg;
    var report = LicenseReport.init(allocator);
    errdefer report.deinit();

    const clean_dir = std.mem.trimEnd(u8, pkg_dir, "/");
    if (clean_dir.len == 0) return report;

    // 1. Inspect ONLY the package root directory for standard license files and NOTICE files.
    var root_license_names: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (root_license_names.items) |n| allocator.free(n);
        root_license_names.deinit(allocator);
    }

    const dir_z = try allocator.dupeSentinel(u8, clean_dir, 0);
    defer allocator.free(dir_z);
    var dir_read_failed = false;
    if (std.c.opendir(dir_z.ptr)) |dir| {
        defer _ = std.c.closedir(dir);
        while (true) {
            const ent = readDirEntry(dir) catch {
                dir_read_failed = true;
                break;
            } orelse break;
            const name = std.mem.sliceTo(&ent.name, 0);
            if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) continue;
            if (isNoticeFileName(name)) {
                report.has_notice_file = true;
                report.requires_attribution = true;
                continue;
            }
            if (isStandardRootLicenseFileName(name)) {
                const dup = try allocator.dupe(u8, name);
                errdefer allocator.free(dup);
                try root_license_names.append(allocator, dup);
            }
        }
    } else {
        dir_read_failed = true;
    }

    std.mem.sort([]u8, root_license_names.items, {}, struct {
        fn lessThan(_: void, a: []u8, b: []u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lessThan);

    if (dir_read_failed) {
        try report.addFinding(clean_dir, "UNKNOWN");
    } else if (root_license_names.items.len > 0) {
        // Rule 1: standard root license file(s) determine the package's license.
        report.has_license_file = true;
        for (root_license_names.items) |fname| {
            const child = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ clean_dir, fname });
            defer allocator.free(child);
            if (readWholeRegularFileAlloc(allocator, child, MAX_WHOLE_FILE_BYTES)) |ltxt| {
                defer allocator.free(ltxt);
                if (try identifyLicenseFileWithBin(allocator, io, child, ltxt, scancode_bin_override)) |spdx| {
                    defer allocator.free(spdx);
                    try report.addFinding(child, spdx);
                } else {
                    try report.addFinding(child, "UNKNOWN");
                }
            } else {
                try report.addFinding(child, "UNKNOWN");
            }
        }
    } else {
        // Rule 2: no standard root license file — use `package.license` from quickpack manifest.
        var found_manifest_license = false;
        for ([_][]const u8{ "quickpack.yaml", ".quickpack-adapted.yaml" }) |manifest_name| {
            const qpk_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ clean_dir, manifest_name });
            defer allocator.free(qpk_path);
            if (readWholeRegularFileAlloc(allocator, qpk_path, MAX_WHOLE_FILE_BYTES)) |qtxt| {
                defer allocator.free(qtxt);
                if (yaml.parse(allocator, qtxt)) |doc_val| {
                    var doc = doc_val;
                    defer doc.deinit();
                    if (doc.asMap()) |rm| {
                        const pkg_m = rm.getMap("package") orelse rm;
                        if (pkg_m.getString("license")) |lic| {
                            const trimmed = std.mem.trim(u8, lic, " \t\r\n");
                            if (trimmed.len > 0) {
                                if (classifySpdx(trimmed) != .unknown_or_missing) {
                                    try report.addFinding(qpk_path, trimmed);
                                } else {
                                    try report.addFinding(qpk_path, "UNKNOWN");
                                }
                                found_manifest_license = true;
                                break;
                            }
                        }
                    }
                } else |_| {}
            }
        }
        // Rule 3: neither root license file nor manifest SPDX id -> UNKNOWN.
        if (!found_manifest_license) {
            report.primary_license = try allocator.dupe(u8, "UNKNOWN");
            report.primary_category = .unknown_or_missing;
        }
    }

    if (report.findings.items.len > 0) {
        var best = &report.findings.items[0];
        for (report.findings.items[1..]) |*f| {
            if (f.category.restrictivenessRank() > best.category.restrictivenessRank()) {
                best = f;
            }
        }
        if (report.primary_license) |old| allocator.free(old);
        report.primary_license = try allocator.dupe(u8, best.spdx);
        report.primary_category = best.category;
    }

    if (report.primary_license) |pl| {
        if (spdxRequiresAttribution(pl)) report.requires_attribution = true;
    }

    const default_pol: LicensePolicy = .{};
    const pol = policy_opt orelse &default_pol;
    const has_explicit_allow = pol.allow.items.len > 0;
    const allow_all = pol.allowsWildcard();

    if (pol.check) {
        for (report.findings.items) |f| {
            if (pol.isExplicitlyDenied(f.spdx)) {
                try report.setBlocked(f.path, f.spdx, "explicitly denied by licenses.deny");
                break;
            }
            if (allow_all) continue;
            if (has_explicit_allow) {
                if (pol.isExplicitlyAllowed(f.spdx)) continue;
                if (f.category == .unknown_or_missing and pol.allow_unknown) continue;
                if ((f.category == .weak_copyleft or f.category == .strong_copyleft) and pol.allow_copyleft) continue;
                try report.setBlocked(f.path, f.spdx, "detected license is not in licenses.allow (fail-closed)");
                break;
            }
            switch (f.category) {
                .permissive => {},
                .weak_copyleft => {
                    if (!pol.allow_copyleft) {
                        try report.addWarning("weak-copyleft license requires explicit licenses.allow entry for vendored/copied packages");
                        try report.setBlocked(f.path, f.spdx, "weak-copyleft license blocked by default (add to licenses.allow to permit)");
                        break;
                    }
                },
                .strong_copyleft => {
                    if (!pol.allow_copyleft) {
                        try report.setBlocked(f.path, f.spdx, "strong-copyleft license blocked by default (add to licenses.allow to permit)");
                        break;
                    }
                },
                .proprietary_or_nc => {
                    try report.setBlocked(f.path, f.spdx, "proprietary or non-commercial license blocked by default");
                    break;
                },
                .unknown_or_missing => {
                    if (!pol.allow_unknown) {
                        try report.setBlocked(f.path, f.spdx, "unrecognized license (fail-closed; declare SPDX or add to licenses.allow)");
                        break;
                    }
                },
            }
        }

        if (!report.blocked and report.findings.items.len == 0) {
            if (!pol.allow_unknown and !allow_all) {
                try report.setBlocked(
                    clean_dir,
                    "UNKNOWN",
                    "no standard root LICENSE/COPYING file or manifest package.license found (fail-closed)",
                );
            } else {
                try report.addWarning("no standard root LICENSE/COPYING file or manifest license found (allowed by licenses policy)");
            }
        }
    }

    if (report.has_notice_file) {
        try report.addWarning("NOTICE file present: preserve LICENSE and NOTICE attribution when redistributing");
    }

    return report;
}

/// Preserves root-level `LICENSE*` / `COPYING*` / `UNLICENSE*` and `NOTICE*` files from a monorepo
/// staging root into an extracted subdir install directory when the subdir doesn't ship its own copies.
pub fn preserveMonorepoAttribution(
    allocator: Allocator,
    io: std.Io,
    monorepo_root: []const u8,
    install_dir: []const u8,
) !void {
    const clean_root = std.mem.trimEnd(u8, monorepo_root, "/");
    const clean_dst = std.mem.trimEnd(u8, install_dir, "/");
    if (clean_root.len == 0 or clean_dst.len == 0) return;

    var dst_has_license = false;
    var dst_has_notice = false;
    const dst_z = try allocator.dupeSentinel(u8, clean_dst, 0);
    defer allocator.free(dst_z);
    if (std.c.opendir(dst_z.ptr)) |d| {
        defer _ = std.c.closedir(d);
        while (std.c.readdir(d)) |ent| {
            const name = std.mem.sliceTo(&ent.name, 0);
            if (isLicenseFileName(name)) dst_has_license = true;
            if (isNoticeFileName(name)) dst_has_notice = true;
        }
    }

    if (dst_has_license and dst_has_notice) return;

    const root_z = try allocator.dupeSentinel(u8, clean_root, 0);
    defer allocator.free(root_z);
    const root_d = std.c.opendir(root_z.ptr) orelse return;
    defer _ = std.c.closedir(root_d);

    while (std.c.readdir(root_d)) |ent| {
        const name = std.mem.sliceTo(&ent.name, 0);
        const want = (!dst_has_license and isLicenseFileName(name)) or (!dst_has_notice and isNoticeFileName(name));
        if (!want) continue;

        const src_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ clean_root, name });
        defer allocator.free(src_path);
        const data = readWholeRegularFileAlloc(allocator, src_path, MAX_WHOLE_FILE_BYTES) orelse continue;
        defer allocator.free(data);

        const dst_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ clean_dst, name });
        defer allocator.free(dst_path);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = dst_path, .data = data });
    }
}

// ── Automated Third-Party Attribution (`THIRD_PARTY_NOTICES.md`) ─────────────

pub const NoticeEntryInput = struct {
    name: []const u8,
    kind: []const u8,
    source: []const u8,
    resolved: []const u8,
    subdir: ?[]const u8 = null,
    version: ?[]const u8 = null,
    commit: ?[]const u8 = null,
    license: ?[]const u8 = null,
    install_path: []const u8,
    sha256: []const u8,
    transitive: bool = false,
};

fn collectMatchingFilesSorted(
    allocator: Allocator,
    dir_path: []const u8,
    want_notice: bool,
) Allocator.Error!std.ArrayListUnmanaged([]u8) {
    var names: std.ArrayListUnmanaged([]u8) = .empty;
    errdefer {
        for (names.items) |n| allocator.free(n);
        names.deinit(allocator);
    }

    const dir_z = try allocator.dupeSentinel(u8, dir_path, 0);
    defer allocator.free(dir_z);
    const dir = std.c.opendir(dir_z.ptr) orelse return names;
    defer _ = std.c.closedir(dir);

    while (std.c.readdir(dir)) |ent| {
        const name = std.mem.sliceTo(&ent.name, 0);
        const match = if (want_notice) isNoticeFileName(name) else isLicenseFileName(name);
        if (!match) continue;
        const dup = try allocator.dupe(u8, name);
        errdefer allocator.free(dup);
        try names.append(allocator, dup);
    }
    std.mem.sort([]u8, names.items, {}, struct {
        fn lessThan(_: void, a: []u8, b: []u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lessThan);
    return names;
}

fn writeCopyrightLines(w: *std.Io.Writer, text: []const u8) !void {
    var wrote_any = false;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0 or line.len > 200) continue;
        if (containsIgnoreCase(line, "Copyright")) {
            if (!wrote_any) {
                try w.writeAll("- Attribution:\n");
                wrote_any = true;
            }
            try w.print("  - {s}\n", .{line});
        }
    }
}

/// Deterministically generates `THIRD_PARTY_NOTICES.md` covering every direct and transitive
/// package in `quickpack.lock` (sorted by name, preserving copyright lines and full `NOTICE` /
/// `LICENSE` file texts).
pub fn generateNotices(
    allocator: Allocator,
    io: std.Io,
    project_name: []const u8,
    project_version: []const u8,
    entries: []const NoticeEntryInput,
) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;

    try w.writeAll("# Third-Party Software Notices\n\n");
    try w.print("Generated automatically by `quickpack` (`qpk`) for **{s}@{s}**.\n\n", .{
        project_name,
        project_version,
    });

    if (entries.len == 0) {
        try w.writeAll("_No third-party dependencies locked._\n");
        return aw.toOwnedSlice();
    }

    const order = try allocator.alloc(usize, entries.len);
    defer allocator.free(order);
    for (order, 0..) |*slot, i| slot.* = i;
    std.mem.sort(usize, order, entries, struct {
        fn lessThan(items: []const NoticeEntryInput, a: usize, b: usize) bool {
            return std.mem.lessThan(u8, items[a].name, items[b].name);
        }
    }.lessThan);

    try w.writeAll("## Summary\n\n");
    try w.writeAll("| Package | Version | SPDX License | Scope | Source | SHA-256 |\n");
    try w.writeAll("| --- | --- | --- | --- | --- | --- |\n");

    for (order) |idx| {
        const e = entries[idx];
        var live_lic_owned: ?[]u8 = null;
        defer if (live_lic_owned) |s| allocator.free(s);
        const spdx = e.license orelse blk_l: {
            var rep = try checkPackageLicense(allocator, io, e.install_path, true, null);
            defer rep.deinit();
            if (rep.primary_license) |pl| {
                live_lic_owned = try allocator.dupe(u8, pl);
                break :blk_l live_lic_owned.?;
            }
            break :blk_l "UNKNOWN";
        };
        const ver = e.version orelse "-";
        const scope = if (e.transitive) "transitive" else "direct";
        const short_sha = e.sha256[0..@min(e.sha256.len, 16)];
        try w.print("| `{s}` | `{s}` | `{s}` | {s} | `{s}` | `{s}` |\n", .{
            e.name, ver, spdx, scope, e.resolved, short_sha,
        });
    }

    try w.writeAll("\n---\n");

    for (order) |idx| {
        const e = entries[idx];
        var live_lic_owned: ?[]u8 = null;
        defer if (live_lic_owned) |s| allocator.free(s);
        const spdx = e.license orelse blk_l: {
            var rep = try checkPackageLicense(allocator, io, e.install_path, true, null);
            defer rep.deinit();
            if (rep.primary_license) |pl| {
                live_lic_owned = try allocator.dupe(u8, pl);
                break :blk_l live_lic_owned.?;
            }
            break :blk_l "UNKNOWN";
        };

        try w.print("\n## {s}\n\n", .{e.name});
        try w.print("- Kind: `{s}` ({s})\n", .{ e.kind, if (e.transitive) "transitive" else "direct" });
        if (e.version) |v| try w.print("- Version: `{s}`\n", .{v});
        try w.print("- SPDX License: `{s}`\n", .{spdx});
        try w.print("- Source: `{s}`\n", .{e.resolved});
        if (e.subdir) |sd| try w.print("- Subdir: `{s}`\n", .{sd});
        if (e.commit) |cm| try w.print("- Commit: `{s}`\n", .{cm});
        try w.print("- Content SHA-256: `{s}`\n", .{e.sha256});

        var notice_files = try collectMatchingFilesSorted(allocator, e.install_path, true);
        defer {
            for (notice_files.items) |n| allocator.free(n);
            notice_files.deinit(allocator);
        }
        var license_files = try collectMatchingFilesSorted(allocator, e.install_path, false);
        defer {
            for (license_files.items) |n| allocator.free(n);
            license_files.deinit(allocator);
        }

        for (license_files.items) |fname| {
            const fp = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ e.install_path, fname });
            defer allocator.free(fp);
            if (readWholeRegularFileAlloc(allocator, fp, MAX_WHOLE_FILE_BYTES)) |txt| {
                defer allocator.free(txt);
                try writeCopyrightLines(w, txt);
            }
        }
        for (notice_files.items) |fname| {
            const fp = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ e.install_path, fname });
            defer allocator.free(fp);
            if (readWholeRegularFileAlloc(allocator, fp, MAX_WHOLE_FILE_BYTES)) |txt| {
                defer allocator.free(txt);
                try writeCopyrightLines(w, txt);
            }
        }

        for (notice_files.items) |fname| {
            const fp = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ e.install_path, fname });
            defer allocator.free(fp);
            if (readWholeRegularFileAlloc(allocator, fp, MAX_WHOLE_FILE_BYTES)) |txt| {
                defer allocator.free(txt);
                const trimmed = std.mem.trim(u8, txt, "\r\n");
                try w.print("\n### {s}\n\n```text\n{s}\n```\n", .{ fname, trimmed });
            }
        }

        for (license_files.items) |fname| {
            const fp = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ e.install_path, fname });
            defer allocator.free(fp);
            if (readWholeRegularFileAlloc(allocator, fp, MAX_WHOLE_FILE_BYTES)) |txt| {
                defer allocator.free(txt);
                const trimmed = std.mem.trim(u8, txt, "\r\n");
                try w.print("\n### {s}\n\n```text\n{s}\n```\n", .{ fname, trimmed });
            }
        }
    }

    return aw.toOwnedSlice();
}
