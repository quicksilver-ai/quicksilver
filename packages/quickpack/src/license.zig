//! Mandatory License Compliance, SPDX Detection & Attribution Preservation for `quickpack` (`qpk`).
//!
//! Ensures `qpk` NEVER copies, vendors, adapts, or installs code without verifying license compatibility:
//! - Detects SPDX licenses from:
//!   1. `quickpack.yaml` (`package.license`)
//!   2. `LICENSE`, `LICENSE.txt`, `LICENSE.md`, `LICENSE-MIT`, `LICENSE-APACHE`, `COPYING`,
//!      `COPYING.txt`, `COPYING.LESSER`, `UNLICENSE` text fingerprinting
//!   3. `Cargo.toml` (`license = "..."`), `package.json`, `pyproject.toml`
//!   4. Per-file `SPDX-License-Identifier:` headers across source files (catches GPL-infected /
//!      mixed-license files hidden inside an otherwise permissive repository!)
//! - Fail-closed enforcement against `license_policy:` (`allow`, `deny`, `allow_unknown`, `allow_copyleft`):
//!   - `.permissive`: MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC, Zlib, 0BSD, Unlicense, BSL-1.0, CC0-1.0
//!   - `.weak_copyleft`: MPL-2.0, LGPL-2.1, LGPL-3.0, EPL-2.0 (warn; blocked for vendored copy unless allowlisted)
//!   - `.strong_copyleft`: GPL-2.0, GPL-3.0, AGPL-3.0, SSPL-1.0 (BLOCKED fail-closed unless allowlisted)
//!   - `.proprietary_or_nc`: NonCommercial / Proprietary (BLOCKED fail-closed unless allowlisted)
//!   - `.unknown_or_missing`: missing LICENSE/COPYING/SPDX (BLOCKED fail-closed for code packages by default)
//! - Flags attribution requirements (Apache-2.0 / BSD / MIT / `NOTICE`) and preserves root `LICENSE` & `NOTICE`
//!   files when extracting monorepo subdirs.

const std = @import("std");
const builtin = @import("builtin");
const fsopen = @import("fsopen");
const qsyaml = @import("qsyaml");
const manifest = @import("manifest.zig");
const store = @import("store.zig");
const toml = @import("toml.zig");

const Allocator = std.mem.Allocator;
const MANIFEST_MAX_BYTES: usize = toml.default_max_bytes;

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

    pub const POLICY_KEYS = [_][]const u8{ "check", "allow", "deny", "allow_unknown", "allow_copyleft" };

    pub fn parseFromMap(a: Allocator, map: *const qsyaml.Map) !LicensePolicy {
        var pol: LicensePolicy = .{};
        errdefer pol.deinit(a);

        map.expectOnly(&POLICY_KEYS, null) catch return error.InvalidLicensePolicy;

        if (map.getOptionalBool("check", null) catch return error.InvalidLicensePolicy) |ck| {
            pol.check = ck;
        }

        if (map.getOptionalList("allow", null) catch return error.InvalidLicensePolicy) |arr| {
            for (arr) |item| {
                const s = item.asString("allow", null) catch return error.InvalidLicensePolicy;
                const trimmed = std.mem.trim(u8, s, " \t");
                if (trimmed.len == 0 or SpdxParser.parsePolicyRule(trimmed) == null) return error.InvalidLicensePolicy;
                const dup = try a.dupe(u8, trimmed);
                errdefer a.free(dup);
                try pol.allow.append(a, dup);
            }
        }
        if (map.getOptionalList("deny", null) catch return error.InvalidLicensePolicy) |arr| {
            for (arr) |item| {
                const s = item.asString("deny", null) catch return error.InvalidLicensePolicy;
                const trimmed = std.mem.trim(u8, s, " \t");
                if (trimmed.len == 0 or SpdxParser.parsePolicyRule(trimmed) == null) return error.InvalidLicensePolicy;
                const dup = try a.dupe(u8, trimmed);
                errdefer a.free(dup);
                try pol.deny.append(a, dup);
            }
        }
        if (map.getOptionalBool("allow_unknown", null) catch return error.InvalidLicensePolicy) |uv| {
            pol.allow_unknown = uv;
        }
        if (map.getOptionalBool("allow_copyleft", null) catch return error.InvalidLicensePolicy) |cv| {
            pol.allow_copyleft = cv;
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
                try qsyaml.writeScalar(w, self.allow.items[idx]);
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
                try qsyaml.writeScalar(w, self.deny.items[idx]);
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
    var s = std.mem.trim(u8, raw, " \t\r\n");
    if (std.ascii.endsWithIgnoreCase(s, "-only")) {
        s = s[0 .. s.len - "-only".len];
    } else if (std.ascii.endsWithIgnoreCase(s, "-or-later")) {
        s = s[0 .. s.len - "-or-later".len];
    } else if (s.len > 1 and s[s.len - 1] == '+') {
        s = s[0 .. s.len - 1];
    }
    return s;
}

/// Single parser owner for SPDX license expressions and `licenses.{allow,deny}` rules (#1021).
/// Precedence: parentheses > `WITH` > `AND` > `OR` / legacy `/`.
/// Operators (`AND`, `OR`, `WITH`) are matched case-insensitively to handle legacy manifests
/// while still failing closed on any malformed expression.
/// Malformed expressions (unbalanced parens, empty parens, dangling operators, trailing tokens,
/// or depth > `max_depth`) return `null` so every caller fails closed.
const SpdxParser = struct {
    input: []const u8,
    pos: usize = 0,
    depth: usize = 0,

    const max_depth: usize = 64;

    const PolicyRule = union(enum) {
        wildcard,
        atom: struct {
            base: []const u8,
            exc: ?[]const u8,
        },
    };

    const TokenKind = enum {
        lparen,
        rparen,
        slash,
        kw_and,
        kw_or,
        kw_with,
        ident,
        eof,
    };

    const Token = struct {
        kind: TokenKind,
        slice: []const u8,
    };

    fn skipWs(self: *SpdxParser) void {
        while (self.pos < self.input.len and std.ascii.isWhitespace(self.input[self.pos])) : (self.pos += 1) {}
    }

    fn nextToken(self: *SpdxParser) Token {
        self.skipWs();
        if (self.pos >= self.input.len) return .{ .kind = .eof, .slice = "" };
        const c = self.input[self.pos];
        if (c == '(') {
            self.pos += 1;
            return .{ .kind = .lparen, .slice = self.input[self.pos - 1 .. self.pos] };
        }
        if (c == ')') {
            self.pos += 1;
            return .{ .kind = .rparen, .slice = self.input[self.pos - 1 .. self.pos] };
        }
        if (c == '/') {
            self.pos += 1;
            return .{ .kind = .slash, .slice = self.input[self.pos - 1 .. self.pos] };
        }
        const start = self.pos;
        while (self.pos < self.input.len) : (self.pos += 1) {
            const ch = self.input[self.pos];
            if (std.ascii.isWhitespace(ch) or ch == '(' or ch == ')' or ch == '/') break;
        }
        const tok = self.input[start..self.pos];
        if (std.ascii.eqlIgnoreCase(tok, "AND")) return .{ .kind = .kw_and, .slice = tok };
        if (std.ascii.eqlIgnoreCase(tok, "OR")) return .{ .kind = .kw_or, .slice = tok };
        if (std.ascii.eqlIgnoreCase(tok, "WITH")) return .{ .kind = .kw_with, .slice = tok };
        return .{ .kind = .ident, .slice = tok };
    }

    fn peekToken(self: *const SpdxParser) Token {
        var copy = self.*;
        return copy.nextToken();
    }

    fn eval(
        comptime T: type,
        input: []const u8,
        ctx: anytype,
        comptime evalAtom: fn (@TypeOf(ctx), []const u8, ?[]const u8) T,
        comptime combineAnd: fn (T, T) T,
        comptime combineOr: fn (T, T) T,
    ) ?T {
        var p: SpdxParser = .{ .input = input };
        const val = p.parseOr(T, ctx, evalAtom, combineAnd, combineOr) orelse return null;
        if (p.nextToken().kind != .eof) return null;
        return val;
    }

    fn isValid(input: []const u8) bool {
        const ok = struct {
            fn atom(_: void, _: []const u8, _: ?[]const u8) bool {
                return true;
            }
            fn comb(_: bool, _: bool) bool {
                return true;
            }
        };
        return eval(bool, input, {}, ok.atom, ok.comb, ok.comb) != null;
    }

    fn parsePolicyRule(input: []const u8) ?PolicyRule {
        var p: SpdxParser = .{ .input = input };
        const first = p.nextToken();
        if (first.kind != .ident) return null;
        if (std.mem.eql(u8, first.slice, "*")) {
            return if (p.nextToken().kind == .eof) .wildcard else null;
        }
        const second = p.nextToken();
        if (second.kind == .eof) {
            return .{ .atom = .{ .base = first.slice, .exc = null } };
        }
        if (second.kind == .kw_with) {
            const exc = p.nextToken();
            if (exc.kind != .ident) return null;
            if (p.nextToken().kind != .eof) return null;
            return .{ .atom = .{ .base = first.slice, .exc = exc.slice } };
        }
        return null;
    }

    fn parseOr(
        self: *SpdxParser,
        comptime T: type,
        ctx: anytype,
        comptime evalAtom: fn (@TypeOf(ctx), []const u8, ?[]const u8) T,
        comptime combineAnd: fn (T, T) T,
        comptime combineOr: fn (T, T) T,
    ) ?T {
        var acc = self.parseAnd(T, ctx, evalAtom, combineAnd, combineOr) orelse return null;
        while (true) {
            const pk = self.peekToken().kind;
            if (pk != .kw_or and pk != .slash) break;
            _ = self.nextToken();
            const rhs = self.parseAnd(T, ctx, evalAtom, combineAnd, combineOr) orelse return null;
            acc = combineOr(acc, rhs);
        }
        return acc;
    }

    fn parseAnd(
        self: *SpdxParser,
        comptime T: type,
        ctx: anytype,
        comptime evalAtom: fn (@TypeOf(ctx), []const u8, ?[]const u8) T,
        comptime combineAnd: fn (T, T) T,
        comptime combineOr: fn (T, T) T,
    ) ?T {
        var acc = self.parsePrimary(T, ctx, evalAtom, combineAnd, combineOr) orelse return null;
        while (self.peekToken().kind == .kw_and) {
            _ = self.nextToken();
            const rhs = self.parsePrimary(T, ctx, evalAtom, combineAnd, combineOr) orelse return null;
            acc = combineAnd(acc, rhs);
        }
        return acc;
    }

    fn parsePrimary(
        self: *SpdxParser,
        comptime T: type,
        ctx: anytype,
        comptime evalAtom: fn (@TypeOf(ctx), []const u8, ?[]const u8) T,
        comptime combineAnd: fn (T, T) T,
        comptime combineOr: fn (T, T) T,
    ) ?T {
        const tok = self.nextToken();
        switch (tok.kind) {
            .lparen => {
                if (self.depth >= max_depth) return null;
                self.depth += 1;
                defer self.depth -= 1;
                const inner = self.parseOr(T, ctx, evalAtom, combineAnd, combineOr) orelse return null;
                if (self.nextToken().kind != .rparen) return null;
                return inner;
            },
            .ident => {
                if (self.peekToken().kind == .kw_with) {
                    _ = self.nextToken();
                    const exc = self.nextToken();
                    if (exc.kind != .ident) return null;
                    return evalAtom(ctx, tok.slice, exc.slice);
                }
                return evalAtom(ctx, tok.slice, null);
            },
            else => return null,
        }
    }
};

fn spdxAtomMatchesRule(base: []const u8, exc: ?[]const u8, rule: []const u8) bool {
    const parsed = SpdxParser.parsePolicyRule(rule) orelse return false;
    return switch (parsed) {
        .wildcard => true,
        .atom => |r| {
            if (r.exc) |r_exc| {
                const e = exc orelse return false;
                if (!std.ascii.eqlIgnoreCase(e, r_exc)) return false;
            }
            if (std.ascii.eqlIgnoreCase(base, r.base)) return true;
            return std.ascii.eqlIgnoreCase(stripSpdxModifiers(base), stripSpdxModifiers(r.base));
        },
    };
}

fn evalAtomInList(list: []const []u8, base: []const u8, exc: ?[]const u8) bool {
    for (list) |entry| {
        if (spdxAtomMatchesRule(base, exc, entry)) return true;
    }
    return false;
}

fn boolAnd(a: bool, b: bool) bool {
    return a and b;
}

fn boolOr(a: bool, b: bool) bool {
    return a or b;
}

fn spdxAllowedByList(spdx: []const u8, list: []const []u8) bool {
    if (list.len == 0) return false;
    return SpdxParser.eval(bool, spdx, list, evalAtomInList, boolAnd, boolOr) orelse false;
}

fn spdxDeniedByList(spdx: []const u8, list: []const []u8) bool {
    if (list.len == 0) return false;
    return SpdxParser.eval(bool, spdx, list, evalAtomInList, boolOr, boolAnd) orelse true;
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

fn evalAtomCategory(_: void, base: []const u8, _: ?[]const u8) LicenseCategory {
    return classifySingleSpdx(base);
}

fn categoryAnd(lhs: LicenseCategory, rhs: LicenseCategory) LicenseCategory {
    return if (lhs.restrictivenessRank() >= rhs.restrictivenessRank()) lhs else rhs;
}

fn categoryOr(lhs: LicenseCategory, rhs: LicenseCategory) LicenseCategory {
    return if (lhs.restrictivenessRank() <= rhs.restrictivenessRank()) lhs else rhs;
}

/// Classifies an SPDX license ID or compound SPDX expression (`A OR B`, `A AND B`, `A WITH Exc`).
/// Uses the single `SpdxParser` owner: parentheses group, `AND` binds tighter than `OR`,
/// `A OR B` picks the least restrictive alternative, `A AND B` picks the most restrictive term,
/// and malformed expressions fail closed as `.unknown_or_missing`.
pub fn classifySpdx(expr: []const u8) LicenseCategory {
    return SpdxParser.eval(LicenseCategory, expr, {}, evalAtomCategory, categoryAnd, categoryOr) orelse .unknown_or_missing;
}

fn evalAtomAttribution(_: void, base_raw: []const u8, _: ?[]const u8) bool {
    const base = stripSpdxModifiers(base_raw);
    if (std.ascii.eqlIgnoreCase(base, "Unlicense") or
        std.ascii.eqlIgnoreCase(base, "CC0-1.0") or
        std.ascii.eqlIgnoreCase(base, "0BSD") or
        std.ascii.eqlIgnoreCase(base, "WTFPL") or
        std.ascii.eqlIgnoreCase(base, "MIT-0"))
    {
        return false;
    }
    return base.len > 0;
}

pub fn spdxRequiresAttribution(spdx: []const u8) bool {
    if (std.mem.trim(u8, spdx, " \t\r\n").len == 0) return false;
    return SpdxParser.eval(bool, spdx, {}, evalAtomAttribution, boolOr, boolAnd) orelse true;
}

fn earliestOptPos(a: ?usize, b: ?usize) ?usize {
    if (a) |av| {
        if (b) |bv| return @min(av, bv);
        return av;
    }
    return b;
}

/// Fingerprints common LICENSE / COPYING file text into a canonical SPDX identifier.
/// Copyleft licenses are checked fail-closed first; among permissive licenses, the
/// earliest occurrence in the file wins so a primary MIT `LICENSE` that cross-references
/// Apache-2.0 for third-party components classifies as `MIT` rather than `Apache-2.0`.
pub fn fingerprintLicenseText(text: []const u8) ?[]const u8 {
    // Check explicit SPDX identifier inside license file first.
    if (extractSpdxFromHeader(text)) |id| {
        if (classifySpdx(id) != .unknown_or_missing) return id;
    }

    if (containsIgnoreCase(text, "Server Side Public License")) return "SSPL-1.0";
    if (containsIgnoreCase(text, "GNU AFFERO GENERAL PUBLIC LICENSE")) return "AGPL-3.0";
    if (containsIgnoreCase(text, "GNU LESSER GENERAL PUBLIC LICENSE")) {
        if (containsIgnoreCase(text, "Version 3")) return "LGPL-3.0";
        if (containsIgnoreCase(text, "Version 2.1")) return "LGPL-2.1";
        return "LGPL-2.1";
    }
    if (containsIgnoreCase(text, "GNU GENERAL PUBLIC LICENSE")) {
        if (containsIgnoreCase(text, "Version 3")) return "GPL-3.0";
        if (containsIgnoreCase(text, "Version 2")) return "GPL-2.0";
        return "GPL-3.0";
    }
    if (containsIgnoreCase(text, "Mozilla Public License Version 2.0") or
        containsIgnoreCase(text, "Mozilla Public License, v. 2.0"))
    {
        return "MPL-2.0";
    }

    // Permissive licenses: select the earliest match in the file so trailing cross-references
    // (e.g., an MIT `LICENSE` noting third-party Apache-2.0 components) do not override the
    // document's primary license.
    var best_pos: ?usize = null;
    var best_spdx: ?[]const u8 = null;

    const consider = struct {
        fn update(pos_opt: ?usize, spdx: []const u8, cur_pos: *?usize, cur_spdx: *?[]const u8) void {
            const p = pos_opt orelse return;
            if (cur_pos.* == null or p < cur_pos.*.?) {
                cur_pos.* = p;
                cur_spdx.* = spdx;
            }
        }
    }.update;

    const apache_pos: ?usize = blk_ap: {
        const hdr = if (containsIgnoreCase(text, "Version 2.0")) indexOfIgnoreCase(text, "Apache License") else null;
        const url = indexOfIgnoreCase(text, "www.apache.org/licenses/LICENSE-2.0");
        break :blk_ap earliestOptPos(hdr, url);
    };
    consider(apache_pos, "Apache-2.0", &best_pos, &best_spdx);
    consider(indexOfIgnoreCase(text, "Boost Software License"), "BSL-1.0", &best_pos, &best_spdx);
    consider(
        earliestOptPos(
            indexOfIgnoreCase(text, "free and unencumbered software released into the public domain"),
            indexOfIgnoreCase(text, "unlicense.org"),
        ),
        "Unlicense",
        &best_pos,
        &best_spdx,
    );
    const bsd0_pos: ?usize = blk_0bsd: {
        const named = indexOfIgnoreCase(text, "Zero-Clause BSD");
        const body = if (!containsIgnoreCase(text, "above copyright notice"))
            indexOfIgnoreCase(text, "Permission to use, copy, modify, and/or distribute this software for any purpose with or without fee is hereby granted")
        else
            null;
        break :blk_0bsd earliestOptPos(named, body);
    };
    consider(bsd0_pos, "0BSD", &best_pos, &best_spdx);
    consider(
        earliestOptPos(
            indexOfIgnoreCase(text, "ISC License"),
            indexOfIgnoreCase(text, "Permission to use, copy, modify, and/or distribute this software for any purpose with or without fee is hereby granted, provided that the above copyright notice"),
        ),
        "ISC",
        &best_pos,
        &best_spdx,
    );
    const zlib_pos: ?usize = blk_zlib: {
        const named = indexOfIgnoreCase(text, "zlib License");
        const body = if (containsIgnoreCase(text, "Altered source versions must be plainly marked"))
            indexOfIgnoreCase(text, "This software is provided 'as-is'")
        else
            null;
        break :blk_zlib earliestOptPos(named, body);
    };
    consider(zlib_pos, "Zlib", &best_pos, &best_spdx);
    const mit_pos: ?usize = blk_mit: {
        const named = indexOfIgnoreCase(text, "MIT License");
        const body = if (containsIgnoreCase(text, "without restriction"))
            indexOfIgnoreCase(text, "Permission is hereby granted, free of charge")
        else
            null;
        break :blk_mit earliestOptPos(named, body);
    };
    consider(mit_pos, "MIT", &best_pos, &best_spdx);
    if (indexOfIgnoreCase(text, "Redistribution and use in source and binary forms")) |bsd_pos| {
        const bsd_id = if (containsIgnoreCase(text, "Neither the name of") or containsIgnoreCase(text, "nor the names of its contributors"))
            "BSD-3-Clause"
        else
            "BSD-2-Clause";
        consider(bsd_pos, bsd_id, &best_pos, &best_spdx);
    }
    consider(
        earliestOptPos(
            indexOfIgnoreCase(text, "CC0 1.0 Universal"),
            indexOfIgnoreCase(text, "Creative Commons Zero"),
        ),
        "CC0-1.0",
        &best_pos,
        &best_spdx,
    );
    if (best_spdx) |spdx| return spdx;

    if (containsIgnoreCase(text, "NonCommercial") or
        containsIgnoreCase(text, "non-commercial use only") or
        containsIgnoreCase(text, "Non-Commercial"))
    {
        return "NonCommercial";
    }
    if (containsIgnoreCase(text, "Proprietary") or
        (containsIgnoreCase(text, "All rights reserved") and !containsIgnoreCase(text, "Redistribution")))
    {
        return "Proprietary";
    }
    return null;
}

/// Extracts the SPDX expression from a `SPDX-License-Identifier:` line inside `header_text`.
pub fn extractSpdxFromHeader(header_text: []const u8) ?[]const u8 {
    const marker = "SPDX-License-Identifier:";
    var lines = std.mem.splitScalar(u8, header_text, '\n');
    while (lines.next()) |raw_line| {
        const idx = indexOfIgnoreCase(raw_line, marker) orelse continue;
        var rest = std.mem.trim(u8, raw_line[idx + marker.len ..], " \t\r");
        // Strip trailing C/HTML/Lua/shell comment closers (`*/`, `-->`, `#`).
        if (std.mem.indexOf(u8, rest, "*/")) |end| rest = rest[0..end];
        if (std.mem.indexOf(u8, rest, "-->")) |end| rest = rest[0..end];
        rest = std.mem.trim(u8, rest, " \t\r\"';,");
        if (rest.len > 0 and rest.len <= 128) return rest;
    }
    return null;
}

// ── File Helpers (No-Follow / Symlink Safe) ──────────────────────────────────
// All reads go through a `store.Dir` handle: opens use O_NOFOLLOW|O_NONBLOCK and
// check S_IFREG on the same fd (store.readRegularPrefixAlloc).

const LICENSE_FILENAMES = [_][]const u8{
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

pub fn isLicenseFileName(name: []const u8) bool {
    for (LICENSE_FILENAMES) |cand| {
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

fn isSourceFileForSpdxScan(name: []const u8) bool {
    const exts = [_][]const u8{
        ".zig", ".c",    ".h",     ".cpp", ".cc",  ".cxx",   ".hpp",   ".hh",  ".hxx",
        ".m",   ".mm",   ".metal", ".rs",  ".py",  ".js",    ".ts",    ".mjs", ".cjs",
        ".sh",  ".bash", ".cu",    ".cuh", ".hip", ".swift", ".cmake", ".mk",  ".txt",
    };
    if (std.ascii.eqlIgnoreCase(name, "CMakeLists.txt") or std.ascii.eqlIgnoreCase(name, "Makefile")) return true;
    for (exts) |ext| {
        if (std.ascii.endsWithIgnoreCase(name, ext)) return true;
    }
    return false;
}

fn recordManifestError(
    allocator: Allocator,
    report: *LicenseReport,
    err_path: *?[]u8,
    err_reason: *?[]const u8,
    path: []const u8,
    reason: []const u8,
) Allocator.Error!void {
    try report.addFinding(path, "UNKNOWN", false);
    if (err_path.* == null) {
        err_path.* = try allocator.dupe(u8, path);
        err_reason.* = reason;
    }
}

fn fingerprintReferencedLicenseFile(
    allocator: Allocator,
    report: *LicenseReport,
    err_path: *?[]u8,
    err_reason: *?[]const u8,
    dir: *const store.Dir,
    manifest_path: []const u8,
    rel_file: []const u8,
) Allocator.Error!void {
    const trimmed = std.mem.trim(u8, rel_file, " \t");
    if (trimmed.len == 0) {
        try recordManifestError(allocator, report, err_path, err_reason, manifest_path, "referenced license file path is empty (fail-closed)");
        return;
    }
    const fd = dir.openTreeFile(trimmed) catch {
        try recordManifestError(allocator, report, err_path, err_reason, manifest_path, "referenced license file is missing, unreadable, or escapes package root (fail-closed)");
        return;
    };
    defer _ = std.c.close(fd);
    const ltxt = store.readFdPrefixAlloc(allocator, fd, 64 * 1024) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        try recordManifestError(allocator, report, err_path, err_reason, manifest_path, "referenced license file could not be read (fail-closed)");
        return;
    };
    defer allocator.free(ltxt);
    const ref_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir.path, trimmed });
    defer allocator.free(ref_path);
    const fp = fingerprintLicenseText(ltxt) orelse "UNKNOWN";
    try report.addFinding(ref_path, fp, false);
}

fn collectCargoTomlLicense(
    allocator: Allocator,
    report: *LicenseReport,
    err_path: *?[]u8,
    err_reason: *?[]const u8,
    dir: *const store.Dir,
    child_path: []const u8,
    text: []const u8,
) Allocator.Error!void {
    var doc = toml.parse(allocator, text, .{ .max_bytes = MANIFEST_MAX_BYTES }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            try recordManifestError(allocator, report, err_path, err_reason, child_path, "Cargo.toml could not be parsed for license verification (fail-closed)");
            return;
        },
    };
    defer doc.deinit();

    if (doc.field("package", "license")) |val| {
        switch (val.*) {
            .string => |s| {
                const trimmed = std.mem.trim(u8, s, " \t");
                if (trimmed.len == 0) {
                    try recordManifestError(allocator, report, err_path, err_reason, child_path, "Cargo.toml package.license is empty (fail-closed)");
                } else {
                    try report.addFinding(child_path, trimmed, false);
                }
            },
            .table => |*lt| {
                if (lt.entries.count() == 1 and lt.getBool("workspace") == true) {
                    const ws_val = doc.field("workspace.package", "license") orelse {
                        try report.addFinding(child_path, "UNKNOWN", false);
                        try report.addWarning("Cargo.toml declares license.workspace = true without workspace.package.license in the same file");
                        return;
                    };
                    switch (ws_val.*) {
                        .string => |ws| {
                            const trimmed = std.mem.trim(u8, ws, " \t");
                            if (trimmed.len == 0) {
                                try recordManifestError(allocator, report, err_path, err_reason, child_path, "Cargo.toml workspace.package.license is empty (fail-closed)");
                            } else {
                                try report.addFinding(child_path, trimmed, false);
                            }
                        },
                        else => {
                            try recordManifestError(allocator, report, err_path, err_reason, child_path, "Cargo.toml workspace.package.license is not a string (fail-closed)");
                        },
                    }
                } else {
                    try recordManifestError(allocator, report, err_path, err_reason, child_path, "Cargo.toml package.license has unsupported table form (fail-closed)");
                }
            },
            else => {
                try recordManifestError(allocator, report, err_path, err_reason, child_path, "Cargo.toml package.license is not a string or workspace inheritance (fail-closed)");
            },
        }
        return;
    }

    if (doc.field("package", "license-file")) |lf_val| {
        switch (lf_val.*) {
            .string => |lf| {
                try fingerprintReferencedLicenseFile(allocator, report, err_path, err_reason, dir, child_path, lf);
            },
            .table => |*lt| {
                if (lt.entries.count() == 1 and lt.getBool("workspace") == true) {
                    const ws_lf = doc.field("workspace.package", "license-file") orelse {
                        try report.addFinding(child_path, "UNKNOWN", false);
                        try report.addWarning("Cargo.toml declares license-file.workspace = true without workspace.package.license-file in the same file");
                        return;
                    };
                    switch (ws_lf.*) {
                        .string => |lf| try fingerprintReferencedLicenseFile(allocator, report, err_path, err_reason, dir, child_path, lf),
                        else => try recordManifestError(allocator, report, err_path, err_reason, child_path, "Cargo.toml workspace.package.license-file is not a string (fail-closed)"),
                    }
                } else {
                    try recordManifestError(allocator, report, err_path, err_reason, child_path, "Cargo.toml package.license-file has unsupported table form (fail-closed)");
                }
            },
            else => {
                try recordManifestError(allocator, report, err_path, err_reason, child_path, "Cargo.toml package.license-file is not a string (fail-closed)");
            },
        }
        return;
    }

    // Workspace-root Cargo.toml (no package section, only workspace.package.license).
    if (doc.table("package") == null) {
        if (doc.field("workspace.package", "license")) |ws_val| {
            switch (ws_val.*) {
                .string => |ws| {
                    const trimmed = std.mem.trim(u8, ws, " \t");
                    if (trimmed.len == 0) {
                        try recordManifestError(allocator, report, err_path, err_reason, child_path, "Cargo.toml workspace.package.license is empty (fail-closed)");
                    } else {
                        try report.addFinding(child_path, trimmed, false);
                    }
                },
                else => {
                    try recordManifestError(allocator, report, err_path, err_reason, child_path, "Cargo.toml workspace.package.license is not a string (fail-closed)");
                },
            }
        }
    }
}

fn collectPyprojectTomlLicense(
    allocator: Allocator,
    report: *LicenseReport,
    err_path: *?[]u8,
    err_reason: *?[]const u8,
    dir: *const store.Dir,
    child_path: []const u8,
    text: []const u8,
) Allocator.Error!void {
    var doc = toml.parse(allocator, text, .{ .max_bytes = MANIFEST_MAX_BYTES }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            try recordManifestError(allocator, report, err_path, err_reason, child_path, "pyproject.toml could not be parsed for license verification (fail-closed)");
            return;
        },
    };
    defer doc.deinit();

    const val = doc.field("project", "license") orelse return;
    switch (val.*) {
        .string => |s| {
            const trimmed = std.mem.trim(u8, s, " \t");
            if (trimmed.len == 0) {
                try recordManifestError(allocator, report, err_path, err_reason, child_path, "pyproject.toml project.license is empty (fail-closed)");
            } else {
                try report.addFinding(child_path, trimmed, false);
            }
        },
        .table => |*lt| {
            if (lt.entries.count() == 1) {
                if (lt.getString("text")) |s| {
                    const trimmed = std.mem.trim(u8, s, " \t");
                    if (trimmed.len == 0) {
                        try recordManifestError(allocator, report, err_path, err_reason, child_path, "pyproject.toml project.license.text is empty (fail-closed)");
                    } else {
                        try report.addFinding(child_path, trimmed, false);
                    }
                    return;
                }
                if (lt.getString("file")) |f| {
                    try fingerprintReferencedLicenseFile(allocator, report, err_path, err_reason, dir, child_path, f);
                    return;
                }
            }
            try recordManifestError(allocator, report, err_path, err_reason, child_path, "pyproject.toml project.license has invalid table form (fail-closed)");
        },
        else => {
            try recordManifestError(allocator, report, err_path, err_reason, child_path, "pyproject.toml project.license is not a string or table (fail-closed)");
        },
    }
}

fn collectPackageJsonLicense(
    allocator: Allocator,
    report: *LicenseReport,
    err_path: *?[]u8,
    err_reason: *?[]const u8,
    child_path: []const u8,
    text: []const u8,
) Allocator.Error!void {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, text, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            try recordManifestError(allocator, report, err_path, err_reason, child_path, "package.json could not be parsed for license verification (fail-closed)");
            return;
        },
    };
    defer parsed.deinit();
    if (parsed.value != .object) {
        try recordManifestError(allocator, report, err_path, err_reason, child_path, "package.json root must be an object for license verification (fail-closed)");
        return;
    }
    const lv = parsed.value.object.get("license") orelse return;
    if (lv != .string) {
        try recordManifestError(allocator, report, err_path, err_reason, child_path, "package.json license field is not a string (fail-closed)");
        return;
    }
    const trimmed = std.mem.trim(u8, lv.string, " \t");
    if (trimmed.len == 0) {
        try recordManifestError(allocator, report, err_path, err_reason, child_path, "package.json license field is empty (fail-closed)");
        return;
    }
    try report.addFinding(child_path, trimmed, false);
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
        from_source_header: bool,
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
            .from_source_header = from_source_header,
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

const MAX_SPDX_SCAN_DEPTH: usize = 32;

fn scanSourceSpdxHeadersRec(
    allocator: Allocator,
    report: *LicenseReport,
    err_path: *?[]u8,
    err_reason: *?[]const u8,
    dir: *const store.Dir,
    depth: usize,
) Allocator.Error!void {
    if (depth > MAX_SPDX_SCAN_DEPTH) {
        try recordManifestError(
            allocator,
            report,
            err_path,
            err_reason,
            dir.path,
            "directory nesting exceeded SPDX source scan limit of 32 levels (fail-closed)",
        );
        return;
    }
    var it = dir.iterate() catch {
        try recordManifestError(
            allocator,
            report,
            err_path,
            err_reason,
            dir.path,
            "directory could not be listed for SPDX source scan (fail-closed)",
        );
        return;
    };
    defer it.deinit();

    while (it.next() catch {
        try recordManifestError(
            allocator,
            report,
            err_path,
            err_reason,
            dir.path,
            "directory entry could not be read for SPDX source scan (fail-closed)",
        );
        return;
    }) |ent| {
        const name = ent.name;
        if (manifest.isGitMetadataSegment(name)) continue;
        const child_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir.path, name });
        defer allocator.free(child_path);
        if (ent.kind == .directory) {
            var sub = dir.openSubdir(name) catch {
                try recordManifestError(
                    allocator,
                    report,
                    err_path,
                    err_reason,
                    child_path,
                    "subdirectory could not be opened for SPDX source scan (fail-closed)",
                );
                continue;
            };
            defer sub.close();
            try scanSourceSpdxHeadersRec(allocator, report, err_path, err_reason, &sub, depth + 1);
        } else if (ent.kind == .file and isSourceFileForSpdxScan(name)) {
            if (dir.readRegularPrefix(name, 4096)) |hdr| {
                defer allocator.free(hdr);
                if (extractSpdxFromHeader(hdr)) |spdx| {
                    try report.addFinding(child_path, spdx, true);
                }
            } else |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                try recordManifestError(
                    allocator,
                    report,
                    err_path,
                    err_reason,
                    child_path,
                    "source file could not be read for SPDX header verification (fail-closed)",
                );
            }
        }
    }
}

/// Scans the package directory behind `dir` for all license declarations
/// (`quickpack.yaml`, `LICENSE*`/`COPYING*`/`NOTICE*`, `Cargo.toml`,
/// `package.json`, `pyproject.toml`, and per-file `SPDX-License-Identifier:`
/// headers) and evaluates fail-closed compliance against `policy_opt`.
/// Every file is read through the handle; report paths use `dir.path`.
/// When `is_code_pkg` is true (`backend`, `kernel`, `lib`), missing license
/// metadata fails closed unless `policy.allow_unknown == true`.
pub fn checkPackageLicense(
    allocator: Allocator,
    io: std.Io,
    dir: *const store.Dir,
    is_code_pkg: bool,
    policy_opt: ?*const LicensePolicy,
) Allocator.Error!LicenseReport {
    _ = io;
    var report = LicenseReport.init(allocator);
    errdefer report.deinit();

    var manifest_err_path: ?[]u8 = null;
    defer if (manifest_err_path) |p| allocator.free(p);
    var manifest_err_reason: ?[]const u8 = null;

    // 1. Check `quickpack.yaml` and synthesized `.quickpack-adapted.yaml` (`package.license`),
    //    reading the whole file (up to 4 MiB) and failing closed on any size, read, or parse error.
    for ([_][]const u8{ "quickpack.yaml", ".quickpack-adapted.yaml" }) |manifest_name| {
        const qpk_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir.path, manifest_name });
        defer allocator.free(qpk_path);
        const qtxt = dir.readRegular(manifest_name, MANIFEST_MAX_BYTES) catch |err| switch (err) {
            error.NotInstalled => continue,
            error.OutOfMemory => return error.OutOfMemory,
            error.FileTooBig => {
                try recordManifestError(allocator, &report, &manifest_err_path, &manifest_err_reason, qpk_path, "manifest exceeds 4 MiB limit for license verification (fail-closed)");
                continue;
            },
            else => {
                try recordManifestError(allocator, &report, &manifest_err_path, &manifest_err_reason, qpk_path, "manifest could not be read as a regular file for license verification (fail-closed)");
                continue;
            },
        };
        defer allocator.free(qtxt);
        var doc = qsyaml.parse(allocator, qtxt, .{ .max_bytes = MANIFEST_MAX_BYTES }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                try recordManifestError(allocator, &report, &manifest_err_path, &manifest_err_reason, qpk_path, "manifest could not be parsed for license verification (fail-closed)");
                continue;
            },
        };
        defer doc.deinit();
        const rm = doc.asMap(null) catch {
            try recordManifestError(allocator, &report, &manifest_err_path, &manifest_err_reason, qpk_path, "manifest root must be a mapping for license verification (fail-closed)");
            continue;
        };
        const pkg_m = (rm.getOptionalMap("package", null) catch {
            try recordManifestError(allocator, &report, &manifest_err_path, &manifest_err_reason, qpk_path, "manifest package section is invalid for license verification (fail-closed)");
            continue;
        }) orelse rm;
        const lic_opt = pkg_m.getOptionalString("license", null) catch {
            try recordManifestError(allocator, &report, &manifest_err_path, &manifest_err_reason, qpk_path, "manifest package.license field is not a valid string (fail-closed)");
            continue;
        };
        if (lic_opt) |lic| {
            const trimmed = std.mem.trim(u8, lic, " \t");
            if (trimmed.len == 0) {
                try recordManifestError(allocator, &report, &manifest_err_path, &manifest_err_reason, qpk_path, "manifest package.license is empty (fail-closed)");
            } else {
                try report.addFinding(qpk_path, trimmed, false);
            }
        }
    }

    // 2. Scan top-level directory for `LICENSE*`, `COPYING*`, `UNLICENSE*`, `NOTICE*`, and ecosystem manifests.
    var root_has_mit = false;
    var root_has_apache = false;
    var root_has_named_mit = false;
    var root_has_named_apache = false;

    if (dir.iterate()) |it_val| {
        var it = it_val;
        defer it.deinit();
        while (it.next() catch null) |ent| {
            const name = ent.name;
            const child = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir.path, name });
            defer allocator.free(child);

            if (isNoticeFileName(name)) {
                report.has_notice_file = true;
                report.requires_attribution = true;
                continue;
            }
            if (isLicenseFileName(name)) {
                report.has_license_file = true;
                if (dir.readRegularPrefix(name, 64 * 1024)) |ltxt| {
                    defer allocator.free(ltxt);
                    const fp = fingerprintLicenseText(ltxt) orelse "UNKNOWN";
                    try report.addFinding(child, fp, false);
                    if (std.ascii.eqlIgnoreCase(fp, "MIT")) {
                        root_has_mit = true;
                        if (std.ascii.eqlIgnoreCase(name, "LICENSE-MIT")) root_has_named_mit = true;
                    }
                    if (std.ascii.eqlIgnoreCase(fp, "Apache-2.0")) {
                        root_has_apache = true;
                        if (std.ascii.eqlIgnoreCase(name, "LICENSE-APACHE") or
                            std.ascii.eqlIgnoreCase(name, "LICENSE-APACHE-2.0"))
                        {
                            root_has_named_apache = true;
                        }
                    }
                } else |err| {
                    if (err == error.OutOfMemory) return error.OutOfMemory;
                }
                continue;
            }
            if (std.mem.eql(u8, name, "Cargo.toml")) {
                const ctxt = dir.readRegular(name, MANIFEST_MAX_BYTES) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.FileTooBig => {
                        try recordManifestError(allocator, &report, &manifest_err_path, &manifest_err_reason, child, "Cargo.toml exceeds 4 MiB limit for license verification (fail-closed)");
                        continue;
                    },
                    else => {
                        try recordManifestError(allocator, &report, &manifest_err_path, &manifest_err_reason, child, "Cargo.toml could not be read as a regular file for license verification (fail-closed)");
                        continue;
                    },
                };
                defer allocator.free(ctxt);
                try collectCargoTomlLicense(allocator, &report, &manifest_err_path, &manifest_err_reason, dir, child, ctxt);
            } else if (std.mem.eql(u8, name, "pyproject.toml")) {
                const ptxt = dir.readRegular(name, MANIFEST_MAX_BYTES) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.FileTooBig => {
                        try recordManifestError(allocator, &report, &manifest_err_path, &manifest_err_reason, child, "pyproject.toml exceeds 4 MiB limit for license verification (fail-closed)");
                        continue;
                    },
                    else => {
                        try recordManifestError(allocator, &report, &manifest_err_path, &manifest_err_reason, child, "pyproject.toml could not be read as a regular file for license verification (fail-closed)");
                        continue;
                    },
                };
                defer allocator.free(ptxt);
                try collectPyprojectTomlLicense(allocator, &report, &manifest_err_path, &manifest_err_reason, dir, child, ptxt);
            } else if (std.mem.eql(u8, name, "package.json")) {
                const jtxt = dir.readRegular(name, MANIFEST_MAX_BYTES) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.FileTooBig => {
                        try recordManifestError(allocator, &report, &manifest_err_path, &manifest_err_reason, child, "package.json exceeds 4 MiB limit for license verification (fail-closed)");
                        continue;
                    },
                    else => {
                        try recordManifestError(allocator, &report, &manifest_err_path, &manifest_err_reason, child, "package.json could not be read as a regular file for license verification (fail-closed)");
                        continue;
                    },
                };
                defer allocator.free(jtxt);
                try collectPackageJsonLicense(allocator, &report, &manifest_err_path, &manifest_err_reason, child, jtxt);
            }
        }
    } else |_| {}

    // 3. Scan all source files recursively for `SPDX-License-Identifier:` headers.
    try scanSourceSpdxHeadersRec(allocator, &report, &manifest_err_path, &manifest_err_reason, dir, 0);

    // 4. Determine primary license summary:
    //    - Rust-style `LICENSE-MIT` + `LICENSE-APACHE*` (with or without a generic `LICENSE`
    //      explaining the dual license) is dual-licensed (`MIT OR Apache-2.0`).
    //    - A primary `LICENSE` (MIT) alongside `LICENSE-APACHE*` without `LICENSE-MIT`
    //      (e.g. third-party components) is conjunctive (`MIT AND Apache-2.0`).
    if (root_has_mit and root_has_apache) {
        const is_rust_dual = root_has_named_mit and root_has_named_apache;
        report.primary_license = try allocator.dupe(u8, if (is_rust_dual) "MIT OR Apache-2.0" else "MIT AND Apache-2.0");
        report.primary_category = .permissive;
    }
    if (report.primary_license == null) {
        for (report.findings.items) |f| {
            if (!f.from_source_header and f.category != .unknown_or_missing) {
                report.primary_license = try allocator.dupe(u8, f.spdx);
                report.primary_category = f.category;
                break;
            }
        }
    }
    if (report.primary_license == null and report.findings.items.len > 0) {
        report.primary_license = try allocator.dupe(u8, report.findings.items[0].spdx);
        report.primary_category = report.findings.items[0].category;
    }

    if (report.primary_license) |pl| {
        if (spdxRequiresAttribution(pl)) report.requires_attribution = true;
    }

    // 5. Evaluate fail-closed compliance uniformly across ALL packages and ALL findings
    // (catching hidden GPL/denied SPDX source headers inside an otherwise permissive repo!).
    // When `licenses.check: false`, skip blocking while still recording SPDX + attribution.
    const default_pol: LicensePolicy = .{};
    const pol = policy_opt orelse &default_pol;
    const has_explicit_allow = pol.allow.items.len > 0;
    const allow_all = pol.allowsWildcard();

    if (pol.check) {
        if (manifest_err_path) |ep| {
            // A wildcard allow list only waives manifest errors when `deny` is empty; if any
            // license is denied, an unparseable/oversized manifest could hide a denied license.
            if (!allow_all or pol.deny.items.len > 0) {
                try report.setBlocked(ep, "UNKNOWN", manifest_err_reason.?);
            }
        }
        for (report.findings.items) |f| {
            if (pol.isExplicitlyDenied(f.spdx)) {
                const reason = if (SpdxParser.isValid(f.spdx))
                    "explicitly denied by licenses.deny"
                else
                    "license expression could not be parsed for licenses.deny verification (fail-closed)";
                try report.setBlocked(f.path, f.spdx, reason);
                break;
            }
            if (allow_all) continue;
            if (has_explicit_allow) {
                if (pol.isExplicitlyAllowed(f.spdx)) continue;
                if (f.category == .unknown_or_missing and pol.allow_unknown) continue;
                if ((f.category == .weak_copyleft or f.category == .strong_copyleft) and pol.allow_copyleft) continue;
                const reason = if (f.from_source_header)
                    "source SPDX-License-Identifier is not in licenses.allow (fail-closed)"
                else
                    "detected license is not in licenses.allow (fail-closed)";
                try report.setBlocked(f.path, f.spdx, reason);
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
                        const reason = if (f.from_source_header)
                            "strong-copyleft SPDX-License-Identifier detected in source file (fail-closed)"
                        else
                            "strong-copyleft license blocked by default (add to licenses.allow to permit)";
                        try report.setBlocked(f.path, f.spdx, reason);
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

        // 6. Missing license check: fail-closed uniformly across ALL packages unless `allow_unknown: true` or `allow: ["*"]`!
        if (!report.blocked and report.findings.items.len == 0) {
            if (!pol.allow_unknown and !allow_all) {
                try report.setBlocked(
                    dir.path,
                    "MISSING",
                    "no LICENSE/COPYING file, package.license, or SPDX-License-Identifier found (fail-closed)",
                );
            } else {
                try report.addWarning("no LICENSE/SPDX metadata found (allowed by licenses policy)");
            }
        }
    }
    _ = is_code_pkg;

    // Attribution advisory when Apache-2.0 / NOTICE is present.
    if (report.has_notice_file) {
        try report.addWarning("NOTICE file present: preserve LICENSE and NOTICE attribution when redistributing");
    }

    return report;
}

/// Opens a caller-named directory (source adapter dir, staging install dir,
/// CLI target) and runs `checkPackageLicense` on the handle. A missing
/// directory produces the same fail-closed MISSING report as before.
pub fn checkPackageLicenseAt(
    allocator: Allocator,
    io: std.Io,
    pkg_dir: []const u8,
    is_code_pkg: bool,
    policy_opt: ?*const LicensePolicy,
) !LicenseReport {
    const clean = std.mem.trimEnd(u8, pkg_dir, "/");
    if (clean.len == 0) return LicenseReport.init(allocator);
    var dir = store.Dir.openPath(allocator, clean) catch |err| switch (err) {
        error.NotInstalled => {
            var report = LicenseReport.init(allocator);
            const default_pol: LicensePolicy = .{};
            const pol = policy_opt orelse &default_pol;
            if (pol.check and !pol.allow_unknown and !pol.allowsWildcard()) {
                report.setBlocked(clean, "MISSING", "no LICENSE/COPYING file, package.license, or SPDX-License-Identifier found (fail-closed)") catch {
                    report.deinit();
                    return error.OutOfMemory;
                };
            }
            return report;
        },
        else => return error.IoFailed,
    };
    defer dir.close();
    return checkPackageLicense(allocator, io, &dir, is_code_pkg, policy_opt);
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

    var src_dir = try store.Dir.openPath(allocator, clean_root);
    defer src_dir.close();
    var dst_dir = try store.Dir.openPath(allocator, clean_dst);
    defer dst_dir.close();

    _ = io;
    var dst_has_license = false;
    var dst_has_notice = false;
    {
        var dit = try dst_dir.iterate();
        defer dit.deinit();
        while (try dit.next()) |ent| {
            const name = ent.name;
            if (isLicenseFileName(name)) dst_has_license = true;
            if (isNoticeFileName(name)) dst_has_notice = true;
        }
    }

    if (dst_has_license and dst_has_notice) return;

    var root_it = try src_dir.iterate();
    defer root_it.deinit();

    while (try root_it.next()) |ent| {
        const name = ent.name;
        const want = (!dst_has_license and isLicenseFileName(name)) or (!dst_has_notice and isNoticeFileName(name));
        if (!want) continue;

        const data = src_dir.readRegular(name, 256 * 1024) catch |err| {
            std.debug.print("qpk: failed to read monorepo attribution file '{s}/{s}': {s}\n", .{ clean_root, name, @errorName(err) });
            return err;
        };
        defer allocator.free(data);

        try fsopen.replaceFile(allocator, dst_dir.fd, name, data, .{ .source = .project, .max_bytes = 0 });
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
    sha256: []const u8,
    transitive: bool = false,
};

fn collectMatchingFilesSorted(
    allocator: Allocator,
    dir: *const store.Dir,
    want_notice: bool,
) Allocator.Error!std.ArrayListUnmanaged([]u8) {
    var names: std.ArrayListUnmanaged([]u8) = .empty;
    errdefer {
        for (names.items) |n| allocator.free(n);
        names.deinit(allocator);
    }

    var it = dir.iterate() catch return names;
    defer it.deinit();

    while (it.next() catch null) |ent| {
        const name = ent.name;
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

fn isAttributionCopyrightLine(line: []const u8) bool {
    if (line.len == 0 or line.len > 200) return false;
    // Exclude Apache-2.0 appendix and generic template placeholders.
    if (containsIgnoreCase(line, "[yyyy]") or
        containsIgnoreCase(line, "[name of copyright owner]") or
        containsIgnoreCase(line, "[year]") or
        containsIgnoreCase(line, "[fullname]"))
    {
        return false;
    }
    var s = line;
    while (s.len > 0) {
        if (std.mem.startsWith(u8, s, "//") or std.mem.startsWith(u8, s, "/*")) {
            s = std.mem.trimStart(u8, s[2..], " \t");
        } else if (std.ascii.startsWithIgnoreCase(s, "(c)")) {
            s = std.mem.trimStart(u8, s[3..], " \t");
        } else if (std.mem.startsWith(u8, s, "\xC2\xA9")) {
            s = std.mem.trimStart(u8, s[2..], " \t");
        } else if (s[0] == '-' or s[0] == '*' or s[0] == '#') {
            s = std.mem.trimStart(u8, s[1..], " \t");
        } else break;
    }
    if (s.len == 0) return false;
    const is_cp = std.ascii.startsWithIgnoreCase(s, "Copyright") or
        std.ascii.startsWithIgnoreCase(s, "Portions Copyright");
    if (!is_cp) return false;
    // Exclude Apache/MIT license prose headings that begin with "Copyright License/Owner/notice".
    if (std.ascii.startsWithIgnoreCase(s, "Copyright License") or
        std.ascii.startsWithIgnoreCase(s, "Copyright Owner") or
        std.ascii.startsWithIgnoreCase(s, "Copyright notice"))
    {
        return false;
    }
    return true;
}

fn collectCopyrightLines(
    allocator: Allocator,
    text: []const u8,
    seen: *std.StringHashMapUnmanaged(void),
    out: *std.ArrayListUnmanaged([]u8),
) Allocator.Error!void {
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (!isAttributionCopyrightLine(line)) continue;
        if (seen.contains(line)) continue;
        try out.ensureUnusedCapacity(allocator, 1);
        const owned = try allocator.dupe(u8, line);
        errdefer allocator.free(owned);
        try seen.put(allocator, owned, {});
        out.appendAssumeCapacity(owned);
    }
}

/// Notices text for a lock with no entries (no package folder to open).
pub fn generateNoticesEmpty(allocator: Allocator, project_name: []const u8, project_version: []const u8) ![]u8 {
    return std.fmt.allocPrint(
        allocator,
        "# Third-Party Software Notices\n\nGenerated automatically by `quickpack` (`qpk`) for **{s}@{s}**.\n\n_No third-party dependencies locked._\n",
        .{ project_name, project_version },
    );
}

fn openNoticeDir(st: *const store.Store, e: NoticeEntryInput) !store.Dir {
    var opened = try st.openPackageSection(e.kind, e.name);
    return switch (opened) {
        .ok => |d| d,
        .missing => |*issue| {
            issue.deinit(st.allocator);
            return error.PackageNotInstalled;
        },
        .wrong_type => |*issue| {
            defer issue.deinit(st.allocator);
            std.debug.print("qpk notices: package folder for '{s}' is not accessible (symlink or wrong type) ({s})\n", .{ e.name, issue.path });
            return error.PathEscape;
        },
        .unreadable => |*issue| {
            defer issue.deinit(st.allocator);
            std.debug.print("qpk notices: package folder for '{s}' {s} ({s})\n", .{ e.name, issue.reason, issue.path });
            return error.IoFailed;
        },
    };
}

/// Deterministically generates `THIRD_PARTY_NOTICES.md` covering every direct and transitive
/// package in `quickpack.lock` (sorted by name, preserving copyright lines and full `NOTICE` /
/// `LICENSE` file texts). Every package is opened through `st`; when any
/// package folder is missing, nothing is generated and the missing packages are named.
pub fn generateNotices(
    allocator: Allocator,
    io: std.Io,
    st: *const store.Store,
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

    // Fail closed before building any text if a package folder is missing or unsafe.
    var missing: std.ArrayListUnmanaged([]const u8) = .empty;
    defer missing.deinit(allocator);
    for (entries) |e| {
        var opened = try st.openPackageSection(e.kind, e.name);
        defer opened.deinit(st.allocator);
        switch (opened) {
            .ok => {},
            .missing => {
                try missing.append(allocator, e.name);
                continue;
            },
            .wrong_type => |issue| {
                std.debug.print("qpk notices: package folder for '{s}' is not accessible (symlink or wrong type) ({s})\n", .{ e.name, issue.path });
                return error.PathEscape;
            },
            .unreadable => |issue| {
                std.debug.print("qpk notices: package folder for '{s}' {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                return error.IoFailed;
            },
        }
    }
    if (missing.items.len > 0) {
        std.debug.print("qpk notices: packages not installed:", .{});
        for (missing.items) |n| std.debug.print(" {s}", .{n});
        std.debug.print("\n", .{});
        return error.PackageNotInstalled;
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
            var d = try openNoticeDir(st, e);
            defer d.close();
            var rep = try checkPackageLicense(allocator, io, &d, true, null);
            defer rep.deinit();
            if (rep.primary_license) |pl| {
                live_lic_owned = try allocator.dupe(u8, pl);
                break :blk_l live_lic_owned.?;
            }
            break :blk_l "UNKNOWN";
        };
        const ver = e.version orelse "-";
        const scope = if (e.transitive) "transitive" else "direct";
        const display_hex = if (manifest.parseTreeDigest(e.sha256)) |td| td.hex else |_| e.sha256;
        const short_sha = display_hex[0..@min(display_hex.len, 16)];
        try w.print("| `{s}` | `{s}` | `{s}` | {s} | `{s}` | `{s}` |\n", .{
            e.name, ver, spdx, scope, e.resolved, short_sha,
        });
    }

    try w.writeAll("\n---\n");

    for (order) |idx| {
        const e = entries[idx];
        var d = try openNoticeDir(st, e);
        defer d.close();
        var live_lic_owned: ?[]u8 = null;
        defer if (live_lic_owned) |s| allocator.free(s);
        const spdx = e.license orelse blk_l: {
            var rep = try checkPackageLicense(allocator, io, &d, true, null);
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

        var notice_files = try collectMatchingFilesSorted(allocator, &d, true);
        defer {
            for (notice_files.items) |n| allocator.free(n);
            notice_files.deinit(allocator);
        }
        var license_files = try collectMatchingFilesSorted(allocator, &d, false);
        defer {
            for (license_files.items) |n| allocator.free(n);
            license_files.deinit(allocator);
        }

        // Emit one deduplicated `- Attribution:` section across all LICENSE and NOTICE files.
        var attribution_lines: std.ArrayListUnmanaged([]u8) = .empty;
        defer {
            for (attribution_lines.items) |l| allocator.free(l);
            attribution_lines.deinit(allocator);
        }
        var attribution_seen: std.StringHashMapUnmanaged(void) = .empty;
        defer attribution_seen.deinit(allocator);
        for (license_files.items) |fname| {
            if (d.readRegularPrefix(fname, 64 * 1024)) |txt| {
                defer allocator.free(txt);
                try collectCopyrightLines(allocator, txt, &attribution_seen, &attribution_lines);
            } else |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
            }
        }
        for (notice_files.items) |fname| {
            if (d.readRegularPrefix(fname, 64 * 1024)) |txt| {
                defer allocator.free(txt);
                try collectCopyrightLines(allocator, txt, &attribution_seen, &attribution_lines);
            } else |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
            }
        }
        if (attribution_lines.items.len > 0) {
            try w.writeAll("- Attribution:\n");
            for (attribution_lines.items) |line| {
                try w.print("  - {s}\n", .{line});
            }
        }

        // Embed full NOTICE files.
        for (notice_files.items) |fname| {
            const txt = d.readRegular(fname, 128 * 1024) catch |err| switch (err) {
                error.NotInstalled, error.PathEscape => continue,
                else => return err,
            };
            defer allocator.free(txt);
            const trimmed = std.mem.trim(u8, txt, "\r\n");
            try w.print("\n### {s}\n\n```text\n{s}\n```\n", .{ fname, trimmed });
        }

        // Embed full LICENSE / COPYING files.
        for (license_files.items) |fname| {
            const txt = d.readRegular(fname, 128 * 1024) catch |err| switch (err) {
                error.NotInstalled, error.PathEscape => continue,
                else => return err,
            };
            defer allocator.free(txt);
            const trimmed = std.mem.trim(u8, txt, "\r\n");
            try w.print("\n### {s}\n\n```text\n{s}\n```\n", .{ fname, trimmed });
        }
    }

    return aw.toOwnedSlice();
}
