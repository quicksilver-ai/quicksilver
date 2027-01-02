// SPDX-License-Identifier: Apache-2.0
//! License Gate, Single-Pass SPDX/Fingerprint Scanner, Declared-License Reader & Attribution (`license-gate` rev 3).
//!
//! Invariants:
//! 1. Single enumerator (`tree_walk.walk`): every entry is yielded; errors become `.unreadable`.
//! 2. Exact accounting: every yielded entry receives exactly one `Outcome` (`.scanned`, `.refused`,
//!    `.exempt`, `.walked`) via `coverEntry` (exhaustive switch with no `else` arm). A count mismatch
//!    returns `error.LicenseAccountingMismatch` (never a debug assert).
//! 3. Lists add checks, never remove coverage: every byte of every regular file is searched in one
//!    pass for `MARKER_ASCII` in ASCII, UTF-16LE, and UTF-16BE. `EXEMPT` has one
//!    row (git metadata segments).
//! 4. `declaredLicense` reads root files only (for `adapter.zig` and `generateNotices`), failing
//!    closed on unreadable root files without ever blocking.

const std = @import("std");
const fsopen = @import("fsopen");
const qsyaml = @import("qsyaml");
const adapter = @import("adapter.zig");
const address = @import("address.zig");
const manifest = @import("manifest.zig");
const store = @import("store.zig");
const toml = @import("toml.zig");
const tree_walk = @import("tree_walk.zig");

const Allocator = std.mem.Allocator;

const MANIFEST_MAX_BYTES: usize = toml.default_max_bytes;
pub const LICENSE_FILE_MAX_BYTES: usize = 16 * 1024 * 1024;
pub const README_FRONTMATTER_MAX_BYTES: usize = 64 * 1024;
pub const STREAM_CHUNK_BYTES: usize = 256 * 1024;
pub const MAX_SPDX_LINE_BYTES: usize = 4096;

/// In two parts, so that the scan of this repository does not read this line, or a test string that
/// uses the constant, as the license of the file.
pub const MARKER_ASCII = "SPDX-License-Identifier" ++ ":";
const MARKER_UTF16LE = blk: {
    var m: [MARKER_ASCII.len * 2]u8 = undefined;
    for (MARKER_ASCII, 0..) |ch, i| {
        m[i * 2] = ch;
        m[i * 2 + 1] = 0;
    }
    break :blk m;
};
const MARKER_UTF16BE = blk: {
    var m: [MARKER_ASCII.len * 2]u8 = undefined;
    for (MARKER_ASCII, 0..) |ch, i| {
        m[i * 2] = 0;
        m[i * 2 + 1] = ch;
    }
    break :blk m;
};
pub const STREAM_TAIL_RESERVE: usize = MARKER_UTF16LE.len + MAX_SPDX_LINE_BYTES + 16;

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

pub const LicenseWaiver = struct {
    package: []u8,
    path: []u8,
    sha256: []u8,
    reason: []u8,

    pub fn deinit(self: *LicenseWaiver, a: Allocator) void {
        a.free(self.package);
        a.free(self.path);
        a.free(self.sha256);
        a.free(self.reason);
    }

    pub const WAIVER_KEYS = [_][]const u8{ "package", "path", "sha256", "reason" };
};

fn isHex64(s: []const u8) bool {
    if (s.len != 64) return false;
    for (s) |ch| {
        if (!std.ascii.isHex(ch)) return false;
    }
    return true;
}

fn isSafeWaiverRelPath(path: []const u8) bool {
    if (path.len == 0 or path[0] == '/' or path[path.len - 1] == '/') return false;
    var it = std.mem.splitScalar(u8, path, '/');
    while (it.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".") or std.mem.eql(u8, seg, "..")) return false;
    }
    return true;
}

pub const LicensePolicy = struct {
    check: bool = true,
    allow: std.ArrayListUnmanaged([]u8) = .empty,
    deny: std.ArrayListUnmanaged([]u8) = .empty,
    allow_unknown: bool = false,
    allow_copyleft: bool = false,
    waive: std.ArrayListUnmanaged(LicenseWaiver) = .empty,

    pub fn deinit(self: *LicensePolicy, a: Allocator) void {
        for (self.allow.items) |s| a.free(s);
        self.allow.deinit(a);
        for (self.deny.items) |s| a.free(s);
        self.deny.deinit(a);
        for (self.waive.items) |*w| w.deinit(a);
        self.waive.deinit(a);
    }

    pub fn allowsWildcard(self: *const LicensePolicy) bool {
        for (self.allow.items) |s| {
            if (std.mem.eql(u8, s, "*")) return true;
        }
        return false;
    }

    pub fn hasWaiverForPath(self: *const LicensePolicy, package: []const u8, rel_path: []const u8) bool {
        for (self.waive.items) |*w| {
            if (std.mem.eql(u8, w.package, package) and std.mem.eql(u8, w.path, rel_path)) return true;
        }
        return false;
    }

    pub fn findMatchingWaiver(
        self: *const LicensePolicy,
        package: []const u8,
        rel_path: []const u8,
        sha256_hex: []const u8,
    ) ?*const LicenseWaiver {
        for (self.waive.items) |*w| {
            if (std.mem.eql(u8, w.package, package) and
                std.mem.eql(u8, w.path, rel_path) and
                std.ascii.eqlIgnoreCase(w.sha256, sha256_hex))
            {
                return w;
            }
        }
        return null;
    }

    pub const POLICY_KEYS = [_][]const u8{ "check", "allow", "deny", "allow_unknown", "allow_copyleft", "waive" };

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
        if (map.getOptionalList("waive", null) catch return error.InvalidLicensePolicy) |arr| {
            for (arr) |item| {
                const wm = item.asMap("waive", null) catch return error.InvalidLicensePolicy;
                wm.expectOnly(&LicenseWaiver.WAIVER_KEYS, null) catch return error.InvalidLicensePolicy;
                const pkg_raw = (wm.getOptionalString("package", null) catch return error.InvalidLicensePolicy) orelse return error.InvalidLicensePolicy;
                const path_raw = (wm.getOptionalString("path", null) catch return error.InvalidLicensePolicy) orelse return error.InvalidLicensePolicy;
                const sha_raw = (wm.getOptionalString("sha256", null) catch return error.InvalidLicensePolicy) orelse return error.InvalidLicensePolicy;
                const reason_raw = (wm.getOptionalString("reason", null) catch return error.InvalidLicensePolicy) orelse return error.InvalidLicensePolicy;

                const pkg_s = std.mem.trim(u8, pkg_raw, " \t");
                const path_s = std.mem.trim(u8, path_raw, " \t");
                const sha_s = std.mem.trim(u8, sha_raw, " \t");
                const reason_s = std.mem.trim(u8, reason_raw, " \t");
                if (pkg_s.len == 0 or !isSafeWaiverRelPath(path_s) or !isHex64(sha_s) or reason_s.len == 0) {
                    return error.InvalidLicensePolicy;
                }
                const pkg_dup = try a.dupe(u8, pkg_s);
                errdefer a.free(pkg_dup);
                const path_dup = try a.dupe(u8, path_s);
                errdefer a.free(path_dup);
                const sha_dup = try a.dupe(u8, sha_s);
                errdefer a.free(sha_dup);
                const reason_dup = try a.dupe(u8, reason_s);
                errdefer a.free(reason_dup);
                try pol.waive.append(a, .{
                    .package = pkg_dup,
                    .path = path_dup,
                    .sha256 = sha_dup,
                    .reason = reason_dup,
                });
            }
        }
        return pol;
    }

    /// Writes what stands below `licenses:`.
    pub fn serializeInto(self: *const LicensePolicy, w: *std.Io.Writer, a: Allocator) !void {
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
        if (self.waive.items.len > 0) {
            const order = try a.alloc(usize, self.waive.items.len);
            defer a.free(order);
            for (order, 0..) |*slot, i| slot.* = i;
            std.mem.sort(usize, order, self.waive.items, struct {
                fn lessThan(items: []const LicenseWaiver, x: usize, y: usize) bool {
                    const po = std.mem.order(u8, items[x].package, items[y].package);
                    if (po != .eq) return po == .lt;
                    const path_o = std.mem.order(u8, items[x].path, items[y].path);
                    if (path_o != .eq) return path_o == .lt;
                    return std.mem.lessThan(u8, items[x].sha256, items[y].sha256);
                }
            }.lessThan);
            try w.writeAll("  waive:\n");
            for (order) |idx| {
                const wv = &self.waive.items[idx];
                try w.writeAll("    - package: ");
                try qsyaml.writeScalar(w, wv.package);
                try w.writeAll("\n      path: ");
                try qsyaml.writeScalar(w, wv.path);
                try w.writeAll("\n      sha256: ");
                try qsyaml.writeScalar(w, wv.sha256);
                try w.writeAll("\n      reason: ");
                try qsyaml.writeScalar(w, wv.reason);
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

// ── Exemptions (Invariant 3: single table, one row) ──────────────────────────

pub const ExemptRule = struct {
    id: []const u8,
    reason: []const u8,
};

pub const EXEMPT = [_]ExemptRule{
    .{
        .id = "git-metadata",
        .reason = "git metadata segment",
    },
};

pub const WORKTREE_STORE_EXEMPT: ExemptRule = .{
    .id = "worktree-store",
    .reason = "live worktree store directory (gated individually per locked package)",
};

pub fn matchExempt(entry_name: []const u8) ?ExemptRule {
    if (manifest.isGitMetadataSegment(entry_name)) return EXEMPT[0];
    return null;
}

fn isWorktreeStoreDir(entry_name: []const u8) bool {
    return store.isStoreDirName(entry_name) or std.mem.eql(u8, entry_name, ".qpk-history");
}

// ── SPDX Classification ──────────────────────────────────────────────────────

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
        "PSF-2.0",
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

// ── Whole-File License Text Fingerprinting (collects EVERY match, no early return) ──

fn hasStandaloneGplHeading(text: []const u8) bool {
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r#*");
        if (std.ascii.eqlIgnoreCase(line, "GNU GENERAL PUBLIC LICENSE")) return true;
    }
    return false;
}

/// Fingerprints the ENTIRE text of a `LICENSE*`/`COPYING*`/`NOTICE*` file and appends
/// EVERY distinct license family found (no 64 KiB prefix, no early return on SPDX line,
/// no early return on first permissive match). Copyleft licenses appear first (fail-closed),
/// followed by permissive matches ordered by their earliest occurrence in `text` so the
/// primary license of a file precedes trailing cross-references.
const FingerprintFixed = struct {
    items: [24][]const u8 = undefined,
    len: usize = 0,

    fn appendUnique(self: *FingerprintFixed, id: []const u8) void {
        for (self.items[0..self.len]) |existing| {
            if (std.mem.eql(u8, existing, id)) return;
        }
        if (self.len < self.items.len) {
            self.items[self.len] = id;
            self.len += 1;
        }
    }
};

/// The licence of CPython 3.14, from "A. HISTORY OF THE SOFTWARE" to its end. Its terms for Python 1.6.1 name
/// the GNU General Public License, and the PSF licence is "version 2", so the phrases below read it as GPL-2.0
/// (#2030). `zig build qpk-short-names-scan` compares it with the file in packages/quickserve.
const CPYTHON_LICENSE: KnownText = .{
    .first = "A. HISTORY OF THE SOFTWARE",
    .len = 13269,
    .sha256 = "0c51d5d4bc18f7e75d1e084ee4f0d781f60f1edd3183726c2c3c8452505e12c9".*,
};

/// Whether `text` is the licence of CPython and nothing else.
pub fn isCpythonLicense(text: []const u8) bool {
    const known = CPYTHON_LICENSE.find(text) orelse return false;
    return known.start == 0 and std.mem.trim(u8, text[known.end..], " \t\r\n").len == 0;
}

/// A licence that is known by its whole text: the words with one space between them, by length and SHA-256.
const KnownText = struct {
    /// How the text begins.
    first: []const u8,
    len: usize,
    sha256: [64]u8,

    /// The bytes of `text` that are this licence, whatever its line breaks and indentation.
    fn find(self: *const KnownText, text: []const u8) ?struct { start: usize, end: usize } {
        const at = indexOfIgnoreCase(text, self.first) orelse return null;
        var hash = std.crypto.hash.sha2.Sha256.init(.{});
        var n: usize = 0;
        var words = std.mem.tokenizeAny(u8, text[at..], " \t\r\n");
        while (words.next()) |word| {
            if (n > 0) {
                hash.update(" ");
                n += 1;
            }
            hash.update(word);
            n += word.len;
            if (n >= self.len) break;
        }
        const digest = std.fmt.bytesToHex(hash.finalResult(), .lower);
        if (n != self.len or !std.mem.eql(u8, &digest, &self.sha256)) return null;
        return .{ .start = at, .end = at + words.index };
    }
};

fn fingerprintAllLicenseTextsFixed(text: []const u8) FingerprintFixed {
    return fingerprintAroundPsf(&CPYTHON_LICENSE, text);
}

fn fingerprintAroundPsf(psf: *const KnownText, text: []const u8) FingerprintFixed {
    const known = psf.find(text) orelse return fingerprintPhrases(text);
    // Everything before and after the known text counts as usual. Copyleft first, as in `fingerprintPhrases`.
    const before = fingerprintPhrases(text[0..known.start]);
    const after = fingerprintPhrases(text[known.end..]);
    var out: FingerprintFixed = .{};
    for ([_]*const FingerprintFixed{ &before, &after }) |part| {
        for (part.items[0..part.len]) |id| if (classifySpdx(id) != .permissive) out.appendUnique(id);
    }
    for (before.items[0..before.len]) |id| out.appendUnique(id);
    out.appendUnique("PSF-2.0");
    for (after.items[0..after.len]) |id| out.appendUnique(id);
    return out;
}

fn fingerprintPhrases(text: []const u8) FingerprintFixed {
    var out: FingerprintFixed = .{};

    if (containsIgnoreCase(text, "Server Side Public License")) {
        out.appendUnique("SSPL-1.0");
    }
    if (containsIgnoreCase(text, "GNU AFFERO GENERAL PUBLIC LICENSE")) {
        out.appendUnique("AGPL-3.0");
    }

    const has_lgpl = containsIgnoreCase(text, "GNU LESSER GENERAL PUBLIC LICENSE");
    if (has_lgpl) {
        if (containsIgnoreCase(text, "Version 3")) {
            out.appendUnique("LGPL-3.0");
        } else {
            out.appendUnique("LGPL-2.1");
        }
    }

    if (containsIgnoreCase(text, "GNU GENERAL PUBLIC LICENSE")) {
        // LGPL v3's own text incorporates GPL v3 by reference ("of the GNU General Public License");
        // emit GPL alongside LGPL only when GPL appears as its own heading.
        if (!has_lgpl or hasStandaloneGplHeading(text)) {
            const has_v3 = containsIgnoreCase(text, "Version 3");
            const has_v2 = containsIgnoreCase(text, "Version 2");
            if (has_v3) out.appendUnique("GPL-3.0");
            if (has_v2) out.appendUnique("GPL-2.0");
            if (!has_v3 and !has_v2) out.appendUnique("GPL-3.0");
        }
    }

    if (containsIgnoreCase(text, "Mozilla Public License Version 2.0") or
        containsIgnoreCase(text, "Mozilla Public License, v. 2.0"))
    {
        out.appendUnique("MPL-2.0");
    }

    const PermissiveHit = struct {
        pos: usize,
        spdx: []const u8,
    };
    var perm_hits: [10]PermissiveHit = undefined;
    var perm_len: usize = 0;

    const addPerm = struct {
        fn add(pos_opt: ?usize, spdx: []const u8, buf: *[10]PermissiveHit, len: *usize) void {
            const p = pos_opt orelse return;
            buf[len.*] = .{ .pos = p, .spdx = spdx };
            len.* += 1;
        }
    }.add;

    const apache_pos: ?usize = blk_ap: {
        const hdr = if (containsIgnoreCase(text, "Version 2.0")) indexOfIgnoreCase(text, "Apache License") else null;
        const url = indexOfIgnoreCase(text, "www.apache.org/licenses/LICENSE-2.0");
        break :blk_ap earliestOptPos(hdr, url);
    };
    addPerm(apache_pos, "Apache-2.0", &perm_hits, &perm_len);
    addPerm(indexOfIgnoreCase(text, "Boost Software License"), "BSL-1.0", &perm_hits, &perm_len);
    addPerm(
        earliestOptPos(
            indexOfIgnoreCase(text, "free and unencumbered software released into the public domain"),
            indexOfIgnoreCase(text, "unlicense.org"),
        ),
        "Unlicense",
        &perm_hits,
        &perm_len,
    );
    const bsd0_pos: ?usize = blk_0bsd: {
        const named = indexOfIgnoreCase(text, "Zero-Clause BSD");
        const body = if (!containsIgnoreCase(text, "above copyright notice"))
            indexOfIgnoreCase(text, "Permission to use, copy, modify, and/or distribute this software for any purpose with or without fee is hereby granted")
        else
            null;
        break :blk_0bsd earliestOptPos(named, body);
    };
    addPerm(bsd0_pos, "0BSD", &perm_hits, &perm_len);
    addPerm(
        earliestOptPos(
            indexOfIgnoreCase(text, "ISC License"),
            indexOfIgnoreCase(text, "Permission to use, copy, modify, and/or distribute this software for any purpose with or without fee is hereby granted, provided that the above copyright notice"),
        ),
        "ISC",
        &perm_hits,
        &perm_len,
    );
    const zlib_pos: ?usize = blk_zlib: {
        const named = indexOfIgnoreCase(text, "zlib License");
        const body = if (containsIgnoreCase(text, "Altered source versions must be plainly marked"))
            indexOfIgnoreCase(text, "This software is provided 'as-is'")
        else
            null;
        break :blk_zlib earliestOptPos(named, body);
    };
    addPerm(zlib_pos, "Zlib", &perm_hits, &perm_len);
    const mit_pos: ?usize = blk_mit: {
        const named = indexOfIgnoreCase(text, "MIT License");
        const body = if (containsIgnoreCase(text, "without restriction"))
            indexOfIgnoreCase(text, "Permission is hereby granted, free of charge")
        else
            null;
        break :blk_mit earliestOptPos(named, body);
    };
    addPerm(mit_pos, "MIT", &perm_hits, &perm_len);
    if (indexOfIgnoreCase(text, "Redistribution and use in source and binary forms")) |bsd_pos| {
        const bsd_id = if (containsIgnoreCase(text, "Neither the name of") or containsIgnoreCase(text, "nor the names of its contributors"))
            "BSD-3-Clause"
        else
            "BSD-2-Clause";
        addPerm(bsd_pos, bsd_id, &perm_hits, &perm_len);
    }
    addPerm(
        earliestOptPos(
            indexOfIgnoreCase(text, "CC0 1.0 Universal"),
            indexOfIgnoreCase(text, "Creative Commons Zero"),
        ),
        "CC0-1.0",
        &perm_hits,
        &perm_len,
    );
    std.mem.sort(PermissiveHit, perm_hits[0..perm_len], {}, struct {
        fn lessThan(_: void, x: PermissiveHit, y: PermissiveHit) bool {
            return x.pos < y.pos;
        }
    }.lessThan);
    for (perm_hits[0..perm_len]) |hit| {
        out.appendUnique(hit.spdx);
    }

    if (containsIgnoreCase(text, "NonCommercial") or
        containsIgnoreCase(text, "non-commercial use only") or
        containsIgnoreCase(text, "Non-Commercial"))
    {
        out.appendUnique("NonCommercial");
    }

    if (containsIgnoreCase(text, "Proprietary License") or
        (out.len == 0 and (containsIgnoreCase(text, "Proprietary") or
            (containsIgnoreCase(text, "All rights reserved") and !containsIgnoreCase(text, "Redistribution")))))
    {
        out.appendUnique("Proprietary");
    }

    return out;
}

pub fn fingerprintAllLicenseTexts(
    a: Allocator,
    text: []const u8,
) Allocator.Error!std.ArrayListUnmanaged([]const u8) {
    const fixed = fingerprintAllLicenseTextsFixed(text);
    var out: std.ArrayListUnmanaged([]const u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, fixed.items[0..fixed.len]);
    return out;
}

/// Returns the primary (copyleft-first, else earliest-offset permissive) SPDX match in `text`.
pub fn fingerprintLicenseText(text: []const u8) ?[]const u8 {
    const fixed = fingerprintAllLicenseTextsFixed(text);
    return if (fixed.len > 0) fixed.items[0] else null;
}

// ── Single-Pass Streaming SPDX Search (ASCII + UTF-16LE + UTF-16BE) ──────────

/// Returns true iff `tail` is strictly the closing tail of an enclosing string literal:
/// optional line/tab/null escapes (`\n`, `\r`, `\t`, `\0`), followed by a closing quote
/// (`"`, `'`, or `` ` ``), followed only by closing delimiters (`)`, `]`, `}`, `;`, `,`,
/// or horizontal whitespace). A `++` at the end of the line may follow the quote if the string
/// ends its own line with `\n`: without the `\n`, the next string could continue the license name.
/// Any other trailing content returns false so malformed or multi-license headers remain intact
/// and fail closed.
fn isStringLiteralTail(tail: []const u8) bool {
    var i: usize = 0;
    var ends_line = false;
    while (i + 1 < tail.len and tail[i] == '\\') {
        const esc = tail[i + 1];
        if (esc == 'n' or esc == 'r' or esc == 't' or esc == '0') {
            if (esc == 'n') ends_line = true;
            i += 2;
        } else {
            return false;
        }
    }
    if (i >= tail.len) return false;
    const q = tail[i];
    if (q != '"' and q != '\'' and q != '`') return false;
    i += 1;
    if (ends_line and std.mem.eql(u8, std.mem.trim(u8, tail[i..], " \t\r"), "++")) return true;
    while (i < tail.len) : (i += 1) {
        switch (tail[i]) {
            ')', ']', '}', ';', ',', ' ', '\t', '\r' => {},
            else => return false,
        }
    }
    return true;
}

fn cleanSpdxRest(raw: []const u8) []const u8 {
    var rest = std.mem.trim(u8, raw, " \t\r");
    if (std.mem.indexOf(u8, rest, "*/")) |end| rest = rest[0..end];
    if (std.mem.indexOf(u8, rest, "-->")) |end| rest = rest[0..end];
    rest = std.mem.trimStart(u8, rest, " \t\r\"'`");
    // Terminate only when the remainder is a closing string-literal tail (e.g.
    // the quote and the rest of a `writeAll("...\n");` call), preserving any
    // non-tail content (e.g. `MIT "AND GPL-3.0-only"`, `MIT\GPL-3.0-only`) intact
    // so malformed or multi-license headers continue to fail closed.
    if (std.mem.indexOfAny(u8, rest, "\\\"'`")) |end| {
        if (isStringLiteralTail(rest[end..])) {
            rest = rest[0..end];
        }
    }
    rest = std.mem.trim(u8, rest, " \t\r\"';,`");
    return rest;
}

fn findNextS(buf: []const u8, start: usize, end: usize) ?usize {
    if (start >= end) return null;
    return std.mem.indexOfScalarPos(u8, buf[0..end], start, 'S');
}

pub const StreamScanError = error{
    OutOfMemory,
    ReadFailed,
    SpdxLineTooLong,
    TextTooLarge,
};

/// Streams every byte from `reader` through `scan_buf` in a single pass, finding EVERY
/// `MARKER_ASCII` in ASCII, UTF-16LE, and UTF-16BE, reading on to
/// the newline up to `MAX_SPDX_LINE_BYTES` (4 KiB) across chunk boundaries.
/// Optionally updates `hasher` (when checking a root waiver) and/or captures full file
/// bytes into `capture_out` (up to `capture_max_bytes`, for LICENSE/manifest files).
pub fn scanStream(
    allocator: Allocator,
    reader: anytype,
    scan_buf: []u8,
    hasher: ?*std.crypto.hash.sha2.Sha256,
    capture_out: ?*std.ArrayListUnmanaged(u8),
    capture_max_bytes: usize,
    spdx_out: *std.ArrayListUnmanaged([]u8),
) StreamScanError!void {
    return scanStreamImpl(allocator, reader, scan_buf, hasher, capture_out, capture_max_bytes, false, spdx_out);
}

fn scanStreamImpl(
    allocator: Allocator,
    reader: anytype,
    scan_buf: []u8,
    hasher: ?*std.crypto.hash.sha2.Sha256,
    capture_out: ?*std.ArrayListUnmanaged(u8),
    capture_max_bytes: usize,
    capture_prefix_only: bool,
    spdx_out: *std.ArrayListUnmanaged([]u8),
) StreamScanError!void {
    if (scan_buf.len <= STREAM_TAIL_RESERVE + 16) return error.ReadFailed;

    var valid_len: usize = 0;
    var search_pos: usize = 0;
    var eof = false;
    var decoded_buf: [MAX_SPDX_LINE_BYTES]u8 = undefined;

    while (true) {
        while (!eof and valid_len < scan_buf.len) {
            const n = reader.read(scan_buf[valid_len..]) catch return error.ReadFailed;
            if (n == 0) {
                eof = true;
                break;
            }
            const chunk = scan_buf[valid_len .. valid_len + n];
            if (hasher) |h| h.update(chunk);
            if (capture_out) |cap| {
                if (capture_prefix_only) {
                    if (cap.items.len < capture_max_bytes) {
                        const take = @min(n, capture_max_bytes - cap.items.len);
                        try cap.appendSlice(allocator, chunk[0..take]);
                    }
                } else {
                    if (cap.items.len + n > capture_max_bytes) return error.TextTooLarge;
                    try cap.appendSlice(allocator, chunk);
                }
            }
            valid_len += n;
        }

        const safe_end: usize = if (eof)
            valid_len
        else if (valid_len > STREAM_TAIL_RESERVE)
            valid_len - STREAM_TAIL_RESERVE
        else
            0;

        var pos = search_pos;
        while (findNextS(scan_buf, pos, safe_end)) |p| {
            // 1. ASCII marker at `p`
            if (p + MARKER_ASCII.len <= valid_len and
                std.mem.eql(u8, scan_buf[p .. p + MARKER_ASCII.len], MARKER_ASCII))
            {
                const val_start = p + MARKER_ASCII.len;
                const avail = valid_len - val_start;
                const limit = @min(avail, MAX_SPDX_LINE_BYTES);
                var i: usize = 0;
                var terminated = false;
                while (i < limit) : (i += 1) {
                    const ch = scan_buf[val_start + i];
                    if (ch == '\n' or ch == '\r' or ch == 0) {
                        terminated = true;
                        break;
                    }
                }
                if (!terminated and (!eof or avail > MAX_SPDX_LINE_BYTES)) {
                    return error.SpdxLineTooLong;
                }
                const cleaned = cleanSpdxRest(scan_buf[val_start .. val_start + i]);
                const spdx_val = if (cleaned.len > 0) cleaned else "UNKNOWN";
                const spdx_copy = try allocator.dupe(u8, spdx_val);
                errdefer allocator.free(spdx_copy);
                try spdx_out.append(allocator, spdx_copy);
            } else if (p >= 1 and scan_buf[p - 1] == 0 and
                (p - 1) + MARKER_UTF16BE.len <= valid_len and
                std.mem.eql(u8, scan_buf[p - 1 .. p - 1 + MARKER_UTF16BE.len], &MARKER_UTF16BE))
            {
                // 2. UTF-16BE marker at `p - 1` (checked before UTF-16LE so `00 ':' 00 <next>` is
                //    never mis-aligned by 1 byte as UTF-16LE).
                const val_start = (p - 1) + MARKER_UTF16BE.len;
                const avail = valid_len - val_start;
                const limit = @min(avail, MAX_SPDX_LINE_BYTES);
                var raw_i: usize = 0;
                var dec_len: usize = 0;
                var terminated = false;
                while (raw_i + 1 < limit) : (raw_i += 2) {
                    const hi = scan_buf[val_start + raw_i];
                    const lo = scan_buf[val_start + raw_i + 1];
                    if (hi == 0 and (lo == '\n' or lo == '\r' or lo == 0)) {
                        terminated = true;
                        break;
                    }
                    decoded_buf[dec_len] = if (hi == 0 and lo < 0x80) lo else '?';
                    dec_len += 1;
                }
                if (!terminated and (!eof or avail > MAX_SPDX_LINE_BYTES)) {
                    return error.SpdxLineTooLong;
                }
                const cleaned = cleanSpdxRest(decoded_buf[0..dec_len]);
                const spdx_val = if (cleaned.len > 0) cleaned else "UNKNOWN";
                const spdx_copy = try allocator.dupe(u8, spdx_val);
                errdefer allocator.free(spdx_copy);
                try spdx_out.append(allocator, spdx_copy);
            } else if (p + MARKER_UTF16LE.len <= valid_len and
                std.mem.eql(u8, scan_buf[p .. p + MARKER_UTF16LE.len], &MARKER_UTF16LE))
            {
                // 3. UTF-16LE marker at `p`
                const val_start = p + MARKER_UTF16LE.len;
                const avail = valid_len - val_start;
                const limit = @min(avail, MAX_SPDX_LINE_BYTES);
                var raw_i: usize = 0;
                var dec_len: usize = 0;
                var terminated = false;
                while (raw_i + 1 < limit) : (raw_i += 2) {
                    const lo = scan_buf[val_start + raw_i];
                    const hi = scan_buf[val_start + raw_i + 1];
                    if (hi == 0 and (lo == '\n' or lo == '\r' or lo == 0)) {
                        terminated = true;
                        break;
                    }
                    decoded_buf[dec_len] = if (hi == 0 and lo < 0x80) lo else '?';
                    dec_len += 1;
                }
                if (!terminated and (!eof or avail > MAX_SPDX_LINE_BYTES)) {
                    return error.SpdxLineTooLong;
                }
                const cleaned = cleanSpdxRest(decoded_buf[0..dec_len]);
                const spdx_val = if (cleaned.len > 0) cleaned else "UNKNOWN";
                const spdx_copy = try allocator.dupe(u8, spdx_val);
                errdefer allocator.free(spdx_copy);
                try spdx_out.append(allocator, spdx_copy);
            }
            pos = p + 1;
        }

        if (eof) break;

        // Preserve 1 byte before `safe_end` so a UTF-16BE leading 0x00 at `safe_end - 1`
        // followed by 'S' at `safe_end` is never split across iterations.
        const keep_from: usize = if (safe_end >= 1) safe_end - 1 else 0;
        const keep_len = valid_len - keep_from;
        std.mem.copyForwards(u8, scan_buf[0..keep_len], scan_buf[keep_from..valid_len]);
        search_pos = safe_end - keep_from;
        valid_len = keep_len;
    }
}

pub const FdReader = struct {
    fd: fsopen.Fd,

    pub fn read(self: *FdReader, buf: []u8) error{Io}!usize {
        return std.posix.read(self.fd, buf) catch return error.Io;
    }
};

// ── Filename Predicates (add checks, NEVER remove coverage) ──────────────────

const DOC_LICENSE_SUFFIXES = [_][]const u8{
    ".txt",    ".md",  ".rst", ".adoc",   ".html", ".org", ".rtf",
    ".lesser", ".gpl", ".mit", ".apache", ".bsd",  ".0",   ".2",
    ".3",
};

fn matchesLicensePrefix(name: []const u8, stem: []const u8) bool {
    if (std.ascii.eqlIgnoreCase(name, stem)) return true;
    if (name.len <= stem.len) return false;
    if (!std.ascii.startsWithIgnoreCase(name, stem)) return false;
    const sep = name[stem.len];
    if (sep == '-' or sep == '_') return true;
    if (sep == '.') {
        const tail = name[stem.len..];
        for (DOC_LICENSE_SUFFIXES) |suf| {
            if (std.ascii.eqlIgnoreCase(tail, suf)) return true;
        }
    }
    return false;
}

pub fn isLicenseFileName(name: []const u8) bool {
    return matchesLicensePrefix(name, "LICENSE") or
        matchesLicensePrefix(name, "LICENCE") or
        matchesLicensePrefix(name, "COPYING") or
        matchesLicensePrefix(name, "UNLICENSE");
}

pub fn isNoticeFileName(name: []const u8) bool {
    return matchesLicensePrefix(name, "NOTICE");
}

fn isQuickpackManifestName(name: []const u8) bool {
    return std.mem.eql(u8, name, "quickpack.yaml") or std.mem.eql(u8, name, ".quickpack-adapted.yaml");
}

pub fn isReadmeMarkdownName(name: []const u8) bool {
    return std.ascii.eqlIgnoreCase(name, "README.md");
}

fn mapHfLicenseTag(raw: []const u8) []const u8 {
    const Map = struct { hf: []const u8, spdx: []const u8 };
    const table = [_]Map{
        .{ .hf = "apache-2.0", .spdx = "Apache-2.0" },
        .{ .hf = "mit", .spdx = "MIT" },
        .{ .hf = "mit-0", .spdx = "MIT-0" },
        .{ .hf = "bsd-2-clause", .spdx = "BSD-2-Clause" },
        .{ .hf = "bsd-3-clause", .spdx = "BSD-3-Clause" },
        .{ .hf = "bsd-3-clause-clear", .spdx = "BSD-3-Clause-Clear" },
        .{ .hf = "isc", .spdx = "ISC" },
        .{ .hf = "zlib", .spdx = "Zlib" },
        .{ .hf = "0bsd", .spdx = "0BSD" },
        .{ .hf = "unlicense", .spdx = "Unlicense" },
        .{ .hf = "bsl-1.0", .spdx = "BSL-1.0" },
        .{ .hf = "cc0-1.0", .spdx = "CC0-1.0" },
        .{ .hf = "mpl-2.0", .spdx = "MPL-2.0" },
        .{ .hf = "lgpl-2.1", .spdx = "LGPL-2.1-only" },
        .{ .hf = "lgpl-3.0", .spdx = "LGPL-3.0-only" },
        .{ .hf = "gpl-2.0", .spdx = "GPL-2.0-only" },
        .{ .hf = "gpl-3.0", .spdx = "GPL-3.0-only" },
        .{ .hf = "agpl-3.0", .spdx = "AGPL-3.0-only" },
        .{ .hf = "epl-2.0", .spdx = "EPL-2.0" },
        .{ .hf = "cc-by-4.0", .spdx = "CC-BY-4.0" },
        .{ .hf = "cc-by-sa-4.0", .spdx = "CC-BY-SA-4.0" },
        .{ .hf = "cc-by-nc-4.0", .spdx = "CC-BY-NC-4.0" },
        .{ .hf = "cc-by-nc-sa-4.0", .spdx = "CC-BY-NC-SA-4.0" },
        .{ .hf = "other", .spdx = "UNKNOWN" },
    };
    for (table) |entry| {
        if (std.ascii.eqlIgnoreCase(raw, entry.hf)) return entry.spdx;
    }
    return raw;
}

/// Extracts a top-level `license:` scalar from HuggingFace model-card YAML frontmatter
/// (`---\n...\n---`) at the start of a root `README.md`. Returns a canonical SPDX identifier
/// for standard HuggingFace license tags, `"UNKNOWN"` for `other` / multi-license block lists /
/// duplicate keys, or the raw trimmed value (so `classifySpdx` still blocks custom, unknown,
/// non-commercial, or copyleft licenses). Returns `null` if no closed frontmatter or no
/// `license:` key is present.
pub fn parseHfReadmeFrontmatterLicense(bytes: []const u8) ?[]const u8 {
    var rest = bytes;
    if (std.mem.startsWith(u8, rest, "\xEF\xBB\xBF")) rest = rest[3..];

    const first_nl = std.mem.indexOfScalar(u8, rest, '\n') orelse return null;
    const first_line = std.mem.trimEnd(u8, rest[0..first_nl], " \t\r");
    if (!std.mem.eql(u8, first_line, "---")) return null;
    rest = rest[first_nl + 1 ..];

    var found: ?[]const u8 = null;
    var found_count: usize = 0;
    var expecting_block_value = false;
    var closed = false;

    var it = std.mem.splitScalar(u8, rest, '\n');
    while (it.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        const trimmed_end = std.mem.trimEnd(u8, line, " \t");
        if (std.mem.eql(u8, trimmed_end, "---") or std.mem.eql(u8, trimmed_end, "...")) {
            closed = true;
            break;
        }
        if (expecting_block_value) {
            const trimmed_all = std.mem.trim(u8, line, " \t");
            if (trimmed_all.len == 0 or trimmed_all[0] == '#') continue;
            expecting_block_value = false;
            // Indented or sequence continuation under `license:` (e.g. YAML list of licenses)
            // fails closed as UNKNOWN rather than being silently ignored.
            if (line.len > 0 and (line[0] == ' ' or line[0] == '\t' or std.mem.startsWith(u8, trimmed_all, "- "))) {
                found = "UNKNOWN";
                found_count += 1;
                continue;
            }
        }
        if (line.len == 0 or line[0] == ' ' or line[0] == '\t' or line[0] == '#') continue;
        if (!std.mem.startsWith(u8, line, "license:")) continue;

        var v = std.mem.trim(u8, line["license:".len..], " \t");
        if (v.len >= 2 and (v[0] == '"' or v[0] == '\'')) {
            const quote = v[0];
            if (std.mem.indexOfScalarPos(u8, v, 1, quote)) |q_end| {
                v = std.mem.trim(u8, v[1..q_end], " \t");
            }
        } else {
            var i: usize = 0;
            while (i < v.len) : (i += 1) {
                if (v[i] == '#' and (i == 0 or v[i - 1] == ' ' or v[i - 1] == '\t')) {
                    v = std.mem.trimEnd(u8, v[0..i], " \t");
                    break;
                }
            }
        }

        if (v.len == 0) {
            expecting_block_value = true;
            continue;
        }
        found_count += 1;
        found = if (found_count > 1) "UNKNOWN" else mapHfLicenseTag(v);
    }

    if (!closed) return null;
    return found;
}

// ── Findings, Outcomes, Reports & Coverage ───────────────────────────────────

pub const Outcome = enum {
    scanned,
    refused,
    exempt,
    walked,
};

pub const Refusal = struct {
    path: []u8,
    reason: []u8,

    pub fn deinit(self: *Refusal, a: Allocator) void {
        a.free(self.path);
        a.free(self.reason);
    }
};

pub const Exemption = struct {
    path: []u8,
    rule_id: []u8,
    reason: []u8,

    pub fn deinit(self: *Exemption, a: Allocator) void {
        a.free(self.path);
        a.free(self.rule_id);
        a.free(self.reason);
    }
};

pub const AppliedWaiver = struct {
    package: []u8,
    path: []u8,
    sha256: []u8,
    reason: []u8,

    pub fn deinit(self: *AppliedWaiver, a: Allocator) void {
        a.free(self.package);
        a.free(self.path);
        a.free(self.sha256);
        a.free(self.reason);
    }
};

pub const IgnoredWaiver = struct {
    package: []u8,
    path: []u8,
    reason: []u8,

    pub fn deinit(self: *IgnoredWaiver, a: Allocator) void {
        a.free(self.package);
        a.free(self.path);
        a.free(self.reason);
    }
};

pub const LicenseFinding = struct {
    path: []u8,
    spdx: []u8,
    category: LicenseCategory,
    from_source_header: bool = false,
    from_readme: bool = false,
    waived: bool = false,

    pub fn deinit(self: *LicenseFinding, a: Allocator) void {
        a.free(self.path);
        a.free(self.spdx);
    }
};

pub const LicenseReport = struct {
    allocator: Allocator,
    primary_license: ?[]u8 = null,
    primary_category: LicenseCategory = .unknown_or_missing,
    primary_from_readme: bool = false,
    requires_attribution: bool = false,
    has_license_file: bool = false,
    has_notice_file: bool = false,
    findings: std.ArrayListUnmanaged(LicenseFinding) = .empty,
    warnings: std.ArrayListUnmanaged([]u8) = .empty,
    refused: std.ArrayListUnmanaged(Refusal) = .empty,
    exempt: std.ArrayListUnmanaged(Exemption) = .empty,
    applied_waivers: std.ArrayListUnmanaged(AppliedWaiver) = .empty,
    ignored_waivers: std.ArrayListUnmanaged(IgnoredWaiver) = .empty,
    yielded: usize = 0,
    scanned: usize = 0,
    walked: usize = 0,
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
        for (self.refused.items) |*r| r.deinit(a);
        self.refused.deinit(a);
        for (self.exempt.items) |*e| e.deinit(a);
        self.exempt.deinit(a);
        for (self.applied_waivers.items) |*w| w.deinit(a);
        self.applied_waivers.deinit(a);
        for (self.ignored_waivers.items) |*w| w.deinit(a);
        self.ignored_waivers.deinit(a);
        if (self.block_path) |s| a.free(s);
        if (self.block_spdx) |s| a.free(s);
        if (self.block_reason) |s| a.free(s);
    }

    pub fn addFinding(
        self: *LicenseReport,
        path: []const u8,
        spdx: []const u8,
        from_source_header: bool,
        waived: bool,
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
            .waived = waived,
        });
    }

    fn addReadmeFinding(
        self: *LicenseReport,
        path: []const u8,
        spdx: []const u8,
        waived: bool,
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
            .from_readme = true,
            .waived = waived,
        });
    }

    fn addWarning(self: *LicenseReport, msg: []const u8) Allocator.Error!void {
        const dup = try self.allocator.dupe(u8, msg);
        errdefer self.allocator.free(dup);
        try self.warnings.append(self.allocator, dup);
    }

    pub fn addRefusal(self: *LicenseReport, path: []const u8, reason: []const u8) Allocator.Error!void {
        const a = self.allocator;
        const p_dup = try a.dupe(u8, path);
        errdefer a.free(p_dup);
        const r_dup = try a.dupe(u8, reason);
        errdefer a.free(r_dup);
        try self.refused.append(a, .{ .path = p_dup, .reason = r_dup });
    }

    fn addExemption(self: *LicenseReport, path: []const u8, rule: ExemptRule) Allocator.Error!void {
        const a = self.allocator;
        const p_dup = try a.dupe(u8, path);
        errdefer a.free(p_dup);
        const id_dup = try a.dupe(u8, rule.id);
        errdefer a.free(id_dup);
        const r_dup = try a.dupe(u8, rule.reason);
        errdefer a.free(r_dup);
        try self.exempt.append(a, .{ .path = p_dup, .rule_id = id_dup, .reason = r_dup });
    }

    fn addAppliedWaiver(self: *LicenseReport, w: *const LicenseWaiver) Allocator.Error!void {
        const a = self.allocator;
        const pkg_d = try a.dupe(u8, w.package);
        errdefer a.free(pkg_d);
        const path_d = try a.dupe(u8, w.path);
        errdefer a.free(path_d);
        const sha_d = try a.dupe(u8, w.sha256);
        errdefer a.free(sha_d);
        const reason_d = try a.dupe(u8, w.reason);
        errdefer a.free(reason_d);
        try self.applied_waivers.append(a, .{
            .package = pkg_d,
            .path = path_d,
            .sha256 = sha_d,
            .reason = reason_d,
        });
    }

    fn addIgnoredWaiver(self: *LicenseReport, pkg: []const u8, path: []const u8, reason: []const u8) Allocator.Error!void {
        const a = self.allocator;
        const pkg_d = try a.dupe(u8, pkg);
        errdefer a.free(pkg_d);
        const path_d = try a.dupe(u8, path);
        errdefer a.free(path_d);
        const reason_d = try a.dupe(u8, reason);
        errdefer a.free(reason_d);
        try self.ignored_waivers.append(a, .{
            .package = pkg_d,
            .path = path_d,
            .reason = reason_d,
        });
    }

    pub fn setBlocked(self: *LicenseReport, path: []const u8, spdx: []const u8, reason: []const u8) Allocator.Error!void {
        if (self.blocked) return;
        const a = self.allocator;
        self.block_path = try a.dupe(u8, path);
        self.block_spdx = try a.dupe(u8, spdx);
        self.block_reason = try a.dupe(u8, reason);
        self.blocked = true;
    }

    /// Runtime accounting check (Invariant 2) — active in ReleaseFast as well as Debug.
    pub fn verifyAccounting(self: *const LicenseReport) error{LicenseAccountingMismatch}!void {
        const total = self.scanned + self.refused.items.len + self.exempt.items.len + self.walked;
        if (total != self.yielded) return error.LicenseAccountingMismatch;
    }
};

// ── Ecosystem Manifest License Parsers ───────────────────────────────────────

const ManifestOutcome = enum { ok, refused };

fn fingerprintReferencedLicenseFile(
    allocator: Allocator,
    report: *LicenseReport,
    parent_fd: fsopen.Fd,
    parent_display: []const u8,
    manifest_display: []const u8,
    rel_file: []const u8,
    waived: bool,
) Allocator.Error!ManifestOutcome {
    const trimmed = std.mem.trim(u8, rel_file, " \t");
    if (trimmed.len == 0) {
        try report.addRefusal(manifest_display, "referenced license file path is empty (fail-closed)");
        return .refused;
    }
    const fd = store.openTreeRegular(allocator, parent_fd, trimmed) catch {
        try report.addRefusal(manifest_display, "referenced license file is missing, unreadable, or escapes package root (fail-closed)");
        return .refused;
    };
    defer _ = std.c.close(fd);
    const ltxt = store.readFdAlloc(allocator, fd, LICENSE_FILE_MAX_BYTES) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        try report.addRefusal(manifest_display, "referenced license file is not readable (fail-closed)");
        return .refused;
    };
    defer allocator.free(ltxt);

    const ref_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ parent_display, trimmed });
    defer allocator.free(ref_path);

    var matches = try fingerprintAllLicenseTexts(allocator, ltxt);
    defer matches.deinit(allocator);
    if (matches.items.len == 0) {
        try report.addFinding(ref_path, "UNKNOWN", false, waived);
    } else {
        for (matches.items) |fp| {
            try report.addFinding(ref_path, fp, false, waived);
        }
    }
    return .ok;
}

fn collectCargoTomlLicense(
    allocator: Allocator,
    report: *LicenseReport,
    parent_fd: fsopen.Fd,
    parent_display: []const u8,
    child_path: []const u8,
    text: []const u8,
    waived: bool,
) Allocator.Error!ManifestOutcome {
    var doc = toml.parse(allocator, text, .{ .max_bytes = MANIFEST_MAX_BYTES }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            try report.addRefusal(child_path, "Cargo.toml could not be parsed for license verification (fail-closed)");
            return .refused;
        },
    };
    defer doc.deinit();

    if (doc.field("package", "license")) |val| {
        switch (val.*) {
            .string => |s| {
                const trimmed = std.mem.trim(u8, s, " \t");
                if (trimmed.len == 0) {
                    try report.addRefusal(child_path, "Cargo.toml package.license is empty (fail-closed)");
                    return .refused;
                }
                try report.addFinding(child_path, trimmed, false, waived);
            },
            .table => |*lt| {
                if (lt.entries.count() == 1 and lt.getBool("workspace") == true) {
                    const ws_val = doc.field("workspace.package", "license") orelse {
                        try report.addFinding(child_path, "UNKNOWN", false, waived);
                        try report.addWarning("Cargo.toml declares license.workspace = true without workspace.package.license in the same file");
                        return .ok;
                    };
                    switch (ws_val.*) {
                        .string => |ws| {
                            const trimmed = std.mem.trim(u8, ws, " \t");
                            if (trimmed.len == 0) {
                                try report.addRefusal(child_path, "Cargo.toml workspace.package.license is empty (fail-closed)");
                                return .refused;
                            }
                            try report.addFinding(child_path, trimmed, false, waived);
                        },
                        else => {
                            try report.addRefusal(child_path, "Cargo.toml workspace.package.license is not a string (fail-closed)");
                            return .refused;
                        },
                    }
                } else {
                    try report.addRefusal(child_path, "Cargo.toml package.license has unsupported table form (fail-closed)");
                    return .refused;
                }
            },
            else => {
                try report.addRefusal(child_path, "Cargo.toml package.license is not a string or workspace inheritance (fail-closed)");
                return .refused;
            },
        }
        return .ok;
    }

    if (doc.field("package", "license-file")) |lf_val| {
        switch (lf_val.*) {
            .string => |lf| {
                return fingerprintReferencedLicenseFile(allocator, report, parent_fd, parent_display, child_path, lf, waived);
            },
            .table => |*lt| {
                if (lt.entries.count() == 1 and lt.getBool("workspace") == true) {
                    const ws_lf = doc.field("workspace.package", "license-file") orelse {
                        try report.addFinding(child_path, "UNKNOWN", false, waived);
                        try report.addWarning("Cargo.toml declares license-file.workspace = true without workspace.package.license-file in the same file");
                        return .ok;
                    };
                    switch (ws_lf.*) {
                        .string => |lf| return fingerprintReferencedLicenseFile(allocator, report, parent_fd, parent_display, child_path, lf, waived),
                        else => {
                            try report.addRefusal(child_path, "Cargo.toml workspace.package.license-file is not a string (fail-closed)");
                            return .refused;
                        },
                    }
                } else {
                    try report.addRefusal(child_path, "Cargo.toml package.license-file has unsupported table form (fail-closed)");
                    return .refused;
                }
            },
            else => {
                try report.addRefusal(child_path, "Cargo.toml package.license-file is not a string (fail-closed)");
                return .refused;
            },
        }
    }

    if (doc.table("package") == null) {
        if (doc.field("workspace.package", "license")) |ws_val| {
            switch (ws_val.*) {
                .string => |ws| {
                    const trimmed = std.mem.trim(u8, ws, " \t");
                    if (trimmed.len == 0) {
                        try report.addRefusal(child_path, "Cargo.toml workspace.package.license is empty (fail-closed)");
                        return .refused;
                    }
                    try report.addFinding(child_path, trimmed, false, waived);
                },
                else => {
                    try report.addRefusal(child_path, "Cargo.toml workspace.package.license is not a string (fail-closed)");
                    return .refused;
                },
            }
        }
    }
    return .ok;
}

fn collectPyprojectTomlLicense(
    allocator: Allocator,
    report: *LicenseReport,
    parent_fd: fsopen.Fd,
    parent_display: []const u8,
    child_path: []const u8,
    text: []const u8,
    waived: bool,
) Allocator.Error!ManifestOutcome {
    var doc = toml.parse(allocator, text, .{ .max_bytes = MANIFEST_MAX_BYTES }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            try report.addRefusal(child_path, "pyproject.toml could not be parsed for license verification (fail-closed)");
            return .refused;
        },
    };
    defer doc.deinit();

    const val = doc.field("project", "license") orelse return .ok;
    switch (val.*) {
        .string => |s| {
            const trimmed = std.mem.trim(u8, s, " \t");
            if (trimmed.len == 0) {
                try report.addRefusal(child_path, "pyproject.toml project.license is empty (fail-closed)");
                return .refused;
            }
            try report.addFinding(child_path, trimmed, false, waived);
            return .ok;
        },
        .table => |*lt| {
            if (lt.entries.count() == 1) {
                if (lt.getString("text")) |s| {
                    const trimmed = std.mem.trim(u8, s, " \t");
                    if (trimmed.len == 0) {
                        try report.addRefusal(child_path, "pyproject.toml project.license.text is empty (fail-closed)");
                        return .refused;
                    }
                    try report.addFinding(child_path, trimmed, false, waived);
                    return .ok;
                }
                if (lt.getString("file")) |f| {
                    return fingerprintReferencedLicenseFile(allocator, report, parent_fd, parent_display, child_path, f, waived);
                }
            }
            try report.addRefusal(child_path, "pyproject.toml project.license has invalid table form (fail-closed)");
            return .refused;
        },
        else => {
            try report.addRefusal(child_path, "pyproject.toml project.license is not a string or table (fail-closed)");
            return .refused;
        },
    }
}

fn collectPackageJsonLicense(
    allocator: Allocator,
    report: *LicenseReport,
    child_path: []const u8,
    text: []const u8,
    waived: bool,
) Allocator.Error!ManifestOutcome {
    var parsed = qsyaml.json.parseFromSlice(std.json.Value, allocator, text, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            try report.addRefusal(child_path, "package.json could not be parsed for license verification (fail-closed)");
            return .refused;
        },
    };
    defer parsed.deinit();
    if (parsed.value != .object) {
        try report.addRefusal(child_path, "package.json root must be an object for license verification (fail-closed)");
        return .refused;
    }
    const lv = parsed.value.object.get("license") orelse return .ok;
    if (lv != .string) {
        try report.addRefusal(child_path, "package.json license field is not a string (fail-closed)");
        return .refused;
    }
    const trimmed = std.mem.trim(u8, lv.string, " \t");
    if (trimmed.len == 0) {
        try report.addRefusal(child_path, "package.json license field is empty (fail-closed)");
        return .refused;
    }
    try report.addFinding(child_path, trimmed, false, waived);
    return .ok;
}

fn collectQuickpackManifestLicense(
    allocator: Allocator,
    report: *LicenseReport,
    package_name: []const u8,
    is_dependency: bool,
    child_path: []const u8,
    text: []const u8,
    waived: bool,
) Allocator.Error!ManifestOutcome {
    var doc = qsyaml.parse(allocator, text, .{ .max_bytes = MANIFEST_MAX_BYTES }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            try report.addRefusal(child_path, "manifest could not be parsed for license verification (fail-closed)");
            return .refused;
        },
    };
    defer doc.deinit();
    const rm = doc.asMap(null) catch {
        try report.addRefusal(child_path, "manifest root must be a mapping for license verification (fail-closed)");
        return .refused;
    };
    const pkg_m = (rm.getOptionalMap("package", null) catch {
        try report.addRefusal(child_path, "manifest package section is invalid for license verification (fail-closed)");
        return .refused;
    }) orelse rm;
    const lic_opt = pkg_m.getOptionalString("license", null) catch {
        try report.addRefusal(child_path, "manifest package.license field is not a valid string (fail-closed)");
        return .refused;
    };
    if (lic_opt) |lic| {
        const trimmed = std.mem.trim(u8, lic, " \t");
        if (trimmed.len == 0) {
            try report.addRefusal(child_path, "manifest package.license is empty (fail-closed)");
            return .refused;
        }
        try report.addFinding(child_path, trimmed, false, waived);
    }

    // W1: record and ignore any `licenses.waive` / `license_policy.waive` declared inside a
    // dependency's own manifest (never reads the root consumer policy, which LG-3 confines).
    if (is_dependency) {
        const pol_val = rm.get("licenses") orelse rm.get("license_policy");
        if (pol_val) |pv| {
            if (pv.asMap("licenses", null)) |pm| {
                if (pm.get("waive")) |wv| {
                    if (wv.asList("waive", null)) |wlist| {
                        for (wlist) |witem| {
                            if (witem.asMap("waive", null)) |wm| {
                                const wp: []const u8 = if (wm.get("path")) |pv2| switch (pv2.*) {
                                    .scalar => |sc| sc.text,
                                    else => "<invalid>",
                                } else "<unknown>";
                                const wr: []const u8 = if (wm.get("reason")) |rv2| switch (rv2.*) {
                                    .scalar => |sc| sc.text,
                                    else => "dependency waiver ignored",
                                } else "dependency waiver ignored";
                                try report.addIgnoredWaiver(package_name, wp, wr);
                            } else |_| {
                                try report.addIgnoredWaiver(package_name, child_path, "dependency waiver entry ignored");
                            }
                        }
                    } else |_| {
                        try report.addIgnoredWaiver(package_name, child_path, "dependency waiver section ignored");
                    }
                }
            } else |_| {
                try report.addIgnoredWaiver(package_name, child_path, "dependency policy section ignored");
            }
        }
    }
    return .ok;
}

// ── Single Per-Entry Decider: `coverEntry` ───────────────────────────────────

pub const CoverContext = struct {
    allocator: Allocator,
    root_display: []const u8,
    package_name: []const u8,
    is_dependency: bool,
    exempt_root_store_dirs: bool = false,
    report: *LicenseReport,
    scan_buf: []u8,
    root_has_mit: bool = false,
    root_has_apache: bool = false,
    root_has_named_mit: bool = false,
    root_has_named_apache: bool = false,

    pub fn displayPath(self: *const CoverContext, rel_path: []const u8) Allocator.Error![]u8 {
        if (std.mem.eql(u8, rel_path, ".")) return self.allocator.dupe(u8, self.root_display);
        return std.fmt.allocPrint(self.allocator, "{s}/{s}", .{ self.root_display, rel_path });
    }

    fn parentDisplayPath(self: *const CoverContext, rel_path: []const u8) Allocator.Error![]u8 {
        if (std.fs.path.dirname(rel_path)) |dir_rel| {
            return std.fmt.allocPrint(self.allocator, "{s}/{s}", .{ self.root_display, dir_rel });
        }
        return self.allocator.dupe(u8, self.root_display);
    }
};

fn textCaptureLimit(name: []const u8) ?usize {
    if (isLicenseFileName(name) or isNoticeFileName(name)) return LICENSE_FILE_MAX_BYTES;
    if (isQuickpackManifestName(name) or
        std.mem.eql(u8, name, "Cargo.toml") or
        std.mem.eql(u8, name, "pyproject.toml") or
        std.mem.eql(u8, name, "package.json"))
    {
        return MANIFEST_MAX_BYTES;
    }
    return null;
}

/// Fault-injectable file coverage helper (used by both production `coverEntry` and unit fault tests).
pub fn coverRegularFileWithReader(
    ctx: *CoverContext,
    entry: tree_walk.Entry,
    policy: ?*const LicensePolicy,
    reader: anytype,
) Allocator.Error!Outcome {
    const a = ctx.allocator;
    const disp = try ctx.displayPath(entry.rel_path);
    defer a.free(disp);

    const check_waiver = if (policy) |pol| pol.hasWaiverForPath(ctx.package_name, entry.rel_path) else false;
    var hasher: std.crypto.hash.sha2.Sha256 = std.crypto.hash.sha2.Sha256.init(.{});

    const base_cap_limit = textCaptureLimit(entry.name);
    const is_root_readme = entry.depth == 0 and isReadmeMarkdownName(entry.name);
    const cap_limit: ?usize = base_cap_limit orelse if (is_root_readme) README_FRONTMATTER_MAX_BYTES else null;
    const capture_prefix_only = base_cap_limit == null and is_root_readme;
    var captured: std.ArrayListUnmanaged(u8) = .empty;
    defer captured.deinit(a);

    var spdx_list: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (spdx_list.items) |s| a.free(s);
        spdx_list.deinit(a);
    }

    scanStreamImpl(
        a,
        reader,
        ctx.scan_buf,
        if (check_waiver) &hasher else null,
        if (cap_limit != null) &captured else null,
        cap_limit orelse 0,
        capture_prefix_only,
        &spdx_list,
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.ReadFailed => {
            try ctx.report.addRefusal(disp, "file is not readable for license verification (fail-closed)");
            return .refused;
        },
        error.SpdxLineTooLong => {
            try ctx.report.addRefusal(disp, "SPDX-License-Identifier line exceeds 4096-byte limit (fail-closed)");
            return .refused;
        },
        error.TextTooLarge => {
            try ctx.report.addRefusal(disp, "license or manifest file exceeds size limit for verification (fail-closed)");
            return .refused;
        },
    };

    var waived = false;
    if (check_waiver) {
        var digest: [32]u8 = undefined;
        hasher.final(&digest);
        const hex = std.fmt.bytesToHex(digest, .lower);
        if (policy.?.findMatchingWaiver(ctx.package_name, entry.rel_path, &hex)) |w| {
            waived = true;
            try ctx.report.addAppliedWaiver(w);
        } else {
            std.debug.print("qpk: the license waiver for '{s}' does not apply, because the file has changed; its sha256 is now {s}\n", .{ entry.rel_path, hex });
        }
    }

    const is_lic = isLicenseFileName(entry.name);
    const is_notice = isNoticeFileName(entry.name);

    for (spdx_list.items) |spdx| {
        try ctx.report.addFinding(disp, spdx, !is_lic and !is_notice, waived);
    }

    if (is_notice) {
        if (entry.depth == 0) {
            ctx.report.has_notice_file = true;
            ctx.report.requires_attribution = true;
        }
        var matches = try fingerprintAllLicenseTexts(a, captured.items);
        defer matches.deinit(a);
        for (matches.items) |fp| {
            try ctx.report.addFinding(disp, fp, false, waived);
        }
    } else if (is_lic) {
        if (entry.depth == 0) ctx.report.has_license_file = true;
        var matches = try fingerprintAllLicenseTexts(a, captured.items);
        defer matches.deinit(a);
        if (matches.items.len == 0 and spdx_list.items.len == 0) {
            try ctx.report.addFinding(disp, "UNKNOWN", false, waived);
        } else {
            for (matches.items) |fp| {
                try ctx.report.addFinding(disp, fp, false, waived);
            }
            if (entry.depth == 0 and matches.items.len > 0) {
                const primary_fp = matches.items[0];
                if (std.ascii.eqlIgnoreCase(primary_fp, "MIT")) {
                    ctx.root_has_mit = true;
                    if (std.ascii.eqlIgnoreCase(entry.name, "LICENSE-MIT")) ctx.root_has_named_mit = true;
                }
                if (std.ascii.eqlIgnoreCase(primary_fp, "Apache-2.0")) {
                    ctx.root_has_apache = true;
                    if (std.ascii.eqlIgnoreCase(entry.name, "LICENSE-APACHE") or
                        std.ascii.eqlIgnoreCase(entry.name, "LICENSE-APACHE-2.0"))
                    {
                        ctx.root_has_named_apache = true;
                    }
                }
            }
        }
    } else if (isQuickpackManifestName(entry.name)) {
        const res = try collectQuickpackManifestLicense(a, ctx.report, ctx.package_name, ctx.is_dependency, disp, captured.items, waived);
        if (res == .refused) return .refused;
    } else if (std.mem.eql(u8, entry.name, "Cargo.toml")) {
        const parent_disp = try ctx.parentDisplayPath(entry.rel_path);
        defer a.free(parent_disp);
        const res = try collectCargoTomlLicense(a, ctx.report, entry.parent_fd, parent_disp, disp, captured.items, waived);
        if (res == .refused) return .refused;
    } else if (std.mem.eql(u8, entry.name, "pyproject.toml")) {
        const parent_disp = try ctx.parentDisplayPath(entry.rel_path);
        defer a.free(parent_disp);
        const res = try collectPyprojectTomlLicense(a, ctx.report, entry.parent_fd, parent_disp, disp, captured.items, waived);
        if (res == .refused) return .refused;
    } else if (std.mem.eql(u8, entry.name, "package.json")) {
        const res = try collectPackageJsonLicense(a, ctx.report, disp, captured.items, waived);
        if (res == .refused) return .refused;
    } else if (is_root_readme) {
        if (parseHfReadmeFrontmatterLicense(captured.items)) |hf_lic| {
            try ctx.report.addReadmeFinding(disp, hf_lic, waived);
        }
    }

    return .scanned;
}

fn coverRegularFile(
    ctx: *CoverContext,
    entry: tree_walk.Entry,
    policy: ?*const LicensePolicy,
) Allocator.Error!Outcome {
    const a = ctx.allocator;
    var f = fsopen.openFile(a, entry.parent_fd, entry.name, .{
        .source = .walk,
        .max_bytes = std.math.maxInt(usize),
    }) catch |err| {
        if (err == fsopen.Error.OutOfMemory) return error.OutOfMemory;
        const disp = try ctx.displayPath(entry.rel_path);
        defer a.free(disp);
        const msg = try std.fmt.allocPrint(a, "file is not readable for license verification ({s}; fail-closed)", .{@errorName(err)});
        defer a.free(msg);
        try ctx.report.addRefusal(disp, msg);
        return .refused;
    };
    defer f.close();
    var reader: FdReader = .{ .fd = f.fd };
    return coverRegularFileWithReader(ctx, entry, policy, &reader);
}

/// The single per-entry decider (Invariant 2): exhaustive `switch (entry.kind)` with NO `else` arm.
pub fn coverEntry(
    ctx: *CoverContext,
    entry: tree_walk.Entry,
    policy: ?*const LicensePolicy,
) Allocator.Error!Outcome {
    if (matchExempt(entry.name)) |rule| {
        const disp = try ctx.displayPath(entry.rel_path);
        defer ctx.allocator.free(disp);
        try ctx.report.addExemption(disp, rule);
        return .exempt;
    }
    if (ctx.exempt_root_store_dirs and entry.depth == 1 and entry.kind == .directory and isWorktreeStoreDir(entry.name)) {
        const disp = try ctx.displayPath(entry.rel_path);
        defer ctx.allocator.free(disp);
        try ctx.report.addExemption(disp, WORKTREE_STORE_EXEMPT);
        return .exempt;
    }
    return switch (entry.kind) {
        .file => try coverRegularFile(ctx, entry, policy),
        .directory => blk: {
            if (entry.depth > tree_walk.MAX_DEPTH) {
                const disp = try ctx.displayPath(entry.rel_path);
                defer ctx.allocator.free(disp);
                try ctx.report.addRefusal(disp, "directory nesting exceeded depth limit of 64 (fail-closed)");
                break :blk .refused;
            }
            break :blk .walked;
        },
        .sym_link => blk: {
            const disp = try ctx.displayPath(entry.rel_path);
            defer ctx.allocator.free(disp);
            try ctx.report.addRefusal(disp, "symlink refused by license gate (fail-closed)");
            break :blk .refused;
        },
        .special => blk: {
            const disp = try ctx.displayPath(entry.rel_path);
            defer ctx.allocator.free(disp);
            try ctx.report.addRefusal(disp, "special file (FIFO/device/socket) refused by license gate (fail-closed)");
            break :blk .refused;
        },
        .unreadable => blk: {
            const disp = try ctx.displayPath(entry.rel_path);
            defer ctx.allocator.free(disp);
            const err_name = if (entry.err) |e| @errorName(e) else "Unreadable";
            const msg = try std.fmt.allocPrint(ctx.allocator, "entry could not be opened, statted, or listed ({s}; fail-closed)", .{err_name});
            defer ctx.allocator.free(msg);
            try ctx.report.addRefusal(disp, msg);
            break :blk .refused;
        },
    };
}

const PrimarySelection = struct {
    spdx: []const u8,
    category: LicenseCategory,
    from_readme: bool,
};

/// Single-owner 4-step primary license selection shared by `finalizeReport` and `declaredLicense`:
/// 1. Dual root `LICENSE-MIT` + `LICENSE-APACHE*` (or `LICENSE` MIT + `LICENSE-APACHE*`).
/// 2. First non-source-header, non-README finding with a known license category.
/// 3. First README frontmatter finding with a known license category.
/// 4. First non-README finding (any category), falling back to the first finding overall.
fn selectPrimaryLicense(
    comptime FindingT: type,
    findings: []const FindingT,
    root_has_mit: bool,
    root_has_apache: bool,
    root_has_named_mit: bool,
    root_has_named_apache: bool,
) ?PrimarySelection {
    if (root_has_mit and root_has_apache) {
        const is_rust_dual = root_has_named_mit and root_has_named_apache;
        return .{
            .spdx = if (is_rust_dual) "MIT OR Apache-2.0" else "MIT AND Apache-2.0",
            .category = .permissive,
            .from_readme = false,
        };
    }
    for (findings) |f| {
        const from_hdr = if (@hasField(FindingT, "from_source_header")) f.from_source_header else false;
        const cat = if (@hasField(FindingT, "category")) f.category else classifySpdx(f.spdx);
        if (!from_hdr and !f.from_readme and cat != .unknown_or_missing) {
            return .{ .spdx = f.spdx, .category = cat, .from_readme = false };
        }
    }
    for (findings) |f| {
        const cat = if (@hasField(FindingT, "category")) f.category else classifySpdx(f.spdx);
        if (f.from_readme and cat != .unknown_or_missing) {
            return .{ .spdx = f.spdx, .category = cat, .from_readme = true };
        }
    }
    for (findings) |f| {
        if (!f.from_readme) {
            const cat = if (@hasField(FindingT, "category")) f.category else classifySpdx(f.spdx);
            return .{ .spdx = f.spdx, .category = cat, .from_readme = false };
        }
    }
    if (findings.len > 0) {
        const f = findings[0];
        const cat = if (@hasField(FindingT, "category")) f.category else classifySpdx(f.spdx);
        return .{ .spdx = f.spdx, .category = cat, .from_readme = f.from_readme };
    }
    return null;
}

fn finalizeReport(
    allocator: Allocator,
    report: *LicenseReport,
    root_display: []const u8,
    root_has_mit: bool,
    root_has_apache: bool,
    root_has_named_mit: bool,
    root_has_named_apache: bool,
    policy_opt: ?*const LicensePolicy,
) error{ OutOfMemory, LicenseAccountingMismatch }!void {
    try report.verifyAccounting();

    if (selectPrimaryLicense(
        LicenseFinding,
        report.findings.items,
        root_has_mit,
        root_has_apache,
        root_has_named_mit,
        root_has_named_apache,
    )) |sel| {
        report.primary_license = try allocator.dupe(u8, sel.spdx);
        report.primary_category = sel.category;
        report.primary_from_readme = sel.from_readme;
    }
    if (report.primary_license) |pl| {
        if (spdxRequiresAttribution(pl)) report.requires_attribution = true;
    }

    const default_pol: LicensePolicy = .{};
    const pol = policy_opt orelse &default_pol;
    const has_explicit_allow = pol.allow.items.len > 0;
    const allow_all = pol.allowsWildcard();

    if (pol.check) {
        // D4/D5: Refusals NEVER get waived by `allow: ["*"]` or `allow_unknown`.
        if (report.refused.items.len > 0) {
            const first_ref = report.refused.items[0];
            try report.setBlocked(first_ref.path, "REFUSED", first_ref.reason);
        }
        if (!report.blocked) {
            for (report.findings.items) |f| {
                if (f.waived) continue;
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
        }

        if (!report.blocked and report.findings.items.len == 0) {
            if (!pol.allow_unknown and !allow_all) {
                try report.setBlocked(
                    root_display,
                    "MISSING",
                    "no LICENSE/COPYING file, package.license, or SPDX-License-Identifier found (fail-closed)",
                );
            } else {
                try report.addWarning("no LICENSE/SPDX metadata found (allowed by licenses policy)");
            }
        }
    }

    if (report.has_notice_file) {
        try report.addWarning("NOTICE file present: preserve LICENSE and NOTICE attribution when redistributing");
    }
}

pub const CheckOptions = struct {
    package_name: []const u8 = "",
    is_dependency: bool = false,
    exempt_root_store_dirs: bool = false,
    /// Test-only fault-injection hook to verify `finalizeReport` invokes `verifyAccounting()`.
    /// Comptime-eliminated in non-test builds.
    test_drop_first_outcome: bool = false,
};

pub fn checkPackageTree(
    allocator: Allocator,
    dir: *const store.Dir,
    policy_opt: ?*const LicensePolicy,
    opts: CheckOptions,
) error{ OutOfMemory, LicenseAccountingMismatch }!LicenseReport {
    var report = LicenseReport.init(allocator);
    errdefer report.deinit();

    const scan_buf = try allocator.alloc(u8, STREAM_CHUNK_BYTES + STREAM_TAIL_RESERVE);
    defer allocator.free(scan_buf);

    var cover_ctx: CoverContext = .{
        .allocator = allocator,
        .root_display = dir.path,
        .package_name = opts.package_name,
        .is_dependency = opts.is_dependency,
        .exempt_root_store_dirs = opts.exempt_root_store_dirs,
        .report = &report,
        .scan_buf = scan_buf,
    };

    const Visitor = struct {
        ctx: *CoverContext,
        policy: ?*const LicensePolicy,
        drop_first_outcome: bool,
        dropped_one: bool = false,

        pub fn visit(self: *@This(), entry: tree_walk.Entry) Allocator.Error!tree_walk.Action {
            const outcome = try coverEntry(self.ctx, entry, self.policy);
            if (@import("builtin").is_test and self.drop_first_outcome and !self.dropped_one and
                (outcome == .scanned or outcome == .walked))
            {
                self.dropped_one = true;
                return .skip_children;
            }
            switch (outcome) {
                .scanned => self.ctx.report.scanned += 1,
                .walked => self.ctx.report.walked += 1,
                .refused, .exempt => {},
            }
            return switch (outcome) {
                .walked => .descend,
                .scanned, .refused, .exempt => .skip_children,
            };
        }
    };

    var visitor: Visitor = .{
        .ctx = &cover_ctx,
        .policy = policy_opt,
        .drop_first_outcome = opts.test_drop_first_outcome,
    };
    const walk_res = try tree_walk.walk(allocator, dir.fd, &visitor);
    report.yielded = walk_res.yielded;

    try finalizeReport(
        allocator,
        &report,
        dir.path,
        cover_ctx.root_has_mit,
        cover_ctx.root_has_apache,
        cover_ctx.root_has_named_mit,
        cover_ctx.root_has_named_apache,
        policy_opt,
    );
    return report;
}

/// Compatibility entry point for unit tests and `publish_gate.zig`.
pub fn checkPackageLicense(
    allocator: Allocator,
    io: std.Io,
    dir: *const store.Dir,
    is_code_pkg: bool,
    policy_opt: ?*const LicensePolicy,
) error{ OutOfMemory, LicenseAccountingMismatch }!LicenseReport {
    _ = io;
    _ = is_code_pkg;
    return checkPackageTree(allocator, dir, policy_opt, .{});
}

// ── Our Own Packages: the files, `package.license` and the NOTICE say the same (#2459) ──

/// `text` is a sentence of the license. A file with this sentence and a copyright line has the license text.
pub const OwnLicense = struct {
    spdx: []const u8,
    text: []const u8,
};

/// The only list of licenses that a package of an official repository may have. The first one is the license
/// of our own code; its text is in the LICENSE at the top of the repository.
pub const OWN_LICENSES = [_]OwnLicense{
    .{ .spdx = "Apache-2.0", .text = "Apache License" },
    .{ .spdx = "MIT", .text = "Permission is hereby granted, free of charge, to any person obtaining a copy" },
    .{ .spdx = "BSD-3-Clause", .text = "Redistribution and use in source and binary forms, with or without modification" },
    .{ .spdx = "PSF-2.0", .text = "PYTHON SOFTWARE FOUNDATION LICENSE VERSION 2" },
};

/// One bit for each row of `OWN_LICENSES`.
pub const OwnSet = u8;

fn ownBit(i: usize) OwnSet {
    return @as(OwnSet, 1) << @intCast(i);
}

const OwnParse = struct {
    set: OwnSet = 0,
    ok: bool = true,

    fn atom(_: void, base: []const u8, exc: ?[]const u8) OwnParse {
        if (exc == null) {
            for (OWN_LICENSES, 0..) |lic, i| if (std.mem.eql(u8, lic.spdx, base)) return .{ .set = ownBit(i) };
        }
        return .{ .ok = false };
    }

    fn both(a: OwnParse, b: OwnParse) OwnParse {
        return .{ .set = a.set | b.set, .ok = a.ok and b.ok };
    }

    /// Our packages do not leave a choice to the user.
    fn either(_: OwnParse, _: OwnParse) OwnParse {
        return .{ .ok = false };
    }
};

/// The licenses in `expr`, or null if it is not a list of rows of `OWN_LICENSES` joined with AND.
pub fn ownLicenses(expr: []const u8) ?OwnSet {
    const got = SpdxParser.eval(OwnParse, expr, {}, OwnParse.atom, OwnParse.both, OwnParse.either) orelse return null;
    return if (got.ok) got.set else null;
}

/// True if `expr` is what an official package may declare: Apache-2.0, alone or with others of `OWN_LICENSES`.
pub fn isOwnDeclaration(expr: []const u8) bool {
    return (ownLicenses(expr) orelse 0) & ownBit(0) != 0;
}

/// What is wrong with the licenses of one of our packages. Empty if all is right.
pub const OwnReport = struct {
    allocator: Allocator,
    problems: std.ArrayListUnmanaged([]u8) = .empty,

    pub fn deinit(self: *OwnReport) void {
        for (self.problems.items) |p| self.allocator.free(p);
        self.problems.deinit(self.allocator);
    }

    fn add(self: *OwnReport, comptime fmt: []const u8, args: anytype) Allocator.Error!void {
        const text = try std.fmt.allocPrint(self.allocator, fmt, args);
        errdefer self.allocator.free(text);
        try self.problems.append(self.allocator, text);
    }
};

/// Has one row for each file that comes from another project, with its license.
pub const PROVENANCE_FILE: [:0]const u8 = "PROVENANCE.tsv";

fn readOwnFile(a: Allocator, dir: *const store.Dir, rel: []const u8, max_bytes: usize) DeclaredError!?[]u8 {
    return fsopen.readOptional(a, dir.fd, rel, .{ .source = .walk, .max_bytes = max_bytes }) catch |err| switch (err) {
        fsopen.Error.OutOfMemory => error.OutOfMemory,
        else => error.UnreadableRootLicense,
    };
}

/// The licenses in the column `license` of PROVENANCE.tsv. `verifyProvenanceTsv` of quickgroup-common checks the
/// other columns against the files, in the tests of each group.
fn addProvenance(out: *OwnReport, text: []const u8, has: *[OWN_LICENSES.len]?[]const u8) Allocator.Error!void {
    var path_col: ?usize = null;
    var license_col: ?usize = null;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trimEnd(u8, raw, "\r");
        if (std.mem.trim(u8, line, " \t").len == 0 or line[0] == '#') continue;
        const is_header = license_col == null;
        var path: []const u8 = "";
        var spdx: []const u8 = "";
        var cols = std.mem.splitScalar(u8, line, '\t');
        var i: usize = 0;
        while (cols.next()) |col| : (i += 1) {
            if (is_header) {
                if (std.mem.eql(u8, col, "local_path")) path_col = i;
                if (std.mem.eql(u8, col, "license")) license_col = i;
            } else {
                if (i == path_col.?) path = col;
                if (i == license_col.?) spdx = col;
            }
        }
        if (is_header) {
            if (path_col != null and license_col != null) continue;
            return out.add("the first line of {s} must name the columns local_path and license", .{PROVENANCE_FILE});
        }
        const set = ownLicenses(spdx) orelse {
            try out.add("{s} has the license '{s}' for {s}, which our packages may not have", .{ PROVENANCE_FILE, spdx, path });
            continue;
        };
        for (has, 0..) |*first, n| if (set & ownBit(n) != 0 and first.* == null) {
            first.* = path;
        };
    }
}

/// The one owner of the license rule for our own packages. The licenses of the files of a package must be the
/// ones in `package.license`, and the package must have the text of each one that is not Apache-2.0, in a NOTICE
/// or LICENSE file that a fetch by Zig keeps.
///
/// A file counts with its SPDX line, with a license text in a NOTICE or LICENSE file, and with its row in
/// PROVENANCE.tsv. Code of somebody else that says nothing about it cannot be found here.
///
/// `tree` is the report on the files that ship. They can hold other packages too, as the source archive of qpk
/// does, so only the findings below `dir.path` count. `dir` is open on the same files of the package.
pub fn checkOwnPackage(
    a: Allocator,
    dir: *const store.Dir,
    package_name: []const u8,
    tree: *const LicenseReport,
) (DeclaredError || error{InvalidAdapter})!OwnReport {
    var out: OwnReport = .{ .allocator = a };
    errdefer out.deinit();

    const provenance = try readOwnFile(a, dir, PROVENANCE_FILE, MANIFEST_MAX_BYTES);
    defer if (provenance) |text| a.free(text);

    var zon: ?adapter.ZigZonMeta = null;
    defer if (zon) |*z| z.deinit(a);
    if (try readOwnFile(a, dir, "build.zig.zon", MANIFEST_MAX_BYTES)) |text| {
        defer a.free(text);
        zon = adapter.parseZigZon(a, text) catch |err| {
            if (err != error.OutOfMemory) std.debug.print("qpk: {s}: build.zig.zon is not valid\n", .{package_name});
            return err;
        };
    }

    var declared: OwnSet = 0;
    var texts: OwnSet = 0;
    // For each license, the first file that has it.
    var has: [OWN_LICENSES.len]?[]const u8 = @splat(null);
    for (tree.findings.items) |f| {
        if (f.waived) continue;
        if (!std.mem.startsWith(u8, f.path, dir.path) or f.path.len <= dir.path.len or f.path[dir.path.len] != '/') continue;
        const rel = f.path[dir.path.len + 1 ..];
        const set = ownLicenses(f.spdx) orelse {
            try out.add("{s} has the license '{s}', which our packages may not have", .{ rel, f.spdx });
            continue;
        };
        if (std.mem.eql(u8, rel, manifest.MANIFEST_FILE)) {
            declared = set;
            continue;
        }
        for (&has, 0..) |*first, i| if (set & ownBit(i) != 0 and first.* == null) {
            first.* = rel;
        };
        const base = std.fs.path.basename(rel);
        if (!isLicenseFileName(base) and !isNoticeFileName(base)) continue;
        if (zon) |*z| if (!z.keeps(rel)) {
            try out.add("{s} is not in .paths of build.zig.zon, so a fetch by Zig drops it", .{rel});
            continue;
        };
        const text = (try readOwnFile(a, dir, rel, LICENSE_FILE_MAX_BYTES)) orelse continue;
        defer a.free(text);
        if (std.mem.indexOf(u8, text, "Copyright") == null) continue;
        for (OWN_LICENSES, 0..) |lic, i| if (std.mem.indexOf(u8, text, lic.text) != null) {
            texts |= ownBit(i);
        };
    }
    if (provenance) |text| try addProvenance(&out, text, &has);

    if (declared & ownBit(0) == 0) try out.add("package.license must have {s}, the license of our own code", .{OWN_LICENSES[0].spdx});
    for (OWN_LICENSES[1..], 1..) |lic, i| {
        const says = declared & ownBit(i) != 0;
        if (has[i]) |path| {
            if (!says) try out.add("{s} has the license {s}, but package.license does not say it", .{ path, lic.spdx });
        } else if (says) try out.add("package.license says {s}, but no file has it", .{lic.spdx});
        if ((says or has[i] != null) and texts & ownBit(i) == 0)
            try out.add("no NOTICE or LICENSE file has the text of {s} with its copyright line", .{lic.spdx});
    }
    return out;
}

/// The rule for a folder that holds one package and nothing else. What the general check refuses is a problem too.
pub fn checkOwnFolder(
    a: Allocator,
    dir: *const store.Dir,
    package_name: []const u8,
) (DeclaredError || error{ LicenseAccountingMismatch, InvalidAdapter })!OwnReport {
    var tree = try checkPackageTree(a, dir, null, .{ .package_name = package_name });
    defer tree.deinit();
    var out = try checkOwnPackage(a, dir, package_name, &tree);
    errdefer out.deinit();
    if (tree.blocked) try out.add("{s}: {s}", .{ tree.block_path.?, tree.block_reason.? });
    return out;
}

test "#2459: in an archive with other packages, only the files of the package count, with its waivers" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const fixture = "// " ++ MARKER_ASCII ++ " GPL-3.0-only\n";
    try tmp.dir.createDirPath(io, "packages/demo");
    try tmp.dir.createDirPath(io, "packages/demo-more");
    try tmp.dir.writeFile(io, .{ .sub_path = "packages/demo/quickpack.yaml", .data = "package:\n  name: demo\n  license: Apache-2.0\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "packages/demo/fixture.zig", .data = fixture });
    try tmp.dir.writeFile(io, .{ .sub_path = "packages/demo-more/lib.zig", .data = "// " ++ MARKER_ASCII ++ " MIT\n" });
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root);
    const own = try std.fmt.allocPrint(a, "{s}/packages/demo", .{root});
    defer a.free(own);
    var archive = try store.Dir.openPath(a, root);
    defer archive.close();
    var dir = try store.Dir.openPath(a, own);
    defer dir.close();

    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(fixture, &digest, .{});
    var policy: LicensePolicy = .{};
    defer policy.deinit(a);
    // A waiver names the file from the top of the archive.
    try policy.waive.append(a, .{
        .package = try a.dupe(u8, "demo"),
        .path = try a.dupe(u8, "packages/demo/fixture.zig"),
        .sha256 = try a.dupe(u8, &std.fmt.bytesToHex(digest, .lower)),
        .reason = try a.dupe(u8, "fixture"),
    });
    for ([_]?*const LicensePolicy{ &policy, null }, [_]usize{ 0, 1 }) |p, problems| {
        var tree = try checkPackageTree(a, &archive, p, .{ .package_name = "demo" });
        defer tree.deinit();
        var got = try checkOwnPackage(a, &dir, "demo", &tree);
        defer got.deinit();
        try std.testing.expectEqual(problems, got.problems.items.len);
    }
}

test "#2459: checkOwnPackage compares the files, package.license and the NOTICE" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const mit = "Third-party code\nCopyright (c) 2026 Example\nLicensed under the MIT License.\n\n" ++
        "Permission is hereby granted, free of charge, to any person obtaining a copy\nof this software, without restriction.\n";
    const bsd = "Copyright (c) 2026 Example\nRedistribution and use in source and binary forms, with or without modification,\n" ++
        "are permitted.\n* Neither the name of the copyright holder may be used.\n";
    const mit_line = "// " ++ MARKER_ASCII ++ " MIT\n";
    const header = "local_path\tsource_repo\tcommit_sha\tsource_path\tlicense\tsha256\n";
    const Case = struct {
        name: []const u8,
        license: []const u8 = "Apache-2.0",
        source: []const u8 = "// " ++ MARKER_ASCII ++ " Apache-2.0\n",
        notice: []const u8 = "",
        provenance: []const u8 = "",
        paths: []const u8 = "\"\"",
        /// A part of the message of each problem, in order.
        want: []const []const u8 = &.{},
    };
    const cases = [_]Case{
        .{ .name = "only our own code" },
        .{ .name = "all right with MIT", .license = "Apache-2.0 AND MIT", .source = mit_line, .notice = mit },
        .{ .name = "three licenses", .license = "Apache-2.0 AND MIT AND BSD-3-Clause", .notice = mit ++ bsd },
        .{
            // quickgroup-common, qs_nonfinite, quickquant: once the file says it.
            .name = "a file with MIT and nothing else",
            .source = mit_line,
            .want = &.{ "src/lib.zig has the license MIT", "no NOTICE or LICENSE file has the text of MIT" },
        },
        .{
            // The six quickgroup-rdna packages, quickformats, quickdraft.
            .name = "a NOTICE with MIT that package.license does not say",
            .notice = mit,
            .want = &.{"NOTICE has the license MIT, but package.license does not say it"},
        },
        .{
            // quickmlx.
            .name = "a NOTICE with BSD that package.license does not say",
            .license = "Apache-2.0 AND MIT",
            .notice = mit ++ bsd,
            .want = &.{"NOTICE has the license BSD-3-Clause, but package.license does not say it"},
        },
        .{
            .name = "package.license says more than the files",
            .license = "Apache-2.0 AND MIT",
            .want = &.{ "package.license says MIT, but no file has it", "no NOTICE or LICENSE file has the text of MIT" },
        },
        .{
            .name = "a NOTICE that only names the license",
            .license = "Apache-2.0 AND MIT",
            .notice = "Copyright (c) 2026 Example\nLicensed under the MIT License. The text is in another package.\n",
            .want = &.{"no NOTICE or LICENSE file has the text of MIT"},
        },
        .{
            .name = "a NOTICE without a copyright line",
            .license = "Apache-2.0 AND MIT",
            .notice = "Permission is hereby granted, free of charge, to any person obtaining a copy, without restriction.\n",
            .want = &.{"no NOTICE or LICENSE file has the text of MIT"},
        },
        .{
            .name = "a fetch by Zig drops the NOTICE",
            .license = "Apache-2.0 AND MIT",
            .notice = mit,
            .paths = "\"src\", \"build.zig.zon\"",
            .want = &.{ "NOTICE is not in .paths", "no NOTICE or LICENSE file has the text of MIT" },
        },
        .{ .name = "the NOTICE is in .paths", .license = "Apache-2.0 AND MIT", .notice = mit, .paths = "\"src\", \"NOTICE\"" },
        .{
            // quickgroup-rdna-drafter and -sampling: no file there has an MIT line.
            .name = "only PROVENANCE.tsv says MIT",
            .provenance = "# a comment\n" ++ header ++ "src/lib.zig\ta/b\t0\tx.s\tMIT\t0\n",
            .want = &.{ "src/lib.zig has the license MIT", "no NOTICE or LICENSE file has the text of MIT" },
        },
        .{
            .name = "a license in PROVENANCE.tsv that we do not allow",
            .provenance = header ++ "src/lib.zig\ta/b\t0\tx.s\tISC\t0\n",
            .want = &.{"PROVENANCE.tsv has the license 'ISC' for src/lib.zig"},
        },
        .{
            .name = "PROVENANCE.tsv without its columns",
            .provenance = "src/lib.zig\tMIT\n",
            .want = &.{"must name the columns"},
        },
        .{ .name = "a license that we do not allow", .source = "// " ++ MARKER_ASCII ++ " ISC\n", .want = &.{"src/lib.zig has the license 'ISC'"} },
        .{ .name = "a choice", .source = "// " ++ MARKER_ASCII ++ " MIT OR Apache-2.0\n", .want = &.{"'MIT OR Apache-2.0'"} },
        .{
            .name = "package.license without our own",
            .license = "MIT",
            .notice = mit,
            .want = &.{"package.license must have Apache-2.0"},
        },
    };
    for (cases) |case| {
        errdefer std.debug.print("case: {s}\n", .{case.name});
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.createDirPath(io, "src");
        const yaml = try std.fmt.allocPrint(a, "package:\n  name: demo\n  license: {s}\n", .{case.license});
        defer a.free(yaml);
        const zon = try std.mem.concat(a, u8, &.{ ".{ .name = .demo, .paths = .{ ", case.paths, " } }\n" });
        defer a.free(zon);
        try tmp.dir.writeFile(io, .{ .sub_path = "quickpack.yaml", .data = yaml });
        try tmp.dir.writeFile(io, .{ .sub_path = "build.zig.zon", .data = zon });
        try tmp.dir.writeFile(io, .{ .sub_path = "src/lib.zig", .data = case.source });
        if (case.notice.len > 0) try tmp.dir.writeFile(io, .{ .sub_path = "NOTICE", .data = case.notice });
        if (case.provenance.len > 0) try tmp.dir.writeFile(io, .{ .sub_path = PROVENANCE_FILE, .data = case.provenance });
        const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
        defer a.free(root);
        var dir = try store.Dir.openPath(a, root);
        defer dir.close();
        var got = try checkOwnFolder(a, &dir, "demo");
        defer got.deinit();
        errdefer for (got.problems.items) |p| std.debug.print("got: {s}\n", .{p});
        try std.testing.expectEqual(case.want.len, got.problems.items.len);
        for (case.want, got.problems.items) |want, problem| {
            try std.testing.expect(std.mem.indexOf(u8, problem, want) != null);
        }
    }
}

test "#2459: isOwnDeclaration takes only Apache-2.0, alone or joined with our other licenses" {
    for ([_][]const u8{ "Apache-2.0", "Apache-2.0 AND MIT", "Apache-2.0 AND MIT AND BSD-3-Clause", "Apache-2.0 AND PSF-2.0" }) |ok|
        try std.testing.expect(isOwnDeclaration(ok));
    for ([_][]const u8{ "", "MIT", "Apache-2.0 OR MIT", "Apache-2.0 AND GPL-3.0", "Apache-2.0 AND MIT AND GPL-3.0", "Apache-2.0 AND", "apache-2.0" }) |bad|
        try std.testing.expect(!isOwnDeclaration(bad));
}

test "error-path: checkOwnPackage, checkOwnFolder, readOwnFile, addProvenance" {
    const qsgate = @import("qsgate");
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "src");
    try tmp.dir.writeFile(io, .{ .sub_path = "quickpack.yaml", .data = "package:\n  name: demo\n  license: Apache-2.0\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "build.zig.zon", .data = ".{ .name = .demo, .paths = .{ \"src\", \"NOTICE\" } }\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "src/lib.zig", .data = "// " ++ MARKER_ASCII ++ " ISC\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "NOTICE", .data = "Copyright Example\nMIT License\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = PROVENANCE_FILE, .data = "local_path\tlicense\na.s\tISC\n" });
    const root = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer std.testing.allocator.free(root);
    var dir = try store.Dir.openPath(std.testing.allocator, root);
    defer dir.close();
    const runs = try qsgate.run(struct {
        fn body(a: Allocator, d: *const store.Dir) !void {
            var got = try checkOwnFolder(a, d, "demo");
            defer got.deinit();
            try std.testing.expectEqual(@as(usize, 4), got.problems.items.len);
            var tree = try checkPackageTree(a, d, null, .{ .package_name = "demo" });
            defer tree.deinit();
            var same = try checkOwnPackage(a, d, "demo", &tree);
            defer same.deinit();
            try std.testing.expectEqual(@as(usize, 4), same.problems.items.len);

            const text = (try readOwnFile(a, d, PROVENANCE_FILE, MANIFEST_MAX_BYTES)).?;
            defer a.free(text);
            var out: OwnReport = .{ .allocator = a };
            defer out.deinit();
            var has: [OWN_LICENSES.len]?[]const u8 = @splat(null);
            try addProvenance(&out, text, &has);
            try std.testing.expectEqual(@as(usize, 1), out.problems.items.len);
        }
    }.body, .{&dir});
    try std.testing.expect(runs >= 2);

    // A build.zig.zon that does not parse is an error: without it nobody knows what a fetch by Zig keeps.
    try tmp.dir.writeFile(io, .{ .sub_path = "build.zig.zon", .data = ".{ .name = " });
    try std.testing.expectError(error.InvalidAdapter, checkOwnFolder(std.testing.allocator, &dir, "demo"));
    try tmp.dir.deleteFile(io, "build.zig.zon");

    // A folder in the place of the file is an error, not "no file".
    try tmp.dir.deleteFile(io, PROVENANCE_FILE);
    try tmp.dir.createDirPath(io, PROVENANCE_FILE);
    try std.testing.expectError(error.UnreadableRootLicense, checkOwnFolder(std.testing.allocator, &dir, "demo"));
}

// ── Declared-License Reader (root-only, never blocks, fails on unreadable root) ──

pub const DeclaredFinding = struct {
    path: []u8,
    spdx: []u8,
    from_readme: bool = false,

    pub fn deinit(self: *DeclaredFinding, a: Allocator) void {
        a.free(self.path);
        a.free(self.spdx);
    }
};

pub const DeclaredLicense = struct {
    allocator: Allocator,
    primary: ?[]u8 = null,
    primary_from_readme: bool = false,
    findings: std.ArrayListUnmanaged(DeclaredFinding) = .empty,
    has_license_file: bool = false,
    has_notice_file: bool = false,

    pub fn deinit(self: *DeclaredLicense) void {
        if (self.primary) |p| self.allocator.free(p);
        for (self.findings.items) |*f| f.deinit(self.allocator);
        self.findings.deinit(self.allocator);
    }

    fn add(self: *DeclaredLicense, path: []const u8, spdx: []const u8) Allocator.Error!void {
        return self.addWithOrigin(path, spdx, false);
    }

    fn addWithOrigin(self: *DeclaredLicense, path: []const u8, spdx: []const u8, from_readme: bool) Allocator.Error!void {
        const p_dup = try self.allocator.dupe(u8, path);
        errdefer self.allocator.free(p_dup);
        const s_dup = try self.allocator.dupe(u8, spdx);
        errdefer self.allocator.free(s_dup);
        try self.findings.append(self.allocator, .{
            .path = p_dup,
            .spdx = s_dup,
            .from_readme = from_readme,
        });
    }
};

pub const DeclaredError = error{
    OutOfMemory,
    UnreadableRootLicense,
};

fn readRootRegularWhole(allocator: Allocator, dir_fd: fsopen.Fd, name: []const u8, max_bytes: usize) DeclaredError![]u8 {
    return fsopen.readAlloc(allocator, dir_fd, name, .{
        .source = .walk,
        .max_bytes = max_bytes,
    }) catch |err| switch (err) {
        fsopen.Error.OutOfMemory => error.OutOfMemory,
        else => error.UnreadableRootLicense,
    };
}

fn readRootRegularPrefix(allocator: Allocator, dir_fd: fsopen.Fd, name: []const u8, max_bytes: usize) DeclaredError![]u8 {
    var f = fsopen.openFile(allocator, dir_fd, name, .{
        .source = .walk,
        .max_bytes = std.math.maxInt(usize),
    }) catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        else => return error.UnreadableRootLicense,
    };
    defer f.close();

    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(allocator);
    var chunk: [4096]u8 = undefined;
    while (out.items.len < max_bytes) {
        const want = @min(chunk.len, max_bytes - out.items.len);
        const n = std.posix.read(f.fd, chunk[0..want]) catch return error.UnreadableRootLicense;
        if (n == 0) break;
        try out.appendSlice(allocator, chunk[0..n]);
    }
    return out.toOwnedSlice(allocator);
}

fn scanSpdxInSlice(allocator: Allocator, bytes: []const u8, out: *std.ArrayListUnmanaged([]u8)) DeclaredError!void {
    const SliceReader = struct {
        data: []const u8,
        offset: usize = 0,
        pub fn read(self: *@This(), dst: []u8) error{}!usize {
            if (self.offset >= self.data.len) return 0;
            const n = @min(dst.len, self.data.len - self.offset);
            @memcpy(dst[0..n], self.data[self.offset .. self.offset + n]);
            self.offset += n;
            return n;
        }
    };
    const buf = try allocator.alloc(u8, 64 * 1024 + STREAM_TAIL_RESERVE);
    defer allocator.free(buf);
    var r: SliceReader = .{ .data = bytes };
    scanStream(allocator, &r, buf, null, null, 0, out) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.UnreadableRootLicense,
    };
}

/// Reads ONLY root-level license declarations (`quickpack.yaml`, `.quickpack-adapted.yaml`,
/// root `LICENSE*`/`COPYING*`/`NOTICE*` fingerprinted whole, and root `Cargo.toml` /
/// `package.json` / `pyproject.toml`). An unreadable or symlinked root license/manifest file
/// returns `error.UnreadableRootLicense` (never "none"). Never blocks on policy.
pub fn declaredLicense(allocator: Allocator, dir: *const store.Dir) DeclaredError!DeclaredLicense {
    var out: DeclaredLicense = .{ .allocator = allocator };
    errdefer out.deinit();

    var names: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (names.items) |n| allocator.free(n);
        names.deinit(allocator);
    }

    {
        var it = fsopen.iterate(allocator, dir.fd) catch |err| switch (err) {
            fsopen.Error.OutOfMemory => return error.OutOfMemory,
            else => return error.UnreadableRootLicense,
        };
        defer it.deinit();
        while (true) {
            const ent_opt = it.next() catch |err| switch (err) {
                fsopen.Error.OutOfMemory => return error.OutOfMemory,
                else => return error.UnreadableRootLicense,
            };
            const ent = ent_opt orelse break;
            const name_copy = try allocator.dupe(u8, ent.name);
            errdefer allocator.free(name_copy);
            try names.append(allocator, name_copy);
        }
    }
    std.mem.sort([]u8, names.items, {}, struct {
        fn lessThan(_: void, x: []u8, y: []u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.lessThan);

    var scratch_rep = LicenseReport.init(allocator);
    defer scratch_rep.deinit();

    // 1. Root quickpack.yaml / .quickpack-adapted.yaml first (highest label precedence).
    for ([_][]const u8{ "quickpack.yaml", ".quickpack-adapted.yaml" }) |mname| {
        const present = for (names.items) |n| {
            if (std.mem.eql(u8, n, mname)) break true;
        } else false;
        if (!present) continue;
        const txt = try readRootRegularWhole(allocator, dir.fd, mname, MANIFEST_MAX_BYTES);
        defer allocator.free(txt);
        const disp = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir.path, mname });
        defer allocator.free(disp);
        const prev_len = scratch_rep.findings.items.len;
        const res = try collectQuickpackManifestLicense(allocator, &scratch_rep, "", false, disp, txt, false);
        if (res == .refused) return error.UnreadableRootLicense;
        for (scratch_rep.findings.items[prev_len..]) |f| {
            try out.add(f.path, f.spdx);
        }
    }

    // 2. Root LICENSE* / COPYING* / NOTICE* / Cargo.toml / pyproject.toml / package.json.
    var root_has_mit = false;
    var root_has_apache = false;
    var root_has_named_mit = false;
    var root_has_named_apache = false;

    for (names.items) |name| {
        if (isQuickpackManifestName(name)) continue;
        const disp = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir.path, name });
        defer allocator.free(disp);

        if (isNoticeFileName(name)) {
            out.has_notice_file = true;
            const txt = try readRootRegularWhole(allocator, dir.fd, name, LICENSE_FILE_MAX_BYTES);
            defer allocator.free(txt);
            var spdx_list: std.ArrayListUnmanaged([]u8) = .empty;
            defer {
                for (spdx_list.items) |s| allocator.free(s);
                spdx_list.deinit(allocator);
            }
            try scanSpdxInSlice(allocator, txt, &spdx_list);
            for (spdx_list.items) |s| try out.add(disp, s);
            var fps = try fingerprintAllLicenseTexts(allocator, txt);
            defer fps.deinit(allocator);
            for (fps.items) |fp| try out.add(disp, fp);
        } else if (isLicenseFileName(name)) {
            out.has_license_file = true;
            const txt = try readRootRegularWhole(allocator, dir.fd, name, LICENSE_FILE_MAX_BYTES);
            defer allocator.free(txt);
            var spdx_list: std.ArrayListUnmanaged([]u8) = .empty;
            defer {
                for (spdx_list.items) |s| allocator.free(s);
                spdx_list.deinit(allocator);
            }
            try scanSpdxInSlice(allocator, txt, &spdx_list);
            for (spdx_list.items) |s| try out.add(disp, s);
            var fps = try fingerprintAllLicenseTexts(allocator, txt);
            defer fps.deinit(allocator);
            if (fps.items.len == 0 and spdx_list.items.len == 0) {
                try out.add(disp, "UNKNOWN");
            } else {
                for (fps.items) |fp| {
                    try out.add(disp, fp);
                }
                if (fps.items.len > 0) {
                    const primary_fp = fps.items[0];
                    if (std.ascii.eqlIgnoreCase(primary_fp, "MIT")) {
                        root_has_mit = true;
                        if (std.ascii.eqlIgnoreCase(name, "LICENSE-MIT")) root_has_named_mit = true;
                    }
                    if (std.ascii.eqlIgnoreCase(primary_fp, "Apache-2.0")) {
                        root_has_apache = true;
                        if (std.ascii.eqlIgnoreCase(name, "LICENSE-APACHE") or
                            std.ascii.eqlIgnoreCase(name, "LICENSE-APACHE-2.0"))
                        {
                            root_has_named_apache = true;
                        }
                    }
                }
            }
        } else if (std.mem.eql(u8, name, "Cargo.toml")) {
            const txt = try readRootRegularWhole(allocator, dir.fd, name, MANIFEST_MAX_BYTES);
            defer allocator.free(txt);
            const prev_len = scratch_rep.findings.items.len;
            const res = try collectCargoTomlLicense(allocator, &scratch_rep, dir.fd, dir.path, disp, txt, false);
            if (res == .refused) return error.UnreadableRootLicense;
            for (scratch_rep.findings.items[prev_len..]) |f| try out.add(f.path, f.spdx);
        } else if (std.mem.eql(u8, name, "pyproject.toml")) {
            const txt = try readRootRegularWhole(allocator, dir.fd, name, MANIFEST_MAX_BYTES);
            defer allocator.free(txt);
            const prev_len = scratch_rep.findings.items.len;
            const res = try collectPyprojectTomlLicense(allocator, &scratch_rep, dir.fd, dir.path, disp, txt, false);
            if (res == .refused) return error.UnreadableRootLicense;
            for (scratch_rep.findings.items[prev_len..]) |f| try out.add(f.path, f.spdx);
        } else if (std.mem.eql(u8, name, "package.json")) {
            const txt = try readRootRegularWhole(allocator, dir.fd, name, MANIFEST_MAX_BYTES);
            defer allocator.free(txt);
            const prev_len = scratch_rep.findings.items.len;
            const res = try collectPackageJsonLicense(allocator, &scratch_rep, disp, txt, false);
            if (res == .refused) return error.UnreadableRootLicense;
            for (scratch_rep.findings.items[prev_len..]) |f| try out.add(f.path, f.spdx);
        } else if (isReadmeMarkdownName(name)) {
            const txt = try readRootRegularPrefix(allocator, dir.fd, name, README_FRONTMATTER_MAX_BYTES);
            defer allocator.free(txt);
            if (parseHfReadmeFrontmatterLicense(txt)) |hf_lic| {
                try out.addWithOrigin(disp, hf_lic, true);
            }
        }
    }

    if (selectPrimaryLicense(
        DeclaredFinding,
        out.findings.items,
        root_has_mit,
        root_has_apache,
        root_has_named_mit,
        root_has_named_apache,
    )) |sel| {
        out.primary = try allocator.dupe(u8, sel.spdx);
        out.primary_from_readme = sel.from_readme;
    }

    return out;
}

/// Opens a caller-named directory and runs `declaredLicense` on it (for `adapter.zig`).
pub fn declaredLicenseAt(allocator: Allocator, pkg_dir: []const u8) !DeclaredLicense {
    const clean = std.mem.trimEnd(u8, pkg_dir, "/");
    if (clean.len == 0) return .{ .allocator = allocator };
    var dir = try store.Dir.openPath(allocator, clean);
    defer dir.close();
    return declaredLicense(allocator, &dir);
}

// ── Monorepo Attribution Preservation ────────────────────────────────────────

pub const NOTICES_FILE: [:0]const u8 = "THIRD_PARTY_NOTICES.md";
pub const CITATIONS_FILE: [:0]const u8 = "CITATIONS.md";

/// Returns true for root-level source citation metadata files (`CITATION`, `CITATION.cff`,
/// `CITATION.bib`, `CITATION.md`, `CITATION.txt`). Explicitly excludes `CITATIONS.md` (the
/// rollup file generated by `qpk`) and plural `CITATIONS*` names so a dependency's generated
/// rollup is never re-ingested as an input or copied by `preserveMonorepoAttribution`.
pub fn isCitationFileName(name: []const u8) bool {
    const candidates = [_][]const u8{
        "CITATION",
        "CITATION.cff",
        "CITATION.bib",
        "CITATION.md",
        "CITATION.txt",
    };
    for (candidates) |c| {
        if (std.ascii.eqlIgnoreCase(name, c)) return true;
    }
    return false;
}

/// Preserves root-level `LICENSE*` / `COPYING*` / `UNLICENSE*`, `NOTICE*`, and `CITATION*`
/// files from a monorepo staging root into an extracted subdir install directory when the
/// subdir doesn't ship its own copies.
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
    var dst_has_citation = false;
    {
        var dit = try dst_dir.iterate();
        defer dit.deinit();
        while (try dit.next()) |ent| {
            const name = ent.name;
            if (isLicenseFileName(name)) dst_has_license = true;
            if (isNoticeFileName(name)) dst_has_notice = true;
            if (isCitationFileName(name)) dst_has_citation = true;
        }
    }

    if (dst_has_license and dst_has_notice and dst_has_citation) return;

    var root_it = try src_dir.iterate();
    defer root_it.deinit();

    while (try root_it.next()) |ent| {
        const name = ent.name;
        const want = (!dst_has_license and isLicenseFileName(name)) or
            (!dst_has_notice and isNoticeFileName(name)) or
            (!dst_has_citation and isCitationFileName(name));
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
    citation: ?[]const u8 = null,
    bibtex: ?[]const u8 = null,
};

/// The address of the package, as it goes into a file that others read.
fn sourceOf(e: NoticeEntryInput) address.WithoutLogins {
    return .{ .text = e.resolved };
}

fn collectMatchingFilesSorted(
    allocator: Allocator,
    dir: *const store.Dir,
    want_notice: bool,
) !std.ArrayListUnmanaged([]u8) {
    var names: std.ArrayListUnmanaged([]u8) = .empty;
    errdefer {
        for (names.items) |n| allocator.free(n);
        names.deinit(allocator);
    }

    var it = try dir.iterate();
    defer it.deinit();

    while (try it.next()) |ent| {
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
pub fn generateNoticesEmpty(allocator: Allocator, project_name: []const u8, project_version: ?[]const u8) ![]u8 {
    if (project_version) |ver| {
        return std.fmt.allocPrint(
            allocator,
            "# Third-Party Software Notices\n\nGenerated automatically by `quickpack` (`qpk`) for **{s}@{s}**.\n\n_No third-party dependencies locked._\n",
            .{ project_name, ver },
        );
    }
    return std.fmt.allocPrint(
        allocator,
        "# Third-Party Software Notices\n\nGenerated automatically by `quickpack` (`qpk`) for **{s}**.\n\n_No third-party dependencies locked._\n",
        .{project_name},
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

/// The largest file of a dependency that is copied into `THIRD_PARTY_NOTICES.md` or `CITATIONS.md`.
const ATTRIBUTION_TEXT_MAX_BYTES: usize = 128 * 1024;

/// The limit for `THIRD_PARTY_NOTICES.md` and `CITATIONS.md`, for those who make them and those who read them.
pub const ATTRIBUTION_FILE_MAX_BYTES: usize = 64 * 1024 * 1024;

/// Finds the package with the most text in a generated file, to name it if the file is too large.
const LargestShare = struct {
    package: []const u8 = "",
    bytes: usize = 0,

    fn add(self: *LargestShare, package: []const u8, bytes: usize) void {
        if (bytes > self.bytes) self.* = .{ .package = package, .bytes = bytes };
    }

    fn checkTotal(self: *const LargestShare, file: []const u8, total: usize) error{FileTooBig}!void {
        if (total <= ATTRIBUTION_FILE_MAX_BYTES) return;
        std.debug.print(
            "qpk: {s} would be larger than {d} MiB, and qpk could not read it again. The largest part is from '{s}' ({d} KiB)\n",
            .{ file, ATTRIBUTION_FILE_MAX_BYTES / (1024 * 1024), self.package, self.bytes / 1024 },
        );
        return error.FileTooBig;
    }
};

test "a generated attribution file over the limit is refused (#2362)" {
    var largest: LargestShare = .{};
    for ([_]struct { []const u8, usize }{ .{ "one", 10 }, .{ "two", 30 }, .{ "three", 20 } }) |part| largest.add(part[0], part[1]);
    try std.testing.expectEqualStrings("two", largest.package);
    try largest.checkTotal(NOTICES_FILE, ATTRIBUTION_FILE_MAX_BYTES);
    try std.testing.expectError(error.FileTooBig, largest.checkTotal(NOTICES_FILE, ATTRIBUTION_FILE_MAX_BYTES + 1));
}

/// Reads a licence, notice or citation file of `package`, and names both if the file is too large.
fn readAttributionText(dir: *const store.Dir, package: []const u8, fname: []const u8, max_bytes: usize) store.ReadError![]u8 {
    return dir.readRegular(fname, max_bytes) catch |err| {
        if (err == error.FileTooBig) std.debug.print(
            "qpk: '{s}' of '{s}' is larger than {d} KiB, so qpk cannot copy its text. Use another version of '{s}', or ask its author for a shorter file\n",
            .{ fname, package, max_bytes / 1024, package },
        );
        return err;
    };
}

/// Deterministically generates `THIRD_PARTY_NOTICES.md` covering every direct and transitive
/// package in `quickpack.lock` (sorted by name, preserving copyright lines and full `NOTICE` /
/// `LICENSE` file texts). Uses `declaredLicense` for each package's license column so `qpk notices`
/// and `qpk publish` emit byte-identical bytes.
pub fn generateNotices(
    allocator: Allocator,
    io: std.Io,
    st: *const store.Store,
    project_name: []const u8,
    project_version: ?[]const u8,
    entries: []const NoticeEntryInput,
) ![]u8 {
    _ = io;
    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;

    try w.writeAll("# Third-Party Software Notices\n\n");
    if (project_version) |ver| {
        try w.print("Generated automatically by `quickpack` (`qpk`) for **{s}@{s}**.\n\n", .{
            project_name,
            ver,
        });
    } else {
        try w.print("Generated automatically by `quickpack` (`qpk`) for **{s}**.\n\n", .{
            project_name,
        });
    }

    if (entries.len == 0) {
        try w.writeAll("_No third-party dependencies locked._\n");
        return aw.toOwnedSlice();
    }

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
            var decl = try declaredLicense(allocator, &d);
            defer decl.deinit();
            if (decl.primary) |pl| {
                live_lic_owned = if (decl.primary_from_readme)
                    try std.fmt.allocPrint(allocator, "{s} (from README.md)", .{pl})
                else
                    try allocator.dupe(u8, pl);
                break :blk_l live_lic_owned.?;
            }
            break :blk_l "UNKNOWN";
        };
        const ver = e.version orelse "-";
        const scope = if (e.transitive) "transitive" else "direct";
        const display_hex = if (manifest.parseTreeDigest(e.sha256)) |td| td.hex else |_| e.sha256;
        const short_sha = display_hex[0..@min(display_hex.len, 16)];
        try w.print("| `{s}` | `{s}` | `{s}` | {s} | `{f}` | `{s}` |\n", .{
            e.name, ver, spdx, scope, sourceOf(e), short_sha,
        });
    }

    try w.writeAll("\n---\n");

    var largest: LargestShare = .{};
    for (order) |idx| {
        const e = entries[idx];
        const start = aw.written().len;
        defer largest.add(e.name, aw.written().len - start);
        var d = try openNoticeDir(st, e);
        defer d.close();
        var live_lic_owned: ?[]u8 = null;
        defer if (live_lic_owned) |s| allocator.free(s);
        const spdx = e.license orelse blk_l: {
            var decl = try declaredLicense(allocator, &d);
            defer decl.deinit();
            if (decl.primary) |pl| {
                live_lic_owned = if (decl.primary_from_readme)
                    try std.fmt.allocPrint(allocator, "{s} (from README.md)", .{pl})
                else
                    try allocator.dupe(u8, pl);
                break :blk_l live_lic_owned.?;
            }
            break :blk_l "UNKNOWN";
        };

        try w.print("\n## {s}\n\n", .{e.name});
        try w.print("- Kind: `{s}` ({s})\n", .{ e.kind, if (e.transitive) "transitive" else "direct" });
        if (e.version) |v| try w.print("- Version: `{s}`\n", .{v});
        try w.print("- SPDX License: `{s}`\n", .{spdx});
        try w.print("- Source: `{f}`\n", .{sourceOf(e)});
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
            const txt = try readAttributionText(&d, e.name, fname, LICENSE_FILE_MAX_BYTES);
            defer allocator.free(txt);
            try collectCopyrightLines(allocator, txt, &attribution_seen, &attribution_lines);
        }
        for (notice_files.items) |fname| {
            const txt = try readAttributionText(&d, e.name, fname, LICENSE_FILE_MAX_BYTES);
            defer allocator.free(txt);
            try collectCopyrightLines(allocator, txt, &attribution_seen, &attribution_lines);
        }
        if (attribution_lines.items.len > 0) {
            try w.writeAll("- Attribution:\n");
            for (attribution_lines.items) |line| {
                try w.print("  - {s}\n", .{line});
            }
        }

        for (notice_files.items) |fname| {
            const txt = try readAttributionText(&d, e.name, fname, ATTRIBUTION_TEXT_MAX_BYTES);
            defer allocator.free(txt);
            const trimmed = std.mem.trim(u8, txt, "\r\n");
            try w.print("\n### {s}\n\n```text\n{s}\n```\n", .{ fname, trimmed });
        }

        for (license_files.items) |fname| {
            const txt = try readAttributionText(&d, e.name, fname, ATTRIBUTION_TEXT_MAX_BYTES);
            defer allocator.free(txt);
            const trimmed = std.mem.trim(u8, txt, "\r\n");
            try w.print("\n### {s}\n\n```text\n{s}\n```\n", .{ fname, trimmed });
        }
    }

    try largest.checkTotal(NOTICES_FILE, aw.written().len);
    return aw.toOwnedSlice();
}

// ── Automated Citations (`CITATIONS.md`) ─────────────────────────────────────

/// Citations text for a lock with no entries (no package folder to open).
pub fn generateCitationsEmpty(allocator: Allocator, project_name: []const u8, project_version: ?[]const u8) ![]u8 {
    if (project_version) |ver| {
        return std.fmt.allocPrint(
            allocator,
            "# Citations\n\nGenerated automatically by `quickpack` (`qpk`) for **{s}@{s}**.\n\n_No third-party dependencies locked._\n",
            .{ project_name, ver },
        );
    }
    return std.fmt.allocPrint(
        allocator,
        "# Citations\n\nGenerated automatically by `quickpack` (`qpk`) for **{s}**.\n\n_No third-party dependencies locked._\n",
        .{project_name},
    );
}

fn looksLikeBibtexEntry(block: []const u8) bool {
    const s = std.mem.trim(u8, block, " \t\r\n");
    if (s.len < 6 or s[0] != '@') return false;
    var end: usize = 1;
    while (end < s.len and std.ascii.isAlphabetic(s[end])) : (end += 1) {}
    if (end == 1 or end >= s.len) return false;
    const after = std.mem.trimStart(u8, s[end..], " \t");
    if (after.len == 0 or (after[0] != '{' and after[0] != '(')) return false;
    const entry_type = s[1..end];
    const known_types = [_][]const u8{
        "article",       "book",      "booklet",     "conference",
        "dataset",       "inbook",    "incollection", "inproceedings",
        "manual",        "mastersthesis", "misc",    "phdthesis",
        "proceedings",   "software",  "techreport",  "unpublished",
    };
    for (known_types) |kt| {
        if (std.ascii.eqlIgnoreCase(entry_type, kt)) return true;
    }
    return false;
}

/// Deterministically extracts deduplicated fenced BibTeX code blocks from a Markdown document
/// (such as a HuggingFace model card `README.md`). Recognizes `bibtex` / `bib` info strings
/// as well as unlabeled fenced blocks whose content starts with a standard BibTeX entry.
pub fn extractBibtexBlocks(
    allocator: Allocator,
    text: []const u8,
    out: *std.ArrayListUnmanaged([]u8),
) Allocator.Error!void {
    var in_fence = false;
    var fence_char: u8 = 0;
    var fence_len: usize = 0;
    var fence_is_bib = false;
    var block_buf: std.ArrayListUnmanaged(u8) = .empty;
    defer block_buf.deinit(allocator);

    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        // Count up to 3 leading spaces per CommonMark fenced code block rules.
        var indent: usize = 0;
        while (indent < line.len and indent < 3 and line[indent] == ' ') : (indent += 1) {}
        const rest = line[indent..];

        if (!in_fence) {
            if (rest.len >= 3 and (rest[0] == '`' or rest[0] == '~')) {
                const fc = rest[0];
                var flen: usize = 0;
                while (flen < rest.len and rest[flen] == fc) : (flen += 1) {}
                if (flen < 3) continue;
                const info = std.mem.trim(u8, rest[flen..], " \t");
                // Backtick info strings cannot contain backticks in CommonMark.
                if (fc == '`' and std.mem.indexOfScalar(u8, info, '`') != null) continue;
                in_fence = true;
                fence_char = fc;
                fence_len = flen;
                var info_it = std.mem.tokenizeAny(u8, info, " \t,");
                const lang = info_it.next() orelse "";
                fence_is_bib = std.ascii.eqlIgnoreCase(lang, "bibtex") or std.ascii.eqlIgnoreCase(lang, "bib");
                block_buf.clearRetainingCapacity();
            }
            continue;
        }

        // Check for closing fence: same char, length >= fence_len, only trailing spaces/tabs.
        if (rest.len >= fence_len and rest[0] == fence_char) {
            var clen: usize = 0;
            while (clen < rest.len and rest[clen] == fence_char) : (clen += 1) {}
            const trailing = std.mem.trim(u8, rest[clen..], " \t");
            if (clen >= fence_len and trailing.len == 0) {
                const trimmed = std.mem.trim(u8, block_buf.items, " \t\r\n");
                if (trimmed.len > 0 and (fence_is_bib or looksLikeBibtexEntry(trimmed))) {
                    var dup_found = false;
                    for (out.items) |prev| {
                        if (std.mem.eql(u8, prev, trimmed)) {
                            dup_found = true;
                            break;
                        }
                    }
                    if (!dup_found) {
                        const owned = try allocator.dupe(u8, trimmed);
                        errdefer allocator.free(owned);
                        try out.append(allocator, owned);
                    }
                }
                in_fence = false;
                block_buf.clearRetainingCapacity();
                continue;
            }
        }

        if (block_buf.items.len > 0) try block_buf.append(allocator, '\n');
        try block_buf.appendSlice(allocator, line);
    }
}

fn writeSafeFencedBlock(w: *std.Io.Writer, lang: []const u8, body: []const u8) !void {
    var max_run: usize = 0;
    var cur_run: usize = 0;
    for (body) |ch| {
        if (ch == '`') {
            cur_run += 1;
            if (cur_run > max_run) max_run = cur_run;
        } else {
            cur_run = 0;
        }
    }
    const fence_len = @max(@as(usize, 3), max_run + 1);
    for (0..fence_len) |_| try w.writeByte('`');
    try w.writeAll(lang);
    try w.writeByte('\n');
    try w.writeAll(body);
    try w.writeByte('\n');
    for (0..fence_len) |_| try w.writeByte('`');
    try w.writeByte('\n');
}

fn citationFenceLang(fname: []const u8) []const u8 {
    if (std.ascii.endsWithIgnoreCase(fname, ".cff")) return "yaml";
    if (std.ascii.endsWithIgnoreCase(fname, ".bib")) return "bibtex";
    return "text";
}

const ManifestCitationMeta = struct {
    citation: ?[]u8 = null,
    bibtex: ?[]u8 = null,

    fn deinit(self: *ManifestCitationMeta, a: Allocator) void {
        if (self.citation) |s| a.free(s);
        if (self.bibtex) |s| a.free(s);
    }
};

fn readPackageManifestCitations(allocator: Allocator, dir: *const store.Dir) !ManifestCitationMeta {
    var out: ManifestCitationMeta = .{};
    errdefer out.deinit(allocator);

    const bytes = (try fsopen.readOptional(allocator, dir.fd, "quickpack.yaml", .{
        .source = .project,
        .max_bytes = MANIFEST_MAX_BYTES,
    })) orelse return out;
    defer allocator.free(bytes);

    var doc = try qsyaml.parse(allocator, bytes, .{ .max_bytes = MANIFEST_MAX_BYTES });
    defer doc.deinit();

    const root_map = try doc.asMap(null);
    const pkg_map = (try root_map.getOptionalMap("package", null)) orelse return out;
    if (try pkg_map.getOptionalString("citation", null)) |c| {
        const trimmed = std.mem.trim(u8, c, " \t\r\n");
        if (trimmed.len > 0) out.citation = try allocator.dupe(u8, trimmed);
    }
    if (try pkg_map.getOptionalString("bibtex", null)) |b| {
        const trimmed = std.mem.trim(u8, b, " \t\r\n");
        if (trimmed.len > 0) out.bibtex = try allocator.dupe(u8, trimmed);
    }
    return out;
}

const NamedText = struct {
    name: []u8,
    text: []u8,

    fn deinit(self: *NamedText, a: Allocator) void {
        a.free(self.name);
        a.free(self.text);
    }
};

const PackageCitationBundle = struct {
    manifest_citations: std.ArrayListUnmanaged([]u8) = .empty,
    manifest_bibtex: std.ArrayListUnmanaged([]u8) = .empty,
    citation_files: std.ArrayListUnmanaged(NamedText) = .empty,
    readme_bibtex: std.ArrayListUnmanaged(NamedText) = .empty,
    summary_source: []u8 = &.{},

    fn deinit(self: *PackageCitationBundle, a: Allocator) void {
        for (self.manifest_citations.items) |s| a.free(s);
        self.manifest_citations.deinit(a);
        for (self.manifest_bibtex.items) |s| a.free(s);
        self.manifest_bibtex.deinit(a);
        for (self.citation_files.items) |*nt| nt.deinit(a);
        self.citation_files.deinit(a);
        for (self.readme_bibtex.items) |*nt| nt.deinit(a);
        self.readme_bibtex.deinit(a);
        if (self.summary_source.len > 0) a.free(self.summary_source);
    }

    fn hasExplicitCitation(self: *const PackageCitationBundle) bool {
        return self.manifest_citations.items.len > 0 or
            self.manifest_bibtex.items.len > 0 or
            self.citation_files.items.len > 0 or
            self.readme_bibtex.items.len > 0;
    }
};

fn appendUniqueTrimmed(
    allocator: Allocator,
    list: *std.ArrayListUnmanaged([]u8),
    raw: ?[]const u8,
) Allocator.Error!void {
    const val = raw orelse return;
    const trimmed = std.mem.trim(u8, val, " \t\r\n");
    if (trimmed.len == 0) return;
    for (list.items) |prev| {
        if (std.mem.eql(u8, prev, trimmed)) return;
    }
    const owned = try allocator.dupe(u8, trimmed);
    errdefer allocator.free(owned);
    try list.append(allocator, owned);
}

fn collectPackageCitations(
    allocator: Allocator,
    dir: *const store.Dir,
    e: NoticeEntryInput,
) !PackageCitationBundle {
    var bundle: PackageCitationBundle = .{};
    errdefer bundle.deinit(allocator);

    try appendUniqueTrimmed(allocator, &bundle.manifest_citations, e.citation);
    try appendUniqueTrimmed(allocator, &bundle.manifest_bibtex, e.bibtex);

    var pkg_meta = try readPackageManifestCitations(allocator, dir);
    defer pkg_meta.deinit(allocator);
    try appendUniqueTrimmed(allocator, &bundle.manifest_citations, pkg_meta.citation);
    try appendUniqueTrimmed(allocator, &bundle.manifest_bibtex, pkg_meta.bibtex);

    var cite_names: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (cite_names.items) |n| allocator.free(n);
        cite_names.deinit(allocator);
    }
    var readme_names: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (readme_names.items) |n| allocator.free(n);
        readme_names.deinit(allocator);
    }
    {
        var it = try dir.iterate();
        defer it.deinit();
        while (try it.next()) |ent| {
            if (isCitationFileName(ent.name)) {
                const dup = try allocator.dupe(u8, ent.name);
                errdefer allocator.free(dup);
                try cite_names.append(allocator, dup);
            } else if (isReadmeMarkdownName(ent.name)) {
                const dup = try allocator.dupe(u8, ent.name);
                errdefer allocator.free(dup);
                try readme_names.append(allocator, dup);
            }
        }
    }
    const strLess = struct {
        fn lessThan(_: void, a: []u8, b: []u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lessThan;
    std.mem.sort([]u8, cite_names.items, {}, strLess);
    std.mem.sort([]u8, readme_names.items, {}, strLess);

    for (cite_names.items) |fname| {
        const txt = try readAttributionText(dir, e.name, fname, ATTRIBUTION_TEXT_MAX_BYTES);
        defer allocator.free(txt);
        const trimmed = std.mem.trim(u8, txt, "\r\n");
        if (trimmed.len == 0) continue;
        const name_dup = try allocator.dupe(u8, fname);
        errdefer allocator.free(name_dup);
        const text_dup = try allocator.dupe(u8, trimmed);
        errdefer allocator.free(text_dup);
        try bundle.citation_files.append(allocator, .{ .name = name_dup, .text = text_dup });
    }

    var readme_sources_with_bib: std.ArrayListUnmanaged([]const u8) = .empty;
    defer readme_sources_with_bib.deinit(allocator);

    for (readme_names.items) |rname| {
        const txt = try readRootRegularPrefix(allocator, dir.fd, rname, ATTRIBUTION_TEXT_MAX_BYTES + 1);
        defer allocator.free(txt);
        const scan_slice = if (txt.len > ATTRIBUTION_TEXT_MAX_BYTES) blk: {
            std.debug.print(
                "qpk citations: note: '{s}' in '{s}' exceeds {d} KiB; scanning first {d} KiB for BibTeX blocks\n",
                .{ rname, e.name, ATTRIBUTION_TEXT_MAX_BYTES / 1024, ATTRIBUTION_TEXT_MAX_BYTES / 1024 },
            );
            break :blk txt[0..ATTRIBUTION_TEXT_MAX_BYTES];
        } else txt;
        var blocks: std.ArrayListUnmanaged([]u8) = .empty;
        defer {
            for (blocks.items) |b| allocator.free(b);
            blocks.deinit(allocator);
        }
        try extractBibtexBlocks(allocator, scan_slice, &blocks);
        if (blocks.items.len > 0) {
            try readme_sources_with_bib.append(allocator, rname);
            for (blocks.items) |blk_txt| {
                var dup_found = false;
                for (bundle.readme_bibtex.items) |prev| {
                    if (std.mem.eql(u8, prev.text, blk_txt)) {
                        dup_found = true;
                        break;
                    }
                }
                if (dup_found) continue;
                const name_dup = try allocator.dupe(u8, rname);
                errdefer allocator.free(name_dup);
                const text_dup = try allocator.dupe(u8, blk_txt);
                errdefer allocator.free(text_dup);
                try bundle.readme_bibtex.append(allocator, .{ .name = name_dup, .text = text_dup });
            }
        }
    }

    var labels: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (labels.items) |l| allocator.free(l);
        labels.deinit(allocator);
    }
    for (bundle.citation_files.items) |cf| {
        const dup = try allocator.dupe(u8, cf.name);
        errdefer allocator.free(dup);
        try labels.append(allocator, dup);
    }
    if (bundle.manifest_citations.items.len > 0 or bundle.manifest_bibtex.items.len > 0) {
        const dup = try allocator.dupe(u8, "quickpack.yaml");
        errdefer allocator.free(dup);
        try labels.append(allocator, dup);
    }
    for (readme_sources_with_bib.items) |rn| {
        const dup = try std.fmt.allocPrint(allocator, "{s} (BibTeX)", .{rn});
        errdefer allocator.free(dup);
        try labels.append(allocator, dup);
    }
    if (labels.items.len == 0) {
        bundle.summary_source = try allocator.dupe(u8, "fallback");
    } else {
        bundle.summary_source = try std.mem.join(allocator, ", ", labels.items);
    }

    return bundle;
}

fn writeBibtexKey(w: *std.Io.Writer, name: []const u8) !void {
    var wrote_any = false;
    for (name) |ch| {
        if (std.ascii.isAlphanumeric(ch) or ch == '_' or ch == '-') {
            try w.writeByte(std.ascii.toLower(ch));
            wrote_any = true;
        } else {
            try w.writeByte('_');
            wrote_any = true;
        }
    }
    if (!wrote_any) try w.writeAll("package");
}

/// Deterministically generates `CITATIONS.md` covering every direct and transitive package in
/// `quickpack.lock` (sorted by name, collecting `CITATION.cff`/`CITATION.bib`/`CITATION*`,
/// `quickpack.yaml` citation/bibtex metadata, HuggingFace `README.md` BibTeX blocks, and a
/// deterministic BibTeX reference fallback when no explicit citation is present).
pub fn generateCitations(
    allocator: Allocator,
    io: std.Io,
    st: *const store.Store,
    project_name: []const u8,
    project_version: ?[]const u8,
    entries: []const NoticeEntryInput,
) ![]u8 {
    _ = io;
    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;

    try w.writeAll("# Citations\n\n");
    if (project_version) |ver| {
        try w.print("Generated automatically by `quickpack` (`qpk`) for **{s}@{s}**.\n\n", .{
            project_name,
            ver,
        });
    } else {
        try w.print("Generated automatically by `quickpack` (`qpk`) for **{s}**.\n\n", .{
            project_name,
        });
    }

    if (entries.len == 0) {
        try w.writeAll("_No third-party dependencies locked._\n");
        return aw.toOwnedSlice();
    }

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
                std.debug.print("qpk citations: package folder for '{s}' is not accessible (symlink or wrong type) ({s})\n", .{ e.name, issue.path });
                return error.PathEscape;
            },
            .unreadable => |issue| {
                std.debug.print("qpk citations: package folder for '{s}' {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                return error.IoFailed;
            },
        }
    }
    if (missing.items.len > 0) {
        std.debug.print("qpk citations: packages not installed:", .{});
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

    const bundles = try allocator.alloc(PackageCitationBundle, order.len);
    var bundles_init: usize = 0;
    defer {
        for (bundles[0..bundles_init]) |*b| b.deinit(allocator);
        allocator.free(bundles);
    }
    for (order, 0..) |idx, pos| {
        const e = entries[idx];
        var d = try openNoticeDir(st, e);
        defer d.close();
        bundles[pos] = try collectPackageCitations(allocator, &d, e);
        bundles_init = pos + 1;
    }

    try w.writeAll("## Summary\n\n");
    try w.writeAll("| Package | Version | Kind | Scope | Source | Citation Source |\n");
    try w.writeAll("| --- | --- | --- | --- | --- | --- |\n");

    for (order, 0..) |idx, pos| {
        const e = entries[idx];
        const ver = e.version orelse "-";
        const scope = if (e.transitive) "transitive" else "direct";
        try w.print("| `{s}` | `{s}` | `{s}` | {s} | `{f}` | `{s}` |\n", .{
            e.name, ver, e.kind, scope, sourceOf(e), bundles[pos].summary_source,
        });
    }

    try w.writeAll("\n---\n");

    var largest: LargestShare = .{};
    for (order, 0..) |idx, pos| {
        const e = entries[idx];
        const b = &bundles[pos];
        const start = aw.written().len;
        defer largest.add(e.name, aw.written().len - start);

        try w.print("\n## {s}\n\n", .{e.name});
        try w.print("- Kind: `{s}` ({s})\n", .{ e.kind, if (e.transitive) "transitive" else "direct" });
        if (e.version) |v| try w.print("- Version: `{s}`\n", .{v});
        try w.print("- Source: `{f}`\n", .{sourceOf(e)});
        if (e.subdir) |sd| try w.print("- Subdir: `{s}`\n", .{sd});
        if (e.commit) |cm| try w.print("- Commit: `{s}`\n", .{cm});
        try w.print("- Content SHA-256: `{s}`\n", .{e.sha256});

        for (b.manifest_citations.items) |mc| {
            try w.writeAll("\n### Citation (`quickpack.yaml`)\n\n");
            try writeSafeFencedBlock(w, "text", mc);
        }
        for (b.manifest_bibtex.items) |mb| {
            try w.writeAll("\n### BibTeX (`quickpack.yaml`)\n\n");
            try writeSafeFencedBlock(w, "bibtex", mb);
        }
        for (b.citation_files.items) |cf| {
            try w.print("\n### {s}\n\n", .{cf.name});
            try writeSafeFencedBlock(w, citationFenceLang(cf.name), cf.text);
        }
        for (b.readme_bibtex.items) |rb| {
            try w.print("\n### BibTeX (`{s}`)\n\n", .{rb.name});
            try writeSafeFencedBlock(w, "bibtex", rb.text);
        }

        if (!b.hasExplicitCitation()) {
            const display_hex = if (std.mem.startsWith(u8, e.sha256, manifest.TREE_DIGEST_PREFIX))
                e.sha256[manifest.TREE_DIGEST_PREFIX.len..]
            else
                e.sha256;
            const short_sha = display_hex[0..@min(display_hex.len, 16)];
            try w.writeAll("\n### Reference (auto-generated)\n\n```bibtex\n@software{");
            try writeBibtexKey(w, e.name);
            try w.print(",\n  title = {{{s}}},\n", .{e.name});
            if (e.version) |v| try w.print("  version = {{{s}}},\n", .{v});
            try w.print("  url = {{{f}}},\n", .{sourceOf(e)});
            if (e.commit) |cm| {
                try w.print("  note = {{Kind: {s}; Commit: {s}; SHA-256: {s}}}\n", .{ e.kind, cm, short_sha });
            } else {
                try w.print("  note = {{Kind: {s}; SHA-256: {s}}}\n", .{ e.kind, short_sha });
            }
            try w.writeAll("}\n```\n");
        }
    }

    try largest.checkTotal(CITATIONS_FILE, aw.written().len);
    return aw.toOwnedSlice();
}

test "error-path: checkPackageTree, declaredLicenseAt" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "src");
    try tmp.dir.createDirPath(io, ".git");
    const lib_src = "// " ++ MARKER_ASCII ++ " GPL-3.0-only\npub const x = 1;\n";
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(lib_src, &digest, .{});
    const lib_hex = std.fmt.bytesToHex(digest, .lower);

    const yaml_with_dep_waiver = try std.fmt.allocPrint(gpa,
        \\package:
        \\  name: demo
        \\  version: 0.1.0
        \\  license: Apache-2.0
        \\licenses:
        \\  waive:
        \\    - package: demo
        \\      path: src/lib.zig
        \\      sha256: "{s}"
        \\      reason: dep-local waiver ignored
        \\
    , .{&lib_hex});
    defer gpa.free(yaml_with_dep_waiver);

    try tmp.dir.writeFile(io, .{ .sub_path = "quickpack.yaml", .data = yaml_with_dep_waiver });
    try tmp.dir.writeFile(io, .{
        .sub_path = "LICENSE",
        .data = "MIT License\nCopyright (c) 2026 Example\nPermission is hereby granted, free of charge, without restriction.\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "Cargo.toml",
        .data = "[package]\nname = \"demo\"\nlicense = \"MIT\"\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "README.md",
        .data = "---\nlicense: apache-2.0\n---\n# Demo\n",
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "src/lib.zig", .data = lib_src });
    try tmp.dir.writeFile(io, .{ .sub_path = ".git/HEAD", .data = "ref: refs/heads/main\n" });

    var policy: LicensePolicy = .{};
    defer policy.deinit(gpa);
    try policy.waive.append(gpa, .{
        .package = try gpa.dupe(u8, "demo"),
        .path = try gpa.dupe(u8, "src/lib.zig"),
        .sha256 = try gpa.dupe(u8, &lib_hex),
        .reason = try gpa.dupe(u8, "unit test waiver"),
    });

    const root = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(root);
    var dir_h = try store.Dir.openPath(gpa, root);
    defer dir_h.close();

    {
        var base = try checkPackageTree(gpa, &dir_h, &policy, .{
            .package_name = "demo",
            .is_dependency = false,
        });
        defer base.deinit();
        try std.testing.expect(!base.blocked);
        try std.testing.expectEqual(@as(usize, 1), base.applied_waivers.items.len);
        try std.testing.expectEqual(@as(usize, 1), base.exempt.items.len);
    }
    {
        var dep_base = try checkPackageTree(gpa, &dir_h, null, .{
            .package_name = "demo",
            .is_dependency = true,
        });
        defer dep_base.deinit();
        try std.testing.expect(dep_base.blocked);
        try std.testing.expectEqual(@as(usize, 1), dep_base.ignored_waivers.items.len);
    }
    {
        var decl_base = try declaredLicenseAt(gpa, root);
        defer decl_base.deinit();
        try std.testing.expect(decl_base.primary != null);
    }

    const runs_tree = try qsgate.run(struct {
        fn runCheck(a: Allocator, d: *const store.Dir, p: *const LicensePolicy) !void {
            var r1 = try checkPackageTree(a, d, p, .{
                .package_name = "demo",
                .is_dependency = false,
            });
            r1.deinit();
            var r2 = try checkPackageTree(a, d, null, .{
                .package_name = "demo",
                .is_dependency = true,
            });
            r2.deinit();
        }
    }.runCheck, .{ &dir_h, &policy });
    try std.testing.expect(runs_tree >= 2);

    const runs_decl = try qsgate.run(struct {
        fn runDecl(a: Allocator, p: []const u8) !void {
            var d = try declaredLicenseAt(a, p);
            d.deinit();
        }
    }.runDecl, .{root});
    try std.testing.expect(runs_decl >= 2);
}

test "#2030: a licence that is known by its whole text is PSF-2.0, and a GPL text beside it still counts" {
    const a = std.testing.allocator;
    // Reads as GPL-2.0 by its phrases, like the licence of CPython. That file is not in this package.
    const real = "A. SAMPLE TERMS\nThe GNU General Public License,\n\n  version 2, is named here, royalty-free.\n";
    const words = "A. SAMPLE TERMS The GNU General Public License, version 2, is named here, royalty-free.";
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(words, &digest, .{});
    const sample: KnownText = .{ .first = "A. SAMPLE", .len = words.len, .sha256 = std.fmt.bytesToHex(digest, .lower) };

    const gpl = "\nGNU GENERAL PUBLIC LICENSE\nVersion 2, June 1991\n";
    const indented = try std.mem.replaceOwned(u8, a, real, "\n", "\r\n    ");
    defer a.free(indented);
    const gpl_after = try std.mem.concat(a, u8, &.{ real, gpl });
    defer a.free(gpl_after);
    const gpl_before = try std.mem.concat(a, u8, &.{ gpl, real });
    defer a.free(gpl_before);
    const mit_before = try std.mem.concat(a, u8, &.{ "MIT License\n\n", real });
    defer a.free(mit_before);
    const changed = try std.mem.replaceOwned(u8, a, real, "royalty-free", "royalty-fine");
    defer a.free(changed);
    const one_sentence = "PYTHON SOFTWARE FOUNDATION LICENSE VERSION 2\nmaterial that was previously distributed under the GNU General Public License (GPL), the law\n";
    for ([_]struct { []const u8, []const []const u8 }{
        .{ real, &.{"PSF-2.0"} },
        .{ indented, &.{"PSF-2.0"} },
        .{ mit_before, &.{ "MIT", "PSF-2.0" } },
        .{ gpl_after, &.{ "GPL-2.0", "PSF-2.0" } },
        .{ gpl_before, &.{ "GPL-2.0", "PSF-2.0" } },
        // One word differs at the same length, or only one sentence is there: the usual phrases decide.
        .{ changed, &.{"GPL-2.0"} },
        .{ one_sentence, &.{"GPL-2.0"} },
    }, 0..) |case, i| {
        errdefer std.debug.print("case {d}\n", .{i});
        const got = fingerprintAroundPsf(&sample, case[0]);
        try std.testing.expectEqual(case[1].len, got.len);
        for (case[1], got.items[0..got.len]) |want, id| try std.testing.expectEqualStrings(want, id);
    }
    try std.testing.expectEqual(LicenseCategory.permissive, classifySpdx("PSF-2.0"));
    try std.testing.expect(!isCpythonLicense(real));
    try std.testing.expect(!isCpythonLicense(""));
}

test "cleanSpdxRest terminates string-literal SPDX headers while failing closed on unknown/nc/multi-license lines" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // 1. Real codegen and test string-literal patterns from packages/quickgroup-{fusion,nax-bf16,nax-int8}
    try std.testing.expectEqualStrings("Apache-2.0", cleanSpdxRest(" Apache-2.0\\n\");"));
    try std.testing.expectEqualStrings("Apache-2.0", cleanSpdxRest(" Apache-2.0\\n\"));"));
    try std.testing.expectEqualStrings("Apache-2.0", cleanSpdxRest(" Apache-2.0\");"));
    try std.testing.expectEqualStrings("Apache-2.0", cleanSpdxRest(" Apache-2.0\\n\" ++"));
    try std.testing.expectEqualStrings("MIT", cleanSpdxRest(" 'MIT');"));
    try std.testing.expectEqualStrings("(MIT OR Apache-2.0)", cleanSpdxRest(" (MIT OR Apache-2.0)\\n\");"));
    try std.testing.expectEqualStrings("Apache-2.0 WITH LLVM-exception", cleanSpdxRest(" Apache-2.0 WITH LLVM-exception */"));
    try std.testing.expectEqualStrings("BSD-3-Clause", cleanSpdxRest(" BSD-3-Clause -->"));
    try std.testing.expectEqualStrings("Apache-2.0", cleanSpdxRest(" \"Apache-2.0\""));
    try std.testing.expectEqualStrings("", cleanSpdxRest(" \"\""));

    // 2. Unknown, non-commercial, and strong-copyleft IDs stay blocked (including before quote/backslash)
    try std.testing.expectEqual(LicenseCategory.unknown_or_missing, classifySpdx(cleanSpdxRest(" FooBar-1.0\\n\");")));
    try std.testing.expectEqual(LicenseCategory.unknown_or_missing, classifySpdx(cleanSpdxRest(" FooBar-1.0\"")));
    try std.testing.expectEqual(LicenseCategory.unknown_or_missing, classifySpdx(cleanSpdxRest(" MIT_Evil\\n\");")));
    try std.testing.expectEqual(LicenseCategory.proprietary_or_nc, classifySpdx(cleanSpdxRest(" CC-BY-NC-4.0\\n\");")));
    try std.testing.expectEqual(LicenseCategory.proprietary_or_nc, classifySpdx(cleanSpdxRest(" CC-BY-NC-4.0\"")));
    try std.testing.expectEqual(LicenseCategory.strong_copyleft, classifySpdx(cleanSpdxRest(" GPL-3.0-only\\n\");")));
    try std.testing.expectEqual(LicenseCategory.strong_copyleft, classifySpdx(cleanSpdxRest(" Apache-2.0 AND GPL-3.0-only\\n\");")));
    try std.testing.expectEqual(LicenseCategory.strong_copyleft, classifySpdx(cleanSpdxRest(" GPL-3.0-only\\n\" ++")));

    // 3. Multi-license non-SPDX separators and malformed quote/backslash headers must NOT
    // truncate trailing copyleft terms (fail closed as unknown_or_missing).
    try std.testing.expectEqual(LicenseCategory.unknown_or_missing, classifySpdx(cleanSpdxRest(" MIT; GPL-3.0-only")));
    try std.testing.expectEqual(LicenseCategory.unknown_or_missing, classifySpdx(cleanSpdxRest(" MIT, GPL-3.0-only")));
    try std.testing.expectEqual(LicenseCategory.unknown_or_missing, classifySpdx(cleanSpdxRest(" MIT & GPL-3.0-only")));
    try std.testing.expectEqual(LicenseCategory.unknown_or_missing, classifySpdx(cleanSpdxRest(" MIT \"AND GPL-3.0-only\"")));
    try std.testing.expectEqual(LicenseCategory.unknown_or_missing, classifySpdx(cleanSpdxRest(" MIT\\GPL-3.0-only")));
    try std.testing.expectEqual(LicenseCategory.unknown_or_missing, classifySpdx(cleanSpdxRest(" MIT 'OR' GPL-3.0-only")));
    try std.testing.expectEqual(LicenseCategory.unknown_or_missing, classifySpdx(cleanSpdxRest(" Apache-2.0` GPL-3.0-only")));
    try std.testing.expectEqual(LicenseCategory.unknown_or_missing, classifySpdx(cleanSpdxRest(" MIT\" GPL-3.0-only")));
    try std.testing.expectEqual(LicenseCategory.strong_copyleft, classifySpdx(cleanSpdxRest(" \"MIT\" AND GPL-3.0-only")));

    // 4. End-to-end checkPackageTree over the three real patterns + blocked controls
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.createDirPath(io, "src");
        try tmp.dir.writeFile(io, .{
            .sub_path = "quickpack.yaml",
            .data = "package:\n  name: spdx_ok\n  version: 0.1.0\n  license: Apache-2.0\n",
        });
        try tmp.dir.writeFile(io, .{
            .sub_path = "src/codegen.zig",
            .data =
            \\// SPDX-License-Identifier: Apache-2.0
            \\pub fn emit(w: anytype) !void {
            \\    try w.writeAll("// SPDX-License-Identifier: Apache-2.0\n");
            \\    try w.writeAll(
            \\        "// SPDX-License-Identifier: Apache-2.0\n" ++
            \\            "// generated\n",
            \\    );
            \\}
            \\
            ,
        });
        try tmp.dir.writeFile(io, .{
            .sub_path = "src/nax_bf16_root.zig",
            .data =
            \\// SPDX-License-Identifier: Apache-2.0
            \\test "header" {
            \\    const src = "// SPDX-License-Identifier: Apache-2.0\n";
            \\    try std.testing.expect(std.mem.startsWith(u8, src, "// SPDX-License-Identifier: Apache-2.0\n"));
            \\}
            \\
            ,
        });
        try tmp.dir.writeFile(io, .{
            .sub_path = "src/nax_int8_root.zig",
            .data =
            \\// SPDX-License-Identifier: Apache-2.0
            \\test "header" {
            \\    const src = "// SPDX-License-Identifier: Apache-2.0\n";
            \\    try std.testing.expect(std.mem.startsWith(u8, src, "// SPDX-License-Identifier: Apache-2.0\n"));
            \\}
            \\
            ,
        });

        const root = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
        defer gpa.free(root);
        var dir_h = try store.Dir.openPath(gpa, root);
        defer dir_h.close();
        var rep = try checkPackageTree(gpa, &dir_h, null, .{
            .package_name = "spdx_ok",
            .is_dependency = false,
        });
        defer rep.deinit();
        try std.testing.expect(!rep.blocked);
    }

    // Blocked controls: unknown ID or non-commercial ID followed by quote or backslash still blocks
    const blocked_cases = [_][]const u8{
        "pub const a = \"// " ++ MARKER_ASCII ++ " FooBar-1.0\\n\";\n",
        "pub const b = \"// " ++ MARKER_ASCII ++ " FooBar-1.0\";\n",
        "pub const c = \"// " ++ MARKER_ASCII ++ " CC-BY-NC-4.0\\n\";\n",
        "pub const d = \"// " ++ MARKER_ASCII ++ " CC-BY-NC-4.0\";\n",
        "pub const e = \"// " ++ MARKER_ASCII ++ " MIT_Evil\\n\";\n",
        "pub const f = \"// " ++ MARKER_ASCII ++ " GPL-3.0-only\\n\" ++\n    \"\";\n",
        "pub const g = \"// " ++ MARKER_ASCII ++ " MIT\" ++\n    \" AND GPL-3.0-only\\n\";\n",
        "pub const h = \"// " ++ MARKER_ASCII ++ " MIT\\n\" ++ \" AND GPL-3.0-only\";\n",
        "// " ++ MARKER_ASCII ++ " GPL-3.0-only\n",
        "// " ++ MARKER_ASCII ++ " MIT; GPL-3.0-only\n",
        "// " ++ MARKER_ASCII ++ " MIT, GPL-3.0-only\n",
        "// " ++ MARKER_ASCII ++ " MIT \"AND GPL-3.0-only\"\n",
        "// " ++ MARKER_ASCII ++ " MIT\\GPL-3.0-only\n",
        "// " ++ MARKER_ASCII ++ " MIT 'OR' GPL-3.0-only\n",
        "// " ++ MARKER_ASCII ++ " Apache-2.0` GPL-3.0-only\n",
        "// " ++ MARKER_ASCII ++ " MIT\" GPL-3.0-only\n",
        "// " ++ MARKER_ASCII ++ " \"\"\n",
    };
    for (blocked_cases) |src| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.createDirPath(io, "src");
        try tmp.dir.writeFile(io, .{
            .sub_path = "quickpack.yaml",
            .data = "package:\n  name: spdx_bad\n  version: 0.1.0\n  license: Apache-2.0\n",
        });
        try tmp.dir.writeFile(io, .{ .sub_path = "src/bad.zig", .data = src });

        const root = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
        defer gpa.free(root);
        var dir_h = try store.Dir.openPath(gpa, root);
        defer dir_h.close();
        var rep = try checkPackageTree(gpa, &dir_h, null, .{
            .package_name = "spdx_bad",
            .is_dependency = false,
        });
        defer rep.deinit();
        try std.testing.expect(rep.blocked);
    }
}

test "error-path: generateCitationsEmpty, extractBibtexBlocks, readPackageManifestCitations, appendUniqueTrimmed, readAttributionText, collectPackageCitations, generateCitations" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    try std.testing.expect(isCitationFileName("CITATION.cff"));
    try std.testing.expect(isCitationFileName("citation.bib"));
    try std.testing.expect(isCitationFileName("CITATION.md"));
    try std.testing.expect(!isCitationFileName("CITATIONS.md"));
    try std.testing.expect(!isCitationFileName("citations.md"));
    try std.testing.expect(!isCitationFileName("CITATIONS.cff"));
    try std.testing.expect(!isCitationFileName("README.md"));

    // 1. BibTeX extraction (labeled bibtex, unlabeled @inproceedings, non-bibtex ignored,
    //    sub-3 fence chars like ~~strikethrough~~ ignored, deduplicated).
    const readme =
        \\# Model Card
        \\
        \\~~strikethrough text~~
        \\``inline double backticks``
        \\
        \\```python
        \\print("not bibtex")
        \\```
        \\
        \\```bibtex
        \\@misc{model2026,
        \\  title = {Example Model}
        \\}
        \\```
        \\
        \\~~~
        \\@inproceedings{paper2026,
        \\  title = {Example Paper}
        \\}
        \\~~~
        \\
        \\```bib
        \\@misc{model2026,
        \\  title = {Example Model}
        \\}
        \\```
        \\
    ;
    var blocks: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (blocks.items) |b| gpa.free(b);
        blocks.deinit(gpa);
    }
    try extractBibtexBlocks(gpa, readme, &blocks);
    try std.testing.expectEqual(@as(usize, 2), blocks.items.len);
    try std.testing.expect(std.mem.indexOf(u8, blocks.items[0], "@misc{model2026") != null);
    try std.testing.expect(std.mem.indexOf(u8, blocks.items[1], "@inproceedings{paper2026") != null);

    // 2. generateCitationsEmpty with and without version.
    const empty_v = try generateCitationsEmpty(gpa, "app", "1.0.0");
    defer gpa.free(empty_v);
    try std.testing.expect(std.mem.indexOf(u8, empty_v, "**app@1.0.0**") != null);
    const empty_nv = try generateCitationsEmpty(gpa, "app", null);
    defer gpa.free(empty_nv);
    try std.testing.expect(std.mem.indexOf(u8, empty_nv, "**app**") != null);
    try std.testing.expect(std.mem.indexOf(u8, empty_nv, "@") == null);

    // 3. preserveMonorepoAttribution copies root CITATION.cff and skips generated CITATIONS.md.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "mono/sub");
    try tmp.dir.createDirPath(io, "store/libs/sub");
    try tmp.dir.createDirPath(io, "yml_only");
    try tmp.dir.createDirPath(io, "root_key_only");
    try tmp.dir.writeFile(io, .{ .sub_path = "mono/LICENSE", .data = "Apache-2.0\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "mono/CITATION.cff", .data = "cff-version: 1.2.0\ntitle: Mono\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "mono/CITATIONS.md", .data = "# Citations\n\nGenerated rollup.\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "yml_only/quickpack.yml", .data = "package:\n  citation: \"Should ignore .yml\"\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "root_key_only/quickpack.yaml", .data = "citation: \"Should ignore root-level key\"\n" });
    const root = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(root);
    const mono_dir = try std.fmt.allocPrint(gpa, "{s}/mono", .{root});
    defer gpa.free(mono_dir);
    const dst_dir = try std.fmt.allocPrint(gpa, "{s}/store/libs/sub", .{root});
    defer gpa.free(dst_dir);
    try preserveMonorepoAttribution(gpa, io, mono_dir, dst_dir);
    const copied = try tmp.dir.readFileAlloc(io, "store/libs/sub/CITATION.cff", gpa, .limited(4096));
    defer gpa.free(copied);
    try std.testing.expectEqualStrings("cff-version: 1.2.0\ntitle: Mono\n", copied);
    try std.testing.expectError(error.FileNotFound, tmp.dir.statFile(io, "store/libs/sub/CITATIONS.md", .{}));

    // readPackageManifestCitations accepts only quickpack.yaml with a package: map.
    {
        const yml_path = try std.fmt.allocPrint(gpa, "{s}/yml_only", .{root});
        defer gpa.free(yml_path);
        var yml_d = try store.Dir.openPath(gpa, yml_path);
        defer yml_d.close();
        var yml_meta = try readPackageManifestCitations(gpa, &yml_d);
        defer yml_meta.deinit(gpa);
        try std.testing.expect(yml_meta.citation == null and yml_meta.bibtex == null);

        const rk_path = try std.fmt.allocPrint(gpa, "{s}/root_key_only", .{root});
        defer gpa.free(rk_path);
        var rk_d = try store.Dir.openPath(gpa, rk_path);
        defer rk_d.close();
        var rk_meta = try readPackageManifestCitations(gpa, &rk_d);
        defer rk_meta.deinit(gpa);
        try std.testing.expect(rk_meta.citation == null and rk_meta.bibtex == null);
    }

    // 4. OOM coverage for generateCitations.
    const store_path = try std.fmt.allocPrint(gpa, "{s}/store", .{root});
    defer gpa.free(store_path);
    const entries = [_]NoticeEntryInput{.{
        .name = "sub",
        .kind = "libs",
        .source = "path",
        .resolved = "path:../sub",
        .version = "0.1.0",
        .sha256 = "sha256-tree-v2:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        .citation = "Sub Authors (2026).",
    }};
    const runs = try qsgate.run(struct {
        fn body(a: Allocator, io_h: std.Io, sp: []const u8, ents: []const NoticeEntryInput, rm: []const u8) !void {
            const em = try generateCitationsEmpty(a, "app", "0.1.0");
            a.free(em);
            var blks: std.ArrayListUnmanaged([]u8) = .empty;
            defer {
                for (blks.items) |b| a.free(b);
                blks.deinit(a);
            }
            try extractBibtexBlocks(a, rm, &blks);
            var ost = try store.Store.openRoot(a, sp);
            defer ost.deinit(a);
            const st = switch (ost) {
                .ok => |*s| s,
                else => return error.IoFailed,
            };
            {
                var opened_sub = try st.openPackage(.lib, "sub");
                defer opened_sub.deinit(a);
                const sub_d = switch (opened_sub) {
                    .ok => |*d| d,
                    else => return error.IoFailed,
                };
                var meta = try readPackageManifestCitations(a, sub_d);
                meta.deinit(a);
                var tmp_list: std.ArrayListUnmanaged([]u8) = .empty;
                defer {
                    for (tmp_list.items) |s| a.free(s);
                    tmp_list.deinit(a);
                }
                try appendUniqueTrimmed(a, &tmp_list, "cite");
                a.free(try readAttributionText(sub_d, "sub", "CITATION.cff", 1024));
                var bundle = try collectPackageCitations(a, sub_d, ents[0]);
                bundle.deinit(a);
            }
            const md = try generateCitations(a, io_h, st, "app", "0.1.0", ents);
            a.free(md);
        }
    }.body, .{ io, store_path, &entries, readme });
    try std.testing.expect(runs >= 2);
}
