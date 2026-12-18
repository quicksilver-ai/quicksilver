// SPDX-License-Identifier: Apache-2.0
//! Single strict TOML 1.0 subset owner for `quickpack` (`Cargo.toml` and `pyproject.toml`).
//!
//! Replaces all private line scanners (`adapter.zig` `parseCargoToml` and `license.zig`
//! `parseTomlLicenseField`). Zig's standard library ships `std.json` and `std.zon` with no
//! `std.toml`, and `quickpack` has zero external package dependencies, so this module is the
//! sole TOML parser in the package.
//!
//! Supported subset:
//! - Standard table headers `[a]`, `[a.b]` and array-of-tables headers `[[a]]`, `[[a.b]]`.
//! - Bare, basic-quoted (`"..."`), literal-quoted (`'...'`), and dotted (`a.b`) keys.
//! - Single-line basic strings (with TOML 1.0 escapes), single-line literal strings,
//!   booleans (`true`/`false`), single-line inline tables (`{ k = v }`), multi-line arrays
//!   (`[ ... ]`), and valid TOML bare numeric / date-time tokens.
//!
//! Refused fail-closed:
//! - Multi-line strings (`"""..."""`, `'''...'''`) -> `Error.UnsupportedToml`.
//! - Duplicate keys (`Error.DuplicateKey`), duplicate/reopened tables including defining a
//!   table via dotted keys and later reopening `[table]` (`Error.DuplicateTable`).
//! - Bare unquoted identifiers as values (e.g. `license = MIT`), invalid escapes, raw
//!   control bytes, invalid UTF-8, trailing commas in inline tables -> `Error.InvalidToml`.
//! - Size (`default_max_bytes` = 4 MiB) and nesting depth (`max_depth` = 32) caps.

const std = @import("std");

const Allocator = std.mem.Allocator;

pub const default_max_bytes: usize = 4 * 1024 * 1024;
pub const max_depth: usize = 32;

pub const Error = error{
    InvalidToml,
    UnsupportedToml,
    DuplicateKey,
    DuplicateTable,
    MaxBytesExceeded,
    MaxDepthExceeded,
    OutOfMemory,
};

pub const Limits = struct {
    max_bytes: usize = default_max_bytes,
    max_depth: usize = max_depth,
};

pub const Table = struct {
    entries: std.StringArrayHashMapUnmanaged(Value) = .empty,
    /// True if opened by an explicit `[table]` header (cannot be reopened).
    explicit: bool = false,
    /// True if constructed from an inline table `{ ... }` (immutable in TOML 1.0).
    is_inline: bool = false,
    /// True if implicitly created via dotted keys (`a.b = v`), forbidding later `[a]`.
    from_dotted: bool = false,

    pub fn deinit(self: *Table, a: Allocator) void {
        const keys = self.entries.keys();
        const vals = self.entries.values();
        for (keys, vals) |k, *v| {
            a.free(k);
            v.deinit(a);
        }
        self.entries.deinit(a);
    }

    pub fn get(self: *const Table, key: []const u8) ?*const Value {
        return self.entries.getPtr(key);
    }

    pub fn getString(self: *const Table, key: []const u8) ?[]const u8 {
        const v = self.get(key) orelse return null;
        return switch (v.*) {
            .string => |s| s,
            else => null,
        };
    }

    pub fn getBool(self: *const Table, key: []const u8) ?bool {
        const v = self.get(key) orelse return null;
        return switch (v.*) {
            .boolean => |b| b,
            else => null,
        };
    }

    pub fn getTable(self: *const Table, key: []const u8) ?*const Table {
        const v = self.get(key) orelse return null;
        return switch (v.*) {
            .table => |*t| t,
            else => null,
        };
    }

    pub fn getArray(self: *const Table, key: []const u8) ?[]const Value {
        const v = self.get(key) orelse return null;
        return switch (v.*) {
            .array => |*arr| arr.items.items,
            else => null,
        };
    }
};

pub const Array = struct {
    items: std.ArrayListUnmanaged(Value) = .empty,
    is_aot: bool = false,

    pub fn deinit(self: *Array, a: Allocator) void {
        for (self.items.items) |*item| item.deinit(a);
        self.items.deinit(a);
    }
};

pub const Value = union(enum) {
    string: []u8,
    boolean: bool,
    other: []u8,
    array: Array,
    table: Table,

    pub fn deinit(self: *Value, a: Allocator) void {
        switch (self.*) {
            .string => |s| a.free(s),
            .boolean => {},
            .other => |s| a.free(s),
            .array => |*arr| arr.deinit(a),
            .table => |*t| t.deinit(a),
        }
    }
};

pub const Document = struct {
    allocator: Allocator,
    root: Table,

    pub fn deinit(self: *Document) void {
        self.root.deinit(self.allocator);
    }

    /// Looks up a table by dotted section path (e.g. `"package"`, `"lib"`,
    /// `"workspace.package"`, `"project"`). Empty `section` returns `&self.root`.
    pub fn table(self: *const Document, section: []const u8) ?*const Table {
        if (section.len == 0) return &self.root;
        var cur: *const Table = &self.root;
        var it = std.mem.splitScalar(u8, section, '.');
        while (it.next()) |seg| {
            if (seg.len == 0) return null;
            cur = cur.getTable(seg) orelse return null;
        }
        return cur;
    }

    /// Looks up `key` inside dotted `section` (e.g. `field("package", "license")`,
    /// `field("workspace.package", "license")`).
    pub fn field(self: *const Document, section: []const u8, key: []const u8) ?*const Value {
        const t = self.table(section) orelse return null;
        return t.get(key);
    }

    pub fn stringField(self: *const Document, section: []const u8, key: []const u8) ?[]const u8 {
        const t = self.table(section) orelse return null;
        return t.getString(key);
    }
};

pub fn parse(allocator: Allocator, bytes: []const u8, limits: Limits) Error!Document {
    if (bytes.len > limits.max_bytes) return Error.MaxBytesExceeded;
    try validateBytes(bytes);

    var root: Table = .{};
    errdefer root.deinit(allocator);

    var p = Parser{
        .allocator = allocator,
        .src = bytes,
        .pos = 0,
        .limits = limits,
        .root = &root,
        .current = &root,
    };
    try p.parseDocument();

    return .{
        .allocator = allocator,
        .root = root,
    };
}

fn validateBytes(bytes: []const u8) Error!void {
    if (!std.unicode.utf8ValidateSlice(bytes)) return Error.InvalidToml;
    var i: usize = 0;
    while (i < bytes.len) : (i += 1) {
        const b = bytes[i];
        if (b == '\r') {
            if (i + 1 >= bytes.len or bytes[i + 1] != '\n') return Error.InvalidToml;
            continue;
        }
        if ((b < 0x20 and b != '\t' and b != '\n') or b == 0x7F) {
            return Error.InvalidToml;
        }
    }
}

fn isBareKeyChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_' or c == '-';
}

fn isHexDigit(c: u8) bool {
    return std.ascii.isHex(c);
}

const Parser = struct {
    allocator: Allocator,
    src: []const u8,
    pos: usize,
    limits: Limits,
    root: *Table,
    current: *Table,

    fn eof(self: *const Parser) bool {
        return self.pos >= self.src.len;
    }

    fn peek(self: *const Parser) ?u8 {
        if (self.pos >= self.src.len) return null;
        return self.src[self.pos];
    }

    fn peekAt(self: *const Parser, offset: usize) ?u8 {
        const idx = self.pos + offset;
        if (idx >= self.src.len) return null;
        return self.src[idx];
    }

    fn skipWs(self: *Parser) void {
        while (self.pos < self.src.len) {
            const c = self.src[self.pos];
            if (c == ' ' or c == '\t') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn skipComment(self: *Parser) void {
        if (self.peek() == '#') {
            while (self.pos < self.src.len and self.src[self.pos] != '\n') : (self.pos += 1) {}
        }
    }

    fn skipWsAndNewlines(self: *Parser) void {
        while (self.pos < self.src.len) {
            const c = self.src[self.pos];
            if (c == ' ' or c == '\t' or c == '\r' or c == '\n') {
                self.pos += 1;
            } else if (c == '#') {
                self.skipComment();
            } else {
                break;
            }
        }
    }

    fn expectLineEnd(self: *Parser) Error!void {
        self.skipWs();
        self.skipComment();
        if (self.eof()) return;
        if (self.src[self.pos] == '\r') self.pos += 1;
        if (self.pos < self.src.len and self.src[self.pos] == '\n') {
            self.pos += 1;
            return;
        }
        return Error.InvalidToml;
    }

    fn parseDocument(self: *Parser) Error!void {
        while (true) {
            self.skipWsAndNewlines();
            if (self.eof()) break;

            if (self.peek() == '[') {
                try self.parseTableHeader();
            } else {
                try self.parseKeyValue(self.current, 0);
                try self.expectLineEnd();
            }
        }
    }

    fn freeKeyPath(self: *Parser, path: *std.ArrayListUnmanaged([]u8)) void {
        for (path.items) |k| self.allocator.free(k);
        path.deinit(self.allocator);
    }

    fn parseSimpleKey(self: *Parser) Error![]u8 {
        const c = self.peek() orelse return Error.InvalidToml;
        if (c == '"') return self.parseBasicString();
        if (c == '\'') return self.parseLiteralString();
        if (!isBareKeyChar(c)) return Error.InvalidToml;
        const start = self.pos;
        while (self.pos < self.src.len and isBareKeyChar(self.src[self.pos])) : (self.pos += 1) {}
        return try self.allocator.dupe(u8, self.src[start..self.pos]);
    }

    fn parseKeyPath(self: *Parser) Error!std.ArrayListUnmanaged([]u8) {
        var path: std.ArrayListUnmanaged([]u8) = .empty;
        errdefer self.freeKeyPath(&path);

        const first = try self.parseSimpleKey();
        path.append(self.allocator, first) catch |e| {
            self.allocator.free(first);
            return e;
        };

        while (true) {
            self.skipWs();
            if (self.peek() != '.') break;
            self.pos += 1;
            self.skipWs();
            if (path.items.len >= self.limits.max_depth) return Error.MaxDepthExceeded;
            const seg = try self.parseSimpleKey();
            path.append(self.allocator, seg) catch |e| {
                self.allocator.free(seg);
                return e;
            };
        }
        return path;
    }

    fn parseTableHeader(self: *Parser) Error!void {
        self.pos += 1; // consume '['
        const is_aot = (self.peek() == '[');
        if (is_aot) self.pos += 1;

        self.skipWs();
        var path = try self.parseKeyPath();
        defer self.freeKeyPath(&path);
        self.skipWs();

        if (self.peek() != ']') return Error.InvalidToml;
        self.pos += 1;
        if (is_aot) {
            if (self.peek() != ']') return Error.InvalidToml;
            self.pos += 1;
        }
        try self.expectLineEnd();

        var cur: *Table = self.root;
        for (path.items[0 .. path.items.len - 1]) |seg| {
            if (cur.entries.getPtr(seg)) |val| {
                switch (val.*) {
                    .table => |*t| {
                        if (t.is_inline) return Error.DuplicateTable;
                        cur = t;
                    },
                    .array => |*arr| {
                        if (!arr.is_aot or arr.items.items.len == 0) return Error.DuplicateKey;
                        const last = &arr.items.items[arr.items.items.len - 1];
                        switch (last.*) {
                            .table => |*t| cur = t,
                            else => return Error.DuplicateKey,
                        }
                    },
                    else => return Error.DuplicateKey,
                }
            } else {
                const k = try self.allocator.dupe(u8, seg);
                errdefer self.allocator.free(k);
                try cur.entries.put(self.allocator, k, .{ .table = .{} });
                cur = &cur.entries.getPtr(seg).?.table;
            }
        }

        const leaf = path.items[path.items.len - 1];
        if (is_aot) {
            if (cur.entries.getPtr(leaf)) |val| {
                switch (val.*) {
                    .array => |*arr| {
                        if (!arr.is_aot) return Error.DuplicateKey;
                        try arr.items.append(self.allocator, .{ .table = .{ .explicit = true } });
                        self.current = &arr.items.items[arr.items.items.len - 1].table;
                    },
                    else => return Error.DuplicateKey,
                }
            } else {
                const k = try self.allocator.dupe(u8, leaf);
                errdefer self.allocator.free(k);
                var arr: Array = .{ .is_aot = true };
                errdefer arr.deinit(self.allocator);
                try arr.items.append(self.allocator, .{ .table = .{ .explicit = true } });
                try cur.entries.put(self.allocator, k, .{ .array = arr });
                const stored = &cur.entries.getPtr(leaf).?.array;
                self.current = &stored.items.items[stored.items.items.len - 1].table;
            }
        } else {
            if (cur.entries.getPtr(leaf)) |val| {
                switch (val.*) {
                    .table => |*t| {
                        // TOML 1.0 forbids reopening an explicit table, inline table, or a
                        // table implicitly defined by dotted keys (e.g. `package.license = ...`
                        // followed by `[package]`).
                        if (t.explicit or t.is_inline or t.from_dotted) return Error.DuplicateTable;
                        t.explicit = true;
                        self.current = t;
                    },
                    else => return Error.DuplicateKey,
                }
            } else {
                const k = try self.allocator.dupe(u8, leaf);
                errdefer self.allocator.free(k);
                try cur.entries.put(self.allocator, k, .{ .table = .{ .explicit = true } });
                self.current = &cur.entries.getPtr(leaf).?.table;
            }
        }
    }

    fn parseKeyValue(self: *Parser, target_root: *Table, depth: usize) Error!void {
        if (depth > self.limits.max_depth) return Error.MaxDepthExceeded;
        var path = try self.parseKeyPath();
        defer self.freeKeyPath(&path);

        self.skipWs();
        if (self.peek() != '=') return Error.InvalidToml;
        self.pos += 1;
        self.skipWs();

        var val = try self.parseValue(depth + 1);
        errdefer val.deinit(self.allocator);

        var cur = target_root;
        for (path.items[0 .. path.items.len - 1]) |seg| {
            if (cur.entries.getPtr(seg)) |existing| {
                switch (existing.*) {
                    .table => |*t| {
                        if (t.is_inline) return Error.DuplicateTable;
                        // A table explicitly defined earlier cannot be silently extended via
                        // dotted keys from a sibling scope; inside the same scope dotted keys
                        // extending a dotted-created subtable are valid TOML 1.0.
                        if (t.explicit) return Error.DuplicateTable;
                        t.from_dotted = true;
                        cur = t;
                    },
                    else => return Error.DuplicateKey,
                }
            } else {
                const k = try self.allocator.dupe(u8, seg);
                errdefer self.allocator.free(k);
                try cur.entries.put(self.allocator, k, .{ .table = .{ .from_dotted = true } });
                cur = &cur.entries.getPtr(seg).?.table;
            }
        }

        const leaf = path.items[path.items.len - 1];
        if (cur.entries.contains(leaf)) return Error.DuplicateKey;
        const owned_leaf = try self.allocator.dupe(u8, leaf);
        errdefer self.allocator.free(owned_leaf);
        try cur.entries.put(self.allocator, owned_leaf, val);
    }

    fn parseValue(self: *Parser, depth: usize) Error!Value {
        if (depth > self.limits.max_depth) return Error.MaxDepthExceeded;
        const c = self.peek() orelse return Error.InvalidToml;
        return switch (c) {
            '"' => .{ .string = try self.parseBasicString() },
            '\'' => .{ .string = try self.parseLiteralString() },
            '[' => .{ .array = try self.parseArray(depth) },
            '{' => .{ .table = try self.parseInlineTable(depth) },
            else => self.parseBareValue(),
        };
    }

    fn parseBasicString(self: *Parser) Error![]u8 {
        if (self.peek() != '"') return Error.InvalidToml;
        // Multi-line basic strings (`"""..."""`) are explicitly refused.
        if (self.peekAt(1) == '"' and self.peekAt(2) == '"') {
            return Error.UnsupportedToml;
        }
        self.pos += 1;

        var out: std.ArrayListUnmanaged(u8) = .empty;
        errdefer out.deinit(self.allocator);

        while (self.pos < self.src.len) {
            const c = self.src[self.pos];
            if (c == '"') {
                self.pos += 1;
                return try out.toOwnedSlice(self.allocator);
            }
            if (c == '\n' or c == '\r') return Error.InvalidToml;
            if (c == '\\') {
                self.pos += 1;
                const esc = self.peek() orelse return Error.InvalidToml;
                self.pos += 1;
                switch (esc) {
                    'b' => try out.append(self.allocator, 0x08),
                    't' => try out.append(self.allocator, '\t'),
                    'n' => try out.append(self.allocator, '\n'),
                    'f' => try out.append(self.allocator, 0x0C),
                    'r' => try out.append(self.allocator, '\r'),
                    '"' => try out.append(self.allocator, '"'),
                    '\\' => try out.append(self.allocator, '\\'),
                    'u' => try self.appendUnicodeEscape(&out, 4),
                    'U' => try self.appendUnicodeEscape(&out, 8),
                    else => return Error.InvalidToml,
                }
                continue;
            }
            try out.append(self.allocator, c);
            self.pos += 1;
        }
        return Error.InvalidToml;
    }

    fn appendUnicodeEscape(self: *Parser, out: *std.ArrayListUnmanaged(u8), hex_len: usize) Error!void {
        if (self.pos + hex_len > self.src.len) return Error.InvalidToml;
        const slice = self.src[self.pos .. self.pos + hex_len];
        for (slice) |ch| {
            if (!isHexDigit(ch)) return Error.InvalidToml;
        }
        self.pos += hex_len;
        const cp_u32 = std.fmt.parseInt(u32, slice, 16) catch return Error.InvalidToml;
        if (cp_u32 > 0x10FFFF or (cp_u32 >= 0xD800 and cp_u32 <= 0xDFFF)) {
            return Error.InvalidToml;
        }
        var buf: [4]u8 = undefined;
        const n = std.unicode.utf8Encode(@intCast(cp_u32), &buf) catch return Error.InvalidToml;
        try out.appendSlice(self.allocator, buf[0..n]);
    }

    fn parseLiteralString(self: *Parser) Error![]u8 {
        if (self.peek() != '\'') return Error.InvalidToml;
        // Multi-line literal strings (`'''...'''`) are explicitly refused.
        if (self.peekAt(1) == '\'' and self.peekAt(2) == '\'') {
            return Error.UnsupportedToml;
        }
        self.pos += 1;
        const start = self.pos;
        while (self.pos < self.src.len) {
            const c = self.src[self.pos];
            if (c == '\'') {
                const res = try self.allocator.dupe(u8, self.src[start..self.pos]);
                self.pos += 1;
                return res;
            }
            if (c == '\n' or c == '\r') return Error.InvalidToml;
            self.pos += 1;
        }
        return Error.InvalidToml;
    }

    fn parseArray(self: *Parser, depth: usize) Error!Array {
        self.pos += 1; // consume '['
        var arr: Array = .{};
        errdefer arr.deinit(self.allocator);

        while (true) {
            self.skipWsAndNewlines();
            if (self.eof()) return Error.InvalidToml;
            if (self.peek() == ']') {
                self.pos += 1;
                return arr;
            }
            var item = try self.parseValue(depth + 1);
            arr.items.append(self.allocator, item) catch |e| {
                item.deinit(self.allocator);
                return e;
            };

            self.skipWsAndNewlines();
            if (self.eof()) return Error.InvalidToml;
            if (self.peek() == ',') {
                self.pos += 1;
                continue;
            }
            if (self.peek() == ']') {
                self.pos += 1;
                return arr;
            }
            return Error.InvalidToml;
        }
    }

    fn parseInlineTable(self: *Parser, depth: usize) Error!Table {
        self.pos += 1; // consume '{'
        var tbl: Table = .{ .is_inline = true };
        errdefer tbl.deinit(self.allocator);

        self.skipWs();
        if (self.peek() == '}') {
            self.pos += 1;
            return tbl;
        }

        while (true) {
            self.skipWs();
            if (self.eof() or self.peek() == '\n' or self.peek() == '\r' or self.peek() == '}') {
                return Error.InvalidToml;
            }
            try self.parseKeyValue(&tbl, depth + 1);
            self.skipWs();
            if (self.peek() == ',') {
                self.pos += 1;
                self.skipWs();
                // TOML 1.0 forbids trailing commas in inline tables.
                if (self.peek() == '}') return Error.InvalidToml;
                continue;
            }
            if (self.peek() == '}') {
                self.pos += 1;
                return tbl;
            }
            return Error.InvalidToml;
        }
    }

    fn parseBareValue(self: *Parser) Error!Value {
        const start = self.pos;
        while (self.pos < self.src.len) {
            const c = self.src[self.pos];
            if (c == ' ' or c == '\t' or c == '\r' or c == '\n' or c == ',' or c == ']' or c == '}' or c == '#') {
                break;
            }
            self.pos += 1;
        }
        // Allow TOML 1.0 space-separated date-time (`YYYY-MM-DD HH:MM:SS...`).
        if (self.pos - start == 10 and isDatePrefix(self.src[start..self.pos]) and
            self.pos + 3 < self.src.len and self.src[self.pos] == ' ' and
            std.ascii.isDigit(self.src[self.pos + 1]) and std.ascii.isDigit(self.src[self.pos + 2]) and
            self.src[self.pos + 3] == ':')
        {
            self.pos += 1;
            while (self.pos < self.src.len) {
                const c = self.src[self.pos];
                if (c == ' ' or c == '\t' or c == '\r' or c == '\n' or c == ',' or c == ']' or c == '}' or c == '#') {
                    break;
                }
                self.pos += 1;
            }
        }
        const tok = self.src[start..self.pos];
        if (tok.len == 0) return Error.InvalidToml;
        if (std.mem.eql(u8, tok, "true")) return .{ .boolean = true };
        if (std.mem.eql(u8, tok, "false")) return .{ .boolean = false };
        if (isValidTomlNumberOrDate(tok)) {
            return .{ .other = try self.allocator.dupe(u8, tok) };
        }
        return Error.InvalidToml;
    }
};

fn isDatePrefix(s: []const u8) bool {
    if (s.len < 10) return false;
    return std.ascii.isDigit(s[0]) and std.ascii.isDigit(s[1]) and
        std.ascii.isDigit(s[2]) and std.ascii.isDigit(s[3]) and
        s[4] == '-' and
        std.ascii.isDigit(s[5]) and std.ascii.isDigit(s[6]) and
        s[7] == '-' and
        std.ascii.isDigit(s[8]) and std.ascii.isDigit(s[9]);
}

fn isTimePrefix(s: []const u8) bool {
    if (s.len < 8) return false;
    return std.ascii.isDigit(s[0]) and std.ascii.isDigit(s[1]) and
        s[2] == ':' and
        std.ascii.isDigit(s[3]) and std.ascii.isDigit(s[4]) and
        s[5] == ':' and
        std.ascii.isDigit(s[6]) and std.ascii.isDigit(s[7]);
}

fn isValidDateTimeRest(s: []const u8) bool {
    for (s) |c| {
        if (!(std.ascii.isDigit(c) or c == ':' or c == '.' or c == '+' or c == '-' or c == 'Z' or c == 'z')) {
            return false;
        }
    }
    return true;
}

fn isValidTomlNumberOrDate(tok: []const u8) bool {
    if (tok.len == 0) return false;

    // Date / Date-Time
    if (isDatePrefix(tok)) {
        if (tok.len == 10) return true;
        if ((tok[10] == 'T' or tok[10] == 't' or tok[10] == ' ') and
            isTimePrefix(tok[11..]) and isValidDateTimeRest(tok[19..]))
        {
            return true;
        }
        return false;
    }
    // Local Time
    if (isTimePrefix(tok) and isValidDateTimeRest(tok[8..])) return true;

    // Signed/unsigned inf & nan
    var body = tok;
    var has_sign = false;
    if (body[0] == '+' or body[0] == '-') {
        has_sign = true;
        body = body[1..];
        if (body.len == 0) return false;
    }
    if (std.mem.eql(u8, body, "inf") or std.mem.eql(u8, body, "nan")) return true;

    // Prefixed integers (no sign allowed in TOML 1.0 for 0x/0o/0b)
    if (!has_sign and body.len >= 3 and body[0] == '0') {
        if (body[1] == 'x') return isRadixDigits(body[2..], isHexDigit);
        if (body[1] == 'o') return isRadixDigits(body[2..], isOctDigit);
        if (body[1] == 'b') return isRadixDigits(body[2..], isBinDigit);
    }

    // Decimal int / float
    return isDecimalNumber(body);
}

fn isOctDigit(c: u8) bool {
    return c >= '0' and c <= '7';
}

fn isBinDigit(c: u8) bool {
    return c == '0' or c == '1';
}

fn isRadixDigits(s: []const u8, check: fn (u8) bool) bool {
    if (s.len == 0 or s[0] == '_' or s[s.len - 1] == '_') return false;
    var prev_us = false;
    for (s) |c| {
        if (c == '_') {
            if (prev_us) return false;
            prev_us = true;
            continue;
        }
        prev_us = false;
        if (!check(c)) return false;
    }
    return true;
}

fn isDecimalNumber(body: []const u8) bool {
    if (body.len == 0 or !std.ascii.isDigit(body[0])) return false;
    var i: usize = 0;
    // Integer part (TOML forbids leading zeroes except bare 0 or 0.x / 0eX)
    if (body[0] == '0') {
        i = 1;
        if (i < body.len and body[i] != '.' and body[i] != 'e' and body[i] != 'E') return false;
    } else {
        var prev_us = false;
        while (i < body.len) : (i += 1) {
            const c = body[i];
            if (std.ascii.isDigit(c)) {
                prev_us = false;
            } else if (c == '_') {
                if (prev_us) return false;
                prev_us = true;
            } else {
                break;
            }
        }
        if (prev_us) return false;
    }
    if (i == body.len) return true;

    if (body[i] == '.') {
        i += 1;
        if (i >= body.len or !std.ascii.isDigit(body[i])) return false;
        var prev_us = false;
        while (i < body.len) : (i += 1) {
            const c = body[i];
            if (std.ascii.isDigit(c)) {
                prev_us = false;
            } else if (c == '_') {
                if (prev_us) return false;
                prev_us = true;
            } else {
                break;
            }
        }
        if (prev_us) return false;
    }
    if (i == body.len) return true;

    if (body[i] == 'e' or body[i] == 'E') {
        i += 1;
        if (i < body.len and (body[i] == '+' or body[i] == '-')) i += 1;
        if (i >= body.len or !std.ascii.isDigit(body[i])) return false;
        var prev_us = false;
        while (i < body.len) : (i += 1) {
            const c = body[i];
            if (std.ascii.isDigit(c)) {
                prev_us = false;
            } else if (c == '_') {
                if (prev_us) return false;
                prev_us = true;
            } else {
                break;
            }
        }
        if (prev_us) return false;
    }
    return i == body.len;
}
