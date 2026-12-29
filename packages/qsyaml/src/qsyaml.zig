//! `qsyaml` — the single strict-subset YAML parser and scalar writer for Quicksilver.
//!
//! `std`-only leaf module (zero libc). Takes bytes only (never file paths; `fsopen` owns I/O).
//! Every accepted input yields identical parse events and scalar values under `libyaml`.
//! Kept byte-identical to `docs/YAML-SUBSET.md` (enforced by `qsyaml-doc-parity-test`).
//!
//! ## Normative Subset Table
//!
//! | Topic | Accept | Refuse |
//! |---|---|---|
//! | Bytes | Valid UTF-8. A UTF-8 BOM (`EF BB BF`) only at byte 0. LF (`\n`), or CRLF (`\r\n`); line numbers count LF. | Invalid UTF-8, NUL (`\x00`), other C0 controls, DEL (`\x7F`), C1 controls (including NEL `U+0085`), `U+2028`, `U+2029` (raw or escaped). A lone CR (`\r`). A BOM after byte 0. |
//! | Tabs | Only inside single- or double-quoted scalars. | A tab anywhere else: indentation, after `key:`, before `#`, inside comments, plain scalars, or block scalars. |
//! | Documents | One document. Leading comments or blank lines, then an optional `---` alone on its line (with optional trailing comment). | `...`, a second `---`, non-comment content after `---`, `%` directives. |
//! | Empty input | None. | Empty, blank-only, comment-only, or `---`-only input. |
//! | Block maps | `key: value`, or `key:` followed by a deeper block. All sibling keys of one map sit at the same column. | A sibling at another column. A line deeper than a scalar entry. |
//! | Block lists | `- item` deeper than its key, or at the key's column (indentless). `- - x`. `- k: v`. | An item at another column than its siblings. |
//! | Keys | Single-line plain or quoted scalars; plain keys follow the string scalar rule. | Empty keys, flow collection keys, `?` explicit keys, `<<` merge keys. Duplicate keys after unquoting, in block and flow maps. |
//! | Empty value | `key:` with no deeper block produces `Null`. | Typed getters decide where `Null` is permitted. |
//! | Flow | `[a, b]` and `{k: v}` on one line, nested. Quoted flow keys allow `"k":v`; plain flow keys require space/`,`/`}` after `:`. | Any line break inside, empty items (`[a,,b]`, `[,a]`), trailing commas (`[a,]`, `{a: 1,}`), implicit maps in sequences (`[k: v]`), colons inside plain flow scalars, and anything other than a `#` comment after the close. |
//! | Double quotes | `\" \\ \/ \b \f \n \r \t \uXXXX`. | Any other escape (`\0`, `\x`, `\a`, `\v`, `\e`, `\N`, `\_`, `\L`, `\P`, `\U`, etc.), `\u0000`, surrogates `D800–DFFF` (including pairs), forbidden control/separator escapes, line breaks, missing or escaped closing quote, non-comment text after closing quote. |
//! | Single quotes | `''` literal single-quote escape. | Line breaks, missing closing quote, non-comment text after closing quote. |
//! | Plain scalars | One line, ended by ` #` or end of line, trailing spaces trimmed. | First character from `` - ? : , [ ] { } # & * ! \| > ' " % @ ` `` (`-` followed by non-space is allowed). `: ` inside or trailing `:` in a plain scalar. Multi-line plain scalars. |
//! | Block scalars | `\|` and `>` with optional chomping indicator (`-`, `+`), always decoded as string scalars. | Explicit indentation digits (`\|2`), non-comment trailing text on header line, tabs anywhere in the block scalar, or non-string decode. |
//! | Other YAML | None. | Anchors (`&`), aliases (`*`), tags (`!`). |
//! | Limits | Nesting depth up to `Limits.max_depth` (default 32; block and flow levels counted together). Input size up to `Limits.max_bytes` (default 4 MiB). | Anything over either limit. |

const std = @import("std");

pub const json = @import("qs_json.zig");

const Allocator = std.mem.Allocator;

pub const MAX_DEPTH: usize = 32;
pub const DEFAULT_MAX_BYTES: usize = 4 * 1024 * 1024;

pub const Limits = struct {
    max_bytes: usize = DEFAULT_MAX_BYTES,
    max_depth: usize = MAX_DEPTH,
};

pub const Span = struct {
    line: usize = 1,
    col: usize = 1,
    /// For a key: the last line of its value, without the comments and blank lines after it.
    end_line: usize = 0,
};

pub const Diagnostic = struct {
    line: usize = 0,
    col: usize = 0,
    key_buf: [128]u8 = undefined,
    key_len: usize = 0,
    has_key: bool = false,
    detail: []const u8 = "",

    /// Returns the diagnostic key copied into inline storage so it outlives the parse
    /// and never dangles when an error path frees a parsed key string.
    pub fn keyName(self: *const Diagnostic) ?[]const u8 {
        if (!self.has_key) return null;
        return self.key_buf[0..self.key_len];
    }
};

pub const Error = error{
    InvalidYaml,
    InvalidIndentation,
    TabForbidden,
    DuplicateKey,
    MaxDepthExceeded,
    MaxBytesExceeded,
    UnterminatedString,
    InvalidEscape,
    InvalidUtf8,
    ForbiddenCharacter,
    EmptyDocument,
    MultipleDocuments,
    UnknownKey,
    MissingKey,
    UnexpectedNull,
    TypeMismatch,
    IntegerOverflow,
    UnrepresentableScalar,
    OutOfMemory,
};

pub const ScalarStyle = enum {
    plain,
    single,
    double,
    literal,
    folded,

    pub fn isQuotedOrBlock(self: ScalarStyle) bool {
        return self != .plain;
    }
};

pub const Scalar = struct {
    text: []u8,
    style: ScalarStyle,
    line: usize,
    col: usize,

    pub fn deinit(self: *Scalar, a: Allocator) void {
        a.free(self.text);
    }
};

pub const List = struct {
    items: std.ArrayListUnmanaged(Node) = .empty,
    line: usize = 1,
    col: usize = 1,

    pub fn deinit(self: *List, a: Allocator) void {
        for (self.items.items) |*item| item.deinit(a);
        self.items.deinit(a);
    }
};

pub const Map = struct {
    entries: std.StringArrayHashMapUnmanaged(Node) = .empty,
    key_spans: std.ArrayListUnmanaged(Span) = .empty,
    line: usize = 1,
    col: usize = 1,
    /// Written as `{...}` on one line.
    flow: bool = false,

    pub fn deinit(self: *Map, a: Allocator) void {
        var it = self.entries.iterator();
        while (it.next()) |kv| {
            a.free(kv.key_ptr.*);
            kv.value_ptr.deinit(a);
        }
        self.entries.deinit(a);
        self.key_spans.deinit(a);
    }

    pub fn count(self: *const Map) usize {
        return self.entries.count();
    }

    pub fn get(self: *const Map, key: []const u8) ?*const Node {
        return self.entries.getPtr(key);
    }

    pub fn contains(self: *const Map, key: []const u8) bool {
        return self.entries.contains(key);
    }

    pub fn keySpanAt(self: *const Map, idx: usize) Span {
        if (idx < self.key_spans.items.len) return self.key_spans.items[idx];
        return .{ .line = self.line, .col = self.col };
    }

    /// Closed key set check: refuses any key not in `allowed`, populating `diag` with
    /// the unknown key's line, column, and name.
    pub fn expectOnly(self: *const Map, allowed: []const []const u8, diag: ?*Diagnostic) Error!void {
        const keys = self.entries.keys();
        for (keys, 0..) |k, i| {
            var found = false;
            for (allowed) |ok| {
                if (std.mem.eql(u8, k, ok)) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                const sp = self.keySpanAt(i);
                setDiag(diag, sp.line, sp.col, k, "unknown key");
                return Error.UnknownKey;
            }
        }
    }

    // ── Three-state typed getters (N1) ───────────────────────────────────────
    // - `get*`:         key required, null refused
    // - `getOptional*`: key may be absent, null refused
    // - `getNullable*`: key required, null allowed
    // - `getOptionalNullable*`: key may be absent, null allowed

    pub fn getString(self: *const Map, key: []const u8, diag: ?*Diagnostic) Error![]const u8 {
        const node = self.entries.getPtr(key) orelse {
            setDiag(diag, self.line, self.col, key, "missing required key");
            return Error.MissingKey;
        };
        return node.asString(key, diag);
    }

    pub fn getOptionalString(self: *const Map, key: []const u8, diag: ?*Diagnostic) Error!?[]const u8 {
        const node = self.entries.getPtr(key) orelse return null;
        return try node.asString(key, diag);
    }

    pub fn getNullableString(self: *const Map, key: []const u8, diag: ?*Diagnostic) Error!?[]const u8 {
        const node = self.entries.getPtr(key) orelse {
            setDiag(diag, self.line, self.col, key, "missing required key");
            return Error.MissingKey;
        };
        if (node.isNull()) return null;
        return try node.asString(key, diag);
    }

    pub fn getOptionalNullableString(self: *const Map, key: []const u8, diag: ?*Diagnostic) Error!?[]const u8 {
        const node = self.entries.getPtr(key) orelse return null;
        if (node.isNull()) return null;
        return try node.asString(key, diag);
    }

    pub fn getInt(self: *const Map, comptime T: type, key: []const u8, diag: ?*Diagnostic) Error!T {
        const node = self.entries.getPtr(key) orelse {
            setDiag(diag, self.line, self.col, key, "missing required key");
            return Error.MissingKey;
        };
        return node.asInt(T, key, diag);
    }

    pub fn getOptionalInt(self: *const Map, comptime T: type, key: []const u8, diag: ?*Diagnostic) Error!?T {
        const node = self.entries.getPtr(key) orelse return null;
        return try node.asInt(T, key, diag);
    }

    pub fn getNullableInt(self: *const Map, comptime T: type, key: []const u8, diag: ?*Diagnostic) Error!?T {
        const node = self.entries.getPtr(key) orelse {
            setDiag(diag, self.line, self.col, key, "missing required key");
            return Error.MissingKey;
        };
        if (node.isNull()) return null;
        return try node.asInt(T, key, diag);
    }

    pub fn getBool(self: *const Map, key: []const u8, diag: ?*Diagnostic) Error!bool {
        const node = self.entries.getPtr(key) orelse {
            setDiag(diag, self.line, self.col, key, "missing required key");
            return Error.MissingKey;
        };
        return node.asBool(key, diag);
    }

    pub fn getOptionalBool(self: *const Map, key: []const u8, diag: ?*Diagnostic) Error!?bool {
        const node = self.entries.getPtr(key) orelse return null;
        return try node.asBool(key, diag);
    }

    pub fn getNullableBool(self: *const Map, key: []const u8, diag: ?*Diagnostic) Error!?bool {
        const node = self.entries.getPtr(key) orelse {
            setDiag(diag, self.line, self.col, key, "missing required key");
            return Error.MissingKey;
        };
        if (node.isNull()) return null;
        return try node.asBool(key, diag);
    }

    pub fn getMap(self: *const Map, key: []const u8, diag: ?*Diagnostic) Error!*const Map {
        const node = self.entries.getPtr(key) orelse {
            setDiag(diag, self.line, self.col, key, "missing required key");
            return Error.MissingKey;
        };
        return node.asMap(key, diag);
    }

    pub fn getOptionalMap(self: *const Map, key: []const u8, diag: ?*Diagnostic) Error!?*const Map {
        const node = self.entries.getPtr(key) orelse return null;
        return try node.asMap(key, diag);
    }

    pub fn getNullableMap(self: *const Map, key: []const u8, diag: ?*Diagnostic) Error!?*const Map {
        const node = self.entries.getPtr(key) orelse {
            setDiag(diag, self.line, self.col, key, "missing required key");
            return Error.MissingKey;
        };
        if (node.isNull()) return null;
        return try node.asMap(key, diag);
    }

    pub fn getList(self: *const Map, key: []const u8, diag: ?*Diagnostic) Error![]const Node {
        const node = self.entries.getPtr(key) orelse {
            setDiag(diag, self.line, self.col, key, "missing required key");
            return Error.MissingKey;
        };
        return node.asList(key, diag);
    }

    pub fn getOptionalList(self: *const Map, key: []const u8, diag: ?*Diagnostic) Error!?[]const Node {
        const node = self.entries.getPtr(key) orelse return null;
        return try node.asList(key, diag);
    }

    pub fn getNullableList(self: *const Map, key: []const u8, diag: ?*Diagnostic) Error!?[]const Node {
        const node = self.entries.getPtr(key) orelse {
            setDiag(diag, self.line, self.col, key, "missing required key");
            return Error.MissingKey;
        };
        if (node.isNull()) return null;
        return try node.asList(key, diag);
    }

    fn putOwnedUnique(self: *Map, a: Allocator, key: []u8, key_span: Span, val: Node) Error!void {
        if (self.entries.contains(key)) return Error.DuplicateKey;
        try self.entries.ensureUnusedCapacity(a, 1);
        try self.key_spans.ensureUnusedCapacity(a, 1);
        self.entries.putAssumeCapacityNoClobber(key, val);
        self.key_spans.appendAssumeCapacity(key_span);
    }
};

pub const Node = union(enum) {
    null_: Span,
    scalar: Scalar,
    list: List,
    map: Map,

    pub fn deinit(self: *Node, a: Allocator) void {
        switch (self.*) {
            .null_ => {},
            .scalar => |*sc| sc.deinit(a),
            .list => |*l| l.deinit(a),
            .map => |*m| m.deinit(a),
        }
    }

    pub fn span(self: *const Node) Span {
        return switch (self.*) {
            .null_ => |sp| sp,
            .scalar => |sc| .{ .line = sc.line, .col = sc.col },
            .list => |l| .{ .line = l.line, .col = l.col },
            .map => |m| .{ .line = m.line, .col = m.col },
        };
    }

    /// True if empty (`Null` node) or plain scalar `null` or `~`.
    pub fn isNull(self: *const Node) bool {
        return switch (self.*) {
            .null_ => true,
            .scalar => |sc| sc.style == .plain and (std.mem.eql(u8, sc.text, "null") or std.mem.eql(u8, sc.text, "~")),
            else => false,
        };
    }

    pub fn asString(self: *const Node, key: ?[]const u8, diag: ?*Diagnostic) Error![]const u8 {
        if (self.isNull()) {
            const sp = self.span();
            setDiag(diag, sp.line, sp.col, key, "unexpected null for string");
            return Error.UnexpectedNull;
        }
        switch (self.*) {
            .scalar => |sc| {
                if (sc.style == .plain and isTypedPlainScalar(sc.text)) {
                    setDiag(diag, sc.line, sc.col, key, "typed plain scalar must be quoted in string field");
                    return Error.TypeMismatch;
                }
                return sc.text;
            },
            else => {
                const sp = self.span();
                setDiag(diag, sp.line, sp.col, key, "expected string scalar");
                return Error.TypeMismatch;
            },
        }
    }

    pub fn asInt(self: *const Node, comptime T: type, key: ?[]const u8, diag: ?*Diagnostic) Error!T {
        if (self.isNull()) {
            const sp = self.span();
            setDiag(diag, sp.line, sp.col, key, "unexpected null for integer");
            return Error.UnexpectedNull;
        }
        switch (self.*) {
            .scalar => |sc| {
                if (sc.style != .plain or !isStrictNonNegInt(sc.text)) {
                    setDiag(diag, sc.line, sc.col, key, "expected plain non-negative ASCII integer");
                    return Error.TypeMismatch;
                }
                return std.fmt.parseInt(T, sc.text, 10) catch {
                    setDiag(diag, sc.line, sc.col, key, "integer out of range");
                    return Error.IntegerOverflow;
                };
            },
            else => {
                const sp = self.span();
                setDiag(diag, sp.line, sp.col, key, "expected integer scalar");
                return Error.TypeMismatch;
            },
        }
    }

    pub fn asBool(self: *const Node, key: ?[]const u8, diag: ?*Diagnostic) Error!bool {
        if (self.isNull()) {
            const sp = self.span();
            setDiag(diag, sp.line, sp.col, key, "unexpected null for boolean");
            return Error.UnexpectedNull;
        }
        switch (self.*) {
            .scalar => |sc| {
                if (sc.style == .plain) {
                    if (std.mem.eql(u8, sc.text, "true")) return true;
                    if (std.mem.eql(u8, sc.text, "false")) return false;
                }
                setDiag(diag, sc.line, sc.col, key, "expected plain boolean true or false");
                return Error.TypeMismatch;
            },
            else => {
                const sp = self.span();
                setDiag(diag, sp.line, sp.col, key, "expected boolean scalar");
                return Error.TypeMismatch;
            },
        }
    }

    pub fn asMap(self: *const Node, key: ?[]const u8, diag: ?*Diagnostic) Error!*const Map {
        if (self.isNull()) {
            const sp = self.span();
            setDiag(diag, sp.line, sp.col, key, "unexpected null for map");
            return Error.UnexpectedNull;
        }
        return switch (self.*) {
            .map => |*m| m,
            else => {
                const sp = self.span();
                setDiag(diag, sp.line, sp.col, key, "expected mapping");
                return Error.TypeMismatch;
            },
        };
    }

    pub fn asList(self: *const Node, key: ?[]const u8, diag: ?*Diagnostic) Error![]const Node {
        if (self.isNull()) {
            const sp = self.span();
            setDiag(diag, sp.line, sp.col, key, "unexpected null for list");
            return Error.UnexpectedNull;
        }
        return switch (self.*) {
            .list => |*l| l.items.items,
            else => {
                const sp = self.span();
                setDiag(diag, sp.line, sp.col, key, "expected sequence");
                return Error.TypeMismatch;
            },
        };
    }
};

pub const Document = struct {
    allocator: Allocator,
    root: Node,

    pub fn deinit(self: *Document) void {
        self.root.deinit(self.allocator);
    }

    pub fn asMap(self: *const Document, diag: ?*Diagnostic) Error!*const Map {
        return self.root.asMap(null, diag);
    }
};

fn setDiag(diag: ?*Diagnostic, line: usize, col: usize, key: ?[]const u8, detail: []const u8) void {
    if (diag) |d| {
        d.line = line;
        d.col = col;
        d.detail = detail;
        if (key) |k| {
            const n = @min(k.len, d.key_buf.len);
            @memcpy(d.key_buf[0..n], k[0..n]);
            d.key_len = n;
            d.has_key = true;
        } else {
            d.key_len = 0;
            d.has_key = false;
        }
    }
}

// ── Section 4 Scalar Classification (aligned with YAML 1.1 / 1.2 core + Psych) ──

/// Strict unsigned integer grammar (Section 4): plain ASCII digits only,
/// no sign, no leading zero (except `"0"`), no `_`.
pub fn isStrictNonNegInt(s: []const u8) bool {
    if (s.len == 0) return false;
    if (s.len > 1 and s[0] == '0') return false;
    for (s) |c| {
        if (c < '0' or c > '9') return false;
    }
    return true;
}

fn isAsciiDigit(c: u8) bool {
    return c >= '0' and c <= '9';
}

fn isHexDigit(c: u8) bool {
    return (c >= '0' and c <= '9') or (c >= 'a' and c <= 'f') or (c >= 'A' and c <= 'F');
}

fn isOctDigit(c: u8) bool {
    return c >= '0' and c <= '7';
}

fn nextNonSep(s: []const u8, i: *usize) ?u8 {
    while (i.* < s.len) {
        const c = s[i.*];
        i.* += 1;
        if (c != ',' and c != '_') return c;
    }
    return null;
}

/// Matches YAML 1.1 / 1.2 integers AND `Psych::ScalarScanner#parse_int(s.gsub(/[,_]/, ''))`,
/// where commas/underscores may appear anywhere (e.g. `0,,x10`, `0_x10`, `,123`, `-,123`, `+,0x10`).
fn isPsychOrYamlInt(s: []const u8) bool {
    if (s.len == 0 or s[0] == '_') return false;
    var i: usize = 0;
    var c0 = nextNonSep(s, &i) orelse return false;
    if (c0 == '+' or c0 == '-') {
        c0 = nextNonSep(s, &i) orelse return false;
    }
    if (!isAsciiDigit(c0)) return false;
    if (c0 == '0') {
        const c1 = nextNonSep(s, &i) orelse return true;
        if (c1 == 'x' or c1 == 'X') {
            var has_digit = false;
            while (nextNonSep(s, &i)) |c| {
                if (!isHexDigit(c)) return false;
                has_digit = true;
            }
            return has_digit;
        }
        if (c1 == 'o' or c1 == 'O') {
            var has_digit = false;
            while (nextNonSep(s, &i)) |c| {
                if (!isOctDigit(c)) return false;
                has_digit = true;
            }
            return has_digit;
        }
        if (c1 == 'b' or c1 == 'B') {
            var has_digit = false;
            while (nextNonSep(s, &i)) |c| {
                if (c != '0' and c != '1') return false;
                has_digit = true;
            }
            return has_digit;
        }
        if (!isAsciiDigit(c1)) return false;
    }
    while (nextNonSep(s, &i)) |c| {
        if (!isAsciiDigit(c)) return false;
    }
    return true;
}

fn isSexagesimal(body: []const u8) bool {
    // [0-9][0-9_,]*(:[0-5]?[0-9])+(\.[0-9_,]*)?
    if (body.len == 0 or !isAsciiDigit(body[0])) return false;
    var i: usize = 0;
    while (i < body.len and (isAsciiDigit(body[i]) or body[i] == '_' or body[i] == ',')) : (i += 1) {}
    if (i >= body.len or body[i] != ':') return false;
    var colon_count: usize = 0;
    while (i < body.len and body[i] == ':') {
        colon_count += 1;
        i += 1;
        if (i >= body.len or !isAsciiDigit(body[i])) return false;
        const d0 = body[i];
        i += 1;
        if (i < body.len and isAsciiDigit(body[i])) {
            if (d0 > '5') return false;
            i += 1;
        }
    }
    if (colon_count == 0) return false;
    if (i == body.len) return true;
    if (body[i] == '.') {
        i += 1;
        while (i < body.len) : (i += 1) {
            if (!isAsciiDigit(body[i]) and body[i] != '_' and body[i] != ',') return false;
        }
        return true;
    }
    return false;
}

fn isDecimalFloat(body: []const u8) bool {
    // Matches YAML 1.1 / 1.2 / Psych floats:
    //   1.5, .5, 1., 1e3, 1.5e-3, 1_000.5, 1,000.5, .5e+2
    // Does NOT match semver like 0.6.0 (two dots).
    if (body.len == 0) return false;
    var i: usize = 0;
    var has_int_digits = false;
    while (i < body.len and (isAsciiDigit(body[i]) or body[i] == '_' or body[i] == ',')) : (i += 1) {
        if (isAsciiDigit(body[i])) has_int_digits = true;
    }
    var has_dot = false;
    var has_frac_digits = false;
    if (i < body.len and body[i] == '.') {
        has_dot = true;
        i += 1;
        while (i < body.len and (isAsciiDigit(body[i]) or body[i] == '_' or body[i] == ',')) : (i += 1) {
            if (isAsciiDigit(body[i])) has_frac_digits = true;
        }
    }
    var has_exp = false;
    if (i < body.len and (body[i] == 'e' or body[i] == 'E')) {
        has_exp = true;
        i += 1;
        if (i < body.len and (body[i] == '+' or body[i] == '-')) i += 1;
        var has_exp_digits = false;
        while (i < body.len and isAsciiDigit(body[i])) : (i += 1) {
            has_exp_digits = true;
        }
        if (!has_exp_digits) return false;
    }
    if (i != body.len) return false;
    if (!has_int_digits and !has_frac_digits) return false;
    return has_dot or has_exp;
}

fn isYamlTimestamp(s: []const u8) bool {
    // YAML 1.1 / Psych timestamp: (-)?YYYY-MM-DD (or YYYY-M-D) optionally followed by
    // ([Tt]|\s+)HH:MM:SS(.frac)?(\s*(Z|[+-]HH(:?MM)?))?
    var i: usize = 0;
    var has_neg_year = false;
    if (s.len > 0 and s[0] == '-') {
        has_neg_year = true;
        i = 1;
    }
    if (s.len - i < 8) return false;
    for (s[i .. i + 4]) |c| if (!isAsciiDigit(c)) return false;
    i += 4;
    if (s[i] != '-') return false;
    i += 1;
    // Month: 1-2 digits
    if (i >= s.len or !isAsciiDigit(s[i])) return false;
    i += 1;
    if (i < s.len and isAsciiDigit(s[i])) i += 1;
    if (i >= s.len or s[i] != '-') return false;
    i += 1;
    // Day: 1-2 digits
    if (i >= s.len or !isAsciiDigit(s[i])) return false;
    i += 1;
    if (i < s.len and isAsciiDigit(s[i])) i += 1;
    if (i == s.len) return !has_neg_year;
    // Optional time part
    if (s[i] != 'T' and s[i] != 't' and s[i] != ' ' and s[i] != '\t') return false;
    while (i < s.len and (s[i] == ' ' or s[i] == '\t')) : (i += 1) {}
    if (i < s.len and (s[i] == 'T' or s[i] == 't')) i += 1;
    // Hour: 1-2 digits
    if (i >= s.len or !isAsciiDigit(s[i])) return false;
    i += 1;
    if (i < s.len and isAsciiDigit(s[i])) i += 1;
    if (i >= s.len or s[i] != ':') return false;
    i += 1;
    // Minute: 2 digits
    if (i + 2 > s.len or !isAsciiDigit(s[i]) or !isAsciiDigit(s[i + 1])) return false;
    i += 2;
    if (i >= s.len or s[i] != ':') return false;
    i += 1;
    // Second: 2 digits
    if (i + 2 > s.len or !isAsciiDigit(s[i]) or !isAsciiDigit(s[i + 1])) return false;
    i += 2;
    if (i < s.len and s[i] == '.') {
        i += 1;
        while (i < s.len and isAsciiDigit(s[i])) : (i += 1) {}
    }
    while (i < s.len and (s[i] == ' ' or s[i] == '\t')) : (i += 1) {}
    if (i == s.len) return true;
    if (s[i] == 'Z' or s[i] == 'z') return i + 1 == s.len;
    if (s[i] == '+' or s[i] == '-') {
        const rem = s[i + 1 ..];
        if (std.mem.indexOfScalar(u8, rem, ':')) |colon| {
            if (colon < 1 or colon > 2) return false;
            if (rem.len - colon - 1 != 2) return false;
            for (rem[0..colon]) |c| if (!isAsciiDigit(c)) return false;
            return isAsciiDigit(rem[colon + 1]) and isAsciiDigit(rem[colon + 2]);
        }
        // [-+]\d{1,2}(?:\d\d)? -> 1..4 ASCII digits without colon (e.g. +5, +05, +530, +0530)
        if (rem.len < 1 or rem.len > 4) return false;
        for (rem) |c| if (!isAsciiDigit(c)) return false;
        return true;
    }
    return false;
}

/// Returns true if YAML 1.1, YAML 1.2 core schema, or `Psych::ScalarScanner#tokenize`
/// resolves `s` to a non-string (null, bool, int, float, timestamp, symbol, `<<`, `=`).
/// Any plain scalar matching this is refused in string fields and as a plain map key,
/// and is quoted by `writeScalar`.
pub fn isTypedPlainScalar(s: []const u8) bool {
    if (s.len == 0) return true;
    // Merge / default indicators
    if (std.mem.eql(u8, s, "<<") or std.mem.eql(u8, s, "=")) return true;
    // Ruby Psych tokenizes plain scalars matching `^:.` (e.g. `:foo`, `:1`) as Symbol.
    if (s.len >= 2 and s[0] == ':') return true;
    // Nulls and booleans (YAML 1.1 + 1.2 core, case-insensitive)
    const keywords = [_][]const u8{
        "null", "~", "true", "false", "yes", "no", "on", "off", "y", "n",
    };
    for (keywords) |kw| {
        if (std.ascii.eqlIgnoreCase(s, kw)) return true;
    }
    // Integers (decimal, octal, hex, binary, with commas/underscores anywhere as Psych strips them)
    if (isPsychOrYamlInt(s)) return true;
    // Optional leading sign for remaining numeric literals
    var body = s;
    if (body[0] == '+' or body[0] == '-') {
        body = body[1..];
        if (body.len == 0) return false;
    }
    if (std.ascii.eqlIgnoreCase(body, ".inf") or std.ascii.eqlIgnoreCase(body, ".nan")) return true;
    // Sexagesimal (1:30, 1:30:45, 1:30.5)
    if (isSexagesimal(body)) return true;
    // Floats (1.5, .5, 1., 1e3, 1.5e-3)
    if (isDecimalFloat(body)) return true;
    // Timestamps (2024-01-01, 2024-01-01T00:00:00Z, -2024-01-01T00:00:00+0530)
    if (isYamlTimestamp(s)) return true;
    return false;
}

// ── UTF-8 & Escape Decoding ──────────────────────────────────────────────────

fn isForbiddenCodepoint(cp: u21) bool {
    if (cp == 0x0000) return true;
    if (cp < 0x20 and cp != '\n' and cp != '\r' and cp != '\t' and cp != 0x08 and cp != 0x0C) return true;
    if (cp == 0x7F) return true;
    if (cp >= 0x80 and cp <= 0x9F) return true; // C1 controls incl. NEL U+0085
    if (cp == 0x2028 or cp == 0x2029) return true; // LS / PS
    if (cp >= 0xD800 and cp <= 0xDFFF) return true; // surrogates
    if (cp == 0xFEFF) return true; // mid-stream BOM
    return false;
}

fn validateInputBytes(bytes: []const u8, limits: Limits, diag: ?*Diagnostic) Error![]const u8 {
    if (bytes.len > limits.max_bytes) {
        setDiag(diag, 1, 1, null, "input exceeds max_bytes limit");
        return Error.MaxBytesExceeded;
    }
    var body = bytes;
    if (body.len >= 3 and body[0] == 0xEF and body[1] == 0xBB and body[2] == 0xBF) {
        body = body[3..];
    }

    var line: usize = 1;
    var col: usize = 1;
    var i: usize = 0;
    while (i < body.len) {
        const b = body[i];
        if (b < 0x80) {
            if (b == '\n') {
                line += 1;
                col = 1;
                i += 1;
                continue;
            }
            if (b == '\r') {
                if (i + 1 >= body.len or body[i + 1] != '\n') {
                    setDiag(diag, line, col, null, "lone CR is forbidden");
                    return Error.ForbiddenCharacter;
                }
                col += 1;
                i += 1;
                continue;
            }
            if (b == '\t') {
                // Allowed only inside quoted scalars (checked during lexing).
                col += 1;
                i += 1;
                continue;
            }
            if (b < 0x20 or b == 0x7F) {
                setDiag(diag, line, col, null, "forbidden control byte");
                return Error.ForbiddenCharacter;
            }
            col += 1;
            i += 1;
            continue;
        }
        const seq_len = std.unicode.utf8ByteSequenceLength(b) catch {
            setDiag(diag, line, col, null, "invalid UTF-8 lead byte");
            return Error.InvalidUtf8;
        };
        if (i + seq_len > body.len) {
            setDiag(diag, line, col, null, "truncated UTF-8 sequence");
            return Error.InvalidUtf8;
        }
        const cp = std.unicode.utf8Decode(body[i .. i + seq_len]) catch {
            setDiag(diag, line, col, null, "invalid UTF-8 sequence");
            return Error.InvalidUtf8;
        };
        if (isForbiddenCodepoint(cp)) {
            setDiag(diag, line, col, null, "forbidden Unicode control/separator/BOM");
            return Error.ForbiddenCharacter;
        }
        col += seq_len;
        i += seq_len;
    }
    return body;
}

fn appendUtf8(a: Allocator, out: *std.ArrayListUnmanaged(u8), cp: u21) Error!void {
    var buf: [4]u8 = undefined;
    const n = std.unicode.utf8Encode(cp, &buf) catch return Error.InvalidEscape;
    try out.appendSlice(a, buf[0..n]);
}

fn parseHex4(s: []const u8) ?u16 {
    if (s.len < 4) return null;
    var acc: u16 = 0;
    for (s[0..4]) |c| {
        const nibble: u16 = switch (c) {
            '0'...'9' => c - '0',
            'a'...'f' => c - 'a' + 10,
            'A'...'F' => c - 'A' + 10,
            else => return null,
        };
        acc = (acc << 4) | nibble;
    }
    return acc;
}

const DecodedString = struct {
    slice: []u8,
    next_pos: usize,
};

fn decodeDoubleQuotedAt(a: Allocator, src: []const u8, start_pos: usize, line: usize, base_col: usize, diag: ?*Diagnostic) Error!DecodedString {
    if (start_pos >= src.len or src[start_pos] != '"') {
        setDiag(diag, line, base_col, null, "expected double quote");
        return Error.InvalidYaml;
    }
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(a);

    var i: usize = start_pos + 1;
    while (i < src.len) {
        const ch = src[i];
        if (ch == '"') {
            const owned = try out.toOwnedSlice(a);
            return .{ .slice = owned, .next_pos = i + 1 };
        }
        if (ch == '\n' or ch == '\r') {
            setDiag(diag, line, base_col + (i - start_pos), null, "line break inside double-quoted string");
            return Error.UnterminatedString;
        }
        if (ch == '\\') {
            const esc_col = base_col + (i - start_pos);
            i += 1;
            if (i >= src.len) {
                setDiag(diag, line, esc_col, null, "unterminated escape in double-quoted string");
                return Error.UnterminatedString;
            }
            switch (src[i]) {
                'n' => {
                    try out.append(a, '\n');
                    i += 1;
                },
                'r' => {
                    try out.append(a, '\r');
                    i += 1;
                },
                't' => {
                    try out.append(a, '\t');
                    i += 1;
                },
                'b' => {
                    try out.append(a, 0x08);
                    i += 1;
                },
                'f' => {
                    try out.append(a, 0x0C);
                    i += 1;
                },
                '"' => {
                    try out.append(a, '"');
                    i += 1;
                },
                '\\' => {
                    try out.append(a, '\\');
                    i += 1;
                },
                '/' => {
                    try out.append(a, '/');
                    i += 1;
                },
                'u' => {
                    if (i + 5 > src.len) {
                        setDiag(diag, line, esc_col, null, "truncated \\uXXXX escape");
                        return Error.InvalidEscape;
                    }
                    const unit = parseHex4(src[i + 1 .. i + 5]) orelse {
                        setDiag(diag, line, esc_col, null, "invalid hex in \\uXXXX escape");
                        return Error.InvalidEscape;
                    };
                    i += 5;
                    const cp: u21 = @as(u21, unit);
                    if (cp >= 0xD800 and cp <= 0xDFFF) {
                        setDiag(diag, line, esc_col, null, "UTF-16 surrogate escapes are forbidden");
                        return Error.InvalidEscape;
                    }
                    if (isForbiddenCodepoint(cp)) {
                        setDiag(diag, line, esc_col, null, "forbidden control/separator codepoint in \\uXXXX escape");
                        return Error.InvalidEscape;
                    }
                    try appendUtf8(a, &out, cp);
                },
                else => {
                    setDiag(diag, line, esc_col, null, "unsupported escape sequence");
                    return Error.InvalidEscape;
                },
            }
        } else {
            try out.append(a, ch);
            i += 1;
        }
    }
    setDiag(diag, line, base_col, null, "unterminated double-quoted string");
    return Error.UnterminatedString;
}

fn decodeSingleQuotedAt(a: Allocator, src: []const u8, start_pos: usize, line: usize, base_col: usize, diag: ?*Diagnostic) Error!DecodedString {
    if (start_pos >= src.len or src[start_pos] != '\'') {
        setDiag(diag, line, base_col, null, "expected single quote");
        return Error.InvalidYaml;
    }
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(a);

    var i: usize = start_pos + 1;
    while (i < src.len) {
        const ch = src[i];
        if (ch == '\'') {
            if (i + 1 < src.len and src[i + 1] == '\'') {
                try out.append(a, '\'');
                i += 2;
                continue;
            }
            const owned = try out.toOwnedSlice(a);
            return .{ .slice = owned, .next_pos = i + 1 };
        }
        if (ch == '\n' or ch == '\r') {
            setDiag(diag, line, base_col + (i - start_pos), null, "line break inside single-quoted string");
            return Error.UnterminatedString;
        }
        try out.append(a, ch);
        i += 1;
    }
    setDiag(diag, line, base_col, null, "unterminated single-quoted string");
    return Error.UnterminatedString;
}

// ── Plain Scalar & Block Comment Rules ───────────────────────────────────────

fn isForbiddenPlainStart(s: []const u8) bool {
    if (s.len == 0) return true;
    return switch (s[0]) {
        '-' => s.len == 1 or s[1] == ' ' or s[1] == '\t',
        '?', ':', ',', '[', ']', '{', '}', '#', '&', '*', '!', '|', '>', '\'', '"', '%', '@', '`' => true,
        else => false,
    };
}

fn isPlainCommentAt(s: []const u8, idx: usize) bool {
    return s[idx] == '#' and (idx == 0 or s[idx - 1] == ' ');
}

const PlainStop = enum {
    /// Stop only at a plain ` #` comment or end of slice (plain scalar values, block map keys).
    comment_only,
    /// Stop at a block mapping separator (`:` followed by EOL, `' '`, or `'\t'`) or a plain ` #` comment.
    block_mapping_colon,
    /// Stop at flow value delimiters (`,`, `]`, `}`, `\n`, `\r`) or a plain ` #` comment.
    flow_value,
    /// Stop at flow key delimiters (`:`, `,`, `]`, `}`, `\n`, `\r`) or a plain ` #` comment.
    flow_key,
};

const PlainScan = struct {
    /// Prefix of `raw` before the stop delimiter or plain ` #` comment (not right-trimmed).
    prefix: []const u8,
    /// Byte index in `raw` where scanning stopped.
    end_pos: usize,
    /// True iff scanning stopped at a plain ` #` (or leading `#`) comment boundary.
    hit_comment: bool,
};

/// Single owner of the plain-scalar comment boundary (` #` or leading `#`) and
/// no-tab-outside-quotes scanning rule, shared by block mapping-colon search,
/// block map keys, plain scalar values, flow map keys, and flow plain values.
fn scanPlain(
    raw: []const u8,
    mode: PlainStop,
    line: usize,
    base_col: usize,
    diag: ?*Diagnostic,
) Error!PlainScan {
    var i: usize = 0;
    while (i < raw.len) : (i += 1) {
        const ch = raw[i];
        if (ch == '\t') {
            setDiag(diag, line, base_col + i, null, "tab is forbidden outside quoted scalars");
            return Error.TabForbidden;
        }
        if (isPlainCommentAt(raw, i)) {
            // Once an unquoted `#` comment starts, the rest of the line is a comment
            // and cannot contain raw tabs anywhere.
            if (std.mem.indexOfScalar(u8, raw[i..], '\t')) |toff| {
                setDiag(diag, line, base_col + i + toff, null, "tab is forbidden outside quoted scalars");
                return Error.TabForbidden;
            }
            return .{ .prefix = raw[0..i], .end_pos = i, .hit_comment = true };
        }
        switch (mode) {
            .comment_only => {},
            .block_mapping_colon => {
                if (ch == ':' and (i + 1 == raw.len or raw[i + 1] == ' ' or raw[i + 1] == '\t')) {
                    return .{ .prefix = raw[0..i], .end_pos = i, .hit_comment = false };
                }
            },
            .flow_value => {
                if (ch == ',' or ch == ']' or ch == '}' or ch == '\n' or ch == '\r') {
                    return .{ .prefix = raw[0..i], .end_pos = i, .hit_comment = false };
                }
            },
            .flow_key => {
                if (ch == ':' or ch == ',' or ch == ']' or ch == '}' or ch == '\n' or ch == '\r') {
                    return .{ .prefix = raw[0..i], .end_pos = i, .hit_comment = false };
                }
            },
        }
    }
    return .{ .prefix = raw, .end_pos = raw.len, .hit_comment = false };
}

/// Characters that a plain scalar inside `[...]` or `{...}` may not hold. The parser and
/// `writeFlowScalar` both ask here.
fn isFlowIndicator(c: u8) bool {
    return switch (c) {
        ',', '[', ']', '{', '}', ':' => true,
        else => false,
    };
}

fn validatePlainScalar(s: []const u8, in_flow: bool, line: usize, col: usize, diag: ?*Diagnostic) Error!void {
    if (s.len == 0) {
        setDiag(diag, line, col, null, "empty plain scalar");
        return Error.InvalidYaml;
    }
    if (isForbiddenPlainStart(s)) {
        setDiag(diag, line, col, null, "plain scalar starts with forbidden indicator");
        return Error.InvalidYaml;
    }
    if (s[s.len - 1] == ':') {
        setDiag(diag, line, col + s.len - 1, null, "plain scalar cannot end with ':'");
        return Error.InvalidYaml;
    }
    for (s, 0..) |c, idx| {
        if (c == '\t') {
            setDiag(diag, line, col + idx, null, "tab is forbidden outside quoted scalars");
            return Error.TabForbidden;
        }
        if (isPlainCommentAt(s, idx)) {
            setDiag(diag, line, col + idx, null, "' #' comment is forbidden inside plain scalar");
            return Error.InvalidYaml;
        }
        if (c == ':' and idx + 1 < s.len and s[idx + 1] == ' ') {
            setDiag(diag, line, col + idx, null, "': ' is forbidden inside plain scalar");
            return Error.InvalidYaml;
        }
        if (in_flow and isFlowIndicator(c)) {
            setDiag(diag, line, col + idx, null, "flow indicator or ':' forbidden in flow plain scalar");
            return Error.InvalidYaml;
        }
    }
}

/// Checks trailing bytes after a quoted scalar or flow collection on a block line.
/// Allows only spaces and an optional `#` comment (preceded by a space, never a tab).
fn validateTrailingLine(rest: []const u8, line: usize, col: usize, diag: ?*Diagnostic) Error!void {
    var saw_space = false;
    for (rest, 0..) |c, idx| {
        if (c == ' ') {
            saw_space = true;
            continue;
        }
        if (c == '\t') {
            setDiag(diag, line, col + idx, null, "tab is forbidden outside quoted scalars");
            return Error.TabForbidden;
        }
        if (c == '#') {
            if (!saw_space) {
                setDiag(diag, line, col + idx, null, "comment after scalar must be preceded by space");
                return Error.InvalidYaml;
            }
            // Reject raw tabs inside comments too? Wait: comments are ignored by libyaml,
            // but §2 says "Tabs: Only inside quoted scalars. Refuse: A tab anywhere else".
            if (std.mem.indexOfScalar(u8, rest[idx..], '\t')) |toff| {
                setDiag(diag, line, col + idx + toff, null, "tab is forbidden outside quoted scalars");
                return Error.TabForbidden;
            }
            return;
        }
        setDiag(diag, line, col + idx, null, "unexpected trailing content");
        return Error.InvalidYaml;
    }
}

/// Strips a trailing ` #` comment from an unquoted plain scalar line and rejects
/// tabs outside quotes. Quotes do not begin mid-scalar in YAML plain scalars.
fn stripPlainCommentStrict(raw: []const u8, line: usize, base_col: usize, diag: ?*Diagnostic) Error![]const u8 {
    const scan = try scanPlain(raw, .comment_only, line, base_col, diag);
    return std.mem.trimEnd(u8, scan.prefix, " ");
}

fn leadingSpaces(s: []const u8, line: usize, base_col: usize, diag: ?*Diagnostic) Error!usize {
    var i: usize = 0;
    while (i < s.len) : (i += 1) {
        if (s[i] == ' ') continue;
        if (s[i] == '\t') {
            setDiag(diag, line, base_col + i, null, "tab is forbidden outside quoted scalars");
            return Error.TabForbidden;
        }
        break;
    }
    return i;
}

fn isSeqIndicator(s: []const u8) bool {
    if (s.len == 0 or s[0] != '-') return false;
    return s.len == 1 or s[1] == ' ';
}

/// Finds the mapping separator `:` on a single block line (respecting quoted keys,
/// stopping at unquoted ` #` comments, and refusing tabs outside quotes).
fn findMappingColon(s: []const u8, line: usize, base_col: usize, diag: ?*Diagnostic) Error!?usize {
    if (s.len == 0) return null;
    if (s[0] == '"') {
        var i: usize = 1;
        var esc = false;
        while (i < s.len) : (i += 1) {
            if (esc) {
                esc = false;
            } else if (s[i] == '\\') {
                esc = true;
            } else if (s[i] == '"') {
                const sp = try leadingSpaces(s[i + 1 ..], line, base_col + i + 1, diag);
                const j = i + 1 + sp;
                if (j < s.len and s[j] == ':') {
                    if (j + 1 < s.len and s[j + 1] == '\t') {
                        setDiag(diag, line, base_col + j + 1, null, "tab is forbidden after ':'");
                        return Error.TabForbidden;
                    }
                    if (j + 1 == s.len or s[j + 1] == ' ') return j;
                }
                return null;
            }
        }
        return null;
    }
    if (s[0] == '\'') {
        var i: usize = 1;
        while (i < s.len) : (i += 1) {
            if (s[i] == '\'') {
                if (i + 1 < s.len and s[i + 1] == '\'') {
                    i += 1;
                    continue;
                }
                const sp = try leadingSpaces(s[i + 1 ..], line, base_col + i + 1, diag);
                const j = i + 1 + sp;
                if (j < s.len and s[j] == ':') {
                    if (j + 1 < s.len and s[j + 1] == '\t') {
                        setDiag(diag, line, base_col + j + 1, null, "tab is forbidden after ':'");
                        return Error.TabForbidden;
                    }
                    if (j + 1 == s.len or s[j + 1] == ' ') return j;
                }
                return null;
            }
        }
        return null;
    }
    // Flow collections or block scalar indicators cannot be unquoted map keys.
    if (s[0] == '[' or s[0] == '{' or s[0] == '?' or s[0] == '|' or s[0] == '>' or s[0] == '&' or s[0] == '*' or s[0] == '!') {
        return null;
    }
    const scan = try scanPlain(s, .block_mapping_colon, line, base_col, diag);
    if (scan.hit_comment or scan.end_pos >= s.len) return null;
    const idx = scan.end_pos;
    if (idx == 0) return null;
    if (idx + 1 < s.len and s[idx + 1] == '\t') {
        setDiag(diag, line, base_col + idx + 1, null, "tab is forbidden after ':'");
        return Error.TabForbidden;
    }
    return idx;
}

fn parseScalarInline(a: Allocator, raw_in: []const u8, line: usize, col: usize, diag: ?*Diagnostic) Error!Node {
    if (raw_in.len == 0) return .{ .null_ = .{ .line = line, .col = col } };
    if (raw_in[0] == '"') {
        const dec = try decodeDoubleQuotedAt(a, raw_in, 0, line, col, diag);
        errdefer a.free(dec.slice);
        try validateTrailingLine(raw_in[dec.next_pos..], line, col + dec.next_pos, diag);
        return .{ .scalar = .{ .text = dec.slice, .style = .double, .line = line, .col = col } };
    }
    if (raw_in[0] == '\'') {
        const dec = try decodeSingleQuotedAt(a, raw_in, 0, line, col, diag);
        errdefer a.free(dec.slice);
        try validateTrailingLine(raw_in[dec.next_pos..], line, col + dec.next_pos, diag);
        return .{ .scalar = .{ .text = dec.slice, .style = .single, .line = line, .col = col } };
    }
    const clean = try stripPlainCommentStrict(raw_in, line, col, diag);
    try validatePlainScalar(clean, false, line, col, diag);
    return .{ .scalar = .{ .text = try a.dupe(u8, clean), .style = .plain, .line = line, .col = col } };
}

fn parseMapKeyScalar(a: Allocator, key_raw: []const u8, line: usize, col: usize, diag: ?*Diagnostic) Error![]u8 {
    const trimmed = std.mem.trimEnd(u8, key_raw, " ");
    if (trimmed.len == 0) {
        setDiag(diag, line, col, null, "empty map key");
        return Error.InvalidYaml;
    }
    if (trimmed[0] == '"') {
        const dec = try decodeDoubleQuotedAt(a, trimmed, 0, line, col, diag);
        errdefer a.free(dec.slice);
        if (dec.next_pos != trimmed.len) {
            setDiag(diag, line, col + dec.next_pos, null, "trailing text after quoted key");
            return Error.InvalidYaml;
        }
        return dec.slice;
    }
    if (trimmed[0] == '\'') {
        const dec = try decodeSingleQuotedAt(a, trimmed, 0, line, col, diag);
        errdefer a.free(dec.slice);
        if (dec.next_pos != trimmed.len) {
            setDiag(diag, line, col + dec.next_pos, null, "trailing text after quoted key");
            return Error.InvalidYaml;
        }
        return dec.slice;
    }
    const scan = try scanPlain(trimmed, .comment_only, line, col, diag);
    if (scan.hit_comment) {
        setDiag(diag, line, col + scan.end_pos, null, "comment is forbidden inside plain map key");
        return Error.InvalidYaml;
    }
    try validatePlainScalar(scan.prefix, false, line, col, diag);
    if (isTypedPlainScalar(scan.prefix)) {
        setDiag(diag, line, col, scan.prefix, "typed plain key must be quoted (N2)");
        return Error.InvalidYaml;
    }
    return a.dupe(u8, scan.prefix);
}

// ── Single-line Flow Parser (`[...]` / `{...}`) ──────────────────────────────

const FlowParser = struct {
    allocator: Allocator,
    src: []const u8, // single line slice (no LF/CR)
    pos: usize,
    line: usize,
    base_col: usize,
    max_depth: usize,
    diag: ?*Diagnostic,

    fn col(self: *const FlowParser) usize {
        return self.base_col + self.pos;
    }

    fn skipSpaces(self: *FlowParser) Error!void {
        while (self.pos < self.src.len) {
            const c = self.src[self.pos];
            if (c == ' ') {
                self.pos += 1;
                continue;
            }
            if (c == '\t') {
                setDiag(self.diag, self.line, self.col(), null, "tab is forbidden outside quoted scalars");
                return Error.TabForbidden;
            }
            if (c == '\n' or c == '\r') {
                setDiag(self.diag, self.line, self.col(), null, "multi-line flow collection is forbidden");
                return Error.InvalidYaml;
            }
            break;
        }
    }

    fn parseValue(self: *FlowParser, depth: usize) Error!Node {
        if (depth > self.max_depth) {
            setDiag(self.diag, self.line, self.col(), null, "nesting depth exceeded");
            return Error.MaxDepthExceeded;
        }
        try self.skipSpaces();
        if (self.pos >= self.src.len) {
            setDiag(self.diag, self.line, self.col(), null, "unexpected end of flow collection");
            return Error.InvalidYaml;
        }

        const start_col = self.col();
        const ch = self.src[self.pos];
        if (ch == '{') return self.parseFlowMap(depth);
        if (ch == '[') return self.parseFlowList(depth);
        if (ch == '"') {
            const dec = try decodeDoubleQuotedAt(self.allocator, self.src, self.pos, self.line, start_col, self.diag);
            self.pos = dec.next_pos;
            return .{ .scalar = .{ .text = dec.slice, .style = .double, .line = self.line, .col = start_col } };
        }
        if (ch == '\'') {
            const dec = try decodeSingleQuotedAt(self.allocator, self.src, self.pos, self.line, start_col, self.diag);
            self.pos = dec.next_pos;
            return .{ .scalar = .{ .text = dec.slice, .style = .single, .line = self.line, .col = start_col } };
        }
        const start = self.pos;
        const scan = try scanPlain(self.src[start..], .flow_value, self.line, start_col, self.diag);
        self.pos = start + scan.end_pos;
        if (self.pos < self.src.len and (self.src[self.pos] == '\n' or self.src[self.pos] == '\r')) {
            setDiag(self.diag, self.line, self.col(), null, "multi-line flow collection is forbidden");
            return Error.InvalidYaml;
        }
        const slice = std.mem.trimEnd(u8, scan.prefix, " ");
        try validatePlainScalar(slice, true, self.line, start_col, self.diag);
        return .{ .scalar = .{ .text = try self.allocator.dupe(u8, slice), .style = .plain, .line = self.line, .col = start_col } };
    }

    fn parseFlowList(self: *FlowParser, depth: usize) Error!Node {
        if (depth > self.max_depth) {
            setDiag(self.diag, self.line, self.col(), null, "nesting depth exceeded");
            return Error.MaxDepthExceeded;
        }
        const start_col = self.col();
        self.pos += 1; // skip '['
        var list: List = .{ .line = self.line, .col = start_col };
        errdefer list.deinit(self.allocator);

        try self.skipSpaces();
        if (self.pos < self.src.len and self.src[self.pos] == ']') {
            self.pos += 1;
            return .{ .list = list };
        }

        while (true) {
            try self.skipSpaces();
            if (self.pos >= self.src.len) {
                setDiag(self.diag, self.line, self.col(), null, "unterminated flow sequence");
                return Error.InvalidYaml;
            }
            // Empty item or trailing comma is refused.
            if (self.src[self.pos] == ',' or self.src[self.pos] == ']') {
                setDiag(self.diag, self.line, self.col(), null, "empty item or trailing comma in flow sequence");
                return Error.InvalidYaml;
            }
            {
                var elem = try self.parseValue(depth + 1);
                errdefer elem.deinit(self.allocator);
                try list.items.append(self.allocator, elem);
            }
            try self.skipSpaces();
            if (self.pos >= self.src.len) {
                setDiag(self.diag, self.line, self.col(), null, "unterminated flow sequence");
                return Error.InvalidYaml;
            }
            if (self.src[self.pos] == ',') {
                self.pos += 1;
                continue;
            }
            if (self.src[self.pos] == ']') {
                self.pos += 1;
                break;
            }
            setDiag(self.diag, self.line, self.col(), null, "expected ',' or ']' in flow sequence");
            return Error.InvalidYaml;
        }
        return .{ .list = list };
    }

    const FlowKey = struct {
        text: []u8,
        quoted: bool,
        span: Span,
    };

    fn parseFlowMapKey(self: *FlowParser) Error!FlowKey {
        try self.skipSpaces();
        if (self.pos >= self.src.len) {
            setDiag(self.diag, self.line, self.col(), null, "unexpected end in flow map key");
            return Error.InvalidYaml;
        }
        const kcol = self.col();
        const ch = self.src[self.pos];
        if (ch == '"') {
            const dec = try decodeDoubleQuotedAt(self.allocator, self.src, self.pos, self.line, kcol, self.diag);
            self.pos = dec.next_pos;
            return .{ .text = dec.slice, .quoted = true, .span = .{ .line = self.line, .col = kcol } };
        }
        if (ch == '\'') {
            const dec = try decodeSingleQuotedAt(self.allocator, self.src, self.pos, self.line, kcol, self.diag);
            self.pos = dec.next_pos;
            return .{ .text = dec.slice, .quoted = true, .span = .{ .line = self.line, .col = kcol } };
        }
        if (ch == '[' or ch == '{' or ch == '?' or ch == ',' or ch == ']' or ch == '}') {
            setDiag(self.diag, self.line, kcol, null, "invalid flow map key");
            return Error.InvalidYaml;
        }
        const start = self.pos;
        const scan = try scanPlain(self.src[start..], .flow_key, self.line, kcol, self.diag);
        self.pos = start + scan.end_pos;
        if (self.pos < self.src.len and (self.src[self.pos] == '\n' or self.src[self.pos] == '\r')) {
            setDiag(self.diag, self.line, self.col(), null, "multi-line flow collection is forbidden");
            return Error.InvalidYaml;
        }
        const slice = std.mem.trimEnd(u8, scan.prefix, " ");
        try validatePlainScalar(slice, true, self.line, kcol, self.diag);
        if (isTypedPlainScalar(slice)) {
            setDiag(self.diag, self.line, kcol, slice, "typed plain key must be quoted (N2)");
            return Error.InvalidYaml;
        }
        return .{ .text = try self.allocator.dupe(u8, slice), .quoted = false, .span = .{ .line = self.line, .col = kcol } };
    }

    fn parseFlowMap(self: *FlowParser, depth: usize) Error!Node {
        if (depth > self.max_depth) {
            setDiag(self.diag, self.line, self.col(), null, "nesting depth exceeded");
            return Error.MaxDepthExceeded;
        }
        const start_col = self.col();
        self.pos += 1; // skip '{'
        var map: Map = .{ .line = self.line, .col = start_col, .flow = true };
        errdefer map.deinit(self.allocator);

        try self.skipSpaces();
        if (self.pos < self.src.len and self.src[self.pos] == '}') {
            self.pos += 1;
            return .{ .map = map };
        }

        while (true) {
            try self.skipSpaces();
            if (self.pos >= self.src.len) {
                setDiag(self.diag, self.line, self.col(), null, "unterminated flow map");
                return Error.InvalidYaml;
            }
            if (self.src[self.pos] == ',' or self.src[self.pos] == '}') {
                setDiag(self.diag, self.line, self.col(), null, "empty entry or trailing comma in flow map");
                return Error.InvalidYaml;
            }
            {
                const fk = try self.parseFlowMapKey();
                errdefer self.allocator.free(fk.text);

                if (map.entries.contains(fk.text)) {
                    setDiag(self.diag, fk.span.line, fk.span.col, fk.text, "duplicate key in flow map");
                    return Error.DuplicateKey;
                }

                try self.skipSpaces();
                if (self.pos >= self.src.len or self.src[self.pos] != ':') {
                    setDiag(self.diag, self.line, self.col(), fk.text, "expected ':' in flow map");
                    return Error.InvalidYaml;
                }
                self.pos += 1;

                // Per libyaml 0.2.1: plain flow keys require space, ',', or '}' after ':'.
                // Quoted flow keys (JSON style `"a":1`) allow immediate value.
                if (!fk.quoted and self.pos < self.src.len) {
                    const after = self.src[self.pos];
                    if (after != ' ' and after != ',' and after != '}') {
                        if (after == '\t') {
                            setDiag(self.diag, self.line, self.col(), fk.text, "tab is forbidden after ':'");
                            return Error.TabForbidden;
                        }
                        setDiag(self.diag, self.line, self.col(), fk.text, "plain flow map key requires space after ':'");
                        return Error.InvalidYaml;
                    }
                }

                try self.skipSpaces();
                var val: Node = undefined;
                if (self.pos < self.src.len and (self.src[self.pos] == ',' or self.src[self.pos] == '}')) {
                    val = .{ .null_ = .{ .line = self.line, .col = self.col() } };
                } else {
                    val = try self.parseValue(depth + 1);
                }
                errdefer val.deinit(self.allocator);

                try map.putOwnedUnique(self.allocator, fk.text, .{ .line = fk.span.line, .col = fk.span.col, .end_line = self.line }, val);
            }

            try self.skipSpaces();
            if (self.pos >= self.src.len) {
                setDiag(self.diag, self.line, self.col(), null, "unterminated flow map");
                return Error.InvalidYaml;
            }
            if (self.src[self.pos] == ',') {
                self.pos += 1;
                continue;
            }
            if (self.src[self.pos] == '}') {
                self.pos += 1;
                break;
            }
            setDiag(self.diag, self.line, self.col(), null, "expected ',' or '}' in flow map");
            return Error.InvalidYaml;
        }
        return .{ .map = map };
    }
};

// ── Block Parser ─────────────────────────────────────────────────────────────

const LineInfo = struct {
    line_num: usize,
    start: usize,
    end: usize,
    indent: usize,
    content_start: usize,
    is_blank: bool, // empty or comment-only line
    is_ws_only: bool, // contains only spaces (no '#')
    is_doc_start: bool,
    is_doc_end: bool,
};

const BlockHeader = struct {
    style: ScalarStyle, // .literal or .folded
    chomp: enum { clip, strip, keep },
};

fn parseBlockScalarHeader(raw: []const u8, line: usize, col: usize, diag: ?*Diagnostic) Error!?BlockHeader {
    if (raw.len == 0 or (raw[0] != '|' and raw[0] != '>')) return null;
    const style: ScalarStyle = if (raw[0] == '|') .literal else .folded;
    var chomp: @TypeOf(@as(BlockHeader, undefined).chomp) = .clip;
    var i: usize = 1;
    if (i < raw.len and (raw[i] == '-' or raw[i] == '+')) {
        chomp = if (raw[i] == '-') .strip else .keep;
        i += 1;
    }
    try validateTrailingLine(raw[i..], line, col + i, diag);
    return .{ .style = style, .chomp = chomp };
}

const Parser = struct {
    allocator: Allocator,
    src: []const u8,
    lines: []const LineInfo,
    line_idx: usize = 0,
    /// The last line that belongs to a value read so far.
    last_line: usize = 0,
    max_depth: usize,
    diag: ?*Diagnostic,

    fn skipBlanks(self: *Parser) Error!void {
        while (self.line_idx < self.lines.len) {
            const ln = self.lines[self.line_idx];
            if (ln.is_doc_start) {
                setDiag(self.diag, ln.line_num, 1, null, "multiple documents ('---') are forbidden");
                return Error.MultipleDocuments;
            }
            if (ln.is_doc_end) {
                setDiag(self.diag, ln.line_num, 1, null, "document end marker ('...') is forbidden");
                return Error.MultipleDocuments;
            }
            if (ln.is_blank) {
                // Reject raw tabs even on comment/blank lines outside quotes.
                if (std.mem.indexOfScalar(u8, self.src[ln.start..ln.end], '\t')) |toff| {
                    setDiag(self.diag, ln.line_num, toff + 1, null, "tab is forbidden outside quoted scalars");
                    return Error.TabForbidden;
                }
                self.line_idx += 1;
                continue;
            }
            break;
        }
    }

    fn isEof(self: *const Parser) bool {
        return self.line_idx >= self.lines.len;
    }

    fn parseFlowLine(self: *Parser, line_slice: []const u8, line_num: usize, start_col: usize, depth: usize) Error!Node {
        var fp: FlowParser = .{
            .allocator = self.allocator,
            .src = line_slice,
            .pos = 0,
            .line = line_num,
            .base_col = start_col,
            .max_depth = self.max_depth,
            .diag = self.diag,
        };
        var val = try fp.parseValue(depth);
        errdefer val.deinit(self.allocator);

        try validateTrailingLine(line_slice[fp.pos..], line_num, start_col + fp.pos, self.diag);
        self.line_idx += 1;
        self.last_line = line_num;
        return val;
    }

    fn parseBlockScalarBody(self: *Parser, hdr: BlockHeader, parent_indent: usize, hdr_line: usize, hdr_col: usize) Error!Node {
        // Consume the header line itself.
        self.line_idx += 1;

        var block_indent: ?usize = null;
        var max_leading_ws: usize = 0;
        const body_start_idx = self.line_idx;

        // Pass 1: find block_indent and extent of block scalar lines.
        var scan_idx = body_start_idx;
        while (scan_idx < self.lines.len) : (scan_idx += 1) {
            const ln = self.lines[scan_idx];
            const raw_line = self.src[ln.start..ln.end];
            if (std.mem.indexOfScalar(u8, raw_line, '\t')) |toff| {
                setDiag(self.diag, ln.line_num, toff + 1, null, "tab is forbidden outside quoted scalars");
                return Error.TabForbidden;
            }
            if (ln.is_ws_only) {
                const ws_len = ln.end - ln.start;
                if (block_indent == null and ws_len > max_leading_ws) {
                    max_leading_ws = ws_len;
                }
                continue;
            }
            // Non-empty line (note: `#` inside a block scalar is literal content, NOT a comment!).
            // Document markers at indent 0 terminate the block scalar (and will be refused by caller).
            if (ln.indent == 0 and (ln.is_doc_start or ln.is_doc_end)) break;
            if (block_indent) |bi| {
                if (ln.indent < bi) break;
            } else {
                // First non-empty line must be strictly deeper than parent_indent (or >= 0 at root).
                if (ln.indent <= parent_indent and parent_indent != std.math.maxInt(usize)) {
                    break;
                }
                if (ln.indent < max_leading_ws) {
                    setDiag(self.diag, ln.line_num, ln.indent + 1, null, "leading blank line indented deeper than block scalar");
                    return Error.InvalidIndentation;
                }
                block_indent = ln.indent;
            }
        }
        const body_end_idx = scan_idx;
        self.line_idx = body_end_idx;
        // With `+`, the blank lines at the end are content.
        self.last_line = if (hdr.chomp == .keep and body_end_idx > body_start_idx) self.lines[body_end_idx - 1].line_num else hdr_line;

        var out: std.ArrayListUnmanaged(u8) = .empty;
        errdefer out.deinit(self.allocator);

        const bi = block_indent orelse {
            // Zero non-empty content lines.
            if (hdr.chomp == .keep) {
                // Count trailing blank lines (only if the file actually has lines after header).
                // Note: indexLines produces a trailing empty entry after a final '\n'; do not
                // count that virtual EOF slot as a blank line.
                var trailing_blanks: usize = 0;
                var idx = body_start_idx;
                while (idx < body_end_idx) : (idx += 1) {
                    if (idx + 1 == self.lines.len and self.lines[idx].start == self.lines[idx].end and
                        self.src.len > 0 and self.src[self.src.len - 1] == '\n')
                    {
                        break;
                    }
                    trailing_blanks += 1;
                }
                var k: usize = 0;
                while (k < trailing_blanks) : (k += 1) try out.append(self.allocator, '\n');
            }
            const text = try out.toOwnedSlice(self.allocator);
            return .{ .scalar = .{ .text = text, .style = hdr.style, .line = hdr_line, .col = hdr_col } };
        };

        // Find last line that contains content at >= bi (either non-ws or ws-only with len > bi).
        var last_content_idx: usize = body_start_idx;
        var trailing_empty_lines: usize = 0;
        {
            var idx = body_start_idx;
            while (idx < body_end_idx) : (idx += 1) {
                const ln = self.lines[idx];
                const raw_len = ln.end - ln.start;
                const is_empty_in_block = ln.is_ws_only and raw_len <= bi;
                if (!is_empty_in_block) {
                    last_content_idx = idx;
                }
            }
            self.last_line = @max(self.last_line, self.lines[last_content_idx].line_num);
            var tidx = last_content_idx + 1;
            while (tidx < body_end_idx) : (tidx += 1) {
                if (tidx + 1 == self.lines.len and self.lines[tidx].start == self.lines[tidx].end and
                    self.src.len > 0 and self.src[self.src.len - 1] == '\n')
                {
                    break;
                }
                trailing_empty_lines += 1;
            }
        }

        if (hdr.style == .literal) {
            var idx = body_start_idx;
            while (idx <= last_content_idx) : (idx += 1) {
                const ln = self.lines[idx];
                const raw_line = self.src[ln.start..ln.end];
                if (raw_line.len > bi) {
                    try out.appendSlice(self.allocator, raw_line[bi..]);
                }
                if (idx < last_content_idx) {
                    try out.append(self.allocator, '\n');
                }
            }
        } else {
            // Folded (`>`): YAML 1.2 / Psych folding semantics.
            // Track previous emitted content line kind and pending empty lines.
            const PrevKind = enum { none, normal, more_indented };
            var prev: PrevKind = .none;
            var empty_run: usize = 0;

            var idx = body_start_idx;
            while (idx <= last_content_idx) : (idx += 1) {
                const ln = self.lines[idx];
                const raw_line = self.src[ln.start..ln.end];
                const is_empty_in_block = ln.is_ws_only and raw_line.len <= bi;
                if (is_empty_in_block) {
                    empty_run += 1;
                    continue;
                }
                const content = raw_line[bi..];
                const is_more = content.len > 0 and content[0] == ' ';
                switch (prev) {
                    .none => {
                        var k: usize = 0;
                        while (k < empty_run) : (k += 1) try out.append(self.allocator, '\n');
                    },
                    .normal => {
                        if (is_more) {
                            // Normal -> more-indented: keep line break + all empty lines.
                            try out.append(self.allocator, '\n');
                            var k: usize = 0;
                            while (k < empty_run) : (k += 1) try out.append(self.allocator, '\n');
                        } else if (empty_run == 0) {
                            // Normal -> normal with no blank lines: fold newline into space.
                            try out.append(self.allocator, ' ');
                        } else {
                            // Normal -> normal with k blank lines: emit k newlines.
                            var k: usize = 0;
                            while (k < empty_run) : (k += 1) try out.append(self.allocator, '\n');
                        }
                    },
                    .more_indented => {
                        // More-indented -> anything: preserve line break + all empty lines.
                        try out.append(self.allocator, '\n');
                        var k: usize = 0;
                        while (k < empty_run) : (k += 1) try out.append(self.allocator, '\n');
                    },
                }
                try out.appendSlice(self.allocator, content);
                empty_run = 0;
                prev = if (is_more) .more_indented else .normal;
            }
        }

        // Apply chomping to final newline + trailing empty lines.
        switch (hdr.chomp) {
            .strip => {},
            .clip => try out.append(self.allocator, '\n'),
            .keep => {
                try out.append(self.allocator, '\n');
                var k: usize = 0;
                while (k < trailing_empty_lines) : (k += 1) try out.append(self.allocator, '\n');
            },
        }

        const text = try out.toOwnedSlice(self.allocator);
        return .{ .scalar = .{ .text = text, .style = hdr.style, .line = hdr_line, .col = hdr_col } };
    }

    fn parseBlock(self: *Parser, min_indent: usize, parent_indent: usize, depth: usize) Error!Node {
        if (depth > self.max_depth) {
            setDiag(self.diag, self.curLineNum(), 1, null, "nesting depth exceeded");
            return Error.MaxDepthExceeded;
        }
        try self.skipBlanks();
        if (self.isEof()) return .{ .null_ = .{ .line = self.curLineNum(), .col = 1 } };

        const ln = self.lines[self.line_idx];
        if (ln.indent < min_indent) return .{ .null_ = .{ .line = ln.line_num, .col = ln.indent + 1 } };

        const raw = self.src[ln.content_start..ln.end];
        const col = ln.indent + 1;

        if (raw.len > 0 and (raw[0] == '{' or raw[0] == '[')) {
            return self.parseFlowLine(raw, ln.line_num, col, depth);
        }
        if (try parseBlockScalarHeader(raw, ln.line_num, col, self.diag)) |hdr| {
            return self.parseBlockScalarBody(hdr, parent_indent, ln.line_num, col);
        }
        if (isSeqIndicator(raw)) {
            return self.parseBlockSeq(ln.indent, depth);
        }
        if ((try findMappingColon(raw, ln.line_num, col, self.diag)) != null) {
            return self.parseBlockMap(ln.indent, depth);
        }

        const val = try parseScalarInline(self.allocator, raw, ln.line_num, col, self.diag);
        self.line_idx += 1;
        self.last_line = ln.line_num;
        return val;
    }

    fn parseMapEntry(
        self: *Parser,
        map: *Map,
        entry_raw: []const u8,
        entry_line: usize,
        entry_col: usize,
        map_indent: usize,
        depth: usize,
    ) Error!void {
        const colon_pos = (try findMappingColon(entry_raw, entry_line, entry_col, self.diag)) orelse {
            setDiag(self.diag, entry_line, entry_col, null, "expected 'key: value' entry in mapping");
            return Error.InvalidYaml;
        };
        const key = try parseMapKeyScalar(self.allocator, entry_raw[0..colon_pos], entry_line, entry_col, self.diag);
        errdefer self.allocator.free(key);

        if (map.entries.contains(key)) {
            setDiag(self.diag, entry_line, entry_col, key, "duplicate key in mapping");
            return Error.DuplicateKey;
        }

        const after_colon_raw = entry_raw[colon_pos + 1 ..];
        const sp = try leadingSpaces(after_colon_raw, entry_line, entry_col + colon_pos + 1, self.diag);
        const val_raw = after_colon_raw[sp..];
        const val_col = entry_col + colon_pos + 1 + sp;

        // Check if after_colon is empty or comment-only.
        const is_comment_only = val_raw.len > 0 and val_raw[0] == '#';
        if (is_comment_only) {
            if (sp == 0) {
                setDiag(self.diag, entry_line, val_col, key, "comment after ':' must be preceded by space");
                return Error.InvalidYaml;
            }
            if (std.mem.indexOfScalar(u8, val_raw, '\t')) |toff| {
                setDiag(self.diag, entry_line, val_col + toff, key, "tab is forbidden outside quoted scalars");
                return Error.TabForbidden;
            }
        }

        var val: Node = undefined;
        if (val_raw.len > 0 and !is_comment_only) {
            if (val_raw[0] == '[' or val_raw[0] == '{') {
                val = try self.parseFlowLine(val_raw, entry_line, val_col, depth + 1);
            } else if (try parseBlockScalarHeader(val_raw, entry_line, val_col, self.diag)) |hdr| {
                val = try self.parseBlockScalarBody(hdr, map_indent, entry_line, val_col);
            } else {
                val = try parseScalarInline(self.allocator, val_raw, entry_line, val_col, self.diag);
                self.line_idx += 1;
                self.last_line = entry_line;
            }
        } else {
            self.line_idx += 1;
            self.last_line = entry_line;
            try self.skipBlanks();
            if (self.isEof()) {
                val = .{ .null_ = .{ .line = entry_line, .col = entry_col + colon_pos + 1 } };
            } else {
                const next_ln = self.lines[self.line_idx];
                const next_raw = self.src[next_ln.content_start..next_ln.end];
                if (next_ln.indent > map_indent) {
                    val = try self.parseBlock(next_ln.indent, map_indent, depth + 1);
                } else if (next_ln.indent == map_indent and isSeqIndicator(next_raw)) {
                    val = try self.parseBlockSeq(next_ln.indent, depth + 1);
                } else {
                    val = .{ .null_ = .{ .line = entry_line, .col = entry_col + colon_pos + 1 } };
                }
            }
        }
        errdefer val.deinit(self.allocator);
        try map.putOwnedUnique(self.allocator, key, .{ .line = entry_line, .col = entry_col, .end_line = self.last_line }, val);
    }

    fn parseBlockMapTail(self: *Parser, map: *Map, map_indent: usize, depth: usize) Error!void {
        while (true) {
            try self.skipBlanks();
            if (self.isEof()) break;
            const ln = self.lines[self.line_idx];
            if (ln.indent < map_indent) break;
            if (ln.indent > map_indent) {
                setDiag(self.diag, ln.line_num, ln.indent + 1, null, "unexpected deeper indentation in mapping");
                return Error.InvalidIndentation;
            }
            const raw = self.src[ln.content_start..ln.end];
            if (isSeqIndicator(raw)) break;

            try self.parseMapEntry(map, raw, ln.line_num, ln.indent + 1, map_indent, depth);
        }
    }

    fn parseBlockMap(self: *Parser, map_indent: usize, depth: usize) Error!Node {
        if (depth > self.max_depth) {
            setDiag(self.diag, self.curLineNum(), map_indent + 1, null, "nesting depth exceeded");
            return Error.MaxDepthExceeded;
        }
        const ln = self.lines[self.line_idx];
        var map: Map = .{ .line = ln.line_num, .col = map_indent + 1 };
        errdefer map.deinit(self.allocator);

        try self.parseBlockMapTail(&map, map_indent, depth);
        return .{ .map = map };
    }

    fn parseCompactMapInSeq(
        self: *Parser,
        first_raw: []const u8,
        first_line: usize,
        item_indent: usize,
        depth: usize,
    ) Error!Node {
        if (depth > self.max_depth) {
            setDiag(self.diag, first_line, item_indent + 1, null, "nesting depth exceeded");
            return Error.MaxDepthExceeded;
        }
        var map: Map = .{ .line = first_line, .col = item_indent + 1 };
        errdefer map.deinit(self.allocator);

        try self.parseMapEntry(&map, first_raw, first_line, item_indent + 1, item_indent, depth);
        try self.parseBlockMapTail(&map, item_indent, depth);
        return .{ .map = map };
    }

    fn parseSeqItemPayload(
        self: *Parser,
        dash_raw: []const u8,
        dash_line: usize,
        seq_indent: usize,
        depth: usize,
    ) Error!Node {
        const rest_raw = dash_raw[1..];
        const sp = try leadingSpaces(rest_raw, dash_line, seq_indent + 2, self.diag);
        const after_dash = rest_raw[sp..];
        const payload_col = seq_indent + 1 + sp; // 0-based indent of payload
        const payload_col1 = payload_col + 1;

        const is_comment_only = after_dash.len > 0 and after_dash[0] == '#';
        if (is_comment_only) {
            if (sp == 0) {
                setDiag(self.diag, dash_line, payload_col1, null, "comment after '-' must be preceded by space");
                return Error.InvalidYaml;
            }
            if (std.mem.indexOfScalar(u8, after_dash, '\t')) |toff| {
                setDiag(self.diag, dash_line, payload_col1 + toff, null, "tab is forbidden outside quoted scalars");
                return Error.TabForbidden;
            }
        }

        if (after_dash.len == 0 or is_comment_only) {
            self.line_idx += 1;
            self.last_line = dash_line;
            try self.skipBlanks();
            if (self.isEof() or self.lines[self.line_idx].indent <= seq_indent) {
                return .{ .null_ = .{ .line = dash_line, .col = seq_indent + 1 } };
            }
            return self.parseBlock(self.lines[self.line_idx].indent, seq_indent, depth + 1);
        }

        if (after_dash[0] == '[' or after_dash[0] == '{') {
            return self.parseFlowLine(after_dash, dash_line, payload_col1, depth + 1);
        }
        if (try parseBlockScalarHeader(after_dash, dash_line, payload_col1, self.diag)) |hdr| {
            return self.parseBlockScalarBody(hdr, seq_indent, dash_line, payload_col1);
        }
        if (isSeqIndicator(after_dash)) {
            if (depth + 1 > self.max_depth) {
                setDiag(self.diag, dash_line, payload_col1, null, "nesting depth exceeded");
                return Error.MaxDepthExceeded;
            }
            var nested: List = .{ .line = dash_line, .col = payload_col1 };
            errdefer nested.deinit(self.allocator);
            {
                var first_item = try self.parseSeqItemPayload(after_dash, dash_line, payload_col, depth + 1);
                errdefer first_item.deinit(self.allocator);
                try nested.items.append(self.allocator, first_item);
            }
            try self.parseBlockSeqTail(&nested, payload_col, depth + 1);
            return .{ .list = nested };
        }
        if ((try findMappingColon(after_dash, dash_line, payload_col1, self.diag)) != null) {
            return self.parseCompactMapInSeq(after_dash, dash_line, payload_col, depth + 1);
        }

        const val = try parseScalarInline(self.allocator, after_dash, dash_line, payload_col1, self.diag);
        self.line_idx += 1;
        self.last_line = dash_line;
        return val;
    }

    fn parseBlockSeqTail(self: *Parser, list: *List, seq_indent: usize, depth: usize) Error!void {
        while (true) {
            try self.skipBlanks();
            if (self.isEof()) break;
            const ln = self.lines[self.line_idx];
            if (ln.indent < seq_indent) break;
            if (ln.indent > seq_indent) {
                setDiag(self.diag, ln.line_num, ln.indent + 1, null, "unexpected deeper indentation in sequence");
                return Error.InvalidIndentation;
            }
            const raw = self.src[ln.content_start..ln.end];
            if (!isSeqIndicator(raw)) break;

            var item = try self.parseSeqItemPayload(raw, ln.line_num, seq_indent, depth);
            errdefer item.deinit(self.allocator);
            try list.items.append(self.allocator, item);
        }
    }

    fn parseBlockSeq(self: *Parser, seq_indent: usize, depth: usize) Error!Node {
        if (depth > self.max_depth) {
            setDiag(self.diag, self.curLineNum(), seq_indent + 1, null, "nesting depth exceeded");
            return Error.MaxDepthExceeded;
        }
        const ln = self.lines[self.line_idx];
        var list: List = .{ .line = ln.line_num, .col = seq_indent + 1 };
        errdefer list.deinit(self.allocator);

        try self.parseBlockSeqTail(&list, seq_indent, depth);
        return .{ .list = list };
    }

    fn curLineNum(self: *const Parser) usize {
        if (self.line_idx < self.lines.len) return self.lines[self.line_idx].line_num;
        if (self.lines.len > 0) return self.lines[self.lines.len - 1].line_num;
        return 1;
    }
};

fn indexLines(allocator: Allocator, text: []const u8, diag: ?*Diagnostic) Error!std.ArrayListUnmanaged(LineInfo) {
    var lines: std.ArrayListUnmanaged(LineInfo) = .empty;
    errdefer lines.deinit(allocator);

    var pos: usize = 0;
    var line_num: usize = 1;
    while (pos <= text.len) : (line_num += 1) {
        const line_start = pos;
        var line_end = pos;
        while (line_end < text.len and text[line_end] != '\n') : (line_end += 1) {}
        const next_pos = if (line_end < text.len) line_end + 1 else text.len + 1;

        var trim_end = line_end;
        if (trim_end > line_start and text[trim_end - 1] == '\r') {
            trim_end -= 1;
        }

        var indent: usize = 0;
        var scan = line_start;
        while (scan < trim_end) : (scan += 1) {
            if (text[scan] == ' ') {
                indent += 1;
            } else if (text[scan] == '\t') {
                setDiag(diag, line_num, indent + 1, null, "tab in leading indentation");
                return Error.TabForbidden;
            } else {
                break;
            }
        }

        const content = text[scan..trim_end];
        const is_ws_only = content.len == 0;
        const is_blank = is_ws_only or content[0] == '#';

        var is_doc_start = false;
        var is_doc_end = false;
        if (indent == 0 and content.len >= 3) {
            if (std.mem.startsWith(u8, content, "---") and (content.len == 3 or content[3] == ' ' or content[3] == '\t')) {
                is_doc_start = true;
            } else if (std.mem.startsWith(u8, content, "...") and (content.len == 3 or content[3] == ' ' or content[3] == '\t')) {
                is_doc_end = true;
            }
        }

        try lines.append(allocator, .{
            .line_num = line_num,
            .start = line_start,
            .end = trim_end,
            .indent = indent,
            .content_start = scan,
            .is_blank = is_blank,
            .is_ws_only = is_ws_only,
            .is_doc_start = is_doc_start,
            .is_doc_end = is_doc_end,
        });

        if (next_pos > text.len) break;
        pos = next_pos;
    }
    return lines;
}

/// Parses `bytes` under the strict `qsyaml` subset. Enforces `limits.max_bytes`
/// and `limits.max_depth` directly.
pub fn parse(allocator: Allocator, bytes: []const u8, limits: Limits) Error!Document {
    return parseWithDiag(allocator, bytes, limits, null);
}

pub fn parseWithDiag(allocator: Allocator, bytes: []const u8, limits: Limits, diag: ?*Diagnostic) Error!Document {
    const body = try validateInputBytes(bytes, limits, diag);
    var line_list = try indexLines(allocator, body, diag);
    defer line_list.deinit(allocator);

    var p: Parser = .{
        .allocator = allocator,
        .src = body,
        .lines = line_list.items,
        .max_depth = limits.max_depth,
        .diag = diag,
    };

    // Skip leading blanks/comments; allow at most ONE lone `---` before content.
    var saw_doc_start = false;
    while (p.line_idx < p.lines.len) {
        const ln = p.lines[p.line_idx];
        if (ln.is_blank) {
            if (std.mem.indexOfScalar(u8, body[ln.start..ln.end], '\t')) |toff| {
                setDiag(diag, ln.line_num, toff + 1, null, "tab is forbidden outside quoted scalars");
                return Error.TabForbidden;
            }
            p.line_idx += 1;
            continue;
        }
        if (ln.indent == 0 and body[ln.content_start] == '%') {
            setDiag(diag, ln.line_num, 1, null, "YAML directives ('%') are forbidden");
            return Error.InvalidYaml;
        }
        if (ln.is_doc_end) {
            setDiag(diag, ln.line_num, 1, null, "document end marker ('...') is forbidden");
            return Error.MultipleDocuments;
        }
        if (ln.is_doc_start) {
            if (saw_doc_start) {
                setDiag(diag, ln.line_num, 1, null, "multiple documents ('---') are forbidden");
                return Error.MultipleDocuments;
            }
            try validateTrailingLine(body[ln.content_start + 3 .. ln.end], ln.line_num, 4, diag);
            saw_doc_start = true;
            p.line_idx += 1;
            continue;
        }
        break;
    }

    if (p.isEof()) {
        setDiag(diag, p.curLineNum(), 1, null, "empty document");
        return Error.EmptyDocument;
    }
    if (p.lines[p.line_idx].indent != 0) {
        const ln = p.lines[p.line_idx];
        setDiag(diag, ln.line_num, ln.indent + 1, null, "root node must start at column 1");
        return Error.InvalidIndentation;
    }

    var root = try p.parseBlock(0, std.math.maxInt(usize), 0);
    errdefer root.deinit(allocator);

    try p.skipBlanks();
    if (!p.isEof()) {
        const ln = p.lines[p.line_idx];
        setDiag(diag, ln.line_num, ln.indent + 1, null, "unexpected trailing content after root node");
        return Error.InvalidYaml;
    }
    return .{ .allocator = allocator, .root = root };
}

// ── Single Scalar Quoting Rule (`writeScalar`) ───────────────────────────────

/// True if `s` cannot safely appear as an unquoted plain scalar or key under
/// Sections 2 and 4 (indicator starts, typed scalars, colons, flow chars, controls, etc.).
pub fn needsQuoting(s: []const u8) bool {
    if (s.len == 0) return true;
    if (s[0] == ' ' or s[0] == '\t' or s[s.len - 1] == ' ' or s[s.len - 1] == '\t') return true;
    if (s[s.len - 1] == ':') return true;
    if (isForbiddenPlainStart(s)) return true;
    if ((std.mem.startsWith(u8, s, "---") or std.mem.startsWith(u8, s, "...")) and
        (s.len == 3 or s[3] == ' ' or s[3] == '\t'))
    {
        return true;
    }
    if (isTypedPlainScalar(s)) return true;
    for (s, 0..) |c, idx| {
        if (c < 0x20 or c == 0x7F) return true;
        switch (c) {
            '"', '\'', '\\', '[', ']', '{', '}', ',', '#' => return true,
            ':' => {
                if (idx + 1 < s.len and (s[idx + 1] == ' ' or s[idx + 1] == '\t')) return true;
            },
            else => {},
        }
    }
    // Check UTF-8 forbidden controls/separators (C1, U+2028, U+2029, BOM)
    var i: usize = 0;
    while (i < s.len) {
        const b = s[i];
        if (b < 0x80) {
            i += 1;
            continue;
        }
        const n = std.unicode.utf8ByteSequenceLength(b) catch return true;
        if (i + n > s.len) return true;
        const cp = std.unicode.utf8Decode(s[i .. i + n]) catch return true;
        if (isForbiddenCodepoint(cp)) return true;
        i += n;
    }
    return false;
}

/// Returns true if `s` can be emitted by `writeScalar`/`writeQuotedString` and
/// decoded back identically by `parse` (valid UTF-8 with no forbidden code points).
/// Shares `isForbiddenCodepoint` with the parser as the single owner of representability.
pub fn isRepresentableScalar(s: []const u8) bool {
    var i: usize = 0;
    while (i < s.len) {
        const b = s[i];
        if (b < 0x80) {
            if (isForbiddenCodepoint(b)) return false;
            i += 1;
            continue;
        }
        const n = std.unicode.utf8ByteSequenceLength(b) catch return false;
        if (i + n > s.len) return false;
        const cp = std.unicode.utf8Decode(s[i .. i + n]) catch return false;
        if (isForbiddenCodepoint(cp)) return false;
        i += n;
    }
    return true;
}

fn validateScalarForWrite(s: []const u8) error{UnrepresentableScalar}!void {
    if (!isRepresentableScalar(s)) return error.UnrepresentableScalar;
}

/// Always writes a double-quoted escaped string into `w` using the Section 2 escape table.
/// Refuses unrepresentable scalars (forbidden C0/DEL/C1/LS/PS/surrogates/BOM or invalid UTF-8)
/// with `Error.UnrepresentableScalar` before writing any bytes.
pub fn writeQuotedString(w: anytype, s: []const u8) !void {
    try validateScalarForWrite(s);
    try w.writeByte('"');
    for (s) |c| {
        switch (c) {
            '\\' => try w.writeAll("\\\\"),
            '"' => try w.writeAll("\\\""),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            0x08 => try w.writeAll("\\b"),
            0x0C => try w.writeAll("\\f"),
            else => try w.writeByte(c),
        }
    }
    try w.writeByte('"');
}

/// The single scalar/key quoting rule shared by every YAML writer in the repo.
/// Refuses unrepresentable scalars with `Error.UnrepresentableScalar` before writing any bytes.
pub fn writeScalar(w: anytype, s: []const u8) !void {
    try validateScalarForWrite(s);
    if (needsQuoting(s)) {
        try writeQuotedString(w, s);
    } else {
        try w.writeAll(s);
    }
}

/// `writeScalar` for an item inside `[...]` or `{...}`, where a plain scalar may hold less.
pub fn writeFlowScalar(w: anytype, s: []const u8) !void {
    for (s) |c| if (isFlowIndicator(c)) return writeQuotedString(w, s);
    try writeScalar(w, s);
}

test {
    _ = @import("qs_json.zig");
}
