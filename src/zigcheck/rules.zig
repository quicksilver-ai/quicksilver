// SPDX-License-Identifier: Apache-2.0
//! AST-based rule engine for `src/zigcheck/`.
//!
//! Every rule operates on `std.zig.Ast` after validating UTF-8 / NUL / size (`ZC-BYTES`),
//! `.invalid` tokens + `Ast.parse` errors + `string_literal.parseAlloc` escapes (`ZC-PARSE`),
//! and computed `@field` / `@errorFromInt` sites (`ZC-COMPUTED`).

const std = @import("std");
const Ast = std.zig.Ast;
const root = @import("root.zig");
const walk = @import("walk.zig");

const MAP_LOOKUP_METHODS = [_][]const u8{
    "get",
    "getPtr",
    "put",
    "remove",
    "contains",
    "fetchRemove",
};

/// Mutable cross-file state tracking matched scopes, seen owners, and allowlist hit counts.
pub const RunState = struct {
    row_file_hits: []usize,
    owner_seen: [][]bool,
    allow_hits: [][]u32,
    computed_hits: []u32,

    pub fn init(
        allocator: std.mem.Allocator,
        rows: []const root.Row,
        computed_allow: []const root.Allow,
    ) !RunState {
        const row_file_hits = try allocator.alloc(usize, rows.len);
        errdefer allocator.free(row_file_hits);
        @memset(row_file_hits, 0);

        const owner_seen = try allocator.alloc([]bool, rows.len);
        errdefer allocator.free(owner_seen);
        var init_owners: usize = 0;
        errdefer for (owner_seen[0..init_owners]) |s| allocator.free(s);
        for (rows, 0..) |row, i| {
            owner_seen[i] = try allocator.alloc(bool, row.owners.len);
            @memset(owner_seen[i], false);
            init_owners += 1;
        }

        const allow_hits = try allocator.alloc([]u32, rows.len);
        errdefer allocator.free(allow_hits);
        var init_allows: usize = 0;
        errdefer for (allow_hits[0..init_allows]) |s| allocator.free(s);
        for (rows, 0..) |row, i| {
            allow_hits[i] = try allocator.alloc(u32, row.allow.len);
            @memset(allow_hits[i], 0);
            init_allows += 1;
        }

        const computed_hits = try allocator.alloc(u32, computed_allow.len);
        errdefer allocator.free(computed_hits);
        @memset(computed_hits, 0);

        return .{
            .row_file_hits = row_file_hits,
            .owner_seen = owner_seen,
            .allow_hits = allow_hits,
            .computed_hits = computed_hits,
        };
    }

    pub fn deinit(self: *RunState, allocator: std.mem.Allocator) void {
        allocator.free(self.row_file_hits);
        for (self.owner_seen) |s| allocator.free(s);
        allocator.free(self.owner_seen);
        for (self.allow_hits) |s| allocator.free(s);
        allocator.free(self.allow_hits);
        allocator.free(self.computed_hits);
    }

    /// Emits `ZC-SCOPE` for empty scopes or unseen owners, and `ZC-STALE` for allowlist
    /// entries whose hit count fell below their configured `count`.
    pub fn finalize(
        self: *const RunState,
        allocator: std.mem.Allocator,
        rows: []const root.Row,
        computed_allow: []const root.Allow,
        report: *root.Report,
    ) !void {
        for (rows, 0..) |row, ri| {
            if (self.row_file_hits[ri] == 0) {
                const msg = try std.fmt.allocPrint(allocator, "row '{s}' scope matched zero files", .{row.id});
                defer allocator.free(msg);
                const scope_path = if (row.scope.len > 0 and row.scope[0].len > 0) row.scope[0] else ".";
                try report.addFinding(allocator, scope_path, 1, 1, "ZC-SCOPE", msg, "");
            }
            for (row.owners, 0..) |owner, oi| {
                if (!self.owner_seen[ri][oi]) {
                    const msg = if (owner.decl) |d|
                        try std.fmt.allocPrint(allocator, "row '{s}' owner declaration '{s}' not found", .{ row.id, d })
                    else
                        try std.fmt.allocPrint(allocator, "row '{s}' owner path not found", .{row.id});
                    defer allocator.free(msg);
                    try report.addFinding(allocator, owner.path, 1, 1, "ZC-SCOPE", msg, owner.decl orelse "");
                }
            }
            for (row.allow, 0..) |a, ai| {
                if (self.allow_hits[ri][ai] < a.count) {
                    const msg = try std.fmt.allocPrint(
                        allocator,
                        "row '{s}' allow entry has {d} hit(s), expected {d} (remover: {s})",
                        .{ row.id, self.allow_hits[ri][ai], a.count, a.remover },
                    );
                    defer allocator.free(msg);
                    try report.addFinding(allocator, a.site.path, 1, 1, "ZC-STALE", msg, a.site.decl orelse "");
                }
            }
        }
        for (computed_allow, 0..) |a, ai| {
            if (self.computed_hits[ai] < a.count) {
                const msg = try std.fmt.allocPrint(
                    allocator,
                    "ZC-COMPUTED allow entry has {d} hit(s), expected {d} (remover: {s})",
                    .{ self.computed_hits[ai], a.count, a.remover },
                );
                defer allocator.free(msg);
                try report.addFinding(allocator, a.site.path, 1, 1, "ZC-STALE", msg, a.site.decl orelse "");
            }
        }
    }
};

fn isTestFilePath(rel_path: []const u8) bool {
    const base = if (std.mem.lastIndexOfScalar(u8, rel_path, '/')) |idx| rel_path[idx + 1 ..] else rel_path;
    return base.len >= 9 and std.ascii.eqlIgnoreCase(base[base.len - 9 ..], "_test.zig");
}

fn pathInScope(rel_path: []const u8, scope: []const []const u8) bool {
    for (scope) |prefix| {
        if (prefix.len == 0) return true;
        if (std.mem.eql(u8, rel_path, prefix)) return true;
        if (std.mem.endsWith(u8, prefix, "/")) {
            if (std.mem.startsWith(u8, rel_path, prefix)) return true;
        } else if (std.mem.startsWith(u8, rel_path, prefix) and rel_path.len > prefix.len and rel_path[prefix.len] == '/') {
            return true;
        }
    }
    return false;
}

/// Exact single-file match (F7): a `Site.path` always names one file, never a folder prefix.
fn sitePathMatches(rel_path: []const u8, site_path: []const u8) bool {
    return std.mem.eql(u8, rel_path, site_path);
}

fn declMatches(cur_decl: []const u8, target_decl: []const u8) bool {
    if (std.mem.eql(u8, cur_decl, target_decl)) return true;
    if (target_decl.len > 0 and std.mem.startsWith(u8, cur_decl, target_decl) and
        cur_decl.len > target_decl.len and cur_decl[target_decl.len] == '.')
    {
        return true;
    }
    return false;
}

fn siteMatches(rel_path: []const u8, cur_decl: []const u8, site: root.Site) bool {
    if (!sitePathMatches(rel_path, site.path)) return false;
    if (site.decl) |d| return declMatches(cur_decl, d);
    return true;
}

pub const DecodedStr = struct {
    slice: []const u8,
    owned: ?[]u8 = null,

    pub fn deinit(self: DecodedStr, allocator: std.mem.Allocator) void {
        if (self.owned) |buf| allocator.free(buf);
    }
};

/// Decodes a Zig identifier token without allocating for plain (non-quoted) identifiers.
/// Unquotes `@"..."` via `std.zig.string_literal.parseAlloc`.
pub fn decodeIdentBorrowed(allocator: std.mem.Allocator, raw: []const u8) !DecodedStr {
    if (raw.len >= 3 and raw[0] == '@' and raw[1] == '"') {
        const owned = try std.zig.string_literal.parseAlloc(allocator, raw[1..]);
        return .{ .slice = owned, .owned = owned };
    }
    return .{ .slice = raw, .owned = null };
}

/// Decodes a Zig identifier token (unquoting `@"..."` via `string_literal.parseAlloc`).
pub fn decodeIdent(allocator: std.mem.Allocator, raw: []const u8) ![]u8 {
    if (raw.len >= 3 and raw[0] == '@' and raw[1] == '"') {
        return std.zig.string_literal.parseAlloc(allocator, raw[1..]);
    }
    return allocator.dupe(u8, raw);
}

/// Decodes a `.string_literal` or `.multiline_string_literal` AST node.
/// Returns `null` if `node` is not a string literal node.
pub fn decodeStringNode(allocator: std.mem.Allocator, tree: *const Ast, node: Ast.Node.Index) !?[]u8 {
    return switch (tree.nodeTag(node)) {
        .string_literal => try std.zig.string_literal.parseAlloc(allocator, tree.tokenSlice(tree.nodeMainToken(node))),
        .multiline_string_literal => blk: {
            const pair = tree.nodeData(node).token_and_token;
            const first_tok = pair[0];
            const last_tok = pair[1];
            var out: std.ArrayListUnmanaged(u8) = .empty;
            errdefer out.deinit(allocator);
            var ti = first_tok;
            while (ti <= last_tok) : (ti += 1) {
                if (ti > first_tok) try out.append(allocator, '\n');
                const slice = tree.tokenSlice(ti);
                const stripped = if (std.mem.startsWith(u8, slice, "\\\\")) slice[2..] else slice;
                try out.appendSlice(allocator, stripped);
            }
            break :blk try out.toOwnedSlice(allocator);
        },
        else => null,
    };
}

fn isIdentChar(ch: u8) bool {
    return (ch >= 'a' and ch <= 'z') or (ch >= 'A' and ch <= 'Z') or (ch >= '0' and ch <= '9') or ch == '_';
}

/// Matches a declaration name against an exact name or a `*` pattern (`parse*Yaml`, `validate*`),
/// where `*` matches 1+ identifier characters whose first character is uppercase `[A-Z]`.
pub fn matchDeclPattern(pattern: []const u8, name: []const u8) bool {
    const star = std.mem.indexOfScalar(u8, pattern, '*') orelse return std.mem.eql(u8, pattern, name);
    const prefix = pattern[0..star];
    const suffix = pattern[star + 1 ..];
    if (name.len <= prefix.len + suffix.len) return false;
    if (!std.mem.startsWith(u8, name, prefix)) return false;
    if (!std.mem.endsWith(u8, name, suffix)) return false;
    const mid = name[prefix.len .. name.len - suffix.len];
    if (mid.len == 0 or mid[0] < 'A' or mid[0] > 'Z') return false;
    for (mid) |ch| {
        if (!isIdentChar(ch)) return false;
    }
    return true;
}

/// True iff `pattern` equals `dotted` or matches a dotted suffix (`.<pattern>`) of `dotted`.
fn matchDottedSuffix(pattern: []const u8, dotted: []const u8) bool {
    if (std.mem.indexOfScalar(u8, pattern, '*') != null) return false;
    if (std.mem.eql(u8, dotted, pattern)) return true;
    if (dotted.len > pattern.len and std.mem.endsWith(u8, dotted, pattern) and
        dotted[dotted.len - pattern.len - 1] == '.')
    {
        return true;
    }
    return false;
}

fn unwrapParens(tree: *const Ast, node: Ast.Node.Index) Ast.Node.Index {
    var cur = node;
    while (tree.nodeTag(cur) == .grouped_expression) {
        cur = tree.nodeData(cur).node_and_token[0];
    }
    return cur;
}

/// Extracts a dotted expression path like `"a.b.c"` from an `.identifier` / `.field_access` chain.
fn extractDottedPath(allocator: std.mem.Allocator, tree: *const Ast, node_in: Ast.Node.Index) !?[]u8 {
    const node = unwrapParens(tree, node_in);
    switch (tree.nodeTag(node)) {
        .identifier => {
            return try decodeIdent(allocator, tree.tokenSlice(tree.nodeMainToken(node)));
        },
        .field_access => {
            const pair = tree.nodeData(node).node_and_token;
            const field_name = try decodeIdent(allocator, tree.tokenSlice(pair[1]));
            defer allocator.free(field_name);
            const lhs_opt = try extractDottedPath(allocator, tree, pair[0]);
            if (lhs_opt) |lhs| {
                defer allocator.free(lhs);
                return try std.fmt.allocPrint(allocator, "{s}.{s}", .{ lhs, field_name });
            }
            return try allocator.dupe(u8, field_name);
        },
        else => return null,
    }
}

/// Returns the last identifier name of a callee expression (e.g. `foo`, `x.foo`, `a.b.foo`).
fn calleeLastName(allocator: std.mem.Allocator, tree: *const Ast, fn_expr_in: Ast.Node.Index) !?[]u8 {
    const fn_expr = unwrapParens(tree, fn_expr_in);
    return switch (tree.nodeTag(fn_expr)) {
        .identifier => try decodeIdent(allocator, tree.tokenSlice(tree.nodeMainToken(fn_expr))),
        .field_access => try decodeIdent(allocator, tree.tokenSlice(tree.nodeData(fn_expr).node_and_token[1])),
        else => null,
    };
}

fn listContains(list: []const []const u8, needle: []const u8) bool {
    for (list) |item| {
        if (std.mem.eql(u8, item, needle)) return true;
    }
    return false;
}

fn isValidPropagationExpr(
    allocator: std.mem.Allocator,
    tree: *const Ast,
    expr_in: Ast.Node.Index,
    capture_name: ?[]const u8,
    mappers: []const []const u8,
) !bool {
    const expr = unwrapParens(tree, expr_in);
    switch (tree.nodeTag(expr)) {
        .unreachable_literal => return true,
        .@"return" => {
            const val_opt = tree.nodeData(expr).opt_node.unwrap() orelse return false;
            const val = unwrapParens(tree, val_opt);
            switch (tree.nodeTag(val)) {
                .error_value => return true,
                .identifier => {
                    const cap = capture_name orelse return false;
                    if (std.mem.eql(u8, cap, "_")) return false;
                    const ident = try decodeIdent(allocator, tree.tokenSlice(tree.nodeMainToken(val)));
                    defer allocator.free(ident);
                    return std.mem.eql(u8, ident, cap);
                },
                .call_one, .call_one_comma, .call, .call_comma => {
                    const cap = capture_name orelse return false;
                    if (std.mem.eql(u8, cap, "_")) return false;
                    var buf: [1]Ast.Node.Index = undefined;
                    const call = tree.fullCall(&buf, val) orelse return false;
                    const last = (try calleeLastName(allocator, tree, call.ast.fn_expr)) orelse return false;
                    defer allocator.free(last);
                    if (!listContains(mappers, last)) return false;
                    if (call.ast.params.len == 0) return false;
                    const arg0 = unwrapParens(tree, call.ast.params[0]);
                    if (tree.nodeTag(arg0) != .identifier) return false;
                    const arg0_ident = try decodeIdent(allocator, tree.tokenSlice(tree.nodeMainToken(arg0)));
                    defer allocator.free(arg0_ident);
                    return std.mem.eql(u8, arg0_ident, cap);
                },
                else => return false,
            }
        },
        .block_two, .block_two_semicolon, .block, .block_semicolon => {
            var buf: [2]Ast.Node.Index = undefined;
            const stmts = tree.blockStatements(&buf, expr) orelse return false;
            if (stmts.len != 1) return false;
            return isValidPropagationExpr(allocator, tree, stmts[0], capture_name, mappers);
        },
        else => return false,
    }
}

fn lineColFromOffset(bytes: []const u8, offset: usize) struct { line: u32, col: u32 } {
    var line: u32 = 1;
    var col: u32 = 1;
    const lim = @min(offset, bytes.len);
    for (bytes[0..lim]) |ch| {
        if (ch == '\n') {
            line += 1;
            col = 1;
        } else {
            col += 1;
        }
    }
    return .{ .line = line, .col = col };
}

fn tokenLineCol(tree: *const Ast, tok: Ast.TokenIndex) struct { line: u32, col: u32 } {
    const loc = tree.tokenLocation(0, tok);
    return .{ .line = @intCast(loc.line + 1), .col = @intCast(loc.column + 1) };
}

const Walker = struct {
    allocator: std.mem.Allocator,
    scratch: std.mem.Allocator,
    rel_path: []const u8,
    is_test_file: bool,
    tree: *const Ast,
    rows: []const root.Row,
    computed_allow: []const root.Allow,
    state: *RunState,
    report: *root.Report,
    has_names_rule: bool = false,
    has_catch_rule: bool = false,
    has_index_rule: bool = false,
    has_builtin_rule: bool = false,
    has_decl_owners: bool = false,
    decl_stack: std.ArrayListUnmanaged([]const u8) = .empty,
    in_test: bool = false,
    /// When non-null, identifies the direct `fn_expr` node currently in callee position of a call.
    callee_expr: ?Ast.Node.Index = null,
    /// When non-null, identifies a direct call node whose error union is handled immediately by
    /// `try`, `catch`, `if ... else |e|`, `while ... else |e|`, or `return` (F2).
    propagated_call: ?Ast.Node.Index = null,

    fn deinit(self: *Walker) void {
        self.decl_stack.deinit(self.scratch);
    }

    fn currentDeclAlloc(self: *const Walker) ![]u8 {
        if (self.decl_stack.items.len == 0) return self.allocator.dupe(u8, "");
        return std.mem.join(self.allocator, ".", self.decl_stack.items);
    }

    fn pushDecl(self: *Walker, name: []const u8) !void {
        const copy = try self.scratch.dupe(u8, name);
        try self.decl_stack.append(self.scratch, copy);
        if (self.has_decl_owners) try self.markOwnersSeen();
    }

    fn popDecl(self: *Walker) void {
        _ = self.decl_stack.pop();
    }

    fn markOwnersSeen(self: *Walker) !void {
        const cur_decl = try self.currentDeclAlloc();
        defer self.allocator.free(cur_decl);
        for (self.rows, 0..) |row, ri| {
            for (row.owners, 0..) |owner, oi| {
                if (self.state.owner_seen[ri][oi]) continue;
                if (owner.decl) |d| {
                    if (sitePathMatches(self.rel_path, owner.path) and std.mem.eql(u8, cur_decl, d)) {
                        self.state.owner_seen[ri][oi] = true;
                    }
                } else if (sitePathMatches(self.rel_path, owner.path)) {
                    self.state.owner_seen[ri][oi] = true;
                }
            }
        }
    }

    fn rowActiveHere(self: *const Walker, row_i: usize) bool {
        const row = self.rows[row_i];
        if (!pathInScope(self.rel_path, row.scope)) return false;
        if (!row.include_tests and (self.is_test_file or self.in_test)) return false;
        return true;
    }

    fn isOwnedHere(self: *const Walker, row: root.Row, cur_decl: []const u8) bool {
        for (row.owners) |owner| {
            if (siteMatches(self.rel_path, cur_decl, owner)) return true;
        }
        return false;
    }

    fn consumeAllow(self: *Walker, row_i: usize, cur_decl: []const u8, hit_name: ?[]const u8) bool {
        const row = self.rows[row_i];
        for (row.allow, 0..) |a, ai| {
            if (!siteMatches(self.rel_path, cur_decl, a.site)) continue;
            if (a.name) |want_name| {
                const got = hit_name orelse continue;
                if (!std.mem.eql(u8, got, want_name)) continue;
            }
            self.state.allow_hits[row_i][ai] += 1;
            if (self.state.allow_hits[row_i][ai] <= a.count) return true;
            return false;
        }
        return false;
    }

    fn consumeComputedAllow(self: *Walker, cur_decl: []const u8, builtin_name: []const u8) bool {
        for (self.computed_allow, 0..) |a, ai| {
            if (!siteMatches(self.rel_path, cur_decl, a.site)) continue;
            if (a.name) |want_name| {
                if (!std.mem.eql(u8, builtin_name, want_name)) continue;
            }
            self.state.computed_hits[ai] += 1;
            if (self.state.computed_hits[ai] <= a.count) return true;
            return false;
        }
        return false;
    }

    fn emitRowHit(
        self: *Walker,
        row_i: usize,
        tok: Ast.TokenIndex,
        hit_name: ?[]const u8,
        msg: []const u8,
    ) !void {
        const cur_decl = try self.currentDeclAlloc();
        defer self.allocator.free(cur_decl);
        if (self.isOwnedHere(self.rows[row_i], cur_decl)) return;
        if (self.consumeAllow(row_i, cur_decl, hit_name)) return;
        const lc = tokenLineCol(self.tree, tok);
        try self.report.addFinding(self.allocator, self.rel_path, lc.line, lc.col, self.rows[row_i].id, msg, cur_decl);
    }

    fn emitComputedHit(self: *Walker, tok: Ast.TokenIndex, builtin_name: []const u8, msg: []const u8) !void {
        const cur_decl = try self.currentDeclAlloc();
        defer self.allocator.free(cur_decl);
        if (self.consumeComputedAllow(cur_decl, builtin_name)) return;
        const lc = tokenLineCol(self.tree, tok);
        try self.report.addFinding(self.allocator, self.rel_path, lc.line, lc.col, "ZC-COMPUTED", msg, cur_decl);
    }

    fn checkDeclName(self: *Walker, tok: Ast.TokenIndex, decoded_name: []const u8) !void {
        for (self.rows, 0..) |row, ri| {
            if (!self.rowActiveHere(ri)) continue;
            switch (row.rule) {
                .names_only_in_owners => |names| {
                    for (names) |n| {
                        if (n.arg != null) continue;
                        if (matchDeclPattern(n.name, decoded_name)) {
                            const msg = try std.fmt.allocPrint(
                                self.allocator,
                                "declaration '{s}' matches owner-only rule '{s}'",
                                .{ decoded_name, n.name },
                            );
                            defer self.allocator.free(msg);
                            try self.emitRowHit(ri, tok, decoded_name, msg);
                        }
                    }
                },
                else => {},
            }
        }
    }

    fn checkNameRef(
        self: *Walker,
        node: ?Ast.Node.Index,
        tok: Ast.TokenIndex,
        ref_name: []const u8,
        dotted_opt: ?[]const u8,
        kind_label: []const u8,
    ) !void {
        const dotted = dotted_opt orelse ref_name;
        const is_direct_callee = if (node) |n| (self.callee_expr != null and self.callee_expr.? == n) else false;
        for (self.rows, 0..) |row, ri| {
            if (!self.rowActiveHere(ri)) continue;
            switch (row.rule) {
                .names_only_in_owners => |names| {
                    for (names) |n| {
                        if (!matchDottedSuffix(n.name, dotted) and !std.mem.eql(u8, n.name, ref_name)) continue;
                        if (n.arg != null) {
                            // Direct call is checked by the call handler for argument matching;
                            // any non-call reference (aliasing, @call) fails closed (F1).
                            if (is_direct_callee) continue;
                            const msg = try std.fmt.allocPrint(
                                self.allocator,
                                "{s} '{s}' with arg-restricted rule referenced outside direct call",
                                .{ kind_label, dotted },
                            );
                            defer self.allocator.free(msg);
                            try self.emitRowHit(ri, tok, n.name, msg);
                            continue;
                        }
                        const msg = try std.fmt.allocPrint(
                            self.allocator,
                            "{s} '{s}' is restricted to owners",
                            .{ kind_label, dotted },
                        );
                        defer self.allocator.free(msg);
                        try self.emitRowHit(ri, tok, n.name, msg);
                    }
                },
                else => {},
            }
        }
    }

    /// Recursively inspects an index, slice-bound, or map-lookup-arg expression for any
    /// `.field_access` whose field is restricted by `no_index_by_field` (F5).
    fn checkNoIndexExpr(self: *Walker, expr_in: Ast.Node.Index, context_label: []const u8) anyerror!void {
        const tree = self.tree;
        const expr = unwrapParens(tree, expr_in);
        switch (tree.nodeTag(expr)) {
            .field_access => {
                const pair = tree.nodeData(expr).node_and_token;
                const dec = try decodeIdentBorrowed(self.scratch, tree.tokenSlice(pair[1]));
                for (self.rows, 0..) |row, ri| {
                    if (!self.rowActiveHere(ri)) continue;
                    switch (row.rule) {
                        .no_index_by_field => |fields| {
                            if (listContains(fields, dec.slice)) {
                                const msg = try std.fmt.allocPrint(
                                    self.allocator,
                                    "{s} by field '.{s}' is restricted to owners",
                                    .{ context_label, dec.slice },
                                );
                                defer self.allocator.free(msg);
                                try self.emitRowHit(ri, pair[1], dec.slice, msg);
                            }
                        },
                        else => {},
                    }
                }
                try self.checkNoIndexExpr(pair[0], context_label);
            },
            .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
                const bname = tree.tokenSlice(tree.nodeMainToken(expr));
                var pbuf: [2]Ast.Node.Index = undefined;
                const params = tree.builtinCallParams(&pbuf, expr) orelse &.{};
                if (std.mem.eql(u8, bname, "@field") and params.len == 2) {
                    const name_node = unwrapParens(tree, params[1]);
                    if (try decodeStringNode(self.allocator, tree, name_node)) |decoded| {
                        defer self.allocator.free(decoded);
                        for (self.rows, 0..) |row, ri| {
                            if (!self.rowActiveHere(ri)) continue;
                            switch (row.rule) {
                                .no_index_by_field => |fields| {
                                    if (listContains(fields, decoded)) {
                                        const msg = try std.fmt.allocPrint(
                                            self.allocator,
                                            "{s} by field '.{s}' is restricted to owners",
                                            .{ context_label, decoded },
                                        );
                                        defer self.allocator.free(msg);
                                        try self.emitRowHit(ri, tree.nodeMainToken(expr), decoded, msg);
                                    }
                                },
                                else => {},
                            }
                        }
                    }
                }
                for (params) |p| try self.checkNoIndexExpr(p, context_label);
            },
            .call_one, .call_one_comma, .call, .call_comma => {
                var cbuf: [1]Ast.Node.Index = undefined;
                const c = tree.fullCall(&cbuf, expr).?;
                for (c.ast.params) |p| try self.checkNoIndexExpr(p, context_label);
            },
            .add,
            .sub,
            .mul,
            .div,
            .mod,
            .add_wrap,
            .sub_wrap,
            .mul_wrap,
            .add_sat,
            .sub_sat,
            .mul_sat,
            .shl,
            .shl_sat,
            .shr,
            .bit_and,
            .bit_xor,
            .bit_or,
            .@"orelse",
            .@"catch",
            .array_access,
            => {
                const pair = tree.nodeData(expr).node_and_node;
                try self.checkNoIndexExpr(pair[0], context_label);
                try self.checkNoIndexExpr(pair[1], context_label);
            },
            .negation, .negation_wrap, .bit_not, .@"try", .deref => {
                try self.checkNoIndexExpr(tree.nodeData(expr).node, context_label);
            },
            .unwrap_optional => {
                try self.checkNoIndexExpr(tree.nodeData(expr).node_and_token[0], context_label);
            },
            .if_simple, .@"if" => {
                const fi = tree.fullIf(expr).?;
                try self.checkNoIndexExpr(fi.ast.then_expr, context_label);
                if (fi.ast.else_expr.unwrap()) |el| try self.checkNoIndexExpr(el, context_label);
            },
            else => {},
        }
    }

    fn checkNonCalleeRef(self: *Walker, node: Ast.Node.Index, tok: Ast.TokenIndex, last_name: []const u8) !void {
        if (self.callee_expr) |ce| {
            if (ce == node) return;
        }
        for (self.rows, 0..) |row, ri| {
            if (!self.rowActiveHere(ri)) continue;
            switch (row.rule) {
                .catch_must_propagate => |prop| {
                    const callees = prop.callees orelse continue;
                    if (listContains(callees, last_name)) {
                        const msg = try std.fmt.allocPrint(
                            self.allocator,
                            "callee '{s}' referenced outside direct call",
                            .{last_name},
                        );
                        defer self.allocator.free(msg);
                        try self.emitRowHit(ri, tok, last_name, msg);
                    }
                },
                else => {},
            }
        }
    }

    fn checkPropagation(
        self: *Walker,
        tok: Ast.TokenIndex,
        lhs_expr: Ast.Node.Index,
        rhs_expr: Ast.Node.Index,
        capture_name: ?[]const u8,
        form_label: []const u8,
    ) !void {
        var call_buf: [1]Ast.Node.Index = undefined;
        const lhs_unwrapped = unwrapParens(self.tree, lhs_expr);
        var lhs_callee_name: ?[]u8 = null;
        defer if (lhs_callee_name) |s| self.allocator.free(s);
        if (self.tree.fullCall(&call_buf, lhs_unwrapped)) |c| {
            lhs_callee_name = try calleeLastName(self.allocator, self.tree, c.ast.fn_expr);
        }

        for (self.rows, 0..) |row, ri| {
            if (!self.rowActiveHere(ri)) continue;
            switch (row.rule) {
                .catch_must_propagate => |prop| {
                    if (prop.callees) |callees| {
                        const cname = lhs_callee_name orelse continue;
                        if (!listContains(callees, cname)) continue;
                    }
                    if (!try isValidPropagationExpr(self.allocator, self.tree, rhs_expr, capture_name, prop.mappers)) {
                        const msg = try std.fmt.allocPrint(
                            self.allocator,
                            "{s} must propagate error (return e / return error.X / listed mapper / unreachable)",
                            .{form_label},
                        );
                        defer self.allocator.free(msg);
                        try self.emitRowHit(ri, tok, lhs_callee_name, msg);
                    }
                },
                else => {},
            }
        }
    }

    fn visitOpt(self: *Walker, opt: Ast.Node.OptionalIndex, container_scope: bool) anyerror!void {
        if (opt.unwrap()) |n| try self.visitNode(n, container_scope);
    }

    fn visitNode(self: *Walker, node: Ast.Node.Index, container_scope: bool) anyerror!void {
        const tree = self.tree;
        const tag = tree.nodeTag(node);
        const main_tok = tree.nodeMainToken(node);

        switch (tag) {
            .root => {
                for (tree.rootDecls()) |decl| {
                    try self.visitNode(decl, true);
                }
            },
            .test_decl => {
                const pair = tree.nodeData(node).opt_token_and_node;
                const saved_test = self.in_test;
                self.in_test = true;
                defer self.in_test = saved_test;

                if (pair[0].unwrap()) |name_tok| {
                    const raw = tree.tokenSlice(name_tok);
                    if (tree.tokenTag(name_tok) == .string_literal) {
                        const decoded = try std.zig.string_literal.parseAlloc(self.allocator, raw);
                        defer self.allocator.free(decoded);
                        const label = try std.fmt.allocPrint(self.allocator, "test:{s}", .{decoded});
                        defer self.allocator.free(label);
                        try self.pushDecl(label);
                    } else {
                        const decoded = try decodeIdent(self.allocator, raw);
                        defer self.allocator.free(decoded);
                        const label = try std.fmt.allocPrint(self.allocator, "test:{s}", .{decoded});
                        defer self.allocator.free(label);
                        try self.pushDecl(label);
                    }
                } else {
                    try self.pushDecl("test");
                }
                defer self.popDecl();

                try self.visitNode(pair[1], false);
            },
            .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
                const vd = tree.fullVarDecl(node).?;
                const name_tok = vd.ast.mut_token + 1;
                const var_name = try decodeIdent(self.allocator, tree.tokenSlice(name_tok));
                defer self.allocator.free(var_name);

                // Push container-level declarations (and local named container declarations like
                // `const Helper = struct { ... }`) onto the decl stack.
                const init_is_container = if (vd.ast.init_node.unwrap()) |init_n| switch (tree.nodeTag(init_n)) {
                    .container_decl,
                    .container_decl_trailing,
                    .container_decl_two,
                    .container_decl_two_trailing,
                    .container_decl_arg,
                    .container_decl_arg_trailing,
                    .tagged_union,
                    .tagged_union_trailing,
                    .tagged_union_two,
                    .tagged_union_two_trailing,
                    .tagged_union_enum_tag,
                    .tagged_union_enum_tag_trailing,
                    => true,
                    else => false,
                } else false;

                const pushed = container_scope or init_is_container;
                if (pushed) try self.pushDecl(var_name);
                defer if (pushed) self.popDecl();

                try self.checkDeclName(name_tok, var_name);
                try self.visitOpt(vd.ast.type_node, false);
                try self.visitOpt(vd.ast.align_node, false);
                try self.visitOpt(vd.ast.addrspace_node, false);
                try self.visitOpt(vd.ast.section_node, false);
                try self.visitOpt(vd.ast.init_node, false);
            },
            .fn_decl => {
                const pair = tree.nodeData(node).node_and_node;
                var pbuf: [1]Ast.Node.Index = undefined;
                const fp = tree.fullFnProto(&pbuf, pair[0]).?;
                const pushed = fp.name_token != null;
                if (fp.name_token) |ntok| {
                    const fn_name = try decodeIdent(self.allocator, tree.tokenSlice(ntok));
                    defer self.allocator.free(fn_name);
                    try self.pushDecl(fn_name);
                    try self.checkDeclName(ntok, fn_name);
                }
                defer if (pushed) self.popDecl();

                try self.visitFnProtoChildren(fp);
                try self.visitNode(pair[1], false);
            },
            .fn_proto_simple, .fn_proto_multi, .fn_proto_one, .fn_proto => {
                var pbuf: [1]Ast.Node.Index = undefined;
                const fp = tree.fullFnProto(&pbuf, node).?;
                if (fp.name_token) |ntok| {
                    const fn_name = try decodeIdent(self.allocator, tree.tokenSlice(ntok));
                    defer self.allocator.free(fn_name);
                    if (container_scope) {
                        try self.pushDecl(fn_name);
                        defer self.popDecl();
                        try self.checkDeclName(ntok, fn_name);
                        try self.visitFnProtoChildren(fp);
                        return;
                    }
                    try self.checkDeclName(ntok, fn_name);
                }
                try self.visitFnProtoChildren(fp);
            },
            .container_decl,
            .container_decl_trailing,
            .container_decl_two,
            .container_decl_two_trailing,
            .container_decl_arg,
            .container_decl_arg_trailing,
            .tagged_union,
            .tagged_union_trailing,
            .tagged_union_two,
            .tagged_union_two_trailing,
            .tagged_union_enum_tag,
            .tagged_union_enum_tag_trailing,
            => {
                var cbuf: [2]Ast.Node.Index = undefined;
                const cd = tree.fullContainerDecl(&cbuf, node).?;
                try self.visitOpt(cd.ast.arg, false);
                for (cd.ast.members) |m| {
                    try self.visitNode(m, true);
                }
            },
            .container_field_init, .container_field_align, .container_field => {
                const cf = tree.fullContainerField(node).?;
                try self.visitOpt(cf.ast.type_expr, false);
                try self.visitOpt(cf.ast.align_expr, false);
                try self.visitOpt(cf.ast.value_expr, false);
            },
            .block_two, .block_two_semicolon, .block, .block_semicolon => {
                var bbuf: [2]Ast.Node.Index = undefined;
                const stmts = tree.blockStatements(&bbuf, node) orelse &.{};
                for (stmts) |s| try self.visitNode(s, false);
            },
            .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
                const bname = tree.tokenSlice(main_tok);
                var pbuf: [2]Ast.Node.Index = undefined;
                const params = tree.builtinCallParams(&pbuf, node) orelse &.{};

                // 1. `no_builtin` rule check
                if (self.has_builtin_rule) {
                    for (self.rows, 0..) |row, ri| {
                        if (!self.rowActiveHere(ri)) continue;
                        switch (row.rule) {
                            .no_builtin => |list| {
                                if (listContains(list, bname)) {
                                    const msg = try std.fmt.allocPrint(self.allocator, "forbidden builtin '{s}'", .{bname});
                                    defer self.allocator.free(msg);
                                    try self.emitRowHit(ri, main_tok, bname, msg);
                                }
                            },
                            else => {},
                        }
                    }
                }

                // 2. `@errorFromInt` -> ZC-COMPUTED
                if (std.mem.eql(u8, bname, "@errorFromInt")) {
                    try self.emitComputedHit(main_tok, "@errorFromInt", "computed @errorFromInt is forbidden without allow entry");
                }

                // 3. `@field(obj, name_expr)` -> literal decoded to names_only_in_owners; non-literal -> ZC-COMPUTED
                if (std.mem.eql(u8, bname, "@field") and params.len == 2) {
                    const name_node = unwrapParens(tree, params[1]);
                    if (try decodeStringNode(self.allocator, tree, name_node)) |decoded| {
                        defer self.allocator.free(decoded);
                        const obj_dotted = try extractDottedPath(self.allocator, tree, params[0]);
                        defer if (obj_dotted) |od| self.allocator.free(od);
                        const full_dotted = if (obj_dotted) |od|
                            try std.fmt.allocPrint(self.allocator, "{s}.{s}", .{ od, decoded })
                        else
                            null;
                        defer if (full_dotted) |fd| self.allocator.free(fd);
                        try self.checkNameRef(null, main_tok, decoded, full_dotted, "@field");
                    } else {
                        try self.emitComputedHit(main_tok, "@field", "computed @field name is forbidden without allow entry");
                    }
                }

                // 4. `@import(lit)` -> literal decoded to names_only_in_owners
                if (std.mem.eql(u8, bname, "@import") and params.len == 1) {
                    const mod_node = unwrapParens(tree, params[0]);
                    if (try decodeStringNode(self.allocator, tree, mod_node)) |decoded| {
                        defer self.allocator.free(decoded);
                        try self.checkNameRef(null, main_tok, decoded, decoded, "@import");
                    }
                }

                const saved_pc = self.propagated_call;
                self.propagated_call = null;
                defer self.propagated_call = saved_pc;
                for (params) |p| try self.visitNode(p, false);
            },
            .identifier => {
                if (self.has_names_rule or self.has_catch_rule) {
                    const dec = try decodeIdentBorrowed(self.scratch, tree.tokenSlice(main_tok));
                    if (self.has_names_rule) try self.checkNameRef(node, main_tok, dec.slice, dec.slice, "identifier");
                    if (self.has_catch_rule) try self.checkNonCalleeRef(node, main_tok, dec.slice);
                }
            },
            .field_access => {
                const pair = tree.nodeData(node).node_and_token;
                if (self.has_names_rule or self.has_catch_rule) {
                    const dec = try decodeIdentBorrowed(self.scratch, tree.tokenSlice(pair[1]));
                    if (self.has_names_rule) {
                        const full_dotted = try extractDottedPath(self.scratch, tree, node);
                        try self.checkNameRef(node, pair[1], dec.slice, full_dotted, "field access");
                    }
                    if (self.has_catch_rule) try self.checkNonCalleeRef(node, pair[1], dec.slice);
                }

                // Descend into LHS (clearing `callee_expr` since LHS itself is receiver, not the call target).
                const saved_ce = self.callee_expr;
                self.callee_expr = null;
                defer self.callee_expr = saved_ce;
                try self.visitNode(pair[0], false);
            },
            .error_value => {
                if (self.has_names_rule) {
                    const tok = main_tok + 2;
                    const dec = try decodeIdentBorrowed(self.scratch, tree.tokenSlice(tok));
                    const dotted = try std.fmt.allocPrint(self.scratch, "error.{s}", .{dec.slice});
                    try self.checkNameRef(null, tok, dec.slice, dotted, "error value");
                }
            },
            .enum_literal => {
                if (self.has_names_rule) {
                    const dec = try decodeIdentBorrowed(self.scratch, tree.tokenSlice(main_tok));
                    const dotted = try std.fmt.allocPrint(self.scratch, ".{s}", .{dec.slice});
                    try self.checkNameRef(null, main_tok, dec.slice, dotted, "enum literal");
                }
            },
            .call_one, .call_one_comma, .call, .call_comma => {
                var cbuf: [1]Ast.Node.Index = undefined;
                const call = tree.fullCall(&cbuf, node).?;
                const callee_unwrapped = unwrapParens(tree, call.ast.fn_expr);

                // 1. `names_only_in_owners` with `.arg != null`
                if (self.has_names_rule) {
                    const callee_dotted = try extractDottedPath(self.scratch, tree, callee_unwrapped);
                    const callee_last = try calleeLastName(self.scratch, tree, callee_unwrapped);

                    if (callee_dotted != null or callee_last != null) {
                        const dotted = callee_dotted orelse callee_last.?;
                        const last = callee_last orelse callee_dotted.?;
                        for (self.rows, 0..) |row, ri| {
                            if (!self.rowActiveHere(ri)) continue;
                            switch (row.rule) {
                                .names_only_in_owners => |names| {
                                    for (names) |n| {
                                        const want_arg = n.arg orelse continue;
                                        if (!matchDottedSuffix(n.name, dotted) and !std.mem.eql(u8, n.name, last)) continue;
                                        for (call.ast.params) |arg_node| {
                                            const arg_dotted = (try extractDottedPath(self.scratch, tree, arg_node)) orelse continue;
                                            if (std.mem.eql(u8, arg_dotted, want_arg)) {
                                                const msg = try std.fmt.allocPrint(
                                                    self.allocator,
                                                    "call '{s}(..., {s}, ...)' is restricted to owners",
                                                    .{ dotted, want_arg },
                                                );
                                                defer self.allocator.free(msg);
                                                try self.emitRowHit(ri, main_tok, n.name, msg);
                                                break;
                                            }
                                        }
                                    }
                                },
                                else => {},
                            }
                        }
                    }
                }

                // 2. `catch_must_propagate`: listed callees must be directly handled (F2).
                if (self.has_catch_rule) {
                    if (try calleeLastName(self.scratch, tree, callee_unwrapped)) |last_name| {
                        const is_handled = self.propagated_call != null and self.propagated_call.? == node;
                        if (!is_handled) {
                            for (self.rows, 0..) |row, ri| {
                                if (!self.rowActiveHere(ri)) continue;
                                switch (row.rule) {
                                    .catch_must_propagate => |prop| {
                                        const callees = prop.callees orelse continue;
                                        if (listContains(callees, last_name)) {
                                            const msg = try std.fmt.allocPrint(
                                                self.allocator,
                                                "call to '{s}' must be directly handled by try/catch/if-else/while-else/return",
                                                .{last_name},
                                            );
                                            defer self.allocator.free(msg);
                                            try self.emitRowHit(ri, main_tok, last_name, msg);
                                        }
                                    },
                                    else => {},
                                }
                            }
                        }
                    }
                }

                // 3. `no_index_by_field` on map methods: `m.get(x.slot)`, `m.get(@as(u32, x.slot))`, etc. (F5)
                if (self.has_index_rule and tree.nodeTag(callee_unwrapped) == .field_access and call.ast.params.len >= 1) {
                    const method_tok = tree.nodeData(callee_unwrapped).node_and_token[1];
                    const method_dec = try decodeIdentBorrowed(self.scratch, tree.tokenSlice(method_tok));
                    if (listContains(&MAP_LOOKUP_METHODS, method_dec.slice)) {
                        try self.checkNoIndexExpr(call.ast.params[0], "lookup");
                    }
                }

                // Visit callee with `callee_expr` set, then visit arguments with `callee_expr = null`.
                const saved_ce = self.callee_expr;
                const saved_pc = self.propagated_call;
                self.propagated_call = null;
                defer self.propagated_call = saved_pc;
                self.callee_expr = callee_unwrapped;
                try self.visitNode(call.ast.fn_expr, false);
                self.callee_expr = null;
                for (call.ast.params) |arg| try self.visitNode(arg, false);
                self.callee_expr = saved_ce;
            },
            .array_access => {
                const pair = tree.nodeData(node).node_and_node;
                if (self.has_index_rule) {
                    try self.checkNoIndexExpr(pair[1], "indexing");
                }
                try self.visitNode(pair[0], false);
                try self.visitNode(pair[1], false);
            },
            .@"catch" => {
                const pair = tree.nodeData(node).node_and_node;
                var cap_name: ?[]u8 = null;
                defer if (cap_name) |c| self.allocator.free(c);
                if (main_tok + 2 < tree.tokens.len and tree.tokenTag(main_tok + 1) == .pipe) {
                    cap_name = try decodeIdent(self.allocator, tree.tokenSlice(main_tok + 2));
                }
                try self.checkPropagation(main_tok, pair[0], pair[1], cap_name, "catch");
                const saved_pc = self.propagated_call;
                self.propagated_call = unwrapParens(tree, pair[0]);
                try self.visitNode(pair[0], false);
                self.propagated_call = saved_pc;
                try self.visitNode(pair[1], false);
            },
            .if_simple, .@"if" => {
                const full_if = tree.fullIf(node).?;
                const has_err_else = full_if.error_token != null and full_if.ast.else_expr.unwrap() != null;
                if (has_err_else) {
                    const cap_name = try decodeIdent(self.allocator, tree.tokenSlice(full_if.error_token.?));
                    defer self.allocator.free(cap_name);
                    try self.checkPropagation(full_if.else_token, full_if.ast.cond_expr, full_if.ast.else_expr.unwrap().?, cap_name, "if-else error capture");
                }
                const saved_pc = self.propagated_call;
                self.propagated_call = if (has_err_else) unwrapParens(tree, full_if.ast.cond_expr) else null;
                try self.visitNode(full_if.ast.cond_expr, false);
                self.propagated_call = saved_pc;
                try self.visitNode(full_if.ast.then_expr, false);
                try self.visitOpt(full_if.ast.else_expr, false);
            },
            .while_simple, .while_cont, .@"while" => {
                const w = tree.fullWhile(node).?;
                const has_err_else = w.error_token != null and w.ast.else_expr.unwrap() != null;
                if (has_err_else) {
                    const cap_name = try decodeIdent(self.allocator, tree.tokenSlice(w.error_token.?));
                    defer self.allocator.free(cap_name);
                    try self.checkPropagation(w.else_token, w.ast.cond_expr, w.ast.else_expr.unwrap().?, cap_name, "while-else error capture");
                }
                const saved_pc = self.propagated_call;
                self.propagated_call = if (has_err_else) unwrapParens(tree, w.ast.cond_expr) else null;
                try self.visitNode(w.ast.cond_expr, false);
                self.propagated_call = saved_pc;
                try self.visitOpt(w.ast.cont_expr, false);
                try self.visitNode(w.ast.then_expr, false);
                try self.visitOpt(w.ast.else_expr, false);
            },
            .for_simple, .@"for" => {
                const f = tree.fullFor(node).?;
                for (f.ast.inputs) |inp| try self.visitNode(inp, false);
                try self.visitNode(f.ast.then_expr, false);
                try self.visitOpt(f.ast.else_expr, false);
            },
            .for_range => {
                const pair = tree.nodeData(node).node_and_opt_node;
                try self.visitNode(pair[0], false);
                try self.visitOpt(pair[1], false);
            },
            .@"switch", .switch_comma => {
                const sw = tree.fullSwitch(node).?;
                try self.visitNode(sw.ast.condition, false);
                for (sw.ast.cases) |c| try self.visitNode(c, false);
            },
            .switch_case_one, .switch_case_inline_one, .switch_case, .switch_case_inline => {
                const sc = tree.fullSwitchCase(node).?;
                for (sc.ast.values) |v| try self.visitNode(v, false);
                try self.visitNode(sc.ast.target_expr, false);
            },
            .struct_init_one, .struct_init_one_comma, .struct_init_dot_two, .struct_init_dot_two_comma, .struct_init_dot, .struct_init_dot_comma, .struct_init, .struct_init_comma => {
                var sbuf: [2]Ast.Node.Index = undefined;
                const si = tree.fullStructInit(&sbuf, node).?;
                try self.visitOpt(si.ast.type_expr, false);
                for (si.ast.fields) |f| try self.visitNode(f, false);
            },
            .array_init_one, .array_init_one_comma, .array_init_dot_two, .array_init_dot_two_comma, .array_init_dot, .array_init_dot_comma, .array_init, .array_init_comma => {
                var abuf: [2]Ast.Node.Index = undefined;
                const ai = tree.fullArrayInit(&abuf, node).?;
                try self.visitOpt(ai.ast.type_expr, false);
                for (ai.ast.elements) |e| try self.visitNode(e, false);
            },
            .slice_open, .slice, .slice_sentinel => {
                const sl = tree.fullSlice(node).?;
                if (self.has_index_rule) {
                    try self.checkNoIndexExpr(sl.ast.start, "slicing");
                    if (sl.ast.end.unwrap()) |end_node| {
                        try self.checkNoIndexExpr(end_node, "slicing");
                    }
                }
                try self.visitNode(sl.ast.sliced, false);
                try self.visitNode(sl.ast.start, false);
                try self.visitOpt(sl.ast.end, false);
                try self.visitOpt(sl.ast.sentinel, false);
            },
            .array_type, .array_type_sentinel => {
                const at = tree.fullArrayType(node).?;
                try self.visitNode(at.ast.elem_count, false);
                try self.visitOpt(at.ast.sentinel, false);
                try self.visitNode(at.ast.elem_type, false);
            },
            .ptr_type_aligned, .ptr_type_sentinel, .ptr_type, .ptr_type_bit_range => {
                const pt = tree.fullPtrType(node).?;
                try self.visitOpt(pt.ast.align_node, false);
                try self.visitOpt(pt.ast.addrspace_node, false);
                try self.visitOpt(pt.ast.sentinel, false);
                try self.visitOpt(pt.ast.bit_range_start, false);
                try self.visitOpt(pt.ast.bit_range_end, false);
                try self.visitNode(pt.ast.child_type, false);
            },
            .assign_destructure => {
                const ad = tree.assignDestructure(node);
                for (ad.ast.variables) |v| try self.visitNode(v, false);
                try self.visitNode(ad.ast.value_expr, false);
            },
            .asm_simple, .@"asm" => {
                const a = tree.fullAsm(node).?;
                try self.visitNode(a.ast.template, false);
                for (a.ast.items) |it| try self.visitNode(it, false);
                try self.visitOpt(a.ast.clobbers, false);
            },
            .asm_output => {
                try self.visitOpt(tree.nodeData(node).opt_node_and_token[0], false);
            },
            .asm_input => {
                try self.visitNode(tree.nodeData(node).node_and_token[0], false);
            },
            // Unary `.node` children
            .@"errdefer",
            .@"defer",
            .bool_not,
            .negation,
            .bit_not,
            .negation_wrap,
            .address_of,
            .optional_type,
            .deref,
            .@"suspend",
            .@"resume",
            .@"comptime",
            .@"nosuspend",
            => {
                try self.visitNode(tree.nodeData(node).node, false);
            },
            .@"try" => {
                const child = tree.nodeData(node).node;
                const saved_pc = self.propagated_call;
                self.propagated_call = unwrapParens(tree, child);
                defer self.propagated_call = saved_pc;
                try self.visitNode(child, false);
            },
            .@"return" => {
                if (tree.nodeData(node).opt_node.unwrap()) |child| {
                    const saved_pc = self.propagated_call;
                    self.propagated_call = unwrapParens(tree, child);
                    defer self.propagated_call = saved_pc;
                    try self.visitNode(child, false);
                }
            },
            .@"break" => {
                try self.visitOpt(tree.nodeData(node).opt_token_and_opt_node[1], false);
            },
            .@"continue" => {
                try self.visitOpt(tree.nodeData(node).opt_token_and_opt_node[1], false);
            },
            .grouped_expression, .unwrap_optional => {
                try self.visitNode(tree.nodeData(node).node_and_token[0], false);
            },
            .anyframe_type => {
                try self.visitNode(tree.nodeData(node).token_and_node[1], false);
            },
            // Binary `.node_and_node` children
            .equal_equal,
            .bang_equal,
            .less_than,
            .greater_than,
            .less_or_equal,
            .greater_or_equal,
            .assign_mul,
            .assign_div,
            .assign_mod,
            .assign_add,
            .assign_sub,
            .assign_shl,
            .assign_shl_sat,
            .assign_shr,
            .assign_bit_and,
            .assign_bit_xor,
            .assign_bit_or,
            .assign_mul_wrap,
            .assign_add_wrap,
            .assign_sub_wrap,
            .assign_mul_sat,
            .assign_add_sat,
            .assign_sub_sat,
            .assign,
            .merge_error_sets,
            .mul,
            .div,
            .mod,
            .mul_wrap,
            .mul_sat,
            .add,
            .sub,
            .array_cat,
            .add_wrap,
            .sub_wrap,
            .add_sat,
            .sub_sat,
            .shl,
            .shl_sat,
            .shr,
            .bit_and,
            .bit_xor,
            .bit_or,
            .@"orelse",
            .bool_and,
            .bool_or,
            .switch_range,
            .error_union,
            => {
                const pair = tree.nodeData(node).node_and_node;
                try self.visitNode(pair[0], false);
                try self.visitNode(pair[1], false);
            },
            // Leaf nodes with no child AST expressions
            .anyframe_literal,
            .char_literal,
            .number_literal,
            .unreachable_literal,
            .string_literal,
            .multiline_string_literal,
            .error_set_decl,
            => {},
        }
    }

    fn visitFnProtoChildren(self: *Walker, fp: Ast.full.FnProto) anyerror!void {
        for (fp.ast.params) |p| try self.visitNode(p, false);
        try self.visitOpt(fp.ast.align_expr, false);
        try self.visitOpt(fp.ast.addrspace_expr, false);
        try self.visitOpt(fp.ast.section_expr, false);
        try self.visitOpt(fp.ast.callconv_expr, false);
        try self.visitOpt(fp.ast.return_type, false);
    }
};

/// Validates raw file bytes, tokenizes/parses with `std.zig.Ast`, decodes all string/quoted-ident
/// escapes, and runs every active row + `ZC-COMPUTED` over the parsed tree.
pub fn checkBytes(
    allocator: std.mem.Allocator,
    rel_path: []const u8,
    bytes: []const u8,
    rows: []const root.Row,
    computed_allow: []const root.Allow,
    state: *RunState,
    report: *root.Report,
) !void {
    report.files_checked += 1;

    // 1. ZC-BYTES: size, NUL byte, valid UTF-8
    if (bytes.len > walk.MAX_FILE_BYTES) {
        try report.addFinding(allocator, rel_path, 1, 1, "ZC-BYTES", "file exceeds 16 MiB limit", "");
        return;
    }
    if (std.mem.indexOfScalar(u8, bytes, 0)) |nul_pos| {
        const lc = lineColFromOffset(bytes, nul_pos);
        try report.addFinding(allocator, rel_path, lc.line, lc.col, "ZC-BYTES", "NUL byte in Zig source file", "");
        return;
    }
    if (!std.unicode.utf8ValidateSlice(bytes)) {
        try report.addFinding(allocator, rel_path, 1, 1, "ZC-BYTES", "invalid UTF-8 sequence in Zig source file", "");
        return;
    }

    // Record scope hits and file-level owners for this path before parsing.
    const is_test_file = isTestFilePath(rel_path);
    for (rows, 0..) |row, ri| {
        if (pathInScope(rel_path, row.scope)) {
            if (row.include_tests or !is_test_file) {
                state.row_file_hits[ri] += 1;
            }
        }
        for (row.owners, 0..) |owner, oi| {
            if (owner.decl == null and sitePathMatches(rel_path, owner.path)) {
                state.owner_seen[ri][oi] = true;
            }
        }
    }

    const source_z = try allocator.allocSentinel(u8, bytes.len, 0);
    defer allocator.free(source_z);
    @memcpy(source_z, bytes);

    var scratch_arena = std.heap.ArenaAllocator.init(allocator);
    defer scratch_arena.deinit();
    const scratch = scratch_arena.allocator();

    // 2. ZC-PARSE: parse with `std.zig.Ast`.
    var tree = try Ast.parse(scratch, source_z, .{ .mode = .zig });

    // 3. ZC-PARSE: single-pass token validation for `.invalid` tokens and string/quoted-ident escapes.
    var had_token_err = false;
    for (0..tree.tokens.len) |ti_usize| {
        const ti: Ast.TokenIndex = @intCast(ti_usize);
        const ttag = tree.tokenTag(ti);
        if (ttag == .invalid) {
            const lc = tokenLineCol(&tree, ti);
            try report.addFinding(allocator, rel_path, lc.line, lc.col, "ZC-PARSE", "invalid lexical token in Zig source", "");
            had_token_err = true;
        } else if (ttag == .string_literal) {
            const raw = tree.tokenSlice(ti);
            // Fast path: only string literals containing `\` can have invalid escapes.
            if (std.mem.indexOfScalar(u8, raw, '\\') != null) {
                _ = std.zig.string_literal.parseAlloc(scratch, raw) catch |err| switch (err) {
                    error.OutOfMemory => return err,
                    else => {
                        const lc = tokenLineCol(&tree, ti);
                        try report.addFinding(allocator, rel_path, lc.line, lc.col, "ZC-PARSE", "invalid escape sequence in string literal", "");
                        had_token_err = true;
                    },
                };
            }
        } else if (ttag == .identifier) {
            const raw = tree.tokenSlice(ti);
            if (raw.len >= 2 and raw[0] == '@' and raw[1] == '"') {
                _ = std.zig.string_literal.parseAlloc(scratch, raw[1..]) catch |err| switch (err) {
                    error.OutOfMemory => return err,
                    else => {
                        const lc = tokenLineCol(&tree, ti);
                        try report.addFinding(allocator, rel_path, lc.line, lc.col, "ZC-PARSE", "invalid escape sequence in quoted identifier", "");
                        had_token_err = true;
                    },
                };
            }
        }
    }
    if (had_token_err) return;

    if (tree.errors.len > 0) {
        for (tree.errors) |perr| {
            const lc = tokenLineCol(&tree, perr.token);
            const msg = try std.fmt.allocPrint(allocator, "Zig parse error: {s}", .{@tagName(perr.tag)});
            defer allocator.free(msg);
            try report.addFinding(allocator, rel_path, lc.line, lc.col, "ZC-PARSE", msg, "");
        }
        return;
    }

    var has_names_rule = false;
    var has_catch_rule = false;
    var has_index_rule = false;
    var has_builtin_rule = false;
    var has_decl_owners = false;
    for (rows) |row| {
        if (!pathInScope(rel_path, row.scope)) continue;
        if (!row.include_tests and is_test_file) continue;
        switch (row.rule) {
            .names_only_in_owners => has_names_rule = true,
            .catch_must_propagate => has_catch_rule = true,
            .no_index_by_field => has_index_rule = true,
            .no_builtin => has_builtin_rule = true,
        }
        for (row.owners) |owner| {
            if (owner.decl != null and sitePathMatches(rel_path, owner.path)) has_decl_owners = true;
        }
    }

    // 5. Walk AST and evaluate all active rules + ZC-COMPUTED.
    var walker: Walker = .{
        .allocator = allocator,
        .scratch = scratch,
        .rel_path = rel_path,
        .is_test_file = is_test_file,
        .tree = &tree,
        .rows = rows,
        .computed_allow = computed_allow,
        .state = state,
        .report = report,
        .has_names_rule = has_names_rule,
        .has_catch_rule = has_catch_rule,
        .has_index_rule = has_index_rule,
        .has_builtin_rule = has_builtin_rule,
        .has_decl_owners = has_decl_owners,
    };
    defer walker.deinit();

    try walker.visitNode(.root, true);
}
