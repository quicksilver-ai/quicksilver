// SPDX-License-Identifier: Apache-2.0
//! AST-based rule engine for `src/zigcheck/`.
//!
//! Every rule operates on `std.zig.Ast` after validating UTF-8 / NUL / size (`ZC-BYTES`),
//! `.invalid` tokens + `Ast.parse` errors + `string_literal.parseAlloc` escapes (`ZC-PARSE`),
//! and computed `@field` / `@errorFromInt` sites (`ZC-COMPUTED`).
//!
//! Child traversal goes exclusively through `ast.children`, and `names_only_in_owners`
//! operates exclusively over `ast.collectNameTokens` (complete by construction).

const std = @import("std");
const Ast = std.zig.Ast;
const root = @import("root.zig");
const walk = @import("walk.zig");
const ast = @import("ast.zig");

pub const decodeIdent = ast.decodeIdent;
pub const decodeStringNode = ast.decodeStringNode;

/// Maximum delimiter nesting depth (`(`, `{`, `[`) accepted before invoking `std.zig.Ast.parse`.
/// Chosen well below `std.zig.Parse`'s Debug-build stack-overflow threshold so deeply nested
/// inputs fail closed with `ZC-PARSE` instead of crashing the checker.
pub const MAX_NESTING_DEPTH: u32 = 512;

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

fn listContains(list: []const []const u8, needle: []const u8) bool {
    for (list) |item| {
        if (std.mem.eql(u8, item, needle)) return true;
    }
    return false;
}

fn matchersMatch(matchers: []const root.NameMatcher, name: []const u8) bool {
    for (matchers) |m| {
        if (m.matches(name)) return true;
    }
    return false;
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

fn isContainerDeclTag(tag: Ast.Node.Tag) bool {
    return switch (tag) {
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
    };
}

const Walker = struct {
    const FrameAction = struct {
        pop_decl: bool = false,
        restore_in_test: ?bool = null,
        is_container_members: bool = false,
        container_arg: ?Ast.Node.Index = null,
    };

    allocator: std.mem.Allocator,
    scratch: std.mem.Allocator,
    rel_path: []const u8,
    is_test_file: bool,
    tree: *const Ast,
    rows: []const root.Row,
    computed_allow: []const root.Allow,
    state: *RunState,
    report: *root.Report,
    has_builtin_rule: bool = false,
    has_name_rule: bool = false,
    has_decl_owners: bool = false,
    decl_stack: std.ArrayListUnmanaged([]const u8) = .empty,
    frame_stack: std.ArrayListUnmanaged(FrameAction) = .empty,
    in_test: bool = false,
    // Per-token context tables populated only when `has_name_rule == true`.
    decl_names: std.ArrayListUnmanaged([]const u8) = .empty,
    tok_decl_id: []u32 = &.{},
    tok_in_test: []bool = &.{},

    fn initTokenTables(self: *Walker) !void {
        if (!self.has_name_rule) return;
        try self.decl_names.append(self.scratch, "");
        self.tok_decl_id = try self.scratch.alloc(u32, self.tree.tokens.len);
        @memset(self.tok_decl_id, 0);
        self.tok_in_test = try self.scratch.alloc(bool, self.tree.tokens.len);
        @memset(self.tok_in_test, false);
    }

    fn deinit(self: *Walker) void {
        self.decl_stack.deinit(self.scratch);
        self.frame_stack.deinit(self.scratch);
        self.decl_names.deinit(self.scratch);
    }

    fn currentDeclAlloc(self: *const Walker) ![]u8 {
        if (self.decl_stack.items.len == 0) return self.allocator.dupe(u8, "");
        return std.mem.join(self.allocator, ".", self.decl_stack.items);
    }

    fn stampTokenSpan(self: *Walker, node: Ast.Node.Index, mark_test: bool, mark_decl: bool) !void {
        if (!self.has_name_rule or self.tree.tokens.len == 0) return;
        const first: usize = @intCast(self.tree.firstToken(node));
        const last_raw: usize = @intCast(self.tree.lastToken(node));
        if (first >= self.tree.tokens.len) return;
        const end = @min(last_raw + 1, self.tree.tokens.len);
        if (first >= end) return;

        if (mark_test) {
            @memset(self.tok_in_test[first..end], true);
        }
        if (mark_decl) {
            const joined = if (self.decl_stack.items.len == 0)
                ""
            else
                try std.mem.join(self.scratch, ".", self.decl_stack.items);
            const id: u32 = @intCast(self.decl_names.items.len);
            try self.decl_names.append(self.scratch, joined);
            @memset(self.tok_decl_id[first..end], id);
        }
    }

    fn pushDecl(self: *Walker, name: []const u8, node: Ast.Node.Index) !void {
        const copy = try self.scratch.dupe(u8, name);
        try self.decl_stack.append(self.scratch, copy);
        if (self.has_decl_owners) try self.markOwnersSeen();
        try self.stampTokenSpan(node, false, true);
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

    fn rowActiveHere(self: *const Walker, row_i: usize, in_test: bool) bool {
        const row = self.rows[row_i];
        if (!pathInScope(self.rel_path, row.scope)) return false;
        if (!row.include_tests and (self.is_test_file or in_test)) return false;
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

    fn emitRowHitAtDecl(
        self: *Walker,
        row_i: usize,
        tok: Ast.TokenIndex,
        cur_decl: []const u8,
        hit_name: ?[]const u8,
        msg: []const u8,
    ) !void {
        if (self.isOwnedHere(self.rows[row_i], cur_decl)) return;
        if (self.consumeAllow(row_i, cur_decl, hit_name)) return;
        const lc = tokenLineCol(self.tree, tok);
        try self.report.addFinding(self.allocator, self.rel_path, lc.line, lc.col, self.rows[row_i].id, msg, cur_decl);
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
        try self.emitRowHitAtDecl(row_i, tok, cur_decl, hit_name, msg);
    }

    fn emitComputedHit(self: *Walker, tok: Ast.TokenIndex, builtin_name: []const u8, msg: []const u8) !void {
        const cur_decl = try self.currentDeclAlloc();
        defer self.allocator.free(cur_decl);
        if (self.consumeComputedAllow(cur_decl, builtin_name)) return;
        const lc = tokenLineCol(self.tree, tok);
        try self.report.addFinding(self.allocator, self.rel_path, lc.line, lc.col, "ZC-COMPUTED", msg, cur_decl);
    }

    pub fn enter(self: *Walker, node: Ast.Node.Index) !bool {
        const tree = self.tree;
        const tag = tree.nodeTag(node);
        const main_tok = tree.nodeMainToken(node);

        const container_scope = if (self.frame_stack.items.len == 0)
            true
        else blk: {
            const parent = self.frame_stack.items[self.frame_stack.items.len - 1];
            break :blk parent.is_container_members and
                (parent.container_arg == null or parent.container_arg.? != node);
        };

        var action: FrameAction = .{};

        switch (tag) {
            .root => {
                action.is_container_members = true;
            },
            .test_decl => {
                const pair = tree.nodeData(node).opt_token_and_node;
                action.restore_in_test = self.in_test;
                self.in_test = true;
                try self.stampTokenSpan(node, true, false);

                if (pair[0].unwrap()) |name_tok| {
                    const raw = tree.tokenSlice(name_tok);
                    if (tree.tokenTag(name_tok) == .string_literal) {
                        const decoded = try std.zig.string_literal.parseAlloc(self.allocator, raw);
                        defer self.allocator.free(decoded);
                        const label = try std.fmt.allocPrint(self.allocator, "test:{s}", .{decoded});
                        defer self.allocator.free(label);
                        try self.pushDecl(label, node);
                    } else {
                        const decoded = try ast.decodeIdent(self.allocator, raw);
                        defer self.allocator.free(decoded);
                        const label = try std.fmt.allocPrint(self.allocator, "test:{s}", .{decoded});
                        defer self.allocator.free(label);
                        try self.pushDecl(label, node);
                    }
                } else {
                    try self.pushDecl("test", node);
                }
                action.pop_decl = true;
            },
            .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
                const vd = tree.fullVarDecl(node).?;
                const name_tok = vd.ast.mut_token + 1;
                const var_name = try ast.decodeIdent(self.allocator, tree.tokenSlice(name_tok));
                defer self.allocator.free(var_name);

                const init_is_container = if (vd.ast.init_node.unwrap()) |init_n|
                    isContainerDeclTag(tree.nodeTag(init_n))
                else
                    false;

                if (container_scope or init_is_container) {
                    try self.pushDecl(var_name, node);
                    action.pop_decl = true;
                }
            },
            .fn_decl => {
                const pair = tree.nodeData(node).node_and_node;
                var pbuf: [1]Ast.Node.Index = undefined;
                const fp = tree.fullFnProto(&pbuf, pair[0]).?;
                if (fp.name_token) |ntok| {
                    const fn_name = try ast.decodeIdent(self.allocator, tree.tokenSlice(ntok));
                    defer self.allocator.free(fn_name);
                    try self.pushDecl(fn_name, node);
                    action.pop_decl = true;
                }
            },
            .fn_proto_simple, .fn_proto_multi, .fn_proto_one, .fn_proto => {
                var pbuf: [1]Ast.Node.Index = undefined;
                const fp = tree.fullFnProto(&pbuf, node).?;
                if (fp.name_token) |ntok| {
                    if (container_scope) {
                        const fn_name = try ast.decodeIdent(self.allocator, tree.tokenSlice(ntok));
                        defer self.allocator.free(fn_name);
                        try self.pushDecl(fn_name, node);
                        action.pop_decl = true;
                    }
                }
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
                action.is_container_members = true;
                action.container_arg = ast.containerArg(tree, node);
            },
            .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
                const bname = tree.tokenSlice(main_tok);
                var pbuf: [2]Ast.Node.Index = undefined;
                const params = tree.builtinCallParams(&pbuf, node) orelse &.{};

                // 1. `no_builtin` rule check.
                if (self.has_builtin_rule) {
                    for (self.rows, 0..) |row, ri| {
                        if (!self.rowActiveHere(ri, self.in_test)) continue;
                        switch (row.rule) {
                            .no_builtin => |list| {
                                if (listContains(list, bname)) {
                                    const msg = try std.fmt.allocPrint(self.allocator, "forbidden builtin '{s}'", .{bname});
                                    defer self.allocator.free(msg);
                                    try self.emitRowHit(ri, main_tok, bname, msg);
                                }
                            },
                            .names_only_in_owners => {},
                        }
                    }
                }

                // 2. Non-literal argument in any builtin name position (or `@errorFromInt`) -> ZC-COMPUTED.
                // Uses `ast.builtinNamePosition` (exhaustive over `std.zig.BuiltinFn.Tag`) and the
                // same `ast.unwrapNameExpr` helper as `ast.collectNameTokens`.
                switch (ast.builtinNamePosition(bname)) {
                    .none => {},
                    .always => {
                        const msg = try std.fmt.allocPrint(self.allocator, "computed {s} is forbidden without allow entry", .{bname});
                        defer self.allocator.free(msg);
                        try self.emitComputedHit(main_tok, bname, msg);
                    },
                    .arg => |arg_idx| {
                        if (arg_idx < params.len) {
                            const name_node = ast.unwrapNameExpr(tree, params[arg_idx]);
                            if (try ast.decodeStringNode(self.allocator, tree, name_node)) |decoded| {
                                self.allocator.free(decoded);
                            } else {
                                const msg = try std.fmt.allocPrint(self.allocator, "computed {s} name is forbidden without allow entry", .{bname});
                                defer self.allocator.free(msg);
                                try self.emitComputedHit(main_tok, bname, msg);
                            }
                        }
                    },
                    .options_name => |arg_idx| {
                        if (arg_idx < params.len) {
                            if (!try ast.optionsNameIsLiteral(self.allocator, tree, params[arg_idx])) {
                                const msg = try std.fmt.allocPrint(self.allocator, "computed {s} name is forbidden without allow entry", .{bname});
                                defer self.allocator.free(msg);
                                try self.emitComputedHit(main_tok, bname, msg);
                            }
                        }
                    },
                    .name_slice_arg => |arg_idx| {
                        if (arg_idx < params.len) {
                            if (!try ast.nameSliceIsAllLiteral(self.allocator, tree, params[arg_idx])) {
                                const msg = try std.fmt.allocPrint(self.allocator, "computed {s} field names are forbidden without allow entry", .{bname});
                                defer self.allocator.free(msg);
                                try self.emitComputedHit(main_tok, bname, msg);
                            }
                        }
                    },
                }
            },
            else => {},
        }

        try self.frame_stack.append(self.scratch, action);
        return true;
    }

    pub fn exit(self: *Walker, _: Ast.Node.Index) !void {
        const action = self.frame_stack.pop().?;
        if (action.pop_decl) self.popDecl();
        if (action.restore_in_test) |prev| self.in_test = prev;
    }

    fn evalNameRules(self: *Walker) !void {
        if (!self.has_name_rule) return;
        var tokens = try ast.collectNameTokens(self.scratch, self.tree);
        defer tokens.deinit(self.scratch);

        for (tokens.items) |nt| {
            const tok_idx: usize = @intCast(nt.tok);
            const in_test = if (tok_idx < self.tok_in_test.len) self.tok_in_test[tok_idx] else false;
            const cur_decl = if (tok_idx < self.tok_decl_id.len)
                self.decl_names.items[self.tok_decl_id[tok_idx]]
            else
                "";

            for (self.rows, 0..) |row, ri| {
                if (!self.rowActiveHere(ri, in_test)) continue;
                switch (row.rule) {
                    .names_only_in_owners => |spec| {
                        if (matchersMatch(spec.names, nt.name) and !matchersMatch(spec.exclude, nt.name)) {
                            const msg = try std.fmt.allocPrint(self.allocator, "forbidden name '{s}' outside owner", .{nt.name});
                            defer self.allocator.free(msg);
                            try self.emitRowHitAtDecl(ri, nt.tok, cur_decl, nt.name, msg);
                        }
                    },
                    .no_builtin => {},
                }
            }
        }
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

    // 1. ZC-BYTES: size, NUL byte, valid UTF-8.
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

    // 2a. ZC-PARSE: iterative token pre-scan for delimiter nesting depth (`(`, `{`, `[`) BEFORE
    // `std.zig.Ast.parse`, preventing stack overflow inside Zig's recursive parser on deeply nested input.
    {
        var tokenizer = std.zig.Tokenizer.init(source_z);
        var depth: u32 = 0;
        while (true) {
            const tok = tokenizer.next();
            switch (tok.tag) {
                .eof => break,
                .l_paren, .l_brace, .l_bracket => {
                    depth += 1;
                    if (depth > MAX_NESTING_DEPTH) {
                        const lc = lineColFromOffset(bytes, tok.loc.start);
                        const msg = try std.fmt.allocPrint(allocator, "nesting depth exceeds {d}", .{MAX_NESTING_DEPTH});
                        defer allocator.free(msg);
                        try report.addFinding(allocator, rel_path, lc.line, lc.col, "ZC-PARSE", msg, "");
                        return;
                    }
                },
                .r_paren, .r_brace, .r_bracket => {
                    depth -|= 1;
                },
                else => {},
            }
        }
    }

    var scratch_arena = std.heap.ArenaAllocator.init(allocator);
    defer scratch_arena.deinit();
    const scratch = scratch_arena.allocator();

    // 2b. ZC-PARSE: parse with `std.zig.Ast`.
    var tree = try Ast.parse(scratch, source_z, .{ .mode = .zig });

    // 3. ZC-PARSE: single-pass token validation for `.invalid` tokens and string/quoted-ident escapes.
    // Report at most ONE `ZC-PARSE` finding per file (first error + total count) to avoid flooding.
    var token_err_count: usize = 0;
    var first_err_tok: Ast.TokenIndex = 0;
    var first_err_msg: []const u8 = "";
    for (0..tree.tokens.len) |ti_usize| {
        const ti: Ast.TokenIndex = @intCast(ti_usize);
        const ttag = tree.tokenTag(ti);
        if (ttag == .invalid) {
            if (token_err_count == 0) {
                first_err_tok = ti;
                first_err_msg = "invalid lexical token in Zig source";
            }
            token_err_count += 1;
        } else if (ttag == .string_literal) {
            const raw = tree.tokenSlice(ti);
            if (std.mem.indexOfScalar(u8, raw, '\\') != null) {
                _ = std.zig.string_literal.parseAlloc(scratch, raw) catch |err| switch (err) {
                    error.OutOfMemory => return err,
                    else => {
                        if (token_err_count == 0) {
                            first_err_tok = ti;
                            first_err_msg = "invalid escape sequence in string literal";
                        }
                        token_err_count += 1;
                    },
                };
            }
        } else if (ttag == .identifier) {
            const raw = tree.tokenSlice(ti);
            if (raw.len >= 2 and raw[0] == '@' and raw[1] == '"') {
                _ = std.zig.string_literal.parseAlloc(scratch, raw[1..]) catch |err| switch (err) {
                    error.OutOfMemory => return err,
                    else => {
                        if (token_err_count == 0) {
                            first_err_tok = ti;
                            first_err_msg = "invalid escape sequence in quoted identifier";
                        }
                        token_err_count += 1;
                    },
                };
            }
        }
    }
    if (token_err_count > 0) {
        const lc = tokenLineCol(&tree, first_err_tok);
        if (token_err_count == 1) {
            try report.addFinding(allocator, rel_path, lc.line, lc.col, "ZC-PARSE", first_err_msg, "");
        } else {
            const msg = try std.fmt.allocPrint(allocator, "{s} (+ {d} more parse error(s))", .{ first_err_msg, token_err_count - 1 });
            defer allocator.free(msg);
            try report.addFinding(allocator, rel_path, lc.line, lc.col, "ZC-PARSE", msg, "");
        }
        return;
    }

    if (tree.errors.len > 0) {
        const first = tree.errors[0];
        const lc = tokenLineCol(&tree, first.token);
        const msg = if (tree.errors.len == 1)
            try std.fmt.allocPrint(allocator, "Zig parse error: {s}", .{@tagName(first.tag)})
        else
            try std.fmt.allocPrint(allocator, "Zig parse error: {s} (+ {d} more parse error(s))", .{ @tagName(first.tag), tree.errors.len - 1 });
        defer allocator.free(msg);
        try report.addFinding(allocator, rel_path, lc.line, lc.col, "ZC-PARSE", msg, "");
        return;
    }

    var has_builtin_rule = false;
    var has_name_rule = false;
    var has_decl_owners = false;
    for (rows) |row| {
        for (row.owners) |owner| {
            if (owner.decl != null and sitePathMatches(rel_path, owner.path)) has_decl_owners = true;
        }
        if (!pathInScope(rel_path, row.scope)) continue;
        if (!row.include_tests and is_test_file) continue;
        switch (row.rule) {
            .no_builtin => has_builtin_rule = true,
            .names_only_in_owners => has_name_rule = true,
        }
    }

    // 5. Walk AST via `ast.children`, evaluate builtin + ZC-COMPUTED rules, then `names_only_in_owners`.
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
        .has_builtin_rule = has_builtin_rule,
        .has_name_rule = has_name_rule,
        .has_decl_owners = has_decl_owners,
    };
    defer walker.deinit();

    try walker.initTokenTables();
    try ast.walk(scratch, &tree, &walker, Walker);
    try walker.evalNameRules();
}
