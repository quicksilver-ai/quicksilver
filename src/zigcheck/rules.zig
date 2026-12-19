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

fn positionInList(list: []const ast.Position, pos: ast.Position) bool {
    for (list) |p| {
        if (p == pos) return true;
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

    const ConstBinding = struct {
        name: []const u8,
        rhs: Ast.Node.Index,
        type_node: Ast.Node.OptionalIndex,
        name_tok: Ast.TokenIndex,
        decl_path: []const u8,
        is_pub: bool,
        is_file_scope: bool,
        in_test: bool,
    };

    const FnDeclInfo = struct {
        proto_node: Ast.Node.Index,
        body_node: ?Ast.Node.Index,
        name_tok: Ast.TokenIndex,
        fn_name: []const u8,
        decl_path: []const u8,
        is_pub: bool,
        is_file_scope: bool,
        in_test: bool,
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
    has_position_rule: bool = false,
    has_fn_requires_rule: bool = false,
    has_decl_owners: bool = false,
    decl_stack: std.ArrayListUnmanaged([]const u8) = .empty,
    frame_stack: std.ArrayListUnmanaged(FrameAction) = .empty,
    in_test: bool = false,
    // Per-token context tables populated only when `has_name_rule == true`.
    decl_names: std.ArrayListUnmanaged([]const u8) = .empty,
    tok_decl_id: []u32 = &.{},
    tok_in_test: []bool = &.{},
    // Collected for `fn_requires` when `has_fn_requires_rule == true`.
    const_bindings: std.ArrayListUnmanaged(ConstBinding) = .empty,
    all_fns: std.ArrayListUnmanaged(FnDeclInfo) = .empty,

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
        self.const_bindings.deinit(self.scratch);
        self.all_fns.deinit(self.scratch);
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

                const is_file_scope = self.decl_stack.items.len == 0;
                const is_pub_var = vd.visib_token != null and tree.tokenTag(vd.visib_token.?) == .keyword_pub;

                if (container_scope or init_is_container) {
                    try self.pushDecl(var_name, node);
                    action.pop_decl = true;
                }

                if (self.has_fn_requires_rule and container_scope and
                    tree.tokenTag(vd.ast.mut_token) == .keyword_const)
                {
                    if (vd.ast.init_node.unwrap()) |init_n| {
                        if (!init_is_container) {
                            const alias_copy = try self.scratch.dupe(u8, var_name);
                            const decl_path = try std.mem.join(self.scratch, ".", self.decl_stack.items);
                            try self.const_bindings.append(self.scratch, .{
                                .name = alias_copy,
                                .rhs = init_n,
                                .type_node = vd.ast.type_node,
                                .name_tok = name_tok,
                                .decl_path = decl_path,
                                .is_pub = is_pub_var,
                                .is_file_scope = is_file_scope,
                                .in_test = self.in_test,
                            });
                        }
                    }
                }
            },
            .fn_decl => {
                const pair = tree.nodeData(node).node_and_node;
                var pbuf: [1]Ast.Node.Index = undefined;
                const fp = tree.fullFnProto(&pbuf, pair[0]).?;
                const is_file_scope = self.decl_stack.items.len == 0;
                if (fp.name_token) |ntok| {
                    const fn_name = try ast.decodeIdent(self.allocator, tree.tokenSlice(ntok));
                    defer self.allocator.free(fn_name);
                    try self.pushDecl(fn_name, node);
                    action.pop_decl = true;

                    if (self.has_fn_requires_rule) {
                        const is_pub = fp.visib_token != null and tree.tokenTag(fp.visib_token.?) == .keyword_pub;
                        const decl_path = try std.mem.join(self.scratch, ".", self.decl_stack.items);
                        try self.all_fns.append(self.scratch, .{
                            .proto_node = pair[0],
                            .body_node = pair[1],
                            .name_tok = ntok,
                            .fn_name = try self.scratch.dupe(u8, fn_name),
                            .decl_path = decl_path,
                            .is_pub = is_pub,
                            .is_file_scope = is_file_scope,
                            .in_test = self.in_test,
                        });
                    }
                }
            },
            .fn_proto_simple, .fn_proto_multi, .fn_proto_one, .fn_proto => {
                var pbuf: [1]Ast.Node.Index = undefined;
                const fp = tree.fullFnProto(&pbuf, node).?;
                const is_file_scope = self.decl_stack.items.len == 0;
                if (fp.name_token) |ntok| {
                    if (container_scope) {
                        const fn_name = try ast.decodeIdent(self.allocator, tree.tokenSlice(ntok));
                        defer self.allocator.free(fn_name);
                        try self.pushDecl(fn_name, node);
                        action.pop_decl = true;

                        if (self.has_fn_requires_rule) {
                            const is_pub = fp.visib_token != null and tree.tokenTag(fp.visib_token.?) == .keyword_pub;
                            const decl_path = try std.mem.join(self.scratch, ".", self.decl_stack.items);
                            try self.all_fns.append(self.scratch, .{
                                .proto_node = node,
                                .body_node = null,
                                .name_tok = ntok,
                                .fn_name = try self.scratch.dupe(u8, fn_name),
                                .decl_path = decl_path,
                                .is_pub = is_pub,
                                .is_file_scope = is_file_scope,
                                .in_test = self.in_test,
                            });
                        }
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
                            .names_only_in_owners, .no_binop_on_field, .fn_requires => {},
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

        var pm_opt: ?ast.ParentMap = if (self.has_position_rule)
            try ast.buildParents(self.scratch, self.tree)
        else
            null;
        defer if (pm_opt) |*pm| pm.deinit(self.scratch);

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
                    .no_binop_on_field => |spec| {
                        if (listContains(spec.fields, nt.name)) {
                            const pos = ast.tokenPosition(self.tree, &pm_opt.?, nt.tok);
                            if (!positionInList(spec.passing_positions, pos)) {
                                const msg = try std.fmt.allocPrint(
                                    self.allocator,
                                    "forbidden field '{s}' in non-passing position '{s}'",
                                    .{ nt.name, @tagName(pos) },
                                );
                                defer self.allocator.free(msg);
                                try self.emitRowHitAtDecl(ri, nt.tok, cur_decl, nt.name, msg);
                            }
                        }
                    },
                    .no_builtin, .fn_requires => {},
                }
            }
        }
    }

    fn evalFnRequiresRules(self: *Walker) !void {
        if (!self.has_fn_requires_rule) return;

        for (self.rows, 0..) |row, ri| {
            const spec = switch (row.rule) {
                .fn_requires => |s| s,
                else => continue,
            };
            if (!pathInScope(self.rel_path, row.scope)) continue;
            if (!row.include_tests and self.is_test_file) continue;

            // Fixed-point same-file alias & type-function closure starting from `spec.param_type` (B4).
            var known_names: std.ArrayListUnmanaged([]const u8) = .empty;
            defer known_names.deinit(self.scratch);
            try known_names.append(self.scratch, spec.param_type);

            var changed = true;
            while (changed) {
                changed = false;
                for (self.const_bindings.items) |cb| {
                    if (!row.include_tests and cb.in_test) continue;
                    if (listContains(known_names.items, cb.name)) continue;
                    const in_rhs = try subtreeMentionsAnyName(self.scratch, self.tree, cb.rhs, known_names.items);
                    const in_type = if (cb.type_node.unwrap()) |tn|
                        try subtreeMentionsAnyName(self.scratch, self.tree, tn, known_names.items)
                    else
                        false;
                    if (in_rhs or in_type) {
                        try known_names.append(self.scratch, cb.name);
                        changed = true;
                    }
                }
                for (self.all_fns.items) |f| {
                    if (!row.include_tests and f.in_test) continue;
                    if (listContains(known_names.items, f.fn_name)) continue;
                    if (!try fnReturnsType(self.scratch, self.tree, f.proto_node)) continue;
                    if (f.body_node) |bn| {
                        if (try subtreeMentionsAnyName(self.scratch, self.tree, bn, known_names.items)) {
                            try known_names.append(self.scratch, f.fn_name);
                            changed = true;
                        }
                    }
                }
            }

            // Phase 1: classify every function in `all_fns` (both pub and private, so `pub const`
            // aliases to private functions are evaluated uniformly with `pub fn`s).
            const outcomes = try self.scratch.alloc(FnOutcome, self.all_fns.items.len);
            defer self.scratch.free(outcomes);
            @memset(outcomes, .not_selected);

            for (self.all_fns.items, 0..) |f, fi| {
                if (!row.include_tests and f.in_test) continue;
                outcomes[fi] = try classifyFnDecl(self.scratch, self.tree, f, spec, known_names.items);
            }

            // Phase 2: resolve same-file forwards transitively with cycle check AND iteration bound
            // equal to total `fn` declarations in the file (`all_fns.items.len`).
            const resolved_fails = try self.scratch.alloc(?[]const u8, self.all_fns.items.len);
            defer self.scratch.free(resolved_fails);
            @memset(resolved_fails, null);

            for (self.all_fns.items, 0..) |_, fi| {
                resolved_fails[fi] = try resolveFnOutcome(self.scratch, self.all_fns.items, outcomes, fi);
            }

            // Emit findings for directly-declared `pub fn` entries.
            for (self.all_fns.items, 0..) |f, fi| {
                if (!f.is_pub) continue;
                if (!row.include_tests and f.in_test) continue;
                if (resolved_fails[fi]) |msg| {
                    try self.emitRowHitAtDecl(ri, f.name_tok, f.decl_path, f.fn_name, msg);
                }
            }

            // Emit findings for `pub const` bindings resolving to a selected function (B4).
            var selected_fn_names: std.ArrayListUnmanaged([]const u8) = .empty;
            defer selected_fn_names.deinit(self.scratch);
            for (self.all_fns.items, 0..) |f, fi| {
                if (outcomes[fi] != .not_selected) {
                    try selected_fn_names.append(self.scratch, f.fn_name);
                }
            }

            for (self.const_bindings.items) |cb| {
                if (!cb.is_pub) continue;
                if (!row.include_tests and cb.in_test) continue;

                if (try resolveConstToFn(self.scratch, self.tree, self.const_bindings.items, self.all_fns.items, cb.rhs)) |target_fi| {
                    if (outcomes[target_fi] == .not_selected) continue;
                    if (resolved_fails[target_fi]) |msg| {
                        try self.emitRowHitAtDecl(ri, cb.name_tok, cb.decl_path, cb.name, msg);
                    }
                } else if (selected_fn_names.items.len > 0 and
                    try subtreeMentionsAnyName(self.scratch, self.tree, cb.rhs, selected_fn_names.items))
                {
                    // Fail closed on computed `pub const` expressions referencing a selected function
                    // (e.g. `pub const op = if (c) privA else privB;` or `@field(..., "privOp")`).
                    try self.emitRowHitAtDecl(
                        ri,
                        cb.name_tok,
                        cb.decl_path,
                        cb.name,
                        "pub const binding references a selected function via non-trivial expression (fail-closed for fn_requires)",
                    );
                }
            }
        }
    }
};

fn findFileScopeFn(all_fns: []const Walker.FnDeclInfo, name: []const u8) ?usize {
    for (all_fns, 0..) |f, idx| {
        if (f.is_file_scope and std.mem.eql(u8, f.fn_name, name)) return idx;
    }
    return null;
}

fn findConstBinding(bindings: []const Walker.ConstBinding, name: []const u8) ?usize {
    for (bindings, 0..) |cb, idx| {
        if (cb.is_file_scope and std.mem.eql(u8, cb.name, name)) return idx;
    }
    return null;
}

/// Resolves a bare-identifier `const` chain (`pub const a = b; const b = privImpl;`) to an index
/// in `all_fns`, bounded by `bindings.len` to prevent cycles.
fn resolveConstToFn(
    scratch: std.mem.Allocator,
    tree: *const Ast,
    bindings: []const Walker.ConstBinding,
    all_fns: []const Walker.FnDeclInfo,
    rhs: Ast.Node.Index,
) !?usize {
    var cur_expr = ast.unwrapParens(tree, rhs);
    var steps: usize = 0;
    const max_steps = bindings.len + 1;
    while (steps < max_steps) : (steps += 1) {
        if (tree.nodeTag(cur_expr) != .identifier) return null;
        const nm = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(cur_expr)));
        if (findFileScopeFn(all_fns, nm)) |fi| return fi;
        if (findConstBinding(bindings, nm)) |bi| {
            cur_expr = ast.unwrapParens(tree, bindings[bi].rhs);
            continue;
        }
        return null;
    }
    return null;
}

fn fnReturnsType(scratch: std.mem.Allocator, tree: *const Ast, proto_node: Ast.Node.Index) !bool {
    var pbuf: [1]Ast.Node.Index = undefined;
    const fp = tree.fullFnProto(&pbuf, proto_node) orelse return false;
    const ret_node = fp.ast.return_type.unwrap() orelse return false;
    const ret = ast.unwrapParens(tree, ret_node);
    if (tree.nodeTag(ret) != .identifier) return false;
    const nm = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(ret)));
    return std.mem.eql(u8, nm, "type");
}

fn classifyFnDecl(
    scratch: std.mem.Allocator,
    tree: *const Ast,
    f: Walker.FnDeclInfo,
    spec: root.FnRequires,
    known_names: []const []const u8,
) !FnOutcome {
    var pbuf: [1]Ast.Node.Index = undefined;
    const fp = tree.fullFnProto(&pbuf, f.proto_node).?;

    // Pass 1 over params: refuse `anytype`, collect `[comptime] T: type` generic type parameters (B4).
    var generic_type_params: std.ArrayListUnmanaged([]const u8) = .empty;
    defer generic_type_params.deinit(scratch);

    var it1 = fp.iterate(tree);
    while (it1.next()) |param| {
        if (param.anytype_ellipsis3) |at_tok| {
            if (tree.tokenTag(at_tok) == .keyword_anytype) {
                return .{ .fail = "function parameter uses 'anytype' (fail-closed for fn_requires)" };
            }
        }
        if (param.type_expr) |texpr| {
            const unwrapped = ast.unwrapParens(tree, texpr);
            if (tree.nodeTag(unwrapped) == .identifier) {
                const tnm = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(unwrapped)));
                if (std.mem.eql(u8, tnm, "type")) {
                    if (param.name_token) |pname_tok| {
                        const pnm = try ast.decodeIdent(scratch, tree.tokenSlice(pname_tok));
                        try generic_type_params.append(scratch, pnm);
                    }
                }
            }
        }
    }

    // Pass 2 over params: detect canonical `*param_type`, non-canonical/aliased/type-fn forms,
    // and generic `comptime T: type` parameter uses (B4).
    var has_canonical = false;
    var enc_param_names: std.ArrayListUnmanaged([]const u8) = .empty;
    defer enc_param_names.deinit(scratch);

    var it2 = fp.iterate(tree);
    while (it2.next()) |param| {
        if (param.type_expr) |texpr| {
            if (try isCanonicalMutPtrTo(scratch, tree, texpr, spec.param_type)) {
                has_canonical = true;
                if (param.name_token) |pname_tok| {
                    const pnm = try ast.decodeIdent(scratch, tree.tokenSlice(pname_tok));
                    try enc_param_names.append(scratch, pnm);
                }
            } else if (try subtreeMentionsAnyName(scratch, tree, texpr, known_names)) {
                return .{ .fail = try std.fmt.allocPrint(
                    scratch,
                    "function parameter uses non-canonical or aliased form of '*{s}'",
                    .{spec.param_type},
                ) };
            } else if (generic_type_params.items.len > 0 and
                try subtreeMentionsAnyName(scratch, tree, texpr, generic_type_params.items))
            {
                return .{ .fail = "function parameter uses generic comptime type parameter (fail-closed for fn_requires)" };
            }
        }
    }

    if (!has_canonical) return .not_selected;

    const body_node = f.body_node orelse {
        return .{ .fail = "bodyless function cannot run required validation call" };
    };
    return try classifyFnRequiresBody(
        scratch,
        tree,
        body_node,
        enc_param_names.items,
        spec,
    );
}

fn resolveFnOutcome(
    scratch: std.mem.Allocator,
    all_fns: []const Walker.FnDeclInfo,
    outcomes: []const FnOutcome,
    fi: usize,
) !?[]const u8 {
    return switch (outcomes[fi]) {
        .not_selected, .valid_direct => null,
        .fail => |msg| msg,
        .forward_only, .valid_with_guard => |target_name| blk: {
            const visited = try scratch.alloc(bool, all_fns.len);
            defer scratch.free(visited);
            @memset(visited, false);
            visited[fi] = true;

            var cur_target: []const u8 = target_name;
            // Bounded by total `fn` declarations in the file (including private functions) so even
            // if cycle tracking were disrupted, the walk reports an error instead of hanging.
            const max_steps = all_fns.len;
            var steps: usize = 0;
            while (true) {
                if (steps >= max_steps) {
                    break :blk try std.fmt.allocPrint(
                        scratch,
                        "forward chain exceeded function count bound ({d}) at '{s}'",
                        .{ max_steps, cur_target },
                    );
                }
                steps += 1;

                const target_idx = findFileScopeFn(all_fns, cur_target) orelse {
                    break :blk try std.fmt.allocPrint(
                        scratch,
                        "forward target '{s}' is not a file-scope fn",
                        .{cur_target},
                    );
                };
                if (visited[target_idx]) {
                    break :blk try std.fmt.allocPrint(
                        scratch,
                        "cyclic forward chain involving '{s}'",
                        .{cur_target},
                    );
                }
                visited[target_idx] = true;
                switch (outcomes[target_idx]) {
                    .valid_direct => break :blk null,
                    .not_selected => break :blk try std.fmt.allocPrint(
                        scratch,
                        "forward target '{s}' is not selected by fn_requires",
                        .{cur_target},
                    ),
                    .fail => break :blk try std.fmt.allocPrint(
                        scratch,
                        "forward target '{s}' fails fn_requires",
                        .{cur_target},
                    ),
                    .forward_only, .valid_with_guard => |next_target| {
                        cur_target = next_target;
                    },
                }
            }
        },
    };
}

/// Checks whether `texpr` is literally `*<param_type>` (mutable single-item pointer, no qualifiers,
/// no module prefix, no alias).
fn isCanonicalMutPtrTo(
    scratch: std.mem.Allocator,
    tree: *const Ast,
    texpr: Ast.Node.Index,
    param_type: []const u8,
) !bool {
    const unwrapped = ast.unwrapParens(tree, texpr);
    const pt = tree.fullPtrType(unwrapped) orelse return false;
    if (pt.size != .one) return false;
    if (pt.const_token != null or pt.volatile_token != null or pt.allowzero_token != null) return false;
    if (pt.ast.sentinel != .none or pt.ast.align_node != .none or pt.ast.addrspace_node != .none) return false;
    if (pt.ast.bit_range_start != .none or pt.ast.bit_range_end != .none) return false;
    const child = ast.unwrapParens(tree, pt.ast.child_type);
    if (tree.nodeTag(child) != .identifier) return false;
    const decoded = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(child)));
    return std.mem.eql(u8, decoded, param_type);
}

/// Iteratively checks whether any identifier, field_access name, or `@field` string literal
/// inside `root_node` matches any name in `names`.
fn subtreeMentionsAnyName(
    scratch: std.mem.Allocator,
    tree: *const Ast,
    root_node: Ast.Node.Index,
    names: []const []const u8,
) !bool {
    var stack: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    defer stack.deinit(scratch);
    var child_buf: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    defer child_buf.deinit(scratch);

    try stack.append(scratch, root_node);
    while (stack.pop()) |n| {
        switch (tree.nodeTag(n)) {
            .identifier => {
                const decoded = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(n)));
                if (listContains(names, decoded)) return true;
            },
            .field_access => {
                const ftok = tree.nodeData(n).node_and_token[1];
                const decoded = try ast.decodeIdent(scratch, tree.tokenSlice(ftok));
                if (listContains(names, decoded)) return true;
            },
            .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {
                const bname = tree.tokenSlice(tree.nodeMainToken(n));
                if (std.mem.eql(u8, bname, "@field")) {
                    var pbuf: [2]Ast.Node.Index = undefined;
                    const params = tree.builtinCallParams(&pbuf, n) orelse &.{};
                    if (params.len >= 2) {
                        const inner = ast.unwrapNameExpr(tree, params[1]);
                        if (try ast.decodeStringNode(scratch, tree, inner)) |decoded| {
                            if (listContains(names, decoded)) return true;
                        }
                    }
                }
            },
            else => {},
        }
        const kids = try ast.children(tree, n, &child_buf, scratch);
        var i: usize = kids.len;
        while (i > 0) {
            i -= 1;
            try stack.append(scratch, kids[i]);
        }
    }
    return false;
}

const BareReturnCall = struct {
    target_name: []const u8,
    call_node: Ast.Node.Index,
};

/// Checks if `node` is `return f(...)` or `return try f(...)` where `f` is a bare `.identifier`.
fn extractBareReturnCall(scratch: std.mem.Allocator, tree: *const Ast, node: Ast.Node.Index) !?BareReturnCall {
    if (tree.nodeTag(node) != .@"return") return null;
    const val_node = tree.nodeData(node).opt_node.unwrap() orelse return null;
    var expr = ast.unwrapParens(tree, val_node);
    if (tree.nodeTag(expr) == .@"try") {
        expr = ast.unwrapParens(tree, tree.nodeData(expr).node);
    }
    var cbuf: [1]Ast.Node.Index = undefined;
    const call = tree.fullCall(&cbuf, expr) orelse return null;
    const callee = ast.unwrapParens(tree, call.ast.fn_expr);
    if (tree.nodeTag(callee) != .identifier) return null;
    return .{
        .target_name = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(callee))),
        .call_node = expr,
    };
}

/// Checks if `node` is `if (...) return [try] f(...);` or `if (...) { return [try] f(...); }`
/// with no `else` branch and a bare `.identifier` callee `f`.
fn extractLeadingGuardForward(scratch: std.mem.Allocator, tree: *const Ast, node: Ast.Node.Index) !?BareReturnCall {
    const full_if = tree.fullIf(node) orelse return null;
    if (full_if.ast.else_expr != .none) return null;
    const then_n = full_if.ast.then_expr;
    if (try extractBareReturnCall(scratch, tree, then_n)) |rc| return rc;
    var bbuf: [2]Ast.Node.Index = undefined;
    if (tree.blockStatements(&bbuf, then_n)) |stmts| {
        if (stmts.len == 1) {
            return try extractBareReturnCall(scratch, tree, stmts[0]);
        }
    }
    return null;
}

/// Matches a dotted callee like `"op_contract.validate"` literally (no aliases).
fn calleeMatchesDotted(scratch: std.mem.Allocator, tree: *const Ast, fn_expr: Ast.Node.Index, want: []const u8) !bool {
    const expr = ast.unwrapParens(tree, fn_expr);
    if (std.mem.indexOfScalar(u8, want, '.')) |dot| {
        const want_base = want[0..dot];
        const want_field = want[dot + 1 ..];
        if (tree.nodeTag(expr) != .field_access) return false;
        const pair = tree.nodeData(expr).node_and_token;
        const base = ast.unwrapParens(tree, pair[0]);
        if (tree.nodeTag(base) != .identifier) return false;
        const base_name = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(base)));
        const field_name = try ast.decodeIdent(scratch, tree.tokenSlice(pair[1]));
        return std.mem.eql(u8, base_name, want_base) and std.mem.eql(u8, field_name, want_field);
    } else {
        if (tree.nodeTag(expr) != .identifier) return false;
        const name = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(expr)));
        return std.mem.eql(u8, name, want);
    }
}

const CallStmtMatch = struct {
    bound_var: ?[]const u8,
    call_node: Ast.Node.Index,
};

/// Unwraps `call(...)`, `try call(...)`, `const x = call(...)`, or `const x = try call(...)`.
fn unwrapCallStatement(scratch: std.mem.Allocator, tree: *const Ast, stmt: Ast.Node.Index) !?CallStmtMatch {
    var bound_var: ?[]const u8 = null;
    var expr = stmt;
    switch (tree.nodeTag(stmt)) {
        .local_var_decl, .simple_var_decl, .aligned_var_decl, .global_var_decl => {
            const vd = tree.fullVarDecl(stmt) orelse return null;
            if (tree.tokenTag(vd.ast.mut_token) != .keyword_const) return null;
            bound_var = try ast.decodeIdent(scratch, tree.tokenSlice(vd.ast.mut_token + 1));
            expr = vd.ast.init_node.unwrap() orelse return null;
        },
        else => {},
    }
    expr = ast.unwrapParens(tree, expr);
    if (tree.nodeTag(expr) == .@"try") {
        expr = ast.unwrapParens(tree, tree.nodeData(expr).node);
    }
    var cbuf: [1]Ast.Node.Index = undefined;
    if (tree.fullCall(&cbuf, expr) == null) return null;
    return .{ .bound_var = bound_var, .call_node = expr };
}

fn isPreValidateAllowedCallee(scratch: std.mem.Allocator, tree: *const Ast, fn_expr: Ast.Node.Index) !bool {
    const callee = ast.unwrapParens(tree, fn_expr);
    return switch (tree.nodeTag(callee)) {
        .enum_literal => blk: {
            const nm = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(callee)));
            break :blk std.mem.eql(u8, nm, "init");
        },
        .field_access => blk: {
            const pair = tree.nodeData(callee).node_and_token;
            const field_nm = try ast.decodeIdent(scratch, tree.tokenSlice(pair[1]));
            if (std.mem.eql(u8, field_nm, "init") or std.mem.eql(u8, field_nm, "facts")) break :blk true;
            const base = ast.unwrapParens(tree, pair[0]);
            if (tree.nodeTag(base) == .identifier) {
                const base_nm = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(base)));
                if (std.mem.eql(u8, base_nm, "op_contract")) break :blk true;
            }
            break :blk false;
        },
        else => false,
    };
}

/// Fail-closed (deny-by-default) validator for any expression executed BEFORE `op_contract.validate`
/// (guard conditions, forward arguments, route-call arguments, pre-validate `const` initializers,
/// and `validate` arguments). Closes all of B3:
/// - `enc` parameter may appear ONLY as a bare top-level argument of a forward call (`allow_bare_enc`);
/// - every call MUST be on the init / facts / `op_contract.*` allowlist;
/// - `@call`, blocks, loops, switches, `return`/`break`/`continue`, `defer`/`errdefer`, `asm`,
///   and `.vt`/`.kind` reads are all refused.
fn checkPreValidateExpr(
    scratch: std.mem.Allocator,
    tree: *const Ast,
    expr_node: Ast.Node.Index,
    enc_names: []const []const u8,
    allow_bare_enc: bool,
) !?[]const u8 {
    if (allow_bare_enc) {
        const unwrapped = ast.unwrapParens(tree, expr_node);
        if (tree.nodeTag(unwrapped) == .identifier) {
            const nm = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(unwrapped)));
            if (listContains(enc_names, nm)) return null;
        }
    }

    var stack: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    defer stack.deinit(scratch);
    var child_buf: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    defer child_buf.deinit(scratch);

    try stack.append(scratch, expr_node);
    while (stack.pop()) |n| {
        switch (tree.nodeTag(n)) {
            .@"return",
            .@"break",
            .@"continue",
            .@"while",
            .while_simple,
            .while_cont,
            .@"for",
            .for_simple,
            .@"switch",
            .switch_comma,
            .@"defer",
            .@"errdefer",
            .@"asm",
            .asm_simple,
            => return "disallowed control-flow or block expression before validate",
            .block,
            .block_two,
            .block_semicolon,
            .block_two_semicolon,
            => {
                var bbuf: [2]Ast.Node.Index = undefined;
                const bstmts = tree.blockStatements(&bbuf, n) orelse &.{};
                if (bstmts.len > 0) {
                    return "disallowed control-flow or block expression before validate";
                }
            },
            .call, .call_comma, .call_one, .call_one_comma => {
                var cbuf: [1]Ast.Node.Index = undefined;
                const call = tree.fullCall(&cbuf, n).?;
                if (!try isPreValidateAllowedCallee(scratch, tree, call.ast.fn_expr)) {
                    return "disallowed call before validate (must be init, facts, or op_contract helper)";
                }
            },
            .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {
                const bname = tree.tokenSlice(tree.nodeMainToken(n));
                if (std.mem.eql(u8, bname, "@call")) {
                    return "disallowed '@call' before validate";
                }
                if (std.mem.eql(u8, bname, "@field")) {
                    var pbuf: [2]Ast.Node.Index = undefined;
                    const params = tree.builtinCallParams(&pbuf, n) orelse &.{};
                    if (params.len >= 2) {
                        const inner = ast.unwrapNameExpr(tree, params[1]);
                        if (try ast.decodeStringNode(scratch, tree, inner)) |decoded| {
                            if (std.mem.eql(u8, decoded, "vt") or std.mem.eql(u8, decoded, "kind")) {
                                return "disallowed '.vt' / '.kind' access via @field before validate";
                            }
                        }
                    }
                }
            },
            .identifier => {
                const nm = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(n)));
                if (listContains(enc_names, nm)) {
                    return "encoder parameter referenced before validate (only bare forward argument allowed)";
                }
            },
            .field_access => {
                const ftok = tree.nodeData(n).node_and_token[1];
                const nm = try ast.decodeIdent(scratch, tree.tokenSlice(ftok));
                if (std.mem.eql(u8, nm, "vt") or std.mem.eql(u8, nm, "kind")) {
                    return "disallowed '.vt' / '.kind' access before validate";
                }
            },
            else => {},
        }
        const kids = try ast.children(tree, n, &child_buf, scratch);
        var i: usize = kids.len;
        while (i > 0) {
            i -= 1;
            try stack.append(scratch, kids[i]);
        }
    }
    return null;
}

/// Checks every argument of `call_node` with `checkPreValidateExpr`.
fn checkPreValidateCallArgs(
    scratch: std.mem.Allocator,
    tree: *const Ast,
    call_node: Ast.Node.Index,
    enc_names: []const []const u8,
    allow_bare_enc: bool,
) !?[]const u8 {
    var cbuf: [1]Ast.Node.Index = undefined;
    const call = tree.fullCall(&cbuf, call_node) orelse return "expected function call";
    for (call.ast.params) |arg| {
        if (try checkPreValidateExpr(scratch, tree, arg, enc_names, allow_bare_enc)) |msg| {
            return msg;
        }
    }
    return null;
}

fn isPurePreValidateConst(
    scratch: std.mem.Allocator,
    tree: *const Ast,
    stmt: Ast.Node.Index,
    enc_names: []const []const u8,
) !bool {
    const vd = tree.fullVarDecl(stmt) orelse return false;
    if (tree.tokenTag(vd.ast.mut_token) != .keyword_const) return false;
    const init_n = vd.ast.init_node.unwrap() orelse return false;
    return (try checkPreValidateExpr(scratch, tree, init_n, enc_names, false)) == null;
}

fn isSwitchOnVarRoute(scratch: std.mem.Allocator, tree: *const Ast, node: Ast.Node.Index, v_name: []const u8) !bool {
    const sw = tree.fullSwitch(node) orelse return false;
    const cond = ast.unwrapParens(tree, sw.ast.condition);
    if (tree.nodeTag(cond) != .field_access) return false;
    const pair = tree.nodeData(cond).node_and_token;
    const base = ast.unwrapParens(tree, pair[0]);
    if (tree.nodeTag(base) != .identifier) return false;
    const base_name = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(base)));
    const field_name = try ast.decodeIdent(scratch, tree.tokenSlice(pair[1]));
    return std.mem.eql(u8, base_name, v_name) and std.mem.eql(u8, field_name, "route");
}

fn checkSimpleCalleeExpr(scratch: std.mem.Allocator, tree: *const Ast, fn_expr: Ast.Node.Index) !?[]const u8 {
    var cur = ast.unwrapParens(tree, fn_expr);
    while (true) {
        switch (tree.nodeTag(cur)) {
            .identifier => return null,
            .field_access => {
                const pair = tree.nodeData(cur).node_and_token;
                const fnm = try ast.decodeIdent(scratch, tree.tokenSlice(pair[1]));
                if (std.mem.eql(u8, fnm, "vt") or std.mem.eql(u8, fnm, "kind")) {
                    return "disallowed '.vt' / '.kind' read in switch (v.route) prong callee";
                }
                cur = ast.unwrapParens(tree, pair[0]);
            },
            else => return "switch (v.route) prong callee must be a direct function identifier or field path",
        }
    }
}

fn argPassesValidatedVar(scratch: std.mem.Allocator, tree: *const Ast, arg: Ast.Node.Index, v_name: []const u8) !bool {
    var cur = ast.unwrapParens(tree, arg);
    if (tree.nodeTag(cur) == .address_of) {
        cur = ast.unwrapParens(tree, tree.nodeData(cur).node);
    }
    if (tree.nodeTag(cur) != .identifier) return false;
    const nm = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(cur)));
    return std.mem.eql(u8, nm, v_name);
}

/// Fail-closed check for every argument passed to a post-validate switch-prong dispatch call:
/// forbids nested calls, `@call`, control flow (`if`/`switch`/`while`/`for`/`orelse`/`catch`/block),
/// and `.vt`/`.kind` reads.
fn checkProngArgExpr(scratch: std.mem.Allocator, tree: *const Ast, arg: Ast.Node.Index) !?[]const u8 {
    var stack: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    defer stack.deinit(scratch);
    var child_buf: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    defer child_buf.deinit(scratch);

    try stack.append(scratch, arg);
    while (stack.pop()) |n| {
        switch (tree.nodeTag(n)) {
            .call,
            .call_comma,
            .call_one,
            .call_one_comma,
            .@"if",
            .if_simple,
            .@"switch",
            .switch_comma,
            .@"while",
            .while_simple,
            .while_cont,
            .@"for",
            .for_simple,
            .@"orelse",
            .@"catch",
            .block,
            .block_two,
            .block_semicolon,
            .block_two_semicolon,
            .@"return",
            .@"break",
            .@"continue",
            .@"defer",
            .@"errdefer",
            .@"asm",
            .asm_simple,
            => return "switch (v.route) prong call arguments must not contain nested calls or control flow",
            .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {
                const bname = tree.tokenSlice(tree.nodeMainToken(n));
                if (std.mem.eql(u8, bname, "@call")) {
                    return "disallowed '@call' inside switch (v.route) prong argument";
                }
                if (std.mem.eql(u8, bname, "@field")) {
                    var pbuf: [2]Ast.Node.Index = undefined;
                    const params = tree.builtinCallParams(&pbuf, n) orelse &.{};
                    if (params.len >= 2) {
                        const inner = ast.unwrapNameExpr(tree, params[1]);
                        if (try ast.decodeStringNode(scratch, tree, inner)) |decoded| {
                            if (std.mem.eql(u8, decoded, "vt") or std.mem.eql(u8, decoded, "kind")) {
                                return "disallowed '.vt' / '.kind' read inside switch (v.route) prong";
                            }
                        }
                    }
                }
            },
            .field_access => {
                const ftok = tree.nodeData(n).node_and_token[1];
                const nm = try ast.decodeIdent(scratch, tree.tokenSlice(ftok));
                if (std.mem.eql(u8, nm, "vt") or std.mem.eql(u8, nm, "kind")) {
                    return "disallowed '.vt' / '.kind' read inside switch (v.route) prong";
                }
            },
            else => {},
        }
        const kids = try ast.children(tree, n, &child_buf, scratch);
        var i: usize = kids.len;
        while (i > 0) {
            i -= 1;
            try stack.append(scratch, kids[i]);
        }
    }
    return null;
}

/// Fail-closed check for a single `switch (v.route)` prong target: must be ONE direct call
/// `[return] [try] callee(args...)` (optionally wrapped in a single-statement block) where `callee`
/// is a simple identifier/field-access path, at least one direct argument is `v` (or `&v`), and
/// no argument contains calls or control flow.
fn checkSwitchProngTarget(
    scratch: std.mem.Allocator,
    tree: *const Ast,
    target_node: Ast.Node.Index,
    v_name: []const u8,
) !?[]const u8 {
    var expr = ast.unwrapParens(tree, target_node);
    var bbuf: [2]Ast.Node.Index = undefined;
    if (tree.blockStatements(&bbuf, expr)) |bstmts| {
        if (bstmts.len != 1) {
            return "each switch (v.route) prong must be a single call taking v";
        }
        expr = ast.unwrapParens(tree, bstmts[0]);
    }
    if (tree.nodeTag(expr) == .@"return") {
        expr = ast.unwrapParens(tree, tree.nodeData(expr).opt_node.unwrap() orelse {
            return "switch (v.route) prong cannot be bare return; must call a route dispatcher with v";
        });
    }
    if (tree.nodeTag(expr) == .@"try") {
        expr = ast.unwrapParens(tree, tree.nodeData(expr).node);
    }

    var cbuf: [1]Ast.Node.Index = undefined;
    const call = tree.fullCall(&cbuf, expr) orelse {
        return "each switch (v.route) prong must be a single direct call taking v";
    };
    if (try checkSimpleCalleeExpr(scratch, tree, call.ast.fn_expr)) |msg| {
        return msg;
    }

    var passes_v = false;
    for (call.ast.params) |arg| {
        if (try argPassesValidatedVar(scratch, tree, arg, v_name)) {
            passes_v = true;
        }
        if (try checkProngArgExpr(scratch, tree, arg)) |msg| return msg;
    }
    if (!passes_v) {
        return try std.fmt.allocPrint(
            scratch,
            "switch ({s}.route) prong call must pass '{s}' directly",
            .{ v_name, v_name },
        );
    }
    return null;
}

const FnOutcome = union(enum) {
    not_selected,
    valid_direct,
    forward_only: []const u8,
    valid_with_guard: []const u8,
    fail: []const u8,
};

fn classifyFnRequiresBody(
    scratch: std.mem.Allocator,
    tree: *const Ast,
    body_node: Ast.Node.Index,
    enc_names: []const []const u8,
    spec: root.FnRequires,
) !FnOutcome {
    var bbuf: [2]Ast.Node.Index = undefined;
    const stmts = tree.blockStatements(&bbuf, body_node) orelse return .{ .fail = "function body is not a block" };
    if (stmts.len == 0) return .{ .fail = "empty function body; missing required validation call" };

    // Form 2: single-statement bare forward `return [try] f(args...)` where `enc` appears only as
    // a bare direct argument and every other arg passes `checkPreValidateExpr`.
    if (stmts.len == 1) {
        if (try extractBareReturnCall(scratch, tree, stmts[0])) |rc| {
            if (try checkPreValidateCallArgs(scratch, tree, rc.call_node, enc_names, true)) |msg| {
                return .{ .fail = msg };
            }
            return .{ .forward_only = rc.target_name };
        }
    }

    // Form 3: optional leading guarded forward `if (cond) return [try] f(args...);`.
    // Both `cond` and all forward arguments are validated fail-closed (B3).
    var idx: usize = 0;
    var guard_target: ?[]const u8 = null;
    if (try extractLeadingGuardForward(scratch, tree, stmts[0])) |rc| {
        const full_if = tree.fullIf(stmts[0]).?;
        if (try checkPreValidateExpr(scratch, tree, full_if.ast.cond_expr, enc_names, false)) |msg| {
            return .{ .fail = msg };
        }
        if (try checkPreValidateCallArgs(scratch, tree, rc.call_node, enc_names, true)) |msg| {
            return .{ .fail = msg };
        }
        guard_target = rc.target_name;
        idx = 1;
    }

    // Form 1 step 1: optional leading route call from `spec.before` (with fail-closed arg check).
    var route_var: ?[]const u8 = null;
    if (idx < stmts.len and spec.before.len > 0) {
        if (try unwrapCallStatement(scratch, tree, stmts[idx])) |cm| {
            var cbuf: [1]Ast.Node.Index = undefined;
            const call = tree.fullCall(&cbuf, cm.call_node).?;
            const callee = ast.unwrapParens(tree, call.ast.fn_expr);
            if (tree.nodeTag(callee) == .identifier) {
                const cname = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(callee)));
                if (listContains(spec.before, cname)) {
                    if (cm.bound_var == null) {
                        return .{ .fail = "route function call must bind a const variable for op_contract.validate" };
                    }
                    if (try checkPreValidateCallArgs(scratch, tree, cm.call_node, enc_names, false)) |msg| {
                        return .{ .fail = msg };
                    }
                    route_var = cm.bound_var;
                    idx += 1;
                }
            }
        }
    }

    // Form 1 step 2: optional pure `const` bindings (e.g. `const facts = ...;`) before `spec.first`.
    while (idx < stmts.len) {
        if (try unwrapCallStatement(scratch, tree, stmts[idx])) |cm| {
            var cbuf: [1]Ast.Node.Index = undefined;
            const call = tree.fullCall(&cbuf, cm.call_node).?;
            if (try calleeMatchesDotted(scratch, tree, call.ast.fn_expr, spec.first)) break;
        }
        if (try isPurePreValidateConst(scratch, tree, stmts[idx], enc_names)) {
            idx += 1;
        } else {
            break;
        }
    }

    // Form 1 step 3: required literal call `spec.first` (`op_contract.validate`) with fail-closed args.
    if (idx >= stmts.len) {
        return .{ .fail = try std.fmt.allocPrint(scratch, "missing required leading call '{s}'", .{spec.first}) };
    }
    const first_match = (try unwrapCallStatement(scratch, tree, stmts[idx])) orelse {
        return .{ .fail = try std.fmt.allocPrint(scratch, "must start with required call '{s}' or a bare same-file forward", .{spec.first}) };
    };
    var fcbuf: [1]Ast.Node.Index = undefined;
    const first_call = tree.fullCall(&fcbuf, first_match.call_node).?;
    if (!try calleeMatchesDotted(scratch, tree, first_call.ast.fn_expr, spec.first)) {
        return .{ .fail = try std.fmt.allocPrint(scratch, "must start with required call '{s}' or a bare same-file forward", .{spec.first}) };
    }
    if (try checkPreValidateCallArgs(scratch, tree, first_match.call_node, enc_names, false)) |msg| {
        return .{ .fail = msg };
    }

    // If a `before` route call bound a variable `r`, verify arg 1 of `validate` is literally `r`.
    if (route_var) |rname| {
        if (first_call.ast.params.len < 2) {
            return .{ .fail = "validate call missing route argument" };
        }
        const route_arg = ast.unwrapParens(tree, first_call.ast.params[1]);
        if (tree.nodeTag(route_arg) != .identifier) {
            return .{ .fail = "validate route argument must be the route variable bound by the route function" };
        }
        const arg_name = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(route_arg)));
        if (!std.mem.eql(u8, arg_name, rname)) {
            return .{ .fail = "validate route argument does not match route variable bound by the route function" };
        }
    }

    if (spec.require_route_switch and first_match.bound_var == null) {
        return .{ .fail = try std.fmt.allocPrint(scratch, "'{s}' result must be bound (const v = ...) for switch (v.route)", .{spec.first}) };
    }
    idx += 1;

    // Form 1 step 4 (fail-closed OA-V2b, closes all of B2):
    // After `validate`, the ONLY statement allowed is one `switch (v.route)` (or `return [try] switch (v.route)`)
    // whose prongs are each a single direct call taking `v` with pure non-call/non-branching arguments.
    if (spec.require_route_switch) {
        const v_name = first_match.bound_var.?;
        if (stmts.len - idx != 1) {
            return .{ .fail = try std.fmt.allocPrint(
                scratch,
                "post-validate body must contain only one switch ({s}.route) statement (found {d} statement(s))",
                .{ v_name, stmts.len - idx },
            ) };
        }
        var post_expr = ast.unwrapParens(tree, stmts[idx]);
        if (tree.nodeTag(post_expr) == .@"return") {
            post_expr = ast.unwrapParens(tree, tree.nodeData(post_expr).opt_node.unwrap() orelse {
                return .{ .fail = try std.fmt.allocPrint(scratch, "post-validate statement must be switch ({s}.route)", .{v_name}) };
            });
        }
        if (tree.nodeTag(post_expr) == .@"try") {
            post_expr = ast.unwrapParens(tree, tree.nodeData(post_expr).node);
        }
        if (!try isSwitchOnVarRoute(scratch, tree, post_expr, v_name)) {
            return .{ .fail = try std.fmt.allocPrint(
                scratch,
                "post-validate statement must be switch ({s}.route)",
                .{v_name},
            ) };
        }
        const sw = tree.fullSwitch(post_expr).?;
        if (sw.ast.cases.len == 0) {
            return .{ .fail = try std.fmt.allocPrint(scratch, "switch ({s}.route) must have at least one prong", .{v_name}) };
        }
        for (sw.ast.cases) |case_node| {
            const sc = tree.fullSwitchCase(case_node) orelse {
                return .{ .fail = "malformed switch (v.route) prong" };
            };
            if (try checkSwitchProngTarget(scratch, tree, sc.ast.target_expr, v_name)) |msg| {
                return .{ .fail = msg };
            }
        }
    }

    if (guard_target) |gt| return .{ .valid_with_guard = gt };
    return .valid_direct;
}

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

    var scratch_arena = std.heap.ArenaAllocator.init(allocator);
    defer scratch_arena.deinit();
    const scratch = scratch_arena.allocator();

    // 2. ZC-PARSE: parse with `std.zig.Ast`.
    // Input is this repo's compiled Zig source; a parser crash exits nonzero, so it is never a false pass.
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
    var has_position_rule = false;
    var has_fn_requires_rule = false;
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
            .no_binop_on_field => {
                has_name_rule = true;
                has_position_rule = true;
            },
            .fn_requires => has_fn_requires_rule = true,
        }
    }

    // 5. Walk AST via `ast.children`, evaluate builtin + ZC-COMPUTED rules, then name/position/fn_requires rules.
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
        .has_position_rule = has_position_rule,
        .has_fn_requires_rule = has_fn_requires_rule,
        .has_decl_owners = has_decl_owners,
    };
    defer walker.deinit();

    try walker.initTokenTables();
    try ast.walk(scratch, &tree, &walker, Walker);
    try walker.evalNameRules();
    try walker.evalFnRequiresRules();
}
