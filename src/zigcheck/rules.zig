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

fn stringsMatchSpec(spec: root.StringsMatchOnlyInOwners, decoded: []const u8) bool {
    for (spec.exact) |want| {
        if (spec.ignore_case) {
            if (std.ascii.eqlIgnoreCase(decoded, want)) return true;
        } else {
            if (std.mem.eql(u8, decoded, want)) return true;
        }
    }
    for (spec.prefixes) |pre| {
        if (decoded.len < pre.len) continue;
        const head = decoded[0..pre.len];
        if (spec.ignore_case) {
            if (std.ascii.eqlIgnoreCase(head, pre)) return true;
        } else {
            if (std.mem.eql(u8, head, pre)) return true;
        }
    }
    for (spec.suffixes) |suf| {
        if (decoded.len < suf.len) continue;
        const tail = decoded[decoded.len - suf.len ..];
        if (spec.ignore_case) {
            if (std.ascii.eqlIgnoreCase(tail, suf)) return true;
        } else {
            if (std.mem.eql(u8, tail, suf)) return true;
        }
    }
    return false;
}

/// Returns true iff `tok` (e.g. `page_size_min` inside `std.heap.page_size_min`) is used strictly
/// inside an `align(...)` specifier or a `.fromByteUnits(...)` / `Alignment.fromByteUnits(...)` call.
fn isInAlignOrFromByteUnits(tree: *const Ast, pm: *const ast.ParentMap, tok: Ast.TokenIndex) bool {
    var cur = pm.tok_node[tok].unwrap() orelse return false;
    while (true) {
        const parent = pm.parents[@intFromEnum(cur)].unwrap() orelse return false;
        switch (tree.nodeTag(parent)) {
            .field_access, .grouped_expression => {
                cur = parent;
                continue;
            },
            .ptr_type_aligned, .ptr_type, .ptr_type_sentinel, .ptr_type_bit_range => {
                const pt = tree.fullPtrType(parent) orelse return false;
                return pt.ast.align_node.unwrap() == cur;
            },
            .aligned_var_decl, .global_var_decl, .local_var_decl => {
                const vd = tree.fullVarDecl(parent) orelse return false;
                return vd.ast.align_node.unwrap() == cur;
            },
            .container_field_align, .container_field => {
                const cf = tree.fullContainerField(parent) orelse return false;
                return cf.ast.align_expr.unwrap() == cur;
            },
            .fn_proto, .fn_proto_one, .fn_proto_multi => {
                var fbuf: [1]Ast.Node.Index = undefined;
                const fp = tree.fullFnProto(&fbuf, parent) orelse return false;
                return fp.ast.align_expr.unwrap() == cur;
            },
            .call_one, .call_one_comma, .call, .call_comma => {
                var cbuf: [1]Ast.Node.Index = undefined;
                const call = tree.fullCall(&cbuf, parent) orelse return false;
                if (call.ast.params.len != 1 or call.ast.params[0] != cur) return false;
                const callee = call.ast.fn_expr;
                return switch (tree.nodeTag(callee)) {
                    .enum_literal => std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(callee)), "fromByteUnits"),
                    .field_access => std.mem.eql(u8, tree.tokenSlice(tree.nodeData(callee).node_and_token[1]), "fromByteUnits"),
                    else => false,
                };
            },
            else => return false,
        }
    }
}

fn ruleTargetDecls(rule: root.Rule) []const []const u8 {
    return switch (rule) {
        .forbid_names_in_decls => |s| s.decls,
        .no_self_after_rmw => |s| s.decls,
        else => &.{},
    };
}

fn rowExtraOwnerCount(row: root.Row) usize {
    return switch (row.rule) {
        .untrusted_git_subcommands => |spec| spec.verify_owners.len + spec.listing_owners.len + spec.clone_owners.len + spec.excluded_sites.len,
        .extern_gate => |spec| spec.owner_rows.len,
        else => 0,
    };
}

fn rowExtraOwnerAt(row: root.Row, idx: usize) root.Site {
    return switch (row.rule) {
        .untrusted_git_subcommands => |spec| blk: {
            var i = idx;
            if (i < spec.verify_owners.len) break :blk spec.verify_owners[i];
            i -= spec.verify_owners.len;
            if (i < spec.listing_owners.len) break :blk spec.listing_owners[i];
            i -= spec.listing_owners.len;
            if (i < spec.clone_owners.len) break :blk spec.clone_owners[i];
            i -= spec.clone_owners.len;
            break :blk spec.excluded_sites[i];
        },
        .extern_gate => |spec| .{ .path = spec.owner_rows[idx].path },
        else => unreachable,
    };
}

/// Mutable cross-file state tracking matched scopes, seen owners, seen rule target decls,
/// and allowlist hit counts.
pub const RunState = struct {
    row_file_hits: []usize,
    owner_seen: [][]bool,
    rule_decl_seen: [][]bool,
    extra_owner_seen: [][]bool,
    extern_owner_hits: [][]u32,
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

        const rule_decl_seen = try allocator.alloc([]bool, rows.len);
        errdefer allocator.free(rule_decl_seen);
        var init_rule_decls: usize = 0;
        errdefer for (rule_decl_seen[0..init_rule_decls]) |s| allocator.free(s);
        for (rows, 0..) |row, i| {
            const decls = ruleTargetDecls(row.rule);
            rule_decl_seen[i] = try allocator.alloc(bool, decls.len);
            @memset(rule_decl_seen[i], false);
            init_rule_decls += 1;
        }

        const extra_owner_seen = try allocator.alloc([]bool, rows.len);
        errdefer allocator.free(extra_owner_seen);
        var init_extra: usize = 0;
        errdefer for (extra_owner_seen[0..init_extra]) |s| allocator.free(s);
        for (rows, 0..) |row, i| {
            extra_owner_seen[i] = try allocator.alloc(bool, rowExtraOwnerCount(row));
            @memset(extra_owner_seen[i], false);
            init_extra += 1;
        }

        const extern_owner_hits = try allocator.alloc([]u32, rows.len);
        errdefer allocator.free(extern_owner_hits);
        var init_ext_owners: usize = 0;
        errdefer for (extern_owner_hits[0..init_ext_owners]) |s| allocator.free(s);
        for (rows, 0..) |row, i| {
            const count: usize = switch (row.rule) {
                .extern_gate => |spec| spec.owner_rows.len,
                else => 0,
            };
            extern_owner_hits[i] = try allocator.alloc(u32, count);
            @memset(extern_owner_hits[i], 0);
            init_ext_owners += 1;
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
            .rule_decl_seen = rule_decl_seen,
            .extra_owner_seen = extra_owner_seen,
            .extern_owner_hits = extern_owner_hits,
            .allow_hits = allow_hits,
            .computed_hits = computed_hits,
        };
    }

    pub fn deinit(self: *RunState, allocator: std.mem.Allocator) void {
        allocator.free(self.row_file_hits);
        for (self.owner_seen) |s| allocator.free(s);
        allocator.free(self.owner_seen);
        for (self.rule_decl_seen) |s| allocator.free(s);
        allocator.free(self.rule_decl_seen);
        for (self.extra_owner_seen) |s| allocator.free(s);
        allocator.free(self.extra_owner_seen);
        for (self.extern_owner_hits) |s| allocator.free(s);
        allocator.free(self.extern_owner_hits);
        for (self.allow_hits) |s| allocator.free(s);
        allocator.free(self.allow_hits);
        allocator.free(self.computed_hits);
    }

    /// Emits `ZC-SCOPE` for empty scopes, unseen owners, or unseen rule target decls
    /// (preventing `forbid_names_in_decls` and `no_self_after_rmw` from failing open on
    /// renames), and `ZC-STALE` for allowlist entries whose hit count fell below `count`.
    pub fn finalize(
        self: *const RunState,
        allocator: std.mem.Allocator,
        rows: []const root.Row,
        computed_allow: []const root.Allow,
        report: *root.Report,
    ) !void {
        for (rows, 0..) |row, ri| {
            const scope_path = if (row.scope.len > 0 and row.scope[0].len > 0) row.scope[0] else ".";
            if (self.row_file_hits[ri] == 0) {
                const msg = try std.fmt.allocPrint(allocator, "row '{s}' scope matched zero files", .{row.id});
                defer allocator.free(msg);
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
            for (ruleTargetDecls(row.rule), 0..) |target_decl, di| {
                if (!self.rule_decl_seen[ri][di]) {
                    const msg = try std.fmt.allocPrint(
                        allocator,
                        "row '{s}' target declaration '{s}' not found",
                        .{ row.id, target_decl },
                    );
                    defer allocator.free(msg);
                    try report.addFinding(allocator, scope_path, 1, 1, "ZC-SCOPE", msg, target_decl);
                }
            }
            for (0..rowExtraOwnerCount(row)) |ei| {
                if (!self.extra_owner_seen[ri][ei]) {
                    const owner = rowExtraOwnerAt(row, ei);
                    const msg = if (owner.decl) |d|
                        try std.fmt.allocPrint(allocator, "row '{s}' owner declaration '{s}' not found", .{ row.id, d })
                    else
                        try std.fmt.allocPrint(allocator, "row '{s}' owner path not found", .{row.id});
                    defer allocator.free(msg);
                    try report.addFinding(allocator, owner.path, 1, 1, "ZC-SCOPE", msg, owner.decl orelse "");
                }
            }
            switch (row.rule) {
                .extern_gate => |spec| {
                    for (spec.owner_rows, 0..) |orow, oi| {
                        if (self.extern_owner_hits[ri][oi] == 0) {
                            const msg = try std.fmt.allocPrint(
                                allocator,
                                "row '{s}' extern owner row for '{s}' ({s}) has 0 hits",
                                .{ row.id, orow.path, orow.plg_row_id },
                            );
                            defer allocator.free(msg);
                            try report.addFinding(allocator, orow.path, 1, 1, "ZC-STALE", msg, "");
                        }
                    }
                },
                else => {},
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

    const TypeAliasDecl = struct {
        name: []const u8,
        rhs: Ast.Node.Index,
    };

    const PubFnDecl = struct {
        proto_node: Ast.Node.Index,
        body_node: ?Ast.Node.Index,
        name_tok: Ast.TokenIndex,
        fn_name: []const u8,
        decl_path: []const u8,
        is_file_scope: bool,
        in_test: bool,
    };

    allocator: std.mem.Allocator,
    scratch: std.mem.Allocator,
    rel_path: []const u8,
    tree: *const Ast,
    rows: []const root.Row,
    computed_allow: []const root.Allow,
    state: *RunState,
    report: *root.Report,
    has_builtin_rule: bool = false,
    has_name_rule: bool = false,
    has_string_rule: bool = false,
    has_position_rule: bool = false,
    has_fn_requires_rule: bool = false,
    has_no_self_after_rmw_rule: bool = false,
    has_untrusted_git_rule: bool = false,
    has_receiver_calls_rule: bool = false,
    has_literal_arg_rule: bool = false,
    has_std_path_gate_rule: bool = false,
    has_extern_gate_rule: bool = false,
    has_no_inline_asm_rule: bool = false,
    has_no_error_dropping_handlers_rule: bool = false,
    has_no_method_on_call_result_rule: bool = false,
    has_decl_owners: bool = false,
    decl_stack: std.ArrayListUnmanaged([]const u8) = .empty,
    frame_stack: std.ArrayListUnmanaged(FrameAction) = .empty,
    in_test: bool = false,
    // Per-token context tables populated when `needsTokenTables() == true`.
    decl_names: std.ArrayListUnmanaged([]const u8) = .empty,
    tok_decl_id: []u32 = &.{},
    tok_in_test: []bool = &.{},
    // Collected for `fn_requires` when `has_fn_requires_rule == true`.
    type_aliases: std.ArrayListUnmanaged(TypeAliasDecl) = .empty,
    pub_fns: std.ArrayListUnmanaged(PubFnDecl) = .empty,
    // Collected for `no_self_after_rmw` when `has_no_self_after_rmw_rule == true`.
    all_fns: std.ArrayListUnmanaged(PubFnDecl) = .empty,

    fn needsTokenTables(self: *const Walker) bool {
        return self.has_name_rule or self.has_untrusted_git_rule or self.has_receiver_calls_rule or self.has_literal_arg_rule or self.has_std_path_gate_rule or self.has_extern_gate_rule or self.has_no_inline_asm_rule or self.has_no_error_dropping_handlers_rule or self.has_no_method_on_call_result_rule;
    }

    fn tokInTest(self: *const Walker, tok: Ast.TokenIndex) bool {
        const idx: usize = @intCast(tok);
        return if (idx < self.tok_in_test.len) self.tok_in_test[idx] else false;
    }

    fn tokDecl(self: *const Walker, tok: Ast.TokenIndex) []const u8 {
        const idx: usize = @intCast(tok);
        return if (idx < self.tok_decl_id.len) self.decl_names.items[self.tok_decl_id[idx]] else "";
    }

    fn initTokenTables(self: *Walker) !void {
        if (!self.needsTokenTables()) return;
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
        self.type_aliases.deinit(self.scratch);
        self.pub_fns.deinit(self.scratch);
        self.all_fns.deinit(self.scratch);
    }

    fn currentDeclAlloc(self: *const Walker) ![]u8 {
        if (self.decl_stack.items.len == 0) return self.allocator.dupe(u8, "");
        return std.mem.join(self.allocator, ".", self.decl_stack.items);
    }

    fn stampTokenSpan(self: *Walker, node: Ast.Node.Index, mark_test: bool, mark_decl: bool) !void {
        if (!self.needsTokenTables() or self.tree.tokens.len == 0) return;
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
            if (self.rowActiveHere(ri, self.in_test)) {
                switch (row.rule) {
                    .forbid_names_in_decls => |spec| {
                        for (spec.decls, 0..) |d, di| {
                            if (!self.state.rule_decl_seen[ri][di] and std.mem.eql(u8, cur_decl, d)) {
                                self.state.rule_decl_seen[ri][di] = true;
                            }
                        }
                    },
                    else => {},
                }
            }
            for (0..rowExtraOwnerCount(row)) |ei| {
                if (self.state.extra_owner_seen[ri][ei]) continue;
                const owner = rowExtraOwnerAt(row, ei);
                if (owner.decl) |d| {
                    if (sitePathMatches(self.rel_path, owner.path) and std.mem.eql(u8, cur_decl, d)) {
                        self.state.extra_owner_seen[ri][ei] = true;
                    }
                } else if (sitePathMatches(self.rel_path, owner.path)) {
                    self.state.extra_owner_seen[ri][ei] = true;
                }
            }
        }
    }

    fn rowActiveHere(self: *const Walker, row_i: usize, in_test: bool) bool {
        const row = self.rows[row_i];
        if (!pathInScope(self.rel_path, row.scope)) return false;
        if (!row.include_tests and in_test) return false;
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

    fn emitUnallowableHit(
        self: *Walker,
        row_i: usize,
        tok: Ast.TokenIndex,
        cur_decl: []const u8,
        msg: []const u8,
    ) !void {
        const lc = tokenLineCol(self.tree, tok);
        try self.report.addFinding(self.allocator, self.rel_path, lc.line, lc.col, self.rows[row_i].id, msg, cur_decl);
    }

    fn consumeStdPathAllow(
        self: *Walker,
        row_i: usize,
        cur_decl: []const u8,
        hit_name: []const u8,
        want_type: bool,
    ) bool {
        const row = self.rows[row_i];
        for (row.allow, 0..) |a, ai| {
            if (a.allow_type != want_type) continue;
            if (!siteMatches(self.rel_path, cur_decl, a.site)) continue;
            const want_name = a.name orelse continue;
            if (!std.mem.eql(u8, hit_name, want_name)) continue;
            self.state.allow_hits[row_i][ai] += 1;
            if (self.state.allow_hits[row_i][ai] <= a.count) return true;
            return false;
        }
        return false;
    }

    fn consumeNamedAllow(self: *Walker, row_i: usize, cur_decl: []const u8, hit_name: []const u8) bool {
        const row = self.rows[row_i];
        for (row.allow, 0..) |a, ai| {
            if (!siteMatches(self.rel_path, cur_decl, a.site)) continue;
            const want_name = a.name orelse continue;
            if (!std.mem.eql(u8, hit_name, want_name)) continue;
            self.state.allow_hits[row_i][ai] += 1;
            if (self.state.allow_hits[row_i][ai] <= a.count) return true;
            return false;
        }
        return false;
    }

    fn findRowIndexById(self: *const Walker, id: []const u8) ?usize {
        for (self.rows, 0..) |r, ri| {
            if (std.mem.eql(u8, r.id, id)) return ri;
        }
        return null;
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

                if (self.has_fn_requires_rule and container_scope and !self.in_test and
                    tree.tokenTag(vd.ast.mut_token) == .keyword_const)
                {
                    if (vd.ast.init_node.unwrap()) |init_n| {
                        if (!init_is_container) {
                            const alias_copy = try self.scratch.dupe(u8, var_name);
                            try self.type_aliases.append(self.scratch, .{ .name = alias_copy, .rhs = init_n });
                        }
                    }
                }

                if (container_scope or init_is_container) {
                    try self.pushDecl(var_name, node);
                    action.pop_decl = true;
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

                    if (self.has_fn_requires_rule and fp.visib_token != null and
                        tree.tokenTag(fp.visib_token.?) == .keyword_pub)
                    {
                        const decl_path = try std.mem.join(self.scratch, ".", self.decl_stack.items);
                        try self.pub_fns.append(self.scratch, .{
                            .proto_node = pair[0],
                            .body_node = pair[1],
                            .name_tok = ntok,
                            .fn_name = try self.scratch.dupe(u8, fn_name),
                            .decl_path = decl_path,
                            .is_file_scope = is_file_scope,
                            .in_test = self.in_test,
                        });
                    }
                    if (self.has_no_self_after_rmw_rule) {
                        const decl_path = try std.mem.join(self.scratch, ".", self.decl_stack.items);
                        try self.all_fns.append(self.scratch, .{
                            .proto_node = pair[0],
                            .body_node = pair[1],
                            .name_tok = ntok,
                            .fn_name = try self.scratch.dupe(u8, fn_name),
                            .decl_path = decl_path,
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

                        if (self.has_fn_requires_rule and fp.visib_token != null and
                            tree.tokenTag(fp.visib_token.?) == .keyword_pub)
                        {
                            const decl_path = try std.mem.join(self.scratch, ".", self.decl_stack.items);
                            try self.pub_fns.append(self.scratch, .{
                                .proto_node = node,
                                .body_node = null,
                                .name_tok = ntok,
                                .fn_name = try self.scratch.dupe(u8, fn_name),
                                .decl_path = decl_path,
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
                            .no_embed_suffixes => |suffixes| {
                                if (std.mem.eql(u8, bname, "@" ++ "embedFile") and params.len >= 1) {
                                    const arg_node = ast.unwrapNameExpr(tree, params[0]);
                                    if (try ast.decodeStringNode(self.allocator, tree, arg_node)) |decoded| {
                                        defer self.allocator.free(decoded);
                                        var matched = false;
                                        for (suffixes) |suf| {
                                            if (std.mem.endsWith(u8, decoded, suf)) {
                                                matched = true;
                                                break;
                                            }
                                        }
                                        if (matched) {
                                            const msg = try std.fmt.allocPrint(self.allocator, "forbidden {s} target '{s}' outside owner", .{ bname, decoded });
                                            defer self.allocator.free(msg);
                                            try self.emitRowHit(ri, main_tok, bname, msg);
                                        }
                                    } else {
                                        const msg = try std.fmt.allocPrint(self.allocator, "non-literal {s} target outside owner", .{bname});
                                        defer self.allocator.free(msg);
                                        try self.emitRowHit(ri, main_tok, bname, msg);
                                    }
                                }
                            },
                            .names_only_in_owners, .align_only_names, .strings_only_in_owners, .strings_match_only_in_owners, .no_binop_on_field, .fn_requires, .forbid_names_in_decls, .no_self_after_rmw, .untrusted_git_subcommands, .receiver_aware_calls, .literal_arg, .std_path_gate, .extern_gate, .no_inline_asm, .no_error_dropping_handlers, .no_method_on_call_result => {},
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
            .string_literal, .multiline_string_literal => {
                if (self.has_string_rule) {
                    if (try ast.decodeStringNode(self.allocator, tree, node)) |decoded| {
                        defer self.allocator.free(decoded);
                        for (self.rows, 0..) |row, ri| {
                            if (!self.rowActiveHere(ri, self.in_test)) continue;
                            switch (row.rule) {
                                .strings_only_in_owners => |list| {
                                    if (listContains(list, decoded)) {
                                        const msg = try std.fmt.allocPrint(self.allocator, "forbidden string literal '{s}' outside owner", .{decoded});
                                        defer self.allocator.free(msg);
                                        try self.emitRowHit(ri, main_tok, decoded, msg);
                                    }
                                },
                                .strings_match_only_in_owners => |spec| {
                                    if (stringsMatchSpec(spec, decoded)) {
                                        const msg = try std.fmt.allocPrint(self.allocator, "forbidden string literal '{s}' outside owner", .{decoded});
                                        defer self.allocator.free(msg);
                                        try self.emitRowHit(ri, main_tok, decoded, msg);
                                    }
                                },
                                .no_builtin, .no_embed_suffixes, .names_only_in_owners, .align_only_names, .no_binop_on_field, .fn_requires, .forbid_names_in_decls, .no_self_after_rmw, .untrusted_git_subcommands, .receiver_aware_calls, .literal_arg, .std_path_gate, .extern_gate, .no_inline_asm, .no_error_dropping_handlers, .no_method_on_call_result => {},
                            }
                        }
                    }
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

    fn evalNameRules(self: *Walker, pm_opt: ?*const ast.ParentMap) !void {
        if (!self.has_name_rule) return;
        var tokens = try ast.collectNameTokens(self.scratch, self.tree);
        defer tokens.deinit(self.scratch);

        for (tokens.items) |nt| {
            const in_test = self.tokInTest(nt.tok);
            const cur_decl = self.tokDecl(nt.tok);

            for (self.rows, 0..) |row, ri| {
                if (!self.rowActiveHere(ri, in_test)) continue;
                switch (row.rule) {
                    .names_only_in_owners => |spec| {
                        if (spec.fn_decls_only and (nt.tok == 0 or self.tree.tokenTag(nt.tok - 1) != .keyword_fn)) {
                            continue;
                        }
                        if (matchersMatch(spec.names, nt.name) and !matchersMatch(spec.exclude, nt.name)) {
                            const msg = try std.fmt.allocPrint(self.allocator, "forbidden name '{s}' outside owner", .{nt.name});
                            defer self.allocator.free(msg);
                            try self.emitRowHitAtDecl(ri, nt.tok, cur_decl, nt.name, msg);
                        }
                    },
                    .align_only_names => |names| {
                        if (listContains(names, nt.name)) {
                            if (!isInAlignOrFromByteUnits(self.tree, pm_opt.?, nt.tok)) {
                                const msg = try std.fmt.allocPrint(
                                    self.allocator,
                                    "forbidden non-alignment use of '{s}' (allowed only in align(...) or .fromByteUnits(...))",
                                    .{nt.name},
                                );
                                defer self.allocator.free(msg);
                                try self.emitRowHitAtDecl(ri, nt.tok, cur_decl, nt.name, msg);
                            }
                        }
                    },
                    .no_binop_on_field => |spec| {
                        if (listContains(spec.fields, nt.name)) {
                            const pos = ast.tokenPosition(self.tree, pm_opt.?, nt.tok);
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
                    .forbid_names_in_decls => |spec| {
                        var in_target_decl = false;
                        for (spec.decls) |target_decl| {
                            if (declMatches(cur_decl, target_decl)) {
                                in_target_decl = true;
                                break;
                            }
                        }
                        if (in_target_decl and matchersMatch(spec.names, nt.name)) {
                            const msg = try std.fmt.allocPrint(
                                self.allocator,
                                "forbidden name '{s}' inside restricted declaration '{s}'",
                                .{ nt.name, cur_decl },
                            );
                            defer self.allocator.free(msg);
                            try self.emitRowHitAtDecl(ri, nt.tok, cur_decl, nt.name, msg);
                        }
                    },
                    .no_builtin, .no_embed_suffixes, .strings_only_in_owners, .strings_match_only_in_owners, .fn_requires, .no_self_after_rmw, .untrusted_git_subcommands, .receiver_aware_calls, .literal_arg, .std_path_gate, .extern_gate, .no_inline_asm, .no_error_dropping_handlers, .no_method_on_call_result => {},
                }
            }
        }
    }

    fn evalNoSelfAfterRmwRules(self: *Walker) !void {
        if (!self.has_no_self_after_rmw_rule) return;

        for (self.rows, 0..) |row, ri| {
            const spec = switch (row.rule) {
                .no_self_after_rmw => |s| s,
                else => continue,
            };
            if (!pathInScope(self.rel_path, row.scope)) continue;

            for (self.all_fns.items) |f| {
                if (!row.include_tests and f.in_test) continue;
                const matched_idx: ?usize = for (spec.decls, 0..) |d, di| {
                    if (std.mem.eql(u8, f.decl_path, d)) break di;
                } else null;
                const di = matched_idx orelse continue;
                const body = f.body_node orelse continue;
                self.state.rule_decl_seen[ri][di] = true;

                var sbuf: [2]Ast.Node.Index = undefined;
                const stmts = self.tree.blockStatements(&sbuf, body) orelse continue;

                var rmw_idx: ?usize = null;
                for (stmts, 0..) |stmt, si| {
                    if (subtreeContainsMethodAccess(self.tree, stmt, spec.rmw_method)) {
                        rmw_idx = si;
                        break;
                    }
                }
                const rmw_si = rmw_idx orelse {
                    const msg = try std.fmt.allocPrint(
                        self.allocator,
                        "release function '{s}' missing atomic RMW '{s}'",
                        .{ f.decl_path, spec.rmw_method },
                    );
                    defer self.allocator.free(msg);
                    try self.emitRowHitAtDecl(ri, f.name_tok, f.decl_path, spec.rmw_method, msg);
                    continue;
                };

                // Pre-RMW tightening: forbid `defer`/`errdefer` capturing `self` (which would run
                // after the RMW!) and forbid aliasing `self` (`const h = self`).
                for (stmts[0..rmw_si]) |pre_stmt| {
                    const tag = self.tree.nodeTag(pre_stmt);
                    if (tag == .@"defer" or tag == .@"errdefer") {
                        if (findFirstIdentInSubtree(self.tree, pre_stmt, spec.receiver)) |bad_tok| {
                            const msg = try std.fmt.allocPrint(
                                self.allocator,
                                "forbidden defer/errdefer referencing '{s}' before release RMW",
                                .{spec.receiver},
                            );
                            defer self.allocator.free(msg);
                            try self.emitRowHitAtDecl(ri, bad_tok, f.decl_path, spec.receiver, msg);
                        }
                    } else if (self.tree.fullVarDecl(pre_stmt)) |vd| {
                        if (vd.ast.init_node.unwrap()) |init_n| {
                            if (self.tree.nodeTag(init_n) == .identifier and
                                std.mem.eql(u8, self.tree.tokenSlice(self.tree.nodeMainToken(init_n)), spec.receiver))
                            {
                                const msg = try std.fmt.allocPrint(
                                    self.allocator,
                                    "forbidden alias of '{s}' before release RMW",
                                    .{spec.receiver},
                                );
                                defer self.allocator.free(msg);
                                try self.emitRowHitAtDecl(ri, self.tree.nodeMainToken(init_n), f.decl_path, spec.receiver, msg);
                            }
                        }
                    }
                }

                const start_after = rmw_si + 1;

                for (stmts[start_after..]) |stmt| {
                    if (self.tree.fullIf(stmt)) |full_if| {
                        if (isDropGuardCondition(self.tree, full_if.ast.cond_expr, spec.drop_guard_var)) {
                            // Sole-drop branch (`if (prev_refs == 1) { ... }`): allow `then_expr`
                            // ONLY up to the `drop_fn` call (nothing may touch `self` after `drop_fn`
                            // frees the Hold!), and still forbid `self` in `cond_expr` / `else_expr`.
                            if (findFirstIdentInSubtree(self.tree, full_if.ast.cond_expr, spec.receiver)) |bad_tok| {
                                const msg = try std.fmt.allocPrint(
                                    self.allocator,
                                    "forbidden '{s}' access in post-RMW condition",
                                    .{spec.receiver},
                                );
                                defer self.allocator.free(msg);
                                try self.emitRowHitAtDecl(ri, bad_tok, f.decl_path, spec.receiver, msg);
                            }
                            var drop_sbuf: [2]Ast.Node.Index = undefined;
                            if (self.tree.blockStatements(&drop_sbuf, full_if.ast.then_expr)) |then_stmts| {
                                var saw_drop = false;
                                for (then_stmts) |ts| {
                                    if (saw_drop) {
                                        if (findFirstIdentInSubtree(self.tree, ts, spec.receiver)) |bad_tok| {
                                            const msg = try std.fmt.allocPrint(
                                                self.allocator,
                                                "forbidden '{s}' access after drop_fn inside sole-drop branch",
                                                .{spec.receiver},
                                            );
                                            defer self.allocator.free(msg);
                                            try self.emitRowHitAtDecl(ri, bad_tok, f.decl_path, spec.receiver, msg);
                                        }
                                    } else if (subtreeContainsMethodAccess(self.tree, ts, "drop_fn")) {
                                        saw_drop = true;
                                    }
                                }
                            }
                            if (full_if.ast.else_expr.unwrap()) |else_node| {
                                if (findFirstIdentInSubtree(self.tree, else_node, spec.receiver)) |bad_tok| {
                                    const msg = try std.fmt.allocPrint(
                                        self.allocator,
                                        "forbidden '{s}' access in post-RMW else branch",
                                        .{spec.receiver},
                                    );
                                    defer self.allocator.free(msg);
                                    try self.emitRowHitAtDecl(ri, bad_tok, f.decl_path, spec.receiver, msg);
                                }
                            }
                            continue;
                        }
                    }

                    if (findFirstIdentInSubtree(self.tree, stmt, spec.receiver)) |bad_tok| {
                        const msg = try std.fmt.allocPrint(
                            self.allocator,
                            "forbidden '{s}' access after release RMW outside '{s} == 1' drop branch",
                            .{ spec.receiver, spec.drop_guard_var },
                        );
                        defer self.allocator.free(msg);
                        try self.emitRowHitAtDecl(ri, bad_tok, f.decl_path, spec.receiver, msg);
                    }
                }
            }
        }
    }

    fn evalReceiverAwareCallsRules(self: *Walker, pm: *const ast.ParentMap) !void {
        if (!self.has_receiver_calls_rule) return;

        for (self.rows, 0..) |row, ri| {
            const spec = switch (row.rule) {
                .receiver_aware_calls => |s| s,
                else => continue,
            };
            if (!pathInScope(self.rel_path, row.scope)) continue;

            const mod_aliases = try analyzeImportAliases(
                self.scratch,
                self.tree,
                pm,
                self.tok_in_test,
                row.include_tests,
                spec.allowed_import_module,
                false,
            );

            const Ctx = struct {
                walker: *Walker,
                row_i: usize,
                include_tests: bool,
                spec: root.ReceiverAwareCalls,
                mod_aliases: *const ImportAliases,
            };
            const Hooks = struct {
                pub fn enter(ctx: *Ctx, node: Ast.Node.Index) !bool {
                    const tree = ctx.walker.tree;
                    const main_tok = tree.nodeMainToken(node);
                    if (!ctx.include_tests and ctx.walker.tokInTest(main_tok)) return true;

                    switch (tree.nodeTag(node)) {
                        .field_access => {
                            const pair = tree.nodeData(node).node_and_token;
                            const field_tok = pair[1];
                            const field_name = try ast.decodeIdent(ctx.walker.scratch, tree.tokenSlice(field_tok));
                            const cur_decl = ctx.walker.tokDecl(field_tok);

                            if (listContains(ctx.spec.owner_module_methods, field_name)) {
                                if (!try isTrustedImportReceiver(ctx.walker.scratch, tree, pair[0], ctx.mod_aliases, ctx.spec.allowed_import_module)) {
                                    const msg = try std.fmt.allocPrint(
                                        ctx.walker.allocator,
                                        "forbidden raw filesystem call/member '.{s}' outside owner",
                                        .{field_name},
                                    );
                                    defer ctx.walker.allocator.free(msg);
                                    try ctx.walker.emitRowHitAtDecl(ctx.row_i, field_tok, cur_decl, field_name, msg);
                                }
                            }
                        },
                        .identifier => {
                            const ident_name = try ast.decodeIdent(ctx.walker.scratch, tree.tokenSlice(main_tok));
                            if (listContains(ctx.spec.owner_module_methods, ident_name)) {
                                const cur_decl = ctx.walker.tokDecl(main_tok);
                                const msg = try std.fmt.allocPrint(
                                    ctx.walker.allocator,
                                    "forbidden bare filesystem call/reference '{s}' outside owner",
                                    .{ident_name},
                                );
                                defer ctx.walker.allocator.free(msg);
                                try ctx.walker.emitRowHitAtDecl(ctx.row_i, main_tok, cur_decl, ident_name, msg);
                            }
                        },
                        .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {
                            const bname = tree.tokenSlice(main_tok);
                            var pbuf: [2]Ast.Node.Index = undefined;
                            const params = tree.builtinCallParams(&pbuf, node) orelse &.{};
                            if (std.mem.eql(u8, bname, "@field") and params.len >= 2) {
                                const name_node = ast.unwrapNameExpr(tree, params[1]);
                                if (try ast.decodeStringNode(ctx.walker.scratch, tree, name_node)) |field_name| {
                                    const tok = tree.nodeMainToken(name_node);
                                    const cur_decl = ctx.walker.tokDecl(tok);
                                    if (listContains(ctx.spec.owner_module_methods, field_name)) {
                                        if (!try isTrustedImportReceiver(ctx.walker.scratch, tree, params[0], ctx.mod_aliases, ctx.spec.allowed_import_module)) {
                                            const msg = try std.fmt.allocPrint(
                                                ctx.walker.allocator,
                                                "forbidden raw filesystem @field(..., \"{s}\") outside owner",
                                                .{field_name},
                                            );
                                            defer ctx.walker.allocator.free(msg);
                                            try ctx.walker.emitRowHitAtDecl(ctx.row_i, tok, cur_decl, field_name, msg);
                                        }
                                    }
                                }
                            }
                        },
                        else => {},
                    }
                    return true;
                }
            };

            var cctx: Ctx = .{
                .walker = self,
                .row_i = ri,
                .include_tests = row.include_tests,
                .spec = spec,
                .mod_aliases = &mod_aliases,
            };
            try ast.walk(self.scratch, self.tree, &cctx, Hooks);
        }
    }

    fn evalStdPathGateRules(self: *Walker, pm: *const ast.ParentMap) !void {
        if (!self.has_std_path_gate_rule) return;

        for (self.rows, 0..) |row, ri| {
            const spec = switch (row.rule) {
                .std_path_gate => |s| s,
                else => continue,
            };
            if (!pathInScope(self.rel_path, row.scope)) continue;
            if (self.isOwnedHere(row, "")) continue;

            // N1: `@import("std")` may appear only as a non-pub container-level `const std = @import("std");`,
            // and no other declaration, parameter, or capture in the file may be named `std`.
            const std_aliases = try analyzeImportAliases(
                self.scratch,
                self.tree,
                pm,
                self.tok_in_test,
                row.include_tests,
                "std",
                true,
            );
            for (std_aliases.escaped_imports) |esc| {
                const cur_decl = self.tokDecl(esc.tok);
                try self.emitUnallowableHit(ri, esc.tok, cur_decl, esc.reason);
            }
            for (std_aliases.direct_import_nodes) |din| {
                const tok = self.tree.nodeMainToken(din);
                const cur_decl = self.tokDecl(tok);
                try self.emitUnallowableHit(
                    ri,
                    tok,
                    cur_decl,
                    "inline @import(\"std\") access is forbidden; bind container-level `const std = @import(\"std\");`",
                );
            }
            for (std_aliases.shadowed_sites) |sh| {
                const cur_decl = self.tokDecl(sh.tok);
                const msg = try std.fmt.allocPrint(
                    self.allocator,
                    "import alias '{s}' for 'std' is shadowed (fail-closed)",
                    .{sh.name},
                );
                defer self.allocator.free(msg);
                try self.emitUnallowableHit(ri, sh.tok, cur_decl, msg);
            }
            const Ctx = struct {
                walker: *Walker,
                row_i: usize,
                include_tests: bool,
                spec: root.StdPathGate,
                pm: *const ast.ParentMap,
            };
            const Hooks = struct {
                pub fn enter(ctx: *Ctx, node: Ast.Node.Index) !bool {
                    const tree = ctx.walker.tree;
                    const main_tok = tree.nodeMainToken(node);
                    if (!ctx.include_tests and ctx.walker.tokInTest(main_tok)) return true;

                    switch (tree.nodeTag(node)) {
                        .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
                            const vd = tree.fullVarDecl(node).?;
                            const name_tok = vd.ast.mut_token + 1;
                            const nm = try ast.decodeIdent(ctx.walker.scratch, tree.tokenSlice(name_tok));
                            const cur_decl = ctx.walker.tokDecl(name_tok);
                            const is_std_import = if (vd.ast.init_node.unwrap()) |init_n| blk: {
                                const mod = (try importModuleName(ctx.walker.scratch, tree, ast.unwrapNameExpr(tree, init_n))) orelse break :blk false;
                                break :blk std.mem.eql(u8, mod, "std");
                            } else false;

                            if (is_std_import) {
                                if (vd.visib_token == null and tree.tokenTag(vd.ast.mut_token) == .keyword_const) {
                                    if (!std.mem.eql(u8, nm, "std")) {
                                        const msg = try std.fmt.allocPrint(
                                            ctx.walker.allocator,
                                            "@import(\"std\") must be named 'std', not '{s}'",
                                            .{nm},
                                        );
                                        defer ctx.walker.allocator.free(msg);
                                        try ctx.walker.emitUnallowableHit(ctx.row_i, name_tok, cur_decl, msg);
                                    } else {
                                        const parent_opt = ctx.pm.parents[@backingInt(node)].unwrap();
                                        if (parent_opt == null or !isContainerNodeTag(tree.nodeTag(parent_opt.?))) {
                                            try ctx.walker.emitUnallowableHit(
                                                ctx.row_i,
                                                name_tok,
                                                cur_decl,
                                                "`const std = @import(\"std\");` must be a container-level declaration",
                                            );
                                        }
                                    }
                                }
                            }
                        },
                        .identifier => {
                            const nm = try ast.decodeIdent(ctx.walker.scratch, tree.tokenSlice(main_tok));
                            if (!std.mem.eql(u8, nm, "std")) return true;
                            if (!isStdChainContinuation(tree, ctx.pm, node)) {
                                const cur_decl = ctx.walker.tokDecl(main_tok);
                                try ctx.walker.emitUnallowableHit(
                                    ctx.row_i,
                                    main_tok,
                                    cur_decl,
                                    "'std' may not be used as a value outside fsopen",
                                );
                            }
                        },
                        .field_access, .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {
                            if (tree.nodeTag(node) != .field_access) {
                                const bname = tree.tokenSlice(main_tok);
                                if (std.mem.eql(u8, bname, "@TypeOf")) {
                                    if (isForbiddenTypeOfPosition(tree, ctx.pm, node)) {
                                        const cur_decl = ctx.walker.tokDecl(main_tok);
                                        if (!ctx.walker.consumeStdPathAllow(ctx.row_i, cur_decl, "@TypeOf", false)) {
                                            try ctx.walker.emitUnallowableHit(
                                                ctx.row_i,
                                                main_tok,
                                                cur_decl,
                                                "@TypeOf(...) as member-access base, declaration initializer, or return requires an FS-N allow row",
                                            );
                                        }
                                    }
                                    return true;
                                }
                                if (!std.mem.eql(u8, bname, "@field")) return true;
                            }

                            // N4b: `<x>.vtable.<m>` where `<m>` starts with `dir[A-Z]` or `file[A-Z]`
                            // (or non-literal `@field(<x>.vtable, ...)`).
                            if (try checkVtableFsAccess(ctx.walker.scratch, tree, node)) |vfat| {
                                const cur_decl = ctx.walker.tokDecl(vfat.tok);
                                if (vfat.non_literal) {
                                    try ctx.walker.emitUnallowableHit(
                                        ctx.row_i,
                                        vfat.tok,
                                        cur_decl,
                                        "non-literal @field on '.vtable' is forbidden outside fsopen (fail-closed)",
                                    );
                                } else {
                                    const msg = try std.fmt.allocPrint(
                                        ctx.walker.allocator,
                                        "filesystem vtable member '.vtable.{s}' is forbidden outside fsopen",
                                        .{vfat.member},
                                    );
                                    defer ctx.walker.allocator.free(msg);
                                    try ctx.walker.emitUnallowableHit(ctx.row_i, vfat.tok, cur_decl, msg);
                                }
                            }

                            if (isStdChainContinuation(tree, ctx.pm, node)) return true;

                            const chain = (try extractStdPathChain(ctx.walker.scratch, tree, node)) orelse return true;
                            const cur_decl = ctx.walker.tokDecl(chain.tok);
                            if (chain.non_literal_field) {
                                try ctx.walker.emitUnallowableHit(
                                    ctx.row_i,
                                    chain.tok,
                                    cur_decl,
                                    "non-literal @field on std path is forbidden (fail-closed)",
                                );
                                return true;
                            }

                            // `@hasDecl(std.posix, "sigaction")`: check the queried member path
                            // (`posix.sigaction`) instead of treating the container `std.posix` as a value.
                            var effective_path = chain.path;
                            var pos = classifyStdPathPosition(tree, ctx.pm, node);
                            if (pos == .value) {
                                if (parentStripping(tree, ctx.pm, node, false)) |hstep| {
                                    if (isBuiltinCallTag(tree.nodeTag(hstep.parent)) and
                                        std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(hstep.parent)), "@hasDecl"))
                                    {
                                        var hpbuf: [2]Ast.Node.Index = undefined;
                                        if (tree.builtinCallParams(&hpbuf, hstep.parent)) |hparams| {
                                            if (hparams.len >= 2 and hparams[0] == hstep.child) {
                                                const member_node = ast.unwrapNameExpr(tree, hparams[1]);
                                                if (try ast.decodeStringNode(ctx.walker.scratch, tree, member_node)) |mname| {
                                                    effective_path = try std.fmt.allocPrint(ctx.walker.scratch, "{s}.{s}", .{ chain.path, mname });
                                                    pos = .type_pos;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            const full_with_std = try std.fmt.allocPrint(ctx.walker.scratch, "std.{s}", .{effective_path});

                            if (lookupStdPath(ctx.spec.allowed_paths, effective_path)) |entry| {
                                switch (entry.kind) {
                                    .subtree, .constant => return true,
                                    .member, .member_prefix => {
                                        if (pos == .callee or pos == .type_pos) return true;
                                        const msg = try std.fmt.allocPrint(
                                            ctx.walker.allocator,
                                            "std member '{s}' may only appear as a direct callee or type, not as a value",
                                            .{full_with_std},
                                        );
                                        defer ctx.walker.allocator.free(msg);
                                        try ctx.walker.emitUnallowableHit(ctx.row_i, chain.tok, cur_decl, msg);
                                        return true;
                                    },
                                    .type => {
                                        if (pos == .type_pos) return true;
                                        const msg = try std.fmt.allocPrint(
                                            ctx.walker.allocator,
                                            "std type '{s}' may only appear in a type position, not as a value",
                                            .{full_with_std},
                                        );
                                        defer ctx.walker.allocator.free(msg);
                                        try ctx.walker.emitUnallowableHit(ctx.row_i, chain.tok, cur_decl, msg);
                                        return true;
                                    },
                                    .owned => {
                                        const pos_ok = if (entry.type_only)
                                            pos == .type_pos
                                        else if (entry.allow_value)
                                            true
                                        else
                                            (pos == .callee or pos == .type_pos);
                                        if (!pos_ok) {
                                            const msg = try std.fmt.allocPrint(
                                                ctx.walker.allocator,
                                                "owned std path '{s}' is not permitted in this syntactic position",
                                                .{full_with_std},
                                            );
                                            defer ctx.walker.allocator.free(msg);
                                            try ctx.walker.emitUnallowableHit(ctx.row_i, chain.tok, cur_decl, msg);
                                            return true;
                                        }
                                        const owner_id = entry.owner_row_id orelse {
                                            const msg = try std.fmt.allocPrint(
                                                ctx.walker.allocator,
                                                "owned std path '{s}' missing owner_row_id",
                                                .{full_with_std},
                                            );
                                            defer ctx.walker.allocator.free(msg);
                                            try ctx.walker.emitUnallowableHit(ctx.row_i, chain.tok, cur_decl, msg);
                                            return true;
                                        };
                                        const target_ri = ctx.walker.findRowIndexById(owner_id) orelse {
                                            const msg = try std.fmt.allocPrint(
                                                ctx.walker.allocator,
                                                "owned std path '{s}' references unknown row '{s}'",
                                                .{ full_with_std, owner_id },
                                            );
                                            defer ctx.walker.allocator.free(msg);
                                            try ctx.walker.emitUnallowableHit(ctx.row_i, chain.tok, cur_decl, msg);
                                            return true;
                                        };
                                        const target_row = ctx.walker.rows[target_ri];
                                        if (ctx.walker.isOwnedHere(target_row, cur_decl)) return true;

                                        const allow_seg = entry.allow_name orelse lastDotSegment(effective_path);
                                        const target_already_counts = pathInScope(ctx.walker.rel_path, target_row.scope) and switch (target_row.rule) {
                                            .names_only_in_owners => |ns| matchersMatch(ns.names, allow_seg) and !matchersMatch(ns.exclude, allow_seg),
                                            else => false,
                                        };
                                        if (target_already_counts) {
                                            return true;
                                        }
                                        const msg = try std.fmt.allocPrint(
                                            ctx.walker.allocator,
                                            "forbidden std path '{s}' outside {s} owners",
                                            .{ full_with_std, owner_id },
                                        );
                                        defer ctx.walker.allocator.free(msg);
                                        try ctx.walker.emitRowHitAtDecl(target_ri, chain.tok, cur_decl, allow_seg, msg);
                                        return true;
                                    },
                                }
                            }

                            if (pos == .value) {
                                const msg = try std.fmt.allocPrint(
                                    ctx.walker.allocator,
                                    "denied std path '{s}' cannot be bound, passed, or returned as a value",
                                    .{full_with_std},
                                );
                                defer ctx.walker.allocator.free(msg);
                                const lc = tokenLineCol(tree, chain.tok);
                                try ctx.walker.report.addFinding(ctx.walker.allocator, ctx.walker.rel_path, lc.line, lc.col, ctx.walker.rows[ctx.row_i].id, msg, cur_decl);
                                return true;
                            }
                            const want_type = (pos == .type_pos);
                            if (ctx.walker.consumeStdPathAllow(ctx.row_i, cur_decl, full_with_std, want_type)) {
                                return true;
                            }
                            const msg = try std.fmt.allocPrint(
                                ctx.walker.allocator,
                                "denied std path '{s}' ({s} position) outside fsopen",
                                .{ full_with_std, if (want_type) "type" else "callee" },
                            );
                            defer ctx.walker.allocator.free(msg);
                            const lc = tokenLineCol(tree, chain.tok);
                            try ctx.walker.report.addFinding(ctx.walker.allocator, ctx.walker.rel_path, lc.line, lc.col, ctx.walker.rows[ctx.row_i].id, msg, cur_decl);
                        },
                        else => {},
                    }
                    return true;
                }
            };

            var cctx: Ctx = .{
                .walker = self,
                .row_i = ri,
                .include_tests = row.include_tests,
                .spec = spec,
                .pm = pm,
            };
            try ast.walk(self.scratch, self.tree, &cctx, Hooks);
        }
    }

    fn checkExternSymbol(
        self: *Walker,
        row_i: usize,
        spec: root.ExternGate,
        tok: Ast.TokenIndex,
        cur_decl: []const u8,
        sym_name: []const u8,
        is_pub: bool,
    ) !void {
        for (spec.owner_rows, 0..) |orow, oi| {
            if (!sitePathMatches(self.rel_path, orow.path)) continue;
            const plg_ri = self.findRowIndexById(orow.plg_row_id) orelse {
                const msg = try std.fmt.allocPrint(
                    self.allocator,
                    "extern owner row for '{s}' references unknown row '{s}'",
                    .{ orow.path, orow.plg_row_id },
                );
                defer self.allocator.free(msg);
                try self.emitUnallowableHit(row_i, tok, cur_decl, msg);
                return;
            };
            const plg_spec = switch (self.rows[plg_ri].rule) {
                .names_only_in_owners => |ns| ns,
                else => {
                    const msg = try std.fmt.allocPrint(
                        self.allocator,
                        "extern owner row for '{s}' references non-name row '{s}'",
                        .{ orow.path, orow.plg_row_id },
                    );
                    defer self.allocator.free(msg);
                    try self.emitUnallowableHit(row_i, tok, cur_decl, msg);
                    return;
                },
            };
            if (matchersMatch(plg_spec.names, sym_name) and !matchersMatch(plg_spec.exclude, sym_name)) {
                if (is_pub and !orow.allow_pub) {
                    const msg = try std.fmt.allocPrint(
                        self.allocator,
                        "extern symbol '{s}' in owner '{s}' may not be 'pub' (B2)",
                        .{ sym_name, orow.path },
                    );
                    defer self.allocator.free(msg);
                    try self.emitUnallowableHit(row_i, tok, cur_decl, msg);
                    return;
                }
                self.state.extern_owner_hits[row_i][oi] += 1;
                return;
            }
        }

        if (is_pub) {
            const msg = try std.fmt.allocPrint(
                self.allocator,
                "extern symbol '{s}' outside owner row must not be 'pub' (B2)",
                .{sym_name},
            );
            defer self.allocator.free(msg);
            try self.emitUnallowableHit(row_i, tok, cur_decl, msg);
            return;
        }
        if (self.consumeNamedAllow(row_i, cur_decl, sym_name)) return;
        const msg = try std.fmt.allocPrint(
            self.allocator,
            "unallowlisted extern symbol '{s}'",
            .{sym_name},
        );
        defer self.allocator.free(msg);
        try self.emitUnallowableHit(row_i, tok, cur_decl, msg);
    }

    fn evalExternGateRules(self: *Walker, pm: *const ast.ParentMap) !void {
        if (!self.has_extern_gate_rule) return;

        for (self.rows, 0..) |row, ri| {
            const spec = switch (row.rule) {
                .extern_gate => |s| s,
                else => continue,
            };
            if (!pathInScope(self.rel_path, row.scope)) continue;
            if (pathInScope(self.rel_path, spec.exempt_prefixes)) continue;
            if (self.isOwnedHere(row, "")) continue;

            const Ctx = struct {
                walker: *Walker,
                row_i: usize,
                include_tests: bool,
                spec: root.ExternGate,
                pm: *const ast.ParentMap,
            };
            const Hooks = struct {
                pub fn enter(ctx: *Ctx, node: Ast.Node.Index) !bool {
                    const tree = ctx.walker.tree;
                    const main_tok = tree.nodeMainToken(node);
                    if (!ctx.include_tests and ctx.walker.tokInTest(main_tok)) return true;

                    switch (tree.nodeTag(node)) {
                        .fn_proto_simple, .fn_proto_multi, .fn_proto_one, .fn_proto => {
                            var pbuf: [1]Ast.Node.Index = undefined;
                            const fp = tree.fullFnProto(&pbuf, node) orelse return true;
                            const ext_tok = fp.extern_export_inline_token orelse return true;
                            if (tree.tokenTag(ext_tok) != .keyword_extern) return true;
                            const is_pub = fp.visib_token != null and tree.tokenTag(fp.visib_token.?) == .keyword_pub;
                            const name_tok = fp.name_token orelse {
                                const cur_decl = ctx.walker.tokDecl(ext_tok);
                                try ctx.walker.emitUnallowableHit(
                                    ctx.row_i,
                                    ext_tok,
                                    cur_decl,
                                    "unnamed extern fn declaration is forbidden (fail-closed)",
                                );
                                return true;
                            };
                            const sym_name = try ast.decodeIdent(ctx.walker.scratch, tree.tokenSlice(name_tok));
                            const cur_decl = ctx.walker.tokDecl(name_tok);
                            try ctx.walker.checkExternSymbol(ctx.row_i, ctx.spec, name_tok, cur_decl, sym_name, is_pub);
                        },
                        .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
                            const vd = tree.fullVarDecl(node) orelse return true;
                            const ext_tok = vd.extern_export_token orelse return true;
                            if (tree.tokenTag(ext_tok) != .keyword_extern) return true;
                            const is_pub = vd.visib_token != null and tree.tokenTag(vd.visib_token.?) == .keyword_pub;
                            const name_tok = vd.ast.mut_token + 1;
                            const sym_name = try ast.decodeIdent(ctx.walker.scratch, tree.tokenSlice(name_tok));
                            const cur_decl = ctx.walker.tokDecl(name_tok);
                            try ctx.walker.checkExternSymbol(ctx.row_i, ctx.spec, name_tok, cur_decl, sym_name, is_pub);
                        },
                        .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {
                            if (!std.mem.eql(u8, tree.tokenSlice(main_tok), "@extern")) return true;
                            var pbuf: [2]Ast.Node.Index = undefined;
                            const params = tree.builtinCallParams(&pbuf, node) orelse &.{};
                            const cur_decl = ctx.walker.tokDecl(main_tok);
                            if (params.len < 2) {
                                try ctx.walker.emitUnallowableHit(
                                    ctx.row_i,
                                    main_tok,
                                    cur_decl,
                                    "malformed @extern missing options argument (fail-closed)",
                                );
                                return true;
                            }
                            switch (try extractExternName(ctx.walker.scratch, tree, params[1])) {
                                .literal => |lit| {
                                    const is_pub = isPubExternBuiltin(tree, ctx.pm, node);
                                    try ctx.walker.checkExternSymbol(ctx.row_i, ctx.spec, lit.tok, cur_decl, lit.name, is_pub);
                                },
                                .non_literal => |tok| {
                                    try ctx.walker.emitUnallowableHit(
                                        ctx.row_i,
                                        tok,
                                        cur_decl,
                                        "non-literal @extern .name is forbidden (fail-closed)",
                                    );
                                },
                            }
                        },
                        else => {},
                    }
                    return true;
                }
            };

            var cctx: Ctx = .{
                .walker = self,
                .row_i = ri,
                .include_tests = row.include_tests,
                .spec = spec,
                .pm = pm,
            };
            try ast.walk(self.scratch, self.tree, &cctx, Hooks);
        }
    }

    fn evalNoInlineAsmRules(self: *Walker) !void {
        if (!self.has_no_inline_asm_rule) return;

        for (self.rows, 0..) |row, ri| {
            switch (row.rule) {
                .no_inline_asm => {},
                else => continue,
            }
            if (!pathInScope(self.rel_path, row.scope)) continue;

            const Ctx = struct {
                walker: *Walker,
                row_i: usize,
                include_tests: bool,
            };
            const Hooks = struct {
                pub fn enter(ctx: *Ctx, node: Ast.Node.Index) !bool {
                    const tree = ctx.walker.tree;
                    const main_tok = tree.nodeMainToken(node);
                    if (!ctx.include_tests and ctx.walker.tokInTest(main_tok)) return true;

                    switch (tree.nodeTag(node)) {
                        .asm_simple, .@"asm" => {
                            const cur_decl = ctx.walker.tokDecl(main_tok);
                            try ctx.walker.emitRowHitAtDecl(
                                ctx.row_i,
                                main_tok,
                                cur_decl,
                                "asm",
                                "inline asm requires a per-site allow row (FS-N6)",
                            );
                        },
                        else => {},
                    }
                    return true;
                }
            };

            var cctx: Ctx = .{
                .walker = self,
                .row_i = ri,
                .include_tests = row.include_tests,
            };
            try ast.walk(self.scratch, self.tree, &cctx, Hooks);
        }
    }

    fn evalNoMethodOnCallResultRules(self: *Walker) !void {
        if (!self.has_no_method_on_call_result_rule) return;

        for (self.rows, 0..) |row, ri| {
            const spec = switch (row.rule) {
                .no_method_on_call_result => |s| s,
                else => continue,
            };
            if (!pathInScope(self.rel_path, row.scope)) continue;
            if (self.isOwnedHere(row, "")) continue;

            const Binding = struct {
                name: []const u8,
                tracked: bool,
                depth: usize,
            };
            const Ctx = struct {
                walker: *Walker,
                row_i: usize,
                include_tests: bool,
                spec: root.NoMethodOnCallResult,
                bindings: std.ArrayListUnmanaged(Binding) = .empty,
                depth: usize = 0,

                fn isScopeNode(tag: Ast.Node.Tag) bool {
                    return switch (tag) {
                        .block,
                        .block_semicolon,
                        .block_two,
                        .block_two_semicolon,
                        .fn_decl,
                        .test_decl,
                        .container_decl,
                        .container_decl_trailing,
                        .container_decl_two,
                        .container_decl_two_trailing,
                        .container_decl_arg,
                        .container_decl_arg_trailing,
                        => true,
                        else => false,
                    };
                }

                fn strInList(list: []const []const u8, s: []const u8) bool {
                    for (list) |item| {
                        if (std.mem.eql(u8, item, s)) return true;
                    }
                    return false;
                }

                fn isIdentTracked(self_ctx: *const @This(), name: []const u8) bool {
                    var i = self_ctx.bindings.items.len;
                    while (i > 0) {
                        i -= 1;
                        if (std.mem.eql(u8, self_ctx.bindings.items[i].name, name)) {
                            return self_ctx.bindings.items[i].tracked;
                        }
                    }
                    return false;
                }

                fn unwrapExpr(tree: *const Ast, start: Ast.Node.Index) Ast.Node.Index {
                    var cur = start;
                    while (true) {
                        switch (tree.nodeTag(cur)) {
                            .grouped_expression => cur = tree.nodeData(cur).node_and_token[0],
                            .unwrap_optional => cur = tree.nodeData(cur).node_and_token[0],
                            .@"try", .address_of => cur = tree.nodeData(cur).node,
                            .@"catch" => cur = tree.nodeData(cur).node_and_node[0],
                            else => return cur,
                        }
                    }
                }

                fn isTrackedReceiver(self_ctx: *const @This(), expr: Ast.Node.Index) !bool {
                    const tree = self_ctx.walker.tree;
                    const scratch = self_ctx.walker.scratch;
                    const n = unwrapExpr(tree, expr);
                    switch (tree.nodeTag(n)) {
                        .identifier => {
                            const nm = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(n)));
                            return self_ctx.isIdentTracked(nm);
                        },
                        .call, .call_comma, .call_one, .call_one_comma => {
                            var buf: [1]Ast.Node.Index = undefined;
                            const call_full = tree.fullCall(&buf, n) orelse return false;
                            if (call_full.ast.params.len != 0) return false;
                            const callee = unwrapExpr(tree, call_full.ast.fn_expr);
                            const callee_name: []const u8 = switch (tree.nodeTag(callee)) {
                                .field_access => try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeData(callee).node_and_token[1])),
                                .identifier => try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(callee))),
                                else => return false,
                            };
                            return strInList(self_ctx.spec.factory_callees, callee_name);
                        },
                        else => return false,
                    }
                }
            };
            const Hooks = struct {
                pub fn enter(ctx: *Ctx, node: Ast.Node.Index) !bool {
                    const tree = ctx.walker.tree;
                    const scratch = ctx.walker.scratch;
                    const main_tok = tree.nodeMainToken(node);
                    const tag = tree.nodeTag(node);
                    if (Ctx.isScopeNode(tag)) {
                        ctx.depth += 1;
                        if (tag == .fn_decl) {
                            var pbuf: [1]Ast.Node.Index = undefined;
                            if (tree.fullFnProto(&pbuf, tree.nodeData(node).node_and_node[0])) |proto| {
                                var pit = proto.iterate(tree);
                                while (pit.next()) |param| {
                                    if (param.name_token) |nt| {
                                        const nm = try ast.decodeIdent(scratch, tree.tokenSlice(nt));
                                        try ctx.bindings.append(scratch, .{ .name = nm, .tracked = false, .depth = ctx.depth });
                                    }
                                }
                            }
                        }
                    }

                    if (!ctx.include_tests and ctx.walker.tokInTest(main_tok)) return true;

                    switch (tag) {
                        .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
                            if (tree.fullVarDecl(node)) |vd| {
                                const name_tok = vd.ast.mut_token + 1;
                                const nm = try ast.decodeIdent(scratch, tree.tokenSlice(name_tok));
                                const tracked = if (vd.ast.init_node.unwrap()) |init_n|
                                    try ctx.isTrackedReceiver(init_n)
                                else
                                    false;
                                try ctx.bindings.append(scratch, .{ .name = nm, .tracked = tracked, .depth = ctx.depth });
                            }
                        },
                        .field_access => {
                            const pair = tree.nodeData(node).node_and_token;
                            const rhs_tok = pair[1];
                            const rhs_name = try ast.decodeIdent(scratch, tree.tokenSlice(rhs_tok));
                            if (Ctx.strInList(ctx.spec.forbidden_methods, rhs_name)) {
                                if (try ctx.isTrackedReceiver(pair[0])) {
                                    const cur_decl = ctx.walker.tokDecl(rhs_tok);
                                    const msg = try std.fmt.allocPrint(
                                        ctx.walker.allocator,
                                        "forbidden positional stdio method '.{s}' on stdout/stderr; use writerStreaming or writeStreamingAll",
                                        .{rhs_name},
                                    );
                                    defer ctx.walker.allocator.free(msg);
                                    try ctx.walker.emitRowHitAtDecl(ctx.row_i, rhs_tok, cur_decl, rhs_name, msg);
                                }
                            }
                        },
                        .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {
                            if (std.mem.eql(u8, tree.tokenSlice(main_tok), "@field")) {
                                var pbuf: [2]Ast.Node.Index = undefined;
                                const params = tree.builtinCallParams(&pbuf, node) orelse return true;
                                if (params.len == 2 and tree.nodeTag(params[1]) == .string_literal) {
                                    const raw = tree.tokenSlice(tree.nodeMainToken(params[1]));
                                    const decoded = std.zig.string_literal.parseAlloc(scratch, raw) catch return true;
                                    if (Ctx.strInList(ctx.spec.forbidden_methods, decoded) and try ctx.isTrackedReceiver(params[0])) {
                                        const cur_decl = ctx.walker.tokDecl(main_tok);
                                        const msg = try std.fmt.allocPrint(
                                            ctx.walker.allocator,
                                            "forbidden positional stdio method '@field(..., \"{s}\")' on stdout/stderr; use writerStreaming or writeStreamingAll",
                                            .{decoded},
                                        );
                                        defer ctx.walker.allocator.free(msg);
                                        try ctx.walker.emitRowHitAtDecl(ctx.row_i, main_tok, cur_decl, decoded, msg);
                                    }
                                }
                            }
                        },
                        else => {},
                    }
                    return true;
                }

                pub fn exit(ctx: *Ctx, node: Ast.Node.Index) !void {
                    if (Ctx.isScopeNode(ctx.walker.tree.nodeTag(node))) {
                        while (ctx.bindings.items.len > 0 and ctx.bindings.items[ctx.bindings.items.len - 1].depth == ctx.depth) {
                            _ = ctx.bindings.pop();
                        }
                        ctx.depth -= 1;
                    }
                }
            };

            var cctx: Ctx = .{
                .walker = self,
                .row_i = ri,
                .include_tests = row.include_tests,
                .spec = spec,
            };
            defer cctx.bindings.deinit(self.scratch);
            try ast.walk(self.scratch, self.tree, &cctx, Hooks);
        }
    }

    fn evalNoErrorDroppingHandlersRules(self: *Walker, pm: *const ast.ParentMap) !void {
        if (!self.has_no_error_dropping_handlers_rule) return;

        const err_info = try collectFileErrorInfo(self.scratch, self.tree);

        for (self.rows, 0..) |row, ri| {
            const spec = switch (row.rule) {
                .no_error_dropping_handlers => |s| s,
                else => continue,
            };
            if (!pathInScope(self.rel_path, row.scope)) continue;

            const Ctx = struct {
                walker: *Walker,
                pm: *const ast.ParentMap,
                row_i: usize,
                include_tests: bool,
                spec: root.NoErrorDroppingHandlers,
                err_info: *const FileErrorInfo,
            };
            const Hooks = struct {
                pub fn enter(ctx: *Ctx, node: Ast.Node.Index) !bool {
                    const tree = ctx.walker.tree;
                    const main_tok = tree.nodeMainToken(node);
                    if (!ctx.include_tests and ctx.walker.tokInTest(main_tok)) return true;

                    switch (tree.nodeTag(node)) {
                        .@"catch" => {
                            if (try isExemptCleanupCatch(ctx.walker.scratch, tree, node, ctx.spec.cleanup_callees)) {
                                return true;
                            }
                            const pair = tree.nodeData(node).node_and_node;
                            const rhs = pair[1];
                            const err_ident = try extractCatchErrorIdent(ctx.walker.scratch, tree, main_tok);
                            const in_ret = isDirectReturnOperand(tree, ctx.pm, node);
                            var hc: HandlerChecker = .{
                                .walker = ctx.walker,
                                .row_i = ctx.row_i,
                                .err_ident = err_ident,
                                .err_info = ctx.err_info,
                            };
                            const outcome = try hc.checkOutcome(rhs, in_ret, null, false, 0, "catch");
                            if (outcome == .completes_dropping) {
                                const cur_decl = ctx.walker.tokDecl(main_tok);
                                try ctx.walker.emitRowHitAtDecl(
                                    ctx.row_i,
                                    main_tok,
                                    cur_decl,
                                    "catch",
                                    "catch: error-dropping catch handler completes without returning an error",
                                );
                            }
                        },
                        .if_simple, .@"if" => {
                            const fi = tree.fullIf(node).?;
                            if (fi.error_token) |etok| {
                                if (fi.ast.else_expr.unwrap()) |else_node| {
                                    const err_ident = try extractCaptureIdent(ctx.walker.scratch, tree, etok);
                                    const in_ret = isDirectReturnOperand(tree, ctx.pm, node);
                                    const else_tok = fi.else_token;
                                    var hc: HandlerChecker = .{
                                        .walker = ctx.walker,
                                        .row_i = ctx.row_i,
                                        .err_ident = err_ident,
                                        .err_info = ctx.err_info,
                                    };
                                    const outcome = try hc.checkOutcome(else_node, in_ret, null, false, 0, "else_err");
                                    if (outcome == .completes_dropping) {
                                        const cur_decl = ctx.walker.tokDecl(else_tok);
                                        try ctx.walker.emitRowHitAtDecl(
                                            ctx.row_i,
                                            else_tok,
                                            cur_decl,
                                            "else_err",
                                            "else_err: error-union if else |err| branch completes without returning an error",
                                        );
                                    }
                                }
                            }
                        },
                        .while_simple, .while_cont, .@"while" => {
                            const w = tree.fullWhile(node).?;
                            if (w.error_token) |etok| {
                                if (w.ast.else_expr.unwrap()) |else_node| {
                                    const err_ident = try extractCaptureIdent(ctx.walker.scratch, tree, etok);
                                    const in_ret = isDirectReturnOperand(tree, ctx.pm, node);
                                    const else_tok = w.else_token;
                                    var hc: HandlerChecker = .{
                                        .walker = ctx.walker,
                                        .row_i = ctx.row_i,
                                        .err_ident = err_ident,
                                        .err_info = ctx.err_info,
                                    };
                                    const outcome = try hc.checkOutcome(else_node, in_ret, null, false, 0, "else_err");
                                    if (outcome == .completes_dropping) {
                                        const cur_decl = ctx.walker.tokDecl(else_tok);
                                        try ctx.walker.emitRowHitAtDecl(
                                            ctx.row_i,
                                            else_tok,
                                            cur_decl,
                                            "else_err",
                                            "else_err: error-union while else |err| branch completes without returning an error",
                                        );
                                    }
                                }
                            }
                        },
                        else => {},
                    }
                    return true;
                }
            };

            var cctx: Ctx = .{
                .walker = self,
                .pm = pm,
                .row_i = ri,
                .include_tests = row.include_tests,
                .spec = spec,
                .err_info = &err_info,
            };
            try ast.walk(self.scratch, self.tree, &cctx, Hooks);
        }
    }

    fn evalLiteralArgRules(self: *Walker, pm: *const ast.ParentMap) !void {
        if (!self.has_literal_arg_rule) return;

        for (self.rows, 0..) |row, ri| {
            const spec = switch (row.rule) {
                .literal_arg => |s| s,
                else => continue,
            };
            if (!pathInScope(self.rel_path, row.scope)) continue;

            const mod_aliases = try analyzeImportAliases(
                self.scratch,
                self.tree,
                pm,
                self.tok_in_test,
                row.include_tests,
                spec.import_module,
                false,
            );

            // 1. Fail closed on escaped `@import(spec.import_module)` (pub re-export, var, passed/returned).
            for (mod_aliases.escaped_imports) |esc| {
                const cur_decl = self.tokDecl(esc.tok);
                try self.emitRowHitAtDecl(ri, esc.tok, cur_decl, null, esc.reason);
            }

            // 2. Fail closed on shadowed `@import(spec.import_module)` aliases.
            for (mod_aliases.shadowed_sites) |sh| {
                const cur_decl = self.tokDecl(sh.tok);
                const msg = try std.fmt.allocPrint(
                    self.allocator,
                    "import alias '{s}' for '{s}' is shadowed (fail-closed)",
                    .{ sh.name, spec.import_module },
                );
                defer self.allocator.free(msg);
                try self.emitRowHitAtDecl(ri, sh.tok, cur_decl, null, msg);
            }

            if (mod_aliases.alias_names.len == 0 and mod_aliases.direct_import_nodes.len == 0) continue;

            // 3. Walk AST in source order: check every use of tracked aliases and direct `@import` nodes.
            const Ctx = struct {
                walker: *Walker,
                pm: *const ast.ParentMap,
                row_i: usize,
                include_tests: bool,
                spec: root.LiteralArg,
                mod_aliases: *const ImportAliases,
            };
            const Hooks = struct {
                pub fn enter(ctx: *Ctx, node: Ast.Node.Index) !bool {
                    const tree = ctx.walker.tree;
                    const main_tok = tree.nodeMainToken(node);
                    if (!ctx.include_tests and ctx.walker.tokInTest(main_tok)) return true;

                    var is_tracked_ref = false;
                    var is_direct_import = false;
                    switch (tree.nodeTag(node)) {
                        .identifier => {
                            const nm = try ast.decodeIdent(ctx.walker.scratch, tree.tokenSlice(main_tok));
                            if (ctx.mod_aliases.isTrustedAlias(nm)) {
                                is_tracked_ref = true;
                            }
                        },
                        .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {
                            if (nodeInSlice(ctx.mod_aliases.direct_import_nodes, node)) {
                                is_tracked_ref = true;
                                is_direct_import = true;
                            }
                        },
                        else => {},
                    }
                    if (!is_tracked_ref) return true;

                    const parent_step = parentStripping(tree, ctx.pm, node, is_direct_import) orelse {
                        const cur_decl = ctx.walker.tokDecl(main_tok);
                        const msg = try std.fmt.allocPrint(
                            ctx.walker.allocator,
                            "import alias for '{s}' cannot escape direct member access",
                            .{ctx.spec.import_module},
                        );
                        defer ctx.walker.allocator.free(msg);
                        try ctx.walker.emitRowHitAtDecl(ctx.row_i, main_tok, cur_decl, null, msg);
                        return true;
                    };

                    if (tree.nodeTag(parent_step.parent) != .field_access or
                        tree.nodeData(parent_step.parent).node_and_token[0] != parent_step.child)
                    {
                        const cur_decl = ctx.walker.tokDecl(main_tok);
                        const msg = try std.fmt.allocPrint(
                            ctx.walker.allocator,
                            "import alias for '{s}' cannot escape direct member access or be used with @field",
                            .{ctx.spec.import_module},
                        );
                        defer ctx.walker.allocator.free(msg);
                        try ctx.walker.emitRowHitAtDecl(ctx.row_i, main_tok, cur_decl, null, msg);
                        return true;
                    }

                    const fa_node = parent_step.parent;
                    const member_tok = tree.nodeData(fa_node).node_and_token[1];
                    const member_name = try ast.decodeIdent(ctx.walker.scratch, tree.tokenSlice(member_tok));
                    const is_audited_callee = listContains(ctx.spec.audited_callees, member_name);
                    const callee_spec_opt = findLiteralArgCallee(ctx.spec.callees, member_name);
                    if (!is_audited_callee and callee_spec_opt == null) return true;

                    // Checked callee MUST be the direct `fn_expr` of a call (never taken as a function value).
                    const call_step = parentStripping(tree, ctx.pm, fa_node, false) orelse {
                        const cur_decl = ctx.walker.tokDecl(member_tok);
                        const msg = try std.fmt.allocPrint(
                            ctx.walker.allocator,
                            "'{s}.{s}' cannot be taken as a function value",
                            .{ ctx.spec.import_module, member_name },
                        );
                        defer ctx.walker.allocator.free(msg);
                        try ctx.walker.emitRowHitAtDecl(ctx.row_i, member_tok, cur_decl, null, msg);
                        return true;
                    };
                    if (!isCallTag(tree.nodeTag(call_step.parent))) {
                        const cur_decl = ctx.walker.tokDecl(member_tok);
                        const msg = try std.fmt.allocPrint(
                            ctx.walker.allocator,
                            "'{s}.{s}' cannot be taken as a function value or passed to @call",
                            .{ ctx.spec.import_module, member_name },
                        );
                        defer ctx.walker.allocator.free(msg);
                        try ctx.walker.emitRowHitAtDecl(ctx.row_i, member_tok, cur_decl, null, msg);
                        return true;
                    }
                    var cbuf: [1]Ast.Node.Index = undefined;
                    const call = tree.fullCall(&cbuf, call_step.parent).?;
                    if (call.ast.fn_expr != call_step.child) {
                        const cur_decl = ctx.walker.tokDecl(member_tok);
                        const msg = try std.fmt.allocPrint(
                            ctx.walker.allocator,
                            "'{s}.{s}' cannot be passed as a function value argument",
                            .{ ctx.spec.import_module, member_name },
                        );
                        defer ctx.walker.allocator.free(msg);
                        try ctx.walker.emitRowHitAtDecl(ctx.row_i, member_tok, cur_decl, null, msg);
                        return true;
                    }

                    if (is_audited_callee) {
                        const cur_decl = ctx.walker.tokDecl(member_tok);
                        const msg = try std.fmt.allocPrint(
                            ctx.walker.allocator,
                            "audited link-following call '{s}.{s}' requires allowlist entry",
                            .{ ctx.spec.import_module, member_name },
                        );
                        defer ctx.walker.allocator.free(msg);
                        try ctx.walker.emitRowHitAtDecl(ctx.row_i, member_tok, cur_decl, member_name, msg);
                        return true;
                    }

                    const callee_spec = callee_spec_opt.?;

                    // Validate the required struct-literal argument at `callee_spec.arg_index`.
                    if (callee_spec.arg_index >= call.ast.params.len) {
                        const cur_decl = ctx.walker.tokDecl(member_tok);
                        const msg = try std.fmt.allocPrint(
                            ctx.walker.allocator,
                            "call to '{s}.{s}' missing required literal argument at index {d}",
                            .{ ctx.spec.import_module, member_name, callee_spec.arg_index },
                        );
                        defer ctx.walker.allocator.free(msg);
                        try ctx.walker.emitRowHitAtDecl(ctx.row_i, member_tok, cur_decl, null, msg);
                        return true;
                    }

                    const arg_node = ast.unwrapParens(tree, call.ast.params[callee_spec.arg_index]);
                    const arg_tok = tree.nodeMainToken(arg_node);
                    const cur_decl = ctx.walker.tokDecl(arg_tok);

                    var sbuf: [2]Ast.Node.Index = undefined;
                    const si = tree.fullStructInit(&sbuf, arg_node) orelse {
                        const msg = try std.fmt.allocPrint(
                            ctx.walker.allocator,
                            "argument {d} of '{s}.{s}' must be a literal struct initializer",
                            .{ callee_spec.arg_index, ctx.spec.import_module, member_name },
                        );
                        defer ctx.walker.allocator.free(msg);
                        try ctx.walker.emitRowHitAtDecl(ctx.row_i, arg_tok, cur_decl, null, msg);
                        return true;
                    };

                    if (si.ast.type_expr.unwrap()) |type_expr| {
                        if (ctx.spec.struct_type_name) |want_type| {
                            if (!try isAllowedPolicyTypeExpr(
                                ctx.walker.scratch,
                                tree,
                                type_expr,
                                ctx.mod_aliases,
                                ctx.spec.import_module,
                                want_type,
                            )) {
                                const msg = try std.fmt.allocPrint(
                                    ctx.walker.allocator,
                                    "struct literal type for '{s}.{s}' must be anonymous or '{s}'",
                                    .{ ctx.spec.import_module, member_name, want_type },
                                );
                                defer ctx.walker.allocator.free(msg);
                                try ctx.walker.emitRowHitAtDecl(ctx.row_i, arg_tok, cur_decl, null, msg);
                                return true;
                            }
                        }
                    }

                    var tag_field_count: usize = 0;
                    var tag_val_node: Ast.Node.Index = undefined;
                    for (si.ast.fields) |val_node| {
                        const val_first = tree.firstToken(val_node);
                        if (val_first < 3) continue;
                        if (tree.tokenTag(val_first - 1) != .equal) continue;
                        if (tree.tokenTag(val_first - 2) != .identifier) continue;
                        if (tree.tokenTag(val_first - 3) != .period) continue;
                        const fname = try ast.decodeIdent(ctx.walker.scratch, tree.tokenSlice(val_first - 2));
                        if (std.mem.eql(u8, fname, ctx.spec.tag_field)) {
                            tag_field_count += 1;
                            tag_val_node = val_node;
                        }
                    }

                    if (tag_field_count == 0) {
                        const msg = try std.fmt.allocPrint(
                            ctx.walker.allocator,
                            "struct literal for '{s}.{s}' missing required '.{s}' field",
                            .{ ctx.spec.import_module, member_name, ctx.spec.tag_field },
                        );
                        defer ctx.walker.allocator.free(msg);
                        try ctx.walker.emitRowHitAtDecl(ctx.row_i, arg_tok, cur_decl, null, msg);
                        return true;
                    }
                    if (tag_field_count > 1) {
                        const msg = try std.fmt.allocPrint(
                            ctx.walker.allocator,
                            "struct literal for '{s}.{s}' specifies duplicate '.{s}' field",
                            .{ ctx.spec.import_module, member_name, ctx.spec.tag_field },
                        );
                        defer ctx.walker.allocator.free(msg);
                        try ctx.walker.emitRowHitAtDecl(ctx.row_i, arg_tok, cur_decl, null, msg);
                        return true;
                    }

                    const tv = ast.unwrapParens(tree, tag_val_node);
                    if (tree.nodeTag(tv) != .enum_literal) {
                        const tv_tok = tree.nodeMainToken(tv);
                        const msg = try std.fmt.allocPrint(
                            ctx.walker.allocator,
                            "'.{s}' in '{s}.{s}' policy must be a literal enum tag",
                            .{ ctx.spec.tag_field, ctx.spec.import_module, member_name },
                        );
                        defer ctx.walker.allocator.free(msg);
                        try ctx.walker.emitRowHitAtDecl(ctx.row_i, tv_tok, cur_decl, null, msg);
                        return true;
                    }

                    const tag_tok = tree.nodeMainToken(tv);
                    const tag_name = try ast.decodeIdent(ctx.walker.scratch, tree.tokenSlice(tag_tok));
                    if (listContains(ctx.spec.audited_tags, tag_name)) {
                        const msg = try std.fmt.allocPrint(
                            ctx.walker.allocator,
                            "audited '{s}.{s}' source '.{s}' requires allowlist entry",
                            .{ ctx.spec.import_module, member_name, tag_name },
                        );
                        defer ctx.walker.allocator.free(msg);
                        try ctx.walker.emitRowHitAtDecl(ctx.row_i, tag_tok, cur_decl, tag_name, msg);
                    } else if (ctx.spec.allowed_tags.len > 0 and !listContains(ctx.spec.allowed_tags, tag_name)) {
                        const msg = try std.fmt.allocPrint(
                            ctx.walker.allocator,
                            "unrecognized '{s}.{s}' source '.{s}'",
                            .{ ctx.spec.import_module, member_name, tag_name },
                        );
                        defer ctx.walker.allocator.free(msg);
                        try ctx.walker.emitRowHitAtDecl(ctx.row_i, tag_tok, cur_decl, null, msg);
                    }
                    return true;
                }
            };

            var cctx: Ctx = .{
                .walker = self,
                .pm = pm,
                .row_i = ri,
                .include_tests = row.include_tests,
                .spec = spec,
                .mod_aliases = &mod_aliases,
            };
            try ast.walk(self.scratch, self.tree, &cctx, Hooks);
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

            // Fixed-point same-file alias closure starting from `spec.param_type`.
            var known_names: std.ArrayListUnmanaged([]const u8) = .empty;
            defer known_names.deinit(self.scratch);
            try known_names.append(self.scratch, spec.param_type);

            var changed = true;
            while (changed) {
                changed = false;
                for (self.type_aliases.items) |ta| {
                    if (listContains(known_names.items, ta.name)) continue;
                    if (try subtreeMentionsAnyName(self.scratch, self.tree, ta.rhs, known_names.items)) {
                        try known_names.append(self.scratch, ta.name);
                        changed = true;
                    }
                }
            }

            const outcomes = try self.scratch.alloc(FnOutcome, self.pub_fns.items.len);
            defer self.scratch.free(outcomes);
            @memset(outcomes, .not_selected);

            // Phase 1: parameter classification (fail-closed) and body form check.
            for (self.pub_fns.items, 0..) |pfn, fi| {
                if (!row.include_tests and pfn.in_test) continue;

                var pbuf: [1]Ast.Node.Index = undefined;
                const fp = self.tree.fullFnProto(&pbuf, pfn.proto_node).?;
                var it = fp.iterate(self.tree);
                var has_canonical = false;
                var enc_param_name: ?[]const u8 = null;
                var param_fail_msg: ?[]const u8 = null;

                while (it.next()) |param| {
                    if (param.anytype_ellipsis3) |at_tok| {
                        if (self.tree.tokenTag(at_tok) == .keyword_anytype) {
                            param_fail_msg = "pub fn parameter uses 'anytype' (fail-closed for fn_requires)";
                            break;
                        }
                    }
                    if (param.type_expr) |texpr| {
                        if (try isCanonicalMutPtrTo(self.scratch, self.tree, texpr, spec.param_type)) {
                            has_canonical = true;
                            if (param.name_token) |pname_tok| {
                                enc_param_name = try ast.decodeIdent(self.scratch, self.tree.tokenSlice(pname_tok));
                            }
                        } else if (try subtreeMentionsAnyName(self.scratch, self.tree, texpr, known_names.items)) {
                            param_fail_msg = try std.fmt.allocPrint(
                                self.scratch,
                                "pub fn parameter uses non-canonical or aliased form of '*{s}'",
                                .{spec.param_type},
                            );
                            break;
                        }
                    }
                }

                if (param_fail_msg) |msg| {
                    outcomes[fi] = .{ .fail = msg };
                    continue;
                }
                if (!has_canonical) continue;

                const body_node = pfn.body_node orelse {
                    outcomes[fi] = .{ .fail = "bodyless pub fn cannot run required validation call" };
                    continue;
                };
                outcomes[fi] = try classifyFnRequiresBody(
                    self.scratch,
                    self.tree,
                    body_node,
                    enc_param_name,
                    spec,
                );
            }

            // Phase 2: resolve same-file forwards transitively with cycle detection and emit findings.
            for (self.pub_fns.items, 0..) |pfn, fi| {
                const final_fail: ?[]const u8 = switch (outcomes[fi]) {
                    .not_selected, .valid_direct => null,
                    .fail => |msg| msg,
                    .forward_only, .valid_with_guard => |target_name| blk: {
                        const visited = try self.scratch.alloc(bool, self.pub_fns.items.len);
                        defer self.scratch.free(visited);
                        @memset(visited, false);
                        visited[fi] = true;

                        var cur_target: []const u8 = target_name;
                        while (true) {
                            const target_idx = findFileScopePubFn(self.pub_fns.items, cur_target) orelse {
                                break :blk try std.fmt.allocPrint(
                                    self.scratch,
                                    "forward target '{s}' is not a file-scope checked pub fn",
                                    .{cur_target},
                                );
                            };
                            if (visited[target_idx]) {
                                break :blk try std.fmt.allocPrint(
                                    self.scratch,
                                    "cyclic forward chain involving '{s}'",
                                    .{cur_target},
                                );
                            }
                            visited[target_idx] = true;
                            switch (outcomes[target_idx]) {
                                .valid_direct => break :blk null,
                                .not_selected => break :blk try std.fmt.allocPrint(
                                    self.scratch,
                                    "forward target '{s}' is not selected by fn_requires",
                                    .{cur_target},
                                ),
                                .fail => break :blk try std.fmt.allocPrint(
                                    self.scratch,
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

                if (final_fail) |msg| {
                    try self.emitRowHitAtDecl(ri, pfn.name_tok, pfn.decl_path, pfn.fn_name, msg);
                }
            }
        }
    }

    fn evalUntrustedGitRules(self: *Walker) !void {
        if (!self.has_untrusted_git_rule) return;

        var pm = try ast.buildParents(self.scratch, self.tree);
        defer pm.deinit(self.scratch);

        var stack: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
        defer stack.deinit(self.scratch);
        var child_buf: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
        defer child_buf.deinit(self.scratch);

        try stack.append(self.scratch, .root);
        while (stack.pop()) |n| {
            switch (self.tree.nodeTag(n)) {
                .enum_literal => {
                    const tok = self.tree.nodeMainToken(n);
                    const lit_name = try ast.decodeIdent(self.scratch, self.tree.tokenSlice(tok));
                    const tok_idx: usize = @intCast(tok);
                    const in_test = if (tok_idx < self.tok_in_test.len) self.tok_in_test[tok_idx] else false;
                    const cur_decl = if (tok_idx < self.tok_decl_id.len)
                        self.decl_names.items[self.tok_decl_id[tok_idx]]
                    else
                        "";

                    for (self.rows, 0..) |row, ri| {
                        const spec = switch (row.rule) {
                            .untrusted_git_subcommands => |s| s,
                            else => continue,
                        };
                        if (!self.rowActiveHere(ri, in_test)) continue;
                        if (!listContains(spec.tool_rows, lit_name)) continue;
                        if (siteListMatches(self.rel_path, cur_decl, spec.excluded_sites)) continue;

                        if (try checkUntrustedGitEnumLiteral(self.scratch, self.tree, &pm, n, self.rel_path, cur_decl, spec)) |fail_msg| {
                            try self.emitRowHitAtDecl(ri, tok, cur_decl, lit_name, fail_msg);
                        }
                    }
                },
                .field_access => {
                    const ftok = self.tree.nodeData(n).node_and_token[1];
                    const field_name = try ast.decodeIdent(self.scratch, self.tree.tokenSlice(ftok));
                    const tok_idx: usize = @intCast(ftok);
                    const in_test = if (tok_idx < self.tok_in_test.len) self.tok_in_test[tok_idx] else false;
                    const cur_decl = if (tok_idx < self.tok_decl_id.len)
                        self.decl_names.items[self.tok_decl_id[tok_idx]]
                    else
                        "";

                    for (self.rows, 0..) |row, ri| {
                        const spec = switch (row.rule) {
                            .untrusted_git_subcommands => |s| s,
                            else => continue,
                        };
                        if (!self.rowActiveHere(ri, in_test)) continue;
                        if (!listContains(spec.tool_rows, field_name)) continue;
                        if (siteListMatches(self.rel_path, cur_decl, spec.excluded_sites)) continue;

                        try self.emitRowHitAtDecl(
                            ri,
                            ftok,
                            cur_decl,
                            field_name,
                            "untrusted git tool row must use a direct enum literal (field access spelling is forbidden)",
                        );
                    }
                },
                .identifier => {
                    const tok = self.tree.nodeMainToken(n);
                    const ident_name = try ast.decodeIdent(self.scratch, self.tree.tokenSlice(tok));
                    const tok_idx: usize = @intCast(tok);
                    const in_test = if (tok_idx < self.tok_in_test.len) self.tok_in_test[tok_idx] else false;
                    const cur_decl = if (tok_idx < self.tok_decl_id.len)
                        self.decl_names.items[self.tok_decl_id[tok_idx]]
                    else
                        "";

                    for (self.rows, 0..) |row, ri| {
                        const spec = switch (row.rule) {
                            .untrusted_git_subcommands => |s| s,
                            else => continue,
                        };
                        if (!self.rowActiveHere(ri, in_test)) continue;
                        if (!listContains(spec.tool_rows, ident_name)) continue;
                        if (siteListMatches(self.rel_path, cur_decl, spec.excluded_sites)) continue;

                        try self.emitRowHitAtDecl(
                            ri,
                            tok,
                            cur_decl,
                            ident_name,
                            "untrusted git tool row must use a direct enum literal (bare identifier spelling is forbidden)",
                        );
                    }
                },
                .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {
                    const btok = self.tree.nodeMainToken(n);
                    const bname = self.tree.tokenSlice(btok);
                    if (std.mem.eql(u8, bname, "@field")) {
                        var pbuf: [2]Ast.Node.Index = undefined;
                        const params = self.tree.builtinCallParams(&pbuf, n) orelse &.{};
                        if (params.len >= 2) {
                            const inner = ast.unwrapNameExpr(self.tree, params[1]);
                            if (try ast.decodeStringNode(self.scratch, self.tree, inner)) |field_name| {
                                const tok_idx: usize = @intCast(btok);
                                const in_test = if (tok_idx < self.tok_in_test.len) self.tok_in_test[tok_idx] else false;
                                const cur_decl = if (tok_idx < self.tok_decl_id.len)
                                    self.decl_names.items[self.tok_decl_id[tok_idx]]
                                else
                                    "";

                                for (self.rows, 0..) |row, ri| {
                                    const spec = switch (row.rule) {
                                        .untrusted_git_subcommands => |s| s,
                                        else => continue,
                                    };
                                    if (!self.rowActiveHere(ri, in_test)) continue;
                                    if (!listContains(spec.tool_rows, field_name)) continue;
                                    if (siteListMatches(self.rel_path, cur_decl, spec.excluded_sites)) continue;

                                    try self.emitRowHitAtDecl(
                                        ri,
                                        btok,
                                        cur_decl,
                                        field_name,
                                        "untrusted git tool row must use a direct enum literal (@field spelling is forbidden)",
                                    );
                                }
                            }
                        }
                    }
                },
                else => {},
            }

            const kids = try ast.children(self.tree, n, &child_buf, self.scratch);
            var ci: usize = kids.len;
            while (ci > 0) {
                ci -= 1;
                try stack.append(self.scratch, kids[ci]);
            }
        }
    }
};

fn siteListMatches(rel_path: []const u8, cur_decl: []const u8, sites: []const root.Site) bool {
    for (sites) |site| {
        if (siteMatches(rel_path, cur_decl, site)) return true;
    }
    return false;
}

const ParentStep = struct {
    child: Ast.Node.Index,
    parent: Ast.Node.Index,
};

fn parentStripping(
    tree: *const Ast,
    pm: *const ast.ParentMap,
    node: Ast.Node.Index,
    strip_comptime: bool,
) ?ParentStep {
    var child = node;
    var parent = pm.parents[@backingInt(child)].unwrap() orelse return null;
    while (true) {
        const ptag = tree.nodeTag(parent);
        const strip = ptag == .grouped_expression or
            (strip_comptime and (ptag == .@"comptime" or ptag == .@"nosuspend"));
        if (!strip) break;
        child = parent;
        parent = pm.parents[@backingInt(child)].unwrap() orelse return null;
    }
    return .{ .child = child, .parent = parent };
}

fn isVarDeclTag(tag: Ast.Node.Tag) bool {
    return switch (tag) {
        .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => true,
        else => false,
    };
}

fn isCallTag(tag: Ast.Node.Tag) bool {
    return switch (tag) {
        .call, .call_comma, .call_one, .call_one_comma => true,
        else => false,
    };
}

fn isBuiltinCallTag(tag: Ast.Node.Tag) bool {
    return switch (tag) {
        .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => true,
        else => false,
    };
}

fn nodeInSlice(slice: []const Ast.Node.Index, target: Ast.Node.Index) bool {
    for (slice) |n| {
        if (n == target) return true;
    }
    return false;
}

const GitArgsSlice = struct {
    elements: []const Ast.Node.Index,
    is_dynamic: bool,
};

fn findFieldInitValue(
    scratch: std.mem.Allocator,
    tree: *const Ast,
    opts_node: Ast.Node.Index,
    want_field: []const u8,
) !?Ast.Node.Index {
    const unwrapped = ast.unwrapParens(tree, opts_node);
    var sbuf: [2]Ast.Node.Index = undefined;
    const si = tree.fullStructInit(&sbuf, unwrapped) orelse return null;
    for (si.ast.fields) |val_node| {
        const val_first = tree.firstToken(val_node);
        if (val_first < 2) continue;
        if (tree.tokenTag(val_first - 1) != .equal) continue;
        const field_tok = val_first - 2;
        if (tree.tokenTag(field_tok) != .identifier) continue;
        const field_name = try ast.decodeIdent(scratch, tree.tokenSlice(field_tok));
        if (std.mem.eql(u8, field_name, want_field)) return val_node;
    }
    return null;
}

fn importModuleName(scratch: std.mem.Allocator, tree: *const Ast, node: Ast.Node.Index) !?[]const u8 {
    if (!isBuiltinCallTag(tree.nodeTag(node))) return null;
    if (!std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(node)), "@import")) return null;
    var pbuf: [2]Ast.Node.Index = undefined;
    const params = tree.builtinCallParams(&pbuf, node) orelse return null;
    if (params.len < 1) return null;
    const arg0 = ast.unwrapNameExpr(tree, params[0]);
    return try ast.decodeStringNode(scratch, tree, arg0);
}

const EscapeSite = struct {
    tok: Ast.TokenIndex,
    reason: []const u8,
};

const BindingSite = struct {
    name: []const u8,
    tok: Ast.TokenIndex,
};

const ImportAliases = struct {
    alias_names: []const []const u8,
    shadowed_names: []const []const u8,
    shadowed_sites: []const BindingSite,
    direct_import_nodes: []const Ast.Node.Index,
    escaped_imports: []const EscapeSite,

    fn isTrustedAlias(self: *const ImportAliases, name: []const u8) bool {
        return listContains(self.alias_names, name) and !listContains(self.shadowed_names, name);
    }
};

fn collectCaptureTokens(
    scratch: std.mem.Allocator,
    tree: *const Ast,
    start_tok: Ast.TokenIndex,
    out: *std.ArrayListUnmanaged(BindingSite),
) !void {
    var ti: usize = @intCast(start_tok);
    if (ti < tree.tokens.len and tree.tokenTag(@intCast(ti)) == .pipe) ti += 1;
    while (ti < tree.tokens.len) : (ti += 1) {
        const tok: Ast.TokenIndex = @intCast(ti);
        const tt = tree.tokenTag(tok);
        if (tt == .pipe) break;
        if (tt == .asterisk or tt == .comma) continue;
        if (tt == .identifier) {
            const decoded = try ast.decodeIdent(scratch, tree.tokenSlice(tok));
            if (!std.mem.eql(u8, decoded, "_")) {
                try out.append(scratch, .{ .name = decoded, .tok = tok });
            }
            continue;
        }
        break;
    }
}

fn analyzeImportAliases(
    scratch: std.mem.Allocator,
    tree: *const Ast,
    pm: *const ast.ParentMap,
    tok_in_test: []const bool,
    include_tests: bool,
    module_name: []const u8,
    forbid_unaliased_module_name: bool,
) !ImportAliases {
    const VarDeclRec = struct {
        node: Ast.Node.Index,
        name: []const u8,
        tok: Ast.TokenIndex,
    };

    var alias_names: std.ArrayListUnmanaged([]const u8) = .empty;
    var alias_decl_nodes: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    var escaped_decl_nodes: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    var direct_import_nodes: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    var escaped_imports: std.ArrayListUnmanaged(EscapeSite) = .empty;
    var var_decls: std.ArrayListUnmanaged(VarDeclRec) = .empty;
    var non_var_bindings: std.ArrayListUnmanaged(BindingSite) = .empty;

    const Ctx = struct {
        scratch: std.mem.Allocator,
        tree: *const Ast,
        pm: *const ast.ParentMap,
        tok_in_test: []const bool,
        include_tests: bool,
        module_name: []const u8,
        alias_names: *std.ArrayListUnmanaged([]const u8),
        alias_decl_nodes: *std.ArrayListUnmanaged(Ast.Node.Index),
        escaped_decl_nodes: *std.ArrayListUnmanaged(Ast.Node.Index),
        direct_import_nodes: *std.ArrayListUnmanaged(Ast.Node.Index),
        escaped_imports: *std.ArrayListUnmanaged(EscapeSite),
        var_decls: *std.ArrayListUnmanaged(VarDeclRec),
        non_var_bindings: *std.ArrayListUnmanaged(BindingSite),
    };
    const Hooks = struct {
        pub fn enter(ctx: *Ctx, node: Ast.Node.Index) !bool {
            const tr = ctx.tree;
            const main_tok = tr.nodeMainToken(node);
            const tok_idx: usize = @intCast(main_tok);
            if (!ctx.include_tests and tok_idx < ctx.tok_in_test.len and ctx.tok_in_test[tok_idx]) {
                return true;
            }

            switch (tr.nodeTag(node)) {
                .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
                    const vd = tr.fullVarDecl(node).?;
                    const name_tok = vd.ast.mut_token + 1;
                    const nm = try ast.decodeIdent(ctx.scratch, tr.tokenSlice(name_tok));
                    if (!std.mem.eql(u8, nm, "_")) {
                        try ctx.var_decls.append(ctx.scratch, .{ .node = node, .name = nm, .tok = name_tok });
                    }
                },
                .fn_proto_simple, .fn_proto_multi, .fn_proto_one, .fn_proto => {
                    var pbuf: [1]Ast.Node.Index = undefined;
                    const fp = tr.fullFnProto(&pbuf, node).?;
                    var it = fp.iterate(tr);
                    while (it.next()) |param| {
                        if (param.name_token) |ptok| {
                            const nm = try ast.decodeIdent(ctx.scratch, tr.tokenSlice(ptok));
                            if (!std.mem.eql(u8, nm, "_")) {
                                try ctx.non_var_bindings.append(ctx.scratch, .{ .name = nm, .tok = ptok });
                            }
                        }
                    }
                },
                .if_simple, .@"if" => {
                    const fi = tr.fullIf(node).?;
                    if (fi.payload_token) |pt| try collectCaptureTokens(ctx.scratch, tr, pt, ctx.non_var_bindings);
                    if (fi.error_token) |et| try collectCaptureTokens(ctx.scratch, tr, et, ctx.non_var_bindings);
                },
                .while_simple, .while_cont, .@"while" => {
                    const w = tr.fullWhile(node).?;
                    if (w.payload_token) |pt| try collectCaptureTokens(ctx.scratch, tr, pt, ctx.non_var_bindings);
                    if (w.error_token) |et| try collectCaptureTokens(ctx.scratch, tr, et, ctx.non_var_bindings);
                },
                .for_simple, .@"for" => {
                    const f = tr.fullFor(node).?;
                    try collectCaptureTokens(ctx.scratch, tr, f.payload_token, ctx.non_var_bindings);
                },
                .switch_case_one, .switch_case_inline_one, .switch_case, .switch_case_inline => {
                    const sc = tr.fullSwitchCase(node).?;
                    if (sc.payload_token) |pt| try collectCaptureTokens(ctx.scratch, tr, pt, ctx.non_var_bindings);
                },
                .@"catch", .@"errdefer" => {
                    const next_idx: usize = @as(usize, @intCast(main_tok)) + 1;
                    if (next_idx < tr.tokens.len and tr.tokenTag(@intCast(next_idx)) == .pipe) {
                        try collectCaptureTokens(ctx.scratch, tr, @intCast(next_idx), ctx.non_var_bindings);
                    }
                },
                .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {
                    const mod = (try importModuleName(ctx.scratch, tr, node)) orelse return true;
                    if (!std.mem.eql(u8, mod, ctx.module_name)) return true;

                    const step = parentStripping(tr, ctx.pm, node, true) orelse {
                        const msg = try std.fmt.allocPrint(ctx.scratch, "@import(\"{s}\") escapes local non-pub const binding", .{ctx.module_name});
                        try ctx.escaped_imports.append(ctx.scratch, .{ .tok = main_tok, .reason = msg });
                        return true;
                    };
                    const ptag = tr.nodeTag(step.parent);
                    if (isVarDeclTag(ptag)) {
                        const vd = tr.fullVarDecl(step.parent).?;
                        if (vd.ast.init_node.unwrap() == step.child) {
                            if (vd.visib_token != null) {
                                const msg = try std.fmt.allocPrint(ctx.scratch, "@import(\"{s}\") cannot be re-exported with 'pub'", .{ctx.module_name});
                                try ctx.escaped_imports.append(ctx.scratch, .{ .tok = main_tok, .reason = msg });
                                try ctx.escaped_decl_nodes.append(ctx.scratch, step.parent);
                            } else if (tr.tokenTag(vd.ast.mut_token) != .keyword_const) {
                                const msg = try std.fmt.allocPrint(ctx.scratch, "@import(\"{s}\") must be bound with non-pub 'const'", .{ctx.module_name});
                                try ctx.escaped_imports.append(ctx.scratch, .{ .tok = main_tok, .reason = msg });
                                try ctx.escaped_decl_nodes.append(ctx.scratch, step.parent);
                            } else {
                                const name_tok = vd.ast.mut_token + 1;
                                const nm = try ast.decodeIdent(ctx.scratch, tr.tokenSlice(name_tok));
                                try ctx.alias_decl_nodes.append(ctx.scratch, step.parent);
                                if (!listContains(ctx.alias_names.items, nm)) {
                                    try ctx.alias_names.append(ctx.scratch, nm);
                                }
                            }
                            return true;
                        }
                    } else if (ptag == .field_access and tr.nodeData(step.parent).node_and_token[0] == step.child) {
                        try ctx.direct_import_nodes.append(ctx.scratch, node);
                        return true;
                    }

                    const msg = try std.fmt.allocPrint(ctx.scratch, "@import(\"{s}\") escapes local non-pub const binding", .{ctx.module_name});
                    try ctx.escaped_imports.append(ctx.scratch, .{ .tok = main_tok, .reason = msg });
                },
                else => {},
            }
            return true;
        }
    };

    var ctx: Ctx = .{
        .scratch = scratch,
        .tree = tree,
        .pm = pm,
        .tok_in_test = tok_in_test,
        .include_tests = include_tests,
        .module_name = module_name,
        .alias_names = &alias_names,
        .alias_decl_nodes = &alias_decl_nodes,
        .escaped_decl_nodes = &escaped_decl_nodes,
        .direct_import_nodes = &direct_import_nodes,
        .escaped_imports = &escaped_imports,
        .var_decls = &var_decls,
        .non_var_bindings = &non_var_bindings,
    };
    try ast.walk(scratch, tree, &ctx, Hooks);

    var shadowed_names: std.ArrayListUnmanaged([]const u8) = .empty;
    var shadowed_sites: std.ArrayListUnmanaged(BindingSite) = .empty;

    if (alias_names.items.len > 0 or forbid_unaliased_module_name) {
        for (var_decls.items) |vd| {
            if (nodeInSlice(alias_decl_nodes.items, vd.node) or nodeInSlice(escaped_decl_nodes.items, vd.node)) continue;
            if (listContains(alias_names.items, vd.name) or
                (forbid_unaliased_module_name and std.mem.eql(u8, vd.name, module_name)))
            {
                if (!listContains(shadowed_names.items, vd.name)) {
                    try shadowed_names.append(scratch, vd.name);
                }
                try shadowed_sites.append(scratch, .{ .name = vd.name, .tok = vd.tok });
            }
        }
        for (non_var_bindings.items) |b| {
            if (listContains(alias_names.items, b.name) or
                (forbid_unaliased_module_name and std.mem.eql(u8, b.name, module_name)))
            {
                if (!listContains(shadowed_names.items, b.name)) {
                    try shadowed_names.append(scratch, b.name);
                }
                try shadowed_sites.append(scratch, b);
            }
        }
    }

    return .{
        .alias_names = alias_names.items,
        .shadowed_names = shadowed_names.items,
        .shadowed_sites = shadowed_sites.items,
        .direct_import_nodes = direct_import_nodes.items,
        .escaped_imports = escaped_imports.items,
    };
}

fn extractDynamicArrayListInitialSlice(
    scratch: std.mem.Allocator,
    tree: *const Ast,
    pm: *const ast.ParentMap,
    call_node: Ast.Node.Index,
    var_name: []const u8,
) !?[]const Ast.Node.Index {
    // Walk up to the enclosing fn_decl body.
    var cur = call_node;
    var fn_body: ?Ast.Node.Index = null;
    while (pm.parents[@backingInt(cur)].unwrap()) |p| {
        if (tree.nodeTag(p) == .fn_decl) {
            fn_body = tree.nodeData(p).node_and_node[1];
            break;
        }
        cur = p;
    }
    const body = fn_body orelse return null;
    const call_tok = tree.firstToken(call_node);

    var stack: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    defer stack.deinit(scratch);
    var child_buf: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    defer child_buf.deinit(scratch);

    var saw_empty_decl = false;
    var first_slice_tok: ?Ast.TokenIndex = null;
    var first_slice_elems: ?[]const Ast.Node.Index = null;

    try stack.append(scratch, body);
    while (stack.pop()) |n| {
        const n_first = tree.firstToken(n);
        if (n_first >= call_tok) continue;

        switch (tree.nodeTag(n)) {
            .local_var_decl, .simple_var_decl, .aligned_var_decl => {
                const vd = tree.fullVarDecl(n).?;
                const vname = try ast.decodeIdent(scratch, tree.tokenSlice(vd.ast.mut_token + 1));
                if (std.mem.eql(u8, vname, var_name)) {
                    const init_n = vd.ast.init_node.unwrap() orelse return null;
                    const unwrapped = ast.unwrapParens(tree, init_n);
                    if (tree.nodeTag(unwrapped) == .enum_literal) {
                        const ename = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(unwrapped)));
                        if (std.mem.eql(u8, ename, "empty")) saw_empty_decl = true;
                    }
                }
            },
            .assign => {
                const pair = tree.nodeData(n).node_and_node;
                const lhs = ast.unwrapParens(tree, pair[0]);
                if (tree.nodeTag(lhs) == .identifier) {
                    const lname = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(lhs)));
                    if (std.mem.eql(u8, lname, var_name)) return null;
                }
            },
            .call, .call_comma, .call_one, .call_one_comma => {
                var cbuf: [1]Ast.Node.Index = undefined;
                const c = tree.fullCall(&cbuf, n).?;
                const callee = ast.unwrapParens(tree, c.ast.fn_expr);
                if (tree.nodeTag(callee) == .field_access) {
                    const pair = tree.nodeData(callee).node_and_token;
                    const base = ast.unwrapParens(tree, pair[0]);
                    if (tree.nodeTag(base) == .identifier) {
                        const bname = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(base)));
                        if (std.mem.eql(u8, bname, var_name)) {
                            const mname = try ast.decodeIdent(scratch, tree.tokenSlice(pair[1]));
                            if (std.mem.eql(u8, mname, "deinit")) {
                                // ignore defer var.deinit(...)
                            } else if (std.mem.eql(u8, mname, "appendSlice")) {
                                if (first_slice_tok == null or n_first < first_slice_tok.?) {
                                    if (c.ast.params.len == 0) return null;
                                    const slice_arg = ast.unwrapNameSlice(tree, c.ast.params[c.ast.params.len - 1]);
                                    var abuf: [2]Ast.Node.Index = undefined;
                                    const ai = tree.fullArrayInit(&abuf, slice_arg) orelse return null;
                                    const elems_copy = try scratch.dupe(Ast.Node.Index, ai.ast.elements);
                                    first_slice_tok = n_first;
                                    first_slice_elems = elems_copy;
                                }
                            } else if (std.mem.eql(u8, mname, "append")) {
                                // Only allowed strictly after the proven leading appendSlice.
                                if (first_slice_tok == null or n_first < first_slice_tok.?) return null;
                            } else {
                                // Any mutating/clearing method fails closed.
                                return null;
                            }
                        }
                    }
                }
            },
            else => {},
        }

        const kids = try ast.children(tree, n, &child_buf, scratch);
        var ci: usize = kids.len;
        while (ci > 0) {
            ci -= 1;
            try stack.append(scratch, kids[ci]);
        }
    }

    if (!saw_empty_decl) return null;
    return first_slice_elems;
}

fn checkUntrustedGitEnumLiteral(
    scratch: std.mem.Allocator,
    tree: *const Ast,
    pm: *const ast.ParentMap,
    lit_node: Ast.Node.Index,
    rel_path: []const u8,
    cur_decl: []const u8,
    spec: root.UntrustedGitSubcommands,
) !?[]const u8 {
    // Climb past grouped_expression to find direct enclosing call.
    var arg_node = lit_node;
    while (pm.parents[@backingInt(arg_node)].unwrap()) |p| {
        if (tree.nodeTag(p) == .grouped_expression) {
            arg_node = p;
        } else break;
    }
    const call_node = pm.parents[@backingInt(arg_node)].unwrap() orelse
        return "untrusted git tool row must be passed directly to tools.run/runVoid with a literal options struct";

    var cbuf: [1]Ast.Node.Index = undefined;
    const call = tree.fullCall(&cbuf, call_node) orelse
        return "untrusted git tool row must be passed directly to tools.run/runVoid with a literal options struct";

    var arg_idx: ?usize = null;
    for (call.ast.params, 0..) |param, idx| {
        if (param == arg_node) {
            arg_idx = idx;
            break;
        }
    }
    const row_idx = arg_idx orelse
        return "untrusted git tool row must be passed directly as a call argument";
    if (row_idx + 1 >= call.ast.params.len) {
        return "untrusted git call missing options struct argument";
    }

    const opts_node = call.ast.params[row_idx + 1];
    const git_args_val = (try findFieldInitValue(scratch, tree, opts_node, "git_args")) orelse
        return "untrusted git call options must be a literal struct init with .git_args";

    const unwrapped_args = ast.unwrapNameSlice(tree, git_args_val);
    var abuf: [2]Ast.Node.Index = undefined;
    const parsed_args: GitArgsSlice = if (tree.fullArrayInit(&abuf, unwrapped_args)) |ai|
        .{ .elements = try scratch.dupe(Ast.Node.Index, ai.ast.elements), .is_dynamic = false }
    else if (tree.nodeTag(unwrapped_args) == .field_access) blk_dyn: {
        const pair = tree.nodeData(unwrapped_args).node_and_token;
        const base = ast.unwrapParens(tree, pair[0]);
        const field = try ast.decodeIdent(scratch, tree.tokenSlice(pair[1]));
        if (tree.nodeTag(base) != .identifier or !std.mem.eql(u8, field, "items")) {
            return "untrusted git .git_args must be a literal tuple/array or proven ArrayList.items";
        }
        const vname = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(base)));
        const elems = (try extractDynamicArrayListInitialSlice(scratch, tree, pm, call_node, vname)) orelse
            return "cannot statically prove untrusted git subcommand from dynamic .git_args";
        break :blk_dyn .{ .elements = elems, .is_dynamic = true };
    } else {
        return "untrusted git .git_args must be a literal tuple/array or proven ArrayList.items";
    };

    var subcmd_opt: ?[]const u8 = null;
    for (parsed_args.elements) |elem| {
        const inner = ast.unwrapNameExpr(tree, elem);
        const s = (try ast.decodeStringNode(scratch, tree, inner)) orelse
            return "untrusted git subcommand must be a string literal";
        if (listContains(spec.allowed_leading_flags, s)) continue;
        subcmd_opt = s;
        break;
    }
    const subcmd = subcmd_opt orelse return "empty untrusted git .git_args";

    if (listContains(spec.verify_subcommands, subcmd)) {
        if (!siteListMatches(rel_path, cur_decl, spec.verify_owners)) {
            return try std.fmt.allocPrint(scratch, "untrusted git subcommand '{s}' is only allowed in verifyCheckout", .{subcmd});
        }
        return null;
    }
    if (listContains(spec.listing_subcommands, subcmd)) {
        if (!siteListMatches(rel_path, cur_decl, spec.listing_owners)) {
            return try std.fmt.allocPrint(scratch, "untrusted git subcommand '{s}' is only allowed in GitListingCache", .{subcmd});
        }
        return null;
    }
    if (std.mem.eql(u8, subcmd, "clone")) {
        if (!siteListMatches(rel_path, cur_decl, spec.clone_owners)) {
            return "untrusted git 'clone' is only allowed in fetchCheckout";
        }
        if (parsed_args.is_dynamic or parsed_args.elements.len < 2) {
            return "untrusted git 'clone' must use a literal .git_args targeting staging";
        }
        const dst = ast.unwrapParens(tree, parsed_args.elements[parsed_args.elements.len - 1]);
        if (tree.nodeTag(dst) != .identifier) {
            return try std.fmt.allocPrint(scratch, "untrusted git 'clone' must target staging identifier '{s}'", .{spec.clone_target_ident});
        }
        const dst_name = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(dst)));
        if (!std.mem.eql(u8, dst_name, spec.clone_target_ident)) {
            return try std.fmt.allocPrint(scratch, "untrusted git 'clone' must target staging identifier '{s}', not '{s}'", .{ spec.clone_target_ident, dst_name });
        }
        return null;
    }
    if (listContains(spec.allowed_subcommands, subcmd)) {
        return null;
    }
    return try std.fmt.allocPrint(scratch, "untrusted git subcommand '{s}' is not in the allowlist", .{subcmd});
}

fn isTrustedImportReceiver(
    scratch: std.mem.Allocator,
    tree: *const Ast,
    recv_node: Ast.Node.Index,
    mod_aliases: *const ImportAliases,
    module_name: []const u8,
) !bool {
    const u = ast.unwrapParens(tree, recv_node);
    switch (tree.nodeTag(u)) {
        .identifier => {
            const nm = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(u)));
            return mod_aliases.isTrustedAlias(nm);
        },
        .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {
            const mod = (try importModuleName(scratch, tree, u)) orelse return false;
            return std.mem.eql(u8, mod, module_name);
        },
        else => return false,
    }
}

fn isContainerNodeTag(tag: Ast.Node.Tag) bool {
    return switch (tag) {
        .root,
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

fn isForbiddenTypeOfPosition(tree: *const Ast, pm: *const ast.ParentMap, node: Ast.Node.Index) bool {
    const step = parentStripping(tree, pm, node, true) orelse return false;
    const p = step.parent;
    const c = step.child;
    switch (tree.nodeTag(p)) {
        .field_access => return tree.nodeData(p).node_and_token[0] == c,
        .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {
            if (!std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(p)), "@field")) return false;
            var pbuf: [2]Ast.Node.Index = undefined;
            const params = tree.builtinCallParams(&pbuf, p) orelse return false;
            return params.len >= 1 and params[0] == c;
        },
        .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
            const vd = tree.fullVarDecl(p).?;
            return vd.ast.init_node.unwrap() == c;
        },
        .@"return" => return true,
        else => return false,
    }
}

fn isPubExternBuiltin(tree: *const Ast, pm: *const ast.ParentMap, node: Ast.Node.Index) bool {
    var cur = node;
    while (pm.parents[@backingInt(cur)].unwrap()) |p| {
        const tag = tree.nodeTag(p);
        if (tag == .fn_decl or tag == .test_decl or isContainerNodeTag(tag)) return false;
        if (isVarDeclTag(tag)) {
            const vd = tree.fullVarDecl(p).?;
            if (vd.visib_token != null and tree.tokenTag(vd.visib_token.?) == .keyword_pub) return true;
        }
        cur = p;
    }
    return false;
}

const VtableFsAccess = struct {
    tok: Ast.TokenIndex,
    member: []const u8,
    non_literal: bool,
};

fn isVtableFieldAccess(scratch: std.mem.Allocator, tree: *const Ast, raw_node: Ast.Node.Index) !bool {
    const n = ast.unwrapParens(tree, raw_node);
    switch (tree.nodeTag(n)) {
        .field_access => {
            const ftok = tree.nodeData(n).node_and_token[1];
            const nm = try ast.decodeIdent(scratch, tree.tokenSlice(ftok));
            return std.mem.eql(u8, nm, "vtable");
        },
        .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {
            if (!std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(n)), "@field")) return false;
            var pbuf: [2]Ast.Node.Index = undefined;
            const params = tree.builtinCallParams(&pbuf, n) orelse return false;
            if (params.len < 2) return false;
            const decoded = (try ast.decodeStringNode(scratch, tree, ast.unwrapNameExpr(tree, params[1]))) orelse return false;
            return std.mem.eql(u8, decoded, "vtable");
        },
        else => return false,
    }
}

fn isVtableFsMember(name: []const u8) bool {
    if (std.mem.startsWith(u8, name, "dir") and name.len > 3 and std.ascii.isUpper(name[3])) return true;
    if (std.mem.startsWith(u8, name, "file") and name.len > 4 and std.ascii.isUpper(name[4])) return true;
    return false;
}

fn checkVtableFsAccess(scratch: std.mem.Allocator, tree: *const Ast, node: Ast.Node.Index) !?VtableFsAccess {
    switch (tree.nodeTag(node)) {
        .field_access => {
            const pair = tree.nodeData(node).node_and_token;
            if (!try isVtableFieldAccess(scratch, tree, pair[0])) return null;
            const nm = try ast.decodeIdent(scratch, tree.tokenSlice(pair[1]));
            if (!isVtableFsMember(nm)) return null;
            return .{ .tok = pair[1], .member = nm, .non_literal = false };
        },
        .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {
            if (!std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(node)), "@field")) return null;
            var pbuf: [2]Ast.Node.Index = undefined;
            const params = tree.builtinCallParams(&pbuf, node) orelse return null;
            if (params.len < 2) return null;
            if (!try isVtableFieldAccess(scratch, tree, params[0])) return null;
            const name_node = ast.unwrapNameExpr(tree, params[1]);
            const mtok = tree.nodeMainToken(name_node);
            const decoded = (try ast.decodeStringNode(scratch, tree, name_node)) orelse {
                return .{ .tok = mtok, .member = "", .non_literal = true };
            };
            if (!isVtableFsMember(decoded)) return null;
            return .{ .tok = mtok, .member = decoded, .non_literal = false };
        },
        else => return null,
    }
}

fn isStdChainContinuation(tree: *const Ast, pm: *const ast.ParentMap, node: Ast.Node.Index) bool {
    const step = parentStripping(tree, pm, node, false) orelse return false;
    switch (tree.nodeTag(step.parent)) {
        .field_access => return tree.nodeData(step.parent).node_and_token[0] == step.child,
        .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {
            if (!std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(step.parent)), "@field")) return false;
            var pbuf: [2]Ast.Node.Index = undefined;
            const params = tree.builtinCallParams(&pbuf, step.parent) orelse return false;
            return params.len >= 1 and params[0] == step.child;
        },
        else => return false,
    }
}

const StdPathChain = struct {
    path: []const u8,
    tok: Ast.TokenIndex,
    non_literal_field: bool = false,
};

fn extractStdPathChain(
    scratch: std.mem.Allocator,
    tree: *const Ast,
    node: Ast.Node.Index,
) !?StdPathChain {
    var segs: std.ArrayListUnmanaged([]const u8) = .empty;
    var cur = node;
    var last_tok: Ast.TokenIndex = tree.nodeMainToken(node);
    var first_tok_set = false;
    var has_non_literal = false;

    while (true) {
        cur = ast.unwrapParens(tree, cur);
        switch (tree.nodeTag(cur)) {
            .field_access => {
                const pair = tree.nodeData(cur).node_and_token;
                if (!first_tok_set) {
                    last_tok = pair[1];
                    first_tok_set = true;
                }
                const seg = try ast.decodeIdent(scratch, tree.tokenSlice(pair[1]));
                try segs.append(scratch, seg);
                cur = pair[0];
            },
            .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {
                const bname = tree.tokenSlice(tree.nodeMainToken(cur));
                if (std.mem.eql(u8, bname, "@field")) {
                    var pbuf: [2]Ast.Node.Index = undefined;
                    const params = tree.builtinCallParams(&pbuf, cur) orelse return null;
                    if (params.len < 2) return null;
                    const name_node = ast.unwrapNameExpr(tree, params[1]);
                    if (!first_tok_set) {
                        last_tok = tree.nodeMainToken(name_node);
                        first_tok_set = true;
                    }
                    if (try ast.decodeStringNode(scratch, tree, name_node)) |fname| {
                        try segs.append(scratch, fname);
                    } else {
                        has_non_literal = true;
                    }
                    cur = params[0];
                } else if (std.mem.eql(u8, bname, "@import")) {
                    const mod = (try importModuleName(scratch, tree, cur)) orelse return null;
                    if (!std.mem.eql(u8, mod, "std")) return null;
                    break;
                } else {
                    return null;
                }
            },
            .identifier => {
                const nm = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(cur)));
                if (!std.mem.eql(u8, nm, "std")) return null;
                break;
            },
            else => return null,
        }
    }

    if (has_non_literal) {
        return .{ .path = "", .tok = last_tok, .non_literal_field = true };
    }
    if (segs.items.len == 0) return null;

    var buf: std.ArrayListUnmanaged(u8) = .empty;
    var i: usize = segs.items.len;
    while (i > 0) {
        i -= 1;
        if (buf.items.len > 0) try buf.append(scratch, '.');
        try buf.appendSlice(scratch, segs.items[i]);
    }
    return .{ .path = buf.items, .tok = last_tok, .non_literal_field = false };
}

const StdPathPosition = enum {
    callee,
    type_pos,
    value,
};

fn classifyStdPathPosition(tree: *const Ast, pm: *const ast.ParentMap, node: Ast.Node.Index) StdPathPosition {
    if (parentStripping(tree, pm, node, false)) |step0| {
        if (isCallTag(tree.nodeTag(step0.parent))) {
            var cbuf: [1]Ast.Node.Index = undefined;
            const call = tree.fullCall(&cbuf, step0.parent).?;
            if (call.ast.fn_expr == step0.child) return .callee;
        }
    }

    var cur = node;
    while (true) {
        const step = parentStripping(tree, pm, cur, false) orelse return .value;
        const p = step.parent;
        const c = step.child;
        switch (tree.nodeTag(p)) {
            .optional_type => {
                cur = p;
            },
            .ptr_type_aligned, .ptr_type_sentinel, .ptr_type, .ptr_type_bit_range => {
                const pt = tree.fullPtrType(p).?;
                if (pt.ast.child_type != c) return .value;
                cur = p;
            },
            .array_type, .array_type_sentinel => {
                const elem_type = switch (tree.nodeTag(p)) {
                    .array_type => tree.nodeData(p).node_and_node[1],
                    .array_type_sentinel => tree.extraData(tree.nodeData(p).node_and_extra[1], Ast.Node.ArrayTypeSentinel).elem_type,
                    else => unreachable,
                };
                if (elem_type != c) return .value;
                cur = p;
            },
            .error_union => {
                cur = p;
            },
            .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
                const vd = tree.fullVarDecl(p).?;
                return if (vd.ast.type_node.unwrap() == c) .type_pos else .value;
            },
            .container_field, .container_field_init, .container_field_align => {
                const cf = tree.fullContainerField(p).?;
                return if (cf.ast.type_expr.unwrap() == c) .type_pos else .value;
            },
            .struct_init_one, .struct_init_one_comma, .struct_init, .struct_init_comma => {
                var sbuf: [2]Ast.Node.Index = undefined;
                const si = tree.fullStructInit(&sbuf, p).?;
                return if (si.ast.type_expr.unwrap() == c) .type_pos else .value;
            },
            .array_init_one, .array_init_one_comma, .array_init, .array_init_comma => {
                var abuf: [2]Ast.Node.Index = undefined;
                const ai = tree.fullArrayInit(&abuf, p).?;
                return if (ai.ast.type_expr.unwrap() == c) .type_pos else .value;
            },
            .fn_proto_simple, .fn_proto_multi, .fn_proto_one, .fn_proto => {
                var pbuf: [1]Ast.Node.Index = undefined;
                const fp = tree.fullFnProto(&pbuf, p).?;
                if (fp.ast.return_type.unwrap() == c) return .type_pos;
                var it = fp.iterate(tree);
                while (it.next()) |param| {
                    if (param.type_expr) |te| {
                        if (te == c) return .type_pos;
                    }
                }
                return .value;
            },
            else => return .value,
        }
    }
}

fn lookupStdPath(entries: []const root.StdPathEntry, full_path: []const u8) ?root.StdPathEntry {
    var best: ?root.StdPathEntry = null;
    for (entries) |e| {
        const matches = switch (e.kind) {
            .subtree, .constant => std.mem.eql(u8, full_path, e.path) or
                (full_path.len > e.path.len and std.mem.startsWith(u8, full_path, e.path) and full_path[e.path.len] == '.'),
            .member, .type, .owned => std.mem.eql(u8, full_path, e.path),
            .member_prefix => std.mem.startsWith(u8, full_path, e.path) and
                std.mem.indexOfScalar(u8, full_path[e.path.len..], '.') == null,
        };
        if (!matches) continue;
        if (best == null or e.path.len > best.?.path.len) {
            best = e;
        }
    }
    return best;
}

fn lastDotSegment(path: []const u8) []const u8 {
    if (std.mem.lastIndexOfScalar(u8, path, '.')) |idx| {
        return path[idx + 1 ..];
    }
    return path;
}

const CalleeLastName = struct {
    name: []const u8,
    tok: Ast.TokenIndex,
};

const ExternNameResult = union(enum) {
    literal: CalleeLastName,
    non_literal: Ast.TokenIndex,
};

fn extractExternName(
    scratch: std.mem.Allocator,
    tree: *const Ast,
    opts_node: Ast.Node.Index,
) !ExternNameResult {
    const unwrapped = ast.unwrapNameExpr(tree, opts_node);
    var sbuf: [2]Ast.Node.Index = undefined;
    const si = tree.fullStructInit(&sbuf, unwrapped) orelse {
        return .{ .non_literal = tree.nodeMainToken(unwrapped) };
    };
    var name_count: usize = 0;
    var name_val_node: Ast.Node.Index = undefined;
    for (si.ast.fields) |val_node| {
        const val_first = tree.firstToken(val_node);
        if (val_first < 3) continue;
        if (tree.tokenTag(val_first - 1) != .equal) continue;
        if (tree.tokenTag(val_first - 2) != .identifier) continue;
        if (tree.tokenTag(val_first - 3) != .period) continue;
        const fname = try ast.decodeIdent(scratch, tree.tokenSlice(val_first - 2));
        if (std.mem.eql(u8, fname, "name")) {
            name_count += 1;
            name_val_node = val_node;
        }
    }
    if (name_count != 1) {
        return .{ .non_literal = tree.nodeMainToken(unwrapped) };
    }
    const inner = ast.unwrapNameExpr(tree, name_val_node);
    if (try ast.decodeStringNode(scratch, tree, inner)) |decoded| {
        return .{ .literal = .{ .name = decoded, .tok = tree.nodeMainToken(inner) } };
    }
    return .{ .non_literal = tree.nodeMainToken(inner) };
}

fn findLiteralArgCallee(callees: []const root.LiteralArgCallee, name: []const u8) ?root.LiteralArgCallee {
    for (callees) |c| {
        if (std.mem.eql(u8, c.name, name)) return c;
    }
    return null;
}

fn isAllowedPolicyTypeExpr(
    scratch: std.mem.Allocator,
    tree: *const Ast,
    type_expr: Ast.Node.Index,
    mod_aliases: *const ImportAliases,
    module_name: []const u8,
    want_type: []const u8,
) !bool {
    const u = ast.unwrapParens(tree, type_expr);
    switch (tree.nodeTag(u)) {
        .identifier => {
            const nm = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(u)));
            return std.mem.eql(u8, nm, want_type);
        },
        .field_access => {
            const pair = tree.nodeData(u).node_and_token;
            const field = try ast.decodeIdent(scratch, tree.tokenSlice(pair[1]));
            if (!std.mem.eql(u8, field, want_type)) return false;
            return try isTrustedImportReceiver(scratch, tree, pair[0], mod_aliases, module_name);
        },
        else => return false,
    }
}

fn findFileScopePubFn(pub_fns: []const Walker.PubFnDecl, name: []const u8) ?usize {
    for (pub_fns, 0..) |pfn, idx| {
        if (pfn.is_file_scope and std.mem.eql(u8, pfn.fn_name, name)) return idx;
    }
    return null;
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

/// Checks if `node` is `return f(...)` or `return try f(...)` where `f` is a bare `.identifier`.
fn extractBareReturnCall(scratch: std.mem.Allocator, tree: *const Ast, node: Ast.Node.Index) !?[]const u8 {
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
    return try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(callee)));
}

/// Checks if `node` is `if (...) return [try] f(...);` or `if (...) { return [try] f(...); }`
/// with no `else` branch and a bare `.identifier` callee `f`.
fn extractLeadingGuardForward(scratch: std.mem.Allocator, tree: *const Ast, node: Ast.Node.Index) !?[]const u8 {
    const full_if = tree.fullIf(node) orelse return null;
    if (full_if.ast.else_expr != .none) return null;
    const then_n = full_if.ast.then_expr;
    if (try extractBareReturnCall(scratch, tree, then_n)) |target| return target;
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

/// True iff `stmt` is a pure local `const` binding allowed between a route call and `validate`
/// (e.g. `const facts: op_contract.Facts(...) = .init(.{ ... });` or `const scalars = .{ ... };`).
/// Rejects `var`, control-flow statements, arbitrary calls (only `.init` and `.facts` allowed),
/// references to `enc_param_name`, forbidden route predicates, and `.vt.kind`.
fn isPurePreValidateConst(
    scratch: std.mem.Allocator,
    tree: *const Ast,
    stmt: Ast.Node.Index,
    enc_param_name: ?[]const u8,
    forbidden_after: []const []const u8,
) !bool {
    const vd = tree.fullVarDecl(stmt) orelse return false;
    if (tree.tokenTag(vd.ast.mut_token) != .keyword_const) return false;
    const init_n = vd.ast.init_node.unwrap() orelse return false;

    var stack: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    defer stack.deinit(scratch);
    var child_buf: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    defer child_buf.deinit(scratch);

    try stack.append(scratch, init_n);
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
            => return false,
            .call, .call_comma, .call_one, .call_one_comma => {
                var cbuf: [1]Ast.Node.Index = undefined;
                const call = tree.fullCall(&cbuf, n).?;
                const callee = ast.unwrapParens(tree, call.ast.fn_expr);
                const allowed_call = switch (tree.nodeTag(callee)) {
                    .enum_literal => blk: {
                        const nm = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(callee)));
                        break :blk std.mem.eql(u8, nm, "init");
                    },
                    .field_access => blk: {
                        const nm = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeData(callee).node_and_token[1]));
                        if (std.mem.eql(u8, nm, "init") or std.mem.eql(u8, nm, "facts")) break :blk true;
                        break :blk try calleeMatchesDotted(scratch, tree, callee, "op_contract.Facts");
                    },
                    else => false,
                };
                if (!allowed_call) return false;
            },
            .identifier => {
                const nm = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(n)));
                if (enc_param_name) |ep| {
                    if (std.mem.eql(u8, nm, ep)) return false;
                }
                if (listContains(forbidden_after, nm)) return false;
            },
            .field_access => {
                const ftok = tree.nodeData(n).node_and_token[1];
                const nm = try ast.decodeIdent(scratch, tree.tokenSlice(ftok));
                if (listContains(forbidden_after, nm)) return false;
                if (try isVtAccess(scratch, tree, n)) return false;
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
    return true;
}

fn isVtAccess(scratch: std.mem.Allocator, tree: *const Ast, node: Ast.Node.Index) !bool {
    if (tree.nodeTag(node) != .field_access) return false;
    const field_tok = tree.nodeData(node).node_and_token[1];
    const field_name = try ast.decodeIdent(scratch, tree.tokenSlice(field_tok));
    return std.mem.eql(u8, field_name, "vt");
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

fn subtreeHasForbiddenPredicate(
    scratch: std.mem.Allocator,
    tree: *const Ast,
    root_node: Ast.Node.Index,
    forbidden: []const []const u8,
    forbid_vt: bool,
) !bool {
    var stack: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    defer stack.deinit(scratch);
    var child_buf: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    defer child_buf.deinit(scratch);

    try stack.append(scratch, root_node);
    while (stack.pop()) |n| {
        switch (tree.nodeTag(n)) {
            .identifier => {
                const nm = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(n)));
                if (listContains(forbidden, nm)) return true;
            },
            .field_access => {
                const ftok = tree.nodeData(n).node_and_token[1];
                const nm = try ast.decodeIdent(scratch, tree.tokenSlice(ftok));
                if (listContains(forbidden, nm)) return true;
                if (forbid_vt and try isVtAccess(scratch, tree, n)) return true;
            },
            .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {
                const bname = tree.tokenSlice(tree.nodeMainToken(n));
                if (std.mem.eql(u8, bname, "@field")) {
                    var pbuf: [2]Ast.Node.Index = undefined;
                    const params = tree.builtinCallParams(&pbuf, n) orelse &.{};
                    if (params.len >= 2) {
                        const inner = ast.unwrapNameExpr(tree, params[1]);
                        if (try ast.decodeStringNode(scratch, tree, inner)) |decoded| {
                            if (listContains(forbidden, decoded)) return true;
                            if (forbid_vt and (std.mem.eql(u8, decoded, "vt") or std.mem.eql(u8, decoded, "kind"))) return true;
                        }
                    }
                }
            },
            else => {},
        }
        const kids = try ast.children(tree, n, &child_buf, scratch);
        var ci: usize = kids.len;
        while (ci > 0) {
            ci -= 1;
            try stack.append(scratch, kids[ci]);
        }
    }
    return false;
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
    enc_param_name: ?[]const u8,
    spec: root.FnRequires,
) !FnOutcome {
    var bbuf: [2]Ast.Node.Index = undefined;
    const stmts = tree.blockStatements(&bbuf, body_node) orelse return .{ .fail = "function body is not a block" };
    if (stmts.len == 0) return .{ .fail = "empty function body; missing required validation call" };

    // Form 2: single-statement bare forward `return [try] f(...)`.
    if (stmts.len == 1) {
        if (try extractBareReturnCall(scratch, tree, stmts[0])) |target| {
            return .{ .forward_only = target };
        }
    }

    // Form 3: optional leading guarded forward `if (...) return [try] f(...);`.
    var idx: usize = 0;
    var guard_target: ?[]const u8 = null;
    if (try extractLeadingGuardForward(scratch, tree, stmts[0])) |target| {
        const full_if = tree.fullIf(stmts[0]).?;
        if (try subtreeHasForbiddenPredicate(scratch, tree, full_if.ast.cond_expr, spec.forbidden_after, spec.forbid_vt_kind_after)) {
            return .{ .fail = "leading guard condition uses forbidden route predicate or '.vt'" };
        }
        guard_target = target;
        idx = 1;
    }

    // Form 1 step 1: optional leading route call from `spec.before`.
    var route_var: ?[]const u8 = null;
    if (idx < stmts.len and spec.before.len > 0) {
        if (try unwrapCallStatement(scratch, tree, stmts[idx])) |cm| {
            var cbuf: [1]Ast.Node.Index = undefined;
            const call = tree.fullCall(&cbuf, cm.call_node).?;
            const callee = ast.unwrapParens(tree, call.ast.fn_expr);
            if (tree.nodeTag(callee) == .identifier) {
                const cname = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(callee)));
                if (listContains(spec.before, cname)) {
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
        if (try isPurePreValidateConst(scratch, tree, stmts[idx], enc_param_name, spec.forbidden_after)) {
            idx += 1;
        } else {
            break;
        }
    }

    // Form 1 step 3: required literal call `spec.first` (`op_contract.validate`).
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

    // Form 1 step 4: post-validate body checks (no forbidden predicates, no .vt.kind, single switch(v.route)).
    var top_route_switches: usize = 0;
    var total_route_switches: usize = 0;
    var stack: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    defer stack.deinit(scratch);
    var child_buf: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    defer child_buf.deinit(scratch);

    for (stmts[idx..]) |post_stmt| {
        if (spec.require_route_switch) {
            if (try isSwitchOnVarRoute(scratch, tree, post_stmt, first_match.bound_var.?)) {
                top_route_switches += 1;
            }
        }
        stack.clearRetainingCapacity();
        try stack.append(scratch, post_stmt);
        while (stack.pop()) |n| {
            switch (tree.nodeTag(n)) {
                .identifier => {
                    const nm = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(n)));
                    if (listContains(spec.forbidden_after, nm)) {
                        return .{ .fail = try std.fmt.allocPrint(scratch, "forbidden route predicate '{s}' after '{s}'", .{ nm, spec.first }) };
                    }
                },
                .field_access => {
                    const ftok = tree.nodeData(n).node_and_token[1];
                    const nm = try ast.decodeIdent(scratch, tree.tokenSlice(ftok));
                    if (listContains(spec.forbidden_after, nm)) {
                        return .{ .fail = try std.fmt.allocPrint(scratch, "forbidden route predicate '{s}' after '{s}'", .{ nm, spec.first }) };
                    }
                    if (spec.forbid_vt_kind_after and try isVtAccess(scratch, tree, n)) {
                        return .{ .fail = try std.fmt.allocPrint(scratch, "forbidden '.vt' / '.vt.kind' read after '{s}'", .{spec.first}) };
                    }
                },
                .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {
                    const bname = tree.tokenSlice(tree.nodeMainToken(n));
                    if (std.mem.eql(u8, bname, "@field")) {
                        var pbuf: [2]Ast.Node.Index = undefined;
                        const params = tree.builtinCallParams(&pbuf, n) orelse &.{};
                        if (params.len >= 2) {
                            const inner = ast.unwrapNameExpr(tree, params[1]);
                            if (try ast.decodeStringNode(scratch, tree, inner)) |decoded| {
                                if (listContains(spec.forbidden_after, decoded)) {
                                    return .{ .fail = try std.fmt.allocPrint(scratch, "forbidden route predicate '{s}' after '{s}'", .{ decoded, spec.first }) };
                                }
                                if (spec.forbid_vt_kind_after and (std.mem.eql(u8, decoded, "vt") or std.mem.eql(u8, decoded, "kind"))) {
                                    return .{ .fail = try std.fmt.allocPrint(scratch, "forbidden '.vt.kind' read via @field after '{s}'", .{spec.first}) };
                                }
                            }
                        }
                    }
                },
                .@"switch", .switch_comma => {
                    if (spec.require_route_switch) {
                        if (try isSwitchOnVarRoute(scratch, tree, n, first_match.bound_var.?)) {
                            total_route_switches += 1;
                        }
                    }
                },
                else => {},
            }
            const kids = try ast.children(tree, n, &child_buf, scratch);
            var ci: usize = kids.len;
            while (ci > 0) {
                ci -= 1;
                try stack.append(scratch, kids[ci]);
            }
        }
    }

    if (spec.require_route_switch) {
        if (total_route_switches != 1 or top_route_switches != 1) {
            return .{ .fail = try std.fmt.allocPrint(
                scratch,
                "post-validate body must dispatch via exactly one top-level switch ({s}.route) (found {d} top-level, {d} total)",
                .{ first_match.bound_var.?, top_route_switches, total_route_switches },
            ) };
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
    for (rows, 0..) |row, ri| {
        if (pathInScope(rel_path, row.scope)) {
            state.row_file_hits[ri] += 1;
        }
        for (row.owners, 0..) |owner, oi| {
            if (owner.decl == null and sitePathMatches(rel_path, owner.path)) {
                state.owner_seen[ri][oi] = true;
            }
        }
        for (0..rowExtraOwnerCount(row)) |ei| {
            const owner = rowExtraOwnerAt(row, ei);
            if (owner.decl == null and sitePathMatches(rel_path, owner.path)) {
                state.extra_owner_seen[ri][ei] = true;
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
    var has_string_rule = false;
    var has_position_rule = false;
    var has_fn_requires_rule = false;
    var has_no_self_after_rmw_rule = false;
    var has_untrusted_git_rule = false;
    var has_receiver_calls_rule = false;
    var has_literal_arg_rule = false;
    var has_std_path_gate_rule = false;
    var has_extern_gate_rule = false;
    var has_no_inline_asm_rule = false;
    var has_no_error_dropping_handlers_rule = false;
    var has_no_method_on_call_result_rule = false;
    var has_decl_owners = false;
    for (rows) |row| {
        for (row.owners) |owner| {
            if (owner.decl != null and sitePathMatches(rel_path, owner.path)) has_decl_owners = true;
        }
        for (0..rowExtraOwnerCount(row)) |ei| {
            const owner = rowExtraOwnerAt(row, ei);
            if (owner.decl != null and sitePathMatches(rel_path, owner.path)) has_decl_owners = true;
        }
        if (!pathInScope(rel_path, row.scope)) continue;
        switch (row.rule) {
            .no_builtin, .no_embed_suffixes => has_builtin_rule = true,
            .names_only_in_owners => has_name_rule = true,
            .align_only_names => {
                has_name_rule = true;
                has_position_rule = true;
            },
            .forbid_names_in_decls => {
                has_name_rule = true;
                has_decl_owners = true;
            },
            .strings_only_in_owners, .strings_match_only_in_owners => has_string_rule = true,
            .no_binop_on_field => {
                has_name_rule = true;
                has_position_rule = true;
            },
            .fn_requires => has_fn_requires_rule = true,
            .no_self_after_rmw => has_no_self_after_rmw_rule = true,
            .untrusted_git_subcommands => has_untrusted_git_rule = true,
            .receiver_aware_calls => has_receiver_calls_rule = true,
            .literal_arg => has_literal_arg_rule = true,
            .std_path_gate => has_std_path_gate_rule = true,
            .extern_gate => has_extern_gate_rule = true,
            .no_inline_asm => has_no_inline_asm_rule = true,
            .no_error_dropping_handlers => has_no_error_dropping_handlers_rule = true,
            .no_method_on_call_result => has_no_method_on_call_result_rule = true,
        }
    }

    // 5. Walk AST via `ast.children`, evaluate builtin + ZC-COMPUTED rules, then name/position/receiver/literal/fn_requires/rmw/untrusted_git rules.
    var walker: Walker = .{
        .allocator = allocator,
        .scratch = scratch,
        .rel_path = rel_path,
        .tree = &tree,
        .rows = rows,
        .computed_allow = computed_allow,
        .state = state,
        .report = report,
        .has_builtin_rule = has_builtin_rule,
        .has_name_rule = has_name_rule,
        .has_string_rule = has_string_rule,
        .has_position_rule = has_position_rule,
        .has_fn_requires_rule = has_fn_requires_rule,
        .has_no_self_after_rmw_rule = has_no_self_after_rmw_rule,
        .has_untrusted_git_rule = has_untrusted_git_rule,
        .has_receiver_calls_rule = has_receiver_calls_rule,
        .has_literal_arg_rule = has_literal_arg_rule,
        .has_std_path_gate_rule = has_std_path_gate_rule,
        .has_extern_gate_rule = has_extern_gate_rule,
        .has_no_inline_asm_rule = has_no_inline_asm_rule,
        .has_no_error_dropping_handlers_rule = has_no_error_dropping_handlers_rule,
        .has_no_method_on_call_result_rule = has_no_method_on_call_result_rule,
        .has_decl_owners = has_decl_owners,
    };
    defer walker.deinit();

    try walker.initTokenTables();
    try ast.walk(scratch, &tree, &walker, Walker);

    var pm_opt: ?ast.ParentMap = if (has_position_rule or has_receiver_calls_rule or has_literal_arg_rule or has_std_path_gate_rule or has_extern_gate_rule or has_no_error_dropping_handlers_rule)
        try ast.buildParents(scratch, &tree)
    else
        null;
    defer if (pm_opt) |*pm| pm.deinit(scratch);

    try walker.evalNameRules(if (pm_opt) |*pm| pm else null);
    if (pm_opt) |*pm| {
        try walker.evalReceiverAwareCallsRules(pm);
        try walker.evalLiteralArgRules(pm);
        try walker.evalStdPathGateRules(pm);
        try walker.evalExternGateRules(pm);
        try walker.evalNoErrorDroppingHandlersRules(pm);
    }
    try walker.evalNoInlineAsmRules();
    try walker.evalNoMethodOnCallResultRules();
    try walker.evalFnRequiresRules();
    try walker.evalNoSelfAfterRmwRules();
    try walker.evalUntrustedGitRules();
}

fn subtreeContainsMethodAccess(tree: *const Ast, node: Ast.Node.Index, method_name: []const u8) bool {
    const first: usize = @intCast(tree.firstToken(node));
    const last: usize = @intCast(tree.lastToken(node));
    if (first >= tree.tokens.len) return false;
    const end = @min(last + 1, tree.tokens.len);
    var ti: usize = first;
    while (ti + 1 < end) : (ti += 1) {
        if (tree.tokenTag(@intCast(ti)) == .period and tree.tokenTag(@intCast(ti + 1)) == .identifier) {
            if (std.mem.eql(u8, tree.tokenSlice(@intCast(ti + 1)), method_name)) return true;
        }
    }
    return false;
}

fn findFirstIdentInSubtree(tree: *const Ast, node: Ast.Node.Index, ident_name: []const u8) ?Ast.TokenIndex {
    const first: usize = @intCast(tree.firstToken(node));
    const last: usize = @intCast(tree.lastToken(node));
    if (first >= tree.tokens.len) return null;
    const end = @min(last + 1, tree.tokens.len);
    var ti: usize = first;
    while (ti < end) : (ti += 1) {
        const tok: Ast.TokenIndex = @intCast(ti);
        if (tree.tokenTag(tok) == .identifier) {
            // Skip `.field` names (`x.self`) — only match standalone identifier references.
            if (ti > 0 and tree.tokenTag(@intCast(ti - 1)) == .period) continue;
            if (std.mem.eql(u8, tree.tokenSlice(tok), ident_name)) return tok;
        }
    }
    return null;
}

fn isDropGuardCondition(tree: *const Ast, cond: Ast.Node.Index, var_name: []const u8) bool {
    if (tree.nodeTag(cond) != .equal_equal) return false;
    const pair = tree.nodeData(cond).node_and_node;
    const lhs = pair[0];
    const rhs = pair[1];
    const lhs_var = tree.nodeTag(lhs) == .identifier and std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(lhs)), var_name);
    const rhs_one = tree.nodeTag(rhs) == .number_literal and std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(rhs)), "1");
    if (lhs_var and rhs_one) return true;
    const rhs_var = tree.nodeTag(rhs) == .identifier and std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(rhs)), var_name);
    const lhs_one = tree.nodeTag(lhs) == .number_literal and std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(lhs)), "1");
    return rhs_var and lhs_one;
}

const FileErrorInfo = struct {
    /// Same-file `const` error-set type names (`true` = pure error set, `false` = poisoned by non-error decl).
    error_types: std.StringHashMapUnmanaged(bool) = .empty,
    /// Same-file functions whose return type is a pure error set (`true` = pure error return, `false` = poisoned).
    error_fns: std.StringHashMapUnmanaged(bool) = .empty,
};

fn isErrorSetSuffix(name: []const u8) bool {
    return std.mem.eql(u8, name, "Error") or std.mem.endsWith(u8, name, "Error");
}

fn isPureErrorTypeNode(
    scratch: std.mem.Allocator,
    tree: *const Ast,
    node: Ast.Node.Index,
    error_types: *const std.StringHashMapUnmanaged(bool),
) !bool {
    const cur = ast.unwrapParens(tree, node);
    return switch (tree.nodeTag(cur)) {
        .error_set_decl, .merge_error_sets => true,
        .identifier => blk: {
            const nm = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(cur)));
            if (std.mem.eql(u8, nm, "anyerror")) break :blk true;
            break :blk error_types.get(nm) == true;
        },
        .field_access => blk: {
            const ftok = tree.nodeData(cur).node_and_token[1];
            const fnm = try ast.decodeIdent(scratch, tree.tokenSlice(ftok));
            break :blk isErrorSetSuffix(fnm);
        },
        else => false,
    };
}

fn collectFileErrorInfo(scratch: std.mem.Allocator, tree: *const Ast) !FileErrorInfo {
    var info: FileErrorInfo = .{};

    const ConstEntry = struct {
        name: []const u8,
        init_node: Ast.Node.Index,
    };
    const FnEntry = struct {
        name: []const u8,
        ret_node: Ast.Node.Index,
    };

    var consts: std.ArrayListUnmanaged(ConstEntry) = .empty;
    var fns: std.ArrayListUnmanaged(FnEntry) = .empty;

    const CollectCtx = struct {
        scratch: std.mem.Allocator,
        tree: *const Ast,
        consts: *std.ArrayListUnmanaged(ConstEntry),
        fns: *std.ArrayListUnmanaged(FnEntry),
    };
    const CollectHooks = struct {
        pub fn enter(ctx: *CollectCtx, node: Ast.Node.Index) !bool {
            switch (ctx.tree.nodeTag(node)) {
                .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
                    const vd = ctx.tree.fullVarDecl(node).?;
                    if (ctx.tree.tokenTag(vd.ast.mut_token) == .keyword_const) {
                        if (vd.ast.init_node.unwrap()) |init_n| {
                            const name_tok = vd.ast.mut_token + 1;
                            const nm = try ast.decodeIdent(ctx.scratch, ctx.tree.tokenSlice(name_tok));
                            try ctx.consts.append(ctx.scratch, .{ .name = nm, .init_node = init_n });
                        }
                    }
                },
                .fn_decl => {
                    const pair = ctx.tree.nodeData(node).node_and_node;
                    var pbuf: [1]Ast.Node.Index = undefined;
                    const fp = ctx.tree.fullFnProto(&pbuf, pair[0]).?;
                    if (fp.name_token) |ntok| {
                        if (fp.ast.return_type.unwrap()) |ret_n| {
                            const nm = try ast.decodeIdent(ctx.scratch, ctx.tree.tokenSlice(ntok));
                            try ctx.fns.append(ctx.scratch, .{ .name = nm, .ret_node = ret_n });
                        }
                    }
                },
                else => {},
            }
            return true;
        }
    };
    var cctx: CollectCtx = .{
        .scratch = scratch,
        .tree = tree,
        .consts = &consts,
        .fns = &fns,
    };
    try ast.walk(scratch, tree, &cctx, CollectHooks);

    // Fixpoint over same-file `const` error-set aliases (e.g. `const A = error{X}; const B = A || C;`).
    var changed = true;
    var rounds: usize = 0;
    while (changed and rounds < 8) : (rounds += 1) {
        changed = false;
        for (consts.items) |ce| {
            if (try isPureErrorTypeNode(scratch, tree, ce.init_node, &info.error_types)) {
                if (info.error_types.get(ce.name) == null) {
                    try info.error_types.put(scratch, ce.name, true);
                    changed = true;
                }
            }
        }
    }
    // Poison any name that also has a non-error-set const binding in the same file.
    for (consts.items) |ce| {
        if (!try isPureErrorTypeNode(scratch, tree, ce.init_node, &info.error_types)) {
            try info.error_types.put(scratch, ce.name, false);
        }
    }

    for (fns.items) |fe| {
        const is_err_ret = try isPureErrorTypeNode(scratch, tree, fe.ret_node, &info.error_types);
        if (is_err_ret) {
            if (info.error_fns.get(fe.name) == null) {
                try info.error_fns.put(scratch, fe.name, true);
            }
        } else {
            try info.error_fns.put(scratch, fe.name, false);
        }
    }

    return info;
}

fn blockLabelToken(tree: *const Ast, node: Ast.Node.Index) ?Ast.TokenIndex {
    const main_tok = tree.nodeMainToken(node);
    if (main_tok >= 2 and tree.tokenTag(main_tok - 1) == .colon and tree.tokenTag(main_tok - 2) == .identifier) {
        return main_tok - 2;
    }
    return null;
}

fn extractCaptureIdent(scratch: std.mem.Allocator, tree: *const Ast, start_tok: Ast.TokenIndex) !?[]const u8 {
    var ti: usize = @intCast(start_tok);
    if (ti < tree.tokens.len and tree.tokenTag(@intCast(ti)) == .pipe) ti += 1;
    if (ti >= tree.tokens.len) return null;
    const tok: Ast.TokenIndex = @intCast(ti);
    if (tree.tokenTag(tok) != .identifier) return null;
    const nm = try ast.decodeIdent(scratch, tree.tokenSlice(tok));
    if (std.mem.eql(u8, nm, "_")) return null;
    return nm;
}

fn extractCatchErrorIdent(scratch: std.mem.Allocator, tree: *const Ast, catch_tok: Ast.TokenIndex) !?[]const u8 {
    const next_idx: usize = @as(usize, @intCast(catch_tok)) + 1;
    if (next_idx < tree.tokens.len and tree.tokenTag(@intCast(next_idx)) == .pipe) {
        return extractCaptureIdent(scratch, tree, @intCast(next_idx));
    }
    return null;
}

fn isDirectReturnOperand(tree: *const Ast, pm: *const ast.ParentMap, node: Ast.Node.Index) bool {
    var cur = node;
    while (true) {
        const parent = pm.parents[@backingInt(cur)].unwrap() orelse return false;
        switch (tree.nodeTag(parent)) {
            .grouped_expression, .@"comptime", .@"nosuspend" => cur = parent,
            .@"return" => return tree.nodeData(parent).opt_node.unwrap() == cur,
            else => return false,
        }
    }
}

fn isEmptyUnlabeledBlock(tree: *const Ast, node: Ast.Node.Index) bool {
    switch (tree.nodeTag(node)) {
        .block_two, .block_two_semicolon, .block, .block_semicolon => {
            if (blockLabelToken(tree, node) != null) return false;
            var bbuf: [2]Ast.Node.Index = undefined;
            const stmts = tree.blockStatements(&bbuf, node) orelse return false;
            return stmts.len == 0;
        },
        else => return false,
    }
}

fn isExemptCleanupCatch(
    scratch: std.mem.Allocator,
    tree: *const Ast,
    catch_node: Ast.Node.Index,
    cleanup_callees: []const []const u8,
) !bool {
    if (cleanup_callees.len == 0) return false;
    const main_tok = tree.nodeMainToken(catch_node);
    const next_idx: usize = @as(usize, @intCast(main_tok)) + 1;
    if (next_idx < tree.tokens.len and tree.tokenTag(@intCast(next_idx)) == .pipe) {
        return false;
    }
    const pair = tree.nodeData(catch_node).node_and_node;
    if (!isEmptyUnlabeledBlock(tree, pair[1])) return false;

    const lhs = ast.unwrapParens(tree, pair[0]);
    var cbuf: [1]Ast.Node.Index = undefined;
    const call = tree.fullCall(&cbuf, lhs) orelse return false;
    const callee = ast.unwrapParens(tree, call.ast.fn_expr);
    const callee_name = switch (tree.nodeTag(callee)) {
        .identifier => try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(callee))),
        .field_access => try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeData(callee).node_and_token[1])),
        else => return false,
    };
    return listContains(cleanup_callees, callee_name);
}

fn isErrorExpr(
    scratch: std.mem.Allocator,
    tree: *const Ast,
    node: Ast.Node.Index,
    err_ident: ?[]const u8,
    err_info: *const FileErrorInfo,
) !bool {
    const cur = ast.unwrapNameExpr(tree, node);
    return switch (tree.nodeTag(cur)) {
        .error_value => true,
        .identifier => blk: {
            const want = err_ident orelse break :blk false;
            const nm = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(cur)));
            break :blk std.mem.eql(u8, nm, want);
        },
        .field_access => blk: {
            const pair = tree.nodeData(cur).node_and_token;
            const base = ast.unwrapParens(tree, pair[0]);
            switch (tree.nodeTag(base)) {
                .identifier => {
                    const bname = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(base)));
                    if (err_info.error_types.get(bname)) |is_err| break :blk is_err;
                    break :blk isErrorSetSuffix(bname);
                },
                .field_access => {
                    const bfield_tok = tree.nodeData(base).node_and_token[1];
                    const bfield = try ast.decodeIdent(scratch, tree.tokenSlice(bfield_tok));
                    break :blk isErrorSetSuffix(bfield);
                },
                else => break :blk false,
            }
        },
        .call_one, .call_one_comma, .call, .call_comma => blk: {
            var cbuf: [1]Ast.Node.Index = undefined;
            const call = tree.fullCall(&cbuf, cur).?;
            const callee = ast.unwrapParens(tree, call.ast.fn_expr);
            if (tree.nodeTag(callee) != .identifier) break :blk false;
            const cname = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(callee)));
            break :blk err_info.error_fns.get(cname) == true;
        },
        .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => blk: {
            const bname = tree.tokenSlice(tree.nodeMainToken(cur));
            break :blk std.mem.eql(u8, bname, "@errorCast");
        },
        else => false,
    };
}

const HandlerOutcome = enum {
    terminates_error,
    completes_dropping,
    already_reported,
};

const StmtFlow = enum {
    falls_through,
    terminates_error,
    already_reported,
};

const HandlerChecker = struct {
    walker: *Walker,
    row_i: usize,
    err_ident: ?[]const u8,
    err_info: *const FileErrorInfo,
    inner_labels: std.ArrayListUnmanaged([]const u8) = .empty,

    fn hasInnerLabel(self: *const HandlerChecker, label: []const u8) bool {
        for (self.inner_labels.items) |l| {
            if (std.mem.eql(u8, l, label)) return true;
        }
        return false;
    }

    fn emitHit(self: *HandlerChecker, tok: Ast.TokenIndex, hit_kind: []const u8, msg: []const u8) !void {
        const cur_decl = self.walker.tokDecl(tok);
        try self.walker.emitRowHitAtDecl(self.row_i, tok, cur_decl, hit_kind, msg);
    }

    fn checkOutcome(
        self: *HandlerChecker,
        node: Ast.Node.Index,
        expr_in_return: bool,
        active_block_label: ?[]const u8,
        active_block_in_return: bool,
        inner_loop_depth: u32,
        hit_kind: []const u8,
    ) anyerror!HandlerOutcome {
        const tree = self.walker.tree;
        const scratch = self.walker.scratch;
        const cur = ast.unwrapNameExpr(tree, node);

        if (expr_in_return and try isErrorExpr(scratch, tree, cur, self.err_ident, self.err_info)) {
            return .terminates_error;
        }

        switch (tree.nodeTag(cur)) {
            .@"return" => {
                const ret_tok = tree.nodeMainToken(cur);
                const opt_val = tree.nodeData(cur).opt_node.unwrap();
                if (opt_val == null) {
                    const msg = try std.fmt.allocPrint(self.walker.allocator, "{s}: return without error drops handled error", .{hit_kind});
                    defer self.walker.allocator.free(msg);
                    try self.emitHit(ret_tok, hit_kind, msg);
                    return .already_reported;
                }
                const res = try self.checkOutcome(opt_val.?, true, null, false, inner_loop_depth, hit_kind);
                if (res == .completes_dropping) {
                    const msg = try std.fmt.allocPrint(self.walker.allocator, "{s}: return with non-error value drops handled error", .{hit_kind});
                    defer self.walker.allocator.free(msg);
                    try self.emitHit(ret_tok, hit_kind, msg);
                    return .already_reported;
                }
                return res;
            },
            .@"continue" => {
                const tok = tree.nodeMainToken(cur);
                const opt_label = tree.nodeData(cur).opt_token_and_opt_node[0].unwrap();
                if (opt_label) |ltok| {
                    const lnm = try ast.decodeIdent(scratch, tree.tokenSlice(ltok));
                    if (self.hasInnerLabel(lnm)) return .completes_dropping;
                } else if (inner_loop_depth > 0) {
                    return .completes_dropping;
                }
                const msg = try std.fmt.allocPrint(self.walker.allocator, "{s}: continue drops handled error", .{hit_kind});
                defer self.walker.allocator.free(msg);
                try self.emitHit(tok, hit_kind, msg);
                return .already_reported;
            },
            .@"break" => {
                const tok = tree.nodeMainToken(cur);
                const pair = tree.nodeData(cur).opt_token_and_opt_node;
                const opt_label = pair[0].unwrap();
                const opt_val = pair[1].unwrap();
                if (opt_label) |ltok| {
                    const lnm = try ast.decodeIdent(scratch, tree.tokenSlice(ltok));
                    if (active_block_label) |abl| {
                        if (std.mem.eql(u8, lnm, abl)) {
                            if (active_block_in_return and opt_val != null) {
                                const res = try self.checkOutcome(opt_val.?, true, null, false, inner_loop_depth, hit_kind);
                                if (res == .completes_dropping) {
                                    const msg = try std.fmt.allocPrint(self.walker.allocator, "{s}: break from handler block with non-error value drops handled error", .{hit_kind});
                                    defer self.walker.allocator.free(msg);
                                    try self.emitHit(tok, hit_kind, msg);
                                    return .already_reported;
                                }
                                return res;
                            }
                            const msg = try std.fmt.allocPrint(self.walker.allocator, "{s}: break from handler block drops handled error", .{hit_kind});
                            defer self.walker.allocator.free(msg);
                            try self.emitHit(tok, hit_kind, msg);
                            return .already_reported;
                        }
                    }
                    if (self.hasInnerLabel(lnm)) {
                        if (opt_val) |v| {
                            _ = try self.scanExprEscapes(v, active_block_label, active_block_in_return, inner_loop_depth, hit_kind);
                        }
                        return .completes_dropping;
                    }
                } else if (inner_loop_depth > 0) {
                    if (opt_val) |v| {
                        _ = try self.scanExprEscapes(v, active_block_label, active_block_in_return, inner_loop_depth, hit_kind);
                    }
                    return .completes_dropping;
                }
                const msg = try std.fmt.allocPrint(self.walker.allocator, "{s}: break drops handled error", .{hit_kind});
                defer self.walker.allocator.free(msg);
                try self.emitHit(tok, hit_kind, msg);
                return .already_reported;
            },
            .@"switch", .switch_comma => {
                const sw = tree.fullSwitch(cur).?;
                _ = try self.scanExprEscapes(sw.ast.condition, active_block_label, active_block_in_return, inner_loop_depth, hit_kind);
                var all_term = true;
                for (sw.ast.cases) |case_node| {
                    const sc = tree.fullSwitchCase(case_node).?;
                    const target = sc.ast.target_expr;
                    const arm_res = try self.checkOutcome(
                        target,
                        expr_in_return,
                        active_block_label,
                        active_block_in_return,
                        inner_loop_depth,
                        "switch_arm",
                    );
                    switch (arm_res) {
                        .terminates_error => {},
                        .completes_dropping => {
                            try self.emitHit(
                                tree.firstToken(target),
                                "switch_arm",
                                "switch_arm: switch arm in error handler completes without returning an error",
                            );
                            all_term = false;
                        },
                        .already_reported => {
                            all_term = false;
                        },
                    }
                }
                return if (all_term) .terminates_error else .already_reported;
            },
            .block_two, .block_two_semicolon, .block, .block_semicolon => {
                var bbuf: [2]Ast.Node.Index = undefined;
                const stmts = tree.blockStatements(&bbuf, cur) orelse &.{};
                if (stmts.len == 0) return .completes_dropping;

                var blk_label = active_block_label;
                var blk_in_return = active_block_in_return;
                var pushed_inner = false;
                if (blockLabelToken(tree, cur)) |ltok| {
                    const lnm = try ast.decodeIdent(scratch, tree.tokenSlice(ltok));
                    if (active_block_label == null) {
                        blk_label = lnm;
                        blk_in_return = expr_in_return;
                    } else {
                        try self.inner_labels.append(scratch, lnm);
                        pushed_inner = true;
                    }
                }
                defer if (pushed_inner) {
                    _ = self.inner_labels.pop();
                };

                for (stmts[0 .. stmts.len - 1]) |stmt| {
                    const flow = try self.scanStmtEscapes(stmt, blk_label, blk_in_return, inner_loop_depth, hit_kind);
                    switch (flow) {
                        .falls_through => {},
                        .terminates_error => return .terminates_error,
                        .already_reported => return .already_reported,
                    }
                }
                return self.checkOutcome(stmts[stmts.len - 1], false, blk_label, blk_in_return, inner_loop_depth, hit_kind);
            },
            .if_simple, .@"if" => {
                const fi = tree.fullIf(cur).?;
                _ = try self.scanExprEscapes(fi.ast.cond_expr, active_block_label, active_block_in_return, inner_loop_depth, hit_kind);
                const then_res = try self.checkOutcome(fi.ast.then_expr, expr_in_return, active_block_label, active_block_in_return, inner_loop_depth, hit_kind);
                if (fi.ast.else_expr.unwrap()) |else_node| {
                    if (fi.error_token != null) {
                        // Error-union `if`: its `else |err|` is checked independently by the main walk.
                        return then_res;
                    }
                    const else_res = try self.checkOutcome(else_node, expr_in_return, active_block_label, active_block_in_return, inner_loop_depth, hit_kind);
                    if (then_res == .terminates_error and else_res == .terminates_error) return .terminates_error;
                    if (then_res != .completes_dropping and else_res != .completes_dropping) return .already_reported;
                    if (then_res == .completes_dropping and else_res == .already_reported) {
                        const msg = try std.fmt.allocPrint(self.walker.allocator, "{s}: branch in error handler completes without returning an error", .{hit_kind});
                        defer self.walker.allocator.free(msg);
                        try self.emitHit(tree.firstToken(fi.ast.then_expr), hit_kind, msg);
                        return .already_reported;
                    }
                    if (else_res == .completes_dropping and then_res == .already_reported) {
                        const msg = try std.fmt.allocPrint(self.walker.allocator, "{s}: else branch in error handler completes without returning an error", .{hit_kind});
                        defer self.walker.allocator.free(msg);
                        try self.emitHit(tree.firstToken(else_node), hit_kind, msg);
                        return .already_reported;
                    }
                    return .completes_dropping;
                }
                if (then_res == .already_reported) return .already_reported;
                // `if` without `else` can always fall through when the condition is false.
                return .completes_dropping;
            },
            else => {
                _ = try self.scanExprEscapes(cur, active_block_label, active_block_in_return, inner_loop_depth, hit_kind);
                return .completes_dropping;
            },
        }
    }

    fn scanStmtEscapes(
        self: *HandlerChecker,
        node: Ast.Node.Index,
        active_block_label: ?[]const u8,
        active_block_in_return: bool,
        inner_loop_depth: u32,
        hit_kind: []const u8,
    ) anyerror!StmtFlow {
        const tree = self.walker.tree;
        const scratch = self.walker.scratch;
        const cur = ast.unwrapNameExpr(tree, node);

        switch (tree.nodeTag(cur)) {
            .@"return" => {
                const res = try self.checkOutcome(cur, false, active_block_label, active_block_in_return, inner_loop_depth, hit_kind);
                return switch (res) {
                    .terminates_error => .terminates_error,
                    .already_reported => .already_reported,
                    .completes_dropping => unreachable,
                };
            },
            .@"continue" => {
                const tok = tree.nodeMainToken(cur);
                const opt_label = tree.nodeData(cur).opt_token_and_opt_node[0].unwrap();
                if (opt_label) |ltok| {
                    const lnm = try ast.decodeIdent(scratch, tree.tokenSlice(ltok));
                    if (self.hasInnerLabel(lnm)) return .falls_through;
                } else if (inner_loop_depth > 0) {
                    return .falls_through;
                }
                const msg = try std.fmt.allocPrint(self.walker.allocator, "{s}: continue drops handled error", .{hit_kind});
                defer self.walker.allocator.free(msg);
                try self.emitHit(tok, hit_kind, msg);
                return .already_reported;
            },
            .@"break" => {
                const tok = tree.nodeMainToken(cur);
                const pair = tree.nodeData(cur).opt_token_and_opt_node;
                const opt_label = pair[0].unwrap();
                const opt_val = pair[1].unwrap();
                if (opt_label) |ltok| {
                    const lnm = try ast.decodeIdent(scratch, tree.tokenSlice(ltok));
                    if (active_block_label) |abl| {
                        if (std.mem.eql(u8, lnm, abl)) {
                            if (active_block_in_return and opt_val != null) {
                                const res = try self.checkOutcome(opt_val.?, true, null, false, inner_loop_depth, hit_kind);
                                if (res == .completes_dropping) {
                                    const msg = try std.fmt.allocPrint(self.walker.allocator, "{s}: break from handler block with non-error value drops handled error", .{hit_kind});
                                    defer self.walker.allocator.free(msg);
                                    try self.emitHit(tok, hit_kind, msg);
                                    return .already_reported;
                                }
                                return if (res == .terminates_error) .terminates_error else .already_reported;
                            }
                            const msg = try std.fmt.allocPrint(self.walker.allocator, "{s}: break from handler block drops handled error", .{hit_kind});
                            defer self.walker.allocator.free(msg);
                            try self.emitHit(tok, hit_kind, msg);
                            return .already_reported;
                        }
                    }
                    if (self.hasInnerLabel(lnm)) {
                        if (opt_val) |v| {
                            _ = try self.scanExprEscapes(v, active_block_label, active_block_in_return, inner_loop_depth, hit_kind);
                        }
                        return .falls_through;
                    }
                } else if (inner_loop_depth > 0) {
                    if (opt_val) |v| {
                        _ = try self.scanExprEscapes(v, active_block_label, active_block_in_return, inner_loop_depth, hit_kind);
                    }
                    return .falls_through;
                }
                const msg = try std.fmt.allocPrint(self.walker.allocator, "{s}: break drops handled error", .{hit_kind});
                defer self.walker.allocator.free(msg);
                try self.emitHit(tok, hit_kind, msg);
                return .already_reported;
            },
            .block_two, .block_two_semicolon, .block, .block_semicolon => {
                var bbuf: [2]Ast.Node.Index = undefined;
                const stmts = tree.blockStatements(&bbuf, cur) orelse &.{};
                var pushed = false;
                if (blockLabelToken(tree, cur)) |ltok| {
                    const lnm = try ast.decodeIdent(scratch, tree.tokenSlice(ltok));
                    try self.inner_labels.append(scratch, lnm);
                    pushed = true;
                }
                defer if (pushed) {
                    _ = self.inner_labels.pop();
                };
                for (stmts) |s| {
                    const f = try self.scanStmtEscapes(s, active_block_label, active_block_in_return, inner_loop_depth, hit_kind);
                    if (f != .falls_through) return f;
                }
                return .falls_through;
            },
            .if_simple, .@"if" => {
                const fi = tree.fullIf(cur).?;
                _ = try self.scanExprEscapes(fi.ast.cond_expr, active_block_label, active_block_in_return, inner_loop_depth, hit_kind);
                const tf = try self.scanStmtEscapes(fi.ast.then_expr, active_block_label, active_block_in_return, inner_loop_depth, hit_kind);
                if (fi.ast.else_expr.unwrap()) |else_node| {
                    if (fi.error_token != null) return .falls_through;
                    const ef = try self.scanStmtEscapes(else_node, active_block_label, active_block_in_return, inner_loop_depth, hit_kind);
                    if (tf != .falls_through and ef != .falls_through) {
                        return if (tf == .terminates_error and ef == .terminates_error) .terminates_error else .already_reported;
                    }
                }
                return .falls_through;
            },
            .@"switch", .switch_comma => {
                const sw = tree.fullSwitch(cur).?;
                _ = try self.scanExprEscapes(sw.ast.condition, active_block_label, active_block_in_return, inner_loop_depth, hit_kind);
                var all_term = sw.ast.cases.len > 0;
                var all_err = sw.ast.cases.len > 0;
                for (sw.ast.cases) |case_node| {
                    const sc = tree.fullSwitchCase(case_node).?;
                    const af = try self.scanStmtEscapes(sc.ast.target_expr, active_block_label, active_block_in_return, inner_loop_depth, hit_kind);
                    if (af == .falls_through) {
                        all_term = false;
                        all_err = false;
                    } else if (af != .terminates_error) {
                        all_err = false;
                    }
                }
                if (all_err) return .terminates_error;
                if (all_term) return .already_reported;
                return .falls_through;
            },
            .while_simple, .while_cont, .@"while" => {
                const w = tree.fullWhile(cur).?;
                var pushed = false;
                if (w.label_token) |ltok| {
                    const lnm = try ast.decodeIdent(scratch, tree.tokenSlice(ltok));
                    try self.inner_labels.append(scratch, lnm);
                    pushed = true;
                }
                defer if (pushed) {
                    _ = self.inner_labels.pop();
                };
                _ = try self.scanExprEscapes(w.ast.cond_expr, active_block_label, active_block_in_return, inner_loop_depth, hit_kind);
                if (w.ast.cont_expr.unwrap()) |c| {
                    _ = try self.scanExprEscapes(c, active_block_label, active_block_in_return, inner_loop_depth + 1, hit_kind);
                }
                _ = try self.scanStmtEscapes(w.ast.then_expr, active_block_label, active_block_in_return, inner_loop_depth + 1, hit_kind);
                if (w.ast.else_expr.unwrap()) |e| {
                    if (w.error_token == null) {
                        _ = try self.scanStmtEscapes(e, active_block_label, active_block_in_return, inner_loop_depth, hit_kind);
                    }
                }
                return .falls_through;
            },
            .for_simple, .@"for" => {
                const f = tree.fullFor(cur).?;
                var pushed = false;
                if (f.label_token) |ltok| {
                    const lnm = try ast.decodeIdent(scratch, tree.tokenSlice(ltok));
                    try self.inner_labels.append(scratch, lnm);
                    pushed = true;
                }
                defer if (pushed) {
                    _ = self.inner_labels.pop();
                };
                for (f.ast.inputs) |inp| {
                    _ = try self.scanExprEscapes(inp, active_block_label, active_block_in_return, inner_loop_depth, hit_kind);
                }
                _ = try self.scanStmtEscapes(f.ast.then_expr, active_block_label, active_block_in_return, inner_loop_depth + 1, hit_kind);
                if (f.ast.else_expr.unwrap()) |e| {
                    _ = try self.scanStmtEscapes(e, active_block_label, active_block_in_return, inner_loop_depth, hit_kind);
                }
                return .falls_through;
            },
            else => {
                _ = try self.scanExprEscapes(cur, active_block_label, active_block_in_return, inner_loop_depth, hit_kind);
                return .falls_through;
            },
        }
    }

    fn scanExprEscapes(
        self: *HandlerChecker,
        node: Ast.Node.Index,
        active_block_label: ?[]const u8,
        active_block_in_return: bool,
        inner_loop_depth: u32,
        hit_kind: []const u8,
    ) anyerror!void {
        const tree = self.walker.tree;
        const scratch = self.walker.scratch;

        switch (tree.nodeTag(node)) {
            // Do not cross into nested function or container declarations.
            .fn_decl,
            .fn_proto_simple,
            .fn_proto_multi,
            .fn_proto_one,
            .fn_proto,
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
            => return,
            // Nested `catch` RHS is checked independently by the main walk; scan only LHS.
            .@"catch" => {
                const pair = tree.nodeData(node).node_and_node;
                try self.scanExprEscapes(pair[0], active_block_label, active_block_in_return, inner_loop_depth, hit_kind);
                return;
            },
            .@"return",
            .@"break",
            .@"continue",
            .block_two,
            .block_two_semicolon,
            .block,
            .block_semicolon,
            .if_simple,
            .@"if",
            .@"switch",
            .switch_comma,
            .while_simple,
            .while_cont,
            .@"while",
            .for_simple,
            .@"for",
            => {
                _ = try self.scanStmtEscapes(node, active_block_label, active_block_in_return, inner_loop_depth, hit_kind);
                return;
            },
            else => {},
        }

        var child_buf: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
        defer child_buf.deinit(scratch);
        const kids = try ast.children(tree, node, &child_buf, scratch);
        for (kids) |kid| {
            try self.scanExprEscapes(kid, active_block_label, active_block_in_return, inner_loop_depth, hit_kind);
        }
    }
};
