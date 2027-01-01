// SPDX-License-Identifier: Apache-2.0
//! AST-based rule engine for `tools/zigcheck/`.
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
const ep1 = @import("ep1.zig");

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
    for (spec.contains) |part| {
        const at = if (spec.ignore_case) std.ascii.findIgnoreCase(decoded, part) else std.mem.indexOf(u8, decoded, part);
        if (at != null) return true;
    }
    return false;
}

/// Returns true iff `tok` (e.g. `page_size_min` inside `std.heap.page_size_min`) is used strictly
/// inside an `align(...)` specifier or a `.fromByteUnits(...)` / `Alignment.fromByteUnits(...)` call.
fn isInAlignOrFromByteUnits(tree: *const Ast, pm: *const ast.ParentMap, tok: Ast.TokenIndex) bool {
    var cur = pm.tok_node[tok].unwrap() orelse return false;
    while (true) {
        const parent = pm.parents[@backingInt(cur)].unwrap() orelse return false;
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

/// The row's path prefixes: its scope entries, then the `exempt_prefixes` of an extern gate. Each must match a file.
fn rowPathEntryCount(row: root.Row) usize {
    return row.scope.len + switch (row.rule) {
        .extern_gate => |spec| spec.exempt_prefixes.len,
        else => 0,
    };
}

fn rowPathEntryAt(row: root.Row, idx: usize) []const u8 {
    if (idx < row.scope.len) return row.scope[idx];
    return row.rule.extern_gate.exempt_prefixes[idx - row.scope.len];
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
    /// Per row: one flag per path entry (`rowPathEntryAt`).
    path_entry_seen: [][]bool,
    /// Each path entry must match a file, not only one entry of the row. Tree runs set it; a check of a few
    /// in-memory sources cannot match every entry.
    each_path_entry: bool = false,
    owner_seen: [][]bool,
    rule_decl_seen: [][]bool,
    extra_owner_seen: [][]bool,
    extern_owner_hits: [][]u32,
    allow_hits: [][]u32,
    /// Per row: one flag per name, over all `except` entries in order.
    except_seen: [][]bool,
    computed_hits: []u32,
    ep1_state: ep1.State,

    pub fn init(
        allocator: std.mem.Allocator,
        rows: []const root.Row,
        computed_allow: []const root.Allow,
    ) !RunState {
        const path_entry_seen = try allocator.alloc([]bool, rows.len);
        errdefer allocator.free(path_entry_seen);
        var init_path_entries: usize = 0;
        errdefer for (path_entry_seen[0..init_path_entries]) |s| allocator.free(s);
        for (rows, 0..) |row, i| {
            path_entry_seen[i] = try allocator.alloc(bool, rowPathEntryCount(row));
            @memset(path_entry_seen[i], false);
            init_path_entries += 1;
        }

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

        const except_seen = try allocator.alloc([]bool, rows.len);
        errdefer allocator.free(except_seen);
        var init_excepts: usize = 0;
        errdefer for (except_seen[0..init_excepts]) |s| allocator.free(s);
        for (rows, 0..) |row, i| {
            var names: usize = 0;
            for (row.except) |e| names += e.names.len;
            except_seen[i] = try allocator.alloc(bool, names);
            @memset(except_seen[i], false);
            init_excepts += 1;
        }

        const computed_hits = try allocator.alloc(u32, computed_allow.len);
        errdefer allocator.free(computed_hits);
        @memset(computed_hits, 0);

        var ep1_state = try ep1.State.init(allocator, rows.len);
        errdefer ep1_state.deinit(allocator);

        return .{
            .path_entry_seen = path_entry_seen,
            .owner_seen = owner_seen,
            .rule_decl_seen = rule_decl_seen,
            .extra_owner_seen = extra_owner_seen,
            .extern_owner_hits = extern_owner_hits,
            .allow_hits = allow_hits,
            .except_seen = except_seen,
            .computed_hits = computed_hits,
            .ep1_state = ep1_state,
        };
    }

    pub fn deinit(self: *RunState, allocator: std.mem.Allocator) void {
        for (self.path_entry_seen) |s| allocator.free(s);
        allocator.free(self.path_entry_seen);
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
        for (self.except_seen) |s| allocator.free(s);
        allocator.free(self.except_seen);
        allocator.free(self.computed_hits);
        self.ep1_state.deinit(allocator);
    }

    /// Emits `ZC-SCOPE` for an empty scope, a path entry that matched no file, unseen owners, or unseen rule
    /// target decls (preventing `forbid_names_in_decls` and `no_self_after_rmw` from failing open on
    /// renames), and `ZC-STALE` for allowlist entries whose hit count fell below `count`.
    pub fn finalize(
        self: *RunState,
        allocator: std.mem.Allocator,
        rows: []const root.Row,
        computed_allow: []const root.Allow,
        report: *root.Report,
    ) !void {
        for (rows, 0..) |row, ri| {
            const scope_path = if (row.scope.len > 0 and row.scope[0].len > 0) row.scope[0] else ".";
            if (row.scope.len == 0) {
                const msg = try std.fmt.allocPrint(allocator, "row '{s}' has no scope entry", .{row.id});
                defer allocator.free(msg);
                try report.addFinding(allocator, scope_path, 1, 1, "ZC-SCOPE", msg, "");
            }
            if (!self.each_path_entry) {
                if (row.scope.len > 0 and std.mem.indexOfScalar(bool, self.path_entry_seen[ri][0..row.scope.len], true) == null) {
                    const msg = try std.fmt.allocPrint(allocator, "row '{s}' scope matched zero files", .{row.id});
                    defer allocator.free(msg);
                    try report.addFinding(allocator, scope_path, 1, 1, "ZC-SCOPE", msg, "");
                }
            } else for (self.path_entry_seen[ri], 0..) |seen, ei| {
                if (seen) continue;
                const entry = rowPathEntryAt(row, ei);
                const field = if (ei < row.scope.len) "scope" else "exempt_prefixes";
                const msg = try std.fmt.allocPrint(allocator, "row '{s}' {s} entry '{s}' matched zero files", .{ row.id, field, entry });
                defer allocator.free(msg);
                try report.addFinding(allocator, if (entry.len > 0) entry else ".", 1, 1, "ZC-SCOPE", msg, "");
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
                        if (orow.plg_row_id) |plg_id| {
                            var found_plg: ?root.Row = null;
                            for (rows) |r| {
                                if (std.mem.eql(u8, r.id, plg_id)) {
                                    found_plg = r;
                                    break;
                                }
                            }
                            if (found_plg) |plg_row| {
                                const is_name_row = switch (plg_row.rule) {
                                    .names_only_in_owners => true,
                                    else => false,
                                };
                                if (!is_name_row) {
                                    const msg = try std.fmt.allocPrint(
                                        allocator,
                                        "extern owner row for '{s}' references non-name row '{s}'",
                                        .{ orow.path, plg_id },
                                    );
                                    defer allocator.free(msg);
                                    try report.addFinding(allocator, orow.path, 1, 1, row.id, msg, orow.decl);
                                } else if (!externOwnerMatchesPlgRow(orow, plg_row)) {
                                    const msg = try std.fmt.allocPrint(
                                        allocator,
                                        "extern owner row for '{s}' is not listed in owners of '{s}'",
                                        .{ orow.path, plg_id },
                                    );
                                    defer allocator.free(msg);
                                    try report.addFinding(allocator, orow.path, 1, 1, row.id, msg, orow.decl);
                                }
                            } else {
                                const msg = try std.fmt.allocPrint(
                                    allocator,
                                    "extern owner row for '{s}' references unknown row '{s}'",
                                    .{ orow.path, plg_id },
                                );
                                defer allocator.free(msg);
                                try report.addFinding(allocator, orow.path, 1, 1, row.id, msg, orow.decl);
                            }
                        }
                        if (self.extern_owner_hits[ri][oi] == 0) {
                            const label = orow.plg_row_id orelse if (orow.decl.len > 0) orow.decl else "prefixes";
                            const msg = try std.fmt.allocPrint(
                                allocator,
                                "row '{s}' extern owner row for '{s}' ({s}) has 0 hits",
                                .{ row.id, orow.path, label },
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
            var name_i: usize = 0;
            for (row.except) |e| for (e.names) |name| {
                defer name_i += 1;
                if (self.except_seen[ri][name_i]) continue;
                const msg = try std.fmt.allocPrint(allocator, "row '{s}' exception for '{s}' has no hit", .{ row.id, name });
                defer allocator.free(msg);
                try report.addFinding(allocator, e.path, 1, 1, "ZC-STALE", msg, "");
            };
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
        try ep1.finalize(allocator, rows, &self.ep1_state, report, null);
    }
};

const pathInScope = root.pathInScope;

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
    has_no_self_after_rmw_rule: bool = false,
    has_untrusted_git_rule: bool = false,
    has_receiver_calls_rule: bool = false,
    has_literal_arg_rule: bool = false,
    has_std_path_gate_rule: bool = false,
    has_extern_gate_rule: bool = false,
    has_import_member_gate_rule: bool = false,
    has_no_inline_asm_rule: bool = false,
    has_no_error_dropping_handlers_rule: bool = false,
    has_no_method_on_call_result_rule: bool = false,
    has_no_ptr_field_access_on_abi_types_rule: bool = false,
    has_no_raw_mul_in_len_guard_rule: bool = false,
    has_no_literal_launch_size_rule: bool = false,
    has_no_call_with_arg_rule: bool = false,
    has_no_unrecorded_neg_one_return_rule: bool = false,
    has_no_offset_to_unsigned_index_rule: bool = false,
    has_no_try_in_assigned_literal_rule: bool = false,
    has_decl_owners: bool = false,
    decl_stack: std.ArrayListUnmanaged([]const u8) = .empty,
    frame_stack: std.ArrayListUnmanaged(FrameAction) = .empty,
    in_test: bool = false,
    // Per-token context tables populated when `needsTokenTables() == true`.
    decl_names: std.ArrayListUnmanaged([]const u8) = .empty,
    tok_decl_id: []u32 = &.{},
    tok_in_test: []bool = &.{},
    // Collected for `no_self_after_rmw` when `has_no_self_after_rmw_rule == true`.
    all_fns: std.ArrayListUnmanaged(PubFnDecl) = .empty,

    fn needsTokenTables(self: *const Walker) bool {
        return self.has_name_rule or self.has_untrusted_git_rule or self.has_receiver_calls_rule or self.has_literal_arg_rule or self.has_std_path_gate_rule or self.has_extern_gate_rule or self.has_import_member_gate_rule or self.has_no_inline_asm_rule or self.has_no_error_dropping_handlers_rule or self.has_no_method_on_call_result_rule or self.has_no_ptr_field_access_on_abi_types_rule or self.has_no_raw_mul_in_len_guard_rule or self.has_no_literal_launch_size_rule or self.has_no_call_with_arg_rule or self.has_no_unrecorded_neg_one_return_rule or self.has_no_offset_to_unsigned_index_rule or self.has_no_try_in_assigned_literal_rule;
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

    fn isExcepted(self: *Walker, row_i: usize, hit_name: ?[]const u8) bool {
        const got = hit_name orelse return false;
        var name_i: usize = 0;
        for (self.rows[row_i].except) |e| for (e.names) |name| {
            defer name_i += 1;
            if (sitePathMatches(self.rel_path, e.path) and declMatches(got, name)) {
                self.state.except_seen[row_i][name_i] = true;
                return true;
            }
        };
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
        if (self.consumeAllow(row_i, cur_decl, hit_name) or self.isExcepted(row_i, hit_name)) return;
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
                const is_file_scope = self.decl_stack.items.len == 0;
                if (fp.name_token) |ntok| {
                    const fn_name = try ast.decodeIdent(self.allocator, tree.tokenSlice(ntok));
                    defer self.allocator.free(fn_name);
                    try self.pushDecl(fn_name, node);
                    action.pop_decl = true;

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
                            else => {},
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
                                else => {},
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

    fn isMethodCallToken(tree: *const Ast, tok: Ast.TokenIndex) bool {
        const tag = tree.tokenTag(tok);
        if (tag == .string_literal) {
            var next = tok + 1;
            if (next < tree.tokens.len and tree.tokenTag(next) == .comma) next += 1;
            return next + 1 < tree.tokens.len and tree.tokenTag(next) == .r_paren and tree.tokenTag(next + 1) == .l_paren;
        }
        return tok > 0 and tok + 1 < tree.tokens.len and
            tree.tokenTag(tok - 1) == .period and
            tree.tokenTag(tok + 1) == .l_paren;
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
                        const hit_name = blk: {
                            if (!spec.fn_decls_only or (nt.tok > 0 and self.tree.tokenTag(nt.tok - 1) == .keyword_fn)) {
                                if (matchersMatch(spec.names, nt.name) and !matchersMatch(spec.exclude, nt.name)) {
                                    break :blk true;
                                }
                            }
                            if (spec.method_calls.len > 0 and listContains(spec.method_calls, nt.name) and isMethodCallToken(self.tree, nt.tok)) {
                                break :blk true;
                            }
                            break :blk false;
                        };
                        if (hit_name) {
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
                    else => {},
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

                            if (ctx.walker.isExcepted(ctx.row_i, full_with_std)) return true;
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

    fn startsWithAnyPrefix(name: []const u8, prefixes: []const []const u8) bool {
        for (prefixes) |p| {
            if (std.mem.startsWith(u8, name, p)) return true;
        }
        return false;
    }

    fn isEnclosingVarDeclPub(
        scratch: std.mem.Allocator,
        tree: *const Ast,
        pm: *const ast.ParentMap,
        node: Ast.Node.Index,
        target_decl: []const u8,
    ) !bool {
        var cur = node;
        while (pm.parents[@backingInt(cur)].unwrap()) |p| {
            if (isVarDeclTag(tree.nodeTag(p))) {
                if (tree.fullVarDecl(p)) |vd| {
                    const name_tok = vd.ast.mut_token + 1;
                    const nm = try ast.decodeIdent(scratch, tree.tokenSlice(name_tok));
                    if (std.mem.eql(u8, nm, target_decl)) {
                        return vd.visib_token != null and tree.tokenTag(vd.visib_token.?) == .keyword_pub;
                    }
                }
            }
            cur = p;
        }
        return false;
    }

    const ExternAdmitKind = enum {
        ignored,
        owner_row,
        allow_row,
        rejected,
    };

    fn checkExternSymbol(
        self: *Walker,
        row_i: usize,
        spec: root.ExternGate,
        pm: *const ast.ParentMap,
        node: Ast.Node.Index,
        tok: Ast.TokenIndex,
        cur_decl: []const u8,
        sym_name: []const u8,
        is_pub: bool,
    ) !ExternAdmitKind {
        if (spec.match_prefixes.len > 0 and !startsWithAnyPrefix(sym_name, spec.match_prefixes)) return .ignored;

        for (spec.owner_rows, 0..) |orow, oi| {
            if (!sitePathMatches(self.rel_path, orow.path)) continue;
            if (orow.decl.len > 0 and !declMatches(cur_decl, orow.decl)) continue;

            const name_matched = if (orow.plg_row_id) |plg_id| blk: {
                const plg_ri = self.findRowIndexById(plg_id) orelse {
                    const msg = try std.fmt.allocPrint(
                        self.allocator,
                        "extern owner row for '{s}' references unknown row '{s}'",
                        .{ orow.path, plg_id },
                    );
                    defer self.allocator.free(msg);
                    try self.emitUnallowableHit(row_i, tok, cur_decl, msg);
                    return .rejected;
                };
                const plg_spec = switch (self.rows[plg_ri].rule) {
                    .names_only_in_owners => |ns| ns,
                    else => {
                        const msg = try std.fmt.allocPrint(
                            self.allocator,
                            "extern owner row for '{s}' references non-name row '{s}'",
                            .{ orow.path, plg_id },
                        );
                        defer self.allocator.free(msg);
                        try self.emitUnallowableHit(row_i, tok, cur_decl, msg);
                        return .rejected;
                    },
                };
                if (!externOwnerMatchesPlgRow(orow, self.rows[plg_ri])) {
                    const msg = try std.fmt.allocPrint(
                        self.allocator,
                        "extern owner row for '{s}' is not listed in owners of '{s}'",
                        .{ orow.path, plg_id },
                    );
                    defer self.allocator.free(msg);
                    try self.emitUnallowableHit(row_i, tok, cur_decl, msg);
                    return .rejected;
                }
                break :blk matchersMatch(plg_spec.names, sym_name) and !matchersMatch(plg_spec.exclude, sym_name);
            } else startsWithAnyPrefix(sym_name, orow.prefixes);

            if (name_matched) {
                if (is_pub and !orow.allow_pub) {
                    const msg = try std.fmt.allocPrint(
                        self.allocator,
                        "extern symbol '{s}' in owner '{s}' may not be 'pub' (B2)",
                        .{ sym_name, orow.path },
                    );
                    defer self.allocator.free(msg);
                    try self.emitUnallowableHit(row_i, tok, cur_decl, msg);
                    return .rejected;
                }
                if (orow.forbid_pub_container and orow.decl.len > 0) {
                    if (try isEnclosingVarDeclPub(self.scratch, self.tree, pm, node, orow.decl)) {
                        const msg = try std.fmt.allocPrint(
                            self.allocator,
                            "extern owner container '{s}' in '{s}' must not be 'pub'",
                            .{ orow.decl, orow.path },
                        );
                        defer self.allocator.free(msg);
                        try self.emitUnallowableHit(row_i, tok, cur_decl, msg);
                        return .rejected;
                    }
                }
                self.state.extern_owner_hits[row_i][oi] += 1;
                return .owner_row;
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
            return .rejected;
        }
        if (self.consumeNamedAllow(row_i, cur_decl, sym_name)) return .allow_row;
        const msg = try std.fmt.allocPrint(
            self.allocator,
            "unallowlisted extern symbol '{s}'",
            .{sym_name},
        );
        defer self.allocator.free(msg);
        try self.emitUnallowableHit(row_i, tok, cur_decl, msg);
        return .rejected;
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

            var rowed_decls: std.ArrayList([]const u8) = .empty;
            var guarded_containers: std.ArrayList([]const u8) = .empty;

            const Ctx = struct {
                walker: *Walker,
                row_i: usize,
                include_tests: bool,
                spec: root.ExternGate,
                pm: *const ast.ParentMap,
                rowed_decls: *std.ArrayList([]const u8),
                guarded_containers: *std.ArrayList([]const u8),

                fn recordRowedExternDecl(
                    self_ctx: *@This(),
                    node: Ast.Node.Index,
                    tok: Ast.TokenIndex,
                    cur_decl: []const u8,
                    sym_name: []const u8,
                ) !void {
                    var cur = node;
                    var unbound_container = false;
                    while (self_ctx.pm.parents[@backingInt(cur)].unwrap()) |p| {
                        const tag = self_ctx.walker.tree.nodeTag(p);
                        if (tag == .root) {
                            if (unbound_container) {
                                const msg = try std.fmt.allocPrint(
                                    self_ctx.walker.allocator,
                                    "rowed extern symbol '{s}' must not live inside an anonymous container",
                                    .{sym_name},
                                );
                                defer self_ctx.walker.allocator.free(msg);
                                try self_ctx.walker.emitUnallowableHit(self_ctx.row_i, tok, cur_decl, msg);
                                return;
                            }
                            break;
                        }
                        if (isContainerNodeTag(tag)) {
                            unbound_container = true;
                        } else if (isVarDeclTag(tag)) {
                            if (self_ctx.walker.tree.fullVarDecl(p)) |vd| {
                                if (vd.visib_token != null and self_ctx.walker.tree.tokenTag(vd.visib_token.?) == .keyword_pub) {
                                    const msg = try std.fmt.allocPrint(
                                        self_ctx.walker.allocator,
                                        "rowed extern symbol '{s}' must not live inside a 'pub' container",
                                        .{sym_name},
                                    );
                                    defer self_ctx.walker.allocator.free(msg);
                                    try self_ctx.walker.emitUnallowableHit(self_ctx.row_i, tok, cur_decl, msg);
                                    return;
                                }
                                if (unbound_container) {
                                    const name_tok = vd.ast.mut_token + 1;
                                    const cnm = try ast.decodeIdent(self_ctx.walker.scratch, self_ctx.walker.tree.tokenSlice(name_tok));
                                    if (!listContains(self_ctx.guarded_containers.items, cnm)) {
                                        try self_ctx.guarded_containers.append(self_ctx.walker.scratch, cnm);
                                    }
                                    unbound_container = false;
                                }
                            }
                        } else if (unbound_container) {
                            switch (tag) {
                                .@"return",
                                .fn_decl,
                                .assign,
                                .call,
                                .call_comma,
                                .call_one,
                                .call_one_comma,
                                .struct_init,
                                .struct_init_comma,
                                .struct_init_dot,
                                .struct_init_dot_comma,
                                .struct_init_dot_two,
                                .struct_init_dot_two_comma,
                                .struct_init_one,
                                .struct_init_one_comma,
                                .array_init,
                                .array_init_comma,
                                .array_init_dot,
                                .array_init_dot_comma,
                                .array_init_dot_two,
                                .array_init_dot_two_comma,
                                .array_init_one,
                                .array_init_one_comma,
                                => {
                                    const msg = try std.fmt.allocPrint(
                                        self_ctx.walker.allocator,
                                        "rowed extern symbol '{s}' must not live inside an anonymous or escaped container",
                                        .{sym_name},
                                    );
                                    defer self_ctx.walker.allocator.free(msg);
                                    try self_ctx.walker.emitUnallowableHit(self_ctx.row_i, tok, cur_decl, msg);
                                    return;
                                },
                                else => {},
                            }
                        }
                        cur = p;
                    }
                    if (!listContains(self_ctx.rowed_decls.items, sym_name)) {
                        try self_ctx.rowed_decls.append(self_ctx.walker.scratch, sym_name);
                    }
                }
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
                            const admit = try ctx.walker.checkExternSymbol(ctx.row_i, ctx.spec, ctx.pm, node, name_tok, cur_decl, sym_name, is_pub);
                            if (admit == .allow_row) {
                                try ctx.recordRowedExternDecl(node, name_tok, cur_decl, sym_name);
                            }
                        },
                        .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
                            const vd = tree.fullVarDecl(node) orelse return true;
                            const ext_tok = vd.extern_export_token orelse return true;
                            if (tree.tokenTag(ext_tok) != .keyword_extern) return true;
                            const is_pub = vd.visib_token != null and tree.tokenTag(vd.visib_token.?) == .keyword_pub;
                            const name_tok = vd.ast.mut_token + 1;
                            const sym_name = try ast.decodeIdent(ctx.walker.scratch, tree.tokenSlice(name_tok));
                            const cur_decl = ctx.walker.tokDecl(name_tok);
                            const admit = try ctx.walker.checkExternSymbol(ctx.row_i, ctx.spec, ctx.pm, node, name_tok, cur_decl, sym_name, is_pub);
                            if (admit == .allow_row) {
                                try ctx.recordRowedExternDecl(node, name_tok, cur_decl, sym_name);
                            }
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
                                    const admit = try ctx.walker.checkExternSymbol(ctx.row_i, ctx.spec, ctx.pm, node, lit.tok, cur_decl, lit.name, is_pub);
                                    if (admit == .allow_row and !isDirectCallCallee(tree, ctx.pm, node, true)) {
                                        const msg = try std.fmt.allocPrint(
                                            ctx.walker.allocator,
                                            "rowed @extern symbol '{s}' must be used directly as a call callee",
                                            .{lit.name},
                                        );
                                        defer ctx.walker.allocator.free(msg);
                                        try ctx.walker.emitUnallowableHit(ctx.row_i, lit.tok, cur_decl, msg);
                                    }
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
                .rowed_decls = &rowed_decls,
                .guarded_containers = &guarded_containers,
            };
            try ast.walk(self.scratch, self.tree, &cctx, Hooks);

            // Second pass (#974): any extern admitted via a named allow row may only be used as a
            // direct callee in its own file, and any private container holding it may only appear
            // as the LHS of direct member access.
            if (rowed_decls.items.len > 0 or guarded_containers.items.len > 0) {
                const UseCtx = struct {
                    walker: *Walker,
                    row_i: usize,
                    include_tests: bool,
                    pm: *const ast.ParentMap,
                    rowed_decls: []const []const u8,
                    guarded_containers: []const []const u8,
                };
                const UseHooks = struct {
                    pub fn enter(ctx: *UseCtx, node: Ast.Node.Index) !bool {
                        const tree = ctx.walker.tree;
                        const main_tok = tree.nodeMainToken(node);
                        if (!ctx.include_tests and ctx.walker.tokInTest(main_tok)) return true;

                        switch (tree.nodeTag(node)) {
                            .identifier => {
                                const nm = try ast.decodeIdent(ctx.walker.scratch, tree.tokenSlice(main_tok));
                                if (listContains(ctx.rowed_decls, nm)) {
                                    if (!isDirectCallCallee(tree, ctx.pm, node, true)) {
                                        const msg = try std.fmt.allocPrint(
                                            ctx.walker.allocator,
                                            "rowed extern symbol '{s}' may only be used as a direct callee",
                                            .{nm},
                                        );
                                        defer ctx.walker.allocator.free(msg);
                                        try ctx.walker.emitUnallowableHit(ctx.row_i, main_tok, ctx.walker.tokDecl(main_tok), msg);
                                    }
                                } else if (listContains(ctx.guarded_containers, nm)) {
                                    if (!isFieldAccessLhs(tree, ctx.pm, node)) {
                                        const msg = try std.fmt.allocPrint(
                                            ctx.walker.allocator,
                                            "container '{s}' holding a rowed extern may only be used for direct member access",
                                            .{nm},
                                        );
                                        defer ctx.walker.allocator.free(msg);
                                        try ctx.walker.emitUnallowableHit(ctx.row_i, main_tok, ctx.walker.tokDecl(main_tok), msg);
                                    }
                                }
                            },
                            .field_access => {
                                const ftok = tree.nodeData(node).node_and_token[1];
                                const fnm = try ast.decodeIdent(ctx.walker.scratch, tree.tokenSlice(ftok));
                                if (listContains(ctx.rowed_decls, fnm)) {
                                    if (!isDirectCallCallee(tree, ctx.pm, node, true)) {
                                        const msg = try std.fmt.allocPrint(
                                            ctx.walker.allocator,
                                            "rowed extern symbol '{s}' may only be used as a direct callee",
                                            .{fnm},
                                        );
                                        defer ctx.walker.allocator.free(msg);
                                        try ctx.walker.emitUnallowableHit(ctx.row_i, ftok, ctx.walker.tokDecl(ftok), msg);
                                    }
                                } else if (listContains(ctx.guarded_containers, fnm)) {
                                    if (!isFieldAccessLhs(tree, ctx.pm, node)) {
                                        const msg = try std.fmt.allocPrint(
                                            ctx.walker.allocator,
                                            "container '{s}' holding a rowed extern may only be used for direct member access",
                                            .{fnm},
                                        );
                                        defer ctx.walker.allocator.free(msg);
                                        try ctx.walker.emitUnallowableHit(ctx.row_i, ftok, ctx.walker.tokDecl(ftok), msg);
                                    }
                                }
                            },
                            .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {
                                if (!std.mem.eql(u8, tree.tokenSlice(main_tok), "@field")) return true;
                                var pbuf: [2]Ast.Node.Index = undefined;
                                const params = tree.builtinCallParams(&pbuf, node) orelse return true;
                                if (params.len < 2) return true;
                                const fnm = (try ast.decodeStringNode(ctx.walker.scratch, tree, ast.unwrapNameExpr(tree, params[1]))) orelse return true;
                                if (listContains(ctx.rowed_decls, fnm)) {
                                    if (!isDirectCallCallee(tree, ctx.pm, node, true)) {
                                        const msg = try std.fmt.allocPrint(
                                            ctx.walker.allocator,
                                            "rowed extern symbol '{s}' may only be used as a direct callee",
                                            .{fnm},
                                        );
                                        defer ctx.walker.allocator.free(msg);
                                        try ctx.walker.emitUnallowableHit(ctx.row_i, main_tok, ctx.walker.tokDecl(main_tok), msg);
                                    }
                                } else if (listContains(ctx.guarded_containers, fnm)) {
                                    if (!isFieldAccessLhs(tree, ctx.pm, node)) {
                                        const msg = try std.fmt.allocPrint(
                                            ctx.walker.allocator,
                                            "container '{s}' holding a rowed extern may only be used for direct member access",
                                            .{fnm},
                                        );
                                        defer ctx.walker.allocator.free(msg);
                                        try ctx.walker.emitUnallowableHit(ctx.row_i, main_tok, ctx.walker.tokDecl(main_tok), msg);
                                    }
                                }
                            },
                            else => {},
                        }
                        return true;
                    }
                };

                var uctx: UseCtx = .{
                    .walker = self,
                    .row_i = ri,
                    .include_tests = row.include_tests,
                    .pm = pm,
                    .rowed_decls = rowed_decls.items,
                    .guarded_containers = guarded_containers.items,
                };
                try ast.walk(self.scratch, self.tree, &uctx, UseHooks);
            }
        }
    }

    fn evalImportMemberGateRules(self: *Walker, pm: *const ast.ParentMap) !void {
        if (!self.has_import_member_gate_rule) return;

        for (self.rows, 0..) |row, ri| {
            const spec = switch (row.rule) {
                .import_member_gate => |s| s,
                else => continue,
            };
            if (!pathInScope(self.rel_path, row.scope)) continue;
            if (self.isOwnedHere(row, "")) continue;

            for (spec.import_modules) |mod_name| {
                const mod_aliases = try analyzeImportAliases(
                    self.scratch,
                    self.tree,
                    pm,
                    self.tok_in_test,
                    row.include_tests,
                    mod_name,
                    false,
                );
                for (mod_aliases.escaped_imports) |esc| {
                    try self.emitUnallowableHit(ri, esc.tok, self.tokDecl(esc.tok), esc.reason);
                }
                for (mod_aliases.shadowed_sites) |sh| {
                    const msg = try std.fmt.allocPrint(
                        self.allocator,
                        "shadowing restricted @import(\"{s}\") alias '{s}' is forbidden",
                        .{ mod_name, sh.name },
                    );
                    defer self.allocator.free(msg);
                    try self.emitUnallowableHit(ri, sh.tok, self.tokDecl(sh.tok), msg);
                }
                if (mod_aliases.alias_names.len == 0 and mod_aliases.direct_import_nodes.len == 0) continue;

                const Ctx = struct {
                    walker: *Walker,
                    row_i: usize,
                    include_tests: bool,
                    spec: root.ImportMemberGate,
                    mod_name: []const u8,
                    mod_aliases: *const ImportAliases,
                    pm: *const ast.ParentMap,

                    fn matchesRecv(self_ctx: *const @This(), recv: Ast.Node.Index) !bool {
                        const u = ast.unwrapParens(self_ctx.walker.tree, recv);
                        return switch (self_ctx.walker.tree.nodeTag(u)) {
                            .identifier => blk: {
                                const nm = try ast.decodeIdent(
                                    self_ctx.walker.scratch,
                                    self_ctx.walker.tree.tokenSlice(self_ctx.walker.tree.nodeMainToken(u)),
                                );
                                break :blk listContains(self_ctx.mod_aliases.alias_names, nm);
                            },
                            .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => blk: {
                                const m = (try importModuleName(self_ctx.walker.scratch, self_ctx.walker.tree, u)) orelse break :blk false;
                                break :blk std.mem.eql(u8, m, self_ctx.mod_name);
                            },
                            else => false,
                        };
                    }

                    fn isCallCallee(self_ctx: *const @This(), n: Ast.Node.Index) bool {
                        const step = parentStripping(self_ctx.walker.tree, self_ctx.pm, n, true) orelse return false;
                        var cbuf: [1]Ast.Node.Index = undefined;
                        if (self_ctx.walker.tree.fullCall(&cbuf, step.parent)) |fc| {
                            return fc.ast.fn_expr == step.child;
                        }
                        return false;
                    }
                };
                const Hooks = struct {
                    pub fn enter(ctx: *Ctx, node: Ast.Node.Index) !bool {
                        const tree = ctx.walker.tree;
                        const main_tok = tree.nodeMainToken(node);
                        if (!ctx.include_tests and ctx.walker.tokInTest(main_tok)) return true;

                        switch (tree.nodeTag(node)) {
                            .identifier => {
                                const nm = try ast.decodeIdent(ctx.walker.scratch, tree.tokenSlice(main_tok));
                                if (!listContains(ctx.mod_aliases.alias_names, nm)) return true;
                                const step = parentStripping(tree, ctx.pm, node, true) orelse {
                                    const msg = try std.fmt.allocPrint(
                                        ctx.walker.allocator,
                                        "restricted @import(\"{s}\") alias '{s}' may not escape member access / @hasDecl / @typeInfo",
                                        .{ ctx.mod_name, nm },
                                    );
                                    defer ctx.walker.allocator.free(msg);
                                    try ctx.walker.emitUnallowableHit(ctx.row_i, main_tok, ctx.walker.tokDecl(main_tok), msg);
                                    return true;
                                };
                                const allowed_pos = switch (tree.nodeTag(step.parent)) {
                                    .field_access => tree.nodeData(step.parent).node_and_token[0] == step.child,
                                    .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => blk: {
                                        const bname = tree.tokenSlice(tree.nodeMainToken(step.parent));
                                        var pbuf: [2]Ast.Node.Index = undefined;
                                        const params = tree.builtinCallParams(&pbuf, step.parent) orelse &.{};
                                        break :blk params.len >= 1 and params[0] == step.child and
                                            (std.mem.eql(u8, bname, "@hasDecl") or
                                                std.mem.eql(u8, bname, "@typeInfo") or
                                                std.mem.eql(u8, bname, "@field"));
                                    },
                                    else => false,
                                };
                                if (!allowed_pos) {
                                    const msg = try std.fmt.allocPrint(
                                        ctx.walker.allocator,
                                        "restricted @import(\"{s}\") alias '{s}' may not escape member access / @hasDecl / @typeInfo",
                                        .{ ctx.mod_name, nm },
                                    );
                                    defer ctx.walker.allocator.free(msg);
                                    try ctx.walker.emitUnallowableHit(ctx.row_i, main_tok, ctx.walker.tokDecl(main_tok), msg);
                                }
                            },
                            .field_access => {
                                const pair = tree.nodeData(node).node_and_token;
                                if (!try ctx.matchesRecv(pair[0])) return true;
                                const field_tok = pair[1];
                                const field_name = try ast.decodeIdent(ctx.walker.scratch, tree.tokenSlice(field_tok));
                                const cur_decl = ctx.walker.tokDecl(field_tok);
                                if (!startsWithAnyPrefix(field_name, ctx.spec.allowed_member_prefixes)) {
                                    const msg = try std.fmt.allocPrint(
                                        ctx.walker.allocator,
                                        "forbidden member '.{s}' on @import(\"{s}\") (types/constants only)",
                                        .{ field_name, ctx.mod_name },
                                    );
                                    defer ctx.walker.allocator.free(msg);
                                    try ctx.walker.emitUnallowableHit(ctx.row_i, field_tok, cur_decl, msg);
                                } else if (ctx.isCallCallee(node)) {
                                    const msg = try std.fmt.allocPrint(
                                        ctx.walker.allocator,
                                        "calling member '.{s}' on @import(\"{s}\") is forbidden",
                                        .{ field_name, ctx.mod_name },
                                    );
                                    defer ctx.walker.allocator.free(msg);
                                    try ctx.walker.emitUnallowableHit(ctx.row_i, field_tok, cur_decl, msg);
                                }
                            },
                            .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {
                                if (!std.mem.eql(u8, tree.tokenSlice(main_tok), "@field")) return true;
                                var pbuf: [2]Ast.Node.Index = undefined;
                                const params = tree.builtinCallParams(&pbuf, node) orelse &.{};
                                if (params.len < 2 or !try ctx.matchesRecv(params[0])) return true;
                                const name_node = ast.unwrapNameExpr(tree, params[1]);
                                const tok = tree.nodeMainToken(name_node);
                                const cur_decl = ctx.walker.tokDecl(tok);
                                if (try ast.decodeStringNode(ctx.walker.scratch, tree, name_node)) |field_name| {
                                    if (!startsWithAnyPrefix(field_name, ctx.spec.allowed_member_prefixes)) {
                                        const msg = try std.fmt.allocPrint(
                                            ctx.walker.allocator,
                                            "forbidden @field(..., \"{s}\") on @import(\"{s}\") (types/constants only)",
                                            .{ field_name, ctx.mod_name },
                                        );
                                        defer ctx.walker.allocator.free(msg);
                                        try ctx.walker.emitUnallowableHit(ctx.row_i, tok, cur_decl, msg);
                                    } else if (ctx.isCallCallee(node)) {
                                        const msg = try std.fmt.allocPrint(
                                            ctx.walker.allocator,
                                            "calling @field(..., \"{s}\") on @import(\"{s}\") is forbidden",
                                            .{ field_name, ctx.mod_name },
                                        );
                                        defer ctx.walker.allocator.free(msg);
                                        try ctx.walker.emitUnallowableHit(ctx.row_i, tok, cur_decl, msg);
                                    }
                                } else {
                                    const msg = try std.fmt.allocPrint(
                                        ctx.walker.allocator,
                                        "non-literal @field on @import(\"{s}\") is forbidden (fail-closed)",
                                        .{ctx.mod_name},
                                    );
                                    defer ctx.walker.allocator.free(msg);
                                    try ctx.walker.emitUnallowableHit(ctx.row_i, tok, cur_decl, msg);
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
                    .mod_name = mod_name,
                    .mod_aliases = &mod_aliases,
                    .pm = pm,
                };
                try ast.walk(self.scratch, self.tree, &cctx, Hooks);
            }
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

    fn evalNoTryInAssignedLiteralRules(self: *Walker) !void {
        if (!self.has_no_try_in_assigned_literal_rule) return;

        for (self.rows, 0..) |row, ri| {
            if (row.rule != .no_try_in_assigned_literal or !pathInScope(self.rel_path, row.scope)) continue;

            const Ctx = struct { walker: *Walker, row_i: usize, include_tests: bool };
            const Hooks = struct {
                pub fn enter(ctx: *Ctx, node: Ast.Node.Index) !bool {
                    const tree = ctx.walker.tree;
                    if (tree.nodeTag(node) != .assign) return true;
                    const lhs, const rhs_raw = tree.nodeData(node).node_and_node;
                    switch (tree.nodeTag(lhs)) {
                        .field_access, .deref => {},
                        else => return true,
                    }
                    const rhs = ast.unwrapParens(tree, rhs_raw);
                    var buf: [2]Ast.Node.Index = undefined;
                    if (tree.fullStructInit(&buf, rhs) == null) return true;
                    const end = tree.lastToken(rhs);
                    var tok = tree.firstToken(rhs);
                    while (tok <= end) : (tok += 1) {
                        // `catch return` and `orelse return` leave the literal half-written as well.
                        switch (tree.tokenTag(tok)) {
                            .keyword_try, .keyword_return => {},
                            else => continue,
                        }
                        if (!ctx.include_tests and ctx.walker.tokInTest(tok)) return true;
                        try ctx.walker.emitRowHitAtDecl(
                            ctx.row_i,
                            tok,
                            ctx.walker.tokDecl(tok),
                            "try",
                            "`try` or `return` inside a literal that is assigned to a field: if it fails, an optional or a union can already be set, and cleanup frees garbage; make the value first",
                        );
                        return true;
                    }
                    return true;
                }
            };
            var cctx: Ctx = .{ .walker = self, .row_i = ri, .include_tests = row.include_tests };
            try ast.walk(self.scratch, self.tree, &cctx, Hooks);
        }
    }

    fn evalNoUnrecordedNegOneReturnRules(self: *Walker) !void {
        if (!self.has_no_unrecorded_neg_one_return_rule) return;

        const is_mlx_zig = std.mem.endsWith(u8, self.rel_path, "quickmlx/src/mlx.zig");
        const in_quickmlx = std.mem.startsWith(u8, self.rel_path, "packages/quickmlx/src/");

        // Collect all `c_int`-returning functions declared in `mlx.zig` by AST return type
        // (zero name-prefix heuristic; excludes `*_free`/`*_free_c` destructors and `fail*` helpers).
        var cint_fns: std.StringHashMapUnmanaged(void) = .empty;
        if (is_mlx_zig) {
            const CollectCtx = struct {
                tree: *const Ast,
                scratch: std.mem.Allocator,
                map: *std.StringHashMapUnmanaged(void),
            };
            const CollectHooks = struct {
                pub fn enter(c: *CollectCtx, node: Ast.Node.Index) !bool {
                    if (c.tree.nodeTag(node) != .fn_decl) return true;
                    var pbuf: [1]Ast.Node.Index = undefined;
                    const proto = c.tree.fullFnProto(&pbuf, node) orelse return true;
                    const name_tok = proto.name_token orelse return true;
                    const name = c.tree.tokenSlice(name_tok);
                    const ret_node = proto.ast.return_type.unwrap() orelse return true;
                    if (c.tree.nodeTag(ret_node) != .identifier) return true;
                    if (!std.mem.eql(u8, c.tree.tokenSlice(c.tree.nodeMainToken(ret_node)), "c_int")) return true;
                    if (std.mem.endsWith(u8, name, "_free") or
                        std.mem.endsWith(u8, name, "_free_c") or
                        std.mem.startsWith(u8, name, "fail")) return true;
                    try c.map.put(c.scratch, name, {});
                    return true;
                }
            };
            var collect_ctx: CollectCtx = .{
                .tree = self.tree,
                .scratch = self.scratch,
                .map = &cint_fns,
            };
            try ast.walk(self.scratch, self.tree, &collect_ctx, CollectHooks);
        }

        for (self.rows, 0..) |row, ri| {
            switch (row.rule) {
                .no_unrecorded_neg_one_return => {},
                else => continue,
            }
            if (!pathInScope(self.rel_path, row.scope)) continue;

            const Ctx = struct {
                walker: *Walker,
                is_mlx_zig: bool,
                in_quickmlx: bool,
                cint_fns: *const std.StringHashMapUnmanaged(void),
                row_i: usize,
                include_tests: bool,

                fn isAllowedCommitDecl(decl: []const u8) bool {
                    return std.mem.eql(u8, decl, "finalizeErrFrame") or
                        std.mem.eql(u8, decl, "latchErrorForTest") or
                        std.mem.eql(u8, decl, "check");
                }

                fn isNegOneExpr(tree: *const Ast, start: Ast.Node.Index) bool {
                    var cur = start;
                    while (true) {
                        switch (tree.nodeTag(cur)) {
                            .grouped_expression => cur = tree.nodeData(cur).node_and_token[0],
                            .@"comptime", .@"nosuspend" => cur = tree.nodeData(cur).node,
                            .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
                                var bbuf: [2]Ast.Node.Index = undefined;
                                const params = tree.builtinCallParams(&bbuf, cur) orelse return false;
                                const bname = tree.tokenSlice(tree.nodeMainToken(cur));
                                if (std.mem.eql(u8, bname, "@as") and params.len == 2) {
                                    cur = params[1];
                                } else if ((std.mem.eql(u8, bname, "@intCast") or std.mem.eql(u8, bname, "@truncate")) and params.len == 1) {
                                    cur = params[0];
                                } else {
                                    return false;
                                }
                            },
                            .negation, .negation_wrap => {
                                var inner = tree.nodeData(cur).node;
                                while (true) {
                                    switch (tree.nodeTag(inner)) {
                                        .grouped_expression => inner = tree.nodeData(inner).node_and_token[0],
                                        .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
                                            var bbuf2: [2]Ast.Node.Index = undefined;
                                            const p2 = tree.builtinCallParams(&bbuf2, inner) orelse return false;
                                            const bn2 = tree.tokenSlice(tree.nodeMainToken(inner));
                                            if (std.mem.eql(u8, bn2, "@as") and p2.len == 2) {
                                                inner = p2[1];
                                            } else return false;
                                        },
                                        else => break,
                                    }
                                }
                                if (tree.nodeTag(inner) != .number_literal) return false;
                                const lit = tree.tokenSlice(tree.nodeMainToken(inner));
                                const v = std.fmt.parseInt(u64, lit, 0) catch return false;
                                return v == 1;
                            },
                            else => return false,
                        }
                    }
                }
            };
            const Hooks = struct {
                pub fn enter(ctx: *Ctx, node: Ast.Node.Index) !bool {
                    const tree = ctx.walker.tree;
                    const main_tok = tree.nodeMainToken(node);
                    if (!ctx.include_tests and ctx.walker.tokInTest(main_tok)) return true;

                    switch (tree.nodeTag(node)) {
                        // Structural check 1b: direct @import of mlx.zig forbidden outside packages/quickmlx/src/api.zig.
                        .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
                            const bname = tree.tokenSlice(main_tok);
                            if (!std.mem.eql(u8, bname, "@import")) return true;
                            var bbuf: [2]Ast.Node.Index = undefined;
                            const params = tree.builtinCallParams(&bbuf, node) orelse return true;
                            if (params.len != 1 or tree.nodeTag(params[0]) != .string_literal) return true;
                            const raw_lit = tree.tokenSlice(tree.nodeMainToken(params[0]));
                            if (raw_lit.len < 2) return true;
                            const path_str = raw_lit[1 .. raw_lit.len - 1];
                            const forbidden_import = std.mem.endsWith(u8, path_str, "quickmlx/src/mlx.zig") or
                                (ctx.in_quickmlx and std.mem.eql(u8, path_str, "mlx.zig"));
                            if (forbidden_import) {
                                const cur_decl = ctx.walker.tokDecl(main_tok);
                                try ctx.walker.emitRowHitAtDecl(
                                    ctx.row_i,
                                    main_tok,
                                    cur_decl,
                                    "@import(mlx.zig)",
                                    "direct @import of mlx.zig bypasses ErrFrame facade; import quickmlx/src/api.zig (ME-1)",
                                );
                            }
                        },
                        // Structural check 2a: no unrecorded `return -1` in packages/quickmlx/src/.
                        .@"return" => {
                            if (!ctx.in_quickmlx) return true;
                            const expr = tree.nodeData(node).opt_node.unwrap() orelse return true;
                            if (Ctx.isNegOneExpr(tree, expr)) {
                                const cur_decl = ctx.walker.tokDecl(main_tok);
                                try ctx.walker.emitRowHitAtDecl(
                                    ctx.row_i,
                                    main_tok,
                                    cur_decl,
                                    "return -1",
                                    "unrecorded `return -1` forbidden; record op+error+shapes via failOp/failOpErr/failErr (ME-1)",
                                );
                            }
                        },
                        // Structural check 2c: no discarded `_ = f(...)` on fallible c_int fns in mlx.zig.
                        .assign => {
                            if (!ctx.is_mlx_zig) return true;
                            const pair = tree.nodeData(node).node_and_node;
                            const lhs = pair[0];
                            if (tree.nodeTag(lhs) != .identifier) return true;
                            if (!std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(lhs)), "_")) return true;
                            var rhs = pair[1];
                            while (tree.nodeTag(rhs) == .grouped_expression) {
                                rhs = tree.nodeData(rhs).node_and_token[0];
                            }
                            switch (tree.nodeTag(rhs)) {
                                .call, .call_comma, .call_one, .call_one_comma => {
                                    var cbuf: [1]Ast.Node.Index = undefined;
                                    const full = tree.fullCall(&cbuf, rhs) orelse return true;
                                    if (tree.nodeTag(full.ast.fn_expr) != .identifier) return true;
                                    const callee_tok = tree.nodeMainToken(full.ast.fn_expr);
                                    const callee_name = tree.tokenSlice(callee_tok);
                                    if (ctx.cint_fns.contains(callee_name)) {
                                        const cur_decl = ctx.walker.tokDecl(callee_tok);
                                        try ctx.walker.emitRowHitAtDecl(
                                            ctx.row_i,
                                            callee_tok,
                                            cur_decl,
                                            callee_name,
                                            "ignored c_int return code hides inner failure; check return value or recover via clearRecoveredError() (ME-1)",
                                        );
                                    }
                                },
                                else => {},
                            }
                        },
                        // Structural check 1a & 2b: commitGlobalError confined to owners; no bare failErr(@errorName).
                        .call, .call_comma, .call_one, .call_one_comma => {
                            if (!ctx.in_quickmlx) return true;
                            var cbuf: [1]Ast.Node.Index = undefined;
                            const full = tree.fullCall(&cbuf, node) orelse return true;
                            const callee_tok = tree.lastToken(full.ast.fn_expr);
                            if (tree.tokenTag(callee_tok) != .identifier) return true;
                            const callee_name = tree.tokenSlice(callee_tok);
                            if (std.mem.eql(u8, callee_name, "failErr") and full.ast.params.len == 1) {
                                var arg = full.ast.params[0];
                                while (tree.nodeTag(arg) == .grouped_expression) {
                                    arg = tree.nodeData(arg).node_and_token[0];
                                }
                                switch (tree.nodeTag(arg)) {
                                    .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
                                        if (std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(arg)), "@errorName")) {
                                            const cur_decl = ctx.walker.tokDecl(callee_tok);
                                            try ctx.walker.emitRowHitAtDecl(
                                                ctx.row_i,
                                                callee_tok,
                                                cur_decl,
                                                "failErr(@errorName)",
                                                "bare failErr(@errorName(...)) omits op name and operand shapes; use failOpErr (ME-1)",
                                            );
                                        }
                                    },
                                    else => {},
                                }
                            } else if (ctx.is_mlx_zig and tree.nodeTag(full.ast.fn_expr) == .identifier and std.mem.eql(u8, callee_name, "commitGlobalError")) {
                                const cur_decl = ctx.walker.tokDecl(callee_tok);
                                if (!Ctx.isAllowedCommitDecl(cur_decl)) {
                                    try ctx.walker.emitRowHitAtDecl(
                                        ctx.row_i,
                                        callee_tok,
                                        cur_decl,
                                        "commitGlobalError",
                                        "direct commitGlobalError(...) outside finalizeErrFrame violates one-owner ErrFrame invariant (ME-1)",
                                    );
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
                .is_mlx_zig = is_mlx_zig,
                .in_quickmlx = in_quickmlx,
                .cint_fns = &cint_fns,
                .row_i = ri,
                .include_tests = row.include_tests,
            };
            try ast.walk(self.scratch, self.tree, &cctx, Hooks);
        }
    }

    fn evalNoLiteralLaunchSizeRules(self: *Walker) !void {
        if (!self.has_no_literal_launch_size_rule) return;

        for (self.rows, 0..) |row, ri| {
            const cfg = switch (row.rule) {
                .no_literal_launch_size => |c| c,
                else => continue,
            };
            if (!pathInScope(self.rel_path, row.scope)) continue;

            const Ctx = struct {
                walker: *Walker,
                row_i: usize,
                include_tests: bool,
                forbidden: u64,

                fn isComparisonTag(tag: Ast.Node.Tag) bool {
                    return switch (tag) {
                        .less_than, .less_or_equal, .greater_than, .greater_or_equal, .equal_equal, .bang_equal => true,
                        else => false,
                    };
                }

                fn scanExprForForbidden(ctx: *const @This(), expr: Ast.Node.Index, name: []const u8) !void {
                    const tree = ctx.walker.tree;
                    const scratch = ctx.walker.scratch;
                    var stack: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
                    defer stack.deinit(scratch);
                    try stack.append(scratch, expr);
                    var kids: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
                    defer kids.deinit(scratch);

                    while (stack.items.len > 0) {
                        const n = stack.pop().?;
                        const tag = tree.nodeTag(n);
                        if (isComparisonTag(tag)) continue;
                        if (tag == .number_literal) {
                            const tok = tree.nodeMainToken(n);
                            const slice = tree.tokenSlice(tok);
                            if (std.fmt.parseInt(u64, slice, 0)) |val| {
                                if (val == ctx.forbidden) {
                                    const cur_decl = ctx.walker.tokDecl(tok);
                                    try ctx.walker.emitRowHitAtDecl(
                                        ctx.row_i,
                                        tok,
                                        cur_decl,
                                        name,
                                        "hardcoded launch size literal forbidden; compute via ops.mlxThreadgroupThreads / ops.mlxRequiredThreadgroupThreads (TG-1)",
                                    );
                                }
                            } else |_| {}
                            continue;
                        }
                        const sub = try ast.children(tree, n, &kids, scratch);
                        var k = sub.len;
                        while (k > 0) {
                            k -= 1;
                            try stack.append(scratch, sub[k]);
                        }
                    }
                }
            };
            const Hooks = struct {
                pub fn enter(ctx: *Ctx, node: Ast.Node.Index) !bool {
                    const tree = ctx.walker.tree;
                    const main_tok = tree.nodeMainToken(node);
                    if (!ctx.include_tests and ctx.walker.tokInTest(main_tok)) return true;

                    switch (tree.nodeTag(node)) {
                        .call, .call_comma, .call_one, .call_one_comma => {
                            var buf: [1]Ast.Node.Index = undefined;
                            const full = tree.fullCall(&buf, node) orelse return true;
                            const callee_tok = tree.lastToken(full.ast.fn_expr);
                            if (tree.tokenTag(callee_tok) != .identifier) return true;
                            const callee = tree.tokenSlice(callee_tok);
                            const tg_arg_idx: ?usize = if (std.mem.eql(u8, callee, "launchThreadgroups") or std.mem.eql(u8, callee, "launchThreads"))
                                2
                            else if (std.mem.eql(u8, callee, "dispatchThreadgroups") or std.mem.eql(u8, callee, "dispatchThreads"))
                                1
                            else
                                null;
                            if (tg_arg_idx) |idx| {
                                if (idx < full.ast.params.len) {
                                    try ctx.scanExprForForbidden(full.ast.params[idx], callee);
                                }
                            }
                        },
                        .simple_var_decl, .local_var_decl, .aligned_var_decl, .global_var_decl => {
                            const vd = tree.fullVarDecl(node) orelse return true;
                            const name_tok = vd.ast.mut_token + 1;
                            if (name_tok >= tree.tokens.len or tree.tokenTag(name_tok) != .identifier) return true;
                            const vname = tree.tokenSlice(name_tok);
                            if (std.mem.eql(u8, vname, "tg_x") or std.mem.eql(u8, vname, "tg2")) {
                                if (vd.ast.init_node.unwrap()) |init_n| {
                                    try ctx.scanExprForForbidden(init_n, vname);
                                }
                            }
                        },
                        .struct_init, .struct_init_comma, .struct_init_dot, .struct_init_dot_comma, .struct_init_one, .struct_init_one_comma, .struct_init_dot_two, .struct_init_dot_two_comma => {
                            var sbuf: [2]Ast.Node.Index = undefined;
                            const si = tree.fullStructInit(&sbuf, node) orelse return true;
                            for (si.ast.fields) |val_node| {
                                const first_t = tree.firstToken(val_node);
                                // Field init syntax: `.field = val_node`, so `first_t - 1` is `=` and `first_t - 2` is `field`.
                                if (first_t >= 2 and tree.tokenTag(first_t - 1) == .equal and tree.tokenTag(first_t - 2) == .identifier) {
                                    const fname = tree.tokenSlice(first_t - 2);
                                    if (std.mem.eql(u8, fname, "tg_x") or std.mem.eql(u8, fname, "tg2")) {
                                        try ctx.scanExprForForbidden(val_node, fname);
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
                .forbidden = cfg.forbidden_value,
            };
            try ast.walk(self.scratch, self.tree, &cctx, Hooks);
        }
    }

    fn evalNoCallWithArgRules(self: *Walker) !void {
        if (!self.has_no_call_with_arg_rule) return;

        for (self.rows, 0..) |row, ri| {
            const cfg = switch (row.rule) {
                .no_call_with_arg => |c| c,
                else => continue,
            };
            if (!pathInScope(self.rel_path, row.scope)) continue;

            const Ctx = struct {
                walker: *Walker,
                row_i: usize,
                include_tests: bool,
                cfg: root.NoCallWithArg,

                fn namesListed(ctx: *const @This(), arg: Ast.Node.Index) bool {
                    const tree = ctx.walker.tree;
                    var tok = tree.firstToken(arg);
                    while (tok <= tree.lastToken(arg)) : (tok += 1) {
                        const text = switch (tree.tokenTag(tok)) {
                            .identifier => tree.tokenSlice(tok),
                            .string_literal => std.mem.trim(u8, tree.tokenSlice(tok), "\""),
                            else => continue,
                        };
                        for (ctx.cfg.arg_names) |name| if (std.mem.eql(u8, text, name)) return true;
                    }
                    return false;
                }
            };
            const Hooks = struct {
                pub fn enter(ctx: *Ctx, node: Ast.Node.Index) !bool {
                    const tree = ctx.walker.tree;
                    var buf: [1]Ast.Node.Index = undefined;
                    const full = tree.fullCall(&buf, node) orelse return true;
                    const callee_tok = tree.lastToken(full.ast.fn_expr);
                    if (tree.tokenTag(callee_tok) != .identifier) return true;
                    if (!ctx.include_tests and ctx.walker.tokInTest(callee_tok)) return true;
                    const callee = tree.tokenSlice(callee_tok);
                    for (ctx.cfg.callees) |listed| {
                        if (!std.mem.eql(u8, callee, listed.name) or listed.arg_index >= full.ast.params.len) continue;
                        if (ctx.namesListed(full.ast.params[listed.arg_index])) try ctx.walker.emitRowHitAtDecl(
                            ctx.row_i,
                            callee_tok,
                            ctx.walker.tokDecl(callee_tok),
                            callee,
                            "this function must not be called with this argument here",
                        );
                    }
                    return true;
                }
            };

            var cctx: Ctx = .{ .walker = self, .row_i = ri, .include_tests = row.include_tests, .cfg = cfg };
            try ast.walk(self.scratch, self.tree, &cctx, Hooks);
        }
    }

    fn isLenFieldAccess(tree: *const Ast, node: Ast.Node.Index) bool {
        var cur = node;
        while (tree.nodeTag(cur) == .grouped_expression) {
            cur = tree.nodeData(cur).node_and_token[0];
        }
        if (tree.nodeTag(cur) != .field_access) return false;
        const field_tok = tree.nodeData(cur).node_and_token[1];
        return std.mem.eql(u8, tree.tokenSlice(field_tok), "len");
    }

    fn evalNoRawMulInLenGuardRules(self: *Walker) !void {
        if (!self.has_no_raw_mul_in_len_guard_rule) return;

        for (self.rows, 0..) |row, ri| {
            switch (row.rule) {
                .no_raw_mul_in_len_guard => {},
                else => continue,
            }
            if (!pathInScope(self.rel_path, row.scope)) continue;

            const MulBinding = struct {
                name: []const u8,
                tainted_tok: ?Ast.TokenIndex,
                depth: usize,
            };
            const Ctx = struct {
                walker: *Walker,
                row_i: usize,
                include_tests: bool,
                bindings: std.ArrayListUnmanaged(MulBinding) = .empty,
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

                fn lookupTainted(self_ctx: *const @This(), name: []const u8) ?Ast.TokenIndex {
                    var i = self_ctx.bindings.items.len;
                    while (i > 0) {
                        i -= 1;
                        if (std.mem.eql(u8, self_ctx.bindings.items[i].name, name)) {
                            return self_ctx.bindings.items[i].tainted_tok;
                        }
                    }
                    return null;
                }

                fn exprRawMulTok(self_ctx: *const @This(), expr: Ast.Node.Index) !?Ast.TokenIndex {
                    const tree = self_ctx.walker.tree;
                    const scratch = self_ctx.walker.scratch;
                    var stack: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
                    defer stack.deinit(scratch);
                    try stack.append(scratch, expr);
                    var kids: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
                    defer kids.deinit(scratch);

                    while (stack.pop()) |cur| {
                        switch (tree.nodeTag(cur)) {
                            .mul, .mul_wrap, .mul_sat => return tree.nodeMainToken(cur),
                            .identifier => {
                                const nm = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(cur)));
                                if (self_ctx.lookupTainted(nm)) |tok| return tok;
                            },
                            else => {},
                        }
                        kids.clearRetainingCapacity();
                        const child_slice = try ast.children(tree, cur, &kids, scratch);
                        for (child_slice) |kid| try stack.append(scratch, kid);
                    }
                    return null;
                }

                fn checkGuardExpr(self_ctx: *const @This(), expr: Ast.Node.Index, where: []const u8) !void {
                    const tree = self_ctx.walker.tree;
                    const scratch = self_ctx.walker.scratch;
                    var stack: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
                    defer stack.deinit(scratch);
                    try stack.append(scratch, expr);
                    var kids: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
                    defer kids.deinit(scratch);

                    while (stack.pop()) |cur| {
                        switch (tree.nodeTag(cur)) {
                            .mul, .mul_wrap, .mul_sat => {
                                const tok = tree.nodeMainToken(cur);
                                const cur_decl = self_ctx.walker.tokDecl(tok);
                                const msg = try std.fmt.allocPrint(
                                    self_ctx.walker.allocator,
                                    "raw multiplication in {s}; compute shape products through checkedProduct (#1140)",
                                    .{where},
                                );
                                defer self_ctx.walker.allocator.free(msg);
                                try self_ctx.walker.emitRowHitAtDecl(self_ctx.row_i, tok, cur_decl, "*", msg);
                            },
                            .identifier => {
                                const tok = tree.nodeMainToken(cur);
                                const nm = try ast.decodeIdent(scratch, tree.tokenSlice(tok));
                                if (self_ctx.lookupTainted(nm) != null) {
                                    const cur_decl = self_ctx.walker.tokDecl(tok);
                                    const msg = try std.fmt.allocPrint(
                                        self_ctx.walker.allocator,
                                        "raw-multiplication local '{s}' in {s}; compute shape products through checkedProduct (#1140)",
                                        .{ nm, where },
                                    );
                                    defer self_ctx.walker.allocator.free(msg);
                                    try self_ctx.walker.emitRowHitAtDecl(self_ctx.row_i, tok, cur_decl, nm, msg);
                                }
                            },
                            else => {},
                        }
                        kids.clearRetainingCapacity();
                        const child_slice = try ast.children(tree, cur, &kids, scratch);
                        for (child_slice) |kid| try stack.append(scratch, kid);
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
                                        try ctx.bindings.append(scratch, .{ .name = nm, .tainted_tok = null, .depth = ctx.depth });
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
                                const tainted_tok = if (vd.ast.init_node.unwrap()) |init_n|
                                    try ctx.exprRawMulTok(init_n)
                                else
                                    null;
                                try ctx.bindings.append(scratch, .{ .name = nm, .tainted_tok = tainted_tok, .depth = ctx.depth });
                            }
                        },
                        .assign => {
                            const pair = tree.nodeData(node).node_and_node;
                            if (tree.nodeTag(pair[0]) == .identifier) {
                                const nm = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(pair[0])));
                                const tainted_tok = try ctx.exprRawMulTok(pair[1]);
                                try ctx.bindings.append(scratch, .{ .name = nm, .tainted_tok = tainted_tok, .depth = ctx.depth });
                            }
                        },
                        .less_than,
                        .less_or_equal,
                        .greater_than,
                        .greater_or_equal,
                        .equal_equal,
                        .bang_equal,
                        => {
                            const pair = tree.nodeData(node).node_and_node;
                            if (isLenFieldAccess(tree, pair[0])) {
                                try ctx.checkGuardExpr(pair[1], ".len comparison");
                            }
                            if (isLenFieldAccess(tree, pair[1])) {
                                try ctx.checkGuardExpr(pair[0], ".len comparison");
                            }
                        },
                        .for_range => {
                            const pair = tree.nodeData(node).node_and_opt_node;
                            try ctx.checkGuardExpr(pair[0], "for range bound");
                            if (pair[1].unwrap()) |end_node| {
                                try ctx.checkGuardExpr(end_node, "for range bound");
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
            };
            defer cctx.bindings.deinit(self.scratch);
            try ast.walk(self.scratch, self.tree, &cctx, Hooks);
        }
    }

    /// True when `name` names a signed element offset, stride or base (`off`, `s_off`, `offset`,
    /// `stride`, `in_str`, `s_base`, `stridedOff`, `strides`, ...), the operands of HV-1 (#1457).
    fn isOffsetName(name: []const u8) bool {
        const exact = [_][]const u8{ "off", "offset", "stride", "strides", "str", "base" };
        const suffixes = [_][]const u8{ "_off", "_offset", "_stride", "_strides", "_str", "_base", "Off", "Offset", "Stride", "Strides" };
        const prefixes = [_][]const u8{ "off_", "offset_", "stride_", "strides_" };
        for (exact) |e| if (std.mem.eql(u8, name, e)) return true;
        for (suffixes) |s| if (std.mem.endsWith(u8, name, s)) return true;
        for (prefixes) |p| if (std.mem.startsWith(u8, name, p)) return true;
        return false;
    }

    /// HV-1 (#1457): an `@intCast` / `@bitCast` whose operand names an offset or stride, used as a
    /// slice or array index, as `@as(usize, ...)`, as the init of a `usize` local, or as an argument
    /// of a call whose first argument is `usize` (`std.math.mul(usize, ...)`). Only the owner turns
    /// a signed offset into a host address; a negative stride otherwise panics or reads out of bounds.
    fn evalNoOffsetToUnsignedIndexRules(self: *Walker) !void {
        if (!self.has_no_offset_to_unsigned_index_rule) return;

        for (self.rows, 0..) |row, ri| {
            switch (row.rule) {
                .no_offset_to_unsigned_index => {},
                else => continue,
            }
            if (!pathInScope(self.rel_path, row.scope)) continue;

            const Ctx = struct {
                walker: *Walker,
                row_i: usize,
                include_tests: bool,

                fn isUsizeIdent(tree: *const Ast, node: Ast.Node.Index) bool {
                    return tree.nodeTag(node) == .identifier and
                        std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(node)), "usize");
                }

                /// The first offset-like name in `expr`'s identifiers and field names, if any.
                fn offsetNameTok(ctx: *const @This(), expr: Ast.Node.Index) !?Ast.TokenIndex {
                    const tree = ctx.walker.tree;
                    const scratch = ctx.walker.scratch;
                    var stack: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
                    defer stack.deinit(scratch);
                    try stack.append(scratch, expr);
                    var kids: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
                    defer kids.deinit(scratch);
                    while (stack.pop()) |cur| {
                        switch (tree.nodeTag(cur)) {
                            .identifier => {
                                const tok = tree.nodeMainToken(cur);
                                if (isOffsetName(tree.tokenSlice(tok))) return tok;
                            },
                            .field_access => {
                                const tok = tree.nodeData(cur).node_and_token[1];
                                if (isOffsetName(tree.tokenSlice(tok))) return tok;
                            },
                            else => {},
                        }
                        const sub = try ast.children(tree, cur, &kids, scratch);
                        for (sub) |k| try stack.append(scratch, k);
                    }
                    return null;
                }

                /// Reports `expr` when it is (a grouped) `@intCast` / `@bitCast` of an offset name.
                fn checkCast(ctx: *const @This(), expr_in: Ast.Node.Index, where: []const u8) !void {
                    const tree = ctx.walker.tree;
                    var expr = expr_in;
                    while (tree.nodeTag(expr) == .grouped_expression) expr = tree.nodeData(expr).node_and_token[0];
                    switch (tree.nodeTag(expr)) {
                        .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {},
                        else => return,
                    }
                    const btok = tree.nodeMainToken(expr);
                    const bname = tree.tokenSlice(btok);
                    if (!std.mem.eql(u8, bname, "@intCast") and !std.mem.eql(u8, bname, "@bitCast")) return;
                    var pbuf: [2]Ast.Node.Index = undefined;
                    const params = tree.builtinCallParams(&pbuf, expr) orelse return;
                    if (params.len != 1) return;
                    const name_tok = (try ctx.offsetNameTok(params[0])) orelse return;
                    const name = tree.tokenSlice(name_tok);
                    const msg = try std.fmt.allocPrint(
                        ctx.walker.allocator,
                        "{s} of offset/stride '{s}' into {s}; a negative stride panics or reads out of bounds. Address host elements through host_view.HostView (#1457), or convert a non-host value with std.math.cast",
                        .{ bname, name, where },
                    );
                    defer ctx.walker.allocator.free(msg);
                    try ctx.walker.emitRowHitAtDecl(ctx.row_i, btok, ctx.walker.tokDecl(btok), name, msg);
                }
            };
            const Hooks = struct {
                pub fn enter(ctx: *Ctx, node: Ast.Node.Index) !bool {
                    const tree = ctx.walker.tree;
                    if (!ctx.include_tests and ctx.walker.tokInTest(tree.nodeMainToken(node))) return true;
                    switch (tree.nodeTag(node)) {
                        .array_access => try ctx.checkCast(tree.nodeData(node).node_and_node[1], "an index"),
                        .slice, .slice_open, .slice_sentinel => {
                            const sl = tree.fullSlice(node) orelse return true;
                            try ctx.checkCast(sl.ast.start, "a slice bound");
                            if (sl.ast.end.unwrap()) |e| try ctx.checkCast(e, "a slice bound");
                        },
                        .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
                            if (!std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(node)), "@as")) return true;
                            var pbuf: [2]Ast.Node.Index = undefined;
                            const params = tree.builtinCallParams(&pbuf, node) orelse return true;
                            if (params.len == 2 and Ctx.isUsizeIdent(tree, params[0])) try ctx.checkCast(params[1], "usize");
                        },
                        .simple_var_decl, .local_var_decl, .aligned_var_decl => {
                            const vd = tree.fullVarDecl(node) orelse return true;
                            const ty = vd.ast.type_node.unwrap() orelse return true;
                            if (!Ctx.isUsizeIdent(tree, ty)) return true;
                            if (vd.ast.init_node.unwrap()) |init_n| try ctx.checkCast(init_n, "a usize local");
                        },
                        .call, .call_comma, .call_one, .call_one_comma => {
                            var cbuf: [1]Ast.Node.Index = undefined;
                            const call = tree.fullCall(&cbuf, node) orelse return true;
                            if (call.ast.params.len < 2 or !Ctx.isUsizeIdent(tree, call.ast.params[0])) return true;
                            for (call.ast.params[1..]) |p| try ctx.checkCast(p, "a usize argument");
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

    fn evalNoPtrFieldAccessOnAbiTypesRules(self: *Walker) !void {
        if (!self.has_no_ptr_field_access_on_abi_types_rule) return;

        for (self.rows, 0..) |row, ri| {
            const spec = switch (row.rule) {
                .no_ptr_field_access_on_abi_types => |s| s,
                else => continue,
            };
            if (!pathInScope(self.rel_path, row.scope)) continue;
            if (self.isOwnedHere(row, "")) continue;

            const Binding = struct {
                name: []const u8,
                tracked: bool,
                depth: usize,
            };
            const TypeAliasKind = enum { none, abi_type, abi_ptr_type };
            const TypeAlias = struct {
                name: []const u8,
                kind: TypeAliasKind,
                depth: usize,
            };
            const Ctx = struct {
                walker: *Walker,
                row_i: usize,
                include_tests: bool,
                spec: root.NoPtrFieldAccessOnAbiTypes,
                bindings: std.ArrayListUnmanaged(Binding) = .empty,
                type_aliases: std.ArrayListUnmanaged(TypeAlias) = .empty,
                abi_ptr_fields: std.StringHashMapUnmanaged(void) = .empty,
                switch_tracked: std.ArrayListUnmanaged(bool) = .empty,
                depth: usize = 0,

                fn isScopeNode(tag: Ast.Node.Tag) bool {
                    return switch (tag) {
                        .block,
                        .block_semicolon,
                        .block_two,
                        .block_two_semicolon,
                        .fn_decl,
                        .test_decl,
                        .@"if",
                        .if_simple,
                        .@"while",
                        .while_simple,
                        .while_cont,
                        .@"for",
                        .for_simple,
                        .switch_case_one,
                        .switch_case_inline_one,
                        .switch_case,
                        .switch_case_inline,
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

                fn lookupTypeAlias(self_ctx: *const @This(), name: []const u8) TypeAliasKind {
                    var i = self_ctx.type_aliases.items.len;
                    while (i > 0) {
                        i -= 1;
                        if (std.mem.eql(u8, self_ctx.type_aliases.items[i].name, name)) {
                            return self_ctx.type_aliases.items[i].kind;
                        }
                    }
                    return .none;
                }

                fn unwrapTypeExpr(tree: *const Ast, start: Ast.Node.Index) Ast.Node.Index {
                    var cur = start;
                    while (true) {
                        switch (tree.nodeTag(cur)) {
                            .grouped_expression => cur = tree.nodeData(cur).node_and_token[0],
                            .optional_type => cur = tree.nodeData(cur).node,
                            else => return cur,
                        }
                    }
                }

                fn isAbiTypeExpr(self_ctx: *const @This(), type_node: Ast.Node.Index) !bool {
                    const tree = self_ctx.walker.tree;
                    const scratch = self_ctx.walker.scratch;
                    const n = unwrapTypeExpr(tree, type_node);
                    const type_name: []const u8 = switch (tree.nodeTag(n)) {
                        .identifier => try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(n))),
                        .field_access => try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeData(n).node_and_token[1])),
                        else => return false,
                    };
                    if (strInList(self_ctx.spec.abi_type_names, type_name)) return true;
                    return tree.nodeTag(n) == .identifier and self_ctx.lookupTypeAlias(type_name) == .abi_type;
                }

                fn isConstPtrToAbiType(self_ctx: *const @This(), type_node: Ast.Node.Index) !bool {
                    const tree = self_ctx.walker.tree;
                    const scratch = self_ctx.walker.scratch;
                    const n = unwrapTypeExpr(tree, type_node);
                    if (tree.nodeTag(n) == .identifier) {
                        const nm = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(n)));
                        if (self_ctx.lookupTypeAlias(nm) == .abi_ptr_type) return true;
                    }
                    const ptr = tree.fullPtrType(n) orelse return false;
                    if (ptr.size != .one or ptr.const_token == null) return false;
                    return self_ctx.isAbiTypeExpr(ptr.ast.child_type);
                }

                fn isCollectionOfConstPtrToAbiType(self_ctx: *const @This(), type_node: Ast.Node.Index) !bool {
                    const tree = self_ctx.walker.tree;
                    const n = unwrapTypeExpr(tree, type_node);
                    if (tree.fullPtrType(n)) |ptr| {
                        if (ptr.size == .slice or ptr.size == .many or ptr.size == .c) {
                            return self_ctx.isConstPtrToAbiType(ptr.ast.child_type);
                        }
                    }
                    if (tree.fullArrayType(n)) |arr| {
                        return self_ctx.isConstPtrToAbiType(arr.ast.elem_type);
                    }
                    return false;
                }

                fn unwrapValueExpr(tree: *const Ast, start: Ast.Node.Index) Ast.Node.Index {
                    var cur = start;
                    while (true) {
                        switch (tree.nodeTag(cur)) {
                            .grouped_expression => cur = tree.nodeData(cur).node_and_token[0],
                            .unwrap_optional => cur = tree.nodeData(cur).node_and_token[0],
                            .@"try", .@"comptime", .@"nosuspend" => cur = tree.nodeData(cur).node,
                            .@"orelse", .@"catch" => cur = tree.nodeData(cur).node_and_node[0],
                            else => return cur,
                        }
                    }
                }

                fn isTrackedPtrExpr(self_ctx: *const @This(), expr: Ast.Node.Index) !bool {
                    const tree = self_ctx.walker.tree;
                    const scratch = self_ctx.walker.scratch;
                    const n = unwrapValueExpr(tree, expr);
                    switch (tree.nodeTag(n)) {
                        .identifier => {
                            const nm = try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(n)));
                            return self_ctx.isIdentTracked(nm);
                        },
                        .field_access => {
                            const rhs_tok = tree.nodeData(n).node_and_token[1];
                            const rhs_name = try ast.decodeIdent(scratch, tree.tokenSlice(rhs_tok));
                            return self_ctx.abi_ptr_fields.contains(rhs_name);
                        },
                        .address_of => return self_ctx.isTrackedPtrExpr(tree.nodeData(n).node),
                        .array_init,
                        .array_init_comma,
                        .array_init_one,
                        .array_init_one_comma,
                        .array_init_dot,
                        .array_init_dot_comma,
                        .array_init_dot_two,
                        .array_init_dot_two_comma,
                        => {
                            var abuf: [2]Ast.Node.Index = undefined;
                            if (tree.fullArrayInit(&abuf, n)) |ai| {
                                if (ai.ast.type_expr.unwrap()) |te| {
                                    if (try self_ctx.isCollectionOfConstPtrToAbiType(te)) return true;
                                }
                                for (ai.ast.elements) |el| {
                                    if (try self_ctx.isTrackedPtrExpr(el)) return true;
                                }
                            }
                            return false;
                        },
                        .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {
                            const bname = tree.tokenSlice(tree.nodeMainToken(n));
                            var pbuf: [2]Ast.Node.Index = undefined;
                            const params = tree.builtinCallParams(&pbuf, n) orelse return false;
                            if (std.mem.eql(u8, bname, "@as") and params.len == 2) {
                                if (try self_ctx.isConstPtrToAbiType(params[0])) return true;
                                return self_ctx.isTrackedPtrExpr(params[1]);
                            }
                            if ((std.mem.eql(u8, bname, "@ptrCast") or
                                std.mem.eql(u8, bname, "@alignCast") or
                                std.mem.eql(u8, bname, "@constCast")) and params.len == 1)
                            {
                                return self_ctx.isTrackedPtrExpr(params[0]);
                            }
                            return false;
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
                    if (tag == .@"switch" or tag == .switch_comma) {
                        const sw = tree.switchFull(node);
                        const sw_tracked = try ctx.isTrackedPtrExpr(sw.ast.condition);
                        try ctx.switch_tracked.append(scratch, sw_tracked);
                    }
                    if (Ctx.isScopeNode(tag)) {
                        ctx.depth += 1;
                        if (tag == .fn_decl) {
                            var pbuf: [1]Ast.Node.Index = undefined;
                            if (tree.fullFnProto(&pbuf, tree.nodeData(node).node_and_node[0])) |proto| {
                                var pit = proto.iterate(tree);
                                while (pit.next()) |param| {
                                    if (param.name_token) |nt| {
                                        const nm = try ast.decodeIdent(scratch, tree.tokenSlice(nt));
                                        const tracked = if (param.type_expr) |te|
                                            (try ctx.isConstPtrToAbiType(te)) or (try ctx.isCollectionOfConstPtrToAbiType(te))
                                        else
                                            false;
                                        try ctx.bindings.append(scratch, .{ .name = nm, .tracked = tracked, .depth = ctx.depth });
                                    }
                                }
                            }
                        } else if (tag == .@"if" or tag == .if_simple) {
                            if (tree.fullIf(node)) |if_full| {
                                if (if_full.payload_token) |pt| {
                                    const cap_tok = if (tree.tokenTag(pt) == .asterisk) pt + 1 else pt;
                                    if (tree.tokenTag(cap_tok) == .identifier) {
                                        const nm = try ast.decodeIdent(scratch, tree.tokenSlice(cap_tok));
                                        const tracked = try ctx.isTrackedPtrExpr(if_full.ast.cond_expr);
                                        try ctx.bindings.append(scratch, .{ .name = nm, .tracked = tracked, .depth = ctx.depth });
                                    }
                                }
                            }
                        } else if (tag == .@"while" or tag == .while_simple or tag == .while_cont) {
                            if (tree.fullWhile(node)) |w_full| {
                                if (w_full.payload_token) |pt| {
                                    const cap_tok = if (tree.tokenTag(pt) == .asterisk) pt + 1 else pt;
                                    if (tree.tokenTag(cap_tok) == .identifier) {
                                        const nm = try ast.decodeIdent(scratch, tree.tokenSlice(cap_tok));
                                        const tracked = try ctx.isTrackedPtrExpr(w_full.ast.cond_expr);
                                        try ctx.bindings.append(scratch, .{ .name = nm, .tracked = tracked, .depth = ctx.depth });
                                    }
                                }
                            }
                        } else if (tag == .@"for" or tag == .for_simple) {
                            if (tree.fullFor(node)) |f_full| {
                                var tok = f_full.payload_token;
                                var inp_i: usize = 0;
                                while (tok < tree.tokens.len and tree.tokenTag(tok) != .pipe) : (tok += 1) {
                                    if (tree.tokenTag(tok) == .comma or tree.tokenTag(tok) == .asterisk) continue;
                                    if (tree.tokenTag(tok) == .identifier) {
                                        const nm = try ast.decodeIdent(scratch, tree.tokenSlice(tok));
                                        const tracked = if (inp_i < f_full.ast.inputs.len)
                                            try ctx.isTrackedPtrExpr(f_full.ast.inputs[inp_i])
                                        else
                                            false;
                                        try ctx.bindings.append(scratch, .{ .name = nm, .tracked = tracked, .depth = ctx.depth });
                                        inp_i += 1;
                                    }
                                }
                            }
                        } else if (tag == .switch_case_one or tag == .switch_case_inline_one or tag == .switch_case or tag == .switch_case_inline) {
                            if (tree.fullSwitchCase(node)) |sc| {
                                if (sc.payload_token) |pt| {
                                    const cap_tok = if (tree.tokenTag(pt) == .asterisk) pt + 1 else pt;
                                    if (tree.tokenTag(cap_tok) == .identifier) {
                                        const nm = try ast.decodeIdent(scratch, tree.tokenSlice(cap_tok));
                                        const tracked = if (ctx.switch_tracked.items.len > 0)
                                            ctx.switch_tracked.items[ctx.switch_tracked.items.len - 1]
                                        else
                                            false;
                                        try ctx.bindings.append(scratch, .{ .name = nm, .tracked = tracked, .depth = ctx.depth });
                                    }
                                }
                            }
                        }
                    }

                    if (!ctx.include_tests and ctx.walker.tokInTest(main_tok)) return true;

                    switch (tag) {
                        .container_field, .container_field_init, .container_field_align => {
                            if (tree.fullContainerField(node)) |cf| {
                                if (cf.ast.type_expr.unwrap()) |te| {
                                    if (try ctx.isConstPtrToAbiType(te)) {
                                        if (tree.tokenTag(cf.ast.main_token) == .identifier) {
                                            const fname = try ast.decodeIdent(scratch, tree.tokenSlice(cf.ast.main_token));
                                            try ctx.abi_ptr_fields.put(scratch, fname, {});
                                        }
                                    }
                                }
                            }
                        },
                        .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
                            if (tree.fullVarDecl(node)) |vd| {
                                const name_tok = vd.ast.mut_token + 1;
                                const nm = try ast.decodeIdent(scratch, tree.tokenSlice(name_tok));
                                const tracked = if (vd.ast.type_node.unwrap()) |tn|
                                    (try ctx.isConstPtrToAbiType(tn)) or (try ctx.isCollectionOfConstPtrToAbiType(tn))
                                else if (vd.ast.init_node.unwrap()) |init_n|
                                    try ctx.isTrackedPtrExpr(init_n)
                                else
                                    false;
                                try ctx.bindings.append(scratch, .{ .name = nm, .tracked = tracked, .depth = ctx.depth });

                                // Track same-file type aliases (`const PlantEv = qe.Event;` / `const PlantPtr = *const qe.Event;`).
                                if (vd.ast.type_node.unwrap() == null) {
                                    if (vd.ast.init_node.unwrap()) |init_n| {
                                        const alias_kind: TypeAliasKind = if (try ctx.isConstPtrToAbiType(init_n))
                                            .abi_ptr_type
                                        else if (try ctx.isAbiTypeExpr(init_n))
                                            .abi_type
                                        else
                                            .none;
                                        try ctx.type_aliases.append(scratch, .{ .name = nm, .kind = alias_kind, .depth = ctx.depth });
                                    }
                                }
                            }
                        },
                        .field_access => {
                            const pair = tree.nodeData(node).node_and_token;
                            if (try ctx.isTrackedPtrExpr(pair[0])) {
                                const rhs_tok = pair[1];
                                const rhs_name = try ast.decodeIdent(scratch, tree.tokenSlice(rhs_tok));
                                const cur_decl = ctx.walker.tokDecl(rhs_tok);
                                const msg = try std.fmt.allocPrint(
                                    ctx.walker.allocator,
                                    "direct field access '.{s}' on pointer to plugin ABI type; copy through plugin_boundary.copyIn first",
                                    .{rhs_name},
                                );
                                defer ctx.walker.allocator.free(msg);
                                try ctx.walker.emitRowHitAtDecl(ctx.row_i, rhs_tok, cur_decl, rhs_name, msg);
                            }
                        },
                        .deref => {
                            if (try ctx.isTrackedPtrExpr(tree.nodeData(node).node)) {
                                const cur_decl = ctx.walker.tokDecl(main_tok);
                                try ctx.walker.emitRowHitAtDecl(
                                    ctx.row_i,
                                    main_tok,
                                    cur_decl,
                                    ".*",
                                    "direct dereference '.*' on pointer to plugin ABI type; copy through plugin_boundary.copyIn first",
                                );
                            }
                        },
                        .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {
                            if (std.mem.eql(u8, tree.tokenSlice(main_tok), "@field")) {
                                var pbuf: [2]Ast.Node.Index = undefined;
                                const params = tree.builtinCallParams(&pbuf, node) orelse return true;
                                if (params.len == 2 and try ctx.isTrackedPtrExpr(params[0])) {
                                    const cur_decl = ctx.walker.tokDecl(main_tok);
                                    try ctx.walker.emitRowHitAtDecl(
                                        ctx.row_i,
                                        main_tok,
                                        cur_decl,
                                        "@field",
                                        "direct @field access on pointer to plugin ABI type; copy through plugin_boundary.copyIn first",
                                    );
                                }
                            }
                        },
                        else => {},
                    }
                    return true;
                }

                pub fn exit(ctx: *Ctx, node: Ast.Node.Index) !void {
                    const tag = ctx.walker.tree.nodeTag(node);
                    if (Ctx.isScopeNode(tag)) {
                        while (ctx.bindings.items.len > 0 and ctx.bindings.items[ctx.bindings.items.len - 1].depth == ctx.depth) {
                            _ = ctx.bindings.pop();
                        }
                        while (ctx.type_aliases.items.len > 0 and ctx.type_aliases.items[ctx.type_aliases.items.len - 1].depth == ctx.depth) {
                            _ = ctx.type_aliases.pop();
                        }
                        ctx.depth -= 1;
                    }
                    if (tag == .@"switch" or tag == .switch_comma) {
                        if (ctx.switch_tracked.items.len > 0) _ = ctx.switch_tracked.pop();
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
            defer cctx.type_aliases.deinit(self.scratch);
            defer cctx.abi_ptr_fields.deinit(self.scratch);
            defer cctx.switch_tracked.deinit(self.scratch);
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

fn externOwnerMatchesPlgRow(orow: root.ExternOwnerRow, plg_row: root.Row) bool {
    for (plg_row.owners) |owner| {
        if (!sitePathMatches(orow.path, owner.path)) continue;
        if (owner.decl) |odecl| {
            if (orow.decl.len == 0 or !declMatches(orow.decl, odecl)) continue;
        }
        return true;
    }
    return false;
}

fn isDirectCallCallee(
    tree: *const Ast,
    pm: *const ast.ParentMap,
    node: Ast.Node.Index,
    allow_deref: bool,
) bool {
    const step = parentStripping(tree, pm, node, true) orelse return false;
    var cbuf: [1]Ast.Node.Index = undefined;
    if (tree.fullCall(&cbuf, step.parent)) |fc| {
        return fc.ast.fn_expr == step.child;
    }
    if (allow_deref and tree.nodeTag(step.parent) == .deref) {
        const deref_step = parentStripping(tree, pm, step.parent, true) orelse return false;
        if (tree.fullCall(&cbuf, deref_step.parent)) |fc| {
            return fc.ast.fn_expr == deref_step.child;
        }
    }
    return false;
}

fn isFieldAccessLhs(
    tree: *const Ast,
    pm: *const ast.ParentMap,
    node: Ast.Node.Index,
) bool {
    const step = parentStripping(tree, pm, node, true) orelse return false;
    return tree.nodeTag(step.parent) == .field_access and
        tree.nodeData(step.parent).node_and_token[0] == step.child;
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
        for (state.path_entry_seen[ri], 0..) |*seen, ei| {
            if (pathInScope(rel_path, &.{rowPathEntryAt(row, ei)})) seen.* = true;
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
    var has_no_self_after_rmw_rule = false;
    var has_untrusted_git_rule = false;
    var has_receiver_calls_rule = false;
    var has_literal_arg_rule = false;
    var has_std_path_gate_rule = false;
    var has_extern_gate_rule = false;
    var has_import_member_gate_rule = false;
    var has_no_inline_asm_rule = false;
    var has_no_error_dropping_handlers_rule = false;
    var has_no_method_on_call_result_rule = false;
    var has_no_ptr_field_access_on_abi_types_rule = false;
    var has_no_raw_mul_in_len_guard_rule = false;
    var has_no_literal_launch_size_rule = false;
    var has_no_call_with_arg_rule = false;
    var has_no_unrecorded_neg_one_return_rule = false;
    var has_no_offset_to_unsigned_index_rule = false;
    var has_no_try_in_assigned_literal_rule = false;
    var has_ep1_rule = false;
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
        // Intentionally exhaustive (no `else` branch): any new `root.Rule` variant fails to
        // compile here until wired into a pass, while per-pass switches in `Walker` use `else => {}`.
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
            .no_self_after_rmw => has_no_self_after_rmw_rule = true,
            .untrusted_git_subcommands => has_untrusted_git_rule = true,
            .receiver_aware_calls => has_receiver_calls_rule = true,
            .literal_arg => has_literal_arg_rule = true,
            .std_path_gate => has_std_path_gate_rule = true,
            .extern_gate => has_extern_gate_rule = true,
            .import_member_gate => has_import_member_gate_rule = true,
            .no_inline_asm => has_no_inline_asm_rule = true,
            .no_error_dropping_handlers => has_no_error_dropping_handlers_rule = true,
            .no_method_on_call_result => has_no_method_on_call_result_rule = true,
            .no_ptr_field_access_on_abi_types => has_no_ptr_field_access_on_abi_types_rule = true,
            .no_raw_mul_in_len_guard => has_no_raw_mul_in_len_guard_rule = true,
            .no_literal_launch_size => has_no_literal_launch_size_rule = true,
            .no_call_with_arg => has_no_call_with_arg_rule = true,
            .no_unrecorded_neg_one_return => has_no_unrecorded_neg_one_return_rule = true,
            .no_offset_to_unsigned_index => has_no_offset_to_unsigned_index_rule = true,
            .no_try_in_assigned_literal => has_no_try_in_assigned_literal_rule = true,
            .error_path_coverage => has_ep1_rule = true,
        }
    }

    // 5. Walk AST via `ast.children`, evaluate builtin + ZC-COMPUTED rules, then name/position/receiver/literal/rmw/untrusted_git rules.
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
        .has_no_self_after_rmw_rule = has_no_self_after_rmw_rule,
        .has_untrusted_git_rule = has_untrusted_git_rule,
        .has_receiver_calls_rule = has_receiver_calls_rule,
        .has_literal_arg_rule = has_literal_arg_rule,
        .has_std_path_gate_rule = has_std_path_gate_rule,
        .has_extern_gate_rule = has_extern_gate_rule,
        .has_import_member_gate_rule = has_import_member_gate_rule,
        .has_no_inline_asm_rule = has_no_inline_asm_rule,
        .has_no_error_dropping_handlers_rule = has_no_error_dropping_handlers_rule,
        .has_no_method_on_call_result_rule = has_no_method_on_call_result_rule,
        .has_no_ptr_field_access_on_abi_types_rule = has_no_ptr_field_access_on_abi_types_rule,
        .has_no_raw_mul_in_len_guard_rule = has_no_raw_mul_in_len_guard_rule,
        .has_no_literal_launch_size_rule = has_no_literal_launch_size_rule,
        .has_no_call_with_arg_rule = has_no_call_with_arg_rule,
        .has_no_unrecorded_neg_one_return_rule = has_no_unrecorded_neg_one_return_rule,
        .has_no_offset_to_unsigned_index_rule = has_no_offset_to_unsigned_index_rule,
        .has_no_try_in_assigned_literal_rule = has_no_try_in_assigned_literal_rule,
        .has_decl_owners = has_decl_owners,
    };
    defer walker.deinit();

    try walker.initTokenTables();
    try ast.walk(scratch, &tree, &walker, Walker);

    var pm_opt: ?ast.ParentMap = if (has_position_rule or has_receiver_calls_rule or has_literal_arg_rule or has_std_path_gate_rule or has_extern_gate_rule or has_import_member_gate_rule or has_no_error_dropping_handlers_rule)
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
        try walker.evalImportMemberGateRules(pm);
        try walker.evalNoErrorDroppingHandlersRules(pm);
    }
    try walker.evalNoInlineAsmRules();
    try walker.evalNoTryInAssignedLiteralRules();
    try walker.evalNoUnrecordedNegOneReturnRules();
    try walker.evalNoLiteralLaunchSizeRules();
    try walker.evalNoCallWithArgRules();
    try walker.evalNoRawMulInLenGuardRules();
    try walker.evalNoOffsetToUnsignedIndexRules();
    try walker.evalNoMethodOnCallResultRules();
    try walker.evalNoPtrFieldAccessOnAbiTypesRules();
    try walker.evalNoSelfAfterRmwRules();
    try walker.evalUntrustedGitRules();
    if (has_ep1_rule) {
        try ep1.checkFile(allocator, scratch, rel_path, &tree, rows, &state.ep1_state, report);
    }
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

        // Iterative explicit stack so arbitrarily deep flat expression chains (`a + 1 + ...`,
        // `a.b.b...`) inside error handlers walk in O(1) call stack (#467).
        var stack: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
        defer stack.deinit(scratch);
        var child_buf: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
        defer child_buf.deinit(scratch);

        try stack.append(scratch, node);
        while (stack.pop()) |cur| {
            switch (tree.nodeTag(cur)) {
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
                => continue,
                // Nested `catch` RHS is checked independently by the main walk; scan only LHS.
                .@"catch" => {
                    const pair = tree.nodeData(cur).node_and_node;
                    try stack.append(scratch, pair[0]);
                    continue;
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
                    _ = try self.scanStmtEscapes(cur, active_block_label, active_block_in_return, inner_loop_depth, hit_kind);
                    continue;
                },
                else => {},
            }

            child_buf.clearRetainingCapacity();
            const kids = try ast.children(tree, cur, &child_buf, scratch);
            var i: usize = kids.len;
            while (i > 0) {
                i -= 1;
                try stack.append(scratch, kids[i]);
            }
        }
    }
};

test "error-path: Walker.evalNoRawMulInLenGuardRules" {
    const qsgate = @import("qsgate");
    const src_z: [:0]const u8 =
        \\fn checkedProduct(dims: []const usize) usize { return dims.len; }
        \\pub fn f(x: []const u16, r: usize, h: usize) bool {
        \\    const need = r *% h;
        \\    return x.len < need or x.len < r * h;
        \\}
        \\
    ;
    const rows = [_]root.Row{.{
        .id = "LLM-REF-LEN-1",
        .added_by = "llm-ref-1140",
        .scope = &.{"packages/qs_test_support/src/llm_ref.zig"},
        .owners = &.{.{ .path = "packages/qs_test_support/src/llm_ref.zig", .decl = "checkedProduct" }},
        .allow = &.{},
        .include_tests = false,
        .rule = .{ .no_raw_mul_in_len_guard = {} },
    }};
    var tree = try Ast.parse(std.testing.allocator, src_z, .{ .mode = .zig });
    defer tree.deinit(std.testing.allocator);
    var st = try RunState.init(std.testing.allocator, &rows, &.{});
    defer st.deinit(std.testing.allocator);

    const runs = try qsgate.run(struct {
        fn runCheck(a: std.mem.Allocator, t: *const Ast, rs: []const root.Row, s: *RunState) !void {
            var scratch_arena = std.heap.ArenaAllocator.init(a);
            defer scratch_arena.deinit();
            var rep: root.Report = .{};
            defer rep.deinit(a);
            var walker: Walker = .{
                .allocator = a,
                .scratch = scratch_arena.allocator(),
                .rel_path = "packages/qs_test_support/src/llm_ref.zig",
                .tree = t,
                .rows = rs,
                .computed_allow = &.{},
                .state = s,
                .report = &rep,
                .has_no_raw_mul_in_len_guard_rule = true,
            };
            defer walker.deinit();
            try walker.evalNoRawMulInLenGuardRules();
            try std.testing.expect(rep.findings.items.len >= 2);
        }
    }.runCheck, .{ &tree, &rows, &st });
    try std.testing.expect(runs >= 3);
}

test "error-path: Walker.evalNoOffsetToUnsignedIndexRules" {
    const qsgate = @import("qsgate");
    const src_z: [:0]const u8 =
        \\pub fn f(sp: [*]const f64, s_off: i64, strides: []const i64) f64 {
        \\    const st: usize = @intCast(strides[0]);
        \\    return sp[@intCast(s_off)] + @as(f64, @floatFromInt(st));
        \\}
        \\
    ;
    const rows = [_]root.Row{.{
        .id = "HV-1",
        .added_by = "host-view-1457",
        .scope = &.{"packages/quickmlx/src/"},
        .owners = &.{.{ .path = "packages/quickmlx/src/host_view.zig" }},
        .allow = &.{},
        .include_tests = false,
        .rule = .no_offset_to_unsigned_index,
    }};
    var tree = try Ast.parse(std.testing.allocator, src_z, .{ .mode = .zig });
    defer tree.deinit(std.testing.allocator);
    var st = try RunState.init(std.testing.allocator, &rows, &.{});
    defer st.deinit(std.testing.allocator);

    const runs = try qsgate.run(struct {
        fn runCheck(a: std.mem.Allocator, t: *const Ast, rs: []const root.Row, s: *RunState) !void {
            var scratch_arena = std.heap.ArenaAllocator.init(a);
            defer scratch_arena.deinit();
            var rep: root.Report = .{};
            defer rep.deinit(a);
            var walker: Walker = .{
                .allocator = a,
                .scratch = scratch_arena.allocator(),
                .rel_path = "packages/quickmlx/src/mlx.zig",
                .tree = t,
                .rows = rs,
                .computed_allow = &.{},
                .state = s,
                .report = &rep,
                .has_no_offset_to_unsigned_index_rule = true,
            };
            defer walker.deinit();
            try walker.evalNoOffsetToUnsignedIndexRules();
            try std.testing.expect(rep.findings.items.len >= 2);
        }
    }.runCheck, .{ &tree, &rows, &st });
    try std.testing.expect(runs >= 3);
}

test "error-path: Walker.evalNoLiteralLaunchSizeRules" {
    const qsgate = @import("qsgate");
    const src_z: [:0]const u8 =
        \\pub fn f(enc: anytype, ticket: anytype) !void {
        \\    const tg_x: u32 = @min(@as(u32, 1024), 512);
        \\    try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1024, 1, 1 });
        \\    _ = tg_x;
        \\}
        \\
    ;
    const rows = [_]root.Row{.{
        .id = "TG-1",
        .added_by = "mlx-tg-owner",
        .scope = &.{"packages/quickgroup-ops-host/src/ops.zig"},
        .owners = &.{},
        .allow = &.{},
        .include_tests = false,
        .rule = .{ .no_literal_launch_size = .{ .forbidden_value = 1024 } },
    }};
    var tree = try Ast.parse(std.testing.allocator, src_z, .{ .mode = .zig });
    defer tree.deinit(std.testing.allocator);
    var st = try RunState.init(std.testing.allocator, &rows, &.{});
    defer st.deinit(std.testing.allocator);

    const runs = try qsgate.run(struct {
        fn runCheck(a: std.mem.Allocator, t: *const Ast, rs: []const root.Row, s: *RunState) !void {
            var scratch_arena = std.heap.ArenaAllocator.init(a);
            defer scratch_arena.deinit();
            var rep: root.Report = .{};
            defer rep.deinit(a);
            var walker: Walker = .{
                .allocator = a,
                .scratch = scratch_arena.allocator(),
                .rel_path = "packages/quickgroup-ops-host/src/ops.zig",
                .tree = t,
                .rows = rs,
                .computed_allow = &.{},
                .state = s,
                .report = &rep,
                .has_no_literal_launch_size_rule = true,
            };
            defer walker.deinit();
            try walker.evalNoLiteralLaunchSizeRules();
            try std.testing.expect(rep.findings.items.len >= 2);
        }
    }.runCheck, .{ &tree, &rows, &st });
    try std.testing.expect(runs >= 3);
}

test "error-path: Walker.evalNoCallWithArgRules" {
    const qsgate = @import("qsgate");
    const src_z: [:0]const u8 =
        \\fn f(io: anytype, m: anytype) !void {
        \\    try io.replace(m.NAME, "text");
        \\    try io.replace("name", "text");
        \\    try io.replace("other", m.NAME);
        \\    try io.read(m.NAME);
        \\}
        \\
    ;
    const rows = [_]root.Row{.{
        .id = "ARG-1",
        .added_by = "#2054",
        .scope = &.{"a.zig"},
        .rule = .{ .no_call_with_arg = .{ .callees = &.{.{ .name = "replace", .arg_index = 0 }}, .arg_names = &.{ "NAME", "name" } } },
    }};
    var tree = try Ast.parse(std.testing.allocator, src_z, .{ .mode = .zig });
    defer tree.deinit(std.testing.allocator);
    var st = try RunState.init(std.testing.allocator, &rows, &.{});
    defer st.deinit(std.testing.allocator);

    const runs = try qsgate.run(struct {
        fn runCheck(a: std.mem.Allocator, t: *const Ast, rs: []const root.Row, s: *RunState) !void {
            var scratch_arena = std.heap.ArenaAllocator.init(a);
            defer scratch_arena.deinit();
            var rep: root.Report = .{};
            defer rep.deinit(a);
            var walker: Walker = .{
                .allocator = a,
                .scratch = scratch_arena.allocator(),
                .rel_path = "a.zig",
                .tree = t,
                .rows = rs,
                .computed_allow = &.{},
                .state = s,
                .report = &rep,
                .has_no_call_with_arg_rule = true,
            };
            defer walker.deinit();
            try walker.evalNoCallWithArgRules();
            try std.testing.expectEqual(@as(usize, 2), rep.findings.items.len);
        }
    }.runCheck, .{ &tree, &rows, &st });
    try std.testing.expect(runs >= 2);
}

test "error-path: Walker.evalNoTryInAssignedLiteralRules" {
    const qsgate = @import("qsgate");
    const src_z: [:0]const u8 = "fn bad(x: anytype, a: anytype) !void {\n    x.f = .{ .p = try a.dupe() };\n    x.g.* = .{ .p = a.get() orelse return };\n}\n";
    const rows = [_]root.Row{.{
        .id = "QP-LIT-1",
        .added_by = "#2011",
        .scope = &.{"packages/quickpack/src/"},
        .rule = .no_try_in_assigned_literal,
    }};
    var tree = try Ast.parse(std.testing.allocator, src_z, .{ .mode = .zig });
    defer tree.deinit(std.testing.allocator);
    var st = try RunState.init(std.testing.allocator, &rows, &.{});
    defer st.deinit(std.testing.allocator);

    const runs = try qsgate.run(struct {
        fn runCheck(a: std.mem.Allocator, t: *const Ast, rs: []const root.Row, s: *RunState) !void {
            var scratch_arena = std.heap.ArenaAllocator.init(a);
            defer scratch_arena.deinit();
            var rep: root.Report = .{};
            defer rep.deinit(a);
            var walker: Walker = .{
                .allocator = a,
                .scratch = scratch_arena.allocator(),
                .rel_path = "packages/quickpack/src/fixture.zig",
                .tree = t,
                .rows = rs,
                .computed_allow = &.{},
                .state = s,
                .report = &rep,
                .has_no_try_in_assigned_literal_rule = true,
            };
            defer walker.deinit();
            try walker.evalNoTryInAssignedLiteralRules();
            try std.testing.expectEqual(@as(usize, 2), rep.findings.items.len);
        }
    }.runCheck, .{ &tree, &rows, &st });
    try std.testing.expect(runs >= 3);
}

test "error-path: Walker.evalNoUnrecordedNegOneReturnRules" {
    const qsgate = @import("qsgate");
    const src_z: [:0]const u8 =
        \\pub fn mlx_bad(x: anytype) c_int {
        \\    _ = x catch return -1;
        \\    return @as(c_int, -1);
        \\}
        \\
    ;
    const rows = [_]root.Row{.{
        .id = "ME-1",
        .added_by = "mlx-error-context-1231",
        .scope = &.{"packages/quickmlx/"},
        .owners = &.{},
        .allow = &.{},
        .include_tests = false,
        .rule = .no_unrecorded_neg_one_return,
    }};
    var tree = try Ast.parse(std.testing.allocator, src_z, .{ .mode = .zig });
    defer tree.deinit(std.testing.allocator);
    var st = try RunState.init(std.testing.allocator, &rows, &.{});
    defer st.deinit(std.testing.allocator);

    const runs = try qsgate.run(struct {
        fn runCheck(a: std.mem.Allocator, t: *const Ast, rs: []const root.Row, s: *RunState) !void {
            var scratch_arena = std.heap.ArenaAllocator.init(a);
            defer scratch_arena.deinit();
            var rep: root.Report = .{};
            defer rep.deinit(a);
            var walker: Walker = .{
                .allocator = a,
                .scratch = scratch_arena.allocator(),
                .rel_path = "packages/quickmlx/src/mlx.zig",
                .tree = t,
                .rows = rs,
                .computed_allow = &.{},
                .state = s,
                .report = &rep,
                .has_no_unrecorded_neg_one_return_rule = true,
            };
            defer walker.deinit();
            try walker.evalNoUnrecordedNegOneReturnRules();
            try std.testing.expect(rep.findings.items.len >= 2);
        }
    }.runCheck, .{ &tree, &rows, &st });
    try std.testing.expect(runs >= 3);
}

test "error-path: Walker.evalNoPtrFieldAccessOnAbiTypesRules" {
    const qsgate = @import("qsgate");
    const src_z =
        \\const AliasEv = qe.Event;
        \\const Holder = struct { p: *const AliasEv };
        \\pub fn bad(ev: *const qe.Event, desc: ?*const ext.QsOpDesc, raw: *const anyopaque, h: Holder) void {
        \\    _ = ev.kind;
        \\    if (desc) |d| _ = d.*;
        \\    while (desc) |d| { _ = d.struct_size; break; }
        \\    for (.{ev}) |e| _ = e.kind;
        \\    switch (ev) { else => |e| _ = e.kind }
        \\    const p = @as(*const qe.Event, @ptrCast(raw));
        \\    _ = p.kind;
        \\    _ = h.p.kind;
        \\    _ = @field(ev, "size");
        \\}
        \\
    ;
    const rows = [_]root.Row{.{
        .id = "PLG-COPYIN-ep1-test",
        .added_by = "#896",
        .scope = &.{"packages/"},
        .rule = .{
            .no_ptr_field_access_on_abi_types = .{
                .abi_type_names = &.{ "Event", "QsOpDesc" },
            },
        },
    }};
    var tree = try Ast.parse(std.testing.allocator, src_z, .{ .mode = .zig });
    defer tree.deinit(std.testing.allocator);
    var st = try RunState.init(std.testing.allocator, &rows, &.{});
    defer st.deinit(std.testing.allocator);

    const runs = try qsgate.run(struct {
        fn runCheck(a: std.mem.Allocator, t: *const Ast, rs: []const root.Row, s: *RunState) !void {
            var scratch_arena = std.heap.ArenaAllocator.init(a);
            defer scratch_arena.deinit();
            var rep: root.Report = .{};
            defer rep.deinit(a);
            var walker: Walker = .{
                .allocator = a,
                .scratch = scratch_arena.allocator(),
                .rel_path = "packages/quickserve/src/stream_bridge.zig",
                .tree = t,
                .rows = rs,
                .computed_allow = &.{},
                .state = s,
                .report = &rep,
                .has_no_ptr_field_access_on_abi_types_rule = true,
            };
            defer walker.deinit();
            try walker.initTokenTables();
            try walker.evalNoPtrFieldAccessOnAbiTypesRules();
            try std.testing.expectEqual(@as(usize, 8), rep.findings.items.len);
        }
    }.runCheck, .{ &tree, &rows, &st });
    try std.testing.expect(runs >= 3);
}
