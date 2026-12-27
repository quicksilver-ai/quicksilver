// SPDX-License-Identifier: Apache-2.0
//! Rule EP-1: Error-path test coverage, test-root listing, and shrink-only uncovered ratchet.
//!
//! Operates purely on `std.zig.Ast` via `ast.children` / `ast.decodeIdent` / `ast.decodeStringNode`:
//! - Trigger: container-level functions (and nested functions folded into their enclosing
//!   container-level unit) returning an error union (`!T` or `E!T`) and taking an `Allocator`
//!   parameter or a `self` parameter on a container that holds an `Allocator` field.
//! - Coverage: top-level `test "error-path: P1, P2"` calling each unit `P` inside `qsgate.run`
//!   with exact callee-form binding (bare for free functions, `C.n` qualified or unique non-import
//!   method `x.n` for members), plus same-file call-graph spread.
//! - Listing: every file in scope containing `test` declarations must be reachable from a package
//!   `test_root` through unnamed `test {}` or container-level `comptime {}` force edges.
//! - Ratchet: exact `(path, decl)` match against `spec.uncovered` with `ZC-SCOPE` and `ZC-STALE`
//!   diagnostics, plus `--list-uncovered` Zig literal output for regenerating `ep1_uncovered.zig`.

const std = @import("std");
const Ast = std.zig.Ast;
const root = @import("root.zig");
const ast = @import("ast.zig");

pub const UncoveredEntry = struct {
    path: []u8,
    decl: []u8,

    pub fn deinit(self: *UncoveredEntry, allocator: std.mem.Allocator) void {
        allocator.free(self.path);
        allocator.free(self.decl);
    }
};

const UnitRecord = struct {
    path: []u8,
    decl_path: []u8,
    line: u32,
    col: u32,
    in_rule: bool,
    covered: bool,

    fn deinit(self: *UnitRecord, allocator: std.mem.Allocator) void {
        allocator.free(self.path);
        allocator.free(self.decl_path);
    }
};

const ProdImportRecord = struct {
    from_path: []u8,
    target_path: []u8,
    line: u32,
    col: u32,

    fn deinit(self: *ProdImportRecord, allocator: std.mem.Allocator) void {
        allocator.free(self.from_path);
        allocator.free(self.target_path);
    }
};

const FileListingRecord = struct {
    path: []u8,
    has_tests: bool,
    force_edges: std.ArrayListUnmanaged([]u8) = .empty,

    fn deinit(self: *FileListingRecord, allocator: std.mem.Allocator) void {
        allocator.free(self.path);
        for (self.force_edges.items) |e| allocator.free(e);
        self.force_edges.deinit(allocator);
    }
};

pub const RowState = struct {
    files_seen: std.StringHashMapUnmanaged(void) = .empty,
    listings: std.ArrayListUnmanaged(FileListingRecord) = .empty,
    units: std.ArrayListUnmanaged(UnitRecord) = .empty,
    prod_imports: std.ArrayListUnmanaged(ProdImportRecord) = .empty,

    pub fn deinit(self: *RowState, allocator: std.mem.Allocator) void {
        var it = self.files_seen.keyIterator();
        while (it.next()) |k| allocator.free(k.*);
        self.files_seen.deinit(allocator);
        for (self.listings.items) |*l| l.deinit(allocator);
        self.listings.deinit(allocator);
        for (self.units.items) |*u| u.deinit(allocator);
        self.units.deinit(allocator);
        for (self.prod_imports.items) |*pi| pi.deinit(allocator);
        self.prod_imports.deinit(allocator);
    }
};

pub const State = struct {
    per_row: []RowState,

    pub fn init(allocator: std.mem.Allocator, row_count: usize) !State {
        const per_row = try allocator.alloc(RowState, row_count);
        for (per_row) |*rs| rs.* = .{};
        return .{ .per_row = per_row };
    }

    pub fn deinit(self: *State, allocator: std.mem.Allocator) void {
        for (self.per_row) |*rs| rs.deinit(allocator);
        allocator.free(self.per_row);
    }
};

pub fn pathInScope(rel_path: []const u8, scope: []const []const u8) bool {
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

fn isInList(path: []const u8, list: []const []const u8) bool {
    for (list) |item| {
        if (std.mem.eql(u8, path, item)) return true;
    }
    return false;
}

fn tokenLineCol(tree: *const Ast, tok: Ast.TokenIndex) struct { line: u32, col: u32 } {
    const start = tree.tokenStart(tok);
    var line: u32 = 1;
    var col: u32 = 1;
    for (tree.source[0..start]) |b| {
        if (b == '\n') {
            line += 1;
            col = 1;
        } else {
            col += 1;
        }
    }
    return .{ .line = line, .col = col };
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

fn unwrapGroup(tree: *const Ast, start: Ast.Node.Index) Ast.Node.Index {
    var cur = start;
    while (tree.nodeTag(cur) == .grouped_expression) {
        cur = tree.nodeData(cur).node_and_token[0];
    }
    return cur;
}

fn unwrapPtrAndOpt(tree: *const Ast, start: Ast.Node.Index) Ast.Node.Index {
    var cur = start;
    while (true) {
        cur = unwrapGroup(tree, cur);
        switch (tree.nodeTag(cur)) {
            .optional_type => cur = tree.nodeData(cur).node,
            .ptr_type_aligned,
            .ptr_type_sentinel,
            .ptr_type,
            .ptr_type_bit_range,
            => {
                const pt = tree.fullPtrType(cur) orelse return cur;
                cur = pt.ast.child_type;
            },
            else => return cur,
        }
    }
}

fn unwrapPtrOnly(tree: *const Ast, start: Ast.Node.Index) Ast.Node.Index {
    var cur = start;
    while (true) {
        cur = unwrapGroup(tree, cur);
        switch (tree.nodeTag(cur)) {
            .ptr_type_aligned,
            .ptr_type_sentinel,
            .ptr_type,
            .ptr_type_bit_range,
            => {
                const pt = tree.fullPtrType(cur) orelse return cur;
                cur = pt.ast.child_type;
            },
            else => return cur,
        }
    }
}

fn typeEndsInAllocator(allocator: std.mem.Allocator, tree: *const Ast, type_node: Ast.Node.Index) !bool {
    const inner = unwrapPtrAndOpt(tree, type_node);
    switch (tree.nodeTag(inner)) {
        .identifier => {
            const name = try ast.decodeIdent(allocator, tree.tokenSlice(tree.nodeMainToken(inner)));
            defer allocator.free(name);
            return std.mem.eql(u8, name, "Allocator");
        },
        .field_access => {
            const rhs_tok = tree.nodeData(inner).node_and_token[1];
            const name = try ast.decodeIdent(allocator, tree.tokenSlice(rhs_tok));
            defer allocator.free(name);
            return std.mem.eql(u8, name, "Allocator");
        },
        else => return false,
    }
}

fn returnsErrorUnion(tree: *const Ast, fp: Ast.full.FnProto) bool {
    const rt = fp.ast.return_type.unwrap() orelse return false;
    if (tree.nodeTag(rt) == .error_union) return true;
    const first_tok = tree.firstToken(rt);
    if (first_tok > 0 and tree.tokenTag(first_tok - 1) == .bang) return true;
    return false;
}

fn isBuiltinThis(tree: *const Ast, node: Ast.Node.Index) bool {
    const inner = unwrapGroup(tree, node);
    return switch (tree.nodeTag(inner)) {
        .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(inner)), "@This"),
        else => false,
    };
}

fn extractImportString(allocator: std.mem.Allocator, tree: *const Ast, node: Ast.Node.Index) !?[]u8 {
    const inner = unwrapGroup(tree, node);
    var buf: [2]Ast.Node.Index = undefined;
    const params = tree.builtinCallParams(&buf, inner) orelse return null;
    if (!std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(inner)), "@import")) return null;
    if (params.len != 1) return null;
    const arg = unwrapGroup(tree, params[0]);
    if (tree.nodeTag(arg) != .string_literal) return null;
    return try ast.decodeStringNode(allocator, tree, arg);
}

fn isRelativeZigImport(lit: []const u8) bool {
    return std.mem.endsWith(u8, lit, ".zig");
}

pub fn resolveRelativePath(allocator: std.mem.Allocator, from_rel_path: []const u8, rel_import: []const u8) ![]u8 {
    var parts: std.ArrayListUnmanaged([]const u8) = .empty;
    defer parts.deinit(allocator);

    if (std.fs.path.dirname(from_rel_path)) |dir| {
        var dir_it = std.mem.splitScalar(u8, dir, '/');
        while (dir_it.next()) |seg| {
            if (seg.len == 0 or std.mem.eql(u8, seg, ".")) continue;
            try parts.append(allocator, seg);
        }
    }

    var imp_it = std.mem.splitScalar(u8, rel_import, '/');
    while (imp_it.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".")) continue;
        if (std.mem.eql(u8, seg, "..")) {
            if (parts.items.len > 0) _ = parts.pop();
        } else {
            try parts.append(allocator, seg);
        }
    }

    return std.mem.join(allocator, "/", parts.items);
}

const ContainerInfo = struct {
    name: []const u8,
    decl_path: []const u8,
    has_allocator_field: bool,
    this_aliases: std.ArrayListUnmanaged([]const u8) = .empty,
};

fn scanContainerMembers(
    arena: std.mem.Allocator,
    tree: *const Ast,
    members: []const Ast.Node.Index,
    name: []const u8,
    decl_path: []const u8,
) !ContainerInfo {
    var info: ContainerInfo = .{
        .name = name,
        .decl_path = decl_path,
        .has_allocator_field = false,
    };

    for (members) |m| {
        switch (tree.nodeTag(m)) {
            .container_field_init, .container_field_align, .container_field => {
                if (tree.fullContainerField(m)) |cf| {
                    if (cf.ast.type_expr.unwrap()) |te| {
                        if (try typeEndsInAllocator(arena, tree, te)) {
                            info.has_allocator_field = true;
                        }
                    }
                }
            },
            .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
                if (tree.fullVarDecl(m)) |vd| {
                    if (tree.tokenTag(vd.ast.mut_token) == .keyword_const) {
                        if (vd.ast.init_node.unwrap()) |init_n| {
                            if (isBuiltinThis(tree, init_n)) {
                                const alias_name = try ast.decodeIdent(arena, tree.tokenSlice(vd.ast.mut_token + 1));
                                try info.this_aliases.append(arena, alias_name);
                            }
                        }
                    }
                }
            },
            else => {},
        }
    }
    return info;
}

fn paramMatchesContainer(
    arena: std.mem.Allocator,
    tree: *const Ast,
    type_node: Ast.Node.Index,
    cinfo: *const ContainerInfo,
) !bool {
    const inner = unwrapPtrOnly(tree, type_node);
    if (isBuiltinThis(tree, inner)) return true;
    if (tree.nodeTag(inner) != .identifier) return false;
    const pname = try ast.decodeIdent(arena, tree.tokenSlice(tree.nodeMainToken(inner)));
    if (cinfo.name.len > 0 and std.mem.eql(u8, pname, cinfo.name)) return true;
    for (cinfo.this_aliases.items) |alias| {
        if (std.mem.eql(u8, pname, alias)) return true;
    }
    return false;
}

fn fnMatchesTrigger(
    arena: std.mem.Allocator,
    tree: *const Ast,
    fp: Ast.full.FnProto,
    enclosing_container: ?*const ContainerInfo,
) !bool {
    if (!returnsErrorUnion(tree, fp)) return false;

    var it = fp.iterate(tree);
    var idx: usize = 0;
    while (it.next()) |param| : (idx += 1) {
        if (param.anytype_ellipsis3 != null) continue;
        const te = param.type_expr orelse continue;
        if (try typeEndsInAllocator(arena, tree, te)) return true;
        if (idx == 0) {
            if (enclosing_container) |cinfo| {
                if (cinfo.has_allocator_field and try paramMatchesContainer(arena, tree, te, cinfo)) {
                    return true;
                }
            }
        }
    }
    return false;
}

const FileUnit = struct {
    decl_path: []const u8,
    last_name: []const u8,
    is_member: bool,
    line: u32,
    col: u32,
    in_rule: bool,
    covered: bool = false,
    body_node: Ast.Node.Index,
};

const ReachedCallee = union(enum) {
    bare: []const u8,
    qualified: []const u8,
    method: struct {
        method_name: []const u8,
        root_ident: ?[]const u8,
    },
};

fn dottedAccessChain(arena: std.mem.Allocator, tree: *const Ast, node: Ast.Node.Index) !?struct {
    full: []const u8,
    prefix: []const u8,
    last: []const u8,
    root_ident: ?[]const u8,
} {
    const inner = unwrapGroup(tree, node);
    if (tree.nodeTag(inner) != .field_access) return null;

    var segments: std.ArrayListUnmanaged([]const u8) = .empty;
    var cur = inner;
    var root_ident: ?[]const u8 = null;
    var all_ident_chain = true;

    while (true) {
        cur = unwrapGroup(tree, cur);
        switch (tree.nodeTag(cur)) {
            .field_access => {
                const pair = tree.nodeData(cur).node_and_token;
                const seg = try ast.decodeIdent(arena, tree.tokenSlice(pair[1]));
                try segments.append(arena, seg);
                cur = pair[0];
            },
            .identifier => {
                const seg = try ast.decodeIdent(arena, tree.tokenSlice(tree.nodeMainToken(cur)));
                root_ident = seg;
                try segments.append(arena, seg);
                break;
            },
            else => {
                all_ident_chain = false;
                // Find leftmost identifier if receiver is e.g. `x.foo().bar` or `arr[0].bar`.
                root_ident = try leftmostIdent(arena, tree, cur);
                break;
            },
        }
    }

    if (segments.items.len == 0) return null;
    std.mem.reverse([]const u8, segments.items);
    const last = segments.items[segments.items.len - 1];
    if (!all_ident_chain or segments.items.len < 2) {
        return .{
            .full = "",
            .prefix = "",
            .last = last,
            .root_ident = root_ident,
        };
    }
    const full = try std.mem.join(arena, ".", segments.items);
    const prefix = try std.mem.join(arena, ".", segments.items[0 .. segments.items.len - 1]);
    return .{
        .full = full,
        .prefix = prefix,
        .last = last,
        .root_ident = root_ident,
    };
}

fn leftmostIdent(arena: std.mem.Allocator, tree: *const Ast, start: Ast.Node.Index) !?[]const u8 {
    var cur = start;
    var depth: usize = 0;
    while (depth < 32) : (depth += 1) {
        cur = unwrapGroup(tree, cur);
        switch (tree.nodeTag(cur)) {
            .identifier => return try ast.decodeIdent(arena, tree.tokenSlice(tree.nodeMainToken(cur))),
            .field_access => cur = tree.nodeData(cur).node_and_token[0],
            .deref => cur = tree.nodeData(cur).node,
            .unwrap_optional => cur = tree.nodeData(cur).node_and_token[0],
            .array_access => cur = tree.nodeData(cur).node_and_node[0],
            .call_one, .call_one_comma, .call, .call_comma => {
                var cbuf: [1]Ast.Node.Index = undefined;
                if (tree.fullCall(&cbuf, cur)) |fc| {
                    cur = fc.ast.fn_expr;
                } else return null;
            },
            else => return null,
        }
    }
    return null;
}

fn isQsgateRunCallee(
    arena: std.mem.Allocator,
    tree: *const Ast,
    fn_expr: Ast.Node.Index,
    file_qsgate_aliases: *const std.StringHashMapUnmanaged(void),
    local_qsgate_aliases: *const std.StringHashMapUnmanaged(void),
    local_decls: *const std.StringHashMapUnmanaged(void),
) !bool {
    const inner = unwrapGroup(tree, fn_expr);
    if (tree.nodeTag(inner) != .field_access) return false;
    const pair = tree.nodeData(inner).node_and_token;
    const rhs = try ast.decodeIdent(arena, tree.tokenSlice(pair[1]));
    if (!std.mem.eql(u8, rhs, "run")) return false;

    const lhs = unwrapGroup(tree, pair[0]);
    if (try extractImportString(arena, tree, lhs)) |lit| {
        return std.mem.eql(u8, lit, "qsgate");
    }
    if (tree.nodeTag(lhs) == .identifier) {
        const alias = try ast.decodeIdent(arena, tree.tokenSlice(tree.nodeMainToken(lhs)));
        if (local_qsgate_aliases.contains(alias)) return true;
        if (!local_decls.contains(alias) and file_qsgate_aliases.contains(alias)) return true;
    }
    return false;
}

fn recordCalleeExpr(
    arena: std.mem.Allocator,
    tree: *const Ast,
    expr: Ast.Node.Index,
    file_containers: *const std.StringHashMapUnmanaged(void),
    out: *std.ArrayListUnmanaged(ReachedCallee),
) !void {
    const inner = unwrapGroup(tree, expr);
    switch (tree.nodeTag(inner)) {
        .identifier => {
            const name = try ast.decodeIdent(arena, tree.tokenSlice(tree.nodeMainToken(inner)));
            try out.append(arena, .{ .bare = name });
        },
        .field_access => {
            if (try dottedAccessChain(arena, tree, inner)) |chain| {
                if (chain.prefix.len > 0 and file_containers.contains(chain.prefix)) {
                    try out.append(arena, .{ .qualified = chain.full });
                } else {
                    try out.append(arena, .{ .method = .{
                        .method_name = chain.last,
                        .root_ident = chain.root_ident,
                    } });
                }
            }
        },
        else => {},
    }
}

fn collectReachedCalleesInNode(
    arena: std.mem.Allocator,
    tree: *const Ast,
    node: Ast.Node.Index,
    file_containers: *const std.StringHashMapUnmanaged(void),
    out: *std.ArrayListUnmanaged(ReachedCallee),
) !void {
    switch (tree.nodeTag(node)) {
        .call_one, .call_one_comma, .call, .call_comma => {
            var cbuf: [1]Ast.Node.Index = undefined;
            if (tree.fullCall(&cbuf, node)) |fc| {
                try recordCalleeExpr(arena, tree, fc.ast.fn_expr, file_containers, out);
            }
        },
        else => {},
    }
    var children_buf: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    _ = try ast.children(tree, node, &children_buf, arena);
    for (children_buf.items) |ch| {
        try collectReachedCalleesInNode(arena, tree, ch, file_containers, out);
    }
}

/// Extracts the `try` operand from a direct test-body statement (`try ...`, `_ = try ...`,
/// or `const/var x = try ...`). Swallowed calls (`catch`) and nested control flow (`if`,
/// nested `fn`) do not match (closes masks M1 and M2).
fn directTryExpr(tree: *const Ast, stmt: Ast.Node.Index) ?Ast.Node.Index {
    const expr: Ast.Node.Index = switch (tree.nodeTag(stmt)) {
        .@"try" => stmt,
        .assign => tree.nodeData(stmt).node_and_node[1],
        .simple_var_decl, .local_var_decl, .aligned_var_decl => blk: {
            const vd = tree.fullVarDecl(stmt) orelse return null;
            break :blk vd.ast.init_node.unwrap() orelse return null;
        },
        else => return null,
    };
    const inner = unwrapGroup(tree, expr);
    if (tree.nodeTag(inner) != .@"try") return null;
    return unwrapGroup(tree, tree.nodeData(inner).node);
}

fn collectDirectTryQsgateRuns(
    arena: std.mem.Allocator,
    tree: *const Ast,
    body: Ast.Node.Index,
    file_qsgate_aliases: *const std.StringHashMapUnmanaged(void),
    file_containers: *const std.StringHashMapUnmanaged(void),
    local_qsgate_aliases: *const std.StringHashMapUnmanaged(void),
    local_decls: *const std.StringHashMapUnmanaged(void),
    reached: *std.ArrayListUnmanaged(ReachedCallee),
) !void {
    switch (tree.nodeTag(body)) {
        .block, .block_semicolon, .block_two, .block_two_semicolon => {},
        else => return,
    }
    var stmts: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    _ = try ast.children(tree, body, &stmts, arena);
    for (stmts.items) |stmt| {
        const tried = directTryExpr(tree, stmt) orelse continue;
        switch (tree.nodeTag(tried)) {
            .call_one, .call_one_comma, .call, .call_comma => {
                var cbuf: [1]Ast.Node.Index = undefined;
                if (tree.fullCall(&cbuf, tried)) |fc| {
                    if (try isQsgateRunCallee(arena, tree, fc.ast.fn_expr, file_qsgate_aliases, local_qsgate_aliases, local_decls)) {
                        // Record callees from the first argument only (not `extra_args`, closing mask M3).
                        if (fc.ast.params.len > 0) {
                            const first_arg = unwrapGroup(tree, fc.ast.params[0]);
                            switch (tree.nodeTag(first_arg)) {
                                .identifier, .field_access => try recordCalleeExpr(arena, tree, first_arg, file_containers, reached),
                                else => {},
                            }
                            try collectReachedCalleesInNode(arena, tree, first_arg, file_containers, reached);
                        }
                    }
                }
            },
            else => {},
        }
    }
}

fn collectTestLocalsOnly(
    arena: std.mem.Allocator,
    tree: *const Ast,
    node: Ast.Node.Index,
    local_qsgate_aliases: *std.StringHashMapUnmanaged(void),
    local_decls: *std.StringHashMapUnmanaged(void),
) !void {
    switch (tree.nodeTag(node)) {
        .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
            if (tree.fullVarDecl(node)) |vd| {
                const name = try ast.decodeIdent(arena, tree.tokenSlice(vd.ast.mut_token + 1));
                try local_decls.put(arena, name, {});
                if (tree.tokenTag(vd.ast.mut_token) == .keyword_const) {
                    if (vd.ast.init_node.unwrap()) |init_n| {
                        if (try extractImportString(arena, tree, init_n)) |lit| {
                            if (std.mem.eql(u8, lit, "qsgate")) {
                                try local_qsgate_aliases.put(arena, name, {});
                            }
                        }
                    }
                }
            }
        },
        .fn_decl => {
            const pair = tree.nodeData(node).node_and_node;
            var pbuf: [1]Ast.Node.Index = undefined;
            if (tree.fullFnProto(&pbuf, pair[0])) |fp| {
                if (fp.name_token) |ntok| {
                    const name = try ast.decodeIdent(arena, tree.tokenSlice(ntok));
                    try local_decls.put(arena, name, {});
                }
            }
        },
        else => {},
    }

    var children_buf: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    _ = try ast.children(tree, node, &children_buf, arena);
    for (children_buf.items) |ch| {
        try collectTestLocalsOnly(arena, tree, ch, local_qsgate_aliases, local_decls);
    }
}

fn collectBodyCalleeLastNames(
    arena: std.mem.Allocator,
    tree: *const Ast,
    node: Ast.Node.Index,
    out: *std.StringHashMapUnmanaged(void),
) !void {
    if (tree.nodeTag(node) == .test_decl) return;
    switch (tree.nodeTag(node)) {
        .call_one, .call_one_comma, .call, .call_comma => {
            var cbuf: [1]Ast.Node.Index = undefined;
            if (tree.fullCall(&cbuf, node)) |fc| {
                const callee = unwrapGroup(tree, fc.ast.fn_expr);
                switch (tree.nodeTag(callee)) {
                    .identifier => {
                        const name = try ast.decodeIdent(arena, tree.tokenSlice(tree.nodeMainToken(callee)));
                        try out.put(arena, name, {});
                    },
                    .field_access => {
                        const rhs_tok = tree.nodeData(callee).node_and_token[1];
                        const name = try ast.decodeIdent(arena, tree.tokenSlice(rhs_tok));
                        try out.put(arena, name, {});
                    },
                    else => {},
                }
            }
        },
        else => {},
    }
    var children_buf: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    _ = try ast.children(tree, node, &children_buf, arena);
    for (children_buf.items) |ch| {
        try collectBodyCalleeLastNames(arena, tree, ch, out);
    }
}

fn collectForceEdgesInBlock(
    arena: std.mem.Allocator,
    tree: *const Ast,
    block_node: Ast.Node.Index,
    rel_path: []const u8,
    file_rel_imports: *const std.StringHashMapUnmanaged([]const u8),
    out_edges: *std.StringHashMapUnmanaged(void),
) !void {
    // Only direct statements of a top-level unnamed `test {}` or `comptime {}` block count
    // (closes mask M4: conditional `if (false) { _ = x; }` does not satisfy listing).
    var stmts: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    switch (tree.nodeTag(block_node)) {
        .block, .block_semicolon, .block_two, .block_two_semicolon => {
            _ = try ast.children(tree, block_node, &stmts, arena);
        },
        else => {
            try stmts.append(arena, block_node);
        },
    }
    for (stmts.items) |stmt| {
        switch (tree.nodeTag(stmt)) {
            .assign => {
                const pair = tree.nodeData(stmt).node_and_node;
                const lhs = unwrapGroup(tree, pair[0]);
                if (tree.nodeTag(lhs) == .identifier and std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(lhs)), "_")) {
                    try tryAddForceTarget(arena, tree, pair[1], rel_path, file_rel_imports, out_edges);
                }
            },
            .call_one, .call_one_comma, .call, .call_comma => {
                var cbuf: [1]Ast.Node.Index = undefined;
                if (tree.fullCall(&cbuf, stmt)) |fc| {
                    const callee = unwrapGroup(tree, fc.ast.fn_expr);
                    if (tree.nodeTag(callee) == .field_access) {
                        const rhs_tok = tree.nodeData(callee).node_and_token[1];
                        const rhs = try ast.decodeIdent(arena, tree.tokenSlice(rhs_tok));
                        if (std.mem.eql(u8, rhs, "refAllDecls") and fc.ast.params.len == 1) {
                            try tryAddForceTarget(arena, tree, fc.ast.params[0], rel_path, file_rel_imports, out_edges);
                        }
                    }
                }
            },
            else => {},
        }
    }
}

fn tryAddForceTarget(
    arena: std.mem.Allocator,
    tree: *const Ast,
    target_node: Ast.Node.Index,
    rel_path: []const u8,
    file_rel_imports: *const std.StringHashMapUnmanaged([]const u8),
    out_edges: *std.StringHashMapUnmanaged(void),
) !void {
    const inner = unwrapGroup(tree, target_node);
    if (try extractImportString(arena, tree, inner)) |lit| {
        if (isRelativeZigImport(lit)) {
            const resolved = try resolveRelativePath(arena, rel_path, lit);
            try out_edges.put(arena, resolved, {});
        }
        return;
    }
    if (tree.nodeTag(inner) == .identifier) {
        const ident = try ast.decodeIdent(arena, tree.tokenSlice(tree.nodeMainToken(inner)));
        if (file_rel_imports.get(ident)) |resolved| {
            try out_edges.put(arena, resolved, {});
        }
    }
}

const ProdRelImport = struct { target: []const u8, line: u32, col: u32 };

fn collectProdRelImports(
    arena: std.mem.Allocator,
    tree: *const Ast,
    node: Ast.Node.Index,
    rel_path: []const u8,
    out: *std.ArrayListUnmanaged(ProdRelImport),
) !void {
    if (tree.nodeTag(node) == .test_decl) return;
    if (try extractImportString(arena, tree, node)) |lit| {
        if (isRelativeZigImport(lit)) {
            const resolved = try resolveRelativePath(arena, rel_path, lit);
            const lc = tokenLineCol(tree, tree.nodeMainToken(node));
            try out.append(arena, .{ .target = resolved, .line = lc.line, .col = lc.col });
        }
        return;
    }
    var children_buf: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    _ = try ast.children(tree, node, &children_buf, arena);
    for (children_buf.items) |ch| {
        try collectProdRelImports(arena, tree, ch, rel_path, out);
    }
}

const FileAnalyzer = struct {
    arena: std.mem.Allocator,
    allocator: std.mem.Allocator,
    tree: *const Ast,
    rel_path: []const u8,
    row_id: []const u8,
    is_test_support: bool,
    report: *root.Report,

    file_containers: std.StringHashMapUnmanaged(void) = .empty,
    file_import_bindings: std.StringHashMapUnmanaged([]const u8) = .empty,
    file_rel_imports: std.StringHashMapUnmanaged([]const u8) = .empty,
    file_qsgate_aliases: std.StringHashMapUnmanaged(void) = .empty,
    units: std.ArrayListUnmanaged(FileUnit) = .empty,
    error_path_tests: std.ArrayListUnmanaged(struct {
        name: []const u8,
        body: Ast.Node.Index,
        tok: Ast.TokenIndex,
        top_level: bool,
    }) = .empty,
    has_tests: bool = false,
    force_edges: std.StringHashMapUnmanaged(void) = .empty,

    fn scanRoot(self: *FileAnalyzer) !void {
        const root_decls = self.tree.rootDecls();
        // First pass on root decls: collect file-level `@import` bindings so force blocks
        // anywhere in the file see them regardless of declaration order.
        for (root_decls) |decl| {
            switch (self.tree.nodeTag(decl)) {
                .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
                    if (self.tree.fullVarDecl(decl)) |vd| {
                        if (self.tree.tokenTag(vd.ast.mut_token) == .keyword_const) {
                            const name = try ast.decodeIdent(self.arena, self.tree.tokenSlice(vd.ast.mut_token + 1));
                            if (vd.ast.init_node.unwrap()) |init_n| {
                                if (try extractImportString(self.arena, self.tree, init_n)) |lit| {
                                    try self.file_import_bindings.put(self.arena, name, lit);
                                    if (std.mem.eql(u8, lit, "qsgate")) {
                                        try self.file_qsgate_aliases.put(self.arena, name, {});
                                    } else if (isRelativeZigImport(lit)) {
                                        const resolved = try resolveRelativePath(self.arena, self.rel_path, lit);
                                        try self.file_rel_imports.put(self.arena, name, resolved);
                                    }
                                }
                            }
                        }
                    }
                },
                else => {},
            }
        }

        const root_cinfo = try scanContainerMembers(self.arena, self.tree, root_decls, "", "");
        try self.walkContainerMembers(root_decls, &root_cinfo, 0, null);
    }

    const WalkError = std.mem.Allocator.Error || std.zig.string_literal.ParseError;

    fn walkContainerMembers(
        self: *FileAnalyzer,
        members: []const Ast.Node.Index,
        cinfo: *const ContainerInfo,
        container_depth: usize,
        enclosing_unit_idx: ?usize,
    ) WalkError!void {
        for (members) |member| {
            switch (self.tree.nodeTag(member)) {
                .fn_decl => {
                    const pair = self.tree.nodeData(member).node_and_node;
                    var pbuf: [1]Ast.Node.Index = undefined;
                    const fp = self.tree.fullFnProto(&pbuf, pair[0]) orelse continue;
                    const ntok = fp.name_token orelse continue;
                    const fn_name = try ast.decodeIdent(self.arena, self.tree.tokenSlice(ntok));
                    const matches = try fnMatchesTrigger(self.arena, self.tree, fp, cinfo);

                    if (enclosing_unit_idx) |uidx| {
                        // Nested function folds into enclosing container-level unit.
                        if (matches) self.units.items[uidx].in_rule = true;
                        try self.walkFnBodyForNested(pair[1], uidx);
                    } else if (!self.is_test_support) {
                        const decl_path = if (cinfo.decl_path.len > 0)
                            try std.fmt.allocPrint(self.arena, "{s}.{s}", .{ cinfo.decl_path, fn_name })
                        else
                            fn_name;
                        const lc = tokenLineCol(self.tree, ntok);
                        const uidx = self.units.items.len;
                        try self.units.append(self.arena, .{
                            .decl_path = decl_path,
                            .last_name = fn_name,
                            .is_member = cinfo.decl_path.len > 0,
                            .line = lc.line,
                            .col = lc.col,
                            .in_rule = matches,
                            .body_node = pair[1],
                        });
                        try self.walkFnBodyForNested(pair[1], uidx);
                    }
                },
                .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
                    if (self.tree.fullVarDecl(member)) |vd| {
                        const name = try ast.decodeIdent(self.arena, self.tree.tokenSlice(vd.ast.mut_token + 1));
                        if (vd.ast.init_node.unwrap()) |init_n| {
                            const init_inner = unwrapGroup(self.tree, init_n);
                            if (isContainerDeclTag(self.tree.nodeTag(init_inner))) {
                                var cbuf: [2]Ast.Node.Index = undefined;
                                if (self.tree.fullContainerDecl(&cbuf, init_inner)) |cd| {
                                    const sub_path = if (cinfo.decl_path.len > 0)
                                        try std.fmt.allocPrint(self.arena, "{s}.{s}", .{ cinfo.decl_path, name })
                                    else
                                        name;
                                    if (enclosing_unit_idx == null) {
                                        try self.file_containers.put(self.arena, sub_path, {});
                                    }
                                    const sub_info = try scanContainerMembers(self.arena, self.tree, cd.ast.members, name, sub_path);
                                    try self.walkContainerMembers(cd.ast.members, &sub_info, container_depth + 1, enclosing_unit_idx);
                                }
                            }
                        }
                    }
                },
                .test_decl => {
                    if (enclosing_unit_idx != null) continue;
                    self.has_tests = true;
                    const pair = self.tree.nodeData(member).opt_token_and_node;
                    if (pair[0].unwrap()) |name_tok| {
                        if (self.tree.tokenTag(name_tok) == .string_literal) {
                            const decoded = try std.zig.string_literal.parseAlloc(self.arena, self.tree.tokenSlice(name_tok));
                            if (std.mem.startsWith(u8, decoded, "error-path:")) {
                                try self.error_path_tests.append(self.arena, .{
                                    .name = decoded,
                                    .body = pair[1],
                                    .tok = name_tok,
                                    .top_level = (container_depth == 0),
                                });
                            }
                        }
                    } else if (container_depth == 0) {
                        // Top-level unnamed `test {}` block: always runs, so its direct force edges count (M4).
                        try collectForceEdgesInBlock(self.arena, self.tree, pair[1], self.rel_path, &self.file_rel_imports, &self.force_edges);
                    }
                },
                .@"comptime" => {
                    if (enclosing_unit_idx != null or container_depth != 0) continue;
                    const body = self.tree.nodeData(member).node;
                    try collectForceEdgesInBlock(self.arena, self.tree, body, self.rel_path, &self.file_rel_imports, &self.force_edges);
                },
                else => {},
            }
        }
    }

    fn walkFnBodyForNested(self: *FileAnalyzer, node: Ast.Node.Index, enclosing_unit_idx: usize) WalkError!void {
        switch (self.tree.nodeTag(node)) {
            .test_decl => return,
            .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
                if (self.tree.fullVarDecl(node)) |vd| {
                    const name = try ast.decodeIdent(self.arena, self.tree.tokenSlice(vd.ast.mut_token + 1));
                    if (vd.ast.init_node.unwrap()) |init_n| {
                        const init_inner = unwrapGroup(self.tree, init_n);
                        if (isContainerDeclTag(self.tree.nodeTag(init_inner))) {
                            var cbuf: [2]Ast.Node.Index = undefined;
                            if (self.tree.fullContainerDecl(&cbuf, init_inner)) |cd| {
                                const sub_info = try scanContainerMembers(self.arena, self.tree, cd.ast.members, name, name);
                                try self.walkContainerMembers(cd.ast.members, &sub_info, 1, enclosing_unit_idx);
                                return;
                            }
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
                var cbuf: [2]Ast.Node.Index = undefined;
                if (self.tree.fullContainerDecl(&cbuf, node)) |cd| {
                    const sub_info = try scanContainerMembers(self.arena, self.tree, cd.ast.members, "", "");
                    try self.walkContainerMembers(cd.ast.members, &sub_info, 1, enclosing_unit_idx);
                    return;
                }
            },
            else => {},
        }

        var children_buf: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
        _ = try ast.children(self.tree, node, &children_buf, self.arena);
        for (children_buf.items) |ch| {
            try self.walkFnBodyForNested(ch, enclosing_unit_idx);
        }
    }

    fn evalErrorPathTestsAndSpread(self: *FileAnalyzer) !void {
        if (self.is_test_support) return;

        for (self.error_path_tests.items) |t| {
            const lc = tokenLineCol(self.tree, t.tok);
            if (!t.top_level) {
                const msg = try std.fmt.allocPrint(
                    self.allocator,
                    "test '{s}' must be declared at file top level",
                    .{t.name},
                );
                defer self.allocator.free(msg);
                try self.report.addFinding(self.allocator, self.rel_path, lc.line, lc.col, self.row_id, msg, "");
                continue;
            }

            if (!std.mem.startsWith(u8, t.name, "error-path: ")) {
                const msg = try std.fmt.allocPrint(
                    self.allocator,
                    "test '{s}' must start with 'error-path: ' followed by one or more unit names",
                    .{t.name},
                );
                defer self.allocator.free(msg);
                try self.report.addFinding(self.allocator, self.rel_path, lc.line, lc.col, self.row_id, msg, "");
                continue;
            }

            const rest = t.name["error-path: ".len..];
            var local_qsgate_aliases: std.StringHashMapUnmanaged(void) = .empty;
            var local_decls: std.StringHashMapUnmanaged(void) = .empty;
            try collectTestLocalsOnly(self.arena, self.tree, t.body, &local_qsgate_aliases, &local_decls);

            var reached: std.ArrayListUnmanaged(ReachedCallee) = .empty;
            try collectDirectTryQsgateRuns(
                self.arena,
                self.tree,
                t.body,
                &self.file_qsgate_aliases,
                &self.file_containers,
                &local_qsgate_aliases,
                &local_decls,
                &reached,
            );

            var targets_it = std.mem.splitSequence(u8, rest, ", ");
            var any_target = false;
            while (targets_it.next()) |raw_target| {
                const target = std.mem.trim(u8, raw_target, " \t");
                if (target.len == 0) {
                    const msg = try std.fmt.allocPrint(
                        self.allocator,
                        "test '{s}' contains an empty unit name",
                        .{t.name},
                    );
                    defer self.allocator.free(msg);
                    try self.report.addFinding(self.allocator, self.rel_path, lc.line, lc.col, self.row_id, msg, "");
                    continue;
                }
                any_target = true;

                const unit_idx = self.findUnitIndex(target) orelse {
                    const msg = try std.fmt.allocPrint(
                        self.allocator,
                        "test '{s}' names '{s}' which is not a unit of this file",
                        .{ t.name, target },
                    );
                    defer self.allocator.free(msg);
                    try self.report.addFinding(self.allocator, self.rel_path, lc.line, lc.col, self.row_id, msg, target);
                    continue;
                };

                const u = &self.units.items[unit_idx];
                const k = self.countUnitsWithLastName(u.last_name);
                var bound = false;
                var saw_ambiguous_method = false;

                for (reached.items) |rc| {
                    if (!u.is_member) {
                        switch (rc) {
                            .bare => |bname| {
                                if (std.mem.eql(u8, bname, u.last_name) and !local_decls.contains(u.last_name)) {
                                    bound = true;
                                    break;
                                }
                            },
                            else => {},
                        }
                    } else {
                        switch (rc) {
                            .qualified => |qname| {
                                if (std.mem.eql(u8, qname, u.decl_path)) {
                                    bound = true;
                                    break;
                                }
                            },
                            .method => |m| {
                                if (std.mem.eql(u8, m.method_name, u.last_name)) {
                                    const recv_is_import = if (m.root_ident) |ri| self.file_import_bindings.contains(ri) else false;
                                    if (k == 1 and !recv_is_import) {
                                        bound = true;
                                        break;
                                    } else if (k > 1 and !recv_is_import) {
                                        saw_ambiguous_method = true;
                                    }
                                }
                            },
                            .bare => {},
                        }
                    }
                }

                if (bound) {
                    u.covered = true;
                } else {
                    const msg = if (saw_ambiguous_method)
                        try std.fmt.allocPrint(
                            self.allocator,
                            "test 'error-path: {s}' does not call {s} inside qsgate.run ('{s}' names {d} units in this file: call it as {s}(&x, ...))",
                            .{ target, target, u.last_name, k, target },
                        )
                    else
                        try std.fmt.allocPrint(
                            self.allocator,
                            "test 'error-path: {s}' does not call {s} inside qsgate.run",
                            .{ target, target },
                        );
                    defer self.allocator.free(msg);
                    try self.report.addFinding(self.allocator, self.rel_path, lc.line, lc.col, self.row_id, msg, target);
                }
            }

            if (!any_target) {
                const msg = try std.fmt.allocPrint(
                    self.allocator,
                    "test '{s}' names no unit",
                    .{t.name},
                );
                defer self.allocator.free(msg);
                try self.report.addFinding(self.allocator, self.rel_path, lc.line, lc.col, self.row_id, msg, "");
            }
        }

        // Same-file call-graph spread (fixed point over last names).
        if (self.units.items.len == 0) return;
        const unit_callees = try self.arena.alloc(std.StringHashMapUnmanaged(void), self.units.items.len);
        for (self.units.items, 0..) |u, idx| {
            unit_callees[idx] = .empty;
            try collectBodyCalleeLastNames(self.arena, self.tree, u.body_node, &unit_callees[idx]);
        }

        var changed = true;
        while (changed) {
            changed = false;
            for (self.units.items, 0..) |u, idx| {
                if (!u.covered) continue;
                var cit = unit_callees[idx].keyIterator();
                while (cit.next()) |cname| {
                    for (self.units.items) |*other| {
                        if (!other.covered and std.mem.eql(u8, other.last_name, cname.*)) {
                            other.covered = true;
                            changed = true;
                        }
                    }
                }
            }
        }
    }

    fn findUnitIndex(self: *const FileAnalyzer, decl_path: []const u8) ?usize {
        for (self.units.items, 0..) |u, idx| {
            if (std.mem.eql(u8, u.decl_path, decl_path)) return idx;
        }
        return null;
    }

    fn countUnitsWithLastName(self: *const FileAnalyzer, last_name: []const u8) usize {
        var count: usize = 0;
        for (self.units.items) |u| {
            if (std.mem.eql(u8, u.last_name, last_name)) count += 1;
        }
        return count;
    }
};

pub fn checkFile(
    allocator: std.mem.Allocator,
    scratch: std.mem.Allocator,
    rel_path: []const u8,
    tree: *const Ast,
    rows: []const root.Row,
    ep1_state: *State,
    report: *root.Report,
) !void {
    for (rows, 0..) |row, ri| {
        const spec = switch (row.rule) {
            .error_path_coverage => |s| s,
            else => continue,
        };
        if (!pathInScope(rel_path, row.scope)) continue;

        const rs = &ep1_state.per_row[ri];
        if (!rs.files_seen.contains(rel_path)) {
            const pdup = try allocator.dupe(u8, rel_path);
            errdefer allocator.free(pdup);
            try rs.files_seen.put(allocator, pdup, {});
        }

        const is_ts = isInList(rel_path, spec.test_support);
        var analyzer: FileAnalyzer = .{
            .arena = scratch,
            .allocator = allocator,
            .tree = tree,
            .rel_path = rel_path,
            .row_id = row.id,
            .is_test_support = is_ts,
            .report = report,
        };
        try analyzer.scanRoot();
        try analyzer.evalErrorPathTestsAndSpread();

        // Store listing metadata.
        {
            var lrec: FileListingRecord = .{
                .path = try allocator.dupe(u8, rel_path),
                .has_tests = analyzer.has_tests,
            };
            errdefer lrec.deinit(allocator);
            var eit = analyzer.force_edges.keyIterator();
            while (eit.next()) |e| {
                const edup = try allocator.dupe(u8, e.*);
                errdefer allocator.free(edup);
                try lrec.force_edges.append(allocator, edup);
            }
            try rs.listings.append(allocator, lrec);
        }

        // Store unit records.
        for (analyzer.units.items) |u| {
            const pdup = try allocator.dupe(u8, rel_path);
            errdefer allocator.free(pdup);
            const ddup = try allocator.dupe(u8, u.decl_path);
            errdefer allocator.free(ddup);
            try rs.units.append(allocator, .{
                .path = pdup,
                .decl_path = ddup,
                .line = u.line,
                .col = u.col,
                .in_rule = u.in_rule,
                .covered = u.covered,
            });
        }

        // If this is a production file, record its relative imports to catch `test_support` hiding.
        if (!is_ts and spec.test_support.len > 0) {
            var prod_imps: std.ArrayListUnmanaged(ProdRelImport) = .empty;
            try collectProdRelImports(scratch, tree, .root, rel_path, &prod_imps);
            for (prod_imps.items) |pi| {
                const fdup = try allocator.dupe(u8, rel_path);
                errdefer allocator.free(fdup);
                const tdup = try allocator.dupe(u8, pi.target);
                errdefer allocator.free(tdup);
                try rs.prod_imports.append(allocator, .{
                    .from_path = fdup,
                    .target_path = tdup,
                    .line = pi.line,
                    .col = pi.col,
                });
            }
        }
    }
}

pub fn finalize(
    allocator: std.mem.Allocator,
    rows: []const root.Row,
    ep1_state: *const State,
    report: *root.Report,
    out_uncovered: ?*std.ArrayListUnmanaged(root.PackageUncovered),
) !void {
    for (rows, 0..) |row, ri| {
        const spec = switch (row.rule) {
            .error_path_coverage => |s| s,
            else => continue,
        };
        const rs = &ep1_state.per_row[ri];

        // 1. Verify test_roots and test_support exist and are within scope.
        for (spec.test_roots) |tr| {
            if (!pathInScope(tr, row.scope)) {
                const msg = try std.fmt.allocPrint(allocator, "row '{s}' test_root '{s}' is outside scope", .{ row.id, tr });
                defer allocator.free(msg);
                try report.addFinding(allocator, tr, 1, 1, "ZC-SCOPE", msg, "");
            } else if (!rs.files_seen.contains(tr)) {
                const msg = try std.fmt.allocPrint(allocator, "row '{s}' test_root '{s}' not found", .{ row.id, tr });
                defer allocator.free(msg);
                try report.addFinding(allocator, tr, 1, 1, "ZC-SCOPE", msg, "");
            }
        }
        for (spec.test_support) |ts| {
            if (!pathInScope(ts, row.scope)) {
                const msg = try std.fmt.allocPrint(allocator, "row '{s}' test_support '{s}' is outside scope", .{ row.id, ts });
                defer allocator.free(msg);
                try report.addFinding(allocator, ts, 1, 1, "ZC-SCOPE", msg, "");
            } else if (!rs.files_seen.contains(ts)) {
                const msg = try std.fmt.allocPrint(allocator, "row '{s}' test_support '{s}' not found", .{ row.id, ts });
                defer allocator.free(msg);
                try report.addFinding(allocator, ts, 1, 1, "ZC-SCOPE", msg, "");
            }
        }

        // 2. Reject any production file importing a `test_support` file.
        for (rs.prod_imports.items) |pi| {
            if (isInList(pi.target_path, spec.test_support)) {
                const msg = try std.fmt.allocPrint(
                    allocator,
                    "production file imports test_support file '{s}'",
                    .{pi.target_path},
                );
                defer allocator.free(msg);
                try report.addFinding(allocator, pi.from_path, pi.line, pi.col, row.id, msg, "");
            }
        }

        // 3. Part 3: test-root listing closure via BFS over force edges.
        var listing_map: std.StringHashMapUnmanaged(usize) = .empty;
        defer listing_map.deinit(allocator);
        for (rs.listings.items, 0..) |l, idx| {
            try listing_map.put(allocator, l.path, idx);
        }

        var listed: std.StringHashMapUnmanaged(void) = .empty;
        defer listed.deinit(allocator);
        var queue: std.ArrayListUnmanaged([]const u8) = .empty;
        defer queue.deinit(allocator);

        for (spec.test_roots) |tr| {
            if (rs.files_seen.contains(tr) and !listed.contains(tr)) {
                try listed.put(allocator, tr, {});
                try queue.append(allocator, tr);
            }
        }
        var q_head: usize = 0;
        while (q_head < queue.items.len) : (q_head += 1) {
            const cur = queue.items[q_head];
            if (listing_map.get(cur)) |lidx| {
                for (rs.listings.items[lidx].force_edges.items) |edge| {
                    if (!listed.contains(edge)) {
                        try listed.put(allocator, edge, {});
                        try queue.append(allocator, edge);
                    }
                }
            }
        }

        for (rs.listings.items) |l| {
            if (l.has_tests and !listed.contains(l.path)) {
                const msg = try std.fmt.allocPrint(
                    allocator,
                    "{s} has tests that no test root of {s} lists",
                    .{ l.path, spec.package_name },
                );
                defer allocator.free(msg);
                try report.addFinding(allocator, l.path, 1, 1, row.id, msg, "");
            }
        }

        // 4. Part 4: uncovered list validation & exact-key matching.
        const entry_hits = try allocator.alloc(bool, spec.uncovered.len);
        defer allocator.free(entry_hits);
        @memset(entry_hits, false);

        const entry_invalid = try allocator.alloc(bool, spec.uncovered.len);
        defer allocator.free(entry_invalid);
        @memset(entry_invalid, false);

        var uncovered_map: std.StringHashMapUnmanaged(usize) = .empty;
        defer {
            var it = uncovered_map.keyIterator();
            while (it.next()) |k| allocator.free(k.*);
            uncovered_map.deinit(allocator);
        }

        for (spec.uncovered, 0..) |entry, ei| {
            const decl_str = entry.decl orelse "";
            if (!pathInScope(entry.path, row.scope)) {
                entry_invalid[ei] = true;
                const msg = try std.fmt.allocPrint(
                    allocator,
                    "row '{s}' uncovered entry '{s}' ({s}) is outside scope",
                    .{ row.id, entry.path, decl_str },
                );
                defer allocator.free(msg);
                try report.addFinding(allocator, entry.path, 1, 1, "ZC-SCOPE", msg, decl_str);
                continue;
            }
            const key = try std.fmt.allocPrint(allocator, "{s}\x00{s}", .{ entry.path, decl_str });
            if (uncovered_map.contains(key)) {
                allocator.free(key);
                entry_invalid[ei] = true;
                const msg = try std.fmt.allocPrint(
                    allocator,
                    "{s}: duplicate entry",
                    .{decl_str},
                );
                defer allocator.free(msg);
                try report.addFinding(allocator, entry.path, 1, 1, "ZC-STALE", msg, decl_str);
                continue;
            }
            errdefer allocator.free(key);
            try uncovered_map.put(allocator, key, ei);
        }

        var collected_uncovered: std.ArrayListUnmanaged(UncoveredEntry) = .empty;
        errdefer {
            for (collected_uncovered.items) |*e| e.deinit(allocator);
            collected_uncovered.deinit(allocator);
        }

        for (rs.units.items) |u| {
            if (!u.in_rule) continue;
            const key = try std.fmt.allocPrint(allocator, "{s}\x00{s}", .{ u.path, u.decl_path });
            defer allocator.free(key);

            if (u.covered) {
                if (uncovered_map.get(key)) |ei| {
                    entry_hits[ei] = true;
                    const msg = try std.fmt.allocPrint(
                        allocator,
                        "{s}: unit is covered: remove the entry",
                        .{u.decl_path},
                    );
                    defer allocator.free(msg);
                    try report.addFinding(allocator, u.path, u.line, u.col, "ZC-STALE", msg, u.decl_path);
                }
            } else {
                if (out_uncovered != null) {
                    const pdup = try allocator.dupe(u8, u.path);
                    errdefer allocator.free(pdup);
                    const ddup = try allocator.dupe(u8, u.decl_path);
                    errdefer allocator.free(ddup);
                    try collected_uncovered.append(allocator, .{ .path = pdup, .decl = ddup });
                }
                if (uncovered_map.get(key)) |ei| {
                    entry_hits[ei] = true;
                } else {
                    const msg = try std.fmt.allocPrint(
                        allocator,
                        "{s}: no error-path test and no uncovered entry",
                        .{u.decl_path},
                    );
                    defer allocator.free(msg);
                    try report.addFinding(allocator, u.path, u.line, u.col, row.id, msg, u.decl_path);
                }
            }
        }

        for (spec.uncovered, 0..) |entry, ei| {
            if (entry_invalid[ei] or entry_hits[ei]) continue;
            const decl_str = entry.decl orelse "";
            const msg = try std.fmt.allocPrint(
                allocator,
                "{s}: no such unit in the rule: remove the entry",
                .{decl_str},
            );
            defer allocator.free(msg);
            try report.addFinding(allocator, entry.path, 1, 1, "ZC-STALE", msg, decl_str);
        }

        if (out_uncovered) |out_list| {
            std.mem.sort(UncoveredEntry, collected_uncovered.items, {}, struct {
                fn lessThan(_: void, a: UncoveredEntry, b: UncoveredEntry) bool {
                    const pcmp = std.mem.order(u8, a.path, b.path);
                    if (pcmp != .eq) return pcmp == .lt;
                    return std.mem.order(u8, a.decl, b.decl) == .lt;
                }
            }.lessThan);
            try out_list.append(allocator, .{
                .package_name = spec.package_name,
                .entries = collected_uncovered,
            });
            collected_uncovered = .empty;
        }
    }
}

test "error-path: State.init, checkFile, finalize" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn f(a: std.mem.Allocator) !void {
            const rows = [_]root.Row{.{
                .id = "EP-1-self",
                .added_by = "#962",
                .scope = &.{"pkg/src/"},
                .rule = .{
                    .error_path_coverage = .{
                        .package_name = "pkg",
                        .test_roots = &.{"pkg/src/root.zig"},
                        .test_support = &.{"pkg/src/sup.zig"},
                        .uncovered = &.{
                            .{ .path = "pkg/src/root.zig", .decl = "uncoveredFn" },
                            .{ .path = "pkg/src/root.zig", .decl = "staleEntry" },
                        },
                    },
                },
            }};
            var st = try State.init(a, rows.len);
            defer st.deinit(a);
            var report: root.Report = .{};
            defer report.deinit(a);

            const src: [:0]const u8 =
                \\const std = @import("std");
                \\const gate = @import("qsgate");
                \\const sup = @import("sup.zig");
                \\pub const Holder = struct {
                \\    const Self = @This();
                \\    alloc: std.mem.Allocator,
                \\    pub fn work(self: *Self) !void { _ = self; _ = sup; }
                \\};
                \\pub fn uncoveredFn(al: std.mem.Allocator) !void { _ = al; }
                \\pub fn outer(x: u8) !void {
                \\    const Hooks = struct { fn enter(al: std.mem.Allocator) !void { _ = al; } };
                \\    _ = x;
                \\    _ = Hooks;
                \\}
                \\test { _ = sup; }
                \\test "error-path: Holder.work, outer" {
                \\    _ = try gate.run(struct {
                \\        fn go(al: std.mem.Allocator) !void {
                \\            var h: Holder = .{ .alloc = al };
                \\            try h.work();
                \\            try outer(0);
                \\        }
                \\    }.go, .{});
                \\}
                \\
            ;
            var tree = try Ast.parse(a, src, .{ .mode = .zig });
            defer tree.deinit(a);

            var arena = std.heap.ArenaAllocator.init(a);
            defer arena.deinit();

            try checkFile(a, arena.allocator(), "pkg/src/root.zig", &tree, &rows, &st, &report);

            var out: std.ArrayListUnmanaged(root.PackageUncovered) = .empty;
            defer {
                for (out.items) |*p| p.deinit(a);
                out.deinit(a);
            }
            try finalize(a, &rows, &st, &report, &out);
        }
    }.f, .{});
    try std.testing.expect(runs >= 10);
}
