// SPDX-License-Identifier: Apache-2.0
//! Cross-file `require_twin_namespace` rule (`MO-3`, #919):
//!
//! Derives the set of twin functions directly from each declared module's
//! `pub const <twin_namespace> = struct { pub fn ... }` AST (no hand-maintained function list)
//! and refuses direct references to `<receiver>.<fn>` (or `@field(<receiver>, "<fn>")`) inside
//! scoped files when `<receiver>.<twin_namespace>.<fn>` exists.

const std = @import("std");
const Ast = std.zig.Ast;
const root = @import("root.zig");
const ast = @import("ast.zig");

pub const UseSite = struct {
    mod_idx: usize,
    path: []u8,
    line: u32,
    col: u32,
    decl: []u8,
    recv: []u8,
    fn_name: []u8,

    fn deinit(self: *UseSite, allocator: std.mem.Allocator) void {
        allocator.free(self.path);
        allocator.free(self.decl);
        allocator.free(self.recv);
        allocator.free(self.fn_name);
    }
};

pub const ModuleState = struct {
    seen: bool = false,
    twins: std.StringHashMapUnmanaged(void) = .empty,

    fn deinit(self: *ModuleState, allocator: std.mem.Allocator) void {
        var it = self.twins.keyIterator();
        while (it.next()) |k| allocator.free(k.*);
        self.twins.deinit(allocator);
    }
};

pub const RowState = struct {
    modules: []ModuleState = &.{},
    uses: std.ArrayListUnmanaged(UseSite) = .empty,

    fn deinit(self: *RowState, allocator: std.mem.Allocator) void {
        for (self.modules) |*m| m.deinit(allocator);
        if (self.modules.len > 0) allocator.free(self.modules);
        for (self.uses.items) |*u| u.deinit(allocator);
        self.uses.deinit(allocator);
    }
};

pub const State = struct {
    rows: []RowState = &.{},

    pub fn init(allocator: std.mem.Allocator, rows: []const root.Row) !State {
        const rs = try allocator.alloc(RowState, rows.len);
        errdefer allocator.free(rs);
        for (rs) |*r| r.* = .{};
        var inited: usize = 0;
        errdefer for (rs[0..inited]) |*r| r.deinit(allocator);

        for (rows, 0..) |row, ri| {
            switch (row.rule) {
                .require_twin_namespace => |spec| {
                    rs[ri].modules = try allocator.alloc(ModuleState, spec.modules.len);
                    for (rs[ri].modules) |*m| m.* = .{};
                },
                else => {},
            }
            inited += 1;
        }
        return .{ .rows = rs };
    }

    pub fn deinit(self: *State, allocator: std.mem.Allocator) void {
        for (self.rows) |*r| r.deinit(allocator);
        if (self.rows.len > 0) allocator.free(self.rows);
    }
};

fn tokenLineCol(tree: *const Ast, tok: Ast.TokenIndex) struct { line: u32, col: u32 } {
    const loc = tree.tokenLocation(0, tok);
    return .{
        .line = @intCast(loc.line + 1),
        .col = @intCast(loc.column + 1),
    };
}

fn pathMatches(rel_path: []const u8, target: []const u8) bool {
    return std.mem.eql(u8, rel_path, target);
}

fn pathInScope(rel_path: []const u8, scope: []const []const u8) bool {
    for (scope) |prefix| {
        if (prefix.len == 0 or std.mem.startsWith(u8, rel_path, prefix)) return true;
    }
    return false;
}

/// Extracts `pub fn <name>` declarations inside top-level `pub const <twin_namespace> = struct { ... }`.
fn collectTwinsFromTree(
    allocator: std.mem.Allocator,
    tree: *const Ast,
    twin_namespace: []const u8,
    mod_state: *ModuleState,
) !void {
    mod_state.seen = true;
    for (tree.rootDecls()) |decl_node| {
        const vd = tree.fullVarDecl(decl_node) orelse continue;
        if (vd.visib_token == null) continue;
        if (tree.tokenTag(vd.ast.mut_token) != .keyword_const) continue;
        const name_tok = vd.ast.mut_token + 1;
        if (tree.tokenTag(name_tok) != .identifier) continue;
        if (!std.mem.eql(u8, tree.tokenSlice(name_tok), twin_namespace)) continue;

        const init_node = vd.ast.init_node.unwrap() orelse continue;
        var cbuf: [2]Ast.Node.Index = undefined;
        const cdecl = tree.fullContainerDecl(&cbuf, init_node) orelse continue;
        for (cdecl.ast.members) |m| {
            if (tree.nodeTag(m) != .fn_decl) continue;
            const proto_node = tree.nodeData(m).node_and_node[0];
            var pbuf: [1]Ast.Node.Index = undefined;
            const fp = tree.fullFnProto(&pbuf, proto_node) orelse continue;
            if (fp.visib_token == null) continue;
            const fn_tok = fp.name_token orelse continue;
            const fn_name = try ast.decodeIdent(allocator, tree.tokenSlice(fn_tok));
            const gop = mod_state.twins.getOrPut(allocator, fn_name) catch |err| {
                allocator.free(fn_name);
                return err;
            };
            if (gop.found_existing) allocator.free(fn_name);
        }
    }
}

fn receiverName(tree: *const Ast, lhs_raw: Ast.Node.Index) ?[]const u8 {
    const lhs = ast.unwrapParens(tree, lhs_raw);
    return switch (tree.nodeTag(lhs)) {
        .identifier => tree.tokenSlice(tree.nodeMainToken(lhs)),
        .field_access => blk: {
            const tok = tree.nodeData(lhs).node_and_token[1];
            break :blk tree.tokenSlice(tok);
        },
        else => null,
    };
}

fn matchReceiverModule(spec: root.RequireTwinNamespace, recv: []const u8) ?usize {
    for (spec.modules, 0..) |m, mi| {
        for (m.receivers) |r| {
            if (std.mem.eql(u8, recv, r)) return mi;
        }
    }
    return null;
}

const ScanCtx = struct {
    allocator: std.mem.Allocator,
    scratch: std.mem.Allocator,
    rel_path: []const u8,
    tree: *const Ast,
    row: root.Row,
    spec: root.RequireTwinNamespace,
    row_state: *RowState,
    decl_stack: std.ArrayListUnmanaged([]const u8) = .empty,

    fn currentDecl(self: *const ScanCtx) []const u8 {
        if (self.decl_stack.items.len == 0) return "";
        return self.decl_stack.items[self.decl_stack.items.len - 1];
    }

    fn recordUse(self: *ScanCtx, mod_idx: usize, tok: Ast.TokenIndex, recv: []const u8, fn_name: []const u8) !void {
        const lc = tokenLineCol(self.tree, tok);
        const p = try self.allocator.dupe(u8, self.rel_path);
        errdefer self.allocator.free(p);
        const d = try self.allocator.dupe(u8, self.currentDecl());
        errdefer self.allocator.free(d);
        const r = try self.allocator.dupe(u8, recv);
        errdefer self.allocator.free(r);
        const f = try self.allocator.dupe(u8, fn_name);
        errdefer self.allocator.free(f);
        try self.row_state.uses.append(self.allocator, .{
            .mod_idx = mod_idx,
            .path = p,
            .line = lc.line,
            .col = lc.col,
            .decl = d,
            .recv = r,
            .fn_name = f,
        });
    }

    pub fn enter(self: *ScanCtx, node: Ast.Node.Index) !bool {
        const tag = self.tree.nodeTag(node);
        if (tag == .test_decl and !self.row.include_tests) return false;

        if (tag == .fn_decl) {
            const proto = self.tree.nodeData(node).node_and_node[0];
            var pbuf: [1]Ast.Node.Index = undefined;
            if (self.tree.fullFnProto(&pbuf, proto)) |fp| {
                if (fp.name_token) |nt| {
                    try self.decl_stack.append(self.scratch, self.tree.tokenSlice(nt));
                }
            }
        }

        switch (tag) {
            .field_access => {
                const lhs, const field_tok = self.tree.nodeData(node).node_and_token;
                if (receiverName(self.tree, lhs)) |recv| {
                    if (matchReceiverModule(self.spec, recv)) |mi| {
                        const fn_name = try ast.decodeIdent(self.scratch, self.tree.tokenSlice(field_tok));
                        defer self.scratch.free(fn_name);
                        if (!std.mem.eql(u8, fn_name, self.spec.twin_namespace)) {
                            try self.recordUse(mi, field_tok, recv, fn_name);
                        }
                    }
                }
            },
            .builtin_call, .builtin_call_comma, .builtin_call_two, .builtin_call_two_comma => {
                const bname = self.tree.tokenSlice(self.tree.nodeMainToken(node));
                if (std.mem.eql(u8, bname, "@field")) {
                    var bbuf: [2]Ast.Node.Index = undefined;
                    if (self.tree.builtinCallParams(&bbuf, node)) |params| {
                        if (params.len == 2) {
                            if (receiverName(self.tree, params[0])) |recv| {
                                if (matchReceiverModule(self.spec, recv)) |mi| {
                                    if (try ast.decodeStringNode(self.scratch, self.tree, params[1])) |fn_name| {
                                        defer self.scratch.free(fn_name);
                                        if (!std.mem.eql(u8, fn_name, self.spec.twin_namespace)) {
                                            try self.recordUse(mi, self.tree.nodeMainToken(node), recv, fn_name);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            },
            else => {},
        }
        return true;
    }

    pub fn exit(self: *ScanCtx, node: Ast.Node.Index) error{}!void {
        if (self.tree.nodeTag(node) == .fn_decl) {
            const proto = self.tree.nodeData(node).node_and_node[0];
            var pbuf: [1]Ast.Node.Index = undefined;
            if (self.tree.fullFnProto(&pbuf, proto)) |fp| {
                if (fp.name_token != null and self.decl_stack.items.len > 0) {
                    _ = self.decl_stack.pop();
                }
            }
        }
    }
};

pub fn checkFile(
    allocator: std.mem.Allocator,
    scratch: std.mem.Allocator,
    rel_path: []const u8,
    tree: *const Ast,
    rows: []const root.Row,
    state: *State,
) !void {
    for (rows, 0..) |row, ri| {
        const spec = switch (row.rule) {
            .require_twin_namespace => |s| s,
            else => continue,
        };
        for (spec.modules, 0..) |mod, mi| {
            if (pathMatches(rel_path, mod.path)) {
                try collectTwinsFromTree(allocator, tree, spec.twin_namespace, &state.rows[ri].modules[mi]);
            }
        }
        if (pathInScope(rel_path, row.scope)) {
            var ctx: ScanCtx = .{
                .allocator = allocator,
                .scratch = scratch,
                .rel_path = rel_path,
                .tree = tree,
                .row = row,
                .spec = spec,
                .row_state = &state.rows[ri],
            };
            defer ctx.decl_stack.deinit(scratch);
            try ast.walk(scratch, tree, &ctx, ScanCtx);
        }
    }
}

pub fn finalize(
    allocator: std.mem.Allocator,
    rows: []const root.Row,
    state: *const State,
    report: *root.Report,
) !void {
    for (rows, 0..) |row, ri| {
        const spec = switch (row.rule) {
            .require_twin_namespace => |s| s,
            else => continue,
        };
        const rstate = &state.rows[ri];
        for (spec.modules, 0..) |mod, mi| {
            const mstate = &rstate.modules[mi];
            if (!mstate.seen) {
                const msg = try std.fmt.allocPrint(
                    allocator,
                    "row '{s}' twin module '{s}' was not visited",
                    .{ row.id, mod.path },
                );
                defer allocator.free(msg);
                try report.addFinding(allocator, mod.path, 1, 1, "ZC-SCOPE", msg, "");
            } else if (mstate.twins.count() == 0) {
                const msg = try std.fmt.allocPrint(
                    allocator,
                    "row '{s}' twin module '{s}' has no pub fn declarations in '{s}'",
                    .{ row.id, mod.path, spec.twin_namespace },
                );
                defer allocator.free(msg);
                try report.addFinding(allocator, mod.path, 1, 1, "ZC-SCOPE", msg, spec.twin_namespace);
            }
        }
        for (rstate.uses.items) |u| {
            if (rstate.modules[u.mod_idx].twins.contains(u.fn_name)) {
                const msg = try std.fmt.allocPrint(
                    allocator,
                    "direct reference to native '{s}.{s}' where '{s}.{s}.{s}' exists",
                    .{ u.recv, u.fn_name, u.recv, spec.twin_namespace, u.fn_name },
                );
                defer allocator.free(msg);
                try report.addFinding(allocator, u.path, u.line, u.col, row.id, msg, u.decl);
            }
        }
    }
}

test "error-path: State.init, collectTwinsFromTree, ScanCtx.recordUse, ScanCtx.enter, ScanCtx.exit, checkFile, finalize" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn f(a: std.mem.Allocator) !void {
            const rows = [_]root.Row{.{
                .id = "MO-3",
                .added_by = "test",
                .scope = &.{"packages/quickmlx/src/mlx.zig"},
                .include_tests = false,
                .rule = .{ .require_twin_namespace = .{
                    .twin_namespace = "mlx_abi",
                    .modules = &.{.{ .path = "packages/groups/ops/src/ops.zig", .receivers = &.{"ops"} }},
                } },
            }};
            const ops_src: [:0]const u8 =
                \\pub const mlx_abi = struct {
                \\    pub fn sigmoid() void {}
                \\};
                \\
            ;
            const mlx_src: [:0]const u8 =
                \\fn bad() void {
                \\    ops_host.ops.sigmoid();
                \\    @field(ops_host.ops, "sigmoid")();
                \\}
                \\
            ;
            var ops_tree = try Ast.parse(a, ops_src, .{ .mode = .zig });
            defer ops_tree.deinit(a);
            var mlx_tree = try Ast.parse(a, mlx_src, .{ .mode = .zig });
            defer mlx_tree.deinit(a);

            var st = try State.init(a, &rows);
            defer st.deinit(a);
            try checkFile(a, a, "packages/groups/ops/src/ops.zig", &ops_tree, &rows, &st);
            try checkFile(a, a, "packages/quickmlx/src/mlx.zig", &mlx_tree, &rows, &st);
            var rep: root.Report = .{};
            defer rep.deinit(a);
            try finalize(a, &rows, &st, &rep);
            // Direct member calls so EP-1 binds ScanCtx.{recordUse,enter,exit} + collectTwinsFromTree.
            var ms: ModuleState = .{};
            defer ms.deinit(a);
            try collectTwinsFromTree(a, &ops_tree, "mlx_abi", &ms);
            var ctx: ScanCtx = .{
                .allocator = a,
                .scratch = a,
                .rel_path = "packages/quickmlx/src/mlx.zig",
                .tree = &mlx_tree,
                .row = rows[0],
                .spec = rows[0].rule.require_twin_namespace,
                .row_state = &st.rows[0],
            };
            defer ctx.decl_stack.deinit(a);
            try ctx.recordUse(0, 0, "ops", "sigmoid");
            _ = try ctx.enter(mlx_tree.rootDecls()[0]);
            try ctx.exit(mlx_tree.rootDecls()[0]);
        }
    }.f, .{});
    try std.testing.expect(runs > 0);
}
