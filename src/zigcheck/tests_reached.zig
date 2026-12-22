// SPDX-License-Identifier: Apache-2.0
//! Cross-file test-reachability engine (`Rule.tests_reached`, row `T-REACH`, #469).
//!
//! Ensures every `.zig` file in scope that contains a `test` declaration is either a test root
//! registered through the root `build.zig` helper (`addQsTest`) or transitively referenced from a
//! reached file through container-level relative `@import("...zig")` edges (`_ = x;`,
//! `_ = @import("...zig");`, `_ = a.b;`, or `std.testing.refAllDecls[Recursive](...)` inside
//! container-level `test` or `comptime` declarations).
//!
//! Fails closed when:
//! - `build.zig` or its `addQsTest` helper is missing,
//! - any direct `.addTest(...)` call appears outside `addQsTest` in root `build.zig`,
//! - any `addQsTest` module argument does not resolve to a `b.path("...")` literal (directly or
//!   through a declared `build.zig.zon` dependency's `b.addModule`), or
//! - any in-scope test-bearing file is unreached (unless matched by a shrink-only `allow` row).

const std = @import("std");
const Ast = std.zig.Ast;
const root = @import("root.zig");
const ast = @import("ast.zig");
const walk = @import("walk.zig");

pub const UNREACHED_ALLOW_NAME: []const u8 = "unreached_test";

const BuildVal = union(enum) {
    path: []const u8,
    dep: []const u8,
    pkg_mod: struct {
        dep_name: []const u8,
        mod_name: []const u8,
    },
    exe_path: []const u8,
    exe_pkg_mod: struct {
        dep_name: []const u8,
        mod_name: []const u8,
    },
    fn_struct: []const u8,
    null_val,
    unknown,

    fn eql(a: BuildVal, b: BuildVal) bool {
        return switch (a) {
            .path => |ap| switch (b) {
                .path => |bp| std.mem.eql(u8, ap, bp),
                else => false,
            },
            .dep => |ad| switch (b) {
                .dep => |bd| std.mem.eql(u8, ad, bd),
                else => false,
            },
            .pkg_mod => |am| switch (b) {
                .pkg_mod => |bm| std.mem.eql(u8, am.dep_name, bm.dep_name) and std.mem.eql(u8, am.mod_name, bm.mod_name),
                else => false,
            },
            .exe_path => |ap| switch (b) {
                .exe_path => |bp| std.mem.eql(u8, ap, bp),
                else => false,
            },
            .exe_pkg_mod => |am| switch (b) {
                .exe_pkg_mod => |bm| std.mem.eql(u8, am.dep_name, bm.dep_name) and std.mem.eql(u8, am.mod_name, bm.mod_name),
                else => false,
            },
            .fn_struct => |af| switch (b) {
                .fn_struct => |bf| std.mem.eql(u8, af, bf),
                else => false,
            },
            .null_val => b == .null_val,
            .unknown => false,
        };
    }

    fn mergeBranches(a: BuildVal, b: BuildVal) BuildVal {
        if (a == .null_val) return b;
        if (b == .null_val) return a;
        if (a.eql(b)) return a;
        return .unknown;
    }
};

const RootCandidate = union(enum) {
    path: struct {
        file: []const u8,
        line: u32,
        col: u32,
    },
    pkg_mod: struct {
        dep_name: []const u8,
        mod_name: []const u8,
        line: u32,
        col: u32,
    },
};

const RowFinding = struct {
    path: []const u8,
    line: u32,
    col: u32,
    message: []const u8,
};

const RowBuildInfo = struct {
    build_zig_seen: bool = false,
    helper_fn_seen: bool = false,
    roots: std.ArrayListUnmanaged(RootCandidate) = .empty,
    build_findings: std.ArrayListUnmanaged(RowFinding) = .empty,
};

const RefKind = union(enum) {
    direct: []const u8,
    symbol_path: []const []const u8,
};

const FileInfo = struct {
    rel_path: []const u8,
    has_test: bool = false,
    first_test_line: u32 = 1,
    first_test_col: u32 = 1,
    /// Top-level `const x = @import("rel.zig");` -> normalized target path.
    imports: std.StringHashMapUnmanaged([]const u8) = .empty,
    /// Top-level `const a = struct { const b = @import("rel.zig"); };`
    /// Key = `"a\x00b"`, value = normalized target path.
    nested_imports: std.StringHashMapUnmanaged([]const u8) = .empty,
    /// Top-level `const x = a.b...;` re-export paths (length >= 1).
    reexports: std.StringHashMapUnmanaged([]const []const u8) = .empty,
    /// Test-reaching references inside container-level `test` or `comptime` blocks.
    refs: std.ArrayListUnmanaged(RefKind) = .empty,
};

pub const State = struct {
    arena: std.heap.ArenaAllocator,
    active: bool,
    has_build_zig_zon: bool = false,
    dep_dirs: std.StringHashMapUnmanaged([]const u8) = .empty,
    /// Key = `"<pkg_build_zig>\x00<mod_name>"`, value = normalized repo-relative root file path.
    pkg_modules: std.StringHashMapUnmanaged([]const u8) = .empty,
    files: std.StringHashMapUnmanaged(FileInfo) = .empty,
    file_order: std.ArrayListUnmanaged([]const u8) = .empty,
    row_builds: []RowBuildInfo,

    pub fn init(allocator: std.mem.Allocator, rows: []const root.Row) !State {
        var active = false;
        for (rows) |row| {
            if (row.rule == .tests_reached) {
                active = true;
                break;
            }
        }
        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const a = arena.allocator();
        const row_builds: []RowBuildInfo = if (active)
            try a.alloc(RowBuildInfo, rows.len)
        else
            &.{};
        for (row_builds) |*rb| rb.* = .{};
        return .{
            .arena = arena,
            .active = active,
            .row_builds = row_builds,
        };
    }

    pub fn deinit(self: *State) void {
        self.arena.deinit();
    }
};

fn tokenLineCol(tree: *const Ast, tok: Ast.TokenIndex) struct { line: u32, col: u32 } {
    const loc = tree.tokenLocation(0, tok);
    return .{
        .line = @intCast(loc.line + 1),
        .col = @intCast(loc.column + 1),
    };
}

/// Normalizes `rel_path` relative to `base_dir` (which may be empty for repo root).
/// Returns `null` if `rel_path` is empty, absolute, or escapes above the repo root via `..`.
fn normalizeJoinedPath(allocator: std.mem.Allocator, base_dir: []const u8, rel_path: []const u8) !?[]const u8 {
    if (rel_path.len == 0 or rel_path[0] == '/') return null;
    var segs: std.ArrayListUnmanaged([]const u8) = .empty;
    defer segs.deinit(allocator);

    if (base_dir.len > 0) {
        var bit = std.mem.splitScalar(u8, base_dir, '/');
        while (bit.next()) |seg| {
            if (seg.len == 0 or std.mem.eql(u8, seg, ".")) continue;
            if (std.mem.eql(u8, seg, "..")) {
                if (segs.items.len == 0) return null;
                _ = segs.pop();
            } else {
                try segs.append(allocator, seg);
            }
        }
    }

    var rit = std.mem.splitScalar(u8, rel_path, '/');
    while (rit.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".")) continue;
        if (std.mem.eql(u8, seg, "..")) {
            if (segs.items.len == 0) return null;
            _ = segs.pop();
        } else {
            try segs.append(allocator, seg);
        }
    }

    if (segs.items.len == 0) return null;
    return try std.mem.join(allocator, "/", segs.items);
}

fn dirName(path: []const u8) []const u8 {
    if (std.mem.lastIndexOfScalar(u8, path, '/')) |idx| {
        return path[0..idx];
    }
    return "";
}

/// Resolves a relative `.zig` import path against `from_file`.
/// Module-name imports (not ending in `.zig`) and escaping paths return `null`.
fn resolveRelativeZigImport(allocator: std.mem.Allocator, from_file: []const u8, raw_import: []const u8) !?[]const u8 {
    if (!walk.isZigFilename(raw_import)) return null;
    return try normalizeJoinedPath(allocator, dirName(from_file), raw_import);
}

/// Parses `build.zig.zon` (when present at repo root) and records `.dependencies.<name>.path`.
pub fn loadBuildZigZon(
    allocator: std.mem.Allocator,
    zon_bytes: []const u8,
    state: *State,
    report: *root.Report,
) !void {
    if (!state.active) return;

    if (zon_bytes.len > walk.MAX_FILE_BYTES) {
        try report.addFinding(allocator, "build.zig.zon", 1, 1, "ZC-BYTES", "build.zig.zon exceeds 16 MiB limit", "");
        return;
    }
    if (std.mem.indexOfScalar(u8, zon_bytes, 0) != null) {
        try report.addFinding(allocator, "build.zig.zon", 1, 1, "ZC-BYTES", "NUL byte in build.zig.zon", "");
        return;
    }
    if (!std.unicode.utf8ValidateSlice(zon_bytes)) {
        try report.addFinding(allocator, "build.zig.zon", 1, 1, "ZC-BYTES", "invalid UTF-8 in build.zig.zon", "");
        return;
    }

    const source_z = try allocator.allocSentinel(u8, zon_bytes.len, 0);
    defer allocator.free(source_z);
    @memcpy(source_z, zon_bytes);

    var scratch_arena = std.heap.ArenaAllocator.init(allocator);
    defer scratch_arena.deinit();
    const scratch = scratch_arena.allocator();

    var tree = try Ast.parse(scratch, source_z, .{ .mode = .zon });
    if (tree.errors.len > 0) {
        const lc = tokenLineCol(&tree, tree.errors[0].token);
        try report.addFinding(allocator, "build.zig.zon", lc.line, lc.col, "ZC-PARSE", "parse error in build.zig.zon", "");
        return;
    }

    state.has_build_zig_zon = true;
    const a = state.arena.allocator();

    const decls = tree.rootDecls();
    if (decls.len == 0) return;
    const top_node = ast.unwrapParens(&tree, decls[0]);
    var sbuf: [2]Ast.Node.Index = undefined;
    const top_si = tree.fullStructInit(&sbuf, top_node) orelse return;
    const deps_node = findStructField(&tree, scratch, top_si.ast.fields, "dependencies") catch return orelse return;
    var dbuf: [2]Ast.Node.Index = undefined;
    const deps_si = tree.fullStructInit(&dbuf, ast.unwrapParens(&tree, deps_node)) orelse return;

    for (deps_si.ast.fields) |dep_val| {
        const dep_name = try structFieldName(&tree, scratch, dep_val) orelse continue;
        var pbuf: [2]Ast.Node.Index = undefined;
        const dep_si = tree.fullStructInit(&pbuf, ast.unwrapParens(&tree, dep_val)) orelse continue;
        const path_node = try findStructField(&tree, scratch, dep_si.ast.fields, "path") orelse continue;
        const raw_path = try ast.decodeStringNode(scratch, &tree, ast.unwrapNameExpr(&tree, path_node)) orelse continue;
        const norm = try normalizeJoinedPath(a, "", raw_path) orelse continue;
        try state.dep_dirs.put(a, try a.dupe(u8, dep_name), norm);
    }
}

fn structFieldName(tree: *const Ast, allocator: std.mem.Allocator, val_node: Ast.Node.Index) !?[]u8 {
    const val_first = tree.firstToken(val_node);
    if (val_first < 2) return null;
    if (tree.tokenTag(val_first - 1) != .equal) return null;
    const field_tok = val_first - 2;
    if (tree.tokenTag(field_tok) != .identifier) return null;
    return try ast.decodeIdent(allocator, tree.tokenSlice(field_tok));
}

fn findStructField(
    tree: *const Ast,
    allocator: std.mem.Allocator,
    fields: []const Ast.Node.Index,
    want: []const u8,
) !?Ast.Node.Index {
    for (fields) |val_node| {
        const name = try structFieldName(tree, allocator, val_node) orelse continue;
        if (std.mem.eql(u8, name, want)) return val_node;
    }
    return null;
}

const Scope = struct {
    vars: std.StringHashMapUnmanaged(BuildVal) = .empty,
};

const BuildEval = struct {
    a: std.mem.Allocator,
    scratch: std.mem.Allocator,
    tree: *const Ast,
    base_dir: []const u8,
    rel_path: []const u8,
    test_helper: ?[]const u8,
    in_helper_fn: bool = false,
    scopes: std.ArrayListUnmanaged(Scope) = .empty,
    /// Map of `<fn_name>\x00<field_name>` -> `BuildVal` collected from top-level helper fns.
    fn_return_fields: std.StringHashMapUnmanaged(BuildVal) = .empty,
    /// Set of top-level helper fn names that returned a struct init literal.
    fn_returns_struct: std.StringHashMapUnmanaged(void) = .empty,
    /// Active labeled block stack for collecting `break :label <val>`.
    block_labels: std.ArrayListUnmanaged([]const u8) = .empty,
    block_breaks: std.ArrayListUnmanaged(struct {
        has_value: bool = false,
        val: BuildVal = .unknown,
    }) = .empty,
    /// When analyzing root `build.zig`, records `addQsTest` roots and findings.
    row_build: ?*RowBuildInfo = null,
    /// When analyzing package `build.zig`, records `b.addModule` exports.
    pkg_modules: ?*std.StringHashMapUnmanaged([]const u8) = null,

    fn pushScope(self: *BuildEval) !void {
        try self.scopes.append(self.scratch, .{});
    }

    fn popScope(self: *BuildEval) void {
        _ = self.scopes.pop();
    }

    fn bindLocal(self: *BuildEval, name: []const u8, val: BuildVal) !void {
        if (self.scopes.items.len == 0) return;
        const top = &self.scopes.items[self.scopes.items.len - 1];
        try top.vars.put(self.scratch, try self.scratch.dupe(u8, name), val);
    }

    fn assignLocal(self: *BuildEval, name: []const u8, val: BuildVal, conditional: bool) !void {
        var i: usize = self.scopes.items.len;
        while (i > 0) {
            i -= 1;
            if (self.scopes.items[i].vars.getPtr(name)) |ptr| {
                ptr.* = if (conditional) ptr.*.mergeBranches(val) else val;
                return;
            }
        }
    }

    fn lookupLocal(self: *const BuildEval, name: []const u8) BuildVal {
        if (std.mem.eql(u8, name, "null")) return .null_val;
        var i: usize = self.scopes.items.len;
        while (i > 0) {
            i -= 1;
            if (self.scopes.items[i].vars.get(name)) |v| return v;
        }
        return .unknown;
    }

    fn recordFinding(self: *BuildEval, tok: Ast.TokenIndex, msg: []const u8) !void {
        const rb = self.row_build orelse return;
        const lc = tokenLineCol(self.tree, tok);
        try rb.build_findings.append(self.a, .{
            .path = try self.a.dupe(u8, self.rel_path),
            .line = lc.line,
            .col = lc.col,
            .message = try self.a.dupe(u8, msg),
        });
    }

    fn extractBPathLiteral(self: *BuildEval, expr: Ast.Node.Index) !?[]const u8 {
        const cur = ast.unwrapNameExpr(self.tree, expr);
        var cbuf: [1]Ast.Node.Index = undefined;
        const call = self.tree.fullCall(&cbuf, cur) orelse return null;
        if (call.ast.params.len != 1) return null;
        const callee = ast.unwrapParens(self.tree, call.ast.fn_expr);
        if (self.tree.nodeTag(callee) != .field_access) return null;
        const fa = self.tree.nodeData(callee).node_and_token;
        const method = try ast.decodeIdent(self.scratch, self.tree.tokenSlice(fa[1]));
        if (!std.mem.eql(u8, method, "path")) return null;
        const raw = try ast.decodeStringNode(self.scratch, self.tree, ast.unwrapNameExpr(self.tree, call.ast.params[0])) orelse return null;
        return try normalizeJoinedPath(self.a, self.base_dir, raw);
    }

    fn evalExpr(self: *BuildEval, node: Ast.Node.Index, record_calls: bool, conditional: bool) anyerror!BuildVal {
        const tree = self.tree;
        switch (tree.nodeTag(node)) {
            .grouped_expression => return try self.evalExpr(tree.nodeData(node).node_and_token[0], record_calls, conditional),
            .unwrap_optional => return try self.evalExpr(tree.nodeData(node).node_and_token[0], record_calls, conditional),
            .@"try", .@"comptime", .@"nosuspend" => return try self.evalExpr(tree.nodeData(node).node, record_calls, conditional),
            .identifier => {
                const name = try ast.decodeIdent(self.scratch, tree.tokenSlice(tree.nodeMainToken(node)));
                return self.lookupLocal(name);
            },
            .field_access => {
                const fa = tree.nodeData(node).node_and_token;
                const lhs = try self.evalExpr(fa[0], record_calls, conditional);
                const field = try ast.decodeIdent(self.scratch, tree.tokenSlice(fa[1]));
                switch (lhs) {
                    .fn_struct => |fn_name| {
                        const key = try std.fmt.allocPrint(self.scratch, "{s}\x00{s}", .{ fn_name, field });
                        return self.fn_return_fields.get(key) orelse .unknown;
                    },
                    .exe_path => |p| {
                        if (std.mem.eql(u8, field, "root_module")) return .{ .path = p };
                        return .unknown;
                    },
                    .exe_pkg_mod => |pm| {
                        if (std.mem.eql(u8, field, "root_module")) return .{ .pkg_mod = .{ .dep_name = pm.dep_name, .mod_name = pm.mod_name } };
                        return .unknown;
                    },
                    else => return .unknown,
                }
            },
            .struct_init_one,
            .struct_init_one_comma,
            .struct_init_dot_two,
            .struct_init_dot_two_comma,
            .struct_init_dot,
            .struct_init_dot_comma,
            .struct_init,
            .struct_init_comma,
            => {
                var sbuf: [2]Ast.Node.Index = undefined;
                const si = tree.fullStructInit(&sbuf, node) orelse return .unknown;
                // Visit field values for side-effecting calls (`addQsTest`, `addTest`) if recording.
                if (record_calls) {
                    for (si.ast.fields) |fv| {
                        _ = try self.evalExpr(fv, true, conditional);
                    }
                }
                if (try findStructField(tree, self.scratch, si.ast.fields, "root_source_file")) |rsf| {
                    if (try self.extractBPathLiteral(rsf)) |p| {
                        return .{ .path = p };
                    }
                }
                return .unknown;
            },
            .call_one, .call_one_comma, .call, .call_comma => {
                var cbuf: [1]Ast.Node.Index = undefined;
                const call = tree.fullCall(&cbuf, node) orelse return .unknown;
                const callee = ast.unwrapParens(tree, call.ast.fn_expr);

                // First inspect arguments for nested calls (e.g. `b.addRunArtifact(addQsTest(...))`).
                if (record_calls) {
                    for (call.ast.params) |arg| {
                        _ = try self.evalExpr(arg, true, conditional);
                    }
                }

                if (tree.nodeTag(callee) == .identifier) {
                    const fn_name = try ast.decodeIdent(self.scratch, tree.tokenSlice(tree.nodeMainToken(callee)));
                    if (record_calls) {
                        if (self.row_build != null and !self.in_helper_fn and std.mem.eql(u8, fn_name, "addTest")) {
                            const helper = self.test_helper orelse "addQsTest";
                            const msg = try std.fmt.allocPrint(
                                self.scratch,
                                "direct addTest() call outside '{s}' is forbidden; use '{s}'",
                                .{ helper, helper },
                            );
                            try self.recordFinding(tree.nodeMainToken(callee), msg);
                        }
                        if (self.test_helper) |helper| {
                            if (std.mem.eql(u8, fn_name, helper)) {
                                if (call.ast.params.len < 3) {
                                    try self.recordFinding(tree.nodeMainToken(callee), "addQsTest call is missing root_module argument");
                                } else {
                                    const mod_expr = call.ast.params[2];
                                    const mod_val = try self.evalExpr(mod_expr, false, conditional);
                                    const lc = tokenLineCol(tree, tree.nodeMainToken(mod_expr));
                                    const rb = self.row_build.?;
                                    switch (mod_val) {
                                        .path => |p| try rb.roots.append(self.a, .{ .path = .{ .file = p, .line = lc.line, .col = lc.col } }),
                                        .pkg_mod => |pm| try rb.roots.append(self.a, .{ .pkg_mod = .{ .dep_name = pm.dep_name, .mod_name = pm.mod_name, .line = lc.line, .col = lc.col } }),
                                        else => try self.recordFinding(
                                            tree.nodeMainToken(mod_expr),
                                            "addQsTest root_module does not resolve to a b.path(\"...\") literal",
                                        ),
                                    }
                                }
                            }
                        }
                    }
                    if (self.fn_returns_struct.contains(fn_name)) {
                        return .{ .fn_struct = try self.a.dupe(u8, fn_name) };
                    }
                    return .unknown;
                }

                if (tree.nodeTag(callee) == .field_access) {
                    const fa = tree.nodeData(callee).node_and_token;
                    const method = try ast.decodeIdent(self.scratch, tree.tokenSlice(fa[1]));

                    if (record_calls and self.row_build != null and !self.in_helper_fn and std.mem.eql(u8, method, "addTest")) {
                        const helper = self.test_helper orelse "addQsTest";
                        const msg = try std.fmt.allocPrint(
                            self.scratch,
                            "direct addTest() call outside '{s}' is forbidden; use '{s}'",
                            .{ helper, helper },
                        );
                        try self.recordFinding(fa[1], msg);
                    }

                    if (std.mem.eql(u8, method, "createModule") and call.ast.params.len >= 1) {
                        return try self.evalExpr(call.ast.params[0], false, conditional);
                    }
                    if (std.mem.eql(u8, method, "addModule") and call.ast.params.len >= 2) {
                        const mod_val = try self.evalExpr(call.ast.params[1], false, conditional);
                        if (self.pkg_modules) |pm_map| {
                            if (try ast.decodeStringNode(self.scratch, tree, ast.unwrapNameExpr(tree, call.ast.params[0]))) |mod_name| {
                                if (mod_val == .path) {
                                    const key = try std.fmt.allocPrint(self.a, "{s}\x00{s}", .{ self.rel_path, mod_name });
                                    try pm_map.put(self.a, key, mod_val.path);
                                }
                            }
                        }
                        return mod_val;
                    }
                    if ((std.mem.eql(u8, method, "dependency") or std.mem.eql(u8, method, "lazyDependency")) and call.ast.params.len >= 1) {
                        if (try ast.decodeStringNode(self.scratch, tree, ast.unwrapNameExpr(tree, call.ast.params[0]))) |dep_name| {
                            return .{ .dep = try self.a.dupe(u8, dep_name) };
                        }
                        return .unknown;
                    }
                    if (std.mem.eql(u8, method, "module") and call.ast.params.len >= 1) {
                        const recv = try self.evalExpr(fa[0], false, conditional);
                        if (recv == .dep) {
                            if (try ast.decodeStringNode(self.scratch, tree, ast.unwrapNameExpr(tree, call.ast.params[0]))) |mod_name| {
                                return .{ .pkg_mod = .{
                                    .dep_name = recv.dep,
                                    .mod_name = try self.a.dupe(u8, mod_name),
                                } };
                            }
                        }
                        return .unknown;
                    }
                    if (std.mem.eql(u8, method, "addExecutable") and call.ast.params.len >= 1) {
                        var sbuf: [2]Ast.Node.Index = undefined;
                        if (tree.fullStructInit(&sbuf, ast.unwrapParens(tree, call.ast.params[0]))) |si| {
                            if (try findStructField(tree, self.scratch, si.ast.fields, "root_module")) |rm| {
                                const rm_val = try self.evalExpr(rm, false, conditional);
                                return switch (rm_val) {
                                    .path => |p| .{ .exe_path = p },
                                    .pkg_mod => |pm| .{ .exe_pkg_mod = .{ .dep_name = pm.dep_name, .mod_name = pm.mod_name } },
                                    else => .unknown,
                                };
                            }
                        }
                        return .unknown;
                    }
                    // Also inspect receiver expression for nested calls if recording.
                    if (record_calls) {
                        _ = try self.evalExpr(fa[0], true, conditional);
                    }
                }
                return .unknown;
            },
            .if_simple, .@"if" => {
                const fi = tree.fullIf(node).?;
                const cond_val = try self.evalExpr(fi.ast.cond_expr, record_calls, conditional);
                try self.pushScope();
                if (fi.payload_token) |pt| {
                    const ident_tok = if (tree.tokenTag(pt) == .asterisk) pt + 1 else pt;
                    if (tree.tokenTag(ident_tok) == .identifier) {
                        const pname = try ast.decodeIdent(self.scratch, tree.tokenSlice(ident_tok));
                        try self.bindLocal(pname, cond_val);
                    }
                }
                const then_val = try self.evalExpr(fi.ast.then_expr, record_calls, true);
                self.popScope();

                if (fi.ast.else_expr.unwrap()) |else_node| {
                    try self.pushScope();
                    const else_val = try self.evalExpr(else_node, record_calls, true);
                    self.popScope();
                    return then_val.mergeBranches(else_val);
                }
                return .unknown;
            },
            .block_two, .block_two_semicolon, .block, .block_semicolon => {
                var bbuf: [2]Ast.Node.Index = undefined;
                const stmts = tree.blockStatements(&bbuf, node) orelse &.{};
                const label_tok = blockLabelToken(tree, node);
                const has_label = label_tok != null;
                if (label_tok) |lt| {
                    const lname = try ast.decodeIdent(self.scratch, tree.tokenSlice(lt));
                    try self.block_labels.append(self.scratch, lname);
                    try self.block_breaks.append(self.scratch, .{});
                }
                try self.pushScope();
                for (stmts) |s| {
                    try self.execStmt(s, record_calls, conditional);
                }
                self.popScope();
                if (has_label) {
                    _ = self.block_labels.pop();
                    const br = self.block_breaks.pop().?;
                    return if (br.has_value) br.val else .unknown;
                }
                return .unknown;
            },
            .for_simple, .@"for" => {
                const f = tree.fullFor(node).?;
                if (record_calls) {
                    for (f.ast.inputs) |inp| _ = try self.evalExpr(inp, true, conditional);
                }
                try self.pushScope();
                _ = try self.evalExpr(f.ast.then_expr, record_calls, true);
                self.popScope();
                if (f.ast.else_expr.unwrap()) |en| {
                    try self.pushScope();
                    _ = try self.evalExpr(en, record_calls, true);
                    self.popScope();
                }
                return .unknown;
            },
            .while_simple, .while_cont, .@"while" => {
                const w = tree.fullWhile(node).?;
                const cond_val = try self.evalExpr(w.ast.cond_expr, record_calls, conditional);
                try self.pushScope();
                if (w.payload_token) |pt| {
                    const ident_tok = if (tree.tokenTag(pt) == .asterisk) pt + 1 else pt;
                    if (tree.tokenTag(ident_tok) == .identifier) {
                        const pname = try ast.decodeIdent(self.scratch, tree.tokenSlice(ident_tok));
                        try self.bindLocal(pname, cond_val);
                    }
                }
                if (w.ast.cont_expr.unwrap()) |cn| _ = try self.evalExpr(cn, record_calls, true);
                _ = try self.evalExpr(w.ast.then_expr, record_calls, true);
                self.popScope();
                if (w.ast.else_expr.unwrap()) |en| {
                    try self.pushScope();
                    _ = try self.evalExpr(en, record_calls, true);
                    self.popScope();
                }
                return .unknown;
            },
            .@"switch", .switch_comma => {
                const sw = tree.fullSwitch(node).?;
                _ = try self.evalExpr(sw.ast.condition, record_calls, conditional);
                var merged: ?BuildVal = null;
                for (sw.ast.cases) |case_node| {
                    const sc = tree.fullSwitchCase(case_node).?;
                    try self.pushScope();
                    const cv = try self.evalExpr(sc.ast.target_expr, record_calls, true);
                    self.popScope();
                    merged = if (merged) |m| m.mergeBranches(cv) else cv;
                }
                return merged orelse .unknown;
            },
            .@"catch", .@"orelse" => {
                const pair = tree.nodeData(node).node_and_node;
                const lv = try self.evalExpr(pair[0], record_calls, conditional);
                const rv = try self.evalExpr(pair[1], record_calls, true);
                if (tree.nodeTag(node) == .@"catch") {
                    // `expr catch @panic(...)` or `expr catch return`: if RHS diverges, keep LHS?
                    // Only safe if RHS is `@panic`/`unreachable`/`return`.
                    if (isDivergingExpr(tree, pair[1])) return lv;
                    return lv.mergeBranches(rv);
                }
                return lv.mergeBranches(rv);
            },
            .fn_decl,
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
            => return .unknown,
            else => {
                if (record_calls) {
                    var child_buf: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
                    defer child_buf.deinit(self.scratch);
                    const kids = try ast.children(tree, node, &child_buf, self.scratch);
                    for (kids) |kid| {
                        _ = try self.evalExpr(kid, true, conditional);
                    }
                }
                return .unknown;
            },
        }
    }

    fn execStmt(self: *BuildEval, stmt: Ast.Node.Index, record_calls: bool, conditional: bool) anyerror!void {
        const tree = self.tree;
        switch (tree.nodeTag(stmt)) {
            .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
                const vd = tree.fullVarDecl(stmt).?;
                const name_tok = vd.ast.mut_token + 1;
                const vname = try ast.decodeIdent(self.scratch, tree.tokenSlice(name_tok));
                const val = if (vd.ast.init_node.unwrap()) |init_n|
                    try self.evalExpr(init_n, record_calls, conditional)
                else
                    .unknown;
                try self.bindLocal(vname, val);
            },
            .assign => {
                const pair = tree.nodeData(stmt).node_and_node;
                const rhs_val = try self.evalExpr(pair[1], record_calls, conditional);
                if (tree.nodeTag(pair[0]) == .identifier) {
                    const lhs_name = try ast.decodeIdent(self.scratch, tree.tokenSlice(tree.nodeMainToken(pair[0])));
                    if (!std.mem.eql(u8, lhs_name, "_")) {
                        try self.assignLocal(lhs_name, rhs_val, conditional);
                    }
                } else if (record_calls) {
                    _ = try self.evalExpr(pair[0], true, conditional);
                }
            },
            .@"break" => {
                const pair = tree.nodeData(stmt).opt_token_and_opt_node;
                const val = if (pair[1].unwrap()) |v|
                    try self.evalExpr(v, record_calls, conditional)
                else
                    .unknown;
                if (pair[0].unwrap()) |ltok| {
                    const lname = try ast.decodeIdent(self.scratch, tree.tokenSlice(ltok));
                    var i: usize = self.block_labels.items.len;
                    while (i > 0) {
                        i -= 1;
                        if (std.mem.eql(u8, self.block_labels.items[i], lname)) {
                            const entry = &self.block_breaks.items[i];
                            if (!entry.has_value) {
                                entry.has_value = true;
                                entry.val = val;
                            } else {
                                entry.val = entry.val.mergeBranches(val);
                            }
                            break;
                        }
                    }
                }
            },
            .@"return" => {
                if (tree.nodeData(stmt).opt_node.unwrap()) |ret_expr| {
                    _ = try self.evalExpr(ret_expr, record_calls, conditional);
                }
            },
            else => {
                _ = try self.evalExpr(stmt, record_calls, conditional);
            },
        }
    }

    fn collectFnReturnStruct(self: *BuildEval, fn_name: []const u8, body_node: Ast.Node.Index) !void {
        const tree = self.tree;
        var bbuf: [2]Ast.Node.Index = undefined;
        const stmts = tree.blockStatements(&bbuf, body_node) orelse return;
        try self.pushScope();
        defer self.popScope();

        for (stmts) |s| {
            if (tree.nodeTag(s) == .@"return") {
                if (tree.nodeData(s).opt_node.unwrap()) |ret_expr| {
                    var sbuf: [2]Ast.Node.Index = undefined;
                    if (tree.fullStructInit(&sbuf, ast.unwrapParens(tree, ret_expr))) |si| {
                        try self.fn_returns_struct.put(self.scratch, try self.scratch.dupe(u8, fn_name), {});
                        for (si.ast.fields) |fv| {
                            const fname = try structFieldName(tree, self.scratch, fv) orelse continue;
                            const val = try self.evalExpr(fv, false, false);
                            const key = try std.fmt.allocPrint(self.scratch, "{s}\x00{s}", .{ fn_name, fname });
                            if (self.fn_return_fields.getPtr(key)) |existing| {
                                existing.* = existing.*.mergeBranches(val);
                            } else {
                                try self.fn_return_fields.put(self.scratch, key, val);
                            }
                        }
                    }
                }
            } else {
                try self.execStmt(s, false, false);
            }
        }
    }
};

fn isDivergingExpr(tree: *const Ast, node: Ast.Node.Index) bool {
    const cur = ast.unwrapParens(tree, node);
    return switch (tree.nodeTag(cur)) {
        .unreachable_literal, .@"return" => true,
        .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => std.mem.eql(
            u8,
            tree.tokenSlice(tree.nodeMainToken(cur)),
            "@panic",
        ),
        else => false,
    };
}

fn blockLabelToken(tree: *const Ast, block_node: Ast.Node.Index) ?Ast.TokenIndex {
    const first = tree.firstToken(block_node);
    if (tree.tokenTag(first) == .identifier and first + 1 < tree.tokens.len and tree.tokenTag(first + 1) == .colon) {
        return first;
    }
    return null;
}

fn collectAllFnDecls(
    scratch: std.mem.Allocator,
    tree: *const Ast,
    out: *std.ArrayListUnmanaged(Ast.Node.Index),
) !void {
    const Finder = struct {
        tree: *const Ast,
        scratch: std.mem.Allocator,
        out: *std.ArrayListUnmanaged(Ast.Node.Index),

        pub fn enter(self: *@This(), node: Ast.Node.Index) !bool {
            if (self.tree.nodeTag(node) == .fn_decl) {
                try self.out.append(self.scratch, node);
            }
            return true;
        }
    };
    var finder: Finder = .{ .tree = tree, .scratch = scratch, .out = out };
    try ast.walk(scratch, tree, &finder, Finder);
}

fn analyzeBuildFile(
    a: std.mem.Allocator,
    scratch: std.mem.Allocator,
    tree: *const Ast,
    rel_path: []const u8,
    test_helper: ?[]const u8,
    row_build: ?*RowBuildInfo,
    pkg_modules: ?*std.StringHashMapUnmanaged([]const u8),
) !void {
    var eval: BuildEval = .{
        .a = a,
        .scratch = scratch,
        .tree = tree,
        .base_dir = dirName(rel_path),
        .rel_path = rel_path,
        .test_helper = test_helper,
        .row_build = row_build,
        .pkg_modules = pkg_modules,
    };

    var all_fns: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
    try collectAllFnDecls(scratch, tree, &all_fns);

    // Pass 1: collect top-level struct-returning helper functions (e.g. `quicksilverModules`)
    // and confirm the declared `test_helper` function exists at file scope.
    for (tree.rootDecls()) |decl| {
        if (tree.nodeTag(decl) != .fn_decl) continue;
        const pair = tree.nodeData(decl).node_and_node;
        var pbuf: [1]Ast.Node.Index = undefined;
        const fp = tree.fullFnProto(&pbuf, pair[0]) orelse continue;
        const ntok = fp.name_token orelse continue;
        const fn_name = try ast.decodeIdent(scratch, tree.tokenSlice(ntok));
        if (row_build) |rb| {
            if (test_helper) |helper| {
                if (std.mem.eql(u8, fn_name, helper)) {
                    rb.helper_fn_seen = true;
                }
            }
        }
        try eval.collectFnReturnStruct(fn_name, pair[1]);
    }

    // Pass 2: walk every function in `build.zig` (including nested struct methods) to resolve
    // `addQsTest` roots (or `b.addModule` exports) and flag any direct `.addTest(...)` outside
    // the file-scope `addQsTest` helper.
    for (all_fns.items) |decl| {
        const pair = tree.nodeData(decl).node_and_node;
        var pbuf: [1]Ast.Node.Index = undefined;
        const fp = tree.fullFnProto(&pbuf, pair[0]) orelse continue;
        const fn_name = if (fp.name_token) |ntok|
            try ast.decodeIdent(scratch, tree.tokenSlice(ntok))
        else
            "";
        var is_top_level = false;
        for (tree.rootDecls()) |rd| {
            if (rd == decl) {
                is_top_level = true;
                break;
            }
        }
        eval.in_helper_fn = is_top_level and (if (test_helper) |helper| std.mem.eql(u8, fn_name, helper) else false);
        try eval.pushScope();
        _ = try eval.evalExpr(pair[1], true, false);
        eval.popScope();
    }
}

/// Extracts relative `@import("...zig")` from an expression, returning normalized repo path or `null`.
fn extractRelativeImportExpr(
    a: std.mem.Allocator,
    scratch: std.mem.Allocator,
    tree: *const Ast,
    rel_path: []const u8,
    expr: Ast.Node.Index,
) !?[]const u8 {
    const cur = ast.unwrapNameExpr(tree, expr);
    switch (tree.nodeTag(cur)) {
        .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
            if (!std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(cur)), "@import")) return null;
            var pbuf: [2]Ast.Node.Index = undefined;
            const params = tree.builtinCallParams(&pbuf, cur) orelse return null;
            if (params.len != 1) return null;
            const raw = try ast.decodeStringNode(scratch, tree, ast.unwrapNameExpr(tree, params[0])) orelse return null;
            return try resolveRelativeZigImport(a, rel_path, raw);
        },
        else => return null,
    }
}

/// Extracts an identifier/field-access chain (`a`, `a.b`, `a.b.c`) into a slice of decoded names.
fn extractSymbolPath(
    a: std.mem.Allocator,
    scratch: std.mem.Allocator,
    tree: *const Ast,
    expr: Ast.Node.Index,
) !?[]const []const u8 {
    var rev: std.ArrayListUnmanaged([]const u8) = .empty;
    defer rev.deinit(scratch);
    var cur = ast.unwrapParens(tree, expr);
    while (true) {
        switch (tree.nodeTag(cur)) {
            .identifier => {
                const name = try ast.decodeIdent(a, tree.tokenSlice(tree.nodeMainToken(cur)));
                try rev.append(scratch, name);
                break;
            },
            .field_access => {
                const fa = tree.nodeData(cur).node_and_token;
                const name = try ast.decodeIdent(a, tree.tokenSlice(fa[1]));
                try rev.append(scratch, name);
                cur = ast.unwrapParens(tree, fa[0]);
            },
            else => return null,
        }
    }
    if (rev.items.len == 0) return null;
    const out = try a.alloc([]const u8, rev.items.len);
    for (rev.items, 0..) |seg, i| {
        out[rev.items.len - 1 - i] = seg;
    }
    return out;
}

fn isRefAllDeclsCallee(scratch: std.mem.Allocator, tree: *const Ast, fn_expr: Ast.Node.Index) !bool {
    const cur = ast.unwrapParens(tree, fn_expr);
    const name_tok: Ast.TokenIndex = switch (tree.nodeTag(cur)) {
        .identifier => tree.nodeMainToken(cur),
        .field_access => tree.nodeData(cur).node_and_token[1],
        else => return false,
    };
    const name = try ast.decodeIdent(scratch, tree.tokenSlice(name_tok));
    return std.mem.eql(u8, name, "refAllDecls") or std.mem.eql(u8, name, "refAllDeclsRecursive");
}

fn recordRefExpr(
    a: std.mem.Allocator,
    scratch: std.mem.Allocator,
    tree: *const Ast,
    rel_path: []const u8,
    expr: Ast.Node.Index,
    local_imports: *const std.StringHashMapUnmanaged([]const u8),
    info: *FileInfo,
) !void {
    if (try extractRelativeImportExpr(a, scratch, tree, rel_path, expr)) |target| {
        try info.refs.append(a, .{ .direct = target });
        return;
    }
    if (try extractSymbolPath(a, scratch, tree, expr)) |sym_path| {
        if (sym_path.len == 1) {
            if (local_imports.get(sym_path[0])) |target| {
                try info.refs.append(a, .{ .direct = target });
                return;
            }
        }
        try info.refs.append(a, .{ .symbol_path = sym_path });
    }
}

fn collectBlockRefs(
    a: std.mem.Allocator,
    scratch: std.mem.Allocator,
    tree: *const Ast,
    rel_path: []const u8,
    body_node: Ast.Node.Index,
    info: *FileInfo,
) anyerror!void {
    var local_imports: std.StringHashMapUnmanaged([]const u8) = .empty;
    try collectBlockRefsInner(a, scratch, tree, rel_path, body_node, &local_imports, info);
}

fn collectBlockRefsInner(
    a: std.mem.Allocator,
    scratch: std.mem.Allocator,
    tree: *const Ast,
    rel_path: []const u8,
    node: Ast.Node.Index,
    local_imports: *std.StringHashMapUnmanaged([]const u8),
    info: *FileInfo,
) anyerror!void {
    switch (tree.nodeTag(node)) {
        .block_two, .block_two_semicolon, .block, .block_semicolon => {
            var bbuf: [2]Ast.Node.Index = undefined;
            const stmts = tree.blockStatements(&bbuf, node) orelse return;
            for (stmts) |s| {
                try collectBlockRefsInner(a, scratch, tree, rel_path, s, local_imports, info);
            }
        },
        .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
            const vd = tree.fullVarDecl(node).?;
            const init_n = vd.ast.init_node.unwrap() orelse return;
            if (try extractRelativeImportExpr(a, scratch, tree, rel_path, init_n)) |target| {
                const vname = try ast.decodeIdent(scratch, tree.tokenSlice(vd.ast.mut_token + 1));
                try local_imports.put(scratch, vname, target);
            }
        },
        .assign => {
            const pair = tree.nodeData(node).node_and_node;
            if (tree.nodeTag(pair[0]) == .identifier and std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(pair[0])), "_")) {
                try recordRefExpr(a, scratch, tree, rel_path, pair[1], local_imports, info);
            }
        },
        .call_one, .call_one_comma, .call, .call_comma => {
            var cbuf: [1]Ast.Node.Index = undefined;
            const call = tree.fullCall(&cbuf, node) orelse return;
            if (call.ast.params.len == 1 and try isRefAllDeclsCallee(scratch, tree, call.ast.fn_expr)) {
                try recordRefExpr(a, scratch, tree, rel_path, call.ast.params[0], local_imports, info);
            }
        },
        else => {},
    }
}

const TestDeclFinder = struct {
    tree: *const Ast,
    found: bool = false,
    line: u32 = 1,
    col: u32 = 1,

    pub fn enter(self: *TestDeclFinder, node: Ast.Node.Index) !bool {
        if (self.found) return false;
        if (self.tree.nodeTag(node) == .test_decl) {
            const lc = tokenLineCol(self.tree, self.tree.nodeMainToken(node));
            self.found = true;
            self.line = lc.line;
            self.col = lc.col;
            return false;
        }
        return true;
    }
};

fn isPackageBuildFile(rel_path: []const u8) bool {
    return std.mem.startsWith(u8, rel_path, "packages/") and std.mem.endsWith(u8, rel_path, "/build.zig");
}

/// Records file-level test declarations, relative import bindings, test/comptime reference edges,
/// and `build.zig` `addQsTest` roots during `rules.checkBytes`.
pub fn inspectFile(
    scratch: std.mem.Allocator,
    rel_path: []const u8,
    tree: *const Ast,
    rows: []const root.Row,
    state: *State,
) !void {
    if (!state.active) return;
    const a = state.arena.allocator();

    // 1. Package `build.zig` module exports (for resolving `<dep>.module("name")` passed to `addQsTest`).
    if (isPackageBuildFile(rel_path)) {
        try analyzeBuildFile(a, scratch, tree, rel_path, null, null, &state.pkg_modules);
    }

    // 2. Root `build.zig` analysis for each `tests_reached` row matching `rel_path`.
    for (rows, 0..) |row, ri| {
        const spec = switch (row.rule) {
            .tests_reached => |s| s,
            else => continue,
        };
        if (std.mem.eql(u8, rel_path, spec.build_zig_path)) {
            state.row_builds[ri].build_zig_seen = true;
            try analyzeBuildFile(a, scratch, tree, rel_path, spec.test_helper, &state.row_builds[ri], null);
        }
    }

    // 3. Collect test presence, container-level bindings, and test/comptime references for every `.zig` file.
    const owned_rel = try a.dupe(u8, rel_path);
    var info: FileInfo = .{ .rel_path = owned_rel };

    var finder: TestDeclFinder = .{ .tree = tree };
    try ast.walk(scratch, tree, &finder, TestDeclFinder);
    if (finder.found) {
        info.has_test = true;
        info.first_test_line = finder.line;
        info.first_test_col = finder.col;
    }

    for (tree.rootDecls()) |decl| {
        switch (tree.nodeTag(decl)) {
            .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
                const vd = tree.fullVarDecl(decl).?;
                const init_n = vd.ast.init_node.unwrap() orelse continue;
                const vname = try ast.decodeIdent(a, tree.tokenSlice(vd.ast.mut_token + 1));

                if (try extractRelativeImportExpr(a, scratch, tree, rel_path, init_n)) |target| {
                    try info.imports.put(a, vname, target);
                    continue;
                }

                // Nested namespace container: `pub const backend = struct { pub const metal = @import("..."); };`
                var cbuf: [2]Ast.Node.Index = undefined;
                if (tree.fullContainerDecl(&cbuf, ast.unwrapParens(tree, init_n))) |cd| {
                    for (cd.ast.members) |mem| {
                        switch (tree.nodeTag(mem)) {
                            .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
                                const mvd = tree.fullVarDecl(mem).?;
                                const minit = mvd.ast.init_node.unwrap() orelse continue;
                                if (try extractRelativeImportExpr(a, scratch, tree, rel_path, minit)) |target| {
                                    const mname = try ast.decodeIdent(scratch, tree.tokenSlice(mvd.ast.mut_token + 1));
                                    const key = try std.fmt.allocPrint(a, "{s}\x00{s}", .{ vname, mname });
                                    try info.nested_imports.put(a, key, target);
                                }
                            },
                            else => {},
                        }
                    }
                    continue;
                }

                if (try extractSymbolPath(a, scratch, tree, init_n)) |sym_path| {
                    try info.reexports.put(a, vname, sym_path);
                }
            },
            .test_decl => {
                const body = tree.nodeData(decl).opt_token_and_node[1];
                try collectBlockRefs(a, scratch, tree, rel_path, body, &info);
            },
            .@"comptime" => {
                const body = tree.nodeData(decl).node;
                try collectBlockRefs(a, scratch, tree, rel_path, body, &info);
            },
            else => {},
        }
    }

    try state.files.put(a, owned_rel, info);
    try state.file_order.append(a, owned_rel);
}

fn resolveSymbolPathInFiles(
    scratch: std.mem.Allocator,
    files: *const std.StringHashMapUnmanaged(FileInfo),
    start_file: []const u8,
    sym_path: []const []const u8,
    depth: u8,
) !?[]const u8 {
    if (depth > 16 or sym_path.len == 0) return null;
    const finfo = files.get(start_file) orelse return null;

    // 1. Direct container-level `@import("...zig")` binding on segment 0.
    if (finfo.imports.get(sym_path[0])) |target| {
        if (sym_path.len == 1) return target;
        return try resolveSymbolPathInFiles(scratch, files, target, sym_path[1..], depth + 1);
    }

    // 2. Nested namespace struct `pub const a = struct { pub const b = @import("...zig"); };`
    if (sym_path.len >= 2) {
        const key = try std.fmt.allocPrint(scratch, "{s}\x00{s}", .{ sym_path[0], sym_path[1] });
        if (finfo.nested_imports.get(key)) |target| {
            if (sym_path.len == 2) return target;
            return try resolveSymbolPathInFiles(scratch, files, target, sym_path[2..], depth + 1);
        }
    }

    // 3. Container-level re-export `pub const x = a.b;`
    if (finfo.reexports.get(sym_path[0])) |rhs| {
        const target = try resolveSymbolPathInFiles(scratch, files, start_file, rhs, depth + 1) orelse return null;
        if (sym_path.len == 1) return target;
        return try resolveSymbolPathInFiles(scratch, files, target, sym_path[1..], depth + 1);
    }

    return null;
}

fn isFileCheckedByRule(rel_path: []const u8, scope: []const []const u8) bool {
    for (scope) |prefix| {
        if (prefix.len == 0 or std.mem.eql(u8, rel_path, prefix)) return true;
        if (std.mem.endsWith(u8, prefix, "/")) {
            if (std.mem.startsWith(u8, rel_path, prefix)) return true;
        } else if (std.mem.startsWith(u8, rel_path, prefix) and rel_path.len > prefix.len and rel_path[prefix.len] == '/') {
            return true;
        }
    }
    return false;
}

/// Evaluates all `tests_reached` rows in `RunState.finalize` (before `ZC-STALE`), emitting
/// findings for missing `build.zig` / `addQsTest`, unresolvable test roots, raw `addTest`
/// bypasses, and unreached test-bearing files (consuming matching `row.allow` entries).
pub fn finalize(
    allocator: std.mem.Allocator,
    rows: []const root.Row,
    state: *State,
    allow_hits: [][]u32,
    report: *root.Report,
) !void {
    if (!state.active) return;

    var scratch_arena = std.heap.ArenaAllocator.init(allocator);
    defer scratch_arena.deinit();
    const scratch = scratch_arena.allocator();

    for (rows, 0..) |row, ri| {
        const spec = switch (row.rule) {
            .tests_reached => |s| s,
            else => continue,
        };
        const rb = &state.row_builds[ri];

        if (!rb.build_zig_seen) {
            const msg = try std.fmt.allocPrint(allocator, "root build file '{s}' was not found", .{spec.build_zig_path});
            defer allocator.free(msg);
            try report.addFinding(allocator, spec.build_zig_path, 1, 1, row.id, msg, "");
            continue;
        }

        if (!rb.helper_fn_seen) {
            const msg = try std.fmt.allocPrint(
                allocator,
                "test helper function '{s}' not found in '{s}'",
                .{ spec.test_helper, spec.build_zig_path },
            );
            defer allocator.free(msg);
            try report.addFinding(allocator, spec.build_zig_path, 1, 1, row.id, msg, "");
        }

        for (rb.build_findings.items) |bf| {
            try report.addFinding(allocator, bf.path, bf.line, bf.col, row.id, bf.message, "");
        }

        var reached: std.StringHashMapUnmanaged(void) = .empty;
        var queue: std.ArrayListUnmanaged([]const u8) = .empty;

        for (rb.roots.items) |cand| {
            switch (cand) {
                .path => |p| {
                    if (!reached.contains(p.file)) {
                        try reached.put(scratch, p.file, {});
                        try queue.append(scratch, p.file);
                    }
                },
                .pkg_mod => |pm| {
                    const pkg_dir: ?[]const u8 = if (state.has_build_zig_zon)
                        state.dep_dirs.get(pm.dep_name)
                    else
                        try std.fmt.allocPrint(scratch, "packages/{s}", .{pm.dep_name});

                    const resolved_path: ?[]const u8 = if (pkg_dir) |dir| blk: {
                        const pkg_build = try std.fmt.allocPrint(scratch, "{s}/build.zig", .{dir});
                        const key = try std.fmt.allocPrint(scratch, "{s}\x00{s}", .{ pkg_build, pm.mod_name });
                        break :blk state.pkg_modules.get(key);
                    } else null;

                    if (resolved_path) |rp| {
                        if (!reached.contains(rp)) {
                            try reached.put(scratch, rp, {});
                            try queue.append(scratch, rp);
                        }
                    } else {
                        const msg = try std.fmt.allocPrint(
                            allocator,
                            "addQsTest dependency module '{s}.{s}' does not resolve to a b.path(\"...\") literal",
                            .{ pm.dep_name, pm.mod_name },
                        );
                        defer allocator.free(msg);
                        try report.addFinding(allocator, spec.build_zig_path, pm.line, pm.col, row.id, msg, "");
                    }
                },
            }
        }

        var head: usize = 0;
        while (head < queue.items.len) : (head += 1) {
            const cur_file = queue.items[head];
            const finfo = state.files.get(cur_file) orelse continue;
            for (finfo.refs.items) |ref| {
                const target: ?[]const u8 = switch (ref) {
                    .direct => |p| p,
                    .symbol_path => |sp| try resolveSymbolPathInFiles(scratch, &state.files, cur_file, sp, 0),
                };
                if (target) |t| {
                    if (state.files.contains(t) and !reached.contains(t)) {
                        try reached.put(scratch, t, {});
                        try queue.append(scratch, t);
                    }
                }
            }
        }

        // Report every in-scope test-bearing file not in `reached` (deterministic walked order).
        for (state.file_order.items) |rel_path| {
            if (!isFileCheckedByRule(rel_path, row.scope)) continue;
            const finfo = state.files.get(rel_path) orelse continue;
            if (!finfo.has_test) continue;
            if (reached.contains(rel_path)) continue;

            var allowed = false;
            for (row.allow, 0..) |a_entry, ai| {
                if (!std.mem.eql(u8, rel_path, a_entry.site.path)) continue;
                if (a_entry.site.decl != null) continue;
                if (a_entry.name) |aname| {
                    if (!std.mem.eql(u8, aname, UNREACHED_ALLOW_NAME)) continue;
                }
                if (allow_hits[ri][ai] < a_entry.count) {
                    allow_hits[ri][ai] += 1;
                    allowed = true;
                    break;
                }
            }
            if (allowed) continue;

            const msg = try std.fmt.allocPrint(
                allocator,
                "test-bearing file '{s}' is not reached from any '{s}' root in '{s}'",
                .{ rel_path, spec.test_helper, spec.build_zig_path },
            );
            defer allocator.free(msg);
            try report.addFinding(allocator, rel_path, finfo.first_test_line, finfo.first_test_col, row.id, msg, "");
        }
    }
}

test "error-path: State.init, loadBuildZigZon, inspectFile, finalize" {
    const qsgate = @import("qsgate");
    const rows = [_]root.Row{.{
        .id = "T-REACH-EP1",
        .added_by = "#469",
        .scope = &.{""},
        .owners = &.{.{ .path = "build.zig", .decl = "addQsTest" }},
        .include_tests = true,
        .rule = .{ .tests_reached = .{} },
    }};

    const zon_src: [:0]const u8 =
        \\.{ .dependencies = .{ .foo = .{ .path = "packages/foo" } } }
    ;
    const build_src: [:0]const u8 =
        \\const std = @import("std");
        \\fn addQsTest(b: *std.Build, name: []const u8, root_module: *std.Build.Module, filters: []const []const u8) *std.Build.Step.Compile {
        \\    return b.addTest(.{ .name = name, .root_module = root_module, .filters = filters });
        \\}
        \\pub fn build(b: *std.Build) void {
        \\    const filters: []const []const u8 = &.{};
        \\    const dep = b.dependency("foo", .{});
        \\    const root_mod = b.createModule(.{ .root_source_file = b.path("src/root.zig") });
        \\    _ = addQsTest(b, "root-test", root_mod, filters);
        \\    _ = addQsTest(b, "foo-test", dep.module("foo_mod"), filters);
        \\}
    ;
    const pkg_build_src: [:0]const u8 =
        \\const std = @import("std");
        \\pub fn build(b: *std.Build) void {
        \\    _ = b.addModule("foo_mod", .{ .root_source_file = b.path("src/lib.zig") });
        \\}
    ;
    const root_src: [:0]const u8 =
        \\const sub = @import("sub.zig");
        \\test { _ = sub; }
    ;
    const sub_src: [:0]const u8 = "test \"sub\" {}\n";
    const pkg_lib_src: [:0]const u8 = "test \"pkg\" {}\n";
    const orphan_src: [:0]const u8 = "test \"orphan\" {}\n";

    var build_tree = try Ast.parse(std.testing.allocator, build_src, .{ .mode = .zig });
    defer build_tree.deinit(std.testing.allocator);
    var pkg_build_tree = try Ast.parse(std.testing.allocator, pkg_build_src, .{ .mode = .zig });
    defer pkg_build_tree.deinit(std.testing.allocator);
    var root_tree = try Ast.parse(std.testing.allocator, root_src, .{ .mode = .zig });
    defer root_tree.deinit(std.testing.allocator);
    var sub_tree = try Ast.parse(std.testing.allocator, sub_src, .{ .mode = .zig });
    defer sub_tree.deinit(std.testing.allocator);
    var pkg_lib_tree = try Ast.parse(std.testing.allocator, pkg_lib_src, .{ .mode = .zig });
    defer pkg_lib_tree.deinit(std.testing.allocator);
    var orphan_tree = try Ast.parse(std.testing.allocator, orphan_src, .{ .mode = .zig });
    defer orphan_tree.deinit(std.testing.allocator);

    const runs = try qsgate.run(struct {
        fn runCheck(
            a: std.mem.Allocator,
            r: []const root.Row,
            zon: []const u8,
            bt: *const Ast,
            pbt: *const Ast,
            rt: *const Ast,
            st_ast: *const Ast,
            plt: *const Ast,
            ot: *const Ast,
        ) !void {
            var state = try State.init(a, r);
            defer state.deinit();
            var rep: root.Report = .{};
            defer rep.deinit(a);
            try loadBuildZigZon(a, zon, &state, &rep);
            var scratch_arena = std.heap.ArenaAllocator.init(a);
            defer scratch_arena.deinit();
            const scratch = scratch_arena.allocator();
            try inspectFile(scratch, "build.zig", bt, r, &state);
            try inspectFile(scratch, "packages/foo/build.zig", pbt, r, &state);
            try inspectFile(scratch, "src/root.zig", rt, r, &state);
            try inspectFile(scratch, "src/sub.zig", st_ast, r, &state);
            try inspectFile(scratch, "packages/foo/src/lib.zig", plt, r, &state);
            try inspectFile(scratch, "src/orphan.zig", ot, r, &state);
            var allow_hits_row = [_]u32{};
            var allow_hits = [_][]u32{&allow_hits_row};
            try finalize(a, r, &state, &allow_hits, &rep);
        }
    }.runCheck, .{ &rows, zon_src, &build_tree, &pkg_build_tree, &root_tree, &sub_tree, &pkg_lib_tree, &orphan_tree });
    try std.testing.expect(runs >= 10);
}
