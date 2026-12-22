// SPDX-License-Identifier: Apache-2.0
//! Cross-file test-reachability engine (`Rule.tests_reached`, row `T-REACH`, #469, #1196).
//!
//! Ensures every `.zig` file in scope that contains a `test` declaration is either a test root
//! registered through the root `build.zig` helper (`addQsTest`) in a function reachable from
//! `build()` and wired to a runnable build step (`addRunArtifact` / `addArtifactArg` + `dependOn`),
//! or transitively referenced from a reached file through container-level relative
//! `@import("...zig")` edges (`_ = x;`, `_ = @import("...zig");`, `_ = a.b;`, or
//! `std.testing.refAllDecls[Recursive](...)` inside container-level `test` or `comptime` blocks).
//!
//! Fails closed when:
//! - `build.zig` or its `addQsTest` helper is missing,
//! - any direct or aliased `addTest(...)` call appears outside `addQsTest` in root `build.zig`
//!   or inside any `.zig` file transitively imported by `build.zig`,
//! - any `addQsTest` call appears inside a function not reachable from `build()` or is not wired
//!   to a runnable build step,
//! - any `addQsTest` module argument does not resolve to a `<build_param>.path("...")` literal
//!   (directly or through a declared `build.zig.zon` dependency's `b.addModule`),
//! - any test-bearing file reached solely through fixed-filter `addQsTest` roots contains a `test`
//!   declaration not matched by any of those fixed filters, or
//! - any in-scope test-bearing file is unreached (unless matched by a shrink-only `allow` row).

const std = @import("std");
const Ast = std.zig.Ast;
const root = @import("root.zig");
const ast = @import("ast.zig");
const walk = @import("walk.zig");

pub const UNREACHED_ALLOW_NAME: []const u8 = "unreached_test";

const FieldStrSet = struct {
    field: []const u8,
    values: []const []const u8,
};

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
    /// Reference to `b.addTest` / `std.Build.addTest` (direct or aliased).
    add_test_fn,
    /// Compile step(s) returned by `addQsTest(...)`, carrying their `RootCandidate` indices.
    test_compiles: []const usize,
    /// Runnable step (`addRunArtifact` / `addSystemCommand`) carrying attached `RootCandidate` indices.
    run_step: []const usize,
    /// Named/runnable build step (`b.step(...)`, `b.getInstallStep()`, or `*std.Build.Step` param).
    build_step,
    /// Compile-time string literal value (for fixed filter tracking).
    str_lit: []const u8,
    /// Set of compile-time string literals (e.g. `tc.filter` inside `for (cases) |tc|`).
    str_set: []const []const u8,
    /// Array of struct literals mapping field names to all literal string values across elements.
    struct_array: []const FieldStrSet,
    /// Loop capture element of a `struct_array`.
    loop_elem: []const FieldStrSet,
    /// Non-empty fixed filter slice (`&.{ "f1", "f2" }`).
    fixed_filters: []const []const u8,
    /// Explicit empty filter slice `&.{}` (unfiltered).
    empty_filters,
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
            .add_test_fn => b == .add_test_fn,
            .build_step => b == .build_step,
            .str_lit => |as| switch (b) {
                .str_lit => |bs| std.mem.eql(u8, as, bs),
                else => false,
            },
            .empty_filters => b == .empty_filters,
            .null_val => b == .null_val,
            else => false,
        };
    }

    fn mergeBranches(a: BuildVal, b: BuildVal, scratch: std.mem.Allocator) !BuildVal {
        if (a == .null_val) return b;
        if (b == .null_val) return a;
        if (a == .add_test_fn or b == .add_test_fn) return .add_test_fn;
        if (a == .test_compiles and b == .test_compiles) {
            return .{ .test_compiles = try mergeIndexSlices(scratch, a.test_compiles, b.test_compiles) };
        }
        if (a == .run_step and b == .run_step) {
            return .{ .run_step = try mergeIndexSlices(scratch, a.run_step, b.run_step) };
        }
        if (a.eql(b)) return a;
        return .unknown;
    }
};

fn mergeIndexSlices(allocator: std.mem.Allocator, a: []const usize, b: []const usize) ![]const usize {
    var list: std.ArrayListUnmanaged(usize) = .empty;
    for (a) |v| try appendUniqueUsize(allocator, &list, v);
    for (b) |v| try appendUniqueUsize(allocator, &list, v);
    return try list.toOwnedSlice(allocator);
}

fn appendUniqueUsize(allocator: std.mem.Allocator, list: *std.ArrayListUnmanaged(usize), v: usize) !void {
    for (list.items) |cur| {
        if (cur == v) return;
    }
    try list.append(allocator, v);
}

const RootFilterKind = union(enum) {
    unfiltered,
    fixed: []const []const u8,
};

const RootTarget = union(enum) {
    path: []const u8,
    pkg_mod: struct {
        dep_name: []const u8,
        mod_name: []const u8,
    },
};

const RootCandidate = struct {
    target: RootTarget,
    line: u32,
    col: u32,
    wired: bool = false,
    filter: RootFilterKind = .unfiltered,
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

const TestDeclInfo = struct {
    /// Decoded test name string literal, or `null` for unnamed `test { ... }`.
    name: ?[]const u8,
    line: u32,
    col: u32,
};

const AddTestSite = struct {
    line: u32,
    col: u32,
};

const FileInfo = struct {
    rel_path: []const u8,
    has_test: bool = false,
    first_test_line: u32 = 1,
    first_test_col: u32 = 1,
    /// All `test` declarations in this file (for fixed-filter coverage verification).
    test_decls: std.ArrayListUnmanaged(TestDeclInfo) = .empty,
    /// Top-level `const x = @import("rel.zig");` -> normalized target path.
    imports: std.StringHashMapUnmanaged([]const u8) = .empty,
    /// Top-level `const a = struct { const b = @import("rel.zig"); };`
    /// Key = `"a\x00b"`, value = normalized target path.
    nested_imports: std.StringHashMapUnmanaged([]const u8) = .empty,
    /// Top-level `const x = a.b...;` re-export paths (length >= 1).
    reexports: std.StringHashMapUnmanaged([]const []const u8) = .empty,
    /// Test-reaching references inside container-level `test` or `comptime` blocks.
    refs: std.ArrayListUnmanaged(RefKind) = .empty,
    /// All relative `.zig` imports anywhere in this file (for tracking `build.zig` helper imports).
    all_rel_imports: std.ArrayListUnmanaged([]const u8) = .empty,
    /// Direct or aliased `addTest(...)` call sites in this file (checked when transitively imported by `build.zig`).
    add_test_sites: std.ArrayListUnmanaged(AddTestSite) = .empty,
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

/// Returns true if `type_expr` is `*std.Build` or `*Build` (single-item pointer).
fn isBuildPtrType(scratch: std.mem.Allocator, tree: *const Ast, type_expr: Ast.Node.Index) !bool {
    const cur = ast.unwrapParens(tree, type_expr);
    const pt = tree.fullPtrType(cur) orelse return false;
    if (pt.size != .one) return false;
    const child = ast.unwrapParens(tree, pt.ast.child_type);
    return switch (tree.nodeTag(child)) {
        .identifier => std.mem.eql(u8, try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(child))), "Build"),
        .field_access => blk: {
            const fa = tree.nodeData(child).node_and_token;
            const rhs = try ast.decodeIdent(scratch, tree.tokenSlice(fa[1]));
            if (!std.mem.eql(u8, rhs, "Build")) break :blk false;
            const lhs = ast.unwrapParens(tree, fa[0]);
            if (tree.nodeTag(lhs) != .identifier) break :blk false;
            break :blk std.mem.eql(u8, try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(lhs))), "std");
        },
        else => false,
    };
}

/// Returns true if `type_expr` is `*std.Build.Step` or `*Build.Step` or `*Step`.
fn isStepPtrType(scratch: std.mem.Allocator, tree: *const Ast, type_expr: Ast.Node.Index) !bool {
    const cur = ast.unwrapParens(tree, type_expr);
    const pt = tree.fullPtrType(cur) orelse return false;
    if (pt.size != .one) return false;
    const child = ast.unwrapParens(tree, pt.ast.child_type);
    return switch (tree.nodeTag(child)) {
        .identifier => std.mem.eql(u8, try ast.decodeIdent(scratch, tree.tokenSlice(tree.nodeMainToken(child))), "Step"),
        .field_access => blk: {
            const fa = tree.nodeData(child).node_and_token;
            break :blk std.mem.eql(u8, try ast.decodeIdent(scratch, tree.tokenSlice(fa[1])), "Step");
        },
        else => false,
    };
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
    in_reachable_fn: bool = true,
    current_fn_name: []const u8 = "",
    /// Set of parameter names typed `*std.Build` / `*Build` in the active function.
    build_params: std.StringHashMapUnmanaged(void) = .empty,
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
                ptr.* = if (conditional) try ptr.*.mergeBranches(val, self.scratch) else val;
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

    fn attachRunIdsToLocal(self: *BuildEval, name: []const u8, ids: []const usize) !void {
        var i: usize = self.scopes.items.len;
        while (i > 0) {
            i -= 1;
            if (self.scopes.items[i].vars.getPtr(name)) |ptr| {
                switch (ptr.*) {
                    .run_step => |cur| {
                        ptr.* = .{ .run_step = try mergeIndexSlices(self.scratch, cur, ids) };
                    },
                    else => {
                        ptr.* = .{ .run_step = try self.scratch.dupe(usize, ids) };
                    },
                }
                return;
            }
        }
    }

    fn markWired(self: *BuildEval, ids: []const usize) void {
        const rb = self.row_build orelse return;
        for (ids) |idx| {
            if (idx < rb.roots.items.len) {
                rb.roots.items[idx].wired = true;
            }
        }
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

    fn recordForbiddenAddTest(self: *BuildEval, tok: Ast.TokenIndex) !void {
        const helper = self.test_helper orelse "addQsTest";
        const msg = try std.fmt.allocPrint(
            self.scratch,
            "direct or aliased addTest() call outside '{s}' is forbidden; use '{s}'",
            .{ helper, helper },
        );
        try self.recordFinding(tok, msg);
    }

    /// Extracts `<build_param>.path("literal")`, requiring the receiver to be a known
    /// `*std.Build` parameter in the active function (rejects `dep.path(...)` and arbitrary methods).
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
        const recv = ast.unwrapParens(self.tree, fa[0]);
        if (self.tree.nodeTag(recv) != .identifier) return null;
        const recv_name = try ast.decodeIdent(self.scratch, self.tree.tokenSlice(self.tree.nodeMainToken(recv)));
        if (!self.build_params.contains(recv_name)) return null;
        const raw = try ast.decodeStringNode(self.scratch, self.tree, ast.unwrapNameExpr(self.tree, call.ast.params[0])) orelse return null;
        return try normalizeJoinedPath(self.a, self.base_dir, raw);
    }

    /// Evaluates an `array_init*` literal of structs into `struct_array` (mapping each string-literal
    /// field name to all string values across the elements) or `fixed_filters` / `empty_filters`
    /// when the array elements are string expressions.
    fn evalArrayOrSliceInit(self: *BuildEval, node: Ast.Node.Index, record_calls: bool, conditional: bool) !BuildVal {
        const tree = self.tree;
        var abuf: [2]Ast.Node.Index = undefined;
        const ai = tree.fullArrayInit(&abuf, node) orelse return .unknown;
        if (ai.ast.elements.len == 0) return .empty_filters;

        if (record_calls) {
            for (ai.ast.elements) |el| {
                _ = try self.evalExpr(el, true, conditional);
            }
        }

        // Case 1: array of struct literals (e.g. `toggle_cases`, `lo_cases`).
        var first_sbuf: [2]Ast.Node.Index = undefined;
        if (tree.fullStructInit(&first_sbuf, ast.unwrapParens(tree, ai.ast.elements[0])) != null) {
            var field_map: std.StringHashMapUnmanaged(std.ArrayListUnmanaged([]const u8)) = .empty;
            var field_order: std.ArrayListUnmanaged([]const u8) = .empty;
            for (ai.ast.elements) |el| {
                var sbuf: [2]Ast.Node.Index = undefined;
                const si = tree.fullStructInit(&sbuf, ast.unwrapParens(tree, el)) orelse continue;
                for (si.ast.fields) |fv| {
                    const fname = try structFieldName(tree, self.scratch, fv) orelse continue;
                    const sval: ?[]const u8 = blk: {
                        if (try ast.decodeStringNode(self.a, tree, ast.unwrapNameExpr(tree, fv))) |s| break :blk s;
                        const ev = try self.evalExpr(fv, false, conditional);
                        break :blk if (ev == .str_lit) ev.str_lit else null;
                    };
                    if (sval) |s| {
                        const gop = try field_map.getOrPut(self.scratch, fname);
                        if (!gop.found_existing) {
                            gop.value_ptr.* = .empty;
                            try field_order.append(self.scratch, fname);
                        }
                        try gop.value_ptr.append(self.a, s);
                    }
                }
            }
            if (field_order.items.len > 0) {
                const out = try self.scratch.alloc(FieldStrSet, field_order.items.len);
                for (field_order.items, 0..) |fname, i| {
                    out[i] = .{
                        .field = fname,
                        .values = try field_map.getPtr(fname).?.toOwnedSlice(self.a),
                    };
                }
                return .{ .struct_array = out };
            }
            return .unknown;
        }

        // Case 2: array/tuple of string filter expressions (e.g. `&.{ "f1", "f2" }` or `&.{tc.filter}`).
        var strs: std.ArrayListUnmanaged([]const u8) = .empty;
        for (ai.ast.elements) |el| {
            const ev = try self.evalExpr(el, false, conditional);
            switch (ev) {
                .str_lit => |s| try strs.append(self.a, s),
                .str_set => |ss| {
                    for (ss) |s| try strs.append(self.a, s);
                },
                else => return .unknown,
            }
        }
        if (strs.items.len > 0) {
            return .{ .fixed_filters = try strs.toOwnedSlice(self.a) };
        }
        return .unknown;
    }

    fn extractFilterArg(self: *BuildEval, expr: Ast.Node.Index, conditional: bool) !RootFilterKind {
        const val = try self.evalExpr(expr, false, conditional);
        return switch (val) {
            .fixed_filters => |fs| .{ .fixed = fs },
            .empty_filters => .unfiltered,
            else => .unfiltered,
        };
    }

    fn evalExpr(self: *BuildEval, node: Ast.Node.Index, record_calls: bool, conditional: bool) anyerror!BuildVal {
        const tree = self.tree;
        switch (tree.nodeTag(node)) {
            .grouped_expression => return try self.evalExpr(tree.nodeData(node).node_and_token[0], record_calls, conditional),
            .unwrap_optional => return try self.evalExpr(tree.nodeData(node).node_and_token[0], record_calls, conditional),
            .@"try", .@"comptime", .@"nosuspend" => return try self.evalExpr(tree.nodeData(node).node, record_calls, conditional),
            .address_of => {
                const inner = tree.nodeData(node).node;
                return try self.evalExpr(inner, record_calls, conditional);
            },
            .string_literal, .multiline_string_literal => {
                if (try ast.decodeStringNode(self.a, tree, node)) |s| {
                    return .{ .str_lit = s };
                }
                return .unknown;
            },
            .identifier => {
                const name = try ast.decodeIdent(self.scratch, tree.tokenSlice(tree.nodeMainToken(node)));
                return self.lookupLocal(name);
            },
            .field_access => {
                const fa = tree.nodeData(node).node_and_token;
                const lhs = try self.evalExpr(fa[0], record_calls, conditional);
                const field = try ast.decodeIdent(self.scratch, tree.tokenSlice(fa[1]));
                if (std.mem.eql(u8, field, "addTest")) {
                    return .add_test_fn;
                }
                if (std.mem.eql(u8, field, "step")) {
                    switch (lhs) {
                        .run_step => return lhs,
                        .build_step => return .build_step,
                        else => {},
                    }
                }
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
                    .loop_elem => |fields| {
                        for (fields) |fs| {
                            if (std.mem.eql(u8, fs.field, field)) return .{ .str_set = fs.values };
                        }
                        return .unknown;
                    },
                    else => return .unknown,
                }
            },
            .array_init_one,
            .array_init_one_comma,
            .array_init_dot_two,
            .array_init_dot_two_comma,
            .array_init_dot,
            .array_init_dot_comma,
            .array_init,
            .array_init_comma,
            => return try self.evalArrayOrSliceInit(node, record_calls, conditional),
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
                if (si.ast.fields.len == 0) return .empty_filters;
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
                // Record evaluated arg values so we don't double-record side effects on inner calls.
                const arg_vals = try self.scratch.alloc(BuildVal, call.ast.params.len);
                for (call.ast.params, 0..) |arg, ai| {
                    arg_vals[ai] = try self.evalExpr(arg, record_calls, conditional);
                }

                if (tree.nodeTag(callee) == .identifier) {
                    const fn_name = try ast.decodeIdent(self.scratch, tree.tokenSlice(tree.nodeMainToken(callee)));
                    const callee_val = self.lookupLocal(fn_name);
                    if (record_calls) {
                        if (self.row_build != null and !self.in_helper_fn and
                            (std.mem.eql(u8, fn_name, "addTest") or callee_val == .add_test_fn))
                        {
                            try self.recordForbiddenAddTest(tree.nodeMainToken(callee));
                        }
                        if (self.test_helper) |helper| {
                            if (std.mem.eql(u8, fn_name, helper)) {
                                if (!self.in_reachable_fn) {
                                    const msg = try std.fmt.allocPrint(
                                        self.scratch,
                                        "addQsTest call inside unreachable function '{s}' is not called from 'build()'",
                                        .{self.current_fn_name},
                                    );
                                    try self.recordFinding(tree.nodeMainToken(callee), msg);
                                    return .unknown;
                                }
                                if (call.ast.params.len < 3) {
                                    try self.recordFinding(tree.nodeMainToken(callee), "addQsTest call is missing root_module argument");
                                    return .unknown;
                                }
                                const mod_expr = call.ast.params[2];
                                const mod_val = arg_vals[2];
                                const lc = tokenLineCol(tree, tree.nodeMainToken(mod_expr));
                                const rb = self.row_build.?;
                                const filt: RootFilterKind = if (call.ast.params.len >= 4)
                                    try self.extractFilterArg(call.ast.params[3], conditional)
                                else
                                    .unfiltered;
                                switch (mod_val) {
                                    .path => |p| {
                                        const idx = rb.roots.items.len;
                                        try rb.roots.append(self.a, .{
                                            .target = .{ .path = p },
                                            .line = lc.line,
                                            .col = lc.col,
                                            .filter = filt,
                                        });
                                        const one = try self.scratch.alloc(usize, 1);
                                        one[0] = idx;
                                        return .{ .test_compiles = one };
                                    },
                                    .pkg_mod => |pm| {
                                        const idx = rb.roots.items.len;
                                        try rb.roots.append(self.a, .{
                                            .target = .{ .pkg_mod = .{ .dep_name = pm.dep_name, .mod_name = pm.mod_name } },
                                            .line = lc.line,
                                            .col = lc.col,
                                            .filter = filt,
                                        });
                                        const one = try self.scratch.alloc(usize, 1);
                                        one[0] = idx;
                                        return .{ .test_compiles = one };
                                    },
                                    else => {
                                        try self.recordFinding(
                                            tree.nodeMainToken(mod_expr),
                                            "addQsTest root_module does not resolve to a b.path(\"...\") literal",
                                        );
                                        return .unknown;
                                    },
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
                    const recv_val = try self.evalExpr(fa[0], record_calls, conditional);

                    if (record_calls and self.row_build != null and !self.in_helper_fn and std.mem.eql(u8, method, "addTest")) {
                        try self.recordForbiddenAddTest(fa[1]);
                    }

                    if (std.mem.eql(u8, method, "createModule") and arg_vals.len >= 1) {
                        return arg_vals[0];
                    }
                    if (std.mem.eql(u8, method, "addModule") and arg_vals.len >= 2) {
                        const mod_val = arg_vals[1];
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
                        if (recv_val == .dep) {
                            if (try ast.decodeStringNode(self.scratch, tree, ast.unwrapNameExpr(tree, call.ast.params[0]))) |mod_name| {
                                return .{ .pkg_mod = .{
                                    .dep_name = recv_val.dep,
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
                    if (std.mem.eql(u8, method, "addRunArtifact") and arg_vals.len >= 1) {
                        if (arg_vals[0] == .test_compiles) {
                            return .{ .run_step = arg_vals[0].test_compiles };
                        }
                        return .{ .run_step = &.{} };
                    }
                    if (std.mem.eql(u8, method, "addSystemCommand")) {
                        return .{ .run_step = &.{} };
                    }
                    if (std.mem.eql(u8, method, "addArtifactArg") and arg_vals.len >= 1) {
                        if (arg_vals[0] == .test_compiles) {
                            const recv_unw = ast.unwrapParens(tree, fa[0]);
                            if (tree.nodeTag(recv_unw) == .identifier) {
                                const rname = try ast.decodeIdent(self.scratch, tree.tokenSlice(tree.nodeMainToken(recv_unw)));
                                try self.attachRunIdsToLocal(rname, arg_vals[0].test_compiles);
                            }
                        }
                        return .unknown;
                    }
                    if (std.mem.eql(u8, method, "step") or std.mem.eql(u8, method, "getInstallStep")) {
                        const recv_unw = ast.unwrapParens(tree, fa[0]);
                        if (tree.nodeTag(recv_unw) == .identifier) {
                            const rname = try ast.decodeIdent(self.scratch, tree.tokenSlice(tree.nodeMainToken(recv_unw)));
                            if (self.build_params.contains(rname)) {
                                return .build_step;
                            }
                        }
                        return .unknown;
                    }
                    if (std.mem.eql(u8, method, "dependOn") and arg_vals.len >= 1) {
                        if (record_calls and recv_val == .build_step) {
                            if (arg_vals[0] == .run_step) {
                                self.markWired(arg_vals[0].run_step);
                            }
                        }
                        return .unknown;
                    }
                    return .unknown;
                }

                // Catch aliased `addTest` invoked through any non-identifier callee expression
                // (e.g. `s.f(...)` where `s.f` evaluated to `.add_test_fn`).
                if (record_calls and self.row_build != null and !self.in_helper_fn) {
                    const callee_val = try self.evalExpr(callee, false, conditional);
                    if (callee_val == .add_test_fn) {
                        try self.recordForbiddenAddTest(tree.nodeMainToken(callee));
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
                    return try then_val.mergeBranches(else_val, self.scratch);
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
                var first_inp_val: BuildVal = .unknown;
                for (f.ast.inputs, 0..) |inp, ii| {
                    const iv = try self.evalExpr(inp, record_calls, conditional);
                    if (ii == 0) first_inp_val = iv;
                }
                try self.pushScope();
                if (first_inp_val == .struct_array) {
                    const pt = f.payload_token;
                    const ident_tok = if (tree.tokenTag(pt) == .asterisk) pt + 1 else pt;
                    if (tree.tokenTag(ident_tok) == .identifier) {
                        const pname = try ast.decodeIdent(self.scratch, tree.tokenSlice(ident_tok));
                        try self.bindLocal(pname, .{ .loop_elem = first_inp_val.struct_array });
                    }
                }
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
                    merged = if (merged) |m| try m.mergeBranches(cv, self.scratch) else cv;
                }
                return merged orelse .unknown;
            },
            .@"catch", .@"orelse" => {
                const pair = tree.nodeData(node).node_and_node;
                const lv = try self.evalExpr(pair[0], record_calls, conditional);
                const rv = try self.evalExpr(pair[1], record_calls, true);
                if (tree.nodeTag(node) == .@"catch") {
                    if (isDivergingExpr(tree, pair[1])) return lv;
                    return try lv.mergeBranches(rv, self.scratch);
                }
                return try lv.mergeBranches(rv, self.scratch);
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
                                entry.val = try entry.val.mergeBranches(val, self.scratch);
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

    fn bindFnParams(self: *BuildEval, fp: Ast.full.FnProto) !void {
        self.build_params = .empty;
        var it = fp.iterate(self.tree);
        while (it.next()) |param| {
            const ntok = param.name_token orelse continue;
            const pname = try ast.decodeIdent(self.scratch, self.tree.tokenSlice(ntok));
            const texpr = param.type_expr orelse continue;
            if (try isBuildPtrType(self.scratch, self.tree, texpr)) {
                try self.build_params.put(self.scratch, pname, {});
            } else if (try isStepPtrType(self.scratch, self.tree, texpr)) {
                try self.bindLocal(pname, .build_step);
            }
        }
    }

    fn collectFnReturnStruct(self: *BuildEval, fn_name: []const u8, fp: Ast.full.FnProto, body_node: Ast.Node.Index) !void {
        const tree = self.tree;
        var bbuf: [2]Ast.Node.Index = undefined;
        const stmts = tree.blockStatements(&bbuf, body_node) orelse return;
        try self.pushScope();
        defer self.popScope();
        try self.bindFnParams(fp);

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
                                existing.* = try existing.*.mergeBranches(val, self.scratch);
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

/// Collects all identifier/field-access callee names invoked inside `body_node` (for top-level
/// `build()` reachability call graph in `build.zig`).
fn collectCalledFnNames(
    scratch: std.mem.Allocator,
    tree: *const Ast,
    body_node: Ast.Node.Index,
    out: *std.ArrayListUnmanaged([]const u8),
) !void {
    const WalkCtx = struct {
        tree: *const Ast,
        scratch: std.mem.Allocator,
        out: *std.ArrayListUnmanaged([]const u8),

        fn visit(self: *@This(), node: Ast.Node.Index) anyerror!void {
            const t = self.tree;
            switch (t.nodeTag(node)) {
                .call_one, .call_one_comma, .call, .call_comma => {
                    var cbuf: [1]Ast.Node.Index = undefined;
                    if (t.fullCall(&cbuf, node)) |call| {
                        const callee = ast.unwrapParens(t, call.ast.fn_expr);
                        if (t.nodeTag(callee) == .identifier) {
                            const name = try ast.decodeIdent(self.scratch, t.tokenSlice(t.nodeMainToken(callee)));
                            try self.out.append(self.scratch, name);
                        } else if (t.nodeTag(callee) == .field_access) {
                            const fa = t.nodeData(callee).node_and_token;
                            const name = try ast.decodeIdent(self.scratch, t.tokenSlice(fa[1]));
                            try self.out.append(self.scratch, name);
                        }
                    }
                },
                else => {},
            }
            var child_buf: std.ArrayListUnmanaged(Ast.Node.Index) = .empty;
            defer child_buf.deinit(self.scratch);
            const kids = try ast.children(t, node, &child_buf, self.scratch);
            for (kids) |k| try self.visit(k);
        }
    };
    var ctx: WalkCtx = .{ .tree = tree, .scratch = scratch, .out = out };
    try ctx.visit(body_node);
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

    // Build function call graph (by name) to determine which functions are reachable from `build()`.
    var fn_callees: std.StringHashMapUnmanaged(std.ArrayListUnmanaged([]const u8)) = .empty;
    for (all_fns.items) |decl| {
        const pair = tree.nodeData(decl).node_and_node;
        var pbuf: [1]Ast.Node.Index = undefined;
        const fp = tree.fullFnProto(&pbuf, pair[0]) orelse continue;
        const ntok = fp.name_token orelse continue;
        const fn_name = try ast.decodeIdent(scratch, tree.tokenSlice(ntok));
        const gop = try fn_callees.getOrPut(scratch, fn_name);
        if (!gop.found_existing) gop.value_ptr.* = .empty;
        try collectCalledFnNames(scratch, tree, pair[1], gop.value_ptr);
    }

    var reachable_fns: std.StringHashMapUnmanaged(void) = .empty;
    var fn_queue: std.ArrayListUnmanaged([]const u8) = .empty;
    if (fn_callees.contains("build")) {
        try reachable_fns.put(scratch, "build", {});
        try fn_queue.append(scratch, "build");
    }
    var fq_head: usize = 0;
    while (fq_head < fn_queue.items.len) : (fq_head += 1) {
        const cur = fn_queue.items[fq_head];
        const list = fn_callees.get(cur) orelse continue;
        for (list.items) |callee| {
            if (fn_callees.contains(callee) and !reachable_fns.contains(callee)) {
                try reachable_fns.put(scratch, callee, {});
                try fn_queue.append(scratch, callee);
            }
        }
    }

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
        try eval.collectFnReturnStruct(fn_name, fp, pair[1]);
    }

    // Pass 2: walk every function in `build.zig` (including nested struct methods) to resolve
    // `addQsTest` roots (or `b.addModule` exports) and flag any direct or aliased `addTest(...)`
    // outside the file-scope `addQsTest` helper.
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
        eval.in_reachable_fn = reachable_fns.contains(fn_name);
        eval.current_fn_name = fn_name;
        try eval.pushScope();
        try eval.bindFnParams(fp);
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

    // 3. Collect test declarations, relative imports, `addTest` sites, container bindings, and test/comptime refs.
    const owned_rel = try a.dupe(u8, rel_path);
    var info: FileInfo = .{ .rel_path = owned_rel };

    const FileScanVisitor = struct {
        a: std.mem.Allocator,
        scratch: std.mem.Allocator,
        tree: *const Ast,
        rel_path: []const u8,
        info: *FileInfo,
        add_test_aliases: std.StringHashMapUnmanaged(void) = .empty,

        fn exprIsAddTestRef(self: *const @This(), expr: Ast.Node.Index) !bool {
            const cur = ast.unwrapParens(self.tree, expr);
            return switch (self.tree.nodeTag(cur)) {
                .address_of => try self.exprIsAddTestRef(self.tree.nodeData(cur).node),
                .field_access => blk: {
                    const fa = self.tree.nodeData(cur).node_and_token;
                    const name = try ast.decodeIdent(self.scratch, self.tree.tokenSlice(fa[1]));
                    break :blk std.mem.eql(u8, name, "addTest");
                },
                .identifier => blk: {
                    const name = try ast.decodeIdent(self.scratch, self.tree.tokenSlice(self.tree.nodeMainToken(cur)));
                    break :blk std.mem.eql(u8, name, "addTest") or self.add_test_aliases.contains(name);
                },
                else => false,
            };
        }

        pub fn enter(self: *@This(), node: Ast.Node.Index) !bool {
            const t = self.tree;
            switch (t.nodeTag(node)) {
                .test_decl => {
                    const lc = tokenLineCol(t, t.nodeMainToken(node));
                    if (!self.info.has_test) {
                        self.info.has_test = true;
                        self.info.first_test_line = lc.line;
                        self.info.first_test_col = lc.col;
                    }
                    const opt_name_tok = t.nodeData(node).opt_token_and_node[0];
                    const decoded_name: ?[]const u8 = if (opt_name_tok.unwrap()) |ntok| blk: {
                        if (t.tokenTag(ntok) == .string_literal) {
                            break :blk try std.zig.string_literal.parseAlloc(self.a, t.tokenSlice(ntok));
                        }
                        break :blk try ast.decodeIdent(self.a, t.tokenSlice(ntok));
                    } else null;
                    try self.info.test_decls.append(self.a, .{
                        .name = decoded_name,
                        .line = lc.line,
                        .col = lc.col,
                    });
                },
                .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
                    if (try extractRelativeImportExpr(self.a, self.scratch, t, self.rel_path, node)) |target| {
                        try self.info.all_rel_imports.append(self.a, target);
                    }
                },
                .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
                    const vd = t.fullVarDecl(node).?;
                    if (vd.ast.init_node.unwrap()) |init_n| {
                        if (try self.exprIsAddTestRef(init_n)) {
                            const vname = try ast.decodeIdent(self.scratch, t.tokenSlice(vd.ast.mut_token + 1));
                            try self.add_test_aliases.put(self.scratch, vname, {});
                        }
                    }
                },
                .call_one, .call_one_comma, .call, .call_comma => {
                    var cbuf: [1]Ast.Node.Index = undefined;
                    if (t.fullCall(&cbuf, node)) |call| {
                        if (try self.exprIsAddTestRef(call.ast.fn_expr)) {
                            const lc = tokenLineCol(t, t.nodeMainToken(call.ast.fn_expr));
                            try self.info.add_test_sites.append(self.a, .{ .line = lc.line, .col = lc.col });
                        }
                    }
                },
                else => {},
            }
            return true;
        }
    };

    var scanner: FileScanVisitor = .{
        .a = a,
        .scratch = scratch,
        .tree = tree,
        .rel_path = rel_path,
        .info = &info,
    };
    try ast.walk(scratch, tree, &scanner, FileScanVisitor);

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

fn testMatchesAnyFilter(test_name: ?[]const u8, filters: []const []const u8) bool {
    const name = test_name orelse return false;
    for (filters) |f| {
        if (f.len == 0 or std.mem.indexOf(u8, name, f) != null) return true;
    }
    return false;
}

/// Evaluates all `tests_reached` rows in `RunState.finalize` (before `ZC-STALE`), emitting
/// findings for missing `build.zig` / `addQsTest`, unresolvable/unwired test roots, raw or aliased
/// `addTest` bypasses (including inside `.zig` helpers imported by `build.zig`), uncovered tests
/// under fixed-filter roots, and unreached test-bearing files (consuming matching `row.allow` rows).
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

        // Flag any direct or aliased `addTest(...)` calls inside `.zig` files transitively
        // imported by `build.zig`.
        {
            var build_helpers_seen: std.StringHashMapUnmanaged(void) = .empty;
            var helper_queue: std.ArrayListUnmanaged([]const u8) = .empty;
            if (state.files.get(spec.build_zig_path)) |binfo| {
                for (binfo.all_rel_imports.items) |imp| {
                    if (!std.mem.eql(u8, imp, spec.build_zig_path) and !build_helpers_seen.contains(imp)) {
                        try build_helpers_seen.put(scratch, imp, {});
                        try helper_queue.append(scratch, imp);
                    }
                }
            }
            var hq_head: usize = 0;
            while (hq_head < helper_queue.items.len) : (hq_head += 1) {
                const hpath = helper_queue.items[hq_head];
                const hinfo = state.files.get(hpath) orelse continue;
                for (hinfo.add_test_sites.items) |site| {
                    const msg = try std.fmt.allocPrint(
                        allocator,
                        "direct or aliased addTest() call inside helper '{s}' imported by '{s}' is forbidden; use '{s}'",
                        .{ hpath, spec.build_zig_path, spec.test_helper },
                    );
                    defer allocator.free(msg);
                    try report.addFinding(allocator, hpath, site.line, site.col, row.id, msg, "");
                }
                for (hinfo.all_rel_imports.items) |imp| {
                    if (!std.mem.eql(u8, imp, spec.build_zig_path) and !build_helpers_seen.contains(imp)) {
                        try build_helpers_seen.put(scratch, imp, {});
                        try helper_queue.append(scratch, imp);
                    }
                }
            }
        }

        // Track unfiltered reachability AND fixed-filter-only reachability separately.
        var unfiltered_reached: std.StringHashMapUnmanaged(void) = .empty;
        var unfiltered_queue: std.ArrayListUnmanaged([]const u8) = .empty;
        var filtered_files: std.StringHashMapUnmanaged(std.ArrayListUnmanaged([]const u8)) = .empty;

        for (rb.roots.items) |cand| {
            if (!cand.wired) {
                const msg = try std.fmt.allocPrint(
                    allocator,
                    "'{s}' root is not wired to any runnable build step (addRunArtifact/addArtifactArg + dependOn)",
                    .{spec.test_helper},
                );
                defer allocator.free(msg);
                try report.addFinding(allocator, spec.build_zig_path, cand.line, cand.col, row.id, msg, "");
                continue;
            }

            const resolved_file: ?[]const u8 = switch (cand.target) {
                .path => |p| p,
                .pkg_mod => |pm| blk: {
                    const pkg_dir: ?[]const u8 = if (state.has_build_zig_zon)
                        state.dep_dirs.get(pm.dep_name)
                    else
                        try std.fmt.allocPrint(scratch, "packages/{s}", .{pm.dep_name});

                    const resolved_path: ?[]const u8 = if (pkg_dir) |dir| inner: {
                        const pkg_build = try std.fmt.allocPrint(scratch, "{s}/build.zig", .{dir});
                        const key = try std.fmt.allocPrint(scratch, "{s}\x00{s}", .{ pkg_build, pm.mod_name });
                        break :inner state.pkg_modules.get(key);
                    } else null;

                    if (resolved_path == null) {
                        const msg = try std.fmt.allocPrint(
                            allocator,
                            "addQsTest dependency module '{s}.{s}' does not resolve to a b.path(\"...\") literal",
                            .{ pm.dep_name, pm.mod_name },
                        );
                        defer allocator.free(msg);
                        try report.addFinding(allocator, spec.build_zig_path, cand.line, cand.col, row.id, msg, "");
                    }
                    break :blk resolved_path;
                },
            };

            const root_file = resolved_file orelse continue;
            switch (cand.filter) {
                .unfiltered => {
                    if (!unfiltered_reached.contains(root_file)) {
                        try unfiltered_reached.put(scratch, root_file, {});
                        try unfiltered_queue.append(scratch, root_file);
                    }
                },
                .fixed => |fs| {
                    // BFS transitive files from this fixed-filter root and record its filters on each.
                    var seen: std.StringHashMapUnmanaged(void) = .empty;
                    var q: std.ArrayListUnmanaged([]const u8) = .empty;
                    try seen.put(scratch, root_file, {});
                    try q.append(scratch, root_file);
                    var qh: usize = 0;
                    while (qh < q.items.len) : (qh += 1) {
                        const cf = q.items[qh];
                        const gop = try filtered_files.getOrPut(scratch, cf);
                        if (!gop.found_existing) gop.value_ptr.* = .empty;
                        for (fs) |f| try gop.value_ptr.append(scratch, f);

                        const finfo = state.files.get(cf) orelse continue;
                        for (finfo.refs.items) |ref| {
                            const target: ?[]const u8 = switch (ref) {
                                .direct => |p| p,
                                .symbol_path => |sp| try resolveSymbolPathInFiles(scratch, &state.files, cf, sp, 0),
                            };
                            if (target) |t| {
                                if (state.files.contains(t) and !seen.contains(t)) {
                                    try seen.put(scratch, t, {});
                                    try q.append(scratch, t);
                                }
                            }
                        }
                    }
                },
            }
        }

        // BFS from all unfiltered roots.
        var head: usize = 0;
        while (head < unfiltered_queue.items.len) : (head += 1) {
            const cur_file = unfiltered_queue.items[head];
            const finfo = state.files.get(cur_file) orelse continue;
            for (finfo.refs.items) |ref| {
                const target: ?[]const u8 = switch (ref) {
                    .direct => |p| p,
                    .symbol_path => |sp| try resolveSymbolPathInFiles(scratch, &state.files, cur_file, sp, 0),
                };
                if (target) |t| {
                    if (state.files.contains(t) and !unfiltered_reached.contains(t)) {
                        try unfiltered_reached.put(scratch, t, {});
                        try unfiltered_queue.append(scratch, t);
                    }
                }
            }
        }

        // Report every in-scope test-bearing file not covered (deterministic walked order).
        for (state.file_order.items) |rel_path| {
            if (!isFileCheckedByRule(rel_path, row.scope)) continue;
            const finfo = state.files.get(rel_path) orelse continue;
            if (!finfo.has_test) continue;
            if (unfiltered_reached.contains(rel_path)) continue;

            // If reached solely by fixed-filter root(s), verify every test decl is matched by at least one filter.
            if (filtered_files.get(rel_path)) |flt_list| {
                for (finfo.test_decls.items) |td| {
                    if (!testMatchesAnyFilter(td.name, flt_list.items)) {
                        const tname = td.name orelse "<unnamed>";
                        const msg = try std.fmt.allocPrint(
                            allocator,
                            "test '{s}' in '{s}' is not matched by any fixed filter registered for this file in '{s}'",
                            .{ tname, rel_path, spec.build_zig_path },
                        );
                        defer allocator.free(msg);
                        try report.addFinding(allocator, rel_path, td.line, td.col, row.id, msg, "");
                    }
                }
                continue;
            }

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
        \\    const test_step = b.step("test", "run tests");
        \\    const dep = b.dependency("foo", .{});
        \\    const root_mod = b.createModule(.{ .root_source_file = b.path("src/root.zig") });
        \\    test_step.dependOn(&b.addRunArtifact(addQsTest(b, "root-test", root_mod, filters)).step);
        \\    test_step.dependOn(&b.addRunArtifact(addQsTest(b, "foo-test", dep.module("foo_mod"), filters)).step);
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
        \\test "ep1_root" { _ = sub; }
    ;
    const sub_src: [:0]const u8 =
        \\fn probe(b: anytype) void { const at = b.addTest; _ = at(.{}); }
        \\test "sub" { _ = &probe; }
    ;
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
