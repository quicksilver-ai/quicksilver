// SPDX-License-Identifier: Apache-2.0
//! Resolved build-graph verifier for `MG-1` (module-graph ownership / multi-seed alias closure)
//! and `T-REACH` (test-file reachability and fixed-filter coverage, #1196).
//!
//! Consumes a TSV manifest emitted by `scripts/build_graph_audit.zig` at `zig build` configure time:
//!   CORE_ROOT\t<canonical_abs_path>
//!   NON_CORE_ROOT\t<canonical_abs_path>
//!   REPO_ROOT\t<canonical_abs_path>                                       (enables T-REACH)
//!   SKIP_ROOT_DIR\t<single_dir_name>                                       (optional)
//!   TEST_ROOT\t<gate_step>\t<module_label>\t<canonical_zig>\t<unfiltered|fixed>[\t<filter>...]
//!   TEST_UNCONFIGURED\t<repo_rel_path_or_dir_prefix>
//!   TEST_UNCONFIGURED_FILTER\t<repo_rel_path>\t<filter_substring>
//!   GPU_PROGRAM\t<program_name>
//!
//! GPU-RUN: the GPU step of `.github/workflows/ci.yml` must start `./zig-out/bin/<program_name>` for every `GPU_PROGRAM`. A program
//! that is built and not started has tests that never run.
//!
//! MG-1:
//! 1. Fails closed (`ZC-SCOPE` / `ZC-READ` / `ZC-PARSE`) if `CORE_ROOT` is empty or any listed
//!    file cannot be read/parsed.
//! 2. Seeds `core_closure` from EVERY `CORE_ROOT` and expands via non-test relative
//!    `@import("...zig")` edges.
//! 3. For every `NON_CORE_ROOT`, checks whether the root itself or any file reachable via
//!    relative `@import("...zig")` (including inside `test {}` blocks) intersects `core_closure`.
//!
//! T-REACH (enabled when `REPO_ROOT` is present):
//! 1. Walks all in-repo `.zig` files (via `walk.collectZigFiles`) and parses every file's `test`
//!    declarations plus container-level relative `@import("...zig")` bindings and container-level
//!    `test` / `comptime` references (`_ = x;`, `_ = @import("...zig");`, `_ = a.b;`,
//!    `std.testing.refAllDecls[Recursive](...)`).
//! 2. Seeds from every configured `TEST_ROOT` reached through a gate step's `Step.Run` ->
//!    `Step.Compile(.@"test")`, propagating either `unfiltered` coverage or the union of `fixed`
//!    filter substrings strictly along relative `@import("...zig")` edges within that module
//!    (Zig 0.17.1 never runs tests in another named module imported via `@import("pkg")`).
//! 3. Reports `T-REACH` for every repo file with a `test` block that is neither covered by an
//!    `unfiltered` root, matched by a `fixed` filter (unnamed `test {}` always runs under Zig's
//!    test runner), marked `TEST_UNCONFIGURED` / `TEST_UNCONFIGURED_FILTER` for an inactive branch
//!    of this configure invocation, nor matched by a shrink-only allow entry. Stale allow entries
//!    fail with `ZC-STALE`.
//!
//! What `T-REACH` still cannot see:
//! - Tests gated behind compile-time `build.zig` `-D` options, target-OS guards, or optional
//!   vendor adapters that are inactive in the audited configure invocation (e.g. `-Dmicrobench`,
//!   `-Dquicktok-golden-manifest`, macOS-only `objc-pool-*` on Linux, or `quicktok`/`quickserve`
//!   when the adapter is absent) unless audited under that configuration.
//! - Gate steps registered in `build.zig` for manual or hardware-only runs that no CI workflow
//!   executes (`qwen4-fus-parity`, `cuda-driver-test`).
//! - Tests inside nested containers (`const S = struct { test "x" {} };`), which are counted at
//!   file level even though Zig runs them only when `S` is referenced from a test.
//! - Tests skipped at runtime (`return error.SkipZigTest`, environment-variable guards, or
//!   OS/arch early returns inside a `test` body).
//! - Standalone sub-packages with their own independent `build.zig` not wired into root
//!   `build.zig` (e.g. `tests/consumer/build.zig`).
//! - Comptime-only `if (cond) { _ = @import("..."); }` branches inside container-level `test` or
//!   `comptime` blocks where `cond` evaluates to `false` at compile time (AST reference closure
//!   conservatively treats syntactically present references inside `test`/`comptime` as reached).

const std = @import("std");
const Ast = std.zig.Ast;
const root = @import("root.zig");
const ast = @import("ast.zig");
const walk = @import("walk.zig");

pub const TReachAllow = struct {
    path: []const u8,
    count: u32 = 1,
    reason: []const u8,
    remover: []const u8,
};

/// Shrink-only allowlist of permanently or deferred unreached test-bearing files in the core repo.
/// Any entry whose file becomes reached fails with `ZC-STALE` until removed.
pub const DEFAULT_T_REACH_ALLOW = [_]TReachAllow{
    .{
        .path = "scripts/ci/gpu-test-runner-fixture.zig",
        .count = 1,
        .reason = "compile-only CI fixture compiled directly by .github/workflows/ci.yml to test scripts/ci/run-gpu-tests.py",
        .remover = "remove if gpu-test-runner-fixture.zig moves into build.zig addQsTest",
    },
    .{
        .path = "tests/consumer/main.zig",
        .count = 1,
        .reason = "standalone downstream consumer fixture built and tested by its own build.zig via scripts/test-consumer-fixture.sh",
        .remover = "permanent: external consumer package fixture must stay outside root build.zig",
    },
};

const FileEdges = struct {
    non_test: std.ArrayListUnmanaged([]u8) = .empty,
    all: std.ArrayListUnmanaged([]u8) = .empty,

    fn deinit(self: *FileEdges, allocator: std.mem.Allocator) void {
        for (self.non_test.items) |p| allocator.free(p);
        self.non_test.deinit(allocator);
        for (self.all.items) |p| allocator.free(p);
        self.all.deinit(allocator);
    }
};

const ImportWalker = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    tree: *const Ast,
    file_dir: []const u8,
    edges: *FileEdges,
    in_test: bool = false,
    test_stack: std.ArrayListUnmanaged(bool) = .empty,

    fn deinit(self: *ImportWalker) void {
        self.test_stack.deinit(self.allocator);
    }

    pub fn enter(self: *ImportWalker, node: Ast.Node.Index) !bool {
        const tree = self.tree;
        const tag = tree.nodeTag(node);
        const prev_in_test = self.in_test;
        try self.test_stack.append(self.allocator, prev_in_test);
        if (tag == .test_decl) {
            self.in_test = true;
            return true;
        }
        switch (tag) {
            .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
                const main_tok = tree.nodeMainToken(node);
                const bname = tree.tokenSlice(main_tok);
                if (std.mem.eql(u8, bname, "@import")) {
                    var pbuf: [2]Ast.Node.Index = undefined;
                    const params = tree.builtinCallParams(&pbuf, node) orelse &.{};
                    if (params.len >= 1) {
                        const imp_node = ast.unwrapNameExpr(tree, params[0]);
                        if (try ast.decodeStringNode(self.allocator, tree, imp_node)) |imp_str| {
                            defer self.allocator.free(imp_str);
                            if (std.mem.endsWith(u8, imp_str, ".zig")) {
                                const resolved = try resolveImportTarget(self.allocator, self.io, self.file_dir, imp_str);
                                self.edges.all.append(self.allocator, resolved) catch |e| {
                                    self.allocator.free(resolved);
                                    return e;
                                };
                                if (!self.in_test) {
                                    const copy = try self.allocator.dupe(u8, resolved);
                                    errdefer self.allocator.free(copy);
                                    try self.edges.non_test.append(self.allocator, copy);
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

    pub fn exit(self: *ImportWalker, _: Ast.Node.Index) !void {
        self.in_test = self.test_stack.pop().?;
    }
};

fn resolveImportTarget(
    allocator: std.mem.Allocator,
    io: std.Io,
    file_dir: []const u8,
    imp_str: []const u8,
) ![]u8 {
    const joined = try std.fs.path.resolve(allocator, &.{ file_dir, imp_str });
    if (std.Io.Dir.cwd().realPathFileAlloc(io, joined, allocator)) |real| {
        defer allocator.free(real);
        allocator.free(joined);
        return try allocator.dupe(u8, real);
    } else |_| {
        return joined;
    }
}

fn parseFileEdges(
    allocator: std.mem.Allocator,
    io: std.Io,
    file_path: []const u8,
    cache: *std.StringHashMapUnmanaged(FileEdges),
    report: *root.Report,
) !?*const FileEdges {
    if (cache.getPtr(file_path)) |existing| return existing;

    const raw = switch (try walk.readFileLimited(allocator, io, file_path)) {
        .ok => |b| b,
        .too_large => {
            try report.addFinding(allocator, file_path, 1, 1, "ZC-BYTES", "file exceeds 16 MiB limit", "");
            return null;
        },
        .read_err => |err| {
            const msg = try std.fmt.allocPrint(allocator, "cannot read resolved graph file: {s}", .{@errorName(err)});
            defer allocator.free(msg);
            try report.addFinding(allocator, file_path, 1, 1, "ZC-READ", msg, "");
            return null;
        },
    };
    defer allocator.free(raw);

    if (std.mem.indexOfScalar(u8, raw, 0) != null or !std.unicode.utf8ValidateSlice(raw)) {
        try report.addFinding(allocator, file_path, 1, 1, "ZC-BYTES", "invalid UTF-8 or NUL byte in resolved graph file", "");
        return null;
    }

    const src_z = try allocator.allocSentinel(u8, raw.len, 0);
    defer allocator.free(src_z);
    @memcpy(src_z, raw);

    var tree = try Ast.parse(allocator, src_z, .{ .mode = .zig });
    defer tree.deinit(allocator);
    if (tree.errors.len > 0) {
        const msg = if (tree.errors.len == 1)
            try std.fmt.allocPrint(allocator, "Zig parse error in resolved graph file: {s}", .{@tagName(tree.errors[0].tag)})
        else
            try std.fmt.allocPrint(allocator, "Zig parse error in resolved graph file: {s} (+ {d} more parse error(s))", .{ @tagName(tree.errors[0].tag), tree.errors.len - 1 });
        defer allocator.free(msg);
        try report.addFinding(allocator, file_path, 1, 1, "ZC-PARSE", msg, "");
        return null;
    }

    var edges: FileEdges = .{};
    errdefer edges.deinit(allocator);
    const file_dir = std.fs.path.dirname(file_path) orelse ".";
    var walker: ImportWalker = .{
        .allocator = allocator,
        .io = io,
        .tree = &tree,
        .file_dir = file_dir,
        .edges = &edges,
    };
    defer walker.deinit();
    try ast.walk(allocator, &tree, &walker, ImportWalker);

    const key = try allocator.dupe(u8, file_path);
    errdefer allocator.free(key);
    try cache.put(allocator, key, edges);
    return cache.getPtr(key).?;
}

// ── T-REACH resolved-graph verifier ──

const TestRootEntry = struct {
    gate_step: []const u8,
    module_label: []const u8,
    root_abs: []const u8,
    fixed_filters: []const []const u8,
    line_no: u32,
};

const UnconfiguredFilterEntry = struct {
    rel_path: []const u8,
    filter: []const u8,
};

const RefKind = union(enum) {
    direct: []const u8,
    symbol_path: []const []const u8,
};

const TestDeclInfo = struct {
    line: u32,
    col: u32,
    name: ?[]const u8,
};

const TestFileInfo = struct {
    rel_path: []const u8,
    abs_path: []const u8,
    tests: std.ArrayListUnmanaged(TestDeclInfo) = .empty,
    /// Top-level `const x = @import("rel.zig");`
    imports: std.StringHashMapUnmanaged([]const u8) = .empty,
    /// Top-level `const a = struct { const b = @import("rel.zig"); };` keyed by `"a\x00b"`.
    nested_imports: std.StringHashMapUnmanaged([]const u8) = .empty,
    /// Top-level `const x = a.b...;`
    reexports: std.StringHashMapUnmanaged([]const []const u8) = .empty,
    /// Test-reaching references inside container-level `test` or `comptime` blocks.
    refs: std.ArrayListUnmanaged(RefKind) = .empty,
    covered_unfiltered: bool = false,
    fixed_filters: std.ArrayListUnmanaged([]const u8) = .empty,
};

fn tokenLineCol(tree: *const Ast, tok: Ast.TokenIndex) struct { line: u32, col: u32 } {
    const loc = tree.tokenLocation(0, tok);
    return .{
        .line = @intCast(loc.line + 1),
        .col = @intCast(loc.column + 1),
    };
}

/// Resolves relative `@import("...zig")` within the same module. Named-module imports
/// (`@import("pkg")`) intentionally return `null`: Zig only executes tests in the root module
/// of a `Step.Compile`, never across named-module boundaries.
fn extractRelativeImportTarget(
    a: std.mem.Allocator,
    io: std.Io,
    tree: *const Ast,
    file_dir: []const u8,
    expr: Ast.Node.Index,
) !?[]const u8 {
    const cur = ast.unwrapNameExpr(tree, expr);
    switch (tree.nodeTag(cur)) {
        .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
            if (!std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(cur)), "@import")) return null;
            var pbuf: [2]Ast.Node.Index = undefined;
            const params = tree.builtinCallParams(&pbuf, cur) orelse return null;
            if (params.len != 1) return null;
            const raw = try ast.decodeStringNode(a, tree, ast.unwrapNameExpr(tree, params[0])) orelse return null;
            if (!walk.isZigFilename(raw)) return null;
            return try resolveImportTarget(a, io, file_dir, raw);
        },
        else => return null,
    }
}

fn extractSymbolPath(
    a: std.mem.Allocator,
    tree: *const Ast,
    expr: Ast.Node.Index,
) !?[]const []const u8 {
    var rev: std.ArrayListUnmanaged([]const u8) = .empty;
    var cur = ast.unwrapParens(tree, expr);
    while (true) {
        switch (tree.nodeTag(cur)) {
            .identifier => {
                const name = try ast.decodeIdent(a, tree.tokenSlice(tree.nodeMainToken(cur)));
                try rev.append(a, name);
                break;
            },
            .field_access => {
                const fa = tree.nodeData(cur).node_and_token;
                const name = try ast.decodeIdent(a, tree.tokenSlice(fa[1]));
                try rev.append(a, name);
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

fn isRefAllDeclsCallee(a: std.mem.Allocator, tree: *const Ast, fn_expr: Ast.Node.Index) !bool {
    const cur = ast.unwrapParens(tree, fn_expr);
    const name_tok: Ast.TokenIndex = switch (tree.nodeTag(cur)) {
        .identifier => tree.nodeMainToken(cur),
        .field_access => tree.nodeData(cur).node_and_token[1],
        else => return false,
    };
    const name = try ast.decodeIdent(a, tree.tokenSlice(name_tok));
    return std.mem.eql(u8, name, "refAllDecls") or std.mem.eql(u8, name, "refAllDeclsRecursive");
}

fn recordRefExpr(
    a: std.mem.Allocator,
    io: std.Io,
    tree: *const Ast,
    file_dir: []const u8,
    expr: Ast.Node.Index,
    local_imports: *const std.StringHashMapUnmanaged([]const u8),
    info: *TestFileInfo,
) !void {
    if (try extractRelativeImportTarget(a, io, tree, file_dir, expr)) |target| {
        try info.refs.append(a, .{ .direct = target });
        return;
    }
    if (try extractSymbolPath(a, tree, expr)) |sym_path| {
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
    io: std.Io,
    tree: *const Ast,
    file_dir: []const u8,
    node: Ast.Node.Index,
    local_imports: *std.StringHashMapUnmanaged([]const u8),
    info: *TestFileInfo,
) anyerror!void {
    switch (tree.nodeTag(node)) {
        .block_two, .block_two_semicolon, .block, .block_semicolon => {
            var bbuf: [2]Ast.Node.Index = undefined;
            const stmts = tree.blockStatements(&bbuf, node) orelse return;
            for (stmts) |s| {
                try collectBlockRefs(a, io, tree, file_dir, s, local_imports, info);
            }
        },
        .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
            const vd = tree.fullVarDecl(node).?;
            const init_n = vd.ast.init_node.unwrap() orelse return;
            if (try extractRelativeImportTarget(a, io, tree, file_dir, init_n)) |target| {
                const vname = try ast.decodeIdent(a, tree.tokenSlice(vd.ast.mut_token + 1));
                try local_imports.put(a, vname, target);
            }
        },
        .assign => {
            const pair = tree.nodeData(node).node_and_node;
            if (tree.nodeTag(pair[0]) == .identifier and std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(pair[0])), "_")) {
                try recordRefExpr(a, io, tree, file_dir, pair[1], local_imports, info);
            }
        },
        .call_one, .call_one_comma, .call, .call_comma => {
            var cbuf: [1]Ast.Node.Index = undefined;
            const call = tree.fullCall(&cbuf, node) orelse return;
            if (call.ast.params.len == 1 and try isRefAllDeclsCallee(a, tree, call.ast.fn_expr)) {
                try recordRefExpr(a, io, tree, file_dir, call.ast.params[0], local_imports, info);
            }
        },
        else => {},
    }
}

const TestDeclCollector = struct {
    a: std.mem.Allocator,
    tree: *const Ast,
    tests: *std.ArrayListUnmanaged(TestDeclInfo),

    pub fn enter(self: *TestDeclCollector, node: Ast.Node.Index) !bool {
        if (self.tree.nodeTag(node) == .test_decl) {
            const main_tok = self.tree.nodeMainToken(node);
            const lc = tokenLineCol(self.tree, main_tok);
            var name_opt: ?[]const u8 = null;
            if (self.tree.nodeData(node).opt_token_and_node[0].unwrap()) |ntok| {
                const slice = self.tree.tokenSlice(ntok);
                name_opt = switch (self.tree.tokenTag(ntok)) {
                    .string_literal => std.zig.string_literal.parseAlloc(self.a, slice) catch slice,
                    .identifier => try ast.decodeIdent(self.a, slice),
                    else => slice,
                };
            }
            try self.tests.append(self.a, .{
                .line = lc.line,
                .col = lc.col,
                .name = name_opt,
            });
        }
        return true;
    }
};

fn extractTestFileInfo(
    a: std.mem.Allocator,
    io: std.Io,
    rel_path: []const u8,
    abs_path: []const u8,
    raw_bytes: []const u8,
    report_alloc: std.mem.Allocator,
    report: *root.Report,
) !?TestFileInfo {
    if (std.mem.indexOfScalar(u8, raw_bytes, 0) != null or !std.unicode.utf8ValidateSlice(raw_bytes)) {
        try report.addFinding(report_alloc, rel_path, 1, 1, "ZC-BYTES", "invalid UTF-8 or NUL byte in repo file", "");
        return null;
    }
    const src_z = try a.allocSentinel(u8, raw_bytes.len, 0);
    @memcpy(src_z, raw_bytes);
    var tree = try Ast.parse(a, src_z, .{ .mode = .zig });
    defer tree.deinit(a);
    if (tree.errors.len > 0) {
        const msg = try std.fmt.allocPrint(report_alloc, "Zig parse error in repo file: {s}", .{@tagName(tree.errors[0].tag)});
        defer report_alloc.free(msg);
        try report.addFinding(report_alloc, rel_path, 1, 1, "ZC-PARSE", msg, "");
        return null;
    }

    const file_dir = std.fs.path.dirname(abs_path) orelse ".";
    var info: TestFileInfo = .{
        .rel_path = try a.dupe(u8, rel_path),
        .abs_path = try a.dupe(u8, abs_path),
    };

    var tcol: TestDeclCollector = .{ .a = a, .tree = &tree, .tests = &info.tests };
    try ast.walk(a, &tree, &tcol, TestDeclCollector);

    for (tree.rootDecls()) |decl| {
        switch (tree.nodeTag(decl)) {
            .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
                const vd = tree.fullVarDecl(decl).?;
                const init_n = vd.ast.init_node.unwrap() orelse continue;
                const vname = try ast.decodeIdent(a, tree.tokenSlice(vd.ast.mut_token + 1));

                if (try extractRelativeImportTarget(a, io, &tree, file_dir, init_n)) |target| {
                    try info.imports.put(a, vname, target);
                    continue;
                }

                var cbuf: [2]Ast.Node.Index = undefined;
                if (tree.fullContainerDecl(&cbuf, ast.unwrapParens(&tree, init_n))) |cd| {
                    for (cd.ast.members) |mem| {
                        switch (tree.nodeTag(mem)) {
                            .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
                                const mvd = tree.fullVarDecl(mem).?;
                                const minit = mvd.ast.init_node.unwrap() orelse continue;
                                if (try extractRelativeImportTarget(a, io, &tree, file_dir, minit)) |target| {
                                    const mname = try ast.decodeIdent(a, tree.tokenSlice(mvd.ast.mut_token + 1));
                                    const key = try std.fmt.allocPrint(a, "{s}\x00{s}", .{ vname, mname });
                                    try info.nested_imports.put(a, key, target);
                                }
                            },
                            else => {},
                        }
                    }
                    continue;
                }

                if (try extractSymbolPath(a, &tree, init_n)) |sym_path| {
                    try info.reexports.put(a, vname, sym_path);
                }
            },
            .test_decl => {
                const body = tree.nodeData(decl).opt_token_and_node[1];
                var local_imports: std.StringHashMapUnmanaged([]const u8) = .empty;
                try collectBlockRefs(a, io, &tree, file_dir, body, &local_imports, &info);
            },
            .@"comptime" => {
                const body = tree.nodeData(decl).node;
                var local_imports: std.StringHashMapUnmanaged([]const u8) = .empty;
                try collectBlockRefs(a, io, &tree, file_dir, body, &local_imports, &info);
            },
            else => {},
        }
    }

    return info;
}

fn resolveSymbolTarget(
    a: std.mem.Allocator,
    files: []const TestFileInfo,
    abs_to_idx: *const std.StringHashMapUnmanaged(usize),
    start_file_abs: []const u8,
    sym_path: []const []const u8,
    depth: u8,
) !?[]const u8 {
    if (depth > 16 or sym_path.len == 0) return null;
    const idx = abs_to_idx.get(start_file_abs) orelse return null;
    const finfo = &files[idx];

    if (finfo.imports.get(sym_path[0])) |target| {
        if (sym_path.len == 1) return target;
        return try resolveSymbolTarget(a, files, abs_to_idx, target, sym_path[1..], depth + 1);
    }

    if (sym_path.len >= 2) {
        const key = try std.fmt.allocPrint(a, "{s}\x00{s}", .{ sym_path[0], sym_path[1] });
        if (finfo.nested_imports.get(key)) |target| {
            if (sym_path.len == 2) return target;
            return try resolveSymbolTarget(a, files, abs_to_idx, target, sym_path[2..], depth + 1);
        }
    }

    if (finfo.reexports.get(sym_path[0])) |rhs| {
        const target = (try resolveSymbolTarget(a, files, abs_to_idx, start_file_abs, rhs, depth + 1)) orelse return null;
        if (sym_path.len == 1) return target;
        return try resolveSymbolTarget(a, files, abs_to_idx, target, sym_path[1..], depth + 1);
    }

    return null;
}

fn isUnconfiguredPath(rel_path: []const u8, unconfigured: []const []const u8) bool {
    for (unconfigured) |entry| {
        if (std.mem.endsWith(u8, entry, "/")) {
            if (std.mem.startsWith(u8, rel_path, entry)) return true;
        } else if (std.mem.eql(u8, rel_path, entry)) {
            return true;
        }
    }
    return false;
}

fn testMatchesAnyFilter(test_name: ?[]const u8, filters: []const []const u8) bool {
    // Zig executes unnamed `test {}` blocks regardless of `--test-filter`.
    const name = test_name orelse return true;
    for (filters) |flt| {
        if (std.mem.indexOf(u8, name, flt) != null) return true;
    }
    return false;
}

const CI_WORKFLOW = ".github/workflows/ci.yml";
const GPU_CI_STEP = "      - name: Run Metal GPU test binary with skip allow-list (Lane A)\n";

/// True if a line of the step names `./zig-out/bin/<name>` as a whole word, outside of a comment.
fn stepStartsProgram(step: []const u8, name: []const u8) bool {
    var lines = std.mem.splitScalar(u8, step, '\n');
    while (lines.next()) |line| {
        var words = std.mem.tokenizeAny(u8, line, " \t\r");
        while (words.next()) |word| {
            if (word[0] == '#') break;
            const prefix = "./zig-out/bin/";
            if (std.mem.startsWith(u8, word, prefix) and std.mem.eql(u8, word[prefix.len..], name)) return true;
        }
    }
    return false;
}

fn checkGpuProgramsRun(
    allocator: std.mem.Allocator,
    io: std.Io,
    repo_root: []const u8,
    programs: []const []const u8,
    report: *root.Report,
) !void {
    if (programs.len == 0) return;
    const path = try std.fs.path.join(allocator, &.{ repo_root, CI_WORKFLOW });
    defer allocator.free(path);
    const text = switch (try walk.readFileLimited(allocator, io, path)) {
        .ok => |b| b,
        .too_large => return report.addFinding(allocator, CI_WORKFLOW, 1, 1, "ZC-BYTES", "workflow exceeds 16 MiB limit", ""),
        .read_err => |err| {
            const msg = try std.fmt.allocPrint(allocator, "cannot read the workflow that starts the GPU test programs: {s}", .{@errorName(err)});
            defer allocator.free(msg);
            return report.addFinding(allocator, CI_WORKFLOW, 1, 1, "ZC-READ", msg, "");
        },
    };
    defer allocator.free(text);

    const start = std.mem.indexOf(u8, text, GPU_CI_STEP) orelse
        return report.addFinding(allocator, CI_WORKFLOW, 1, 1, "GPU-RUN", "the step 'Run Metal GPU test binary with skip allow-list (Lane A)' is missing", "");
    const body = text[start + GPU_CI_STEP.len ..];
    const step = body[0 .. std.mem.indexOf(u8, body, "\n      - ") orelse body.len];
    const line: u32 = @intCast(std.mem.count(u8, text[0..start], "\n") + 1);
    for (programs) |name| {
        if (stepStartsProgram(step, name)) continue;
        const msg = try std.fmt.allocPrint(allocator, "GPU test program '{s}' is built, but this step does not start ./zig-out/bin/{s}", .{ name, name });
        defer allocator.free(msg);
        try report.addFinding(allocator, CI_WORKFLOW, line, 1, "GPU-RUN", msg, "");
    }
}

fn checkTestReachability(
    allocator: std.mem.Allocator,
    io: std.Io,
    manifest_label: []const u8,
    repo_root: []const u8,
    skip_root_dir: ?[]const u8,
    test_roots: []const TestRootEntry,
    unconfigured_paths: []const []const u8,
    unconfigured_filters: []const UnconfiguredFilterEntry,
    allow_list: []const TReachAllow,
    report: *root.Report,
) !void {
    if (test_roots.len == 0) {
        try report.addFinding(allocator, manifest_label, 1, 1, "ZC-SCOPE", "INCOMPLETE: resolved-graph manifest has REPO_ROOT but zero TEST_ROOT entries", "");
        return;
    }

    var arena_inst = std.heap.ArenaAllocator.init(allocator);
    defer arena_inst.deinit();
    const a = arena_inst.allocator();

    var walked = try walk.collectZigFiles(allocator, io, repo_root, .{ .extra_skip_root_dir = skip_root_dir }, report);
    defer {
        for (walked.items) |*wf| wf.deinit(allocator);
        walked.deinit(allocator);
    }

    var files: std.ArrayListUnmanaged(TestFileInfo) = .empty;
    var abs_to_idx: std.StringHashMapUnmanaged(usize) = .empty;
    for (walked.items) |wf| {
        const abs_path = try resolveImportTarget(a, io, repo_root, wf.rel_path);
        const info = (try extractTestFileInfo(a, io, wf.rel_path, abs_path, wf.bytes, allocator, report)) orelse continue;
        const idx = files.items.len;
        try files.append(a, info);
        try abs_to_idx.put(a, info.abs_path, idx);
    }

    for (test_roots) |tr| {
        const start_idx = abs_to_idx.get(tr.root_abs) orelse {
            const msg = try std.fmt.allocPrint(
                allocator,
                "TEST_ROOT '{s}' (gate '{s}', module '{s}') was not found under REPO_ROOT '{s}'",
                .{ tr.root_abs, tr.gate_step, tr.module_label, repo_root },
            );
            defer allocator.free(msg);
            try report.addFinding(allocator, manifest_label, tr.line_no, 1, "T-REACH", msg, "");
            continue;
        };

        var visited: std.AutoHashMapUnmanaged(usize, void) = .empty;
        var queue: std.ArrayListUnmanaged(usize) = .empty;
        try visited.put(a, start_idx, {});
        try queue.append(a, start_idx);

        var qi: usize = 0;
        while (qi < queue.items.len) : (qi += 1) {
            const cur_idx = queue.items[qi];
            const finfo = &files.items[cur_idx];
            if (tr.fixed_filters.len == 0) {
                finfo.covered_unfiltered = true;
            } else {
                for (tr.fixed_filters) |flt| {
                    try finfo.fixed_filters.append(a, flt);
                }
            }
            for (finfo.refs.items) |ref| {
                const next_abs: ?[]const u8 = switch (ref) {
                    .direct => |tgt| tgt,
                    .symbol_path => |sp| try resolveSymbolTarget(a, files.items, &abs_to_idx, finfo.abs_path, sp, 0),
                };
                if (next_abs) |na| {
                    const next_idx = abs_to_idx.get(na) orelse continue;
                    const gop = try visited.getOrPut(a, next_idx);
                    if (!gop.found_existing) {
                        try queue.append(a, next_idx);
                    }
                }
            }
        }
    }

    const allow_hits = try a.alloc(u32, allow_list.len);
    @memset(allow_hits, 0);

    for (files.items) |finfo| {
        if (finfo.tests.items.len == 0) continue;
        if (isUnconfiguredPath(finfo.rel_path, unconfigured_paths)) continue;
        if (finfo.covered_unfiltered) continue;

        if (finfo.fixed_filters.items.len > 0) {
            for (finfo.tests.items) |td| {
                if (testMatchesAnyFilter(td.name, finfo.fixed_filters.items)) continue;
                var uncfg_flt = false;
                if (td.name) |tname| {
                    for (unconfigured_filters) |uf| {
                        if (std.mem.eql(u8, finfo.rel_path, uf.rel_path) and
                            std.mem.indexOf(u8, tname, uf.filter) != null)
                        {
                            uncfg_flt = true;
                            break;
                        }
                    }
                }
                if (uncfg_flt) continue;
                var allowed = false;
                for (allow_list, 0..) |al, ai| {
                    if (!std.mem.eql(u8, finfo.rel_path, al.path)) continue;
                    if (allow_hits[ai] < al.count) {
                        allow_hits[ai] += 1;
                        allowed = true;
                        break;
                    }
                }
                if (allowed) continue;
                const msg = try std.fmt.allocPrint(
                    allocator,
                    "test '{s}' in '{s}' is not matched by any fixed filter reaching this file",
                    .{ td.name orelse "<unnamed>", finfo.rel_path },
                );
                defer allocator.free(msg);
                try report.addFinding(allocator, finfo.rel_path, td.line, td.col, "T-REACH", msg, "");
            }
            continue;
        }

        var allowed = false;
        for (allow_list, 0..) |al, ai| {
            if (!std.mem.eql(u8, finfo.rel_path, al.path)) continue;
            if (allow_hits[ai] < al.count) {
                allow_hits[ai] += 1;
                allowed = true;
                break;
            }
        }
        if (allowed) continue;

        const first_t = finfo.tests.items[0];
        const msg = try std.fmt.allocPrint(
            allocator,
            "test-bearing file '{s}' is not reached from any gate-wired TEST_ROOT in resolved build graph",
            .{finfo.rel_path},
        );
        defer allocator.free(msg);
        try report.addFinding(allocator, finfo.rel_path, first_t.line, first_t.col, "T-REACH", msg, "");
    }

    for (allow_list, 0..) |al, ai| {
        if (isUnconfiguredPath(al.path, unconfigured_paths)) continue;
        if (allow_hits[ai] < al.count) {
            const msg = try std.fmt.allocPrint(
                allocator,
                "stale T-REACH allow entry for '{s}': expected {d} unreached hit(s), observed {d}",
                .{ al.path, al.count, allow_hits[ai] },
            );
            defer allocator.free(msg);
            try report.addFinding(allocator, al.path, 1, 1, "ZC-STALE", msg, "");
        }
    }
}

pub fn checkManifestFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    manifest_path: []const u8,
) !root.Report {
    var report: root.Report = .{};
    errdefer report.deinit(allocator);

    const bytes = switch (try walk.readFileLimited(allocator, io, manifest_path)) {
        .ok => |b| b,
        .too_large => {
            try report.addFinding(allocator, manifest_path, 1, 1, "ZC-BYTES", "manifest exceeds 16 MiB limit", "");
            return report;
        },
        .read_err => |err| {
            const msg = try std.fmt.allocPrint(allocator, "cannot read resolved-graph manifest: {s}", .{@errorName(err)});
            defer allocator.free(msg);
            try report.addFinding(allocator, manifest_path, 1, 1, "ZC-READ", msg, "");
            return report;
        },
    };
    defer allocator.free(bytes);

    try checkManifestBytesInto(allocator, io, manifest_path, bytes, &DEFAULT_T_REACH_ALLOW, &report);
    return report;
}

pub fn checkManifestBytes(
    allocator: std.mem.Allocator,
    io: std.Io,
    manifest_label: []const u8,
    bytes: []const u8,
) !root.Report {
    return checkManifestBytesWithAllow(allocator, io, manifest_label, bytes, &DEFAULT_T_REACH_ALLOW);
}

pub fn checkManifestBytesWithAllow(
    allocator: std.mem.Allocator,
    io: std.Io,
    manifest_label: []const u8,
    bytes: []const u8,
    allow_list: []const TReachAllow,
) !root.Report {
    var report: root.Report = .{};
    errdefer report.deinit(allocator);
    try checkManifestBytesInto(allocator, io, manifest_label, bytes, allow_list, &report);
    return report;
}

fn checkManifestBytesInto(
    allocator: std.mem.Allocator,
    io: std.Io,
    manifest_label: []const u8,
    bytes: []const u8,
    allow_list: []const TReachAllow,
    report: *root.Report,
) !void {
    var core_roots: std.ArrayListUnmanaged([]const u8) = .empty;
    defer core_roots.deinit(allocator);
    var non_core_roots: std.ArrayListUnmanaged([]const u8) = .empty;
    defer non_core_roots.deinit(allocator);

    var parse_arena = std.heap.ArenaAllocator.init(allocator);
    defer parse_arena.deinit();
    const pa = parse_arena.allocator();

    var repo_root: ?[]const u8 = null;
    var skip_root_dir: ?[]const u8 = null;
    var test_roots: std.ArrayListUnmanaged(TestRootEntry) = .empty;
    var unconfigured_paths: std.ArrayListUnmanaged([]const u8) = .empty;
    var unconfigured_filters: std.ArrayListUnmanaged(UnconfiguredFilterEntry) = .empty;
    var gpu_programs: std.ArrayListUnmanaged([]const u8) = .empty;

    var line_no: u32 = 0;
    var it = std.mem.splitScalar(u8, bytes, '\n');
    while (it.next()) |raw_line| {
        line_no += 1;
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (line.len == 0) continue;
        const tab = std.mem.indexOfScalar(u8, line, '\t') orelse {
            try report.addFinding(allocator, manifest_label, line_no, 1, "ZC-PARSE", "malformed resolved-graph manifest line (missing tab)", "");
            continue;
        };
        const kind = line[0..tab];
        const rest = line[tab + 1 ..];
        if (rest.len == 0) {
            try report.addFinding(allocator, manifest_label, line_no, 1, "ZC-PARSE", "empty path in resolved-graph manifest", "");
            continue;
        }
        if (std.mem.eql(u8, kind, "CORE_ROOT")) {
            try core_roots.append(allocator, rest);
        } else if (std.mem.eql(u8, kind, "NON_CORE_ROOT")) {
            try non_core_roots.append(allocator, rest);
        } else if (std.mem.eql(u8, kind, "REPO_ROOT")) {
            if (repo_root != null) {
                try report.addFinding(allocator, manifest_label, line_no, 1, "ZC-PARSE", "duplicate REPO_ROOT in resolved-graph manifest", "");
                continue;
            }
            repo_root = rest;
        } else if (std.mem.eql(u8, kind, "SKIP_ROOT_DIR")) {
            skip_root_dir = rest;
        } else if (std.mem.eql(u8, kind, "GPU_PROGRAM")) {
            try gpu_programs.append(pa, rest);
        } else if (std.mem.eql(u8, kind, "TEST_UNCONFIGURED")) {
            try unconfigured_paths.append(pa, rest);
        } else if (std.mem.eql(u8, kind, "TEST_UNCONFIGURED_FILTER")) {
            const tab2 = std.mem.indexOfScalar(u8, rest, '\t') orelse {
                try report.addFinding(allocator, manifest_label, line_no, 1, "ZC-PARSE", "malformed TEST_UNCONFIGURED_FILTER row", "");
                continue;
            };
            const rel_p = rest[0..tab2];
            const flt = rest[tab2 + 1 ..];
            if (rel_p.len == 0 or flt.len == 0 or std.mem.indexOfScalar(u8, flt, '\t') != null) {
                try report.addFinding(allocator, manifest_label, line_no, 1, "ZC-PARSE", "malformed TEST_UNCONFIGURED_FILTER row", "");
                continue;
            }
            try unconfigured_filters.append(pa, .{ .rel_path = rel_p, .filter = flt });
        } else if (std.mem.eql(u8, kind, "TEST_ROOT")) {
            var fit = std.mem.splitScalar(u8, rest, '\t');
            const gate = fit.next() orelse "";
            const mod_label = fit.next() orelse "";
            const root_abs = fit.next() orelse "";
            const mode = fit.next() orelse "";
            if (gate.len == 0 or mod_label.len == 0 or root_abs.len == 0 or mode.len == 0) {
                try report.addFinding(allocator, manifest_label, line_no, 1, "ZC-PARSE", "malformed TEST_ROOT row", "");
                continue;
            }
            if (std.mem.eql(u8, mode, "unfiltered")) {
                if (fit.next() != null) {
                    try report.addFinding(allocator, manifest_label, line_no, 1, "ZC-PARSE", "unexpected filter fields on unfiltered TEST_ROOT", "");
                    continue;
                }
                try test_roots.append(pa, .{
                    .gate_step = gate,
                    .module_label = mod_label,
                    .root_abs = root_abs,
                    .fixed_filters = &.{},
                    .line_no = line_no,
                });
            } else if (std.mem.eql(u8, mode, "fixed")) {
                var flts: std.ArrayListUnmanaged([]const u8) = .empty;
                while (fit.next()) |flt| {
                    if (flt.len == 0) {
                        try report.addFinding(allocator, manifest_label, line_no, 1, "ZC-PARSE", "empty filter in fixed TEST_ROOT row", "");
                        continue;
                    }
                    try flts.append(pa, flt);
                }
                if (flts.items.len == 0) {
                    try report.addFinding(allocator, manifest_label, line_no, 1, "ZC-PARSE", "fixed TEST_ROOT row has zero filters", "");
                    continue;
                }
                try test_roots.append(pa, .{
                    .gate_step = gate,
                    .module_label = mod_label,
                    .root_abs = root_abs,
                    .fixed_filters = flts.items,
                    .line_no = line_no,
                });
            } else {
                try report.addFinding(allocator, manifest_label, line_no, 1, "ZC-PARSE", "unknown TEST_ROOT filter mode (expected 'unfiltered' or 'fixed')", "");
                continue;
            }
        } else {
            const msg = try std.fmt.allocPrint(allocator, "unknown manifest record kind '{s}'", .{kind});
            defer allocator.free(msg);
            try report.addFinding(allocator, manifest_label, line_no, 1, "ZC-PARSE", msg, "");
        }
    }

    if (core_roots.items.len == 0) {
        try report.addFinding(allocator, manifest_label, 1, 1, "ZC-SCOPE", "INCOMPLETE: resolved-graph manifest contains zero CORE_ROOT entries", "");
        return;
    }

    var edge_cache: std.StringHashMapUnmanaged(FileEdges) = .empty;
    defer {
        var cit = edge_cache.iterator();
        while (cit.next()) |entry| {
            allocator.free(entry.key_ptr.*);
            entry.value_ptr.deinit(allocator);
        }
        edge_cache.deinit(allocator);
    }

    // 1. Multi-seed BFS: expand `core_closure` from EVERY `CORE_ROOT` via non-test relative imports.
    var core_closure: std.StringHashMapUnmanaged(void) = .empty;
    defer core_closure.deinit(allocator);
    var queue: std.ArrayListUnmanaged([]const u8) = .empty;
    defer queue.deinit(allocator);

    for (core_roots.items) |cr| {
        const gop = try core_closure.getOrPut(allocator, cr);
        if (!gop.found_existing) {
            try queue.append(allocator, cr);
        }
    }

    var qi: usize = 0;
    while (qi < queue.items.len) : (qi += 1) {
        const cur = queue.items[qi];
        const edges = (try parseFileEdges(allocator, io, cur, &edge_cache, report)) orelse continue;
        report.files_checked += 1;
        for (edges.non_test.items) |imp| {
            const gop = try core_closure.getOrPut(allocator, imp);
            if (!gop.found_existing) {
                try queue.append(allocator, imp);
            }
        }
    }

    // 2. Check every `NON_CORE_ROOT`: neither the root itself nor any file reachable via
    //    relative `@import("...zig")` (including `test {}` blocks) may intersect `core_closure`.
    for (non_core_roots.items) |ncr| {
        if (core_closure.contains(ncr)) {
            const msg = try std.fmt.allocPrint(
                allocator,
                "module root '{s}' compiles a core-owned file directly outside quicksilverModules",
                .{ncr},
            );
            defer allocator.free(msg);
            try report.addFinding(allocator, ncr, 1, 1, "MG-1", msg, "");
            continue;
        }
        var visited: std.StringHashMapUnmanaged(void) = .empty;
        defer visited.deinit(allocator);
        var tq: std.ArrayListUnmanaged([]const u8) = .empty;
        defer tq.deinit(allocator);
        try visited.put(allocator, ncr, {});
        try tq.append(allocator, ncr);

        var hit_core: ?[]const u8 = null;
        var ti: usize = 0;
        while (ti < tq.items.len and hit_core == null) : (ti += 1) {
            const cur = tq.items[ti];
            const edges = (try parseFileEdges(allocator, io, cur, &edge_cache, report)) orelse continue;
            report.files_checked += 1;
            for (edges.all.items) |imp| {
                if (core_closure.contains(imp)) {
                    hit_core = imp;
                    break;
                }
                const gop = try visited.getOrPut(allocator, imp);
                if (!gop.found_existing) {
                    try tq.append(allocator, imp);
                }
            }
        }
        if (hit_core) |core_file| {
            const msg = try std.fmt.allocPrint(
                allocator,
                "module root '{s}' bypasses MG-1 owner via relative @import of core file '{s}'",
                .{ ncr, core_file },
            );
            defer allocator.free(msg);
            try report.addFinding(allocator, ncr, 1, 1, "MG-1", msg, "");
        }
    }

    // 3. Resolved-graph T-REACH check (enabled when `REPO_ROOT` is present).
    if (repo_root) |rr| {
        try checkTestReachability(
            allocator,
            io,
            manifest_label,
            rr,
            skip_root_dir,
            test_roots.items,
            unconfigured_paths.items,
            unconfigured_filters.items,
            allow_list,
            report,
        );
        try checkGpuProgramsRun(allocator, io, rr, gpu_programs.items, report);
    }
}

test "GPU-RUN: a GPU test program that is built and not started is red" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const repo_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(repo_real);
    const programs = [_][]const u8{ "gpu-test", "pool-test", "rows" };

    // No workflow, then no GPU step in it: red.
    try tmp.dir.createDirPath(io, ".github/workflows");
    for ([_]?[]const u8{ null, "      - name: Another step\n        run: ./zig-out/bin/gpu-test\n" }, [_][]const u8{ "ZC-READ", "GPU-RUN" }) |yml, row_id| {
        if (yml) |data| try tmp.dir.writeFile(io, .{ .sub_path = CI_WORKFLOW, .data = data });
        var rep: root.Report = .{};
        defer rep.deinit(a);
        try checkGpuProgramsRun(a, io, repo_real, &programs, &rep);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings(row_id, rep.findings.items[0].row_id);
    }

    // `pool-test` is only the start of another name, in a comment, and in the next step.
    try tmp.dir.writeFile(io, .{
        .sub_path = CI_WORKFLOW,
        .data = "jobs:\n" ++ GPU_CI_STEP ++
            \\        run: |
            \\          run.py --binary ./zig-out/bin/gpu-test --no-skips || failed=1
            \\          run.py --binary ./zig-out/bin/pool-test-dbg # ./zig-out/bin/pool-test
            \\          # ./zig-out/bin/pool-test
            \\          ./zig-out/bin/rows || failed=1
            \\
            \\      - name: The next step
            \\        run: ./zig-out/bin/pool-test
            \\
        ,
    });
    var rep: root.Report = .{};
    defer rep.deinit(a);
    try checkGpuProgramsRun(a, io, repo_real, &programs, &rep);
    try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
    try std.testing.expectEqualStrings("GPU-RUN", rep.findings.items[0].row_id);
    try std.testing.expectEqual(@as(u32, 2), rep.findings.items[0].line);
    try std.testing.expect(std.mem.indexOf(u8, rep.findings.items[0].message, "'pool-test'") != null);
}

test "T-REACH resolved graph: reachability, non-test import refusal, fixed filters, unnamed tests, allowlist, and fail-closed (#1196)" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.createDirPath(io, "src");
    try tmp.dir.createDirPath(io, "pkg/src");
    try tmp.dir.writeFile(io, .{
        .sub_path = "src/root.zig",
        .data =
        \\const sub = @import("sub.zig");
        \\const only_runtime = @import("only_runtime.zig");
        \\const pkg = @import("pkg_mod");
        \\pub const ns = struct {
        \\    pub const deep = @import("deep.zig");
        \\};
        \\pub const re = ns.deep;
        \\pub fn useRuntime() usize { return only_runtime.val(); }
        \\test "root" {
        \\    _ = sub;
        \\    _ = pkg;
        \\    std.testing.refAllDecls(re);
        \\}
        \\const std = @import("std");
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "src/sub.zig", .data = "test \"sub\" {}\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "src/deep.zig", .data = "test \"deep\" {}\n" });
    try tmp.dir.writeFile(io, .{
        .sub_path = "src/only_runtime.zig",
        .data =
        \\pub fn val() usize { return 7; }
        \\test "never reached" {}
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/src/lib.zig", .data = "test \"pkg\" {}\n" });
    try tmp.dir.writeFile(io, .{
        .sub_path = "src/filtered.zig",
        .data =
        \\test "L1: alpha" {}
        \\test {}
        \\test "L2: beta" {}
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "src/unconfigured.zig", .data = "test \"opt\" {}\n" });

    const repo_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(repo_real);
    const root_abs = try std.fs.path.join(a, &.{ repo_real, "src/root.zig" });
    defer a.free(root_abs);
    const pkg_abs = try std.fs.path.join(a, &.{ repo_real, "pkg/src/lib.zig" });
    defer a.free(pkg_abs);
    const filtered_abs = try std.fs.path.join(a, &.{ repo_real, "src/filtered.zig" });
    defer a.free(filtered_abs);

    // 1. Red: `only_runtime.zig` (imported only in non-test fn), `pkg/src/lib.zig` (referenced only
    //    via named `@import("pkg_mod")`, which Zig never executes tests in), and uncovered `L2: beta`
    //    in `filtered.zig` all fail `T-REACH`; while `sub.zig`, `deep.zig` (nested + reexport +
    //    refAllDecls), unnamed `test {}` in `filtered.zig`, and `unconfigured.zig` all pass.
    {
        const m = try std.fmt.allocPrint(
            a,
            "CORE_ROOT\t{s}\nREPO_ROOT\t{s}\nTEST_ROOT\ttest\t.:root\t{s}\tunfiltered\nTEST_ROOT\ttest\t.:flt\t{s}\tfixed\tL1: alpha\nTEST_UNCONFIGURED\tsrc/unconfigured.zig\n",
            .{ root_abs, repo_real, root_abs, filtered_abs },
        );
        defer a.free(m);
        var rep = try checkManifestBytesWithAllow(a, io, "red.tsv", m, &.{});
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 3), rep.findings.items.len);
        var saw_runtime = false;
        var saw_pkg = false;
        var saw_beta = false;
        for (rep.findings.items) |f| {
            try std.testing.expectEqualStrings("T-REACH", f.row_id);
            if (std.mem.eql(u8, f.path, "src/only_runtime.zig")) saw_runtime = true;
            if (std.mem.eql(u8, f.path, "pkg/src/lib.zig")) saw_pkg = true;
            if (std.mem.eql(u8, f.path, "src/filtered.zig") and f.line == 3) saw_beta = true;
        }
        try std.testing.expect(saw_runtime);
        try std.testing.expect(saw_pkg);
        try std.testing.expect(saw_beta);
    }

    // 2. Green: registering `pkg/src/lib.zig` as its own TEST_ROOT + adding L2 filter (or
    //    TEST_UNCONFIGURED_FILTER) + allowlisting `only_runtime.zig` with count=1 -> 0 findings.
    //    Unnamed `test {}` on line 2 of `filtered.zig` passes with only named filters!
    const m_green = try std.fmt.allocPrint(
        a,
        "CORE_ROOT\t{s}\nREPO_ROOT\t{s}\nTEST_ROOT\ttest\t.:root\t{s}\tunfiltered\nTEST_ROOT\ttest\tpkg:lib\t{s}\tunfiltered\nTEST_ROOT\ttest\t.:flt1\t{s}\tfixed\tL1: alpha\nTEST_ROOT\ttest\t.:flt2\t{s}\tfixed\tL2: beta\nTEST_UNCONFIGURED\tsrc/unconfigured.zig\n",
        .{ root_abs, repo_real, root_abs, pkg_abs, filtered_abs, filtered_abs },
    );
    defer a.free(m_green);
    {
        const allow_one = [_]TReachAllow{.{ .path = "src/only_runtime.zig", .count = 1, .reason = "unit", .remover = "unit" }};
        var rep = try checkManifestBytesWithAllow(a, io, "green.tsv", m_green, &allow_one);
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }
    // 2b. TEST_UNCONFIGURED_FILTER skips only the named inactive filter case.
    {
        const m_uf = try std.fmt.allocPrint(
            a,
            "CORE_ROOT\t{s}\nREPO_ROOT\t{s}\nTEST_ROOT\ttest\t.:root\t{s}\tunfiltered\nTEST_ROOT\ttest\tpkg:lib\t{s}\tunfiltered\nTEST_ROOT\ttest\t.:flt1\t{s}\tfixed\tL1: alpha\nTEST_UNCONFIGURED\tsrc/unconfigured.zig\nTEST_UNCONFIGURED_FILTER\tsrc/filtered.zig\tL2: beta\n",
            .{ root_abs, repo_real, root_abs, pkg_abs, filtered_abs },
        );
        defer a.free(m_uf);
        const allow_one = [_]TReachAllow{.{ .path = "src/only_runtime.zig", .count = 1, .reason = "unit", .remover = "unit" }};
        var rep = try checkManifestBytesWithAllow(a, io, "uf.tsv", m_uf, &allow_one);
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }

    // 3. Allowlist count=0 rejects; count=2 triggers ZC-STALE.
    {
        const allow_zero = [_]TReachAllow{.{ .path = "src/only_runtime.zig", .count = 0, .reason = "unit", .remover = "unit" }};
        var rep0 = try checkManifestBytesWithAllow(a, io, "a0.tsv", m_green, &allow_zero);
        defer rep0.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), rep0.findings.items.len);
        try std.testing.expectEqualStrings("T-REACH", rep0.findings.items[0].row_id);

        const allow_two = [_]TReachAllow{.{ .path = "src/only_runtime.zig", .count = 2, .reason = "unit", .remover = "unit" }};
        var rep2 = try checkManifestBytesWithAllow(a, io, "a2.tsv", m_green, &allow_two);
        defer rep2.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), rep2.findings.items.len);
        try std.testing.expectEqualStrings("ZC-STALE", rep2.findings.items[0].row_id);
    }

    // 4. Fail-closed: REPO_ROOT with 0 TEST_ROOT -> ZC-SCOPE; fixed with 0 filters -> ZC-PARSE; missing TEST_ROOT -> T-REACH.
    {
        const m_no_tr = try std.fmt.allocPrint(a, "CORE_ROOT\t{s}\nREPO_ROOT\t{s}\n", .{ root_abs, repo_real });
        defer a.free(m_no_tr);
        var r1 = try checkManifestBytesWithAllow(a, io, "notr.tsv", m_no_tr, &.{});
        defer r1.deinit(a);
        try std.testing.expect(r1.findings.items.len > 0);
        try std.testing.expectEqualStrings("ZC-SCOPE", r1.findings.items[0].row_id);

        const m_bad_flt = try std.fmt.allocPrint(a, "CORE_ROOT\t{s}\nREPO_ROOT\t{s}\nTEST_ROOT\ttest\t.:r\t{s}\tfixed\n", .{ root_abs, repo_real, root_abs });
        defer a.free(m_bad_flt);
        var r2 = try checkManifestBytesWithAllow(a, io, "badflt.tsv", m_bad_flt, &.{});
        defer r2.deinit(a);
        try std.testing.expect(r2.findings.items.len > 0);
        try std.testing.expectEqualStrings("ZC-PARSE", r2.findings.items[0].row_id);
    }
}

test "error-path: checkManifestFile, checkManifestBytes, checkManifestBytesWithAllow, ImportWalker.enter, ImportWalker.exit, TestDeclCollector.enter" {
    const qsgate = @import("qsgate");
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "src");
    try tmp.dir.writeFile(io, .{
        .sub_path = "src/root.zig",
        .data =
        \\const std = @import("std");
        \\const sub = @import("sub.zig");
        \\pub const ns = struct { pub const leaf = @import("leaf.zig"); };
        \\pub const alias = ns.leaf;
        \\test "ep" {
        \\    _ = sub;
        \\    std.testing.refAllDecls(alias);
        \\}
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "src/sub.zig", .data = "test \"sub\" {}\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "src/leaf.zig", .data = "test \"leaf\" {}\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "src/other.zig", .data = "pub const x = 1;\n" });

    const repo_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(repo_real);
    const root_abs = try std.fs.path.join(a, &.{ repo_real, "src/root.zig" });
    defer a.free(root_abs);
    const other_abs = try std.fs.path.join(a, &.{ repo_real, "src/other.zig" });
    defer a.free(other_abs);
    const manifest = try std.fmt.allocPrint(
        a,
        "CORE_ROOT\t{s}\nNON_CORE_ROOT\t{s}\nREPO_ROOT\t{s}\nTEST_ROOT\ttest\t.:root\t{s}\tunfiltered\n",
        .{ root_abs, other_abs, repo_real, root_abs },
    );
    defer a.free(manifest);
    try tmp.dir.writeFile(io, .{ .sub_path = "manifest.tsv", .data = manifest });
    const manifest_abs = try std.fs.path.join(a, &.{ repo_real, "manifest.tsv" });
    defer a.free(manifest_abs);

    const sample_src: [:0]const u8 = "const x = @import(\"sub.zig\");\ntest \"ep\" {}\n";
    var sample_tree = try Ast.parse(a, sample_src, .{ .mode = .zig });
    defer sample_tree.deinit(a);

    const runs = try qsgate.run(struct {
        fn runCheck(alloc: std.mem.Allocator, io_arg: std.Io, mf_path: []const u8, mf_bytes: []const u8, tree: *const Ast, dir: []const u8) !void {
            var r1 = try checkManifestFile(alloc, io_arg, mf_path);
            defer r1.deinit(alloc);
            var r2 = try checkManifestBytes(alloc, io_arg, "ep.tsv", mf_bytes);
            defer r2.deinit(alloc);
            var r3 = try checkManifestBytesWithAllow(alloc, io_arg, "ep2.tsv", mf_bytes, &.{});
            defer r3.deinit(alloc);

            var edges: FileEdges = .{};
            defer edges.deinit(alloc);
            var iw: ImportWalker = .{ .allocator = alloc, .io = io_arg, .tree = tree, .file_dir = dir, .edges = &edges };
            defer iw.deinit();
            _ = try ImportWalker.enter(&iw, .root);
            try ImportWalker.exit(&iw, .root);

            var tests: std.ArrayListUnmanaged(TestDeclInfo) = .empty;
            defer tests.deinit(alloc);
            var tc: TestDeclCollector = .{ .a = alloc, .tree = tree, .tests = &tests };
            _ = try TestDeclCollector.enter(&tc, .root);
        }
    }.runCheck, .{ io, manifest_abs, manifest, &sample_tree, repo_real });
    try std.testing.expect(runs >= 10);
}
