// SPDX-License-Identifier: Apache-2.0
//! `ZC-ZON-PATHS`: Verifies every `build.zig.zon` `.paths` manifest across the repository.
//!
//! Fails closed when:
//! - `packages/` exists without a root `build.zig.zon` (unless reading `build.zig.zon` already failed).
//! - Any `build.zig.zon` has invalid UTF-8 / NUL bytes (`ZC-BYTES`) or fails ZON parsing (`ZC-PARSE`).
//! - Any `build.zig.zon` is not a struct literal, lacks `.paths`, or has non-string, duplicate,
//!   non-canonical, or non-existent `.paths` entries.
//! - Root `build.zig.zon` `.paths` disagrees with direct subfolders under `packages/` in either
//!   direction (or uses bare `"packages"`, `"./packages/..."`, `"packages/a/b"`, etc.).
//! - Any legal/third-party notice file (`LICENSE*`, `THIRD-PARTY*`, `THIRD_PARTY*`, `NOTICE*`,
//!   `COPYING*`) directly in a package directory is missing from that package's `.paths`.
//! - Any in-package `.dependencies.*.path` in a `build.zig.zon` is missing from its `.paths`.
//! - Any walked file or directory inside a package that is referenced by a listed `.zig` file
//!   (via `@import`, `@embedFile`, `b.path`, or `addFile*`) is missing from that package's `.paths`.

const std = @import("std");
const Ast = std.zig.Ast;
const zc_ast = @import("ast.zig");
const root = @import("root.zig");
const walk = @import("walk.zig");

pub const ZON_PATH = "build.zig.zon";
pub const ROW_ID = "ZC-ZON-PATHS";
const PACKAGES_PREFIX = "packages/";

const LineCol = struct {
    line: u32,
    col: u32,
};

fn lessThanSlice(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

fn tokenLineCol(tree: *const Ast, tok: Ast.TokenIndex) LineCol {
    const loc = tree.tokenLocation(0, tok);
    return .{
        .line = @intCast(loc.line + 1),
        .col = @intCast(loc.column + 1),
    };
}

fn dirName(rel_path: []const u8) []const u8 {
    return std.fs.path.dirname(rel_path) orelse "";
}

fn baseName(rel_path: []const u8) []const u8 {
    return std.fs.path.basename(rel_path);
}

fn isLegalNoticeFilename(name: []const u8) bool {
    if (walk.isZigFilename(name)) return false;
    const prefixes = [_][]const u8{
        "license",
        "third-party",
        "third_party",
        "notice",
        "copying",
    };
    for (prefixes) |pre| {
        if (name.len >= pre.len and std.ascii.eqlIgnoreCase(name[0..pre.len], pre)) {
            if (name.len == pre.len) return true;
            const next = name[pre.len];
            if (next == '.' or next == '-' or next == '_' or next == 's' or next == 'S') return true;
        }
    }
    return false;
}

fn hasDotDotSegment(path: []const u8) bool {
    var it = std.mem.splitScalar(u8, path, '/');
    while (it.next()) |seg| {
        if (std.mem.eql(u8, seg, "..")) return true;
    }
    return false;
}

fn isNonCanonicalEntry(entry: []const u8) bool {
    if (entry.len == 0) return false; // Zig whole-package sentinel `""`
    if (entry[0] == '/' or entry[entry.len - 1] == '/') return true;
    if (std.mem.indexOfScalar(u8, entry, '\\') != null) return true;
    if (std.mem.eql(u8, entry, ".") or std.mem.startsWith(u8, entry, "./")) return true;
    if (std.mem.indexOf(u8, entry, "//") != null) return true;
    if (std.mem.indexOf(u8, entry, "/./") != null or std.mem.endsWith(u8, entry, "/.")) return true;
    if (hasDotDotSegment(entry)) return true;
    return false;
}

fn isCoveredByPaths(entries: []const []const u8, rel_in_pkg: []const u8) bool {
    for (entries) |p| {
        if (p.len == 0) return true;
        if (std.mem.eql(u8, rel_in_pkg, p)) return true;
        if (rel_in_pkg.len > p.len and std.mem.startsWith(u8, rel_in_pkg, p) and rel_in_pkg[p.len] == '/') {
            return true;
        }
    }
    return false;
}

fn isPathInsidePkg(pkg_dir: []const u8, repo_rel: []const u8) ?[]const u8 {
    if (pkg_dir.len == 0) return repo_rel;
    if (repo_rel.len > pkg_dir.len and std.mem.startsWith(u8, repo_rel, pkg_dir) and repo_rel[pkg_dir.len] == '/') {
        return repo_rel[pkg_dir.len + 1 ..];
    }
    return null;
}

/// Resolves POSIX-relative `raw_rel` against repo-relative `base_dir` (`""` for repo root).
/// Returns `null` if `raw_rel` is empty, absolute, contains backslashes, or escapes repo root.
fn normalizeRelPath(
    allocator: std.mem.Allocator,
    base_dir: []const u8,
    raw_rel: []const u8,
) !?[]u8 {
    if (raw_rel.len == 0 or raw_rel[0] == '/' or std.mem.indexOfScalar(u8, raw_rel, '\\') != null) {
        return null;
    }

    var parts: std.ArrayListUnmanaged([]const u8) = .empty;
    defer parts.deinit(allocator);

    if (base_dir.len > 0) {
        var bit = std.mem.splitScalar(u8, base_dir, '/');
        while (bit.next()) |seg| {
            if (seg.len == 0) continue;
            try parts.append(allocator, seg);
        }
    }

    var rit = std.mem.splitScalar(u8, raw_rel, '/');
    while (rit.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".")) continue;
        if (std.mem.eql(u8, seg, "..")) {
            if (parts.items.len == 0) return null;
            _ = parts.pop();
        } else {
            try parts.append(allocator, seg);
        }
    }

    if (parts.items.len == 0) {
        return try allocator.dupe(u8, "");
    }

    var total_len: usize = parts.items.len - 1;
    for (parts.items) |seg| total_len += seg.len;
    const out = try allocator.alloc(u8, total_len);
    var pos: usize = 0;
    for (parts.items, 0..) |seg, i| {
        if (i > 0) {
            out[pos] = '/';
            pos += 1;
        }
        @memcpy(out[pos .. pos + seg.len], seg);
        pos += seg.len;
    }
    return out;
}

const DepPathRef = struct {
    raw: []u8,
    lc: LineCol,
};

const ParsedZon = struct {
    zon_rel: []const u8,
    pkg_dir: []const u8,
    paths_lc: LineCol = .{ .line = 1, .col = 1 },
    paths: std.ArrayListUnmanaged([]u8) = .empty,
    dep_paths: std.ArrayListUnmanaged(DepPathRef) = .empty,
    valid: bool = false,

    fn deinit(self: *ParsedZon, allocator: std.mem.Allocator) void {
        for (self.paths.items) |p| allocator.free(p);
        self.paths.deinit(allocator);
        for (self.dep_paths.items) |d| allocator.free(d.raw);
        self.dep_paths.deinit(allocator);
    }
};

fn parseZonFile(
    allocator: std.mem.Allocator,
    zon_rel: []const u8,
    zon_bytes: []const u8,
    is_root: bool,
    disk_pkg_dirs: ?*const std.StringHashMapUnmanaged(void),
    disk_pkg_files: ?*const std.StringHashMapUnmanaged(void),
    all_files_set: ?*const std.StringHashMapUnmanaged(void),
    all_dirs_set: ?*const std.StringHashMapUnmanaged(void),
    report: *root.Report,
) !ParsedZon {
    var out: ParsedZon = .{
        .zon_rel = zon_rel,
        .pkg_dir = dirName(zon_rel),
    };
    errdefer out.deinit(allocator);

    if (!std.unicode.utf8ValidateSlice(zon_bytes)) {
        try report.addFinding(allocator, zon_rel, 1, 1, "ZC-BYTES", "non-UTF-8 bytes in build.zig.zon", "");
        return out;
    }
    if (std.mem.indexOfScalar(u8, zon_bytes, 0) != null) {
        try report.addFinding(allocator, zon_rel, 1, 1, "ZC-BYTES", "NUL byte in build.zig.zon", "");
        return out;
    }

    const text_z = try allocator.dupeSentinel(u8, zon_bytes, 0);
    defer allocator.free(text_z);

    var ast = try Ast.parse(allocator, text_z, .{ .mode = .zon });
    defer ast.deinit(allocator);

    if (ast.errors.len > 0) {
        const lc = tokenLineCol(&ast, ast.errors[0].token);
        try report.addFinding(allocator, zon_rel, lc.line, lc.col, "ZC-PARSE", "failed to parse build.zig.zon", "");
        return out;
    }

    var zoir = try std.zig.ZonGen.generate(allocator, ast, .{ .parse_str_lits = true });
    defer zoir.deinit(allocator);
    if (zoir.hasCompileErrors()) {
        try report.addFinding(allocator, zon_rel, 1, 1, "ZC-PARSE", "invalid ZON expression in build.zig.zon", "");
        return out;
    }

    const root_node = ast.nodeData(.root).node;
    var root_sbuf: [2]Ast.Node.Index = undefined;
    const root_si = ast.fullStructInit(&root_sbuf, root_node) orelse {
        try report.addFinding(allocator, zon_rel, 1, 1, ROW_ID, "build.zig.zon must be a struct literal", "");
        return out;
    };

    var paths_val_node: ?Ast.Node.Index = null;
    var paths_tok: Ast.TokenIndex = 0;
    var deps_val_node: ?Ast.Node.Index = null;
    for (root_si.ast.fields) |val_node| {
        const val_first = ast.firstToken(val_node);
        if (val_first < 2) continue;
        if (ast.tokenTag(val_first - 1) != .equal) continue;
        const field_tok = val_first - 2;
        if (ast.tokenTag(field_tok) != .identifier) continue;
        const field_name = try zc_ast.decodeIdent(allocator, ast.tokenSlice(field_tok));
        defer allocator.free(field_name);
        if (std.mem.eql(u8, field_name, "paths")) {
            paths_val_node = val_node;
            paths_tok = field_tok;
        } else if (std.mem.eql(u8, field_name, "dependencies")) {
            deps_val_node = val_node;
        }
    }

    const pnode = paths_val_node orelse {
        try report.addFinding(allocator, zon_rel, 1, 1, ROW_ID, "build.zig.zon is missing .paths field", "");
        return out;
    };
    out.paths_lc = tokenLineCol(&ast, paths_tok);

    var abuf: [2]Ast.Node.Index = undefined;
    var empty_sbuf: [2]Ast.Node.Index = undefined;
    const elements: []const Ast.Node.Index = if (ast.fullArrayInit(&abuf, pnode)) |ai|
        ai.ast.elements
    else if (ast.fullStructInit(&empty_sbuf, pnode)) |empty_si| blk: {
        if (empty_si.ast.fields.len == 0) break :blk &.{};
        try report.addFinding(allocator, zon_rel, out.paths_lc.line, out.paths_lc.col, ROW_ID, ".paths in build.zig.zon must be a tuple of string literals", "");
        return out;
    } else {
        try report.addFinding(allocator, zon_rel, out.paths_lc.line, out.paths_lc.col, ROW_ID, ".paths in build.zig.zon must be a tuple of string literals", "");
        return out;
    };

    var seen_entries: std.StringHashMapUnmanaged(void) = .empty;
    defer seen_entries.deinit(allocator);

    for (elements) |elem| {
        const elem_lc = tokenLineCol(&ast, ast.firstToken(elem));
        const decoded = (try zc_ast.decodeStringNode(allocator, &ast, elem)) orelse {
            try report.addFinding(allocator, zon_rel, elem_lc.line, elem_lc.col, ROW_ID, ".paths entry in build.zig.zon must be a string literal", "");
            continue;
        };
        defer allocator.free(decoded);

        if (is_root) {
            if (std.mem.eql(u8, decoded, "packages")) {
                try report.addFinding(
                    allocator,
                    zon_rel,
                    elem_lc.line,
                    elem_lc.col,
                    ROW_ID,
                    "list each folder under packages/ explicitly in .paths instead of bare 'packages'",
                    "",
                );
                continue;
            }
            if (std.mem.eql(u8, decoded, "./packages") or std.mem.startsWith(u8, decoded, "./packages/")) {
                const msg = try std.fmt.allocPrint(allocator, "non-canonical packages/ entry '{s}' in .paths (expected 'packages/<folder>')", .{decoded});
                defer allocator.free(msg);
                try report.addFinding(allocator, zon_rel, elem_lc.line, elem_lc.col, ROW_ID, msg, "");
                continue;
            }
            if (std.mem.startsWith(u8, decoded, PACKAGES_PREFIX)) {
                const rest = decoded[PACKAGES_PREFIX.len..];
                if (rest.len == 0 or
                    std.mem.indexOfScalar(u8, rest, '/') != null or
                    std.mem.eql(u8, rest, ".") or
                    std.mem.eql(u8, rest, ".."))
                {
                    const msg = try std.fmt.allocPrint(allocator, "invalid packages/ entry '{s}' in .paths (expected 'packages/<folder>')", .{decoded});
                    defer allocator.free(msg);
                    try report.addFinding(allocator, zon_rel, elem_lc.line, elem_lc.col, ROW_ID, msg, "");
                    continue;
                }
            }
        }

        if (isNonCanonicalEntry(decoded)) {
            const msg = try std.fmt.allocPrint(allocator, "non-canonical .paths entry '{s}' in {s}", .{ decoded, zon_rel });
            defer allocator.free(msg);
            try report.addFinding(allocator, zon_rel, elem_lc.line, elem_lc.col, ROW_ID, msg, "");
            continue;
        }

        if (seen_entries.contains(decoded)) {
            const msg = try std.fmt.allocPrint(allocator, "duplicate .paths entry '{s}' in {s}", .{ decoded, zon_rel });
            defer allocator.free(msg);
            try report.addFinding(allocator, zon_rel, elem_lc.line, elem_lc.col, ROW_ID, msg, "");
            continue;
        }

        const owned = blk: {
            const dup = try allocator.dupe(u8, decoded);
            errdefer allocator.free(dup);
            try out.paths.append(allocator, dup);
            break :blk dup;
        };
        try seen_entries.put(allocator, owned, {});

        if (is_root and std.mem.startsWith(u8, owned, PACKAGES_PREFIX)) {
            if (disk_pkg_dirs) |dd| {
                const rest = owned[PACKAGES_PREFIX.len..];
                const has_file = if (disk_pkg_files) |df| df.contains(rest) else false;
                if (!dd.contains(rest) and !has_file) {
                    const msg = try std.fmt.allocPrint(allocator, ".paths entry 'packages/{s}' has no matching folder under packages/", .{rest});
                    defer allocator.free(msg);
                    try report.addFinding(allocator, zon_rel, elem_lc.line, elem_lc.col, ROW_ID, msg, "");
                }
            }
        } else if (owned.len > 0) {
            if (all_files_set != null and all_dirs_set != null) {
                const full = if (out.pkg_dir.len == 0)
                    try allocator.dupe(u8, owned)
                else
                    try std.fmt.allocPrint(allocator, "{s}/{s}", .{ out.pkg_dir, owned });
                defer allocator.free(full);
                if (!all_files_set.?.contains(full) and !all_dirs_set.?.contains(full)) {
                    const msg = try std.fmt.allocPrint(allocator, ".paths entry '{s}' in {s} does not exist on disk", .{ owned, zon_rel });
                    defer allocator.free(msg);
                    try report.addFinding(allocator, zon_rel, elem_lc.line, elem_lc.col, ROW_ID, msg, "");
                }
            }
        }
    }

    if (deps_val_node) |dnode| {
        var deps_sbuf: [2]Ast.Node.Index = undefined;
        if (ast.fullStructInit(&deps_sbuf, dnode)) |deps_si| {
            for (deps_si.ast.fields) |dep_val| {
                var entry_sbuf: [2]Ast.Node.Index = undefined;
                const dep_si = ast.fullStructInit(&entry_sbuf, dep_val) orelse continue;
                for (dep_si.ast.fields) |fval| {
                    const ffirst = ast.firstToken(fval);
                    if (ffirst < 2 or ast.tokenTag(ffirst - 1) != .equal) continue;
                    const ftok = ffirst - 2;
                    if (ast.tokenTag(ftok) != .identifier) continue;
                    const fname = try zc_ast.decodeIdent(allocator, ast.tokenSlice(ftok));
                    defer allocator.free(fname);
                    if (!std.mem.eql(u8, fname, "path")) continue;
                    const dep_path_str = (try zc_ast.decodeStringNode(allocator, &ast, fval)) orelse continue;
                    errdefer allocator.free(dep_path_str);
                    try out.dep_paths.append(allocator, .{
                        .raw = dep_path_str,
                        .lc = tokenLineCol(&ast, ast.firstToken(fval)),
                    });
                }
            }
        }
    }

    out.valid = true;
    return out;
}

fn unwrapCallResultExpr(tree: *const Ast, node: Ast.Node.Index) Ast.Node.Index {
    var cur = node;
    while (true) {
        switch (tree.nodeTag(cur)) {
            .grouped_expression => cur = tree.nodeData(cur).node_and_token[0],
            .@"try", .@"comptime", .@"nosuspend" => cur = tree.nodeData(cur).node,
            .unwrap_optional => cur = tree.nodeData(cur).node_and_token[0],
            .@"orelse", .@"catch" => cur = tree.nodeData(cur).node_and_node[0],
            else => return cur,
        }
    }
}

fn isDependencyCall(tree: *const Ast, expr: Ast.Node.Index) bool {
    const inner = unwrapCallResultExpr(tree, expr);
    switch (tree.nodeTag(inner)) {
        .call_one, .call_one_comma, .call, .call_comma => {
            var cbuf: [1]Ast.Node.Index = undefined;
            const call = tree.fullCall(&cbuf, inner) orelse return false;
            const fn_expr = zc_ast.unwrapParens(tree, call.ast.fn_expr);
            if (tree.nodeTag(fn_expr) != .field_access) return false;
            const field_tok = tree.nodeData(fn_expr).node_and_token[1];
            const method = tree.tokenSlice(field_tok);
            return std.mem.eql(u8, method, "dependency") or std.mem.eql(u8, method, "lazyDependency");
        },
        else => return false,
    }
}

fn isBuildParamType(tree: *const Ast, type_node: Ast.Node.Index) bool {
    var cur = zc_ast.unwrapParens(tree, type_node);
    while (true) {
        switch (tree.nodeTag(cur)) {
            .ptr_type_aligned, .ptr_type_sentinel, .ptr_type, .ptr_type_bit_range => {
                const pt = tree.fullPtrType(cur) orelse return false;
                cur = zc_ast.unwrapParens(tree, pt.ast.child_type);
            },
            .optional_type => {
                cur = zc_ast.unwrapParens(tree, tree.nodeData(cur).node);
            },
            else => break,
        }
    }
    return switch (tree.nodeTag(cur)) {
        .identifier => std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(cur)), "Build"),
        .field_access => std.mem.eql(u8, tree.tokenSlice(tree.nodeData(cur).node_and_token[1]), "Build"),
        else => false,
    };
}

fn findOwnerPkgDir(pkg_dirs: []const []const u8, file_rel: []const u8) []const u8 {
    var best: []const u8 = "";
    for (pkg_dirs) |pd| {
        if (pd.len == 0) continue;
        if (isPathInsidePkg(pd, file_rel) != null and pd.len > best.len) {
            best = pd;
        }
    }
    return best;
}

/// Extracts normalized repo-relative target paths referenced by a single `.zig` file via:
/// - `@import("...")` and `@embedFile("...")` (resolved strictly relative to `dirname(file_rel)`),
/// - `<b_recv>.path("...")` and `<recv>.addFile*("...")` in `build.zig` or functions taking
///   `*std.Build` (resolved strictly relative to `owner_pkg_dir`, skipping dependency receivers).
fn extractZigFileRefs(
    allocator: std.mem.Allocator,
    file_rel: []const u8,
    bytes: []const u8,
    owner_pkg_dir: []const u8,
    out: *std.ArrayListUnmanaged([]u8),
) !void {
    if (!std.unicode.utf8ValidateSlice(bytes)) return;
    if (std.mem.indexOfScalar(u8, bytes, 0) != null) return;

    const text_z = try allocator.dupeSentinel(u8, bytes, 0);
    defer allocator.free(text_z);

    var ast = try Ast.parse(allocator, text_z, .{ .mode = .zig });
    defer ast.deinit(allocator);
    if (ast.errors.len > 0) return;

    const file_dir = dirName(file_rel);
    const is_build_zig = std.mem.eql(u8, baseName(file_rel), "build.zig");

    var dep_vars: std.StringHashMapUnmanaged(void) = .empty;
    defer dep_vars.deinit(allocator);

    var build_params: std.StringHashMapUnmanaged(void) = .empty;
    defer build_params.deinit(allocator);

    // Pass 1: collect dependency bindings (`const dep = b.dependency(...)`, `if (b.lazyDependency(...)) |dep|`)
    // and `*std.Build` parameter names so `.path(...)` distinguishes local package paths from dependency paths.
    const BindCtx = struct {
        allocator: std.mem.Allocator,
        tree: *const Ast,
        dep_vars: *std.StringHashMapUnmanaged(void),
        build_params: *std.StringHashMapUnmanaged(void),
    };
    const BindHooks = struct {
        pub fn enter(ctx: *BindCtx, node: Ast.Node.Index) !bool {
            switch (ctx.tree.nodeTag(node)) {
                .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
                    const vd = ctx.tree.fullVarDecl(node) orelse return true;
                    const init_node = vd.ast.init_node.unwrap() orelse return true;
                    if (isDependencyCall(ctx.tree, init_node)) {
                        const name_tok = vd.ast.mut_token + 1;
                        if (ctx.tree.tokenTag(name_tok) == .identifier) {
                            try ctx.dep_vars.put(ctx.allocator, ctx.tree.tokenSlice(name_tok), {});
                        }
                    }
                },
                .if_simple, .@"if" => {
                    const if_node = ctx.tree.fullIf(node) orelse return true;
                    if (if_node.payload_token) |ptok| {
                        if (ctx.tree.tokenTag(ptok) == .identifier and isDependencyCall(ctx.tree, if_node.ast.cond_expr)) {
                            try ctx.dep_vars.put(ctx.allocator, ctx.tree.tokenSlice(ptok), {});
                        }
                    }
                },
                .fn_proto_simple, .fn_proto_multi, .fn_proto_one, .fn_proto => {
                    var pbuf: [1]Ast.Node.Index = undefined;
                    const fp = ctx.tree.fullFnProto(&pbuf, node) orelse return true;
                    var pit = fp.iterate(ctx.tree);
                    while (pit.next()) |param| {
                        const name_tok = param.name_token orelse continue;
                        const type_node = param.type_expr orelse continue;
                        if (ctx.tree.tokenTag(name_tok) == .identifier and isBuildParamType(ctx.tree, type_node)) {
                            try ctx.build_params.put(ctx.allocator, ctx.tree.tokenSlice(name_tok), {});
                        }
                    }
                },
                else => {},
            }
            return true;
        }
    };
    var bctx: BindCtx = .{
        .allocator = allocator,
        .tree = &ast,
        .dep_vars = &dep_vars,
        .build_params = &build_params,
    };
    try zc_ast.walk(allocator, &ast, &bctx, BindHooks);

    // Pass 2: collect file path references from `@import`, `@embedFile`, `b.path`, and `addFile*`.
    const RefCtx = struct {
        allocator: std.mem.Allocator,
        tree: *const Ast,
        file_dir: []const u8,
        owner_pkg_dir: []const u8,
        is_build_zig: bool,
        dep_vars: *const std.StringHashMapUnmanaged(void),
        build_params: *const std.StringHashMapUnmanaged(void),
        out: *std.ArrayListUnmanaged([]u8),

        fn record(self: *@This(), base_dir: []const u8, raw_str: []const u8) !void {
            const norm = (try normalizeRelPath(self.allocator, base_dir, raw_str)) orelse return;
            errdefer self.allocator.free(norm);
            if (norm.len == 0) {
                self.allocator.free(norm);
                return;
            }
            try self.out.append(self.allocator, norm);
        }
    };
    const RefHooks = struct {
        pub fn enter(ctx: *RefCtx, node: Ast.Node.Index) !bool {
            switch (ctx.tree.nodeTag(node)) {
                .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
                    const bname = ctx.tree.tokenSlice(ctx.tree.nodeMainToken(node));
                    if (!std.mem.eql(u8, bname, "@import") and !std.mem.eql(u8, bname, "@embedFile")) {
                        return true;
                    }
                    var pbuf: [2]Ast.Node.Index = undefined;
                    const params = ctx.tree.builtinCallParams(&pbuf, node) orelse return true;
                    if (params.len == 0) return true;
                    const unwrapped = zc_ast.unwrapNameExpr(ctx.tree, params[0]);
                    const decoded = (try zc_ast.decodeStringNode(ctx.allocator, ctx.tree, unwrapped)) orelse return true;
                    defer ctx.allocator.free(decoded);
                    try ctx.record(ctx.file_dir, decoded);
                },
                .call_one, .call_one_comma, .call, .call_comma => {
                    var cbuf: [1]Ast.Node.Index = undefined;
                    const call = ctx.tree.fullCall(&cbuf, node) orelse return true;
                    const fn_expr = zc_ast.unwrapParens(ctx.tree, call.ast.fn_expr);
                    if (ctx.tree.nodeTag(fn_expr) != .field_access) return true;
                    const fa = ctx.tree.nodeData(fn_expr).node_and_token;
                    const method = ctx.tree.tokenSlice(fa[1]);

                    if (std.mem.eql(u8, method, "path")) {
                        if (call.ast.params.len != 1) return true;
                        const recv = zc_ast.unwrapParens(ctx.tree, fa[0]);
                        const recv_name: ?[]const u8 = if (ctx.tree.nodeTag(recv) == .identifier)
                            ctx.tree.tokenSlice(ctx.tree.nodeMainToken(recv))
                        else
                            null;
                        if (recv_name) |rn| {
                            if (ctx.dep_vars.contains(rn)) return true;
                        }
                        const allowed = ctx.is_build_zig or (recv_name != null and ctx.build_params.contains(recv_name.?));
                        if (!allowed) return true;
                        const unwrapped = zc_ast.unwrapNameExpr(ctx.tree, call.ast.params[0]);
                        const decoded = (try zc_ast.decodeStringNode(ctx.allocator, ctx.tree, unwrapped)) orelse return true;
                        defer ctx.allocator.free(decoded);
                        try ctx.record(ctx.owner_pkg_dir, decoded);
                    } else if (std.mem.startsWith(u8, method, "addFile")) {
                        if (!ctx.is_build_zig and ctx.build_params.count() == 0) return true;
                        for (call.ast.params) |param| {
                            const unwrapped = zc_ast.unwrapNameExpr(ctx.tree, param);
                            const decoded = (try zc_ast.decodeStringNode(ctx.allocator, ctx.tree, unwrapped)) orelse continue;
                            defer ctx.allocator.free(decoded);
                            try ctx.record(ctx.owner_pkg_dir, decoded);
                        }
                    }
                },
                else => {},
            }
            return true;
        }
    };
    var rctx: RefCtx = .{
        .allocator = allocator,
        .tree = &ast,
        .file_dir = file_dir,
        .owner_pkg_dir = owner_pkg_dir,
        .is_build_zig = is_build_zig,
        .dep_vars = &dep_vars,
        .build_params = &build_params,
        .out = out,
    };
    try zc_ast.walk(allocator, &ast, &rctx, RefHooks);
}

const CachedFileRefs = struct {
    parsed: bool = false,
    refs: std.ArrayListUnmanaged([]u8) = .empty,

    fn deinit(self: *CachedFileRefs, allocator: std.mem.Allocator) void {
        for (self.refs.items) |r| allocator.free(r);
        self.refs.deinit(allocator);
    }
};

/// Checks `walk.WalkResult` metadata collected during tree traversal across all `build.zig.zon` files.
/// Skips cleanly for synthetic trees that have neither any `build.zig.zon` nor `packages/`.
pub fn checkTreeMetadata(
    allocator: std.mem.Allocator,
    tree: *const walk.WalkResult,
    report: *root.Report,
) !void {
    var has_root_zon = false;
    for (tree.zon_files.items) |z| {
        if (std.mem.eql(u8, z.rel_path, ZON_PATH)) {
            has_root_zon = true;
            break;
        }
    }
    if (!has_root_zon and tree.has_packages_dir and !tree.root_zon_read_failed) {
        try report.addFinding(
            allocator,
            ZON_PATH,
            1,
            1,
            ROW_ID,
            "packages/ directory exists but root build.zig.zon is missing",
            "",
        );
    }
    if (tree.zon_files.items.len == 0) return;

    var disk_pkg_dirs: std.StringHashMapUnmanaged(void) = .empty;
    defer disk_pkg_dirs.deinit(allocator);
    for (tree.package_dirs.items) |d| {
        try disk_pkg_dirs.put(allocator, d, {});
    }

    var disk_pkg_files: std.StringHashMapUnmanaged(void) = .empty;
    defer disk_pkg_files.deinit(allocator);
    for (tree.package_files.items) |f| {
        try disk_pkg_files.put(allocator, f, {});
    }

    var all_files_set: std.StringHashMapUnmanaged(void) = .empty;
    defer all_files_set.deinit(allocator);
    for (tree.all_files.items) |f| {
        try all_files_set.put(allocator, f, {});
    }
    // Synthetic WalkResults built in tests may populate `files` / `zon_files` without `all_files`.
    for (tree.files.items) |f| {
        try all_files_set.put(allocator, f.rel_path, {});
    }
    for (tree.zon_files.items) |z| {
        try all_files_set.put(allocator, z.rel_path, {});
    }

    var all_dirs_set: std.StringHashMapUnmanaged(void) = .empty;
    defer all_dirs_set.deinit(allocator);
    for (tree.all_dirs.items) |d| {
        try all_dirs_set.put(allocator, d, {});
    }
    // Also register parent directories of any files in synthetic trees.
    for (tree.all_files.items) |f| {
        var cur = dirName(f);
        while (cur.len > 0) : (cur = dirName(cur)) {
            try all_dirs_set.put(allocator, cur, {});
        }
    }
    if (tree.has_packages_dir or tree.package_dirs.items.len > 0) {
        try all_dirs_set.put(allocator, "packages", {});
    }

    var parsed_zons: std.ArrayListUnmanaged(ParsedZon) = .empty;
    defer {
        for (parsed_zons.items) |*pz| pz.deinit(allocator);
        parsed_zons.deinit(allocator);
    }

    var pkg_dirs: std.ArrayListUnmanaged([]const u8) = .empty;
    defer pkg_dirs.deinit(allocator);

    for (tree.zon_files.items) |z| {
        const is_root = std.mem.eql(u8, z.rel_path, ZON_PATH);
        var pz = try parseZonFile(
            allocator,
            z.rel_path,
            z.bytes,
            is_root,
            if (is_root) &disk_pkg_dirs else null,
            if (is_root) &disk_pkg_files else null,
            &all_files_set,
            &all_dirs_set,
            report,
        );
        errdefer pz.deinit(allocator);
        try pkg_dirs.append(allocator, pz.pkg_dir);
        try parsed_zons.append(allocator, pz);
    }

    // Cache extracted AST path refs per walked `.zig` file so each file is parsed at most once.
    const file_refs = try allocator.alloc(CachedFileRefs, tree.files.items.len);
    for (file_refs) |*fr| fr.* = .{};
    defer {
        for (file_refs) |*fr| fr.deinit(allocator);
        allocator.free(file_refs);
    }

    const sorted_pkg_dirs = try allocator.dupe([]const u8, tree.package_dirs.items);
    defer allocator.free(sorted_pkg_dirs);
    std.mem.sort([]const u8, sorted_pkg_dirs, {}, lessThanSlice);

    for (parsed_zons.items) |*pz| {
        if (!pz.valid) continue;

        const is_root = std.mem.eql(u8, pz.zon_rel, ZON_PATH);

        // 1. Root `packages/` disk -> `.paths` check.
        if (is_root) {
            for (sorted_pkg_dirs) |dir_name| {
                const expected = try std.fmt.allocPrint(allocator, "{s}{s}", .{ PACKAGES_PREFIX, dir_name });
                defer allocator.free(expected);
                var found = false;
                for (pz.paths.items) |p| {
                    if (std.mem.eql(u8, p, expected)) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    const msg = try std.fmt.allocPrint(allocator, "folder 'packages/{s}' is missing from .paths in build.zig.zon", .{dir_name});
                    defer allocator.free(msg);
                    try report.addFinding(allocator, pz.zon_rel, pz.paths_lc.line, pz.paths_lc.col, ROW_ID, msg, "");
                }
            }
        }

        // 2. Legal and third-party notice files directly in this package directory (#1555).
        for (tree.all_files.items) |f_rel| {
            if (!std.mem.eql(u8, dirName(f_rel), pz.pkg_dir)) continue;
            const bname = baseName(f_rel);
            if (!isLegalNoticeFilename(bname)) continue;
            if (!isCoveredByPaths(pz.paths.items, bname)) {
                const msg = try std.fmt.allocPrint(
                    allocator,
                    "legal/notice file '{s}' is missing from .paths in {s}",
                    .{ bname, pz.zon_rel },
                );
                defer allocator.free(msg);
                try report.addFinding(allocator, pz.zon_rel, pz.paths_lc.line, pz.paths_lc.col, ROW_ID, msg, "");
            }
        }

        // 3. In-package `.dependencies.*.path` entries must be covered by `.paths`.
        for (pz.dep_paths.items) |dep| {
            const norm = (try normalizeRelPath(allocator, pz.pkg_dir, dep.raw)) orelse continue;
            defer allocator.free(norm);
            const rel_in_pkg = isPathInsidePkg(pz.pkg_dir, norm) orelse continue;
            if (rel_in_pkg.len == 0) continue;
            if (!all_files_set.contains(norm) and !all_dirs_set.contains(norm)) continue;
            if (!isCoveredByPaths(pz.paths.items, rel_in_pkg)) {
                const msg = try std.fmt.allocPrint(
                    allocator,
                    "in-package dependency path '{s}' is missing from .paths in {s}",
                    .{ rel_in_pkg, pz.zon_rel },
                );
                defer allocator.free(msg);
                try report.addFinding(allocator, pz.zon_rel, dep.lc.line, dep.lc.col, ROW_ID, msg, "");
            }
        }

        // 4. Every in-package file/directory referenced by a listed `.zig` file must be covered by `.paths`.
        var missing: std.StringHashMapUnmanaged([]const u8) = .empty;
        defer {
            var kit = missing.keyIterator();
            while (kit.next()) |k| allocator.free(k.*);
            missing.deinit(allocator);
        }

        for (tree.files.items, 0..) |wf, fi| {
            const rel_in_pkg = isPathInsidePkg(pz.pkg_dir, wf.rel_path) orelse continue;
            if (!isCoveredByPaths(pz.paths.items, rel_in_pkg)) continue;

            if (!file_refs[fi].parsed) {
                const owner_dir = findOwnerPkgDir(pkg_dirs.items, wf.rel_path);
                try extractZigFileRefs(allocator, wf.rel_path, wf.bytes, owner_dir, &file_refs[fi].refs);
                file_refs[fi].parsed = true;
            }

            for (file_refs[fi].refs.items) |target_repo_rel| {
                if (!all_files_set.contains(target_repo_rel) and !all_dirs_set.contains(target_repo_rel)) continue;
                const target_in_pkg = isPathInsidePkg(pz.pkg_dir, target_repo_rel) orelse continue;
                if (target_in_pkg.len == 0) continue;
                if (isCoveredByPaths(pz.paths.items, target_in_pkg)) continue;
                if (!missing.contains(target_in_pkg)) {
                    const key_dup = try allocator.dupe(u8, target_in_pkg);
                    errdefer allocator.free(key_dup);
                    try missing.put(allocator, key_dup, rel_in_pkg);
                }
            }
        }

        if (missing.count() > 0) {
            var keys: std.ArrayListUnmanaged([]const u8) = .empty;
            defer keys.deinit(allocator);
            var kit = missing.keyIterator();
            while (kit.next()) |k| try keys.append(allocator, k.*);
            std.mem.sort([]const u8, keys.items, {}, lessThanSlice);

            for (keys.items) |miss_path| {
                const referrer = missing.get(miss_path).?;
                const msg = try std.fmt.allocPrint(
                    allocator,
                    "path '{s}' (used by '{s}') is missing from .paths in {s}",
                    .{ miss_path, referrer, pz.zon_rel },
                );
                defer allocator.free(msg);
                try report.addFinding(allocator, pz.zon_rel, pz.paths_lc.line, pz.paths_lc.col, ROW_ID, msg, "");
            }
        }
    }
}

/// Pure testable checker comparing direct subdirectories under `packages/` with `.paths` in root `build.zig.zon`.
/// Regular files directly under `packages/` (e.g. `packages/README.md`) are not required in `.paths`,
/// but are accepted if explicitly listed in `.paths`.
pub fn checkZonAndPackages(
    allocator: std.mem.Allocator,
    zon_bytes: []const u8,
    package_dirs: []const []const u8,
    package_files: []const []const u8,
    report: *root.Report,
) !void {
    var disk_dirs: std.StringHashMapUnmanaged(void) = .empty;
    defer disk_dirs.deinit(allocator);
    for (package_dirs) |d| {
        try disk_dirs.put(allocator, d, {});
    }

    var disk_files: std.StringHashMapUnmanaged(void) = .empty;
    defer disk_files.deinit(allocator);
    for (package_files) |f| {
        try disk_files.put(allocator, f, {});
    }

    var pz = try parseZonFile(
        allocator,
        ZON_PATH,
        zon_bytes,
        true,
        &disk_dirs,
        &disk_files,
        null,
        null,
        report,
    );
    defer pz.deinit(allocator);
    if (!pz.valid) return;

    const sorted_dirs = try allocator.dupe([]const u8, package_dirs);
    defer allocator.free(sorted_dirs);
    std.mem.sort([]const u8, sorted_dirs, {}, lessThanSlice);

    for (sorted_dirs) |dir_name| {
        const expected = try std.fmt.allocPrint(allocator, "{s}{s}", .{ PACKAGES_PREFIX, dir_name });
        defer allocator.free(expected);
        var found = false;
        for (pz.paths.items) |p| {
            if (std.mem.eql(u8, p, expected)) {
                found = true;
                break;
            }
        }
        if (!found) {
            const msg = try std.fmt.allocPrint(allocator, "folder 'packages/{s}' is missing from .paths in build.zig.zon", .{dir_name});
            defer allocator.free(msg);
            try report.addFinding(allocator, ZON_PATH, pz.paths_lc.line, pz.paths_lc.col, ROW_ID, msg, "");
        }
    }
}

test "ZC-ZON-PATHS: matching folders pass and regular files under packages/ are handled both ways" {
    const a = std.testing.allocator;
    const zon =
        \\.{
        \\    .name = .demo,
        \\    .version = "0.1.0",
        \\    .paths = .{
        \\        "build.zig",
        \\        "build.zig.zon",
        \\        "src",
        \\        "packages/alpha",
        \\        "packages/beta",
        \\    },
        \\}
        \\
    ;

    // 1. Clean 1-to-1 match; regular file packages/README.md not listed in .paths passes.
    {
        var rep: root.Report = .{};
        defer rep.deinit(a);
        try checkZonAndPackages(a, zon, &.{ "beta", "alpha" }, &.{"README.md"}, &rep);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }

    // 2. Explicit regular file packages/README.md listed in .paths also passes when present on disk.
    const zon_with_readme =
        \\.{
        \\    .name = .demo,
        \\    .version = "0.1.0",
        \\    .paths = .{
        \\        "packages/alpha",
        \\        "packages/README.md",
        \\    },
        \\}
        \\
    ;
    {
        var rep: root.Report = .{};
        defer rep.deinit(a);
        try checkZonAndPackages(a, zon_with_readme, &.{"alpha"}, &.{"README.md"}, &rep);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }
}

test "ZC-ZON-PATHS: catches missing folder from .paths, stale .paths entry, duplicates, and malformed forms" {
    const a = std.testing.allocator;

    // 1. Folder on disk missing from .paths (like quickweights on d6715cad) -> names missing folder.
    {
        const zon =
            \\.{
            \\    .name = .demo,
            \\    .paths = .{
            \\        "build.zig",
            \\        "packages/alpha",
            \\    },
            \\}
            \\
        ;
        var rep: root.Report = .{};
        defer rep.deinit(a);
        try checkZonAndPackages(a, zon, &.{ "alpha", "quickweights" }, &.{}, &rep);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        const f = rep.findings.items[0];
        try std.testing.expectEqualStrings(ZON_PATH, f.path);
        try std.testing.expectEqualStrings(ROW_ID, f.row_id);
        try std.testing.expectEqual(@as(u32, 3), f.line);
        try std.testing.expect(std.mem.indexOf(u8, f.message, "packages/quickweights") != null);
    }

    // 2. Stale entry in .paths with no folder under packages/ -> names stale entry at its exact line.
    {
        const zon =
            \\.{
            \\    .name = .demo,
            \\    .paths = .{
            \\        "packages/alpha",
            \\        "packages/ghost",
            \\    },
            \\}
            \\
        ;
        var rep: root.Report = .{};
        defer rep.deinit(a);
        try checkZonAndPackages(a, zon, &.{"alpha"}, &.{}, &rep);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        const f = rep.findings.items[0];
        try std.testing.expectEqualStrings(ROW_ID, f.row_id);
        try std.testing.expectEqual(@as(u32, 5), f.line);
        try std.testing.expect(std.mem.indexOf(u8, f.message, "packages/ghost") != null);
    }

    // 3. Duplicate, trailing-slash/nested, ./packages, and bare 'packages' fail closed.
    {
        const zon =
            \\.{
            \\    .name = .demo,
            \\    .paths = .{
            \\        "packages/alpha",
            \\        "packages/alpha",
            \\        "packages/alpha/sub",
            \\        "./packages/alpha",
            \\        "packages",
            \\    },
            \\}
            \\
        ;
        var rep: root.Report = .{};
        defer rep.deinit(a);
        try checkZonAndPackages(a, zon, &.{"alpha"}, &.{}, &rep);
        try std.testing.expectEqual(@as(usize, 4), rep.findings.items.len);
        for (rep.findings.items) |f| {
            try std.testing.expectEqualStrings(ROW_ID, f.row_id);
        }
    }

    // 4. Malformed ZON, non-UTF-8, NUL, and missing .paths fail closed.
    {
        var rep: root.Report = .{};
        defer rep.deinit(a);
        try checkZonAndPackages(a, ".{ .paths = (", &.{}, &.{}, &rep);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings("ZC-PARSE", rep.findings.items[0].row_id);
    }
    {
        var rep: root.Report = .{};
        defer rep.deinit(a);
        try checkZonAndPackages(a, ".{ .name = .x }\xff", &.{}, &.{}, &rep);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings("ZC-BYTES", rep.findings.items[0].row_id);
    }
    {
        var rep: root.Report = .{};
        defer rep.deinit(a);
        try checkZonAndPackages(a, ".{ .name = .x }\x00", &.{}, &.{}, &rep);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings("ZC-BYTES", rep.findings.items[0].row_id);
    }
    {
        var rep: root.Report = .{};
        defer rep.deinit(a);
        try checkZonAndPackages(a, ".{ .name = .demo }\n", &.{"alpha"}, &.{}, &rep);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings(ROW_ID, rep.findings.items[0].row_id);
    }
}

test "ZC-ZON-PATHS: end-to-end checkTree catches both directions, ignores packages/README.md, and rejects missing or symlinked build.zig.zon" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const empty_rows: []const root.Row = &.{};

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.createDirPath(io, "tree/src");
    try tmp.dir.writeFile(io, .{ .sub_path = "tree/src/a.zig", .data = "pub const x: u32 = 1;\n" });
    try tmp.dir.createDirPath(io, "tree/packages/pkg_a");
    try tmp.dir.writeFile(io, .{ .sub_path = "tree/packages/pkg_a/root.zig", .data = "pub const a: u32 = 1;\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tree/packages/README.md", .data = "# packages\n" });

    const tree_path = try tmp.dir.realPathFileAlloc(io, "tree", a);
    defer a.free(tree_path);

    // 1. packages/ exists without root build.zig.zon -> ZC-ZON-PATHS.
    {
        var rep = try root.checkTreeWithOptions(a, io, tree_path, .{ .whole_repo = false },empty_rows, &.{});
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings(ROW_ID, rep.findings.items[0].row_id);
    }

    // 2. Matching build.zig.zon passes (packages/README.md ignored).
    try tmp.dir.writeFile(io, .{
        .sub_path = "tree/build.zig.zon",
        .data =
        \\.{
        \\    .name = .demo,
        \\    .paths = .{
        \\        "src",
        \\        "packages/pkg_a",
        \\    },
        \\}
        \\
        ,
    });
    {
        var rep = try root.checkTreeWithOptions(a, io, tree_path, .{ .whole_repo = false },empty_rows, &.{});
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }

    // 3. New folder under packages/ not in .paths -> fails naming packages/pkg_b.
    try tmp.dir.createDirPath(io, "tree/packages/pkg_b");
    try tmp.dir.writeFile(io, .{ .sub_path = "tree/packages/pkg_b/root.zig", .data = "pub const b: u32 = 2;\n" });
    {
        var rep = try root.checkTreeWithOptions(a, io, tree_path, .{ .whole_repo = false },empty_rows, &.{});
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings(ROW_ID, rep.findings.items[0].row_id);
        try std.testing.expect(std.mem.indexOf(u8, rep.findings.items[0].message, "packages/pkg_b") != null);
    }

    // 4. Delete packages/pkg_a and packages/pkg_b -> stale .paths entry packages/pkg_a fails.
    try tmp.dir.deleteTree(io, "tree/packages/pkg_a");
    try tmp.dir.deleteTree(io, "tree/packages/pkg_b");
    {
        var rep = try root.checkTreeWithOptions(a, io, tree_path, .{ .whole_repo = false },empty_rows, &.{});
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings(ROW_ID, rep.findings.items[0].row_id);
        try std.testing.expect(std.mem.indexOf(u8, rep.findings.items[0].message, "packages/pkg_a") != null);
    }

    // 5. Symlinked build.zig.zon -> ZC-SYMLINK (no duplicate "missing" finding).
    try tmp.dir.deleteFile(io, "tree/build.zig.zon");
    try tmp.dir.writeFile(io, .{ .sub_path = "tree/real.zon", .data = ".{ .paths = .{} }\n" });
    try tmp.dir.symLink(io, "real.zon", "tree/build.zig.zon", .{});
    {
        var rep = try root.checkTreeWithOptions(a, io, tree_path, .{ .whole_repo = false },empty_rows, &.{});
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings("ZC-SYMLINK", rep.findings.items[0].row_id);
    }
}

test "ZC-ZON-PATHS: checks every sub-package build.zig.zon, referenced files, legal notices, anonymous imports, and dep.path" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const empty_rows: []const root.Row = &.{};

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // Root package with LICENSE, THIRD-PARTY-MLX.txt, quickpack.yaml (unlisted), and two sub-packages.
    try tmp.dir.createDirPath(io, "repo/src");
    try tmp.dir.createDirPath(io, "repo/packages/common");
    try tmp.dir.createDirPath(io, "repo/packages/consumer/src");
    try tmp.dir.createDirPath(io, "repo/packages/consumer/test");
    try tmp.dir.createDirPath(io, "repo/packages/groups/attn/src");
    try tmp.dir.createDirPath(io, "repo/scripts");

    try tmp.dir.writeFile(io, .{ .sub_path = "repo/LICENSE", .data = "Apache-2.0\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "repo/THIRD-PARTY-MLX.txt", .data = "MIT\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "repo/quickpack.yaml", .data = "name: root\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "repo/scripts/data.tsv", .data = "k\tv\n" });

    try tmp.dir.writeFile(io, .{
        .sub_path = "repo/build.zig",
        .data =
        \\const std = @import("std");
        \\pub fn build(b: *std.Build) void {
        \\    _ = b.path("src/root.zig");
        \\    _ = b.path("packages/groups/attn/quickpack.yaml");
        \\    const dep = b.dependency("common", .{});
        \\    _ = dep.path("extra.zig");
        \\    if (b.lazyDependency("consumer", .{})) |cdep| {
        \\        _ = cdep.path("quickpack.yaml");
        \\    }
        \\}
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "repo/src/root.zig", .data = "pub const x: u32 = 1;\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "repo/packages/groups/attn/quickpack.yaml", .data = "name: attn\n" });
    // Named anonymous import `@embedFile("quickpack.yaml")` inside packages/groups/attn/src/root.zig
    // must NOT falsely match repo root's quickpack.yaml.
    try tmp.dir.writeFile(io, .{
        .sub_path = "repo/packages/groups/attn/src/root.zig",
        .data = "pub const M = @embedFile(\"quickpack.yaml\");\n",
    });

    // Sub-package `common`: `header.zig` imports `kernel_abi.zig` (initially missing from `.paths`, like f2a2f124).
    try tmp.dir.writeFile(io, .{
        .sub_path = "repo/packages/common/build.zig",
        .data =
        \\const std = @import("std");
        \\pub fn build(b: *std.Build) void {
        \\    _ = b.path("header.zig");
        \\}
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "repo/packages/common/header.zig",
        .data = "pub const abi = @import(\"kernel_abi.zig\");\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "repo/packages/common/kernel_abi.zig",
        .data = "pub const VER: u32 = 1;\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "repo/packages/common/build.zig.zon",
        .data =
        \\.{
        \\    .name = .common,
        \\    .paths = .{
        \\        "build.zig",
        \\        "build.zig.zon",
        \\        "header.zig",
        \\    },
        \\}
        \\
        ,
    });

    // Sub-package `consumer`: `build.zig` references `test/e4.zig` (inside package, missing from `.paths`)
    // and `../../scripts/data.tsv` (outside package, covered by root's `"scripts"`).
    try tmp.dir.writeFile(io, .{
        .sub_path = "repo/packages/consumer/build.zig",
        .data =
        \\const std = @import("std");
        \\pub fn build(b: *std.Build) void {
        \\    _ = b.path("src/root.zig");
        \\    _ = b.path("test/e4.zig");
        \\    _ = b.path("../../scripts/data.tsv");
        \\}
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "repo/packages/consumer/src/root.zig", .data = "pub const c: u32 = 1;\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "repo/packages/consumer/test/e4.zig", .data = "pub const t: u32 = 1;\n" });
    try tmp.dir.writeFile(io, .{
        .sub_path = "repo/packages/consumer/build.zig.zon",
        .data =
        \\.{
        \\    .name = .consumer,
        \\    .paths = .{
        \\        "build.zig",
        \\        "build.zig.zon",
        \\        "src",
        \\    },
        \\    .dependencies = .{
        \\        .common = .{ .path = "../common" },
        \\    },
        \\}
        \\
        ,
    });

    // Root `build.zig.zon` initially omits LICENSE and THIRD-PARTY-MLX.txt.
    try tmp.dir.writeFile(io, .{
        .sub_path = "repo/build.zig.zon",
        .data =
        \\.{
        \\    .name = .demo_root,
        \\    .paths = .{
        \\        "build.zig",
        \\        "build.zig.zon",
        \\        "src",
        \\        "scripts",
        \\        "packages/common",
        \\        "packages/consumer",
        \\        "packages/groups",
        \\    },
        \\}
        \\
        ,
    });

    const repo_path = try tmp.dir.realPathFileAlloc(io, "repo", a);
    defer a.free(repo_path);

    // 1. Fails on: root LICENSE, root THIRD-PARTY-MLX.txt, common/kernel_abi.zig, consumer/test/e4.zig.
    //    Does NOT falsely fail on root quickpack.yaml, dep.path("extra.zig"), or consumer's ../../scripts/data.tsv.
    {
        var rep = try root.checkTreeWithOptions(a, io, repo_path, .{ .whole_repo = false },empty_rows, &.{});
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 4), rep.findings.items.len);

        var saw_license = false;
        var saw_third_party = false;
        var saw_kernel_abi = false;
        var saw_e4 = false;
        for (rep.findings.items) |f| {
            try std.testing.expectEqualStrings(ROW_ID, f.row_id);
            if (std.mem.eql(u8, f.path, "build.zig.zon") and std.mem.indexOf(u8, f.message, "'LICENSE'") != null) saw_license = true;
            if (std.mem.eql(u8, f.path, "build.zig.zon") and std.mem.indexOf(u8, f.message, "'THIRD-PARTY-MLX.txt'") != null) saw_third_party = true;
            if (std.mem.eql(u8, f.path, "packages/common/build.zig.zon") and std.mem.indexOf(u8, f.message, "'kernel_abi.zig'") != null) saw_kernel_abi = true;
            if (std.mem.eql(u8, f.path, "packages/consumer/build.zig.zon") and std.mem.indexOf(u8, f.message, "'test/e4.zig'") != null) saw_e4 = true;
        }
        try std.testing.expect(saw_license);
        try std.testing.expect(saw_third_party);
        try std.testing.expect(saw_kernel_abi);
        try std.testing.expect(saw_e4);
    }

    // 2. Fix all four -> passes with 0 findings!
    try tmp.dir.writeFile(io, .{
        .sub_path = "repo/build.zig.zon",
        .data =
        \\.{
        \\    .name = .demo_root,
        \\    .paths = .{
        \\        "build.zig",
        \\        "build.zig.zon",
        \\        "src",
        \\        "scripts",
        \\        "packages/common",
        \\        "packages/consumer",
        \\        "packages/groups",
        \\        "LICENSE",
        \\        "THIRD-PARTY-MLX.txt",
        \\    },
        \\}
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "repo/packages/common/build.zig.zon",
        .data =
        \\.{
        \\    .name = .common,
        \\    .paths = .{
        \\        "build.zig",
        \\        "build.zig.zon",
        \\        "header.zig",
        \\        "kernel_abi.zig",
        \\    },
        \\}
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "repo/packages/consumer/build.zig.zon",
        .data =
        \\.{
        \\    .name = .consumer,
        \\    .paths = .{
        \\        "build.zig",
        \\        "build.zig.zon",
        \\        "src",
        \\        "test",
        \\    },
        \\    .dependencies = .{
        \\        .common = .{ .path = "../common" },
        \\    },
        \\}
        \\
        ,
    });
    {
        var rep = try root.checkTreeWithOptions(a, io, repo_path, .{ .whole_repo = false },empty_rows, &.{});
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }

    // 3. Stale non-packages entry in sub-package .paths fails closed.
    try tmp.dir.writeFile(io, .{
        .sub_path = "repo/packages/common/build.zig.zon",
        .data =
        \\.{
        \\    .name = .common,
        \\    .paths = .{
        \\        "build.zig",
        \\        "build.zig.zon",
        \\        "header.zig",
        \\        "kernel_abi.zig",
        \\        "nonexistent.zig",
        \\    },
        \\}
        \\
        ,
    });
    {
        var rep = try root.checkTreeWithOptions(a, io, repo_path, .{ .whole_repo = false },empty_rows, &.{});
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings("packages/common/build.zig.zon", rep.findings.items[0].path);
        try std.testing.expect(std.mem.indexOf(u8, rep.findings.items[0].message, "nonexistent.zig") != null);
    }
}

test "error-path: checkZonAndPackages, checkTreeMetadata, parseZonFile, extractZigFileRefs, normalizeRelPath" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn runChecks(a: std.mem.Allocator) !void {
            if (try normalizeRelPath(a, "packages/a", "../b/c.zig")) |p| a.free(p);
            if (try normalizeRelPath(a, "", "a/./b.zig")) |p| a.free(p);
            if (try normalizeRelPath(a, "a", "../../escape.zig")) |p| a.free(p);

            const zon =
                \\.{
                \\    .name = .demo,
                \\    .paths = .{
                \\        "packages/alpha",
                \\        "packages/alpha",
                \\        "packages/stale",
                \\        "packages/bad/sub",
                \\        "./packages/rel",
                \\        "packages",
                \\    },
                \\    .dependencies = .{
                \\        .sub = .{ .path = "packages/alpha" },
                \\    },
                \\}
                \\
            ;
            var rep: root.Report = .{};
            defer rep.deinit(a);
            try checkZonAndPackages(a, zon, &.{ "alpha", "missing_pkg" }, &.{"README.md"}, &rep);

            var empty_tree: walk.WalkResult = .{ .has_packages_dir = true };
            defer empty_tree.deinit(a);
            try checkTreeMetadata(a, &empty_tree, &rep);

            var tree_with_zon: walk.WalkResult = .{ .has_packages_dir = true };
            defer tree_with_zon.deinit(a);
            {
                const z_rel = try a.dupe(u8, "build.zig.zon");
                errdefer a.free(z_rel);
                const z_bytes = try a.dupe(u8,
                    \\.{
                    \\    .name = .demo,
                    \\    .paths = .{ "build.zig", "packages/alpha" },
                    \\    .dependencies = .{ .local = .{ .path = "local_dep" } },
                    \\}
                    \\
                );
                errdefer a.free(z_bytes);
                try tree_with_zon.zon_files.append(a, .{ .rel_path = z_rel, .bytes = z_bytes });
            }
            {
                const b_rel = try a.dupe(u8, "build.zig");
                errdefer a.free(b_rel);
                const b_bytes = try a.dupe(u8,
                    \\const std = @import("std");
                    \\pub fn build(b: *std.Build) void {
                    \\    _ = b.path("unlisted.zig");
                    \\    const d = b.dependency("x", .{});
                    \\    _ = d.path("unlisted.zig");
                    \\    _ = @import("unlisted.zig");
                    \\}
                    \\
                );
                errdefer a.free(b_bytes);
                try tree_with_zon.files.append(a, .{ .rel_path = b_rel, .bytes = b_bytes });
            }
            for ([_][]const u8{ "build.zig", "build.zig.zon", "LICENSE", "unlisted.zig" }) |fp| {
                const dup = try a.dupe(u8, fp);
                errdefer a.free(dup);
                try tree_with_zon.all_files.append(a, dup);
            }
            for ([_][]const u8{ "packages", "packages/alpha", "local_dep" }) |dp| {
                const dup = try a.dupe(u8, dp);
                errdefer a.free(dup);
                try tree_with_zon.all_dirs.append(a, dup);
            }
            {
                const alpha_dup = try a.dupe(u8, "alpha");
                errdefer a.free(alpha_dup);
                try tree_with_zon.package_dirs.append(a, alpha_dup);
            }
            try checkTreeMetadata(a, &tree_with_zon, &rep);

            var refs: std.ArrayListUnmanaged([]u8) = .empty;
            defer {
                for (refs.items) |r| a.free(r);
                refs.deinit(a);
            }
            try extractZigFileRefs(a, "build.zig", "const std = @import(\"std\");\npub fn f(b: *std.Build) void { _ = b.path(\"a.zig\"); }\n", "", &refs);

            var direct_pz = try parseZonFile(a, ZON_PATH, zon, true, null, null, null, null, &rep);
            defer direct_pz.deinit(a);
        }
    }.runChecks, .{});
    try std.testing.expect(runs >= 10);
}
