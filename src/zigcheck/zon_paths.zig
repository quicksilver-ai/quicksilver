// SPDX-License-Identifier: Apache-2.0
//! `ZC-ZON-PATHS`: Verifies root `build.zig.zon` `.paths` against `packages/` folders both ways.
//!
//! Fails closed when:
//! - `packages/` exists without a root `build.zig.zon` (unless reading `build.zig.zon` already failed).
//! - Root `build.zig.zon` has invalid UTF-8 / NUL bytes (`ZC-BYTES`) or fails ZON parsing (`ZC-PARSE`).
//! - Root `build.zig.zon` is not a struct literal, lacks `.paths`, or has non-string `.paths` entries.
//! - Any direct subfolder `packages/<name>` on disk is missing from `.paths`.
//! - Any `packages/<name>` entry in `.paths` has no matching entry under `packages/`, is duplicated,
//!   or uses a non-canonical form (`packages`, `packages/`, `packages/a/b`, `./packages/...`).

const std = @import("std");
const Ast = std.zig.Ast;
const zc_ast = @import("ast.zig");
const root = @import("root.zig");
const walk = @import("walk.zig");

pub const ZON_PATH = "build.zig.zon";
pub const ROW_ID = "ZC-ZON-PATHS";
const PACKAGES_PREFIX = "packages/";

fn lessThanSlice(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

fn tokenLineCol(tree: *const Ast, tok: Ast.TokenIndex) struct { line: u32, col: u32 } {
    const loc = tree.tokenLocation(0, tok);
    return .{
        .line = @intCast(loc.line + 1),
        .col = @intCast(loc.column + 1),
    };
}

/// Checks `walk.WalkResult` metadata collected during tree traversal.
/// Skips cleanly for synthetic trees that have neither root `build.zig.zon` nor `packages/`.
pub fn checkTreeMetadata(
    allocator: std.mem.Allocator,
    tree: *const walk.WalkResult,
    report: *root.Report,
) !void {
    const zon_bytes = tree.root_zon_bytes orelse {
        if (tree.has_packages_dir and !tree.root_zon_read_failed) {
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
        return;
    };

    try checkZonAndPackages(allocator, zon_bytes, tree.package_dirs.items, tree.package_files.items, report);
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
    if (!std.unicode.utf8ValidateSlice(zon_bytes)) {
        try report.addFinding(allocator, ZON_PATH, 1, 1, "ZC-BYTES", "non-UTF-8 bytes in build.zig.zon", "");
        return;
    }
    if (std.mem.indexOfScalar(u8, zon_bytes, 0) != null) {
        try report.addFinding(allocator, ZON_PATH, 1, 1, "ZC-BYTES", "NUL byte in build.zig.zon", "");
        return;
    }

    const text_z = try allocator.dupeSentinel(u8, zon_bytes, 0);
    defer allocator.free(text_z);

    var ast = try Ast.parse(allocator, text_z, .{ .mode = .zon });
    defer ast.deinit(allocator);

    if (ast.errors.len > 0) {
        const lc = tokenLineCol(&ast, ast.errors[0].token);
        try report.addFinding(allocator, ZON_PATH, lc.line, lc.col, "ZC-PARSE", "failed to parse build.zig.zon", "");
        return;
    }

    var zoir = try std.zig.ZonGen.generate(allocator, ast, .{ .parse_str_lits = true });
    defer zoir.deinit(allocator);
    if (zoir.hasCompileErrors()) {
        try report.addFinding(allocator, ZON_PATH, 1, 1, "ZC-PARSE", "invalid ZON expression in build.zig.zon", "");
        return;
    }

    const root_node = ast.nodeData(.root).node;
    var root_sbuf: [2]Ast.Node.Index = undefined;
    const root_si = ast.fullStructInit(&root_sbuf, root_node) orelse {
        try report.addFinding(allocator, ZON_PATH, 1, 1, ROW_ID, "root build.zig.zon must be a struct literal", "");
        return;
    };

    var paths_val_node: ?Ast.Node.Index = null;
    var paths_tok: Ast.TokenIndex = 0;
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
            break;
        }
    }

    const pnode = paths_val_node orelse {
        try report.addFinding(allocator, ZON_PATH, 1, 1, ROW_ID, "build.zig.zon is missing .paths field", "");
        return;
    };
    const paths_lc = tokenLineCol(&ast, paths_tok);

    var abuf: [2]Ast.Node.Index = undefined;
    var empty_sbuf: [2]Ast.Node.Index = undefined;
    const elements: []const Ast.Node.Index = if (ast.fullArrayInit(&abuf, pnode)) |ai|
        ai.ast.elements
    else if (ast.fullStructInit(&empty_sbuf, pnode)) |empty_si| blk: {
        if (empty_si.ast.fields.len == 0) break :blk &.{};
        try report.addFinding(allocator, ZON_PATH, paths_lc.line, paths_lc.col, ROW_ID, ".paths in build.zig.zon must be a tuple of string literals", "");
        return;
    } else {
        try report.addFinding(allocator, ZON_PATH, paths_lc.line, paths_lc.col, ROW_ID, ".paths in build.zig.zon must be a tuple of string literals", "");
        return;
    };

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

    var zon_pkg_entries: std.StringHashMapUnmanaged(void) = .empty;
    defer {
        var kit = zon_pkg_entries.keyIterator();
        while (kit.next()) |k| allocator.free(k.*);
        zon_pkg_entries.deinit(allocator);
    }

    // Direction 2 (.paths -> disk): validate every packages/* entry in .paths.
    for (elements) |elem| {
        const elem_lc = tokenLineCol(&ast, ast.firstToken(elem));
        const decoded = (try zc_ast.decodeStringNode(allocator, &ast, elem)) orelse {
            try report.addFinding(allocator, ZON_PATH, elem_lc.line, elem_lc.col, ROW_ID, ".paths entry in build.zig.zon must be a string literal", "");
            continue;
        };
        defer allocator.free(decoded);

        if (std.mem.eql(u8, decoded, "packages")) {
            try report.addFinding(
                allocator,
                ZON_PATH,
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
            try report.addFinding(allocator, ZON_PATH, elem_lc.line, elem_lc.col, ROW_ID, msg, "");
            continue;
        }
        if (!std.mem.startsWith(u8, decoded, PACKAGES_PREFIX)) continue;

        const rest = decoded[PACKAGES_PREFIX.len..];
        if (rest.len == 0 or
            std.mem.indexOfScalar(u8, rest, '/') != null or
            std.mem.eql(u8, rest, ".") or
            std.mem.eql(u8, rest, ".."))
        {
            const msg = try std.fmt.allocPrint(allocator, "invalid packages/ entry '{s}' in .paths (expected 'packages/<folder>')", .{decoded});
            defer allocator.free(msg);
            try report.addFinding(allocator, ZON_PATH, elem_lc.line, elem_lc.col, ROW_ID, msg, "");
            continue;
        }

        if (zon_pkg_entries.contains(rest)) {
            const msg = try std.fmt.allocPrint(allocator, "duplicate .paths entry 'packages/{s}' in build.zig.zon", .{rest});
            defer allocator.free(msg);
            try report.addFinding(allocator, ZON_PATH, elem_lc.line, elem_lc.col, ROW_ID, msg, "");
            continue;
        }

        {
            const key_dup = try allocator.dupe(u8, rest);
            errdefer allocator.free(key_dup);
            try zon_pkg_entries.put(allocator, key_dup, {});
        }

        if (!disk_dirs.contains(rest) and !disk_files.contains(rest)) {
            const msg = try std.fmt.allocPrint(allocator, ".paths entry 'packages/{s}' has no matching folder under packages/", .{rest});
            defer allocator.free(msg);
            try report.addFinding(allocator, ZON_PATH, elem_lc.line, elem_lc.col, ROW_ID, msg, "");
        }
    }

    // Direction 1 (disk -> .paths): every direct subfolder under packages/ must be listed in .paths.
    const sorted_dirs = try allocator.dupe([]const u8, package_dirs);
    defer allocator.free(sorted_dirs);
    std.mem.sort([]const u8, sorted_dirs, {}, lessThanSlice);

    for (sorted_dirs) |dir_name| {
        if (!zon_pkg_entries.contains(dir_name)) {
            const msg = try std.fmt.allocPrint(allocator, "folder 'packages/{s}' is missing from .paths in build.zig.zon", .{dir_name});
            defer allocator.free(msg);
            try report.addFinding(allocator, ZON_PATH, paths_lc.line, paths_lc.col, ROW_ID, msg, "");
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
        var rep = try root.checkTree(a, io, tree_path, empty_rows, &.{});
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
        var rep = try root.checkTree(a, io, tree_path, empty_rows, &.{});
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }

    // 3. New folder under packages/ not in .paths -> fails naming packages/pkg_b.
    try tmp.dir.createDirPath(io, "tree/packages/pkg_b");
    try tmp.dir.writeFile(io, .{ .sub_path = "tree/packages/pkg_b/root.zig", .data = "pub const b: u32 = 2;\n" });
    {
        var rep = try root.checkTree(a, io, tree_path, empty_rows, &.{});
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings(ROW_ID, rep.findings.items[0].row_id);
        try std.testing.expect(std.mem.indexOf(u8, rep.findings.items[0].message, "packages/pkg_b") != null);
    }

    // 4. Delete packages/pkg_a and packages/pkg_b -> stale .paths entry packages/pkg_a fails.
    try tmp.dir.deleteTree(io, "tree/packages/pkg_a");
    try tmp.dir.deleteTree(io, "tree/packages/pkg_b");
    {
        var rep = try root.checkTree(a, io, tree_path, empty_rows, &.{});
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
        var rep = try root.checkTree(a, io, tree_path, empty_rows, &.{});
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings("ZC-SYMLINK", rep.findings.items[0].row_id);
    }
}

test "error-path: checkZonAndPackages, checkTreeMetadata" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn runChecks(a: std.mem.Allocator) !void {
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
                \\}
                \\
            ;
            var rep: root.Report = .{};
            defer rep.deinit(a);
            try checkZonAndPackages(a, zon, &.{ "alpha", "missing_pkg" }, &.{"README.md"}, &rep);

            var empty_tree: walk.WalkResult = .{ .has_packages_dir = true };
            defer empty_tree.deinit(a);
            try checkTreeMetadata(a, &empty_tree, &rep);

            var tree_with_zon: walk.WalkResult = .{
                .root_zon_bytes = try a.dupe(u8, ".{ .paths = .{ \"packages/alpha\" } }\n"),
                .has_packages_dir = true,
            };
            defer tree_with_zon.deinit(a);
            {
                const alpha_dup = try a.dupe(u8, "alpha");
                errdefer a.free(alpha_dup);
                try tree_with_zon.package_dirs.append(a, alpha_dup);
            }
            try checkTreeMetadata(a, &tree_with_zon, &rep);
        }
    }.runChecks, .{});
    try std.testing.expect(runs >= 5);
}
