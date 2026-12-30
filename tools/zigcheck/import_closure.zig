// SPDX-License-Identifier: Apache-2.0
//! `QPK-CMD-3` (#2090): a file that another program links must not reach a file that only `qpk` has set up.
//! The files are computed from the `@import("...zig")` of each file, so a new import cannot escape the row.
//! Imports inside a `test` do not count.

const std = @import("std");
const Ast = std.zig.Ast;
const ast = @import("ast.zig");
const root = @import("root.zig");
const walk = @import("walk.zig");

const Barrier = struct {
    id: []const u8,
    /// Every file that this one imports, also through others, stays free of `forbidden`.
    from: []const u8,
    forbidden: []const u8,
    why: []const u8,
};

const BARRIERS = [_]Barrier{.{
    .id = "QPK-CMD-3",
    .from = "packages/quickpack/src/lookup.zig",
    .forbidden = "packages/quickpack/src/process_scope.zig",
    .why = "qsrv links lookup.zig and never sets the scope of the process; take the scope from the caller",
}};

pub fn checkRepoFiles(allocator: std.mem.Allocator, files: []const walk.WalkedFile, report: *root.Report) !void {
    for (BARRIERS) |barrier| try checkBarrier(allocator, files, barrier, report);
}

fn checkBarrier(allocator: std.mem.Allocator, files: []const walk.WalkedFile, barrier: Barrier, report: *root.Report) !void {
    // A file that moved must not turn the row off.
    for ([_][]const u8{ barrier.from, barrier.forbidden }) |path| {
        if (find(files, path) == null)
            return report.addFinding(allocator, path, 1, 1, barrier.id, "this file is not there; if it moved, update tools/zigcheck/import_closure.zig", "");
    }
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var seen: std.StringArrayHashMapUnmanaged(void) = .empty;
    try seen.put(a, barrier.from, {});
    var next: usize = 0;
    while (next < seen.count()) : (next += 1) {
        const path = seen.keys()[next];
        // An import of a file that is not walked is an error of the build, not of this row.
        const file = find(files, path) orelse continue;
        for (try importsOf(a, file)) |target| {
            if (std.mem.eql(u8, target, barrier.forbidden)) {
                const msg = try std.fmt.allocPrint(a, "imports {s}, but {s} reaches this file: {s}", .{ barrier.forbidden, barrier.from, barrier.why });
                try report.addFinding(allocator, path, 1, 1, barrier.id, msg, "");
            } else try seen.put(a, target, {});
        }
    }
}

fn find(files: []const walk.WalkedFile, path: []const u8) ?*const walk.WalkedFile {
    for (files) |*file| if (std.mem.eql(u8, file.rel_path, path)) return file;
    return null;
}

/// The files that `file` imports outside of its tests, as paths in the repository.
fn importsOf(a: std.mem.Allocator, file: *const walk.WalkedFile) ![]const []const u8 {
    const source = try a.dupeSentinel(u8, file.bytes, 0);
    // The other rows report a file that does not parse.
    const tree = try Ast.parse(a, source, .{ .mode = .zig });
    if (tree.errors.len > 0) return &.{};
    const Walker = struct {
        a: std.mem.Allocator,
        tree: *const Ast,
        folder: []const u8,
        found: std.ArrayListUnmanaged([]const u8) = .empty,

        pub fn enter(self: *@This(), node: Ast.Node.Index) !bool {
            switch (self.tree.nodeTag(node)) {
                .test_decl => return false,
                .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
                    if (!std.mem.eql(u8, self.tree.tokenSlice(self.tree.nodeMainToken(node)), "@import")) return true;
                    var buf: [2]Ast.Node.Index = undefined;
                    const params = self.tree.builtinCallParams(&buf, node) orelse return true;
                    if (params.len == 0) return true;
                    const name = try ast.decodeStringNode(self.a, self.tree, ast.unwrapNameExpr(self.tree, params[0])) orelse return true;
                    if (walk.isZigFilename(name)) try self.found.append(self.a, try std.fs.path.resolvePosix(self.a, &.{ self.folder, name }));
                },
                else => {},
            }
            return true;
        }
    };
    var walker: Walker = .{ .a = a, .tree = &tree, .folder = std.fs.path.dirnamePosix(file.rel_path) orelse "" };
    try ast.walk(a, &tree, &walker, Walker);
    return walker.found.items;
}

test "error-path: checkRepoFiles" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn body(a: std.mem.Allocator) !void {
            const files = [_]walk.WalkedFile{
                .{ .rel_path = @constCast(BARRIERS[0].from), .bytes = @constCast("const m = @import(\"process_scope.zig\");\n") },
                .{ .rel_path = @constCast(BARRIERS[0].forbidden), .bytes = @constCast("") },
            };
            var report: root.Report = .{};
            defer report.deinit(a);
            try checkRepoFiles(a, &files, &report);
            try std.testing.expectEqual(@as(usize, 1), report.findings.items.len);
        }
    }.body, .{});
    try std.testing.expect(runs >= 5);
}

test "QPK-CMD-3: a file that lookup.zig reaches must not import process_scope.zig" {
    const a = std.testing.allocator;
    const S = "packages/quickpack/src/";
    const lookup = "const lock_reader = @import(\"lock_reader.zig\");\n";
    const uses = "const process_scope = @import(\"process_scope.zig\");\n";
    for ([_]struct { files: []const [2][]const u8, found: ?[]const u8 }{
        // Two files away.
        .{ .files = &.{ .{ S ++ "lookup.zig", lookup }, .{ S ++ "lock_reader.zig", "const m = @import(\"manifest.zig\");\n" }, .{ S ++ "manifest.zig", uses }, .{ S ++ "process_scope.zig", "" } }, .found = S ++ "manifest.zig" },
        // Inside a function, through another folder.
        .{ .files = &.{ .{ S ++ "lookup.zig", "fn f() void { _ = @import(\"../src/process_scope.zig\"); }\n" }, .{ S ++ "process_scope.zig", "" } }, .found = S ++ "lookup.zig" },
        // Only qpk reaches the file, or only a test does; two files that import each other end.
        .{ .files = &.{ .{ S ++ "lookup.zig", lookup }, .{ S ++ "lock_reader.zig", "const l = @import(\"lookup.zig\");\ntest { _ = @import(\"fetcher.zig\"); }\n" }, .{ S ++ "fetcher.zig", uses }, .{ S ++ "process_scope.zig", "" } }, .found = null },
        // A file of the row is gone.
        .{ .files = &.{.{ S ++ "lookup.zig", lookup }}, .found = S ++ "process_scope.zig" },
    }) |case| {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const files = try arena.allocator().alloc(walk.WalkedFile, case.files.len);
        for (files, case.files) |*file, from| file.* = .{ .rel_path = try arena.allocator().dupe(u8, from[0]), .bytes = try arena.allocator().dupe(u8, from[1]) };
        var report: root.Report = .{};
        defer report.deinit(a);
        try checkRepoFiles(a, files, &report);
        try std.testing.expectEqual(@as(usize, if (case.found == null) 0 else 1), report.findings.items.len);
        if (case.found) |path| {
            try std.testing.expectEqualStrings(path, report.findings.items[0].path);
            try std.testing.expectEqualStrings("QPK-CMD-3", report.findings.items[0].row_id);
        }
    }
}
