// SPDX-License-Identifier: Apache-2.0
//! One package gives one tree on every machine (#2033).
//!
//! Many file systems, the macOS default among them, treat `Foo` and `foo` as one name. Two paths
//! of a package that differ only so would be one file there and two files elsewhere. `PathSet`
//! refuses such a pair on every machine. It folds ASCII letters only: for other letters
//! `checkUnpacked` compares the number of paths, so that pair is refused where the disk joins it.

const std = @import("std");
const manifest = @import("manifest.zig");
const store = @import("store.zig");
const tree_walk = @import("tree_walk.zig");

const Allocator = std.mem.Allocator;

pub const Error = Allocator.Error || error{ PathEscape, IoFailed };

/// The paths of one package, with all their parent folders. The caller keeps the text of each path.
pub const PathSet = struct {
    by_folded: std.StringHashMapUnmanaged([]const u8) = .empty,
    folded_text: std.heap.ArenaAllocator,

    pub fn init(a: Allocator) PathSet {
        return .{ .folded_text = .init(a) };
    }

    pub fn deinit(self: *PathSet) void {
        self.by_folded.deinit(self.folded_text.child_allocator);
        self.folded_text.deinit();
    }

    pub fn count(self: *const PathSet) usize {
        return self.by_folded.count();
    }

    /// Adds `path` and its parent folders. Refuses a path that is another name for one in the set.
    pub fn add(self: *PathSet, path: []const u8) Error!void {
        const folded = for (path) |c| {
            if (std.ascii.isUpper(c)) break try std.ascii.allocLowerString(self.folded_text.allocator(), path);
        } else path;
        var end = path.len;
        while (true) {
            const got = try self.by_folded.getOrPut(self.folded_text.child_allocator, folded[0..end]);
            if (got.found_existing) {
                if (std.mem.eql(u8, got.value_ptr.*, path[0..end])) return;
                std.debug.print(
                    "qpk: refusing a package that holds both '{f}' and '{f}': on many disks, such as the default of a Mac, these are one name\n",
                    .{ manifest.ScreenText{ .text = got.value_ptr.* }, manifest.ScreenText{ .text = path[0..end] } },
                );
                return error.PathEscape;
            }
            got.value_ptr.* = path[0..end];
            end = std.mem.lastIndexOfScalar(u8, path[0..end], '/') orelse return;
        }
    }
};

/// Whether a disk that ignores case can put `name` at `path`, inside it, or in place of a folder
/// above it.
pub fn touches(name: []const u8, path: []const u8) bool {
    const n = @min(name.len, path.len);
    if (!std.ascii.eqlIgnoreCase(name[0..n], path[0..n])) return false;
    if (name.len == path.len) return true;
    return (if (name.len > n) name[n] else path[n]) == '/';
}

/// `files`: an unpacked archive, or single downloads.
pub const Source = enum { files, checkout };

const Counter = struct {
    source: Source,
    paths: usize = 0,
    unreadable: bool = false,

    pub fn visit(self: *Counter, entry: tree_walk.Entry) Allocator.Error!tree_walk.Action {
        if (entry.kind == .unreadable) self.unreadable = true;
        // The repository data of a checkout is no part of the package.
        if (self.source == .checkout and std.mem.eql(u8, entry.rel_path, ".git")) return .skip_children;
        self.paths += 1;
        return .descend;
    }
};

/// Refuses the folder `dir_path` unless it holds exactly as many paths as `listed`.
pub fn checkUnpacked(a: Allocator, dir_path: []const u8, source: Source, listed: usize) Error!void {
    var dir = store.Dir.openPath(a, dir_path) catch return error.IoFailed;
    defer dir.close();
    var counter: Counter = .{ .source = source };
    _ = try tree_walk.walk(a, dir.fd, &counter);
    if (counter.unreadable) return error.IoFailed;
    if (counter.paths == listed) return;
    std.debug.print(
        "qpk: refusing a package that lists {d} files and folders, but {d} are on the disk: this disk treats some of its names as one\n",
        .{ listed, counter.paths },
    );
    return error.PathEscape;
}

test "touches: the path itself, its content and its parent folders, in any case" {
    for ([_][]const u8{ "Lib/sub", "lib/SUB", "lib/sub/a", "Lib/Sub/b/c", "LIB" }) |name| {
        try std.testing.expect(touches(name, "Lib/sub"));
    }
    for ([_][]const u8{ "Lib/subs", "Lib/su", "Lib/other", "Li", "Lib2/sub", "sub" }) |name| {
        try std.testing.expect(!touches(name, "Lib/sub"));
    }
}

test "error-path: PathSet.add, checkUnpacked" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const Case = struct { paths: []const []const u8, joined: bool, count: usize = 0 };
    for ([_]Case{
        .{ .paths = &.{ "p/Foo", "p/foo" }, .joined = true },
        .{ .paths = &.{ "p/A", "p/a/b" }, .joined = true },
        .{ .paths = &.{ "p/a/b", "p/A" }, .joined = true },
        .{ .paths = &.{ "Src/a", "src/b" }, .joined = true },
        .{ .paths = &.{ "p/Foo", "q/foo", "p/Foo", "p" }, .joined = false, .count = 4 },
        .{ .paths = &.{ "p/a/b/c", "p/a/B2" }, .joined = false, .count = 5 },
    }) |case| {
        var set: PathSet = .init(gpa);
        defer set.deinit();
        const refused = for (case.paths) |p| {
            set.add(p) catch |err| {
                try std.testing.expectEqual(error.PathEscape, err);
                break true;
            };
        } else false;
        try std.testing.expectEqual(case.joined, refused);
        if (!refused) try std.testing.expectEqual(case.count, set.count());
    }

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "p/A");
    try tmp.dir.createDirPath(io, ".git/objects");
    try tmp.dir.writeFile(io, .{ .sub_path = "p/A/x", .data = "1" });
    const root = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(root);
    try std.testing.expectError(error.PathEscape, checkUnpacked(gpa, root, .checkout, 4));
    try checkUnpacked(gpa, root, .files, 5);
    try std.testing.expectError(error.IoFailed, checkUnpacked(gpa, "no/such/folder", .files, 0));

    const runs = try qsgate.run(struct {
        fn body(a: Allocator, dir_path: []const u8) !void {
            var set: PathSet = .init(a);
            defer set.deinit();
            try set.add("p/A/x");
            try checkUnpacked(a, dir_path, .checkout, set.count());
        }
    }.body, .{root});
    try std.testing.expect(runs >= 2);
}
