// SPDX-License-Identifier: Apache-2.0
//! The `--group <name> <folder> <file>...` arguments of the kernel generators (`metal-flatten`, `qs-fusion-gen`).

const std = @import("std");

/// A file of a kernel group. All fields point into the arguments.
pub const GroupFile = struct {
    group: []const u8,
    /// Path inside the folder of the group's package, for example `kernels/map_core.qkh.hpp`.
    rel_path: []const u8,
    path: []const u8,
};

pub const Error = error{ IncompleteGroup, FileWithoutGroup, FileOutsideGroup, NoGroupFiles } || std.mem.Allocator.Error;

/// The caller frees the slice.
pub fn parse(allocator: std.mem.Allocator, args: []const []const u8) Error![]GroupFile {
    var files: std.ArrayList(GroupFile) = .empty;
    errdefer files.deinit(allocator);
    var group: ?struct { name: []const u8, folder: []const u8 } = null;
    var i: usize = 0;
    while (i < args.len) {
        if (std.mem.eql(u8, args[i], "--group")) {
            if (args.len - i < 3 or args[i + 1].len == 0) return error.IncompleteGroup;
            group = .{ .name = args[i + 1], .folder = args[i + 2] };
            i += 3;
            continue;
        }
        const g = group orelse return error.FileWithoutGroup;
        try files.append(allocator, .{
            .group = g.name,
            .rel_path = pathInside(g.folder, args[i]) orelse return error.FileOutsideGroup,
            .path = args[i],
        });
        i += 1;
    }
    if (files.items.len == 0) return error.NoGroupFiles;
    return files.toOwnedSlice(allocator);
}

fn pathInside(folder: []const u8, path: []const u8) ?[]const u8 {
    var dir = std.mem.trimEnd(u8, folder, "/");
    while (std.mem.endsWith(u8, dir, "/.")) dir = std.mem.trimEnd(u8, dir[0 .. dir.len - "/.".len], "/");
    // For a package built from its own folder, Zig writes `./.` and `./kernels/...`.
    const rel = if (std.mem.eql(u8, dir, "."))
        (if (std.mem.startsWith(u8, path, "./")) path["./".len..] else path)
    else if (dir.len > 0 and std.mem.startsWith(u8, path, dir) and path.len > dir.len and path[dir.len] == '/')
        path[dir.len + 1 ..]
    else
        return null;
    var parts = std.mem.splitScalar(u8, rel, '/');
    while (parts.next()) |part| {
        if (part.len == 0 or std.mem.eql(u8, part, ".") or std.mem.eql(u8, part, "..")) return null;
    }
    return rel;
}

test "group files: several groups, folders with and without a trailing dot" {
    const a = std.testing.allocator;
    const files = try parse(a, &.{
        "--group", "ops",    "packages/quickgroup-ops", "packages/quickgroup-ops/kernels/a.qkh.hpp",
        "--group", "fusion", "/store/libs/f/.",     "/store/libs/f/kernels/gfx1151/b.s",
        "--group", "elem",   ".",                   "kernels/c.metal",
        "--group", "nax",    "./.",                 "./kernels/d.metal",
    });
    defer a.free(files);
    const want = [_][2][]const u8{
        .{ "ops", "kernels/a.qkh.hpp" },
        .{ "fusion", "kernels/gfx1151/b.s" },
        .{ "elem", "kernels/c.metal" },
        .{ "nax", "kernels/d.metal" },
    };
    try std.testing.expectEqual(want.len, files.len);
    for (want, files) |w, got| {
        try std.testing.expectEqualStrings(w[0], got.group);
        try std.testing.expectEqualStrings(w[1], got.rel_path);
    }
}

test "group files: refuses a file without a group or outside its folder" {
    const a = std.testing.allocator;
    try std.testing.expectError(error.NoGroupFiles, parse(a, &.{}));
    try std.testing.expectError(error.NoGroupFiles, parse(a, &.{ "--group", "ops", "g/ops" }));
    try std.testing.expectError(error.IncompleteGroup, parse(a, &.{ "--group", "ops" }));
    try std.testing.expectError(error.FileWithoutGroup, parse(a, &.{"g/ops/kernels/a.metal"}));
    for ([_][]const u8{ "g/ops2/kernels/a.metal", "g/ops", "g/ops/", "g/ops/../fusion/a.metal", "g/ops//a.metal" }) |path| {
        try std.testing.expectError(error.FileOutsideGroup, parse(a, &.{ "--group", "ops", "g/ops", path }));
    }
    for ([_][]const u8{ "/kernels/a.metal", "./../a.metal", "././a.metal" }) |path| {
        try std.testing.expectError(error.FileOutsideGroup, parse(a, &.{ "--group", "ops", ".", path }));
    }
}

test "group files: no leak when memory runs out" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, struct {
        fn run(a: std.mem.Allocator) !void {
            a.free(try parse(a, &.{ "--group", "ops", "ops", "ops/kernels/a.metal", "ops/kernels/b.metal" }));
        }
    }.run, .{});
}
