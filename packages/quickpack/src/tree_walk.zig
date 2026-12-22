// SPDX-License-Identifier: Apache-2.0
//! Single no-follow tree enumerator for the quickpack license gate (`license-gate` rev 3).
//!
//! Invariant 1: Every entry in a checked tree is yielded with its kind and depth.
//! Any entry that cannot be opened, statted, or listed is yielded as `.unreadable`
//! with its error — never dropped. Depth limit is `MAX_DEPTH` (64).
//!
//! All filesystem operations go strictly through `fsopen` with no symlink following.

const std = @import("std");
const fsopen = @import("fsopen");

const Allocator = std.mem.Allocator;

pub const MAX_DEPTH: usize = 64;

pub const Kind = enum {
    file,
    directory,
    sym_link,
    special,
    unreadable,
};

pub const Entry = struct {
    parent_fd: fsopen.Fd,
    name: []const u8,
    rel_path: []const u8,
    kind: Kind,
    depth: usize,
    stat: ?fsopen.Stat = null,
    err: ?anyerror = null,
};

pub const Action = enum {
    descend,
    skip_children,
};

pub const WalkResult = struct {
    yielded: usize = 0,
};

fn mapKind(k: fsopen.Kind) Kind {
    return switch (k) {
        .file => .file,
        .directory => .directory,
        .symlink => .sym_link,
        .other => .special,
    };
}

const CollectedEntry = struct {
    name: []u8,
    kind: Kind,
    stat: fsopen.Stat,
};

fn collectedLessThan(_: void, a: CollectedEntry, b: CollectedEntry) bool {
    return std.mem.lessThan(u8, a.name, b.name);
}

pub fn walk(allocator: Allocator, root_fd: fsopen.Fd, visitor: anytype) Allocator.Error!WalkResult {
    var result: WalkResult = .{};
    try walkDir(allocator, root_fd, "", 0, visitor, &result);
    return result;
}

fn walkDir(
    allocator: Allocator,
    dir_fd: fsopen.Fd,
    prefix: []const u8,
    depth: usize,
    visitor: anytype,
    result: *WalkResult,
) Allocator.Error!void {
    const dir_rel: []const u8 = if (prefix.len == 0) "." else prefix;
    const dir_name: []const u8 = if (prefix.len == 0) "." else std.fs.path.basename(prefix);

    var it = fsopen.iterate(allocator, dir_fd) catch |err| {
        if (err == fsopen.Error.OutOfMemory) return error.OutOfMemory;
        result.yielded += 1;
        _ = try visitor.visit(.{
            .parent_fd = dir_fd,
            .name = dir_name,
            .rel_path = dir_rel,
            .kind = .unreadable,
            .depth = depth,
            .err = err,
        });
        return;
    };

    var entries: std.ArrayListUnmanaged(CollectedEntry) = .empty;
    defer {
        for (entries.items) |e| allocator.free(e.name);
        entries.deinit(allocator);
    }

    var iter_err: ?anyerror = null;
    {
        defer it.deinit();
        while (true) {
            const next_opt = it.next() catch |err| {
                if (err == fsopen.Error.OutOfMemory) return error.OutOfMemory;
                iter_err = err;
                break;
            };
            const ent = next_opt orelse break;
            const name_dup = try allocator.dupe(u8, ent.name);
            errdefer allocator.free(name_dup);
            try entries.append(allocator, .{
                .name = name_dup,
                .kind = mapKind(ent.kind),
                .stat = ent.stat,
            });
        }
    }

    std.mem.sort(CollectedEntry, entries.items, {}, collectedLessThan);

    if (iter_err) |err| {
        result.yielded += 1;
        _ = try visitor.visit(.{
            .parent_fd = dir_fd,
            .name = dir_name,
            .rel_path = dir_rel,
            .kind = .unreadable,
            .depth = depth,
            .err = err,
        });
    }

    for (entries.items) |ent| {
        const child_rel = if (prefix.len == 0)
            try allocator.dupe(u8, ent.name)
        else
            try std.fmt.allocPrint(allocator, "{s}/{s}", .{ prefix, ent.name });
        defer allocator.free(child_rel);

        if (ent.kind == .directory) {
            const sub_depth = depth + 1;
            result.yielded += 1;
            const action = try visitor.visit(.{
                .parent_fd = dir_fd,
                .name = ent.name,
                .rel_path = child_rel,
                .kind = .directory,
                .depth = sub_depth,
                .stat = ent.stat,
            });
            if (action == .descend and sub_depth <= MAX_DEPTH) {
                var sub = fsopen.openDirBeneath(allocator, dir_fd, ent.name) catch |err| {
                    if (err == fsopen.Error.OutOfMemory) return error.OutOfMemory;
                    result.yielded += 1;
                    _ = try visitor.visit(.{
                        .parent_fd = dir_fd,
                        .name = ent.name,
                        .rel_path = child_rel,
                        .kind = .unreadable,
                        .depth = sub_depth,
                        .stat = ent.stat,
                        .err = err,
                    });
                    continue;
                };
                defer sub.close();
                try walkDir(allocator, sub.fd, child_rel, sub_depth, visitor, result);
            }
        } else {
            result.yielded += 1;
            _ = try visitor.visit(.{
                .parent_fd = dir_fd,
                .name = ent.name,
                .rel_path = child_rel,
                .kind = ent.kind,
                .depth = depth,
                .stat = ent.stat,
            });
        }
    }
}

test "error-path: walk" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "sub");
    try tmp.dir.writeFile(io, .{ .sub_path = "root.txt", .data = "hello\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "sub/nested.txt", .data = "world\n" });

    const root = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(root);
    var dir_h = try fsopen.openDir(gpa, fsopen.CWD, root, .{ .source = .typed, .max_bytes = 0 });
    defer dir_h.close();

    const Counter = struct {
        seen: usize = 0,
        pub fn visit(self: *@This(), _: Entry) Allocator.Error!Action {
            self.seen += 1;
            return .descend;
        }
    };
    {
        var c: Counter = .{};
        const res = try walk(gpa, dir_h.fd, &c);
        try std.testing.expectEqual(@as(usize, 3), res.yielded);
        try std.testing.expectEqual(@as(usize, 3), c.seen);
    }

    const runs = try qsgate.run(struct {
        fn runWalk(a: Allocator, root_fd: fsopen.Fd) !void {
            var c: Counter = .{};
            _ = try walk(a, root_fd, &c);
        }
    }.runWalk, .{dir_h.fd});
    try std.testing.expect(runs >= 2);
}
