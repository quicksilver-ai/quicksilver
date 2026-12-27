// SPDX-License-Identifier: Apache-2.0
//! Single owner of the small settings files that `qpk` keeps for a user: `config.yaml`,
//! `qpk-config.yaml` and `allowed_signers`.
//!
//! Two commands can change one file at the same time. So a write exists only on `Update`, which
//! holds an exclusive lock from before the read until after the write. The lock file is
//! `.<name>.lock` in the same folder. A reader needs no lock, because a write replaces the file.

const std = @import("std");
const fsopen = @import("fsopen");
const qsgate = @import("qsgate");

const Allocator = std.mem.Allocator;

pub const Error = error{ OutOfMemory, IoFailed };

fn mapErr(err: fsopen.Error) Error {
    return if (err == error.OutOfMemory) error.OutOfMemory else error.IoFailed;
}

/// The text of the file, or null when the file or its folder does not exist.
pub fn readAlloc(a: Allocator, dir_path: []const u8, name: []const u8, max_bytes: usize) Error!?[]u8 {
    var dir = (fsopen.openDirOptional(a, fsopen.CWD, dir_path, .{
        .source = .home_config,
        .max_bytes = 0,
    }) catch |err| return mapErr(err)) orelse return null;
    defer dir.close();
    return fsopen.readOptional(a, dir.fd, name, .{ .source = .project, .max_bytes = max_bytes }) catch |err| return mapErr(err);
}

pub const Update = struct {
    dir: fsopen.Dir,
    lock: fsopen.FileLock,
    name: []const u8,

    /// Makes the folder if it is missing, then waits for the lock. `name` must outlive the update.
    pub fn begin(a: Allocator, dir_path: []const u8, name: []const u8) Error!Update {
        var dir = fsopen.ensureDirLeafNoFollow(a, dir_path) catch |err| return mapErr(err);
        errdefer dir.close();
        const lock_name = try std.fmt.allocPrint(a, ".{s}.lock", .{name});
        defer a.free(lock_name);
        const lock = (fsopen.openAndLockAt(a, dir.fd, lock_name, .exclusive) catch |err| return mapErr(err)) orelse
            return error.IoFailed;
        return .{ .dir = dir, .lock = lock, .name = name };
    }

    pub fn read(self: *const Update, a: Allocator, max_bytes: usize) Error!?[]u8 {
        return fsopen.readOptional(a, self.dir.fd, self.name, .{ .source = .project, .max_bytes = max_bytes }) catch |err| return mapErr(err);
    }

    pub fn write(self: *const Update, a: Allocator, text: []const u8) Error!void {
        fsopen.replaceFile(a, self.dir.fd, self.name, text, .{ .source = .project, .max_bytes = 0 }) catch |err| return mapErr(err);
    }

    pub fn end(self: *Update) void {
        self.lock.release();
        self.dir.close();
    }
};

test "error-path: readAlloc, Update.begin, Update.read, Update.write" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/qpk", .{&tmp.sub_path});
    defer a.free(dir);
    try std.testing.expect((try readAlloc(a, dir, "settings", 64)) == null);

    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, dir_path: []const u8) !void {
            var up = try Update.begin(alloc, dir_path, "settings");
            defer up.end();
            if (try up.read(alloc, 64)) |old| alloc.free(old);
            try up.write(alloc, "new\n");
            const text = (try readAlloc(alloc, dir_path, "settings", 64)).?;
            defer alloc.free(text);
            if (!std.mem.eql(u8, text, "new\n")) return error.TestUnexpectedResult;
        }
    }.body, .{dir});
    try std.testing.expect(runs >= 4);
    try std.testing.expectError(error.IoFailed, readAlloc(a, dir, "settings", 2));
}
