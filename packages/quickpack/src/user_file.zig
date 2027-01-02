// SPDX-License-Identifier: Apache-2.0
//! Single owner of the small settings files that `qpk` keeps for a user: `config.yaml`,
//! `qpk-config.yaml`, `allowed_signers` and `revoked_keys`.
//!
//! Two commands can change one file at the same time. So a write exists only on `Update`, which
//! holds an exclusive lock from before the read until after the write. The lock file is
//! `.<name>.lock` in the same folder. A reader needs no lock, because a write replaces the file.

const std = @import("std");
const fsopen = @import("fsopen");
const qsgate = @import("qsgate");

const Allocator = std.mem.Allocator;

pub const Error = error{ OutOfMemory, IoFailed };

/// What the check of a write returns if the reader of the file refuses the new text or reads something else.
pub const CheckError = error{ OutOfMemory, ReadsDifferently };

pub const WriteError = Error || CheckError || error{TooLarge};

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
    max_bytes: usize,

    /// Makes the folder if it is missing, then waits for the lock. `name` must outlive the update.
    /// `max_bytes` is the limit for the old text and for the new one.
    pub fn begin(a: Allocator, dir_path: []const u8, name: []const u8, max_bytes: usize) Error!Update {
        var dir = fsopen.ensureDirLeafNoFollow(a, dir_path) catch |err| return mapErr(err);
        errdefer dir.close();
        const lock_name = try std.fmt.allocPrint(a, ".{s}.lock", .{name});
        defer a.free(lock_name);
        const lock = (fsopen.openAndLockAt(a, dir.fd, lock_name, .exclusive) catch |err| return mapErr(err)) orelse
            return error.IoFailed;
        return .{ .dir = dir, .lock = lock, .name = name, .max_bytes = max_bytes };
    }

    pub fn read(self: *const Update, a: Allocator) Error!?[]u8 {
        return fsopen.readOptional(a, self.dir.fd, self.name, .{ .source = .project, .max_bytes = self.max_bytes }) catch |err| return mapErr(err);
    }

    /// Replaces the file, if `check.verify(a, text)` reads back from `text` what the caller meant
    /// (`fsopen.replaceVerifiedFile`). After an error of the check or `TooLarge` the old file is unchanged.
    pub fn write(self: *const Update, a: Allocator, text: []const u8, check: anytype) WriteError!void {
        fsopen.replaceVerifiedFile(a, self.dir.fd, self.name, text, .{ .source = .project, .max_bytes = self.max_bytes }, check) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.ReadsDifferently => error.ReadsDifferently,
            error.TooLarge => error.TooLarge,
            else => error.IoFailed,
        };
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

    const Want = struct {
        text: []const u8,
        pub fn verify(self: @This(), _: Allocator, text: []const u8) CheckError!void {
            if (!std.mem.eql(u8, self.text, text)) return error.ReadsDifferently;
        }
    };
    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, dir_path: []const u8) !void {
            var up = try Update.begin(alloc, dir_path, "settings", 64);
            defer up.end();
            if (try up.read(alloc)) |old| alloc.free(old);
            try up.write(alloc, "new\n", Want{ .text = "new\n" });
            const text = (try readAlloc(alloc, dir_path, "settings", 64)).?;
            defer alloc.free(text);
            if (!std.mem.eql(u8, text, "new\n")) return error.TestUnexpectedResult;
        }
    }.body, .{dir});
    try std.testing.expect(runs >= 4);
    try std.testing.expectError(error.IoFailed, readAlloc(a, dir, "settings", 2));

    // A refused write leaves the old file.
    var up = try Update.begin(a, dir, "settings", 8);
    defer up.end();
    try std.testing.expectError(error.ReadsDifferently, up.write(a, "other\n", Want{ .text = "new\n" }));
    try std.testing.expectError(error.TooLarge, up.write(a, "nine byte", Want{ .text = "nine byte" }));
    const kept = (try up.read(a)).?;
    defer a.free(kept);
    try std.testing.expectEqualStrings("new\n", kept);
}
