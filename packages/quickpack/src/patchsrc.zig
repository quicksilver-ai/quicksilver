// SPDX-License-Identifier: Apache-2.0
//! Single owner for reading, hashing, verifying, and resolving project-relative patch
//! and adapter source files (`lockpath` PR 2, #336, #346, #416, #682, #823).
//!
//! All callers — install (`readDeclared` for patches and the adapter `shim:`,
//! `adapter.loadOverlayFile`, `dep_manifest.bindToPackage`), verify (`main.cmdVerify`), frozen/offline preflight
//! (`resolution.preflight`, `resolution.prepare`), and `patch_command.zig` (`qpk patch add`)
//! — go through this module.
//!
//! Security invariants (Option A, matching `fsopen`'s `.typed` / `.field` split):
//! - Lexical validation runs before any filesystem call: invalid or absolute paths fail
//!   with `InvalidPatchPath` before any `stat`/`open` (closing autofs / L3 lookup leaks).
//! - Relative paths are opened via `fsopen.readAlloc(..., .field, max_bytes)`:
//!   every directory component and the leaf refuse symlinks (`PathEscape`), non-regular
//!   files such as FIFOs/devices/dirs fail fast (`NotRegular`), and files > `max_bytes`
//!   fail (`TooLarge`) rather than hashing in part.
//! - Operator-typed `--overlay` paths open raw `dirname(path)` with `.typed` so `/tmp`
//!   and symlinks in the CLI argument itself work, and read the file from that same fd.

const std = @import("std");
const fsopen = @import("fsopen");
const manifest = @import("manifest.zig");

const Allocator = std.mem.Allocator;

pub const MAX_PATCH_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_SHIM_BYTES: usize = 4 * 1024 * 1024;

pub const Error = error{
    InvalidPatchPath,
    PathEscape,
    NotFound,
    NotRegular,
    TooLarge,
    IoFailed,
    OutOfMemory,
};

pub const Result = struct {
    bytes: []u8,
    sha256: [64]u8,

    pub fn deinit(self: *Result, allocator: Allocator) void {
        allocator.free(self.bytes);
    }
};

pub const VerifyOutcome = enum {
    ok,
    invalid_path,
    mismatch,
};

pub const OpenedTypedFile = struct {
    dir: fsopen.Dir,
    bytes: []u8,

    pub fn deinit(self: *OpenedTypedFile, allocator: Allocator) void {
        self.dir.close();
        allocator.free(self.bytes);
    }
};

fn mapFsErr(err: fsopen.Error) Error {
    return switch (err) {
        fsopen.Error.OutOfMemory => Error.OutOfMemory,
        fsopen.Error.NotFound => Error.NotFound,
        fsopen.Error.TooLarge => Error.TooLarge,
        fsopen.Error.IsSymlink, fsopen.Error.PathEscape => Error.PathEscape,
        fsopen.Error.NotRegular, fsopen.Error.NotDir => Error.NotRegular,
        fsopen.Error.Changed, fsopen.Error.AccessDenied, fsopen.Error.ReadOnlyFs, fsopen.Error.NoSpace, fsopen.Error.FileSizeLimit, fsopen.Error.Io => Error.IoFailed,
    };
}

/// Splits a CLI-typed path into `(raw_dir, leaf)` without collapsing `..`.
pub fn splitRawDirLeaf(path: []const u8) Error!struct { dir: []const u8, leaf: []const u8 } {
    if (path.len == 0 or std.mem.indexOfScalar(u8, path, 0) != null) return Error.InvalidPatchPath;
    if (std.mem.lastIndexOfScalar(u8, path, '/')) |idx| {
        const leaf = path[idx + 1 ..];
        if (leaf.len == 0) return Error.InvalidPatchPath;
        return .{
            .dir = if (idx == 0) "/" else path[0..idx],
            .leaf = leaf,
        };
    }
    return .{ .dir = ".", .leaf = path };
}

/// Opens a CLI-typed file (`--overlay`) through its raw parent directory handle (`.typed`)
/// so `/abs`, `../x`, and symlinks in the typed argument resolve identically to the kernel
/// without lexical collapse, and returns both the opened parent `fsopen.Dir` handle and
/// the file bytes.
pub fn openTypedFile(
    allocator: Allocator,
    file_path: []const u8,
    max_bytes: usize,
) Error!OpenedTypedFile {
    const parts = try splitRawDirLeaf(file_path);
    var dir = fsopen.openDir(allocator, fsopen.CWD, parts.dir, .{
        .source = .typed,
        .max_bytes = 0,
    }) catch |err| return mapFsErr(err);
    errdefer dir.close();

    const bytes = fsopen.readAlloc(allocator, dir.fd, parts.leaf, .{
        .source = .typed,
        .max_bytes = max_bytes,
    }) catch |err| return mapFsErr(err);

    return .{
        .dir = dir,
        .bytes = bytes,
    };
}

/// Internal entry point with configurable size cap and an optional filesystem-access
/// counter for testing L3 and single-open invariants.
pub fn readWithMaxAndHook(
    allocator: Allocator,
    project_fd: fsopen.Fd,
    path: []const u8,
    max_bytes: usize,
    on_fs_access: ?*usize,
) Error!Result {
    if (!manifest.isSafeSubdir(path)) return Error.InvalidPatchPath;

    if (on_fs_access) |cnt| cnt.* += 1;
    const bytes = fsopen.readAlloc(allocator, project_fd, path, .{
        .source = .field,
        .max_bytes = max_bytes,
    }) catch |err| return mapFsErr(err);
    return .{
        .bytes = bytes,
        .sha256 = fsopen.sha256BytesHex(bytes),
    };
}

pub fn readWithHook(
    allocator: Allocator,
    project_fd: fsopen.Fd,
    path: []const u8,
    on_fs_access: ?*usize,
) Error!Result {
    return readWithMaxAndHook(allocator, project_fd, path, MAX_PATCH_BYTES, on_fs_access);
}

pub fn readWithMax(
    allocator: Allocator,
    project_fd: fsopen.Fd,
    path: []const u8,
    max_bytes: usize,
) Error!Result {
    return readWithMaxAndHook(allocator, project_fd, path, max_bytes, null);
}

/// `readWithMax`, but null if the folder `dir_fd` has no such file.
pub fn readOptional(allocator: Allocator, dir_fd: fsopen.Fd, path: []const u8, max_bytes: usize) Error!?Result {
    if (!manifest.isSafeSubdir(path)) return Error.InvalidPatchPath;
    const bytes = fsopen.readOptional(allocator, dir_fd, path, .{
        .source = .field,
        .max_bytes = max_bytes,
    }) catch |err| return mapFsErr(err);
    return .{ .bytes = bytes orelse return null, .sha256 = fsopen.sha256BytesHex(bytes.?) };
}

/// Reads and hashes a project-relative patch source file once through `fsopen`.
pub fn read(
    allocator: Allocator,
    project_fd: fsopen.Fd,
    path: []const u8,
) Error!Result {
    return readWithMaxAndHook(allocator, project_fd, path, MAX_PATCH_BYTES, null);
}

/// The one reader of an install for a file that `dep` names. The content of a file that a package
/// names was read from the tree of that package before; it is never looked up in the project.
pub fn readDeclared(
    allocator: Allocator,
    dep: *const manifest.DepSpec,
    path: []const u8,
    max_bytes: usize,
    declared_by_package: bool,
) Error!Result {
    if (!declared_by_package) return readWithMax(allocator, fsopen.CWD, path, max_bytes);
    // `dep_manifest.checkDeclaredByPackage` has refused a missing file with a message.
    const file = dep.findLocalFile(path) orelse return Error.InvalidPatchPath;
    if (file.bytes.len > max_bytes) return Error.TooLarge;
    return .{ .bytes = try allocator.dupe(u8, file.bytes), .sha256 = file.sha256 };
}

/// Single verification entry point for locked patches (shared by `qpk verify` and
/// frozen/offline `resolution.preflight`).
pub fn verifyLockedPatch(
    allocator: Allocator,
    project_fd: fsopen.Fd,
    path: []const u8,
    expected_sha256: []const u8,
) error{OutOfMemory}!VerifyOutcome {
    if (read(allocator, project_fd, path)) |res_val| {
        var src = res_val;
        defer src.deinit(allocator);
        return if (std.ascii.eqlIgnoreCase(expected_sha256, &src.sha256)) .ok else .mismatch;
    } else |err| return switch (err) {
        Error.OutOfMemory => error.OutOfMemory,
        Error.InvalidPatchPath => .invalid_path,
        else => .mismatch,
    };
}

/// Single L1 diagnostic emitter for every locked-patch verification failure.
/// Missing, unreadable, symlinked, oversize, and tampered patches all emit the same
/// message without leaking existence or on-disk hashes.
pub fn printMismatch(prefix: []const u8, path: []const u8) void {
    std.debug.print("{s}patch source '{s}' does not match quickpack.lock", .{
        prefix,
        path,
    });
}

test "patchsrc: lexical L3 refuses absolute and traversal paths with zero filesystem calls" {
    const a = std.testing.allocator;
    var fs_calls: usize = 0;

    // Absolute paths are refused lexically before any syscall.
    try std.testing.expectError(
        Error.InvalidPatchPath,
        readWithHook(a, fsopen.CWD, "/net/example/x.patch", &fs_calls),
    );
    try std.testing.expectEqual(@as(usize, 0), fs_calls);

    try std.testing.expectError(
        Error.InvalidPatchPath,
        readWithHook(a, fsopen.CWD, "/etc/passwd", &fs_calls),
    );
    try std.testing.expectEqual(@as(usize, 0), fs_calls);

    // Unsafe traversal path: refused lexically before any syscall.
    try std.testing.expectError(
        Error.InvalidPatchPath,
        readWithHook(a, fsopen.CWD, "../escape.patch", &fs_calls),
    );
    try std.testing.expectEqual(@as(usize, 0), fs_calls);
}

test "error-path: readDeclared, readOptional" {
    const qsgate = @import("qsgate");
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "fix.patch", .data = "one\n" });
    const own_path = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}/fix.patch", .{&tmp.sub_path});
    defer std.testing.allocator.free(own_path);
    const runs = try qsgate.run(struct {
        fn body(a: Allocator, dir_fd: fsopen.Fd, own: []const u8) !void {
            var found = (try readOptional(a, dir_fd, "fix.patch", 100)).?;
            defer found.deinit(a);
            try std.testing.expectEqual(@as(?Result, null), try readOptional(a, dir_fd, "none.patch", 100));

            var dep: manifest.DepSpec = .{ .name = try a.dupe(u8, "dep") };
            defer dep.deinit(a);
            var file = try manifest.LocalFile.init(a, "fix.patch", found.bytes);
            dep.local_files.append(a, file) catch |err| {
                file.deinit(a);
                return err;
            };
            // Of the project itself, a file is read from the current folder.
            var mine = try readDeclared(a, &dep, own, 100, false);
            defer mine.deinit(a);
            try std.testing.expectEqualStrings("one\n", mine.bytes);
            var src = try readDeclared(a, &dep, "fix.patch", 100, true);
            defer src.deinit(a);
            try std.testing.expectEqualStrings("one\n", src.bytes);
            try std.testing.expectEqualStrings(&found.sha256, &src.sha256);
            try std.testing.expectError(Error.TooLarge, readDeclared(a, &dep, "fix.patch", 2, true));
            // A file that is only in the current folder is not the package's.
            try std.testing.expectError(Error.InvalidPatchPath, readDeclared(a, &dep, "build.zig", 1 << 20, true));
        }
    }.body, .{ tmp.dir.handle, own_path });
    try std.testing.expect(runs >= 2);
}

test "patchsrc: refuses FIFO, oversize > 16 MiB, and symlinks at leaf or subdir" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const rel_root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(rel_root);
    var abs_buf: [std.posix.PATH_MAX]u8 = undefined;
    const abs_len = try std.Io.Dir.cwd().realPathFile(io, rel_root, &abs_buf);
    const abs_root = abs_buf[0..abs_len];

    var project_dir = try fsopen.openDir(a, fsopen.CWD, abs_root, .{ .source = .typed, .max_bytes = 0 });
    defer project_dir.close();

    // Regular relative patch succeeds and computes exact SHA-256.
    try tmp.dir.createDirPath(io, "patches");
    try tmp.dir.createDirPath(io, "outside");
    try tmp.dir.writeFile(io, .{ .sub_path = "patches/ok.patch", .data = "hello patch\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "outside/secret.patch", .data = "secret\n" });
    var ok_res = try read(a, project_dir.fd, "patches/ok.patch");
    defer ok_res.deinit(a);
    try std.testing.expectEqualStrings("hello patch\n", ok_res.bytes);
    try std.testing.expectEqualStrings(&fsopen.sha256BytesHex("hello patch\n"), &ok_res.sha256);

    // Leaf symlink fails with PathEscape.
    try tmp.dir.symLink(io, "ok.patch", "patches/leaf-link.patch", .{});
    try std.testing.expectError(Error.PathEscape, read(a, project_dir.fd, "patches/leaf-link.patch"));

    // Symlinked subdirectory (`sym_sub -> outside`) fails with PathEscape.
    try tmp.dir.symLink(io, "outside", "sym_sub", .{});
    try std.testing.expectError(Error.PathEscape, read(a, project_dir.fd, "sym_sub/secret.patch"));

    // Oversize file (16 MiB + 1 byte) fails with TooLarge (never hashes in part).
    const big_path = try std.fmt.allocPrint(a, "{s}/patches/big.patch", .{abs_root});
    defer a.free(big_path);
    const big_z = try a.dupeSentinel(u8, big_path, 0);
    defer a.free(big_z);
    {
        const fd = try std.posix.openatZ(fsopen.CWD, big_z.ptr, .{
            .ACCMODE = .WRONLY,
            .CREAT = true,
            .TRUNC = true,
            .CLOEXEC = true,
        }, 0o644);
        defer _ = std.c.close(fd);
        const c_trunc = struct {
            extern "c" fn ftruncate(fd: c_int, length: std.c.off_t) c_int;
        };
        try std.testing.expectEqual(@as(c_int, 0), c_trunc.ftruncate(fd, @intCast(MAX_PATCH_BYTES + 1)));
    }
    try std.testing.expectError(Error.TooLarge, read(a, project_dir.fd, "patches/big.patch"));

    // FIFO fails fast with NotRegular (verified with a 2s rescue watchdog thread).
    const fifo_path = try std.fmt.allocPrint(a, "{s}/patches/hang.fifo", .{abs_root});
    defer a.free(fifo_path);
    const fifo_z = try a.dupeSentinel(u8, fifo_path, 0);
    defer a.free(fifo_z);
    const c_fifo = struct {
        extern "c" fn mkfifo(path: [*:0]const u8, mode: std.c.mode_t) c_int;
        extern "c" fn usleep(usec: u32) c_int;
    };
    try std.testing.expectEqual(@as(c_int, 0), c_fifo.mkfifo(fifo_z.ptr, 0o600));

    var done = std.atomic.Value(bool).init(false);
    var rescued = std.atomic.Value(bool).init(false);
    const Watchdog = struct {
        fn run(path_z: [*:0]const u8, d: *std.atomic.Value(bool), r: *std.atomic.Value(bool)) void {
            var waited_ms: usize = 0;
            while (waited_ms < 2000) : (waited_ms += 20) {
                if (d.load(.acquire)) return;
                _ = c_fifo.usleep(20_000);
            }
            if (d.load(.acquire)) return;
            r.store(true, .release);
            if (std.posix.openatZ(fsopen.CWD, path_z, .{ .ACCMODE = .WRONLY, .NONBLOCK = true, .CLOEXEC = true }, 0)) |wfd| {
                _ = std.c.close(wfd);
            } else |_| {}
        }
    };
    const wt = try std.Thread.spawn(.{}, Watchdog.run, .{ fifo_z.ptr, &done, &rescued });
    const fifo_res = read(a, project_dir.fd, "patches/hang.fifo");
    done.store(true, .release);
    wt.join();
    try std.testing.expect(!rescued.load(.acquire));
    try std.testing.expectError(Error.NotRegular, fifo_res);
}
