// SPDX-License-Identifier: Apache-2.0
//! Single owner for opening, listing, creating, hashing, mapping, and atomically
//! replacing named filesystem paths across Quicksilver (`fileopen` design rev 2.1).
//!
//! Leaf package: imports only `std`, `builtin`, and libc.
//!
//! Invariant:
//! - Never blocks on open (`O_NONBLOCK | O_NOCTTY | O_CLOEXEC`, pre-stat before open,
//!   post-open `fstat` dev/ino verification, clears `O_NONBLOCK` before returning `File`).
//! - Never silently truncates whole-file reads (`readAlloc` / `readFdAlloc` read up to
//!   `max_bytes + 1` and return `Error.TooLarge` on overflow).
//! - Link policy is determined strictly by the required `Policy.source` (no defaults):
//!   - `.typed`, `.home_config`: follow intermediate directories and leaf symlinks.
//!   - `.project`, `.field`, `.walk`: relative only (no leading `/`, no `..`), refuse
//!     any symlink at any directory component or leaf (`Error.IsSymlink`).
//!   - `.entry`: single safe path component (`isSafePathComponent`), leaf may be a symlink.

const std = @import("std");
const builtin = @import("builtin");

const Allocator = std.mem.Allocator;

pub const macho = @import("qs_macho.zig");

pub const Fd= std.posix.fd_t;
pub const CWD: Fd = std.posix.AT.FDCWD;

pub const Error = error{
    NotFound,
    NotDir,
    IsSymlink,
    PathEscape,
    NotRegular,
    Changed,
    TooLarge,
    FileSizeLimit,
    AccessDenied,
    ReadOnlyFs,
    NoSpace,
    Io,
    OutOfMemory,
};

pub const StorageBlock = enum {
    read_only,
    no_space,
};

pub fn StorageOutcome(comptime T: type) type {
    return union(enum) {
        ok: T,
        blocked: StorageBlock,
    };
}

/// Classifies ONLY read-only (`EROFS`) or out-of-space/quota (`ENOSPC`/`EDQUOT`)
/// filesystem errors. Never matches `Error.AccessDenied` — permission errors on a
/// writable disk are user errors, not an unwritable filesystem (#1628).
pub fn classifyUnwritableFs(err: Error) ?StorageBlock {
    return switch (err) {
        Error.ReadOnlyFs => .read_only,
        Error.NoSpace => .no_space,
        else => null,
    };
}

/// Returns true ONLY for read-only (`EROFS`) or out-of-space/quota (`ENOSPC`/`EDQUOT`)
/// filesystem errors. Never matches `Error.AccessDenied` (#1628).
pub fn isUnwritableFs(err: Error) bool {
    return classifyUnwritableFs(err) != null;
}

/// Single owner for optional/best-effort filesystem operations (#1628): converts
/// `Error.ReadOnlyFs` / `Error.NoSpace` into `.blocked` while propagating every other
/// error (`AccessDenied`, `OutOfMemory`, `PathEscape`, `Io`, etc.) unchanged.
pub fn classifyStorageResult(comptime T: type, res: Error!T) Error!StorageOutcome(T) {
    if (res) |val| return .{ .ok = val } else |err| {
        if (classifyUnwritableFs(err)) |sb| return .{ .blocked = sb };
        return err;
    }
}

pub const Source = enum {
    /// CLI argument, environment variable, or C ABI argument.
    typed,
    /// Implicit project path (`quickpack.yaml`, `quickpack.lock`, `./quickdevice.yaml`, `.qpk-history/*`, `.quickpack/*`, `.agents/...`).
    project,
    /// Relative path read from file contents (manifest `adapter:`, journal `prior=`/`stage=`, lock patch paths).
    field,
    /// Single path component below a `.typed` directory (model shard, `QUICKSILVER_BACKEND_PATH` entry).
    entry,
    /// Entry discovered by directory iteration (store, package tree, scan target, `.quickpack/backends`).
    walk,
    /// User home configuration (`~/.quickdevice/device.yaml`).
    home_config,
    /// CLI output file path: follows parent directories like `.typed`, refuses symlink leaf (`Error.IsSymlink`).
    output,
};

/// Required open/write policy. Neither field has a default so every call site states its
/// path source and byte bound explicitly.
pub const Policy = struct {
    source: Source,
    max_bytes: usize,
};

pub const Kind = enum {
    file,
    directory,
    symlink,
    other,
};

pub const Expect = enum {
    file,
    directory,
};

pub const Stat = struct {
    kind: Kind,
    size: u64,
    dev: u64,
    ino: u64,
    mode: u32,
    uid: u32 = 0,
};

pub const File = struct {
    fd: Fd,
    size: u64,
    mode: u32,

    pub fn close(self: *File) void {
        _ = std.c.close(self.fd);
    }
};

pub const Dir = struct {
    fd: Fd,

    pub fn close(self: *Dir) void {
        _ = std.c.close(self.fd);
    }
};

pub const MadviseError = error{
    Overflow,
    MadviseFailed,
};

pub const AlignedRange = struct {
    start: usize,
    len: usize,
};

/// Compute the page-aligned byte range for `madvise`:
/// - `inward = false` (`MADV_WILLNEED`): outward page-alignment covering all touched pages.
/// - `inward = true` (`MADV_DONTNEED`): strictly inward page-alignment so adjacent allocations
///   sharing boundary pages are never evicted or zeroed (`null` when no full page fits inside).
pub fn computeMadviseRange(raw_start: usize, len: usize, page_sz: usize, inward: bool) MadviseError!?AlignedRange {
    if (len == 0) return null;
    std.debug.assert(page_sz > 0 and std.math.isPowerOfTwo(page_sz));
    const raw_end = std.math.add(usize, raw_start, len) catch return error.Overflow;

    if (inward) {
        if (raw_start > std.math.maxInt(usize) - (page_sz - 1)) return null;
        const start = std.mem.alignForward(usize, raw_start, page_sz);
        const end = std.mem.alignBackward(usize, raw_end, page_sz);
        if (start >= end) return null;
        return .{ .start = start, .len = end - start };
    } else {
        const start = std.mem.alignBackward(usize, raw_start, page_sz);
        if (start == 0) return error.MadviseFailed;
        if (raw_end > std.math.maxInt(usize) - (page_sz - 1)) return error.Overflow;
        const end = std.mem.alignForward(usize, raw_end, page_sz);
        return .{ .start = start, .len = end - start };
    }
}

fn issueMadvise(base_ptr: [*]const u8, offset: usize, len: usize, advice: u32) MadviseError!void {
    if (len == 0) return;

    const page_sz = std.heap.pageSize();
    const raw_start = std.math.add(usize, @intFromPtr(base_ptr), offset) catch return error.Overflow;
    const inward = (advice == std.posix.MADV.DONTNEED);
    const range = (try computeMadviseRange(raw_start, len, page_sz, inward)) orelse return;
    if (range.start == 0) return error.MadviseFailed;

    const aligned_ptr: [*]align(std.heap.page_size_min) u8 = @ptrFromInt(range.start);
    std.posix.madvise(aligned_ptr, range.len, advice) catch return error.MadviseFailed;
}

/// Issue an outward page-aligned `MADV_WILLNEED` hint for `[base_ptr + offset, base_ptr + offset + len)`.
/// Safe no-op when `len == 0`.
pub fn adviseWillNeed(base_ptr: [*]const u8, offset: usize, len: usize) MadviseError!void {
    return issueMadvise(base_ptr, offset, len, std.posix.MADV.WILLNEED);
}

/// Issue a strictly inward page-aligned `MADV_DONTNEED` hint for `[base_ptr + offset, base_ptr + offset + len)`.
/// Boundary pages shared with adjacent mappings are never touched. Safe no-op when `len == 0`
/// or when no full OS page fits strictly inside the range.
pub fn adviseDontNeed(base_ptr: [*]const u8, offset: usize, len: usize) MadviseError!void {
    return issueMadvise(base_ptr, offset, len, std.posix.MADV.DONTNEED);
}

pub const MappedFile = struct {
    data: []align(std.heap.page_size_min) const u8,

    pub fn adviseWillNeed(self: *const MappedFile) void {
        if (self.data.len > 0) {
            issueMadvise(self.data.ptr, 0, self.data.len, std.posix.MADV.WILLNEED) catch {};
        }
    }

    pub fn close(self: *MappedFile) void {
        if (self.data.len > 0) {
            std.posix.munmap(self.data);
        }
        self.data = &.{};
    }
};

pub const Entry = struct {
    name: []const u8,
    kind: Kind,
    stat: Stat,
};

pub const SyncMethod = enum {
    fullfsync,
    fsync,
};

const c_sys = struct {
    extern "c" fn fcntl(fd: c_int, cmd: c_int, ...) c_int;
    extern "c" fn flock(fd: c_int, operation: c_int) c_int;
    extern "c" fn fsync(fd: c_int) c_int;
    extern "c" fn fchmod(fd: c_int, mode: std.c.mode_t) c_int;
    extern "c" fn fchmodat(dirfd: c_int, pathname: [*:0]const u8, mode: std.c.mode_t, flags: c_int) c_int;
    extern "c" fn fchdir(fd: c_int) c_int;
    extern "c" fn faccessat(dirfd: c_int, pathname: [*:0]const u8, mode: c_int, flags: c_int) c_int;
    extern "c" fn mkdirat(dirfd: c_int, pathname: [*:0]const u8, mode: std.c.mode_t) c_int;
    extern "c" fn renameat(olddirfd: c_int, oldpath: [*:0]const u8, newdirfd: c_int, newpath: [*:0]const u8) c_int;
    extern "c" fn mkdtemp(template: [*:0]u8) ?[*:0]u8;
    extern "c" fn symlinkat(target: [*:0]const u8, newdirfd: c_int, linkpath: [*:0]const u8) c_int;
    extern "c" fn unlinkat(dirfd: c_int, pathname: [*:0]const u8, flags: c_int) c_int;
    extern "c" fn umask(mask: std.c.mode_t) std.c.mode_t;
    extern "c" fn getpid() c_int;
};

const darwin_sys = if (builtin.os.tag == .macos) struct {
    extern "c" fn renameatx_np(fromfd: c_int, from: [*:0]const u8, tofd: c_int, to: [*:0]const u8, flags: c_uint) c_int;
    extern "c" fn clonefileat(src_dirfd: c_int, src: [*:0]const u8, dst_dirfd: c_int, dst: [*:0]const u8, flags: c_uint) c_int;
    const RENAME_SWAP: c_uint = 2;
    const RENAME_EXCL: c_uint = 4;
    const CLONE_NOFOLLOW: c_uint = 1;
} else struct {};

const LOCK_SH: c_int = 1;
const LOCK_EX: c_int = 2;
const LOCK_NB: c_int = 4;
const LOCK_UN: c_int = 8;
const LINUX_RENAME_NOREPLACE: usize = 1;
const LINUX_RENAME_EXCHANGE: usize = 2;
const LINUX_FICLONE: usize = 0x40049409;
/// A package may have 64 levels of folders; its digest refuses more. The walks here can start some
/// folders above a package, at a store entry, a store or a history slot, so they allow more levels.
const MAX_TREE_DEPTH: usize = 64 + 8;

const AT_REMOVEDIR: c_int = if (builtin.os.tag == .linux) std.os.linux.AT.REMOVEDIR else std.c.AT.REMOVEDIR;

const DARWIN_F_FULLFSYNC: c_int = 51;
var g_tmp_seq: std.atomic.Value(u64) = .init(1);

/// Tests only: runs before each flush of a file or folder. An error makes that flush fail.
/// `reaches_drive`: the flush also writes everything that was flushed before it to the drive.
pub var test_flush_hook: ?*const fn (fd: Fd, reaches_drive: bool) Error!void = null;
/// Tests only: runs before each rename or exchange.
pub var test_move_hook: ?*const fn (from_dir: Fd, from: [:0]const u8, to: [:0]const u8) void = null;

fn aboutToFlush(fd: Fd, reaches_drive: bool) Error!void {
    if (builtin.is_test) if (test_flush_hook) |hook| try hook(fd, reaches_drive);
}

fn aboutToMove(from_dir: Fd, from: [:0]const u8, to: [:0]const u8) void {
    if (builtin.is_test) if (test_move_hook) |hook| hook(from_dir, from, to);
}

const DIR_NOFOLLOW_FLAGS: std.posix.O = .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true };
const DIR_FOLLOW_FLAGS: std.posix.O = .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true };

/// Validates that `name` is a safe single path component: non-empty, not `.` or `..`,
/// containing no `..` substring, no `/` or `\` separators, and no embedded NUL bytes.
/// Single owner for shard filenames (`packages/quickweights/src/weights.zig`) and `.entry` paths.
pub fn isSafePathComponent(name: []const u8) bool {
    if (name.len == 0) return false;
    if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) return false;
    if (std.mem.indexOf(u8, name, "..") != null) return false;
    for (name) |ch| {
        if (ch == '/' or ch == '\\' or ch == 0) return false;
    }
    return true;
}

/// The rule for an entry that a tree walker reads from a directory. Two dots inside a name are
/// harmless there (`a..b`), so this is wider than `isSafePathComponent`.
fn isTreeEntryName(name: []const u8) bool {
    if (name.len == 0 or std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) return false;
    return std.mem.indexOfAny(u8, name, "/\\\x00") == null;
}

fn kindFromMode(mode: u32) Kind {
    return switch (mode & std.c.S.IFMT) {
        std.c.S.IFREG => .file,
        std.c.S.IFDIR => .directory,
        std.c.S.IFLNK => .symlink,
        else => .other,
    };
}

fn mapErrno(err: anytype) Error {
    return switch (err) {
        .NOENT => Error.NotFound,
        .NOTDIR => Error.NotDir,
        .LOOP => Error.IsSymlink,
        .ISDIR => Error.NotRegular,
        .ACCES, .PERM => Error.AccessDenied,
        .ROFS => Error.ReadOnlyFs,
        .NOSPC, .DQUOT => Error.NoSpace,
        .FBIG => Error.FileSizeLimit,
        .NAMETOOLONG => Error.PathEscape,
        .AGAIN => Error.Io,
        else => Error.Io,
    };
}

fn mapPosixOpenErr(err: anyerror) Error {
    return switch (err) {
        error.FileNotFound => Error.NotFound,
        error.NotDir => Error.NotDir,
        error.SymLinkLoop => Error.IsSymlink,
        error.IsDir => Error.NotRegular,
        error.AccessDenied, error.PermissionDenied => Error.AccessDenied,
        error.NoSpaceLeft, error.DiskQuota => Error.NoSpace,
        error.NameTooLong => Error.PathEscape,
        error.WouldBlock => Error.Io,
        else => Error.Io,
    };
}

/// Calls OS `openat` directly so `EROFS`, `ENOSPC`, `EDQUOT`, `EACCES`, and `EPERM`
/// always map deterministically via `mapErrno` without collapsing into `error.Unexpected`.
///
/// macOS can fail with `ENOENT` when several processes create the same new file at once, so an
/// open with `CREAT` is tried again. The number of tries ends it when the folder itself is gone.
fn openatRaw(dir_fd: Fd, file_path: [*:0]const u8, flags: std.posix.O, mode: std.posix.mode_t) Error!Fd {
    const openat_sym = if (builtin.os.tag == .linux and builtin.link_libc and @hasDecl(std.posix.system, "openat64"))
        std.posix.system.openat64
    else
        std.posix.system.openat;
    var create_tries_left: u32 = if (builtin.os.tag == .macos and flags.CREAT) 100 else 0;
    while (true) {
        const rc = openat_sym(dir_fd, file_path, flags, mode);
        const e = std.posix.errno(rc);
        if (e == .SUCCESS) return @intCast(rc);
        if (e == .INTR) continue;
        if (e == .NOENT and create_tries_left > 0) {
            create_tries_left -= 1;
            continue;
        }
        return mapErrno(e);
    }
}

/// Like `openatRaw` with `O_CREAT | O_EXCL`, returning `null` ONLY on `EEXIST`.
fn openatRawExcl(dir_fd: Fd, file_path: [*:0]const u8, flags: std.posix.O, mode: std.posix.mode_t) Error!?Fd {
    const openat_sym = if (builtin.os.tag == .linux and builtin.link_libc and @hasDecl(std.posix.system, "openat64"))
        std.posix.system.openat64
    else
        std.posix.system.openat;
    while (true) {
        const rc = openat_sym(dir_fd, file_path, flags, mode);
        const e = std.posix.errno(rc);
        if (e == .SUCCESS) return @intCast(rc);
        if (e == .INTR) continue;
        if (e == .EXIST) return null;
        return mapErrno(e);
    }
}

fn statAtZ(dir_fd: Fd, name_z: [*:0]const u8, follow: bool) Error!Stat {
    if (builtin.os.tag == .linux) {
        var stx: std.os.linux.Statx = undefined;
        var flags: u32 = std.os.linux.AT.NO_AUTOMOUNT;
        if (!follow) flags |= std.os.linux.AT.SYMLINK_NOFOLLOW;
        const rc = std.os.linux.statx(
            dir_fd,
            name_z,
            flags,
            .{ .TYPE = true, .MODE = true, .INO = true, .SIZE = true, .UID = true },
            &stx,
        );
        const e = std.os.linux.errno(rc);
        if (e != .SUCCESS) return mapErrno(e);
        return .{
            .kind = kindFromMode(stx.mode),
            .size = stx.size,
            .dev = (@as(u64, stx.dev_major) << 32) | stx.dev_minor,
            .ino = stx.ino,
            .mode = stx.mode,
            .uid = stx.uid,
        };
    } else {
        var st: std.c.Stat = undefined;
        const rc = std.c.fstatat(dir_fd, name_z, &st, if (follow) 0 else std.c.AT.SYMLINK_NOFOLLOW);
        const e = std.posix.errno(rc);
        if (e != .SUCCESS) return mapErrno(e);
        const mode_u32: u32 = @intCast(st.mode);
        return .{
            .kind = kindFromMode(mode_u32),
            .size = if (st.size > 0) @intCast(st.size) else 0,
            .dev = @bitCast(@as(i64, st.dev)),
            .ino = @intCast(st.ino),
            .mode = mode_u32,
            .uid = @intCast(st.uid),
        };
    }
}

/// Platform `fstat` / `statx(AT_EMPTY_PATH)` on an open file descriptor.
pub fn fstatFd(fd: Fd) Error!Stat {
    if (builtin.os.tag == .linux) {
        var stx: std.os.linux.Statx = undefined;
        const rc = std.os.linux.statx(
            fd,
            "",
            std.os.linux.AT.EMPTY_PATH,
            .{ .TYPE = true, .MODE = true, .INO = true, .SIZE = true, .UID = true },
            &stx,
        );
        const e = std.os.linux.errno(rc);
        if (e != .SUCCESS) return mapErrno(e);
        return .{
            .kind = kindFromMode(stx.mode),
            .size = stx.size,
            .dev = (@as(u64, stx.dev_major) << 32) | stx.dev_minor,
            .ino = stx.ino,
            .mode = stx.mode,
            .uid = stx.uid,
        };
    } else {
        var st: std.c.Stat = undefined;
        const rc = std.c.fstat(fd, &st);
        const e = std.posix.errno(rc);
        if (e != .SUCCESS) return mapErrno(e);
        const mode_u32: u32 = @intCast(st.mode);
        return .{
            .kind = kindFromMode(mode_u32),
            .size = if (st.size > 0) @intCast(st.size) else 0,
            .dev = @bitCast(@as(i64, st.dev)),
            .ino = @intCast(st.ino),
            .mode = mode_u32,
            .uid = @intCast(st.uid),
        };
    }
}

/// No-follow `fstatat` / `statx` of a child name relative to `dir_fd`.
pub fn statNoFollow(allocator: Allocator, dir_fd: Fd, name: []const u8) Error!Stat {
    if (name.len == 0 or std.mem.indexOfScalar(u8, name, 0) != null) return Error.PathEscape;
    const z = try allocator.dupeSentinel(u8, name, 0);
    defer allocator.free(z);
    return statAtZ(dir_fd, z.ptr, false);
}

/// Follow-symlink `fstatat` / `statx` of `path` relative to `dir_fd`.
pub fn statFollow(allocator: Allocator, dir_fd: Fd, path: []const u8) Error!Stat {
    if (path.len == 0 or std.mem.indexOfScalar(u8, path, 0) != null) return Error.PathEscape;
    const z = try allocator.dupeSentinel(u8, path, 0);
    defer allocator.free(z);
    return statAtZ(dir_fd, z.ptr, true);
}

fn allowsFollowDirs(source: Source) bool {
    return switch (source) {
        .typed, .home_config, .output => true,
        .project, .field, .entry, .walk => false,
    };
}

fn allowsFollowLeaf(source: Source) bool {
    return switch (source) {
        .typed, .home_config, .entry => true,
        .project, .field, .walk, .output => false,
    };
}

fn validateNoFollowRelPath(path: []const u8) Error!void {
    if (path.len == 0 or std.mem.indexOfScalar(u8, path, 0) != null) return Error.PathEscape;
    if (path[0] == '/') return Error.PathEscape;
    var it = std.mem.splitScalar(u8, path, '/');
    while (it.next()) |seg| {
        if (std.mem.eql(u8, seg, "..")) return Error.PathEscape;
    }
}

/// Opens a directory step-by-step below `anchor_fd` without following symlinks.
/// Rejects empty paths, leading/trailing `/`, empty segments (`//`), `.`, `..`, and NUL.
pub fn openDirBeneath(allocator: Allocator, anchor_fd: Fd, rel: []const u8) Error!Dir {
    if (rel.len == 0 or std.mem.indexOfScalar(u8, rel, 0) != null) return Error.PathEscape;
    if (rel[0] == '/' or rel[rel.len - 1] == '/') return Error.PathEscape;
    var cur: Fd = anchor_fd;
    var owns = false;
    errdefer if (owns) {
        _ = std.c.close(cur);
    };
    var it = std.mem.splitScalar(u8, rel, '/');
    while (it.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".") or std.mem.eql(u8, seg, "..")) {
            return Error.PathEscape;
        }
        const seg_z = try allocator.dupeSentinel(u8, seg, 0);
        defer allocator.free(seg_z);
        const st = try statAtZ(cur, seg_z.ptr, false);
        if (st.kind == .symlink) return Error.IsSymlink;
        if (st.kind != .directory) return Error.NotDir;
        const next = std.posix.openatZ(cur, seg_z.ptr, DIR_NOFOLLOW_FLAGS, 0) catch |err| {
            return mapPosixOpenErr(err);
        };
        if (owns) _ = std.c.close(cur);
        cur = next;
        owns = true;
    }
    if (!owns) return Error.PathEscape;
    return .{ .fd = cur };
}

fn walkNoFollowDirAllowDot(allocator: Allocator, anchor_fd: Fd, rel: []const u8) Error!Dir {
    try validateNoFollowRelPath(rel);
    var cur: Fd = anchor_fd;
    var owns = false;
    errdefer if (owns) {
        _ = std.c.close(cur);
    };
    var it = std.mem.splitScalar(u8, rel, '/');
    while (it.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".")) continue;
        const seg_z = try allocator.dupeSentinel(u8, seg, 0);
        defer allocator.free(seg_z);
        const st = try statAtZ(cur, seg_z.ptr, false);
        if (st.kind == .symlink) return Error.IsSymlink;
        if (st.kind != .directory) return Error.NotDir;
        const next = std.posix.openatZ(cur, seg_z.ptr, DIR_NOFOLLOW_FLAGS, 0) catch |err| {
            return mapPosixOpenErr(err);
        };
        if (owns) _ = std.c.close(cur);
        cur = next;
        owns = true;
    }
    if (!owns) {
        const dup_fd = std.posix.openatZ(anchor_fd, ".", DIR_FOLLOW_FLAGS, 0) catch |err| {
            return mapPosixOpenErr(err);
        };
        return .{ .fd = dup_fd };
    }
    return .{ .fd = cur };
}

/// Opens a directory according to `policy.source`.
pub fn openDir(allocator: Allocator, anchor_fd: Fd, path: []const u8, policy: Policy) Error!Dir {
    if (path.len == 0 or std.mem.indexOfScalar(u8, path, 0) != null) return Error.PathEscape;
    switch (policy.source) {
        .typed, .home_config, .output => {
            const z = try allocator.dupeSentinel(u8, path, 0);
            defer allocator.free(z);
            const st = try statAtZ(anchor_fd, z.ptr, true);
            if (st.kind != .directory) return Error.NotDir;
            const fd = std.posix.openatZ(anchor_fd, z.ptr, DIR_FOLLOW_FLAGS, 0) catch |err| {
                return mapPosixOpenErr(err);
            };
            return .{ .fd = fd };
        },
        .entry => {
            if (!isSafePathComponent(path)) return Error.PathEscape;
            const z = try allocator.dupeSentinel(u8, path, 0);
            defer allocator.free(z);
            const st = try statAtZ(anchor_fd, z.ptr, true);
            if (st.kind != .directory) return Error.NotDir;
            const fd = std.posix.openatZ(anchor_fd, z.ptr, DIR_FOLLOW_FLAGS, 0) catch |err| {
                return mapPosixOpenErr(err);
            };
            return .{ .fd = fd };
        },
        .project, .field, .walk => {
            return walkNoFollowDirAllowDot(allocator, anchor_fd, path);
        },
    }
}

/// Walks and creates missing directories below `anchor_fd` according to `policy.source`.
/// For `.project`/`.field`/`.walk`, every component is opened `O_NOFOLLOW` and any
/// symlink component fails with `Error.IsSymlink`.
pub fn makeDirBeneath(allocator: Allocator, anchor_fd: Fd, rel: []const u8, policy: Policy) Error!Dir {
    if (rel.len == 0 or std.mem.indexOfScalar(u8, rel, 0) != null) return Error.PathEscape;
    const follow = allowsFollowDirs(policy.source);
    if (!follow) {
        if (policy.source == .entry) {
            if (!isSafePathComponent(rel)) return Error.PathEscape;
        } else {
            try validateNoFollowRelPath(rel);
        }
    }

    var cur: Fd = anchor_fd;
    var owns = false;
    errdefer if (owns) {
        _ = std.c.close(cur);
    };

    var body = rel;
    if (follow and rel[0] == '/') {
        const root_fd = std.posix.openatZ(CWD, "/", DIR_FOLLOW_FLAGS, 0) catch |err| {
            return mapPosixOpenErr(err);
        };
        cur = root_fd;
        owns = true;
        body = rel[1..];
    }

    var it = std.mem.splitScalar(u8, body, '/');
    while (it.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".")) continue;
        const seg_z = try allocator.dupeSentinel(u8, seg, 0);
        defer allocator.free(seg_z);

        const open_flags = if (follow) DIR_FOLLOW_FLAGS else DIR_NOFOLLOW_FLAGS;
        if (statAtZ(cur, seg_z.ptr, follow)) |st| {
            if (!follow and st.kind == .symlink) return Error.IsSymlink;
            if (st.kind != .directory) return Error.NotDir;
        } else |err| switch (err) {
            Error.NotFound => {
                const rc = c_sys.mkdirat(cur, seg_z.ptr, 0o755);
                if (rc != 0) {
                    const e = std.posix.errno(rc);
                    if (e != .EXIST) return mapErrno(e);
                    const st2 = try statAtZ(cur, seg_z.ptr, follow);
                    if (!follow and st2.kind == .symlink) return Error.IsSymlink;
                    if (st2.kind != .directory) return Error.NotDir;
                }
            },
            else => return err,
        }
        const next = std.posix.openatZ(cur, seg_z.ptr, open_flags, 0) catch |err| {
            return mapPosixOpenErr(err);
        };
        if (owns) _ = std.c.close(cur);
        cur = next;
        owns = true;
    }

    if (!owns) {
        const dup_fd = std.posix.openatZ(anchor_fd, ".", DIR_FOLLOW_FLAGS, 0) catch |err| {
            return mapPosixOpenErr(err);
        };
        return .{ .fd = dup_fd };
    }
    return .{ .fd = cur };
}

pub const Iterator = struct {
    allocator: Allocator,
    dir_fd: Fd,
    raw: *std.c.DIR,

    pub fn deinit(self: *Iterator) void {
        _ = std.c.closedir(self.raw);
    }

    /// Returns the next non-dot entry with its no-follow `Stat` and `Kind`.
    /// The returned `name` slice is valid until the next `next()` or `deinit()`.
    pub fn next(self: *Iterator) Error!?Entry {
        while (true) {
            std.c._errno().* = 0;
            const ent = std.c.readdir(self.raw) orelse {
                const err_no = std.c._errno().*;
                if (err_no != 0) return Error.Io;
                return null;
            };
            const name_ptr: [*:0]const u8 = @ptrCast(&ent.name);
            const name = std.mem.sliceTo(name_ptr, 0);
            if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) continue;
            const st = try statAtZ(self.dir_fd, name_ptr, false);
            return .{
                .name = name,
                .kind = st.kind,
                .stat = st,
            };
        }
    }
};

/// Opens a directory iterator over `dir_fd` without consuming `dir_fd` (reopens `"."`
/// relative to `dir_fd` before passing to `fdopendir`).
pub fn iterate(allocator: Allocator, dir_fd: Fd) Error!Iterator {
    const dup_fd = std.posix.openatZ(dir_fd, ".", DIR_FOLLOW_FLAGS, 0) catch |err| {
        return mapPosixOpenErr(err);
    };
    const raw = std.c.fdopendir(dup_fd) orelse {
        _ = std.c.close(dup_fd);
        return Error.Io;
    };
    return .{
        .allocator = allocator,
        .dir_fd = dir_fd,
        .raw = raw,
    };
}

extern "c" fn realpath(path: [*:0]const u8, resolved_path: ?[*]u8) ?[*:0]u8;

/// Resolves `path` to its canonical absolute path via POSIX `realpath(3)`.
/// `error.PathTooLong`: the folder or file can exist, but its full path has more than `std.fs.max_path_bytes`.
/// Caller owns the returned slice.
pub fn canonicalPath(allocator: Allocator, path: []const u8) (Error || error{PathTooLong})![]u8 {
    if (path.len == 0 or std.mem.indexOfScalar(u8, path, 0) != null) return Error.PathEscape;
    const path_z = try allocator.dupeSentinel(u8, path, 0);
    defer allocator.free(path_z);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const res = realpath(path_z.ptr, &buf) orelse {
        return switch (std.posix.errno(-1)) {
            .NOENT => Error.NotFound,
            .NOTDIR => Error.NotDir,
            .ACCES, .PERM => Error.AccessDenied,
            // RANGE: `getcwd`, for a relative path.
            .NAMETOOLONG, .RANGE => error.PathTooLong,
            else => Error.Io,
        };
    };
    return allocator.dupe(u8, std.mem.span(res));
}

/// Resolves `path` to its canonical absolute path, returning `null` ONLY on `Error.NotFound`.
/// Every other error (`NotDir`, `AccessDenied`, `PathEscape`, `Io`, `OutOfMemory`) is returned.
pub fn canonicalPathOptional(allocator: Allocator, path: []const u8) Error!?[]u8 {
    return canonicalPath(allocator, path) catch |err| switch (err) {
        Error.NotFound => null,
        error.PathTooLong => Error.Io,
        else => |e| return e,
    };
}

/// Reads the target string of a symlink `name` below `dir_fd`.
pub fn readLinkAt(allocator: Allocator, dir_fd: Fd, name: []const u8) Error![]u8 {
    if (name.len == 0 or std.mem.indexOfScalar(u8, name, 0) != null) return Error.PathEscape;
    const z = try allocator.dupeSentinel(u8, name, 0);
    defer allocator.free(z);
    var buf: [4096]u8 = undefined;
    const n = std.c.readlinkat(dir_fd, z.ptr, &buf, buf.len);
    if (n < 0) {
        const e = std.posix.errno(n);
        if (e == .INVAL) return Error.NotRegular;
        return mapErrno(e);
    }
    const len: usize = @intCast(n);
    if (len >= buf.len) return Error.PathEscape;
    return try allocator.dupe(u8, buf[0..len]);
}

const ResolvedParent = struct {
    fd: Fd,
    owns: bool,
    leaf: []const u8,
    parent_slice: []const u8,

    fn close(self: *ResolvedParent) void {
        if (self.owns) _ = std.c.close(self.fd);
    }
};

fn splitParentLeaf(path: []const u8, allow_abs: bool) Error!struct { parent: []const u8, leaf: []const u8 } {
    if (path.len == 0 or std.mem.indexOfScalar(u8, path, 0) != null) return Error.PathEscape;
    if (!allow_abs and path[0] == '/') return Error.PathEscape;
    if (path[path.len - 1] == '/') return Error.NotRegular;
    const slash = std.mem.lastIndexOfScalar(u8, path, '/');
    if (slash) |idx| {
        const leaf = path[idx + 1 ..];
        if (leaf.len == 0 or std.mem.eql(u8, leaf, ".") or std.mem.eql(u8, leaf, "..")) {
            return Error.PathEscape;
        }
        const parent = if (idx == 0) "/" else path[0..idx];
        return .{ .parent = parent, .leaf = leaf };
    }
    if (std.mem.eql(u8, path, ".") or std.mem.eql(u8, path, "..")) return Error.PathEscape;
    return .{ .parent = "", .leaf = path };
}

fn resolveParentForOpen(
    allocator: Allocator,
    anchor_fd: Fd,
    path: []const u8,
    policy: Policy,
) Error!ResolvedParent {
    if (path.len == 0 or std.mem.indexOfScalar(u8, path, 0) != null) return Error.PathEscape;
    switch (policy.source) {
        .entry => {
            if (!isSafePathComponent(path)) return Error.PathEscape;
            return .{ .fd = anchor_fd, .owns = false, .leaf = path, .parent_slice = "" };
        },
        .project, .field, .walk => {
            try validateNoFollowRelPath(path);
            const parts = try splitParentLeaf(path, false);
            if (parts.parent.len == 0) {
                return .{ .fd = anchor_fd, .owns = false, .leaf = parts.leaf, .parent_slice = "" };
            }
            const dir = try walkNoFollowDirAllowDot(allocator, anchor_fd, parts.parent);
            return .{ .fd = dir.fd, .owns = true, .leaf = parts.leaf, .parent_slice = parts.parent };
        },
        .typed, .home_config, .output => {
            const parts = try splitParentLeaf(path, true);
            if (parts.parent.len == 0) {
                return .{ .fd = anchor_fd, .owns = false, .leaf = parts.leaf, .parent_slice = "" };
            }
            const dir = try openDir(allocator, anchor_fd, parts.parent, policy);
            return .{ .fd = dir.fd, .owns = true, .leaf = parts.leaf, .parent_slice = parts.parent };
        },
    }
}

fn clearNonBlock(fd: Fd) Error!void {
    const fl = c_sys.fcntl(fd, std.c.F.GETFL);
    if (fl < 0) return Error.Io;
    const nonblock_u32: u32 = @bitCast(std.posix.O{ .NONBLOCK = true });
    const nonblock_bit: c_int = @intCast(nonblock_u32);
    if ((fl & nonblock_bit) != 0) {
        if (c_sys.fcntl(fd, std.c.F.SETFL, fl & ~nonblock_bit) < 0) return Error.Io;
    }
}

/// Opens a regular file enforcing the 5-step open rule:
/// 1. Validate path per `policy.source`.
/// 2. Walk parent directories per source link policy.
/// 3. Pre-stat leaf (no-follow unless allowed); refuse non-regular / refused symlink before open.
/// 4. `openat(O_RDONLY | O_NONBLOCK | O_NOCTTY | O_CLOEXEC [| O_NOFOLLOW])`.
/// 5. `fstat` fd: verify regular file + matching `(dev, ino)` (`Changed` on mismatch),
///    check `max_bytes` (`TooLarge`), clear `O_NONBLOCK`.
pub fn openFile(allocator: Allocator, anchor_fd: Fd, path: []const u8, policy: Policy) Error!File {
    var parent = try resolveParentForOpen(allocator, anchor_fd, path, policy);
    defer parent.close();

    const follow_leaf = allowsFollowLeaf(policy.source);
    const leaf_z = try allocator.dupeSentinel(u8, parent.leaf, 0);
    defer allocator.free(leaf_z);

    const pre = try statAtZ(parent.fd, leaf_z.ptr, follow_leaf);
    if (!follow_leaf and pre.kind == .symlink) return Error.IsSymlink;
    if (pre.kind != .file) return Error.NotRegular;

    const open_flags: std.posix.O = .{
        .ACCMODE = .RDONLY,
        .NONBLOCK = true,
        .NOCTTY = true,
        .CLOEXEC = true,
        .NOFOLLOW = !follow_leaf,
    };
    const fd = std.posix.openatZ(parent.fd, leaf_z.ptr, open_flags, 0) catch |err| {
        return mapPosixOpenErr(err);
    };
    errdefer _ = std.c.close(fd);

    const post = try fstatFd(fd);
    if (post.kind != .file or post.dev != pre.dev or post.ino != pre.ino) {
        return Error.Changed;
    }
    if (post.size > policy.max_bytes) return Error.TooLarge;
    try clearNonBlock(fd);

    return .{
        .fd = fd,
        .size = post.size,
        .mode = post.mode,
    };
}

/// Reads an already-open regular file descriptor to EOF, refusing any stream exceeding
/// `max_bytes` with `Error.TooLarge` (never truncates). Works on size-0 procfs files.
pub fn readFdAlloc(allocator: Allocator, fd: Fd, max_bytes: usize) Error![]u8 {
    const st = try fstatFd(fd);
    if (st.size > max_bytes) return Error.TooLarge;

    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(allocator);
    if (st.size > 0 and st.size <= max_bytes and st.size <= 1024 * 1024) {
        try out.ensureTotalCapacity(allocator, @intCast(st.size));
    }

    var chunk: [64 * 1024]u8 = undefined;
    while (true) {
        const remaining = max_bytes - out.items.len;
        const want: usize = if (remaining < chunk.len) remaining + 1 else chunk.len;
        const n = std.posix.read(fd, chunk[0..want]) catch return Error.Io;
        if (n == 0) break;
        if (n > remaining) return Error.TooLarge;
        try out.appendSlice(allocator, chunk[0..n]);
    }
    return try out.toOwnedSlice(allocator);
}

/// The most bytes that one read or write call may ask for: macOS refuses more with `EINVAL` (#1669).
const MAX_IO_BYTES: usize = std.math.maxInt(i32);

/// Reads exactly `dst.len` bytes from `fd` starting at `offset` via POSIX `pread`, without
/// modifying the file descriptor's seek offset (safe to call concurrently from multiple threads
/// on the same `fd`). Retries `EINTR` and loops on short reads; returns `Error.Io` on EOF before
/// `dst.len` bytes are read or on any I/O error.
pub fn preadExact(fd: Fd, offset: u64, dst: []u8) Error!void {
    var done: usize = 0;
    while (done < dst.len) {
        const cur_off = std.math.add(u64, offset, @as(u64, @intCast(done))) catch return Error.Io;
        const off_i64 = std.math.cast(i64, cur_off) orelse return Error.Io;
        const remaining = dst.len - done;
        const want = @min(remaining, MAX_IO_BYTES);
        const rc = std.c.pread(fd, dst.ptr + done, want, off_i64);
        if (rc < 0) {
            if (std.posix.errno(rc) == .INTR) continue;
            return Error.Io;
        }
        if (rc == 0) return Error.Io;
        done += @intCast(rc);
    }
}

/// Opens and reads a whole regular file up to `policy.max_bytes`, failing with
/// `Error.TooLarge` if the file exceeds `policy.max_bytes`.
pub fn readAlloc(allocator: Allocator, anchor_fd: Fd, path: []const u8, policy: Policy) Error![]u8 {
    var f = try openFile(allocator, anchor_fd, path, policy);
    defer f.close();
    return readFdAlloc(allocator, f.fd, policy.max_bytes);
}

/// Opens and reads an optional regular file up to `policy.max_bytes`, returning `null`
/// ONLY on `Error.NotFound` (ENOENT anywhere on the path). Every other error (`IsSymlink`,
/// `NotRegular`, `NotDir`, `AccessDenied`, `PathEscape`, `TooLarge`, `Changed`, `Io`,
/// `OutOfMemory`) is returned.
pub fn readOptional(allocator: Allocator, anchor_fd: Fd, path: []const u8, policy: Policy) Error!?[]u8 {
    return readAlloc(allocator, anchor_fd, path, policy) catch |err| switch (err) {
        Error.NotFound => null,
        else => return err,
    };
}

/// Checks an optional file or directory below `anchor_fd` without following a leaf symlink.
/// Parents are walked according to `policy.source` (the same rule `openFile` uses).
/// Returns `null` ONLY on `Error.NotFound` (ENOENT anywhere on the path).
/// A leaf symlink returns `Error.IsSymlink`; a non-matching kind returns `Error.NotRegular`
/// (when `expect == .file`) or `Error.NotDir` (when `expect == .directory`).
pub fn statOptional(
    allocator: Allocator,
    anchor_fd: Fd,
    path: []const u8,
    policy: Policy,
    expect: Expect,
) Error!?Stat {
    var parent = resolveParentForOpen(allocator, anchor_fd, path, policy) catch |err| switch (err) {
        Error.NotFound => return null,
        else => return err,
    };
    defer parent.close();

    const leaf_z = try allocator.dupeSentinel(u8, parent.leaf, 0);
    defer allocator.free(leaf_z);

    const st = statAtZ(parent.fd, leaf_z.ptr, false) catch |err| switch (err) {
        Error.NotFound => return null,
        else => return err,
    };
    if (st.kind == .symlink) return Error.IsSymlink;
    switch (expect) {
        .file => if (st.kind != .file) return Error.NotRegular,
        .directory => if (st.kind != .directory) return Error.NotDir,
    }
    return st;
}

/// Checks an optional entry below `anchor_fd` without following a leaf symlink, returning
/// `null` ONLY on `Error.NotFound` (ENOENT anywhere on the path) and `Stat` (including
/// `.symlink`) for any existing entry. Unlike `statOptional`, a leaf symlink is returned
/// as `Stat{ .kind = .symlink }` rather than `Error.IsSymlink`, for callers that inspect
/// optional symlink slots without following them.
pub fn statAnyOptional(
    allocator: Allocator,
    anchor_fd: Fd,
    path: []const u8,
    policy: Policy,
) Error!?Stat {
    var parent = resolveParentForOpen(allocator, anchor_fd, path, policy) catch |err| switch (err) {
        Error.NotFound => return null,
        else => return err,
    };
    defer parent.close();

    const leaf_z = try allocator.dupeSentinel(u8, parent.leaf, 0);
    defer allocator.free(leaf_z);

    return statAtZ(parent.fd, leaf_z.ptr, false) catch |err| switch (err) {
        Error.NotFound => null,
        else => return err,
    };
}

/// Explicitly reads at most `max_bytes` from an already-open `File` (intended only for
/// prefix/header inspection such as SPDX/copyright header scans).
pub fn readPrefix(allocator: Allocator, file: *const File, max_bytes: usize) Error![]u8 {
    return readFdPrefix(allocator, file.fd, max_bytes);
}

/// Explicitly reads at most `max_bytes` from an open file descriptor.
pub fn readFdPrefix(allocator: Allocator, fd: Fd, max_bytes: usize) Error![]u8 {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(allocator);
    var chunk: [16 * 1024]u8 = undefined;
    while (out.items.len < max_bytes) {
        const want = @min(chunk.len, max_bytes - out.items.len);
        const n = std.posix.read(fd, chunk[0..want]) catch return Error.Io;
        if (n == 0) break;
        try out.appendSlice(allocator, chunk[0..n]);
    }
    return try out.toOwnedSlice(allocator);
}

/// Computes SHA-256 directly over in-memory bytes (use for files that are parsed).
pub fn sha256Bytes(bytes: []const u8) [32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(bytes);
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

/// Lowercase hex SHA-256 over in-memory bytes.
pub fn sha256BytesHex(bytes: []const u8) [64]u8 {
    const digest = sha256Bytes(bytes);
    return std.fmt.bytesToHex(digest, .lower);
}

/// Computes SHA-256 by streaming an already-open file descriptor (64 KiB buffer).
pub fn sha256Fd(fd: Fd) Error![32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    var buf: [64 * 1024]u8 = undefined;
    while (true) {
        const n = std.posix.read(fd, &buf) catch return Error.Io;
        if (n == 0) break;
        h.update(buf[0..n]);
    }
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

/// Computes SHA-256 by streaming an open `File` (use for unparsed binary/tree files).
pub fn sha256Stream(file: *const File) Error![32]u8 {
    return sha256Fd(file.fd);
}

/// Lowercase hex SHA-256 by streaming an open `File`.
pub fn sha256StreamHex(file: *const File) Error![64]u8 {
    const digest = try sha256Stream(file);
    return std.fmt.bytesToHex(digest, .lower);
}

/// Non-recursive glob matcher supporting `*` (0+ bytes, including `/`) and `?` (any 1 byte).
/// Guaranteed O(N*M) worst-case time and O(1) stack/heap space; no `[...]` or backslash escapes.
pub fn globMatch(pattern: []const u8, text: []const u8) bool {
    var pi: usize = 0;
    var ti: usize = 0;
    var star_pi: ?usize = null;
    var star_ti: usize = 0;
    while (ti < text.len) {
        if (pi < pattern.len and (pattern[pi] == '?' or pattern[pi] == text[ti])) {
            pi += 1;
            ti += 1;
        } else if (pi < pattern.len and pattern[pi] == '*') {
            star_pi = pi;
            pi += 1;
            star_ti = ti;
        } else if (star_pi) |sp| {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while (pi < pattern.len and pattern[pi] == '*') : (pi += 1) {}
    return pi == pattern.len;
}

pub const MinheritFn = *const fn (addr: ?*anyopaque, len: usize, inherit: c_int) callconv(.c) c_int;

pub const ForkExcludeWarnState = struct {
    warned: std.atomic.Value(bool) = .init(false),
    warn_count: std.atomic.Value(usize) = .init(0),
};

const macos_vm = if (builtin.os.tag == .macos) struct {
    pub const VM_INHERIT_NONE: c_int = 2;
    pub extern "c" fn minherit(addr: ?*anyopaque, len: usize, inherit: c_int) c_int;
} else struct {
    pub const VM_INHERIT_NONE: c_int = 2;
};

var g_fork_exclude_warn: ForkExcludeWarnState = .{};

/// Marks `[ptr, alignUp(len, pageSize))` non-inherited across `fork()` (`VM_INHERIT_NONE`)
/// through `minherit_fn`. Failure is non-fatal and logged once via `warn_state` so model
/// loads never fail if the OS refuses `minherit`.
///
/// Post-fork invariant: a child created via `fork()` that does not immediately `exec` must
/// not touch this mapping (its pages are absent from the child's address space).
pub fn excludeRangeFromForkWith(
    ptr: [*]const u8,
    len: usize,
    minherit_fn: MinheritFn,
    warn_state: *ForkExcludeWarnState,
) bool {
    if (len == 0) return true;
    const aligned_len = std.mem.alignForward(usize, len, std.heap.pageSize());
    const rc = minherit_fn(@ptrCast(@constCast(ptr)), aligned_len, macos_vm.VM_INHERIT_NONE);
    if (rc != 0) {
        const err: c_int = if (comptime builtin.os.tag == .macos) std.c._errno().* else 0;
        if (!warn_state.warned.swap(true, .acq_rel)) {
            _ = warn_state.warn_count.fetchAdd(1, .acq_rel);
            std.log.warn(
                "fsopen: minherit(VM_INHERIT_NONE) failed (errno={d}, len={d}); keeping mapping with default fork inheritance",
                .{ err, aligned_len },
            );
        }
        return false;
    }
    return true;
}

fn platformMinherit(addr: ?*anyopaque, len: usize, inherit: c_int) callconv(.c) c_int {
    if (comptime builtin.os.tag == .macos) {
        return macos_vm.minherit(addr, len, inherit);
    }
    return 0;
}

/// Maps an already-open regular `File` read-only (`MAP_PRIVATE`) for `len` bytes.
/// On macOS, marks the mapping `VM_INHERIT_NONE` so a host `fork()` does not walk
/// mapped model shards; a child that does not `exec` must not touch these pages.
/// Refuses `len == 0` before calling `mmap`. Callers that open, stat, admit, and map the
/// same fd (without reopening by path) call this directly so file-swap races cannot widen
/// the mapped length beyond what was admitted.
pub fn mapFileReadOnly(file: *const File, len: usize) Error!MappedFile {
    return mapFileReadOnlyWithForkExclude(file, len, platformMinherit, &g_fork_exclude_warn);
}

/// Internal testable entrypoint mirroring `mapFileReadOnly` with an injected `minherit_fn`
/// and isolated `warn_state`.
pub fn mapFileReadOnlyWithForkExclude(
    file: *const File,
    len: usize,
    minherit_fn: MinheritFn,
    warn_state: *ForkExcludeWarnState,
) Error!MappedFile {
    if (len == 0) return Error.NotRegular;
    const mapped = std.posix.mmap(
        null,
        len,
        .{ .READ = true },
        .{ .TYPE = .PRIVATE },
        file.fd,
        0,
    ) catch return Error.Io;
    if (comptime builtin.os.tag == .macos) {
        _ = excludeRangeFromForkWith(mapped.ptr, mapped.len, minherit_fn, warn_state);
    }
    return .{ .data = mapped };
}

/// Allocates `len` bytes of read-write anonymous virtual memory (`MAP_PRIVATE | MAP_ANONYMOUS`),
/// page-aligned for zero-copy Metal `newBufferWithBytesNoCopy` weight buffers (`#1422`).
/// On macOS, marks the mapping `VM_INHERIT_NONE` so a host `fork()` does not walk or split
/// multi-GiB wired weight mappings; a child that does not `exec` must not touch these pages.
/// Caller must release with `unmapAnonymous`. Refuses `len == 0`.
pub fn mapAnonymous(len: usize) Error![]align(std.heap.page_size_min) u8 {
    return mapAnonymousWithForkExclude(len, platformMinherit, &g_fork_exclude_warn);
}

/// Internal testable entrypoint mirroring `mapAnonymous` with an injected `minherit_fn`
/// and isolated `warn_state`.
pub fn mapAnonymousWithForkExclude(
    len: usize,
    minherit_fn: MinheritFn,
    warn_state: *ForkExcludeWarnState,
) Error![]align(std.heap.page_size_min) u8 {
    if (len == 0) return Error.NotRegular;
    const mapped = std.posix.mmap(
        null,
        len,
        .{ .READ = true, .WRITE = true },
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    ) catch return Error.Io;
    if (comptime builtin.os.tag == .macos) {
        _ = excludeRangeFromForkWith(mapped.ptr, mapped.len, minherit_fn, warn_state);
    }
    return mapped;
}

/// Releases an anonymous mapping created by `mapAnonymous`, returning physical pages to the OS.
pub fn unmapAnonymous(buf: []align(std.heap.page_size_min) u8) void {
    std.posix.munmap(buf);
}

/// Opens a regular file via `openFile`, refuses size 0 before mapping, and returns
/// a read-only `MAP_PRIVATE` mapping.
pub fn mapReadOnly(allocator: Allocator, anchor_fd: Fd, path: []const u8, policy: Policy) Error!MappedFile {
    var f = try openFile(allocator, anchor_fd, path, policy);
    defer f.close();
    if (f.size == 0) return Error.NotRegular;
    const len: usize = std.math.cast(usize, f.size) orelse return Error.TooLarge;
    return mapFileReadOnly(&f, len);
}

/// Validates a path before passing it to `dlopen(path)`: refuses bare names (no `/`) and
/// `@`-prefixed loader tokens (`@rpath/...`, `@loader_path/...`), then runs the full
/// `openFile` check and closes the fd.
pub fn checkLoadable(allocator: Allocator, path: []const u8, policy: Policy) Error!void {
    if (path.len == 0 or path[0] == '@' or std.mem.indexOfScalar(u8, path, '/') == null) {
        return Error.PathEscape;
    }
    var f = try openFile(allocator, CWD, path, policy);
    f.close();
}

/// Validates a single component inside an already-open directory before passing its joined
/// path to `dlopen`.
pub fn checkLoadableInDir(allocator: Allocator, dir_fd: Fd, name: []const u8, policy: Policy) Error!void {
    if (!isSafePathComponent(name)) return Error.PathEscape;
    var f = try openFile(allocator, dir_fd, name, policy);
    f.close();
}

fn isUnsupportedSyncErr(err: anytype) bool {
    if (err == .INVAL or err == .ROFS) return true;
    if (comptime @hasField(@TypeOf(err), "OPNOTSUPP")) {
        if (err == @field(@TypeOf(err), "OPNOTSUPP")) return true;
    }
    if (comptime @hasField(@TypeOf(err), "NOTSUP")) {
        if (err == @field(@TypeOf(err), "NOTSUP")) return true;
    }
    if (comptime @hasField(@TypeOf(err), "NOTTY")) {
        if (err == @field(@TypeOf(err), "NOTTY")) return true;
    }
    return false;
}

/// Durably syncs a file or directory descriptor (`F_FULLFSYNC` on macOS with `fsync`
/// fallback on unsupported operations; `fsync` on Linux).
pub fn syncFd(fd: Fd) Error!SyncMethod {
    try aboutToFlush(fd, true);
    if (builtin.os.tag == .macos) {
        const frc = c_sys.fcntl(fd, DARWIN_F_FULLFSYNC);
        if (frc == 0) return .fullfsync;
        const ferr = std.posix.errno(frc);
        if (!isUnsupportedSyncErr(ferr)) return mapErrno(ferr);
    }
    const rc = c_sys.fsync(fd);
    if (rc == 0) return .fsync;
    const err = std.posix.errno(rc);
    if (isUnsupportedSyncErr(err)) return .fsync;
    return mapErrno(err);
}

fn writeAllFd(fd: Fd, bytes: []const u8) Error!void {
    var written: usize = 0;
    while (written < bytes.len) {
        const n = std.c.write(fd, bytes.ptr + written, @min(bytes.len - written, MAX_IO_BYTES));
        if (n < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return mapErrno(std.posix.errno(n));
        }
        if (n == 0) return Error.Io;
        written += @intCast(n);
    }
}

/// Cap the leaf part in temp names `.<leaf>.fsopen-xxxxxx` at 240 bytes so the full
/// temp name never exceeds POSIX `NAME_MAX` (255 bytes = 1 + 240 + 8 + 6).
const MAX_TEMP_LEAF_PREFIX: usize = 240;

fn tempLeafPrefix(leaf: []const u8) []const u8 {
    return leaf[0..@min(leaf.len, MAX_TEMP_LEAF_PREFIX)];
}

/// Whether `name` is a temp file that a killed `replaceFile` of `leaf` left behind.
pub fn isStaleTempOf(name: []const u8, leaf: []const u8) bool {
    const prefix = tempLeafPrefix(leaf);
    if (name.len < 1 + prefix.len or name[0] != '.') return false;
    return std.mem.startsWith(u8, name[1..], prefix) and
        std.mem.startsWith(u8, name[1 + prefix.len ..], ".fsopen-");
}

fn replaceInParent(
    allocator: Allocator,
    parent_fd: Fd,
    leaf: []const u8,
    chunks: []const []const u8,
    existing_mode: ?u32,
    renamed_out: ?*bool,
    /// Not null: create only. Set to whether the file was created; an existing name stays as it is.
    created_out: ?*bool,
) Error!void {
    if (renamed_out) |out| out.* = false;
    const leaf_z = try allocator.dupeSentinel(u8, leaf, 0);
    defer allocator.free(leaf_z);
    const leaf_prefix = tempLeafPrefix(leaf);

    var tmp_fd: Fd = undefined;
    var tmp_name_z: [:0]u8 = undefined;
    var created = false;

    const pid: u32 = @bitCast(c_sys.getpid());
    var attempt: u32 = 0;
    while (attempt < 8) : (attempt += 1) {
        const seq = g_tmp_seq.fetchAdd(1, .monotonic);
        const tag: u24 = @truncate((seq ^ (@as(u64, pid) << 8)) +% attempt);
        const candidate = try std.fmt.allocPrintSentinel(
            allocator,
            ".{s}.fsopen-{x:0>6}",
            .{ leaf_prefix, tag },
            0,
        );
        const open_res = openatRawExcl(parent_fd, candidate.ptr, .{
            .ACCMODE = .WRONLY,
            .CREAT = true,
            .EXCL = true,
            .NOFOLLOW = true,
            .CLOEXEC = true,
        }, 0o600);
        if (open_res) |fd_opt| {
            if (fd_opt) |fd| {
                // Hold an exclusive advisory lock on `tmp_fd` across write, sync, and rename so
                // concurrent stale-temp sweeps never unlink an active temp file, while SIGINT /
                // SIGKILL releases the lock immediately.
                const locked = flockTry(fd, true) catch true;
                if (!locked) {
                    _ = std.c.close(fd);
                    allocator.free(candidate);
                    continue;
                }
                const fd_st = fstatFd(fd) catch {
                    _ = std.c.close(fd);
                    allocator.free(candidate);
                    continue;
                };
                const path_st = statAtZ(parent_fd, candidate.ptr, false) catch {
                    _ = std.c.close(fd);
                    allocator.free(candidate);
                    continue;
                };
                if (path_st.dev != fd_st.dev or path_st.ino != fd_st.ino) {
                    _ = std.c.close(fd);
                    allocator.free(candidate);
                    continue;
                }
                tmp_fd = fd;
                tmp_name_z = candidate;
                created = true;
                break;
            }
            allocator.free(candidate);
            continue;
        } else |err| {
            allocator.free(candidate);
            return err;
        }
    }
    if (!created) return Error.Io;
    defer allocator.free(tmp_name_z);

    var fd_closed = false;
    errdefer if (!fd_closed) {
        _ = std.c.close(tmp_fd);
    };
    var renamed = false;
    errdefer if (!renamed) {
        _ = c_sys.unlinkat(parent_fd, tmp_name_z.ptr, 0);
    };

    // Best-effort cleanup of abandoned (unlocked) crash-leftover temps for this leaf.
    _ = sweepUnlockedStaleTemps(allocator, parent_fd, leaf, tmp_name_z) catch 0;

    const target_mode: std.c.mode_t = if (existing_mode) |m|
        @intCast(m & 0o7777)
    else blk_umask: {
        const old_mask = c_sys.umask(0o077);
        _ = c_sys.umask(old_mask);
        break :blk_umask @intCast((@as(u32, 0o666) & ~@as(u32, @intCast(old_mask))) & 0o7777);
    };
    if (c_sys.fchmod(tmp_fd, target_mode) != 0) {
        return mapErrno(std.posix.errno(@as(c_int, -1)));
    }

    for (chunks) |chunk| {
        if (chunk.len > 0) try writeAllFd(tmp_fd, chunk);
    }
    _ = try syncFd(tmp_fd);

    if (created_out) |out| {
        const outcome = try renameNewAtZ(parent_fd, tmp_name_z, parent_fd, leaf_z);
        out.* = switch (outcome) {
            .renamed => true,
            .already_exists => false,
            .unsupported => try writeNewInPlace(parent_fd, leaf_z, chunks, target_mode),
        };
        if (outcome != .renamed) _ = c_sys.unlinkat(parent_fd, tmp_name_z.ptr, 0);
    } else {
        const rrc = c_sys.renameat(parent_fd, tmp_name_z.ptr, parent_fd, leaf_z.ptr);
        if (rrc != 0) return mapErrno(std.posix.errno(rrc));
    }
    renamed = true;
    if (renamed_out) |out| out.* = true;
    _ = std.c.close(tmp_fd);
    fd_closed = true;
    _ = try syncFd(parent_fd);
}

/// For disks that cannot rename without replacing: only the name appears in one step, so another
/// process can see the file before all of its text is there.
fn writeNewInPlace(parent_fd: Fd, leaf_z: [:0]const u8, chunks: []const []const u8, mode: std.c.mode_t) Error!bool {
    const fd = (try openatRawExcl(parent_fd, leaf_z.ptr, .{
        .ACCMODE = .WRONLY,
        .CREAT = true,
        .EXCL = true,
        .NOFOLLOW = true,
        .CLOEXEC = true,
    }, mode)) orelse return false;
    defer _ = std.c.close(fd);
    errdefer _ = c_sys.unlinkat(parent_fd, leaf_z.ptr, 0);
    for (chunks) |chunk| try writeAllFd(fd, chunk);
    _ = try syncFd(fd);
    return true;
}

/// Creates the file `name` in the folder `anchor_fd` in one step. Returns false and changes nothing
/// if something with that name exists, also if another process creates it at the same moment.
pub fn createNewFile(allocator: Allocator, anchor_fd: Fd, name: []const u8, bytes: []const u8) Error!bool {
    if (!isSafePathComponent(name)) return Error.PathEscape;
    if (try existsNoFollowAt(allocator, anchor_fd, name)) return false;
    const parent_fd = if (anchor_fd == CWD)
        std.posix.openatZ(CWD, ".", DIR_FOLLOW_FLAGS, 0) catch |err| return mapPosixOpenErr(err)
    else
        anchor_fd;
    defer if (anchor_fd == CWD) {
        _ = std.c.close(parent_fd);
    };
    var created = false;
    try replaceInParent(allocator, parent_fd, name, &.{bytes}, null, null, &created);
    return created;
}

/// Atomically writes or replaces a file using temp-file + `fchmod` + `syncFd` + `renameat`
/// + parent `syncFd` (design Appendix A).
/// - `.project`/`.field`/`.walk`: creates missing parent folders with no-follow walk,
///   refuses any symlink component or symlink target (`Error.IsSymlink`), keeps the link untouched.
/// - `.typed`/`.home_config`: resolves a symlink target ONCE and replaces the target in its
///   own parent folder (refusing chained symlinks or non-regular targets).
pub fn replaceFile(
    allocator: Allocator,
    anchor_fd: Fd,
    path: []const u8,
    bytes: []const u8,
    policy: Policy,
) Error!void {
    const chunks = [_][]const u8{bytes};
    return replaceFileChunksTracked(allocator, anchor_fd, path, &chunks, policy, null);
}

/// `replaceFile` for a file that the program reads again later. `check.verify(allocator, bytes)` reads
/// the new text with the reader of that file and compares the result with what the caller meant. If it
/// fails, nothing changes. `policy.max_bytes` is the limit of the same reader.
pub fn replaceVerifiedFile(
    allocator: Allocator,
    anchor_fd: Fd,
    path: []const u8,
    bytes: []const u8,
    policy: Policy,
    check: anytype,
) !void {
    if (bytes.len > policy.max_bytes) return Error.TooLarge;
    try check.verify(allocator, bytes);
    return replaceFile(allocator, anchor_fd, path, bytes, policy);
}

/// Same as `replaceFile`, and sets `renamed_out.* = true` immediately after `renameat` commits
/// the replacement and before the trailing parent-directory `syncFd` (#1402).
pub fn replaceFileTracked(
    allocator: Allocator,
    anchor_fd: Fd,
    path: []const u8,
    bytes: []const u8,
    policy: Policy,
    renamed_out: *bool,
) Error!void {
    renamed_out.* = false;
    const chunks = [_][]const u8{bytes};
    return replaceFileChunksTracked(allocator, anchor_fd, path, &chunks, policy, renamed_out);
}

/// Atomically writes or replaces a file from an ordered list of byte slices (avoiding large
/// intermediate concatenation buffers, e.g. for safetensors tensor payloads) using the same
/// temp-file + `fchmod` + `syncFd` + `renameat` + parent `syncFd` path as `replaceFile`.
pub fn replaceFileChunks(
    allocator: Allocator,
    anchor_fd: Fd,
    path: []const u8,
    chunks: []const []const u8,
    policy: Policy,
) Error!void {
    return replaceFileChunksTracked(allocator, anchor_fd, path, chunks, policy, null);
}

/// Opens or creates a regular file for appending (`O_WRONLY | O_CREAT | O_APPEND | O_NOFOLLOW |
/// O_CLOEXEC | O_NONBLOCK | O_NOCTTY`) with permissions `mode` (e.g. `0o600`), refusing any
/// symlink leaf (`Error.IsSymlink`) or non-regular target (`Error.NotRegular`), and writes all
/// `chunks` in order. Re-opening with `O_APPEND` on each call handles external file truncation
/// cleanly and enforces symlink/file-type checks on every write.
pub fn appendChunks(
    allocator: Allocator,
    anchor_fd: Fd,
    path: []const u8,
    chunks: []const []const u8,
    mode: u32,
    policy: Policy,
) Error!void {
    if (allowsFollowLeaf(policy.source)) return Error.PathEscape;
    var parent = try resolveParentForOpen(allocator, anchor_fd, path, policy);
    defer parent.close();

    const leaf_z = try allocator.dupeSentinel(u8, parent.leaf, 0);
    defer allocator.free(leaf_z);

    var had_pre = false;
    var pre_dev: u64 = 0;
    var pre_ino: u64 = 0;
    if (statAtZ(parent.fd, leaf_z.ptr, false)) |pre| {
        if (pre.kind == .symlink) return Error.IsSymlink;
        if (pre.kind != .file) return Error.NotRegular;
        had_pre = true;
        pre_dev = pre.dev;
        pre_ino = pre.ino;
    } else |err| switch (err) {
        Error.NotFound => {},
        else => return err,
    }

    const masked_mode: std.posix.mode_t = @intCast(mode & 0o7777);
    const open_flags: std.posix.O = .{
        .ACCMODE = .WRONLY,
        .CREAT = true,
        .APPEND = true,
        .NOFOLLOW = true,
        .CLOEXEC = true,
        .NONBLOCK = true,
        .NOCTTY = true,
    };
    const fd = std.posix.openatZ(parent.fd, leaf_z.ptr, open_flags, masked_mode) catch |err| {
        return mapPosixOpenErr(err);
    };
    defer _ = std.c.close(fd);

    const post = try fstatFd(fd);
    if (post.kind != .file) return Error.NotRegular;
    if (had_pre and (post.dev != pre_dev or post.ino != pre_ino)) {
        return Error.Changed;
    }
    try clearNonBlock(fd);

    const pre_size = post.size;
    for (chunks) |chunk| {
        if (chunk.len > 0) {
            writeAllFd(fd, chunk) catch |err| {
                // Roll back any partial header/payload bytes written by this call.
                ftruncateFd(fd, pre_size) catch {};
                return err;
            };
        }
    }
}

fn ftruncateFd(fd: Fd, length: u64) Error!void {
    const off: std.c.off_t = std.math.cast(std.c.off_t, length) orelse return Error.TooLarge;
    while (true) {
        const rc = std.c.ftruncate(fd, off);
        if (rc == 0) return;
        const e = std.posix.errno(rc);
        if (e == .INTR) continue;
        return mapErrno(e);
    }
}

/// Opens or creates a regular output file with `O_WRONLY | O_CREAT | O_NOFOLLOW | O_CLOEXEC |
/// O_NONBLOCK | O_NOCTTY` and returns its post-open `Stat` (size and mode) so callers can
/// enforce empty-file and maximum-permission invariants without TOCTOU. Refuses symlink leaves
/// (`Error.IsSymlink`) and non-regular files (`Error.NotRegular`).
pub fn openOutputEmptyOrCreate(
    allocator: Allocator,
    anchor_fd: Fd,
    path: []const u8,
    mode: u32,
    policy: Policy,
) Error!Stat {
    if (allowsFollowLeaf(policy.source)) return Error.PathEscape;
    var parent = try resolveParentForOpen(allocator, anchor_fd, path, policy);
    defer parent.close();

    const leaf_z = try allocator.dupeSentinel(u8, parent.leaf, 0);
    defer allocator.free(leaf_z);

    var had_pre = false;
    var pre_dev: u64 = 0;
    var pre_ino: u64 = 0;
    if (statAtZ(parent.fd, leaf_z.ptr, false)) |pre| {
        if (pre.kind == .symlink) return Error.IsSymlink;
        if (pre.kind != .file) return Error.NotRegular;
        had_pre = true;
        pre_dev = pre.dev;
        pre_ino = pre.ino;
    } else |err| switch (err) {
        Error.NotFound => {},
        else => return err,
    }

    const masked_mode: std.posix.mode_t = @intCast(mode & 0o7777);
    const fd = std.posix.openatZ(parent.fd, leaf_z.ptr, .{
        .ACCMODE = .WRONLY,
        .CREAT = true,
        .NOFOLLOW = true,
        .CLOEXEC = true,
        .NONBLOCK = true,
        .NOCTTY = true,
    }, masked_mode) catch |err| {
        return mapPosixOpenErr(err);
    };
    defer _ = std.c.close(fd);

    const post = try fstatFd(fd);
    if (post.kind != .file) return Error.NotRegular;
    if (had_pre and (post.dev != pre_dev or post.ino != pre_ino)) {
        return Error.Changed;
    }
    return post;
}

/// Stats an existing regular output file without following the leaf symlink (`Error.IsSymlink`
/// on symlink, `Error.NotRegular` on non-regular, `Error.NotFound` if absent).
pub fn statOutput(
    allocator: Allocator,
    anchor_fd: Fd,
    path: []const u8,
    policy: Policy,
) Error!Stat {
    if (allowsFollowLeaf(policy.source)) return Error.PathEscape;
    var parent = try resolveParentForOpen(allocator, anchor_fd, path, policy);
    defer parent.close();

    const leaf_z = try allocator.dupeSentinel(u8, parent.leaf, 0);
    defer allocator.free(leaf_z);

    const st = try statAtZ(parent.fd, leaf_z.ptr, false);
    if (st.kind == .symlink) return Error.IsSymlink;
    if (st.kind != .file) return Error.NotRegular;
    return st;
}

/// Truncates an existing regular output file to `length` bytes (`O_NOFOLLOW`, `fstat` dev/ino
/// verified), refusing symlinks and non-regular files.
pub fn truncateRegular(
    allocator: Allocator,
    anchor_fd: Fd,
    path: []const u8,
    length: u64,
    policy: Policy,
) Error!void {
    if (allowsFollowLeaf(policy.source)) return Error.PathEscape;
    var parent = try resolveParentForOpen(allocator, anchor_fd, path, policy);
    defer parent.close();

    const leaf_z = try allocator.dupeSentinel(u8, parent.leaf, 0);
    defer allocator.free(leaf_z);

    const pre = try statAtZ(parent.fd, leaf_z.ptr, false);
    if (pre.kind == .symlink) return Error.IsSymlink;
    if (pre.kind != .file) return Error.NotRegular;

    const fd = std.posix.openatZ(parent.fd, leaf_z.ptr, .{
        .ACCMODE = .WRONLY,
        .NOFOLLOW = true,
        .CLOEXEC = true,
        .NONBLOCK = true,
        .NOCTTY = true,
    }, 0) catch |err| {
        return mapPosixOpenErr(err);
    };
    defer _ = std.c.close(fd);

    const post = try fstatFd(fd);
    if (post.kind != .file or post.dev != pre.dev or post.ino != pre.ino) {
        return Error.Changed;
    }

    // Clamp to current size so rollback can never zero-extend a file that was already emptied.
    const target_len = @min(post.size, length);
    return ftruncateFd(fd, target_len);
}

fn replaceFileChunksTracked(
    allocator: Allocator,
    anchor_fd: Fd,
    path: []const u8,
    chunks: []const []const u8,
    policy: Policy,
    renamed_out: ?*bool,
) Error!void {
    if (renamed_out) |out| out.* = false;
    if (path.len == 0 or std.mem.indexOfScalar(u8, path, 0) != null) return Error.PathEscape;
    const follow = allowsFollowDirs(policy.source);
    if (!follow) {
        if (policy.source == .entry) {
            if (!isSafePathComponent(path)) return Error.PathEscape;
        } else {
            try validateNoFollowRelPath(path);
        }
    }

    const parts = try splitParentLeaf(path, follow);
    var parent_fd: Fd = anchor_fd;
    var owns_parent = false;
    defer if (owns_parent) {
        _ = std.c.close(parent_fd);
    };

    if (parts.parent.len > 0) {
        const dir = try makeDirBeneath(allocator, anchor_fd, parts.parent, policy);
        parent_fd = dir.fd;
        owns_parent = true;
    } else if (anchor_fd == CWD) {
        parent_fd = std.posix.openatZ(CWD, ".", DIR_FOLLOW_FLAGS, 0) catch |err| {
            return mapPosixOpenErr(err);
        };
        owns_parent = true;
    }

    const leaf_z = try allocator.dupeSentinel(u8, parts.leaf, 0);
    defer allocator.free(leaf_z);

    if (statAtZ(parent_fd, leaf_z.ptr, false)) |st| {
        if (st.kind == .symlink) {
            if (!allowsFollowLeaf(policy.source)) return Error.IsSymlink;
            // `.typed` / `.home_config` / `.entry`: resolve the symlink ONCE and replace
            // the target in its own parent folder.
            const target = try readLinkAt(allocator, parent_fd, parts.leaf);
            defer allocator.free(target);
            const resolved = if (target.len > 0 and target[0] == '/')
                try allocator.dupe(u8, target)
            else if (parts.parent.len > 0)
                try std.fmt.allocPrint(allocator, "{s}/{s}", .{ parts.parent, target })
            else
                try allocator.dupe(u8, target);
            defer allocator.free(resolved);

            const tparts = try splitParentLeaf(resolved, true);
            var tparent_fd: Fd = anchor_fd;
            var owns_tparent = false;
            defer if (owns_tparent) {
                _ = std.c.close(tparent_fd);
            };
            if (tparts.parent.len > 0) {
                const tdir = try openDir(allocator, anchor_fd, tparts.parent, policy);
                tparent_fd = tdir.fd;
                owns_tparent = true;
            } else if (anchor_fd == CWD) {
                tparent_fd = std.posix.openatZ(CWD, ".", DIR_FOLLOW_FLAGS, 0) catch |err| {
                    return mapPosixOpenErr(err);
                };
                owns_tparent = true;
            }
            const tleaf_z = try allocator.dupeSentinel(u8, tparts.leaf, 0);
            defer allocator.free(tleaf_z);

            var tmode: ?u32 = null;
            if (statAtZ(tparent_fd, tleaf_z.ptr, false)) |tst| {
                if (tst.kind == .symlink) return Error.IsSymlink;
                if (tst.kind != .file) return Error.NotRegular;
                tmode = tst.mode;
            } else |err| switch (err) {
                Error.NotFound => {},
                else => return err,
            }
            return replaceInParent(allocator, tparent_fd, tparts.leaf, chunks, tmode, renamed_out, null);
        }
        if (st.kind != .file) return Error.NotRegular;
        return replaceInParent(allocator, parent_fd, parts.leaf, chunks, st.mode, renamed_out, null);
    } else |err| switch (err) {
        Error.NotFound => return replaceInParent(allocator, parent_fd, parts.leaf, chunks, null, renamed_out, null),
        else => return err,
    }
}

fn sweepUnlockedStaleTemps(
    allocator: Allocator,
    parent_fd: Fd,
    name: []const u8,
    skip_name: ?[]const u8,
) Error!usize {
    if (!isSafePathComponent(name)) return Error.PathEscape;
    const prefix = try std.fmt.allocPrint(allocator, ".{s}.fsopen-", .{tempLeafPrefix(name)});
    defer allocator.free(prefix);

    var to_unlink: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (to_unlink.items) |n| allocator.free(n);
        to_unlink.deinit(allocator);
    }

    var it = try iterate(allocator, parent_fd);
    defer it.deinit();
    while (try it.next()) |ent| {
        if (ent.kind == .file and std.mem.startsWith(u8, ent.name, prefix)) {
            if (skip_name) |sk| {
                if (std.mem.eql(u8, ent.name, sk)) continue;
            }
            try to_unlink.ensureUnusedCapacity(allocator, 1);
            to_unlink.appendAssumeCapacity(try allocator.dupe(u8, ent.name));
        }
    }

    var removed: usize = 0;
    for (to_unlink.items) |fname| {
        const z = try allocator.dupeSentinel(u8, fname, 0);
        defer allocator.free(z);
        const cand_fd = openatRaw(parent_fd, z.ptr, .{
            .ACCMODE = .RDONLY,
            .NOFOLLOW = true,
            .CLOEXEC = true,
            .NONBLOCK = true,
            .NOCTTY = true,
        }, 0) catch continue;
        defer _ = std.c.close(cand_fd);
        const cst = fstatFd(cand_fd) catch continue;
        if (cst.kind != .file) continue;
        // Skip temp files still exclusively locked by an active concurrent writer
        // (and fail closed if advisory locking is unsupported on this filesystem).
        const locked = flockTry(cand_fd, true) catch false;
        if (!locked) continue;
        const cur = statAtZ(parent_fd, z.ptr, false) catch continue;
        if (cur.kind != .file or cur.dev != cst.dev or cur.ino != cst.ino) continue;
        if (c_sys.unlinkat(parent_fd, z.ptr, 0) == 0) {
            removed += 1;
        }
    }
    return removed;
}

/// Removes stale crash-leftover temp files matching `.<leaf[0..min(len,240)]>.fsopen-*` in
/// `parent_fd`, preserving any temp file currently locked by an active writer.
pub fn removeStaleTemps(allocator: Allocator, parent_fd: Fd, name: []const u8) Error!usize {
    return sweepUnlockedStaleTemps(allocator, parent_fd, name, null);
}

/// Opens `path` read-only with `O_NOFOLLOW | O_CLOEXEC` and flushes it to durable storage.
pub fn syncFileZ(path: [:0]const u8) Error!SyncMethod {
    const fd = std.posix.openatZ(CWD, path.ptr, .{
        .ACCMODE = .RDONLY,
        .NOFOLLOW = true,
        .CLOEXEC = true,
    }, 0) catch |err| return mapPosixOpenErr(err);
    defer _ = std.c.close(fd);
    return syncFd(fd);
}

/// Opens directory `path` read-only with `O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC` and flushes it.
pub fn syncDirZ(path: [:0]const u8) Error!SyncMethod {
    const fd = std.posix.openatZ(CWD, path.ptr, DIR_NOFOLLOW_FLAGS, 0) catch |err| return mapPosixOpenErr(err);
    defer _ = std.c.close(fd);
    return syncFd(fd);
}

/// Atomically renames `old_path` (under `old_dir_fd`) to `new_path` (under `new_dir_fd`).
pub fn renameAtZ(old_dir_fd: Fd, old_path: [:0]const u8, new_dir_fd: Fd, new_path: [:0]const u8) Error!void {
    aboutToMove(old_dir_fd, old_path, new_path);
    const rc = c_sys.renameat(old_dir_fd, old_path.ptr, new_dir_fd, new_path.ptr);
    if (rc != 0) return mapErrno(std.posix.errno(rc));
}

/// Atomically exchanges two filesystem paths (`renameatx_np(RENAME_SWAP)` on macOS,
/// `renameat2(RENAME_EXCHANGE)` on Linux).
pub fn exchangeZ(from: [:0]const u8, to: [:0]const u8) Error!void {
    return exchangeAtZ(CWD, from, CWD, to);
}

fn exchangeAtZ(from_dir: Fd, from: [:0]const u8, to_dir: Fd, to: [:0]const u8) Error!void {
    aboutToMove(from_dir, from, to);
    switch (builtin.os.tag) {
        .macos => {
            const rc = darwin_sys.renameatx_np(from_dir, from.ptr, to_dir, to.ptr, darwin_sys.RENAME_SWAP);
            if (rc != 0) return mapErrno(std.posix.errno(rc));
        },
        .linux => {
            const from_u: usize = @bitCast(@as(isize, from_dir));
            const to_u: usize = @bitCast(@as(isize, to_dir));
            const rc = std.os.linux.syscall5(.renameat2, from_u, @intFromPtr(from.ptr), to_u, @intFromPtr(to.ptr), LINUX_RENAME_EXCHANGE);
            const e = std.os.linux.errno(rc);
            if (e != .SUCCESS) return mapErrno(e);
        },
        else => return Error.Io,
    }
}

/// Creates a unique temporary directory `<parent>/<prefix>XXXXXX` using `mkdtemp(3)`.
pub fn makeTempDir(allocator: Allocator, parent: []const u8, prefix: []const u8) Error![:0]u8 {
    const path = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}XXXXXX", .{ parent, prefix }, 0);
    errdefer allocator.free(path);
    _ = c_sys.mkdtemp(path.ptr) orelse return mapErrno(std.posix.errno(@as(c_int, -1)));
    return path;
}

/// The next name `<prefix><6-hex>` to try. Another process can have the same one.
fn tempNameAlloc(allocator: Allocator, prefix: []const u8, attempt: u32) Allocator.Error![:0]u8 {
    const pid: u32 = @bitCast(c_sys.getpid());
    const seq = g_tmp_seq.fetchAdd(1, .monotonic);
    const tag: u24 = @truncate((seq ^ (@as(u64, pid) << 8)) +% attempt);
    return std.fmt.allocPrintSentinel(allocator, "{s}{x:0>6}", .{ prefix, tag }, 0);
}

/// Creates a unique empty directory `<prefix><6-hex>` directly under `dir_fd` via `mkdirat(2)`
/// (retrying on `EEXIST`) and returns its leaf name.
pub fn makeTempDirAt(allocator: Allocator, dir_fd: Fd, prefix: []const u8) Error![:0]u8 {
    if (!isSafePathComponent(prefix)) return Error.PathEscape;
    var attempt: u32 = 0;
    while (attempt < 64) : (attempt += 1) {
        const candidate = try tempNameAlloc(allocator, prefix, attempt);
        const rc = c_sys.mkdirat(dir_fd, candidate.ptr, 0o700);
        if (rc == 0) return candidate;
        const e = std.posix.errno(rc);
        allocator.free(candidate);
        if (e == .EXIST) continue;
        return mapErrno(e);
    }
    return Error.Io;
}

/// Creates a symbolic link `link_path` (relative to `dir_fd`) pointing to `target`.
pub fn createSymlinkAtZ(dir_fd: Fd, target: [:0]const u8, link_path: [:0]const u8) Error!void {
    const rc = c_sys.symlinkat(target.ptr, dir_fd, link_path.ptr);
    if (rc != 0) return mapErrno(std.posix.errno(rc));
}

/// Creates a unique symbolic link `<prefix><6-hex>` directly under `dir_fd` pointing to `target`
/// (retrying on `EEXIST`) and returns its leaf name.
pub fn createUniqueSymlinkAt(allocator: Allocator, dir_fd: Fd, prefix: []const u8, target: []const u8) Error![:0]u8 {
    if (!isSafePathComponent(prefix)) return Error.PathEscape;
    if (target.len == 0 or std.mem.indexOfScalar(u8, target, 0) != null) return Error.PathEscape;
    const target_z = try allocator.dupeSentinel(u8, target, 0);
    defer allocator.free(target_z);
    var attempt: u32 = 0;
    while (attempt < 64) : (attempt += 1) {
        const candidate = try tempNameAlloc(allocator, prefix, attempt);
        const rc = c_sys.symlinkat(target_z.ptr, dir_fd, candidate.ptr);
        if (rc == 0) return candidate;
        const e = std.posix.errno(rc);
        allocator.free(candidate);
        if (e == .EXIST) continue;
        return mapErrno(e);
    }
    return Error.Io;
}

/// Unlinks a file (`remove_dir = false`) or empty directory (`remove_dir = true`) relative to `dir_fd`.
pub fn unlinkAtZ(dir_fd: Fd, name: [:0]const u8, remove_dir: bool) Error!void {
    const flags: c_int = if (remove_dir) AT_REMOVEDIR else 0;
    const rc = c_sys.unlinkat(dir_fd, name.ptr, flags);
    if (rc != 0) return mapErrno(std.posix.errno(rc));
}

/// Unlinks `name` under `dir_fd`, returning `false` ONLY when `ENOENT`; all other errors propagate.
pub fn unlinkOptionalAtZ(dir_fd: Fd, name: [:0]const u8, remove_dir: bool) Error!bool {
    const flags: c_int = if (remove_dir) AT_REMOVEDIR else 0;
    const rc = c_sys.unlinkat(dir_fd, name.ptr, flags);
    if (rc == 0) return true;
    const e = std.posix.errno(rc);
    if (e == .NOENT) return false;
    return mapErrno(e);
}

/// Best-effort removal of an empty directory `name` under `dir_fd`; returns `true` if removed.
pub fn tryRemoveEmptyDirAtZ(dir_fd: Fd, name: [:0]const u8) bool {
    return c_sys.unlinkat(dir_fd, name.ptr, AT_REMOVEDIR) == 0;
}

/// Unlinks `name` under `dir_fd`, temporarily relaxing `dir_fd` mode with `0o700` on `EACCES`/`EPERM`.
pub fn unlinkWithWritableParentAtZ(dir_fd: Fd, name: [:0]const u8, remove_dir: bool) Error!void {
    const flags: c_int = if (remove_dir) AT_REMOVEDIR else 0;
    const rc = c_sys.unlinkat(dir_fd, name.ptr, flags);
    if (rc == 0) return;
    const e = std.posix.errno(rc);
    if (e == .ACCES or e == .PERM) {
        const st = try fstatFd(dir_fd);
        const orig_mode: std.c.mode_t = @intCast(st.mode & 0o7777);
        const rc_ch = c_sys.fchmod(dir_fd, orig_mode | 0o700);
        if (rc_ch != 0) return mapErrno(std.posix.errno(rc_ch));
        defer _ = c_sys.fchmod(dir_fd, orig_mode);
        const rc2 = c_sys.unlinkat(dir_fd, name.ptr, flags);
        if (rc2 == 0) return;
        return mapErrno(std.posix.errno(rc2));
    }
    return mapErrno(e);
}

/// Updates the permission mode bits of an open file or directory descriptor via `fchmod(2)`.
pub fn chmodFd(fd: Fd, mode: u32) Error!void {
    const rc = c_sys.fchmod(fd, @intCast(mode));
    if (rc != 0) return mapErrno(std.posix.errno(rc));
}

/// Best-effort permission mode update on an open descriptor (used before recursive staging teardown).
pub fn tryChmodFd(fd: Fd, mode: u32) void {
    _ = c_sys.fchmod(fd, @intCast(mode));
}

/// Updates the permission mode bits of `name` under `dir_fd` via `fchmodat(2)`.
pub fn chmodAtZ(dir_fd: Fd, name: [:0]const u8, mode: u32) Error!void {
    const rc = c_sys.fchmodat(dir_fd, name.ptr, @intCast(mode), 0);
    if (rc != 0) return mapErrno(std.posix.errno(rc));
}

/// Updates the permission mode bits of directory `name` under `dir_fd` without following symlinks.
/// Refuses symlinks (`Error.IsSymlink`) and non-directories (`Error.NotDir`).
pub fn chmodDirNoFollowAtZ(dir_fd: Fd, name: [:0]const u8, mode: u32) Error!void {
    const st = try statAtZ(dir_fd, name.ptr, false);
    if (st.kind == .symlink) return Error.IsSymlink;
    if (st.kind != .directory) return Error.NotDir;
    const flags: c_int = if (builtin.os.tag == .macos) std.c.AT.SYMLINK_NOFOLLOW else 0;
    const rc = c_sys.fchmodat(dir_fd, name.ptr, @intCast(mode), flags);
    if (rc != 0) return mapErrno(std.posix.errno(rc));
}

/// Opens directory `path` (`.typed` if absolute, `.project` if relative) and applies `fchmod(2)`.
pub fn chmodDirPath(allocator: Allocator, path: []const u8, mode: u32) Error!void {
    var dir = if (path.len > 0 and path[0] == '/')
        try openDir(allocator, CWD, path, .{ .source = .typed, .max_bytes = 0 })
    else
        try openDir(allocator, CWD, path, .{ .source = .project, .max_bytes = 0 });
    defer dir.close();
    try chmodFd(dir.fd, mode);
}

/// Changes the process working directory to the already-opened directory descriptor `dir_fd`.
pub fn changeDirFd(dir_fd: Fd) Error!void {
    const rc = c_sys.fchdir(dir_fd);
    if (rc != 0) return mapErrno(std.posix.errno(rc));
}

/// Opens `path` as a `.typed` directory and switches the process working directory to it via `fchdir(2)`.
pub fn changeDirPath(allocator: Allocator, path: []const u8) Error!void {
    var dir = try openDir(allocator, CWD, path, .{ .source = .typed, .max_bytes = 0 });
    defer dir.close();
    try changeDirFd(dir.fd);
}

/// Best-effort `realpath(3)` returning `null` on any non-OOM filesystem failure (for ceiling/display paths).
pub fn canonicalPathBestEffort(allocator: Allocator, path: []const u8) Allocator.Error!?[]u8 {
    return canonicalPath(allocator, path) catch |err| switch (err) {
        Error.OutOfMemory => return error.OutOfMemory,
        else => null,
    };
}

/// Returns `true` if `path` (following symlinks, as for PATH lookup) is a regular file
/// with execute permission for the calling process.
pub fn isExecutableFile(allocator: Allocator, path: []const u8) Allocator.Error!bool {
    const path_z = try allocator.dupeSentinel(u8, path, 0);
    defer allocator.free(path_z);
    if (std.c.access(path_z.ptr, std.c.X_OK) != 0) return false;
    const st = statFollow(allocator, CWD, path) catch |err| return if (err == Error.OutOfMemory) error.OutOfMemory else false;
    return st.kind == .file;
}

/// Fails if this process has no permission to make a new entry in the open folder `dir_fd`, or if its
/// disk is read-only. Success is no promise: a full disk or a special rule can still stop the write.
pub fn checkNewEntryAllowed(dir_fd: Fd) Error!void {
    const rc = c_sys.faccessat(dir_fd, ".", std.c.W_OK | std.c.X_OK, 0);
    if (rc != 0) return mapErrno(std.posix.errno(rc));
}

pub const LockMode = enum {
    shared,
    exclusive,
    try_exclusive,
};

/// Advisory `flock(2)` guard anchored to an open regular file descriptor.
pub const FileLock = struct {
    fd: Fd,

    pub fn release(self: *FileLock) void {
        if (self.fd >= 0) {
            _ = c_sys.flock(self.fd, LOCK_UN);
            _ = std.c.close(self.fd);
            self.fd = -1;
        }
    }
};

/// Opens single-component lock file `name` under `dir_fd` with `O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK`.
/// - `create_rw = true`: opens or creates (`0o600`) read-write for writers.
/// - `create_rw = false`: opens read-only without creating (ROFS-safe); returns `null` if absent.
/// Fails closed with `Error.IsSymlink` / `Error.NotRegular` on non-regular entries.
pub fn openLockFileAt(allocator: Allocator, dir_fd: Fd, name: []const u8, create_rw: bool) Error!?Fd {
    if (!isSafePathComponent(name)) return Error.PathEscape;
    const name_z = try allocator.dupeSentinel(u8, name, 0);
    defer allocator.free(name_z);
    const fd = if (create_rw)
        try openatRaw(dir_fd, name_z.ptr, .{
            .ACCMODE = .RDWR,
            .CREAT = true,
            .NOFOLLOW = true,
            .CLOEXEC = true,
            .NONBLOCK = true,
        }, 0o600)
    else
        openatRaw(dir_fd, name_z.ptr, .{
            .ACCMODE = .RDONLY,
            .NOFOLLOW = true,
            .CLOEXEC = true,
            .NONBLOCK = true,
        }, 0) catch |err| switch (err) {
            Error.NotFound => return null,
            else => return err,
        };
    errdefer _ = std.c.close(fd);

    const st = try fstatFd(fd);
    if (st.kind != .file) return Error.NotRegular;
    return fd;
}

/// Non-blocking `flock(2)` attempt (`LOCK_NB`). Returns `true` if acquired, `false` if contended.
pub fn flockTry(fd: Fd, exclusive: bool) Error!bool {
    const op: c_int = (if (exclusive) LOCK_EX else LOCK_SH) | LOCK_NB;
    while (true) {
        const rc = c_sys.flock(fd, op);
        if (rc == 0) return true;
        const e = std.posix.errno(rc);
        if (e == .INTR) continue;
        if (e == .AGAIN) return false;
        return mapErrno(e);
    }
}

/// Blocking `flock(2)` acquisition (retries `EINTR`).
pub fn flockBlocking(fd: Fd, exclusive: bool) Error!void {
    const op: c_int = if (exclusive) LOCK_EX else LOCK_SH;
    while (true) {
        const rc = c_sys.flock(fd, op);
        if (rc == 0) return;
        const e = std.posix.errno(rc);
        if (e == .INTR) continue;
        return mapErrno(e);
    }
}

/// Reads the PID line stored in a lock file via `pread` at offset 0.
/// Returns `"unknown"` if the file is empty, unreadable, or contains non-digits.
pub fn preadPidLine(fd: Fd, buf: []u8) []const u8 {
    if (buf.len == 0) return "unknown";
    const n_rc = std.c.pread(fd, buf.ptr, buf.len, 0);
    if (n_rc <= 0) return "unknown";
    const trimmed = std.mem.trim(u8, buf[0..@intCast(n_rc)], " \t\r\n");
    if (trimmed.len == 0) return "unknown";
    for (trimmed) |c| {
        if (!std.ascii.isDigit(c)) return "unknown";
    }
    return trimmed;
}

/// Best-effort diagnostic write of the current process PID into an exclusively locked file.
pub fn writePidLine(fd: Fd) void {
    var buf: [32]u8 = undefined;
    const pid = std.c.getpid();
    const line = std.fmt.bufPrint(&buf, "{d}\n", .{pid}) catch return;
    _ = std.c.ftruncate(fd, 0);
    _ = std.c.pwrite(fd, line.ptr, line.len, 0);
}

/// Wraps an already-open `Fd` for `std.process.SpawnOptions.inherit_files` without exposing
/// `std.Io.File` outside `fsopen`.
pub fn asInheritFile(fd: Fd) std.Io.File {
    return .{ .handle = fd, .flags = .{ .nonblocking = false } };
}

/// Opens a directory under `dir_fd` according to `policy`, returning `null` if absent (`ENOENT`).
/// All other errors (including `IsSymlink`, `NotDir`, `PathEscape`, `AccessDenied`) propagate.
pub fn openDirOptional(allocator: Allocator, dir_fd: Fd, path: []const u8, policy: Policy) Error!?Dir {
    return openDir(allocator, dir_fd, path, policy) catch |err| switch (err) {
        Error.NotFound => null,
        else => return err,
    };
}

/// Returns `true` if `name` exists under `dir_fd` (`lstat` / `O_NOFOLLOW`, any file type
/// including symlinks/FIFOs), `false` if absent (`ENOENT`). Propagates other errors.
pub fn existsNoFollowAt(allocator: Allocator, dir_fd: Fd, name: []const u8) Error!bool {
    _ = statNoFollow(allocator, dir_fd, name) catch |err| switch (err) {
        Error.NotFound => return false,
        else => return err,
    };
    return true;
}

/// Opens (or creates `0o600`) single-component lock file `name` under `dir_fd`, without locking it.
///
/// For `mode == .shared` ONLY, if the open for writing fails with `Error.ReadOnlyFs` (`EROFS`),
/// falls back to `O_RDONLY` without creating the file (returning `null` if the lock file is
/// absent on the read-only mount). NEVER falls back on `Error.AccessDenied` (`EACCES`):
/// on `EACCES` another process may still write, so failing closed is required (#1628).
pub fn openLockFileForModeAt(allocator: Allocator, dir_fd: Fd, name: []const u8, mode: LockMode) Error!?Fd {
    return openLockFileAt(allocator, dir_fd, name, true) catch |err| {
        if (mode == .shared and err == Error.ReadOnlyFs) return openLockFileAt(allocator, dir_fd, name, false);
        return err;
    };
}

/// Opens the lock file as `openLockFileForModeAt` does and acquires an advisory `flock(2)`.
///
/// Returns `null` ONLY for `.try_exclusive` when contended, or `.shared` on a read-only mount
/// when `name` does not exist.
pub fn openAndLockAt(allocator: Allocator, dir_fd: Fd, name: []const u8, mode: LockMode) Error!?FileLock {
    const fd = (try openLockFileForModeAt(allocator, dir_fd, name, mode)) orelse return null;
    errdefer _ = std.c.close(fd);

    const op: c_int = switch (mode) {
        .shared => LOCK_SH,
        .exclusive => LOCK_EX,
        .try_exclusive => LOCK_EX | LOCK_NB,
    };
    while (true) {
        const rc = c_sys.flock(fd, op);
        if (rc == 0) return FileLock{ .fd = fd };
        const e = std.posix.errno(rc);
        if (e == .INTR) continue;
        if (mode == .try_exclusive and e == .AGAIN) {
            _ = std.c.close(fd);
            return null;
        }
        return mapErrno(e);
    }
}

pub const RenameExclOutcome = enum {
    renamed,
    already_exists,
};

const RenameNewOutcome = enum { renamed, already_exists, unsupported };

fn renameNewAtZ(
    old_dir_fd: Fd,
    old_name: [:0]const u8,
    new_dir_fd: Fd,
    new_name: [:0]const u8,
) Error!RenameNewOutcome {
    if (!isTreeEntryName(old_name) or !isTreeEntryName(new_name)) return Error.PathEscape;
    aboutToMove(old_dir_fd, old_name, new_name);
    switch (builtin.os.tag) {
        .macos => {
            const rc = darwin_sys.renameatx_np(old_dir_fd, old_name.ptr, new_dir_fd, new_name.ptr, darwin_sys.RENAME_EXCL);
            if (rc == 0) return .renamed;
            const e = std.posix.errno(rc);
            return switch (e) {
                .EXIST => .already_exists,
                .INVAL, .OPNOTSUPP => .unsupported,
                else => mapErrno(e),
            };
        },
        .linux => {
            const old_u: usize = @bitCast(@as(isize, old_dir_fd));
            const new_u: usize = @bitCast(@as(isize, new_dir_fd));
            const rc = std.os.linux.syscall5(
                .renameat2,
                old_u,
                @intFromPtr(old_name.ptr),
                new_u,
                @intFromPtr(new_name.ptr),
                LINUX_RENAME_NOREPLACE,
            );
            const e = std.os.linux.errno(rc);
            return switch (e) {
                .SUCCESS => .renamed,
                .EXIST => .already_exists,
                .INVAL, .NOSYS, .OPNOTSUPP => .unsupported,
                else => mapErrno(e),
            };
        },
        else => return .unsupported,
    }
}

/// Atomically renames single-component `old_name` (under `old_dir_fd`) to `new_name`
/// (under `new_dir_fd`) ONLY if `new_name` does not already exist:
/// - macOS: `renameatx_np(..., RENAME_EXCL)`
/// - Linux: `renameat2(..., RENAME_NOREPLACE)`
/// Returns `.already_exists` on `EEXIST` without touching the existing destination.
pub fn renameExclusiveAtZ(
    old_dir_fd: Fd,
    old_name: [:0]const u8,
    new_dir_fd: Fd,
    new_name: [:0]const u8,
) Error!RenameExclOutcome {
    return switch (try renameNewAtZ(old_dir_fd, old_name, new_dir_fd, new_name)) {
        .renamed => .renamed,
        .already_exists => .already_exists,
        .unsupported => Error.Io,
    };
}

/// Creates a single-component child directory under `dir_fd` with `mode` (if absent)
/// and opens it with `O_NOFOLLOW`. Checks existence before `mkdirat` (matching
/// `makeDirBeneath`) so already-existing directories on read-only mounts open cleanly (#1628).
pub fn createAndOpenDirAt(allocator: Allocator, dir_fd: Fd, name: []const u8, mode: u32) Error!Dir {
    if (!isSafePathComponent(name)) return Error.PathEscape;
    const name_z = try allocator.dupeSentinel(u8, name, 0);
    defer allocator.free(name_z);
    if (statAtZ(dir_fd, name_z.ptr, false)) |st| {
        if (st.kind == .symlink) return Error.IsSymlink;
        if (st.kind != .directory) return Error.NotDir;
    } else |err| switch (err) {
        Error.NotFound => {
            const rc = c_sys.mkdirat(dir_fd, name_z.ptr, @intCast(mode));
            if (rc != 0) {
                const e = std.posix.errno(rc);
                if (e != .EXIST) return mapErrno(e);
            }
        },
        else => return err,
    }
    const fd = try openatRaw(dir_fd, name_z.ptr, DIR_NOFOLLOW_FLAGS, 0);
    return Dir{ .fd = fd };
}

pub const CloneMode = enum {
    clonefile,
    ficlone,
    copy,

    pub fn label(self: CloneMode) []const u8 {
        return switch (self) {
            .clonefile => "clonefile",
            .ficlone => "ficlone",
            .copy => "copy",
        };
    }
};

pub const CloneOptions = struct {
    /// Forces the handle-based regular-file copy fallback (used by tests to verify fallback parity).
    force_copy_fallback: bool = false,
    /// When true, recreates relative symlinks verbatim via `symlinkat` (still refusing absolute targets).
    preserve_relative_symlinks: bool = false,
    /// The modes of the copies. `.digest` keeps the digest of an installed package, which may hold
    /// read-only files and folders.
    mode_use: TreeModeUse = .copy,
};

fn copyFileHandleStream(src_fd: Fd, dst_fd: Fd) Error!void {
    var buf: [64 * 1024]u8 = undefined;
    while (true) {
        const n_rc = std.c.read(src_fd, &buf, buf.len);
        if (n_rc == 0) return;
        if (n_rc < 0) {
            const e = std.posix.errno(n_rc);
            if (e == .INTR) continue;
            return mapErrno(e);
        }
        try writeAllFd(dst_fd, buf[0..@intCast(n_rc)]);
    }
}

pub const TreeModeUse = enum {
    /// What the digest of a tree covers.
    digest,
    /// The same for a tree in the shared store, where the owner's write bits were taken away.
    digest_of_stored,
    /// A copy that its owner can change.
    copy,
    /// A tree in the shared store: nobody changes it by accident.
    stored,
};

/// The single owner of the permission bits of package trees. Copying, storing and hashing must agree
/// on them, or a stored tree does not match its own digest: for every mode,
/// `stored` after `copy` has the same `digest_of_stored` as the copy.
/// Group-write is left out everywhere, because it depends on the umask.
pub fn treeMode(mode: u32, is_dir: bool, use: TreeModeUse) u32 {
    const kept = mode & 0o7757;
    return switch (use) {
        .digest => kept,
        .digest_of_stored => kept | 0o200,
        .copy => kept | @as(u32, if (is_dir) 0o700 else 0o600),
        .stored => (kept & ~@as(u32, 0o200)) | @as(u32, if (is_dir) 0o500 else 0o400),
    };
}

/// The bits that the digest covers for a file or folder that git or a download makes under `umask`. Only
/// whether the owner can execute it comes from the package.
pub fn freshTreeMode(mode: u32, is_dir: bool, umask: u32) u32 {
    const all: u32 = if (is_dir or mode & 0o100 != 0) 0o777 else 0o666;
    return treeMode(all & ~umask, is_dir, .digest);
}

fn cloneOrCopyFileAt(
    src_dir_fd: Fd,
    dst_dir_fd: Fd,
    name_z: [:0]const u8,
    src_mode: u32,
    opts: CloneOptions,
) Error!CloneMode {
    const dst_mode = treeMode(src_mode, false, opts.mode_use);

    if (!opts.force_copy_fallback and builtin.os.tag == .macos) {
        const rc = darwin_sys.clonefileat(src_dir_fd, name_z.ptr, dst_dir_fd, name_z.ptr, darwin_sys.CLONE_NOFOLLOW);
        if (rc == 0) {
            const ch_rc = c_sys.fchmodat(dst_dir_fd, name_z.ptr, @intCast(dst_mode), std.c.AT.SYMLINK_NOFOLLOW);
            if (ch_rc != 0) return mapErrno(std.posix.errno(ch_rc));
            return .clonefile;
        }
        const e = std.posix.errno(rc);
        switch (e) {
            .XDEV, .OPNOTSUPP, .INVAL => {},
            else => return mapErrno(e),
        }
    }

    const src_fd = std.posix.openatZ(src_dir_fd, name_z.ptr, .{
        .ACCMODE = .RDONLY,
        .NOFOLLOW = true,
        .NONBLOCK = true,
        .NOCTTY = true,
        .CLOEXEC = true,
    }, 0) catch |err| return mapPosixOpenErr(err);
    defer _ = std.c.close(src_fd);

    const st = try fstatFd(src_fd);
    if (st.kind != .file) return Error.NotRegular;

    const dst_fd = try openatRaw(dst_dir_fd, name_z.ptr, .{
        .ACCMODE = .WRONLY,
        .CREAT = true,
        .EXCL = true,
        .NOFOLLOW = true,
        .CLOEXEC = true,
    }, @intCast(dst_mode));
    defer _ = std.c.close(dst_fd);

    if (!opts.force_copy_fallback and builtin.os.tag == .linux) {
        const dst_u: usize = @bitCast(@as(isize, dst_fd));
        const src_u: usize = @bitCast(@as(isize, src_fd));
        const ioctl_rc = std.os.linux.syscall3(.ioctl, dst_u, LINUX_FICLONE, src_u);
        const e = std.os.linux.errno(ioctl_rc);
        if (e == .SUCCESS) {
            try chmodFd(dst_fd, dst_mode);
            return .ficlone;
        }
        switch (e) {
            .XDEV, .OPNOTSUPP, .INVAL, .NOSYS => {},
            else => return mapErrno(e),
        }
    }

    try copyFileHandleStream(src_fd, dst_fd);
    try chmodFd(dst_fd, dst_mode);
    return .copy;
}

fn cloneOrCopyTreeRec(
    allocator: Allocator,
    src_dir_fd: Fd,
    dst_dir_fd: Fd,
    opts: CloneOptions,
    depth: usize,
    used_mode: *?CloneMode,
) Error!void {
    if (depth > MAX_TREE_DEPTH) return Error.PathEscape;
    var it = try iterate(allocator, src_dir_fd);
    defer it.deinit();
    while (try it.next()) |ent| {
        if (!isTreeEntryName(ent.name)) return Error.PathEscape;
        const name_z = try allocator.dupeSentinel(u8, ent.name, 0);
        defer allocator.free(name_z);
        switch (ent.kind) {
            .directory => {
                const mk_rc = c_sys.mkdirat(dst_dir_fd, name_z.ptr, 0o700);
                if (mk_rc != 0) return mapErrno(std.posix.errno(mk_rc));
                const sub_src = std.posix.openatZ(src_dir_fd, name_z.ptr, DIR_NOFOLLOW_FLAGS, 0) catch |err| return mapPosixOpenErr(err);
                defer _ = std.c.close(sub_src);
                const sub_dst = std.posix.openatZ(dst_dir_fd, name_z.ptr, DIR_NOFOLLOW_FLAGS, 0) catch |err| return mapPosixOpenErr(err);
                defer _ = std.c.close(sub_dst);
                try cloneOrCopyTreeRec(allocator, sub_src, sub_dst, opts, depth + 1, used_mode);
                // Last: a read-only folder takes no new entries.
                try chmodFd(sub_dst, treeMode(ent.stat.mode, true, opts.mode_use));
            },
            .file => {
                const m = try cloneOrCopyFileAt(src_dir_fd, dst_dir_fd, name_z, ent.stat.mode, opts);
                if (used_mode.* == null or m == .copy) {
                    used_mode.* = m;
                }
            },
            .symlink => {
                if (!opts.preserve_relative_symlinks) return Error.IsSymlink;
                const target = try readLinkAt(allocator, src_dir_fd, ent.name);
                defer allocator.free(target);
                if (target.len == 0 or target[0] == '/') return Error.IsSymlink;
                const target_z = try allocator.dupeSentinel(u8, target, 0);
                defer allocator.free(target_z);
                const sl_rc = c_sys.symlinkat(target_z.ptr, dst_dir_fd, name_z.ptr);
                if (sl_rc != 0) return mapErrno(std.posix.errno(sl_rc));
            },
            .other => return Error.NotRegular,
        }
    }
}

/// Recursively materializes a verified directory tree from `src_dir_fd` into empty directory
/// `dst_dir_fd` using handle-based CoW clone (`clonefileat(CLONE_NOFOLLOW)` on macOS,
/// `ioctl(FICLONE)` on Linux) with a handle-based regular-file copy fallback on cross-FS or
/// unsupported filesystems. Never creates hard links and always refuses special files and
/// absolute symlinks; by default refuses all symlinks, or recreates relative symlinks verbatim
/// when `opts.preserve_relative_symlinks` is true (callers verify tree containment separately
/// via `admitTree`, `checkNoEscapingSymlinksRec`, and digest checks). Destination files and
/// directories get the mode that `treeMode` gives for `opts.mode_use`.
pub fn cloneOrCopyTreeAt(
    allocator: Allocator,
    src_dir_fd: Fd,
    dst_dir_fd: Fd,
    opts: CloneOptions,
) Error!CloneMode {
    var used_mode: ?CloneMode = null;
    try cloneOrCopyTreeRec(allocator, src_dir_fd, dst_dir_fd, opts, 0, &used_mode);
    if (used_mode) |m| return m;
    if (opts.force_copy_fallback) return .copy;
    return switch (builtin.os.tag) {
        .macos => .clonefile,
        .linux => .ficlone,
        else => .copy,
    };
}

fn chmodTreeReadOnlyRec(allocator: Allocator, dir_fd: Fd, depth: usize) Error!void {
    if (depth > MAX_TREE_DEPTH) return Error.PathEscape;
    var it = try iterate(allocator, dir_fd);
    defer it.deinit();
    while (try it.next()) |ent| {
        if (!isTreeEntryName(ent.name)) return Error.PathEscape;
        const name_z = try allocator.dupeSentinel(u8, ent.name, 0);
        defer allocator.free(name_z);
        switch (ent.kind) {
            .directory => {
                const sub = std.posix.openatZ(dir_fd, name_z.ptr, DIR_NOFOLLOW_FLAGS, 0) catch |err| return mapPosixOpenErr(err);
                defer _ = std.c.close(sub);
                try chmodTreeReadOnlyRec(allocator, sub, depth + 1);
                try chmodFd(sub, treeMode(ent.stat.mode, true, .stored));
            },
            .file => {
                const fd = std.posix.openatZ(dir_fd, name_z.ptr, .{
                    .ACCMODE = .RDONLY,
                    .NOFOLLOW = true,
                    .NONBLOCK = true,
                    .NOCTTY = true,
                    .CLOEXEC = true,
                }, 0) catch |err| return mapPosixOpenErr(err);
                defer _ = std.c.close(fd);
                const st = try fstatFd(fd);
                if (st.kind != .file) return Error.NotRegular;
                try chmodFd(fd, treeMode(ent.stat.mode, false, .stored));
            },
            .symlink => {},
            .other => return Error.NotRegular,
        }
    }
}

/// Recursively gives every regular file and subdirectory in `dir_fd` the `.stored` mode of
/// `treeMode`: read-only for its owner and group (post-order). Leaves `dir_fd` itself writable so it can be
/// renamed across parent directories (which updates `..`); call `chmodFd(dir_fd, 0o555)` or
/// `chmodDirNoFollowAtZ` after the rename. Refuses symlinks.
pub fn chmodTreeChildrenReadOnlyAt(allocator: Allocator, dir_fd: Fd) Error!void {
    try chmodTreeReadOnlyRec(allocator, dir_fd, 0);
}

/// Like `chmodTreeChildrenReadOnlyAt`, and then sets `dir_fd` itself to `0555`.
pub fn chmodTreeReadOnlyAt(allocator: Allocator, dir_fd: Fd) Error!void {
    try chmodTreeReadOnlyRec(allocator, dir_fd, 0);
    try chmodFd(dir_fd, 0o555);
}

fn chmodTreeWritableRec(allocator: Allocator, dir_fd: Fd, depth: usize) Error!void {
    if (depth > MAX_TREE_DEPTH) return Error.PathEscape;
    try chmodFd(dir_fd, 0o700);
    var it = try iterate(allocator, dir_fd);
    defer it.deinit();
    while (try it.next()) |ent| {
        if (!isTreeEntryName(ent.name)) return Error.PathEscape;
        const name_z = try allocator.dupeSentinel(u8, ent.name, 0);
        defer allocator.free(name_z);
        switch (ent.kind) {
            .directory => {
                const sub = std.posix.openatZ(dir_fd, name_z.ptr, DIR_NOFOLLOW_FLAGS, 0) catch |err| return mapPosixOpenErr(err);
                defer _ = std.c.close(sub);
                try chmodTreeWritableRec(allocator, sub, depth + 1);
            },
            .file => {
                const rw_mode: u32 = if ((ent.stat.mode & 0o111) != 0) 0o700 else 0o600;
                const fd = std.posix.openatZ(dir_fd, name_z.ptr, .{
                    .ACCMODE = .RDONLY,
                    .NOFOLLOW = true,
                    .NONBLOCK = true,
                    .NOCTTY = true,
                    .CLOEXEC = true,
                }, 0) catch |err| return mapPosixOpenErr(err);
                defer _ = std.c.close(fd);
                const st = try fstatFd(fd);
                if (st.kind == .file) try chmodFd(fd, rw_mode);
            },
            .symlink, .other => {},
        }
    }
}

/// Recursively restores owner write/execute permissions (`0700` dirs, `0600`/`0700` files)
/// in pre-order so a read-only store or staging tree can be deleted cleanly.
pub fn chmodTreeWritableAt(allocator: Allocator, dir_fd: Fd) Error!void {
    try chmodTreeWritableRec(allocator, dir_fd, 0);
}

fn fsyncLeafFd(fd: Fd) Error!void {
    try aboutToFlush(fd, false);
    const rc = c_sys.fsync(fd);
    if (rc == 0) return;
    const err = std.posix.errno(rc);
    if (isUnsupportedSyncErr(err)) return;
    return mapErrno(err);
}

fn syncTreeRec(allocator: Allocator, dir_fd: Fd, depth: usize) Error!void {
    if (depth > MAX_TREE_DEPTH) return Error.PathEscape;
    var it = try iterate(allocator, dir_fd);
    defer it.deinit();
    while (try it.next()) |ent| {
        if (!isTreeEntryName(ent.name)) return Error.PathEscape;
        const name_z = try allocator.dupeSentinel(u8, ent.name, 0);
        defer allocator.free(name_z);
        switch (ent.kind) {
            .directory => {
                const sub = std.posix.openatZ(dir_fd, name_z.ptr, DIR_NOFOLLOW_FLAGS, 0) catch |err| return mapPosixOpenErr(err);
                defer _ = std.c.close(sub);
                try syncTreeRec(allocator, sub, depth + 1);
            },
            .file => {
                const fd = std.posix.openatZ(dir_fd, name_z.ptr, .{
                    .ACCMODE = .RDONLY,
                    .NOFOLLOW = true,
                    .NONBLOCK = true,
                    .NOCTTY = true,
                    .CLOEXEC = true,
                }, 0) catch |err| return mapPosixOpenErr(err);
                defer _ = std.c.close(fd);
                try fsyncLeafFd(fd);
            },
            // The flush of their folder writes them; a pipe or a socket has no data of its own.
            .symlink, .other => {},
        }
    }
    try fsyncLeafFd(dir_fd);
}

pub const TreeMove = enum {
    /// The two names change places.
    exchange,
    /// Like `rename(2)`: an empty folder with the new name is replaced.
    put,
    /// Only if the new name is free.
    put_new,
};

/// The one way to make a new tree reachable: flushes the folder `name` (one name below `src_fd`) with
/// everything in it, and then moves it to `dst_name` below `dst_fd`, so a power cut after the move cannot
/// leave empty or missing files. If the flush fails, nothing moves. `.already_exists` comes only from
/// `.put_new`. The caller flushes the two parent folders after the move.
pub fn flushAndMoveTreeAt(
    allocator: Allocator,
    src_fd: Fd,
    name: [:0]const u8,
    dst_fd: Fd,
    dst_name: [:0]const u8,
    how: TreeMove,
) Error!RenameExclOutcome {
    if (!isTreeEntryName(name) or !isTreeEntryName(dst_name)) return Error.PathEscape;
    {
        const tree = std.posix.openatZ(src_fd, name.ptr, DIR_NOFOLLOW_FLAGS, 0) catch |err| return mapPosixOpenErr(err);
        defer _ = std.c.close(tree);
        try syncTreeRec(allocator, tree, 0);
        // On macOS only this reaches the drive, and it covers every `fsync` before it.
        _ = try syncFd(tree);
    }
    switch (how) {
        .exchange => try exchangeAtZ(src_fd, name, dst_fd, dst_name),
        .put => try renameAtZ(src_fd, name, dst_fd, dst_name),
        .put_new => return renameExclusiveAtZ(src_fd, name, dst_fd, dst_name),
    }
    return .renamed;
}

fn openSubdirForRemoval(parent_fd: Fd, name_z: [:0]const u8) Error!Fd {
    return std.posix.openatZ(parent_fd, name_z.ptr, DIR_NOFOLLOW_FLAGS, 0) catch |err| switch (err) {
        error.AccessDenied => {
            const st = try statAtZ(parent_fd, name_z.ptr, false);
            if (st.kind != .directory) return Error.NotDir;
            try chmodDirNoFollowAtZ(parent_fd, name_z, (st.mode & 0o7777) | 0o700);
            return std.posix.openatZ(parent_fd, name_z.ptr, DIR_NOFOLLOW_FLAGS, 0) catch |err2| return mapPosixOpenErr(err2);
        },
        else => return mapPosixOpenErr(err),
    };
}

fn removeTreeContentsRec(allocator: Allocator, dir_fd: Fd, depth: usize) Error!void {
    if (depth > MAX_TREE_DEPTH) return Error.PathEscape;
    tryChmodFd(dir_fd, 0o700);
    var names: std.ArrayListUnmanaged(struct { name: []u8, is_dir: bool }) = .empty;
    defer {
        for (names.items) |item| allocator.free(item.name);
        names.deinit(allocator);
    }
    {
        var it = try iterate(allocator, dir_fd);
        defer it.deinit();
        while (try it.next()) |ent| {
            if (!isTreeEntryName(ent.name)) return Error.PathEscape;
            const name_dup = try allocator.dupe(u8, ent.name);
            errdefer allocator.free(name_dup);
            try names.append(allocator, .{
                .name = name_dup,
                .is_dir = ent.kind == .directory,
            });
        }
    }
    for (names.items) |item| {
        const name_z = try allocator.dupeSentinel(u8, item.name, 0);
        defer allocator.free(name_z);
        if (item.is_dir) {
            const sub = try openSubdirForRemoval(dir_fd, name_z);
            defer _ = std.c.close(sub);
            try removeTreeContentsRec(allocator, sub, depth + 1);
            try unlinkAtZ(dir_fd, name_z, true);
        } else {
            try unlinkAtZ(dir_fd, name_z, false);
        }
    }
}

/// Recursively removes single-component `name` (file, symlink, or read-only/mode-000 directory tree)
/// below `parent_fd` without following symlinks. Returns `false` if already absent.
pub fn removeTreeAt(allocator: Allocator, parent_fd: Fd, name: []const u8) Error!bool {
    if (!isTreeEntryName(name)) return Error.PathEscape;
    const name_z = try allocator.dupeSentinel(u8, name, 0);
    defer allocator.free(name_z);
    const st = statAtZ(parent_fd, name_z.ptr, false) catch |err| switch (err) {
        Error.NotFound => return false,
        else => return err,
    };
    if (st.kind != .directory) {
        try unlinkWithWritableParentAtZ(parent_fd, name_z, false);
        return true;
    }
    const sub = try openSubdirForRemoval(parent_fd, name_z);
    defer _ = std.c.close(sub);
    try removeTreeContentsRec(allocator, sub, 0);
    try unlinkWithWritableParentAtZ(parent_fd, name_z, true);
    return true;
}

/// Removes everything in directory `dir_fd`, but not the directory itself.
pub fn removeTreeContentsAt(allocator: Allocator, dir_fd: Fd) Error!void {
    try removeTreeContentsRec(allocator, dir_fd, 0);
}

/// Renames `name` to a free name `<prefix><6-hex>` directly under `dst_fd` (same file system) and
/// returns that name. It creates nothing first, so a full volume does not stop it.
pub fn moveAsideAt(allocator: Allocator, src_fd: Fd, name: [:0]const u8, dst_fd: Fd, prefix: []const u8) Error![:0]u8 {
    if (!isSafePathComponent(prefix)) return Error.PathEscape;
    var attempt: u32 = 0;
    while (attempt < 64) : (attempt += 1) {
        const candidate = try tempNameAlloc(allocator, prefix, attempt);
        errdefer allocator.free(candidate);
        switch (try renameNewAtZ(src_fd, name, dst_fd, candidate)) {
            .renamed => return candidate,
            .already_exists => {},
            // This file system cannot refuse an existing target, so look first.
            .unsupported => if (!try existsNoFollowAt(allocator, dst_fd, candidate)) {
                try renameAtZ(src_fd, name, dst_fd, candidate);
                return candidate;
            },
        }
        allocator.free(candidate);
    }
    return Error.Io;
}

/// Which entry `removeTreeViaStagingAt` may remove.
pub const RemoveExpect = union(enum) {
    any,
    /// Only the entry that the caller has open as this directory. The open descriptor keeps its
    /// inode from being reused. `null`: the caller saw an entry that is not a directory.
    seen: ?Fd,
};

fn matchesRemoveExpect(parent_fd: Fd, name: [:0]const u8, expect: RemoveExpect) Error!bool {
    const st = statAtZ(parent_fd, name.ptr, false) catch |err| switch (err) {
        Error.NotFound => return false,
        else => return err,
    };
    switch (expect) {
        .any => return true,
        .seen => |seen| {
            const want = try fstatFd(seen orelse return st.kind != .directory);
            return st.kind == .directory and st.dev == want.dev and st.ino == want.ino;
        },
    }
}

/// Removes single-component `name` below `parent_fd` in one step for every other process: moves it
/// to a free name below `staging_fd` (same filesystem) and deletes it there, so
/// nobody can open a half-deleted tree under `name`. Returns `false`, and leaves `name` alone, if
/// it is absent or not the entry that `expect` names.
/// With `.seen`, content that cannot be deleted stays in staging and is no error.
pub fn removeTreeViaStagingAt(
    allocator: Allocator,
    parent_fd: Fd,
    name: []const u8,
    staging_fd: Fd,
    expect: RemoveExpect,
) Error!bool {
    const moved = try moveToStagingAt(allocator, parent_fd, name, staging_fd, expect) orelse return false;
    defer allocator.free(moved);
    errdefer deleteTreeBestEffortAt(allocator, staging_fd, moved);
    switch (expect) {
        .any => _ = try removeTreeAt(allocator, staging_fd, moved),
        .seen => deleteTreeBestEffortAt(allocator, staging_fd, moved),
    }
    return true;
}

/// The first half of `removeTreeViaStagingAt`: the entry stays whole below `staging_fd`, for a process
/// that still reads it. Returns its name there, or null where `removeTreeViaStagingAt` returns `false`.
pub fn moveToStagingAt(
    allocator: Allocator,
    parent_fd: Fd,
    name: []const u8,
    staging_fd: Fd,
    expect: RemoveExpect,
) Error!?[:0]u8 {
    if (!isTreeEntryName(name)) return Error.PathEscape;
    const name_z = try allocator.dupeSentinel(u8, name, 0);
    defer allocator.free(name_z);
    if (!try matchesRemoveExpect(parent_fd, name_z, expect)) return null;

    // A directory must be writable itself to change its parent directory.
    switch (expect) {
        .any => if ((try statAtZ(parent_fd, name_z.ptr, false)).kind == .directory) try chmodDirNoFollowAtZ(parent_fd, name_z, 0o700),
        .seen => |seen| if (seen) |fd| try chmodFd(fd, 0o700),
    }
    const moved = moveAsideAt(allocator, parent_fd, name_z, staging_fd, "rm-") catch |err| {
        if (!try matchesRemoveExpect(parent_fd, name_z, expect)) return null;
        return err;
    };
    errdefer allocator.free(moved);
    if (!try matchesRemoveExpect(staging_fd, moved, expect)) {
        // Another process replaced the entry between the check and the move: put its entry back. If
        // that fails or there is a third one by now, it stays in staging: somebody may still read it.
        _ = try renameExclusiveAtZ(staging_fd, moved, parent_fd, name_z);
        allocator.free(moved);
        return null;
    }
    return moved;
}

/// Opens or creates directory `path` without following symlinks at the target leaf
/// (or any component of a relative path). For absolute paths (e.g. test temp directories
/// under macOS `/var -> private/var`), rejects `..`, ensures the parent via `.typed`,
/// and creates/opens the final leaf via `.project` (`O_NOFOLLOW`).
pub fn ensureDirLeafNoFollow(allocator: Allocator, path: []const u8) Error!Dir {
    const trimmed = std.mem.trimEnd(u8, path, "/");
    if (trimmed.len == 0 or std.mem.indexOfScalar(u8, trimmed, 0) != null) return Error.PathEscape;
    if (trimmed[0] != '/') {
        return makeDirBeneath(allocator, CWD, trimmed, .{ .source = .project, .max_bytes = 0 });
    }
    var segs = std.mem.splitScalar(u8, trimmed[1..], '/');
    while (segs.next()) |seg| {
        if (std.mem.eql(u8, seg, "..")) return Error.PathEscape;
    }
    const slash = std.mem.lastIndexOfScalar(u8, trimmed, '/') orelse return Error.PathEscape;
    const parent = if (slash == 0) "/" else trimmed[0..slash];
    const leaf = trimmed[slash + 1 ..];
    if (!isSafePathComponent(leaf)) return Error.PathEscape;
    var pdir = try makeDirBeneath(allocator, CWD, parent, .{ .source = .typed, .max_bytes = 0 });
    defer pdir.close();
    return makeDirBeneath(allocator, pdir.fd, leaf, .{ .source = .project, .max_bytes = 0 });
}

/// Opens a single-component child directory beneath `parent_fd` without following symlinks.
/// When `allow_chmod` is true and `openat` returns `AccessDenied` on a mode-000/non-readable
/// directory, relaxes owner permissions (`| 0o700`) via `chmodDirNoFollowAtZ` and retries once.
pub fn openDirModeTolerantAt(allocator: Allocator, parent_fd: Fd, name: []const u8, allow_chmod: bool) Error!Dir {
    if (!isSafePathComponent(name)) return Error.PathEscape;
    const name_z = try allocator.dupeSentinel(u8, name, 0);
    defer allocator.free(name_z);
    const fd = std.posix.openatZ(parent_fd, name_z.ptr, DIR_NOFOLLOW_FLAGS, 0) catch |err| switch (err) {
        error.AccessDenied => if (allow_chmod) blk_ch: {
            const st = try statAtZ(parent_fd, name_z.ptr, false);
            if (st.kind != .directory) return Error.NotDir;
            try chmodDirNoFollowAtZ(parent_fd, name_z, (st.mode & 0o7777) | 0o700);
            break :blk_ch std.posix.openatZ(parent_fd, name_z.ptr, DIR_NOFOLLOW_FLAGS, 0) catch |err2| return mapPosixOpenErr(err2);
        } else return Error.AccessDenied,
        else => return mapPosixOpenErr(err),
    };
    return .{ .fd = fd };
}

/// Best-effort cleanup wrapper around `removeTreeAt` for `defer` staging teardown.
pub fn deleteTreeBestEffortAt(allocator: Allocator, parent_fd: Fd, name: []const u8) void {
    _ = removeTreeAt(allocator, parent_fd, name) catch {};
}

/// Removes the tree at `path` via `removeTreeAt`, read-only folders included. Nothing at `path`, or
/// no parent folder, is no error.
pub fn deleteTreePath(allocator: Allocator, path: []const u8) Error!void {
    const trimmed = std.mem.trimEnd(u8, path, "/");
    if (trimmed.len == 0) return Error.PathEscape;
    const slash = std.mem.lastIndexOfScalar(u8, trimmed, '/');
    const parent = if (slash) |idx| (if (idx == 0) "/" else trimmed[0..idx]) else ".";
    const leaf = if (slash) |idx| trimmed[idx + 1 ..] else trimmed;
    var pdir = openDir(allocator, CWD, parent, .{ .source = .typed, .max_bytes = 0 }) catch |err| switch (err) {
        Error.NotFound => return,
        else => return err,
    };
    defer pdir.close();
    _ = try removeTreeAt(allocator, pdir.fd, leaf);
}

/// `deleteTreePath` for cleanup in `defer`, where an error cannot change the result.
pub fn deleteRelTreeBestEffort(allocator: Allocator, rel_path: []const u8) void {
    deleteTreePath(allocator, rel_path) catch {};
}
