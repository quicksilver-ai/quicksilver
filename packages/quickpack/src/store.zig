//! Single owner for every store path that comes from the lock (#336).
//!
//! qpk reads a package folder named by the lock only through a handle. The
//! owner opens that handle from the project folder, one component at a time,
//! without following symlinks. Only the owner turns `(kind, name)` into a
//! location; only writers and pruners build a path string (`packagePath`).
//!
//! fd ownership: `fdopendir` takes ownership of the fd it is given and
//! `closedir` closes it. A handle is never handed to `fdopendir` directly;
//! `listFd` reopens `"."` relative to the handle first, so a reader can list
//! the same package twice (license check, then notices) and the handle's own
//! offset is untouched.

const std = @import("std");
const builtin = @import("builtin");
const manifest = @import("manifest.zig");

const Allocator = std.mem.Allocator;
const Fd = std.posix.fd_t;

pub const OpenError = error{ NotInstalled, PathEscape, IoFailed };

pub const Which = union(enum) {
    live,
    /// Slot directory name under `.qpk-history` (for example `qpk-XXXXXX`).
    stage: []const u8,
};

pub const FlatDir = enum {
    backends,
    plugins,

    pub fn name(self: FlatDir) []const u8 {
        return switch (self) {
            .backends => "backends",
            .plugins => "plugins",
        };
    }
};

const DIR_FLAGS: std.posix.O = .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true };
const FILE_FLAGS: std.posix.O = .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .NONBLOCK = true, .CLOEXEC = true };
const ROOT_FLAGS: std.posix.O = .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true };

/// Pure string `.quickpack/<kind>/<name>`: the only spelling a lock may carry,
/// the only one display prints, and the only one the serializer writes.
pub fn lockInstallPath(a: Allocator, kind: manifest.DepKind, name: []const u8) Allocator.Error![]u8 {
    return std.fmt.allocPrint(a, "{s}/{s}/{s}", .{ manifest.STORE_DIR, kind.sectionPrefix(), name });
}

/// Filesystem path for writers, pruners and builds under the writer lock.
pub fn packagePath(a: Allocator, root: []const u8, kind: manifest.DepKind, name: []const u8) Allocator.Error![]u8 {
    return std.fmt.allocPrint(a, "{s}/{s}/{s}", .{ root, kind.sectionPrefix(), name });
}

/// Kind directory path for writers under the writer lock.
pub fn kindPath(a: Allocator, root: []const u8, kind: manifest.DepKind) Allocator.Error![]u8 {
    return std.fmt.allocPrint(a, "{s}/{s}", .{ root, kind.sectionPrefix() });
}

/// Flat loader directory path (`<root>/backends` or `<root>/plugins`).
pub fn flatPath(a: Allocator, root: []const u8, flat: FlatDir) Allocator.Error![]u8 {
    return std.fmt.allocPrint(a, "{s}/{s}", .{ root, flat.name() });
}

/// Named subdirectory path inside a store root (`staging`, `bin`, `runtime`).
pub fn storeSubPath(a: Allocator, root: []const u8, sub: []const u8) Allocator.Error![]u8 {
    return std.fmt.allocPrint(a, "{s}/{s}", .{ root, sub });
}

fn mapErr(err: anyerror) OpenError {
    return switch (err) {
        error.FileNotFound => error.NotInstalled,
        error.SymLinkLoop, error.NotDir => error.PathEscape,
        else => error.IoFailed,
    };
}

pub const StatMeta = struct {
    ftype: u32,
    mode: u32,
    dev: u64,
    ino: u64,
    size: u64,
};

fn statErrno(errno_val: anytype) OpenError {
    return switch (errno_val) {
        .NOENT => error.NotInstalled,
        .LOOP, .NOTDIR => error.PathEscape,
        else => error.IoFailed,
    };
}

/// fstatat/statx on `name` below `dir_fd` with AT_SYMLINK_NOFOLLOW.
/// ENOENT gives NotInstalled; ELOOP or ENOTDIR gives PathEscape; any other
/// error (EACCES, EIO, ...) gives IoFailed.
pub fn statAtNoFollow(a: Allocator, dir_fd: Fd, name: []const u8) OpenError!StatMeta {
    const z = a.dupeSentinel(u8, name, 0) catch return error.IoFailed;
    defer a.free(z);
    if (builtin.os.tag == .linux) {
        var stx: std.os.linux.Statx = undefined;
        const rc = std.os.linux.statx(
            dir_fd,
            z.ptr,
            std.os.linux.AT.SYMLINK_NOFOLLOW,
            .{ .TYPE = true, .MODE = true, .INO = true, .SIZE = true },
            &stx,
        );
        const e = std.os.linux.errno(rc);
        if (e != .SUCCESS) return statErrno(e);
        return .{
            .ftype = stx.mode & std.c.S.IFMT,
            .mode = stx.mode,
            .dev = (@as(u64, stx.dev_major) << 32) | stx.dev_minor,
            .ino = stx.ino,
            .size = stx.size,
        };
    } else {
        var st: std.c.Stat = undefined;
        const rc = std.c.fstatat(dir_fd, z.ptr, &st, std.c.AT.SYMLINK_NOFOLLOW);
        const e = std.posix.errno(rc);
        if (e != .SUCCESS) return statErrno(e);
        return .{
            .ftype = @as(u32, @intCast(st.mode)) & std.c.S.IFMT,
            .mode = @intCast(st.mode),
            .dev = @bitCast(@as(i64, st.dev)),
            .ino = @intCast(st.ino),
            .size = if (st.size > 0) @intCast(st.size) else 0,
        };
    }
}

pub fn fstatMeta(fd: Fd) ?StatMeta {
    if (builtin.os.tag == .linux) {
        var stx: std.os.linux.Statx = undefined;
        const rc = std.os.linux.statx(
            fd,
            "",
            std.os.linux.AT.EMPTY_PATH,
            .{ .TYPE = true, .MODE = true, .INO = true, .SIZE = true },
            &stx,
        );
        if (std.os.linux.errno(rc) != .SUCCESS) return null;
        return .{
            .ftype = stx.mode & std.c.S.IFMT,
            .mode = stx.mode,
            .dev = (@as(u64, stx.dev_major) << 32) | stx.dev_minor,
            .ino = stx.ino,
            .size = stx.size,
        };
    } else {
        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0) return null;
        return .{
            .ftype = @as(u32, @intCast(st.mode)) & std.c.S.IFMT,
            .mode = @intCast(st.mode),
            .dev = @bitCast(@as(i64, st.dev)),
            .ino = @intCast(st.ino),
            .size = if (st.size > 0) @intCast(st.size) else 0,
        };
    }
}

/// Opens one child directory relative to `dir_fd` without following symlinks.
/// ENOENT gives NotInstalled; ELOOP or ENOTDIR gives PathEscape.
fn openChildDirRaw(a: Allocator, dir_fd: Fd, name: []const u8) OpenError!Fd {
    const z = a.dupeSentinel(u8, name, 0) catch return error.IoFailed;
    defer a.free(z);
    return std.posix.openatZ(dir_fd, z.ptr, DIR_FLAGS, 0) catch |err| mapErr(err);
}

/// The one no-follow folder walk in the store owner: opens every `/`
/// component of `rel` below `dir_fd` with O_DIRECTORY | O_NOFOLLOW. Empty,
/// `.` and `..` components give PathEscape. On success the caller owns the
/// returned fd; `dir_fd` stays open. Kept as one function so it can move to
/// packages/fsopen unchanged.
pub fn openBeneath(a: Allocator, dir_fd: Fd, rel: []const u8) OpenError!Fd {
    if (rel.len == 0) return error.PathEscape;
    var cur: Fd = dir_fd;
    var owns = false;
    errdefer {
        if (owns) _ = std.c.close(cur);
    }
    var it = std.mem.splitScalar(u8, rel, '/');
    while (it.next()) |comp| {
        if (comp.len == 0 or std.mem.eql(u8, comp, ".") or std.mem.eql(u8, comp, "..")) return error.PathEscape;
        const nxt = openChildDirRaw(a, cur, comp) catch |err| return err;
        if (owns) _ = std.c.close(cur);
        cur = nxt;
        owns = true;
    }
    return cur;
}

/// Opens a regular child file relative to `dir_fd`: stat the leaf no-follow
/// first (any type but S_IFREG gives PathEscape before any open), open with
/// O_NOFOLLOW | O_NONBLOCK, then fstat the fd and require S_IFREG with the
/// same dev/ino as the pre-stat. A symlink, directory or special file gives
/// PathEscape; ENOENT gives NotInstalled; other errors give IoFailed.
pub fn openRegularAt(a: Allocator, dir_fd: Fd, name: []const u8) OpenError!Fd {
    const pre = try statAtNoFollow(a, dir_fd, name);
    if (pre.ftype != std.c.S.IFREG) return error.PathEscape;
    const z = a.dupeSentinel(u8, name, 0) catch return error.IoFailed;
    defer a.free(z);
    const fd = std.posix.openatZ(dir_fd, z.ptr, FILE_FLAGS, 0) catch |err| return mapErr(err);
    const post = fstatMeta(fd) orelse {
        _ = std.c.close(fd);
        return error.IoFailed;
    };
    if (post.ftype != std.c.S.IFREG or post.dev != pre.dev or post.ino != pre.ino) {
        _ = std.c.close(fd);
        return error.PathEscape;
    }
    return fd;
}

/// Fresh directory stream over `dir_fd`. `fdopendir` takes ownership of the
/// reopened `"."` fd; `dir_fd` itself stays open and its offset is untouched.
pub fn listFd(a: Allocator, dir_fd: Fd) OpenError!*std.c.DIR {
    const fd = try openChildDirRaw(a, dir_fd, ".");
    const dir = std.c.fdopendir(fd) orelse {
        _ = std.c.close(fd);
        return error.IoFailed;
    };
    return dir;
}

pub fn readlinkAt(a: Allocator, dir_fd: Fd, name: []const u8) OpenError![]u8 {
    const z = a.dupeSentinel(u8, name, 0) catch return error.IoFailed;
    defer a.free(z);
    var buf: [4096]u8 = undefined;
    const n = std.c.readlinkat(dir_fd, z.ptr, &buf, buf.len);
    if (n < 0) return error.IoFailed;
    const len: usize = @intCast(n);
    if (len >= buf.len) return error.PathEscape;
    const out = a.alloc(u8, len) catch return error.IoFailed;
    @memcpy(out, buf[0..len]);
    return out;
}

pub const ReadError = OpenError || error{ FileTooBig, OutOfMemory };

/// Reads the entire regular file on `fd`, refusing any file larger than
/// `max_bytes` with `error.FileTooBig` (never truncates).
pub fn readFdAlloc(allocator: Allocator, fd: Fd, max_bytes: usize) ReadError![]u8 {
    var st: std.c.Stat = undefined;
    if (std.c.fstat(fd, &st) != 0) return error.IoFailed;
    if (st.size > 0 and @as(u64, @intCast(st.size)) > max_bytes) return error.FileTooBig;

    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(allocator);
    var chunk: [64 * 1024]u8 = undefined;
    while (true) {
        const remaining = max_bytes - out.items.len;
        const want: usize = if (remaining < chunk.len) remaining + 1 else chunk.len;
        const n = std.posix.read(fd, chunk[0..want]) catch return error.IoFailed;
        if (n == 0) break;
        if (n > remaining) return error.FileTooBig;
        try out.appendSlice(allocator, chunk[0..n]);
    }
    return try out.toOwnedSlice(allocator);
}

/// Opens a regular child file without following symlinks and reads its entire
/// contents up to `max_bytes`. Returns `error.FileTooBig` if the file exceeds
/// `max_bytes` (never truncates).
pub fn readRegularAlloc(allocator: Allocator, dir_fd: Fd, name: []const u8, max_bytes: usize) ReadError![]u8 {
    const fd = try openRegularAt(allocator, dir_fd, name);
    defer _ = std.c.close(fd);
    return readFdAlloc(allocator, fd, max_bytes);
}

/// Reads at most `max_bytes` of a regular child file. Opens with
/// O_NOFOLLOW | O_NONBLOCK and checks S_IFREG on the same fd; a symlink,
/// directory or special file reads as absent. Intended only for prefix/header
/// inspection (e.g. SPDX/copyright header scans); whole-file reads must use
/// `readRegularAlloc` / `readFdAlloc`.
pub fn readRegularPrefixAlloc(allocator: Allocator, dir_fd: Fd, name: []const u8, max_bytes: usize) ?[]u8 {
    const fd = openRegularAt(allocator, dir_fd, name) catch return null;
    defer _ = std.c.close(fd);
    return readFdPrefixAlloc(allocator, fd, max_bytes);
}

pub fn readFdPrefixAlloc(allocator: Allocator, fd: Fd, max_bytes: usize) ?[]u8 {
    const buf = allocator.alloc(u8, max_bytes) catch return null;
    defer allocator.free(buf);
    var total: usize = 0;
    while (total < max_bytes) {
        const n = std.posix.read(fd, buf[total..]) catch return null;
        if (n == 0) break;
        total += n;
    }
    return allocator.dupe(u8, buf[0..total]) catch null;
}

fn splitParent(a: Allocator, root_fd: Fd, rel: []const u8, final_name: *[]const u8, owns_parent: *bool) OpenError!Fd {
    const trimmed = std.mem.trimEnd(u8, rel, "/");
    const slash = std.mem.lastIndexOfScalar(u8, trimmed, '/');
    const parent_rel: []const u8 = if (slash) |i| trimmed[0..i] else "";
    if (slash == null) {
        if (trimmed.len == 0 or std.mem.eql(u8, trimmed, ".") or std.mem.eql(u8, trimmed, "..")) return error.PathEscape;
        final_name.* = trimmed;
        owns_parent.* = false;
        return root_fd;
    }
    if (slash.? + 1 >= trimmed.len) return error.PathEscape;
    final_name.* = trimmed[slash.? + 1 ..];
    if (std.mem.eql(u8, final_name.*, ".") or std.mem.eql(u8, final_name.*, "..")) return error.PathEscape;
    const parent = try openBeneath(a, root_fd, parent_rel);
    owns_parent.* = true;
    return parent;
}

/// Opens a regular file at `rel` below `root_fd`, opening every intermediate
/// component without following symlinks. When the pre-open fstatat matches
/// the opened fd's dev/ino the check is atomic enough to avoid device side
/// effects; the opened fd is still fstat-verified S_IFREG.
pub fn openTreeRegular(a: Allocator, root_fd: Fd, rel: []const u8) OpenError!Fd {
    var name: []const u8 = undefined;
    var owns = false;
    const parent = try splitParent(a, root_fd, rel, &name, &owns);
    defer {
        if (owns) _ = std.c.close(parent);
    }
    return openRegularAt(a, parent, name);
}

pub fn readlinkTreeAt(a: Allocator, root_fd: Fd, rel: []const u8) OpenError![]u8 {
    var name: []const u8 = undefined;
    var owns = false;
    const parent = try splitParent(a, root_fd, rel, &name, &owns);
    defer {
        if (owns) _ = std.c.close(parent);
    }
    return readlinkAt(a, parent, name);
}

pub const Dir = struct {
    allocator: Allocator,
    fd: Fd,
    /// Canonical path shown in reports and messages (`.quickpack/<kind>/<name>`
    /// for lock packages).
    path: []u8,

    pub fn close(self: *Dir) void {
        _ = std.c.close(self.fd);
        self.allocator.free(self.path);
    }

    /// Opens any directory by path that the caller named (project roots, CLI
    /// directories, adapter sources). Children opened below the returned
    /// handle never follow symlinks.
    pub fn openPath(a: Allocator, path: []const u8) OpenError!Dir {
        const trimmed = std.mem.trimEnd(u8, path, "/");
        const use_path = if (trimmed.len == 0) "/" else trimmed;
        const z = a.dupeSentinel(u8, use_path, 0) catch return error.IoFailed;
        defer a.free(z);
        const fd = std.posix.openatZ(std.posix.AT.FDCWD, z.ptr, ROOT_FLAGS, 0) catch |err| return mapErr(err);
        errdefer _ = std.c.close(fd);
        const owned = a.dupe(u8, use_path) catch return error.IoFailed;
        return .{ .allocator = a, .fd = fd, .path = owned };
    }

    /// Opens one child directory without following a symlink through the
    /// single no-follow walk.
    pub fn openSubdir(self: *const Dir, name: []const u8) OpenError!Dir {
        const fd = try openBeneath(self.allocator, self.fd, name);
        errdefer _ = std.c.close(fd);
        const p = std.fmt.allocPrint(self.allocator, "{s}/{s}", .{ self.path, name }) catch return error.IoFailed;
        return .{ .allocator = self.allocator, .fd = fd, .path = p };
    }

    pub fn openList(self: *const Dir) OpenError!*std.c.DIR {
        return listFd(self.allocator, self.fd);
    }

    pub fn statChild(self: *const Dir, name: []const u8) OpenError!StatMeta {
        return statAtNoFollow(self.allocator, self.fd, name);
    }

    pub fn readRegular(self: *const Dir, name: []const u8, max_bytes: usize) ReadError![]u8 {
        return readRegularAlloc(self.allocator, self.fd, name, max_bytes);
    }

    pub fn readRegularPrefix(self: *const Dir, name: []const u8, max_bytes: usize) ?[]u8 {
        return readRegularPrefixAlloc(self.allocator, self.fd, name, max_bytes);
    }

    pub fn openTreeFile(self: *const Dir, rel: []const u8) OpenError!Fd {
        return openTreeRegular(self.allocator, self.fd, rel);
    }

    pub fn readlinkTree(self: *const Dir, rel: []const u8) OpenError![]u8 {
        return readlinkTreeAt(self.allocator, self.fd, rel);
    }
};

pub const Store = struct {
    allocator: Allocator,
    fd: Fd,
    /// Filesystem path of the store root, for writers under the writer lock.
    root_path: []u8,

    pub fn close(self: *Store) void {
        _ = std.c.close(self.fd);
        self.allocator.free(self.root_path);
    }

    /// Opens the project folder as given (the user named it; it may pass
    /// through symlinks such as a temp-dir alias), then opens each component
    /// of the store folder below it with O_DIRECTORY | O_NOFOLLOW. `which`
    /// is the live store (`.quickpack`) or a stage (`.qpk-history/<slot>/store`).
    pub fn open(a: Allocator, project: []const u8, which: Which) OpenError!Store {
        const trimmed_proj = std.mem.trimEnd(u8, project, "/");
        const proj_named: []const u8 = if (trimmed_proj.len == 0) "." else trimmed_proj;
        const pz = a.dupeSentinel(u8, proj_named, 0) catch return error.IoFailed;
        defer a.free(pz);
        const proj_fd = std.posix.openatZ(std.posix.AT.FDCWD, pz.ptr, ROOT_FLAGS, 0) catch |err| return mapErr(err);
        defer _ = std.c.close(proj_fd);
        const stage_tail: ?[]u8 = switch (which) {
            .live => null,
            .stage => |slot| blk: {
                if (!manifest.isSafeName(slot)) return error.PathEscape;
                break :blk std.fmt.allocPrint(a, ".qpk-history/{s}/store", .{slot}) catch return error.IoFailed;
            },
        };
        defer if (stage_tail) |t| a.free(t);
        const tail_s: []const u8 = if (stage_tail) |t| t else manifest.STORE_DIR;
        const fd = try openBeneath(a, proj_fd, tail_s);
        errdefer _ = std.c.close(fd);
        const root_path = projectPath(a, project, tail_s) catch return error.IoFailed;
        return .{ .allocator = a, .fd = fd, .root_path = root_path };
    }

    /// Opens the live store if it exists; null when it is not installed.
    pub fn openOptional(a: Allocator, project: []const u8, which: Which) OpenError!?Store {
        return Store.open(a, project, which) catch |err| switch (err) {
            error.NotInstalled => null,
            else => return err,
        };
    }

    /// Opens a store root given as a filesystem path string that the caller
    /// named (a fixture store, a stage under the writer lock): the parent is
    /// opened as given, the store leaf is opened without following a symlink.
    pub fn openRoot(a: Allocator, root_path: []const u8) OpenError!Store {
        const trimmed = std.mem.trimEnd(u8, root_path, "/");
        if (trimmed.len == 0) return error.IoFailed;
        const slash = std.mem.lastIndexOfScalar(u8, trimmed, '/');
        const parent: []const u8 = if (slash) |idx| (if (idx == 0) "/" else trimmed[0..idx]) else ".";
        const base: []const u8 = if (slash) |idx| trimmed[idx + 1 ..] else trimmed;
        if (base.len == 0) return error.IoFailed;
        const pz = a.dupeSentinel(u8, parent, 0) catch return error.IoFailed;
        defer a.free(pz);
        const pfd = std.posix.openatZ(std.posix.AT.FDCWD, pz.ptr, ROOT_FLAGS, 0) catch |err| return mapErr(err);
        defer _ = std.c.close(pfd);
        const fd = try openBeneath(a, pfd, base);
        errdefer _ = std.c.close(fd);
        const owned = a.dupe(u8, trimmed) catch return error.IoFailed;
        return .{ .allocator = a, .fd = fd, .root_path = owned };
    }

    fn openChildDir(self: *const Store, name: []const u8) OpenError!Dir {
        const fd = try openBeneath(self.allocator, self.fd, name);
        errdefer _ = std.c.close(fd);
        const p = std.fmt.allocPrint(self.allocator, "{s}/{s}", .{ self.root_path, name }) catch return error.IoFailed;
        return .{ .allocator = self.allocator, .fd = fd, .path = p };
    }

    pub fn openKind(self: *const Store, kind: manifest.DepKind) OpenError!Dir {
        return self.openChildDir(kind.sectionPrefix());
    }

    pub fn openFlat(self: *const Store, flat: FlatDir) OpenError!Dir {
        return self.openChildDir(flat.name());
    }

    /// Opens the package folder named by a lock entry. The display path is
    /// the canonical `.quickpack/<kind>/<name>`.
    pub fn openPackage(self: *const Store, kind: manifest.DepKind, name: []const u8) OpenError!Dir {
        if (!manifest.isSafeName(name)) return error.PathEscape;
        if (std.mem.indexOfScalar(u8, name, '/') != null) return error.PathEscape;
        const rel = std.fmt.allocPrint(self.allocator, "{s}/{s}", .{ kind.sectionPrefix(), name }) catch return error.IoFailed;
        defer self.allocator.free(rel);
        const pkg_fd = try openBeneath(self.allocator, self.fd, rel);
        const disp = lockInstallPath(self.allocator, kind, name) catch {
            _ = std.c.close(pkg_fd);
            return error.IoFailed;
        };
        return .{ .allocator = self.allocator, .fd = pkg_fd, .path = disp };
    }

    /// Opens the package folder by its canonical section prefix
    /// (`backends`, `kernels`, ...). Any other spelling is refused.
    pub fn openPackageSection(self: *const Store, section: []const u8, name: []const u8) OpenError!Dir {
        const kind = manifest.DepKind.fromString(section) orelse return error.PathEscape;
        if (!std.mem.eql(u8, kind.sectionPrefix(), section)) return error.PathEscape;
        return self.openPackage(kind, name);
    }
};

fn projectPath(a: Allocator, project: []const u8, tail: []const u8) Allocator.Error![]u8 {
    const p = std.mem.trimEnd(u8, project, "/");
    if (p.len == 0 or std.mem.eql(u8, p, ".")) return a.dupe(u8, tail);
    return std.fmt.allocPrint(a, "{s}/{s}", .{ p, tail });
}
