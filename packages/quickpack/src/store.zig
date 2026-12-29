//! Single owner for every store path that comes from the lock (#336).
//!
//! qpk reads a package folder named by the lock only through a handle. The
//! owner opens that handle from the project folder, one component at a time,
//! without following symlinks, delegating every filesystem operation to
//! `packages/fsopen`. Only the owner turns `(kind, name)` into a location;
//! only writers and pruners build a path string (`packagePath`).

const std = @import("std");
const fsopen = @import("fsopen");
const manifest = @import("manifest.zig");

const Allocator = std.mem.Allocator;
const Fd = fsopen.Fd;

pub const OpenError = error{ NotInstalled, PathEscape, IoFailed };
pub const ReadError = OpenError || error{ FileTooBig, OutOfMemory };

pub const STORE_LOCK_DISPLAY_PATH = manifest.STORE_DIR ++ "/" ++ LOCK_NAME;

pub fn isStoreDirName(entry_name: []const u8) bool {
    return std.mem.eql(u8, entry_name, manifest.STORE_DIR);
}

pub const OpenIssue = struct {
    /// Store-relative path (canonical `.quickpack/...` or caller root path).
    path: []u8,
    /// Human-readable reason (static string).
    reason: []const u8,

    pub fn deinit(self: *OpenIssue, a: Allocator) void {
        a.free(self.path);
    }
};

pub fn Opened(comptime T: type) type {
    return union(enum) {
        ok: T,
        missing: OpenIssue,
        wrong_type: OpenIssue,
        unreadable: OpenIssue,

        pub fn deinit(self: *@This(), a: Allocator) void {
            switch (self.*) {
                .ok => |*v| v.close(),
                .missing => |*issue| issue.deinit(a),
                .wrong_type => |*issue| issue.deinit(a),
                .unreadable => |*issue| issue.deinit(a),
            }
        }
    };
}

fn mapFsOutcome(comptime T: type, a: Allocator, err: fsopen.Error, path: []u8) Allocator.Error!Opened(T) {
    return switch (err) {
        fsopen.Error.OutOfMemory => {
            a.free(path);
            return error.OutOfMemory;
        },
        fsopen.Error.NotFound => .{ .missing = .{ .path = path, .reason = "is not installed" } },
        fsopen.Error.Changed => .{ .wrong_type = .{ .path = path, .reason = "changed while opening" } },
        fsopen.Error.IsSymlink,
        fsopen.Error.NotDir,
        fsopen.Error.PathEscape,
        fsopen.Error.NotRegular,
        => .{ .wrong_type = .{ .path = path, .reason = "is a symlink or wrong type" } },
        fsopen.Error.AccessDenied,
        fsopen.Error.ReadOnlyFs,
        fsopen.Error.NoSpace,
        fsopen.Error.FileSizeLimit,
        fsopen.Error.Io,
        fsopen.Error.TooLarge,
        => .{ .unreadable = .{ .path = path, .reason = "is not readable" } },
    };
}

pub const Which = union(enum) {
    live,
    /// Slot directory name under `.qpk-history` (for example `qpk-XXXXXX`).
    stage: []const u8,
};

pub const BIN_DIR = "bin";
pub const RUNTIME_LINK = "runtime";
pub const LOCK_NAME = ".qpk-lock";
/// Names the history slot of the store before this one.
pub const PREVIOUS_NAME = ".qpk-previous";
pub const RECEIPT_NAME = ".qpk-receipt";

/// What qpk puts at the top of a store beside the folders of the package kinds. The verifier and the
/// clean-up of a new store treat every other name as left over.
const TOP_NAMES = [_][]const u8{
    FlatDir.plugins.name(),
    BIN_DIR,
    RUNTIME_LINK,
    LOCK_NAME,
    PREVIOUS_NAME,
    RECEIPT_NAME,
};

/// The folders that only the qpk home has. A project's store never has one of these names, so qpk knows
/// a home by them (`activation.refuseHomeFolder`).
pub const HOME_NAMES = [_][]const u8{ "store", "global", "approvals" };

pub fn isTopName(name: []const u8) bool {
    for (manifest.DepKind.ALL) |kind| {
        if (std.mem.eql(u8, name, kind.sectionPrefix())) return true;
    }
    for (TOP_NAMES) |known| {
        if (std.mem.eql(u8, name, known)) return true;
    }
    return false;
}

/// Finder writes this file into every folder that it shows. It is no error beside or between packages.
pub fn isFinderFile(name: []const u8, kind: fsopen.Kind) bool {
    return kind == .file and std.mem.eql(u8, name, ".DS_Store");
}

test "store: isTopName knows every name that qpk writes, and no work folder" {
    for ([_][]const u8{
        "backends", "weights",   "kernels",      "models",        "libs", "assets", "plugins", "bin",
        "runtime",  ".qpk-lock", ".qpk-receipt", ".qpk-previous",
    }) |name| try std.testing.expect(isTopName(name));
    for ([_][]const u8{ ".staging", ".partial", ".DS_Store", "lib", "Bin", "" } ++ HOME_NAMES) |name| try std.testing.expect(!isTopName(name));
    try std.testing.expect(isFinderFile(".DS_Store", .file));
    try std.testing.expect(!isFinderFile(".DS_Store", .directory));
    try std.testing.expect(!isFinderFile(".DS_Store", .symlink));
}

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

/// Pure string `.quickpack/<kind>/<name>`: the only spelling a lock may carry,
/// the only one display prints, and the only one the serializer writes.
pub fn lockInstallPath(a: Allocator, kind: manifest.DepKind, name: []const u8) Allocator.Error![]u8 {
    return std.fmt.allocPrint(a, "{s}/{s}/{s}", .{ manifest.STORE_DIR, kind.sectionPrefix(), name });
}

/// Absolute or project-relative store directory path (`<project_root>/.quickpack`).
pub fn storeRootPath(a: Allocator, project_root: []const u8) Allocator.Error![]u8 {
    const clean = std.mem.trimEnd(u8, project_root, "/");
    return std.fmt.allocPrint(a, "{s}/{s}", .{ clean, manifest.STORE_DIR });
}

/// Absolute or project-relative installed package path (`<project_root>/.quickpack/<kind>/<name>`).
pub fn packagePathInProject(
    a: Allocator,
    project_root: []const u8,
    kind: manifest.DepKind,
    name: []const u8,
) Allocator.Error![]u8 {
    const clean = std.mem.trimEnd(u8, project_root, "/");
    return std.fmt.allocPrint(a, "{s}/{s}/{s}/{s}", .{ clean, manifest.STORE_DIR, kind.sectionPrefix(), name });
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

fn mapFsErr(err: fsopen.Error) OpenError {
    return switch (err) {
        fsopen.Error.NotFound => error.NotInstalled,
        fsopen.Error.IsSymlink,
        fsopen.Error.NotDir,
        fsopen.Error.PathEscape,
        fsopen.Error.NotRegular,
        fsopen.Error.Changed,
        => error.PathEscape,
        fsopen.Error.AccessDenied,
        fsopen.Error.ReadOnlyFs,
        fsopen.Error.NoSpace,
        fsopen.Error.FileSizeLimit,
        fsopen.Error.Io,
        fsopen.Error.TooLarge,
        fsopen.Error.OutOfMemory,
        => error.IoFailed,
    };
}

fn mapFsReadErr(err: fsopen.Error) ReadError {
    return switch (err) {
        fsopen.Error.TooLarge => error.FileTooBig,
        fsopen.Error.OutOfMemory => error.OutOfMemory,
        else => mapFsErr(err),
    };
}

pub const StatMeta = struct {
    ftype: u32,
    mode: u32,
    dev: u64,
    ino: u64,
    size: u64,

    fn fromFs(st: fsopen.Stat) StatMeta {
        return .{
            .ftype = st.mode & std.c.S.IFMT,
            .mode = st.mode,
            .dev = st.dev,
            .ino = st.ino,
            .size = st.size,
        };
    }
};

/// No-follow stat on `name` below `dir_fd` via `fsopen`.
pub fn statAtNoFollow(a: Allocator, dir_fd: Fd, name: []const u8) OpenError!StatMeta {
    const st = fsopen.statNoFollow(a, dir_fd, name) catch |err| return mapFsErr(err);
    return StatMeta.fromFs(st);
}

pub fn fstatMeta(fd: Fd) ?StatMeta {
    const st = fsopen.fstatFd(fd) catch return null;
    return StatMeta.fromFs(st);
}

/// Opens every `/` component of `rel` below `dir_fd` without following symlinks,
/// delegating directly to `fsopen.openDirBeneath`.
pub fn openBeneath(a: Allocator, dir_fd: Fd, rel: []const u8) OpenError!Fd {
    const dir = fsopen.openDirBeneath(a, dir_fd, rel) catch |err| return mapFsErr(err);
    return dir.fd;
}

/// Opens a regular child file relative to `dir_fd` without following symlinks via `fsopen`.
pub fn openRegularAt(a: Allocator, dir_fd: Fd, name: []const u8) OpenError!Fd {
    const f = fsopen.openFile(a, dir_fd, name, .{
        .source = .walk,
        .max_bytes = std.math.maxInt(usize),
    }) catch |err| return mapFsErr(err);
    return f.fd;
}

/// Opens a no-follow directory iterator over `dir_fd` via `fsopen.iterate` without
/// consuming `dir_fd`.
pub fn iterateFd(a: Allocator, dir_fd: Fd) OpenError!fsopen.Iterator {
    return fsopen.iterate(a, dir_fd) catch |err| return mapFsErr(err);
}

pub fn readlinkAt(a: Allocator, dir_fd: Fd, name: []const u8) OpenError![]u8 {
    return fsopen.readLinkAt(a, dir_fd, name) catch |err| return mapFsErr(err);
}

/// Reads the entire regular file on `fd`, refusing any file larger than
/// `max_bytes` with `error.FileTooBig` (never truncates).
pub fn readFdAlloc(allocator: Allocator, fd: Fd, max_bytes: usize) ReadError![]u8 {
    return fsopen.readFdAlloc(allocator, fd, max_bytes) catch |err| return mapFsReadErr(err);
}

/// Opens a regular child file without following symlinks and reads its entire
/// contents up to `max_bytes`. Returns `error.FileTooBig` if the file exceeds
/// `max_bytes` (never truncates).
pub fn readRegularAlloc(allocator: Allocator, dir_fd: Fd, name: []const u8, max_bytes: usize) ReadError![]u8 {
    return fsopen.readAlloc(allocator, dir_fd, name, .{
        .source = .walk,
        .max_bytes = max_bytes,
    }) catch |err| return mapFsReadErr(err);
}

/// Reads at most `max_bytes` of a regular child file. Intended only for
/// prefix/header inspection (e.g. SPDX/copyright header scans); whole-file
/// reads must use `readRegularAlloc` / `readFdAlloc`.
pub fn readRegularPrefixAlloc(allocator: Allocator, dir_fd: Fd, name: []const u8, max_bytes: usize) ReadError![]u8 {
    var f = fsopen.openFile(allocator, dir_fd, name, .{
        .source = .walk,
        .max_bytes = std.math.maxInt(usize),
    }) catch |err| return mapFsReadErr(err);
    defer f.close();
    return fsopen.readPrefix(allocator, &f, max_bytes) catch |err| return mapFsReadErr(err);
}

pub fn readFdPrefixAlloc(allocator: Allocator, fd: Fd, max_bytes: usize) ReadError![]u8 {
    return fsopen.readFdPrefix(allocator, fd, max_bytes) catch |err| return mapFsReadErr(err);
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
/// component without following symlinks via `fsopen`.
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
        var d = fsopen.openDir(a, fsopen.CWD, use_path, .{ .source = .typed, .max_bytes = 0 }) catch |err| return mapFsErr(err);
        errdefer d.close();
        const owned = a.dupe(u8, use_path) catch return error.IoFailed;
        return .{ .allocator = a, .fd = d.fd, .path = owned };
    }

    /// Opens one child directory without following a symlink through `fsopen`.
    pub fn openSubdir(self: *const Dir, name: []const u8) OpenError!Dir {
        const fd = try openBeneath(self.allocator, self.fd, name);
        errdefer _ = std.c.close(fd);
        const p = std.fmt.allocPrint(self.allocator, "{s}/{s}", .{ self.path, name }) catch return error.IoFailed;
        return .{ .allocator = self.allocator, .fd = fd, .path = p };
    }

    pub fn iterate(self: *const Dir) OpenError!fsopen.Iterator {
        return iterateFd(self.allocator, self.fd);
    }

    pub fn statChild(self: *const Dir, name: []const u8) OpenError!StatMeta {
        return statAtNoFollow(self.allocator, self.fd, name);
    }

    pub fn readRegular(self: *const Dir, name: []const u8, max_bytes: usize) ReadError![]u8 {
        return readRegularAlloc(self.allocator, self.fd, name, max_bytes);
    }

    pub fn readRegularPrefix(self: *const Dir, name: []const u8, max_bytes: usize) ReadError![]u8 {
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
    /// of the store folder below it without following symlinks via `fsopen`.
    pub fn open(a: Allocator, project: []const u8, which: Which) Allocator.Error!Opened(Store) {
        const trimmed_proj = std.mem.trimEnd(u8, project, "/");
        const proj_named: []const u8 = if (trimmed_proj.len == 0) "." else trimmed_proj;
        const stage_tail: ?[]u8 = switch (which) {
            .live => null,
            .stage => |slot| blk: {
                const t = try std.fmt.allocPrint(a, ".qpk-history/{s}/store", .{slot});
                if (!manifest.isSafeName(slot)) {
                    defer a.free(t);
                    const disp = try projectPath(a, project, t);
                    return .{ .wrong_type = .{ .path = disp, .reason = "has an unsafe name" } };
                }
                break :blk t;
            },
        };
        defer if (stage_tail) |t| a.free(t);
        const tail_s: []const u8 = if (stage_tail) |t| t else manifest.STORE_DIR;
        const disp_path = try projectPath(a, project, tail_s);
        var proj_dir = fsopen.openDir(a, fsopen.CWD, proj_named, .{ .source = .typed, .max_bytes = 0 }) catch |err| {
            return mapFsOutcome(Store, a, err, disp_path);
        };
        defer proj_dir.close();
        const dir = fsopen.openDirBeneath(a, proj_dir.fd, tail_s) catch |err| {
            return mapFsOutcome(Store, a, err, disp_path);
        };
        return .{ .ok = .{ .allocator = a, .fd = dir.fd, .root_path = disp_path } };
    }

    /// Opens the live or staged store and returns the typed open outcome.
    pub fn openOptional(a: Allocator, project: []const u8, which: Which) Allocator.Error!Opened(Store) {
        return Store.open(a, project, which);
    }

    /// Classifies a relative directory beneath `anchor_fd` using the same no-follow
    /// directory open (`fsopen.openDirBeneath`) and `Opened` outcome mapping as `Store.open`.
    /// Used by `activation.zig` so generation lifecycle checks agree with `store.zig` on
    /// missing, wrong-type (symlink/file), and unreadable (mode-000) live directories.
    pub fn probeDirBeneath(a: Allocator, anchor_fd: std.posix.fd_t, rel: []const u8, disp_path: []const u8) Allocator.Error!Opened(Dir) {
        const disp = try a.dupe(u8, disp_path);
        const dir = fsopen.openDirBeneath(a, anchor_fd, rel) catch |err| {
            return mapFsOutcome(Dir, a, err, disp);
        };
        return .{ .ok = .{ .allocator = a, .fd = dir.fd, .path = disp } };
    }

    /// Opens a store root given as a filesystem path string that the caller
    /// named: the parent is opened as given, the store leaf is opened without
    /// following a symlink.
    pub fn openRoot(a: Allocator, root_path: []const u8) Allocator.Error!Opened(Store) {
        const trimmed = std.mem.trimEnd(u8, root_path, "/");
        if (trimmed.len == 0) {
            return .{ .unreadable = .{ .path = try a.dupe(u8, root_path), .reason = "is not readable" } };
        }
        const slash = std.mem.lastIndexOfScalar(u8, trimmed, '/');
        const parent: []const u8 = if (slash) |idx| (if (idx == 0) "/" else trimmed[0..idx]) else ".";
        const base: []const u8 = if (slash) |idx| trimmed[idx + 1 ..] else trimmed;
        if (base.len == 0) {
            return .{ .unreadable = .{ .path = try a.dupe(u8, trimmed), .reason = "is not readable" } };
        }
        const owned = try a.dupe(u8, trimmed);
        var pdir = fsopen.openDir(a, fsopen.CWD, parent, .{ .source = .typed, .max_bytes = 0 }) catch |err| {
            return mapFsOutcome(Store, a, err, owned);
        };
        defer pdir.close();
        const dir = fsopen.openDirBeneath(a, pdir.fd, base) catch |err| {
            return mapFsOutcome(Store, a, err, owned);
        };
        return .{ .ok = .{ .allocator = a, .fd = dir.fd, .root_path = owned } };
    }

    fn openChildDir(self: *const Store, name: []const u8) Allocator.Error!Opened(Dir) {
        const disp = try std.fmt.allocPrint(self.allocator, "{s}/{s}", .{ self.root_path, name });
        const dir = fsopen.openDirBeneath(self.allocator, self.fd, name) catch |err| {
            return mapFsOutcome(Dir, self.allocator, err, disp);
        };
        return .{ .ok = .{ .allocator = self.allocator, .fd = dir.fd, .path = disp } };
    }

    pub fn openKind(self: *const Store, kind: manifest.DepKind) Allocator.Error!Opened(Dir) {
        return self.openChildDir(kind.sectionPrefix());
    }

    pub fn openFlat(self: *const Store, flat: FlatDir) Allocator.Error!Opened(Dir) {
        return self.openChildDir(flat.name());
    }

    /// Opens the package folder named by a lock entry. The display path is
    /// the canonical `.quickpack/<kind>/<name>`.
    pub fn openPackage(self: *const Store, kind: manifest.DepKind, name: []const u8) Allocator.Error!Opened(Dir) {
        const disp = try lockInstallPath(self.allocator, kind, name);
        if (!manifest.isSafeName(name) or std.mem.indexOfScalar(u8, name, '/') != null) {
            return .{ .wrong_type = .{ .path = disp, .reason = "has an unsafe name" } };
        }
        const rel = std.fmt.allocPrint(self.allocator, "{s}/{s}", .{ kind.sectionPrefix(), name }) catch |err| {
            self.allocator.free(disp);
            return err;
        };
        defer self.allocator.free(rel);
        const dir = fsopen.openDirBeneath(self.allocator, self.fd, rel) catch |err| {
            return mapFsOutcome(Dir, self.allocator, err, disp);
        };
        return .{ .ok = .{ .allocator = self.allocator, .fd = dir.fd, .path = disp } };
    }

    /// Opens the package folder by its canonical section prefix
    /// (`backends`, `kernels`, ...). Any other spelling is refused.
    pub fn openPackageSection(self: *const Store, section: []const u8, name: []const u8) Allocator.Error!Opened(Dir) {
        const kind = manifest.DepKind.fromString(section) orelse {
            const disp = try std.fmt.allocPrint(self.allocator, "{s}/{s}/{s}", .{ manifest.STORE_DIR, section, name });
            return .{ .wrong_type = .{ .path = disp, .reason = "has an unsafe name" } };
        };
        if (!std.mem.eql(u8, kind.sectionPrefix(), section)) {
            const disp = try std.fmt.allocPrint(self.allocator, "{s}/{s}/{s}", .{ manifest.STORE_DIR, section, name });
            return .{ .wrong_type = .{ .path = disp, .reason = "has an unsafe name" } };
        }
        return self.openPackage(kind, name);
    }
};

fn projectPath(a: Allocator, project: []const u8, tail: []const u8) Allocator.Error![]u8 {
    const p = std.mem.trimEnd(u8, project, "/");
    if (p.len == 0 or std.mem.eql(u8, p, ".")) return a.dupe(u8, tail);
    return std.fmt.allocPrint(a, "{s}/{s}", .{ p, tail });
}

test "error-path: storeRootPath, packagePathInProject" {
    const qsgate = @import("qsgate");
    const a = std.testing.allocator;
    const sr = try storeRootPath(a, "/tmp/proj/");
    defer a.free(sr);
    try std.testing.expectEqualStrings("/tmp/proj/.quickpack", sr);

    const pp = try packagePathInProject(a, "/tmp/proj/", .lib, "quickserve");
    defer a.free(pp);
    try std.testing.expectEqualStrings("/tmp/proj/.quickpack/libs/quickserve", pp);

    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator) !void {
            const p1 = try storeRootPath(alloc, "/tmp/proj");
            alloc.free(p1);
            const p2 = try packagePathInProject(alloc, "/tmp/proj", .lib, "quickserve");
            alloc.free(p2);
        }
    }.body, .{});
    try std.testing.expect(runs >= 2);
}
