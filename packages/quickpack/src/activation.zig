//! Project writer exclusion, durability barriers, monotonic generation epochs,
//! and unified journaled atomic publication on Darwin/Linux.
const std = @import("std");
const builtin = @import("builtin");
const fsopen = @import("fsopen");

const Allocator = std.mem.Allocator;

extern "c" fn flock(fd: c_int, operation: c_int) c_int;
extern "c" fn rename(from: [*:0]const u8, to: [*:0]const u8) c_int;
extern "c" fn renamex_np(from: [*:0]const u8, to: [*:0]const u8, flags: c_uint) c_int;
extern "c" fn mkdtemp(template: [*:0]u8) ?[*:0]u8;
extern "c" fn symlink(target: [*:0]const u8, path: [*:0]const u8) c_int;

pub const SyncKind = enum { file, dir };
pub const SyncMethod = enum { fullfsync, fsync };

/// Optional test observer invoked after each completed durability barrier.
pub var sync_observer: ?*const fn (SyncKind, SyncMethod, []const u8) void = null;

pub fn acquire(dir: [:0]const u8) !c_int {
    return acquireExclusive(dir);
}

pub fn acquireExclusive(dir: [:0]const u8) !c_int {
    return acquireMode(dir, 2);
}

/// Hold the project reader lock across path lookup and use. For a longer
/// lease acquire the store directory while still holding the project lock.
pub fn acquireShared(dir: [:0]const u8) !c_int {
    return acquireMode(dir, 1);
}

pub fn release(fd: c_int) void {
    _ = std.c.close(fd);
}

/// Downgrades an exclusive lock on `fd` to a shared lock without releasing it.
pub fn downgradeToShared(fd: c_int) !void {
    if (flock(fd, 1 | 4) != 0) return error.InstallBusy;
}

pub fn hasPendingRecovery(io: std.Io, history_dir: []const u8) bool {
    _ = io;
    var alloc_buf: [std.fs.max_path_bytes + 64]u8 = undefined;
    if (history_dir.len > 0 and history_dir[0] == '/') {
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        for ([_][]const u8{ "pending", "journal" }) |name| {
            const path = std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ history_dir, name }) catch return true;
            var fba = std.heap.FixedBufferAllocator.init(&alloc_buf);
            if (fsopen.statNoFollow(fba.allocator(), fsopen.CWD, path)) |_| {
                return true;
            } else |err| switch (err) {
                fsopen.Error.NotFound, fsopen.Error.NotDir => {},
                else => return true,
            }
        }
        return false;
    }

    var fba = std.heap.FixedBufferAllocator.init(&alloc_buf);
    var dir = fsopen.openDir(fba.allocator(), fsopen.CWD, history_dir, .{
        .source = .project,
        .max_bytes = 0,
    }) catch |err| switch (err) {
        fsopen.Error.NotFound, fsopen.Error.NotDir => return false,
        else => return true,
    };
    defer dir.close();

    for ([_][]const u8{ "pending", "journal" }) |name| {
        fba.reset();
        if (fsopen.statNoFollow(fba.allocator(), dir.fd, name)) |_| {
            return true;
        } else |err| switch (err) {
            fsopen.Error.NotFound, fsopen.Error.NotDir => {},
            else => return true,
        }
    }
    return false;
}

pub const RecoverFn = *const fn (ctx: *anyopaque, io: std.Io) anyerror!void;

pub const ReaderLease = struct {
    project_fd: ?c_int = null,
    store_fd: ?c_int = null,

    /// Drops the project directory shared lock while keeping any leased store
    /// directory inode pinned across long-lived child execution.
    pub fn releaseProject(self: *ReaderLease) void {
        if (self.project_fd) |fd| {
            release(fd);
            self.project_fd = null;
        }
    }

    pub fn deinit(self: *ReaderLease) void {
        if (self.store_fd) |fd| {
            release(fd);
            self.store_fd = null;
        }
        self.releaseProject();
    }
};

/// Acquires a shared reader lock on `project_dir`, recovering any pending
/// journal under an exclusive lock first, then optionally pins `store_dir`
/// while holding the project shared lock so the active store inode cannot be
/// swapped mid-lookup or collected by `qpk gc` while leased.
pub fn acquireReaderLease(
    io: std.Io,
    project_dir: [:0]const u8,
    history_dir: []const u8,
    store_dir: ?[:0]const u8,
    recover_ctx: *anyopaque,
    recover_fn: RecoverFn,
) !ReaderLease {
    var lease = ReaderLease{};
    errdefer lease.deinit();

    var pfd = try acquireShared(project_dir);
    if (hasPendingRecovery(io, history_dir)) {
        release(pfd);
        const wfd = try acquireExclusive(project_dir);
        errdefer release(wfd);
        try recover_fn(recover_ctx, io);
        try downgradeToShared(wfd);
        pfd = wfd;
    }
    lease.project_fd = pfd;

    if (store_dir) |sd| {
        lease.store_fd = acquireShared(sd) catch |err| switch (err) {
            error.FileNotFound => null,
            // The store folder is a symlink or not a directory: the owner's
            // no-follow walk reports the same refusal.
            error.SymLinkLoop, error.NotDir => return error.PathEscape,
            else => return err,
        };
    }
    return lease;
}

fn acquireMode(dir: [:0]const u8, mode: c_int) !c_int {
    const fd = try std.posix.openatZ(std.posix.AT.FDCWD, dir.ptr, .{
        .ACCMODE = .RDONLY,
        .DIRECTORY = true,
        .NOFOLLOW = true,
        .CLOEXEC = true,
    }, 0);
    errdefer _ = std.c.close(fd);
    if (flock(fd, mode | 4) != 0) return error.InstallBusy;
    return fd;
}

pub fn temporary(a: Allocator, parent: []const u8) ![:0]u8 {
    const path = try std.fmt.allocPrintSentinel(a, "{s}/qpk-XXXXXX", .{parent}, 0);
    errdefer a.free(path);
    _ = mkdtemp(path.ptr) orelse return error.StagingFailed;
    return path;
}

pub fn move(from: [:0]const u8, to: [:0]const u8) !void {
    if (rename(from.ptr, to.ptr) != 0) return error.PublishFailed;
}

pub fn exchange(from: [:0]const u8, to: [:0]const u8) !void {
    switch (builtin.os.tag) {
        .macos => if (renamex_np(from.ptr, to.ptr, 2) != 0) return error.SwapFailed,
        .linux => {
            const linux = std.os.linux;
            const cwd: usize = @bitCast(@as(isize, std.posix.AT.FDCWD));
            if (linux.syscall5(.renameat2, cwd, @intFromPtr(from.ptr), cwd, @intFromPtr(to.ptr), 2) != 0)
                return error.SwapFailed;
        },
        else => return error.UnsupportedPlatform,
    }
}

pub fn parentDir(path: []const u8) []const u8 {
    const trimmed = std.mem.trimEnd(u8, path, "/");
    if (trimmed.len == 0) return if (path.len > 0 and path[0] == '/') "/" else ".";
    if (std.mem.lastIndexOfScalar(u8, trimmed, '/')) |idx| {
        return if (idx == 0) "/" else trimmed[0..idx];
    }
    return ".";
}

fn syncFd(fd: c_int) !SyncMethod {
    const m = fsopen.syncFd(fd) catch return error.SyncFailed;
    return switch (m) {
        .fullfsync => .fullfsync,
        .fsync => .fsync,
    };
}

pub fn syncFile(path: [:0]const u8) !void {
    const fd = std.posix.openatZ(std.posix.AT.FDCWD, path.ptr, .{
        .ACCMODE = .RDONLY,
        .NOFOLLOW = true,
        .CLOEXEC = true,
    }, 0) catch |err| switch (err) {
        error.AccessDenied, error.FileNotFound => return err,
        else => return error.SyncFailed,
    };
    defer _ = std.c.close(fd);
    const method = try syncFd(fd);
    if (sync_observer) |obs| obs(.file, method, path);
}

pub fn syncDir(dir: [:0]const u8) !void {
    const fd = std.posix.openatZ(std.posix.AT.FDCWD, dir.ptr, .{
        .ACCMODE = .RDONLY,
        .DIRECTORY = true,
        .NOFOLLOW = true,
        .CLOEXEC = true,
    }, 0) catch |err| switch (err) {
        error.AccessDenied, error.FileNotFound => return err,
        else => return error.SyncFailed,
    };
    defer _ = std.c.close(fd);
    const method = try syncFd(fd);
    if (sync_observer) |obs| obs(.dir, method, dir);
}

pub fn syncParent(a: Allocator, path: []const u8) !void {
    const dir_z = try a.dupeSentinel(u8, parentDir(path), 0);
    defer a.free(dir_z);
    try syncDir(dir_z);
}

pub fn writeFileDurable(a: Allocator, io: std.Io, path: []const u8, data: []const u8) !void {
    _ = io;
    if (path.len == 0) return error.InvalidPath;
    if (path[0] == '/') {
        const slash = std.mem.lastIndexOfScalar(u8, path, '/') orelse return error.InvalidPath;
        const parent = if (slash == 0) "/" else path[0..slash];
        const leaf = path[slash + 1 ..];
        var pdir = try fsopen.openDir(a, fsopen.CWD, parent, .{ .source = .typed, .max_bytes = 0 });
        defer pdir.close();
        try fsopen.replaceFile(a, pdir.fd, leaf, data, .{ .source = .project, .max_bytes = 0 });
    } else {
        try fsopen.replaceFile(a, fsopen.CWD, path, data, .{ .source = .project, .max_bytes = 0 });
    }
    if (sync_observer) |obs| {
        const method: SyncMethod = if (builtin.os.tag == .macos) .fullfsync else .fsync;
        obs(.file, method, path);
        obs(.dir, method, parentDir(path));
    }
}

pub fn moveDurable(a: Allocator, from: [:0]const u8, to: [:0]const u8) !void {
    try move(from, to);
    const to_parent = parentDir(to);
    try syncParent(a, to);
    const from_parent = parentDir(from);
    if (!std.mem.eql(u8, from_parent, to_parent)) {
        try syncParent(a, from);
    }
}

pub fn exchangeDurable(a: Allocator, from: [:0]const u8, to: [:0]const u8) !void {
    try syncDir(from);
    try syncDir(to);
    try exchange(from, to);
    const to_parent = parentDir(to);
    try syncParent(a, to);
    const from_parent = parentDir(from);
    if (!std.mem.eql(u8, from_parent, to_parent)) {
        try syncParent(a, from);
    }
}

pub fn deleteFileDurable(a: Allocator, io: std.Io, path: []const u8) !void {
    try std.Io.Dir.cwd().deleteFile(io, path);
    try syncParent(a, path);
}

pub fn link(a: Allocator, io: std.Io, parent: []const u8, target: []const u8, path: []const u8) !void {
    const tmp = try temporary(a, parent);
    defer a.free(tmp);
    defer std.Io.Dir.cwd().deleteTree(io, tmp) catch {};
    const src = try std.fmt.allocPrintSentinel(a, "{s}/link", .{tmp}, 0);
    defer a.free(src);
    const dst = try a.dupeSentinel(u8, path, 0);
    defer a.free(dst);
    const value = try a.dupeSentinel(u8, target, 0);
    defer a.free(value);
    if (symlink(value.ptr, src.ptr) != 0) return error.LinkFailed;
    try moveDurable(a, src, dst);
}

// ── Monotonic Generation Epoch ───────────────────────────────────────────────

fn joinPathZ(a: Allocator, dir: []const u8, name: []const u8) ![:0]u8 {
    return std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir, name }, 0);
}

fn readControlledFile(a: Allocator, path: []const u8, max_bytes: usize) fsopen.Error![]u8 {
    if (path.len == 0) return fsopen.Error.PathEscape;
    if (path[0] == '/') {
        const slash = std.mem.lastIndexOfScalar(u8, path, '/') orelse return fsopen.Error.PathEscape;
        const parent = if (slash == 0) "/" else path[0..slash];
        const leaf = path[slash + 1 ..];
        var pdir = try fsopen.openDir(a, fsopen.CWD, parent, .{ .source = .typed, .max_bytes = 0 });
        defer pdir.close();
        return fsopen.readAlloc(a, pdir.fd, leaf, .{ .source = .project, .max_bytes = max_bytes });
    }
    return fsopen.readAlloc(a, fsopen.CWD, path, .{ .source = .project, .max_bytes = max_bytes });
}

fn isContainedUnderDir(dir: []const u8, candidate: []const u8) bool {
    const clean_dir = std.mem.trimEnd(u8, dir, "/");
    if (clean_dir.len == 0 or candidate.len <= clean_dir.len + 1) return false;
    if (!std.mem.startsWith(u8, candidate, clean_dir)) return false;
    if (candidate[clean_dir.len] != '/') return false;
    const rel = candidate[clean_dir.len + 1 ..];
    var it = std.mem.splitScalar(u8, rel, '/');
    while (it.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".") or std.mem.eql(u8, seg, "..")) return false;
    }
    return true;
}

pub fn readEpoch(a: Allocator, io: std.Io, history_dir: []const u8) !u64 {
    _ = io;
    const path = try joinPathZ(a, history_dir, "epoch");
    defer a.free(path);
    const bytes = readControlledFile(a, path, 64) catch |err| switch (err) {
        fsopen.Error.NotFound => return 0,
        else => return err,
    };
    defer a.free(bytes);
    const trimmed = std.mem.trim(u8, bytes, " \t\r\n");
    if (trimmed.len == 0) return error.InvalidEpoch;
    return std.fmt.parseInt(u64, trimmed, 10) catch return error.InvalidEpoch;
}

pub fn writeEpochDurable(a: Allocator, io: std.Io, history_dir: []const u8, epoch: u64) !void {
    const current = try readEpoch(a, io, history_dir);
    if (current >= epoch) return;
    const dst = try joinPathZ(a, history_dir, "epoch");
    defer a.free(dst);
    const text = try std.fmt.allocPrint(a, "{d}\n", .{epoch});
    defer a.free(text);
    try writeFileDurable(a, io, dst, text);
}

// ── Unified Journaled Generation Publication & Recovery ──────────────────────

pub const JournalConfig = struct {
    history_dir: []const u8,
    live_dir: []const u8,
    /// Filename inside both `stage_dir` and `live_dir` holding the authoritative generation payload.
    marker_name: []const u8,
    /// Optional external file atomically replaced from `pending` on commit (e.g. `quickpack.lock`).
    external_target: ?[]const u8 = null,
};

pub const PublishHooks = struct {
    on_enospc_draft: ?*const fn () anyerror!void = null,
    on_crash_draft: ?*const fn () anyerror!void = null,
    on_crash_pending: ?*const fn () anyerror!void = null,
    on_crash_exchanged: ?*const fn () anyerror!void = null,
    on_enospc_publish: ?*const fn () anyerror!void = null,
    on_crash_published: ?*const fn () anyerror!void = null,
};

pub const VerifyFn = *const fn (ctx: *anyopaque, live_dir: []const u8, payload: []const u8) anyerror!void;

const JournalMeta = struct {
    stage_dir: []const u8,
    stage_inode: u64,
    target_epoch: u64,
    prior_payload_path: []const u8,
};

fn formatJournalMeta(a: Allocator, stage_dir: []const u8, stage_inode: u64, target_epoch: u64, prior_payload_path: ?[]const u8) ![]u8 {
    return std.fmt.allocPrint(a, "v1\nstage={s}\ninode={d}\nepoch={d}\nprior={s}\n", .{
        stage_dir,
        stage_inode,
        target_epoch,
        prior_payload_path orelse "",
    });
}

fn parseJournalMeta(bytes: []const u8) !JournalMeta {
    var it = std.mem.splitScalar(u8, bytes, '\n');
    const ver = it.next() orelse return error.InvalidJournal;
    if (!std.mem.eql(u8, ver, "v1")) return error.InvalidJournal;
    var stage_opt: ?[]const u8 = null;
    var inode_opt: ?u64 = null;
    var epoch_opt: ?u64 = null;
    var prior: []const u8 = "";
    while (it.next()) |line| {
        if (line.len == 0) continue;
        if (std.mem.startsWith(u8, line, "stage=")) {
            stage_opt = line["stage=".len..];
        } else if (std.mem.startsWith(u8, line, "inode=")) {
            inode_opt = std.fmt.parseInt(u64, line["inode=".len..], 10) catch return error.InvalidJournal;
        } else if (std.mem.startsWith(u8, line, "epoch=")) {
            epoch_opt = std.fmt.parseInt(u64, line["epoch=".len..], 10) catch return error.InvalidJournal;
        } else if (std.mem.startsWith(u8, line, "prior=")) {
            prior = line["prior=".len..];
        } else {
            return error.InvalidJournal;
        }
    }
    const stage_dir = stage_opt orelse return error.InvalidJournal;
    if (stage_dir.len == 0) return error.InvalidJournal;
    const stage_inode = inode_opt orelse return error.InvalidJournal;
    const target_epoch = epoch_opt orelse return error.InvalidJournal;
    return .{
        .stage_dir = stage_dir,
        .stage_inode = stage_inode,
        .target_epoch = target_epoch,
        .prior_payload_path = prior,
    };
}

fn readOptionalFile(a: Allocator, io: std.Io, path: []const u8) !?[]u8 {
    _ = io;
    return readControlledFile(a, path, 4 * 1024 * 1024) catch |err| switch (err) {
        fsopen.Error.NotFound => null,
        else => return err,
    };
}

fn dirInodeNoFollow(a: Allocator, path: []const u8) ?u64 {
    const st = fsopen.statNoFollow(a, fsopen.CWD, path) catch return null;
    if (st.kind != .directory) return null;
    return st.ino;
}

fn commitExternal(a: Allocator, io: std.Io, pending_z: [:0]const u8, external_target: ?[]const u8) !void {
    if (external_target) |ext| {
        const ext_z = try a.dupeSentinel(u8, ext, 0);
        defer a.free(ext_z);
        try moveDurable(a, pending_z, ext_z);
    } else {
        try deleteFileDurable(a, io, pending_z);
    }
}

/// Durably publishes `stage_dir` into `cfg.live_dir` with a crash-recoverable journal
/// and monotonic epoch update. On commit failure after exchange, swaps back cleanly
/// or returns `error.RecoveryRequired` so the next `recoverTransaction` converges.
pub fn publishTransaction(
    allocator: Allocator,
    io: std.Io,
    cfg: JournalConfig,
    stage_dir: [:0]const u8,
    payload: []const u8,
    prior_payload_path: ?[]const u8,
    target_epoch: u64,
    hooks: PublishHooks,
) !void {
    if (payload.len > 4 * 1024 * 1024) return error.LockTooLarge;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cwd = std.Io.Dir.cwd();

    // Fail closed if the existing epoch record is malformed before staging or swapping.
    _ = try readEpoch(a, io, cfg.history_dir);

    const draft = try joinPathZ(a, cfg.history_dir, "draft");
    const pending = try joinPathZ(a, cfg.history_dir, "pending");
    const journal_tmp = try joinPathZ(a, cfg.history_dir, "journal.tmp");
    const journal = try joinPathZ(a, cfg.history_dir, "journal");
    const live_z = try a.dupeSentinel(u8, cfg.live_dir, 0);

    cwd.deleteFile(io, draft) catch |err| if (err != error.FileNotFound) return err;
    defer cwd.deleteFile(io, draft) catch {};

    if (hooks.on_enospc_draft) |f| try f();
    try writeFileDurable(a, io, draft, payload);
    if (hooks.on_crash_draft) |f| try f();

    const stage_inode = dirInodeNoFollow(a, stage_dir) orelse return error.StagingFailed;
    const meta_bytes = try formatJournalMeta(a, stage_dir, stage_inode, target_epoch, prior_payload_path);
    try writeFileDurable(a, io, journal, meta_bytes);
    _ = journal_tmp;

    try moveDurable(a, draft, pending);
    if (hooks.on_crash_pending) |f| try f();

    exchangeDurable(a, stage_dir, live_z) catch |err| {
        deleteFileDurable(a, io, pending) catch {};
        deleteFileDurable(a, io, journal) catch {};
        return err;
    };
    if (hooks.on_crash_exchanged) |f| try f();

    const commit_res: anyerror!void = blk: {
        if (hooks.on_enospc_publish) |f| f() catch |err| break :blk err;
        commitExternal(a, io, pending, cfg.external_target) catch |err| break :blk err;
        break :blk {};
    };
    commit_res catch |err| {
        exchangeDurable(a, stage_dir, live_z) catch return error.RecoveryRequired;
        deleteFileDurable(a, io, pending) catch {};
        deleteFileDurable(a, io, journal) catch {};
        return err;
    };

    try writeEpochDurable(a, io, cfg.history_dir, target_epoch);
    deleteFileDurable(a, io, journal) catch {};
    if (hooks.on_crash_published) |f| try f();
}

/// Converges any interrupted transaction under exclusive ownership.
/// Verifies the exchanged live generation before committing `pending`; if the
/// exchanged generation is missing, malformed, or fails verification, restores
/// the displaced prior snapshot recorded in `journal`.
pub fn recoverTransaction(
    allocator: Allocator,
    io: std.Io,
    cfg: JournalConfig,
    verify_ctx: *anyopaque,
    verify_fn: VerifyFn,
) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const draft = try joinPathZ(a, cfg.history_dir, "draft");
    const pending = try joinPathZ(a, cfg.history_dir, "pending");
    const journal_tmp = try joinPathZ(a, cfg.history_dir, "journal.tmp");
    const journal = try joinPathZ(a, cfg.history_dir, "journal");
    const live_z = try a.dupeSentinel(u8, cfg.live_dir, 0);

    const pending_bytes = readControlledFile(a, pending, 4 * 1024 * 1024) catch |err| switch (err) {
        fsopen.Error.NotFound => {
            // `pending` already committed or absent; finalize epoch only if the exchange happened.
            if (try readOptionalFile(a, io, journal)) |jbytes| {
                if (parseJournalMeta(jbytes)) |meta| {
                    if (isContainedUnderDir(cfg.history_dir, meta.stage_dir)) {
                        if (dirInodeNoFollow(a, cfg.live_dir)) |live_ino| {
                            if (live_ino == meta.stage_inode) {
                                try writeEpochDurable(a, io, cfg.history_dir, meta.target_epoch);
                            }
                        }
                    }
                } else |_| {}
                try deleteFileDurable(a, io, journal);
            }
            deleteFileDurable(a, io, draft) catch {};
            deleteFileDurable(a, io, journal_tmp) catch {};
            return;
        },
        else => return err,
    };

    const meta_opt: ?JournalMeta = if (try readOptionalFile(a, io, journal)) |jbytes|
        parseJournalMeta(jbytes) catch null
    else
        null;

    const live_marker_path = try joinPathZ(a, cfg.live_dir, cfg.marker_name);
    const live_marker = try readOptionalFile(a, io, live_marker_path);

    if (meta_opt) |meta| {
        if (!isContainedUnderDir(cfg.history_dir, meta.stage_dir)) return error.InvalidJournal;
        if (meta.prior_payload_path.len > 0 and !isContainedUnderDir(cfg.history_dir, meta.prior_payload_path)) {
            return error.InvalidJournal;
        }
        const stage_z = try a.dupeSentinel(u8, meta.stage_dir, 0);
        const live_ino = dirInodeNoFollow(a, cfg.live_dir);
        const stage_ino = dirInodeNoFollow(a, meta.stage_dir);

        // Exchange did not occur (crash:pending): stage still owns the staged inode.
        if (stage_ino != null and stage_ino.? == meta.stage_inode and (live_ino == null or live_ino.? != meta.stage_inode)) {
            try deleteFileDurable(a, io, pending);
            deleteFileDurable(a, io, journal) catch {};
            deleteFileDurable(a, io, draft) catch {};
            deleteFileDurable(a, io, journal_tmp) catch {};
            return;
        }

        const exchanged = live_ino != null and live_ino.? == meta.stage_inode;
        const live_valid = live_marker != null and std.mem.eql(u8, live_marker.?, pending_bytes) and blk_v: {
            verify_fn(verify_ctx, cfg.live_dir, pending_bytes) catch break :blk_v false;
            break :blk_v true;
        };
        if (exchanged and live_valid) {
            _ = try readEpoch(a, io, cfg.history_dir);
            try commitExternal(a, io, pending, cfg.external_target);
            try writeEpochDurable(a, io, cfg.history_dir, meta.target_epoch);
            deleteFileDurable(a, io, journal) catch {};
            deleteFileDurable(a, io, draft) catch {};
            deleteFileDurable(a, io, journal_tmp) catch {};
            return;
        }

        // Exchanged generation is corrupted or incomplete: restore displaced prior snapshot.
        if (exchanged) {
            if (stage_ino == null) return error.RecoveryRequired;
            const prior_bytes: ?[]u8 = if (meta.prior_payload_path.len > 0)
                try readOptionalFile(a, io, meta.prior_payload_path)
            else
                null;
            try exchangeDurable(a, stage_z, live_z);
            if (cfg.external_target) |ext| {
                if (prior_bytes) |pb| {
                    const cur_ext = try readOptionalFile(a, io, ext);
                    if (cur_ext == null or !std.mem.eql(u8, cur_ext.?, pb)) {
                        try writeFileDurable(a, io, ext, pb);
                    }
                }
            }
            try deleteFileDurable(a, io, pending);
            deleteFileDurable(a, io, journal) catch {};
            deleteFileDurable(a, io, draft) catch {};
            deleteFileDurable(a, io, journal_tmp) catch {};
            return;
        }

        // Neither directory holds the staged inode (e.g., external intervention).
        if (live_valid) {
            _ = try readEpoch(a, io, cfg.history_dir);
            try commitExternal(a, io, pending, cfg.external_target);
            try writeEpochDurable(a, io, cfg.history_dir, meta.target_epoch);
            deleteFileDurable(a, io, journal) catch {};
            return;
        }
        return error.RecoveryRequired;
    }

    // Legacy `pending` without companion `journal` metadata.
    const live_valid = live_marker != null and std.mem.eql(u8, live_marker.?, pending_bytes) and blk_leg: {
        verify_fn(verify_ctx, cfg.live_dir, pending_bytes) catch break :blk_leg false;
        break :blk_leg true;
    };
    if (live_valid) {
        try commitExternal(a, io, pending, cfg.external_target);
    } else {
        try deleteFileDurable(a, io, pending);
    }
}
