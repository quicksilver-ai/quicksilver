//! Single-process generation owner, durability barriers, and unified journaled
//! atomic publication and crash recovery on Darwin/Linux.
//!
//! Only one `qpk` command may run at a time per project and store. Cross-process
//! locking is not implemented; crash recovery converges any interrupted
//! transaction before the next command reads project state.
const std = @import("std");
const builtin = @import("builtin");
const fsopen = @import("fsopen");

const Allocator = std.mem.Allocator;

extern "c" fn rename(from: [*:0]const u8, to: [*:0]const u8) c_int;
extern "c" fn renamex_np(from: [*:0]const u8, to: [*:0]const u8, flags: c_uint) c_int;
extern "c" fn mkdtemp(template: [*:0]u8) ?[*:0]u8;
extern "c" fn symlink(target: [*:0]const u8, path: [*:0]const u8) c_int;

pub const SyncKind = enum { file, dir };
pub const SyncMethod = enum { fullfsync, fsync };

/// Optional test observer invoked after each completed durability barrier.
pub var sync_observer: ?*const fn (SyncKind, SyncMethod, []const u8) void = null;

/// Optional test-only hooks invoked between a rename/unlink and its trailing fsync
/// so unit tests can exercise post-rename durability failures (P02, P03, P04, P05).
pub var test_post_exchange_hook: ?*const fn (from: []const u8, to: []const u8) anyerror!void = null;
pub var test_post_move_hook: ?*const fn (from: []const u8, to: []const u8) anyerror!void = null;
pub var test_post_delete_hook: ?*const fn (path: []const u8) anyerror!void = null;

fn checkpoint(point: []const u8) !void {
    const root = @import("root");
    if (@hasDecl(root, "inject")) try root.inject(point);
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
    if (test_post_move_hook) |f| try f(from, to);
    if (std.mem.endsWith(u8, from, "/pending")) try checkpoint("fail:after-commit");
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
    if (test_post_exchange_hook) |f| try f(from, to);
    try checkpoint("fail:after-exchange");
    const to_parent = parentDir(to);
    try syncParent(a, to);
    const from_parent = parentDir(from);
    if (!std.mem.eql(u8, from_parent, to_parent)) {
        try syncParent(a, from);
    }
}

pub fn deleteFileDurable(a: Allocator, io: std.Io, path: []const u8) !void {
    try std.Io.Dir.cwd().deleteFile(io, path);
    if (test_post_delete_hook) |f| try f(path);
    if (std.mem.endsWith(u8, path, "/pending")) try checkpoint("fail:after-commit");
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

// ── Unified Generation Owner, Journaled Publication & Recovery ───────────────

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

pub const VerifyFn = *const fn (a: Allocator, io: std.Io, live_dir: []const u8, payload: []const u8) anyerror!void;

pub const JournalConfig = struct {
    history_dir: []const u8,
    live_dir: []const u8,
    /// Filename inside both `stage_dir` and `live_dir` holding the authoritative generation payload.
    marker_name: []const u8,
    /// Optional external file atomically replaced from `pending` on commit (e.g. `quickpack.lock`).
    external_target: ?[]const u8 = null,
    /// Optional manifest file read on `Generation.open` and written via `Generation.writeManifest`.
    manifest_target: ?[]const u8 = null,
    /// Verification callback used during crash recovery.
    verify_fn: VerifyFn,
    /// Optional fault-injection checkpoint fired after crash recovery in `Generation.open`.
    open_checkpoint: ?[]const u8 = null,
};

pub const PublishHooks = struct {
    on_enospc_draft: ?*const fn () anyerror!void = null,
    on_crash_draft: ?*const fn () anyerror!void = null,
    on_crash_pending: ?*const fn () anyerror!void = null,
    on_crash_exchanged: ?*const fn () anyerror!void = null,
    on_enospc_publish: ?*const fn () anyerror!void = null,
    on_crash_published: ?*const fn () anyerror!void = null,
};

const JournalMeta = struct {
    stage_dir: []const u8,
    stage_inode: u64,
    prior_payload_path: []const u8,
    keep_external: bool = false,
};

fn formatJournalMeta(
    a: Allocator,
    stage_dir: []const u8,
    stage_inode: u64,
    prior_payload_path: ?[]const u8,
    keep_external: bool,
) ![]u8 {
    if (keep_external) {
        return std.fmt.allocPrint(a, "v1\nstage={s}\ninode={d}\nprior={s}\nkeep=1\n", .{
            stage_dir,
            stage_inode,
            prior_payload_path orelse "",
        });
    }
    return std.fmt.allocPrint(a, "v1\nstage={s}\ninode={d}\nprior={s}\n", .{
        stage_dir,
        stage_inode,
        prior_payload_path orelse "",
    });
}

fn parseJournalMeta(bytes: []const u8) !JournalMeta {
    var it = std.mem.splitScalar(u8, bytes, '\n');
    const ver = it.next() orelse return error.InvalidJournal;
    if (!std.mem.eql(u8, ver, "v1")) return error.InvalidJournal;
    var stage_opt: ?[]const u8 = null;
    var inode_opt: ?u64 = null;
    var prior: []const u8 = "";
    var keep_external = false;
    while (it.next()) |line| {
        if (line.len == 0) continue;
        if (std.mem.startsWith(u8, line, "stage=")) {
            stage_opt = line["stage=".len..];
        } else if (std.mem.startsWith(u8, line, "inode=")) {
            inode_opt = std.fmt.parseInt(u64, line["inode=".len..], 10) catch return error.InvalidJournal;
        } else if (std.mem.startsWith(u8, line, "epoch=")) {
            // Accepted and ignored so journals written by older releases still recover.
            _ = std.fmt.parseInt(u64, line["epoch=".len..], 10) catch return error.InvalidJournal;
        } else if (std.mem.startsWith(u8, line, "prior=")) {
            prior = line["prior=".len..];
        } else if (std.mem.startsWith(u8, line, "keep=")) {
            const val = line["keep=".len..];
            if (std.mem.eql(u8, val, "1")) {
                keep_external = true;
            } else if (std.mem.eql(u8, val, "0")) {
                keep_external = false;
            } else {
                return error.InvalidJournal;
            }
        } else {
            return error.InvalidJournal;
        }
    }
    const stage_dir = stage_opt orelse return error.InvalidJournal;
    if (stage_dir.len == 0) return error.InvalidJournal;
    const stage_inode = inode_opt orelse return error.InvalidJournal;
    return .{
        .stage_dir = stage_dir,
        .stage_inode = stage_inode,
        .prior_payload_path = prior,
        .keep_external = keep_external,
    };
}

fn readOptionalFile(a: Allocator, io: std.Io, path: []const u8) !?[]u8 {
    _ = io;
    return readControlledFile(a, path, 4 * 1024 * 1024) catch |err| switch (err) {
        fsopen.Error.NotFound => null,
        else => return err,
    };
}

pub const DirInodeState = union(enum) {
    present: u64,
    absent,
    unknown,
};

/// Test-only hook to simulate `lstat` returning `.unknown` (e.g. EIO/EACCES)
/// after an exchange/move failure.
pub var test_dir_inode_override: ?*const fn ([]const u8) ?DirInodeState = null;

fn dirInodeStateNoFollow(a: Allocator, path: []const u8) DirInodeState {
    if (test_dir_inode_override) |hook| {
        if (hook(path)) |forced| return forced;
    }
    const stat = fsopen.statNoFollow(a, fsopen.CWD, path) catch |err| switch (err) {
        fsopen.Error.NotFound, fsopen.Error.NotDir => return .absent,
        else => return .unknown,
    };
    if (stat.kind != .directory) return .absent;
    return .{ .present = stat.ino };
}

const PendingPresence = enum { present, absent, unknown };

fn checkPendingPresence(a: Allocator, pending: []const u8) PendingPresence {
    _ = fsopen.statNoFollow(a, fsopen.CWD, pending) catch |err| switch (err) {
        fsopen.Error.NotFound, fsopen.Error.NotDir => return .absent,
        else => return .unknown,
    };
    return .present;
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

/// Converges any interrupted transaction in `cfg.history_dir`.
/// Verifies the exchanged live generation before committing `pending`; if the
/// exchanged generation is missing, malformed, or fails verification, restores
/// the displaced prior snapshot recorded in `journal`.
fn recoverTransaction(
    allocator: Allocator,
    io: std.Io,
    cfg: JournalConfig,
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
            // `pending` already committed or absent; clean up stale journal artifacts.
            if (checkPendingPresence(a, journal) == .present) {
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
        const live_state = dirInodeStateNoFollow(a, cfg.live_dir);
        const stage_state = dirInodeStateNoFollow(a, meta.stage_dir);
        if (live_state == .unknown or stage_state == .unknown) return error.RecoveryRequired;
        const live_ino: ?u64 = switch (live_state) {
            .present => |ino| ino,
            .absent => null,
            .unknown => unreachable,
        };
        const stage_ino: ?u64 = switch (stage_state) {
            .present => |ino| ino,
            .absent => null,
            .unknown => unreachable,
        };
        const commit_target: ?[]const u8 = if (meta.keep_external) null else cfg.external_target;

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
            cfg.verify_fn(allocator, io, cfg.live_dir, pending_bytes) catch break :blk_v false;
            break :blk_v true;
        };
        if (exchanged and live_valid) {
            try commitExternal(a, io, pending, commit_target);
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
            if (commit_target) |ext| {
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
            try commitExternal(a, io, pending, commit_target);
            deleteFileDurable(a, io, journal) catch {};
            return;
        }
        return error.RecoveryRequired;
    }

    // Legacy `pending` without companion `journal` metadata.
    const live_valid = live_marker != null and std.mem.eql(u8, live_marker.?, pending_bytes) and blk_leg: {
        cfg.verify_fn(allocator, io, cfg.live_dir, pending_bytes) catch break :blk_leg false;
        break :blk_leg true;
    };
    if (live_valid) {
        try commitExternal(a, io, pending, cfg.external_target);
    } else {
        try deleteFileDurable(a, io, pending);
    }
}

/// Single owner of a project or runtime generation lifecycle:
/// - `open` runs crash recovery before reading lock and manifest bytes.
/// - `publish` returns a typed `Outcome` decided strictly from files on disk so
///   callers retain or delete history slots with one rule (`outcome == .not_started`).
/// - `writeManifest` writes `quickpack.yaml` atomically (temp + rename) only
///   after a committed publish (or directly when no publish was started).
pub const Generation = struct {
    pub const Outcome = enum { not_started, committed, recovery_required };

    pub const LockChange = union(enum) {
        replace: struct {
            bytes: []const u8,
            prior_payload_path: ?[]const u8 = null,
        },
        keep: ?[]const u8,
    };

    pub const PublishResult = struct {
        outcome: Outcome,
        err: ?anyerror = null,
    };

    pub const LockReadErr = union(enum) {
        is_dir,
        unexpected_type: std.Io.File.Kind,
        io: anyerror,
    };

    allocator: Allocator,
    io: std.Io,
    cfg: JournalConfig,
    lock_bytes: ?[]u8 = null,
    lock_read_err: ?LockReadErr = null,
    manifest_bytes: ?[]u8 = null,
    manifest_read_err: ?fsopen.Error = null,
    publish_state: enum { idle, committed, failed } = .idle,

    /// Runs crash recovery if a journal or `pending` file exists, then reads
    /// lock and manifest bytes. Refuses symlinked or non-directory `live_dir`
    /// and `history_dir` with `error.PathEscape`.
    pub fn open(allocator: Allocator, io: std.Io, cfg: JournalConfig) !Generation {
        const cwd = std.Io.Dir.cwd();
        if (cwd.statFile(io, cfg.live_dir, .{ .follow_symlinks = false })) |st| {
            if (st.kind != .directory) return error.PathEscape;
        } else |err| switch (err) {
            error.FileNotFound, error.NotDir => {},
            else => return err,
        }
        if (cwd.statFile(io, cfg.history_dir, .{ .follow_symlinks = false })) |st| {
            if (st.kind != .directory) return error.PathEscape;
        } else |err| switch (err) {
            error.FileNotFound, error.NotDir => {},
            else => return err,
        }

        if (hasPendingRecovery(io, cfg.history_dir)) {
            try recoverTransaction(allocator, io, cfg);
        }
        if (cfg.open_checkpoint) |cp| {
            try checkpoint(cp);
        }

        var gen = Generation{
            .allocator = allocator,
            .io = io,
            .cfg = cfg,
        };
        errdefer gen.deinit();

        if (cfg.external_target) |ext| {
            if (cwd.statFile(io, ext, .{})) |info| {
                if (info.kind == .directory) {
                    gen.lock_read_err = .is_dir;
                } else if (info.kind != .file) {
                    gen.lock_read_err = .{ .unexpected_type = info.kind };
                } else {
                    if (cwd.readFileAlloc(io, ext, allocator, .limited(4 * 1024 * 1024))) |bytes| {
                        gen.lock_bytes = bytes;
                    } else |err| {
                        gen.lock_read_err = .{ .io = err };
                    }
                }
            } else |err| switch (err) {
                error.FileNotFound => {},
                error.IsDir => gen.lock_read_err = .is_dir,
                else => gen.lock_read_err = .{ .io = err },
            }
        }

        if (cfg.manifest_target) |mpath| {
            if (fsopen.readAlloc(allocator, fsopen.CWD, mpath, .{
                .source = .project,
                .max_bytes = 4 * 1024 * 1024,
            })) |bytes| {
                gen.manifest_bytes = bytes;
            } else |err| switch (err) {
                fsopen.Error.NotFound => {},
                else => gen.manifest_read_err = err,
            }
        }

        return gen;
    }

    pub fn deinit(self: *Generation) void {
        if (self.lock_bytes) |b| {
            self.allocator.free(b);
            self.lock_bytes = null;
        }
        if (self.manifest_bytes) |b| {
            self.allocator.free(b);
            self.manifest_bytes = null;
        }
    }

    pub fn lockBytes(self: *const Generation) ?[]const u8 {
        return self.lock_bytes;
    }

    pub fn manifestBytes(self: *const Generation) ?[]const u8 {
        return self.manifest_bytes;
    }

    /// Publishes `stage_dir` into `cfg.live_dir` and updates `cfg.external_target`
    /// according to `lock`. Never returns a bare error: the returned `Outcome`
    /// is derived from the files on disk so callers decide slot retention with
    /// one rule (`outcome != .not_started`).
    pub fn publish(self: *Generation, stage_dir: [:0]const u8, lock: LockChange) PublishResult {
        return self.publishWithHooks(stage_dir, lock, .{});
    }

    pub fn publishWithHooks(
        self: *Generation,
        stage_dir: [:0]const u8,
        lock: LockChange,
        hooks: PublishHooks,
    ) PublishResult {
        const res = self.publishImpl(stage_dir, lock, hooks);
        self.publish_state = if (res.outcome == .committed and res.err == null) .committed else .failed;
        return res;
    }

    fn publishImpl(
        self: *Generation,
        stage_dir: [:0]const u8,
        lock: LockChange,
        hooks: PublishHooks,
    ) PublishResult {
        const payload: ?[]const u8 = switch (lock) {
            .replace => |r| r.bytes,
            .keep => |p| p,
        };
        const prior_payload_path: ?[]const u8 = switch (lock) {
            .replace => |r| r.prior_payload_path,
            .keep => null,
        };
        const keep_external = switch (lock) {
            .replace => false,
            .keep => true,
        };

        if (payload) |p| {
            if (p.len > 4 * 1024 * 1024) return .{ .outcome = .not_started, .err = error.LockTooLarge };
        }

        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const io = self.io;
        const cfg = self.cfg;
        const cwd = std.Io.Dir.cwd();

        const stage_inode: u64 = switch (dirInodeStateNoFollow(a, stage_dir)) {
            .present => |ino| ino,
            .absent, .unknown => return .{ .outcome = .not_started, .err = error.StagingFailed },
        };

        const live_exists: bool = if (cwd.statFile(io, cfg.live_dir, .{ .follow_symlinks = false })) |st| blk: {
            if (st.kind != .directory) return .{ .outcome = .not_started, .err = error.PathEscape };
            break :blk true;
        } else |err| switch (err) {
            error.FileNotFound => false,
            else => return .{ .outcome = .not_started, .err = err },
        };

        const live_z = a.dupeSentinel(u8, cfg.live_dir, 0) catch |err|
            return .{ .outcome = .not_started, .err = err };

        // Payload-less publish (legacy runtime rollback without `.qpk-runtime`).
        if (payload == null) {
            if (live_exists) {
                exchangeDurable(a, stage_dir, live_z) catch |err| {
                    return switch (dirInodeStateNoFollow(a, cfg.live_dir)) {
                        .present => |ino| if (ino == stage_inode)
                            .{ .outcome = .committed, .err = err }
                        else
                            .{ .outcome = .not_started, .err = err },
                        .absent => .{ .outcome = .not_started, .err = err },
                        .unknown => .{ .outcome = .recovery_required, .err = err },
                    };
                };
            } else {
                syncDir(stage_dir) catch |err| return .{ .outcome = .not_started, .err = err };
                moveDurable(a, stage_dir, live_z) catch |err| {
                    return switch (dirInodeStateNoFollow(a, cfg.live_dir)) {
                        .present => |ino| if (ino == stage_inode)
                            .{ .outcome = .committed, .err = err }
                        else
                            .{ .outcome = .not_started, .err = err },
                        .absent => .{ .outcome = .not_started, .err = err },
                        .unknown => .{ .outcome = .recovery_required, .err = err },
                    };
                };
            }
            return .{ .outcome = .committed, .err = null };
        }

        const draft = joinPathZ(a, cfg.history_dir, "draft") catch |err|
            return .{ .outcome = .not_started, .err = err };
        const pending = joinPathZ(a, cfg.history_dir, "pending") catch |err|
            return .{ .outcome = .not_started, .err = err };
        const journal_tmp = joinPathZ(a, cfg.history_dir, "journal.tmp") catch |err|
            return .{ .outcome = .not_started, .err = err };
        const journal = joinPathZ(a, cfg.history_dir, "journal") catch |err|
            return .{ .outcome = .not_started, .err = err };

        cwd.deleteFile(io, draft) catch |err| if (err != error.FileNotFound)
            return .{ .outcome = .not_started, .err = err };
        defer cwd.deleteFile(io, draft) catch {};

        if (hooks.on_enospc_draft) |f| f() catch |err|
            return .{ .outcome = .not_started, .err = err };
        writeFileDurable(a, io, draft, payload.?) catch |err|
            return .{ .outcome = .not_started, .err = err };
        if (hooks.on_crash_draft) |f| f() catch |err|
            return .{ .outcome = .not_started, .err = err };

        const meta_bytes = formatJournalMeta(a, stage_dir, stage_inode, prior_payload_path, keep_external) catch |err|
            return .{ .outcome = .not_started, .err = err };
        writeFileDurable(a, io, journal_tmp, meta_bytes) catch |err|
            return .{ .outcome = .not_started, .err = err };
        moveDurable(a, journal_tmp, journal) catch |err|
            return .{ .outcome = .not_started, .err = err };

        moveDurable(a, draft, pending) catch |err| {
            if (checkPendingPresence(a, pending) == .absent) {
                deleteFileDurable(a, io, journal) catch {};
            }
            return .{ .outcome = .not_started, .err = err };
        };
        if (hooks.on_crash_pending) |f| f() catch |err|
            return .{ .outcome = .not_started, .err = err };

        // P02: after an exchange/move error, inspect the live inode before deciding
        // whether the swap happened. If live already holds stage_inode OR stat fails
        // (.unknown), fail closed as `.recovery_required` and keep journal/pending/slot.
        if (live_exists) {
            exchangeDurable(a, stage_dir, live_z) catch |err| {
                switch (dirInodeStateNoFollow(a, cfg.live_dir)) {
                    .present => |ino| if (ino == stage_inode) {
                        return .{ .outcome = .recovery_required, .err = err };
                    },
                    .unknown => return .{ .outcome = .recovery_required, .err = err },
                    .absent => {},
                }
                deleteFileDurable(a, io, pending) catch {};
                deleteFileDurable(a, io, journal) catch {};
                return .{ .outcome = .not_started, .err = err };
            };
        } else {
            syncDir(stage_dir) catch |err| {
                deleteFileDurable(a, io, pending) catch {};
                deleteFileDurable(a, io, journal) catch {};
                return .{ .outcome = .not_started, .err = err };
            };
            moveDurable(a, stage_dir, live_z) catch |err| {
                switch (dirInodeStateNoFollow(a, cfg.live_dir)) {
                    .present => |ino| if (ino == stage_inode) {
                        return .{ .outcome = .recovery_required, .err = err };
                    },
                    .unknown => return .{ .outcome = .recovery_required, .err = err },
                    .absent => {},
                }
                deleteFileDurable(a, io, pending) catch {};
                deleteFileDurable(a, io, journal) catch {};
                return .{ .outcome = .not_started, .err = err };
            };
        }
        if (hooks.on_crash_exchanged) |f| f() catch |err|
            return .{ .outcome = .recovery_required, .err = err };

        const commit_target: ?[]const u8 = if (keep_external) null else cfg.external_target;
        const commit_res: anyerror!void = blk: {
            if (hooks.on_enospc_publish) |f| f() catch |err| break :blk err;
            commitExternal(a, io, pending, commit_target) catch |err| break :blk err;
            break :blk {};
        };
        commit_res catch |err| {
            // P03: decide from files whether the commit happened. If `pending` no
            // longer exists, the rename/unlink succeeded before the trailing fsync
            // error — do not swap back under a committed lock.
            switch (checkPendingPresence(a, pending)) {
                .absent => {
                    deleteFileDurable(a, io, journal) catch {};
                    return .{ .outcome = .committed, .err = err };
                },
                .unknown => {
                    return .{ .outcome = .recovery_required, .err = err };
                },
                .present => {},
            }
            if (live_exists) {
                exchangeDurable(a, stage_dir, live_z) catch {
                    return .{ .outcome = .recovery_required, .err = error.RecoveryRequired };
                };
            } else {
                moveDurable(a, live_z, stage_dir) catch {
                    return .{ .outcome = .recovery_required, .err = error.RecoveryRequired };
                };
            }
            deleteFileDurable(a, io, pending) catch {};
            deleteFileDurable(a, io, journal) catch {};
            return .{ .outcome = .not_started, .err = err };
        };

        deleteFileDurable(a, io, journal) catch {};
        if (hooks.on_crash_published) |f| f() catch |err|
            return .{ .outcome = .committed, .err = err };
        return .{ .outcome = .committed, .err = null };
    }

    /// Writes the project manifest atomically by temp file and rename.
    /// Permitted only after a committed publish, or directly when no publish
    /// was attempted (`add --no-install`, `patch`, `remove` of an unlocked dep).
    pub fn writeManifest(self: *const Generation, bytes: []const u8) !void {
        if (self.publish_state == .failed) return error.PublishNotCommitted;
        const mpath = self.cfg.manifest_target orelse return error.InvalidArgs;
        try fsopen.replaceFile(self.allocator, fsopen.CWD, mpath, bytes, .{
            .source = .project,
            .max_bytes = 4 * 1024 * 1024,
        });
    }
};
