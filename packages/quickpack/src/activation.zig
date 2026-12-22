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

/// Returns true if `history_rel` below `anchor_fd` has a `pending` or `journal` file,
/// or if inspecting `history_rel` / either file fails with a non-NotFound error
/// (including `NotDir`, `IsSymlink`, `NotRegular`, `AccessDenied`).
/// Only `fsopen.Error.NotFound` counts as absent.
pub fn hasPendingRecovery(allocator: Allocator, anchor_fd: fsopen.Fd, history_rel: []const u8) bool {
    var dir = fsopen.openDir(allocator, anchor_fd, history_rel, .{
        .source = .project,
        .max_bytes = 0,
    }) catch |err| switch (err) {
        fsopen.Error.NotFound => return false,
        else => return true,
    };
    defer dir.close();

    for ([_][]const u8{ "pending", "journal" }) |name| {
        const st = fsopen.statOptional(allocator, dir.fd, name, .{
            .source = .walk,
            .max_bytes = 0,
        }, .file) catch return true;
        if (st != null) return true;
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
            const cwd: usize = @bitCast(@as(isize, std.posix.AT.FDCWD));
            if (std.os.linux.syscall5(.renameat2, cwd, @intFromPtr(from.ptr), cwd, @intFromPtr(to.ptr), 2) != 0)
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

fn deleteStagedLinkDir(io: std.Io, tmp: []const u8) void {
    std.Io.Dir.cwd().deleteTree(io, tmp) catch {};
}

pub const StagedLink = struct {
    allocator: Allocator,
    io: std.Io,
    tmp: [:0]u8,
    src: [:0]u8,
    dst: [:0]u8,

    pub fn prepare(a: Allocator, io: std.Io, parent: []const u8, target: []const u8, path: []const u8) !StagedLink {
        const tmp = try temporary(a, parent);
        errdefer {
            deleteStagedLinkDir(io, tmp);
            a.free(tmp);
        }
        const src = try std.fmt.allocPrintSentinel(a, "{s}/link", .{tmp}, 0);
        errdefer a.free(src);
        const dst = try a.dupeSentinel(u8, path, 0);
        errdefer a.free(dst);
        const value = try a.dupeSentinel(u8, target, 0);
        defer a.free(value);
        if (symlink(value.ptr, src.ptr) != 0) return error.LinkFailed;
        return .{
            .allocator = a,
            .io = io,
            .tmp = tmp,
            .src = src,
            .dst = dst,
        };
    }

    pub fn commit(self: *StagedLink) !void {
        try moveDurable(self.allocator, self.src, self.dst);
    }

    pub fn deinit(self: *StagedLink) void {
        deleteStagedLinkDir(self.io, self.tmp);
        self.allocator.free(self.dst);
        self.allocator.free(self.src);
        self.allocator.free(self.tmp);
    }
};

pub fn link(a: Allocator, io: std.Io, parent: []const u8, target: []const u8, path: []const u8) !void {
    var staged = try StagedLink.prepare(a, io, parent, target, path);
    defer staged.deinit();
    try staged.commit();
}

// ── Unified Generation Owner, Journaled Publication & Recovery ───────────────

fn joinPathZ(a: Allocator, dir: []const u8, name: []const u8) ![:0]u8 {
    return std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir, name }, 0);
}

fn joinAnchorPathZ(a: Allocator, anchor_path: []const u8, rel: []const u8) ![:0]u8 {
    const clean_anchor = std.mem.trimEnd(u8, anchor_path, "/");
    if (clean_anchor.len == 0 or std.mem.eql(u8, clean_anchor, ".")) {
        return a.dupeSentinel(u8, rel, 0);
    }
    if (std.mem.eql(u8, clean_anchor, "/")) {
        return std.fmt.allocPrintSentinel(a, "/{s}", .{rel}, 0);
    }
    return std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ clean_anchor, rel }, 0);
}

pub const VerifyFn = *const fn (a: Allocator, io: std.Io, live_dir: []const u8, payload: []const u8) anyerror!void;

/// Three-way result for an optional project file owned by `Generation` / `ScanView`.
/// No caller can read the bytes while overlooking a refusal error.
pub const FileRead = union(enum) {
    absent,
    present: []u8,
    refused: fsopen.Error,

    pub fn deinit(self: *FileRead, allocator: Allocator) void {
        switch (self.*) {
            .present => |b| allocator.free(b),
            .absent, .refused => {},
        }
        self.* = .absent;
    }

    pub fn slice(self: *const FileRead) fsopen.Error!?[]const u8 {
        return switch (self.*) {
            .absent => null,
            .present => |b| b,
            .refused => |err| err,
        };
    }
};

pub const LiveState = union(enum) {
    absent,
    present,
    refused: fsopen.Error,
};

pub const JournalConfig = struct {
    /// Directory fd that `history_rel`, `live_rel`, `external_target`, and `manifest_target`
    /// are relative to (`fsopen.CWD` for project generations, `toolchainsRoot` opened with
    /// `.typed` for runtime generations).
    anchor_fd: fsopen.Fd = fsopen.CWD,
    /// Path string `anchor_fd` was opened from (`"."` for project, `toolchainsRoot` for runtime).
    anchor_path: []const u8 = ".",
    /// Optional realpath of `anchor_path` so runtime journals written across a symlinked
    /// HOME/temp ancestor normalize identically.
    anchor_realpath: ?[]const u8 = null,
    /// History directory path relative to `anchor_fd` (e.g. `.qpk-history` or `.history/<v>`).
    history_rel: []const u8,
    /// Live directory path relative to `anchor_fd` (e.g. `.quickpack` or `<v>`).
    live_rel: []const u8,
    /// Filename inside both `stage_dir` and `live_dir` holding the authoritative generation payload.
    marker_name: []const u8,
    /// Optional external file relative to `anchor_fd` atomically replaced from `pending` on commit (e.g. `quickpack.lock`).
    external_target: ?[]const u8 = null,
    /// Optional manifest file relative to `anchor_fd` read on `Generation.open` and written via `Generation.writeManifest`.
    manifest_target: ?[]const u8 = null,
    /// Verification callback used during crash recovery.
    verify_fn: VerifyFn,
    /// Optional fault-injection checkpoint fired after crash recovery in `Generation.open`.
    open_checkpoint: ?[]const u8 = null,

    pub fn historyPathAlloc(self: JournalConfig, a: Allocator) ![:0]u8 {
        return joinAnchorPathZ(a, self.anchor_path, self.history_rel);
    }

    pub fn livePathAlloc(self: JournalConfig, a: Allocator) ![:0]u8 {
        return joinAnchorPathZ(a, self.anchor_path, self.live_rel);
    }

    pub fn externalPathAlloc(self: JournalConfig, a: Allocator, ext: []const u8) ![:0]u8 {
        return joinAnchorPathZ(a, self.anchor_path, ext);
    }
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

fn stripAnchorHistoryPrefix(value: []const u8, anchor: []const u8, hist: []const u8) ?[]const u8 {
    const clean_anchor = std.mem.trimEnd(u8, anchor, "/");
    if (clean_anchor.len == 0 or std.mem.eql(u8, clean_anchor, ".")) return null;
    if ((clean_anchor[0] == '/') != (value[0] == '/')) return null;
    if (!std.mem.startsWith(u8, value, clean_anchor)) return null;
    var pos = clean_anchor.len;
    if (!std.mem.eql(u8, clean_anchor, "/")) {
        if (pos >= value.len or value[pos] != '/') return null;
        pos += 1;
    }
    if (value.len <= pos + hist.len) return null;
    if (!std.mem.startsWith(u8, value[pos..], hist)) return null;
    if (value[pos + hist.len] != '/') return null;
    return value[pos + hist.len + 1 ..];
}

/// Normalizes a journal `stage=` or `prior=` value to a clean relative path below the
/// generation's history directory fd.
/// Accepts:
/// - `<history_rel>/<rest>` (project form), or
/// - `<anchor_path>/<history_rel>/<rest>` (runtime form, absolute or relative QUICKPACK_HOME)
/// - `<anchor_realpath>/<history_rel>/<rest>` (runtime form across symlinked HOME ancestors).
/// Rejects empty, paths outside history, trailing `/`, empty segments, `.`, `..`, `\`, or NUL.
pub fn journalPathBelowHistory(cfg: JournalConfig, value: []const u8) ![]const u8 {
    const hist = std.mem.trimEnd(u8, cfg.history_rel, "/");
    if (hist.len == 0 or value.len == 0) return error.InvalidJournal;

    const rest_opt: ?[]const u8 = blk: {
        if (value[0] != '/') {
            if (value.len > hist.len and std.mem.startsWith(u8, value, hist) and value[hist.len] == '/') {
                break :blk value[hist.len + 1 ..];
            }
            if (stripAnchorHistoryPrefix(value, cfg.anchor_path, hist)) |r| break :blk r;
            break :blk null;
        }
        if (stripAnchorHistoryPrefix(value, cfg.anchor_path, hist)) |r| break :blk r;
        if (cfg.anchor_realpath) |rp| {
            if (stripAnchorHistoryPrefix(value, rp, hist)) |r| break :blk r;
        }
        break :blk null;
    };

    const rest = rest_opt orelse return error.InvalidJournal;
    if (rest.len == 0 or rest[0] == '/' or rest[rest.len - 1] == '/') return error.InvalidJournal;
    var it = std.mem.splitScalar(u8, rest, '/');
    while (it.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".") or std.mem.eql(u8, seg, "..")) {
            return error.InvalidJournal;
        }
        for (seg) |ch| {
            if (ch == 0 or ch == '\\') return error.InvalidJournal;
        }
    }
    return rest;
}

pub const DirInodeState = union(enum) {
    present: u64,
    absent,
    unknown,
};

/// Test-only hook to simulate `stat` returning `.unknown` (e.g. EIO/EACCES)
/// after an exchange/move failure.
pub var test_dir_inode_override: ?*const fn ([]const u8) ?DirInodeState = null;

fn dirInodeState(
    a: Allocator,
    anchor_fd: fsopen.Fd,
    rel: []const u8,
    policy: fsopen.Policy,
    hook_path: []const u8,
) DirInodeState {
    if (test_dir_inode_override) |hook| {
        if (hook(hook_path)) |forced| return forced;
    }
    const st_opt = fsopen.statOptional(a, anchor_fd, rel, policy, .directory) catch return .unknown;
    const st = st_opt orelse return .absent;
    return .{ .present = st.ino };
}

const FilePresence = enum { present, absent, unknown };

fn checkFilePresence(a: Allocator, dir_fd: fsopen.Fd, name: []const u8) FilePresence {
    const st_opt = fsopen.statOptional(a, dir_fd, name, .{
        .source = .walk,
        .max_bytes = 0,
    }, .file) catch return .unknown;
    return if (st_opt != null) .present else .absent;
}

fn mapDirOpenErr(err: fsopen.Error) anyerror {
    return switch (err) {
        fsopen.Error.IsSymlink, fsopen.Error.NotDir, fsopen.Error.PathEscape => error.PathEscape,
        else => err,
    };
}

fn reportRecoveryRequired(cfg: JournalConfig, hist_display: []const u8, file: []const u8, reason: []const u8) void {
    const is_runtime = cfg.external_target == null and cfg.manifest_target == null;
    const rebuild_cmd = if (is_runtime) "qpk runtime install <version>" else "qpk install";
    std.debug.print(
        "qpk: recovery required — cannot use '{s}' ({s}).\n" ++
            "  Fix '{s}' (permissions or symlink) and re-run the command so recovery finishes,\n" ++
            "  or move '{s}' aside and run `{s}` to rebuild from your manifest and lockfile.\n",
        .{ file, reason, file, hist_display, rebuild_cmd },
    );
}

fn commitExternal(a: Allocator, io: std.Io, pending_z: [:0]const u8, external_target_path: ?[]const u8) !void {
    if (external_target_path) |ext| {
        const ext_z = try a.dupeSentinel(u8, ext, 0);
        defer a.free(ext_z);
        moveDurable(a, pending_z, ext_z) catch |err| {
            if (err == error.PublishFailed) {
                const is_dir = if (fsopen.statNoFollow(a, fsopen.CWD, ext)) |st|
                    st.kind == .directory
                else |_|
                    false;
                if (is_dir) {
                    std.debug.print("qpk: pending publish cannot complete: {s} is a directory\n", .{ext});
                } else {
                    std.debug.print("qpk: pending publish cannot complete: cannot replace {s}\n", .{ext});
                }
            }
            return err;
        };
    } else {
        try deleteFileDurable(a, io, pending_z);
    }
}

/// Safely discards pending crash-recovery journal files (`pending`, `journal`, `draft`, `journal.tmp`)
/// below `cfg.history_rel` without following symlinks and without restoring any prior snapshot.
/// Validates both `cfg.history_rel` and `cfg.live_rel` safety (matching `openCommon`) BEFORE
/// deleting any journal files so a refused/symlinked live store fails closed without touching the journal.
/// Used by `qpk clean` as an escape hatch when an interrupted publish cannot recover.
pub fn discardPendingJournal(allocator: Allocator, io: std.Io, cfg: JournalConfig) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const history_path = try cfg.historyPathAlloc(a);
    const live_path = try cfg.livePathAlloc(a);

    const history_present = (fsopen.statOptional(a, cfg.anchor_fd, cfg.history_rel, .{
        .source = .project,
        .max_bytes = 0,
    }, .directory) catch |err| {
        if (err == fsopen.Error.OutOfMemory) return error.OutOfMemory;
        std.debug.print("qpk: cannot use '{s}' ({s})\n", .{ history_path, @errorName(err) });
        return mapDirOpenErr(err);
    }) != null;

    _ = fsopen.statOptional(a, cfg.anchor_fd, cfg.live_rel, .{
        .source = .project,
        .max_bytes = 0,
    }, .directory) catch |err| {
        if (err == fsopen.Error.OutOfMemory) return error.OutOfMemory;
        if (history_present and hasPendingRecovery(a, cfg.anchor_fd, cfg.history_rel)) {
            reportRecoveryRequired(cfg, history_path, live_path, @errorName(err));
            return error.RecoveryRequired;
        }
        std.debug.print("qpk: cannot use '{s}' ({s})\n", .{ live_path, @errorName(err) });
        return mapDirOpenErr(err);
    };

    if (!history_present) return;

    var hdir = try fsopen.openDir(a, cfg.anchor_fd, cfg.history_rel, .{
        .source = .project,
        .max_bytes = 0,
    });
    defer hdir.close();

    for ([_][]const u8{ "pending", "journal", "draft", "journal.tmp" }) |name| {
        const st_opt = try fsopen.statOptional(a, hdir.fd, name, .{
            .source = .walk,
            .max_bytes = 0,
        }, .file);
        if (st_opt != null) {
            const p = try joinPathZ(a, history_path, name);
            try deleteFileDurable(a, io, p);
        }
    }
}

/// Converges any interrupted transaction below `cfg.anchor_fd` / `cfg.history_rel`.
/// Verifies the exchanged live generation before committing `pending`; if the
/// exchanged generation is missing, malformed, or fails verification, restores
/// the displaced prior snapshot recorded in `journal`.
/// Any refused or malformed journal artifact returns `error.RecoveryRequired`
/// with a clear diagnostic before deleting or modifying anything.
fn recoverTransaction(
    allocator: Allocator,
    io: std.Io,
    cfg: JournalConfig,
) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const history_path = try cfg.historyPathAlloc(a);
    const live_path = try cfg.livePathAlloc(a);
    const draft = try joinPathZ(a, history_path, "draft");
    const pending = try joinPathZ(a, history_path, "pending");
    const journal_tmp = try joinPathZ(a, history_path, "journal.tmp");
    const journal = try joinPathZ(a, history_path, "journal");
    const external_path: ?[:0]u8 = if (cfg.external_target) |ext| try cfg.externalPathAlloc(a, ext) else null;

    var hdir = fsopen.openDir(a, cfg.anchor_fd, cfg.history_rel, .{
        .source = .project,
        .max_bytes = 0,
    }) catch |err| switch (err) {
        fsopen.Error.NotFound => return,
        else => {
            reportRecoveryRequired(cfg, history_path, history_path, @errorName(err));
            return error.RecoveryRequired;
        },
    };
    defer hdir.close();

    const pending_opt = fsopen.readOptional(a, hdir.fd, "pending", .{
        .source = .walk,
        .max_bytes = 4 * 1024 * 1024,
    }) catch |err| {
        if (err == fsopen.Error.OutOfMemory) return error.OutOfMemory;
        reportRecoveryRequired(cfg, history_path, pending, @errorName(err));
        return error.RecoveryRequired;
    };

    const pending_bytes = pending_opt orelse {
        // `pending` already committed or absent; clean up stale journal artifacts.
        const jstat = fsopen.statOptional(a, hdir.fd, "journal", .{
            .source = .walk,
            .max_bytes = 0,
        }, .file) catch |err| {
            if (err == fsopen.Error.OutOfMemory) return error.OutOfMemory;
            reportRecoveryRequired(cfg, history_path, journal, @errorName(err));
            return error.RecoveryRequired;
        };
        if (jstat != null) {
            try deleteFileDurable(a, io, journal);
        }
        deleteFileDurable(a, io, draft) catch {};
        deleteFileDurable(a, io, journal_tmp) catch {};
        return;
    };

    // Read companion `journal`: missing -> legitimate legacy path; refused or malformed -> RecoveryRequired.
    const jbytes_opt = fsopen.readOptional(a, hdir.fd, "journal", .{
        .source = .walk,
        .max_bytes = 4 * 1024 * 1024,
    }) catch |err| {
        if (err == fsopen.Error.OutOfMemory) return error.OutOfMemory;
        reportRecoveryRequired(cfg, history_path, journal, @errorName(err));
        return error.RecoveryRequired;
    };

    const NormalizedMeta = struct {
        meta: JournalMeta,
        stage_rel: []const u8,
        prior_rel: ?[]const u8,
    };

    const meta_opt: ?NormalizedMeta = if (jbytes_opt) |jbytes| blk_m: {
        const parsed = parseJournalMeta(jbytes) catch |err| {
            reportRecoveryRequired(cfg, history_path, journal, @errorName(err));
            return error.RecoveryRequired;
        };
        const stage_rel = journalPathBelowHistory(cfg, parsed.stage_dir) catch {
            reportRecoveryRequired(cfg, history_path, journal, "InvalidJournal (stage= outside history)");
            return error.RecoveryRequired;
        };
        const prior_rel: ?[]const u8 = if (parsed.prior_payload_path.len > 0)
            journalPathBelowHistory(cfg, parsed.prior_payload_path) catch {
                reportRecoveryRequired(cfg, history_path, journal, "InvalidJournal (prior= outside history)");
                return error.RecoveryRequired;
            }
        else
            null;
        break :blk_m .{
            .meta = parsed,
            .stage_rel = stage_rel,
            .prior_rel = prior_rel,
        };
    } else null;

    // Inspect live directory and read live marker without following symlinks.
    const live_state = dirInodeState(a, cfg.anchor_fd, cfg.live_rel, .{
        .source = .project,
        .max_bytes = 0,
    }, live_path);
    if (live_state == .unknown) {
        reportRecoveryRequired(cfg, history_path, live_path, "live directory unusable");
        return error.RecoveryRequired;
    }
    const live_ino: ?u64 = switch (live_state) {
        .present => |ino| ino,
        .absent => null,
        .unknown => unreachable,
    };

    const live_marker: ?[]u8 = if (live_ino != null) blk_lm: {
        var ldir = fsopen.openDir(a, cfg.anchor_fd, cfg.live_rel, .{
            .source = .project,
            .max_bytes = 0,
        }) catch |err| {
            if (err == fsopen.Error.OutOfMemory) return error.OutOfMemory;
            reportRecoveryRequired(cfg, history_path, live_path, @errorName(err));
            return error.RecoveryRequired;
        };
        defer ldir.close();
        const lm_path = try joinPathZ(a, live_path, cfg.marker_name);
        break :blk_lm fsopen.readOptional(a, ldir.fd, cfg.marker_name, .{
            .source = .walk,
            .max_bytes = 4 * 1024 * 1024,
        }) catch |err| {
            if (err == fsopen.Error.OutOfMemory) return error.OutOfMemory;
            reportRecoveryRequired(cfg, history_path, lm_path, @errorName(err));
            return error.RecoveryRequired;
        };
    } else null;

    if (meta_opt) |nm| {
        const meta = nm.meta;
        const stage_z = try joinPathZ(a, history_path, nm.stage_rel);
        const stage_state = dirInodeState(a, hdir.fd, nm.stage_rel, .{
            .source = .field,
            .max_bytes = 0,
        }, stage_z);
        if (stage_state == .unknown) {
            reportRecoveryRequired(cfg, history_path, stage_z, "stage directory unusable");
            return error.RecoveryRequired;
        }
        const stage_ino: ?u64 = switch (stage_state) {
            .present => |ino| ino,
            .absent => null,
            .unknown => unreachable,
        };
        const commit_target: ?[]const u8 = if (meta.keep_external) null else if (external_path) |ep| ep else null;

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
            cfg.verify_fn(allocator, io, live_path, pending_bytes) catch break :blk_v false;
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
            if (stage_ino == null) {
                reportRecoveryRequired(cfg, history_path, stage_z, "displaced prior snapshot missing");
                return error.RecoveryRequired;
            }
            // H06 strict: if journal names `prior=`, missing or refused prior payload is RecoveryRequired
            // before swapping anything back.
            const prior_bytes: ?[]u8 = if (nm.prior_rel) |prior_rel| blk_p: {
                const prior_path = try joinPathZ(a, history_path, prior_rel);
                const pb_opt = fsopen.readOptional(a, hdir.fd, prior_rel, .{
                    .source = .field,
                    .max_bytes = 4 * 1024 * 1024,
                }) catch |err| {
                    if (err == fsopen.Error.OutOfMemory) return error.OutOfMemory;
                    reportRecoveryRequired(cfg, history_path, prior_path, @errorName(err));
                    return error.RecoveryRequired;
                };
                break :blk_p pb_opt orelse {
                    reportRecoveryRequired(cfg, history_path, prior_path, "prior payload file missing");
                    return error.RecoveryRequired;
                };
            } else null;

            try exchangeDurable(a, stage_z, live_path);
            if (commit_target) |ext_path| {
                if (prior_bytes) |pb| {
                    const ext_rel = cfg.external_target.?;
                    const cur_ext: ?[]u8 = fsopen.readOptional(a, cfg.anchor_fd, ext_rel, .{
                        .source = .project,
                        .max_bytes = 4 * 1024 * 1024,
                    }) catch null;
                    if (cur_ext == null or !std.mem.eql(u8, cur_ext.?, pb)) {
                        const restore_tmp = try joinPathZ(a, history_path, "restore.tmp");
                        const ext_z = try a.dupeSentinel(u8, ext_path, 0);
                        try writeFileDurable(a, io, restore_tmp, pb);
                        try moveDurable(a, restore_tmp, ext_z);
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
        reportRecoveryRequired(cfg, history_path, journal, "neither live nor stage holds journaled inode");
        return error.RecoveryRequired;
    }

    // Legacy `pending` without companion `journal` metadata.
    const live_valid = live_marker != null and std.mem.eql(u8, live_marker.?, pending_bytes) and blk_leg: {
        cfg.verify_fn(allocator, io, live_path, pending_bytes) catch break :blk_leg false;
        break :blk_leg true;
    };
    if (live_valid) {
        try commitExternal(a, io, pending, if (external_path) |ep| ep else null);
    } else {
        try deleteFileDurable(a, io, pending);
    }
}

const OpenedState = struct {
    manifest_read: FileRead = .absent,
    lock_read: FileRead = .absent,
    live_state: LiveState = .absent,

    fn deinit(self: *OpenedState, allocator: Allocator) void {
        self.manifest_read.deinit(allocator);
        self.lock_read.deinit(allocator);
    }
};

fn openCommon(
    allocator: Allocator,
    io: std.Io,
    cfg: JournalConfig,
    allow_refused_live: bool,
) !OpenedState {
    const history_path = try cfg.historyPathAlloc(allocator);
    defer allocator.free(history_path);
    const live_path = try cfg.livePathAlloc(allocator);
    defer allocator.free(live_path);

    // 1. Validate history dir: absent (NotFound) is ok; any refusal fails for both open and openScanView.
    const history_present = (fsopen.statOptional(allocator, cfg.anchor_fd, cfg.history_rel, .{
        .source = .project,
        .max_bytes = 0,
    }, .directory) catch |err| {
        if (err == fsopen.Error.OutOfMemory) return error.OutOfMemory;
        std.debug.print("qpk: cannot use '{s}' ({s})\n", .{ history_path, @errorName(err) });
        return mapDirOpenErr(err);
    }) != null;

    // 2. Check live dir without following symlinks.
    var live_state: LiveState = if (fsopen.statOptional(allocator, cfg.anchor_fd, cfg.live_rel, .{
        .source = .project,
        .max_bytes = 0,
    }, .directory)) |st_opt|
        (if (st_opt != null) .present else .absent)
    else |err| blk_ls: {
        if (err == fsopen.Error.OutOfMemory) return error.OutOfMemory;
        break :blk_ls .{ .refused = err };
    };

    // 3. Run crash recovery if any journal/pending exists.
    //    B1: if recovery is pending and the live dir is refused, return RecoveryRequired BEFORE
    //    `recoverTransaction` runs so nothing in history or through a symlink is touched.
    if (history_present and hasPendingRecovery(allocator, cfg.anchor_fd, cfg.history_rel)) {
        switch (live_state) {
            .refused => |err| {
                reportRecoveryRequired(cfg, history_path, live_path, @errorName(err));
                return error.RecoveryRequired;
            },
            .absent, .present => {},
        }
        try recoverTransaction(allocator, io, cfg);
        live_state = if (fsopen.statOptional(allocator, cfg.anchor_fd, cfg.live_rel, .{
            .source = .project,
            .max_bytes = 0,
        }, .directory)) |st_opt|
            (if (st_opt != null) .present else .absent)
        else |err| blk_ls2: {
            if (err == fsopen.Error.OutOfMemory) return error.OutOfMemory;
            break :blk_ls2 .{ .refused = err };
        };
    }

    // 4. Writer / non-scan commands fail immediately on a refused live dir (T3b).
    if (!allow_refused_live) {
        switch (live_state) {
            .refused => |err| {
                std.debug.print("qpk: cannot use '{s}' ({s})\n", .{ live_path, @errorName(err) });
                return mapDirOpenErr(err);
            },
            .absent, .present => {},
        }
    }

    if (cfg.open_checkpoint) |cp| {
        try checkpoint(cp);
    }

    var state: OpenedState = .{
        .live_state = live_state,
    };
    errdefer state.deinit(allocator);

    // 5. Read lockfile with `.project` (no-follow, same rule as manifest; closes L01).
    if (cfg.external_target) |ext| {
        if (fsopen.readOptional(allocator, cfg.anchor_fd, ext, .{
            .source = .project,
            .max_bytes = 4 * 1024 * 1024,
        })) |bytes_opt| {
            state.lock_read = if (bytes_opt) |b| .{ .present = b } else .absent;
        } else |err| {
            if (err == fsopen.Error.OutOfMemory) return error.OutOfMemory;
            state.lock_read = .{ .refused = err };
        }
    }

    // 6. Read manifest with `.project` (no-follow).
    if (cfg.manifest_target) |mpath| {
        if (fsopen.readOptional(allocator, cfg.anchor_fd, mpath, .{
            .source = .project,
            .max_bytes = 4 * 1024 * 1024,
        })) |bytes_opt| {
            state.manifest_read = if (bytes_opt) |b| .{ .present = b } else .absent;
        } else |err| {
            if (err == fsopen.Error.OutOfMemory) return error.OutOfMemory;
            state.manifest_read = .{ .refused = err };
        }
    }

    return state;
}

/// Read-only view of a project generation used exclusively by `qpk scan`.
/// `openScanView` runs the same crash recovery as `Generation.open`, then returns a
/// `ScanView` that has zero write methods and allows `qpk scan` to observe a refused
/// live store as HIGH findings (#692) while still preserving manifest/lock/history errors.
pub const ScanView = struct {
    allocator: Allocator,
    cfg: JournalConfig,
    manifest_read: FileRead = .absent,
    lock_read: FileRead = .absent,
    live_state: LiveState = .absent,

    pub fn deinit(self: *ScanView) void {
        self.manifest_read.deinit(self.allocator);
        self.lock_read.deinit(self.allocator);
    }

    pub fn manifest(self: *const ScanView) fsopen.Error!?[]const u8 {
        return self.manifest_read.slice();
    }

    pub fn lock(self: *const ScanView) fsopen.Error!?[]const u8 {
        return self.lock_read.slice();
    }

    /// Returns `true` when the live store directory exists, `false` when absent (`NotFound`),
    /// or the exact `fsopen.Error` when refused (symlink, wrong kind, unreadable).
    pub fn live(self: *const ScanView) fsopen.Error!bool {
        return switch (self.live_state) {
            .absent => false,
            .present => true,
            .refused => |err| err,
        };
    }
};

/// Single owner of a project or runtime generation lifecycle:
/// - `open` runs crash recovery before reading lock and manifest bytes.
/// - `openScanView` runs crash recovery and returns a read-only `ScanView`.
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

    allocator: Allocator,
    io: std.Io,
    cfg: JournalConfig,
    manifest_read: FileRead = .absent,
    lock_read: FileRead = .absent,
    publish_state: enum { idle, committed, failed } = .idle,

    /// Runs crash recovery if a journal or `pending` file exists, then reads
    /// lock and manifest bytes. Refuses symlinked, non-directory, or unreadable
    /// `live_rel` and `history_rel`.
    pub fn open(allocator: Allocator, io: std.Io, cfg: JournalConfig) !Generation {
        const opened = try openCommon(allocator, io, cfg, false);
        return .{
            .allocator = allocator,
            .io = io,
            .cfg = cfg,
            .manifest_read = opened.manifest_read,
            .lock_read = opened.lock_read,
        };
    }

    /// Runs crash recovery if pending, refuses a bad `history_rel`, and returns a
    /// read-only `ScanView` that preserves a refused `live_rel` for `qpk scan` (#692).
    pub fn openScanView(allocator: Allocator, io: std.Io, cfg: JournalConfig) !ScanView {
        const opened = try openCommon(allocator, io, cfg, true);
        return .{
            .allocator = allocator,
            .cfg = cfg,
            .manifest_read = opened.manifest_read,
            .lock_read = opened.lock_read,
            .live_state = opened.live_state,
        };
    }

    pub fn deinit(self: *Generation) void {
        self.lock_read.deinit(self.allocator);
        self.manifest_read.deinit(self.allocator);
    }

    pub fn lock(self: *const Generation) fsopen.Error!?[]const u8 {
        return self.lock_read.slice();
    }

    pub fn manifest(self: *const Generation) fsopen.Error!?[]const u8 {
        return self.manifest_read.slice();
    }

    /// Publishes `stage_dir` into `cfg.live_rel` and updates `cfg.external_target`
    /// according to `lock_change`. Never returns a bare error: the returned `Outcome`
    /// is derived from the files on disk so callers decide slot retention with
    /// one rule (`outcome != .not_started`).
    pub fn publish(self: *Generation, stage_dir: [:0]const u8, lock_change: LockChange) PublishResult {
        return self.publishWithHooks(stage_dir, lock_change, .{});
    }

    pub fn publishWithHooks(
        self: *Generation,
        stage_dir: [:0]const u8,
        lock_change: LockChange,
        hooks: PublishHooks,
    ) PublishResult {
        const res = self.publishImpl(stage_dir, lock_change, hooks);
        self.publish_state = if (res.outcome == .committed and res.err == null) .committed else .failed;
        return res;
    }

    fn publishImpl(
        self: *Generation,
        stage_dir: [:0]const u8,
        lock_change: LockChange,
        hooks: PublishHooks,
    ) PublishResult {
        const payload: ?[]const u8 = switch (lock_change) {
            .replace => |r| r.bytes,
            .keep => |p| p,
        };
        const prior_payload_path: ?[]const u8 = switch (lock_change) {
            .replace => |r| r.prior_payload_path,
            .keep => null,
        };
        const keep_external = switch (lock_change) {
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

        const history_path = cfg.historyPathAlloc(a) catch |err|
            return .{ .outcome = .not_started, .err = err };
        const live_z = cfg.livePathAlloc(a) catch |err|
            return .{ .outcome = .not_started, .err = err };
        const external_path: ?[:0]u8 = if (cfg.external_target) |ext|
            cfg.externalPathAlloc(a, ext) catch |err|
                return .{ .outcome = .not_started, .err = err }
        else
            null;

        const stage_rel = journalPathBelowHistory(cfg, stage_dir) catch |err|
            return .{ .outcome = .not_started, .err = err };
        var hdir = fsopen.openDir(a, cfg.anchor_fd, cfg.history_rel, .{
            .source = .project,
            .max_bytes = 0,
        }) catch |err| return .{ .outcome = .not_started, .err = mapDirOpenErr(err) };
        defer hdir.close();

        const stage_inode: u64 = switch (dirInodeState(a, hdir.fd, stage_rel, .{
            .source = .field,
            .max_bytes = 0,
        }, stage_dir)) {
            .present => |ino| ino,
            .absent, .unknown => return .{ .outcome = .not_started, .err = error.StagingFailed },
        };

        const live_exists: bool = if (fsopen.statOptional(a, cfg.anchor_fd, cfg.live_rel, .{
            .source = .project,
            .max_bytes = 0,
        }, .directory)) |st_opt|
            st_opt != null
        else |err|
            return .{ .outcome = .not_started, .err = mapDirOpenErr(err) };

        // Payload-less publish (legacy runtime rollback without `.qpk-runtime`).
        if (payload == null) {
            if (live_exists) {
                exchangeDurable(a, stage_dir, live_z) catch |err| {
                    return switch (dirInodeState(a, cfg.anchor_fd, cfg.live_rel, .{
                        .source = .project,
                        .max_bytes = 0,
                    }, live_z)) {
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
                    return switch (dirInodeState(a, cfg.anchor_fd, cfg.live_rel, .{
                        .source = .project,
                        .max_bytes = 0,
                    }, live_z)) {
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

        const draft = joinPathZ(a, history_path, "draft") catch |err|
            return .{ .outcome = .not_started, .err = err };
        const pending = joinPathZ(a, history_path, "pending") catch |err|
            return .{ .outcome = .not_started, .err = err };
        const journal_tmp = joinPathZ(a, history_path, "journal.tmp") catch |err|
            return .{ .outcome = .not_started, .err = err };
        const journal = joinPathZ(a, history_path, "journal") catch |err|
            return .{ .outcome = .not_started, .err = err };

        deleteFileDurable(a, io, draft) catch |err| if (err != error.FileNotFound)
            return .{ .outcome = .not_started, .err = err };
        defer deleteFileDurable(a, io, draft) catch {};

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
            if (checkFilePresence(a, hdir.fd, "pending") == .absent) {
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
                switch (dirInodeState(a, cfg.anchor_fd, cfg.live_rel, .{
                    .source = .project,
                    .max_bytes = 0,
                }, live_z)) {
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
                switch (dirInodeState(a, cfg.anchor_fd, cfg.live_rel, .{
                    .source = .project,
                    .max_bytes = 0,
                }, live_z)) {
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

        const commit_target: ?[]const u8 = if (keep_external) null else if (external_path) |ep| ep else null;
        const commit_res: anyerror!void = blk: {
            if (hooks.on_enospc_publish) |f| f() catch |err| break :blk err;
            commitExternal(a, io, pending, commit_target) catch |err| break :blk err;
            break :blk {};
        };
        commit_res catch |err| {
            // P03: decide from files whether the commit happened. If `pending` no
            // longer exists, the rename/unlink succeeded before the trailing fsync
            // error — do not swap back under a committed lock.
            switch (checkFilePresence(a, hdir.fd, "pending")) {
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
        try fsopen.replaceFile(self.allocator, self.cfg.anchor_fd, mpath, bytes, .{
            .source = .project,
            .max_bytes = 4 * 1024 * 1024,
        });
    }
};
