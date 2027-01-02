//! Per-project advisory kernel locking, generation owner, durability barriers,
//! and unified journaled atomic publication and crash recovery on Darwin/Linux.
//!
//! Writers acquire an exclusive kernel `flock(LOCK_EX)` on `<history_rel>/.lock`
//! before running crash recovery and hold it until the command ends.
//! Readers acquire a shared `flock(LOCK_SH)` on `<history_rel>/.lock` (when present,
//! `O_RDONLY`, ROFS-safe), NEVER run recovery, and fail closed with `RecoveryRequired`
//! if an interrupted `pending`/`journal` exists.
const std = @import("std");
const builtin = @import("builtin");
const fsopen = @import("fsopen");
const process_scope = @import("process_scope.zig");
const home_env_mod = @import("home_env.zig");
const project_lock = @import("project_lock.zig");
const store = @import("store.zig");

const Allocator = std.mem.Allocator;

/// What can stop a change of the store. In `qpk` it is not `anyerror`, so that `command_error.zig` sees
/// every name. The hooks of the tests return errors of their own.
pub const StoreError = if (builtin.is_test) anyerror else fsopen.Error || store.OpenError || error{
    InvalidHome,
    InvalidJournal,
    InvalidPath,
    InvalidSlot,
    LockTooLarge,
    PublishFailed,
    PublishNotCommitted,
    QpkHomeInProject,
    RecoveryRequired,
    StagingFailed,
    SwapFailed,
    // `deleteFileDurable`.
    BadPathName,
    Canceled,
    FileBusy,
    FileNotFound,
    FileSystem,
    IsDir,
    NameTooLong,
    NetworkNotFound,
    PermissionDenied,
    ReadOnlyFileSystem,
    SymLinkLoop,
    SystemResources,
    Unexpected,
    // The failpoints of `fault_cli.zig`.
    NoSpaceLeft,
    SyncFailed,
};

pub const SyncKind = enum { file, dir };
pub const SyncMethod = enum { fullfsync, fsync };

/// Optional test observer invoked after each completed durability barrier.
pub var sync_observer: ?*const fn (SyncKind, SyncMethod, []const u8) void = null;

/// Optional test-only hooks invoked between a rename/unlink and its trailing fsync
/// so unit tests can exercise post-rename durability failures (P02, P03, P04, P05).
pub var test_post_exchange_hook: ?*const fn (from: []const u8, to: []const u8) StoreError!void = null;
pub var test_post_move_hook: ?*const fn (from: []const u8, to: []const u8) StoreError!void = null;
pub var test_post_delete_hook: ?*const fn (path: []const u8) StoreError!void = null;

/// Makes the next look at a store fail, before it reads anything.
var test_look_error: ?StoreError = null;

pub fn checkpoint(point: []const u8) !void {
    const root = @import("root");
    if (@hasDecl(root, "inject")) try root.inject(point);
}

// The name of a folder in `.qpk-history` says who owns it:
// - `.tmp-XXXXXX`: unfinished. Every install and every lookup starts here (`Generation.makeTemp`).
// - `.trash-XXXXXX`: being removed (`trashSlot`).
// - `qpk-XXXXXX`: a finished generation (`Generation.finishTemp`). Only `history.zig` removes it.
// - `kept-XXXXXX`: a store has this name until `StorePlace.remove` has looked at it a second time, because
//   it can be a qpk home. A home that cannot go back keeps it.
// The next command that takes the exclusive project lock removes the first two, and a `kept-` folder
// without a home (`sweepTrash`).
const TMP_PREFIX = ".tmp-";
const TRASH_PREFIX = ".trash-";
const SLOT_PREFIX = "qpk-";
const KEPT_PREFIX = "kept-";

/// The files of `.qpk-history` that a publish or a recovery writes, in the order in which
/// `qpk clean` removes them: without `pending` there is nothing left to recover.
const JOURNAL_FILES = [_][:0]const u8{ "pending", "journal", "draft", "journal.tmp", RESTORE_FILE };
/// The earlier `quickpack.lock` while a recovery puts it back.
const RESTORE_FILE = "restore.tmp";

/// A temporary folder outside `.qpk-history`; there, use `Generation.makeTemp`.
pub fn temporary(a: Allocator, parent: []const u8) ![:0]u8 {
    return makeTempDir(a, parent, "qpk-");
}

fn makeTempDir(a: Allocator, parent: []const u8, prefix: []const u8) ![:0]u8 {
    return fsopen.makeTempDir(a, parent, prefix) catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        fsopen.Error.NoSpace => return error.NoSpace,
        else => return error.StagingFailed,
    };
}

/// The name that the unfinished folder `tmp` gets when it is finished: `qpk-` with the same six
/// characters. The new store names its slot in `.qpk-previous` before that.
pub fn finishedName(a: Allocator, tmp: []const u8) ![]u8 {
    const base = std.fs.path.basename(tmp);
    if (!std.mem.startsWith(u8, base, TMP_PREFIX)) return error.InvalidSlot;
    return std.fmt.allocPrint(a, SLOT_PREFIX ++ "{s}", .{base[TMP_PREFIX.len..]});
}

/// Whether `sweepTrash` removes the entry `name` of `.qpk-history`.
pub fn isLeftover(name: []const u8) bool {
    return std.mem.startsWith(u8, name, TMP_PREFIX) or
        std.mem.startsWith(u8, name, TRASH_PREFIX) or
        std.mem.eql(u8, name, RESTORE_FILE) or fsopen.isStaleTempOf(name, RESTORE_FILE);
}

pub fn parentDir(path: []const u8) []const u8 {
    const trimmed = std.mem.trimEnd(u8, path, "/");
    if (trimmed.len == 0) return if (path.len > 0 and path[0] == '/') "/" else ".";
    if (std.mem.lastIndexOfScalar(u8, trimmed, '/')) |idx| {
        return if (idx == 0) "/" else trimmed[0..idx];
    }
    return ".";
}

fn mapSyncMethod(m: fsopen.SyncMethod) SyncMethod {
    return switch (m) {
        .fullfsync => .fullfsync,
        .fsync => .fsync,
    };
}

pub fn syncFile(path: [:0]const u8) !void {
    const method = mapSyncMethod(try fsopen.syncFileZ(path));
    if (sync_observer) |obs| obs(.file, method, path);
}

pub fn syncDir(dir: [:0]const u8) !void {
    const method = mapSyncMethod(try fsopen.syncDirZ(dir));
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

const MoveError = error{ NoSpace, PublishFailed, SwapFailed };

/// `failed`, but a full disk keeps its name: its message says how to free space.
fn moveErr(err: fsopen.Error, failed: MoveError) MoveError {
    return if (err == fsopen.Error.NoSpace) error.NoSpace else failed;
}

test "a full disk keeps its name when a store moves or a folder is made" {
    try std.testing.expectEqual(error.NoSpace, moveErr(fsopen.Error.NoSpace, error.SwapFailed));
    try std.testing.expectEqual(error.SwapFailed, moveErr(fsopen.Error.Io, error.SwapFailed));
    try std.testing.expectEqual(error.NoSpace, mapDirOpenErr(fsopen.Error.NoSpace));
}

/// Moves a file of the journal, or a lock file. Refuses a folder: only `StorePlace` moves a store.
fn moveFileDurable(a: Allocator, from: [:0]const u8, to: [:0]const u8) !void {
    if (try fsopen.statOptional(a, fsopen.CWD, from, .{ .source = .typed, .max_bytes = 0 }, .file) == null) return error.PublishFailed;
    fsopen.renameAtZ(fsopen.CWD, from, fsopen.CWD, to) catch |err| return moveErr(err, error.PublishFailed);
    if (test_post_move_hook) |f| try f(from, to);
    if (std.mem.endsWith(u8, from, "/pending")) try checkpoint("fail:after-commit");
    try syncParents(a, from, to);
}

fn syncParents(a: Allocator, from: []const u8, to: []const u8) !void {
    try syncParent(a, to);
    if (!std.mem.eql(u8, parentDir(from), parentDir(to))) try syncParent(a, from);
}

fn deleteFileDurable(a: Allocator, io: std.Io, path: []const u8) !void {
    try std.Io.Dir.cwd().deleteFile(io, path);
    if (test_post_delete_hook) |f| try f(path);
    if (std.mem.endsWith(u8, path, "/pending")) try checkpoint("fail:after-commit");
    try syncParent(a, path);
}

fn syncOpenDir(fd: fsopen.Fd, display_path: []const u8) !void {
    const method = mapSyncMethod(try fsopen.syncFd(fd));
    if (sync_observer) |obs| obs(.dir, method, display_path);
}

/// Refuses an existing destination entry that is not a symlink (and not missing).
/// Used by `replaceSymlinkDurable` and `runtime.preflightUseDestinations`.
pub fn checkSymlinkSlot(allocator: Allocator, dir_fd: fsopen.Fd, name: []const u8) !void {
    const st_opt = try fsopen.statAnyOptional(allocator, dir_fd, name, .{
        .source = .walk,
        .max_bytes = 0,
    });
    if (st_opt) |st| {
        if (st.kind != .symlink) return error.DestinationNotSymlink;
    }
}

fn symlinkOutcomeFromFs(
    a: Allocator,
    dst_dir_fd: fsopen.Fd,
    dst_name: []const u8,
    target: []const u8,
    post_err: ?StoreError,
) Generation.PublishResult {
    const actual = fsopen.readLinkAt(a, dst_dir_fd, dst_name) catch |err| {
        return .{ .outcome = .not_started, .err = post_err orelse err };
    };
    if (std.mem.eql(u8, actual, target)) {
        return .{ .outcome = .committed, .err = post_err };
    }
    return .{ .outcome = .not_started, .err = post_err orelse error.PublishFailed };
}

/// Private primitive shared by `Generation.setPin` and `setCurrent`:
/// 1. Refuses, before any change, a destination that is not a symlink and not missing.
/// 2. Stages the temp link in `stage_dir_fd` under `<stage_prefix>XXXXXX`.
/// 3. Renames the temp link onto `dst_name` in `dst_dir_fd` and fsyncs both parent directories.
/// 4. Reads the outcome back from the filesystem (`readlink` compared with `target`);
///    a failed fsync after the rename returns `.committed` together with the error.
fn replaceSymlinkDurable(
    allocator: Allocator,
    stage_dir_fd: fsopen.Fd,
    stage_dir_display: []const u8,
    stage_prefix: []const u8,
    dst_dir_fd: fsopen.Fd,
    dst_dir_display: []const u8,
    dst_name: [:0]const u8,
    target: []const u8,
    same_dir: bool,
    stage_checkpoint: ?[]const u8,
) Generation.PublishResult {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // 1. Refuse a destination that is not a symlink and not missing before any change.
    checkSymlinkSlot(a, dst_dir_fd, dst_name) catch |err| {
        return .{ .outcome = .not_started, .err = err };
    };

    // 2. Stage temp symlink.
    const tmp_name = fsopen.createUniqueSymlinkAt(a, stage_dir_fd, stage_prefix, target) catch |err| {
        return .{ .outcome = .not_started, .err = err };
    };
    var renamed = false;
    defer if (!renamed) {
        _ = fsopen.unlinkOptionalAtZ(stage_dir_fd, tmp_name, false) catch {};
    };

    if (stage_checkpoint) |cp| {
        checkpoint(cp) catch |err| return .{ .outcome = .not_started, .err = err };
    }

    // 3. Rename temp link onto destination and fsync both parent directories.
    fsopen.renameAtZ(stage_dir_fd, tmp_name, dst_dir_fd, dst_name) catch |err| {
        return .{ .outcome = .not_started, .err = err };
    };
    renamed = true;

    const from_display = joinPathZ(a, stage_dir_display, tmp_name) catch |err|
        return symlinkOutcomeFromFs(a, dst_dir_fd, dst_name, target, err);
    const to_display = joinPathZ(a, dst_dir_display, dst_name) catch |err|
        return symlinkOutcomeFromFs(a, dst_dir_fd, dst_name, target, err);

    const durability_err: ?StoreError = blk_sync: {
        if (test_post_move_hook) |f| {
            f(from_display, to_display) catch |err| break :blk_sync err;
        }
        syncOpenDir(dst_dir_fd, dst_dir_display) catch |err| break :blk_sync err;
        if (!same_dir) {
            syncOpenDir(stage_dir_fd, stage_dir_display) catch |err| break :blk_sync err;
        }
        break :blk_sync null;
    };

    // 4. Read outcome back from the filesystem (`readlink` compared with `target`).
    return symlinkOutcomeFromFs(a, dst_dir_fd, dst_name, target, durability_err);
}

/// Single owner of `<home>/current`.
/// Stages `<home>/.qpk-tmp-XXXXXX` in `<home>` (same directory -> no EXDEV), renames
/// onto `current`, fsyncs `<home>`, and removes its own temp link on every return path.
pub fn setCurrent(allocator: Allocator, home: []const u8, target: []const u8) Generation.PublishResult {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var home_dir = fsopen.openDir(a, fsopen.CWD, home, .{
        .source = .typed,
        .max_bytes = 0,
    }) catch |err| return .{ .outcome = .not_started, .err = err };
    defer home_dir.close();

    checkSymlinkSlot(a, home_dir.fd, "current") catch |err| {
        return .{ .outcome = .not_started, .err = err };
    };
    checkpoint("enospc:before-current") catch |err| {
        return .{ .outcome = .not_started, .err = err };
    };

    return replaceSymlinkDurable(
        a,
        home_dir.fd,
        home,
        ".qpk-tmp-",
        home_dir.fd,
        home,
        "current",
        target,
        true,
        null,
    );
}

/// What `intoTrash` removes: a store folder, or a history slot, which holds a store and its own files.
const TrashKind = enum { store, slot };

/// Removes everything in the store folder `name`, its lock file first: without it the store counts as
/// not installed, or its slot as unfinished, also if qpk is killed right after.
fn emptyStore(a: Allocator, parent_fd: fsopen.Fd, name: []const u8) !void {
    var dir = try fsopen.openDirModeTolerantAt(a, parent_fd, name, true);
    defer dir.close();
    try fsopen.chmodFd(dir.fd, 0o700);
    _ = try fsopen.unlinkOptionalAtZ(dir.fd, store.LOCK_NAME, false);
    _ = try fsopen.syncFd(dir.fd);
    try checkpoint("crash:delete-lock");
    try fsopen.removeTreeContentsAt(a, dir.fd);
    try checkpoint("crash:delete-contents");
}

/// Deletes a tree where it stands, for a volume where even a rename finds no space. The caller holds
/// the exclusive project lock. After a kill at any step, the next `qpk gc` or `qpk clean` finishes:
/// a slot is then unfinished (`store/` without a lock file) or empty.
fn deleteInPlace(a: Allocator, parent_fd: fsopen.Fd, name: []const u8, what: TrashKind) !void {
    if (what == .store) {
        // There is no second look here, because nothing moves. So look right before the first deletion.
        try refuseHomeContents(a, parent_fd, name, name);
        try emptyStore(a, parent_fd, name);
    } else {
        var slot = try fsopen.openDirModeTolerantAt(a, parent_fd, name, true);
        defer slot.close();
        const store_st = try fsopen.statAnyOptional(a, slot.fd, "store", .{ .source = .walk, .max_bytes = 0 });
        if (store_st) |st| if (st.kind == .directory) try emptyStore(a, slot.fd, "store");

        var own_files: std.ArrayListUnmanaged([]const u8) = .empty;
        {
            var it = try fsopen.iterate(a, slot.fd);
            defer it.deinit();
            while (try it.next()) |ent| {
                if (!std.mem.eql(u8, ent.name, "store")) try own_files.append(a, try a.dupe(u8, ent.name));
            }
        }
        for (own_files.items) |file| _ = try fsopen.removeTreeAt(a, slot.fd, file);
        try checkpoint("crash:delete-files");
        _ = try fsopen.removeTreeAt(a, slot.fd, "store");
        try checkpoint("crash:delete-store");
    }
    _ = try fsopen.removeTreeAt(a, parent_fd, name);
}

fn moveIntoHistory(a: Allocator, src_dir_fd: fsopen.Fd, name: [:0]const u8, history_fd: fsopen.Fd, prefix: []const u8) ![:0]u8 {
    checkpoint("enospc:trash-move") catch return fsopen.Error.NoSpace;
    return fsopen.moveAsideAt(a, src_dir_fd, name, history_fd, prefix);
}

/// Refuses the folder `rel` of a project if it holds a folder that only a qpk home has.
fn refuseHomeContents(a: Allocator, dir_fd: fsopen.Fd, rel: []const u8, shown: []const u8) !void {
    if (builtin.is_test) if (test_look_error) |err| {
        test_look_error = null;
        return err;
    };
    const name = try homeNameIn(a, dir_fd, rel) orelse return;
    std.debug.print(
        "qpk: '{s}' holds '{s}', which only the folder of qpk itself has, so qpk does not replace or remove it; go to your project's folder, or move '{s}' out of '{s}' if you put it there\n",
        .{ shown, name, name, shown },
    );
    return error.QpkHomeInProject;
}

/// The first name in the folder `rel` that only a qpk home has.
fn homeNameIn(a: Allocator, dir_fd: fsopen.Fd, rel: []const u8) !?[]const u8 {
    var dir = try fsopen.openDir(a, dir_fd, rel, .{ .source = .project, .max_bytes = 0 });
    defer dir.close();
    for (store.HOME_NAMES) |name| {
        if (try fsopen.existsNoFollowAt(a, dir.fd, name)) return name;
    }
    return null;
}

/// Whether the entry `name` of `.qpk-history` is a store that a killed `StorePlace.remove` left, without a
/// qpk home in it.
pub fn isForgottenStore(a: Allocator, history_fd: fsopen.Fd, name: []const u8) !bool {
    return std.mem.startsWith(u8, name, KEPT_PREFIX) and try homeNameIn(a, history_fd, name) == null;
}

/// Decides whether the store of a project may be replaced or removed: a folder that is a qpk home, or
/// holds the home of this command, stays (#2036). The caller holds the exclusive project lock.
fn refuseHomeFolder(a: Allocator, cfg: JournalConfig, shown: []const u8) !void {
    try refuseHomeContents(a, cfg.anchor_fd, cfg.live_rel, shown);
    const st = try fsopen.statNoFollow(a, cfg.anchor_fd, cfg.live_rel);
    if (!try home_env_mod.homeIsIn(a, cfg.home_env, .{ .existing = st })) return;
    std.debug.print("qpk: '{s}' is the folder of qpk itself, or holds it, so qpk does not replace or remove it; go to your project's folder\n", .{shown});
    return error.QpkHomeInProject;
}

/// The second look at a store that was just moved to `kept` in the history: another qpk may have made its
/// home there after the first look. Such a folder goes back. If it cannot, it stays where nothing deletes it.
fn putBackIfHome(a: Allocator, dir_fd: fsopen.Fd, name: [:0]const u8, history_fd: fsopen.Fd, kept: [:0]const u8) !void {
    refuseHomeContents(a, history_fd, kept, name) catch |refusal| {
        const why: []const u8 = if (fsopen.renameExclusiveAtZ(history_fd, kept, dir_fd, name)) |outcome| switch (outcome) {
            .renamed => return refusal,
            .already_exists => "a new folder has that name",
        } else |err| @errorName(err);
        std.debug.print("qpk: the folder cannot go back to '{s}' ({s}), so it is now '{s}' in the history folder of this project; nothing in it was deleted\n", .{ name, why, kept });
        return refusal;
    };
}

/// Swaps two store folders on disk without a flush of what is in them. Only `StorePlace.goBack` calls it.
fn swapStoreFolders(a: Allocator, stage: [:0]const u8, live: [:0]const u8) !void {
    fsopen.exchangeZ(stage, live) catch |err| return moveErr(err, error.SwapFailed);
    try afterSwap(a, stage, live);
}

fn afterSwap(a: Allocator, stage: [:0]const u8, live: [:0]const u8) !void {
    if (test_post_exchange_hook) |f| try f(stage, live);
    try checkpoint("fail:after-exchange");
    try syncParents(a, stage, live);
}

/// Moves a store folder on disk without a flush of what is in it: only for `StorePlace.goBack`, and for a
/// store that leaves its place.
fn moveStoreFolder(a: Allocator, from: [:0]const u8, to: [:0]const u8) !void {
    fsopen.renameAtZ(fsopen.CWD, from, fsopen.CWD, to) catch |err| return moveErr(err, error.PublishFailed);
    try afterMove(a, from, to);
}

fn afterMove(a: Allocator, from: [:0]const u8, to: [:0]const u8) !void {
    if (test_post_move_hook) |f| try f(from, to);
    try syncParents(a, from, to);
}

/// The place of a project's store, and the folder `stage` in the history that a publish or a recovery trades it
/// for. The one owner of every way in which a store leaves its place (#2036): it looks before the move, moves, and
/// looks again, because another qpk may have made its home there in between. Such a store goes back.
/// The caller holds the exclusive project lock.
const StorePlace = struct {
    a: Allocator,
    cfg: JournalConfig,
    history_fd: fsopen.Fd,
    /// `stage` below `history_fd`.
    stage_rel: []const u8,
    stage: [:0]const u8,
    live: [:0]const u8,

    const Trade = enum {
        /// The store and `stage` change places.
        swap,
        /// `stage` becomes the store of a project that has none. No store leaves its place.
        put,
        /// The store becomes `stage`, and the project has none.
        take,
    };

    const Result = union(enum) {
        done,
        /// Done, but a sync failed, so a power cut can undo it.
        not_durable: StoreError,
        /// Both folders are where they were before.
        not_done: StoreError,
        /// It is not known where the folders are, so the journal has to stay.
        unknown: StoreError,
    };

    fn trade(self: StorePlace, how: Trade) Result {
        if (how != .put) refuseHomeFolder(self.a, self.cfg, self.live) catch |refusal| return .{ .not_done = refusal };
        const before = self.storeNow();
        const wanted: DirInodeState = if (how == .take) .absent else self.stageNow();
        var after_move: ?StoreError = null;
        (if (how == .take)
            moveStoreFolder(self.a, self.live, self.stage)
        else
            self.putStage(how)) catch |err| {
            const now = self.storeNow();
            if (now == .unknown) return .{ .unknown = err };
            if (std.meta.eql(now, before)) return .{ .not_done = err };
            // Neither the old store nor the new one: somebody else changed the project.
            if (!std.meta.eql(now, wanted)) return .{ .unknown = err };
            after_move = err;
        };
        if (how != .put) self.look() catch |err| switch (err) {
            error.QpkHomeInProject => return .{ .not_done = err },
            error.RecoveryRequired => return .{ .unknown = err },
            else => {
                // Nobody knows if a home is in there, and there may be no journal, so undo the trade now.
                self.goBack() catch return .{ .unknown = err };
                return .{ .not_done = err };
            },
        };
        return if (after_move) |err| .{ .not_durable = err } else .done;
    }

    /// Makes `stage` the store (`.swap` or `.put`), after everything in it is on the disk.
    fn putStage(self: StorePlace, how: Trade) !void {
        self.flushAndMoveStage(if (how == .swap) .exchange else .put) catch |err| {
            std.debug.print("qpk: cannot write all files of '{s}' to the disk and move it to '{s}' ({s})\n", .{ self.stage, self.live, @errorName(err) });
            return moveErr(err, if (how == .swap) error.SwapFailed else error.PublishFailed);
        };
        return if (how == .swap) afterSwap(self.a, self.stage, self.live) else afterMove(self.a, self.stage, self.live);
    }

    fn flushAndMoveStage(self: StorePlace, how: fsopen.TreeMove) fsopen.Error!void {
        var from = try fsopen.openDir(self.a, self.history_fd, parentDir(self.stage_rel), .{ .source = .field, .max_bytes = 0 });
        defer from.close();
        var to = try fsopen.openDir(self.a, self.cfg.anchor_fd, parentDir(self.cfg.live_rel), .{ .source = .project, .max_bytes = 0 });
        defer to.close();
        const name = try self.a.dupeSentinel(u8, std.fs.path.basename(self.stage_rel), 0);
        defer self.a.free(name);
        const live_name = try self.a.dupeSentinel(u8, std.fs.path.basename(self.cfg.live_rel), 0);
        defer self.a.free(live_name);
        _ = try fsopen.flushAndMoveTreeAt(self.a, from.fd, name, to.fd, live_name, how);
    }

    /// The second look at a store that is now `stage`. Recovery calls it too: qpk may have been stopped after a
    /// trade and before its look. A home goes back into its place. `RecoveryRequired`: it could not go back.
    /// With every other error nothing moved, and the caller decides.
    fn look(self: StorePlace) !void {
        if (self.stageNow() == .absent) return;
        refuseHomeContents(self.a, self.history_fd, self.stage_rel, self.live) catch |err| {
            if (err == error.QpkHomeInProject) {
                self.goBack() catch return error.RecoveryRequired;
            } else printCannotLook(self.stage_rel, err);
            return err;
        };
    }

    /// Puts `stage` back into the place of the store, where it was a moment ago. It flushes nothing: the folder
    /// can be a qpk home in which another qpk writes, and a walk that fails would leave the home in the history.
    /// Only `trade` and `look` call it.
    fn goBack(self: StorePlace) !void {
        switch (self.storeNow()) {
            .present => try swapStoreFolders(self.a, self.stage, self.live),
            .absent => try moveStoreFolder(self.a, self.stage, self.live),
            .unknown => return error.RecoveryRequired,
        }
    }

    /// Removes the store. It goes aside first, and becomes trash only after the second look, so a kill at any
    /// step never leaves a home as trash.
    fn remove(a: Allocator, cfg: JournalConfig, history_fd: fsopen.Fd, shown: []const u8) !void {
        try refuseHomeFolder(a, cfg, shown);
        const live_z = try a.dupeSentinel(u8, cfg.live_rel, 0);
        if (moveIntoHistory(a, cfg.anchor_fd, live_z, history_fd, KEPT_PREFIX)) |kept| {
            try putBackIfHome(a, cfg.anchor_fd, live_z, history_fd, kept);
            try checkpoint("crash:clean-kept");
            try intoTrash(a, history_fd, kept, history_fd, .store);
        } else |err| switch (err) {
            error.NoSpace => try deleteInPlace(a, cfg.anchor_fd, cfg.live_rel, .store),
            else => return err,
        }
        _ = if (cfg.anchor_fd == fsopen.CWD) try fsopen.syncDirZ(".") else try fsopen.syncFd(cfg.anchor_fd);
    }

    fn stageNow(self: StorePlace) DirInodeState {
        return dirInodeState(self.a, self.history_fd, self.stage_rel, .{ .source = .field, .max_bytes = 0 }, self.stage);
    }

    fn storeNow(self: StorePlace) DirInodeState {
        return dirInodeState(self.a, self.cfg.anchor_fd, self.cfg.live_rel, .{ .source = .project, .max_bytes = 0 }, self.live);
    }
};

/// Removes the history slot `src_name` (one name below `src_dir_fd`). A project's store is no slot: only
/// `StorePlace.remove` removes it, because it looks for a qpk home first.
pub fn trashSlot(allocator: Allocator, src_dir_fd: fsopen.Fd, src_name: []const u8, history_fd: fsopen.Fd) !void {
    return intoTrash(allocator, src_dir_fd, src_name, history_fd, .slot);
}

/// Moves the directory `src_name` (one name below `src_dir_fd`) into `history_fd` under a free
/// `.trash-XXXXXX` name and fsyncs both parents. It creates nothing, and if the volume is so full
/// that the rename fails too, it deletes the directory where it is.
/// The caller of `.store` has looked for a qpk home in it.
fn intoTrash(
    allocator: Allocator,
    src_dir_fd: fsopen.Fd,
    src_name: []const u8,
    history_fd: fsopen.Fd,
    what: TrashKind,
) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const src_z = try a.dupeSentinel(u8, src_name, 0);
    const st = try fsopen.statNoFollow(a, src_dir_fd, src_name);
    if (st.kind == .symlink) return error.PathEscape;
    if (st.kind != .directory) return error.InvalidSlot;

    if (moveIntoHistory(a, src_dir_fd, src_z, history_fd, TRASH_PREFIX)) |_| {} else |err| switch (err) {
        error.NoSpace => try deleteInPlace(a, src_dir_fd, src_name, what),
        else => return err,
    }

    _ = try fsopen.syncFd(history_fd);
    if (src_dir_fd != history_fd) {
        if (src_dir_fd == fsopen.CWD) {
            _ = try fsopen.syncDirZ(".");
        } else {
            _ = try fsopen.syncFd(src_dir_fd);
        }
    }
}

fn removeEntryRecursiveNoFollow(allocator: Allocator, parent_fd: fsopen.Fd, name: []const u8) !void {
    const name_z = try allocator.dupeSentinel(u8, name, 0);
    defer allocator.free(name_z);

    const st = (try fsopen.statAnyOptional(allocator, parent_fd, name, .{
        .source = .walk,
        .max_bytes = 0,
    })) orelse return;
    if (st.kind != .directory) {
        _ = try fsopen.unlinkOptionalAtZ(parent_fd, name_z, false);
        return;
    }

    {
        var child_dir = fsopen.openDirBeneath(allocator, parent_fd, name) catch |err| switch (err) {
            fsopen.Error.AccessDenied => blk_ch: {
                try fsopen.chmodDirNoFollowAtZ(parent_fd, name_z, (st.mode & 0o7777) | 0o700);
                break :blk_ch try fsopen.openDirBeneath(allocator, parent_fd, name);
            },
            else => return err,
        };
        defer child_dir.close();

        const cur_st = try fsopen.fstatFd(child_dir.fd);
        if ((cur_st.mode & 0o700) != 0o700) {
            try fsopen.chmodFd(child_dir.fd, (cur_st.mode & 0o7777) | 0o700);
        }

        var child_names: std.ArrayListUnmanaged([]u8) = .empty;
        defer {
            for (child_names.items) |cn| allocator.free(cn);
            child_names.deinit(allocator);
        }
        {
            var it = try fsopen.iterate(allocator, child_dir.fd);
            defer it.deinit();
            while (try it.next()) |ent| {
                try child_names.ensureUnusedCapacity(allocator, 1);
                child_names.appendAssumeCapacity(try allocator.dupe(u8, ent.name));
            }
        }

        for (child_names.items) |cn| {
            try removeEntryRecursiveNoFollow(allocator, child_dir.fd, cn);
        }
    }

    _ = try fsopen.unlinkOptionalAtZ(parent_fd, name_z, true);
}

/// One command can sweep more than once. Only its first sweep names the homes.
var said_kept_homes = false;

/// Names a folder of the history that cannot be opened. It stays where it is.
pub fn printCannotLook(name: []const u8, err: anyerror) void {
    if (err == error.OutOfMemory) return;
    std.debug.print("qpk: cannot look into '{s}' in the history folder of this project ({s}), so it stays; check its permissions\n", .{ name, @errorName(err) });
}

/// Makes trash of each store that a killed `StorePlace.remove` left. A qpk home stays, and qpk says where it is.
fn trashForgottenStores(allocator: Allocator, history_fd: fsopen.Fd) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var kept: std.ArrayListUnmanaged([]const u8) = .empty;
    {
        var it = try fsopen.iterate(a, history_fd);
        defer it.deinit();
        while (try it.next()) |ent| {
            if (std.mem.startsWith(u8, ent.name, KEPT_PREFIX)) try kept.append(a, try a.dupe(u8, ent.name));
        }
    }
    var homes: usize = 0;
    defer if (homes > 0) {
        said_kept_homes = true;
    };
    for (kept.items) |name| {
        const forgotten = isForgottenStore(a, history_fd, name) catch |err| {
            printCannotLook(name, err);
            return err;
        };
        if (forgotten) {
            try intoTrash(a, history_fd, name, history_fd, .store);
        } else {
            homes += 1;
            if (!said_kept_homes) std.debug.print("qpk: note: '{s}' in the history folder of this project holds the folder of a qpk home, so qpk never deletes it; move it out if you need it, or delete it yourself\n", .{name});
        }
    }
}

/// Deletes ONLY the entries of `history_fd` that `isLeftover` names (opened without following
/// symlinks by the caller, who holds the exclusive project lock: another command may be using a
/// `.tmp-*` folder otherwise). Before deleting a directory, runs recursive no-follow
/// `chmod u+rwx` on directories inside it so mode-0500/000 subtrees are cleanly removed
/// without ever following or modifying symlink targets.
/// A `kept-*` folder goes too, unless it holds a qpk home.
pub fn sweepTrash(allocator: Allocator, history_fd: fsopen.Fd) !usize {
    var first_err: ?StoreError = null;
    trashForgottenStores(allocator, history_fd) catch |err| {
        first_err = err;
    };
    var trash_names: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (trash_names.items) |n| allocator.free(n);
        trash_names.deinit(allocator);
    }
    {
        var it = try fsopen.iterate(allocator, history_fd);
        defer it.deinit();
        while (try it.next()) |ent| {
            if (isLeftover(ent.name)) {
                try trash_names.ensureUnusedCapacity(allocator, 1);
                trash_names.appendAssumeCapacity(try allocator.dupe(u8, ent.name));
            }
        }
    }

    var removed: usize = 0;
    for (trash_names.items) |name| {
        removeEntryRecursiveNoFollow(allocator, history_fd, name) catch |err| {
            if (first_err == null) first_err = err;
            continue;
        };
        removed += 1;
    }
    if (removed > 0) {
        _ = fsopen.syncFd(history_fd) catch |err| {
            if (first_err == null) first_err = err;
        };
    }
    if (first_err) |err| return err;
    return removed;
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

const LiveProbe = union(enum) {
    usable,
    wrong_type: []const u8,
    unreadable: []const u8,
};

fn probeLiveDir(a: Allocator, anchor_fd: std.posix.fd_t, rel: []const u8, disp_path: []const u8) Allocator.Error!LiveProbe {
    var probed = try store.Store.probeDirBeneath(a, anchor_fd, rel, disp_path);
    defer probed.deinit(a);
    return switch (probed) {
        .ok, .missing => .usable,
        .wrong_type => |issue| .{ .wrong_type = issue.reason },
        .unreadable => |issue| .{ .unreadable = issue.reason },
    };
}

pub const JournalConfig = struct {
    /// Directory fd that `history_rel`, `live_rel`, `external_target`, and `manifest_target`
    /// are relative to (`fsopen.CWD` for project generations).
    anchor_fd: fsopen.Fd = fsopen.CWD,
    /// Path string `anchor_fd` was opened from (`"."` for project).
    anchor_path: []const u8 = ".",
    /// Optional realpath of `anchor_path` so journals written across a symlinked
    /// ancestor normalize identically.
    anchor_realpath: ?[]const u8 = null,
    /// History directory path relative to `anchor_fd` (e.g. `.qpk-history`).
    history_rel: []const u8,
    /// Live directory path relative to `anchor_fd` (e.g. `.quickpack`).
    live_rel: []const u8,
    /// Filename inside both `stage_dir` and `live_dir` holding the authoritative generation payload.
    marker_name: []const u8,
    /// Optional external file relative to `anchor_fd` atomically replaced from `pending` on commit (e.g. `quickpack.lock`).
    external_target: ?[]const u8 = null,
    /// Optional manifest file relative to `anchor_fd` read on `Generation.open` and written via `Generation.writeManifestTracked`.
    manifest_target: ?[]const u8 = null,
    /// Verification callback used during crash recovery.
    verify_fn: VerifyFn,
    /// Optional fault-injection checkpoint fired after crash recovery in `Generation.open`.
    open_checkpoint: ?[]const u8 = null,
    /// Names the qpk home of this command, which a swap or `clean` never takes.
    home_env: home_env_mod.HomeEnv = .{},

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
    on_enospc_draft: ?*const fn () StoreError!void = null,
    on_crash_draft: ?*const fn () StoreError!void = null,
    on_crash_pending: ?*const fn () StoreError!void = null,
    on_crash_exchanged: ?*const fn () StoreError!void = null,
    on_enospc_publish: ?*const fn () StoreError!void = null,
    on_crash_published: ?*const fn () StoreError!void = null,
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

fn mapDirOpenErr(err: fsopen.Error) (fsopen.Error || error{IoFailed}) {
    return switch (err) {
        fsopen.Error.IsSymlink, fsopen.Error.NotDir, fsopen.Error.PathEscape => error.PathEscape,
        fsopen.Error.AccessDenied, fsopen.Error.ReadOnlyFs, fsopen.Error.FileSizeLimit, fsopen.Error.Io => error.IoFailed,
        else => err,
    };
}

fn reportRecoveryRequired(cfg: JournalConfig, hist_display: []const u8, file: []const u8, reason: []const u8) void {
    _ = cfg;
    std.debug.print(
        "qpk: recovery required — cannot use '{s}' ({s}).\n" ++
            "  Fix '{s}' (permissions or symlink) and re-run the command so recovery finishes,\n" ++
            "  or move '{s}' aside and run {f} to rebuild from your manifest and lockfile.\n",
        .{ file, reason, file, hist_display, process_scope.here(&.{.{ .id = .install }}) },
    );
}

fn reportTakenBack(live_path: []const u8) void {
    std.debug.print("qpk: an earlier command was stopped before its change of '{s}' was complete, so that change was taken back\n", .{live_path});
}

fn commitExternal(a: Allocator, io: std.Io, pending_z: [:0]const u8, external_target_path: ?[]const u8) !void {
    if (external_target_path) |ext| {
        const ext_z = try a.dupeSentinel(u8, ext, 0);
        defer a.free(ext_z);
        moveFileDurable(a, pending_z, ext_z) catch |err| {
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

/// Safely discards pending crash-recovery journal files (`JOURNAL_FILES`) below `cfg.history_rel` without following symlinks and without restoring any prior snapshot.
/// Validates both `cfg.history_rel` and `cfg.live_rel` safety (matching `openCommon`) BEFORE
/// deleting any journal files so a refused/symlinked live store fails closed without touching the journal.
/// Used by `qpk clean` as an escape hatch when an interrupted publish cannot recover.
fn discardPendingJournal(allocator: Allocator, io: std.Io, cfg: JournalConfig) !void {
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

    switch (try probeLiveDir(a, cfg.anchor_fd, cfg.live_rel, live_path)) {
        .usable => {},
        .wrong_type => |reason| {
            if (history_present and try project_lock.hasPendingRecovery(a, cfg.anchor_fd, cfg.history_rel)) {
                reportRecoveryRequired(cfg, history_path, live_path, reason);
                return error.RecoveryRequired;
            }
            std.debug.print("qpk: cannot use '{s}' ({s})\n", .{ live_path, reason });
            return error.PathEscape;
        },
        .unreadable => |reason| {
            if (history_present and try project_lock.hasPendingRecovery(a, cfg.anchor_fd, cfg.history_rel)) {
                reportRecoveryRequired(cfg, history_path, live_path, reason);
                return error.RecoveryRequired;
            }
            std.debug.print("qpk: cannot use '{s}' ({s})\n", .{ live_path, reason });
            return error.IoFailed;
        },
    }
    // A refused clean changes nothing, so the first look comes before the journal goes.
    const live_st = try fsopen.statOptional(a, cfg.anchor_fd, cfg.live_rel, .{ .source = .project, .max_bytes = 0 }, .directory);
    if (live_st != null) try refuseHomeFolder(a, cfg, live_path);

    if (!history_present) return;

    var hdir = try fsopen.openDir(a, cfg.anchor_fd, cfg.history_rel, .{
        .source = .project,
        .max_bytes = 0,
    });
    defer hdir.close();

    for (JOURNAL_FILES) |name| {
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
    const live_inode = dirInodeState(a, cfg.anchor_fd, cfg.live_rel, .{
        .source = .project,
        .max_bytes = 0,
    }, live_path);
    if (live_inode == .unknown) {
        reportRecoveryRequired(cfg, history_path, live_path, "live directory unusable");
        return error.RecoveryRequired;
    }
    const live_ino: ?u64 = switch (live_inode) {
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
        const place: StorePlace = .{ .a = a, .cfg = cfg, .history_fd = hdir.fd, .stage_rel = nm.stage_rel, .stage = stage_z, .live = live_path };

        // Exchange did not occur (crash:pending): stage still owns the staged inode. The same is
        // true if an earlier recovery swapped the stores back and was stopped before it put the
        // earlier lock back; then that lock still waits in `restore.tmp`.
        if (stage_ino != null and stage_ino.? == meta.stage_inode and (live_ino == null or live_ino.? != meta.stage_inode)) {
            // That recovery, or the rollback of a publish, may also have been stopped before its second look.
            try place.look();
            if (commit_target) |ext_path| if (nm.prior_rel) |prior_rel| {
                const waiting = try fsopen.readOptional(a, hdir.fd, RESTORE_FILE, .{ .source = .walk, .max_bytes = 4 * 1024 * 1024 });
                const prior = if (waiting != null) try fsopen.readOptional(a, hdir.fd, prior_rel, .{ .source = .field, .max_bytes = 4 * 1024 * 1024 }) else null;
                if (prior) |p| if (std.mem.eql(u8, waiting.?, p)) {
                    try moveFileDurable(a, try joinPathZ(a, history_path, RESTORE_FILE), try a.dupeSentinel(u8, ext_path, 0));
                };
            };
            try deleteFileDurable(a, io, pending);
            reportTakenBack(live_path);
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
            // qpk may have been killed between the swap and its second look.
            place.look() catch |err| {
                // Only a home went back. After every other error the next recovery looks again.
                if (err != error.QpkHomeInProject) return err;
                try deleteFileDurable(a, io, pending);
                try deleteFileDurable(a, io, journal);
                return err;
            };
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

            try refuseHomeFolder(a, cfg, live_path);
            // The earlier lock is on disk before the stores are swapped back: if there is no space
            // for it, nothing has changed yet, and after a kill the next recovery finds it.
            var restore_to: ?[:0]u8 = null;
            const restore_tmp = try joinPathZ(a, history_path, RESTORE_FILE);
            if (commit_target) |ext_path| {
                if (prior_bytes) |pb| {
                    const ext_rel = cfg.external_target.?;
                    const cur_ext: ?[]u8 = fsopen.readOptional(a, cfg.anchor_fd, ext_rel, .{
                        .source = .project,
                        .max_bytes = 4 * 1024 * 1024,
                    }) catch null;
                    if (cur_ext == null or !std.mem.eql(u8, cur_ext.?, pb)) {
                        try writeFileDurable(a, io, restore_tmp, pb);
                        restore_to = try a.dupeSentinel(u8, ext_path, 0);
                    }
                }
            }
            try checkpoint("crash:restore-written");
            // If the store does not go back, the lock stays as it is, like the store.
            switch (place.trade(.swap)) {
                .done => {},
                .not_done => |err| {
                    // The next recovery would fail in the same way, so say what to do instead.
                    if (err != error.SwapFailed) return err;
                    reportRecoveryRequired(cfg, history_path, stage_z, "its files cannot be written to the disk and moved back, see above");
                    return error.RecoveryRequired;
                },
                .not_durable, .unknown => |err| return err,
            }
            try checkpoint("crash:restore-exchanged");
            if (restore_to) |ext_z| try moveFileDurable(a, restore_tmp, ext_z);
            try deleteFileDurable(a, io, pending);
            reportTakenBack(live_path);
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
        reportTakenBack(live_path);
    }
}

const OpenedState = struct {
    manifest_read: FileRead = .absent,
    lock_read: FileRead = .absent,
    project_lock: ?fsopen.FileLock = null,
    recovered: bool = false,
    swept: usize = 0,

    fn deinit(self: *OpenedState, allocator: Allocator) void {
        self.manifest_read.deinit(allocator);
        self.lock_read.deinit(allocator);
        if (self.project_lock) |*l| l.release();
    }
};

fn openCommon(
    allocator: Allocator,
    io: std.Io,
    cfg: JournalConfig,
    mode: Generation.LockMode,
    allow_refused_live: bool,
) !OpenedState {
    const history_path = try cfg.historyPathAlloc(allocator);
    defer allocator.free(history_path);
    const live_path = try cfg.livePathAlloc(allocator);
    defer allocator.free(live_path);

    const Body = struct {
        const ReadCtx = struct {
            cfg: JournalConfig,
            live_path: []const u8,
            allow_refused_live: bool,
        };

        fn readManifestAndLock(a: Allocator, c: JournalConfig, live_p: []const u8, allow_refused: bool) StoreError!OpenedState {
            const live_probe = try probeLiveDir(a, c.anchor_fd, c.live_rel, live_p);
            if (!allow_refused) {
                switch (live_probe) {
                    .usable => {},
                    .wrong_type => |reason| {
                        std.debug.print("qpk: cannot use '{s}' ({s})\n", .{ live_p, reason });
                        return error.PathEscape;
                    },
                    .unreadable => |reason| {
                        std.debug.print("qpk: cannot use '{s}' ({s})\n", .{ live_p, reason });
                        return error.IoFailed;
                    },
                }
            }

            var state: OpenedState = .{};
            errdefer {
                state.manifest_read.deinit(a);
                state.lock_read.deinit(a);
            }

            // Read lockfile with `.project` (no-follow, same rule as manifest; closes L01).
            if (c.external_target) |ext| {
                if (fsopen.readOptional(a, c.anchor_fd, ext, .{
                    .source = .project,
                    .max_bytes = 4 * 1024 * 1024,
                })) |bytes_opt| {
                    state.lock_read = if (bytes_opt) |b| .{ .present = b } else .absent;
                } else |err| {
                    if (err == fsopen.Error.OutOfMemory) return error.OutOfMemory;
                    state.lock_read = .{ .refused = err };
                }
            }

            // Read manifest with `.project` (no-follow).
            if (c.manifest_target) |mpath| {
                if (fsopen.readOptional(a, c.anchor_fd, mpath, .{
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

        fn readCallback(rc: ReadCtx, a: Allocator) StoreError!OpenedState {
            return readManifestAndLock(a, rc.cfg, rc.live_path, rc.allow_refused_live);
        }

        fn deinitOpened(s: *OpenedState, a: Allocator) void {
            s.deinit(a);
        }
    };

    if (mode == .read) {
        var held_lock: ?fsopen.FileLock = null;
        var state = try project_lock.readScoped(
            OpenedState,
            StoreError,
            allocator,
            cfg.anchor_fd,
            cfg.history_rel,
            history_path,
            &held_lock,
            process_scope.here(&.{.{ .id = .recover }}),
            Body.ReadCtx{
                .cfg = cfg,
                .live_path = live_path,
                .allow_refused_live = allow_refused_live,
            },
            Body.readCallback,
            Body.deinitOpened,
        );
        state.project_lock = held_lock;
        return state;
    }

    // Writer path: acquire LOCK_EX BEFORE recovery, run recovery if pending/journal exists,
    // then read lock and manifest bytes.
    var lock_h = try project_lock.acquireWrite(allocator, cfg.anchor_fd, cfg.history_rel, history_path);
    errdefer lock_h.release();

    var did_recover = false;
    if (try project_lock.hasPendingRecovery(allocator, cfg.anchor_fd, cfg.history_rel)) {
        const live_probe = try probeLiveDir(allocator, cfg.anchor_fd, cfg.live_rel, live_path);
        switch (live_probe) {
            .usable => {},
            .wrong_type => |reason| {
                reportRecoveryRequired(cfg, history_path, live_path, reason);
                return error.RecoveryRequired;
            },
            .unreadable => |reason| {
                reportRecoveryRequired(cfg, history_path, live_path, reason);
                return error.RecoveryRequired;
            },
        }
        try recoverTransaction(allocator, io, cfg);
        did_recover = true;
    }
    // What a killed command left. An entry that cannot be removed, for example because a child of
    // that command still writes there, stays for the next command and does not stop this one.
    const swept = blk: {
        var hdir = try fsopen.openDirOptional(allocator, cfg.anchor_fd, cfg.history_rel, .{ .source = .project, .max_bytes = 0 }) orelse break :blk 0;
        defer hdir.close();
        break :blk sweepTrashBestEffort(allocator, hdir.fd);
    };

    if (cfg.open_checkpoint) |cp| {
        try checkpoint(cp);
    }

    var state = try Body.readManifestAndLock(allocator, cfg, live_path, allow_refused_live);
    state.project_lock = lock_h;
    state.recovered = did_recover;
    state.swept = swept;
    return state;
}

/// Read-only view of a project generation used exclusively by `qpk scan`.
/// Holds an optional shared lock (`LOCK_SH`) on `.qpk-history/.lock` when present,
/// NEVER runs crash recovery (fails closed with `RecoveryRequired` if pending/journal
/// exists), and preserves a refused `live_rel` for `qpk scan` (#692/#976).
pub const ScanView = struct {
    allocator: Allocator,
    cfg: JournalConfig,
    manifest_read: FileRead = .absent,
    lock_read: FileRead = .absent,
    project_lock: ?fsopen.FileLock = null,

    pub fn deinit(self: *ScanView) void {
        self.manifest_read.deinit(self.allocator);
        self.lock_read.deinit(self.allocator);
        if (self.project_lock) |*l| l.release();
    }

    pub fn manifest(self: *const ScanView) fsopen.Error!?[]const u8 {
        return self.manifest_read.slice();
    }

    pub fn lock(self: *const ScanView) fsopen.Error!?[]const u8 {
        return self.lock_read.slice();
    }
};

/// Single owner of a project or runtime generation lifecycle:
/// - `openWrite` acquires exclusive `LOCK_EX`, runs crash recovery, then reads lock and manifest.
/// - `openRead` acquires shared `LOCK_SH` (when `.lock` exists, ROFS-safe), NEVER runs recovery,
///   and fails closed with `RecoveryRequired` if a pending journal exists.
/// - `openScanView` runs the same read-only check preserving a refused live dir for `qpk scan`.
/// - `publish` returns a typed `Outcome` decided strictly from files on disk so
///   callers retain or delete history slots with one rule (`outcome == .not_started`).
/// - `writeManifestTracked` writes `quickpack.yaml` atomically (temp + rename) only
///   after a committed publish (or directly when no publish was started).
pub const Generation = struct {
    pub const Outcome = enum { not_started, committed, recovery_required };
    pub const LockMode = enum { write, read };

    pub const LockChange = union(enum) {
        replace: struct {
            bytes: []const u8,
            prior_payload_path: ?[]const u8 = null,
        },
        keep: ?[]const u8,
    };

    pub const PublishResult = struct {
        outcome: Outcome,
        err: ?StoreError = null,
    };

    allocator: Allocator,
    io: std.Io,
    cfg: JournalConfig,
    manifest_read: FileRead = .absent,
    lock_read: FileRead = .absent,
    project_lock: ?fsopen.FileLock = null,
    lock_mode: LockMode = .read,
    recovered: bool = false,
    /// How many leftovers of killed commands `openWrite` removed.
    swept: usize = 0,
    publish_state: enum { idle, committed, failed } = .idle,

    /// Acquires exclusive `LOCK_EX` on `<history_rel>/.lock`, runs crash recovery if a
    /// journal or `pending` file exists, then reads lock and manifest bytes.
    pub fn openWrite(allocator: Allocator, io: std.Io, cfg: JournalConfig) !Generation {
        const opened = try openCommon(allocator, io, cfg, .write, false);
        return .{
            .allocator = allocator,
            .io = io,
            .cfg = cfg,
            .manifest_read = opened.manifest_read,
            .lock_read = opened.lock_read,
            .project_lock = opened.project_lock,
            .lock_mode = .write,
            .recovered = opened.recovered,
            .swept = opened.swept,
        };
    }

    /// Acquires shared `LOCK_SH` on `<history_rel>/.lock` (when present, ROFS-safe), NEVER
    /// runs crash recovery (returns `RecoveryRequired` if pending/journal exists), and reads
    /// lock and manifest bytes.
    pub fn openRead(allocator: Allocator, io: std.Io, cfg: JournalConfig) !Generation {
        const opened = try openCommon(allocator, io, cfg, .read, false);
        return .{
            .allocator = allocator,
            .io = io,
            .cfg = cfg,
            .manifest_read = opened.manifest_read,
            .lock_read = opened.lock_read,
            .project_lock = opened.project_lock,
            .lock_mode = .read,
        };
    }

    /// Acquires shared `LOCK_SH` (when present), NEVER runs recovery, refuses a bad
    /// `history_rel`, and returns a read-only `ScanView` preserving a refused `live_rel` (#692).
    pub fn openScanView(allocator: Allocator, io: std.Io, cfg: JournalConfig) !ScanView {
        const opened = try openCommon(allocator, io, cfg, .read, true);
        return .{
            .allocator = allocator,
            .cfg = cfg,
            .manifest_read = opened.manifest_read,
            .lock_read = opened.lock_read,
            .project_lock = opened.project_lock,
        };
    }

    /// Acquires exclusive `LOCK_EX` and runs crash recovery if any `pending`/`journal` exists.
    /// Returns `true` if an interrupted transaction was recovered, `false` if already clean.
    pub fn recover(allocator: Allocator, io: std.Io, cfg: JournalConfig) !bool {
        const history_path = try cfg.historyPathAlloc(allocator);
        defer allocator.free(history_path);
        const live_path = try cfg.livePathAlloc(allocator);
        defer allocator.free(live_path);

        var lock_h = try project_lock.acquireWrite(allocator, cfg.anchor_fd, cfg.history_rel, history_path);
        defer lock_h.release();

        if (!(try project_lock.hasPendingRecovery(allocator, cfg.anchor_fd, cfg.history_rel))) {
            return false;
        }
        const live_probe = try probeLiveDir(allocator, cfg.anchor_fd, cfg.live_rel, live_path);
        switch (live_probe) {
            .usable => {},
            .wrong_type => |reason| {
                reportRecoveryRequired(cfg, history_path, live_path, reason);
                return error.RecoveryRequired;
            },
            .unreadable => |reason| {
                reportRecoveryRequired(cfg, history_path, live_path, reason);
                return error.RecoveryRequired;
            },
        }
        try recoverTransaction(allocator, io, cfg);
        return true;
    }

    pub fn holdsWriteLock(self: *const Generation) bool {
        return self.lock_mode == .write and self.project_lock != null;
    }

    /// Creates `<history_rel>/.tmp-XXXXXX` for work that is not finished yet. It is in use only as
    /// long as this generation holds the exclusive lock; without it another command may sweep it.
    pub fn makeTemp(self: *const Generation, a: Allocator) ![:0]u8 {
        if (!self.holdsWriteLock()) return error.LockRequired;
        const hist = try self.cfg.historyPathAlloc(a);
        defer a.free(hist);
        return makeTempDir(a, hist, TMP_PREFIX);
    }

    /// Renames the folder `tmp` of `makeTemp` to its slot name `qpk-XXXXXX` and returns the new
    /// path. Call it when `store/`, `lock` and `digest` are written, just before the publish.
    pub fn finishTemp(self: *const Generation, a: Allocator, tmp: [:0]const u8) ![:0]u8 {
        if (!self.holdsWriteLock()) return error.LockRequired;
        const name = try finishedName(a, tmp);
        defer a.free(name);
        const slot = try joinPathZ(a, parentDir(tmp), name);
        errdefer a.free(slot);
        // A rename would replace an empty folder. The lock is held, so nobody makes one after this look.
        if (try fsopen.existsNoFollowAt(a, fsopen.CWD, slot)) return error.StagingFailed;
        try fsopen.renameAtZ(fsopen.CWD, tmp, fsopen.CWD, slot);
        // The caller knows only the old name if this fails.
        errdefer self.discardTemp(a, slot);
        try syncParent(a, slot);
        return slot;
    }

    /// Removes a folder of `makeTemp` or `finishTemp` that nothing uses. A kill on the way leaves
    /// a `.tmp-` or `.trash-` folder, never half a slot. What cannot be removed stays for the next
    /// command.
    pub fn discardTemp(self: *const Generation, allocator: Allocator, path: []const u8) void {
        const cfg = self.cfg;
        var hdir = fsopen.openDir(allocator, cfg.anchor_fd, cfg.history_rel, .{ .source = .project, .max_bytes = 0 }) catch return;
        defer hdir.close();
        trashSlot(allocator, hdir.fd, std.fs.path.basename(path), hdir.fd) catch {};
        _ = sweepTrashBestEffort(allocator, hdir.fd);
    }

    pub fn lockFd(self: *const Generation) ?fsopen.Fd {
        return if (self.project_lock) |l| l.fd else null;
    }

    pub fn releaseLock(self: *Generation) void {
        if (self.project_lock) |*l| {
            l.release();
            self.project_lock = null;
        }
    }

    pub fn deinit(self: *Generation) void {
        self.lock_read.deinit(self.allocator);
        self.manifest_read.deinit(self.allocator);
        if (self.project_lock) |*l| l.release();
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
        if (live_exists) refuseHomeFolder(a, cfg, live_z) catch |err| return .{ .outcome = .not_started, .err = err };

        // Payload-less publish (legacy runtime rollback without `.qpk-runtime`).
        const place: StorePlace = .{ .a = a, .cfg = cfg, .history_fd = hdir.fd, .stage_rel = stage_rel, .stage = stage_dir, .live = live_z };
        if (payload == null) return switch (place.trade(if (live_exists) .swap else .put)) {
            .done => .{ .outcome = .committed, .err = null },
            .not_durable => |err| .{ .outcome = .committed, .err = err },
            .not_done => |err| .{ .outcome = .not_started, .err = err },
            .unknown => |err| .{ .outcome = .recovery_required, .err = err },
        };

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
        moveFileDurable(a, journal_tmp, journal) catch |err|
            return .{ .outcome = .not_started, .err = err };

        moveFileDurable(a, draft, pending) catch |err| {
            if (checkFilePresence(a, hdir.fd, "pending") == .absent) {
                deleteFileDurable(a, io, journal) catch {};
            }
            return .{ .outcome = .not_started, .err = err };
        };
        if (hooks.on_crash_pending) |f| f() catch |err|
            return .{ .outcome = .not_started, .err = err };

        // P02: if the new store is in its place but not durable, or nobody knows (`unknown`), fail closed
        // as `.recovery_required` and keep journal/pending/slot.
        switch (place.trade(if (live_exists) .swap else .put)) {
            .done => {},
            .not_durable, .unknown => |err| return .{ .outcome = .recovery_required, .err = err },
            .not_done => |err| {
                deleteFileDurable(a, io, pending) catch {};
                deleteFileDurable(a, io, journal) catch {};
                return .{ .outcome = .not_started, .err = err };
            },
        }
        if (hooks.on_crash_exchanged) |f| f() catch |err|
            return .{ .outcome = .recovery_required, .err = err };

        const commit_target: ?[]const u8 = if (keep_external) null else if (external_path) |ep| ep else null;
        const commit_res: StoreError!void = blk: {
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
            // Also the new store can have become a home. It then stays, and the next command decides.
            switch (place.trade(if (live_exists) .swap else .take)) {
                .done => {},
                .not_durable, .not_done, .unknown => |back_err| return .{
                    .outcome = .recovery_required,
                    .err = if (back_err == error.QpkHomeInProject) back_err else error.RecoveryRequired,
                },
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

    /// Writes only the external lockfile (`cfg.external_target`) atomically under `LOCK_EX`
    /// without touching `cfg.live_rel` (`.quickpack/`). Used by `qpk lock` (#1624 row 8).
    pub fn writeLockOnly(self: *const Generation, bytes: []const u8) !void {
        if (!self.holdsWriteLock()) return error.PublishNotCommitted;
        if (bytes.len > 4 * 1024 * 1024) return error.LockTooLarge;
        const lpath = self.cfg.external_target orelse return error.InvalidArgs;
        try fsopen.replaceFile(self.allocator, self.cfg.anchor_fd, lpath, bytes, .{
            .source = .project,
            .max_bytes = 4 * 1024 * 1024,
        });
    }

    /// The manifest as it is on disk now, which can be newer than `manifest`.
    pub fn currentManifestAlloc(self: *const Generation) !?[]u8 {
        return fsopen.readOptional(self.allocator, self.cfg.anchor_fd, self.cfg.manifest_target orelse return null, .{
            .source = .project,
            .max_bytes = 4 * 1024 * 1024,
        });
    }

    /// Writes the project manifest atomically by temp file and rename.
    /// Permitted only after a committed publish, or directly when no publish
    /// was attempted (`add --no-install`, `patch`, `remove` of an unlocked dep).
    pub fn writeManifestTracked(self: *const Generation, bytes: []const u8, renamed_out: *bool) !void {
        renamed_out.* = false;
        if (self.publish_state == .failed) return error.PublishNotCommitted;
        const mpath = self.cfg.manifest_target orelse return error.InvalidArgs;
        try fsopen.replaceFileTracked(self.allocator, self.cfg.anchor_fd, mpath, bytes, .{
            .source = .project,
            .max_bytes = 4 * 1024 * 1024,
        }, renamed_out);
    }

    /// Single owner of `<live_rel>/runtime` pin updates.
    /// Concurrency: only one `qpk` command may run at a time per project (the #466 lease
    /// goes here).
    /// Named exception to "live changes only by exchange": replaces `<live_rel>/runtime`
    /// in place with one atomic rename from `<history_rel>/.trash-XXXXXX`.
    pub fn setPin(self: *Generation, target: []const u8) PublishResult {
        if (self.publish_state == .failed) {
            return .{ .outcome = .not_started, .err = error.PublishNotCommitted };
        }
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const cfg = self.cfg;

        const history_path = cfg.historyPathAlloc(a) catch |err|
            return .{ .outcome = .not_started, .err = err };
        const live_path = cfg.livePathAlloc(a) catch |err|
            return .{ .outcome = .not_started, .err = err };

        var live_dir = fsopen.openDir(a, cfg.anchor_fd, cfg.live_rel, .{
            .source = .project,
            .max_bytes = 0,
        }) catch |err| return .{ .outcome = .not_started, .err = mapDirOpenErr(err) };
        defer live_dir.close();

        // Pre-check destination kind before creating history or staging anything.
        checkSymlinkSlot(a, live_dir.fd, store.RUNTIME_LINK) catch |err| {
            return .{ .outcome = .not_started, .err = err };
        };

        var hdir = fsopen.makeDirBeneath(a, cfg.anchor_fd, cfg.history_rel, .{
            .source = .project,
            .max_bytes = 0,
        }) catch |err| return .{ .outcome = .not_started, .err = mapDirOpenErr(err) };
        defer hdir.close();

        _ = sweepTrashBestEffort(a, hdir.fd);

        return replaceSymlinkDurable(
            a,
            hdir.fd,
            history_path,
            TRASH_PREFIX,
            live_dir.fd,
            live_path,
            store.RUNTIME_LINK,
            target,
            false,
            "crash:pin-staged",
        );
    }

    /// Single owner of project store removal (`qpk clean`).
    /// The caller holds the exclusive project lock.
    pub fn clearProject(allocator: Allocator, io: std.Io, cfg: JournalConfig) !void {
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const a = arena.allocator();

        const live_path = try cfg.livePathAlloc(a);

        try discardPendingJournal(allocator, io, cfg);

        switch (try probeLiveDir(a, cfg.anchor_fd, cfg.live_rel, live_path)) {
            .usable => {},
            .wrong_type => |reason| {
                std.debug.print("qpk: cannot use '{s}' ({s})\n", .{ live_path, reason });
                return error.PathEscape;
            },
            .unreadable => |reason| {
                std.debug.print("qpk: cannot use '{s}' ({s})\n", .{ live_path, reason });
                return error.IoFailed;
            },
        }

        const live_st = try fsopen.statOptional(a, cfg.anchor_fd, cfg.live_rel, .{
            .source = .project,
            .max_bytes = 0,
        }, .directory);
        var hdir = try fsopen.openDir(a, cfg.anchor_fd, cfg.history_rel, .{
            .source = .project,
            .max_bytes = 0,
        });
        defer hdir.close();

        if (live_st == null) {
            _ = sweepTrashBestEffort(a, hdir.fd);
            return;
        }

        try StorePlace.remove(a, cfg, hdir.fd, live_path);
        _ = sweepTrashBestEffort(a, hdir.fd);
    }
};

/// Returns how many entries it removed, or 0 if one of them could not be removed.
fn sweepTrashBestEffort(allocator: Allocator, history_fd: fsopen.Fd) usize {
    return sweepTrash(allocator, history_fd) catch 0;
}

test "activation: durability barrier ordering for private moveFileDurable, moveStoreFolder and swapStoreFolders" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const cwd = std.Io.Dir.cwd();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    const expected_method: SyncMethod = if (builtin.os.tag == .macos) .fullfsync else .fsync;
    const Observer = struct {
        var kinds: [32]SyncKind = undefined;
        var methods: [32]SyncMethod = undefined;
        var count: usize = 0;

        fn reset() void {
            count = 0;
        }

        fn record(kind: SyncKind, method: SyncMethod, _: []const u8) void {
            if (count < kinds.len) {
                kinds[count] = kind;
                methods[count] = method;
                count += 1;
            }
        }
    };

    sync_observer = Observer.record;
    defer sync_observer = null;

    const file_a = try std.fmt.allocPrintSentinel(alloc, "{s}/a.txt", .{root}, 0);
    defer alloc.free(file_a);
    const file_b = try std.fmt.allocPrintSentinel(alloc, "{s}/b.txt", .{root}, 0);
    defer alloc.free(file_b);
    try writeFileDurable(alloc, io, file_a, "alpha");

    Observer.reset();
    try moveFileDurable(alloc, file_a, file_b);
    try std.testing.expectEqual(@as(usize, 1), Observer.count);
    try std.testing.expectEqual(SyncKind.dir, Observer.kinds[0]);
    try std.testing.expectEqual(expected_method, Observer.methods[0]);

    const dir_a = try std.fmt.allocPrintSentinel(alloc, "{s}/dir_a", .{root}, 0);
    defer alloc.free(dir_a);
    const dir_b = try std.fmt.allocPrintSentinel(alloc, "{s}/dir_b", .{root}, 0);
    defer alloc.free(dir_b);
    try cwd.createDirPath(io, dir_a);
    try cwd.createDirPath(io, dir_b);
    // A store is not a file of the journal.
    const dir_c = try std.fmt.allocPrintSentinel(alloc, "{s}/dir_c", .{root}, 0);
    defer alloc.free(dir_c);
    try std.testing.expectError(fsopen.Error.NotRegular, moveFileDurable(alloc, dir_a, dir_c));
    Observer.reset();
    try moveStoreFolder(alloc, dir_a, dir_c);
    try moveStoreFolder(alloc, dir_c, dir_a);
    // The parent that both names share.
    try std.testing.expectEqual(@as(usize, 2), Observer.count);

    Observer.reset();
    try swapStoreFolders(alloc, dir_a, dir_b);
    try std.testing.expectEqual(@as(usize, 1), Observer.count);
    try std.testing.expectEqual(SyncKind.dir, Observer.kinds[0]);
    try std.testing.expectEqual(expected_method, Observer.methods[0]);
}

test "error-path: moveIntoHistory, emptyStore, deleteInPlace" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(root);
    try tmp.dir.createDirPath(io, "hist");
    var root_dir = try fsopen.openDir(gpa, fsopen.CWD, root, .{ .source = .typed, .max_bytes = 0 });
    defer root_dir.close();
    var hist_dir = try fsopen.openDir(gpa, root_dir.fd, "hist", .{ .source = .project, .max_bytes = 0 });
    defer hist_dir.close();

    const runs = try qsgate.run(struct {
        fn make(io_h: std.Io, dir: std.Io.Dir) !void {
            try dir.createDirPath(io_h, "slot/store/sub");
            try dir.writeFile(io_h, .{ .sub_path = "slot/store/.qpk-lock", .data = "x" });
            try dir.writeFile(io_h, .{ .sub_path = "slot/store/sub/f", .data = "x" });
            try dir.writeFile(io_h, .{ .sub_path = "slot/digest", .data = "x" });
        }
        fn runAll(gate: Allocator, io_h: std.Io, dir: std.Io.Dir, dir_fd: fsopen.Fd, hist_fd: fsopen.Fd) !void {
            var arena = std.heap.ArenaAllocator.init(gate);
            defer arena.deinit();
            const a = arena.allocator();
            // A run before this one can have stopped with something in the trash.
            _ = try sweepTrash(std.testing.allocator, hist_fd);
            try make(io_h, dir);
            try emptyStore(a, dir_fd, "slot");
            try std.testing.expect(!try fsopen.existsNoFollowAt(a, dir_fd, "slot/store"));
            try make(io_h, dir);
            try deleteInPlace(a, dir_fd, "slot", .slot);
            try std.testing.expect(!try fsopen.existsNoFollowAt(a, dir_fd, "slot"));
            try dir.createDirPath(io_h, "live/libs");
            try dir.writeFile(io_h, .{ .sub_path = "live/.qpk-lock", .data = "x" });
            try deleteInPlace(a, dir_fd, "live", .store);
            try std.testing.expect(!try fsopen.existsNoFollowAt(a, dir_fd, "live"));
            try make(io_h, dir);
            _ = try moveIntoHistory(a, dir_fd, "slot", hist_fd, TRASH_PREFIX);
            try std.testing.expect(!try fsopen.existsNoFollowAt(a, dir_fd, "slot"));
            try std.testing.expectEqual(@as(usize, 1), try sweepTrash(a, hist_fd));
        }
    }.runAll, .{ io, tmp.dir, root_dir.fd, hist_dir.fd });
    try std.testing.expect(runs >= 2);
}

test "error-path: temporary, makeTempDir, finishedName, Generation.makeTemp, Generation.finishTemp" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(root);
    var root_dir = try fsopen.openDir(gpa, fsopen.CWD, root, .{ .source = .typed, .max_bytes = 0 });
    defer root_dir.close();
    const Dummy = struct {
        fn verify(_: Allocator, _: std.Io, _: []const u8, _: []const u8) !void {}
    };
    const cfg: JournalConfig = .{
        .anchor_fd = root_dir.fd,
        .anchor_path = root,
        .history_rel = "hist",
        .live_rel = "live",
        .marker_name = ".qpk-lock",
        .verify_fn = Dummy.verify,
    };

    // A kill leaves all of this. The next command removes it, and nothing else.
    try tmp.dir.createDirPath(io, "hist/.tmp-aaaaaa/store/libs");
    try tmp.dir.createDirPath(io, "hist/.trash-bbbbbb");
    try tmp.dir.createDirPath(io, "hist/qpk-cccccc");
    try tmp.dir.createDirPath(io, "hist/mine");
    try tmp.dir.writeFile(io, .{ .sub_path = "hist/restore.tmp", .data = "x" });
    try tmp.dir.writeFile(io, .{ .sub_path = "hist/.restore.tmp.fsopen-00000a", .data = "x" });
    {
        var gen = try Generation.openWrite(gpa, io, cfg);
        defer gen.deinit();
        try std.testing.expectEqual(@as(usize, 4), gen.swept);
        var left: usize = 0;
        var hist = try fsopen.openDir(gpa, root_dir.fd, "hist", .{ .source = .project, .max_bytes = 0 });
        defer hist.close();
        var it = try fsopen.iterate(gpa, hist.fd);
        defer it.deinit();
        while (try it.next()) |_| left += 1;
        try std.testing.expectEqual(@as(usize, 3), left); // .lock, qpk-cccccc, mine
        try std.testing.expectError(error.InvalidSlot, finishedName(gpa, "hist/qpk-cccccc"));

        // The slot has its name already, also if it is empty: nothing is replaced.
        const again = try gen.makeTemp(gpa);
        defer gpa.free(again);
        defer gen.discardTemp(gpa, again);
        const taken = try std.fmt.allocPrint(gpa, "hist/qpk-{s}", .{std.fs.path.basename(again)[".tmp-".len..]});
        defer gpa.free(taken);
        try tmp.dir.createDirPath(io, taken);
        try std.testing.expectError(error.StagingFailed, gen.finishTemp(gpa, again));
        try tmp.dir.deleteDir(io, taken);
    }

    // Without the exclusive lock another command may sweep the folder.
    {
        var gen = try Generation.openRead(gpa, io, cfg);
        defer gen.deinit();
        try std.testing.expectError(error.LockRequired, gen.makeTemp(gpa));
        try std.testing.expectError(error.LockRequired, gen.finishTemp(gpa, "hist/.tmp-aaaaaa"));
    }

    const runs = try qsgate.run(struct {
        fn body(a: Allocator, io_h: std.Io, jcfg: JournalConfig, outside: []const u8, dir: std.Io.Dir) !void {
            const plain = try temporary(a, outside);
            defer a.free(plain);
            defer fsopen.deleteRelTreeBestEffort(std.testing.allocator, plain);

            var gen = try Generation.openWrite(a, io_h, jcfg);
            defer gen.deinit();
            const unfinished = try gen.makeTemp(a);
            defer a.free(unfinished);
            const want = try finishedName(a, unfinished);
            defer a.free(want);
            const slot = try gen.finishTemp(a, unfinished);
            defer a.free(slot);
            defer gen.discardTemp(std.testing.allocator, slot);
            const name = std.fs.path.basename(slot);
            try std.testing.expectEqualStrings(want, name);
            try std.testing.expectEqualStrings(std.fs.path.basename(unfinished)[".tmp-".len..], name["qpk-".len..]);

            const lookup = try makeTempDir(a, outside, "lookup-");
            defer a.free(lookup);
            defer fsopen.deleteRelTreeBestEffort(std.testing.allocator, lookup);
            const rel = try std.fmt.allocPrint(a, "hist/{s}", .{name});
            defer a.free(rel);
            _ = try dir.statFile(io_h, rel, .{});
        }
    }.body, .{ io, cfg, root, tmp.dir });
    try std.testing.expect(runs >= 2);
}

// #2036: a swap, crash recovery and `clean` never take a folder that is a qpk home.
test "error-path: refuseHomeContents, refuseHomeFolder, putBackIfHome, StorePlace.look, StorePlace.goBack" {
    const HomeGuardProject = struct {
        const Self = @This();
        tmp: std.testing.TmpDir,
        root: []const u8,
        root_dir: fsopen.Dir,

        fn init(a: Allocator) !Self {
            var tmp = std.testing.tmpDir(.{});
            errdefer tmp.cleanup();
            const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
            try tmp.dir.createDirPath(std.testing.io, ".qpk-history");
            return .{
                .tmp = tmp,
                .root = root,
                .root_dir = try fsopen.openDir(a, fsopen.CWD, root, .{ .source = .typed, .max_bytes = 0 }),
            };
        }

        fn deinit(self: *Self) void {
            self.root_dir.close();
            self.tmp.cleanup();
        }

        fn verify(_: Allocator, _: std.Io, _: []const u8, _: []const u8) !void {}
        fn verifyFails(_: Allocator, _: std.Io, _: []const u8, _: []const u8) !void {
            return error.HashMismatch;
        }

        fn config(self: *const Self) JournalConfig {
            return .{
                .anchor_fd = self.root_dir.fd,
                .anchor_path = self.root,
                .history_rel = ".qpk-history",
                .live_rel = ".quickpack",
                .marker_name = ".marker",
                .verify_fn = verify,
            };
        }

        fn write(self: *Self, a: Allocator, dir: []const u8, name: []const u8) !void {
            const io = std.testing.io;
            try self.tmp.dir.createDirPath(io, dir);
            try self.tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/{s}", .{ dir, name }), .data = "keep" });
        }

        fn has(self: *const Self, a: Allocator, path: []const u8) !bool {
            return (try fsopen.statAnyOptional(a, self.root_dir.fd, path, .{ .source = .project, .max_bytes = 0 })) != null;
        }

        fn stage(self: *Self, a: Allocator) ![:0]u8 {
            const dir = try temporary(a, try std.fmt.allocPrint(a, "{s}/.qpk-history", .{self.root}));
            try self.write(a, dir[self.root.len + 1 ..], ".marker");
            return dir;
        }

        fn publish(self: *Self, a: Allocator, hooks: PublishHooks) !Generation.PublishResult {
            var gen = try Generation.openWrite(a, std.testing.io, self.config());
            defer gen.deinit();
            return gen.publishWithHooks(try self.stage(a), .{ .replace = .{ .bytes = "keep" } }, hooks);
        }

        fn abort() anyerror!void {
            return error.Crash;
        }

        /// Another qpk makes its home in the old store, right after the swap moved it to `old`.
        fn makeHomeAfterSwap(old: []const u8, _: []const u8) anyerror!void {
            test_post_exchange_hook = null;
            var buf: [512]u8 = undefined;
            try std.Io.Dir.cwd().createDirPath(std.testing.io, try std.fmt.bufPrint(&buf, "{s}/store", .{old}));
        }

        fn makeHomeAfterSwapAndFail(old: []const u8, new: []const u8) anyerror!void {
            try makeHomeAfterSwap(old, new);
            return error.SyncFailed;
        }

        /// The one entry of the history folder that starts with `prefix`.
        fn inHistory(self: *const Self, a: Allocator, prefix: []const u8) ![]const u8 {
            var history = try fsopen.openDir(a, self.root_dir.fd, ".qpk-history", .{ .source = .project, .max_bytes = 0 });
            defer history.close();
            var it = try fsopen.iterate(a, history.fd);
            defer it.deinit();
            while (try it.next()) |ent| {
                if (std.mem.startsWith(u8, ent.name, prefix)) return std.fmt.allocPrint(a, ".qpk-history/{s}", .{ent.name});
            }
            return error.TestUnexpectedResult;
        }

        /// A project whose swap was killed right after the exchange: the old store is still in the history.
        fn crashAfterSwap(self: *Self, a: Allocator) !void {
            try self.write(a, ".quickpack", "old");
            const crashed = try self.publish(a, .{ .on_crash_exchanged = abort });
            try std.testing.expectEqual(Generation.Outcome.recovery_required, crashed.outcome);
        }

        fn recoveryOfGoodStore(self: *Self, a: Allocator) !void {
            try self.crashAfterSwap(a);
            try self.write(a, try std.fmt.allocPrint(a, "{s}/approvals", .{try self.inHistory(a, "qpk-")}), "token");
            try std.testing.expectError(error.QpkHomeInProject, Generation.recover(a, std.testing.io, self.config()));
            try std.testing.expect(try self.has(a, ".quickpack/approvals/token"));
            try std.testing.expect(try self.has(a, ".quickpack/old"));
            try std.testing.expect(!try self.has(a, ".qpk-history/pending"));
        }

        fn recoveryOfBadStore(self: *Self, a: Allocator) !void {
            try self.crashAfterSwap(a);
            var cfg = self.config();
            cfg.verify_fn = verifyFails;
            test_post_exchange_hook = makeHomeAfterSwap;
            defer test_post_exchange_hook = null;
            try std.testing.expectError(error.QpkHomeInProject, Generation.recover(a, std.testing.io, cfg));
            try std.testing.expect(try self.has(a, ".quickpack/store"));
        }

        fn recoveryStoppedBeforeItsLook(self: *Self, a: Allocator) !void {
            try self.crashAfterSwap(a);
            var cfg = self.config();
            cfg.verify_fn = verifyFails;
            // The swap back of a recovery that is killed right after it.
            const stage_dir = try self.inHistory(a, "qpk-");
            try fsopen.exchangeZ(
                try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ self.root, stage_dir }, 0),
                try std.fmt.allocPrintSentinel(a, "{s}/.quickpack", .{self.root}, 0),
            );
            try self.write(a, try std.fmt.allocPrint(a, "{s}/store", .{stage_dir}), "token");
            for (0..2) |_| try std.testing.expectError(error.QpkHomeInProject, Generation.recover(a, std.testing.io, cfg));
            try std.testing.expect(try self.has(a, ".quickpack/store"));
        }

        /// The rollback of a first install was killed after it moved the new store into the history.
        fn recoveryAfterAStoppedMoveBack(self: *Self, a: Allocator) !void {
            const stage_dir = try self.stage(a);
            {
                var gen = try Generation.openWrite(a, std.testing.io, self.config());
                defer gen.deinit();
                const crashed = gen.publishWithHooks(stage_dir, .{ .replace = .{ .bytes = "keep" } }, .{ .on_crash_exchanged = abort });
                try std.testing.expectEqual(Generation.Outcome.recovery_required, crashed.outcome);
            }
            try fsopen.renameAtZ(self.root_dir.fd, ".quickpack", fsopen.CWD, stage_dir);
            try self.write(a, try std.fmt.allocPrint(a, "{s}/approvals", .{stage_dir[self.root.len + 1 ..]}), "token");
            try std.testing.expectError(error.QpkHomeInProject, Generation.recover(a, std.testing.io, self.config()));
            try std.testing.expect(try self.has(a, ".quickpack/approvals/token"));
        }

        /// The home goes back at once, not only when the next command recovers.
        fn swapThatFailsLate(self: *Self, a: Allocator) !void {
            try self.write(a, ".quickpack", "old");
            test_post_exchange_hook = makeHomeAfterSwapAndFail;
            defer test_post_exchange_hook = null;
            const swap = try self.publish(a, .{});
            try std.testing.expectEqual(@as(?anyerror, error.QpkHomeInProject), swap.err);
            try std.testing.expectEqual(Generation.Outcome.not_started, swap.outcome);
            try std.testing.expect(try self.has(a, ".quickpack/store"));
            try std.testing.expect(!try self.has(a, ".qpk-history/pending"));
        }

        fn swapWithoutLockThatFailsLate(self: *Self, a: Allocator) !void {
            try self.write(a, ".quickpack", "old");
            var gen = try Generation.openWrite(a, std.testing.io, self.config());
            defer gen.deinit();
            test_post_exchange_hook = makeHomeAfterSwapAndFail;
            defer test_post_exchange_hook = null;
            const swap = gen.publishWithHooks(try self.stage(a), .{ .keep = null }, .{});
            try std.testing.expectEqual(@as(?anyerror, error.QpkHomeInProject), swap.err);
            try std.testing.expectEqual(Generation.Outcome.not_started, swap.outcome);
            try std.testing.expect(try self.has(a, ".quickpack/store"));
        }

        /// The look of a recovery fails for another reason than a home. Nothing moves, and the next recovery
        /// looks again. `at_swap`: qpk was killed after the swap, not before it.
        fn recoveryThatCannotLook(self: *Self, a: Allocator, at_swap: bool) !void {
            if (at_swap) try self.crashAfterSwap(a) else {
                try self.write(a, ".quickpack", "old");
                const crashed = try self.publish(a, .{ .on_crash_pending = abort });
                try std.testing.expectEqual(Generation.Outcome.not_started, crashed.outcome);
            }
            test_look_error = error.OutOfMemory;
            defer test_look_error = null;
            try std.testing.expectError(error.OutOfMemory, Generation.recover(a, std.testing.io, self.config()));
            try std.testing.expectEqual(!at_swap, try self.has(a, ".quickpack/old"));
            try std.testing.expect(try self.has(a, ".qpk-history/pending"));
            _ = try Generation.recover(a, std.testing.io, self.config());
            try std.testing.expectEqual(!at_swap, try self.has(a, ".quickpack/old"));
            try std.testing.expect(!try self.has(a, ".qpk-history/pending"));
        }

        fn recoveryBeforeTheSwapCannotLook(self: *Self, a: Allocator) !void {
            try self.recoveryThatCannotLook(a, false);
        }

        fn recoveryAfterTheSwapCannotLook(self: *Self, a: Allocator) !void {
            try self.recoveryThatCannotLook(a, true);
        }

        /// Somebody replaces the new store right after the swap, and the sync fails.
        fn replaceStoreAndFail(_: []const u8, live: []const u8) anyerror!void {
            test_post_exchange_hook = null;
            var buf: [512]u8 = undefined;
            const cwd = std.Io.Dir.cwd();
            const io = std.testing.io;
            try cwd.rename(live, cwd, try std.fmt.bufPrint(&buf, "{s}-taken", .{live}), io);
            try cwd.createDirPath(io, live);
            return error.SyncFailed;
        }

        fn unknownStoreAfterTheSwap(self: *Self, a: Allocator) !void {
            try self.write(a, ".quickpack", "old");
            var gen = try Generation.openWrite(a, std.testing.io, self.config());
            defer gen.deinit();
            test_post_exchange_hook = replaceStoreAndFail;
            defer test_post_exchange_hook = null;
            const swap = gen.publishWithHooks(try self.stage(a), .{ .keep = null }, .{});
            try std.testing.expectEqual(Generation.Outcome.recovery_required, swap.outcome);
        }

        /// `qpk clean` was killed after it moved the store aside and before the store became trash.
        fn keptStoreGoes(self: *Self, a: Allocator) !void {
            try self.write(a, ".qpk-history/kept-abcdef/libs/x", "file");
            try self.write(a, ".qpk-history/kept-fedcba/global", "token");
            try Generation.clearProject(a, std.testing.io, self.config());
            try std.testing.expect(try self.has(a, ".qpk-history/kept-fedcba/global/token"));
            try std.testing.expect(!try self.has(a, ".qpk-history/kept-abcdef"));
        }

        fn cleanLooksBeforeItChangesAnything(self: *Self, a: Allocator) !void {
            try self.crashAfterSwap(a);
            try self.write(a, ".quickpack/store", "token");
            try std.testing.expectError(error.QpkHomeInProject, Generation.clearProject(a, std.testing.io, self.config()));
            try std.testing.expect(try self.has(a, ".quickpack/store/token"));
            try std.testing.expect(try self.has(a, ".qpk-history/pending"));
            try std.testing.expect(try self.has(a, ".qpk-history/journal"));
        }

        fn deleteOnFullDisk(self: *Self, a: Allocator) !void {
            try self.write(a, ".quickpack/global", "token");
            try std.testing.expectError(error.QpkHomeInProject, deleteInPlace(a, self.root_dir.fd, ".quickpack", .store));
            try std.testing.expect(try self.has(a, ".quickpack/global/token"));
        }

        /// The folder cannot go back, here because its parent folder is gone. The next sweep must not delete it.
        fn moveBackFails(self: *Self, a: Allocator) !void {
            const io = std.testing.io;
            try self.write(a, ".quickpack/global", "token");
            var history = try fsopen.openDir(a, self.root_dir.fd, ".qpk-history", .{ .source = .project, .max_bytes = 0 });
            defer history.close();
            try self.tmp.dir.createDirPath(io, "gone");
            var gone = try fsopen.openDir(a, self.root_dir.fd, "gone", .{ .source = .project, .max_bytes = 0 });
            defer gone.close();
            try self.tmp.dir.deleteDir(io, "gone");

            const aside = try moveIntoHistory(a, self.root_dir.fd, ".quickpack", history.fd, KEPT_PREFIX);
            try std.testing.expectError(error.QpkHomeInProject, putBackIfHome(a, gone.fd, ".quickpack", history.fd, aside));
            _ = try sweepTrash(a, history.fd);
            try std.testing.expect(try self.has(a, try std.fmt.allocPrint(a, "{s}/global/token", .{try self.inHistory(a, "kept-")})));
        }
    };

    // Each way in which a home could still be lost after the first look, in a project of its own.
    {
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var wrong: usize = 0;
        for ([_]struct { name: []const u8, run: *const fn (*HomeGuardProject, Allocator) anyerror!void }{
            .{ .name = "recovery of a good store", .run = HomeGuardProject.recoveryOfGoodStore },
            .{ .name = "recovery of a bad store", .run = HomeGuardProject.recoveryOfBadStore },
            .{ .name = "recovery stopped before its look", .run = HomeGuardProject.recoveryStoppedBeforeItsLook },
            .{ .name = "recovery after a stopped move back", .run = HomeGuardProject.recoveryAfterAStoppedMoveBack },
            .{ .name = "swap that fails late", .run = HomeGuardProject.swapThatFailsLate },
            .{ .name = "swap without a lock that fails late", .run = HomeGuardProject.swapWithoutLockThatFailsLate },
            .{ .name = "recovery before the swap cannot look", .run = HomeGuardProject.recoveryBeforeTheSwapCannotLook },
            .{ .name = "recovery after the swap cannot look", .run = HomeGuardProject.recoveryAfterTheSwapCannotLook },
            .{ .name = "unknown store after the swap", .run = HomeGuardProject.unknownStoreAfterTheSwap },
            .{ .name = "a kept store without a home goes", .run = HomeGuardProject.keptStoreGoes },
            .{ .name = "clean looks before it changes anything", .run = HomeGuardProject.cleanLooksBeforeItChangesAnything },
            .{ .name = "delete on a full disk", .run = HomeGuardProject.deleteOnFullDisk },
            .{ .name = "the move back fails", .run = HomeGuardProject.moveBackFails },
        }) |case| {
            var project = try HomeGuardProject.init(a);
            defer project.deinit();
            case.run(&project, a) catch |err| {
                std.debug.print("{s}: {s}\n", .{ case.name, @errorName(err) });
                wrong += 1;
            };
        }
        try std.testing.expectEqual(@as(usize, 0), wrong);
    }

    // A swap and clean refuse a folder that holds what only a qpk home has.
    {
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        for ([_][]const u8{ "store", "global", "approvals" }) |name| {
            var project = try HomeGuardProject.init(a);
            defer project.deinit();
            const dir = try std.fmt.allocPrint(a, ".quickpack/{s}", .{name});
            const file = try std.fmt.allocPrint(a, "{s}/token", .{dir});
            try project.write(a, dir, "token");

            const swap = try project.publish(a, .{});
            try std.testing.expectEqual(@as(?anyerror, error.QpkHomeInProject), swap.err);
            try std.testing.expectEqual(Generation.Outcome.not_started, swap.outcome);
            try std.testing.expect(try project.has(a, file));

            try std.testing.expectError(error.QpkHomeInProject, Generation.clearProject(a, std.testing.io, project.config()));
            try std.testing.expect(try project.has(a, file));
        }
    }

    // A home that appears while the store is swapped comes back.
    {
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var project = try HomeGuardProject.init(a);
        defer project.deinit();
        try project.write(a, ".quickpack", "old");

        test_post_exchange_hook = HomeGuardProject.makeHomeAfterSwap;
        defer test_post_exchange_hook = null;
        const swap = try project.publish(a, .{});
        try std.testing.expectEqual(@as(?anyerror, error.QpkHomeInProject), swap.err);
        try std.testing.expectEqual(Generation.Outcome.not_started, swap.outcome);
        try std.testing.expect(try project.has(a, ".quickpack/store"));
        try std.testing.expect(try project.has(a, ".quickpack/old"));
        try std.testing.expect(!try project.has(a, ".qpk-history/pending"));
    }

    // Crash recovery does not put a home into the history.
    {
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var project = try HomeGuardProject.init(a);
        defer project.deinit();
        try project.write(a, ".quickpack", "old");
        const crashed = try project.publish(a, .{ .on_crash_exchanged = HomeGuardProject.abort });
        try std.testing.expectEqual(Generation.Outcome.recovery_required, crashed.outcome);

        try project.write(a, ".quickpack/approvals", "token");
        var cfg = project.config();
        cfg.verify_fn = HomeGuardProject.verifyFails;
        try std.testing.expectError(error.QpkHomeInProject, Generation.recover(a, std.testing.io, cfg));
        try std.testing.expect(try project.has(a, ".quickpack/approvals/token"));
    }

    // Clean puts a home back that appeared after the first look, and never over a new folder.
    {
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var project = try HomeGuardProject.init(a);
        defer project.deinit();
        var history = try fsopen.openDir(a, project.root_dir.fd, ".qpk-history", .{ .source = .project, .max_bytes = 0 });
        defer history.close();

        try project.write(a, ".quickpack/global", "token");
        const aside = try moveIntoHistory(a, project.root_dir.fd, ".quickpack", history.fd, KEPT_PREFIX);
        try std.testing.expectError(error.QpkHomeInProject, putBackIfHome(a, project.root_dir.fd, ".quickpack", history.fd, aside));
        try std.testing.expect(try project.has(a, ".quickpack/global/token"));

        // The old name is taken again before the folder can go back.
        const trashed = try moveIntoHistory(a, project.root_dir.fd, ".quickpack", history.fd, KEPT_PREFIX);
        try project.write(a, ".quickpack", "new");
        try std.testing.expectError(error.QpkHomeInProject, putBackIfHome(a, project.root_dir.fd, ".quickpack", history.fd, trashed));
        try std.testing.expect(try project.has(a, ".quickpack/new"));
        _ = try sweepTrash(a, history.fd);
        var kept: usize = 0;
        var it = try fsopen.iterate(a, history.fd);
        defer it.deinit();
        while (try it.next()) |ent| {
            if (!std.mem.startsWith(u8, ent.name, "kept-")) continue;
            try std.testing.expect(try project.has(a, try std.fmt.allocPrint(a, ".qpk-history/{s}/global/token", .{ent.name})));
            kept += 1;
        }
        try std.testing.expectEqual(@as(usize, 1), kept);

        // A history slot holds a folder `store` and may go.
        try project.write(a, "slot/store", ".qpk-lock");
        try trashSlot(a, project.root_dir.fd, "slot", history.fd);
        try std.testing.expect(!try project.has(a, "slot"));
    }

    // The home of this command, still empty: known by the folder itself, also from below.
    const qsgate = @import("qsgate");
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var project = try HomeGuardProject.init(a);
    defer project.deinit();
    try project.write(a, ".quickpack/libs", "file");
    const cwd = (try fsopen.canonicalPathBestEffort(a, ".")).?;
    for ([_][]const u8{ "", "/libs", "/not/made/yet" }) |below| {
        var cfg = project.config();
        cfg.home_env.quickpack_home = try std.fmt.allocPrint(a, "{s}/{s}/.quickpack{s}", .{ cwd, project.root, below });
        try std.testing.expectError(error.QpkHomeInProject, refuseHomeFolder(a, cfg, ".quickpack"));
    }
    try project.write(a, "other/libs", "file");
    const runs = try qsgate.run(struct {
        fn body(gate: Allocator, p: *HomeGuardProject) !void {
            var scratch = std.heap.ArenaAllocator.init(gate);
            defer scratch.deinit();
            const s = scratch.allocator();
            try refuseHomeFolder(s, p.config(), ".quickpack");
            try refuseHomeContents(s, p.root_dir.fd, ".quickpack", ".quickpack");
            try putBackIfHome(s, p.root_dir.fd, "unused", p.root_dir.fd, ".quickpack");
            const place: StorePlace = .{ .a = s, .cfg = p.config(), .history_fd = p.root_dir.fd, .stage_rel = ".quickpack", .stage = "unused", .live = "unused" };
            try place.look();

            const swapped: StorePlace = .{
                .a = s,
                .cfg = p.config(),
                .history_fd = p.root_dir.fd,
                .stage_rel = "other",
                .stage = try std.fmt.allocPrintSentinel(s, "{s}/other", .{p.root}, 0),
                .live = try std.fmt.allocPrintSentinel(s, "{s}/.quickpack", .{p.root}, 0),
            };
            // Without memory it does not know where the store is.
            swapped.goBack() catch |err| return if (err == error.RecoveryRequired) error.OutOfMemory else err;
        }
    }.body, .{&project});
    try std.testing.expect(runs >= 2);
}

test "error-path: checkSymlinkSlot, trashSlot, intoTrash, homeNameIn, isForgottenStore, trashForgottenStores, sweepTrash, Generation.clearProject" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(root);

    var root_dir = try fsopen.openDir(gpa, fsopen.CWD, root, .{ .source = .typed, .max_bytes = 0 });
    defer root_dir.close();

    // Direct error-path checks first:
    try tmp.dir.createDirPath(io, "not-a-link-dir");
    try std.testing.expectError(error.DestinationNotSymlink, checkSymlinkSlot(gpa, root_dir.fd, "not-a-link-dir"));
    try fsopen.createSymlinkAtZ(root_dir.fd, "not-a-link-dir", "sym-slot");
    try tmp.dir.createDirPath(io, "hist");
    var hist_dir = try fsopen.openDir(gpa, root_dir.fd, "hist", .{ .source = .project, .max_bytes = 0 });
    defer hist_dir.close();
    try std.testing.expectError(error.PathEscape, trashSlot(gpa, root_dir.fd, "sym-slot", hist_dir.fd));

    // EP-1 OOM sweep across checkSymlinkSlot, trashSlot, sweepTrash (and removeEntryRecursiveNoFollow), clearProject.
    const runs = try qsgate.run(struct {
        fn runAll(a: Allocator, io_h: std.Io, rdir_fd: fsopen.Fd, hdir_fd: fsopen.Fd, base_root: []const u8) !void {
            // 1. checkSymlinkSlot on missing entry
            try checkSymlinkSlot(a, rdir_fd, "absent-link");

            // 2. trashSlot + sweepTrash (with nested directory -> exercises removeEntryRecursiveNoFollow)
            {
                const slot_rel = "ep1-slot";
                var slot_d = try fsopen.makeDirBeneath(std.testing.allocator, rdir_fd, "ep1-slot/sub", .{
                    .source = .project,
                    .max_bytes = 0,
                });
                slot_d.close();
                defer {
                    _ = sweepTrash(std.testing.allocator, hdir_fd) catch {};
                    if (fsopen.statOptional(std.testing.allocator, rdir_fd, slot_rel, .{ .source = .project, .max_bytes = 0 }, .directory) catch null != null) {
                        trashSlot(std.testing.allocator, rdir_fd, slot_rel, hdir_fd) catch {};
                        _ = sweepTrash(std.testing.allocator, hdir_fd) catch {};
                    }
                }
                try trashSlot(a, rdir_fd, slot_rel, hdir_fd);
                _ = try sweepTrash(a, hdir_fd);

                // A store that a killed clean left. The rest of the sweep after an error is best effort.
                var kept_d = try fsopen.makeDirBeneath(std.testing.allocator, hdir_fd, "kept-aaaaaa/libs", .{ .source = .project, .max_bytes = 0 });
                kept_d.close();
                try std.testing.expect(try homeNameIn(a, hdir_fd, "kept-aaaaaa") == null);
                try std.testing.expect(try isForgottenStore(a, hdir_fd, "kept-aaaaaa"));
                try trashForgottenStores(a, hdir_fd);
                var more_d = try fsopen.makeDirBeneath(std.testing.allocator, hdir_fd, "kept-bbbbbb/libs", .{ .source = .project, .max_bytes = 0 });
                more_d.close();
                try intoTrash(a, hdir_fd, "kept-bbbbbb", hdir_fd, .store);
            }

            // 3. Generation.clearProject on a tiny project live dir
            {
                var ld = try fsopen.makeDirBeneath(std.testing.allocator, rdir_fd, "ep1-live", .{
                    .source = .project,
                    .max_bytes = 0,
                });
                ld.close();
                const Dummy = struct {
                    fn verify(_: Allocator, _: std.Io, _: []const u8, _: []const u8) !void {}
                };
                const cfg: JournalConfig = .{
                    .anchor_fd = rdir_fd,
                    .anchor_path = base_root,
                    .history_rel = "ep1-hist",
                    .live_rel = "ep1-live",
                    .marker_name = ".qpk-lock",
                    .verify_fn = Dummy.verify,
                };
                var held = try project_lock.acquireWrite(std.testing.allocator, cfg.anchor_fd, cfg.history_rel, cfg.history_rel);
                defer held.release();
                try Generation.clearProject(a, io_h, cfg);
            }
        }
    }.runAll, .{ io, root_dir.fd, hist_dir.fd, root });
    try std.testing.expect(runs >= 2);
}

test "error-path: Generation.writeManifestTracked, Generation.currentManifestAlloc, Generation.writeLockOnly, Generation.openWrite, Generation.openRead, Generation.recover" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_rel = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(root_rel);
    var root_dir = try fsopen.openDir(gpa, fsopen.CWD, root_rel, .{ .source = .typed, .max_bytes = 0 });
    defer root_dir.close();

    const Helpers = struct {
        fn verify(_: Allocator, _: std.Io, _: []const u8, _: []const u8) !void {}
    };
    const cfg: JournalConfig = .{
        .anchor_fd = root_dir.fd,
        .anchor_path = root_rel,
        .live_rel = ".quickpack",
        .history_rel = ".qpk-history",
        .marker_name = ".marker",
        .external_target = "quickpack.lock",
        .manifest_target = "quickpack.yaml",
        .verify_fn = Helpers.verify,
    };

    {
        var gen = try Generation.openWrite(gpa, io, cfg);
        defer gen.deinit();

        var renamed = false;
        try gen.writeManifestTracked("package:\n  name: demo\n  version: 0.1.0\n", &renamed);
        try std.testing.expect(renamed);

        gen.publish_state = .failed;
        try std.testing.expectError(
            error.PublishNotCommitted,
            gen.writeManifestTracked("package:\n  name: demo\n  version: 0.2.0\n", &renamed),
        );
        try std.testing.expect(!renamed);
    }

    const runs = try qsgate.run(struct {
        fn runWrite(a: Allocator, io_h: std.Io, jcfg: JournalConfig) !void {
            {
                var g = try Generation.openWrite(a, io_h, jcfg);
                defer g.deinit();
                var did_rename = false;
                try g.writeManifestTracked("package:\n  name: demo\n  version: 0.3.0\n", &did_rename);
                if (try g.currentManifestAlloc()) |text| a.free(text);
                try g.writeLockOnly("version: 5\nsections: {}\n");
            }
            {
                var gr = try Generation.openRead(a, io_h, jcfg);
                defer gr.deinit();
            }
            _ = try Generation.recover(a, io_h, jcfg);
        }
    }.runWrite, .{ io, cfg });
    try std.testing.expect(runs >= 2);
}
