// SPDX-License-Identifier: Apache-2.0
//! Single owner of per-project advisory kernel locking (`<history_rel>/.lock`) and
//! pending-journal detection shared by `activation.zig` (`qpk` CLI) and `lookup.zig`
//! (`quickpack_lookup` / `qsrv`).
//!
//! Leaf module: imports only `std` and `fsopen` so `quickpack_lookup` stays free of
//! network, git, build-tool, or store-mutating dependencies.
//!
//! Concurrency contract:
//! - Writers (`acquireWrite`): create `<history_rel>` (`.project`, no-follow) and
//!   `<history_rel>/.lock` (`0o600`), acquire `flock(LOCK_EX)` BEFORE `recoverTransaction`,
//!   record PID in `.lock`, and hold the lock until the command ends.
//! - Readers (`acquireRead`): NEVER create files or directories (ROFS-safe, preserves empty
//!   fresh `$QUICKPACK_HOME/global/`). If `<history_rel>/.lock` exists, open it
//!   `O_RDONLY | O_NOFOLLOW` and acquire `flock(LOCK_SH)`. After acquiring (or when `.lock`
//!   is absent), check `hasPendingRecovery`: if `pending` or `journal` exists, fail closed
//!   with `error.RecoveryRequired` without modifying any file.
//! - Unlocked-read race guard (`readScoped`): single owner of the full read protocol
//!   (`acquireRead` -> `hasPendingRecovery` -> `readFn` -> `lockAppeared` on both ok and
//!   error results -> one retry under `LOCK_SH`).

const command_text = @import("command_text.zig");
const std = @import("std");
const builtin = @import("builtin");
const fsopen = @import("fsopen");

const Allocator = std.mem.Allocator;

pub const LOCK_FILE_NAME = ".lock";
pub const DEFAULT_HISTORY_REL = ".qpk-history";

/// Test-only hook invoked inside `readScoped` on attempt 0 right after an unlocked read
/// finishes (ok or non-OOM error) and before `lockAppeared` is checked.
pub var test_after_unlocked_read_hook: ?*const fn (ctx: ?*anyopaque) void = null;
pub var test_after_unlocked_read_ctx: ?*anyopaque = null;

pub const LockError = error{
    OutOfMemory,
    PathEscape,
    IoFailed,
};

fn mapDirErr(err: fsopen.Error) LockError {
    return switch (err) {
        fsopen.Error.OutOfMemory => error.OutOfMemory,
        fsopen.Error.IsSymlink, fsopen.Error.PathEscape => error.PathEscape,
        else => error.IoFailed,
    };
}

/// Only a writer makes the folder and the lock file, so only it can meet a full disk.
const WriteLockError = LockError || error{NoSpace};

fn mapWriteErr(err: fsopen.Error) WriteLockError {
    return if (err == fsopen.Error.NoSpace) error.NoSpace else mapDirErr(err);
}

test "project_lock: a full disk keeps its name for a writer" {
    try std.testing.expectEqual(error.NoSpace, mapWriteErr(fsopen.Error.NoSpace));
    try std.testing.expectEqual(error.IoFailed, mapWriteErr(fsopen.Error.ReadOnlyFs));
}

/// Acquires an exclusive (`LOCK_EX`) project lock on `<history_rel>/.lock` under `anchor_fd`,
/// creating `<history_rel>` and `.lock` if needed (`.project`, no-follow).
/// Prints a waiting diagnostic naming the last writer PID when contended.
pub fn acquireWrite(
    allocator: Allocator,
    anchor_fd: fsopen.Fd,
    history_rel: []const u8,
    history_display: []const u8,
) WriteLockError!fsopen.FileLock {
    var hdir = fsopen.makeDirBeneath(allocator, anchor_fd, history_rel, .{
        .source = .project,
        .max_bytes = 0,
    }) catch |err| {
        if (err == fsopen.Error.OutOfMemory) return error.OutOfMemory;
        std.debug.print("qpk: cannot use '{s}' ({s})\n", .{ history_display, @errorName(err) });
        return mapWriteErr(err);
    };
    defer hdir.close();

    const fd = (fsopen.openLockFileAt(allocator, hdir.fd, LOCK_FILE_NAME, true) catch |err| {
        if (err == fsopen.Error.OutOfMemory) return error.OutOfMemory;
        std.debug.print("qpk: cannot open lock '{s}/{s}' ({s})\n", .{ history_display, LOCK_FILE_NAME, @errorName(err) });
        return mapWriteErr(err);
    }).?;
    errdefer _ = std.c.close(fd);

    const acquired_now = fsopen.flockTry(fd, true) catch |err| return mapDirErr(err);
    if (!acquired_now) {
        var pid_buf: [32]u8 = undefined;
        const holder = fsopen.preadPidLine(fd, &pid_buf);
        std.debug.print("qpk: waiting for project lock held by another qpk process (last writer pid {s}, or a download it started) ({s}/{s})...\n", .{
            holder,
            history_display,
            LOCK_FILE_NAME,
        });
        fsopen.flockBlocking(fd, true) catch |err| return mapDirErr(err);
    }

    fsopen.writePidLine(fd);
    return .{ .fd = fd };
}

/// Acquires a shared (`LOCK_SH`) project lock on `<history_rel>/.lock` if both `<history_rel>`
/// and `.lock` exist, opening `.lock` read-only (`O_RDONLY | O_NOFOLLOW`, ROFS-safe, zero file
/// creation). Returns `null` when `<history_rel>` or `.lock` does not exist yet.
/// Prints a waiting diagnostic naming the holder PID when contended.
pub fn acquireRead(
    allocator: Allocator,
    anchor_fd: fsopen.Fd,
    history_rel: []const u8,
    history_display: []const u8,
) LockError!?fsopen.FileLock {
    var hdir = (fsopen.openDirOptional(allocator, anchor_fd, history_rel, .{
        .source = .project,
        .max_bytes = 0,
    }) catch |err| {
        if (err == fsopen.Error.OutOfMemory) return error.OutOfMemory;
        std.debug.print("qpk: cannot use '{s}' ({s})\n", .{ history_display, @errorName(err) });
        return mapDirErr(err);
    }) orelse return null;
    defer hdir.close();

    const fd_opt = fsopen.openLockFileAt(allocator, hdir.fd, LOCK_FILE_NAME, false) catch |err| {
        if (err == fsopen.Error.OutOfMemory) return error.OutOfMemory;
        std.debug.print("qpk: cannot open lock '{s}/{s}' ({s})\n", .{ history_display, LOCK_FILE_NAME, @errorName(err) });
        return mapDirErr(err);
    };
    const fd = fd_opt orelse return null;
    errdefer _ = std.c.close(fd);

    const acquired_now = fsopen.flockTry(fd, false) catch |err| return mapDirErr(err);
    if (!acquired_now) {
        var pid_buf: [32]u8 = undefined;
        const holder = fsopen.preadPidLine(fd, &pid_buf);
        std.debug.print("qpk: waiting for project lock held by pid {s} (or a download it started) ({s}/{s})...\n", .{
            holder,
            history_display,
            LOCK_FILE_NAME,
        });
        fsopen.flockBlocking(fd, false) catch |err| return mapDirErr(err);
    }

    return .{ .fd = fd };
}

/// Returns true if `<history_rel>/.lock` currently exists (used by `readScoped` after an
/// unlocked read to detect whether a first writer appeared mid-read).
pub fn lockAppeared(
    allocator: Allocator,
    anchor_fd: fsopen.Fd,
    history_rel: []const u8,
) LockError!bool {
    var hdir = (fsopen.openDirOptional(allocator, anchor_fd, history_rel, .{
        .source = .project,
        .max_bytes = 0,
    }) catch |err| return mapDirErr(err)) orelse return false;
    defer hdir.close();

    return fsopen.existsNoFollowAt(allocator, hdir.fd, LOCK_FILE_NAME) catch |err| return mapDirErr(err);
}

/// Returns true if `<history_rel>/pending` or `<history_rel>/journal` exists (including
/// non-regular / symlink entries, so readers and writers both fail closed).
/// Returns `LockError` (`PathEscape` / `IoFailed` / `OutOfMemory`) if `<history_rel>` itself
/// is a symlink, non-directory, or unreadable; returns `false` only when `<history_rel>` is
/// absent or contains neither `pending` nor `journal`.
pub fn hasPendingRecovery(
    allocator: Allocator,
    anchor_fd: fsopen.Fd,
    history_rel: []const u8,
) LockError!bool {
    var hdir = (fsopen.openDirOptional(allocator, anchor_fd, history_rel, .{
        .source = .project,
        .max_bytes = 0,
    }) catch |err| return mapDirErr(err)) orelse return false;
    defer hdir.close();

    for ([_][]const u8{ "pending", "journal" }) |name| {
        const present = fsopen.existsNoFollowAt(allocator, hdir.fd, name) catch |err| return mapDirErr(err);
        if (present) return true;
    }
    return false;
}

/// Single owner of the read-only project lock protocol shared by `activation.zig` (`qpk`)
/// and `lookup.zig` (`quickpack_lookup` / `qsrv`):
/// 1. Acquires `LOCK_SH` when `<history_rel>/.lock` exists (ROFS-safe, zero file creation).
/// 2. Checks `hasPendingRecovery` unconditionally (even without `.lock` on pre-lock projects)
///    and returns `recovery_err` without mutating disk.
/// 3. Runs `readFn(ctx, allocator)`.
/// 4. If the read ran unlocked (`lock_opt == null`) on attempt 0, re-checks `lockAppeared` on
///    BOTH ok and non-OOM error results (a torn unlocked read can fail with StoreMissing /
///    NotInstalled / LockfileMissing). If `.lock` appeared mid-read, cleans up any ok value
///    via `deinitFn` and retries once under `LOCK_SH`.
/// 5. If `out_lock` is non-null, transfers the held `?fsopen.FileLock` into `out_lock.*` on
///    success; otherwise releases `LOCK_SH` before returning.
pub fn readScoped(
    comptime T: type,
    comptime E: type,
    allocator: Allocator,
    anchor_fd: fsopen.Fd,
    history_rel: []const u8,
    history_display: []const u8,
    out_lock: ?*?fsopen.FileLock,
    /// The command that repairs an interrupted transaction; null: the caller says it.
    repair: ?command_text.Text,
    ctx: anytype,
    comptime readFn: fn (@TypeOf(ctx), Allocator) E!T,
    comptime deinitFn: ?fn (*T, Allocator) void,
) E!T {
    if (out_lock) |slot| slot.* = null;
    var attempt: u8 = 0;
    while (attempt < 2) : (attempt += 1) {
        var lock_opt = try acquireRead(allocator, anchor_fd, history_rel, history_display);
        var transferred = false;
        defer if (!transferred) {
            if (lock_opt) |*l| l.release();
        };

        if (try hasPendingRecovery(allocator, anchor_fd, history_rel)) {
            if (repair) |command| {
                std.debug.print("qpk: interrupted transaction detected in '{s}'; run {f}\n", .{ history_display, command });
            } else {
                std.debug.print("qpk: interrupted transaction detected in '{s}'\n", .{history_display});
            }
            return error.RecoveryRequired;
        }

        if (readFn(ctx, allocator)) |ok_val| {
            var val = ok_val;
            errdefer if (deinitFn) |df| df(&val, allocator);
            if (lock_opt == null and attempt == 0) {
                if (builtin.is_test) {
                    if (test_after_unlocked_read_hook) |hook| hook(test_after_unlocked_read_ctx);
                }
                if (try lockAppeared(allocator, anchor_fd, history_rel)) {
                    if (deinitFn) |df| df(&val, allocator);
                    continue;
                }
            }
            if (out_lock) |slot| {
                slot.* = lock_opt;
                transferred = true;
            }
            return val;
        } else |err| {
            if (lock_opt == null and attempt == 0 and err != error.OutOfMemory) {
                if (builtin.is_test) {
                    if (test_after_unlocked_read_hook) |hook| hook(test_after_unlocked_read_ctx);
                }
                if (try lockAppeared(allocator, anchor_fd, history_rel)) continue;
            }
            return err;
        }
    }
    unreachable;
}

test "error-path: acquireWrite, acquireRead, lockAppeared, hasPendingRecovery, readScoped" {
    const qsgate = @import("qsgate");
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", std.testing.allocator);
    defer std.testing.allocator.free(root_abs);

    var root_dir = try fsopen.openDir(std.testing.allocator, fsopen.CWD, root_abs, .{
        .source = .typed,
        .max_bytes = 0,
    });
    defer root_dir.close();

    const runs_w = try qsgate.run(struct {
        fn runWrite(a: Allocator, fd: fsopen.Fd) !void {
            var lock = try acquireWrite(a, fd, DEFAULT_HISTORY_REL, DEFAULT_HISTORY_REL);
            lock.release();
        }
    }.runWrite, .{root_dir.fd});
    try std.testing.expect(runs_w >= 2);

    const runs_r = try qsgate.run(struct {
        const TestErr = LockError || error{RecoveryRequired};
        fn readAlloc(_: void, a: Allocator) TestErr![]u8 {
            return a.dupe(u8, "ok");
        }
        fn freeSlice(s: *[]u8, a: Allocator) void {
            a.free(s.*);
        }
        fn runRead(a: Allocator, fd: fsopen.Fd) !void {
            var lock_opt = try acquireRead(a, fd, DEFAULT_HISTORY_REL, DEFAULT_HISTORY_REL);
            if (lock_opt) |*l| l.release();
            _ = try lockAppeared(a, fd, DEFAULT_HISTORY_REL);
            _ = try hasPendingRecovery(a, fd, DEFAULT_HISTORY_REL);
            const got = try readScoped([]u8, TestErr, a, fd, DEFAULT_HISTORY_REL, DEFAULT_HISTORY_REL, null, null, {}, readAlloc, freeSlice);
            a.free(got);
        }
    }.runRead, .{root_dir.fd});
    try std.testing.expect(runs_r >= 2);
}
