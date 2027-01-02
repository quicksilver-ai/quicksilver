// SPDX-License-Identifier: Apache-2.0
//! Single owner of user command symlink linking/unlinking (`bin:` in `quickpack.yaml`)
//! in `QPK_INSTALL_DIR` / `$HOME/.local/bin`, per-package link ownership ledger
//! (`<global_dir>/.qpk-bin-links.tsv`), and dual-install detection (`qpk --version`).
//!
//! Safety invariants:
//! - Shared `QPK_INSTALL_DIR` rule with `scripts/install-qpk.sh`: relative paths are
//!   rejected with a clear message naming `QPK_INSTALL_DIR`; symlinked directories are
//!   resolved canonically for comparison.
//! - Per-package ownership ledger records `(package, command, canonical_bin_dir)` for
//!   every symlink created by `qpk`.
//! - Never overwrites a regular file, directory, user-created symlink (even if it points
//!   into `.quickpack/`), or a command owned by another package (`ForeignCommandExists`).
//! - Never deletes a symlink it did not create: reinstall and uninstall remove only
//!   names recorded for that package in the ledger (and still verify the slot is a
//!   managed symlink before unlinking).
//! - Pre-validates every `bin:` target and destination slot before mutating any symlink.
//! - Atomic symlink replacement via `fsopen.createUniqueSymlinkAt` + `fsopen.renameAtZ` + `fsopen.syncFd`.

const std = @import("std");
const fsopen = @import("fsopen");
const qsgate = @import("qsgate");
const command_text = @import("command_text.zig");
const dep_manifest = @import("dep_manifest.zig");
const home_env_mod = @import("home_env.zig");
const manifest = @import("manifest.zig");
const receipt = @import("receipt.zig");
const store = @import("store.zig");

const Allocator = std.mem.Allocator;

pub const LEDGER_FILE: []const u8 = ".qpk-bin-links.tsv";
/// A command link under this name is not finished; the rename to the command finishes it.
const TMP_LINK_PREFIX = ".qpk-bin-";
pub const DIRTY_MARKER_FILE: []const u8 = ".qpk-bins-dirty";
const LEDGER_MAX_BYTES: usize = 2 * 1024 * 1024;

/// The lock entry of a package whose commands qpk links. The entry says which manifest counts (#2061).
pub const RootBinTarget = *const manifest.LockEntry;

pub const ProgramError = error{
    OutOfMemory,
    InvalidBinEntry,
    BinTargetNotFound,
    BinTargetNotRegular,
    BinTargetNotExecutable,
    IoFailed,
    NoSpace,
};

pub const Error = ProgramError || error{
    InvalidHome,
    ForeignCommandExists,
};

pub const SyncResult = struct {
    linked: usize = 0,
    unlinked: usize = 0,
};

pub const DualInstallInfo = struct {
    script_path: []u8,
    brew_path: []u8,
    active_path: []u8,

    pub fn deinit(self: *DualInstallInfo, a: Allocator) void {
        a.free(self.script_path);
        a.free(self.brew_path);
        a.free(self.active_path);
    }
};

const LedgerEntry = struct {
    pkg_name: []u8,
    cmd_name: []u8,
    bin_dir: []u8,

    fn deinit(self: *LedgerEntry, a: Allocator) void {
        a.free(self.pkg_name);
        a.free(self.cmd_name);
        a.free(self.bin_dir);
    }
};

const Ledger = struct {
    entries: std.ArrayListUnmanaged(LedgerEntry) = .empty,

    fn deinit(self: *Ledger, a: Allocator) void {
        for (self.entries.items) |*e| e.deinit(a);
        self.entries.deinit(a);
    }

    fn ownerOf(self: *const Ledger, bin_dir: []const u8, cmd_name: []const u8) ?[]const u8 {
        for (self.entries.items) |e| {
            if (std.mem.eql(u8, e.bin_dir, bin_dir) and std.mem.eql(u8, e.cmd_name, cmd_name)) {
                return e.pkg_name;
            }
        }
        return null;
    }

    fn addEntry(self: *Ledger, a: Allocator, pkg_name: []const u8, cmd_name: []const u8, bin_dir: []const u8) Allocator.Error!void {
        const p = try a.dupe(u8, pkg_name);
        errdefer a.free(p);
        const c = try a.dupe(u8, cmd_name);
        errdefer a.free(c);
        const b = try a.dupe(u8, bin_dir);
        errdefer a.free(b);
        try self.entries.append(a, .{ .pkg_name = p, .cmd_name = c, .bin_dir = b });
    }
};

const BinAnchor = struct {
    bin_path: []u8,
    canon_bin_path: []u8,
    dir: fsopen.Dir,

    fn deinit(self: *BinAnchor, a: Allocator) void {
        self.dir.close();
        a.free(self.canon_bin_path);
        a.free(self.bin_path);
    }
};

fn mapFsErr(err: fsopen.Error, context_path: []const u8) error{ OutOfMemory, NoSpace, IoFailed } {
    if (err == fsopen.Error.OutOfMemory) return error.OutOfMemory;
    std.debug.print("qpk: failed to access '{s}' ({s})\n", .{ context_path, @errorName(err) });
    return if (err == fsopen.Error.NoSpace) error.NoSpace else error.IoFailed;
}

fn canonicalPathOrDup(a: Allocator, path: []const u8) Allocator.Error![]u8 {
    if (try fsopen.canonicalPathBestEffort(a, path)) |canon| {
        const trimmed = std.mem.trimEnd(u8, canon, "/");
        if (trimmed.len == 0) return canon;
        if (trimmed.len == canon.len) return canon;
        const out = try a.dupe(u8, trimmed);
        a.free(canon);
        return out;
    }
    const trimmed = std.mem.trimEnd(u8, path, "/");
    return try a.dupe(u8, if (trimmed.len == 0) "/" else trimmed);
}

/// The ledger and the shell start files hold this path in one line, so it cannot have a line break or a tab.
fn refuseControlBytes(path: []const u8) error{InvalidHome}!void {
    for (path) |c| if (std.ascii.isControl(c)) {
        std.debug.print("qpk: the command folder '{f}' has a line break or another control character in its path; set QPK_INSTALL_DIR to another folder\n", .{std.ascii.hexEscape(path, .lower)});
        return error.InvalidHome;
    };
}

/// Single-owner audited `.typed` anchor for the user command bin directory
/// (`QPK_INSTALL_DIR` or `$HOME/.local/bin`). Enforces the shared absolute-path rule.
/// - `link`: makes the folder if it is missing.
/// - `link_later`: a check before a change that will link there. Null if the folder is missing.
/// - `look`: the same for a command that only removes links, so it takes every path.
fn openBinDir(a: Allocator, home_env: home_env_mod.HomeEnv, use: enum { link, link_later, look }) Error!?BinAnchor {
    if (home_env.install_dir) |raw_dir| {
        if (raw_dir.len > 0 and !std.fs.path.isAbsolute(raw_dir)) {
            std.debug.print("qpk: QPK_INSTALL_DIR must be an absolute path (got '{s}')\n", .{raw_dir});
            return error.InvalidHome;
        }
    }
    const bin_path = home_env_mod.commandBinDir(a, home_env) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.HomeNotSet => {
            std.debug.print("qpk: HOME or QPK_INSTALL_DIR must be set to manage user command links\n", .{});
            return error.InvalidHome;
        },
    };
    errdefer a.free(bin_path);
    if (!std.fs.path.isAbsolute(bin_path)) {
        std.debug.print("qpk: command bin directory must be an absolute path (got '{s}')\n", .{bin_path});
        return error.InvalidHome;
    }
    if (use != .look) try refuseControlBytes(bin_path);

    if (use == .link) {
        var dir = fsopen.makeDirBeneath(a, fsopen.CWD, bin_path, .{
            .source = .typed,
            .max_bytes = 0,
        }) catch |err| return mapFsErr(err, bin_path);
        errdefer dir.close();
        const canon = try canonicalPathOrDup(a, bin_path);
        errdefer a.free(canon);
        try refuseControlBytes(canon);
        return .{ .bin_path = bin_path, .canon_bin_path = canon, .dir = dir };
    } else {
        const dir_opt = fsopen.openDirOptional(a, fsopen.CWD, bin_path, .{
            .source = .typed,
            .max_bytes = 0,
        }) catch |err| return mapFsErr(err, bin_path);
        if (dir_opt) |dir_val| {
            var dir = dir_val;
            errdefer dir.close();
            const canon = try canonicalPathOrDup(a, bin_path);
            errdefer a.free(canon);
            if (use != .look) try refuseControlBytes(canon);
            return .{ .bin_path = bin_path, .canon_bin_path = canon, .dir = dir };
        }
        a.free(bin_path);
        return null;
    }
}

fn loadLedgerAlloc(a: Allocator, global_dir: []const u8) Error!Ledger {
    var gdir = store.Dir.openPath(a, global_dir) catch |err| {
        std.debug.print("qpk: failed to open user package directory '{s}' ({s})\n", .{ global_dir, @errorName(err) });
        return error.IoFailed;
    };
    defer gdir.close();

    const bytes_opt = fsopen.readOptional(a, gdir.fd, LEDGER_FILE, .{
        .source = .project,
        .max_bytes = LEDGER_MAX_BYTES,
    }) catch |err| return mapFsErr(err, global_dir);
    const bytes = bytes_opt orelse return .{};
    defer a.free(bytes);
    return parseLedgerAlloc(a, bytes);
}

fn parseLedgerAlloc(a: Allocator, bytes: []const u8) Allocator.Error!Ledger {
    var ledger: Ledger = .{};
    errdefer ledger.deinit(a);
    var lines = std.mem.splitScalar(u8, bytes, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trimEnd(u8, raw, "\r");
        if (line.len == 0) continue;
        const t1 = std.mem.indexOfScalar(u8, line, '\t') orelse continue;
        const rest = line[t1 + 1 ..];
        const t2 = std.mem.indexOfScalar(u8, rest, '\t') orelse continue;
        const pkg = line[0..t1];
        const cmd = rest[0..t2];
        const bdir = rest[t2 + 1 ..];
        if (!manifest.isSafeName(pkg) or !manifest.isSafeName(cmd) or !std.fs.path.isAbsolute(bdir)) continue;
        try ledger.addEntry(a, pkg, cmd, bdir);
    }
    return ledger;
}

const LedgerCheck = struct {
    want: []const LedgerEntry,
    /// The lines of the text, as indexes into `want`.
    order: []const usize,

    pub fn verify(self: LedgerCheck, a: Allocator, text: []const u8) error{ OutOfMemory, LedgerReadsDifferently }!void {
        var got = try parseLedgerAlloc(a, text);
        defer got.deinit(a);
        if (got.entries.items.len != self.order.len) return error.LedgerReadsDifferently;
        for (self.order, got.entries.items) |i, e| {
            const w = self.want[i];
            if (!std.mem.eql(u8, w.pkg_name, e.pkg_name) or !std.mem.eql(u8, w.cmd_name, e.cmd_name) or !std.mem.eql(u8, w.bin_dir, e.bin_dir)) return error.LedgerReadsDifferently;
        }
    }
};

fn saveLedger(a: Allocator, global_dir: []const u8, ledger: *const Ledger) Error!void {
    var gdir = store.Dir.openPath(a, global_dir) catch |err| {
        std.debug.print("qpk: failed to open user package directory '{s}' ({s})\n", .{ global_dir, @errorName(err) });
        return error.IoFailed;
    };
    defer gdir.close();

    const order = try a.alloc(usize, ledger.entries.items.len);
    defer a.free(order);
    for (order, 0..) |*slot, i| slot.* = i;
    std.mem.sort(usize, order, ledger.entries.items, struct {
        fn lessThan(items: []const LedgerEntry, i: usize, j: usize) bool {
            const p = std.mem.order(u8, items[i].pkg_name, items[j].pkg_name);
            if (p != .eq) return p == .lt;
            const c = std.mem.order(u8, items[i].cmd_name, items[j].cmd_name);
            if (c != .eq) return c == .lt;
            return std.mem.order(u8, items[i].bin_dir, items[j].bin_dir) == .lt;
        }
    }.lessThan);

    var out: std.ArrayListUnmanaged(u8) = .empty;
    defer out.deinit(a);
    for (order) |idx| {
        const e = ledger.entries.items[idx];
        try out.appendSlice(a, e.pkg_name);
        try out.append(a, '\t');
        try out.appendSlice(a, e.cmd_name);
        try out.append(a, '\t');
        try out.appendSlice(a, e.bin_dir);
        try out.append(a, '\n');
    }

    fsopen.replaceVerifiedFile(a, gdir.fd, LEDGER_FILE, out.items, .{
        .source = .project,
        .max_bytes = LEDGER_MAX_BYTES,
    }, LedgerCheck{ .want = ledger.entries.items, .order = order }) catch |err| switch (err) {
        error.LedgerReadsDifferently => {
            std.debug.print("qpk: the list of command links in '{s}' would not be read back as it is meant, so it is not changed\n", .{global_dir});
            return error.IoFailed;
        },
        else => |e| return mapFsErr(e, global_dir),
    };
}

fn canonicalWithSlash(a: Allocator, path: []const u8) Allocator.Error!?[]u8 {
    const canon_opt = try fsopen.canonicalPathBestEffort(a, path);
    const canon = canon_opt orelse return null;
    defer a.free(canon);
    const trimmed = std.mem.trimEnd(u8, canon, "/");
    return try std.fmt.allocPrint(a, "{s}/", .{trimmed});
}

fn targetBelongsToPrefix(target: []const u8, logical_prefix: []const u8, canon_prefix: ?[]const u8) bool {
    if (std.mem.startsWith(u8, target, logical_prefix)) return true;
    if (canon_prefix) |cp| {
        if (std.mem.startsWith(u8, target, cp)) return true;
    }
    return false;
}

/// Removes the command `cmd_name` in the open folder `dir_path` if it is a link that still points
/// into this store. Anything that a user put in its place stays. Returns whether it was removed.
fn unlinkIfOurs(
    a: Allocator,
    dir_fd: fsopen.Fd,
    dir_path: []const u8,
    cmd_name: []const u8,
    store_prefix: []const u8,
    canon_store_prefix: ?[]const u8,
) Error!bool {
    const st_opt = fsopen.statAnyOptional(a, dir_fd, cmd_name, .{
        .source = .entry,
        .max_bytes = 0,
    }) catch |err| return mapFsErr(err, dir_path);
    const st = st_opt orelse return false;
    if (st.kind != .symlink) return false;
    const link_target = fsopen.readLinkAt(a, dir_fd, cmd_name) catch |err| return mapFsErr(err, dir_path);
    defer a.free(link_target);
    if (!targetBelongsToPrefix(link_target, store_prefix, canon_store_prefix)) return false;
    const name_z = try a.dupeSentinel(u8, cmd_name, 0);
    defer a.free(name_z);
    return fsopen.unlinkOptionalAtZ(dir_fd, name_z, false) catch |err| return mapFsErr(err, dir_path);
}

/// Kill point for tests. This file ships with `qsrv`, which has no `activation.zig`.
fn checkpoint(comptime point: []const u8) !void {
    const root = @import("root");
    if (@hasDecl(root, "inject")) try root.inject(point);
}

/// Removes the links into this store that a killed command made but did not rename to a command yet.
/// The caller holds the lock of this store, so no other command is making one now.
fn unlinkUnfinished(
    a: Allocator,
    dir_fd: fsopen.Fd,
    dir_path: []const u8,
    store_prefix: []const u8,
    canon_store_prefix: ?[]const u8,
) Error!void {
    var names: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (names.items) |n| a.free(n);
        names.deinit(a);
    }
    {
        var it = fsopen.iterate(a, dir_fd) catch |err| return mapFsErr(err, dir_path);
        defer it.deinit();
        while (it.next() catch |err| return mapFsErr(err, dir_path)) |entry| {
            if (!std.mem.startsWith(u8, entry.name, TMP_LINK_PREFIX)) continue;
            try names.ensureUnusedCapacity(a, 1);
            names.appendAssumeCapacity(try a.dupe(u8, entry.name));
        }
    }
    for (names.items) |name| _ = try unlinkIfOurs(a, dir_fd, dir_path, name, store_prefix, canon_store_prefix);
}

/// Opens a command folder that the ledger names. Null, with a note, if it is gone or cannot be opened.
fn openRecordedDir(a: Allocator, path: []const u8) Allocator.Error!?fsopen.Dir {
    var reason: []const u8 = "it does not exist";
    const dir = fsopen.openDirOptional(a, fsopen.CWD, path, .{ .source = .typed, .max_bytes = 0 }) catch |err| blk: {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        reason = @errorName(err);
        break :blk null;
    };
    if (dir == null) std.debug.print("qpk: note: cannot open {s}, where qpk made command links ({s})\n", .{ path, reason });
    return dir;
}

/// Goes through the folders of `ledger` other than `current`, where `QPK_INSTALL_DIR` pointed before.
/// Removes the links of the package `owner` (null: of every package), except a command that `keep`
/// gives to the same package. Adds to `next` every record that stays: also one whose link or folder
/// cannot be reached or changed, so that a later command can try again.
fn unlinkInOtherDirs(
    a: Allocator,
    global_dir: []const u8,
    ledger: *const Ledger,
    current: []const u8,
    owner: ?[]const u8,
    keep: ?*const std.StringHashMapUnmanaged([]const u8),
    store_prefix: []const u8,
    canon_store_prefix: ?[]const u8,
    next: *Ledger,
) Error!usize {
    var removed: usize = 0;
    const entries = ledger.entries.items;
    next_dir: for (entries, 0..) |first, i| {
        if (std.mem.eql(u8, first.bin_dir, current)) continue;
        for (entries[0..i]) |e| if (std.mem.eql(u8, e.bin_dir, first.bin_dir)) continue :next_dir;

        var dir: ?fsopen.Dir = null;
        defer if (dir) |*d| d.close();
        var tried = false;
        var left = false;
        var here: usize = 0;
        for (entries[i..]) |e| {
            if (!std.mem.eql(u8, e.bin_dir, first.bin_dir)) continue;
            const of_other = if (owner) |o| !std.mem.eql(u8, o, e.pkg_name) else false;
            const wanted = if (keep) |k| (if (k.get(e.cmd_name)) |o| std.mem.eql(u8, o, e.pkg_name) else false) else false;
            if (!of_other and !wanted) {
                if (!tried) dir = try openRecordedDir(a, first.bin_dir);
                tried = true;
                if (dir) |d| {
                    // qpk does not use this folder any more, so a problem in it must not stop the command.
                    const gone: ?bool = unlinkIfOurs(a, d.fd, first.bin_dir, e.cmd_name, store_prefix, canon_store_prefix) catch |err| blk: {
                        if (err == error.OutOfMemory) return error.OutOfMemory;
                        break :blk null;
                    };
                    if (gone) |was_ours| {
                        if (was_ours) here += 1;
                        continue;
                    }
                }
                left = true;
            }
            try next.addEntry(a, e.pkg_name, e.cmd_name, e.bin_dir);
        }
        if (left) std.debug.print("qpk: note: a later command tries again to remove the links that qpk made in {s}; if the folder is gone for good, delete its lines in {s}/{s}\n", .{ first.bin_dir, global_dir, LEDGER_FILE });
        if (here > 0) _ = fsopen.syncFd(dir.?.fd) catch |err| return mapFsErr(err, first.bin_dir);
        removed += here;
    }
    return removed;
}

/// Removes every recorded link of the package `owner` (null: of every package), in every folder.
fn unlinkRecorded(
    a: Allocator,
    home_env: home_env_mod.HomeEnv,
    global_dir: []const u8,
    ledger: *const Ledger,
    anchor_opt: ?*const BinAnchor,
    owner: ?[]const u8,
    store_prefix: []const u8,
    canon_store_prefix: ?[]const u8,
) Error!SyncResult {
    // Without the folder, its links are gone too, and only their records are left.
    const current = if (anchor_opt) |anchor| try a.dupe(u8, anchor.canon_bin_path) else blk: {
        const path = (try home_env_mod.commandBinDirOptional(a, home_env)) orelse break :blk try a.dupe(u8, "");
        defer a.free(path);
        break :blk try canonicalPathOrDup(a, path);
    };
    defer a.free(current);

    var next: Ledger = .{};
    defer next.deinit(a);
    const elsewhere = try unlinkInOtherDirs(a, global_dir, ledger, current, owner, null, store_prefix, canon_store_prefix, &next);
    var here: usize = 0;
    for (ledger.entries.items) |e| {
        if (!std.mem.eql(u8, e.bin_dir, current)) continue;
        if (owner) |o| if (!std.mem.eql(u8, o, e.pkg_name)) {
            try next.addEntry(a, e.pkg_name, e.cmd_name, e.bin_dir);
            continue;
        };
        const anchor = anchor_opt orelse continue;
        if (try unlinkIfOurs(a, anchor.dir.fd, anchor.bin_path, e.cmd_name, store_prefix, canon_store_prefix)) here += 1;
    }
    if (next.entries.items.len != ledger.entries.items.len) try saveLedger(a, global_dir, &next);
    if (here > 0) _ = fsopen.syncFd(anchor_opt.?.dir.fd) catch |err| return mapFsErr(err, anchor_opt.?.bin_path);
    return .{ .unlinked = here + elsewhere };
}

/// Removes only command symlinks recorded for `pkg_name` at `canon_bin_dir` in `ledger`
/// that are not in `keep_bins` (and still checks that each slot is a symlink pointing
/// inside `store_prefix` before unlinking so user-replaced files are never deleted).
fn removeRecordedStaleLinksForPackage(
    a: Allocator,
    anchor: *const BinAnchor,
    ledger: *const Ledger,
    pkg_name: []const u8,
    store_prefix: []const u8,
    canon_store_prefix: ?[]const u8,
    keep_bins: ?*const std.StringArrayHashMapUnmanaged([]u8),
) Error!usize {
    var removed: usize = 0;
    for (ledger.entries.items) |entry| {
        if (!std.mem.eql(u8, entry.pkg_name, pkg_name)) continue;
        if (!std.mem.eql(u8, entry.bin_dir, anchor.canon_bin_path)) continue;
        if (keep_bins) |kb| {
            if (kb.get(entry.cmd_name) != null) continue;
        }
        if (try unlinkIfOurs(a, anchor.dir.fd, anchor.bin_path, entry.cmd_name, store_prefix, canon_store_prefix)) removed += 1;
    }
    return removed;
}

/// Refuses a command of `bin:` whose program the package does not have, or that cannot run.
pub fn checkProgram(a: Allocator, pkg_fd: fsopen.Fd, pkg_root: []const u8, pkg_name: []const u8, cmd_name: []const u8, rel_target: []const u8) ProgramError!void {
    if (!manifest.isSafeName(cmd_name) or manifest.isReservedBinName(cmd_name) or !manifest.isSafeRelPath(rel_target)) {
        std.debug.print("qpk: invalid or reserved bin entry '{s}: {s}' in package '{s}'\n", .{ cmd_name, rel_target, pkg_name });
        return error.InvalidBinEntry;
    }

    const st_opt = fsopen.statOptional(a, pkg_fd, rel_target, .{
        .source = .project,
        .max_bytes = 0,
    }, .file) catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        fsopen.Error.NotRegular, fsopen.Error.IsSymlink => {
            std.debug.print("qpk: bin '{s}' target '{s}' in package '{s}' is not a regular file\n", .{ cmd_name, rel_target, pkg_name });
            return error.BinTargetNotRegular;
        },
        else => return mapFsErr(err, pkg_root),
    };
    const st = st_opt orelse {
        std.debug.print("qpk: bin '{s}' target '{s}' does not exist in package '{s}'\n", .{ cmd_name, rel_target, pkg_name });
        return error.BinTargetNotFound;
    };
    if ((st.mode & 0o111) == 0) {
        std.debug.print("qpk: bin '{s}' target '{s}' in package '{s}' is not executable\n", .{ cmd_name, rel_target, pkg_name });
        return error.BinTargetNotExecutable;
    }
}

test "error-path: checkProgram" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "tool", .data = "x", .flags = .{ .permissions = .fromMode(0o755) } });
    try tmp.dir.writeFile(io, .{ .sub_path = "text", .data = "x", .flags = .{ .permissions = .fromMode(0o644) } });
    try tmp.dir.createDirPath(io, "folder");
    const root = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root);
    var dir = try store.Dir.openPath(gpa, root);
    defer dir.close();
    for ([_]struct { []const u8, []const u8, Error }{
        .{ "tool", "absent", error.BinTargetNotFound },
        .{ "tool", "text", error.BinTargetNotExecutable },
        .{ "tool", "folder", error.BinTargetNotRegular },
        .{ "tool", "../tool", error.InvalidBinEntry },
        .{ "env", "tool", error.InvalidBinEntry },
    }) |case| try std.testing.expectError(case[2], checkProgram(gpa, dir.fd, root, "demo", case[0], case[1]));
    const runs = try qsgate.run(struct {
        fn body(a: Allocator, fd: fsopen.Fd, path: []const u8) !void {
            try checkProgram(a, fd, path, "demo", "tool", "tool");
        }
    }.body, .{ dir.fd, root });
    try std.testing.expect(runs >= 1);
}

fn validatePackageBinsInRoot(
    a: Allocator,
    anchor_opt: ?*const BinAnchor,
    ledger: *const Ledger,
    live_root_names: ?*const std.StringHashMapUnmanaged(void),
    store_prefix: []const u8,
    canon_store_prefix: ?[]const u8,
    pkg_root: []const u8,
    pkg_name: []const u8,
    pm: *const manifest.Manifest,
    batch_owners_opt: ?*std.StringHashMapUnmanaged([]const u8),
) Error!void {
    var pkg_dir = store.Dir.openPath(a, pkg_root) catch |err| switch (err) {
        error.PathEscape => return error.InvalidBinEntry,
        else => return error.BinTargetNotFound,
    };
    defer pkg_dir.close();

    var bit = pm.bin.iterator();
    while (bit.next()) |kv| {
        const cmd_name = kv.key_ptr.*;
        try checkProgram(a, pkg_dir.fd, pkg_root, pkg_name, cmd_name, kv.value_ptr.*);

        if (anchor_opt) |anchor| {
            const recorded_owner = ledger.ownerOf(anchor.canon_bin_path, cmd_name);
            if (recorded_owner) |owner| {
                const owner_still_live = if (live_root_names) |roots| roots.contains(owner) else true;
                if (!std.mem.eql(u8, owner, pkg_name) and owner_still_live) {
                    std.debug.print(
                        "qpk: refusing to link command '{s}' for package '{s}': already owned by package '{s}' at '{s}/{s}'\n",
                        .{ cmd_name, pkg_name, owner, anchor.bin_path, cmd_name },
                    );
                    return error.ForeignCommandExists;
                }
            }

            const existing_opt = fsopen.statAnyOptional(a, anchor.dir.fd, cmd_name, .{
                .source = .entry,
                .max_bytes = 0,
            }) catch |err| return mapFsErr(err, anchor.bin_path);
            if (existing_opt) |existing_st| {
                if (existing_st.kind != .symlink) {
                    std.debug.print(
                        "qpk: refusing to overwrite '{s}/{s}': file is not managed by qpk\n",
                        .{ anchor.bin_path, cmd_name },
                    );
                    return error.ForeignCommandExists;
                }
                const existing_target = fsopen.readLinkAt(a, anchor.dir.fd, cmd_name) catch |err| return mapFsErr(err, anchor.bin_path);
                defer a.free(existing_target);
                if (!targetBelongsToPrefix(existing_target, store_prefix, canon_store_prefix)) {
                    std.debug.print(
                        "qpk: refusing to overwrite '{s}/{s}': symlink points outside qpk store ('{s}')\n",
                        .{ anchor.bin_path, cmd_name, existing_target },
                    );
                    return error.ForeignCommandExists;
                }
                if (recorded_owner == null) {
                    std.debug.print(
                        "qpk: refusing to overwrite '{s}/{s}': symlink is not recorded as owned by package '{s}'\n",
                        .{ anchor.bin_path, cmd_name, pkg_name },
                    );
                    return error.ForeignCommandExists;
                }
            }
        }

        if (batch_owners_opt) |batch_owners| {
            if (batch_owners.get(cmd_name)) |prev_pkg| {
                if (!std.mem.eql(u8, prev_pkg, pkg_name)) {
                    std.debug.print(
                        "qpk: refusing to link command '{s}' for package '{s}': also declared by package '{s}' in the same install\n",
                        .{ cmd_name, pkg_name, prev_pkg },
                    );
                    return error.ForeignCommandExists;
                }
            }
        }

        if (batch_owners_opt) |batch_owners| {
            if (!batch_owners.contains(cmd_name)) {
                const key = try a.dupe(u8, cmd_name);
                errdefer a.free(key);
                const owner = try a.dupe(u8, pkg_name);
                errdefer a.free(owner);
                try batch_owners.put(a, key, owner);
            }
        }
    }
}

/// Synchronizes user-global command symlinks in `QPK_INSTALL_DIR` / `$HOME/.local/bin`
/// for a single installed package under `<global_dir>/.quickpack/<kind>/<pkg_name>/`.
///
/// Fails closed with `error.ForeignCommandExists` before mutating anything if any declared
/// command name is owned by another package in the ledger, or already exists on disk
/// without a ledger record owned by `pkg_name`.
pub fn syncPackageBins(
    a: Allocator,
    home_env: home_env_mod.HomeEnv,
    global_dir: []const u8,
    pkg_kind: manifest.DepKind,
    pkg_name: []const u8,
    pkg_manifest_opt: ?*const manifest.Manifest,
) Error!SyncResult {
    const store_root = try store.storeRootPath(a, global_dir);
    defer a.free(store_root);
    const store_prefix = try std.fmt.allocPrint(a, "{s}/", .{store_root});
    defer a.free(store_prefix);
    const canon_store_prefix = try canonicalWithSlash(a, store_root);
    defer if (canon_store_prefix) |p| a.free(p);

    const pkg_root = try store.packagePathInProject(a, global_dir, pkg_kind, pkg_name);
    defer a.free(pkg_root);
    const pkg_prefix = try std.fmt.allocPrint(a, "{s}/", .{pkg_root});
    defer a.free(pkg_prefix);

    const has_bins = if (pkg_manifest_opt) |pm| pm.bin.count() > 0 else false;
    var anchor_opt = try openBinDir(a, home_env, if (has_bins) .link else .look);
    defer if (anchor_opt) |*anc| anc.deinit(a);

    var ledger = try loadLedgerAlloc(a, global_dir);
    defer ledger.deinit(a);

    if (!has_bins) {
        const here = if (anchor_opt) |*anc| anc else null;
        return unlinkRecorded(a, home_env, global_dir, &ledger, here, pkg_name, store_prefix, canon_store_prefix);
    }

    const anchor = anchor_opt.?;
    const pm = pkg_manifest_opt.?;

    // Phase 1: Validate every declared bin target, ownership record, and destination before mutating anything.
    try validatePackageBinsInRoot(a, &anchor, &ledger, null, store_prefix, canon_store_prefix, pkg_root, pkg_name, pm, null);

    // Phase 2: Pre-record union ownership (existing + new) in the ledger BEFORE mutating
    // symlinks so any mid-link crash or OOM leaves every created symlink owned by `pkg_name`
    // and cleanly retryable or removable.
    {
        var pre_ledger: Ledger = .{};
        defer pre_ledger.deinit(a);
        for (ledger.entries.items) |e| {
            try pre_ledger.addEntry(a, e.pkg_name, e.cmd_name, e.bin_dir);
        }
        var bit_pre = pm.bin.iterator();
        while (bit_pre.next()) |kv| {
            if (pre_ledger.ownerOf(anchor.canon_bin_path, kv.key_ptr.*) == null) {
                try pre_ledger.addEntry(a, pkg_name, kv.key_ptr.*, anchor.canon_bin_path);
            }
        }
        try saveLedger(a, global_dir, &pre_ledger);
    }

    // Phase 3: Atomically replace every declared command symlink.
    var linked: usize = 0;
    var bit2 = pm.bin.iterator();
    while (bit2.next()) |kv| {
        const cmd_name = kv.key_ptr.*;
        const rel_target = kv.value_ptr.*;
        const target_path = try std.fmt.allocPrint(a, "{s}{s}", .{ pkg_prefix, rel_target });
        defer a.free(target_path);

        const tmp_link = fsopen.createUniqueSymlinkAt(a, anchor.dir.fd, TMP_LINK_PREFIX, target_path) catch |err| return mapFsErr(err, anchor.bin_path);
        defer a.free(tmp_link);

        const cmd_name_z = try a.dupeSentinel(u8, cmd_name, 0);
        defer a.free(cmd_name_z);
        fsopen.renameAtZ(anchor.dir.fd, tmp_link, anchor.dir.fd, cmd_name_z) catch |err| {
            _ = fsopen.unlinkOptionalAtZ(anchor.dir.fd, tmp_link, false) catch return mapFsErr(err, anchor.bin_path);
            return mapFsErr(err, anchor.bin_path);
        };
        linked += 1;
        std.debug.print("qpk: linked command '{s}' -> {s}/{s}\n", .{ cmd_name, anchor.bin_path, cmd_name });
    }

    // Phase 4: Remove any stale symlinks previously recorded for this package.
    const unlinked = try removeRecordedStaleLinksForPackage(
        a,
        &anchor,
        &ledger,
        pkg_name,
        store_prefix,
        canon_store_prefix,
        &pm.bin,
    );

    // Phase 5: Persist final per-package ledger atomically.
    var next_ledger: Ledger = .{};
    defer next_ledger.deinit(a);
    for (ledger.entries.items) |e| {
        if (std.mem.eql(u8, e.pkg_name, pkg_name) and std.mem.eql(u8, e.bin_dir, anchor.canon_bin_path)) continue;
        try next_ledger.addEntry(a, e.pkg_name, e.cmd_name, e.bin_dir);
    }
    var bit3 = pm.bin.iterator();
    while (bit3.next()) |kv| {
        try next_ledger.addEntry(a, pkg_name, kv.key_ptr.*, anchor.canon_bin_path);
    }
    try saveLedger(a, global_dir, &next_ledger);

    if (linked > 0 or unlinked > 0) {
        _ = fsopen.syncFd(anchor.dir.fd) catch |err| return mapFsErr(err, anchor.bin_path);
    }
    return .{ .linked = linked, .unlinked = unlinked };
}

pub fn shSingleQuoteAlloc(a: Allocator, s: []const u8) Allocator.Error![]u8 {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(a);
    try out.append(a, '\'');
    for (s) |c| {
        if (c == '\'') {
            try out.appendSlice(a, "'\\''");
        } else {
            try out.append(a, c);
        }
    }
    try out.append(a, '\'');
    return out.toOwnedSlice(a);
}

fn shDoubleQuoteInnerAlloc(a: Allocator, s: []const u8) Allocator.Error![]u8 {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(a);
    for (s) |c| {
        if (c == '\\' or c == '"' or c == '$' or c == '`') {
            try out.append(a, '\\');
        }
        try out.append(a, c);
    }
    return out.toOwnedSlice(a);
}

fn fishSingleQuoteAlloc(a: Allocator, s: []const u8) Allocator.Error![]u8 {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(a);
    try out.append(a, '\'');
    for (s) |c| {
        if (c == '\\' or c == '\'') {
            try out.append(a, '\\');
        }
        try out.append(a, c);
    }
    try out.append(a, '\'');
    return out.toOwnedSlice(a);
}

fn binDirIsOnPath(a: Allocator, canon_bin_dir: []const u8, path_env: []const u8) Allocator.Error!bool {
    var it = std.mem.splitScalar(u8, path_env, ':');
    while (it.next()) |raw| {
        if (raw.len == 0) continue;
        const cand_canon = try canonicalPathOrDup(a, raw);
        defer a.free(cand_canon);
        if (std.mem.eql(u8, cand_canon, canon_bin_dir)) return true;
    }
    return false;
}

const RcUpdateStatus = enum {
    updated,
    unchanged,
    refused_nonregular,
    readonly,
    no_space,
};

const RcError = Error || error{ ReadOnlyRc, NoSpaceRc };

/// Single post-commit non-fatal boundary (#1628, #1809): once an install is committed,
/// only `OutOfMemory` may propagate out of optional PATH/env/start-file helpers; every
/// filesystem error maps to a non-fatal status so committed installs and `quickpack.yaml`
/// updates never abort.
fn mapRcFsErr(err: fsopen.Error, path: []const u8) RcError {
    _ = path;
    if (err == fsopen.Error.OutOfMemory) return error.OutOfMemory;
    if (err == fsopen.Error.NoSpace) return error.NoSpaceRc;
    return error.ReadOnlyRc;
}

/// Single owner converting `ReadOnlyRc` / `NoSpaceRc` into non-fatal `RcUpdateStatus`
/// while propagating all other errors unchanged (#1628).
fn unwrapOptionalRc(res: RcError!RcUpdateStatus) Error!RcUpdateStatus {
    return res catch |err| switch (err) {
        error.ReadOnlyRc => .readonly,
        error.NoSpaceRc => .no_space,
        error.OutOfMemory => error.OutOfMemory,
        error.InvalidHome => error.InvalidHome,
        error.InvalidBinEntry => error.InvalidBinEntry,
        error.BinTargetNotFound => error.BinTargetNotFound,
        error.BinTargetNotRegular => error.BinTargetNotRegular,
        error.BinTargetNotExecutable => error.BinTargetNotExecutable,
        error.ForeignCommandExists => error.ForeignCommandExists,
        error.IoFailed => error.IoFailed,
        error.NoSpace => error.NoSpace,
    };
}

fn ensureOptionalEnvFileImpl(
    a: Allocator,
    dir_fd: fsopen.Fd,
    dir_path: []const u8,
    file_name: []const u8,
    contents: []const u8,
) RcError!RcUpdateStatus {
    const existing = fsopen.statAnyOptional(a, dir_fd, file_name, .{
        .source = .entry,
        .max_bytes = 0,
    }) catch |err| return mapRcFsErr(err, dir_path);
    if (existing) |st| {
        if (st.kind != .file) return .refused_nonregular;
        if (st.size == contents.len) {
            const raw = fsopen.readOptional(a, dir_fd, file_name, .{
                .source = .project,
                .max_bytes = contents.len,
            }) catch |err| return mapRcFsErr(err, dir_path);
            if (raw) |bytes| {
                defer a.free(bytes);
                if (std.mem.eql(u8, bytes, contents)) return .unchanged;
            }
        }
    }
    fsopen.replaceFile(a, dir_fd, file_name, contents, .{
        .source = .project,
        .max_bytes = 0,
    }) catch |err| return mapRcFsErr(err, dir_path);
    return .updated;
}

fn ensureOptionalEnvFile(
    a: Allocator,
    dir_fd: fsopen.Fd,
    dir_path: []const u8,
    file_name: []const u8,
    contents: []const u8,
) Error!RcUpdateStatus {
    return unwrapOptionalRc(ensureOptionalEnvFileImpl(a, dir_fd, dir_path, file_name, contents));
}

/// Adds `line` to `file_name` in `home` only when that file exists.
fn ensureLineInExistingRcFileImpl(
    a: Allocator,
    home: []const u8,
    file_name: []const u8,
    line: []const u8,
    actual_path_out: ?*?[]u8,
) RcError!RcUpdateStatus {
    const path = try std.fmt.allocPrint(a, "{s}/{s}", .{ std.mem.trimEnd(u8, home, "/"), file_name });
    defer a.free(path);
    const st = fsopen.statAnyOptional(a, fsopen.CWD, path, .{ .source = .typed, .max_bytes = 0 }) catch |err| {
        // `home` cannot be opened: look the file up by name, so that a missing file gets no note.
        const found = fsopen.canonicalPathOptional(a, path) catch |e| return mapRcFsErr(e, home);
        defer if (found) |f| a.free(f);
        return if (found == null) .unchanged else mapRcFsErr(err, home);
    };
    if (st == null) return .unchanged;
    return ensureLineInRcFileImpl(a, home, file_name, line, actual_path_out);
}

fn reportRcStatus(dir_prefix: []const u8, file_name: []const u8, actual_path: ?[]const u8, st: RcUpdateStatus, manual_cmd: []const u8) void {
    const clean_dir = std.mem.trimEnd(u8, dir_prefix, "/");
    switch (st) {
        .updated => {
            if (actual_path) |ap| {
                std.debug.print("qpk: updated shell profile: {s}\n", .{ap});
            } else {
                std.debug.print("qpk: updated shell profile: {s}/{s}\n", .{ clean_dir, file_name });
            }
        },
        .unchanged, .refused_nonregular => {},
        .readonly => std.debug.print("qpk: note: skipped read-only shell profile {s}/{s}; add manually: {s}\n", .{ clean_dir, file_name, manual_cmd }),
        .no_space => std.debug.print("qpk: note: skipped shell profile {s}/{s} (no space left on device); add manually: {s}\n", .{ clean_dir, file_name, manual_cmd }),
    }
}

fn ensureLineInRcFileImpl(
    a: Allocator,
    parent_dir_path: []const u8,
    file_name: []const u8,
    line: []const u8,
    actual_path_out: ?*?[]u8,
) RcError!RcUpdateStatus {
    var cur_dir_path: []const u8 = parent_dir_path;
    var cur_leaf: []const u8 = file_name;
    var target_canon_opt: ?[]u8 = null;
    defer if (target_canon_opt) |tc| a.free(tc);
    var followed = false;
    const caller_uid: u32 = @intCast(std.c.geteuid());

    while (true) {
        if (cur_dir_path.len == 0 or !std.fs.path.isAbsolute(cur_dir_path)) return error.ReadOnlyRc;
        var pdir = fsopen.makeDirBeneath(a, fsopen.CWD, cur_dir_path, .{
            .source = .typed,
            .max_bytes = 0,
        }) catch |err| return mapRcFsErr(err, cur_dir_path);
        defer pdir.close();

        const st_any = fsopen.statAnyOptional(a, pdir.fd, cur_leaf, .{
            .source = .entry,
            .max_bytes = 0,
        }) catch |err| return mapRcFsErr(err, cur_dir_path);
        if (st_any) |st| {
            if (st.kind == .symlink and !followed) {
                const full_path = try std.fmt.allocPrint(a, "{s}/{s}", .{ std.mem.trimEnd(u8, cur_dir_path, "/"), cur_leaf });
                defer a.free(full_path);
                const canon_opt = fsopen.canonicalPathOptional(a, full_path) catch |err| return mapRcFsErr(err, cur_dir_path);
                const canon = canon_opt orelse return error.ReadOnlyRc;
                target_canon_opt = canon;
                const t_parent = std.fs.path.dirname(canon) orelse return error.ReadOnlyRc;
                const t_leaf = std.fs.path.basename(canon);
                if (t_leaf.len == 0) return error.ReadOnlyRc;
                cur_dir_path = t_parent;
                cur_leaf = t_leaf;
                followed = true;
                continue;
            }
            if (st.kind != .file) return error.ReadOnlyRc;
            if (st.uid != caller_uid) return error.ReadOnlyRc;
        } else if (followed) {
            return error.ReadOnlyRc;
        }

        const existing_opt = fsopen.readOptional(a, pdir.fd, cur_leaf, .{
            .source = .project,
            .max_bytes = 512 * 1024,
        }) catch |err| return mapRcFsErr(err, cur_dir_path);
        defer if (existing_opt) |ex| a.free(ex);

        if (existing_opt) |existing| {
            var lines = std.mem.splitScalar(u8, existing, '\n');
            while (lines.next()) |raw_l| {
                const trimmed = std.mem.trim(u8, raw_l, " \t\r");
                if (std.mem.eql(u8, trimmed, line)) return .unchanged;
            }
            const st_opt = fsopen.statOptional(a, pdir.fd, cur_leaf, .{
                .source = .project,
                .max_bytes = 0,
            }, .file) catch |err| return mapRcFsErr(err, cur_dir_path);
            if (st_opt) |st| {
                if ((st.mode & 0o222) == 0 or st.uid != caller_uid) return error.ReadOnlyRc;
            }
            const needs_nl = existing.len > 0 and existing[existing.len - 1] != '\n';
            const next_bytes = if (needs_nl)
                try std.fmt.allocPrint(a, "{s}\n{s}\n", .{ existing, line })
            else
                try std.fmt.allocPrint(a, "{s}{s}\n", .{ existing, line });
            defer a.free(next_bytes);
            fsopen.replaceFile(a, pdir.fd, cur_leaf, next_bytes, .{
                .source = .project,
                .max_bytes = 0,
            }) catch |err| return mapRcFsErr(err, cur_dir_path);
            if (followed) {
                if (actual_path_out) |out_slot| {
                    out_slot.* = target_canon_opt;
                    target_canon_opt = null;
                }
            }
            return .updated;
        }

        const fresh = try std.fmt.allocPrint(a, "{s}\n", .{line});
        defer a.free(fresh);
        fsopen.replaceFile(a, pdir.fd, cur_leaf, fresh, .{
            .source = .project,
            .max_bytes = 0,
        }) catch |err| return mapRcFsErr(err, cur_dir_path);
        return .updated;
    }
}

fn ensureLineInRcFile(
    a: Allocator,
    parent_dir_path: []const u8,
    file_name: []const u8,
    line: []const u8,
    actual_path_out: ?*?[]u8,
) Error!RcUpdateStatus {
    return unwrapOptionalRc(ensureLineInRcFileImpl(a, parent_dir_path, file_name, line, actual_path_out));
}

/// Ensures `QPK_INSTALL_DIR` / `$HOME/.local/bin` is wired into the user's shell PATH
/// using Quickpack-owned `qpk-env` / `qpk-env.fish` files and idempotent start-file lines
/// matching `scripts/install-qpk.sh` (#1550, #1819). Any existing `env` / `env.fish` owned
/// by other tools (such as uv) is never read or modified. Honors `--no-modify-path` and
/// `QPK_NO_MODIFY_PATH`.
pub fn ensureBinDirOnPath(
    a: Allocator,
    home_env: home_env_mod.HomeEnv,
    cli_no_modify_path: bool,
) Error!void {
    const user_path = home_env.path orelse return;
    var anchor = (try openBinDir(a, home_env, .link)) orelse return;
    defer anchor.deinit(a);

    const home_opt: ?[]const u8 = if (home_env.home) |h|
        if (h.len > 0 and std.fs.path.isAbsolute(h)) h else null
    else
        null;
    const is_default_bin = if (home_opt) |h| blk_def: {
        const default_bin_raw = try std.fmt.allocPrint(a, "{s}/.local/bin", .{std.mem.trimEnd(u8, h, "/")});
        defer a.free(default_bin_raw);
        const default_bin_canon = try canonicalPathOrDup(a, default_bin_raw);
        defer a.free(default_bin_canon);
        break :blk_def std.mem.eql(u8, anchor.canon_bin_path, default_bin_canon);
    } else false;

    const sh_q = try shSingleQuoteAlloc(a, anchor.canon_bin_path);
    defer a.free(sh_q);
    const posix_manual_cmd = try std.fmt.allocPrint(a, "export PATH={s}${{PATH:+:$PATH}}", .{sh_q});
    defer a.free(posix_manual_cmd);

    const fish_q = try fishSingleQuoteAlloc(a, anchor.canon_bin_path);
    defer a.free(fish_q);
    const fish_manual_cmd = try std.fmt.allocPrint(a, "set -gx PATH {s} $PATH", .{fish_q});
    defer a.free(fish_manual_cmd);

    // Quickpack owns `qpk-env` and `qpk-env.fish`: write them exactly and replace when
    // content differs; refuse symlinks/non-regular files with a non-fatal note. Never touch
    // foreign `env` / `env.fish` files. Optional PATH writes never abort a committed install (#1628).
    var posix_env_ok = true;
    {
        const posix_env = try std.fmt.allocPrint(
            a,
            \\#!/bin/sh
            \\# Add Quickpack bin directory to PATH if not already present.
            \\case ":${{PATH:-}}:" in
            \\    *:{s}:*)
            \\        ;;
            \\    *)
            \\        export PATH={s}${{PATH:+:$PATH}}
            \\        ;;
            \\esac
            \\
        ,
            .{ sh_q, sh_q },
        );
        defer a.free(posix_env);
        const env_st = try ensureOptionalEnvFile(a, anchor.dir.fd, anchor.bin_path, "qpk-env", posix_env);
        if (env_st == .refused_nonregular) {
            posix_env_ok = false;
            std.debug.print(
                "qpk: note: refused to overwrite non-regular file {s}/qpk-env; add manually: {s}\n",
                .{ anchor.bin_path, posix_manual_cmd },
            );
        } else if (env_st == .readonly or env_st == .no_space) {
            posix_env_ok = false;
            std.debug.print(
                "qpk: note: skipped writing {s}/qpk-env ({s}); add manually: {s}\n",
                .{ anchor.bin_path, if (env_st == .readonly) "read-only" else "no space left on device", posix_manual_cmd },
            );
        }
    }

    var fish_env_ok = true;
    {
        const fish_env = try std.fmt.allocPrint(
            a,
            \\# Add Quickpack bin directory to PATH if not already present.
            \\if not contains -- {s} $PATH
            \\    set -gx PATH {s} $PATH
            \\end
            \\
        ,
            .{ fish_q, fish_q },
        );
        defer a.free(fish_env);
        const fish_st = try ensureOptionalEnvFile(a, anchor.dir.fd, anchor.bin_path, "qpk-env.fish", fish_env);
        if (fish_st == .refused_nonregular) {
            fish_env_ok = false;
            std.debug.print(
                "qpk: note: refused to overwrite non-regular file {s}/qpk-env.fish; add manually: {s}\n",
                .{ anchor.bin_path, fish_manual_cmd },
            );
        } else if (fish_st == .readonly or fish_st == .no_space) {
            fish_env_ok = false;
            std.debug.print(
                "qpk: note: skipped writing {s}/qpk-env.fish ({s}); add manually: {s}\n",
                .{ anchor.bin_path, if (fish_st == .readonly) "read-only" else "no space left on device", fish_manual_cmd },
            );
        }
    }

    const already_in_path = try binDirIsOnPath(a, anchor.canon_bin_path, user_path);
    if (already_in_path) return;

    const posix_cmd = if (is_default_bin)
        try a.dupe(u8, ". \"$HOME/.local/bin/qpk-env\"")
    else blk_pc: {
        const env_path = try std.fmt.allocPrint(a, "{s}/qpk-env", .{anchor.canon_bin_path});
        defer a.free(env_path);
        const escaped = try shDoubleQuoteInnerAlloc(a, env_path);
        defer a.free(escaped);
        break :blk_pc try std.fmt.allocPrint(a, ". \"{s}\"", .{escaped});
    };
    defer a.free(posix_cmd);

    const fish_cmd = if (is_default_bin)
        try a.dupe(u8, "source \"$HOME/.local/bin/qpk-env.fish\"")
    else blk_fc: {
        const env_path = try std.fmt.allocPrint(a, "{s}/qpk-env.fish", .{anchor.canon_bin_path});
        defer a.free(env_path);
        const quoted = try fishSingleQuoteAlloc(a, env_path);
        defer a.free(quoted);
        break :blk_fc try std.fmt.allocPrint(a, "source {s}", .{quoted});
    };
    defer a.free(fish_cmd);

    const shell_raw = home_env.shell orelse "";
    const shell_name = std.fs.path.basename(shell_raw);
    const active_is_fish = std.mem.eql(u8, shell_name, "fish");
    const active_env_ok = if (active_is_fish) fish_env_ok else posix_env_ok;
    const active_cmd = if (active_is_fish)
        (if (fish_env_ok) fish_cmd else fish_manual_cmd)
    else
        (if (posix_env_ok) posix_cmd else posix_manual_cmd);

    if (active_env_ok and !home_env_mod.shouldSkipPathModify(home_env, cli_no_modify_path)) {
        if (home_opt) |home| {
            if (std.mem.eql(u8, shell_name, "zsh")) {
                const zdot = home_env.zdotdir orelse home;
                if (!std.fs.path.isAbsolute(zdot)) {
                    std.debug.print("qpk: note: skipped shell profile update because ZDOTDIR is not an absolute path ('{s}'); add manually: {s}\n", .{ zdot, posix_cmd });
                } else {
                    var actual_path: ?[]u8 = null;
                    defer if (actual_path) |ap| a.free(ap);
                    const st = try ensureLineInRcFile(a, zdot, ".zshenv", posix_cmd, &actual_path);
                    reportRcStatus(zdot, ".zshenv", actual_path, st, posix_cmd);
                }
            } else if (std.mem.eql(u8, shell_name, "bash")) {
                var actual_path: ?[]u8 = null;
                defer if (actual_path) |ap| a.free(ap);
                const st_prof = try ensureLineInRcFile(a, home, ".profile", posix_cmd, &actual_path);
                reportRcStatus(home, ".profile", actual_path, st_prof, posix_cmd);
                for ([_][]const u8{ ".bash_profile", ".bash_login", ".bashrc" }) |bname| {
                    var extra_path: ?[]u8 = null;
                    defer if (extra_path) |ep| a.free(ep);
                    const st_extra = try unwrapOptionalRc(ensureLineInExistingRcFileImpl(a, home, bname, posix_cmd, &extra_path));
                    reportRcStatus(home, bname, extra_path, st_extra, posix_cmd);
                }
            } else if (active_is_fish) {
                const xdg_base = home_env.xdg_config_home orelse blk_xdg: {
                    break :blk_xdg try std.fmt.allocPrint(a, "{s}/.config", .{std.mem.trimEnd(u8, home, "/")});
                };
                defer if (home_env.xdg_config_home == null) a.free(xdg_base);
                if (!std.fs.path.isAbsolute(xdg_base)) {
                    std.debug.print("qpk: note: skipped shell profile update because XDG_CONFIG_HOME is not an absolute path ('{s}'); add manually: {s}\n", .{ xdg_base, fish_cmd });
                } else {
                    const conf_d = try std.fmt.allocPrint(a, "{s}/fish/conf.d", .{std.mem.trimEnd(u8, xdg_base, "/")});
                    defer a.free(conf_d);
                    // Creates missing parent `conf.d` (matching `scripts/install-qpk.sh`), falling back to a note on any fs error.
                    var actual_path: ?[]u8 = null;
                    defer if (actual_path) |ap| a.free(ap);
                    const st_fish = try ensureLineInRcFile(a, conf_d, "qpk.fish", fish_cmd, &actual_path);
                    reportRcStatus(conf_d, "qpk.fish", actual_path, st_fish, fish_cmd);
                }
            } else {
                var actual_path: ?[]u8 = null;
                defer if (actual_path) |ap| a.free(ap);
                const st_sh = try ensureLineInRcFile(a, home, ".profile", posix_cmd, &actual_path);
                reportRcStatus(home, ".profile", actual_path, st_sh, posix_cmd);
            }
        } else {
            const raw_home = home_env.home orelse "";
            std.debug.print("qpk: note: skipped shell profile update because HOME is not an absolute path ('{s}'); add manually: {s}\n", .{ raw_home, active_cmd });
        }
    }

    std.debug.print("To use installed commands in this shell, run:\n  {s}\n", .{active_cmd});
}

/// Detects whether the current working directory is a user-scope package directory (#1624 D2):
/// true when `explicit_global_dir` is set, or when CWD resolves to `<QUICKPACK_HOME>/global`,
/// or when CWD already holds `.qpk-bin-links.tsv` or `.qpk-bins-dirty`.
pub fn detectUserScopeGlobalDir(
    a: Allocator,
    home_env: home_env_mod.HomeEnv,
    explicit_global_dir: ?[]const u8,
) !?[]u8 {
    if (explicit_global_dir) |gd| {
        return try canonicalPathOrDup(a, gd);
    }
    const cwd_canon = try home_env_mod.currentFolder(a);
    errdefer a.free(cwd_canon);

    if (try home_env_mod.quickpackHomeOptional(a, home_env)) |qhome| {
        defer a.free(qhome);
        const expected_raw = try std.fmt.allocPrint(a, "{s}/global", .{std.mem.trimEnd(u8, qhome, "/")});
        defer a.free(expected_raw);
        const expected_canon = try canonicalPathOrDup(a, expected_raw);
        defer a.free(expected_canon);
        if (std.mem.eql(u8, cwd_canon, expected_canon)) {
            return cwd_canon;
        }
    }

    const has_ledger = (fsopen.statOptional(a, fsopen.CWD, LEDGER_FILE, .{
        .source = .project,
        .max_bytes = 0,
    }, .file) catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        else => return error.IoFailed,
    }) != null;
    if (has_ledger) return cwd_canon;

    const has_dirty = (fsopen.statOptional(a, fsopen.CWD, DIRTY_MARKER_FILE, .{
        .source = .project,
        .max_bytes = 0,
    }, .file) catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        else => return error.IoFailed,
    }) != null;
    if (has_dirty) return cwd_canon;

    a.free(cwd_canon);
    return null;
}

/// Durably writes `<global_dir>/.qpk-bins-dirty` BEFORE swapping `.quickpack/` so any
/// crash or conflict between publish and link reconciliation is repaired by `qpk recover`
/// or the next user-scope write command (#1624).
pub fn markBinsDirty(a: Allocator, global_dir: []const u8) Error!void {
    var gdir = store.Dir.openPath(a, global_dir) catch |err| {
        std.debug.print("qpk: failed to open user package directory '{s}' ({s})\n", .{ global_dir, @errorName(err) });
        return error.IoFailed;
    };
    defer gdir.close();
    fsopen.replaceFile(a, gdir.fd, DIRTY_MARKER_FILE, "dirty\n", .{
        .source = .project,
        .max_bytes = 0,
    }) catch |err| return mapFsErr(err, global_dir);
    _ = fsopen.syncFd(gdir.fd) catch |err| return mapFsErr(err, global_dir);
}

/// Clears `<global_dir>/.qpk-bins-dirty` after link reconciliation succeeds (#1624).
pub fn clearBinsDirty(a: Allocator, global_dir: []const u8) Error!void {
    var gdir = store.Dir.openPath(a, global_dir) catch |err| {
        std.debug.print("qpk: failed to open user package directory '{s}' ({s})\n", .{ global_dir, @errorName(err) });
        return error.IoFailed;
    };
    defer gdir.close();
    const name_z = try a.dupeSentinel(u8, DIRTY_MARKER_FILE, 0);
    defer a.free(name_z);
    _ = fsopen.unlinkOptionalAtZ(gdir.fd, name_z, false) catch |err| return mapFsErr(err, global_dir);
    _ = fsopen.syncFd(gdir.fd) catch |err| return mapFsErr(err, global_dir);
}

pub fn hasBinsDirty(a: Allocator, global_dir: []const u8) Error!bool {
    var gdir = store.Dir.openPath(a, global_dir) catch |err| {
        std.debug.print("qpk: failed to open user package directory '{s}' ({s})\n", .{ global_dir, @errorName(err) });
        return error.IoFailed;
    };
    defer gdir.close();
    const st = fsopen.statOptional(a, gdir.fd, DIRTY_MARKER_FILE, .{
        .source = .project,
        .max_bytes = 0,
    }, .file) catch |err| return mapFsErr(err, global_dir);
    return st != null;
}

/// Extracts only root lock entries (`e.rootEdge() != null`) for user-scope command
/// validation and reconciliation (#1624 D3: transitive dependencies never link commands).
pub fn extractRootEntriesAlloc(a: Allocator, entries: []const manifest.LockEntry) Allocator.Error![]RootBinTarget {
    var list: std.ArrayListUnmanaged(RootBinTarget) = .empty;
    errdefer list.deinit(a);
    for (entries) |*e| {
        if (e.rootEdge() == null) continue;
        try list.append(a, e);
    }
    return list.toOwnedSlice(a);
}

/// Pre-validates ALL root packages in a staged user-global generation (`stage_root`) BEFORE
/// `.quickpack/` and `quickpack.lock` are published (#1624). Never filters to a subset of roots.
pub fn validateStagedGlobalBins(
    a: Allocator,
    _: std.Io,
    home_env: home_env_mod.HomeEnv,
    global_dir: []const u8,
    stage_root: []const u8,
    root_entries: []const RootBinTarget,
) !void {
    const store_root = try store.storeRootPath(a, global_dir);
    defer a.free(store_root);
    const store_prefix = try std.fmt.allocPrint(a, "{s}/", .{store_root});
    defer a.free(store_prefix);
    const canon_store_prefix = try canonicalWithSlash(a, store_root);
    defer if (canon_store_prefix) |p| a.free(p);

    var live_root_names: std.StringHashMapUnmanaged(void) = .empty;
    defer live_root_names.deinit(a);
    for (root_entries) |re| {
        try live_root_names.put(a, re.name, {});
    }

    var anchor_loaded = false;
    var anchor_opt: ?BinAnchor = null;
    defer if (anchor_opt) |*anc| anc.deinit(a);

    var ledger_loaded = false;
    var ledger: Ledger = .{};
    defer ledger.deinit(a);

    var batch_owners: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer {
        var it = batch_owners.iterator();
        while (it.next()) |kv| {
            a.free(kv.key_ptr.*);
            a.free(kv.value_ptr.*);
        }
        batch_owners.deinit(a);
    }

    for (root_entries) |re| {
        const pkg_stage_path = try store.packagePath(a, stage_root, re.kind, re.name);
        defer a.free(pkg_stage_path);
        const exists_opt = try fsopen.statOptional(a, fsopen.CWD, pkg_stage_path, .{
            .source = .project,
            .max_bytes = 0,
        }, .directory);
        if (exists_opt == null) continue;

        var pm_opt = try dep_manifest.installedManifestAt(a, pkg_stage_path, re);
        defer if (pm_opt) |*pm| pm.deinit();
        const pm = if (pm_opt) |*p| p else continue;
        if (pm.bin.count() == 0) continue;

        if (!anchor_loaded) {
            anchor_opt = try openBinDir(a, home_env, .link_later);
            anchor_loaded = true;
        }
        if (!ledger_loaded) {
            ledger = try loadLedgerAlloc(a, global_dir);
            ledger_loaded = true;
        }
        validatePackageBinsInRoot(
            a,
            if (anchor_opt) |*anc| anc else null,
            &ledger,
            &live_root_names,
            store_prefix,
            canon_store_prefix,
            pkg_stage_path,
            re.name,
            pm,
            &batch_owners,
        ) catch |err| {
            if (err != error.BinTargetNotFound) return err;
            // The package is fine: this command ran no build, so the file that the build makes is missing.
            var stage_dir = try store.Dir.openPath(a, stage_root);
            defer stage_dir.close();
            var staged = try receipt.Receipt.readOptionalFromStoreFd(a, stage_dir.fd);
            defer staged.deinit();
            if (!receipt.lacksBuild(re, &staged)) return err;
            std.debug.print("qpk: {s} is not built, and this command runs no builds; run {f}, which builds it\n", .{
                re.name,
                command_text.text(.user, &.{.{ .id = .update, .args = &.{re.name} }}),
            });
            return error.CommandNotBuilt;
        };
    }
}

const DesiredBinLink = struct {
    pkg_name: []u8,
    cmd_name: []u8,
    target_path: []u8,

    fn deinit(self: *DesiredBinLink, a: Allocator) void {
        a.free(self.pkg_name);
        a.free(self.cmd_name);
        a.free(self.target_path);
    }
};

/// Single pure post-publish reconciler for user-scope command links (#1624).
/// Reconciles `QPK_INSTALL_DIR` / `$HOME/.local/bin` and `<global_dir>/.qpk-bin-links.tsv`
/// to match the exact set of live root entries in `<global_dir>/.quickpack`.
/// Passing `&.{}` (e.g. from `qpk clean` in user scope) unlinks every ledger-owned command
/// symlink without touching user-owned files.
pub fn reconcileGlobalBins(
    a: Allocator,
    _: std.Io,
    home_env: home_env_mod.HomeEnv,
    global_dir: []const u8,
    root_entries: []const RootBinTarget,
) !SyncResult {
    const store_root = try store.storeRootPath(a, global_dir);
    defer a.free(store_root);
    const store_prefix = try std.fmt.allocPrint(a, "{s}/", .{store_root});
    defer a.free(store_prefix);
    const canon_store_prefix = try canonicalWithSlash(a, store_root);
    defer if (canon_store_prefix) |p| a.free(p);

    var live_root_names: std.StringHashMapUnmanaged(void) = .empty;
    defer live_root_names.deinit(a);
    for (root_entries) |re| {
        try live_root_names.put(a, re.name, {});
    }

    var desired: std.ArrayListUnmanaged(DesiredBinLink) = .empty;
    defer {
        for (desired.items) |*d| d.deinit(a);
        desired.deinit(a);
    }
    var desired_cmds: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer desired_cmds.deinit(a);

    var ledger = try loadLedgerAlloc(a, global_dir);
    defer ledger.deinit(a);

    var loaded_manifests: std.ArrayListUnmanaged(struct {
        pkg_name: []const u8,
        pkg_root: []u8,
        pm: manifest.Manifest,
    }) = .empty;
    defer {
        for (loaded_manifests.items) |*lm| {
            a.free(lm.pkg_root);
            lm.pm.deinit();
        }
        loaded_manifests.deinit(a);
    }

    for (root_entries) |re| {
        const pkg_root = try store.packagePathInProject(a, global_dir, re.kind, re.name);
        errdefer a.free(pkg_root);
        const pkg_rel = try store.lockInstallPath(a, re.kind, re.name);
        defer a.free(pkg_rel);
        const exists_opt = try fsopen.statOptional(a, fsopen.CWD, pkg_rel, .{
            .source = .project,
            .max_bytes = 0,
        }, .directory);
        if (exists_opt == null) {
            a.free(pkg_root);
            continue;
        }
        try loaded_manifests.ensureUnusedCapacity(a, 1);
        var pm_opt = try dep_manifest.installedManifestAt(a, pkg_rel, re);
        if (pm_opt) |*pm| {
            if (pm.bin.count() == 0) {
                pm.deinit();
                a.free(pkg_root);
                continue;
            }
            loaded_manifests.appendAssumeCapacity(.{
                .pkg_name = re.name,
                .pkg_root = pkg_root,
                .pm = pm.*,
            });
        } else {
            a.free(pkg_root);
        }
    }

    const has_desired = loaded_manifests.items.len > 0;
    var anchor_opt = try openBinDir(a, home_env, if (has_desired) .link else .look);
    defer if (anchor_opt) |*anc| anc.deinit(a);
    if (anchor_opt) |*anc| try unlinkUnfinished(a, anc.dir.fd, anc.bin_path, store_prefix, canon_store_prefix);

    if (!has_desired) {
        const here = if (anchor_opt) |*anc| anc else null;
        return unlinkRecorded(a, home_env, global_dir, &ledger, here, null, store_prefix, canon_store_prefix);
    }

    const anchor = &anchor_opt.?;

    // Phase 1: Validate every live root package's bins against the bin directory and ledger before mutating anything.
    var batch_owners: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer {
        var it = batch_owners.iterator();
        while (it.next()) |kv| {
            a.free(kv.key_ptr.*);
            a.free(kv.value_ptr.*);
        }
        batch_owners.deinit(a);
    }
    for (loaded_manifests.items) |*lm| {
        try validatePackageBinsInRoot(
            a,
            anchor,
            &ledger,
            &live_root_names,
            store_prefix,
            canon_store_prefix,
            lm.pkg_root,
            lm.pkg_name,
            &lm.pm,
            &batch_owners,
        );
        var bit = lm.pm.bin.iterator();
        while (bit.next()) |kv| {
            const p_dup = try a.dupe(u8, lm.pkg_name);
            errdefer a.free(p_dup);
            const c_dup = try a.dupe(u8, kv.key_ptr.*);
            errdefer a.free(c_dup);
            const t_dup = try std.fmt.allocPrint(a, "{s}/{s}", .{ lm.pkg_root, kv.value_ptr.* });
            errdefer a.free(t_dup);
            // From the append on, `desired` frees the three strings, so nothing may fail after it.
            try desired_cmds.ensureUnusedCapacity(a, 1);
            try desired.append(a, .{
                .pkg_name = p_dup,
                .cmd_name = c_dup,
                .target_path = t_dup,
            });
            desired_cmds.putAssumeCapacity(c_dup, p_dup);
        }
    }

    std.mem.sort(DesiredBinLink, desired.items, {}, struct {
        fn lessThan(_: void, x: DesiredBinLink, y: DesiredBinLink) bool {
            return std.mem.lessThan(u8, x.cmd_name, y.cmd_name);
        }
    }.lessThan);

    // Phase 2: Pre-record union ownership (existing + desired) in the ledger BEFORE mutating symlinks.
    {
        var pre_ledger: Ledger = .{};
        defer pre_ledger.deinit(a);
        for (ledger.entries.items) |e| {
            if (std.mem.eql(u8, e.bin_dir, anchor.canon_bin_path)) {
                if (desired_cmds.get(e.cmd_name)) |new_owner| {
                    if (!std.mem.eql(u8, new_owner, e.pkg_name)) continue;
                }
            }
            try pre_ledger.addEntry(a, e.pkg_name, e.cmd_name, e.bin_dir);
        }
        for (desired.items) |d| {
            if (pre_ledger.ownerOf(anchor.canon_bin_path, d.cmd_name) == null) {
                try pre_ledger.addEntry(a, d.pkg_name, d.cmd_name, anchor.canon_bin_path);
            }
        }
        try saveLedger(a, global_dir, &pre_ledger);
    }

    // Phase 3: Atomically create/replace every desired command symlink.
    var linked: usize = 0;
    for (desired.items) |d| {
        const tmp_link = fsopen.createUniqueSymlinkAt(a, anchor.dir.fd, TMP_LINK_PREFIX, d.target_path) catch |err| return mapFsErr(err, anchor.bin_path);
        defer a.free(tmp_link);
        try checkpoint("crash:link-made");
        const cmd_name_z = try a.dupeSentinel(u8, d.cmd_name, 0);
        defer a.free(cmd_name_z);
        fsopen.renameAtZ(anchor.dir.fd, tmp_link, anchor.dir.fd, cmd_name_z) catch |err| {
            _ = fsopen.unlinkOptionalAtZ(anchor.dir.fd, tmp_link, false) catch return mapFsErr(err, anchor.bin_path);
            return mapFsErr(err, anchor.bin_path);
        };
        linked += 1;
        std.debug.print("qpk: linked command '{s}' -> {s}/{s}\n", .{ d.cmd_name, anchor.bin_path, d.cmd_name });
    }

    // Phase 4: Remove any stale ledger-owned symlinks at `anchor.canon_bin_path` not in `desired`.
    var unlinked: usize = 0;
    for (ledger.entries.items) |entry| {
        if (!std.mem.eql(u8, entry.bin_dir, anchor.canon_bin_path)) continue;
        if (desired_cmds.get(entry.cmd_name) != null) continue;
        if (try unlinkIfOurs(a, anchor.dir.fd, anchor.bin_path, entry.cmd_name, store_prefix, canon_store_prefix)) unlinked += 1;
    }

    // Phase 5: Persist exact final ledger atomically. In the folders that were used before, a link
    // stays while its package is installed and still has that command.
    var next_ledger: Ledger = .{};
    defer next_ledger.deinit(a);
    unlinked += try unlinkInOtherDirs(a, global_dir, &ledger, anchor.canon_bin_path, null, &desired_cmds, store_prefix, canon_store_prefix, &next_ledger);
    for (desired.items) |d| {
        try next_ledger.addEntry(a, d.pkg_name, d.cmd_name, anchor.canon_bin_path);
    }
    try saveLedger(a, global_dir, &next_ledger);

    if (linked > 0 or unlinked > 0) {
        _ = fsopen.syncFd(anchor.dir.fd) catch |err| return mapFsErr(err, anchor.bin_path);
    }
    return .{ .linked = linked, .unlinked = unlinked };
}

/// Updates the command links and the shell PATH after a generation is committed. Nothing here
/// may turn the committed change into a failure (#1809): every error except `OutOfMemory`
/// becomes a note with the repair command. When linking fails, `.qpk-bins-dirty` stays, so
/// `qpk recover -g` or the next write command links again.
pub fn linkAfterCommit(
    a: Allocator,
    io: std.Io,
    home_env: home_env_mod.HomeEnv,
    global_dir: []const u8,
    root_entries: []const RootBinTarget,
    no_modify_path: bool,
) Allocator.Error!SyncResult {
    var linked: ?SyncResult = null;
    var failed: ?anyerror = null;
    linkAfterCommitImpl(a, io, home_env, global_dir, root_entries, no_modify_path, &linked) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => failed = err,
    };
    const err = failed orelse return linked.?;
    const res = linked orelse {
        std.debug.print("qpk: note: the packages are updated, but their command links are not ({s}); to repair, run: {f}\n", .{ @errorName(err), command_text.text(.user, &.{.{ .id = .recover }}).bare() });
        return .{};
    };
    if (try home_env_mod.commandBinDirOptional(a, home_env)) |dir| {
        defer a.free(dir);
        const quoted = try shSingleQuoteAlloc(a, dir);
        defer a.free(quoted);
        std.debug.print("qpk: note: skipped shell PATH setup ({s}); add manually: export PATH={s}${{PATH:+:$PATH}}\n", .{ @errorName(err), quoted });
    }
    return res;
}

fn linkAfterCommitImpl(
    a: Allocator,
    io: std.Io,
    home_env: home_env_mod.HomeEnv,
    global_dir: []const u8,
    root_entries: []const RootBinTarget,
    no_modify_path: bool,
    linked_out: *?SyncResult,
) !void {
    const res = try reconcileGlobalBins(a, io, home_env, global_dir, root_entries);
    try clearBinsDirty(a, global_dir);
    linked_out.* = res;
    if (res.linked > 0) try ensureBinDirOnPath(a, home_env, no_modify_path);
}

/// Removes only symlinks in `QPK_INSTALL_DIR` / `$HOME/.local/bin` recorded for `pkg_name`
/// in `<global_dir>/.qpk-bin-links.tsv`. Never touches foreign files or user symlinks.
pub fn removePackageBins(
    a: Allocator,
    home_env: home_env_mod.HomeEnv,
    global_dir: []const u8,
    pkg_kind: manifest.DepKind,
    pkg_name: []const u8,
) Error!usize {
    const res = try syncPackageBins(a, home_env, global_dir, pkg_kind, pkg_name, null);
    return res.unlinked;
}

fn looksLikeHomebrewPath(path: []const u8) bool {
    return std.mem.indexOf(u8, path, "/Cellar/") != null or
        std.mem.indexOf(u8, path, "/homebrew/") != null or
        std.mem.indexOf(u8, path, "/linuxbrew/") != null or
        std.mem.startsWith(u8, path, "/opt/homebrew/");
}

/// Detects whether both a script-installed `qpk` (`<commandBinDir>/qpk`) and a Homebrew
/// `qpk` on `PATH` exist simultaneously. Returns `null` when only one (or neither) exists.
pub fn detectDualInstall(
    a: Allocator,
    home_env: home_env_mod.HomeEnv,
    path_env: []const u8,
) Allocator.Error!?DualInstallInfo {
    const bin_dir = (try home_env_mod.commandBinDirOptional(a, home_env)) orelse return null;
    defer a.free(bin_dir);
    if (!std.fs.path.isAbsolute(bin_dir)) return null;

    const script_qpk = try std.fmt.allocPrint(a, "{s}/qpk", .{bin_dir});
    defer a.free(script_qpk);
    if (!try fsopen.isExecutableFile(a, script_qpk)) return null;

    const script_canon = try fsopen.canonicalPathBestEffort(a, script_qpk);
    defer if (script_canon) |c| a.free(c);

    var first_active: ?[]u8 = null;
    defer if (first_active) |fa| a.free(fa);
    var brew_qpk: ?[]u8 = null;
    defer if (brew_qpk) |bq| a.free(bq);

    var it = std.mem.splitScalar(u8, path_env, ':');
    while (it.next()) |raw_dir| {
        const dir = std.mem.trimEnd(u8, raw_dir, "/");
        if (dir.len == 0) continue;
        const candidate = try std.fmt.allocPrint(a, "{s}/qpk", .{dir});
        defer a.free(candidate);
        if (!try fsopen.isExecutableFile(a, candidate)) continue;

        if (first_active == null) {
            first_active = try a.dupe(u8, candidate);
        }
        if (brew_qpk != null) continue;
        if (std.mem.eql(u8, candidate, script_qpk)) continue;

        const cand_canon = try fsopen.canonicalPathBestEffort(a, candidate);
        defer if (cand_canon) |cc| a.free(cc);
        if (script_canon != null and cand_canon != null and std.mem.eql(u8, script_canon.?, cand_canon.?)) {
            continue;
        }
        const is_brew = looksLikeHomebrewPath(candidate) or
            (cand_canon != null and looksLikeHomebrewPath(cand_canon.?));
        if (is_brew) {
            brew_qpk = try a.dupe(u8, candidate);
        }
    }

    const bq = brew_qpk orelse return null;
    const active = first_active orelse script_qpk;

    const out_script = try a.dupe(u8, script_qpk);
    errdefer a.free(out_script);
    const out_brew = try a.dupe(u8, bq);
    errdefer a.free(out_brew);
    const out_active = try a.dupe(u8, active);
    return .{
        .script_path = out_script,
        .brew_path = out_brew,
        .active_path = out_active,
    };
}

pub fn warnIfDualInstall(
    a: Allocator,
    home_env: home_env_mod.HomeEnv,
    path_env: []const u8,
) Allocator.Error!void {
    var info_opt = try detectDualInstall(a, home_env, path_env);
    if (info_opt) |*info| {
        defer info.deinit(a);
        std.debug.print(
            "qpk: notice: both Homebrew qpk ({s}) and script-installed qpk ({s}) exist; active on PATH: {s}\n",
            .{ info.brew_path, info.script_path, info.active_path },
        );
        // `qpk-env` and `qpk-env.fish` stay: the shell start file reads them for the commands that
        // the other qpk links here.
        const dir = try shSingleQuoteAlloc(a, std.fs.path.dirname(info.script_path).?);
        defer a.free(dir);
        std.debug.print(
            "qpk: to remove one, run `brew uninstall qpk` or `rm -rf {0s}/qpk {0s}/quickdevice {0s}/.qpk-generations {0s}/.qpk-install.lock`\n",
            .{dir},
        );
    }
}

test "error-path: syncPackageBins, validateStagedGlobalBins, reconcileGlobalBins, detectUserScopeGlobalDir, markBinsDirty, clearBinsDirty, hasBinsDirty, extractRootEntriesAlloc, removePackageBins, detectDualInstall, warnIfDualInstall, loadLedgerAlloc, saveLedger, openBinDir, removeRecordedStaleLinksForPackage, ensureBinDirOnPath, ensureLineInRcFile, binDirIsOnPath, shSingleQuoteAlloc, shDoubleQuoteInnerAlloc, fishSingleQuoteAlloc" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_abs);

    const bin_dir = try std.fmt.allocPrint(a, "{s}/bin", .{root_abs});
    defer a.free(bin_dir);
    const global_dir = try std.fmt.allocPrint(a, "{s}/qpk_home/global", .{root_abs});
    defer a.free(global_dir);
    const he: home_env_mod.HomeEnv = .{
        .home = root_abs,
        .install_dir = bin_dir,
        .path = "/usr/bin:/bin",
    };

    try tmp.dir.createDirPath(io, "qpk_home/global/.quickpack/libs/pkg-a/zig-out/bin");
    try tmp.dir.writeFile(io, .{
        .sub_path = "qpk_home/global/.quickpack/libs/pkg-a/zig-out/bin/cmd1",
        .data = "#!/bin/sh\necho cmd1\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "qpk_home/global/.quickpack/libs/pkg-a/zig-out/bin/cmd2",
        .data = "#!/bin/sh\necho cmd2\n",
    });
    const a_cmd1_z = try std.fmt.allocPrintSentinel(a, "{s}/qpk_home/global/.quickpack/libs/pkg-a/zig-out/bin/cmd1", .{root_abs}, 0);
    defer a.free(a_cmd1_z);
    const a_cmd2_z = try std.fmt.allocPrintSentinel(a, "{s}/qpk_home/global/.quickpack/libs/pkg-a/zig-out/bin/cmd2", .{root_abs}, 0);
    defer a.free(a_cmd2_z);

    try tmp.dir.createDirPath(io, "qpk_home/global/.quickpack/libs/pkg-b/zig-out/bin");
    try tmp.dir.writeFile(io, .{
        .sub_path = "qpk_home/global/.quickpack/libs/pkg-b/zig-out/bin/cmd1",
        .data = "#!/bin/sh\necho b-cmd1\n",
    });
    const b_cmd1_z = try std.fmt.allocPrintSentinel(a, "{s}/qpk_home/global/.quickpack/libs/pkg-b/zig-out/bin/cmd1", .{root_abs}, 0);
    defer a.free(b_cmd1_z);
    _ = std.c.chmod(b_cmd1_z.ptr, 0o755);

    var pm_a = try manifest.Manifest.parseFromYaml(a,
        \\package:
        \\  name: pkg-a
        \\  version: 0.1.0
        \\bin:
        \\  cmd1: zig-out/bin/cmd1
        \\  cmd2: zig-out/bin/cmd2
        \\
    );
    defer pm_a.deinit();

    // 1. Non-executable target fails closed with BinTargetNotExecutable
    _ = std.c.chmod(a_cmd1_z.ptr, 0o644);
    _ = std.c.chmod(a_cmd2_z.ptr, 0o755);
    try std.testing.expectError(
        error.BinTargetNotExecutable,
        syncPackageBins(a, he, global_dir, .lib, "pkg-a", &pm_a),
    );

    // 2. Executable targets link cleanly and record ownership in ledger
    _ = std.c.chmod(a_cmd1_z.ptr, 0o755);
    const res1 = try syncPackageBins(a, he, global_dir, .lib, "pkg-a", &pm_a);
    try std.testing.expectEqual(@as(usize, 2), res1.linked);
    try std.testing.expectEqual(@as(usize, 0), res1.unlinked);

    // 3. Cross-package command clash (pkg-b declaring cmd1) is refused and pkg-a's link stays intact
    var pm_b = try manifest.Manifest.parseFromYaml(a,
        \\package:
        \\  name: pkg-b
        \\  version: 0.1.0
        \\bin:
        \\  cmd1: zig-out/bin/cmd1
        \\
    );
    defer pm_b.deinit();
    try std.testing.expectError(
        error.ForeignCommandExists,
        syncPackageBins(a, he, global_dir, .lib, "pkg-b", &pm_b),
    );
    var bdir_check = try fsopen.openDir(a, fsopen.CWD, bin_dir, .{ .source = .typed, .max_bytes = 0 });
    defer bdir_check.close();
    const cmd1_target = try fsopen.readLinkAt(a, bdir_check.fd, "cmd1");
    defer a.free(cmd1_target);
    try std.testing.expect(std.mem.indexOf(u8, cmd1_target, "/pkg-a/") != null);

    // 4. User's own manual symlink pointing into the store survives reinstall AND uninstall
    try fsopen.createSymlinkAtZ(bdir_check.fd, a_cmd1_z, "user-alias");

    // 5. Upgrade pkg-a dropping cmd2 removes ONLY cmd2, keeps cmd1 and user-alias
    var pm_a_v2 = try manifest.Manifest.parseFromYaml(a,
        \\package:
        \\  name: pkg-a
        \\  version: 0.2.0
        \\bin:
        \\  cmd1: zig-out/bin/cmd1
        \\
    );
    defer pm_a_v2.deinit();
    const res_up = try syncPackageBins(a, he, global_dir, .lib, "pkg-a", &pm_a_v2);
    try std.testing.expectEqual(@as(usize, 1), res_up.linked);
    try std.testing.expectEqual(@as(usize, 1), res_up.unlinked);
    try std.testing.expect((try fsopen.statAnyOptional(a, bdir_check.fd, "cmd2", .{ .source = .entry, .max_bytes = 0 })) == null);
    try std.testing.expect((try fsopen.statAnyOptional(a, bdir_check.fd, "cmd1", .{ .source = .entry, .max_bytes = 0 })) != null);
    try std.testing.expect((try fsopen.statAnyOptional(a, bdir_check.fd, "user-alias", .{ .source = .entry, .max_bytes = 0 })) != null);

    // 6. Foreign regular file in bin_dir is refused and left intact
    try tmp.dir.writeFile(io, .{ .sub_path = "bin/foreign", .data = "user-tool" });
    var pm_conflict = try manifest.Manifest.parseFromYaml(a,
        \\package:
        \\  name: pkg-a
        \\  version: 0.2.0
        \\bin:
        \\  foreign: zig-out/bin/cmd1
        \\
    );
    defer pm_conflict.deinit();
    try std.testing.expectError(
        error.ForeignCommandExists,
        syncPackageBins(a, he, global_dir, .lib, "pkg-a", &pm_conflict),
    );
    const foreign_bytes = try tmp.dir.readFileAlloc(io, "bin/foreign", a, .limited(64));
    defer a.free(foreign_bytes);
    try std.testing.expectEqualStrings("user-tool", foreign_bytes);

    // 7. Missing target fails closed with BinTargetNotFound
    var pm_missing = try manifest.Manifest.parseFromYaml(a,
        \\package:
        \\  name: pkg-a
        \\  version: 0.2.0
        \\bin:
        \\  cmd1: zig-out/bin/does-not-exist
        \\
    );
    defer pm_missing.deinit();
    try std.testing.expectError(
        error.BinTargetNotFound,
        syncPackageBins(a, he, global_dir, .lib, "pkg-a", &pm_missing),
    );

    // 8. Removing pkg-a unlinks cmd1 while preserving user-alias AND foreign file
    const removed = try removePackageBins(a, he, global_dir, .lib, "pkg-a");
    try std.testing.expectEqual(@as(usize, 1), removed);
    try std.testing.expect((try fsopen.statAnyOptional(a, bdir_check.fd, "cmd1", .{ .source = .entry, .max_bytes = 0 })) == null);
    try std.testing.expect((try fsopen.statAnyOptional(a, bdir_check.fd, "user-alias", .{ .source = .entry, .max_bytes = 0 })) != null);
    const foreign_after = try tmp.dir.readFileAlloc(io, "bin/foreign", a, .limited(64));
    defer a.free(foreign_after);
    try std.testing.expectEqualStrings("user-tool", foreign_after);

    // 9. Relative QPK_INSTALL_DIR fails closed with InvalidHome
    try std.testing.expectError(
        error.InvalidHome,
        syncPackageBins(a, .{ .install_dir = "rel/bin" }, global_dir, .lib, "pkg-a", &pm_a_v2),
    );

    // A folder that does not fit in one line of the ledger is refused before anything is linked (#2362).
    for ([_][]const u8{ "a\nb", "a\tb", "ab\r" }, [_][]const u8{ "plain1", "plain2", "plain3" }) |name, link| {
        const odd = try std.fmt.allocPrint(a, "{s}/{s}", .{ root_abs, name });
        defer a.free(odd);
        try std.testing.expectError(
            error.InvalidHome,
            syncPackageBins(a, .{ .home = root_abs, .install_dir = odd }, global_dir, .lib, "pkg-a", &pm_a_v2),
        );
        try std.testing.expect((try fsopen.statAnyOptional(a, fsopen.CWD, odd, .{ .source = .typed, .max_bytes = 0 })) == null);
        // The same folder behind a link.
        try tmp.dir.createDirPath(io, name);
        try tmp.dir.symLink(io, name, link, .{});
        const plain = try std.fmt.allocPrint(a, "{s}/{s}", .{ root_abs, link });
        defer a.free(plain);
        try std.testing.expectError(
            error.InvalidHome,
            syncPackageBins(a, .{ .home = root_abs, .install_dir = plain }, global_dir, .lib, "pkg-a", &pm_a_v2),
        );
        // A package without commands links nothing, so it takes the folder; the check before an install does not.
        for ([_][]const u8{ odd, plain }) |dir| {
            const env: home_env_mod.HomeEnv = .{ .home = root_abs, .install_dir = dir };
            _ = try syncPackageBins(a, env, global_dir, .lib, "pkg-without-bins", null);
            try std.testing.expectError(error.InvalidHome, openBinDir(a, env, .link_later));
        }
    }

    // 10. Dirty marker round-trip and reconcileGlobalBins against empty roots
    try std.testing.expect(!try hasBinsDirty(a, global_dir));
    try markBinsDirty(a, global_dir);
    try std.testing.expect(try hasBinsDirty(a, global_dir));
    try clearBinsDirty(a, global_dir);
    try std.testing.expect(!try hasBinsDirty(a, global_dir));
    const empty_rec = try reconcileGlobalBins(a, io, he, global_dir, &.{});
    try std.testing.expectEqual(@as(usize, 0), empty_rec.linked);
    const det_explicit = try detectUserScopeGlobalDir(a, he, global_dir);
    try std.testing.expect(det_explicit != null);
    a.free(det_explicit.?);
    const empty_roots = try extractRootEntriesAlloc(a, &.{});
    a.free(empty_roots);

    // 11. Dual install detection (Homebrew Cellar symlink + script qpk)
    try tmp.dir.createDirPath(io, "homebrew/Cellar/qpk/0.7.0/bin");
    try tmp.dir.createDirPath(io, "homebrew/bin");
    try tmp.dir.writeFile(io, .{ .sub_path = "bin/qpk", .data = "#!/bin/sh\necho script\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "homebrew/Cellar/qpk/0.7.0/bin/qpk", .data = "#!/bin/sh\necho brew\n" });
    const script_qpk_z = try std.fmt.allocPrintSentinel(a, "{s}/bin/qpk", .{root_abs}, 0);
    defer a.free(script_qpk_z);
    const brew_real_z = try std.fmt.allocPrintSentinel(a, "{s}/homebrew/Cellar/qpk/0.7.0/bin/qpk", .{root_abs}, 0);
    defer a.free(brew_real_z);
    _ = std.c.chmod(script_qpk_z.ptr, 0o755);
    _ = std.c.chmod(brew_real_z.ptr, 0o755);
    const brew_bin_dir = try std.fmt.allocPrint(a, "{s}/homebrew/bin", .{root_abs});
    defer a.free(brew_bin_dir);
    var brew_dir = try fsopen.openDir(a, fsopen.CWD, brew_bin_dir, .{ .source = .typed, .max_bytes = 0 });
    defer brew_dir.close();
    try fsopen.createSymlinkAtZ(brew_dir.fd, brew_real_z, "qpk");

    const dual_path = try std.fmt.allocPrint(a, "{s}:{s}", .{ brew_bin_dir, bin_dir });
    defer a.free(dual_path);
    var dual_opt = try detectDualInstall(a, he, dual_path);
    try std.testing.expect(dual_opt != null);
    defer dual_opt.?.deinit(a);
    try std.testing.expect(std.mem.endsWith(u8, dual_opt.?.active_path, "/homebrew/bin/qpk"));
    try std.testing.expect(std.mem.endsWith(u8, dual_opt.?.script_path, "/bin/qpk"));

    // 12. qsgate.run OOM coverage across all entry points
    const runs = try qsgate.run(struct {
        fn body(
            alloc: Allocator,
            io_arg: std.Io,
            env_arg: home_env_mod.HomeEnv,
            gdir: []const u8,
            pm_arg: *const manifest.Manifest,
            p_env: []const u8,
        ) !void {
            if (try openBinDir(alloc, env_arg, .link)) |*anc| {
                var mut_anc = anc.*;
                defer mut_anc.deinit(alloc);
                var led = try loadLedgerAlloc(alloc, gdir);
                defer led.deinit(alloc);
                try saveLedger(alloc, gdir, &led);
                _ = try removeRecordedStaleLinksForPackage(alloc, &mut_anc, &led, "pkg-a", gdir, null, null);
            }
            _ = try syncPackageBins(alloc, env_arg, gdir, .lib, "pkg-a", pm_arg);
            _ = try removePackageBins(alloc, env_arg, gdir, .lib, "pkg-a");
            try markBinsDirty(alloc, gdir);
            _ = try hasBinsDirty(alloc, gdir);
            try clearBinsDirty(alloc, gdir);
            if (try detectUserScopeGlobalDir(alloc, env_arg, gdir)) |dg| alloc.free(dg);
            const roots = try extractRootEntriesAlloc(alloc, &.{});
            alloc.free(roots);
            try validateStagedGlobalBins(alloc, io_arg, env_arg, gdir, gdir, &.{});
            _ = try reconcileGlobalBins(alloc, io_arg, env_arg, gdir, &.{});
            if (try detectDualInstall(alloc, env_arg, p_env)) |*info| {
                var mut = info.*;
                mut.deinit(alloc);
            }
            try warnIfDualInstall(alloc, env_arg, p_env);
            try ensureBinDirOnPath(alloc, env_arg, true);
            const q1 = try shSingleQuoteAlloc(alloc, "a'b");
            alloc.free(q1);
            const q2 = try shDoubleQuoteInnerAlloc(alloc, "a$b");
            alloc.free(q2);
            const q3 = try fishSingleQuoteAlloc(alloc, "a'b");
            alloc.free(q3);
            _ = try binDirIsOnPath(alloc, env_arg.install_dir.?, p_env);
            _ = try ensureLineInRcFile(alloc, env_arg.home.?, ".profile", ". \"$HOME/.local/bin/qpk-env\"", null);
        }
    }.body, .{ io, he, global_dir, &pm_a_v2, dual_path });
    try std.testing.expect(runs >= 1);
}

test "error-path: parseLedgerAlloc, LedgerCheck.verify" {
    const runs = try qsgate.run(struct {
        fn body(a: Allocator) !void {
            var ledger = try parseLedgerAlloc(a, "one\tx\t/bin\ntwo\ty\t/bin\n");
            defer ledger.deinit(a);
            const check: LedgerCheck = .{ .want = ledger.entries.items, .order = &.{ 1, 0 } };
            try LedgerCheck.verify(check, a, "two\ty\t/bin\none\tx\t/bin\n");
            for ([_][]const u8{ "", "two\ty\t/bin\n", "one\tx\t/bin\ntwo\ty\t/bin\n", "two\ty\t/bin\none\tx\t/bi\nn\n" }) |other| {
                if (LedgerCheck.verify(check, a, other)) |_| {
                    return error.TestUnexpectedResult;
                } else |err| if (err != error.LedgerReadsDifferently) return err;
            }
        }
    }.body, .{});
    try std.testing.expect(runs >= 2);
}

test "error-path: unlinkIfOurs, unlinkUnfinished, openRecordedDir, unlinkInOtherDirs, unlinkRecorded" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    const gdir = try std.fmt.allocPrint(a, "{s}/global", .{root});
    defer a.free(gdir);
    const old_dir = try std.fmt.allocPrint(a, "{s}/old", .{root});
    defer a.free(old_dir);
    const new_dir = try std.fmt.allocPrint(a, "{s}/new", .{root});
    defer a.free(new_dir);
    const old_env: home_env_mod.HomeEnv = .{ .home = root, .install_dir = old_dir };
    const new_env: home_env_mod.HomeEnv = .{ .home = root, .install_dir = new_dir };

    var manifests: [2]manifest.Manifest = undefined;
    for ([_][]const u8{ "one", "two" }, &manifests, 0..) |name, *m, i| {
        errdefer for (manifests[0..i]) |*done| done.deinit();
        const folder = try std.fmt.allocPrint(a, "global/.quickpack/libs/{s}", .{name});
        defer a.free(folder);
        try tmp.dir.createDirPath(io, folder);
        const file = try std.fmt.allocPrint(a, "{s}/cmd", .{folder});
        defer a.free(file);
        try tmp.dir.writeFile(io, .{ .sub_path = file, .data = "#!/bin/sh\n", .flags = .{ .permissions = std.Io.File.Permissions.fromMode(0o755) } });
        const text = try std.fmt.allocPrint(a, "package:\n  name: {s}\n  version: 0.1.0\nbin:\n  {s}-cmd: cmd\n  {s}-other: cmd\n", .{ name, name, name });
        defer a.free(text);
        m.* = try manifest.Manifest.parseFromYaml(a, text);
    }
    defer for (&manifests) |*m| m.deinit();

    const there = struct {
        fn has(alloc: Allocator, dir_path: []const u8, name: []const u8) !bool {
            var dir = (try fsopen.openDirOptional(alloc, fsopen.CWD, dir_path, .{ .source = .typed, .max_bytes = 0 })) orelse return false;
            defer dir.close();
            return (try fsopen.statAnyOptional(alloc, dir.fd, name, .{ .source = .entry, .max_bytes = 0 })) != null;
        }
    }.has;

    // Both packages have links in the old folder. The user replaced one of them by a file.
    for ([_][]const u8{ "one", "two" }, &manifests) |name, *m| _ = try syncPackageBins(a, old_env, gdir, .lib, name, m);
    try tmp.dir.deleteFile(io, "old/one-other");
    try tmp.dir.writeFile(io, .{ .sub_path = "old/one-other", .data = "mine" });

    // An uninstall with another folder removes the links of its package in the old one, and only those.
    try std.testing.expectEqual(@as(usize, 1), try removePackageBins(a, new_env, gdir, .lib, "one"));
    try std.testing.expect(!try there(a, old_dir, "one-cmd"));
    try std.testing.expect(try there(a, old_dir, "one-other"));
    try std.testing.expect(try there(a, old_dir, "two-cmd"));

    // The old folder is gone for now: its records stay, and the next command removes the links.
    try fsopen.renameAtZ(tmp.dir.handle, "old", tmp.dir.handle, "away");
    try std.testing.expectEqual(@as(usize, 0), (try reconcileGlobalBins(a, io, new_env, gdir, &.{})).unlinked);
    try fsopen.renameAtZ(tmp.dir.handle, "away", tmp.dir.handle, "old");
    try std.testing.expect(try there(a, old_dir, "two-cmd"));
    try std.testing.expectEqual(@as(usize, 2), (try reconcileGlobalBins(a, io, new_env, gdir, &.{})).unlinked);
    try std.testing.expect(!try there(a, old_dir, "two-cmd"));

    // A killed command left a link into this store. A link of another user of the folder stays.
    try tmp.dir.symLink(io, "../global/.quickpack/libs/two/cmd", "old/.qpk-bin-000001", .{});
    const ours = try std.fmt.allocPrint(a, "{s}/.quickpack/libs/two/cmd", .{gdir});
    defer a.free(ours);
    try tmp.dir.symLink(io, ours, "old/.qpk-bin-000002", .{});
    _ = try reconcileGlobalBins(a, io, old_env, gdir, &.{});
    try std.testing.expect(try there(a, old_dir, ".qpk-bin-000001"));
    try std.testing.expect(!try there(a, old_dir, ".qpk-bin-000002"));

    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, first: home_env_mod.HomeEnv, second: home_env_mod.HomeEnv, dir: []const u8, m: *const manifest.Manifest) !void {
            _ = try syncPackageBins(alloc, first, dir, .lib, "two", m);
            var ledger = try loadLedgerAlloc(alloc, dir);
            defer ledger.deinit(alloc);
            if (try openRecordedDir(alloc, first.install_dir.?)) |d| {
                var opened = d;
                defer opened.close();
                _ = try unlinkIfOurs(alloc, opened.fd, first.install_dir.?, "two-other", dir, null);
                try unlinkUnfinished(alloc, opened.fd, first.install_dir.?, dir, null);
            }
            var next: Ledger = .{};
            defer next.deinit(alloc);
            _ = try unlinkInOtherDirs(alloc, dir, &ledger, second.install_dir.?, "two", null, dir, null, &next);
            _ = try unlinkRecorded(alloc, second, dir, &ledger, null, null, dir, null);
        }
    }.body, .{ old_env, new_env, gdir, &manifests[1] });
    try std.testing.expect(runs >= 2);
}

// The other tests call it without packages. Here two are installed, so it makes links and their owners.
test "error-path: reconcileGlobalBins" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const gdir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(gdir);
    const bin_dir = try std.fmt.allocPrint(a, "{s}/bin", .{gdir});
    defer a.free(bin_dir);

    for ([_][]const u8{ "one", "two" }) |name| {
        const folder = try std.fmt.allocPrint(a, ".quickpack/libs/{s}", .{name});
        defer a.free(folder);
        try tmp.dir.createDirPath(io, folder);
        const file = try std.fmt.allocPrint(a, "{s}/cmd", .{folder});
        defer a.free(file);
        try tmp.dir.writeFile(io, .{ .sub_path = file, .data = "#!/bin/sh\n", .flags = .{ .permissions = std.Io.File.Permissions.fromMode(0o755) } });
        const yaml_path = try std.fmt.allocPrint(a, "{s}/quickpack.yaml", .{folder});
        defer a.free(yaml_path);
        const text = try std.fmt.allocPrint(a, "package:\n  name: {s}\n  version: 0.1.0\nbin:\n  {s}-cmd: cmd\n  {s}-other: cmd\n", .{ name, name, name });
        defer a.free(text);
        try tmp.dir.writeFile(io, .{ .sub_path = yaml_path, .data = text });
    }

    // The packages are read below the current folder, which is the global one in `qpk install -g`.
    const old_cwd = try std.Io.Dir.cwd().realPathFileAlloc(io, ".", a);
    defer a.free(old_cwd);
    try fsopen.changeDirPath(a, gdir);
    defer fsopen.changeDirPath(a, old_cwd) catch @panic("the test cannot go back to its folder");

    const entries = [_]manifest.LockEntry{
        .{ .name = @constCast("one"), .kind = .lib, .source = .path, .resolved = @constCast("path:one"), .sha256 = @constCast("") },
        .{ .name = @constCast("two"), .kind = .lib, .source = .path, .resolved = @constCast("path:two"), .sha256 = @constCast("") },
    };
    const he: home_env_mod.HomeEnv = .{ .home = gdir, .install_dir = bin_dir };
    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, io_arg: std.Io, env: home_env_mod.HomeEnv, dir: []const u8, roots: []const RootBinTarget) !void {
            const res = try reconcileGlobalBins(alloc, io_arg, env, dir, roots);
            try std.testing.expectEqual(@as(usize, 4), res.linked);
        }
    }.body, .{ io, he, gdir, @as([]const RootBinTarget, &.{ &entries[0], &entries[1] }) });
    try std.testing.expect(runs >= 20);
}

test "error-path: linkAfterCommit, linkAfterCommitImpl" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const gdir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(gdir);

    // A link error is a note, and the marker stays for `qpk recover -g`.
    try markBinsDirty(a, gdir);
    const bad: home_env_mod.HomeEnv = .{ .home = gdir, .install_dir = "rel/bin" };
    var linked: ?SyncResult = null;
    try std.testing.expectError(error.InvalidHome, linkAfterCommitImpl(a, io, bad, gdir, &.{}, true, &linked));
    try std.testing.expectEqual(SyncResult{}, try linkAfterCommit(a, io, bad, gdir, &.{}, true));
    try std.testing.expect(try hasBinsDirty(a, gdir));

    const good: home_env_mod.HomeEnv = .{ .home = gdir };
    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, io_arg: std.Io, he: home_env_mod.HomeEnv, dir: []const u8) !void {
            _ = try linkAfterCommit(alloc, io_arg, he, dir, &.{}, true);
            var out: ?SyncResult = null;
            try linkAfterCommitImpl(alloc, io_arg, he, dir, &.{}, true, &out);
        }
    }.body, .{ io, good, gdir });
    try std.testing.expect(runs >= 1);
    try std.testing.expect(!try hasBinsDirty(a, gdir));
}

test "error-path: ensureOptionalEnvFile, unwrapOptionalRc" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);

    var d = try fsopen.openDir(a, fsopen.CWD, tmp_abs, .{ .source = .typed, .max_bytes = 0 });
    defer d.close();

    // First write -> .updated; identical second write -> .unchanged; differing regular file -> .updated; symlink -> .refused_nonregular.
    try std.testing.expectEqual(RcUpdateStatus.updated, try ensureOptionalEnvFile(a, d.fd, tmp_abs, "qpk-env", "export PATH=1\n"));
    try std.testing.expectEqual(RcUpdateStatus.unchanged, try ensureOptionalEnvFile(a, d.fd, tmp_abs, "qpk-env", "export PATH=1\n"));
    try std.testing.expectEqual(RcUpdateStatus.updated, try ensureOptionalEnvFile(a, d.fd, tmp_abs, "qpk-env", "export PATH=2\n"));
    const dl_name = try fsopen.createUniqueSymlinkAt(a, d.fd, "qpk-env-link-", "/nonexistent/target");
    defer a.free(dl_name);
    try std.testing.expectEqual(RcUpdateStatus.refused_nonregular, try ensureOptionalEnvFile(a, d.fd, tmp_abs, dl_name, "export PATH=2\n"));
    // Reserved bin command names (#1819).
    try std.testing.expect(manifest.isReservedBinName("qpk-env"));
    try std.testing.expect(manifest.isReservedBinName("qpk-env.fish"));
    try std.testing.expect(manifest.isReservedBinName("env"));
    try std.testing.expect(manifest.isReservedBinName("env.fish"));
    try std.testing.expect(!manifest.isReservedBinName("qpk-tool"));
    // Shared shSingleQuoteAlloc matches install-qpk.sh ('\'').
    {
        const q = try shSingleQuoteAlloc(a, "a'b");
        defer a.free(q);
        try std.testing.expectEqualStrings("'a'\\''b'", q);
    }
    reportRcStatus(tmp_abs, ".profile", null, .updated, ". \"$HOME/.local/bin/qpk-env\"");
    reportRcStatus(tmp_abs, ".profile", "/tmp/real-profile", .updated, ". \"$HOME/.local/bin/qpk-env\"");
    reportRcStatus(tmp_abs, ".profile", null, .unchanged, ". \"$HOME/.local/bin/qpk-env\"");
    reportRcStatus(tmp_abs, ".profile", null, .refused_nonregular, ". \"$HOME/.local/bin/qpk-env\"");
    reportRcStatus(tmp_abs, ".profile", null, .readonly, ". \"$HOME/.local/bin/qpk-env\"");
    reportRcStatus(tmp_abs, ".profile", null, .no_space, ". \"$HOME/.local/bin/qpk-env\"");

    // Read-only directory -> .readonly (not fatal).
    if (std.c.geteuid() != 0) {
        var ro = try fsopen.createAndOpenDirAt(a, d.fd, "rodir", 0o700);
        defer ro.close();
        _ = std.c.fchmod(ro.fd, 0o500);
        defer _ = std.c.fchmod(ro.fd, 0o700);
        try std.testing.expectEqual(RcUpdateStatus.readonly, try ensureOptionalEnvFile(a, ro.fd, tmp_abs, "qpk-env", "x\n"));
    }

    // OOM coverage across ensureOptionalEnvFile, ensureOptionalEnvFileImpl, ensureLineInExistingRcFileImpl, unwrapOptionalRc.
    try std.testing.expectEqual(RcUpdateStatus.readonly, try unwrapOptionalRc(error.ReadOnlyRc));
    try std.testing.expectEqual(RcUpdateStatus.no_space, try unwrapOptionalRc(error.NoSpaceRc));
    try std.testing.expectError(error.IoFailed, unwrapOptionalRc(error.IoFailed));
    try std.testing.expectEqual(RcUpdateStatus.unchanged, try unwrapOptionalRc(ensureLineInExistingRcFileImpl(a, tmp_abs, ".bashrc", "x", null)));
    try std.testing.expect(!try fsopen.existsNoFollowAt(a, d.fd, ".bashrc"));
    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, fd: fsopen.Fd, p: []const u8) !void {
            _ = try ensureOptionalEnvFile(alloc, fd, p, "qpk-env", "x\n");
            _ = try ensureOptionalEnvFile(alloc, fd, p, "qpk-env2", "y\n");
            _ = try unwrapOptionalRc(ensureLineInExistingRcFileImpl(alloc, p, "qpk-env", "x", null));
        }
    }.body, .{ d.fd, tmp_abs });
    try std.testing.expect(runs >= 1);
}

test "unwrapOptionalRc error mapping (#1628)" {
    try std.testing.expectEqual(RcUpdateStatus.readonly, try unwrapOptionalRc(error.ReadOnlyRc));
    try std.testing.expectEqual(RcUpdateStatus.no_space, try unwrapOptionalRc(error.NoSpaceRc));
    try std.testing.expectError(error.OutOfMemory, unwrapOptionalRc(error.OutOfMemory));
    try std.testing.expectError(error.IoFailed, unwrapOptionalRc(error.IoFailed));
}

test "error-path: ensureOptionalEnvFileImpl" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);
    var d = try fsopen.openDir(a, fsopen.CWD, tmp_abs, .{ .source = .typed, .max_bytes = 0 });
    defer d.close();
    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, fd: fsopen.Fd, p: []const u8) !void {
            _ = try ensureOptionalEnvFileImpl(alloc, fd, p, "qpk-env-impl", "x\n");
        }
    }.body, .{ d.fd, tmp_abs });
    try std.testing.expect(runs >= 1);
}

test "error-path: ensureLineInExistingRcFileImpl" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);
    try std.testing.expectEqual(RcUpdateStatus.updated, try ensureLineInRcFile(a, tmp_abs, ".bashrc", "x", null));
    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, p: []const u8) !void {
            try std.testing.expectEqual(RcUpdateStatus.unchanged, try ensureLineInExistingRcFileImpl(alloc, p, ".bashrc", "x", null));
        }
    }.body, .{tmp_abs});
    try std.testing.expect(runs >= 1);
}
