// SPDX-License-Identifier: Apache-2.0
//! Single owner for the per-user read-only content-addressed Quickpack store (#1272, Design v1.4).
//!
//! Layout under `$QUICKPACK_HOME/store/` (default `$HOME/.quickpack/store/`, owner-only `0700`):
//! - `.lock`: single advisory `flock(2)` lock file (`LOCK_SH` during installs/clones,
//!   `LOCK_EX` during `qpk store gc` and `.staging/` sweep).
//! - `.staging/<tmp>/`: ephemeral per-operation staging directories on the same filesystem, and the
//!   large temporary folders of `TempFolder`.
//! - `src/<prepared_sha256>/`: immutable read-only source entries (`tree/` + `marker`, and `origin` for
//!   a package that qpk has adapted).
//! - `built/<build_key>/`: immutable read-only built entries (`tree/` + `marker`), where
//!   `build_key` is the exact build key from `approval.zig`.
//!
//! Path-isolation invariant: no `$QUICKPACK_HOME/store/...` path is ever written to
//! `quickpack.lock`, `quickpack.yaml`, `qpk run` environment, or `qpk path` output.
const std = @import("std");
const fsopen = @import("fsopen");
const process_scope = @import("process_scope.zig");
const manifest = @import("manifest.zig");
const home_env_mod = @import("home_env.zig");
const receipt_mod = @import("receipt.zig");
const lock_reader = @import("lock_reader.zig");
const store = @import("store.zig");
const ADAPTER_REVISION = @import("adapter.zig").ADAPTER_REVISION;

const Allocator = std.mem.Allocator;

pub const MARKER_MAX_BYTES: usize = 2048;

/// Renames that a publish tries before it gives up on an entry name.
const PUBLISH_ATTEMPTS = 8;

pub const Error = error{
    OutOfMemory,
    InvalidHome,
    PathEscape,
    StoreCorrupted,
    ReadOnlyStore,
    NoSpace,
    AccessDenied,
    IoFailed,
};

pub const MarkerKind = enum { src, built };

pub const EntryMarker = struct {
    kind: MarkerKind,
    key: [64]u8,
    prepared_sha256: [64]u8,
    built_tree_sha256: ?[64]u8 = null,
};

/// What an adapter of qpk made a source tree from. The tree itself proves only its own digest.
/// The file `origin` beside it holds this text, and is there only if the install that stored the tree
/// had fetched the source itself. A file of its own, because older versions of qpk take a marker with
/// a new line for a damaged one.
pub const Origin = struct {
    source_sha256: *const [64]u8,
    adapter: []const u8,
    /// The adapter writes it into the package.
    package: []const u8,

    const FILE = "origin";

    fn textAlloc(self: *const Origin, a: Allocator, prepared_sha256: *const [64]u8) Allocator.Error![]u8 {
        return std.fmt.allocPrint(
            a,
            "format=v1\nsource_sha256={s}\nadapter={s}\nadapter_revision={d}\npackage={s}\nprepared_sha256={s}\n",
            .{ self.source_sha256, self.adapter, ADAPTER_REVISION, self.package, prepared_sha256 },
        );
    }
};

pub const OriginState = enum { no_entry, unknown, same };

pub const LookupOutcome = union(enum) {
    miss,
    hit: struct {
        clone_mode: fsopen.CloneMode,
        tree_sha256: [64]u8,
    },
};

pub const GcReport = struct {
    staging_removed: usize = 0,
    src_removed: usize = 0,
    src_kept: usize = 0,
    built_removed: usize = 0,
    built_kept: usize = 0,
    corrupted_removed: usize = 0,
};

pub const ReclaimOutcome = enum {
    reclaimed,
    still_referenced,
    absent,
    store_busy,
    skipped_read_only,
    skipped_no_space,
};

pub const OpenOutcome = union(enum) {
    opened: GlobalStore,
    blocked: fsopen.StorageBlock,
};

pub const PublishOutcome = union(enum) {
    published,
    blocked: fsopen.StorageBlock,
};

pub const PublishBuiltOutcome = union(enum) {
    published: [64]u8,
    blocked: fsopen.StorageBlock,
};

fn isLowerHex64(s: []const u8) bool {
    if (s.len != 64) return false;
    for (s) |c| {
        if (!((c >= '0' and c <= '9') or (c >= 'a' and c <= 'f'))) return false;
    }
    return true;
}

fn mapFsErr(err: fsopen.Error) Error {
    return switch (err) {
        fsopen.Error.OutOfMemory => error.OutOfMemory,
        fsopen.Error.IsSymlink, fsopen.Error.PathEscape, fsopen.Error.NotRegular, fsopen.Error.Changed => error.PathEscape,
        fsopen.Error.ReadOnlyFs => error.ReadOnlyStore,
        fsopen.Error.NoSpace => error.NoSpace,
        fsopen.Error.AccessDenied => error.AccessDenied,
        else => error.IoFailed,
    };
}

fn mapSubdirErr(err: fsopen.Error, name: []const u8) Error {
    if (err == fsopen.Error.IsSymlink) std.debug.print("qpk: cannot use '{s}' in the shared store: it must not be a link\n", .{name});
    return mapFsErr(err);
}

/// What to do about a folder of the store that is not there.
const MissingSubdir = enum { make, leave };

/// Null: the folder is not there, and it stays so (`.leave`, or a read-only disk in `.shared` mode).
fn openSubdirForLockMode(
    a: Allocator,
    store_dir_fd: fsopen.Fd,
    name: []const u8,
    lock_mode: fsopen.LockMode,
    missing: MissingSubdir,
    read_only: *bool,
) Error!?fsopen.Dir {
    if (missing == .leave) {
        return fsopen.openDirOptional(a, store_dir_fd, name, .{ .source = .walk, .max_bytes = 0 }) catch |err| return mapSubdirErr(err, name);
    }
    if (lock_mode == .shared) {
        const res = fsopen.classifyStorageResult(
            fsopen.Dir,
            fsopen.createAndOpenDirAt(a, store_dir_fd, name, 0o700),
        ) catch |err| return mapSubdirErr(err, name);
        return switch (res) {
            .ok => |d| d,
            .blocked => |sb| switch (sb) {
                .read_only => {
                    read_only.* = true;
                    return null;
                },
                .no_space => error.NoSpace,
            },
        };
    }
    return fsopen.createAndOpenDirAt(a, store_dir_fd, name, 0o700) catch |err| return mapSubdirErr(err, name);
}

fn storageBlockToErr(sb: fsopen.StorageBlock) Error {
    return switch (sb) {
        .read_only => error.ReadOnlyStore,
        .no_space => error.NoSpace,
    };
}

/// The one decision which errors an optional write to the store may skip (#1628): a read-only or a
/// full disk, whatever step met it. Every other error stays an error.
fn storageBlockOf(err: Error) ?fsopen.StorageBlock {
    return switch (err) {
        error.ReadOnlyStore => .read_only,
        error.NoSpace => .no_space,
        else => null,
    };
}

const HomeAnchor = struct {
    home_path: []u8,
    dir: fsopen.Dir,

    fn deinit(self: *HomeAnchor, a: Allocator) void {
        self.dir.close();
        a.free(self.home_path);
    }
};

/// Single-owner audited `.typed` anchor for `$QUICKPACK_HOME` (`0700`), classifying
/// `ReadOnlyFs` / `NoSpace` into `.blocked` via `fsopen.classifyStorageResult` (#1628).
fn openHomeDir(a: Allocator, home_env: home_env_mod.HomeEnv) Error!fsopen.StorageOutcome(HomeAnchor) {
    const home = home_env_mod.quickpackHome(a, home_env) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidHome,
    };
    errdefer a.free(home);
    if (!std.fs.path.isAbsolute(home)) return error.InvalidHome;

    const dir_res = fsopen.classifyStorageResult(
        fsopen.Dir,
        fsopen.makeDirBeneath(a, fsopen.CWD, home, .{ .source = .typed, .max_bytes = 0 }),
    ) catch |err| return mapFsErr(err);
    switch (dir_res) {
        .ok => |dir_val| {
            var home_dir = dir_val;
            errdefer home_dir.close();
            fsopen.tryChmodFd(home_dir.fd, 0o700);
            return .{ .ok = .{ .home_path = home, .dir = home_dir } };
        },
        .blocked => |sb| {
            a.free(home);
            return .{ .blocked = sb };
        },
    }
}

fn openHomeDirStrict(a: Allocator, home_env: home_env_mod.HomeEnv) Error!HomeAnchor {
    return switch (try openHomeDir(a, home_env)) {
        .ok => |anc| anc,
        .blocked => |sb| storageBlockToErr(sb),
    };
}

fn parseMarker(bytes: []const u8) ?EntryMarker {
    var fmt_ok = false;
    var kind_opt: ?MarkerKind = null;
    var key_opt: ?[64]u8 = null;
    var prep_opt: ?[64]u8 = null;
    var built_opt: ?[64]u8 = null;

    var lines = std.mem.splitScalar(u8, bytes, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (line.len == 0) continue;
        const eq = std.mem.indexOfScalar(u8, line, '=') orelse return null;
        const k = line[0..eq];
        const v = line[eq + 1 ..];
        if (std.mem.eql(u8, k, "format")) {
            if (!std.mem.eql(u8, v, "v1")) return null;
            fmt_ok = true;
        } else if (std.mem.eql(u8, k, "kind")) {
            if (std.mem.eql(u8, v, "src")) {
                kind_opt = .src;
            } else if (std.mem.eql(u8, v, "built")) {
                kind_opt = .built;
            } else return null;
        } else if (std.mem.eql(u8, k, "build_key") or std.mem.eql(u8, k, "key")) {
            if (!isLowerHex64(v)) return null;
            key_opt = v[0..64].*;
        } else if (std.mem.eql(u8, k, "prepared_sha256")) {
            if (!isLowerHex64(v)) return null;
            prep_opt = v[0..64].*;
        } else if (std.mem.eql(u8, k, "built_tree_sha256")) {
            if (!isLowerHex64(v)) return null;
            built_opt = v[0..64].*;
        } else {
            return null;
        }
    }
    if (!fmt_ok) return null;
    const kind = kind_opt orelse return null;
    const prep = prep_opt orelse return null;
    return switch (kind) {
        .src => .{
            .kind = .src,
            .key = key_opt orelse prep,
            .prepared_sha256 = prep,
            .built_tree_sha256 = null,
        },
        .built => .{
            .kind = .built,
            .key = key_opt orelse return null,
            .prepared_sha256 = prep,
            .built_tree_sha256 = built_opt orelse return null,
        },
    };
}

fn formatSrcMarker(a: Allocator, prepared_sha256: *const [64]u8) Allocator.Error![]u8 {
    return std.fmt.allocPrint(a, "format=v1\nkind=src\nkey={s}\nprepared_sha256={s}\n", .{ prepared_sha256, prepared_sha256 });
}

fn formatBuiltMarker(
    a: Allocator,
    build_key: *const [64]u8,
    prepared_sha256: *const [64]u8,
    built_tree_sha256: *const [64]u8,
) Allocator.Error![]u8 {
    return std.fmt.allocPrint(
        a,
        "format=v1\nkind=built\nbuild_key={s}\nprepared_sha256={s}\nbuilt_tree_sha256={s}\n",
        .{ build_key, prepared_sha256, built_tree_sha256 },
    );
}

fn hashTreeFd(a: Allocator, dir_fd: fsopen.Fd) Error![64]u8 {
    const fetcher = @import("fetcher.zig");
    return fetcher.hashTreeFdRestoreOwnerWrite(a, dir_fd) catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.PathEscape => error.PathEscape,
        else => error.IoFailed,
    };
}

/// Returns `$QUICKPACK_HOME/store` (caller owns returned slice).
pub fn storeRootPath(a: Allocator, home_env: home_env_mod.HomeEnv) Error![]u8 {
    const home = home_env_mod.quickpackHome(a, home_env) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidHome,
    };
    defer a.free(home);
    if (!std.fs.path.isAbsolute(home)) return error.InvalidHome;
    return std.fmt.allocPrint(a, "{s}/store", .{home});
}

/// Ensures `$QUICKPACK_HOME` (`0700`) and `$QUICKPACK_HOME/global` (`0700`) exist via `fsopen`
/// (optionally auto-initializing `quickpack.yaml` if absent) and returns `$QUICKPACK_HOME/global`.
pub fn ensureGlobalProjectDir(a: Allocator, home_env: home_env_mod.HomeEnv, auto_init_manifest: bool) Error![]u8 {
    var anchor = try openHomeDirStrict(a, home_env);
    defer anchor.deinit(a);

    var global_dir = fsopen.createAndOpenDirAt(a, anchor.dir.fd, home_env_mod.GLOBAL_DIR, 0o700) catch |err| return mapFsErr(err);
    defer global_dir.close();
    fsopen.tryChmodFd(global_dir.fd, 0o700);

    if (auto_init_manifest) {
        const existing = fsopen.statOptional(a, global_dir.fd, manifest.MANIFEST_FILE, .{ .source = .project, .max_bytes = 0 }, .file) catch |err| return mapFsErr(err);
        if (existing == null) {
            @import("activation.zig").checkpoint("pause:before-manifest-create") catch return error.IoFailed;
            const init_yaml = "package:\n  name: global\n  version: 0.0.0\n";
            // Another command may have written the first user package meanwhile: its file stays.
            _ = fsopen.createNewFile(a, global_dir.fd, manifest.MANIFEST_FILE, init_yaml) catch |err| return mapFsErr(err);
        }
    }

    return std.fmt.allocPrint(a, "{s}/" ++ home_env_mod.GLOBAL_DIR, .{anchor.home_path});
}

/// A checked store entry, held open: a copy from `tree` is a copy of what was checked, also if
/// another process moves the entry away.
const VerifiedEntry = struct {
    marker: EntryMarker,
    tree: fsopen.Dir,

    fn treeSha256(self: *const VerifiedEntry) [64]u8 {
        return switch (self.marker.kind) {
            .src => self.marker.prepared_sha256,
            .built => self.marker.built_tree_sha256.?,
        };
    }
};

pub const GlobalStore = struct {
    allocator: Allocator,
    store_dir: fsopen.Dir,
    src_dir: ?fsopen.Dir = null,
    built_dir: ?fsopen.Dir = null,
    staging_dir: ?fsopen.Dir = null,
    lock: ?fsopen.FileLock = null,
    read_only: bool = false,
    clone_opts: fsopen.CloneOptions = .{ .preserve_relative_symlinks = true },

    /// Opens `$QUICKPACK_HOME/store/` returning `.blocked` on `EROFS` / `ENOSPC` instead of
    /// failing (never swallows `AccessDenied`, `PathEscape`, `OutOfMemory`, or `IoFailed`; #1628).
    pub fn openOptionalOnStorageBlock(a: Allocator, home_env: home_env_mod.HomeEnv, lock_mode: fsopen.LockMode) Error!OpenOutcome {
        const gs = openEvery(a, home_env, lock_mode, .make) catch |err| {
            return .{ .blocked = storageBlockOf(err) orelse return err };
        };
        return .{ .opened = gs };
    }

    /// All steps of opening the store. It returns each error as it is: the callers decide in one
    /// place what a read-only or a full disk means.
    fn openEvery(a: Allocator, home_env: home_env_mod.HomeEnv, lock_mode: fsopen.LockMode, missing: MissingSubdir) Error!GlobalStore {
        var anchor = try openHomeDirStrict(a, home_env);
        defer anchor.deinit(a);

        var store_dir = fsopen.createAndOpenDirAt(a, anchor.dir.fd, "store", 0o700) catch |err| {
            if (err == fsopen.Error.IsSymlink) {
                std.debug.print("qpk: cannot use '{s}/store': the store must not be a link\n", .{anchor.home_path});
            }
            return mapFsErr(err);
        };
        errdefer store_dir.close();
        fsopen.tryChmodFd(store_dir.fd, 0o700);

        // Null: a read-only disk without a lock file, in `.shared` mode only.
        const lock_fd = fsopen.openLockFileForModeAt(a, store_dir.fd, ".lock", lock_mode) catch |err| return mapFsErr(err);
        var lock: ?fsopen.FileLock = if (lock_fd) |fd| .{ .fd = fd } else null;
        errdefer if (lock) |*l| l.release();
        if (lock_fd) |fd| {
            const exclusive = lock_mode != .shared;
            const acquired_now = fsopen.flockTry(fd, exclusive) catch |err| return mapFsErr(err);
            if (!acquired_now) {
                std.debug.print("qpk: waiting for another qpk process that uses the shared store ({s}/store/.lock)...\n", .{anchor.home_path});
                fsopen.flockBlocking(fd, exclusive) catch |err| return mapFsErr(err);
            }
        }
        var read_only = lock == null;

        var src_dir = try openSubdirForLockMode(a, store_dir.fd, "src", lock_mode, missing, &read_only);
        errdefer if (src_dir) |*d| d.close();
        var built_dir = try openSubdirForLockMode(a, store_dir.fd, "built", lock_mode, missing, &read_only);
        errdefer if (built_dir) |*d| d.close();
        const staging_dir = try openSubdirForLockMode(a, store_dir.fd, ".staging", lock_mode, missing, &read_only);

        return .{
            .allocator = a,
            .store_dir = store_dir,
            .src_dir = src_dir,
            .built_dir = built_dir,
            .staging_dir = staging_dir,
            .lock = lock,
            .read_only = read_only,
        };
    }

    /// Opens `$QUICKPACK_HOME/store/` anchored via `fsopen` (`0700` owner-only) and acquires
    /// `flock(LOCK_SH)` (for installs/clones) or `flock(LOCK_EX)` (for `gc` / `.staging/` sweep).
    ///
    /// On a read-only mount (`EROFS`), `.shared` opens read-only (with optional `.lock`, `src`,
    /// `built`, `.staging` when absent) so `qpk install --offline` / `--frozen` and read-only
    /// `qpk store gc --dry-run` succeed. On `EACCES`, ALWAYS fails closed with `error.AccessDenied`
    /// because another process may still write (#1628).
    pub fn open(a: Allocator, home_env: home_env_mod.HomeEnv, lock_mode: fsopen.LockMode) Error!GlobalStore {
        return switch (try openOptionalOnStorageBlock(a, home_env, lock_mode)) {
            .opened => |gs| gs,
            .blocked => |sb| storageBlockToErr(sb),
        };
    }

    pub fn close(self: *GlobalStore) void {
        if (self.staging_dir) |*d| d.close();
        if (self.built_dir) |*d| d.close();
        if (self.src_dir) |*d| d.close();
        if (self.lock) |*l| l.release();
        self.store_dir.close();
    }

    fn bucketDir(self: *const GlobalStore, kind: MarkerKind) ?fsopen.Dir {
        return switch (kind) {
            .src => self.src_dir,
            .built => self.built_dir,
        };
    }

    /// Checks marker and full tree digest. The caller owns the returned `tree`.
    /// `opened` gets the entry's directory in every case, for the caller to close. It stays null if
    /// there is no entry or the entry is not a directory.
    fn verifyEntryAt(
        self: *const GlobalStore,
        parent_fd: fsopen.Fd,
        bucket: []const u8,
        expected_kind: MarkerKind,
        key_hex: []const u8,
        expected_prepared: ?*const [64]u8,
        opened: *?fsopen.Dir,
    ) Error!?VerifiedEntry {
        if (!isLowerHex64(key_hex)) return error.PathEscape;
        const st_opt = fsopen.statOptional(self.allocator, parent_fd, key_hex, .{
            .source = .walk,
            .max_bytes = 0,
        }, .directory) catch |err| switch (err) {
            fsopen.Error.OutOfMemory => return error.OutOfMemory,
            else => {
                std.debug.print(
                    "qpk: store corruption detected in store/{s}/{s} ({s})\n",
                    .{ bucket, key_hex, @errorName(err) },
                );
                return error.StoreCorrupted;
            },
        };
        if (st_opt == null) return null;

        // Absent here: another install moved a damaged entry away since the check above.
        const entry_dir = (fsopen.openDirOptional(self.allocator, parent_fd, key_hex, .{
            .source = .walk,
            .max_bytes = 0,
        }) catch |err| switch (err) {
            fsopen.Error.OutOfMemory => return error.OutOfMemory,
            else => {
                std.debug.print(
                    "qpk: store corruption detected in store/{s}/{s} ({s})\n",
                    .{ bucket, key_hex, @errorName(err) },
                );
                return error.StoreCorrupted;
            },
        }) orelse return null;
        opened.* = entry_dir;

        const marker_bytes = fsopen.readAlloc(self.allocator, entry_dir.fd, "marker", .{
            .source = .project,
            .max_bytes = MARKER_MAX_BYTES,
        }) catch |err| switch (err) {
            fsopen.Error.OutOfMemory => return error.OutOfMemory,
            else => {
                std.debug.print(
                    "qpk: store corruption detected in store/{s}/{s} (missing or unreadable marker)\n",
                    .{ bucket, key_hex },
                );
                return error.StoreCorrupted;
            },
        };
        defer self.allocator.free(marker_bytes);

        const marker = parseMarker(marker_bytes) orelse {
            std.debug.print(
                "qpk: store corruption detected in store/{s}/{s} (malformed marker)\n",
                .{ bucket, key_hex },
            );
            return error.StoreCorrupted;
        };
        if (marker.kind != expected_kind or !std.mem.eql(u8, &marker.key, key_hex)) {
            std.debug.print(
                "qpk: store corruption detected in store/{s}/{s} (marker key mismatch)\n",
                .{ bucket, key_hex },
            );
            return error.StoreCorrupted;
        }
        if (expected_prepared) |ep| {
            if (!std.mem.eql(u8, &marker.prepared_sha256, ep)) {
                std.debug.print(
                    "qpk: store corruption detected in store/{s}/{s} (prepared digest mismatch)\n",
                    .{ bucket, key_hex },
                );
                return error.StoreCorrupted;
            }
        }

        var tree_dir = fsopen.openDirBeneath(self.allocator, entry_dir.fd, "tree") catch |err| switch (err) {
            fsopen.Error.OutOfMemory => return error.OutOfMemory,
            else => {
                std.debug.print(
                    "qpk: store corruption detected in store/{s}/{s} (missing tree/)\n",
                    .{ bucket, key_hex },
                );
                return error.StoreCorrupted;
            },
        };
        errdefer tree_dir.close();

        const actual_hash = hashTreeFd(self.allocator, tree_dir.fd) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                std.debug.print(
                    "qpk: store corruption detected in store/{s}/{s} (unreadable tree/)\n",
                    .{ bucket, key_hex },
                );
                return error.StoreCorrupted;
            },
        };
        const expected_tree = switch (expected_kind) {
            .src => &marker.prepared_sha256,
            .built => &marker.built_tree_sha256.?,
        };
        if (!std.mem.eql(u8, &actual_hash, expected_tree)) {
            std.debug.print(
                "qpk: store corruption detected in store/{s}/{s} (tree digest mismatch: expected {s}, got {s})\n",
                .{ bucket, key_hex, expected_tree, &actual_hash },
            );
            return error.StoreCorrupted;
        }
        return .{ .marker = marker, .tree = tree_dir };
    }

    /// Single owner of damaged entries (#1877): every lookup of an install goes through here.
    /// Returns the checked entry, or null if there is none.
    /// Online, a damaged entry is moved away and counts as absent, so the package is got again.
    /// Offline, nothing changes: names the package and the repair, and returns `StoreCorrupted`.
    fn openOrDropDamaged(
        self: *const GlobalStore,
        kind: MarkerKind,
        key: *const [64]u8,
        prepared_sha256: *const [64]u8,
        package: []const u8,
        offline: bool,
    ) Error!?VerifiedEntry {
        const bucket = self.bucketDir(kind) orelse return null;
        var opened: ?fsopen.Dir = null;
        defer if (opened) |*d| d.close();
        return self.verifyEntryAt(bucket.fd, @tagName(kind), kind, key, prepared_sha256, &opened) catch |err| {
            if (err != error.StoreCorrupted) return err;
            if (offline) {
                std.debug.print(
                    "qpk: the stored copy of '{s}' is damaged; run {f} without `--offline` to replace it\n",
                    .{ package, process_scope.here(&.{.{ .id = .install }}) },
                );
                return err;
            }
            try self.moveDamagedAway(bucket.fd, key, if (opened) |d| d.fd else null, package);
            return null;
        };
    }

    /// Needs the exclusive store lock.
    fn removeForGc(self: *const GlobalStore, bucket_fd: fsopen.Fd, name: []const u8) Error!void {
        const staging = self.staging_dir orelse return error.ReadOnlyStore;
        try removeEntryLocked(self.allocator, bucket_fd, name, staging.fd);
    }

    /// `seen`: the damaged entry, open. If another install has replaced it by now, nothing is removed.
    fn moveDamagedAway(self: *const GlobalStore, bucket_fd: fsopen.Fd, key: *const [64]u8, seen: ?fsopen.Fd, package: []const u8) Error!void {
        const removed: fsopen.StorageOutcome(bool) = if (self.staging_dir) |staging|
            fsopen.classifyStorageResult(
                bool,
                fsopen.removeTreeViaStagingAt(self.allocator, bucket_fd, key, staging.fd, .{ .seen = seen }),
            ) catch |err| return mapFsErr(err)
        else
            .{ .blocked = .read_only };
        std.debug.print("qpk: the stored copy of '{s}' is damaged; {s}\n", .{ package, switch (removed) {
            .ok => "replacing it",
            .blocked => "the store cannot be written, so this install does not use it",
        } });
    }

    fn isEntryValidForGc(
        self: *const GlobalStore,
        parent_fd: fsopen.Fd,
        expected_kind: MarkerKind,
        key_hex: []const u8,
    ) Error!bool {
        if (!isLowerHex64(key_hex)) return false;
        const entry_stat = (fsopen.statOptional(self.allocator, parent_fd, key_hex, .{
            .source = .walk,
            .max_bytes = 0,
        }, .directory) catch |err| return mapFsErr(err)) orelse return false;
        _ = entry_stat;
        var entry_dir = fsopen.openDirBeneath(self.allocator, parent_fd, key_hex) catch |err| return mapFsErr(err);
        defer entry_dir.close();

        const marker_bytes = (fsopen.readOptional(self.allocator, entry_dir.fd, "marker", .{
            .source = .project,
            .max_bytes = MARKER_MAX_BYTES,
        }) catch |err| return mapFsErr(err)) orelse return false;
        defer self.allocator.free(marker_bytes);

        const marker = parseMarker(marker_bytes) orelse return false;
        if (marker.kind != expected_kind or !std.mem.eql(u8, &marker.key, key_hex)) return false;

        const tree_stat = (fsopen.statOptional(self.allocator, entry_dir.fd, "tree", .{
            .source = .walk,
            .max_bytes = 0,
        }, .directory) catch |err| return mapFsErr(err)) orelse return false;
        _ = tree_stat;
        var tree_dir = fsopen.openDirBeneath(self.allocator, entry_dir.fd, "tree") catch |err| return mapFsErr(err);
        defer tree_dir.close();

        const actual_hash = try hashTreeFd(self.allocator, tree_dir.fd);
        const expected_tree = switch (expected_kind) {
            .src => &marker.prepared_sha256,
            .built => &marker.built_tree_sha256.?,
        };
        return std.mem.eql(u8, &actual_hash, expected_tree);
    }

    /// For `--offline`: true if `store/src/<prepared_sha256>/` exists and passes the full check.
    /// A damaged entry of `package` is an error (`openOrDropDamaged`).
    pub fn hasValidSrcOffline(self: *const GlobalStore, prepared_sha256: *const [64]u8, package: []const u8) Error!bool {
        var entry = (try self.openOrDropDamaged(.src, prepared_sha256, prepared_sha256, package, true)) orelse return false;
        entry.tree.close();
        return true;
    }

    /// Looks up the entry `key` of `package`, checks its marker and full tree digest, and CoW-clones
    /// (or copies) its `tree/` into the empty directory `dst_dir_fd`. A damaged entry is a miss
    /// online and an error offline (`openOrDropDamaged`). `prepared_sha256` equals `key` for `.src`.
    pub fn cloneOrDropDamaged(
        self: *const GlobalStore,
        kind: MarkerKind,
        key: *const [64]u8,
        prepared_sha256: *const [64]u8,
        dst_dir_fd: fsopen.Fd,
        package: []const u8,
        offline: bool,
    ) Error!LookupOutcome {
        var entry = (try self.openOrDropDamaged(kind, key, prepared_sha256, package, offline)) orelse return .miss;
        defer entry.tree.close();
        const mode = fsopen.cloneOrCopyTreeAt(self.allocator, entry.tree.fd, dst_dir_fd, self.clone_opts) catch |err| return mapFsErr(err);
        return .{ .hit = .{ .clone_mode = mode, .tree_sha256 = entry.treeSha256() } };
    }

    /// Whether `store/src/<prepared_sha256>/` says that it was made from `origin`. An `origin` file that
    /// is missing, damaged or about something else is `.unknown`, never an error. Does not check the tree.
    pub fn srcOrigin(self: *const GlobalStore, prepared_sha256: *const [64]u8, origin: *const Origin) Allocator.Error!OriginState {
        const bucket = self.bucketDir(.src) orelse return .no_entry;
        const opened = fsopen.openDirOptional(self.allocator, bucket.fd, prepared_sha256, .{ .source = .walk, .max_bytes = 0 }) catch |err|
            return if (err == fsopen.Error.OutOfMemory) error.OutOfMemory else .unknown;
        var entry = opened orelse return .no_entry;
        defer entry.close();
        return if (try self.hasOrigin(entry.fd, prepared_sha256, origin)) .same else .unknown;
    }

    fn hasOrigin(self: *const GlobalStore, entry_fd: fsopen.Fd, prepared_sha256: *const [64]u8, origin: *const Origin) Allocator.Error!bool {
        const want = try origin.textAlloc(self.allocator, prepared_sha256);
        defer self.allocator.free(want);
        const have = fsopen.readAlloc(self.allocator, entry_fd, Origin.FILE, .{ .source = .project, .max_bytes = MARKER_MAX_BYTES }) catch |err|
            return if (err == fsopen.Error.OutOfMemory) error.OutOfMemory else false;
        defer self.allocator.free(have);
        return std.mem.eql(u8, have, want);
    }

    /// Like `publishSrc`, returning `.blocked` on `EROFS`/`ENOSPC` instead of aborting so
    /// optional shared-store cache population degrades cleanly (#1628).
    /// `origin`: only for a tree that an adapter made from a source that this install has fetched.
    pub fn tryPublishSrc(
        self: *const GlobalStore,
        prepared_sha256: *const [64]u8,
        src_tree_fd: fsopen.Fd,
        package: []const u8,
        origin: ?*const Origin,
    ) Error!PublishOutcome {
        _ = self.publish(.src, prepared_sha256, prepared_sha256, src_tree_fd, package, origin) catch |err|
            return .{ .blocked = storageBlockOf(err) orelse return err };
        return .published;
    }

    /// Atomically publishes `src_tree_fd` into `store/src/<prepared_sha256>/` using the
    /// Design v1.4 publish order: populate `.staging/<tmp>/tree` -> write `marker` ->
    /// chmod children read-only -> `flushAndMoveTreeAt` (recursive fsync, then `RENAME_EXCL` /
    /// `RENAME_NOREPLACE`) -> lock down root `0555` + fsync parent.
    /// On `EEXIST`, verifies the existing entry: a good one wins and staging is discarded, a damaged
    /// one is replaced (`openOrDropDamaged`).
    pub fn publishSrc(
        self: *const GlobalStore,
        prepared_sha256: *const [64]u8,
        src_tree_fd: fsopen.Fd,
    ) Error!void {
        _ = try self.publish(.src, prepared_sha256, prepared_sha256, src_tree_fd, prepared_sha256, null);
    }

    /// Like `publishBuilt`, returning `.blocked` on `EROFS`/`ENOSPC` instead of aborting so
    /// optional shared-store cache population degrades cleanly (#1628).
    pub fn tryPublishBuilt(
        self: *const GlobalStore,
        build_key: *const [64]u8,
        prepared_sha256: *const [64]u8,
        built_tree_fd: fsopen.Fd,
        package: []const u8,
    ) Error!PublishBuiltOutcome {
        const digest = self.publish(.built, build_key, prepared_sha256, built_tree_fd, package, null) catch |err|
            return .{ .blocked = storageBlockOf(err) orelse return err };
        return .{ .published = digest };
    }

    /// Atomically publishes `built_tree_fd` into `store/built/<build_key>/` and returns the
    /// verified `built_tree_sha256` of the published (or concurrently winning) store entry.
    pub fn publishBuilt(
        self: *const GlobalStore,
        build_key: *const [64]u8,
        prepared_sha256: *const [64]u8,
        built_tree_fd: fsopen.Fd,
    ) Error![64]u8 {
        return self.publish(.built, build_key, prepared_sha256, built_tree_fd, build_key, null);
    }

    /// Returns the digest of the published entry, or of the good entry that was there first.
    /// With `origin`, an entry that does not have it is replaced as a whole: nothing is added to it.
    fn publish(
        self: *const GlobalStore,
        kind: MarkerKind,
        key_hex: *const [64]u8,
        prepared_sha256: *const [64]u8,
        input_tree_fd: fsopen.Fd,
        package: []const u8,
        origin: ?*const Origin,
    ) Error![64]u8 {
        if (!isLowerHex64(key_hex) or !isLowerHex64(prepared_sha256)) return error.PathEscape;
        if (self.read_only) return error.ReadOnlyStore;
        const target_parent = self.bucketDir(kind) orelse return error.ReadOnlyStore;
        const staging_dir = self.staging_dir orelse return error.ReadOnlyStore;

        const stg_name = fsopen.makeTempDirAt(self.allocator, staging_dir.fd, "s-") catch |err| return mapFsErr(err);
        defer self.allocator.free(stg_name);
        var keep_staging = false;
        defer if (!keep_staging) {
            fsopen.deleteTreeBestEffortAt(self.allocator, staging_dir.fd, stg_name);
        };

        var stg_entry = fsopen.openDirBeneath(self.allocator, staging_dir.fd, stg_name) catch |err| return mapFsErr(err);
        defer stg_entry.close();

        const tree_digest = digest: {
            var stg_tree = fsopen.createAndOpenDirAt(self.allocator, stg_entry.fd, "tree", 0o755) catch |err| return mapFsErr(err);
            defer stg_tree.close();
            _ = fsopen.cloneOrCopyTreeAt(self.allocator, input_tree_fd, stg_tree.fd, self.clone_opts) catch |err| return mapFsErr(err);
            break :digest try hashTreeFd(self.allocator, stg_tree.fd);
        };
        if (kind == .src and !std.mem.eql(u8, &tree_digest, prepared_sha256)) {
            const fetcher = @import("fetcher.zig");
            const raw_digest = fetcher.hashTreeFd(self.allocator, input_tree_fd) catch |err| return switch (err) {
                fetcher.FetchError.OutOfMemory => error.OutOfMemory,
                else => error.StoreCorrupted,
            };
            if (std.mem.eql(u8, &raw_digest, prepared_sha256)) {
                std.debug.print("qpk: note: '{s}' was not put into the shared store: it has a file or folder that its owner may not write, so an install with --offline cannot take it from there\n", .{package});
                return prepared_sha256.*;
            }
            std.debug.print("qpk: the files of '{s}' changed while they were written to the shared store\n", .{package});
            return error.StoreCorrupted;
        }

        const marker_bytes = switch (kind) {
            .src => try formatSrcMarker(self.allocator, prepared_sha256),
            .built => try formatBuiltMarker(self.allocator, key_hex, prepared_sha256, &tree_digest),
        };
        defer self.allocator.free(marker_bytes);
        fsopen.replaceFile(self.allocator, stg_entry.fd, "marker", marker_bytes, .{
            .source = .project,
            .max_bytes = 0,
        }) catch |err| return mapFsErr(err);
        if (origin) |o| {
            const origin_bytes = try o.textAlloc(self.allocator, prepared_sha256);
            defer self.allocator.free(origin_bytes);
            fsopen.replaceFile(self.allocator, stg_entry.fd, Origin.FILE, origin_bytes, .{ .source = .project, .max_bytes = 0 }) catch |err| return mapFsErr(err);
        }

        fsopen.chmodTreeChildrenReadOnlyAt(self.allocator, stg_entry.fd) catch |err| return mapFsErr(err);

        const key_z = try self.allocator.dupeSentinel(u8, key_hex, 0);
        defer self.allocator.free(key_z);
        // A second try is needed only if the name held an entry that is replaced or another install just moved one.
        for (0..PUBLISH_ATTEMPTS) |_| {
            const outcome = fsopen.flushAndMoveTreeAt(self.allocator, staging_dir.fd, stg_name, target_parent.fd, key_z, .put_new) catch |err| return mapFsErr(err);
            switch (outcome) {
                .renamed => {
                    keep_staging = true;
                    fsopen.chmodFd(stg_entry.fd, 0o555) catch |err| return mapFsErr(err);
                    @import("activation.zig").checkpoint("enospc:store-published") catch return error.NoSpace;
                    _ = fsopen.syncFd(target_parent.fd) catch |err| return mapFsErr(err);
                    return tree_digest;
                },
                .already_exists => {
                    var winner = (try self.openOrDropDamaged(kind, key_hex, prepared_sha256, package, false)) orelse continue;
                    winner.tree.close();
                    if (origin) |o| {
                        var seen = (fsopen.openDirOptional(self.allocator, target_parent.fd, key_hex, .{ .source = .walk, .max_bytes = 0 }) catch |err| return mapFsErr(err)) orelse continue;
                        defer seen.close();
                        if (!try self.hasOrigin(seen.fd, prepared_sha256, o)) {
                            // Another install may still copy from it, so it stays in `.staging/` until a
                            // sweep has the store for itself.
                            const moved = fsopen.moveToStagingAt(self.allocator, target_parent.fd, key_hex, staging_dir.fd, .{ .seen = seen.fd }) catch |err| return mapFsErr(err);
                            if (moved) |name| self.allocator.free(name);
                            continue;
                        }
                    }
                    return winner.treeSha256();
                },
            }
        }
        std.debug.print("qpk: the stored copy of '{s}' cannot be replaced; run {f}\n", .{ package, process_scope.here(&.{.{ .id = .store_gc }}) });
        return error.StoreCorrupted;
    }

    /// Opportunistically sweeps orphaned `.staging/` directories ONLY if a non-blocking
    /// `flock(LOCK_EX | LOCK_NB)` succeeds (never while any other install holds `LOCK_SH`).
    /// Returns 0 cleanly when `$QUICKPACK_HOME/store` is on a read-only or full filesystem (#1628).
    pub fn trySweepStaging(a: Allocator, home_env: home_env_mod.HomeEnv) Error!usize {
        const home_res = try openHomeDir(a, home_env);
        var anchor = switch (home_res) {
            .ok => |anc| anc,
            .blocked => return 0,
        };
        defer anchor.deinit(a);
        const st_opt = fsopen.statOptional(a, anchor.dir.fd, "store", .{ .source = .walk, .max_bytes = 0 }, .directory) catch |err| return mapFsErr(err);
        if (st_opt == null) return 0;
        var store_dir = fsopen.openDirBeneath(a, anchor.dir.fd, "store") catch |err| return mapFsErr(err);
        defer store_dir.close();
        const lock_res = fsopen.classifyStorageResult(
            ?fsopen.FileLock,
            fsopen.openAndLockAt(a, store_dir.fd, ".lock", .try_exclusive),
        ) catch |err| return mapFsErr(err);
        var lock = switch (lock_res) {
            .ok => |lk_opt| lk_opt orelse return 0,
            .blocked => return 0,
        };
        defer lock.release();
        const stg_opt = fsopen.statOptional(a, store_dir.fd, ".staging", .{ .source = .walk, .max_bytes = 0 }, .directory) catch |err| return mapFsErr(err);
        if (stg_opt == null) return 0;
        var stg_dir = fsopen.openDirBeneath(a, store_dir.fd, ".staging") catch |err| return mapFsErr(err);
        defer stg_dir.close();
        return sweepDirEntries(a, stg_dir.fd, false);
    }

    /// Refreshes an existing `store/built/<build_key>/` entry after `qpk install --rebuild`
    /// ONLY if a non-blocking `flock(LOCK_EX | LOCK_NB)` can be acquired (so concurrent
    /// installers holding `LOCK_SH` are never disrupted). Skips with a note on `EROFS`/`ENOSPC`.
    pub fn tryRefreshBuiltOnRebuild(
        a: Allocator,
        home_env: home_env_mod.HomeEnv,
        build_key: *const [64]u8,
        prepared_sha256: *const [64]u8,
        built_tree_fd: fsopen.Fd,
    ) Error!void {
        refreshBuilt(a, home_env, build_key, prepared_sha256, built_tree_fd) catch |err| {
            const sb = storageBlockOf(err) orelse return err;
            std.debug.print(
                "qpk: note: skipped shared-store build refresh ({s}); project install already committed\n",
                .{if (sb == .read_only) "read-only store" else "no space left on device"},
            );
        };
    }

    fn refreshBuilt(
        a: Allocator,
        home_env: home_env_mod.HomeEnv,
        build_key: *const [64]u8,
        prepared_sha256: *const [64]u8,
        built_tree_fd: fsopen.Fd,
    ) Error!void {
        var anchor = try openHomeDirStrict(a, home_env);
        defer anchor.deinit(a);
        const st_opt = fsopen.statOptional(a, anchor.dir.fd, "store", .{ .source = .walk, .max_bytes = 0 }, .directory) catch |err| return mapFsErr(err);
        if (st_opt == null) return;
        var store_dir = fsopen.openDirBeneath(a, anchor.dir.fd, "store") catch |err| return mapFsErr(err);
        defer store_dir.close();
        const lock_opt = fsopen.openAndLockAt(a, store_dir.fd, ".lock", .try_exclusive) catch |err| return mapFsErr(err);
        var lock = lock_opt orelse {
            std.debug.print("qpk: shared store is busy; refreshed project build only (shared store entry kept until next --rebuild)\n", .{});
            return;
        };
        defer lock.release();
        var src_dir = fsopen.createAndOpenDirAt(a, store_dir.fd, "src", 0o700) catch |err| return mapFsErr(err);
        defer src_dir.close();
        var built_dir = fsopen.createAndOpenDirAt(a, store_dir.fd, "built", 0o700) catch |err| return mapFsErr(err);
        defer built_dir.close();
        var staging_dir = fsopen.createAndOpenDirAt(a, store_dir.fd, ".staging", 0o700) catch |err| return mapFsErr(err);
        defer staging_dir.close();
        // Stage the replacement tree in `.staging/` BEFORE removing the existing `built/<key>`
        // entry so an ENOSPC/EROFS error during copy/marker/fsync leaves the prior cached build
        // intact (#1628 point 2).
        const stg_name = fsopen.makeTempDirAt(a, staging_dir.fd, "refresh-") catch |err| return mapFsErr(err);
        defer a.free(stg_name);
        var keep_staging = false;
        defer if (!keep_staging) {
            fsopen.deleteTreeBestEffortAt(a, staging_dir.fd, stg_name);
        };
        var stg_entry = fsopen.openDirBeneath(a, staging_dir.fd, stg_name) catch |err| return mapFsErr(err);
        defer stg_entry.close();
        const tree_digest = digest: {
            var stg_tree = fsopen.createAndOpenDirAt(a, stg_entry.fd, "tree", 0o755) catch |err| return mapFsErr(err);
            defer stg_tree.close();
            _ = fsopen.cloneOrCopyTreeAt(a, built_tree_fd, stg_tree.fd, .{}) catch |err| return mapFsErr(err);
            break :digest try hashTreeFd(a, stg_tree.fd);
        };

        const marker_bytes = try formatBuiltMarker(a, build_key, prepared_sha256, &tree_digest);
        defer a.free(marker_bytes);
        fsopen.replaceFile(a, stg_entry.fd, "marker", marker_bytes, .{
            .source = .project,
            .max_bytes = 0,
        }) catch |err| return mapFsErr(err);
        fsopen.chmodTreeChildrenReadOnlyAt(a, stg_entry.fd) catch |err| return mapFsErr(err);

        const key_z = try a.dupeSentinel(u8, build_key, 0);
        defer a.free(key_z);
        // The first try finds the old build, after the new one is on the disk. Only then the old one goes.
        for (0..2) |_| {
            const outcome = fsopen.flushAndMoveTreeAt(a, staging_dir.fd, stg_name, built_dir.fd, key_z, .put_new) catch |err| return mapFsErr(err);
            if (outcome == .renamed) {
                keep_staging = true;
                fsopen.chmodDirNoFollowAtZ(built_dir.fd, key_z, 0o555) catch |err| return mapFsErr(err);
                _ = fsopen.syncFd(built_dir.fd) catch |err| return mapFsErr(err);
                return;
            }
            _ = fsopen.removeTreeViaStagingAt(a, built_dir.fd, build_key, staging_dir.fd, .any) catch |err| return mapFsErr(err);
        }
    }
};

/// Removes a store entry. The caller holds the exclusive store lock. If the volume is so full that
/// not even the move to staging fits, or there is no staging folder (null), it deletes the entry
/// where it is: a kill then leaves a damaged entry, which the next `store gc` removes.
/// `activation.trashSlot` makes the same choice for a project on its own, because there the order of
/// the deletion matters: the lock file goes first. An entry here has no such file.
fn removeEntryLocked(a: Allocator, bucket_fd: fsopen.Fd, name: []const u8, staging_fd: ?fsopen.Fd) Error!void {
    if (staging_fd) |staging| {
        const moved = fsopen.classifyStorageResult(
            bool,
            fsopen.removeTreeViaStagingAt(a, bucket_fd, name, staging, .any),
        ) catch |err| return mapFsErr(err);
        switch (moved) {
            .ok => return,
            .blocked => |sb| if (sb == .read_only) return error.ReadOnlyStore,
        }
    }
    _ = fsopen.removeTreeAt(a, bucket_fd, name) catch |err| return mapFsErr(err);
}

/// A folder for large temporary files that belong to no project: an archive that is only checked, or
/// the work of `qpk publish`. It is in `.staging/` of the shared store, so after a kill the next
/// sweep of the store removes it. It holds the store lock (`LOCK_SH`) while it is in use: a sweep
/// takes `LOCK_EX`.
/// Without a store that can be written it is in `fallback_parent`, where only the system cleans up.
/// This never makes a store.
pub const TempFolder = struct {
    allocator: Allocator,
    path: []u8,
    gs: ?GlobalStore,

    pub fn open(a: Allocator, home_env: home_env_mod.HomeEnv, fallback_parent: []const u8) Error!TempFolder {
        if (openInStore(a, home_env)) |in_store| {
            if (in_store) |folder| return folder;
        } else |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            // The store only helps to clean up. The command works without it.
            else => {},
        }
        const base = std.mem.trimEnd(u8, fallback_parent, "/");
        const path_z = fsopen.makeTempDir(a, if (base.len > 0) base else "/tmp", "qpk-") catch |err| return mapFsErr(err);
        defer a.free(path_z);
        errdefer fsopen.deleteRelTreeBestEffort(a, path_z);
        return .{ .allocator = a, .path = try a.dupe(u8, path_z), .gs = null };
    }

    fn openInStore(a: Allocator, home_env: home_env_mod.HomeEnv) Error!?TempFolder {
        const root = try storeRootPath(a, home_env);
        defer a.free(root);
        const st = fsopen.statAnyOptional(a, fsopen.CWD, root, .{ .source = .typed, .max_bytes = 0 }) catch |err| return mapFsErr(err);
        if (st == null or st.?.kind != .directory) return null;

        var gs = try GlobalStore.open(a, home_env, .shared);
        errdefer gs.close();
        const staging = gs.staging_dir orelse return error.ReadOnlyStore;
        // Without the lock another command may sweep the folder.
        if (gs.lock == null) return error.ReadOnlyStore;
        const name = fsopen.makeTempDirAt(a, staging.fd, "t-") catch |err| return mapFsErr(err);
        defer a.free(name);
        errdefer fsopen.deleteTreeBestEffortAt(a, staging.fd, name);
        return .{ .allocator = a, .path = try std.fmt.allocPrint(a, "{s}/.staging/{s}", .{ root, name }), .gs = gs };
    }

    pub fn close(self: *TempFolder) void {
        fsopen.deleteRelTreeBestEffort(self.allocator, self.path);
        self.allocator.free(self.path);
        if (self.gs) |*gs| gs.close();
    }
};

fn sweepDirEntries(a: Allocator, dir_fd: fsopen.Fd, dry_run: bool) Error!usize {
    var names: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (names.items) |n| a.free(n);
        names.deinit(a);
    }
    {
        var it = fsopen.iterate(a, dir_fd) catch |err| return mapFsErr(err);
        defer it.deinit();
        while (it.next() catch |err| return mapFsErr(err)) |ent| {
            try names.append(a, try a.dupe(u8, ent.name));
        }
    }
    var removed: usize = 0;
    for (names.items) |name| {
        if (!dry_run) {
            _ = fsopen.removeTreeAt(a, dir_fd, name) catch |err| return mapFsErr(err);
        }
        removed += 1;
    }
    return removed;
}

fn collectKeepKeysFromProjectDir(
    a: Allocator,
    project_path: []const u8,
    project_dir_fd: fsopen.Fd,
    keep_src: *std.StringHashMapUnmanaged(void),
    keep_built: *std.StringHashMapUnmanaged(void),
) Error!void {
    const lf_stat = fsopen.statOptional(a, project_dir_fd, manifest.LOCK_FILE, .{
        .source = .project,
        .max_bytes = 0,
    }, .file) catch |err| return mapFsErr(err);
    if (lf_stat != null) {
        const here = std.mem.eql(u8, project_path, ".");
        const lock_path = if (here)
            try a.dupe(u8, manifest.LOCK_FILE)
        else
            try std.fmt.allocPrint(a, "{s}/{s}", .{ project_path, manifest.LOCK_FILE });
        defer a.free(lock_path);
        var rd = lock_reader.read(a, project_dir_fd, manifest.LOCK_FILE, lock_path, .{
            .command = "qpk store",
            // The other folder is that of the user's packages.
            .invocation = if (here) process_scope.invocation() else process_scope.invocation().forScope(.user),
            .missing = .empty,
            .legacy_v1 = .allow,
            .earlier_v4 = .refuse,
            .v4 = .allow,
        }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.IoFailed,
        };
        defer rd.deinit(a);

        for (rd.lock.sections.items) |*sec| {
            for (sec.entries.items) |*e| {
                const raw = e.prepared_sha256 orelse e.sha256;
                if (std.mem.startsWith(u8, raw, manifest.TREE_DIGEST_PREFIX)) {
                    const hex = raw[manifest.TREE_DIGEST_PREFIX.len..];
                    if (isLowerHex64(hex) and !keep_src.contains(hex)) {
                        try keep_src.put(a, try a.dupe(u8, hex), {});
                    }
                }
            }
        }
    }

    var opened_st = try store.Store.openOptional(a, project_path, .live);
    defer opened_st.deinit(a);
    if (opened_st == .ok) {
        var rec = receipt_mod.Receipt.readOptionalFromStoreFd(a, opened_st.ok.fd) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.PathEscape => return error.PathEscape,
            else => return error.IoFailed,
        };
        defer rec.deinit();
        for (rec.entries.items) |*re| {
            if (!keep_built.contains(&re.build_key)) {
                try keep_built.put(a, try a.dupe(u8, &re.build_key), {});
            }
            if (!keep_src.contains(&re.prepared_sha256)) {
                try keep_src.put(a, try a.dupe(u8, &re.prepared_sha256), {});
            }
        }
    }
}

/// Garbage-collects `$QUICKPACK_HOME/store/` under `flock(LOCK_EX)`:
/// - Sweeps all orphaned `.staging/` directories.
/// - Always removes corrupted entries (malformed marker, key mismatch, or tree digest mismatch).
/// - When `remove_all == false`, retains valid entries referenced by the current working directory
///   project (if any) and `$QUICKPACK_HOME/global/` (if any); removes all other cached entries.
/// - When `remove_all == true`, removes all entries in `src/` and `built/`.
pub fn gcStore(
    a: Allocator,
    home_env: home_env_mod.HomeEnv,
    dry_run: bool,
    remove_all: bool,
) Error!GcReport {
    // Keep `.exclusive` when the store is writable so dry-run counts are snapshot-consistent;
    // fall back to `.shared` ONLY when `dry_run` hits a read-only or a full disk (#1628). A dry
    // run needs no folder that is not there, so it makes none.
    var gs = switch (try GlobalStore.openOptionalOnStorageBlock(a, home_env, .exclusive)) {
        .opened => |s| s,
        .blocked => |sb| if (dry_run)
            try GlobalStore.openEvery(a, home_env, .shared, .leave)
        else
            return storageBlockToErr(sb),
    };
    defer gs.close();

    var report: GcReport = .{};
    if (gs.staging_dir) |stg| {
        report.staging_removed = try sweepDirEntries(a, stg.fd, dry_run);
    }

    var keep_src: std.StringHashMapUnmanaged(void) = .empty;
    defer {
        var it = keep_src.keyIterator();
        while (it.next()) |k| a.free(k.*);
        keep_src.deinit(a);
    }
    var keep_built: std.StringHashMapUnmanaged(void) = .empty;
    defer {
        var it = keep_built.keyIterator();
        while (it.next()) |k| a.free(k.*);
        keep_built.deinit(a);
    }

    if (!remove_all) {
        try collectKeepKeysFromProjectDir(a, ".", fsopen.CWD, &keep_src, &keep_built);
        var anchor = try openHomeDirStrict(a, home_env);
        defer anchor.deinit(a);
        const gstat = fsopen.statOptional(a, anchor.dir.fd, "global", .{
            .source = .walk,
            .max_bytes = 0,
        }, .directory) catch |err| return mapFsErr(err);
        if (gstat != null) {
            const gpath = try std.fmt.allocPrint(a, "{s}/global", .{anchor.home_path});
            defer a.free(gpath);
            var gd = fsopen.openDirBeneath(a, anchor.dir.fd, "global") catch |err| return mapFsErr(err);
            defer gd.close();
            try collectKeepKeysFromProjectDir(a, gpath, gd.fd, &keep_src, &keep_built);
        }
    }

    if (gs.src_dir) |sd| {
        try gcBucket(a, &gs, sd.fd, .src, &keep_src, dry_run, remove_all, &report.src_removed, &report.src_kept, &report.corrupted_removed);
    }
    if (gs.built_dir) |bd| {
        try gcBucket(a, &gs, bd.fd, .built, &keep_built, dry_run, remove_all, &report.built_removed, &report.built_kept, &report.corrupted_removed);
    }

    if (!dry_run) {
        if (gs.src_dir) |sd| _ = fsopen.syncFd(sd.fd) catch |err| return mapFsErr(err);
        if (gs.built_dir) |bd| _ = fsopen.syncFd(bd.fd) catch |err| return mapFsErr(err);
        if (gs.staging_dir) |stg| _ = fsopen.syncFd(stg.fd) catch |err| return mapFsErr(err);
    }
    return report;
}

/// Reclaims a single `store/src/<prepared_sha256>/` entry under a non-blocking
/// `flock(LOCK_EX | LOCK_NB)` when it is no longer referenced by the current project's
/// lockfile/receipt or `$QUICKPACK_HOME/global/`. Used by `qpk uninstall --weight <name>`
/// so removing a large weight pack frees APFS `clonefile` disk space immediately without
/// disturbing other cached packages.
pub fn tryReclaimSrcIfUnreferenced(
    a: Allocator,
    home_env: home_env_mod.HomeEnv,
    prepared_sha256: *const [64]u8,
) Error!ReclaimOutcome {
    if (!isLowerHex64(prepared_sha256)) return error.PathEscape;
    const home_res = try openHomeDir(a, home_env);
    var anchor = switch (home_res) {
        .ok => |anc| anc,
        .blocked => |sb| return switch (sb) {
            .read_only => .skipped_read_only,
            .no_space => .skipped_no_space,
        },
    };
    defer anchor.deinit(a);
    const st_opt = fsopen.statOptional(a, anchor.dir.fd, "store", .{
        .source = .walk,
        .max_bytes = 0,
    }, .directory) catch |err| return mapFsErr(err);
    if (st_opt == null) return .absent;

    var store_dir = fsopen.openDirBeneath(a, anchor.dir.fd, "store") catch |err| return mapFsErr(err);
    defer store_dir.close();
    const lock_res = fsopen.classifyStorageResult(
        ?fsopen.FileLock,
        fsopen.openAndLockAt(a, store_dir.fd, ".lock", .try_exclusive),
    ) catch |err| return mapFsErr(err);
    var lock = switch (lock_res) {
        .ok => |lk_opt| lk_opt orelse return .store_busy,
        .blocked => |sb| return switch (sb) {
            .read_only => .skipped_read_only,
            .no_space => .skipped_no_space,
        },
    };
    defer lock.release();

    const src_opt = fsopen.statOptional(a, store_dir.fd, "src", .{
        .source = .walk,
        .max_bytes = 0,
    }, .directory) catch |err| return mapFsErr(err);
    if (src_opt == null) return .absent;
    var src_dir = fsopen.openDirBeneath(a, store_dir.fd, "src") catch |err| return mapFsErr(err);
    defer src_dir.close();

    const entry_opt = fsopen.statOptional(a, src_dir.fd, prepared_sha256, .{
        .source = .walk,
        .max_bytes = 0,
    }, .directory) catch |err| return mapFsErr(err);
    if (entry_opt == null) return .absent;

    var keep_src: std.StringHashMapUnmanaged(void) = .empty;
    defer {
        var it = keep_src.keyIterator();
        while (it.next()) |k| a.free(k.*);
        keep_src.deinit(a);
    }
    var keep_built: std.StringHashMapUnmanaged(void) = .empty;
    defer {
        var it = keep_built.keyIterator();
        while (it.next()) |k| a.free(k.*);
        keep_built.deinit(a);
    }

    try collectKeepKeysFromProjectDir(a, ".", fsopen.CWD, &keep_src, &keep_built);
    const gstat = fsopen.statOptional(a, anchor.dir.fd, "global", .{
        .source = .walk,
        .max_bytes = 0,
    }, .directory) catch |err| return mapFsErr(err);
    if (gstat != null) {
        const gpath = try std.fmt.allocPrint(a, "{s}/global", .{anchor.home_path});
        defer a.free(gpath);
        var gd = fsopen.openDirBeneath(a, anchor.dir.fd, "global") catch |err| return mapFsErr(err);
        defer gd.close();
        try collectKeepKeysFromProjectDir(a, gpath, gd.fd, &keep_src, &keep_built);
    }

    if (keep_src.contains(prepared_sha256)) return .still_referenced;

    var staging_dir: ?fsopen.Dir = switch (fsopen.classifyStorageResult(
        fsopen.Dir,
        fsopen.createAndOpenDirAt(a, store_dir.fd, ".staging", 0o700),
    ) catch |err| return mapFsErr(err)) {
        .ok => |d| d,
        .blocked => |sb| switch (sb) {
            .read_only => return .skipped_read_only,
            .no_space => null,
        },
    };
    defer if (staging_dir) |*d| d.close();
    try removeEntryLocked(a, src_dir.fd, prepared_sha256, if (staging_dir) |d| d.fd else null);
    _ = fsopen.syncFd(src_dir.fd) catch |err| return mapFsErr(err);
    return .reclaimed;
}

fn gcBucket(
    a: Allocator,
    gs: *const GlobalStore,
    bucket_fd: fsopen.Fd,
    kind: MarkerKind,
    keep_keys: *const std.StringHashMapUnmanaged(void),
    dry_run: bool,
    remove_all: bool,
    out_removed: *usize,
    out_kept: *usize,
    out_corrupted: *usize,
) Error!void {
    var names: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (names.items) |n| a.free(n);
        names.deinit(a);
    }
    {
        var it = fsopen.iterate(a, bucket_fd) catch |err| return mapFsErr(err);
        defer it.deinit();
        while (it.next() catch |err| return mapFsErr(err)) |ent| {
            try names.append(a, try a.dupe(u8, ent.name));
        }
    }

    for (names.items) |name| {
        const valid = try gs.isEntryValidForGc(bucket_fd, kind, name);
        if (!valid) {
            if (!dry_run) {
                try gs.removeForGc(bucket_fd, name);
            }
            out_removed.* += 1;
            out_corrupted.* += 1;
            continue;
        }
        if (remove_all or !keep_keys.contains(name)) {
            if (!dry_run) {
                try gs.removeForGc(bucket_fd, name);
            }
            out_removed.* += 1;
        } else {
            out_kept.* += 1;
        }
    }
}

test "global_store: publish, CoW clone, tamper detection, EEXIST winner, and gc" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);
    const home_path = try std.fmt.allocPrint(a, "{s}/qpk-home", .{tmp_abs});
    defer a.free(home_path);
    const home_env: home_env_mod.HomeEnv = .{ .quickpack_home = home_path, .home = null };

    // Create a sample prepared tree and a sample built tree.
    try tmp.dir.createDirPath(io, "sample_src/sub");
    try tmp.dir.writeFile(io, .{ .sub_path = "sample_src/hello.txt", .data = "prepared content\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "sample_src/sub/mod.zig", .data = "pub const x = 1;\n" });
    try tmp.dir.createDirPath(io, "sample_built");
    try tmp.dir.writeFile(io, .{ .sub_path = "sample_built/hello.txt", .data = "prepared content\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "sample_built/out.o", .data = "compiled-bytes-v1\n" });

    var tmp_dir = try fsopen.openDir(a, fsopen.CWD, tmp_abs, .{ .source = .typed, .max_bytes = 0 });
    defer tmp_dir.close();
    var src_dir = try fsopen.openDirBeneath(a, tmp_dir.fd, "sample_src");
    defer src_dir.close();
    var built_dir = try fsopen.openDirBeneath(a, tmp_dir.fd, "sample_built");
    defer built_dir.close();

    const prep_sha = try hashTreeFd(a, src_dir.fd);
    const built_sha = try hashTreeFd(a, built_dir.fd);
    const build_key: [64]u8 = "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789".*;

    {
        var gs = try GlobalStore.open(a, home_env, .shared);
        defer gs.close();

        // Miss before publish.
        var dst1 = try fsopen.createAndOpenDirAt(a, tmp_dir.fd, "dst1", 0o755);
        defer dst1.close();
        try std.testing.expectEqual(LookupOutcome.miss, try gs.cloneOrDropDamaged(.src, &prep_sha, &prep_sha, dst1.fd, "pkg", true));

        // Publish src and clone it out.
        try gs.publishSrc(&prep_sha, src_dir.fd);
        const hit_src = try gs.cloneOrDropDamaged(.src, &prep_sha, &prep_sha, dst1.fd, "pkg", true);
        switch (hit_src) {
            .hit => |h| try std.testing.expectEqualStrings(&prep_sha, &h.tree_sha256),
            .miss => return error.TestUnexpectedResult,
        }
        try std.testing.expectEqualStrings(&prep_sha, &(try hashTreeFd(a, dst1.fd)));

        // Mutating project clone does NOT mutate read-only store entry.
        try fsopen.replaceFile(a, dst1.fd, "hello.txt", "mutated in project\n", .{ .source = .project, .max_bytes = 0 });
        var dst2 = try fsopen.createAndOpenDirAt(a, tmp_dir.fd, "dst2", 0o755);
        defer dst2.close();
        const hit_src2 = try gs.cloneOrDropDamaged(.src, &prep_sha, &prep_sha, dst2.fd, "pkg", true);
        switch (hit_src2) {
            .hit => |h| try std.testing.expectEqualStrings(&prep_sha, &h.tree_sha256),
            .miss => return error.TestUnexpectedResult,
        }
        try std.testing.expectEqualStrings(&prep_sha, &(try hashTreeFd(a, dst2.fd)));

        // Publish built, then race-publish different bytes under the same key -> winner preserved!
        const pub_sha = try gs.publishBuilt(&build_key, &prep_sha, built_dir.fd);
        try std.testing.expectEqualStrings(&built_sha, &pub_sha);

        try tmp.dir.createDirPath(io, "sample_built_loser");
        try tmp.dir.writeFile(io, .{ .sub_path = "sample_built_loser/out.o", .data = "loser-bytes\n" });
        var loser_dir = try fsopen.openDirBeneath(a, tmp_dir.fd, "sample_built_loser");
        defer loser_dir.close();
        const winner_sha = try gs.publishBuilt(&build_key, &prep_sha, loser_dir.fd);
        try std.testing.expectEqualStrings(&built_sha, &winner_sha);

        // Clone built with forced copy fallback and verify digest matches winner.
        gs.clone_opts = .{ .force_copy_fallback = true };
        var dst_b = try fsopen.createAndOpenDirAt(a, tmp_dir.fd, "dst_built", 0o755);
        defer dst_b.close();
        const hit_b = try gs.cloneOrDropDamaged(.built, &build_key, &prep_sha, dst_b.fd, "pkg", true);
        switch (hit_b) {
            .hit => |h| {
                try std.testing.expectEqual(fsopen.CloneMode.copy, h.clone_mode);
                try std.testing.expectEqualStrings(&built_sha, &h.tree_sha256);
            },
            .miss => return error.TestUnexpectedResult,
        }
        try std.testing.expectEqualStrings(&built_sha, &(try hashTreeFd(a, dst_b.fd)));

        // Tamper a file inside store/built/<build_key>/tree/ -> an offline lookup fails with StoreCorrupted.
        var built_entry = try fsopen.openDirBeneath(a, gs.built_dir.?.fd, &build_key);
        defer built_entry.close();
        try fsopen.chmodTreeWritableAt(a, built_entry.fd);
        var built_tree_sub = try fsopen.openDirBeneath(a, built_entry.fd, "tree");
        defer built_tree_sub.close();
        try fsopen.replaceFile(a, built_tree_sub.fd, "out.o", "tampered!\n", .{ .source = .project, .max_bytes = 0 });

        var dst_corrupt = try fsopen.createAndOpenDirAt(a, tmp_dir.fd, "dst_corrupt", 0o755);
        defer dst_corrupt.close();
        try std.testing.expectError(error.StoreCorrupted, gs.cloneOrDropDamaged(.built, &build_key, &prep_sha, dst_corrupt.fd, "pkg", true));

        // Leave an orphan staging dir for gc to sweep.
        const orphan = try fsopen.makeTempDirAt(a, gs.staging_dir.?.fd, "s-");
        a.free(orphan);
    }

    // GC sweeps orphan staging dir, corrupted built entry, and unreferenced src entry.
    const dry = try gcStore(a, home_env, true, false);
    try std.testing.expectEqual(@as(usize, 1), dry.staging_removed);
    try std.testing.expectEqual(@as(usize, 1), dry.corrupted_removed);
    try std.testing.expectEqual(@as(usize, 1), dry.src_removed);
    try std.testing.expectEqual(@as(usize, 1), dry.built_removed);

    const real_gc = try gcStore(a, home_env, false, false);
    try std.testing.expectEqual(@as(usize, 1), real_gc.staging_removed);
    try std.testing.expectEqual(@as(usize, 1), real_gc.corrupted_removed);
    try std.testing.expectEqual(@as(usize, 1), real_gc.src_removed);
    try std.testing.expectEqual(@as(usize, 1), real_gc.built_removed);

    const second_gc = try gcStore(a, home_env, false, false);
    try std.testing.expectEqual(@as(usize, 0), second_gc.staging_removed + second_gc.src_removed + second_gc.built_removed);
}

test "error-path: storeRootPath" {
    const qsgate = @import("qsgate");
    try std.testing.expectError(error.InvalidHome, storeRootPath(std.testing.allocator, .{ .quickpack_home = "relative" }));
    const runs = try qsgate.run(struct {
        fn runFn(a: Allocator) !void {
            const p = try storeRootPath(a, .{ .quickpack_home = "/tmp/qpk-ep-test" });
            a.free(p);
        }
    }.runFn, .{});
    try std.testing.expect(runs >= 1);
}

test "error-path: ensureGlobalProjectDir" {
    const qsgate = @import("qsgate");
    const a0 = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a0);
    defer a0.free(tmp_abs);
    const home_path = try std.fmt.allocPrint(a0, "{s}/qpk-home", .{tmp_abs});
    defer a0.free(home_path);
    const home_env: home_env_mod.HomeEnv = .{ .quickpack_home = home_path };
    try std.testing.expectError(error.InvalidHome, ensureGlobalProjectDir(a0, .{ .quickpack_home = "rel" }, true));
    const runs = try qsgate.run(struct {
        fn runFn(a: Allocator, he: home_env_mod.HomeEnv) !void {
            const p = try ensureGlobalProjectDir(a, he, true);
            a.free(p);
        }
    }.runFn, .{home_env});
    try std.testing.expect(runs >= 1);
}

test "error-path: GlobalStore.open" {
    const qsgate = @import("qsgate");
    const a0 = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a0);
    defer a0.free(tmp_abs);
    const home_path = try std.fmt.allocPrint(a0, "{s}/qpk-home", .{tmp_abs});
    defer a0.free(home_path);
    const home_env: home_env_mod.HomeEnv = .{ .quickpack_home = home_path };
    try std.testing.expectError(error.InvalidHome, GlobalStore.open(a0, .{ .quickpack_home = "rel" }, .shared));
    const runs = try qsgate.run(struct {
        fn runFn(a: Allocator, he: home_env_mod.HomeEnv) !void {
            var gs = try GlobalStore.open(a, he, .shared);
            gs.close();
        }
    }.runFn, .{home_env});
    try std.testing.expect(runs >= 1);
}

test "error-path: GlobalStore.publishSrc" {
    const qsgate = @import("qsgate");
    const a0 = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a0);
    defer a0.free(tmp_abs);
    const home_path = try std.fmt.allocPrint(a0, "{s}/qpk-home", .{tmp_abs});
    defer a0.free(home_path);
    const home_env: home_env_mod.HomeEnv = .{ .quickpack_home = home_path };
    try tmp.dir.createDirPath(io, "src");
    try tmp.dir.writeFile(io, .{ .sub_path = "src/a.txt", .data = "hi\n" });
    var tmp_dir = try fsopen.openDir(a0, fsopen.CWD, tmp_abs, .{ .source = .typed, .max_bytes = 0 });
    defer tmp_dir.close();
    var src_dir = try fsopen.openDirBeneath(a0, tmp_dir.fd, "src");
    defer src_dir.close();
    const prep_sha = try hashTreeFd(a0, src_dir.fd);
    const runs = try qsgate.run(struct {
        fn runFn(a: Allocator, he: home_env_mod.HomeEnv, prep: *const [64]u8, sfd: fsopen.Fd) !void {
            var gs = try GlobalStore.open(a, he, .shared);
            defer gs.close();
            try GlobalStore.publishSrc(&gs, prep, sfd);
        }
    }.runFn, .{ home_env, &prep_sha, src_dir.fd });
    try std.testing.expect(runs >= 1);
}

test "error-path: GlobalStore.publishBuilt" {
    const qsgate = @import("qsgate");
    const a0 = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a0);
    defer a0.free(tmp_abs);
    const home_path = try std.fmt.allocPrint(a0, "{s}/qpk-home", .{tmp_abs});
    defer a0.free(home_path);
    const home_env: home_env_mod.HomeEnv = .{ .quickpack_home = home_path };
    try tmp.dir.createDirPath(io, "built");
    try tmp.dir.writeFile(io, .{ .sub_path = "built/o.bin", .data = "obj\n" });
    var tmp_dir = try fsopen.openDir(a0, fsopen.CWD, tmp_abs, .{ .source = .typed, .max_bytes = 0 });
    defer tmp_dir.close();
    var bdir = try fsopen.openDirBeneath(a0, tmp_dir.fd, "built");
    defer bdir.close();
    const bkey: [64]u8 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".*;
    const prep: [64]u8 = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".*;
    const runs = try qsgate.run(struct {
        fn runFn(a: Allocator, he: home_env_mod.HomeEnv, bk: *const [64]u8, pr: *const [64]u8, bfd: fsopen.Fd) !void {
            var gs = try GlobalStore.open(a, he, .shared);
            defer gs.close();
            _ = try GlobalStore.publishBuilt(&gs, bk, pr, bfd);
        }
    }.runFn, .{ home_env, &bkey, &prep, bdir.fd });
    try std.testing.expect(runs >= 1);
}

test "error-path: GlobalStore.openOrDropDamaged" {
    const qsgate = @import("qsgate");
    const a0 = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a0);
    defer a0.free(tmp_abs);
    const home_path = try std.fmt.allocPrint(a0, "{s}/qpk-home", .{tmp_abs});
    defer a0.free(home_path);
    const home_env: home_env_mod.HomeEnv = .{ .quickpack_home = home_path };
    try tmp.dir.createDirPath(io, "src");
    try tmp.dir.writeFile(io, .{ .sub_path = "src/a.txt", .data = "hi\n" });
    var tmp_dir = try fsopen.openDir(a0, fsopen.CWD, tmp_abs, .{ .source = .typed, .max_bytes = 0 });
    defer tmp_dir.close();
    var src_dir = try fsopen.openDirBeneath(a0, tmp_dir.fd, "src");
    defer src_dir.close();
    const prep_sha = try hashTreeFd(a0, src_dir.fd);
    {
        var gs0 = try GlobalStore.open(a0, home_env, .shared);
        defer gs0.close();
        try gs0.publishSrc(&prep_sha, src_dir.fd);
    }
    const runs = try qsgate.run(struct {
        fn runFn(a: Allocator, he: home_env_mod.HomeEnv, prep: *const [64]u8) !void {
            var gs = try GlobalStore.open(a, he, .shared);
            defer gs.close();
            var entry = (try gs.openOrDropDamaged(.src, prep, prep, "pkg", false)) orelse return error.TestUnexpectedResult;
            entry.tree.close();
        }
    }.runFn, .{ home_env, &prep_sha });
    try std.testing.expect(runs >= 1);
}

test "error-path: GlobalStore.removeForGc, removeEntryLocked" {
    const qsgate = @import("qsgate");
    const a0 = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a0);
    defer a0.free(tmp_abs);
    const home_path = try std.fmt.allocPrint(a0, "{s}/qpk-home", .{tmp_abs});
    defer a0.free(home_path);
    const home_env: home_env_mod.HomeEnv = .{ .quickpack_home = home_path };
    try tmp.dir.createDirPath(io, "built");
    try tmp.dir.writeFile(io, .{ .sub_path = "built/o.bin", .data = "obj\n" });
    var tmp_dir = try fsopen.openDir(a0, fsopen.CWD, tmp_abs, .{ .source = .typed, .max_bytes = 0 });
    defer tmp_dir.close();
    var bdir = try fsopen.openDirBeneath(a0, tmp_dir.fd, "built");
    defer bdir.close();
    const bkey: [64]u8 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".*;
    const prep: [64]u8 = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".*;
    var gs = try GlobalStore.open(a0, home_env, .exclusive);
    defer gs.close();
    const runs = try qsgate.run(struct {
        fn runFn(a: Allocator, store_ptr: *const GlobalStore, bk: *const [64]u8, pr: *const [64]u8, bfd: fsopen.Fd) !void {
            // Every run removes a complete entry.
            _ = try store_ptr.publishBuilt(bk, pr, bfd);
            var gs_copy = store_ptr.*;
            gs_copy.allocator = a;
            try gs_copy.removeForGc(store_ptr.built_dir.?.fd, bk);
            _ = try store_ptr.publishBuilt(bk, pr, bfd);
            try removeEntryLocked(a, store_ptr.built_dir.?.fd, bk, null);
        }
    }.runFn, .{ &gs, &bkey, &prep, bdir.fd });
    try std.testing.expect(runs >= 1);
    try std.testing.expect((try fsopen.statAnyOptional(a0, gs.built_dir.?.fd, &bkey, .{ .source = .walk, .max_bytes = 0 })) == null);
}

test "error-path: GlobalStore.trySweepStaging" {
    const qsgate = @import("qsgate");
    const a0 = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a0);
    defer a0.free(tmp_abs);
    const home_path = try std.fmt.allocPrint(a0, "{s}/qpk-home", .{tmp_abs});
    defer a0.free(home_path);
    const home_env: home_env_mod.HomeEnv = .{ .quickpack_home = home_path };
    {
        var gs0 = try GlobalStore.open(a0, home_env, .shared);
        gs0.close();
    }
    const runs = try qsgate.run(struct {
        fn runFn(a: Allocator, he: home_env_mod.HomeEnv) !void {
            _ = try GlobalStore.trySweepStaging(a, he);
        }
    }.runFn, .{home_env});
    try std.testing.expect(runs >= 1);
}

test "error-path: GlobalStore.hasValidSrcOffline" {
    const qsgate = @import("qsgate");
    const a0 = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a0);
    defer a0.free(tmp_abs);
    const home_path = try std.fmt.allocPrint(a0, "{s}/qpk-home", .{tmp_abs});
    defer a0.free(home_path);
    const home_env: home_env_mod.HomeEnv = .{ .quickpack_home = home_path };
    const absent: [64]u8 = "0000000000000000000000000000000000000000000000000000000000000000".*;
    const runs = try qsgate.run(struct {
        fn runFn(a: Allocator, he: home_env_mod.HomeEnv, key: *const [64]u8) !void {
            var gs = try GlobalStore.open(a, he, .shared);
            defer gs.close();
            _ = try gs.hasValidSrcOffline(key, "pkg");
        }
    }.runFn, .{ home_env, &absent });
    try std.testing.expect(runs >= 1);
}

test "error-path: GlobalStore.tryRefreshBuiltOnRebuild, GlobalStore.refreshBuilt" {
    const qsgate = @import("qsgate");
    const a0 = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a0);
    defer a0.free(tmp_abs);
    const home_path = try std.fmt.allocPrint(a0, "{s}/qpk-home", .{tmp_abs});
    defer a0.free(home_path);
    const home_env: home_env_mod.HomeEnv = .{ .quickpack_home = home_path };
    try tmp.dir.createDirPath(io, "built");
    try tmp.dir.writeFile(io, .{ .sub_path = "built/o.bin", .data = "obj\n" });
    var tmp_dir = try fsopen.openDir(a0, fsopen.CWD, tmp_abs, .{ .source = .typed, .max_bytes = 0 });
    defer tmp_dir.close();
    var bdir = try fsopen.openDirBeneath(a0, tmp_dir.fd, "built");
    defer bdir.close();
    const bkey: [64]u8 = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc".*;
    const prep: [64]u8 = "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd".*;
    {
        var gs0 = try GlobalStore.open(a0, home_env, .shared);
        gs0.close();
    }
    const runs = try qsgate.run(struct {
        fn runFn(a: Allocator, he: home_env_mod.HomeEnv, bk: *const [64]u8, pr: *const [64]u8, bfd: fsopen.Fd) !void {
            try GlobalStore.refreshBuilt(a, he, bk, pr, bfd);
            try GlobalStore.tryRefreshBuiltOnRebuild(a, he, bk, pr, bfd);
        }
    }.runFn, .{ home_env, &bkey, &prep, bdir.fd });
    try std.testing.expect(runs >= 1);
}

test "error-path: gcStore" {
    const qsgate = @import("qsgate");
    const a0 = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a0);
    defer a0.free(tmp_abs);
    const home_path = try std.fmt.allocPrint(a0, "{s}/qpk-home", .{tmp_abs});
    defer a0.free(home_path);
    const home_env: home_env_mod.HomeEnv = .{ .quickpack_home = home_path };
    try std.testing.expectError(error.InvalidHome, gcStore(a0, .{ .quickpack_home = "rel" }, true, false));
    const runs = try qsgate.run(struct {
        fn runFn(a: Allocator, he: home_env_mod.HomeEnv) !void {
            _ = try gcStore(a, he, true, false);
        }
    }.runFn, .{home_env});
    try std.testing.expect(runs >= 1);
}

test "error-path: tryReclaimSrcIfUnreferenced" {
    const qsgate = @import("qsgate");
    const a0 = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a0);
    defer a0.free(tmp_abs);
    const home_path = try std.fmt.allocPrint(a0, "{s}/qpk-home", .{tmp_abs});
    defer a0.free(home_path);
    const home_env: home_env_mod.HomeEnv = .{ .quickpack_home = home_path };
    const key: [64]u8 = "4444444444444444444444444444444444444444444444444444444444444444".*;
    const bad: [64]u8 = "ZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZ".*;
    try std.testing.expectError(error.PathEscape, tryReclaimSrcIfUnreferenced(a0, home_env, &bad));
    try std.testing.expectError(error.InvalidHome, tryReclaimSrcIfUnreferenced(a0, .{ .quickpack_home = "rel" }, &key));
    const runs = try qsgate.run(struct {
        fn runFn(a: Allocator, he: home_env_mod.HomeEnv, k: *const [64]u8) !void {
            const out = try tryReclaimSrcIfUnreferenced(a, he, k);
            try std.testing.expectEqual(ReclaimOutcome.absent, out);
        }
    }.runFn, .{ home_env, &key });
    try std.testing.expect(runs >= 1);
}

test "quickpack.global_store: moved built/src entries fail StoreCorrupted on marker key mismatch" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);
    const home_path = try std.fmt.allocPrint(a, "{s}/qpk-home", .{tmp_abs});
    defer a.free(home_path);
    const home_env: home_env_mod.HomeEnv = .{ .quickpack_home = home_path };

    try tmp.dir.createDirPath(io, "built");
    try tmp.dir.writeFile(io, .{ .sub_path = "built/o.bin", .data = "compiled\n" });
    var tmp_dir = try fsopen.openDir(a, fsopen.CWD, tmp_abs, .{ .source = .typed, .max_bytes = 0 });
    defer tmp_dir.close();
    var bdir = try fsopen.openDirBeneath(a, tmp_dir.fd, "built");
    defer bdir.close();
    const src_digest = try hashTreeFd(a, bdir.fd);

    const key_a: [64]u8 = "1111111111111111111111111111111111111111111111111111111111111111".*;
    const key_b: [64]u8 = "2222222222222222222222222222222222222222222222222222222222222222".*;
    const prep: [64]u8 = "3333333333333333333333333333333333333333333333333333333333333333".*;

    var gs = try GlobalStore.open(a, home_env, .shared);
    defer gs.close();

    // 1. Publish valid store/built/<key_a>, rename dir to <key_b> (marker.key still <key_a>,
    //    marker.prepared_sha256 and tree hash still match): a lookup of <key_b> MUST fail StoreCorrupted.
    _ = try gs.publishBuilt(&key_a, &prep, bdir.fd);
    const key_a_z = try a.dupeSentinel(u8, &key_a, 0);
    defer a.free(key_a_z);
    const key_b_z = try a.dupeSentinel(u8, &key_b, 0);
    defer a.free(key_b_z);
    try std.testing.expectEqual(
        fsopen.RenameExclOutcome.renamed,
        try fsopen.renameExclusiveAtZ(gs.built_dir.?.fd, key_a_z, gs.built_dir.?.fd, key_b_z),
    );
    const dst_name = try fsopen.makeTempDirAt(a, tmp_dir.fd, "dst-");
    defer a.free(dst_name);
    defer fsopen.deleteTreeBestEffortAt(a, tmp_dir.fd, dst_name);
    var dst_dir = try fsopen.openDirBeneath(a, tmp_dir.fd, dst_name);
    defer dst_dir.close();
    try std.testing.expectError(error.StoreCorrupted, gs.cloneOrDropDamaged(.built, &key_b, &prep, dst_dir.fd, "pkg", true));

    // 2. Publish valid store/src/<src_digest>, rename dir to <key_b>: a lookup of <key_b> MUST fail StoreCorrupted.
    try gs.publishSrc(&src_digest, bdir.fd);
    const src_z = try a.dupeSentinel(u8, &src_digest, 0);
    defer a.free(src_z);
    try std.testing.expectEqual(
        fsopen.RenameExclOutcome.renamed,
        try fsopen.renameExclusiveAtZ(gs.src_dir.?.fd, src_z, gs.src_dir.?.fd, key_b_z),
    );
    try std.testing.expectError(error.StoreCorrupted, gs.cloneOrDropDamaged(.src, &key_b, &key_b, dst_dir.fd, "pkg", true));
}

fn damageBuiltForTest(gs: *const GlobalStore, key: *const [64]u8) !void {
    const a = std.testing.allocator;
    var entry = try fsopen.openDirBeneath(a, gs.built_dir.?.fd, key);
    defer entry.close();
    try fsopen.chmodTreeWritableAt(a, entry.fd);
    var tree = try fsopen.openDirBeneath(a, entry.fd, "tree");
    defer tree.close();
    try fsopen.replaceFile(a, tree.fd, "a.txt", "damaged\n", .{ .source = .project, .max_bytes = 0 });
}

test "error-path: GlobalStore.moveDamagedAway" {
    const qsgate = @import("qsgate");
    const a0 = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a0);
    defer a0.free(tmp_abs);
    const home_path = try std.fmt.allocPrint(a0, "{s}/qpk-home", .{tmp_abs});
    defer a0.free(home_path);
    try tmp.dir.createDirPath(io, "pkg");
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/a.txt", .data = "good\n" });
    var tmp_dir = try fsopen.openDir(a0, fsopen.CWD, tmp_abs, .{ .source = .typed, .max_bytes = 0 });
    defer tmp_dir.close();
    var pdir = try fsopen.openDirBeneath(a0, tmp_dir.fd, "pkg");
    defer pdir.close();
    const key: [64]u8 = "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd".*;
    // Two installs at once, each with its own store handle and shared lock.
    var first = try GlobalStore.open(a0, .{ .quickpack_home = home_path }, .shared);
    defer first.close();
    var second = try GlobalStore.open(a0, .{ .quickpack_home = home_path }, .shared);
    defer second.close();

    _ = try first.publishBuilt(&key, &key, pdir.fd);
    try damageBuiltForTest(&first, &key);
    var seen: ?fsopen.Dir = null;
    try std.testing.expectError(error.StoreCorrupted, first.verifyEntryAt(first.built_dir.?.fd, "built", .built, &key, &key, &seen));
    defer seen.?.close();
    // The second install repairs the entry before the first one acts on what it saw.
    try std.testing.expect((try second.openOrDropDamaged(.built, &key, &key, "pkg", false)) == null);
    _ = try second.publishBuilt(&key, &key, pdir.fd);

    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, store_ptr: *const GlobalStore, key_p: *const [64]u8, seen_fd: fsopen.Fd) !void {
            var gs_copy = store_ptr.*;
            gs_copy.allocator = alloc;
            // Neither the damaged directory nor "not a directory" is what the name holds now.
            try gs_copy.moveDamagedAway(store_ptr.built_dir.?.fd, key_p, seen_fd, "pkg");
            try gs_copy.moveDamagedAway(store_ptr.built_dir.?.fd, key_p, null, "pkg");
        }
    }.body, .{ &first, &key, seen.?.fd });
    try std.testing.expect(runs >= 1);
    var good = (try first.openOrDropDamaged(.built, &key, &key, "pkg", true)) orelse return error.TestUnexpectedResult;
    good.tree.close();

    // A publish that finds a damaged entry under its name replaces it.
    try damageBuiltForTest(&first, &key);
    _ = try first.publishBuilt(&key, &key, pdir.fd);
    good = (try first.openOrDropDamaged(.built, &key, &key, "pkg", true)) orelse return error.TestUnexpectedResult;
    good.tree.close();
    try std.testing.expectEqual(@as(usize, 0), try sweepDirEntries(a0, first.staging_dir.?.fd, true));
}

test "error-path: GlobalStore.cloneOrDropDamaged" {
    const qsgate = @import("qsgate");
    const a0 = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a0);
    defer a0.free(tmp_abs);
    const home_path = try std.fmt.allocPrint(a0, "{s}/qpk-home", .{tmp_abs});
    defer a0.free(home_path);
    try tmp.dir.createDirPath(io, "pkg");
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/a.txt", .data = "good\n" });
    var tmp_dir = try fsopen.openDir(a0, fsopen.CWD, tmp_abs, .{ .source = .typed, .max_bytes = 0 });
    defer tmp_dir.close();
    var pdir = try fsopen.openDirBeneath(a0, tmp_dir.fd, "pkg");
    defer pdir.close();
    const prep = try hashTreeFd(a0, pdir.fd);
    const bkey: [64]u8 = "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee".*;
    var gs = try GlobalStore.open(a0, .{ .quickpack_home = home_path }, .shared);
    defer gs.close();

    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, store_ptr: *const GlobalStore, bkey_p: *const [64]u8, prep_p: *const [64]u8, pfd: fsopen.Fd, tfd: fsopen.Fd) !void {
            const ta = std.testing.allocator;
            for ([_]MarkerKind{ .src, .built }) |k| {
                const key_p = if (k == .src) prep_p else bkey_p;
                // Leave a damaged entry behind, whatever the previous run did.
                const bucket = if (k == .src) store_ptr.src_dir.?.fd else store_ptr.built_dir.?.fd;
                _ = try fsopen.removeTreeAt(ta, bucket, key_p);
                if (k == .src) try store_ptr.publishSrc(prep_p, pfd) else _ = try store_ptr.publishBuilt(key_p, prep_p, pfd);
                {
                    var entry = try fsopen.openDirBeneath(ta, bucket, key_p);
                    defer entry.close();
                    try fsopen.chmodTreeWritableAt(ta, entry.fd);
                    var tree = try fsopen.openDirBeneath(ta, entry.fd, "tree");
                    defer tree.close();
                    try fsopen.replaceFile(ta, tree.fd, "a.txt", "damaged\n", .{ .source = .project, .max_bytes = 0 });
                }
                const dname = try fsopen.makeTempDirAt(ta, tfd, "d-");
                defer ta.free(dname);
                defer fsopen.deleteTreeBestEffortAt(ta, tfd, dname);
                var dst = try fsopen.openDirBeneath(ta, tfd, dname);
                defer dst.close();

                var gs_copy = store_ptr.*;
                gs_copy.allocator = alloc;
                if (gs_copy.cloneOrDropDamaged(k, key_p, prep_p, dst.fd, "pkg", true)) |_| {
                    return error.TestUnexpectedResult;
                } else |err| if (err != error.StoreCorrupted) return err;
                try std.testing.expect((try fsopen.statOptional(ta, bucket, key_p, .{ .source = .walk, .max_bytes = 0 }, .directory)) != null);

                try std.testing.expectEqual(LookupOutcome.miss, try gs_copy.cloneOrDropDamaged(k, key_p, prep_p, dst.fd, "pkg", false));
                try std.testing.expect((try fsopen.statOptional(ta, bucket, key_p, .{ .source = .walk, .max_bytes = 0 }, .directory)) == null);
            }
        }
    }.body, .{ &gs, &bkey, &prep, pdir.fd, tmp_dir.fd });
    try std.testing.expect(runs >= 1);
}

test "error-path: openSubdirForLockMode" {
    const qsgate = @import("qsgate");
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);

    const qpk_home = try std.fmt.allocPrint(a, "{s}/qpk-home", .{tmp_abs});
    defer a.free(qpk_home);
    const home_env: home_env_mod.HomeEnv = .{ .quickpack_home = qpk_home };

    {
        var gs0 = try GlobalStore.open(a, home_env, .shared);
        defer gs0.close();
        try std.testing.expect(!gs0.read_only);
        try std.testing.expect(gs0.lock != null);
    }

    var anchor = try openHomeDirStrict(a, home_env);
    defer anchor.deinit(a);
    var store_dir = try fsopen.openDirBeneath(a, anchor.dir.fd, "store");
    defer store_dir.close();
    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, sfd: fsopen.Fd) !void {
            var ro = false;
            if (try openSubdirForLockMode(alloc, sfd, "src", .shared, .make, &ro)) |*d| {
                var md = d.*;
                md.close();
            }
        }
    }.body, .{store_dir.fd});
    try std.testing.expect(runs >= 1);

    // Chmod 0000 on `.lock` on a writable disk MUST fail closed with AccessDenied
    // (never silently run unlocked on EACCES; unlocked shared read is EROFS-only).
    if (std.c.geteuid() != 0) {
        const rc = std.c.fchmodat(store_dir.fd, ".lock", 0o000, 0);
        try std.testing.expectEqual(@as(c_int, 0), rc);
        defer _ = std.c.fchmodat(store_dir.fd, ".lock", 0o600, 0);
        try std.testing.expectError(error.AccessDenied, GlobalStore.open(a, home_env, .shared));
        try std.testing.expectError(error.AccessDenied, gcStore(a, home_env, true, false));
    }
}

test "error-path: TempFolder.open, TempFolder.openInStore" {
    const qsgate = @import("qsgate");
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    try tmp.dir.createDirPath(io, "elsewhere");
    const elsewhere = try std.fmt.allocPrint(a, "{s}/elsewhere", .{root});
    defer a.free(elsewhere);
    const he: home_env_mod.HomeEnv = .{ .quickpack_home = root };

    // No home, or no store yet: the folder is elsewhere, and no store is made.
    for ([_]home_env_mod.HomeEnv{ .{}, .{ .quickpack_home = "rel" }, he }) |env| {
        var folder = try TempFolder.open(a, env, elsewhere);
        defer folder.close();
        try std.testing.expect(folder.gs == null and std.mem.startsWith(u8, folder.path, elsewhere));
        try std.testing.expectError(error.FileNotFound, tmp.dir.statFile(io, "store", .{}));
    }
    {
        var gs = try GlobalStore.open(a, he, .shared);
        gs.close();
    }

    // In the store. No sweep takes it while it is in use, and `close` leaves nothing.
    {
        var folder = try TempFolder.open(a, he, elsewhere);
        defer folder.close();
        const rel = folder.path[root.len + 1 ..];
        try std.testing.expect(std.mem.startsWith(u8, rel, "store/.staging/t-"));
        try std.testing.expectEqual(@as(usize, 0), try GlobalStore.trySweepStaging(a, he));
        _ = try tmp.dir.statFile(io, rel, .{});
    }
    // A killed command: the folder stays and its lock is free, so the next sweep takes it.
    try tmp.dir.createDirPath(io, "store/.staging/t-killed/tree");
    try std.testing.expectEqual(@as(usize, 1), try GlobalStore.trySweepStaging(a, he));

    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, env: home_env_mod.HomeEnv, other: []const u8) !void {
            var folder = try TempFolder.open(alloc, env, other);
            defer folder.close();
            if (try TempFolder.openInStore(alloc, env)) |second| {
                var opened = second;
                opened.close();
            }
        }
    }.body, .{ he, elsewhere });
    try std.testing.expect(runs >= 2);
    var left = try fsopen.openDir(a, fsopen.CWD, elsewhere, .{ .source = .typed, .max_bytes = 0 });
    defer left.close();
    var it = try fsopen.iterate(a, left.fd);
    defer it.deinit();
    try std.testing.expect(try it.next() == null);
}

test "error-path: GlobalStore.openOptionalOnStorageBlock" {
    const qsgate = @import("qsgate");
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);
    const qpk_home = try std.fmt.allocPrint(a, "{s}/qpk-opt", .{tmp_abs});
    defer a.free(qpk_home);
    const he: home_env_mod.HomeEnv = .{ .quickpack_home = qpk_home };
    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, env: home_env_mod.HomeEnv) !void {
            var out = try GlobalStore.openOptionalOnStorageBlock(alloc, env, .shared);
            switch (out) {
                .opened => |*gs| gs.close(),
                .blocked => {},
            }
        }
    }.body, .{he});
    try std.testing.expect(runs >= 1);
}

test "error-path: GlobalStore.tryPublishSrc" {
    const qsgate = @import("qsgate");
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "pkg");
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/a.txt", .data = "hi\n" });
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);
    var tmp_dir = try fsopen.openDir(a, fsopen.CWD, tmp_abs, .{ .source = .typed, .max_bytes = 0 });
    defer tmp_dir.close();
    var pdir = try fsopen.openDirBeneath(a, tmp_dir.fd, "pkg");
    defer pdir.close();
    const dig = try hashTreeFd(a, pdir.fd);
    const qpk_home = try std.fmt.allocPrint(a, "{s}/qpk-tps", .{tmp_abs});
    defer a.free(qpk_home);
    var gs = try GlobalStore.open(a, .{ .quickpack_home = qpk_home }, .shared);
    defer gs.close();
    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, store_ptr: *const GlobalStore, d: *const [64]u8, pfd: fsopen.Fd) !void {
            var gs_copy = store_ptr.*;
            gs_copy.allocator = alloc;
            _ = try gs_copy.tryPublishSrc(d, pfd, "pkg", null);
        }
    }.body, .{ &gs, &dig, pdir.fd });
    try std.testing.expect(runs >= 1);
}

test "error-path: GlobalStore.srcOrigin, GlobalStore.hasOrigin, Origin.textAlloc" {
    const qsgate = @import("qsgate");
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "pkg");
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/a.txt", .data = "hi\n" });
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);
    var tmp_dir = try fsopen.openDir(a, fsopen.CWD, tmp_abs, .{ .source = .typed, .max_bytes = 0 });
    defer tmp_dir.close();
    var pdir = try fsopen.openDirBeneath(a, tmp_dir.fd, "pkg");
    defer pdir.close();
    const dig = try hashTreeFd(a, pdir.fd);
    const qpk_home = try std.fmt.allocPrint(a, "{s}/qpk-origin", .{tmp_abs});
    defer a.free(qpk_home);
    var gs = try GlobalStore.open(a, .{ .quickpack_home = qpk_home }, .shared);
    defer gs.close();
    const src_1: [64]u8 = @splat('1');
    const src_2: [64]u8 = @splat('2');
    const one: Origin = .{ .source_sha256 = &src_1, .adapter = "raw_asset", .package = "pkg" };
    const others = [_]Origin{
        .{ .source_sha256 = &src_2, .adapter = "raw_asset", .package = "pkg" },
        .{ .source_sha256 = &src_1, .adapter = "hf_model", .package = "pkg" },
        .{ .source_sha256 = &src_1, .adapter = "raw_asset", .package = "pkg2" },
    };
    try std.testing.expectEqual(OriginState.no_entry, try gs.srcOrigin(&dig, &one));

    // An entry from a version of qpk without the record, which another install has open.
    try gs.publishSrc(&dig, pdir.fd);
    try std.testing.expectEqual(OriginState.unknown, try gs.srcOrigin(&dig, &one));
    var old = try fsopen.openDirBeneath(a, gs.src_dir.?.fd, &dig);
    defer old.close();
    // A publish without a record keeps a good entry; one with a record replaces it as a whole.
    try std.testing.expectEqual(PublishOutcome.published, try gs.tryPublishSrc(&dig, pdir.fd, "pkg", null));
    try std.testing.expectEqual(OriginState.unknown, try gs.srcOrigin(&dig, &one));
    try std.testing.expectEqual(PublishOutcome.published, try gs.tryPublishSrc(&dig, pdir.fd, "pkg", &one));
    try std.testing.expectEqual(OriginState.same, try gs.srcOrigin(&dig, &one));
    try std.testing.expect(try gs.hasValidSrcOffline(&dig, "pkg"));
    const still = try fsopen.readAlloc(a, old.fd, "tree/a.txt", .{ .source = .project, .max_bytes = 16 });
    defer a.free(still);
    try std.testing.expectEqualStrings("hi\n", still);
    try std.testing.expect((try fsopen.statOptional(a, old.fd, Origin.FILE, .{ .source = .project, .max_bytes = 0 }, .file)) == null);

    for (&others) |*other| {
        try std.testing.expectEqual(OriginState.unknown, try gs.srcOrigin(&dig, other));
        _ = try gs.tryPublishSrc(&dig, pdir.fd, "pkg", other);
        try std.testing.expectEqual(OriginState.same, try gs.srcOrigin(&dig, other));
        try std.testing.expectEqual(OriginState.unknown, try gs.srcOrigin(&dig, &one));
    }

    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, store_ptr: *const GlobalStore, d: *const [64]u8, pfd: fsopen.Fd, first: *const Origin, second: *const Origin) !void {
            var gs_copy = store_ptr.*;
            gs_copy.allocator = alloc;
            for ([_]*const Origin{ first, second }) |origin| {
                _ = try gs_copy.tryPublishSrc(d, pfd, "pkg", origin);
                try std.testing.expectEqual(OriginState.same, try gs_copy.srcOrigin(d, origin));
                var entry = try fsopen.openDirBeneath(alloc, gs_copy.src_dir.?.fd, d);
                defer entry.close();
                try std.testing.expect(try gs_copy.hasOrigin(entry.fd, d, origin));
                const text = try origin.textAlloc(alloc, d);
                defer alloc.free(text);
                try std.testing.expect(std.mem.indexOf(u8, text, origin.adapter) != null);
            }
        }
    }.body, .{ &gs, &dig, pdir.fd, &one, &others[0] });
    try std.testing.expect(runs >= 8);
}

test "error-path: GlobalStore.tryPublishBuilt" {
    const qsgate = @import("qsgate");
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "pkg");
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/b.txt", .data = "built\n" });
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);
    var tmp_dir = try fsopen.openDir(a, fsopen.CWD, tmp_abs, .{ .source = .typed, .max_bytes = 0 });
    defer tmp_dir.close();
    var pdir = try fsopen.openDirBeneath(a, tmp_dir.fd, "pkg");
    defer pdir.close();
    const bk: [64]u8 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".*;
    const pr: [64]u8 = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".*;
    const qpk_home = try std.fmt.allocPrint(a, "{s}/qpk-tpb", .{tmp_abs});
    defer a.free(qpk_home);
    var gs = try GlobalStore.open(a, .{ .quickpack_home = qpk_home }, .shared);
    defer gs.close();
    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, store_ptr: *const GlobalStore, bkey: *const [64]u8, prep: *const [64]u8, pfd: fsopen.Fd) !void {
            var gs_copy = store_ptr.*;
            gs_copy.allocator = alloc;
            _ = try gs_copy.tryPublishBuilt(bkey, prep, pfd, "pkg");
        }
    }.body, .{ &gs, &bk, &pr, pdir.fd });
    try std.testing.expect(runs >= 1);
}

test "error-path: openHomeDirStrict" {
    const qsgate = @import("qsgate");
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);
    const qpk_home = try std.fmt.allocPrint(a, "{s}/qpk-hdo", .{tmp_abs});
    defer a.free(qpk_home);
    const he: home_env_mod.HomeEnv = .{ .quickpack_home = qpk_home };
    try std.testing.expectError(error.InvalidHome, openHomeDirStrict(a, .{}));
    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, env: home_env_mod.HomeEnv) !void {
            var anc = try openHomeDirStrict(alloc, env);
            anc.deinit(alloc);
        }
    }.body, .{he});
    try std.testing.expect(runs >= 1);
}

test "error-path: GlobalStore.publish" {
    const qsgate = @import("qsgate");
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "pkg");
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/c.txt", .data = "common\n" });
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);
    var tmp_dir = try fsopen.openDir(a, fsopen.CWD, tmp_abs, .{ .source = .typed, .max_bytes = 0 });
    defer tmp_dir.close();
    var pdir = try fsopen.openDirBeneath(a, tmp_dir.fd, "pkg");
    defer pdir.close();
    const dig = try hashTreeFd(a, pdir.fd);
    const qpk_home = try std.fmt.allocPrint(a, "{s}/qpk-tpc", .{tmp_abs});
    defer a.free(qpk_home);
    var gs = try GlobalStore.open(a, .{ .quickpack_home = qpk_home }, .shared);
    defer gs.close();
    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, store_ptr: *const GlobalStore, d: *const [64]u8, pfd: fsopen.Fd) !void {
            var gs_copy = store_ptr.*;
            gs_copy.allocator = alloc;
            _ = try gs_copy.publish(.src, d, d, pfd, "pkg", null);
        }
    }.body, .{ &gs, &dig, pdir.fd });
    try std.testing.expect(runs >= 1);
}
