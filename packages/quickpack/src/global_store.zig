// SPDX-License-Identifier: Apache-2.0
//! Single owner for the per-user read-only content-addressed Quickpack store (#1272, Design v1.4).
//!
//! Layout under `$QUICKPACK_HOME/store/` (default `$HOME/.quickpack/store/`, owner-only `0700`):
//! - `.lock`: single advisory `flock(2)` lock file (`LOCK_SH` during installs/clones,
//!   `LOCK_EX` during `qpk store gc` and `.staging/` sweep).
//! - `.staging/<tmp>/`: ephemeral per-operation staging directories on the same filesystem.
//! - `src/<prepared_sha256>/`: immutable read-only source entries (`tree/` + `marker`).
//! - `built/<build_key>/`: immutable read-only built entries (`tree/` + `marker`), where
//!   `build_key` is the exact `qpk-build-v4` digest from `approval.zig`.
//!
//! Path-isolation invariant: no `$QUICKPACK_HOME/store/...` path is ever written to
//! `quickpack.lock`, `quickpack.yaml`, `qpk run` environment, or `qpk path` output.
const std = @import("std");
const fsopen = @import("fsopen");
const manifest = @import("manifest.zig");
const home_env_mod = @import("home_env.zig");
const receipt_mod = @import("receipt.zig");
const lock_reader = @import("lock_reader.zig");
const store = @import("store.zig");

const Allocator = std.mem.Allocator;

pub const MARKER_MAX_BYTES: usize = 2048;

pub const Error = error{
    OutOfMemory,
    InvalidHome,
    PathEscape,
    StoreCorrupted,
    IoFailed,
};

pub const MarkerKind = enum { src, built };

pub const EntryMarker = struct {
    kind: MarkerKind,
    key: [64]u8,
    prepared_sha256: [64]u8,
    built_tree_sha256: ?[64]u8 = null,
};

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
        else => error.IoFailed,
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

/// Single-owner audited `.typed` anchor for `$QUICKPACK_HOME` (`0700`).
fn openHomeDir(a: Allocator, home_env: home_env_mod.HomeEnv) Error!HomeAnchor {
    const home = home_env_mod.quickpackHome(a, home_env) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidHome,
    };
    errdefer a.free(home);
    if (!std.fs.path.isAbsolute(home)) return error.InvalidHome;

    var home_dir = fsopen.makeDirBeneath(a, fsopen.CWD, home, .{ .source = .typed, .max_bytes = 0 }) catch |err| return mapFsErr(err);
    errdefer home_dir.close();
    fsopen.tryChmodFd(home_dir.fd, 0o700);
    return .{ .home_path = home, .dir = home_dir };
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

/// Returns `$QUICKPACK_HOME/global` (caller owns returned slice).
pub fn globalProjectPath(a: Allocator, home_env: home_env_mod.HomeEnv) Error![]u8 {
    const home = home_env_mod.quickpackHome(a, home_env) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidHome,
    };
    defer a.free(home);
    if (!std.fs.path.isAbsolute(home)) return error.InvalidHome;
    return std.fmt.allocPrint(a, "{s}/global", .{home});
}

/// Ensures `$QUICKPACK_HOME` (`0700`) and `$QUICKPACK_HOME/global` (`0700`) exist via `fsopen`
/// (optionally auto-initializing `quickpack.yaml` if absent) and returns `$QUICKPACK_HOME/global`.
pub fn ensureGlobalProjectDir(a: Allocator, home_env: home_env_mod.HomeEnv, auto_init_manifest: bool) Error![]u8 {
    var anchor = try openHomeDir(a, home_env);
    defer anchor.deinit(a);

    var global_dir = fsopen.createAndOpenDirAt(a, anchor.dir.fd, "global", 0o700) catch |err| return mapFsErr(err);
    defer global_dir.close();
    fsopen.tryChmodFd(global_dir.fd, 0o700);

    if (auto_init_manifest) {
        const existing = fsopen.statOptional(a, global_dir.fd, manifest.MANIFEST_FILE, .{ .source = .project, .max_bytes = 0 }, .file) catch |err| return mapFsErr(err);
        if (existing == null) {
            const init_yaml = "package:\n  name: global\n  version: 0.0.0\n";
            fsopen.replaceFile(a, global_dir.fd, manifest.MANIFEST_FILE, init_yaml, .{ .source = .project, .max_bytes = 0 }) catch |err| return mapFsErr(err);
        }
    }

    return std.fmt.allocPrint(a, "{s}/global", .{anchor.home_path});
}

pub const GlobalStore = struct {
    allocator: Allocator,
    store_dir: fsopen.Dir,
    src_dir: fsopen.Dir,
    built_dir: fsopen.Dir,
    staging_dir: fsopen.Dir,
    lock: fsopen.FileLock,
    clone_opts: fsopen.CloneOptions = .{ .preserve_relative_symlinks = true },

    /// Opens `$QUICKPACK_HOME/store/` anchored via `fsopen` (`0700` owner-only) and acquires
    /// `flock(LOCK_SH)` (for installs/clones) or `flock(LOCK_EX)` (for `gc` / `.staging/` sweep).
    pub fn open(a: Allocator, home_env: home_env_mod.HomeEnv, lock_mode: fsopen.LockMode) Error!GlobalStore {
        var anchor = try openHomeDir(a, home_env);
        defer anchor.deinit(a);

        var store_dir = fsopen.createAndOpenDirAt(a, anchor.dir.fd, "store", 0o700) catch |err| return mapFsErr(err);
        errdefer store_dir.close();
        fsopen.tryChmodFd(store_dir.fd, 0o700);

        var lock = (fsopen.openAndLockAt(a, store_dir.fd, ".lock", lock_mode) catch |err| return mapFsErr(err)) orelse return error.IoFailed;
        errdefer lock.release();

        var src_dir = fsopen.createAndOpenDirAt(a, store_dir.fd, "src", 0o700) catch |err| return mapFsErr(err);
        errdefer src_dir.close();
        var built_dir = fsopen.createAndOpenDirAt(a, store_dir.fd, "built", 0o700) catch |err| return mapFsErr(err);
        errdefer built_dir.close();
        var staging_dir = fsopen.createAndOpenDirAt(a, store_dir.fd, ".staging", 0o700) catch |err| return mapFsErr(err);
        errdefer staging_dir.close();

        return .{
            .allocator = a,
            .store_dir = store_dir,
            .src_dir = src_dir,
            .built_dir = built_dir,
            .staging_dir = staging_dir,
            .lock = lock,
        };
    }

    pub fn close(self: *GlobalStore) void {
        self.staging_dir.close();
        self.built_dir.close();
        self.src_dir.close();
        self.lock.release();
        self.store_dir.close();
    }

    fn verifyEntryAt(
        self: *const GlobalStore,
        parent_fd: fsopen.Fd,
        bucket: []const u8,
        expected_kind: MarkerKind,
        key_hex: []const u8,
        expected_prepared: ?*const [64]u8,
    ) Error!?EntryMarker {
        if (!isLowerHex64(key_hex)) return error.PathEscape;
        const st_opt = fsopen.statOptional(self.allocator, parent_fd, key_hex, .{
            .source = .walk,
            .max_bytes = 0,
        }, .directory) catch |err| switch (err) {
            fsopen.Error.OutOfMemory => return error.OutOfMemory,
            else => {
                std.debug.print(
                    "qpk: store corruption detected in store/{s}/{s} ({s}); run `qpk store gc` or `qpk install --rebuild`\n",
                    .{ bucket, key_hex, @errorName(err) },
                );
                return error.StoreCorrupted;
            },
        };
        if (st_opt == null) return null;

        var entry_dir = fsopen.openDirBeneath(self.allocator, parent_fd, key_hex) catch |err| switch (err) {
            fsopen.Error.OutOfMemory => return error.OutOfMemory,
            else => {
                std.debug.print(
                    "qpk: store corruption detected in store/{s}/{s} ({s}); run `qpk store gc` or `qpk install --rebuild`\n",
                    .{ bucket, key_hex, @errorName(err) },
                );
                return error.StoreCorrupted;
            },
        };
        defer entry_dir.close();

        const marker_bytes = fsopen.readAlloc(self.allocator, entry_dir.fd, "marker", .{
            .source = .project,
            .max_bytes = MARKER_MAX_BYTES,
        }) catch |err| switch (err) {
            fsopen.Error.OutOfMemory => return error.OutOfMemory,
            else => {
                std.debug.print(
                    "qpk: store corruption detected in store/{s}/{s} (missing or unreadable marker); run `qpk store gc` or `qpk install --rebuild`\n",
                    .{ bucket, key_hex },
                );
                return error.StoreCorrupted;
            },
        };
        defer self.allocator.free(marker_bytes);

        const marker = parseMarker(marker_bytes) orelse {
            std.debug.print(
                "qpk: store corruption detected in store/{s}/{s} (malformed marker); run `qpk store gc` or `qpk install --rebuild`\n",
                .{ bucket, key_hex },
            );
            return error.StoreCorrupted;
        };
        if (marker.kind != expected_kind or !std.mem.eql(u8, &marker.key, key_hex)) {
            std.debug.print(
                "qpk: store corruption detected in store/{s}/{s} (marker key mismatch); run `qpk store gc` or `qpk install --rebuild`\n",
                .{ bucket, key_hex },
            );
            return error.StoreCorrupted;
        }
        if (expected_prepared) |ep| {
            if (!std.mem.eql(u8, &marker.prepared_sha256, ep)) {
                std.debug.print(
                    "qpk: store corruption detected in store/{s}/{s} (prepared digest mismatch); run `qpk store gc` or `qpk install --rebuild`\n",
                    .{ bucket, key_hex },
                );
                return error.StoreCorrupted;
            }
        }

        var tree_dir = fsopen.openDirBeneath(self.allocator, entry_dir.fd, "tree") catch |err| switch (err) {
            fsopen.Error.OutOfMemory => return error.OutOfMemory,
            else => {
                std.debug.print(
                    "qpk: store corruption detected in store/{s}/{s} (missing tree/); run `qpk store gc` or `qpk install --rebuild`\n",
                    .{ bucket, key_hex },
                );
                return error.StoreCorrupted;
            },
        };
        defer tree_dir.close();

        const actual_hash = hashTreeFd(self.allocator, tree_dir.fd) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                std.debug.print(
                    "qpk: store corruption detected in store/{s}/{s} (unreadable tree/); run `qpk store gc` or `qpk install --rebuild`\n",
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
                "qpk: store corruption detected in store/{s}/{s} (tree digest mismatch: expected {s}, got {s}); run `qpk store gc` or `qpk install --rebuild`\n",
                .{ bucket, key_hex, expected_tree, &actual_hash },
            );
            return error.StoreCorrupted;
        }
        return marker;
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

    fn cloneVerifiedTree(
        self: *const GlobalStore,
        parent_fd: fsopen.Fd,
        key_hex: []const u8,
        dst_dir_fd: fsopen.Fd,
    ) Error!fsopen.CloneMode {
        var entry_dir = fsopen.openDirBeneath(self.allocator, parent_fd, key_hex) catch |err| return mapFsErr(err);
        defer entry_dir.close();
        var tree_dir = fsopen.openDirBeneath(self.allocator, entry_dir.fd, "tree") catch |err| return mapFsErr(err);
        defer tree_dir.close();
        return fsopen.cloneOrCopyTreeAt(self.allocator, tree_dir.fd, dst_dir_fd, self.clone_opts) catch |err| return mapFsErr(err);
    }

    /// Returns true if `store/src/<prepared_sha256>/` exists and passes marker + full tree verification.
    pub fn hasValidSrc(self: *const GlobalStore, prepared_sha256: *const [64]u8) Error!bool {
        const marker = try self.verifyEntryAt(self.src_dir.fd, "src", .src, prepared_sha256, prepared_sha256);
        return marker != null;
    }

    /// Looks up `store/src/<prepared_sha256>/`, verifies its marker + full tree digest,
    /// and CoW-clones (or copies) its `tree/` into empty directory `dst_dir_fd`.
    pub fn tryCloneSrc(
        self: *const GlobalStore,
        prepared_sha256: *const [64]u8,
        dst_dir_fd: fsopen.Fd,
    ) Error!LookupOutcome {
        const marker = (try self.verifyEntryAt(self.src_dir.fd, "src", .src, prepared_sha256, prepared_sha256)) orelse return .miss;
        const mode = try self.cloneVerifiedTree(self.src_dir.fd, prepared_sha256, dst_dir_fd);
        return .{ .hit = .{ .clone_mode = mode, .tree_sha256 = marker.prepared_sha256 } };
    }

    /// Looks up `store/built/<build_key>/`, verifies its marker (`build_key`, `prepared_sha256`,
    /// `built_tree_sha256`) + full tree digest, and CoW-clones its `tree/` into `dst_dir_fd`.
    pub fn tryCloneBuilt(
        self: *const GlobalStore,
        build_key: *const [64]u8,
        prepared_sha256: *const [64]u8,
        dst_dir_fd: fsopen.Fd,
    ) Error!LookupOutcome {
        const marker = (try self.verifyEntryAt(self.built_dir.fd, "built", .built, build_key, prepared_sha256)) orelse return .miss;
        const mode = try self.cloneVerifiedTree(self.built_dir.fd, build_key, dst_dir_fd);
        return .{ .hit = .{ .clone_mode = mode, .tree_sha256 = marker.built_tree_sha256.? } };
    }

    /// Atomically publishes `src_tree_fd` into `store/src/<prepared_sha256>/` using the
    /// Design v1.4 publish order: populate `.staging/<tmp>/tree` -> write `marker` ->
    /// chmod children read-only -> recursive fsync -> `renameExclusiveAtZ` (`RENAME_EXCL` /
    /// `RENAME_NOREPLACE`) -> lock down root `0555` + fsync parent.
    /// On `EEXIST`, discards staging and verifies the winning entry.
    pub fn publishSrc(
        self: *const GlobalStore,
        prepared_sha256: *const [64]u8,
        src_tree_fd: fsopen.Fd,
    ) Error!void {
        _ = try self.publishCommon(self.src_dir.fd, "src", .src, prepared_sha256, prepared_sha256, src_tree_fd);
    }

    /// Atomically publishes `built_tree_fd` into `store/built/<build_key>/` and returns the
    /// verified `built_tree_sha256` of the published (or concurrently winning) store entry.
    pub fn publishBuilt(
        self: *const GlobalStore,
        build_key: *const [64]u8,
        prepared_sha256: *const [64]u8,
        built_tree_fd: fsopen.Fd,
    ) Error![64]u8 {
        return self.publishCommon(self.built_dir.fd, "built", .built, build_key, prepared_sha256, built_tree_fd);
    }

    fn publishCommon(
        self: *const GlobalStore,
        target_parent_fd: fsopen.Fd,
        bucket: []const u8,
        kind: MarkerKind,
        key_hex: *const [64]u8,
        prepared_sha256: *const [64]u8,
        input_tree_fd: fsopen.Fd,
    ) Error![64]u8 {
        if (!isLowerHex64(key_hex) or !isLowerHex64(prepared_sha256)) return error.PathEscape;

        const stg_name = fsopen.makeTempDirAt(self.allocator, self.staging_dir.fd, "s-") catch |err| return mapFsErr(err);
        defer self.allocator.free(stg_name);
        var keep_staging = false;
        defer if (!keep_staging) {
            fsopen.deleteTreeBestEffortAt(self.allocator, self.staging_dir.fd, stg_name);
        };

        var stg_entry = fsopen.openDirBeneath(self.allocator, self.staging_dir.fd, stg_name) catch |err| return mapFsErr(err);
        defer stg_entry.close();

        var stg_tree = fsopen.createAndOpenDirAt(self.allocator, stg_entry.fd, "tree", 0o755) catch |err| return mapFsErr(err);
        var stg_tree_open = true;
        errdefer if (stg_tree_open) stg_tree.close();

        _ = fsopen.cloneOrCopyTreeAt(self.allocator, input_tree_fd, stg_tree.fd, self.clone_opts) catch |err| return mapFsErr(err);
        const tree_digest = try hashTreeFd(self.allocator, stg_tree.fd);
        if (kind == .src and !std.mem.eql(u8, &tree_digest, prepared_sha256)) {
            // If the source tree legitimately contains a non-owner-writable file (e.g. 0444),
            // its raw `sha256-tree-v2` matches `prepared_sha256` while the store's owner-writable
            // clone round-trip would alter its mode bit. Skip caching cleanly instead of corrupting.
            const fetcher = @import("fetcher.zig");
            const raw_digest = fetcher.hashTreeFd(self.allocator, input_tree_fd) catch |err| return switch (err) {
                fetcher.FetchError.OutOfMemory => error.OutOfMemory,
                else => error.StoreCorrupted,
            };
            if (std.mem.eql(u8, &raw_digest, prepared_sha256)) {
                stg_tree.close();
                stg_tree_open = false;
                return prepared_sha256.*;
            }
            return error.StoreCorrupted;
        }
        stg_tree.close();
        stg_tree_open = false;

        const marker_bytes = switch (kind) {
            .src => try formatSrcMarker(self.allocator, prepared_sha256),
            .built => try formatBuiltMarker(self.allocator, key_hex, prepared_sha256, &tree_digest),
        };
        defer self.allocator.free(marker_bytes);
        fsopen.replaceFile(self.allocator, stg_entry.fd, "marker", marker_bytes, .{
            .source = .project,
            .max_bytes = 0,
        }) catch |err| return mapFsErr(err);

        // Chmod all files/subdirs inside staging read-only, then recursively fsync before rename.
        fsopen.chmodTreeChildrenReadOnlyAt(self.allocator, stg_entry.fd) catch |err| return mapFsErr(err);
        fsopen.syncTreeAt(self.allocator, stg_entry.fd) catch |err| return mapFsErr(err);

        const key_z = try self.allocator.dupeSentinel(u8, key_hex, 0);
        defer self.allocator.free(key_z);
        const outcome = fsopen.renameExclusiveAtZ(self.staging_dir.fd, stg_name, target_parent_fd, key_z) catch |err| return mapFsErr(err);
        switch (outcome) {
            .renamed => {
                keep_staging = true;
                fsopen.chmodDirNoFollowAtZ(target_parent_fd, key_z, 0o555) catch |err| return mapFsErr(err);
                _ = fsopen.syncFd(target_parent_fd) catch |err| return mapFsErr(err);
                return tree_digest;
            },
            .already_exists => {
                // Another concurrent installer won: discard our staging dir (via defer) and
                // verify the winner's entry before trusting it.
                const winner = (try self.verifyEntryAt(target_parent_fd, bucket, kind, key_hex, prepared_sha256)) orelse return error.StoreCorrupted;
                return switch (kind) {
                    .src => winner.prepared_sha256,
                    .built => winner.built_tree_sha256.?,
                };
            },
        }
    }

    /// Opportunistically sweeps orphaned `.staging/` directories ONLY if a non-blocking
    /// `flock(LOCK_EX | LOCK_NB)` succeeds (never while any other install holds `LOCK_SH`).
    pub fn trySweepStaging(a: Allocator, home_env: home_env_mod.HomeEnv) Error!usize {
        var anchor = try openHomeDir(a, home_env);
        defer anchor.deinit(a);
        const st_opt = fsopen.statOptional(a, anchor.dir.fd, "store", .{ .source = .walk, .max_bytes = 0 }, .directory) catch |err| return mapFsErr(err);
        if (st_opt == null) return 0;
        var store_dir = fsopen.openDirBeneath(a, anchor.dir.fd, "store") catch |err| return mapFsErr(err);
        defer store_dir.close();
        var lock = (fsopen.openAndLockAt(a, store_dir.fd, ".lock", .try_exclusive) catch |err| return mapFsErr(err)) orelse return 0;
        defer lock.release();
        const stg_opt = fsopen.statOptional(a, store_dir.fd, ".staging", .{ .source = .walk, .max_bytes = 0 }, .directory) catch |err| return mapFsErr(err);
        if (stg_opt == null) return 0;
        var stg_dir = fsopen.openDirBeneath(a, store_dir.fd, ".staging") catch |err| return mapFsErr(err);
        defer stg_dir.close();
        return sweepDirEntries(a, stg_dir.fd, false);
    }

    /// Refreshes an existing `store/built/<build_key>/` entry after `qpk install --rebuild`
    /// ONLY if a non-blocking `flock(LOCK_EX | LOCK_NB)` can be acquired (so concurrent
    /// installers holding `LOCK_SH` are never disrupted).
    pub fn tryRefreshBuiltOnRebuild(
        a: Allocator,
        home_env: home_env_mod.HomeEnv,
        build_key: *const [64]u8,
        prepared_sha256: *const [64]u8,
        built_tree_fd: fsopen.Fd,
    ) Error!void {
        var anchor = try openHomeDir(a, home_env);
        defer anchor.deinit(a);
        const st_opt = fsopen.statOptional(a, anchor.dir.fd, "store", .{ .source = .walk, .max_bytes = 0 }, .directory) catch |err| return mapFsErr(err);
        if (st_opt == null) return;
        var store_dir = fsopen.openDirBeneath(a, anchor.dir.fd, "store") catch |err| return mapFsErr(err);
        defer store_dir.close();
        var lock = (fsopen.openAndLockAt(a, store_dir.fd, ".lock", .try_exclusive) catch |err| return mapFsErr(err)) orelse {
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
        var stg_tree = fsopen.createAndOpenDirAt(a, stg_entry.fd, "tree", 0o755) catch |err| return mapFsErr(err);
        var stg_tree_open = true;
        errdefer if (stg_tree_open) stg_tree.close();

        _ = fsopen.cloneOrCopyTreeAt(a, built_tree_fd, stg_tree.fd, .{}) catch |err| return mapFsErr(err);
        const tree_digest = try hashTreeFd(a, stg_tree.fd);
        stg_tree.close();
        stg_tree_open = false;

        const marker_bytes = try formatBuiltMarker(a, build_key, prepared_sha256, &tree_digest);
        defer a.free(marker_bytes);
        fsopen.replaceFile(a, stg_entry.fd, "marker", marker_bytes, .{
            .source = .project,
            .max_bytes = 0,
        }) catch |err| return mapFsErr(err);
        fsopen.chmodTreeChildrenReadOnlyAt(a, stg_entry.fd) catch |err| return mapFsErr(err);
        fsopen.syncTreeAt(a, stg_entry.fd) catch |err| return mapFsErr(err);

        const key_z = try a.dupeSentinel(u8, build_key, 0);
        defer a.free(key_z);
        _ = fsopen.removeTreeAt(a, built_dir.fd, build_key) catch |err| return mapFsErr(err);
        const outcome = fsopen.renameExclusiveAtZ(staging_dir.fd, stg_name, built_dir.fd, key_z) catch |err| return mapFsErr(err);
        if (outcome == .renamed) {
            keep_staging = true;
            fsopen.chmodDirNoFollowAtZ(built_dir.fd, key_z, 0o555) catch |err| return mapFsErr(err);
            _ = fsopen.syncFd(built_dir.fd) catch |err| return mapFsErr(err);
        }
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
        var rd = lock_reader.read(a, project_dir_fd, manifest.LOCK_FILE, manifest.LOCK_FILE, .{
            .command = "",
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
    var gs = try GlobalStore.open(a, home_env, .exclusive);
    defer gs.close();

    var report: GcReport = .{};
    report.staging_removed = try sweepDirEntries(a, gs.staging_dir.fd, dry_run);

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
        var anchor = try openHomeDir(a, home_env);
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

    try gcBucket(a, &gs, gs.src_dir.fd, .src, &keep_src, dry_run, remove_all, &report.src_removed, &report.src_kept, &report.corrupted_removed);
    try gcBucket(a, &gs, gs.built_dir.fd, .built, &keep_built, dry_run, remove_all, &report.built_removed, &report.built_kept, &report.corrupted_removed);

    if (!dry_run) {
        _ = fsopen.syncFd(gs.src_dir.fd) catch |err| return mapFsErr(err);
        _ = fsopen.syncFd(gs.built_dir.fd) catch |err| return mapFsErr(err);
        _ = fsopen.syncFd(gs.staging_dir.fd) catch |err| return mapFsErr(err);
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
    var anchor = try openHomeDir(a, home_env);
    defer anchor.deinit(a);
    const st_opt = fsopen.statOptional(a, anchor.dir.fd, "store", .{
        .source = .walk,
        .max_bytes = 0,
    }, .directory) catch |err| return mapFsErr(err);
    if (st_opt == null) return .absent;

    var store_dir = fsopen.openDirBeneath(a, anchor.dir.fd, "store") catch |err| return mapFsErr(err);
    defer store_dir.close();
    var lock = (fsopen.openAndLockAt(a, store_dir.fd, ".lock", .try_exclusive) catch |err| return mapFsErr(err)) orelse return .store_busy;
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

    _ = fsopen.removeTreeAt(a, src_dir.fd, prepared_sha256) catch |err| return mapFsErr(err);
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
                _ = fsopen.removeTreeAt(a, bucket_fd, name) catch |err| return mapFsErr(err);
            }
            out_removed.* += 1;
            out_corrupted.* += 1;
            continue;
        }
        if (remove_all or !keep_keys.contains(name)) {
            if (!dry_run) {
                _ = fsopen.removeTreeAt(a, bucket_fd, name) catch |err| return mapFsErr(err);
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
        try std.testing.expectEqual(LookupOutcome.miss, try gs.tryCloneSrc(&prep_sha, dst1.fd));

        // Publish src and clone it out.
        try gs.publishSrc(&prep_sha, src_dir.fd);
        const hit_src = try gs.tryCloneSrc(&prep_sha, dst1.fd);
        switch (hit_src) {
            .hit => |h| try std.testing.expectEqualStrings(&prep_sha, &h.tree_sha256),
            .miss => return error.TestUnexpectedResult,
        }
        try std.testing.expectEqualStrings(&prep_sha, &(try hashTreeFd(a, dst1.fd)));

        // Mutating project clone does NOT mutate read-only store entry.
        try fsopen.replaceFile(a, dst1.fd, "hello.txt", "mutated in project\n", .{ .source = .project, .max_bytes = 0 });
        var dst2 = try fsopen.createAndOpenDirAt(a, tmp_dir.fd, "dst2", 0o755);
        defer dst2.close();
        const hit_src2 = try gs.tryCloneSrc(&prep_sha, dst2.fd);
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
        const hit_b = try gs.tryCloneBuilt(&build_key, &prep_sha, dst_b.fd);
        switch (hit_b) {
            .hit => |h| {
                try std.testing.expectEqual(fsopen.CloneMode.copy, h.clone_mode);
                try std.testing.expectEqualStrings(&built_sha, &h.tree_sha256);
            },
            .miss => return error.TestUnexpectedResult,
        }
        try std.testing.expectEqualStrings(&built_sha, &(try hashTreeFd(a, dst_b.fd)));

        // Tamper a file inside store/built/<build_key>/tree/ -> tryCloneBuilt MUST fail closed with StoreCorrupted!
        var built_entry = try fsopen.openDirBeneath(a, gs.built_dir.fd, &build_key);
        defer built_entry.close();
        try fsopen.chmodTreeWritableAt(a, built_entry.fd);
        var built_tree_sub = try fsopen.openDirBeneath(a, built_entry.fd, "tree");
        defer built_tree_sub.close();
        try fsopen.replaceFile(a, built_tree_sub.fd, "out.o", "tampered!\n", .{ .source = .project, .max_bytes = 0 });

        var dst_corrupt = try fsopen.createAndOpenDirAt(a, tmp_dir.fd, "dst_corrupt", 0o755);
        defer dst_corrupt.close();
        try std.testing.expectError(error.StoreCorrupted, gs.tryCloneBuilt(&build_key, &prep_sha, dst_corrupt.fd));

        // Leave an orphan staging dir for gc to sweep.
        const orphan = try fsopen.makeTempDirAt(a, gs.staging_dir.fd, "s-");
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

test "error-path: globalProjectPath" {
    const qsgate = @import("qsgate");
    try std.testing.expectError(error.InvalidHome, globalProjectPath(std.testing.allocator, .{ .quickpack_home = "relative" }));
    const runs = try qsgate.run(struct {
        fn runFn(a: Allocator) !void {
            const p = try globalProjectPath(a, .{ .quickpack_home = "/tmp/qpk-ep-test" });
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

test "error-path: GlobalStore.tryCloneSrc" {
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
        fn runFn(a: Allocator, he: home_env_mod.HomeEnv, prep: *const [64]u8, tfd: fsopen.Fd) !void {
            var gs = try GlobalStore.open(a, he, .shared);
            defer gs.close();
            const dname = try fsopen.makeTempDirAt(a, tfd, "c-");
            defer a.free(dname);
            defer fsopen.deleteTreeBestEffortAt(a, tfd, dname);
            var dst = try fsopen.openDirBeneath(a, tfd, dname);
            defer dst.close();
            _ = try GlobalStore.tryCloneSrc(&gs, prep, dst.fd);
        }
    }.runFn, .{ home_env, &prep_sha, tmp_dir.fd });
    try std.testing.expect(runs >= 1);
}

test "error-path: GlobalStore.tryCloneBuilt" {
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
    {
        var gs0 = try GlobalStore.open(a0, home_env, .shared);
        defer gs0.close();
        _ = try gs0.publishBuilt(&bkey, &prep, bdir.fd);
    }
    const runs = try qsgate.run(struct {
        fn runFn(a: Allocator, he: home_env_mod.HomeEnv, bk: *const [64]u8, pr: *const [64]u8, tfd: fsopen.Fd) !void {
            var gs = try GlobalStore.open(a, he, .shared);
            defer gs.close();
            const dname = try fsopen.makeTempDirAt(a, tfd, "b-");
            defer a.free(dname);
            defer fsopen.deleteTreeBestEffortAt(a, tfd, dname);
            var dst = try fsopen.openDirBeneath(a, tfd, dname);
            defer dst.close();
            _ = try GlobalStore.tryCloneBuilt(&gs, bk, pr, dst.fd);
        }
    }.runFn, .{ home_env, &bkey, &prep, tmp_dir.fd });
    try std.testing.expect(runs >= 1);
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

test "error-path: GlobalStore.hasValidSrc" {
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
            _ = try gs.hasValidSrc(key);
        }
    }.runFn, .{ home_env, &absent });
    try std.testing.expect(runs >= 1);
}

test "error-path: GlobalStore.tryRefreshBuiltOnRebuild" {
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
    //    marker.prepared_sha256 and tree hash still match): tryCloneBuilt(<key_b>) MUST fail StoreCorrupted.
    _ = try gs.publishBuilt(&key_a, &prep, bdir.fd);
    const key_a_z = try a.dupeSentinel(u8, &key_a, 0);
    defer a.free(key_a_z);
    const key_b_z = try a.dupeSentinel(u8, &key_b, 0);
    defer a.free(key_b_z);
    try std.testing.expectEqual(
        fsopen.RenameExclOutcome.renamed,
        try fsopen.renameExclusiveAtZ(gs.built_dir.fd, key_a_z, gs.built_dir.fd, key_b_z),
    );
    const dst_name = try fsopen.makeTempDirAt(a, tmp_dir.fd, "dst-");
    defer a.free(dst_name);
    defer fsopen.deleteTreeBestEffortAt(a, tmp_dir.fd, dst_name);
    var dst_dir = try fsopen.openDirBeneath(a, tmp_dir.fd, dst_name);
    defer dst_dir.close();
    try std.testing.expectError(error.StoreCorrupted, gs.tryCloneBuilt(&key_b, &prep, dst_dir.fd));

    // 2. Publish valid store/src/<src_digest>, rename dir to <key_b>: tryCloneSrc(<key_b>) MUST fail StoreCorrupted.
    try gs.publishSrc(&src_digest, bdir.fd);
    const src_z = try a.dupeSentinel(u8, &src_digest, 0);
    defer a.free(src_z);
    try std.testing.expectEqual(
        fsopen.RenameExclOutcome.renamed,
        try fsopen.renameExclusiveAtZ(gs.src_dir.fd, src_z, gs.src_dir.fd, key_b_z),
    );
    try std.testing.expectError(error.StoreCorrupted, gs.tryCloneSrc(&key_b, dst_dir.fd));
}
