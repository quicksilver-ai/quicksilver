//! Self-managed Quicksilver runtime toolchain (`qpk runtime install|use|update|list|which`).
//!
//! Manages Quicksilver versions in `~/.quickpack/toolchains/quicksilver/<version>/` with a
//! `~/.quickpack/current` symlink (just like `volta` / `nvm` + `npm` + `node`) and links
//! `.quickpack/runtime` for per-project `toolchain: quicksilver:` pinning.

const std = @import("std");
const builtin = @import("builtin");
const fsopen = @import("fsopen");
const activation = @import("activation.zig");
const project_lock = @import("project_lock.zig");
const approval = @import("approval.zig");
const fetcher = @import("fetcher.zig");
const manifest = @import("manifest.zig");
const store = @import("store.zig");
const tools = @import("tools.zig");

const Allocator = std.mem.Allocator;

/// Single owner of the installed Quicksilver runtime directory layout (`<version>/bin/`, `<version>/lib/`,
/// and `<version>/.qpk-runtime`). Both the installer and downstream consumers (such as the Python binding
/// reading `lib_dir=` from `.qpk-runtime`) derive the library directory from these constants.
pub const BIN_SUBDIR = "bin";
pub const LIB_SUBDIR = "lib";
pub const STATE_MARKER = ".qpk-runtime";
pub const TOOLCHAINS_SUBDIR = "toolchains/quicksilver";

/// Build `<qp_home>/toolchains/quicksilver` from an already-resolved quickpack home path.
pub fn toolchainsRootFromHome(allocator: Allocator, qp_home: []const u8) ![]u8 {
    return std.fmt.allocPrint(allocator, "{s}/{s}", .{ qp_home, TOOLCHAINS_SUBDIR });
}

/// Build `.history/<version>` relative to a toolchains root.
pub fn runtimeHistoryRel(allocator: Allocator, version: []const u8) ![]u8 {
    return std.fmt.allocPrint(allocator, ".history/{s}", .{version});
}

/// Build `<toolchains_root>/.history/<version>` from an already-resolved toolchains root.
pub fn runtimeHistoryDir(allocator: Allocator, tc_root: []const u8, version: []const u8) ![]u8 {
    return std.fmt.allocPrint(allocator, "{s}/.history/{s}", .{ tc_root, version });
}

/// Platform shared library filename for `libquicksilver`.
pub fn libFilename() []const u8 {
    return switch (builtin.os.tag) {
        .macos => "libquicksilver.dylib",
        .windows => "quicksilver.dll",
        else => "libquicksilver.so",
    };
}

/// Typed home/path environment resolved once at CLI startup via `qsenv`.
pub const HomeEnv = struct {
    quickpack_home: ?[]const u8 = null,
    home: ?[]const u8 = null,
};

/// Typed inputs to `runtime.resolve` — the single decider for which `libquicksilver`
/// library a process loads (`py-runtime-class` design rev 2.2, D1-D6, D7(b), one-hop D8).
pub const ResolveEnv = struct {
    quicksilver_lib: ?[]const u8 = null,
    home: HomeEnv = .{},
    cwd: []const u8,
};

pub const ResolveSource = enum {
    quicksilver_lib,
    project_pin,
    home_current,
};

pub const ResolveError = error{
    MissingLibrary,
    PinSymlinkEscape,
    NotASymlink,
    MissingTarget,
    ChainedSymlink,
    NotADirectory,
    TargetOutsideHome,
    RecoveryPending,
    MissingMarker,
    InvalidMarker,
    HashMismatch,
};

pub const InvalidReason = enum {
    missing_library,
    pin_symlink_escape,
    not_a_symlink,
    missing_target,
    chained_symlink,
    not_a_directory,
    target_outside_home,
    recovery_pending,
    missing_marker,
    invalid_marker,
    hash_mismatch,

    pub fn fromError(err: anyerror) ?InvalidReason {
        return switch (err) {
            error.MissingLibrary => .missing_library,
            error.PinSymlinkEscape => .pin_symlink_escape,
            error.NotASymlink => .not_a_symlink,
            error.MissingTarget => .missing_target,
            error.ChainedSymlink => .chained_symlink,
            error.NotADirectory => .not_a_directory,
            error.TargetOutsideHome => .target_outside_home,
            error.RecoveryPending => .recovery_pending,
            error.MissingMarker => .missing_marker,
            error.InvalidMarker => .invalid_marker,
            error.HashMismatch => .hash_mismatch,
            else => null,
        };
    }

    pub fn tag(self: InvalidReason) []const u8 {
        return @tagName(self);
    }

    pub fn describe(self: InvalidReason) []const u8 {
        return switch (self) {
            .missing_library => "library file is missing or not a regular file",
            .pin_symlink_escape => ".quickpack directory must not be a symlink",
            .not_a_symlink => "runtime pointer must be a symlink",
            .missing_target => "runtime symlink target does not exist",
            .chained_symlink => "runtime symlink target must not be a symlink (one hop only)",
            .not_a_directory => "runtime symlink target is not a directory",
            .target_outside_home => "runtime symlink target must sit under QUICKPACK_HOME",
            .recovery_pending => "runtime update recovery is pending; run `qpk runtime update` or `qpk runtime rollback` first",
            .missing_marker => "runtime slot is missing .qpk-runtime state marker",
            .invalid_marker => "runtime .qpk-runtime state marker is invalid",
            .hash_mismatch => "runtime payload failed SHA-256 verification",
        };
    }
};

pub const SelectedRuntime = struct {
    lib_path: []u8,
    bin_dir: ?[]u8,
    source: ResolveSource,

    pub fn deinit(self: *SelectedRuntime, allocator: Allocator) void {
        allocator.free(self.lib_path);
        if (self.bin_dir) |b| allocator.free(b);
    }
};

fn recordCandidate(allocator: Allocator, out: ?*?[]u8, path: []const u8) Allocator.Error!void {
    if (out) |slot| {
        if (slot.*) |prev| allocator.free(prev);
        slot.* = null;
        slot.* = try allocator.dupe(u8, path);
    }
}

/// Checks `requested_ver` against a manifest's declared `toolchain.quicksilver` version (M5/N3).
/// Runs before building or re-linking `current`; skipped when the manifest has no `toolchain:` block.
pub fn checkToolchainPin(manifest_toolchain_ver: ?[]const u8, requested_ver: []const u8) error{ToolchainVersionMismatch}!void {
    const want = manifest_toolchain_ver orelse return;
    if (want.len == 0) return;
    if (!std.mem.eql(u8, want, requested_ver)) {
        std.debug.print(
            "qpk runtime: requested version '{s}' disagrees with quickpack.yaml toolchain.quicksilver '{s}'\n",
            .{ requested_ver, want },
        );
        return error.ToolchainVersionMismatch;
    }
}

fn isStrictlyUnder(path: []const u8, dir: []const u8) bool {
    if (std.mem.eql(u8, dir, "/")) return path.len > 1 and path[0] == '/';
    return path.len > dir.len and std.mem.startsWith(u8, path, dir) and path[dir.len] == '/';
}

fn verifySlotDir(allocator: Allocator, io: std.Io, slot_dir: []const u8) (ResolveError || Allocator.Error)!void {
    var dir = store.Dir.openPath(allocator, slot_dir) catch return error.MissingTarget;
    defer dir.close();

    const payload = (fsopen.readOptional(allocator, dir.fd, STATE_MARKER, .{
        .source = .project,
        .max_bytes = 4096,
    }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidMarker,
    }) orelse return error.MissingMarker;
    defer allocator.free(payload);

    verifyRuntimePayload(allocator, io, slot_dir, payload) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.InvalidSnapshot => return error.InvalidMarker,
        error.HashMismatch => return error.HashMismatch,
        else => return error.InvalidMarker,
    };

    var lib_dir = fsopen.openDirBeneath(allocator, dir.fd, LIB_SUBDIR) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.MissingLibrary,
    };
    defer lib_dir.close();
    const lib_st = (fsopen.statOptional(allocator, lib_dir.fd, libFilename(), .{
        .source = .walk,
        .max_bytes = 0,
    }, .file) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.MissingLibrary,
    }) orelse return error.MissingLibrary;
    _ = lib_st;
}

fn resolveLinkSlot(
    allocator: Allocator,
    io: std.Io,
    home_env: HomeEnv,
    parent_fd: fsopen.Fd,
    parent_path: []const u8,
    link_name: []const u8,
    full_link_path: []const u8,
    source: ResolveSource,
    invalid_candidate: ?*?[]u8,
) (ResolveError || Allocator.Error)!SelectedRuntime {
    const link_st = fsopen.statNoFollow(allocator, parent_fd, link_name) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        try recordCandidate(allocator, invalid_candidate, full_link_path);
        return error.MissingTarget;
    };
    if (link_st.kind != .symlink) {
        try recordCandidate(allocator, invalid_candidate, full_link_path);
        return error.NotASymlink;
    }

    const raw_target = fsopen.readLinkAt(allocator, parent_fd, link_name) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        try recordCandidate(allocator, invalid_candidate, full_link_path);
        return error.MissingTarget;
    };
    defer allocator.free(raw_target);

    const target_path = if (raw_target.len > 0 and raw_target[0] == '/')
        try allocator.dupe(u8, raw_target)
    else blk: {
        const canon_parent = fsopen.canonicalPath(allocator, parent_path) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            try recordCandidate(allocator, invalid_candidate, full_link_path);
            return error.MissingTarget;
        };
        defer allocator.free(canon_parent);
        break :blk try std.fs.path.resolve(allocator, &.{ canon_parent, raw_target });
    };
    defer allocator.free(target_path);

    // Strictly one hop (D8): the target itself must be a real directory, never another symlink.
    const target_st = fsopen.statNoFollow(allocator, fsopen.CWD, target_path) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        try recordCandidate(allocator, invalid_candidate, full_link_path);
        return error.MissingTarget;
    };
    if (target_st.kind == .symlink) {
        try recordCandidate(allocator, invalid_candidate, full_link_path);
        return error.ChainedSymlink;
    }
    if (target_st.kind != .directory) {
        try recordCandidate(allocator, invalid_candidate, full_link_path);
        return error.NotADirectory;
    }

    // D8 + D7(b) deny-by-default: target must sit at `<canon_home>/toolchains/quicksilver/<safe_ver>`
    // with no intermediate symlink under `<canon_home>`, so the pending-recovery check can never be skipped.
    const qp_home = (try quickpackHomeOptional(allocator, home_env)) orelse {
        try recordCandidate(allocator, invalid_candidate, full_link_path);
        return error.TargetOutsideHome;
    };
    defer allocator.free(qp_home);
    const canon_home = fsopen.canonicalPath(allocator, qp_home) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        try recordCandidate(allocator, invalid_candidate, full_link_path);
        return error.TargetOutsideHome;
    };
    defer allocator.free(canon_home);
    const expected_tc_root = try toolchainsRootFromHome(allocator, canon_home);
    defer allocator.free(expected_tc_root);
    const canon_tc_root = fsopen.canonicalPath(allocator, expected_tc_root) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        try recordCandidate(allocator, invalid_candidate, full_link_path);
        return error.TargetOutsideHome;
    };
    defer allocator.free(canon_tc_root);
    if (!std.mem.eql(u8, canon_tc_root, expected_tc_root)) {
        try recordCandidate(allocator, invalid_candidate, full_link_path);
        return error.TargetOutsideHome;
    }
    const canon_target = fsopen.canonicalPath(allocator, target_path) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        try recordCandidate(allocator, invalid_candidate, full_link_path);
        return error.MissingTarget;
    };
    defer allocator.free(canon_target);

    if (!isStrictlyUnder(canon_target, canon_tc_root)) {
        try recordCandidate(allocator, invalid_candidate, full_link_path);
        return error.TargetOutsideHome;
    }
    const ver_part = canon_target[canon_tc_root.len + 1 ..];
    if (ver_part.len == 0 or ver_part[0] == '.' or std.mem.indexOfScalar(u8, ver_part, '/') != null or !manifest.isSafeName(ver_part)) {
        try recordCandidate(allocator, invalid_candidate, full_link_path);
        return error.TargetOutsideHome;
    }

    // D7(b): unconditionally check pending recovery without ever executing recovery.
    var tc_dir = store.Dir.openPath(allocator, canon_tc_root) catch {
        try recordCandidate(allocator, invalid_candidate, full_link_path);
        return error.TargetOutsideHome;
    };
    defer tc_dir.close();
    const history_rel = try runtimeHistoryRel(allocator, ver_part);
    defer allocator.free(history_rel);
    const pending_recovery = project_lock.hasPendingRecovery(allocator, tc_dir.fd, history_rel) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.PathEscape, error.IoFailed => {
            try recordCandidate(allocator, invalid_candidate, full_link_path);
            return error.RecoveryPending;
        },
    };
    if (pending_recovery) {
        try recordCandidate(allocator, invalid_candidate, full_link_path);
        return error.RecoveryPending;
    }

    verifySlotDir(allocator, io, canon_target) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        try recordCandidate(allocator, invalid_candidate, full_link_path);
        return err;
    };

    const lib_path = try std.fmt.allocPrint(allocator, "{s}/{s}/{s}", .{ canon_target, LIB_SUBDIR, libFilename() });
    errdefer allocator.free(lib_path);
    const bin_dir = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ canon_target, BIN_SUBDIR });
    return .{
        .lib_path = lib_path,
        .bin_dir = bin_dir,
        .source = source,
    };
}

/// Single decider for which `libquicksilver` a process loads (`QUICKSILVER_LIB` >
/// `<cwd>/.quickpack/runtime` > `<home>/current`). Returns `SelectedRuntime` on hit,
/// `null` when no runtime is selected, or a typed `ResolveError` on an invalid selected
/// runtime (recording the offending candidate into `invalid_candidate` when non-null).
/// Never runs recovery and never falls through past an invalid selected runtime.
pub fn resolve(
    allocator: Allocator,
    io: std.Io,
    env: ResolveEnv,
    invalid_candidate: ?*?[]u8,
) (ResolveError || Allocator.Error)!?SelectedRuntime {
    // 1. Explicit user override: QUICKSILVER_LIB (empty counts as unset).
    //    Exports canonical absolute path so children that change cwd still load the exact file.
    if (env.quicksilver_lib) |explicit| {
        if (explicit.len > 0) {
            const explicit_abs = if (explicit[0] == '/')
                try allocator.dupe(u8, explicit)
            else
                try std.fs.path.resolve(allocator, &.{ env.cwd, explicit });
            defer allocator.free(explicit_abs);
            const canon = fsopen.canonicalPath(allocator, explicit_abs) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                try recordCandidate(allocator, invalid_candidate, explicit);
                return error.MissingLibrary;
            };
            var canon_owned = true;
            defer if (canon_owned) allocator.free(canon);
            const st = fsopen.statNoFollow(allocator, fsopen.CWD, canon) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                try recordCandidate(allocator, invalid_candidate, explicit);
                return error.MissingLibrary;
            };
            if (st.kind != .file) {
                try recordCandidate(allocator, invalid_candidate, explicit);
                return error.MissingLibrary;
            }
            canon_owned = false;
            return .{
                .lib_path = canon,
                .bin_dir = null,
                .source = .quicksilver_lib,
            };
        }
    }

    // 2. Project pin: `<cwd>/.quickpack/runtime` (current folder only, no parent walk).
    const store_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ env.cwd, manifest.STORE_DIR });
    defer allocator.free(store_path);
    var opened_store = try store.Store.openOptional(allocator, env.cwd, .live);
    defer opened_store.deinit(allocator);
    switch (opened_store) {
        .ok => |s| {
            const pin_st_opt = fsopen.statAnyOptional(allocator, s.fd, "runtime", .{
                .source = .walk,
                .max_bytes = 0,
            }) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                try recordCandidate(allocator, invalid_candidate, store_path);
                return error.PinSymlinkEscape;
            };
            if (pin_st_opt != null) {
                const pin_path = try std.fmt.allocPrint(allocator, "{s}/runtime", .{store_path});
                defer allocator.free(pin_path);
                return try resolveLinkSlot(allocator, io, env.home, s.fd, store_path, "runtime", pin_path, .project_pin, invalid_candidate);
            }
        },
        .missing => {},
        .wrong_type, .unreadable => {
            try recordCandidate(allocator, invalid_candidate, store_path);
            return error.PinSymlinkEscape;
        },
    }

    // 3. Global active runtime: `<home>/current` (empty QUICKPACK_HOME falls back to HOME;
    //    unset or empty HOME yields `null`). Only a missing home directory maps to `null`;
    //    unreadable or non-directory home paths fail closed as `error.MissingTarget`.
    const qp_home = (try quickpackHomeOptional(allocator, env.home)) orelse return null;
    defer allocator.free(qp_home);
    const canon_home = (fsopen.canonicalPathOptional(allocator, qp_home) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        try recordCandidate(allocator, invalid_candidate, qp_home);
        return error.MissingTarget;
    }) orelse return null;
    defer allocator.free(canon_home);
    var home_dir = store.Dir.openPath(allocator, canon_home) catch {
        try recordCandidate(allocator, invalid_candidate, qp_home);
        return error.MissingTarget;
    };
    defer home_dir.close();

    const cur_st_opt = fsopen.statAnyOptional(allocator, home_dir.fd, "current", .{
        .source = .walk,
        .max_bytes = 0,
    }) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        try recordCandidate(allocator, invalid_candidate, qp_home);
        return error.MissingTarget;
    };
    if (cur_st_opt == null) return null;

    const current_path = try std.fmt.allocPrint(allocator, "{s}/current", .{qp_home});
    defer allocator.free(current_path);
    return try resolveLinkSlot(allocator, io, env.home, home_dir.fd, qp_home, "current", current_path, .home_current, invalid_candidate);
}

pub fn quickpackHomeOptional(allocator: Allocator, env: HomeEnv) Allocator.Error!?[]u8 {
    if (env.quickpack_home) |h| {
        if (h.len > 0) return try allocator.dupe(u8, h);
    }
    const home = env.home orelse return null;
    if (home.len == 0) return null;
    return try std.fmt.allocPrint(allocator, "{s}/.quickpack", .{home});
}

pub fn quickpackHome(allocator: Allocator, env: HomeEnv) ![]u8 {
    return (try quickpackHomeOptional(allocator, env)) orelse return error.HomeNotSet;
}

pub fn toolchainsRoot(allocator: Allocator, env: HomeEnv) ![]u8 {
    const h = try quickpackHome(allocator, env);
    defer allocator.free(h);
    return toolchainsRootFromHome(allocator, h);
}

pub fn activeRuntimeDir(allocator: Allocator, env: HomeEnv) ![]u8 {
    const h = try quickpackHome(allocator, env);
    defer allocator.free(h);
    return std.fmt.allocPrint(allocator, "{s}/current", .{h});
}

fn mapToolError(err: tools.Error) anyerror {
    return switch (err) {
        tools.Error.OutOfMemory => error.OutOfMemory,
        else => error.RuntimeCommandFailed,
    };
}

fn copyBuiltRuntimeLibs(
    allocator: Allocator,
    io: std.Io,
    dest: []const u8,
    tool_env: tools.EnvLookup,
) !void {
    const lib_src_dir = try std.fmt.allocPrint(allocator, "{s}/zig-out/lib", .{dest});
    defer allocator.free(lib_src_dir);
    var dir = store.Dir.openPath(allocator, lib_src_dir) catch return error.RuntimeCommandFailed;
    defer dir.close();
    var it = dir.iterate() catch return error.RuntimeCommandFailed;
    defer it.deinit();

    var copied: usize = 0;
    while (it.next() catch return error.RuntimeCommandFailed) |ent| {
        if (ent.kind == .directory) continue;
        if (!std.mem.startsWith(u8, ent.name, "libquicksilver.")) continue;
        if (!manifest.isSafeName(ent.name)) return error.InvalidPath;
        const src_rel = try std.fmt.allocPrint(allocator, "zig-out/lib/{s}", .{ent.name});
        defer allocator.free(src_rel);
        const dst_rel = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ LIB_SUBDIR, ent.name });
        defer allocator.free(dst_rel);
        tools.runVoid(allocator, io, .copy_fs, .{
            .cwd = .{ .path = dest },
            .copy_mode = .force,
            .copy_src = src_rel,
            .copy_dst = dst_rel,
            .env_lookup = tool_env,
        }) catch |err| return mapToolError(err);
        copied += 1;
    }
    if (copied == 0) return error.RuntimeCommandFailed;
}

/// Grants a machine-local permit authorizing `qpk runtime install/update` to build `version`
/// from `repo_url` ONLY when it resolves to the exact 40-character commit `commit_sha` (R26).
pub fn approveVersion(
    allocator: Allocator,
    io: std.Io,
    home_env: HomeEnv,
    build_path: []const u8,
    version: []const u8,
    repo_url: []const u8,
    commit_sha: []const u8,
) !void {
    if (!manifest.isSafeName(version) or version[0] == '.' or !manifest.isSafeGitUrl(repo_url)) {
        return error.InvalidArgs;
    }
    if (!manifest.isFullCommitSha(commit_sha)) {
        std.debug.print("qpk runtime approve: --commit must be a 40-character hexadecimal SHA (got '{s}')\n", .{commit_sha});
        return error.InvalidCommitPin;
    }
    const token = try approval.runtimeDigest(build_path, repo_url, version, commit_sha);
    try approval.check(allocator, io, home_env, token, true);
    std.debug.print("qpk: approved runtime '{s}' from {s} at commit {s}\n", .{ version, repo_url, commit_sha });
}

const RuntimeAnchor = struct {
    dir: fsopen.Dir,
    canonical_path: ?[]u8,

    fn close(self: *RuntimeAnchor, allocator: Allocator) void {
        self.dir.close();
        if (self.canonical_path) |cp| allocator.free(cp);
    }
};

/// Opens `toolchainsRoot` once with `.typed` so symlinked ancestors (such as a
/// symlinked HOME) work, while every read below the returned fd uses no-follow policies.
fn openRuntimeAnchor(allocator: Allocator, io: std.Io, root: []const u8) !RuntimeAnchor {
    _ = io;
    var dir = try fsopen.openDir(allocator, fsopen.CWD, root, .{
        .source = .typed,
        .max_bytes = 0,
    });
    errdefer dir.close();
    const canonical = fsopen.canonicalPath(allocator, root) catch null;
    return .{
        .dir = dir,
        .canonical_path = canonical,
    };
}

fn runtimeJournalConfig(
    anchor: *const RuntimeAnchor,
    root_path: []const u8,
    history_rel: []const u8,
    version: []const u8,
    open_checkpoint: ?[]const u8,
) activation.JournalConfig {
    return .{
        .anchor_fd = anchor.dir.fd,
        .anchor_path = root_path,
        .anchor_realpath = anchor.canonical_path,
        .history_rel = history_rel,
        .live_rel = version,
        .marker_name = STATE_MARKER,
        .external_target = null,
        .manifest_target = null,
        .verify_fn = verifyRuntimePayload,
        .open_checkpoint = open_checkpoint,
    };
}

pub fn formatRuntimeRecord(
    a: Allocator,
    version: []const u8,
    commit_sha: []const u8,
    bin_sha: [64]u8,
    lib_sha: [64]u8,
) ![]u8 {
    return std.fmt.allocPrint(a, "v1\nversion={s}\ncommit={s}\nlib_dir={s}\nbin_sha256={s}\nlib_sha256={s}\n", .{
        version,
        commit_sha,
        LIB_SUBDIR,
        &bin_sha,
        &lib_sha,
    });
}

fn verifyRuntimePayload(a: Allocator, _: std.Io, live_dir: []const u8, payload: []const u8) anyerror!void {
    var it = std.mem.splitScalar(u8, payload, '\n');
    const ver = it.next() orelse return error.InvalidSnapshot;
    if (!std.mem.eql(u8, ver, "v1")) return error.InvalidSnapshot;
    var bin_sha: ?[]const u8 = null;
    var lib_sha: ?[]const u8 = null;
    var lib_dir_seen: ?[]const u8 = null;
    while (it.next()) |line| {
        if (line.len == 0) continue;
        if (std.mem.startsWith(u8, line, "bin_sha256=")) {
            bin_sha = line["bin_sha256=".len..];
        } else if (std.mem.startsWith(u8, line, "lib_sha256=")) {
            lib_sha = line["lib_sha256=".len..];
        } else if (std.mem.startsWith(u8, line, "lib_dir=")) {
            const val = line["lib_dir=".len..];
            if (lib_dir_seen != null or !manifest.isSafeName(val) or !std.mem.eql(u8, val, LIB_SUBDIR)) return error.InvalidSnapshot;
            lib_dir_seen = val;
        }
    }
    const lib_dir = lib_dir_seen orelse LIB_SUBDIR;
    const exp_bin = bin_sha orelse return error.InvalidSnapshot;
    const exp_lib = lib_sha orelse return error.InvalidSnapshot;
    const bin_path = try std.fmt.allocPrint(a, "{s}/{s}/qpk", .{ live_dir, BIN_SUBDIR });
    defer a.free(bin_path);
    const lib_path = try std.fmt.allocPrint(a, "{s}/{s}", .{ live_dir, lib_dir });
    defer a.free(lib_path);
    const got_bin = try fetcher.sha256File(a, bin_path);
    if (!std.mem.eql(u8, &got_bin, exp_bin)) return error.HashMismatch;
    const got_lib = try fetcher.sha256Path(a, lib_path);
    if (!std.mem.eql(u8, &got_lib, exp_lib)) return error.HashMismatch;
}

fn hookRuntimeExchanged() anyerror!void {
    try fetcher.checkpoint("crash:runtime-exchanged");
}

fn hookRuntimeRollbackExchanged() anyerror!void {
    try fetcher.checkpoint("crash:runtime-rollback-exchanged");
}

/// Installs & builds a Quicksilver version (`tag`, `branch`, or commit SHA) from `repo_url`
/// into `~/.quickpack/toolchains/quicksilver/<version>/` (`lib/` + `bin/qpk` + `include/`).
///
/// Build approval is strictly commit-bound (R26): `git rev-parse HEAD` of the checked-out tree
/// must match `expected_commit` (when provided), `version` (when `version` is a 40-hex commit SHA),
/// or a machine-local permit granted by `qpk runtime approve <version> --commit <sha>`.
pub fn installVersion(
    allocator: Allocator,
    io: std.Io,
    home_env: HomeEnv,
    build_path: []const u8,
    version: []const u8,
    repo_url: []const u8,
    expected_commit: ?[]const u8,
    tool_env: tools.EnvLookup,
) ![]u8 {
    if (!manifest.isSafeName(version) or version[0] == '.' or !manifest.isSafeGitUrl(repo_url)) return error.InvalidArgs;
    if (expected_commit) |exp| {
        if (!manifest.isFullCommitSha(exp)) {
            std.debug.print("qpk runtime: --commit must be a 40-character hexadecimal SHA (got '{s}')\n", .{exp});
            return error.InvalidCommitPin;
        }
    }
    const qp_home = try quickpackHome(allocator, home_env);
    defer allocator.free(qp_home);
    const root = try toolchainsRootFromHome(allocator, qp_home);
    defer allocator.free(root);
    const installed = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ root, version }, 0);
    defer allocator.free(installed);
    const result = try allocator.dupe(u8, installed);
    errdefer allocator.free(result);
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, root);
    const history_rel = try runtimeHistoryRel(allocator, version);
    defer allocator.free(history_rel);
    const versions = try runtimeHistoryDir(allocator, root, version);
    defer allocator.free(versions);
    try cwd.createDirPath(io, versions);
    var anchor = try openRuntimeAnchor(allocator, io, root);
    defer anchor.close(allocator);
    var gen = try activation.Generation.openWrite(
        allocator,
        io,
        runtimeJournalConfig(&anchor, root, history_rel, version, "crash:runtime-locked"),
    );
    defer gen.deinit();
    const dest = try activation.temporary(allocator, versions);
    defer allocator.free(dest);
    var retain = false;
    defer if (!retain) cwd.deleteTree(io, dest) catch {};

    std.debug.print("qpk: installing Quicksilver runtime '{s}' from {s}...\n", .{ version, repo_url });
    tools.runVoid(allocator, io, .git_untrusted_fetch, .{
        .git_args = &.{ "clone", "--depth", "1", "--", repo_url, dest },
        .ceiling_dir = versions,
        .env_lookup = tool_env,
    }) catch |err| return mapToolError(err);
    if (!std.mem.eql(u8, version, "latest")) {
        if (tools.runVoid(allocator, io, .git_untrusted_fetch, .{
            .git_dir = dest,
            .git_args = &.{ "fetch", "--depth", "1", "origin", "--", version },
            .ceiling_dir = versions,
            .env_lookup = tool_env,
        })) {
            tools.runVoid(allocator, io, .git_untrusted_fetch, .{
                .git_dir = dest,
                .git_args = &.{ "checkout", "--detach", "FETCH_HEAD" },
                .ceiling_dir = versions,
                .env_lookup = tool_env,
            }) catch |err| return mapToolError(err);
        } else |_| {
            tools.runVoid(allocator, io, .git_untrusted_fetch, .{
                .git_dir = dest,
                .git_args = &.{ "fetch", "--unshallow", "origin" },
                .ceiling_dir = versions,
                .env_lookup = tool_env,
            }) catch |err| return mapToolError(err);
            tools.runVoid(allocator, io, .git_untrusted_fetch, .{
                .git_dir = dest,
                .git_args = &.{ "checkout", "--detach", version },
                .ceiling_dir = versions,
                .env_lookup = tool_env,
            }) catch |err| return mapToolError(err);
        }
    }

    var head_res = tools.run(allocator, io, .git_untrusted_meta, .{
        .git_dir = dest,
        .git_args = &.{ "rev-parse", "HEAD" },
        .ceiling_dir = versions,
        .env_lookup = tool_env,
    }) catch |err| return mapToolError(err);
    defer head_res.deinit(allocator);
    const actual_commit = std.mem.trim(u8, head_res.stdout, " \t\r\n");
    if (!manifest.isFullCommitSha(actual_commit)) return error.RuntimeCommandFailed;

    // R26: enforce commit-bound approval BEFORE scanning, building, or activating.
    if (expected_commit) |exp| {
        if (!std.ascii.eqlIgnoreCase(actual_commit, exp)) {
            std.debug.print("qpk: runtime '{s}' resolved to commit {s}, but approval is bound to {s} (refusing to build)\n", .{ version, actual_commit, exp });
            return error.CommitMismatch;
        }
    } else if (manifest.isFullCommitSha(version)) {
        if (!std.ascii.eqlIgnoreCase(actual_commit, version)) {
            std.debug.print("qpk: runtime commit '{s}' resolved to {s} (refusing to build)\n", .{ version, actual_commit });
            return error.CommitMismatch;
        }
    } else {
        const token = try approval.runtimeDigest(build_path, repo_url, version, actual_commit);
        approval.check(allocator, io, home_env, token, false) catch {
            std.debug.print("qpk: runtime '{s}' resolved to unapproved commit {s}; pass `--commit {s}` or run `qpk runtime approve {s} --commit {s}` after review\n", .{ version, actual_commit, actual_commit, version, actual_commit });
            return error.BuildApprovalRequired;
        };
    }

    try fetcher.checkpoint("crash:runtime-fetched");
    // Trust for `qpk runtime install` is established above by the 40-char commit pin plus
    // `approval.runtimeDigest` (R26). Do not run the paranoid text scanner on Quicksilver's
    // own repository: the scanner is a heuristic for third-party packages, and its own rule
    // definitions and test fixtures always match its needles. Git hardening and the scrubbed
    // `.build` environment remain enforced.

    // Build `libquicksilver` (`-Dexport-mlx-abi=true`) and `qpk` through `tools.zig` with the
    // scrubbed `.build` environment: scratch HOME/TMPDIR and qpk-owned `ZIG_GLOBAL_CACHE_DIR`.
    const build_home = try activation.temporary(allocator, versions);
    defer {
        cwd.deleteTree(io, build_home) catch {};
        allocator.free(build_home);
    }
    const zig_cache_dir = try std.fmt.allocPrint(allocator, "{s}/zig-cache", .{qp_home});
    defer allocator.free(zig_cache_dir);
    try cwd.createDirPath(io, zig_cache_dir);

    const dest_cwd: tools.Cwd = .{ .path = dest };
    tools.runVoid(allocator, io, .zig_build_runtime, .{
        .cwd = dest_cwd,
        .zig_args = &.{ "build", "lib", "-Doptimize=ReleaseFast", "-Dexport-mlx-abi=true" },
        .build_home = build_home,
        .zig_global_cache_dir = zig_cache_dir,
        .ceiling_dir = versions,
        .env_lookup = tool_env,
    }) catch |err| return mapToolError(err);
    tools.runVoid(allocator, io, .zig_build_runtime, .{
        .cwd = dest_cwd,
        .zig_args = &.{ "build", "qpk", "-Doptimize=ReleaseFast" },
        .build_home = build_home,
        .zig_global_cache_dir = zig_cache_dir,
        .ceiling_dir = versions,
        .env_lookup = tool_env,
    }) catch |err| return mapToolError(err);

    const bin_dir = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dest, BIN_SUBDIR });
    defer allocator.free(bin_dir);
    const lib_dir = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dest, LIB_SUBDIR });
    defer allocator.free(lib_dir);
    try cwd.createDirPath(io, bin_dir);
    try cwd.createDirPath(io, lib_dir);

    tools.runVoid(allocator, io, .copy_fs, .{
        .cwd = dest_cwd,
        .copy_mode = .force,
        .copy_src = "zig-out/bin/qpk",
        .copy_dst = BIN_SUBDIR ++ "/qpk",
        .env_lookup = tool_env,
    }) catch |err| return mapToolError(err);
    try copyBuiltRuntimeLibs(allocator, io, dest, tool_env);
    try fetcher.checkpoint("crash:runtime-built");
    const bin_path = try std.fmt.allocPrint(allocator, "{s}/{s}/qpk", .{ dest, BIN_SUBDIR });
    defer allocator.free(bin_path);
    const lib_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dest, LIB_SUBDIR });
    defer allocator.free(lib_path);
    const bin_sha = try fetcher.sha256File(allocator, bin_path);
    const lib_sha = try fetcher.sha256Path(allocator, lib_path);
    const state_record = try formatRuntimeRecord(allocator, version, actual_commit, bin_sha, lib_sha);
    defer allocator.free(state_record);
    const state_marker = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dest, STATE_MARKER });
    defer allocator.free(state_marker);
    try activation.writeFileDurable(allocator, io, state_marker, state_record);

    const had_installed = (try fsopen.statOptional(allocator, anchor.dir.fd, version, .{
        .source = .project,
        .max_bytes = 0,
    }, .directory)) != null;
    if (had_installed) {
        const digest = try fetcher.sha256Path(allocator, installed);
        const record = try std.fmt.allocPrint(allocator, "{s}\n{s}", .{ std.fs.path.basename(dest), digest });
        defer allocator.free(record);
        const marker = try std.fmt.allocPrint(allocator, "{s}/.qpk-previous", .{dest});
        defer allocator.free(marker);
        cwd.deleteFile(io, marker) catch |err| switch (err) {
            error.FileNotFound => {},
            else => return err,
        };
        try fetcher.checkpoint("enospc:runtime-marker");
        try activation.writeFileDurable(allocator, io, marker, record);
        try fetcher.checkpoint("crash:runtime-prepared");
    } else {
        try fetcher.checkpoint("enospc:runtime-cold-move");
    }
    const pub_res = gen.publishWithHooks(
        dest,
        .{ .keep = state_record },
        .{ .on_crash_exchanged = if (had_installed) hookRuntimeExchanged else null },
    );
    retain = pub_res.outcome != .not_started;
    if (pub_res.err) |err| return err;
    try fetcher.checkpoint("crash:runtime-activated");
    std.debug.print("qpk: installed Quicksilver '{s}' at {s}\n", .{ version, installed });
    return result;
}

pub const UsePreflight = struct {
    has_project_store: bool,
};

/// Order rule step 1: preflight both destinations before any change (and before
/// building in `qpk runtime install`):
/// - `Store.open` accepts `.quickpack` (if present);
/// - `.quickpack/runtime` (if `.quickpack` exists) is a symlink or missing;
/// - `<home>/current` (if `<home>` exists) is a symlink or missing.
pub fn preflightUseDestinations(allocator: Allocator, home_env: HomeEnv) !UsePreflight {
    var has_project_store = false;
    var opened_st = try store.Store.open(allocator, ".", .live);
    defer opened_st.deinit(allocator);
    switch (opened_st) {
        .ok => |s| {
            has_project_store = true;
            activation.checkSymlinkSlot(allocator, s.fd, "runtime") catch |err| {
                std.debug.print("qpk runtime use: cannot update '{s}/runtime': nothing switched ({s})\n", .{
                    manifest.STORE_DIR,
                    @errorName(err),
                });
                return err;
            };
        },
        .missing => {},
        .wrong_type => |issue| {
            std.debug.print("qpk runtime use: store path {s} ({s}): nothing switched\n", .{ issue.reason, issue.path });
            return error.PathEscape;
        },
        .unreadable => |issue| {
            std.debug.print("qpk runtime use: store path {s} ({s}): nothing switched\n", .{ issue.reason, issue.path });
            return error.IoFailed;
        },
    }

    const home = try quickpackHome(allocator, home_env);
    defer allocator.free(home);
    const home_st = fsopen.statOptional(allocator, fsopen.CWD, home, .{ .source = .typed, .max_bytes = 0 }, .directory) catch |err| {
        std.debug.print("qpk runtime use: cannot inspect '{s}': nothing switched ({s})\n", .{
            home,
            @errorName(err),
        });
        return err;
    };
    if (home_st != null) {
        var home_dir = fsopen.openDir(allocator, fsopen.CWD, home, .{ .source = .typed, .max_bytes = 0 }) catch |err| {
            std.debug.print("qpk runtime use: cannot inspect '{s}': nothing switched ({s})\n", .{
                home,
                @errorName(err),
            });
            return err;
        };
        defer home_dir.close();
        activation.checkSymlinkSlot(allocator, home_dir.fd, "current") catch |err| {
            std.debug.print("qpk runtime use: cannot update '{s}/current': nothing switched ({s})\n", .{
                home,
                @errorName(err),
            });
            return err;
        };
    }

    return .{ .has_project_store = has_project_store };
}

/// Switches `.quickpack/runtime` (if inside a project) and then `~/.quickpack/current`
/// to `version`, using the caller's already-opened `proj_gen` (order rule).
pub fn useVersion(
    allocator: Allocator,
    io: std.Io,
    home_env: HomeEnv,
    version: []const u8,
    proj_gen: *activation.Generation,
) !void {
    if (!manifest.isSafeName(version) or version[0] == '.') return error.InvalidArgs;
    const root = try toolchainsRoot(allocator, home_env);
    defer allocator.free(root);
    const history_rel = try runtimeHistoryRel(allocator, version);
    defer allocator.free(history_rel);
    const target = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ root, version });
    defer allocator.free(target);

    var anchor = openRuntimeAnchor(allocator, io, root) catch |err| switch (err) {
        fsopen.Error.NotFound => return error.VersionNotInstalled,
        else => return err,
    };
    defer anchor.close(allocator);

    var rt_gen = try activation.Generation.openWrite(
        allocator,
        io,
        runtimeJournalConfig(&anchor, root, history_rel, version, null),
    );
    defer rt_gen.deinit();

    const ver_stat = try fsopen.statOptional(allocator, anchor.dir.fd, version, .{
        .source = .walk,
        .max_bytes = 0,
    }, .directory);
    if (ver_stat == null) return error.VersionNotInstalled;
    verifySlotDir(allocator, io, target) catch |err| {
        if (InvalidReason.fromError(err)) |reason| {
            std.debug.print("qpk runtime use: version '{s}' is invalid ({s})\n", .{ version, reason.describe() });
            return error.InvalidRuntime;
        }
        return err;
    };

    // Order rule step 1: preflight both destinations before any change.
    const preflight = try preflightUseDestinations(allocator, home_env);

    // Order rule step 2: pin `.quickpack/runtime` FIRST (if `.quickpack` exists).
    var pinned = false;
    if (preflight.has_project_store) {
        const pin_res = proj_gen.setPin(target);
        if (pin_res.err) |err| {
            if (pin_res.outcome == .committed) {
                std.debug.print(
                    "qpk runtime use: project pinned to {s} (not durable: {s}); ~/.quickpack/current not switched; run: qpk runtime use {s}\n",
                    .{ version, @errorName(err), version },
                );
            } else {
                std.debug.print(
                    "qpk runtime use: cannot update '{s}/runtime': nothing switched ({s})\n",
                    .{ manifest.STORE_DIR, @errorName(err) },
                );
            }
            return err;
        }
        pinned = true;
    }

    // Order rule step 3: switch `~/.quickpack/current` ONLY after the pin is durable.
    const home = try quickpackHome(allocator, home_env);
    defer allocator.free(home);
    const cur_res = activation.setCurrent(allocator, home, target);
    if (cur_res.err) |err| {
        if (pinned) {
            if (cur_res.outcome == .committed) {
                std.debug.print(
                    "qpk runtime use: project pinned to {s}; ~/.quickpack/current switched (not durable: {s}); run: qpk runtime use {s}\n",
                    .{ version, @errorName(err), version },
                );
            } else {
                std.debug.print(
                    "qpk runtime use: project pinned to {s}; ~/.quickpack/current not switched ({s}); run: qpk runtime use {s}\n",
                    .{ version, @errorName(err), version },
                );
            }
        } else {
            if (cur_res.outcome == .committed) {
                std.debug.print(
                    "qpk runtime use: ~/.quickpack/current switched to {s} (not durable: {s}); run: qpk runtime use {s}\n",
                    .{ version, @errorName(err), version },
                );
            } else {
                std.debug.print(
                    "qpk runtime use: nothing switched ({s})\n",
                    .{@errorName(err)},
                );
            }
        }
        return err;
    }

    std.debug.print("qpk: active Quicksilver runtime -> {s} ({s})\n", .{ version, target });
}

/// Lists installed Quicksilver runtime versions under `~/.quickpack/toolchains/quicksilver/`.
pub fn listVersions(allocator: Allocator, home_env: HomeEnv) !void {
    const root = try toolchainsRoot(allocator, home_env);
    defer allocator.free(root);
    var dir = fsopen.openDir(allocator, fsopen.CWD, root, .{ .source = .typed, .max_bytes = 0 }) catch {
        std.debug.print("qpk: no Quicksilver runtimes installed yet (run `qpk runtime install main`)\n", .{});
        return;
    };
    defer dir.close();

    std.debug.print("Installed Quicksilver runtimes ({s}):\n", .{root});
    var found: usize = 0;
    var it = fsopen.iterate(allocator, dir.fd) catch return;
    defer it.deinit();
    while (it.next() catch null) |ent| {
        if (ent.name[0] == '.') continue;
        std.debug.print("  - {s}\n", .{ent.name});
        found += 1;
    }
    if (found == 0) {
        std.debug.print("  (none)\n", .{});
    }
}

/// Revert a same-version update without fetching, building or changing selection.
pub fn rollbackVersion(allocator: Allocator, io: std.Io, home_env: HomeEnv, version: []const u8) !void {
    if (!manifest.isSafeName(version) or version[0] == '.') return error.InvalidArgs;
    var scratch = std.heap.ArenaAllocator.init(allocator);
    defer scratch.deinit();
    const a = scratch.allocator();
    const cwd = std.Io.Dir.cwd();
    const root = try toolchainsRoot(a, home_env);
    try cwd.createDirPath(io, root);
    const history_rel = try runtimeHistoryRel(a, version);
    const versions = try runtimeHistoryDir(a, root, version);
    var anchor = try openRuntimeAnchor(a, io, root);
    defer anchor.close(a);
    var gen = try activation.Generation.openWrite(
        a,
        io,
        runtimeJournalConfig(&anchor, root, history_rel, version, "crash:runtime-locked"),
    );
    defer gen.deinit();
    var inst_dir = try fsopen.openDir(a, anchor.dir.fd, version, .{ .source = .project, .max_bytes = 0 });
    defer inst_dir.close();
    const record = try fsopen.readAlloc(a, inst_dir.fd, ".qpk-previous", .{
        .source = .walk,
        .max_bytes = 256,
    });
    const split = std.mem.indexOfScalar(u8, record, '\n') orelse return error.InvalidSnapshot;
    const id = record[0..split];
    if (!manifest.isSafeName(id) or !std.mem.startsWith(u8, id, "qpk-")) return error.InvalidSnapshot;
    const previous_rel = try std.fmt.allocPrint(a, "{s}/{s}", .{ history_rel, id });
    const previous = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ versions, id }, 0);
    const digest = try fetcher.sha256Path(allocator, previous);
    if (!std.mem.eql(u8, &digest, record[split + 1 ..])) return error.HashMismatch;
    var prev_dir = try fsopen.openDir(a, anchor.dir.fd, previous_rel, .{ .source = .field, .max_bytes = 0 });
    defer prev_dir.close();
    const prev_state = try fsopen.readOptional(a, prev_dir.fd, STATE_MARKER, .{
        .source = .walk,
        .max_bytes = 4096,
    });
    try fetcher.checkpoint("crash:runtime-rollback-ready");
    const pub_res = gen.publishWithHooks(
        previous,
        .{ .keep = prev_state },
        .{ .on_crash_exchanged = if (prev_state != null) hookRuntimeRollbackExchanged else null },
    );
    if (pub_res.err) |err| return err;
    try fetcher.checkpoint("crash:runtime-rolled-back");
}

test "runtime: state record emits LIB_SUBDIR from single layout owner (#502)" {
    const alloc = std.testing.allocator;
    const sha: [64]u8 = @splat('a');
    const rec = try formatRuntimeRecord(alloc, "0.1.0", "1111111111111111111111111111111111111111", sha, sha);
    defer alloc.free(rec);
    try std.testing.expectEqualStrings("lib", LIB_SUBDIR);
    try std.testing.expectEqualStrings("bin", BIN_SUBDIR);
    try std.testing.expect(std.mem.indexOf(u8, rec, "\nlib_dir=" ++ LIB_SUBDIR ++ "\n") != null);

    // Control byte, leading dash, and '..' in lib_dir= must be refused by manifest.isSafeName.
    const dummy_sha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    for ([_][]const u8{
        "v1\nlib_dir=li\x01b\nbin_sha256=" ++ dummy_sha ++ "\nlib_sha256=" ++ dummy_sha ++ "\n",
        "v1\nlib_dir=a\x0bb\nbin_sha256=" ++ dummy_sha ++ "\nlib_sha256=" ++ dummy_sha ++ "\n",
        "v1\nlib_dir=lib\r\nbin_sha256=" ++ dummy_sha ++ "\nlib_sha256=" ++ dummy_sha ++ "\n",
        "v1\nlib_dir=-lib\nbin_sha256=" ++ dummy_sha ++ "\nlib_sha256=" ++ dummy_sha ++ "\n",
        "v1\nlib_dir=a..b\nbin_sha256=" ++ dummy_sha ++ "\nlib_sha256=" ++ dummy_sha ++ "\n",
    }) |bad_payload| {
        try std.testing.expectError(
            error.InvalidSnapshot,
            verifyRuntimePayload(alloc, std.testing.io, "/nonexistent", bad_payload),
        );
    }
}

test "error-path: preflightUseDestinations" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(tmp_abs);

    // Direct error-path check: directory at `<home>/current` is refused.
    const bad_home = try std.fmt.allocPrint(gpa, "{s}/bad-home", .{tmp_abs});
    defer gpa.free(bad_home);
    try tmp.dir.createDirPath(io, "bad-home/current");
    try std.testing.expectError(
        error.DestinationNotSymlink,
        preflightUseDestinations(gpa, .{ .quickpack_home = bad_home }),
    );

    // EP-1 OOM sweep on preflightUseDestinations with a valid home directory.
    const ok_home = try std.fmt.allocPrint(gpa, "{s}/ok-home", .{tmp_abs});
    defer gpa.free(ok_home);
    try tmp.dir.createDirPath(io, "ok-home");
    const runs = try qsgate.run(struct {
        fn runPreflight(a: Allocator, h: []const u8) !void {
            _ = try preflightUseDestinations(a, .{ .quickpack_home = h });
        }
    }.runPreflight, .{ok_home});
    try std.testing.expect(runs >= 2);
}
