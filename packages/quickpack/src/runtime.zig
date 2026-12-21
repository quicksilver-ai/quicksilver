//! Self-managed Quicksilver runtime toolchain (`qpk runtime install|use|update|list|which`).
//!
//! Manages Quicksilver versions in `~/.quickpack/toolchains/quicksilver/<version>/` with a
//! `~/.quickpack/current` symlink (just like `volta` / `nvm` + `npm` + `node`) and links
//! `.quickpack/runtime` for per-project `toolchain: quicksilver:` pinning.

const std = @import("std");
const builtin = @import("builtin");
const fsopen = @import("fsopen");
const activation = @import("activation.zig");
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

pub const InvalidRuntime = struct {
    candidate: []u8,
    reason: InvalidReason,

    pub fn deinit(self: *InvalidRuntime, allocator: Allocator) void {
        allocator.free(self.candidate);
    }
};

pub const ResolveResult = union(enum) {
    selected: SelectedRuntime,
    none,
    invalid: InvalidRuntime,

    pub fn deinit(self: *ResolveResult, allocator: Allocator) void {
        switch (self.*) {
            .selected => |*s| s.deinit(allocator),
            .invalid => |*i| i.deinit(allocator),
            .none => {},
        }
    }
};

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

fn verifySlotDir(allocator: Allocator, slot_dir: []const u8) ?InvalidReason {
    var dir = store.Dir.openPath(allocator, slot_dir) catch return .missing_target;
    defer dir.close();

    const payload = fsopen.readAlloc(allocator, dir.fd, STATE_MARKER, .{
        .source = .project,
        .max_bytes = 4096,
    }) catch |err| switch (err) {
        fsopen.Error.NotFound => return .missing_marker,
        else => return .invalid_marker,
    };
    defer allocator.free(payload);

    var alloc = allocator;
    verifyRuntimePayload(@ptrCast(&alloc), slot_dir, payload) catch |err| switch (err) {
        error.InvalidSnapshot => return .invalid_marker,
        error.HashMismatch => return .hash_mismatch,
        error.FileNotFound, fsopen.Error.NotFound => return .missing_library,
        else => return .invalid_marker,
    };

    var lib_dir = fsopen.openDirBeneath(allocator, dir.fd, LIB_SUBDIR) catch return .missing_library;
    defer lib_dir.close();
    const lib_st = fsopen.statNoFollow(allocator, lib_dir.fd, libFilename()) catch return .missing_library;
    if (lib_st.kind != .file) return .missing_library;
    return null;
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
) !ResolveResult {
    const link_st = fsopen.statNoFollow(allocator, parent_fd, link_name) catch {
        return .{ .invalid = .{ .candidate = try allocator.dupe(u8, full_link_path), .reason = .missing_target } };
    };
    if (link_st.kind != .symlink) {
        return .{ .invalid = .{ .candidate = try allocator.dupe(u8, full_link_path), .reason = .not_a_symlink } };
    }

    const raw_target = fsopen.readLinkAt(allocator, parent_fd, link_name) catch {
        return .{ .invalid = .{ .candidate = try allocator.dupe(u8, full_link_path), .reason = .missing_target } };
    };
    defer allocator.free(raw_target);

    const target_path = if (raw_target.len > 0 and raw_target[0] == '/')
        try allocator.dupe(u8, raw_target)
    else blk: {
        const canon_parent = fsopen.canonicalPath(allocator, parent_path) catch {
            return .{ .invalid = .{ .candidate = try allocator.dupe(u8, full_link_path), .reason = .missing_target } };
        };
        defer allocator.free(canon_parent);
        break :blk try std.fs.path.resolve(allocator, &.{ canon_parent, raw_target });
    };
    defer allocator.free(target_path);

    // Strictly one hop (D8): the target itself must be a real directory, never another symlink.
    const target_st = fsopen.statNoFollow(allocator, fsopen.CWD, target_path) catch |err| switch (err) {
        fsopen.Error.NotFound, fsopen.Error.NotDir => {
            return .{ .invalid = .{ .candidate = try allocator.dupe(u8, full_link_path), .reason = .missing_target } };
        },
        else => {
            return .{ .invalid = .{ .candidate = try allocator.dupe(u8, full_link_path), .reason = .missing_target } };
        },
    };
    if (target_st.kind == .symlink) {
        return .{ .invalid = .{ .candidate = try allocator.dupe(u8, full_link_path), .reason = .chained_symlink } };
    }
    if (target_st.kind != .directory) {
        return .{ .invalid = .{ .candidate = try allocator.dupe(u8, full_link_path), .reason = .not_a_directory } };
    }

    // D8 + D7(b) deny-by-default: target must sit at `<canon_home>/toolchains/quicksilver/<safe_ver>`
    // with no intermediate symlink under `<canon_home>`, so the pending-recovery check can never be skipped.
    const qp_home = quickpackHome(allocator, home_env) catch {
        return .{ .invalid = .{ .candidate = try allocator.dupe(u8, full_link_path), .reason = .target_outside_home } };
    };
    defer allocator.free(qp_home);
    const canon_home = fsopen.canonicalPath(allocator, qp_home) catch {
        return .{ .invalid = .{ .candidate = try allocator.dupe(u8, full_link_path), .reason = .target_outside_home } };
    };
    defer allocator.free(canon_home);
    const expected_tc_root = try toolchainsRootFromHome(allocator, canon_home);
    defer allocator.free(expected_tc_root);
    const canon_tc_root = fsopen.canonicalPath(allocator, expected_tc_root) catch {
        return .{ .invalid = .{ .candidate = try allocator.dupe(u8, full_link_path), .reason = .target_outside_home } };
    };
    defer allocator.free(canon_tc_root);
    if (!std.mem.eql(u8, canon_tc_root, expected_tc_root)) {
        return .{ .invalid = .{ .candidate = try allocator.dupe(u8, full_link_path), .reason = .target_outside_home } };
    }
    const canon_target = fsopen.canonicalPath(allocator, target_path) catch {
        return .{ .invalid = .{ .candidate = try allocator.dupe(u8, full_link_path), .reason = .missing_target } };
    };
    defer allocator.free(canon_target);

    if (!isStrictlyUnder(canon_target, canon_tc_root)) {
        return .{ .invalid = .{ .candidate = try allocator.dupe(u8, full_link_path), .reason = .target_outside_home } };
    }
    const ver_part = canon_target[canon_tc_root.len + 1 ..];
    if (ver_part.len == 0 or ver_part[0] == '.' or std.mem.indexOfScalar(u8, ver_part, '/') != null or !manifest.isSafeName(ver_part)) {
        return .{ .invalid = .{ .candidate = try allocator.dupe(u8, full_link_path), .reason = .target_outside_home } };
    }

    // D7(b): unconditionally check pending recovery without ever executing recovery.
    _ = io;
    var tc_dir = store.Dir.openPath(allocator, canon_tc_root) catch {
        return .{ .invalid = .{ .candidate = try allocator.dupe(u8, full_link_path), .reason = .target_outside_home } };
    };
    defer tc_dir.close();
    const history_rel = try runtimeHistoryRel(allocator, ver_part);
    defer allocator.free(history_rel);
    if (activation.hasPendingRecovery(allocator, tc_dir.fd, history_rel)) {
        return .{ .invalid = .{ .candidate = try allocator.dupe(u8, full_link_path), .reason = .recovery_pending } };
    }

    if (verifySlotDir(allocator, canon_target)) |reason| {
        return .{ .invalid = .{ .candidate = try allocator.dupe(u8, full_link_path), .reason = reason } };
    }

    const lib_path = try std.fmt.allocPrint(allocator, "{s}/{s}/{s}", .{ canon_target, LIB_SUBDIR, libFilename() });
    errdefer allocator.free(lib_path);
    const bin_dir = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ canon_target, BIN_SUBDIR });
    return .{ .selected = .{
        .lib_path = lib_path,
        .bin_dir = bin_dir,
        .source = source,
    } };
}

/// Single decider for which `libquicksilver` a process loads (`QUICKSILVER_LIB` >
/// `<cwd>/.quickpack/runtime` > `<home>/current`). Never runs recovery and never falls through
/// past an invalid selected runtime.
pub fn resolve(allocator: Allocator, io: std.Io, env: ResolveEnv) !ResolveResult {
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
                return .{ .invalid = .{
                    .candidate = try allocator.dupe(u8, explicit),
                    .reason = .missing_library,
                } };
            };
            var canon_owned = true;
            defer if (canon_owned) allocator.free(canon);
            const st = fsopen.statNoFollow(allocator, fsopen.CWD, canon) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                return .{ .invalid = .{
                    .candidate = try allocator.dupe(u8, explicit),
                    .reason = .missing_library,
                } };
            };
            if (st.kind != .file) {
                return .{ .invalid = .{
                    .candidate = try allocator.dupe(u8, explicit),
                    .reason = .missing_library,
                } };
            }
            canon_owned = false;
            return .{ .selected = .{
                .lib_path = canon,
                .bin_dir = null,
                .source = .quicksilver_lib,
            } };
        }
    }

    // 2. Project pin: `<cwd>/.quickpack/runtime` (current folder only, no parent walk).
    const store_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ env.cwd, manifest.STORE_DIR });
    defer allocator.free(store_path);
    const store_st_opt: ?fsopen.Stat = fsopen.statNoFollow(allocator, fsopen.CWD, store_path) catch |err| switch (err) {
        fsopen.Error.NotFound, fsopen.Error.NotDir => null,
        else => {
            return .{ .invalid = .{
                .candidate = try allocator.dupe(u8, store_path),
                .reason = .pin_symlink_escape,
            } };
        },
    };
    if (store_st_opt) |store_st| {
        if (store_st.kind == .symlink) {
            return .{ .invalid = .{
                .candidate = try allocator.dupe(u8, store_path),
                .reason = .pin_symlink_escape,
            } };
        }
        if (store_st.kind == .directory) {
            var store_dir = store.Dir.openPath(allocator, store_path) catch {
                return .{ .invalid = .{
                    .candidate = try allocator.dupe(u8, store_path),
                    .reason = .pin_symlink_escape,
                } };
            };
            defer store_dir.close();
            const pin_exists = if (fsopen.statNoFollow(allocator, store_dir.fd, "runtime")) |_| true else |err| switch (err) {
                fsopen.Error.NotFound, fsopen.Error.NotDir => false,
                else => true,
            };
            if (pin_exists) {
                const pin_path = try std.fmt.allocPrint(allocator, "{s}/runtime", .{store_path});
                defer allocator.free(pin_path);
                return resolveLinkSlot(allocator, io, env.home, store_dir.fd, store_path, "runtime", pin_path, .project_pin);
            }
        }
    }

    // 3. Global active runtime: `<home>/current` (empty QUICKPACK_HOME falls back to HOME;
    //    unset or empty HOME yields `.none`). Only a missing home directory (`NotInstalled`)
    //    maps to `.none`; unreadable or non-directory home paths fail closed as `.invalid`.
    const qp_home = quickpackHome(allocator, env.home) catch return .none;
    defer allocator.free(qp_home);
    var home_dir = store.Dir.openPath(allocator, qp_home) catch |err| switch (err) {
        error.NotInstalled => return .none,
        else => {
            return .{ .invalid = .{
                .candidate = try allocator.dupe(u8, qp_home),
                .reason = .missing_target,
            } };
        },
    };
    defer home_dir.close();

    const cur_exists = if (fsopen.statNoFollow(allocator, home_dir.fd, "current")) |_| true else |err| switch (err) {
        fsopen.Error.NotFound, fsopen.Error.NotDir => false,
        else => true,
    };
    if (!cur_exists) return .none;

    const current_path = try std.fmt.allocPrint(allocator, "{s}/current", .{qp_home});
    defer allocator.free(current_path);
    return resolveLinkSlot(allocator, io, env.home, home_dir.fd, qp_home, "current", current_path, .home_current);
}

pub fn quickpackHome(allocator: Allocator, env: HomeEnv) ![]u8 {
    if (env.quickpack_home) |h| {
        if (h.len > 0) return allocator.dupe(u8, h);
    }
    const home = env.home orelse return error.HomeNotSet;
    if (home.len == 0) return error.HomeNotSet;
    return std.fmt.allocPrint(allocator, "{s}/.quickpack", .{home});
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
    var gen = try activation.Generation.open(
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

/// Switches `~/.quickpack/current` (and `.quickpack/runtime` if inside a project) to `version`.
pub fn useVersion(allocator: Allocator, io: std.Io, home_env: HomeEnv, version: []const u8) !void {
    if (!manifest.isSafeName(version) or version[0] == '.') return error.InvalidArgs;
    const root = try toolchainsRoot(allocator, home_env);
    defer allocator.free(root);
    const history_rel = try runtimeHistoryRel(allocator, version);
    defer allocator.free(history_rel);
    const target = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ root, version });
    defer allocator.free(target);
    const current_link = try activeRuntimeDir(allocator, home_env);
    defer allocator.free(current_link);

    var anchor = openRuntimeAnchor(allocator, io, root) catch |err| switch (err) {
        fsopen.Error.NotFound => return error.VersionNotInstalled,
        else => return err,
    };
    defer anchor.close(allocator);

    var rt_gen = try activation.Generation.open(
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
    if (verifySlotDir(allocator, target)) |reason| {
        std.debug.print("qpk runtime use: version '{s}' is invalid ({s})\n", .{ version, reason.describe() });
        return error.InvalidRuntime;
    }
    const home = try quickpackHome(allocator, home_env);
    defer allocator.free(home);
    try activation.link(allocator, io, home, target, current_link);

    // Also pin `.quickpack/runtime` if `.quickpack` exists in cwd (RT02: only NotFound skips pin).
    const store_stat = fsopen.statOptional(allocator, fsopen.CWD, manifest.STORE_DIR, .{
        .source = .project,
        .max_bytes = 0,
    }, .directory) catch |err| {
        std.debug.print("qpk runtime use: cannot inspect '{s}': {s}\n", .{ manifest.STORE_DIR, @errorName(err) });
        return err;
    };
    if (store_stat != null) {
        var proj_gen = try fetcher.openGeneration(allocator, io);
        defer proj_gen.deinit();
        try activation.link(allocator, io, manifest.STORE_DIR, target, manifest.STORE_DIR ++ "/runtime");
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
    var gen = try activation.Generation.open(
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
