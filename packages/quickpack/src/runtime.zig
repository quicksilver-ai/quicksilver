//! Self-managed Quicksilver runtime toolchain (`qpk runtime install|use|update|list|which`).
//!
//! Manages Quicksilver versions in `~/.quickpack/toolchains/quicksilver/<version>/` with a
//! `~/.quickpack/current` symlink (just like `volta` / `nvm` + `npm` + `node`) and links
//! `.quickpack/runtime` for per-project `toolchain: quicksilver:` pinning.

const std = @import("std");
const fsopen = @import("fsopen");
const activation = @import("activation.zig");
const approval = @import("approval.zig");
const declaration = @import("declaration.zig");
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

pub fn quickpackHomeWithLookup(allocator: Allocator, lookup: tools.EnvLookup) ![]u8 {
    if (lookup.get(declaration.QUICKPACK_HOME_VAR)) |h| {
        return allocator.dupe(u8, h);
    }
    const home = lookup.get("HOME") orelse return error.HomeNotSet;
    return std.fmt.allocPrint(allocator, "{s}/.quickpack", .{home});
}

pub fn quickpackHome(allocator: Allocator) ![]u8 {
    return quickpackHomeWithLookup(allocator, .{});
}

pub fn toolchainsRootWithLookup(allocator: Allocator, lookup: tools.EnvLookup) ![]u8 {
    const h = try quickpackHomeWithLookup(allocator, lookup);
    defer allocator.free(h);
    return std.fmt.allocPrint(allocator, "{s}/toolchains/quicksilver", .{h});
}

pub fn toolchainsRoot(allocator: Allocator) ![]u8 {
    return toolchainsRootWithLookup(allocator, .{});
}

pub fn activeRuntimeDir(allocator: Allocator) ![]u8 {
    const h = try quickpackHome(allocator);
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
    const token = try approval.runtimeDigest(repo_url, version, commit_sha);
    try approval.check(allocator, io, token, true);
    std.debug.print("qpk: approved runtime '{s}' from {s} at commit {s}\n", .{ version, repo_url, commit_sha });
}

fn runtimeJournalConfig(versions: []const u8, installed: []const u8) activation.JournalConfig {
    return .{
        .history_dir = versions,
        .live_dir = installed,
        .marker_name = STATE_MARKER,
        .external_target = null,
    };
}

pub fn formatRuntimeRecord(
    a: Allocator,
    version: []const u8,
    commit_sha: []const u8,
    epoch: u64,
    bin_sha: [64]u8,
    lib_sha: [64]u8,
) ![]u8 {
    return std.fmt.allocPrint(a, "v1\nversion={s}\ncommit={s}\nepoch={d}\nlib_dir={s}\nbin_sha256={s}\nlib_sha256={s}\n", .{
        version,
        commit_sha,
        epoch,
        LIB_SUBDIR,
        &bin_sha,
        &lib_sha,
    });
}

fn verifyRuntimePayload(ctx: *anyopaque, live_dir: []const u8, payload: []const u8) anyerror!void {
    const alloc_ptr: *const Allocator = @ptrCast(@alignCast(ctx));
    const a = alloc_ptr.*;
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
            if (lib_dir_seen != null or !manifest.isSafeName(val)) return error.InvalidSnapshot;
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

pub fn recoverRuntime(allocator: Allocator, io: std.Io, versions: []const u8, installed: []const u8) !void {
    var alloc = allocator;
    try activation.recoverTransaction(
        allocator,
        io,
        runtimeJournalConfig(versions, installed),
        @ptrCast(&alloc),
        verifyRuntimePayload,
    );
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
    version: []const u8,
    repo_url: []const u8,
    expected_commit: ?[]const u8,
) ![]u8 {
    return installVersionWithToolEnv(allocator, io, version, repo_url, expected_commit, .{});
}

pub fn installVersionWithToolEnv(
    allocator: Allocator,
    io: std.Io,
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
    const qp_home = try quickpackHomeWithLookup(allocator, tool_env);
    defer allocator.free(qp_home);
    const root = try std.fmt.allocPrint(allocator, "{s}/toolchains/quicksilver", .{qp_home});
    defer allocator.free(root);
    const installed = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ root, version }, 0);
    defer allocator.free(installed);
    const result = try allocator.dupe(u8, installed);
    errdefer allocator.free(result);
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, root);
    const root_z = try allocator.dupeSentinel(u8, root, 0);
    defer allocator.free(root_z);
    const fd = try activation.acquire(root_z);
    defer _ = std.c.close(fd);
    const versions = try std.fmt.allocPrint(allocator, "{s}/.history/{s}", .{ root, version });
    defer allocator.free(versions);
    try cwd.createDirPath(io, versions);
    try recoverRuntime(allocator, io, versions, installed);
    try fetcher.checkpoint("crash:runtime-locked");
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
        const token = try approval.runtimeDigest(repo_url, version, actual_commit);
        approval.check(allocator, io, token, false) catch {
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
    const current_epoch = try activation.readEpoch(allocator, io, versions);
    const next_epoch = current_epoch + 1;
    const bin_path = try std.fmt.allocPrint(allocator, "{s}/{s}/qpk", .{ dest, BIN_SUBDIR });
    defer allocator.free(bin_path);
    const lib_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dest, LIB_SUBDIR });
    defer allocator.free(lib_path);
    const bin_sha = try fetcher.sha256File(allocator, bin_path);
    const lib_sha = try fetcher.sha256Path(allocator, lib_path);
    const state_record = try formatRuntimeRecord(allocator, version, actual_commit, next_epoch, bin_sha, lib_sha);
    defer allocator.free(state_record);
    const state_marker = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dest, STATE_MARKER });
    defer allocator.free(state_marker);
    try activation.writeFileDurable(allocator, io, state_marker, state_record);

    if (cwd.statFile(io, installed, .{})) |_| {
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
        activation.publishTransaction(
            allocator,
            io,
            runtimeJournalConfig(versions, installed),
            dest,
            state_record,
            null,
            next_epoch,
            .{ .on_crash_exchanged = hookRuntimeExchanged },
        ) catch |err| {
            retain = err == error.RecoveryRequired;
            return err;
        };
        retain = true;
    } else |err| {
        if (err != error.FileNotFound) return err;
        try activation.syncDir(dest);
        try activation.moveDurable(allocator, dest, installed);
        try activation.writeEpochDurable(allocator, io, versions, next_epoch);
        retain = true;
    }
    try fetcher.checkpoint("crash:runtime-activated");
    std.debug.print("qpk: installed Quicksilver '{s}' at {s}\n", .{ version, installed });
    return result;
}

/// Switches `~/.quickpack/current` (and `.quickpack/runtime` if inside a project) to `version`.
pub fn useVersion(allocator: Allocator, io: std.Io, version: []const u8) !void {
    if (!manifest.isSafeName(version) or version[0] == '.') return error.InvalidArgs;
    const root = try toolchainsRoot(allocator);
    defer allocator.free(root);
    const target = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ root, version });
    defer allocator.free(target);
    const current_link = try activeRuntimeDir(allocator);
    defer allocator.free(current_link);

    const cwd = std.Io.Dir.cwd();
    _ = cwd.statFile(io, target, .{}) catch return error.VersionNotInstalled;
    const home = try quickpackHome(allocator);
    defer allocator.free(home);
    try activation.link(allocator, io, home, target, current_link);

    // Also pin `.quickpack/runtime` if `.quickpack` exists in cwd.
    if (cwd.statFile(io, manifest.STORE_DIR, .{})) |_| {
        const fd = try activation.acquire(".");
        defer _ = std.c.close(fd);
        try activation.link(allocator, io, manifest.STORE_DIR, target, manifest.STORE_DIR ++ "/runtime");
    } else |_| {}
    std.debug.print("qpk: active Quicksilver runtime -> {s} ({s})\n", .{ version, target });
}

/// Lists installed Quicksilver runtime versions under `~/.quickpack/toolchains/quicksilver/`.
pub fn listVersions(allocator: Allocator) !void {
    const root = try toolchainsRoot(allocator);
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
pub fn rollbackVersion(allocator: Allocator, io: std.Io, version: []const u8) !void {
    if (!manifest.isSafeName(version) or version[0] == '.') return error.InvalidArgs;
    var scratch = std.heap.ArenaAllocator.init(allocator);
    defer scratch.deinit();
    const a = scratch.allocator();
    const cwd = std.Io.Dir.cwd();
    const root = try toolchainsRoot(a);
    try cwd.createDirPath(io, root);
    const fd = try activation.acquire(try a.dupeSentinel(u8, root, 0));
    defer _ = std.c.close(fd);
    const versions = try std.fmt.allocPrint(a, "{s}/.history/{s}", .{ root, version });
    const installed = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ root, version }, 0);
    try recoverRuntime(a, io, versions, installed);
    const current_epoch = try activation.readEpoch(a, io, versions);
    var inst_dir = try fsopen.openDir(a, fsopen.CWD, installed, .{ .source = .typed, .max_bytes = 0 });
    defer inst_dir.close();
    const record = try fsopen.readAlloc(a, inst_dir.fd, ".qpk-previous", .{
        .source = .project,
        .max_bytes = 256,
    });
    const split = std.mem.indexOfScalar(u8, record, '\n') orelse return error.InvalidSnapshot;
    const id = record[0..split];
    if (!manifest.isSafeName(id) or !std.mem.startsWith(u8, id, "qpk-")) return error.InvalidSnapshot;
    const previous = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ versions, id }, 0);
    const digest = try fetcher.sha256Path(allocator, previous);
    if (!std.mem.eql(u8, &digest, record[split + 1 ..])) return error.HashMismatch;
    var prev_dir = try fsopen.openDir(a, fsopen.CWD, previous, .{ .source = .typed, .max_bytes = 0 });
    defer prev_dir.close();
    const prev_state = fsopen.readAlloc(a, prev_dir.fd, STATE_MARKER, .{
        .source = .project,
        .max_bytes = 4096,
    }) catch |err| switch (err) {
        fsopen.Error.NotFound => null,
        else => return err,
    };
    try fetcher.checkpoint("crash:runtime-rollback-ready");
    if (prev_state) |payload| {
        try activation.publishTransaction(
            a,
            io,
            runtimeJournalConfig(versions, installed),
            previous,
            payload,
            null,
            current_epoch + 1,
            .{ .on_crash_exchanged = hookRuntimeRollbackExchanged },
        );
    } else {
        try activation.exchangeDurable(a, previous, installed);
        try activation.writeEpochDurable(a, io, versions, current_epoch + 1);
    }
    try fetcher.checkpoint("crash:runtime-rolled-back");
}

test "runtime: state record emits LIB_SUBDIR from single layout owner (#502)" {
    var alloc = std.testing.allocator;
    const sha: [64]u8 = @splat('a');
    const rec = try formatRuntimeRecord(alloc, "0.1.0", "1111111111111111111111111111111111111111", 1, sha, sha);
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
            verifyRuntimePayload(@ptrCast(&alloc), "/nonexistent", bad_payload),
        );
    }
}
