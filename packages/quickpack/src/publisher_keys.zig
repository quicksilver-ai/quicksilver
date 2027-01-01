// SPDX-License-Identifier: Apache-2.0
//! The signing keys that `qpk key` makes and finds (#1997). They are OpenSSH key files in the
//! folder `keys` beside the user's `config.yaml`, one file per key, and the file name is the key's name.
//!
//! A key file is never replaced or deleted here. `config.zig` owns which key is selected, and
//! `trust.zig` owns what a usable key file is.

const std = @import("std");
const fsopen = @import("fsopen");
const qsgate = @import("qsgate");
const config = @import("config.zig");
const home_env_mod = @import("home_env.zig");
const manifest = @import("manifest.zig");
const tools = @import("tools.zig");
const trust = @import("trust.zig");

const Allocator = std.mem.Allocator;
const KEYS_DIR = "keys";
const PUB_SUFFIX = ".pub";

pub const Error = trust.Error || config.Error || error{ InvalidKeyName, KeyExists, KeyNotFound };

fn mapFs(err: fsopen.Error) Error {
    return if (err == error.OutOfMemory) error.OutOfMemory else error.IoFailed;
}

/// Called before each flush, so that a test sees the order of flush and rename.
var test_flush_hook: ?*const fn () void = null;

fn flush(fd: fsopen.Fd) Error!void {
    if (test_flush_hook) |hook| hook();
    _ = fsopen.syncFd(fd) catch |err| return mapFs(err);
}

/// Makes an Ed25519 key without a passphrase and returns the path of its file. The key is on the disk
/// before it gets its name, so a power cut never leaves an empty key.
pub fn generate(
    a: Allocator,
    io: std.Io,
    home_env: home_env_mod.HomeEnv,
    name: []const u8,
    tool_env: tools.EnvLookup,
) Error![]u8 {
    if (!manifest.isSafeName(name) or name[0] == '.' or std.mem.endsWith(u8, name, PUB_SUFFIX)) return error.InvalidKeyName;
    const config_path = try home_env_mod.qpkConfigDir(a, home_env);
    defer a.free(config_path);
    var config_dir = fsopen.ensureDirLeafNoFollow(a, config_path) catch |err| return mapFs(err);
    defer config_dir.close();
    var keys = fsopen.createAndOpenDirAt(a, config_dir.fd, KEYS_DIR, 0o700) catch |err| return mapFs(err);
    defer keys.close();

    // A public key of this name belongs to another key, for example one that ssh-agent holds.
    const pub_name = try std.mem.concat(a, u8, &.{ name, PUB_SUFFIX });
    defer a.free(pub_name);
    if (fsopen.existsNoFollowAt(a, keys.fd, pub_name) catch |err| return mapFs(err)) return error.KeyExists;

    // ssh-keygen would ask before it replaces a file. So it writes to a new folder, and the rename
    // fails when the name is taken.
    const stage = fsopen.makeTempDirAt(a, keys.fd, ".new-") catch |err| return mapFs(err);
    defer a.free(stage);
    defer fsopen.deleteTreeBestEffortAt(a, keys.fd, stage);
    const stage_key = try std.fmt.allocPrint(a, "{s}/{s}/{s}/key", .{ config_path, KEYS_DIR, stage });
    defer a.free(stage_key);
    var res = tools.run(a, io, .ssh_keygen_sign, .{
        .tool_args = &.{ "-q", "-t", "ed25519", "-N", "", "-C", "", "-f", stage_key },
        .env_lookup = tool_env,
    }) catch |err| switch (err) {
        tools.Error.OutOfMemory => return error.OutOfMemory,
        tools.Error.ToolNotFound => return error.SshKeygenNotFound,
        else => return error.SshKeygenFailed,
    };
    defer res.deinit(a);
    if (res.status != .exited or res.status.exited != 0) {
        std.debug.print("qpk key: ssh-keygen failed: {s}\n", .{std.mem.trim(u8, res.stderr, " \t\r\n")});
        return error.SshKeygenFailed;
    }

    const path = try std.fmt.allocPrint(a, "{s}/{s}/{s}", .{ config_path, KEYS_DIR, name });
    errdefer a.free(path);
    const name_z = try a.dupeSentinel(u8, name, 0);
    defer a.free(name_z);
    var stage_dir = fsopen.openDirBeneath(a, keys.fd, stage) catch |err| return mapFs(err);
    defer stage_dir.close();
    {
        var key = fsopen.openFile(a, stage_dir.fd, "key", .{ .source = .project, .max_bytes = 64 * 1024 }) catch |err| return mapFs(err);
        defer key.close();
        try flush(key.fd);
    }
    switch (fsopen.renameExclusiveAtZ(stage_dir.fd, "key", keys.fd, name_z) catch |err| return mapFs(err)) {
        .renamed => {},
        .already_exists => return error.KeyExists,
    }
    // The name of the key, and the name of the keys folder, which can be new.
    try flush(keys.fd);
    try flush(config_dir.fd);
    return path;
}

/// The absolute path of the key file that `spec` names: a path if it has a `/`, else a name in the
/// keys folder.
pub fn findPath(a: Allocator, home_env: home_env_mod.HomeEnv, spec: []const u8) Error![]u8 {
    const path = if (std.mem.indexOfScalar(u8, spec, '/') != null)
        try config.expandTildeAlloc(a, spec, home_env)
    else blk: {
        if (!manifest.isSafeName(spec)) return error.InvalidKeyName;
        const config_path = try home_env_mod.qpkConfigDir(a, home_env);
        defer a.free(config_path);
        break :blk try std.fmt.allocPrint(a, "{s}/{s}/{s}", .{ config_path, KEYS_DIR, spec });
    };
    defer a.free(path);
    return (fsopen.canonicalPathOptional(a, path) catch |err| return mapFs(err)) orelse error.KeyNotFound;
}

/// The public key of a key file that `qpk publish` accepts.
pub fn readPublicKey(a: Allocator, io: std.Io, path: []const u8, tool_env: tools.EnvLookup) Error!trust.SshPublicKeyInfo {
    try trust.checkSigningKeyFile(a, path);
    return trust.deriveSshPublicKeyFromSigningKeyAlloc(a, io, path, tool_env);
}

/// The names in the keys folder, sorted. A `.pub` file counts only when its private key is not there.
pub fn listNames(a: Allocator, home_env: home_env_mod.HomeEnv) Error![][]u8 {
    const config_path = try home_env_mod.qpkConfigDir(a, home_env);
    defer a.free(config_path);
    const keys_path = try std.fmt.allocPrint(a, "{s}/{s}", .{ config_path, KEYS_DIR });
    defer a.free(keys_path);
    var keys = (fsopen.openDirOptional(a, fsopen.CWD, keys_path, .{ .source = .home_config, .max_bytes = 0 }) catch |err| return mapFs(err)) orelse
        return &.{};
    defer keys.close();

    var names: std.ArrayList([]u8) = .empty;
    errdefer {
        for (names.items) |name| a.free(name);
        names.deinit(a);
    }
    var it = fsopen.iterate(a, keys.fd) catch |err| return mapFs(err);
    defer it.deinit();
    while (it.next() catch |err| return mapFs(err)) |entry| {
        if (entry.name[0] == '.' or entry.kind == .directory or !manifest.isSafeName(entry.name)) continue;
        if (std.mem.cutSuffix(u8, entry.name, PUB_SUFFIX)) |private_name| {
            if ((fsopen.existsNoFollowAt(a, keys.fd, private_name) catch |err| return mapFs(err))) continue;
        }
        try names.ensureUnusedCapacity(a, 1);
        names.appendAssumeCapacity(try a.dupe(u8, entry.name));
    }
    std.mem.sort([]u8, names.items, {}, struct {
        fn lessThan(_: void, x: []u8, y: []u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.lessThan);
    return names.toOwnedSlice(a);
}

pub fn freeNames(a: Allocator, names: [][]u8) void {
    for (names) |name| a.free(name);
    a.free(names);
}

test "publisher_keys: a generated key signs, keeps its name, and is found by name and by path" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(home);
    const home_env: home_env_mod.HomeEnv = .{ .home = home };
    const tool_env: tools.EnvLookup = .{ .path_override = "/usr/bin:/bin" };

    const none = try listNames(a, home_env);
    defer freeNames(a, none);
    try std.testing.expectEqual(@as(usize, 0), none.len);

    const path = try generate(a, io, home_env, "work", tool_env);
    defer a.free(path);
    var key = try readPublicKey(a, io, path, tool_env);
    defer key.deinit(a);
    try std.testing.expectEqualStrings("ssh-ed25519", key.key_type);
    const sig = try std.fmt.allocPrint(a, "{s}/sums.sig", .{home});
    defer a.free(sig);
    try trust.signAndSelfVerifySumsSsh(a, io, path, &key, "", "sums\n", sig, tool_env);

    // The second key of the same name is refused, and the first one is still there.
    try std.testing.expectError(error.KeyExists, generate(a, io, home_env, "work", tool_env));
    const by_path = try findPath(a, home_env, "~/.config/qpk/keys/work");
    defer a.free(by_path);
    var again = try readPublicKey(a, io, by_path, tool_env);
    defer again.deinit(a);
    try std.testing.expectEqualStrings(key.fingerprint, again.fingerprint);

    // A public key without its private key is listed, and it keeps its name.
    try tmp.dir.writeFile(io, .{ .sub_path = ".config/qpk/keys/agent.pub", .data = key.canonical_line });
    try tmp.dir.writeFile(io, .{ .sub_path = ".config/qpk/keys/work.pub", .data = key.canonical_line });
    try std.testing.expectError(error.KeyExists, generate(a, io, home_env, "agent", tool_env));
    const names = try listNames(a, home_env);
    defer freeNames(a, names);
    try std.testing.expectEqual(@as(usize, 2), names.len);
    try std.testing.expectEqualStrings("agent.pub", names[0]);
    try std.testing.expectEqualStrings("work", names[1]);

    for ([_][]const u8{ "", ".hidden", "-x", "..", "a b", "work.pub", "a/b" }) |bad| {
        try std.testing.expectError(error.InvalidKeyName, generate(a, io, home_env, bad, tool_env));
    }
    try std.testing.expectError(error.KeyNotFound, findPath(a, home_env, "other"));
    try std.testing.expectError(error.HomeNotSet, findPath(a, .{}, "other"));
}

test "publisher_keys: a new key is flushed before it gets its name, and its folders after that" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(home);

    const Seen = struct {
        var dir: std.Io.Dir = undefined;
        var named: [4]bool = undefined;
        var count: usize = 0;

        fn look() void {
            if (count < named.len) named[count] = if (dir.access(std.testing.io, ".config/qpk/keys/work", .{})) true else |_| false;
            count += 1;
        }
    };
    Seen.dir = tmp.dir;
    Seen.count = 0;
    test_flush_hook = Seen.look;
    defer test_flush_hook = null;

    const path = try generate(a, io, .{ .home = home }, "work", .{ .path_override = "/usr/bin:/bin" });
    defer a.free(path);
    try std.testing.expectEqual(@as(usize, 3), Seen.count);
    try std.testing.expectEqualSlices(bool, &.{ false, true, true }, Seen.named[0..3]);
}

test "error-path: mapFs, flush, generate, findPath, readPublicKey, listNames" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(home);
    const key_line = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAICzOYXa9xiLVIIrMg7TVTrf6qOQjgP+sOxoWqZ8Ovc/u";
    // Without ssh-keygen, so that no run starts a process.
    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, dir: std.Io.Dir, home_env: home_env_mod.HomeEnv) !void {
            const io = std.testing.io;
            const tool_env: tools.EnvLookup = .{ .path_override = "/nonexistent" };
            if (mapFs(error.NotDir) != error.IoFailed) return error.TestUnexpectedResult;
            // Not `dir.handle`: on Linux, std opens that folder with O_PATH, and fsync refuses such a handle.
            var folder = try fsopen.openDir(alloc, fsopen.CWD, home_env.home.?, .{ .source = .home_config, .max_bytes = 0 });
            defer folder.close();
            try flush(folder.fd);
            if (flush(-1)) |_| return error.TestUnexpectedResult else |err| if (err != error.IoFailed) return err;
            if (generate(alloc, io, home_env, "new", tool_env)) |_| return error.TestUnexpectedResult else |err| {
                if (err != error.SshKeygenNotFound) return err;
            }
            try dir.writeFile(io, .{ .sub_path = ".config/qpk/keys/agent.pub", .data = key_line });
            const names = try listNames(alloc, home_env);
            defer freeNames(alloc, names);
            if (names.len != 1) return error.TestUnexpectedResult;
            const path = try findPath(alloc, home_env, names[0]);
            defer alloc.free(path);
            if (readPublicKey(alloc, io, path, tool_env)) |_| return error.TestUnexpectedResult else |err| {
                if (err != error.SshKeygenNotFound) return err;
            }
        }
    }.body, .{ tmp.dir, home_env_mod.HomeEnv{ .home = home } });
    try std.testing.expect(runs >= 4);
}
