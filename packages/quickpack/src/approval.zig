//! Build permits are local to this user and project. Never accept permits from
//! a downloaded lockfile, manifest or package.
const std = @import("std");
const fsopen = @import("fsopen");
const Sha = std.crypto.hash.sha2.Sha256;
const Allocator = std.mem.Allocator;
const manifest = @import("manifest.zig");
const runtime = @import("runtime.zig");

pub const Request = struct {
    name: []const u8,
    digest: ?[64]u8 = null,
};

const field = manifest.hashField;

pub fn digest(build_path: []const u8, project: []const u8, name: []const u8, command: []const u8, source: []const u8, prepared: []const u8, identity: []const u8, endpoint: []const u8, device: ?[]const u8, recipes: []const u8, overlay: anytype, recipe_env: anytype, patches: anytype) [64]u8 {
    var hash = Sha.init(.{});
    for ([_][]const u8{ "qpk-build-v2", build_path, project, name, command, source, prepared, identity, endpoint, device orelse "", recipes }) |v| field(&hash, v);
    for (patches) |patch| {
        field(&hash, patch.path);
        field(&hash, patch.sha256);
    }
    if (overlay) |ov| {
        var it = ov.env.iterator();
        while (it.next()) |kv| {
            field(&hash, kv.key_ptr.*);
            field(&hash, kv.value_ptr.*);
        }
    }
    field(&hash, "recipe-env");
    if (recipe_env) |env| {
        var it = env.iterator();
        while (it.next()) |kv| {
            field(&hash, kv.key_ptr.*);
            field(&hash, kv.value_ptr.*);
        }
    }
    var raw: [32]u8 = undefined;
    hash.final(&raw);
    return std.fmt.bytesToHex(raw, .lower);
}

/// Computes a machine-local permit token binding a Quicksilver runtime build to an exact
/// full commit SHA (40 or 64 hex chars), repository URL, target version label, and toolchain PATH.
pub fn runtimeDigest(build_path: []const u8, repo_url: []const u8, version: []const u8, commit_sha: []const u8) error{InvalidCommitPin}![64]u8 {
    if (!manifest.isFullCommitSha(commit_sha)) return error.InvalidCommitPin;
    var lower_commit: [64]u8 = undefined;
    for (0..commit_sha.len) |i| lower_commit[i] = std.ascii.toLower(commit_sha[i]);
    var hash = Sha.init(.{});
    for ([_][]const u8{ "qpk-runtime-v1", build_path, repo_url, version, lower_commit[0..commit_sha.len] }) |v| {
        field(&hash, v);
    }
    var raw: [32]u8 = undefined;
    hash.final(&raw);
    return std.fmt.bytesToHex(raw, .lower);
}

pub fn check(a: Allocator, io: std.Io, home_env: runtime.HomeEnv, token: [64]u8, grant: bool) !void {
    _ = io;
    const home = try runtime.quickpackHome(a, home_env);
    defer a.free(home);
    if (!std.fs.path.isAbsolute(home)) return error.InvalidHome;
    const dir = try std.fmt.allocPrint(a, "{s}/approvals", .{home});
    defer a.free(dir);
    var dir_h = if (grant)
        try fsopen.makeDirBeneath(a, fsopen.CWD, dir, .{ .source = .typed, .max_bytes = 0 })
    else
        try fsopen.openDir(a, fsopen.CWD, dir, .{ .source = .typed, .max_bytes = 0 });
    defer dir_h.close();
    if (grant) {
        const exists = if (fsopen.statNoFollow(a, dir_h.fd, &token)) |_| true else |err| switch (err) {
            fsopen.Error.NotFound => false,
            else => return err,
        };
        if (!exists) {
            try fsopen.replaceFile(a, dir_h.fd, &token, &token, .{ .source = .project, .max_bytes = 0 });
        }
    }
    const got = try fsopen.readAlloc(a, dir_h.fd, &token, .{ .source = .project, .max_bytes = 65 });
    defer a.free(got);
    if (!std.mem.eql(u8, got, &token)) return error.InvalidPermit;
}
