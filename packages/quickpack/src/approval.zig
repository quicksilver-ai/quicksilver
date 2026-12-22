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

pub fn digest(
    build_path: []const u8,
    project: []const u8,
    name: []const u8,
    command: []const u8,
    source: []const u8,
    prepared: []const u8,
    identity: []const u8,
    endpoint: []const u8,
    section_key: []const u8,
    overlay: anytype,
    patches: anytype,
) [64]u8 {
    var hash = Sha.init(.{});
    for ([_][]const u8{ "qpk-build-v3", build_path, project, name, command, source, prepared, identity, endpoint, section_key }) |v| field(&hash, v);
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
        const already_valid = blk: {
            const existing = fsopen.readOptional(a, dir_h.fd, &token, .{ .source = .project, .max_bytes = 65 }) catch |err| switch (err) {
                fsopen.Error.TooLarge => break :blk false,
                else => return err,
            };
            if (existing) |bytes| {
                defer a.free(bytes);
                break :blk std.mem.eql(u8, bytes, &token);
            }
            break :blk false;
        };
        if (!already_valid) {
            try fsopen.replaceFile(a, dir_h.fd, &token, &token, .{ .source = .project, .max_bytes = 0 });
        }
    }
    const got = try fsopen.readAlloc(a, dir_h.fd, &token, .{ .source = .project, .max_bytes = 65 });
    defer a.free(got);
    if (!std.mem.eql(u8, got, &token)) return error.InvalidPermit;
}

test "error-path: check" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cwd_path = try std.process.currentPathAlloc(io, gpa);
    defer gpa.free(cwd_path);
    const home = try std.fmt.allocPrint(gpa, "{s}/.zig-cache/tmp/{s}/qpk-home", .{ cwd_path, &tmp.sub_path });
    defer gpa.free(home);
    const env: runtime.HomeEnv = .{ .quickpack_home = home };
    const token: [64]u8 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".*;

    // P16: an empty, truncated, or oversized permit file must be atomically replaced on grant=true.
    try tmp.dir.createDirPath(io, "qpk-home/approvals");
    const empty_rel = try std.fmt.allocPrint(gpa, "qpk-home/approvals/{s}", .{&token});
    defer gpa.free(empty_rel);
    try tmp.dir.writeFile(io, .{ .sub_path = empty_rel, .data = "" });
    try std.testing.expectError(error.InvalidPermit, check(gpa, io, env, token, false));
    try check(gpa, io, env, token, true);
    try check(gpa, io, env, token, false);

    // Truncated / corrupt permit is replaced on grant=true.
    try tmp.dir.writeFile(io, .{ .sub_path = empty_rel, .data = "partial" });
    try std.testing.expectError(error.InvalidPermit, check(gpa, io, env, token, false));
    try check(gpa, io, env, token, true);
    try check(gpa, io, env, token, false);

    // Oversized corrupt permit (>65 bytes) is replaced on grant=true.
    const oversized = "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx";
    try tmp.dir.writeFile(io, .{ .sub_path = empty_rel, .data = oversized });
    try check(gpa, io, env, token, true);
    try check(gpa, io, env, token, false);

    // Symlink at permit path still fails closed even on grant=true.
    const sym_token: [64]u8 = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210".*;
    try tmp.dir.writeFile(io, .{ .sub_path = "outside-target", .data = &sym_token });
    const sym_rel = try std.fmt.allocPrint(gpa, "qpk-home/approvals/{s}", .{&sym_token});
    defer gpa.free(sym_rel);
    try tmp.dir.symLink(io, "../../outside-target", sym_rel, .{});
    try std.testing.expectError(fsopen.Error.IsSymlink, check(gpa, io, env, sym_token, true));

    // EP-1 OOM sweep on check(grant=true) and check(grant=false).
    const runs = try qsgate.run(struct {
        fn runCheck(a: Allocator, io_h: std.Io, home_env: runtime.HomeEnv, tok: [64]u8) !void {
            try check(a, io_h, home_env, tok, true);
            try check(a, io_h, home_env, tok, false);
        }
    }.runCheck, .{ io, env, token });
    try std.testing.expect(runs >= 2);
}
