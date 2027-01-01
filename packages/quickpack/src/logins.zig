// SPDX-License-Identifier: Apache-2.0
//! Single owner of `~/.config/qpk/logins`, the logins for direct downloads (`url:`). Each line is
//! `<host>[:<port>] <user> <password>`. A login goes only to that host and port, over HTTPS. No line can
//! stand for every host: a package that another package needs also names hosts.
const std = @import("std");
const fsopen = @import("fsopen");
const qsgate = @import("qsgate");
const home_env_mod = @import("home_env.zig");
const tools = @import("tools.zig");

const Allocator = std.mem.Allocator;
const FILE_NAME = "logins";
const MAX_BYTES = 64 * 1024;

pub const Error = error{ OutOfMemory, IoFailed, InvalidLoginFile, LoginFileReadableByOthers };

fn mapErr(err: fsopen.Error) Error {
    return if (err == error.OutOfMemory) error.OutOfMemory else error.IoFailed;
}

/// The login for the host of `url`, or null. The first line for the host counts.
pub fn findAlloc(a: Allocator, home_env: home_env_mod.HomeEnv, url: []const u8) Error!?tools.CurlLogin {
    const scheme = "https://";
    if (!std.mem.startsWith(u8, url, scheme)) return null;
    const rest = url[scheme.len..];
    const host = withoutDefaultPort(rest[0 .. std.mem.indexOfAny(u8, rest, "/?#") orelse rest.len]);

    const dir_path = (try home_env_mod.qpkConfigDirOptional(a, home_env)) orelse return null;
    defer a.free(dir_path);
    var dir = (fsopen.openDirOptional(a, fsopen.CWD, dir_path, .{ .source = .home_config, .max_bytes = 0 }) catch |err| return mapErr(err)) orelse return null;
    defer dir.close();
    const there = fsopen.statAnyOptional(a, dir.fd, FILE_NAME, .{ .source = .project, .max_bytes = 0 }) catch |err| return mapErr(err);
    if (there == null) return null;
    var file = fsopen.openFile(a, dir.fd, FILE_NAME, .{ .source = .project, .max_bytes = MAX_BYTES }) catch |err| {
        std.debug.print("qpk: cannot read {s}/{s} ({s})\n", .{ dir_path, FILE_NAME, @errorName(err) });
        return mapErr(err);
    };
    defer file.close();
    if (file.mode & 0o077 != 0) {
        std.debug.print("qpk: other users can read {s}/{s}; run `chmod 600` on it first\n", .{ dir_path, FILE_NAME });
        return error.LoginFileReadableByOthers;
    }
    const text = fsopen.readFdAlloc(a, file.fd, MAX_BYTES) catch |err| return mapErr(err);
    defer {
        @memset(text, 0);
        a.free(text);
    }
    var line_no: usize = 0;
    const found = findIn(text, host, &line_no) catch |err| {
        std.debug.print("qpk: {s}/{s}, line {d}: write `<host> <user> <password>`; the host has no `https://` and no path\n", .{ dir_path, FILE_NAME, line_no });
        return err;
    } orelse return null;
    const user = try a.dupe(u8, found.user);
    errdefer a.free(user);
    return .{ .user = user, .password = try a.dupe(u8, found.password) };
}

const Found = struct { user: []const u8, password: []const u8 };

/// Every line must be valid, also one for another host, so that a typing error shows at once.
fn findIn(text: []const u8, host: []const u8, line_no: *usize) error{InvalidLoginFile}!?Found {
    var found: ?Found = null;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw| {
        line_no.* += 1;
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        var words = std.mem.tokenizeAny(u8, line, " \t");
        const line_host = words.next().?;
        const user = words.next() orelse return error.InvalidLoginFile;
        const password = std.mem.trimStart(u8, words.rest(), " \t");
        // curl takes the text up to the first `:` as the user.
        if (password.len == 0 or std.mem.indexOfScalar(u8, user, ':') != null or std.mem.indexOfAny(u8, line_host, "/@*") != null)
            return error.InvalidLoginFile;
        for (line) |c| if (std.ascii.isControl(c) and c != '\t') return error.InvalidLoginFile;
        if (found == null and std.ascii.eqlIgnoreCase(withoutDefaultPort(line_host), host)) found = .{ .user = user, .password = password };
    }
    return found;
}

fn withoutDefaultPort(host: []const u8) []const u8 {
    return if (std.mem.endsWith(u8, host, ":443")) host[0 .. host.len - ":443".len] else host;
}

test "logins: a login is only for its own host and port" {
    const text = "# mine\n\nhost.example me pass word\r\nHost.Example:8443\tother\tk\"e\\y\nhost.example second x\n";
    for ([_]struct { []const u8, ?[]const u8 }{
        .{ "host.example", "pass word" },
        .{ "HOST.example", "pass word" },
        .{ "host.example:8443", "k\"e\\y" },
        .{ "host.example:80", null },
        .{ "a.host.example", null },
        .{ "host.example.evil", null },
        .{ "", null },
    }) |case| {
        errdefer std.debug.print("case: {s}\n", .{case[0]});
        var line: usize = 0;
        const got = try findIn(text, case[0], &line);
        try std.testing.expectEqualDeep(case[1], if (got) |login| login.password else null);
    }
    for ([_][]const u8{ "host\n", "host me\n", "host me:x pass\n", "https://host me pass\n", "* me pass\n", "me@host me pass\n", "host me p\x01ss\n" }) |bad| {
        errdefer std.debug.print("case: {s}\n", .{bad});
        var line: usize = 0;
        try std.testing.expectError(error.InvalidLoginFile, findIn(bad, "other", &line));
        try std.testing.expectEqual(1, line);
    }
}

test "error-path: findAlloc" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(home);
    const env: home_env_mod.HomeEnv = .{ .home = home };
    const url = "https://host.example:443/a.tar.gz?x=1";
    try std.testing.expect(try findAlloc(a, .{}, url) == null);
    try std.testing.expect(try findAlloc(a, env, url) == null);
    try tmp.dir.createDirPath(io, ".config/qpk");
    try std.testing.expect(try findAlloc(a, env, url) == null);
    const file = ".config/qpk/" ++ FILE_NAME;
    try tmp.dir.writeFile(io, .{ .sub_path = file, .data = "host.example me key\n", .flags = .{ .permissions = .fromMode(0o644) } });
    try std.testing.expectError(error.LoginFileReadableByOthers, findAlloc(a, env, url));
    try tmp.dir.deleteFile(io, file);
    try tmp.dir.writeFile(io, .{ .sub_path = file, .data = "host.example me key\n", .flags = .{ .permissions = .fromMode(0o600) } });
    try std.testing.expect(try findAlloc(a, env, "http://host.example/a") == null);
    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, he: home_env_mod.HomeEnv, address: []const u8) !void {
            var login = (try findAlloc(alloc, he, address)).?;
            defer login.deinit(alloc);
            try std.testing.expectEqualStrings("me", login.user);
            try std.testing.expectEqualStrings("key", login.password);
        }
    }.body, .{ env, url });
    try std.testing.expect(runs >= 4);
}
