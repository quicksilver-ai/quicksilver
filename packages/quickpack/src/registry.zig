// SPDX-License-Identifier: Apache-2.0
//! The one HTTP client of qpk for the package registry at qsrv.ai (#1997).
//!
//! It sends no token and follows no redirect. An answer says only where something is, never that it
//! can be trusted.

const std = @import("std");
const release_fetch = @import("release_fetch.zig");
const tools = @import("tools.zig");

const Allocator = std.mem.Allocator;

pub const DEFAULT_URL = "https://qsrv.ai";
/// The second name of the registry only redirects to the first, and qpk follows no redirect.
const ALIAS_URL = "https://qslv.ai";

pub const Error = error{
    OutOfMemory,
    InvalidRegistryUrl,
    /// No complete answer: no network, no such host, too slow, or curl is missing.
    RegistryUnreachable,
    RegistryRedirect,
    MalformedResponse,
};

/// The scheme, host and port for all requests, from `QPK_REGISTRY_URL` or the default. Only HTTPS, or
/// plain HTTP to 127.0.0.1, and no path.
pub fn baseUrlAlloc(a: Allocator, configured: ?[]const u8) Error![]u8 {
    const raw = configured orelse DEFAULT_URL;
    const base = try std.ascii.allocLowerString(a, std.mem.trimEnd(u8, raw, "/"));
    errdefer a.free(base);
    _ = tools.classifyCurlUrl(base) catch |err| {
        std.debug.print("qpk: QPK_REGISTRY_URL '{s}' is refused ({s}): use https://, or http://127.0.0.1\n", .{ raw, @errorName(err) });
        return error.InvalidRegistryUrl;
    };
    const authority = base[std.mem.indexOf(u8, base, "://").? + "://".len ..];
    for (authority) |c| {
        if (std.ascii.isAlphanumeric(c) or std.mem.indexOfScalar(u8, ".-:", c) != null) continue;
        std.debug.print("qpk: QPK_REGISTRY_URL '{s}' is refused: use only a scheme, a host and a port\n", .{raw});
        return error.InvalidRegistryUrl;
    }
    if (!std.mem.eql(u8, base, ALIAS_URL)) return base;
    const canonical = try a.dupe(u8, DEFAULT_URL);
    a.free(base);
    return canonical;
}

/// Any answer that is not a redirect, also an error status: the caller decides what a 404 means.
pub const Response = struct {
    status: u16,
    body: []u8,

    pub fn deinit(self: *Response, a: Allocator) void {
        a.free(self.body);
        self.* = undefined;
    }
};

/// Reads `path` once, without a second try. `base_url` comes from `baseUrlAlloc`. The caller has checked every
/// name in `path`, which starts with `/`.
pub fn get(a: Allocator, io: std.Io, base_url: []const u8, path: []const u8, tool_env: tools.EnvLookup) Error!Response {
    const url = try std.mem.concat(a, u8, &.{ base_url, path });
    defer a.free(url);
    var res = tools.run(a, io, .registry_api, .{ .url = url, .env_lookup = tool_env }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            std.debug.print("qpk: no answer from the registry ({s}): {s}\n", .{ url, @errorName(err) });
            return error.RegistryUnreachable;
        },
    };
    defer res.deinit(a);
    if (res.status != .exited or res.status.exited != 0) {
        std.debug.print("qpk: no answer from the registry ({s}): {s}\n", .{ url, std.mem.trim(u8, res.stderr, " \t\r\n") });
        return error.RegistryUnreachable;
    }
    const answer = release_fetch.parseHttpResponse(res.stdout) catch |err| {
        std.debug.print("qpk: the answer of the registry ({s}) is not HTTP: {s}\n", .{ url, @errorName(err) });
        return error.MalformedResponse;
    };
    if (answer.status_code >= 300 and answer.status_code < 400) {
        std.debug.print("qpk: the registry ({s}) sends a redirect (HTTP {d}), which qpk does not follow\n", .{ url, answer.status_code });
        return error.RegistryRedirect;
    }
    return .{ .status = answer.status_code, .body = try a.dupe(u8, answer.body) };
}

test "registry (#1997): baseUrlAlloc takes only a scheme, a host and a port" {
    const a = std.testing.allocator;
    const good = [_][2]?[]const u8{
        .{ null, "https://qsrv.ai" },
        .{ "https://qsrv.ai/", "https://qsrv.ai" },
        .{ "https://qslv.ai", "https://qsrv.ai" },
        .{ "HTTPS://QSLV.AI/", "https://qsrv.ai" },
        .{ "https://registry.example:8443", "https://registry.example:8443" },
        .{ "http://127.0.0.1:8787/", "http://127.0.0.1:8787" },
    };
    for (good) |row| {
        const url = try baseUrlAlloc(a, row[0]);
        defer a.free(url);
        try std.testing.expectEqualStrings(row[1].?, url);
    }
    for ([_][]const u8{
        "",
        "qsrv.ai",
        "https://",
        "http://qsrv.ai",
        "http://localhost:8787",
        "http://127.0.0.1.example",
        "http://localhost:@127.0.0.1:8787",
        "https://user@qsrv.ai",
        "https://qsrv.ai/api",
        "https://qsrv.ai?x",
        "https://qsrv.ai#x",
        "https://qsrv.ai\\x",
        "https://qsrv.ai x",
        "https://qsrv.ai\n",
        "file:///etc/hosts",
    }) |url| {
        try std.testing.expectError(error.InvalidRegistryUrl, baseUrlAlloc(a, url));
    }
}

test "registry (#1997): get returns every status, follows no redirect and does not wait for a silent server" {
    // Gives one answer for each connection, in order, and then ends.
    const StandIn = struct {
        srv: std.Io.net.Server,
        io: std.Io,
        answers: []const []const u8,

        fn serve(self: *@This()) void {
            for (self.answers) |answer| {
                var pfd = [_]std.posix.pollfd{.{ .fd = self.srv.socket.handle, .events = std.posix.POLL.IN, .revents = 0 }};
                const ready = std.posix.poll(&pfd, 20_000) catch return;
                if (ready == 0) return;
                var stream = self.srv.accept(self.io) catch return;
                defer stream.close(self.io);
                const fd = stream.socket.handle;
                var buf: [4096]u8 = undefined;
                var len: usize = 0;
                while (std.mem.indexOf(u8, buf[0..len], "\r\n\r\n") == null) {
                    const n = std.c.read(fd, buf[len..].ptr, buf.len - len);
                    if (n <= 0) return;
                    len += @intCast(n);
                }
                if (std.c.write(fd, answer.ptr, answer.len) != answer.len) return;
            }
        }
    };
    const a = std.testing.allocator;
    const io = std.testing.io;
    const env: tools.EnvLookup = .{ .path_override = "/usr/bin:/bin" };
    const address: std.Io.net.IpAddress = .{ .ip4 = .loopback(0) };
    var server: StandIn = .{
        .srv = try address.listen(io, .{ .reuse_address = false }),
        .io = io,
        .answers = &.{
            "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n{\"repo\":\"o/r\"}",
            "HTTP/1.1 302 Found\r\nLocation: /followed\r\nConnection: close\r\n\r\n",
            // A client that follows the redirect takes this answer for the second request.
            "HTTP/1.1 404 Not Found\r\nConnection: close\r\n\r\n{\"code\":\"unknown_package\"}",
            "HTTP/1.1 200 OK\r\nContent-Length: 100\r\nConnection: close\r\n\r\ncut",
        },
    };
    defer server.srv.deinit(io);
    const base = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{server.srv.socket.address.getPort()});
    defer a.free(base);

    {
        const thread = try std.Thread.spawn(.{}, StandIn.serve, .{&server});
        defer thread.join();
        var found = try get(a, io, base, "/api/packages/x", env);
        defer found.deinit(a);
        try std.testing.expectEqual(@as(u16, 200), found.status);
        try std.testing.expectEqualStrings("{\"repo\":\"o/r\"}", found.body);
        try std.testing.expectError(error.RegistryRedirect, get(a, io, base, "/api/packages/x", env));
        var missing = try get(a, io, base, "/api/packages/x", env);
        defer missing.deinit(a);
        try std.testing.expectEqual(@as(u16, 404), missing.status);
        try std.testing.expectEqualStrings("{\"code\":\"unknown_package\"}", missing.body);
        try std.testing.expectError(error.RegistryUnreachable, get(a, io, base, "/api/packages/x", env));
    }
    // The system still takes the connection, but nobody answers.
    try std.testing.expectError(error.RegistryUnreachable, get(a, io, base, "/api/packages/x", env));
}

test "error-path: baseUrlAlloc, get" {
    const qsgate = @import("qsgate");
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{
        .sub_path = "curl",
        .data = "#!/bin/sh\nprintf 'HTTP/1.1 200 OK\\r\\n\\r\\n{}'\n",
        .flags = .{ .permissions = .executable_file },
    });
    const bin = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(bin);
    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, io_arg: std.Io, path: []const u8) !void {
            const base = try baseUrlAlloc(alloc, ALIAS_URL);
            defer alloc.free(base);
            var answer = try get(alloc, io_arg, base, "/api/packages/x", .{ .path_override = path });
            defer answer.deinit(alloc);
            try std.testing.expectEqualStrings("{}", answer.body);
        }
    }.body, .{ io, bin });
    try std.testing.expect(runs >= 4);
}
