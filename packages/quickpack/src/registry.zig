// SPDX-License-Identifier: Apache-2.0
//! The one HTTP client of qpk for the package registry at qsrv.ai (#1997).
//!
//! It sends no token and follows no redirect. An answer says only where something is, never that it
//! can be trusted.

const std = @import("std");
const qsyaml = @import("qsyaml");
const manifest = @import("manifest.zig");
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
    /// An answer with an error status.
    RegistryRefused,
    InvalidOrgName,
};

/// The answers of the registry, with the names of its API. Their texts can hold any character: print
/// them only as `manifest.ScreenText` or as JSON.
pub const Member = struct {
    key: []const u8,
    fingerprint: []const u8,
    role: []const u8,
    alias: []const u8,
    addedAt: ?[]const u8 = null,
};

pub const Org = struct {
    _id: []const u8,
    description: []const u8 = "",
    /// Names without the organization.
    repos: []const []const u8,
    principals: []const Member,
};

pub const Event = struct {
    at: []const u8,
    action: []const u8,
    /// The fingerprint of the key that signed the change.
    actor: []const u8,
    /// Empty when the action has none.
    repo: []const u8,
    target: []const u8,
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

/// All organizations.
pub fn orgs(a: Allocator, io: std.Io, base_url: []const u8, tool_env: tools.EnvLookup) Error!std.json.Parsed([]const Org) {
    return getJson([]const Org, a, io, base_url, "/api/orgs", tool_env);
}

/// The last changes of `org`, a name from `orgNameAlloc`. For an unknown organization the list is empty too.
pub fn history(a: Allocator, io: std.Io, base_url: []const u8, org: []const u8, tool_env: tools.EnvLookup) Error!std.json.Parsed([]const Event) {
    const path = try std.fmt.allocPrint(a, "/api/orgs/{s}/history", .{org});
    defer a.free(path);
    return getJson([]const Event, a, io, base_url, path, tool_env);
}

/// The name of an organization as the registry writes it, in lowercase. Only a name that GitHub allows.
pub fn orgNameAlloc(a: Allocator, raw: []const u8) Error![]u8 {
    const edge_dash = std.mem.startsWith(u8, raw, "-") or std.mem.endsWith(u8, raw, "-");
    var valid = raw.len >= 1 and raw.len <= 39 and !edge_dash and std.mem.indexOf(u8, raw, "--") == null;
    for (raw) |c| valid = valid and (std.ascii.isAlphanumeric(c) or c == '-');
    if (!valid) {
        std.debug.print("qpk registry: '{f}' is not the name of an organization\n", .{manifest.ScreenText{ .text = raw }});
        return error.InvalidOrgName;
    }
    return std.ascii.allocLowerString(a, raw);
}

fn getJson(comptime T: type, a: Allocator, io: std.Io, base_url: []const u8, path: []const u8, tool_env: tools.EnvLookup) Error!std.json.Parsed(T) {
    var answer = try get(a, io, base_url, path, tool_env);
    defer answer.deinit(a);
    if (answer.status != 200) {
        const start = answer.body[0..@min(answer.body.len, 300)];
        std.debug.print("qpk registry: the registry refuses the request ({s}{s}, HTTP {d}): {f}\n", .{
            base_url, path, answer.status, manifest.ScreenText{ .text = start },
        });
        return error.RegistryRefused;
    }
    // The result must not point into the body.
    return qsyaml.json.parseFromSlice(T, a, answer.body, .{ .ignore_unknown_fields = true, .allocate = .alloc_always }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            std.debug.print("qpk registry: qpk cannot read the answer of the registry ({s}{s}): {s}\n", .{ base_url, path, @errorName(err) });
            return error.MalformedResponse;
        },
    };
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

test "registry (#1997): orgNameAlloc takes only names of GitHub organizations" {
    const a = std.testing.allocator;
    const name = try orgNameAlloc(a, "Quicksilver-AI");
    defer a.free(name);
    try std.testing.expectEqualStrings("quicksilver-ai", name);
    for ([_][]const u8{ "", "-a", "a-", "a--b", "a/b", "..", "a?b", "a b", "a\x1b[2J", &@as([40]u8, @splat('a')) }) |raw| {
        try std.testing.expectError(error.InvalidOrgName, orgNameAlloc(a, raw));
    }
}

test "error-path: orgs, history, orgNameAlloc, getJson" {
    const qsgate = @import("qsgate");
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const bin = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(bin);
    // The last argument of curl is the URL.
    try tmp.dir.writeFile(io, .{
        .sub_path = "curl",
        .data =
        \\#!/bin/sh
        \\for url; do :; done
        \\answer() { printf "HTTP/1.1 $1 X\r\n\r\n%s" "$2"; }
        \\case $url in
        \\https://qsrv.ai/api/orgs) answer 200 '[{"_id":"acme","repos":["tool"],"key":"k","fingerprint":"SHA256:a","later":{},"principals":[{"key":"k","fingerprint":"SHA256:a","role":"owner","alias":"","addedAt":null}]}]' ;;
        \\https://qsrv.ai/api/orgs/acme/history) answer 200 '[{"_id":"1","org":"acme","actor":"SHA256:a","action":"add","repo":"tool","target":"","at":"2026-12-30T00:00:00Z"}]' ;;
        \\https://qsrv.ai/api/orgs/busy/history) answer 429 '{"error":"slow down"}' ;;
        \\https://qsrv.ai/api/orgs/html/history) answer 502 '<html>' ;;
        \\https://qsrv.ai/api/orgs/odd/history) answer 200 '{}' ;;
        \\*) exit 6 ;;
        \\esac
        ,
        .flags = .{ .permissions = .executable_file },
    });
    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, io_arg: std.Io, path: []const u8) !void {
            const env: tools.EnvLookup = .{ .path_override = path };
            const name = try orgNameAlloc(alloc, "Acme");
            defer alloc.free(name);
            const all = try orgs(alloc, io_arg, DEFAULT_URL, env);
            defer all.deinit();
            try std.testing.expectEqual(@as(usize, 1), all.value.len);
            try std.testing.expectEqualStrings(name, all.value[0]._id);
            try std.testing.expectEqualStrings("", all.value[0].description);
            try std.testing.expectEqualStrings("tool", all.value[0].repos[0]);
            try std.testing.expectEqualStrings("owner", all.value[0].principals[0].role);
            const events = try history(alloc, io_arg, DEFAULT_URL, name, env);
            defer events.deinit();
            try std.testing.expectEqualStrings("add", events.value[0].action);
            if (getJson([]const Event, alloc, io_arg, DEFAULT_URL, "/api/orgs/busy/history", env)) |_| return error.TestUnexpectedResult else |err| {
                if (err != error.RegistryRefused) return err;
            }
        }
    }.body, .{ io, bin });
    try std.testing.expect(runs >= 8);
    const env: tools.EnvLookup = .{ .path_override = bin };
    try std.testing.expectError(error.RegistryRefused, history(a, io, DEFAULT_URL, "html", env));
    try std.testing.expectError(error.MalformedResponse, history(a, io, DEFAULT_URL, "odd", env));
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
