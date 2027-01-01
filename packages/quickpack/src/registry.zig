// SPDX-License-Identifier: Apache-2.0
//! The one HTTP client of qpk for the package registry at qsrv.ai (#1997).
//!
//! It sends no token and follows no redirect. An answer says only where something is, never that it
//! can be trusted.

const std = @import("std");
const qsyaml = @import("qsyaml");
const command_text = @import("command_text.zig");
const manifest = @import("manifest.zig");
const release_fetch = @import("release_fetch.zig");
const tools = @import("tools.zig");
const trust = @import("trust.zig");

const Allocator = std.mem.Allocator;

pub const DEFAULT_URL = "https://qsrv.ai";
/// The second name of the registry only redirects to the first, and qpk follows no redirect.
const ALIAS_URL = "https://qslv.ai";
/// Not the namespace of releases: a signature for the registry never makes a release valid.
const SIGN_NAMESPACE = "qsrv.ai-registry-v1";

pub const Error = trust.Error || error{
    InvalidRegistryUrl,
    /// No complete answer: no network, no such host, too slow, or curl is missing.
    RegistryUnreachable,
    RegistryRedirect,
    MalformedResponse,
    /// An answer with an error status.
    RegistryRefused,
    InvalidOrgName,
    InvalidRepoName,
    OrgNotFound,
    MemberNotFound,
    /// The registry wants a signature that qpk does not give.
    UnexpectedChallenge,
};

/// The changes that qpk can sign, with the names of the API. `qpk registry` has a command of the same name for each.
pub const Action = enum { register, add, remove, invite, revoke, promote, demote, transfer, rotate, alias, describe, delete };

/// One change. `org` and `repo` come from `orgNameAlloc` and `repoNameAlloc`.
pub const Change = struct {
    action: Action,
    org: []const u8,
    /// Only for `.add` and `.remove`.
    repo: ?[]const u8 = null,
    /// The fingerprint of the member that the change is about, or of the new key.
    subject: ?[]const u8 = null,
    /// The new key, for `.invite`, and for `.rotate` of a member. For the owner, the registry reads it from GitHub.
    public_key: ?[]const u8 = null,
    /// For `.alias`; empty removes it.
    alias: ?[]const u8 = null,
    /// For `.describe`; empty removes it.
    description: ?[]const u8 = null,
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

/// Asks for `path` once, without a second try: a GET, or a POST of the JSON text `post`. `base_url` comes from
/// `baseUrlAlloc`. The caller has checked every name in `path`, which starts with `/`.
pub fn request(a: Allocator, io: std.Io, base_url: []const u8, path: []const u8, post: ?[]const u8, tool_env: tools.EnvLookup) Error!Response {
    const url = try std.mem.concat(a, u8, &.{ base_url, path });
    defer a.free(url);
    var res = tools.run(a, io, .registry_api, .{ .url = url, .stdin_data = post, .env_lookup = tool_env }) catch |err| switch (err) {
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
    return requestJson([]const Org, a, io, base_url, "/api/orgs", null, tool_env);
}

/// The last changes of `org`, a name from `orgNameAlloc`. For an unknown organization the list is empty too.
pub fn history(a: Allocator, io: std.Io, base_url: []const u8, org: []const u8, tool_env: tools.EnvLookup) Error!std.json.Parsed([]const Event) {
    const path = try std.fmt.allocPrint(a, "/api/orgs/{s}/history", .{org});
    defer a.free(path);
    return requestJson([]const Event, a, io, base_url, path, null, tool_env);
}

/// The organization `name`, a name from `orgNameAlloc`.
pub fn findOrg(all: []const Org, base_url: []const u8, name: []const u8) Error!*const Org {
    for (all) |*org| {
        if (std.mem.eql(u8, org._id, name)) return org;
    }
    std.debug.print("qpk registry: {s} has no organization '{s}'\n", .{ base_url, name });
    return error.OrgNotFound;
}

/// The member with this fingerprint, or with this alias in any case.
pub fn findMember(org: *const Org, name: []const u8) Error!*const Member {
    var found: ?*const Member = null;
    for (org.principals) |*member| {
        const same_alias = member.alias.len > 0 and std.ascii.eqlIgnoreCase(member.alias, name);
        if (!same_alias and !std.mem.eql(u8, member.fingerprint, name)) continue;
        if (found != null) {
            std.debug.print("qpk registry: '{f}' fits more than one member; use the fingerprint\n", .{manifest.ScreenText{ .text = name }});
            return error.MemberNotFound;
        }
        found = member;
    }
    const member = found orelse {
        std.debug.print("qpk registry: '{f}' is not a member; {f} shows the members\n", .{
            manifest.ScreenText{ .text = name }, command_text.text(.user, &.{.{ .id = .registry_show, .args = &.{org._id} }}),
        });
        return error.MemberNotFound;
    };
    // It becomes a part of the text that qpk signs.
    if (!trust.isValidSshSha256Fingerprint(member.fingerprint)) return error.MalformedResponse;
    return member;
}

/// Makes one change, signed with the key at `key_path`. The registry sends a text with a code for one use, qpk
/// signs it, and only the signed answer makes the change.
pub fn change(
    a: Allocator,
    io: std.Io,
    base_url: []const u8,
    wanted: Change,
    key_path: []const u8,
    key: *const trust.SshPublicKeyInfo,
    tool_env: tools.EnvLookup,
) Error!void {
    const Ask = struct {
        org: []const u8,
        action: Action,
        repo: ?[]const u8,
        actor: ?[]const u8,
        target: ?[]const u8,
        publicKey: ?[]const u8,
        alias: ?[]const u8,
        description: ?[]const u8,
    };
    const ask_text = try std.json.Stringify.valueAlloc(a, Ask{
        .org = wanted.org,
        .action = wanted.action,
        .repo = wanted.repo,
        .actor = if (wanted.action == .register) null else key.fingerprint,
        .target = switch (wanted.action) {
            .revoke, .promote, .demote, .transfer => wanted.subject,
            .register, .add, .remove, .invite, .rotate, .alias, .describe, .delete => null,
        },
        .publicKey = wanted.public_key,
        .alias = wanted.alias,
        .description = wanted.description,
    }, .{ .emit_null_optional_fields = false });
    defer a.free(ask_text);
    const challenge = try requestJson(Challenge, a, io, base_url, "/api/challenge", ask_text, tool_env);
    defer challenge.deinit();
    const now: i64 = @intCast(@divTrunc(std.Io.Timestamp.now(io, .real).nanoseconds, std.time.ns_per_s));
    try checkChallenge(a, challenge.value, wanted, key.fingerprint, now);

    const signature = try trust.signTextAlloc(a, io, key_path, SIGN_NAMESPACE, challenge.value.message, tool_env);
    defer a.free(signature);
    const answer_text = try std.json.Stringify.valueAlloc(a, .{ .nonce = challenge.value.nonce, .signature = signature }, .{});
    defer a.free(answer_text);
    // The change can be made although no good answer arrives.
    errdefer std.debug.print("qpk registry: before you try again, run {f} to see whether the change is there\n", .{
        command_text.text(.user, &.{.{ .id = .registry_history, .args = &.{wanted.org} }}),
    });
    const Receipt = struct { org: []const u8, repo: []const u8, action: []const u8 };
    const receipt = try requestJson(Receipt, a, io, base_url, "/api/confirm", answer_text, tool_env);
    defer receipt.deinit();
    const done = receipt.value;
    if (!std.mem.eql(u8, done.org, wanted.org) or !std.mem.eql(u8, done.repo, wanted.repo orelse "") or !std.mem.eql(u8, done.action, @tagName(wanted.action))) {
        std.debug.print("qpk registry: the registry confirms another change: {f} {f} {f}\n", .{
            manifest.ScreenText{ .text = done.action }, manifest.ScreenText{ .text = done.org }, manifest.ScreenText{ .text = done.repo },
        });
        return error.MalformedResponse;
    }
}

/// The API sends a shell command too. qpk never reads it.
const Challenge = struct { nonce: []const u8, message: []const u8, fingerprint: []const u8 };

/// The registry gives a text five minutes. One more is for a computer whose clock is slow.
const MAX_AHEAD_S = 6 * 60;

const TIME_FORMAT = "0000-00-00T00:00:00.000Z";

/// The time `seconds` after 1970 as the registry writes it. Two such texts compare like their times.
fn timeText(seconds: i64) [TIME_FORMAT.len]u8 {
    const time: std.time.epoch.EpochSeconds = .{ .secs = @intCast(@max(seconds, 0)) };
    const year = time.getEpochDay().calculateYearDay();
    const month = year.calculateMonthDay();
    const day = time.getDaySeconds();
    var text: [TIME_FORMAT.len]u8 = TIME_FORMAT.*;
    // Each number with the place after its last digit.
    for ([_]struct { usize, u32 }{
        .{ 4, year.year },
        .{ 7, month.month.numeric() },
        .{ 10, @as(u32, month.day_index) + 1 },
        .{ 13, day.getHoursIntoDay() },
        .{ 16, day.getMinutesIntoHour() },
        .{ 19, day.getSecondsIntoMinute() },
    }) |part| {
        var place, var rest = part;
        while (rest > 0) : (rest /= 10) {
            place -= 1;
            text[place] = '0' + @as(u8, @intCast(rest % 10));
        }
    }
    return text;
}

/// Accepts only the text for exactly this change. Of the text, the registry chooses the time when it ends and the
/// code. `now` is in seconds after 1970.
fn checkChallenge(a: Allocator, challenge: Challenge, wanted: Change, fingerprint: []const u8, now: i64) Error!void {
    if (!std.mem.eql(u8, challenge.fingerprint, fingerprint)) {
        std.debug.print("qpk registry: the registry wants a signature of the key {f}, but this key is {s}\n", .{
            manifest.ScreenText{ .text = challenge.fingerprint }, fingerprint,
        });
        return error.UnexpectedChallenge;
    }
    var start: std.Io.Writer.Allocating = .init(a);
    defer start.deinit();
    start.writer.print("qsrv.ai|{t}|{s}|{s}|{s}|{s}|{s}|", .{
        wanted.action,
        wanted.org,
        wanted.repo orelse "-",
        fingerprint,
        if (wanted.action == .register) fingerprint else wanted.subject orelse "-",
        wanted.alias orelse "",
    }) catch return error.OutOfMemory;
    // The registry writes every other character of a description as `%` and two hex digits.
    for (wanted.description orelse "") |c| {
        const plain = std.ascii.isAlphanumeric(c) or std.mem.indexOfScalar(u8, "-_.!~*()", c) != null;
        (if (plain) start.writer.writeByte(c) else start.writer.print("%{X:0>2}", .{c})) catch return error.OutOfMemory;
    }
    start.writer.writeByte('|') catch return error.OutOfMemory;
    const end = std.mem.cutPrefix(u8, challenge.message, start.written()) orelse "";
    const time, const code = std.mem.cutScalar(u8, end, '|') orelse .{ "", "" };
    var valid = time.len == TIME_FORMAT.len and code.len == 48 and std.mem.eql(u8, code, challenge.nonce);
    if (valid) for (time, TIME_FORMAT) |c, f| {
        valid = valid and (if (f == '0') std.ascii.isDigit(c) else c == f);
    };
    for (code) |c| valid = valid and (std.ascii.isDigit(c) or (c >= 'a' and c <= 'f'));
    if (!valid) {
        std.debug.print("qpk registry: qpk does not sign this text of the registry, because it is not the one for this change: {f}\n", .{
            manifest.ScreenText{ .text = challenge.message },
        });
        return error.UnexpectedChallenge;
    }
    const earliest = timeText(now);
    const latest = timeText(now + MAX_AHEAD_S);
    if (std.mem.order(u8, time, &earliest) != .gt or std.mem.order(u8, time, &latest) == .gt) {
        std.debug.print("qpk registry: qpk does not sign this text of the registry: it ends at {s}, and here it is {s}. Is the clock of this computer right?\n", .{ time, earliest });
        return error.UnexpectedChallenge;
    }
}

/// The name of a GitHub repository as the registry writes it, in lowercase and without the organization.
pub fn repoNameAlloc(a: Allocator, raw: []const u8) Error![]u8 {
    var valid = raw.len <= 100 and std.mem.trim(u8, raw, ".").len > 0;
    for (raw) |c| valid = valid and (std.ascii.isAlphanumeric(c) or std.mem.indexOfScalar(u8, "_.-", c) != null);
    if (!valid) {
        std.debug.print("qpk registry: '{f}' is not the name of a repository\n", .{manifest.ScreenText{ .text = raw }});
        return error.InvalidRepoName;
    }
    return std.ascii.allocLowerString(a, raw);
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

fn requestJson(comptime T: type, a: Allocator, io: std.Io, base_url: []const u8, path: []const u8, post: ?[]const u8, tool_env: tools.EnvLookup) Error!std.json.Parsed(T) {
    var answer = try request(a, io, base_url, path, post, tool_env);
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

test "registry (#1997): request returns every status, follows no redirect and does not wait for a silent server" {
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
        var found = try request(a, io, base, "/api/packages/x", null, env);
        defer found.deinit(a);
        try std.testing.expectEqual(@as(u16, 200), found.status);
        try std.testing.expectEqualStrings("{\"repo\":\"o/r\"}", found.body);
        try std.testing.expectError(error.RegistryRedirect, request(a, io, base, "/api/packages/x", null, env));
        var missing = try request(a, io, base, "/api/packages/x", null, env);
        defer missing.deinit(a);
        try std.testing.expectEqual(@as(u16, 404), missing.status);
        try std.testing.expectEqualStrings("{\"code\":\"unknown_package\"}", missing.body);
        try std.testing.expectError(error.RegistryUnreachable, request(a, io, base, "/api/packages/x", null, env));
    }
    // The system still takes the connection, but nobody answers.
    try std.testing.expectError(error.RegistryUnreachable, request(a, io, base, "/api/packages/x", null, env));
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

test "error-path: orgs, history, orgNameAlloc, requestJson" {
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
            if (requestJson([]const Event, alloc, io_arg, DEFAULT_URL, "/api/orgs/busy/history", null, env)) |_| return error.TestUnexpectedResult else |err| {
                if (err != error.RegistryRefused) return err;
            }
        }
    }.body, .{ io, bin });
    try std.testing.expect(runs >= 8);
    const env: tools.EnvLookup = .{ .path_override = bin };
    try std.testing.expectError(error.RegistryRefused, history(a, io, DEFAULT_URL, "html", env));
    try std.testing.expectError(error.MalformedResponse, history(a, io, DEFAULT_URL, "odd", env));
}

test "registry (#1997): qpk signs only the text for the change that the user asked for" {
    const a = std.testing.allocator;
    const nonce = "2795ce1efe74f8b9e6dea5735401d1cdec8c85593bb13d84";
    const time_and_code = "2026-12-27T20:27:34.145Z|" ++ nonce;
    const good: Challenge = .{ .nonce = nonce, .fingerprint = "SHA256:a", .message = "qsrv.ai|add|demo|tool|SHA256:a|-|||" ++ time_and_code };
    const add: Change = .{ .action = .add, .org = "demo", .repo = "tool" };
    try checkChallenge(a, good, add, "SHA256:a", EXAMPLE_NOW);
    var register = good;
    register.message = "qsrv.ai|register|demo|-|SHA256:a|SHA256:a|||" ++ time_and_code;
    try checkChallenge(a, register, .{ .action = .register, .org = "demo" }, "SHA256:a", EXAMPLE_NOW);

    // For a member, an alias and a description, each with an answer about something else.
    const others = [_]struct { wanted: Change, right: []const u8, wrong: []const u8 }{
        .{
            .wanted = .{ .action = .promote, .org = "demo", .subject = "SHA256:b" },
            .right = "qsrv.ai|promote|demo|-|SHA256:a|SHA256:b|||" ++ time_and_code,
            .wrong = "qsrv.ai|promote|demo|-|SHA256:a|SHA256:c|||" ++ time_and_code,
        },
        .{
            .wanted = .{ .action = .invite, .org = "demo", .subject = "SHA256:b", .public_key = "ssh-ed25519 b" },
            .right = "qsrv.ai|invite|demo|-|SHA256:a|SHA256:b|||" ++ time_and_code,
            .wrong = "qsrv.ai|invite|demo|-|SHA256:a|-|||" ++ time_and_code,
        },
        .{
            .wanted = .{ .action = .alias, .org = "demo", .alias = "ann" },
            .right = "qsrv.ai|alias|demo|-|SHA256:a|-|ann||" ++ time_and_code,
            .wrong = "qsrv.ai|alias|demo|-|SHA256:a|-|bob||" ++ time_and_code,
        },
        .{
            .wanted = .{ .action = .alias, .org = "demo", .alias = "" },
            .right = "qsrv.ai|alias|demo|-|SHA256:a|-|||" ++ time_and_code,
            .wrong = "qsrv.ai|alias|demo|-|SHA256:a|-|ann||" ++ time_and_code,
        },
        .{
            .wanted = .{ .action = .describe, .org = "demo", .description = "A|b's 100%_(x)" },
            .right = "qsrv.ai|describe|demo|-|SHA256:a|-||A%7Cb%27s%20100%25_(x)|" ++ time_and_code,
            .wrong = "qsrv.ai|describe|demo|-|SHA256:a|-||A|b's 100%_(x)|" ++ time_and_code,
        },
    };
    for (others) |case| {
        errdefer std.debug.print("case: {s}\n", .{case.right});
        var answer = good;
        answer.message = case.right;
        try checkChallenge(a, answer, case.wanted, "SHA256:a", EXAMPLE_NOW);
        answer.message = case.wrong;
        try std.testing.expectError(error.UnexpectedChallenge, checkChallenge(a, answer, case.wanted, "SHA256:a", EXAMPLE_NOW));
    }

    var other_key = good;
    other_key.fingerprint = "SHA256:b";
    try std.testing.expectError(error.UnexpectedChallenge, checkChallenge(a, other_key, add, "SHA256:a", EXAMPLE_NOW));
    var other_nonce = good;
    other_nonce.nonce = "3795ce1efe74f8b9e6dea5735401d1cdec8c85593bb13d84";
    try std.testing.expectError(error.UnexpectedChallenge, checkChallenge(a, other_nonce, add, "SHA256:a", EXAMPLE_NOW));
    try std.testing.expectError(error.UnexpectedChallenge, checkChallenge(a, .{ .nonce = "", .fingerprint = "SHA256:a", .message = "qsrv.ai|add|demo|tool|SHA256:a|-|||2026|" }, add, "SHA256:a", EXAMPLE_NOW));
    for ([_][]const u8{
        "",
        "qsrv.ai|remove|demo|tool|SHA256:a|-|||" ++ time_and_code,
        "qsrv.ai|add|other|tool|SHA256:a|-|||" ++ time_and_code,
        "qsrv.ai|add|demo|tool2|SHA256:a|-|||" ++ time_and_code,
        "qsrv.ai|add|demo|tool|SHA256:b|-|||" ++ time_and_code,
        "qsrv.ai|add|demo|tool|SHA256:a|SHA256:b|||" ++ time_and_code,
        "qsrv.ai|add|demo|tool|SHA256:a|-|alias||" ++ time_and_code,
        "qsrv.ai|add|demo|tool|SHA256:a|-|||" ++ nonce,
        "qsrv.ai|add|demo|tool|SHA256:a|-||||" ++ nonce,
        "qsrv.ai|add|demo|tool|SHA256:a|-|||x|" ++ nonce,
        "qsrv.ai|add|demo|tool|SHA256:a|-|||" ++ time_and_code ++ "\n",
    }) |message| {
        errdefer std.debug.print("accepted: {s}\n", .{message});
        var bad = good;
        bad.message = message;
        try std.testing.expectError(error.UnexpectedChallenge, checkChallenge(a, bad, add, "SHA256:a", EXAMPLE_NOW));
    }
    for ([_][]const u8{ "", ".", "..", "a/b", "a b", "a|b", &@as([101]u8, @splat('a')) }) |raw| {
        try std.testing.expectError(error.InvalidRepoName, repoNameAlloc(a, raw));
    }
}

/// For the tests: 2026-12-27T20:25:00Z, before the end of the example text.
const EXAMPLE_NOW = 1798403100;

test "registry (#1997): qpk signs no text that ended, and none that ends too late" {
    const a = std.testing.allocator;
    try std.testing.expectEqualStrings("1970-01-01T00:00:00.000Z", &timeText(0));
    try std.testing.expectEqualStrings("2024-02-29T23:59:59.000Z", &timeText(1709251199));
    try std.testing.expectEqualStrings("2026-12-27T20:25:00.000Z", &timeText(EXAMPLE_NOW));
    const nonce = "2795ce1efe74f8b9e6dea5735401d1cdec8c85593bb13d84";
    const rows = [_]struct { []const u8, bool }{
        .{ "2026-12-27T20:25:01.000Z", true },
        .{ "2026-12-27T20:30:00.000Z", true },
        // The clock here is 40 seconds slow.
        .{ "2026-12-27T20:30:40.999Z", true },
        .{ "2026-12-27T20:31:00.001Z", false },
        .{ "2026-12-27T20:25:00.000Z", false },
        .{ "2026-12-27T20:24:59.999Z", false },
        .{ "2025-12-27T20:27:34.145Z", false },
        .{ "2027-12-27T20:27:34.145Z", false },
        .{ "2026-12-27T20:27:34Z", false },
        .{ "2026-12-27 20:27:34.145Z", false },
        .{ "2026-12-27T20:27:34.145+", false },
        .{ "2026-12-27T20:2x:34.145Z", false },
    };
    for (rows) |row| {
        const time, const good = row;
        errdefer std.debug.print("time: {s}\n", .{time});
        const message = try std.fmt.allocPrint(a, "qsrv.ai|add|demo|tool|SHA256:a|-|||{s}|{s}", .{ time, nonce });
        defer a.free(message);
        const result = checkChallenge(a, .{ .nonce = nonce, .fingerprint = "SHA256:a", .message = message }, .{ .action = .add, .org = "demo", .repo = "tool" }, "SHA256:a", EXAMPLE_NOW);
        if (good) try result else try std.testing.expectError(error.UnexpectedChallenge, result);
    }
}

test "registry (#1997): the signed example of the registry" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const env: tools.EnvLookup = .{ .path_override = "/usr/bin:/bin" };
    const example: Challenge = .{
        .nonce = "2795ce1efe74f8b9e6dea5735401d1cdec8c85593bb13d84",
        .fingerprint = "SHA256:tm+hgfUiIGOgL7EhEy1oAkVbgKFg+C8VDf6/duSs6pA",
        .message = "qsrv.ai|add|demo|tool|SHA256:tm+hgfUiIGOgL7EhEy1oAkVbgKFg+C8VDf6/duSs6pA|-|||2026-12-27T20:27:34.145Z|2795ce1efe74f8b9e6dea5735401d1cdec8c85593bb13d84",
    };
    try checkChallenge(a, example, .{ .action = .add, .org = "demo", .repo = "tool" }, example.fingerprint, EXAMPLE_NOW);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{
        .sub_path = "signers",
        .data = "owner ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAINndYflNjJnKtb9JnoHKbm7ElvQSbDC6P5VRaFev6fZW\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "sig",
        .data =
        \\-----BEGIN SSH SIGNATURE-----
        \\U1NIU0lHAAAAAQAAADMAAAALc3NoLWVkMjU1MTkAAAAg2d1h+U2Mmcq1v0megcpubsSW9B
        \\JsMLo/lVFoV6/p9lYAAAATcXNydi5haS1yZWdpc3RyeS12MQAAAAAAAAAGc2hhNTEyAAAA
        \\UwAAAAtzc2gtZWQyNTUxOQAAAEAMfSOYKWsPqvoiZYhd0eAWPvFlse0khZjnrONkwqvTeL
        \\YYVr26aiAXXHFmxTtQQvlaG70HZKTptz3iVRDWq5EB
        \\-----END SSH SIGNATURE-----
        \\
        ,
    });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const signers = try std.fmt.allocPrint(a, "{s}/signers", .{dir});
    defer a.free(signers);
    const sig = try std.fmt.allocPrint(a, "{s}/sig", .{dir});
    defer a.free(sig);
    for ([_]struct { []const u8, bool }{ .{ SIGN_NAMESPACE, true }, .{ trust.SSH_SIGN_NAMESPACE, false } }) |row| {
        const namespace, const good = row;
        var res = try tools.run(a, io, .ssh_keygen_verify, .{
            .tool_args = &.{ "-Y", "verify", "-f", signers, "-I", "owner", "-n", namespace, "-s", sig },
            .stdin_data = example.message,
            .env_lookup = env,
        });
        defer res.deinit(a);
        try std.testing.expectEqual(good, res.status == .exited and res.status.exited == 0);
    }
}

/// For the tests.
const ANN: Member = .{ .key = "k", .role = "member", .alias = "Ann", .fingerprint = "SHA256:tm+hgfUiIGOgL7EhEy1oAkVbgKFg+C8VDf6/duSs6pA" };

test "registry (#1997): a member has one name only, and no fingerprint with other text in it" {
    var bob = ANN;
    bob.alias = "";
    bob.fingerprint = "SHA256:2d1hU2Mmcq1v0megcpubsSW9BJsMLo/lVFoV6/p9lYA";
    var odd = ANN;
    odd.alias = "odd";
    odd.fingerprint = "SHA256:a|b";
    var twin = bob;
    twin.alias = "twin";
    twin.fingerprint = "SHA256:3d1hU2Mmcq1v0megcpubsSW9BJsMLo/lVFoV6/p9lYA";
    var twin2 = twin;
    twin2.alias = "TWIN";
    const all = [_]Org{.{ ._id = "acme", .repos = &.{}, .principals = &.{ ANN, bob, odd, twin, twin2 } }};
    const org = try findOrg(&all, DEFAULT_URL, "acme");
    try std.testing.expectError(error.OrgNotFound, findOrg(&all, DEFAULT_URL, "acm"));
    try std.testing.expectEqualStrings(ANN.fingerprint, (try findMember(org, "ann")).fingerprint);
    try std.testing.expectEqualStrings(bob.fingerprint, (try findMember(org, bob.fingerprint)).fingerprint);
    try std.testing.expectError(error.MalformedResponse, findMember(org, "odd"));
    for ([_][]const u8{ "", "an", "twin", "SHA256:" }) |name| {
        try std.testing.expectError(error.MemberNotFound, findMember(org, name));
    }
}

test "error-path: change, checkChallenge, repoNameAlloc, findOrg, findMember" {
    const qsgate = @import("qsgate");
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const bin = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(bin);
    try tmp.dir.writeFile(io, .{
        .sub_path = "ssh-keygen",
        .data = "#!/bin/sh\necho '-----BEGIN SSH SIGNATURE-----'\n",
        .flags = .{ .permissions = .executable_file },
    });
    // The last argument of curl is the URL, and the POST comes on the standard input.
    const curl = try std.mem.replaceOwned(u8, a,
        \\#!/bin/sh
        \\for url; do :; done
        \\read -r body
        \\n=2795ce1efe74f8b9e6dea5735401d1cdec8c85593bb13d84
        \\answer() { printf "HTTP/1.1 200 X\r\n\r\n%s" "$1"; }
        \\case "$url $body" in
        \\*/api/challenge\ '{"org":"acme","action":"add","repo":"tool","actor":"SHA256:a"}') r=tool ;;
        \\*/api/challenge\ '{"org":"acme","action":"add","repo":"odd","actor":"SHA256:a"}') r=odd ;;
        \\*/api/confirm\ *$n*'BEGIN SSH SIGNATURE'*) answer '{"org":"acme","repo":"tool","action":"add"}'; exit ;;
        \\*) exit 6 ;;
        \\esac
        \\answer '{"nonce":"'$n'","fingerprint":"SHA256:a","command":"no","message":"qsrv.ai|add|acme|'$r'|SHA256:a|-|||IN_FIVE_MINUTES|'$n'"}'
    , "IN_FIVE_MINUTES", &timeText(@as(i64, @intCast(@divTrunc(std.Io.Timestamp.now(io, .real).nanoseconds, std.time.ns_per_s))) + 5 * 60));
    defer a.free(curl);
    try tmp.dir.writeFile(io, .{ .sub_path = "curl", .data = curl, .flags = .{ .permissions = .executable_file } });
    const env: tools.EnvLookup = .{ .path_override = bin };
    var fingerprint = "SHA256:a".*;
    const key: trust.SshPublicKeyInfo = .{ .key_type = &.{}, .key_blob = &.{}, .canonical_line = &.{}, .fingerprint = &fingerprint };
    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, io_arg: std.Io, tool_env: tools.EnvLookup, public: *const trust.SshPublicKeyInfo) !void {
            const repo = try repoNameAlloc(alloc, "Tool");
            defer alloc.free(repo);
            const nonce = "2795ce1efe74f8b9e6dea5735401d1cdec8c85593bb13d84";
            try checkChallenge(alloc, .{
                .nonce = nonce,
                .fingerprint = "SHA256:a",
                .message = "qsrv.ai|add|acme|tool|SHA256:a|-|||2026-12-27T20:27:34.145Z|" ++ nonce,
            }, .{ .action = .add, .org = "acme", .repo = repo }, public.fingerprint, EXAMPLE_NOW);
            try change(alloc, io_arg, DEFAULT_URL, .{ .action = .add, .org = "acme", .repo = repo }, "key", public, tool_env);
            const org = try findOrg(&.{.{ ._id = "acme", .repos = &.{}, .principals = &.{ANN} }}, DEFAULT_URL, "acme");
            _ = try findMember(org, "ann");
        }
    }.body, .{ io, env, &key });
    try std.testing.expect(runs >= 8);
    // The registry confirms the repository tool, not odd.
    try std.testing.expectError(error.MalformedResponse, change(a, io, DEFAULT_URL, .{ .action = .add, .org = "acme", .repo = "odd" }, "key", &key, env));
}

test "error-path: baseUrlAlloc, request" {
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
            var answer = try request(alloc, io_arg, base, "/api/packages/x", null, .{ .path_override = path });
            defer answer.deinit(alloc);
            try std.testing.expectEqualStrings("{}", answer.body);
        }
    }.body, .{ io, bin });
    try std.testing.expect(runs >= 4);
}

pub const Ban = struct {
    repo: []const u8,
    subdir: ?[]const u8,
    version: ?[]const u8,
    commits: []const []const u8,

    pub fn applies(self: Ban, slug: []const u8, folder: []const u8) bool {
        return std.ascii.eqlIgnoreCase(self.repo, slug) and
            (self.subdir == null or std.mem.eql(u8, self.subdir.?, folder));
    }

    pub fn blocksPin(self: Ban, commit: ?[]const u8) bool {
        if (self.version == null) return true;
        const sha = commit orelse return false;
        for (self.commits) |pin| if (std.ascii.eqlIgnoreCase(pin, sha)) return true;
        return false;
    }
};

/// One snapshot for all graph passes in this command. Never send dependency names.
pub const BanCheck = struct {
    const Feed = struct { schema: u32, bans: []const Ban };
    configured_url: ?[]const u8 = null,
    env: tools.EnvLookup,
    policy: ?std.json.Parsed(Feed) = null,
    unavailable: bool = false,

    pub fn deinit(self: *BanCheck) void {
        if (self.policy) |p| p.deinit();
    }

    fn warn(self: *BanCheck) []const Ban {
        self.unavailable = true;
        std.debug.print("qpk: warning: registry unavailable or offline, continuing without checking package bans\n", .{});
        return &.{};
    }

    pub fn load(self: *BanCheck, a: Allocator, io: std.Io, offline: bool) Error![]const Ban {
        if (self.policy) |p| return p.value.bans;
        if (self.unavailable) return &.{};
        if (offline) return self.warn();
        const base = try baseUrlAlloc(a, self.configured_url);
        defer a.free(base);
        var response = request(a, io, base, "/api/bans", null, self.env) catch |err| switch (err) {
            error.RegistryUnreachable => return self.warn(),
            else => return err,
        };
        defer response.deinit(a);
        switch (response.status) {
            200 => {},
            // Older registries do not serve the snapshot yet.
            404, 408, 429, 500...599 => return self.warn(),
            else => return error.RegistryRefused,
        }
        const parsed = qsyaml.json.parseFromSlice(Feed, a, response.body, .{ .ignore_unknown_fields = true, .allocate = .alloc_always }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.MalformedResponse,
        };
        errdefer parsed.deinit();
        if (parsed.value.schema != 1) return error.MalformedResponse;
        for (parsed.value.bans) |rule| {
            if (rule.repo.len == 0 or (rule.version != null and (rule.subdir == null or rule.version.?.len == 0))) return error.MalformedResponse;
        }
        self.policy = parsed;
        return parsed.value.bans;
    }
};

test "error-path: BanCheck.load" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const bin = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(bin);
    try tmp.dir.writeFile(io, .{
        .sub_path = "curl",
        .data =
        \\#!/bin/sh
        \\for url; do :; done
        \\answer() { printf "HTTP/1.1 $1 X\r\n\r\n%s" "$2"; }
        \\case $url in
        \\https://qsrv.ai/api/bans) answer 200 '{"schema":1,"bans":[{"repo":"org/r","subdir":"pkg","version":"1.2.3","commits":["abcd"]},{"repo":"org/root","subdir":"","version":null,"commits":[]},{"repo":"org/all","subdir":null,"version":null,"commits":[]}]}' ;;
        \\https://busy.test/api/bans) answer 503 '' ;;
        \\https://bad.test/api/bans) answer 200 '{"schema":2,"bans":[]}' ;;
        \\https://deny.test/api/bans) answer 403 '' ;;
        \\*) exit 6 ;;
        \\esac
        ,
        .flags = .{ .permissions = .executable_file },
    });
    const qsgate = @import("qsgate");
    _ = try qsgate.run(struct {
        fn body(alloc: Allocator, io_arg: std.Io, path: []const u8) !void {
            var check: BanCheck = .{ .env = .{ .path_override = path } };
            defer check.deinit();
            const rules = try check.load(alloc, io_arg, false);
            try std.testing.expectEqual(3, rules.len);
            try std.testing.expect(rules[0].applies("ORG/R", "pkg"));
            try std.testing.expect(!rules[0].applies("org/r", "other"));
            try std.testing.expect(rules[0].blocksPin("abcd"));
            try std.testing.expect(!rules[0].blocksPin("ef01"));
            try std.testing.expect(!rules[1].applies("org/root", "pkg"));
            try std.testing.expect(rules[1].applies("org/root", ""));
            try std.testing.expect(rules[2].applies("org/all", "pkg"));
            try std.testing.expect(rules[2].blocksPin(null));
            check.configured_url = "https://deny.test";
            try std.testing.expectEqual(3, (try check.load(alloc, io_arg, false)).len);
        }
    }.body, .{ io, bin });
    for ([_][]const u8{ "https://busy.test", "https://down.test", "https://qsrv.ai" }) |base| {
        var check: BanCheck = .{ .configured_url = base, .env = .{ .path_override = bin } };
        defer check.deinit();
        try std.testing.expectEqual(0, (try check.load(a, io, std.mem.eql(u8, base, DEFAULT_URL))).len);
        check.configured_url = "https://deny.test";
        try std.testing.expectEqual(0, (try check.load(a, io, false)).len);
    }
    var denied: BanCheck = .{ .configured_url = "https://deny.test", .env = .{ .path_override = bin } };
    defer denied.deinit();
    try std.testing.expectError(error.RegistryRefused, denied.load(a, io, false));
    denied.configured_url = "https://bad.test";
    try std.testing.expectError(error.MalformedResponse, denied.load(a, io, false));
}
