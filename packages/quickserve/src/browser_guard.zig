// SPDX-License-Identifier: Apache-2.0

//! Request `Origin` and `Host` access guard for `quickserve` (`qsrv`).
//!
//! Single owner for:
//! - Parsing and validating `--allow-origin` CLI values at startup (fail-closed).
//! - Enforcing the keyless-only `Host`, `Origin`, and `Sec-Fetch-Site` gate
//!   before request body framing, `/health`, or route dispatch.

const std = @import("std");

/// Maximum number of `--allow-origin` flags accepted on one command line.
/// Each flag value may also contain comma-separated entries.
pub const MAX_ALLOW_ORIGIN_ARGS: usize = 64;

/// Startup warning emitted when `--allow-origin '*'` disables the guard.
pub const WILDCARD_WARNING_LINE: []const u8 =
    "qsrv: warning: browser origin/host guard disabled (--allow-origin *)\n";

pub const Reason = enum {
    missing_host,
    duplicate_host,
    disallowed_host,
    duplicate_origin,
    disallowed_origin,
    disallowed_sec_fetch_site,
};

pub const Decision = union(enum) {
    allow,
    deny: Reason,
};

pub const ParsedHost = union(enum) {
    ip4: [4]u8,
    ip6: [16]u8,
    dns: []const u8,
};

pub const HostPort = struct {
    host: ParsedHost,
    port: ?u16,
};

pub const ParsedOrigin = struct {
    scheme: []const u8,
    host: ParsedHost,
    port: ?u16,
};

pub const AllowEntry = union(enum) {
    wildcard,
    null_origin,
    origin: ParsedOrigin,
    bare_host: []const u8,
};

/// Returns the `403 Forbidden` message for a guard refusal (always names `--allow-origin`).
pub fn denyMessage(reason: Reason) []const u8 {
    return switch (reason) {
        .missing_host => "missing Host header; send a Host header, set an API key (--api-key-file or --api-key), or pass --allow-origin '*'",
        .duplicate_host => "duplicate Host header; set an API key (--api-key-file or --api-key) or pass --allow-origin '*'",
        .disallowed_host => "request Host is not allowed without an API key; pass --allow-origin <host> or set --api-key-file / --api-key",
        .duplicate_origin => "duplicate Origin header; set an API key (--api-key-file or --api-key) or pass --allow-origin '*'",
        .disallowed_origin => "request Origin is not allowed without an API key; pass --allow-origin <origin> or set --api-key-file / --api-key",
        .disallowed_sec_fetch_site => "browser request is not allowed without an API key; pass --allow-origin <origin> or set --api-key-file / --api-key",
    };
}

/// Validates a single `--allow-origin` CLI value (which may contain comma-separated entries).
/// Refuses empty values, empty comma segments, whitespace, paths, trailing slashes, queries,
/// fragments, userinfo, non-literal wildcards (`*.example.test`), invalid ports, non-dotted
/// IPv4 forms, and IPv6 zone IDs.
pub fn validateFlagValue(raw: []const u8) error{InvalidValue}!void {
    if (raw.len == 0) return error.InvalidValue;
    var it = std.mem.splitScalar(u8, raw, ',');
    var count: usize = 0;
    while (it.next()) |item| {
        if (parseAllowEntry(item) == null) return error.InvalidValue;
        count += 1;
    }
    if (count == 0) return error.InvalidValue;
}

/// Returns true if any entry across `allow_origins` is the literal wildcard `"*"`.
pub fn hasWildcard(allow_origins: []const []const u8) bool {
    for (allow_origins) |raw| {
        var it = std.mem.splitScalar(u8, raw, ',');
        while (it.next()) |item| {
            if (std.mem.eql(u8, item, "*")) return true;
        }
    }
    return false;
}

/// Single-owner access gate called from `http_server.zig:handleRequest` immediately after
/// `receiveHead()`, before `takeRequestBody()`, `/health`, and `--api-key`.
///
/// Rule: when `api_key != null`, returns `.allow` (key authentication handles every non-`/health`
/// route before body read). Otherwise, enforces the `Host`, `Origin`, and `Sec-Fetch-Site` rules
/// unless `--allow-origin '*'` is configured.
pub fn checkBrowserAccess(
    req: *std.http.Server.Request,
    api_key: ?[]const u8,
    allow_origins: []const []const u8,
) Decision {
    if (api_key != null) return .allow;

    var host_val: ?[]const u8 = null;
    var host_count: usize = 0;
    var origin_val: ?[]const u8 = null;
    var origin_count: usize = 0;
    var sec_fetch_disallowed = false;

    var it = req.iterateHeaders();
    while (it.next()) |h| {
        if (std.ascii.eqlIgnoreCase(h.name, "host")) {
            host_count += 1;
            if (host_count == 1) host_val = h.value;
        } else if (std.ascii.eqlIgnoreCase(h.name, "origin")) {
            origin_count += 1;
            if (origin_count == 1) origin_val = h.value;
        } else if (std.ascii.eqlIgnoreCase(h.name, "sec-fetch-site")) {
            const val = std.mem.trim(u8, h.value, " \t");
            if (std.ascii.eqlIgnoreCase(val, "cross-site") or std.ascii.eqlIgnoreCase(val, "same-site")) {
                sec_fetch_disallowed = true;
            }
        }
    }

    return evaluateHeaders(.{
        .is_http_1_0 = req.head.version == .@"HTTP/1.0",
        .host_val = host_val,
        .host_count = host_count,
        .origin_val = origin_val,
        .origin_count = origin_count,
        .sec_fetch_disallowed = sec_fetch_disallowed,
    }, allow_origins);
}

pub const HeaderSummary = struct {
    is_http_1_0: bool = false,
    host_val: ?[]const u8 = null,
    host_count: usize = 0,
    origin_val: ?[]const u8 = null,
    origin_count: usize = 0,
    sec_fetch_disallowed: bool = false,
};

/// Pure header evaluator shared by `checkBrowserAccess` and unit tests.
pub fn evaluateHeaders(
    hdrs: HeaderSummary,
    allow_origins: []const []const u8,
) Decision {
    if (hasWildcard(allow_origins)) return .allow;

    if (hdrs.host_count > 1) return .{ .deny = .duplicate_host };
    if (hdrs.host_count == 0) {
        if (!hdrs.is_http_1_0) return .{ .deny = .missing_host };
    } else {
        const parsed = parseHostAndPort(hdrs.host_val.?) orelse return .{ .deny = .disallowed_host };
        switch (parsed.host) {
            .ip4, .ip6 => {},
            .dns => |name| {
                if (!std.ascii.eqlIgnoreCase(name, "localhost") and !isHostAllowed(name, allow_origins)) {
                    return .{ .deny = .disallowed_host };
                }
            },
        }
    }

    if (hdrs.origin_count > 1) return .{ .deny = .duplicate_origin };
    if (hdrs.origin_count == 1) {
        const raw_origin = hdrs.origin_val.?;
        if (std.mem.eql(u8, raw_origin, "null")) {
            if (!isNullOriginAllowed(allow_origins)) return .{ .deny = .disallowed_origin };
        } else {
            const parsed_origin = parseOrigin(raw_origin) orelse return .{ .deny = .disallowed_origin };
            if (!isOriginAllowed(parsed_origin, allow_origins)) return .{ .deny = .disallowed_origin };
        }
    } else if (hdrs.sec_fetch_disallowed) {
        return .{ .deny = .disallowed_sec_fetch_site };
    }

    return .allow;
}

/// Parses one entry of `--allow-origin`: literal `*`, literal `null`, an exact `scheme://host[:port]`
/// origin, or a bare DNS hostname.
pub fn parseAllowEntry(raw: []const u8) ?AllowEntry {
    if (raw.len == 0) return null;
    if (hasControlOrSpace(raw)) return null;
    if (std.mem.eql(u8, raw, "*")) return .wildcard;
    if (std.mem.eql(u8, raw, "null")) return .null_origin;
    if (std.mem.indexOfScalar(u8, raw, '*') != null) return null;

    if (std.mem.indexOf(u8, raw, "://") != null) {
        const origin = parseOrigin(raw) orelse return null;
        return .{ .origin = origin };
    }

    // Bare hostname entry: no scheme, port, brackets, path, query, fragment, or userinfo.
    if (std.mem.indexOfAny(u8, raw, "/?#@:[]") != null) return null;
    if (!isValidDnsHostname(raw)) return null;
    return .{ .bare_host = raw };
}

/// Parses an exact `scheme://host[:port]` origin string with no path, query, fragment, userinfo,
/// whitespace, or trailing dot.
pub fn parseOrigin(raw: []const u8) ?ParsedOrigin {
    if (raw.len == 0 or hasControlOrSpace(raw)) return null;
    const sep = std.mem.indexOf(u8, raw, "://") orelse return null;
    const scheme = raw[0..sep];
    const authority = raw[sep + 3 ..];
    if (!isValidScheme(scheme)) return null;
    if (authority.len == 0) return null;
    if (std.mem.indexOfAny(u8, authority, "/?#@*") != null) return null;

    const hp = parseHostAndPort(authority) orelse return null;
    return .{
        .scheme = scheme,
        .host = hp.host,
        .port = hp.port,
    };
}

/// Parses a `Host` authority value (`host`, `host:port`, `[ipv6]`, or `[ipv6]:port`).
/// Accepts strict 4-octet decimal IPv4 (`std.Io.net.IpAddress.parse`), bracketed IPv6 without
/// `%` zone IDs (`std.Io.net.IpAddress.parse`), or a valid DNS hostname without trailing dot.
pub fn parseHostAndPort(raw: []const u8) ?HostPort {
    if (raw.len == 0 or hasControlOrSpace(raw)) return null;
    if (std.mem.indexOfAny(u8, raw, "/?#@*") != null) return null;

    if (raw[0] == '[') {
        const close_idx = std.mem.indexOfScalar(u8, raw, ']') orelse return null;
        const inside = raw[1..close_idx];
        if (inside.len == 0) return null;
        // Reject IPv6 zone IDs (`[fe80::1%25en0]`, `[fe80::1%en0]`) and stray brackets.
        if (std.mem.indexOfAny(u8, inside, "%[]") != null) return null;
        const ip6 = parseStrictIpv6(inside) orelse return null;

        const rest = raw[close_idx + 1 ..];
        const port: ?u16 = if (rest.len == 0)
            null
        else if (rest[0] == ':')
            parseStrictPort(rest[1..]) orelse return null
        else
            return null;

        return .{ .host = .{ .ip6 = ip6 }, .port = port };
    }

    if (std.mem.indexOfAny(u8, raw, "[]") != null) return null;

    var host_part: []const u8 = raw;
    var port: ?u16 = null;
    if (std.mem.indexOfScalar(u8, raw, ':')) |colon| {
        // Reject multiple colons (unbracketed IPv6 or malformed host:port).
        if (std.mem.indexOfScalarPos(u8, raw, colon + 1, ':') != null) return null;
        host_part = raw[0..colon];
        port = parseStrictPort(raw[colon + 1 ..]) orelse return null;
    }

    if (host_part.len == 0) return null;
    if (parseStrictIpv4(host_part)) |ip4| {
        return .{ .host = .{ .ip4 = ip4 }, .port = port };
    }
    if (isValidDnsHostname(host_part)) {
        return .{ .host = .{ .dns = host_part }, .port = port };
    }
    return null;
}

fn hasControlOrSpace(s: []const u8) bool {
    for (s) |c| {
        if (c <= 0x20 or c >= 0x7f) return true;
    }
    return false;
}

fn isValidScheme(s: []const u8) bool {
    if (s.len == 0 or !std.ascii.isAlphabetic(s[0])) return false;
    for (s[1..]) |c| {
        if (!std.ascii.isAlphanumeric(c) and c != '+' and c != '-' and c != '.') return false;
    }
    return true;
}

fn parseStrictPort(s: []const u8) ?u16 {
    if (s.len == 0 or s.len > 5) return null;
    if (s[0] == '0') return null;
    for (s) |c| {
        if (!std.ascii.isDigit(c)) return null;
    }
    const p = std.fmt.parseInt(u16, s, 10) catch return null;
    if (p == 0) return null;
    return p;
}

/// Strict 4-octet decimal dotted-quad IPv4 parser backed by `std.Io.net.IpAddress.parse`.
/// Rejects integer (`2130706433`), hex (`0x7f.1`), shorthand (`127.1`), and leading-zero octets.
fn parseStrictIpv4(s: []const u8) ?[4]u8 {
    var octets: usize = 0;
    var it = std.mem.splitScalar(u8, s, '.');
    while (it.next()) |label| {
        if (label.len == 0 or label.len > 3) return null;
        if (label.len > 1 and label[0] == '0') return null;
        for (label) |c| {
            if (!std.ascii.isDigit(c)) return null;
        }
        octets += 1;
    }
    if (octets != 4) return null;
    const addr = std.Io.net.IpAddress.parse(s, 0) catch return null;
    return switch (addr) {
        .ip4 => |a| a.bytes,
        .ip6 => null,
    };
}

/// Strict IPv6 parser backed by `std.Io.net.IpAddress.parse` (caller has already stripped `[...]`
/// and rejected `%` zone IDs).
fn parseStrictIpv6(inside: []const u8) ?[16]u8 {
    if (std.mem.indexOfScalar(u8, inside, ':') == null) return null;
    const addr = std.Io.net.IpAddress.parse(inside, 0) catch return null;
    return switch (addr) {
        .ip6 => |a| a.bytes,
        .ip4 => null,
    };
}

/// Strict RFC 1123 / WHATWG DNS hostname validator:
/// - No trailing dot (`localhost.` refused), no empty labels (`..`), max 253 bytes.
/// - Labels of 1..63 ASCII `[A-Za-z0-9-]`, never starting or ending with `-`.
/// - Final label must not be all-numeric (refuses non-dotted IPv4 forms like `2130706433` or `0x7f.1`).
fn isValidDnsHostname(s: []const u8) bool {
    if (s.len == 0 or s.len > 253) return false;
    if (s[0] == '.' or s[s.len - 1] == '.') return false;

    var last_label: []const u8 = "";
    var it = std.mem.splitScalar(u8, s, '.');
    while (it.next()) |label| {
        if (label.len == 0 or label.len > 63) return false;
        if (label[0] == '-' or label[label.len - 1] == '-') return false;
        for (label) |c| {
            if (!std.ascii.isAlphanumeric(c) and c != '-') return false;
        }
        last_label = label;
    }

    var all_digits = true;
    for (last_label) |c| {
        if (!std.ascii.isDigit(c)) {
            all_digits = false;
            break;
        }
    }
    return !all_digits;
}

fn effectivePort(scheme: []const u8, port: ?u16) ?u16 {
    if (port) |p| return p;
    if (std.ascii.eqlIgnoreCase(scheme, "http")) return 80;
    if (std.ascii.eqlIgnoreCase(scheme, "https")) return 443;
    return null;
}

fn hostsEqual(a: ParsedHost, b: ParsedHost) bool {
    return switch (a) {
        .ip4 => |av| switch (b) {
            .ip4 => |bv| std.mem.eql(u8, &av, &bv),
            else => false,
        },
        .ip6 => |av| switch (b) {
            .ip6 => |bv| std.mem.eql(u8, &av, &bv),
            else => false,
        },
        .dns => |av| switch (b) {
            .dns => |bv| std.ascii.eqlIgnoreCase(av, bv),
            else => false,
        },
    };
}

fn originsEqual(a: ParsedOrigin, b: ParsedOrigin) bool {
    if (!std.ascii.eqlIgnoreCase(a.scheme, b.scheme)) return false;
    if (!hostsEqual(a.host, b.host)) return false;
    return effectivePort(a.scheme, a.port) == effectivePort(b.scheme, b.port);
}

fn isNullOriginAllowed(allow_origins: []const []const u8) bool {
    for (allow_origins) |raw| {
        var it = std.mem.splitScalar(u8, raw, ',');
        while (it.next()) |item| {
            if (std.mem.eql(u8, item, "null")) return true;
        }
    }
    return false;
}

fn isHostAllowed(host_dns: []const u8, allow_origins: []const []const u8) bool {
    for (allow_origins) |raw| {
        var it = std.mem.splitScalar(u8, raw, ',');
        while (it.next()) |item| {
            const entry = parseAllowEntry(item) orelse continue;
            switch (entry) {
                .bare_host => |h| if (std.ascii.eqlIgnoreCase(host_dns, h)) return true,
                .origin => |o| switch (o.host) {
                    .dns => |h| if (std.ascii.eqlIgnoreCase(host_dns, h)) return true,
                    else => {},
                },
                .null_origin, .wildcard => {},
            }
        }
    }
    return false;
}

fn isOriginAllowed(origin: ParsedOrigin, allow_origins: []const []const u8) bool {
    for (allow_origins) |raw| {
        var it = std.mem.splitScalar(u8, raw, ',');
        while (it.next()) |item| {
            const entry = parseAllowEntry(item) orelse continue;
            switch (entry) {
                .origin => |allowed| if (originsEqual(origin, allowed)) return true,
                .bare_host, .null_origin, .wildcard => {},
            }
        }
    }
    return false;
}
