// SPDX-License-Identifier: Apache-2.0
//! Single owner of the accountless QuickSilver Registry (`qsrv.ai`) HTTP + SSHSIG client (#1997).
//!
//! Security & protocol invariants:
//! - Canonical host is `https://qsrv.ai` (`https://qslv.ai` normalizes locally to `https://qsrv.ai`).
//! - Uses `tools.Purpose.registry_api` which omits `curl -L`: signed requests NEVER follow arbitrary
//!   HTTP 3xx redirects.
//! - Every challenge response from `POST /api/challenge` is strictly validated against local intent
//!   (origin, org, action, signer fingerprint, target/repo/key/alias/description, nonce, expiry, and
//!   message integrity) BEFORE signing a single byte. Server-supplied `command` fields are NEVER run.
//! - Registry challenges are signed locally over exact `message` bytes (no trailing newline added)
//!   with OpenSSH SSHSIG namespace `qsrv.ai-registry-v1`, strictly separate from release signatures
//!   (`qpk-release` in `trust.zig`).
//! - Registry membership controls listings on `qsrv.ai` only; this module NEVER reads or writes
//!   consumer trust (`allowed_signers`) or confers GitHub access.

const std = @import("std");
const fsopen = @import("fsopen");
const qsgate = @import("qsgate");
const qsyaml = @import("qsyaml");
const store = @import("store.zig");
const tools = @import("tools.zig");
const trust = @import("trust.zig");

const Allocator = std.mem.Allocator;

pub const DEFAULT_REGISTRY_URL: []const u8 = "https://qsrv.ai";
pub const REGISTRY_ALIAS_HOST: []const u8 = "qslv.ai";
pub const REGISTRY_SIGN_NAMESPACE: []const u8 = "qsrv.ai-registry-v1";

pub const Error = error{
    OutOfMemory,
    InvalidRegistryUrl,
    InvalidOrgName,
    InvalidRepoSlug,
    InvalidAlias,
    InvalidSshKey,
    RedirectRefused,
    HttpFailed,
    MalformedResponse,
    OrgNotFound,
    PrincipalNotFound,
    AmbiguousAlias,
    UnauthorizedRole,
    ChallengeMismatch,
    ChallengeExpired,
    ChallengeReplayed,
    StaleRevision,
    Conflict,
    SshKeygenNotFound,
    SshKeygenFailed,
    IoFailed,
};

pub const Role = enum {
    owner,
    admin,
    member,

    pub fn parse(raw: []const u8) ?Role {
        if (std.ascii.eqlIgnoreCase(raw, "owner")) return .owner;
        if (std.ascii.eqlIgnoreCase(raw, "admin")) return .admin;
        if (std.ascii.eqlIgnoreCase(raw, "member")) return .member;
        return null;
    }

    pub fn label(self: Role) []const u8 {
        return switch (self) {
            .owner => "owner",
            .admin => "admin",
            .member => "member",
        };
    }

    pub fn canAddRepo(self: Role) bool {
        return switch (self) {
            .owner, .admin, .member => true,
        };
    }

    pub fn canRemoveRepo(self: Role) bool {
        return switch (self) {
            .owner, .admin => true,
            .member => false,
        };
    }

    pub fn canDescribe(self: Role) bool {
        return switch (self) {
            .owner, .admin => true,
            .member => false,
        };
    }

    pub fn canInvite(self: Role) bool {
        return switch (self) {
            .owner, .admin => true,
            .member => false,
        };
    }

    pub fn canRevokeRole(self: Role, target_role: Role) bool {
        return switch (self) {
            .owner => target_role != .owner,
            .admin => target_role == .member,
            .member => false,
        };
    }

    pub fn canManageAdmins(self: Role) bool {
        return self == .owner;
    }
};

pub const Action = enum {
    register,
    add,
    remove,
    invite,
    promote,
    demote,
    revoke,
    transfer,
    rotate,
    alias,
    describe,

    pub fn name(self: Action) []const u8 {
        return switch (self) {
            .register => "register",
            .add => "add",
            .remove => "remove",
            .invite => "invite",
            .promote => "promote",
            .demote => "demote",
            .revoke => "revoke",
            .transfer => "transfer",
            .rotate => "rotate",
            .alias => "alias",
            .describe => "describe",
        };
    }

    pub fn parse(raw: []const u8) ?Action {
        if (std.mem.eql(u8, raw, "register")) return .register;
        if (std.mem.eql(u8, raw, "add")) return .add;
        if (std.mem.eql(u8, raw, "remove")) return .remove;
        if (std.mem.eql(u8, raw, "invite")) return .invite;
        if (std.mem.eql(u8, raw, "promote")) return .promote;
        if (std.mem.eql(u8, raw, "demote")) return .demote;
        if (std.mem.eql(u8, raw, "revoke")) return .revoke;
        if (std.mem.eql(u8, raw, "transfer")) return .transfer;
        if (std.mem.eql(u8, raw, "rotate")) return .rotate;
        if (std.mem.eql(u8, raw, "alias")) return .alias;
        if (std.mem.eql(u8, raw, "describe")) return .describe;
        return null;
    }
};

pub const Principal = struct {
    key: []u8,
    fingerprint: []u8,
    role: Role,
    alias: ?[]u8 = null,

    pub fn deinit(self: *Principal, a: Allocator) void {
        a.free(self.key);
        a.free(self.fingerprint);
        if (self.alias) |al| a.free(al);
        self.* = undefined;
    }
};

pub const OrgInfo = struct {
    id: []u8,
    description: ?[]u8 = null,
    revision: ?[]u8 = null,
    repos: [][]u8 = &.{},
    principals: []Principal = &.{},

    pub fn deinit(self: *OrgInfo, a: Allocator) void {
        a.free(self.id);
        if (self.description) |d| a.free(d);
        if (self.revision) |r| a.free(r);
        for (self.repos) |repo| a.free(repo);
        a.free(self.repos);
        for (self.principals) |*p| p.deinit(a);
        a.free(self.principals);
        self.* = undefined;
    }

    pub fn hasRepo(self: *const OrgInfo, repo_slug: []const u8) bool {
        for (self.repos) |r| {
            if (std.ascii.eqlIgnoreCase(r, repo_slug)) return true;
        }
        return false;
    }

    pub fn findPrincipalByFingerprint(self: *const OrgInfo, fp: []const u8) ?*const Principal {
        for (self.principals) |*p| {
            if (std.mem.eql(u8, p.fingerprint, fp)) return p;
        }
        return null;
    }
};

pub const AuditEvent = struct {
    timestamp: []u8,
    action: []u8,
    actor: []u8,
    target: ?[]u8 = null,
    repo: ?[]u8 = null,
    alias: ?[]u8 = null,
    role: ?[]u8 = null,
    detail: ?[]u8 = null,

    pub fn deinit(self: *AuditEvent, a: Allocator) void {
        a.free(self.timestamp);
        a.free(self.action);
        a.free(self.actor);
        if (self.target) |t| a.free(t);
        if (self.repo) |r| a.free(r);
        if (self.alias) |al| a.free(al);
        if (self.role) |ro| a.free(ro);
        if (self.detail) |d| a.free(d);
        self.* = undefined;
    }
};

pub const ActionIntent = struct {
    org: []const u8,
    action: Action,
    actor_fingerprint: []const u8,
    repo: ?[]const u8 = null,
    public_key: ?[]const u8 = null,
    expected_new_fingerprint: ?[]const u8 = null,
    target_fingerprint: ?[]const u8 = null,
    alias: ?[]const u8 = null,
    clear_alias: bool = false,
    description: ?[]const u8 = null,
    revision: ?[]const u8 = null,
};

pub const ChallengeResponse = struct {
    nonce: []u8,
    message: []u8,
    origin: []u8,
    org: []u8,
    action: []u8,
    actor: []u8,
    repo: ?[]u8 = null,
    target: ?[]u8 = null,
    public_key: ?[]u8 = null,
    replacement_fingerprint: ?[]u8 = null,
    alias: ?[]u8 = null,
    description: ?[]u8 = null,
    revision: ?[]u8 = null,
    expires_at_epoch_sec: i64,

    pub fn deinit(self: *ChallengeResponse, a: Allocator) void {
        a.free(self.nonce);
        a.free(self.message);
        a.free(self.origin);
        a.free(self.org);
        a.free(self.action);
        a.free(self.actor);
        if (self.repo) |r| a.free(r);
        if (self.target) |t| a.free(t);
        if (self.public_key) |pk| a.free(pk);
        if (self.replacement_fingerprint) |rf| a.free(rf);
        if (self.alias) |al| a.free(al);
        if (self.description) |d| a.free(d);
        if (self.revision) |rev| a.free(rev);
        self.* = undefined;
    }
};

pub const ConfirmResult = struct {
    ok: bool,
    org: ?[]u8 = null,
    action: ?[]u8 = null,
    revision: ?[]u8 = null,
    message: ?[]u8 = null,
    nonce: []u8,

    pub fn deinit(self: *ConfirmResult, a: Allocator) void {
        if (self.org) |o| a.free(o);
        if (self.action) |act| a.free(act);
        if (self.revision) |r| a.free(r);
        if (self.message) |m| a.free(m);
        a.free(self.nonce);
        self.* = undefined;
    }
};

pub const HttpResponse = struct {
    status_code: u16,
    body: []u8,
    location: ?[]u8 = null,

    pub fn deinit(self: *HttpResponse, a: Allocator) void {
        a.free(self.body);
        if (self.location) |l| a.free(l);
        self.* = undefined;
    }
};

pub fn freeOrgs(a: Allocator, orgs: []OrgInfo) void {
    for (orgs) |*o| o.deinit(a);
    a.free(orgs);
}

pub fn freeHistory(a: Allocator, events: []AuditEvent) void {
    for (events) |*e| e.deinit(a);
    a.free(events);
}

pub fn validateOrgName(org: []const u8) Error!void {
    if (org.len == 0 or org.len > 64) return error.InvalidOrgName;
    if (org[0] == '-' or org[org.len - 1] == '-' or org[0] == '.') return error.InvalidOrgName;
    for (org) |c| {
        const ok = (c >= 'a' and c <= 'z') or
            (c >= 'A' and c <= 'Z') or
            (c >= '0' and c <= '9') or
            c == '-' or c == '_' or c == '.';
        if (!ok) return error.InvalidOrgName;
    }
    if (std.mem.indexOf(u8, org, "..") != null) return error.InvalidOrgName;
}

pub fn validateRepoSlug(repo: []const u8) Error!struct { owner: []const u8, name: []const u8 } {
    const slash = std.mem.indexOfScalar(u8, repo, '/') orelse return error.InvalidRepoSlug;
    if (std.mem.indexOfScalarPos(u8, repo, slash + 1, '/') != null) return error.InvalidRepoSlug;
    const owner = repo[0..slash];
    const name = repo[slash + 1 ..];
    validateOrgName(owner) catch return error.InvalidRepoSlug;
    if (name.len == 0 or name.len > 100 or name[0] == '.') return error.InvalidRepoSlug;
    if (std.mem.indexOf(u8, name, "..") != null) return error.InvalidRepoSlug;
    for (name) |c| {
        const ok = (c >= 'a' and c <= 'z') or
            (c >= 'A' and c <= 'Z') or
            (c >= '0' and c <= '9') or
            c == '-' or c == '_' or c == '.';
        if (!ok) return error.InvalidRepoSlug;
    }
    return .{ .owner = owner, .name = name };
}

pub fn validateAlias(alias_str: []const u8) Error!void {
    if (alias_str.len == 0 or alias_str.len > 64) return error.InvalidAlias;
    if (std.mem.startsWith(u8, alias_str, "SHA256:")) return error.InvalidAlias;
    for (alias_str) |c| {
        if (c < 0x21 or c == 0x7f) return error.InvalidAlias;
        if (c == '/' or c == '\\' or c == ':' or c == '*' or c == '?') return error.InvalidAlias;
    }
}

/// Normalizes a registry base URL:
/// - Unset/empty -> `https://qsrv.ai`.
/// - `https://qslv.ai` (with optional trailing `/`) -> canonical `https://qsrv.ai`.
/// - Refuses insecure non-loopback `http://`, userinfo (`@`), query/fragment, or path suffixes.
pub fn normalizeRegistryBaseUrlAlloc(a: Allocator, raw_opt: ?[]const u8) Error![]u8 {
    const raw_in = raw_opt orelse DEFAULT_REGISTRY_URL;
    const trimmed = std.mem.trimEnd(u8, std.mem.trim(u8, raw_in, " \t\r\n"), "/");
    if (trimmed.len == 0) return try a.dupe(u8, DEFAULT_REGISTRY_URL);

    _ = tools.classifyCurlUrl(trimmed) catch return error.InvalidRegistryUrl;
    if (std.mem.indexOfAny(u8, trimmed, "@?# \t\r\n") != null) return error.InvalidRegistryUrl;

    const scheme_sep = std.mem.indexOf(u8, trimmed, "://") orelse return error.InvalidRegistryUrl;
    const scheme = trimmed[0..scheme_sep];
    const rest = trimmed[scheme_sep + 3 ..];
    if (rest.len == 0 or std.mem.indexOfScalar(u8, rest, '/') != null) return error.InvalidRegistryUrl;

    // Normalize canonical host casing and rewrite the `qslv.ai` alias directly to `qsrv.ai`.
    var host_lower = try a.alloc(u8, rest.len);
    defer a.free(host_lower);
    for (rest, 0..) |c, i| host_lower[i] = std.ascii.toLower(c);

    if (std.mem.eql(u8, scheme, "https") and
        (std.mem.eql(u8, host_lower, REGISTRY_ALIAS_HOST) or std.mem.eql(u8, host_lower, "www.qslv.ai")))
    {
        return try a.dupe(u8, DEFAULT_REGISTRY_URL);
    }
    return try std.fmt.allocPrint(a, "{s}://{s}", .{ scheme, host_lower });
}

/// Parses an HTTP response captured via `curl -i --suppress-connect-headers` (without `-L`).
pub fn parseHttpResponseAlloc(a: Allocator, raw: []const u8) Error!HttpResponse {
    const sep_crlf = std.mem.indexOf(u8, raw, "\r\n\r\n");
    const sep_lf = std.mem.indexOf(u8, raw, "\n\n");
    const header_end, const body_start = blk_sep: {
        if (sep_crlf != null and (sep_lf == null or sep_crlf.? < sep_lf.?)) {
            break :blk_sep .{ sep_crlf.?, sep_crlf.? + 4 };
        }
        if (sep_lf) |s| break :blk_sep .{ s, s + 2 };
        return error.MalformedResponse;
    };
    const header_block = raw[0..header_end];
    const body_slice = raw[body_start..];

    var lines = std.mem.splitScalar(u8, header_block, '\n');
    const status_line_raw = lines.next() orelse return error.MalformedResponse;
    const status_line = std.mem.trimEnd(u8, status_line_raw, "\r");
    if (!std.mem.startsWith(u8, status_line, "HTTP/")) return error.MalformedResponse;
    const sp1 = std.mem.indexOfScalar(u8, status_line, ' ') orelse return error.MalformedResponse;
    const after_sp = std.mem.trimStart(u8, status_line[sp1 + 1 ..], " ");
    if (after_sp.len < 3) return error.MalformedResponse;
    const code = std.fmt.parseInt(u16, after_sp[0..3], 10) catch return error.MalformedResponse;

    var location: ?[]u8 = null;
    errdefer if (location) |l| a.free(l);
    while (lines.next()) |line_raw| {
        const line = std.mem.trimEnd(u8, line_raw, "\r");
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const hname = std.mem.trim(u8, line[0..colon], " \t");
        if (std.ascii.eqlIgnoreCase(hname, "location")) {
            const hval = std.mem.trim(u8, line[colon + 1 ..], " \t");
            if (location) |old| a.free(old);
            location = try a.dupe(u8, hval);
        }
    }

    const body = try a.dupe(u8, body_slice);
    return .{
        .status_code = code,
        .body = body,
        .location = location,
    };
}

fn registryHttpCall(
    a: Allocator,
    io: std.Io,
    url: []const u8,
    post_body: ?[]const u8,
    tool_env: tools.EnvLookup,
) Error!HttpResponse {
    var res = tools.run(a, io, .registry_api, .{
        .url = url,
        .http_post = post_body != null,
        .stdin_data = post_body,
        .env_lookup = tool_env,
    }) catch |err| switch (err) {
        tools.Error.OutOfMemory => return error.OutOfMemory,
        tools.Error.InsecureUrl => return error.InvalidRegistryUrl,
        else => return error.HttpFailed,
    };
    defer res.deinit(a);
    if (res.status != .exited or res.status.exited != 0) {
        const msg = std.mem.trim(u8, res.stderr, " \t\r\n");
        if (msg.len > 0) {
            std.debug.print("qpk registry: HTTP request failed: {s}\n", .{msg});
        }
        return error.HttpFailed;
    }

    var resp = try parseHttpResponseAlloc(a, res.stdout);
    errdefer resp.deinit(a);

    // Signed/API registry requests MUST NEVER follow arbitrary HTTP redirects.
    if (resp.status_code >= 300 and resp.status_code < 400) {
        std.debug.print(
            "qpk registry: refusing HTTP {d} redirect from '{s}' to '{s}' (never forward signed requests to redirects)\n",
            .{ resp.status_code, url, resp.location orelse "<unknown>" },
        );
        return error.RedirectRefused;
    }
    return resp;
}

fn jsonStringOpt(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .string => |s| s,
        else => null,
    };
}

fn jsonStringOrIntAlloc(a: Allocator, obj: std.json.ObjectMap, key: []const u8) Allocator.Error!?[]u8 {
    const val = obj.get(key) orelse return null;
    return switch (val) {
        .string => |s| try a.dupe(u8, s),
        .integer => |n| try std.fmt.allocPrint(a, "{d}", .{n}),
        .null => null,
        else => null,
    };
}

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

const ServerErrorFields = struct {
    code: []u8,
    msg: []u8,

    fn deinit(self: *ServerErrorFields, a: Allocator) void {
        a.free(self.code);
        a.free(self.msg);
    }
};

fn extractServerErrorFields(alloc: Allocator, body: []const u8) Error!ServerErrorFields {
    var parsed = qsyaml.json.parseFromSlice(std.json.Value, alloc, body, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.MalformedResponse,
    };
    defer parsed.deinit();
    if (parsed.value != .object) return error.MalformedResponse;
    const obj = parsed.value.object;
    const err_code = try alloc.dupe(u8, jsonStringOpt(obj, "code") orelse "");
    errdefer alloc.free(err_code);
    const err_msg = try alloc.dupe(u8, jsonStringOpt(obj, "error") orelse jsonStringOpt(obj, "message") orelse "");
    return .{ .code = err_code, .msg = err_msg };
}

fn classifyServerStatus(prefix: []const u8, status: u16, err_code: []const u8, err_msg: []const u8) Error {
    if (err_code.len > 0) {
        std.debug.print("{s}: server returned HTTP {d} ({s}): {s}\n", .{ prefix, status, err_code, err_msg });
    } else if (err_msg.len > 0) {
        std.debug.print("{s}: server returned HTTP {d}: {s}\n", .{ prefix, status, err_msg });
    } else {
        std.debug.print("{s}: server returned HTTP {d}\n", .{ prefix, status });
    }

    if (std.ascii.eqlIgnoreCase(err_code, "challenge_expired") or
        std.ascii.eqlIgnoreCase(err_code, "expired") or
        status == 410 or
        containsIgnoreCase(err_msg, "expired"))
    {
        return error.ChallengeExpired;
    }
    if (std.ascii.eqlIgnoreCase(err_code, "challenge_replayed") or
        std.ascii.eqlIgnoreCase(err_code, "replayed") or
        containsIgnoreCase(err_msg, "replay") or
        containsIgnoreCase(err_msg, "already used"))
    {
        return error.ChallengeReplayed;
    }
    if (std.ascii.eqlIgnoreCase(err_code, "stale_revision") or
        containsIgnoreCase(err_msg, "stale") or
        containsIgnoreCase(err_msg, "revision"))
    {
        return error.StaleRevision;
    }
    if (status == 401 or status == 403) return error.UnauthorizedRole;
    if (status == 404) return error.OrgNotFound;
    if (status == 409) return error.Conflict;
    return error.HttpFailed;
}

fn reportServerError(prefix: []const u8, status: u16, body: []const u8) Error {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    var fields = extractServerErrorFields(arena.allocator(), body) catch {
        return classifyServerStatus(prefix, status, "", std.mem.trim(u8, body, " \t\r\n"));
    };
    defer fields.deinit(arena.allocator());
    const msg = if (fields.msg.len > 0) fields.msg else std.mem.trim(u8, body, " \t\r\n");
    return classifyServerStatus(prefix, status, fields.code, msg);
}

fn parseOrgObject(a: Allocator, val: std.json.Value) Error!OrgInfo {
    if (val != .object) return error.MalformedResponse;
    const obj = val.object;
    const id_s = jsonStringOpt(obj, "_id") orelse jsonStringOpt(obj, "org") orelse return error.MalformedResponse;
    if (id_s.len == 0) return error.MalformedResponse;

    const id_d = try a.dupe(u8, id_s);
    errdefer a.free(id_d);
    const desc_d: ?[]u8 = if (jsonStringOpt(obj, "description")) |d| try a.dupe(u8, d) else null;
    errdefer if (desc_d) |d| a.free(d);
    const rev_d = try jsonStringOrIntAlloc(a, obj, "revision");
    errdefer if (rev_d) |r| a.free(r);

    var repos_list: std.ArrayListUnmanaged([]u8) = .empty;
    errdefer {
        for (repos_list.items) |r| a.free(r);
        repos_list.deinit(a);
    }
    if (obj.get("repos")) |repos_v| {
        if (repos_v != .array) return error.MalformedResponse;
        for (repos_v.array.items) |item| {
            try repos_list.ensureUnusedCapacity(a, 1);
            switch (item) {
                .string => |rs| repos_list.appendAssumeCapacity(try a.dupe(u8, rs)),
                .object => |robj| {
                    const rs = jsonStringOpt(robj, "repo") orelse jsonStringOpt(robj, "name") orelse return error.MalformedResponse;
                    repos_list.appendAssumeCapacity(try a.dupe(u8, rs));
                },
                else => return error.MalformedResponse,
            }
        }
    }

    var principals_list: std.ArrayListUnmanaged(Principal) = .empty;
    errdefer {
        for (principals_list.items) |*p| p.deinit(a);
        principals_list.deinit(a);
    }
    if (obj.get("principals")) |pr_v| {
        if (pr_v != .array) return error.MalformedResponse;
        for (pr_v.array.items) |item| {
            if (item != .object) return error.MalformedResponse;
            const pobj = item.object;
            const key_s = jsonStringOpt(pobj, "key") orelse jsonStringOpt(pobj, "publicKey") orelse return error.MalformedResponse;
            const fp_s = jsonStringOpt(pobj, "fingerprint") orelse return error.MalformedResponse;
            const role_s = jsonStringOpt(pobj, "role") orelse return error.MalformedResponse;
            const role = Role.parse(role_s) orelse return error.MalformedResponse;
            if (!trust.isValidSshSha256Fingerprint(fp_s)) return error.MalformedResponse;
            try principals_list.ensureUnusedCapacity(a, 1);
            const key_d = try a.dupe(u8, key_s);
            errdefer a.free(key_d);
            const fp_d = try a.dupe(u8, fp_s);
            errdefer a.free(fp_d);
            const alias_d: ?[]u8 = if (jsonStringOpt(pobj, "alias")) |al|
                (if (al.len > 0) try a.dupe(u8, al) else null)
            else
                null;
            principals_list.appendAssumeCapacity(.{
                .key = key_d,
                .fingerprint = fp_d,
                .role = role,
                .alias = alias_d,
            });
        }
    }

    const repos_owned = try repos_list.toOwnedSlice(a);
    errdefer {
        for (repos_owned) |r| a.free(r);
        a.free(repos_owned);
    }
    const principals_owned = try principals_list.toOwnedSlice(a);
    return .{
        .id = id_d,
        .description = desc_d,
        .revision = rev_d,
        .repos = repos_owned,
        .principals = principals_owned,
    };
}

/// Fetches all organizations from `GET /api/orgs`.
pub fn fetchOrgs(
    a: Allocator,
    io: std.Io,
    base_url: []const u8,
    tool_env: tools.EnvLookup,
) Error![]OrgInfo {
    const url = try std.fmt.allocPrint(a, "{s}/api/orgs", .{base_url});
    defer a.free(url);
    var resp = try registryHttpCall(a, io, url, null, tool_env);
    defer resp.deinit(a);
    if (resp.status_code != 200) {
        return reportServerError("qpk registry orgs", resp.status_code, resp.body);
    }

    var parsed = qsyaml.json.parseFromSlice(std.json.Value, a, resp.body, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.MalformedResponse,
    };
    defer parsed.deinit();

    const items: []const std.json.Value = switch (parsed.value) {
        .array => |arr| arr.items,
        .object => |obj| blk_arr: {
            const inner = obj.get("orgs") orelse obj.get("organizations") orelse return error.MalformedResponse;
            if (inner != .array) return error.MalformedResponse;
            break :blk_arr inner.array.items;
        },
        else => return error.MalformedResponse,
    };

    var out: std.ArrayListUnmanaged(OrgInfo) = .empty;
    errdefer {
        for (out.items) |*o| o.deinit(a);
        out.deinit(a);
    }
    for (items) |item| {
        var org = try parseOrgObject(a, item);
        errdefer org.deinit(a);
        try out.append(a, org);
    }
    return try out.toOwnedSlice(a);
}

/// Finds a single organization by name (case-insensitive) via `GET /api/orgs`.
pub fn fetchOrg(
    a: Allocator,
    io: std.Io,
    base_url: []const u8,
    org_name: []const u8,
    tool_env: tools.EnvLookup,
) Error!OrgInfo {
    try validateOrgName(org_name);
    const orgs = try fetchOrgs(a, io, base_url, tool_env);
    defer freeOrgs(a, orgs);

    for (orgs) |o| {
        if (std.ascii.eqlIgnoreCase(o.id, org_name)) {
            return try cloneOrgInfo(a, &o);
        }
    }
    return error.OrgNotFound;
}

fn cloneOrgInfo(a: Allocator, src: *const OrgInfo) Allocator.Error!OrgInfo {
    const id_d = try a.dupe(u8, src.id);
    errdefer a.free(id_d);
    const desc_d: ?[]u8 = if (src.description) |d| try a.dupe(u8, d) else null;
    errdefer if (desc_d) |d| a.free(d);
    const rev_d: ?[]u8 = if (src.revision) |r| try a.dupe(u8, r) else null;
    errdefer if (rev_d) |r| a.free(r);

    var repos_d = try a.alloc([]u8, src.repos.len);
    var repos_init: usize = 0;
    errdefer {
        for (repos_d[0..repos_init]) |r| a.free(r);
        a.free(repos_d);
    }
    for (src.repos, 0..) |r, i| {
        repos_d[i] = try a.dupe(u8, r);
        repos_init += 1;
    }

    var principals_d = try a.alloc(Principal, src.principals.len);
    var p_init: usize = 0;
    errdefer {
        for (principals_d[0..p_init]) |*p| p.deinit(a);
        a.free(principals_d);
    }
    for (src.principals, 0..) |p, i| {
        const kd = try a.dupe(u8, p.key);
        errdefer a.free(kd);
        const fpd = try a.dupe(u8, p.fingerprint);
        errdefer a.free(fpd);
        const ald: ?[]u8 = if (p.alias) |al| try a.dupe(u8, al) else null;
        principals_d[i] = .{ .key = kd, .fingerprint = fpd, .role = p.role, .alias = ald };
        p_init += 1;
    }

    return .{
        .id = id_d,
        .description = desc_d,
        .revision = rev_d,
        .repos = repos_d,
        .principals = principals_d,
    };
}

/// Fetches recent audit events from `GET /api/orgs/{org}/history`.
pub fn fetchOrgHistory(
    a: Allocator,
    io: std.Io,
    base_url: []const u8,
    org_name: []const u8,
    tool_env: tools.EnvLookup,
) Error![]AuditEvent {
    try validateOrgName(org_name);
    const url = try std.fmt.allocPrint(a, "{s}/api/orgs/{s}/history", .{ base_url, org_name });
    defer a.free(url);
    var resp = try registryHttpCall(a, io, url, null, tool_env);
    defer resp.deinit(a);
    if (resp.status_code != 200) {
        return reportServerError("qpk registry history", resp.status_code, resp.body);
    }

    var parsed = qsyaml.json.parseFromSlice(std.json.Value, a, resp.body, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.MalformedResponse,
    };
    defer parsed.deinit();

    const items: []const std.json.Value = switch (parsed.value) {
        .array => |arr| arr.items,
        .object => |obj| blk_arr: {
            const inner = obj.get("events") orelse obj.get("history") orelse return error.MalformedResponse;
            if (inner != .array) return error.MalformedResponse;
            break :blk_arr inner.array.items;
        },
        else => return error.MalformedResponse,
    };

    var out: std.ArrayListUnmanaged(AuditEvent) = .empty;
    errdefer {
        for (out.items) |*e| e.deinit(a);
        out.deinit(a);
    }
    for (items) |item| {
        if (item != .object) return error.MalformedResponse;
        const obj = item.object;
        const ts_s = jsonStringOpt(obj, "timestamp") orelse jsonStringOpt(obj, "createdAt") orelse "";
        const act_s = jsonStringOpt(obj, "action") orelse return error.MalformedResponse;
        const actor_s = jsonStringOpt(obj, "actor") orelse jsonStringOpt(obj, "signer") orelse "";

        try out.ensureUnusedCapacity(a, 1);
        const ts_d = try a.dupe(u8, ts_s);
        errdefer a.free(ts_d);
        const act_d = try a.dupe(u8, act_s);
        errdefer a.free(act_d);
        const actor_d = try a.dupe(u8, actor_s);
        errdefer a.free(actor_d);
        const target_d: ?[]u8 = if (jsonStringOpt(obj, "target")) |t| try a.dupe(u8, t) else null;
        errdefer if (target_d) |t| a.free(t);
        const repo_d: ?[]u8 = if (jsonStringOpt(obj, "repo")) |r| try a.dupe(u8, r) else null;
        errdefer if (repo_d) |r| a.free(r);
        const alias_d: ?[]u8 = if (jsonStringOpt(obj, "alias")) |al| try a.dupe(u8, al) else null;
        errdefer if (alias_d) |al| a.free(al);
        const role_d: ?[]u8 = if (jsonStringOpt(obj, "role")) |ro| try a.dupe(u8, ro) else null;
        errdefer if (role_d) |ro| a.free(ro);
        const detail_d: ?[]u8 = if (jsonStringOpt(obj, "detail")) |d| try a.dupe(u8, d) else null;

        out.appendAssumeCapacity(.{
            .timestamp = ts_d,
            .action = act_d,
            .actor = actor_d,
            .target = target_d,
            .repo = repo_d,
            .alias = alias_d,
            .role = role_d,
            .detail = detail_d,
        });
    }
    return try out.toOwnedSlice(a);
}

/// Resolves a principal within `org` by exact `SHA256:...` fingerprint or case-insensitive alias.
/// Fails closed with `error.AmbiguousAlias` on case-insensitive alias collisions, printing every
/// matching fingerprint so the caller can pass an explicit fingerprint.
pub fn resolvePrincipalInOrg(org: *const OrgInfo, selector: []const u8) Error!*const Principal {
    if (selector.len == 0) return error.PrincipalNotFound;
    if (trust.isValidSshSha256Fingerprint(selector)) {
        return org.findPrincipalByFingerprint(selector) orelse error.PrincipalNotFound;
    }

    var match: ?*const Principal = null;
    var match_count: usize = 0;
    for (org.principals) |*p| {
        const al = p.alias orelse continue;
        if (std.ascii.eqlIgnoreCase(al, selector)) {
            match = p;
            match_count += 1;
        }
    }
    if (match_count == 0) return error.PrincipalNotFound;
    if (match_count > 1) {
        std.debug.print("qpk registry: alias '{s}' is ambiguous in org '{s}'; matching fingerprints:\n", .{ selector, org.id });
        for (org.principals) |p| {
            if (p.alias) |al| {
                if (std.ascii.eqlIgnoreCase(al, selector)) {
                    std.debug.print("  {s}  role={s}  alias={s}\n", .{ p.fingerprint, p.role.label(), al });
                }
            }
        }
        return error.AmbiguousAlias;
    }
    return match.?;
}

fn daysFromCivil(year: i64, month: u8, day: u8) i64 {
    // Howard Hinnant's civil-to-days algorithm (days since 1970-01-01).
    const y: i64 = year - @as(i64, if (month <= 2) 1 else 0);
    const era: i64 = @divFloor(y, 400);
    const yoe: i64 = y - era * 400;
    const m: i64 = @intCast(month);
    const d: i64 = @intCast(day);
    const doy: i64 = @divTrunc(153 * (m + (if (m > 2) @as(i64, -3) else @as(i64, 9))) + 2, 5) + d - 1;
    const doe: i64 = yoe * 365 + @divTrunc(yoe, 4) - @divTrunc(yoe, 100) + doy;
    return era * 146097 + doe - 719468;
}

/// Parses an ISO-8601 / RFC 3339 UTC timestamp (`YYYY-MM-DDTHH:MM:SS[.fff]Z`) or Unix epoch
/// integer (seconds or milliseconds) into Unix epoch seconds.
pub fn parseExpiresAtEpochSec(val: std.json.Value) Error!i64 {
    switch (val) {
        .integer => |n| {
            if (n <= 0) return error.MalformedResponse;
            // Treat 13-digit epoch values as milliseconds.
            if (n > 10_000_000_000) return @divTrunc(n, 1000);
            return n;
        },
        .string => |s| {
            // Expect at least `YYYY-MM-DDTHH:MM:SSZ` (20 chars).
            if (s.len < 20) return error.MalformedResponse;
            if (s[4] != '-' or s[7] != '-' or (s[10] != 'T' and s[10] != 't') or s[13] != ':' or s[16] != ':') {
                return error.MalformedResponse;
            }
            const year = std.fmt.parseInt(i64, s[0..4], 10) catch return error.MalformedResponse;
            const month = std.fmt.parseInt(u8, s[5..7], 10) catch return error.MalformedResponse;
            const day = std.fmt.parseInt(u8, s[8..10], 10) catch return error.MalformedResponse;
            const hour = std.fmt.parseInt(u8, s[11..13], 10) catch return error.MalformedResponse;
            const minute = std.fmt.parseInt(u8, s[14..16], 10) catch return error.MalformedResponse;
            const second = std.fmt.parseInt(u8, s[17..19], 10) catch return error.MalformedResponse;
            if (month < 1 or month > 12 or day < 1 or day > 31 or hour > 23 or minute > 59 or second > 60) {
                return error.MalformedResponse;
            }
            var idx: usize = 19;
            if (idx < s.len and s[idx] == '.') {
                idx += 1;
                var frac_digits: usize = 0;
                while (idx < s.len and s[idx] >= '0' and s[idx] <= '9') : (idx += 1) frac_digits += 1;
                if (frac_digits == 0) return error.MalformedResponse;
            }
            var tz_offset_sec: i64 = 0;
            if (idx < s.len and (s[idx] == 'Z' or s[idx] == 'z')) {
                if (idx + 1 != s.len) return error.MalformedResponse;
            } else if (idx + 6 == s.len and (s[idx] == '+' or s[idx] == '-') and s[idx + 3] == ':') {
                const sign: i64 = if (s[idx] == '+') 1 else -1;
                const tzh = std.fmt.parseInt(i64, s[idx + 1 .. idx + 3], 10) catch return error.MalformedResponse;
                const tzm = std.fmt.parseInt(i64, s[idx + 4 .. idx + 6], 10) catch return error.MalformedResponse;
                if (tzh > 23 or tzm > 59) return error.MalformedResponse;
                tz_offset_sec = sign * (tzh * 3600 + tzm * 60);
            } else {
                return error.MalformedResponse;
            }
            const days = daysFromCivil(year, month, day);
            return days * 86400 + @as(i64, hour) * 3600 + @as(i64, minute) * 60 + @as(i64, second) - tz_offset_sec;
        },
        else => return error.MalformedResponse,
    }
}

fn appendJsonEscapedString(a: Allocator, out: *std.ArrayListUnmanaged(u8), s: []const u8) Allocator.Error!void {
    const hex_digits = "0123456789abcdef";
    try out.append(a, '"');
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(a, "\\\""),
            '\\' => try out.appendSlice(a, "\\\\"),
            '\n' => try out.appendSlice(a, "\\n"),
            '\r' => try out.appendSlice(a, "\\r"),
            '\t' => try out.appendSlice(a, "\\t"),
            else => {
                if (c < 0x20) {
                    const esc = [_]u8{ '\\', 'u', '0', '0', hex_digits[c >> 4], hex_digits[c & 0x0f] };
                    try out.appendSlice(a, &esc);
                } else {
                    try out.append(a, c);
                }
            },
        }
    }
    try out.append(a, '"');
}

pub fn formatOrgJsonAlloc(a: Allocator, org: *const OrgInfo) Allocator.Error![]u8 {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, "{\"_id\":");
    try appendJsonEscapedString(a, &out, org.id);
    if (org.description) |d| {
        try out.appendSlice(a, ",\"description\":");
        try appendJsonEscapedString(a, &out, d);
    }
    if (org.revision) |r| {
        try out.appendSlice(a, ",\"revision\":");
        try appendJsonEscapedString(a, &out, r);
    }
    try out.appendSlice(a, ",\"repos\":[");
    for (org.repos, 0..) |r, i| {
        if (i > 0) try out.append(a, ',');
        try appendJsonEscapedString(a, &out, r);
    }
    try out.appendSlice(a, "],\"principals\":[");
    for (org.principals, 0..) |p, i| {
        if (i > 0) try out.append(a, ',');
        try out.appendSlice(a, "{\"fingerprint\":");
        try appendJsonEscapedString(a, &out, p.fingerprint);
        try out.appendSlice(a, ",\"role\":");
        try appendJsonEscapedString(a, &out, p.role.label());
        try out.appendSlice(a, ",\"alias\":");
        if (p.alias) |al| {
            try appendJsonEscapedString(a, &out, al);
        } else {
            try out.appendSlice(a, "null");
        }
        try out.appendSlice(a, ",\"key\":");
        try appendJsonEscapedString(a, &out, p.key);
        try out.append(a, '}');
    }
    try out.appendSlice(a, "]}");
    return try out.toOwnedSlice(a);
}

pub fn formatHistoryJsonAlloc(a: Allocator, events: []const AuditEvent) Allocator.Error![]u8 {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(a);
    try out.append(a, '[');
    for (events, 0..) |ev, i| {
        if (i > 0) try out.append(a, ',');
        try out.appendSlice(a, "{\"timestamp\":");
        try appendJsonEscapedString(a, &out, ev.timestamp);
        try out.appendSlice(a, ",\"action\":");
        try appendJsonEscapedString(a, &out, ev.action);
        try out.appendSlice(a, ",\"actor\":");
        try appendJsonEscapedString(a, &out, ev.actor);
        if (ev.target) |t| {
            try out.appendSlice(a, ",\"target\":");
            try appendJsonEscapedString(a, &out, t);
        }
        if (ev.repo) |r| {
            try out.appendSlice(a, ",\"repo\":");
            try appendJsonEscapedString(a, &out, r);
        }
        if (ev.alias) |al| {
            try out.appendSlice(a, ",\"alias\":");
            try appendJsonEscapedString(a, &out, al);
        }
        try out.append(a, '}');
    }
    try out.appendSlice(a, "]\n");
    return try out.toOwnedSlice(a);
}

fn appendJsonField(a: Allocator, out: *std.ArrayListUnmanaged(u8), first: *bool, key: []const u8, val: []const u8) Allocator.Error!void {
    if (!first.*) try out.append(a, ',');
    first.* = false;
    try appendJsonEscapedString(a, out, key);
    try out.append(a, ':');
    try appendJsonEscapedString(a, out, val);
}

pub fn serializeChallengeRequestAlloc(a: Allocator, intent: *const ActionIntent) Allocator.Error![]u8 {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(a);
    try out.append(a, '{');
    var first = true;
    try appendJsonField(a, &out, &first, "org", intent.org);
    try appendJsonField(a, &out, &first, "action", intent.action.name());
    try appendJsonField(a, &out, &first, "actor", intent.actor_fingerprint);
    if (intent.repo) |r| try appendJsonField(a, &out, &first, "repo", r);
    if (intent.public_key) |pk| try appendJsonField(a, &out, &first, "publicKey", pk);
    if (intent.target_fingerprint) |t| try appendJsonField(a, &out, &first, "target", t);
    if (intent.clear_alias) {
        try appendJsonField(a, &out, &first, "alias", "");
    } else if (intent.alias) |al| {
        try appendJsonField(a, &out, &first, "alias", al);
    }
    if (intent.description) |d| try appendJsonField(a, &out, &first, "description", d);
    if (intent.revision) |rev| try appendJsonField(a, &out, &first, "revision", rev);
    try out.append(a, '}');
    return try out.toOwnedSlice(a);
}

pub fn serializeConfirmRequestAlloc(a: Allocator, nonce: []const u8, signature: []const u8) Allocator.Error![]u8 {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(a);
    try out.append(a, '{');
    var first = true;
    try appendJsonField(a, &out, &first, "nonce", nonce);
    try appendJsonField(a, &out, &first, "signature", signature);
    try out.append(a, '}');
    return try out.toOwnedSlice(a);
}

pub fn parseChallengeResponseAlloc(a: Allocator, body: []const u8) Error!ChallengeResponse {
    var parsed = qsyaml.json.parseFromSlice(std.json.Value, a, body, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.MalformedResponse,
    };
    defer parsed.deinit();
    if (parsed.value != .object) return error.MalformedResponse;
    const obj = parsed.value.object;

    const nonce_s = jsonStringOpt(obj, "nonce") orelse return error.MalformedResponse;
    const message_s = jsonStringOpt(obj, "message") orelse return error.MalformedResponse;
    const origin_s = jsonStringOpt(obj, "origin") orelse return error.MalformedResponse;
    const org_s = jsonStringOpt(obj, "org") orelse return error.MalformedResponse;
    const action_s = jsonStringOpt(obj, "action") orelse return error.MalformedResponse;
    const actor_s = jsonStringOpt(obj, "actor") orelse jsonStringOpt(obj, "signer") orelse return error.MalformedResponse;
    const exp_val = obj.get("expiresAt") orelse return error.MalformedResponse;
    const exp_sec = try parseExpiresAtEpochSec(exp_val);

    if (nonce_s.len == 0 or message_s.len == 0 or origin_s.len == 0 or org_s.len == 0 or action_s.len == 0 or actor_s.len == 0) {
        return error.MalformedResponse;
    }
    for (nonce_s) |c| {
        if (c < 0x21 or c == 0x7f) return error.MalformedResponse;
    }
    if (!std.unicode.utf8ValidateSlice(message_s)) return error.MalformedResponse;

    const nonce_d = try a.dupe(u8, nonce_s);
    errdefer a.free(nonce_d);
    const msg_d = try a.dupe(u8, message_s);
    errdefer a.free(msg_d);
    const origin_d = try a.dupe(u8, origin_s);
    errdefer a.free(origin_d);
    const org_d = try a.dupe(u8, org_s);
    errdefer a.free(org_d);
    const action_d = try a.dupe(u8, action_s);
    errdefer a.free(action_d);
    const actor_d = try a.dupe(u8, actor_s);
    errdefer a.free(actor_d);

    const repo_d: ?[]u8 = if (jsonStringOpt(obj, "repo")) |r| try a.dupe(u8, r) else null;
    errdefer if (repo_d) |r| a.free(r);
    const target_d: ?[]u8 = if (jsonStringOpt(obj, "target")) |t| try a.dupe(u8, t) else null;
    errdefer if (target_d) |t| a.free(t);
    const pk_d: ?[]u8 = if (jsonStringOpt(obj, "publicKey")) |pk| try a.dupe(u8, pk) else null;
    errdefer if (pk_d) |pk| a.free(pk);
    const rep_fp_d: ?[]u8 = if (jsonStringOpt(obj, "replacementFingerprint") orelse jsonStringOpt(obj, "newFingerprint")) |rf|
        try a.dupe(u8, rf)
    else
        null;
    errdefer if (rep_fp_d) |rf| a.free(rf);
    const alias_d: ?[]u8 = if (jsonStringOpt(obj, "alias")) |al| try a.dupe(u8, al) else null;
    errdefer if (alias_d) |al| a.free(al);
    const desc_d: ?[]u8 = if (jsonStringOpt(obj, "description")) |d| try a.dupe(u8, d) else null;
    errdefer if (desc_d) |d| a.free(d);
    const rev_d = try jsonStringOrIntAlloc(a, obj, "revision");

    return .{
        .nonce = nonce_d,
        .message = msg_d,
        .origin = origin_d,
        .org = org_d,
        .action = action_d,
        .actor = actor_d,
        .repo = repo_d,
        .target = target_d,
        .public_key = pk_d,
        .replacement_fingerprint = rep_fp_d,
        .alias = alias_d,
        .description = desc_d,
        .revision = rev_d,
        .expires_at_epoch_sec = exp_sec,
    };
}

fn computeFingerprintFromPubKeyLineAlloc(a: Allocator, pub_line: []const u8) Error![]u8 {
    var toks = std.mem.tokenizeAny(u8, std.mem.trim(u8, pub_line, " \t\r\n"), " \t");
    const kt = toks.next() orelse return error.MalformedResponse;
    const blob = toks.next() orelse return error.MalformedResponse;
    return trust.computeSshKeyFingerprintAlloc(a, kt, blob) catch return error.MalformedResponse;
}

/// Validates EVERY field of a `POST /api/challenge` response against local intent BEFORE signing.
/// Any mismatch, expiry, missing binding, or message/field contradiction fails closed.
pub fn validateChallengeAgainstIntent(
    a: Allocator,
    expected_origin: []const u8,
    intent: *const ActionIntent,
    ch: *const ChallengeResponse,
    now_epoch_sec: i64,
) Error!void {
    if (ch.expires_at_epoch_sec <= now_epoch_sec) {
        std.debug.print("qpk registry: refusing expired challenge (expiresAt={d}, now={d})\n", .{ ch.expires_at_epoch_sec, now_epoch_sec });
        return error.ChallengeExpired;
    }

    const ch_origin = normalizeRegistryBaseUrlAlloc(a, ch.origin) catch {
        std.debug.print("qpk registry: challenge origin '{s}' is malformed\n", .{ch.origin});
        return error.ChallengeMismatch;
    };
    defer a.free(ch_origin);
    if (!std.ascii.eqlIgnoreCase(ch_origin, expected_origin)) {
        std.debug.print("qpk registry: challenge origin mismatch (got '{s}', expected '{s}')\n", .{ ch_origin, expected_origin });
        return error.ChallengeMismatch;
    }
    if (!std.ascii.eqlIgnoreCase(ch.org, intent.org)) {
        std.debug.print("qpk registry: challenge org mismatch (got '{s}', expected '{s}')\n", .{ ch.org, intent.org });
        return error.ChallengeMismatch;
    }
    if (!std.mem.eql(u8, ch.action, intent.action.name())) {
        std.debug.print("qpk registry: challenge action mismatch (got '{s}', expected '{s}')\n", .{ ch.action, intent.action.name() });
        return error.ChallengeMismatch;
    }
    if (!std.mem.eql(u8, ch.actor, intent.actor_fingerprint)) {
        std.debug.print("qpk registry: challenge signer mismatch (got '{s}', expected '{s}')\n", .{ ch.actor, intent.actor_fingerprint });
        return error.ChallengeMismatch;
    }

    // Action-specific bindings.
    switch (intent.action) {
        .add, .remove => {
            const want_repo = intent.repo orelse return error.ChallengeMismatch;
            const got_repo = ch.repo orelse {
                std.debug.print("qpk registry: challenge missing repo field for '{s}'\n", .{intent.action.name()});
                return error.ChallengeMismatch;
            };
            if (!std.ascii.eqlIgnoreCase(got_repo, want_repo)) {
                std.debug.print("qpk registry: challenge repo mismatch (got '{s}', expected '{s}')\n", .{ got_repo, want_repo });
                return error.ChallengeMismatch;
            }
            if (!containsIgnoreCase(ch.message, want_repo)) {
                std.debug.print("qpk registry: challenge message does not bind repo '{s}'\n", .{want_repo});
                return error.ChallengeMismatch;
            }
        },
        .promote, .demote, .revoke, .transfer => {
            const want_target = intent.target_fingerprint orelse return error.ChallengeMismatch;
            const got_target = ch.target orelse {
                std.debug.print("qpk registry: challenge missing target fingerprint for '{s}'\n", .{intent.action.name()});
                return error.ChallengeMismatch;
            };
            if (!std.mem.eql(u8, got_target, want_target)) {
                std.debug.print("qpk registry: challenge target mismatch (got '{s}', expected '{s}')\n", .{ got_target, want_target });
                return error.ChallengeMismatch;
            }
            if (std.mem.indexOf(u8, ch.message, want_target) == null) {
                std.debug.print("qpk registry: challenge message does not bind target '{s}'\n", .{want_target});
                return error.ChallengeMismatch;
            }
        },
        .invite => {
            const want_fp = intent.expected_new_fingerprint orelse return error.ChallengeMismatch;
            const got_fp: []u8 = blk_ifp: {
                if (ch.replacement_fingerprint) |rf| break :blk_ifp try a.dupe(u8, rf);
                if (ch.target) |t| break :blk_ifp try a.dupe(u8, t);
                if (ch.public_key) |pk| break :blk_ifp try computeFingerprintFromPubKeyLineAlloc(a, pk);
                std.debug.print("qpk registry: invite challenge missing invited key fingerprint\n", .{});
                return error.ChallengeMismatch;
            };
            defer a.free(got_fp);
            if (!std.mem.eql(u8, got_fp, want_fp)) {
                std.debug.print("qpk registry: invite challenge key mismatch (got '{s}', expected '{s}')\n", .{ got_fp, want_fp });
                return error.ChallengeMismatch;
            }
            if (std.mem.indexOf(u8, ch.message, want_fp) == null) {
                std.debug.print("qpk registry: invite challenge message does not bind invited fingerprint '{s}'\n", .{want_fp});
                return error.ChallengeMismatch;
            }
            if (intent.alias) |want_al| {
                if (ch.alias) |got_al| {
                    if (!std.mem.eql(u8, got_al, want_al)) {
                        std.debug.print("qpk registry: invite challenge alias mismatch (got '{s}', expected '{s}')\n", .{ got_al, want_al });
                        return error.ChallengeMismatch;
                    }
                }
            }
        },
        .rotate => {
            const got_fp: ?[]u8 = blk_rfp: {
                if (ch.replacement_fingerprint) |rf| break :blk_rfp try a.dupe(u8, rf);
                if (ch.public_key) |pk| break :blk_rfp try computeFingerprintFromPubKeyLineAlloc(a, pk);
                break :blk_rfp null;
            };
            defer if (got_fp) |fp| a.free(fp);

            if (intent.expected_new_fingerprint) |want_fp| {
                const actual_fp = got_fp orelse {
                    std.debug.print("qpk registry: rotate challenge missing replacement key fingerprint\n", .{});
                    return error.ChallengeMismatch;
                };
                if (!std.mem.eql(u8, actual_fp, want_fp)) {
                    std.debug.print("qpk registry: rotate challenge replacement key mismatch (got '{s}', expected '{s}')\n", .{ actual_fp, want_fp });
                    return error.ChallengeMismatch;
                }
                if (std.mem.indexOf(u8, ch.message, want_fp) == null) {
                    std.debug.print("qpk registry: rotate challenge message does not bind replacement key '{s}'\n", .{want_fp});
                    return error.ChallengeMismatch;
                }
            } else {
                // Owner rotation reads updated qsrv.pub on server; still require valid fingerprint binding.
                const actual_fp = got_fp orelse {
                    std.debug.print("qpk registry: owner rotate challenge missing replacement fingerprint from qsrv.pub\n", .{});
                    return error.ChallengeMismatch;
                };
                if (!trust.isValidSshSha256Fingerprint(actual_fp)) return error.ChallengeMismatch;
                if (std.mem.indexOf(u8, ch.message, actual_fp) == null) {
                    std.debug.print("qpk registry: owner rotate challenge message does not bind replacement key '{s}'\n", .{actual_fp});
                    return error.ChallengeMismatch;
                }
            }
        },
        .register => {
            if (ch.replacement_fingerprint) |rf| {
                if (!std.mem.eql(u8, rf, intent.actor_fingerprint)) return error.ChallengeMismatch;
            }
            if (ch.public_key) |pk| {
                const pk_fp = try computeFingerprintFromPubKeyLineAlloc(a, pk);
                defer a.free(pk_fp);
                if (!std.mem.eql(u8, pk_fp, intent.actor_fingerprint)) return error.ChallengeMismatch;
            }
        },
        .alias => {
            if (intent.clear_alias) {
                if (ch.alias) |got_al| {
                    if (got_al.len != 0) {
                        std.debug.print("qpk registry: alias clear challenge returned non-empty alias '{s}'\n", .{got_al});
                        return error.ChallengeMismatch;
                    }
                }
            } else {
                const want_al = intent.alias orelse return error.ChallengeMismatch;
                const got_al = ch.alias orelse {
                    std.debug.print("qpk registry: alias challenge missing alias field\n", .{});
                    return error.ChallengeMismatch;
                };
                if (!std.mem.eql(u8, got_al, want_al)) {
                    std.debug.print("qpk registry: alias challenge mismatch (got '{s}', expected '{s}')\n", .{ got_al, want_al });
                    return error.ChallengeMismatch;
                }
                if (std.mem.indexOf(u8, ch.message, want_al) == null) {
                    std.debug.print("qpk registry: alias challenge message does not bind alias '{s}'\n", .{want_al});
                    return error.ChallengeMismatch;
                }
            }
        },
        .describe => {
            const want_desc = intent.description orelse return error.ChallengeMismatch;
            const got_desc = ch.description orelse {
                std.debug.print("qpk registry: describe challenge missing description field\n", .{});
                return error.ChallengeMismatch;
            };
            if (!std.mem.eql(u8, got_desc, want_desc)) {
                std.debug.print("qpk registry: describe challenge description mismatch\n", .{});
                return error.ChallengeMismatch;
            }
        },
    }

    // Core message bindings: exact message bytes must carry origin, org, action, signer, and nonce.
    if (std.mem.indexOf(u8, ch.message, ch.nonce) == null) {
        std.debug.print("qpk registry: challenge message does not bind nonce\n", .{});
        return error.ChallengeMismatch;
    }
    if (std.mem.indexOf(u8, ch.message, intent.action.name()) == null) {
        std.debug.print("qpk registry: challenge message does not bind action '{s}'\n", .{intent.action.name()});
        return error.ChallengeMismatch;
    }
    if (std.mem.indexOf(u8, ch.message, intent.actor_fingerprint) == null) {
        std.debug.print("qpk registry: challenge message does not bind actor '{s}'\n", .{intent.actor_fingerprint});
        return error.ChallengeMismatch;
    }
    if (!containsIgnoreCase(ch.message, intent.org)) {
        std.debug.print("qpk registry: challenge message does not bind org '{s}'\n", .{intent.org});
        return error.ChallengeMismatch;
    }
    if (!containsIgnoreCase(ch.message, expected_origin)) {
        std.debug.print("qpk registry: challenge message does not bind origin '{s}'\n", .{expected_origin});
        return error.ChallengeMismatch;
    }
}

/// Signs exact `message` bytes (WITHOUT adding a trailing newline) using OpenSSH SSHSIG
/// under namespace `qsrv.ai-registry-v1`, then self-verifies locally against `pub_info`.
pub fn signRegistryMessageAlloc(
    a: Allocator,
    io: std.Io,
    key_path: []const u8,
    pub_info: *const trust.SshPublicKeyInfo,
    message: []const u8,
    tool_env: tools.EnvLookup,
) Error![]u8 {
    var sign_res = tools.run(a, io, .ssh_keygen_sign, .{
        .tool_args = &.{ "-Y", "sign", "-f", key_path, "-n", REGISTRY_SIGN_NAMESPACE },
        .stdin_data = message,
        .env_lookup = tool_env,
    }) catch |err| switch (err) {
        tools.Error.OutOfMemory => return error.OutOfMemory,
        tools.Error.ToolNotFound => return error.SshKeygenNotFound,
        else => return error.SshKeygenFailed,
    };
    defer sign_res.deinit(a);
    if (sign_res.status != .exited or sign_res.status.exited != 0 or !trust.isSshSignatureArmored(sign_res.stdout)) {
        std.debug.print("qpk registry: ssh-keygen -Y sign failed: {s}\n", .{std.mem.trim(u8, sign_res.stderr, " \t\r\n")});
        return error.SshKeygenFailed;
    }

    // Local self-verification under `qsrv.ai-registry-v1` before transmitting to `/api/confirm`.
    const tmp_dir_z = fsopen.makeTempDir(a, "/tmp", "qpk-regsig-") catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        else => return error.IoFailed,
    };
    defer a.free(tmp_dir_z);
    defer fsopen.deleteRelTreeBestEffort(a, tmp_dir_z);
    var td = store.Dir.openPath(a, tmp_dir_z) catch return error.IoFailed;
    defer td.close();

    const as_line = try std.fmt.allocPrint(a, "principal {s}\n", .{pub_info.canonical_line});
    defer a.free(as_line);
    fsopen.replaceFile(a, td.fd, "allowed_signers", as_line, .{ .source = .project, .max_bytes = 0 }) catch return error.IoFailed;
    fsopen.replaceFile(a, td.fd, "challenge.sig", sign_res.stdout, .{ .source = .project, .max_bytes = 0 }) catch return error.IoFailed;

    const as_path = try std.fmt.allocPrint(a, "{s}/allowed_signers", .{tmp_dir_z});
    defer a.free(as_path);
    const sig_path = try std.fmt.allocPrint(a, "{s}/challenge.sig", .{tmp_dir_z});
    defer a.free(sig_path);

    var ver_res = tools.run(a, io, .ssh_keygen_verify, .{
        .tool_args = &.{ "-Y", "verify", "-f", as_path, "-I", "principal", "-n", REGISTRY_SIGN_NAMESPACE, "-s", sig_path },
        .stdin_data = message,
        .env_lookup = tool_env,
    }) catch |err| switch (err) {
        tools.Error.OutOfMemory => return error.OutOfMemory,
        tools.Error.ToolNotFound => return error.SshKeygenNotFound,
        else => return error.SshKeygenFailed,
    };
    defer ver_res.deinit(a);
    if (ver_res.status != .exited or ver_res.status.exited != 0) {
        std.debug.print("qpk registry: local SSHSIG self-verification failed: {s}\n", .{std.mem.trim(u8, ver_res.stderr, " \t\r\n")});
        return error.SshKeygenFailed;
    }

    return try a.dupe(u8, sign_res.stdout);
}

/// Runs the complete two-step signed mutation flow:
/// `POST /api/challenge` -> strict local validation -> local SSHSIG sign (`qsrv.ai-registry-v1`) -> `POST /api/confirm`.
pub fn executeSignedAction(
    a: Allocator,
    io: std.Io,
    base_url: []const u8,
    key_path: []const u8,
    pub_info: *const trust.SshPublicKeyInfo,
    intent: *const ActionIntent,
    tool_env: tools.EnvLookup,
) Error!ConfirmResult {
    try validateOrgName(intent.org);

    const ch_url = try std.fmt.allocPrint(a, "{s}/api/challenge", .{base_url});
    defer a.free(ch_url);
    const ch_req_body = try serializeChallengeRequestAlloc(a, intent);
    defer a.free(ch_req_body);

    var ch_http = try registryHttpCall(a, io, ch_url, ch_req_body, tool_env);
    defer ch_http.deinit(a);
    if (ch_http.status_code != 200) {
        return reportServerError("qpk registry challenge", ch_http.status_code, ch_http.body);
    }

    var challenge = try parseChallengeResponseAlloc(a, ch_http.body);
    defer challenge.deinit(a);

    const now_sec: i64 = @intCast(@divTrunc(std.Io.Timestamp.now(io, .real).nanoseconds, std.time.ns_per_s));
    try validateChallengeAgainstIntent(a, base_url, intent, &challenge, now_sec);

    const sig = try signRegistryMessageAlloc(a, io, key_path, pub_info, challenge.message, tool_env);
    defer a.free(sig);

    const confirm_url = try std.fmt.allocPrint(a, "{s}/api/confirm", .{base_url});
    defer a.free(confirm_url);
    const confirm_body = try serializeConfirmRequestAlloc(a, challenge.nonce, sig);
    defer a.free(confirm_body);

    var confirm_http = try registryHttpCall(a, io, confirm_url, confirm_body, tool_env);
    defer confirm_http.deinit(a);
    if (confirm_http.status_code != 200) {
        return reportServerError("qpk registry confirm", confirm_http.status_code, confirm_http.body);
    }

    var parsed = qsyaml.json.parseFromSlice(std.json.Value, a, confirm_http.body, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.MalformedResponse,
    };
    defer parsed.deinit();
    if (parsed.value != .object) return error.MalformedResponse;
    const obj = parsed.value.object;

    const ok_val = if (obj.get("ok")) |v| (v == .bool and v.bool) else true;
    if (!ok_val) return error.HttpFailed;

    const org_d: ?[]u8 = if (jsonStringOpt(obj, "org")) |o| try a.dupe(u8, o) else null;
    errdefer if (org_d) |o| a.free(o);
    const act_d: ?[]u8 = if (jsonStringOpt(obj, "action")) |act| try a.dupe(u8, act) else null;
    errdefer if (act_d) |act| a.free(act);
    const rev_d = try jsonStringOrIntAlloc(a, obj, "revision");
    errdefer if (rev_d) |r| a.free(r);
    const msg_d: ?[]u8 = if (jsonStringOpt(obj, "message")) |m| try a.dupe(u8, m) else null;
    errdefer if (msg_d) |m| a.free(m);
    const nonce_d = try a.dupe(u8, challenge.nonce);

    return .{
        .ok = true,
        .org = org_d,
        .action = act_d,
        .revision = rev_d,
        .message = msg_d,
        .nonce = nonce_d,
    };
}

test "registry: normalizeRegistryBaseUrlAlloc canonicalizes qslv.ai and refuses insecure URLs" {
    const a = std.testing.allocator;
    {
        const u = try normalizeRegistryBaseUrlAlloc(a, null);
        defer a.free(u);
        try std.testing.expectEqualStrings("https://qsrv.ai", u);
    }
    {
        const u = try normalizeRegistryBaseUrlAlloc(a, "https://qslv.ai/");
        defer a.free(u);
        try std.testing.expectEqualStrings("https://qsrv.ai", u);
    }
    {
        const u = try normalizeRegistryBaseUrlAlloc(a, "http://127.0.0.1:8787/");
        defer a.free(u);
        try std.testing.expectEqualStrings("http://127.0.0.1:8787", u);
    }
    try std.testing.expectError(error.InvalidRegistryUrl, normalizeRegistryBaseUrlAlloc(a, "http://qsrv.ai"));
    try std.testing.expectError(error.InvalidRegistryUrl, normalizeRegistryBaseUrlAlloc(a, "https://qsrv.ai/extra"));
    try std.testing.expectError(error.InvalidRegistryUrl, normalizeRegistryBaseUrlAlloc(a, "https://user@qsrv.ai"));
}

test "registry: resolvePrincipalInOrg handles case-insensitive alias and refuses collisions" {
    const a = std.testing.allocator;
    const fp1 = "SHA256:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
    const fp2 = "SHA256:BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB";
    var principals = [_]Principal{
        .{ .key = try a.dupe(u8, "ssh-ed25519 AAAA"), .fingerprint = try a.dupe(u8, fp1), .role = .owner, .alias = try a.dupe(u8, "Alice") },
        .{ .key = try a.dupe(u8, "ssh-ed25519 BBBB"), .fingerprint = try a.dupe(u8, fp2), .role = .member, .alias = try a.dupe(u8, "alice") },
    };
    defer for (&principals) |*p| p.deinit(a);
    const org: OrgInfo = .{
        .id = try a.dupe(u8, "acme"),
        .principals = &principals,
    };
    defer a.free(org.id);

    // Exact fingerprint always resolves unambiguously.
    const by_fp = try resolvePrincipalInOrg(&org, fp2);
    try std.testing.expectEqual(Role.member, by_fp.role);
    // Colliding case-insensitive alias fails closed.
    try std.testing.expectError(error.AmbiguousAlias, resolvePrincipalInOrg(&org, "alice"));
    try std.testing.expectError(error.PrincipalNotFound, resolvePrincipalInOrg(&org, "bob"));
}

test "registry: validateChallengeAgainstIntent rejects mismatched fields and expiry" {
    const a = std.testing.allocator;
    const fp_actor = "SHA256:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
    const fp_target = "SHA256:BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB";
    const intent: ActionIntent = .{
        .org = "acme",
        .action = .promote,
        .actor_fingerprint = fp_actor,
        .target_fingerprint = fp_target,
    };

    const good_json =
        \\{"nonce":"n-123","origin":"https://qsrv.ai","org":"acme","action":"promote",
        \\"actor":"SHA256:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        \\"target":"SHA256:BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB",
        \\"expiresAt":"2030-01-01T00:00:00Z",
        \\"message":"qsrv.ai-registry-v1\norigin=https://qsrv.ai\norg=acme\naction=promote\nactor=SHA256:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA\ntarget=SHA256:BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB\nnonce=n-123",
        \\"command":"rm -rf / # must never be executed"}
    ;
    var ch = try parseChallengeResponseAlloc(a, good_json);
    defer ch.deinit(a);

    try validateChallengeAgainstIntent(a, "https://qsrv.ai", &intent, &ch, 1_700_000_000);
    // Expired challenge rejected.
    try std.testing.expectError(error.ChallengeExpired, validateChallengeAgainstIntent(a, "https://qsrv.ai", &intent, &ch, 2_000_000_000));
    // Origin mismatch rejected.
    try std.testing.expectError(error.ChallengeMismatch, validateChallengeAgainstIntent(a, "https://evil.example", &intent, &ch, 1_700_000_000));
    // Different target rejected.
    var bad_intent = intent;
    bad_intent.target_fingerprint = "SHA256:CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC";
    try std.testing.expectError(error.ChallengeMismatch, validateChallengeAgainstIntent(a, "https://qsrv.ai", &bad_intent, &ch, 1_700_000_000));
}

test "registry: signRegistryMessageAlloc uses qsrv.ai-registry-v1 namespace separate from qpk-release" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var env_map: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer env_map.deinit(a);
    try env_map.put(a, "PATH", "/usr/bin:/bin:/opt/homebrew/bin:/usr/local/bin");
    const tool_env = tools.EnvLookup.fromMap(&env_map);
    if (!try tools.isToolAvailable(a, .ssh_keygen_gen, tool_env)) return;

    const tmp_dir_z = try fsopen.makeTempDir(a, "/tmp", "qpk-regns-test-");
    defer a.free(tmp_dir_z);
    defer fsopen.deleteRelTreeBestEffort(a, tmp_dir_z);

    const key_path = try std.fmt.allocPrint(a, "{s}/id_ed25519", .{tmp_dir_z});
    defer a.free(key_path);
    var gen = try tools.run(a, io, .ssh_keygen_gen, .{
        .tool_args = &.{ "-q", "-t", "ed25519", "-N", "", "-C", "", "-f", key_path },
        .env_lookup = tool_env,
    });
    defer gen.deinit(a);
    try std.testing.expectEqual(tools.Status{ .exited = 0 }, gen.status);

    var pub_info = try trust.deriveSshPublicKeyFromSigningKeyAlloc(a, io, key_path, tool_env);
    defer pub_info.deinit(a);

    const msg = "qsrv.ai-registry-v1\norg=acme\naction=register\nnonce=abc123";
    const sig = try signRegistryMessageAlloc(a, io, key_path, &pub_info, msg, tool_env);
    defer a.free(sig);

    // Cross-namespace check: verifying a registry signature under `qpk-release` MUST fail!
    var td = try store.Dir.openPath(a, tmp_dir_z);
    defer td.close();
    const as_line = try std.fmt.allocPrint(a, "principal {s}\n", .{pub_info.canonical_line});
    defer a.free(as_line);
    try fsopen.replaceFile(a, td.fd, "as", as_line, .{ .source = .project, .max_bytes = 0 });
    try fsopen.replaceFile(a, td.fd, "reg.sig", sig, .{ .source = .project, .max_bytes = 0 });
    const as_path = try std.fmt.allocPrint(a, "{s}/as", .{tmp_dir_z});
    defer a.free(as_path);
    const sig_path = try std.fmt.allocPrint(a, "{s}/reg.sig", .{tmp_dir_z});
    defer a.free(sig_path);

    var wrong_ns = try tools.run(a, io, .ssh_keygen_verify, .{
        .tool_args = &.{ "-Y", "verify", "-f", as_path, "-I", "principal", "-n", trust.SSH_SIGN_NAMESPACE, "-s", sig_path },
        .stdin_data = msg,
        .env_lookup = tool_env,
    });
    defer wrong_ns.deinit(a);
    try std.testing.expect(wrong_ns.status != .exited or wrong_ns.status.exited != 0);
}

test "error-path: normalizeRegistryBaseUrlAlloc, parseHttpResponseAlloc, registryHttpCall, extractServerErrorFields, jsonStringOrIntAlloc, parseOrgObject, fetchOrgs, fetchOrg, cloneOrgInfo, fetchOrgHistory, appendJsonEscapedString, appendJsonField, formatOrgJsonAlloc, formatHistoryJsonAlloc, serializeChallengeRequestAlloc, serializeConfirmRequestAlloc, parseChallengeResponseAlloc, computeFingerprintFromPubKeyLineAlloc, validateChallengeAgainstIntent, signRegistryMessageAlloc, executeSignedAction" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var no_tools: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer no_tools.deinit(a);
    try no_tools.put(a, "PATH", "/nonexistent");
    const no_env = tools.EnvLookup.fromMap(&no_tools);

    const sample_pub = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl";
    const sample_fp = try computeFingerprintFromPubKeyLineAlloc(a, sample_pub);
    defer a.free(sample_fp);

    const org_json = try std.fmt.allocPrint(
        a,
        "{{\"_id\":\"acme\",\"description\":\"desc\",\"revision\":1,\"repos\":[\"acme/p\"],\"principals\":[{{\"key\":\"{s}\",\"fingerprint\":\"{s}\",\"role\":\"owner\",\"alias\":\"lead\"}}]}}",
        .{ sample_pub, sample_fp },
    );
    defer a.free(org_json);

    const ch_json = try std.fmt.allocPrint(
        a,
        "{{\"nonce\":\"n1\",\"origin\":\"https://qsrv.ai\",\"org\":\"acme\",\"action\":\"add\",\"actor\":\"{s}\",\"repo\":\"acme/p\",\"expiresAt\":2000000000,\"message\":\"qsrv.ai-registry-v1 https://qsrv.ai acme add {s} acme/p n1\"}}",
        .{ sample_fp, sample_fp },
    );
    defer a.free(ch_json);

    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, io_ctx: std.Io, tenv: tools.EnvLookup, pub_l: []const u8, fp: []const u8, oj: []const u8, cj: []const u8) !void {
            const u = try normalizeRegistryBaseUrlAlloc(alloc, "https://qslv.ai/");
            defer alloc.free(u);
            var hr = try parseHttpResponseAlloc(alloc, "HTTP/1.1 200 OK\r\nLocation: https://qsrv.ai\r\n\r\n{}");
            defer hr.deinit(alloc);
            if (extractServerErrorFields(alloc, "{\"code\":\"expired\",\"error\":\"gone\"}")) |f_val| {
                var f = f_val;
                f.deinit(alloc);
            } else |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => {},
            }
            var parsed_o = try qsyaml.json.parseFromSlice(std.json.Value, alloc, oj, .{});
            defer parsed_o.deinit();
            if (try jsonStringOrIntAlloc(alloc, parsed_o.value.object, "revision")) |rv| alloc.free(rv);
            var org = try parseOrgObject(alloc, parsed_o.value);
            defer org.deinit(alloc);
            var cloned = try cloneOrgInfo(alloc, &org);
            defer cloned.deinit(alloc);
            const ojs = try formatOrgJsonAlloc(alloc, &cloned);
            defer alloc.free(ojs);
            const evs = [_]AuditEvent{.{
                .timestamp = @constCast("2026-12-27T00:00:00Z"),
                .action = @constCast("add"),
                .actor = @constCast(fp),
                .repo = @constCast("acme/p"),
            }};
            const hjs = try formatHistoryJsonAlloc(alloc, &evs);
            defer alloc.free(hjs);
            var jbuf: std.ArrayListUnmanaged(u8) = .empty;
            defer jbuf.deinit(alloc);
            var first = true;
            try appendJsonEscapedString(alloc, &jbuf, "hi\n\"\\\x01");
            try appendJsonField(alloc, &jbuf, &first, "k", "v");

            const intent: ActionIntent = .{
                .org = "acme",
                .action = .add,
                .actor_fingerprint = fp,
                .repo = "acme/p",
            };
            const cr = try serializeChallengeRequestAlloc(alloc, &intent);
            defer alloc.free(cr);
            const cf = try serializeConfirmRequestAlloc(alloc, "n1", "sig");
            defer alloc.free(cf);
            var ch = try parseChallengeResponseAlloc(alloc, cj);
            defer ch.deinit(alloc);
            const fp2 = try computeFingerprintFromPubKeyLineAlloc(alloc, pub_l);
            defer alloc.free(fp2);
            try validateChallengeAgainstIntent(alloc, "https://qsrv.ai", &intent, &ch, 1_700_000_000);

            if (registryHttpCall(alloc, io_ctx, "https://qsrv.ai/api/orgs", null, tenv)) |*r| {
                var rr = r.*;
                rr.deinit(alloc);
            } else |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => {},
            }
            if (fetchOrgs(alloc, io_ctx, "https://qsrv.ai", tenv)) |os| {
                freeOrgs(alloc, os);
            } else |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => {},
            }
            if (fetchOrg(alloc, io_ctx, "https://qsrv.ai", "acme", tenv)) |*o| {
                var oo = o.*;
                oo.deinit(alloc);
            } else |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => {},
            }
            if (fetchOrgHistory(alloc, io_ctx, "https://qsrv.ai", "acme", tenv)) |hs| {
                freeHistory(alloc, hs);
            } else |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => {},
            }
            const dummy_pub = trust.SshPublicKeyInfo{
                .key_type = @constCast("ssh-ed25519"),
                .key_blob = @constCast("AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl"),
                .canonical_line = @constCast(pub_l),
                .fingerprint = @constCast(fp),
            };
            if (signRegistryMessageAlloc(alloc, io_ctx, "/nonexistent/key", &dummy_pub, "msg", tenv)) |s| {
                alloc.free(s);
            } else |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => {},
            }
            if (executeSignedAction(alloc, io_ctx, "https://qsrv.ai", "/nonexistent/key", &dummy_pub, &intent, tenv)) |*res| {
                var r2 = res.*;
                r2.deinit(alloc);
            } else |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => {},
            }
        }
    }.body, .{ io, no_env, sample_pub, sample_fp, org_json, ch_json });
    try std.testing.expect(runs >= 4);
}
