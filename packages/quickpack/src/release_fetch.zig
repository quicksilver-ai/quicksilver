// SPDX-License-Identifier: Apache-2.0
//! Single owner of consumer-side GitHub Release discovery, `release.json` parsing,
//! release-first SemVer tag filtering, and pinned archive digest verification (#1549).

const std = @import("std");
const qsyaml = @import("qsyaml");
const fsopen = @import("fsopen");
const qsgate = @import("qsgate");
const manifest = @import("manifest.zig");
const publish_release = @import("publish_release.zig");
const semver = @import("semver.zig");
const tools = @import("tools.zig");

const Allocator = std.mem.Allocator;

pub const DEFAULT_GITHUB_API_BASE: []const u8 = "https://api.github.com";
pub const MAX_RELEASE_PAGES: usize = 50;

pub const Error = error{
    OutOfMemory,
    InsecureUrl,
    InvalidReleaseMetadata,
    ReleasePageLimitExceeded,
    TagMoved,
    ArchiveDigestMismatch,
    LockFlagConflict,
    CommandFailed,
    IoFailed,
};

pub const ReleaseAssetInfo = struct {
    name: []u8,
    download_url: []u8,

    pub fn deinit(self: *ReleaseAssetInfo, a: Allocator) void {
        a.free(self.name);
        a.free(self.download_url);
    }
};

pub const PublicRelease = struct {
    tag: []u8,
    target_commitish: ?[]u8 = null,
    assets: std.ArrayListUnmanaged(ReleaseAssetInfo) = .empty,

    pub fn deinit(self: *PublicRelease, a: Allocator) void {
        a.free(self.tag);
        if (self.target_commitish) |tc| a.free(tc);
        for (self.assets.items) |*as| as.deinit(a);
        self.assets.deinit(a);
    }

    pub fn findAsset(self: *const PublicRelease, name: []const u8) ?*const ReleaseAssetInfo {
        for (self.assets.items) |*as| {
            if (std.mem.eql(u8, as.name, name)) return as;
        }
        return null;
    }
};

pub const MetadataAsset = struct {
    name: []u8,
    sha256: [64]u8,
    is_prebuilt: bool,
    os: ?[]u8 = null,
    arch: ?[]u8 = null,

    pub fn deinit(self: *MetadataAsset, a: Allocator) void {
        a.free(self.name);
        if (self.os) |s| a.free(s);
        if (self.arch) |s| a.free(s);
    }
};

pub const ReleaseMetadata = struct {
    package: []u8,
    version: []u8,
    tag: []u8,
    commit: []u8,
    source_archive: []u8,
    assets: std.ArrayListUnmanaged(MetadataAsset) = .empty,

    pub fn deinit(self: *ReleaseMetadata, a: Allocator) void {
        a.free(self.package);
        a.free(self.version);
        a.free(self.tag);
        a.free(self.commit);
        a.free(self.source_archive);
        for (self.assets.items) |*as| as.deinit(a);
        self.assets.deinit(a);
    }

    /// Selects a ready-built archive matching `(target_os, target_arch)` when `!from_source`,
    /// otherwise selects `source_archive`.
    pub fn selectArchive(
        self: *const ReleaseMetadata,
        target_os: []const u8,
        target_arch: []const u8,
        from_source: bool,
    ) ?*const MetadataAsset {
        if (!from_source) {
            for (self.assets.items) |*as| {
                if (!as.is_prebuilt) continue;
                const os_s = as.os orelse continue;
                const arch_s = as.arch orelse continue;
                if (std.mem.eql(u8, os_s, target_os) and std.mem.eql(u8, arch_s, target_arch)) {
                    return as;
                }
            }
        }
        for (self.assets.items) |*as| {
            if (std.mem.eql(u8, as.name, self.source_archive)) return as;
        }
        return null;
    }

    /// Selects the archive for a locked replay (#1651):
    /// - When `locked_archive_name` is present in `quickpack.lock`, selects that exact archive
    ///   without requiring `--from-source` to be repeated. If the caller explicitly passed
    ///   `--from-source` while the lock records a prebuilt archive, fails closed with
    ///   `error.LockFlagConflict` naming the entry and relock command.
    /// - When `locked_archive_name` is absent (older lockfiles), keeps `selectArchive` behavior.
    pub fn selectLockedArchive(
        self: *const ReleaseMetadata,
        locked_archive_name: ?[]const u8,
        pkg_name: []const u8,
        target_os: []const u8,
        target_arch: []const u8,
        from_source: bool,
    ) Error!?*const MetadataAsset {
        if (locked_archive_name) |lname| {
            for (self.assets.items) |*as| {
                if (!std.mem.eql(u8, as.name, lname)) continue;
                if (from_source and as.is_prebuilt) {
                    std.debug.print(
                        "qpk: --from-source contradicts locked archive '{s}' (prebuilt) for '{s}'; run `qpk lock --from-source` or `qpk update --from-source {s}` to relock from source\n",
                        .{ lname, pkg_name, pkg_name },
                    );
                    return error.LockFlagConflict;
                }
                return as;
            }
            std.debug.print(
                "qpk: locked release archive '{s}' for '{s}' not found in release '{s}'\n",
                .{ lname, pkg_name, self.tag },
            );
            return error.ArchiveDigestMismatch;
        }
        return self.selectArchive(target_os, target_arch, from_source);
    }
};

/// Checks a locked section for explicit CLI flag contradictions before warm or cold replay (#1651).
pub fn checkSectionArchiveFlags(section: *const manifest.LockSection, from_source: bool) Error!void {
    if (!from_source) return;
    for (section.entries.items) |*e| {
        if (e.archive_kind == .prebuilt) {
            const aname = e.archive_name orelse "prebuilt archive";
            std.debug.print(
                "qpk: --from-source contradicts locked archive '{s}' (prebuilt) for '{s}'; run `qpk lock --from-source` or `qpk update --from-source {s}` to relock from source\n",
                .{ aname, e.name, e.name },
            );
            return error.LockFlagConflict;
        }
    }
}

pub const SelectedReleaseArchive = struct {
    tag: []u8,
    commit: []u8,
    asset_name: []u8,
    download_url: []u8,
    sha256: [64]u8,
    is_prebuilt: bool,

    pub fn deinit(self: *SelectedReleaseArchive, a: Allocator) void {
        a.free(self.tag);
        a.free(self.commit);
        a.free(self.asset_name);
        a.free(self.download_url);
    }
};

fn isLowerHex64(s: []const u8) bool {
    if (s.len != 64) return false;
    for (s) |c| {
        if (!((c >= '0' and c <= '9') or (c >= 'a' and c <= 'f'))) return false;
    }
    return true;
}

pub fn validateGithubApiBase(base: []const u8) Error!void {
    if (base.len == 0) return error.InsecureUrl;
    if (std.mem.startsWith(u8, base, "https://")) return;
    if (std.mem.startsWith(u8, base, "http://127.0.0.1:") or
        std.mem.startsWith(u8, base, "http://127.0.0.1/") or
        std.mem.eql(u8, base, "http://127.0.0.1") or
        std.mem.startsWith(u8, base, "http://localhost:") or
        std.mem.startsWith(u8, base, "http://localhost/") or
        std.mem.startsWith(u8, base, "http://[::1]:"))
    {
        return;
    }
    return error.InsecureUrl;
}

/// Single owner for resolving the GitHub Releases API base URL (#1549).
/// - `null` (production default): returns `DEFAULT_GITHUB_API_BASE` (`https://api.github.com`).
/// - `"off"`: explicit test opt-out returning `null` (never inferred from `PATH` or `insteadOf`).
/// - Otherwise trims trailing `/` and validates `https://` or loopback `http://`.
pub fn resolveGithubApiBase(api_base_opt: ?[]const u8) Error!?[]const u8 {
    const raw = api_base_opt orelse return DEFAULT_GITHUB_API_BASE;
    if (std.mem.eql(u8, raw, "off")) return null;
    const base = std.mem.trimEnd(u8, raw, "/");
    try validateGithubApiBase(base);
    return base;
}

fn urlOriginSlice(url: []const u8) ?[]const u8 {
    const scheme_end = std.mem.indexOf(u8, url, "://") orelse return null;
    const rest = url[scheme_end + 3 ..];
    const slash = std.mem.indexOfScalar(u8, rest, '/') orelse rest.len;
    if (slash == 0) return null;
    return url[0 .. scheme_end + 3 + slash];
}

pub fn validateNextPageUrl(base: []const u8, next_url: []const u8) Error!void {
    try validateGithubApiBase(next_url);
    const base_origin = urlOriginSlice(base) orelse return error.InsecureUrl;
    const next_origin = urlOriginSlice(next_url) orelse return error.InsecureUrl;
    if (!std.mem.eql(u8, base_origin, next_origin)) return error.InsecureUrl;
}

pub const HttpResponse = struct {
    status_code: u16,
    next_link: ?[]const u8 = null,
    ratelimit_remaining: ?[]const u8 = null,
    ratelimit_reset: ?[]const u8 = null,
    body: []const u8,
};

fn parseLinkHeaderNext(header_val: []const u8) ?[]const u8 {
    var parts = std.mem.splitScalar(u8, header_val, ',');
    while (parts.next()) |raw_part| {
        const part = std.mem.trim(u8, raw_part, " \t\r\n");
        const lt = std.mem.indexOfScalar(u8, part, '<') orelse continue;
        const gt = std.mem.indexOfScalarPos(u8, part, lt + 1, '>') orelse continue;
        const url = part[lt + 1 .. gt];
        const params = part[gt + 1 ..];
        if (std.mem.indexOf(u8, params, "rel=\"next\"") != null or
            std.mem.indexOf(u8, params, "rel=next") != null)
        {
            if (url.len > 0) return url;
        }
    }
    return null;
}

fn findHeaderEnd(buf: []const u8) ?struct { hdr_end: usize, body_start: usize } {
    if (std.mem.indexOf(u8, buf, "\r\n\r\n")) |idx| {
        return .{ .hdr_end = idx, .body_start = idx + 4 };
    }
    if (std.mem.indexOf(u8, buf, "\n\n")) |idx| {
        return .{ .hdr_end = idx, .body_start = idx + 2 };
    }
    return null;
}

/// Parses `curl -i -L` output (possibly containing multiple redirect header blocks)
/// into the final HTTP status code, optional `Link: <...>; rel="next"` URL, and body.
pub fn parseHttpResponse(raw: []const u8) Error!HttpResponse {
    var cur = raw;
    var status_code: u16 = 0;
    var next_link: ?[]const u8 = null;
    var ratelimit_remaining: ?[]const u8 = null;
    var ratelimit_reset: ?[]const u8 = null;

    var blocks: usize = 0;
    while (std.mem.startsWith(u8, cur, "HTTP/")) : (blocks += 1) {
        if (blocks >= 16) return error.InvalidReleaseMetadata;
        const sep = findHeaderEnd(cur) orelse return error.InvalidReleaseMetadata;
        const hdr_block = cur[0..sep.hdr_end];
        var lines = std.mem.splitScalar(u8, hdr_block, '\n');
        const status_line = std.mem.trimEnd(u8, lines.next() orelse return error.InvalidReleaseMetadata, "\r");
        const sp1 = std.mem.indexOfScalar(u8, status_line, ' ') orelse return error.InvalidReleaseMetadata;
        const after_sp1 = std.mem.trimStart(u8, status_line[sp1 + 1 ..], " ");
        if (after_sp1.len < 3) return error.InvalidReleaseMetadata;
        status_code = std.fmt.parseInt(u16, after_sp1[0..3], 10) catch return error.InvalidReleaseMetadata;
        next_link = null;
        ratelimit_remaining = null;
        ratelimit_reset = null;
        while (lines.next()) |raw_hdr| {
            const hdr = std.mem.trimEnd(u8, raw_hdr, "\r");
            const colon = std.mem.indexOfScalar(u8, hdr, ':') orelse continue;
            const hname = std.mem.trim(u8, hdr[0..colon], " \t");
            const hval = std.mem.trim(u8, hdr[colon + 1 ..], " \t");
            if (std.ascii.eqlIgnoreCase(hname, "Link")) {
                if (parseLinkHeaderNext(hval)) |link| {
                    next_link = link;
                }
            } else if (std.ascii.eqlIgnoreCase(hname, "X-RateLimit-Remaining")) {
                ratelimit_remaining = hval;
            } else if (std.ascii.eqlIgnoreCase(hname, "X-RateLimit-Reset")) {
                ratelimit_reset = hval;
            }
        }
        cur = cur[sep.body_start..];
        // Continue to next header block only if this was a redirect/100-continue response followed by another HTTP/ block.
        if (status_code < 300 or status_code >= 400) {
            if (status_code != 100 and status_code != 102) break;
        }
    }
    if (status_code == 0) return error.InvalidReleaseMetadata;
    return .{
        .status_code = status_code,
        .next_link = next_link,
        .ratelimit_remaining = ratelimit_remaining,
        .ratelimit_reset = ratelimit_reset,
        .body = cur,
    };
}

/// Parses one JSON page of GitHub releases, appending ONLY non-draft, non-prerelease entries
/// to `out`. Returns the total number of raw array elements on the page (for pagination).
pub fn parsePublicReleasesPageJsonAlloc(
    a: Allocator,
    raw_json: []const u8,
    out: *std.ArrayListUnmanaged(PublicRelease),
) Error!usize {
    var parsed = qsyaml.json.parseFromSlice(std.json.Value, a, raw_json, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidReleaseMetadata,
    };
    defer parsed.deinit();

    const arr = switch (parsed.value) {
        .array => |a_val| a_val,
        else => return error.InvalidReleaseMetadata,
    };

    for (arr.items) |item| {
        const obj = switch (item) {
            .object => |o| o,
            else => continue,
        };
        if (obj.get("draft")) |dv| {
            if (dv == .bool and dv.bool) continue;
        }
        if (obj.get("prerelease")) |pv| {
            if (pv == .bool and pv.bool) continue;
        }
        const tag_val = obj.get("tag_name") orelse continue;
        const tag_s = switch (tag_val) {
            .string => |s| s,
            else => continue,
        };
        if (tag_s.len == 0) continue;

        var rel: PublicRelease = .{
            .tag = try a.dupe(u8, tag_s),
        };
        errdefer rel.deinit(a);

        if (obj.get("target_commitish")) |tc| {
            if (tc == .string and tc.string.len > 0) {
                rel.target_commitish = try a.dupe(u8, tc.string);
            }
        }
        if (obj.get("assets")) |av| {
            if (av == .array) {
                for (av.array.items) |ait| {
                    const ao = switch (ait) {
                        .object => |o| o,
                        else => continue,
                    };
                    const an = switch (ao.get("name") orelse continue) {
                        .string => |s| s,
                        else => continue,
                    };
                    const au = switch (ao.get("browser_download_url") orelse continue) {
                        .string => |s| s,
                        else => continue,
                    };
                    if (an.len == 0 or au.len == 0) continue;
                    const an_dup = try a.dupe(u8, an);
                    errdefer a.free(an_dup);
                    const au_dup = try a.dupe(u8, au);
                    errdefer a.free(au_dup);
                    try rel.assets.append(a, .{ .name = an_dup, .download_url = au_dup });
                }
            }
        }
        try out.append(a, rel);
    }

    return arr.items.len;
}

pub fn parsePublicReleasesJsonAlloc(a: Allocator, raw_json: []const u8) Error![]PublicRelease {
    var out: std.ArrayListUnmanaged(PublicRelease) = .empty;
    errdefer {
        for (out.items) |*r| r.deinit(a);
        out.deinit(a);
    }
    _ = try parsePublicReleasesPageJsonAlloc(a, raw_json, &out);
    return out.toOwnedSlice(a);
}

pub fn freePublicReleases(a: Allocator, releases: []PublicRelease) void {
    for (releases) |*r| r.deinit(a);
    a.free(releases);
}

/// Per-process cache of public GitHub release listings keyed by `<api_base>\x00<repo_slug>`
/// (same lifetime as `fetcher.GitListingCache`, ensuring at most one API walk per repo per run).
pub const ReleaseListingCache = struct {
    pub const Entry = struct {
        releases: ?[]PublicRelease = null,

        fn deinit(self: *Entry, a: Allocator) void {
            if (self.releases) |rels| freePublicReleases(a, rels);
            self.releases = null;
        }
    };

    entries: std.StringHashMapUnmanaged(Entry) = .empty,

    pub fn deinit(self: *ReleaseListingCache, a: Allocator) void {
        var it = self.entries.iterator();
        while (it.next()) |kv| {
            a.free(kv.key_ptr.*);
            kv.value_ptr.deinit(a);
        }
        self.entries.deinit(a);
    }

    pub fn getOrFetch(
        self: *ReleaseListingCache,
        a: Allocator,
        io: std.Io,
        repo_slug: []const u8,
        api_base_opt: ?[]const u8,
        tool_env: tools.EnvLookup,
    ) Error!?[]const PublicRelease {
        const base = (try resolveGithubApiBase(api_base_opt)) orelse return null;
        const key = try std.fmt.allocPrint(a, "{s}\x00{s}", .{ base, repo_slug });
        errdefer a.free(key);

        if (self.entries.getPtr(key)) |existing| {
            a.free(key);
            return existing.releases;
        }

        const fetched = try fetchPublicReleasesAlloc(a, io, repo_slug, api_base_opt, tool_env);
        errdefer if (fetched) |rels| freePublicReleases(a, rels);

        try self.entries.put(a, key, .{ .releases = fetched });
        return fetched;
    }
};

fn reportApiHttpFailure(repo_slug: []const u8, resp: HttpResponse) void {
    if (resp.status_code == 403 or resp.status_code == 429) {
        const rem = resp.ratelimit_remaining orelse "";
        const is_rate_limit = resp.status_code == 429 or
            std.mem.eql(u8, rem, "0") or
            std.mem.indexOf(u8, resp.body, "rate limit") != null;
        if (is_rate_limit) {
            if (resp.ratelimit_reset) |rst| {
                std.debug.print(
                    "qpk: GitHub API rate limit reached (HTTP {d}) for '{s}'; resets at unix timestamp {s} (set GH_TOKEN to authenticate)\n",
                    .{ resp.status_code, repo_slug, rst },
                );
            } else {
                std.debug.print(
                    "qpk: GitHub API rate limit reached (HTTP {d}) for '{s}' (set GH_TOKEN to authenticate)\n",
                    .{ resp.status_code, repo_slug },
                );
            }
            return;
        }
    }
    std.debug.print(
        "qpk: GitHub Releases API returned HTTP {d} for '{s}'\n",
        .{ resp.status_code, repo_slug },
    );
}

fn printGithubApiProcessFailure(context: []const u8, url: []const u8, status: tools.Status, stderr_bytes: []const u8) void {
    switch (status) {
        .exited => |code| std.debug.print("qpk: {s}: curl '{s}' exited with code {d}\n", .{ context, url, code }),
        .signaled => |sig| std.debug.print("qpk: {s}: curl '{s}' terminated by signal {d}\n", .{ context, url, sig }),
        .timed_out => std.debug.print("qpk: {s}: curl '{s}' timed out\n", .{ context, url }),
        .stopped => |sig| std.debug.print("qpk: {s}: curl '{s}' stopped by signal {d}\n", .{ context, url, sig }),
        .unknown => |raw| std.debug.print("qpk: {s}: curl '{s}' terminated unexpectedly (status {d})\n", .{ context, url, raw }),
    }
    const trimmed = std.mem.trim(u8, stderr_bytes, " \t\r\n");
    if (trimmed.len > 0) {
        std.debug.print("{s}\n", .{trimmed});
    }
}

/// Runs a `.github_api` `curl` request and always reports the context, URL, failure
/// reason/exit status, and stderr tail before returning `error.CommandFailed`.
fn runGithubApiAlloc(
    a: Allocator,
    io: std.Io,
    context: []const u8,
    url: []const u8,
    tool_env: tools.EnvLookup,
) Error!tools.RunResult {
    var res = tools.run(a, io, .github_api, .{
        .url = url,
        .env_lookup = tool_env,
    }) catch |err| switch (err) {
        tools.Error.OutOfMemory => return error.OutOfMemory,
        else => {
            std.debug.print("qpk: {s}: curl '{s}' failed ({s})\n", .{ context, url, @errorName(err) });
            return error.CommandFailed;
        },
    };
    if (res.status != .exited or res.status.exited != 0) {
        printGithubApiProcessFailure(context, url, res.status, res.stderr);
        res.deinit(a);
        return error.CommandFailed;
    }
    return res;
}

/// Single Zig owner for listing a `github:<owner>/<repo>` repository's public releases (#1549).
/// Walks `Link: <...>; rel="next"` pagination pages to completion (filtering drafts and prereleases).
/// - Returns `null` ONLY on explicit `QPK_GITHUB_API_URL=off` opt-out, HTTP 404 on page 1,
///   or a definitive empty public release list across all pages.
/// - Fails closed with `error.ReleasePageLimitExceeded` if pagination exceeds `MAX_RELEASE_PAGES`,
///   and `error.CommandFailed` on transport errors, rate limits (403/429), or 5xx.
pub fn fetchPublicReleasesAlloc(
    a: Allocator,
    io: std.Io,
    repo_slug: []const u8,
    api_base_opt: ?[]const u8,
    tool_env: tools.EnvLookup,
) Error!?[]PublicRelease {
    const base = (try resolveGithubApiBase(api_base_opt)) orelse return null;

    var all: std.ArrayListUnmanaged(PublicRelease) = .empty;
    errdefer {
        for (all.items) |*r| r.deinit(a);
        all.deinit(a);
    }

    var next_url: ?[]u8 = try std.fmt.allocPrint(a, "{s}/repos/{s}/releases?per_page=100&page=1", .{ base, repo_slug });
    defer if (next_url) |u| a.free(u);

    var page: usize = 1;
    while (next_url) |cur_url| : (page += 1) {
        var res = try runGithubApiAlloc(a, io, "GitHub Releases API", cur_url, tool_env);
        defer res.deinit(a);

        const resp = try parseHttpResponse(res.stdout);
        if (resp.status_code == 404 and page == 1) {
            return null;
        }
        if (resp.status_code != 200) {
            reportApiHttpFailure(repo_slug, resp);
            return error.CommandFailed;
        }

        const trimmed = std.mem.trim(u8, resp.body, " \t\r\n");
        if (trimmed.len == 0 or trimmed[0] != '[') return error.InvalidReleaseMetadata;

        const raw_count = try parsePublicReleasesPageJsonAlloc(a, trimmed, &all);

        var following: ?[]u8 = null;
        if (resp.next_link) |link_url| {
            try validateNextPageUrl(base, link_url);
            if (page >= MAX_RELEASE_PAGES) {
                std.debug.print(
                    "qpk: GitHub Releases pagination for '{s}' exceeded page cap ({d} pages)\n",
                    .{ repo_slug, MAX_RELEASE_PAGES },
                );
                return error.ReleasePageLimitExceeded;
            }
            following = try a.dupe(u8, link_url);
        } else if (raw_count >= 100) {
            if (page >= MAX_RELEASE_PAGES) {
                std.debug.print(
                    "qpk: GitHub Releases pagination for '{s}' exceeded page cap ({d} pages)\n",
                    .{ repo_slug, MAX_RELEASE_PAGES },
                );
                return error.ReleasePageLimitExceeded;
            }
            following = try std.fmt.allocPrint(a, "{s}/repos/{s}/releases?per_page=100&page={d}", .{ base, repo_slug, page + 1 });
        }
        a.free(cur_url);
        next_url = following;
        if (raw_count == 0 and resp.next_link == null) break;
    }

    if (all.items.len == 0) {
        all.deinit(a);
        return null;
    }
    return try all.toOwnedSlice(a);
}

pub const TagVerificationResult = struct {
    object_type: []u8,
    object_sha: []u8,
    verified: bool,
    reason: []u8,

    pub fn deinit(self: *TagVerificationResult, a: Allocator) void {
        a.free(self.object_type);
        a.free(self.object_sha);
        a.free(self.reason);
    }
};

/// Parses `GET /repos/{slug}/git/tags/{tag_obj_sha}` JSON into `(object.type, object.sha,
/// verification.verified, verification.reason)`.
pub fn parseGithubTagVerificationJsonAlloc(a: Allocator, raw_json: []const u8) Error!TagVerificationResult {
    var parsed = qsyaml.json.parseFromSlice(std.json.Value, a, raw_json, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidReleaseMetadata,
    };
    defer parsed.deinit();

    const root = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidReleaseMetadata,
    };
    const obj_tbl = switch (root.get("object") orelse return error.InvalidReleaseMetadata) {
        .object => |o| o,
        else => return error.InvalidReleaseMetadata,
    };
    const obj_type_s = switch (obj_tbl.get("type") orelse return error.InvalidReleaseMetadata) {
        .string => |s| s,
        else => return error.InvalidReleaseMetadata,
    };
    const obj_sha_s = switch (obj_tbl.get("sha") orelse return error.InvalidReleaseMetadata) {
        .string => |s| s,
        else => return error.InvalidReleaseMetadata,
    };
    const ver_tbl = switch (root.get("verification") orelse return error.InvalidReleaseMetadata) {
        .object => |o| o,
        else => return error.InvalidReleaseMetadata,
    };
    const verified = switch (ver_tbl.get("verified") orelse return error.InvalidReleaseMetadata) {
        .bool => |b| b,
        else => return error.InvalidReleaseMetadata,
    };
    const reason_s: []const u8 = if (ver_tbl.get("reason")) |rv| switch (rv) {
        .string => |s| s,
        else => "unknown",
    } else "unknown";

    const ot_d = try a.dupe(u8, obj_type_s);
    errdefer a.free(ot_d);
    const os_d = try a.dupe(u8, obj_sha_s);
    errdefer a.free(os_d);
    const r_d = try a.dupe(u8, reason_s);
    return .{
        .object_type = ot_d,
        .object_sha = os_d,
        .verified = verified,
        .reason = r_d,
    };
}

/// Queries GitHub's Git Tags API (`GET /repos/{slug}/git/tags/{tag_obj_sha}`) to verify
/// that GitHub recognizes the signed annotated tag object and binds it to `object.sha` (#1549).
pub fn fetchGithubTagVerificationAlloc(
    a: Allocator,
    io: std.Io,
    repo_slug: []const u8,
    tag_obj_sha: []const u8,
    api_base_opt: ?[]const u8,
    tool_env: tools.EnvLookup,
) Error!TagVerificationResult {
    const base = (try resolveGithubApiBase(api_base_opt)) orelse {
        std.debug.print(
            "qpk: cannot verify GitHub tag '{s}' for '{s}': QPK_GITHUB_API_URL is disabled ('off')\n",
            .{ tag_obj_sha, repo_slug },
        );
        return error.CommandFailed;
    };
    const url = try std.fmt.allocPrint(a, "{s}/repos/{s}/git/tags/{s}", .{ base, repo_slug, tag_obj_sha });
    defer a.free(url);

    var res = try runGithubApiAlloc(a, io, "GitHub Git Tags API", url, tool_env);
    defer res.deinit(a);

    const resp = try parseHttpResponse(res.stdout);
    if (resp.status_code != 200) {
        reportApiHttpFailure(repo_slug, resp);
        return error.CommandFailed;
    }
    return try parseGithubTagVerificationJsonAlloc(a, std.mem.trim(u8, resp.body, " \t\r\n"));
}

/// Discovers custom `package.tag_prefix` scopes (e.g. `qpk` for `quickpack`) from public
/// release assets (`<pkg>-<ver>-source.tar.gz`) so `^` resolution matches `<prefix>-v<ver>`
/// tags using the same single tag-prefix convention as `qpk publish` (#1549).
pub fn collectReleaseTagPrefixesForPackageAlloc(
    a: Allocator,
    releases: []const PublicRelease,
    pkg_scopes: []const []const u8,
) Allocator.Error![][]u8 {
    var out: std.ArrayListUnmanaged([]u8) = .empty;
    errdefer {
        for (out.items) |s| a.free(s);
        out.deinit(a);
    }

    for (releases) |*rel| {
        const dash_v = std.mem.lastIndexOf(u8, rel.tag, "-v") orelse continue;
        const prefix = rel.tag[0..dash_v];
        const ver_str = rel.tag[dash_v + 2 ..];
        if (prefix.len == 0 or semver.parseTagVersion(rel.tag, &.{prefix}, false) == null) continue;

        var matches_pkg = false;
        for (pkg_scopes) |scope| {
            if (std.mem.eql(u8, scope, prefix)) {
                matches_pkg = false;
                break;
            }
            const expected_src = try std.fmt.allocPrint(a, "{s}-{s}-source.tar.gz", .{ scope, ver_str });
            defer a.free(expected_src);
            if (rel.findAsset(expected_src) != null) {
                matches_pkg = true;
                break;
            }
        }
        if (!matches_pkg) continue;

        var dup = false;
        for (out.items) |prev| {
            if (std.mem.eql(u8, prev, prefix)) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            const duped = try a.dupe(u8, prefix);
            errdefer a.free(duped);
            try out.append(a, duped);
        }
    }
    return out.toOwnedSlice(a);
}

/// Filters `git ls-remote` output to retain ONLY `refs/tags/<tag>` (and `^{}`) lines
/// matching a public release in `releases` AND belonging to the target package (`scopes`,
/// `allow_unscoped`). Returns `null` if zero tags for this package have a public release
/// so a package with only version tags still resolves even when another package in the
/// same repository has public releases.
pub fn filterListingByPublicReleasesAlloc(
    a: Allocator,
    ls_remote_stdout: []const u8,
    releases: []const PublicRelease,
    scopes: []const []const u8,
    allow_unscoped: bool,
) Allocator.Error!?[]u8 {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(a);

    var lines = std.mem.splitScalar(u8, ls_remote_stdout, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trimEnd(u8, raw, "\r");
        if (line.len == 0) continue;
        const tab = std.mem.indexOfAny(u8, line, "\t ") orelse continue;
        const ref = std.mem.trim(u8, line[tab + 1 ..], " \t");
        if (!std.mem.startsWith(u8, ref, "refs/tags/")) continue;
        var tag = ref["refs/tags/".len..];
        if (std.mem.endsWith(u8, tag, "^{}")) {
            tag = tag[0 .. tag.len - 3];
        }
        if (semver.parseTagVersion(tag, scopes, allow_unscoped) == null) continue;
        var is_pub = false;
        for (releases) |r| {
            if (std.mem.eql(u8, r.tag, tag)) {
                is_pub = true;
                break;
            }
        }
        if (is_pub) {
            try out.appendSlice(a, line);
            try out.append(a, '\n');
        }
    }

    if (out.items.len == 0) {
        out.deinit(a);
        return null;
    }
    return try out.toOwnedSlice(a);
}

pub fn parseReleaseMetadataJsonAlloc(a: Allocator, raw_json: []const u8) Error!ReleaseMetadata {
    var parsed = qsyaml.json.parseFromSlice(std.json.Value, a, raw_json, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidReleaseMetadata,
    };
    defer parsed.deinit();

    const obj = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidReleaseMetadata,
    };
    const schema_val = obj.get("schema") orelse return error.InvalidReleaseMetadata;
    switch (schema_val) {
        .integer => |n| if (n != 1) return error.InvalidReleaseMetadata,
        else => return error.InvalidReleaseMetadata,
    }

    const pkg_s = switch (obj.get("package") orelse return error.InvalidReleaseMetadata) {
        .string => |s| s,
        else => return error.InvalidReleaseMetadata,
    };
    const ver_s = switch (obj.get("version") orelse return error.InvalidReleaseMetadata) {
        .string => |s| s,
        else => return error.InvalidReleaseMetadata,
    };
    const tag_s = switch (obj.get("tag") orelse return error.InvalidReleaseMetadata) {
        .string => |s| s,
        else => return error.InvalidReleaseMetadata,
    };
    const commit_s = switch (obj.get("commit") orelse return error.InvalidReleaseMetadata) {
        .string => |s| s,
        else => return error.InvalidReleaseMetadata,
    };
    const src_s = switch (obj.get("source_archive") orelse return error.InvalidReleaseMetadata) {
        .string => |s| s,
        else => return error.InvalidReleaseMetadata,
    };
    if (pkg_s.len == 0 or ver_s.len == 0 or tag_s.len == 0 or !manifest.isFullCommitSha(commit_s) or !manifest.isSafeName(src_s)) {
        return error.InvalidReleaseMetadata;
    }

    const pkg_d = try a.dupe(u8, pkg_s);
    errdefer a.free(pkg_d);
    const ver_d = try a.dupe(u8, ver_s);
    errdefer a.free(ver_d);
    const tag_d = try a.dupe(u8, tag_s);
    errdefer a.free(tag_d);
    const com_d = try a.dupe(u8, commit_s);
    errdefer a.free(com_d);
    const src_d = try a.dupe(u8, src_s);
    errdefer a.free(src_d);

    var meta: ReleaseMetadata = .{
        .package = pkg_d,
        .version = ver_d,
        .tag = tag_d,
        .commit = com_d,
        .source_archive = src_d,
    };
    errdefer {
        for (meta.assets.items) |*ma| ma.deinit(a);
        meta.assets.deinit(a);
    }

    const assets_val = obj.get("assets") orelse return error.InvalidReleaseMetadata;
    const assets_arr = switch (assets_val) {
        .array => |arr| arr,
        else => return error.InvalidReleaseMetadata,
    };

    for (assets_arr.items) |item| {
        const ao = switch (item) {
            .object => |o| o,
            else => return error.InvalidReleaseMetadata,
        };
        const name_s = switch (ao.get("name") orelse return error.InvalidReleaseMetadata) {
            .string => |s| s,
            else => return error.InvalidReleaseMetadata,
        };
        const sha_s = switch (ao.get("sha256") orelse return error.InvalidReleaseMetadata) {
            .string => |s| s,
            else => return error.InvalidReleaseMetadata,
        };
        const kind_s = switch (ao.get("kind") orelse return error.InvalidReleaseMetadata) {
            .string => |s| s,
            else => return error.InvalidReleaseMetadata,
        };
        if (!manifest.isSafeName(name_s) or !isLowerHex64(sha_s)) return error.InvalidReleaseMetadata;
        const is_prebuilt = std.mem.eql(u8, kind_s, "prebuilt");
        if (!is_prebuilt and !std.mem.eql(u8, kind_s, "source")) return error.InvalidReleaseMetadata;

        var ma: MetadataAsset = .{
            .name = try a.dupe(u8, name_s),
            .sha256 = sha_s[0..64].*,
            .is_prebuilt = is_prebuilt,
        };
        errdefer ma.deinit(a);
        if (ao.get("os")) |ov| {
            if (ov == .string and ov.string.len > 0) ma.os = try a.dupe(u8, ov.string);
        }
        if (ao.get("arch")) |arv| {
            if (arv == .string and arv.string.len > 0) ma.arch = try a.dupe(u8, arv.string);
        }
        try meta.assets.append(a, ma);
    }

    return meta;
}

/// Resolves and validates `release.json` + `SHA256SUMS` for a public release `tag`
/// against `expected_commit`, returning the verified archive download URL and SHA-256.
pub fn resolveVerifiedArchiveForRelease(
    a: Allocator,
    io: std.Io,
    release: *const PublicRelease,
    expected_commit: []const u8,
    target_os: []const u8,
    target_arch: []const u8,
    from_source: bool,
    tool_env: tools.EnvLookup,
) Error!?SelectedReleaseArchive {
    const meta_asset = release.findAsset("release.json") orelse return null;
    const sums_asset = release.findAsset("SHA256SUMS") orelse return null;
    try validateGithubApiBase(meta_asset.download_url);
    try validateGithubApiBase(sums_asset.download_url);

    var meta_res = try runGithubApiAlloc(a, io, "GitHub release.json fetch", meta_asset.download_url, tool_env);
    defer meta_res.deinit(a);
    const meta_http = try parseHttpResponse(meta_res.stdout);
    if (meta_http.status_code != 200) {
        reportApiHttpFailure(release.tag, meta_http);
        return error.CommandFailed;
    }

    var sums_res = try runGithubApiAlloc(a, io, "GitHub SHA256SUMS fetch", sums_asset.download_url, tool_env);
    defer sums_res.deinit(a);
    const sums_http = try parseHttpResponse(sums_res.stdout);
    if (sums_http.status_code != 200) {
        reportApiHttpFailure(release.tag, sums_http);
        return error.CommandFailed;
    }

    var meta = try parseReleaseMetadataJsonAlloc(a, meta_http.body);
    defer meta.deinit(a);

    if (!std.mem.eql(u8, meta.tag, release.tag) or !std.ascii.eqlIgnoreCase(meta.commit, expected_commit)) {
        std.debug.print(
            "qpk: release.json for '{s}' disagrees with tagged commit (got tag='{s}' commit='{s}', expected commit='{s}')\n",
            .{ release.tag, meta.tag, meta.commit, expected_commit },
        );
        return error.TagMoved;
    }

    var sums = publish_release.parseSha256SumsAlloc(a, sums_http.body) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidReleaseMetadata,
    };
    defer {
        var it = sums.iterator();
        while (it.next()) |kv| a.free(kv.key_ptr.*);
        sums.deinit(a);
    }

    // Verify release.json itself matches SHA256SUMS.
    const sums_meta_sha = sums.get("release.json") orelse return error.InvalidReleaseMetadata;
    const got_meta_sha = fsopen.sha256BytesHex(meta_http.body);
    if (!std.mem.eql(u8, &sums_meta_sha, &got_meta_sha)) {
        return error.ArchiveDigestMismatch;
    }

    const chosen = meta.selectArchive(target_os, target_arch, from_source) orelse return error.InvalidReleaseMetadata;
    const sums_arch_sha = sums.get(chosen.name) orelse return error.InvalidReleaseMetadata;
    if (!std.mem.eql(u8, &sums_arch_sha, &chosen.sha256)) {
        return error.ArchiveDigestMismatch;
    }

    const dl_asset = release.findAsset(chosen.name) orelse return error.InvalidReleaseMetadata;
    try validateGithubApiBase(dl_asset.download_url);

    const tag_d = try a.dupe(u8, meta.tag);
    errdefer a.free(tag_d);
    const com_d = try a.dupe(u8, meta.commit);
    errdefer a.free(com_d);
    const name_d = try a.dupe(u8, chosen.name);
    errdefer a.free(name_d);
    const url_d = try a.dupe(u8, dl_asset.download_url);
    return .{
        .tag = tag_d,
        .commit = com_d,
        .asset_name = name_d,
        .download_url = url_d,
        .sha256 = chosen.sha256,
        .is_prebuilt = chosen.is_prebuilt,
    };
}

fn directReleaseDownloadBaseAlloc(a: Allocator, slug: []const u8, api_base: []const u8) Allocator.Error![]u8 {
    if (std.mem.eql(u8, api_base, DEFAULT_GITHUB_API_BASE)) {
        return std.fmt.allocPrint(a, "https://github.com/{s}/releases/download", .{slug});
    }
    return std.fmt.allocPrint(a, "{s}/download", .{api_base});
}

/// Resolves and verifies a pinned release archive directly from GitHub's release asset
/// download URL (`https://github.com/<slug>/releases/download/<tag>/...`) with ZERO
/// `api.github.com` listing calls, used for locked and `--frozen` installs (#1549).
pub fn resolveVerifiedArchiveDirect(
    a: Allocator,
    io: std.Io,
    slug: []const u8,
    tag: []const u8,
    expected_commit: []const u8,
    target_os: []const u8,
    target_arch: []const u8,
    from_source: bool,
    locked_archive_name: ?[]const u8,
    pkg_name: []const u8,
    api_base_opt: ?[]const u8,
    tool_env: tools.EnvLookup,
) Error!?SelectedReleaseArchive {
    const base = (try resolveGithubApiBase(api_base_opt)) orelse return null;
    const dl_base = try directReleaseDownloadBaseAlloc(a, slug, base);
    defer a.free(dl_base);

    const meta_url = try std.fmt.allocPrint(a, "{s}/{s}/release.json", .{ dl_base, tag });
    defer a.free(meta_url);
    const sums_url = try std.fmt.allocPrint(a, "{s}/{s}/SHA256SUMS", .{ dl_base, tag });
    defer a.free(sums_url);
    try validateGithubApiBase(meta_url);
    try validateGithubApiBase(sums_url);

    var meta_res = try runGithubApiAlloc(a, io, "GitHub release.json fetch", meta_url, tool_env);
    defer meta_res.deinit(a);
    const meta_http = try parseHttpResponse(meta_res.stdout);
    if (meta_http.status_code == 404) return null;
    if (meta_http.status_code != 200) {
        reportApiHttpFailure(slug, meta_http);
        return error.CommandFailed;
    }

    var sums_res = try runGithubApiAlloc(a, io, "GitHub SHA256SUMS fetch", sums_url, tool_env);
    defer sums_res.deinit(a);
    const sums_http = try parseHttpResponse(sums_res.stdout);
    if (sums_http.status_code != 200) {
        reportApiHttpFailure(slug, sums_http);
        return error.CommandFailed;
    }

    var meta = try parseReleaseMetadataJsonAlloc(a, meta_http.body);
    defer meta.deinit(a);

    if (!std.mem.eql(u8, meta.tag, tag) or !std.ascii.eqlIgnoreCase(meta.commit, expected_commit)) {
        std.debug.print(
            "qpk: release.json for '{s}' disagrees with tagged commit (got tag='{s}' commit='{s}', expected commit='{s}')\n",
            .{ tag, meta.tag, meta.commit, expected_commit },
        );
        return error.TagMoved;
    }

    var sums = publish_release.parseSha256SumsAlloc(a, sums_http.body) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidReleaseMetadata,
    };
    defer {
        var it = sums.iterator();
        while (it.next()) |kv| a.free(kv.key_ptr.*);
        sums.deinit(a);
    }

    const sums_meta_sha = sums.get("release.json") orelse return error.InvalidReleaseMetadata;
    const got_meta_sha = fsopen.sha256BytesHex(meta_http.body);
    if (!std.mem.eql(u8, &sums_meta_sha, &got_meta_sha)) {
        return error.ArchiveDigestMismatch;
    }

    const chosen = (try meta.selectLockedArchive(
        locked_archive_name,
        pkg_name,
        target_os,
        target_arch,
        from_source,
    )) orelse return error.InvalidReleaseMetadata;
    const sums_arch_sha = sums.get(chosen.name) orelse return error.InvalidReleaseMetadata;
    if (!std.mem.eql(u8, &sums_arch_sha, &chosen.sha256)) {
        return error.ArchiveDigestMismatch;
    }

    const arch_url = try std.fmt.allocPrint(a, "{s}/{s}/{s}", .{ dl_base, tag, chosen.name });
    errdefer a.free(arch_url);
    try validateGithubApiBase(arch_url);

    const tag_d = try a.dupe(u8, meta.tag);
    errdefer a.free(tag_d);
    const com_d = try a.dupe(u8, meta.commit);
    errdefer a.free(com_d);
    const name_d = try a.dupe(u8, chosen.name);
    errdefer a.free(name_d);
    return .{
        .tag = tag_d,
        .commit = com_d,
        .asset_name = name_d,
        .download_url = arch_url,
        .sha256 = chosen.sha256,
        .is_prebuilt = chosen.is_prebuilt,
    };
}

/// Verifies a downloaded release archive against its expected 64-hex SHA-256 digest.
pub fn verifyDownloadedArchive(
    a: Allocator,
    dir_fd: fsopen.Fd,
    filename: []const u8,
    expected_hex: []const u8,
) Error!void {
    if (!isLowerHex64(expected_hex)) return error.ArchiveDigestMismatch;
    var f = fsopen.openFile(a, dir_fd, filename, .{ .source = .project, .max_bytes = std.math.maxInt(usize) }) catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        else => return error.IoFailed,
    };
    defer f.close();
    const got = fsopen.sha256StreamHex(&f) catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        else => return error.IoFailed,
    };
    if (!std.mem.eql(u8, &got, expected_hex)) {
        std.debug.print(
            "qpk: release archive '{s}' digest mismatch (got={s}, expected={s})\n",
            .{ filename, got, expected_hex },
        );
        return error.ArchiveDigestMismatch;
    }
}

fn parseTagCommitFromLsRemote(stdout: []const u8, tag: []const u8) ?[]const u8 {
    var lightweight: ?[]const u8 = null;
    var peeled: ?[]const u8 = null;
    var lines = std.mem.splitScalar(u8, stdout, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0) continue;
        const tab = std.mem.indexOfAny(u8, line, "\t ") orelse continue;
        const sha = std.mem.trim(u8, line[0..tab], " \t");
        const ref = std.mem.trim(u8, line[tab + 1 ..], " \t");
        if (!manifest.isFullCommitSha(sha)) continue;
        if (std.mem.startsWith(u8, ref, "refs/tags/")) {
            const tail = ref["refs/tags/".len..];
            if (std.mem.eql(u8, tail, tag)) {
                lightweight = sha;
            } else if (std.mem.endsWith(u8, tail, "^{}") and std.mem.eql(u8, tail[0 .. tail.len - 3], tag)) {
                peeled = sha;
            }
        }
    }
    return peeled orelse lightweight;
}

/// Verifies one release-pinned lock entry (`tag` / `archive_sha256`) against a pre-fetched
/// `git ls-remote` listing (`ls_remote_stdout`, fetched via `fetcher.GitListingCache`) and
/// the public release metadata + hosted archive bytes (#1549).
pub fn verifyFrozenEntryReleasePin(
    a: Allocator,
    io: std.Io,
    entry: *const manifest.LockEntry,
    slug: []const u8,
    git_url: []const u8,
    ls_remote_stdout: []const u8,
    target_os: []const u8,
    target_arch: []const u8,
    from_source: bool,
    api_base_opt: ?[]const u8,
    tool_env: tools.EnvLookup,
) Error!void {
    const tag = entry.tag orelse return;
    const expected_commit = entry.commit orelse return error.TagMoved;
    const got_sha = parseTagCommitFromLsRemote(ls_remote_stdout, tag) orelse {
        std.debug.print(
            "qpk: frozen pin failed for '{s}': tag '{s}' is missing from '{s}'\n",
            .{ entry.name, tag, git_url },
        );
        return error.TagMoved;
    };
    if (!std.ascii.eqlIgnoreCase(got_sha, expected_commit)) {
        std.debug.print(
            "qpk: frozen pin failed for '{s}': tag '{s}' moved (expected commit {s}, got {s})\n",
            .{ entry.name, tag, expected_commit, got_sha },
        );
        return error.TagMoved;
    }

    if (entry.archive_sha256) |expected_arch_sha| {
        var sel = (try resolveVerifiedArchiveDirect(
            a,
            io,
            slug,
            tag,
            expected_commit,
            target_os,
            target_arch,
            from_source,
            entry.archive_name,
            entry.name,
            api_base_opt,
            tool_env,
        )) orelse {
            std.debug.print("qpk: frozen pin failed for '{s}': public release '{s}' not found\n", .{ entry.name, tag });
            return error.ArchiveDigestMismatch;
        };
        defer sel.deinit(a);
        if (!std.ascii.eqlIgnoreCase(&sel.sha256, expected_arch_sha)) {
            std.debug.print(
                "qpk: frozen pin failed for '{s}': release '{s}' archive digest changed (locked={s}, remote={s})\n",
                .{ entry.name, tag, expected_arch_sha, sel.sha256 },
            );
            return error.ArchiveDigestMismatch;
        }

        // Re-download the hosted asset and stream-hash it so tampered asset bytes are caught even if metadata stayed stale.
        const tmp_dir_z = fsopen.makeTempDir(a, "/tmp", "qpk-frozen-verify-") catch |err| switch (err) {
            fsopen.Error.OutOfMemory => return error.OutOfMemory,
            else => return error.IoFailed,
        };
        defer a.free(tmp_dir_z);
        defer fsopen.deleteRelTreeBestEffort(a, tmp_dir_z);

        const dl_path = try std.fmt.allocPrint(a, "{s}/{s}", .{ tmp_dir_z, sel.asset_name });
        defer a.free(dl_path);
        tools.runVoid(a, io, .url_download, .{
            .url = sel.download_url,
            .out_path = dl_path,
            .env_lookup = tool_env,
        }) catch |err| switch (err) {
            tools.Error.OutOfMemory => return error.OutOfMemory,
            else => {
                std.debug.print(
                    "qpk: frozen pin download failed for '{s}' ({s}): {s}\n",
                    .{ entry.name, sel.download_url, @errorName(err) },
                );
                return error.CommandFailed;
            },
        };
        var vdir = fsopen.openDir(a, fsopen.CWD, tmp_dir_z, .{ .source = .typed, .max_bytes = 0 }) catch |err| switch (err) {
            fsopen.Error.OutOfMemory => return error.OutOfMemory,
            else => return error.IoFailed,
        };
        defer vdir.close();
        try verifyDownloadedArchive(a, vdir.fd, sel.asset_name, expected_arch_sha);
    }
}

test "error-path: validateGithubApiBase, resolveGithubApiBase, validateNextPageUrl, parseHttpResponse, parsePublicReleasesPageJsonAlloc, parsePublicReleasesJsonAlloc, collectReleaseTagPrefixesForPackageAlloc, filterListingByPublicReleasesAlloc, parseReleaseMetadataJsonAlloc, ReleaseMetadata.selectLockedArchive, checkSectionArchiveFlags, fetchPublicReleasesAlloc, ReleaseListingCache.getOrFetch, parseGithubTagVerificationJsonAlloc, fetchGithubTagVerificationAlloc, resolveVerifiedArchiveForRelease, resolveVerifiedArchiveDirect, verifyDownloadedArchive, verifyFrozenEntryReleasePin" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    try validateGithubApiBase("https://api.github.com");
    try validateGithubApiBase("http://127.0.0.1:8080");
    var tv = try parseGithubTagVerificationJsonAlloc(
        a,
        "{\"object\":{\"type\":\"commit\",\"sha\":\"1111111111111111111111111111111111111111\"},\"verification\":{\"verified\":true,\"reason\":\"valid\"}}",
    );
    defer tv.deinit(a);
    try std.testing.expect(tv.verified);
    try std.testing.expectError(error.CommandFailed, fetchGithubTagVerificationAlloc(a, io, "o/r", "1111111111111111111111111111111111111111", "off", .{}));
    try std.testing.expectEqual(@as(?SelectedReleaseArchive, null), try resolveVerifiedArchiveDirect(a, io, "o/r", "pkg-v0.1.0", "1111111111111111111111111111111111111111", "macos", "arm64", false, null, "pkg", "off", .{}));
    var rcache: ReleaseListingCache = .{};
    defer rcache.deinit(a);
    try std.testing.expectEqual(@as(?[]const PublicRelease, null), try rcache.getOrFetch(a, io, "o/r", "off", .{}));
    try std.testing.expectError(error.InsecureUrl, validateGithubApiBase("http://example.com"));
    try std.testing.expectError(error.InsecureUrl, validateGithubApiBase(""));

    // Production default (unset QPK_GITHUB_API_URL) ALWAYS targets api.github.com; only "off" opts out.
    try std.testing.expectEqualStrings(DEFAULT_GITHUB_API_BASE, (try resolveGithubApiBase(null)).?);
    try std.testing.expectEqual(@as(?[]const u8, null), try resolveGithubApiBase("off"));
    try std.testing.expectEqualStrings("http://127.0.0.1:9999", (try resolveGithubApiBase("http://127.0.0.1:9999/")).?);
    try std.testing.expectError(error.InsecureUrl, resolveGithubApiBase("http://evil.invalid"));

    try validateNextPageUrl("https://api.github.com", "https://api.github.com/repos/a/b/releases?page=2");
    try std.testing.expectError(
        error.InsecureUrl,
        validateNextPageUrl("https://api.github.com", "https://evil.example/repos/a/b/releases?page=2"),
    );

    // HTTP header & redirect & Link pagination parsing
    {
        const raw_http =
            "HTTP/1.1 301 Moved Permanently\r\nLocation: https://api.github.com/x\r\n\r\n" ++
            "HTTP/2 200 \r\nLink: <https://api.github.com/repos/a/b/releases?per_page=100&page=2>; rel=\"next\", <https://api.github.com/repos/a/b/releases?per_page=100&page=3>; rel=\"last\"\r\n\r\n" ++
            "[{\"tag_name\":\"demo-v0.1.0\",\"draft\":false,\"prerelease\":false}]";
        const resp = try parseHttpResponse(raw_http);
        try std.testing.expectEqual(@as(u16, 200), resp.status_code);
        try std.testing.expectEqualStrings("https://api.github.com/repos/a/b/releases?per_page=100&page=2", resp.next_link.?);
        try std.testing.expect(std.mem.startsWith(u8, resp.body, "["));
    }
    try std.testing.expectError(error.InvalidReleaseMetadata, parseHttpResponse("not-http"));

    try std.testing.expectError(error.InvalidReleaseMetadata, parsePublicReleasesJsonAlloc(a, "{}"));
    try std.testing.expectError(error.InvalidReleaseMetadata, parseReleaseMetadataJsonAlloc(a, "{\"schema\":2}"));

    const sample_releases =
        \\[
        \\  {"tag_name": "demo-v0.3.0-rc.1", "draft": false, "prerelease": true, "assets": []},
        \\  {"tag_name": "demo-v0.2.0", "draft": true, "prerelease": false, "assets": []},
        \\  {"tag_name": "demo-v0.1.0", "draft": false, "prerelease": false, "target_commitish": "0123456789abcdef0123456789abcdef01234567", "assets": [
        \\    {"name": "release.json", "browser_download_url": "http://127.0.0.1:1/release.json"},
        \\    {"name": "SHA256SUMS", "browser_download_url": "http://127.0.0.1:1/SHA256SUMS"}
        \\  ]},
        \\  {"tag_name": "qpk-v0.7.0", "draft": false, "prerelease": false, "assets": [
        \\    {"name": "quickpack-0.7.0-source.tar.gz", "browser_download_url": "http://127.0.0.1:1/quickpack-0.7.0-source.tar.gz"}
        \\  ]}
        \\]
    ;
    const sample_ls =
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\trefs/tags/demo-v0.2.0\n" ++
        "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\trefs/tags/demo-v0.3.0-rc.1\n" ++
        "0123456789abcdef0123456789abcdef01234567\trefs/tags/demo-v0.1.0\n";
    const sample_meta =
        \\{
        \\  "schema": 1,
        \\  "package": "demo",
        \\  "version": "0.1.0",
        \\  "tag": "demo-v0.1.0",
        \\  "commit": "0123456789abcdef0123456789abcdef01234567",
        \\  "source_archive": "demo-0.1.0-source.tar.gz",
        \\  "assets": [
        \\    {"name": "demo-0.1.0-source.tar.gz", "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef", "kind": "source"},
        \\    {"name": "demo-0.1.0-darwin-arm64.tar.gz", "sha256": "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210", "kind": "prebuilt", "os": "macos", "arch": "arm64"}
        \\  ]
        \\}
    ;

    const rels = try parsePublicReleasesJsonAlloc(a, sample_releases);
    defer freePublicReleases(a, rels);
    try std.testing.expectEqual(@as(usize, 2), rels.len);
    try std.testing.expectEqualStrings("demo-v0.1.0", rels[0].tag);
    try std.testing.expectEqualStrings("qpk-v0.7.0", rels[1].tag);

    const extra_prefixes = try collectReleaseTagPrefixesForPackageAlloc(a, rels, &.{"quickpack"});
    defer {
        for (extra_prefixes) |p| a.free(p);
        a.free(extra_prefixes);
    }
    try std.testing.expectEqual(@as(usize, 1), extra_prefixes.len);
    try std.testing.expectEqualStrings("qpk", extra_prefixes[0]);

    const filtered = (try filterListingByPublicReleasesAlloc(a, sample_ls, rels, &.{"demo"}, false)).?;
    defer a.free(filtered);
    try std.testing.expect(std.mem.indexOf(u8, filtered, "demo-v0.2.0") == null);
    try std.testing.expect(std.mem.indexOf(u8, filtered, "demo-v0.3.0-rc.1") == null);
    try std.testing.expect(std.mem.indexOf(u8, filtered, "demo-v0.1.0") != null);

    // Per-package release filter: in one repo where pkgA has a public release and pkgB has
    // only version tags, pkgA resolves only its released tag (ignoring unreleased pkgA-v2.0.0)
    // while pkgB gets null from the release filter and resolves its git tag cleanly.
    {
        const multi_ls =
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\trefs/tags/pkgA-v1.0.0\n" ++
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\trefs/tags/pkgA-v2.0.0\n" ++
            "cccccccccccccccccccccccccccccccccccccccc\trefs/tags/pkgB-v1.0.0\n" ++
            "dddddddddddddddddddddddddddddddddddddddd\trefs/tags/qpk-v0.7.0\n";
        const multi_rels = try parsePublicReleasesJsonAlloc(a,
            \\[
            \\  {"tag_name":"pkgA-v1.0.0","draft":false,"prerelease":false,"assets":[]},
            \\  {"tag_name":"qpk-v0.7.0","draft":false,"prerelease":false,"assets":[{"name":"qpk-0.7.0-source.tar.gz","browser_download_url":"https://github.com/o/r/releases/download/qpk-v0.7.0/qpk-0.7.0-source.tar.gz"}]}
            \\]
        );
        defer freePublicReleases(a, multi_rels);

        // pkgA has a public release -> filtered listing keeps only pkgA-v1.0.0, excludes unreleased pkgA-v2.0.0.
        const fl_a = (try filterListingByPublicReleasesAlloc(a, multi_ls, multi_rels, &.{"pkgA"}, false)).?;
        defer a.free(fl_a);
        var match_a = (try semver.selectTagForCommitsScoped(a, fl_a, &.{"^1.0.0 || ^2.0.0"}, &.{"pkgA"}, null, &.{}, false)).?;
        defer match_a.deinit(a);
        try std.testing.expectEqualStrings("pkgA-v1.0.0", match_a.tag);

        // pkgB has NO public release in the same repo -> returns null, caller falls back to raw_ls and resolves pkgB-v1.0.0.
        const fl_b = try filterListingByPublicReleasesAlloc(a, multi_ls, multi_rels, &.{"pkgB"}, false);
        try std.testing.expect(fl_b == null);
        const ls_b = fl_b orelse multi_ls;
        var match_b = (try semver.selectTagForCommitsScoped(a, ls_b, &.{"^1.0.0"}, &.{"pkgB"}, null, &.{}, false)).?;
        defer match_b.deinit(a);
        try std.testing.expectEqualStrings("pkgB-v1.0.0", match_b.tag);

        // Custom tag_prefix (qpk for quickpack) still resolves when extra prefix is in eff_scopes.
        const fl_qpk = (try filterListingByPublicReleasesAlloc(a, multi_ls, multi_rels, &.{ "quickpack", "qpk" }, false)).?;
        defer a.free(fl_qpk);
        var match_qpk = (try semver.selectTagForCommitsScoped(a, fl_qpk, &.{"^0.7.0"}, &.{ "quickpack", "qpk" }, null, &.{}, false)).?;
        defer match_qpk.deinit(a);
        try std.testing.expectEqualStrings("qpk-v0.7.0", match_qpk.tag);
    }

    var meta = try parseReleaseMetadataJsonAlloc(a, sample_meta);
    defer meta.deinit(a);
    try std.testing.expectEqualStrings("demo-0.1.0-darwin-arm64.tar.gz", meta.selectArchive("macos", "arm64", false).?.name);
    try std.testing.expectEqualStrings("demo-0.1.0-source.tar.gz", meta.selectArchive("macos", "arm64", true).?.name);
    try std.testing.expectEqualStrings("demo-0.1.0-source.tar.gz", meta.selectArchive("linux", "x86_64", false).?.name);
    // Locked archive_name remembers --from-source on plain install and rejects contradicting --from-source on prebuilt lock (#1651).
    try std.testing.expectEqualStrings(
        "demo-0.1.0-source.tar.gz",
        (try meta.selectLockedArchive("demo-0.1.0-source.tar.gz", "demo", "macos", "arm64", false)).?.name,
    );
    try std.testing.expectError(
        error.LockFlagConflict,
        meta.selectLockedArchive("demo-0.1.0-darwin-arm64.tar.gz", "demo", "macos", "arm64", true),
    );
    try std.testing.expectEqualStrings(
        "demo-0.1.0-darwin-arm64.tar.gz",
        (try meta.selectLockedArchive(null, "demo", "macos", "arm64", false)).?.name,
    );

    // Unset QPK_GITHUB_API_URL must NOT short-circuit when path_override is set (fails closed when curl is absent).
    try std.testing.expectError(
        error.CommandFailed,
        fetchPublicReleasesAlloc(a, io, "demo/repo", null, .{ .path_override = "/nonexistent" }),
    );
    // Explicit "off" opt-out returns null cleanly.
    try std.testing.expectEqual(
        @as(?[]PublicRelease, null),
        try fetchPublicReleasesAlloc(a, io, "demo/repo", "off", .{ .path_override = "/nonexistent" }),
    );
    // Invalid API base fails closed.
    try std.testing.expectError(
        error.InsecureUrl,
        fetchPublicReleasesAlloc(a, io, "demo/repo", "http://evil.invalid", .{}),
    );
    try std.testing.expectError(
        error.CommandFailed,
        resolveVerifiedArchiveForRelease(a, io, &rels[0], "0123456789abcdef0123456789abcdef01234567", "macos", "arm64", false, .{ .path_override = "/nonexistent" }),
    );

    // verifyDownloadedArchive error-path + happy-path
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_abs);
    try tmp.dir.writeFile(io, .{ .sub_path = "a.tar.gz", .data = "payload" });
    var td = try fsopen.openDir(a, fsopen.CWD, root_abs, .{ .source = .typed, .max_bytes = 0 });
    defer td.close();
    const good_hex = fsopen.sha256BytesHex("payload");
    try verifyDownloadedArchive(a, td.fd, "a.tar.gz", &good_hex);
    try std.testing.expectError(
        error.ArchiveDigestMismatch,
        verifyDownloadedArchive(a, td.fd, "a.tar.gz", "0000000000000000000000000000000000000000000000000000000000000000"),
    );

    var pinned_entry: manifest.LockEntry = .{
        .name = @constCast("demo"),
        .kind = .lib,
        .source = .github,
        .resolved = @constCast("github:demo/repo"),
        .commit = @constCast("0123456789abcdef0123456789abcdef01234567"),
        .tag = @constCast("demo-v0.1.0"),
        .sha256 = @constCast("sha256-tree-v2:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"),
    };
    try verifyFrozenEntryReleasePin(a, io, &pinned_entry, "demo/repo", "https://github.com/demo/repo.git", sample_ls, "macos", "arm64", false, "off", .{ .path_override = "/nonexistent" });

    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, io_arg: std.Io, dir_fd: fsopen.Fd, hex: *const [64]u8, r0: *const PublicRelease, pe: *const manifest.LockEntry) !void {
            try validateGithubApiBase("https://api.github.com");
            _ = try resolveGithubApiBase(null);
            try validateNextPageUrl("https://api.github.com", "https://api.github.com/repos/a/b/releases?page=2");
            _ = try parseHttpResponse("HTTP/1.1 200 OK\r\nLink: <https://api.github.com/p2>; rel=\"next\"\r\n\r\n[]");
            var page_list: std.ArrayListUnmanaged(PublicRelease) = .empty;
            defer {
                for (page_list.items) |*item| item.deinit(alloc);
                page_list.deinit(alloc);
            }
            _ = try parsePublicReleasesPageJsonAlloc(alloc, sample_releases, &page_list);
            const rs = try parsePublicReleasesJsonAlloc(alloc, sample_releases);
            defer freePublicReleases(alloc, rs);
            const prefs = try collectReleaseTagPrefixesForPackageAlloc(alloc, rs, &.{"quickpack"});
            for (prefs) |pr| alloc.free(pr);
            alloc.free(prefs);
            if (try filterListingByPublicReleasesAlloc(alloc, sample_ls, rs, &.{"demo"}, false)) |fl| alloc.free(fl);
            var m = try parseReleaseMetadataJsonAlloc(alloc, sample_meta);
            defer m.deinit(alloc);
            _ = try m.selectLockedArchive("demo-0.1.0-source.tar.gz", "demo", "macos", "arm64", false);
            var empty_sec: manifest.LockSection = .{
                .key = @constCast("cpu/macos/arm64"),
                .backend = @constCast("cpu"),
                .os = @constCast("macos"),
                .arch = @constCast("arm64"),
            };
            try checkSectionArchiveFlags(&empty_sec, true);
            try verifyDownloadedArchive(alloc, dir_fd, "a.tar.gz", hex);
            _ = try fetchPublicReleasesAlloc(alloc, io_arg, "demo/repo", "off", .{ .path_override = "/nonexistent" });
            var rc: ReleaseListingCache = .{};
            defer rc.deinit(alloc);
            _ = try rc.getOrFetch(alloc, io_arg, "demo/repo", "off", .{ .path_override = "/nonexistent" });
            var tv_res = try parseGithubTagVerificationJsonAlloc(
                alloc,
                "{\"object\":{\"type\":\"commit\",\"sha\":\"0123456789abcdef0123456789abcdef01234567\"},\"verification\":{\"verified\":true,\"reason\":\"valid\"}}",
            );
            tv_res.deinit(alloc);
            if (fetchGithubTagVerificationAlloc(alloc, io_arg, "demo/repo", "0123456789abcdef0123456789abcdef01234567", "off", .{ .path_override = "/nonexistent" })) |v| {
                var vc = v;
                vc.deinit(alloc);
            } else |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
            }
            if (resolveVerifiedArchiveDirect(alloc, io_arg, "demo/repo", "demo-v0.1.0", "0123456789abcdef0123456789abcdef01234567", "macos", "arm64", false, null, "demo", "off", .{ .path_override = "/nonexistent" })) |opt| {
                if (opt) |s| {
                    var sc = s;
                    sc.deinit(alloc);
                }
            } else |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
            }
            if (resolveVerifiedArchiveForRelease(alloc, io_arg, r0, "0123456789abcdef0123456789abcdef01234567", "macos", "arm64", false, .{ .path_override = "/nonexistent" })) |opt| {
                if (opt) |s| {
                    var sc = s;
                    sc.deinit(alloc);
                }
            } else |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
            }
            try verifyFrozenEntryReleasePin(alloc, io_arg, pe, "demo/repo", "https://github.com/demo/repo.git", sample_ls, "macos", "arm64", false, "off", .{ .path_override = "/nonexistent" });
        }
    }.body, .{ io, td.fd, &good_hex, &rels[0], &pinned_entry });
    try std.testing.expect(runs >= 4);
}

test "runGithubApiAlloc: non-zero curl exit and missing tool return CommandFailed cleanly" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);
    try tmp.dir.writeFile(io, .{
        .sub_path = "curl",
        .data = "#!/bin/sh\necho 'simulated curl transport error' >&2\nexit 28\n",
        .flags = .{ .permissions = std.Io.File.Permissions.fromMode(0o755) },
    });

    try std.testing.expectError(
        error.CommandFailed,
        fetchPublicReleasesAlloc(a, io, "demo/repo", "http://127.0.0.1:1", .{ .path_override = tmp_abs }),
    );
    try std.testing.expectError(
        error.CommandFailed,
        fetchPublicReleasesAlloc(a, io, "demo/repo", "http://127.0.0.1:1", .{ .path_override = "/nonexistent" }),
    );
}
