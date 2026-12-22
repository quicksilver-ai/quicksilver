// SPDX-License-Identifier: Apache-2.0
//! Single-owner `quickpack.yaml` dependency section schema and GitHub repo normalization
//! shared between `quickpack` (`manifest.zig`) and `package-deps-check` (`package_deps_check.zig`).

const std = @import("std");

pub const DEFAULT_QS_REPO = "https://github.com/quicksilver-ai/quicksilver";
pub const QUICKSILVER_GITHUB_SLUG = "quicksilver-ai/quicksilver";

pub const DepKind = enum {
    backend,
    weight,
    kernel,
    model,
    lib,
    asset,

    pub const ALL = [_]DepKind{ .backend, .weight, .kernel, .model, .lib, .asset };

    pub const SECTION_KEYS: [ALL.len][]const u8 = blk: {
        var keys: [ALL.len][]const u8 = undefined;
        for (ALL, 0..) |k, i| keys[i] = k.sectionPrefix();
        break :blk keys;
    };

    comptime {
        std.debug.assert(SECTION_KEYS.len == ALL.len);
    }

    pub fn fromString(s: []const u8) ?DepKind {
        inline for (ALL) |k| {
            if (std.mem.eql(u8, s, @tagName(k)) or std.mem.eql(u8, s, k.sectionPrefix())) return k;
        }
        return null;
    }

    pub fn sectionPrefix(self: DepKind) []const u8 {
        return switch (self) {
            .backend => "backends",
            .weight => "weights",
            .kernel => "kernels",
            .model => "models",
            .lib => "libs",
            .asset => "assets",
        };
    }

    pub fn storeSubdir(self: DepKind) []const u8 {
        return self.sectionPrefix();
    }

    pub fn envPrefix(self: DepKind) []const u8 {
        return switch (self) {
            .backend => "QPK_BACKEND_",
            .weight => "QPK_WEIGHT_",
            .kernel => "QPK_KERNEL_",
            .model => "QPK_MODEL_",
            .lib => "QPK_LIB_",
            .asset => "QPK_ASSET_",
        };
    }
};

/// Every top-level dependency section key recognized by `Manifest.parseFromYaml`.
pub const DEP_SECTION_KEYS = DepKind.SECTION_KEYS ++ [_][]const u8{"dependencies"};

fn stripPrefixIgnoreCase(s: []const u8, prefix: []const u8) ?[]const u8 {
    if (s.len < prefix.len) return null;
    if (std.ascii.eqlIgnoreCase(s[0..prefix.len], prefix)) return s[prefix.len..];
    return null;
}

fn isGithubHost(host_raw: []const u8) bool {
    var host = host_raw;
    if (std.mem.lastIndexOfScalar(u8, host, '@')) |at| {
        host = host[at + 1 ..];
    }
    if (std.mem.indexOfScalar(u8, host, ':')) |colon| {
        host = host[0..colon];
    }
    return std.ascii.eqlIgnoreCase(host, "github.com") or
        std.ascii.eqlIgnoreCase(host, "www.github.com") or
        std.ascii.eqlIgnoreCase(host, "ssh.github.com");
}

/// Extracts the normalized `owner/repo` slice from any GitHub repo/URL/shorthand form
/// (`owner/repo`, `https://github.com/owner/repo.git`, `git+https://...`, `ssh://git@github.com/...`,
/// `git@github.com:owner/repo.git`, `github:owner/repo//subdir@ref`), or `null` if not a GitHub spec.
pub fn extractGithubSlug(raw_in: []const u8) ?[]const u8 {
    var s = std.mem.trim(u8, raw_in, " \t\r\n");
    if (s.len == 0) return null;

    // Strip shorthand `git+`, `git:`, `github:` prefixes.
    var saw_github_scheme = false;
    if (stripPrefixIgnoreCase(s, "git+")) |rest| {
        s = rest;
    } else if (stripPrefixIgnoreCase(s, "github:")) |rest| {
        s = rest;
        saw_github_scheme = true;
    } else if (stripPrefixIgnoreCase(s, "git:")) |rest| {
        if (std.mem.indexOf(u8, rest, "://") != null) s = rest;
    }

    // Strip `#fragment`, `@ref` (only when not part of `user@host`), and `//subdir` from path tail.
    if (std.mem.indexOfScalar(u8, s, '#')) |hash| s = s[0..hash];

    var path_part: []const u8 = undefined;
    if (std.mem.indexOf(u8, s, "://")) |scheme_end| {
        const scheme = s[0..scheme_end];
        if (!std.ascii.eqlIgnoreCase(scheme, "https") and
            !std.ascii.eqlIgnoreCase(scheme, "http") and
            !std.ascii.eqlIgnoreCase(scheme, "ssh") and
            !std.ascii.eqlIgnoreCase(scheme, "git"))
        {
            return null;
        }
        const after = s[scheme_end + 3 ..];
        const slash = std.mem.indexOfScalar(u8, after, '/') orelse return null;
        const authority = after[0..slash];
        if (!isGithubHost(authority)) return null;
        path_part = after[slash + 1 ..];
    } else if (!saw_github_scheme and std.mem.indexOfScalar(u8, s, ':') != null) {
        // SCP-style `git@github.com:owner/repo.git`
        const colon = std.mem.indexOfScalar(u8, s, ':').?;
        const authority = s[0..colon];
        if (!isGithubHost(authority)) return null;
        path_part = s[colon + 1 ..];
    } else {
        // Bare `owner/repo` or `github:owner/repo...`
        path_part = s;
    }

    // Strip trailing `@ref` or `//subdir` from path_part.
    if (std.mem.indexOf(u8, path_part, "//")) |dbl| path_part = path_part[0..dbl];
    if (std.mem.indexOfScalar(u8, path_part, '@')) |at| path_part = path_part[0..at];
    path_part = std.mem.trim(u8, path_part, "/");
    if (path_part.len >= 4 and std.ascii.eqlIgnoreCase(path_part[path_part.len - 4 ..], ".git")) {
        path_part = path_part[0 .. path_part.len - 4];
    }
    path_part = std.mem.trimEnd(u8, path_part, "/");

    // Must be `owner/repo` (exactly one `/`, non-empty segments).
    const slash = std.mem.indexOfScalar(u8, path_part, '/') orelse return null;
    if (slash == 0 or slash + 1 >= path_part.len) return null;
    if (std.mem.indexOfScalar(u8, path_part[slash + 1 ..], '/') != null) return null;
    return path_part;
}

/// Returns true iff `raw` identifies the Quicksilver monorepo (`quicksilver-ai/quicksilver`)
/// in any supported bare, HTTPS, HTTP, SSH, SCP, or shorthand form (case-insensitive).
pub fn isQuicksilverRepo(raw: []const u8) bool {
    const slug = extractGithubSlug(raw) orelse return false;
    return std.ascii.eqlIgnoreCase(slug, QUICKSILVER_GITHUB_SLUG);
}
