// SPDX-License-Identifier: Apache-2.0
//! Single owner of pinned GitHub Release publishing (`qpk publish --apply`, #1549).
//!
//! Per-package state machine (each package completes independently; one failure never
//! leaves another half-published):
//! 1. Preflight: clean worktree, HEAD on remote default branch, non-TTY `--yes` gate, `gh` available.
//! 2. Build deterministic `<pkg>-<ver>-source.tar.gz` (from ODB HEAD tree, always including
//!    license/notice files), `release.json`, `SHA256SUMS`, and optional `SHA256SUMS.sig`.
//! 3. Immutability & resume check: refuse if public release already exists or tag moved;
//!    resume existing draft only when tag, commit, and any already-uploaded asset digests match.
//! 4. Create signed annotated tag (`git tag -s`) and push it (`git push <remote> refs/tags/<tag>`).
//! 5. Create draft release (`gh release create --draft`), upload all assets, re-download every
//!    asset and compare every SHA-256 byte-for-byte, and only then flip the draft public.

const std = @import("std");
const fsopen = @import("fsopen");
const qsgate = @import("qsgate");
const quickterm = @import("quickterm");
const manifest = @import("manifest.zig");
const release_fetch = @import("release_fetch.zig");
const tools = @import("tools.zig");

const Allocator = std.mem.Allocator;

pub const Error = error{
    OutOfMemory,
    InvalidArgs,
    ConfirmationRequired,
    DirtyWorktree,
    NotOnDefaultBranch,
    GhNotAvailable,
    TagMoved,
    UnsignedTag,
    ReleaseAlreadyPublished,
    ReleaseTagMismatch,
    ReleaseAssetMismatch,
    InvalidAsset,
    InvalidChecksums,
    CommandFailed,
    IoFailed,
};

pub const AssetKind = enum {
    source,
    prebuilt,
    metadata,
    checksums,
    signature,

    pub fn label(self: AssetKind) []const u8 {
        return switch (self) {
            .source => "source",
            .prebuilt => "prebuilt",
            .metadata => "metadata",
            .checksums => "checksums",
            .signature => "signature",
        };
    }
};

pub const AssetSpec = struct {
    name: []u8,
    path: []u8,
    sha256: [64]u8,
    kind: AssetKind,
    os: ?[]const u8 = null,
    arch: ?[]const u8 = null,

    pub fn deinit(self: *AssetSpec, a: Allocator) void {
        a.free(self.name);
        a.free(self.path);
    }
};

pub const PackagePlan = struct {
    rel: []const u8,
    name: []const u8,
    version: []const u8,
    tag: []const u8,
    commit: []const u8,
    pkg_dir: []const u8,
    repo_root_tree: []const u8,
};

pub const PublishPackageOptions = struct {
    worktree_top: []const u8,
    stage_dir: []const u8,
    remote: []const u8 = "origin",
    extra_assets: []const []const u8 = &.{},
    sign_key: ?[]const u8 = null,
    github_api_url: ?[]const u8 = null,
    tool_env: tools.EnvLookup,
};

pub const PlatformInfo = struct {
    os: ?[]const u8 = null,
    arch: ?[]const u8 = null,
};

pub const PublishOutcome = struct {
    resumed_draft: bool = false,
    asset_count: usize = 0,
};

pub const RemoteReleaseState = union(enum) {
    absent,
    public,
    draft: struct {
        target_commitish: ?[]u8 = null,
        has_assets: bool = false,
    },

    pub fn deinit(self: *RemoteReleaseState, a: Allocator) void {
        switch (self.*) {
            .draft => |d| if (d.target_commitish) |tc| a.free(tc),
            .absent, .public => {},
        }
    }
};

pub fn parseAssetPlatform(asset_name: []const u8) PlatformInfo {
    const patterns = [_]struct { needle: []const u8, os: []const u8, arch: []const u8 }{
        .{ .needle = "-darwin-arm64", .os = "macos", .arch = "arm64" },
        .{ .needle = "-macos-arm64", .os = "macos", .arch = "arm64" },
        .{ .needle = "-darwin-x86_64", .os = "macos", .arch = "x86_64" },
        .{ .needle = "-linux-x86_64", .os = "linux", .arch = "x86_64" },
        .{ .needle = "-linux-arm64", .os = "linux", .arch = "arm64" },
        .{ .needle = "-linux-aarch64", .os = "linux", .arch = "arm64" },
        .{ .needle = "-windows-x86_64", .os = "windows", .arch = "x86_64" },
        .{ .needle = "-windows-arm64", .os = "windows", .arch = "arm64" },
    };
    for (patterns) |p| {
        if (std.mem.indexOf(u8, asset_name, p.needle) != null) {
            return .{ .os = p.os, .arch = p.arch };
        }
    }
    return .{};
}

fn writeJsonString(w: *std.Io.Writer, s: []const u8) !void {
    try w.writeByte('"');
    for (s) |c| {
        switch (c) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            else => {
                if (c < 0x20) {
                    try w.print("\\u{x:0>4}", .{c});
                } else {
                    try w.writeByte(c);
                }
            },
        }
    }
    try w.writeByte('"');
}

pub fn formatReleaseJsonAlloc(
    a: Allocator,
    plan: PackagePlan,
    source_name: []const u8,
    assets: []const AssetSpec,
) Allocator.Error![]u8 {
    const order = try a.alloc(usize, assets.len);
    defer a.free(order);
    for (order, 0..) |*slot, i| slot.* = i;
    std.mem.sort(usize, order, assets, struct {
        fn lessThan(items: []const AssetSpec, i: usize, j: usize) bool {
            return std.mem.order(u8, items[i].name, items[j].name) == .lt;
        }
    }.lessThan);

    var aw: std.Io.Writer.Allocating = .init(a);
    errdefer aw.deinit();
    const w = &aw.writer;

    w.writeAll("{\n  \"schema\": 1,\n  \"package\": ") catch return error.OutOfMemory;
    writeJsonString(w, plan.name) catch return error.OutOfMemory;
    w.writeAll(",\n  \"version\": ") catch return error.OutOfMemory;
    writeJsonString(w, plan.version) catch return error.OutOfMemory;
    w.writeAll(",\n  \"tag\": ") catch return error.OutOfMemory;
    writeJsonString(w, plan.tag) catch return error.OutOfMemory;
    w.writeAll(",\n  \"commit\": ") catch return error.OutOfMemory;
    writeJsonString(w, plan.commit) catch return error.OutOfMemory;
    w.writeAll(",\n  \"source_archive\": ") catch return error.OutOfMemory;
    writeJsonString(w, source_name) catch return error.OutOfMemory;
    w.writeAll(",\n  \"assets\": [") catch return error.OutOfMemory;

    var emitted: usize = 0;
    for (order) |idx| {
        const asset = assets[idx];
        if (asset.kind != .source and asset.kind != .prebuilt) continue;
        if (emitted > 0) w.writeByte(',') catch return error.OutOfMemory;
        w.writeAll("\n    {\n      \"name\": ") catch return error.OutOfMemory;
        writeJsonString(w, asset.name) catch return error.OutOfMemory;
        w.writeAll(",\n      \"sha256\": ") catch return error.OutOfMemory;
        writeJsonString(w, &asset.sha256) catch return error.OutOfMemory;
        w.writeAll(",\n      \"kind\": ") catch return error.OutOfMemory;
        writeJsonString(w, asset.kind.label()) catch return error.OutOfMemory;
        if (asset.os) |os_s| {
            w.writeAll(",\n      \"os\": ") catch return error.OutOfMemory;
            writeJsonString(w, os_s) catch return error.OutOfMemory;
        }
        if (asset.arch) |arch_s| {
            w.writeAll(",\n      \"arch\": ") catch return error.OutOfMemory;
            writeJsonString(w, arch_s) catch return error.OutOfMemory;
        }
        w.writeAll("\n    }") catch return error.OutOfMemory;
        emitted += 1;
    }
    if (emitted > 0) w.writeAll("\n  ") catch return error.OutOfMemory;
    w.writeAll("]\n}\n") catch return error.OutOfMemory;
    return aw.toOwnedSlice();
}

pub fn formatSha256SumsAlloc(a: Allocator, assets: []const AssetSpec) Allocator.Error![]u8 {
    const order = try a.alloc(usize, assets.len);
    defer a.free(order);
    for (order, 0..) |*slot, i| slot.* = i;
    std.mem.sort(usize, order, assets, struct {
        fn lessThan(items: []const AssetSpec, i: usize, j: usize) bool {
            return std.mem.order(u8, items[i].name, items[j].name) == .lt;
        }
    }.lessThan);

    var aw: std.Io.Writer.Allocating = .init(a);
    errdefer aw.deinit();
    const w = &aw.writer;
    for (order) |idx| {
        const asset = assets[idx];
        if (asset.kind == .checksums or asset.kind == .signature) continue;
        w.print("{s}  {s}\n", .{ asset.sha256, asset.name }) catch return error.OutOfMemory;
    }
    return aw.toOwnedSlice();
}

fn isLowerHex64(s: []const u8) bool {
    if (s.len != 64) return false;
    for (s) |c| {
        if (!((c >= '0' and c <= '9') or (c >= 'a' and c <= 'f'))) return false;
    }
    return true;
}

pub fn parseSha256SumsAlloc(a: Allocator, text: []const u8) Error!std.StringArrayHashMapUnmanaged([64]u8) {
    var out: std.StringArrayHashMapUnmanaged([64]u8) = .empty;
    errdefer {
        var it = out.iterator();
        while (it.next()) |kv| a.free(kv.key_ptr.*);
        out.deinit(a);
    }

    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (line.len == 0) continue;
        if (line.len < 67 or line[64] != ' ' or line[65] != ' ') return error.InvalidChecksums;
        const hex = line[0..64];
        const name = line[66..];
        if (!isLowerHex64(hex) or !manifest.isSafeName(name)) return error.InvalidChecksums;
        if (out.get(name) != null) return error.InvalidChecksums;
        const key_dup = try a.dupe(u8, name);
        errdefer a.free(key_dup);
        try out.put(a, key_dup, hex[0..64].*);
    }
    return out;
}

pub fn parseRemoteReleaseJson(a: Allocator, raw_json: []const u8) Error!RemoteReleaseState {
    var parsed = std.json.parseFromSlice(std.json.Value, a, raw_json, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.CommandFailed,
    };
    defer parsed.deinit();

    const obj = switch (parsed.value) {
        .object => |o| o,
        else => return error.CommandFailed,
    };
    const is_draft_val = obj.get("isDraft") orelse return error.CommandFailed;
    const is_draft = switch (is_draft_val) {
        .bool => |b| b,
        else => return error.CommandFailed,
    };
    if (!is_draft) return .public;

    var tc_dup: ?[]u8 = null;
    errdefer if (tc_dup) |s| a.free(s);
    if (obj.get("targetCommitish")) |tc_val| {
        if (tc_val == .string and tc_val.string.len > 0) {
            tc_dup = try a.dupe(u8, tc_val.string);
        }
    }
    var has_assets = false;
    if (obj.get("assets")) |av| {
        if (av == .array and av.array.items.len > 0) has_assets = true;
    }
    return .{ .draft = .{ .target_commitish = tc_dup, .has_assets = has_assets } };
}

fn parseRemoteSymrefBranch(stdout: []const u8) ?struct { branch: []const u8, sha: ?[]const u8 } {
    var branch: ?[]const u8 = null;
    var sha: ?[]const u8 = null;
    var it = std.mem.splitScalar(u8, stdout, '\n');
    while (it.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0) continue;
        if (std.mem.startsWith(u8, line, "ref: refs/heads/")) {
            const tab = std.mem.indexOfScalar(u8, line, '\t') orelse continue;
            if (std.mem.eql(u8, line[tab + 1 ..], "HEAD")) {
                branch = line["ref: refs/heads/".len..tab];
            }
        } else {
            const tab = std.mem.indexOfScalar(u8, line, '\t') orelse continue;
            if (std.mem.eql(u8, line[tab + 1 ..], "HEAD")) {
                const candidate = line[0..tab];
                if (manifest.isFullCommitSha(candidate)) sha = candidate;
            }
        }
    }
    const b = branch orelse return null;
    return .{ .branch = b, .sha = sha };
}

fn parseRemoteTagCommit(stdout: []const u8, tag: []const u8) ?[]const u8 {
    var lightweight: ?[]const u8 = null;
    var peeled: ?[]const u8 = null;
    var it = std.mem.splitScalar(u8, stdout, '\n');
    while (it.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0) continue;
        const tab = std.mem.indexOfScalar(u8, line, '\t') orelse continue;
        const sha = line[0..tab];
        const ref = line[tab + 1 ..];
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

/// Returns the unpeeled `refs/tags/<tag>` object SHA (the tag object SHA for annotated tags)
/// from `git ls-remote` output.
pub fn parseRemoteTagObjectSha(stdout: []const u8, tag: []const u8) ?[]const u8 {
    var it = std.mem.splitScalar(u8, stdout, '\n');
    while (it.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0) continue;
        const tab = std.mem.indexOfScalar(u8, line, '\t') orelse continue;
        const sha = line[0..tab];
        const ref = line[tab + 1 ..];
        if (!manifest.isFullCommitSha(sha)) continue;
        if (std.mem.startsWith(u8, ref, "refs/tags/")) {
            const tail = ref["refs/tags/".len..];
            if (std.mem.eql(u8, tail, tag)) return sha;
        }
    }
    return null;
}

fn runOk(res: tools.RunResult) bool {
    return res.status == .exited and res.status.exited == 0;
}

fn mapToolsErr(err: tools.Error) Error {
    return switch (err) {
        tools.Error.OutOfMemory => error.OutOfMemory,
        tools.Error.ToolNotFound => error.GhNotAvailable,
        else => error.CommandFailed,
    };
}

fn mapFsErr(err: fsopen.Error) Error {
    return switch (err) {
        fsopen.Error.OutOfMemory => error.OutOfMemory,
        else => error.IoFailed,
    };
}

/// Single-owner audited `.typed` anchor for staging/verifying release files on disk.
fn openTypedDir(a: Allocator, path: []const u8, create: bool) Error!fsopen.Dir {
    if (create) {
        return fsopen.makeDirBeneath(a, fsopen.CWD, path, .{ .source = .typed, .max_bytes = 0 }) catch |err| return mapFsErr(err);
    }
    return fsopen.openDir(a, fsopen.CWD, path, .{ .source = .typed, .max_bytes = 0 }) catch |err| return mapFsErr(err);
}

fn hashFileInDir(a: Allocator, dir_fd: fsopen.Fd, name: []const u8) Error![64]u8 {
    var f = fsopen.openFile(a, dir_fd, name, .{ .source = .project, .max_bytes = std.math.maxInt(usize) }) catch |err| return mapFsErr(err);
    defer f.close();
    return fsopen.sha256StreamHex(&f) catch |err| return mapFsErr(err);
}

/// Step 1 preflight for `qpk publish --apply`:
/// - Requires `--yes` when stdin is not a TTY.
/// - Requires clean git working tree.
/// - Requires HEAD to be on the remote's default branch (and not behind its tip).
/// - Requires `gh` CLI on PATH.
pub fn ensurePublishPreflight(
    a: Allocator,
    io: std.Io,
    worktree_top: []const u8,
    head_sha: []const u8,
    remote: []const u8,
    assume_yes: bool,
    tool_env: tools.EnvLookup,
) Error!void {
    if (!assume_yes and !quickterm.stdinIsTty()) {
        std.debug.print("qpk publish --apply: non-interactive stdin requires --yes\n", .{});
        return error.ConfirmationRequired;
    }

    var st_res = tools.run(a, io, .git_publish_remote, .{
        .git_dir = worktree_top,
        .git_args = &.{ "status", "--porcelain" },
        .env_lookup = tool_env,
    }) catch |err| return mapToolsErr(err);
    defer st_res.deinit(a);
    if (!runOk(st_res)) {
        std.debug.print("qpk publish: git status failed: {s}\n", .{std.mem.trim(u8, st_res.stderr, " \t\r\n")});
        return error.CommandFailed;
    }
    if (std.mem.trim(u8, st_res.stdout, " \t\r\n").len != 0) {
        std.debug.print("qpk publish --apply: working tree is not clean; commit or stash changes before publishing\n", .{});
        return error.DirtyWorktree;
    }

    var sym_res = tools.run(a, io, .git_publish_remote, .{
        .git_dir = worktree_top,
        .git_args = &.{ "ls-remote", "--symref", remote, "HEAD" },
        .env_lookup = tool_env,
    }) catch |err| return mapToolsErr(err);
    defer sym_res.deinit(a);
    if (!runOk(sym_res)) {
        std.debug.print("qpk publish --apply: failed to query remote '{s}' HEAD: {s}\n", .{ remote, std.mem.trim(u8, sym_res.stderr, " \t\r\n") });
        return error.NotOnDefaultBranch;
    }
    const default_info = parseRemoteSymrefBranch(sym_res.stdout) orelse {
        std.debug.print("qpk publish --apply: could not determine default branch for remote '{s}'\n", .{remote});
        return error.NotOnDefaultBranch;
    };

    var br_res = tools.run(a, io, .git_publish_remote, .{
        .git_dir = worktree_top,
        .git_args = &.{ "rev-parse", "--abbrev-ref", "HEAD" },
        .env_lookup = tool_env,
    }) catch |err| return mapToolsErr(err);
    defer br_res.deinit(a);
    const cur_branch = std.mem.trim(u8, br_res.stdout, " \t\r\n");
    const is_detached = std.mem.eql(u8, cur_branch, "HEAD");
    if (!runOk(br_res) or (!is_detached and !std.mem.eql(u8, cur_branch, default_info.branch))) {
        std.debug.print(
            "qpk publish --apply: HEAD is on branch '{s}', but remote '{s}' default branch is '{s}'\n",
            .{ cur_branch, remote, default_info.branch },
        );
        return error.NotOnDefaultBranch;
    }

    if (default_info.sha) |remote_sha| {
        if (!std.mem.eql(u8, remote_sha, head_sha)) {
            var anc_res = tools.run(a, io, .git_publish_remote, .{
                .git_dir = worktree_top,
                .git_args = &.{ "merge-base", "--is-ancestor", head_sha, remote_sha },
                .env_lookup = tool_env,
            }) catch |err| return mapToolsErr(err);
            defer anc_res.deinit(a);
            if (!runOk(anc_res)) {
                std.debug.print(
                    "qpk publish --apply: HEAD ({s}) is not on '{s}/{s}' ({s}); push to default branch first\n",
                    .{ head_sha, remote, default_info.branch, remote_sha },
                );
                return error.NotOnDefaultBranch;
            }
        }
    } else if (is_detached) {
        std.debug.print(
            "qpk publish --apply: detached HEAD cannot be verified against empty remote '{s}/{s}'\n",
            .{ remote, default_info.branch },
        );
        return error.NotOnDefaultBranch;
    }

    var gh_res = tools.run(a, io, .gh_release, .{
        .cwd = .{ .path = worktree_top },
        .tool_args = &.{"--version"},
        .env_lookup = tool_env,
    }) catch |err| return mapToolsErr(err);
    defer gh_res.deinit(a);
    if (!runOk(gh_res)) {
        std.debug.print("qpk publish --apply: `gh` CLI is required for publishing GitHub releases\n", .{});
        return error.GhNotAvailable;
    }
}

fn isSlugComponent(s: []const u8) bool {
    if (s.len == 0 or s.len > 128) return false;
    if (std.mem.eql(u8, s, ".") or std.mem.eql(u8, s, "..")) return false;
    for (s) |c| {
        const ok = (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9') or c == '.' or c == '_' or c == '-';
        if (!ok) return false;
    }
    return true;
}

/// Extracts `owner/repo` from a GitHub remote URL (`https://github.com/owner/repo(.git)`,
/// `git@github.com:owner/repo(.git)`, `ssh://git@github.com/owner/repo(.git)`).
/// Returns `null` for non-GitHub or local `file://` remotes.
pub fn parseGithubRepoSlugFromRemoteUrl(raw_url: []const u8) ?[]const u8 {
    const trimmed = std.mem.trim(u8, raw_url, " \t\r\n");
    var tail: []const u8 = undefined;
    if (std.mem.startsWith(u8, trimmed, "https://github.com/")) {
        tail = trimmed["https://github.com/".len..];
    } else if (std.mem.startsWith(u8, trimmed, "http://github.com/")) {
        tail = trimmed["http://github.com/".len..];
    } else if (std.mem.startsWith(u8, trimmed, "git@github.com:")) {
        tail = trimmed["git@github.com:".len..];
    } else if (std.mem.startsWith(u8, trimmed, "ssh://git@github.com/")) {
        tail = trimmed["ssh://git@github.com/".len..];
    } else {
        return null;
    }
    tail = std.mem.trimEnd(u8, tail, "/");
    if (std.mem.endsWith(u8, tail, ".git")) {
        tail = tail[0 .. tail.len - 4];
    }
    const slash = std.mem.indexOfScalar(u8, tail, '/') orelse return null;
    const owner = tail[0..slash];
    const repo = tail[slash + 1 ..];
    if (std.mem.indexOfScalar(u8, repo, '/') != null) return null;
    if (!isSlugComponent(owner) or !isSlugComponent(repo)) return null;
    return tail;
}

fn resolveRemoteRepoSlugAlloc(
    a: Allocator,
    io: std.Io,
    worktree_top: []const u8,
    remote: []const u8,
    tool_env: tools.EnvLookup,
) Error!?[]u8 {
    // Prefer raw configured `remote.<name>.url` so local `url.*.insteadOf` rewrites
    // do not hide the canonical `owner/repo` slug when binding `gh --repo`.
    const cfg_key = try std.fmt.allocPrint(a, "remote.{s}.url", .{remote});
    defer a.free(cfg_key);
    var cfg_res = tools.run(a, io, .git_publish, .{
        .git_dir = worktree_top,
        .git_args = &.{ "config", "--get", cfg_key },
        .env_lookup = tool_env,
    }) catch |err| return mapToolsErr(err);
    defer cfg_res.deinit(a);
    if (runOk(cfg_res)) {
        if (parseGithubRepoSlugFromRemoteUrl(cfg_res.stdout)) |slug| {
            return try a.dupe(u8, slug);
        }
    }

    var url_res = tools.run(a, io, .git_publish_remote, .{
        .git_dir = worktree_top,
        .git_args = &.{ "remote", "get-url", remote },
        .env_lookup = tool_env,
    }) catch |err| return mapToolsErr(err);
    defer url_res.deinit(a);
    if (!runOk(url_res)) return null;
    const slug = parseGithubRepoSlugFromRemoteUrl(url_res.stdout) orelse return null;
    return try a.dupe(u8, slug);
}

fn tagObjectHasSignature(raw_tag: []const u8) bool {
    return std.mem.indexOf(u8, raw_tag, "-----BEGIN SSH SIGNATURE-----") != null or
        std.mem.indexOf(u8, raw_tag, "-----BEGIN PGP SIGNATURE-----") != null or
        std.mem.indexOf(u8, raw_tag, "-----BEGIN SIGNED MESSAGE-----") != null;
}

/// Verifies locally that `refs/tags/<tag>` is an annotated tag object targeting
/// `expected_commit` and carrying a cryptographic signature block (refusing lightweight
/// tags and unsigned annotated tags before pushing), and returns its unpeeled tag object SHA.
/// Cryptographic signature trust is verified against GitHub after push (`verifyRemoteTagOnGithub`).
fn verifyLocalSignedAnnotatedTagAlloc(
    a: Allocator,
    io: std.Io,
    worktree_top: []const u8,
    tag: []const u8,
    expected_commit: []const u8,
    tool_env: tools.EnvLookup,
) Error![]u8 {
    const full_ref = try std.fmt.allocPrint(a, "refs/tags/{s}", .{tag});
    defer a.free(full_ref);

    var type_res = tools.run(a, io, .git_publish, .{
        .git_dir = worktree_top,
        .git_args = &.{ "cat-file", "-t", full_ref },
        .env_lookup = tool_env,
    }) catch |err| return mapToolsErr(err);
    defer type_res.deinit(a);
    if (!runOk(type_res) or !std.mem.eql(u8, std.mem.trim(u8, type_res.stdout, " \t\r\n"), "tag")) {
        std.debug.print("qpk publish: tag '{s}' is not an annotated tag (lightweight tags cannot be published)\n", .{tag});
        return error.UnsignedTag;
    }

    var obj_res = tools.run(a, io, .git_publish, .{
        .git_dir = worktree_top,
        .git_args = &.{ "rev-parse", "--verify", "--quiet", full_ref },
        .env_lookup = tool_env,
    }) catch |err| return mapToolsErr(err);
    defer obj_res.deinit(a);
    if (!runOk(obj_res)) return error.UnsignedTag;
    const tag_obj_sha = std.mem.trim(u8, obj_res.stdout, " \t\r\n");
    if (!manifest.isFullCommitSha(tag_obj_sha)) return error.UnsignedTag;

    var cat_res = tools.run(a, io, .git_publish, .{
        .git_dir = worktree_top,
        .git_args = &.{ "cat-file", "tag", full_ref },
        .env_lookup = tool_env,
    }) catch |err| return mapToolsErr(err);
    defer cat_res.deinit(a);
    if (!runOk(cat_res)) return error.UnsignedTag;

    const expected_obj_line = try std.fmt.allocPrint(a, "object {s}\n", .{expected_commit});
    defer a.free(expected_obj_line);
    if (!std.mem.startsWith(u8, cat_res.stdout, expected_obj_line)) {
        std.debug.print("qpk publish: annotated tag '{s}' does not point to commit {s}\n", .{ tag, expected_commit });
        return error.TagMoved;
    }
    if (!tagObjectHasSignature(cat_res.stdout)) {
        std.debug.print("qpk publish: tag '{s}' is unsigned; every published version requires a signed annotated tag\n", .{tag});
        return error.UnsignedTag;
    }

    return try a.dupe(u8, tag_obj_sha);
}

fn deleteRemoteTag(
    a: Allocator,
    io: std.Io,
    worktree_top: []const u8,
    remote: []const u8,
    tag: []const u8,
    tool_env: tools.EnvLookup,
) Error!void {
    const delete_spec = try std.fmt.allocPrint(a, ":refs/tags/{s}", .{tag});
    defer a.free(delete_spec);
    var res = tools.run(a, io, .git_publish_remote, .{
        .git_dir = worktree_top,
        .git_args = &.{ "push", remote, delete_spec },
        .env_lookup = tool_env,
    }) catch |err| return mapToolsErr(err);
    defer res.deinit(a);
    if (!runOk(res)) {
        std.debug.print(
            "qpk publish: warning: failed to remove unverified remote tag '{s}' from '{s}': {s}\n",
            .{ tag, remote, std.mem.trim(u8, res.stderr, " \t\r\n") },
        );
    }
}

fn failRemoteTagVerification(
    a: Allocator,
    io: std.Io,
    worktree_top: []const u8,
    remote: []const u8,
    tag: []const u8,
    pushed_this_run: bool,
    tool_env: tools.EnvLookup,
    fail_err: Error,
) Error {
    if (pushed_this_run) {
        deleteRemoteTag(a, io, worktree_top, remote, tag, tool_env) catch |del_err| {
            std.debug.print("qpk publish: warning: could not delete newly pushed remote tag '{s}' ({s})\n", .{ tag, @errorName(del_err) });
            return del_err;
        };
    }
    return fail_err;
}

/// Verifies after push (or on an already-remote tag) that:
/// 1. Remote `refs/tags/<tag>` unpeeled object SHA equals `local_tag_obj_sha` and peels to `expected_commit`.
/// 2. GitHub `GET /repos/{slug}/git/tags/{tag_obj_sha}` reports `object.type == "commit"`,
///    `object.sha == expected_commit`, and `verification.verified == true`.
/// On failure, deletes the remote tag ONLY when `pushed_this_run == true`.
fn verifyRemoteTagOnGithub(
    a: Allocator,
    io: std.Io,
    worktree_top: []const u8,
    remote: []const u8,
    remote_repo_slug: ?[]const u8,
    tag: []const u8,
    expected_commit: []const u8,
    local_tag_obj_sha: []const u8,
    pushed_this_run: bool,
    github_api_url: ?[]const u8,
    tool_env: tools.EnvLookup,
) Error!void {
    const tag_ref = try std.fmt.allocPrint(a, "refs/tags/{s}", .{tag});
    defer a.free(tag_ref);
    const tag_peeled_ref = try std.fmt.allocPrint(a, "refs/tags/{s}^{{}}", .{tag});
    defer a.free(tag_peeled_ref);

    var ls_res = tools.run(a, io, .git_publish_remote, .{
        .git_dir = worktree_top,
        .git_args = &.{ "ls-remote", remote, tag_ref, tag_peeled_ref },
        .env_lookup = tool_env,
    }) catch |err| {
        const mapped = mapToolsErr(err);
        if (mapped == error.OutOfMemory) return error.OutOfMemory;
        return failRemoteTagVerification(a, io, worktree_top, remote, tag, pushed_this_run, tool_env, mapped);
    };
    defer ls_res.deinit(a);
    if (!runOk(ls_res)) {
        return failRemoteTagVerification(a, io, worktree_top, remote, tag, pushed_this_run, tool_env, error.CommandFailed);
    }

    const remote_obj_sha = parseRemoteTagObjectSha(ls_res.stdout, tag) orelse {
        std.debug.print("qpk publish: remote tag '{s}' is missing from '{s}' after push\n", .{ tag, remote });
        return failRemoteTagVerification(a, io, worktree_top, remote, tag, pushed_this_run, tool_env, error.TagMoved);
    };
    if (!std.ascii.eqlIgnoreCase(remote_obj_sha, local_tag_obj_sha)) {
        std.debug.print(
            "qpk publish: remote tag '{s}' object SHA mismatch (local={s}, remote={s})\n",
            .{ tag, local_tag_obj_sha, remote_obj_sha },
        );
        return failRemoteTagVerification(a, io, worktree_top, remote, tag, pushed_this_run, tool_env, error.TagMoved);
    }
    const remote_peeled_sha = parseRemoteTagCommit(ls_res.stdout, tag) orelse {
        return failRemoteTagVerification(a, io, worktree_top, remote, tag, pushed_this_run, tool_env, error.TagMoved);
    };
    if (!std.ascii.eqlIgnoreCase(remote_peeled_sha, expected_commit)) {
        std.debug.print(
            "qpk publish: remote tag '{s}' points to {s}, expected commit {s}\n",
            .{ tag, remote_peeled_sha, expected_commit },
        );
        return failRemoteTagVerification(a, io, worktree_top, remote, tag, pushed_this_run, tool_env, error.TagMoved);
    }

    const slug = remote_repo_slug orelse {
        std.debug.print(
            "qpk publish: cannot verify tag '{s}' signature: remote '{s}' is not a GitHub repository URL\n",
            .{ tag, remote },
        );
        return failRemoteTagVerification(a, io, worktree_top, remote, tag, pushed_this_run, tool_env, error.UnsignedTag);
    };

    var tv = release_fetch.fetchGithubTagVerificationAlloc(
        a,
        io,
        slug,
        local_tag_obj_sha,
        github_api_url,
        tool_env,
    ) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        std.debug.print(
            "qpk publish: GitHub tag verification query failed for '{s}' ({s})\n",
            .{ tag, @errorName(err) },
        );
        return failRemoteTagVerification(a, io, worktree_top, remote, tag, pushed_this_run, tool_env, error.UnsignedTag);
    };
    defer tv.deinit(a);

    if (!std.mem.eql(u8, tv.object_type, "commit") or !std.ascii.eqlIgnoreCase(tv.object_sha, expected_commit)) {
        std.debug.print(
            "qpk publish: GitHub tag '{s}' targets {s} {s}, expected commit {s}\n",
            .{ tag, tv.object_type, tv.object_sha, expected_commit },
        );
        return failRemoteTagVerification(a, io, worktree_top, remote, tag, pushed_this_run, tool_env, error.TagMoved);
    }
    if (!tv.verified) {
        std.debug.print(
            "qpk publish: GitHub did not verify signature on tag '{s}' (reason: {s})\n",
            .{ tag, tv.reason },
        );
        return failRemoteTagVerification(a, io, worktree_top, remote, tag, pushed_this_run, tool_env, error.UnsignedTag);
    }
}

/// Builds a deterministic `.tar.gz` directly from the committed ODB tree `<commit>[:<rel>]`
/// under `.git_publish` isolation (`HOME=""`, `GIT_CONFIG_GLOBAL=/dev/null`,
/// `GIT_CONFIG_NOSYSTEM=1`), injecting root `LICENSE`/`NOTICE`/`THIRD_PARTY_NOTICES.md`
/// blobs from `<commit>` if absent, using a disposable `GIT_OBJECT_DIRECTORY` +
/// `GIT_INDEX_FILE` so the user's `.git` directory is never modified (#1549).
fn buildDeterministicSourceArchive(
    a: Allocator,
    io: std.Io,
    worktree_top: []const u8,
    rel: []const u8,
    commit: []const u8,
    stage_root: []const u8,
    out_archive_path: []const u8,
    tool_env: tools.EnvLookup,
) Error!void {
    var gd_res = tools.run(a, io, .git_publish, .{
        .git_dir = worktree_top,
        .git_args = &.{ "rev-parse", "--path-format=absolute", "--git-common-dir" },
        .env_lookup = tool_env,
    }) catch |err| return mapToolsErr(err);
    defer gd_res.deinit(a);
    if (!runOk(gd_res)) return error.CommandFailed;
    const common_dir = std.mem.trim(u8, gd_res.stdout, " \t\r\n");
    if (common_dir.len == 0) return error.CommandFailed;
    const real_objects = try std.fmt.allocPrint(a, "{s}/objects", .{common_dir});
    defer a.free(real_objects);

    const temp_obj_dir = try std.fmt.allocPrint(a, "{s}/git-obj", .{stage_root});
    defer a.free(temp_obj_dir);
    const temp_idx_path = try std.fmt.allocPrint(a, "{s}/git-index", .{stage_root});
    defer a.free(temp_idx_path);
    var od = try openTypedDir(a, temp_obj_dir, true);
    od.close();

    const iso_env = [_]tools.ExtraEnvPair{
        .{ .key = "GIT_INDEX_FILE", .value = temp_idx_path },
        .{ .key = "GIT_OBJECT_DIRECTORY", .value = temp_obj_dir },
        .{ .key = "GIT_ALTERNATE_OBJECT_DIRECTORIES", .value = real_objects },
        .{ .key = "GIT_AUTHOR_NAME", .value = "qpk" },
        .{ .key = "GIT_AUTHOR_EMAIL", .value = "qpk@quicksilver.local" },
        .{ .key = "GIT_COMMITTER_NAME", .value = "qpk" },
        .{ .key = "GIT_COMMITTER_EMAIL", .value = "qpk@quicksilver.local" },
        .{ .key = "GIT_AUTHOR_DATE", .value = "1577836800 +0000" },
        .{ .key = "GIT_COMMITTER_DATE", .value = "1577836800 +0000" },
        .{ .key = "TZ", .value = "UTC" },
        .{ .key = "LC_ALL", .value = "C" },
    };

    const tree_spec = if (rel.len == 0 or std.mem.eql(u8, rel, "."))
        try a.dupe(u8, commit)
    else
        try std.fmt.allocPrint(a, "{s}:{s}", .{ commit, rel });
    defer a.free(tree_spec);

    var rt_res = tools.run(a, io, .git_publish, .{
        .git_dir = worktree_top,
        .git_args = &.{ "read-tree", tree_spec },
        .extra_env = &iso_env,
        .env_lookup = tool_env,
    }) catch |err| return mapToolsErr(err);
    defer rt_res.deinit(a);
    if (!runOk(rt_res)) return error.CommandFailed;

    const notice_files = [_][]const u8{ "LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md" };
    for (notice_files) |fname| {
        var has_res = tools.run(a, io, .git_publish, .{
            .git_dir = worktree_top,
            .git_args = &.{ "ls-files", "--error-unmatch", "--", fname },
            .extra_env = &iso_env,
            .env_lookup = tool_env,
        }) catch |err| return mapToolsErr(err);
        defer has_res.deinit(a);
        if (runOk(has_res)) continue;

        const root_blob_spec = try std.fmt.allocPrint(a, "{s}:{s}", .{ commit, fname });
        defer a.free(root_blob_spec);
        var blob_res = tools.run(a, io, .git_publish, .{
            .git_dir = worktree_top,
            .git_args = &.{ "rev-parse", "--verify", "--quiet", root_blob_spec },
            .extra_env = &iso_env,
            .env_lookup = tool_env,
        }) catch |err| return mapToolsErr(err);
        defer blob_res.deinit(a);
        if (!runOk(blob_res)) continue;
        const blob_oid = std.mem.trim(u8, blob_res.stdout, " \t\r\n");
        if (!manifest.isFullCommitSha(blob_oid)) continue;

        const cacheinfo = try std.fmt.allocPrint(a, "100644,{s},{s}", .{ blob_oid, fname });
        defer a.free(cacheinfo);
        var add_res = tools.run(a, io, .git_publish, .{
            .git_dir = worktree_top,
            .git_args = &.{ "update-index", "--add", "--cacheinfo", cacheinfo },
            .extra_env = &iso_env,
            .env_lookup = tool_env,
        }) catch |err| return mapToolsErr(err);
        defer add_res.deinit(a);
        if (!runOk(add_res)) return error.CommandFailed;
    }

    var wt_res = tools.run(a, io, .git_publish, .{
        .git_dir = worktree_top,
        .git_args = &.{"write-tree"},
        .extra_env = &iso_env,
        .env_lookup = tool_env,
    }) catch |err| return mapToolsErr(err);
    defer wt_res.deinit(a);
    if (!runOk(wt_res)) return error.CommandFailed;
    const tree_oid = std.mem.trim(u8, wt_res.stdout, " \t\r\n");
    if (!manifest.isFullCommitSha(tree_oid)) return error.CommandFailed;

    var ct_res = tools.run(a, io, .git_publish, .{
        .git_dir = worktree_top,
        .git_args = &.{ "commit-tree", tree_oid, "-m", "source" },
        .extra_env = &iso_env,
        .env_lookup = tool_env,
    }) catch |err| return mapToolsErr(err);
    defer ct_res.deinit(a);
    if (!runOk(ct_res)) return error.CommandFailed;
    const synth_commit = std.mem.trim(u8, ct_res.stdout, " \t\r\n");
    if (!manifest.isFullCommitSha(synth_commit)) return error.CommandFailed;

    var arch_res = tools.run(a, io, .git_publish, .{
        .git_dir = worktree_top,
        .git_args = &.{
            "-c",        "core.autocrlf=false",
            "-c",        "tar.umask=0022",
            "-c",        "tar.tar.gz.command=gzip -cn",
            "archive",   "--format=tar.gz",
            "--output",  out_archive_path,
            synth_commit,
        },
        .extra_env = &iso_env,
        .env_lookup = tool_env,
    }) catch |err| return mapToolsErr(err);
    defer arch_res.deinit(a);
    if (!runOk(arch_res)) return error.CommandFailed;
}

fn appendGhRepoArgs(args: *std.ArrayListUnmanaged([]const u8), a: Allocator, repo_slug: ?[]const u8) Allocator.Error!void {
    if (repo_slug) |slug| {
        try args.appendSlice(a, &.{ "--repo", slug });
    }
}

/// Runs Steps 2-5 for ONE package independently: builds archives + metadata + checksums,
/// checks remote tag/release state, creates & pushes signed annotated tag, creates/resumes
/// draft release, uploads assets, re-downloads & verifies every digest, and flips public.
pub fn publishPackageRelease(
    a: Allocator,
    io: std.Io,
    plan: PackagePlan,
    opts: PublishPackageOptions,
) Error!PublishOutcome {
    const pkg_stage_root = try std.fmt.allocPrint(a, "{s}/rel-{s}-{s}", .{ opts.stage_dir, plan.name, plan.version });
    defer a.free(pkg_stage_root);
    const dist_dir_path = try std.fmt.allocPrint(a, "{s}/dist", .{pkg_stage_root});
    defer a.free(dist_dir_path);
    const verify_dir_path = try std.fmt.allocPrint(a, "{s}/verify", .{pkg_stage_root});
    defer a.free(verify_dir_path);

    var root_stage = try openTypedDir(a, pkg_stage_root, true);
    root_stage.close();
    var dist_dir = try openTypedDir(a, dist_dir_path, true);
    defer dist_dir.close();
    var verify_dir = try openTypedDir(a, verify_dir_path, true);
    defer verify_dir.close();

    const remote_repo_slug = try resolveRemoteRepoSlugAlloc(a, io, opts.worktree_top, opts.remote, opts.tool_env);
    defer if (remote_repo_slug) |s| a.free(s);

    var assets: std.ArrayListUnmanaged(AssetSpec) = .empty;
    defer {
        for (assets.items) |*as| as.deinit(a);
        assets.deinit(a);
    }

    // Step 2: Build a deterministic `.tar.gz` source archive directly from `<commit>[:<rel>]`
    // in the repository ODB (with root license/notice files injected when absent).
    {
        const src_archive_name = try std.fmt.allocPrint(a, "{s}-{s}-source.tar.gz", .{ plan.name, plan.version });
        errdefer a.free(src_archive_name);
        const src_archive_path = try std.fmt.allocPrint(a, "{s}/{s}", .{ dist_dir_path, src_archive_name });
        errdefer a.free(src_archive_path);

        try buildDeterministicSourceArchive(
            a,
            io,
            opts.worktree_top,
            plan.rel,
            plan.commit,
            pkg_stage_root,
            src_archive_path,
            opts.tool_env,
        );

        const src_sha = try hashFileInDir(a, dist_dir.fd, src_archive_name);
        try assets.append(a, .{
            .name = src_archive_name,
            .path = src_archive_path,
            .sha256 = src_sha,
            .kind = .source,
        });
    }

    // Attach optional ready-built assets (--asset <path>).
    for (opts.extra_assets) |raw_asset| {
        const base = std.fs.path.basename(raw_asset);
        if (!manifest.isSafeName(base)) return error.InvalidAsset;
        for (assets.items) |prev| {
            if (std.mem.eql(u8, prev.name, base)) return error.InvalidAsset;
        }
        const dst_path = try std.fmt.allocPrint(a, "{s}/{s}", .{ dist_dir_path, base });
        errdefer a.free(dst_path);
        var acp = tools.run(a, io, .copy_fs, .{
            .copy_mode = .plain,
            .copy_src = raw_asset,
            .copy_dst = dst_path,
            .env_lookup = opts.tool_env,
        }) catch |err| return mapToolsErr(err);
        defer acp.deinit(a);
        if (!runOk(acp)) return error.InvalidAsset;

        const a_sha = try hashFileInDir(a, dist_dir.fd, base);
        const plat = parseAssetPlatform(base);
        const base_dup = try a.dupe(u8, base);
        errdefer a.free(base_dup);
        try assets.append(a, .{
            .name = base_dup,
            .path = dst_path,
            .sha256 = a_sha,
            .kind = .prebuilt,
            .os = plat.os,
            .arch = plat.arch,
        });
    }

    // Write release.json
    const rel_json = try formatReleaseJsonAlloc(a, plan, assets.items[0].name, assets.items);
    defer a.free(rel_json);
    fsopen.replaceFile(a, dist_dir.fd, "release.json", rel_json, .{
        .source = .project,
        .max_bytes = 0,
    }) catch |err| return mapFsErr(err);
    const rel_json_sha = fsopen.sha256BytesHex(rel_json);
    {
        const rname = try a.dupe(u8, "release.json");
        errdefer a.free(rname);
        const rpath = try std.fmt.allocPrint(a, "{s}/release.json", .{dist_dir_path});
        errdefer a.free(rpath);
        try assets.append(a, .{
            .name = rname,
            .path = rpath,
            .sha256 = rel_json_sha,
            .kind = .metadata,
        });
    }

    // Write SHA256SUMS
    const sums_txt = try formatSha256SumsAlloc(a, assets.items);
    defer a.free(sums_txt);
    fsopen.replaceFile(a, dist_dir.fd, "SHA256SUMS", sums_txt, .{
        .source = .project,
        .max_bytes = 0,
    }) catch |err| return mapFsErr(err);
    const sums_sha = fsopen.sha256BytesHex(sums_txt);
    const sums_path_ref = blk_sums: {
        const sname = try a.dupe(u8, "SHA256SUMS");
        errdefer a.free(sname);
        const spath = try std.fmt.allocPrint(a, "{s}/SHA256SUMS", .{dist_dir_path});
        errdefer a.free(spath);
        try assets.append(a, .{
            .name = sname,
            .path = spath,
            .sha256 = sums_sha,
            .kind = .checksums,
        });
        break :blk_sums spath;
    };

    // Optional SHA256SUMS.sig (OpenSSL SHA-256 signature matching install-qpk.sh)
    if (opts.sign_key) |key_path| {
        const sig_path = try std.fmt.allocPrint(a, "{s}/SHA256SUMS.sig", .{dist_dir_path});
        errdefer a.free(sig_path);
        var sign_res = tools.run(a, io, .openssl_sign, .{
            .tool_args = &.{ "dgst", "-sha256", "-sign", key_path, "-out", sig_path, sums_path_ref },
            .env_lookup = opts.tool_env,
        }) catch |err| return mapToolsErr(err);
        defer sign_res.deinit(a);
        if (!runOk(sign_res)) {
            std.debug.print("qpk publish: failed to sign SHA256SUMS: {s}\n", .{std.mem.trim(u8, sign_res.stderr, " \t\r\n")});
            return error.CommandFailed;
        }
        // If release.pem is among the shipped assets, verify the signature against it before uploading.
        for (assets.items) |as| {
            if (std.mem.eql(u8, as.name, "release.pem")) {
                var ver_res = tools.run(a, io, .openssl_sign, .{
                    .tool_args = &.{ "dgst", "-sha256", "-verify", as.path, "-signature", sig_path, sums_path_ref },
                    .env_lookup = opts.tool_env,
                }) catch |err| return mapToolsErr(err);
                defer ver_res.deinit(a);
                if (!runOk(ver_res)) {
                    std.debug.print("qpk publish: SHA256SUMS.sig failed verification against release.pem\n", .{});
                    return error.CommandFailed;
                }
                break;
            }
        }
        const sig_sha = try hashFileInDir(a, dist_dir.fd, "SHA256SUMS.sig");
        const sig_name = try a.dupe(u8, "SHA256SUMS.sig");
        errdefer a.free(sig_name);
        try assets.append(a, .{
            .name = sig_name,
            .path = sig_path,
            .sha256 = sig_sha,
            .kind = .signature,
        });
    }

    // Step 3: Check remote tag & release state (immutability + draft resume validation).
    const tag_ref = try std.fmt.allocPrint(a, "refs/tags/{s}", .{plan.tag});
    defer a.free(tag_ref);
    const tag_peeled_ref = try std.fmt.allocPrint(a, "refs/tags/{s}^{{}}", .{plan.tag});
    defer a.free(tag_peeled_ref);

    var remote_tag_res = tools.run(a, io, .git_publish_remote, .{
        .git_dir = opts.worktree_top,
        .git_args = &.{ "ls-remote", opts.remote, tag_ref, tag_peeled_ref },
        .env_lookup = opts.tool_env,
    }) catch |err| return mapToolsErr(err);
    defer remote_tag_res.deinit(a);
    if (!runOk(remote_tag_res)) return error.CommandFailed;

    const remote_tag_sha = parseRemoteTagCommit(remote_tag_res.stdout, plan.tag);
    if (remote_tag_sha) |rsha| {
        if (!std.mem.eql(u8, rsha, plan.commit)) {
            std.debug.print(
                "qpk publish: remote tag '{s}' already points to {s}, expected HEAD {s}\n",
                .{ plan.tag, rsha, plan.commit },
            );
            return error.TagMoved;
        }
    }

    var view_args: std.ArrayListUnmanaged([]const u8) = .empty;
    defer view_args.deinit(a);
    try view_args.appendSlice(a, &.{ "release", "view", plan.tag, "--json", "isDraft,targetCommitish,assets" });
    try appendGhRepoArgs(&view_args, a, remote_repo_slug);
    var view_res = tools.run(a, io, .gh_release, .{
        .cwd = .{ .path = opts.worktree_top },
        .tool_args = view_args.items,
        .env_lookup = opts.tool_env,
    }) catch |err| return mapToolsErr(err);
    defer view_res.deinit(a);

    var rel_state: RemoteReleaseState = .absent;
    defer rel_state.deinit(a);
    if (runOk(view_res)) {
        rel_state = try parseRemoteReleaseJson(a, view_res.stdout);
    }

    var resumed_draft = false;
    switch (rel_state) {
        .public => {
            std.debug.print("qpk publish: release '{s}' is already public; published versions never change (bump version instead)\n", .{plan.tag});
            return error.ReleaseAlreadyPublished;
        },
        .draft => |d| {
            resumed_draft = true;
            if (d.target_commitish) |tc| {
                if (manifest.isFullCommitSha(tc) and !std.mem.eql(u8, tc, plan.commit)) {
                    std.debug.print(
                        "qpk publish: existing draft '{s}' targets commit {s}, expected HEAD {s}\n",
                        .{ plan.tag, tc, plan.commit },
                    );
                    return error.ReleaseTagMismatch;
                }
            }
            if (d.has_assets) {
                const pre_dir_path = try std.fmt.allocPrint(a, "{s}/draft-precheck", .{pkg_stage_root});
                defer a.free(pre_dir_path);
                var pre_dir = try openTypedDir(a, pre_dir_path, true);
                defer pre_dir.close();
                var dl_pre_args: std.ArrayListUnmanaged([]const u8) = .empty;
                defer dl_pre_args.deinit(a);
                try dl_pre_args.appendSlice(a, &.{ "release", "download", plan.tag, "--dir", pre_dir_path, "--clobber" });
                try appendGhRepoArgs(&dl_pre_args, a, remote_repo_slug);
                var dl_pre = tools.run(a, io, .gh_release, .{
                    .cwd = .{ .path = opts.worktree_top },
                    .tool_args = dl_pre_args.items,
                    .env_lookup = opts.tool_env,
                }) catch |err| return mapToolsErr(err);
                defer dl_pre.deinit(a);
                if (!runOk(dl_pre)) return error.CommandFailed;

                var pre_it = fsopen.iterate(a, pre_dir.fd) catch |err| return mapFsErr(err);
                defer pre_it.deinit();
                while (pre_it.next() catch |err| return mapFsErr(err)) |entry| {
                    if (entry.kind != .file) continue;
                    var matched_expected: ?[64]u8 = null;
                    for (assets.items) |as| {
                        if (std.mem.eql(u8, as.name, entry.name)) {
                            matched_expected = as.sha256;
                            break;
                        }
                    }
                    const exp_sha = matched_expected orelse {
                        std.debug.print(
                            "qpk publish: existing draft '{s}' contains unexpected asset '{s}'\n",
                            .{ plan.tag, entry.name },
                        );
                        return error.ReleaseAssetMismatch;
                    };
                    const got_sha = try hashFileInDir(a, pre_dir.fd, entry.name);
                    if (!std.mem.eql(u8, &got_sha, &exp_sha)) {
                        std.debug.print(
                            "qpk publish: existing draft '{s}' asset '{s}' digest differs (draft={s}, local={s})\n",
                            .{ plan.tag, entry.name, got_sha, exp_sha },
                        );
                        return error.ReleaseAssetMismatch;
                    }
                }
            }
        },
        .absent => {},
    }

    // Create signed annotated tag locally if absent, verify commit & signature on ANY
    // existing local or remote tag before pushing or publishing (#1549).
    const local_peeled_ref = try std.fmt.allocPrint(a, "refs/tags/{s}^{{commit}}", .{plan.tag});
    defer a.free(local_peeled_ref);
    var local_tag_res = tools.run(a, io, .git_publish_remote, .{
        .git_dir = opts.worktree_top,
        .git_args = &.{ "rev-parse", "--verify", "--quiet", local_peeled_ref },
        .env_lookup = opts.tool_env,
    }) catch |err| return mapToolsErr(err);
    defer local_tag_res.deinit(a);
    var local_tag_obj_sha: []u8 = undefined;
    if (runOk(local_tag_res)) {
        const local_sha = std.mem.trim(u8, local_tag_res.stdout, " \t\r\n");
        if (!std.mem.eql(u8, local_sha, plan.commit)) {
            std.debug.print("qpk publish: local tag '{s}' points to {s}, expected HEAD {s}\n", .{ plan.tag, local_sha, plan.commit });
            return error.TagMoved;
        }
        local_tag_obj_sha = try verifyLocalSignedAnnotatedTagAlloc(a, io, opts.worktree_top, plan.tag, plan.commit, opts.tool_env);
    } else if (remote_tag_sha != null) {
        // Remote already holds this tag; fetch it locally and verify it is a signed annotated tag.
        const fetch_spec = try std.fmt.allocPrint(a, "+{s}:{s}", .{ tag_ref, tag_ref });
        defer a.free(fetch_spec);
        var fetch_tag_res = tools.run(a, io, .git_publish_remote, .{
            .git_dir = opts.worktree_top,
            .git_args = &.{ "fetch", "--no-tags", opts.remote, fetch_spec },
            .env_lookup = opts.tool_env,
        }) catch |err| return mapToolsErr(err);
        defer fetch_tag_res.deinit(a);
        if (!runOk(fetch_tag_res)) return error.CommandFailed;
        local_tag_obj_sha = try verifyLocalSignedAnnotatedTagAlloc(a, io, opts.worktree_top, plan.tag, plan.commit, opts.tool_env);
    } else {
        const tag_msg = try std.fmt.allocPrint(a, "Release {s} {s}", .{ plan.name, plan.version });
        defer a.free(tag_msg);
        var mk_tag = tools.run(a, io, .git_publish_remote, .{
            .git_dir = opts.worktree_top,
            .git_args = &.{ "tag", "-s", "-a", plan.tag, "-m", tag_msg, plan.commit },
            .env_lookup = opts.tool_env,
        }) catch |err| return mapToolsErr(err);
        defer mk_tag.deinit(a);
        if (!runOk(mk_tag)) {
            std.debug.print("qpk publish: failed to create signed tag '{s}': {s}\n", .{ plan.tag, std.mem.trim(u8, mk_tag.stderr, " \t\r\n") });
            return error.CommandFailed;
        }
        local_tag_obj_sha = try verifyLocalSignedAnnotatedTagAlloc(a, io, opts.worktree_top, plan.tag, plan.commit, opts.tool_env);
    }
    defer a.free(local_tag_obj_sha);

    var pushed_this_run = false;
    if (remote_tag_sha == null) {
        var push_res = tools.run(a, io, .git_publish_remote, .{
            .git_dir = opts.worktree_top,
            .git_args = &.{ "push", opts.remote, tag_ref },
            .env_lookup = opts.tool_env,
        }) catch |err| return mapToolsErr(err);
        defer push_res.deinit(a);
        if (!runOk(push_res)) {
            std.debug.print("qpk publish: failed to push tag '{s}' to '{s}': {s}\n", .{ plan.tag, opts.remote, std.mem.trim(u8, push_res.stderr, " \t\r\n") });
            return error.CommandFailed;
        }
        pushed_this_run = true;
    }

    // Verify tag signature & target commit via GitHub API before creating or resuming any release (#1549).
    try verifyRemoteTagOnGithub(
        a,
        io,
        opts.worktree_top,
        opts.remote,
        remote_repo_slug,
        plan.tag,
        plan.commit,
        local_tag_obj_sha,
        pushed_this_run,
        opts.github_api_url,
        opts.tool_env,
    );

    // Step 4: Create draft release if absent, upload all assets, then re-download & verify EVERY digest.
    if (!resumed_draft) {
        const title = try std.fmt.allocPrint(a, "{s} {s}", .{ plan.name, plan.version });
        defer a.free(title);
        const notes = try std.fmt.allocPrint(a, "Pinned release `{s}` for `{s}` `{s}` (commit `{s}`).", .{
            plan.tag,
            plan.name,
            plan.version,
            plan.commit,
        });
        defer a.free(notes);
        var cr_args: std.ArrayListUnmanaged([]const u8) = .empty;
        defer cr_args.deinit(a);
        try cr_args.appendSlice(a, &.{ "release", "create", plan.tag, "--draft", "--title", title, "--notes", notes, "--target", plan.commit });
        try appendGhRepoArgs(&cr_args, a, remote_repo_slug);
        var cr_res = tools.run(a, io, .gh_release, .{
            .cwd = .{ .path = opts.worktree_top },
            .tool_args = cr_args.items,
            .env_lookup = opts.tool_env,
        }) catch |err| return mapToolsErr(err);
        defer cr_res.deinit(a);
        if (!runOk(cr_res)) {
            std.debug.print("qpk publish: failed to create draft release '{s}': {s}\n", .{ plan.tag, std.mem.trim(u8, cr_res.stderr, " \t\r\n") });
            return error.CommandFailed;
        }
    }

    var upload_args: std.ArrayListUnmanaged([]const u8) = .empty;
    defer upload_args.deinit(a);
    try upload_args.appendSlice(a, &.{ "release", "upload", plan.tag, "--clobber" });
    try appendGhRepoArgs(&upload_args, a, remote_repo_slug);
    for (assets.items) |as| {
        try upload_args.append(a, as.path);
    }
    var up_res = tools.run(a, io, .gh_release, .{
        .cwd = .{ .path = opts.worktree_top },
        .tool_args = upload_args.items,
        .env_lookup = opts.tool_env,
    }) catch |err| return mapToolsErr(err);
    defer up_res.deinit(a);
    if (!runOk(up_res)) {
        std.debug.print("qpk publish: failed to upload assets for '{s}': {s}\n", .{ plan.tag, std.mem.trim(u8, up_res.stderr, " \t\r\n") });
        return error.CommandFailed;
    }

    // Re-download every uploaded asset from the draft release and verify SHA-256 byte-for-byte.
    var dl_args: std.ArrayListUnmanaged([]const u8) = .empty;
    defer dl_args.deinit(a);
    try dl_args.appendSlice(a, &.{ "release", "download", plan.tag, "--dir", verify_dir_path, "--clobber" });
    try appendGhRepoArgs(&dl_args, a, remote_repo_slug);
    var dl_res = tools.run(a, io, .gh_release, .{
        .cwd = .{ .path = opts.worktree_top },
        .tool_args = dl_args.items,
        .env_lookup = opts.tool_env,
    }) catch |err| return mapToolsErr(err);
    defer dl_res.deinit(a);
    if (!runOk(dl_res)) {
        std.debug.print("qpk publish: failed to re-download draft assets for '{s}': {s}\n", .{ plan.tag, std.mem.trim(u8, dl_res.stderr, " \t\r\n") });
        return error.CommandFailed;
    }

    for (assets.items) |as| {
        const got_sha = hashFileInDir(a, verify_dir.fd, as.name) catch {
            std.debug.print("qpk publish: re-downloaded draft '{s}' is missing asset '{s}'\n", .{ plan.tag, as.name });
            return error.ReleaseAssetMismatch;
        };
        if (!std.mem.eql(u8, &got_sha, &as.sha256)) {
            std.debug.print(
                "qpk publish: re-downloaded asset '{s}' digest mismatch (got={s}, expected={s}); draft left unpublished\n",
                .{ as.name, got_sha, as.sha256 },
            );
            return error.ReleaseAssetMismatch;
        }
    }

    // Step 5: Only after every digest matches, make the draft public.
    var pub_args: std.ArrayListUnmanaged([]const u8) = .empty;
    defer pub_args.deinit(a);
    try pub_args.appendSlice(a, &.{ "release", "edit", plan.tag, "--draft=false", "--verify-tag" });
    try appendGhRepoArgs(&pub_args, a, remote_repo_slug);
    var pub_res = tools.run(a, io, .gh_release, .{
        .cwd = .{ .path = opts.worktree_top },
        .tool_args = pub_args.items,
        .env_lookup = opts.tool_env,
    }) catch |err| return mapToolsErr(err);
    defer pub_res.deinit(a);
    if (!runOk(pub_res)) {
        std.debug.print("qpk publish: failed to publish draft release '{s}': {s}\n", .{ plan.tag, std.mem.trim(u8, pub_res.stderr, " \t\r\n") });
        return error.CommandFailed;
    }

    return .{
        .resumed_draft = resumed_draft,
        .asset_count = assets.items.len,
    };
}

test "error-path: formatReleaseJsonAlloc, formatSha256SumsAlloc, parseSha256SumsAlloc, parseRemoteReleaseJson, parseRemoteTagObjectSha, openTypedDir, hashFileInDir, resolveRemoteRepoSlugAlloc, verifyLocalSignedAnnotatedTagAlloc, deleteRemoteTag, verifyRemoteTagOnGithub, ensurePublishPreflight, buildDeterministicSourceArchive, appendGhRepoArgs, publishPackageRelease" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    try std.testing.expectEqualStrings("macos", parseAssetPlatform("qpk-0.7.0-darwin-arm64.tar.gz").os.?);
    try std.testing.expectEqualStrings("arm64", parseAssetPlatform("qpk-0.7.0-darwin-arm64.tar.gz").arch.?);
    try std.testing.expectEqualStrings("linux", parseAssetPlatform("qpk-0.7.0-linux-x86_64.tar.gz").os.?);
    try std.testing.expect(parseAssetPlatform("qpk-0.7.0-source.tar.gz").os == null);

    try std.testing.expectEqualStrings("quicksilver-ai/quicksilver", parseGithubRepoSlugFromRemoteUrl("https://github.com/quicksilver-ai/quicksilver.git").?);
    try std.testing.expectEqualStrings("quicksilver-ai/quicksilver", parseGithubRepoSlugFromRemoteUrl("git@github.com:quicksilver-ai/quicksilver.git").?);
    try std.testing.expectEqualStrings("quicksilver-ai/quicksilver", parseGithubRepoSlugFromRemoteUrl("ssh://git@github.com/quicksilver-ai/quicksilver").?);
    try std.testing.expect(parseGithubRepoSlugFromRemoteUrl("file:///tmp/remote.git") == null);
    try std.testing.expect(parseGithubRepoSlugFromRemoteUrl("https://github.com/a/b/c") == null);

    try std.testing.expectEqualStrings(
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        parseRemoteTagObjectSha(
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\trefs/tags/demo-v0.1.0\n" ++
                "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\trefs/tags/demo-v0.1.0^{}\n",
            "demo-v0.1.0",
        ).?,
    );
    try std.testing.expect(tagObjectHasSignature("object abc\n-----BEGIN SSH SIGNATURE-----\n"));
    try std.testing.expect(!tagObjectHasSignature("object abc\n\nunsigned message\n"));

    // Malformed SHA256SUMS lines fail closed
    try std.testing.expectError(error.InvalidChecksums, parseSha256SumsAlloc(a, "short  foo.tar.gz\n"));
    try std.testing.expectError(
        error.InvalidChecksums,
        parseSha256SumsAlloc(a, "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa  ../escape\n"),
    );

    // Malformed / public / draft JSON parsing
    try std.testing.expectError(error.CommandFailed, parseRemoteReleaseJson(a, "not-json"));
    try std.testing.expectEqual(RemoteReleaseState.public, try parseRemoteReleaseJson(a, "{\"isDraft\":false}"));
    {
        var st = try parseRemoteReleaseJson(
            a,
            "{\"isDraft\":true,\"targetCommitish\":\"0123456789abcdef0123456789abcdef01234567\",\"assets\":[{\"name\":\"a\"}]}",
        );
        defer st.deinit(a);
        try std.testing.expect(st == .draft);
        try std.testing.expect(st.draft.has_assets);
    }

    // Preflight fails closed when non-TTY without --yes (or missing git/gh)
    if (!quickterm.stdinIsTty()) {
        try std.testing.expectError(
            error.ConfirmationRequired,
            ensurePublishPreflight(a, io, ".", "0123456789abcdef0123456789abcdef01234567", "origin", false, .{}),
        );
    }

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "repo");
    try tmp.dir.createDirPath(io, "pkg");
    try tmp.dir.writeFile(io, .{ .sub_path = "repo/LICENSE", .data = "Apache-2.0\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/hello.txt", .data = "hello\n" });
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);
    const repo_abs = try std.fmt.allocPrint(a, "{s}/repo", .{tmp_abs});
    defer a.free(repo_abs);
    const pkg_abs = try std.fmt.allocPrint(a, "{s}/pkg", .{tmp_abs});
    defer a.free(pkg_abs);

    const plan: PackagePlan = .{
        .rel = "packages/demo",
        .name = "demo",
        .version = "0.1.0",
        .tag = "demo-v0.1.0",
        .commit = "0123456789abcdef0123456789abcdef01234567",
        .pkg_dir = pkg_abs,
        .repo_root_tree = repo_abs,
    };

    try std.testing.expectError(
        error.GhNotAvailable,
        publishPackageRelease(a, io, plan, .{
            .worktree_top = ".",
            .stage_dir = tmp_abs,
            .tool_env = .{ .path_override = "/nonexistent" },
        }),
    );

    const sample_assets = [_]AssetSpec{
        .{
            .name = @constCast("demo-0.1.0-source.tar.gz"),
            .path = @constCast("/tmp/demo-0.1.0-source.tar.gz"),
            .sha256 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".*,
            .kind = .source,
        },
        .{
            .name = @constCast("demo-0.1.0-darwin-arm64.tar.gz"),
            .path = @constCast("/tmp/demo-0.1.0-darwin-arm64.tar.gz"),
            .sha256 = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210".*,
            .kind = .prebuilt,
            .os = "macos",
            .arch = "arm64",
        },
    };

    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, io_h: std.Io, p: PackagePlan, as_slice: []const AssetSpec, stage_root: []const u8) !void {
            const j = try formatReleaseJsonAlloc(alloc, p, "demo-0.1.0-source.tar.gz", as_slice);
            defer alloc.free(j);
            const s = try formatSha256SumsAlloc(alloc, as_slice);
            defer alloc.free(s);
            var parsed = try parseSha256SumsAlloc(alloc, s);
            defer {
                var it = parsed.iterator();
                while (it.next()) |kv| alloc.free(kv.key_ptr.*);
                parsed.deinit(alloc);
            }
            var st = try parseRemoteReleaseJson(alloc, "{\"isDraft\":true,\"targetCommitish\":\"0123456789abcdef0123456789abcdef01234567\"}");
            st.deinit(alloc);
            _ = parseRemoteTagObjectSha("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\trefs/tags/demo-v0.1.0\n", "demo-v0.1.0");
            var pdir = try openTypedDir(alloc, p.pkg_dir, false);
            defer pdir.close();
            _ = try hashFileInDir(alloc, pdir.fd, "hello.txt");
            var gh_list: std.ArrayListUnmanaged([]const u8) = .empty;
            defer gh_list.deinit(alloc);
            try appendGhRepoArgs(&gh_list, alloc, "quicksilver-ai/quicksilver");
            if (resolveRemoteRepoSlugAlloc(alloc, io_h, ".", "origin", .{ .path_override = "/nonexistent" })) |opt| {
                if (opt) |slug| alloc.free(slug);
            } else |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
            }
            if (verifyLocalSignedAnnotatedTagAlloc(alloc, io_h, ".", p.tag, p.commit, .{ .path_override = "/nonexistent" })) |tag_sha| {
                alloc.free(tag_sha);
            } else |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
            }
            if (deleteRemoteTag(alloc, io_h, ".", "origin", p.tag, .{ .path_override = "/nonexistent" })) |_| {} else |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
            }
            if (verifyRemoteTagOnGithub(alloc, io_h, ".", "origin", "o/r", p.tag, p.commit, p.commit, false, "off", .{ .path_override = "/nonexistent" })) |_| {} else |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
            }
            if (buildDeterministicSourceArchive(alloc, io_h, ".", p.rel, p.commit, stage_root, "/nonexistent/out.tar.gz", .{ .path_override = "/nonexistent" })) |_| {} else |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
            }
            if (ensurePublishPreflight(alloc, io_h, ".", p.commit, "origin", true, .{ .path_override = "/nonexistent" })) |_| {} else |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
            }
            if (publishPackageRelease(alloc, io_h, p, .{
                .worktree_top = ".",
                .stage_dir = stage_root,
                .tool_env = .{ .path_override = "/nonexistent" },
            })) |_| {} else |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
            }
        }
    }.body, .{ io, plan, &sample_assets, tmp_abs });
    try std.testing.expect(runs >= 4);
}
