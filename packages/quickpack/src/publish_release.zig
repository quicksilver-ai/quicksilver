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
const qsyaml = @import("qsyaml");
const fsopen = @import("fsopen");
const qsgate = @import("qsgate");
const quickdevice = @import("quickdevice");
const quickterm = @import("quickterm");
const binary_inspect = @import("binary_inspect.zig");
const dep_manifest = @import("dep_manifest.zig");
const fetcher = @import("fetcher.zig");
const license = @import("license.zig");
const manifest = @import("manifest.zig");
const manifest_edit = @import("manifest_edit.zig");
const publish_gate = @import("publish_gate.zig");
const publish_odb = @import("publish_odb.zig");
const release_fetch = @import("release_fetch.zig");
const release_sums = @import("release_sums.zig");
const semver = @import("semver.zig");
const tools = @import("tools.zig");
const trust = @import("trust.zig");

const Allocator = std.mem.Allocator;

pub const ManifestIdentity = struct {
    rel: []u8,
    name: []u8,
    tag: ?[]u8,
    publishable: bool,

    pub fn deinit(self: *ManifestIdentity, allocator: Allocator) void {
        allocator.free(self.rel);
        allocator.free(self.name);
        if (self.tag) |t| allocator.free(t);
    }
};

pub const ManifestIdentityError = error{
    OutOfMemory,
    InvalidManifest,
    InvalidVersion,
    IoFailed,
};

/// Reads `<rel>/quickpack.yaml` from an already-open ODB root directory and returns its
/// package identity and computed publish tag (`null` when the file is absent or has no
/// explicit `package.name`). Prints a diagnostic naming `rel` on any manifest/version error.
pub fn parseManifestIdentity(
    allocator: Allocator,
    odb_root_fd: fsopen.Fd,
    rel: []const u8,
    is_scoped: bool,
) ManifestIdentityError!?ManifestIdentity {
    const mrel = if (std.mem.eql(u8, rel, "."))
        try allocator.dupe(u8, manifest.MANIFEST_FILE)
    else
        try std.fmt.allocPrint(allocator, "{s}/{s}", .{ rel, manifest.MANIFEST_FILE });
    defer allocator.free(mrel);
    const mtext = (fsopen.readOptional(allocator, odb_root_fd, mrel, .{
        .source = .project,
        .max_bytes = 4 * 1024 * 1024,
    }) catch |err| {
        if (err == fsopen.Error.OutOfMemory) return error.OutOfMemory;
        std.debug.print("error: {s}: failed to read quickpack.yaml ({s})\n", .{ rel, @errorName(err) });
        return error.IoFailed;
    }) orelse return null;
    defer allocator.free(mtext);
    if (!std.unicode.utf8ValidateSlice(mtext)) {
        std.debug.print("error: {s}: quickpack.yaml is not valid UTF-8\n", .{rel});
        return error.InvalidManifest;
    }
    var hm = manifest.Manifest.parseFromYaml(allocator, mtext) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        std.debug.print("error: {s}: failed to parse quickpack.yaml ({s})\n", .{ rel, @errorName(err) });
        return error.InvalidManifest;
    };
    defer hm.deinit();
    if (!hm.has_package_section or !hm.has_explicit_name) return null;
    var tag_opt: ?[]u8 = null;
    if (hm.publishable) {
        if (hm.version) |vs| {
            const pv = semver.Version.parse(vs) catch {
                std.debug.print("error: {s}: invalid SemVer package.version '{s}'\n", .{ rel, vs });
                return error.InvalidVersion;
            };
            const tv = try pv.formatAlloc(allocator);
            defer allocator.free(tv);
            tag_opt = semver.formatPublishTagAlloc(allocator, hm.name, hm.tag_prefix, tv, is_scoped) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                std.debug.print("error: {s}: invalid publish tag ({s})\n", .{ rel, @errorName(err) });
                return error.InvalidVersion;
            };
        }
    }
    errdefer if (tag_opt) |t| allocator.free(t);
    const rel_dup = try allocator.dupe(u8, rel);
    errdefer allocator.free(rel_dup);
    const name_dup = try allocator.dupe(u8, hm.name);
    return .{
        .rel = rel_dup,
        .name = name_dup,
        .tag = tag_opt,
        .publishable = hm.publishable,
    };
}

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
    NotStandalone,
    DependencyNotReady,
    CommandFailed,
    IoFailed,
};

pub const AssetKind = enum {
    source,
    prebuilt,
    auxiliary,
    metadata,
    checksums,
    signature,

    pub fn label(self: AssetKind) []const u8 {
        return switch (self) {
            .source => "source",
            .prebuilt => "prebuilt",
            .auxiliary => "auxiliary",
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
    os: ?[]u8 = null,
    arch: ?[]u8 = null,
    min_os: ?[]u8 = null,
    min_cpu: ?release_fetch.X86Level = null,
    backend: ?[]u8 = null,
    library_default: bool = false,
    gpu_families: [][]u8 = &.{},
    min_metal: ?[]u8 = null,
    required_features: [][]u8 = &.{},
    abi: ?release_fetch.AbiSpec = null,
    binaries: []release_fetch.BinaryEntry = &.{},

    pub fn deinit(self: *AssetSpec, a: Allocator) void {
        a.free(self.name);
        a.free(self.path);
        if (self.os) |s| a.free(s);
        if (self.arch) |s| a.free(s);
        if (self.min_os) |s| a.free(s);
        if (self.backend) |s| a.free(s);
        release_fetch.freeOwnedStrings(a, self.gpu_families);
        if (self.min_metal) |s| a.free(s);
        release_fetch.freeOwnedStrings(a, self.required_features);
        release_fetch.freeBinaryEntries(a, self.binaries);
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
    /// The submodules of the commit. `repo_root_tree` does not hold their files.
    gitlinks: []const []const u8,
    package_kind: ?manifest.DepKind = null,
    tag_prefix: ?[]const u8 = null,
    source_layout: release_fetch.SourceLayout = .package_root,
    source_subdir: ?[]const u8 = null,
    /// What the package takes from its own commit.
    commit_deps: []const publish_gate.CommitDep = &.{},
    /// The commit of the release of each of them. release.json names them only with it.
    dep_commits: []const []const u8 = &.{},
};

/// The commit of the release tag of each package in `plan.commit_deps`. The check used the files of
/// `plan.commit`, but an install takes the release. So each one must have a tag on `remote`, and its
/// folder must be the same in both commits. `a` is an arena.
fn releasedCommitsAlloc(
    a: Allocator,
    io: std.Io,
    plan: *const PackagePlan,
    worktree_top: []const u8,
    remote: []const u8,
    tool_env: tools.EnvLookup,
) Error![]const []const u8 {
    if (plan.commit_deps.len == 0) return &.{};
    var args: std.ArrayListUnmanaged([]const u8) = .empty;
    try args.appendSlice(a, &.{ "ls-remote", remote });
    for (plan.commit_deps) |dep| {
        try args.append(a, try std.fmt.allocPrint(a, "refs/tags/{s}", .{dep.tag}));
        try args.append(a, try std.fmt.allocPrint(a, "refs/tags/{s}^{{}}", .{dep.tag}));
    }
    const tags = tools.run(a, io, .git_publish_remote, .{
        .git_dir = worktree_top,
        .git_args = args.items,
        .env_lookup = tool_env,
    }) catch |err| return mapToolsErr(err);
    if (!runOk(tags)) {
        std.debug.print("qpk publish: cannot read the tags of '{s}': {s}\n", .{ remote, std.mem.trim(u8, tags.stderr, " \t\r\n") });
        return error.CommandFailed;
    }

    const commits = try a.alloc([]const u8, plan.commit_deps.len);
    for (plan.commit_deps, commits) |dep, *commit| {
        commit.* = parseRemoteTagCommit(tags.stdout, dep.tag) orelse {
            std.debug.print("qpk publish: '{s}' needs '{s}' {s}, which has no release yet; publish '{s}' first\n", .{ plan.name, dep.name, dep.version, dep.name });
            return error.DependencyNotReady;
        };
        if (std.mem.eql(u8, commit.*, plan.commit)) continue;
        // If this fails and the commit is not here either, the comparison below says so.
        _ = tools.run(a, io, .git_publish_remote, .{
            .git_dir = worktree_top,
            .git_args = &.{ "fetch", "--quiet", "--no-tags", remote, commit.* },
            .env_lookup = tool_env,
        }) catch |err| return mapToolsErr(err);
        var folders: [2][]const u8 = undefined;
        for (&folders, [_][]const u8{ commit.*, plan.commit }) |*folder, in| {
            const path = try std.fmt.allocPrint(a, "{s}:{s}", .{ in, dep.folder });
            const tree = tools.run(a, io, .git_publish_remote, .{
                .git_dir = worktree_top,
                .git_args = &.{ "rev-parse", "--verify", "--quiet", path },
                .env_lookup = tool_env,
            }) catch |err| return mapToolsErr(err);
            if (!runOk(tree)) {
                std.debug.print("qpk publish: cannot read '{s}' in commit {s} to compare it with the release '{s}'\n", .{ dep.folder, in, dep.tag });
                return error.CommandFailed;
            }
            folder.* = std.mem.trim(u8, tree.stdout, " \t\r\n");
        }
        if (!std.mem.eql(u8, folders[0], folders[1])) {
            std.debug.print("qpk publish: '{s}' needs '{s}', which changed since its release '{s}'; raise its version and publish it first\n", .{ plan.name, dep.name, dep.tag });
            return error.DependencyNotReady;
        }
    }
    return commits;
}

pub const PublishSourceLayout = struct {
    layout: release_fetch.SourceLayout,
    subdir: ?[]const u8,
};

/// Single owner for deciding `release.json`'s `source_layout` and `source_subdir` (#1807):
/// - Auto-built archives (`supplied_source_archive == false`) and root `--source-archive`
///   (`pkg_rel == "."` or `""`) always emit `source_layout: "package_root"` (no `source_subdir`).
/// - Supplied `--source-archive` for a monorepo subdir emits `source_layout: "closure"` and
///   normalized `source_subdir`.
pub fn sourceLayoutForPublish(pkg_rel: []const u8, supplied_source_archive: bool) Error!PublishSourceLayout {
    if (!supplied_source_archive or pkg_rel.len == 0 or std.mem.eql(u8, pkg_rel, ".")) {
        return .{ .layout = .package_root, .subdir = null };
    }
    const norm = manifest.normalizeRelativeSubdir(pkg_rel) orelse {
        std.debug.print("qpk publish: invalid package subdir '{s}' for closure source_layout\n", .{pkg_rel});
        return error.InvalidAsset;
    };
    return .{ .layout = .closure, .subdir = norm };
}

pub const PublishPackageOptions = struct {
    worktree_top: []const u8,
    stage_dir: []const u8,
    remote: []const u8 = "origin",
    source_archive_path: ?[]const u8 = null,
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
    w.writeAll(",\n  \"source_layout\": ") catch return error.OutOfMemory;
    writeJsonString(w, plan.source_layout.label()) catch return error.OutOfMemory;
    if (plan.source_layout == .closure) {
        const sub = plan.source_subdir orelse plan.rel;
        w.writeAll(",\n  \"source_subdir\": ") catch return error.OutOfMemory;
        writeJsonString(w, sub) catch return error.OutOfMemory;
    }
    if (plan.dep_commits.len > 0) {
        w.writeAll(",\n  \"dependencies\": [") catch return error.OutOfMemory;
        for (plan.commit_deps, plan.dep_commits, 0..) |dep, commit, i| {
            if (i > 0) w.writeByte(',') catch return error.OutOfMemory;
            w.writeAll("\n    { \"package\": ") catch return error.OutOfMemory;
            writeJsonString(w, dep.name) catch return error.OutOfMemory;
            w.writeAll(", \"version\": ") catch return error.OutOfMemory;
            writeJsonString(w, dep.version) catch return error.OutOfMemory;
            w.writeAll(", \"tag\": ") catch return error.OutOfMemory;
            writeJsonString(w, dep.tag) catch return error.OutOfMemory;
            w.writeAll(", \"commit\": ") catch return error.OutOfMemory;
            writeJsonString(w, commit) catch return error.OutOfMemory;
            w.writeAll(" }") catch return error.OutOfMemory;
        }
        w.writeAll("\n  ]") catch return error.OutOfMemory;
    }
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
        if (asset.min_os) |mo_s| {
            w.writeAll(",\n      \"min_os\": ") catch return error.OutOfMemory;
            writeJsonString(w, mo_s) catch return error.OutOfMemory;
        }
        if (asset.min_cpu) |level| {
            w.print(",\n      \"min_cpu\": \"{t}\"", .{level}) catch return error.OutOfMemory;
        }
        if (asset.backend) |b_s| {
            w.writeAll(",\n      \"backend\": ") catch return error.OutOfMemory;
            writeJsonString(w, b_s) catch return error.OutOfMemory;
        }
        if (asset.library_default) {
            w.writeAll(",\n      \"library\": \"" ++ release_fetch.LIBRARY_DEFAULT ++ "\"") catch return error.OutOfMemory;
        }
        if (asset.gpu_families.len > 0) {
            w.writeAll(",\n      \"gpu_families\": [") catch return error.OutOfMemory;
            for (asset.gpu_families, 0..) |gf, gi| {
                if (gi > 0) w.writeAll(", ") catch return error.OutOfMemory;
                writeJsonString(w, gf) catch return error.OutOfMemory;
            }
            w.writeByte(']') catch return error.OutOfMemory;
        }
        if (asset.min_metal) |mm_s| {
            w.writeAll(",\n      \"min_metal\": ") catch return error.OutOfMemory;
            writeJsonString(w, mm_s) catch return error.OutOfMemory;
        }
        if (asset.required_features.len > 0) {
            w.writeAll(",\n      \"required_features\": [") catch return error.OutOfMemory;
            for (asset.required_features, 0..) |rf, ri| {
                if (ri > 0) w.writeAll(", ") catch return error.OutOfMemory;
                writeJsonString(w, rf) catch return error.OutOfMemory;
            }
            w.writeByte(']') catch return error.OutOfMemory;
        }
        if (asset.abi) |ab| {
            w.writeAll(",\n      \"abi\": {") catch return error.OutOfMemory;
            var a_emitted: usize = 0;
            if (ab.backend_abi) |v| {
                w.print(" \"backend_abi\": {d}", .{v}) catch return error.OutOfMemory;
                a_emitted += 1;
            }
            if (ab.engine_abi) |v| {
                if (a_emitted > 0) w.writeByte(',') catch return error.OutOfMemory;
                w.print(" \"engine_abi\": {d}", .{v}) catch return error.OutOfMemory;
                a_emitted += 1;
            }
            if (ab.model_abi) |v| {
                if (a_emitted > 0) w.writeByte(',') catch return error.OutOfMemory;
                w.print(" \"model_abi\": {d}", .{v}) catch return error.OutOfMemory;
                a_emitted += 1;
            }
            w.writeAll(" }") catch return error.OutOfMemory;
        }
        if (asset.binaries.len > 0) {
            const b_order = try a.alloc(usize, asset.binaries.len);
            defer a.free(b_order);
            for (b_order, 0..) |*slot, bi| slot.* = bi;
            std.mem.sort(usize, b_order, asset.binaries, struct {
                fn less(items: []const release_fetch.BinaryEntry, x: usize, y: usize) bool {
                    return std.mem.order(u8, items[x].path, items[y].path) == .lt;
                }
            }.less);
            w.writeAll(",\n      \"binaries\": [") catch return error.OutOfMemory;
            for (b_order, 0..) |bidx, bi| {
                if (bi > 0) w.writeByte(',') catch return error.OutOfMemory;
                w.writeAll("\n        { \"path\": ") catch return error.OutOfMemory;
                writeJsonString(w, asset.binaries[bidx].path) catch return error.OutOfMemory;
                w.writeAll(", \"sha256\": ") catch return error.OutOfMemory;
                writeJsonString(w, &asset.binaries[bidx].sha256) catch return error.OutOfMemory;
                w.writeAll(" }") catch return error.OutOfMemory;
            }
            w.writeAll("\n      ]") catch return error.OutOfMemory;
        }
        w.writeAll("\n    }") catch return error.OutOfMemory;
        emitted += 1;
    }
    if (emitted > 0) w.writeAll("\n  ") catch return error.OutOfMemory;
    w.writeAll("]\n}\n") catch return error.OutOfMemory;
    return aw.toOwnedSlice();
}

pub fn formatSha256SumsAlloc(a: Allocator, assets: []const AssetSpec) Allocator.Error![]u8 {
    var entries: std.ArrayListUnmanaged(release_sums.SumEntry) = .empty;
    defer entries.deinit(a);
    for (assets) |asset| {
        if (asset.kind == .checksums or asset.kind == .signature) continue;
        try entries.append(a, .{ .name = asset.name, .sha256 = asset.sha256 });
    }
    return release_sums.formatSha256SumsEntriesAlloc(a, entries.items);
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
        if (!isLowerHex64(hex) or !manifest.isSafeReleaseAssetName(name)) return error.InvalidChecksums;
        if (out.get(name) != null) return error.InvalidChecksums;
        const key_dup = try a.dupe(u8, name);
        errdefer a.free(key_dup);
        try out.put(a, key_dup, hex[0..64].*);
    }
    return out;
}

fn freeSums(a: Allocator, sums: *std.StringArrayHashMapUnmanaged([64]u8)) void {
    for (sums.keys()) |name| a.free(name);
    sums.deinit(a);
}

const ReadBackError = error{ OutOfMemory, NotReadBack };

/// An install must read from `release.json` what the publish put in.
const ReleaseJsonCheck = struct {
    plan: *const PackagePlan,
    source_name: []const u8,
    assets: []const AssetSpec,

    pub fn verify(self: ReleaseJsonCheck, a: Allocator, text: []const u8) ReadBackError!void {
        var got = release_fetch.parseReleaseMetadataJsonAlloc(a, text) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else error.NotReadBack;
        defer got.deinit(a);
        const p = self.plan;
        for ([_][2][]const u8{
            .{ p.name, got.package },
            .{ p.version, got.version },
            .{ p.tag, got.tag },
            .{ p.commit, got.commit },
            .{ self.source_name, got.source_archive },
        }) |pair| if (!std.mem.eql(u8, pair[0], pair[1])) return error.NotReadBack;
        if (got.source_layout != p.source_layout) return error.NotReadBack;
        if (p.source_layout == .closure and !std.mem.eql(u8, p.source_subdir orelse p.rel, got.source_subdir.?)) return error.NotReadBack;

        var listed: usize = 0;
        for (self.assets) |*want| {
            if (want.kind != .source and want.kind != .prebuilt) continue;
            listed += 1;
            for (got.assets.items) |*have| {
                if (std.mem.eql(u8, want.name, have.name)) {
                    if (!sameAsset(want, have)) return error.NotReadBack;
                    break;
                }
            } else return error.NotReadBack;
        }
        if (listed != got.assets.items.len) return error.NotReadBack;
    }

    fn sameAsset(want: *const AssetSpec, got: *const release_fetch.MetadataAsset) bool {
        // A new field that an install reads must be compared here; then raise the number.
        comptime std.debug.assert(@typeInfo(release_fetch.MetadataAsset).@"struct".field_names.len == 15);
        if (got.has_unknown_constraint or got.is_prebuilt != (want.kind == .prebuilt) or !std.mem.eql(u8, &want.sha256, &got.sha256)) return false;
        const same = manifest_edit.same;
        if (!same(want.os, got.os) or !same(want.arch, got.arch) or !same(want.min_os, got.min_os) or !same(want.backend, got.backend)) return false;
        if (!same(want.gpu_families, got.gpu_families) or !same(want.min_metal, got.min_metal)) return false;
        if (!same(want.required_features, got.required_features) or !same(want.abi, got.abi)) return false;
        if (want.library_default != got.library_default or want.min_cpu != got.min_cpu) return false;
        if (want.binaries.len != got.binaries.len) return false;
        for (want.binaries) |w| {
            for (got.binaries) |g| {
                if (std.mem.eql(u8, w.path, g.path) and std.mem.eql(u8, &w.sha256, &g.sha256)) break;
            } else return false;
        }
        return true;
    }
};

const SumsCheck = struct {
    assets: []const AssetSpec,

    pub fn verify(self: SumsCheck, a: Allocator, text: []const u8) ReadBackError!void {
        var got = parseSha256SumsAlloc(a, text) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else error.NotReadBack;
        defer freeSums(a, &got);
        if (got.count() != self.assets.len) return error.NotReadBack;
        for (self.assets) |*want| {
            const sha = got.getPtr(want.name) orelse return error.NotReadBack;
            if (!std.mem.eql(u8, &want.sha256, sha)) return error.NotReadBack;
        }
    }
};

/// Writes a text of the release that `qpk install` reads. A public release never changes, so a text
/// that does not pass `check` must not get there.
fn writeReleaseText(a: Allocator, dist_fd: fsopen.Fd, name: []const u8, text: []const u8, check: anytype) Error!void {
    fsopen.replaceVerifiedFile(a, dist_fd, name, text, .{
        .source = .project,
        .max_bytes = release_fetch.RELEASE_TEXT_MAX_BYTES,
    }, check) catch |err| switch (err) {
        error.NotReadBack, error.TooLarge => {
            std.debug.print("qpk publish: qpk could not read the new {s} of this release ({s}), so nothing was published\n", .{ name, @errorName(err) });
            return error.InvalidAsset;
        },
        else => |e| return mapFsErr(e),
    };
}

pub fn parseRemoteReleaseJson(a: Allocator, raw_json: []const u8) Error!RemoteReleaseState {
    var parsed = qsyaml.json.parseFromSlice(std.json.Value, a, raw_json, .{}) catch |err| switch (err) {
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
pub fn openTypedDir(a: Allocator, path: []const u8, create: bool) Error!fsopen.Dir {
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
            // The branch can have moved since the checkout, and git cannot compare with a commit it does not have.
            var fetch_res = tools.run(a, io, .git_publish_remote, .{
                .git_dir = worktree_top,
                .git_args = &.{ "fetch", "--quiet", "--no-tags", remote, remote_sha },
                .env_lookup = tool_env,
            }) catch |err| return mapToolsErr(err);
            defer fetch_res.deinit(a);
            if (!runOk(fetch_res)) {
                std.debug.print(
                    "qpk publish --apply: cannot fetch commit {s} of '{s}/{s}' to compare it with HEAD: {s}\n",
                    .{ remote_sha, remote, default_info.branch, std.mem.trim(u8, fetch_res.stderr, " \t\r\n") },
                );
                return error.CommandFailed;
            }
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

/// The refresh of the attribution files replaces them, so neither may hold a change that git cannot bring back.
pub fn checkAttributionFilesCommitted(a: Allocator, io: std.Io, pkg_dir: []const u8, tool_env: tools.EnvLookup) Error!void {
    for ([_][]const u8{ license.NOTICES_FILE, license.CITATIONS_FILE }) |name| {
        var res = tools.run(a, io, .git_publish, .{
            .git_dir = pkg_dir,
            .git_args = &.{ "status", "--porcelain", "--untracked-files=all", "--ignored", "--", name },
            .env_lookup = tool_env,
        }) catch |err| return mapToolsErr(err);
        defer res.deinit(a);
        if (!runOk(res)) {
            std.debug.print("qpk publish: git status failed: {s}\n", .{std.mem.trim(u8, res.stderr, " \t\r\n")});
            return error.CommandFailed;
        }
        if (std.mem.trim(u8, res.stdout, " \t\r\n").len != 0) {
            std.debug.print("qpk publish: '{s}' has changes that are not committed, so no file was refreshed; commit or undo the changes, then run the command again\n", .{name});
            return error.DirtyWorktree;
        }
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

pub fn resolveRemoteRepoSlugAlloc(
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
            "qpk publish: cannot verify tag '{s}' signature: remote '{s}' is not a GitHub repository URL; name a remote on GitHub with --remote\n",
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
        // The tag can be right: only the question failed.
        return failRemoteTagVerification(a, io, worktree_top, remote, tag, pushed_this_run, tool_env, error.CommandFailed);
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

/// Files at the top of the repository that a package in a subfolder gets in its archive. A git
/// install of the same commit must give the same files (`license.preserveMonorepoAttribution`),
/// or an installed package cannot take over the signed release. It does not copy the generated
/// `CITATIONS.md`, so that file is not here.
const INJECTED_ROOT_NOTICE_FILES = [_][]const u8{ "LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md" };

fn isInjectedRootNoticeFile(name: []const u8) bool {
    for (INJECTED_ROOT_NOTICE_FILES) |fname| {
        if (std.mem.eql(u8, name, fname)) return true;
    }
    return false;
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
    const common_dir = std.mem.trimEnd(u8, gd_res.stdout, "\n");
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

    for (INJECTED_ROOT_NOTICE_FILES) |fname| {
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
            "-c",         "core.autocrlf=false",
            "-c",         "tar.umask=0022",
            "-c",         "tar.tar.gz.command=gzip -cn",
            "archive",    "--format=tar.gz",
            "--output",   out_archive_path,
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

/// The committed files a source archive must contain (#1844), as archive-relative paths.
/// Committed symlinks and gitlinks are refused by path. Together with
/// `compareArchiveTreeToCommitOdb` (nothing extra, same bytes and exec bit) this gives exact
/// equality between the archive and the commit.
const RequiredArchiveFiles = struct {
    paths: std.StringHashMapUnmanaged(void) = .empty,

    fn deinit(self: *RequiredArchiveFiles, a: Allocator) void {
        var it = self.paths.keyIterator();
        while (it.next()) |k| a.free(k.*);
        self.paths.deinit(a);
    }

    fn putPath(self: *RequiredArchiveFiles, a: Allocator, archive_rel: []const u8) Allocator.Error!void {
        if (self.paths.contains(archive_rel)) return;
        const dup = try a.dupe(u8, archive_rel);
        errdefer a.free(dup);
        try self.paths.put(a, dup, {});
    }

    fn addEntry(
        self: *RequiredArchiveFiles,
        a: Allocator,
        parent_fd: fsopen.Fd,
        name: []const u8,
        kind: fsopen.Kind,
        odb_rel: []const u8,
        archive_rel: []const u8,
        archive_label: []const u8,
    ) Error!void {
        switch (kind) {
            .directory => {
                var sub = fsopen.openDir(a, parent_fd, name, .{
                    .source = .project,
                    .max_bytes = 0,
                }) catch |err| return mapFsErr(err);
                defer sub.close();
                try self.addDirEntries(a, sub.fd, odb_rel, archive_rel, archive_label);
            },
            .file => try self.putPath(a, archive_rel),
            .symlink => {
                std.debug.print(
                    "qpk publish: {s} cannot include committed symlink '{s}'; replace the symlink with a regular file or remove it from the package\n",
                    .{ archive_label, odb_rel },
                );
                return error.InvalidAsset;
            },
            .other => {
                std.debug.print(
                    "qpk publish: {s} cannot include non-regular committed entry '{s}'; replace it with a regular file or remove it\n",
                    .{ archive_label, odb_rel },
                );
                return error.InvalidAsset;
            },
        }
    }

    fn addDirEntries(
        self: *RequiredArchiveFiles,
        a: Allocator,
        dir_fd: fsopen.Fd,
        odb_prefix: []const u8,
        archive_prefix: []const u8,
        archive_label: []const u8,
    ) Error!void {
        var it = fsopen.iterate(a, dir_fd) catch |err| return mapFsErr(err);
        defer it.deinit();
        while (it.next() catch |err| return mapFsErr(err)) |entry| {
            const odb_child = try joinRel(a, odb_prefix, entry.name);
            defer a.free(odb_child);
            const archive_child = try joinRel(a, archive_prefix, entry.name);
            defer a.free(archive_child);
            try self.addEntry(a, dir_fd, entry.name, entry.kind, odb_child, archive_child, archive_label);
        }
    }

    /// Adds the committed file or directory `odb_rel` (`""` is the repository root), stored in the
    /// archive at `archive_rel` (`""` is the archive root).
    fn addOdbPath(
        self: *RequiredArchiveFiles,
        a: Allocator,
        odb_root_fd: fsopen.Fd,
        odb_rel: []const u8,
        archive_rel: []const u8,
        gitlinks: []const []const u8,
        archive_label: []const u8,
    ) Error!void {
        if (publish_odb.findGitlinkUnderPath(gitlinks, odb_rel)) |gl| {
            std.debug.print(
                "qpk publish: {s} cannot include git submodule (gitlink) '{s}'; remove the submodule or vendor regular files instead\n",
                .{ archive_label, gl },
            );
            return error.InvalidAsset;
        }
        if (odb_rel.len == 0) return self.addDirEntries(a, odb_root_fd, "", archive_rel, archive_label);
        const st = (fsopen.statAnyOptional(a, odb_root_fd, odb_rel, .{
            .source = .project,
            .max_bytes = 0,
        }) catch |err| return mapFsErr(err)) orelse {
            std.debug.print(
                "qpk publish: {s} closure path '{s}' does not exist at the tagged commit\n",
                .{ archive_label, odb_rel },
            );
            return error.InvalidAsset;
        };
        try self.addEntry(a, odb_root_fd, odb_rel, st.kind, odb_rel, archive_rel, archive_label);
    }

    /// The files of an auto-built archive: the package tree at the archive root, plus every root
    /// notice file that `buildDeterministicSourceArchive` injects.
    fn forAutoPackage(
        a: Allocator,
        odb_root_fd: fsopen.Fd,
        pkg_rel: []const u8,
        gitlinks: []const []const u8,
        archive_label: []const u8,
    ) Error!RequiredArchiveFiles {
        var required: RequiredArchiveFiles = .{};
        errdefer required.deinit(a);
        const clean_rel = cleanOdbRel(pkg_rel);
        try required.addOdbPath(a, odb_root_fd, clean_rel, "", gitlinks, archive_label);
        if (clean_rel.len == 0) return required;
        for (INJECTED_ROOT_NOTICE_FILES) |fname| {
            if (required.paths.contains(fname)) continue;
            const st = (fsopen.statAnyOptional(a, odb_root_fd, fname, .{
                .source = .project,
                .max_bytes = 0,
            }) catch |err| return mapFsErr(err)) orelse continue;
            if (st.kind == .directory) continue;
            try required.addEntry(a, odb_root_fd, fname, st.kind, fname, fname, archive_label);
        }
        return required;
    }

    fn verifyPresent(
        self: *const RequiredArchiveFiles,
        a: Allocator,
        archive_root_fd: fsopen.Fd,
        archive_label: []const u8,
    ) Error!void {
        var it = self.paths.keyIterator();
        while (it.next()) |k| {
            const st = fsopen.statOptional(a, archive_root_fd, k.*, .{
                .source = .project,
                .max_bytes = 0,
            }, .file) catch |err| return mapFsErr(err);
            if (st == null) {
                std.debug.print(
                    "qpk publish: {s} is missing committed package file '{s}'\n",
                    .{ archive_label, k.* },
                );
                return error.InvalidAsset;
            }
        }
    }
};

fn joinRel(a: Allocator, prefix: []const u8, name: []const u8) Allocator.Error![]u8 {
    if (prefix.len == 0) return a.dupe(u8, name);
    return std.fmt.allocPrint(a, "{s}/{s}", .{ prefix, name });
}

/// Repo-relative path with `/` trimmed; the repository root (`"."`) becomes `""`.
fn cleanOdbRel(rel: []const u8) []const u8 {
    const clean = std.mem.trim(u8, rel, "/");
    return if (std.mem.eql(u8, clean, ".")) "" else clean;
}

fn compareArchiveTreeToCommitOdb(
    a: Allocator,
    archive_dir_fd: fsopen.Fd,
    odb_root_fd: fsopen.Fd,
    dir_rel: []const u8,
    fallback_notice_root_fd: ?fsopen.Fd,
    archive_label: []const u8,
) Error!void {
    var it = fsopen.iterate(a, archive_dir_fd) catch |err| return mapFsErr(err);
    defer it.deinit();
    var saw_entry = false;
    while (it.next() catch |err| return mapFsErr(err)) |entry| {
        saw_entry = true;
        const child_rel = if (dir_rel.len == 0)
            try a.dupe(u8, entry.name)
        else
            try std.fmt.allocPrint(a, "{s}/{s}", .{ dir_rel, entry.name });
        defer a.free(child_rel);

        switch (entry.kind) {
            .directory => {
                const odb_dir_st = fsopen.statOptional(a, odb_root_fd, child_rel, .{
                    .source = .project,
                    .max_bytes = 0,
                }, .directory) catch |err| return mapFsErr(err);
                if (odb_dir_st == null) {
                    std.debug.print(
                        "qpk publish: {s} contains directory '{s}', which does not exist at the tagged commit\n",
                        .{ archive_label, child_rel },
                    );
                    return error.InvalidAsset;
                }
                var sub = fsopen.openDir(a, archive_dir_fd, entry.name, .{
                    .source = .walk,
                    .max_bytes = 0,
                }) catch |err| return mapFsErr(err);
                defer sub.close();
                try compareArchiveTreeToCommitOdb(a, sub.fd, odb_root_fd, child_rel, fallback_notice_root_fd, archive_label);
            },
            .file => {
                if ((entry.stat.mode & 0o6000) != 0) {
                    std.debug.print(
                        "qpk publish: {s} entry '{s}' has forbidden setuid/setgid mode (0o{o})\n",
                        .{ archive_label, child_rel, entry.stat.mode & 0o7777 },
                    );
                    return error.InvalidAsset;
                }
                const got_sha = try hashFileInDir(a, archive_dir_fd, entry.name);
                var cmp_root_fd = odb_root_fd;
                const odb_st = (fsopen.statOptional(a, odb_root_fd, child_rel, .{
                    .source = .project,
                    .max_bytes = 0,
                }, .file) catch |err| return mapFsErr(err)) orelse blk_fb: {
                    if (dir_rel.len == 0 and isInjectedRootNoticeFile(entry.name)) {
                        if (fallback_notice_root_fd) |fb_fd| {
                            if (fsopen.statOptional(a, fb_fd, child_rel, .{
                                .source = .project,
                                .max_bytes = 0,
                            }, .file) catch |err| return mapFsErr(err)) |fb_st| {
                                cmp_root_fd = fb_fd;
                                break :blk_fb fb_st;
                            }
                        }
                    }
                    std.debug.print(
                        "qpk publish: {s} contains '{s}', which does not exist at the tagged commit\n",
                        .{ archive_label, child_rel },
                    );
                    return error.InvalidAsset;
                };
                const arch_exec = (entry.stat.mode & 0o100) != 0;
                const odb_exec = (odb_st.mode & 0o100) != 0;
                if (arch_exec != odb_exec) {
                    std.debug.print(
                        "qpk publish: {s} file '{s}' exec mode differs from the tagged commit (archive=0o{o}, commit=0o{o})\n",
                        .{ archive_label, child_rel, entry.stat.mode & 0o777, odb_st.mode & 0o777 },
                    );
                    return error.InvalidAsset;
                }
                const exp_sha = hashFileInDir(a, cmp_root_fd, child_rel) catch |err| return err;
                if (!std.mem.eql(u8, &got_sha, &exp_sha)) {
                    std.debug.print(
                        "qpk publish: {s} file '{s}' differs from the tagged commit (archive={s}, commit={s})\n",
                        .{ archive_label, child_rel, got_sha, exp_sha },
                    );
                    return error.InvalidAsset;
                }
            },
            else => {
                std.debug.print("qpk publish: {s} contains non-regular entry '{s}'\n", .{ archive_label, child_rel });
                return error.InvalidAsset;
            },
        }
    }
    if (dir_rel.len > 0 and !saw_entry) {
        // The commit has this directory, so it has files there. Name the first one, not the directory.
        var committed: RequiredArchiveFiles = .{};
        defer committed.deinit(a);
        try committed.addOdbPath(a, odb_root_fd, dir_rel, dir_rel, &.{}, archive_label);
        var first: ?[]const u8 = null;
        var files = committed.paths.keyIterator();
        while (files.next()) |k| {
            if (first == null or std.mem.lessThan(u8, k.*, first.?)) first = k.*;
        }
        if (first) |file| {
            std.debug.print("qpk publish: {s} is missing committed file '{s}'\n", .{ archive_label, file });
        } else {
            // A submodule is an empty directory in the extracted commit.
            std.debug.print("qpk publish: {s} contains empty directory '{s}'\n", .{ archive_label, dir_rel });
        }
        return error.InvalidAsset;
    }
}

fn verifyOdbPathPresentInArchive(
    a: Allocator,
    odb_root_fd: fsopen.Fd,
    archive_root_fd: fsopen.Fd,
    rel_path: []const u8,
    gitlinks: []const []const u8,
    archive_label: []const u8,
) Error!void {
    const clean = cleanOdbRel(rel_path);
    var required: RequiredArchiveFiles = .{};
    defer required.deinit(a);
    try required.addOdbPath(a, odb_root_fd, clean, clean, gitlinks, archive_label);
    try required.verifyPresent(a, archive_root_fd, archive_label);
}

/// If `packages/quickpack/qpk-paths.tsv` exists at the tagged commit and lists `pkg_rel` under
/// `qpk_packages`, verifies that EVERY `qpk_archive` path (file or full directory tree)
/// from `packages/quickpack/qpk-paths.tsv` is present in `archive_root_fd`.
fn verifyQpkPathsClosurePresentInArchive(
    a: Allocator,
    odb_root_fd: fsopen.Fd,
    archive_root_fd: fsopen.Fd,
    pkg_rel: []const u8,
    gitlinks: []const []const u8,
    archive_label: []const u8,
) Error!void {
    const tsv_bytes = (fsopen.readOptional(a, odb_root_fd, manifest.QPK_PATHS_FILE, .{
        .source = .project,
        .max_bytes = 1024 * 1024,
    }) catch |err| return mapFsErr(err)) orelse return;
    defer a.free(tsv_bytes);

    var pkg_in_closure = false;
    var archive_entries: std.ArrayListUnmanaged([]const u8) = .empty;
    defer archive_entries.deinit(a);

    var lines = std.mem.splitScalar(u8, tsv_bytes, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        const tab = std.mem.indexOfScalar(u8, line, '\t') orelse {
            std.debug.print("qpk publish: malformed row in packages/quickpack/qpk-paths.tsv: '{s}'\n", .{line});
            return error.InvalidAsset;
        };
        const sec = line[0..tab];
        const rel = line[tab + 1 ..];
        if (rel.len == 0 or std.mem.indexOfScalar(u8, rel, '\t') != null) {
            std.debug.print("qpk publish: malformed row in packages/quickpack/qpk-paths.tsv: '{s}'\n", .{line});
            return error.InvalidAsset;
        }
        if (std.mem.eql(u8, sec, "qpk_packages")) {
            if (std.mem.eql(u8, rel, pkg_rel)) pkg_in_closure = true;
        } else if (std.mem.eql(u8, sec, "qpk_archive")) {
            try archive_entries.append(a, rel);
        } else if (!manifest.isKnownQpkPathsSection(sec)) {
            std.debug.print("qpk publish: unknown section '{s}' in packages/quickpack/qpk-paths.tsv\n", .{sec});
            return error.InvalidAsset;
        }
    }
    if (!pkg_in_closure) return;
    for (archive_entries.items) |arch_rel| {
        try verifyOdbPathPresentInArchive(a, odb_root_fd, archive_root_fd, arch_rel, gitlinks, archive_label);
    }
}

fn printSourceArchiveReject(archive_label: []const u8, archive_path: []const u8, err: fetcher.FetchError, reject: fetcher.ArchiveRejectKind) void {
    switch (reject) {
        .forbidden_entry_type => std.debug.print("qpk publish: {s} '{s}' contains forbidden tar entry type\n", .{ archive_label, archive_path }),
        .forbidden_mode_bits => std.debug.print("qpk publish: {s} '{s}' contains forbidden setuid/setgid/sticky tar member\n", .{ archive_label, archive_path }),
        .absolute_member => std.debug.print("qpk publish: {s} '{s}' contains absolute member\n", .{ archive_label, archive_path }),
        .unsafe_member => std.debug.print("qpk publish: {s} '{s}' contains unsafe member\n", .{ archive_label, archive_path }),
        .duplicate_member => std.debug.print("qpk publish: {s} '{s}' contains duplicate member\n", .{ archive_label, archive_path }),
        .joined_names => std.debug.print("qpk publish: {s} '{s}' contains two names that are one on many disks\n", .{ archive_label, archive_path }),
        .git_metadata => std.debug.print("qpk publish: {s} '{s}' contains forbidden .git metadata member\n", .{ archive_label, archive_path }),
        .empty_archive => std.debug.print("qpk publish: {s} '{s}' is empty\n", .{ archive_label, archive_path }),
        .listing_mismatch => std.debug.print("qpk publish: {s} '{s}' tar listing count mismatch\n", .{ archive_label, archive_path }),
        .limits_exceeded => std.debug.print("qpk publish: {s} '{s}' exceeds archive entry/byte limits\n", .{ archive_label, archive_path }),
        .none => if (err == fetcher.FetchError.ArchiveTooLarge) {
            std.debug.print("qpk publish: {s} '{s}' exceeds archive entry/byte limits\n", .{ archive_label, archive_path });
        } else {
            std.debug.print("qpk publish: failed to inspect or extract {s} '{s}' ({s})\n", .{ archive_label, archive_path, @errorName(err) });
        },
    }
}

/// Single verification owner for both caller-supplied (`--source-archive`) and
/// auto-built (`buildDeterministicSourceArchive`) source archives (#1753, #1808):
/// 1. Extracts via `fetcher.extractVerifiedTarballToDirWithLimitsAndDiag` (enforcing tar
///    limits, path safety, no symlinks/hardlinks/devices/setuid/setgid/sticky/`.git`/dupes).
/// 2. Compares every unpacked file byte-for-byte and in exec mode against `odb_tree_path`
///    (with optional `fallback_notice_root_path` for root notice files injected into
///    auto-built subdir archives).
/// 3. Verifies every `required` file exists in the archive (catches `.gitattributes`
///    `export-ignore` omissions and incomplete closures).
/// Caller owns closing the returned unpacked `fsopen.Dir` and removing `unpack_path`.
fn extractAndVerifySourceArchiveAgainstOdb(
    a: Allocator,
    io: std.Io,
    archive_path: []const u8,
    archive_label: []const u8,
    unpack_path: []const u8,
    stage_dir: []const u8,
    odb_tree_path: []const u8,
    fallback_notice_root_path: ?[]const u8,
    required: *const RequiredArchiveFiles,
    limits: fetcher.ArchiveLimits,
    tool_env: tools.EnvLookup,
    reject_out: ?*fetcher.ArchiveRejectKind,
) Error!fsopen.Dir {
    if (reject_out) |out| out.* = .none;
    const base = std.fs.path.basename(archive_path);
    if (!manifest.isSafeReleaseAssetName(base) or !std.mem.endsWith(u8, base, ".tar.gz")) {
        std.debug.print("qpk publish: {s} '{s}' must have a safe .tar.gz filename\n", .{ archive_label, archive_path });
        return error.InvalidAsset;
    }

    errdefer fsopen.deleteRelTreeBestEffort(a, unpack_path);

    var reject: fetcher.ArchiveRejectKind = .none;
    _ = fetcher.extractVerifiedTarballToDirWithLimitsAndDiag(
        a,
        io,
        archive_path,
        unpack_path,
        base,
        stage_dir,
        limits,
        tool_env,
        &reject,
    ) catch |err| {
        if (reject_out) |out| out.* = reject;
        if (err == fetcher.FetchError.OutOfMemory) return error.OutOfMemory;
        printSourceArchiveReject(archive_label, archive_path, err, reject);
        return error.InvalidAsset;
    };

    var unpack_dir = try openTypedDir(a, unpack_path, false);
    errdefer unpack_dir.close();

    var odb_root = try openTypedDir(a, odb_tree_path, false);
    defer odb_root.close();

    var fallback_root_opt: ?fsopen.Dir = if (fallback_notice_root_path) |fb_path|
        try openTypedDir(a, fb_path, false)
    else
        null;
    defer if (fallback_root_opt) |*fb| fb.close();

    try compareArchiveTreeToCommitOdb(
        a,
        unpack_dir.fd,
        odb_root.fd,
        "",
        if (fallback_root_opt) |fb| fb.fd else null,
        archive_label,
    );
    try required.verifyPresent(a, unpack_dir.fd, archive_label);
    return unpack_dir;
}

/// Where `buildAndVerifyAutoSourceArchive` leaves the archive that `publishPackageRelease` uploads.
fn autoSourceArchivePathAlloc(a: Allocator, stage_dir: []const u8, pkg_name: []const u8) Allocator.Error![]u8 {
    return std.fmt.allocPrint(a, "{s}/auto-src-{s}/source.tar.gz", .{ stage_dir, pkg_name });
}

/// Builds the source archive of the package at `pkg_rel` and requires it to equal the commit
/// (#1808, #1844). `--check` and `--apply` both run it, and `--apply` uploads the archive it leaves
/// in `stage_dir`. `odb_repo_root_tree` is the extracted commit tree.
pub fn buildAndVerifyAutoSourceArchive(
    a: Allocator,
    io: std.Io,
    worktree_top: []const u8,
    odb_repo_root_tree: []const u8,
    pkg_rel: []const u8,
    pkg_name: []const u8,
    neighbours: *const publish_gate.Neighbours,
    commit: []const u8,
    gitlinks: []const []const u8,
    stage_dir: []const u8,
    tool_env: tools.EnvLookup,
) Error!void {
    var required = blk: {
        var odb_root = try openTypedDir(a, odb_repo_root_tree, false);
        defer odb_root.close();
        break :blk try RequiredArchiveFiles.forAutoPackage(a, odb_root.fd, pkg_rel, gitlinks, "source archive");
    };
    defer required.deinit(a);

    const archive_path = try autoSourceArchivePathAlloc(a, stage_dir, pkg_name);
    defer a.free(archive_path);
    const pkg_stage = std.fs.path.dirname(archive_path) orelse return error.IoFailed;
    var pkg_stage_d = try openTypedDir(a, pkg_stage, true);
    pkg_stage_d.close();

    try buildDeterministicSourceArchive(a, io, worktree_top, pkg_rel, commit, pkg_stage, archive_path, tool_env);

    const clean_rel = cleanOdbRel(pkg_rel);
    const pkg_tree = if (clean_rel.len == 0)
        try a.dupe(u8, odb_repo_root_tree)
    else
        try joinRel(a, odb_repo_root_tree, clean_rel);
    defer a.free(pkg_tree);
    const unpack_path = try std.fmt.allocPrint(a, "{s}/unpacked", .{pkg_stage});
    defer a.free(unpack_path);
    defer fsopen.deleteRelTreeBestEffort(a, unpack_path);
    var unpack_dir = try extractAndVerifySourceArchiveAgainstOdb(
        a,
        io,
        archive_path,
        "source archive",
        unpack_path,
        pkg_stage,
        pkg_tree,
        if (clean_rel.len == 0) null else odb_repo_root_tree,
        &required,
        .{},
        tool_env,
        null,
    );
    defer unpack_dir.close();

    publish_gate.validateStandaloneArchive(a, unpack_dir.fd, pkg_name, neighbours) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.NotStandalone => return error.NotStandalone,
        else => return error.IoFailed,
    };
}

/// Validates a caller-supplied `--source-archive <tar.gz>` against the tagged commit tree
/// already extracted to `odb_tree_root`:
/// 1. Safe `.tar.gz` filename and single-owner `fetcher.extractVerifiedTarballToDir` validation
///    + private-staging extraction (enforces entry/byte limits, refuses `..`, `/abs`, symlinks,
///    hardlinks, devices/FIFOs, setuid/setgid/sticky modes, `.git` metadata, and duplicate members).
/// 2. Checks every unpacked file and directory exists in `odb_tree_root`, files with the same bytes
///    and owner exec mode (and no setuid/setgid bits).
/// 3. Checks every file of `pkg_rel`, every `../` sibling directory referenced by `build.zig` /
///    `build.zig.zon`, and (for `qpk_packages`) every `qpk_archive` closure entry from
///    `packages/quickpack/qpk-paths.tsv` is present in the archive. A committed symlink or gitlink there is refused.
/// 4. Checks `<pkg_rel>/quickpack.yaml` in the archive matches `pkg_name`, `pkg_version`, and `expected_tag`.
/// 5. Runs `publish_gate.validateStandaloneArchiveCollectRefs` (root `LICENSE` present; every `../`
///    in every `build.zig` / `build.zig.zon` resolves inside the archive and exists there).
pub fn verifySuppliedSourceArchive(
    a: Allocator,
    io: std.Io,
    odb_tree_root: []const u8,
    pkg_rel: []const u8,
    pkg_name: []const u8,
    pkg_version: []const u8,
    expected_tag: []const u8,
    is_scoped: bool,
    gitlinks: []const []const u8,
    stage_dir: []const u8,
    archive_path: []const u8,
    tool_env: tools.EnvLookup,
) Error!void {
    return verifySuppliedSourceArchiveWithLimits(
        a,
        io,
        odb_tree_root,
        pkg_rel,
        pkg_name,
        pkg_version,
        expected_tag,
        is_scoped,
        gitlinks,
        stage_dir,
        archive_path,
        .{},
        tool_env,
        null,
    );
}

/// Unpacks an archive that holds the package at `pkg_rel` with the packages beside it, and requires that it equals
/// the commit: no other file, no changed file, and no missing file of the package, of a `../` folder that its build
/// names, or of `qpk-paths.tsv`. `--source-archive` and the bootstrap archive of qpk both come through here.
/// The caller closes the returned folder and removes `unpack_path`.
fn unpackClosureOfCommit(
    a: Allocator,
    io: std.Io,
    odb_tree_root: []const u8,
    pkg_rel: []const u8,
    pkg_name: []const u8,
    gitlinks: []const []const u8,
    stage_dir: []const u8,
    unpack_path: []const u8,
    archive_path: []const u8,
    archive_label: []const u8,
    limits: fetcher.ArchiveLimits,
    tool_env: tools.EnvLookup,
    reject_out: ?*fetcher.ArchiveRejectKind,
) Error!fsopen.Dir {
    errdefer fsopen.deleteRelTreeBestEffort(a, unpack_path);
    var odb_root = try openTypedDir(a, odb_tree_root, false);
    defer odb_root.close();
    var required: RequiredArchiveFiles = .{};
    defer required.deinit(a);
    const clean_rel = cleanOdbRel(pkg_rel);
    try required.addOdbPath(a, odb_root.fd, clean_rel, clean_rel, gitlinks, archive_label);

    var unpack_dir = try extractAndVerifySourceArchiveAgainstOdb(
        a,
        io,
        archive_path,
        archive_label,
        unpack_path,
        stage_dir,
        odb_tree_root,
        null,
        &required,
        limits,
        tool_env,
        reject_out,
    );
    errdefer unpack_dir.close();

    var ref_paths: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (ref_paths.items) |rp| a.free(rp);
        ref_paths.deinit(a);
    }
    publish_gate.validateStandaloneArchiveCollectRefs(a, unpack_dir.fd, pkg_name, &ref_paths) catch |err| return mapGateErr(err);
    for (ref_paths.items) |rp| {
        try verifyOdbPathPresentInArchive(a, odb_root.fd, unpack_dir.fd, rp, gitlinks, archive_label);
    }
    try verifyQpkPathsClosurePresentInArchive(a, odb_root.fd, unpack_dir.fd, pkg_rel, gitlinks, archive_label);
    return unpack_dir;
}

fn verifySuppliedSourceArchiveWithLimits(
    a: Allocator,
    io: std.Io,
    odb_tree_root: []const u8,
    pkg_rel: []const u8,
    pkg_name: []const u8,
    pkg_version: []const u8,
    expected_tag: []const u8,
    is_scoped: bool,
    gitlinks: []const []const u8,
    stage_dir: []const u8,
    archive_path: []const u8,
    limits: fetcher.ArchiveLimits,
    tool_env: tools.EnvLookup,
    reject_out: ?*fetcher.ArchiveRejectKind,
) Error!void {
    const unpack_path = try std.fmt.allocPrint(a, "{s}/src-archive-check", .{stage_dir});
    defer a.free(unpack_path);
    errdefer fsopen.deleteRelTreeBestEffort(a, unpack_path);

    var unpack_dir = try unpackClosureOfCommit(
        a,
        io,
        odb_tree_root,
        pkg_rel,
        pkg_name,
        gitlinks,
        stage_dir,
        unpack_path,
        archive_path,
        "--source-archive",
        limits,
        tool_env,
        reject_out,
    );
    defer unpack_dir.close();

    // Manifest inside the unpacked archive must match package name, version, and tag.
    const arch_mpath = if (pkg_rel.len == 0 or std.mem.eql(u8, pkg_rel, "."))
        try a.dupe(u8, manifest.MANIFEST_FILE)
    else
        try std.fmt.allocPrint(a, "{s}/{s}", .{ pkg_rel, manifest.MANIFEST_FILE });
    defer a.free(arch_mpath);
    const arch_mtext = fsopen.readAlloc(a, unpack_dir.fd, arch_mpath, .{
        .source = .project,
        .max_bytes = 4 * 1024 * 1024,
    }) catch |err| return mapFsErr(err);
    defer a.free(arch_mtext);
    var arch_m = manifest.Manifest.parseFromYaml(a, arch_mtext) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidAsset,
    };
    defer arch_m.deinit();
    const arch_ver_s = arch_m.version orelse return error.InvalidAsset;
    const arch_pv = semver.Version.parse(arch_ver_s) catch return error.InvalidAsset;
    const arch_ver = try arch_pv.formatAlloc(a);
    defer a.free(arch_ver);
    const arch_tag = semver.formatPublishTagAlloc(a, arch_m.name, arch_m.tag_prefix, arch_ver, is_scoped) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidAsset,
    };
    defer a.free(arch_tag);
    if (!std.mem.eql(u8, arch_m.name, pkg_name) or
        !std.mem.eql(u8, arch_ver, pkg_version) or
        !std.mem.eql(u8, arch_tag, expected_tag))
    {
        std.debug.print(
            "qpk publish: --source-archive manifest ({s} {s}, tag {s}) disagrees with package ({s} {s}, tag {s})\n",
            .{ arch_m.name, arch_ver, arch_tag, pkg_name, pkg_version, expected_tag },
        );
        return error.InvalidAsset;
    }
}

fn mapGateErr(err: anyerror) Error {
    return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.NotStandalone => error.NotStandalone,
        else => error.IoFailed,
    };
}

const PrebuiltMeta = struct {
    os: []u8,
    arch: []u8,
    min_os: ?[]u8 = null,
    min_cpu: ?release_fetch.X86Level = null,
    backend: ?[]u8 = null,
    library_default: bool = false,
    gpu_families: [][]u8 = &.{},
    min_metal: ?[]u8 = null,
    required_features: [][]u8 = &.{},
    abi: ?release_fetch.AbiSpec = null,
    binaries: []release_fetch.BinaryEntry = &.{},

    fn deinit(self: *PrebuiltMeta, a: Allocator) void {
        a.free(self.os);
        a.free(self.arch);
        if (self.min_os) |s| a.free(s);
        if (self.backend) |s| a.free(s);
        release_fetch.freeOwnedStrings(a, self.gpu_families);
        if (self.min_metal) |s| a.free(s);
        release_fetch.freeOwnedStrings(a, self.required_features);
        release_fetch.freeBinaryEntries(a, self.binaries);
    }
};

fn isAllowedPrebuiltOs(s: []const u8) bool {
    return std.mem.eql(u8, s, "macos") or std.mem.eql(u8, s, "linux");
}

fn isAllowedPrebuiltArch(s: []const u8) bool {
    return std.mem.eql(u8, s, "arm64") or std.mem.eql(u8, s, "x86_64");
}

fn isAllowedPrebuiltBackend(s: []const u8) bool {
    return std.mem.eql(u8, s, "metal") or
        std.mem.eql(u8, s, "cuda") or
        std.mem.eql(u8, s, "rdna4") or
        std.mem.eql(u8, s, "hip");
}

/// Parses and validates a `#1641` ready-built `<archive>.meta.json` build receipt.
/// Optional build-receipt-only `"toolchain"` object is permitted and stripped when
/// emitting canonical `release.json`. Any unknown key, missing required key (`os`, `arch`,
/// `binaries`, and `min_os` when `os == "macos"`), or `min_os` on `os == "linux"` fails closed.
pub fn parsePrebuiltMetaJsonAlloc(
    a: Allocator,
    raw_json: []const u8,
    expected_name: []const u8,
    expected_sha256: *const [64]u8,
) Error!PrebuiltMeta {
    var parsed = qsyaml.json.parseFromSlice(std.json.Value, a, raw_json, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            std.debug.print("qpk publish: invalid JSON in prebuilt receipt for '{s}'\n", .{expected_name});
            return error.InvalidAsset;
        },
    };
    defer parsed.deinit();

    const obj = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidAsset,
    };

    var os_opt: ?[]u8 = null;
    errdefer if (os_opt) |s| a.free(s);
    var arch_opt: ?[]u8 = null;
    errdefer if (arch_opt) |s| a.free(s);
    var min_os_opt: ?[]u8 = null;
    errdefer if (min_os_opt) |s| a.free(s);
    var backend_opt: ?[]u8 = null;
    errdefer if (backend_opt) |s| a.free(s);
    var min_cpu: ?release_fetch.X86Level = null;
    var library_default = false;
    var gpu_fams: [][]u8 = &.{};
    errdefer release_fetch.freeOwnedStrings(a, gpu_fams);
    var min_metal_opt: ?[]u8 = null;
    errdefer if (min_metal_opt) |s| a.free(s);
    var req_feats: [][]u8 = &.{};
    errdefer release_fetch.freeOwnedStrings(a, req_feats);
    var abi_opt: ?release_fetch.AbiSpec = null;
    var binaries: []release_fetch.BinaryEntry = &.{};
    errdefer release_fetch.freeBinaryEntries(a, binaries);

    var it = obj.iterator();
    while (it.next()) |kv| {
        const k = kv.key_ptr.*;
        const v = kv.value_ptr.*;
        if (std.mem.eql(u8, k, "schema")) {
            if (v != .integer or v.integer != 1) return error.InvalidAsset;
        } else if (std.mem.eql(u8, k, "kind")) {
            if (v != .string or !std.mem.eql(u8, v.string, "prebuilt")) return error.InvalidAsset;
        } else if (std.mem.eql(u8, k, "name")) {
            if (v != .string or !std.mem.eql(u8, v.string, expected_name)) {
                std.debug.print("qpk publish: receipt name disagrees with asset '{s}'\n", .{expected_name});
                return error.InvalidAsset;
            }
        } else if (std.mem.eql(u8, k, "sha256")) {
            if (v != .string or !std.ascii.eqlIgnoreCase(v.string, expected_sha256)) {
                std.debug.print("qpk publish: receipt sha256 disagrees with asset '{s}'\n", .{expected_name});
                return error.InvalidAsset;
            }
        } else if (std.mem.eql(u8, k, "toolchain")) {
            // Optional receipt-only provenance object; validated as object and stripped from release.json.
            if (v != .object) return error.InvalidAsset;
        } else if (std.mem.eql(u8, k, "os")) {
            if (v != .string or !isAllowedPrebuiltOs(v.string)) return error.InvalidAsset;
            os_opt = try a.dupe(u8, v.string);
        } else if (std.mem.eql(u8, k, "arch")) {
            if (v != .string or !isAllowedPrebuiltArch(v.string)) return error.InvalidAsset;
            arch_opt = try a.dupe(u8, v.string);
        } else if (std.mem.eql(u8, k, "min_os")) {
            if (v != .string or binary_inspect.parseVersion(v.string) == null) return error.InvalidAsset;
            min_os_opt = try a.dupe(u8, v.string);
        } else if (std.mem.eql(u8, k, "min_cpu")) {
            min_cpu = release_fetch.parseMinCpu(v) orelse {
                std.debug.print("qpk publish: 'min_cpu' of '{s}' must be x86_64_v2, x86_64_v3 or x86_64_v4\n", .{expected_name});
                return error.InvalidAsset;
            };
        } else if (std.mem.eql(u8, k, "backend")) {
            if (v != .string or !isAllowedPrebuiltBackend(v.string)) return error.InvalidAsset;
            backend_opt = try a.dupe(u8, v.string);
        } else if (std.mem.eql(u8, k, "library")) {
            if (v != .string or !std.mem.eql(u8, v.string, release_fetch.LIBRARY_DEFAULT)) return error.InvalidAsset;
            library_default = true;
        } else if (std.mem.eql(u8, k, "min_metal")) {
            if (v != .string or (!std.mem.eql(u8, v.string, "3.2") and !std.mem.eql(u8, v.string, "4.0"))) {
                return error.InvalidAsset;
            }
            min_metal_opt = try a.dupe(u8, v.string);
        } else if (std.mem.eql(u8, k, "gpu_families")) {
            const arr = switch (v) {
                .array => |ar| ar,
                else => return error.InvalidAsset,
            };
            if (arr.items.len == 0) return error.InvalidAsset;
            var list: std.ArrayListUnmanaged([]u8) = .empty;
            errdefer {
                for (list.items) |s| a.free(s);
                list.deinit(a);
            }
            for (arr.items) |item| {
                const s = switch (item) {
                    .string => |st| st,
                    else => return error.InvalidAsset,
                };
                if (s.len == 0) return error.InvalidAsset;
                try list.ensureUnusedCapacity(a, 1);
                list.appendAssumeCapacity(try a.dupe(u8, s));
            }
            gpu_fams = try list.toOwnedSlice(a);
        } else if (std.mem.eql(u8, k, "required_features")) {
            const arr = switch (v) {
                .array => |ar| ar,
                else => return error.InvalidAsset,
            };
            var list: std.ArrayListUnmanaged([]u8) = .empty;
            errdefer {
                for (list.items) |s| a.free(s);
                list.deinit(a);
            }
            for (arr.items) |item| {
                const s = switch (item) {
                    .string => |st| st,
                    else => return error.InvalidAsset,
                };
                if (quickdevice.profile.lookupFeatureSpec(s) == null) {
                    std.debug.print("qpk publish: unknown required_features entry '{s}' in '{s}'\n", .{ s, expected_name });
                    return error.InvalidAsset;
                }
                try list.ensureUnusedCapacity(a, 1);
                list.appendAssumeCapacity(try a.dupe(u8, s));
            }
            req_feats = try list.toOwnedSlice(a);
        } else if (std.mem.eql(u8, k, "abi")) {
            const abo = switch (v) {
                .object => |o| o,
                else => return error.InvalidAsset,
            };
            var ab: release_fetch.AbiSpec = .{};
            var ait = abo.iterator();
            while (ait.next()) |akv| {
                const ak = akv.key_ptr.*;
                const av = akv.value_ptr.*;
                if (av != .integer or av.integer < 0 or av.integer > std.math.maxInt(u32)) return error.InvalidAsset;
                if (std.mem.eql(u8, ak, "backend_abi")) {
                    ab.backend_abi = @intCast(av.integer);
                } else if (std.mem.eql(u8, ak, "engine_abi")) {
                    ab.engine_abi = @intCast(av.integer);
                } else if (std.mem.eql(u8, ak, "model_abi")) {
                    ab.model_abi = @intCast(av.integer);
                } else {
                    std.debug.print("qpk publish: unknown abi key '{s}' in '{s}'\n", .{ ak, expected_name });
                    return error.InvalidAsset;
                }
            }
            abi_opt = ab;
        } else if (std.mem.eql(u8, k, "binaries")) {
            const arr = switch (v) {
                .array => |ar| ar,
                else => return error.InvalidAsset,
            };
            if (arr.items.len == 0) return error.InvalidAsset;
            var list: std.ArrayListUnmanaged(release_fetch.BinaryEntry) = .empty;
            errdefer {
                for (list.items) |*b| b.deinit(a);
                list.deinit(a);
            }
            for (arr.items) |item| {
                const bo = switch (item) {
                    .object => |o| o,
                    else => return error.InvalidAsset,
                };
                if (bo.count() != 2) return error.InvalidAsset;
                const bp = switch (bo.get("path") orelse return error.InvalidAsset) {
                    .string => |s| s,
                    else => return error.InvalidAsset,
                };
                const bs = switch (bo.get("sha256") orelse return error.InvalidAsset) {
                    .string => |s| s,
                    else => return error.InvalidAsset,
                };
                if (!manifest.isSafeRelPath(bp) or !isLowerHex64(bs)) return error.InvalidAsset;
                for (list.items) |prev| {
                    if (std.mem.eql(u8, prev.path, bp)) return error.InvalidAsset;
                }
                try list.ensureUnusedCapacity(a, 1);
                list.appendAssumeCapacity(.{
                    .path = try a.dupe(u8, bp),
                    .sha256 = bs[0..64].*,
                });
            }
            binaries = try list.toOwnedSlice(a);
        } else {
            std.debug.print("qpk publish: unknown key '{s}' in prebuilt receipt for '{s}'\n", .{ k, expected_name });
            return error.InvalidAsset;
        }
    }

    const os_s = os_opt orelse {
        std.debug.print("qpk publish: prebuilt receipt for '{s}' missing required 'os'\n", .{expected_name});
        return error.InvalidAsset;
    };
    const arch_s = arch_opt orelse {
        std.debug.print("qpk publish: prebuilt receipt for '{s}' missing required 'arch'\n", .{expected_name});
        return error.InvalidAsset;
    };
    if (binaries.len == 0) {
        std.debug.print("qpk publish: prebuilt receipt for '{s}' missing required 'binaries'\n", .{expected_name});
        return error.InvalidAsset;
    }
    if (library_default and backend_opt != null) {
        std.debug.print("qpk publish: prebuilt receipt for '{s}' has both 'backend' and 'library'; keep the one that names its library\n", .{expected_name});
        return error.InvalidAsset;
    }
    if (std.mem.eql(u8, os_s, "macos")) {
        if (min_os_opt == null) {
            std.debug.print("qpk publish: macOS prebuilt receipt for '{s}' requires 'min_os'\n", .{expected_name});
            return error.InvalidAsset;
        }
    } else if (min_os_opt != null) {
        std.debug.print("qpk publish: prebuilt receipt for '{s}' cannot set 'min_os' on os='{s}' (macOS only)\n", .{ expected_name, os_s });
        return error.InvalidAsset;
    }
    if (min_cpu != null and !std.mem.eql(u8, arch_s, "x86_64")) {
        std.debug.print("qpk publish: prebuilt receipt for '{s}' cannot set 'min_cpu' on arch='{s}' (x86_64 only)\n", .{ expected_name, arch_s });
        return error.InvalidAsset;
    }

    return .{
        .os = os_s,
        .arch = arch_s,
        .min_os = min_os_opt,
        .min_cpu = min_cpu,
        .backend = backend_opt,
        .library_default = library_default,
        .gpu_families = gpu_fams,
        .min_metal = min_metal_opt,
        .required_features = req_feats,
        .abi = abi_opt,
        .binaries = binaries,
    };
}

/// Verifies that a prebuilt archive filename matches the exact canonical form
/// `<prefix>-<version>-<os_label>-<arch>[-<backend>][-<gpu_family_1>[-<gpu_family_2>...]].tar.gz`,
/// where `<prefix>` is `tag_prefix` (when set) or `pkg_name`, `<os_label>` is `"darwin"` for
/// macOS or `"linux"` for Linux, `-<backend>` appears iff `meta_backend` is set, and each
/// declared `gpu_families` entry appears as `-<family>` in order (no extra or mismatched
/// suffix permitted) (#1641).
pub fn validatePrebuiltAssetFilename(
    a: Allocator,
    base: []const u8,
    expected_pkg_name: []const u8,
    expected_pkg_version: []const u8,
    expected_tag_prefix: ?[]const u8,
    meta_os: []const u8,
    meta_arch: []const u8,
    meta_backend: ?[]const u8,
    meta_gpu_families: []const []const u8,
) Error!void {
    if (!std.mem.endsWith(u8, base, ".tar.gz")) {
        std.debug.print("qpk publish: prebuilt asset '{s}' must end with .tar.gz\n", .{base});
        return error.InvalidAsset;
    }
    const stem = base[0 .. base.len - ".tar.gz".len];
    const prefix = if (expected_tag_prefix) |tp| (if (tp.len > 0) tp else expected_pkg_name) else expected_pkg_name;
    const os_label: []const u8 = if (std.mem.eql(u8, meta_os, "macos")) "darwin" else meta_os;

    var expected: std.ArrayListUnmanaged(u8) = .empty;
    defer expected.deinit(a);
    try expected.print(a, "{s}-{s}-{s}-{s}", .{ prefix, expected_pkg_version, os_label, meta_arch });
    if (meta_backend) |b| {
        try expected.print(a, "-{s}", .{b});
    }
    for (meta_gpu_families) |fam| {
        try expected.print(a, "-{s}", .{fam});
    }
    if (!std.mem.eql(u8, stem, expected.items)) {
        std.debug.print(
            "qpk publish: prebuilt filename '{s}' does not match expected '{s}.tar.gz' (from package/version/os/arch/backend/gpu_families)\n",
            .{ base, expected.items },
        );
        return error.InvalidAsset;
    }
}

fn prebuiltDomainsOverlap(a_spec: *const AssetSpec, b_spec: *const AssetSpec) bool {
    const a_os = a_spec.os orelse return false;
    const b_os = b_spec.os orelse return false;
    const a_arch = a_spec.arch orelse return false;
    const b_arch = b_spec.arch orelse return false;
    if (!std.mem.eql(u8, a_os, b_os) or !std.mem.eql(u8, a_arch, b_arch)) return false;

    // Omitted backend acts as wildcard for overlap detection (#1641 item 5).
    if (a_spec.backend != null and b_spec.backend != null and
        !std.ascii.eqlIgnoreCase(a_spec.backend.?, b_spec.backend.?))
    {
        return false;
    }

    // Omitted gpu_families acts as wildcard for overlap detection (#1641 item 5).
    if (a_spec.gpu_families.len == 0 or b_spec.gpu_families.len == 0) return true;
    for (a_spec.gpu_families) |fa| {
        for (b_spec.gpu_families) |fb| {
            if (std.ascii.eqlIgnoreCase(fa, fb)) return true;
        }
    }
    return false;
}

/// Refuses overlapping prebuilt assets whose `(os, arch, backend, gpu_families)` domains
/// intersect (omitted `backend` or `gpu_families` acts as wildcard) so selection is unique (#1641).
pub fn checkNoOverlappingPrebuilts(assets: []const AssetSpec) Error!void {
    for (assets, 0..) |*lhs, i| {
        if (lhs.kind != .prebuilt) continue;
        for (assets[i + 1 ..]) |*rhs| {
            if (rhs.kind != .prebuilt) continue;
            if (prebuiltDomainsOverlap(lhs, rhs)) {
                std.debug.print(
                    "qpk publish: overlapping prebuilt assets '{s}' and '{s}' match the same machine target\n",
                    .{ lhs.name, rhs.name },
                );
                return error.InvalidAsset;
            }
        }
    }
}

fn splitAssetArg(raw_arg: []const u8) struct { archive: []const u8, explicit_meta: ?[]const u8 } {
    if (std.mem.indexOfScalar(u8, raw_arg, '=')) |eq| {
        return .{ .archive = raw_arg[0..eq], .explicit_meta = raw_arg[eq + 1 ..] };
    }
    return .{ .archive = raw_arg, .explicit_meta = null };
}

/// True if an `--asset` is an archive. Later checks refuse one without a build receipt, except qpk's own.
pub fn namesArchive(extra_assets: []const []const u8) bool {
    for (extra_assets) |raw| {
        if (std.mem.endsWith(u8, splitAssetArg(raw).archive, ".tar.gz")) return true;
    }
    return false;
}

test "namesArchive" {
    try std.testing.expect(!namesArchive(&.{}));
    try std.testing.expect(!namesArchive(&.{ "dist/release.pub", "install-qpk.sh" }));
    try std.testing.expect(namesArchive(&.{ "dist/release.pub", "dist/a-0.1.0-linux-x86_64.tar.gz=a.meta.json" }));
}

fn isAuxiliaryAssetName(base: []const u8) bool {
    return std.mem.eql(u8, base, "release.pub") or
        std.mem.eql(u8, base, "provenance.json") or
        std.mem.eql(u8, base, "install-qpk.sh");
}

/// The name of the archive that `install-qpk.sh --from-source` builds: qpk with the packages that it needs, for a
/// computer without qpk. The source archive of the package is another file, which `qpk publish` packs.
/// Its files must equal the commit (`unpackClosureOfCommit`), because users build and run them.
fn isBootstrapArchiveName(base: []const u8, version: []const u8) bool {
    const rest = if (std.mem.startsWith(u8, base, "quickpack-")) base["quickpack-".len..] else return false;
    return std.mem.startsWith(u8, rest, version) and std.mem.eql(u8, rest[version.len..], "-bootstrap.tar.gz");
}

test "isBootstrapArchiveName" {
    try std.testing.expect(isBootstrapArchiveName("quickpack-0.7.8-bootstrap.tar.gz", "0.7.8"));
    for ([_][]const u8{ "quickpack-0.7.80-bootstrap.tar.gz", "quickpack-0.7-bootstrap.tar.gz", "qpk-0.7.8-bootstrap.tar.gz", "quickpack-0.7.8-source.tar.gz", "quickpack-0.7.8-bootstrap.tar.gz.tar.gz" }) |name| {
        try std.testing.expect(!isBootstrapArchiveName(name, "0.7.8"));
    }
}

fn stageAndValidateExtraAssets(
    a: Allocator,
    io: std.Io,
    expected_pkg_name: []const u8,
    expected_pkg_version: []const u8,
    expected_pkg_kind: ?manifest.DepKind,
    expected_tag_prefix: ?[]const u8,
    pkg_dir: ?[]const u8,
    repo_root_tree: ?[]const u8,
    gitlinks: []const []const u8,
    remote_repo_slug: ?[]const u8,
    dist_dir_path: []const u8,
    dist_dir_fd: fsopen.Fd,
    stage_dir: []const u8,
    extra_assets: []const []const u8,
    tool_env: tools.EnvLookup,
    assets: *std.ArrayListUnmanaged(AssetSpec),
) Error!void {
    for (extra_assets, 0..) |raw_arg, idx| {
        const spec = splitAssetArg(raw_arg);
        if (spec.archive.len == 0) return error.InvalidAsset;
        const base = std.fs.path.basename(spec.archive);
        if (!manifest.isSafeReleaseAssetName(base)) return error.InvalidAsset;
        for (assets.items) |prev| {
            if (std.mem.eql(u8, prev.name, base)) {
                std.debug.print("qpk publish: the release already has a file '{s}'; each file name can be there only once\n", .{base});
                return error.InvalidAsset;
            }
        }

        const dst_path = try std.fmt.allocPrint(a, "{s}/{s}", .{ dist_dir_path, base });
        errdefer a.free(dst_path);
        var acp = tools.run(a, io, .copy_fs, .{
            .copy_mode = .plain,
            .copy_src = spec.archive,
            .copy_dst = dst_path,
            .env_lookup = tool_env,
        }) catch |err| return mapToolsErr(err);
        defer acp.deinit(a);
        if (!runOk(acp)) return error.InvalidAsset;

        const a_sha = try hashFileInDir(a, dist_dir_fd, base);

        // Locate explicit `=<meta.json>` or sibling `<archive>.meta.json`.
        var sibling_meta_owned: ?[]u8 = null;
        defer if (sibling_meta_owned) |p| a.free(p);
        var meta_bytes_opt: ?[]u8 = null;
        defer if (meta_bytes_opt) |b| a.free(b);

        if (spec.explicit_meta) |mp| {
            if (mp.len == 0) return error.InvalidAsset;
            const mp_dir = std.fs.path.dirname(mp) orelse ".";
            const mp_base = std.fs.path.basename(mp);
            var mdir = openTypedDir(a, mp_dir, false) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => {
                    std.debug.print("qpk publish: failed to open prebuilt receipt dir for '{s}'\n", .{mp});
                    return error.InvalidAsset;
                },
            };
            defer mdir.close();
            meta_bytes_opt = fsopen.readAlloc(a, mdir.fd, mp_base, .{
                .source = .project,
                .max_bytes = 1024 * 1024,
            }) catch |err| switch (err) {
                fsopen.Error.OutOfMemory => return error.OutOfMemory,
                else => {
                    std.debug.print("qpk publish: failed to read prebuilt receipt '{s}'\n", .{mp});
                    return error.InvalidAsset;
                },
            };
        } else if (std.mem.endsWith(u8, base, ".tar.gz")) {
            sibling_meta_owned = try std.fmt.allocPrint(a, "{s}.meta.json", .{spec.archive});
            const sm_dir = std.fs.path.dirname(sibling_meta_owned.?) orelse ".";
            const sm_base = std.fs.path.basename(sibling_meta_owned.?);
            var mdir = try openTypedDir(a, sm_dir, false);
            defer mdir.close();
            meta_bytes_opt = fsopen.readOptional(a, mdir.fd, sm_base, .{
                .source = .project,
                .max_bytes = 1024 * 1024,
            }) catch |err| switch (err) {
                fsopen.Error.OutOfMemory => return error.OutOfMemory,
                else => return error.InvalidAsset,
            };
        }

        if (meta_bytes_opt) |meta_bytes| {
            if (!std.mem.endsWith(u8, base, ".tar.gz")) {
                std.debug.print("qpk publish: prebuilt receipt requires a .tar.gz archive (got '{s}')\n", .{base});
                return error.InvalidAsset;
            }
            var pm = try parsePrebuiltMetaJsonAlloc(a, meta_bytes, base, &a_sha);
            errdefer pm.deinit(a);

            try validatePrebuiltAssetFilename(
                a,
                base,
                expected_pkg_name,
                expected_pkg_version,
                expected_tag_prefix,
                pm.os,
                pm.arch,
                pm.backend,
                pm.gpu_families,
            );

            const check_dir = try std.fmt.allocPrint(a, "{s}/prebuilt-check-{d}", .{ stage_dir, idx });
            defer a.free(check_dir);
            defer fsopen.deleteRelTreeBestEffort(a, check_dir);
            _ = fetcher.extractVerifiedTarballToDir(a, io, dst_path, check_dir, base, stage_dir, tool_env) catch |err| {
                if (err == fetcher.FetchError.OutOfMemory) return error.OutOfMemory;
                std.debug.print("qpk publish: prebuilt archive '{s}' rejected by archive validator ({s})\n", .{ base, @errorName(err) });
                return error.InvalidAsset;
            };

            var cdir = try openTypedDir(a, check_dir, false);
            defer cdir.close();
            const mtext = fsopen.readAlloc(a, cdir.fd, manifest.MANIFEST_FILE, .{
                .source = .project,
                .max_bytes = 4 * 1024 * 1024,
            }) catch |err| switch (err) {
                fsopen.Error.OutOfMemory => return error.OutOfMemory,
                else => {
                    std.debug.print("qpk publish: prebuilt archive '{s}' is missing root quickpack.yaml\n", .{base});
                    return error.InvalidAsset;
                },
            };
            defer a.free(mtext);
            var pkg_m = manifest.Manifest.parseFromYaml(a, mtext) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => {
                    std.debug.print("qpk publish: prebuilt archive '{s}' has invalid quickpack.yaml\n", .{base});
                    return error.InvalidAsset;
                },
            };
            defer pkg_m.deinit();
            if (expected_pkg_name.len > 0 and !std.mem.eql(u8, pkg_m.name, expected_pkg_name)) {
                std.debug.print(
                    "qpk publish: prebuilt archive '{s}' manifest package.name '{s}' disagrees with '{s}'\n",
                    .{ base, pkg_m.name, expected_pkg_name },
                );
                return error.InvalidAsset;
            }
            if (expected_pkg_version.len > 0) {
                const arch_ver_raw = pkg_m.version orelse {
                    std.debug.print(
                        "qpk publish: prebuilt archive '{s}' manifest missing package.version (expected '{s}')\n",
                        .{ base, expected_pkg_version },
                    );
                    return error.InvalidAsset;
                };
                const arch_pv = semver.Version.parse(arch_ver_raw) catch {
                    std.debug.print(
                        "qpk publish: prebuilt archive '{s}' manifest has invalid package.version '{s}'\n",
                        .{ base, arch_ver_raw },
                    );
                    return error.InvalidAsset;
                };
                const arch_ver = try arch_pv.formatAlloc(a);
                defer a.free(arch_ver);
                if (!std.mem.eql(u8, arch_ver, expected_pkg_version)) {
                    std.debug.print(
                        "qpk publish: prebuilt archive '{s}' manifest package.version '{s}' disagrees with '{s}'\n",
                        .{ base, arch_ver, expected_pkg_version },
                    );
                    return error.InvalidAsset;
                }
            }
            if (pkg_m.package_kind != expected_pkg_kind) {
                const got_k = if (pkg_m.package_kind) |k| k.sectionPrefix() else "none";
                const exp_k = if (expected_pkg_kind) |k| k.sectionPrefix() else "none";
                std.debug.print(
                    "qpk publish: prebuilt archive '{s}' manifest package.kind '{s}' disagrees with '{s}'\n",
                    .{ base, got_k, exp_k },
                );
                return error.InvalidAsset;
            }
            release_fetch.verifyPrebuiltTreeAgainstManifest(
                a,
                check_dir,
                &pkg_m,
                pm.os,
                pm.arch,
                release_fetch.archiveEntrypoint(pm.backend, pm.library_default),
                pm.abi,
                null,
                pm.min_os,
                pm.binaries,
                base,
            ) catch |err| return switch (err) {
                release_fetch.Error.OutOfMemory => error.OutOfMemory,
                else => error.InvalidAsset,
            };

            // B2 (#1784 PR B): single-owner ready-built dependency validation using the real
            // parsed manifest (`pkg_m`). Any non-`source_only` dependency that end users cannot
            // resolve (path/unpinned input or same-repo sibling with `publish: false`) is refused.
            // The archive must also hold every file that the manifest names for these dependencies.
            try dep_manifest.bindToPackage(a, &pkg_m, .{ .source = .github }, cdir.fd);
            for (pkg_m.deps.items) |*dep| {
                if (dep.source_only) continue;
                if (fetcher.releaseInputError(a, dep)) |why| {
                    std.debug.print(
                        "qpk publish: prebuilt archive '{s}' declares non-source_only dependency '{s}' that end users cannot resolve ({s}); mark '{s}' with `source_only: true` or replace it with a published dependency\n",
                        .{ base, dep.name, why, dep.name },
                    );
                    return error.InvalidAsset;
                }
                dep_manifest.checkDeclaredByPackage(dep, pkg_m.name) catch {
                    std.debug.print("qpk publish: prebuilt archive '{s}' cannot be installed\n", .{base});
                    return error.InvalidAsset;
                };
                if (dep.source == .github and repo_root_tree != null and remote_repo_slug != null and
                    dep.repo != null and dep.subdir != null and
                    std.ascii.eqlIgnoreCase(dep.repo.?, remote_repo_slug.?))
                {
                    var odb_root = try openTypedDir(a, repo_root_tree.?, false);
                    defer odb_root.close();
                    var sib_ident_opt = parseManifestIdentity(a, odb_root.fd, dep.subdir.?, true) catch |err| return switch (err) {
                        error.OutOfMemory => error.OutOfMemory,
                        else => error.InvalidAsset,
                    };
                    defer if (sib_ident_opt) |*si| si.deinit(a);
                    if (sib_ident_opt == null or !sib_ident_opt.?.publishable) {
                        std.debug.print(
                            "qpk publish: prebuilt archive '{s}' declares same-repo dependency '{s}' ({s}) which is not published (publish: false); mark '{s}' with `source_only: true` in quickpack.yaml or publish it first\n",
                            .{ base, dep.name, dep.subdir.?, dep.name },
                        );
                        return error.InvalidAsset;
                    }
                }
            }

            // Last, because the checks above name the exact field. `qpk lock` refuses such a release:
            // the lock would depend on the archive a machine takes.
            if (pkg_dir) |pd| {
                var pdir = try openTypedDir(a, pd, false);
                defer pdir.close();
                const src_text = fsopen.readAlloc(a, pdir.fd, manifest.MANIFEST_FILE, .{
                    .source = .project,
                    .max_bytes = manifest.manifest_max_bytes,
                }) catch |err| return mapFsErr(err);
                defer a.free(src_text);
                if (!std.mem.eql(u8, src_text, mtext)) {
                    std.debug.print(
                        "qpk publish: quickpack.yaml in the prebuilt archive '{s}' differs from the package's quickpack.yaml at the published commit; build the archive again with that file\n",
                        .{base},
                    );
                    return error.InvalidAsset;
                }
            }

            const base_dup = try a.dupe(u8, base);
            errdefer a.free(base_dup);
            try assets.append(a, .{
                .name = base_dup,
                .path = dst_path,
                .sha256 = a_sha,
                .kind = .prebuilt,
                .os = pm.os,
                .arch = pm.arch,
                .min_os = pm.min_os,
                .min_cpu = pm.min_cpu,
                .backend = pm.backend,
                .library_default = pm.library_default,
                .gpu_families = pm.gpu_families,
                .min_metal = pm.min_metal,
                .required_features = pm.required_features,
                .abi = pm.abi,
                .binaries = pm.binaries,
            });
            continue;
        }

        // No `.meta.json` receipt: ONLY allow explicit non-tarball release helpers
        // (`provenance.json`, `install-qpk.sh`) or standalone `qpk`
        // installer tarballs (containing `bin/qpk` or root `qpk` for `qpk-*` without
        // `quickpack.yaml`, or the source for `isBootstrapArchiveName`) as `.auxiliary`. Refuse everything else (including `.tgz`,
        // raw binaries, or package `.tar.gz` missing its receipt) (#1641).
        if (isAuxiliaryAssetName(base)) {
            const base_dup = try a.dupe(u8, base);
            errdefer a.free(base_dup);
            try assets.append(a, .{
                .name = base_dup,
                .path = dst_path,
                .sha256 = a_sha,
                .kind = .auxiliary,
            });
            continue;
        }

        if (std.mem.endsWith(u8, base, ".tar.gz")) {
            const probe_dir = try std.fmt.allocPrint(a, "{s}/aux-check-{d}", .{ stage_dir, idx });
            defer a.free(probe_dir);
            defer fsopen.deleteRelTreeBestEffort(a, probe_dir);
            const is_qpk_pkg = std.mem.eql(u8, expected_pkg_name, "quickpack") or
                (expected_tag_prefix != null and std.mem.eql(u8, expected_tag_prefix.?, "qpk"));
            if (is_qpk_pkg and isBootstrapArchiveName(base, expected_pkg_version)) {
                const qpk_rel = comptime std.fs.path.dirname(manifest.QPK_PATHS_FILE).?;
                const tree_root = repo_root_tree orelse return error.InvalidAsset;
                var unpacked = try unpackClosureOfCommit(a, io, tree_root, qpk_rel, expected_pkg_name, gitlinks, stage_dir, probe_dir, dst_path, base, .{}, tool_env, null);
                unpacked.close();
                // It holds only source, so no native program is allowed in it.
                release_fetch.scanArchiveTree(a, probe_dir, &.{}, base) catch |err| return switch (err) {
                    release_fetch.Error.OutOfMemory => error.OutOfMemory,
                    else => error.InvalidAsset,
                };
                const base_dup = try a.dupe(u8, base);
                errdefer a.free(base_dup);
                try assets.append(a, .{ .name = base_dup, .path = dst_path, .sha256 = a_sha, .kind = .auxiliary });
                continue;
            }
            _ = fetcher.extractVerifiedTarballToDir(a, io, dst_path, probe_dir, base, stage_dir, tool_env) catch |err| {
                if (err == fetcher.FetchError.OutOfMemory) return error.OutOfMemory;
                std.debug.print("qpk publish: auxiliary archive '{s}' rejected by archive validator ({s})\n", .{ base, @errorName(err) });
                return error.InvalidAsset;
            };
            var pdir = try openTypedDir(a, probe_dir, false);
            defer pdir.close();
            const is_qpk_named_tar = is_qpk_pkg and std.mem.startsWith(u8, base, "qpk-");
            const has_manifest = (fsopen.statOptional(a, pdir.fd, manifest.MANIFEST_FILE, .{ .source = .project, .max_bytes = 0 }, .file) catch |err| return mapFsErr(err)) != null;
            const has_qpk_bin_sub = is_qpk_named_tar and
                (fsopen.statOptional(a, pdir.fd, "bin/qpk", .{ .source = .project, .max_bytes = 0 }, .file) catch |err| return mapFsErr(err)) != null;
            const has_qpk_bin_root = is_qpk_named_tar and
                (fsopen.statOptional(a, pdir.fd, "qpk", .{ .source = .project, .max_bytes = 0 }, .file) catch |err| return mapFsErr(err)) != null;
            if (!has_manifest and (has_qpk_bin_sub or has_qpk_bin_root)) {
                release_fetch.scanArchiveTree(a, probe_dir, &.{ "qpk", "quickdevice", "bin/qpk", "bin/quickdevice" }, base) catch |err| return switch (err) {
                    release_fetch.Error.OutOfMemory => error.OutOfMemory,
                    else => error.InvalidAsset,
                };
                const base_dup = try a.dupe(u8, base);
                errdefer a.free(base_dup);
                try assets.append(a, .{
                    .name = base_dup,
                    .path = dst_path,
                    .sha256 = a_sha,
                    .kind = .auxiliary,
                });
                continue;
            }
            std.debug.print(
                "qpk publish: prebuilt archive '{s}' requires a build receipt ({s}.meta.json or --asset <tar.gz>=<meta.json>)\n",
                .{ base, base },
            );
            return error.InvalidAsset;
        }

        std.debug.print(
            "qpk publish: unsupported extra asset '{s}' without build receipt (expected a .tar.gz with .meta.json or an allowed auxiliary file)\n",
            .{base},
        );
        return error.InvalidAsset;
    }

    try checkNoOverlappingPrebuilts(assets.items);
}

/// Validates `--asset <tar.gz>[=<meta.json>]` entries during `qpk publish --check`
/// (receipt schema, filename vs metadata, tarball contents, manifest identity,
/// per-binary SHA-256, Mach-O/ELF checks, `qpk scan`, required `abi` by package kind,
/// macOS `min_os`, and pairwise non-overlap) (#1641).
pub fn validatePublishExtraAssets(
    a: Allocator,
    io: std.Io,
    expected_pkg_name: []const u8,
    expected_pkg_version: []const u8,
    expected_pkg_kind: ?manifest.DepKind,
    expected_tag_prefix: ?[]const u8,
    pkg_dir: ?[]const u8,
    repo_root_tree: ?[]const u8,
    gitlinks: []const []const u8,
    remote_repo_slug: ?[]const u8,
    stage_dir: []const u8,
    extra_assets: []const []const u8,
    tool_env: tools.EnvLookup,
) Error!void {
    if (extra_assets.len == 0) return;
    const dist_dir_path = try std.fmt.allocPrint(a, "{s}/check-assets-dist", .{stage_dir});
    defer a.free(dist_dir_path);
    defer fsopen.deleteRelTreeBestEffort(a, dist_dir_path);
    var dist_dir = try openTypedDir(a, dist_dir_path, true);
    defer dist_dir.close();

    var assets: std.ArrayListUnmanaged(AssetSpec) = .empty;
    defer {
        for (assets.items) |*as| as.deinit(a);
        assets.deinit(a);
    }
    // The publish puts the source archive first, so its name is taken here too.
    {
        const name = try manifest.sourceArchiveNameAlloc(a, expected_pkg_name, expected_pkg_version);
        errdefer a.free(name);
        const path = try a.dupe(u8, "");
        errdefer a.free(path);
        try assets.append(a, .{ .name = name, .path = path, .sha256 = @splat('0'), .kind = .source });
    }
    try stageAndValidateExtraAssets(
        a,
        io,
        expected_pkg_name,
        expected_pkg_version,
        expected_pkg_kind,
        expected_tag_prefix,
        pkg_dir,
        repo_root_tree,
        gitlinks,
        remote_repo_slug,
        dist_dir_path,
        dist_dir.fd,
        stage_dir,
        extra_assets,
        tool_env,
        &assets,
    );
}

/// Checks `--sign-key` together with the names of the `--asset` files, and returns the public key,
/// which qpk attaches as `release.pub`. `qpk publish --check` and `--apply` both call this, so that a
/// check never accepts flags that the publish refuses (#2084).
pub fn resolveSigningKey(
    a: Allocator,
    io: std.Io,
    key_path: []const u8,
    repo_slug_opt: ?[]const u8,
    extra_assets: []const []const u8,
    tool_env: tools.EnvLookup,
) Error!trust.SshPublicKeyInfo {
    trust.checkSigningKeyFile(a, key_path) catch |err| switch (err) {
        trust.Error.OutOfMemory => return error.OutOfMemory,
        trust.Error.InvalidSshKey => {
            std.debug.print("qpk publish: signing key '{s}' is not an OpenSSH key; generate one with `ssh-keygen -t ed25519`\n", .{key_path});
            return error.CommandFailed;
        },
        trust.Error.KeyFileReadableByOthers => {
            std.debug.print("qpk publish: other users can read the signing key '{s}'; run `chmod 600` on it first\n", .{key_path});
            return error.CommandFailed;
        },
        else => {
            std.debug.print("qpk publish: cannot read signing key '{s}' ({s})\n", .{ key_path, @errorName(err) });
            return error.CommandFailed;
        },
    };
    for (extra_assets) |raw| {
        if (!std.mem.eql(u8, std.fs.path.basename(splitAssetArg(raw).archive), "release.pub")) continue;
        std.debug.print("qpk publish: do not pass --asset release.pub manually when signing with an SSH key; qpk attaches release.pub automatically\n", .{});
        return error.InvalidAsset;
    }
    const info = trust.deriveSshPublicKeyFromSigningKeyAlloc(a, io, key_path, tool_env) catch |err| switch (err) {
        trust.Error.OutOfMemory => return error.OutOfMemory,
        trust.Error.SshKeygenNotFound => {
            std.debug.print("qpk publish: ssh-keygen (OpenSSH >= 8.2) is required to sign releases with an SSH key; install openssh-client or pass --no-sign\n", .{});
            return error.CommandFailed;
        },
        else => {
            std.debug.print("qpk publish: failed to derive SSH public key from '{s}' ({s})\n", .{ key_path, @errorName(err) });
            return error.CommandFailed;
        },
    };
    if (repo_slug_opt) |slug| {
        if (trust.isOfficialRepoSlug(slug) and !trust.isOfficialKey(&info)) {
            std.debug.print("qpk publish: warning: {s} is not a built-in key, so qpk will refuse this release of {s}\n", .{ info.fingerprint, slug });
        }
    }
    return info;
}

const DELETE_DRAFT_ADVICE = "qpk publish: a draft resumes only with the files it was made with; delete the draft release '{s}', then publish again (in CI: run all jobs again)\n";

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

    var deps_arena: std.heap.ArenaAllocator = .init(a);
    defer deps_arena.deinit();
    const dep_commits = try releasedCommitsAlloc(deps_arena.allocator(), io, &plan, opts.worktree_top, opts.remote, opts.tool_env);

    var assets: std.ArrayListUnmanaged(AssetSpec) = .empty;
    defer {
        for (assets.items) |*as| as.deinit(a);
        assets.deinit(a);
    }

    // Step 2: Emit the single `.source` `.tar.gz` archive: the caller-supplied `--source-archive`
    // or the archive from `buildAndVerifyAutoSourceArchive`, both verified before this call.
    {
        const src_archive_name = try manifest.sourceArchiveNameAlloc(a, plan.name, plan.version);
        errdefer a.free(src_archive_name);
        if (!manifest.isSafeReleaseAssetName(src_archive_name)) return error.InvalidAsset;
        const src_archive_path = try std.fmt.allocPrint(a, "{s}/{s}", .{ dist_dir_path, src_archive_name });
        errdefer a.free(src_archive_path);

        const auto_src = try autoSourceArchivePathAlloc(a, opts.stage_dir, plan.name);
        defer a.free(auto_src);
        var scp = tools.run(a, io, .copy_fs, .{
            .copy_mode = .plain,
            .copy_src = opts.source_archive_path orelse auto_src,
            .copy_dst = src_archive_path,
            .env_lookup = opts.tool_env,
        }) catch |err| return mapToolsErr(err);
        defer scp.deinit(a);
        if (!runOk(scp)) return error.InvalidAsset;

        const src_sha = try hashFileInDir(a, dist_dir.fd, src_archive_name);
        try assets.append(a, .{
            .name = src_archive_name,
            .path = src_archive_path,
            .sha256 = src_sha,
            .kind = .source,
        });
    }

    // Attach optional ready-built or auxiliary release assets (--asset <path>[=<meta.json>]).
    try stageAndValidateExtraAssets(
        a,
        io,
        plan.name,
        plan.version,
        plan.package_kind,
        plan.tag_prefix,
        plan.pkg_dir,
        plan.repo_root_tree,
        plan.gitlinks,
        remote_repo_slug,
        dist_dir_path,
        dist_dir.fd,
        opts.stage_dir,
        opts.extra_assets,
        opts.tool_env,
        &assets,
    );

    // Write release.json with explicit signed `source_layout` (+ `source_subdir` for closures) (#1807).
    const pub_layout = try sourceLayoutForPublish(plan.rel, opts.source_archive_path != null);
    var emit_plan = plan;
    emit_plan.source_layout = pub_layout.layout;
    emit_plan.source_subdir = pub_layout.subdir;
    emit_plan.dep_commits = dep_commits;
    const rel_json = try formatReleaseJsonAlloc(a, emit_plan, assets.items[0].name, assets.items);
    defer a.free(rel_json);
    try writeReleaseText(a, dist_dir.fd, "release.json", rel_json, ReleaseJsonCheck{ .plan = &emit_plan, .source_name = assets.items[0].name, .assets = assets.items });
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

    // Attach `release.pub` BEFORE computing SHA256SUMS, so that the signed list covers it (#1550).
    var ssh_pub_info_opt: ?trust.SshPublicKeyInfo = null;
    defer if (ssh_pub_info_opt) |*info| info.deinit(a);
    if (opts.sign_key) |key_path| {
        ssh_pub_info_opt = try resolveSigningKey(a, io, key_path, remote_repo_slug, opts.extra_assets, opts.tool_env);
        const pub_contents = try std.fmt.allocPrint(a, "{s}\n", .{ssh_pub_info_opt.?.canonical_line});
        defer a.free(pub_contents);
        fsopen.replaceFile(a, dist_dir.fd, "release.pub", pub_contents, .{
            .source = .project,
            .max_bytes = 0,
        }) catch |err| return mapFsErr(err);
        const pub_name = try a.dupe(u8, "release.pub");
        errdefer a.free(pub_name);
        const pub_path = try std.fmt.allocPrint(a, "{s}/release.pub", .{dist_dir_path});
        errdefer a.free(pub_path);
        try assets.append(a, .{
            .name = pub_name,
            .path = pub_path,
            .sha256 = fsopen.sha256BytesHex(pub_contents),
            .kind = .auxiliary,
        });
    }

    // Write SHA256SUMS
    const sums_txt = try formatSha256SumsAlloc(a, assets.items);
    defer a.free(sums_txt);
    try writeReleaseText(a, dist_dir.fd, "SHA256SUMS", sums_txt, SumsCheck{ .assets = assets.items });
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

    if (opts.sign_key) |key_path| {
        const sig_path = try std.fmt.allocPrint(a, "{s}/SHA256SUMS.sig", .{dist_dir_path});
        errdefer a.free(sig_path);
        trust.signAndSelfVerifySumsSsh(
            a,
            io,
            key_path,
            &ssh_pub_info_opt.?,
            sums_path_ref,
            sums_txt,
            sig_path,
            opts.tool_env,
        ) catch |err| switch (err) {
            trust.Error.OutOfMemory => return error.OutOfMemory,
            trust.Error.SshKeygenNotFound => {
                std.debug.print("qpk publish: ssh-keygen (OpenSSH >= 8.2) is required to sign releases; install openssh-client or pass --no-sign\n", .{});
                return error.CommandFailed;
            },
            else => return error.CommandFailed,
        };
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
    } else if (std.mem.indexOf(u8, view_res.stderr, "release not found") == null) {
        // Any other failure, such as a lost connection, does not say that there is no draft.
        std.debug.print("qpk publish: cannot tell whether release '{s}' exists: {s}\n", .{ plan.tag, std.mem.trim(u8, view_res.stderr, " \t\r\n") });
        return error.CommandFailed;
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
                            "qpk publish: existing draft '{s}' contains unexpected asset '{s}'\n" ++ DELETE_DRAFT_ADVICE,
                            .{ plan.tag, entry.name, plan.tag },
                        );
                        return error.ReleaseAssetMismatch;
                    };
                    const got_sha = try hashFileInDir(a, pre_dir.fd, entry.name);
                    if (!std.mem.eql(u8, &got_sha, &exp_sha)) {
                        std.debug.print(
                            "qpk publish: existing draft '{s}' asset '{s}' digest differs (draft={s}, local={s})\n" ++ DELETE_DRAFT_ADVICE,
                            .{ plan.tag, entry.name, got_sha, exp_sha, plan.tag },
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

test "error-path: ReleaseJsonCheck.verify, SumsCheck.verify, writeReleaseText" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    // Not `tmp.dir.handle`: on Linux, std opens that folder with O_PATH, and fsync refuses such a handle.
    var dir = try fsopen.openDir(a, tmp.dir.handle, ".", .{ .source = .typed, .max_bytes = 0 });
    defer dir.close();
    const plan: PackagePlan = .{
        .rel = "packages/demo",
        .name = "demo",
        .version = "0.1.0",
        .tag = "demo-v0.1.0",
        .commit = "0123456789abcdef0123456789abcdef01234567",
        .pkg_dir = "",
        .repo_root_tree = "",
        .gitlinks = &.{},
        .source_layout = .closure,
        .source_subdir = "packages/demo",
    };
    var families = [_][]u8{@constCast("apple10")};
    var binaries = [_]release_fetch.BinaryEntry{
        .{ .path = @constCast("lib/b.dylib"), .sha256 = @splat('b') },
        .{ .path = @constCast("lib/a.dylib"), .sha256 = @splat('a') },
    };
    const assets = [_]AssetSpec{
        .{ .name = @constCast("demo-0.1.0-source.tar.gz"), .path = &.{}, .sha256 = @splat('1'), .kind = .source },
        .{ .name = @constCast("demo-0.1.0-darwin-arm64.tar.gz"), .path = &.{}, .sha256 = @splat('2'), .kind = .prebuilt, .os = @constCast("macos"), .arch = @constCast("arm64"), .min_os = @constCast("26.0"), .gpu_families = &families, .abi = .{ .backend_abi = 8 }, .binaries = &binaries },
        .{ .name = @constCast("release.pub"), .path = &.{}, .sha256 = @splat('3'), .kind = .auxiliary },
    };
    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, p: PackagePlan, specs: []const AssetSpec, fd: fsopen.Fd) !void {
            const json = try formatReleaseJsonAlloc(alloc, p, specs[0].name, specs);
            defer alloc.free(json);
            const check: ReleaseJsonCheck = .{ .plan = &p, .source_name = specs[0].name, .assets = specs };
            try ReleaseJsonCheck.verify(check, alloc, json);
            try writeReleaseText(alloc, fd, "release.json", json, check);
            const sums = try formatSha256SumsAlloc(alloc, specs);
            defer alloc.free(sums);
            try SumsCheck.verify(.{ .assets = specs }, alloc, sums);
        }
    }.body, .{ plan, @as([]const AssetSpec, &assets), dir.fd });
    try std.testing.expect(runs >= 2);

    // A text that an install would refuse, or read in another way, is never written (#2362).
    var bad_plans: [3]PackagePlan = @splat(plan);
    bad_plans[0].version = "0.1.0+build";
    bad_plans[1].tag = "demo-\xFF";
    bad_plans[2].source_subdir = "../demo";
    for (&bad_plans) |*bad| {
        const json = try formatReleaseJsonAlloc(a, bad.*, assets[0].name, &assets);
        defer a.free(json);
        try std.testing.expectError(error.InvalidAsset, writeReleaseText(a, dir.fd, "bad.json", json, ReleaseJsonCheck{ .plan = bad, .source_name = assets[0].name, .assets = &assets }));
    }
    var bad_assets: [2][assets.len]AssetSpec = @splat(assets);
    bad_assets[0][1].os = @constCast("");
    bad_assets[1][1].name = @constCast("a+b.tar.gz");
    for (&bad_assets) |*bad| {
        const json = try formatReleaseJsonAlloc(a, plan, assets[0].name, bad);
        defer a.free(json);
        try std.testing.expectError(error.InvalidAsset, writeReleaseText(a, dir.fd, "bad.json", json, ReleaseJsonCheck{ .plan = &plan, .source_name = assets[0].name, .assets = bad }));
    }
    {
        const json = try formatReleaseJsonAlloc(a, plan, assets[0].name, &assets);
        defer a.free(json);
        var others: [2][assets.len]AssetSpec = @splat(assets);
        others[0][1].library_default = true;
        others[1][1].min_cpu = .x86_64_v3;
        for (&others) |*other| {
            try std.testing.expectError(error.NotReadBack, ReleaseJsonCheck.verify(.{ .plan = &plan, .source_name = assets[0].name, .assets = other }, a, json));
        }
    }
    var twice = assets;
    twice[2].name = twice[1].name;
    const sums = try formatSha256SumsAlloc(a, &twice);
    defer a.free(sums);
    try std.testing.expectError(error.InvalidAsset, writeReleaseText(a, dir.fd, "bad.json", sums, SumsCheck{ .assets = &twice }));
    try std.testing.expect(try fsopen.statAnyOptional(a, dir.fd, "bad.json", .{ .source = .project, .max_bytes = 0 }) == null);
}

test "error-path: formatReleaseJsonAlloc, formatSha256SumsAlloc, parseSha256SumsAlloc, parseRemoteReleaseJson, parseRemoteTagObjectSha, openTypedDir, hashFileInDir, resolveRemoteRepoSlugAlloc, verifyLocalSignedAnnotatedTagAlloc, deleteRemoteTag, verifyRemoteTagOnGithub, extractAndVerifySourceArchiveAgainstOdb, unpackClosureOfCommit, verifySuppliedSourceArchive, ensurePublishPreflight, checkAttributionFilesCommitted, buildDeterministicSourceArchive, appendGhRepoArgs, releasedCommitsAlloc, publishPackageRelease" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    try std.testing.expectEqualStrings("macos", parseAssetPlatform("qpk-0.7.0-darwin-arm64.tar.gz").os.?);
    try std.testing.expectEqualStrings("arm64", parseAssetPlatform("qpk-0.7.0-darwin-arm64.tar.gz").arch.?);
    try std.testing.expectEqualStrings("linux", parseAssetPlatform("qpk-0.7.0-linux-x86_64.tar.gz").os.?);
    try std.testing.expect(parseAssetPlatform("quickpack-0.7.0-source.tar.gz").os == null);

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
        .gitlinks = &.{},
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
            .os = @constCast("macos"),
            .arch = @constCast("arm64"),
        },
    };

    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, io_h: std.Io, p: PackagePlan, as_slice: []const AssetSpec, stage_root: []const u8) !void {
            const j = try formatReleaseJsonAlloc(alloc, p, "demo-0.1.0-source.tar.gz", as_slice);
            defer alloc.free(j);
            try std.testing.expect(std.mem.indexOf(u8, j, "\"dependencies\"") == null);

            var with_dep = p;
            with_dep.commit_deps = &.{.{ .name = "near", .version = "0.2.0", .tag = "near-v0.2.0", .folder = "packages/near", .place = ".quickpack/libs/near" }};
            with_dep.dep_commits = &.{"fedcba9876543210fedcba9876543210fedcba98"};
            const jd = try formatReleaseJsonAlloc(alloc, with_dep, "demo-0.1.0-source.tar.gz", as_slice);
            defer alloc.free(jd);
            const want =
                \\  "dependencies": [
                \\    { "package": "near", "version": "0.2.0", "tag": "near-v0.2.0", "commit": "fedcba9876543210fedcba9876543210fedcba98" }
                \\  ],
            ;
            try std.testing.expect(std.mem.indexOf(u8, jd, want) != null);
            var meta = try release_fetch.parseReleaseMetadataJsonAlloc(alloc, jd);
            meta.deinit(alloc);
            var deps_arena: std.heap.ArenaAllocator = .init(alloc);
            defer deps_arena.deinit();
            if (releasedCommitsAlloc(deps_arena.allocator(), io_h, &with_dep, ".", "origin", .{ .path_override = "/nonexistent" })) |_| {} else |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
            }
            const s = try formatSha256SumsAlloc(alloc, as_slice);
            defer alloc.free(s);
            var parsed = try parseSha256SumsAlloc(alloc, s);
            defer freeSums(alloc, &parsed);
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
            if (extractAndVerifySourceArchiveAgainstOdb(alloc, io_h, "/nonexistent/src.tar.gz", "source archive", "/nonexistent/unpack", stage_root, p.pkg_dir, p.repo_root_tree, &.{}, .{}, .{ .path_override = "/nonexistent" }, null)) |d| {
                var dir = d;
                dir.close();
            } else |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
            }
            if (unpackClosureOfCommit(alloc, io_h, p.repo_root_tree, p.rel, p.name, p.gitlinks, stage_root, "/nonexistent/unpack", "/nonexistent/src.tar.gz", "source archive", .{}, .{ .path_override = "/nonexistent" }, null)) |d| {
                var dir = d;
                dir.close();
            } else |err| {
                if (err == error.OutOfMemory) return err;
            }
            if (verifySuppliedSourceArchive(alloc, io_h, p.repo_root_tree, p.rel, p.name, p.version, p.tag, true, &.{}, stage_root, "/nonexistent/src.tar.gz", .{ .path_override = "/nonexistent" })) |_| {} else |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
            }
            if (buildDeterministicSourceArchive(alloc, io_h, ".", p.rel, p.commit, stage_root, "/nonexistent/out.tar.gz", .{ .path_override = "/nonexistent" })) |_| {} else |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
            }
            if (ensurePublishPreflight(alloc, io_h, ".", p.commit, "origin", true, .{ .path_override = "/nonexistent" })) |_| {} else |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
            }
            if (checkAttributionFilesCommitted(alloc, io_h, ".", .{ .path_override = "/nonexistent" })) |_| {} else |err| {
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

test "verifySuppliedSourceArchive accepts valid closure and rejects manifest mismatch" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "odb/packages/demo");
    try tmp.dir.createDirPath(io, "stage-ok");
    try tmp.dir.createDirPath(io, "stage-bad");
    try tmp.dir.writeFile(io, .{ .sub_path = "odb/LICENSE", .data = "Apache-2.0\n" });
    try tmp.dir.writeFile(io, .{
        .sub_path = "odb/packages/demo/quickpack.yaml",
        .data = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\n",
    });

    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);
    const odb_abs = try std.fmt.allocPrint(a, "{s}/odb", .{tmp_abs});
    defer a.free(odb_abs);
    const arc_abs = try std.fmt.allocPrint(a, "{s}/demo-0.1.0-source.tar.gz", .{tmp_abs});
    defer a.free(arc_abs);
    const stage_ok = try std.fmt.allocPrint(a, "{s}/stage-ok", .{tmp_abs});
    defer a.free(stage_ok);
    const stage_bad = try std.fmt.allocPrint(a, "{s}/stage-bad", .{tmp_abs});
    defer a.free(stage_bad);

    var mk_arc = try tools.run(a, io, .tar_create, .{
        .cwd = .{ .path = odb_abs },
        .tool_args = &.{ "-czf", arc_abs, "LICENSE", "packages/demo/quickpack.yaml" },
        .env_lookup = .{ .path_override = "/usr/bin:/bin" },
    });
    defer mk_arc.deinit(a);
    try std.testing.expect(runOk(mk_arc));

    // Matching name/version/tag succeeds.
    try verifySuppliedSourceArchive(
        a,
        io,
        odb_abs,
        "packages/demo",
        "demo",
        "0.1.0",
        "demo-v0.1.0",
        true,
        &.{},
        stage_ok,
        arc_abs,
        .{ .path_override = "/usr/bin:/bin" },
    );

    // Manifest version/tag mismatch fails closed with error.InvalidAsset.
    try std.testing.expectError(
        error.InvalidAsset,
        verifySuppliedSourceArchive(
            a,
            io,
            odb_abs,
            "packages/demo",
            "demo",
            "0.2.0",
            "demo-v0.2.0",
            true,
            &.{},
            stage_bad,
            arc_abs,
            .{ .path_override = "/usr/bin:/bin" },
        ),
    );

    // Unknown section in packages/quickpack/qpk-paths.tsv fails closed with error.InvalidAsset.
    try tmp.dir.createDirPath(io, "odb/packages/quickpack");
    try tmp.dir.writeFile(io, .{
        .sub_path = "odb/packages/quickpack/qpk-paths.tsv",
        .data = "qpk_packages\tpackages/demo\nbogus_section\tLICENSE\n",
    });
    var odb_d = try openTypedDir(a, odb_abs, false);
    defer odb_d.close();
    var ok_d = try openTypedDir(a, stage_ok, false);
    defer ok_d.close();
    try std.testing.expectError(
        error.InvalidAsset,
        verifyQpkPathsClosurePresentInArchive(a, odb_d.fd, ok_d.fd, "packages/demo", &.{}, "--source-archive"),
    );
    // Every section of this repository's own table is known.
    try tmp.dir.writeFile(io, .{ .sub_path = "odb/packages/quickpack/qpk-paths.tsv", .data = @embedFile("qpk_paths_tsv") });
    try verifyQpkPathsClosurePresentInArchive(a, odb_d.fd, ok_d.fd, "packages/demo", &.{}, "--source-archive");

    // Directory inheriting setgid (common under Linux setgid TMPDIR) is allowed in post-extract comparison.
    try tmp.dir.createDirPath(io, "sgid-arc/packages/demo");
    try tmp.dir.writeFile(io, .{ .sub_path = "sgid-arc/LICENSE", .data = "Apache-2.0\n" });
    try tmp.dir.writeFile(io, .{
        .sub_path = "sgid-arc/packages/demo/quickpack.yaml",
        .data = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\n",
    });
    const sgid_abs = try std.fmt.allocPrint(a, "{s}/sgid-arc", .{tmp_abs});
    defer a.free(sgid_abs);
    var sgid_d = try openTypedDir(a, sgid_abs, false);
    defer sgid_d.close();
    const pkg_sub = try fsopen.openDir(a, sgid_d.fd, "packages", .{ .source = .walk, .max_bytes = 0 });
    defer _ = std.c.close(pkg_sub.fd);
    fsopen.tryChmodFd(pkg_sub.fd, 0o2755);
    try compareArchiveTreeToCommitOdb(a, sgid_d.fd, odb_d.fd, "", null, "--source-archive");
}

test "verifySuppliedSourceArchive (#1753): enforces entry/byte limits, sticky/setuid/setgid, and .git refusals" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "odb/packages/demo");
    try tmp.dir.writeFile(io, .{ .sub_path = "odb/LICENSE", .data = "Apache-2.0\n" });
    try tmp.dir.writeFile(io, .{
        .sub_path = "odb/packages/demo/quickpack.yaml",
        .data = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\n",
    });

    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);
    const odb_abs = try std.fmt.allocPrint(a, "{s}/odb", .{tmp_abs});
    defer a.free(odb_abs);
    const arc_abs = try std.fmt.allocPrint(a, "{s}/demo-0.1.0-source.tar.gz", .{tmp_abs});
    defer a.free(arc_abs);

    var mk_arc = try tools.run(a, io, .tar_create, .{
        .cwd = .{ .path = odb_abs },
        .tool_args = &.{ "-czf", arc_abs, "LICENSE", "packages/demo/quickpack.yaml" },
        .env_lookup = .{ .path_override = "/usr/bin:/bin" },
    });
    defer mk_arc.deinit(a);
    try std.testing.expect(runOk(mk_arc));

    // 1. Entry-count limit exceeded -> error.InvalidAsset with .limits_exceeded from extractor.
    try tmp.dir.createDirPath(io, "stage-entries");
    const stage_entries = try std.fmt.allocPrint(a, "{s}/stage-entries", .{tmp_abs});
    defer a.free(stage_entries);
    var entries_reject: fetcher.ArchiveRejectKind = .none;
    try std.testing.expectError(
        error.InvalidAsset,
        verifySuppliedSourceArchiveWithLimits(
            a,
            io,
            odb_abs,
            "packages/demo",
            "demo",
            "0.1.0",
            "demo-v0.1.0",
            true,
            &.{},
            stage_entries,
            arc_abs,
            .{ .max_entries = 1 },
            .{ .path_override = "/usr/bin:/bin" },
            &entries_reject,
        ),
    );
    try std.testing.expectEqual(fetcher.ArchiveRejectKind.limits_exceeded, entries_reject);

    // 2. Uncompressed byte-size limit exceeded -> error.InvalidAsset with .limits_exceeded from extractor.
    try tmp.dir.createDirPath(io, "stage-bytes");
    const stage_bytes = try std.fmt.allocPrint(a, "{s}/stage-bytes", .{tmp_abs});
    defer a.free(stage_bytes);
    var bytes_reject: fetcher.ArchiveRejectKind = .none;
    try std.testing.expectError(
        error.InvalidAsset,
        verifySuppliedSourceArchiveWithLimits(
            a,
            io,
            odb_abs,
            "packages/demo",
            "demo",
            "0.1.0",
            "demo-v0.1.0",
            true,
            &.{},
            stage_bytes,
            arc_abs,
            .{ .max_uncompressed_bytes = 5 },
            .{ .path_override = "/usr/bin:/bin" },
            &bytes_reject,
        ),
    );
    try std.testing.expectEqual(fetcher.ArchiveRejectKind.limits_exceeded, bytes_reject);

    // 3. Setuid (0o4644), setgid (0o2644), and sticky (0o1644) mode bits on tar members
    //    (matching odb/LICENSE 0644 non-exec mode so compareArchiveTreeToCommitOdb would not
    //    refuse on exec-bit mismatch) -> error.InvalidAsset with .forbidden_mode_bits from extractor.
    inline for (.{
        .{ "setuid", @as(u32, 0o4644) },
        .{ "setgid", @as(u32, 0o2644) },
        .{ "sticky", @as(u32, 0o1644) },
    }) |tc| {
        const tree_rel = "mode-" ++ tc[0];
        try tmp.dir.createDirPath(io, tree_rel ++ "/packages/demo");
        try tmp.dir.writeFile(io, .{ .sub_path = tree_rel ++ "/LICENSE", .data = "Apache-2.0\n" });
        try tmp.dir.writeFile(io, .{
            .sub_path = tree_rel ++ "/packages/demo/quickpack.yaml",
            .data = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\n",
        });
        const tree_abs = try std.fmt.allocPrint(a, "{s}/{s}", .{ tmp_abs, tree_rel });
        defer a.free(tree_abs);
        var td = try openTypedDir(a, tree_abs, false);
        defer td.close();
        var lf = try fsopen.openFile(a, td.fd, "LICENSE", .{ .source = .project, .max_bytes = 1024 });
        fsopen.tryChmodFd(lf.fd, tc[1]);
        lf.close();

        const mode_arc = try std.fmt.allocPrint(a, "{s}/demo-0.1.0-{s}.tar.gz", .{ tmp_abs, tc[0] });
        defer a.free(mode_arc);
        var mk_mode = try tools.run(a, io, .tar_create, .{
            .cwd = .{ .path = tree_abs },
            .tool_args = &.{ "-czf", mode_arc, "LICENSE", "packages/demo/quickpack.yaml" },
            .env_lookup = .{ .path_override = "/usr/bin:/bin" },
        });
        defer mk_mode.deinit(a);
        try std.testing.expect(runOk(mk_mode));

        const stage_rel = "stage-" ++ tc[0];
        try tmp.dir.createDirPath(io, stage_rel);
        const stage_abs = try std.fmt.allocPrint(a, "{s}/{s}", .{ tmp_abs, stage_rel });
        defer a.free(stage_abs);
        var mode_reject: fetcher.ArchiveRejectKind = .none;
        try std.testing.expectError(
            error.InvalidAsset,
            verifySuppliedSourceArchiveWithLimits(
                a,
                io,
                odb_abs,
                "packages/demo",
                "demo",
                "0.1.0",
                "demo-v0.1.0",
                true,
                &.{},
                stage_abs,
                mode_arc,
                .{},
                .{ .path_override = "/usr/bin:/bin" },
                &mode_reject,
            ),
        );
        try std.testing.expectEqual(fetcher.ArchiveRejectKind.forbidden_mode_bits, mode_reject);
    }

    // 4. Embedded `.git` metadata member inside source archive (present in odb tree as well so
    //    only the extractor can reject it) -> error.InvalidAsset with .git_metadata from extractor.
    try tmp.dir.createDirPath(io, "git-arc/packages/demo");
    try tmp.dir.createDirPath(io, "git-arc/.git");
    try tmp.dir.writeFile(io, .{ .sub_path = "git-arc/LICENSE", .data = "Apache-2.0\n" });
    try tmp.dir.writeFile(io, .{
        .sub_path = "git-arc/packages/demo/quickpack.yaml",
        .data = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\n",
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "git-arc/.git/config", .data = "[core]\n" });
    const git_tree_abs = try std.fmt.allocPrint(a, "{s}/git-arc", .{tmp_abs});
    defer a.free(git_tree_abs);
    const git_arc = try std.fmt.allocPrint(a, "{s}/demo-0.1.0-git.tar.gz", .{tmp_abs});
    defer a.free(git_arc);
    var mk_git = try tools.run(a, io, .tar_create, .{
        .cwd = .{ .path = git_tree_abs },
        .tool_args = &.{ "-czf", git_arc, "LICENSE", "packages/demo/quickpack.yaml", ".git/config" },
        .env_lookup = .{ .path_override = "/usr/bin:/bin" },
    });
    defer mk_git.deinit(a);
    try std.testing.expect(runOk(mk_git));
    try tmp.dir.createDirPath(io, "stage-git");
    const stage_git = try std.fmt.allocPrint(a, "{s}/stage-git", .{tmp_abs});
    defer a.free(stage_git);
    var git_reject: fetcher.ArchiveRejectKind = .none;
    try std.testing.expectError(
        error.InvalidAsset,
        verifySuppliedSourceArchiveWithLimits(
            a,
            io,
            git_tree_abs,
            "packages/demo",
            "demo",
            "0.1.0",
            "demo-v0.1.0",
            true,
            &.{},
            stage_git,
            git_arc,
            .{},
            .{ .path_override = "/usr/bin:/bin" },
            &git_reject,
        ),
    );
    try std.testing.expectEqual(fetcher.ArchiveRejectKind.git_metadata, git_reject);
}

test "error-path: parseManifestIdentity" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "packages/ok");
    try tmp.dir.createDirPath(io, "packages/bad-utf8");
    try tmp.dir.createDirPath(io, "packages/bad-yaml");
    try tmp.dir.createDirPath(io, "packages/bad-ver");
    try tmp.dir.createDirPath(io, "packages/no-name");
    try tmp.dir.writeFile(io, .{
        .sub_path = "packages/ok/quickpack.yaml",
        .data = "package:\n  name: demo\n  version: 0.2.0\n  tag_prefix: dm\n  license: Apache-2.0\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "packages/bad-utf8/quickpack.yaml",
        .data = &[_]u8{ 0xff, 0xfe, '\n' },
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "packages/bad-yaml/quickpack.yaml",
        .data = "package: [unterminated\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "packages/bad-ver/quickpack.yaml",
        .data = "package:\n  name: badver\n  version: not-a-semver\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "packages/no-name/quickpack.yaml",
        .data = "package:\n  version: 0.1.0\n",
    });

    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);
    var root = try openTypedDir(a, tmp_abs, false);
    defer root.close();

    // Missing manifest -> null.
    try std.testing.expectEqual(@as(?ManifestIdentity, null), try parseManifestIdentity(a, root.fd, ".", true));
    // Missing explicit package.name -> null.
    try std.testing.expectEqual(@as(?ManifestIdentity, null), try parseManifestIdentity(a, root.fd, "packages/no-name", true));

    // Non-UTF-8, malformed YAML, bad SemVer, and path traversal fail closed.
    try std.testing.expectError(error.InvalidManifest, parseManifestIdentity(a, root.fd, "packages/bad-utf8", true));
    try std.testing.expectError(error.InvalidManifest, parseManifestIdentity(a, root.fd, "packages/bad-yaml", true));
    try std.testing.expectError(error.InvalidVersion, parseManifestIdentity(a, root.fd, "packages/bad-ver", true));
    try std.testing.expectError(error.IoFailed, parseManifestIdentity(a, root.fd, "../escape", true));

    // Happy path + OOM injection sweep.
    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, fd: fsopen.Fd) !void {
            var ident = (try parseManifestIdentity(alloc, fd, "packages/ok", true)).?;
            defer ident.deinit(alloc);
            try std.testing.expectEqualStrings("packages/ok", ident.rel);
            try std.testing.expectEqualStrings("demo", ident.name);
            try std.testing.expectEqualStrings("dm-v0.2.0", ident.tag.?);
            try std.testing.expect(ident.publishable);
        }
    }.body, .{root.fd});
    try std.testing.expect(runs >= 4);
}

test "error-path: parsePrebuiltMetaJsonAlloc, validatePrebuiltAssetFilename, checkNoOverlappingPrebuilts, validatePublishExtraAssets" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const dummy_sha: [64]u8 = "1111111111111111111111111111111111111111111111111111111111111111".*;
    const good_meta =
        \\{
        \\  "schema": 1,
        \\  "kind": "prebuilt",
        \\  "os": "macos",
        \\  "arch": "arm64",
        \\  "min_os": "15.0",
        \\  "backend": "metal",
        \\  "min_metal": "3.2",
        \\  "abi": {"backend_abi": 8},
        \\  "binaries": [{"path": "zig-out/lib/libquickmetal.dylib", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}],
        \\  "toolchain": {"zig": "0.17.1"}
        \\}
    ;

    // Receipt `name` and `sha256` mismatch refused.
    const bad_name_meta =
        \\{"name": "other.tar.gz", "os": "linux", "arch": "x86_64", "binaries": [{"path": "zig-out/bin/qsrv", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}]}
    ;
    try std.testing.expectError(error.InvalidAsset, parsePrebuiltMetaJsonAlloc(a, bad_name_meta, "qsrv-0.1.0-linux-x86_64.tar.gz", &dummy_sha));
    const bad_sha_meta =
        \\{"sha256": "0000000000000000000000000000000000000000000000000000000000000000", "os": "linux", "arch": "x86_64", "binaries": [{"path": "zig-out/bin/qsrv", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}]}
    ;
    try std.testing.expectError(error.InvalidAsset, parsePrebuiltMetaJsonAlloc(a, bad_sha_meta, "qsrv-0.1.0-linux-x86_64.tar.gz", &dummy_sha));

    // Missing min_os on macOS refused (reviewer sign-off rule).
    const no_minos_mac =
        \\{"os": "macos", "arch": "arm64", "binaries": [{"path": "zig-out/bin/qsrv", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}]}
    ;
    try std.testing.expectError(error.InvalidAsset, parsePrebuiltMetaJsonAlloc(a, no_minos_mac, "qsrv-0.1.0-darwin-arm64.tar.gz", &dummy_sha));

    // min_os on Linux refused (item 5).
    const minos_linux =
        \\{"os": "linux", "arch": "x86_64", "min_os": "6.0", "binaries": [{"path": "zig-out/bin/qsrv", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}]}
    ;
    try std.testing.expectError(error.InvalidAsset, parsePrebuiltMetaJsonAlloc(a, minos_linux, "qsrv-0.1.0-linux-x86_64.tar.gz", &dummy_sha));

    // Unknown key refused.
    const bad_key =
        \\{"os": "linux", "arch": "x86_64", "unknown": 1, "binaries": [{"path": "zig-out/bin/qsrv", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}]}
    ;
    try std.testing.expectError(error.InvalidAsset, parsePrebuiltMetaJsonAlloc(a, bad_key, "qsrv-0.1.0-linux-x86_64.tar.gz", &dummy_sha));

    // `"library": "default"` names a library without a backend. release.json keeps it, and `min_cpu`.
    const lib_meta =
        \\{"os": "linux", "arch": "x86_64", "min_cpu": "x86_64_v3", "library": "default", "binaries": [{"path": "zig-out/lib/libdemo.so", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}]}
    ;
    {
        var pm = try parsePrebuiltMetaJsonAlloc(a, lib_meta, "demo-0.1.0-linux-x86_64.tar.gz", &dummy_sha);
        defer pm.deinit(a);
        try std.testing.expect(pm.library_default and pm.backend == null);
        const plan: PackagePlan = .{
            .rel = "packages/demo",
            .name = "demo",
            .version = "0.1.0",
            .tag = "demo-v0.1.0",
            .commit = "0123456789abcdef0123456789abcdef01234567",
            .pkg_dir = "/tmp",
            .repo_root_tree = "/tmp",
            .gitlinks = &.{},
        };
        const lib_assets = [_]AssetSpec{
            .{ .name = @constCast("demo-0.1.0-source.tar.gz"), .path = @constCast("s"), .sha256 = dummy_sha, .kind = .source },
            .{ .name = @constCast("demo-0.1.0-linux-x86_64.tar.gz"), .path = @constCast("p"), .sha256 = dummy_sha, .kind = .prebuilt, .os = pm.os, .arch = pm.arch, .min_cpu = pm.min_cpu, .library_default = true, .binaries = pm.binaries },
        };
        const rj = try formatReleaseJsonAlloc(a, plan, "demo-0.1.0-source.tar.gz", &lib_assets);
        defer a.free(rj);
        var meta = try release_fetch.parseReleaseMetadataJsonAlloc(a, rj);
        defer meta.deinit(a);
        try std.testing.expectEqual(@as(usize, 2), meta.assets.items.len);
        for (meta.assets.items) |*asset| {
            try std.testing.expectEqual(asset.is_prebuilt, asset.library_default);
            try std.testing.expectEqual(@as(?release_fetch.X86Level, if (asset.is_prebuilt) .x86_64_v3 else null), asset.min_cpu);
            try std.testing.expect(!asset.has_unknown_constraint);
        }
    }
    for ([_][]const u8{ "\"cpu\"", "1", "\"default\", \"backend\": \"cuda\"" }) |value| {
        const bad = try std.fmt.allocPrint(a, "{{\"os\": \"linux\", \"arch\": \"x86_64\", \"library\": {s}, \"binaries\": [{{\"path\": \"zig-out/lib/libdemo.so\", \"sha256\": \"{s}\"}}]}}", .{ value, dummy_sha });
        defer a.free(bad);
        try std.testing.expectError(error.InvalidAsset, parsePrebuiltMetaJsonAlloc(a, bad, "demo-0.1.0-linux-x86_64.tar.gz", &dummy_sha));
    }

    for (
        [_][]const u8{ "x86_64", "x86_64", "x86_64", "arm64" },
        [_][]const u8{ "\"x86_64\"", "\"haswell\"", "3", "\"x86_64_v3\"" },
    ) |arch, value| {
        const bad = try std.fmt.allocPrint(a, "{{\"os\": \"linux\", \"arch\": \"{s}\", \"min_cpu\": {s}, \"binaries\": [{{\"path\": \"zig-out/bin/demo\", \"sha256\": \"{s}\"}}]}}", .{ arch, value, dummy_sha });
        defer a.free(bad);
        try std.testing.expectError(error.InvalidAsset, parsePrebuiltMetaJsonAlloc(a, bad, "demo.tar.gz", &dummy_sha));
    }

    // Filename vs metadata validation: exact match on os/arch/backend/gpu_families.
    const empty_fams: []const []const u8 = &.{};
    const apple10_fams = [_][]const u8{"apple10"};
    const apple9_fams = [_][]const u8{"apple9"};
    const multi_fams = [_][]const u8{ "apple9", "apple10" };
    try validatePrebuiltAssetFilename(a, "qsrv-0.1.0-darwin-arm64.tar.gz", "quickserve", "0.1.0", "qsrv", "macos", "arm64", null, empty_fams);
    try validatePrebuiltAssetFilename(a, "quickmetal-0.1.0-darwin-arm64-metal.tar.gz", "quickmetal", "0.1.0", null, "macos", "arm64", "metal", empty_fams);
    try validatePrebuiltAssetFilename(a, "qwen4-0.1.0-darwin-arm64-metal-apple10.tar.gz", "qwen4", "0.1.0", null, "macos", "arm64", "metal", &apple10_fams);
    try validatePrebuiltAssetFilename(a, "qwen4-0.1.0-darwin-arm64-metal-apple9-apple10.tar.gz", "qwen4", "0.1.0", null, "macos", "arm64", "metal", &multi_fams);
    try std.testing.expectError(error.InvalidAsset, validatePrebuiltAssetFilename(a, "qsrv-0.1.0-linux-arm64.tar.gz", "quickserve", "0.1.0", "qsrv", "macos", "arm64", null, empty_fams));
    try std.testing.expectError(error.InvalidAsset, validatePrebuiltAssetFilename(a, "qsrv-0.2.0-darwin-arm64.tar.gz", "quickserve", "0.1.0", "qsrv", "macos", "arm64", null, empty_fams));
    try std.testing.expectError(error.InvalidAsset, validatePrebuiltAssetFilename(a, "qsrv-0.1.0-darwin-arm64-sneaky.tar.gz", "quickserve", "0.1.0", "qsrv", "macos", "arm64", null, empty_fams));
    try std.testing.expectError(error.InvalidAsset, validatePrebuiltAssetFilename(a, "quickmetal-0.1.0-darwin-arm64-cuda.tar.gz", "quickmetal", "0.1.0", null, "macos", "arm64", "metal", empty_fams));
    // gpu_families mismatch and unrequested extra suffix after backend must fail closed.
    try std.testing.expectError(error.InvalidAsset, validatePrebuiltAssetFilename(a, "qwen4-0.1.0-darwin-arm64-metal-apple10.tar.gz", "qwen4", "0.1.0", null, "macos", "arm64", "metal", &apple9_fams));
    try std.testing.expectError(error.InvalidAsset, validatePrebuiltAssetFilename(a, "qwen4-0.1.0-darwin-arm64-metal-sneaky.tar.gz", "qwen4", "0.1.0", null, "macos", "arm64", "metal", empty_fams));
    try std.testing.expectError(error.InvalidAsset, validatePrebuiltAssetFilename(a, "qwen4-0.1.0-darwin-arm64-metal.tar.gz", "qwen4", "0.1.0", null, "macos", "arm64", "metal", &apple10_fams));

    // Toolchain is accepted in .meta.json and stripped from emitted release.json.
    {
        var pm = try parsePrebuiltMetaJsonAlloc(a, good_meta, "quickmetal-0.1.0-darwin-arm64-metal.tar.gz", &dummy_sha);
        defer pm.deinit(a);
        const plan: PackagePlan = .{
            .rel = "packages/quickmetal",
            .name = "quickmetal",
            .version = "0.1.0",
            .tag = "quickmetal-v0.1.0",
            .commit = "0123456789abcdef0123456789abcdef01234567",
            .pkg_dir = "/tmp",
            .repo_root_tree = "/tmp",
            .gitlinks = &.{},
        };
        const em_assets = [_]AssetSpec{
            .{ .name = @constCast("quickmetal-0.1.0-source.tar.gz"), .path = @constCast("s"), .sha256 = dummy_sha, .kind = .source },
            .{
                .name = @constCast("quickmetal-0.1.0-darwin-arm64-metal.tar.gz"),
                .path = @constCast("p"),
                .sha256 = dummy_sha,
                .kind = .prebuilt,
                .os = pm.os,
                .arch = pm.arch,
                .min_os = pm.min_os,
                .backend = pm.backend,
                .min_metal = pm.min_metal,
                .abi = pm.abi,
                .binaries = pm.binaries,
            },
        };
        const rj = try formatReleaseJsonAlloc(a, plan, "quickmetal-0.1.0-source.tar.gz", &em_assets);
        defer a.free(rj);
        try std.testing.expect(std.mem.indexOf(u8, rj, "\"toolchain\"") == null);
    }

    // Wildcard overlap detection: omitted gpu_families AND omitted backend both act as wildcards.
    var fam1 = [_][]u8{@constCast("apple10")};
    const overlapping = [_]AssetSpec{
        .{ .name = @constCast("a.tar.gz"), .path = @constCast("a"), .sha256 = dummy_sha, .kind = .prebuilt, .os = @constCast("macos"), .arch = @constCast("arm64"), .backend = @constCast("metal") },
        .{ .name = @constCast("b.tar.gz"), .path = @constCast("b"), .sha256 = dummy_sha, .kind = .prebuilt, .os = @constCast("macos"), .arch = @constCast("arm64"), .backend = @constCast("metal"), .gpu_families = &fam1 },
    };
    try std.testing.expectError(error.InvalidAsset, checkNoOverlappingPrebuilts(&overlapping));

    const overlapping_backend_wildcard = [_]AssetSpec{
        .{ .name = @constCast("a.tar.gz"), .path = @constCast("a"), .sha256 = dummy_sha, .kind = .prebuilt, .os = @constCast("macos"), .arch = @constCast("arm64") },
        .{ .name = @constCast("b.tar.gz"), .path = @constCast("b"), .sha256 = dummy_sha, .kind = .prebuilt, .os = @constCast("macos"), .arch = @constCast("arm64"), .backend = @constCast("metal") },
    };
    try std.testing.expectError(error.InvalidAsset, checkNoOverlappingPrebuilts(&overlapping_backend_wildcard));

    var fam2 = [_][]u8{@constCast("apple9")};
    const disjoint = [_]AssetSpec{
        .{ .name = @constCast("a.tar.gz"), .path = @constCast("a"), .sha256 = dummy_sha, .kind = .prebuilt, .os = @constCast("macos"), .arch = @constCast("arm64"), .backend = @constCast("metal"), .gpu_families = &fam2 },
        .{ .name = @constCast("b.tar.gz"), .path = @constCast("b"), .sha256 = dummy_sha, .kind = .prebuilt, .os = @constCast("macos"), .arch = @constCast("arm64"), .backend = @constCast("metal"), .gpu_families = &fam1 },
    };
    try checkNoOverlappingPrebuilts(&disjoint);

    // Unallowlisted non-.tar.gz extra assets (e.g. .tgz or raw binary) without receipt fail closed.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "sneaky.tgz", .data = "not-allowed" });
    try tmp.dir.createDirPath(io, "stage");
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);
    const stage_abs = try std.fmt.allocPrint(a, "{s}/stage", .{tmp_abs});
    defer a.free(stage_abs);
    const tgz_abs = try std.fmt.allocPrint(a, "{s}/sneaky.tgz", .{tmp_abs});
    defer a.free(tgz_abs);
    const bad_extras = [_][]const u8{tgz_abs};
    try std.testing.expectError(
        error.InvalidAsset,
        validatePublishExtraAssets(a, io, "demo", "0.1.0", null, null, null, null, &.{}, null, stage_abs, &bad_extras, .{ .path_override = "/usr/bin:/bin" }),
    );

    // Empty extra_assets passes validatePublishExtraAssets cleanly.
    try validatePublishExtraAssets(a, io, "demo", "0.1.0", null, null, null, null, &.{}, null, "/tmp", &.{}, .{});

    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, io_arg: std.Io, sha: *const [64]u8, dj: []const AssetSpec, ef: []const []const u8) !void {
            var pm = try parsePrebuiltMetaJsonAlloc(alloc, good_meta, "quickmetal-0.1.0-darwin-arm64-metal.tar.gz", sha);
            pm.deinit(alloc);
            try validatePrebuiltAssetFilename(alloc, "quickmetal-0.1.0-darwin-arm64-metal.tar.gz", "quickmetal", "0.1.0", null, "macos", "arm64", "metal", ef);
            try checkNoOverlappingPrebuilts(dj);
            try validatePublishExtraAssets(alloc, io_arg, "demo", "0.1.0", null, null, null, null, &.{}, null, "/tmp", &.{}, .{});
        }
    }.body, .{ io, &dummy_sha, &disjoint, empty_fams });
    try std.testing.expect(runs >= 2);
}

test "extractAndVerifySourceArchiveAgainstOdb (#1808): accepts injected root notices, rejects dropped and altered files" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "odb/packages/demo");
    try tmp.dir.createDirPath(io, "stage");
    try tmp.dir.writeFile(io, .{ .sub_path = "odb/LICENSE", .data = "Apache-2.0\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "odb/packages/demo/quickpack.yaml", .data = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "odb/packages/demo/needed.txt", .data = "keep-me\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "odb/packages/demo/subst.txt", .data = "commit=$Format:%H$\n" });

    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);
    const repo_abs = try std.fmt.allocPrint(a, "{s}/odb", .{tmp_abs});
    defer a.free(repo_abs);
    const pkg_abs = try std.fmt.allocPrint(a, "{s}/odb/packages/demo", .{tmp_abs});
    defer a.free(pkg_abs);
    const stage_abs = try std.fmt.allocPrint(a, "{s}/stage", .{tmp_abs});
    defer a.free(stage_abs);

    var odb_d = try openTypedDir(a, repo_abs, false);
    defer odb_d.close();
    var required = try RequiredArchiveFiles.forAutoPackage(a, odb_d.fd, "packages/demo", &.{}, "source archive");
    defer required.deinit(a);

    // 1. Valid auto-built subdir archive (package files at root + injected repo-root LICENSE).
    try tmp.dir.createDirPath(io, "good");
    try tmp.dir.writeFile(io, .{ .sub_path = "good/LICENSE", .data = "Apache-2.0\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "good/quickpack.yaml", .data = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "good/needed.txt", .data = "keep-me\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "good/subst.txt", .data = "commit=$Format:%H$\n" });
    const good_dir = try std.fmt.allocPrint(a, "{s}/good", .{tmp_abs});
    defer a.free(good_dir);
    const good_tar = try std.fmt.allocPrint(a, "{s}/demo-0.1.0-source.tar.gz", .{tmp_abs});
    defer a.free(good_tar);
    var mk_good = try tools.run(a, io, .tar_create, .{ .cwd = .{ .path = good_dir }, .tool_args = &.{ "-czf", good_tar, "." } });
    defer mk_good.deinit(a);
    try std.testing.expect(runOk(mk_good));

    const u_good = try std.fmt.allocPrint(a, "{s}/u-good", .{stage_abs});
    defer a.free(u_good);
    defer fsopen.deleteRelTreeBestEffort(a, u_good);
    var d_good = try extractAndVerifySourceArchiveAgainstOdb(a, io, good_tar, "source archive", u_good, stage_abs, pkg_abs, repo_abs, &required, .{}, .{}, null);
    d_good.close();

    // 2. Archive missing committed file (simulating `.gitattributes` `export-ignore`) fails closed.
    try tmp.dir.createDirPath(io, "missing");
    try tmp.dir.writeFile(io, .{ .sub_path = "missing/LICENSE", .data = "Apache-2.0\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "missing/quickpack.yaml", .data = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "missing/subst.txt", .data = "commit=$Format:%H$\n" });
    const miss_dir = try std.fmt.allocPrint(a, "{s}/missing", .{tmp_abs});
    defer a.free(miss_dir);
    const miss_tar = try std.fmt.allocPrint(a, "{s}/demo-miss-source.tar.gz", .{tmp_abs});
    defer a.free(miss_tar);
    var mk_miss = try tools.run(a, io, .tar_create, .{ .cwd = .{ .path = miss_dir }, .tool_args = &.{ "-czf", miss_tar, "." } });
    defer mk_miss.deinit(a);
    try std.testing.expect(runOk(mk_miss));
    const u_miss = try std.fmt.allocPrint(a, "{s}/u-miss", .{stage_abs});
    defer a.free(u_miss);
    defer fsopen.deleteRelTreeBestEffort(a, u_miss);
    try std.testing.expectError(
        error.InvalidAsset,
        extractAndVerifySourceArchiveAgainstOdb(a, io, miss_tar, "source archive", u_miss, stage_abs, pkg_abs, repo_abs, &required, .{}, .{}, null),
    );

    // 3. Archive with rewritten bytes (simulating `.gitattributes` `export-subst`) fails closed.
    try tmp.dir.createDirPath(io, "rewritten");
    try tmp.dir.writeFile(io, .{ .sub_path = "rewritten/LICENSE", .data = "Apache-2.0\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "rewritten/quickpack.yaml", .data = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "rewritten/needed.txt", .data = "keep-me\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "rewritten/subst.txt", .data = "commit=deadbeef\n" });
    const rew_dir = try std.fmt.allocPrint(a, "{s}/rewritten", .{tmp_abs});
    defer a.free(rew_dir);
    const rew_tar = try std.fmt.allocPrint(a, "{s}/demo-rew-source.tar.gz", .{tmp_abs});
    defer a.free(rew_tar);
    var mk_rew = try tools.run(a, io, .tar_create, .{ .cwd = .{ .path = rew_dir }, .tool_args = &.{ "-czf", rew_tar, "." } });
    defer mk_rew.deinit(a);
    try std.testing.expect(runOk(mk_rew));
    const u_rew = try std.fmt.allocPrint(a, "{s}/u-rew", .{stage_abs});
    defer a.free(u_rew);
    defer fsopen.deleteRelTreeBestEffort(a, u_rew);
    try std.testing.expectError(
        error.InvalidAsset,
        extractAndVerifySourceArchiveAgainstOdb(a, io, rew_tar, "source archive", u_rew, stage_abs, pkg_abs, repo_abs, &required, .{}, .{}, null),
    );
}

test "error-path: sourceLayoutForPublish, buildAndVerifyAutoSourceArchive" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // 1. sourceLayoutForPublish (#1807): auto-built and root supplied -> package_root; subdir supplied -> closure.
    const sl_auto = try sourceLayoutForPublish("packages/demo", false);
    try std.testing.expectEqual(release_fetch.SourceLayout.package_root, sl_auto.layout);
    try std.testing.expectEqual(@as(?[]const u8, null), sl_auto.subdir);

    const sl_root_sup = try sourceLayoutForPublish(".", true);
    try std.testing.expectEqual(release_fetch.SourceLayout.package_root, sl_root_sup.layout);
    try std.testing.expectEqual(@as(?[]const u8, null), sl_root_sup.subdir);

    const sl_sub_sup = try sourceLayoutForPublish("./packages/demo/", true);
    try std.testing.expectEqual(release_fetch.SourceLayout.closure, sl_sub_sup.layout);
    try std.testing.expectEqualStrings("packages/demo", sl_sub_sup.subdir.?);

    try std.testing.expectError(error.InvalidAsset, sourceLayoutForPublish("../bad", true));

    // 2. formatReleaseJsonAlloc emits source_layout (and source_subdir only for closure).
    const dummy_assets = [_]AssetSpec{.{
        .name = @constCast("demo-0.1.0-source.tar.gz"),
        .path = @constCast("/tmp/demo-0.1.0-source.tar.gz"),
        .sha256 = @splat('a'),
        .kind = .source,
    }};
    {
        const j_pr = try formatReleaseJsonAlloc(a, .{
            .rel = "packages/demo",
            .name = "demo",
            .version = "0.1.0",
            .tag = "demo-v0.1.0",
            .commit = "0123456789abcdef0123456789abcdef01234567",
            .pkg_dir = "/tmp",
            .repo_root_tree = "/tmp",
            .gitlinks = &.{},
            .source_layout = .package_root,
        }, "demo-0.1.0-source.tar.gz", &dummy_assets);
        defer a.free(j_pr);
        try std.testing.expect(std.mem.indexOf(u8, j_pr, "\"source_layout\": \"package_root\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, j_pr, "\"source_subdir\"") == null);
    }
    {
        const j_cl = try formatReleaseJsonAlloc(a, .{
            .rel = "packages/demo",
            .name = "demo",
            .version = "0.1.0",
            .tag = "demo-v0.1.0",
            .commit = "0123456789abcdef0123456789abcdef01234567",
            .pkg_dir = "/tmp",
            .repo_root_tree = "/tmp",
            .gitlinks = &.{},
            .source_layout = .closure,
            .source_subdir = "packages/demo",
        }, "demo-0.1.0-source.tar.gz", &dummy_assets);
        defer a.free(j_cl);
        try std.testing.expect(std.mem.indexOf(u8, j_cl, "\"source_layout\": \"closure\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, j_cl, "\"source_subdir\": \"packages/demo\"") != null);
    }

    // 3. #1844 findings #1, #2, #4, #5.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cwd_path = try std.process.currentPathAlloc(io, a);
    defer a.free(cwd_path);
    const tmp_abs = try std.fmt.allocPrint(a, "{s}/.zig-cache/tmp/{s}", .{ cwd_path, &tmp.sub_path });
    defer a.free(tmp_abs);

    try tmp.dir.createDirPath(io, "odb/packages/demo");
    try tmp.dir.createDirPath(io, "stage");
    try tmp.dir.writeFile(io, .{ .sub_path = "odb/LICENSE", .data = "Apache-2.0\n" });
    try tmp.dir.writeFile(io, .{
        .sub_path = "odb/packages/demo/quickpack.yaml",
        .data = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\n",
    });
    const odb_abs = try std.fmt.allocPrint(a, "{s}/odb", .{tmp_abs});
    defer a.free(odb_abs);
    const stage_abs = try std.fmt.allocPrint(a, "{s}/stage", .{tmp_abs});
    defer a.free(stage_abs);

    // 3a. Finding #1: an auto-built archive requires the injected root LICENSE;
    //     an auto archive missing LICENSE (simulating .gitattributes export-ignore) fails closed.
    try tmp.dir.createDirPath(io, "auto-nolic");
    try tmp.dir.writeFile(io, .{
        .sub_path = "auto-nolic/quickpack.yaml",
        .data = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\n",
    });
    const auto_nolic_abs = try std.fmt.allocPrint(a, "{s}/auto-nolic", .{tmp_abs});
    defer a.free(auto_nolic_abs);
    var odb_d = try openTypedDir(a, odb_abs, false);
    defer odb_d.close();
    var exp_auto = try RequiredArchiveFiles.forAutoPackage(a, odb_d.fd, "packages/demo", &.{}, "source archive");
    defer exp_auto.deinit(a);
    try std.testing.expect(exp_auto.paths.contains("LICENSE"));
    var nolic_d = try openTypedDir(a, auto_nolic_abs, false);
    defer nolic_d.close();
    try std.testing.expectError(error.InvalidAsset, exp_auto.verifyPresent(a, nolic_d.fd, "source archive"));

    // 3b. Finding #5: extra empty directory in supplied archive refused.
    try tmp.dir.createDirPath(io, "sup-empty/packages/demo/ghost-empty-dir");
    try tmp.dir.writeFile(io, .{ .sub_path = "sup-empty/LICENSE", .data = "Apache-2.0\n" });
    try tmp.dir.writeFile(io, .{
        .sub_path = "sup-empty/packages/demo/quickpack.yaml",
        .data = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\n",
    });
    const sup_empty_abs = try std.fmt.allocPrint(a, "{s}/sup-empty", .{tmp_abs});
    defer a.free(sup_empty_abs);
    const sup_empty_tar = try std.fmt.allocPrint(a, "{s}/demo-empty-source.tar.gz", .{tmp_abs});
    defer a.free(sup_empty_tar);
    var mk_empty = try tools.run(a, io, .tar_create, .{ .cwd = .{ .path = sup_empty_abs }, .tool_args = &.{ "-czf", sup_empty_tar, "." } });
    defer mk_empty.deinit(a);
    try std.testing.expect(runOk(mk_empty));
    try std.testing.expectError(
        error.InvalidAsset,
        verifySuppliedSourceArchive(a, io, odb_abs, "packages/demo", "demo", "0.1.0", "demo-v0.1.0", true, &.{}, stage_abs, sup_empty_tar, .{}),
    );

    // 3c. Finding #2: gitlink inside pkg_rel refused; unrelated gitlink outside pkg_rel allowed.
    try tmp.dir.createDirPath(io, "sup-good/packages/demo");
    try tmp.dir.writeFile(io, .{ .sub_path = "sup-good/LICENSE", .data = "Apache-2.0\n" });
    try tmp.dir.writeFile(io, .{
        .sub_path = "sup-good/packages/demo/quickpack.yaml",
        .data = "package:\n  name: demo\n  version: 0.1.0\n  license: Apache-2.0\n",
    });
    const sup_good_abs = try std.fmt.allocPrint(a, "{s}/sup-good", .{tmp_abs});
    defer a.free(sup_good_abs);
    const sup_good_tar = try std.fmt.allocPrint(a, "{s}/demo-good-source.tar.gz", .{tmp_abs});
    defer a.free(sup_good_tar);
    var mk_good = try tools.run(a, io, .tar_create, .{ .cwd = .{ .path = sup_good_abs }, .tool_args = &.{ "-czf", sup_good_tar, "." } });
    defer mk_good.deinit(a);
    try std.testing.expect(runOk(mk_good));
    const pkg_gitlinks = [_][]const u8{"packages/demo/vendor/sub"};
    try std.testing.expectError(
        error.InvalidAsset,
        verifySuppliedSourceArchive(a, io, odb_abs, "packages/demo", "demo", "0.1.0", "demo-v0.1.0", true, &pkg_gitlinks, stage_abs, sup_good_tar, .{}),
    );
    const other_gitlinks = [_][]const u8{"packages/unrelated/sub"};
    try verifySuppliedSourceArchive(a, io, odb_abs, "packages/demo", "demo", "0.1.0", "demo-v0.1.0", true, &other_gitlinks, stage_abs, sup_good_tar, .{});

    // 3d. Finding #4: committed symlink inside pkg_rel refused on supplied archive.
    try tmp.dir.symLink(io, "quickpack.yaml", "odb/packages/demo/link.txt", .{});
    try std.testing.expectError(
        error.InvalidAsset,
        verifySuppliedSourceArchive(a, io, odb_abs, "packages/demo", "demo", "0.1.0", "demo-v0.1.0", true, &.{}, stage_abs, sup_good_tar, .{}),
    );
    try tmp.dir.deleteFile(io, "odb/packages/demo/link.txt");

    // 4. qsgate.run error-path coverage for new public functions.
    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, io_h: std.Io, odb_p: []const u8, st_p: []const u8, tar_p: []const u8) !void {
            _ = try sourceLayoutForPublish("packages/demo", true);
            if (verifySuppliedSourceArchive(alloc, io_h, odb_p, "packages/demo", "demo", "0.1.0", "demo-v0.1.0", true, &.{}, st_p, tar_p, .{ .path_override = "/nonexistent" })) |_| {} else |err| {
                if (err == error.OutOfMemory) return err;
            }
            const neighbours: publish_gate.Neighbours = .{ .repo = null, .pkg_rel = "packages/demo", .name = "demo", .deps = &.{} };
            if (buildAndVerifyAutoSourceArchive(alloc, io_h, odb_p, odb_p, "packages/demo", "demo", &neighbours, "0123456789abcdef0123456789abcdef01234567", &.{}, st_p, .{ .path_override = "/nonexistent" })) |_| {} else |err| {
                if (err == error.OutOfMemory) return err;
            }
        }
    }.body, .{ io, odb_abs, stage_abs, sup_good_tar });
    try std.testing.expect(runs >= 2);
}

test "error-path: resolveSigningKey" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const env: tools.EnvLookup = .{ .path_override = "/usr/bin:/bin" };
    const official = "quicksilver-ai/quicksilver";
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    const key = try std.fmt.allocPrint(a, "{s}/key", .{root});
    defer a.free(key);
    const other = try std.fmt.allocPrint(a, "{s}/other", .{root});
    defer a.free(other);

    var gen = try tools.run(a, io, .ssh_keygen_sign, .{
        .tool_args = &.{ "-t", "ed25519", "-N", "", "-f", key },
        .env_lookup = env,
    });
    defer gen.deinit(a);
    try std.testing.expect(gen.status == .exited and gen.status.exited == 0);

    // One format for every repository.
    for ([_]?[]const u8{ "demo/x", null, official }) |slug| {
        var info = try resolveSigningKey(a, io, key, slug, &.{"dist/provenance.json"}, env);
        info.deinit(a);
        try std.testing.expectError(error.InvalidAsset, resolveSigningKey(a, io, key, slug, &.{"dist/release.pub"}, env));
    }

    // An OpenSSL key, no key at all, and a file that is not there.
    for ([_][]const u8{ "-----BEGIN PRIVATE KEY-----\nMIIB\n-----END PRIVATE KEY-----\n", "not-a-key\n" }) |text| {
        try tmp.dir.writeFile(io, .{ .sub_path = "other", .data = text });
        try std.testing.expectError(error.CommandFailed, resolveSigningKey(a, io, other, official, &.{}, env));
    }
    try tmp.dir.deleteFile(io, "other");
    try std.testing.expectError(error.CommandFailed, resolveSigningKey(a, io, other, official, &.{}, env));

    // A private key that other users can read, although its .pub is beside it.
    {
        var dir = try openTypedDir(a, root, false);
        defer dir.close();
        var file = try fsopen.openFile(a, dir.fd, "key", .{ .source = .project, .max_bytes = 64 * 1024 });
        defer file.close();
        try fsopen.chmodFd(file.fd, 0o640);
        try std.testing.expectError(error.CommandFailed, resolveSigningKey(a, io, key, official, &.{}, env));
        try fsopen.chmodFd(file.fd, 0o600);
    }

    // Without ssh-keygen, so that no run starts a process.
    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, io_arg: std.Io, path: []const u8) !void {
            if (resolveSigningKey(alloc, io_arg, path, official, &.{}, .{ .path_override = "/nonexistent" })) |_| {
                return error.TestUnexpectedResult;
            } else |err| if (err != error.CommandFailed) return err;
        }
    }.body, .{ io, key });
    try std.testing.expect(runs >= 1);
}

test {
    _ = release_sums;
}
