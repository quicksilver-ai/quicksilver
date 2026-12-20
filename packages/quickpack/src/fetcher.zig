//! Package fetcher, streaming SHA-256 verifier, monorepo sparse-checkout / archive subdir
//! extractor, SemVer git tag resolver, paranoid security scan gate, `.quickpack/` installer,
//! and plugin auto-wirer.
//!
//! Supports:
//! - Hugging Face repos (`hf://org/repo[//subdir]@rev` via HF tree API + `/resolve/<rev>/<file>`, honors `HF_TOKEN`)
//! - GitHub repos, tags & monorepo subpaths (`github:owner/repo[//subdir][@ref|^range]`)
//! - Custom Git servers (`git+https://...`, `git:https://...`, `git+ssh://...` with `//subdir` & SemVer ranges)
//! - Direct URL assets & archives (`https://...` and `https://.../pkg.tar.gz//subdir` with SHA-256 verification)
//! - Local paths (`path:../foo[//subdir]` validated, scanned, and copied cleanly into `.quickpack/`)

const std = @import("std");
const builtin = @import("builtin");
const fsopen = @import("fsopen");
const manifest = @import("manifest.zig");
const scanner = @import("scanner.zig");
const semver = @import("semver.zig");
const adapter = @import("adapter.zig");
const license = @import("license.zig");
const approval = @import("approval.zig");
const runtime_mod = @import("runtime.zig");
const patcher = @import("patcher.zig");
const store = @import("store.zig");
const dep_manifest = @import("dep_manifest.zig");
const tools = @import("tools.zig");

const Allocator = std.mem.Allocator;

const c_sys = struct {
    extern "c" fn realpath(path: [*:0]const u8, resolved_path: ?[*]u8) ?[*:0]u8;
    extern "c" fn free(ptr: ?*anyopaque) void;
    extern "c" fn getpid() c_int;
    extern "c" fn rmdir(path: [*:0]const u8) c_int;
    extern "c" fn rename(oldpath: [*:0]const u8, newpath: [*:0]const u8) c_int;
    extern "c" fn unlinkat(dirfd: c_int, pathname: [*:0]const u8, flags: c_int) c_int;
    extern "c" fn fchmod(fd: c_int, mode: std.c.mode_t) c_int;
    extern "c" fn fchmodat(dirfd: c_int, pathname: [*:0]const u8, mode: std.c.mode_t, flags: c_int) c_int;
};

const AT_REMOVEDIR: c_int = if (builtin.os.tag == .linux) std.os.linux.AT.REMOVEDIR else std.c.AT.REMOVEDIR;

var staging_counter: std.atomic.Value(u64) = .init(0);

pub const FetchError = error{
    MissingSourceField,
    InvalidSubdir,
    SubdirNotFound,
    PathEscape,
    GitMetadataPath,
    SecurityScanFailed,
    BuildApprovalRequired,
    InvalidVersion,
    VersionResolutionFailed,
    RefMoved,
    RevNotCommit,
    DependencyVersionConflict,
    InvalidTransitiveManifest,
    InvalidAdapter,
    LicenseCheckFailed,
    PatchFailed,
    CommandFailed,
    ToolNotFound,
    Exited,
    Signaled,
    OutputTooLarge,
    TimedOut,
    InsecureUrl,
    InvalidSecret,
    ReservedEnvKey,
    HashMismatch,
    UnpinnedDependency,
    UnpinnedLockEntry,
    LegacyDigest,
    UnsupportedDigestAlgorithm,
    InvalidLockfile,
    UnsupportedArchive,
    UnsupportedEndpoint,
    ArchiveTooLarge,
    IoFailed,
    OutOfMemory,
};

/// Per-run in-memory cache of `git ls-remote -- <url> HEAD refs/heads/* refs/tags/*`
/// stdout, keyed by normalized git URL. Owned by the run (`GraphResolver` or caller)
/// and freed on `deinit`.
pub const GitListingCache = struct {
    entries: std.StringHashMapUnmanaged([]u8) = .empty,

    pub fn deinit(self: *GitListingCache, allocator: Allocator) void {
        var it = self.entries.iterator();
        while (it.next()) |kv| {
            allocator.free(kv.key_ptr.*);
            allocator.free(kv.value_ptr.*);
        }
        self.entries.deinit(allocator);
    }

    pub fn normalizeUrlKey(git_url: []const u8) []const u8 {
        return std.mem.trimEnd(u8, git_url, "/");
    }

    pub fn count(self: *const GitListingCache) usize {
        return self.entries.count();
    }

    pub fn get(self: *const GitListingCache, git_url: []const u8) ?[]const u8 {
        return self.entries.get(normalizeUrlKey(git_url));
    }

    pub fn getOrFetch(
        self: *GitListingCache,
        allocator: Allocator,
        io: std.Io,
        git_url: []const u8,
        tool_env: tools.EnvLookup,
    ) FetchError![]const u8 {
        const key = normalizeUrlKey(git_url);
        if (self.entries.get(key)) |cached| return cached;
        const out_dup = try fetchListing(allocator, io, git_url, tool_env);
        errdefer allocator.free(out_dup);
        const key_dup = try allocator.dupe(u8, key);
        errdefer allocator.free(key_dup);
        try self.entries.put(allocator, key_dup, out_dup);
        return out_dup;
    }

    pub fn fetchListing(
        allocator: Allocator,
        io: std.Io,
        git_url: []const u8,
        tool_env: tools.EnvLookup,
    ) FetchError![]u8 {
        var ls_res = try tools.run(allocator, io, .git_untrusted_meta, .{
            .git_args = &.{ "ls-remote", "--", git_url, "HEAD", "refs/heads/*", "refs/tags/*" },
            .ceiling_dir = ".",
            .env_lookup = tool_env,
        });
        defer ls_res.deinit(allocator);
        return try allocator.dupe(u8, ls_res.stdout);
    }
};

/// Required full commit SHA (40 or 64 hex, stored lowercased) against which every
/// untrusted git checkout is verified in `verifyCheckout`. Built only via `manifest.isFullCommitSha`.
pub const Expected = struct {
    buf: [64]u8,
    len: u8,

    pub fn parse(raw: []const u8) FetchError!Expected {
        if (!manifest.isFullCommitSha(raw)) return FetchError.VersionResolutionFailed;
        var out: Expected = .{ .buf = undefined, .len = @intCast(raw.len) };
        for (raw, 0..) |c, i| {
            out.buf[i] = std.ascii.toLower(c);
        }
        return out;
    }

    pub fn slice(self: *const Expected) []const u8 {
        return self.buf[0..self.len];
    }

    pub fn matches(self: *const Expected, got_raw: []const u8) bool {
        if (!manifest.isFullCommitSha(got_raw)) return false;
        if (got_raw.len != self.len) return false;
        return std.ascii.eqlIgnoreCase(self.slice(), got_raw);
    }
};

pub const ResolvedGitRef = struct {
    ref: []u8,
    expected: Expected,

    pub fn deinit(self: *ResolvedGitRef, allocator: Allocator) void {
        allocator.free(self.ref);
    }
};

fn isShortHexSha(s: []const u8) bool {
    if (s.len < 4 or s.len >= 64 or s.len == 40) return false;
    for (s) |c| {
        if (!std.ascii.isHex(c)) return false;
    }
    return true;
}

/// Resolves a symbolic `rev:` or `"HEAD"` against `git ls-remote` output in git's rule order:
/// exact `<name>`, then `refs/<name>`, then `refs/tags/<name>`, then `refs/heads/<name>`.
/// Only `HEAD`, `refs/heads/*`, and `refs/tags/*` are eligible; tags take their peeled (`^{}`)
/// commit SHA. Short SHAs and refs outside `refs/heads/*` and `refs/tags/*` are refused loudly.
pub fn resolveGitRefFromListing(
    allocator: Allocator,
    ls_remote_stdout: []const u8,
    requested_ref: []const u8,
    dep_name: []const u8,
    git_url: []const u8,
) FetchError!ResolvedGitRef {
    var refs: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer refs.deinit(allocator);

    var line_it = std.mem.splitScalar(u8, ls_remote_stdout, '\n');
    while (line_it.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0) continue;
        const tab = std.mem.indexOfAny(u8, line, "\t ") orelse continue;
        const sha = std.mem.trim(u8, line[0..tab], " \t");
        const ref = std.mem.trim(u8, line[tab + 1 ..], " \t");
        if (!manifest.isFullCommitSha(sha)) continue;

        if (std.mem.eql(u8, ref, "HEAD")) {
            try refs.put(allocator, "HEAD", sha);
        } else if (std.mem.startsWith(u8, ref, "refs/heads/")) {
            if (ref.len > "refs/heads/".len and !std.mem.endsWith(u8, ref, "^{}")) {
                try refs.put(allocator, ref, sha);
            }
        } else if (std.mem.startsWith(u8, ref, "refs/tags/")) {
            if (std.mem.endsWith(u8, ref, "^{}")) {
                const base = ref[0 .. ref.len - 3];
                if (base.len > "refs/tags/".len) {
                    try refs.put(allocator, base, sha);
                }
            } else if (ref.len > "refs/tags/".len) {
                const gop = try refs.getOrPut(allocator, ref);
                if (!gop.found_existing) {
                    gop.value_ptr.* = sha;
                }
            }
        }
    }

    if (refs.get(requested_ref)) |sha| {
        const expected = try Expected.parse(sha);
        return .{ .ref = try allocator.dupe(u8, requested_ref), .expected = expected };
    }

    const prefixes = [_][]const u8{ "refs/", "refs/tags/", "refs/heads/" };
    for (prefixes) |prefix| {
        const cand = try std.fmt.allocPrint(allocator, "{s}{s}", .{ prefix, requested_ref });
        errdefer allocator.free(cand);
        if (refs.get(cand)) |sha| {
            const expected = try Expected.parse(sha);
            return .{ .ref = cand, .expected = expected };
        }
        allocator.free(cand);
    }

    if (std.mem.startsWith(u8, requested_ref, "refs/") and
        !std.mem.startsWith(u8, requested_ref, "refs/heads/") and
        !std.mem.startsWith(u8, requested_ref, "refs/tags/"))
    {
        std.debug.print(
            "qpk: refusing git rev '{s}' for '{s}': refs outside refs/heads/* and refs/tags/* are not supported; pin a full commit SHA or use a branch/tag\n",
            .{ requested_ref, dep_name },
        );
    } else if (isShortHexSha(requested_ref)) {
        std.debug.print(
            "qpk: refusing short commit SHA rev '{s}' for '{s}'; pin a full 40- or 64-character commit SHA or use a branch/tag\n",
            .{ requested_ref, dep_name },
        );
    } else {
        std.debug.print(
            "qpk: git rev '{s}' for '{s}' not found in HEAD, refs/heads/*, or refs/tags/* of '{s}'\n",
            .{ requested_ref, dep_name, git_url },
        );
    }
    return FetchError.VersionResolutionFailed;
}

pub const baseIdentityDigest = manifest.baseIdentityDigest;
pub const baseIdentitySha256 = manifest.baseIdentitySha256;

pub const InstallOptions = struct {
    /// Existing lockfile entry for this dependency (honored on `qpk install` when still valid).
    store_name: ?[]const u8 = null,
    pinned_lock: ?*const manifest.LockEntry = null,
    /// When true (`qpk update`), ignores `pinned_lock` and re-resolves the highest satisfying SemVer tag.
    allow_update: bool = false,
    /// When true (`qpk lock`, `qpk update`, `qpk add`), branches/tags/SemVer ranges may be resolved
    /// once into immutable commit SHAs + `sha256-tree-v2` digests in `quickpack.lock`.
    /// Direct fetches and `qpk install` default to `false` (require immutable pins or a valid lock).
    allow_resolution: bool = false,
    /// Base URL for Hugging Face API/file fetches (overrideable only by unit tests for loopback fixtures).
    hf_api_base: []const u8 = "https://huggingface.co",
    /// Override `.quickpack` store root directory (defaults to `manifest.STORE_DIR`).
    store_root: []const u8 = manifest.STORE_DIR,
    /// Preferences for fresh resolutions only. Compatible pins still win.
    peer_ranges: []const semver.Range = &.{},
    /// Mandatory constraints on Git tag resolution.
    extra_version_ranges: []const []const u8 = &.{},
    /// Whether to execute resolved `build:` commands during install (`false` = fetch/scan/adapt only).
    run_builds: bool = false,
    request: ?*approval.Request = null,
    enforce_approval: bool = false,
    defer_wiring: bool = false,
    remove_root: ?[]const u8 = null,
    device: ?[]const u8 = null,
    expected_fingerprint: ?[64]u8 = null,
    expected_epoch: ?u64 = null,
    /// False only for locked replay of a lock written before unordered manifest
    /// lists were sorted, so derived request and identity digests stay valid.
    sort_lists: bool = true,
    recipe_digest: [32]u8 = @splat(0),
    /// Optional license compliance policy (`licenses:` / `license_policy:` from `quickpack.yaml`).
    license_policy: ?*const license.LicensePolicy = null,
    /// Optional extra environment variables from active external device recipes (`--recipe`).
    recipe_env: ?*const std.StringArrayHashMapUnmanaged([]u8) = null,
    /// Parent-environment lookup forwarded to `tools.zig` (tests inject maps).
    tool_env: tools.EnvLookup = .{},
    /// Typed home/path settings resolved once at CLI startup via `qsenv` (for build permits).
    home_env: runtime_mod.HomeEnv = .{},
    build_path: []const u8 = "",
    /// Optional per-run in-memory `git ls-remote` listing cache shared across deps in one run.
    git_listings: ?*GitListingCache = null,
};

fn parentDirOf(path: []const u8) []const u8 {
    if (std.mem.lastIndexOfScalar(u8, path, '/')) |slash| {
        return if (slash == 0) "/" else path[0..slash];
    }
    return ".";
}

fn downloadVerified(a: Allocator, io: std.Io, url: []const u8, path: []const u8, expected: []const u8, tool_env: tools.EnvLookup) FetchError!void {
    try tools.runVoid(a, io, .url_download, .{
        .url = url,
        .out_path = path,
        .env_lookup = tool_env,
    });
    const digest = try sha256File(a, path);
    if (!std.ascii.eqlIgnoreCase(expected, &digest)) {
        std.debug.print("qpk: SHA-256 mismatch for download: expected {s}, got {s}\n", .{ expected, digest });
        return FetchError.HashMismatch;
    }
}

/// Computes streaming SHA-256 of a single file using constant 64 KiB memory (safe for 50 GB weights!).
pub fn sha256File(allocator: Allocator, path: []const u8) FetchError![64]u8 {
    const path_z = try allocator.dupeSentinel(u8, path, 0);
    defer allocator.free(path_z);

    const fd = std.posix.openatZ(std.posix.AT.FDCWD, path_z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0) catch return FetchError.IoFailed;
    defer _ = std.c.close(fd);
    return std.fmt.bytesToHex(fsopen.sha256Fd(fd) catch return FetchError.IoFailed, .lower);
}

const TreeEntryKind = enum { reg, symlink, dir };

const TreeEntry = struct {
    rel: []u8,
    kind: TreeEntryKind,
    mode: u32,
};

fn hashMapErr(err: store.OpenError) FetchError {
    return switch (err) {
        error.NotInstalled => FetchError.IoFailed,
        error.PathEscape => FetchError.PathEscape,
        error.IoFailed => FetchError.IoFailed,
    };
}

fn readlinkAllocZ(allocator: Allocator, path_z: [*:0]const u8) FetchError![]u8 {
    var buf: [4096]u8 = undefined;
    const n = std.c.readlink(path_z, &buf, buf.len);
    if (n < 0) return FetchError.IoFailed;
    const len: usize = @intCast(n);
    if (len >= buf.len) return FetchError.PathEscape;
    return try allocator.dupe(u8, buf[0..len]);
}

pub var test_fail_readdir: bool = false;

const AdmitChild = struct {
    name: []u8,
    kind: fsopen.Kind,
};

fn unlinkatWithWritableParent(dir_fd: fsopen.Fd, name_z: [*:0]const u8, flags: c_int) FetchError!void {
    if (c_sys.unlinkat(dir_fd, name_z, flags) == 0) return;
    const err = std.posix.errno(@as(c_int, -1));
    if (err == .ACCES or err == .PERM) {
        const st = fsopen.fstatFd(dir_fd) catch return FetchError.IoFailed;
        const orig_mode: std.c.mode_t = @intCast(st.mode & 0o7777);
        if (c_sys.fchmod(dir_fd, orig_mode | 0o700) != 0) return FetchError.IoFailed;
        defer _ = c_sys.fchmod(dir_fd, orig_mode);
        if (c_sys.unlinkat(dir_fd, name_z, flags) == 0) return;
    }
    return FetchError.IoFailed;
}

fn removeEntryAt(
    allocator: Allocator,
    dir_fd: fsopen.Fd,
    name: []const u8,
    kind: fsopen.Kind,
    depth: usize,
) FetchError!void {
    if (depth > 64) return FetchError.PathEscape;
    const name_z = try allocator.dupeSentinel(u8, name, 0);
    defer allocator.free(name_z);
    if (kind != .directory) {
        return unlinkatWithWritableParent(dir_fd, name_z.ptr, 0);
    }

    var sub = fsopen.openDirBeneath(allocator, dir_fd, name) catch |err| switch (err) {
        fsopen.Error.AccessDenied => blk_chmod: {
            // Confirm entry is still a non-symlink directory before relaxing mode to remove it.
            const st = fsopen.statNoFollow(allocator, dir_fd, name) catch |e| return hashMapFsErr(e);
            if (st.kind != .directory) return FetchError.PathEscape;
            if (c_sys.fchmodat(dir_fd, name_z.ptr, 0o700, 0) != 0) return FetchError.IoFailed;
            break :blk_chmod fsopen.openDirBeneath(allocator, dir_fd, name) catch |e| return hashMapFsErr(e);
        },
        else => return hashMapFsErr(err),
    };
    {
        defer sub.close();
        _ = c_sys.fchmod(sub.fd, 0o700);
        var children: std.ArrayListUnmanaged(AdmitChild) = .empty;
        defer {
            for (children.items) |c| allocator.free(c.name);
            children.deinit(allocator);
        }
        {
            var it = fsopen.iterate(allocator, sub.fd) catch |err| return hashMapFsErr(err);
            defer it.deinit();
            while (try nextDirEntry(&it)) |ent| {
                const dup = try allocator.dupe(u8, ent.name);
                errdefer allocator.free(dup);
                try children.append(allocator, .{ .name = dup, .kind = ent.kind });
            }
        }
        for (children.items) |child| {
            try removeEntryAt(allocator, sub.fd, child.name, child.kind, depth + 1);
        }
    }
    try unlinkatWithWritableParent(dir_fd, name_z.ptr, AT_REMOVEDIR);
}

fn admitTreeFdRec(
    allocator: Allocator,
    dir_fd: fsopen.Fd,
    rel_prefix: []const u8,
    depth: usize,
) FetchError!void {
    if (depth > 64) return FetchError.PathEscape;
    var children: std.ArrayListUnmanaged(AdmitChild) = .empty;
    defer {
        for (children.items) |c| allocator.free(c.name);
        children.deinit(allocator);
    }
    {
        var it = fsopen.iterate(allocator, dir_fd) catch |err| return hashMapFsErr(err);
        defer it.deinit();
        while (try nextDirEntry(&it)) |ent| {
            const dup = try allocator.dupe(u8, ent.name);
            errdefer allocator.free(dup);
            try children.append(allocator, .{ .name = dup, .kind = ent.kind });
        }
    }
    for (children.items) |child| {
        const child_rel = if (rel_prefix.len == 0)
            try allocator.dupe(u8, child.name)
        else
            try std.fmt.allocPrint(allocator, "{s}/{s}", .{ rel_prefix, child.name });
        defer allocator.free(child_rel);

        if (manifest.isGitMetadataSegment(child.name)) {
            try removeEntryAt(allocator, dir_fd, child.name, child.kind, 0);
            std.debug.print("qpk: stripped git metadata entry '{s}' from package tree\n", .{child_rel});
        } else if (child.kind == .directory) {
            var sub = fsopen.openDirBeneath(allocator, dir_fd, child.name) catch |err| return hashMapFsErr(err);
            defer sub.close();
            try admitTreeFdRec(allocator, sub.fd, child_rel, depth + 1);
        }
    }
}

/// Single owner for package-tree git metadata admission (I1): walks `dir_path` through
/// no-follow `fsopen` handles and strips every entry of any type at any depth whose name
/// matches `manifest.isGitMetadataSegment`, printing each removal once.
pub fn admitTree(allocator: Allocator, dir_path: []const u8) FetchError!void {
    var dir = store.Dir.openPath(allocator, dir_path) catch |err| return hashMapErr(err);
    defer dir.close();
    try admitTreeFdRec(allocator, dir.fd, "", 0);
}

fn assertNoGitMetadataFdRec(allocator: Allocator, dir_fd: fsopen.Fd, depth: usize) FetchError!void {
    if (depth > 64) return FetchError.PathEscape;
    var it = fsopen.iterate(allocator, dir_fd) catch |err| return hashMapFsErr(err);
    defer it.deinit();
    while (try nextDirEntry(&it)) |ent| {
        if (manifest.isGitMetadataSegment(ent.name)) return FetchError.GitMetadataPath;
        if (ent.kind == .directory) {
            var sub = fsopen.openDirBeneath(allocator, dir_fd, ent.name) catch |err| return hashMapFsErr(err);
            defer sub.close();
            try assertNoGitMetadataFdRec(allocator, sub.fd, depth + 1);
        }
    }
}

/// Refuses any directory tree containing an entry of any type at any depth whose name
/// matches `manifest.isGitMetadataSegment` (used by `verifyGeneration` and `qpk verify`).
pub fn assertNoGitMetadataFd(allocator: Allocator, dir_fd: fsopen.Fd) FetchError!void {
    return assertNoGitMetadataFdRec(allocator, dir_fd, 0);
}

fn nextDirEntry(it: *fsopen.Iterator) FetchError!?fsopen.Entry {
    if (builtin.is_test and test_fail_readdir) {
        return FetchError.IoFailed;
    }
    return it.next() catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return FetchError.OutOfMemory,
        else => return FetchError.IoFailed,
    };
}

/// Computes a deterministic fail-closed SHA-256 tree digest over a file, symlink,
/// or directory. Covers all regular files and directories (with POSIX permission
/// bits), symlinks (target bytes, never followed), nested `.git`, and fails closed
/// on unreadable files/dirs, `readdir` errors, depth > 64, or special files.
/// The directory case delegates to `hashTreeFd` on the opened folder handle.
pub fn sha256Path(allocator: Allocator, path: []const u8) FetchError![64]u8 {
    var pdir = store.Dir.openPath(allocator, activation.parentDir(path)) catch |err| return hashMapErr(err);
    defer pdir.close();
    const base = std.fs.path.basename(std.mem.trimEnd(u8, path, "/"));
    if (base.len == 0) return FetchError.IoFailed;
    const meta = store.statAtNoFollow(allocator, pdir.fd, base) catch |err| return hashMapErr(err);
    if (meta.ftype == std.c.S.IFREG) {
        var f = fsopen.openFile(allocator, pdir.fd, base, .{
            .source = .walk,
            .max_bytes = std.math.maxInt(usize),
        }) catch |err| return hashMapFsErr(err);
        defer f.close();
        return fsopen.sha256StreamHex(&f) catch return FetchError.IoFailed;
    }
    if (meta.ftype == std.c.S.IFLNK) {
        const target = store.readlinkAt(allocator, pdir.fd, base) catch |err| return hashMapErr(err);
        defer allocator.free(target);
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update("L\x00");
        h.update(target);
        h.update("\n");
        var digest: [32]u8 = undefined;
        h.final(&digest);
        return std.fmt.bytesToHex(digest, .lower);
    }
    if (meta.ftype != std.c.S.IFDIR) return FetchError.PathEscape;
    const dir_fd = store.openBeneath(allocator, pdir.fd, base) catch |err| return hashMapErr(err);
    defer _ = std.c.close(dir_fd);
    return hashTreeFd(allocator, dir_fd);
}

fn hashMapFsErr(err: fsopen.Error) FetchError {
    return switch (err) {
        fsopen.Error.OutOfMemory => FetchError.OutOfMemory,
        fsopen.Error.IsSymlink, fsopen.Error.NotDir, fsopen.Error.PathEscape, fsopen.Error.NotRegular, fsopen.Error.Changed => FetchError.PathEscape,
        else => FetchError.IoFailed,
    };
}

/// Hash a directory tree through an open directory handle. Every entry is
/// opened relative to the handle without following symlinks (file opens use
/// O_NOFOLLOW | O_NONBLOCK and fstat S_IFREG). Fields entering the digest are
/// identical to the path-based walk: rel, kind, mode & 0o7757, content hash or
/// link text.
pub fn hashTreeFd(allocator: Allocator, root_fd: std.posix.fd_t) FetchError![64]u8 {
    var entries: std.ArrayListUnmanaged(TreeEntry) = .empty;
    defer {
        for (entries.items) |e| allocator.free(e.rel);
        entries.deinit(allocator);
    }
    try collectTreeEntriesFdRec(allocator, root_fd, "", &entries, 0);
    std.mem.sort(TreeEntry, entries.items, {}, struct {
        fn lessThan(_: void, a: TreeEntry, b: TreeEntry) bool {
            return std.mem.lessThan(u8, a.rel, b.rel);
        }
    }.lessThan);

    var h = std.crypto.hash.sha2.Sha256.init(.{});
    for (entries.items) |entry| {
        switch (entry.kind) {
            .reg => {
                const rf = try hashRelFile(allocator, root_fd, entry.rel);
                // Preserve owner/group/other/exec/world-write/special mode bits while
                // remaining portable across umask 0022 and 0002 (group-write bit 0o020).
                // The mode is the one fstat gives on the opened fd.
                const norm_mode: u32 = rf.mode & 0o7757;
                var mbuf: [16]u8 = undefined;
                const mstr = std.fmt.bufPrint(&mbuf, "{o}", .{norm_mode}) catch unreachable;
                h.update("F\x00");
                h.update(entry.rel);
                h.update("\x00");
                h.update(mstr);
                h.update("\x00");
                h.update(&rf.hash);
                h.update("\n");
            },
            .symlink => {
                const target = store.readlinkTreeAt(allocator, root_fd, entry.rel) catch |err| return hashMapErr(err);
                defer allocator.free(target);
                h.update("L\x00");
                h.update(entry.rel);
                h.update("\x00");
                h.update(target);
                h.update("\n");
            },
            .dir => {
                const norm_mode: u32 = entry.mode & 0o7757;
                var mbuf: [16]u8 = undefined;
                const mstr = std.fmt.bufPrint(&mbuf, "{o}", .{norm_mode}) catch unreachable;
                h.update("D\x00");
                h.update(entry.rel);
                h.update("\x00");
                h.update(mstr);
                h.update("\n");
            },
        }
    }
    var digest: [32]u8 = undefined;
    h.final(&digest);
    return std.fmt.bytesToHex(digest, .lower);
}

const RelFileHash = struct { hash: [64]u8, mode: u32 };

fn hashRelFile(allocator: Allocator, root_fd: std.posix.fd_t, rel: []const u8) FetchError!RelFileHash {
    var f = fsopen.openFile(allocator, root_fd, rel, .{
        .source = .walk,
        .max_bytes = std.math.maxInt(usize),
    }) catch |err| return hashMapFsErr(err);
    defer f.close();
    const hash = fsopen.sha256StreamHex(&f) catch return FetchError.IoFailed;
    return .{ .hash = hash, .mode = f.mode };
}

fn collectTreeEntriesFdRec(
    allocator: Allocator,
    dir_fd: std.posix.fd_t,
    rel_prefix: []const u8,
    out: *std.ArrayListUnmanaged(TreeEntry),
    depth: usize,
) FetchError!void {
    if (depth > 64) return FetchError.PathEscape;
    var it = store.iterateFd(allocator, dir_fd) catch |err| return hashMapErr(err);
    defer it.deinit();

    while (try nextDirEntry(&it)) |ent| {
        const name = ent.name;
        const child_rel = if (rel_prefix.len == 0)
            try allocator.dupe(u8, name)
        else
            try std.fmt.allocPrint(allocator, "{s}/{s}", .{ rel_prefix, name });
        var transferred = false;
        defer if (!transferred) allocator.free(child_rel);

        switch (ent.kind) {
            .directory => {
                try out.append(allocator, .{ .rel = child_rel, .kind = .dir, .mode = ent.stat.mode & 0o7777 });
                transferred = true;
                const sub_fd = store.openBeneath(allocator, dir_fd, name) catch |err| return hashMapErr(err);
                defer _ = std.c.close(sub_fd);
                try collectTreeEntriesFdRec(allocator, sub_fd, child_rel, out, depth + 1);
            },
            .file => {
                try out.append(allocator, .{ .rel = child_rel, .kind = .reg, .mode = ent.stat.mode & 0o7777 });
                transferred = true;
            },
            .symlink => {
                try out.append(allocator, .{ .rel = child_rel, .kind = .symlink, .mode = 0 });
                transferred = true;
            },
            .other => return FetchError.PathEscape,
        }
    }
}

fn collectFilesFdRec(
    allocator: Allocator,
    dir_fd: std.posix.fd_t,
    rel_prefix: []const u8,
    out: *std.ArrayListUnmanaged([]u8),
    depth: usize,
) FetchError!void {
    if (depth > 64) return FetchError.PathEscape;
    var it = store.iterateFd(allocator, dir_fd) catch |err| return hashMapErr(err);
    defer it.deinit();

    while (try nextDirEntry(&it)) |ent| {
        const name = ent.name;
        const child_rel = if (rel_prefix.len == 0)
            try allocator.dupe(u8, name)
        else
            try std.fmt.allocPrint(allocator, "{s}/{s}", .{ rel_prefix, name });
        var transferred = false;
        defer if (!transferred) allocator.free(child_rel);

        switch (ent.kind) {
            .symlink, .other => continue,
            .directory => {
                const sub = store.openBeneath(allocator, dir_fd, name) catch |err| return hashMapErr(err);
                defer _ = std.c.close(sub);
                try collectFilesFdRec(allocator, sub, child_rel, out, depth + 1);
            },
            .file => {
                try out.append(allocator, child_rel);
                transferred = true;
            },
        }
    }
}

/// Files below a directory handle, relative paths (symlinks skipped, depth <= 64).
pub fn collectFilesInDir(allocator: Allocator, dir: *const store.Dir) FetchError!std.ArrayListUnmanaged([]u8) {
    var out: std.ArrayListUnmanaged([]u8) = .empty;
    errdefer {
        for (out.items) |f| allocator.free(f);
        out.deinit(allocator);
    }
    try collectFilesFdRec(allocator, dir.fd, "", &out, 0);
    return out;
}

fn lstatFileTypeZ(path_z: [*:0]const u8) ?u32 {
    if (builtin.os.tag == .linux) {
        var stx: std.os.linux.Statx = undefined;
        const rc = std.os.linux.statx(
            std.posix.AT.FDCWD,
            path_z,
            std.os.linux.AT.SYMLINK_NOFOLLOW,
            .{ .TYPE = true },
            &stx,
        );
        if (std.os.linux.errno(rc) != .SUCCESS) return null;
        return stx.mode & std.c.S.IFMT;
    } else {
        var st: std.c.Stat = undefined;
        const rc = std.c.fstatat(std.posix.AT.FDCWD, path_z, &st, std.c.AT.SYMLINK_NOFOLLOW);
        if (std.posix.errno(rc) != .SUCCESS) return null;
        return @as(u32, @intCast(st.mode)) & std.c.S.IFMT;
    }
}

pub fn pathMode(allocator: Allocator, path: []const u8) ?u32 {
    const path_z = allocator.dupeSentinel(u8, path, 0) catch return null;
    defer allocator.free(path_z);
    if (builtin.os.tag == .linux) {
        var stx: std.os.linux.Statx = undefined;
        const rc = std.os.linux.statx(
            std.posix.AT.FDCWD,
            path_z.ptr,
            std.os.linux.AT.SYMLINK_NOFOLLOW,
            .{ .TYPE = true, .MODE = true },
            &stx,
        );
        if (std.os.linux.errno(rc) != .SUCCESS) return null;
        return @as(u32, stx.mode) & 0o777;
    } else {
        var st: std.c.Stat = undefined;
        const rc = std.c.fstatat(std.posix.AT.FDCWD, path_z.ptr, &st, std.c.AT.SYMLINK_NOFOLLOW);
        if (std.posix.errno(rc) != .SUCCESS) return null;
        return @as(u32, @intCast(st.mode)) & 0o777;
    }
}

pub fn realpathAlloc(allocator: Allocator, path: []const u8) FetchError![]u8 {
    const path_z = try allocator.dupeSentinel(u8, path, 0);
    defer allocator.free(path_z);
    const resolved_ptr = c_sys.realpath(path_z.ptr, null) orelse return FetchError.PathEscape;
    defer c_sys.free(@ptrCast(resolved_ptr));
    return try allocator.dupe(u8, std.mem.span(resolved_ptr));
}

fn isStrictlyInside(child: []const u8, parent: []const u8) bool {
    if (std.mem.eql(u8, parent, "/")) {
        return child.len > 1 and child[0] == '/';
    }
    return child.len > parent.len and std.mem.startsWith(u8, child, parent) and child[parent.len] == '/';
}

fn isSameOrInside(child: []const u8, parent: []const u8) bool {
    return std.mem.eql(u8, child, parent) or isStrictlyInside(child, parent);
}

fn checkNoEscapingSymlinksRec(
    allocator: Allocator,
    dir_path: []const u8,
    real_subdir_root: []const u8,
    depth: usize,
) FetchError!void {
    if (depth > 64) return FetchError.PathEscape;
    var dir = store.Dir.openPath(allocator, dir_path) catch |err| return hashMapErr(err);
    defer dir.close();
    return checkNoEscapingSymlinksDir(allocator, &dir, real_subdir_root, "", depth);
}

/// Rejects any symlink inside `dir` whose target leaves `real_subdir_root`
/// (or dangles). Handle-based: each entry is classified with fstatat/statx
/// and symlinks are read with readlinkat relative to the handle. `real_root`
/// is the real path of the package folder and `rel_prefix` the path below it.
pub fn checkNoEscapingSymlinksDir(
    allocator: Allocator,
    dir: *const store.Dir,
    real_subdir_root: []const u8,
    rel_prefix: []const u8,
    depth: usize,
) FetchError!void {
    if (depth > 64) return FetchError.PathEscape;
    var it = dir.iterate() catch |err| return hashMapErr(err);
    defer it.deinit();

    while (try nextDirEntry(&it)) |ent| {
        const name = ent.name;
        const rel_child = if (rel_prefix.len == 0)
            try allocator.dupe(u8, name)
        else
            try std.fmt.allocPrint(allocator, "{s}/{s}", .{ rel_prefix, name });
        defer allocator.free(rel_child);
        if (ent.kind == .symlink) {
            // Reject any symlink whose target escapes `real_subdir_root` (or is dangling).
            const child = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ real_subdir_root, rel_child });
            defer allocator.free(child);
            const target_real = realpathAlloc(allocator, child) catch return FetchError.PathEscape;
            defer allocator.free(target_real);
            if (!isSameOrInside(target_real, real_subdir_root)) {
                return FetchError.PathEscape;
            }
        } else if (ent.kind == .directory) {
            var sub = dir.openSubdir(name) catch return FetchError.IoFailed;
            defer sub.close();
            try checkNoEscapingSymlinksDir(allocator, &sub, real_subdir_root, rel_child, depth + 1);
        }
    }
}

/// Strictly validates that `<staging_root>/<subdir>`:
/// 1. passes `manifest.isSafeSubdir(subdir)`,
/// 2. has zero symlink components along the path from `staging_root` to `subdir`,
/// 3. exists as a directory whose `realpath` stays strictly inside `realpath(staging_root)`, and
/// 4. contains zero symlinks escaping `<staging_root>/<subdir>`.
/// Returns the owned joined path `<staging_root>/<subdir>`.
pub fn validateSubdirContained(
    allocator: Allocator,
    staging_root: []const u8,
    subdir: []const u8,
) FetchError![]u8 {
    if (!manifest.isSafeSubdir(subdir)) return FetchError.InvalidSubdir;

    const clean_root = std.mem.trimEnd(u8, staging_root, "/");
    if (clean_root.len == 0) return FetchError.IoFailed;

    var cur = try allocator.dupe(u8, clean_root);
    errdefer allocator.free(cur);

    // Check every intermediate and final path component with lstat (AT_SYMLINK_NOFOLLOW).
    var it = std.mem.splitScalar(u8, subdir, '/');
    while (it.next()) |seg| {
        const next = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ cur, seg });
        allocator.free(cur);
        cur = next;

        const cur_z = try allocator.dupeSentinel(u8, cur, 0);
        defer allocator.free(cur_z);
        const ftype = lstatFileTypeZ(cur_z.ptr) orelse return FetchError.SubdirNotFound;
        if (ftype == std.c.S.IFLNK) return FetchError.PathEscape;
        if (ftype != std.c.S.IFDIR) return FetchError.SubdirNotFound;
    }

    const real_root = try realpathAlloc(allocator, clean_root);
    defer allocator.free(real_root);
    const real_sub = try realpathAlloc(allocator, cur);
    defer allocator.free(real_sub);

    if (!isStrictlyInside(real_sub, real_root)) {
        return FetchError.PathEscape;
    }

    try checkNoEscapingSymlinksRec(allocator, cur, real_sub, 0);
    return cur;
}

/// Runs the paranoid static supply-chain security scanner in package mode (skips nothing)
/// over `target_path` and fails closed on any HIGH finding.
pub fn runParanoidScan(allocator: Allocator, target_path: []const u8, dep_name: []const u8) FetchError!void {
    return scanPackage(allocator, target_path, dep_name, null);
}

// A native entrypoint is expected only after its approved build. All
// pre-build scans and every other binary still use the strict policy.
fn scanPackage(
    allocator: Allocator,
    target_path: []const u8,
    dep_name: []const u8,
    built_library: ?[]const u8,
) FetchError!void {
    var rep = scanner.scanPath(allocator, target_path, .package) catch |err| switch (err) {
        error.OutOfMemory => return FetchError.OutOfMemory,
        else => return FetchError.SecurityScanFailed,
    };
    defer rep.deinit();

    if (built_library) |expected| {
        for (rep.findings.items) |f| {
            if (f.severity == .high and std.mem.eql(u8, f.rule, "unexpected-native-binary") and
                std.mem.eql(u8, f.path, expected)) {
                rep.high_count -= 1;
                break;
            }
        }
    }
    if (rep.high_count > 0) {
        for (rep.findings.items) |f| {
            if (f.severity == .high) {
                if (f.line > 0) {
                    std.debug.print("qpk: [HIGH] {s}:{d} ({s}): {s}\n", .{ f.path, f.line, f.rule, f.detail });
                } else {
                    std.debug.print("qpk: [HIGH] {s} ({s}): {s}\n", .{ f.path, f.rule, f.detail });
                }
            }
        }
        std.debug.print("qpk: paranoid security scan blocked '{s}' ({d} HIGH finding(s))\n", .{ dep_name, rep.high_count });
        return FetchError.SecurityScanFailed;
    }
}

fn restrictStagingMode(allocator: Allocator, path: []const u8) FetchError!void {
    const path_z = try allocator.dupeSentinel(u8, path, 0);
    defer allocator.free(path_z);
    if (std.c.chmod(path_z.ptr, 0o700) != 0) return FetchError.IoFailed;
}

fn pruneEmptyDir(allocator: Allocator, path: []const u8) void {
    const path_z = allocator.dupeSentinel(u8, path, 0) catch return;
    defer allocator.free(path_z);
    _ = c_sys.rmdir(path_z.ptr);
}

/// Atomically writes attribution notices via `fsopen.replaceFile` without following
/// symlinks at the target path or in any relative parent directory component.
/// For absolute paths (`..` still refused), the parent directory is opened via `.typed`
/// (allowing OS symlinks such as macOS `/var -> private/var` and `/tmp -> private/tmp`),
/// while the target leaf is replaced with `.project` so symlink/non-regular targets fail
/// closed with `fsopen.Error.IsSymlink` / `fsopen.Error.NotRegular`.
pub fn writeNoticesFile(allocator: Allocator, path: []const u8, data: []const u8) fsopen.Error!void {
    if (path.len == 0 or std.mem.indexOfScalar(u8, path, 0) != null) return fsopen.Error.PathEscape;
    if (path[0] != '/') {
        return fsopen.replaceFile(allocator, fsopen.CWD, path, data, .{ .source = .project, .max_bytes = 0 });
    }
    var segs = std.mem.splitScalar(u8, path[1..], '/');
    while (segs.next()) |seg| {
        if (std.mem.eql(u8, seg, "..")) return fsopen.Error.PathEscape;
    }
    if (path[path.len - 1] == '/') return fsopen.Error.NotRegular;
    const slash = std.mem.lastIndexOfScalar(u8, path, '/') orelse return fsopen.Error.PathEscape;
    const parent = if (slash == 0) "/" else path[0..slash];
    const leaf = path[slash + 1 ..];
    if (!fsopen.isSafePathComponent(leaf)) return fsopen.Error.PathEscape;
    var pdir = try fsopen.openDir(allocator, fsopen.CWD, parent, .{ .source = .typed, .max_bytes = 0 });
    defer pdir.close();
    return fsopen.replaceFile(allocator, pdir.fd, leaf, data, .{ .source = .project, .max_bytes = 0 });
}

pub fn makeUniqueStagingDirIn(
    allocator: Allocator,
    io: std.Io,
    staging_parent: []const u8,
    prefix: []const u8,
    dep_name: []const u8,
) FetchError![]u8 {
    const cwd = std.Io.Dir.cwd();
    cwd.createDirPath(io, staging_parent) catch return FetchError.IoFailed;
    try restrictStagingMode(allocator, staging_parent);

    const seq = staging_counter.fetchAdd(1, .monotonic);
    const pid = c_sys.getpid();
    const dir = try std.fmt.allocPrint(allocator, "{s}/{s}-{s}-{d}-{d}", .{ staging_parent, prefix, dep_name, pid, seq });
    errdefer allocator.free(dir);
    cwd.deleteTree(io, dir) catch {};
    cwd.createDirPath(io, dir) catch return FetchError.IoFailed;
    errdefer cwd.deleteTree(io, dir) catch {};
    try restrictStagingMode(allocator, dir);
    return dir;
}

fn makeUniqueStagingDir(allocator: Allocator, io: std.Io, prefix: []const u8, dep_name: []const u8) FetchError![]u8 {
    return makeUniqueStagingDirIn(allocator, io, manifest.STORE_DIR ++ "/.staging", prefix, dep_name);
}

/// Runs the mandatory fail-closed license compliance check over `target_path`, returning the
/// detected primary SPDX license string (owned) or `FetchError.LicenseCheckFailed` if blocked.
pub fn runLicenseCheck(
    allocator: Allocator,
    io: std.Io,
    target_path: []const u8,
    dep_name: []const u8,
    dep_kind: manifest.DepKind,
    policy_opt: ?*const license.LicensePolicy,
) FetchError!?[]u8 {
    const is_code = dep_kind == .backend or dep_kind == .kernel or dep_kind == .lib;
    var rep = try license.checkPackageLicenseAt(allocator, io, target_path, is_code, policy_opt);
    defer rep.deinit();

    for (rep.warnings.items) |wmsg| {
        std.debug.print("qpk: [LICENSE WARN] {s}: {s}\n", .{ dep_name, wmsg });
    }
    if (rep.blocked) {
        std.debug.print("qpk: [LICENSE BLOCKED] '{s}' ({s}): detected '{s}' — {s}\n", .{
            dep_name,
            rep.block_path orelse target_path,
            rep.block_spdx orelse "UNKNOWN",
            rep.block_reason orelse "disallowed by license policy",
        });
        return FetchError.LicenseCheckFailed;
    }
    if (rep.primary_license) |pl| {
        return try allocator.dupe(u8, pl);
    }
    return null;
}

/// Validates `<staging_root>/<subdir>`, runs the paranoid security scanner over it, copies ONLY
/// `<staging_root>/<subdir>` into `install_rel`, preserves monorepo root `LICENSE`/`NOTICE` attribution
/// files when absent in the subdir, and computes the deterministic SHA-256 content hash.
pub fn extractSubdirClean(
    allocator: Allocator,
    io: std.Io,
    staging_root: []const u8,
    subdir: []const u8,
    install_rel: []const u8,
    dep_name: []const u8,
) FetchError![64]u8 {
    const src_sub = try validateSubdirContained(allocator, staging_root, subdir);
    defer allocator.free(src_sub);

    const cwd = std.Io.Dir.cwd();
    if (std.mem.lastIndexOfScalar(u8, install_rel, '/')) |slash| {
        cwd.createDirPath(io, install_rel[0..slash]) catch return FetchError.IoFailed;
    }
    cwd.deleteTree(io, install_rel) catch {};
    errdefer cwd.deleteTree(io, install_rel) catch {};
    try tools.runVoid(allocator, io, .copy_fs, .{
        .copy_mode = .recursive_no_deref,
        .copy_src = src_sub,
        .copy_dst = install_rel,
    });

    // Invariant I1 point (a): strip any git metadata at any depth BEFORE scan and hash.
    try admitTree(allocator, install_rel);
    try runParanoidScan(allocator, install_rel, dep_name);

    // Always preserve monorepo root `LICENSE` & `NOTICE` attribution files when not shipped in subdir.
    license.preserveMonorepoAttribution(allocator, io, staging_root, install_rel) catch return FetchError.IoFailed;

    return try sha256Path(allocator, install_rel);
}

const ArchiveKind = enum {
    tar_gz,
    tar_xz,
    tar_bz2,
    tar,
    zip,
};

fn detectArchiveKind(raw_path: []const u8) ?ArchiveKind {
    var p = raw_path;
    if (std.mem.indexOfAny(u8, p, "?#")) |q| {
        p = p[0..q];
    }
    if (std.ascii.endsWithIgnoreCase(p, ".tar.gz") or std.ascii.endsWithIgnoreCase(p, ".tgz")) return .tar_gz;
    if (std.ascii.endsWithIgnoreCase(p, ".tar.xz") or std.ascii.endsWithIgnoreCase(p, ".txz")) return .tar_xz;
    if (std.ascii.endsWithIgnoreCase(p, ".tar.bz2") or std.ascii.endsWithIgnoreCase(p, ".tbz2")) return .tar_bz2;
    if (std.ascii.endsWithIgnoreCase(p, ".tar")) return .tar;
    if (std.ascii.endsWithIgnoreCase(p, ".zip")) return .zip;
    return null;
}

/// Extracts an archive/tarball into a temporary staging directory, strictly validates `<staging>/<subdir>`
/// (no traversal or symlink escape), runs the paranoid security scanner, computes the deterministic
/// content SHA-256, and installs ONLY `<staging>/<subdir>` into `install_rel`.
pub fn extractArchiveSubdir(
    allocator: Allocator,
    io: std.Io,
    archive_path: []const u8,
    subdir: []const u8,
    install_rel: []const u8,
    dep_name: []const u8,
) FetchError![64]u8 {
    return extractArchiveSubdirInStaging(
        allocator,
        io,
        archive_path,
        subdir,
        install_rel,
        dep_name,
        manifest.STORE_DIR ++ "/.staging",
    );
}

pub fn extractArchiveSubdirInStaging(
    allocator: Allocator,
    io: std.Io,
    archive_path: []const u8,
    subdir: []const u8,
    install_rel: []const u8,
    dep_name: []const u8,
    staging_parent: []const u8,
) FetchError![64]u8 {
    return extractArchiveSubdirInStagingWithLimits(allocator, io, archive_path, subdir, install_rel, dep_name, staging_parent, .{});
}

pub fn extractArchiveSubdirInStagingWithLimits(
    allocator: Allocator,
    io: std.Io,
    archive_path: []const u8,
    subdir: []const u8,
    install_rel: []const u8,
    dep_name: []const u8,
    staging_parent: []const u8,
    limits: ArchiveLimits,
) FetchError![64]u8 {
    if (!manifest.isSafeSubdir(subdir)) return FetchError.InvalidSubdir;
    const kind = detectArchiveKind(archive_path) orelse return FetchError.UnsupportedArchive;

    const cwd = std.Io.Dir.cwd();

    // Validate the entire archive before any staging or extraction. A link in
    // another package may exist, but no member may write through it.
    try validateArchiveWithLimits(allocator, io, archive_path, kind == .zip, limits);
    defer pruneEmptyDir(allocator, staging_parent);
    const stage_dir = try makeUniqueStagingDirIn(allocator, io, staging_parent, "arc", dep_name);
    defer allocator.free(stage_dir);
    defer cwd.deleteTree(io, stage_dir) catch {};

    switch (kind) {
        .tar_gz => try tools.runVoid(allocator, io, .tar_extract, .{ .archive_path = archive_path, .extract_dir = stage_dir, .tar_extract_kind = .tar_gz }),
        .tar_xz => try tools.runVoid(allocator, io, .tar_extract, .{ .archive_path = archive_path, .extract_dir = stage_dir, .tar_extract_kind = .tar_xz }),
        .tar_bz2 => try tools.runVoid(allocator, io, .tar_extract, .{ .archive_path = archive_path, .extract_dir = stage_dir, .tar_extract_kind = .tar_bz2 }),
        .tar => try tools.runVoid(allocator, io, .tar_extract, .{ .archive_path = archive_path, .extract_dir = stage_dir, .tar_extract_kind = .tar }),
        .zip => try tools.runVoid(allocator, io, .zip_extract, .{ .archive_path = archive_path, .extract_dir = stage_dir }),
    }

    return try extractSubdirClean(allocator, io, stage_dir, subdir, install_rel, dep_name);
}

fn matchesAnyPattern(patterns: []const []u8, path: []const u8) bool {
    if (patterns.len == 0) return true;
    const base = if (std.mem.lastIndexOfScalar(u8, path, '/')) |i| path[i + 1 ..] else path;
    for (patterns) |pat| {
        if (fsopen.globMatch(pat, path) or fsopen.globMatch(pat, base)) return true;
    }
    return false;
}

/// Selects the build command to execute for `dep` on `active_endpoint`:
/// 1. Consumer endpoint-specific `entrypoints:` / `endpoint_overrides:` `.build`
/// 2. Dependency's own `<store_path>/quickpack.yaml` endpoint-specific `.build`
/// 3. `dep.build_cmd`
/// 4. Consumer `default.build`
/// 5. Dependency's own `default.build`
pub fn selectBuildCommand(
    dep: *const manifest.DepSpec,
    pkg_manifest: ?*const manifest.Manifest,
    active_endpoint: []const u8,
) ?[]const u8 {
    if (manifest.resolveSpecificEntrypointFromMap(&dep.entrypoints, active_endpoint)) |ep| {
        if (ep.build) |b| return b;
    }
    if (pkg_manifest) |pm| {
        if (manifest.resolveSpecificEntrypointFromMap(&pm.entrypoints, active_endpoint)) |ep| {
            if (ep.build) |b| return b;
        }
    }
    if (dep.build_cmd) |b| return b;
    if (dep.entrypoints.get("default")) |ep| {
        if (ep.build) |b| return b;
    }
    if (pkg_manifest) |pm| {
        if (pm.entrypoints.get("default")) |ep| {
            if (ep.build) |b| return b;
        }
    }
    return null;
}

fn optStrEql(a: ?[]const u8, b: ?[]const u8) bool {
    if (a == null and b == null) return true;
    if (a == null or b == null) return false;
    return std.mem.eql(u8, a.?, b.?);
}

pub fn depCloneUrlAlloc(allocator: Allocator, dep: *const manifest.DepSpec) FetchError![]u8 {
    const git_url = if (dep.source == .github) blk_g: {
        const repo = dep.repo orelse return FetchError.MissingSourceField;
        if (!manifest.isSafeRelPath(repo)) return FetchError.MissingSourceField;
        break :blk_g try std.fmt.allocPrint(allocator, "https://github.com/{s}.git", .{repo});
    } else try allocator.dupe(u8, dep.url orelse return FetchError.MissingSourceField);
    errdefer allocator.free(git_url);
    if (!manifest.isSafeGitUrl(git_url)) return FetchError.MissingSourceField;
    return git_url;
}

pub fn canHonorPinnedLock(
    allocator: Allocator,
    dep: *const manifest.DepSpec,
    git_url: []const u8,
    lock: *const manifest.LockEntry,
) bool {
    if (lock.source != dep.source) return false;
    if (!optStrEql(lock.subdir, dep.subdir)) return false;
    _ = manifest.validateLockedPin(lock) catch return false;
    const commit = lock.commit orelse return false;
    const expected = std.fmt.allocPrint(allocator, "git+{s}{s}{s}@{s}", .{
        git_url, if (dep.subdir != null) "//" else "", dep.subdir orelse "", commit,
    }) catch return false;
    defer allocator.free(expected);
    if (!std.mem.eql(u8, lock.resolved, expected)) return false;
    const ver_range = dep.version orelse
        return std.mem.eql(u8, lock.git_ref orelse return false, dep.rev orelse "HEAD");
    if (lock.git_ref != null) return false;
    const locked_ver = lock.version orelse return false;
    return semver.satisfies(allocator, locked_ver, ver_range) catch false;
}

pub fn canHonorPinnedHfLock(
    allocator: Allocator,
    dep: *const manifest.DepSpec,
    repo: []const u8,
    lock: *const manifest.LockEntry,
) bool {
    if (lock.source != .hf) return false;
    if (!optStrEql(lock.subdir, dep.subdir)) return false;
    _ = manifest.validateLockedPin(lock) catch return false;
    const commit = lock.commit orelse return false;
    const expected = std.fmt.allocPrint(allocator, "hf://{s}{s}{s}@{s}", .{
        repo, if (dep.subdir != null) "//" else "", dep.subdir orelse "", commit,
    }) catch return false;
    defer allocator.free(expected);
    if (!std.mem.eql(u8, lock.resolved, expected)) return false;
    const want_ref = dep.rev orelse "main";
    if (std.ascii.eqlIgnoreCase(commit, want_ref)) return true;
    return std.mem.eql(u8, lock.git_ref orelse return false, want_ref);
}

const Staged = struct {
    dir: []u8,
};

pub const VerifiedCheckout = struct {
    dir: []u8,
    commit: []u8,
    moved: bool = false,

    pub fn deinit(self: *VerifiedCheckout, allocator: Allocator, io: std.Io) void {
        if (!self.moved) {
            std.Io.Dir.cwd().deleteTree(io, self.dir) catch {};
        }
        allocator.free(self.dir);
        allocator.free(self.commit);
    }
};

const FetchShape = union(enum) {
    full,
    subdir: []const u8,
    files: []const []u8,
};

/// Single owner for reading `HEAD^{commit}` from a staged untrusted git checkout, comparing it
/// against a required `Expected` commit SHA, and producing a `VerifiedCheckout`.
/// Fails closed with `RevNotCommit` (when a full-SHA `rev:` named an annotated tag object) or
/// `RefMoved` before anything leaves staging.
fn verifyCheckout(
    allocator: Allocator,
    io: std.Io,
    staged: Staged,
    expected: Expected,
    target_ref: []const u8,
    tool_env: tools.EnvLookup,
) FetchError!VerifiedCheckout {
    const ceil = parentDirOf(staged.dir);
    var rev_res = try tools.run(allocator, io, .git_untrusted_meta, .{
        .git_dir = staged.dir,
        .git_args = &.{ "rev-parse", "HEAD^{commit}" },
        .ceiling_dir = ceil,
        .env_lookup = tool_env,
    });
    defer rev_res.deinit(allocator);
    const got = std.mem.trim(u8, rev_res.stdout, " \t\r\n");
    if (!expected.matches(got)) {
        if (expected.matches(target_ref)) {
            const tag_spec = try std.fmt.allocPrint(allocator, "{s}^{{tag}}", .{expected.slice()});
            defer allocator.free(tag_spec);
            if (tools.run(allocator, io, .git_untrusted_meta, .{
                .git_dir = staged.dir,
                .git_args = &.{ "rev-parse", "--verify", "--quiet", tag_spec },
                .ceiling_dir = ceil,
                .env_lookup = tool_env,
            })) |tag_res_val| {
                var tag_res = tag_res_val;
                tag_res.deinit(allocator);
                std.debug.print(
                    "qpk: git rev '{s}' names an annotated tag object, not a commit (peels to {s}); pin the commit SHA or use the tag name\n",
                    .{ target_ref, got },
                );
                return FetchError.RevNotCommit;
            } else |_| {}
        }
        std.debug.print(
            "qpk: git ref '{s}' moved between ls-remote and fetch (expected {s}, got {s})\n",
            .{ target_ref, expected.slice(), got },
        );
        return FetchError.RefMoved;
    }
    const commit_dup = try allocator.dupe(u8, got);
    return .{
        .dir = staged.dir,
        .commit = commit_dup,
    };
}

fn unshallowAndCheckout(
    allocator: Allocator,
    io: std.Io,
    stage_dir: []const u8,
    stage_ceil: []const u8,
    target_ref: []const u8,
    tool_env: tools.EnvLookup,
) FetchError!void {
    if (tools.runVoid(allocator, io, .git_untrusted_fetch, .{
        .git_dir = stage_dir,
        .git_args = &.{ "fetch", "--unshallow", "origin", "--", target_ref },
        .ceiling_dir = stage_ceil,
        .env_lookup = tool_env,
    })) {
        try tools.runVoid(allocator, io, .git_untrusted_fetch, .{
            .git_dir = stage_dir,
            .git_args = &.{ "checkout", "--detach", "FETCH_HEAD" },
            .ceiling_dir = stage_ceil,
            .env_lookup = tool_env,
        });
        return;
    } else |_| {}
    try tools.runVoid(allocator, io, .git_untrusted_fetch, .{
        .git_dir = stage_dir,
        .git_args = &.{ "fetch", "--unshallow", "origin" },
        .ceiling_dir = stage_ceil,
        .env_lookup = tool_env,
    });
    try tools.runVoid(allocator, io, .git_untrusted_fetch, .{
        .git_dir = stage_dir,
        .git_args = &.{ "checkout", "--detach", target_ref },
        .ceiling_dir = stage_ceil,
        .env_lookup = tool_env,
    });
}

fn fetchAndDetachRef(
    allocator: Allocator,
    io: std.Io,
    stage_dir: []const u8,
    stage_ceil: []const u8,
    target_ref: []const u8,
    tool_env: tools.EnvLookup,
) FetchError!void {
    if (std.mem.eql(u8, target_ref, "HEAD")) {
        try tools.runVoid(allocator, io, .git_untrusted_fetch, .{
            .git_dir = stage_dir,
            .git_args = &.{ "checkout", "--detach" },
            .ceiling_dir = stage_ceil,
            .env_lookup = tool_env,
        });
        return;
    }
    if (tools.runVoid(allocator, io, .git_untrusted_fetch, .{
        .git_dir = stage_dir,
        .git_args = &.{ "fetch", "--depth", "1", "origin", "--", target_ref },
        .ceiling_dir = stage_ceil,
        .env_lookup = tool_env,
    })) {
        try tools.runVoid(allocator, io, .git_untrusted_fetch, .{
            .git_dir = stage_dir,
            .git_args = &.{ "checkout", "--detach", "FETCH_HEAD" },
            .ceiling_dir = stage_ceil,
            .env_lookup = tool_env,
        });
    } else |_| {
        try unshallowAndCheckout(allocator, io, stage_dir, stage_ceil, target_ref, tool_env);
    }
}

fn stageSelection(
    a: Allocator,
    io: std.Io,
    stage_dir: []u8,
    ceil: []const u8,
    url: []const u8,
    ref: []const u8,
    files: []const []u8,
    tool_env: tools.EnvLookup,
) FetchError!Staged {
    try tools.runVoid(a, io, .git_untrusted_meta, .{ .git_args = &.{ "init", "-q", stage_dir }, .ceiling_dir = ceil, .env_lookup = tool_env });
    try tools.runVoid(a, io, .git_untrusted_fetch, .{ .git_dir = stage_dir, .git_args = &.{ "fetch", "--depth=1", "--", url, ref }, .ceiling_dir = ceil, .env_lookup = tool_env });
    try tools.runVoid(a, io, .git_untrusted_meta, .{ .git_dir = stage_dir, .git_args = &.{ "update-ref", "--no-deref", "HEAD", "FETCH_HEAD^{commit}" }, .ceiling_dir = ceil, .env_lookup = tool_env });
    var names_res = try tools.run(a, io, .git_untrusted_meta, .{ .git_dir = stage_dir, .git_args = &.{ "ls-tree", "-z", "--name-only", "HEAD" }, .ceiling_dir = ceil, .env_lookup = tool_env });
    defer names_res.deinit(a);
    var args: std.ArrayList([]const u8) = .empty;
    defer args.deinit(a);
    try args.appendSlice(a, &.{ "--literal-pathspecs", "checkout", "HEAD", "--" });
    for (files) |rel| try args.append(a, rel);
    var it = std.mem.tokenizeScalar(u8, names_res.stdout, 0);
    while (it.next()) |name| {
        if (license.isLicenseFileName(name) or license.isNoticeFileName(name)) try args.append(a, name);
    }
    try tools.runVoid(a, io, .git_untrusted_fetch, .{ .git_dir = stage_dir, .git_args = args.items, .ceiling_dir = ceil, .env_lookup = tool_env });
    return .{ .dir = stage_dir };
}

/// Single entry and exit for all untrusted git dependency fetches (full, subdir sparse/non-sparse,
/// and `files:`). Creates a private staging directory, deletes it on any error, executes the route
/// strategy into staging so HEAD resolves to the fetched commit, and calls `verifyCheckout` once.
fn fetchCheckout(
    allocator: Allocator,
    io: std.Io,
    git_url: []const u8,
    target_ref: []const u8,
    expected: Expected,
    shape: FetchShape,
    dep_name: []const u8,
    staging_parent: []const u8,
    tool_env: tools.EnvLookup,
) FetchError!VerifiedCheckout {
    const cwd = std.Io.Dir.cwd();
    const prefix: []const u8 = switch (shape) {
        .files => "selected",
        .subdir, .full => "git",
    };
    if (shape == .subdir and !manifest.isSafeSubdir(shape.subdir)) {
        return FetchError.InvalidSubdir;
    }

    const stage_dir = try makeUniqueStagingDirIn(allocator, io, staging_parent, prefix, dep_name);
    errdefer allocator.free(stage_dir);
    errdefer cwd.deleteTree(io, stage_dir) catch {};
    const stage_ceil = parentDirOf(stage_dir);

    const staged: Staged = switch (shape) {
        .files => |files| try stageSelection(allocator, io, stage_dir, stage_ceil, git_url, target_ref, files, tool_env),
        .subdir => |subdir| blk_sub: {
            // Prefer blobless sparse-checkout (`--filter=blob:none --no-checkout` + cone mode)
            // for fast monorepo installs; fall back to standard shallow clone if unsupported.
            var sparse_ok = false;
            if (tools.runVoid(allocator, io, .git_untrusted_fetch, .{ .git_args = &.{ "clone", "--depth", "1", "--filter=blob:none", "--no-checkout", "--", git_url, stage_dir }, .ceiling_dir = stage_ceil, .env_lookup = tool_env })) {
                if (tools.runVoid(allocator, io, .git_untrusted_meta, .{ .git_dir = stage_dir, .git_args = &.{ "sparse-checkout", "init", "--cone" }, .ceiling_dir = stage_ceil, .env_lookup = tool_env })) {
                    if (tools.runVoid(allocator, io, .git_untrusted_meta, .{ .git_dir = stage_dir, .git_args = &.{ "sparse-checkout", "set", "--", subdir }, .ceiling_dir = stage_ceil, .env_lookup = tool_env })) {
                        if (std.mem.eql(u8, target_ref, "HEAD")) {
                            if (tools.runVoid(allocator, io, .git_untrusted_fetch, .{ .git_dir = stage_dir, .git_args = &.{ "checkout", "--detach" }, .ceiling_dir = stage_ceil, .env_lookup = tool_env })) {
                                sparse_ok = true;
                            } else |_| {}
                        } else {
                            if (tools.runVoid(allocator, io, .git_untrusted_fetch, .{ .git_dir = stage_dir, .git_args = &.{ "fetch", "--depth", "1", "--filter=blob:none", "origin", "--", target_ref }, .ceiling_dir = stage_ceil, .env_lookup = tool_env })) {
                                if (tools.runVoid(allocator, io, .git_untrusted_fetch, .{ .git_dir = stage_dir, .git_args = &.{ "checkout", "--detach", "FETCH_HEAD" }, .ceiling_dir = stage_ceil, .env_lookup = tool_env })) {
                                    sparse_ok = true;
                                } else |_| {}
                            } else |_| {
                                if (unshallowAndCheckout(allocator, io, stage_dir, stage_ceil, target_ref, tool_env)) {
                                    sparse_ok = true;
                                } else |_| {}
                            }
                        }
                    } else |_| {}
                } else |_| {}
            } else |_| {}

            if (!sparse_ok) {
                cwd.deleteTree(io, stage_dir) catch {};
                try tools.runVoid(allocator, io, .git_untrusted_fetch, .{ .git_args = &.{ "clone", "--depth", "1", "--", git_url, stage_dir }, .ceiling_dir = stage_ceil, .env_lookup = tool_env });
                try fetchAndDetachRef(allocator, io, stage_dir, stage_ceil, target_ref, tool_env);
            }
            break :blk_sub .{ .dir = stage_dir };
        },
        .full => blk_full: {
            try tools.runVoid(allocator, io, .git_untrusted_fetch, .{ .git_args = &.{ "clone", "--depth", "1", "--", git_url, stage_dir }, .ceiling_dir = stage_ceil, .env_lookup = tool_env });
            try fetchAndDetachRef(allocator, io, stage_dir, stage_ceil, target_ref, tool_env);
            break :blk_full .{ .dir = stage_dir };
        },
    };

    return try verifyCheckout(allocator, io, staged, expected, target_ref, tool_env);
}

fn extractCheckoutSubdir(
    allocator: Allocator,
    io: std.Io,
    verified: VerifiedCheckout,
    subdir: []const u8,
    install_rel: []const u8,
    dep_name: []const u8,
) FetchError![64]u8 {
    return extractSubdirClean(allocator, io, verified.dir, subdir, install_rel, dep_name);
}

fn copyCheckoutSelection(
    allocator: Allocator,
    io: std.Io,
    verified: VerifiedCheckout,
    install_rel: []const u8,
    paths: []const []u8,
) FetchError!void {
    return copySelection(allocator, io, verified.dir, install_rel, paths);
}

fn moveCheckoutInto(
    allocator: Allocator,
    io: std.Io,
    verified: *VerifiedCheckout,
    install_rel: []const u8,
) FetchError!void {
    const cwd = std.Io.Dir.cwd();
    if (std.mem.lastIndexOfScalar(u8, install_rel, '/')) |slash| {
        cwd.createDirPath(io, install_rel[0..slash]) catch return FetchError.IoFailed;
    }
    cwd.deleteTree(io, install_rel) catch {};
    const src_z = try allocator.dupeSentinel(u8, verified.dir, 0);
    defer allocator.free(src_z);
    const dst_z = try allocator.dupeSentinel(u8, install_rel, 0);
    defer allocator.free(dst_z);
    if (c_sys.rename(src_z.ptr, dst_z.ptr) != 0) return FetchError.IoFailed;
    verified.moved = true;
}

// Local and Git manifests select literal source paths. Keep the selected paths
// relative to the root so includes still work. No command from upstream runs.
fn copySelection(a: Allocator, io: std.Io, src: []const u8, dst: []const u8, paths: []const []u8) FetchError!void {
    const cwd = std.Io.Dir.cwd();
    cwd.deleteTree(io, dst) catch return FetchError.IoFailed;
    cwd.createDirPath(io, dst) catch return FetchError.IoFailed;
    for (paths) |rel| {
        patcher.validateTargetContained(a, src, rel) catch return FetchError.PathEscape;
        const from = try childPath(a, src, rel);
        defer a.free(from);
        const kind = lstatFileTypeZ(from.ptr) orelse return FetchError.SubdirNotFound;
        if (kind != std.c.S.IFDIR and kind != std.c.S.IFREG) return FetchError.PathEscape;
        const to = try childPath(a, dst, rel);
        defer a.free(to);
        const parent = to[0..std.mem.lastIndexOfScalar(u8, to, '/').?];
        cwd.createDirPath(io, parent) catch return FetchError.IoFailed;
        try tools.runVoid(a, io, .copy_fs, .{
            .copy_mode = .recursive_no_deref,
            .copy_src = from,
            .copy_dst = to,
        });
    }
    license.preserveMonorepoAttribution(a, io, src, dst) catch return FetchError.IoFailed;
}

/// Installs one dependency into `.quickpack/<kind>/<name>` and returns its `LockEntry`.
pub fn installDep(
    allocator: Allocator,
    io: std.Io,
    dep: *const manifest.DepSpec,
    active_endpoint: []const u8,
) FetchError!manifest.LockEntry {
    return installDepWithOptions(allocator, io, dep, active_endpoint, .{});
}

/// Installs one dependency into `<store_root>/<kind>/<name>` with optional lockfile pinning / update controls.
/// Enforces path/argument safety, containment + paranoid security scan, and verifies `dep.sha256`
/// BEFORE executing any build command or wiring plugins.
/// Single owner for direct (unlocked) dependency pin enforcement (R24).
/// A dependency is pinned ONLY by an immutable identifier:
/// - `.github`, `.git`, `.hf`: full commit SHA (40 or 64 hex) in `rev` (no missing rev, branch, tag, or SemVer range).
///   Branches, tags, and SemVer ranges are resolution inputs only (`qpk lock`).
/// - `.url`: 64-hex publisher SHA-256 in `sha256`.
/// - `.path`: local path dependency.
pub fn requireContentPin(dep: *const manifest.DepSpec) FetchError!void {
    switch (dep.source) {
        .path => return,
        .url => {
            const expected = dep.sha256 orelse "";
            if (!manifest.validDigest(expected)) {
                std.debug.print("qpk: direct download '{s}' requires a 64-digit publisher SHA-256 via --sha256 or #sha256=\n", .{dep.name});
                return FetchError.HashMismatch;
            }
        },
        .hf => {
            if (dep.sha256) |s| {
                if (!manifest.validContentPin(s)) {
                    std.debug.print("qpk: Hugging Face dependency '{s}' has invalid sha256 '{s}' (expected 64-digit SHA-256)\n", .{ dep.name, s });
                    return FetchError.HashMismatch;
                }
            }
            if (dep.rev) |r| {
                if (manifest.isFullCommitSha(r)) return;
                std.debug.print("qpk: Hugging Face dependency '{s}' uses moving ref '{s}'; pin a full commit SHA or run `qpk lock`\n", .{ dep.name, r });
                return FetchError.UnpinnedDependency;
            }
            std.debug.print("qpk: Hugging Face dependency '{s}' has no commit SHA pin; pin a full commit SHA or run `qpk lock`\n", .{dep.name});
            return FetchError.UnpinnedDependency;
        },
        .github, .git => {
            if (dep.sha256) |s| {
                if (!manifest.validContentPin(s)) {
                    std.debug.print("qpk: git dependency '{s}' has invalid sha256 '{s}' (expected 64-digit SHA-256)\n", .{ dep.name, s });
                    return FetchError.HashMismatch;
                }
            }
            if (dep.version) |vr| {
                std.debug.print("qpk: dependency '{s}' uses SemVer range '{s}' without a lock pin; run `qpk lock` first\n", .{ dep.name, vr });
                return FetchError.UnpinnedDependency;
            }
            if (dep.rev) |r| {
                if (manifest.isFullCommitSha(r)) return;
                std.debug.print("qpk: dependency '{s}' uses moving ref '{s}' without a lock pin; pin a full commit SHA or run `qpk lock`\n", .{ dep.name, r });
                return FetchError.UnpinnedDependency;
            }
            std.debug.print("qpk: dependency '{s}' has no commit SHA pin; pin a full commit SHA or run `qpk lock`\n", .{dep.name});
            return FetchError.UnpinnedDependency;
        },
    }
}

pub fn isBoundedVersionRange(allocator: Allocator, expr: []const u8) bool {
    var r = semver.Range.parse(allocator, expr) catch return false;
    defer r.deinit(allocator);
    if (r.sets.items.len == 0) return false;
    for (r.sets.items) |set| {
        var has_upper = false;
        for (set.comps.items) |c| switch (c.op) {
            .lt, .lte, .eq => has_upper = true,
            else => {},
        };
        if (!has_upper) return false;
    }
    return true;
}

/// Single-owner release input rule (Option 1), built directly on `requireContentPin`.
/// Differs from `requireContentPin` in three ways only:
/// 1. `.path` is refused.
/// 2. On `.github`/`.git`, a bounded `semver.Range` in `version` is accepted (unless `rev` is also set).
/// 3. A ref filled in by default (`ref_from_default`, e.g. `backend:metal`) is refused.
/// Never inspects `url` or `repo` text.
pub fn releaseInputError(allocator: Allocator, dep: *const manifest.DepSpec) ?[]const u8 {
    if (dep.source == .path) return "local path dependency is not allowed in a released manifest";
    if (dep.version != null and dep.rev != null) return "dependency cannot set both version and rev";
    if (dep.source == .github or dep.source == .git) {
        if (dep.sha256) |s| {
            if (!manifest.validContentPin(s)) return "dependency has invalid sha256 pin";
        }
        if (dep.version) |v| {
            return if (isBoundedVersionRange(allocator, v)) null else "dependency version range must have an upper bound";
        }
        if (dep.ref_from_default) return "dependency uses a default ref filled in by qpk; specify an explicit bounded version or full commit SHA";
    }
    requireContentPin(dep) catch |err| switch (err) {
        FetchError.HashMismatch => return "dependency has missing or invalid sha256 digest",
        else => return "dependency must pin a full commit SHA or bounded SemVer version",
    };
    return null;
}

/// Validates a package-local lockfile during `qpk publish`:
/// 1. Every lock entry passes `manifest.validateLockedPin`.
/// 2. Every lock entry with a manifest dependency of the same name passes
///    `canHonorPinnedLock` / `canHonorPinnedHfLock` / exact URL match.
/// 3. Every manifest dependency without an `endpoints:` list has a lock entry.
pub fn validatePublishLock(
    allocator: Allocator,
    m: *const manifest.Manifest,
    lf: *const manifest.Lockfile,
) FetchError!void {
    for (lf.entries.items) |*entry| {
        _ = manifest.validateLockedPin(entry) catch return FetchError.UnpinnedDependency;
    }
    for (lf.entries.items) |*entry| {
        const dep: *const manifest.DepSpec = blk_d: {
            for (m.deps.items) |*d| {
                if (std.mem.eql(u8, d.name, entry.name)) break :blk_d d;
            }
            continue;
        };
        if (entry.kind != dep.kind) {
            std.debug.print("qpk publish: lock entry '{s}' kind does not match manifest dependency\n", .{entry.name});
            return FetchError.UnpinnedDependency;
        }
        switch (dep.source) {
            .github, .git => {
                const git_url = try depCloneUrlAlloc(allocator, dep);
                defer allocator.free(git_url);
                if (!canHonorPinnedLock(allocator, dep, git_url, entry)) {
                    std.debug.print("qpk publish: lock entry '{s}' does not match manifest dependency\n", .{entry.name});
                    return FetchError.UnpinnedDependency;
                }
            },
            .hf => {
                const repo = dep.repo orelse return FetchError.MissingSourceField;
                if (!canHonorPinnedHfLock(allocator, dep, repo, entry)) {
                    std.debug.print("qpk publish: lock entry '{s}' does not match manifest Hugging Face dependency\n", .{entry.name});
                    return FetchError.UnpinnedDependency;
                }
            },
            .url => {
                if (entry.source != .url) return FetchError.UnpinnedDependency;
                const want_url = dep.url orelse return FetchError.MissingSourceField;
                if (!std.mem.eql(u8, entry.resolved, want_url)) return FetchError.UnpinnedDependency;
            },
            .path => return FetchError.UnpinnedDependency,
        }
    }
    for (m.deps.items) |*dep| {
        if (dep.endpoints.items.len > 0) continue;
        if (lf.findEntry(dep.name) == null) {
            std.debug.print("qpk publish: lockfile is missing entry for required dependency '{s}'\n", .{dep.name});
            return FetchError.UnpinnedDependency;
        }
    }
}

fn validateOptionalSha256Pin(dep: *const manifest.DepSpec) FetchError!void {
    if (dep.source == .url) return requireContentPin(dep);
    if (dep.sha256) |s| {
        if (!manifest.validContentPin(s)) {
            std.debug.print("qpk: dependency '{s}' has invalid sha256 '{s}' (expected 64-digit SHA-256)\n", .{ dep.name, s });
            return FetchError.HashMismatch;
        }
    }
}

pub fn installDepWithOptions(
    allocator: Allocator,
    io: std.Io,
    dep: *const manifest.DepSpec,
    active_endpoint: []const u8,
    options: InstallOptions,
) FetchError!manifest.LockEntry {
    if (!manifest.isSafeName(dep.name)) return FetchError.MissingSourceField;
    if (dep.subdir) |sd| {
        if (!manifest.isSafeSubdir(sd)) return FetchError.InvalidSubdir;
    }

    if (dep.files.items.len != 0 and (dep.source == .path or dep.source == .git or dep.source == .github)) {
        if (dep.subdir != null) return FetchError.InvalidSubdir;
        for (dep.files.items, 0..) |rel, i| {
            if (!manifest.isSafeSubdir(rel)) return FetchError.PathEscape;
            for (dep.files.items[0..i]) |prev| {
                if (std.mem.eql(u8, prev, rel) or isStrictlyInside(prev, rel) or isStrictlyInside(rel, prev))
                    return FetchError.InvalidSubdir;
            }
        }
    }
    try validateOptionalSha256Pin(dep);
    // In non-resolution mode (install, build, frozen replay), an existing locked entry MUST
    // satisfy the single lock-pin owner (full commit SHA + sha256-tree-v2). Never fall back
    // to a manifest ref like `rev: main` after lock time.
    if (!options.allow_update and !options.allow_resolution) {
        if (options.pinned_lock) |pin| {
            _ = try manifest.validateLockedPin(pin);
        }
    }

    const cwd = std.Io.Dir.cwd();
    const store_root = std.mem.trimEnd(u8, options.store_root, "/");
    if (store_root.len == 0) return FetchError.IoFailed;

    // Writer path under the caller's store root (stage under the writer lock, or a test fixture).
    const install_rel = try store.packagePath(allocator, store_root, dep.kind, options.store_name orelse dep.name);
    defer allocator.free(install_rel);

    const parent_dir = try store.kindPath(allocator, store_root, dep.kind);
    defer allocator.free(parent_dir);
    const backends_dir = try store.flatPath(allocator, store_root, .backends);
    defer allocator.free(backends_dir);
    const plugins_dir = try store.flatPath(allocator, store_root, .plugins);
    defer allocator.free(plugins_dir);
    const bin_dir = try store.storeSubPath(allocator, store_root, "bin");
    defer allocator.free(bin_dir);
    const staging_parent = try store.storeSubPath(allocator, store_root, ".staging");
    defer allocator.free(staging_parent);
    defer pruneEmptyDir(allocator, staging_parent);

    cwd.createDirPath(io, parent_dir) catch return FetchError.IoFailed;
    cwd.createDirPath(io, backends_dir) catch return FetchError.IoFailed;
    cwd.createDirPath(io, plugins_dir) catch return FetchError.IoFailed;
    cwd.createDirPath(io, bin_dir) catch return FetchError.IoFailed;

    var resolved: ?[]u8 = null;
    errdefer if (resolved) |r| allocator.free(r);
    var resolved_version: ?[]u8 = null;
    errdefer if (resolved_version) |v| allocator.free(v);
    var resolved_commit: ?[]u8 = null;
    errdefer if (resolved_commit) |c| allocator.free(c);

    var url_dest_file: ?[]u8 = null;
    defer if (url_dest_file) |df| allocator.free(df);
    var computed_pre_digest: ?[64]u8 = null;

    // Clean up partially downloaded or hash-mismatched installs on any error.
    errdefer cwd.deleteTree(io, install_rel) catch {};

    switch (dep.source) {
        .path => {
            const src_p = dep.path orelse return FetchError.MissingSourceField;
            if (src_p.len == 0 or src_p[0] == '-') return FetchError.MissingSourceField;
            if (manifest.hasGitMetadataSegment(src_p)) {
                std.debug.print("qpk: refusing path dependency '{s}' ('{s}'): git metadata path is not allowed\n", .{ dep.name, src_p });
                return FetchError.GitMetadataPath;
            }
            const src_z = try allocator.dupeSentinel(u8, src_p, 0);
            defer allocator.free(src_z);
            const kind = lstatFileTypeZ(src_z.ptr) orelse {
                std.debug.print("qpk: local dependency '{s}' not found or inaccessible at '{s}'\n", .{ dep.name, src_p });
                return FetchError.MissingSourceField;
            };
            const source_real = try realpathAlloc(allocator, src_p);
            defer allocator.free(source_real);
            if (manifest.hasGitMetadataSegment(source_real)) {
                std.debug.print("qpk: refusing path dependency '{s}' ('{s}'): resolved target is git metadata\n", .{ dep.name, src_p });
                return FetchError.GitMetadataPath;
            }
            if (dep.files.items.len > 0) {
                try copySelection(allocator, io, src_p, install_rel, dep.files.items);
                resolved = try std.fmt.allocPrint(allocator, "path:{s}", .{src_p});
            } else if (dep.subdir) |subdir| {
                computed_pre_digest = try extractSubdirClean(allocator, io, src_p, subdir, install_rel, dep.name);
                resolved = try std.fmt.allocPrint(allocator, "path:{s}//{s}", .{ src_p, subdir });
            } else {
                const parent_real = try realpathAlloc(allocator, parent_dir);
                defer allocator.free(parent_real);
                if (std.mem.eql(u8, source_real, parent_real) or isStrictlyInside(parent_real, source_real)) return FetchError.PathEscape;
                cwd.deleteTree(io, install_rel) catch return FetchError.IoFailed;
                if (kind == std.c.S.IFREG) {
                    cwd.createDirPath(io, install_rel) catch return FetchError.IoFailed;
                    const dest = try childPath(allocator, install_rel, std.fs.path.basename(src_p));
                    defer allocator.free(dest);
                    try tools.runVoid(allocator, io, .copy_fs, .{
                        .copy_mode = .no_deref,
                        .copy_src = src_p,
                        .copy_dst = dest,
                    });
                    url_dest_file = try allocator.dupe(u8, dest);
                } else if (kind == std.c.S.IFDIR) {
                    try tools.runVoid(allocator, io, .copy_fs, .{
                        .copy_mode = .recursive_no_deref,
                        .copy_src = src_p,
                        .copy_dst = install_rel,
                    });
                } else return FetchError.PathEscape;
                resolved = try std.fmt.allocPrint(allocator, "path:{s}", .{src_p});
            }
        },
        .url => {
            const expected = dep.sha256.?;
            const url = dep.url orelse return FetchError.MissingSourceField;
            if (!manifest.isSafeGitUrl(url)) {
                return FetchError.MissingSourceField;
            }
            _ = tools.classifyCurlUrl(url) catch |err| {
                std.debug.print("qpk: refusing non-HTTPS url dependency '{s}': {s} (only https:// URLs are allowed)\n", .{ dep.name, url });
                return err;
            };
            const url_no_q = if (std.mem.indexOfAny(u8, url, "?#")) |q| url[0..q] else url;
            const raw_base = if (std.mem.lastIndexOfScalar(u8, url_no_q, '/')) |i| url_no_q[i + 1 ..] else "asset.bin";
            const base_name = if (manifest.isSafeName(raw_base)) raw_base else "asset.bin";

            if (dep.subdir) |subdir| {
                if (detectArchiveKind(base_name) == null) return FetchError.UnsupportedArchive;
                const dl_stage = try makeUniqueStagingDirIn(allocator, io, staging_parent, "url", dep.name);
                defer allocator.free(dl_stage);
                defer cwd.deleteTree(io, dl_stage) catch {};

                const archive_file = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dl_stage, base_name });
                defer allocator.free(archive_file);
                try downloadVerified(allocator, io, url, archive_file, expected, options.tool_env);
                computed_pre_digest = try extractArchiveSubdirInStagingWithLimits(allocator, io, archive_file, subdir, install_rel, dep.name, staging_parent, archiveLimitsFor(dep));
                resolved = try std.fmt.allocPrint(allocator, "{s}//{s}", .{ url, subdir });
            } else {
                cwd.deleteTree(io, install_rel) catch {};
                cwd.createDirPath(io, install_rel) catch return FetchError.IoFailed;
                const dest_file = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ install_rel, base_name });
                url_dest_file = dest_file;
                try downloadVerified(allocator, io, url, dest_file, expected, options.tool_env);
                resolved = try allocator.dupe(u8, url);
            }
        },
        .github, .git => {
            const git_url = try depCloneUrlAlloc(allocator, dep);
            defer allocator.free(git_url);

            var target_ref_owned: ?[]u8 = null;
            defer if (target_ref_owned) |tr| allocator.free(tr);
            var target_ref: []const u8 = undefined;
            var expected: Expected = undefined;

            if (dep.version) |ver_range| {
                // Honor pinned lockfile when still satisfying the manifest range
                // (and no extra diamond intersection constraints are requested), unless `allow_update` (`qpk update`).
                if (!options.allow_update and options.extra_version_ranges.len == 0 and options.pinned_lock != null and
                    canHonorPinnedLock(allocator, dep, git_url, options.pinned_lock.?))
                {
                    const pin = options.pinned_lock.?;
                    target_ref = pin.commit.?;
                    expected = try Expected.parse(pin.commit.?);
                    resolved_version = try allocator.dupe(u8, pin.version.?);
                    std.debug.print("qpk: using locked {s}@{s} ({s})\n", .{
                        dep.name,
                        pin.version.?,
                        pin.commit.?[0..@min(pin.commit.?.len, 12)],
                    });
                } else {
                    if (options.expected_fingerprint != null or !options.allow_resolution) {
                        try requireContentPin(dep);
                    }
                    var scope_buf: [2][]const u8 = undefined;
                    var scope_len: usize = 0;
                    scope_buf[scope_len] = dep.name;
                    scope_len += 1;
                    if (dep.subdir) |sd| {
                        const sub_base = if (std.mem.lastIndexOfScalar(u8, sd, '/')) |idx| sd[idx + 1 ..] else sd;
                        if (sub_base.len > 0 and !std.mem.eql(u8, sub_base, dep.name)) {
                            scope_buf[scope_len] = sub_base;
                            scope_len += 1;
                        }
                    }

                    var all_ranges: std.ArrayListUnmanaged([]const u8) = .empty;
                    defer all_ranges.deinit(allocator);
                    try all_ranges.append(allocator, ver_range);
                    for (options.extra_version_ranges) |er| {
                        try all_ranges.append(allocator, er);
                    }

                    var ls_owned: ?[]u8 = null;
                    defer if (ls_owned) |buf| allocator.free(buf);
                    const ls_out: []const u8 = if (options.git_listings) |cache|
                        try cache.getOrFetch(allocator, io, git_url, options.tool_env)
                    else blk_ls: {
                        ls_owned = try GitListingCache.fetchListing(allocator, io, git_url, options.tool_env);
                        break :blk_ls ls_owned.?;
                    };

                    var match_opt = semver.selectSharedTag(
                        allocator,
                        ls_out,
                        all_ranges.items,
                        scope_buf[0..scope_len],
                        options.peer_ranges,
                    ) catch |err| switch (err) {
                        error.OutOfMemory => return FetchError.OutOfMemory,
                        else => return FetchError.InvalidVersion,
                    };
                    if (match_opt) |*m_tag| {
                        defer m_tag.deinit(allocator);
                        target_ref_owned = try std.fmt.allocPrint(allocator, "refs/tags/{s}", .{m_tag.tag});
                        target_ref = target_ref_owned.?;
                        expected = try Expected.parse(m_tag.commit_sha);
                        resolved_version = try allocator.dupe(u8, m_tag.version);
                        std.debug.print("qpk: resolved {s} ({s}) -> tag '{s}' (v{s})\n", .{
                            dep.name,
                            ver_range,
                            m_tag.tag,
                            m_tag.version,
                        });
                    } else {
                        std.debug.print("qpk: no git tag in '{s}' satisfies SemVer range '{s}' for '{s}'\n", .{
                            git_url,
                            ver_range,
                            dep.name,
                        });
                        return FetchError.VersionResolutionFailed;
                    }
                }
            } else {
                const honored_pin: ?*const manifest.LockEntry = if (!options.allow_update) blk_pin: {
                    if (options.pinned_lock) |pin| {
                        if (canHonorPinnedLock(allocator, dep, git_url, pin)) break :blk_pin pin;
                    }
                    break :blk_pin null;
                } else null;

                if (honored_pin) |pin| {
                    target_ref = pin.commit.?;
                    expected = try Expected.parse(pin.commit.?);
                } else {
                    if (options.expected_fingerprint != null or !options.allow_resolution) {
                        try requireContentPin(dep);
                    }
                    const requested_ref = dep.rev orelse "HEAD";
                    if (requested_ref.len == 0 or requested_ref[0] == '-') return FetchError.MissingSourceField;
                    if (manifest.isFullCommitSha(requested_ref)) {
                        target_ref = requested_ref;
                        expected = try Expected.parse(requested_ref);
                    } else {
                        var ls_owned: ?[]u8 = null;
                        defer if (ls_owned) |buf| allocator.free(buf);
                        const ls_out: []const u8 = if (options.git_listings) |cache|
                            try cache.getOrFetch(allocator, io, git_url, options.tool_env)
                        else blk_ls: {
                            ls_owned = try GitListingCache.fetchListing(allocator, io, git_url, options.tool_env);
                            break :blk_ls ls_owned.?;
                        };
                        const resolved_ref = try resolveGitRefFromListing(allocator, ls_out, requested_ref, dep.name, git_url);
                        target_ref_owned = resolved_ref.ref;
                        target_ref = target_ref_owned.?;
                        expected = resolved_ref.expected;
                    }
                }
            }

            if (target_ref.len == 0 or target_ref[0] == '-') return FetchError.MissingSourceField;

            var verified = try fetchCheckout(
                allocator,
                io,
                git_url,
                target_ref,
                expected,
                if (dep.files.items.len > 0)
                    .{ .files = dep.files.items }
                else if (dep.subdir) |sd|
                    .{ .subdir = sd }
                else
                    .full,
                dep.name,
                staging_parent,
                options.tool_env,
            );
            defer verified.deinit(allocator, io);

            if (dep.files.items.len > 0) {
                try copyCheckoutSelection(allocator, io, verified, install_rel, dep.files.items);
            } else if (dep.subdir) |sd| {
                computed_pre_digest = try extractCheckoutSubdir(allocator, io, verified, sd, install_rel, dep.name);
            } else {
                try moveCheckoutInto(allocator, io, &verified, install_rel);
            }
            resolved_commit = try allocator.dupe(u8, verified.commit);

            if (dep.subdir) |sd| {
                resolved = try std.fmt.allocPrint(allocator, "git+{s}//{s}@{s}", .{ git_url, sd, resolved_commit.? });
            } else {
                resolved = try std.fmt.allocPrint(allocator, "git+{s}@{s}", .{ git_url, resolved_commit.? });
            }
        },
        .hf => {
            const repo = dep.repo orelse return FetchError.MissingSourceField;
            const requested_rev = dep.rev orelse "main";
            if (!manifest.isSafeRelPath(repo) or requested_rev.len == 0 or requested_rev[0] == '-' or std.mem.indexOfAny(u8, requested_rev, "?# \t\r\n") != null) {
                return FetchError.MissingSourceField;
            }
            const hf_base = std.mem.trimEnd(u8, options.hf_api_base, "/");
            var hf_rev_owned: ?[]u8 = null;
            defer if (hf_rev_owned) |r| allocator.free(r);
            var rev: []const u8 = requested_rev;
            var honored_pin = false;
            if (!options.allow_update) {
                if (options.pinned_lock) |pin| {
                    if (canHonorPinnedHfLock(allocator, dep, repo, pin)) {
                        rev = pin.commit.?;
                        honored_pin = true;
                    }
                }
            }
            if (!honored_pin and (options.expected_fingerprint != null or !options.allow_resolution)) {
                try requireContentPin(dep);
            }

            // In resolution mode (`qpk lock`), resolve a moving ref once to its 40-hex commit SHA.
            if (!manifest.isFullCommitSha(rev)) {
                const rev_url = try std.fmt.allocPrint(allocator, "{s}/api/models/{s}/revision/{s}", .{ hf_base, repo, rev });
                defer allocator.free(rev_url);
                var rev_res = try tools.run(allocator, io, .hf_api, .{
                    .url = rev_url,
                    .env_lookup = options.tool_env,
                });
                defer rev_res.deinit(allocator);
                var rev_parsed = std.json.parseFromSlice(std.json.Value, allocator, rev_res.stdout, .{}) catch return FetchError.IoFailed;
                defer rev_parsed.deinit();
                if (rev_parsed.value != .object) return FetchError.UnpinnedDependency;
                const sha_val = rev_parsed.value.object.get("sha") orelse return FetchError.UnpinnedDependency;
                if (sha_val != .string or !manifest.isFullCommitSha(sha_val.string)) return FetchError.UnpinnedDependency;
                hf_rev_owned = try allocator.dupe(u8, sha_val.string);
                rev = hf_rev_owned.?;
            }

            cwd.deleteTree(io, install_rel) catch {};
            cwd.createDirPath(io, install_rel) catch return FetchError.IoFailed;

            // Query Hugging Face recursive tree API for the file list at the immutable commit `rev`.
            const api_url = try std.fmt.allocPrint(allocator, "{s}/api/models/{s}/tree/{s}?recursive=true", .{ hf_base, repo, rev });
            defer allocator.free(api_url);

            var tree_res = try tools.run(allocator, io, .hf_api, .{
                .url = api_url,
                .env_lookup = options.tool_env,
            });
            defer tree_res.deinit(allocator);

            var parsed = std.json.parseFromSlice(std.json.Value, allocator, tree_res.stdout, .{}) catch return FetchError.IoFailed;
            defer parsed.deinit();
            if (parsed.value != .array) return FetchError.IoFailed;

            const subdir_prefix = if (dep.subdir) |sd|
                try std.fmt.allocPrint(allocator, "{s}/", .{sd})
            else
                null;
            defer if (subdir_prefix) |sp| allocator.free(sp);

            var matched_files: usize = 0;
            for (parsed.value.array.items) |item| {
                if (item != .object) continue;
                const typ = item.object.get("type") orelse continue;
                if (typ != .string or !std.mem.eql(u8, typ.string, "file")) continue;
                const p_val = item.object.get("path") orelse continue;
                if (p_val != .string) continue;
                const fpath = p_val.string;
                if (!manifest.isSafeRelPath(fpath)) return FetchError.IoFailed;

                const rel_dest = if (subdir_prefix) |sp| blk_sub: {
                    if (!std.mem.startsWith(u8, fpath, sp)) continue;
                    const trimmed = fpath[sp.len..];
                    if (!manifest.isSafeRelPath(trimmed)) return FetchError.PathEscape;
                    break :blk_sub trimmed;
                } else fpath;

                if (!matchesAnyPattern(dep.files.items, rel_dest)) continue;
                matched_files += 1;

                const max_filesize: ?u64 = blk_sz: {
                    if (item.object.get("size")) |sz| {
                        if (sz == .integer and sz.integer >= 0) break :blk_sz @intCast(sz.integer);
                    }
                    if (item.object.get("lfs")) |lv| {
                        if (lv == .object) {
                            if (lv.object.get("size")) |lsz| {
                                if (lsz == .integer and lsz.integer >= 0) break :blk_sz @intCast(lsz.integer);
                            }
                        }
                    }
                    break :blk_sz null;
                };

                const dl_url = try std.fmt.allocPrint(allocator, "{s}/{s}/resolve/{s}/{s}", .{ hf_base, repo, rev, fpath });
                defer allocator.free(dl_url);
                const out_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ install_rel, rel_dest });
                defer allocator.free(out_path);
                if (std.mem.lastIndexOfScalar(u8, out_path, '/')) |slash| {
                    cwd.createDirPath(io, out_path[0..slash]) catch return FetchError.IoFailed;
                }
                try tools.runVoid(allocator, io, .hf_download, .{
                    .url = dl_url,
                    .out_path = out_path,
                    .max_filesize = max_filesize,
                    .env_lookup = options.tool_env,
                });

                if (item.object.get("lfs")) |lfs_val| {
                    if (lfs_val != .null) {
                        if (lfs_val != .object) {
                            std.debug.print("qpk: Hugging Face LFS metadata malformed for '{s}' ({s})\n", .{ dep.name, rel_dest });
                            return FetchError.HashMismatch;
                        }
                        const oid_val = lfs_val.object.get("oid") orelse {
                            std.debug.print("qpk: Hugging Face LFS entry missing oid for '{s}' ({s})\n", .{ dep.name, rel_dest });
                            return FetchError.HashMismatch;
                        };
                        if (oid_val != .string or !manifest.validDigest(oid_val.string)) {
                            std.debug.print("qpk: Hugging Face LFS entry has invalid oid for '{s}' ({s})\n", .{ dep.name, rel_dest });
                            return FetchError.HashMismatch;
                        }
                        const got_file = try sha256File(allocator, out_path);
                        if (!std.ascii.eqlIgnoreCase(oid_val.string, &got_file)) {
                            std.debug.print("qpk: Hugging Face LFS SHA-256 mismatch for '{s}' ({s}): expected {s}, got {s}\n", .{ dep.name, rel_dest, oid_val.string, got_file });
                            return FetchError.HashMismatch;
                        }
                    }
                }
            }
            if (matched_files == 0) {
                return if (dep.subdir != null) FetchError.SubdirNotFound else FetchError.IoFailed;
            }
            resolved_commit = try allocator.dupe(u8, rev);
            if (dep.subdir) |sd| {
                resolved = try std.fmt.allocPrint(allocator, "hf://{s}//{s}@{s}", .{ repo, sd, rev });
            } else {
                resolved = try std.fmt.allocPrint(allocator, "hf://{s}@{s}", .{ repo, rev });
            }
        },
    }

    // Invariant I1 point (b): strip any git metadata at any depth BEFORE scan and hash.
    try admitTree(allocator, install_rel);
    const real_install = try realpathAlloc(allocator, install_rel);
    defer allocator.free(real_install);
    try checkNoEscapingSymlinksRec(allocator, install_rel, real_install, 0);
    try runParanoidScan(allocator, install_rel, dep.name);

    // Verify SHA-256 BEFORE executing any `build_cmd` or wiring `.dylib`/`.so` plugins!
    // URL downloads have already been checked against their raw bytes.
    const pre_digest = computed_pre_digest orelse try sha256Path(allocator, install_rel);
    if (dep.sha256) |expected| {
        const expected_hex = if (std.mem.startsWith(u8, expected, manifest.TREE_DIGEST_PREFIX))
            expected[manifest.TREE_DIGEST_PREFIX.len..]
        else
            expected;
        var matched = dep.source == .url or std.ascii.eqlIgnoreCase(expected_hex, &pre_digest);
        if (!matched) {
            if (url_dest_file) |df| {
                const file_digest = try sha256File(allocator, df);
                if (std.ascii.eqlIgnoreCase(expected_hex, &file_digest)) matched = true;
            }
        }
        if (!matched) {
            std.debug.print("qpk: SHA-256 mismatch for '{s}': expected {s}, got {s}\n", .{ dep.name, expected, pre_digest });
            return FetchError.HashMismatch;
        }
    }

    // Apply deterministic dependency patches (`.patch` unified diffs or `replace:` file overlays)
    // BEFORE license check, adapter synthesis, and build. Each patch file is paranoid-scanned BEFORE
    // applying, and the patched directory is re-scanned + license-checked AFTER applying!
    var applied_patches: std.ArrayListUnmanaged(manifest.LockedPatch) = .empty;
    errdefer {
        for (applied_patches.items) |*lp| lp.deinit(allocator);
        applied_patches.deinit(allocator);
    }
    if (dep.patches.items.len > 0) {
        for (dep.patches.items) |*pref| {
            const p_sha = patcher.applyPatchRef(allocator, io, install_rel, pref, dep.name) catch |err| switch (err) {
                patcher.PatchError.OutOfMemory => return FetchError.OutOfMemory,
                patcher.PatchError.PatchTargetEscape => return FetchError.PathEscape,
                patcher.PatchError.PatchSecurityScanFailed => return FetchError.SecurityScanFailed,
                else => return FetchError.PatchFailed,
            };
            const p_path_dup = try allocator.dupe(u8, pref.path);
            errdefer allocator.free(p_path_dup);
            const p_sha_dup = try allocator.dupe(u8, &p_sha);
            errdefer allocator.free(p_sha_dup);
            try applied_patches.append(allocator, .{ .path = p_path_dup, .sha256 = p_sha_dup });
        }
        // Re-run paranoid scan on the patched dependency directory!
        try runParanoidScan(allocator, install_rel, dep.name);
    }

    // Package Adapter Layer (Tier 1 native -> Tier 2 explicit overlay/recipe -> Tier 3 auto-detection).
    // Runs AFTER paranoid security scan and pre-build SHA-256 verification; the mandatory license
    // compliance check runs on the post-adapter tree below, BEFORE any build!
    var loaded_recipe_overlay: ?adapter.AdapterOverlay = null;
    defer if (loaded_recipe_overlay) |*ov| ov.deinit(allocator);
    const overlay_ptr: ?*const adapter.AdapterOverlay = if (dep.adapter_overlay) |*ov|
        ov
    else if (dep.adapter_recipe) |recipe_path| blk_rec: {
        loaded_recipe_overlay = adapter.AdapterOverlay.loadRecipeFile(allocator, io, recipe_path) catch |err| switch (err) {
            error.OutOfMemory => return FetchError.OutOfMemory,
            error.GitMetadataPath => return FetchError.GitMetadataPath,
            else => return FetchError.InvalidAdapter,
        };
        break :blk_rec &loaded_recipe_overlay.?;
    } else null;

    var adapted = adapter.detectAndSynthesize(
        allocator,
        io,
        install_rel,
        dep.name,
        dep.kind,
        overlay_ptr,
    ) catch |err| switch (err) {
        error.OutOfMemory => return FetchError.OutOfMemory,
        else => return FetchError.InvalidAdapter,
    };
    defer adapted.deinit(allocator);

    // If the overlay specifies a local ABI shim file, open no-follow at every segment via
    // `fsopen`, refuse git metadata segments, paranoid-scan, and write the opened bytes.
    var wrote_adapter_files = false;
    if (adapted.shim) |shim_src| {
        if (!manifest.isSafeRelPath(shim_src)) return FetchError.InvalidAdapter;
        if (manifest.hasGitMetadataSegment(shim_src)) {
            std.debug.print("qpk: refusing adapter shim '{s}' for '{s}': git metadata path is not allowed\n", .{ shim_src, dep.name });
            return FetchError.GitMetadataPath;
        }
        var shim_file = fsopen.openFile(allocator, fsopen.CWD, shim_src, .{
            .source = .field,
            .max_bytes = 4 * 1024 * 1024,
        }) catch |err| return switch (err) {
            fsopen.Error.OutOfMemory => FetchError.OutOfMemory,
            fsopen.Error.NotFound => FetchError.InvalidAdapter,
            fsopen.Error.IsSymlink, fsopen.Error.NotDir, fsopen.Error.PathEscape, fsopen.Error.NotRegular, fsopen.Error.Changed => FetchError.PathEscape,
            else => FetchError.IoFailed,
        };
        defer shim_file.close();
        const shim_bytes = fsopen.readFdAlloc(allocator, shim_file.fd, 4 * 1024 * 1024) catch |err| return switch (err) {
            fsopen.Error.OutOfMemory => FetchError.OutOfMemory,
            else => FetchError.IoFailed,
        };
        defer allocator.free(shim_bytes);
        try runParanoidScan(allocator, shim_src, dep.name);

        const shim_base = if (std.mem.lastIndexOfScalar(u8, shim_src, '/')) |i| shim_src[i + 1 ..] else shim_src;
        if (!manifest.isSafeName(shim_base)) return FetchError.InvalidAdapter;
        const shim_dir = try std.fmt.allocPrint(allocator, "{s}/.quickpack-shim", .{install_rel});
        defer allocator.free(shim_dir);
        cwd.createDirPath(io, shim_dir) catch return FetchError.IoFailed;
        var shim_dir_h = fsopen.openDir(allocator, fsopen.CWD, shim_dir, .{ .source = .typed, .max_bytes = 0 }) catch |err| return hashMapFsErr(err);
        defer shim_dir_h.close();
        fsopen.replaceFile(allocator, shim_dir_h.fd, shim_base, shim_bytes, .{ .source = .project, .max_bytes = 0 }) catch |err| return hashMapFsErr(err);
        wrote_adapter_files = true;
    }

    var resolved_adapter: ?[]u8 = null;
    errdefer if (resolved_adapter) |a_str| allocator.free(a_str);
    if (adapted.kind != .native_quickpack) {
        adapter.writeAdaptedManifest(allocator, io, install_rel, &adapted) catch return FetchError.IoFailed;
        wrote_adapter_files = true;
        resolved_adapter = try allocator.dupe(u8, adapted.kind.asString());
    }

    // Load effective package manifest (synthesized adapter manifest when adapted, else native `quickpack.yaml`).
    var native_pkg_manifest: ?manifest.Manifest = if (adapted.manifest == null)
        (dep_manifest.loadDepManifestAt(allocator, io, install_rel) catch null)
    else
        null;
    defer if (native_pkg_manifest) |*pm| pm.deinit();
    const effective_pkg_manifest: ?*const manifest.Manifest = if (adapted.manifest) |*am|
        am
    else if (native_pkg_manifest) |*nm|
        nm
    else
        null;

    // Populate resolved SemVer from the installed/adapted package manifest when not resolved via git tag,
    // and enforce any declared `dep.version` range on non-git sources (`path`, `url`, `hf`).
    if (resolved_version == null) {
        if (effective_pkg_manifest) |pm| {
            if (semver.Version.parse(pm.version)) |parsed_v| {
                resolved_version = try parsed_v.formatAlloc(allocator);
            } else |_| {}
        }
    }
    if (dep.version) |ver_range| {
        if (dep.source != .github and dep.source != .git) {
            const got_ver = resolved_version orelse {
                std.debug.print("qpk: dependency '{s}' requires version '{s}', but installed package declares no valid SemVer version\n", .{ dep.name, ver_range });
                return FetchError.VersionResolutionFailed;
            };
            const ok = semver.satisfies(allocator, got_ver, ver_range) catch return FetchError.InvalidVersion;
            if (!ok) {
                std.debug.print("qpk: dependency '{s}' version '{s}' does not satisfy required range '{s}'\n", .{ dep.name, got_ver, ver_range });
                return FetchError.VersionResolutionFailed;
            }
        }
    }

    if (wrote_adapter_files) try runParanoidScan(allocator, install_rel, dep.name);

    // Mandatory License Compliance & Attribution check — runs UNCONDITIONALLY on the post-adapter
    // tree of EVERY package (native Quicksilver, adapted third-party with its copied shim and
    // synthesized `.quickpack-adapted.yaml`, monorepo subdirs, direct, transitive, and post-patch)
    // BEFORE any build! The decision is persisted as `license:` in `quickpack.lock`.
    const resolved_license = try runLicenseCheck(
        allocator,
        io,
        install_rel,
        dep.name,
        dep.kind,
        options.license_policy,
    );
    errdefer if (resolved_license) |rl| allocator.free(rl);

    const effective_build = selectBuildCommand(dep, effective_pkg_manifest, active_endpoint);
    const prepared = if (wrote_adapter_files or applied_patches.items.len > 0) try sha256Path(allocator, install_rel) else pre_digest;
    const ran_build = effective_build != null and options.run_builds;
    if (effective_build) |bcmd| {
        const slot_name = options.store_name orelse dep.name;
        if (options.request != null or (options.enforce_approval and options.run_builds)) {
            const project = try realpathAlloc(allocator, ".");
            defer allocator.free(project);
            const id = try installIdentity(allocator, dep, options.sort_lists);
            const token = approval.digest(options.build_path, project, slot_name, bcmd, &pre_digest, &prepared, &id, active_endpoint, options.device, &options.recipe_digest, overlay_ptr, options.recipe_env, applied_patches.items);
            if (options.request) |request| {
                if (std.mem.eql(u8, request.name, slot_name)) {
                    request.digest = token;
                    std.debug.print("qpk: {s} build {s} ({s})\n", .{ slot_name, bcmd, &token });
                }
            } else {
                approval.check(allocator, io, options.home_env, token, false) catch {
                    std.debug.print("qpk: unapproved build for {s}. Review inputs and run qpk approve {s} with the same target and recipes.\n", .{ slot_name, slot_name });
                    return FetchError.BuildApprovalRequired;
                };
            }
        }
        if (options.run_builds) {
            const scratch = try makeUniqueStagingDirIn(allocator, io, staging_parent, "build", dep.name);
            defer allocator.free(scratch);
            defer cwd.deleteTree(io, scratch) catch {};
            const home = try realpathAlloc(allocator, scratch);
            defer allocator.free(home);
            var extra_env: std.ArrayListUnmanaged(tools.ExtraEnvPair) = .empty;
            defer extra_env.deinit(allocator);
            if (overlay_ptr) |ov| {
                var it = ov.env.iterator();
                while (it.next()) |kv| try extra_env.append(allocator, .{ .key = kv.key_ptr.*, .value = kv.value_ptr.* });
            }
            if (options.recipe_env) |recipe| {
                var it = recipe.iterator();
                while (it.next()) |kv| try extra_env.append(allocator, .{ .key = kv.key_ptr.*, .value = kv.value_ptr.* });
            }
            try tools.runVoid(allocator, io, .build_dep, .{
                .cwd = .{ .path = install_rel },
                .build_cmd = bcmd,
                .build_home = home,
                .ceiling_dir = parentDirOf(install_rel),
                .extra_env = extra_env.items,
                .env_lookup = options.tool_env,
            });
        }
    }

    // Invariant I1 point (c): strip any git metadata produced by `build_cmd` BEFORE scan and wiring.
    if (ran_build) {
        try admitTree(allocator, install_rel);
    }
    if (ran_build or wrote_adapter_files) {
        try checkNoEscapingSymlinksRec(allocator, install_rel, real_install, 0);
        var built_library: ?[]u8 = null;
        defer if (built_library) |path| allocator.free(path);
        if (ran_build and options.enforce_approval and dep.kind == .backend) {
            const entry = dep.resolveEntrypoint(active_endpoint) orelse
                if (effective_pkg_manifest) |pm| pm.resolveEntrypoint(active_endpoint) else null;
            if (entry) |ep| {
                const suffix = if (builtin.os.tag == .macos) ".dylib" else ".so";
                if (manifest.isSafeRelPath(ep.library) and std.mem.endsWith(u8, ep.library, suffix)) {
                    built_library = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ install_rel, ep.library });
                }
            }
        }
        try scanPackage(allocator, install_rel, dep.name, built_library);
    }
    // Standalone API callers have no transaction to publish the runtime copies.
    if (!options.defer_wiring) {
        if (dep.kind == .kernel) try wireSharedLibsIn(allocator, io, store_root, install_rel, "plugins");
        if (dep.kind == .backend) try wireSharedLibsIn(allocator, io, store_root, install_rel, "backends");
    }

    // Recompute final tree digest for `quickpack.lock` (matching `qpk verify`, including post-patch files!).
    const final_digest = if (ran_build) try sha256Path(allocator, install_rel) else prepared;
    const source_sha = try manifest.formatTreeDigestV2(allocator, &pre_digest);
    errdefer allocator.free(source_sha);
    const prepared_sha = try manifest.formatTreeDigestV2(allocator, &prepared);
    errdefer allocator.free(prepared_sha);
    const name_dup = try allocator.dupe(u8, options.store_name orelse dep.name);
    errdefer allocator.free(name_dup);
    const subdir_dup = if (dep.subdir) |sd| try allocator.dupe(u8, sd) else null;
    errdefer if (subdir_dup) |sd| allocator.free(sd);
    const recipe_dup = if (dep.applied_recipe) |rn| try allocator.dupe(u8, rn) else null;
    errdefer if (recipe_dup) |rn| allocator.free(rn);
    const sha_dup = try manifest.formatTreeDigestV2(allocator, &final_digest);

    return .{
        .name = name_dup,
        .kind = dep.kind,
        .source = dep.source,
        .resolved = resolved.?,
        .subdir = subdir_dup,
        .version = resolved_version,
        .commit = resolved_commit,
        .git_ref = if (resolved_commit != null and dep.version == null) try allocator.dupe(u8, dep.rev orelse if (dep.source == .hf) "main" else "HEAD") else null,
        .adapter = resolved_adapter,
        .license = resolved_license,
        .recipe = recipe_dup,
        .patches = applied_patches,
        .limits = dep.archive_limits,
        .sha256 = sha_dup,
        .source_sha256 = source_sha,
        .prepared_sha256 = prepared_sha,
    };
}

// ── Iterative Transitive Dependency Graph Resolver ───────────────────────────

// Lock entries and store slots use a single name. Only ranges and endpoint
// filters may differ once both edges have matched the active target.
// Bind each root independently so a filtered install cannot certify a stale sibling.
fn requestDigest(a: Allocator, dep: *const manifest.DepSpec, endpoint: []const u8, options: InstallOptions) FetchError![64]u8 {
    var buf: [1]manifest.DepSpec = undefined;
    var deps: std.ArrayList(manifest.DepSpec) = .initBuffer(&buf);
    deps.appendAssumeCapacity(dep.*);
    const view: manifest.Manifest = .{ .allocator = a, .name = dep.name, .version = dep.name, .deps = deps };
    const empty: manifest.Lockfile = .{ .allocator = a };
    return empty.fingerprintOrder(&view, endpoint, options.device, options.run_builds, options.recipe_digest, options.sort_lists) catch return FetchError.OutOfMemory;
}

fn installIdentity(a: Allocator, dep: *const manifest.DepSpec, sort_lists: bool) FetchError![32]u8 {
    var input = dep.*;
    input.version = null;
    input.endpoints = .empty;
    var buf: [1]manifest.DepSpec = undefined; var deps: std.ArrayList(manifest.DepSpec) = .initBuffer(&buf); deps.appendAssumeCapacity(input);
    const view: manifest.Manifest = .{
        .allocator = a, .name = input.name, .version = input.name,
        .deps = deps,
    };
    const bytes = view.serializeOrder(a, sort_lists) catch return FetchError.OutOfMemory;
    defer a.free(bytes);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return digest;
}

const DepRequirement = struct {
    requester: []u8,
    version_range: ?[]u8 = null,

    fn deinit(self: *DepRequirement, a: Allocator) void {
        a.free(self.requester);
        if (self.version_range) |vr| a.free(vr);
    }
};

const ResolvedNode = struct {
    identity: [32]u8,
    name: []u8,
    kind: manifest.DepKind,
    source: manifest.SourceKind,
    resolved_version: ?[]u8 = null,
    requirements: std.ArrayListUnmanaged(DepRequirement) = .empty,

    fn deinit(self: *ResolvedNode, a: Allocator) void {
        a.free(self.name);
        if (self.resolved_version) |rv| a.free(rv);
        for (self.requirements.items) |*r| r.deinit(a);
        self.requirements.deinit(a);
    }

    fn appendRequirement(self: *ResolvedNode, a: Allocator, requester: []const u8, version_range: ?[]const u8) Allocator.Error!void {
        const req_dup = try a.dupe(u8, requester);
        errdefer a.free(req_dup);
        const vr_dup = if (version_range) |vr| try a.dupe(u8, vr) else null;
        errdefer if (vr_dup) |v| a.free(v);
        try self.requirements.append(a, .{
            .requester = req_dup,
            .version_range = vr_dup,
        });
    }
};

fn selected(filter: []const []const u8, name: []const u8) bool {
    for (filter) |item| if (std.mem.eql(u8, item, name)) return true;
    return false;
}

/// Print why `dep` does not apply to `active_endpoint`: its name, allowed endpoints, and active endpoint.
pub fn reportUnsupportedEndpoint(dep: *const manifest.DepSpec, active_endpoint: []const u8) void {
    std.debug.print("qpk: [{s}] {s} does not support active endpoint '{s}' (allowed endpoints: ", .{
        dep.kind.sectionPrefix(),
        dep.name,
        active_endpoint,
    });
    for (dep.endpoints.items, 0..) |ep, i| {
        if (i > 0) std.debug.print(", ", .{});
        std.debug.print("{s}", .{ep});
    }
    std.debug.print(")\n", .{});
}

/// Print the explicit-request hint for an endpoint mismatch.
pub fn reportUnsupportedEndpointHint() void {
    std.debug.print("qpk: pass `--endpoint <name>` with one of the allowed endpoints\n", .{});
}

fn endpointAlreadyListed(deps: []const manifest.DepSpec, upto_dep: usize, upto_ep: usize, ep: []const u8) bool {
    for (deps[0..upto_dep]) |prev| {
        for (prev.endpoints.items) |pep| {
            if (std.mem.eql(u8, pep, ep)) return true;
        }
    }
    for (deps[upto_dep].endpoints.items[0..upto_ep]) |pep| {
        if (std.mem.eql(u8, pep, ep)) return true;
    }
    return false;
}

/// Print every distinct endpoint declared by `deps`, in manifest order.
fn printUniqueAllowedEndpoints(deps: []const manifest.DepSpec) void {
    var first = true;
    for (deps, 0..) |dep, di| {
        for (dep.endpoints.items, 0..) |ep, ei| {
            if (endpointAlreadyListed(deps, di, ei, ep)) continue;
            if (!first) std.debug.print(", ", .{});
            std.debug.print("{s}", .{ep});
            first = false;
        }
    }
}

fn detachRoots(a: Allocator, lf: *manifest.Lockfile, project: []const u8, filter: []const []const u8) Allocator.Error!void {
    var keep: std.StringArrayHashMapUnmanaged(void) = .empty;
    defer keep.deinit(a);
    try keep.put(a, project, {});
    var at: usize = 0;
    while (at < keep.count()) : (at += 1) {
        const parent = keep.keys()[at];
        for (lf.entries.items) |*e| {
            if (at == 0 and selected(filter, e.name)) continue;
            if (e.hasRequester(parent)) try keep.put(a, e.name, {});
        }
    }
    for (lf.entries.items) |*e| {
        var i = e.required_by.items.len;
        while (i != 0) {
            i -= 1;
            const parent = e.required_by.items[i];
            if (!keep.contains(parent) or (std.mem.eql(u8, parent, project) and selected(filter, e.name)))
                lf.allocator.free(e.required_by.orderedRemove(i));
        }
    }
}

const GraphResolver = struct {
    const Frame = struct { project: manifest.Manifest, parent: []const u8, next: usize = 0 };

    allocator: Allocator,
    io: std.Io,
    active_endpoint: []const u8,
    options: InstallOptions,
    lockfile: *manifest.Lockfile,
    frames: std.ArrayListUnmanaged(Frame) = .empty,
    resolved_nodes: std.StringArrayHashMapUnmanaged(ResolvedNode) = .empty,
    git_listings: GitListingCache = .{},
    installed_count: usize = 0,

    fn deinit(self: *GraphResolver) void {
        self.git_listings.deinit(self.allocator);
        for (self.frames.items) |*frame| frame.project.deinit();
        self.frames.deinit(self.allocator);
        var it = self.resolved_nodes.iterator();
        while (it.next()) |kv| {
            self.allocator.free(kv.key_ptr.*);
            kv.value_ptr.deinit(self.allocator);
        }
        self.resolved_nodes.deinit(self.allocator);
    }

    fn drain(self: *GraphResolver) FetchError!void {
        while (self.frames.items.len > 0) {
            const frame = &self.frames.items[self.frames.items.len - 1];
            if (frame.next == frame.project.deps.items.len) {
                frame.project.deinit();
                _ = self.frames.pop();
                continue;
            }
            const child = &frame.project.deps.items[frame.next];
            frame.next += 1;
            try self.visitDep(child, frame.parent, true);
        }
    }

    fn printChain(self: *GraphResolver, requester: []const u8) void {
        var name = requester;
        var remaining = self.resolved_nodes.count();
        std.debug.print("  via {s}", .{name});
        while (remaining > 0) : (remaining -= 1) {
            const node = self.resolved_nodes.get(name) orelse break;
            name = node.requirements.items[0].requester;
            std.debug.print(" <- {s}", .{name});
        }
        std.debug.print("\n", .{});
    }

    fn printVersionConflict(
        dep: *const manifest.DepSpec,
        existing: *const ResolvedNode,
        new_requester: []const u8,
        new_range: []const u8,
    ) void {
        std.debug.print("qpk: dependency version conflict for '{s}/{s}':\n", .{
            dep.kind.sectionPrefix(),
            dep.name,
        });
        for (existing.requirements.items) |req| {
            std.debug.print("  - '{s}' requires '{s}'", .{
                req.requester,
                req.version_range orelse "(unversioned)",
            });
            if (existing.resolved_version) |rv| {
                std.debug.print(" (resolved: {s})", .{rv});
            }
            std.debug.print("\n", .{});
        }
        std.debug.print("  - '{s}' requires '{s}'\n", .{ new_requester, new_range });
    }

    // Never replace a materialized node when a later branch needs a different
    // version. Its outgoing edges describe the version already on disk.
    // Reserve every slot still reachable from an untouched root. Discard
    // stale requester edges but keep unreachable entries as Git pin candidates.
    fn retainOthers(self: *GraphResolver, project: []const u8, filter: []const []const u8) FetchError!void {
        const a = self.allocator;
        try detachRoots(a, self.lockfile, project, filter);
        for (self.lockfile.entries.items) |*e| {
            if (e.required_by.items.len == 0) continue;
            const digest = e.identity_sha256 orelse {
                std.debug.print("qpk: run a full install to refresh legacy dependency identities\n", .{});
                return FetchError.DependencyVersionConflict;
            };
            const key = try a.dupe(u8, e.name);
            errdefer a.free(key);
            var identity: [32]u8 = undefined;
            _ = std.fmt.hexToBytes(&identity, &digest) catch return FetchError.HashMismatch;
            const name = try a.dupe(u8, e.name);
            var node: ResolvedNode = .{
                .name = name, .identity = identity, .kind = e.kind, .source = e.source,
            };
            errdefer node.deinit(a);
            if (e.version) |v| node.resolved_version = try a.dupe(u8, v);
            for (e.required_by.items) |parent| try node.appendRequirement(a, parent, null);
            try self.resolved_nodes.put(a, key, node);
        }
    }

    fn slot(self: *GraphResolver, dep: *const manifest.DepSpec, identity: [32]u8, requester: []const u8, transitive: bool, buf: *[128]u8) FetchError![]const u8 {
        const marker = "__qpk_";
        if (std.mem.indexOf(u8, dep.name, marker) != null) return FetchError.MissingSourceField;
        // After removing a major version the only compatible slot can be
        // a suffixed one. Direct roots always own their unsuffixed name.
        if (transitive and dep.version != null) {
            var it = self.resolved_nodes.iterator();
            while (it.next()) |item| {
                const n = item.value_ptr;
                if (!std.mem.eql(u8, &identity, &n.identity)) continue;
                const version = n.resolved_version orelse continue;
                if (semver.satisfies(self.allocator, version, dep.version.?) catch return FetchError.InvalidVersion)
                    return item.key_ptr.*;
            }
        }
        const first = self.resolved_nodes.getPtr(dep.name) orelse return dep.name;
        const same = std.mem.eql(u8, &identity, &first.identity);
        const range = dep.version;
        if (same and (range == null or (first.resolved_version != null and
            (semver.satisfies(self.allocator, first.resolved_version.?, range.?) catch return FetchError.InvalidVersion)))) return dep.name;

        if (range != null and first.kind == dep.kind and first.source == dep.source and
            (dep.kind == .lib or dep.kind == .asset or dep.kind == .model or dep.kind == .weight) and
            (dep.source == .git or dep.source == .github or !same))
        {
            var h = std.crypto.hash.sha2.Sha256.init(.{});
            h.update(&identity);
            h.update(range.?);
            var digest: [32]u8 = undefined;
            h.final(&digest);
            const key = std.fmt.bufPrint(buf, "{s}" ++ marker ++ "{x}", .{dep.name, digest[0..12]}) catch return FetchError.MissingSourceField;
            if (!self.resolved_nodes.contains(key)) return key;
        }
        printVersionConflict(dep, first, requester, range orelse "(different install inputs)");
        for (first.requirements.items) |req| self.printChain(req.requester);
        self.printChain(requester);
        return FetchError.DependencyVersionConflict;
    }

    fn visitDep(
        self: *GraphResolver,
        dep: *const manifest.DepSpec,
        requester_name: []const u8,
        is_transitive: bool,
    ) FetchError!void {
        if (!manifest.isSafeName(dep.name)) return FetchError.MissingSourceField;
        if (!dep.matchesEndpoint(self.active_endpoint)) {
            reportUnsupportedEndpoint(dep, self.active_endpoint);
            return;
        }
        if (dep.subdir) |sd| {
            if (!manifest.isSafeSubdir(sd)) return FetchError.InvalidSubdir;
        }
        if (dep.version) |vr| {
            var parsed_r = semver.Range.parse(self.allocator, vr) catch return FetchError.InvalidVersion;
            parsed_r.deinit(self.allocator);
        }

        const identity = try installIdentity(self.allocator, dep, self.options.sort_lists);
        var buf: [128]u8 = undefined;
        const key = try self.slot(dep, identity, requester_name, is_transitive, &buf);
        if (self.resolved_nodes.getPtr(key)) |existing| {
            try existing.appendRequirement(self.allocator, requester_name, dep.version);
            const locked = self.lockfile.findEntryMut(key) orelse return FetchError.IoFailed;
            if (!is_transitive) {
                locked.transitive = false;
                locked.request_sha256 = try requestDigest(self.allocator, dep, self.active_endpoint, self.options);
            }
            try locked.addRequester(self.allocator, requester_name);
            return;
        }

        const verb = if (self.options.allow_update) "updating" else "installing";
        if (dep.subdir) |sd| {
            std.debug.print("qpk: {s} [{s}] {s} ({s}, subdir={s}, endpoint={s}{s})...\n", .{
                verb,
                dep.kind.sectionPrefix(),
                dep.name,
                dep.source.asString(),
                sd,
                self.active_endpoint,
                if (is_transitive) ", transitive" else "",
            });
        } else {
            std.debug.print("qpk: {s} [{s}] {s} ({s}, endpoint={s}{s})...\n", .{
                verb,
                dep.kind.sectionPrefix(),
                dep.name,
                dep.source.asString(),
                self.active_endpoint,
                if (is_transitive) ", transitive" else "",
            });
        }

        // Parent manifests already staged in this walk expose pending
        // diamond edges. Only identical install inputs can share a pin.
        var peers: std.ArrayListUnmanaged(semver.Range) = .empty;
        defer {
            for (peers.items) |*range| range.deinit(self.allocator);
            peers.deinit(self.allocator);
        }
        if (dep.version != null and (dep.source == .git or dep.source == .github)) {
            for (self.frames.items) |frame| {
                for (frame.project.deps.items[frame.next..]) |*other| {
                    if (!std.mem.eql(u8, dep.name, other.name) or !other.matchesEndpoint(self.active_endpoint)) continue;
                    const range = other.version orelse continue;
                    if (!std.mem.eql(u8, &identity, &try installIdentity(self.allocator, other, self.options.sort_lists))) continue;
                    try peers.ensureUnusedCapacity(self.allocator, 1);
                    peers.appendAssumeCapacity(semver.Range.parse(self.allocator, range) catch return FetchError.InvalidVersion);
                }
            }
        }

        const pinned = if (self.options.allow_update) null else self.lockfile.findEntry(key);
        var lock_ent = try installDepWithOptions(self.allocator, self.io, dep, self.active_endpoint, .{
            .store_name = key,
            .pinned_lock = pinned,
            .peer_ranges = peers.items,
            .allow_update = self.options.allow_update,
            .allow_resolution = self.options.allow_resolution,
            .expected_fingerprint = self.options.expected_fingerprint,
            .hf_api_base = self.options.hf_api_base,
            .store_root = self.options.store_root,
            .run_builds = self.options.run_builds,
            .enforce_approval = self.options.enforce_approval,
            .defer_wiring = self.options.defer_wiring,
            .request = self.options.request,
            .device = self.options.device,
            .sort_lists = self.options.sort_lists,
            .recipe_digest = self.options.recipe_digest,
            .license_policy = self.options.license_policy,
            .recipe_env = self.options.recipe_env,
            .tool_env = self.options.tool_env,
            .home_env = self.options.home_env,
            .build_path = self.options.build_path,
            .git_listings = self.options.git_listings orelse &self.git_listings,
        });
        var lock_owned = true;
        errdefer if (lock_owned) lock_ent.deinit(self.allocator);

        lock_ent.transitive = is_transitive;
        lock_ent.identity_sha256 = std.fmt.bytesToHex(identity, .lower);
        if (!is_transitive) lock_ent.request_sha256 = try requestDigest(self.allocator, dep, self.active_endpoint, self.options);
        try lock_ent.addRequester(self.allocator, requester_name);

        // Save node metadata before transferring `lock_ent` ownership into `lockfile`.
        const key_owned = try self.allocator.dupe(u8, key);
        var key_transferred = false;
        errdefer if (!key_transferred) self.allocator.free(key_owned);

        const installed_rel = try store.lockInstallPath(self.allocator, lock_ent.kind, lock_ent.name);
        defer self.allocator.free(installed_rel);

        var node: ResolvedNode = blk_node: {
            const node_name = try self.allocator.dupe(u8, dep.name);
            errdefer self.allocator.free(node_name);
            const node_resolved_ver = if (lock_ent.version) |lv| try self.allocator.dupe(u8, lv) else null;
            break :blk_node .{
                .identity = identity,
                .name = node_name,
                .kind = dep.kind,
                .source = dep.source,
                .resolved_version = node_resolved_ver,
            };
        };
        var node_transferred = false;
        errdefer if (!node_transferred) node.deinit(self.allocator);
        try node.appendRequirement(self.allocator, requester_name, dep.version);

        const display_hex = if (manifest.parseTreeDigest(lock_ent.sha256)) |td| td.hex else |_| lock_ent.sha256;
        if (lock_ent.version) |ver| {
            std.debug.print("qpk: installed {s}@{s} -> {s} (sha256={s})\n", .{
                lock_ent.name,
                ver,
                installed_rel,
                display_hex[0..@min(display_hex.len, 16)],
            });
        } else {
            std.debug.print("qpk: installed {s} -> {s} (sha256={s})\n", .{
                lock_ent.name,
                installed_rel,
                display_hex[0..@min(display_hex.len, 16)],
            });
        }

        try self.lockfile.upsert(lock_ent);
        lock_owned = false;

        try self.resolved_nodes.put(self.allocator, key_owned, node);
        key_transferred = true;
        node_transferred = true;
        self.installed_count += 1;

        // Inspect the staged package's `quickpack.yaml` (or `.quickpack-adapted.yaml`, preferring
        // `.quickpack-adapted.yaml` when an explicit adapter overlay/recipe was applied) for transitive deps.
        const prefer_adapted = dep.adapter_overlay != null or dep.adapter_recipe != null;
        var child_manifest_opt: ?manifest.Manifest = blk_cm: {
            var stage_store = store.Store.openRoot(self.allocator, self.options.store_root) catch |err| switch (err) {
                error.NotInstalled => return FetchError.IoFailed,
                error.PathEscape => return FetchError.PathEscape,
                error.IoFailed => return FetchError.IoFailed,
            };
            defer stage_store.close();
            var pkg_dir = stage_store.openPackage(dep.kind, lock_ent.name) catch |err| switch (err) {
                error.NotInstalled => return FetchError.IoFailed,
                error.PathEscape => return FetchError.PathEscape,
                error.IoFailed => return FetchError.IoFailed,
            };
            defer pkg_dir.close();
            break :blk_cm dep_manifest.loadInstalledManifest(self.allocator, self.io, &pkg_dir, prefer_adapted) catch |err| switch (err) {
                error.OutOfMemory => return FetchError.OutOfMemory,
                error.InvalidSubdir => return FetchError.InvalidSubdir,
                error.InvalidVersion => return FetchError.InvalidVersion,
                else => return FetchError.InvalidTransitiveManifest,
            };
        };
        if (child_manifest_opt) |*child_m| {
            errdefer child_m.deinit();
            try self.frames.append(self.allocator, .{ .project = child_m.*, .parent = key_owned });
        }
    }
};

/// Iteratively resolves and installs dependencies declared in `root_manifest` (optionally filtered by
/// `filter_names`) plus all transitive dependencies declared in each installed `<pkg>/quickpack.yaml`.
/// Shares compatible diamond edges, splits versioned branches, and checks singleton conflicts,
/// runs the paranoid security scanner on every package, and records `transitive` + `required_by` in `lockfile`.
pub fn installManifestDeps(
    allocator: Allocator,
    io: std.Io,
    root_manifest: *const manifest.Manifest,
    lockfile: *manifest.Lockfile,
    filter_names: []const []const u8,
    active_endpoint: []const u8,
    options: InstallOptions,
) FetchError!usize {
    var eff_opts = options;
    if (eff_opts.license_policy == null) {
        if (root_manifest.license_policy) |*lp| {
            eff_opts.license_policy = lp;
        }
    }
    var resolver: GraphResolver = .{
        .allocator = allocator,
        .io = io,
        .active_endpoint = active_endpoint,
        .options = eff_opts,
        .lockfile = lockfile,
    };
    defer resolver.deinit();

    if (filter_names.len > 0) try resolver.retainOthers(root_manifest.name, filter_names);
    var root_matched: usize = 0;
    for (root_manifest.deps.items) |*d| {
        if (filter_names.len > 0 and !selected(filter_names, d.name)) continue;
        if (!d.matchesEndpoint(active_endpoint)) {
            reportUnsupportedEndpoint(d, active_endpoint);
            if (filter_names.len > 0) {
                reportUnsupportedEndpointHint();
                return FetchError.UnsupportedEndpoint;
            }
            continue;
        }
        root_matched += 1;
        try resolver.visitDep(d, root_manifest.name, false);
    }
    if (filter_names.len == 0 and options.remove_root == null and
        root_manifest.deps.items.len > 0 and root_matched == 0)
    {
        std.debug.print("qpk: no dependency in this project supports active endpoint '{s}' (allowed endpoints: ", .{active_endpoint});
        printUniqueAllowedEndpoints(root_manifest.deps.items);
        std.debug.print(")\n", .{});
        reportUnsupportedEndpointHint();
        return FetchError.UnsupportedEndpoint;
    }
    std.mem.reverse(GraphResolver.Frame, resolver.frames.items);
    try resolver.drain();
    return resolver.installed_count;
}

fn wireSharedLibsIn(
    allocator: Allocator,
    io: std.Io,
    store_root: []const u8,
    install_rel: []const u8,
    target_subdir: []const u8,
) FetchError!void {
    const suffix = if (builtin.os.tag == .macos) ".dylib" else ".so";
    var pkg = store.Dir.openPath(allocator, install_rel) catch |err| return hashMapErr(err);
    defer pkg.close();
    var files = try collectFilesInDir(allocator, &pkg);
    defer {
        for (files.items) |f| allocator.free(f);
        files.deinit(allocator);
    }
    for (files.items) |rel| {
        if (!std.mem.endsWith(u8, rel, suffix)) continue;
        const base = if (std.mem.lastIndexOfScalar(u8, rel, '/')) |i| rel[i + 1 ..] else rel;
        if (!manifest.isSafeName(base)) continue;
        const src = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ install_rel, rel });
        defer allocator.free(src);
        const dst = try std.fmt.allocPrint(allocator, "{s}/{s}/{s}", .{ store_root, target_subdir, base });
        defer allocator.free(dst);
        try tools.runVoid(allocator, io, .copy_fs, .{
            .copy_mode = .force,
            .copy_src = src,
            .copy_dst = dst,
        });
    }
}

// Bomb-protection defaults: large enough for whole-repository archives,
// bounded so a decompression bomb fails during validation.
pub const max_archive_entries: usize = 1_000_000;
pub const max_archive_uncompressed_bytes: u64 = 16 * 1024 * 1024 * 1024;

pub const ArchiveLimits = struct {
    max_entries: usize = max_archive_entries,
    max_uncompressed_bytes: u64 = max_archive_uncompressed_bytes,
};

/// Effective extraction limits for a dependency: manifest `limits:` overrides
/// fall back to the bomb-protection defaults.
pub fn archiveLimitsFor(dep: *const manifest.DepSpec) ArchiveLimits {
    var limits: ArchiveLimits = .{};
    if (dep.archive_limits) |over| {
        if (over.entries) |n| limits.max_entries = std.math.cast(usize, n) orelse std.math.maxInt(usize);
        if (over.bytes) |n| limits.max_uncompressed_bytes = n;
    }
    return limits;
}

pub fn validateArchiveWithLimits(a: Allocator, io: std.Io, path: []const u8, zip: bool, limits: ArchiveLimits) FetchError!void {
    return validateArchiveWithLimitsAndEnv(a, io, path, zip, limits, .{});
}

pub fn validateArchiveWithLimitsAndEnv(a: Allocator, io: std.Io, path: []const u8, zip: bool, limits: ArchiveLimits, tool_env: tools.EnvLookup) FetchError!void {
    if (path.len == 0 or path[0] == '-') return error.PathEscape;
    const purpose: tools.Purpose = if (zip) .zip_list else .tar_list;
    var names_res = try tools.run(a, io, purpose, .{
        .archive_path = path,
        .archive_verbose = false,
        .max_entries = limits.max_entries,
        .env_lookup = tool_env,
    });
    defer names_res.deinit(a);
    var listing_res = try tools.run(a, io, purpose, .{
        .archive_path = path,
        .archive_verbose = true,
        .max_entries = limits.max_entries,
        .env_lookup = tool_env,
    });
    defer listing_res.deinit(a);
    try validateMembersWithLimits(a, names_res.stdout, listing_res.stdout, zip, limits);
}

fn validateMembers(a: Allocator, names: []const u8, listing: []const u8, zip: bool) FetchError!void {
    return validateMembersWithLimits(a, names, listing, zip, .{});
}

fn parseDecimal(tok: []const u8) ?u64 {
    if (tok.len == 0) return null;
    var value: u64 = 0;
    for (tok) |c| {
        if (c == ',') continue;
        if (!std.ascii.isDigit(c)) return null;
        value = std.math.mul(u64, value, 10) catch return null;
        value = std.math.add(u64, value, @as(u64, c - '0')) catch return null;
    }
    return value;
}

fn isMonthToken(tok: []const u8) bool {
    const months = [_][]const u8{ "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec" };
    for (months) |m| {
        if (std.mem.eql(u8, tok, m)) return true;
    }
    return false;
}

fn isIsoDateToken(tok: []const u8) bool {
    return tok.len == 10 and tok[4] == '-' and tok[7] == '-' and
        std.ascii.isDigit(tok[0]) and std.ascii.isDigit(tok[1]) and std.ascii.isDigit(tok[2]) and
        std.ascii.isDigit(tok[3]) and std.ascii.isDigit(tok[5]) and std.ascii.isDigit(tok[6]) and
        std.ascii.isDigit(tok[8]) and std.ascii.isDigit(tok[9]);
}

fn isClockToken(tok: []const u8) bool {
    return tok.len == 5 and tok[2] == ':' and
        std.ascii.isDigit(tok[0]) and std.ascii.isDigit(tok[1]) and
        std.ascii.isDigit(tok[3]) and std.ascii.isDigit(tok[4]);
}

fn isYearToken(tok: []const u8) bool {
    if (tok.len != 4) return false;
    for (tok) |c| {
        if (!std.ascii.isDigit(c)) return false;
    }
    return true;
}

fn isDayToken(tok: []const u8) bool {
    const day = parseDecimal(tok) orelse return false;
    return day >= 1 and day <= 31;
}

/// Parses the size column from the tokens immediately preceding the member `name` anchor.
/// Anchoring on the known name from `tar -tf` (rather than scanning for the first date-like
/// token) keeps owner/group names that look like months, dates, or whole listing lines from
/// spoofing the size. Supports BSD tar (`<size> <Mon> <day> <HH:MM|YYYY> <name>[ -> target]`)
/// and GNU tar (`<size> <YYYY-MM-DD> <HH:MM> <name>[ -> target]`).
fn parseTarSizePrefix(prefix: []const u8) ?u64 {
    var it = std.mem.tokenizeAny(u8, prefix, " \t");
    var last: [4][]const u8 = .{ "", "", "", "" };
    while (it.next()) |tok| {
        last[0] = last[1];
        last[1] = last[2];
        last[2] = last[3];
        last[3] = tok;
    }
    // GNU: <...> <size> <YYYY-MM-DD> <HH:MM>
    if (isIsoDateToken(last[2]) and isClockToken(last[3])) return parseDecimal(last[1]);
    // BSD: <...> <size> <Mon> <day> <HH:MM|YYYY>
    if (isMonthToken(last[1]) and isDayToken(last[2]) and
        (isClockToken(last[3]) or isYearToken(last[3])))
    {
        return parseDecimal(last[0]);
    }
    return null;
}

const TarSizeMatch = union(enum) {
    found: u64,
    not_found,
    ambiguous,
};

fn parseTarSizeWithName(line: []const u8, name: []const u8, link: bool) TarSizeMatch {
    std.debug.assert(name.len > 0);
    if (link) {
        // Symlink lines carry " -> target" after the name. Both owner/group names and the
        // target are arbitrary and may imitate "<size> <date> <name> -> ...", so collect every
        // occurrence that parses as a size column and fail closed on ambiguity.
        var result: ?u64 = null;
        var search: usize = 0;
        while (std.mem.indexOfPos(u8, line, search, name)) |idx| {
            if (idx > 0 and line[idx - 1] == ' ' and std.mem.startsWith(u8, line[idx + name.len ..], " -> ")) {
                if (parseTarSizePrefix(line[0..idx])) |size| {
                    if (result != null) return .ambiguous;
                    result = size;
                }
            }
            search = idx + 1;
        }
        return if (result) |size| .{ .found = size } else .not_found;
    }
    // Regular file and directory lines end with the name (optional trailing spaces/CR).
    const idx = std.mem.lastIndexOf(u8, line, name) orelse return .not_found;
    const suffix = std.mem.trimEnd(u8, line[idx + name.len ..], " \t\r");
    if (suffix.len != 0 or idx == 0 or line[idx - 1] != ' ') return .not_found;
    return if (parseTarSizePrefix(line[0..idx])) |size| .{ .found = size } else .not_found;
}

fn parseTarSize(line: []const u8, raw_name: []const u8) ?u64 {
    const link = line[0] == 'l';
    switch (parseTarSizeWithName(line, raw_name, link)) {
        .found => |size| return size,
        .ambiguous => return null,
        .not_found => {},
    }
    var name = raw_name;
    while (std.mem.startsWith(u8, name, "./")) name = name[2..];
    name = std.mem.trimEnd(u8, name, "/");
    if (name.len == 0 or std.mem.eql(u8, name, ".")) {
        // The archive root "./" or "." is printed by BSD tar as a directory line ending in
        // "./" (or "."), which may lack a trailing space before the name. Anchor on the
        // stripped root name; only directory lines can omit the space, since the root's size
        // is always 0 and never contributes to the budget.
        if (line[0] != 'd') return null;
        const trimmed = std.mem.trimEnd(u8, line, " \t\r");
        const last_space = std.mem.lastIndexOfAny(u8, trimmed, " \t") orelse return null;
        return parseTarSizePrefix(trimmed[0..last_space]);
    }
    switch (parseTarSizeWithName(line, name, link)) {
        .found => |size| return size,
        .ambiguous => return null,
        .not_found => {},
    }
    // Basename anchoring is only a fallback for regular-file/directory listings; a symlink
    // target can contain any "<size> <date> <basename> -> ..." text and must stay strict.
    if (link) return null;
    const slash = std.mem.lastIndexOfScalar(u8, name, '/') orelse return null;
    return switch (parseTarSizeWithName(line, name[slash + 1 ..], false)) {
        .found => |size| size,
        else => null,
    };
}

fn parseZipSize(line: []const u8) ?u64 {
    var it = std.mem.tokenizeAny(u8, line, " \t\r");
    var index: usize = 0;
    while (it.next()) |tok| : (index += 1) {
        if (index == 3) return parseDecimal(tok);
    }
    return null;
}

fn validateMembersWithLimits(a: Allocator, names: []const u8, listing: []const u8, zip: bool, limits: ArchiveLimits) FetchError!void {
    var entries: std.StringArrayHashMapUnmanaged(u8) = .empty;
    defer entries.deinit(a);
    var total_bytes: u64 = 0;
    var entry_count: usize = 0;
    var lines = std.mem.tokenizeScalar(u8, listing, '\n');
    var paths = std.mem.tokenizeScalar(u8, names, '\n');
    while (lines.next()) |line| {
        if (zip and (std.mem.startsWith(u8, line, "Archive:") or
            std.mem.startsWith(u8, line, "Zip file size:") or std.ascii.isDigit(line[0]))) continue;
        const kind = line[0];
        if (kind != '-' and kind != 'd' and kind != 'l' and !(zip and kind == '?')) return error.PathEscape;
        if (zip and kind == 'l') return error.PathEscape;
        const raw_name = paths.next() orelse return error.PathEscape;
        const size = if (zip)
            (parseZipSize(line) orelse return error.PathEscape)
        else
            (parseTarSize(line, raw_name) orelse return error.PathEscape);
        entry_count += 1;
        if (entry_count > limits.max_entries) return error.ArchiveTooLarge;
        total_bytes = std.math.add(u64, total_bytes, size) catch return error.ArchiveTooLarge;
        if (total_bytes > limits.max_uncompressed_bytes) return error.ArchiveTooLarge;
        var name = raw_name;
        while (std.mem.startsWith(u8, name, "./")) name = name[2..];
        name = std.mem.trimEnd(u8, name, "/");
        if (kind == 'd' and (name.len == 0 or std.mem.eql(u8, name, "."))) continue;
        if (!manifest.isSafeRelPath(name) or entries.contains(name)) return error.PathEscape;
        try entries.put(a, name, kind);
    }
    if (paths.next() != null or entries.count() == 0) return error.PathEscape;
    var it = entries.iterator();
    while (it.next()) |entry| {
        const key = entry.key_ptr.*;
        for (key, 0..) |c, i| {
            if (c == '/' and (entries.get(key[0..i]) orelse 'd') != 'd') return error.PathEscape;
        }
    }
}

test "Q3 archive rejects traversal, link descendants, duplicate paths and oversized listings" {
    const a = std.testing.allocator;
    const tar_ok = "drwxr-xr-x 0 0 0 2026-12-16 10:00 root\n-rw-r--r-- 0 0 4 2026-12-16 10:00 file\n";
    try validateMembers(a, "./\n./pkg/file\n", tar_ok, false);
    try std.testing.expectError(error.PathEscape, validateMembers(a, "../out\n", "-rw-r--r-- 0 0 4 2026-12-16 10:00 file\n", false));
    try std.testing.expectError(error.PathEscape, validateMembers(a, "a/x\na\n", "-rw-r--r-- 0 0 4 2026-12-16 10:00 x\nlrwxrwxrwx 0 0 1 2026-12-16 10:00 a\n", false));
    try std.testing.expectError(error.PathEscape, validateMembers(a, "x\n./x\n", "-rw-r--r-- 0 0 4 2026-12-16 10:00 x\n-rw-r--r-- 0 0 4 2026-12-16 10:00 x\n", false));

    const tar_big = "drwxr-xr-x 0 0 0 2026-12-16 10:00 root\n-rw-r--r-- 0 0 40 2026-12-16 10:00 a\n-rw-r--r-- 0 0 40 2026-12-16 10:00 b\n";
    try std.testing.expectError(error.ArchiveTooLarge, validateMembersWithLimits(a, "root\na\nb\n", tar_big, false, .{ .max_entries = 2, .max_uncompressed_bytes = 100 }));
    try std.testing.expectError(error.ArchiveTooLarge, validateMembersWithLimits(a, "root\na\nb\n", tar_big, false, .{ .max_entries = 10, .max_uncompressed_bytes = 79 }));
    try validateMembersWithLimits(a, "root\na\nb\n", tar_big, false, .{ .max_entries = 3, .max_uncompressed_bytes = 80 });

    const zip_ok = "Archive:  x.zip\nZip file size: 100 bytes, number of entries: 2\n" ++
        "-rw-r--r--  3.0 unx       40 tx stor 16-Dec-25 10:00 a\n" ++
        "-rw-r--r--  3.0 unx       40 tx defN 16-Dec-25 10:00 b\n" ++
        "2 files, 80 bytes uncompressed, 50 bytes compressed:  37.5%\n";
    try std.testing.expectError(error.ArchiveTooLarge, validateMembersWithLimits(a, "a\nb\n", zip_ok, true, .{ .max_entries = 1, .max_uncompressed_bytes = 100 }));
    try std.testing.expectError(error.ArchiveTooLarge, validateMembersWithLimits(a, "a\nb\n", zip_ok, true, .{ .max_entries = 10, .max_uncompressed_bytes = 79 }));
    try validateMembersWithLimits(a, "a\nb\n", zip_ok, true, .{ .max_entries = 2, .max_uncompressed_bytes = 80 });
    try std.testing.expect(!(InstallOptions{}).run_builds);
}

test "Q3 archive default limits admit large repositories and cap bombs" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 1_000_000), max_archive_entries);
    try std.testing.expectEqual(@as(u64, 16 * 1024 * 1024 * 1024), max_archive_uncompressed_bytes);

    // A repository listing above 4096 entries passes the defaults and a tight override fails it.
    var names: std.Io.Writer.Allocating = .init(a);
    defer names.deinit();
    var listing: std.Io.Writer.Allocating = .init(a);
    defer listing.deinit();
    try names.writer.writeAll("root/\n");
    try listing.writer.writeAll("drwxr-xr-x 0 0 0 2026-12-16 10:00 root\n");
    for (0..5000) |i| {
        try names.writer.print("root/f{d}\n", .{i});
        try listing.writer.print("-rw-r--r-- 0 0 0 2026-12-16 10:00 f{d}\n", .{i});
    }
    try validateMembersWithLimits(a, names.written(), listing.written(), false, .{});
    try std.testing.expectError(error.ArchiveTooLarge, validateMembersWithLimits(a, names.written(), listing.written(), false, .{ .max_entries = 4096 }));

    // The default byte cap rejects a member declaring more than 16 GiB; the addition
    // stays overflow-safe when a further member would wrap u64.
    const huge = "drwxr-xr-x 0 0 0 2026-12-16 10:00 root\n" ++
        "-rw-r--r-- 0 0 17179869185 2026-12-16 10:00 big\n";
    try std.testing.expectError(error.ArchiveTooLarge, validateMembersWithLimits(a, "root\nbig\n", huge, false, .{}));
    const wrap = "drwxr-xr-x 0 0 0 2026-12-16 10:00 root\n" ++
        "-rw-r--r-- 0 0 18446744073709551615 2026-12-16 10:00 a\n" ++
        "-rw-r--r-- 0 0 1 2026-12-16 10:00 b\n";
    try std.testing.expectError(error.ArchiveTooLarge, validateMembersWithLimits(a, "root\na\nb\n", wrap, false, .{ .max_entries = 10, .max_uncompressed_bytes = std.math.maxInt(u64) }));
}

test "Q3 archive tar size parse anchors before member name and resists date-like owner/group" {
    const a = std.testing.allocator;

    // BSD tar listing: separate uid/user/group columns. A month-looking user or group (and
    // adversarial user/group pairs that imitate month day / date time) must not spoof the size.
    const bsd_jan =
        "drwxr-xr-x  0 Jan    Jan         0 Dec 31  1969 pkg/\n" ++
        "-rw-r--r--  0 Jan    Jan        12 Dec 31  1969 pkg/LICENSE\n" ++
        "-rw-r--r--  0 Jan    Jan       200 Dec 31  1969 pkg/big.bin\n";
    try std.testing.expectError(error.ArchiveTooLarge, validateMembersWithLimits(a, "pkg/\npkg/LICENSE\npkg/big.bin\n", bsd_jan, false, .{ .max_entries = 10, .max_uncompressed_bytes = 100 }));
    try validateMembersWithLimits(a, "pkg/\npkg/LICENSE\npkg/big.bin\n", bsd_jan, false, .{ .max_entries = 10, .max_uncompressed_bytes = 212 });

    const bsd_adv_month_day =
        "-rw-r--r--  0 Jan    12       200 Dec 31  1969 pkg/big.bin\n";
    try std.testing.expectError(error.ArchiveTooLarge, validateMembersWithLimits(a, "pkg/big.bin\n", bsd_adv_month_day, false, .{ .max_entries = 10, .max_uncompressed_bytes = 100 }));

    const bsd_adv_date_time =
        "-rw-r--r--  0 2026-01-01 10:00     200 Dec 31  1969 pkg/big.bin\n";
    try std.testing.expectError(error.ArchiveTooLarge, validateMembersWithLimits(a, "pkg/big.bin\n", bsd_adv_date_time, false, .{ .max_entries = 10, .max_uncompressed_bytes = 100 }));

    // BSD recent-file timestamp (month day HH:MM) with month-named owner.
    const bsd_recent =
        "-rw-r--r--  0 Jan    Jan       200 Dec 17 11:01 pkg/big.bin\n";
    try std.testing.expectError(error.ArchiveTooLarge, validateMembersWithLimits(a, "pkg/big.bin\n", bsd_recent, false, .{ .max_entries = 10, .max_uncompressed_bytes = 100 }));

    // GNU tar listing: combined user/group column and ISO date + time, including owner names
    // containing spaces that imitate a full listing line.
    const gnu_ok =
        "-rw-r--r-- root/root       200 2026-12-16 10:00 pkg/big.bin\n";
    try std.testing.expectError(error.ArchiveTooLarge, validateMembersWithLimits(a, "pkg/big.bin\n", gnu_ok, false, .{ .max_entries = 10, .max_uncompressed_bytes = 100 }));

    const gnu_spoof_owner =
        "-rw-r--r-- Jan 12 2026 pkg/LICENSE -> /x       200 2026-12-16 10:00 pkg/big.bin\n";
    try std.testing.expectError(error.ArchiveTooLarge, validateMembersWithLimits(a, "pkg/big.bin\n", gnu_spoof_owner, false, .{ .max_entries = 10, .max_uncompressed_bytes = 100 }));

    // Member names containing spaces still anchor at the real name suffix.
    const bsd_space_name =
        "-rw-r--r--  0 Jan    Jan       200 Dec 17 11:01 pkg/big file.bin\n";
    try std.testing.expectError(error.ArchiveTooLarge, validateMembersWithLimits(a, "pkg/big file.bin\n", bsd_space_name, false, .{ .max_entries = 10, .max_uncompressed_bytes = 100 }));

    // A "./"-prefixed name from `tar -tf` matches the listing's stripped name.
    const bsd_dot_slash =
        "-rw-r--r--  0 Jan    Jan       200 Dec 31  1969 pkg/big.bin\n";
    try std.testing.expectError(error.ArchiveTooLarge, validateMembersWithLimits(a, "./pkg/big.bin\n", bsd_dot_slash, false, .{ .max_entries = 10, .max_uncompressed_bytes = 100 }));

    // Symlink lines carry " -> target" after the name. The target is arbitrary; an occurrence
    // of the name inside the target (even one followed by " -> " with a fake timestamp/size)
    // must not be chosen over the real name column.
    const bsd_symlink_spoof_target =
        "lrwxr-xr-x  0 Jan    Jan       200 Dec 31  1969 pkg/link -> 0 Jan Jan 0 Dec 31 1969 pkg/link\n";
    try std.testing.expectError(error.ArchiveTooLarge, validateMembersWithLimits(a, "pkg/link\n", bsd_symlink_spoof_target, false, .{ .max_entries = 10, .max_uncompressed_bytes = 100 }));

    const gnu_symlink =
        "lrwxrwxrwx root/root       0 2026-12-16 10:00 pkg/link -> target\n";
    try validateMembersWithLimits(a, "pkg/link\n", gnu_symlink, false, .{ .max_entries = 10, .max_uncompressed_bytes = 0 });

    // A symlink target containing the name preceded by '/' (not a column boundary).
    const bsd_symlink_repeat_target =
        "lrwxr-xr-x  0 Jan    Jan       200 Dec 31  1969 pkg/link -> other/pkg/link\n";
    try std.testing.expectError(error.ArchiveTooLarge, validateMembersWithLimits(a, "pkg/link\n", bsd_symlink_repeat_target, false, .{ .max_entries = 10, .max_uncompressed_bytes = 100 }));

    // A symlink target that itself contains a parseable "<size> <Mon> <day> <year> <name> -> "
    // is ambiguous and rejected fail-closed.
    try std.testing.expectError(error.PathEscape, validateMembersWithLimits(a, "pkg/link\n", "lrwxr-xr-x  0 Jan    Jan       200 Dec 31  1969 pkg/link -> 0 Jan 1 2026 pkg/link -> x\n", false, .{ .max_entries = 10, .max_uncompressed_bytes = 100 }));

    // Ambiguity on the full path must not fall through to the basename fallback, which would
    // otherwise match only the target-internal "<size> <date> link -> x" text and return 0.
    try std.testing.expectError(error.PathEscape, validateMembersWithLimits(a, "pkg/link\n", "lrwxr-xr-x  0 Jan    Jan       200 Dec 31  1969 pkg/link -> 0 Jan 1 2026 pkg/link -> 0 Jan 1 2026 link -> x\n", false, .{ .max_entries = 10, .max_uncompressed_bytes = 100 }));

    // A symlink whose full path is not found must not fall through to the basename fallback
    // either (e.g. a listing name that differs from the stripped raw name).
    try std.testing.expectError(error.PathEscape, validateMembersWithLimits(a, "pkg/link\n", "lrwxr-xr-x  0 Jan    Jan       200 Dec 31  1969 other/link -> 0 Jan 1 2026 link -> x\n", false, .{ .max_entries = 10, .max_uncompressed_bytes = 100 }));

    // A symlink line with no " -> " target is rejected.
    try std.testing.expectError(error.PathEscape, validateMembersWithLimits(a, "pkg/link\n", "lrwxr-xr-x  0 Jan    Jan       200 Dec 31  1969 pkg/link\n", false, .{ .max_entries = 10, .max_uncompressed_bytes = 100 }));

    // Malformed listing lines (missing timestamp, non-numeric size, implausible trailing token)
    // are rejected instead of admitting an unparsed size.
    const malformed_lines = [_][]const u8{
        "-rw-r--r-- 0 0 4 pkg/big.bin\n",
        "-rw-r--r-- 0 0 abc Dec 31 1969 pkg/big.bin\n",
        "-rw-r--r-- 0 0 4 Dec 31 20 pkg/big.bin\n",
        "-rw-r--r-- 0 0 4 2026-12-16 10:00 extra pkg/big.bin\n",
        "-rw-r--r-- 0 0 4 Dec 0 1969 pkg/big.bin\n",
        "-rw-r--r-- 0 0 4 Dec 32 1969 pkg/big.bin\n",
        "-rw-r--r-- 0 0 4 2026-12-16 pkg/big.bin\n",
        "-rw-r--r-- 0 0 4 2026-12-16 1:2 pkg/big.bin\n",
        "-rw-r--r-- 0 0 4 2026-12-16 10:0 pkg/big.bin\n",
    };
    for (malformed_lines) |bad| {
        try std.testing.expectError(error.PathEscape, validateMembersWithLimits(a, "pkg/big.bin\n", bad, false, .{ .max_entries = 10, .max_uncompressed_bytes = 100 }));
    }
}

test "Q3 manifest limits override parse, serialize, and reject invalid values" {
    const a = std.testing.allocator;
    var m = try manifest.Manifest.parseFromYaml(a,
        \\libs:
        \\  big:
        \\    source: url
        \\    url: https://example.org/big.tar.gz//pkg
        \\    sha256: 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
        \\    limits:
        \\      entries: 200
        \\      bytes: 4096
        \\
    );
    defer m.deinit();
    const dep = m.findDepConst("big").?;
    const limits = archiveLimitsFor(dep);
    try std.testing.expectEqual(@as(usize, 200), limits.max_entries);
    try std.testing.expectEqual(@as(u64, 4096), limits.max_uncompressed_bytes);
    const dumped = try m.serialize(a);
    defer a.free(dumped);
    try std.testing.expect(std.mem.indexOf(u8, dumped, "limits:\n") != null);
    var m2 = try manifest.Manifest.parseFromYaml(a, dumped);
    defer m2.deinit();
    const limits2 = archiveLimitsFor(m2.findDepConst("big").?);
    try std.testing.expectEqual(@as(usize, 200), limits2.max_entries);
    try std.testing.expectEqual(@as(u64, 4096), limits2.max_uncompressed_bytes);
    // Defaults apply to a dependency without an override.
    var m3 = try manifest.Manifest.parseFromYaml(a, "libs:\n  plain:\n    source: url\n    url: https://example.org/a.tar.gz\n");
    defer m3.deinit();
    const limits3 = archiveLimitsFor(m3.findDepConst("plain").?);
    try std.testing.expectEqual(max_archive_entries, limits3.max_entries);
    try std.testing.expectEqual(max_archive_uncompressed_bytes, limits3.max_uncompressed_bytes);

    const bad = [_][]const u8{
        "libs:\n  x:\n    source: url\n    limits:\n      entries: 0\n",
        "libs:\n  x:\n    source: url\n    limits:\n      bytes: -1\n",
        "libs:\n  x:\n    source: url\n    limits:\n      entries: many\n",
        "libs:\n  x:\n    source: url\n    limits:\n      entries: 1\n      other: 2\n",
        "libs:\n  x:\n    source: url\n    limits: {}\n",
        "libs:\n  x:\n    source: url\n    limits: 5\n",
    };
    for (bad) |text| {
        try std.testing.expectError(error.InvalidLimits, manifest.Manifest.parseFromYaml(a, text));
    }
}

test "Q3 lock records per-dependency limits and rejects malformed ones" {
    const a = std.testing.allocator;
    const digest = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    var lf = manifest.Lockfile.init(a);
    defer lf.deinit();
    try lf.upsert(.{
        .name = try a.dupe(u8, "big"),
        .kind = .lib,
        .source = .url,
        .resolved = try a.dupe(u8, "https://example.org/big.tar.gz//pkg"),
        .limits = .{ .entries = 2_000_000, .bytes = 32 * 1024 * 1024 * 1024 },
        .sha256 = try a.dupe(u8, digest),
    });
    const text = try lf.serialize(a);
    defer a.free(text);
    try std.testing.expect(std.mem.indexOf(u8, text, "    limits:\n      entries: 2000000\n      bytes: 34359738368\n") != null);
    var parsed = try manifest.Lockfile.parseFromYaml(a, text);
    defer parsed.deinit();
    const entry = parsed.findEntry("big").?;
    try std.testing.expectEqual(@as(?u64, 2_000_000), entry.limits.?.entries);
    try std.testing.expectEqual(@as(?u64, 32 * 1024 * 1024 * 1024), entry.limits.?.bytes);
    const again = try parsed.serialize(a);
    defer a.free(again);
    try std.testing.expectEqualStrings(text, again);

    const base = "version: 1\npackages:\n  big:\n    kind: libs\n    source: url\n    resolved: https://example.org/a.tar.gz\n    install_path: .quickpack/libs/big\n    sha256: " ++ digest ++ "\n";
    for ([_][]const u8{
        "    limits: {}\n",
        "    limits:\n      entries: 0\n",
        "    limits:\n      bytes: -5\n",
        "    limits:\n      entries: text\n",
        "    limits: 4\n",
    }) |extra| {
        const full = try std.fmt.allocPrint(a, "{s}{s}", .{ base, extra });
        defer a.free(full);
        try std.testing.expectError(error.InvalidLockfile, manifest.Lockfile.parseFromYaml(a, full));
    }
}

const activation = @import("activation.zig");
const history = ".qpk-history";
const live = manifest.STORE_DIR;

const pkg_journal_cfg: activation.JournalConfig = .{
    .history_dir = history,
    .live_dir = live,
    .marker_name = ".qpk-lock",
    .external_target = manifest.LOCK_FILE,
};

fn childPath(a: Allocator, root: []const u8, name: []const u8) ![:0]u8 {
    return std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ root, name }, 0);
}

fn readSmall(a: Allocator, io: std.Io, path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(4 * 1024 * 1024));
}

fn verifyPackagePayload(ctx: *anyopaque, live_dir: []const u8, payload: []const u8) anyerror!void {
    const alloc_ptr: *const Allocator = @ptrCast(@alignCast(ctx));
    const a = alloc_ptr.*;
    var lf = try manifest.Lockfile.parseFromYaml(a, payload);
    defer lf.deinit();
    try verifyGeneration(a, live_dir, &lf);
    try runtimeLibraries(a, live_dir, &lf, null);
}

// The lock inside the directory is authoritative during publication. The
// project lock is a regular file so it remains portable through source control.
pub fn recover(a: Allocator, io: std.Io) !void {
    var alloc = a;
    try activation.recoverTransaction(a, io, pkg_journal_cfg, @ptrCast(&alloc), verifyPackagePayload);
}

fn recoverCallback(ctx: *anyopaque, io: std.Io) anyerror!void {
    const alloc_ptr: *const Allocator = @ptrCast(@alignCast(ctx));
    try recover(alloc_ptr.*, io);
}

pub fn openReaderLease(a: Allocator, io: std.Io) !activation.ReaderLease {
    var alloc = a;
    return activation.acquireReaderLease(io, ".", history, live, @ptrCast(&alloc), recoverCallback);
}

pub fn checkpoint(comptime point: []const u8) !void {
    const root = @import("root");
    if (@hasDecl(root, "inject")) try root.inject(point);
}

fn hookEnospcDraft() anyerror!void {
    try checkpoint("enospc:draft");
}

fn hookCrashDraft() anyerror!void {
    try checkpoint("crash:draft");
}

fn hookCrashPending() anyerror!void {
    try checkpoint("crash:pending");
}

fn hookCrashExchanged() anyerror!void {
    try checkpoint("crash:exchanged");
}

fn hookEnospcPublish() anyerror!void {
    try checkpoint("enospc:publish");
}

fn hookCrashPublished() anyerror!void {
    try checkpoint("crash:published");
}

fn publish(
    a: Allocator,
    io: std.Io,
    stage: [:0]const u8,
    lock: []const u8,
    prior_lock_path: ?[]const u8,
    target_epoch: u64,
) !void {
    try activation.publishTransaction(a, io, pkg_journal_cfg, stage, lock, prior_lock_path, target_epoch, .{
        .on_enospc_draft = hookEnospcDraft,
        .on_crash_draft = hookCrashDraft,
        .on_crash_pending = hookCrashPending,
        .on_crash_exchanged = hookCrashExchanged,
        .on_enospc_publish = hookEnospcPublish,
        .on_crash_published = hookCrashPublished,
    });
}

fn storeErr(err: store.OpenError) anyerror {
    return switch (err) {
        error.NotInstalled => error.NotInstalled,
        error.PathEscape => error.PathEscape,
        error.IoFailed => error.IoFailed,
    };
}

const LibrarySrc = struct {
    entry: []const u8,
    rel: []const u8,
};

pub const WiredLibrary = struct {
    kind: manifest.DepKind,
    flat_kind: store.FlatDir,
    name: []const u8,
    entry: []const u8,
    rel: []const u8,
};

const KindWiring = struct {
    expected: std.StringArrayHashMapUnmanaged(LibrarySrc) = .empty,
    open_pkgs: std.StringArrayHashMapUnmanaged(store.Dir) = .empty,

    fn deinit(self: *KindWiring, a: Allocator) void {
        var it = self.open_pkgs.iterator();
        while (it.next()) |kv| kv.value_ptr.close();
        self.open_pkgs.deinit(a);
        self.expected.deinit(a);
    }
};

/// Single owner of the runtime library wiring map for a given `kind` (`.backend` or `.kernel`).
/// Used by `runtimeLibraries` write mode, read mode, and `qpk scan` verified-store native trust.
fn collectKindWiringMap(
    a: Allocator,
    st: *const store.Store,
    lf: *const manifest.Lockfile,
    kind: manifest.DepKind,
    suffix: []const u8,
) !KindWiring {
    var wiring: KindWiring = .{};
    errdefer wiring.deinit(a);

    for (lf.entries.items) |e| {
        if (e.kind != kind) continue;
        if (!manifest.isSafeName(e.name)) return error.InvalidPath;
        var pkg = st.openPackage(kind, e.name) catch |err| switch (err) {
            error.NotInstalled => return error.HashMismatch,
            error.PathEscape => return error.PathEscape,
            error.IoFailed => return error.IoFailed,
        };
        var files = try collectFilesInDir(a, &pkg);
        defer {
            for (files.items) |rel| a.free(rel);
            files.deinit(a);
        }
        var used = false;
        var kept = false;
        for (files.items) |rel| {
            if (!std.mem.endsWith(u8, rel, suffix)) continue;
            const base = std.fs.path.basename(rel);
            if (!manifest.isSafeName(base)) {
                if (!kept) pkg.close();
                return error.InvalidPath;
            }
            const name = try a.dupe(u8, base);
            const slot = try wiring.expected.getOrPut(a, name);
            if (slot.found_existing) {
                if (!kept) pkg.close();
                return error.RuntimeLibraryConflict;
            }
            if (!kept) {
                const owner = try wiring.open_pkgs.getOrPut(a, e.name);
                if (!owner.found_existing) {
                    owner.value_ptr.* = pkg;
                    kept = true;
                } else pkg.close();
            }
            slot.value_ptr.* = .{ .entry = e.name, .rel = try a.dupe(u8, rel) };
            used = true;
        }
        if (!used and !kept) pkg.close();
    }
    return wiring;
}

fn insertTrustedPath(allocator: Allocator, out_trusted: *std.StringHashMapUnmanaged(void), path: []const u8) !void {
    const gop = try out_trusted.getOrPut(allocator, path);
    if (!gop.found_existing) {
        gop.key_ptr.* = try allocator.dupe(u8, path);
        gop.value_ptr.* = {};
    }
}

fn runtimeLibrariesImpl(
    allocator: Allocator,
    root: []const u8,
    lf: *const manifest.Lockfile,
    write_io: ?std.Io,
    out_trusted: ?*std.StringHashMapUnmanaged(void),
) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const suffix = if (builtin.os.tag == .macos) ".dylib" else ".so";
    var st_opt: ?store.Store = store.Store.openRoot(a, root) catch |err| switch (err) {
        error.NotInstalled => null,
        error.PathEscape => return error.PathEscape,
        error.IoFailed => return error.IoFailed,
    };
    defer if (st_opt) |*st| st.close();
    if (st_opt == null) {
        for (lf.entries.items) |e| {
            if (e.kind == .backend or e.kind == .kernel) return error.HashMismatch;
        }
        return;
    }
    const st = &st_opt.?;
    const real_root: ?[]u8 = if (out_trusted != null) try realpathAlloc(a, root) else null;

    for ([_]manifest.DepKind{ .backend, .kernel }) |kind| {
        const flat_kind: store.FlatDir = if (kind == .backend) .backends else .plugins;
        const folder = try store.flatPath(a, root, flat_kind);
        var wiring = try collectKindWiringMap(a, st, lf, kind, suffix);
        defer wiring.deinit(a);

        var flat_dir_opt: ?store.Dir = st.openFlat(flat_kind) catch |err| switch (err) {
            error.NotInstalled => null,
            error.PathEscape => return error.PathEscape,
            error.IoFailed => return error.IoFailed,
        };
        defer if (flat_dir_opt) |*d| d.close();
        if (flat_dir_opt == null and wiring.expected.count() == 0) continue;
        if (write_io) |io| try std.Io.Dir.cwd().createDirPath(io, folder);

        if (flat_dir_opt == null) {
            // Read mode with expected libraries but no flat folder: mismatch.
            if (write_io == null and wiring.expected.count() > 0) return error.HashMismatch;
        } else {
            const flat_dir = &flat_dir_opt.?;
            var stale: std.ArrayListUnmanaged([]const u8) = .empty;
            if (flat_dir.iterate()) |it_val| {
                var it = it_val;
                defer it.deinit();
                while (it.next() catch return error.IoFailed) |ent| {
                    const name = ent.name;
                    if (!std.mem.endsWith(u8, name, suffix)) continue;
                    const path = try childPath(a, folder, name);
                    if (kind == .backend and ent.kind == .directory) continue;
                    if (write_io != null) {
                        try stale.append(a, path);
                    } else if (!wiring.expected.contains(name)) return error.HashMismatch;
                }
            } else |err| return storeErr(err);
            if (write_io) |io| {
                for (stale.items) |path| try std.Io.Dir.cwd().deleteFile(io, path);
            }
        }

        for (wiring.expected.keys(), wiring.expected.values()) |name, src| {
            const dst = try childPath(a, folder, name);
            const dst_z = try std.fmt.allocPrintSentinel(a, "{s}", .{dst}, 0);
            defer a.free(dst_z);
            const pkg = wiring.open_pkgs.get(src.entry) orelse return error.HashMismatch;
            if (write_io) |io| {
                const src_fs = try store.packagePath(a, root, kind, src.entry);
                defer a.free(src_fs);
                const src_path = try std.fmt.allocPrint(a, "{s}/{s}", .{ src_fs, src.rel });
                defer a.free(src_path);
                const src_z = try std.fmt.allocPrintSentinel(a, "{s}", .{src_path}, 0);
                defer a.free(src_z);
                if (lstatFileTypeZ(src_z.ptr) != std.c.S.IFREG) return error.HashMismatch;
                if (lstatFileTypeZ(dst_z.ptr) != null) return error.RuntimeLibraryConflict;
                try tools.runVoid(a, io, .copy_fs, .{
                    .copy_mode = .plain,
                    .copy_src = src_path,
                    .copy_dst = dst,
                });
            } else {
                const flat_dir = &flat_dir_opt.?;
                var dst_f = fsopen.openFile(a, flat_dir.fd, name, .{
                    .source = .walk,
                    .max_bytes = std.math.maxInt(usize),
                }) catch return error.HashMismatch;
                defer dst_f.close();
                const dst_sha = fsopen.sha256StreamHex(&dst_f) catch return error.IoFailed;
                var src_f = fsopen.openFile(a, pkg.fd, src.rel, .{
                    .source = .walk,
                    .max_bytes = std.math.maxInt(usize),
                }) catch return error.HashMismatch;
                defer src_f.close();
                const src_sha = fsopen.sha256StreamHex(&src_f) catch return error.IoFailed;
                if (!std.mem.eql(u8, &src_sha, &dst_sha)) {
                    std.debug.print("qpk: runtime library mismatch: {s}\n", .{dst});
                    return error.HashMismatch;
                }
                if (out_trusted) |trusted| {
                    const rr = real_root.?;
                    const flat_real_dir = try store.flatPath(a, rr, flat_kind);
                    const flat_real = try std.fmt.allocPrint(a, "{s}/{s}", .{ flat_real_dir, name });
                    const pkg_real_dir = try store.packagePath(a, rr, kind, src.entry);
                    const src_real = try std.fmt.allocPrint(a, "{s}/{s}", .{ pkg_real_dir, src.rel });
                    try insertTrustedPath(allocator, trusted, flat_real);
                    try insertTrustedPath(allocator, trusted, src_real);
                }
            }
        }
    }
}

// The loader searches a flat directory. Every name must have exactly one
// owner, and every copy must match its locked source, including on rollback.
// Read mode opens every package and the flat folder through handles; write mode
// (under the writer lock) keeps `cp` on the package paths.
pub fn runtimeLibraries(allocator: Allocator, root: []const u8, lf: *const manifest.Lockfile, write_io: ?std.Io) !void {
    return runtimeLibrariesImpl(allocator, root, lf, write_io, null);
}

/// Verifies every wired runtime library in read mode and populates `out_trusted` with
/// the exact real paths of each flat-folder copy and its package source file.
/// Caller owns all inserted keys (allocated with `allocator`).
pub fn verifyRuntimeLibrariesTrusted(
    allocator: Allocator,
    root: []const u8,
    lf: *const manifest.Lockfile,
    out_trusted: *std.StringHashMapUnmanaged(void),
) !void {
    return runtimeLibrariesImpl(allocator, root, lf, null, out_trusted);
}

fn kindMatchesFilter(kind: manifest.DepKind, kinds: ?[]const manifest.DepKind) bool {
    const filter = kinds orelse return true;
    for (filter) |k| {
        if (k == kind) return true;
    }
    return false;
}

pub fn verifyGeneration(a: Allocator, root: []const u8, lf: *const manifest.Lockfile) !void {
    return verifyGenerationKinds(a, root, lf, null);
}

pub fn verifyGenerationKinds(
    a: Allocator,
    root: []const u8,
    lf: *const manifest.Lockfile,
    kinds: ?[]const manifest.DepKind,
) !void {
    var st_opt: ?store.Store = store.Store.openRoot(a, root) catch |err| switch (err) {
        error.NotInstalled => null,
        error.PathEscape => return error.PathEscape,
        error.IoFailed => return error.IoFailed,
    };
    defer if (st_opt) |*st| st.close();
    if (st_opt == null) {
        for (lf.entries.items) |e| {
            if (kindMatchesFilter(e.kind, kinds)) return error.HashMismatch;
        }
        return;
    }
    const st = &st_opt.?;
    for (lf.entries.items) |e| {
        if (!kindMatchesFilter(e.kind, kinds)) continue;
        const expected_hex = try manifest.validateLockedPin(&e);
        var pkg = st.openPackage(e.kind, e.name) catch |err| switch (err) {
            error.NotInstalled => return error.NotInstalled,
            error.PathEscape => return error.PathEscape,
            error.IoFailed => return error.IoFailed,
        };
        defer pkg.close();
        // The realpath of the package folder is the containment root for the
        // in-package escaping-symlink check (kept; different invariant).
        const fs_path = try store.packagePath(a, root, e.kind, e.name);
        defer a.free(fs_path);
        const real = try realpathAlloc(a, fs_path);
        defer a.free(real);
        try checkNoEscapingSymlinksDir(a, &pkg, real, "", 0);
        try assertNoGitMetadataFd(a, pkg.fd);
        const digest = try hashTreeFd(a, pkg.fd);
        if (!std.ascii.eqlIgnoreCase(&digest, expected_hex)) return error.HashMismatch;
    }
}

// Compute reachability from project edges, not reference counts. An orphaned
// cycle can still have positive inbound counts at every node.
fn pruneStore(a: Allocator, io: std.Io, lf: *manifest.Lockfile, project: []const u8, removed: []const []const u8, stage: []const u8) !usize {
    try detachRoots(a, lf, project, removed);
    const cwd = std.Io.Dir.cwd();
    for (lf.entries.items) |*e| {
        if (e.required_by.items.len == 0) {
            if (!manifest.isSafeName(e.name)) return error.InvalidPath;
            const path = try store.packagePath(a, stage, e.kind, e.name);
            defer a.free(path);
            try cwd.deleteTree(io, path);
        } else {
            e.transitive = !e.hasRequester(project);
        }
    }
    const before = lf.entries.items.len;
    lf.pruneUnvisited();
    return before - lf.entries.items.len;
}

pub fn installTransactional(
    allocator: Allocator,
    io: std.Io,
    m: *const manifest.Manifest,
    lf: *manifest.Lockfile,
    filter: []const []const u8,
    endpoint: []const u8,
    options: InstallOptions,
) !usize {
    var scratch = std.heap.ArenaAllocator.init(allocator);
    defer scratch.deinit();
    const a = scratch.allocator();
    const cwd = std.Io.Dir.cwd();
    const fd = try activation.acquire(".");
    defer _ = std.c.close(fd);
    try cwd.createDirPath(io, history);
    try cwd.createDirPath(io, live);
    if (lstatFileTypeZ(history) != std.c.S.IFDIR or lstatFileTypeZ(live) != std.c.S.IFDIR) return error.PathEscape;
    try recover(a, io);
    try checkpoint("crash:locked");
    // The CLI reads pins and epoch before entering the project writer lock.
    // Reject stale plans if another installer or rollback finished in that interval.
    const current_epoch = try activation.readEpoch(a, io, history);
    if (options.expected_epoch) |expected| {
        if (expected != current_epoch) return error.InstallConflict;
    }
    const old = readSmall(a, io, manifest.LOCK_FILE) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return err,
    };
    if (old) |bytes| {
        const disk = try manifest.Lockfile.parseFromYaml(a, bytes);
        if (!std.mem.eql(u8, try disk.serialize(a), try lf.serialize(a))) return error.InstallConflict;
    } else if (lf.entries.items.len != 0) return error.InstallConflict;
    try checkpoint("enospc:stage");
    const slot = try activation.temporary(a, history);
    const stage = try childPath(a, slot, "store");
    var retain = false;
    defer {
        if (!retain) cwd.deleteTree(io, slot) catch {};
    }

    // Start from pristine sources on every full install, including local
    // dependencies whose patches have already been applied in the live tree.
    const live_runtime = try std.fmt.allocPrint(a, "{s}/runtime", .{live});
    defer a.free(live_runtime);
    if (filter.len != 0 or options.remove_root != null) {
        try tools.runVoid(a, io, .copy_fs, .{
            .copy_mode = .recursive_no_deref,
            .copy_src = live,
            .copy_dst = stage,
        });
    } else {
        lf.clearRequesters();
        try cwd.createDirPath(io, stage);
        const live_runtime_z = try std.fmt.allocPrintSentinel(a, "{s}", .{live_runtime}, 0);
        defer a.free(live_runtime_z);
        if (lstatFileTypeZ(live_runtime_z.ptr) == std.c.S.IFLNK)
            try tools.runVoid(a, io, .copy_fs, .{
                .copy_mode = .no_deref,
                .copy_src = live_runtime,
                .copy_dst = stage,
            });
    }
    var opts = options;
    opts.store_root = stage;
    opts.enforce_approval = true;
    opts.defer_wiring = true;
    const count = if (options.remove_root) |name|
        try pruneStore(a, io, lf, m.name, &.{name}, stage)
    else
        try installManifestDeps(allocator, io, m, lf, filter, endpoint, opts);
    if (filter.len == 0) {
        lf.pruneUnvisited();
    } else if (options.remove_root == null) {
        _ = try pruneStore(a, io, lf, m.name, &.{}, stage);
    }
    try runtimeLibraries(allocator, stage, lf, io);
    try verifyGeneration(allocator, stage, lf);

    if (options.request) |request| {
        try approval.check(allocator, io, options.home_env, request.digest orelse return error.NoMatchingBuild, true);
        return count;
    }

    // Attribute from the stage store, then serialize the lock with derived canonical paths.
    var stage_store = store.Store.openRoot(a, stage) catch |err| return storeErr(err);
    defer stage_store.close();
    const notices = try lf.generateNotices(a, io, &stage_store, m.name, m.version);
    try activation.writeFileDurable(a, io, try childPath(a, stage, "THIRD_PARTY_NOTICES.md"), notices);
    // A filtered operation can still cover the entire active project.
    const no_extra_roots = for (lf.entries.items) |*entry| {
        if (!entry.hasRequester(m.name)) continue;
        const root = m.findDepConst(entry.name) orelse break false;
        if (!root.matchesEndpoint(endpoint)) break false;
    } else true;
    var resolved_builds = options.run_builds;
    const complete = blk: {
        if (!no_extra_roots) break :blk false;
        const try_modes: []const bool = if (options.remove_root != null and !options.run_builds)
            &.{ false, true }
        else
            &.{options.run_builds};
        for (try_modes) |rb| {
            var probe_opts = options;
            probe_opts.run_builds = rb;
            const ok_mode = for (m.deps.items) |*d| {
                if (!d.matchesEndpoint(endpoint)) continue;
                const e = lf.findEntry(d.name) orelse break false;
                const request = e.request_sha256 orelse break false;
                if (!std.mem.eql(u8, &request, &try requestDigest(a, d, endpoint, probe_opts))) break false;
                if (!e.hasRequester(m.name) or e.kind != d.kind or e.source != d.source) break false;
            } else true;
            if (ok_mode) {
                resolved_builds = rb;
                break :blk true;
            }
        }
        break :blk false;
    };
    lf.resolution = if (complete)
        try lf.fingerprintOrder(m, endpoint, options.device, resolved_builds, options.recipe_digest, options.sort_lists)
    else
        null;
    if (options.expected_fingerprint) |expected| {
        if (lf.resolution == null or !std.mem.eql(u8, &expected, &lf.resolution.?))
            return error.FrozenResolutionMismatch;
    }
    const lock = try lf.serialize(a);
    try activation.writeFileDurable(a, io, try childPath(a, stage, ".qpk-lock"), lock);
    try activation.writeFileDurable(a, io, try childPath(a, stage, ".qpk-previous"), std.fs.path.basename(slot));
    var prior_lock_path: ?[]const u8 = null;
    if (old) |bytes| {
        const slot_lock = try childPath(a, slot, "lock");
        try activation.writeFileDurable(a, io, slot_lock, bytes);
        const hash = try sha256Path(allocator, live);
        const versioned_hash = try manifest.formatTreeDigestV2(a, &hash);
        try activation.writeFileDurable(a, io, try childPath(a, slot, "digest"), versioned_hash);
        prior_lock_path = slot_lock;
    }
    try checkpoint("crash:staged");
    const next_epoch = current_epoch + 1;
    if (options.expected_fingerprint != null) {
        // Frozen CI only publishes the verified store. Preserve the existing
        // lock bytes, metadata and inode, even for a cold installation.
        if (!std.mem.eql(u8, old orelse return error.MissingLock, lock)) return error.FrozenResolutionMismatch;
        try activation.exchangeDurable(a, stage, live);
        try activation.writeEpochDurable(a, io, history, next_epoch);
        retain = true;
        return count;
    }
    publish(a, io, stage, lock, prior_lock_path, next_epoch) catch |err| {
        retain = err == error.RecoveryRequired;
        return err;
    };
    retain = true;
    return count;
}

pub fn rollback(allocator: Allocator, io: std.Io) !void {
    var scratch = std.heap.ArenaAllocator.init(allocator);
    defer scratch.deinit();
    const a = scratch.allocator();
    const fd = try activation.acquire(".");
    defer _ = std.c.close(fd);
    try recover(a, io);
    const current_epoch = try activation.readEpoch(a, io, history);
    const id = readSmall(a, io, live ++ "/.qpk-previous") catch |err| switch (err) {
        error.FileNotFound => return error.NoPreviousInstallation,
        else => return err,
    };
    if (!manifest.isSafeName(id) or !std.mem.startsWith(u8, id, "qpk-")) return error.PathEscape;
    const slot = try childPath(a, history, id);
    const stage = try childPath(a, slot, "store");
    if (lstatFileTypeZ(history) != std.c.S.IFDIR or lstatFileTypeZ(slot.ptr) != std.c.S.IFDIR or
        lstatFileTypeZ(stage.ptr) != std.c.S.IFDIR) return error.PathEscape;
    const bytes = readSmall(a, io, try childPath(a, slot, "lock")) catch return error.NoPreviousInstallation;
    const digest = try readSmall(a, io, try childPath(a, slot, "digest"));
    const expected_hex = try manifest.requireTreeDigestV2(std.mem.trim(u8, digest, " \t\r\n"), id);
    const actual = try sha256Path(allocator, stage);
    if (!std.ascii.eqlIgnoreCase(expected_hex, &actual)) return error.HashMismatch;
    const lf = try manifest.Lockfile.parseFromYaml(a, bytes);
    try verifyGeneration(allocator, stage, &lf);
    try runtimeLibraries(allocator, stage, &lf, null);
    try publish(a, io, stage, bytes, try childPath(a, stage, ".qpk-lock"), current_epoch + 1);
}
