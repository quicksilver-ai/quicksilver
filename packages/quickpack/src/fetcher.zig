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
const qsyaml = @import("qsyaml");
const builtin = @import("builtin");
const fsopen = @import("fsopen");
const backend_catalog = @import("backend_catalog");
const command_text = @import("command_text.zig");
const process_scope = @import("process_scope.zig");
const lock_reader = @import("lock_reader.zig");
const manifest = @import("manifest.zig");
const scanner = @import("scanner.zig");
const semver = @import("semver.zig");
const adapter = @import("adapter.zig");
const license = @import("license.zig");
const one_tree = @import("one_tree.zig");
const approval = @import("approval.zig");
const home_env_mod = @import("home_env.zig");
const address_mod = @import("address.zig");
const logins = @import("logins.zig");
const patcher = @import("patcher.zig");
const patchsrc = @import("patchsrc.zig");
const short_names = @import("short_names.zig");
const store = @import("store.zig");
const dep_manifest = @import("dep_manifest.zig");
const tools = @import("tools.zig");
const global_store = @import("global_store.zig");
const receipt_mod = @import("receipt.zig");
const release_fetch = @import("release_fetch.zig");
const trust = @import("trust.zig");
const binary_inspect = @import("binary_inspect.zig");
const zig_preflight = @import("zig_preflight.zig");

const Allocator = std.mem.Allocator;

var staging_counter: u64 = 0;

pub const FetchError = error{
    MissingSourceField,
    InvalidSubdir,
    SubdirNotFound,
    PathEscape,
    PathTooLong,
    GitMetadataPath,
    SecurityScanFailed,
    NotStandalonePackage,
    BuildApprovalRequired,
    InvalidVersion,
    VersionResolutionFailed,
    RefMoved,
    RevNotCommit,
    DependencyVersionConflict,
    DuplicateDependency,
    RegistryNameTaken,
    InvalidTransitiveManifest,
    InvalidAdapter,
    ReservedOutputKey,
    PatchFailed,
    CommandFailed,
    ToolNotFound,
    Exited,
    Signaled,
    OutputTooLarge,
    TimedOut,
    Stalled,
    WantsTerminal,
    InsecureUrl,
    InvalidSecret,
    InvalidLoginFile,
    LoginFileReadableByOthers,
    ReservedEnvKey,
    HashMismatch,
    LockedCommitMismatch,
    LockFlagConflict,
    AmbiguousPrebuiltAsset,
    InvalidReleaseSignature,
    UnsignedPublisherSource,
    ZigToolchainMissing,
    ZigVersionMismatch,
    XcodeMissing,
    UnpinnedDependency,
    UnpinnedLockEntry,
    UnboundEdge,
    ShortCommitSha,
    LegacyLockfile,
    LegacyDigest,
    UnsupportedDigestAlgorithm,
    InvalidLockfile,
    UnsupportedArchive,
    UnsupportedBackendLibrary,
    UnsupportedTargetOs,
    UnsupportedEndpoint,
    ArchiveTooLarge,
    StoreCorrupted,
    StoreMiss,
    InvalidReceipt,
    ResolutionDrift,
    InvalidBinEntry,
    BinTargetNotFound,
    BinTargetNotRegular,
    BinTargetNotExecutable,
    NoSpace,
    IoFailed,
    OutOfMemory,
};

fn mapGlobalStoreErr(err: global_store.Error) FetchError {
    return switch (err) {
        error.OutOfMemory => FetchError.OutOfMemory,
        error.PathEscape => FetchError.PathEscape,
        error.StoreCorrupted => FetchError.StoreCorrupted,
        error.NoSpace => FetchError.NoSpace,
        error.InvalidHome, error.ReadOnlyStore, error.AccessDenied, error.IoFailed => FetchError.IoFailed,
    };
}

/// Fixed project-level history and partial download directory names owned by
/// `installTransactional` & `gc.collect` (outside per-run `.qpk-history/qpk-XXXXXX`
/// transaction slots so interrupted downloads resume).
pub const HISTORY_DIR = ".qpk-history";
pub const HF_PARTIAL_DIR_NAME = ".partial";
pub const HF_PARTIAL_ROOT = HISTORY_DIR ++ "/" ++ HF_PARTIAL_DIR_NAME;

/// Upper size cap for extra files overlaid from another commit-pinned HF repository
/// (e.g. `tokenizer.json`), preventing a rogue redirect from filling disk before SHA-256 verification.
pub const HF_EXTRA_FILE_MAX_BYTES: u64 = 64 * 1024 * 1024;

const HfTreeItem = struct {
    fpath: []const u8,
    max_filesize: ?u64,
    lfs_oid: ?[]const u8,
};

fn hfHashField(h: *std.crypto.hash.sha2.Sha256, bytes: []const u8) void {
    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, @intCast(bytes.len), .little);
    h.update(&len_le);
    h.update(bytes);
}

/// Deterministic 16-hex prefix identifying an HF `(repo, subdir)` independent of commit/pins,
/// used to sweep stale partials from earlier revisions or pin sets on successful install.
pub fn computeHfRepoTag(repo: []const u8, subdir: ?[]const u8) [16]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("qpk-hf-repo-v1\x00");
    hfHashField(&h, repo);
    hfHashField(&h, subdir orelse "");
    var digest: [32]u8 = undefined;
    h.final(&digest);
    return std.fmt.bytesToHex(digest[0..8], .lower);
}

/// Deterministic 32-hex partial staging directory key for a Hugging Face pack fetch,
/// scoped to `(repo, rev, subdir, files, pinned_files)` so interrupted downloads resume
/// in place without colliding across revisions or pin sets.
pub fn computeHfPartialKey(
    allocator: Allocator,
    repo: []const u8,
    rev: []const u8,
    subdir: ?[]const u8,
    files: []const []u8,
    pinned_files: []const manifest.PinnedFile,
) Allocator.Error![32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("qpk-hf-partial-v1\x00");
    hfHashField(&h, repo);
    hfHashField(&h, rev);
    hfHashField(&h, subdir orelse "");

    if (files.len > 0) {
        const order = try allocator.alloc(usize, files.len);
        defer allocator.free(order);
        for (order, 0..) |*slot, i| slot.* = i;
        std.mem.sort(usize, order, files, struct {
            fn lessThan(items: []const []u8, x: usize, y: usize) bool {
                return std.mem.lessThan(u8, items[x], items[y]);
            }
        }.lessThan);
        hfHashField(&h, "files");
        for (order) |idx| hfHashField(&h, files[idx]);
    }
    if (pinned_files.len > 0) {
        const order = try allocator.alloc(usize, pinned_files.len);
        defer allocator.free(order);
        for (order, 0..) |*slot, i| slot.* = i;
        std.mem.sort(usize, order, pinned_files, struct {
            fn lessThan(items: []const manifest.PinnedFile, x: usize, y: usize) bool {
                return std.mem.lessThan(u8, items[x].dest, items[y].dest);
            }
        }.lessThan);
        hfHashField(&h, "pinned");
        for (order) |idx| {
            const pf = pinned_files[idx];
            hfHashField(&h, pf.dest);
            hfHashField(&h, &pf.sha256);
            hfHashField(&h, pf.source_repo orelse "");
            hfHashField(&h, pf.source_rev orelse "");
            hfHashField(&h, pf.source_path orelse "");
        }
    }

    var digest: [32]u8 = undefined;
    h.final(&digest);
    return std.fmt.bytesToHex(digest[0..16], .lower);
}

fn regularFileSizeAt(allocator: Allocator, dir_fd: fsopen.Fd, rel_path: []const u8) FetchError!?u64 {
    const st_opt = fsopen.statOptional(allocator, dir_fd, rel_path, .{
        .source = .project,
        .max_bytes = 0,
    }, .file) catch |err| return hashMapFsErr(err);
    return if (st_opt) |st| st.size else null;
}

fn unlinkFileIfExistsAt(allocator: Allocator, dir_fd: fsopen.Fd, rel_path: []const u8) FetchError!void {
    if (std.mem.lastIndexOfScalar(u8, rel_path, '/')) |slash| {
        const parent_rel = rel_path[0..slash];
        const leaf = rel_path[slash + 1 ..];
        const parent_st = fsopen.statOptional(allocator, dir_fd, parent_rel, .{
            .source = .project,
            .max_bytes = 0,
        }, .directory) catch |err| return hashMapFsErr(err);
        if (parent_st == null) return;
        var pdir = fsopen.openDirBeneath(allocator, dir_fd, parent_rel) catch |err| return hashMapFsErr(err);
        defer pdir.close();
        const st_opt = fsopen.statOptional(allocator, pdir.fd, leaf, .{
            .source = .project,
            .max_bytes = 0,
        }, .file) catch |err| return hashMapFsErr(err);
        if (st_opt != null) {
            const leaf_z = try allocator.dupeSentinel(u8, leaf, 0);
            defer allocator.free(leaf_z);
            try unlinkatWithWritableParent(pdir.fd, leaf_z, false);
        }
        return;
    }
    const st_opt = fsopen.statOptional(allocator, dir_fd, rel_path, .{
        .source = .project,
        .max_bytes = 0,
    }, .file) catch |err| return hashMapFsErr(err);
    if (st_opt != null) {
        const leaf_z = try allocator.dupeSentinel(u8, rel_path, 0);
        defer allocator.free(leaf_z);
        try unlinkatWithWritableParent(dir_fd, leaf_z, false);
    }
}

/// Computes the isolated relative `.part` path (`parts/<sha256(rel_dest)>.part`) inside
/// an HF partial staging directory so in-flight `.part` files can never collide with real
/// repository filenames (such as `foo.part` alongside `foo`).
pub fn hfPartRelPath(rel_dest: []const u8) [6 + 64 + 5]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(rel_dest, &digest, .{});
    const hex = std.fmt.bytesToHex(digest, .lower);
    var out: [6 + 64 + 5]u8 = undefined;
    @memcpy(out[0..6], "parts/");
    @memcpy(out[6..70], &hex);
    @memcpy(out[70..75], ".part");
    return out;
}

fn shouldResetPartialOnResumeFailure(status: tools.Status, http_code_raw: []const u8) bool {
    const code = switch (status) {
        .exited => |c| c,
        else => return false,
    };
    // curl 33 = CURLE_RANGE_ERROR (server does not support byte ranges),
    // curl 36 = CURLE_BAD_DOWNLOAD_RESUME (cannot resume at offset).
    if (code == 33 or code == 36) return true;
    // curl 22 = CURLE_HTTP_RETURNED_ERROR (-f): unlink and restart from byte 0 ONLY
    // on HTTP 416 (Range Not Satisfiable); preserve `.part` on 5xx/429/401/403/404.
    if (code == 22) {
        const trimmed = std.mem.trim(u8, http_code_raw, " \t\r\n");
        return std.mem.eql(u8, trimmed, "416");
    }
    // Preserve `.part` on ENOSPC/write error (23), partial transfer (18),
    // timeout (28), SSL/network errors (35, 56, 6, 7), etc.
    return false;
}

const DOWNLOAD_MAX_ATTEMPTS: u8 = 3;

fn isSuccessfulDownloadOk(status: tools.Status, http_code_raw: []const u8, allow_206: bool) bool {
    const exited_zero = switch (status) {
        .exited => |c| c == 0,
        else => false,
    };
    return exited_zero and tools.isSuccessfulDownloadHttpCode(http_code_raw, allow_206);
}

fn shouldPreserveFreshPartialOnError(status: tools.Status, http_code_raw: []const u8) bool {
    // Only preserve a fresh `.part` after an interrupted 200/206 transfer (e.g. curl 18);
    // never keep a `.part` on HTTP errors (404/403/416/503/000) or max-filesize (curl 63).
    switch (status) {
        .exited => |c| if (c == 63) return false,
        else => {},
    }
    return tools.isSuccessfulDownloadHttpCode(http_code_raw, true);
}

/// Single retry classifier for both `.hf_download` and `.url_download` (#1595):
/// retries network errors, cut bodies (curl 18), HTTP 5xx, and HTTP 429;
/// never retries HTTP 404 or other 4xx, write/ENOSPC errors (23), or max-filesize (63).
pub fn isTransientDownloadFailure(status: tools.Status, http_code_raw: []const u8) bool {
    switch (status) {
        .timed_out => return true,
        .exited => |code| {
            if (tools.parseDownloadHttpCode(http_code_raw)) |http_code| {
                if (http_code == 429 or (http_code >= 500 and http_code <= 599)) return true;
                if (http_code >= 400 and http_code <= 499) return false;
            }
            return switch (code) {
                6, 7, 18, 28, 35, 52, 56 => true,
                else => false,
            };
        },
        .signaled, .stopped, .unknown => return false,
    }
}

fn downloadRetryWait(attempt: u8) void {
    const wait_ms: u64 = if (builtin.is_test) 5 else @as(u64, attempt + 1) * 250;
    const req: std.c.timespec = .{
        .sec = @intCast(wait_ms / 1000),
        .nsec = @intCast((wait_ms % 1000) * std.time.ns_per_ms),
    };
    _ = std.c.nanosleep(&req, null);
}

fn stderrTailLine(stderr_raw: []const u8) []const u8 {
    const trimmed = std.mem.trim(u8, stderr_raw, " \t\r\n");
    if (trimmed.len == 0) return "";
    const line = if (std.mem.lastIndexOfScalar(u8, trimmed, '\n')) |nl|
        std.mem.trim(u8, trimmed[nl + 1 ..], " \t\r")
    else
        trimmed;
    return if (line.len > 240) line[0..240] else line;
}

/// Formats a clear diagnostic line naming the target, HTTP status, curl exit status,
/// whether a partial file was kept for resume, and the curl stderr tail.
pub fn formatDownloadFailureAlloc(
    allocator: Allocator,
    label: []const u8,
    status: tools.Status,
    http_code_raw: []const u8,
    stderr_raw: []const u8,
    preserved_part: bool,
) Allocator.Error![]u8 {
    var code_buf: [3]u8 = undefined;
    const code_str: []const u8 = if (tools.parseDownloadHttpCode(http_code_raw)) |c| blk: {
        code_buf[0] = '0' + @as(u8, @intCast((c / 100) % 10));
        code_buf[1] = '0' + @as(u8, @intCast((c / 10) % 10));
        code_buf[2] = '0' + @as(u8, @intCast(c % 10));
        break :blk code_buf[0..];
    } else "000";

    const status_str = switch (status) {
        .exited => |c| try std.fmt.allocPrint(allocator, "curl exit {d}", .{c}),
        .signaled => |s| try std.fmt.allocPrint(allocator, "curl signal {d}", .{s}),
        .stopped => |s| try std.fmt.allocPrint(allocator, "curl stopped {d}", .{s}),
        .timed_out => try allocator.dupe(u8, "curl timed out"),
        .unknown => |u| try std.fmt.allocPrint(allocator, "curl status {d}", .{u}),
    };
    defer allocator.free(status_str);

    const resume_note = if (preserved_part) " (partial kept; rerun to resume)" else "";
    const shown: address_mod.WithoutLogins = .{ .text = label };
    const tail = stderrTailLine(stderr_raw);
    if (tail.len > 0) {
        return std.fmt.allocPrint(
            allocator,
            "qpk: download of '{f}' failed: HTTP {s} ({s}){s}: {s}",
            .{ shown, code_str, status_str, resume_note, tail },
        );
    }
    return std.fmt.allocPrint(
        allocator,
        "qpk: download of '{f}' failed: HTTP {s} ({s}){s}",
        .{ shown, code_str, status_str, resume_note },
    );
}

fn reportDownloadFailure(
    allocator: Allocator,
    label: []const u8,
    status: tools.Status,
    http_code_raw: []const u8,
    stderr_raw: []const u8,
    preserved_part: bool,
) Allocator.Error!void {
    const msg = try formatDownloadFailureAlloc(allocator, label, status, http_code_raw, stderr_raw, preserved_part);
    defer allocator.free(msg);
    std.debug.print("{s}\n", .{msg});
}

fn mapResumeFailureErr(status: tools.Status) FetchError {
    return switch (status) {
        .timed_out => FetchError.TimedOut,
        .signaled, .stopped => FetchError.Signaled,
        .exited, .unknown => FetchError.Exited,
    };
}

fn verifyPartWithinCap(
    allocator: Allocator,
    dep_name: []const u8,
    partial_dir_fd: fsopen.Fd,
    rel_part: []const u8,
    rel_dest: []const u8,
    max_filesize: ?u64,
) FetchError!void {
    const cap = max_filesize orelse return;
    const got_sz = (try regularFileSizeAt(allocator, partial_dir_fd, rel_part)) orelse return FetchError.IoFailed;
    if (got_sz > cap) {
        try unlinkFileIfExistsAt(allocator, partial_dir_fd, rel_part);
        std.debug.print(
            "qpk: Hugging Face file '{s}' ({s}) exceeded max size ({d} > {d} bytes)\n",
            .{ dep_name, rel_dest, got_sz, cap },
        );
        return FetchError.OutputTooLarge;
    }
}

fn sweepStaleHfPartialsForRepo(allocator: Allocator, partial_parent_fd: fsopen.Fd, repo_tag: *const [16]u8) FetchError!void {
    const prefix = try std.fmt.allocPrint(allocator, "hf-{s}-", .{repo_tag});
    defer allocator.free(prefix);

    var stale: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (stale.items) |name| allocator.free(name);
        stale.deinit(allocator);
    }

    var it = fsopen.iterate(allocator, partial_parent_fd) catch |err| return hashMapFsErr(err);
    defer it.deinit();
    while (it.next() catch |err| return hashMapFsErr(err)) |entry| {
        if (entry.kind != .directory) continue;
        if (!std.mem.startsWith(u8, entry.name, prefix)) continue;
        try stale.append(allocator, try allocator.dupe(u8, entry.name));
    }
    for (stale.items) |name| {
        _ = fsopen.removeTreeAt(allocator, partial_parent_fd, name) catch |err| return hashMapFsErr(err);
    }
}

fn renameRelAt(allocator: Allocator, dir_fd: fsopen.Fd, src_rel: []const u8, dst_rel: []const u8) FetchError!void {
    const src_z = try allocator.dupeSentinel(u8, src_rel, 0);
    defer allocator.free(src_z);
    const dst_z = try allocator.dupeSentinel(u8, dst_rel, 0);
    defer allocator.free(dst_z);
    fsopen.renameAtZ(dir_fd, src_z, dir_fd, dst_z) catch |err| return ioErr(err);
}

fn extractHfTreeItem(dep_name: []const u8, rel_dest: []const u8, fpath: []const u8, item_obj: std.json.ObjectMap) FetchError!HfTreeItem {
    const max_filesize: ?u64 = blk_sz: {
        if (item_obj.get("size")) |sz| {
            if (sz == .integer and sz.integer >= 0) break :blk_sz @intCast(sz.integer);
        }
        if (item_obj.get("lfs")) |lv| {
            if (lv == .object) {
                if (lv.object.get("size")) |lsz| {
                    if (lsz == .integer and lsz.integer >= 0) break :blk_sz @intCast(lsz.integer);
                }
            }
        }
        break :blk_sz null;
    };

    var lfs_oid: ?[]const u8 = null;
    if (item_obj.get("lfs")) |lfs_val| {
        if (lfs_val != .null) {
            if (lfs_val != .object) {
                std.debug.print("qpk: Hugging Face LFS metadata malformed for '{s}' ({s})\n", .{ dep_name, rel_dest });
                return FetchError.HashMismatch;
            }
            const oid_val = lfs_val.object.get("oid") orelse {
                std.debug.print("qpk: Hugging Face LFS entry missing oid for '{s}' ({s})\n", .{ dep_name, rel_dest });
                return FetchError.HashMismatch;
            };
            if (oid_val != .string or !manifest.validDigest(oid_val.string)) {
                std.debug.print("qpk: Hugging Face LFS entry has invalid oid for '{s}' ({s})\n", .{ dep_name, rel_dest });
                return FetchError.HashMismatch;
            }
            lfs_oid = oid_val.string;
        }
    }

    return .{
        .fpath = fpath,
        .max_filesize = max_filesize,
        .lfs_oid = lfs_oid,
    };
}

/// One file to load with `downloadHfFileResumable`. Only `url` is owned.
const HfDownload = struct {
    dest: []const u8,
    url: []u8,
    sha256: ?[]const u8,
    expected_size: ?u64,
    max_filesize: ?u64,
};

/// Hugging Face lists the files of a repository in pages.
const MAX_HF_LIST_PAGES: usize = 100;

/// The complete file list of a Hugging Face repository at one commit.
const HfFileList = struct {
    /// These point into `pages`.
    items: std.ArrayListUnmanaged(std.json.Value) = .empty,
    pages: std.ArrayListUnmanaged(std.json.Parsed(std.json.Value)) = .empty,

    fn deinit(self: *HfFileList, allocator: Allocator) void {
        for (self.pages.items) |*p| p.deinit();
        self.pages.deinit(allocator);
        self.items.deinit(allocator);
    }

    /// Adds one response, headers included. Returns the URL of the next page, or null after the last one.
    fn addPage(self: *HfFileList, allocator: Allocator, hf_base: []const u8, raw: []const u8) FetchError!?[]u8 {
        const resp = release_fetch.parseHttpResponse(raw) catch |err| return mapReleaseFetchErr(err);
        if (resp.status_code != 200) return FetchError.CommandFailed;
        if (resp.next_link) |next| release_fetch.validateNextPageUrl(hf_base, next) catch |err| {
            std.debug.print("qpk: the next page of the Hugging Face file list is on another server: '{s}'\n", .{next});
            return mapReleaseFetchErr(err);
        };

        var page = qsyaml.json.parseFromSlice(std.json.Value, allocator, resp.body, .{}) catch |err| switch (err) {
            error.OutOfMemory => return FetchError.OutOfMemory,
            else => return FetchError.IoFailed,
        };
        {
            errdefer page.deinit();
            if (page.value != .array) return FetchError.IoFailed;
            try self.pages.append(allocator, page);
        }
        try self.items.appendSlice(allocator, page.value.array.items);
        return if (resp.next_link) |next| try allocator.dupe(u8, next) else null;
    }
};

/// Reads the file list to its end, so that a caller never installs a part of the files.
fn fetchHfFileList(allocator: Allocator, io: std.Io, hf_base: []const u8, repo: []const u8, rev: []const u8, tool_env: tools.EnvLookup) FetchError!HfFileList {
    var list: HfFileList = .{};
    errdefer list.deinit(allocator);
    var url = try std.fmt.allocPrint(allocator, "{s}/api/models/{s}/tree/{s}?recursive=true", .{ hf_base, repo, rev });
    defer allocator.free(url);
    for (0..MAX_HF_LIST_PAGES) |_| {
        var res = try tools.run(allocator, io, .hf_api, .{ .url = url, .include_headers = true, .env_lookup = tool_env });
        defer res.deinit(allocator);
        const next = (try list.addPage(allocator, hf_base, res.stdout)) orelse return list;
        allocator.free(url);
        url = next;
    }
    std.debug.print("qpk: the Hugging Face file list of '{s}' has more than {d} pages\n", .{ repo, MAX_HF_LIST_PAGES });
    return FetchError.CommandFailed;
}

/// The download URL of one file. Characters like `#`, `?` and `%` in `path` must not change which file it names.
fn hfFileUrlAlloc(allocator: Allocator, hf_base: []const u8, repo: []const u8, rev: []const u8, path: []const u8) Allocator.Error![]u8 {
    var url: std.ArrayListUnmanaged(u8) = .empty;
    errdefer url.deinit(allocator);
    try url.print(allocator, "{s}/{s}/resolve/{s}/", .{ hf_base, repo, rev });
    for (path) |c| {
        if (std.ascii.isAlphanumeric(c) or std.mem.indexOfScalar(u8, "/-._~", c) != null) {
            try url.append(allocator, c);
        } else {
            try url.print(allocator, "%{X:0>2}", .{c});
        }
    }
    return url.toOwnedSlice(allocator);
}

/// Downloads a single Hugging Face file into `<partial_dir>/tree/<rel_dest>` via isolated
/// `<partial_dir>/parts/<sha256(rel_dest)>.part` with:
/// - Files WITH a cryptographic `expected_sha256` (from `files:` pin map or HF `lfs.oid`):
///   1. Skip when `tree/<rel_dest>` is already present and passes SHA-256.
///   2. Zero-network promote when `parts/<sha>.part` is already complete and passes SHA-256.
///   3. Byte-range resume (`curl -C -`) when a partial `.part` exists from an interrupted run.
///   4. Automatic single clean retry from byte 0 ONLY on Range/resume errors (HTTP 416, curl 33/36)
///      or SHA-256 mismatch of a resumed prefix; transient network/5xx/write/ENOSPC errors preserve
///      `.part` intact so multi-GiB progress is never lost.
///   5. Exact post-download `max_filesize` enforcement (independent of curl's redirect headroom
///      or chunked-transfer handling).
/// - Files WITHOUT a SHA-256 (unpinned non-LFS metadata in list-form `files:` packs):
///   always fetched cleanly from byte 0 (never trusted on size match alone).
fn downloadHfFileResumable(
    allocator: Allocator,
    io: std.Io,
    dep_name: []const u8,
    partial_dir: []const u8,
    partial_dir_fd: fsopen.Fd,
    rel_dest: []const u8,
    dl_url: []const u8,
    expected_sha256: ?[]const u8,
    expected_size: ?u64,
    max_filesize: ?u64,
    tool_env: tools.EnvLookup,
    lock_fd: ?fsopen.Fd,
) FetchError!void {
    const rel_part_buf = hfPartRelPath(rel_dest);
    const rel_part: []const u8 = &rel_part_buf;
    const rel_final = try std.fmt.allocPrint(allocator, "tree/{s}", .{rel_dest});
    defer allocator.free(rel_final);
    const final_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ partial_dir, rel_final });
    defer allocator.free(final_path);
    const part_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ partial_dir, rel_part });
    defer allocator.free(part_path);

    {
        var parts_d = fsopen.makeDirBeneath(allocator, partial_dir_fd, "parts", .{
            .source = .project,
            .max_bytes = 0,
        }) catch |err| return hashMapFsErr(err);
        parts_d.close();
    }
    if (std.mem.lastIndexOfScalar(u8, rel_final, '/')) |slash| {
        var parent_d = fsopen.makeDirBeneath(allocator, partial_dir_fd, rel_final[0..slash], .{
            .source = .project,
            .max_bytes = 0,
        }) catch |err| return hashMapFsErr(err);
        parent_d.close();
    }

    // Unpinned non-LFS file (no cryptographic hash): never skip or resume on size alone.
    if (expected_sha256 == null) {
        try unlinkFileIfExistsAt(allocator, partial_dir_fd, rel_final);
        var attempt: u8 = 0;
        while (attempt < DOWNLOAD_MAX_ATTEMPTS) : (attempt += 1) {
            try unlinkFileIfExistsAt(allocator, partial_dir_fd, rel_part);
            var dl_status: tools.Status = .{ .unknown = 0 };
            var dl_res = try tools.run(allocator, io, .hf_download, .{
                .url = dl_url,
                .out_path = part_path,
                .max_filesize = max_filesize,
                .resume_partial = false,
                .out_status = &dl_status,
                .env_lookup = tool_env,
                .inherit_lock_fd = lock_fd,
            });
            defer dl_res.deinit(allocator);
            if (isSuccessfulDownloadOk(dl_status, dl_res.stdout, false)) break;
            try unlinkFileIfExistsAt(allocator, partial_dir_fd, rel_part);
            if (attempt + 1 < DOWNLOAD_MAX_ATTEMPTS and isTransientDownloadFailure(dl_status, dl_res.stdout)) {
                downloadRetryWait(attempt);
                continue;
            }
            try reportDownloadFailure(allocator, rel_dest, dl_status, dl_res.stdout, dl_res.stderr, false);
            return mapResumeFailureErr(dl_status);
        }
        try verifyPartWithinCap(allocator, dep_name, partial_dir_fd, rel_part, rel_dest, max_filesize);
        try renameRelAt(allocator, partial_dir_fd, rel_part, rel_final);
        return;
    }
    const exp = expected_sha256.?;

    // Step 1: already-completed file in partial staging dir -> skip network only on SHA-256 match
    // and cap compliance.
    if (try regularFileSizeAt(allocator, partial_dir_fd, rel_final)) |done_sz| {
        const within_cap = max_filesize == null or done_sz <= max_filesize.?;
        if (within_cap) {
            const got = try sha256File(allocator, final_path);
            if (std.ascii.eqlIgnoreCase(exp, &got)) {
                try unlinkFileIfExistsAt(allocator, partial_dir_fd, rel_part);
                return;
            }
        }
        try unlinkFileIfExistsAt(allocator, partial_dir_fd, rel_final);
    }

    // Step 2+3: bounded retry loop (up to 3 attempts); each attempt re-checks `.part` so
    // an interrupted 200/206 transfer resumes via `curl -C -` on the next attempt.
    var did_resume = false;
    var attempt: u8 = 0;
    while (attempt < DOWNLOAD_MAX_ATTEMPTS) : (attempt += 1) {
        var existing_part_size: u64 = 0;
        if (try regularFileSizeAt(allocator, partial_dir_fd, rel_part)) |part_sz| {
            if (part_sz == 0) {
                try unlinkFileIfExistsAt(allocator, partial_dir_fd, rel_part);
            } else if (max_filesize != null and part_sz > max_filesize.?) {
                try unlinkFileIfExistsAt(allocator, partial_dir_fd, rel_part);
            } else {
                if (expected_size == null or part_sz == expected_size.?) {
                    const got = try sha256File(allocator, part_path);
                    if (std.ascii.eqlIgnoreCase(exp, &got)) {
                        try renameRelAt(allocator, partial_dir_fd, rel_part, rel_final);
                        return;
                    }
                }
                if (expected_size != null and part_sz >= expected_size.?) {
                    try unlinkFileIfExistsAt(allocator, partial_dir_fd, rel_part);
                } else {
                    existing_part_size = part_sz;
                }
            }
        }

        did_resume = existing_part_size > 0;
        if (did_resume) {
            var resume_status: tools.Status = .{ .unknown = 0 };
            var resume_res = try tools.run(allocator, io, .hf_download, .{
                .url = dl_url,
                .out_path = part_path,
                .max_filesize = max_filesize,
                .resume_partial = true,
                .out_status = &resume_status,
                .env_lookup = tool_env,
                .inherit_lock_fd = lock_fd,
            });
            defer resume_res.deinit(allocator);
            if (isSuccessfulDownloadOk(resume_status, resume_res.stdout, true)) break;

            if (!shouldResetPartialOnResumeFailure(resume_status, resume_res.stdout)) {
                // Preserve `.part` on transient/5xx/write/ENOSPC errors!
                if (attempt + 1 < DOWNLOAD_MAX_ATTEMPTS and isTransientDownloadFailure(resume_status, resume_res.stdout)) {
                    downloadRetryWait(attempt);
                    continue;
                }
                try reportDownloadFailure(allocator, rel_dest, resume_status, resume_res.stdout, resume_res.stderr, true);
                return mapResumeFailureErr(resume_status);
            }
            // Range/resume error (HTTP 416, curl 33/36): reset `.part` and retry once from byte 0.
            try unlinkFileIfExistsAt(allocator, partial_dir_fd, rel_part);
            did_resume = false;
            var retry_status: tools.Status = .{ .unknown = 0 };
            var retry_res = try tools.run(allocator, io, .hf_download, .{
                .url = dl_url,
                .out_path = part_path,
                .max_filesize = max_filesize,
                .resume_partial = false,
                .out_status = &retry_status,
                .env_lookup = tool_env,
                .inherit_lock_fd = lock_fd,
            });
            defer retry_res.deinit(allocator);
            if (isSuccessfulDownloadOk(retry_status, retry_res.stdout, false)) break;

            const kept = shouldPreserveFreshPartialOnError(retry_status, retry_res.stdout);
            if (!kept) {
                try unlinkFileIfExistsAt(allocator, partial_dir_fd, rel_part);
            }
            if (attempt + 1 < DOWNLOAD_MAX_ATTEMPTS and isTransientDownloadFailure(retry_status, retry_res.stdout)) {
                downloadRetryWait(attempt);
                continue;
            }
            try reportDownloadFailure(allocator, rel_dest, retry_status, retry_res.stdout, retry_res.stderr, kept);
            return mapResumeFailureErr(retry_status);
        } else {
            var dl_status: tools.Status = .{ .unknown = 0 };
            var dl_res = try tools.run(allocator, io, .hf_download, .{
                .url = dl_url,
                .out_path = part_path,
                .max_filesize = max_filesize,
                .resume_partial = false,
                .out_status = &dl_status,
                .env_lookup = tool_env,
                .inherit_lock_fd = lock_fd,
            });
            defer dl_res.deinit(allocator);
            if (isSuccessfulDownloadOk(dl_status, dl_res.stdout, false)) break;

            const kept = shouldPreserveFreshPartialOnError(dl_status, dl_res.stdout);
            if (!kept) {
                try unlinkFileIfExistsAt(allocator, partial_dir_fd, rel_part);
            }
            if (attempt + 1 < DOWNLOAD_MAX_ATTEMPTS and isTransientDownloadFailure(dl_status, dl_res.stdout)) {
                downloadRetryWait(attempt);
                continue;
            }
            try reportDownloadFailure(allocator, rel_dest, dl_status, dl_res.stdout, dl_res.stderr, kept);
            return mapResumeFailureErr(dl_status);
        }
    }

    // Step 3b: enforce exact `max_filesize` cap post-download (never allow redirect headroom or
    // chunked responses without Content-Length to exceed the exact byte cap).
    try verifyPartWithinCap(allocator, dep_name, partial_dir_fd, rel_part, rel_dest, max_filesize);

    // Step 4: verify SHA-256 on `.part`; if a resumed prefix was corrupt, retry once cleanly from byte 0.
    const got = try sha256File(allocator, part_path);
    if (!std.ascii.eqlIgnoreCase(exp, &got)) {
        if (did_resume) {
            try unlinkFileIfExistsAt(allocator, partial_dir_fd, rel_part);
            var retry_status: tools.Status = .{ .unknown = 0 };
            var retry_res = try tools.run(allocator, io, .hf_download, .{
                .url = dl_url,
                .out_path = part_path,
                .max_filesize = max_filesize,
                .resume_partial = false,
                .out_status = &retry_status,
                .env_lookup = tool_env,
                .inherit_lock_fd = lock_fd,
            });
            defer retry_res.deinit(allocator);
            if (!isSuccessfulDownloadOk(retry_status, retry_res.stdout, false)) {
                const kept = shouldPreserveFreshPartialOnError(retry_status, retry_res.stdout);
                if (!kept) {
                    try unlinkFileIfExistsAt(allocator, partial_dir_fd, rel_part);
                }
                try reportDownloadFailure(allocator, rel_dest, retry_status, retry_res.stdout, retry_res.stderr, kept);
                return mapResumeFailureErr(retry_status);
            }
            try verifyPartWithinCap(allocator, dep_name, partial_dir_fd, rel_part, rel_dest, max_filesize);
            const got_retry = try sha256File(allocator, part_path);
            if (!std.ascii.eqlIgnoreCase(exp, &got_retry)) {
                try unlinkFileIfExistsAt(allocator, partial_dir_fd, rel_part);
                std.debug.print("qpk: Hugging Face SHA-256 mismatch for '{s}' ({s}): expected {s}, got {s}\n", .{ dep_name, rel_dest, exp, got_retry });
                return FetchError.HashMismatch;
            }
        } else {
            try unlinkFileIfExistsAt(allocator, partial_dir_fd, rel_part);
            std.debug.print("qpk: Hugging Face SHA-256 mismatch for '{s}' ({s}): expected {s}, got {s}\n", .{ dep_name, rel_dest, exp, got });
            return FetchError.HashMismatch;
        }
    }

    // Step 5: atomically promote verified `.part` -> `tree/<rel_dest>` inside partial staging dir.
    try renameRelAt(allocator, partial_dir_fd, rel_part, rel_final);
}

fn deleteRelTreeFsopen(allocator: Allocator, rel_path: []const u8) FetchError!void {
    fsopen.deleteTreePath(allocator, rel_path) catch |err| return hashMapFsErr(err);
}

fn movePartialTreeToInstall(allocator: Allocator, partial_dir_fd: fsopen.Fd, dst_rel: []const u8) FetchError!void {
    try deleteRelTreeFsopen(allocator, dst_rel);
    const dst_parent = parentDirOf(dst_rel);
    const dst_leaf = std.fs.path.basename(dst_rel);
    var dst_pdir = store.Dir.openPath(allocator, dst_parent) catch |err| return hashMapErr(err);
    defer dst_pdir.close();
    const dst_leaf_z = try allocator.dupeSentinel(u8, dst_leaf, 0);
    defer allocator.free(dst_leaf_z);
    fsopen.renameAtZ(partial_dir_fd, "tree", dst_pdir.fd, dst_leaf_z) catch |err| return ioErr(err);
}

fn replaceDirFromStaging(allocator: Allocator, src_rel: []const u8, dst_rel: []const u8) FetchError!void {
    try deleteRelTreeFsopen(allocator, dst_rel);
    const src_z = try allocator.dupeSentinel(u8, src_rel, 0);
    defer allocator.free(src_z);
    const dst_z = try allocator.dupeSentinel(u8, dst_rel, 0);
    defer allocator.free(dst_z);
    fsopen.renameAtZ(fsopen.CWD, src_z, fsopen.CWD, dst_z) catch |err| return ioErr(err);
}

const CommitOutcome = enum { moved, exchanged };

/// Atomically publishes a verified staging directory into `final_rel`:
/// - Sets directory mode `0o755` (checked; never publishes a `0o700` staging directory).
/// - When `final_rel` does not exist: moves `staged_rel` -> `final_rel` (`.moved`).
/// - When `final_rel` exists as a directory: atomically swaps `staged_rel` <-> `final_rel`
///   (`.exchanged`), leaving the previous tree at `staged_rel` for cleanup.
/// - Refuses any non-directory target (e.g. symlink) with `PathEscape`.
/// Note: standalone API commits are non-destructive on error but are NOT crash-durable
/// (unlike transactional `qpk install`, which commits through the `activation.zig` journal).
/// Flat `plugins/` and `backends/` runtime copies are published exclusively by the
/// transactional path (`runtimeLibrariesEntries` on the private `stage/` + `activation.Generation.publish`).
fn commitStagedInstall(allocator: Allocator, staged_rel: []const u8, final_rel: []const u8) FetchError!CommitOutcome {
    const staged_parent_rel = parentDirOf(staged_rel);
    var staged_parent = store.Dir.openPath(allocator, staged_parent_rel) catch |err| return hashMapErr(err);
    defer staged_parent.close();
    const staged_base_z = try allocator.dupeSentinel(u8, std.fs.path.basename(staged_rel), 0);
    defer allocator.free(staged_base_z);
    fsopen.chmodDirNoFollowAtZ(staged_parent.fd, staged_base_z, 0o755) catch |err| return ioErr(err);

    const final_parent_rel = parentDirOf(final_rel);
    var final_parent = store.Dir.openPath(allocator, final_parent_rel) catch |err| return hashMapErr(err);
    defer final_parent.close();
    const final_base = std.fs.path.basename(final_rel);
    const existing = fsopen.statOptional(allocator, final_parent.fd, final_base, .{ .source = .project, .max_bytes = 0 }, .directory) catch |err| return hashMapFsErr(err);

    const staged_z = try allocator.dupeSentinel(u8, staged_rel, 0);
    defer allocator.free(staged_z);
    const final_z = try allocator.dupeSentinel(u8, final_rel, 0);
    defer allocator.free(final_z);

    if (existing != null) {
        fsopen.exchangeZ(staged_z, final_z) catch |err| return ioErr(err);
        return .exchanged;
    }
    fsopen.renameAtZ(fsopen.CWD, staged_z, fsopen.CWD, final_z) catch |err| return ioErr(err);
    return .moved;
}

/// A finished build from the shared store counts only while its permit exists.
fn hasPermit(a: Allocator, home_env: home_env_mod.HomeEnv, token: [64]u8) FetchError!bool {
    return approval.hasPermit(a, home_env, &token) catch |err| switch (err) {
        error.OutOfMemory => return FetchError.OutOfMemory,
        else => return false,
    };
}

pub const RebuiltRefresh = struct {
    kind: manifest.DepKind,
    slot_name: []u8,
    build_key: [64]u8,
    prepared_sha256: [64]u8,

    pub fn deinit(self: *RebuiltRefresh, a: Allocator) void {
        a.free(self.slot_name);
    }
};

/// Per-run in-memory cache of Hugging Face `/api/models/<repo>/revision/<ref>`
/// commit SHAs so restart walks never re-hit the HF API.
pub const HfRevisionCache = struct {
    entries: std.StringHashMapUnmanaged([]u8) = .empty,

    pub fn deinit(self: *HfRevisionCache, allocator: Allocator) void {
        var it = self.entries.iterator();
        while (it.next()) |kv| {
            allocator.free(kv.key_ptr.*);
            allocator.free(kv.value_ptr.*);
        }
        self.entries.deinit(allocator);
    }

    pub fn getOrFetch(
        self: *HfRevisionCache,
        allocator: Allocator,
        io: std.Io,
        hf_api_base: []const u8,
        repo: []const u8,
        ref: []const u8,
        tool_env: tools.EnvLookup,
    ) FetchError![]const u8 {
        const key = try std.fmt.allocPrint(allocator, "{s}\x00{s}\x00{s}", .{ hf_api_base, repo, ref });
        defer allocator.free(key);
        if (self.entries.get(key)) |cached| return cached;

        const hf_base = std.mem.trimEnd(u8, hf_api_base, "/");
        const rev_url = try std.fmt.allocPrint(allocator, "{s}/api/models/{s}/revision/{s}", .{ hf_base, repo, ref });
        defer allocator.free(rev_url);
        var rev_res = tools.run(allocator, io, .hf_api, .{
            .url = rev_url,
            .env_lookup = tool_env,
        }) catch |err| {
            if (semver.isShortCommitSha(ref)) {
                std.debug.print("qpk: Hugging Face dependency '{s}' uses short commit SHA '{s}'; pin a full 40-character commit SHA or a branch/tag ref\n", .{ repo, ref });
                return FetchError.ShortCommitSha;
            }
            return err;
        };
        defer rev_res.deinit(allocator);
        var rev_parsed = qsyaml.json.parseFromSlice(std.json.Value, allocator, rev_res.stdout, .{}) catch |err| switch (err) {
            error.OutOfMemory => return FetchError.OutOfMemory,
            else => return FetchError.IoFailed,
        };
        defer rev_parsed.deinit();
        if (rev_parsed.value != .object) return FetchError.UnpinnedDependency;
        const sha_val = rev_parsed.value.object.get("sha") orelse return FetchError.UnpinnedDependency;
        if (sha_val != .string or !manifest.isFullCommitSha(sha_val.string)) return FetchError.UnpinnedDependency;

        const sha_lower = try lowerHexAlloc(allocator, sha_val.string);
        errdefer allocator.free(sha_lower);
        const key_dup = try allocator.dupe(u8, key);
        errdefer allocator.free(key_dup);
        try self.entries.put(allocator, key_dup, sha_lower);
        return sha_lower;
    }
};

fn lowerHexAlloc(allocator: Allocator, s: []const u8) Allocator.Error![]u8 {
    const out = try allocator.alloc(u8, s.len);
    for (s, 0..) |c, i| out[i] = std.ascii.toLower(c);
    return out;
}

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

/// Resolves a symbolic `rev:` or `"HEAD"` against `git ls-remote` output in git's rule order:
/// exact `<name>`, then `refs/<name>`, then `refs/tags/<name>`, then `refs/heads/<name>`.
/// `"HEAD"` is matched exact-only (an unborn/missing remote `HEAD` never falls back to
/// `refs/tags/HEAD` or `refs/heads/HEAD`; use an explicit ref like `refs/tags/HEAD` instead).
/// Only `HEAD`, `refs/heads/*`, and `refs/tags/*` are eligible; tags take their peeled (`^{}`)
/// commit SHA. Short SHAs are refused with `ShortCommitSha` and refs outside `refs/heads/*`
/// and `refs/tags/*` are refused loudly.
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

    if (!std.mem.eql(u8, requested_ref, "HEAD")) {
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
    }

    if (std.mem.startsWith(u8, requested_ref, "refs/") and
        !std.mem.startsWith(u8, requested_ref, "refs/heads/") and
        !std.mem.startsWith(u8, requested_ref, "refs/tags/"))
    {
        std.debug.print(
            "qpk: refusing git rev '{s}' for '{s}': refs outside refs/heads/* and refs/tags/* are not supported; pin a full commit SHA or use a branch/tag\n",
            .{ requested_ref, dep_name },
        );
    } else if (semver.isShortCommitSha(requested_ref)) {
        std.debug.print(
            "qpk: refusing short commit SHA rev '{s}' for '{s}'; pin a full 40- or 64-character commit SHA or use a branch/tag\n",
            .{ requested_ref, dep_name },
        );
        return FetchError.ShortCommitSha;
    } else {
        std.debug.print(
            "qpk: git rev '{s}' for '{s}' not found in HEAD, refs/heads/*, or refs/tags/* of '{f}'\n",
            .{ requested_ref, dep_name, address_mod.WithoutLogins{ .text = git_url } },
        );
    }
    return FetchError.VersionResolutionFailed;
}

pub const baseIdentityDigest = manifest.baseIdentityDigest;
pub const baseIdentitySha256 = manifest.baseIdentitySha256;

pub const SelectedWeight = struct {
    dep: *const manifest.DepSpec,
    /// `"root:<project>"` for root-declared weights, or `<model_slot_name>` for model-declared weights.
    requester_from: []const u8,
    requester_slot_key: [32]u8 = @splat(0),
    is_transitive: bool = false,
};

pub const InstallOptions = struct {
    /// Store slot name for `installDepWithOptions` (defaults to `dep.name`).
    store_name: ?[]const u8 = null,
    /// The dependency comes from the manifest of a package, not from the project's own.
    declared_by_package: bool = false,
    /// Result of `bindEdge` (always set by `GraphResolver`).
    bound: ?*const BoundEdge = null,
    /// When true (`qpk update`), skips snapshot records under the update set and re-resolves.
    allow_update: bool = false,
    /// Named root filter for `qpk update <roots>` (preserved when a partial update escalates to full walk).
    update_filter: []const []const u8 = &.{},
    /// When true (`qpk lock`, `qpk update`, `qpk add`), branches/tags/SemVer ranges may be resolved
    /// once into immutable commit SHAs + `sha256-tree-v2` digests in `quickpack.lock`.
    /// Direct fetches and `qpk install` default to `false` (require immutable pins or a valid lock).
    allow_resolution: bool = false,
    /// Base URL for Hugging Face API/file fetches (overrideable only by unit tests for loopback fixtures).
    hf_api_base: []const u8 = "https://huggingface.co",
    /// Persistent root directory for resumable Hugging Face partial downloads outside transaction slots.
    /// Set to `HF_PARTIAL_ROOT` by `installTransactional`; standalone callers default to `<store_root>/.partial`.
    hf_partial_dir: ?[]const u8 = null,
    /// Where builds run. A child of a build can live on and make its `$HOME` again at any time, so no
    /// path that a build gets may lie in a store that goes live. Set by `installTransactional`;
    /// standalone callers default to `<store_root>/.staging`.
    build_dir: ?[]const u8 = null,
    /// Optional held project lock fd inherited by `.hf_download` (`curl`) children (#1522).
    lock_fd: ?fsopen.Fd = null,
    /// Override `.quickpack` store root directory (defaults to `manifest.STORE_DIR`).
    store_root: []const u8 = manifest.STORE_DIR,
    /// Whether to execute resolved `build:` commands during install (`false` = fetch/scan/adapt only).
    run_builds: bool = false,
    /// Without `run_builds`: take the finished build of a package from the shared store if its build
    /// key is the same (`qpk add`, `qpk update`). A package without such a build stays "not built".
    reuse_builds: bool = false,
    /// Package name in the build key, if `store_name` is a slot of the resolver's cache.
    build_name: ?[]const u8 = null,
    /// Whether the caller explicitly passed `--allow-builds` (forces `"build"` resolution tag even if
    /// no dependency in the graph declares a `build:` command).
    explicit_allow_builds: bool = false,
    /// Optional out-flag set to `true` when at least one dependency executes a `build:` command.
    any_ran_build: ?*bool = null,
    /// Whether an unapproved build may prompt once interactively on a TTY and persist the permit (#1271).
    prompt_approval: bool = false,
    request: ?*approval.Request = null,
    enforce_approval: bool = false,
    remove_root: ?[]const u8 = null,
    /// Optional weight explicitly selected via `qpk install --weight <name>` (#1456).
    install_weight: ?SelectedWeight = null,
    /// Internal: when an `install_weight` escalates to a full walk, walk all required roots
    /// plus `install_weight` instead of partial retention.
    install_weight_full_walk: bool = false,
    /// Optional weight explicitly uninstalled via `qpk uninstall --weight <name>` (#1456).
    /// Drops `.quickpack/weights/<name>` and its lock entry without touching `quickpack.yaml`.
    remove_weight: ?[]const u8 = null,
    /// When true (filtered operations and `qpk remove`), preserve the existing section's
    /// `build_mode` instead of resetting it from current run flags (#1355).
    preserve_section_build_mode: bool = false,
    /// Active `(backend, os, arch)` lock-section triple (#953 R5, required — computed once by `target_context`).
    target_triple: manifest.TargetTriple,
    /// Canonical sorted backends declared by `quickpack.yaml` (written to Lock v4 `provided_backends`).
    provided_backends: []const []const u8 = &.{},
    /// What the machine gives a build. `installTransactional` has one for all packages.
    machine: ?*@import("resolution.zig").MachineSource = null,
    /// Active Lock v4 section key bound into the build permits.
    section_key: ?[]const u8 = null,
    /// Expected Lock v4 section key enforced on frozen installs.
    expected_section_key: ?[]const u8 = null,
    expected_fingerprint: ?[64]u8 = null,
    /// Earlier-v4 lockfile policy forwarded into `installTransactional`'s second read (#953 R1).
    earlier_v4: lock_reader.EarlierV4Policy = .refuse,
    /// Canonical list order flag for resolution fingerprints.
    /// False only for locked replay of a lock written before unordered manifest
    /// lists were sorted, so derived request and identity digests stay valid.
    sort_lists: bool = true,
    inputs_digest: [32]u8 = @splat(0),
    /// Parent-environment lookup forwarded to `tools.zig` (tests inject maps).
    tool_env: tools.EnvLookup = .{},
    /// Typed home/path settings resolved once at CLI startup via `qsenv` (for build permits).
    home_env: home_env_mod.HomeEnv = .{},
    build_path: []const u8 = "",
    /// Optional per-run in-memory `git ls-remote` listing cache shared across deps in one run.
    git_listings: ?*GitListingCache = null,
    /// Optional per-run in-memory HF revision cache shared across restarts.
    hf_revisions: ?*HfRevisionCache = null,
    /// Optional per-run in-memory GitHub Releases API listing cache shared across deps (#1549).
    release_listings: ?*release_fetch.ReleaseListingCache = null,
    /// The publishers known at the start of the run, shared across deps (#1550).
    publishers: ?*const release_fetch.KnownPublishers = null,
    /// Optional caller-owned Generation (when null, `installTransactional` opens one).
    gen: ?*activation.Generation = null,
    /// Calling command's legacy v1/v2 lockfile policy for `installTransactional`'s read.
    legacy_v1: lock_reader.LegacyPolicy = .refuse,
    /// Calling command's lockfile v4 policy for `installTransactional`'s read (#1272).
    v4_policy: lock_reader.V4Policy = .refuse,
    /// Use the per-user read-only shared content-addressed store under `$QUICKPACK_HOME/store/` (#1272).
    /// CLI defaults to `true` (opt out via `--local`); direct unit tests default to `false`.
    use_shared_store: bool = false,
    /// When true (`qpk install --offline`), materialize strictly from the per-user shared store
    /// with zero network or source-tree fetches; any miss fails closed with `FetchError.StoreMiss`.
    offline: bool = false,
    /// Force fresh build execution even when `store/built/<build_key>` already exists (`--rebuild`, #1272).
    rebuild: bool = false,
    /// Internal: active shared-store handle (opened once by `installTransactional`).
    global_store: ?*const global_store.GlobalStore = null,
    /// Internal: staging receipt accumulator written to `stage/.qpk-receipt`.
    stage_receipt: ?*receipt_mod.Receipt = null,
    /// When true (`qpk lock`), resolve and write only `quickpack.lock` under `LOCK_EX`,
    /// delete staging, and never touch `.quickpack/` or user command links (#1624 row 8).
    lock_only: bool = false,
    /// When true (`--no-build`), print a notice for each dependency whose build was skipped (#1624 D5).
    report_skipped_builds: bool = false,
    /// The commands that approve the builds of this command and run it again, printed on
    /// `BuildApprovalRequired` (#1624 D4). Empty: `qpk approve` for the whole project.
    approval: []const command_text.Command = &.{},
    /// Explicit user-global directory (when invoked with `-g` or auto-global). Even when null,
    /// `publishGeneration` detects user scope from the working directory (#1624 D2).
    explicit_global_dir: ?[]const u8 = null,
    /// Internal: the packages are those of the user, so qpk links the commands of each one that they named.
    user_scope: bool = false,
    /// Suppress automatic shell profile edits after linking commands (`--no-modify-path`).
    no_modify_path: bool = false,
    /// Internal: first clone mode observed during this install (reported once).
    clone_mode_reported: ?*?fsopen.CloneMode = null,
    /// Internal: built entries to refresh in `store/built/` after releasing `LOCK_SH` (`--rebuild`).
    rebuilt_refreshes: ?*std.ArrayListUnmanaged(RebuiltRefresh) = null,
    /// Internal: nothing confirms the lock, so its digests do not choose files. `compareWithLock` compares them
    /// with the files of the commit.
    compare_lock: ?*ComparedFiles = null,
    /// Internal: with `compare_lock`, the locked digest of the files before patches.
    compare_source_sha256: ?[64]u8 = null,
    /// Internal: only `compare_source_sha256` can show that the commit is right, so other files are refused.
    compare_unconfirmed: bool = false,
    /// Internal: locked `prepared_sha256` from snapshot for pre-fetch `store/src/` lookup.
    locked_prepared_sha256: ?[64]u8 = null,
    /// Internal: locked `source_sha256` from snapshot paired with `locked_prepared_sha256`.
    locked_source_sha256: ?[64]u8 = null,
    /// Internal: the snapshot entry that `locked_prepared_sha256` is from. Its adapter says which
    /// manifest of the package counts.
    locked_entry: ?*const manifest.LockEntry = null,
    /// Optional GitHub Releases API base URL override (`QPK_GITHUB_API_URL`, #1549).
    github_api_url: ?[]const u8 = null,
    /// When true (`--from-source`), skip ready-built release archives and build from source (#1549).
    from_source: bool = false,
    /// Only the manifest of the package counts, and its kind is not known yet. A ready-built archive
    /// matches only with the right kind, so this takes the source archive, which every release has,
    /// and leaves the choice for this machine, and the lines about it, to the install that follows.
    manifest_only: bool = false,
    /// Optional host-match snapshot for `#1641` ready-built release selection & signature checks.
    prebuilt_host: ?release_fetch.PrebuiltHost = null,
    /// Internal: the keys that the parents of this package name.
    key_lines: []const trust.KeyLine = &.{},
    /// Internal: nothing says that the locked files satisfy `key_lines`, so only a release that this run verifies counts.
    check_keys: bool = false,
    /// Internal: locked release `tag` from snapshot (`LockEntry.tag`, #1549).
    locked_tag: ?[]const u8 = null,
    /// Internal: locked release `archive_name` from snapshot (`LockEntry.archive_name`, #1651).
    locked_archive_name: ?[]const u8 = null,
    /// Internal: locked release `archive_kind` from snapshot (`LockEntry.archive_kind`, #1651).
    locked_archive_kind: ?manifest.ArchiveKind = null,
    /// Internal: locked release `archive_sha256` from snapshot (`LockEntry.archive_sha256`, #1549).
    locked_archive_sha256: ?[]const u8 = null,
    /// Internal: active section build mode used by the single `manifest.deriveEntryBuilt` decider.
    section_build_mode: manifest.BuildMode = .no_build,
    /// Internal: locked `built` flag from snapshot for stale-lockfile detection on frozen replay.
    locked_built: ?bool = null,
    /// Internal: optional out-slot populated with the missing 64-hex digest on offline `StoreMiss`
    /// so `GraphResolver` can emit the full forward dependency chain without truncation.
    offline_miss_digest: ?*[64]u8 = null,
    /// Internal: what the fetch learned about the files, for `mayServe`.
    facts: ?*SlotFacts = null,
    /// What the user can do if a dependency needs the signed release of a kept package with other files.
    /// How to take the signed files; null: a `qpk update` without a name.
    take_signed_files: ?[]const u8 = null,
    /// New packages of the project whose address the registry gave for a plain name.
    registry_names: []const []const u8 = &.{},
    /// Internal: the walk only reads the graph (`lookForTakenNames`).
    look_only: bool = false,
    /// Internal: a walk notes its builds here and runs them when it knows the whole graph. Null: the
    /// build runs at once.
    pending_builds: ?*PendingBuilds = null,

    fn lockedAdapter(self: *const InstallOptions) ?[]const u8 {
        return if (self.locked_entry) |e| e.adapter else null;
    }
};

/// Keeps the two errors that have an answer of their own: no memory, and a full disk.
fn ioErr(err: anyerror) FetchError {
    return switch (err) {
        error.OutOfMemory => FetchError.OutOfMemory,
        error.NoSpace, error.NoSpaceLeft, error.DiskQuota => FetchError.NoSpace,
        else => FetchError.IoFailed,
    };
}

test "a full disk keeps its name on the way to the message" {
    for ([_]anyerror{ error.NoSpace, error.NoSpaceLeft, error.DiskQuota }) |full| {
        try std.testing.expectEqual(FetchError.NoSpace, ioErr(full));
    }
    try std.testing.expectEqual(FetchError.OutOfMemory, ioErr(error.OutOfMemory));
    try std.testing.expectEqual(FetchError.IoFailed, ioErr(error.AccessDenied));
    try std.testing.expectEqual(FetchError.NoSpace, hashMapFsErr(fsopen.Error.NoSpace));
    try std.testing.expectEqual(FetchError.NoSpace, mapGlobalStoreErr(error.NoSpace));
}

fn parentDirOf(path: []const u8) []const u8 {
    if (std.mem.lastIndexOfScalar(u8, path, '/')) |slash| {
        return if (slash == 0) "/" else path[0..slash];
    }
    return ".";
}

/// `login` is only for an address that the user or a package wrote, never for one that a server named.
fn downloadVerified(a: Allocator, io: std.Io, url: []const u8, login: ?tools.CurlLogin, path: []const u8, expected: []const u8, tool_env: tools.EnvLookup) FetchError!void {
    var attempt: u8 = 0;
    while (attempt < DOWNLOAD_MAX_ATTEMPTS) : (attempt += 1) {
        var dl_status: tools.Status = .{ .unknown = 0 };
        var dl_res = try tools.run(a, io, .url_download, .{
            .url = url,
            .login = login,
            .out_path = path,
            .out_status = &dl_status,
            .env_lookup = tool_env,
        });
        defer dl_res.deinit(a);
        if (isSuccessfulDownloadOk(dl_status, dl_res.stdout, false)) break;
        if (attempt + 1 < DOWNLOAD_MAX_ATTEMPTS and isTransientDownloadFailure(dl_status, dl_res.stdout)) {
            downloadRetryWait(attempt);
            continue;
        }
        try reportDownloadFailure(a, url, dl_status, dl_res.stdout, dl_res.stderr, false);
        return mapResumeFailureErr(dl_status);
    }
    const digest = try sha256File(a, path);
    if (!std.ascii.eqlIgnoreCase(expected, &digest)) {
        std.debug.print("qpk: SHA-256 mismatch for download: expected {s}, got {s}\n", .{ expected, digest });
        return FetchError.HashMismatch;
    }
}

/// Computes streaming SHA-256 of a single regular file using `fsopen` (non-blocking,
/// refuses FIFOs/devices/directories, constant 64 KiB memory — safe for 50 GB weights).
pub fn sha256File(allocator: Allocator, path: []const u8) FetchError![64]u8 {
    var f = fsopen.openFile(allocator, fsopen.CWD, path, .{
        .source = .typed,
        .max_bytes = std.math.maxInt(usize),
    }) catch |err| return switch (err) {
        fsopen.Error.OutOfMemory => FetchError.OutOfMemory,
        fsopen.Error.IsSymlink, fsopen.Error.PathEscape => FetchError.PathEscape,
        else => FetchError.IoFailed,
    };
    defer f.close();
    return fsopen.sha256StreamHex(&f) catch FetchError.IoFailed;
}

const TreeEntryKind = enum { reg, symlink, dir };

const TreeEntry = struct {
    rel: []u8,
    kind: TreeEntryKind,
    mode: u32,
    size: u64 = 0,
};

fn hashMapErr(err: store.OpenError) FetchError {
    return switch (err) {
        error.NotInstalled => FetchError.IoFailed,
        error.PathEscape => FetchError.PathEscape,
        error.IoFailed => FetchError.IoFailed,
    };
}

pub var test_fail_readdir: bool = false;

const AdmitChild = struct {
    name: []u8,
    kind: fsopen.Kind,
};

fn unlinkatWithWritableParent(dir_fd: fsopen.Fd, name_z: [:0]const u8, remove_dir: bool) FetchError!void {
    fsopen.unlinkWithWritableParentAtZ(dir_fd, name_z, remove_dir) catch |err| return ioErr(err);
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
        return unlinkatWithWritableParent(dir_fd, name_z, false);
    }

    var sub = fsopen.openDirBeneath(allocator, dir_fd, name) catch |err| switch (err) {
        fsopen.Error.AccessDenied => blk_chmod: {
            // Confirm entry is still a non-symlink directory before relaxing mode to remove it.
            const st = fsopen.statNoFollow(allocator, dir_fd, name) catch |e| return hashMapFsErr(e);
            if (st.kind != .directory) return FetchError.PathEscape;
            fsopen.chmodAtZ(dir_fd, name_z, 0o700) catch |chmod_err| return ioErr(chmod_err);
            break :blk_chmod fsopen.openDirBeneath(allocator, dir_fd, name) catch |e| return hashMapFsErr(e);
        },
        else => return hashMapFsErr(err),
    };
    {
        defer sub.close();
        fsopen.tryChmodFd(sub.fd, 0o700);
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
    try unlinkatWithWritableParent(dir_fd, name_z, true);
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

/// Names each link below `dir_fd` whose target is an absolute path: a package keeps only relative links.
fn printAbsoluteLinks(allocator: Allocator, dir_fd: fsopen.Fd, rel_prefix: []const u8, dep_name: []const u8, depth: usize) FetchError!void {
    if (depth > 64) return FetchError.PathEscape;
    var it = fsopen.iterate(allocator, dir_fd) catch |err| return hashMapFsErr(err);
    defer it.deinit();
    while (try nextDirEntry(&it)) |ent| {
        if (ent.kind != .symlink and ent.kind != .directory) continue;
        const child_rel = if (rel_prefix.len == 0)
            try allocator.dupe(u8, ent.name)
        else
            try std.fmt.allocPrint(allocator, "{s}/{s}", .{ rel_prefix, ent.name });
        defer allocator.free(child_rel);
        if (ent.kind == .directory) {
            var sub = fsopen.openDirBeneath(allocator, dir_fd, ent.name) catch |err| return hashMapFsErr(err);
            defer sub.close();
            try printAbsoluteLinks(allocator, sub.fd, child_rel, dep_name, depth + 1);
            continue;
        }
        const target = fsopen.readLinkAt(allocator, dir_fd, ent.name) catch |err| return hashMapFsErr(err);
        defer allocator.free(target);
        if (target.len == 0 or target[0] == '/') std.debug.print(
            "qpk: [HIGH] {f} (symlink-detected): the build of '{s}' left a link to '{f}'; a package may keep only links with a relative target inside it\n",
            .{ manifest.ScreenText{ .text = child_rel }, dep_name, manifest.ScreenText{ .text = target } },
        );
    }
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
        return fsopen.sha256StreamHex(&f) catch |err| return ioErr(err);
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
        fsopen.Error.NoSpace => FetchError.NoSpace,
        else => FetchError.IoFailed,
    };
}

/// Minimum total regular-file bytes required before `hashTreeFdMode` fans out per-file
/// SHA-256 across worker threads. Keeps tiny source/config packages on the zero-overhead
/// single-threaded path while scaling multi-file/multi-GB packs across all CPU cores.
const PARALLEL_HASH_MIN_BYTES: u64 = 1024 * 1024;

const ParallelHashErr = enum(u8) {
    none = 0,
    io_failed = 1,
    path_escape = 2,
    out_of_memory = 3,
};

const FileWorkItem = struct {
    entry_idx: usize,
    result_idx: usize,
};

const ParallelHashCtx = struct {
    root_fd: std.posix.fd_t,
    entries: []const TreeEntry,
    work_items: []const FileWorkItem,
    results: []RelFileHash,
    next: std.atomic.Value(usize),
    err_code: std.atomic.Value(u8),
};

fn parallelHashWorker(ctx: *ParallelHashCtx) void {
    var scratch_buf: [16 * 1024]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&scratch_buf);
    while (true) {
        if (ctx.err_code.load(.acquire) != @backingInt(ParallelHashErr.none)) return;
        const slot = ctx.next.fetchAdd(1, .monotonic);
        if (slot >= ctx.work_items.len) return;
        const item = ctx.work_items[slot];
        fba.reset();
        const rf = hashRelFile(fba.allocator(), ctx.root_fd, ctx.entries[item.entry_idx].rel) catch |err| {
            const code: u8 = switch (err) {
                FetchError.OutOfMemory => @backingInt(ParallelHashErr.out_of_memory),
                FetchError.PathEscape => @backingInt(ParallelHashErr.path_escape),
                else => @backingInt(ParallelHashErr.io_failed),
            };
            _ = ctx.err_code.cmpxchgStrong(@backingInt(ParallelHashErr.none), code, .acq_rel, .acquire);
            return;
        };
        ctx.results[item.result_idx] = rf;
    }
}

/// Hash a directory tree through an open directory handle. Every entry is
/// opened relative to the handle without following symlinks (file opens use
/// O_NOFOLLOW | O_NONBLOCK and fstat S_IFREG). Fields entering the digest are
/// identical to the path-based walk: rel, kind, mode (`fsopen.treeMode`), content hash or
/// link text.
pub fn hashTreeFd(allocator: Allocator, root_fd: std.posix.fd_t) FetchError![64]u8 {
    return hashTreeFdMode(allocator, root_fd, .{ .as_is = .digest }, PARALLEL_HASH_MIN_BYTES);
}

/// Variant of `hashTreeFd` for immutable read-only shared-store entries (`0o444`/`0o555`)
/// that restores owner-write (`0o200`) when computing the canonical `sha256-tree-v2` digest
/// so verified read-only store trees match writable materialized project trees bit-for-bit.
pub fn hashTreeFdRestoreOwnerWrite(allocator: Allocator, root_fd: std.posix.fd_t) FetchError![64]u8 {
    return hashTreeFdMode(allocator, root_fd, .{ .as_is = .digest_of_stored }, PARALLEL_HASH_MIN_BYTES);
}

/// Whether the tree has the digest `want` when the same files are fetched under another usual umask. The
/// umask 002 gives the digest of 022, because no digest covers group-write.
fn fitsUnderOtherUmask(allocator: Allocator, tree: []const u8, want: *const [64]u8) FetchError!bool {
    var dir = store.Dir.openPath(allocator, tree) catch |err| return hashMapErr(err);
    defer dir.close();
    for ([_]u32{ 0o022, 0o027, 0o077 }) |umask| {
        const digest = try hashTreeFdMode(allocator, dir.fd, .{ .under_umask = umask }, PARALLEL_HASH_MIN_BYTES);
        if (std.mem.eql(u8, &digest, want)) return true;
    }
    return false;
}

/// Which permission bits a digest covers.
const HashedModes = union(enum) {
    as_is: fsopen.TreeModeUse,
    under_umask: u32,

    fn of(self: HashedModes, mode: u32, is_dir: bool) u32 {
        return switch (self) {
            .as_is => |use| fsopen.treeMode(mode, is_dir, use),
            .under_umask => |umask| fsopen.freshTreeMode(mode, is_dir, umask),
        };
    }
};

fn hashTreeFdMode(
    allocator: Allocator,
    root_fd: std.posix.fd_t,
    modes: HashedModes,
    parallel_min_bytes: u64,
) FetchError![64]u8 {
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

    var file_count: usize = 0;
    var total_bytes: u64 = 0;
    for (entries.items) |entry| {
        if (entry.kind == .reg) {
            file_count += 1;
            total_bytes +|= entry.size;
        }
    }

    const cpu_count: usize = if (file_count >= 2 and total_bytes >= parallel_min_bytes)
        (std.Thread.getCpuCount() catch 1)
    else
        1;

    var prehashed: ?[]RelFileHash = null;
    defer if (prehashed) |buf| allocator.free(buf);

    if (file_count >= 2 and total_bytes >= parallel_min_bytes and cpu_count > 1) {
        const file_hashes = try allocator.alloc(RelFileHash, file_count);
        prehashed = file_hashes;

        const work_items = try allocator.alloc(FileWorkItem, file_count);
        defer allocator.free(work_items);
        var file_idx: usize = 0;
        for (entries.items, 0..) |entry, entry_idx| {
            if (entry.kind == .reg) {
                work_items[file_idx] = .{ .entry_idx = entry_idx, .result_idx = file_idx };
                file_idx += 1;
            }
        }
        // Schedule largest files first so dynamic work-stealing avoids tail stragglers.
        std.mem.sort(FileWorkItem, work_items, entries.items, struct {
            fn desc(items: []const TreeEntry, lhs: FileWorkItem, rhs: FileWorkItem) bool {
                return items[lhs.entry_idx].size > items[rhs.entry_idx].size;
            }
        }.desc);

        const worker_count = @min(cpu_count, file_count);
        const helper_count = worker_count - 1;
        const threads = try allocator.alloc(std.Thread, helper_count);
        defer allocator.free(threads);

        var ctx: ParallelHashCtx = .{
            .root_fd = root_fd,
            .entries = entries.items,
            .work_items = work_items,
            .results = file_hashes,
            .next = std.atomic.Value(usize).init(0),
            .err_code = std.atomic.Value(u8).init(@backingInt(ParallelHashErr.none)),
        };

        var spawned: usize = 0;
        for (0..helper_count) |i| {
            threads[i] = std.Thread.spawn(.{}, parallelHashWorker, .{&ctx}) catch break;
            spawned += 1;
        }
        // Calling thread participates as a worker so even if spawn fails completely, all files finish.
        parallelHashWorker(&ctx);
        for (threads[0..spawned]) |t| t.join();

        const raw_err = ctx.err_code.load(.acquire);
        if (raw_err != @backingInt(ParallelHashErr.none)) {
            return switch (@as(ParallelHashErr, @fromBackingInt(@intCast(raw_err)))) {
                .none => unreachable,
                .out_of_memory => FetchError.OutOfMemory,
                .path_escape => FetchError.PathEscape,
                .io_failed => FetchError.IoFailed,
            };
        }
    }

    var h = std.crypto.hash.sha2.Sha256.init(.{});
    var file_cursor: usize = 0;
    for (entries.items) |entry| {
        switch (entry.kind) {
            .reg => {
                const rf = if (prehashed) |buf| blk: {
                    const r = buf[file_cursor];
                    file_cursor += 1;
                    break :blk r;
                } else try hashRelFile(allocator, root_fd, entry.rel);
                // The mode is the one fstat gives on the opened fd.
                const norm_mode = modes.of(rf.mode, false);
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
                const norm_mode = modes.of(entry.mode, true);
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

pub const DigestMismatch = struct {
    expected: []u8,
    actual: [64]u8,
    section: ?[]const u8,
};

/// The state of an installed package compared with its lock entry. Every command asks here.
pub const DigestOutcome = union(enum) {
    match,
    /// The lock wants a build, and the files are still the checked source: no build ran yet (#1801).
    not_built,
    mismatch: DigestMismatch,
    unreadable: store.OpenIssue,
    wrong_type: store.OpenIssue,

    pub fn deinit(self: *DigestOutcome, a: Allocator) void {
        switch (self.*) {
            .match, .not_built => {},
            .mismatch => |mm| a.free(mm.expected),
            .unreadable => |*issue| issue.deinit(a),
            .wrong_type => |*issue| issue.deinit(a),
        }
    }
};

/// Every build leaves a receipt, so a missing one means that no build ran. This reads no files;
/// `verifyLockedDigest` also checks them.
pub fn lacksBuild(entry: *const manifest.LockEntry, receipt_opt: ?*const receipt_mod.Receipt) bool {
    const rec = receipt_opt orelse return entry.built;
    return entry.built and rec.find(entry.kind, entry.name) == null;
}

/// Names each entry that is not built, with the command that builds it.
pub fn printNotBuilt(cmd: []const u8, entries: []const manifest.LockEntry, receipt_opt: ?*const receipt_mod.Receipt) usize {
    var n: usize = 0;
    for (entries) |*e| {
        if (!lacksBuild(e, receipt_opt)) continue;
        std.debug.print("{s}: {s} is not built; run {f}\n", .{ cmd, e.name, process_scope.here(&.{.{ .id = .install }}) });
        n += 1;
    }
    return n;
}

/// Verifies an opened package handle against its locked tree digest (or, for built
/// packages under Lock v5, against the generation's `.quickpack/.qpk-receipt` after
/// confirming `receipt.prepared_sha256 == lock.prepared_sha256`).
/// Maps unreadable content to `.unreadable` and special files / depth escapes to
/// `.wrong_type`, both carrying the package's store-relative path.
/// A bad pin is an error without a message. For an entry of `quickpack.lock`, call
/// `lock_reader.requirePin` first.
pub fn verifyLockedDigest(
    allocator: Allocator,
    pkg: *const store.Dir,
    entry: *const manifest.LockEntry,
    section: ?[]const u8,
    receipt_opt: ?*const receipt_mod.Receipt,
) !DigestOutcome {
    const expected_prepared = try manifest.validateLockedPin(entry);
    const not_built = lacksBuild(entry, receipt_opt);
    const expected_tree_hex: []const u8 = if (entry.built) blk_rec: {
        // Built entry in Lock v5: when a matching `.quickpack/.qpk-receipt` entry exists,
        // ALWAYS verify against it (`receipt.prepared_sha256 == lock.prepared_sha256` and
        // tree hash == `receipt.built_tree_sha256`). Without one, only the checked source passes.
        const re_opt = if (receipt_opt) |rec| rec.find(entry.kind, entry.name) else null;
        if (re_opt) |re| {
            if (!std.ascii.eqlIgnoreCase(&re.prepared_sha256, expected_prepared)) {
                return .{
                    .mismatch = .{
                        .expected = try manifest.formatTreeDigestV2(allocator, expected_prepared),
                        .actual = re.prepared_sha256,
                        .section = section,
                    },
                };
            }
            break :blk_rec &re.built_tree_sha256;
        }
        break :blk_rec expected_prepared;
    } else blk_no_rec: {
        // Non-built entry (source-only or `no-build` section): `.qpk-receipt` MUST NOT override
        // `prepared_sha256` for source builds. Only a valid `.prebuilt` receipt (whose
        // `prepared_sha256` matches the lock's source `expected_prepared`) is accepted; any
        // forged `.built` receipt or mismatched `prepared_sha256` fails closed (#1272 + #1641).
        if (receipt_opt) |rec| {
            if (rec.find(entry.kind, entry.name)) |re| {
                const entry_allows_prebuilt = entry.archive_kind == .prebuilt or
                    (entry.archive_kind == null and entry.archive_sha256 != null);
                const valid_prebuilt_rec = entry_allows_prebuilt and
                    re.build_mode == .prebuilt and
                    std.ascii.eqlIgnoreCase(&re.prepared_sha256, expected_prepared) and
                    re.prebuilt_asset != null and
                    re.prebuilt_sha256 != null;
                if (!valid_prebuilt_rec) {
                    return .{
                        .mismatch = .{
                            .expected = try manifest.formatTreeDigestV2(allocator, expected_prepared),
                            .actual = re.built_tree_sha256,
                            .section = section,
                        },
                    };
                }
                break :blk_no_rec &re.built_tree_sha256;
            }
        }
        break :blk_no_rec expected_prepared;
    };

    const actual_hex = hashTreeFd(allocator, pkg.fd) catch |err| switch (err) {
        FetchError.OutOfMemory => return error.OutOfMemory,
        FetchError.PathEscape => return .{
            .wrong_type = .{
                .path = try allocator.dupe(u8, pkg.path),
                .reason = "contains a special file or unsafe path",
            },
        },
        else => return .{
            .unreadable = .{
                .path = try allocator.dupe(u8, pkg.path),
                .reason = "is not readable",
            },
        },
    };
    if (!std.ascii.eqlIgnoreCase(&actual_hex, expected_tree_hex)) {
        return .{
            .mismatch = .{
                .expected = try manifest.formatTreeDigestV2(allocator, expected_tree_hex),
                .actual = actual_hex,
                .section = section,
            },
        };
    }
    return if (not_built) .not_built else .match;
}

const RelFileHash = struct { hash: [64]u8, mode: u32 };

fn hashRelFile(allocator: Allocator, root_fd: std.posix.fd_t, rel: []const u8) FetchError!RelFileHash {
    var f = fsopen.openFile(allocator, root_fd, rel, .{
        .source = .walk,
        .max_bytes = std.math.maxInt(usize),
    }) catch |err| return hashMapFsErr(err);
    defer f.close();
    const hash = fsopen.sha256StreamHex(&f) catch |err| return ioErr(err);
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
                try out.append(allocator, .{
                    .rel = child_rel,
                    .kind = .reg,
                    .mode = ent.stat.mode & 0o7777,
                    .size = ent.stat.size,
                });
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

fn statKindNoFollow(allocator: Allocator, path: []const u8) ?fsopen.Kind {
    const st = fsopen.statNoFollow(allocator, fsopen.CWD, path) catch return null;
    return st.kind;
}

pub fn pathMode(allocator: Allocator, path: []const u8) ?u32 {
    const st = fsopen.statNoFollow(allocator, fsopen.CWD, path) catch return null;
    return st.mode & 0o777;
}

pub fn realpathAlloc(allocator: Allocator, path: []const u8) FetchError![]u8 {
    return fsopen.canonicalPath(allocator, path) catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return FetchError.OutOfMemory,
        error.PathTooLong => {
            home_env_mod.sayPathTooLong(path);
            return FetchError.PathTooLong;
        },
        else => return FetchError.PathEscape,
    };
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
            const target_real = try realpathAlloc(allocator, child);
            defer allocator.free(target_real);
            if (!isSameOrInside(target_real, real_subdir_root)) {
                return FetchError.PathEscape;
            }
        } else if (ent.kind == .directory) {
            var sub = dir.openSubdir(name) catch |err| return ioErr(err);
            defer sub.close();
            try checkNoEscapingSymlinksDir(allocator, &sub, real_subdir_root, rel_child, depth + 1);
        }
    }
}

/// Returns the owned path `<root>/<subdir>` of a folder that no link leads to: every part of
/// `subdir` is a real folder.
fn subdirWithoutLinksAlloc(allocator: Allocator, root: []const u8, subdir: []const u8) FetchError![]u8 {
    if (!manifest.isSafeSubdir(subdir)) return FetchError.InvalidSubdir;

    const clean_root = std.mem.trimEnd(u8, root, "/");
    if (clean_root.len == 0) return FetchError.IoFailed;

    var cur = try allocator.dupe(u8, clean_root);
    errdefer allocator.free(cur);

    // Check every intermediate and final path component with lstat (AT_SYMLINK_NOFOLLOW).
    var it = std.mem.splitScalar(u8, subdir, '/');
    while (it.next()) |seg| {
        const next = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ cur, seg });
        allocator.free(cur);
        cur = next;

        const fkind = statKindNoFollow(allocator, cur) orelse return FetchError.SubdirNotFound;
        if (fkind == .symlink) return FetchError.PathEscape;
        if (fkind != .directory) return FetchError.SubdirNotFound;
    }
    return cur;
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
    const cur = try subdirWithoutLinksAlloc(allocator, staging_root, subdir);
    errdefer allocator.free(cur);

    const clean_root = std.mem.trimEnd(u8, staging_root, "/");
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

// Only the declared entrypoint shared library and the programs under `bin:` of an approved build
// (any package kind, `acceptedNativeFilesAlloc`) are exempted from `unexpected-native-binary`. The
// library counts only after `verifyBuiltSharedLibrary` confirms it exists as a regular file whose header identifies
// a shared library for the install target OS (`MH_DYLIB` on macOS, `ET_DYN` with no
// `PT_INTERP` on Linux — file-kind check only, not full structural validation). Pre-build
// scans, `--no-build` installs, symlinks (`symlink-detected`), non-shared binaries, missing
// declared outputs, and any second native binary produced by the build's process group
// (killed by `tools.zig` before `admitTree` and post-build scanning) still use the strict policy.
fn verifyBuiltSharedLibrary(
    allocator: Allocator,
    install_rel: []const u8,
    lib_rel: []const u8,
    dep_name: []const u8,
    require_exists: bool,
    format: scanner.SharedLibFormat,
) FetchError!bool {
    var pkg = store.Dir.openPath(allocator, install_rel) catch |err| return hashMapErr(err);
    defer pkg.close();
    const st_opt = fsopen.statOptional(allocator, pkg.fd, lib_rel, .{
        .source = .project,
        .max_bytes = 0,
    }, .file) catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return FetchError.OutOfMemory,
        fsopen.Error.IsSymlink => {
            std.debug.print(
                "qpk: declared entrypoint library '{s}' for '{s}' is a symlink (symlink-detected)\n",
                .{ lib_rel, dep_name },
            );
            return FetchError.SecurityScanFailed;
        },
        fsopen.Error.NotRegular => {
            std.debug.print(
                "qpk: declared entrypoint library '{s}' for '{s}' is not a regular file\n",
                .{ lib_rel, dep_name },
            );
            return FetchError.SecurityScanFailed;
        },
        else => {
            std.debug.print(
                "qpk: failed to inspect declared entrypoint library '{s}' for '{s}' ({s})\n",
                .{ lib_rel, dep_name, @errorName(err) },
            );
            return FetchError.SecurityScanFailed;
        },
    };
    const st = st_opt orelse {
        if (!require_exists) return false;
        std.debug.print(
            "qpk: approved build for '{s}' did not produce declared entrypoint library '{s}'\n",
            .{ dep_name, lib_rel },
        );
        return FetchError.SecurityScanFailed;
    };
    if (st.size == 0) {
        std.debug.print(
            "qpk: built entrypoint '{s}' for '{s}' is not a valid shared library\n",
            .{ lib_rel, dep_name },
        );
        return FetchError.SecurityScanFailed;
    }
    var mapped = fsopen.mapReadOnly(allocator, pkg.fd, lib_rel, .{
        .source = .project,
        .max_bytes = std.math.maxInt(usize),
    }) catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return FetchError.OutOfMemory,
        fsopen.Error.IsSymlink => {
            std.debug.print(
                "qpk: declared entrypoint library '{s}' for '{s}' is a symlink (symlink-detected)\n",
                .{ lib_rel, dep_name },
            );
            return FetchError.SecurityScanFailed;
        },
        else => {
            std.debug.print(
                "qpk: failed to map declared entrypoint library '{s}' for '{s}' ({s})\n",
                .{ lib_rel, dep_name, @errorName(err) },
            );
            return FetchError.SecurityScanFailed;
        },
    };
    defer mapped.close();
    if (!scanner.isValidSharedLibraryBytes(mapped.data, format)) {
        std.debug.print(
            "qpk: built entrypoint '{s}' for '{s}' is not a valid shared library\n",
            .{ lib_rel, dep_name },
        );
        return FetchError.SecurityScanFailed;
    }
    return true;
}

/// Scans the package at `target_path` and refuses it if a file check fails. The warnings of the word
/// search go to `last`, in place of those of the scan before: a package is scanned again after each
/// change. `built` are the native files that an approved build may have made (`acceptedNativeFilesAlloc`).
pub fn scanPackage(
    allocator: Allocator,
    target_path: []const u8,
    dep_name: []const u8,
    built: []const []const u8,
    last: ?*scanner.ScanReport,
) FetchError!void {
    var rep = scanner.scanPath(allocator, target_path, .package) catch |err| switch (err) {
        error.OutOfMemory => return FetchError.OutOfMemory,
        else => return FetchError.SecurityScanFailed,
    };
    defer rep.deinit();

    var refused: usize = 0;
    next: for (rep.findings.items) |f| {
        if (f.severity != .high) continue;
        if (std.mem.eql(u8, f.rule, "unexpected-native-binary")) {
            for (built) |path| if (std.mem.eql(u8, f.path, path)) continue :next;
        }
        refused += 1;
        std.debug.print("qpk: [HIGH] {s} ({s}): {s}\n", .{ f.path, f.rule, f.detail });
    }
    if (refused > 0) {
        std.debug.print("qpk: paranoid security scan blocked '{s}' ({d} HIGH finding(s))\n", .{ dep_name, refused });
        return FetchError.SecurityScanFailed;
    }
    if (last) |slot| std.mem.swap(scanner.ScanReport, slot, &rep);
}

fn restrictStagingMode(allocator: Allocator, path: []const u8) FetchError!void {
    fsopen.chmodDirPath(allocator, path, 0o700) catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return FetchError.OutOfMemory,
        else => return FetchError.IoFailed,
    };
}

fn pruneEmptyDir(allocator: Allocator, path: []const u8) void {
    const path_z = allocator.dupeSentinel(u8, path, 0) catch return;
    defer allocator.free(path_z);
    _ = fsopen.tryRemoveEmptyDirAtZ(fsopen.CWD, path_z);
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

fn readNoticesFileOptional(allocator: Allocator, path: []const u8) fsopen.Error!?[]u8 {
    if (path.len == 0 or std.mem.indexOfScalar(u8, path, 0) != null) return fsopen.Error.PathEscape;
    if (path[0] != '/') {
        return fsopen.readOptional(allocator, fsopen.CWD, path, .{
            .source = .project,
            .max_bytes = license.ATTRIBUTION_FILE_MAX_BYTES,
        });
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
    return fsopen.readOptional(allocator, pdir.fd, leaf, .{
        .source = .project,
        .max_bytes = license.ATTRIBUTION_FILE_MAX_BYTES,
    });
}

pub const AttributionSyncResult = struct {
    notices_written: bool = false,
    citations_written: bool = false,
    /// The file that the sync works on, so the one that a returned error is about.
    file: []const u8 = license.NOTICES_FILE,
};

fn joinProjectRootFileAlloc(allocator: Allocator, project_root: []const u8, fname: []const u8) Allocator.Error![]u8 {
    const clean = std.mem.trimEnd(u8, project_root, "/");
    if (clean.len == 0 or std.mem.eql(u8, clean, ".")) return allocator.dupe(u8, fname);
    return std.fmt.allocPrint(allocator, "{s}/{s}", .{ clean, fname });
}

/// Single owner for refreshing `THIRD_PARTY_NOTICES.md` and `CITATIONS.md` in a project
/// directory (`project_root` = `"."` or absolute worktree package path).
/// - When `entries.len > 0`, generates both files deterministically and writes each only when changed.
/// - When `entries.len == 0`, updates an existing regular file to the canonical empty form
///   (and leaves absent files absent unless `create_if_empty` is true).
/// Both texts are made and both files are read before the first write. After an error, `res` tells what was written.
pub fn syncProjectAttributionFiles(
    allocator: Allocator,
    io: std.Io,
    project_root: []const u8,
    project_name: []const u8,
    project_version: ?[]const u8,
    manifest_opt: ?*const manifest.Manifest,
    st_opt: ?*const store.Store,
    entries: []const manifest.LockEntry,
    create_if_empty: bool,
    res: *AttributionSyncResult,
) !void {
    res.* = .{};
    const notices_path = try joinProjectRootFileAlloc(allocator, project_root, license.NOTICES_FILE);
    defer allocator.free(notices_path);
    const citations_path = try joinProjectRootFileAlloc(allocator, project_root, license.CITATIONS_FILE);
    defer allocator.free(citations_path);

    const old_notices = try readNoticesFileOptional(allocator, notices_path);
    defer if (old_notices) |old| allocator.free(old);
    const new_notices: ?[]u8 = if (entries.len > 0)
        try manifest.generateNoticesForEntries(allocator, io, st_opt orelse return error.NotInstalled, project_name, project_version, entries)
    else if (old_notices != null or create_if_empty)
        try license.generateNoticesEmpty(allocator, project_name, project_version)
    else
        null;
    defer if (new_notices) |new| allocator.free(new);

    res.file = license.CITATIONS_FILE;
    const old_citations = try readNoticesFileOptional(allocator, citations_path);
    defer if (old_citations) |old| allocator.free(old);
    const new_citations: ?[]u8 = if (entries.len > 0)
        try manifest.generateCitationsForEntries(allocator, io, st_opt.?, project_name, project_version, manifest_opt, entries)
    else if (old_citations != null or create_if_empty)
        try license.generateCitationsEmpty(allocator, project_name, project_version)
    else
        null;
    defer if (new_citations) |new| allocator.free(new);

    if (new_notices) |new| if (old_notices == null or !std.mem.eql(u8, old_notices.?, new)) {
        res.file = license.NOTICES_FILE;
        try writeNoticesFile(allocator, notices_path, new);
        res.notices_written = true;
    };
    if (new_citations) |new| if (old_citations == null or !std.mem.eql(u8, old_citations.?, new)) {
        res.file = license.CITATIONS_FILE;
        try writeNoticesFile(allocator, citations_path, new);
        res.citations_written = true;
    };
}

pub fn makeUniqueStagingDirIn(
    allocator: Allocator,
    io: std.Io,
    staging_parent: []const u8,
    prefix: []const u8,
    dep_name: []const u8,
) FetchError![]u8 {
    const cwd = std.Io.Dir.cwd();
    cwd.createDirPath(io, staging_parent) catch |err| return ioErr(err);
    try restrictStagingMode(allocator, staging_parent);

    const seq = staging_counter;
    staging_counter += 1;
    const dir = try std.fmt.allocPrint(allocator, "{s}/{s}-{s}-{d}", .{ staging_parent, prefix, dep_name, seq });
    errdefer allocator.free(dir);
    try deleteRelTreeFsopen(allocator, dir);
    cwd.createDirPath(io, dir) catch |err| return ioErr(err);
    errdefer fsopen.deleteRelTreeBestEffort(allocator, dir);
    try restrictStagingMode(allocator, dir);
    return dir;
}

fn makeUniqueStagingDir(allocator: Allocator, io: std.Io, prefix: []const u8, dep_name: []const u8) FetchError![]u8 {
    return makeUniqueStagingDirIn(allocator, io, manifest.STORE_DIR ++ "/.staging", prefix, dep_name);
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
        cwd.createDirPath(io, install_rel[0..slash]) catch |err| return ioErr(err);
    }
    try deleteRelTreeFsopen(allocator, install_rel);
    errdefer fsopen.deleteRelTreeBestEffort(allocator, install_rel);
    try tools.runVoid(allocator, io, .copy_fs, .{
        .copy_mode = .recursive_no_deref,
        .copy_src = src_sub,
        .copy_dst = install_rel,
    });

    // Invariant I1 point (a): strip any git metadata at any depth BEFORE scan and hash.
    try admitTree(allocator, install_rel);
    try scanPackage(allocator, install_rel, dep_name, &.{}, null);

    // Always preserve monorepo root `LICENSE` & `NOTICE` attribution files when not shipped in subdir.
    license.preserveMonorepoAttribution(allocator, io, staging_root, install_rel) catch |err| return ioErr(err);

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

    // Validate the entire archive before any staging or extraction. A link in
    // another package may exist, but no member may write through it.
    const listed = try validateArchiveWithLimitsAndPolicy(allocator, io, archive_path, kind == .zip, limits, false, .{}, null);
    defer pruneEmptyDir(allocator, staging_parent);
    const stage_dir = try makeUniqueStagingDirIn(allocator, io, staging_parent, "arc", dep_name);
    defer allocator.free(stage_dir);
    defer fsopen.deleteRelTreeBestEffort(allocator, stage_dir);

    switch (kind) {
        .tar_gz => try tools.runVoid(allocator, io, .tar_extract, .{ .archive_path = archive_path, .extract_dir = stage_dir, .tar_extract_kind = .tar_gz }),
        .tar_xz => try tools.runVoid(allocator, io, .tar_extract, .{ .archive_path = archive_path, .extract_dir = stage_dir, .tar_extract_kind = .tar_xz }),
        .tar_bz2 => try tools.runVoid(allocator, io, .tar_extract, .{ .archive_path = archive_path, .extract_dir = stage_dir, .tar_extract_kind = .tar_bz2 }),
        .tar => try tools.runVoid(allocator, io, .tar_extract, .{ .archive_path = archive_path, .extract_dir = stage_dir, .tar_extract_kind = .tar }),
        .zip => try tools.runVoid(allocator, io, .zip_extract, .{ .archive_path = archive_path, .extract_dir = stage_dir }),
    }
    try one_tree.checkUnpacked(allocator, stage_dir, .files, listed);

    return try extractSubdirClean(allocator, io, stage_dir, subdir, install_rel, dep_name);
}

const VerifiedSourceLayout = struct {
    closure_subdir: ?[]u8 = null,

    fn deinit(self: *VerifiedSourceLayout, a: Allocator) void {
        if (self.closure_subdir) |s| a.free(s);
    }
};

fn loadReleaseCandidateManifest(
    allocator: Allocator,
    _: std.Io,
    dir_path: []const u8,
) FetchError!?manifest.Manifest {
    const st_opt = fsopen.statAnyOptional(allocator, fsopen.CWD, dir_path, .{
        .source = .typed,
        .max_bytes = 0,
    }) catch |err| return hashMapFsErr(err);
    const st = st_opt orelse return null;
    if (st.kind != .directory) return null;
    return dep_manifest.sourceManifestAt(allocator, dir_path) catch |err| switch (err) {
        error.OutOfMemory => return FetchError.OutOfMemory,
        error.PathEscape => return FetchError.PathEscape,
        error.IoFailed => return FetchError.IoFailed,
        else => return FetchError.InvalidTransitiveManifest,
    };
}

/// Single consumer owner for validating an extracted GitHub release `source_archive` against
/// `release.json`'s declared `source_layout` (`package_root` | `closure`) or legacy bounded
/// probing when `source_layout` is omitted (#1807).
/// Compares the extracted `quickpack.yaml`'s `package.name` against `release.json`'s signed
/// `"package"` field (preserving `qpk add --name` aliases while refusing wrong packages).
fn verifyExtractedReleaseSourceLayout(
    allocator: Allocator,
    io: std.Io,
    extracted_dir: []const u8,
    dep: *const manifest.DepSpec,
    sel: *const release_fetch.SelectedReleaseArchive,
) FetchError!VerifiedSourceLayout {
    if (sel.source_layout) |layout| {
        switch (layout) {
            .package_root => {
                var root_m = (try loadReleaseCandidateManifest(allocator, io, extracted_dir)) orelse {
                    std.debug.print(
                        "qpk: release '{s}' (source_layout=package_root) for '{s}' is missing root quickpack.yaml\n",
                        .{ sel.tag, dep.name },
                    );
                    return FetchError.InvalidTransitiveManifest;
                };
                defer root_m.deinit();
                if (!std.mem.eql(u8, root_m.name, sel.package_name)) {
                    std.debug.print(
                        "qpk: release '{s}' archive root quickpack.yaml declares package '{s}', expected '{s}' (from release.json)\n",
                        .{ sel.tag, root_m.name, sel.package_name },
                    );
                    return FetchError.InvalidTransitiveManifest;
                }
                return .{ .closure_subdir = null };
            },
            .closure => {
                const raw_src_sub = sel.source_subdir orelse return FetchError.InvalidTransitiveManifest;
                const norm_sub = release_fetch.validateDeclaredClosureSubdir(
                    sel.tag,
                    dep.name,
                    dep.subdir,
                    raw_src_sub,
                ) catch |err| return mapReleaseFetchErr(err);
                const sub_dir = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ extracted_dir, norm_sub });
                defer allocator.free(sub_dir);
                var sub_m = (try loadReleaseCandidateManifest(allocator, io, sub_dir)) orelse {
                    std.debug.print(
                        "qpk: release '{s}' (source_layout=closure) is missing '{s}/quickpack.yaml' for package '{s}'\n",
                        .{ sel.tag, norm_sub, sel.package_name },
                    );
                    return FetchError.InvalidTransitiveManifest;
                };
                defer sub_m.deinit();
                if (!std.mem.eql(u8, sub_m.name, sel.package_name)) {
                    std.debug.print(
                        "qpk: release '{s}' archive manifest at '{s}/quickpack.yaml' declares package '{s}', expected '{s}' (from release.json)\n",
                        .{ sel.tag, norm_sub, sub_m.name, sel.package_name },
                    );
                    return FetchError.InvalidTransitiveManifest;
                }
                return .{ .closure_subdir = try allocator.dupe(u8, norm_sub) };
            },
        }
    }

    // Legacy release without `source_layout` (e.g. qpk 0.6.0 / third-party releases):
    // probe `<extracted>` and `<extracted>/<dep.subdir>` through the normal bounded manifest
    // reader and accept iff EXACTLY ONE matches `package.name == release.json.package`.
    var root_matches = false;
    if (try loadReleaseCandidateManifest(allocator, io, extracted_dir)) |rm_val| {
        var rm = rm_val;
        defer rm.deinit();
        if (std.mem.eql(u8, rm.name, sel.package_name)) root_matches = true;
    }

    var sub_matches = false;
    const norm_dep_sub: ?[]const u8 = if (dep.subdir) |sd| manifest.normalizeRelativeSubdir(sd) else null;
    if (norm_dep_sub) |ns| {
        const sub_dir = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ extracted_dir, ns });
        defer allocator.free(sub_dir);
        if (try loadReleaseCandidateManifest(allocator, io, sub_dir)) |sm_val| {
            var sm = sm_val;
            defer sm.deinit();
            if (std.mem.eql(u8, sm.name, sel.package_name)) sub_matches = true;
        }
    }

    if (root_matches and sub_matches) {
        std.debug.print(
            "qpk: ambiguous legacy release archive for '{s}' ('{s}'): both archive root and '{s}' declare package '{s}'; republish with explicit source_layout in release.json\n",
            .{ dep.name, sel.tag, norm_dep_sub.?, sel.package_name },
        );
        return FetchError.InvalidTransitiveManifest;
    }
    if (!root_matches and !sub_matches) {
        std.debug.print(
            "qpk: legacy release archive for '{s}' ('{s}') does not contain a quickpack.yaml matching package '{s}' (from release.json)\n",
            .{ dep.name, sel.tag, sel.package_name },
        );
        return FetchError.InvalidTransitiveManifest;
    }
    if (sub_matches) {
        return .{ .closure_subdir = try allocator.dupe(u8, norm_dep_sub.?) };
    }
    return .{ .closure_subdir = null };
}

/// The lock fields that say which source an entry pins: `source_sha256`, `prepared_sha256` and
/// `adapter`. They come from a source tree or from the lock entry being replayed, never from a
/// ready-built tree, so every machine writes the same lock (D3).
/// zigcheck LI-1 and LI-2 keep `installDepWithOptions` from setting them in another way.
const LockIdentity = struct {
    id_source: [64]u8,
    id_prepared: [64]u8,
    id_adapter: ?[]u8,

    /// The owned lock fields; `into` moves them into the entry.
    const Pins = struct {
        sha256: []u8,
        source_sha256: []u8,
        prepared_sha256: []u8,
        adapter: ?[]u8,

        fn deinit(self: *Pins, a: Allocator) void {
            a.free(self.sha256);
            a.free(self.source_sha256);
            a.free(self.prepared_sha256);
            if (self.adapter) |s| a.free(s);
        }

        fn into(self: Pins, base: manifest.LockEntry) manifest.LockEntry {
            var entry = base;
            entry.sha256 = self.sha256;
            entry.source_sha256 = self.source_sha256;
            entry.prepared_sha256 = self.prepared_sha256;
            entry.adapter = self.adapter;
            return entry;
        }
    };

    fn deinit(self: *LockIdentity, a: Allocator) void {
        if (self.id_adapter) |s| a.free(s);
    }

    /// `source_digest` is the digest of the fetched source tree. `changed` says that patches or a
    /// generated manifest were written into `tree` since.
    fn ofSourceTree(
        a: Allocator,
        tree: []const u8,
        source_digest: [64]u8,
        changed: bool,
        adapter_kind: ?[]const u8,
    ) FetchError!LockIdentity {
        const prepared_digest = if (changed) try sha256Path(a, tree) else source_digest;
        return .{
            .id_source = source_digest,
            .id_prepared = prepared_digest,
            .id_adapter = if (adapter_kind) |k| try a.dupe(u8, k) else null,
        };
    }

    /// Null when there is no locked entry, or one without digests.
    fn ofLockEntry(a: Allocator, options: *const InstallOptions) Allocator.Error!?LockIdentity {
        return .{
            .id_source = options.locked_source_sha256 orelse return null,
            .id_prepared = options.locked_prepared_sha256 orelse return null,
            .id_adapter = if (options.lockedAdapter()) |k| try a.dupe(u8, k) else null,
        };
    }

    fn source(self: *const LockIdentity) [64]u8 {
        return self.id_source;
    }

    fn prepared(self: *const LockIdentity) [64]u8 {
        return self.id_prepared;
    }

    fn pinsAlloc(self: *const LockIdentity, a: Allocator) Allocator.Error!Pins {
        const sha = try manifest.formatTreeDigestV2(a, &self.id_prepared);
        errdefer a.free(sha);
        const source_sha = try manifest.formatTreeDigestV2(a, &self.id_source);
        errdefer a.free(source_sha);
        const prepared_sha = try manifest.formatTreeDigestV2(a, &self.id_prepared);
        errdefer a.free(prepared_sha);
        return .{
            .sha256 = sha,
            .source_sha256 = source_sha,
            .prepared_sha256 = prepared_sha,
            .adapter = if (self.id_adapter) |k| try a.dupe(u8, k) else null,
        };
    }
};

/// What `detectAndSynthesize` made the files of `dep` from. Null if it did not, or if anything else also
/// changed them: patches or an adapter of the project, or the rest of a closure.
fn originOf(dep: *const manifest.DepSpec, source_sha256: *const [64]u8, adapter_kind: ?[]const u8) ?global_store.Origin {
    const kind = adapter_kind orelse return null;
    if (dep.patches.items.len > 0 or dep.effectiveAdapter() != .none) return null;
    if (std.mem.eql(u8, kind, adapter.AdapterKind.monorepo_closure.asString())) return null;
    return .{ .source_sha256 = source_sha256, .adapter = kind, .package = dep.name };
}

/// The package folder of a git source whose `files:` also list what its build reads from the same
/// commit. Such a tree keeps the folders of the repository. Null for every other source, and when
/// no listed path holds the folder.
fn closureSubdir(dep: *const manifest.DepSpec) ?[]const u8 {
    if (dep.source != .github and dep.source != .git) return null;
    const sub = manifest.normalizeRelativeSubdir(dep.subdir orelse return null) orelse return null;
    return if (fileListHolds(dep.files.items, sub)) sub else null;
}

/// Releases hold whole packages and closures, never single files.
fn releaseCanHold(dep: *const manifest.DepSpec) bool {
    return dep.files.items.len == 0 or closureSubdir(dep) != null;
}

fn fileListHolds(files: []const []u8, subdir: []const u8) bool {
    for (files) |rel| {
        if (isSameOrInside(subdir, manifest.normalizeRelativeSubdir(rel) orelse continue)) return true;
    }
    return false;
}

/// Names the paths under `files:` that the commit's own list `own` leaves out. A path of qpk's
/// built-in list was not added by the user, so it needs no note.
fn noteDroppedFiles(dep: *const manifest.DepSpec, own: []const []u8) void {
    const list = short_names.ownListFor(dep) orelse return;
    next: for (dep.files.items) |rel| {
        const path = manifest.normalizeRelativeSubdir(rel) orelse continue;
        if (fileListHolds(own, path)) continue;
        for (list.compiled) |known| if (std.mem.eql(u8, known, path)) continue :next;
        std.debug.print(
            "qpk: {s}: '{s}' under files: is not installed; the commit has its own list of paths ({s})\n",
            .{ dep.name, path, std.fs.path.basename(manifest.QPK_PATHS_FILE) },
        );
    }
}

/// Names the paths under `files:` that a release does not hold. `tree` is its unpacked source archive.
fn noteFilesNotInRelease(a: Allocator, dep: *const manifest.DepSpec, tree: []const u8) FetchError!void {
    const missing = try filesNotInReleaseAlloc(a, dep, tree);
    defer a.free(missing);
    for (missing) |path| {
        std.debug.print("qpk: {s}: '{s}' under files: is not installed; the archive of the release does not hold it\n", .{ dep.name, path });
    }
}

/// The paths are parts of `dep`. Those that an older qpk wrote are left out: the user did not ask for them.
fn filesNotInReleaseAlloc(a: Allocator, dep: *const manifest.DepSpec, tree: []const u8) FetchError![]const []const u8 {
    const package = closureSubdir(dep) orelse return &.{};
    var dir = store.Dir.openPath(a, tree) catch |err| return hashMapErr(err);
    defer dir.close();
    var missing: std.ArrayListUnmanaged([]const u8) = .empty;
    errdefer missing.deinit(a);
    for (dep.files.items) |rel| {
        const path = manifest.normalizeRelativeSubdir(rel) orelse continue;
        if (isSameOrInside(package, path) or short_names.olderQpkWrote(dep, path)) continue;
        const held = fsopen.statAnyOptional(a, dir.fd, path, .{ .source = .project, .max_bytes = 0 }) catch |err| return hashMapFsErr(err);
        if (held == null) try missing.append(a, path);
    }
    return missing.toOwnedSlice(a);
}

test "the files: that the public qpk 0.7.3 wrote for qsrv are not reported, one of the user is" {
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    // The source archive of a release that holds only the folder of the package.
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "quickpack.yaml", .data = "package:\n  name: quickserve\n" });
    const tree = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(tree);
    const entry = "libs:\n  quickserve:\n    source: github\n    repo: {s}\n    subdir: packages/quickserve\n    version: \"^0.1.3\"\n    files:\n";
    // Half of the list that `qpk add qsrv` of 0.7.3 wrote, of every kind: root files, folders, single files.
    const written =
        \\      - LICENSE
        \\      - THIRD-PARTY-MLX.txt
        \\      - packages/fsopen
        \\      - packages/qsenv
        \\      - packages/qsgate
        \\      - packages/qslifecycle
        \\      - packages/qsyaml
        \\      - packages/quickcache
        \\      - packages/quickdevice
        \\      - packages/quickengine
        \\      - packages/quickformats
        \\      - packages/quickpack/build.zig
        \\      - packages/quickpack/src/lookup.zig
        \\      - packages/quickpack/src/tree_walk.zig
        \\      - packages/quickplan
        \\      - packages/quickserve
        \\      - packages/quickstream
        \\      - packages/quickterm
        \\      - packages/quicktok
        \\      - recipes
        \\      - scripts/qpk-paths.tsv
        \\
    ;
    for ([_]struct { repo: []const u8, more: []const u8, want: usize }{
        .{ .repo = "quicksilver-ai/quicksilver", .more = "", .want = 0 },
        .{ .repo = "quicksilver-ai/quicksilver", .more = "      - packages/quickpack/src\n      - docs/extra\n", .want = 2 },
        // The same list for a package of somebody else comes from its user.
        .{ .repo = "someone/quicksilver", .more = "", .want = 20 },
    }) |case| {
        const head = try std.mem.replaceOwned(u8, gpa, "package:\n  name: app\n" ++ entry, "{s}", case.repo);
        defer gpa.free(head);
        const text = try std.mem.concat(gpa, u8, &.{ head, written, case.more });
        defer gpa.free(text);
        var m = try manifest.Manifest.parseFromYaml(gpa, text);
        defer m.deinit();
        const missing = try filesNotInReleaseAlloc(gpa, &m.deps.items[0], tree);
        defer gpa.free(missing);
        try std.testing.expectEqual(case.want, missing.len);
    }
}

test "error-path: noteFilesNotInRelease, filesNotInReleaseAlloc" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(std.testing.io, "src");
    const tree = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(tree);
    var m = try manifest.Manifest.parseFromYaml(gpa, "package:\n  name: app\nlibs:\n  x:\n    repo: acme/mono\n    subdir: packages/x\n    files: [packages/x, src, docs/extra]\n");
    defer m.deinit();
    const runs = try qsgate.run(struct {
        fn body(a: Allocator, dep: *const manifest.DepSpec, dir: []const u8) !void {
            try noteFilesNotInRelease(a, dep, dir);
            const missing = try filesNotInReleaseAlloc(a, dep, dir);
            defer a.free(missing);
            if (missing.len != 1 or !std.mem.eql(u8, missing[0], "docs/extra")) return error.TestUnexpectedResult;
        }
    }.body, .{ &m.deps.items[0], tree });
    try std.testing.expect(runs >= 2);
}

const BadPath = struct { path: []const u8, err: FetchError };

fn firstBadPath(files: []const []u8) ?BadPath {
    for (files, 0..) |rel, i| {
        if (!manifest.isSafeSubdir(rel)) return .{ .path = rel, .err = FetchError.PathEscape };
        for (files[0..i]) |prev| {
            if (isSameOrInside(prev, rel) or isStrictlyInside(rel, prev))
                return .{ .path = rel, .err = FetchError.InvalidSubdir };
        }
    }
    return null;
}

fn checkFileList(files: []const []u8) FetchError!void {
    if (firstBadPath(files)) |bad| return bad.err;
}

/// Writes the generated root manifest of a closure into `tree`. `package_name` is the name that a
/// release declares; a commit declares none. `origin` is the dependency that `tree` was fetched for.
pub fn writeClosureManifest(
    allocator: Allocator,
    io: std.Io,
    tree: []const u8,
    subdir: []const u8,
    package_name: ?[]const u8,
    origin: *const manifest.DepSpec,
) FetchError!adapter.AdaptedPackage {
    var adapted = adapter.synthesizeFromMonorepoClosure(allocator, io, tree, subdir, package_name, origin) catch |err| switch (err) {
        error.OutOfMemory => return FetchError.OutOfMemory,
        error.PathEscape => return FetchError.PathEscape,
        else => return FetchError.InvalidAdapter,
    };
    errdefer adapted.deinit(allocator);
    adapter.writeAdaptedManifest(allocator, io, tree, &adapted) catch |err| switch (err) {
        error.OutOfMemory => return FetchError.OutOfMemory,
        error.ManifestNotReadBack => return FetchError.InvalidAdapter,
        else => return FetchError.IoFailed,
    };
    return adapted;
}

/// Where a shell build runs, and what it runs. A command `cd '<folder>' && <rest>`, as qpk writes it
/// for a closure, starts in that folder, so that every path that qpk gives to the build is relative
/// to it. It never runs from another folder: a bad folder stops the build.
const ShellBuild = struct {
    /// Owned.
    dir: []u8,
    /// Points into the build text.
    cmd: []const u8,

    fn deinit(self: *const ShellBuild, a: Allocator) void {
        a.free(self.dir);
    }

    fn of(a: Allocator, tree: []const u8, text: []const u8, dep_name: []const u8) FetchError!ShellBuild {
        const split = try adapter.splitSubdirCmdAlloc(a, text) orelse
            return .{ .dir = try a.dupe(u8, tree), .cmd = text };
        defer a.free(split.subdir);

        // Only the place of the build uses the normal form. The text of locks and approvals stays.
        var short: []const u8 = std.mem.trimEnd(u8, split.subdir, "/");
        while (std.mem.startsWith(u8, short, "./")) short = short[2..];
        if (std.mem.eql(u8, short, ".")) return .{ .dir = try a.dupe(u8, tree), .cmd = split.cmd };
        const folder = manifest.normalizeRelativeSubdir(split.subdir) orelse split.subdir;
        const dir = subdirWithoutLinksAlloc(a, tree, folder) catch |err| {
            if (err != FetchError.OutOfMemory) std.debug.print(
                "qpk: cannot build '{s}': '{s}' must be a folder of the package, and no part of its path can be a link\n",
                .{ dep_name, split.subdir },
            );
            return err;
        };
        return .{ .dir = dir, .cmd = split.cmd };
    }
};

test "error-path: ShellBuild.of, subdirWithoutLinksAlloc" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "tree/packages/real");
    try tmp.dir.createDirPath(io, "outside/real");
    try tmp.dir.writeFile(io, .{ .sub_path = "tree/packages/file", .data = "x" });
    try tmp.dir.symLink(io, "real", "tree/packages/link", .{});
    try tmp.dir.symLink(io, "../outside", "tree/away", .{});
    const tree = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/tree", .{&tmp.sub_path});
    defer gpa.free(tree);

    for ([_][2][]const u8{
        .{ "cd 'packages/real' && make lib", "/tree/packages/real" },
        .{ "cd './packages/real' && make lib", "/tree/packages/real" },
        .{ "cd 'packages/real/' && make lib", "/tree/packages/real" },
        .{ "cd '.' && make lib", "/tree" },
        .{ "cd './' && make lib", "/tree" },
    }) |row| {
        const run = try ShellBuild.of(gpa, tree, row[0], "p");
        defer run.deinit(gpa);
        try std.testing.expect(std.mem.endsWith(u8, run.dir, row[1]));
        try std.testing.expectEqualStrings("make lib", run.cmd);
    }

    // Any other text runs as it is written, at the root of the package.
    for ([_][]const u8{ "make lib", "cd packages/real && make lib" }) |text| {
        const plain = try ShellBuild.of(gpa, tree, text, "p");
        defer plain.deinit(gpa);
        try std.testing.expectEqualStrings(tree, plain.dir);
        try std.testing.expectEqualStrings(text, plain.cmd);
    }

    for ([_]struct { []const u8, FetchError }{
        .{ "cd 'packages/link' && make", FetchError.PathEscape },
        .{ "cd 'away/real' && make", FetchError.PathEscape },
        .{ "cd 'packages/file' && make", FetchError.SubdirNotFound },
        .{ "cd 'packages/none' && make", FetchError.SubdirNotFound },
        .{ "cd './packages/link/' && make", FetchError.PathEscape },
        .{ "cd '../outside' && make", FetchError.InvalidSubdir },
        .{ "cd './packages/../../outside' && make", FetchError.InvalidSubdir },
        .{ "cd 'packages//real' && make", FetchError.InvalidSubdir },
        .{ "cd '/tmp' && make", FetchError.InvalidSubdir },
        .{ "cd '' && make", FetchError.InvalidSubdir },
    }) |row| try std.testing.expectError(row[1], ShellBuild.of(gpa, tree, row[0], "p"));

    const runs = try qsgate.run(struct {
        fn body(a: Allocator, root: []const u8) !void {
            const got = try ShellBuild.of(a, root, "cd 'packages/real' && make", "p");
            got.deinit(a);
            a.free(try subdirWithoutLinksAlloc(a, root, "packages/real"));
        }
    }.body, .{tree});
    try std.testing.expect(runs >= 2);
}

fn readPackageManifestBytes(allocator: Allocator, dir_path: []const u8) FetchError![]u8 {
    var dir = store.Dir.openPath(allocator, dir_path) catch |err| return hashMapErr(err);
    defer dir.close();
    return dir.readRegular(manifest.MANIFEST_FILE, manifest.manifest_max_bytes) catch |err| switch (err) {
        error.OutOfMemory => FetchError.OutOfMemory,
        else => FetchError.InvalidTransitiveManifest,
    };
}

/// The lock identity of a release for which this machine takes the ready-built archive. `src_tree`
/// is its extracted source archive. Refuses a ready-built archive whose quickpack.yaml differs from
/// the source's: dependencies and build commands are read from the installed one.
fn readyBuiltSourceIdentity(
    allocator: Allocator,
    io: std.Io,
    src_tree: []const u8,
    src_digest: [64]u8,
    ready_built_tree: []const u8,
    dep: *const manifest.DepSpec,
    sel: *const release_fetch.SelectedReleaseArchive,
) FetchError!LockIdentity {
    var layout = try verifyExtractedReleaseSourceLayout(allocator, io, src_tree, dep, sel);
    defer layout.deinit(allocator);
    release_fetch.verifySourceReleaseTreeHasNoBinaries(allocator, src_tree, dep.name) catch |err| return switch (err) {
        release_fetch.Error.OutOfMemory => FetchError.OutOfMemory,
        release_fetch.Error.IoFailed => FetchError.IoFailed,
        else => FetchError.SecurityScanFailed,
    };

    const src_pkg = if (layout.closure_subdir) |sub|
        try std.fmt.allocPrint(allocator, "{s}/{s}", .{ src_tree, sub })
    else
        try allocator.dupe(u8, src_tree);
    defer allocator.free(src_pkg);
    const src_yaml = try readPackageManifestBytes(allocator, src_pkg);
    defer allocator.free(src_yaml);
    const ready_yaml = try readPackageManifestBytes(allocator, ready_built_tree);
    defer allocator.free(ready_yaml);
    if (!std.mem.eql(u8, src_yaml, ready_yaml)) {
        std.debug.print(
            "qpk: '{s}': quickpack.yaml in the ready-built archive '{s}' differs from the one in the source archive '{s}'; the publisher must publish the release again\n",
            .{ dep.name, sel.asset_name, sel.source_asset_name },
        );
        return FetchError.InvalidTransitiveManifest;
    }
    try noteFilesNotInRelease(allocator, dep, src_tree);

    const sub = layout.closure_subdir orelse
        return LockIdentity.ofSourceTree(allocator, src_tree, src_digest, false, null);
    var adapted = try writeClosureManifest(allocator, io, src_tree, sub, sel.package_name, dep);
    defer adapted.deinit(allocator);
    return LockIdentity.ofSourceTree(allocator, src_tree, src_digest, true, adapted.kind.asString());
}

fn mapReleaseFetchErr(err: release_fetch.Error) FetchError {
    return switch (err) {
        release_fetch.Error.OutOfMemory => FetchError.OutOfMemory,
        release_fetch.Error.InsecureUrl => FetchError.InsecureUrl,
        release_fetch.Error.TagMoved => FetchError.RefMoved,
        release_fetch.Error.ArchiveDigestMismatch => FetchError.HashMismatch,
        release_fetch.Error.AmbiguousPrebuiltAsset => FetchError.AmbiguousPrebuiltAsset,
        release_fetch.Error.InvalidReleaseSignature => FetchError.InvalidReleaseSignature,
        release_fetch.Error.LockFlagConflict => FetchError.LockFlagConflict,
        release_fetch.Error.IoFailed => FetchError.IoFailed,
        release_fetch.Error.ReleasePageLimitExceeded, release_fetch.Error.InvalidReleaseMetadata, release_fetch.Error.CommandFailed => FetchError.CommandFailed,
    };
}

fn effectivePrebuiltHost(options: InstallOptions, kind: manifest.DepKind) release_fetch.PrebuiltHost {
    if (options.prebuilt_host) |ph| {
        var next = ph.withPkgKind(kind);
        if (next.os.len == 0) next.os = options.target_triple.os;
        if (next.arch.len == 0) next.arch = options.target_triple.arch;
        if (next.backend.len == 0) next.backend = options.target_triple.backend;
        next.key_lines = options.key_lines;
        return next;
    }
    return .{
        .key_lines = options.key_lines,
        .os = options.target_triple.os,
        .arch = options.target_triple.arch,
        .backend = options.target_triple.backend,
        .pkg_kind = kind,
        .home_env = options.home_env,
    };
}

/// Verifies every release-pinned entry (`tag` / `archive_sha256`) in a locked section
/// during `qpk install --frozen` (non-offline) using `GitListingCache` for remote tag
/// lookup (`QPK-1` single owner) and `release_fetch` for release metadata/archive checks.
pub fn verifyFrozenSectionReleasePins(
    allocator: Allocator,
    io: std.Io,
    section: *const manifest.LockSection,
    prebuilt_host: release_fetch.PrebuiltHost,
    from_source: bool,
    api_base_opt: ?[]const u8,
    tool_env: tools.EnvLookup,
) FetchError!void {
    var listings: GitListingCache = .{};
    defer listings.deinit(allocator);

    for (section.entries.items) |*entry| {
        if (entry.source != .github and (entry.source != .git or entry.archive_sha256 == null)) continue;
        if (entry.tag == null) continue;
        const slug = manifest.extractGithubSlug(entry.resolved) orelse entry.resolved;
        const git_url = try std.fmt.allocPrint(allocator, "https://github.com/{s}.git", .{slug});
        defer allocator.free(git_url);
        const ls_out = try listings.getOrFetch(allocator, io, git_url, tool_env);
        const entry_from_source = from_source or entry.patches.items.len > 0 or entry.adapter != null;
        release_fetch.verifyFrozenEntryReleasePin(
            allocator,
            io,
            entry,
            slug,
            git_url,
            ls_out,
            prebuilt_host,
            entry_from_source,
            api_base_opt,
            tool_env,
        ) catch |err| return mapReleaseFetchErr(err);
    }
}

fn extractArchiveRootInStagingWithLimits(
    allocator: Allocator,
    io: std.Io,
    archive_path: []const u8,
    install_rel: []const u8,
    dep_name: []const u8,
    staging_parent: []const u8,
    limits: ArchiveLimits,
    skip_paranoid_scan: bool,
) FetchError![64]u8 {
    return extractArchiveRootInStagingWithLimitsAndEnv(
        allocator,
        io,
        archive_path,
        install_rel,
        dep_name,
        staging_parent,
        limits,
        skip_paranoid_scan,
        false,
        .{},
        null,
    );
}

/// Fine-grained rejection reason reported by `validateMembersWithLimitsAndPolicy`
/// so callers (e.g. `publish_release.verifySuppliedSourceArchive`) can emit exact diagnostics
/// without duplicating tar-listing validation (#1753).
pub const ArchiveRejectKind = enum {
    none,
    forbidden_entry_type,
    forbidden_mode_bits,
    absolute_member,
    unsafe_member,
    duplicate_member,
    joined_names,
    git_metadata,
    empty_archive,
    listing_mismatch,
    limits_exceeded,
};

/// Single hardened archive validation + private-staging extraction owner shared by
/// `qpk install` and `qpk publish --asset`/`--check`/`--source-archive` (#1641, #1753).
/// Enforces entry limits, uncompressed byte limits, traversal/duplicate/malformed-line refusal,
/// setuid/setgid/sticky refusal, strict symlink refusal (`strict_release`), `.git` refusal/stripping,
/// and optional paranoid scan.
pub fn extractVerifiedTarballToDir(
    allocator: Allocator,
    io: std.Io,
    archive_path: []const u8,
    dest_dir: []const u8,
    pkg_label: []const u8,
    staging_parent: []const u8,
    tool_env: tools.EnvLookup,
) FetchError![64]u8 {
    return extractVerifiedTarballToDirWithLimitsAndDiag(
        allocator,
        io,
        archive_path,
        dest_dir,
        pkg_label,
        staging_parent,
        .{},
        tool_env,
        null,
    );
}

pub fn extractVerifiedTarballToDirWithLimitsAndDiag(
    allocator: Allocator,
    io: std.Io,
    archive_path: []const u8,
    dest_dir: []const u8,
    pkg_label: []const u8,
    staging_parent: []const u8,
    limits: ArchiveLimits,
    tool_env: tools.EnvLookup,
    reject_out: ?*ArchiveRejectKind,
) FetchError![64]u8 {
    return extractArchiveRootInStagingWithLimitsAndEnv(
        allocator,
        io,
        archive_path,
        dest_dir,
        pkg_label,
        staging_parent,
        limits,
        true,
        true,
        tool_env,
        reject_out,
    );
}

fn extractArchiveRootInStagingWithLimitsAndEnv(
    allocator: Allocator,
    io: std.Io,
    archive_path: []const u8,
    install_rel: []const u8,
    dep_name: []const u8,
    staging_parent: []const u8,
    limits: ArchiveLimits,
    skip_paranoid_scan: bool,
    strict_release: bool,
    tool_env: tools.EnvLookup,
    reject_out: ?*ArchiveRejectKind,
) FetchError![64]u8 {
    const kind = detectArchiveKind(archive_path) orelse return FetchError.UnsupportedArchive;

    const listed = try validateArchiveWithLimitsAndPolicy(allocator, io, archive_path, kind == .zip, limits, strict_release, tool_env, reject_out);
    defer pruneEmptyDir(allocator, staging_parent);
    const stage_dir = try makeUniqueStagingDirIn(allocator, io, staging_parent, "relarc", dep_name);
    defer allocator.free(stage_dir);
    defer fsopen.deleteRelTreeBestEffort(allocator, stage_dir);

    switch (kind) {
        .tar_gz => try tools.runVoid(allocator, io, .tar_extract, .{ .archive_path = archive_path, .extract_dir = stage_dir, .tar_extract_kind = .tar_gz, .env_lookup = tool_env }),
        .tar_xz => try tools.runVoid(allocator, io, .tar_extract, .{ .archive_path = archive_path, .extract_dir = stage_dir, .tar_extract_kind = .tar_xz, .env_lookup = tool_env }),
        .tar_bz2 => try tools.runVoid(allocator, io, .tar_extract, .{ .archive_path = archive_path, .extract_dir = stage_dir, .tar_extract_kind = .tar_bz2, .env_lookup = tool_env }),
        .tar => try tools.runVoid(allocator, io, .tar_extract, .{ .archive_path = archive_path, .extract_dir = stage_dir, .tar_extract_kind = .tar, .env_lookup = tool_env }),
        .zip => try tools.runVoid(allocator, io, .zip_extract, .{ .archive_path = archive_path, .extract_dir = stage_dir, .env_lookup = tool_env }),
    }
    one_tree.checkUnpacked(allocator, stage_dir, .files, listed) catch |err| {
        if (err == error.PathEscape) setArchiveReject(reject_out, .joined_names);
        return err;
    };

    try deleteRelTreeFsopen(allocator, install_rel);
    try tools.runVoid(allocator, io, .copy_fs, .{
        .copy_mode = .recursive_no_deref,
        .copy_src = stage_dir,
        .copy_dst = install_rel,
        .env_lookup = tool_env,
    });
    try admitTree(allocator, install_rel);
    if (!skip_paranoid_scan) {
        try scanPackage(allocator, install_rel, dep_name, &.{}, null);
    }
    return try sha256Path(allocator, install_rel);
}

fn matchesAnyPattern(patterns: []const []u8, path: []const u8) bool {
    if (patterns.len == 0) return true;
    const base = if (std.mem.lastIndexOfScalar(u8, path, '/')) |i| path[i + 1 ..] else path;
    for (patterns) |pat| {
        if (fsopen.globMatch(pat, path) or fsopen.globMatch(pat, base)) return true;
    }
    return false;
}

/// Resolved built-library expectation for an approved build, with both path suffix and
/// expected binary format derived from the single `manifest.sharedLibTargetForOs(target_os)` call.
pub const ExpectedBuiltLibrary = struct {
    rel_path: []u8,
    source: manifest.ResolvedDepEntrypoint.Source,
    format: ?scanner.SharedLibFormat,

    pub fn deinit(self: *ExpectedBuiltLibrary, allocator: Allocator) void {
        allocator.free(self.rel_path);
    }
};

/// Returns whether the selected built entrypoint was explicitly declared (native `quickpack.yaml`,
/// consumer `dep.entrypoints`, or an overlay entrypoint/library matching the chosen slot) rather
/// than synthesized heuristically by the auto-adapter.
fn isExplicitBuiltEntrypoint(
    source: manifest.ResolvedDepEntrypoint.Source,
    is_adapted: bool,
    overlay_ptr: ?*const adapter.AdapterOverlay,
) bool {
    return switch (source) {
        .consumer_specific, .consumer_default, .package_specific => true,
        .package_default => !is_adapted or
            (if (overlay_ptr) |ov| ov.library != null or ov.entrypoints.contains("default") else false),
    };
}

/// Returns the target-resolved relative library path, entrypoint source, and expected binary
/// format for an approved build using required `target_os` (no host default).
pub fn selectExpectedBuiltLibraryAlloc(
    allocator: Allocator,
    dep: *const manifest.DepSpec,
    pkg_manifest: ?*const manifest.Manifest,
    active_endpoint: []const u8,
    target_os: []const u8,
) (Allocator.Error || error{UnsupportedTargetOs})!?ExpectedBuiltLibrary {
    const ep_res = manifest.resolveDepEntrypointWithSource(dep, pkg_manifest, active_endpoint) orelse return null;
    const lib_target = manifest.sharedLibTargetForOs(target_os) orelse return error.UnsupportedTargetOs;
    const resolved = try manifest.resolveLibraryPathAlloc(allocator, ep_res.spec.library, target_os);
    errdefer allocator.free(resolved);
    if (manifest.isSafeRelPath(resolved) and std.mem.endsWith(u8, resolved, lib_target.suffix)) {
        return .{
            .rel_path = resolved,
            .source = ep_res.source,
            .format = lib_target.format,
        };
    }
    allocator.free(resolved);
    return null;
}

/// Returns the target-resolved relative library path (within the installed package directory)
/// expected from an approved build, using the canonical dependency entrypoint selector
/// (`manifest.resolveDepEntrypointWithSource`) and required `target_os` (`{ext}` expansion).
pub fn selectExpectedBuiltLibraryRelAlloc(
    allocator: Allocator,
    dep: *const manifest.DepSpec,
    pkg_manifest: ?*const manifest.Manifest,
    active_endpoint: []const u8,
    target_os: []const u8,
) (Allocator.Error || error{UnsupportedTargetOs})!?[]u8 {
    const sel = (try selectExpectedBuiltLibraryAlloc(allocator, dep, pkg_manifest, active_endpoint, target_os)) orelse return null;
    return sel.rel_path;
}

/// The native files that an approved build may leave in `tree`, as paths that start with `tree`: the
/// declared entrypoint library, and the programs that the package itself names under `bin:`. The install
/// and `qpk scan` both ask here (#1958), only for a build. A native program that is not an executable for
/// `target_os` and `target_arch` is refused. A script is not native, so it is not in the result.
fn acceptedNativeFilesAlloc(
    allocator: Allocator,
    tree: []const u8,
    dep: *const manifest.DepSpec,
    pkg_manifest: ?*const manifest.Manifest,
    active_endpoint: []const u8,
    target_os: []const u8,
    target_arch: []const u8,
    is_adapted: bool,
    overlay_ptr: ?*const adapter.AdapterOverlay,
) FetchError![][]u8 {
    var out: std.ArrayListUnmanaged([]u8) = .empty;
    errdefer freeStrings(allocator, &out);
    if (try acceptedBuiltLibraryAlloc(allocator, tree, dep, pkg_manifest, active_endpoint, target_os, is_adapted, overlay_ptr)) |rel| {
        defer allocator.free(rel);
        try appendJoined(allocator, &out, tree, rel);
    }
    const pkg = pkg_manifest orelse return out.toOwnedSlice(allocator);
    if (pkg.bin.count() == 0) return out.toOwnedSlice(allocator);
    var dir = store.Dir.openPath(allocator, tree) catch |err| return hashMapErr(err);
    defer dir.close();
    for (pkg.bin.values()) |rel| {
        if (!manifest.isSafeRelPath(rel)) return FetchError.InvalidBinEntry;
        const found = fsopen.statOptional(allocator, dir.fd, rel, .{ .source = .project, .max_bytes = 0 }, .file) catch |err| return hashMapFsErr(err);
        if (found == null) continue;
        var file = fsopen.openFile(allocator, dir.fd, rel, .{
            .source = .project,
            .max_bytes = std.math.maxInt(usize),
        }) catch |err| return hashMapFsErr(err);
        defer file.close();
        const src: binary_inspect.Source = .{ .fd = .{ .fd = file.fd, .size = file.size } };
        const kind = binary_inspect.nativeBinaryKind(src) catch |err| return refuseProgram(err, rel, dep.name);
        if (kind == null) continue;
        _ = binary_inspect.inspectBinarySource(allocator, src, .{
            .expected_os = target_os,
            .expected_arch = target_arch,
            .role = .executable,
            .require_code_signature_on_macos_arm64 = false,
            .local_libraries = true,
        }) catch |err| return refuseProgram(err, rel, dep.name);
        try appendJoined(allocator, &out, tree, rel);
    }
    return out.toOwnedSlice(allocator);
}

fn refuseProgram(err: binary_inspect.Error, rel: []const u8, package: []const u8) FetchError {
    if (err == error.OutOfMemory) return FetchError.OutOfMemory;
    if (err == error.IoFailed) {
        std.debug.print("qpk: cannot read the program '{s}' of '{s}'\n", .{ rel, package });
        return FetchError.IoFailed;
    }
    std.debug.print("qpk: the program '{s}' of '{s}' is not an executable for this target ({s})\n", .{ rel, package, @errorName(err) });
    return FetchError.SecurityScanFailed;
}

fn appendJoined(a: Allocator, list: *std.ArrayListUnmanaged([]u8), root: []const u8, rel: []const u8) Allocator.Error!void {
    const path = try std.fmt.allocPrint(a, "{s}/{s}", .{ root, rel });
    errdefer a.free(path);
    try list.append(a, path);
}

fn freeStrings(a: Allocator, list: *std.ArrayListUnmanaged([]u8)) void {
    for (list.items) |s| a.free(s);
    list.deinit(a);
}

/// The declared entrypoint library in `tree`, after `verifyBuiltSharedLibrary` checked it.
/// Null when the package declares none, or when a library that only an adapter guessed is missing.
fn acceptedBuiltLibraryAlloc(
    allocator: Allocator,
    tree: []const u8,
    dep: *const manifest.DepSpec,
    pkg_manifest: ?*const manifest.Manifest,
    active_endpoint: []const u8,
    target_os: []const u8,
    is_adapted: bool,
    overlay_ptr: ?*const adapter.AdapterOverlay,
) FetchError!?[]u8 {
    var sel = (try selectExpectedBuiltLibraryAlloc(allocator, dep, pkg_manifest, active_endpoint, target_os)) orelse return null;
    defer sel.deinit(allocator);
    const fmt = sel.format orelse {
        std.debug.print(
            "qpk: target OS '{s}' has no supported shared-library format verifier; refusing built library '{s}' for '{s}'\n",
            .{ target_os, sel.rel_path, dep.name },
        );
        return FetchError.SecurityScanFailed;
    };
    const must_exist = isExplicitBuiltEntrypoint(sel.source, is_adapted, overlay_ptr);
    if (!try verifyBuiltSharedLibrary(allocator, tree, sel.rel_path, dep.name, must_exist, fmt)) return null;
    return try allocator.dupe(u8, sel.rel_path);
}

/// Adds to `out_trusted` the real paths of the native files that the install accepted in the
/// packages of `section` which are not wired (`runtimeLibrariesEntries` owns backends and kernels):
/// the library and the programs of an approved build, or the declared binaries of a ready-built archive. A package
/// counts only while its files match the lock and the receipt. `root` is the real path of the store;
/// `openPackage` follows no link below it.
pub fn trustAcceptedNativeFiles(
    a: Allocator,
    _: std.Io,
    root: []const u8,
    section: *const manifest.LockSection,
    project: ?*const manifest.Manifest,
    out_trusted: *std.StringHashMapUnmanaged(void),
) !void {
    var opened_st = try store.Store.openRoot(a, root);
    defer opened_st.deinit(a);
    const st = switch (opened_st) {
        .ok => |*s| s,
        .missing => return,
        .wrong_type => return error.PathEscape,
        .unreadable => return error.IoFailed,
    };
    var rec = try receipt_mod.Receipt.readOptionalFromStoreFd(a, st.fd);
    defer rec.deinit();

    for (section.entries.items) |*e| {
        if (e.kind == .backend or e.kind == .kernel) continue;
        const re = rec.find(e.kind, e.name) orelse continue;
        var opened_pkg = try st.openPackage(e.kind, e.name);
        defer opened_pkg.deinit(a);
        const pkg = switch (opened_pkg) {
            .ok => |*d| d,
            .missing => continue,
            .wrong_type => return error.PathEscape,
            .unreadable => return error.IoFailed,
        };
        _ = try lock_reader.requirePin(e, process_scope.invocation());
        var digest = try verifyLockedDigest(a, pkg, e, section.key, &rec);
        defer digest.deinit(a);
        switch (digest) {
            .match => {},
            .mismatch, .not_built => continue,
            .wrong_type => return error.PathEscape,
            .unreadable => return error.IoFailed,
        }

        var pm = (try dep_manifest.installedManifest(a, pkg, e)) orelse continue;
        defer pm.deinit();
        const fs_path = try store.packagePath(a, root, e.kind, e.name);
        defer a.free(fs_path);

        switch (re.build_mode) {
            .built => {
                const bare: manifest.DepSpec = .{ .name = e.name, .kind = e.kind };
                const dep = if (project) |p| p.findDepConst(e.name) orelse &bare else &bare;
                const made = try acceptedNativeFilesAlloc(a, fs_path, dep, &pm, section.backend, section.os, section.arch, e.adapter != null, null);
                defer manifest.freePathList(a, made);
                for (made) |path| try insertTrustedPath(a, out_trusted, path);
            },
            .prebuilt => {
                const library_for: ?[]const u8 = if (pm.resolveEntrypoint(section.backend) != null) section.backend else null;
                const declared = try release_fetch.collectDeclaredPrebuiltBinariesAlloc(a, &pm, section.os, library_for);
                defer {
                    for (declared) |*d| d.deinit(a);
                    a.free(declared);
                }
                for (declared) |d| {
                    // The install also checked the lowest system version; the digest above pins those bytes.
                    _ = try binary_inspect.inspectBinaryFile(a, pkg.fd, d.rel_path, .{
                        .expected_os = section.os,
                        .expected_arch = section.arch,
                        .role = d.role,
                    });
                    const path = try std.fmt.allocPrint(a, "{s}/{s}", .{ fs_path, d.rel_path });
                    defer a.free(path);
                    try insertTrustedPath(a, out_trusted, path);
                }
            },
        }
    }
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
    } else blk_u: {
        const raw = dep.url orelse return FetchError.MissingSourceField;
        break :blk_u try allocator.dupe(u8, std.mem.trimEnd(u8, raw, "/"));
    };
    errdefer allocator.free(git_url);
    if (!manifest.isSafeGitUrl(git_url)) return FetchError.MissingSourceField;
    return git_url;
}

/// Computes the v3 `resolved` location string (source location only: no subdir, no commit).
pub fn depNormalizedLocationAlloc(allocator: Allocator, dep: *const manifest.DepSpec) FetchError![]u8 {
    return switch (dep.source) {
        .github, .git => blk: {
            const git_url = try depCloneUrlAlloc(allocator, dep);
            defer allocator.free(git_url);
            break :blk try std.fmt.allocPrint(allocator, "git+{s}", .{git_url});
        },
        .hf => blk: {
            const repo = dep.repo orelse return FetchError.MissingSourceField;
            if (!manifest.isSafeRelPath(repo)) return FetchError.MissingSourceField;
            break :blk try std.fmt.allocPrint(allocator, "hf://{s}", .{repo});
        },
        .url => blk: {
            const url = dep.url orelse return FetchError.MissingSourceField;
            if (!manifest.isSafeGitUrl(url)) return FetchError.MissingSourceField;
            break :blk try allocator.dupe(u8, url);
        },
        .path => blk: {
            const p = dep.path orelse return FetchError.MissingSourceField;
            if (p.len == 0 or p[0] == '-') return FetchError.MissingSourceField;
            break :blk try std.fmt.allocPrint(allocator, "path:{s}", .{p});
        },
    };
}

/// Builds the tag scope names slice `[dep_name, subdir_basename?]` into `buf`.
pub fn depScopeNames(dep_name: []const u8, subdir: ?[]const u8, buf: *[2][]const u8) []const []const u8 {
    buf[0] = dep_name;
    var len: usize = 1;
    if (subdir) |sd| {
        const sub_base = if (std.mem.lastIndexOfScalar(u8, sd, '/')) |idx| sd[idx + 1 ..] else sd;
        if (sub_base.len > 0 and !std.mem.eql(u8, sub_base, dep_name)) {
            buf[len] = sub_base;
            len += 1;
        }
    }
    return buf[0..len];
}

pub const MatchedRecord = struct {
    slot_name: []const u8,
    entry: *const manifest.LockEntry,
    edge: *const manifest.LockEdge,
};

/// Finds a snapshot v3 record matching `(base_id, from, selector)`:
/// - Snapshot slot must have equal `base_identity_sha256` (and kind/source).
/// - Record must come from the same requester `from`.
/// - `rev:` or `head` requires equal `want`.
/// - Range requires a range record whose `tag` satisfies the current range (git/github),
///   so an edited range keeps its pin while satisfied.
/// Legacy v1/v2 snapshots never produce matching records.
pub fn findMatchingRecord(
    allocator: Allocator,
    snapshot: *const manifest.Lockfile,
    dep: *const manifest.DepSpec,
    base_id: []const u8,
    from: []const u8,
) ?MatchedRecord {
    if (snapshot.legacy_version) |lv| {
        if (lv != 3) return null;
    }
    var scope_buf: [2][]const u8 = undefined;
    const scope_names = depScopeNames(dep.name, dep.subdir, &scope_buf);

    for (snapshot.entries.items) |*entry| {
        const entry_base = entry.base_identity_sha256 orelse continue;
        if (!std.mem.eql(u8, entry_base, base_id)) continue;
        if (entry.kind != dep.kind or entry.source != dep.source) continue;
        for (entry.edges.items) |*rec| {
            if (!std.mem.eql(u8, rec.from, from)) continue;
            if (dep.version) |ver_range| {
                if (!rec.isRange()) continue;
                if (dep.source == .github or dep.source == .git) {
                    const tag = rec.tag orelse continue;
                    const parsed = entry.edgeTagVersion(tag, scope_names, dep.subdir == null) orelse continue;
                    var parsed_range = semver.Range.parse(allocator, ver_range) catch continue;
                    defer parsed_range.deinit(allocator);
                    if (!parsed_range.matches(parsed.version)) continue;
                }
                return .{ .slot_name = entry.name, .entry = entry, .edge = rec };
            } else if (dep.rev) |want_rev| {
                const rec_rev = rec.revRef() orelse continue;
                if (!std.mem.eql(u8, rec_rev, want_rev)) continue;
                return .{ .slot_name = entry.name, .entry = entry, .edge = rec };
            } else {
                if (!rec.isHead()) continue;
                return .{ .slot_name = entry.name, .entry = entry, .edge = rec };
            }
        }
    }
    return null;
}

/// The base identity under which `snapshot` holds the commit of the edge from `from` to `dep`: that of
/// the lock entry which differs from `dep` only in its patches or in a login in its address, otherwise
/// `base_id`. Neither chooses the commit, so everything that looks for a locked commit asks here first.
/// The lock does not have the file that a patch replaces, or the whole old request, so the identity cannot
/// be computed again. Instead, the entry must have the same name and source location.
fn commitIdentity(
    a: Allocator,
    snapshot: *const manifest.Lockfile,
    dep: *const manifest.DepSpec,
    base_id: []const u8,
    from: []const u8,
) FetchError![]const u8 {
    var location: ?[]u8 = null;
    defer if (location) |l| a.free(l);
    var found: ?[]const u8 = null;
    for (snapshot.entries.items) |*e| {
        const id = e.base_identity_sha256 orelse continue;
        if (e.kind != dep.kind or e.source != dep.source or !e.hasRequester(from)) continue;
        if (std.mem.eql(u8, id, base_id)) return base_id;
        if (!std.mem.eql(u8, manifest.packageBaseName(e.name), dep.name) or !optStrEql(e.subdir, dep.subdir)) continue;
        const after_login = try e.addressAfterLoginAlloc(a);
        defer if (after_login) |text| a.free(text);
        if (after_login == null and dep.patches.items.len == 0 and e.patches.items.len == 0) continue;
        if (location == null) location = try depNormalizedLocationAlloc(a, dep);
        if (std.mem.eql(u8, after_login orelse e.resolved, location.?)) found = id;
    }
    return found orelse base_id;
}

test "error-path: commitIdentity" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn body(a: Allocator) !void {
            var edges = [_]manifest.LockEdge{.{ .from = @constCast("root:app"), .want = @constCast("head") }};
            var patches = [_]manifest.LockedPatch{.{ .path = @constCast("fix.patch"), .sha256 = @constCast("") }};
            var entries = [_]manifest.LockEntry{.{
                .name = @constCast("demo"),
                .kind = .lib,
                .source = .github,
                .resolved = @constCast("git+https://github.com/acme/demo.git"),
                .base_identity_sha256 = @constCast("old"),
                .patches = .fromOwnedSlice(&patches),
                .sha256 = @constCast(""),
                .edges = .fromOwnedSlice(&edges),
            }};
            const lock: manifest.Lockfile = .{ .allocator = a, .entries = .fromOwnedSlice(&entries) };
            var dep: manifest.DepSpec = .{ .name = @constCast("demo"), .kind = .lib, .source = .github, .repo = @constCast("acme/demo") };

            try std.testing.expectEqualStrings("old", try commitIdentity(a, &lock, &dep, "new", "root:app"));
            try std.testing.expectEqualStrings("new", try commitIdentity(a, &lock, &dep, "new", "parent"));
            dep.repo = @constCast("other/demo");
            try std.testing.expectEqualStrings("new", try commitIdentity(a, &lock, &dep, "new", "root:app"));
            dep.repo = @constCast("acme/demo");
            dep.subdir = @constCast("packages/demo");
            try std.testing.expectEqualStrings("new", try commitIdentity(a, &lock, &dep, "new", "root:app"));
            dep.subdir = null;
            // Without patches on either side, something else changed.
            entries[0].patches = .empty;
            try std.testing.expectEqualStrings("new", try commitIdentity(a, &lock, &dep, "new", "root:app"));
            // Only a login was in the address.
            entries[0].resolved = @constCast("git+https://key@github.com/acme/demo.git");
            try std.testing.expectEqualStrings("old", try commitIdentity(a, &lock, &dep, "new", "root:app"));
            dep.repo = @constCast("other/demo");
            try std.testing.expectEqualStrings("new", try commitIdentity(a, &lock, &dep, "new", "root:app"));
        }
    }.body, .{});
    try std.testing.expect(runs >= 2);
}

/// Where the bytes of a bound edge may come from (#1550). `bindEdge` decides; the fetch only reads it.
pub const ByteSource = enum {
    /// The user, a manifest or the lock names the full commit.
    named_commit,
    /// A known publisher: only a release with a valid signature.
    signed_release,
    /// No publisher key applies to this source.
    unsigned_allowed,
};

/// What this run knows about the files of a package. The default is for files that were there before.
pub const SlotFacts = struct {
    /// They came from a release whose signature this run verified, with a key that qpk knows or that a parent names.
    verified_release: bool = false,
    /// `release_fetch.AuthorizedArchive.trusted`, or the user wrote the commit. The keys that the package
    /// names for its dependencies then count like the user's word.
    trusted: bool = false,
    /// Who signed the release, if somebody asked for a certain key.
    signer: ?trust.Fingerprint = null,
    /// The package is not made to be used on its own.
    internal: bool = false,
    /// It has a build here only because qpk can link its commands.
    builds_only_commands: bool = false,
};

/// What a dependency asks of files that it did not fetch itself.
const SlotNeed = struct {
    signed_release: bool,
    /// False for `source_only`, which may use an internal package.
    standalone: bool,
    /// The keys that the parents of the package name. The release must satisfy every one of them.
    lines: []const trust.KeyLine = &.{},

    fn of(dep: *const manifest.DepSpec, source: ByteSource, lines: []const trust.KeyLine) SlotNeed {
        return .{ .signed_release = source == .signed_release or lines.len > 0, .standalone = !dep.source_only, .lines = lines };
    }
};

/// The one rule for reuse (#1550): files serve a dependency only if it could have fetched them itself.
/// Otherwise the result would depend on the order of the dependencies.
/// `not_signed` means that a fetch of the signed release, which checks all lines, can still serve it.
fn mayServe(facts: SlotFacts, need: SlotNeed) enum { yes, not_signed, other_key, not_standalone } {
    if (need.signed_release and !facts.verified_release) return .not_signed;
    for (need.lines) |*line| {
        const signer = facts.signer orelse return .not_signed;
        if (!line.allows(&signer)) return .other_key;
        if (line.trusted and !facts.trusted) return .not_signed;
    }
    if (need.standalone and facts.internal) return .not_standalone;
    return .yes;
}

fn refuseInternal(name: []const u8) FetchError {
    std.debug.print(
        "qpk: '{s}' is an internal package and cannot be installed on its own; its README says how it is used\n",
        .{name},
    );
    return FetchError.NotStandalonePackage;
}

/// The `owner/repo` on GitHub that a git dependency names, for `github:` and git URLs alike.
fn publisherSlug(dep: *const manifest.DepSpec) ?[]const u8 {
    return slugOf(dep.source, dep.repo, dep.url);
}

/// The one owner of that name: the choice of a tag and the check of the publisher must mean the same
/// repository. `url` may be written as in the manifest, or as it is cloned.
fn slugOf(source: manifest.SourceKind, repo: ?[]const u8, url: ?[]const u8) ?[]const u8 {
    return switch (source) {
        .github => if (repo) |r| manifest.extractGithubSlug(r) orelse r else null,
        .git => if (url) |u| manifest.extractGithubSlug(std.mem.trimEnd(u8, u, "/")) else null,
        else => null,
    };
}

fn refuseUnsignedSource(dep: *const manifest.DepSpec, slug: []const u8, ref: []const u8, commit: []const u8, reason: []const u8) FetchError {
    std.debug.print(
        "qpk: refusing '{s}' from '{s}': '{s}' {s}\n  Pin the commit it points to now:  rev: {s}\n",
        .{ dep.name, slug, ref, reason, commit },
    );
    if (dep.source == .github and dep.files.items.len == 0) {
        const folder = dep.subdir orelse "";
        std.debug.print("  On the command line:  {f} {s}{s}{s}@{s}\n", .{
            process_scope.here(&.{.{ .id = .install }}).bare(), slug, if (folder.len > 0) "//" else "", folder, commit,
        });
    }
    return FetchError.UnsignedPublisherSource;
}

/// Whether the user's own manifest (`BindTiers.pins`) names this full commit of the repository `slug`.
fn pinnedByUser(pins: []const manifest.DepSpec, slug: []const u8, commit: []const u8) bool {
    for (pins) |*pin| {
        const rev = pin.rev orelse continue;
        if (pin.version != null or !std.ascii.eqlIgnoreCase(rev, commit)) continue;
        const pin_slug = publisherSlug(pin) orelse continue;
        if (std.ascii.eqlIgnoreCase(pin_slug, slug)) return true;
    }
    return false;
}

/// Decides the source of an edge that qpk itself resolved to `commit` through `ref`.
fn resolvedByteSource(
    dep: *const manifest.DepSpec,
    tiers: BindTiers,
    ref: []const u8,
    tag: ?[]const u8,
    commit: []const u8,
) FetchError!ByteSource {
    const slug = publisherSlug(dep) orelse return .unsigned_allowed;
    if (!(tiers.publishers.contains(slug) catch |err| return mapReleaseFetchErr(err))) return .unsigned_allowed;
    if (tag == null) return refuseUnsignedSource(dep, slug, ref, commit, "is not a signed release. qpk takes a package of this publisher from a signed release, which a version selects, or from a commit that you name");
    if (pinnedByUser(tiers.pins, slug, commit)) return .named_commit;
    if (!releaseCanHold(dep)) return refuseUnsignedSource(dep, slug, ref, commit, "cannot be used with `files:`, because a signed release does not hold single files");
    return .signed_release;
}

pub const BoundEdge = struct {
    source: ByteSource,
    /// Bound lowercase commit SHA (git, github, hf) or null (url, path).
    commit: ?[]u8 = null,
    /// Resolved git tag name (range edges, and `rev: <tag>` of a known publisher).
    tag: ?[]u8 = null,
    /// Ref or commit passed to git/hf fetch.
    fetch_ref: ?[]u8 = null,
    /// True when this binding came from a matching snapshot record (excluded from tier (c)).
    from_record: bool = false,

    /// The tag for the lock's edge record. Only a range edge has one: a `rev:` edge already names its tag.
    fn edgeTag(self: *const BoundEdge, dep: *const manifest.DepSpec) ?[]const u8 {
        return if (dep.version != null) self.tag else null;
    }

    pub fn deinit(self: *BoundEdge, a: Allocator) void {
        if (self.commit) |c| a.free(c);
        if (self.tag) |t| a.free(t);
        if (self.fetch_ref) |r| a.free(r);
    }
};

pub const BindTiers = struct {
    publishers: *const release_fetch.KnownPublishers,
    /// Dependencies of the user's own manifest: a full commit there names that commit of its
    /// repository for every other edge as well.
    pins: []const manifest.DepSpec = &.{},
    tier_a: []const []const u8 = &.{},
    tier_b: []const []const u8 = &.{},
    tier_c: []const []const u8 = &.{},
    peers: []const semver.Range = &.{},
    update_skip: bool = false,
    github_api_url: ?[]const u8 = null,
    release_listings: ?*release_fetch.ReleaseListingCache = null,
};

/// Replay-mode entry point to single-owner `bindEdge` (0 network).
/// Used by `resolution.preflight` and `validatePublishLock`.
pub fn bindEdgeReplay(
    allocator: Allocator,
    snapshot: *const manifest.Lockfile,
    dep: *const manifest.DepSpec,
    base_id: []const u8,
    from: []const u8,
) FetchError!BoundEdge {
    // Replay mode never touches io or network caches.
    var dummy_git: GitListingCache = .{};
    var dummy_hf: HfRevisionCache = .{};
    return bindEdge(
        allocator,
        undefined,
        snapshot,
        dep,
        base_id,
        from,
        false,
        .{ .publishers = &release_fetch.KnownPublishers.unread },
        &dummy_git,
        &dummy_hf,
        "https://huggingface.co",
        .{},
    );
}

/// A package whose versions are git tags.
const TagSource = struct {
    source: manifest.SourceKind,
    name: []const u8,
    subdir: ?[]const u8,
    /// `owner/name`, for `.github`.
    repo: ?[]const u8,
    git_url: []const u8,
};

/// The tags that a version range of one package may choose from.
const CandidateTags = struct {
    /// Lines of `git ls-remote`. Belongs to the listing cache, or is `owned_listing`.
    listing: []const u8,
    owned_listing: ?[]u8 = null,
    /// Tag prefixes that the releases name for the package (e.g. `qpk` for `quickpack`).
    extra_prefixes: [][]u8 = &.{},
    scopes: std.ArrayListUnmanaged([]const u8) = .empty,
    allow_unscoped: bool,

    fn deinit(self: *CandidateTags, a: Allocator) void {
        if (self.owned_listing) |l| a.free(l);
        for (self.extra_prefixes) |p| a.free(p);
        if (self.extra_prefixes.len > 0) a.free(self.extra_prefixes);
        self.scopes.deinit(a);
    }

    /// The highest tag that satisfies every range, only among `commits` if given.
    fn select(
        self: *const CandidateTags,
        a: Allocator,
        ranges: []const []const u8,
        commits: ?[]const []const u8,
        peers: []const semver.Range,
    ) FetchError!?semver.TagMatch {
        return semver.selectTagForCommitsScoped(a, self.listing, ranges, self.scopes.items, commits, peers, self.allow_unscoped) catch |err| switch (err) {
            error.OutOfMemory => FetchError.OutOfMemory,
            else => FetchError.InvalidVersion,
        };
    }

    /// The highest version of all, if it is newer than `version`.
    fn newerThanAlloc(self: *const CandidateTags, a: Allocator, version: []const u8) FetchError!?[]u8 {
        const range = try std.fmt.allocPrint(a, ">{s}", .{version});
        defer a.free(range);
        var match = (try self.select(a, &.{range}, null, &.{})) orelse return null;
        defer match.deinit(a);
        return try a.dupe(u8, match.version);
    }
};

/// The one owner of which tags a package has and which prefixes name them. `bindEdge` and the restart after a
/// conflict must choose from the same tags; otherwise the restart proposes a tag that `bindEdge` never takes (#2023).
///
/// Release-first (#1549): if a GitHub repository has public releases of the package, only their tags count
/// (no drafts, no prereleases), with the `package.tag_prefix` that the releases name. This holds for
/// `github:`, and for a git URL of a known publisher (#1550).
fn candidateTagsAlloc(
    a: Allocator,
    io: std.Io,
    src: TagSource,
    publishers: *const release_fetch.KnownPublishers,
    git_listings: *GitListingCache,
    release_listings: ?*release_fetch.ReleaseListingCache,
    github_api_url: ?[]const u8,
    tool_env: tools.EnvLookup,
) FetchError!CandidateTags {
    var out: CandidateTags = .{
        .listing = try git_listings.getOrFetch(a, io, src.git_url, tool_env),
        .allow_unscoped = src.subdir == null,
    };
    errdefer out.deinit(a);
    var scope_buf: [2][]const u8 = undefined;
    const scope_names = depScopeNames(src.name, src.subdir, &scope_buf);
    try out.scopes.appendSlice(a, scope_names);
    const slug = slugOf(src.source, src.repo, src.git_url) orelse return out;
    if (src.source == .git and !(publishers.contains(slug) catch |err| return mapReleaseFetchErr(err))) return out;

    var owned_rels: ?[]release_fetch.PublicRelease = null;
    defer if (owned_rels) |rels| release_fetch.freePublicReleases(a, rels);
    const rels_opt: ?[]const release_fetch.PublicRelease = if (release_listings) |rc|
        (rc.getOrFetch(a, io, slug, github_api_url, tool_env) catch |err| return mapReleaseFetchErr(err))
    else blk: {
        owned_rels = release_fetch.fetchPublicReleasesAlloc(a, io, slug, github_api_url, tool_env) catch |err| return mapReleaseFetchErr(err);
        break :blk owned_rels;
    };
    const rels = rels_opt orelse return out;
    out.extra_prefixes = try release_fetch.collectReleaseTagPrefixesForPackageAlloc(a, rels, scope_names);
    for (out.extra_prefixes) |p| try out.scopes.append(a, p);
    out.owned_listing = try release_fetch.filterListingByPublicReleasesAlloc(a, out.listing, rels, out.scopes.items, out.allow_unscoped);
    if (out.owned_listing) |l| out.listing = l;
    return out;
}

/// The version of the newest public release of `dep`, as a range over its tags chooses it. Null if the publisher
/// need not sign, or has no such release: a tag alone is not enough.
pub fn newestReleaseAlloc(
    a: Allocator,
    io: std.Io,
    dep: *const manifest.DepSpec,
    publishers: *const release_fetch.KnownPublishers,
    git_listings: *GitListingCache,
    release_listings: *release_fetch.ReleaseListingCache,
    github_api_url: ?[]const u8,
    tool_env: tools.EnvLookup,
) FetchError!?[]u8 {
    const slug = publisherSlug(dep) orelse return null;
    if (!(publishers.contains(slug) catch |err| return mapReleaseFetchErr(err))) return null;
    const git_url = try depCloneUrlAlloc(a, dep);
    defer a.free(git_url);
    var candidates = try candidateTagsAlloc(a, io, .{
        .source = dep.source,
        .name = dep.name,
        .subdir = dep.subdir,
        .repo = dep.repo,
        .git_url = git_url,
    }, publishers, git_listings, release_listings, github_api_url, tool_env);
    defer candidates.deinit(a);
    if (candidates.owned_listing == null) return null;
    var match = (try candidates.select(a, &.{">=0.0.0"}, null, &.{})) orelse return null;
    defer match.deinit(a);
    return try a.dupe(u8, match.version);
}

/// True when `range` asks for a quickpack release before 0.7.0. Nothing in those releases says that they
/// are quickpack, so `candidateTagsAlloc` does not find them (#2023).
fn fitsOldQuickpack(a: Allocator, dep: *const manifest.DepSpec, listing: []const u8, range: []const u8) FetchError!bool {
    if (!short_names.isFirstPartyFolder(dep, "packages/quickpack")) return false;
    var names: [1][]const u8 = undefined;
    var all: CandidateTags = .{ .listing = listing, .scopes = .initBuffer(&names), .allow_unscoped = false };
    all.scopes.appendAssumeCapacity("qpk");
    var match = (try all.select(a, &.{range}, null, &.{})) orelse return false;
    defer match.deinit(a);
    const version = semver.Version.parse(match.version) catch return FetchError.InvalidVersion;
    return version.major == 0 and version.minor < 7;
}

/// Single owner for binding an edge to exactly one commit before `slot()` runs:
/// - Rule 1: Self-pinned edges (path, url+sha256, full-SHA git/github/hf `rev:`) bind in any mode with 0 network.
/// - Rule 2: Replay mode (`allow_resolution == false`): matching snapshot record gives commit; else `UnboundEdge`.
/// - Rule 3: Resolution mode, pinned edge (`rev:`/`tag:`/`head`) or `hf`: matching record (unless update_skip) else listing / HF revision call (short-SHA refused with `ShortCommitSha`).
/// - Rule 4: Resolution mode, git/github range edge: `selectTagForCommits` over tiers (a), (r), (b), (c), then peers/highest fallback.
pub fn bindEdge(
    allocator: Allocator,
    io: std.Io,
    snapshot: *const manifest.Lockfile,
    dep: *const manifest.DepSpec,
    base_id: []const u8,
    from: []const u8,
    allow_resolution: bool,
    tiers: BindTiers,
    git_listings: *GitListingCache,
    hf_revisions: *HfRevisionCache,
    hf_api_base: []const u8,
    tool_env: tools.EnvLookup,
) FetchError!BoundEdge {
    // Rule 1: Self-pinned edges bind in any mode with 0 network.
    switch (dep.source) {
        .path => {
            return .{ .source = .unsigned_allowed };
        },
        .url => {
            try requireContentPin(dep);
            return .{ .source = .unsigned_allowed };
        },
        .github, .git, .hf => {
            if (dep.version == null) {
                if (dep.rev) |rev| {
                    if (manifest.isFullCommitSha(rev)) {
                        const commit_l = try lowerHexAlloc(allocator, rev);
                        errdefer allocator.free(commit_l);
                        const fetch_r = try allocator.dupe(u8, commit_l);
                        return .{
                            .source = .named_commit,
                            .commit = commit_l,
                            .fetch_ref = fetch_r,
                            .from_record = false,
                        };
                    }
                }
            }
        },
    }

    // Rule 2: Replay mode (`install`, `--frozen`, `--offline`, `preflight`, `publish`).
    if (!allow_resolution) {
        const mrec = findMatchingRecord(allocator, snapshot, dep, base_id, from) orelse {
            std.debug.print("qpk: unbound edge '{s}' from '{s}' (UnboundEdge); run {f} first\n", .{
                dep.name,
                manifest.displayFrom(from),
                process_scope.here(&.{.{ .id = .lock }}),
            });
            return FetchError.UnboundEdge;
        };
        _ = try lock_reader.requirePin(mrec.entry, process_scope.invocation());
        const commit_l = try lowerHexAlloc(allocator, mrec.entry.commit.?);
        errdefer allocator.free(commit_l);
        const fetch_r = try allocator.dupe(u8, commit_l);
        errdefer allocator.free(fetch_r);
        const tag_d = if (mrec.edge.tag) |t| try allocator.dupe(u8, t) else null;
        return .{
            .source = .named_commit,
            .commit = commit_l,
            .tag = tag_d,
            .fetch_ref = fetch_r,
            .from_record = true,
        };
    }

    // Rule 3: Resolution mode, pinned git/github edge (`rev:` / `tag:` / `head`) OR any non-full-SHA `hf` edge.
    if (dep.source == .hf or dep.version == null) {
        if (!tiers.update_skip) {
            if (findMatchingRecord(allocator, snapshot, dep, base_id, from)) |mrec| {
                if (manifest.validateLockedPin(mrec.entry)) |_| {
                    if (mrec.entry.commit) |c| {
                        const commit_l = try lowerHexAlloc(allocator, c);
                        errdefer allocator.free(commit_l);
                        const fetch_r = try allocator.dupe(u8, commit_l);
                        errdefer allocator.free(fetch_r);
                        const tag_d = if (mrec.edge.tag) |t| try allocator.dupe(u8, t) else null;
                        return .{
                            .source = .named_commit,
                            .commit = commit_l,
                            .tag = tag_d,
                            .fetch_ref = fetch_r,
                            .from_record = true,
                        };
                    }
                } else |_| {}
            }
        }
        if (dep.source == .hf) {
            const repo = dep.repo orelse return FetchError.MissingSourceField;
            const want_ref = dep.rev orelse "main";
            if (!manifest.isSafeRelPath(repo) or want_ref.len == 0 or want_ref[0] == '-' or std.mem.indexOfAny(u8, want_ref, "?# \t\r\n") != null) {
                return FetchError.MissingSourceField;
            }
            const sha = try hf_revisions.getOrFetch(allocator, io, hf_api_base, repo, want_ref, tool_env);
            const commit_l = try allocator.dupe(u8, sha);
            errdefer allocator.free(commit_l);
            const fetch_r = try allocator.dupe(u8, sha);
            return .{
                .source = .unsigned_allowed,
                .commit = commit_l,
                .fetch_ref = fetch_r,
                .from_record = false,
            };
        }
        // `.github` or `.git` pinned (`rev:` / `tag:` / `head`).
        // Without a ref, Quicksilver's own repository means the commit built into this qpk.
        if (dep.rev == null and manifest.isFullCommitSha(manifest.defaultHostRev())) {
            if (publisherSlug(dep)) |slug| if (manifest.isQuicksilverRepo(slug)) {
                const commit_l = try lowerHexAlloc(allocator, manifest.defaultHostRev());
                errdefer allocator.free(commit_l);
                return .{ .source = .named_commit, .commit = commit_l, .fetch_ref = try allocator.dupe(u8, commit_l) };
            };
        }
        const git_url = try depCloneUrlAlloc(allocator, dep);
        defer allocator.free(git_url);
        const want_ref = dep.rev orelse "HEAD";
        if (want_ref.len == 0 or want_ref[0] == '-') return FetchError.MissingSourceField;
        const ls_out = try git_listings.getOrFetch(allocator, io, git_url, tool_env);
        var resolved_ref = try resolveGitRefFromListing(allocator, ls_out, want_ref, dep.name, git_url);
        errdefer resolved_ref.deinit(allocator);
        const commit_l = try allocator.dupe(u8, resolved_ref.expected.slice());
        errdefer allocator.free(commit_l);
        const tag_prefix = "refs/tags/";
        const tag = if (std.mem.startsWith(u8, resolved_ref.ref, tag_prefix)) resolved_ref.ref[tag_prefix.len..] else null;
        const source = try resolvedByteSource(dep, tiers, tag orelse want_ref, tag, commit_l);
        return .{
            .source = source,
            .commit = commit_l,
            // The signed release is looked up by its tag. Other sources keep the lock without one.
            .tag = if (source == .signed_release) try allocator.dupe(u8, tag.?) else null,
            .fetch_ref = resolved_ref.ref,
            .from_record = false,
        };
    }

    // Rule 4: Resolution mode, `.github` / `.git` range edge (`dep.version != null`).
    const ver_range = dep.version.?;

    const valid_mrec: ?MatchedRecord = if (!tiers.update_skip) blk_mr: {
        const mr = findMatchingRecord(allocator, snapshot, dep, base_id, from) orelse break :blk_mr null;
        _ = manifest.validateLockedPin(mr.entry) catch break :blk_mr null;
        if (mr.entry.commit == null or mr.edge.tag == null) break :blk_mr null;
        break :blk_mr mr;
    } else null;

    // Fast path: when tier (a) is empty and this edge has a matching record, tier (r)
    // wins with 0 network calls.
    if (tiers.tier_a.len == 0) {
        if (valid_mrec) |mr| {
            const commit_l = try lowerHexAlloc(allocator, mr.entry.commit.?);
            errdefer allocator.free(commit_l);
            const tag_d = try allocator.dupe(u8, mr.edge.tag.?);
            errdefer allocator.free(tag_d);
            const fetch_r = try allocator.dupe(u8, commit_l);
            return .{
                .source = .named_commit,
                .commit = commit_l,
                .tag = tag_d,
                .fetch_ref = fetch_r,
                .from_record = true,
            };
        }
    }

    const git_url = try depCloneUrlAlloc(allocator, dep);
    defer allocator.free(git_url);
    var candidates = try candidateTagsAlloc(allocator, io, .{
        .source = dep.source,
        .name = dep.name,
        .subdir = dep.subdir,
        .repo = dep.repo,
        .git_url = git_url,
    }, tiers.publishers, git_listings, tiers.release_listings, tiers.github_api_url, tool_env);
    defer candidates.deinit(allocator);

    // Tier (a): pinned commits of the group (snapshot rev/HEAD + restart-computed commits).
    if (tiers.tier_a.len > 0) {
        var match_a = try candidates.select(allocator, &.{ver_range}, tiers.tier_a, &.{});
        if (match_a) |*m_tag| {
            defer m_tag.deinit(allocator);
            const commit_l = try lowerHexAlloc(allocator, m_tag.commit_sha);
            errdefer allocator.free(commit_l);
            const tag_d = try allocator.dupe(u8, m_tag.tag);
            errdefer allocator.free(tag_d);
            const same_as_rec = if (valid_mrec) |mr| std.ascii.eqlIgnoreCase(mr.entry.commit.?, commit_l) else false;
            const source: ByteSource = if (same_as_rec) .named_commit else try resolvedByteSource(dep, tiers, tag_d, tag_d, commit_l);
            const fetch_r = try std.fmt.allocPrint(allocator, "refs/tags/{s}", .{m_tag.tag});
            return .{
                .source = source,
                .commit = commit_l,
                .tag = tag_d,
                .fetch_ref = fetch_r,
                .from_record = same_as_rec,
            };
        }
    }

    // Tier (r): the edge's own matching record.
    if (valid_mrec) |mr| {
        const commit_l = try lowerHexAlloc(allocator, mr.entry.commit.?);
        errdefer allocator.free(commit_l);
        const tag_d = try allocator.dupe(u8, mr.edge.tag.?);
        errdefer allocator.free(tag_d);
        const fetch_r = try allocator.dupe(u8, commit_l);
        return .{
            .source = .named_commit,
            .commit = commit_l,
            .tag = tag_d,
            .fetch_ref = fetch_r,
            .from_record = true,
        };
    }

    // Tier (b): commits of the group's snapshot slots (including v2 migration candidates).
    if (tiers.tier_b.len > 0) {
        var match_b = try candidates.select(allocator, &.{ver_range}, tiers.tier_b, &.{});
        if (match_b) |*m_tag| {
            defer m_tag.deinit(allocator);
            const commit_l = try lowerHexAlloc(allocator, m_tag.commit_sha);
            errdefer allocator.free(commit_l);
            const tag_d = try allocator.dupe(u8, m_tag.tag);
            errdefer allocator.free(tag_d);
            const source = try resolvedByteSource(dep, tiers, tag_d, tag_d, commit_l);
            const fetch_r = try std.fmt.allocPrint(allocator, "refs/tags/{s}", .{m_tag.tag});
            return .{
                .source = source,
                .commit = commit_l,
                .tag = tag_d,
                .fetch_ref = fetch_r,
                .from_record = false,
            };
        }
    }

    // Tier (c): bindings made in this run only, without a matching record.
    if (tiers.tier_c.len > 0) {
        var match_c = try candidates.select(allocator, &.{ver_range}, tiers.tier_c, &.{});
        if (match_c) |*m_tag| {
            defer m_tag.deinit(allocator);
            const commit_l = try lowerHexAlloc(allocator, m_tag.commit_sha);
            errdefer allocator.free(commit_l);
            const tag_d = try allocator.dupe(u8, m_tag.tag);
            errdefer allocator.free(tag_d);
            const source = try resolvedByteSource(dep, tiers, tag_d, tag_d, commit_l);
            const fetch_r = try std.fmt.allocPrint(allocator, "refs/tags/{s}", .{m_tag.tag});
            return .{
                .source = source,
                .commit = commit_l,
                .tag = tag_d,
                .fetch_ref = fetch_r,
                .from_record = false,
            };
        }
    }

    // Fallback: peers (pending range edges of the group without a matching record), then highest version.
    var match_fb = try candidates.select(allocator, &.{ver_range}, null, tiers.peers);
    if (match_fb) |*m_tag| {
        defer m_tag.deinit(allocator);
        if (short_names.releasedEntryFor(dep)) |entry| {
            if (try candidates.newerThanAlloc(allocator, m_tag.version)) |newer| {
                defer allocator.free(newer);
                std.debug.print("qpk: {f}\n", .{short_names.NewerRelease{ .entry = entry, .newer = newer, .range = ver_range }});
            }
        }
        const commit_l = try lowerHexAlloc(allocator, m_tag.commit_sha);
        errdefer allocator.free(commit_l);
        const tag_d = try allocator.dupe(u8, m_tag.tag);
        errdefer allocator.free(tag_d);
        const source = try resolvedByteSource(dep, tiers, tag_d, tag_d, commit_l);
        const fetch_r = try std.fmt.allocPrint(allocator, "refs/tags/{s}", .{m_tag.tag});
        return .{
            .source = source,
            .commit = commit_l,
            .tag = tag_d,
            .fetch_ref = fetch_r,
            .from_record = false,
        };
    }

    std.debug.print("qpk: no git tag in '{f}' satisfies SemVer range '{s}' for '{s}'\n", .{
        address_mod.WithoutLogins{ .text = git_url },
        ver_range,
        dep.name,
    });
    if (try fitsOldQuickpack(allocator, dep, try git_listings.getOrFetch(allocator, io, git_url, tool_env), ver_range)) {
        std.debug.print("qpk: quickpack releases before 0.7.0 cannot be used as a dependency; use version \"^0.7.0\"\n", .{});
    }
    if (short_names.releasedEntryFor(dep)) |entry| {
        std.debug.print(
            "qpk: {s} has no release yet that this qpk can install. To build it from source, see https://github.com/{s}/blob/main/{s}/README.md#build-from-source\n",
            .{ entry.short_name, dep.repo.?, entry.subdir },
        );
    }
    return FetchError.VersionResolutionFailed;
}

const Staged = struct {
    dir: []u8,
    /// The file list that the commit itself has for the package (`FileSelection.own_list`).
    own_files: ?[][]u8 = null,
};

pub const VerifiedCheckout = struct {
    dir: []u8,
    commit: []u8,
    own_files: ?[][]u8 = null,

    pub fn deinit(self: *VerifiedCheckout, allocator: Allocator) void {
        fsopen.deleteRelTreeBestEffort(allocator, self.dir);
        allocator.free(self.dir);
        allocator.free(self.commit);
        if (self.own_files) |files| manifest.freePathList(allocator, files);
    }
};

const FileSelection = struct {
    files: []const []u8,
    /// The list in the fetched commit replaces `files`, which was written for the commit that the
    /// user asked for first and may be old.
    own_list: ?short_names.OwnList = null,
};

const FetchShape = union(enum) {
    full,
    subdir: []const u8,
    files: FileSelection,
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

/// Fetches `ref` into the clone in `stage_dir` and returns the name that git has for it there. In a
/// partial clone these fetches bring no file content either.
fn fetchRef(
    a: Allocator,
    io: std.Io,
    stage_dir: []const u8,
    ceil: []const u8,
    address: []const u8,
    ref: []const u8,
    tool_env: tools.EnvLookup,
) FetchError![]const u8 {
    if (std.mem.eql(u8, ref, "HEAD")) return ref;
    if (tools.runVoid(a, io, .git_untrusted_fetch, .{ .git_dir = stage_dir, .git_args = &.{ "fetch", "--depth", "1", "origin", "--", ref }, .git_address = address, .ceiling_dir = ceil, .env_lookup = tool_env })) {
        return "FETCH_HEAD";
    } else |err| if (err != error.Exited) return err;
    // Some servers hand out a commit id only as a part of the history.
    if (tools.runVoid(a, io, .git_untrusted_fetch, .{ .git_dir = stage_dir, .git_args = &.{ "fetch", "--unshallow", "origin", "--", ref }, .git_address = address, .ceiling_dir = ceil, .env_lookup = tool_env })) {
        return "FETCH_HEAD";
    } else |err| if (err != error.Exited) return err;
    try tools.runVoid(a, io, .git_untrusted_fetch, .{ .git_dir = stage_dir, .git_args = &.{ "fetch", "--unshallow", "origin" }, .git_address = address, .ceiling_dir = ceil, .env_lookup = tool_env });
    return ref;
}

const IdSet = std.StringArrayHashMapUnmanaged(void);

/// Whether the checkout of `paths` reads the file `name` of the commit: a file of the selection, or a
/// `.gitattributes` that holds for one.
fn checkoutReads(name: []const u8, paths: []const []const u8) bool {
    const slash = std.mem.lastIndexOfScalar(u8, name, '/');
    const base = if (slash) |i| name[i + 1 ..] else name;
    const is_attributes = std.mem.eql(u8, base, ".gitattributes");
    for (paths) |path| {
        if (isSameOrInside(name, path)) return true;
        if (is_attributes and (slash == null or isSameOrInside(path, name[0..slash.?]))) return true;
    }
    return false;
}

/// The ids of the files that the checkout of `paths` reads. `listing` is the output of
/// `ls-tree -r -z`; the ids point into it. A submodule has no content in this repository.
fn checkoutIds(a: Allocator, listing: []const u8, paths: []const []const u8) FetchError!IdSet {
    var ids: IdSet = .empty;
    errdefer ids.deinit(a);
    var it = std.mem.tokenizeScalar(u8, listing, 0);
    while (it.next()) |entry| {
        const tab = std.mem.indexOfScalar(u8, entry, '\t') orelse return FetchError.IoFailed;
        var fields = std.mem.tokenizeScalar(u8, entry[0..tab], ' ');
        _ = fields.next();
        const kind = fields.next() orelse return FetchError.IoFailed;
        const id = fields.next() orelse return FetchError.IoFailed;
        if (std.mem.eql(u8, kind, "blob") and checkoutReads(entry[tab + 1 ..], paths)) try ids.put(a, id, {});
    }
    return ids;
}

/// Those of `ids` that the partial clone in `stage_dir` lacks.
fn missingIds(a: Allocator, io: std.Io, stage_dir: []const u8, ceil: []const u8, ids: *const IdSet, tool_env: tools.EnvLookup) FetchError![][]const u8 {
    var res = try tools.run(a, io, .git_untrusted_meta, .{ .git_dir = stage_dir, .git_args = &.{ "rev-list", "--objects", "--missing=print", "--max-count=1", "HEAD" }, .ceiling_dir = ceil, .env_lookup = tool_env });
    defer res.deinit(a);
    var missing: std.ArrayListUnmanaged([]const u8) = .empty;
    errdefer missing.deinit(a);
    var it = std.mem.tokenizeScalar(u8, res.stdout, '\n');
    while (it.next()) |line| {
        if (line[0] != '?') continue;
        if (ids.getKey(line[1..])) |id| try missing.append(a, id);
    }
    return missing.toOwnedSlice(a);
}

/// Downloads the content that the checkout of `paths` needs, in one request, and nothing else. The
/// checkout itself would ask the server once for every file.
fn fetchContent(
    a: Allocator,
    io: std.Io,
    stage_dir: []const u8,
    ceil: []const u8,
    address: []const u8,
    listing: []const u8,
    paths: []const []const u8,
    tool_env: tools.EnvLookup,
) FetchError!void {
    var ids = try checkoutIds(a, listing, paths);
    defer ids.deinit(a);
    const wanted = try missingIds(a, io, stage_dir, ceil, &ids, tool_env);
    defer a.free(wanted);
    // A server that knows no filter has sent everything already.
    if (wanted.len == 0) return;
    const refusal = "qpk: {s} did not send the content of the selected files; qpk does not download the whole commit instead\n";
    tools.runVoid(a, io, .git_untrusted_fetch, .{
        .git_dir = stage_dir,
        .git_args = &.{ "fetch", "--no-tags", "--no-write-fetch-head", "--filter=blob:none", "--stdin", "origin" },
        .fetch_ids = wanted,
        .git_address = address,
        .ceiling_dir = ceil,
        .env_lookup = tool_env,
    }) catch |err| {
        if (err == error.Exited) std.debug.print(refusal, .{address});
        return err;
    };
    const left = try missingIds(a, io, stage_dir, ceil, &ids, tool_env);
    defer a.free(left);
    if (left.len == 0) return;
    std.debug.print(refusal, .{address});
    return FetchError.IoFailed;
}

/// Checks out the selected files of the commit `fetched` in the partial clone `stage_dir`.
fn stageSelection(
    a: Allocator,
    io: std.Io,
    stage_dir: []u8,
    ceil: []const u8,
    address: []const u8,
    fetched: []const u8,
    selection: FileSelection,
    tool_env: tools.EnvLookup,
) FetchError!Staged {
    const commit = try std.fmt.allocPrint(a, "{s}^{{commit}}", .{fetched});
    defer a.free(commit);
    try tools.runVoid(a, io, .git_untrusted_meta, .{ .git_dir = stage_dir, .git_args = &.{ "update-ref", "--no-deref", "HEAD", commit }, .ceiling_dir = ceil, .env_lookup = tool_env });
    var listing = try tools.run(a, io, .git_untrusted_meta, .{ .git_dir = stage_dir, .git_args = &.{ "ls-tree", "-r", "-z", "HEAD" }, .ceiling_dir = ceil, .env_lookup = tool_env });
    defer listing.deinit(a);
    var names_res = try tools.run(a, io, .git_untrusted_meta, .{ .git_dir = stage_dir, .git_args = &.{ "ls-tree", "-z", "--name-only", "HEAD" }, .ceiling_dir = ceil, .env_lookup = tool_env });
    defer names_res.deinit(a);
    var table: ?[]const u8 = null;
    const own_files: ?[][]u8 = if (selection.own_list) |own| blk: {
        for (manifest.QPK_PATHS_PLACES) |place| {
            var found = try tools.run(a, io, .git_untrusted_meta, .{ .git_dir = stage_dir, .git_args = &.{ "ls-tree", "-z", "--name-only", "HEAD", "--", place }, .ceiling_dir = ceil, .env_lookup = tool_env });
            defer found.deinit(a);
            if (found.stdout.len == 0) continue;
            table = place;
            break;
        }
        // The table goes into the staging folder only; the install copies the listed paths.
        const place = table orelse break :blk null;
        try fetchContent(a, io, stage_dir, ceil, address, listing.stdout, &.{place}, tool_env);
        try tools.runVoid(a, io, .git_untrusted_fetch, .{ .git_dir = stage_dir, .git_args = &.{ "--literal-pathspecs", "checkout", "HEAD", "--", place }, .no_download = true, .ceiling_dir = ceil, .env_lookup = tool_env });
        break :blk try commitFileListAlloc(a, stage_dir, own.section, own.required);
    } else null;
    errdefer if (own_files) |list| manifest.freePathList(a, list);
    var args: std.ArrayList([]const u8) = .empty;
    defer args.deinit(a);
    try args.appendSlice(a, &.{ "--literal-pathspecs", "checkout", "HEAD", "--" });
    for (own_files orelse selection.files) |rel| try args.append(a, rel);
    var it = std.mem.tokenizeScalar(u8, names_res.stdout, 0);
    while (it.next()) |name| {
        if (license.isLicenseFileName(name) or license.isNoticeFileName(name)) try args.append(a, name);
    }
    try fetchContent(a, io, stage_dir, ceil, address, listing.stdout, args.items[4..], tool_env);
    try tools.runVoid(a, io, .git_untrusted_fetch, .{ .git_dir = stage_dir, .git_args = args.items, .no_download = true, .ceiling_dir = ceil, .env_lookup = tool_env });
    if (table) |place| try args.append(a, place);
    try checkCheckout(a, io, stage_dir, ceil, args.items[4..], "", tool_env);
    if (own_files) |list| {
        const own = selection.own_list.?;
        if (own.package) |name| try requireListedPackage(a, io, stage_dir, list, table.?, own.section, name);
    }
    return .{ .dir = stage_dir, .own_files = own_files };
}

/// Refuses the list `files` of a commit, from its file `table`, when none of its folders in `stage_dir` is the package `name`.
fn requireListedPackage(
    a: Allocator,
    io: std.Io,
    stage_dir: []const u8,
    files: []const []u8,
    table: []const u8,
    section: []const u8,
    name: []const u8,
) FetchError!void {
    for (files) |rel| {
        const path = try childPath(a, stage_dir, rel);
        defer a.free(path);
        // A newer commit may have manifests of other packages that this qpk cannot read.
        var found = (loadReleaseCandidateManifest(a, io, path) catch |err| switch (err) {
            FetchError.InvalidTransitiveManifest => continue,
            else => return err,
        }) orelse continue;
        defer found.deinit();
        if (std.mem.eql(u8, found.name, name)) return;
    }
    std.debug.print("qpk: {s} in the fetched commit: section '{s}' has no folder whose quickpack.yaml names '{s}'\n", .{ table, section, name });
    return FetchError.InvalidSubdir;
}

/// Holds the checkout in `stage_dir` to the names that the commit has for `paths` (all when empty).
/// Names that differ from such a path only in case count too, so every machine refuses them.
/// With a `subdir` only that folder counts: git may have checked out more beside it.
fn checkCheckout(
    a: Allocator,
    io: std.Io,
    stage_dir: []const u8,
    ceil: []const u8,
    paths: []const []const u8,
    subdir: []const u8,
    tool_env: tools.EnvLookup,
) FetchError!void {
    var names_res = try tools.run(a, io, .git_untrusted_meta, .{ .git_dir = stage_dir, .git_args = &.{ "ls-tree", "-r", "-z", "--name-only", "HEAD" }, .ceiling_dir = ceil, .env_lookup = tool_env });
    defer names_res.deinit(a);
    var set: one_tree.PathSet = .init(a);
    defer set.deinit();
    var found = paths.len == 0;
    var other_case: ?struct { name: []const u8, path: []const u8 } = null;
    var it = std.mem.tokenizeScalar(u8, names_res.stdout, 0);
    while (it.next()) |name| {
        var touched = paths.len == 0;
        for (paths) |path| {
            if (!one_tree.touches(name, path)) continue;
            touched = true;
            if (isSameOrInside(name, path)) found = true else other_case = .{ .name = name, .path = path };
        }
        if (touched) try set.add(name);
    }
    if (!found) {
        // The copy of the package reports a folder that the commit does not have.
        const twin = other_case orelse return;
        std.debug.print("qpk: the commit has '{f}', but not '{f}'\n", .{ manifest.ScreenText{ .text = twin.name }, manifest.ScreenText{ .text = twin.path } });
        return FetchError.SubdirNotFound;
    }
    if (set.count() == 0) return;
    if (subdir.len == 0) return one_tree.checkUnpacked(a, stage_dir, .checkout, set.count());
    // The set also holds `subdir` itself and the folders above it.
    const inside = set.count() - (std.mem.countScalar(u8, subdir, '/') + 1);
    // `subdir` is a link or a file, so the commit lists nothing in it. The copy of the package decides.
    if (inside == 0) return;
    const dir = try std.fmt.allocPrint(a, "{s}/{s}", .{ stage_dir, subdir });
    defer a.free(dir);
    try one_tree.checkUnpacked(a, dir, .checkout, inside);
}

/// The paths that `section` of the table in the checkout `stage_dir` lists, or null when it has no
/// such list. A list with an unsafe path, or without one of the `required` paths, is refused.
pub fn commitFileListAlloc(a: Allocator, stage_dir: []const u8, section: []const u8, required: []const []const u8) FetchError!?[][]u8 {
    var dir = store.Dir.openPath(a, stage_dir) catch |err| return hashMapErr(err);
    defer dir.close();
    const table, const text = for (manifest.QPK_PATHS_PLACES) |place| {
        const bytes = (fsopen.readOptional(a, dir.fd, place, .{
            .source = .project,
            .max_bytes = 4 * 1024 * 1024,
        }) catch |err| return hashMapFsErr(err)) orelse continue;
        break .{ place, bytes };
    } else return null;
    defer a.free(text);
    const list = (manifest.sectionPathsAlloc(a, text, section) catch |err| switch (err) {
        error.OutOfMemory => return FetchError.OutOfMemory,
        error.InvalidQpkPaths => {
            std.debug.print("qpk: {s} in the fetched commit: section '{s}' is not valid\n", .{ table, section });
            return FetchError.InvalidSubdir;
        },
    }) orelse return null;
    errdefer manifest.freePathList(a, list);
    if (firstBadPath(list)) |bad| {
        const reason = if (bad.err == FetchError.PathEscape) "has an unsafe path" else "lists a path twice, or inside another one:";
        std.debug.print("qpk: {s} in the fetched commit: section '{s}' {s} '{f}'\n", .{ table, section, reason, manifest.ScreenText{ .text = bad.path } });
        return bad.err;
    }
    for (required) |path| {
        if (fileListHolds(list, path)) continue;
        std.debug.print("qpk: {s} in the fetched commit: section '{s}' does not list '{s}'\n", .{ table, section, path });
        return FetchError.InvalidSubdir;
    }
    return list;
}

/// Returns `err`. For `SubdirNotFound` it first names the folder or the files that `dep` takes, and the
/// source that does not have them.
fn takeFailed(dep: *const manifest.DepSpec, err: FetchError) FetchError {
    if (err != FetchError.SubdirNotFound) return err;
    const source = switch (dep.source) {
        .github, .hf => dep.repo,
        .git, .url => dep.url,
        .path => dep.path,
    } orelse dep.name;
    const shown: address_mod.WithoutLogins = .{ .text = source };
    if (dep.files.items.len == 0) {
        std.debug.print("qpk: '{s}': '{f}' has no folder '{s}'\n", .{ dep.name, shown, dep.subdir orelse "." });
        return err;
    }
    std.debug.print("qpk: '{s}': '{f}' does not have all of these `files:`:\n", .{ dep.name, shown });
    for (dep.files.items) |path| std.debug.print("  {f}\n", .{manifest.ScreenText{ .text = path }});
    return err;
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
    const prefix: []const u8 = switch (shape) {
        .files => "selected",
        .subdir, .full => "git",
    };
    if (shape == .subdir and !manifest.isSafeSubdir(shape.subdir)) {
        return FetchError.InvalidSubdir;
    }

    const stage_dir = try makeUniqueStagingDirIn(allocator, io, staging_parent, prefix, dep_name);
    errdefer allocator.free(stage_dir);
    errdefer fsopen.deleteRelTreeBestEffort(allocator, stage_dir);
    const stage_ceil = parentDirOf(stage_dir);

    // A package that is a part of the repository starts as a clone without file content. When that
    // fails, the install fails: a download of the whole commit would take the longest just there.
    const address = try std.fmt.allocPrint(allocator, "{f}", .{address_mod.WithoutLogins{ .text = git_url }});
    defer allocator.free(address);
    if (shape == .full) {
        try tools.runVoid(allocator, io, .git_untrusted_fetch, .{ .git_args = &.{ "clone", "--depth", "1", "--", git_url, stage_dir }, .git_address = address, .ceiling_dir = stage_ceil, .env_lookup = tool_env });
    } else {
        tools.runVoid(allocator, io, .git_untrusted_fetch, .{ .git_args = &.{ "clone", "--depth", "1", "--filter=blob:none", "--no-checkout", "--", git_url, stage_dir }, .git_address = address, .ceiling_dir = stage_ceil, .env_lookup = tool_env }) catch |err| {
            if (err == error.Exited) std.debug.print("qpk: cannot clone {s}\n", .{address});
            return err;
        };
    }
    const fetched = try fetchRef(allocator, io, stage_dir, stage_ceil, address, target_ref, tool_env);
    if (shape == .subdir) {
        try tools.runVoid(allocator, io, .git_untrusted_meta, .{ .git_dir = stage_dir, .git_args = &.{ "sparse-checkout", "init", "--cone" }, .ceiling_dir = stage_ceil, .env_lookup = tool_env });
        try tools.runVoid(allocator, io, .git_untrusted_meta, .{ .git_dir = stage_dir, .git_args = &.{ "sparse-checkout", "set", "--", shape.subdir }, .ceiling_dir = stage_ceil, .env_lookup = tool_env });
    }
    const staged: Staged = switch (shape) {
        .files => |selection| try stageSelection(allocator, io, stage_dir, stage_ceil, address, fetched, selection, tool_env),
        .subdir, .full => blk: {
            // With `subdir` this downloads the content of the folder, in one request.
            try tools.runVoid(allocator, io, .git_untrusted_fetch, .{ .git_dir = stage_dir, .git_args = &.{ "checkout", "--detach", fetched }, .git_address = address, .ceiling_dir = stage_ceil, .env_lookup = tool_env });
            break :blk .{ .dir = stage_dir };
        },
    };

    errdefer if (staged.own_files) |list| manifest.freePathList(allocator, list);
    switch (shape) {
        .files => {},
        .subdir => |subdir| try checkCheckout(allocator, io, stage_dir, stage_ceil, &.{subdir}, subdir, tool_env),
        .full => try checkCheckout(allocator, io, stage_dir, stage_ceil, &.{}, "", tool_env),
    }
    var verified = try verifyCheckout(allocator, io, staged, expected, target_ref, tool_env);
    verified.own_files = staged.own_files;
    return verified;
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

/// A copy, not a move: a process that git left running works in the folder of the clone, also after a
/// rename, and would write into the package.
fn copyWholeCheckout(
    allocator: Allocator,
    io: std.Io,
    verified: VerifiedCheckout,
    install_rel: []const u8,
) FetchError!void {
    const cwd = std.Io.Dir.cwd();
    if (std.mem.lastIndexOfScalar(u8, install_rel, '/')) |slash| {
        cwd.createDirPath(io, install_rel[0..slash]) catch |err| return ioErr(err);
    }
    try deleteRelTreeFsopen(allocator, install_rel);
    try admitTree(allocator, verified.dir);
    try tools.runVoid(allocator, io, .copy_fs, .{
        .copy_mode = .recursive_no_deref,
        .copy_src = verified.dir,
        .copy_dst = install_rel,
    });
}

// Local and Git manifests select literal source paths. Keep the selected paths
// relative to the root so includes still work. No command from upstream runs.
pub fn copySelection(a: Allocator, io: std.Io, src: []const u8, dst: []const u8, paths: []const []u8) FetchError!void {
    const cwd = std.Io.Dir.cwd();
    try deleteRelTreeFsopen(a, dst);
    cwd.createDirPath(io, dst) catch |err| return ioErr(err);
    for (paths) |rel| {
        patcher.validateTargetContained(a, src, rel) catch return FetchError.PathEscape;
        const from = try childPath(a, src, rel);
        defer a.free(from);
        const fkind = statKindNoFollow(a, from) orelse return FetchError.SubdirNotFound;
        if (fkind != .directory and fkind != .file) return FetchError.PathEscape;
        const to = try childPath(a, dst, rel);
        defer a.free(to);
        const parent = to[0..std.mem.lastIndexOfScalar(u8, to, '/').?];
        cwd.createDirPath(io, parent) catch |err| return ioErr(err);
        try tools.runVoid(a, io, .copy_fs, .{
            .copy_mode = .recursive_no_deref,
            .copy_src = from,
            .copy_dst = to,
        });
    }
    license.preserveMonorepoAttribution(a, io, src, dst) catch |err| return ioErr(err);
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
                std.debug.print("qpk: Hugging Face dependency '{s}' uses moving ref '{s}'; pin a full commit SHA or run {f}\n", .{ dep.name, r, process_scope.here(&.{.{ .id = .lock }}) });
                return FetchError.UnpinnedDependency;
            }
            std.debug.print("qpk: Hugging Face dependency '{s}' has no commit SHA pin; pin a full commit SHA or run {f}\n", .{ dep.name, process_scope.here(&.{.{ .id = .lock }}) });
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
                std.debug.print("qpk: dependency '{s}' uses SemVer range '{s}' without a lock pin; run {f} first\n", .{ dep.name, vr, process_scope.here(&.{.{ .id = .lock }}) });
                return FetchError.UnpinnedDependency;
            }
            if (dep.rev) |r| {
                if (manifest.isFullCommitSha(r)) return;
                std.debug.print("qpk: dependency '{s}' uses moving ref '{s}' without a lock pin; pin a full commit SHA or run {f}\n", .{ dep.name, r, process_scope.here(&.{.{ .id = .lock }}) });
                return FetchError.UnpinnedDependency;
            }
            std.debug.print("qpk: dependency '{s}' has no commit SHA pin; pin a full commit SHA or run {f}\n", .{ dep.name, process_scope.here(&.{.{ .id = .lock }}) });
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
/// 1. Refuses legacy lockfiles (v1/v2).
fn borrowedEntryList(entries: []const manifest.LockEntry) std.ArrayListUnmanaged(manifest.LockEntry) {
    var list = std.ArrayListUnmanaged(manifest.LockEntry).initBuffer(@constCast(entries));
    list.items.len = entries.len;
    return list;
}

fn validatePublishSection(
    allocator: Allocator,
    m: *const manifest.Manifest,
    entries: []const manifest.LockEntry,
    root_from: []const u8,
) FetchError!void {
    const view: manifest.Lockfile = .{
        .allocator = allocator,
        .entries = borrowedEntryList(entries),
    };
    for (entries) |*entry| {
        _ = lock_reader.requirePin(entry, process_scope.invocation()) catch return FetchError.UnpinnedDependency;
    }
    for (m.deps.items) |*dep| {
        const entry_opt = view.findEntry(dep.name);
        if (entry_opt == null) {
            if (dep.endpoints.items.len > 0) continue;
            std.debug.print("qpk publish: lockfile is missing entry for required dependency '{s}'\n", .{dep.name});
            return FetchError.UnpinnedDependency;
        }
        const entry = entry_opt.?;
        if (dep.source == .path) return FetchError.UnpinnedDependency;
        // M27: refuse a `head` or moving `rev:` root.
        if (dep.source == .github or dep.source == .git or dep.source == .hf) {
            if (dep.version == null) {
                const rev = dep.rev orelse {
                    std.debug.print("qpk publish: root dependency '{s}' tracks HEAD without a full commit SHA pin\n", .{dep.name});
                    return FetchError.UnpinnedDependency;
                };
                if (!manifest.isFullCommitSha(rev)) {
                    std.debug.print("qpk publish: root dependency '{s}' uses moving ref '{s}'\n", .{ dep.name, rev });
                    return FetchError.UnpinnedDependency;
                }
            }
        }
        if (entry.kind != dep.kind or entry.source != dep.source) {
            std.debug.print("qpk publish: lock entry '{s}' kind/source does not match manifest dependency\n", .{entry.name});
            return FetchError.UnpinnedDependency;
        }
        const base_id = try manifest.baseIdentitySha256(allocator, dep);
        defer allocator.free(base_id);
        var bound = bindEdgeReplay(allocator, &view, dep, base_id, root_from) catch |err| switch (err) {
            FetchError.OutOfMemory => return FetchError.OutOfMemory,
            else => {
                std.debug.print("qpk publish: lock entry '{s}' does not match manifest dependency\n", .{entry.name});
                return FetchError.UnpinnedDependency;
            },
        };
        defer bound.deinit(allocator);
        const want_key = manifest.slotKeyDigest(base_id, bound.commit);
        const entry_key = entry.slotKey() orelse return FetchError.UnpinnedDependency;
        if (!std.mem.eql(u8, &want_key, &entry_key)) {
            std.debug.print("qpk publish: lock entry '{s}' slot key does not match manifest dependency\n", .{entry.name});
            return FetchError.UnpinnedDependency;
        }
        const want_loc = try depNormalizedLocationAlloc(allocator, dep);
        defer allocator.free(want_loc);
        if (!std.mem.eql(u8, entry.resolved, want_loc) or !optStrEql(entry.subdir, dep.subdir)) {
            std.debug.print("qpk publish: lock entry '{s}' location does not match manifest dependency\n", .{entry.name});
            return FetchError.UnpinnedDependency;
        }
    }
}

/// Validates a single selected target section's lock entries against the manifest for `qpk publish`.
pub fn validatePublishLockSection(
    allocator: Allocator,
    m: *const manifest.Manifest,
    lf: *const manifest.Lockfile,
    entries: []const manifest.LockEntry,
) FetchError!void {
    lock_reader.requireCurrentVersion(lf, "qpk publish", manifest.LOCK_FILE, process_scope.invocation()) catch return FetchError.LegacyLockfile;
    const root_from = try manifest.formatRootFromAlloc(allocator, m.name);
    defer allocator.free(root_from);
    try validatePublishSection(allocator, m, entries, root_from);
}

/// 2. Every lock entry passes `manifest.validateLockedPin`.
/// 3. Calls `bindEdgeReplay` per root dependency, refusing `head`, moving `rev:`, or `.path` roots (M27).
/// 4. Every manifest dependency without an `endpoints:` filter has a lock entry at its name with matching slot key.
pub fn validatePublishLock(
    allocator: Allocator,
    m: *const manifest.Manifest,
    lf: *const manifest.Lockfile,
) FetchError!void {
    lock_reader.requireCurrentVersion(lf, "qpk publish", manifest.LOCK_FILE, process_scope.invocation()) catch return FetchError.LegacyLockfile;
    const root_from = try manifest.formatRootFromAlloc(allocator, m.name);
    defer allocator.free(root_from);

    if (lf.sections.items.len > 0) {
        for (lf.sections.items) |*sec| {
            try validatePublishSection(allocator, m, sec.entries.items, root_from);
        }
        return;
    }
    try validatePublishSection(allocator, m, lf.entries.items, root_from);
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

/// Installs a single dependency into `options.store_root`.
/// Stages every fetch, scan, patch, adapter, and build step inside a sibling `.staging/`
/// directory and commits into `<store>/<kind>/<name>` only after all checks pass, so a
/// mid-way failure leaves any previous standalone install and its wired libraries intact.
/// Builds run in disposable scratch directories and must produce relocatable outputs.
/// Note: standalone calls are non-destructive on error but not crash-durable; CLI installs
/// use transactional `activation.zig` journaled publishing.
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
        if (dep.subdir != null and closureSubdir(dep) == null) return FetchError.InvalidSubdir;
        try checkFileList(dep.files.items);
    }
    try validateOptionalSha256Pin(dep);

    const base_id = try manifest.baseIdentitySha256(allocator, dep);
    errdefer allocator.free(base_id);

    // If caller (`GraphResolver`) did not pre-bind this edge, bind it once through
    // single-owner `bindEdge` before fetching anything.
    var standalone_git: GitListingCache = .{};
    defer standalone_git.deinit(allocator);
    var standalone_hf: HfRevisionCache = .{};
    defer standalone_hf.deinit(allocator);
    var standalone_releases: release_fetch.ReleaseListingCache = .{};
    defer standalone_releases.deinit(allocator);
    var empty_snap = manifest.Lockfile.init(allocator);
    defer empty_snap.deinit();

    var standalone_publishers: ?release_fetch.KnownPublishers = if (options.publishers == null and options.bound == null)
        try .init(allocator, effectivePrebuiltHost(options, dep.kind))
    else
        null;
    defer if (standalone_publishers) |*p| p.deinit(allocator);

    var standalone_bound: ?BoundEdge = null;
    defer if (standalone_bound) |*b| b.deinit(allocator);
    if (options.bound == null and (dep.source == .github or dep.source == .git or dep.source == .hf)) {
        const allow_res = options.allow_resolution and options.expected_fingerprint == null;
        standalone_bound = try bindEdge(
            allocator,
            io,
            &empty_snap,
            dep,
            base_id,
            "root:standalone",
            allow_res,
            .{
                .publishers = options.publishers orelse &standalone_publishers.?,
                .update_skip = options.allow_update,
                .github_api_url = options.github_api_url,
                .release_listings = options.release_listings orelse &standalone_releases,
            },
            options.git_listings orelse &standalone_git,
            options.hf_revisions orelse &standalone_hf,
            options.hf_api_base,
            options.tool_env,
        );
    }

    const bound: ?*const BoundEdge = options.bound orelse if (standalone_bound) |*b| b else null;
    const eff_commit: ?[]const u8 = if (bound) |b| b.commit else null;
    const eff_fetch_ref: ?[]const u8 = if (bound) |b| b.fetch_ref else null;
    const eff_bound_tag: ?[]const u8 = if (bound) |b| b.tag else null;
    const need: SlotNeed = .of(dep, if (bound) |b| b.source else .unsigned_allowed, if (options.check_keys) options.key_lines else &.{});
    var facts: SlotFacts = .{};
    // The repository whose releases may hold this package. A git URL counts only when the edge or
    // the lock says so, because an unknown publisher's git URL always means the git checkout.
    const release_slug: ?[]const u8 = if (!releaseCanHold(dep))
        null
    else if (dep.source == .github)
        dep.repo
    else if (need.signed_release or options.locked_archive_sha256 != null)
        publisherSlug(dep)
    else
        null;

    const cwd = std.Io.Dir.cwd();
    const store_root = std.mem.trimEnd(u8, options.store_root, "/");
    if (store_root.len == 0) return FetchError.IoFailed;

    // Writer path under the caller's store root (stage under the writer lock, or a test fixture).
    const final_install_rel = try store.packagePath(allocator, store_root, dep.kind, options.store_name orelse dep.name);
    defer allocator.free(final_install_rel);

    const parent_dir = try store.kindPath(allocator, store_root, dep.kind);
    defer allocator.free(parent_dir);
    const backends_dir = try store.flatPath(allocator, store_root, .backends);
    defer allocator.free(backends_dir);
    const plugins_dir = try store.flatPath(allocator, store_root, .plugins);
    defer allocator.free(plugins_dir);
    const bin_dir = try store.storeSubPath(allocator, store_root, store.BIN_DIR);
    defer allocator.free(bin_dir);
    const staging_parent = try store.storeSubPath(allocator, store_root, ".staging");
    defer allocator.free(staging_parent);
    defer pruneEmptyDir(allocator, staging_parent);

    cwd.createDirPath(io, parent_dir) catch |err| return ioErr(err);
    cwd.createDirPath(io, backends_dir) catch |err| return ioErr(err);
    cwd.createDirPath(io, plugins_dir) catch |err| return ioErr(err);
    cwd.createDirPath(io, bin_dir) catch |err| return ioErr(err);

    // Stage into a private sibling directory under `.staging/` so any failure leaves an
    // existing `final_install_rel` (and any wired plugins/backends) untouched (#53).
    const install_rel = try makeUniqueStagingDirIn(allocator, io, staging_parent, "dep", dep.name);
    defer allocator.free(install_rel);
    var keep_staged_dir = false;
    defer if (!keep_staged_dir) fsopen.deleteRelTreeBestEffort(allocator, install_rel);

    var resolved: ?[]u8 = null;
    errdefer if (resolved) |r| allocator.free(r);
    var resolved_commit: ?[]u8 = null;
    errdefer if (resolved_commit) |c| allocator.free(c);
    var resolved_tag: ?[]u8 = null;
    errdefer if (resolved_tag) |t| allocator.free(t);
    var resolved_archive_name: ?[]u8 = null;
    errdefer if (resolved_archive_name) |an| allocator.free(an);
    var resolved_archive_kind: ?manifest.ArchiveKind = null;
    var resolved_archive_sha256: ?[]u8 = null;
    errdefer if (resolved_archive_sha256) |h| allocator.free(h);
    var skip_build_prebuilt = false;
    var prebuilt_asset_name: ?[]u8 = null;
    defer if (prebuilt_asset_name) |s| allocator.free(s);
    var prebuilt_asset_sha256: ?[64]u8 = null;
    var prebuilt_tree_digest: ?[64]u8 = null;

    var url_dest_file: ?[]u8 = null;
    defer if (url_dest_file) |df| allocator.free(df);
    var computed_pre_digest: ?[64]u8 = null;

    // Pre-fetch shared-store source hit (#1272, #1398):
    // - On normal installs: for pinned remote dependencies with no local patches or explicit
    //   adapter overlay, reuse `store/src/<prepared_sha256>` directly via handle-based CoW clone
    //   without touching the network, if `locked_src == locked_prep` or the record of the store
    //   says that this source and adapter gave the tree (`global_store.Origin`).
    // - On `--offline` installs: `resolution.preflight` has already verified the lock section
    //   fingerprint and all locked patch files, so `store/src/<prepared_sha256>` holds the
    //   exact verified prepared tree for any source kind (including patched/adapted/path deps).
    //   If absent from the shared store, fail closed immediately with `StoreMiss` (zero network).
    var cloned_from_src_store = false;
    var cloned_prepared_tree = false;
    var fetched_from_release = false;
    var closure_subdir: ?[]u8 = null;
    defer if (closure_subdir) |s| allocator.free(s);
    var release_package_name: ?[]u8 = null;
    defer if (release_package_name) |s| allocator.free(s);
    var identity_opt: ?LockIdentity = null;
    defer if (identity_opt) |*id| id.deinit(allocator);
    // Dependencies with local patches or an adapter overlay must always build from source so
    // mutations are applied to the source tree and `prepared_sha256` is platform-independent
    // across machines (never hashing a patched prebuilt tree).
    const has_local_mutations = dep.patches.items.len > 0 or dep.effectiveAdapter() != .none;
    const force_source = options.from_source or options.manifest_only or has_local_mutations;
    if (!options.allow_resolution and options.from_source and options.locked_archive_kind == .prebuilt) {
        const aname = options.locked_archive_name orelse "prebuilt archive";
        std.debug.print(
            "qpk: --from-source contradicts locked archive '{s}' (prebuilt) for '{s}'; run {f} or {f} to relock from source\n",
            .{ aname, dep.name, process_scope.invocation().with(.from_source).textOf(&.{.{ .id = .lock }}), process_scope.invocation().with(.from_source).textOf(&.{.{ .id = .update, .args = &.{dep.name} }}) },
        );
        return FetchError.LockFlagConflict;
    }
    if (options.global_store) |gs| {
        if (options.locked_prepared_sha256) |locked_prep| {
            if (options.locked_source_sha256) |locked_src| {
                const archive_mode_changed = options.allow_resolution and (dep.source == .github or release_slug != null) and
                    ((force_source and options.locked_archive_kind != .source) or
                        (!force_source and options.locked_archive_kind == .source));
                // Under D3, `store/src/<prepared>` always holds the platform-independent source
                // tree (`H_src`), so when a `github:` release may satisfy this machine with a
                // ready-built archive (online, not forced to source, not locked `.source`, and
                // `QPK_GITHUB_API_URL != "off"`), bypass `store/src` and select from `release.json`.
                const api_enabled = if (options.github_api_url) |u| !std.mem.eql(u8, u, "off") else true;
                const may_use_prebuilt = !options.offline and
                    !force_source and
                    (dep.source == .github or release_slug != null) and
                    options.locked_tag != null and
                    options.locked_archive_kind != .source and
                    api_enabled;
                const online_ok = mayServe(facts, need) != .not_signed and
                    !may_use_prebuilt and
                    dep.source != .path and
                    !options.allow_update and
                    !archive_mode_changed and
                    !has_local_mutations;
                // Set if qpk made the locked tree with an adapter. The tree then proves only the prepared
                // digest of the lock, and the record of the store must confirm the rest.
                const adapted_from = originOf(dep, &locked_src, options.lockedAdapter());
                const eligible = if (options.offline)
                    true // Offline never resolves, so the lock names the commit and the digest.
                else if (!online_ok)
                    false
                else if (adapted_from) |*origin| switch (try gs.srcOrigin(&locked_prep, origin)) {
                    .same => true,
                    .no_entry => false,
                    .unknown => blk_unknown: {
                        std.debug.print("qpk: the shared store does not say that its copy of '{s}' comes from this source; downloading it again\n", .{options.store_name orelse dep.name});
                        break :blk_unknown false;
                    },
                } else std.mem.eql(u8, &locked_src, &locked_prep) and options.lockedAdapter() == null;
                if (eligible) {
                    try deleteRelTreeFsopen(allocator, install_rel);
                    var pdir_dst = store.Dir.openPath(allocator, parentDirOf(install_rel)) catch |err| return hashMapErr(err);
                    defer pdir_dst.close();
                    var dst_dir = fsopen.createAndOpenDirAt(allocator, pdir_dst.fd, std.fs.path.basename(install_rel), 0o755) catch |err| return hashMapFsErr(err);
                    const lookup = gs.cloneOrDropDamaged(.src, &locked_prep, &locked_prep, dst_dir.fd, options.store_name orelse dep.name, options.offline) catch |err| {
                        dst_dir.close();
                        return mapGlobalStoreErr(err);
                    };
                    dst_dir.close();
                    switch (lookup) {
                        .hit => |h| {
                            // The store entry was good; this checks the copy in the project.
                            const cloned_digest = try sha256Path(allocator, install_rel);
                            if (!std.mem.eql(u8, &cloned_digest, &locked_prep)) {
                                std.debug.print("qpk: the copy of '{s}' from the shared store differs from the stored files\n", .{options.store_name orelse dep.name});
                                return FetchError.IoFailed;
                            }
                            cloned_from_src_store = true;
                            cloned_prepared_tree = options.offline or adapted_from != null;
                            if (options.clone_mode_reported) |slot| {
                                if (slot.* == null) slot.* = h.clone_mode;
                            }
                            // Offline materialization trusts the lock's source digest (same trust boundary
                            // as warm replay: the shared store holds the prepared tree, verified above).
                            // Online, the record of the store has confirmed it.
                            computed_pre_digest = if (cloned_prepared_tree) locked_src else cloned_digest;
                            resolved = try depNormalizedLocationAlloc(allocator, dep);
                            if (eff_commit) |c| resolved_commit = try lowerHexAlloc(allocator, c);
                            if (options.locked_tag) |lt| resolved_tag = try allocator.dupe(u8, lt);
                            if (options.locked_archive_name) |lan| resolved_archive_name = try allocator.dupe(u8, lan);
                            resolved_archive_kind = options.locked_archive_kind;
                            if (options.locked_archive_sha256) |la| resolved_archive_sha256 = try allocator.dupe(u8, la);
                            // Note: under D3, `store/src/<prepared>` always holds the platform-independent
                            // source tree (`H_src`), never a prebuilt tree, so a source-store clone must
                            // never set `skip_build_prebuilt = true`.
                        },
                        .miss => {
                            try deleteRelTreeFsopen(allocator, install_rel);
                        },
                    }
                }
            }
        }
    }
    if (!cloned_from_src_store and options.offline) {
        if (options.offline_miss_digest) |slot| {
            if (options.locked_prepared_sha256) |lp| {
                slot.* = lp;
            } else {
                slot.* = @splat('0');
            }
        } else {
            const missing_hex: []const u8 = if (options.locked_prepared_sha256) |*lp| lp else "unknown";
            std.debug.print("qpk: unavailable object sha256={s} for {s}\n", .{ missing_hex, options.store_name orelse dep.name });
        }
        return FetchError.StoreMiss;
    }

    if (!cloned_from_src_store) switch (dep.source) {
        .path => {
            const src_p = dep.path orelse return FetchError.MissingSourceField;
            if (src_p.len == 0 or src_p[0] == '-') return FetchError.MissingSourceField;
            if (manifest.hasGitMetadataSegment(src_p)) {
                std.debug.print("qpk: refusing path dependency '{s}' ('{s}'): git metadata path is not allowed\n", .{ dep.name, src_p });
                return FetchError.GitMetadataPath;
            }
            const fkind = statKindNoFollow(allocator, src_p) orelse {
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
                copySelection(allocator, io, src_p, install_rel, dep.files.items) catch |err| return takeFailed(dep, err);
            } else if (dep.subdir) |subdir| {
                computed_pre_digest = extractSubdirClean(allocator, io, src_p, subdir, install_rel, dep.name) catch |err| return takeFailed(dep, err);
            } else {
                const parent_real = try realpathAlloc(allocator, parent_dir);
                defer allocator.free(parent_real);
                if (std.mem.eql(u8, source_real, parent_real) or isStrictlyInside(parent_real, source_real)) return FetchError.PathEscape;
                try deleteRelTreeFsopen(allocator, install_rel);
                if (fkind == .file) {
                    cwd.createDirPath(io, install_rel) catch |err| return ioErr(err);
                    const dest = try childPath(allocator, install_rel, std.fs.path.basename(src_p));
                    defer allocator.free(dest);
                    try tools.runVoid(allocator, io, .copy_fs, .{
                        .copy_mode = .no_deref,
                        .copy_src = src_p,
                        .copy_dst = dest,
                    });
                    url_dest_file = try allocator.dupe(u8, dest);
                } else if (fkind == .directory) {
                    try tools.runVoid(allocator, io, .copy_fs, .{
                        .copy_mode = .recursive_no_deref,
                        .copy_src = src_p,
                        .copy_dst = install_rel,
                    });
                } else return FetchError.PathEscape;
            }
            resolved = try depNormalizedLocationAlloc(allocator, dep);
        },
        .url => {
            const expected = dep.sha256.?;
            const url = dep.url orelse return FetchError.MissingSourceField;
            if (!manifest.isSafeGitUrl(url)) {
                return FetchError.MissingSourceField;
            }
            _ = tools.classifyCurlUrl(url) catch |err| {
                std.debug.print("qpk: refusing non-HTTPS url dependency '{s}': {f} (only https:// URLs are allowed)\n", .{ dep.name, address_mod.WithoutLogins{ .text = url } });
                return err;
            };
            var login = try logins.findAlloc(allocator, options.home_env, url);
            defer if (login) |*l| l.deinit(allocator);
            const url_no_q = if (std.mem.indexOfAny(u8, url, "?#")) |q| url[0..q] else url;
            const raw_base = if (std.mem.lastIndexOfScalar(u8, url_no_q, '/')) |i| url_no_q[i + 1 ..] else "asset.bin";
            const base_name = if (manifest.isSafeName(raw_base)) raw_base else "asset.bin";

            if (dep.subdir) |subdir| {
                if (detectArchiveKind(base_name) == null) return FetchError.UnsupportedArchive;
                const dl_stage = try makeUniqueStagingDirIn(allocator, io, staging_parent, "url", dep.name);
                defer allocator.free(dl_stage);
                defer fsopen.deleteRelTreeBestEffort(allocator, dl_stage);

                const archive_file = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dl_stage, base_name });
                defer allocator.free(archive_file);
                try downloadVerified(allocator, io, url, login, archive_file, expected, options.tool_env);
                computed_pre_digest = extractArchiveSubdirInStagingWithLimits(allocator, io, archive_file, subdir, install_rel, dep.name, staging_parent, archiveLimitsFor(dep)) catch |err| return takeFailed(dep, err);
            } else {
                try deleteRelTreeFsopen(allocator, install_rel);
                cwd.createDirPath(io, install_rel) catch |err| return ioErr(err);
                const dest_file = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ install_rel, base_name });
                url_dest_file = dest_file;
                try downloadVerified(allocator, io, url, login, dest_file, expected, options.tool_env);
            }
            resolved = try depNormalizedLocationAlloc(allocator, dep);
        },
        .github, .git => {
            const git_url = try depCloneUrlAlloc(allocator, dep);
            defer allocator.free(git_url);

            const bound_sha = eff_commit orelse return FetchError.UnboundEdge;
            const target_ref = eff_fetch_ref orelse bound_sha;
            if (target_ref.len == 0 or target_ref[0] == '-') return FetchError.MissingSourceField;
            const expected = try Expected.parse(bound_sha);

            var missing_release: []const u8 = if (options.github_api_url != null and std.mem.eql(u8, options.github_api_url.?, "off"))
                "cannot be checked, because QPK_GITHUB_API_URL=off turns signed releases off"
            else
                "has no public release";
            if (release_slug != null) {
                const candidate_tag = eff_bound_tag orelse options.locked_tag;
                if (candidate_tag) |tag_s| {
                    if (release_slug) |slug| {
                        const eff_host = effectivePrebuiltHost(options, dep.kind);
                        var sel_opt: ?release_fetch.SelectedReleaseArchive = null;
                        // Locked / replay installs (`!allow_resolution` with a locked tag) resolve
                        // directly from GitHub's release asset download URL with 0 API listing calls (#1549).
                        if (!options.allow_resolution and options.locked_tag != null) {
                            sel_opt = release_fetch.resolveVerifiedArchiveDirect(
                                allocator,
                                io,
                                slug,
                                tag_s,
                                expected.slice(),
                                eff_host,
                                force_source,
                                options.locked_archive_name,
                                dep.name,
                                options.github_api_url,
                                options.tool_env,
                            ) catch |err| return mapReleaseFetchErr(err);
                        } else {
                            var owned_rels: ?[]release_fetch.PublicRelease = null;
                            defer if (owned_rels) |rs| release_fetch.freePublicReleases(allocator, rs);
                            const pub_rels_opt: ?[]const release_fetch.PublicRelease = if (options.release_listings) |rc|
                                (rc.getOrFetch(allocator, io, slug, options.github_api_url, options.tool_env) catch |err| return mapReleaseFetchErr(err))
                            else blk_rs: {
                                owned_rels = release_fetch.fetchPublicReleasesAlloc(allocator, io, slug, options.github_api_url, options.tool_env) catch |err| return mapReleaseFetchErr(err);
                                break :blk_rs owned_rels;
                            };
                            if (pub_rels_opt) |rels| {
                                for (rels) |*rel| {
                                    if (!std.mem.eql(u8, rel.tag, tag_s)) continue;
                                    missing_release = "has a release without release.json or SHA256SUMS, so it is not signed";
                                    sel_opt = release_fetch.resolveVerifiedArchiveForRelease(
                                        allocator,
                                        io,
                                        slug,
                                        rel,
                                        expected.slice(),
                                        eff_host,
                                        force_source,
                                        options.tool_env,
                                    ) catch |err| return mapReleaseFetchErr(err);
                                    break;
                                }
                            }
                        }
                        if (sel_opt) |*sel| {
                            defer sel.deinit(allocator);
                            // The key was known when the edge was bound, but is gone now.
                            facts.verified_release = sel.signature_verified;
                            facts.trusted = sel.trusted;
                            facts.signer = sel.signer;
                            if (mayServe(facts, need) == .not_signed)
                                return refuseUnsignedSource(dep, slug, tag_s, bound_sha, "has a release whose signature was not verified");
                            if (sel.selection_note.len > 0 and !options.manifest_only) {
                                std.debug.print("qpk: {s}: {s}\n", .{ dep.name, sel.selection_note });
                            }
                            if (!options.allow_resolution) {
                                if (options.locked_archive_sha256) |locked_ash| {
                                    if (!sel.matchesLockedArchive(options.locked_archive_name, locked_ash)) {
                                        std.debug.print(
                                            "qpk: locked release archive digest mismatch for '{s}' (locked={s}, remote_source={s}); run {f} or {f} to refresh\n",
                                            .{ dep.name, locked_ash, sel.source_sha256, process_scope.here(&.{.{ .id = .lock }}), process_scope.here(&.{.{ .id = .update }}) },
                                        );
                                        return FetchError.HashMismatch;
                                    }
                                }
                            }
                            if (sel.source_layout == .closure) {
                                const raw_src_sub = sel.source_subdir orelse return FetchError.InvalidTransitiveManifest;
                                _ = release_fetch.validateDeclaredClosureSubdir(
                                    sel.tag,
                                    dep.name,
                                    dep.subdir,
                                    raw_src_sub,
                                ) catch |err| return mapReleaseFetchErr(err);
                            }
                            const dl_stage = try makeUniqueStagingDirIn(allocator, io, staging_parent, "reldl", dep.name);
                            defer allocator.free(dl_stage);
                            defer fsopen.deleteRelTreeBestEffort(allocator, dl_stage);
                            const archive_file = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dl_stage, sel.asset_name });
                            defer allocator.free(archive_file);
                            try downloadVerified(allocator, io, sel.download_url, null, archive_file, &sel.sha256, options.tool_env);
                            const extracted_digest = try extractArchiveRootInStagingWithLimitsAndEnv(
                                allocator,
                                io,
                                archive_file,
                                install_rel,
                                dep.name,
                                staging_parent,
                                archiveLimitsFor(dep),
                                sel.is_prebuilt,
                                true,
                                options.tool_env,
                                null,
                            );
                            if (sel.is_prebuilt) {
                                // Gate 3 (#1641 + #1807): manifest-bound binary allowlist + archive `package.name`
                                // and `package.kind` enforcement + per-binary SHA-256 + Mach-O/ELF header checks +
                                // full qpk scan with NativeTrust restricted strictly to the declared set.
                                // Any failure refuses (never falls back to source).
                                var pb_m = (dep_manifest.sourceManifestAt(allocator, install_rel) catch |err| switch (err) {
                                    error.OutOfMemory => return FetchError.OutOfMemory,
                                    else => {
                                        std.debug.print("qpk: ready-built archive for '{s}' has invalid quickpack.yaml\n", .{dep.name});
                                        return FetchError.SecurityScanFailed;
                                    },
                                }) orelse {
                                    std.debug.print("qpk: ready-built archive for '{s}' is missing quickpack.yaml\n", .{dep.name});
                                    return FetchError.SecurityScanFailed;
                                };
                                defer pb_m.deinit();
                                if (!std.mem.eql(u8, pb_m.name, sel.package_name)) {
                                    std.debug.print(
                                        "qpk: ready-built archive for '{s}' ('{s}') declares package '{s}', expected '{s}' (from release.json)\n",
                                        .{ dep.name, sel.tag, pb_m.name, sel.package_name },
                                    );
                                    return FetchError.SecurityScanFailed;
                                }
                                if ((dep.kind == .backend or dep.kind == .model) and pb_m.package_kind != dep.kind) {
                                    std.debug.print(
                                        "qpk: ready-built archive for '{s}' has package.kind mismatch with consumer section '{s}'\n",
                                        .{ dep.name, dep.kind.sectionPrefix() },
                                    );
                                    return FetchError.SecurityScanFailed;
                                }
                                const host_os_opt: ?[]const u8 = if (eff_host.os_version.len > 0) eff_host.os_version else null;
                                const max_minos_opt = release_fetch.minVersionStr(host_os_opt, sel.min_os);
                                release_fetch.verifyPrebuiltTreeAgainstManifest(
                                    allocator,
                                    install_rel,
                                    &pb_m,
                                    sel.os orelse options.target_triple.os,
                                    sel.arch orelse options.target_triple.arch,
                                    release_fetch.archiveEntrypoint(sel.backend, sel.library_default),
                                    sel.abi,
                                    .{
                                        .backend_abi = eff_host.host_backend_abi,
                                        .engine_abi = eff_host.host_engine_abi,
                                        .model_abi = eff_host.host_model_abi,
                                    },
                                    max_minos_opt,
                                    sel.binaries,
                                    dep.name,
                                ) catch |err| return switch (err) {
                                    release_fetch.Error.OutOfMemory => FetchError.OutOfMemory,
                                    release_fetch.Error.ArchiveDigestMismatch => FetchError.HashMismatch,
                                    release_fetch.Error.IoFailed => FetchError.IoFailed,
                                    else => FetchError.SecurityScanFailed,
                                };
                                prebuilt_asset_name = try allocator.dupe(u8, sel.asset_name);
                                prebuilt_asset_sha256 = sel.sha256;
                                prebuilt_tree_digest = extracted_digest;

                                // A replay keeps the lock's identity, so it never downloads the source archive.
                                // `qpk lock`/`update` downloads and hashes it once (zero Zig needed).
                                if (!options.allow_resolution) identity_opt = try LockIdentity.ofLockEntry(allocator, &options);
                                if (identity_opt == null) {
                                    const src_file = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dl_stage, sel.source_asset_name });
                                    defer allocator.free(src_file);
                                    try downloadVerified(allocator, io, sel.source_download_url, null, src_file, &sel.source_sha256, options.tool_env);
                                    const src_extract = try makeUniqueStagingDirIn(allocator, io, staging_parent, "relsrc", dep.name);
                                    defer allocator.free(src_extract);
                                    defer fsopen.deleteRelTreeBestEffort(allocator, src_extract);
                                    const src_digest = try extractArchiveRootInStagingWithLimitsAndEnv(
                                        allocator,
                                        io,
                                        src_file,
                                        src_extract,
                                        dep.name,
                                        staging_parent,
                                        archiveLimitsFor(dep),
                                        false,
                                        true,
                                        options.tool_env,
                                        null,
                                    );
                                    identity_opt = try readyBuiltSourceIdentity(allocator, io, src_extract, src_digest, install_rel, dep, sel);
                                }
                                computed_pre_digest = identity_opt.?.source();
                            } else {
                                var src_layout_res = try verifyExtractedReleaseSourceLayout(allocator, io, install_rel, dep, sel);
                                errdefer src_layout_res.deinit(allocator);
                                release_fetch.verifySourceReleaseTreeHasNoBinaries(allocator, install_rel, dep.name) catch |err| return switch (err) {
                                    release_fetch.Error.OutOfMemory => FetchError.OutOfMemory,
                                    release_fetch.Error.IoFailed => FetchError.IoFailed,
                                    else => FetchError.SecurityScanFailed,
                                };
                                if (!options.manifest_only) try noteFilesNotInRelease(allocator, dep, install_rel);
                                computed_pre_digest = extracted_digest;
                                if (src_layout_res.closure_subdir) |cs| {
                                    if (dep.effectiveAdapter() != .none) {
                                        // As for a git source with `subdir:`, the consumer's adapter works on the package folder.
                                        std.debug.print("qpk: {s}: using your adapter: setting instead of the package's own {s}/quickpack.yaml\n", .{ dep.name, cs });
                                        const pkg_only = try makeUniqueStagingDirIn(allocator, io, staging_parent, "clpkg", dep.name);
                                        defer allocator.free(pkg_only);
                                        defer fsopen.deleteRelTreeBestEffort(allocator, pkg_only);
                                        computed_pre_digest = extractSubdirClean(allocator, io, install_rel, cs, pkg_only, dep.name) catch |err| return takeFailed(dep, err);
                                        try replaceDirFromStaging(allocator, pkg_only, install_rel);
                                        src_layout_res.deinit(allocator);
                                    } else {
                                        release_package_name = try allocator.dupe(u8, sel.package_name);
                                        closure_subdir = cs;
                                    }
                                    src_layout_res.closure_subdir = null;
                                }
                            }
                            resolved_commit = try lowerHexAlloc(allocator, expected.slice());
                            resolved = try depNormalizedLocationAlloc(allocator, dep);
                            // Under D3, `quickpack.lock` records ONLY platform-independent source identity:
                            // `tag`, `commit`, `archive_sha256 = source_sha256`, and:
                            // - `--from-source`, or a release without a ready-built archive:
                            //   `archive_kind = .source`, `archive_name = source_asset_name`
                            // - default (prebuilt-capable): `archive_kind = .prebuilt`, `archive_name = null`
                            //   (never pinning one machine's prebuilt filename into the lockfile).
                            // On locked replay (`!allow_resolution`), preserve the lockfile's existing
                            // `archive_name`/`archive_kind` fields so `--frozen` succeeds across machines
                            // even when Machine B picks a different prebuilt or Machine C falls back to source.
                            if (options.allow_resolution or options.locked_tag != null or options.locked_archive_sha256 != null) {
                                resolved_tag = try allocator.dupe(u8, sel.tag);
                                // A replay without a locked entry has new patches, so the locked kind may be wrong.
                                if (options.allow_resolution or (options.locked_entry == null and options.locked_archive_kind == null)) {
                                    // Derive `archive_kind` from lock policy (`--from-source` or manifest
                                    // patches/adapter) and from what the release has for any machine, NEVER
                                    // from whether this machine happened to match a prebuilt, so locks written
                                    // on Device A and Device C are byte-identical (#1641 D3). Without a
                                    // ready-built archive every machine builds from source, so the lock must
                                    // name the `source_only` dependencies (#1291).
                                    if (force_source or !sel.release_has_ready_built) {
                                        resolved_archive_name = try allocator.dupe(u8, sel.source_asset_name);
                                        resolved_archive_kind = .source;
                                    } else {
                                        resolved_archive_name = null;
                                        resolved_archive_kind = .prebuilt;
                                    }
                                    resolved_archive_sha256 = try allocator.dupe(u8, &sel.source_sha256);
                                } else {
                                    if (options.locked_archive_name) |lan| {
                                        resolved_archive_name = try allocator.dupe(u8, lan);
                                    }
                                    resolved_archive_kind = options.locked_archive_kind;
                                    resolved_archive_sha256 = try allocator.dupe(u8, if (options.locked_archive_sha256) |la| la else &sel.source_sha256);
                                }
                            }
                            if (sel.is_prebuilt) skip_build_prebuilt = true;
                            fetched_from_release = true;
                        }
                    }
                }
            }

            if (!fetched_from_release) {
                if (mayServe(facts, need) == .not_signed)
                    return refuseUnsignedSource(dep, release_slug orelse git_url, eff_bound_tag orelse target_ref, bound_sha, missing_release);
                // As for a release closure, the consumer's adapter works on the package folder.
                const package_only = dep.files.items.len == 0 or
                    (closureSubdir(dep) != null and dep.effectiveAdapter() != .none);
                var verified = fetchCheckout(
                    allocator,
                    io,
                    git_url,
                    target_ref,
                    expected,
                    if (!package_only)
                        .{ .files = .{
                            .files = dep.files.items,
                            .own_list = short_names.ownListFor(dep),
                        } }
                    else if (dep.subdir) |sd|
                        .{ .subdir = sd }
                    else
                        .full,
                    dep.name,
                    staging_parent,
                    options.tool_env,
                ) catch |err| {
                    if (err == error.Stalled) std.debug.print(
                        "qpk: cannot fetch '{s}': the connection to {f} brings no data, or is too slow. Check the network and run the command again.\n",
                        .{ dep.name, address_mod.WithoutLogins{ .text = git_url } },
                    );
                    return err;
                };
                defer verified.deinit(allocator);

                if (!package_only) {
                    if (verified.own_files) |own| noteDroppedFiles(dep, own);
                    copyCheckoutSelection(allocator, io, verified, install_rel, verified.own_files orelse dep.files.items) catch |err| return takeFailed(dep, err);
                    if (closureSubdir(dep)) |sub| closure_subdir = try allocator.dupe(u8, sub);
                } else if (dep.subdir) |sd| {
                    computed_pre_digest = extractCheckoutSubdir(allocator, io, verified, sd, install_rel, dep.name) catch |err| return takeFailed(dep, err);
                } else {
                    try copyWholeCheckout(allocator, io, verified, install_rel);
                }
                resolved_commit = try lowerHexAlloc(allocator, verified.commit);
                resolved = try depNormalizedLocationAlloc(allocator, dep);
                if (options.compare_lock) |compared| if (options.locked_archive_sha256 != null) {
                    std.debug.print("qpk: '{s}' {s}, so qpk could not compare its archive in {s}\n", .{ dep.name, missing_release, manifest.LOCK_FILE });
                    compared.archive_unread = true;
                };
                if (options.locked_tag) |lt| resolved_tag = try allocator.dupe(u8, lt);
                if (options.locked_archive_name) |lan| resolved_archive_name = try allocator.dupe(u8, lan);
                resolved_archive_kind = options.locked_archive_kind;
                if (options.locked_archive_sha256) |la| resolved_archive_sha256 = try allocator.dupe(u8, la);
            }
        },
        .hf => {
            const repo = dep.repo orelse return FetchError.MissingSourceField;
            const rev = eff_commit orelse return FetchError.UnboundEdge;
            if (!manifest.isSafeRelPath(repo) or !manifest.isFullCommitSha(rev)) {
                return FetchError.MissingSourceField;
            }
            const hf_base = std.mem.trimEnd(u8, options.hf_api_base, "/");

            // Resumable per-pack partial directory at `options.hf_partial_dir` (fixed outside
            // transaction slots in `installTransactional`, or `<store_root>/.partial` for standalone).
            // Never deleted on start or network error so interrupted multi-GiB downloads
            // skip already-verified files and resume `.part` files via `curl -C -`.
            const owned_partial_parent: ?[]u8 = if (options.hf_partial_dir == null)
                try store.storeSubPath(allocator, store_root, ".partial")
            else
                null;
            defer if (owned_partial_parent) |p| allocator.free(p);
            const partial_parent: []const u8 = options.hf_partial_dir orelse owned_partial_parent.?;

            const repo_tag = computeHfRepoTag(repo, dep.subdir);
            const partial_key = try computeHfPartialKey(allocator, repo, rev, dep.subdir, dep.files.items, dep.pinned_files.items);
            const hf_name = try std.fmt.allocPrint(allocator, "hf-{s}-{s}", .{ repo_tag, partial_key });
            defer allocator.free(hf_name);
            const partial_dir = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ partial_parent, hf_name });
            defer allocator.free(partial_dir);
            {
                var partial_parent_dir = fsopen.ensureDirLeafNoFollow(allocator, partial_parent) catch |err| return hashMapFsErr(err);
                defer partial_parent_dir.close();
                var partial_dir_handle = fsopen.makeDirBeneath(allocator, partial_parent_dir.fd, hf_name, .{
                    .source = .project,
                    .max_bytes = 0,
                }) catch |err| return hashMapFsErr(err);
                defer partial_dir_handle.close();
                {
                    var tree_d = fsopen.makeDirBeneath(allocator, partial_dir_handle.fd, "tree", .{
                        .source = .project,
                        .max_bytes = 0,
                    }) catch |err| return hashMapFsErr(err);
                    tree_d.close();
                    var parts_d = fsopen.makeDirBeneath(allocator, partial_dir_handle.fd, "parts", .{
                        .source = .project,
                        .max_bytes = 0,
                    }) catch |err| return hashMapFsErr(err);
                    parts_d.close();
                }

                const subdir_prefix = if (dep.subdir) |sd|
                    try std.fmt.allocPrint(allocator, "{s}/", .{sd})
                else
                    null;
                defer if (subdir_prefix) |sp| allocator.free(sp);

                var need_main_tree = (dep.pinned_files.items.len == 0);
                if (!need_main_tree) {
                    for (dep.pinned_files.items) |pf| {
                        if (pf.source_repo == null) {
                            need_main_tree = true;
                            break;
                        }
                    }
                }

                var hf_paths: one_tree.PathSet = .init(allocator);
                defer hf_paths.deinit();
                var list: HfFileList = .{};
                defer list.deinit(allocator);
                var downloads: std.ArrayListUnmanaged(HfDownload) = .empty;
                defer {
                    for (downloads.items) |d| allocator.free(d.url);
                    downloads.deinit(allocator);
                }
                if (dep.pinned_files.items.len > 0) {
                    var tree_map: std.StringHashMapUnmanaged(HfTreeItem) = .empty;
                    defer tree_map.deinit(allocator);

                    if (need_main_tree) {
                        list = try fetchHfFileList(allocator, io, hf_base, repo, rev, options.tool_env);

                        for (list.items.items) |item| {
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

                            // Defer strict LFS metadata check until we know the file is in `pinned_files`
                            // so unrelated unpinned files in the upstream repo do not affect pinned fetches.
                            var is_pinned = false;
                            for (dep.pinned_files.items) |pf| {
                                if (pf.source_repo == null and std.mem.eql(u8, pf.dest, rel_dest)) {
                                    is_pinned = true;
                                    break;
                                }
                            }
                            if (!is_pinned) continue;

                            const info = try extractHfTreeItem(dep.name, rel_dest, fpath, item.object);
                            try tree_map.put(allocator, rel_dest, info);
                        }
                    }

                    // Pre-validate that every pinned main-repo file exists in the tree and that any LFS
                    // oid matches the manifest SHA-256 BEFORE downloading multi-GiB weights.
                    for (dep.pinned_files.items) |pf| {
                        try hf_paths.add(pf.dest);
                        if (pf.source_repo != null) continue;
                        const entry = tree_map.get(pf.dest) orelse {
                            std.debug.print("qpk: pinned Hugging Face file '{s}' not found in '{s}@{s}' for '{s}'\n", .{ pf.dest, repo, rev, dep.name });
                            return FetchError.IoFailed;
                        };
                        if (entry.lfs_oid) |oid| {
                            if (!std.ascii.eqlIgnoreCase(oid, &pf.sha256)) {
                                std.debug.print("qpk: Hugging Face LFS oid mismatch for '{s}' ({s}): manifest pins {s}, commit has {s}\n", .{ dep.name, pf.dest, pf.sha256, oid });
                                return FetchError.HashMismatch;
                            }
                        }
                    }

                    try downloads.ensureTotalCapacity(allocator, dep.pinned_files.items.len);
                    for (dep.pinned_files.items) |*pf| {
                        if (pf.source_repo) |sr| {
                            const srev = pf.source_rev orelse return FetchError.MissingSourceField;
                            downloads.appendAssumeCapacity(.{
                                .dest = pf.dest,
                                .url = try hfFileUrlAlloc(allocator, hf_base, sr, srev, pf.source_path orelse pf.dest),
                                .sha256 = &pf.sha256,
                                .expected_size = null,
                                .max_filesize = HF_EXTRA_FILE_MAX_BYTES,
                            });
                        } else {
                            const entry = tree_map.get(pf.dest).?;
                            downloads.appendAssumeCapacity(.{
                                .dest = pf.dest,
                                .url = try hfFileUrlAlloc(allocator, hf_base, repo, rev, entry.fpath),
                                .sha256 = &pf.sha256,
                                .expected_size = entry.max_filesize,
                                .max_filesize = entry.max_filesize,
                            });
                        }
                    }
                } else {
                    // Query Hugging Face recursive tree API for the file list at the immutable commit `rev`.
                    list = try fetchHfFileList(allocator, io, hf_base, repo, rev, options.tool_env);
                    try downloads.ensureTotalCapacity(allocator, list.items.items.len);

                    var matched_files: usize = 0;
                    for (list.items.items) |item| {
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
                        try hf_paths.add(rel_dest);

                        const info = try extractHfTreeItem(dep.name, rel_dest, fpath, item.object);
                        downloads.appendAssumeCapacity(.{
                            .dest = rel_dest,
                            .url = try hfFileUrlAlloc(allocator, hf_base, repo, rev, info.fpath),
                            .sha256 = info.lfs_oid,
                            .expected_size = info.max_filesize,
                            .max_filesize = info.max_filesize,
                        });
                    }
                    if (matched_files == 0) {
                        return if (dep.subdir != null) takeFailed(dep, FetchError.SubdirNotFound) else FetchError.IoFailed;
                    }
                }

                const partial_tree = try std.fmt.allocPrint(allocator, "{s}/tree", .{partial_dir});
                defer allocator.free(partial_tree);
                for (downloads.items) |d| {
                    if (!scanner.isUnsafeWeightExt(d.dest)) continue;
                    std.debug.print("qpk: refused '{s}' before the download: '{s}' is a model format that can run code; use .safetensors or .gguf\n", .{ dep.name, d.dest });
                    return FetchError.SecurityScanFailed;
                }
                // The weights come last, so that a refused package does not cost their download. They are
                // scanned before the move below: a refusal keeps the files for a second try.
                for ([_]bool{ false, true }) |weights| {
                    for (downloads.items) |d| {
                        if (scanner.isWeightFile(d.dest) != weights) continue;
                        try downloadHfFileResumable(allocator, io, dep.name, partial_dir, partial_dir_handle.fd, d.dest, d.url, d.sha256, d.expected_size, d.max_filesize, options.tool_env, options.lock_fd);
                    }
                    try scanPackage(allocator, partial_tree, dep.name, &.{}, null);
                }
                try one_tree.checkUnpacked(allocator, partial_tree, .files, hf_paths.count());

                // Atomically move verified `tree/` out of the partial dir into `install_rel`
                // (O(1) same-filesystem rename via no-follow `partial_dir_handle.fd`),
                // then sweep this and any older abandoned partials for `(repo, subdir)`.
                try movePartialTreeToInstall(allocator, partial_dir_handle.fd, install_rel);
                try sweepStaleHfPartialsForRepo(allocator, partial_parent_dir.fd, &repo_tag);
            }
            pruneEmptyDir(allocator, partial_parent);

            resolved_commit = try lowerHexAlloc(allocator, rev);
            resolved = try depNormalizedLocationAlloc(allocator, dep);
        },
    };

    // Invariant I1 point (b): strip any git metadata at any depth BEFORE scan and hash.
    if (!cloned_from_src_store) {
        try admitTree(allocator, install_rel);
    }
    const real_install = try realpathAlloc(allocator, install_rel);
    defer allocator.free(real_install);
    try checkNoEscapingSymlinksRec(allocator, install_rel, real_install, 0);
    // Stays empty for a ready-built archive, which holds programs on purpose and has its own checks.
    var last_scan: scanner.ScanReport = .init(allocator);
    defer last_scan.deinit();
    var warnings_shown: usize = 0;
    if (!cloned_from_src_store and !skip_build_prebuilt) {
        try scanPackage(allocator, install_rel, dep.name, &.{}, &last_scan);
    }

    // Verify SHA-256 BEFORE executing any `build_cmd` or wiring `.dylib`/`.so` plugins!
    // URL downloads have already been checked against their raw bytes.
    const pre_digest = computed_pre_digest orelse try sha256Path(allocator, install_rel);
    // Before the build: a commit that only the digest could confirm runs nothing.
    if (options.compare_lock) |compared| if (options.compare_source_sha256) |*locked| if (!std.mem.eql(u8, locked, &pre_digest)) {
        if (try fitsUnderOtherUmask(allocator, install_rel, locked)) {
            try compared.other_umask.append(compared.allocator, pre_digest);
        } else if (options.compare_unconfirmed) return refuseLockedCommit(dep.name, eff_commit orelse "", .other_files);
    };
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
            if (fetched_from_release) {
                std.debug.print(
                    "qpk: SHA-256 mismatch for '{s}': expected {s}, got {s}; if an older qpk wrote this sha256, run {f} or {f} and use the new value\n",
                    .{ dep.name, expected, pre_digest, process_scope.here(&.{.{ .id = .lock }}), process_scope.here(&.{.{ .id = .update, .args = &.{dep.name} }}) },
                );
            } else {
                std.debug.print("qpk: SHA-256 mismatch for '{s}': expected {s}, got {s}\n", .{ dep.name, expected, pre_digest });
            }
            return FetchError.HashMismatch;
        }
    }

    // Apply deterministic dependency patches (`.patch` unified diffs or `replace:` file overlays)
    // BEFORE adapter synthesis and build. Each patch file is paranoid-scanned BEFORE
    // applying, and the patched directory is re-scanned AFTER applying.
    var applied_patches: std.ArrayListUnmanaged(manifest.LockedPatch) = .empty;
    errdefer {
        for (applied_patches.items) |*lp| lp.deinit(allocator);
        applied_patches.deinit(allocator);
    }
    if (dep.patches.items.len > 0) {
        for (dep.patches.items) |*pref| {
            var psrc = patchsrc.readDeclared(allocator, dep, pref.path, patchsrc.MAX_PATCH_BYTES, options.declared_by_package) catch |err| return switch (err) {
                patchsrc.Error.OutOfMemory => FetchError.OutOfMemory,
                patchsrc.Error.PathEscape, patchsrc.Error.NotRegular => FetchError.PathEscape,
                else => FetchError.PatchFailed,
            };
            defer psrc.deinit(allocator);
            // The verified `store/src/<prepared_sha256>` tree already has the patches.
            if (!cloned_prepared_tree) patcher.applyPatchBytes(allocator, io, install_rel, pref, psrc.bytes, dep.name) catch |err| switch (err) {
                patcher.PatchError.OutOfMemory => return FetchError.OutOfMemory,
                patcher.PatchError.PatchTargetEscape => return FetchError.PathEscape,
                patcher.PatchError.PatchSecurityScanFailed => return FetchError.SecurityScanFailed,
                else => return FetchError.PatchFailed,
            };
            const p_path_dup = try allocator.dupe(u8, pref.path);
            errdefer allocator.free(p_path_dup);
            const p_sha_dup = try allocator.dupe(u8, &psrc.sha256);
            errdefer allocator.free(p_sha_dup);
            try applied_patches.append(allocator, .{ .path = p_path_dup, .sha256 = p_sha_dup });
        }
        // Re-run paranoid scan on the patched dependency directory!
        if (!cloned_prepared_tree) try scanPackage(allocator, install_rel, dep.name, &.{}, &last_scan);
    }

    // Package Adapter Layer (Tier 1 native -> Tier 2 explicit overlay/recipe -> Tier 3 auto-detection).
    // Runs AFTER paranoid security scan and pre-build SHA-256 verification; the post-adapter
    // paranoid security scan runs below before any build. License policy checks run only in
    // `qpk licenses` and `qpk publish`.
    var loaded_recipe_overlay: ?adapter.AdapterOverlay = null;
    defer if (loaded_recipe_overlay) |*ov| ov.deinit(allocator);
    const overlay_ptr: ?*const adapter.AdapterOverlay = switch (dep.effectiveAdapter()) {
        .none => null,
        .overlay => |ov| ov,
        .recipe_path => |overlay_path| blk_rec: {
            // `dep_manifest.checkDeclaredByPackage` has refused a missing file with a message.
            if (options.declared_by_package) return FetchError.InvalidTransitiveManifest;
            loaded_recipe_overlay = try loadProjectAdapter(allocator, fsopen.CWD, overlay_path);
            break :blk_rec &loaded_recipe_overlay.?;
        },
    };
    var adapted_opt: ?adapter.AdaptedPackage = null;
    defer if (adapted_opt) |*ad| ad.deinit(allocator);
    var wrote_adapter_files = false;
    var resolved_adapter: ?[]const u8 = null;

    if (cloned_prepared_tree) {
        if (!options.declared_by_package) {
            var package_dir = store.Dir.openPath(allocator, install_rel) catch |err| return hashMapErr(err);
            defer package_dir.close();
            try refuseChangedShim(allocator, fsopen.CWD, "qpk: ", dep, package_dir.fd);
        }
        resolved_adapter = options.lockedAdapter();
    } else if (closure_subdir) |sub| {
        adapted_opt = try writeClosureManifest(allocator, io, install_rel, sub, release_package_name, dep);
        wrote_adapter_files = true;
        resolved_adapter = adapted_opt.?.kind.asString();
    } else {
        adapted_opt = adapter.detectAndSynthesize(
            allocator,
            io,
            install_rel,
            dep.name,
            dep.kind,
            overlay_ptr,
        ) catch |err| switch (err) {
            error.OutOfMemory => return FetchError.OutOfMemory,
            error.PathEscape => return FetchError.PathEscape,
            else => return FetchError.InvalidAdapter,
        };
        const adapted = &adapted_opt.?;

        // If the overlay specifies a local ABI shim file, read it through `patchsrc` (`.field`,
        // no-follow at every segment), refuse git metadata segments, write the opened bytes, and
        // paranoid-scan the copy.
        if (adapted.shim) |shim_src| {
            if (manifest.hasGitMetadataSegment(shim_src)) {
                std.debug.print("qpk: refusing adapter shim '{s}' for '{s}': git metadata path is not allowed\n", .{ shim_src, dep.name });
                return FetchError.GitMetadataPath;
            }
            var shim_res = patchsrc.readDeclared(allocator, dep, shim_src, patchsrc.MAX_SHIM_BYTES, options.declared_by_package) catch |err| return switch (err) {
                patchsrc.Error.OutOfMemory => FetchError.OutOfMemory,
                patchsrc.Error.NotFound, patchsrc.Error.InvalidPatchPath => FetchError.InvalidAdapter,
                patchsrc.Error.PathEscape, patchsrc.Error.NotRegular => FetchError.PathEscape,
                else => FetchError.IoFailed,
            };
            defer shim_res.deinit(allocator);

            const shim_base = std.fs.path.basename(shim_src);
            if (!manifest.isSafeName(shim_base)) return FetchError.InvalidAdapter;
            const shim_dir = try std.fmt.allocPrint(allocator, "{s}/" ++ SHIM_DIR, .{install_rel});
            defer allocator.free(shim_dir);
            cwd.createDirPath(io, shim_dir) catch |err| return ioErr(err);
            var shim_dir_h = fsopen.openDir(allocator, fsopen.CWD, shim_dir, .{ .source = .typed, .max_bytes = 0 }) catch |err| return hashMapFsErr(err);
            defer shim_dir_h.close();
            fsopen.replaceFile(allocator, shim_dir_h.fd, shim_base, shim_res.bytes, .{ .source = .project, .max_bytes = 0 }) catch |err| return hashMapFsErr(err);
            // The scan of the whole package below finds its warnings.
            try scanPackage(allocator, shim_dir, dep.name, &.{}, null);
            wrote_adapter_files = true;
        }

        if (adapted.kind != .native_quickpack) {
            adapter.writeAdaptedManifest(allocator, io, install_rel, adapted) catch |err| return if (err == error.ManifestNotReadBack) FetchError.InvalidAdapter else ioErr(err);
            wrote_adapter_files = true;
            resolved_adapter = adapted.kind.asString();
        }
    }

    // Load effective package manifest (synthesized adapter manifest when adapted, else native `quickpack.yaml`).
    var native_pkg_manifest: ?manifest.Manifest = blk_pm: {
        if (adapted_opt) |*ad| {
            if (ad.manifest != null) break :blk_pm null;
        }
        const loaded = if (cloned_prepared_tree and options.locked_entry != null)
            dep_manifest.installedManifestAt(allocator, install_rel, options.locked_entry.?)
        else
            dep_manifest.sourceManifestAt(allocator, install_rel);
        break :blk_pm loaded catch |err| {
            if (err == error.OutOfMemory) return FetchError.OutOfMemory;
            std.debug.print("qpk: cannot read {s} of '{s}' ({s})\n", .{ manifest.MANIFEST_FILE, options.build_name orelse dep.name, @errorName(err) });
            return if (err == error.PathEscape) FetchError.PathEscape else FetchError.InvalidTransitiveManifest;
        };
    };
    defer if (native_pkg_manifest) |*pm| pm.deinit();
    const effective_pkg_manifest: ?*const manifest.Manifest = if (adapted_opt != null and adapted_opt.?.manifest != null)
        &adapted_opt.?.manifest.?
    else if (native_pkg_manifest) |*nm|
        nm
    else
        null;

    if (effective_pkg_manifest) |pm| {
        facts.internal = !pm.standalone;
        if (mayServe(facts, need) == .not_standalone) return refuseInternal(pm.name);
    }
    if (options.facts) |out| out.* = facts;

    // For non-git sources (`hf`, `url`, `path`), a declared `dep.version` range stays a
    // post-fetch check on the package's declared manifest version (M26). It can only refuse.
    if (dep.version) |ver_range| {
        if (dep.source != .github and dep.source != .git) {
            const declared_ver: ?[]const u8 = if (effective_pkg_manifest) |pm|
                (if (pm.version) |ver| (if (semver.Version.parse(ver)) |_| ver else |_| null) else null)
            else
                null;
            const got_ver = declared_ver orelse {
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

    if (dep.kind == .backend) {
        try validateBackendEntrypoint(allocator, dep, effective_pkg_manifest, active_endpoint, options.target_triple.os);
    }

    if (wrote_adapter_files) {
        // The scan after the fetch covers the untouched download; this one covers what qpk wrote since.
        try checkNoEscapingSymlinksRec(allocator, install_rel, real_install, 0);
        try scanPackage(allocator, install_rel, dep.name, &.{}, &last_scan);
    }

    // Another dependency can want the same package built, and only the finished walk knows if the user named it.
    // So the walk decides at its end about `source_only`, and about a build that only makes commands.
    var build_dep = dep.*;
    if (options.pending_builds != null) build_dep.source_only = false;
    var build_input: manifest.BuildResolveInput = .{
        .mode = .install,
        .dep = &build_dep,
        .pkg = effective_pkg_manifest,
        .endpoint = active_endpoint,
        .target_os = options.target_triple.os,
    };
    const build_without_commands = manifest.resolveBuildCommand(build_input);
    build_input.links_commands = options.user_scope;
    const effective_build = manifest.resolveBuildCommand(build_input);
    const builds_only_commands = effective_build != null and build_without_commands == null;
    if (options.facts) |out| out.builds_only_commands = builds_only_commands;
    const build_can_drop = dep.source_only or (builds_only_commands and options.declared_by_package);
    if (identity_opt == null) {
        identity_opt = if (cloned_prepared_tree)
            (try LockIdentity.ofLockEntry(allocator, &options)) orelse return FetchError.StoreMiss
        else
            try LockIdentity.ofSourceTree(
                allocator,
                install_rel,
                pre_digest,
                wrote_adapter_files or applied_patches.items.len > 0,
                resolved_adapter,
            );
    }
    const prepared = identity_opt.?.prepared();
    if (options.expected_fingerprint != null and !options.declared_by_package) {
        // The same source with the locked settings and patches: only the shim can make other files.
        // Say it before the build, which would ask for an approval of these files.
        const other_files = if (options.locked_prepared_sha256) |*locked| !std.mem.eql(u8, locked, &prepared) else false;
        const same_source = if (options.locked_source_sha256) |*locked| std.mem.eql(u8, locked, &pre_digest) else false;
        if (other_files and same_source) if (adapted_opt) |*ad| if (ad.shim) |shim| {
            // Another qpk can also write other files for the same adapter, so this does not blame the shim alone.
            std.debug.print(
                "qpk: the adapter of '{s}', or its shim '{s}', does not give the files that {s} has; if you changed one of them, run {f}\n",
                .{ dep.name, shim, manifest.LOCK_FILE, process_scope.here(&.{.{ .id = .install }}) },
            );
            return FetchError.HashMismatch;
        };
    }

    // Shared-store source publish/reuse (#1272): ensure `store/src/<prepared>` holds the
    // verified prepared tree. On hit for a non-built package, swap in a CoW clone from
    // `store/src/<prepared>` so disk extents are shared across projects.
    if (options.global_store) |gs| {
        if (!cloned_from_src_store and !skip_build_prebuilt) {
            const src_tmp = try makeUniqueStagingDirIn(allocator, io, staging_parent, "ssrc", dep.name);
            defer allocator.free(src_tmp);
            var keep_src_tmp = false;
            defer if (!keep_src_tmp) fsopen.deleteRelTreeBestEffort(allocator, src_tmp);
            var src_tmp_dir = store.Dir.openPath(allocator, src_tmp) catch |err| return hashMapErr(err);
            defer src_tmp_dir.close();
            const origin = originOf(dep, &pre_digest, resolved_adapter);
            const has_origin = if (origin) |*o| try gs.srcOrigin(&prepared, o) == .same else true;
            // This install has fetched the source, so it can store the tree with its record.
            const src_lookup: global_store.LookupOutcome = if (has_origin)
                gs.cloneOrDropDamaged(.src, &prepared, &prepared, src_tmp_dir.fd, options.store_name orelse dep.name, options.offline) catch |err| return mapGlobalStoreErr(err)
            else
                .miss;
            switch (src_lookup) {
                .hit => |h| {
                    if (options.clone_mode_reported) |slot| {
                        if (slot.* == null) slot.* = h.clone_mode;
                    }
                    try replaceDirFromStaging(allocator, src_tmp, install_rel);
                    keep_src_tmp = true;
                },
                .miss => {
                    var prep_dir = store.Dir.openPath(allocator, install_rel) catch |err| return hashMapErr(err);
                    defer prep_dir.close();
                    const pub_out = gs.tryPublishSrc(&prepared, prep_dir.fd, options.store_name orelse dep.name, if (origin) |*o| o else null) catch |err| return mapGlobalStoreErr(err);
                    switch (pub_out) {
                        .published => {},
                        .blocked => |sb| {
                            std.debug.print(
                                "qpk: note: skipped shared-store source cache write for '{s}' ({s}); continuing with verified project install\n",
                                .{ dep.name, if (sb == .read_only) "read-only store" else "no space left on device" },
                            );
                        },
                    }
                },
            }
        }
    }

    // B1-r (#1784 PR B + #1641 D3): single condition independent of fetch path (no matching
    // prebuilt asset, cold `--offline` `store/src` clone, `QPK_GITHUB_API_URL=off` git clone,
    // or untrusted publisher fallback): whenever a `.prebuilt`-policy lock entry materializes
    // as source (`!skip_build_prebuilt`) during an install/frozen replay and its manifest
    // declares `source_only` dependencies omitted from a ready-built lock (`skipsSourceOnlyChild`),
    // refuse cleanly BEFORE running any build script or approval prompt.
    if (!skip_build_prebuilt and (!options.allow_resolution or options.run_builds)) {
        if (effective_pkg_manifest) |pm| {
            var missing_so: std.ArrayListUnmanaged([]const u8) = .empty;
            defer missing_so.deinit(allocator);
            for (pm.deps.items) |*cd| {
                if (cd.optional or !cd.matchesEndpoint(active_endpoint)) continue;
                if (skipsSourceOnlyChild(resolved_archive_kind, resolved_archive_sha256 != null, cd)) {
                    try missing_so.append(allocator, cd.name);
                }
            }
            if (missing_so.items.len > 0) {
                const eff_host = effectivePrebuiltHost(options, dep.kind);
                const slot_name = options.store_name orelse dep.name;
                const api_base = release_fetch.resolveGithubApiBase(options.github_api_url) catch |err| return mapReleaseFetchErr(err);
                if (options.offline or api_base == null) {
                    std.debug.print(
                        "qpk: '{s}' cannot use a ready-built release asset for {s}/{s} while offline or with the GitHub Releases API disabled (an online install fetches the ready-built asset), and building it from source requires source_only dependencies (",
                        .{ slot_name, eff_host.os, eff_host.arch },
                    );
                } else {
                    std.debug.print(
                        "qpk: '{s}' has no ready-built release asset available for {s}/{s}, and building it from source requires source_only dependencies (",
                        .{ slot_name, eff_host.os, eff_host.arch },
                    );
                }
                for (missing_so.items, 0..) |mname, mi| {
                    if (mi > 0) std.debug.print(", ", .{});
                    std.debug.print("{s}", .{mname});
                }
                std.debug.print(
                    ") omitted from a ready-built lock; run {f} or {f} to lock and build from source\n",
                    .{ process_scope.invocation().with(.from_source).textOf(&.{.{ .id = .lock }}), process_scope.invocation().with(.from_source).textOf(&.{.{ .id = .update, .args = &.{slot_name} }}) },
                );
                return FetchError.LockFlagConflict;
            }
        }
    }

    const effective_section_mode: manifest.BuildMode = if (options.section_build_mode == .build or options.run_builds) .build else .no_build;
    const derived_built = manifest.deriveEntryBuilt(effective_section_mode, effective_build != null, false);
    if (options.pending_builds == null and options.expected_fingerprint != null) {
        if (options.locked_built) |lb| try checkLockedBuilt(&options, options.store_name orelse dep.name, lb, derived_built);
    }

    if (effective_build == null and !skip_build_prebuilt) {
        const slot_name = options.build_name orelse options.store_name orelse dep.name;
        const asked = if (options.request) |request|
            std.mem.eql(u8, request.name, slot_name)
        else
            options.run_builds and options.explicit_allow_builds;
        // An install runs the `scripts.build` only of a package with `bin:`. The user asked for builds, so say it.
        const own_build = if (effective_pkg_manifest) |pm| (if (pm.build_script) |*bs| bs.resolveForOs(options.target_triple.os) else null) else null;
        if (asked) if (own_build) |bcmd| {
            std.debug.print(
                "qpk: note: '{s}' has no build that an install can run, so nothing was built; to build it, run `{f}` in its installed folder\n",
                .{ slot_name, bcmd },
            );
        };
    }
    if (effective_build != null) {
        if (skip_build_prebuilt and options.run_builds and !dep.hasDefaultBackendBuild()) {
            const package_build = manifest.resolveBuildCommand(.{
                .mode = .install,
                .pkg = effective_pkg_manifest,
                .endpoint = active_endpoint,
                .target_os = options.target_triple.os,
                .links_commands = options.user_scope,
            });
            // Both are views, so they are equal only if the package's own command is the one in use.
            if (!std.meta.eql(package_build, effective_build)) std.debug.print(
                "qpk: {s}: its build: does not run, because the release has a ready-built archive; to build it from source, run {f}\n",
                .{ dep.name, process_scope.invocation().with(.from_source).textOf(&.{.{ .id = .lock }}) },
            );
        }
        if (!options.run_builds and !build_can_drop and !skip_build_prebuilt and options.report_skipped_builds and options.request == null) {
            std.debug.print("qpk: note: skipped build for '{s}' (--no-build); run {f} to build\n", .{ dep.name, process_scope.here(&.{.{ .id = .install }}) });
        }
    }

    if (options.stage_receipt) |rec| {
        const slot_name = options.store_name orelse dep.name;
        if (skip_build_prebuilt and prebuilt_asset_name != null and prebuilt_asset_sha256 != null) {
            const pb_sha = prebuilt_asset_sha256.?;
            const pb_tree = prebuilt_tree_digest orelse try sha256Path(allocator, install_rel);
            try rec.upsertPrebuilt(dep.kind, slot_name, pb_sha, prepared, pb_tree, prebuilt_asset_name.?, pb_sha);
        } else rec.remove(dep.kind, slot_name);
    }

    const id = manifest.slotKeyDigest(base_id, resolved_commit);
    const build: ?PackageBuild = if (effective_build != null and !skip_build_prebuilt) .{
        .dep = dep,
        .name = options.build_name orelse options.store_name orelse dep.name,
        .store_name = options.store_name orelse dep.name,
        .tree = install_rel,
        .command = effective_build.?,
        .pkg = effective_pkg_manifest,
        .overlay = overlay_ptr,
        .is_adapted = (adapted_opt != null and adapted_opt.?.manifest != null) or (cloned_prepared_tree and resolved_adapter != null),
        .source = pre_digest,
        .prepared = prepared,
        .id = id,
        .patches = applied_patches.items,
        .warnings_shown = &warnings_shown,
    } else null;
    // A question, or the scan after the build, says how many warnings there are.
    const says_it_later = build != null and !build_can_drop and if (options.request) |request| build.?.isAskedBy(request) else options.run_builds;
    if (!says_it_later) {
        last_scan.printWarningCount(dep.name);
        warnings_shown = last_scan.warning_count;
    }
    if (build) |*b| {
        if (options.pending_builds) |pending| {
            try pending.put(allocator, b);
        } else {
            var key_machine: approval.Machine = .{};
            defer key_machine.deinit(allocator);
            const token = try b.keyAlloc(allocator, active_endpoint, &options, &.{}, &key_machine);
            if (options.request) |request| {
                try b.recordRequest(allocator, &options, request, &token);
            } else if (options.enforce_approval and options.run_builds) {
                const asked = try b.toApprove(allocator, &options, &token);
                defer asked.deinit(allocator);
                try requirePermits(allocator, io, &options, &.{asked});
            }
            try runPackageBuild(allocator, io, b, active_endpoint, &options, token, &key_machine, "", &.{});
        }
    }
    if (dep.kind == .backend) {
        try validateBackendLibraries(allocator, install_rel, dep, effective_pkg_manifest, active_endpoint, options.target_triple.os);
    }

    // Lock v5 (#1272): portable `quickpack.lock` records `prepared_sha256` (never post-build
    // output hashes). In-memory `entry.sha256` mirrors `prepared_sha256` for compatibility.
    var pins = try identity_opt.?.pinsAlloc(allocator);
    errdefer pins.deinit(allocator);
    const name_dup = try allocator.dupe(u8, options.store_name orelse dep.name);
    errdefer allocator.free(name_dup);
    const subdir_dup = if (dep.subdir) |sd| try allocator.dupe(u8, sd) else null;
    errdefer if (subdir_dup) |sd| allocator.free(sd);

    // Commit staged tree into `final_install_rel` only after all verification, builds, and
    // allocations have succeeded (#53). Flat `plugins/` and `backends/` copies are owned
    // solely by the transactional path (`runtimeLibrariesEntries` on private `stage/` +
    // `activation.Generation.publish`), so standalone installs never mutate live flat dirs.
    const commit_outcome = try commitStagedInstall(allocator, install_rel, final_install_rel);
    if (commit_outcome == .moved) {
        keep_staged_dir = true;
    }

    return pins.into(.{
        .name = name_dup,
        .kind = dep.kind,
        .source = dep.source,
        .resolved = resolved.?,
        .subdir = subdir_dup,
        .base_identity_sha256 = base_id,
        .commit = resolved_commit,
        .tag = resolved_tag,
        .archive_name = resolved_archive_name,
        .archive_kind = resolved_archive_kind,
        .archive_sha256 = resolved_archive_sha256,
        .patches = applied_patches,
        .limits = dep.archive_limits,
        .sha256 = pins.sha256,
        .built = derived_built,
    });
}

/// The lock says of each package whether it is built here. Another answer means that the lock is old.
fn checkLockedBuilt(options: *const InstallOptions, name: []const u8, locked: bool, now: bool) FetchError!void {
    if (locked == now) return;
    std.debug.print(
        "qpk: lockfile section '{s}' is out of date for '{s}' (built={}, expected built={}); run {f} to refresh {s}\n",
        .{ options.section_key orelse options.target_triple.backend, name, locked, now, process_scope.here(&.{.{ .id = .lock }}), manifest.LOCK_FILE },
    );
    return FetchError.ResolutionDrift;
}

/// A package that a build finds beside its own, at `place` in the build folder.
pub const BuildInput = struct {
    place: []const u8,
    /// The installed files of that package, or for `qpk publish` those of the commit.
    tree: []const u8,
    /// `qpk publish` stores no build, so it has no key.
    key: [64]u8 = @splat('0'),

    fn lessThan(_: void, a: BuildInput, b: BuildInput) bool {
        return std.mem.lessThan(u8, a.place, b.place);
    }
};

/// The build of one package whose files are fetched, checked and prepared. Everything is borrowed.
const PackageBuild = struct {
    dep: *const manifest.DepSpec,
    /// The name of the package in the build key and in messages.
    name: []const u8,
    /// Its name in the store that it is installed in.
    store_name: []const u8,
    /// The folder with the prepared files. The build replaces it.
    tree: []const u8,
    command: manifest.BuildCommandView,
    pkg: ?*const manifest.Manifest,
    overlay: ?*const adapter.AdapterOverlay,
    is_adapted: bool,
    source: [64]u8,
    prepared: [64]u8,
    /// The slot key of the package.
    id: [32]u8,
    patches: []const manifest.LockedPatch,
    /// How many warnings of the word search a question has shown.
    warnings_shown: *usize,

    /// Single build-key owner (#1271 + #1272 + #1274). `inputs` are sorted. A package without them keeps
    /// the key that it always had.
    fn keyAlloc(
        self: *const PackageBuild,
        allocator: Allocator,
        active_endpoint: []const u8,
        options: *const InstallOptions,
        inputs: []const BuildInput,
        machine: *approval.Machine,
    ) FetchError![64]u8 {
        if (options.machine) |source| {
            machine.* = source.forPackage(allocator, self.dep.kind, self.name) catch |err| return ioErr(err);
        }
        const sec_key = try sectionKeyAlloc(allocator, options);
        defer allocator.free(sec_key);
        const own = approval.digestCommand(options.build_path, self.name, self.command, &self.source, &self.prepared, &self.id, active_endpoint, sec_key, self.overlay, self.patches, machine);
        if (inputs.len == 0) return own;
        var hash = std.crypto.hash.sha2.Sha256.init(.{});
        manifest.hashField(&hash, "qpk-build-tree-v1");
        manifest.hashField(&hash, &own);
        for (inputs) |*input| {
            manifest.hashField(&hash, input.place);
            manifest.hashField(&hash, &input.key);
        }
        var raw: [32]u8 = undefined;
        hash.final(&raw);
        return std.fmt.bytesToHex(raw, .lower);
    }

    fn sectionKeyAlloc(allocator: Allocator, options: *const InstallOptions) FetchError![]u8 {
        if (options.section_key) |key| return allocator.dupe(u8, key);
        const t = options.target_triple;
        return manifest.formatSectionKeyAlloc(allocator, t.backend, t.os, t.arch);
    }

    fn promptInfo(self: *const PackageBuild, section_key: []const u8, warnings: []const u8) approval.PromptInfo {
        return .{
            .name = self.name,
            .section_key = section_key,
            .source_digest = &self.source,
            .command = self.command,
            .env = if (self.overlay) |ov| &ov.env else null,
            .warnings = warnings,
        };
    }

    /// Scans the files that the build gets, and returns what the question says about them.
    fn warningsAlloc(self: *const PackageBuild, allocator: Allocator, count: *usize) FetchError![]u8 {
        var scan: scanner.ScanReport = .init(allocator);
        defer scan.deinit();
        try scanPackage(allocator, self.tree, self.dep.name, &.{}, &scan);
        var text: std.Io.Writer.Allocating = .init(allocator);
        defer text.deinit();
        const command = try std.fmt.allocPrint(allocator, "{f}", .{self.command});
        defer allocator.free(command);
        scan.writeWarnings(&text.writer, self.tree, command) catch return FetchError.OutOfMemory;
        count.* = scan.warning_count;
        return text.toOwnedSlice();
    }

    fn isAskedBy(self: *const PackageBuild, request: *const approval.Request) bool {
        return request.include_transitive or std.mem.eql(u8, request.name, self.name);
    }

    /// For `qpk approve`: shows the build and notes its key, if the command asks for this package.
    fn recordRequest(self: *const PackageBuild, allocator: Allocator, options: *const InstallOptions, request: *approval.Request, token: *const [64]u8) FetchError!void {
        if (!self.isAskedBy(request)) return;
        const sec_key = try sectionKeyAlloc(allocator, options);
        defer allocator.free(sec_key);
        const warnings = try self.warningsAlloc(allocator, self.warnings_shown);
        defer allocator.free(warnings);
        try request.record(allocator, token.*);
        const text = try approval.describeAlloc(allocator, self.promptInfo(sec_key, warnings), token);
        defer allocator.free(text);
        std.debug.print("{s}", .{text});
    }

    /// Only a build without a permit is in the question, so only its files are scanned for it.
    fn toApprove(self: *const PackageBuild, allocator: Allocator, options: *const InstallOptions, token: *const [64]u8) FetchError!approval.Build {
        const sec_key = try sectionKeyAlloc(allocator, options);
        defer allocator.free(sec_key);
        const permitted = try hasPermit(allocator, options.home_env, token.*);
        const warnings = if (permitted) try allocator.dupe(u8, "") else try self.warningsAlloc(allocator, self.warnings_shown);
        defer allocator.free(warnings);
        return approval.Build.of(allocator, self.promptInfo(sec_key, warnings), token);
    }
};

/// Asks one question for all of `builds` that have no permit. Without a yes, it says how to approve them.
fn requirePermits(allocator: Allocator, io: std.Io, options: *const InstallOptions, builds: []const approval.Build) FetchError!void {
    const missing = approval.askForPermits(allocator, io, options.home_env, builds, options.prompt_approval) catch |err| {
        if (err != error.OutOfMemory) std.debug.print("qpk: cannot read or save the approvals of the builds ({t})\n", .{err});
        return ioErr(err);
    };
    if (missing == 0) return;
    if (options.approval.len > 0) {
        std.debug.print("qpk: run interactively on a TTY, or run:\n  {f}\n", .{process_scope.here(options.approval).bare()});
        // The remedy names only the packages of this command.
        if (missing > 1) std.debug.print("qpk: for the packages that the project already has, run {f} first\n", .{process_scope.here(&.{.{ .id = .approve }})});
    } else {
        std.debug.print("qpk: run interactively on a TTY, or run {f}\n", .{process_scope.here(&.{.{ .id = .approve }})});
    }
    return FetchError.BuildApprovalRequired;
}

/// Builds that a walk has found and not run, by slot key. They stay over a walk that starts again,
/// because that walk does not fetch the same files a second time.
pub const PendingBuilds = struct {
    map: std.AutoHashMapUnmanaged([32]u8, Entry) = .empty,

    const Entry = struct {
        dep: manifest.DepSpec,
        source: [64]u8,
        prepared: [64]u8,
        patches: std.ArrayListUnmanaged(manifest.LockedPatch),
        warnings_shown: usize,

        fn deinit(self: *Entry, a: Allocator) void {
            self.dep.deinit(a);
            for (self.patches.items) |*p| p.deinit(a);
            self.patches.deinit(a);
        }
    };

    fn put(self: *PendingBuilds, a: Allocator, build: *const PackageBuild) Allocator.Error!void {
        try self.map.ensureUnusedCapacity(a, 1);
        var dep = try build.dep.clone(a);
        errdefer dep.deinit(a);
        var patches: std.ArrayListUnmanaged(manifest.LockedPatch) = .empty;
        errdefer {
            for (patches.items) |*p| p.deinit(a);
            patches.deinit(a);
        }
        try patches.ensureTotalCapacity(a, build.patches.len);
        for (build.patches) |*p| {
            const path = try a.dupe(u8, p.path);
            errdefer a.free(path);
            patches.appendAssumeCapacity(.{ .path = path, .sha256 = try a.dupe(u8, p.sha256) });
        }
        if (self.map.fetchRemove(build.id)) |old| {
            var value = old.value;
            value.deinit(a);
        }
        self.map.putAssumeCapacity(build.id, .{
            .dep = dep,
            .source = build.source,
            .prepared = build.prepared,
            .patches = patches,
            .warnings_shown = build.warnings_shown.*,
        });
    }

    fn deinit(self: *PendingBuilds, a: Allocator) void {
        var it = self.map.valueIterator();
        while (it.next()) |entry| entry.deinit(a);
        self.map.deinit(a);
    }
};

/// Puts the package at `own_place` and every input at its place into the empty folder `root`, as they
/// lie in a project. Two packages at one place, or one inside another, are refused.
pub fn layOutBuild(allocator: Allocator, root: []const u8, name: []const u8, tree: []const u8, own_place: []const u8, inputs: []const BuildInput) FetchError!void {
    for (inputs, 0..) |*input, i| {
        const clash: ?[]const u8 = if (own_place.len > 0 and (isSameOrInside(own_place, input.place) or isSameOrInside(input.place, own_place)))
            own_place
        else for (inputs[0..i]) |*other| {
            if (isSameOrInside(other.place, input.place) or isSameOrInside(input.place, other.place)) break other.place;
        } else null;
        if (clash) |place| {
            if (std.mem.eql(u8, place, input.place))
                std.debug.print("qpk: cannot build '{s}': it needs two different packages with the name '{s}', and both would lie in '{s}'\n", .{ name, std.fs.path.basename(place), place })
            else
                std.debug.print("qpk: cannot build '{s}': it needs one package in '{s}' and one in '{s}', and one of these folders holds the other\n", .{ name, place, input.place });
            return FetchError.DuplicateDependency;
        }
    }
    try cloneTreeTo(allocator, tree, root, own_place);
    for (inputs) |*input| {
        const dst = try childPath(allocator, root, input.place);
        defer allocator.free(dst);
        if (statKindNoFollow(allocator, dst) != null) {
            std.debug.print("qpk: cannot build '{s}': it has its own folder '{s}', where the build needs another package\n", .{ name, input.place });
            return FetchError.DuplicateDependency;
        }
        try cloneTreeTo(allocator, input.tree, root, input.place);
    }
}

/// Copies `tree` into `root`, to the new folder `place` if it has a name.
fn cloneTreeTo(allocator: Allocator, tree: []const u8, root: []const u8, place: []const u8) FetchError!void {
    var from = store.Dir.openPath(allocator, tree) catch |err| return hashMapErr(err);
    defer from.close();
    var top = store.Dir.openPath(allocator, root) catch |err| return hashMapErr(err);
    defer top.close();
    var inner: ?fsopen.Dir = if (place.len == 0) null else fsopen.makeDirBeneath(allocator, top.fd, place, .{
        .source = .project,
        .max_bytes = 0,
    }) catch |err| return hashMapFsErr(err);
    defer if (inner) |*dir| dir.close();
    const to = if (inner) |dir| dir.fd else top.fd;
    _ = fsopen.cloneOrCopyTreeAt(allocator, from.fd, to, .{ .preserve_relative_symlinks = true }) catch |err| return hashMapFsErr(err);
}

/// Takes the build `token` from the shared store, or runs it, and replaces `build.tree` with the result.
/// `own_place` and `inputs` say how the build folder is laid out.
fn runPackageBuild(
    allocator: Allocator,
    io: std.Io,
    build: *const PackageBuild,
    active_endpoint: []const u8,
    options: *const InstallOptions,
    token: [64]u8,
    key_machine: *const approval.Machine,
    own_place: []const u8,
    inputs: []const BuildInput,
) FetchError!void {
    const dep = build.dep;
    const slot_name = build.name;
    const install_rel = build.tree;
    const prepared = build.prepared;
    const bcmd = build.command;
    const overlay_ptr = build.overlay;
    const staging_parent = try store.storeSubPath(allocator, std.mem.trimEnd(u8, options.store_root, "/"), ".staging");
    defer allocator.free(staging_parent);
    defer pruneEmptyDir(allocator, staging_parent);
    var built_hit_digest: ?[64]u8 = null;
    {
        const look_up_build = if (options.run_builds)
            !options.rebuild
        else
            options.reuse_builds and options.section_build_mode == .build and
                try hasPermit(allocator, options.home_env, token);
        if (look_up_build) {
            if (options.global_store) |gs| {
                const btmp = try makeUniqueStagingDirIn(allocator, io, staging_parent, "sbuilt", dep.name);
                defer allocator.free(btmp);
                var keep_btmp = false;
                defer if (!keep_btmp) fsopen.deleteRelTreeBestEffort(allocator, btmp);
                var btmp_dir = store.Dir.openPath(allocator, btmp) catch |err| return hashMapErr(err);
                const blookup = gs.cloneOrDropDamaged(.built, &token, &prepared, btmp_dir.fd, slot_name, options.offline) catch |err| {
                    btmp_dir.close();
                    return mapGlobalStoreErr(err);
                };
                btmp_dir.close();
                switch (blookup) {
                    .hit => |h| {
                        try replaceDirFromStaging(allocator, btmp, install_rel);
                        keep_btmp = true;
                        built_hit_digest = h.tree_sha256;
                        if (options.clone_mode_reported) |slot| {
                            if (slot.* == null) slot.* = h.clone_mode;
                        }
                    },
                    .miss => {},
                }
            }
        }
        if (options.run_builds) {
            if (built_hit_digest == null) {
                // `--offline` must never execute arbitrary build commands: if `store/built/<build_key>`
                // is absent (or skipped via `--rebuild`), fail closed with `StoreMiss` (#1398).
                if (options.offline) {
                    if (options.offline_miss_digest) |slot| {
                        slot.* = token;
                    } else {
                        std.debug.print("qpk: unavailable object sha256={s} for {s}\n", .{ &token, slot_name });
                    }
                    return FetchError.StoreMiss;
                }
                if (options.machine) |source| {
                    if (source.goneXcode() catch |err| return ioErr(err)) |xcode| {
                        std.debug.print(
                            "qpk: '{s}' must be built, but the Xcode of this project's builds is gone (it was: {f}); install Xcode or the Command Line Tools, or let DEVELOPER_DIR name its folder, then run the command again\n",
                            .{ slot_name, manifest.ScreenText{ .text = xcode } },
                        );
                        return FetchError.XcodeMissing;
                    }
                }
                if (bcmd.usesZig()) {
                    const fb_bin = try home_env_mod.commandBinDirOptional(allocator, options.home_env);
                    defer if (fb_bin) |b| allocator.free(b);
                    _ = zig_preflight.ensurePinnedZig(allocator, io, options.tool_env, fb_bin) catch |err| return switch (err) {
                        zig_preflight.Error.OutOfMemory => FetchError.OutOfMemory,
                        zig_preflight.Error.ZigToolchainMissing => FetchError.ZigToolchainMissing,
                        zig_preflight.Error.ZigVersionMismatch => FetchError.ZigVersionMismatch,
                    };
                }
                std.debug.print("qpk: building '{s}'\n", .{slot_name});
                // Isolated scratch build (#1315 item 3 Option A / #1272): run `build_cmd`
                // inside a disposable `build_work` directory, admit it, copy admitted files
                // into a fresh `build_clean` directory that the build process (and any detached
                // background child) never saw, delete `build_work`, and then scan, hash, and
                // publish only `build_clean`.
                const build_parent = options.build_dir orelse staging_parent;
                defer pruneEmptyDir(allocator, build_parent);
                const build_work = try makeUniqueStagingDirIn(allocator, io, build_parent, "bwork", dep.name);
                defer allocator.free(build_work);
                defer fsopen.deleteRelTreeBestEffort(allocator, build_work);
                try layOutBuild(allocator, build_work, slot_name, install_rel, own_place, inputs);
                const own_work = if (own_place.len == 0) try allocator.dupeSentinel(u8, build_work, 0) else try childPath(allocator, build_work, own_place);
                defer allocator.free(own_work);

                const scratch = try makeUniqueStagingDirIn(allocator, io, build_parent, "build", dep.name);
                defer allocator.free(scratch);
                defer fsopen.deleteRelTreeBestEffort(allocator, scratch);
                const home = try realpathAlloc(allocator, scratch);
                defer allocator.free(home);
                var extra_env: std.ArrayListUnmanaged(tools.ExtraEnvPair) = .empty;
                defer extra_env.deinit(allocator);
                if (overlay_ptr) |ov| {
                    var it = ov.env.iterator();
                    while (it.next()) |kv| try extra_env.append(allocator, .{ .key = kv.key_ptr.*, .value = kv.value_ptr.* });
                }
                switch (bcmd) {
                    .shell => |cmd_str| {
                        const run = try ShellBuild.of(allocator, own_work, cmd_str, dep.name);
                        defer run.deinit(allocator);
                        try tools.runVoid(allocator, io, .build_dep, .{
                            .cwd = .{ .path = run.dir },
                            .build_cmd = run.cmd,
                            .build_home = home,
                            .ceiling_dir = parentDirOf(build_work),
                            .extra_env = extra_env.items,
                            .env_lookup = options.tool_env,
                        });
                    },
                    .exec => |exec_slice| try tools.runVoid(allocator, io, .build_dep_argv, .{
                        .cwd = .{ .path = own_work },
                        .build_argv = exec_slice,
                        .build_home = home,
                        .ceiling_dir = parentDirOf(build_work),
                        .extra_env = extra_env.items,
                        .env_lookup = options.tool_env,
                    }),
                }

                // Only a package at the top can hold its inputs. They are not a part of it.
                if (own_place.len == 0) for (inputs) |*input| {
                    const held = try childPath(allocator, build_work, input.place);
                    defer allocator.free(held);
                    try deleteRelTreeFsopen(allocator, held);
                    var above = parentDirOf(held);
                    while (above.len > build_work.len) : (above = parentDirOf(above)) pruneEmptyDir(allocator, above);
                };
                try admitTree(allocator, own_work);
                {
                    var work_dir_h = store.Dir.openPath(allocator, own_work) catch |err| return hashMapErr(err);
                    defer work_dir_h.close();
                    const build_clean = try makeUniqueStagingDirIn(allocator, io, staging_parent, "bclean", dep.name);
                    defer allocator.free(build_clean);
                    var keep_build_clean = false;
                    defer if (!keep_build_clean) fsopen.deleteRelTreeBestEffort(allocator, build_clean);
                    {
                        var clean_dir_h = store.Dir.openPath(allocator, build_clean) catch |err| return hashMapErr(err);
                        defer clean_dir_h.close();
                        _ = fsopen.cloneOrCopyTreeAt(allocator, work_dir_h.fd, clean_dir_h.fd, .{ .preserve_relative_symlinks = true }) catch |err| {
                            if (err == fsopen.Error.IsSymlink) try printAbsoluteLinks(allocator, work_dir_h.fd, "", dep.name, 0);
                            return hashMapFsErr(err);
                        };
                    }
                    try replaceDirFromStaging(allocator, build_clean, install_rel);
                    keep_build_clean = true;
                }
                fsopen.deleteRelTreeBestEffort(allocator, build_work);
            }
        }
    }

    // Invariant I1 point (c): strip any git metadata produced by `build_cmd` BEFORE scan and wiring.
    if (options.run_builds) {
        if (options.any_ran_build) |flag| flag.* = true;
        if (built_hit_digest == null) {
            try admitTree(allocator, install_rel);
        }
    }
    if (!options.run_builds and built_hit_digest == null) return;
    {
        const real_install = try realpathAlloc(allocator, install_rel);
        defer allocator.free(real_install);
        try checkNoEscapingSymlinksRec(allocator, install_rel, real_install, 0);
        // A `build:` of the dependency replaces the package's own one, and need not make its programs.
        const own_command = manifest.resolveBuildCommand(.{
            .mode = .install,
            .pkg = build.pkg,
            .endpoint = active_endpoint,
            .target_os = options.target_triple.os,
            .links_commands = options.user_scope,
        });
        const own_build = if (own_command) |own| own.eql(build.command) else false;
        if (build.pkg) |pkg| if (own_build and pkg.bin.count() > 0) {
            var dir = store.Dir.openPath(allocator, install_rel) catch |err| return hashMapErr(err);
            defer dir.close();
            for (pkg.bin.keys(), pkg.bin.values()) |command, program| {
                try @import("bin_links.zig").checkProgram(allocator, dir.fd, install_rel, slot_name, command, program);
            }
        };
        const made: [][]u8 = if (options.enforce_approval)
            try acceptedNativeFilesAlloc(allocator, install_rel, dep, build.pkg, active_endpoint, options.target_triple.os, options.target_triple.arch, build.is_adapted, overlay_ptr)
        else
            &.{};
        defer manifest.freePathList(allocator, made);
        var last_scan: scanner.ScanReport = .init(allocator);
        defer last_scan.deinit();
        try scanPackage(allocator, install_rel, dep.name, made, &last_scan);
        if (last_scan.warning_count != build.warnings_shown.*) last_scan.printWarningCount(dep.name);
    }
    if (dep.kind == .backend) {
        try validateBackendLibraries(allocator, install_rel, dep, build.pkg, active_endpoint, options.target_triple.os);
    }

    // Publish built tree to shared store and record per-generation `.qpk-receipt` (#1272).
    {
        const bkey = token;
        const built_digest: [64]u8 = if (built_hit_digest) |hd|
            hd
        else blk_pub: {
            const local_digest = try sha256Path(allocator, install_rel);
            if (options.global_store) |gs| {
                if (!options.rebuild) {
                    var built_dir = store.Dir.openPath(allocator, install_rel) catch |err| return hashMapErr(err);
                    defer built_dir.close();
                    const pub_out = gs.tryPublishBuilt(&bkey, &prepared, built_dir.fd, slot_name) catch |err| return mapGlobalStoreErr(err);
                    const winner_digest: [64]u8 = switch (pub_out) {
                        .published => |d| d,
                        .blocked => |sb| blk_pb: {
                            std.debug.print(
                                "qpk: note: skipped shared-store build cache write for '{s}' ({s}); continuing with verified project install\n",
                                .{ dep.name, if (sb == .read_only) "read-only store" else "no space left on device" },
                            );
                            break :blk_pb local_digest;
                        },
                    };
                    if (!std.mem.eql(u8, &winner_digest, &local_digest)) {
                        // Another concurrent installer won the `EEXIST` race with a distinct
                        // verified build tree: materialize the winning tree into `install_rel`.
                        const wtmp = try makeUniqueStagingDirIn(allocator, io, staging_parent, "swin", dep.name);
                        defer allocator.free(wtmp);
                        var keep_wtmp = false;
                        defer if (!keep_wtmp) fsopen.deleteRelTreeBestEffort(allocator, wtmp);
                        var wtmp_dir = store.Dir.openPath(allocator, wtmp) catch |err| return hashMapErr(err);
                        const wlookup = gs.cloneOrDropDamaged(.built, &bkey, &prepared, wtmp_dir.fd, slot_name, options.offline) catch |err| {
                            wtmp_dir.close();
                            return mapGlobalStoreErr(err);
                        };
                        wtmp_dir.close();
                        switch (wlookup) {
                            .hit => |wh| {
                                try replaceDirFromStaging(allocator, wtmp, install_rel);
                                keep_wtmp = true;
                                if (options.clone_mode_reported) |slot| {
                                    if (slot.* == null) slot.* = wh.clone_mode;
                                }
                                break :blk_pub wh.tree_sha256;
                            },
                            // The winning entry is gone or was damaged: this project keeps its own build.
                            .miss => break :blk_pub local_digest,
                        }
                    }
                    break :blk_pub winner_digest;
                } else if (options.rebuilt_refreshes) |list| {
                    const sname_dup = try allocator.dupe(u8, build.store_name);
                    errdefer allocator.free(sname_dup);
                    try list.append(allocator, .{
                        .kind = dep.kind,
                        .slot_name = sname_dup,
                        .build_key = bkey,
                        .prepared_sha256 = prepared,
                    });
                }
            }
            break :blk_pub local_digest;
        };
        if (options.stage_receipt) |rec| {
            try rec.upsert(dep.kind, build.store_name, bkey, prepared, built_digest, key_machine);
        }
    }
}

// ── Iterative Transitive Dependency Graph Resolver ───────────────────────────

// Bind each root independently (including the root license policy, #466 P19) so a filtered
// install or remove cannot certify a stale sibling under a stricter policy.
fn requestDigest(a: Allocator, root: *const manifest.Manifest, dep: *const manifest.DepSpec, endpoint: []const u8, options: InstallOptions) FetchError![64]u8 {
    _ = endpoint;
    var buf: [1]manifest.DepSpec = undefined;
    const view = root.requestViewForDep(a, dep, &buf);
    const t = options.target_triple;
    const triple = manifest.formatSectionKeyAlloc(
        a,
        t.backend,
        t.os,
        t.arch,
    ) catch return FetchError.OutOfMemory;
    defer a.free(triple);
    const empty_sec: manifest.LockSection = .{
        .key = triple,
        .backend = @constCast(t.backend),
        .os = @constCast(t.os),
        .arch = @constCast(t.arch),
    };
    return empty_sec.fingerprintOrder(a, &view, options.explicit_allow_builds, options.inputs_digest, options.sort_lists) catch return FetchError.OutOfMemory;
}

const DepRequirement = struct {
    requester: []u8,
    want: []u8,

    fn deinit(self: *DepRequirement, a: Allocator) void {
        a.free(self.requester);
        a.free(self.want);
    }
};

const ResolvedNode = struct {
    slot_key: [32]u8,
    base_id: []u8,
    commit: ?[]u8 = null,
    name: []u8,
    kind: manifest.DepKind,
    source: manifest.SourceKind,
    kept: bool = false,
    /// True while every dependency on it has `source_only`.
    source_only: bool = false,
    /// True if a dependency on it brings a `build:`. That is part of `base_id`, so all of them do.
    consumer_build: bool = false,
    /// Declared package manifest SemVer string, used ONLY for non-git (`path`/`url`/`hf`)
    /// post-fetch M26 range checks — never for git/github slot identity or sharing.
    non_git_declared_version: ?[]u8 = null,
    facts: SlotFacts = .{},
    /// How many lines of `publisher_key:` this walk had when it fetched the files. Only a later line can make it
    /// start again, so the walks come to an end.
    checked_lines: usize = 0,
    requirements: std.ArrayListUnmanaged(DepRequirement) = .empty,

    fn deinit(self: *ResolvedNode, a: Allocator) void {
        a.free(self.base_id);
        if (self.commit) |c| a.free(c);
        a.free(self.name);
        if (self.non_git_declared_version) |v| a.free(v);
        for (self.requirements.items) |*r| r.deinit(a);
        self.requirements.deinit(a);
    }

    fn appendRequirement(self: *ResolvedNode, a: Allocator, requester: []const u8, want: []const u8) Allocator.Error!void {
        const req_dup = try a.dupe(u8, requester);
        errdefer a.free(req_dup);
        const want_dup = try a.dupe(u8, want);
        errdefer a.free(want_dup);
        try self.requirements.append(a, .{
            .requester = req_dup,
            .want = want_dup,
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

/// Computes reachability over `edges[].from` starting from untouched roots and
/// removes unreachable edges from `lf`. Does not mutate any separate snapshot copy.
fn detachRoots(a: Allocator, lf: *manifest.Lockfile, project: []const u8, filter: []const []const u8) Allocator.Error!void {
    const root_from = try manifest.formatRootFromAlloc(a, project);
    defer a.free(root_from);
    var keep: std.StringArrayHashMapUnmanaged(void) = .empty;
    defer keep.deinit(a);
    try keep.put(a, root_from, {});
    var at: usize = 0;
    while (at < keep.count()) : (at += 1) {
        const parent = keep.keys()[at];
        for (lf.entries.items) |*e| {
            if (at == 0 and selected(filter, e.name)) continue;
            if (e.hasRequester(parent)) try keep.put(a, e.name, {});
        }
    }
    for (lf.entries.items) |*e| {
        var i = e.edges.items.len;
        while (i != 0) {
            i -= 1;
            const parent = e.edges.items[i].from;
            if (!keep.contains(parent) or (std.mem.eql(u8, parent, root_from) and selected(filter, e.name))) {
                var removed = e.edges.orderedRemove(i);
                removed.deinit(lf.allocator);
            }
        }
    }
}

/// Detaches a single weight slot `weight_name` (whether root-requested or model-requested)
/// and any edges that become unreachable from the project root.
fn detachWeight(a: Allocator, lf: *manifest.Lockfile, project: []const u8, weight_name: []const u8) Allocator.Error!void {
    const root_from = try manifest.formatRootFromAlloc(a, project);
    defer a.free(root_from);
    var keep: std.StringArrayHashMapUnmanaged(void) = .empty;
    defer keep.deinit(a);
    try keep.put(a, root_from, {});
    var at: usize = 0;
    while (at < keep.count()) : (at += 1) {
        const parent = keep.keys()[at];
        for (lf.entries.items) |*e| {
            if (e.kind == .weight and std.mem.eql(u8, e.name, weight_name)) continue;
            if (e.hasRequester(parent)) try keep.put(a, e.name, {});
        }
    }
    for (lf.entries.items) |*e| {
        const is_target = e.kind == .weight and std.mem.eql(u8, e.name, weight_name);
        var i = e.edges.items.len;
        while (i != 0) {
            i -= 1;
            const parent = e.edges.items[i].from;
            if (is_target or !keep.contains(parent)) {
                var removed = e.edges.orderedRemove(i);
                removed.deinit(lf.allocator);
            }
        }
    }
}

const CommitList = std.ArrayListUnmanaged([]u8);
const CommitMap = std.StringHashMapUnmanaged(CommitList);

fn freeCommitList(a: Allocator, list: *CommitList) void {
    for (list.items) |c| a.free(c);
    list.deinit(a);
}

fn freeCommitMap(a: Allocator, map: *CommitMap) void {
    var it = map.iterator();
    while (it.next()) |kv| {
        a.free(kv.key_ptr.*);
        freeCommitList(a, kv.value_ptr);
    }
    map.deinit(a);
}

fn addUniqueCommit(a: Allocator, map: *CommitMap, group: []const u8, commit: []const u8) Allocator.Error!void {
    const gop = try map.getOrPut(a, group);
    if (!gop.found_existing) {
        errdefer _ = map.remove(group);
        gop.key_ptr.* = try a.dupe(u8, group);
        gop.value_ptr.* = .empty;
    }
    for (gop.value_ptr.items) |existing| {
        if (std.ascii.eqlIgnoreCase(existing, commit)) return;
    }
    const dup = try lowerHexAlloc(a, commit);
    errdefer a.free(dup);
    try gop.value_ptr.append(a, dup);
    std.mem.sort([]u8, gop.value_ptr.items, {}, struct {
        fn lessThan(_: void, x: []u8, y: []u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.lessThan);
}

fn serializeCommitMapAlloc(a: Allocator, map: *const CommitMap) Allocator.Error![]u8 {
    var keys: std.ArrayListUnmanaged([]const u8) = .empty;
    defer keys.deinit(a);
    var it = map.iterator();
    while (it.next()) |kv| {
        if (kv.value_ptr.items.len > 0) try keys.append(a, kv.key_ptr.*);
    }
    std.mem.sort([]const u8, keys.items, {}, struct {
        fn lessThan(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.lessThan);
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(a);
    for (keys.items) |k| {
        try out.appendSlice(a, k);
        try out.append(a, '=');
        const list = map.get(k).?;
        for (list.items, 0..) |c, i| {
            if (i > 0) try out.append(a, ',');
            try out.appendSlice(a, c);
        }
        try out.append(a, '\n');
    }
    return out.toOwnedSlice(a);
}

fn commitListsEqual(a_opt: ?CommitList, b_opt: ?CommitList) bool {
    const a_items: []const []u8 = if (a_opt) |l| l.items else &.{};
    const b_items: []const []u8 = if (b_opt) |l| l.items else &.{};
    if (a_items.len != b_items.len) return false;
    for (a_items) |ca| {
        var found = false;
        for (b_items) |cb| {
            if (std.ascii.eqlIgnoreCase(ca, cb)) {
                found = true;
                break;
            }
        }
        if (!found) return false;
    }
    return true;
}

fn commitMapsEqual(a: Allocator, lhs: *const CommitMap, rhs: *const CommitMap) Allocator.Error!bool {
    const ls = try serializeCommitMapAlloc(a, lhs);
    defer a.free(ls);
    const rs = try serializeCommitMapAlloc(a, rhs);
    defer a.free(rs);
    return std.mem.eql(u8, ls, rs);
}

const KeptEdgeKey = struct {
    fn formatAlloc(a: Allocator, from: []const u8, base_id: []const u8, want: []const u8) Allocator.Error![]u8 {
        return std.fmt.allocPrint(a, "{s}\x00{s}\x00{s}", .{ from, base_id, want });
    }
};

const LiveEdge = struct {
    group: []u8,
    requester_slot_key: [32]u8,
    dep_name: []u8,
    subdir: ?[]u8 = null,
    repo: ?[]u8 = null,
    git_url: ?[]u8 = null,
    source: manifest.SourceKind,
    /// When non-null, this live edge is a SemVer range edge.
    range: ?[]u8 = null,
    /// When non-null (and `range == null`), this live edge is a pinned (`rev:`/`head`) edge bound to this commit.
    pinned_commit: ?[]u8 = null,

    /// Null if the edge has no git repository.
    fn tagSource(self: *const LiveEdge) ?TagSource {
        return .{
            .source = self.source,
            .name = self.dep_name,
            .subdir = self.subdir,
            .repo = self.repo,
            .git_url = self.git_url orelse return null,
        };
    }

    fn deinit(self: *LiveEdge, a: Allocator) void {
        a.free(self.group);
        a.free(self.dep_name);
        if (self.subdir) |s| a.free(s);
        if (self.repo) |r| a.free(r);
        if (self.git_url) |u| a.free(u);
        if (self.range) |r| a.free(r);
        if (self.pinned_commit) |c| a.free(c);
    }
};

const ConflictRecord = struct {
    dep_kind: manifest.DepKind,
    dep_name: []u8,
    existing_slot: []u8,
    requester: []u8,
    want: []u8,

    fn deinit(self: *ConflictRecord, a: Allocator) void {
        a.free(self.dep_name);
        a.free(self.existing_slot);
        a.free(self.requester);
        a.free(self.want);
    }
};

/// Single owner (#1784 PR B + #1641 D3): returns true when `child` is a `source_only`
/// dependency skipped under the parent's platform-independent lock policy (`.prebuilt`, or
/// legacy pre-D3 release lock entry with `archive_kind == null and has_archive_sha`).
/// Used identically by `GraphResolver.drain`, `GraphResolver.collectPeersAlloc`, and
/// `resolution.preflight`.
pub fn skipsSourceOnlyChild(
    parent_archive_kind: ?manifest.ArchiveKind,
    parent_has_archive_sha: bool,
    child: *const manifest.DepSpec,
) bool {
    if (!child.source_only) return false;
    return parent_archive_kind == .prebuilt or (parent_archive_kind == null and parent_has_archive_sha);
}

const CachedSlot = struct {
    entry: manifest.LockEntry,
    non_git_declared_version: ?[]u8 = null,
    facts: SlotFacts = .{},

    fn deinit(self: *CachedSlot, a: Allocator) void {
        self.entry.deinit(a);
        if (self.non_git_declared_version) |v| a.free(v);
    }
};

/// What the parents of one slot say about the keys of its release, and the tag of that release.
const SlotKeys = struct {
    tag: []u8,
    lines: std.ArrayListUnmanaged(trust.KeyLine) = .empty,
    /// `InstallOptions.check_keys`. True if it holds for one of the lines.
    check: bool,

    fn deinit(self: *SlotKeys, a: Allocator) void {
        a.free(self.tag);
        for (self.lines.items) |*line| line.deinit(a);
        self.lines.deinit(a);
    }
};

const ROOT_SLOT_KEY: [32]u8 = @splat(0);

const GraphRunResult = struct {
    installed_count: usize = 0,
    escalate: bool = false,
};

const GraphResolver = struct {
    const Frame = struct {
        project: manifest.Manifest,
        parent: []const u8,
        parent_slot_key: [32]u8,
        parent_archive_kind: ?manifest.ArchiveKind = null,
        parent_has_archive_sha: bool = false,
        parent_tag: ?[]u8 = null,
        next: usize = 0,

        fn deinit(self: *Frame, a: Allocator) void {
            self.project.deinit();
            if (self.parent_tag) |t| a.free(t);
        }
    };

    allocator: Allocator,
    io: std.Io,
    root_manifest: *const manifest.Manifest,
    active_endpoint: []const u8,
    options: InstallOptions,
    /// Immutable snapshot of the start-of-run lockfile (never mutated by `detachRoots`).
    snapshot: manifest.Lockfile,
    /// Active root filter for THIS run (empty for full run).
    walk_filter: []const []const u8,
    /// Root filter for `qpk update <roots>` (kept even if `walk_filter` escalates to full).
    update_filter: []const []const u8,
    /// Kept `(from, base_id, want)` records from `detachRoots` (computed against `snapshot`).
    kept_edges: std.StringHashMapUnmanaged(void) = .empty,
    /// Snapshot tier (a) commits per group (v3 snapshot `rev:`/`head` records not skipped by update).
    snapshot_tier_a: CommitMap = .empty,
    /// Current walk's tier (a) commits per group.
    tier_a: CommitMap = .empty,
    /// Restart commits computed by Step 4 (singleton rule), per group.
    restart_commits: std.StringHashMapUnmanaged([]u8) = .empty,
    /// Seen canonical `tier_a` vectors for Step 5 loop termination.
    seen_vectors: std.ArrayListUnmanaged([]u8) = .empty,
    /// Reused per-run `git ls-remote` cache (owned only if caller did not supply `options.git_listings`).
    owned_git_listings: GitListingCache = .{},
    /// Reused per-run HF revision cache (owned only if caller did not supply `options.hf_revisions`).
    owned_hf_revisions: HfRevisionCache = .{},
    /// Reused per-run GitHub Releases API cache (owned only if caller did not supply `options.release_listings`).
    owned_release_listings: release_fetch.ReleaseListingCache = .{},
    /// Cache of staged trees keyed by `slot_key_hex`, reused across restart walks.
    staged_cache_root: ?[]u8 = null,
    staged_cache: std.StringHashMapUnmanaged(CachedSlot) = .empty,
    /// Receipt entries of ready-built and reused packages captured during walk-cache fetches and promoted on `materializeWinningWalk`.
    walk_cache_receipt: ?receipt_mod.Receipt = null,
    walks_run: usize = 0,
    /// Slots (by hex slot key) that need a signed release, with its tag, because one of their
    /// dependencies does. It only grows, so the walks that it starts again come to an end.
    signed_slots: std.StringHashMapUnmanaged([]u8) = .empty,
    /// What the parents of each slot (by hex slot key) say about its keys. A parent can come after the files, so
    /// this stays when a walk starts again. New commits can bring other parents, so it is then empty again.
    key_lines: std.StringHashMapUnmanaged(SlotKeys) = .empty,
    /// Plain names whose version in the old lock nobody needs any more. It only grows, as `signed_slots` does.
    free_names: std.StringHashMapUnmanaged(void) = .empty,
    pending_builds: PendingBuilds = .{},

    // Per-walk mutable state (cleared on each restart walk):
    /// A slot joined `signed_slots` or `key_lines` after this walk had filled it from elsewhere.
    start_over: bool = false,
    walk_lock: manifest.Lockfile,
    frames: std.ArrayListUnmanaged(Frame) = .empty,
    resolved_nodes: std.StringArrayHashMapUnmanaged(ResolvedNode) = .empty,
    tier_c: CommitMap = .empty,
    live_edges: std.ArrayListUnmanaged(LiveEdge) = .empty,
    conflicts: std.ArrayListUnmanaged(ConflictRecord) = .empty,
    conflict_groups: std.StringArrayHashMapUnmanaged(void) = .empty,
    installed_count: usize = 0,
    needs_escalation: bool = false,

    fn gitListings(self: *GraphResolver) *GitListingCache {
        return self.options.git_listings orelse &self.owned_git_listings;
    }

    fn hfRevisions(self: *GraphResolver) *HfRevisionCache {
        return self.options.hf_revisions orelse &self.owned_hf_revisions;
    }

    fn releaseListings(self: *GraphResolver) *release_fetch.ReleaseListingCache {
        return self.options.release_listings orelse &self.owned_release_listings;
    }

    /// Every install gives the resolver the set; without one, a question about a publisher fails.
    fn knownPublishers(self: *const GraphResolver) *const release_fetch.KnownPublishers {
        return self.options.publishers orelse &release_fetch.KnownPublishers.unread;
    }

    fn clearWalkState(self: *GraphResolver) void {
        const a = self.allocator;
        self.walk_lock.deinit();
        self.walk_lock = manifest.Lockfile.init(a);
        for (self.frames.items) |*frame| frame.deinit(a);
        self.frames.clearRetainingCapacity();
        var nit = self.resolved_nodes.iterator();
        while (nit.next()) |kv| {
            a.free(kv.key_ptr.*);
            kv.value_ptr.deinit(a);
        }
        self.resolved_nodes.clearRetainingCapacity();
        freeCommitMap(a, &self.tier_c);
        self.tier_c = .empty;
        for (self.live_edges.items) |*le| le.deinit(a);
        self.live_edges.clearRetainingCapacity();
        for (self.conflicts.items) |*cr| cr.deinit(a);
        self.conflicts.clearRetainingCapacity();
        for (self.conflict_groups.keys()) |k| a.free(k);
        self.conflict_groups.clearRetainingCapacity();
        self.installed_count = 0;
        self.needs_escalation = false;
        self.start_over = false;
        if (self.options.request) |request| request.clear();
    }

    fn walkStopped(self: *const GraphResolver) bool {
        return self.needs_escalation or self.start_over;
    }

    fn deinit(self: *GraphResolver) void {
        const a = self.allocator;
        // The recorded builds belong to the caller.
        self.options.request = null;
        self.clearWalkState();
        self.pending_builds.deinit(a);
        var names = self.free_names.keyIterator();
        while (names.next()) |name| a.free(name.*);
        self.free_names.deinit(a);
        {
            var sit = self.signed_slots.iterator();
            while (sit.next()) |kv| {
                a.free(kv.key_ptr.*);
                a.free(kv.value_ptr.*);
            }
            self.signed_slots.deinit(a);
        }
        self.clearKeyLines();
        self.key_lines.deinit(a);
        self.walk_lock.deinit();
        self.frames.deinit(a);
        self.resolved_nodes.deinit(a);
        self.live_edges.deinit(a);
        self.conflicts.deinit(a);
        self.conflict_groups.deinit(a);

        self.snapshot.deinit();
        {
            var kit = self.kept_edges.keyIterator();
            while (kit.next()) |kp| a.free(kp.*);
            self.kept_edges.deinit(a);
        }
        freeCommitMap(a, &self.snapshot_tier_a);
        freeCommitMap(a, &self.tier_a);
        {
            var rit = self.restart_commits.iterator();
            while (rit.next()) |kv| {
                a.free(kv.key_ptr.*);
                a.free(kv.value_ptr.*);
            }
            self.restart_commits.deinit(a);
        }
        for (self.seen_vectors.items) |v| a.free(v);
        self.seen_vectors.deinit(a);
        self.owned_git_listings.deinit(a);
        self.owned_hf_revisions.deinit(a);
        self.owned_release_listings.deinit(a);
        {
            var cit = self.staged_cache.iterator();
            while (cit.next()) |kv| {
                a.free(kv.key_ptr.*);
                kv.value_ptr.deinit(a);
            }
            self.staged_cache.deinit(a);
        }
        if (self.walk_cache_receipt) |*wrec| wrec.deinit();
        if (self.staged_cache_root) |dir| {
            fsopen.deleteRelTreeBestEffort(a, dir);
            a.free(dir);
        }
    }

    fn isKeptEdge(self: *const GraphResolver, from: []const u8, base_id: []const u8, want: []const u8) bool {
        const key = KeptEdgeKey.formatAlloc(self.allocator, from, base_id, want) catch return false;
        defer self.allocator.free(key);
        return self.kept_edges.contains(key);
    }

    fn edgeUpdateSkipped(self: *const GraphResolver, from: []const u8, base_id: []const u8, want: []const u8) bool {
        if (!self.options.allow_update) return false;
        if (self.update_filter.len == 0) return true;
        return !self.isKeptEdge(from, base_id, want);
    }

    fn seedSnapshotTiers(self: *GraphResolver) FetchError!void {
        const a = self.allocator;
        // Compute kept_edges from a temporary detached copy of `snapshot`
        // whenever a filter is active (partial run or escalated partial update).
        const active_filter = if (self.walk_filter.len > 0) self.walk_filter else self.update_filter;
        if (active_filter.len > 0 and !self.snapshot.isLegacy()) {
            var detached = try self.snapshot.clone(a);
            defer detached.deinit();
            try detachRoots(a, &detached, self.root_manifest.name, active_filter);
            for (detached.entries.items) |*e| {
                if (e.edges.items.len == 0) continue;
                const base_id = e.base_identity_sha256 orelse continue;
                for (e.edges.items) |*ed| {
                    const ek = try KeptEdgeKey.formatAlloc(a, ed.from, base_id, ed.want);
                    errdefer a.free(ek);
                    const gop = try self.kept_edges.getOrPut(a, ek);
                    if (gop.found_existing) a.free(ek);
                }
            }
        }

        // Seed snapshot tier (a): v3/v4 snapshot `rev:` and `head` records not skipped by update.
        const is_v3_or_v4 = self.snapshot.legacy_version == null or self.snapshot.legacy_version.? == 3;
        if (is_v3_or_v4) {
            for (self.snapshot.entries.items) |*e| {
                const base_id = e.base_identity_sha256 orelse continue;
                const commit = e.commit orelse continue;
                if (!manifest.isFullCommitSha(commit)) continue;
                for (e.edges.items) |*ed| {
                    if (!ed.isPinned()) continue;
                    if (self.edgeUpdateSkipped(ed.from, base_id, ed.want)) continue;
                    try addUniqueCommit(a, &self.snapshot_tier_a, base_id, commit);
                    try addUniqueCommit(a, &self.tier_a, base_id, commit);
                }
            }
        }
    }

    /// Collects tier (b) commits for group `base_id` of `dep`:
    /// - v3/v4 snapshot: commits of snapshot slots with equal `base_identity_sha256` that have at least one non-skipped edge.
    /// - v2 snapshot (migration, `!allow_update`): commits of v2 entries matched by `(source, normalized_location, subdir)`, never by slot name.
    fn collectTierBAlloc(self: *const GraphResolver, dep: *const manifest.DepSpec, base_id: []const u8) FetchError!CommitList {
        const a = self.allocator;
        var out: CommitList = .empty;
        errdefer freeCommitList(a, &out);

        if (self.snapshot.legacy_version) |lv| {
            // v3 migration uses the v4 base_identity_sha256 tier (b) path below.
            if (lv != 3) {
                // Only v2 locks contribute tier (b) candidates on migration (not v1, and skipped on `qpk update`).
                if (lv != 2 or self.options.allow_update) return out;
                const want_loc = try depNormalizedLocationAlloc(a, dep);
                defer a.free(want_loc);
                for (self.snapshot.entries.items) |*e| {
                    if (e.source != dep.source) continue;
                    if (!std.mem.eql(u8, e.resolved, want_loc)) continue;
                    if (!optStrEql(e.subdir, dep.subdir)) continue;
                    const commit = e.commit orelse continue;
                    if (!manifest.isFullCommitSha(commit)) continue;
                    try appendUniqueCommitList(a, &out, commit);
                }
                return out;
            }
        }

        for (self.snapshot.entries.items) |*e| {
            const ebase = e.base_identity_sha256 orelse continue;
            if (!std.mem.eql(u8, ebase, base_id)) continue;
            const commit = e.commit orelse continue;
            if (!manifest.isFullCommitSha(commit)) continue;
            var has_active_edge = false;
            for (e.edges.items) |*ed| {
                if (!self.edgeUpdateSkipped(ed.from, ebase, ed.want)) {
                    has_active_edge = true;
                    break;
                }
            }
            if (!has_active_edge) continue;
            try appendUniqueCommitList(a, &out, commit);
        }
        return out;
    }

    fn appendUniqueCommitList(a: Allocator, list: *CommitList, commit: []const u8) Allocator.Error!void {
        for (list.items) |c| {
            if (std.ascii.eqlIgnoreCase(c, commit)) return;
        }
        try list.ensureUnusedCapacity(a, 1);
        list.appendAssumeCapacity(try lowerHexAlloc(a, commit));
    }

    fn readNonGitDeclaredVersionAlloc(self: *const GraphResolver, store_root: []const u8, kind: manifest.DepKind, slot_name: []const u8, entry: *const manifest.LockEntry) ?[]u8 {
        const a = self.allocator;
        var opened_st = store.Store.openRoot(a, store_root) catch return null;
        defer opened_st.deinit(a);
        const st = switch (opened_st) {
            .ok => |*s| s,
            .missing, .wrong_type, .unreadable => return null,
        };
        var opened_pkg = st.openPackage(kind, slot_name) catch return null;
        defer opened_pkg.deinit(a);
        const pkg = switch (opened_pkg) {
            .ok => |*d| d,
            .missing, .wrong_type, .unreadable => return null,
        };
        var pm_opt = dep_manifest.installedManifest(a, pkg, entry) catch return null;
        defer if (pm_opt) |*pm| pm.deinit();
        if (pm_opt) |*pm| {
            if (pm.version) |ver| {
                if (semver.Version.parse(ver)) |_| {
                    return a.dupe(u8, ver) catch null;
                } else |_| {}
            }
        }
        return null;
    }

    fn checkNonGitRangeOnExisting(self: *const GraphResolver, dep: *const manifest.DepSpec, existing: *const ResolvedNode, requester: []const u8) FetchError!void {
        const ver_range = dep.version orelse return;
        if (dep.source == .github or dep.source == .git) return;
        const got_ver = existing.non_git_declared_version orelse {
            std.debug.print("qpk: dependency '{s}' requires version '{s}', but installed package declares no valid SemVer version\n", .{ dep.name, ver_range });
            return FetchError.DependencyVersionConflict;
        };
        const ok = semver.satisfies(self.allocator, got_ver, ver_range) catch return FetchError.InvalidVersion;
        if (!ok) {
            printVersionConflict(dep, existing, requester, ver_range);
            return FetchError.DependencyVersionConflict;
        }
    }

    fn printChain(self: *const GraphResolver, requester: []const u8) void {
        var name = requester;
        var remaining = self.resolved_nodes.count();
        std.debug.print("  via {s}", .{manifest.displayFrom(name)});
        while (remaining > 0) : (remaining -= 1) {
            const node = self.resolved_nodes.get(name) orelse break;
            if (node.requirements.items.len == 0) break;
            name = node.requirements.items[0].requester;
            std.debug.print(" <- {s}", .{manifest.displayFrom(name)});
        }
        std.debug.print("\n", .{});
    }

    fn printForwardChainRec(self: *const GraphResolver, name: []const u8, remaining: usize) void {
        if (remaining > 0) {
            if (self.resolved_nodes.get(name)) |node| {
                if (node.requirements.items.len > 0) {
                    self.printForwardChainRec(node.requirements.items[0].requester, remaining - 1);
                    std.debug.print(" -> {s}", .{manifest.displayFrom(name)});
                    return;
                }
            }
        }
        std.debug.print("{s}", .{manifest.displayFrom(name)});
    }

    fn reportOfflineStoreMiss(self: *const GraphResolver, digest: *const [64]u8, requester: []const u8, slot_name: []const u8) void {
        std.debug.print("qpk: unavailable object sha256={s} for ", .{digest});
        self.printForwardChainRec(requester, self.resolved_nodes.count());
        std.debug.print(" -> {s}\n", .{slot_name});
    }

    fn printVersionConflict(
        dep: *const manifest.DepSpec,
        existing: *const ResolvedNode,
        new_requester: []const u8,
        new_want: []const u8,
    ) void {
        std.debug.print("qpk: dependency version conflict for '{s}/{s}':\n", .{
            dep.kind.sectionPrefix(),
            dep.name,
        });
        for (existing.requirements.items) |req| {
            std.debug.print("  - '{s}' requires '{s}'", .{
                manifest.displayFrom(req.requester),
                req.want,
            });
            if (existing.commit) |c| {
                std.debug.print(" (commit: {s})", .{c[0..@min(c.len, 12)]});
            }
            std.debug.print("\n", .{});
        }
        std.debug.print("  - '{s}' requires '{s}'\n", .{ manifest.displayFrom(new_requester), new_want });
    }

    fn refuseLongSlotName(dep: *const manifest.DepSpec, holder: []const u8, requester: []const u8) FetchError {
        std.debug.print(
            "qpk: '{s}/{s}' is needed in two versions, by '{s}' and by '{s}'. A name that needs a second version may have at most {d} bytes, and this one has {d}. Use a shorter name, or let both ask for the same version\n",
            .{ dep.kind.sectionPrefix(), dep.name, manifest.displayFrom(holder), manifest.displayFrom(requester), manifest.MAX_SUFFIXED_BASE_NAME_LEN, dep.name.len },
        );
        return FetchError.DependencyVersionConflict;
    }

    fn snapshotHasOptionalDep(self: *const GraphResolver, dep: *const manifest.DepSpec, requester_from: []const u8) bool {
        if (self.snapshot.isLegacy()) return false;
        for (self.snapshot.entries.items) |*e| {
            if (e.kind != dep.kind) continue;
            if (!std.mem.eql(u8, manifest.packageBaseName(e.name), dep.name)) continue;
            if (e.hasRequester(requester_from)) return true;
        }
        return false;
    }

    fn retainOthers(self: *GraphResolver) FetchError!void {
        const a = self.allocator;
        const is_partial_weight = self.options.install_weight != null and !self.options.install_weight_full_walk;
        if (self.walk_filter.len == 0 and !is_partial_weight) return;
        const cloned = try self.snapshot.clone(a);
        self.walk_lock.deinit();
        self.walk_lock = cloned;
        if (is_partial_weight) {
            const sw = self.options.install_weight.?;
            for (self.walk_lock.entries.items) |*e| {
                if (e.kind != .weight or !std.mem.eql(u8, e.name, sw.dep.name)) continue;
                var i = e.edges.items.len;
                while (i != 0) {
                    i -= 1;
                    if (std.mem.eql(u8, e.edges.items[i].from, sw.requester_from)) {
                        var removed = e.edges.orderedRemove(i);
                        removed.deinit(self.walk_lock.allocator);
                    }
                }
            }
        } else {
            try detachRoots(a, &self.walk_lock, self.root_manifest.name, self.walk_filter);
        }
        for (self.walk_lock.entries.items) |*e| {
            if (e.edges.items.len == 0) continue;
            const base_id = e.base_identity_sha256 orelse {
                std.debug.print("qpk: legacy lockfile cannot be partially installed; run {f}\n", .{process_scope.here(&.{.{ .id = .lock }})});
                return FetchError.LegacyLockfile;
            };
            const sk = manifest.slotKeyDigest(base_id, e.commit);
            const key = try a.dupe(u8, e.name);
            errdefer a.free(key);
            var node: ResolvedNode = blk_node: {
                const name_d = try a.dupe(u8, manifest.packageBaseName(e.name));
                errdefer a.free(name_d);
                const base_d = try a.dupe(u8, base_id);
                errdefer a.free(base_d);
                const com_d = if (e.commit) |c| try lowerHexAlloc(a, c) else null;
                errdefer if (com_d) |c| a.free(c);
                const non_git_ver = if (e.source != .git and e.source != .github)
                    self.readNonGitDeclaredVersionAlloc(self.options.store_root, e.kind, e.name, e)
                else
                    null;
                break :blk_node .{
                    .slot_key = sk,
                    .base_id = base_d,
                    .commit = com_d,
                    .name = name_d,
                    .kind = e.kind,
                    .source = e.source,
                    .kept = true,
                    .non_git_declared_version = non_git_ver,
                };
            };
            errdefer node.deinit(a);
            for (e.edges.items) |*ed| try node.appendRequirement(a, ed.from, ed.want);
            try self.resolved_nodes.put(a, key, node);
        }
    }

    const SlotChoice = union(enum) {
        /// Use this slot name (either sharing an existing equal-key node or creating a new slot).
        use: []const u8,
        /// Singleton conflict recorded without aborting the resolution walk (Restart Step 1).
        conflict,
        /// Partial run must escalate to a full run.
        escalate,
    };

    fn isMultiSlotKind(kind: manifest.DepKind) bool {
        return kind == .lib or kind == .asset or kind == .model or kind == .weight;
    }

    /// Single-owner slot assignment comparing ONLY `slot_key = sha256(base_inputs, bound_commit)`.
    /// Naming: a root's slot owns the plain name; otherwise the lock's holder keeps it.
    fn slot(
        self: *GraphResolver,
        dep: *const manifest.DepSpec,
        commit_id: []const u8,
        slot_key: [32]u8,
        requester: []const u8,
        want: []const u8,
        is_transitive: bool,
        buf: *[128]u8,
    ) FetchError!SlotChoice {
        if (std.mem.indexOf(u8, dep.name, manifest.SLOT_MARKER) != null) return FetchError.MissingSourceField;
        const is_root = !is_transitive;
        const allow_res = self.options.allow_resolution and self.options.expected_fingerprint == null;

        // 1. Check if any resolved node already has the exact same slot_key.
        {
            var it = self.resolved_nodes.iterator();
            while (it.next()) |item| {
                if (std.mem.eql(u8, &item.value_ptr.slot_key, &slot_key)) {
                    // If this is a root edge and the matching kept slot is suffixed, giving the root
                    // the plain name would rename kept slots -> escalate to full run.
                    if (is_root and !std.mem.eql(u8, item.key_ptr.*, dep.name)) {
                        if (self.walk_filter.len > 0) return .escalate;
                    }
                    return .{ .use = item.key_ptr.* };
                }
            }
        }

        // Many disks treat two such slots as one folder, so every machine refuses the pair.
        for (self.resolved_nodes.values()) |*node| {
            if (node.kind != dep.kind or std.mem.eql(u8, node.name, dep.name)) continue;
            if (!std.ascii.eqlIgnoreCase(node.name, dep.name)) continue;
            // The full run drops a kept slot that nothing asks for any more, such as the old name after a change.
            if (self.walk_filter.len > 0 and node.kept) return .escalate;
            std.debug.print(
                "qpk: '{s}' and '{s}' in {s} differ only in upper and lower case: on many disks, such as the default of a Mac, these are one folder. Use one name for both, or remove one\n  '{s}':\n",
                .{ node.name, dep.name, dep.kind.sectionPrefix(), node.name },
            );
            for (node.requirements.items) |req| self.printChain(req.requester);
            std.debug.print("  '{s}':\n", .{dep.name});
            self.printChain(requester);
            return FetchError.DuplicateDependency;
        }

        // 2. In replay mode, the lockfile is authoritative: find the snapshot slot with equal slot_key.
        if (!allow_res and !self.snapshot.isLegacy()) {
            for (self.snapshot.entries.items) |*snap| {
                const snap_key = snap.slotKey() orelse continue;
                if (std.mem.eql(u8, &snap_key, &slot_key)) {
                    if (!self.resolved_nodes.contains(snap.name)) {
                        return .{ .use = snap.name };
                    }
                }
            }
        }

        // 3. Plain name check.
        if (self.resolved_nodes.getPtr(dep.name)) |occupant| {
            // Occupied by a DIFFERENT slot_key.
            if (is_root) {
                // In a partial run, a root cannot take a plain name held by a kept transitive slot
                // without renaming the kept slot -> escalate to full run.
                if (self.walk_filter.len > 0) return .escalate;
                return FetchError.DependencyVersionConflict;
            }
            if (isMultiSlotKind(dep.kind)) {
                if (dep.name.len > manifest.MAX_SUFFIXED_BASE_NAME_LEN) {
                    const holder = if (occupant.requirements.items.len > 0) occupant.requirements.items[0].requester else occupant.name;
                    return refuseLongSlotName(dep, holder, requester);
                }
                const suffixed = manifest.formatSuffixedSlotName(buf, dep.name, slot_key) catch return FetchError.MissingSourceField;
                if (!self.resolved_nodes.contains(suffixed)) return .{ .use = suffixed };
            }
            // Singleton conflict (backend/kernel with different slot_key).
            if (self.walk_filter.len > 0 and occupant.kept) {
                // Conflicting with a kept slot in a partial run -> escalate to full run.
                return .escalate;
            }
            if (allow_res) {
                // Restart Step 1: record the conflict, leave this edge unbound for the rest of
                // the walk, and finish the walk so later pins are seen.
                try self.recordConflict(dep, commit_id, dep.name, requester, want);
                return .conflict;
            }
            printVersionConflict(dep, occupant, requester, want);
            for (occupant.requirements.items) |req| self.printChain(req.requester);
            self.printChain(requester);
            return FetchError.DependencyVersionConflict;
        }

        // 4. Plain name is currently free in `resolved_nodes`.
        // Naming rule: a root's slot owns the plain name; otherwise the lock's holder keeps it.
        if (is_root) {
            return .{ .use = dep.name };
        }
        if (isMultiSlotKind(dep.kind) and !self.snapshot.isLegacy() and !self.free_names.contains(dep.name) and !(self.options.allow_update and self.update_filter.len == 0)) {
            if (self.snapshot.findEntry(dep.name)) |snap_holder| {
                if (snap_holder.slotKey()) |holder_key| {
                    // A name too long for a suffix takes the plain name: if the old version is still needed, its
                    // requester meets the refusal of a second version.
                    if (!std.mem.eql(u8, &holder_key, &slot_key) and dep.name.len <= manifest.MAX_SUFFIXED_BASE_NAME_LEN) {
                        // Yield plain name to the lock's existing holder so partial and full runs agree (M17).
                        const suffixed = manifest.formatSuffixedSlotName(buf, dep.name, slot_key) catch return FetchError.MissingSourceField;
                        if (!self.resolved_nodes.contains(suffixed)) return .{ .use = suffixed };
                    }
                }
            } else if (dep.name.len <= manifest.MAX_SUFFIXED_BASE_NAME_LEN) {
                // If snapshot holds THIS exact slot_key under its suffixed name (e.g. after `qpk remove`
                // dropped the plain-name sibling), keep its suffixed name for stability.
                const suffixed = manifest.formatSuffixedSlotName(buf, dep.name, slot_key) catch return FetchError.MissingSourceField;
                if (self.snapshot.findEntry(suffixed)) |snap_self| {
                    if (snap_self.slotKey()) |sk| {
                        if (std.mem.eql(u8, &sk, &slot_key)) return .{ .use = suffixed };
                    }
                }
            }
        }
        return .{ .use = dep.name };
    }

    fn recordConflict(
        self: *GraphResolver,
        dep: *const manifest.DepSpec,
        commit_id: []const u8,
        existing_slot: []const u8,
        requester: []const u8,
        want: []const u8,
    ) Allocator.Error!void {
        const a = self.allocator;
        {
            const dn = try a.dupe(u8, dep.name);
            errdefer a.free(dn);
            const es = try a.dupe(u8, existing_slot);
            errdefer a.free(es);
            const rq = try a.dupe(u8, requester);
            errdefer a.free(rq);
            const wn = try a.dupe(u8, want);
            errdefer a.free(wn);
            try self.conflicts.append(a, .{
                .dep_kind = dep.kind,
                .dep_name = dn,
                .existing_slot = es,
                .requester = rq,
                .want = wn,
            });
        }
        if (!self.conflict_groups.contains(commit_id)) {
            const g_dup = try a.dupe(u8, commit_id);
            errdefer a.free(g_dup);
            try self.conflict_groups.put(a, g_dup, {});
        }
    }

    fn recordLiveEdge(
        self: *GraphResolver,
        dep: *const manifest.DepSpec,
        commit_id: []const u8,
        requester_slot_key: [32]u8,
        bound: *const BoundEdge,
    ) FetchError!void {
        const a = self.allocator;
        const g_dup = try a.dupe(u8, commit_id);
        errdefer a.free(g_dup);
        const dn_dup = try a.dupe(u8, dep.name);
        errdefer a.free(dn_dup);
        const sd_dup = if (dep.subdir) |s| try a.dupe(u8, s) else null;
        errdefer if (sd_dup) |s| a.free(s);
        const repo_dup = if (dep.repo) |r| try a.dupe(u8, r) else null;
        errdefer if (repo_dup) |r| a.free(r);
        const url_dup: ?[]u8 = if (dep.source == .github or dep.source == .git)
            try depCloneUrlAlloc(a, dep)
        else
            null;
        errdefer if (url_dup) |u| a.free(u);
        const range_dup = if (dep.version) |v| try a.dupe(u8, v) else null;
        errdefer if (range_dup) |r| a.free(r);
        const pin_dup = if (dep.version == null and bound.commit != null) try a.dupe(u8, bound.commit.?) else null;
        errdefer if (pin_dup) |c| a.free(c);

        try self.live_edges.append(a, .{
            .group = g_dup,
            .requester_slot_key = requester_slot_key,
            .dep_name = dn_dup,
            .subdir = sd_dup,
            .repo = repo_dup,
            .git_url = url_dup,
            .source = dep.source,
            .range = range_dup,
            .pinned_commit = pin_dup,
        });
    }

    fn collectPeersAlloc(
        self: *const GraphResolver,
        dep: *const manifest.DepSpec,
        commit_id: []const u8,
    ) FetchError!std.ArrayListUnmanaged(semver.Range) {
        const a = self.allocator;
        var peers: std.ArrayListUnmanaged(semver.Range) = .empty;
        errdefer {
            for (peers.items) |*r| r.deinit(a);
            peers.deinit(a);
        }
        if (dep.version == null or (dep.source != .git and dep.source != .github)) return peers;
        for (self.frames.items) |frame| {
            for (frame.project.deps.items[frame.next..]) |*other| {
                if (skipsSourceOnlyChild(frame.parent_archive_kind, frame.parent_has_archive_sha, other)) continue;
                if (!std.mem.eql(u8, dep.name, other.name) or !other.matchesEndpoint(self.active_endpoint)) continue;
                const range = other.version orelse continue;
                const other_base = try manifest.baseIdentitySha256(a, other);
                defer a.free(other_base);
                const other_commit_id = try commitIdentity(a, &self.snapshot, other, other_base, frame.parent);
                if (!std.mem.eql(u8, commit_id, other_commit_id)) continue;
                // Peers are pending range edges of the group WITHOUT a matching snapshot record.
                const other_want = try manifest.formatEdgeWantAlloc(a, other);
                defer a.free(other_want);
                if (!self.edgeUpdateSkipped(frame.parent, other_commit_id, other_want)) {
                    if (findMatchingRecord(a, &self.snapshot, other, other_commit_id, frame.parent) != null) continue;
                }
                try peers.ensureUnusedCapacity(a, 1);
                peers.appendAssumeCapacity(semver.Range.parse(a, range) catch return FetchError.InvalidVersion);
            }
        }
        return peers;
    }

    /// True if a resolving walk puts new packages into the cache folder first. Otherwise they go straight
    /// into the stage, and the folder holds at most a signed release that a kept package is compared with.
    fn stagesInCache(self: *const GraphResolver) bool {
        return !self.options.run_builds and self.options.request == null and self.options.install_weight == null;
    }

    fn ensureStagedCacheRoot(self: *GraphResolver) FetchError![]const u8 {
        if (self.staged_cache_root) |dir| return dir;
        const staging_parent = try store.storeSubPath(self.allocator, self.options.store_root, ".staging");
        defer self.allocator.free(staging_parent);
        const dir = try makeUniqueStagingDirIn(self.allocator, self.io, staging_parent, "walkcache", "slots");
        self.staged_cache_root = dir;
        return dir;
    }

    /// Notes that the slot needs the signed release behind `tag`, and starts the walk again.
    fn requireSignedSlot(self: *GraphResolver, slot_key_hex: []const u8, tag: []const u8) Allocator.Error!void {
        const a = self.allocator;
        try self.signed_slots.ensureUnusedCapacity(a, 1);
        const key = try a.dupe(u8, slot_key_hex);
        errdefer a.free(key);
        const tag_d = try a.dupe(u8, tag);
        if (self.signed_slots.fetchRemove(slot_key_hex)) |old| {
            a.free(old.key);
            a.free(old.value);
        }
        self.signed_slots.putAssumeCapacity(key, tag_d);
        self.start_over = true;
    }

    fn clearKeyLines(self: *GraphResolver) void {
        var it = self.key_lines.iterator();
        while (it.next()) |kv| {
            self.allocator.free(kv.key_ptr.*);
            kv.value_ptr.deinit(self.allocator);
        }
        self.key_lines.clearRetainingCapacity();
    }

    fn linesOf(self: *const GraphResolver, slot_key_hex: []const u8) []const trust.KeyLine {
        return if (self.key_lines.getPtr(slot_key_hex)) |keys| keys.lines.items else &.{};
    }

    fn checksKeys(self: *const GraphResolver, slot_key_hex: []const u8) bool {
        return if (self.key_lines.getPtr(slot_key_hex)) |keys| keys.check else false;
    }

    /// Whether the lock can come from a time before `dep` named its keys. A lock holds the text of the project's own
    /// dependencies, and the files of each parent, with the keys in them. So it satisfied those when it was written.
    fn mustCheckKeys(self: *const GraphResolver, dep: *const manifest.DepSpec, requester: []const u8) FetchError!bool {
        if (self.options.expected_fingerprint != null) return false;
        if (self.options.allow_resolution or self.options.compare_lock != null) return true;
        if (!manifest.isRootFrom(requester)) return false;
        const now = try requestDigest(self.allocator, self.root_manifest, dep, self.active_endpoint, self.options);
        for (self.snapshot.entries.items) |*entry| {
            if (entry.kind != dep.kind or !std.mem.eql(u8, manifest.packageBaseName(entry.name), dep.name)) continue;
            for (entry.edges.items) |*edge| {
                const then = edge.request_sha256 orelse continue;
                if (std.mem.eql(u8, edge.from, requester) and std.mem.eql(u8, &then, &now)) return false;
            }
        }
        return true;
    }

    /// Notes the keys that `dep` names for the slot. Nothing is noted for a commit that the user wrote.
    fn noteKeys(self: *GraphResolver, dep: *const manifest.DepSpec, requester: []const u8, bound: *const BoundEdge, slot_key_hex: []const u8) FetchError!void {
        if (dep.publisher_keys.items.len == 0) return;
        const a = self.allocator;
        if (self.pinsCommit(dep, bound)) return;
        // The manifest allows the keys only beside a `version:`, which always finds a tag.
        const tag = bound.tag orelse return FetchError.UnboundEdge;
        // The user's own manifest, or a package that this walk has filled before its dependencies.
        const trusted = if (manifest.isRootFrom(requester)) true else if (self.resolved_nodes.getPtr(requester)) |parent| parent.facts.trusted else false;
        var line = trust.KeyLine.init(a, requester, dep.publisher_keys.items, trusted) catch |err|
            return if (err == error.OutOfMemory) FetchError.OutOfMemory else FetchError.InvalidTransitiveManifest;
        errdefer line.deinit(a);
        const check = try self.mustCheckKeys(dep, requester);
        if (self.key_lines.getPtr(slot_key_hex)) |keys| {
            keys.check = keys.check or check;
            for (keys.lines.items) |*known| if (known.eql(&line)) return line.deinit(a);
            return keys.lines.append(a, line);
        }
        try self.key_lines.ensureUnusedCapacity(a, 1);
        const key = try a.dupe(u8, slot_key_hex);
        errdefer a.free(key);
        var keys: SlotKeys = .{ .tag = try a.dupe(u8, tag), .check = check };
        errdefer a.free(keys.tag);
        try keys.lines.append(a, line);
        self.key_lines.putAssumeCapacity(key, keys);
    }

    /// Whether the user's own manifest names the commit of this edge in full.
    fn pinsCommit(self: *const GraphResolver, dep: *const manifest.DepSpec, bound: *const BoundEdge) bool {
        return pinnedByUser(self.root_manifest.deps.items, publisherSlug(dep) orelse return false, bound.commit orelse return false);
    }

    /// During a walk, the version in the old lock keeps the plain name, because someone may still need it. If
    /// nobody did, the version that is left must have that name: build files look for it there. True: walk again.
    fn freeUnusedNames(self: *GraphResolver) FetchError!bool {
        const a = self.allocator;
        var again = false;
        for (self.walk_lock.entries.items) |*e| {
            const name = manifest.packageBaseName(e.name);
            if (!isSecondVersion(e) or self.free_names.contains(name)) continue;
            // A partial run does not rename what it keeps.
            if (self.resolved_nodes.getPtr(e.name)) |node| if (node.kept) continue;
            if (self.walk_lock.findEntry(name)) |plain| if (plain.edges.items.len > 0) continue;
            try self.free_names.ensureUnusedCapacity(a, 1);
            self.free_names.putAssumeCapacity(try a.dupe(u8, name), {});
            again = true;
            if (self.stagesInCache()) continue;
            // This walk has put the files into the stage already, under the name that they lose.
            const path = try store.packagePath(a, self.options.store_root, e.kind, e.name);
            defer a.free(path);
            try deleteRelTreeFsopen(a, path);
            if (self.options.stage_receipt) |rec| rec.remove(e.kind, e.name);
        }
        return again;
    }

    /// The manifest that counts, by its lock entry, for the package `slot_name` in `store_root` that
    /// `dep` asked for, with the files that it names.
    fn slotManifest(a: Allocator, store_root: []const u8, slot_name: []const u8, entry: *const manifest.LockEntry, dep: *const manifest.DepSpec) FetchError!?manifest.Manifest {
        var opened_stage = try store.Store.openRoot(a, store_root);
        defer opened_stage.deinit(a);
        const stage_store = switch (opened_stage) {
            .ok => |*s| s,
            .wrong_type => return FetchError.PathEscape,
            .missing, .unreadable => return FetchError.IoFailed,
        };
        var opened_pkg = try stage_store.openPackage(dep.kind, slot_name);
        defer opened_pkg.deinit(a);
        const pkg_dir = switch (opened_pkg) {
            .ok => |*d| d,
            .wrong_type => return FetchError.PathEscape,
            .missing, .unreadable => return FetchError.IoFailed,
        };
        var m = (dep_manifest.installedManifest(a, pkg_dir, entry) catch |err| return switch (err) {
            error.OutOfMemory => FetchError.OutOfMemory,
            error.InvalidSubdir => FetchError.InvalidSubdir,
            error.InvalidVersion => FetchError.InvalidVersion,
            else => FetchError.InvalidTransitiveManifest,
        }) orelse return null;
        errdefer m.deinit();
        try dep_manifest.bindToPackage(a, &m, .{
            .source = dep.source,
            .path = dep.path,
            .subdir = dep.subdir,
            .adapter_kind = entry.adapter,
        }, pkg_dir.fd);
        return m;
    }

    /// Options for a fetch into the resolver's cache, where a slot is stored under its key.
    fn cacheFetchOptions(self: *GraphResolver, bound: *const BoundEdge, cache_root: []const u8, slot_key_hex: []const u8, build_name: []const u8, declared_by_package: bool) InstallOptions {
        return .{
            .key_lines = self.linesOf(slot_key_hex),
            .check_keys = self.checksKeys(slot_key_hex),
            .store_name = slot_key_hex,
            .declared_by_package = declared_by_package,
            .bound = bound,
            .publishers = self.knownPublishers(),
            .compare_lock = self.options.compare_lock,
            .allow_update = self.options.allow_update,
            .allow_resolution = self.options.allow_resolution and self.options.expected_fingerprint == null,
            .expected_fingerprint = self.options.expected_fingerprint,
            .hf_api_base = self.options.hf_api_base,
            .hf_partial_dir = self.options.hf_partial_dir,
            .build_dir = self.options.build_dir,
            .lock_fd = self.options.lock_fd,
            .store_root = cache_root,
            .run_builds = false,
            .build_name = build_name,
            .report_skipped_builds = self.options.report_skipped_builds,
            .approval = self.options.approval,
            .enforce_approval = self.options.enforce_approval,
            .request = null,
            .target_triple = self.options.target_triple,
            .section_key = self.options.section_key,
            .sort_lists = self.options.sort_lists,
            .inputs_digest = self.options.inputs_digest,
            .tool_env = self.options.tool_env,
            .home_env = self.options.home_env,
            .user_scope = self.options.user_scope,
            .build_path = self.options.build_path,
            .machine = self.options.machine,
            .git_listings = self.gitListings(),
            .hf_revisions = self.hfRevisions(),
            .release_listings = self.releaseListings(),
            .global_store = self.options.global_store,
            .offline = self.options.offline,
            .clone_mode_reported = self.options.clone_mode_reported,
            .github_api_url = self.options.github_api_url,
            .from_source = self.options.from_source,
            .prebuilt_host = self.options.prebuilt_host,
            .section_build_mode = self.options.section_build_mode,
        };
    }

    fn drain(self: *GraphResolver) FetchError!void {
        while (self.frames.items.len > 0) {
            if (self.walkStopped()) return;
            const frame = &self.frames.items[self.frames.items.len - 1];
            if (frame.next == frame.project.deps.items.len) {
                frame.deinit(self.allocator);
                _ = self.frames.pop();
                continue;
            }
            const child = &frame.project.deps.items[frame.next];
            const parent = frame.parent;
            const parent_sk = frame.parent_slot_key;
            const parent_ak = frame.parent_archive_kind;
            const parent_has_asha = frame.parent_has_archive_sha;
            const parent_tag = frame.parent_tag;
            frame.next += 1;
            if (skipsSourceOnlyChild(parent_ak, parent_has_asha, child)) continue;
            if (child.optional) {
                const explicitly_selected = if (self.options.install_weight) |sw|
                    sw.is_transitive and std.mem.eql(u8, sw.requester_from, parent) and std.mem.eql(u8, sw.dep.name, child.name)
                else
                    false;
                if (!explicitly_selected and !self.snapshotHasOptionalDep(child, parent)) continue;
            }
            const parent_policy_prebuilt = parent_ak == .prebuilt or (parent_ak == null and parent_has_asha);
            try self.visitDep(child, parent, parent_sk, true, parent_policy_prebuilt, parent_tag);
        }
    }

    /// A plain name must mean one package. If another package brings a different one with the name that
    /// the registry just gave a meaning, `qpk approve <name>` would not say which one it is for.
    fn refuseTakenRegistryName(self: *const GraphResolver, dep: *const manifest.DepSpec, base_id: []const u8, requester: []const u8) FetchError!void {
        const a = self.allocator;
        for (self.options.registry_names) |name| {
            if (!std.mem.eql(u8, name, dep.name)) continue;
            const root = self.root_manifest.findDepConst(name) orelse continue;
            const root_base = try manifest.baseIdentitySha256(a, root);
            defer a.free(root_base);
            if (std.mem.eql(u8, root_base, base_id)) continue;
            const root_source = try root.formatSourceDisplayAlloc(a);
            defer a.free(root_source);
            const dep_source = try dep.formatSourceDisplayAlloc(a);
            defer a.free(dep_source);
            std.debug.print(
                "qpk: the registry says that '{s}' is {s}, but '{s}' needs another package with this name: {s}\n  Nothing is changed. To have both, give the new one another name:  {f}\n",
                .{ name, root_source, requester, dep_source, process_scope.here(&.{.{ .id = .add, .args = &.{ root_source, "--name", "<other-name>" } }}).bare() },
            );
            return FetchError.RegistryNameTaken;
        }
    }

    fn visitDep(
        self: *GraphResolver,
        dep: *const manifest.DepSpec,
        requester_from: []const u8,
        requester_slot_key: [32]u8,
        is_transitive: bool,
        parent_policy_prebuilt: bool,
        parent_tag: ?[]const u8,
    ) FetchError!void {
        const a = self.allocator;
        if (!manifest.isSafeName(dep.name)) return FetchError.MissingSourceField;
        if (!dep.matchesEndpoint(self.active_endpoint)) {
            reportUnsupportedEndpoint(dep, self.active_endpoint);
            return;
        }
        if (is_transitive) try dep_manifest.checkDeclaredByPackage(dep, requester_from);
        // Weights can be very large, and the install that follows downloads them.
        if (dep.kind == .weight) {
            if (self.options.look_only) return;
            if (self.options.request) |request| {
                const is_named = std.mem.eql(u8, request.name, dep.name) or selected(self.update_filter, dep.name);
                if (self.walk_filter.len == 0 and !is_named and !self.weightMayBuild(dep)) return;
            }
        }
        if (dep.subdir) |sd| {
            if (!manifest.isSafeSubdir(sd)) return FetchError.InvalidSubdir;
        }
        if (dep.version) |vr| {
            var parsed_r = semver.Range.parse(a, vr) catch return FetchError.InvalidVersion;
            parsed_r.deinit(a);
        }

        const base_id = try manifest.baseIdentitySha256(a, dep);
        defer a.free(base_id);
        // `base_id` stands for the content of the slot, `commit_id` for the choice of its commit.
        const commit_id = try commitIdentity(a, &self.snapshot, dep, base_id, requester_from);
        const want = try manifest.formatEdgeWantAlloc(a, dep);
        defer a.free(want);
        if (is_transitive) try self.refuseTakenRegistryName(dep, base_id, requester_from);

        const allow_res = self.options.allow_resolution and self.options.expected_fingerprint == null;

        // Gather tiers for single-owner `bindEdge` BEFORE `slot()` runs!
        const ta_slice: []const []const u8 = if (self.tier_a.get(commit_id)) |list| list.items else &.{};
        const tc_slice: []const []const u8 = if (self.tier_c.get(commit_id)) |list| list.items else &.{};
        var tb_list = if (allow_res and dep.version != null and (dep.source == .github or dep.source == .git))
            try self.collectTierBAlloc(dep, commit_id)
        else
            CommitList.empty;
        defer freeCommitList(a, &tb_list);

        var peers = if (allow_res and dep.version != null and (dep.source == .github or dep.source == .git))
            try self.collectPeersAlloc(dep, commit_id)
        else
            std.ArrayListUnmanaged(semver.Range).empty;
        defer {
            for (peers.items) |*r| r.deinit(a);
            peers.deinit(a);
        }

        var bound = bindEdge(
            a,
            self.io,
            &self.snapshot,
            dep,
            commit_id,
            requester_from,
            allow_res,
            .{
                .publishers = self.knownPublishers(),
                .pins = self.root_manifest.deps.items,
                .tier_a = ta_slice,
                .tier_b = tb_list.items,
                .tier_c = tc_slice,
                .peers = peers.items,
                .update_skip = self.edgeUpdateSkipped(requester_from, commit_id, want),
                .github_api_url = self.options.github_api_url,
                .release_listings = self.releaseListings(),
            },
            self.gitListings(),
            self.hfRevisions(),
            self.options.hf_api_base,
            self.options.tool_env,
        ) catch |err| {
            if (err == FetchError.VersionResolutionFailed and is_transitive and parent_policy_prebuilt) {
                if (parent_tag) |pt| {
                    std.debug.print(
                        "qpk: ready-built package '{s}' ({s}) declares dependency '{s}' which cannot be resolved by an end user; the publisher must mark '{s}' with `source_only: true` in quickpack.yaml or publish a matching release\n",
                        .{ requester_from, pt, dep.name, dep.name },
                    );
                } else {
                    std.debug.print(
                        "qpk: ready-built package '{s}' declares dependency '{s}' which cannot be resolved by an end user; the publisher must mark '{s}' with `source_only: true` in quickpack.yaml or publish a matching release\n",
                        .{ requester_from, dep.name, dep.name },
                    );
                }
            }
            return err;
        };
        defer bound.deinit(a);

        // Record this edge as live for the current walk (even if `slot()` records a singleton conflict).
        if (allow_res) {
            try self.recordLiveEdge(dep, commit_id, requester_slot_key, &bound);
            // Tier (c): bindings made in this run only, without a matching record.
            if (!bound.from_record) {
                if (bound.commit) |c| {
                    try addUniqueCommit(a, &self.tier_c, commit_id, c);
                }
            }
        }

        const slot_key = manifest.slotKeyDigest(base_id, bound.commit);
        const slot_key_hex_arr = std.fmt.bytesToHex(slot_key, .lower);
        const slot_key_hex: []const u8 = &slot_key_hex_arr;
        if (self.signed_slots.get(slot_key_hex)) |tag| {
            bound.source = .signed_release;
            if (bound.tag == null) bound.tag = try a.dupe(u8, tag);
        }
        try self.noteKeys(dep, requester_from, &bound, slot_key_hex);
        if (bound.tag == null) if (self.key_lines.getPtr(slot_key_hex)) |keys| {
            bound.tag = try a.dupe(u8, keys.tag);
        };
        const need: SlotNeed = .of(dep, bound.source, if (self.checksKeys(slot_key_hex)) self.linesOf(slot_key_hex) else &.{});
        var buf: [128]u8 = undefined;
        const chosen = try self.slot(dep, commit_id, slot_key, requester_from, want, is_transitive, &buf);
        const key: []const u8 = switch (chosen) {
            .use => |k| k,
            .conflict => return, // Restart Step 1: leave unbound, finish walk.
            .escalate => {
                self.needs_escalation = true;
                return;
            },
        };

        const req_sha: ?[64]u8 = if (!is_transitive)
            try requestDigest(a, self.root_manifest, dep, self.active_endpoint, self.options)
        else
            null;

        if (self.resolved_nodes.getPtr(key)) |existing| {
            // Non-git M26 check: even when sharing an existing path/url/hf slot, a declared range must hold.
            try self.checkNonGitRangeOnExisting(dep, existing, requester_from);
            // A replay installs what the lock names, so it asks only about keys that the lock does not know.
            if (allow_res or need.lines.len > 0) {
                if (existing.kept) {
                    // A kept package was there before this run, so find out what is asked about it.
                    const kept_entry = self.walk_lock.findEntry(key) orelse return FetchError.IoFailed;
                    var kept_m = try slotManifest(a, self.options.store_root, key, kept_entry, dep);
                    defer if (kept_m) |*m| m.deinit();
                    if (kept_m) |*m| existing.facts.internal = !m.standalone;
                    // Only the full run knows everyone who uses the package, and so if it is built.
                    const named = !is_transitive or kept_entry.rootEdge() != null;
                    const wants_build = self.buildCommandFor(dep, if (kept_m) |*m| m else null, named) != null;
                    // An approval covers what the same command builds.
                    const mode: manifest.BuildMode = if (self.options.run_builds or self.options.request != null) .build else self.options.section_build_mode;
                    if (kept_entry.built != manifest.deriveEntryBuilt(mode, wants_build, false)) {
                        self.needs_escalation = true;
                        return;
                    }
                    if (mayServe(existing.facts, need) == .not_signed) {
                        // The signed release must hold the same files: a partial run never changes the
                        // lock entry of a package that the user did not name.
                        var options = self.cacheFetchOptions(&bound, try self.ensureStagedCacheRoot(), slot_key_hex, key, is_transitive);
                        options.facts = &existing.facts;
                        var signed = try installDepWithOptions(a, self.io, dep, self.active_endpoint, options);
                        defer signed.deinit(a);
                        existing.checked_lines = need.lines.len;
                        if (!optStrEql(signed.prepared_sha256, kept_entry.prepared_sha256)) {
                            std.debug.print(
                                "qpk: '{s}' in '{s}' needs the signed release, which holds other files than the installed package at commit {s}\n",
                                .{ dep.name, manifest.displayFrom(requester_from), bound.commit orelse "unknown" },
                            );
                            if (self.options.take_signed_files) |how| {
                                std.debug.print("  {s}.\n", .{how});
                            } else {
                                std.debug.print("  To take the signed files, run {f} without a name.\n", .{process_scope.here(&.{.{ .id = .update }})});
                            }
                            return FetchError.HashMismatch;
                        }
                    }
                }
                switch (mayServe(existing.facts, need)) {
                    .yes => {},
                    .not_signed => {
                        // The lines stay for the next walk. A slot without one needs the key that qpk knows.
                        if (need.lines.len == 0) return self.requireSignedSlot(slot_key_hex, bound.tag orelse return FetchError.UnboundEdge);
                        if (need.lines.len <= existing.checked_lines) {
                            trust.printRefusedSigner(publisherSlug(dep) orelse dep.name, null, need.lines);
                            return FetchError.InvalidReleaseSignature;
                        }
                        self.start_over = true;
                        return;
                    },
                    .other_key => {
                        trust.printRefusedSigner(publisherSlug(dep) orelse dep.name, &existing.facts.signer.?, need.lines);
                        return FetchError.InvalidReleaseSignature;
                    },
                    .not_standalone => return refuseInternal(dep.name),
                }
            }
            if (!dep.source_only) existing.source_only = false;
            try existing.appendRequirement(a, requester_from, want);
            const locked = self.walk_lock.findEntryMut(key) orelse return FetchError.IoFailed;
            const edge_from = try a.dupe(u8, requester_from);
            errdefer a.free(edge_from);
            const edge_want = try a.dupe(u8, want);
            errdefer a.free(edge_want);
            const edge_tag = if (bound.edgeTag(dep)) |t| try a.dupe(u8, t) else null;
            errdefer if (edge_tag) |t| a.free(t);
            try locked.addEdge(a, .{
                .from = edge_from,
                .want = edge_want,
                .tag = edge_tag,
                .request_sha256 = req_sha,
            });
            return;
        }

        const verb = if (self.options.look_only) "reading" else if (self.options.allow_update) "updating" else "installing";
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

        const use_walk_cache = allow_res and self.stagesInCache();

        // Extract locked `prepared_sha256` / `source_sha256` from the snapshot for the exact
        // same `(slot_key, kind, source)` so `installDepWithOptions` can reuse `store/src/`
        // without re-fetching over the network (#1272).
        var locked_prep: ?[64]u8 = null;
        var locked_src: ?[64]u8 = null;
        var locked_entry: ?*const manifest.LockEntry = null;
        var locked_tag: ?[]const u8 = null;
        var locked_archive_name: ?[]const u8 = null;
        var locked_archive_kind: ?manifest.ArchiveKind = null;
        var locked_archive_sha: ?[]const u8 = null;
        var locked_built: ?bool = null;
        var compare_source: ?[64]u8 = null;
        var compare_unconfirmed = false;
        // If the patches changed, only the release of the locked commit still holds: its tag and archive.
        const same_patches = std.mem.eql(u8, commit_id, base_id);
        const locked_key = manifest.slotKeyDigest(commit_id, bound.commit);
        if (!self.options.allow_update) {
            for (self.snapshot.entries.items) |*se| {
                if (se.kind != dep.kind or se.source != dep.source) continue;
                const sk = se.slotKey() orelse continue;
                if (!std.mem.eql(u8, &sk, &locked_key)) continue;
                locked_tag = se.tag;
                locked_archive_sha = se.archive_sha256;
                if (self.options.compare_lock != null) {
                    // Only an edge or an archive can confirm the tag; else the derived entry has none.
                    if (se.archive_sha256 == null) if (se.tag) |tag| {
                        for (se.edges.items) |*edge| {
                            if (optStrEql(edge.tag, tag)) break;
                        } else locked_tag = null;
                    };
                    if (same_patches) {
                        // Which archive the user chose. `matchesLockedArchive` compares its digest.
                        locked_archive_name = se.archive_name;
                        locked_archive_kind = se.archive_kind;
                    }
                    // A commit that is not from the lock was looked up just now.
                    if (!bound.from_record or dep.source == .url or dep.source == .path) break;
                    const commit = bound.commit orelse break;
                    const location = try depNormalizedLocationAlloc(a, dep);
                    defer a.free(location);
                    const confirmed = try confirmCommit(a, self.io, dep.name, location, commit, se.edges.items, self.gitListings(), self.options.tool_env, false);
                    const digest = lockedSourceDigest(se) orelse {
                        if (confirmed != .yes) return refuseLockedCommit(dep.name, commit, if (confirmed == .no) .no_digest else .tags_unread);
                        break;
                    };
                    if (std.mem.startsWith(u8, digest, manifest.TREE_DIGEST_PREFIX)) {
                        const hex = digest[manifest.TREE_DIGEST_PREFIX.len..];
                        if (manifest.validDigest(hex)) {
                            compare_source = hex[0..64].*;
                            compare_unconfirmed = confirmed != .yes;
                        }
                    }
                    break;
                }
                if (!same_patches) break;
                if (se.prepared_sha256) |pstr| {
                    if (std.mem.startsWith(u8, pstr, manifest.TREE_DIGEST_PREFIX)) {
                        const hex = pstr[manifest.TREE_DIGEST_PREFIX.len..];
                        if (manifest.validDigest(hex)) locked_prep = hex[0..64].*;
                    }
                }
                if (se.source_sha256) |sstr| {
                    if (std.mem.startsWith(u8, sstr, manifest.TREE_DIGEST_PREFIX)) {
                        const hex = sstr[manifest.TREE_DIGEST_PREFIX.len..];
                        if (manifest.validDigest(hex)) locked_src = hex[0..64].*;
                    }
                } else if (locked_prep != null and se.patches.items.len == 0 and se.adapter == null) {
                    locked_src = locked_prep;
                }
                locked_entry = se;
                locked_archive_name = se.archive_name;
                locked_archive_kind = se.archive_kind;
                locked_built = se.built;
                break;
            }
        }

        var lock_ent: manifest.LockEntry = undefined;
        var lock_owned = false;
        errdefer if (lock_owned) lock_ent.deinit(a);
        var non_git_ver: ?[]u8 = null;
        errdefer if (non_git_ver) |v| a.free(v);
        var manifest_store_root: []const u8 = self.options.store_root;
        var manifest_pkg_name: []const u8 = key;
        var offline_miss_digest: [64]u8 = @splat('0');
        var facts: SlotFacts = .{};

        if (use_walk_cache) {
            const cache_root = try self.ensureStagedCacheRoot();
            manifest_store_root = cache_root;
            manifest_pkg_name = slot_key_hex;
            if (self.staged_cache.getPtr(slot_key_hex)) |cached| {
                // The fetch of this dependency decides again, and refuses if it must.
                if (mayServe(cached.facts, need) != .yes) {
                    var dropped = self.staged_cache.fetchRemove(slot_key_hex).?;
                    a.free(dropped.key);
                    dropped.value.deinit(a);
                }
            }
            if (self.staged_cache.getPtr(slot_key_hex)) |cached| {
                // Reuse staged tree across restart walks (0 extra fetches/scans/hashes)!
                facts = cached.facts;
                lock_ent = try cached.entry.clone(a);
                lock_owned = true;
                const new_name = try a.dupe(u8, key);
                a.free(lock_ent.name);
                lock_ent.name = new_name;
                if (cached.non_git_declared_version) |v| non_git_ver = try a.dupe(u8, v);
                // Re-check non-git version range against cached package if this edge has a range.
                if (dep.version != null and dep.source != .github and dep.source != .git) {
                    const got_ver = non_git_ver orelse return FetchError.VersionResolutionFailed;
                    if (!(semver.satisfies(a, got_ver, dep.version.?) catch return FetchError.InvalidVersion)) {
                        return FetchError.VersionResolutionFailed;
                    }
                }
            } else {
                if (self.walk_cache_receipt == null) {
                    self.walk_cache_receipt = receipt_mod.Receipt.init(a);
                }
                var options = self.cacheFetchOptions(&bound, cache_root, slot_key_hex, key, is_transitive);
                options.pending_builds = &self.pending_builds;
                options.stage_receipt = &self.walk_cache_receipt.?;
                options.compare_source_sha256 = compare_source;
                options.compare_unconfirmed = compare_unconfirmed;
                options.locked_prepared_sha256 = locked_prep;
                options.locked_source_sha256 = locked_src;
                options.locked_entry = locked_entry;
                options.locked_tag = locked_tag;
                options.locked_archive_name = locked_archive_name;
                options.locked_archive_kind = locked_archive_kind;
                options.locked_archive_sha256 = locked_archive_sha;
                options.locked_built = locked_built;
                options.offline_miss_digest = &offline_miss_digest;
                options.facts = &facts;
                var staged = installDepWithOptions(a, self.io, dep, self.active_endpoint, options) catch |err| {
                    if (err == FetchError.StoreMiss) self.reportOfflineStoreMiss(&offline_miss_digest, requester_from, key);
                    return err;
                };
                errdefer staged.deinit(a);
                const ngv = if (dep.source != .github and dep.source != .git)
                    self.readNonGitDeclaredVersionAlloc(
                        cache_root,
                        dep.kind,
                        slot_key_hex,
                        &staged,
                    )
                else
                    null;
                errdefer if (ngv) |v| a.free(v);

                // Clone for this walk and keep original in `staged_cache`.
                lock_ent = try staged.clone(a);
                lock_owned = true;
                const new_name = try a.dupe(u8, key);
                a.free(lock_ent.name);
                lock_ent.name = new_name;
                if (ngv) |v| non_git_ver = try a.dupe(u8, v);

                const ck = try a.dupe(u8, slot_key_hex);
                errdefer a.free(ck);
                try self.staged_cache.put(a, ck, .{
                    .entry = staged,
                    .non_git_declared_version = ngv,
                    .facts = facts,
                });
            }
        } else {
            // When `use_walk_cache` is off (e.g. `install --weight`), `GraphResolver.execute`
            // can still run a fixed-point restart walk after Walk 1 records a pinned commit
            // in `tier_a`. Cache already-installed direct slots for this exact `(slot_key, key)`
            // in `stage` so restart walks never re-download multi-GiB weight packs twice.
            const use_direct_cache = allow_res and self.options.request == null and dep.kind == .weight;
            const direct_cache_key: ?[]u8 = if (use_direct_cache)
                try std.fmt.allocPrint(a, "{s}\x00{s}", .{ slot_key_hex, key })
            else
                null;
            defer if (direct_cache_key) |dk| a.free(dk);

            if (direct_cache_key) |dk| if (self.staged_cache.getPtr(dk)) |cached| if (mayServe(cached.facts, need) != .yes) {
                var dropped = self.staged_cache.fetchRemove(dk).?;
                a.free(dropped.key);
                dropped.value.deinit(a);
            };
            if (direct_cache_key != null and self.staged_cache.getPtr(direct_cache_key.?) != null) {
                const cached = self.staged_cache.getPtr(direct_cache_key.?).?;
                facts = cached.facts;
                lock_ent = try cached.entry.clone(a);
                lock_owned = true;
                if (cached.non_git_declared_version) |v| non_git_ver = try a.dupe(u8, v);
                if (dep.version != null and dep.source != .github and dep.source != .git) {
                    const got_ver = non_git_ver orelse return FetchError.VersionResolutionFailed;
                    if (!(semver.satisfies(a, got_ver, dep.version.?) catch return FetchError.InvalidVersion)) {
                        return FetchError.VersionResolutionFailed;
                    }
                }
            } else {
                lock_ent = installDepWithOptions(a, self.io, dep, self.active_endpoint, .{
                    .key_lines = self.linesOf(slot_key_hex),
                    .check_keys = self.checksKeys(slot_key_hex),
                    .store_name = key,
                    .declared_by_package = is_transitive,
                    .bound = &bound,
                    .publishers = self.knownPublishers(),
                    .allow_update = self.options.allow_update,
                    .allow_resolution = allow_res,
                    .expected_fingerprint = self.options.expected_fingerprint,
                    .hf_api_base = self.options.hf_api_base,
                    .hf_partial_dir = self.options.hf_partial_dir,
                    .build_dir = self.options.build_dir,
                    .lock_fd = self.options.lock_fd,
                    .store_root = self.options.store_root,
                    .run_builds = self.options.run_builds,
                    .reuse_builds = self.options.reuse_builds,
                    .report_skipped_builds = self.options.report_skipped_builds,
                    .approval = self.options.approval,
                    .explicit_allow_builds = self.options.explicit_allow_builds,
                    .any_ran_build = self.options.any_ran_build,
                    .prompt_approval = self.options.prompt_approval,
                    .enforce_approval = self.options.enforce_approval,
                    .request = self.options.request,
                    .target_triple = self.options.target_triple,
                    .section_key = self.options.section_key,
                    .sort_lists = self.options.sort_lists,
                    .inputs_digest = self.options.inputs_digest,
                    .tool_env = self.options.tool_env,
                    .home_env = self.options.home_env,
                    .user_scope = self.options.user_scope,
                    .build_path = self.options.build_path,
                    .machine = self.options.machine,
                    .git_listings = self.gitListings(),
                    .hf_revisions = self.hfRevisions(),
                    .release_listings = self.releaseListings(),
                    .rebuild = self.options.rebuild,
                    .global_store = self.options.global_store,
                    .offline = self.options.offline,
                    .stage_receipt = self.options.stage_receipt,
                    .clone_mode_reported = self.options.clone_mode_reported,
                    .rebuilt_refreshes = self.options.rebuilt_refreshes,
                    .compare_lock = self.options.compare_lock,
                    .compare_source_sha256 = compare_source,
                    .compare_unconfirmed = compare_unconfirmed,
                    .locked_prepared_sha256 = locked_prep,
                    .locked_source_sha256 = locked_src,
                    .locked_entry = locked_entry,
                    .github_api_url = self.options.github_api_url,
                    .from_source = self.options.from_source,
                    .prebuilt_host = self.options.prebuilt_host,
                    .locked_tag = locked_tag,
                    .locked_archive_name = locked_archive_name,
                    .locked_archive_kind = locked_archive_kind,
                    .locked_archive_sha256 = locked_archive_sha,
                    .section_build_mode = self.options.section_build_mode,
                    .locked_built = locked_built,
                    .offline_miss_digest = &offline_miss_digest,
                    .facts = &facts,
                    .pending_builds = &self.pending_builds,
                }) catch |err| {
                    if (err == FetchError.StoreMiss) self.reportOfflineStoreMiss(&offline_miss_digest, requester_from, key);
                    return err;
                };
                lock_owned = true;
                if (dep.source != .github and dep.source != .git) {
                    non_git_ver = self.readNonGitDeclaredVersionAlloc(
                        self.options.store_root,
                        dep.kind,
                        key,
                        &lock_ent,
                    );
                }
                if (direct_cache_key) |dk| {
                    const ck = try a.dupe(u8, dk);
                    errdefer a.free(ck);
                    var ent_copy = try lock_ent.clone(a);
                    errdefer ent_copy.deinit(a);
                    const ngv_copy = if (non_git_ver) |v| try a.dupe(u8, v) else null;
                    errdefer if (ngv_copy) |v| a.free(v);
                    try self.staged_cache.put(a, ck, .{
                        .entry = ent_copy,
                        .non_git_declared_version = ngv_copy,
                        .facts = facts,
                    });
                }
            }
        }
        if (use_walk_cache) {
            if (self.options.stage_receipt) |rec| {
                rec.remove(dep.kind, key);
            }
        }

        // Attach the edge record to `lock_ent`.
        {
            const edge_from = try a.dupe(u8, requester_from);
            errdefer a.free(edge_from);
            const edge_want = try a.dupe(u8, want);
            errdefer a.free(edge_want);
            const edge_tag = if (bound.edgeTag(dep)) |t| try a.dupe(u8, t) else null;
            errdefer if (edge_tag) |t| a.free(t);
            try lock_ent.addEdge(a, .{
                .from = edge_from,
                .want = edge_want,
                .tag = edge_tag,
                .request_sha256 = req_sha,
            });
        }

        const key_owned = try a.dupe(u8, key);
        var key_transferred = false;
        errdefer if (!key_transferred) a.free(key_owned);

        const installed_rel = try store.lockInstallPath(a, lock_ent.kind, lock_ent.name);
        defer a.free(installed_rel);

        if (self.pinsCommit(dep, &bound)) facts.trusted = true;
        var node: ResolvedNode = blk_node: {
            const node_name = try a.dupe(u8, dep.name);
            errdefer a.free(node_name);
            const node_base = try a.dupe(u8, base_id);
            errdefer a.free(node_base);
            const node_com = if (bound.commit) |c| try a.dupe(u8, c) else null;
            break :blk_node .{
                .slot_key = slot_key,
                .base_id = node_base,
                .commit = node_com,
                .name = node_name,
                .kind = dep.kind,
                .source = dep.source,
                .kept = false,
                .source_only = dep.source_only,
                .consumer_build = self.buildCommandFor(dep, null, false) != null,
                .non_git_declared_version = non_git_ver,
                .facts = facts,
                .checked_lines = need.lines.len,
            };
        };
        non_git_ver = null;
        var node_transferred = false;
        errdefer if (!node_transferred) node.deinit(a);
        try node.appendRequirement(a, requester_from, want);

        const display_hex = if (manifest.parseTreeDigest(lock_ent.sha256)) |td| td.hex else |_| lock_ent.sha256;
        if (self.options.look_only) {
            // Nothing is installed.
        } else if (bound.tag) |t| {
            std.debug.print("qpk: installed {s} ({s}) -> {s} (sha256={s})\n", .{
                lock_ent.name,
                t,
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

        const child_archive_kind = lock_ent.archive_kind;
        const child_has_archive_sha = lock_ent.archive_sha256 != null;
        const child_tag_copy: ?[]u8 = if (lock_ent.tag) |t| try a.dupe(u8, t) else null;
        var child_tag_transferred = false;
        errdefer if (!child_tag_transferred) if (child_tag_copy) |t| a.free(t);

        try self.walk_lock.upsert(lock_ent);
        lock_owned = false;

        try self.resolved_nodes.put(a, key_owned, node);
        key_transferred = true;
        node_transferred = true;
        self.installed_count += 1;

        // Inspect staged package's manifest for transitive deps.
        const child_entry = self.walk_lock.findEntry(key) orelse return FetchError.InvalidTransitiveManifest;
        var child_manifest_opt = try slotManifest(a, manifest_store_root, manifest_pkg_name, child_entry, dep);
        if (child_manifest_opt) |*child_m| {
            errdefer child_m.deinit();
            try self.frames.append(a, .{
                .project = child_m.*,
                .parent = key_owned,
                .parent_slot_key = slot_key,
                .parent_archive_kind = child_archive_kind,
                .parent_has_archive_sha = child_has_archive_sha,
                .parent_tag = child_tag_copy,
            });
            child_tag_transferred = true;
        } else if (child_tag_copy) |t| {
            a.free(t);
            child_tag_transferred = true;
        }
    }

    fn runSingleWalk(self: *GraphResolver) FetchError!void {
        const a = self.allocator;
        self.walks_run += 1;
        self.clearWalkState();
        const is_partial_weight = self.options.install_weight != null and !self.options.install_weight_full_walk;
        if (self.walk_filter.len > 0 or is_partial_weight) try self.retainOthers();

        if (is_partial_weight) {
            const sw = self.options.install_weight.?;
            if (!sw.dep.matchesEndpoint(self.active_endpoint)) {
                reportUnsupportedEndpoint(sw.dep, self.active_endpoint);
                reportUnsupportedEndpointHint();
                return FetchError.UnsupportedEndpoint;
            }
            try self.visitDep(sw.dep, sw.requester_from, sw.requester_slot_key, sw.is_transitive, false, null);
            if (self.walkStopped()) return;
            std.mem.reverse(Frame, self.frames.items);
            try self.drain();
            return;
        }

        const root_from = try manifest.formatRootFromAlloc(a, self.root_manifest.name);
        defer a.free(root_from);

        var endpoint_matched: usize = 0;
        var required_root_count: usize = 0;
        for (self.root_manifest.deps.items) |*d| {
            if (self.walk_filter.len > 0 and !selected(self.walk_filter, d.name)) continue;
            if (self.walk_filter.len == 0 and d.optional) {
                const explicitly_selected = if (self.options.install_weight) |sw|
                    !sw.is_transitive and std.mem.eql(u8, sw.dep.name, d.name)
                else
                    false;
                if (!explicitly_selected and !self.snapshotHasOptionalDep(d, root_from)) continue;
            }
            if (!d.optional) required_root_count += 1;
            if (!d.matchesEndpoint(self.active_endpoint)) {
                reportUnsupportedEndpoint(d, self.active_endpoint);
                if (self.walk_filter.len > 0) {
                    reportUnsupportedEndpointHint();
                    return FetchError.UnsupportedEndpoint;
                }
                continue;
            }
            endpoint_matched += 1;
            try self.visitDep(d, root_from, ROOT_SLOT_KEY, false, false, null);
            if (self.walkStopped()) return;
        }
        if (self.walk_filter.len == 0 and self.options.remove_root == null and self.options.remove_weight == null and
            required_root_count > 0 and endpoint_matched == 0)
        {
            std.debug.print("qpk: no dependency in this project supports active endpoint '{s}' (allowed endpoints: ", .{self.active_endpoint});
            printUniqueAllowedEndpoints(self.root_manifest.deps.items);
            std.debug.print(")\n", .{});
            reportUnsupportedEndpointHint();
            return FetchError.UnsupportedEndpoint;
        }
        std.mem.reverse(Frame, self.frames.items);
        try self.drain();
    }

    /// Checks whether `commit` satisfies EVERY live edge of `group` in the just-completed walk.
    fn commitSatisfiesAllLiveEdges(self: *GraphResolver, group: []const u8, commit: []const u8) FetchError!bool {
        const a = self.allocator;
        var count: usize = 0;
        for (self.live_edges.items) |*le| {
            if (!std.mem.eql(u8, le.group, group)) continue;
            count += 1;
            if (le.range) |ver_range| {
                if (le.source != .github and le.source != .git) continue;
                const src = le.tagSource() orelse return false;
                var candidates = try candidateTagsAlloc(a, self.io, src, self.knownPublishers(), self.gitListings(), self.releaseListings(), self.options.github_api_url, self.options.tool_env);
                defer candidates.deinit(a);
                var m = try candidates.select(a, &.{ver_range}, &.{commit}, &.{});
                if (m) |*tm| {
                    tm.deinit(a);
                } else {
                    return false;
                }
            } else if (le.pinned_commit) |pcom| {
                if (!std.ascii.eqlIgnoreCase(commit, pcom)) return false;
            }
        }
        return count > 0;
    }

    /// Restart Step 4: for a conflicting group, compute the highest tagged commit
    /// satisfying every live edge of the group (by `selectSharedTag`'s ranking with no peers).
    fn computeSingletonRestartCommitAlloc(self: *GraphResolver, group: []const u8) FetchError!?[]u8 {
        const a = self.allocator;
        var ranges: std.ArrayListUnmanaged([]const u8) = .empty;
        defer ranges.deinit(a);
        var edge: ?*const LiveEdge = null;
        var pinned_commit: ?[]const u8 = null;

        for (self.live_edges.items) |*le| {
            if (!std.mem.eql(u8, le.group, group)) continue;
            if (le.source != .github and le.source != .git) return null;
            edge = le;
            if (le.range) |r| {
                try ranges.append(a, r);
            } else if (le.pinned_commit) |pc| {
                if (pinned_commit) |prev| {
                    // Two different live pinned commits: no common commit exists.
                    if (!std.ascii.eqlIgnoreCase(prev, pc)) return null;
                } else {
                    pinned_commit = pc;
                }
            }
        }
        const live = edge orelse return null;
        if (ranges.items.len == 0) return null;

        const src = live.tagSource() orelse return null;
        var candidates = try candidateTagsAlloc(a, self.io, src, self.knownPublishers(), self.gitListings(), self.releaseListings(), self.options.github_api_url, self.options.tool_env);
        defer candidates.deinit(a);
        const allowed: ?[]const []const u8 = if (pinned_commit) |pc| &.{pc} else null;
        var m_opt = try candidates.select(a, ranges.items, allowed, &.{});
        if (m_opt) |*tm| {
            defer tm.deinit(a);
            return try lowerHexAlloc(a, tm.commit_sha);
        }
        return null;
    }

    /// Partial-run escalation check: after a partial walk finishes, evaluate single-owner
    /// `bindEdge` for every kept record against the final tiers. Escalate if any kept edge
    /// would rebind to a different commit or tag; never swallow selector or allocation errors.
    fn checkKeptEdgesRebind(self: *GraphResolver) FetchError!bool {
        const a = self.allocator;
        const allow_res = self.options.allow_resolution and self.options.expected_fingerprint == null;
        if (!allow_res or self.walk_filter.len == 0 or self.snapshot.isLegacy()) return false;
        for (self.snapshot.entries.items) |*e| {
            const base_id = e.base_identity_sha256 orelse continue;
            if (e.source != .github and e.source != .git and e.source != .hf) continue;
            const commit = e.commit orelse continue;

            const base_name = manifest.packageBaseName(e.name);
            var dep_repo: ?[]const u8 = null;
            var dep_url: ?[]const u8 = null;
            switch (e.source) {
                .github => {
                    const gh_prefix = "git+https://github.com/";
                    if (!std.mem.startsWith(u8, e.resolved, gh_prefix) or !std.mem.endsWith(u8, e.resolved, ".git")) {
                        return true;
                    }
                    dep_repo = e.resolved[gh_prefix.len .. e.resolved.len - ".git".len];
                },
                .git => {
                    if (!std.mem.startsWith(u8, e.resolved, "git+")) return true;
                    dep_url = e.resolved["git+".len..];
                },
                .hf => {
                    if (!std.mem.startsWith(u8, e.resolved, "hf://")) return true;
                    dep_repo = e.resolved["hf://".len..];
                },
                else => continue,
            }

            const ta_slice: []const []const u8 = if (self.tier_a.get(base_id)) |list| list.items else &.{};
            const tc_slice: []const []const u8 = if (self.tier_c.get(base_id)) |list| list.items else &.{};

            for (e.edges.items) |*ed| {
                if (!self.isKeptEdge(ed.from, base_id, ed.want)) continue;
                var synth_dep: manifest.DepSpec = .{
                    .name = try a.dupe(u8, base_name),
                    .kind = e.kind,
                    .source = e.source,
                };
                defer synth_dep.deinit(a);
                if (dep_repo) |r| synth_dep.repo = try a.dupe(u8, r);
                if (dep_url) |u| synth_dep.url = try a.dupe(u8, u);
                if (e.subdir) |sd| synth_dep.subdir = try a.dupe(u8, sd);
                if (ed.isRange()) {
                    synth_dep.version = try a.dupe(u8, ed.want);
                } else if (ed.revRef()) |r| {
                    synth_dep.rev = try a.dupe(u8, r);
                }
                var tb_list = if (ed.isRange() and (e.source == .github or e.source == .git))
                    try self.collectTierBAlloc(&synth_dep, base_id)
                else
                    CommitList.empty;
                defer freeCommitList(a, &tb_list);

                var bound = try bindEdge(
                    a,
                    self.io,
                    &self.snapshot,
                    &synth_dep,
                    base_id,
                    ed.from,
                    true,
                    .{
                        .publishers = self.knownPublishers(),
                        .pins = self.root_manifest.deps.items,
                        .tier_a = ta_slice,
                        .tier_b = tb_list.items,
                        .tier_c = tc_slice,
                        .peers = &.{},
                        .update_skip = false,
                        .github_api_url = self.options.github_api_url,
                        .release_listings = self.releaseListings(),
                    },
                    self.gitListings(),
                    self.hfRevisions(),
                    self.options.hf_api_base,
                    self.options.tool_env,
                );
                defer bound.deinit(a);

                const new_commit = bound.commit orelse return true;
                if (!std.ascii.eqlIgnoreCase(new_commit, commit)) return true;
                if (ed.isRange()) {
                    if (ed.tag == null or bound.tag == null or !std.mem.eql(u8, ed.tag.?, bound.tag.?)) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    /// Names each dependency of the project whose commit is not the locked one any more, with its
    /// patches that replace a whole file: they hide what the new version changed in that file.
    fn reportMovedRoots(self: *const GraphResolver) void {
        for (self.root_manifest.deps.items) |*dep| {
            if (!dep.matchesEndpoint(self.active_endpoint)) continue;
            const was = rootRecord(&self.snapshot, dep) orelse continue;
            const now = rootRecord(&self.walk_lock, dep) orelse continue;
            const old = was.entry.commit orelse continue;
            const new = now.entry.commit orelse continue;
            if (std.ascii.eqlIgnoreCase(old, new)) continue;
            if (was.edge.tag != null and now.edge.tag != null) {
                std.debug.print("qpk: {s} moves from {s} to {s}\n", .{ dep.name, was.edge.tag.?, now.edge.tag.? });
            } else {
                std.debug.print("qpk: {s} moves from commit {s} to {s}\n", .{ dep.name, old[0..@min(old.len, 12)], new[0..@min(new.len, 12)] });
            }
            for (dep.patches.items) |patch| if (patch.replace) |file| {
                std.debug.print("  {s} still replaces {s}: compare it with that file in the new version\n", .{ patch.path, file });
            };
        }
    }

    fn rootRecord(lock: *const manifest.Lockfile, dep: *const manifest.DepSpec) ?MatchedRecord {
        for (lock.entries.items) |*e| {
            if (e.kind != dep.kind or !std.mem.eql(u8, manifest.packageBaseName(e.name), dep.name)) continue;
            return .{ .slot_name = e.name, .entry = e, .edge = e.rootEdge() orelse continue };
        }
        return null;
    }

    /// Materializes newly-installed slots from `staged_cache_root` into `options.store_root`
    /// after the winning resolution walk finishes cleanly.
    fn materializeWinningWalk(self: *GraphResolver) FetchError!void {
        if (!self.stagesInCache()) return;
        const cache_root = self.staged_cache_root orelse return;
        const a = self.allocator;
        const cwd = std.Io.Dir.cwd();
        const store_root = std.mem.trimEnd(u8, self.options.store_root, "/");

        var it = self.resolved_nodes.iterator();
        while (it.next()) |kv| {
            const slot_name = kv.key_ptr.*;
            const node = kv.value_ptr;
            if (node.kept) continue; // Already materialized in store_root from `live`.

            const slot_key_hex_arr = std.fmt.bytesToHex(node.slot_key, .lower);
            const src_dir = try store.packagePath(a, cache_root, node.kind, &slot_key_hex_arr);
            defer a.free(src_dir);
            const dst_dir = try store.packagePath(a, store_root, node.kind, slot_name);
            defer a.free(dst_dir);
            const parent_dir = try store.kindPath(a, store_root, node.kind);
            defer a.free(parent_dir);

            cwd.createDirPath(self.io, parent_dir) catch |err| return ioErr(err);
            try deleteRelTreeFsopen(a, dst_dir);
            var src = store.Dir.openPath(a, src_dir) catch |err| return hashMapErr(err);
            defer src.close();
            var parent = store.Dir.openPath(a, parent_dir) catch |err| return hashMapErr(err);
            defer parent.close();
            var dst = fsopen.createAndOpenDirAt(a, parent.fd, std.fs.path.basename(dst_dir), 0o755) catch |err| return hashMapFsErr(err);
            defer dst.close();
            _ = fsopen.cloneOrCopyTreeAt(a, src.fd, dst.fd, .{ .preserve_relative_symlinks = true, .mode_use = .digest }) catch |err| return hashMapFsErr(err);
            if (self.options.stage_receipt) |dst_rec| {
                if (self.walk_cache_receipt) |*wrec| {
                    if (wrec.find(node.kind, &slot_key_hex_arr)) |re| {
                        if (re.build_mode == .prebuilt and re.prebuilt_asset != null and re.prebuilt_sha256 != null) {
                            try dst_rec.upsertPrebuilt(
                                node.kind,
                                slot_name,
                                re.build_key,
                                re.prepared_sha256,
                                re.built_tree_sha256,
                                re.prebuilt_asset.?,
                                re.prebuilt_sha256.?,
                            );
                        }
                    }
                }
            }
        }
    }

    /// A package of the finished walk, for its build and for the builds that use it.
    const BuildNode = struct {
        entry: *const manifest.LockEntry,
        tree: []const u8,
        /// Indexes of the packages that it names as dependencies.
        deps: []const usize = &.{},
        pending: ?*PendingBuilds.Entry = null,
        /// Null until the keys of everything that it needs are known.
        key: ?[64]u8 = null,
        inputs: []const BuildInput = &.{},
        build: PackageBuild = undefined,
        machine: approval.Machine = .{},

        /// Where the package lies in the build folder of every user: where a project has it.
        fn place(self: *const BuildNode, a: Allocator) FetchError![]const u8 {
            return store.lockInstallPath(a, self.entry.kind, manifest.packageBaseName(self.entry.name));
        }

        /// Where the package lies in its own build folder. One from a folder of its repository lies beside
        /// the others, as in a project, so `../<name>` is right in both. One at the top of its repository
        /// has them below itself, as when its author builds it.
        fn ownPlace(self: *const BuildNode, a: Allocator) FetchError![]const u8 {
            const e = self.entry;
            if (self.inputs.len == 0 or e.subdir == null or (e.source != .github and e.source != .git)) return "";
            return self.place(a);
        }
    };

    /// True if the files of the package are the folders of its repository, so that it brings its own copies.
    fn isClosure(e: *const manifest.LockEntry) bool {
        const kind = e.adapter orelse return false;
        return adapter.AdapterKind.fromString(kind) == .monorepo_closure;
    }

    /// `named`: the user named the package. It is not here only because another one needs it.
    fn buildCommandFor(self: *const GraphResolver, dep: *const manifest.DepSpec, pkg: ?*const manifest.Manifest, named: bool) ?manifest.BuildCommandView {
        return manifest.resolveBuildCommand(.{
            .mode = .install,
            .dep = dep,
            .pkg = pkg,
            .endpoint = self.active_endpoint,
            .target_os = self.options.target_triple.os,
            .links_commands = self.options.user_scope and named,
        });
    }

    /// Takes back the builds of packages that are only used as source, and those that only make the commands
    /// of a package that the user did not name. The finished walk is the first to know everyone who uses a
    /// package. False: a package that stays as it is lost one of them, so the run must cover the whole project.
    fn settleBuilds(self: *GraphResolver) FetchError!bool {
        for (self.walk_lock.entries.items) |*e| {
            const node = self.resolved_nodes.getPtr(e.name) orelse continue;
            const was = self.snapshot.findEntry(e.name);
            if (node.kept) {
                const before = was orelse continue;
                if (e.built and e.edges.items.len > 0 and e.edges.items.len < before.edges.items.len) return false;
                continue;
            }
            const unwanted = (node.source_only and !node.consumer_build) or
                (node.facts.builds_only_commands and e.rootEdge() == null);
            if (unwanted) e.built = false;
            if (self.pending_builds.map.getPtr(node.slot_key)) |pending| {
                pending.dep.source_only = node.source_only;
                if (unwanted) {
                    pending.deinit(self.allocator);
                    _ = self.pending_builds.map.remove(node.slot_key);
                }
            }
            if (self.options.expected_fingerprint != null) if (was) |before| {
                try checkLockedBuilt(&self.options, e.name, before.built, e.built);
            };
        }
        return true;
    }

    /// Refuses what `findWrongNeighbour` finds. False: only a run over the whole project knows whether the user
    /// has a build.
    fn requireOneVersionBesideUsers(self: *GraphResolver, a: Allocator) FetchError!bool {
        const entries = self.walk_lock.entries.items;
        const has_build = try a.alloc(bool, entries.len);
        for (entries, has_build) |*e, *built| {
            const node = self.resolved_nodes.getPtr(e.name);
            built.* = e.built or (node != null and self.pending_builds.map.contains(node.?.slot_key));
        }
        const found = (try findWrongNeighbour(a, entries, has_build, ".", self.options.store_root)) orelse return true;
        const user = self.resolved_nodes.getPtr(entries[found.user].name);
        if (!has_build[found.user] and self.walk_filter.len > 0 and user != null and user.?.kept) return false;
        const first = &entries[found.version];
        const name = manifest.packageBaseName(first.name);
        for (entries) |*other| {
            if (other != first and isSamePackage(other, first) and other.edges.items.len > 0) break;
        } else {
            // An older qpk left the plain name to a version that nobody needed any more.
            std.debug.print("qpk: '{s}' takes '{s}' from '{s}', but {s} has it in the folder '{s}'; run {f}\n", .{
                entries[found.user].name, name, found.place, manifest.LOCK_FILE, first.name, process_scope.here(&.{.{ .id = .lock }}),
            });
            return FetchError.ResolutionDrift;
        }
        std.debug.print("qpk: this project would get two versions of '{s}', but '{s}' takes it from '{s}', where only one can be:\n", .{ name, entries[found.user].name, found.place });
        for (entries) |*version| {
            if (!isSamePackage(version, first)) continue;
            for (version.edges.items) |*edge| {
                const got = edge.tag orelse version.commit orelse version.resolved;
                std.debug.print("  - '{s}' requires '{s}' and gets {s}\n", .{ manifest.displayFrom(edge.from), edge.want, got });
            }
        }
        std.debug.print("  If a newer version fits all of them, {f} takes it.\n", .{process_scope.here(&.{.{ .id = .update }})});
        return FetchError.DependencyVersionConflict;
    }

    /// Runs the builds of the finished walk, each after the builds of everything that it needs. All keys are
    /// known, and all permits are there, before the first one runs. False: a package that stays as it is was
    /// built with one that this run replaced, or this is the first build, so the run must cover the whole
    /// project.
    fn buildPackages(self: *GraphResolver) FetchError!bool {
        if (!try self.settleBuilds()) return false;
        if (self.options.look_only) return true;
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        if (!try self.requireOneVersionBesideUsers(a)) return false;

        const entries = self.walk_lock.entries.items;
        const nodes = try a.alloc(BuildNode, entries.len);
        for (nodes, entries) |*node, *e| {
            const walked = self.resolved_nodes.getPtr(e.name);
            const root = try store.packagePath(a, self.options.store_root, e.kind, e.name);
            const tree = if (isClosure(e) and e.subdir != null) try childPath(a, root, e.subdir.?) else root;
            node.* = .{ .entry = e, .tree = tree };
            if (walked) |w| if (!w.kept) {
                node.pending = self.pending_builds.map.getPtr(w.slot_key);
            };
            if (node.pending == null) node.key = self.keyWithoutBuild(e);
        }
        for (nodes) |*node| {
            var deps: std.ArrayListUnmanaged(usize) = .empty;
            for (entries, 0..) |*e, i| {
                // No build reads the weights of a model, and a copy of them can fill the disk.
                if (e.kind == .weight) continue;
                for (e.edges.items) |*edge| {
                    if (!std.mem.eql(u8, edge.from, node.entry.name)) continue;
                    try deps.append(a, i);
                    break;
                }
            }
            node.deps = deps.items;
        }

        if (self.options.stage_receipt) |rec| for (nodes) |*node| {
            const walked = self.resolved_nodes.getPtr(node.entry.name) orelse continue;
            if (!walked.kept or isClosure(node.entry)) continue;
            const built = rec.find(node.entry.kind, node.entry.name) orelse continue;
            if (built.build_mode == .prebuilt) continue;
            for (try needsOf(a, nodes, node)) |i| {
                const used = self.resolved_nodes.getPtr(entries[i].name) orelse continue;
                if (!used.kept) return false;
            }
        };

        var order: std.ArrayListUnmanaged(*BuildNode) = .empty;
        while (true) {
            var left: usize = 0;
            var found = false;
            next: for (nodes) |*node| {
                if (node.pending == null or node.key != null) continue;
                left += 1;
                const needs = if (isClosure(node.entry)) &.{} else try needsOf(a, nodes, node);
                const inputs = try a.alloc(BuildInput, needs.len);
                for (needs, inputs) |i, *input| {
                    const key = nodes[i].key orelse continue :next;
                    const place = try nodes[i].place(a);
                    input.* = .{ .place = place, .tree = nodes[i].tree, .key = key };
                }
                std.mem.sort(BuildInput, inputs, {}, BuildInput.lessThan);
                node.inputs = inputs;
                try self.prepareBuild(a, node);
                try order.append(a, node);
                found = true;
            }
            if (left == 0) break;
            if (found) continue;
            std.debug.print("qpk: these packages need each other for their builds, so none can be built first:", .{});
            for (nodes) |*node| if (node.pending != null and node.key == null) std.debug.print(" '{s}'", .{node.entry.name});
            std.debug.print("\n", .{});
            return FetchError.InvalidTransitiveManifest;
        }

        const builds_now = self.options.enforce_approval and self.options.run_builds;
        // An approval covers the whole project whenever the install does, or it would have other keys.
        if (self.walk_filter.len > 0 and (builds_now or self.options.request != null)) {
            // The first build of a section builds the whole project, and the one question must name all of it.
            if (order.items.len > 0 and self.options.section_build_mode == .no_build) return false;
            // The named package itself stays as it is, because another one needs it too.
            if (order.items.len == 0 and self.options.request != null) return false;
            // A package that stays and is not built yet has no key for the builds that need it.
            if (self.options.stage_receipt) |rec| for (order.items) |node| for (try needsOf(a, nodes, node)) |i| {
                if (nodes[i].pending == null and entries[i].built and rec.find(entries[i].kind, entries[i].name) == null) return false;
            };
        }
        if (self.options.request) |request| {
            for (order.items) |node| {
                if (!try self.isAsked(a, nodes, node, request)) continue;
                // The caller keeps the keys, so they cannot be in the arena.
                try node.build.recordRequest(self.allocator, &self.options, request, &node.key.?);
            }
            return true;
        }
        if (builds_now) {
            const builds = try a.alloc(approval.Build, order.items.len);
            for (order.items, builds) |node, *build| build.* = try node.build.toApprove(a, &self.options, &node.key.?);
            try requirePermits(a, self.io, &self.options, builds);
        }
        for (order.items) |node| {
            const own_place = try node.ownPlace(a);
            try runPackageBuild(self.allocator, self.io, &node.build, self.active_endpoint, &self.options, node.key.?, &node.machine, own_place, node.inputs);
        }
        return true;
    }

    /// What stands for a package without a pending build in the keys of the builds that use it.
    fn keyWithoutBuild(self: *const GraphResolver, e: *const manifest.LockEntry) [64]u8 {
        if (self.options.stage_receipt) |rec| if (rec.find(e.kind, e.name)) |built| return built.build_key;
        const digest = e.prepared_sha256 orelse e.sha256;
        // An entry of an old lock can lack the digest; the full run that follows writes it.
        return if (digest.len < 64) @splat('0') else digest[digest.len - 64 ..][0..64].*;
    }

    /// Indexes of everything that `node` needs, over all levels, without itself.
    fn needsOf(a: Allocator, nodes: []const BuildNode, node: *const BuildNode) Allocator.Error![]const usize {
        var list: std.ArrayListUnmanaged(usize) = .empty;
        try list.appendSlice(a, node.deps);
        var at: usize = 0;
        while (at < list.items.len) : (at += 1) {
            for (nodes[list.items[at]].deps) |i| {
                if (&nodes[i] == node or std.mem.indexOfScalar(usize, list.items, i) != null) continue;
                try list.append(a, i);
            }
        }
        return list.items;
    }

    /// Whether `request` is about the build of `node`: of a package that the command names, or of one that comes
    /// with it. An update can also give a new build to a package that needs one of these.
    fn isAsked(self: *const GraphResolver, a: Allocator, nodes: []const BuildNode, node: *const BuildNode, request: *const approval.Request) Allocator.Error!bool {
        if (request.ofProject() or !request.include_transitive) return node.build.isAskedBy(request);
        const is_update = self.update_filter.len > 0;
        const names: []const []const u8 = if (is_update) self.update_filter else &.{request.name};
        const needs = if (is_update) try needsOf(a, nodes, node) else &.{};
        for (nodes) |*named| {
            for (names) |name| {
                if (std.mem.eql(u8, name, named.entry.name)) break;
            } else continue;
            if (named == node) return true;
            for (needs) |i| if (&nodes[i] == named) return true;
            for (try needsOf(a, nodes, named)) |i| {
                if (&nodes[i] == node) return true;
                if (std.mem.indexOfScalar(usize, needs, i) != null and self.isChanged(nodes[i].entry)) return true;
            }
        }
        return false;
    }

    /// Whether this run takes other files for the package than the lock had.
    fn isChanged(self: *const GraphResolver, e: *const manifest.LockEntry) bool {
        const was = self.snapshot.findEntry(e.name) orelse return true;
        return !optStrEql(e.commit, was.commit) or !optStrEql(e.prepared_sha256, was.prepared_sha256);
    }

    /// Whether the weight `dep`, or a package that the lock has below it, can have a build.
    fn weightMayBuild(self: *const GraphResolver, dep: *const manifest.DepSpec) bool {
        if (manifest.resolveBuildCommand(.{
            .mode = .install,
            .dep = dep,
            .endpoint = self.active_endpoint,
            .target_os = self.options.target_triple.os,
        }) != null) return true;
        for (self.snapshot.entries.items) |*e| {
            if (e.kind == .weight) {
                if (e.built and std.mem.eql(u8, e.name, dep.name)) return true;
                continue;
            }
            for (e.edges.items) |*edge| if (std.mem.eql(u8, edge.from, dep.name)) return true;
        }
        return false;
    }

    /// Reads from the installed files what the build needs, and sets its key.
    fn prepareBuild(self: *GraphResolver, a: Allocator, node: *BuildNode) FetchError!void {
        const pending = node.pending.?;
        const dep = &pending.dep;
        const name = node.entry.name;
        const pkg = try a.create(?manifest.Manifest);
        pkg.* = try slotManifest(a, self.options.store_root, name, node.entry, dep);
        const pkg_ptr: ?*const manifest.Manifest = if (pkg.*) |*m| m else null;
        const overlay: ?*const adapter.AdapterOverlay = switch (dep.effectiveAdapter()) {
            .none => null,
            .overlay => |ov| ov,
            .recipe_path => |path| blk: {
                const loaded = try a.create(adapter.AdapterOverlay);
                loaded.* = try loadProjectAdapter(a, fsopen.CWD, path);
                break :blk loaded;
            },
        };
        const tree = try store.packagePath(a, self.options.store_root, node.entry.kind, name);
        // The fetch found a command in the same files.
        const command = self.buildCommandFor(dep, pkg_ptr, node.entry.rootEdge() != null) orelse return FetchError.InvalidTransitiveManifest;
        const id = node.entry.slotKey() orelse return FetchError.InvalidTransitiveManifest;
        node.build = .{
            .dep = dep,
            .name = name,
            .store_name = name,
            .tree = tree,
            .command = command,
            .pkg = pkg_ptr,
            .overlay = overlay,
            .is_adapted = node.entry.adapter != null,
            .source = pending.source,
            .prepared = pending.prepared,
            .id = id,
            .patches = pending.patches.items,
            .warnings_shown = &pending.warnings_shown,
        };
        node.key = try node.build.keyAlloc(a, self.active_endpoint, &self.options, node.inputs, &node.machine);
    }

    fn execute(self: *GraphResolver, out_lockfile: *manifest.Lockfile) FetchError!GraphRunResult {
        const a = self.allocator;
        try self.seedSnapshotTiers();

        const allow_res = self.options.allow_resolution and self.options.expected_fingerprint == null;
        if (!allow_res) {
            while (true) {
                try self.runSingleWalk();
                if (self.needs_escalation) return .{ .escalate = true };
                // A later parent named a key for files that this walk took without a signature.
                if (!self.start_over) break;
            }
            if (!try self.buildPackages()) return .{ .escalate = true };
            // Transfer winning lockfile out.
            out_lockfile.deinit();
            out_lockfile.* = self.walk_lock;
            self.walk_lock = manifest.Lockfile.init(a);
            return .{
                .installed_count = self.installed_count,
            };
        }

        // Resolution mode: run Restart Steps 1–5 until fixed point or repeated tier (a) vector.
        try self.seen_vectors.ensureUnusedCapacity(a, 1);
        self.seen_vectors.appendAssumeCapacity(try serializeCommitMapAlloc(a, &self.tier_a));

        while (true) {
            try self.runSingleWalk();
            if (self.needs_escalation) return .{ .escalate = true };
            if (self.start_over) continue;

            // Step 2 & 3: Pinned rule first, computed from LIVE edges of this walk only.
            var next_tier_a: CommitMap = .empty;
            errdefer freeCommitMap(a, &next_tier_a);

            // Collect all groups appearing in snapshot_tier_a, tier_a, restart_commits, or live_edges.
            var all_groups: std.StringArrayHashMapUnmanaged(void) = .empty;
            defer all_groups.deinit(a);
            {
                var it1 = self.snapshot_tier_a.keyIterator();
                while (it1.next()) |kp| try all_groups.put(a, kp.*, {});
                var it2 = self.tier_a.keyIterator();
                while (it2.next()) |kp| try all_groups.put(a, kp.*, {});
                var it3 = self.restart_commits.keyIterator();
                while (it3.next()) |kp| try all_groups.put(a, kp.*, {});
                for (self.live_edges.items) |*le| try all_groups.put(a, le.group, {});
            }

            for (all_groups.keys()) |group| {
                var kept_restart = false;
                if (self.restart_commits.get(group)) |rc| {
                    if (try self.commitSatisfiesAllLiveEdges(group, rc)) {
                        try addUniqueCommit(a, &next_tier_a, group, rc);
                        kept_restart = true;
                    } else {
                        if (self.restart_commits.fetchRemove(group)) |removed| {
                            a.free(removed.key);
                            a.free(removed.value);
                        }
                    }
                }
                if (!kept_restart) {
                    if (self.snapshot_tier_a.get(group)) |snap_list| {
                        for (snap_list.items) |c| try addUniqueCommit(a, &next_tier_a, group, c);
                    }
                    for (self.live_edges.items) |*le| {
                        if (!std.mem.eql(u8, le.group, group)) continue;
                        if (le.range == null) {
                            if (le.pinned_commit) |pc| {
                                try addUniqueCommit(a, &next_tier_a, group, pc);
                            }
                        }
                    }
                }
            }

            var changed = !(try commitMapsEqual(a, &next_tier_a, &self.tier_a));

            // Step 4: Singleton rule ONLY when pinned rule changed no group's tier (a).
            if (!changed and self.conflict_groups.count() > 0) {
                for (self.conflict_groups.keys()) |group| {
                    if (try self.computeSingletonRestartCommitAlloc(group)) |rc| {
                        {
                            errdefer a.free(rc);
                            // Replace any earlier restart commit and make it the group's whole tier (a).
                            const g_dup = try a.dupe(u8, group);
                            errdefer a.free(g_dup);
                            try self.restart_commits.ensureUnusedCapacity(a, 1);
                            if (self.restart_commits.fetchRemove(group)) |old| {
                                a.free(old.key);
                                a.free(old.value);
                            }
                            self.restart_commits.putAssumeCapacity(g_dup, rc);
                        }

                        if (next_tier_a.fetchRemove(group)) |old_ta| {
                            a.free(old_ta.key);
                            var old_list = old_ta.value;
                            freeCommitList(a, &old_list);
                        }
                        try addUniqueCommit(a, &next_tier_a, group, rc);
                    }
                }
                changed = !(try commitMapsEqual(a, &next_tier_a, &self.tier_a));
            }

            if (!changed) {
                freeCommitMap(a, &next_tier_a);
                break;
            }

            // Pinned-only edges ignore tier (a) during `bindEdge`; a restart walk can only change
            // edge bindings when there is a conflict or at least one live SemVer range edge belongs
            // to a group whose tier (a) changed. Still adopt `next_tier_a` before breaking so
            // `checkKeptEdgesRebind` evaluates kept snapshot edges against the final pinned commits.
            if (self.conflicts.items.len == 0 and self.conflict_groups.count() == 0) {
                var any_range_affected = false;
                for (self.live_edges.items) |*le| {
                    if (le.range == null) continue;
                    if (!commitListsEqual(self.tier_a.get(le.group), next_tier_a.get(le.group))) {
                        any_range_affected = true;
                        break;
                    }
                }
                if (!any_range_affected) {
                    freeCommitMap(a, &self.tier_a);
                    self.tier_a = next_tier_a;
                    break;
                }
            }

            // Step 5: check whether the next tier (a) vector repeats an earlier walk.
            const next_vec = try serializeCommitMapAlloc(a, &next_tier_a);
            errdefer a.free(next_vec);
            var repeated = false;
            for (self.seen_vectors.items) |prev| {
                if (std.mem.eql(u8, prev, next_vec)) {
                    repeated = true;
                    break;
                }
            }
            if (repeated) {
                a.free(next_vec);
                freeCommitMap(a, &next_tier_a);
                break;
            }

            try self.seen_vectors.ensureUnusedCapacity(a, 1);
            freeCommitMap(a, &self.tier_a);
            self.tier_a = next_tier_a;
            self.seen_vectors.appendAssumeCapacity(next_vec);
            // Other commits can have other parents, and only the parents of the last walk may say something.
            self.clearKeyLines();
        }

        while (self.conflicts.items.len == 0 and (self.start_over or try self.freeUnusedNames())) {
            try self.runSingleWalk();
            if (self.needs_escalation) return .{ .escalate = true };
        }

        // On stop: keep the last walk if conflict-free; otherwise conflict is final.
        if (self.conflicts.items.len > 0) {
            for (self.conflicts.items) |*cr| {
                std.debug.print("qpk: dependency version conflict for '{s}/{s}':\n", .{
                    cr.dep_kind.sectionPrefix(),
                    cr.dep_name,
                });
                if (self.resolved_nodes.getPtr(cr.existing_slot)) |existing| {
                    for (existing.requirements.items) |req| {
                        std.debug.print("  - '{s}' requires '{s}'", .{
                            manifest.displayFrom(req.requester),
                            req.want,
                        });
                        if (existing.commit) |c| {
                            std.debug.print(" (commit: {s})", .{c[0..@min(c.len, 12)]});
                        }
                        std.debug.print("\n", .{});
                    }
                    for (existing.requirements.items) |req| self.printChain(req.requester);
                }
                std.debug.print("  - '{s}' requires '{s}'\n", .{ manifest.displayFrom(cr.requester), cr.want });
                self.printChain(cr.requester);
            }
            return FetchError.DependencyVersionConflict;
        }

        // Partial-run escalation check: evaluate every kept record against final tier (a).
        if (try self.checkKeptEdgesRebind()) {
            return .{ .escalate = true };
        }

        self.reportMovedRoots();
        try self.materializeWinningWalk();
        if (!try self.buildPackages()) return .{ .escalate = true };
        out_lockfile.deinit();
        out_lockfile.* = self.walk_lock;
        self.walk_lock = manifest.Lockfile.init(a);
        return .{
            .installed_count = self.installed_count,
        };
    }
};

fn runGraphResolution(
    allocator: Allocator,
    io: std.Io,
    root_manifest: *const manifest.Manifest,
    lockfile: *manifest.Lockfile,
    walk_filter: []const []const u8,
    update_filter: []const []const u8,
    active_endpoint: []const u8,
    options: InstallOptions,
) FetchError!GraphRunResult {
    const snap = try lockfile.clone(allocator);
    var resolver: GraphResolver = .{
        .allocator = allocator,
        .io = io,
        .root_manifest = root_manifest,
        .active_endpoint = active_endpoint,
        .options = options,
        .snapshot = snap,
        .walk_filter = walk_filter,
        .update_filter = update_filter,
        .walk_lock = manifest.Lockfile.init(allocator),
    };
    defer resolver.deinit();
    return resolver.execute(lockfile);
}

/// Iteratively resolves and installs dependencies declared in `root_manifest` (optionally filtered by
/// `filter_names`) plus all transitive dependencies declared in each installed `<pkg>/quickpack.yaml`.
/// Uses single-owner `bindEdge`, commit-keyed slots, restart loop (resolution mode), and
/// partial-run escalation.
pub fn installManifestDeps(
    allocator: Allocator,
    io: std.Io,
    root_manifest: *const manifest.Manifest,
    lockfile: *manifest.Lockfile,
    filter_names: []const []const u8,
    active_endpoint: []const u8,
    options: InstallOptions,
) FetchError!usize {
    var shared_git: GitListingCache = .{};
    defer shared_git.deinit(allocator);
    var shared_hf: HfRevisionCache = .{};
    defer shared_hf.deinit(allocator);
    var shared_releases: release_fetch.ReleaseListingCache = .{};
    defer shared_releases.deinit(allocator);
    var shared_publishers: ?release_fetch.KnownPublishers = if (options.publishers == null) try .init(allocator, effectivePrebuiltHost(options, .lib)) else null;
    defer if (shared_publishers) |*p| p.deinit(allocator);

    var eff_opts = options;
    if (shared_publishers) |*p| eff_opts.publishers = p;
    if (eff_opts.git_listings == null) eff_opts.git_listings = &shared_git;
    if (eff_opts.hf_revisions == null) eff_opts.hf_revisions = &shared_hf;
    if (eff_opts.release_listings == null) eff_opts.release_listings = &shared_releases;

    const triple = eff_opts.target_triple;

    // Seed working single-section lockfile from existing matching triple section or legacy entries.
    var working_lock = manifest.Lockfile.init(allocator);
    defer working_lock.deinit();
    if (lockfile.isLegacy() or lockfile.entries.items.len > 0) {
        working_lock.legacy_version = lockfile.legacy_version;
        working_lock.resolution = lockfile.resolution;
        try working_lock.entries.ensureTotalCapacity(allocator, lockfile.entries.items.len);
        for (lockfile.entries.items) |*e| {
            working_lock.entries.appendAssumeCapacity(try e.clone(allocator));
        }
    } else if (lockfile.sectionFor(triple)) |ps| {
        working_lock.resolution = ps.resolution;
        try working_lock.entries.ensureTotalCapacity(allocator, ps.entries.items.len);
        for (ps.entries.items) |*e| {
            working_lock.entries.appendAssumeCapacity(try e.clone(allocator));
        }
    }

    // Migrating a legacy v1/v2/v3 lock always runs a full walk.
    const eff_walk_filter: []const []const u8 = if (lockfile.isLegacy()) &.{} else filter_names;
    const eff_update_filter: []const []const u8 = if (eff_opts.update_filter.len > 0)
        eff_opts.update_filter
    else if (eff_opts.allow_update)
        filter_names
    else
        &.{};

    var final_res = try runGraphResolution(
        allocator,
        io,
        root_manifest,
        &working_lock,
        eff_walk_filter,
        eff_update_filter,
        active_endpoint,
        eff_opts,
    );
    if (final_res.escalate) {
        // Direct caller escalation (when called outside `installTransactional`):
        // re-run as a full walk preserving `eff_update_filter` and cached listings.
        final_res = try runGraphResolution(
            allocator,
            io,
            root_manifest,
            &working_lock,
            &.{},
            eff_update_filter,
            active_endpoint,
            eff_opts,
        );
    }

    const sec_key = try manifest.formatSectionKeyAlloc(
        allocator,
        triple.backend,
        triple.os,
        triple.arch,
    );
    defer allocator.free(sec_key);

    {
        var new_sec = try manifest.LockSection.initCopy(allocator, sec_key, triple.backend, triple.os, triple.arch);
        errdefer new_sec.deinit(allocator);
        const prov = try root_manifest.providedBackendsAlloc(allocator);
        defer {
            for (prov) |pb| allocator.free(pb);
            if (prov.len > 0) allocator.free(prov);
        }
        for (prov) |pb| {
            try manifest.appendUniqueOwnedStr(allocator, &new_sec.provided_backends, pb);
        }
        manifest.sortOwnedStrings(new_sec.provided_backends.items);
        new_sec.entries = working_lock.entries;
        working_lock.entries = .empty;

        if (lockfile.isLegacy() or lockfile.entries.items.len > 0) {
            lockfile.legacy_version = null;
            lockfile.resolution = null;
            for (lockfile.entries.items) |*e| e.deinit(lockfile.allocator);
            lockfile.entries.clearRetainingCapacity();
        }
        try lockfile.upsertSection(new_sec);
    }
    return final_res.installed_count;
}

// Bomb-protection defaults: large enough for whole-repository archives,
// bounded so a decompression bomb fails during validation.
pub const max_archive_entries: usize = 1_000_000;
pub const max_archive_uncompressed_bytes: u64 = 16 * 1024 * 1024 * 1024;

pub const ArchiveLimits = struct {
    max_entries: usize = max_archive_entries,
    max_uncompressed_bytes: u64 = max_archive_uncompressed_bytes,
    /// Listing text that qpk keeps in memory: the names and the details together.
    max_listing_bytes: usize = tools.MAX_ARCHIVE_LISTING_BYTES,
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
    _ = try validateArchiveWithLimitsAndPolicy(a, io, path, zip, limits, false, tool_env, null);
}

/// Returns the number of paths that the archive must give, for `one_tree.checkUnpacked`.
fn validateArchiveWithLimitsAndPolicy(
    a: Allocator,
    io: std.Io,
    path: []const u8,
    zip: bool,
    limits: ArchiveLimits,
    strict_release: bool,
    tool_env: tools.EnvLookup,
    reject_out: ?*ArchiveRejectKind,
) FetchError!usize {
    if (reject_out) |ro| ro.* = .none;
    if (path.len == 0 or path[0] == '-') {
        if (reject_out) |ro| ro.* = .unsafe_member;
        return error.PathEscape;
    }
    const purpose: tools.Purpose = if (zip) .zip_list else .tar_list;
    var names_res = tools.run(a, io, purpose, .{
        .archive_path = path,
        .archive_verbose = false,
        .max_entries = limits.max_entries,
        .max_listing_bytes = limits.max_listing_bytes,
        .env_lookup = tool_env,
    }) catch |err| {
        if (err == error.ArchiveTooLarge) {
            if (reject_out) |ro| ro.* = .limits_exceeded;
        }
        return err;
    };
    defer names_res.deinit(a);
    var listing_res = tools.run(a, io, purpose, .{
        .archive_path = path,
        .archive_verbose = true,
        .max_entries = limits.max_entries,
        .max_listing_bytes = limits.max_listing_bytes,
        .listing_bytes_kept = names_res.stdout.len,
        .env_lookup = tool_env,
    }) catch |err| {
        if (err == error.ArchiveTooLarge) {
            if (reject_out) |ro| ro.* = .limits_exceeded;
        }
        return err;
    };
    defer listing_res.deinit(a);
    return validateMembersWithLimitsAndPolicyDiag(a, names_res.stdout, listing_res.stdout, zip, limits, strict_release, reject_out);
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
    return validateMembersWithLimitsAndPolicy(a, names, listing, zip, limits, false);
}

fn validateMembersWithLimitsAndPolicy(
    a: Allocator,
    names: []const u8,
    listing: []const u8,
    zip: bool,
    limits: ArchiveLimits,
    strict_release: bool,
) FetchError!void {
    _ = try validateMembersWithLimitsAndPolicyDiag(a, names, listing, zip, limits, strict_release, null);
}

fn setArchiveReject(reject_out: ?*ArchiveRejectKind, kind: ArchiveRejectKind) void {
    if (reject_out) |ro| ro.* = kind;
}

/// Refuses the archive because of its member `name`, and says which one it is and why.
fn refuseMember(reject_out: ?*ArchiveRejectKind, kind: ArchiveRejectKind, name: []const u8, reason: []const u8) FetchError {
    setArchiveReject(reject_out, kind);
    std.debug.print("qpk: refusing archive member '{f}': {s}\n", .{ manifest.ScreenText{ .text = name }, reason });
    return error.PathEscape;
}

fn validateMembersWithLimitsAndPolicyDiag(
    a: Allocator,
    names: []const u8,
    listing: []const u8,
    zip: bool,
    limits: ArchiveLimits,
    strict_release: bool,
    reject_out: ?*ArchiveRejectKind,
) FetchError!usize {
    setArchiveReject(reject_out, .none);
    var entries: std.StringArrayHashMapUnmanaged(u8) = .empty;
    defer entries.deinit(a);
    var paths_seen: one_tree.PathSet = .init(a);
    defer paths_seen.deinit();
    var total_bytes: u64 = 0;
    var entry_count: usize = 0;
    var lines = std.mem.tokenizeScalar(u8, listing, '\n');
    var paths = std.mem.tokenizeScalar(u8, names, '\n');
    while (lines.next()) |line| {
        if (zip and (std.mem.startsWith(u8, line, "Archive:") or
            std.mem.startsWith(u8, line, "Zip file size:") or std.ascii.isDigit(line[0]))) continue;
        if (strict_release and !zip and line.len < 10) {
            setArchiveReject(reject_out, .listing_mismatch);
            return error.PathEscape;
        }
        const raw_name = paths.next() orelse {
            setArchiveReject(reject_out, .listing_mismatch);
            return error.PathEscape;
        };
        const kind = line[0];
        if (kind != '-' and kind != 'd' and kind != 'l' and !(zip and kind == '?')) {
            return refuseMember(reject_out, .forbidden_entry_type, raw_name, if (kind == 'h') "a hard link is not allowed" else "only files, folders and symbolic links are allowed");
        }
        if ((zip or strict_release) and kind == 'l') {
            return refuseMember(reject_out, .forbidden_entry_type, raw_name, if (zip) "a symbolic link is not allowed in a zip file" else "a symbolic link is not allowed in a release archive");
        }
        // Refuse setuid / setgid / sticky mode bits on strict release tarballs.
        if (strict_release and !zip and line.len >= 10) {
            for (line[1..10]) |mc| {
                if (mc == 's' or mc == 'S' or mc == 't' or mc == 'T') {
                    return refuseMember(reject_out, .forbidden_mode_bits, raw_name, "it has a setuid, setgid or sticky bit");
                }
            }
        }
        var name = raw_name;
        while (std.mem.startsWith(u8, name, "./")) name = name[2..];
        const is_abs = name.len > 0 and name[0] == '/';
        name = std.mem.trimEnd(u8, name, "/");
        if (is_abs) return refuseMember(reject_out, .absolute_member, raw_name, "an absolute path is not allowed");
        const is_root_dir = (kind == 'd' and (name.len == 0 or std.mem.eql(u8, name, ".")));
        if (!is_root_dir) {
            if (!manifest.isSafeRelPath(name)) return refuseMember(reject_out, .unsafe_member, raw_name, "this path is not allowed in a package");
            if (entries.contains(name)) return refuseMember(reject_out, .duplicate_member, raw_name, "the archive has it twice");
            if (strict_release and manifest.hasGitMetadataSegment(name)) {
                return refuseMember(reject_out, .git_metadata, raw_name, "git metadata is not allowed in a release archive");
            }
        }
        const size = (if (zip)
            parseZipSize(line)
        else
            parseTarSize(line, raw_name)) orelse
            return refuseMember(reject_out, .listing_mismatch, raw_name, "qpk cannot read its size in the listing of the archive");
        entry_count += 1;
        if (entry_count > limits.max_entries) {
            setArchiveReject(reject_out, .limits_exceeded);
            return error.ArchiveTooLarge;
        }
        total_bytes = std.math.add(u64, total_bytes, size) catch {
            setArchiveReject(reject_out, .limits_exceeded);
            return error.ArchiveTooLarge;
        };
        if (total_bytes > limits.max_uncompressed_bytes) {
            setArchiveReject(reject_out, .limits_exceeded);
            return error.ArchiveTooLarge;
        }
        if (is_root_dir) continue;
        paths_seen.add(name) catch |err| {
            if (err == error.PathEscape) setArchiveReject(reject_out, .joined_names);
            return err;
        };
        try entries.put(a, name, kind);
    }
    if (paths.next() != null) {
        setArchiveReject(reject_out, .listing_mismatch);
        return error.PathEscape;
    }
    if (entries.count() == 0) {
        setArchiveReject(reject_out, .empty_archive);
        return error.PathEscape;
    }
    var it = entries.iterator();
    while (it.next()) |entry| {
        const key = entry.key_ptr.*;
        for (key, 0..) |c, i| {
            if (c == '/' and (entries.get(key[0..i]) orelse 'd') != 'd') {
                return refuseMember(reject_out, .unsafe_member, key, "it is inside a member that is not a folder");
            }
        }
    }
    return paths_seen.count();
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

    // Strict release archive policy (#1641): refuse .git segments, symlinks, hardlinks,
    // special files (block/char/fifo), setuid/setgid/sticky mode bits, and entry/byte limits,
    // while non-strict tar installs still tolerate sticky-bit directories, .git, and safe symlinks.
    // Every listing line ends with the exact member name (`tar -tvf` format) so each failure is
    // proven by its own rule rather than a member-name mismatch.
    try validateMembersWithLimitsAndPolicy(
        a,
        "root/\nroot/file\n",
        "drwxrwxrwt 0 0 0 2026-12-16 10:00 root/\n-rw-r--r-- 0 0 4 2026-12-16 10:00 root/file\n",
        false,
        .{},
        false,
    );
    try std.testing.expectError(
        error.PathEscape,
        validateMembersWithLimitsAndPolicy(a, "root/\nroot/file\n", "drwxrwxrwt 0 0 0 2026-12-16 10:00 root/\n-rw-r--r-- 0 0 4 2026-12-16 10:00 root/file\n", false, .{}, true),
    );
    try validateMembersWithLimitsAndPolicy(a, "root/bin\n", "-rwxr-xr-x 0 0 4 2026-12-16 10:00 root/bin\n", false, .{}, true);
    try std.testing.expectError(
        error.PathEscape,
        validateMembersWithLimitsAndPolicy(a, "root/bin\n", "-rwsr-xr-x 0 0 4 2026-12-16 10:00 root/bin\n", false, .{}, true),
    );
    try std.testing.expectError(
        error.PathEscape,
        validateMembersWithLimitsAndPolicy(a, "root/bin\n", "-rwxr-sr-x 0 0 4 2026-12-16 10:00 root/bin\n", false, .{}, true),
    );
    try validateMembersWithLimitsAndPolicy(a, "pkg/.git/config\n", "-rw-r--r-- 0 0 4 2026-12-16 10:00 pkg/.git/config\n", false, .{}, false);
    try std.testing.expectError(
        error.PathEscape,
        validateMembersWithLimitsAndPolicy(a, "pkg/.git/config\n", "-rw-r--r-- 0 0 4 2026-12-16 10:00 pkg/.git/config\n", false, .{}, true),
    );
    try validateMembersWithLimitsAndPolicy(a, "pkg/link\n", "lrwxr-xr-x 0 0 0 2026-12-16 10:00 pkg/link -> a\n", false, .{}, false);
    try std.testing.expectError(
        error.PathEscape,
        validateMembersWithLimitsAndPolicy(a, "pkg/link\n", "lrwxr-xr-x 0 0 0 2026-12-16 10:00 pkg/link -> a\n", false, .{}, true),
    );
    try std.testing.expectError(
        error.PathEscape,
        validateMembersWithLimitsAndPolicy(a, "pkg/hard\n", "hrw-r--r-- 0 0 0 2026-12-16 10:00 pkg/hard link to a\n", false, .{}, true),
    );
    for ([_][]const u8{
        "brw-r--r-- 0 0 0 2026-12-16 10:00 pkg/special\n",
        "crw-r--r-- 0 0 0 2026-12-16 10:00 pkg/special\n",
        "prw-r--r-- 0 0 0 2026-12-16 10:00 pkg/special\n",
    }) |special_line| {
        try std.testing.expectError(
            error.PathEscape,
            validateMembersWithLimitsAndPolicy(a, "pkg/special\n", special_line, false, .{}, true),
        );
    }
    try validateMembersWithLimitsAndPolicy(a, "pkg/special\n", "-rw-r--r-- 0 0 0 2026-12-16 10:00 pkg/special\n", false, .{}, true);
    try std.testing.expectError(
        error.ArchiveTooLarge,
        validateMembersWithLimitsAndPolicy(a, "root\na\nb\n", tar_big, false, .{ .max_entries = 2, .max_uncompressed_bytes = 100 }, true),
    );
    try std.testing.expectError(
        error.ArchiveTooLarge,
        validateMembersWithLimitsAndPolicy(a, "root\na\nb\n", tar_big, false, .{ .max_entries = 10, .max_uncompressed_bytes = 79 }, true),
    );
    try validateMembersWithLimits(a, "root\na\nb\n", tar_big, false, .{ .max_entries = 3, .max_uncompressed_bytes = 80 });

    const zip_ok = "Archive:  x.zip\nZip file size: 100 bytes, number of entries: 2\n" ++
        "-rw-r--r--  3.0 unx       40 tx stor 16-Dec-25 10:00 a\n" ++
        "-rw-r--r--  3.0 unx       40 tx defN 16-Dec-25 10:00 b\n" ++
        "2 files, 80 bytes uncompressed, 50 bytes compressed:  37.5%\n";
    try std.testing.expectError(error.ArchiveTooLarge, validateMembersWithLimits(a, "a\nb\n", zip_ok, true, .{ .max_entries = 1, .max_uncompressed_bytes = 100 }));
    try std.testing.expectError(error.ArchiveTooLarge, validateMembersWithLimits(a, "a\nb\n", zip_ok, true, .{ .max_entries = 10, .max_uncompressed_bytes = 79 }));
    try validateMembersWithLimits(a, "a\nb\n", zip_ok, true, .{ .max_entries = 2, .max_uncompressed_bytes = 80 });
    try std.testing.expect(!(InstallOptions{ .target_triple = .{ .backend = "cpu", .os = "macos", .arch = "arm64" } }).run_builds);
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
    const base_id = manifest.BASE_INPUTS_PREFIX ++ digest;
    var lf = manifest.Lockfile.init(a);
    defer lf.deinit();
    var edges: std.ArrayListUnmanaged(manifest.LockEdge) = .empty;
    try edges.append(a, .{
        .from = try a.dupe(u8, "root:app"),
        .want = try a.dupe(u8, "head"),
    });
    {
        var big_sec = try manifest.LockSection.initCopy(a, "metal/macos/arm64", "metal", "macos", "arm64");
        errdefer big_sec.deinit(a);
        try big_sec.entries.append(a, .{
            .name = try a.dupe(u8, "big"),
            .kind = .lib,
            .source = .url,
            .resolved = try a.dupe(u8, "https://example.org/big.tar.gz"),
            .subdir = try a.dupe(u8, "pkg"),
            .base_identity_sha256 = try a.dupe(u8, base_id),
            .limits = .{ .entries = 2_000_000, .bytes = 32 * 1024 * 1024 * 1024 },
            .sha256 = try a.dupe(u8, manifest.TREE_DIGEST_PREFIX ++ digest),
            .edges = edges,
        });
        try lf.upsertSection(big_sec);
    }
    const text = try lf.serialize(a);
    defer a.free(text);
    try std.testing.expect(std.mem.indexOf(u8, text, "        limits:\n          entries: 2000000\n          bytes: 34359738368\n") != null);
    var parsed = try manifest.Lockfile.decodeForReader(a, text);
    defer parsed.deinit();
    const entry = parsed.sections.items[0].findEntry("big").?;
    try std.testing.expectEqual(@as(?u64, 2_000_000), entry.limits.?.entries);
    try std.testing.expectEqual(@as(?u64, 32 * 1024 * 1024 * 1024), entry.limits.?.bytes);
    const again = try parsed.serialize(a);
    defer a.free(again);
    try std.testing.expectEqualStrings(text, again);

    const base = "version: 3\nresolution: null\npackages:\n  big:\n    kind: libs\n    source: url\n    resolved: https://example.org/a.tar.gz\n    base_identity_sha256: \"" ++ base_id ++ "\"\n    install_path: .quickpack/libs/big\n    sha256: \"sha256-tree-v2:" ++ digest ++ "\"\n    edges:\n      - from: \"root:app\"\n        want: head\n";
    for ([_][]const u8{
        "    limits: {}\n",
        "    limits:\n      entries: 0\n",
        "    limits:\n      bytes: -5\n",
        "    limits:\n      entries: text\n",
        "    limits: 4\n",
    }) |extra| {
        const full = try std.fmt.allocPrint(a, "{s}{s}", .{ base, extra });
        defer a.free(full);
        try std.testing.expectError(error.InvalidLockfile, manifest.Lockfile.decodeForReader(a, full));
    }
}

const activation = @import("activation.zig");
const history = HISTORY_DIR;
const history_mod = @import("history.zig");
const replaced_mod = @import("replaced.zig");

pub const pkg_journal_cfg: activation.JournalConfig = .{
    .anchor_fd = fsopen.CWD,
    .anchor_path = ".",
    .history_rel = history,
    .live_rel = manifest.STORE_DIR,
    .marker_name = store.LOCK_NAME,
    .external_target = manifest.LOCK_FILE,
    .manifest_target = manifest.MANIFEST_FILE,
    .verify_fn = verifyPackagePayload,
    .open_checkpoint = "crash:locked",
};

/// The config for a command that replaces or removes the project store.
pub fn writeJournalCfg(home_env: home_env_mod.HomeEnv) activation.JournalConfig {
    var cfg = pkg_journal_cfg;
    cfg.home_env = home_env;
    return cfg;
}

fn childPath(a: Allocator, root: []const u8, name: []const u8) ![:0]u8 {
    return std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ root, name }, 0);
}

fn lockfileDefaultOs(lf: *const manifest.Lockfile) []const u8 {
    if (!lf.isLegacy() and lf.sections.items.len > 0) return lf.sections.items[0].os;
    return backend_catalog.osNameFromTag(builtin.os.tag);
}

fn storeHasExtraPackages(
    a: Allocator,
    st: *const store.Store,
    entries: []const manifest.LockEntry,
    target_os: []const u8,
    report_unexpected: bool,
) !bool {
    const suffix = try manifest.dynamicLibSuffixForOs(target_os);

    for (manifest.DepKind.ALL) |kind| {
        const prefix = kind.sectionPrefix();
        var opened_kind = try st.openKind(kind);
        defer opened_kind.deinit(a);
        const kind_dir = switch (opened_kind) {
            .ok => |*d| d,
            .missing => continue,
            .wrong_type, .unreadable => |issue| {
                if (report_unexpected) {
                    std.debug.print("qpk: store folder '{s}' {s}\n", .{ issue.path, issue.reason });
                }
                return true;
            },
        };

        var it = kind_dir.iterate() catch {
            if (report_unexpected) {
                std.debug.print("qpk: store folder '{s}' is not readable\n", .{kind_dir.path});
            }
            return true;
        };
        defer it.deinit();
        while (it.next() catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            if (report_unexpected) {
                std.debug.print("qpk: store folder '{s}' is not readable\n", .{kind_dir.path});
            }
            return true;
        }) |ent| {
            if (store.isFinderFile(ent.name, ent.kind)) continue;
            // Flat wired backend shared libraries (`backends/lib*.dylib|.so`) are
            // verified strictly against `entries` by `runtimeLibrariesEntries`.
            if (kind == .backend and ent.kind != .directory) {
                if (!std.mem.endsWith(u8, ent.name, suffix)) {
                    if (report_unexpected) {
                        std.debug.print("qpk: unexpected store entry '{s}/{s}' outside locked section\n", .{ prefix, ent.name });
                    }
                    return true;
                }
                continue;
            }
            if (ent.kind != .directory) {
                if (report_unexpected) {
                    std.debug.print("qpk: unexpected store entry '{s}/{s}' outside locked section\n", .{ prefix, ent.name });
                }
                return true;
            }
            var found = false;
            for (entries) |e| {
                if (e.kind == kind and std.mem.eql(u8, e.name, ent.name)) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                if (report_unexpected) {
                    std.debug.print("qpk: unexpected store entry '{s}/{s}' outside locked section\n", .{ prefix, ent.name });
                }
                return true;
            }
        }
    }
    return false;
}

/// A package whose build files name the place of a package that the project has in two versions.
const WrongNeighbour = struct { user: usize, version: usize, place: []const u8 };

fn isSamePackage(a: *const manifest.LockEntry, b: *const manifest.LockEntry) bool {
    return a.kind == b.kind and std.mem.eql(u8, manifest.packageBaseName(a.name), manifest.packageBaseName(b.name));
}

/// Whether the lock has the package in another folder than that of its name. During a partial run, an entry that
/// nobody needs any more is still there, without edges, and does not count.
fn isSecondVersion(e: *const manifest.LockEntry) bool {
    return e.edges.items.len > 0 and manifest.packageBaseName(e.name).len != e.name.len;
}

/// Finds a package with two versions if the build files of one of its users name its place, such as `../base`.
/// Only one version can lie there, so a user of the other one would get wrong files without a word. The order of
/// the walk decides which one that is, so it does not matter here.
/// A user from another repository that qpk builds is no such user, because its build folder has the right version.
/// Nor is one whose release has a ready-built archive. Each is one again if a build in the project reads its
/// files: that of the project, or of a package that is read. A ready-built archive can hold the source too.
/// `has_build` says for each entry whether qpk builds it. `a` must be an arena.
fn findWrongNeighbour(
    a: Allocator,
    entries: []const manifest.LockEntry,
    has_build: []const bool,
    project_root: []const u8,
    store_root: []const u8,
) FetchError!?WrongNeighbour {
    for (entries) |*e| {
        if (isSecondVersion(e)) break;
    } else return null;

    const Package = struct { place: []const u8, paths: []const []const u8 = &.{}, is_read: bool = false };
    const packages = try a.alloc(Package, entries.len);
    const project_paths = try buildFilePaths(a, project_root, ".");
    for (packages, entries, has_build) |*p, *e, built| {
        const place = try store.lockInstallPath(a, e.kind, e.name);
        p.* = .{ .place = place };
        if (e.edges.items.len == 0) continue;
        var tree: []const u8 = try store.packagePath(a, store_root, e.kind, e.name);
        var at = p.place;
        if (GraphResolver.isClosure(e)) if (e.subdir) |subdir| {
            tree = try childPath(a, tree, subdir);
            at = try childPath(a, at, subdir);
        };
        p.paths = try buildFilePaths(a, tree, at);
        p.is_read = (!built and e.archive_kind != .prebuilt) or namesPlace(project_paths, p.place);
    }
    var changed = true;
    while (changed) {
        changed = false;
        for (packages) |*reader| {
            if (!reader.is_read) continue;
            for (packages) |*p| {
                if (p.is_read or !namesPlace(reader.paths, p.place)) continue;
                p.is_read = true;
                changed = true;
            }
        }
    }

    for (entries) |*second| {
        if (!isSecondVersion(second)) continue;
        const place = try store.lockInstallPath(a, second.kind, manifest.packageBaseName(second.name));
        for (entries, 0..) |*version, i| {
            if (!isSamePackage(version, second)) continue;
            for (version.edges.items) |*edge| for (packages, entries, 0..) |*p, *user, u| {
                if (!std.mem.eql(u8, user.name, edge.from) or !namesPlace(p.paths, place)) continue;
                const same_repository = user.source == version.source and std.mem.eql(u8, user.resolved, version.resolved);
                if (p.is_read or (same_repository and user.archive_kind != .prebuilt)) return .{ .user = u, .version = i, .place = place };
            };
        }
    }
    return null;
}

fn namesPlace(paths: []const []const u8, place: []const u8) bool {
    for (paths) |path| if (isSameOrInside(path, place)) return true;
    return false;
}

/// The paths in the build files of the folder `tree`, as they lead on from `at`, its place in a project. None if
/// there is no such folder: a package that is not installed.
fn buildFilePaths(a: Allocator, tree: []const u8, at: []const u8) FetchError![]const []const u8 {
    var paths: std.ArrayListUnmanaged([]const u8) = .empty;
    var dir = (fsopen.openDirOptional(a, fsopen.CWD, tree, .{ .source = .typed, .max_bytes = 0 }) catch |err| return hashMapFsErr(err)) orelse return &.{};
    defer dir.close();
    for ([_][]const u8{ "build.zig.zon", "build.zig" }) |file| {
        const text = (fsopen.readOptional(a, dir.fd, file, .{ .source = .project, .max_bytes = 4 * 1024 * 1024 }) catch |err| return hashMapFsErr(err)) orelse continue;
        const src = try a.dupeSentinel(u8, text, 0);
        var tokens = std.zig.Tokenizer.init(src);
        while (true) {
            const token = tokens.next();
            if (token.tag == .eof) break;
            if (token.tag != .string_literal) continue;
            const literal = std.mem.trim(u8, src[token.loc.start..token.loc.end], "\"");
            if (literal.len == 0 or std.fs.path.isAbsolutePosix(literal)) continue;
            try paths.append(a, try std.fs.path.resolvePosix(a, &.{ at, literal }));
        }
    }
    return paths.items;
}

/// For an install that finds everything in place: whether an older qpk may have left two versions beside a user
/// that takes the wrong one. The lock does not say whether a package has a build that did not run, so the install
/// must then go through the whole project, which knows it and refuses.
pub fn mayHaveWrongNeighbour(allocator: Allocator, project_root: []const u8, sec: *const manifest.LockSection) FetchError!bool {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const entries = sec.entries.items;
    const has_build = try a.alloc(bool, entries.len);
    for (entries, has_build) |*e, *built| built.* = e.built;
    const store_root = try store.storeRootPath(a, project_root);
    return try findWrongNeighbour(a, entries, has_build, project_root, store_root) != null;
}

/// For an install that finds everything in place: refuses packages in the store `root` that `sec` does
/// not name, as `verifySection` does.
pub fn refuseExtraPackages(a: Allocator, root: []const u8, sec: *const manifest.LockSection, cmd: []const u8) !void {
    var opened_st = try store.Store.openRoot(a, root);
    defer opened_st.deinit(a);
    const st = switch (opened_st) {
        .ok => |*s| s,
        .missing => return,
        .wrong_type => return error.PathEscape,
        .unreadable => return error.IoFailed,
    };
    if (!try storeHasExtraPackages(a, st, sec.entries.items, sec.os, true)) return;
    std.debug.print("{s}: {s} holds files that the lock does not name; run {f}\n", .{ cmd, root, process_scope.here(&.{.{ .id = .install }}) });
    return error.HashMismatch;
}

/// Returns true iff the live `.quickpack` store matches `entries` (no packages outside
/// `entries`, and every entry in `entries` is present with matching tree digest). Used by
/// `installTransactional` so a filtered write (`add`/`update`/`remove`) targeting another
/// backend starts from a clean stage and does a full walk keeping the target section's
/// pins instead of copying another backend's store into `stage` (#953 R3).
fn liveStoreMatchesTargetSection(
    a: Allocator,
    entries: []const manifest.LockEntry,
    target_os: []const u8,
) !bool {
    var opened_st = try store.Store.openOptional(a, ".", .live);
    defer opened_st.deinit(a);
    const live_st = switch (opened_st) {
        .ok => |*st| st,
        .missing => return entries.len == 0,
        .wrong_type, .unreadable => return false,
    };
    if (try storeHasExtraPackages(a, live_st, entries, target_os, false)) return false;
    var rec = try receipt_mod.Receipt.readOptionalFromStoreFd(a, live_st.fd);
    defer rec.deinit();
    for (entries) |*e| {
        var opened_pkg = try live_st.openPackage(e.kind, e.name);
        defer opened_pkg.deinit(a);
        const pkg = switch (opened_pkg) {
            .ok => |*d| d,
            .missing, .wrong_type, .unreadable => return false,
        };
        _ = try lock_reader.requirePin(e, process_scope.invocation());
        var digest_out = try verifyLockedDigest(a, pkg, e, null, &rec);
        defer digest_out.deinit(a);
        switch (digest_out) {
            .match, .not_built => {},
            .mismatch, .unreadable, .wrong_type => return false,
        }
    }
    return true;
}

/// The first entry at the top of a store that qpk does not put there, or null. The caller frees it.
fn leftoverAtTop(a: Allocator, store_fd: fsopen.Fd) FetchError!?[]u8 {
    var it = store.iterateFd(a, store_fd) catch |err| return hashMapErr(err);
    defer it.deinit();
    while (try nextDirEntry(&it)) |ent| {
        if (!store.isTopName(ent.name) and !store.isFinderFile(ent.name, ent.kind)) return try a.dupe(u8, ent.name);
    }
    return null;
}

/// Removes what `leftoverAtTop` finds from a new store before it goes live: work folders of this run,
/// and what an older qpk left in the store that this one was copied from.
fn dropLeftoversAtTop(a: Allocator, stage: []const u8) FetchError!void {
    var dir = store.Dir.openPath(a, stage) catch |err| return hashMapErr(err);
    defer dir.close();
    while (try leftoverAtTop(a, dir.fd)) |name| {
        defer a.free(name);
        _ = fsopen.removeTreeAt(a, dir.fd, name) catch |err| return hashMapFsErr(err);
    }
}

test "error-path: printAbsoluteLinks" {
    const qsgate = @import("qsgate");
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "pkg/sub");
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/sub/file", .data = "x" });
    try tmp.dir.symLink(io, "/tmp", "pkg/sub/abs", .{});
    try tmp.dir.symLink(io, "file", "pkg/sub/rel", .{});
    const root = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}/pkg", .{&tmp.sub_path});
    defer std.testing.allocator.free(root);
    var pkg = store.Dir.openPath(std.testing.allocator, root) catch |err| return hashMapErr(err);
    defer pkg.close();
    const runs = try qsgate.run(struct {
        fn body(a: Allocator, fd: fsopen.Fd) !void {
            try printAbsoluteLinks(a, fd, "", "p", 0);
        }
    }.body, .{pkg.fd});
    try std.testing.expect(runs >= 3);
}

test "error-path: refuseExtraPackages" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/store", .{&tmp.sub_path});
    defer gpa.free(root);
    var sec = try manifest.LockSection.initCopy(gpa, "cpu/linux/x86_64", "cpu", "linux", "x86_64");
    defer sec.deinit(gpa);
    try refuseExtraPackages(gpa, root, &sec, "qpk install");
    try tmp.dir.createDirPath(io, "store/libs");
    const runs = try qsgate.run(struct {
        fn body(a: Allocator, dir: []const u8, s: *const manifest.LockSection) !void {
            try refuseExtraPackages(a, dir, s, "qpk install");
        }
    }.body, .{ root, &sec });
    try std.testing.expect(runs >= 2);
    try tmp.dir.createDirPath(io, "store/libs/stray");
    try std.testing.expectError(error.HashMismatch, refuseExtraPackages(gpa, root, &sec, "qpk install"));
}

test "error-path: leftoverAtTop, dropLeftoversAtTop" {
    const qsgate = @import("qsgate");
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}/store", .{&tmp.sub_path});
    defer std.testing.allocator.free(root);
    const runs = try qsgate.run(struct {
        fn body(a: Allocator, stage: []const u8, dir: std.Io.Dir, io_in: std.Io) !void {
            dir.createDirPath(io_in, "store/.staging/build-a-1") catch return error.TestUnexpectedResult;
            dir.createDirPath(io_in, "store/.partial") catch return error.TestUnexpectedResult;
            dir.createDirPath(io_in, "store/libs/a") catch return error.TestUnexpectedResult;
            dir.writeFile(io_in, .{ .sub_path = "store/.qpk-lock", .data = "x" }) catch return error.TestUnexpectedResult;
            dir.writeFile(io_in, .{ .sub_path = "store/.DS_Store", .data = "x" }) catch return error.TestUnexpectedResult;
            try dropLeftoversAtTop(a, stage);
            var opened = store.Dir.openPath(a, stage) catch |err| return hashMapErr(err);
            defer opened.close();
            try std.testing.expectEqual(@as(?[]u8, null), try leftoverAtTop(a, opened.fd));
            for ([_][]const u8{ "store/libs/a", "store/.qpk-lock", "store/.DS_Store" }) |kept| {
                dir.access(io_in, kept, .{}) catch return error.TestUnexpectedResult;
            }
        }
    }.body, .{ root, tmp.dir, io });
    try std.testing.expect(runs >= 3);
}

/// How `verifySection` checks a store.
pub const SectionCheck = struct {
    /// What to do about an entry at the top of the store that qpk does not put there. Rollback and
    /// recovery allow it: qpk 0.6.0 can have published a work folder, and no lookup reads one.
    top_level: enum { allow, refuse } = .allow,
    /// Only the packages of these kinds, and no search for extra packages.
    kinds: ?[]const manifest.DepKind = null,
    /// Print each entry that the section does not name.
    report_extra: bool = true,
    /// Also compare the flat runtime libraries.
    libraries: bool = false,
    /// Print each failure as `<cmd>: FAIL ...`. Only for entries of `quickpack.lock`.
    cmd: ?[]const u8 = null,
    /// The key of the section, for messages.
    section: ?[]const u8 = null,

    fn fail(self: SectionCheck, comptime fmt: []const u8, args: anytype) void {
        if (self.cmd) |cmd| std.debug.print("{s}: FAIL " ++ fmt ++ "\n", .{cmd} ++ args);
    }
};

/// A package that `verifySection` accepted.
pub const VerifiedPackage = struct {
    entry: *const manifest.LockEntry,
    dir: *const store.Dir,
    receipt: *const receipt_mod.Receipt,
    /// The files are the checked source, and the build that the lock wants did not run yet.
    not_built: bool,
};

/// The one check of a store against a lock section (#953 R2), for install, rollback, recovery,
/// `qpk verify` and `qpk scan`: every package is there and has its digest, no link leads out of it, it
/// holds no Git metadata, and the store holds nothing between or beside the packages.
/// `visitor` is `{}`, or a pointer for the checks that only one command makes: `beforeDigest(st,
/// entry, dir)`, where a lock that is out of date is named before its digest fails, and
/// `package(VerifiedPackage)`.
pub fn verifySection(
    a: Allocator,
    root: []const u8,
    entries: []const manifest.LockEntry,
    target_os: []const u8,
    check: SectionCheck,
    visitor: anytype,
) !void {
    var opened_st = try store.Store.openRoot(a, root);
    defer opened_st.deinit(a);
    const st = switch (opened_st) {
        .ok => |*s| s,
        .missing => {
            for (entries) |e| {
                if (!kindMatchesFilter(e.kind, check.kinds)) continue;
                check.fail("{s}: package folder is not installed", .{e.name});
                return if (check.cmd != null) error.NotInstalled else error.HashMismatch;
            }
            return;
        },
        .wrong_type => |issue| {
            check.fail("{s}: store path {s} ({s})", .{ root, issue.reason, issue.path });
            return error.PathEscape;
        },
        .unreadable => |issue| {
            check.fail("{s}: store path {s} ({s})", .{ root, issue.reason, issue.path });
            return error.IoFailed;
        },
    };
    var rec = receipt_mod.Receipt.readOptionalFromStoreFd(a, st.fd) catch |err| {
        check.fail("invalid {s}/{s}: {s}", .{ root, receipt_mod.RECEIPT_FILE, @errorName(err) });
        return err;
    };
    defer rec.deinit();
    for (entries) |*e| {
        if (!kindMatchesFilter(e.kind, check.kinds)) continue;
        var opened_pkg = try st.openPackage(e.kind, e.name);
        defer opened_pkg.deinit(a);
        const pkg = switch (opened_pkg) {
            .ok => |*d| d,
            .missing => {
                check.fail("{s}: package folder is not installed", .{e.name});
                return error.NotInstalled;
            },
            .wrong_type => |issue| {
                check.fail("{s}: package folder {s} ({s})", .{ e.name, issue.reason, issue.path });
                return error.PathEscape;
            },
            .unreadable => |issue| {
                check.fail("{s}: package folder {s} ({s})", .{ e.name, issue.reason, issue.path });
                return error.IoFailed;
            },
        };
        // The real path of the package folder is the root that no link may leave.
        const fs_path = try store.packagePath(a, root, e.kind, e.name);
        defer a.free(fs_path);
        const real = try realpathAlloc(a, fs_path);
        defer a.free(real);
        checkNoEscapingSymlinksDir(a, pkg, real, "", 0) catch |err| {
            if (err == FetchError.PathEscape) check.fail("{s} ({s}): a link leads out of the package, or to nothing", .{ e.name, pkg.path });
            return err;
        };
        assertNoGitMetadataFd(a, pkg.fd) catch |err| {
            if (err == FetchError.GitMetadataPath)
                check.fail("{s} ({s}): git metadata entry found inside installed package; reinstall with {f}", .{ e.name, pkg.path, process_scope.here(&.{ .{ .id = .lock }, .{ .id = .install } }) });
            return err;
        };
        if (@TypeOf(visitor) != void) try visitor.beforeDigest(st, e, pkg);
        if (check.cmd != null) _ = try lock_reader.requirePin(e, process_scope.invocation());
        var digest_out = try verifyLockedDigest(a, pkg, e, check.section, &rec);
        defer digest_out.deinit(a);
        switch (digest_out) {
            .match, .not_built => {},
            .mismatch => |mm| {
                check.fail("{s} ({s}): expected {s}, got {s}", .{ e.name, pkg.path, mm.expected, mm.actual });
                return error.HashMismatch;
            },
            .wrong_type => |issue| {
                check.fail("{s}: {s} {s}", .{ e.name, issue.path, issue.reason });
                return error.PathEscape;
            },
            .unreadable => |issue| {
                check.fail("{s}: {s} {s}", .{ e.name, issue.path, issue.reason });
                return error.IoFailed;
            },
        }
        if (@TypeOf(visitor) != void) try visitor.package(.{
            .entry = e,
            .dir = pkg,
            .receipt = &rec,
            .not_built = digest_out == .not_built,
        });
    }
    if (check.kinds == null and try storeHasExtraPackages(a, st, entries, target_os, check.report_extra)) {
        check.fail("{s} holds files that the lock does not name; run {f}", .{ root, process_scope.here(&.{.{ .id = .install }}) });
        return error.HashMismatch;
    }
    if (check.top_level == .refuse) {
        if (try leftoverAtTop(a, st.fd)) |name| {
            defer a.free(name);
            check.fail("unexpected entry '{s}' in {s} (an older qpk can have left it); run {f} to rebuild", .{ name, root, process_scope.here(&.{.{ .id = .install }}) });
            return error.HashMismatch;
        }
    }
    if (check.libraries) try runtimeLibrariesImpl(a, root, entries, target_os, null, null, check.cmd);
}

/// Prints any unexpected store entries against the first section when multi-section
/// recovery/rollback fails to match any section, without emitting false lines while probing.
fn reportUnexpectedOnTotalFailure(
    a: Allocator,
    root: []const u8,
    sections: []const manifest.LockSection,
) !void {
    if (sections.len == 0) return;
    var opened_st = try store.Store.openRoot(a, root);
    defer opened_st.deinit(a);
    switch (opened_st) {
        .ok => |*st| _ = try storeHasExtraPackages(a, st, sections[0].entries.items, sections[0].os, true),
        .missing => {},
        .wrong_type => return error.PathEscape,
        .unreadable => return error.IoFailed,
    }
}

fn verifyPackagePayload(a: Allocator, _: std.Io, live_dir: []const u8, payload: []const u8) anyerror!void {
    var lf = try lock_reader.parseBytes(a, payload, .{
        .command = "",
        .invocation = process_scope.invocation(),
        .missing = .empty,
        .legacy_v1 = .allow,
        .earlier_v4 = .refuse,
        .v4 = .allow,
    });
    defer lf.deinit();
    _ = try installedSection(a, live_dir, &lf, true);
}

pub const InstalledSection = struct {
    entries: []const manifest.LockEntry,
    /// Null for a legacy lock, which has no sections.
    key: ?[]const u8,
};

/// The section of `lf` that describes the files in `store_root`. A store holds one section (#953 R2).
pub fn installedSection(a: Allocator, store_root: []const u8, lf: *const manifest.Lockfile, report: bool) !InstalledSection {
    if (lf.isLegacy()) {
        try verifySection(a, store_root, lf.entries.items, backend_catalog.osNameFromTag(builtin.os.tag), .{ .report_extra = report, .libraries = true }, {});
        return .{ .entries = lf.entries.items, .key = null };
    }
    const single = lf.sections.items.len <= 1;
    for (lf.sections.items) |*sec| {
        verifySection(a, store_root, sec.entries.items, sec.os, .{ .report_extra = report and single, .libraries = true }, {}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => continue,
        };
        return .{ .entries = sec.entries.items, .key = sec.key };
    }
    if (report and !single) {
        try reportUnexpectedOnTotalFailure(a, store_root, lf.sections.items);
        std.debug.print("qpk: the files in {s} do not match any section of their lock\n", .{store_root});
    }
    return error.HashMismatch;
}

// The lock inside the directory is authoritative during publication. The
// project lock is a regular file so it remains portable through source control.
/// Reconciles user-scope command links from the live `.quickpack/` tree when in user
/// scope and either transaction recovery ran or `.qpk-bins-dirty` is present (#1624).
pub fn reconcileUserScopeFromLiveStore(
    a: Allocator,
    io: std.Io,
    home_env: home_env_mod.HomeEnv,
    explicit_global_dir: ?[]const u8,
    force_reconcile: bool,
) !bool {
    const bin_links = @import("bin_links.zig");
    const gdir_opt = try bin_links.detectUserScopeGlobalDir(a, home_env, explicit_global_dir);
    const gdir = gdir_opt orelse return false;
    defer a.free(gdir);

    const had_dirty = try bin_links.hasBinsDirty(a, gdir);
    if (!force_reconcile and !had_dirty) return false;

    var opened_live = try store.Store.openOptional(a, ".", .live);
    defer opened_live.deinit(a);
    if (opened_live != .ok) {
        _ = try bin_links.reconcileGlobalBins(a, io, home_env, gdir, &.{});
        try bin_links.clearBinsDirty(a, gdir);
        return true;
    }

    var live_read = lock_reader.read(a, opened_live.ok.fd, ".qpk-lock", store.STORE_LOCK_DISPLAY_PATH, .{
        .command = "",
        .invocation = process_scope.invocation(),
        .missing = .empty,
        .legacy_v1 = .allow,
        .v4 = .allow,
        .earlier_v4 = .rewrite,
    }) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        // `quickpack.lock` is not the problem, so the error is not one of that file.
        std.debug.print("qpk: cannot read {s} ({s}), so the command links cannot be checked; run {f}\n", .{
            store.STORE_LOCK_DISPLAY_PATH, @errorName(err), process_scope.here(&.{ .{ .id = .clean }, .{ .id = .install } }),
        });
        return error.ModifiedInstallation;
    };
    defer live_read.deinit(a);
    if (!live_read.wasPresent()) {
        _ = try bin_links.reconcileGlobalBins(a, io, home_env, gdir, &.{});
        try bin_links.clearBinsDirty(a, gdir);
        return true;
    }

    const lf = &live_read.lock;
    var entries_slice: []const manifest.LockEntry = &.{};
    if (lf.isLegacy()) {
        entries_slice = lf.entries.items;
    } else if (lf.sections.items.len == 1) {
        entries_slice = lf.sections.items[0].entries.items;
    } else {
        for (lf.sections.items) |*sec| {
            var all_present = true;
            for (sec.entries.items) |*e| {
                var opened_pkg = try opened_live.ok.openPackage(e.kind, e.name);
                defer opened_pkg.deinit(a);
                if (opened_pkg != .ok) {
                    all_present = false;
                    break;
                }
            }
            if (all_present) {
                entries_slice = sec.entries.items;
                break;
            }
        }
    }

    const roots = try bin_links.extractRootEntriesAlloc(a, entries_slice);
    defer a.free(roots);
    _ = try bin_links.reconcileGlobalBins(a, io, home_env, gdir, roots);
    try bin_links.clearBinsDirty(a, gdir);
    return true;
}

/// The one place that opens the project generation for writing: acquires exclusive `LOCK_EX` on
/// `.qpk-history/.lock`, runs crash recovery if pending, then reads lock & manifest. The caller
/// repairs the command links (`reconcileUserScopeFromLiveStore`): `qpk gc` first makes space for
/// that, every other command uses `openGenerationWrite`.
pub fn openGenerationWriteLinksLater(a: Allocator, io: std.Io, home_env: home_env_mod.HomeEnv) !activation.Generation {
    try home_env_mod.refuseQpkHomeAsProject(a, home_env);
    return activation.Generation.openWrite(a, io, writeJournalCfg(home_env));
}

/// Opens the project generation for writing, and reconciles user-scope command links when recovery
/// ran or `.qpk-bins-dirty` is set.
pub fn openGenerationWrite(
    a: Allocator,
    io: std.Io,
    home_env: home_env_mod.HomeEnv,
    explicit_global_dir: ?[]const u8,
) !activation.Generation {
    var gen = try openGenerationWriteLinksLater(a, io, home_env);
    errdefer gen.deinit();
    _ = try reconcileUserScopeFromLiveStore(a, io, home_env, explicit_global_dir, gen.recovered);
    return gen;
}

/// Opens the project generation read-only: acquires shared `LOCK_SH` on
/// `.qpk-history/.lock` (when present, ROFS-safe), NEVER runs recovery (returns
/// `RecoveryRequired` if pending/journal exists), then reads lock & manifest.
pub fn openGenerationRead(a: Allocator, io: std.Io) !activation.Generation {
    return activation.Generation.openRead(a, io, pkg_journal_cfg);
}

/// Recovers any interrupted project transaction under exclusive `LOCK_EX` (`qpk recover`),
/// and in user scope reconciles command links whenever recovery ran or `.qpk-bins-dirty` is present.
pub fn recoverProject(
    a: Allocator,
    io: std.Io,
    home_env: home_env_mod.HomeEnv,
    explicit_global_dir: ?[]const u8,
) !bool {
    var gen = try openGenerationWriteLinksLater(a, io, home_env);
    defer gen.deinit();
    const bin_reconciled = try reconcileUserScopeFromLiveStore(a, io, home_env, explicit_global_dir, gen.recovered);
    if (gen.recovered) {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const aa = arena.allocator();
        if (try gen.lock()) |bytes| {
            const lf = try lock_reader.parseBytes(aa, bytes, .{ .command = "", .invocation = process_scope.invocation(), .missing = .empty, .legacy_v1 = .allow, .v4 = .allow, .earlier_v4 = .rewrite });
            if (installedSection(aa, manifest.STORE_DIR, &lf, false)) |section| {
                try printLiveNotBuilt(aa, "qpk recover", section.entries);
            } else |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                // `quickpack.lock` can be newer than the installed files; `qpk verify` tells.
                else => {},
            }
        }
    }
    return gen.recovered or bin_reconciled;
}

pub const PublishGenerationResult = struct {
    outcome: activation.Generation.Outcome,
    linked_bins: usize = 0,
    unlinked_bins: usize = 0,
};

/// Single publish-and-reconcile owner for `.quickpack/` generations (#1624).
/// In user scope (detected from `explicit_global_dir`, `<QUICKPACK_HOME>/global`, or
/// `.qpk-bin-links.tsv`):
/// 1. Pre-validates ALL root packages in `stage` BEFORE publishing;
/// 2. Durably marks `.qpk-bins-dirty` BEFORE swapping `.quickpack/`;
/// 3. Publishes via `gen.publishWithHooks`;
/// 4. Immediately reconciles `QPK_INSTALL_DIR` / `$HOME/.local/bin` and `.qpk-bin-links.tsv`
///    against the live root entries and clears `.qpk-bins-dirty` (`linkAfterCommit`: a failure
///    here is a note, never an error).
pub fn publishGeneration(
    allocator: Allocator,
    io: std.Io,
    gen: *activation.Generation,
    stage: [:0]const u8,
    lock_change: activation.Generation.LockChange,
    hooks: activation.PublishHooks,
    home_env: home_env_mod.HomeEnv,
    explicit_global_dir: ?[]const u8,
    root_entries: []const @import("bin_links.zig").RootBinTarget,
    no_modify_path: bool,
    retain_out: ?*bool,
) !PublishGenerationResult {
    const bin_links = @import("bin_links.zig");
    const gdir_opt = try bin_links.detectUserScopeGlobalDir(allocator, home_env, explicit_global_dir);
    defer if (gdir_opt) |g| allocator.free(g);

    var was_dirty = false;
    if (gdir_opt) |gdir| {
        try bin_links.validateStagedGlobalBins(allocator, io, home_env, gdir, stage, root_entries);
        was_dirty = try bin_links.hasBinsDirty(allocator, gdir);
        try bin_links.markBinsDirty(allocator, gdir);
    }

    try checkpoint("crash:staged");
    const pub_res = gen.publishWithHooks(stage, lock_change, hooks);
    if (retain_out) |ro| ro.* = pub_res.outcome != .not_started;
    if (pub_res.outcome == .not_started) {
        if (gdir_opt) |gdir| {
            if (!was_dirty) {
                try bin_links.clearBinsDirty(allocator, gdir);
            }
        }
    }
    if (pub_res.err) |err| return err;

    if (gdir_opt) |gdir| {
        try checkpoint("crash:after-publish-before-bins");
        const sres = try bin_links.linkAfterCommit(allocator, io, home_env, gdir, root_entries, no_modify_path);
        return .{
            .outcome = pub_res.outcome,
            .linked_bins = sres.linked,
            .unlinked_bins = sres.unlinked,
        };
    }

    return .{ .outcome = pub_res.outcome };
}

/// Opens a read-only `ScanView` for `qpk scan` (acquires `LOCK_SH` when present,
/// NEVER runs recovery, preserves a refused live store for HIGH finding reporting).
pub fn openScanView(a: Allocator, io: std.Io) !activation.ScanView {
    return activation.Generation.openScanView(a, io, pkg_journal_cfg);
}

pub fn checkpoint(comptime point: []const u8) !void {
    const root = @import("root");
    if (@hasDecl(root, "inject")) try root.inject(point);
}

fn hookEnospcDraft() activation.StoreError!void {
    try checkpoint("enospc:draft");
}

fn hookCrashDraft() activation.StoreError!void {
    try checkpoint("crash:draft");
}

fn hookCrashPending() activation.StoreError!void {
    try checkpoint("crash:pending");
}

fn hookCrashExchanged() activation.StoreError!void {
    try checkpoint("crash:exchanged");
}

fn hookEnospcPublish() activation.StoreError!void {
    try checkpoint("enospc:publish");
}

fn hookCrashPublished() activation.StoreError!void {
    try checkpoint("crash:published");
}

fn pkgPublishHooks() activation.PublishHooks {
    return .{
        .on_enospc_draft = hookEnospcDraft,
        .on_crash_draft = hookCrashDraft,
        .on_crash_pending = hookCrashPending,
        .on_crash_exchanged = hookCrashExchanged,
        .on_enospc_publish = hookEnospcPublish,
        .on_crash_published = hookCrashPublished,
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
        for (self.expected.keys(), self.expected.values()) |k, v| {
            a.free(k);
            a.free(v.rel);
        }
        self.expected.deinit(a);
    }
};

/// Single owner of the runtime library wiring map for a given `kind` (`.backend` or `.kernel`).
/// Used by `runtimeLibraries` write mode, read mode, and `qpk scan` verified-store native trust.
fn collectKindWiringMap(
    a: Allocator,
    st: *const store.Store,
    entries: []const manifest.LockEntry,
    kind: manifest.DepKind,
    suffix: []const u8,
    cmd_prefix: ?[]const u8,
) !KindWiring {
    var wiring: KindWiring = .{};
    errdefer wiring.deinit(a);

    for (entries) |e| {
        if (e.kind != kind) continue;
        if (!manifest.isSafeName(e.name)) return error.InvalidPath;
        var files: std.ArrayListUnmanaged([]u8) = undefined;
        {
            var opened_pkg = try st.openPackage(kind, e.name);
            var pkg = switch (opened_pkg) {
                .ok => |d| d,
                .missing => |*issue| {
                    issue.deinit(st.allocator);
                    return error.HashMismatch;
                },
                .wrong_type => |*issue| {
                    defer issue.deinit(st.allocator);
                    if (cmd_prefix) |cmd| {
                        std.debug.print("{s}: package folder for '{s}' {s} ({s})\n", .{ cmd, e.name, issue.reason, issue.path });
                    }
                    return error.PathEscape;
                },
                .unreadable => |*issue| {
                    defer issue.deinit(st.allocator);
                    if (cmd_prefix) |cmd| {
                        std.debug.print("{s}: package folder for '{s}' {s} ({s})\n", .{ cmd, e.name, issue.reason, issue.path });
                    }
                    return error.IoFailed;
                },
            };
            files = collectFilesInDir(a, &pkg) catch |err| {
                pkg.close();
                return err;
            };
            var has_lib = false;
            for (files.items) |rel| {
                if (std.mem.endsWith(u8, rel, suffix)) {
                    has_lib = true;
                    break;
                }
            }
            if (!has_lib or wiring.open_pkgs.contains(e.name)) {
                pkg.close();
            } else {
                wiring.open_pkgs.put(a, e.name, pkg) catch |err| {
                    pkg.close();
                    for (files.items) |rel| a.free(rel);
                    files.deinit(a);
                    return err;
                };
            }
        }
        defer {
            for (files.items) |rel| a.free(rel);
            files.deinit(a);
        }
        for (files.items) |rel| {
            if (!std.mem.endsWith(u8, rel, suffix)) continue;
            const base = std.fs.path.basename(rel);
            if (!manifest.isSafeName(base)) return error.InvalidPath;
            if (wiring.expected.contains(base)) return error.RuntimeLibraryConflict;
            try wiring.expected.ensureUnusedCapacity(a, 1);
            const name = try a.dupe(u8, base);
            errdefer a.free(name);
            const rel_d = try a.dupe(u8, rel);
            wiring.expected.putAssumeCapacityNoClobber(name, .{ .entry = e.name, .rel = rel_d });
        }
    }
    return wiring;
}

fn insertTrustedPath(allocator: Allocator, out_trusted: *std.StringHashMapUnmanaged(void), path: []const u8) !void {
    if (out_trusted.contains(path)) return;
    try out_trusted.ensureUnusedCapacity(allocator, 1);
    const key_dup = try allocator.dupe(u8, path);
    out_trusted.putAssumeCapacity(key_dup, {});
}

fn runtimeLibrariesImpl(
    allocator: Allocator,
    root: []const u8,
    entries: []const manifest.LockEntry,
    target_os: []const u8,
    write_io: ?std.Io,
    out_trusted: ?*std.StringHashMapUnmanaged(void),
    cmd_prefix: ?[]const u8,
) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const suffix = try manifest.dynamicLibSuffixForOs(target_os);
    var opened_st = try store.Store.openRoot(a, root);
    defer opened_st.deinit(a);
    const st: *const store.Store = switch (opened_st) {
        .ok => |*s| s,
        .missing => {
            for (entries) |e| {
                if (e.kind == .backend or e.kind == .kernel) return error.HashMismatch;
            }
            return;
        },
        .wrong_type => |issue| {
            if (cmd_prefix) |cmd| {
                std.debug.print("{s}: store path {s} ({s})\n", .{ cmd, issue.reason, issue.path });
            }
            return error.PathEscape;
        },
        .unreadable => |issue| {
            if (cmd_prefix) |cmd| {
                std.debug.print("{s}: store path {s} ({s})\n", .{ cmd, issue.reason, issue.path });
            }
            return error.IoFailed;
        },
    };
    const real_root: ?[]u8 = if (out_trusted != null) try realpathAlloc(a, root) else null;

    for ([_]manifest.DepKind{ .backend, .kernel }) |kind| {
        const flat_kind: store.FlatDir = if (kind == .backend) .backends else .plugins;
        const folder = try store.flatPath(a, root, flat_kind);
        var wiring = try collectKindWiringMap(a, st, entries, kind, suffix, cmd_prefix);
        defer wiring.deinit(a);

        var opened_flat = try st.openFlat(flat_kind);
        defer opened_flat.deinit(a);
        const flat_dir_opt: ?*const store.Dir = switch (opened_flat) {
            .ok => |*d| d,
            .missing => null,
            .wrong_type => |issue| {
                if (cmd_prefix) |cmd| {
                    std.debug.print("{s}: store folder {s} ({s})\n", .{ cmd, issue.reason, issue.path });
                }
                return error.PathEscape;
            },
            .unreadable => |issue| {
                if (cmd_prefix) |cmd| {
                    std.debug.print("{s}: store folder {s} ({s})\n", .{ cmd, issue.reason, issue.path });
                }
                return error.IoFailed;
            },
        };
        if (flat_dir_opt == null and wiring.expected.count() == 0) continue;
        if (write_io) |io| try std.Io.Dir.cwd().createDirPath(io, folder);

        if (flat_dir_opt == null) {
            // Read mode with expected libraries but no flat folder: mismatch.
            if (write_io == null and wiring.expected.count() > 0) return error.HashMismatch;
        } else {
            const flat_dir = flat_dir_opt.?;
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
            } else |err| {
                if (cmd_prefix) |cmd| {
                    std.debug.print("{s}: store folder is not readable ({s})\n", .{ cmd, flat_dir.path });
                }
                return err;
            }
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
                if (statKindNoFollow(a, src_path) != .file) return error.HashMismatch;
                if (statKindNoFollow(a, dst) != null) return error.RuntimeLibraryConflict;
                try tools.runVoid(a, io, .copy_fs, .{
                    .copy_mode = .plain,
                    .copy_src = src_path,
                    .copy_dst = dst,
                });
            } else {
                const flat_dir = flat_dir_opt.?;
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

pub fn runtimeLibrariesEntries(
    allocator: Allocator,
    root: []const u8,
    entries: []const manifest.LockEntry,
    target_os: []const u8,
    write_io: ?std.Io,
    out_trusted: ?*std.StringHashMapUnmanaged(void),
) !void {
    return runtimeLibrariesImpl(allocator, root, entries, target_os, write_io, out_trusted, null);
}

// The loader searches a flat directory. Every name must have exactly one
// owner, and every copy must match its locked source, including on rollback.
// Read mode opens every package and the flat folder through handles; write mode
// (under the writer lock) keeps `cp` on the package paths.
pub fn runtimeLibraries(allocator: Allocator, root: []const u8, lf: *const manifest.Lockfile, write_io: ?std.Io) !void {
    return runtimeLibrariesImpl(allocator, root, lf.defaultEntries(), lockfileDefaultOs(lf), write_io, null, null);
}

pub fn runtimeLibrariesForSection(allocator: Allocator, root: []const u8, sec: *const manifest.LockSection, write_io: ?std.Io) !void {
    return runtimeLibrariesImpl(allocator, root, sec.entries.items, sec.os, write_io, null, null);
}

pub fn runtimeLibrariesForSectionCmd(
    allocator: Allocator,
    root: []const u8,
    sec: *const manifest.LockSection,
    cmd_prefix: []const u8,
) !void {
    return runtimeLibrariesImpl(allocator, root, sec.entries.items, sec.os, null, null, cmd_prefix);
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
    return runtimeLibrariesImpl(allocator, root, lf.defaultEntries(), lockfileDefaultOs(lf), null, out_trusted, null);
}

fn kindMatchesFilter(kind: manifest.DepKind, kinds: ?[]const manifest.DepKind) bool {
    const filter = kinds orelse return true;
    for (filter) |k| {
        if (k == kind) return true;
    }
    return false;
}

pub fn verifyGeneration(a: Allocator, root: []const u8, lf: *const manifest.Lockfile) !void {
    return verifySection(a, root, lf.defaultEntries(), lockfileDefaultOs(lf), .{}, {});
}

// Compute reachability from project edges, not reference counts. An orphaned
// cycle can still have positive inbound counts at every node.
fn pruneStore(a: Allocator, lf: *manifest.Lockfile, project: []const u8, removed: []const []const u8, stage: []const u8) !usize {
    try detachRoots(a, lf, project, removed);
    for (lf.entries.items) |*e| {
        if (e.edges.items.len == 0) {
            if (!manifest.isSafeName(e.name)) return error.InvalidPath;
            const path = try store.packagePath(a, stage, e.kind, e.name);
            defer a.free(path);
            try deleteRelTreeFsopen(a, path);
        }
    }
    const before = lf.entries.items.len;
    lf.pruneUnvisited();
    return before - lf.entries.items.len;
}

fn pruneWeight(a: Allocator, lf: *manifest.Lockfile, project: []const u8, weight_name: []const u8, stage: []const u8) !usize {
    try detachWeight(a, lf, project, weight_name);
    var opened_st = try store.Store.openRoot(a, stage);
    defer opened_st.deinit(a);
    const stage_st = switch (opened_st) {
        .ok => |*s| s,
        .missing => null,
        .wrong_type => return error.PathEscape,
        .unreadable => return error.IoFailed,
    };
    for (lf.entries.items) |*e| {
        if (e.edges.items.len == 0) {
            if (!manifest.isSafeName(e.name)) return error.InvalidPath;
            if (stage_st) |st| {
                var opened_kind = try st.openKind(e.kind);
                defer opened_kind.deinit(a);
                switch (opened_kind) {
                    .ok => |*kd| {
                        _ = fsopen.removeTreeAt(a, kd.fd, e.name) catch |err| switch (err) {
                            fsopen.Error.OutOfMemory => return error.OutOfMemory,
                            fsopen.Error.IsSymlink, fsopen.Error.PathEscape => return error.PathEscape,
                            else => return error.IoFailed,
                        };
                    },
                    .missing => {},
                    .wrong_type => return error.PathEscape,
                    .unreadable => return error.IoFailed,
                }
            }
        }
    }
    const before = lf.entries.items.len;
    lf.pruneUnvisited();
    return before - lf.entries.items.len;
}

/// Copies the live `.quickpack/` store into `stage` using native CoW cloning (`clonefile`/`FICLONE`)
/// for package directories while preserving any top-level `runtime` symlink and optionally skipping
/// `weights/<skip_weight>`, so that a change of one package needs no space for the bytes of the others.
fn cloneStoreToStage(
    a: Allocator,
    io: std.Io,
    dst_stage: []const u8,
    skip_weight: ?[]const u8,
) !void {
    var dst_dir = fsopen.makeDirBeneath(a, fsopen.CWD, dst_stage, .{ .source = .project, .max_bytes = 0 }) catch |err| return hashMapFsErr(err);
    defer dst_dir.close();

    var opened_live = try store.Store.openOptional(a, ".", .live);
    defer opened_live.deinit(a);
    const live_st = switch (opened_live) {
        .ok => |*s| s,
        .missing => return,
        .wrong_type => return error.PathEscape,
        .unreadable => return error.IoFailed,
    };

    var it = fsopen.iterate(a, live_st.fd) catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        else => return error.IoFailed,
    };
    defer it.deinit();
    while (it.next() catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        else => return error.IoFailed,
    }) |ent| {
        switch (ent.kind) {
            .symlink, .file => {
                const src_p = try std.fmt.allocPrint(a, "{s}/{s}", .{ live_st.root_path, ent.name });
                defer a.free(src_p);
                const dst_p = try std.fmt.allocPrint(a, "{s}/{s}", .{ dst_stage, ent.name });
                defer a.free(dst_p);
                try tools.runVoid(a, io, .copy_fs, .{
                    .copy_mode = .no_deref,
                    .copy_src = src_p,
                    .copy_dst = dst_p,
                });
            },
            .directory => {
                var sub_src = fsopen.openDirBeneath(a, live_st.fd, ent.name) catch |err| switch (err) {
                    fsopen.Error.OutOfMemory => return error.OutOfMemory,
                    fsopen.Error.IsSymlink, fsopen.Error.PathEscape => return error.PathEscape,
                    else => return error.IoFailed,
                };
                defer sub_src.close();
                var sub_dst = fsopen.createAndOpenDirAt(a, dst_dir.fd, ent.name, 0o755) catch |err| return hashMapFsErr(err);
                defer sub_dst.close();
                if (skip_weight != null and std.mem.eql(u8, ent.name, manifest.DepKind.weight.sectionPrefix())) {
                    var wit = fsopen.iterate(a, sub_src.fd) catch |err| switch (err) {
                        fsopen.Error.OutOfMemory => return error.OutOfMemory,
                        else => return error.IoFailed,
                    };
                    defer wit.deinit();
                    while (wit.next() catch |err| switch (err) {
                        fsopen.Error.OutOfMemory => return error.OutOfMemory,
                        else => return error.IoFailed,
                    }) |went| {
                        if (std.mem.eql(u8, went.name, skip_weight.?)) continue;
                        if (went.kind == .directory) {
                            var w_src = fsopen.openDirBeneath(a, sub_src.fd, went.name) catch |err| switch (err) {
                                fsopen.Error.OutOfMemory => return error.OutOfMemory,
                                fsopen.Error.IsSymlink, fsopen.Error.PathEscape => return error.PathEscape,
                                else => return error.IoFailed,
                            };
                            defer w_src.close();
                            var w_dst = fsopen.createAndOpenDirAt(a, sub_dst.fd, went.name, 0o755) catch |err| return hashMapFsErr(err);
                            defer w_dst.close();
                            _ = fsopen.cloneOrCopyTreeAt(a, w_src.fd, w_dst.fd, .{ .preserve_relative_symlinks = true, .mode_use = .digest }) catch |err| return hashMapFsErr(err);
                        } else {
                            const src_p = try std.fmt.allocPrint(a, "{s}/{s}/{s}", .{ live_st.root_path, ent.name, went.name });
                            defer a.free(src_p);
                            const dst_p = try std.fmt.allocPrint(a, "{s}/{s}/{s}", .{ dst_stage, ent.name, went.name });
                            defer a.free(dst_p);
                            try tools.runVoid(a, io, .copy_fs, .{
                                .copy_mode = .no_deref,
                                .copy_src = src_p,
                                .copy_dst = dst_p,
                            });
                        }
                    }
                } else {
                    _ = fsopen.cloneOrCopyTreeAt(a, sub_src.fd, sub_dst.fd, .{ .preserve_relative_symlinks = true, .mode_use = .digest }) catch |err| return hashMapFsErr(err);
                }
            },
            else => {},
        }
    }
}

pub const ResolvedDeclaredWeight = struct {
    dep: manifest.DepSpec,
    requester_from: []u8,
    requester_slot_key: [32]u8,
    is_transitive: bool,

    pub fn deinit(self: *ResolvedDeclaredWeight, a: Allocator) void {
        self.dep.deinit(a);
        a.free(self.requester_from);
    }

    pub fn asSelected(self: *const ResolvedDeclaredWeight) SelectedWeight {
        return .{
            .dep = &self.dep,
            .requester_from = self.requester_from,
            .requester_slot_key = self.requester_slot_key,
            .is_transitive = self.is_transitive,
        };
    }
};

fn collectInstalledModelSlotNames(a: Allocator, st: *const store.Store) ![][]u8 {
    var names: std.ArrayListUnmanaged([]u8) = .empty;
    errdefer {
        for (names.items) |n| a.free(n);
        names.deinit(a);
    }
    var opened_kind = try st.openKind(.model);
    defer opened_kind.deinit(a);
    const kind_dir = switch (opened_kind) {
        .ok => |*d| d,
        .missing => return names.toOwnedSlice(a),
        .wrong_type => return error.PathEscape,
        .unreadable => return error.IoFailed,
    };
    var it = kind_dir.iterate() catch return error.IoFailed;
    defer it.deinit();
    while (it.next() catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.IoFailed,
    }) |ent| {
        if (ent.kind != .directory) continue;
        if (!manifest.isSafeName(ent.name)) continue;
        const dup_name = try a.dupe(u8, ent.name);
        errdefer a.free(dup_name);
        try names.append(a, dup_name);
    }
    std.mem.sort([]u8, names.items, {}, struct {
        fn lessThan(_: void, lhs: []u8, rhs: []u8) bool {
            return std.mem.lessThan(u8, lhs, rhs);
        }
    }.lessThan);
    return names.toOwnedSlice(a);
}

/// Returns the installed model slot name that requires `weight_name` with `optional: false`,
/// or `null` if no installed model requires it.
pub fn findRequiredWeightOwnerInModels(
    a: Allocator,
    lf: *const manifest.Lockfile,
    section_key: []const u8,
    weight_name: []const u8,
) !?[]u8 {
    var opened_st = try store.Store.openOptional(a, ".", .live);
    defer opened_st.deinit(a);
    const st = switch (opened_st) {
        .ok => |*s| s,
        .missing => return null,
        .wrong_type => return error.PathEscape,
        .unreadable => return error.IoFailed,
    };
    const model_names = try collectInstalledModelSlotNames(a, st);
    defer {
        for (model_names) |n| a.free(n);
        a.free(model_names);
    }
    for (model_names) |slot_name| {
        var opened_pkg = try st.openPackage(.model, slot_name);
        defer opened_pkg.deinit(a);
        const pkg_dir = switch (opened_pkg) {
            .ok => |*d| d,
            .missing => continue,
            .wrong_type => return error.PathEscape,
            .unreadable => return error.IoFailed,
        };
        var model_m_opt = try dep_manifest.packageManifest(a, pkg_dir, dep_manifest.findPackageRef(lf, section_key, null, slot_name));
        defer if (model_m_opt) |*mm| mm.deinit();
        if (model_m_opt) |*mm| {
            if (mm.findDepConst(weight_name)) |wd| {
                if (wd.kind == .weight and !wd.optional) {
                    return try a.dupe(u8, slot_name);
                }
            }
        }
    }
    return null;
}

/// Where an install puts the file `shim:` of an adapter, in the folder of the package.
const SHIM_DIR = ".quickpack-shim";

/// Reads the adapter file `path` of the project in the folder `project_fd`.
fn loadProjectAdapter(a: Allocator, project_fd: fsopen.Fd, path: []const u8) FetchError!adapter.AdapterOverlay {
    return adapter.AdapterOverlay.loadOverlayFileInDir(a, project_fd, path) catch |err| switch (err) {
        error.OutOfMemory => FetchError.OutOfMemory,
        error.GitMetadataPath => FetchError.GitMetadataPath,
        error.PathEscape => FetchError.PathEscape,
        error.ReservedOutputKey => FetchError.ReservedOutputKey,
        else => FetchError.InvalidAdapter,
    };
}

/// The path of the shim that the project gives its own dependency `dep`, or null.
fn projectShim(a: Allocator, project_fd: fsopen.Fd, dep: *const manifest.DepSpec) FetchError!?[]u8 {
    var loaded: ?adapter.AdapterOverlay = null;
    defer if (loaded) |*ov| ov.deinit(a);
    const overlay: *const adapter.AdapterOverlay = switch (dep.effectiveAdapter()) {
        .none => return null,
        .overlay => |ov| ov,
        .recipe_path => |path| blk: {
            loaded = try loadProjectAdapter(a, project_fd, path);
            break :blk &loaded.?;
        },
    };
    return if (overlay.shim) |shim| try a.dupe(u8, shim) else null;
}

/// Refuses the package in `package_fd` if it was made with another shim than the project in the
/// folder `project_fd` has. The lock has one digest for all files of a package, so this compares
/// with the copy in the package. `dep` is a dependency of the project itself; the shim of a
/// package is part of its files.
pub fn refuseChangedShim(a: Allocator, project_fd: fsopen.Fd, prefix: []const u8, dep: *const manifest.DepSpec, package_fd: fsopen.Fd) FetchError!void {
    const shim = try projectShim(a, project_fd, dep) orelse return;
    defer a.free(shim);
    const copy = try std.fmt.allocPrint(a, SHIM_DIR ++ "/{s}", .{std.fs.path.basename(shim)});
    defer a.free(copy);
    const found = patchsrc.readOptional(a, package_fd, copy, patchsrc.MAX_SHIM_BYTES) catch |err| return switch (err) {
        patchsrc.Error.OutOfMemory => FetchError.OutOfMemory,
        patchsrc.Error.InvalidPatchPath => FetchError.InvalidAdapter,
        patchsrc.Error.PathEscape, patchsrc.Error.NotRegular => FetchError.PathEscape,
        else => FetchError.IoFailed,
    };
    var used = found orelse return;
    defer used.deinit(a);
    if (try patchsrc.verifyLockedPatch(a, project_fd, shim, &used.sha256) == .ok) return;
    std.debug.print(
        "{s}the adapter shim '{s}' of '{s}' changed after {s} was written; run {f} to use the new file\n",
        .{ prefix, shim, dep.name, manifest.LOCK_FILE, process_scope.here(&.{.{ .id = .install }}) },
    );
    return FetchError.HashMismatch;
}

/// Resolves `--weight <weight_name>` from root `quickpack.yaml` first, else from installed
/// model packages under `.quickpack/models/`. Fails closed on non-weight kinds, conflicting
/// model declarations, unknown weight names, or unlocked parent models.
pub fn resolveDeclaredWeightForInstall(
    a: Allocator,
    _: std.Io,
    m: *const manifest.Manifest,
    lf: *const manifest.Lockfile,
    triple: manifest.TargetTriple,
    weight_name: []const u8,
) !ResolvedDeclaredWeight {
    if (m.findDepConst(weight_name)) |dep| {
        if (dep.kind != .weight) {
            std.debug.print("qpk install --weight: '{s}' is declared as '{s}', not a weight\n", .{
                weight_name,
                dep.kind.sectionPrefix(),
            });
            return error.InvalidKind;
        }
        var cloned = try dep.clone(a);
        errdefer cloned.deinit(a);
        const root_from = try manifest.formatRootFromAlloc(a, m.name);
        return .{
            .dep = cloned,
            .requester_from = root_from,
            .requester_slot_key = @splat(0),
            .is_transitive = false,
        };
    }

    var available: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (available.items) |n| a.free(n);
        available.deinit(a);
    }
    for (m.deps.items) |*d| {
        if (d.kind == .weight) {
            try manifest.appendUniqueOwnedStr(a, &available, d.name);
        }
    }

    var matched_dep: ?manifest.DepSpec = null;
    errdefer if (matched_dep) |*d| d.deinit(a);
    var matched_model: ?[]u8 = null;
    errdefer if (matched_model) |s| a.free(s);

    var opened_st = try store.Store.openOptional(a, ".", .live);
    defer opened_st.deinit(a);
    const st_opt: ?*const store.Store = switch (opened_st) {
        .ok => |*s| s,
        .missing => null,
        .wrong_type => return error.PathEscape,
        .unreadable => return error.IoFailed,
    };

    if (st_opt) |st| {
        const model_names = try collectInstalledModelSlotNames(a, st);
        defer {
            for (model_names) |n| a.free(n);
            a.free(model_names);
        }
        for (model_names) |slot_name| {
            var opened_pkg = try st.openPackage(.model, slot_name);
            defer opened_pkg.deinit(a);
            const pkg_dir = switch (opened_pkg) {
                .ok => |*d| d,
                .missing => continue,
                .wrong_type => return error.PathEscape,
                .unreadable => return error.IoFailed,
            };
            const section_key: ?[]const u8 = if (lf.sectionFor(triple)) |sec| sec.key else null;
            var model_m_opt = try dep_manifest.packageManifest(a, pkg_dir, dep_manifest.findPackageRef(lf, section_key, null, slot_name));
            defer if (model_m_opt) |*mm| mm.deinit();
            if (model_m_opt) |*mm| {
                if (lf.sectionFor(triple)) |sec| {
                    if (sec.findEntry(slot_name)) |e| try dep_manifest.bindToPackage(a, mm, .ofEntry(e), pkg_dir.fd);
                }
                for (mm.deps.items) |*cd| {
                    if (cd.kind == .weight) {
                        try manifest.appendUniqueOwnedStr(a, &available, cd.name);
                    }
                }
                if (mm.findDepConst(weight_name)) |cd| {
                    if (cd.kind != .weight) continue;
                    if (matched_dep) |*kept| {
                        // A declaration for another endpoint counts only if no other one fits.
                        if (!cd.matchesEndpoint(triple.backend)) continue;
                        if (kept.matchesEndpoint(triple.backend)) {
                            const kept_id = try manifest.baseIdentitySha256(a, kept);
                            defer a.free(kept_id);
                            const id = try manifest.baseIdentitySha256(a, cd);
                            defer a.free(id);
                            const kept_want = try manifest.formatEdgeWantAlloc(a, kept);
                            defer a.free(kept_want);
                            const want = try manifest.formatEdgeWantAlloc(a, cd);
                            defer a.free(want);
                            if (std.mem.eql(u8, kept_id, id) and std.mem.eql(u8, kept_want, want)) continue;
                            std.debug.print(
                                "qpk install --weight: weight '{s}' is declared with conflicting specs by installed models '{s}' and '{s}'\n",
                                .{ weight_name, matched_model.?, slot_name },
                            );
                            return error.DuplicateDependency;
                        }
                    }
                    var found = try cd.clone(a);
                    errdefer found.deinit(a);
                    const model = try a.dupe(u8, slot_name);
                    if (matched_dep) |*kept| kept.deinit(a);
                    if (matched_model) |old| a.free(old);
                    matched_dep = found;
                    matched_model = model;
                }
            }
        }
    }

    if (matched_dep == null) {
        manifest.sortOwnedStrings(available.items);
        if (available.items.len == 0) {
            std.debug.print("qpk install --weight: unknown weight '{s}' (no weights declared in {s} or .quickpack/models/)\n", .{
                weight_name,
                manifest.MANIFEST_FILE,
            });
        } else {
            std.debug.print("qpk install --weight: unknown weight '{s}' (available: ", .{weight_name});
            for (available.items, 0..) |name, idx| {
                if (idx > 0) std.debug.print(", ", .{});
                std.debug.print("{s}", .{name});
            }
            std.debug.print(")\n", .{});
        }
        return error.UnknownDependency;
    }

    const sec = lf.sectionFor(triple) orelse {
        std.debug.print("qpk install --weight: installed model '{s}' is not locked in {s}; run {f} first\n", .{
            matched_model.?,
            manifest.LOCK_FILE,
            process_scope.here(&.{.{ .id = .install }}),
        });
        return error.IncompleteLockfile;
    };
    const model_entry = sec.findEntry(matched_model.?) orelse {
        std.debug.print("qpk install --weight: installed model '{s}' is not locked in {s}; run {f} first\n", .{
            matched_model.?,
            manifest.LOCK_FILE,
            process_scope.here(&.{.{ .id = .install }}),
        });
        return error.IncompleteLockfile;
    };
    const model_sk = model_entry.slotKey() orelse return error.LegacyLockfile;

    const dep_out = matched_dep.?;
    matched_dep = null;
    const req_out = matched_model.?;
    matched_model = null;
    return .{
        .dep = dep_out,
        .requester_from = req_out,
        .requester_slot_key = model_sk,
        .is_transitive = true,
    };
}

fn resetStageClean(a: Allocator, io: std.Io, stage: [:0]const u8, live_runtime: []const u8) !void {
    const cwd = std.Io.Dir.cwd();
    try deleteRelTreeFsopen(a, stage);
    try cwd.createDirPath(io, stage);
    if (statKindNoFollow(a, live_runtime) == .symlink)
        try tools.runVoid(a, io, .copy_fs, .{
            .copy_mode = .no_deref,
            .copy_src = live_runtime,
            .copy_dst = stage,
        });
}

/// Reads the whole graph into the folder `dir`, without weights, builds and questions, and refuses it
/// when `GraphResolver.refuseTakenRegistryName` does. A partial install does not read the packages that
/// it keeps, and an install builds the first packages before it has read the last ones.
fn lookForTakenNames(
    allocator: Allocator,
    io: std.Io,
    m: *const manifest.Manifest,
    lockfile: *const manifest.Lockfile,
    endpoint: []const u8,
    dir: []const u8,
    options: InstallOptions,
) !void {
    var looked = try lockfile.clone(allocator);
    defer looked.deinit();
    var opts = options;
    opts.look_only = true;
    opts.store_root = dir;
    opts.run_builds = false;
    opts.reuse_builds = false;
    opts.prompt_approval = false;
    opts.stage_receipt = null;
    opts.any_ran_build = null;
    if (opts.prebuilt_host) |*host| host.allow_tty_trust_prompt = false;
    _ = try runGraphResolution(allocator, io, m, &looked, &.{}, &.{}, endpoint, opts);
    try deleteRelTreeFsopen(allocator, dir);
}

pub fn installTransactionalWithGen(
    allocator: Allocator,
    io: std.Io,
    gen: *activation.Generation,
    m: *const manifest.Manifest,
    lf: *manifest.Lockfile,
    filter: []const []const u8,
    endpoint: []const u8,
    options: InstallOptions,
) !usize {
    var opts = options;
    opts.gen = gen;
    return installTransactional(allocator, io, m, lf, filter, endpoint, opts);
}

/// Whether the entries of `sec` are as qpk wrote them, so that a new `resolution` or notices may cover them. `gen`
/// has quickpack.yaml as it was before this command.
pub fn keptEntriesProven(
    a: Allocator,
    io: std.Io,
    gen: *const activation.Generation,
    lf: *const manifest.Lockfile,
    sec_opt: ?*const manifest.LockSection,
    tool_env: tools.EnvLookup,
) !bool {
    // Older locks have no `resolution` that still counts.
    if (lf.isLegacy()) return lf.entries.items.len == 0;
    const sec = sec_opt orelse return true;
    if (sec.entries.items.len == 0) return true;
    if (lf.v4_lock) return false;
    const text = try gen.manifest() orelse return false;
    var m = manifest.Manifest.parseFromYaml(a, text) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return false,
    };
    defer m.deinit();
    return try @import("resolution.zig").proveSection(a, io, sec, &m, ".", tool_env) != .none;
}

/// What the walk found while it compared files with a lock that nothing confirms. `allocator` is an arena.
pub const ComparedFiles = struct {
    allocator: Allocator,
    /// Digests of fetched files that fit the lock except for the umask of the person who wrote it.
    other_umask: std.ArrayListUnmanaged([64]u8) = .empty,
    /// A release was not there to compare the archive in the lock with.
    archive_unread: bool = false,

    fn onlyUmaskDiffers(self: *const ComparedFiles, digest: []const u8) bool {
        for (self.other_umask.items) |*hex| if (std.mem.endsWith(u8, digest, hex)) return true;
        return false;
    }
};

/// The digest of the files at the commit of `e`, before patches. Null if the entry does not hold it.
fn lockedSourceDigest(e: *const manifest.LockEntry) ?[]const u8 {
    if (e.source_sha256) |digest| return digest;
    return if (e.patches.items.len == 0 and e.adapter == null) e.prepared_sha256 else null;
}

/// Names a field of the lock that somebody edited. The request is the same, so quickpack.yaml did not change it.
fn noteReplacedField(old: *const manifest.LockEntry, e: *const manifest.LockEntry) void {
    if (!optStrEql(old.base_identity_sha256, e.base_identity_sha256)) return;
    const field = if (!std.mem.eql(u8, old.resolved, e.resolved))
        "resolved"
    else if (!optStrEql(old.subdir, e.subdir))
        "subdir"
    else if (!optStrEql(old.adapter, e.adapter))
        "adapter"
    else if (optStrEql(lockedSourceDigest(old), lockedSourceDigest(e)) and !optStrEql(old.prepared_sha256, e.prepared_sha256))
        "prepared_sha256"
    else
        return;
    std.debug.print("qpk: {s}: `{s}` of '{s}' was not what qpk derives, so qpk writes the right value\n", .{ manifest.LOCK_FILE, field, e.name });
}

const CommitFault = enum {
    other_tag,
    other_files,
    no_digest,
    tags_unread,

    fn text(self: CommitFault) []const u8 {
        return switch (self) {
            .other_tag => "does not fit its tag",
            .other_files => "does not fit the digest of its files",
            .no_digest => "has no digest of its files, so nothing confirms it",
            .tags_unread => "has no digest of its files, and qpk could not read its tags, so nothing confirms it",
        };
    }
};

fn refuseLockedCommit(name: []const u8, commit: []const u8, fault: CommitFault) error{LockedCommitMismatch} {
    std.debug.print("qpk: {s}: the commit {s} of '{s}' {s}; restore {s}, for example from Git, or take a new version with {f}\n", .{
        manifest.LOCK_FILE, commit, name, fault.text(), manifest.LOCK_FILE, process_scope.here(&.{.{ .id = .update, .args = &.{name} }}),
    });
    return error.LockedCommitMismatch;
}

const Confirmed = enum { yes, no, not_compared };

/// Whether something else than the digest of the files says that `commit` is right: the full commit in a
/// request, or a tag. A tag that names another commit is refused. A tag that is gone confirms nothing, so the
/// digest of the files decides then, as for a branch. `git` belongs to `gpa`.
fn confirmCommit(
    gpa: Allocator,
    io: std.Io,
    name: []const u8,
    location: []const u8,
    commit: []const u8,
    edges: []const manifest.LockEdge,
    git: *GitListingCache,
    tool_env: tools.EnvLookup,
    report: bool,
) FetchError!Confirmed {
    var confirmed = false;
    var compared = true;
    const url = if (std.mem.startsWith(u8, location, "git+")) location["git+".len..] else location;
    for (edges) |*edge| {
        if (edge.revRef()) |rev| confirmed = confirmed or std.ascii.eqlIgnoreCase(rev, commit);
        const tag = edge.tag orelse continue;
        const listing = git.getOrFetch(gpa, io, url, tool_env) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            if (report) std.debug.print("qpk: could not compare the commit of '{s}' with its tag {s} ({s})\n", .{ name, tag, @errorName(err) });
            compared = false;
            continue;
        };
        const line = try std.fmt.allocPrint(gpa, "\trefs/tags/{s}\n", .{tag});
        defer gpa.free(line);
        if (std.mem.indexOf(u8, listing, line) == null) {
            if (report) std.debug.print("qpk: '{s}' has no tag {s} any more, so qpk compares only its files\n", .{ name, tag });
            continue;
        }
        var named = try resolveGitRefFromListing(gpa, listing, line[1 .. line.len - 1], name, url);
        defer named.deinit(gpa);
        if (!std.ascii.eqlIgnoreCase(named.expected.slice(), commit)) return refuseLockedCommit(name, commit, .other_tag);
        confirmed = true;
    }
    if (!compared) return .not_compared;
    return if (confirmed) .yes else .no;
}

/// Compares the entries `now`, which a full walk derived, with the entries `was` of a lock that nothing
/// confirms. The walk has already refused what it could see before a fetch or a build (`visitDep`), by the
/// edges in the lock; here the derived edges decide. False: something could not be compared.
fn compareWithLock(
    gpa: Allocator,
    io: std.Io,
    was: []const manifest.LockEntry,
    now: []const manifest.LockEntry,
    compared: *const ComparedFiles,
    git: *GitListingCache,
    tool_env: tools.EnvLookup,
) FetchError!bool {
    var all = !compared.archive_unread;
    for (now) |*e| {
        // The user can edit the files of a local folder at any time.
        if (e.source == .path) continue;
        const old = for (was) |*o| {
            if (std.mem.eql(u8, o.name, e.name)) break o;
        } else continue;
        // The checksum of a URL is in the request, so the same request has the same files.
        const same_url = e.source == .url and optStrEql(old.base_identity_sha256, e.base_identity_sha256);
        if (e.source == .url and !same_url) continue;
        const commit = e.commit orelse if (same_url) "" else continue;
        // The walk took another commit, so nothing of the old entry is in use.
        if (!same_url and !std.ascii.eqlIgnoreCase(old.commit orelse continue, commit)) continue;
        noteReplacedField(old, e);

        const confirmed: Confirmed = if (same_url) .yes else try confirmCommit(gpa, io, e.name, e.resolved, commit, e.edges.items, git, tool_env, true);
        if (confirmed == .not_compared) all = false;

        const locked = lockedSourceDigest(old);
        const derived = lockedSourceDigest(e);
        if (locked != null and derived != null and std.mem.eql(u8, locked.?, derived.?)) continue;
        if (derived != null and compared.onlyUmaskDiffers(derived.?)) {
            std.debug.print("qpk: '{s}' has the files that {s} names, but the lock was written under another umask; qpk writes the new digest\n", .{ e.name, manifest.LOCK_FILE });
        } else if (confirmed == .yes) {
            std.debug.print("qpk: '{s}' has another digest than in {s}; its source is right, so qpk writes the new one\n", .{ e.name, manifest.LOCK_FILE });
        } else return refuseLockedCommit(e.name, commit, if (locked == null) .no_digest else .other_files);
    }
    return all;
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
    var owned_gen: ?activation.Generation = if (options.gen == null) try openGenerationWrite(allocator, io, options.home_env, options.explicit_global_dir) else null;
    defer if (owned_gen) |*og| og.deinit();
    const gen: *activation.Generation = options.gen orelse &owned_gen.?;

    var scratch = std.heap.ArenaAllocator.init(allocator);
    defer scratch.deinit();
    const a = scratch.allocator();
    var hdir = fsopen.makeDirBeneath(a, fsopen.CWD, history, .{ .source = .project, .max_bytes = 0 }) catch |err| switch (err) {
        fsopen.Error.IsSymlink, fsopen.Error.PathEscape, fsopen.Error.NotDir => return error.PathEscape,
        else => return err,
    };
    hdir.close();
    var ldir = fsopen.makeDirBeneath(a, fsopen.CWD, manifest.STORE_DIR, .{ .source = .project, .max_bytes = 0 }) catch |err| switch (err) {
        fsopen.Error.IsSymlink, fsopen.Error.PathEscape, fsopen.Error.NotDir => return error.PathEscape,
        else => return err,
    };
    ldir.close();
    var old_read = try lock_reader.readFromGenerationWithBytes(a, gen, .{
        .command = "qpk install",
        .invocation = process_scope.invocation(),
        .missing = .empty,
        .legacy_v1 = options.legacy_v1,
        .earlier_v4 = options.earlier_v4,
        .v4 = options.v4_policy,
    });
    defer old_read.deinit();
    const old = old_read.bytes;
    const was_v4_rewrite = lf.v4_lock or old_read.lock.v4_lock;
    try checkpoint("enospc:stage");
    // Unfinished until `finishTemp` gives it the name of a slot, just before the publish.
    var slot = try gen.makeTemp(a);
    const stage = try childPath(a, slot, "store");
    var retain = false;
    defer {
        if (!retain) gen.discardTemp(a, slot);
    }
    try checkpoint("crash:slot-made");

    const triple = options.target_triple;
    const section_key = try manifest.formatSectionKeyAlloc(
        allocator,
        triple.backend,
        triple.os,
        triple.arch,
    );
    defer allocator.free(section_key);

    const prior_sec_opt: ?*const manifest.LockSection = if (!lf.isLegacy())
        lf.sectionFor(triple)
    else
        null;

    // A command that names packages keeps the other entries as they are, also when it has to walk them.
    const keeps_entries = filter.len != 0 or options.remove_root != null or options.install_weight != null or options.remove_weight != null;
    const proven = options.expected_fingerprint != null or
        try keptEntriesProven(a, io, gen, lf, prior_sec_opt, options.tool_env);
    // An approval of a new package builds with the kept entries, and no later compare sees them.
    if (options.request != null and keeps_entries and !proven) {
        std.debug.print("qpk approve: {s} has entries that qpk cannot confirm; run {f} first, which compares them\n", .{
            manifest.LOCK_FILE, process_scope.here(&.{.{ .id = .install }}),
        });
        return error.UnconfirmedLockEntries;
    }
    var may_seal = !keeps_entries or proven;
    // Every other command walks all entries, so it can compare those that nothing confirms. An update looks up
    // every commit again, and a lock of version 1 or 2 gives no commits (`findMatchingRecord`).
    const compare_lock = !keeps_entries and !proven and !options.allow_update and (lf.legacy_version orelse 3) == 3;

    var working_lock = manifest.Lockfile.init(allocator);
    defer working_lock.deinit();
    if (lf.isLegacy()) {
        working_lock.legacy_version = lf.legacy_version;
        working_lock.resolution = lf.resolution;
        try working_lock.entries.ensureTotalCapacity(allocator, lf.entries.items.len);
        for (lf.entries.items) |*e| {
            working_lock.entries.appendAssumeCapacity(try e.clone(allocator));
        }
    } else if (prior_sec_opt) |ps| {
        working_lock.resolution = ps.resolution;
        try working_lock.entries.ensureTotalCapacity(allocator, ps.entries.items.len);
        for (ps.entries.items) |*e| {
            working_lock.entries.appendAssumeCapacity(try e.clone(allocator));
        }
    }

    // Migrating a legacy v1/v2/v3 lock, rewriting an earlier per-device v4 lock, or
    // rewriting a v4 lockfile to v5 always runs as a clean full walk from scratch (#953 R1, #1272).
    // When the live store holds packages outside the target section (or misses/differs
    // from the target section's entries), a filtered write (`add`/`update`/`remove`)
    // also starts from a clean stage and does a full walk keeping the target section's
    // pins (#953 R3).
    const is_weight_install = options.install_weight != null;
    const is_weight_remove = options.remove_weight != null;
    const full_rewrite = lf.isLegacy() or was_v4_rewrite or lf.earlier_v4_dropped_sections > 0;
    const cross_section_store = (filter.len != 0 or options.remove_root != null or is_weight_install or is_weight_remove) and
        !try liveStoreMatchesTargetSection(a, working_lock.entries.items, triple.os);
    const user_scope = try @import("bin_links.zig").detectUserScopeGlobalDir(a, options.home_env, options.explicit_global_dir) != null;
    // A package that stays because another one needs it loses the build of its commands, so the files are made anew.
    const drops_commands = user_scope and for (working_lock.entries.items) |*e| {
        if (!std.mem.eql(u8, e.name, options.remove_root orelse break false)) continue;
        break e.built and e.edges.items.len > 1;
    } else false;
    const use_clean_remove = (options.remove_root != null or is_weight_remove) and (cross_section_store or drops_commands);
    const effective_filter: []const []const u8 = if ((full_rewrite or cross_section_store) and options.remove_root == null and !is_weight_remove) &.{} else filter;
    const is_partial = (effective_filter.len != 0 or (is_weight_install and !full_rewrite and !cross_section_store)) and options.remove_root == null and !is_weight_remove;

    // Start from pristine sources on every full install, including local
    // dependencies whose patches have already been applied in the live tree.
    const live_runtime = try store.storeSubPath(a, manifest.STORE_DIR, store.RUNTIME_LINK);
    defer a.free(live_runtime);
    var stage_receipt = receipt_mod.Receipt.init(allocator);
    defer stage_receipt.deinit();
    if (is_partial or ((options.remove_root != null or is_weight_remove) and !use_clean_remove)) {
        try cloneStoreToStage(a, io, stage, options.remove_weight);
        // Preserve existing per-generation receipt entries for unvisited built packages.
        var opened_live_rec = try store.Store.openOptional(a, ".", .live);
        defer opened_live_rec.deinit(a);
        if (opened_live_rec == .ok) {
            const prior_rec = try receipt_mod.Receipt.readOptionalFromStoreFd(allocator, opened_live_rec.ok.fd);
            stage_receipt.deinit();
            stage_receipt = prior_rec;
        }
    } else {
        try resetStageClean(a, io, stage, live_runtime);
    }

    var shared_git: GitListingCache = .{};
    defer shared_git.deinit(allocator);
    var shared_hf: HfRevisionCache = .{};
    defer shared_hf.deinit(allocator);
    var shared_releases: release_fetch.ReleaseListingCache = .{};
    defer shared_releases.deinit(allocator);
    var shared_publishers: ?release_fetch.KnownPublishers = if (options.publishers == null) try .init(allocator, effectivePrebuiltHost(options, .lib)) else null;
    defer if (shared_publishers) |*p| p.deinit(allocator);

    // Open per-user shared store under a single `LOCK_SH` for the entire transaction (#1272).
    // On online installs where `$QUICKPACK_HOME` cannot be created due to EROFS/ENOSPC, warn
    // and continue without the shared cache (always fail closed on `AccessDenied` or `--offline`).
    var gs_opt: ?global_store.GlobalStore = if (options.use_shared_store and options.request == null) blk_gs: {
        if (options.offline) {
            break :blk_gs global_store.GlobalStore.open(allocator, options.home_env, .shared) catch |err| return mapGlobalStoreErr(err);
        }
        const open_out = global_store.GlobalStore.openOptionalOnStorageBlock(allocator, options.home_env, .shared) catch |err| return mapGlobalStoreErr(err);
        break :blk_gs switch (open_out) {
            .opened => |gs| gs,
            .blocked => |sb| blk_blk: {
                std.debug.print(
                    "qpk: note: shared store unavailable ({s}); continuing without shared cache\n",
                    .{if (sb == .read_only) "read-only filesystem" else "no space left on device"},
                );
                break :blk_blk null;
            },
        };
    } else null;
    defer if (gs_opt) |*gs| gs.close();

    var clone_mode_reported: ?fsopen.CloneMode = null;
    var rebuilt_refreshes: std.ArrayListUnmanaged(RebuiltRefresh) = .empty;
    defer {
        for (rebuilt_refreshes.items) |*rr| rr.deinit(allocator);
        rebuilt_refreshes.deinit(allocator);
    }

    // Single-owner section `build_mode` policy (#1355 + #1624 D5):
    // - An existing `build_mode: build` section is NEVER downgraded to `no-build` by
    //   filtered runs, `--no-build`, unfiltered `update`, or `lock`.
    // - Filtered runs and `qpk remove` preserve `prior_sec.buildMode()`.
    // - If a filtered install runs a build in an existing `no-build` section, it escalates to a
    //   full install for that section in `build` mode with a one-line notice.
    // - A v4 lock has no `build_mode`, but its `sha256` is the digest after the build.
    const prior_mode_opt: ?manifest.BuildMode = blk_mode: {
        const ps = prior_sec_opt orelse break :blk_mode null;
        if (!full_rewrite) break :blk_mode ps.buildMode();
        if (lf.v4_lock) for (ps.entries.items) |*e| {
            const prepared = e.prepared_sha256 orelse continue;
            if (!std.mem.eql(u8, prepared, e.sha256)) break :blk_mode .build;
        };
        break :blk_mode null;
    };
    var preserve_mode = (is_partial or options.preserve_section_build_mode or options.lock_only or prior_mode_opt == .build) and prior_mode_opt != null;
    var section_mode: manifest.BuildMode = if (preserve_mode)
        prior_mode_opt.?
    else if (options.explicit_allow_builds)
        .build
    else
        .no_build;

    var any_ran_build_flag = false;
    var opts = options;
    opts.store_root = stage;
    opts.user_scope = user_scope;
    var compared: ComparedFiles = .{ .allocator = a };
    if (compare_lock) opts.compare_lock = &compared;
    opts.hf_partial_dir = HF_PARTIAL_ROOT;
    // The name makes a later run remove what a child of a build leaves here (`sweepTrash`).
    opts.build_dir = try std.fmt.allocPrint(a, "{s}/.trash-build-{s}", .{ HISTORY_DIR, try activation.finishedName(a, slot) });
    opts.lock_fd = gen.lockFd();
    opts.enforce_approval = true;
    opts.target_triple = triple;
    opts.section_key = options.section_key orelse options.expected_section_key orelse section_key;
    opts.any_ran_build = &any_ran_build_flag;
    opts.explicit_allow_builds = section_mode.allowsBuilds();
    opts.section_build_mode = section_mode;
    if (is_weight_install and !is_partial) {
        opts.install_weight_full_walk = true;
        if (section_mode == .build) {
            opts.run_builds = true;
            opts.prompt_approval = false;
        }
    }
    // A removal in a project runs no build of the packages that stay; like `add` and `update` it
    // reuses them. In user scope it does build, because the linked commands need the files.
    if (use_clean_remove and section_mode == .build and user_scope) {
        opts.run_builds = true;
        opts.prompt_approval = false;
    }
    opts.reuse_builds = !options.lock_only and options.request == null and !options.report_skipped_builds;
    opts.global_store = if (gs_opt) |*gs| gs else null;
    opts.stage_receipt = &stage_receipt;
    var machine: @import("resolution.zig").MachineSource = .{
        .a = allocator,
        .io = io,
        .tool_env = options.tool_env,
        .home_env = options.home_env,
        .installed = blk_rec: {
            // `qpk lock` builds nothing and looks up no build, so a damaged receipt does not stop it.
            if (options.lock_only) break :blk_rec receipt_mod.Receipt.init(allocator);
            var opened_live = try store.Store.openOptional(a, ".", .live);
            defer opened_live.deinit(a);
            if (opened_live != .ok) break :blk_rec receipt_mod.Receipt.init(allocator);
            break :blk_rec try receipt_mod.Receipt.readOptionalFromStoreFd(allocator, opened_live.ok.fd);
        },
    };
    defer machine.deinit();
    if (!options.lock_only) opts.machine = &machine;
    opts.clone_mode_reported = &clone_mode_reported;
    opts.rebuilt_refreshes = &rebuilt_refreshes;
    if (shared_publishers) |*p| opts.publishers = p;
    if (opts.git_listings == null) opts.git_listings = &shared_git;
    if (opts.hf_revisions == null) opts.hf_revisions = &shared_hf;
    if (opts.release_listings == null) opts.release_listings = &shared_releases;

    var did_full_walk = !is_partial;

    const count = if (options.remove_root != null and !use_clean_remove)
        try pruneStore(a, &working_lock, m.name, &.{options.remove_root.?}, stage)
    else if (is_weight_remove and !use_clean_remove)
        try pruneWeight(a, &working_lock, m.name, options.remove_weight.?, stage)
    else blk_run: {
        if (is_weight_remove) {
            try detachWeight(a, &working_lock, m.name, options.remove_weight.?);
            working_lock.pruneUnvisited();
        }
        const upd_filter: []const []const u8 = if (opts.allow_update and options.remove_root == null and !is_weight_remove) filter else &.{};
        if (options.registry_names.len > 0) {
            try lookForTakenNames(allocator, io, m, &working_lock, endpoint, try childPath(a, slot, "look"), opts);
        }
        const res = try runGraphResolution(allocator, io, m, &working_lock, effective_filter, upd_filter, endpoint, opts);
        const build_escalation = !did_full_walk and section_mode == .no_build and any_ran_build_flag;
        if (!res.escalate and !build_escalation) break :blk_run res.installed_count;
        // Partial run escalated to a full run (either transitive conflict or a filtered build
        // inside a `no-build` section): reset stage to clean and walk all roots in the section's
        // target mode, preserving `upd_filter` and reusing `shared_git` / `shared_hf`.
        if (build_escalation) {
            std.debug.print(
                "qpk: switching section '{s}' from no-build to build mode (running full install for section)\n",
                .{section_key},
            );
            section_mode = .build;
            opts.explicit_allow_builds = true;
            opts.section_build_mode = .build;
        } else if (section_mode == .no_build and any_ran_build_flag) {
            section_mode = .build;
            opts.explicit_allow_builds = true;
            opts.section_build_mode = .build;
        }
        did_full_walk = true;
        // The run covers the whole section now, so its first build changes the mode, as in a full install.
        if (!options.preserve_section_build_mode and section_mode == .no_build) preserve_mode = false;
        if (is_weight_install) {
            opts.install_weight_full_walk = true;
            if (section_mode == .build) {
                opts.run_builds = true;
                opts.prompt_approval = false;
            }
        }
        stage_receipt.deinit();
        stage_receipt = receipt_mod.Receipt.init(allocator);
        for (rebuilt_refreshes.items) |*rr| rr.deinit(allocator);
        rebuilt_refreshes.clearRetainingCapacity();
        try resetStageClean(a, io, stage, live_runtime);
        const full_res = try runGraphResolution(allocator, io, m, &working_lock, &.{}, upd_filter, endpoint, opts);
        break :blk_run full_res.installed_count;
    };
    if (did_full_walk) {
        working_lock.pruneUnvisited();
    } else if (options.remove_root == null and !is_weight_remove) {
        _ = try pruneStore(a, &working_lock, m.name, &.{}, stage);
        // The stage is a copy of the installed store. An entry that has another kind now leaves
        // its old folder there.
        if (prior_sec_opt) |ps| for (ps.entries.items) |*was| {
            const now = working_lock.findEntry(was.name) orelse continue;
            if (now.kind == was.kind) continue;
            var dir = try fsopen.openDir(a, fsopen.CWD, try store.kindPath(a, stage, was.kind), .{ .source = .project, .max_bytes = 0 });
            defer dir.close();
            _ = try fsopen.removeTreeAt(a, dir.fd, was.name);
        };
    }

    if (options.request) |request| {
        const tokens = request.recordedSlice();
        if (tokens.len == 0 and !request.ofProject()) return error.NoMatchingBuild;
        for (tokens) |tok| {
            try approval.check(allocator, io, options.home_env, tok, true);
        }
        return count;
    }

    if (compare_lock) {
        const was: []const manifest.LockEntry = if (lf.isLegacy()) lf.entries.items else if (prior_sec_opt) |sec| sec.entries.items else &.{};
        may_seal = try compareWithLock(allocator, io, was, working_lock.entries.items, &compared, opts.git_listings.?, options.tool_env);
    }

    // Promote `no_build` -> `build` BEFORE receipt pruning whenever a full default-build
    // `qpk install` executed at least one build (#1271), and stamp root edges with `"build"`.
    // A package with a build that is ready-built here counts too. Otherwise a machine that has no
    // archive for it, or an older qpk, would leave its library out of a `--frozen` install without a word.
    const has_build = any_ran_build_flag or (options.run_builds and for (working_lock.entries.items) |*entry| {
        if (entry.built) break true;
    } else false);
    const root_from = try manifest.formatRootFromAlloc(a, m.name);
    if (did_full_walk and !preserve_mode and section_mode == .no_build and has_build) {
        if (filter.len != 0 and prior_mode_opt == .no_build) {
            std.debug.print(
                "qpk: switching section '{s}' from no-build to build mode (running full install for section)\n",
                .{section_key},
            );
        }
        section_mode = .build;
        var stamp_opts = opts;
        stamp_opts.explicit_allow_builds = true;
        for (working_lock.entries.items) |*entry| {
            for (entry.edges.items) |*edge| {
                if (std.mem.eql(u8, edge.from, root_from)) {
                    if (m.findDepConst(entry.name)) |d| {
                        edge.request_sha256 = try requestDigest(a, m, d, endpoint, stamp_opts);
                    }
                }
            }
        }
    }

    // The walk marks entries before it knows if any build runs. The section mode is final here,
    // so derive the marks from it, as `verify` does (#1836).
    for (working_lock.entries.items) |*entry| {
        entry.built = manifest.deriveEntryBuilt(section_mode, entry.built, false);
    }

    // Fires with a populated staging slot after copy/extract/build work completes and
    // before receipt/verify/publish, complementing `enospc:stage` on an empty slot.
    try checkpoint("enospc:copy-extract");

    // Prune receipt entries for removed, unvisited, or no-longer-built packages and write
    // `stage/.qpk-receipt` BEFORE `verifySection` so every built package is verified
    // against the receipt and non-built packages carry no stale receipt entry.
    {
        var ri = stage_receipt.entries.items.len;
        while (ri > 0) {
            ri -= 1;
            const re = &stage_receipt.entries.items[ri];
            const still_valid = blk_p: {
                if (re.build_mode == .prebuilt) {
                    for (working_lock.entries.items) |*we| {
                        const allows_pb = we.archive_kind == .prebuilt or
                            (we.archive_kind == null and we.archive_sha256 != null);
                        if (allows_pb and we.kind == re.kind and std.mem.eql(u8, we.name, re.name)) {
                            break :blk_p true;
                        }
                    }
                    break :blk_p false;
                }
                if (!section_mode.allowsBuilds()) break :blk_p false;
                for (working_lock.entries.items) |*we| {
                    if (we.built and we.kind == re.kind and std.mem.eql(u8, we.name, re.name)) break :blk_p true;
                }
                break :blk_p false;
            };
            if (!still_valid) {
                var removed = stage_receipt.entries.orderedRemove(ri);
                removed.deinit(allocator);
            }
        }
        if (stage_receipt.entries.items.len > 0) {
            const view: manifest.LockSection = .{
                .key = section_key,
                .backend = @constCast(triple.backend),
                .os = @constCast(triple.os),
                .arch = @constCast(triple.arch),
                .build_mode = section_mode,
                .entries = working_lock.entries,
            };
            try @import("resolution.zig").recordBuildInputs(a, io, stage, &view, m, triple, user_scope, &stage_receipt);
            const rec_bytes = try stage_receipt.serialize(a);
            try activation.writeFileDurable(a, io, try childPath(a, stage, receipt_mod.RECEIPT_FILE), rec_bytes);
        } else {
            var opened_st_rec = try store.Store.openRoot(a, stage);
            defer opened_st_rec.deinit(a);
            if (opened_st_rec == .ok) {
                const stale_rec = try fsopen.statOptional(a, opened_st_rec.ok.fd, receipt_mod.RECEIPT_FILE, .{ .source = .project, .max_bytes = 0 }, .file);
                if (stale_rec != null) {
                    try unlinkatWithWritableParent(opened_st_rec.ok.fd, receipt_mod.RECEIPT_FILE, false);
                }
            }
        }
    }

    try runtimeLibrariesEntries(allocator, stage, working_lock.entries.items, triple.os, io, null);
    try dropLeftoversAtTop(allocator, stage);
    try verifySection(allocator, stage, working_lock.entries.items, triple.os, .{ .top_level = .refuse, .cmd = "qpk" }, {});
    if (options.expected_fingerprint != null and !options.report_skipped_builds) {
        const view: manifest.LockSection = .{
            .key = section_key,
            .backend = @constCast(triple.backend),
            .os = @constCast(triple.os),
            .arch = @constCast(triple.arch),
            .build_mode = section_mode,
            .entries = working_lock.entries,
        };
        try @import("resolution.zig").requireLibraries(allocator, io, stage, &view, m, triple);
    }
    if (!options.lock_only and !options.report_skipped_builds) _ = printNotBuilt("qpk", working_lock.entries.items, &stage_receipt);
    // A project gets no commands. Say it once, when the lock gets the package.
    if (!user_scope) for (working_lock.entries.items) |*e| {
        if (e.rootEdge() == null) continue;
        if (prior_sec_opt) |was| if (was.findEntry(e.name)) |before| if (before.rootEdge() != null) continue;
        if (if (m.findDepConst(e.name)) |dep| dep.source_only else true) continue;
        var pkg = (try dep_manifest.installedManifestAt(allocator, try store.packagePath(a, stage, e.kind, e.name), e)) orelse continue;
        defer pkg.deinit();
        if (pkg.bin.count() > 0) std.debug.print("qpk: note: '{s}' is here without its command; its command is installed with {f}\n", .{
            e.name, process_scope.invocation().forScope(.user).textOf(&.{.{ .id = .install, .args = &.{e.name} }}),
        });
    };

    // Remove any stale `.quickpack/THIRD_PARTY_NOTICES.md` or `.quickpack/CITATIONS.md`
    // carried over from an older store (attribution files live at the project root, never inside `.quickpack/`).
    {
        var opened_stage = try store.Store.openRoot(a, stage);
        defer opened_stage.deinit(a);
        const stage_store = switch (opened_stage) {
            .ok => |*s| s,
            .missing => return FetchError.IoFailed,
            .wrong_type => return FetchError.PathEscape,
            .unreadable => return FetchError.IoFailed,
        };
        for ([_][:0]const u8{ license.NOTICES_FILE, license.CITATIONS_FILE }) |stale_name| {
            const stale_attr = fsopen.statOptional(a, stage_store.fd, stale_name, .{ .source = .project, .max_bytes = 0 }, .file) catch {
                return error.IoFailed;
            };
            if (stale_attr != null) {
                try unlinkatWithWritableParent(stage_store.fd, stale_name, false);
            }
        }
    }

    // A filtered operation can still cover the entire active project.
    const no_extra_roots = for (working_lock.entries.items) |*entry| {
        if (!entry.hasRequester(root_from)) continue;
        const root = m.findDepConst(entry.name) orelse break false;
        if (!root.matchesEndpoint(endpoint)) break false;
    } else true;
    const complete = blk: {
        if (!no_extra_roots) break :blk false;
        var probe_opts = opts;
        probe_opts.explicit_allow_builds = section_mode.allowsBuilds();
        break :blk for (m.deps.items) |*d| {
            if (d.optional) continue;
            if (!d.matchesEndpoint(endpoint)) continue;
            const e = working_lock.findEntry(d.name) orelse break false;
            const redge = e.rootEdge() orelse break false;
            if (!std.mem.eql(u8, redge.from, root_from)) break false;
            const request = redge.request_sha256 orelse break false;
            if (!std.mem.eql(u8, &request, &try requestDigest(a, m, d, endpoint, probe_opts))) break false;
            if (e.kind != d.kind or e.source != d.source) break false;
        } else true;
    };

    {
        var new_section = try manifest.LockSection.initCopy(allocator, section_key, triple.backend, triple.os, triple.arch);
        errdefer new_section.deinit(allocator);
        if (options.provided_backends.len > 0) {
            for (options.provided_backends) |pb| {
                try manifest.appendUniqueOwnedStr(allocator, &new_section.provided_backends, pb);
            }
        } else {
            const prov = try m.providedBackendsAlloc(allocator);
            defer {
                for (prov) |pb| allocator.free(pb);
                if (prov.len > 0) allocator.free(prov);
            }
            for (prov) |pb| {
                try manifest.appendUniqueOwnedStr(allocator, &new_section.provided_backends, pb);
            }
        }
        manifest.sortOwnedStrings(new_section.provided_backends.items);
        new_section.build_mode = section_mode;
        new_section.entries = working_lock.entries;
        working_lock.entries = .empty;

        if (complete and !may_seal) std.debug.print(
            "qpk: {s} has entries that qpk {s}, so the lock is not complete; to complete it, run {f}{s}\n",
            .{
                manifest.LOCK_FILE,                                if (keeps_entries) "cannot confirm" else "could not compare",
                process_scope.here(&.{.{ .id = .install }}), if (keeps_entries) "" else " again when the network works",
            },
        );
        new_section.resolution = if (complete and may_seal)
            try new_section.fingerprintOrder(allocator, m, new_section.buildMode().allowsBuilds(), options.inputs_digest, options.sort_lists)
        else
            null;
        if (options.expected_fingerprint != null) {
            if (prior_sec_opt) |ps| {
                for (new_section.entries.items) |*ne| {
                    if (ps.findEntry(ne.name)) |oe| {
                        if (oe.built != ne.built) {
                            std.debug.print(
                                "qpk: lockfile section '{s}' is out of date for '{s}' (built={}, expected built={}); run {f} to refresh {s}\n",
                                .{ new_section.key, ne.name, oe.built, ne.built, process_scope.here(&.{.{ .id = .lock }}), manifest.LOCK_FILE },
                            );
                            return error.ResolutionDrift;
                        }
                    }
                }
            }
        }
        if (options.expected_fingerprint) |expected| {
            if (new_section.resolution == null or !std.mem.eql(u8, &expected, &new_section.resolution.?)) {
                if (prior_sec_opt) |ps| {
                    for (new_section.entries.items) |*ne| {
                        if (ne.patches.items.len == 0 or ne.projectPatches().len > 0) continue;
                        const identity = ne.base_identity_sha256 orelse continue;
                        for (ps.entries.items) |*oe| {
                            if (std.mem.eql(u8, oe.base_identity_sha256 orelse continue, identity)) break;
                        } else std.debug.print(
                            "qpk: {s} does not have the patches that a package gives '{s}' (an older qpk does not record them); run {f}\n",
                            .{ manifest.LOCK_FILE, ne.name, process_scope.here(&.{.{ .id = .lock }}) },
                        );
                    }
                    for (new_section.entries.items) |*ne| {
                        const oe = ps.findEntry(ne.name) orelse continue;
                        const kind = ne.adapter orelse continue;
                        if (oe.adapter != null or adapter.AdapterKind.fromString(kind) != .monorepo_closure) continue;
                        std.debug.print(
                            "qpk: {s} was written by an older qpk that does not know the archive layout of '{s}'; run {f} or {f}\n",
                            .{ manifest.LOCK_FILE, ne.name, process_scope.here(&.{.{ .id = .lock }}), process_scope.here(&.{.{ .id = .update, .args = &.{ne.name} }}) },
                        );
                    }
                }
                return error.FrozenResolutionMismatch;
            }
        }
        if (options.expected_section_key) |expected_key| {
            if (!std.mem.eql(u8, expected_key, new_section.key))
                return error.FrozenResolutionMismatch;
        }

        // Migrate legacy lock cleanly; for v4/v5 locks, preserve all other triples' sections (#953 R8).
        if (lf.isLegacy()) {
            lf.legacy_version = null;
            lf.resolution = null;
            for (lf.entries.items) |*e| e.deinit(lf.allocator);
            lf.entries.clearRetainingCapacity();
            for (lf.sections.items) |*s| s.deinit(lf.allocator);
            lf.sections.clearRetainingCapacity();
        }
        lf.v4_lock = false;
        try lf.upsertSection(new_section);
    }

    const cleaned = try lf.removeLogins();
    if (cleaned > 0) std.debug.print(
        "qpk: {s} had addresses with a login; they are written without it now, and {d} section(s) are not complete; to complete one, run {f} on a computer of its kind\n",
        .{ manifest.LOCK_FILE, cleaned, process_scope.here(&.{.{ .id = .install }}) },
    );
    const lock = try lf.fileTextAlloc(a);
    if (options.lock_only) {
        // `qpk lock` writes `quickpack.lock` durably under `LOCK_EX` and deletes staging
        // without touching `.quickpack/` or user command links (#1624 row 8).
        try gen.writeLockOnly(lock);
        if (was_v4_rewrite) {
            if (old_read.lock.v4_lock) {
                lock_reader.printV4MigrationNotice(&old_read.lock);
            } else {
                lf.v4_lock = true;
                lock_reader.printV4MigrationNotice(lf);
                lf.v4_lock = false;
            }
        }
        if (lf.earlier_v4_dropped_sections > 0) {
            lock_reader.printEarlierV4RewriteNotice(lf, section_key, process_scope.invocation());
        } else if (old_read.lock.earlier_v4_dropped_sections > 0) {
            lock_reader.printEarlierV4RewriteNotice(&old_read.lock, section_key, process_scope.invocation());
        }
        return count;
    }

    // Frozen CI only publishes the verified store. Preserve the existing
    // lock bytes, metadata and inode, even for a cold installation.
    const keep_lock = options.expected_fingerprint != null;
    if (keep_lock and !std.mem.eql(u8, old orelse return error.MissingLock, lock)) return error.FrozenResolutionMismatch;
    const active_entries: []const manifest.LockEntry = if (lf.sectionFor(triple)) |sec|
        sec.entries.items
    else
        &.{};
    const active_key = if (lf.sectionFor(triple)) |sec| sec.key else section_key;
    try publishStage(a, io, gen, &slot, &retain, .{ .older_version = active_key }, lock, old, keep_lock, active_entries, .{
        .home_env = options.home_env,
        .explicit_global_dir = options.explicit_global_dir,
        .no_modify_path = options.no_modify_path,
    });

    // Release `LOCK_SH` before opportunistic `LOCK_EX | LOCK_NB` store refresh / staging sweep.
    if (gs_opt) |*gs| {
        gs.close();
        gs_opt = null;
    }
    if (clone_mode_reported) |cm| {
        const mode_str = switch (cm) {
            .clonefile => "clonefile",
            .ficlone => "ficlone",
            .copy => "copy fallback",
        };
        std.debug.print("qpk: materialized from shared store ({s})\n", .{mode_str});
    }
    // Post-commit shared-store maintenance is strictly opportunistic (#1628 point 2):
    // ENOSPC/EROFS after publish MUST NOT abort or skip `manifest_edit.write` (and command
    // links were already reconciled above inside `publishGeneration`).
    try afterCommit(
        runPostPublishStoreMaintenance(allocator, a, options.home_env, options.use_shared_store, rebuilt_refreshes.items),
        "skipped optional shared-store maintenance",
        process_scope.here(&.{.{ .id = .store_gc }}),
    );

    if (was_v4_rewrite) {
        if (old_read.lock.v4_lock) {
            lock_reader.printV4MigrationNotice(&old_read.lock);
        } else {
            lf.v4_lock = true;
            lock_reader.printV4MigrationNotice(lf);
            lf.v4_lock = false;
        }
    }
    if (lf.earlier_v4_dropped_sections > 0) {
        lock_reader.printEarlierV4RewriteNotice(lf, section_key, process_scope.invocation());
    } else if (old_read.lock.earlier_v4_dropped_sections > 0) {
        lock_reader.printEarlierV4RewriteNotice(&old_read.lock, section_key, process_scope.invocation());
    }
    return count;
}

pub const LinkOptions = struct {
    home_env: home_env_mod.HomeEnv,
    explicit_global_dir: ?[]const u8,
    no_modify_path: bool,
};

/// Makes the finished files in `<slot>/store` the installed version, with `lock` inside. `old` is
/// `quickpack.lock` as it is now; `keep_lock` leaves that file as it is. `slot` comes from
/// `gen.makeTemp` and gets its final name here. The caller discards it, unless `retain` is set. The store
/// that is replaced stays in the slot as an older version, or goes if it has the same files. `a` is an arena.
fn publishStage(
    a: Allocator,
    io: std.Io,
    gen: *activation.Generation,
    slot: *[:0]u8,
    retain: *bool,
    /// `older_version` has the key of the section that `entries` is from.
    replaced: union(enum) { older_version: ?[]const u8, same_files },
    lock: []const u8,
    old: ?[]const u8,
    keep_lock: bool,
    entries: []const manifest.LockEntry,
    links: LinkOptions,
) !void {
    const unfinished = try childPath(a, slot.*, "store");
    try activation.writeFileDurable(a, io, try childPath(a, unfinished, store.LOCK_NAME), lock);
    // Recovery puts these bytes back if the new generation turns out to be broken.
    if (old) |bytes| try activation.writeFileDurable(a, io, try childPath(a, slot.*, "lock"), bytes);
    switch (replaced) {
        .older_version => try history_mod.displaced(a, io, unfinished, slot.*),
        .same_files => try history_mod.passOn(a, io, unfinished, slot.*),
    }
    try checkpoint("crash:slot-written");
    slot.* = try gen.finishTemp(a, slot.*);
    const stage = try childPath(a, slot.*, "store");
    const users: replaced_mod.Users = switch (replaced) {
        .older_version => |key| try replaced_mod.findUsers(a, io, .{ .root = stage, .section_key = key, .entries = entries }),
        .same_files => .{},
    };
    _ = try publishGeneration(
        a,
        io,
        gen,
        stage,
        if (keep_lock) .{ .keep = lock } else .{ .replace = .{
            .bytes = lock,
            .prior_payload_path = if (old != null) try childPath(a, slot.*, "lock") else null,
        } },
        pkgPublishHooks(),
        links.home_env,
        links.explicit_global_dir,
        try @import("bin_links.zig").extractRootEntriesAlloc(a, entries),
        links.no_modify_path,
        retain,
    );
    users.print();
    const removed = switch (replaced) {
        .older_version => discardUnusedSlot(a, slot.*),
        .same_files => history_mod.discard(a, slot.*),
    };
    try afterCommit(removed, "could not remove an unused history folder", process_scope.here(&.{.{ .id = .gc }}));
}

/// For an install that finds every file of `sec` in place: if the lock inside the installed store does not
/// have `sec`, publishes the same files again with the present `quickpack.lock` inside. The files are good
/// without that, so an error before the publish starts is only a note. After that, recovery may be needed.
pub fn refreshStoreLock(gpa: Allocator, io: std.Io, gen: *activation.Generation, sec: *const manifest.LockSection, links: LinkOptions) !void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var opened = try store.Store.openOptional(a, ".", .live);
    defer opened.deinit(a);
    if (opened == .missing) return;
    if (try @import("resolution.zig").isInstalled(a, fsopen.CWD, sec)) return;
    var retain = false;
    const renewed = publishSameFiles(a, io, gen, sec, links, &retain);
    if (retain) return renewed;
    try afterCommit(renewed, "the files are good, but " ++ store.STORE_LOCK_DISPLAY_PATH ++ " is old and could not be written again", process_scope.here(&.{.{ .id = .install }}));
}

fn publishSameFiles(a: Allocator, io: std.Io, gen: *activation.Generation, sec: *const manifest.LockSection, links: LinkOptions, retain: *bool) !void {
    const lock = try gen.lock() orelse return error.MissingLock;
    try checkpoint("enospc:refresh");
    var slot = try gen.makeTemp(a);
    defer if (!retain.*) gen.discardTemp(a, slot);
    const stage = try childPath(a, slot, "store");
    try cloneStoreToStage(a, io, stage, null);
    try dropLeftoversAtTop(a, stage);
    try verifySection(a, stage, sec.entries.items, sec.os, .{ .top_level = .refuse, .libraries = true, .cmd = "qpk install", .section = sec.key }, {});
    try publishStage(a, io, gen, &slot, retain, .same_files, lock, lock, true, sec.entries.items, links);
    std.debug.print("qpk: {s} was older than {s}, so it was written again\n", .{ store.STORE_LOCK_DISPLAY_PATH, manifest.LOCK_FILE });
}

test "error-path: publishStage, publishSameFiles, refreshStoreLock" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const old_cwd = try std.process.currentPathAlloc(io, gpa);
    defer gpa.free(old_cwd);
    const project = try std.fmt.allocPrintSentinel(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path}, 0);
    defer gpa.free(project);
    try std.testing.expectEqual(@as(c_int, 0), std.c.chdir(project.ptr));
    defer _ = std.c.chdir(old_cwd.ptr);

    var lf = manifest.Lockfile.init(gpa);
    defer lf.deinit();
    try lf.upsertSection(try manifest.LockSection.initCopy(gpa, "cpu/linux/x86_64", "cpu", "linux", "x86_64"));
    const lock = try lf.serialize(gpa);
    defer gpa.free(lock);

    const runs = try @import("qsgate").run(struct {
        const links: LinkOptions = .{ .home_env = .{}, .explicit_global_dir = null, .no_modify_path = true };

        fn expectLock(h: std.Io, want: []const u8) !void {
            const got = try std.Io.Dir.cwd().readFileAlloc(h, store.STORE_LOCK_DISPLAY_PATH, std.testing.allocator, .limited(4096));
            defer std.testing.allocator.free(got);
            try std.testing.expectEqualStrings(want, got);
        }

        fn body(a: Allocator, h: std.Io, sec: *const manifest.LockSection, text: []const u8) !void {
            const cwd = std.Io.Dir.cwd();
            try cwd.deleteTree(h, ".quickpack");
            try cwd.deleteTree(h, history);
            try cwd.createDirPath(h, ".quickpack");
            try cwd.writeFile(h, .{ .sub_path = store.STORE_LOCK_DISPLAY_PATH, .data = "version: 4\nsections: {}\n" });
            try cwd.writeFile(h, .{ .sub_path = manifest.LOCK_FILE, .data = text });
            var gen = try openGenerationWrite(a, h, .{}, null);
            defer gen.deinit();
            try refreshStoreLock(a, h, &gen, sec, links);
            try expectLock(h, text);

            var arena = std.heap.ArenaAllocator.init(a);
            defer arena.deinit();
            var retain = false;
            try publishSameFiles(arena.allocator(), h, &gen, sec, links, &retain);
            try std.testing.expect(retain);
            retain = false;
            var slot = try gen.makeTemp(arena.allocator());
            defer if (!retain) gen.discardTemp(arena.allocator(), slot);
            try cwd.createDirPath(h, try childPath(arena.allocator(), slot, "store"));
            try publishStage(arena.allocator(), h, &gen, &slot, &retain, .{ .older_version = null }, text, text, true, &.{}, links);
            try expectLock(h, text);
        }
    }.body, .{ io, &lf.sections.items[0], lock });
    try std.testing.expect(runs >= 2);
}

/// Boundary for a step after a committed change (#1809): the change stands, so every error of the
/// step except `OutOfMemory` becomes a note with the command that repairs it. Command links and the
/// shell PATH have their own, `bin_links.linkAfterCommit`.
pub fn afterCommit(step: anyerror!void, what: []const u8, repair: command_text.Text) error{OutOfMemory}!void {
    step catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => std.debug.print("qpk: note: {s} ({s}); to repair, run: {f}\n", .{ what, @errorName(err), repair.bare() }),
    };
}

fn discardUnusedSlot(allocator: Allocator, slot: []const u8) !void {
    try checkpoint("enospc:history-cleanup");
    try history_mod.discardIfEmpty(allocator, slot);
}

fn runPostPublishStoreMaintenance(
    allocator: Allocator,
    a: Allocator,
    home_env: home_env_mod.HomeEnv,
    use_shared_store: bool,
    rebuilt_refreshes: []const RebuiltRefresh,
) !void {
    try checkpoint("enospc:post-publish-store");
    if (rebuilt_refreshes.len > 0) {
        var opened_live = try store.Store.openOptional(a, ".", .live);
        defer opened_live.deinit(a);
        if (opened_live == .ok) {
            for (rebuilt_refreshes) |*rr| {
                var opened_pkg = try opened_live.ok.openPackage(rr.kind, rr.slot_name);
                defer opened_pkg.deinit(a);
                if (opened_pkg == .ok) {
                    try global_store.GlobalStore.tryRefreshBuiltOnRebuild(
                        allocator,
                        home_env,
                        &rr.build_key,
                        &rr.prepared_sha256,
                        opened_pkg.ok.fd,
                    );
                }
            }
        }
    }
    if (use_shared_store) {
        _ = try global_store.GlobalStore.trySweepStaging(allocator, home_env);
    }
}

pub fn rollback(
    allocator: Allocator,
    io: std.Io,
    home_env: home_env_mod.HomeEnv,
    explicit_global_dir: ?[]const u8,
) !void {
    var scratch = std.heap.ArenaAllocator.init(allocator);
    defer scratch.deinit();
    const a = scratch.allocator();
    var gen = try openGenerationWrite(a, io, home_env, explicit_global_dir);
    defer gen.deinit();
    const slot = try history_mod.next(a) orelse return error.NoPreviousInstallation;
    const stage = try childPath(a, slot, "store");
    // The slot can have changed since an install pointed to it, and a restored store still has its old pointer.
    var why: []const u8 = "";
    var target = history_mod.slotFit(a, slot, &why) catch |err| {
        if (err != error.OutOfMemory) std.debug.print("qpk rollback: cannot go back to {s}: {s}\n", .{ slot, why });
        return err;
    };
    // The lock inside the store describes its files. `quickpack.lock` can be newer than the store
    // that it replaced, for example after `qpk lock` or `git pull` (#1801).
    const restored = &target.read;
    const section = target.section;

    // Recovery puts the present lock back if the crash leaves a broken generation. The slot's own
    // `lock` file is free for that: the swap does not move it.
    const present = try gen.lock();
    var prior_lock_path: ?[]const u8 = null;
    if (present) |bytes| {
        const slot_lock = try childPath(a, slot, "lock");
        try activation.writeFileDurable(a, io, slot_lock, bytes);
        prior_lock_path = slot_lock;
    }

    const bin_links = @import("bin_links.zig");
    const root_bin_targets = try bin_links.extractRootEntriesAlloc(a, section.entries);
    const users = try replaced_mod.findUsers(a, io, .{ .root = stage, .section_key = section.key, .entries = section.entries });
    _ = try publishGeneration(
        allocator,
        io,
        &gen,
        stage,
        .{ .replace = .{ .bytes = restored.bytes, .prior_payload_path = prior_lock_path } },
        pkgPublishHooks(),
        home_env,
        explicit_global_dir,
        root_bin_targets,
        true,
        null,
    );
    users.print();
    try afterCommit(reportRollback(a, present, &restored.lock, section), "rolled back, but could not check the result", process_scope.here(&.{.{ .id = .verify }}));
    try afterCommit(unsealAfterRollback(a, &gen, &restored.lock), "rolled back, but could not compare the lock with quickpack.yaml", process_scope.here(&.{.{ .id = .install }}));
}

/// A rollback makes `quickpack.lock` equal to the lock of the installed store, so for the next command that
/// is no proof of its entries. A section keeps its `resolution` only if it fits quickpack.yaml. The lock in
/// the store stays: it belongs to the digest of that generation.
fn unsealAfterRollback(a: Allocator, gen: *const activation.Generation, lf: *manifest.Lockfile) !void {
    if (lf.isLegacy() or lf.v4_lock) return;
    try checkpoint("enospc:rollback-unseal");
    const text = try gen.currentManifestAlloc() orelse return;
    defer gen.allocator.free(text);
    var m = try manifest.Manifest.parseFromYaml(a, text);
    defer m.deinit();
    var changed = false;
    var lacks = false;
    for (lf.sections.items) |*sec| {
        if (sec.resolution == null or try @import("resolution.zig").fitsProject(a, sec, &m, fsopen.CWD)) continue;
        sec.resolution = null;
        changed = true;
        if (try lacksCommit(a, sec, &m)) lacks = true;
    }
    if (!changed) return;
    try gen.writeLockOnly(try lf.fileTextAlloc(a));
    std.debug.print("qpk rollback: {s} does not fit {s}; to complete it, run {f}\n", .{
        manifest.LOCK_FILE,
        manifest.MANIFEST_FILE,
        if (lacks) process_scope.here(&.{ .{ .id = .lock }, .{ .id = .install } }) else process_scope.here(&.{.{ .id = .install }}),
    });
}

/// Whether `m` asks for a package whose version `sec` does not have. `qpk install` then stops, because only
/// `qpk lock` selects versions. A local folder has none.
fn lacksCommit(a: Allocator, sec: *const manifest.LockSection, m: *const manifest.Manifest) !bool {
    const view: manifest.Lockfile = .{ .allocator = a, .entries = sec.entries };
    const root = try manifest.formatRootFromAlloc(a, m.name);
    defer a.free(root);
    for (m.deps.items) |*dep| {
        if (dep.optional or dep.source == .path or !dep.matchesEndpoint(sec.backend)) continue;
        const base_id = try manifest.baseIdentitySha256(a, dep);
        defer a.free(base_id);
        if (findMatchingRecord(a, &view, dep, base_id, root) == null) return true;
    }
    return false;
}

test "error-path: lacksCommit" {
    const runs = try @import("qsgate").run(struct {
        fn body(a: Allocator) !void {
            var m = try manifest.Manifest.parseFromYaml(a, "package:\n  name: app\nlibs:\n  near:\n    source: path\n    path: near\n  far:\n    source: git\n    url: https://host/far.git\n    rev: v1\n");
            defer m.deinit();
            var edges = [_]manifest.LockEdge{.{ .from = @constCast("root:app"), .want = @constCast("rev:v1") }};
            var entries = [_]manifest.LockEntry{.{
                .name = @constCast("far"),
                .kind = .lib,
                .source = .git,
                .resolved = @constCast("git+https://host/far.git"),
                .base_identity_sha256 = try manifest.baseIdentitySha256(a, m.findDepConst("far").?),
                .sha256 = @constCast(""),
                .edges = .fromOwnedSlice(&edges),
            }};
            defer a.free(entries[0].base_identity_sha256.?);
            var sec: manifest.LockSection = .{ .key = @constCast("cpu/linux/x86_64"), .backend = @constCast("cpu"), .os = @constCast("linux"), .arch = @constCast("x86_64") };
            try std.testing.expect(try lacksCommit(a, &sec, &m));
            sec.entries = .fromOwnedSlice(&entries);
            try std.testing.expect(!try lacksCommit(a, &sec, &m));
            // The lock has another version than quickpack.yaml asks for.
            edges[0].want = @constCast("rev:v0");
            try std.testing.expect(try lacksCommit(a, &sec, &m));
        }
    }.body, .{});
    try std.testing.expect(runs >= 2);
}

fn reportRollback(a: Allocator, before: ?[]const u8, after: *const manifest.Lockfile, section: InstalledSection) !void {
    try checkpoint("enospc:rollback-report");
    if (before) |bytes| try reportOtherSections(a, bytes, after, section.key);
    try printLiveNotBuilt(a, "qpk rollback", section.entries);
}

/// Names each section that `rollback` changed in `quickpack.lock` besides the one it installed.
fn reportOtherSections(a: Allocator, before: []const u8, after: *const manifest.Lockfile, installed_key: ?[]const u8) !void {
    const old = lock_reader.parseBytes(a, before, .{
        .command = "",
        .invocation = process_scope.invocation(),
        .missing = .empty,
        .legacy_v1 = .allow,
        .v4 = .allow,
    }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        // An unreadable lock had no sections that anybody could use.
        else => return,
    };
    for (old.sections.items) |*sec| {
        if (installed_key) |k| if (std.mem.eql(u8, k, sec.key)) continue;
        const now = for (after.sections.items) |*s| {
            if (std.mem.eql(u8, s.key, sec.key)) break s;
        } else null;
        if (now) |s| {
            const same = std.mem.eql(u8, try manifest.serializeEntriesCanonical(a, s.entries.items), try manifest.serializeEntriesCanonical(a, sec.entries.items));
            if (same) continue;
        }
        // A section has no option of its own for its system and processor, so the line names it (#2090).
        std.debug.print("qpk rollback: {s} also goes back for {s}; to update that section, run {f} on a computer of that kind\n", .{ manifest.LOCK_FILE, sec.key, process_scope.here(&.{.{ .id = .lock }}) });
    }
}

fn printLiveNotBuilt(a: Allocator, cmd: []const u8, entries: []const manifest.LockEntry) !void {
    var opened = try store.Store.openOptional(a, ".", .live);
    defer opened.deinit(a);
    if (opened != .ok) return;
    var rec = try receipt_mod.Receipt.readOptionalFromStoreFd(a, opened.ok.fd);
    defer rec.deinit();
    _ = printNotBuilt(cmd, entries, &rec);
}

test "#953 R2: verifyPackagePayload verifies single-section and multi-section v4 locks and refuses corrupt or zero-entry stores" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const store_root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/store", .{&tmp.sub_path});
    defer a.free(store_root);
    try tmp.dir.createDirPath(io, "store/libs/pkg_a");
    try tmp.dir.writeFile(io, .{ .sub_path = "store/libs/pkg_a/data.txt", .data = "good-bytes\n" });

    const pkg_dir = try std.fmt.allocPrint(a, "{s}/libs/pkg_a", .{store_root});
    defer a.free(pkg_dir);
    const sha_good = try sha256Path(a, pkg_dir);
    const base_id = manifest.BASE_INPUTS_PREFIX ++ "1111111111111111111111111111111111111111111111111111111111111111";

    // 1. Single-section v4 lock with valid store passes.
    var lf_single = manifest.Lockfile.init(a);
    defer lf_single.deinit();
    {
        var sec = try manifest.LockSection.initCopy(a, "cpu/macos/arm64", "cpu", "macos", "arm64");
        errdefer sec.deinit(a);
        var edges: std.ArrayListUnmanaged(manifest.LockEdge) = .empty;
        try edges.append(a, .{ .from = try a.dupe(u8, "root:app"), .want = try a.dupe(u8, "*") });
        try sec.entries.append(a, .{
            .name = try a.dupe(u8, "pkg_a"),
            .kind = .lib,
            .source = .path,
            .resolved = try a.dupe(u8, "path:./pkg_a"),
            .base_identity_sha256 = try a.dupe(u8, base_id),
            .sha256 = try manifest.formatTreeDigestV2(a, &sha_good),
            .edges = edges,
        });
        try lf_single.upsertSection(sec);
    }
    const single_bytes = try lf_single.serialize(a);
    defer a.free(single_bytes);
    try verifyPackagePayload(a, io, store_root, single_bytes);

    // 2. Single-section v4 lock with zero entries:
    //    - FAILS on a non-empty store (store has pkg_a outside section),
    //    - PASSES on an empty store (legitimate no-deps project, R2 corrected rule).
    var lf_empty = manifest.Lockfile.init(a);
    defer lf_empty.deinit();
    try lf_empty.upsertSection(try manifest.LockSection.initCopy(a, "cpu/macos/arm64", "cpu", "macos", "arm64"));
    const empty_bytes = try lf_empty.serialize(a);
    defer a.free(empty_bytes);
    try std.testing.expectError(error.HashMismatch, verifyPackagePayload(a, io, store_root, empty_bytes));

    const empty_store = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/empty_store", .{&tmp.sub_path});
    defer a.free(empty_store);
    try tmp.dir.createDirPath(io, "empty_store");
    try verifyPackagePayload(a, io, empty_store, empty_bytes);

    // 2b. Empty legacy lock obeys the exact same R2 rule: passes on empty store, refuses non-empty store.
    const empty_legacy = "version: 3\nresolution: null\npackages: {}\n";
    try verifyPackagePayload(a, io, empty_store, empty_legacy);
    try std.testing.expectError(error.HashMismatch, verifyPackagePayload(a, io, store_root, empty_legacy));

    // 3. Multi-section v4 lock (metal mismatched + cpu matching) passes when store holds ONLY cpu's pkg_a.
    var lf_multi = try lf_single.clone(a);
    defer lf_multi.deinit();
    {
        var sec_m = try manifest.LockSection.initCopy(a, "metal/macos/arm64", "metal", "macos", "arm64");
        errdefer sec_m.deinit(a);
        var edges: std.ArrayListUnmanaged(manifest.LockEdge) = .empty;
        try edges.append(a, .{ .from = try a.dupe(u8, "root:app"), .want = try a.dupe(u8, "*") });
        try sec_m.entries.append(a, .{
            .name = try a.dupe(u8, "missing_metal_pkg"),
            .kind = .lib,
            .source = .path,
            .resolved = try a.dupe(u8, "path:./missing"),
            .base_identity_sha256 = try a.dupe(u8, base_id),
            .sha256 = try a.dupe(u8, manifest.TREE_DIGEST_PREFIX ++ "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
            .edges = edges,
        });
        try lf_multi.upsertSection(sec_m);
    }
    const multi_bytes = try lf_multi.serialize(a);
    defer a.free(multi_bytes);
    try verifyPackagePayload(a, io, store_root, multi_bytes);

    // 3b. Extra package outside the cpu section: cpu can NEVER vouch for a store that contains extra packages.
    try tmp.dir.createDirPath(io, "store/libs/extra_metal_pkg");
    try tmp.dir.writeFile(io, .{ .sub_path = "store/libs/extra_metal_pkg/data.txt", .data = "extra\n" });
    try std.testing.expectError(error.HashMismatch, verifyPackagePayload(a, io, store_root, single_bytes));
    try std.testing.expectError(error.HashMismatch, verifyPackagePayload(a, io, store_root, multi_bytes));
    try tmp.dir.deleteTree(io, "store/libs/extra_metal_pkg");

    // 4. Planted corrupt store on single-section (and multi-section) lock MUST fail closed (R2).
    try tmp.dir.writeFile(io, .{ .sub_path = "store/libs/pkg_a/data.txt", .data = "CORRUPT\n" });
    try std.testing.expectError(error.HashMismatch, verifyPackagePayload(a, io, store_root, single_bytes));
    try std.testing.expectError(error.HashMismatch, verifyPackagePayload(a, io, store_root, multi_bytes));
}

test "#953 R1/R2: recovery (openGeneration) and rollback enforce section-exact store verification and refuse earlier-v4 slots" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const orig_cwd = try std.process.currentPathAlloc(io, a);
    defer a.free(orig_cwd);
    const tmp_abs = try std.fmt.allocPrint(a, "{s}/.zig-cache/tmp/{s}", .{ orig_cwd, &tmp.sub_path });
    defer a.free(tmp_abs);
    const tmp_z = try std.fmt.allocPrintSentinel(a, "{s}", .{tmp_abs}, 0);
    defer a.free(tmp_z);
    const orig_z = try std.fmt.allocPrintSentinel(a, "{s}", .{orig_cwd}, 0);
    defer a.free(orig_z);
    try std.testing.expectEqual(@as(c_int, 0), std.c.chdir(tmp_z));
    defer _ = std.c.chdir(orig_z);

    // Helper: write a valid no-deps lockfile (single empty cpu/macos/arm64 section).
    var lf_empty = manifest.Lockfile.init(a);
    defer lf_empty.deinit();
    try lf_empty.upsertSection(try manifest.LockSection.initCopy(a, "cpu/macos/arm64", "cpu", "macos", "arm64"));
    const empty_lock_bytes = try lf_empty.serialize(a);
    defer a.free(empty_lock_bytes);

    // Build a valid single-package lockfile for `libs/pkg_a`.
    try tmp.dir.createDirPath(io, "fixture_pkg/libs/pkg_a");
    try tmp.dir.writeFile(io, .{ .sub_path = "fixture_pkg/libs/pkg_a/f.txt", .data = "ok\n" });
    const pkg_sha = try sha256Path(a, "fixture_pkg/libs/pkg_a");
    const base_id = manifest.BASE_INPUTS_PREFIX ++ "2222222222222222222222222222222222222222222222222222222222222222";
    var lf_pkg = manifest.Lockfile.init(a);
    defer lf_pkg.deinit();
    {
        var sec = try manifest.LockSection.initCopy(a, "cpu/macos/arm64", "cpu", "macos", "arm64");
        errdefer sec.deinit(a);
        var edges: std.ArrayListUnmanaged(manifest.LockEdge) = .empty;
        try edges.append(a, .{ .from = try a.dupe(u8, "root:app"), .want = try a.dupe(u8, "*") });
        try sec.entries.append(a, .{
            .name = try a.dupe(u8, "pkg_a"),
            .kind = .lib,
            .source = .path,
            .resolved = try a.dupe(u8, "path:./pkg_a"),
            .base_identity_sha256 = try a.dupe(u8, base_id),
            .sha256 = try manifest.formatTreeDigestV2(a, &pkg_sha),
            .edges = edges,
        });
        try lf_pkg.upsertSection(sec);
    }
    const pkg_lock_bytes = try lf_pkg.serialize(a);
    defer a.free(pkg_lock_bytes);

    // 1. No-deps generation: publish empty store + zero-entry lock, then simulate crash
    //    (pending exchange) -> openGeneration recovers cleanly AND rollback to an empty
    //    previous slot succeeds.
    try tmp.dir.createDirPath(io, ".quickpack");
    try tmp.dir.writeFile(io, .{ .sub_path = "quickpack.lock", .data = empty_lock_bytes });
    try tmp.dir.writeFile(io, .{ .sub_path = ".quickpack/.qpk-lock", .data = empty_lock_bytes });
    try tmp.dir.createDirPath(io, ".qpk-history/qpk-000001/store");
    try tmp.dir.writeFile(io, .{ .sub_path = ".qpk-history/qpk-000001/store/.qpk-lock", .data = empty_lock_bytes });
    const empty_stage_sha = try sha256Path(a, ".qpk-history/qpk-000001/store");
    const empty_stage_digest = try manifest.formatTreeDigestV2(a, &empty_stage_sha);
    defer a.free(empty_stage_digest);
    try tmp.dir.writeFile(io, .{ .sub_path = ".qpk-history/qpk-000001/lock", .data = empty_lock_bytes });
    try tmp.dir.writeFile(io, .{ .sub_path = ".qpk-history/qpk-000001/digest", .data = empty_stage_digest });
    try tmp.dir.writeFile(io, .{ .sub_path = ".quickpack/.qpk-previous", .data = "qpk-000001" });

    // Rollback to legitimate no-deps history slot succeeds.
    try rollback(a, io, .{}, null);

    // 2. Rollback to a zero-entry history slot whose store holds a planted package MUST fail
    //    with error.PreviousDamaged (even when slot/digest matches the forged store; kills M1).
    try tmp.dir.createDirPath(io, ".qpk-history/qpk-000002/store/libs/pkg_a");
    try tmp.dir.writeFile(io, .{ .sub_path = ".qpk-history/qpk-000002/store/libs/pkg_a/f.txt", .data = "ok\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = ".qpk-history/qpk-000002/store/.qpk-lock", .data = empty_lock_bytes });
    const forged_empty_sha = try sha256Path(a, ".qpk-history/qpk-000002/store");
    const forged_empty_digest = try manifest.formatTreeDigestV2(a, &forged_empty_sha);
    defer a.free(forged_empty_digest);
    try tmp.dir.writeFile(io, .{ .sub_path = ".qpk-history/qpk-000002/lock", .data = empty_lock_bytes });
    try tmp.dir.writeFile(io, .{ .sub_path = ".qpk-history/qpk-000002/digest", .data = forged_empty_digest });
    try tmp.dir.writeFile(io, .{ .sub_path = ".quickpack/.qpk-previous", .data = "qpk-000002" });
    try std.testing.expectError(error.PreviousDamaged, rollback(a, io, .{}, null));

    // 3. Rollback to an earlier-v4 history slot (gpu_family / '+' section key) MUST refuse
    //    with error.PreviousTooOld (R1 owner ruling a; kills M2).
    const earlier_v4_lock =
        \\version: 4
        \\sections:
        \\  metal/macos/arm64+kernels:old@111111111111:
        \\    backend: metal
        \\    os: macos
        \\    arch: arm64
        \\    gpu_family: apple10
        \\    packages: {}
        \\
    ;
    try tmp.dir.createDirPath(io, ".qpk-history/qpk-000003/store");
    try tmp.dir.writeFile(io, .{ .sub_path = ".qpk-history/qpk-000003/store/.qpk-lock", .data = earlier_v4_lock });
    const old_v4_sha = try sha256Path(a, ".qpk-history/qpk-000003/store");
    const old_v4_digest = try manifest.formatTreeDigestV2(a, &old_v4_sha);
    defer a.free(old_v4_digest);
    try tmp.dir.writeFile(io, .{ .sub_path = ".qpk-history/qpk-000003/lock", .data = earlier_v4_lock });
    try tmp.dir.writeFile(io, .{ .sub_path = ".qpk-history/qpk-000003/digest", .data = old_v4_digest });
    try tmp.dir.writeFile(io, .{ .sub_path = ".quickpack/.qpk-previous", .data = "qpk-000003" });
    try std.testing.expectError(error.PreviousTooOld, rollback(a, io, .{}, null));

    // 3b. Rollback to a non-empty section whose store also carries a planted extra package MUST
    //     fail closed with error.PreviousDamaged (even when slot/digest matches).
    try tmp.dir.createDirPath(io, ".qpk-history/qpk-000004/store/libs/pkg_a");
    try tmp.dir.writeFile(io, .{ .sub_path = ".qpk-history/qpk-000004/store/libs/pkg_a/f.txt", .data = "ok\n" });
    try tmp.dir.createDirPath(io, ".qpk-history/qpk-000004/store/libs/extra_pkg");
    try tmp.dir.writeFile(io, .{ .sub_path = ".qpk-history/qpk-000004/store/libs/extra_pkg/f.txt", .data = "extra\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = ".qpk-history/qpk-000004/store/.qpk-lock", .data = pkg_lock_bytes });
    const extra_stage_sha = try sha256Path(a, ".qpk-history/qpk-000004/store");
    const extra_stage_digest = try manifest.formatTreeDigestV2(a, &extra_stage_sha);
    defer a.free(extra_stage_digest);
    try tmp.dir.writeFile(io, .{ .sub_path = ".qpk-history/qpk-000004/lock", .data = pkg_lock_bytes });
    try tmp.dir.writeFile(io, .{ .sub_path = ".qpk-history/qpk-000004/digest", .data = extra_stage_digest });
    try tmp.dir.writeFile(io, .{ .sub_path = ".quickpack/.qpk-previous", .data = "qpk-000004" });
    try std.testing.expectError(error.PreviousDamaged, rollback(a, io, .{}, null));

    // 4. Recovery entry point (`openGeneration`) on a real interrupted publish exchange:
    //    (a) empty store + zero-entry lock commits cleanly;
    //    (b) zero-entry lock + planted package fails verification and rolls back to prior generation.
    {
        const CrashHelper = struct {
            fn abort() anyerror!void {
                return error.InjectedCrash;
            }
        };

        try tmp.dir.deleteTree(io, ".quickpack");
        try tmp.dir.deleteTree(io, ".qpk-history");
        try tmp.dir.createDirPath(io, ".quickpack/libs/pkg_a");
        try tmp.dir.writeFile(io, .{ .sub_path = ".quickpack/libs/pkg_a/f.txt", .data = "ok\n" });
        try tmp.dir.writeFile(io, .{ .sub_path = ".quickpack/.qpk-lock", .data = pkg_lock_bytes });
        try tmp.dir.writeFile(io, .{ .sub_path = "quickpack.lock", .data = pkg_lock_bytes });
        try tmp.dir.createDirPath(io, ".qpk-history");

        // (a) Stage a valid empty no-deps store + zero-entry lock and inject crash after exchange.
        try tmp.dir.createDirPath(io, ".qpk-history/qpk-stage-empty/store");
        try tmp.dir.writeFile(io, .{ .sub_path = ".qpk-history/qpk-stage-empty/store/.qpk-lock", .data = empty_lock_bytes });
        {
            var g = try openGenerationWrite(a, io, .{}, null);
            defer g.deinit();
            const res = g.publishWithHooks(
                ".qpk-history/qpk-stage-empty/store",
                .{ .replace = .{ .bytes = empty_lock_bytes, .prior_payload_path = ".qpk-history/qpk-stage-empty/store/.qpk-lock" } },
                .{ .on_crash_exchanged = CrashHelper.abort },
            );
            try std.testing.expectEqual(error.InjectedCrash, res.err.?);
        }
        // Empty live store + zero-entry lock is valid -> recovery commits it.
        var gen_ok = try openGenerationWrite(a, io, .{}, null);
        defer gen_ok.deinit();
        const committed_lock = (try gen_ok.lock()).?;
        try std.testing.expectEqualStrings(empty_lock_bytes, committed_lock);

        // (b) Reset live to valid `pkg_lock_bytes`, then stage a forged store containing `libs/pkg_a`
        //     paired with a zero-entry lock and inject crash after exchange -> recovery MUST refuse
        //     the live store and roll back to `pkg_lock_bytes`.
        try tmp.dir.deleteTree(io, ".quickpack");
        try tmp.dir.deleteTree(io, ".qpk-history");
        try tmp.dir.createDirPath(io, ".quickpack/libs/pkg_a");
        try tmp.dir.writeFile(io, .{ .sub_path = ".quickpack/libs/pkg_a/f.txt", .data = "ok\n" });
        try tmp.dir.writeFile(io, .{ .sub_path = ".quickpack/.qpk-lock", .data = pkg_lock_bytes });
        try tmp.dir.writeFile(io, .{ .sub_path = "quickpack.lock", .data = pkg_lock_bytes });
        try tmp.dir.createDirPath(io, ".qpk-history/qpk-stage-forged/store/libs/pkg_a");
        try tmp.dir.writeFile(io, .{ .sub_path = ".qpk-history/qpk-stage-forged/store/libs/pkg_a/f.txt", .data = "ok\n" });
        try tmp.dir.writeFile(io, .{ .sub_path = ".qpk-history/qpk-stage-forged/store/.qpk-lock", .data = empty_lock_bytes });
        {
            var g = try openGenerationWrite(a, io, .{}, null);
            defer g.deinit();
            const res = g.publishWithHooks(
                ".qpk-history/qpk-stage-forged/store",
                .{ .replace = .{ .bytes = empty_lock_bytes, .prior_payload_path = ".qpk-history/qpk-stage-forged/store/.qpk-lock" } },
                .{ .on_crash_exchanged = CrashHelper.abort },
            );
            try std.testing.expectEqual(error.InjectedCrash, res.err.?);
        }
        var gen_rb = try openGenerationWrite(a, io, .{}, null);
        defer gen_rb.deinit();
        const rolled_back_lock = (try gen_rb.lock()).?;
        try std.testing.expectEqualStrings(pkg_lock_bytes, rolled_back_lock);
    }
}

fn testProbeLowestFd() c_int {
    const fd = std.c.dup(0);
    if (fd >= 0) _ = std.c.close(fd);
    return fd;
}

test "error-path: fetchHfFileList" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn work(a: Allocator) !void {
            // The URL is refused before curl starts.
            if (fetchHfFileList(a, std.testing.io, "http://example.com", "o/r", "x", .{})) |_| {
                return error.TestUnexpectedResult;
            } else |err| if (err != FetchError.InsecureUrl) return err;
        }
    }.work, .{});
    try std.testing.expect(runs >= 2);
}

test "error-path: HfFileList.addPage" {
    const qsgate = @import("qsgate");
    const base = "https://huggingface.co";
    const head = "HTTP/2 200 \r\nlink: <https://huggingface.co/api/models/o/r/tree/x?cursor=2>; rel=\"next\"\r\n\r\n";
    const body = "[{\"type\":\"file\",\"path\":\"a.json\",\"size\":1}]";
    const runs = try qsgate.run(struct {
        fn work(a: Allocator) !void {
            var list: HfFileList = .{};
            defer list.deinit(a);
            const next = (try list.addPage(a, base, head ++ body)).?;
            defer a.free(next);
            if (!std.mem.endsWith(u8, next, "cursor=2")) return error.TestUnexpectedResult;
            if (try list.addPage(a, base, "HTTP/2 200 \r\n\r\n" ++ body) != null) return error.TestUnexpectedResult;
            if (list.items.items.len != 2) return error.TestUnexpectedResult;
        }
    }.work, .{});
    try std.testing.expect(runs >= 2);

    const gpa = std.testing.allocator;
    var list: HfFileList = .{};
    defer list.deinit(gpa);
    try std.testing.expectError(FetchError.CommandFailed, list.addPage(gpa, base, body)); // no headers
    try std.testing.expectError(FetchError.IoFailed, list.addPage(gpa, base, "HTTP/2 200 \r\n\r\n{}"));
    try std.testing.expectError(FetchError.InsecureUrl, list.addPage(gpa, "https://example.com", head ++ body));
}

test "error-path: hfFileUrlAlloc" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn work(a: Allocator) !void {
            const url = try hfFileUrlAlloc(a, "https://huggingface.co", "o/r", "main", "sub/a#b?c%41 d.json");
            defer a.free(url);
            try std.testing.expectEqualStrings("https://huggingface.co/o/r/resolve/main/sub/a%23b%3Fc%2541%20d.json", url);
        }
    }.work, .{});
    try std.testing.expect(runs >= 2);
}

test "error-path: checkCheckout" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const repo = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/repo", .{&tmp.sub_path});
    defer gpa.free(repo);
    const script =
        \\git init -q "$1"; cd "$1"; mkdir -p sub/a other; echo 1 > sub/a/x; echo 2 > other/y; ln -s sub link; git add .
        \\git -c user.name=t -c user.email=t@example.invalid -c commit.gpgsign=false commit -qm x
        \\echo 3 > other/more
    ;
    const made = try std.process.run(gpa, io, .{ .argv = &.{ "/bin/sh", "-ec", script, "sh", repo } });
    defer gpa.free(made.stdout);
    defer gpa.free(made.stderr);
    try std.testing.expectEqual(std.process.Child.Term{ .exited = 0 }, made.term);

    // `other/more` is not in the commit.
    try std.testing.expectError(FetchError.PathEscape, checkCheckout(gpa, io, repo, parentDirOf(repo), &.{}, "", .{}));
    try checkCheckout(gpa, io, repo, parentDirOf(repo), &.{"missing"}, "missing", .{});
    try checkCheckout(gpa, io, repo, parentDirOf(repo), &.{"sub/a"}, "sub/a", .{});
    try checkCheckout(gpa, io, repo, parentDirOf(repo), &.{"link"}, "link", .{});
    // A disk that ignores case would open `sub` for it.
    try std.testing.expectError(FetchError.SubdirNotFound, checkCheckout(gpa, io, repo, parentDirOf(repo), &.{"SUB"}, "SUB", .{}));
    const runs = try qsgate.run(struct {
        fn body(a: Allocator, io_h: std.Io, dir: []const u8) !void {
            try checkCheckout(a, io_h, dir, parentDirOf(dir), &.{"sub"}, "sub", .{});
        }
    }.body, .{ io, repo });
    try std.testing.expect(runs >= 2);
}

test "partial fetch: a package that is a part of a repository downloads only its content" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root);
    const script =
        \\cd "$1"; mkdir bin; real=$(command -v git)
        \\cat > bin/git <<EOF
        \\#!/bin/sh
        \\case "\$*" in *" fetch "*" origin -- "*)
        \\  if [ \$(wc -c < $1/refused) -lt \$(wc -c < $1/refuse) ]; then printf x >> $1/refused; exit 128; fi;;
        \\esac
        \\exec $real "\$@"
        \\EOF
        \\chmod +x bin/git
        \\commit() { git add .; git -c user.name=t -c user.email=t@example.invalid -c commit.gpgsign=false commit -qm x; }
        \\git init -q src; cd src; mkdir -p want 'odd [a-z]*?!' other
        \\head -c 4000000 /dev/urandom > other/big.bin; commit
        \\i=0; while [ $i -lt 200 ]; do echo "want $i" > want/$i.txt; i=$((i + 1)); done
        \\echo '*.txt text' > .gitattributes; echo '*.bin binary' > other/.gitattributes; echo odd > 'odd [a-z]*?!/#x'
        \\head -c 4000000 /dev/urandom > other/big.bin; echo licence > LICENSE; commit
        \\printf %s "$(git rev-parse HEAD)"
    ;
    const made = try std.process.run(gpa, io, .{ .argv = &.{ "/bin/sh", "-ec", script, "sh", root } });
    defer gpa.free(made.stdout);
    defer gpa.free(made.stderr);
    try std.testing.expectEqual(std.process.Child.Term{ .exited = 0 }, made.term);

    const url = try std.fmt.allocPrint(gpa, "file://{s}/src", .{root});
    defer gpa.free(url);
    const staging = try std.fmt.allocPrint(gpa, "{s}/staging", .{root});
    defer gpa.free(staging);
    const src = try std.fmt.allocPrint(gpa, "{s}/src", .{root});
    defer gpa.free(src);
    const expected = try Expected.parse(made.stdout);
    var files = [_][]u8{ @constCast("want"), @constCast("odd [a-z]*?!") };
    const listed: FetchShape = .{ .files = .{ .files = &files } };
    const folder: FetchShape = .{ .subdir = "want" };
    const path = try std.fmt.allocPrint(gpa, "{s}/bin:/usr/bin:/bin", .{root});
    defer gpa.free(path);
    var env: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer env.deinit(gpa);
    try env.put(gpa, "PATH", path);

    // The settings of the server, and what the install may cost. A server without filters sends the
    // whole commit in the first request, and then none asks for content. `refuse` holds one letter per
    // request for the commit id that git refuses: after one, qpk asks for the history of the commit,
    // and after two for the whole history. That content is as large as the commit's.
    // Each request leaves one pack: the clone, the ref, the content.
    for ([_]struct { shape: FetchShape, filter: []const u8 = "true", refuse: []const u8 = "", max_bytes: usize = 200_000, packs: usize = 3 }{
        .{ .shape = listed },
        .{ .shape = folder },
        .{ .shape = listed, .refuse = "x" },
        .{ .shape = folder, .refuse = "x" },
        .{ .shape = listed, .refuse = "xx" },
        .{ .shape = folder, .refuse = "xx" },
        .{ .shape = listed, .filter = "false", .max_bytes = 5_000_000, .packs = 2 },
        .{ .shape = folder, .filter = "false", .max_bytes = 5_000_000, .packs = 2 },
    }) |case| {
        errdefer std.debug.print("{s}, server with filter: {s}, refused: '{s}'\n", .{ @tagName(case.shape), case.filter, case.refuse });
        try tmp.dir.writeFile(io, .{ .sub_path = "refuse", .data = case.refuse });
        try tmp.dir.writeFile(io, .{ .sub_path = "refused", .data = "" });
        const set = try std.process.run(gpa, io, .{ .argv = &.{ "/usr/bin/env", "git", "-C", src, "config", "uploadpack.allowFilter", case.filter } });
        defer gpa.free(set.stdout);
        defer gpa.free(set.stderr);
        try std.testing.expectEqual(std.process.Child.Term{ .exited = 0 }, set.term);

        var checkout = try fetchCheckout(gpa, io, url, made.stdout, expected, case.shape, "dep", staging, tools.EnvLookup.fromMap(&env));
        defer checkout.deinit(gpa);
        const refused = try tmp.dir.readFileAlloc(io, "refused", gpa, .limited(16));
        defer gpa.free(refused);
        try std.testing.expectEqualStrings(case.refuse, refused);
        const measure =
            \\cd "$1"; test -f want/199.txt; test -f LICENSE; test ! -e other
            \\if [ $2 = files ]; then test -f 'odd [a-z]*?!/#x'; else test ! -e 'odd [a-z]*?!'; fi
            \\printf '%s %s' "$(find .git/objects -type f -exec cat {} + | wc -c)" "$(find .git/objects/pack -name '*.pack' | wc -l)"
        ;
        const seen = try std.process.run(gpa, io, .{ .argv = &.{ "/bin/sh", "-ec", measure, "sh", checkout.dir, @tagName(case.shape) } });
        defer gpa.free(seen.stdout);
        defer gpa.free(seen.stderr);
        try std.testing.expectEqual(std.process.Child.Term{ .exited = 0 }, seen.term);
        var numbers = std.mem.tokenizeScalar(u8, seen.stdout, ' ');
        const bytes = try std.fmt.parseInt(usize, numbers.next().?, 10);
        const packs = try std.fmt.parseInt(usize, numbers.next().?, 10);
        errdefer std.debug.print("{d} bytes, {d} packs\n", .{ bytes, packs });
        try std.testing.expect(bytes < case.max_bytes);
        try std.testing.expectEqual(case.packs, packs);
    }
}

test "partial fetch: git that sends too little, stops early or lists too much ends the install" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root);
    // 20,000 ids are more than a pipe holds, so qpk still writes when the stand-in ends.
    const script =
        \\cd "$1"; mkdir bin stage
        \\i=0; while [ $i -lt 20000 ]; do printf '100644 blob %040x\ta/%d\n' $i $i; i=$((i + 1)); done > entries
        \\cat > bin/git <<EOF
        \\#!/bin/sh
        \\for arg; do case \$arg in
        \\  clone) echo clone >> $1/calls; exit 0;;
        \\  fetch) echo fetch >> $1/calls; exit \$(cat $1/code);;
        \\  rev-list) cut -f1 $1/entries | sed 's/^100644 blob /?/'; exit 0;;
        \\  ls-tree) echo list >> $1/calls; head -c 67108865 /dev/zero; exit 0;;
        \\esac; done
        \\EOF
        \\chmod +x bin/git; tr '\n' '\0' < entries
    ;
    const made = try std.process.run(gpa, io, .{ .argv = &.{ "/bin/sh", "-ec", script, "sh", root } });
    defer gpa.free(made.stdout);
    defer gpa.free(made.stderr);
    try std.testing.expectEqual(std.process.Child.Term{ .exited = 0 }, made.term);
    const stage = try std.fmt.allocPrint(gpa, "{s}/stage", .{root});
    defer gpa.free(stage);
    const path = try std.fmt.allocPrint(gpa, "{s}/bin:/usr/bin:/bin", .{root});
    defer gpa.free(path);
    var env: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer env.deinit(gpa);
    try env.put(gpa, "PATH", path);
    const lookup = tools.EnvLookup.fromMap(&env);

    // Git ends before it reads the ids: with an error, and as if all had arrived.
    for ([_]struct { code: []const u8, err: FetchError }{
        .{ .code = "128", .err = error.Exited },
        .{ .code = "0", .err = error.IoFailed },
    }) |case| {
        errdefer std.debug.print("exit code {s}\n", .{case.code});
        try tmp.dir.writeFile(io, .{ .sub_path = "code", .data = case.code });
        try tmp.dir.writeFile(io, .{ .sub_path = "calls", .data = "" });
        try std.testing.expectError(case.err, fetchContent(gpa, io, stage, root, "src", made.stdout, &.{"a"}, lookup));
        const calls = try tmp.dir.readFileAlloc(io, "calls", gpa, .limited(4096));
        defer gpa.free(calls);
        try std.testing.expectEqualStrings("fetch\n", calls);
    }

    try tmp.dir.writeFile(io, .{ .sub_path = "calls", .data = "" });
    var files = [_][]u8{@constCast("a")};
    try std.testing.expectError(error.OutputTooLarge, stageSelection(gpa, io, stage, root, "src", "HEAD", .{ .files = &files }, lookup));
    const calls = try tmp.dir.readFileAlloc(io, "calls", gpa, .limited(4096));
    defer gpa.free(calls);
    try std.testing.expectEqualStrings("list\n", calls);
}

test "error-path: fetchRef, checkoutIds, missingIds, fetchContent" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root);
    const script =
        \\cd "$1"; git init -q -b main src; cd src; mkdir -p a/b c; echo 1 > a/b/x; echo 2 > c/y
        \\echo '*.x text' > .gitattributes; cp .gitattributes a; cp .gitattributes c; echo '# c' >> c/.gitattributes; git add .
        \\git -c user.name=t -c user.email=t@example.invalid -c commit.gpgsign=false commit -qm x
        \\git config uploadpack.allowFilter true; cd ..
        \\git clone -q --depth 1 --filter=blob:none --no-checkout -- "file://$1/src" stage
        \\git -C stage ls-tree -r -z HEAD
    ;
    const made = try std.process.run(gpa, io, .{ .argv = &.{ "/bin/sh", "-ec", script, "sh", root } });
    defer gpa.free(made.stdout);
    defer gpa.free(made.stderr);
    try std.testing.expectEqual(std.process.Child.Term{ .exited = 0 }, made.term);
    const listing = made.stdout;
    const stage = try std.fmt.allocPrint(gpa, "{s}/stage", .{root});
    defer gpa.free(stage);

    // The listed file, and the two equal `.gitattributes` above it. The one in `c` is not read.
    try std.testing.expect(checkoutReads(".gitattributes", &.{"a/b/x"}));
    try std.testing.expect(checkoutReads("a/.gitattributes", &.{"a/b/x"}));
    try std.testing.expect(!checkoutReads("c/.gitattributes", &.{"a/b/x"}));
    try std.testing.expect(!checkoutReads("a/b/xy", &.{"a/b/x"}));
    var ids = try checkoutIds(gpa, listing, &.{"a/b/x"});
    defer ids.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 2), ids.count());
    var submodule = try checkoutIds(gpa, "160000 commit 1111111111111111111111111111111111111111\ta/b/x\x00", &.{"a"});
    defer submodule.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), submodule.count());
    try std.testing.expectError(FetchError.IoFailed, checkoutIds(gpa, "100644 blob\x00", &.{"a"}));

    try std.testing.expectEqualStrings("HEAD", try fetchRef(gpa, io, stage, root, "src", "HEAD", .{}));
    // The last request brings the whole history, and the checkout then looks for the name in it. A
    // second time there is no more history to ask for.
    try std.testing.expectEqualStrings("refs/heads/none", try fetchRef(gpa, io, stage, root, "src", "refs/heads/none", .{}));
    try std.testing.expectError(error.Exited, fetchRef(gpa, io, stage, root, "src", "refs/heads/none", .{}));

    // A server of the old protocol sends no object that is not the end of a branch.
    var old: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer old.deinit(gpa);
    try old.put(gpa, "PATH", "/usr/bin:/bin");
    try old.put(gpa, "GIT_CONFIG_COUNT", "1");
    try old.put(gpa, "GIT_CONFIG_KEY_0", "protocol.version");
    try old.put(gpa, "GIT_CONFIG_VALUE_0", "0");
    try std.testing.expectError(error.Exited, fetchContent(gpa, io, stage, root, "src", listing, &.{"a/b/x"}, tools.EnvLookup.fromMap(&old)));

    const before = try missingIds(gpa, io, stage, root, &ids, .{});
    defer gpa.free(before);
    try std.testing.expectEqual(@as(usize, 2), before.len);
    const runs = try qsgate.run(struct {
        fn body(a: Allocator, io_h: std.Io, dir: []const u8, text: []const u8, tmp_dir: std.Io.Dir) !void {
            // Git that qpk ended in the run before leaves its lock. An install throws the folder away.
            tmp_dir.deleteFile(io_h, "stage/.git/shallow.lock") catch |err| if (err != error.FileNotFound) return err;
            const parent = parentDirOf(dir);
            _ = try fetchRef(a, io_h, dir, parent, "src", "main", .{});
            var some = try checkoutIds(a, text, &.{"a/b/x"});
            defer some.deinit(a);
            a.free(try missingIds(a, io_h, dir, parent, &some, .{}));
            try fetchContent(a, io_h, dir, parent, "src", text, &.{"a/b/x"}, .{});
        }
    }.body, .{ io, stage, listing, tmp.dir });
    try std.testing.expect(runs >= 2);
    const after = try missingIds(gpa, io, stage, root, &ids, .{});
    defer gpa.free(after);
    try std.testing.expectEqual(@as(usize, 0), after.len);
}

test "error-path: requireListedPackage" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const stage = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(stage);
    try tmp.dir.createDirPath(io, "newer");
    try tmp.dir.createDirPath(io, "moved/here");
    try tmp.dir.writeFile(io, .{ .sub_path = "build.zig", .data = "" });
    try tmp.dir.writeFile(io, .{ .sub_path = "newer/quickpack.yaml", .data = "package: [\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "moved/here/quickpack.yaml", .data = "package:\n  name: quickcuda\n  version: 0.1.0\n" });
    var files = [_][]u8{ @constCast("build.zig"), @constCast("newer"), @constCast("moved/here") };
    const list: []const []u8 = &files;
    const runs = try qsgate.run(struct {
        fn body(a: Allocator, io_h: std.Io, dir: []const u8, paths: []const []u8) !void {
            try requireListedPackage(a, io_h, dir, paths, manifest.QPK_PATHS_FILE, "cuda_files", "quickcuda");
        }
    }.body, .{ io, stage, list });
    try std.testing.expect(runs >= 2);
    try std.testing.expectError(FetchError.InvalidSubdir, requireListedPackage(gpa, io, stage, list, manifest.QPK_PATHS_FILE, "metal_files", "quickmetal"));
    try std.testing.expectError(FetchError.InvalidSubdir, requireListedPackage(gpa, io, stage, list[0..2], manifest.QPK_PATHS_FILE, "cuda_files", "quickcuda"));
}

test "error-path: commitFileListAlloc, checkFileList" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const stage = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(stage);
    try std.testing.expect((try commitFileListAlloc(gpa, stage, "demo_files", &.{"packages/demo"})) == null);
    // An older commit has the table in its former place only.
    try tmp.dir.createDirPath(io, "scripts");
    try tmp.dir.writeFile(io, .{ .sub_path = "scripts/qpk-paths.tsv", .data = "demo_files\tpackages/demo\n" });
    {
        const old = (try commitFileListAlloc(gpa, stage, "demo_files", &.{"packages/demo"})).?;
        defer manifest.freePathList(gpa, old);
        try std.testing.expectEqual(@as(usize, 1), old.len);
    }
    // The current place counts before the former one, also when it has no such section.
    try tmp.dir.createDirPath(io, "packages/quickpack");
    try tmp.dir.writeFile(io, .{ .sub_path = "packages/quickpack/qpk-paths.tsv", .data = "demo_files\tLICENSE\ndemo_files\tpackages/demo\n" ++
        "unsafe_files\t../x\ntwice_files\tpackages\ntwice_files\tpackages/demo\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "scripts/qpk-paths.tsv", .data = "no_files\tpackages/demo\ndemo_files\tpackages/demo\n" });

    const runs = try qsgate.run(struct {
        fn body(a: Allocator, dir: []const u8) !void {
            const list = (try commitFileListAlloc(a, dir, "demo_files", &.{"packages/demo"})).?;
            defer manifest.freePathList(a, list);
            if (list.len != 2) return error.TestUnexpectedResult;
            try checkFileList(list);
        }
    }.body, .{stage});
    try std.testing.expect(runs >= 2);

    try std.testing.expect((try commitFileListAlloc(gpa, stage, "no_files", &.{"packages/demo"})) == null);
    try std.testing.expectError(FetchError.InvalidSubdir, commitFileListAlloc(gpa, stage, "demo_files", &.{ "packages/demo", "packages/other" }));
    try std.testing.expectError(FetchError.InvalidSubdir, commitFileListAlloc(gpa, stage, "twice_files", &.{"packages/demo"}));
    try std.testing.expectError(FetchError.PathEscape, commitFileListAlloc(gpa, stage, "unsafe_files", &.{"packages/demo"}));
}

test "error-path: LockIdentity.ofSourceTree, LockIdentity.ofLockEntry, LockIdentity.pinsAlloc, writeClosureManifest, readPackageManifestBytes, readyBuiltSourceIdentity" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const demo_yaml = "package:\n  name: demo\n  version: 0.1.0\n";
    for ([_][]const u8{ "ready", "other", "source/packages/demo", "taken/packages/demo", "root" }) |dir| {
        try tmp.dir.createDirPath(io, dir);
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "ready/quickpack.yaml", .data = demo_yaml });
    try tmp.dir.writeFile(io, .{ .sub_path = "other/quickpack.yaml", .data = demo_yaml ++ "  description: other\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "source/packages/demo/quickpack.yaml", .data = demo_yaml });
    try tmp.dir.writeFile(io, .{ .sub_path = "taken/packages/demo/quickpack.yaml", .data = demo_yaml });
    try tmp.dir.writeFile(io, .{ .sub_path = "root/quickpack.yaml", .data = demo_yaml });
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(tmp_abs);
    var paths: [5][]u8 = undefined;
    var made: usize = 0;
    defer for (paths[0..made]) |p| gpa.free(p);
    for ([_][]const u8{ "ready", "other", "source", "taken", "root" }) |dir| {
        paths[made] = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ tmp_abs, dir });
        made += 1;
    }
    const ready, const other, const source, const taken, const root_layout = paths;
    const dep: manifest.DepSpec = .{
        .name = @constCast("demo"),
        .kind = .lib,
        .source = .github,
        .subdir = @constCast("packages/demo"),
    };
    const closure = testReleaseSelection(.closure);
    const src_digest = try sha256Path(gpa, source);

    // The host that takes the ready-built archive and the host that takes the source archive agree.
    var id_ready = try readyBuiltSourceIdentity(gpa, io, source, src_digest, ready, &dep, &closure);
    defer id_ready.deinit(gpa);
    var pins_ready = try id_ready.pinsAlloc(gpa);
    defer pins_ready.deinit(gpa);
    var adapted = try writeClosureManifest(gpa, io, taken, "packages/demo", "demo", &dep);
    defer adapted.deinit(gpa);
    var id_source = try LockIdentity.ofSourceTree(gpa, taken, src_digest, true, adapted.kind.asString());
    defer id_source.deinit(gpa);
    var pins_source = try id_source.pinsAlloc(gpa);
    defer pins_source.deinit(gpa);
    try std.testing.expectEqualStrings("monorepo_closure", pins_ready.adapter.?);
    try std.testing.expectEqualStrings(pins_source.adapter.?, pins_ready.adapter.?);
    try std.testing.expectEqualStrings(pins_source.source_sha256, pins_ready.source_sha256);
    try std.testing.expectEqualStrings(pins_source.prepared_sha256, pins_ready.prepared_sha256);
    try std.testing.expect(!std.mem.eql(u8, pins_ready.source_sha256, pins_ready.prepared_sha256));

    // A package-root archive pins its own digest and no adapter.
    const at_root = testReleaseSelection(.package_root);
    const root_digest = try sha256Path(gpa, root_layout);
    var id_root = try readyBuiltSourceIdentity(gpa, io, root_layout, root_digest, ready, &dep, &at_root);
    defer id_root.deinit(gpa);
    try std.testing.expectEqual(root_digest, id_root.prepared());
    var pins_root = try id_root.pinsAlloc(gpa);
    defer pins_root.deinit(gpa);
    try std.testing.expect(pins_root.adapter == null);

    // Another quickpack.yaml in the ready-built archive is refused.
    try std.testing.expectError(
        FetchError.InvalidTransitiveManifest,
        readyBuiltSourceIdentity(gpa, io, root_layout, root_digest, other, &dep, &at_root),
    );

    // A replay keeps the lock's values; a lock without digests has none.
    const triple: manifest.TargetTriple = .{ .backend = "cpu", .os = "linux", .arch = "x86_64" };
    const locked_entry: manifest.LockEntry = .{
        .name = @constCast("demo"),
        .kind = .lib,
        .source = .github,
        .resolved = @constCast(""),
        .sha256 = @constCast(""),
        .adapter = @constCast("monorepo_closure"),
    };
    const locked: InstallOptions = .{
        .target_triple = triple,
        .locked_source_sha256 = @splat('a'),
        .locked_prepared_sha256 = @splat('b'),
        .locked_entry = &locked_entry,
    };
    var id_lock = (try LockIdentity.ofLockEntry(gpa, &locked)).?;
    defer id_lock.deinit(gpa);
    try std.testing.expectEqual(locked.locked_source_sha256.?, id_lock.source());
    try std.testing.expectEqual(locked.locked_prepared_sha256.?, id_lock.prepared());
    const no_lock: InstallOptions = .{ .target_triple = triple };
    try std.testing.expect((try LockIdentity.ofLockEntry(gpa, &no_lock)) == null);

    const runs = try qsgate.run(struct {
        fn body(
            a: Allocator,
            io_h: std.Io,
            tree: []const u8,
            ready_tree: []const u8,
            digest: [64]u8,
            dep_h: *const manifest.DepSpec,
            sel: *const release_fetch.SelectedReleaseArchive,
            options: *const InstallOptions,
        ) !void {
            a.free(try readPackageManifestBytes(a, ready_tree));
            var ad = try writeClosureManifest(a, io_h, tree, "packages/demo", "demo", dep_h);
            ad.deinit(a);
            var id = try readyBuiltSourceIdentity(a, io_h, tree, digest, ready_tree, dep_h, sel);
            id.deinit(a);
            var tree_id = try LockIdentity.ofSourceTree(a, tree, digest, true, "monorepo_closure");
            tree_id.deinit(a);
            var lock_id = (try LockIdentity.ofLockEntry(a, options)).?;
            defer lock_id.deinit(a);
            var pins = try lock_id.pinsAlloc(a);
            pins.deinit(a);
        }
    }.body, .{ io, source, ready, src_digest, &dep, &closure, &locked });
    try std.testing.expect(runs >= 2);
}

fn testReleaseSelection(layout: ?release_fetch.SourceLayout) release_fetch.SelectedReleaseArchive {
    return .{
        .package_name = @constCast("demo"),
        .tag = @constCast("demo-v0.1.0"),
        .commit = &.{},
        .asset_name = &.{},
        .download_url = &.{},
        .sha256 = @splat('a'),
        .source_asset_name = &.{},
        .source_download_url = &.{},
        .source_sha256 = @splat('a'),
        .source_layout = layout,
        .source_subdir = if (layout == .closure) @constCast("packages/demo") else null,
        .is_prebuilt = false,
        .release_has_ready_built = false,
    };
}

test "error-path: verifyExtractedReleaseSourceLayout" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(tmp_abs);
    // The dependency key is an alias: only release.json's package name is compared.
    const dep: manifest.DepSpec = .{
        .name = @constCast("alias"),
        .kind = .lib,
        .source = .github,
        .subdir = @constCast("./packages/demo/"),
    };

    // `root` and `sub` are the package names at the archive root and at packages/demo.
    // `want` is the closure subdir, `""` for the archive root, or null for a refusal.
    for ([_]struct {
        dir: []const u8,
        root: ?[]const u8,
        sub: ?[]const u8,
        layout: ?release_fetch.SourceLayout,
        want: ?[]const u8,
    }{
        .{ .dir = "root-ok", .root = "demo", .sub = "demo", .layout = .package_root, .want = "" },
        .{ .dir = "root-wrong", .root = "mono", .sub = "demo", .layout = .package_root, .want = null },
        .{ .dir = "root-none", .root = null, .sub = "demo", .layout = .package_root, .want = null },
        .{ .dir = "closure-ok", .root = "demo", .sub = "demo", .layout = .closure, .want = "packages/demo" },
        .{ .dir = "closure-wrong", .root = "demo", .sub = "other", .layout = .closure, .want = null },
        .{ .dir = "closure-none", .root = "demo", .sub = null, .layout = .closure, .want = null },
        .{ .dir = "legacy-root", .root = "demo", .sub = null, .layout = null, .want = "" },
        .{ .dir = "legacy-inner", .root = "demo", .sub = "vendored", .layout = null, .want = "" },
        .{ .dir = "legacy-sub", .root = "mono", .sub = "demo", .layout = null, .want = "packages/demo" },
        .{ .dir = "legacy-both", .root = "demo", .sub = "demo", .layout = null, .want = null },
        .{ .dir = "legacy-neither", .root = "mono", .sub = "other", .layout = null, .want = null },
    }) |c| {
        const extracted = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ tmp_abs, c.dir });
        defer gpa.free(extracted);
        var d = try tmp.dir.createDirPathOpen(io, c.dir, .{});
        defer d.close(io);
        try d.createDirPath(io, "packages/demo");
        for ([_]?[]const u8{ c.root, c.sub }, [_][]const u8{ "quickpack.yaml", "packages/demo/quickpack.yaml" }) |name_opt, path| {
            const name = name_opt orelse continue;
            const text = try std.fmt.allocPrint(gpa, "package:\n  name: {s}\n  version: 0.1.0\n", .{name});
            defer gpa.free(text);
            try d.writeFile(io, .{ .sub_path = path, .data = text });
        }

        const sel = testReleaseSelection(c.layout);
        const got = verifyExtractedReleaseSourceLayout(gpa, io, extracted, &dep, &sel);
        if (c.want) |want| {
            var res = try got;
            defer res.deinit(gpa);
            try std.testing.expectEqualStrings(want, res.closure_subdir orelse "");
        } else {
            try std.testing.expectError(FetchError.InvalidTransitiveManifest, got);
        }
    }

    const ok_dir = try std.fmt.allocPrint(gpa, "{s}/legacy-sub", .{tmp_abs});
    defer gpa.free(ok_dir);
    const runs = try qsgate.run(struct {
        fn body(a: Allocator, io_h: std.Io, dir: []const u8, dep_h: *const manifest.DepSpec) !void {
            for ([_]?release_fetch.SourceLayout{ .closure, null }) |layout| {
                const sel = testReleaseSelection(layout);
                var res = try verifyExtractedReleaseSourceLayout(a, io_h, dir, dep_h, &sel);
                res.deinit(a);
            }
        }
    }.body, .{ io, ok_dir, &dep });
    try std.testing.expect(runs >= 2);
}

test "error-path: GraphResolver.recordConflict" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var root_m = try manifest.Manifest.parseFromYaml(gpa, "package:\n  name: app\n  version: 0.1.0\n");
    defer root_m.deinit();
    const dep_name = try gpa.dupe(u8, "kern_a");
    defer gpa.free(dep_name);
    var dep: manifest.DepSpec = .{
        .name = dep_name,
        .kind = .kernel,
        .source = .path,
    };

    {
        var base_resolver: GraphResolver = .{
            .allocator = gpa,
            .io = io,
            .root_manifest = &root_m,
            .active_endpoint = "metal",
            .options = .{ .target_triple = .{ .backend = "metal", .os = "macos", .arch = "arm64" } },
            .snapshot = manifest.Lockfile.init(gpa),
            .walk_filter = &.{},
            .update_filter = &.{},
            .walk_lock = manifest.Lockfile.init(gpa),
        };
        defer base_resolver.deinit();
        try GraphResolver.recordConflict(&base_resolver, &dep, "qpk-base-inputs-v1:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef", "kern_a", "parent_b", "^2.0.0");
    }

    const runs = try qsgate.run(struct {
        fn call(a: Allocator, io_arg: std.Io, m: *const manifest.Manifest, d: *const manifest.DepSpec) !void {
            var resolver: GraphResolver = .{
                .allocator = a,
                .io = io_arg,
                .root_manifest = m,
                .active_endpoint = "metal",
                .options = .{ .target_triple = .{ .backend = "metal", .os = "macos", .arch = "arm64" } },
                .snapshot = manifest.Lockfile.init(a),
                .walk_filter = &.{},
                .update_filter = &.{},
                .walk_lock = manifest.Lockfile.init(a),
            };
            defer resolver.deinit();
            try GraphResolver.recordConflict(&resolver, d, "qpk-base-inputs-v1:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef", "kern_a", "parent_b", "^2.0.0");
        }
    }.call, .{ io, &root_m, &dep });
    try std.testing.expect(runs >= 2);
}

test "error-path: GraphResolver.retainOthers" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const base_id = manifest.BASE_INPUTS_PREFIX ++ sha;
    var root_m = try manifest.Manifest.parseFromYaml(gpa, "package:\n  name: app\n  version: 0.1.0\n");
    defer root_m.deinit();

    var snap = manifest.Lockfile.init(gpa);
    defer snap.deinit();
    var edges: std.ArrayListUnmanaged(manifest.LockEdge) = .empty;
    try edges.append(gpa, .{
        .from = try gpa.dupe(u8, "root:app"),
        .want = try gpa.dupe(u8, "head"),
    });
    try snap.entries.append(gpa, .{
        .name = try gpa.dupe(u8, "kept_pkg"),
        .kind = .lib,
        .source = .git,
        .resolved = try gpa.dupe(u8, "git+https://example.invalid/kept.git@main"),
        .base_identity_sha256 = try gpa.dupe(u8, base_id),
        .commit = try gpa.dupe(u8, "0123456789abcdef0123456789abcdef01234567"),
        .sha256 = try gpa.dupe(u8, manifest.TREE_DIGEST_PREFIX ++ sha),
        .edges = edges,
    });

    {
        var base_resolver: GraphResolver = .{
            .allocator = gpa,
            .io = io,
            .root_manifest = &root_m,
            .active_endpoint = "metal",
            .options = .{ .target_triple = .{ .backend = "metal", .os = "macos", .arch = "arm64" } },
            .snapshot = try snap.clone(gpa),
            .walk_filter = &.{"other_dep"},
            .update_filter = &.{},
            .walk_lock = manifest.Lockfile.init(gpa),
        };
        defer base_resolver.deinit();
        try GraphResolver.retainOthers(&base_resolver);
    }

    const runs = try qsgate.run(struct {
        fn call(a: Allocator, io_arg: std.Io, m: *const manifest.Manifest, src_snap: *const manifest.Lockfile) !void {
            var resolver: GraphResolver = .{
                .allocator = a,
                .io = io_arg,
                .root_manifest = m,
                .active_endpoint = "metal",
                .options = .{ .target_triple = .{ .backend = "metal", .os = "macos", .arch = "arm64" } },
                .snapshot = try src_snap.clone(a),
                .walk_filter = &.{"other_dep"},
                .update_filter = &.{},
                .walk_lock = manifest.Lockfile.init(a),
            };
            defer resolver.deinit();
            try GraphResolver.retainOthers(&resolver);
        }
    }.call, .{ io, &root_m, &snap });
    try std.testing.expect(runs >= 2);
}

test "error-path: GraphResolver.appendUniqueCommitList" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    {
        var base_list: CommitList = .empty;
        defer freeCommitList(gpa, &base_list);
        try GraphResolver.appendUniqueCommitList(gpa, &base_list, "0123456789ABCDEF0123456789ABCDEF01234567");
        try GraphResolver.appendUniqueCommitList(gpa, &base_list, "fedcba9876543210fedcba9876543210fedcba98");
        try std.testing.expectEqual(@as(usize, 2), base_list.items.len);
    }
    const runs = try qsgate.run(struct {
        fn call(a: Allocator) !void {
            var list: CommitList = .empty;
            defer freeCommitList(a, &list);
            try GraphResolver.appendUniqueCommitList(a, &list, "0123456789ABCDEF0123456789ABCDEF01234567");
            try GraphResolver.appendUniqueCommitList(a, &list, "fedcba9876543210fedcba9876543210fedcba98");
        }
    }.call, .{});
    try std.testing.expect(runs >= 2);
}

test "error-path: insertTrustedPath" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    {
        var base: std.StringHashMapUnmanaged(void) = .empty;
        defer {
            var it = base.keyIterator();
            while (it.next()) |kp| gpa.free(kp.*);
            base.deinit(gpa);
        }
        try insertTrustedPath(gpa, &base, "/store/backends/liba.dylib");
        try insertTrustedPath(gpa, &base, "/store/backends/libb.dylib");
        try std.testing.expectEqual(@as(usize, 2), base.count());
    }
    const runs = try qsgate.run(struct {
        fn call(a: Allocator) !void {
            var trusted: std.StringHashMapUnmanaged(void) = .empty;
            defer {
                var it = trusted.keyIterator();
                while (it.next()) |kp| a.free(kp.*);
                trusted.deinit(a);
            }
            var stack_buf1: [32]u8 = undefined;
            const p1 = std.fmt.bufPrint(&stack_buf1, "/store/backends/liba.dylib", .{}) catch unreachable;
            var stack_buf2: [32]u8 = undefined;
            const p2 = std.fmt.bufPrint(&stack_buf2, "/store/backends/libb.dylib", .{}) catch unreachable;
            try insertTrustedPath(a, &trusted, p1);
            try insertTrustedPath(a, &trusted, p2);
        }
    }.call, .{});
    try std.testing.expect(runs >= 2);
}

test "#962: fetcher visitDep lock_ent.name replacement is OOM-safe (uncached and cached)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.createDirPath(io, "src_pkg");
    try tmp.dir.writeFile(io, .{ .sub_path = "src_pkg/data.txt", .data = "hello\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "src_pkg/LICENSE", .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n" });

    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(tmp_abs);
    const pkg_path = try std.fmt.allocPrint(gpa, "{s}/src_pkg", .{tmp_abs});
    defer gpa.free(pkg_path);
    const store_root = try std.fmt.allocPrint(gpa, "{s}/store", .{tmp_abs});
    defer gpa.free(store_root);

    const m_yaml = try std.fmt.allocPrint(gpa,
        \\package:
        \\  name: app
        \\  version: 0.1.0
        \\libs:
        \\  pkg_a:
        \\    source: path
        \\    path: {s}
        \\
    , .{pkg_path});
    defer gpa.free(m_yaml);
    var root_m = try manifest.Manifest.parseFromYaml(gpa, m_yaml);
    defer root_m.deinit();

    const Helpers = struct {
        fn call(a: Allocator, io_arg: std.Io, m: *const manifest.Manifest, sroot: []const u8) !void {
            var resolver: GraphResolver = .{
                .allocator = a,
                .io = io_arg,
                .root_manifest = m,
                .active_endpoint = "cpu",
                .options = .{
                    .allow_resolution = true,
                    .store_root = sroot,
                    .run_builds = false,
                    .target_triple = .{ .backend = "cpu", .os = "linux", .arch = "x86_64" },
                },
                .snapshot = manifest.Lockfile.init(a),
                .walk_filter = &.{},
                .update_filter = &.{},
                .walk_lock = manifest.Lockfile.init(a),
            };
            defer resolver.deinit();
            const dep = &m.deps.items[0];
            // First visit hits the uncached staged_cache branch.
            resolver.visitDep(dep, "root:app", ROOT_SLOT_KEY, false, false, null) catch |err| switch (err) {
                FetchError.OutOfMemory => return error.OutOfMemory,
                else => return err,
            };
            // Reset per-walk state while keeping staged_cache, then revisit to hit the cached branch.
            resolver.clearWalkState();
            resolver.visitDep(dep, "root:app", ROOT_SLOT_KEY, false, false, null) catch |err| switch (err) {
                FetchError.OutOfMemory => return error.OutOfMemory,
                else => return err,
            };
        }
    };

    // Measure total allocations in a clean baseline run, then fail every single
    // allocation index (even if an inner helper remaps OOM to MissingSourceField/IoFailed)
    // so both the uncached and cached `lock_ent.name` replacement points are always reached.
    var probe_fa = std.testing.FailingAllocator.init(gpa, .{});
    try Helpers.call(probe_fa.allocator(), io, &root_m, store_root);
    const total_allocs = probe_fa.alloc_index;
    try std.testing.expect(total_allocs > 0);

    for (0..total_allocs) |fail_idx| {
        var fa = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_idx });
        Helpers.call(fa.allocator(), io, &root_m, store_root) catch {};
        try std.testing.expectEqual(fa.allocated_bytes, fa.freed_bytes);
    }
}

test "#962: fetcher GraphResolver.execute restart_commits, tier_a swap, and seen_vectors are OOM-safe" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const cwd = std.Io.Dir.cwd();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(tmp_abs);

    const repo_url = "https://example.invalid/repo_c.git";
    const c1 = "1111111111111111111111111111111111111111";
    const c2 = "2222222222222222222222222222222222222222";

    try tmp.dir.createDirPath(io, "dep_b");
    try tmp.dir.writeFile(io, .{
        .sub_path = "dep_b/quickpack.yaml",
        .data =
        \\package:
        \\  name: dep_b
        \\  version: 0.1.0
        \\  license: MIT
        \\kernels:
        \\  pkg_c:
        \\    source: git
        \\    url: https://example.invalid/repo_c.git
        \\    version: "=1.0.0"
        \\
        ,
    });

    // Root requires singleton kernel `pkg_c >=1.0.0` directly AND `dep_b` (which transitively requires
    // `pkg_c =1.0.0`). Because `pkg_c` is resolved before `dep_b/quickpack.yaml` is opened, Walk 1
    // picks v1.1.0 (C2), hits a singleton conflict when draining `dep_b`, then triggers Step 4
    // (`restart_commits`) + Step 5 (`tier_a` swap and `seen_vectors`), and Walk 2 converges on C1.
    const m_yaml = try std.fmt.allocPrint(gpa,
        \\package:
        \\  name: app
        \\  version: 0.1.0
        \\kernels:
        \\  pkg_c:
        \\    source: git
        \\    url: https://example.invalid/repo_c.git
        \\    version: ">=1.0.0"
        \\libs:
        \\  dep_b:
        \\    source: path
        \\    path: {s}/dep_b
        \\
    , .{tmp_abs});
    defer gpa.free(m_yaml);
    var root_m = try manifest.Manifest.parseFromYaml(gpa, m_yaml);
    defer root_m.deinit();

    // Compute slot keys for pkg_c at C1 and C2 and pre-create cached slot trees (no git subprocesses).
    const base_c = try manifest.baseIdentitySha256(gpa, &root_m.deps.items[0]);
    defer gpa.free(base_c);
    const sk1_arr = std.fmt.bytesToHex(manifest.slotKeyDigest(base_c, c1), .lower);
    const sk2_arr = std.fmt.bytesToHex(manifest.slotKeyDigest(base_c, c2), .lower);

    const ls_remote = try std.fmt.allocPrint(gpa, "{s}\trefs/tags/v1.0.0\n{s}\trefs/tags/v1.1.0\n", .{ c1, c2 });
    defer gpa.free(ls_remote);

    const Fixture = struct {
        io: std.Io,
        tmp_abs: []const u8,
        m: *const manifest.Manifest,
        repo_url: []const u8,
        ls_remote: []const u8,
        base_c: []const u8,
        c1: []const u8,
        c2: []const u8,
        sk1: []const u8,
        sk2: []const u8,
    };
    const fx: Fixture = .{
        .io = io,
        .tmp_abs = tmp_abs,
        .m = &root_m,
        .repo_url = repo_url,
        .ls_remote = ls_remote,
        .base_c = base_c,
        .c1 = c1,
        .c2 = c2,
        .sk1 = &sk1_arr,
        .sk2 = &sk2_arr,
    };

    const Helpers = struct {
        fn seedCachedSlot(
            a: Allocator,
            io_arg: std.Io,
            cache_root: []const u8,
            resolver: *GraphResolver,
            sk_hex: []const u8,
            base_id: []const u8,
            commit_sha: []const u8,
            url: []const u8,
        ) !void {
            const pkg_dir = try std.fmt.allocPrint(a, "{s}/kernels/{s}", .{ cache_root, sk_hex });
            defer a.free(pkg_dir);
            std.Io.Dir.cwd().createDirPath(io_arg, pkg_dir) catch return error.OutOfMemory;
            const file_path = try std.fmt.allocPrint(a, "{s}/data.txt", .{pkg_dir});
            defer a.free(file_path);
            std.Io.Dir.cwd().writeFile(io_arg, .{ .sub_path = file_path, .data = "pkg-c\n" }) catch return error.OutOfMemory;

            const dummy_sha = manifest.TREE_DIGEST_PREFIX ++ "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
            var ent: manifest.LockEntry = blk_e: {
                const name_d = try a.dupe(u8, sk_hex);
                errdefer a.free(name_d);
                const res_d = try std.fmt.allocPrint(a, "git+{s}@{s}", .{ url, commit_sha });
                errdefer a.free(res_d);
                const base_d = try a.dupe(u8, base_id);
                errdefer a.free(base_d);
                const com_d = try a.dupe(u8, commit_sha);
                errdefer a.free(com_d);
                const sha_d = try a.dupe(u8, dummy_sha);
                break :blk_e .{
                    .name = name_d,
                    .kind = .kernel,
                    .source = .git,
                    .resolved = res_d,
                    .base_identity_sha256 = base_d,
                    .commit = com_d,
                    .sha256 = sha_d,
                };
            };
            errdefer ent.deinit(a);
            try resolver.staged_cache.ensureUnusedCapacity(a, 1);
            const ck = try a.dupe(u8, sk_hex);
            resolver.staged_cache.putAssumeCapacity(ck, .{ .entry = ent });
        }

        fn call(a: Allocator, f: Fixture) !void {
            const store_root = try std.fmt.allocPrint(a, "{s}/exec_store", .{f.tmp_abs});
            defer a.free(store_root);
            std.Io.Dir.cwd().deleteTree(f.io, store_root) catch {};

            const cache_root = try std.fmt.allocPrint(a, "{s}/exec_cache", .{f.tmp_abs});
            defer a.free(cache_root);
            std.Io.Dir.cwd().deleteTree(f.io, cache_root) catch {};
            std.Io.Dir.cwd().createDirPath(f.io, cache_root) catch return error.OutOfMemory;

            var resolver: GraphResolver = .{
                .allocator = a,
                .io = f.io,
                .root_manifest = f.m,
                .active_endpoint = "cpu",
                .options = .{
                    .allow_resolution = true,
                    .store_root = store_root,
                    .run_builds = false,
                    .target_triple = .{ .backend = "cpu", .os = "linux", .arch = "x86_64" },
                },
                .snapshot = manifest.Lockfile.init(a),
                .walk_filter = &.{},
                .update_filter = &.{},
                .walk_lock = manifest.Lockfile.init(a),
            };
            defer resolver.deinit();

            resolver.staged_cache_root = try a.dupe(u8, cache_root);

            // Seed git ls-remote listing so no git subprocess is spawned.
            {
                try resolver.owned_git_listings.entries.ensureUnusedCapacity(a, 1);
                const url_k = try a.dupe(u8, f.repo_url);
                errdefer a.free(url_k);
                const ls_v = try a.dupe(u8, f.ls_remote);
                resolver.owned_git_listings.entries.putAssumeCapacity(url_k, ls_v);
            }

            // Seed cached slots for both C1 (v1.0.0) and C2 (v1.1.0).
            try seedCachedSlot(a, f.io, cache_root, &resolver, f.sk1, f.base_c, f.c1, f.repo_url);
            try seedCachedSlot(a, f.io, cache_root, &resolver, f.sk2, f.base_c, f.c2, f.repo_url);

            // Pre-fill `seen_vectors` to len=7 / exact cap=8 so the initial vector fills slot 8
            // and the Step 5 `seen_vectors.append(next_vec)` after `tier_a` swap forces a growth
            // allocation (catching both `next_vec` leaks and `tier_a` swap double-frees).
            try resolver.seen_vectors.ensureTotalCapacityPrecise(a, 8);
            for (0..7) |i| {
                const sentinel = try std.fmt.allocPrint(a, "seen-{d}", .{i});
                resolver.seen_vectors.appendAssumeCapacity(sentinel);
            }

            var out_lock = manifest.Lockfile.init(a);
            defer out_lock.deinit();
            _ = resolver.execute(&out_lock) catch |err| switch (err) {
                FetchError.OutOfMemory => return error.OutOfMemory,
                else => return err,
            };
            // Must have backtracked via Step 4 singleton restart and converged on C1.
            try std.testing.expectEqual(@as(usize, 1), resolver.restart_commits.count());
            try std.testing.expect(resolver.seen_vectors.items.len >= 9);
            const picked = out_lock.findEntry("pkg_c") orelse return error.TestUnexpectedResult;
            try std.testing.expectEqualStrings(f.c1, picked.commit.?);
        }

        fn callInitialSeenVector(a: Allocator, f: Fixture, empty_m: *const manifest.Manifest) !void {
            const store_root = try std.fmt.allocPrint(a, "{s}/init_seen_store", .{f.tmp_abs});
            defer a.free(store_root);
            var resolver: GraphResolver = .{
                .allocator = a,
                .io = f.io,
                .root_manifest = empty_m,
                .active_endpoint = "cpu",
                .options = .{
                    .allow_resolution = true,
                    .store_root = store_root,
                    .run_builds = false,
                    .target_triple = .{ .backend = "cpu", .os = "linux", .arch = "x86_64" },
                },
                .snapshot = manifest.Lockfile.init(a),
                .walk_filter = &.{},
                .update_filter = &.{},
                .walk_lock = manifest.Lockfile.init(a),
            };
            defer resolver.deinit();
            // Seed a non-empty `tier_a` with empty `seen_vectors` so the initial
            // `serializeCommitMapAlloc` + `seen_vectors.append` both allocate.
            try addUniqueCommit(a, &resolver.tier_a, f.base_c, f.c1);
            var out_lock = manifest.Lockfile.init(a);
            defer out_lock.deinit();
            _ = resolver.execute(&out_lock) catch |err| switch (err) {
                FetchError.OutOfMemory => return error.OutOfMemory,
                else => return err,
            };
        }
    };

    var empty_m = try manifest.Manifest.parseFromYaml(gpa, "package:\n  name: empty\n  version: 0.1.0\n");
    defer empty_m.deinit();
    try std.testing.checkAllAllocationFailures(gpa, Helpers.callInitialSeenVector, .{ fx, &empty_m });

    var probe_fa = std.testing.FailingAllocator.init(gpa, .{});
    try Helpers.call(probe_fa.allocator(), fx);
    const total_allocs = probe_fa.alloc_index;
    try std.testing.expect(total_allocs > 0);
    for (0..total_allocs) |fail_idx| {
        var fa = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_idx });
        Helpers.call(fa.allocator(), fx) catch {};
        try std.testing.expectEqual(fa.allocated_bytes, fa.freed_bytes);
    }

    // Deny every remap so ArrayList growth falls back to `alloc`, then fail each
    // allocation in turn so Step-5 `seen_vectors` growth OOM is exercised.
    var probe_nr = std.testing.FailingAllocator.init(gpa, .{ .resize_fail_index = 0 });
    try Helpers.call(probe_nr.allocator(), fx);
    try std.testing.expect(probe_nr.alloc_index > 0);
    for (0..probe_nr.alloc_index) |fail_idx| {
        var fa = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_idx, .resize_fail_index = 0 });
        Helpers.call(fa.allocator(), fx) catch {};
        try std.testing.expectEqual(fa.allocated_bytes, fa.freed_bytes);
    }
    _ = cwd;
}

test "#2023: a singleton restart chooses among the released tags that bindEdge chooses among" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(tmp_abs);
    try tmp.dir.createDirPath(io, "dep_b");

    const commits = [_][]const u8{
        "1111111111111111111111111111111111111111",
        "5555555555555555555555555555555555555555",
        "9999999999999999999999999999999999999999",
    };
    const digest = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const url = "https://github.com/o/r.git";
    // The project is locked to 1.0.0, and dep_b now wants 1.5.0 or later. 1.9.0 has a tag but no release.
    const Case = struct { subdir: ?[]const u8, prefix: []const u8 };
    var failed: usize = 0;
    for ([_]Case{
        .{ .subdir = null, .prefix = "" },
        // The tags have a prefix that only the source archive in the release connects to the package.
        .{ .subdir = "packages/pkg_c", .prefix = "custom-" },
    }) |case| {
        const subdir_line = if (case.subdir) |s| try std.fmt.allocPrint(gpa, "    subdir: {s}\n", .{s}) else try gpa.dupe(u8, "");
        defer gpa.free(subdir_line);
        const dep_yaml = try std.fmt.allocPrint(gpa,
            \\package:
            \\  name: dep_b
            \\  version: 0.1.0
            \\  license: MIT
            \\kernels:
            \\  pkg_c:
            \\    source: github
            \\    repo: o/r
            \\    version: ">=1.5.0"
            \\{s}
        , .{subdir_line});
        defer gpa.free(dep_yaml);
        try tmp.dir.writeFile(io, .{ .sub_path = "dep_b/quickpack.yaml", .data = dep_yaml });
        const root_yaml = try std.fmt.allocPrint(gpa,
            \\package:
            \\  name: app
            \\  version: 0.1.0
            \\kernels:
            \\  pkg_c:
            \\    source: github
            \\    repo: o/r
            \\    version: ">=1.0.0"
            \\{s}libs:
            \\  dep_b:
            \\    source: path
            \\    path: {s}/dep_b
            \\
        , .{ subdir_line, tmp_abs });
        defer gpa.free(root_yaml);
        var root_m = try manifest.Manifest.parseFromYaml(gpa, root_yaml);
        defer root_m.deinit();
        const base_id = try manifest.baseIdentitySha256(gpa, &root_m.deps.items[0]);
        defer gpa.free(base_id);

        const listing = try std.fmt.allocPrint(gpa, "{s}\trefs/tags/{s}v1.0.0\n{s}\trefs/tags/{s}v1.5.0\n{s}\trefs/tags/{s}v1.9.0\n", .{
            commits[0], case.prefix, commits[1], case.prefix, commits[2], case.prefix,
        });
        defer gpa.free(listing);
        const releases = try std.fmt.allocPrint(gpa,
            \\[{{"tag_name": "{s}v1.0.0", "draft": false, "prerelease": false, "assets": [
            \\   {{"name": "pkg_c-1.0.0-source.tar.gz", "browser_download_url": "http://127.0.0.1:1/a"}}]}},
            \\ {{"tag_name": "{s}v1.5.0", "draft": false, "prerelease": false, "assets": [
            \\   {{"name": "pkg_c-1.5.0-source.tar.gz", "browser_download_url": "http://127.0.0.1:1/b"}}]}}]
        , .{ case.prefix, case.prefix });
        defer gpa.free(releases);
        const tag_100 = try std.fmt.allocPrint(gpa, "{s}v1.0.0", .{case.prefix});
        defer gpa.free(tag_100);
        const tag_150 = try std.fmt.allocPrint(gpa, "{s}v1.5.0", .{case.prefix});
        defer gpa.free(tag_150);

        const Run = struct {
            io: std.Io,
            tmp_abs: []const u8,
            m: *const manifest.Manifest,
            base_id: []const u8,
            subdir: ?[]const u8,
            commits: []const []const u8,
            listing: []const u8,
            releases: []const u8,
            tag_100: []const u8,
            tag_150: []const u8,

            fn entryAlloc(f: @This(), a: Allocator, name: []const u8, commit: []const u8) !manifest.LockEntry {
                const name_d = try a.dupe(u8, name);
                errdefer a.free(name_d);
                const resolved = try a.dupe(u8, "git+" ++ url);
                errdefer a.free(resolved);
                const base_d = try a.dupe(u8, f.base_id);
                errdefer a.free(base_d);
                const commit_d = try a.dupe(u8, commit);
                errdefer a.free(commit_d);
                const subdir_d = if (f.subdir) |s| try a.dupe(u8, s) else null;
                errdefer if (subdir_d) |s| a.free(s);
                return .{
                    .name = name_d,
                    .kind = .kernel,
                    .source = .github,
                    .resolved = resolved,
                    .subdir = subdir_d,
                    .base_identity_sha256 = base_d,
                    .commit = commit_d,
                    .sha256 = try a.dupe(u8, manifest.TREE_DIGEST_PREFIX ++ digest),
                };
            }

            fn call(f: @This(), a: Allocator) !void {
                const store_root = try std.fmt.allocPrint(a, "{s}/store", .{f.tmp_abs});
                defer a.free(store_root);
                const cache_root = try std.fmt.allocPrint(a, "{s}/cache", .{f.tmp_abs});
                defer a.free(cache_root);
                const cwd = std.Io.Dir.cwd();
                cwd.deleteTree(f.io, store_root) catch {};
                cwd.deleteTree(f.io, cache_root) catch {};
                try cwd.createDirPath(f.io, cache_root);

                var resolver: GraphResolver = .{
                    .allocator = a,
                    .io = f.io,
                    .root_manifest = f.m,
                    .active_endpoint = "cpu",
                    .options = .{
                        .allow_resolution = true,
                        .store_root = store_root,
                        .run_builds = false,
                        .publishers = &.{ .host = .{}, .load_error = null },
                        .target_triple = .{ .backend = "cpu", .os = "linux", .arch = "x86_64" },
                    },
                    .snapshot = manifest.Lockfile.init(a),
                    .walk_filter = &.{},
                    .update_filter = &.{},
                    .walk_lock = manifest.Lockfile.init(a),
                };
                defer resolver.deinit();
                resolver.staged_cache_root = try a.dupe(u8, cache_root);

                {
                    var locked = try f.entryAlloc(a, "pkg_c", f.commits[0]);
                    errdefer locked.deinit(a);
                    locked.tag = try a.dupe(u8, f.tag_100);
                    locked.archive_sha256 = try a.dupe(u8, digest);
                    const from = try a.dupe(u8, "root:app");
                    errdefer a.free(from);
                    const want = try a.dupe(u8, ">=1.0.0");
                    errdefer a.free(want);
                    const tag = try a.dupe(u8, f.tag_100);
                    errdefer a.free(tag);
                    try resolver.snapshot.entries.ensureUnusedCapacity(a, 1);
                    try locked.addEdge(a, .{ .from = from, .want = want, .tag = tag });
                    resolver.snapshot.entries.appendAssumeCapacity(locked);
                }
                {
                    try resolver.owned_git_listings.entries.ensureUnusedCapacity(a, 1);
                    const key = try a.dupe(u8, url);
                    errdefer a.free(key);
                    resolver.owned_git_listings.entries.putAssumeCapacity(key, try a.dupe(u8, f.listing));
                }
                {
                    const rels = try release_fetch.parsePublicReleasesJsonAlloc(a, f.releases);
                    errdefer release_fetch.freePublicReleases(a, rels);
                    try resolver.owned_release_listings.entries.ensureUnusedCapacity(a, 1);
                    const api = (try release_fetch.resolveGithubApiBase(null)).?;
                    const key = try std.fmt.allocPrint(a, "{s}\x00o/r", .{api});
                    resolver.owned_release_listings.entries.putAssumeCapacity(key, .{ .releases = rels });
                }
                for (f.commits) |commit| {
                    const key_hex = std.fmt.bytesToHex(manifest.slotKeyDigest(f.base_id, commit), .lower);
                    const dir = try std.fmt.allocPrint(a, "{s}/kernels/{s}", .{ cache_root, &key_hex });
                    defer a.free(dir);
                    try cwd.createDirPath(f.io, dir);
                    const file = try std.fmt.allocPrint(a, "{s}/data.txt", .{dir});
                    defer a.free(file);
                    try cwd.writeFile(f.io, .{ .sub_path = file, .data = "pkg-c\n" });
                    var entry = try f.entryAlloc(a, &key_hex, commit);
                    errdefer entry.deinit(a);
                    try resolver.staged_cache.ensureUnusedCapacity(a, 1);
                    const key = try a.dupe(u8, &key_hex);
                    resolver.staged_cache.putAssumeCapacity(key, .{ .entry = entry });
                }

                var out_lock = manifest.Lockfile.init(a);
                defer out_lock.deinit();
                _ = try resolver.execute(&out_lock);

                var slots: usize = 0;
                for (out_lock.entries.items) |*e| {
                    if (e.kind != .kernel) continue;
                    slots += 1;
                    try std.testing.expectEqualStrings(f.commits[1], e.commit.?);
                    try std.testing.expectEqual(@as(usize, 2), e.edges.items.len);
                    for (e.edges.items) |ed| try std.testing.expectEqualStrings(f.tag_150, ed.tag.?);
                }
                try std.testing.expectEqual(@as(usize, 1), slots);
            }
        };
        const run: Run = .{
            .io = io,
            .tmp_abs = tmp_abs,
            .m = &root_m,
            .base_id = base_id,
            .subdir = case.subdir,
            .commits = &commits,
            .listing = listing,
            .releases = releases,
            .tag_100 = tag_100,
            .tag_150 = tag_150,
        };
        run.call(gpa) catch |err| {
            std.debug.print("case with the tag prefix '{s}': {s}\n", .{ case.prefix, @errorName(err) });
            failed += 1;
            continue;
        };

        // Out of memory at any point: nothing leaks, no other version is chosen, and it is never reported as a conflict.
        var probe = std.testing.FailingAllocator.init(gpa, .{});
        try run.call(probe.allocator());
        for (0..probe.alloc_index) |fail_idx| {
            var fa = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_idx });
            run.call(fa.allocator()) catch |err| switch (err) {
                error.TestExpectedEqual, FetchError.DependencyVersionConflict => return err,
                else => {},
            };
            try std.testing.expectEqual(fa.allocated_bytes, fa.freed_bytes);
        }
    }
    try std.testing.expectEqual(@as(usize, 0), failed);
}

test "error-path: fitsOldQuickpack" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn runCheck(a: Allocator) !void {
            const listing =
                "1111111111111111111111111111111111111111\trefs/tags/qpk-v0.6.0\n" ++
                "2222222222222222222222222222222222222222\trefs/tags/qpk-v0.8.0\n";
            var dep: manifest.DepSpec = .{
                .name = @constCast("quickpack"),
                .source = .github,
                .repo = @constCast("quicksilver-ai/quicksilver"),
                .subdir = @constCast("packages/quickpack"),
            };
            for ([_]struct { []const u8, bool }{
                .{ "^0.6.0", true },
                // A version that is not there, and one that has a tag but no release.
                .{ "^0.7.0", false },
                .{ "^0.8.0", false },
            }) |row| {
                try std.testing.expectEqual(row[1], try fitsOldQuickpack(a, &dep, listing, row[0]));
            }
            dep.subdir = @constCast("packages/quickserve");
            try std.testing.expect(!try fitsOldQuickpack(a, &dep, listing, "^0.6.0"));
        }
    }.runCheck, .{});
    try std.testing.expect(runs >= 2);
}

test "error-path: CandidateTags.newerThanAlloc" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn runCheck(a: Allocator) !void {
            var names: [1][]const u8 = undefined;
            var all: CandidateTags = .{
                .listing = "1111111111111111111111111111111111111111\trefs/tags/qsrv-v0.1.4\n" ++
                    "2222222222222222222222222222222222222222\trefs/tags/qsrv-v0.2.0\n",
                .scopes = .initBuffer(&names),
                .allow_unscoped = false,
            };
            all.scopes.appendAssumeCapacity("qsrv");
            const newer = (try all.newerThanAlloc(a, "0.1.4")) orelse return error.TestUnexpectedResult;
            defer a.free(newer);
            try std.testing.expectEqualStrings("0.2.0", newer);
            try std.testing.expectEqual(null, try all.newerThanAlloc(a, "0.2.0"));
        }
    }.runCheck, .{});
    try std.testing.expect(runs >= 2);
}

test "error-path: candidateTagsAlloc, CandidateTags.select" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn runCheck(a: Allocator, io: std.Io) !void {
            var git: GitListingCache = .{};
            defer git.deinit(a);
            var releases: release_fetch.ReleaseListingCache = .{};
            defer releases.deinit(a);
            const url = "https://github.com/o/r.git";
            {
                const key = try a.dupe(u8, url);
                errdefer a.free(key);
                const listing = try a.dupe(u8, "1111111111111111111111111111111111111111\trefs/tags/x-v1.0.0\n" ++
                    "2222222222222222222222222222222222222222\trefs/tags/x-v1.1.0\n" ++
                    "3333333333333333333333333333333333333333\trefs/tags/quicksilver-core-v0.1.0\n");
                errdefer a.free(listing);
                try git.entries.put(a, key, listing);
            }
            {
                const rels = try release_fetch.parsePublicReleasesJsonAlloc(a,
                    \\[{"tag_name": "x-v1.0.0", "draft": false, "prerelease": false, "assets": [
                    \\  {"name": "p-1.0.0-source.tar.gz", "browser_download_url": "http://127.0.0.1:1/a"}]}]
                );
                errdefer release_fetch.freePublicReleases(a, rels);
                const api = (try release_fetch.resolveGithubApiBase(null)).?;
                const key = try std.fmt.allocPrint(a, "{s}\x00o/r", .{api});
                errdefer a.free(key);
                try releases.entries.put(a, key, .{ .releases = rels });
            }
            const nobody: release_fetch.KnownPublishers = .{ .host = .{}, .load_error = null };
            var src: TagSource = .{ .source = .github, .name = "p", .subdir = "packages/p", .repo = "o/r", .git_url = url };
            {
                var tags = try candidateTagsAlloc(a, io, src, &nobody, &git, &releases, null, .{});
                defer tags.deinit(a);
                var match = (try tags.select(a, &.{"^1.0.0"}, null, &.{})) orelse return error.TestUnexpectedResult;
                defer match.deinit(a);
                try std.testing.expectEqualStrings("x-v1.0.0", match.tag);
                if (tags.select(a, &.{"no range"}, null, &.{})) |_| {
                    return error.TestUnexpectedResult;
                } else |err| switch (err) {
                    FetchError.OutOfMemory => return err,
                    else => try std.testing.expectEqual(FetchError.InvalidVersion, err),
                }
            }
            // The releases of a plain git URL count only for a known publisher; else nothing names the prefix.
            src.source = .git;
            {
                var tags = try candidateTagsAlloc(a, io, src, &nobody, &git, &releases, null, .{});
                defer tags.deinit(a);
                try std.testing.expect(try tags.select(a, &.{"^1.0.0"}, null, &.{}) == null);
            }
            // The folder src does not name the package in it, so only the package's own name finds its tag.
            for ([_]struct { []const u8, bool }{ .{ "quicksilver-core", true }, .{ "quicksilver", false } }) |row| {
                const core: TagSource = .{ .source = .git, .name = row[0], .subdir = "src", .repo = "o/r", .git_url = url };
                var tags = try candidateTagsAlloc(a, io, core, &nobody, &git, &releases, null, .{});
                defer tags.deinit(a);
                var match = try tags.select(a, &.{"^0.1.0"}, null, &.{});
                defer if (match) |*m| m.deinit(a);
                try std.testing.expectEqual(row[1], match != null);
            }
            const known: release_fetch.KnownPublishers = .{
                .host = .{ .trust_publishers = &.{.{ .owner = @constCast("o"), .fingerprint = @constCast("x") }} },
                .load_error = null,
            };
            var tags = try candidateTagsAlloc(a, io, src, &known, &git, &releases, null, .{});
            defer tags.deinit(a);
            var match = (try tags.select(a, &.{"^1.0.0"}, null, &.{})) orelse return error.TestUnexpectedResult;
            defer match.deinit(a);
            try std.testing.expectEqualStrings("x-v1.0.0", match.tag);
        }
    }.runCheck, .{std.testing.io});
    try std.testing.expect(runs >= 2);
}

test "error-path: collectKindWiringMap, runtimeLibrariesEntries" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const target_os: []const u8 = "linux";
    const suffix = try manifest.dynamicLibSuffixForOs(target_os);
    const lib_a = try std.fmt.allocPrint(gpa, "libalpha{s}", .{suffix});
    defer gpa.free(lib_a);
    const lib_b = try std.fmt.allocPrint(gpa, "libbeta{s}", .{suffix});
    defer gpa.free(lib_b);

    try tmp.dir.createDirPath(io, "store/backends/pkg_a");
    try tmp.dir.createDirPath(io, "store/backends/pkg_b");
    const path_a = try std.fmt.allocPrint(gpa, "store/backends/pkg_a/{s}", .{lib_a});
    defer gpa.free(path_a);
    const path_b = try std.fmt.allocPrint(gpa, "store/backends/pkg_b/{s}", .{lib_b});
    defer gpa.free(path_b);
    try tmp.dir.writeFile(io, .{ .sub_path = path_a, .data = "elf-a\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = path_b, .data = "elf-b\n" });

    const flat_a = try std.fmt.allocPrint(gpa, "store/backends/{s}", .{lib_a});
    defer gpa.free(flat_a);
    const flat_b = try std.fmt.allocPrint(gpa, "store/backends/{s}", .{lib_b});
    defer gpa.free(flat_b);
    try tmp.dir.writeFile(io, .{ .sub_path = flat_a, .data = "elf-a\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = flat_b, .data = "elf-b\n" });

    const store_root = try tmp.dir.realPathFileAlloc(io, "store", gpa);
    defer gpa.free(store_root);

    const dummy_sha = manifest.TREE_DIGEST_PREFIX ++ "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const entries = [_]manifest.LockEntry{
        .{
            .name = @constCast("pkg_a"),
            .kind = .backend,
            .source = .path,
            .resolved = @constCast("path:a"),
            .sha256 = @constCast(dummy_sha),
        },
        .{
            .name = @constCast("pkg_b"),
            .kind = .backend,
            .source = .path,
            .resolved = @constCast("path:b"),
            .sha256 = @constCast(dummy_sha),
        },
    };

    var opened_st = try store.Store.openRoot(gpa, store_root);
    defer opened_st.deinit(gpa);
    const st = &opened_st.ok;

    {
        var base_wiring = try collectKindWiringMap(gpa, st, &entries, .backend, suffix, null);
        defer base_wiring.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 2), base_wiring.expected.count());
        try runtimeLibrariesEntries(gpa, store_root, &entries, target_os, null, null);
    }

    const runs_direct = try qsgate.run(struct {
        fn callDirect(a: Allocator, store_h: *const store.Store, ents: []const manifest.LockEntry, sfx: []const u8) !void {
            const fd_before = testProbeLowestFd();
            defer {
                const fd_after = testProbeLowestFd();
                if (fd_after != fd_before) {
                    @panic("collectKindWiringMap leaked a package Dir fd on OOM");
                }
            }
            var wiring = try collectKindWiringMap(a, store_h, ents, .backend, sfx, null);
            defer wiring.deinit(a);
            try std.testing.expectEqual(@as(usize, 2), wiring.expected.count());
        }
    }.callDirect, .{ st, &entries, suffix });
    try std.testing.expect(runs_direct >= 2);

    const runs_entries = try qsgate.run(struct {
        fn callEntries(a: Allocator, sroot: []const u8, ents: []const manifest.LockEntry, tos: []const u8) !void {
            const fd_before = testProbeLowestFd();
            defer {
                const fd_after = testProbeLowestFd();
                if (fd_after != fd_before) {
                    @panic("runtimeLibrariesEntries leaked a package Dir fd on OOM");
                }
            }
            try runtimeLibrariesEntries(a, sroot, ents, tos, null, null);
        }
    }.callEntries, .{ store_root, &entries, target_os });
    try std.testing.expect(runs_entries >= 2);
}

test "#962: fetcher installManifestDeps working_lock seed loops are OOM-safe" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const store_root = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/store", .{&tmp.sub_path});
    defer gpa.free(store_root);

    var root_m = try manifest.Manifest.parseFromYaml(gpa, "package:\n  name: app\n  version: 0.1.0\n");
    defer root_m.deinit();

    const sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const base_id = manifest.BASE_INPUTS_PREFIX ++ sha;
    const v3_yaml =
        \\version: 3
        \\resolution: null
        \\packages:
        \\  pkg_a:
        \\    kind: libs
        \\    source: path
        \\    resolved: path:a
        \\    base_identity_sha256: "
    ++ base_id ++
        \\"
        \\    install_path: .quickpack/libs/pkg_a
        \\    sha256: "sha256-tree-v2:
    ++ sha ++
        \\"
        \\    edges:
        \\      - from: "root:app"
        \\        want: head
        \\  pkg_b:
        \\    kind: libs
        \\    source: path
        \\    resolved: path:b
        \\    base_identity_sha256: "
    ++ base_id ++
        \\"
        \\    install_path: .quickpack/libs/pkg_b
        \\    sha256: "sha256-tree-v2:
    ++ sha ++
        \\"
        \\    edges:
        \\      - from: "root:app"
        \\        want: head
        \\
    ;
    var lf_v3 = try lock_reader.parseBytes(gpa, v3_yaml, lock_reader.policyFor(.lock, null));
    defer lf_v3.deinit();

    const os_str = "linux";
    const arch_str = "x86_64";
    const v4_yaml = try std.fmt.allocPrint(gpa,
        \\version: 4
        \\sections:
        \\  cpu/{s}/{s}:
        \\    backend: cpu
        \\    os: {s}
        \\    arch: {s}
        \\    resolution: null
        \\    packages:
        \\      pkg_a:
        \\        kind: libs
        \\        source: path
        \\        resolved: path:a
        \\        base_identity_sha256: "{s}"
        \\        install_path: .quickpack/libs/pkg_a
        \\        sha256: "sha256-tree-v2:{s}"
        \\        edges:
        \\          - from: "root:app"
        \\            want: head
        \\      pkg_b:
        \\        kind: libs
        \\        source: path
        \\        resolved: path:b
        \\        base_identity_sha256: "{s}"
        \\        install_path: .quickpack/libs/pkg_b
        \\        sha256: "sha256-tree-v2:{s}"
        \\        edges:
        \\          - from: "root:app"
        \\            want: head
        \\
    , .{ os_str, arch_str, os_str, arch_str, base_id, sha, base_id, sha });
    defer gpa.free(v4_yaml);
    var lf_v4 = try lock_reader.parseBytes(gpa, v4_yaml, lock_reader.policyFor(.lock, null));
    defer lf_v4.deinit();

    const Helpers = struct {
        fn call(a: Allocator, io_arg: std.Io, m: *const manifest.Manifest, src_lf: *const manifest.Lockfile, sroot: []const u8) !void {
            var lf_copy = try src_lf.clone(a);
            defer lf_copy.deinit();
            _ = installManifestDeps(a, io_arg, m, &lf_copy, &.{}, "cpu", .{
                .store_root = sroot,
                .target_triple = .{ .backend = "cpu", .os = "linux", .arch = "x86_64" },
            }) catch |err| switch (err) {
                FetchError.OutOfMemory => return error.OutOfMemory,
                else => return err,
            };
        }
    };

    for ([_]*const manifest.Lockfile{ &lf_v3, &lf_v4 }) |src_lf| {
        var probe_fa = std.testing.FailingAllocator.init(gpa, .{});
        try Helpers.call(probe_fa.allocator(), io, &root_m, src_lf, store_root);
        const total_allocs = probe_fa.alloc_index;
        try std.testing.expect(total_allocs > 0);
        for (0..total_allocs) |fail_idx| {
            var fa = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_idx });
            Helpers.call(fa.allocator(), io, &root_m, src_lf, store_root) catch {};
            try std.testing.expectEqual(fa.allocated_bytes, fa.freed_bytes);
        }
    }
}

test "#962: fetcher installTransactional working_lock seed loops are OOM-safe" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const cwd = std.Io.Dir.cwd();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const orig_cwd = try std.process.currentPathAlloc(io, gpa);
    defer gpa.free(orig_cwd);
    const orig_cwd_z = try gpa.dupeSentinel(u8, orig_cwd, 0);
    defer gpa.free(orig_cwd_z);
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(tmp_abs);
    const tmp_abs_z = try gpa.dupeSentinel(u8, tmp_abs, 0);
    defer gpa.free(tmp_abs_z);

    try std.testing.expectEqual(@as(c_int, 0), std.c.chdir(tmp_abs_z.ptr));
    defer _ = std.c.chdir(orig_cwd_z.ptr);

    try cwd.writeFile(io, .{
        .sub_path = "quickpack.yaml",
        .data = "package:\n  name: app\n  version: 0.1.0\n",
    });
    var root_m = try manifest.Manifest.parseFromYaml(gpa, "package:\n  name: app\n  version: 0.1.0\n");
    defer root_m.deinit();

    const sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const base_id = manifest.BASE_INPUTS_PREFIX ++ sha;
    const v3_yaml =
        \\version: 3
        \\resolution: null
        \\packages:
        \\  pkg_a:
        \\    kind: libs
        \\    source: path
        \\    resolved: path:a
        \\    base_identity_sha256: "
    ++ base_id ++
        \\"
        \\    install_path: .quickpack/libs/pkg_a
        \\    sha256: "sha256-tree-v2:
    ++ sha ++
        \\"
        \\    edges:
        \\      - from: "root:app"
        \\        want: head
        \\  pkg_b:
        \\    kind: libs
        \\    source: path
        \\    resolved: path:b
        \\    base_identity_sha256: "
    ++ base_id ++
        \\"
        \\    install_path: .quickpack/libs/pkg_b
        \\    sha256: "sha256-tree-v2:
    ++ sha ++
        \\"
        \\    edges:
        \\      - from: "root:app"
        \\        want: head
        \\
    ;
    var lf_v3 = try lock_reader.parseBytes(gpa, v3_yaml, lock_reader.policyFor(.lock, null));
    defer lf_v3.deinit();

    const os_str = "linux";
    const arch_str = "x86_64";
    const v4_yaml = try std.fmt.allocPrint(gpa,
        \\version: 4
        \\sections:
        \\  cpu/{s}/{s}:
        \\    backend: cpu
        \\    os: {s}
        \\    arch: {s}
        \\    resolution: null
        \\    packages:
        \\      pkg_a:
        \\        kind: libs
        \\        source: path
        \\        resolved: path:a
        \\        base_identity_sha256: "{s}"
        \\        install_path: .quickpack/libs/pkg_a
        \\        sha256: "sha256-tree-v2:{s}"
        \\        edges:
        \\          - from: "root:app"
        \\            want: head
        \\      pkg_b:
        \\        kind: libs
        \\        source: path
        \\        resolved: path:b
        \\        base_identity_sha256: "{s}"
        \\        install_path: .quickpack/libs/pkg_b
        \\        sha256: "sha256-tree-v2:{s}"
        \\        edges:
        \\          - from: "root:app"
        \\            want: head
        \\
    , .{ os_str, arch_str, os_str, arch_str, base_id, sha, base_id, sha });
    defer gpa.free(v4_yaml);
    var lf_v4 = try lock_reader.parseBytes(gpa, v4_yaml, lock_reader.policyFor(.lock, null));
    defer lf_v4.deinit();

    const Helpers = struct {
        fn call(a: Allocator, io_arg: std.Io, m: *const manifest.Manifest, src_lf: *const manifest.Lockfile, lock_yaml: []const u8) !void {
            std.Io.Dir.cwd().deleteTree(io_arg, ".quickpack") catch {};
            std.Io.Dir.cwd().deleteTree(io_arg, ".qpk-history") catch {};
            std.Io.Dir.cwd().writeFile(io_arg, .{ .sub_path = "quickpack.lock", .data = lock_yaml }) catch return error.OutOfMemory;
            var lf_copy = try src_lf.clone(a);
            defer lf_copy.deinit();
            // expected_fingerprint stops right before durable publish (after both working_lock
            // seed loops and graph resolution) so the OOM sweep avoids hundreds of full fsyncs.
            _ = installTransactional(a, io_arg, m, &lf_copy, &.{}, "cpu", .{
                .target_triple = .{ .backend = "cpu", .os = "linux", .arch = "x86_64" },
                .expected_fingerprint = @splat(0),
                .legacy_v1 = .allow,
                .v4_policy = .rewrite,
            }) catch |err| switch (err) {
                error.FrozenResolutionMismatch => return,
                else => return err,
            };
        }
    };

    const Cases = [_]struct { lf: *const manifest.Lockfile, yaml: []const u8 }{
        .{ .lf = &lf_v3, .yaml = v3_yaml },
        .{ .lf = &lf_v4, .yaml = v4_yaml },
    };
    for (Cases) |c| {
        // Use a fresh DebugAllocator for the probe and for each fail_idx so ArenaAllocator
        // page-reuse state inside `installTransactional` cannot shift `alloc_index` between iterations.
        var probe_gpa: std.heap.DebugAllocator(.{}) = .init;
        defer std.debug.assert(probe_gpa.deinit() == .ok);
        var probe_fa = std.testing.FailingAllocator.init(probe_gpa.allocator(), .{});
        try Helpers.call(probe_fa.allocator(), io, &root_m, c.lf, c.yaml);
        const total_allocs = probe_fa.alloc_index;
        try std.testing.expect(total_allocs > 0);
        for (0..total_allocs) |fail_idx| {
            var iter_gpa: std.heap.DebugAllocator(.{}) = .init;
            var fa = std.testing.FailingAllocator.init(iter_gpa.allocator(), .{ .fail_index = fail_idx });
            Helpers.call(fa.allocator(), io, &root_m, c.lf, c.yaml) catch {};
            const check = iter_gpa.deinit();
            try std.testing.expectEqual(fa.allocated_bytes, fa.freed_bytes);
            try std.testing.expectEqual(std.heap.Check.ok, check);
        }
    }
}

/// Validates that a backend package's resolved entrypoint library filename matches the
/// single-owner runtime plugin filename rule (`backend_catalog.isBackendLibFilename`).
fn validateBackendEntrypoint(
    allocator: Allocator,
    dep: *const manifest.DepSpec,
    effective_pkg_manifest: ?*const manifest.Manifest,
    active_endpoint: []const u8,
    target_os: []const u8,
) FetchError!void {
    const suffix = try manifest.dynamicLibSuffixForOs(target_os);
    const entry = manifest.resolveDepEntrypoint(dep, effective_pkg_manifest, active_endpoint) orelse return;
    const resolved_lib = try manifest.resolveLibraryPathAlloc(allocator, entry.library, target_os);
    defer allocator.free(resolved_lib);
    const base = std.fs.path.basename(resolved_lib);
    if (!backend_catalog.isBackendLibFilename(base, suffix)) {
        std.debug.print(
            "qpk: backend package '{s}' entrypoint library '{s}' will not be loaded by the runtime\n",
            .{ dep.name, entry.library },
        );
        return FetchError.UnsupportedBackendLibrary;
    }
}

/// Validates that a backend package provides at least one runtime-loadable backend plugin
/// library (reusing `backend_catalog.isBackendLibFilename`). Helper libraries shipped
/// alongside a recognized backend plugin remain allowed and are still wired.
fn validateBackendLibraries(
    allocator: Allocator,
    install_rel: []const u8,
    dep: *const manifest.DepSpec,
    effective_pkg_manifest: ?*const manifest.Manifest,
    active_endpoint: []const u8,
    target_os: []const u8,
) FetchError!void {
    if (manifest.resolveDepEntrypoint(dep, effective_pkg_manifest, active_endpoint) != null) {
        return validateBackendEntrypoint(allocator, dep, effective_pkg_manifest, active_endpoint, target_os);
    }
    const suffix = try manifest.dynamicLibSuffixForOs(target_os);
    var pkg = store.Dir.openPath(allocator, install_rel) catch |err| return hashMapErr(err);
    defer pkg.close();
    var files = try collectFilesInDir(allocator, &pkg);
    defer {
        for (files.items) |f| allocator.free(f);
        files.deinit(allocator);
    }
    var found_any = false;
    var found_loadable = false;
    for (files.items) |rel| {
        if (!std.mem.endsWith(u8, rel, suffix)) continue;
        found_any = true;
        const base = std.fs.path.basename(rel);
        if (backend_catalog.isBackendLibFilename(base, suffix)) {
            found_loadable = true;
            break;
        }
    }
    if (found_any and !found_loadable) {
        std.debug.print(
            "qpk: backend package '{s}' contains no shared library loadable by the runtime\n",
            .{dep.name},
        );
        return FetchError.UnsupportedBackendLibrary;
    }
}

test "error-path: validateBackendEntrypoint, validateBackendLibraries" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "pkg/lib");
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/lib/libquickmetal.dylib", .data = "ok" });
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/lib/libhelper.dylib", .data = "helper" });

    const pkg_rel = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/pkg", .{&tmp.sub_path});
    defer gpa.free(pkg_rel);

    var m_ep = try manifest.Manifest.parseFromYaml(gpa,
        \\package:
        \\  name: app
        \\backends:
        \\  qm:
        \\    source: path
        \\    path: pkg
        \\    entrypoints:
        \\      default:
        \\        library: lib/libquickmetal{ext}
        \\
    );
    defer m_ep.deinit();
    const dep_ep = m_ep.findDepConst("qm").?;

    var m_noep = try manifest.Manifest.parseFromYaml(gpa,
        \\package:
        \\  name: app2
        \\backends:
        \\  qm:
        \\    source: path
        \\    path: pkg
        \\
    );
    defer m_noep.deinit();
    const dep_noep = m_noep.findDepConst("qm").?;

    const runs = try qsgate.run(struct {
        fn runVal(a: Allocator, path: []const u8, d_ep: *const manifest.DepSpec, d_noep: *const manifest.DepSpec) !void {
            try validateBackendEntrypoint(a, d_ep, null, "metal", "macos");
            try validateBackendLibraries(a, path, d_noep, null, "metal", "macos");
        }
    }.runVal, .{ pkg_rel, dep_ep, dep_noep });
    try std.testing.expect(runs >= 2);
}

test "error-path: replaceDirFromStaging" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const base = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(base);
    const src = try std.fmt.allocPrint(gpa, "{s}/src", .{base});
    defer gpa.free(src);
    const dst = try std.fmt.allocPrint(gpa, "{s}/dst", .{base});
    defer gpa.free(dst);

    const runs = try qsgate.run(struct {
        fn runRep(a: Allocator, io_h: std.Io, s: []const u8, d: []const u8) !void {
            const cwd = std.Io.Dir.cwd();
            try cwd.createDirPath(io_h, s);
            try cwd.createDirPath(io_h, d);
            try replaceDirFromStaging(a, s, d);
        }
    }.runRep, .{ io, src, dst });
    try std.testing.expect(runs >= 1);
}

test "error-path: commitStagedInstall" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const base = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(base);
    const staged = try std.fmt.allocPrint(gpa, "{s}/stg/dep", .{base});
    defer gpa.free(staged);
    const final = try std.fmt.allocPrint(gpa, "{s}/fin/dep", .{base});
    defer gpa.free(final);

    const runs = try qsgate.run(struct {
        fn runCommit(a: Allocator, io_h: std.Io, s: []const u8, f: []const u8) !void {
            const cwd = std.Io.Dir.cwd();
            cwd.deleteTree(io_h, s) catch {};
            cwd.deleteTree(io_h, f) catch {};
            try cwd.createDirPath(io_h, s);
            try cwd.createDirPath(io_h, parentDirOf(f));
            const out1 = try commitStagedInstall(a, s, f);
            try std.testing.expectEqual(CommitOutcome.moved, out1);
            try cwd.createDirPath(io_h, s);
            const out2 = try commitStagedInstall(a, s, f);
            try std.testing.expectEqual(CommitOutcome.exchanged, out2);
        }
    }.runCommit, .{ io, staged, final });
    try std.testing.expect(runs >= 1);
}

test "error-path: hashTreeFdRestoreOwnerWrite" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "a.txt", .data = "hi\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "b.txt", .data = "there\n" });
    const base = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(base);
    var dir = try fsopen.openDir(gpa, fsopen.CWD, base, .{ .source = .project, .max_bytes = 0 });
    defer dir.close();
    const runs = try qsgate.run(struct {
        fn runHash(a: Allocator, fd: fsopen.Fd) !void {
            _ = try hashTreeFdRestoreOwnerWrite(a, fd);
            _ = try hashTreeFdMode(a, fd, .{ .as_is = .digest_of_stored }, 0);
        }
    }.runHash, .{dir.fd});
    try std.testing.expect(runs >= 1);
}

test "quickpack.fetcher: hashTreeFdMode parallel parity and worker read-error propagation" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.createDirPath(io, "tree/sub/deep");
    try tmp.dir.createDirPath(io, "tree/empty_dir");

    // Create > 1 MiB across 4 regular files with varied sizes and permissions,
    // plus an empty directory and an internal relative symlink.
    const sizes = [_]usize{ 400 * 1024, 550 * 1024, 300 * 1024, 123 };
    const paths = [_][]const u8{
        "tree/sub/a.bin",
        "tree/sub/deep/b.bin",
        "tree/d.bin",
        "tree/c.txt",
    };
    for (paths, sizes, 0..) |p, sz, idx| {
        const buf = try gpa.alloc(u8, sz);
        defer gpa.free(buf);
        for (buf, 0..) |*byte, i| {
            byte.* = @truncate((i *% 31 +% idx *% 97) ^ (i >> 8));
        }
        try tmp.dir.writeFile(io, .{ .sub_path = p, .data = buf });
    }
    const base = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/tree", .{&tmp.sub_path});
    defer gpa.free(base);

    // Vary file modes (executable + owner-only 0o600) and add a relative symlink.
    const b_path_z = try std.fmt.allocPrintSentinel(gpa, "{s}/sub/deep/b.bin", .{base}, 0);
    defer gpa.free(b_path_z);
    try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(b_path_z.ptr, 0o755));
    const c_path_z = try std.fmt.allocPrintSentinel(gpa, "{s}/c.txt", .{base}, 0);
    defer gpa.free(c_path_z);
    try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(c_path_z.ptr, 0o600));
    const link_path_z = try std.fmt.allocPrintSentinel(gpa, "{s}/link_to_c", .{base}, 0);
    defer gpa.free(link_path_z);
    try std.testing.expectEqual(@as(c_int, 0), std.c.symlink("c.txt", link_path_z.ptr));

    var dir = try fsopen.openDir(gpa, fsopen.CWD, base, .{ .source = .project, .max_bytes = 0 });
    defer dir.close();

    // 1. Bit-identical sha256-tree-v2 between serial and parallel paths for both modes.
    const serial_rw = try hashTreeFdMode(gpa, dir.fd, .{ .as_is = .digest }, std.math.maxInt(u64));
    const parallel_rw = try hashTreeFdMode(gpa, dir.fd, .{ .as_is = .digest }, PARALLEL_HASH_MIN_BYTES);
    const public_rw = try hashTreeFd(gpa, dir.fd);
    try std.testing.expectEqualStrings(&serial_rw, &parallel_rw);
    try std.testing.expectEqualStrings(&serial_rw, &public_rw);

    const serial_ro = try hashTreeFdMode(gpa, dir.fd, .{ .as_is = .digest_of_stored }, std.math.maxInt(u64));
    const parallel_ro = try hashTreeFdMode(gpa, dir.fd, .{ .as_is = .digest_of_stored }, PARALLEL_HASH_MIN_BYTES);
    const public_ro = try hashTreeFdRestoreOwnerWrite(gpa, dir.fd);
    try std.testing.expectEqualStrings(&serial_ro, &parallel_ro);
    try std.testing.expectEqualStrings(&serial_ro, &public_ro);

    // 2. Worker read error fails the entire hash cleanly with zero leaks.
    if (std.c.geteuid() != 0) {
        try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(c_path_z.ptr, 0o000));
        defer _ = std.c.chmod(c_path_z.ptr, 0o600);
        try std.testing.expectError(FetchError.IoFailed, hashTreeFdMode(gpa, dir.fd, .{ .as_is = .digest }, 0));
        try std.testing.expectError(FetchError.IoFailed, hashTreeFdMode(gpa, dir.fd, .{ .as_is = .digest_of_stored }, PARALLEL_HASH_MIN_BYTES));
    }
}

test "error-path: acceptedBuiltLibraryAlloc, acceptedNativeFilesAlloc, trustAcceptedNativeFiles" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const macho_bytes = "\xcf\xfa\xed\xfe\x0c\x00\x00\x01\x00\x00\x00\x00\x06\x00\x00\x00";
    try tmp.dir.createDirPath(io, "store/libs/made/out");
    try tmp.dir.createDirPath(io, "store/libs/ready/bin");
    try tmp.dir.writeFile(io, .{ .sub_path = "store/libs/made/quickpack.yaml", .data = "package:\n  name: made\n  version: 0.1.0\nbin:\n  tool: out/tool\n  script: out/script\nentrypoints:\n  default:\n    library: out/libmade{ext}\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "store/libs/made/out/libmade.dylib", .data = macho_bytes });
    try tmp.dir.writeFile(io, .{ .sub_path = "store/libs/ready/quickpack.yaml", .data = "package:\n  name: ready\n  version: 0.1.0\nbin:\n  tool: bin/tool\n" });
    const tool = try binary_inspect.TestBuilders.buildSyntheticMachoAlloc(gpa, 0x0100000c, 2, .{ .major = 14, .minor = 0, .patch = 0 }, true, null, &.{}, &.{});
    defer gpa.free(tool);
    try tmp.dir.writeFile(io, .{ .sub_path = "store/libs/ready/bin/tool", .data = tool });
    // A program that was built here may use a library of this machine, and needs no signature.
    const local = try binary_inspect.TestBuilders.buildSyntheticMachoAlloc(gpa, 0x0100000c, 2, null, false, null, &.{"/opt/local/lib/libx.dylib"}, &.{"/opt/local/lib"});
    defer gpa.free(local);
    try tmp.dir.writeFile(io, .{ .sub_path = "store/libs/made/out/tool", .data = local });
    try tmp.dir.writeFile(io, .{ .sub_path = "store/libs/made/out/script", .data = "#!/bin/sh\n" });

    const root = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/store", .{&tmp.sub_path});
    defer gpa.free(root);
    const prepared: [64]u8 = @splat('a');
    const pin = try manifest.formatTreeDigestV2(gpa, &prepared);
    defer gpa.free(pin);
    const made_path = try std.fmt.allocPrint(gpa, "{s}/libs/made", .{root});
    defer gpa.free(made_path);
    const ready_path = try std.fmt.allocPrint(gpa, "{s}/libs/ready", .{root});
    defer gpa.free(ready_path);
    {
        var rec = receipt_mod.Receipt.init(gpa);
        defer rec.deinit();
        try rec.upsert(.lib, "made", @splat('b'), prepared, try sha256Path(gpa, made_path), &.{});
        try rec.upsertPrebuilt(.lib, "ready", @splat('b'), prepared, try sha256Path(gpa, ready_path), "ready.tar.gz", @splat('c'));
        const text = try rec.serialize(gpa);
        defer gpa.free(text);
        try tmp.dir.writeFile(io, .{ .sub_path = "store/" ++ receipt_mod.RECEIPT_FILE, .data = text });
    }
    var entries = [_]manifest.LockEntry{
        .{ .name = @constCast("made"), .kind = .lib, .source = .path, .resolved = @constCast("path:made"), .sha256 = pin, .source_sha256 = pin, .prepared_sha256 = pin, .built = true },
        .{ .name = @constCast("ready"), .kind = .lib, .source = .github, .resolved = @constCast("git+https://github.com/acme/ready.git"), .commit = @constCast("0123456789abcdef0123456789abcdef01234567"), .sha256 = pin, .source_sha256 = pin, .prepared_sha256 = pin, .archive_kind = .prebuilt },
    };
    const section: manifest.LockSection = .{
        .key = @constCast("cpu/macos/arm64"),
        .backend = @constCast("cpu"),
        .os = @constCast("macos"),
        .arch = @constCast("arm64"),
        .build_mode = .build,
        .entries = borrowedEntryList(&entries),
    };

    const runs = try qsgate.run(struct {
        fn body(a: Allocator, io_h: std.Io, dir: []const u8, tree: []const u8, sec: *const manifest.LockSection) !void {
            const bare: manifest.DepSpec = .{ .name = @constCast("made"), .kind = .lib };
            var pm = (try dep_manifest.sourceManifestAt(a, tree)).?;
            defer pm.deinit();
            const rel = (try acceptedBuiltLibraryAlloc(a, tree, &bare, &pm, "cpu", "macos", false, null)).?;
            defer a.free(rel);
            if (!std.mem.eql(u8, rel, "out/libmade.dylib")) return error.TestUnexpectedResult;
            const made = try acceptedNativeFilesAlloc(a, tree, &bare, &pm, "cpu", "macos", "arm64", false, null);
            defer manifest.freePathList(a, made);
            if (made.len != 2 or !std.mem.endsWith(u8, made[1], "/libs/made/out/tool")) return error.TestUnexpectedResult;

            var trusted: std.StringHashMapUnmanaged(void) = .empty;
            defer {
                var it = trusted.keyIterator();
                while (it.next()) |k| a.free(k.*);
                trusted.deinit(a);
            }
            try trustAcceptedNativeFiles(a, io_h, dir, sec, null, &trusted);
            if (trusted.count() != 3) return error.TestUnexpectedResult;
        }
    }.body, .{ io, root, made_path, &section });
    try std.testing.expect(runs >= 2);

    // The same program is refused for another target, and a library is not a program.
    {
        const bare: manifest.DepSpec = .{ .name = @constCast("made"), .kind = .lib };
        var pm = try manifest.Manifest.parseFromYaml(gpa, "package:\n  name: made\nbin:\n  tool: out/tool\n");
        defer pm.deinit();
        try std.testing.expectError(FetchError.SecurityScanFailed, acceptedNativeFilesAlloc(gpa, made_path, &bare, &pm, "cpu", "macos", "x86_64", false, null));
        try std.testing.expectError(FetchError.SecurityScanFailed, acceptedNativeFilesAlloc(gpa, made_path, &bare, &pm, "cpu", "linux", "arm64", false, null));
        var wrong = try manifest.Manifest.parseFromYaml(gpa, "package:\n  name: made\nbin:\n  tool: out/libmade.dylib\n");
        defer wrong.deinit();
        try std.testing.expectError(FetchError.SecurityScanFailed, acceptedNativeFilesAlloc(gpa, made_path, &bare, &wrong, "cpu", "macos", "arm64", false, null));
    }

    // A package whose files changed after the install loses the trust, the other one keeps it.
    for ([_][]const u8{ "store/libs/made/out/new.txt", "store/libs/ready/new.txt" }, [_]usize{ 1, 0 }) |changed, want| {
        try tmp.dir.writeFile(io, .{ .sub_path = changed, .data = "x\n" });
        var trusted: std.StringHashMapUnmanaged(void) = .empty;
        defer {
            var it = trusted.keyIterator();
            while (it.next()) |k| gpa.free(k.*);
            trusted.deinit(gpa);
        }
        try trustAcceptedNativeFiles(gpa, io, root, &section, null, &trusted);
        try std.testing.expectEqual(want, trusted.count());
    }
}

test "error-path: verifyBuiltSharedLibrary, selectExpectedBuiltLibraryAlloc" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "pkg/subdir");
    const macho_bytes = "\xcf\xfa\xed\xfe\x0c\x00\x00\x01\x00\x00\x00\x00\x06\x00\x00\x00";
    var elf_bytes: [64]u8 = @splat(0);
    @memcpy(elf_bytes[0..4], "\x7fELF");
    elf_bytes[4] = 2;
    elf_bytes[5] = 1;
    elf_bytes[16] = 3;
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/libok_macos.dylib", .data = macho_bytes });
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/libok_linux.so", .data = &elf_bytes });
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/libtext.so", .data = "not-a-shlib" });
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/libempty.so", .data = "" });
    try tmp.dir.symLink(io, "libok_linux.so", "pkg/liblink.so", .{});

    const pkg_rel = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/pkg", .{&tmp.sub_path});
    defer gpa.free(pkg_rel);

    try std.testing.expect(try verifyBuiltSharedLibrary(gpa, pkg_rel, "libok_macos.dylib", "demo", true, .macho));
    try std.testing.expect(try verifyBuiltSharedLibrary(gpa, pkg_rel, "libok_linux.so", "demo", true, .elf));
    try std.testing.expectError(FetchError.SecurityScanFailed, verifyBuiltSharedLibrary(gpa, pkg_rel, "libok_linux.so", "demo", true, .macho));
    try std.testing.expectError(FetchError.SecurityScanFailed, verifyBuiltSharedLibrary(gpa, pkg_rel, "libok_macos.dylib", "demo", true, .elf));
    try std.testing.expect(!try verifyBuiltSharedLibrary(gpa, pkg_rel, "missing.so", "demo", false, .elf));
    try std.testing.expectError(FetchError.SecurityScanFailed, verifyBuiltSharedLibrary(gpa, pkg_rel, "missing.so", "demo", true, .elf));
    try std.testing.expectError(FetchError.SecurityScanFailed, verifyBuiltSharedLibrary(gpa, pkg_rel, "libtext.so", "demo", true, .elf));
    try std.testing.expectError(FetchError.SecurityScanFailed, verifyBuiltSharedLibrary(gpa, pkg_rel, "libtext.so", "demo", false, .elf));
    try std.testing.expectError(FetchError.SecurityScanFailed, verifyBuiltSharedLibrary(gpa, pkg_rel, "libempty.so", "demo", true, .elf));
    try std.testing.expectError(FetchError.SecurityScanFailed, verifyBuiltSharedLibrary(gpa, pkg_rel, "liblink.so", "demo", true, .elf));
    try std.testing.expectError(FetchError.SecurityScanFailed, verifyBuiltSharedLibrary(gpa, pkg_rel, "subdir", "demo", true, .elf));

    var m_sel = try manifest.Manifest.parseFromYaml(gpa,
        \\package:
        \\  name: sel-demo
        \\  version: 0.1.0
        \\backends:
        \\  quickmetal:
        \\    source: path
        \\    path: ./pkg
        \\    entrypoints:
        \\      metal:
        \\        library: zig-out/lib/libquickmetal{ext}
        \\
    );
    defer m_sel.deinit();
    const dep_sel = m_sel.findDepConst("quickmetal").?;
    try std.testing.expectError(error.UnsupportedTargetOs, selectExpectedBuiltLibraryAlloc(gpa, dep_sel, null, "metal", "unknown"));
    {
        var mac_sel = (try selectExpectedBuiltLibraryAlloc(gpa, dep_sel, null, "metal", "macos")).?;
        defer mac_sel.deinit(gpa);
        try std.testing.expectEqualStrings("zig-out/lib/libquickmetal.dylib", mac_sel.rel_path);
        try std.testing.expectEqual(@as(?scanner.SharedLibFormat, .macho), mac_sel.format);
        var lin_sel = (try selectExpectedBuiltLibraryAlloc(gpa, dep_sel, null, "metal", "linux")).?;
        defer lin_sel.deinit(gpa);
        try std.testing.expectEqualStrings("zig-out/lib/libquickmetal.so", lin_sel.rel_path);
        try std.testing.expectEqual(@as(?scanner.SharedLibFormat, .elf), lin_sel.format);
    }

    const runs = try qsgate.run(struct {
        fn runCheck(a: Allocator, path: []const u8, dep: *const manifest.DepSpec) !void {
            _ = try verifyBuiltSharedLibrary(a, path, "libok_linux.so", "demo", true, .elf);
            if (try selectExpectedBuiltLibraryAlloc(a, dep, null, "metal", "linux")) |s_val| {
                var s = s_val;
                s.deinit(a);
            }
        }
    }.runCheck, .{ pkg_rel, dep_sel });
    try std.testing.expect(runs >= 2);
}

test "error-path: scanPackage" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "run.sh", .data = "sudo x\n" });
    const root = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer gpa.free(root);

    try std.testing.expectError(FetchError.SecurityScanFailed, scanPackage(gpa, ".zig-cache/tmp/no-such-dir-xyz", "demo", &.{}, null));
    const runs = try qsgate.run(struct {
        fn check(a: Allocator, path: []const u8) !void {
            var last: scanner.ScanReport = .init(a);
            defer last.deinit();
            // The second scan replaces the first.
            for (0..2) |_| {
                try scanPackage(a, path, "demo", &.{}, &last);
                try std.testing.expectEqual(@as(usize, 1), last.warning_count);
            }
        }
    }.check, .{root});
    try std.testing.expect(runs >= 2);

    // A build may make its one declared library, and no other native file.
    const elf = "\x7fELF\x02\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00";
    try tmp.dir.writeFile(io, .{ .sub_path = "liba.so", .data = elf });
    const lib = try std.fmt.allocPrint(gpa, "{s}/liba.so", .{root});
    defer gpa.free(lib);
    try scanPackage(gpa, root, "demo", &.{lib}, null);
    try std.testing.expectError(FetchError.SecurityScanFailed, scanPackage(gpa, root, "demo", &.{}, null));
    try tmp.dir.writeFile(io, .{ .sub_path = "libb.so", .data = elf });
    try std.testing.expectError(FetchError.SecurityScanFailed, scanPackage(gpa, root, "demo", &.{lib}, null));
}

test "error-path: lookForTakenNames" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root);
    // `outer` needs an `inner` of its own, which a build must not reach.
    for ([_][3][]const u8{
        .{ "outer", "outer", "libs:\n  inner:\n    source: path\n    path: ../theirs\n" },
        .{ "theirs", "inner", "entrypoints:\n  default:\n    library: out.txt\n    symbol: demo_init\n    build: \"false\"\n" },
        .{ "ours", "inner", "" },
    }) |pkg| {
        const text = try std.fmt.allocPrint(gpa, "package:\n  name: {s}\n  version: 1.0.0\n  kind: lib\n  license: MIT\n{s}", .{ pkg[1], pkg[2] });
        defer gpa.free(text);
        const file = try std.fmt.allocPrint(gpa, "{s}/quickpack.yaml", .{pkg[0]});
        defer gpa.free(file);
        try tmp.dir.createDirPath(io, pkg[0]);
        try tmp.dir.writeFile(io, .{ .sub_path = file, .data = text });
    }
    const app = try std.fmt.allocPrint(gpa, "package:\n  name: app\nlibs:\n  outer:\n    source: path\n    path: {s}/outer\n  inner:\n    source: path\n    path: {s}/ours\n    endpoints: [metal]\n", .{ root, root });
    defer gpa.free(app);
    var m = try manifest.Manifest.parseFromYaml(gpa, app);
    defer m.deinit();
    const dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/look", .{&tmp.sub_path});
    defer gpa.free(dir);

    var options: InstallOptions = .{
        .target_triple = .{ .backend = "cpu", .os = "linux", .arch = "x86_64" },
        .allow_resolution = true,
        .run_builds = true,
        .registry_names = &.{"inner"},
    };
    const lock = manifest.Lockfile.init(gpa);
    // Each run copies a package, so only the shortest way to the refusal gets the faults.
    const runs = try @import("qsgate").run(struct {
        fn body(a: Allocator, io_h: std.Io, man: *const manifest.Manifest, lf: *const manifest.Lockfile, look_dir: []const u8, opts: InstallOptions) !void {
            defer fsopen.deleteRelTreeBestEffort(std.testing.allocator, look_dir);
            if (lookForTakenNames(a, io_h, man, lf, "cpu", look_dir, opts)) |_| return error.TestUnexpectedResult else |err| {
                if (err != FetchError.RegistryNameTaken) return err;
            }
        }
    }.body, .{ io, &m, &lock, dir, options });
    try std.testing.expect(runs >= 2);

    options.registry_names = &.{"outer"};
    try lookForTakenNames(gpa, io, &m, &lock, "cpu", dir, options);
    try std.testing.expect(statKindNoFollow(gpa, dir) == null);
}

test "error-path: hasPermit, reportOtherSections, detachWeight, pruneWeight, cloneStoreToStage, collectInstalledModelSlotNames, findRequiredWeightOwnerInModels, resolveDeclaredWeightForInstall" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    try std.testing.expectError(error.InvalidName, history_mod.drop(gpa, io, "../escape"));

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const stage_rel = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/stage", .{&tmp.sub_path});
    defer gpa.free(stage_rel);

    var m = try manifest.Manifest.parseFromYaml(gpa,
        \\package:
        \\  name: ep-weight
        \\  version: 0.1.0
        \\weights:
        \\  w1:
        \\    source: path:./w1
        \\    optional: true
        \\
    );
    defer m.deinit();

    var lf = manifest.Lockfile.init(gpa);
    defer lf.deinit();
    const triple: manifest.TargetTriple = .{ .backend = "cpu", .os = "macos", .arch = "arm64" };

    var old_lf = manifest.Lockfile.init(gpa);
    defer old_lf.deinit();
    try old_lf.upsertSection(try manifest.LockSection.initCopy(gpa, "cpu/macos/arm64", "cpu", "macos", "arm64"));
    const old_bytes = try old_lf.serialize(gpa);
    defer gpa.free(old_bytes);

    const runs = try qsgate.run(struct {
        fn runCheck(a: Allocator, io_in: std.Io, man: *const manifest.Manifest, lock: *const manifest.Lockfile, tr: manifest.TargetTriple, stg: []const u8, old_lock: []const u8) !void {
            _ = try history_mod.drop(a, io_in, "nonexistent-weight");
            {
                var arena = std.heap.ArenaAllocator.init(a);
                defer arena.deinit();
                try reportOtherSections(arena.allocator(), old_lock, lock, null);
                try std.testing.expect(!try hasPermit(arena.allocator(), .{ .quickpack_home = "/nonexistent-qpk-home" }, @splat('a')));
            }
            var lf_copy = try lock.clone(a);
            defer lf_copy.deinit();
            try detachWeight(a, &lf_copy, "ep-weight", "w1");
            _ = try pruneWeight(a, &lf_copy, "ep-weight", "w1", stg);
            fsopen.deleteRelTreeBestEffort(a, stg);
            try cloneStoreToStage(a, io_in, stg, "w1");
            var opened_st = try store.Store.openOptional(a, ".", .live);
            defer opened_st.deinit(a);
            if (opened_st == .ok) {
                const slots = try collectInstalledModelSlotNames(a, &opened_st.ok);
                for (slots) |s| a.free(s);
                a.free(slots);
            }
            if (try findRequiredWeightOwnerInModels(a, lock, "", "w1")) |owner| a.free(owner);
            var rw = try resolveDeclaredWeightForInstall(a, io_in, man, lock, tr, "w1");
            rw.deinit(a);
        }
    }.runCheck, .{ io, &m, &lf, triple, stage_rel, old_bytes });
    try std.testing.expect(runs >= 2);
}

test "error-path: loadProjectAdapter, projectShim, refuseChangedShim" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "pkg/" ++ SHIM_DIR);
    try tmp.dir.createDirPath(io, "other");
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/" ++ SHIM_DIR ++ "/s.c", .data = "one\n" });
    // The project is not the current folder: both files are found in `project` only.
    const project = tmp.dir.handle;
    try tmp.dir.writeFile(io, .{ .sub_path = "s.c", .data = "one\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "adapter.yaml", .data = "adapter:\n  kind: overlay\n  shim: s.c\n" });
    var m = try manifest.Manifest.parseFromYaml(gpa, "package:\n  name: app\nlibs:\n  dep:\n    source: path\n    path: ../dep\n    adapter: adapter.yaml\n");
    defer m.deinit();
    const dep = &m.deps.items[0];
    var pkg = try tmp.dir.openDir(io, "pkg", .{});
    defer pkg.close(io);
    var other = try tmp.dir.openDir(io, "other", .{});
    defer other.close(io);

    const runs = try qsgate.run(struct {
        fn body(a: Allocator, project_fd: fsopen.Fd, d: *const manifest.DepSpec, fd: fsopen.Fd) !void {
            var overlay = try loadProjectAdapter(a, project_fd, d.adapter_recipe.?);
            defer overlay.deinit(a);
            const shim = (try projectShim(a, project_fd, d)).?;
            defer a.free(shim);
            try std.testing.expectEqualStrings(overlay.shim.?, shim);
            try refuseChangedShim(a, project_fd, "qpk: ", d, fd);
        }
    }.body, .{ project, dep, pkg.handle });
    try std.testing.expect(runs >= 2);

    try tmp.dir.writeFile(io, .{ .sub_path = "s.c", .data = "two\n" });
    try std.testing.expectError(FetchError.HashMismatch, refuseChangedShim(gpa, project, "qpk: ", dep, pkg.handle));
    // A deleted shim is a changed one. A package that has no copy did not use it.
    try tmp.dir.deleteFile(io, "s.c");
    try std.testing.expectError(FetchError.HashMismatch, refuseChangedShim(gpa, project, "qpk: ", dep, pkg.handle));
    try refuseChangedShim(gpa, project, "qpk: ", dep, other.handle);
}

test "error-path: computeHfPartialKey, regularFileSizeAt, unlinkFileIfExistsAt, sweepStaleHfPartialsForRepo, renameRelAt, downloadHfFileResumable, movePartialTreeToInstall" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const partial_parent_rel = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(partial_parent_rel);
    const partial_rel = try std.fmt.allocPrint(gpa, "{s}/hf", .{partial_parent_rel});
    defer gpa.free(partial_rel);
    const mv_src_rel = try std.fmt.allocPrint(gpa, "{s}/mv_src", .{partial_parent_rel});
    defer gpa.free(mv_src_rel);
    const mv_dst_rel = try std.fmt.allocPrint(gpa, "{s}/mv_dst", .{partial_parent_rel});
    defer gpa.free(mv_dst_rel);
    const payload = "verified-hf-payload";
    var raw_digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(payload, &raw_digest, .{});
    const payload_sha = std.fmt.bytesToHex(raw_digest, .lower);
    const repo_tag = computeHfRepoTag("org/model", null);

    try tmp.dir.createDirPath(io, "hf/tree/sub");
    try tmp.dir.createDirPath(io, "hf/parts");
    try tmp.dir.createDirPath(io, "mv_src");
    try tmp.dir.writeFile(io, .{ .sub_path = "hf/tree/sub/config.json", .data = payload });
    var partial_parent_handle = try store.Dir.openPath(gpa, partial_parent_rel);
    defer partial_parent_handle.close();
    var partial_dir_handle = try store.Dir.openPath(gpa, partial_rel);
    defer partial_dir_handle.close();
    var mv_src_handle = try store.Dir.openPath(gpa, mv_src_rel);
    defer mv_src_handle.close();

    const files = [_][]u8{try gpa.dupe(u8, "a.json")};
    defer gpa.free(files[0]);
    const pinned = [_]manifest.PinnedFile{.{
        .dest = try gpa.dupe(u8, "sub/config.json"),
        .sha256 = payload_sha,
    }};
    defer gpa.free(pinned[0].dest);

    const runs = try qsgate.run(struct {
        fn runCheck(
            a: Allocator,
            io_in: std.Io,
            d_dir: std.Io.Dir,
            pp_fd: fsopen.Fd,
            p_rel: []const u8,
            p_fd: fsopen.Fd,
            m_fd: fsopen.Fd,
            m_dst: []const u8,
            rtag: *const [16]u8,
            sha: []const u8,
            fl: []const []u8,
            pf: []const manifest.PinnedFile,
        ) !void {
            _ = try computeHfPartialKey(a, "org/model", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", null, fl, pf);
            _ = try regularFileSizeAt(a, p_fd, "tree/sub/config.json");
            d_dir.writeFile(io_in, .{ .sub_path = "hf/tree/sub/tmp_a", .data = "x" }) catch return error.IoFailed;
            try renameRelAt(a, p_fd, "tree/sub/tmp_a", "tree/sub/tmp_b");
            try unlinkFileIfExistsAt(a, p_fd, "tree/sub/tmp_b");
            try sweepStaleHfPartialsForRepo(a, pp_fd, rtag);
            try downloadHfFileResumable(a, io_in, "demo", p_rel, p_fd, "sub/config.json", "http://127.0.0.1:1/unused", sha, payload.len, payload.len, .{}, null);
            d_dir.createDirPath(io_in, "mv_src/tree") catch return error.IoFailed;
            try movePartialTreeToInstall(a, m_fd, m_dst);
        }
    }.runCheck, .{ io, tmp.dir, partial_parent_handle.fd, partial_rel, partial_dir_handle.fd, mv_src_handle.fd, mv_dst_rel, &repo_tag, &payload_sha, &files, &pinned });
    try std.testing.expect(runs >= 2);
}

test "quickpack.fetcher: Bug 4 single walk for pinned weight with 0 range edges and 0 conflicts" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_abs);

    const commit_pin = "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee";
    const cfg_bytes = "{\"ok\":true}\n";
    var cfg_raw: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(cfg_bytes, &cfg_raw, .{});
    const cfg_sha = std.fmt.bytesToHex(cfg_raw, .lower);

    const port_file = try std.fmt.allocPrint(a, "{s}/port.txt", .{root_abs});
    defer a.free(port_file);
    const srv_py = try std.fmt.allocPrint(a, "{s}/bug4_srv.py", .{root_abs});
    defer a.free(srv_py);
    const py = try std.fmt.allocPrint(a,
        \\import http.server, json, os, sys
        \\COMMIT = "{s}"
        \\CFG = b'{s}'
        \\class H(http.server.BaseHTTPRequestHandler):
        \\    def log_message(self, *a): pass
        \\    def do_GET(self):
        \\        if self.path == f"/api/models/org/w/tree/{{COMMIT}}?recursive=true":
        \\            body = json.dumps([{{"type":"file","path":"config.json","size":len(CFG)}}]).encode()
        \\            self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        \\        elif self.path == f"/org/w/resolve/{{COMMIT}}/config.json":
        \\            self.send_response(200); self.send_header("Content-Length", str(len(CFG))); self.end_headers(); self.wfile.write(CFG)
        \\        else:
        \\            self.send_response(404); self.send_header("Content-Length", "0"); self.end_headers()
        \\s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        \\with open(sys.argv[1] + ".tmp", "w") as f:
        \\    f.write(str(s.server_address[1]) + "\n")
        \\os.replace(sys.argv[1] + ".tmp", sys.argv[1])
        \\s.serve_forever()
    , .{ commit_pin, "{\"ok\":true}\\n" });
    defer a.free(py);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = srv_py, .data = py });

    var child = try std.process.spawn(io, .{
        .argv = &.{ "python3", srv_py, port_file },
        .stdout = .ignore,
        .stderr = .ignore,
    });
    defer child.kill(io);

    const port = try @import("test_port.zig").waitForPortFile(a, io, port_file);
    const base_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{port});
    defer a.free(base_url);

    const yaml = try std.fmt.allocPrint(a,
        \\package:
        \\  name: bug4-demo
        \\  version: 0.1.0
        \\weights:
        \\  w:
        \\    source: hf://org/w@{s}
        \\    optional: true
        \\    files:
        \\      config.json: {s}
        \\
    , .{ commit_pin, cfg_sha });
    defer a.free(yaml);

    var m = try manifest.Manifest.parseFromYaml(a, yaml);
    defer m.deinit();
    var lf = manifest.Lockfile.init(a);
    defer lf.deinit();
    const store_dir = try std.fmt.allocPrint(a, "{s}/store", .{root_abs});
    defer a.free(store_dir);

    const snap = try lf.clone(a);
    var resolver: GraphResolver = .{
        .allocator = a,
        .io = io,
        .root_manifest = &m,
        .active_endpoint = "metal",
        .options = .{
            .target_triple = .{ .backend = "metal", .os = "macos", .arch = "arm64" },
            .store_root = store_dir,
            .hf_api_base = base_url,
            .allow_resolution = true,
            .install_weight = .{
                .dep = &m.deps.items[0],
                .requester_from = "root:bug4-demo",
            },
        },
        .snapshot = snap,
        .walk_filter = &.{},
        .update_filter = &.{},
        .walk_lock = manifest.Lockfile.init(a),
    };
    defer resolver.deinit();
    const res = try resolver.execute(&lf);
    try std.testing.expect(!res.escalate);
    try std.testing.expectEqual(@as(usize, 1), res.installed_count);
    try std.testing.expectEqual(@as(usize, 1), resolver.walks_run);
}

test "GraphResolver: Bug 4 companion — SemVer range edge whose group tier (a) changes triggers second walk" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);

    const repo_url = "https://example.invalid/org/shared-lib.git";
    const c1 = "a111111111111111111111111111111111111111"; // v1.0.0
    const c2 = "b222222222222222222222222222222222222222"; // v1.1.0

    // `dep_b` pins `pkg_c` at `c1` (`v1.0.0`), while root asks for `pkg_c` `^1.0.0`.
    // Because `pkg_c` is a `libs` dep (multi-versionable, not a singleton), Walk 1 binds
    // root -> c2 and dep_b -> c1 with ZERO conflicts, yet `dep_b`'s pin updates tier (a)
    // for `pkg_c`'s group. The Bug 4 early-break guard MUST see `any_range_affected == true`
    // and run Walk 2, which unifies root's range edge onto `c1`.
    try tmp.dir.createDirPath(io, "dep_b");
    try tmp.dir.writeFile(io, .{
        .sub_path = "dep_b/quickpack.yaml",
        .data =
        \\package:
        \\  name: dep_b
        \\  version: 0.1.0
        \\  license: MIT
        \\libs:
        \\  pkg_c:
        \\    source: git
        \\    url: https://example.invalid/org/shared-lib.git
        \\    rev: "a111111111111111111111111111111111111111"
        \\
        ,
    });

    const yaml = try std.fmt.allocPrint(a,
        \\package:
        \\  name: bug4-range-demo
        \\  version: 0.1.0
        \\libs:
        \\  pkg_c:
        \\    source: git
        \\    url: https://example.invalid/org/shared-lib.git
        \\    version: "^1.0.0"
        \\  dep_b:
        \\    source: path
        \\    path: {s}/dep_b
        \\
    , .{tmp_abs});
    defer a.free(yaml);
    var root_m = try manifest.Manifest.parseFromYaml(a, yaml);
    defer root_m.deinit();

    const base_id = try manifest.baseIdentitySha256(a, &root_m.deps.items[0]);
    defer a.free(base_id);
    const sk1 = std.fmt.bytesToHex(manifest.slotKeyDigest(base_id, c1), .lower);
    const sk2 = std.fmt.bytesToHex(manifest.slotKeyDigest(base_id, c2), .lower);
    const ls_remote = try std.fmt.allocPrint(a, "{s}\trefs/tags/v1.0.0\n{s}\trefs/tags/v1.1.0\n", .{ c1, c2 });
    defer a.free(ls_remote);

    const store_root = try std.fmt.allocPrint(a, "{s}/store", .{tmp_abs});
    defer a.free(store_root);
    const cache_root = try std.fmt.allocPrint(a, "{s}/cache", .{tmp_abs});
    defer a.free(cache_root);
    try std.Io.Dir.cwd().createDirPath(io, cache_root);

    var resolver: GraphResolver = .{
        .allocator = a,
        .io = io,
        .root_manifest = &root_m,
        .active_endpoint = "cpu",
        .options = .{
            .allow_resolution = true,
            .store_root = store_root,
            .run_builds = false,
            .target_triple = .{ .backend = "cpu", .os = "linux", .arch = "x86_64" },
        },
        .snapshot = manifest.Lockfile.init(a),
        .walk_filter = &.{},
        .update_filter = &.{},
        .walk_lock = manifest.Lockfile.init(a),
    };
    defer resolver.deinit();
    resolver.staged_cache_root = try a.dupe(u8, cache_root);

    {
        try resolver.owned_git_listings.entries.ensureUnusedCapacity(a, 1);
        const url_k = try a.dupe(u8, repo_url);
        errdefer a.free(url_k);
        const ls_v = try a.dupe(u8, ls_remote);
        resolver.owned_git_listings.entries.putAssumeCapacity(url_k, ls_v);
    }

    const dummy_sha = manifest.TREE_DIGEST_PREFIX ++ "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    for ([_]struct { sk: []const u8, commit: []const u8 }{
        .{ .sk = &sk1, .commit = c1 },
        .{ .sk = &sk2, .commit = c2 },
    }) |slot| {
        const pkg_dir = try std.fmt.allocPrint(a, "{s}/libs/{s}", .{ cache_root, slot.sk });
        defer a.free(pkg_dir);
        try std.Io.Dir.cwd().createDirPath(io, pkg_dir);
        const fpath = try std.fmt.allocPrint(a, "{s}/lib.txt", .{pkg_dir});
        defer a.free(fpath);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = fpath, .data = "ok\n" });

        var ent: manifest.LockEntry = .{
            .name = try a.dupe(u8, slot.sk),
            .kind = .lib,
            .source = .git,
            .resolved = try std.fmt.allocPrint(a, "git+{s}@{s}", .{ repo_url, slot.commit }),
            .base_identity_sha256 = try a.dupe(u8, base_id),
            .commit = try a.dupe(u8, slot.commit),
            .sha256 = try a.dupe(u8, dummy_sha),
        };
        errdefer ent.deinit(a);
        try resolver.staged_cache.ensureUnusedCapacity(a, 1);
        const ck = try a.dupe(u8, slot.sk);
        resolver.staged_cache.putAssumeCapacity(ck, .{ .entry = ent });
    }

    var out_lock = manifest.Lockfile.init(a);
    defer out_lock.deinit();
    const res = try resolver.execute(&out_lock);
    try std.testing.expect(!res.escalate);
    try std.testing.expectEqual(@as(usize, 0), resolver.conflicts.items.len);
    try std.testing.expect(resolver.walks_run >= 2);
    const picked = out_lock.findEntry("pkg_c") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings(c1, picked.commit.?);
}

test "mayServe: reused files must meet every need of the dependency (#1550)" {
    for ([_]bool{ false, true }) |verified| for ([_]bool{ false, true }) |internal| {
        const facts: SlotFacts = .{ .verified_release = verified, .internal = internal };
        try std.testing.expect(mayServe(facts, .{ .signed_release = false, .standalone = false }) == .yes);
        try std.testing.expect((mayServe(facts, .{ .signed_release = true, .standalone = false }) == .yes) == verified);
        try std.testing.expect((mayServe(facts, .{ .signed_release = false, .standalone = true }) == .yes) == !internal);
        try std.testing.expect((mayServe(facts, .{ .signed_release = true, .standalone = true }) == .yes) == (verified and !internal));
    };
}

const TEST_KEYS = [_][]const u8{
    "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIAABAgMEBQYHCAkKCwwNDg8QERITFBUWFxgZGhscHR4f",
    "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8g",
};

test "mayServe: the signer of reused files must satisfy every parent" {
    const a = std.testing.allocator;
    var one = try trust.KeyLine.init(a, "one", TEST_KEYS[0..1], false);
    defer one.deinit(a);
    var two = try trust.KeyLine.init(a, "two", TEST_KEYS[1..2], false);
    defer two.deinit(a);
    var both = try trust.KeyLine.init(a, "root:app", TEST_KEYS[0..2], true);
    defer both.deinit(a);
    const signed: SlotFacts = .{ .verified_release = true, .trusted = true, .signer = one.keys[0].fingerprint[0..50].* };
    const Serves = @TypeOf(mayServe(.{}, undefined));
    for ([_]struct { SlotFacts, []const trust.KeyLine, Serves }{
        .{ signed, &.{one}, .yes },
        .{ signed, &.{ both, one }, .yes },
        .{ signed, &.{two}, .other_key },
        .{ signed, &.{ one, two }, .other_key },
        .{ signed, &.{ two, one }, .other_key },
        // Files that were there before, files whose signer nobody asked for, and a key that nobody trusted.
        .{ .{}, &.{one}, .not_signed },
        .{ .{ .verified_release = true, .trusted = true }, &.{one}, .not_signed },
        .{ .{ .verified_release = true, .signer = signed.signer }, &.{one}, .yes },
        .{ .{ .verified_release = true, .signer = signed.signer }, &.{both}, .not_signed },
    }, 0..) |row, i| {
        errdefer std.debug.print("row {d}\n", .{i});
        try std.testing.expectEqual(row[2], mayServe(row[0], .{ .signed_release = true, .standalone = true, .lines = row[1] }));
    }
}

test "error-path: GraphResolver.noteKeys, GraphResolver.mustCheckKeys" {
    const commit = "0123456789abcdef0123456789abcdef01234567";
    const head = "schema: 2\npackage:\n  name: app\nlibs:\n  child:\n    source: github\n    repo: bob/child\n    version: ^1.0.0\n    publisher_key: " ++ TEST_KEYS[0] ++ "\n";
    const runs = try @import("qsgate").run(struct {
        fn body(a: Allocator) !void {
            for ([_]struct { []const u8, usize }{
                .{ head, 1 },
                // The user wrote this commit of the same repository, which decides its content.
                .{ head ++ "  other:\n    source: github\n    repo: Bob/child\n    subdir: more\n    rev: " ++ commit ++ "\n", 0 },
            }) |row| {
                var m = try manifest.Manifest.parseFromYaml(a, row[0]);
                defer m.deinit();
                var resolver: GraphResolver = .{
                    .allocator = a,
                    .io = std.testing.io,
                    .root_manifest = &m,
                    .active_endpoint = "cpu",
                    .options = .{ .allow_resolution = true, .target_triple = .{ .backend = "cpu", .os = "linux", .arch = "x86_64" } },
                    .snapshot = manifest.Lockfile.init(a),
                    .walk_filter = &.{},
                    .update_filter = &.{},
                    .walk_lock = manifest.Lockfile.init(a),
                };
                defer resolver.deinit();
                const bound: BoundEdge = .{ .source = .unsigned_allowed, .commit = @constCast(commit), .tag = @constCast("v1.0.0") };
                const dep = m.findDepConst("child").?;
                // The same parent a second time adds nothing.
                for (0..2) |_| try GraphResolver.noteKeys(&resolver, dep, "root:app", &bound, "slot");
                try std.testing.expectEqual(row[1], resolver.linesOf("slot").len);
                if (row[1] == 0) continue;
                try std.testing.expect(resolver.linesOf("slot")[0].trusted);
                // A package that this run did not verify is not trusted.
                try GraphResolver.noteKeys(&resolver, dep, "parent", &bound, "slot");
                try std.testing.expect(!resolver.linesOf("slot")[1].trusted);
                try std.testing.expect(resolver.checksKeys("slot"));
                resolver.clearKeyLines();
                try std.testing.expectEqual(@as(usize, 0), resolver.linesOf("slot").len);

                // A replay asks only about a line that the lock does not know.
                resolver.options.allow_resolution = false;
                try std.testing.expect(try GraphResolver.mustCheckKeys(&resolver, dep, "root:app"));
                try std.testing.expect(!try GraphResolver.mustCheckKeys(&resolver, dep, "parent"));
                {
                    const entry = try resolver.snapshot.entries.addOne(a);
                    entry.* = .{ .name = &.{}, .kind = .lib, .source = .github, .resolved = &.{}, .sha256 = &.{} };
                    entry.name = try a.dupe(u8, "child");
                    const from = try a.dupe(u8, "root:app");
                    errdefer a.free(from);
                    const want = try a.dupe(u8, "^1.0.0");
                    errdefer a.free(want);
                    const then = try requestDigest(a, &m, dep, "cpu", resolver.options);
                    try entry.addEdge(a, .{ .from = from, .want = want, .request_sha256 = then });
                }
                try std.testing.expect(!try GraphResolver.mustCheckKeys(&resolver, dep, "root:app"));
                resolver.snapshot.entries.items[0].edges.items[0].request_sha256.?[0] ^= 1;
                try std.testing.expect(try GraphResolver.mustCheckKeys(&resolver, dep, "root:app"));
                resolver.options.expected_fingerprint = @splat('0');
                try std.testing.expect(!try GraphResolver.mustCheckKeys(&resolver, dep, "root:app"));
            }
        }
    }.body, .{});
    try std.testing.expect(runs >= 2);
}

test "error-path: GraphResolver.requireSignedSlot, GraphResolver.slotManifest" {
    const qsgate = @import("qsgate");
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);

    // An internal package that one dependency may use and the other may not: refused in both orders.
    try tmp.dir.createDirPath(io, "inner");
    try tmp.dir.writeFile(io, .{ .sub_path = "inner/quickpack.yaml", .data = "package:\n  name: inner\n  version: 0.1.0\n  license: MIT\n  standalone: false\n" });
    for ([_][]const u8{ "may", "may_not" }, [_][]const u8{ "    source_only: true\n", "" }) |name, flag| {
        try tmp.dir.createDirPath(io, name);
        const sub = try std.fmt.allocPrint(a, "{s}/quickpack.yaml", .{name});
        defer a.free(sub);
        const text = try std.fmt.allocPrint(a, "package:\n  name: {s}\n  version: 0.1.0\n  license: MIT\nlibs:\n  inner:\n    source: path\n    path: {s}/inner\n{s}", .{ name, root, flag });
        defer a.free(text);
        try tmp.dir.writeFile(io, .{ .sub_path = sub, .data = text });
    }
    const Resolve = struct {
        fn init(alloc: Allocator, m: *const manifest.Manifest, store_root: []const u8) GraphResolver {
            return .{
                .allocator = alloc,
                .io = std.testing.io,
                .root_manifest = m,
                .active_endpoint = "cpu",
                .options = .{
                    .allow_resolution = true,
                    .store_root = store_root,
                    .target_triple = .{ .backend = "cpu", .os = "linux", .arch = "x86_64" },
                },
                .snapshot = manifest.Lockfile.init(alloc),
                .walk_filter = &.{},
                .update_filter = &.{},
                .walk_lock = manifest.Lockfile.init(alloc),
            };
        }
    };
    const store_root = try std.fmt.allocPrint(a, "{s}/store", .{root});
    defer a.free(store_root);
    for ([_][2][]const u8{ .{ "may", "may_not" }, .{ "may_not", "may" }, .{ "may", "may" } }) |names| {
        const same = std.mem.eql(u8, names[0], names[1]);
        const yaml = try std.fmt.allocPrint(a, "package:\n  name: app\n  version: 0.1.0\nlibs:\n  first:\n    source: path\n    path: {s}/{s}\n  second:\n    source: path\n    path: {s}/{s}\n", .{ root, names[0], root, names[1] });
        defer a.free(yaml);
        var m = try manifest.Manifest.parseFromYaml(a, yaml);
        defer m.deinit();
        var resolver = Resolve.init(a, &m, store_root);
        defer resolver.deinit();
        var out_lock = manifest.Lockfile.init(a);
        defer out_lock.deinit();
        const got = resolver.execute(&out_lock);
        if (same) _ = try got else try std.testing.expectError(FetchError.NotStandalonePackage, got);
    }

    try tmp.dir.createDirPath(io, "store/libs/inner");
    try tmp.dir.writeFile(io, .{ .sub_path = "store/libs/inner/quickpack.yaml", .data = "package:\n  name: inner\n  version: 0.1.0\n  standalone: false\n" });
    var inner_m = try manifest.Manifest.parseFromYaml(a, "package:\n  name: app\n  version: 0.1.0\nlibs:\n  inner:\n    source: path\n    path: inner\n");
    defer inner_m.deinit();
    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, m: *const manifest.Manifest, sroot: []const u8) !void {
            var resolver = Resolve.init(alloc, m, sroot);
            defer resolver.deinit();
            // A second tag for the same slot replaces the first.
            for ([_][]const u8{ "v1", "v2" }) |tag| try GraphResolver.requireSignedSlot(&resolver, "slot", tag);
            try std.testing.expectEqualStrings("v2", resolver.signed_slots.get("slot").?);
            try std.testing.expect(resolver.walkStopped());

            const entry: manifest.LockEntry = .{
                .name = @constCast("inner"),
                .kind = .lib,
                .source = .path,
                .resolved = @constCast("path:inner"),
                .sha256 = @constCast(""),
            };
            var inner = (try GraphResolver.slotManifest(alloc, sroot, "inner", &entry, &m.deps.items[0])).?;
            defer inner.deinit();
            try std.testing.expect(!inner.standalone);
        }
    }.body, .{ &inner_m, store_root });
    try std.testing.expect(runs >= 2);
}

test "error-path: GraphResolver.freeUnusedNames" {
    const qsgate = @import("qsgate");
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const store_root = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(store_root);
    for ([_][]const u8{ "left", "both" }) |name| {
        var buf: [64]u8 = undefined;
        try tmp.dir.createDirPath(std.testing.io, try std.fmt.bufPrint(&buf, "libs/{s}" ++ manifest.SLOT_MARKER ++ "00", .{name}));
    }
    var m = try manifest.Manifest.parseFromYaml(std.testing.allocator, "package:\n  name: app\n  version: 0.1.0\n");
    defer m.deinit();
    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, root_manifest: *const manifest.Manifest, sroot: []const u8) !void {
            var resolver: GraphResolver = .{
                .allocator = alloc,
                .io = std.testing.io,
                .root_manifest = root_manifest,
                .active_endpoint = "cpu",
                // With builds, a walk puts its files straight into the stage.
                .options = .{ .store_root = sroot, .run_builds = true, .target_triple = .{ .backend = "cpu", .os = "linux", .arch = "x86_64" } },
                .snapshot = manifest.Lockfile.init(alloc),
                .walk_filter = &.{},
                .update_filter = &.{},
                .walk_lock = manifest.Lockfile.init(alloc),
            };
            defer resolver.deinit();
            var entries: [6]manifest.LockEntry = undefined;
            const second = manifest.SLOT_MARKER ++ "00";
            const names = [_][]const u8{ "left" ++ second, "both", "both" ++ second, "one", "gone" ++ second, "left" };
            var edges: [4][1]manifest.LockEdge = undefined;
            for (&entries, names, 0..) |*e, name, i| {
                e.* = .{ .name = @constCast(name), .kind = .lib, .source = .github, .resolved = @constCast(""), .sha256 = @constCast("") };
                // Nobody needs the last two any more.
                if (i >= edges.len) continue;
                edges[i] = .{.{ .from = @constCast("root:app"), .want = @constCast("^0.1.0") }};
                e.edges = .fromOwnedSlice(&edges[i]);
            }
            resolver.walk_lock.entries = .fromOwnedSlice(&entries);
            defer resolver.walk_lock.entries = .empty;
            try std.testing.expect(try GraphResolver.freeUnusedNames(&resolver));
            try std.testing.expectEqual(@as(usize, 1), resolver.free_names.count());
            try std.testing.expect(resolver.free_names.contains("left"));
            // The same name does not start a third walk.
            try std.testing.expect(!try GraphResolver.freeUnusedNames(&resolver));
        }
    }.body, .{ &m, store_root });
    try std.testing.expect(runs >= 2);
    try std.testing.expectError(error.FileNotFound, tmp.dir.access(std.testing.io, "libs/left" ++ manifest.SLOT_MARKER ++ "00", .{}));
    try tmp.dir.access(std.testing.io, "libs/both" ++ manifest.SLOT_MARKER ++ "00", .{});
}

test "error-path: GraphResolver.requireOneVersionBesideUsers, findWrongNeighbour, buildFilePaths, mayHaveWrongNeighbour" {
    const qsgate = @import("qsgate");
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    var m = try manifest.Manifest.parseFromYaml(a, "package:\n  name: app\n  version: 0.1.0\n");
    defer m.deinit();

    const Case = struct {
        file: []const u8 = "build.zig.zon",
        text: []const u8 = ".{ .path = \"../base\" }",
        source: manifest.SourceKind = .github,
        repo: []const u8 = "mono",
        built: bool = false,
        ready_built: bool = false,
        /// The run keeps the user and names only one package.
        kept: bool = false,
        want: ?bool = null,
        /// The build files of the project, and of `reader`, a package without a build.
        project: []const u8 = "",
        reader: []const u8 = "",
        /// The only version has the other folder, as an older qpk could leave it.
        alone: bool = false,
        /// Nobody needs the other version any more.
        unused: bool = false,
    };
    const cases = [_]Case{
        .{},
        .{ .file = "build.zig", .text = "const x = \"../base/src/a.metal\";" },
        .{ .text = "\"../../libs/base\"" },
        .{ .text = "\"../base2\", \".quickpack/libs/base\", \"/base\", \"\" // \"../base\"", .want = true },
        .{ .file = "other.zig", .want = true },
        .{ .repo = "far" },
        .{ .repo = "far", .built = true, .want = true },
        .{ .built = true },
        .{ .source = .git, .built = true, .want = true },
        .{ .ready_built = true, .want = true },
        .{ .kept = true, .want = false },
        .{ .kept = true, .built = true },
        .{ .repo = "far", .built = true, .project = "\".quickpack/libs/one\"" },
        .{ .repo = "far", .built = true, .project = "\".quickpack/libs/on\"", .want = true },
        .{ .repo = "far", .built = true, .reader = "\"../one\"" },
        .{ .alone = true },
        .{ .unused = true, .want = true },
        .{ .alone = true, .repo = "far", .built = true, .want = true },
        .{ .repo = "far", .ready_built = true, .project = "\".quickpack/libs/one\"" },
        .{ .ready_built = true, .reader = "\"../one\"" },
    };
    for (&cases, 0..) |*case, i| {
        const sub = try std.fmt.allocPrint(a, "{d}/.quickpack/libs/one", .{i});
        defer a.free(sub);
        try tmp.dir.createDirPath(io, sub);
        const file = try std.fmt.allocPrint(a, "{s}/{s}", .{ sub, case.file });
        defer a.free(file);
        try tmp.dir.writeFile(io, .{ .sub_path = file, .data = case.text });
        const reader = try std.fmt.allocPrint(a, "{d}/.quickpack/libs/reader", .{i});
        defer a.free(reader);
        try tmp.dir.createDirPath(io, reader);
        const project_file = try std.fmt.allocPrint(a, "{d}/build.zig", .{i});
        defer a.free(project_file);
        try tmp.dir.writeFile(io, .{ .sub_path = project_file, .data = case.project });
        const reader_file = try std.fmt.allocPrint(a, "{s}/build.zig", .{reader});
        defer a.free(reader_file);
        try tmp.dir.writeFile(io, .{ .sub_path = reader_file, .data = case.reader });
    }
    // `one` has the plain version, so the rule does not depend on which user got the other folder.
    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, root_manifest: *const manifest.Manifest, top: []const u8, all: []const Case) !void {
            for (all, 0..) |*c, i| {
                const project_root = try std.fmt.allocPrint(alloc, "{s}/{d}", .{ top, i });
                defer alloc.free(project_root);
                const sroot = try store.storeRootPath(alloc, project_root);
                defer alloc.free(sroot);
                var resolver: GraphResolver = .{
                    .allocator = alloc,
                    .io = std.testing.io,
                    .root_manifest = root_manifest,
                    .active_endpoint = "cpu",
                    .options = .{ .store_root = sroot, .target_triple = .{ .backend = "cpu", .os = "linux", .arch = "x86_64" } },
                    .snapshot = manifest.Lockfile.init(alloc),
                    .walk_filter = if (c.kept) &.{"two"} else &.{},
                    .update_filter = &.{},
                    .walk_lock = manifest.Lockfile.init(alloc),
                };
                defer resolver.deinit();
                var of_one = [_]manifest.LockEdge{.{ .from = @constCast("one"), .want = @constCast("^0.1.0") }};
                var of_two = [_]manifest.LockEdge{.{ .from = @constCast("two"), .want = @constCast("^0.2.0") }};
                var of_root = [_]manifest.LockEdge{.{ .from = @constCast("root:app"), .want = @constCast("^0.1.0") }};
                const base: manifest.LockEntry = .{ .name = @constCast("base"), .kind = .lib, .source = .github, .resolved = @constCast("mono"), .sha256 = @constCast("") };
                var entries = [_]manifest.LockEntry{ base, base, base, base };
                entries[3].name = @constCast("reader");
                entries[3].edges = .fromOwnedSlice(&of_root);
                entries[0].edges = .fromOwnedSlice(&of_one);
                entries[1].name = @constCast("base" ++ manifest.SLOT_MARKER ++ "00");
                entries[1].edges = .fromOwnedSlice(&of_two);
                entries[2] = .{
                    .name = @constCast("one"),
                    .kind = .lib,
                    .source = c.source,
                    .resolved = @constCast(c.repo),
                    .sha256 = @constCast(""),
                    .built = c.built,
                    .archive_kind = if (c.ready_built) .prebuilt else null,
                    .edges = .fromOwnedSlice(&of_root),
                };
                if (c.unused) entries[1].edges = .empty;
                if (c.alone) {
                    entries[0].edges = .empty;
                    entries[1].edges = .fromOwnedSlice(&of_one);
                }
                resolver.walk_lock.entries = .fromOwnedSlice(&entries);
                defer resolver.walk_lock.entries = .empty;
                {
                    const key = try alloc.dupe(u8, "one");
                    errdefer alloc.free(key);
                    const name = try alloc.dupe(u8, "one");
                    errdefer alloc.free(name);
                    const base_id = try alloc.dupe(u8, "");
                    errdefer alloc.free(base_id);
                    try resolver.resolved_nodes.put(alloc, key, .{ .slot_key = @splat(0), .base_id = base_id, .name = name, .kind = .lib, .source = c.source, .kept = c.kept });
                }
                var arena: std.heap.ArenaAllocator = .init(alloc);
                defer arena.deinit();
                const has_build = [_]bool{ false, false, c.built, false };
                const found = try findWrongNeighbour(arena.allocator(), &entries, &has_build, project_root, sroot);
                try std.testing.expectEqual(c.want != true, found != null);
                if (found) |f| try std.testing.expectEqualStrings("one", entries[f.user].name);
                var sec: manifest.LockSection = undefined;
                sec.entries = .fromOwnedSlice(&entries);
                try std.testing.expectEqual(found != null, try mayHaveWrongNeighbour(alloc, project_root, &sec));
                // The resolver looks for the build files of the project in the working folder.
                if (c.project.len > 0) continue;
                const got = GraphResolver.requireOneVersionBesideUsers(&resolver, arena.allocator());
                if (c.want) |want| {
                    try std.testing.expectEqual(want, try got);
                    continue;
                }
                if (got) |_| return error.TestUnexpectedResult else |err| if (err != if (c.alone) FetchError.ResolutionDrift else FetchError.DependencyVersionConflict) return err;
                const tree = try store.packagePath(arena.allocator(), sroot, .lib, "one");
                const paths = try buildFilePaths(arena.allocator(), tree, ".quickpack/libs/one");
                try std.testing.expect(namesPlace(paths, ".quickpack/libs/base"));
            }
        }
    }.body, .{ &m, root, &cases });
    try std.testing.expect(runs >= 2);
}

test "error-path: bindEdge, bindEdgeReplay, resolvedByteSource" {
    const qsgate = @import("qsgate");
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(home);
    const host: release_fetch.PrebuiltHost = .{ .home_env = .{ .home = home } };
    const key_blob = "AAAAC3NzaC1lZDI1NTE5AAAAI" ++ @as([43]u8, @splat('A'));
    try tmp.dir.createDirPath(io, ".config/qpk");
    try tmp.dir.writeFile(io, .{ .sub_path = ".config/qpk/allowed_signers", .data = "trustedpub ssh-ed25519 " ++ key_blob ++ "\n" });

    const tag_commit: [40]u8 = @splat('1');
    const main_commit: [40]u8 = @splat('2');
    const listing = main_commit ++ "\tHEAD\n" ++ main_commit ++ "\trefs/heads/main\n" ++ tag_commit ++ "\trefs/tags/v1.0.0\n";
    var listings: GitListingCache = .{};
    defer listings.deinit(a);
    for ([_][]const u8{ "https://github.com/trustedpub/pkg.git", "https://github.com/stranger/pkg.git", "https://git.example.com/trustedpub/pkg.git" }) |url| {
        try listings.entries.put(a, try a.dupe(u8, url), try a.dupe(u8, listing));
    }
    var no_hf: HfRevisionCache = .{};
    defer no_hf.deinit(a);
    var empty = manifest.Lockfile.init(a);
    defer empty.deinit();

    const Bind = struct {
        fn dep(alloc: Allocator, source: []const u8, ref: []const u8, files: bool) !manifest.Manifest {
            const yaml = try std.fmt.allocPrint(alloc, "package:\n  name: app\n  version: 0.1.0\nlibs:\n  pkg:\n    {s}\n{s}{s}", .{
                source, ref, if (files) "    files:\n      - src\n" else "",
            });
            defer alloc.free(yaml);
            return manifest.Manifest.parseFromYaml(alloc, yaml);
        }

        fn run(alloc: Allocator, io_h: std.Io, m: *const manifest.Manifest, pins: []const manifest.DepSpec, h: release_fetch.PrebuiltHost, lock: *const manifest.Lockfile, git: *GitListingCache, hf: *HfRevisionCache) FetchError!ByteSource {
            var known: release_fetch.KnownPublishers = try .init(alloc, h);
            defer known.deinit(alloc);
            var bound = try bindEdge(alloc, io_h, lock, &m.deps.items[0], "base", "root:app", true, .{
                .publishers = &known,
                .pins = pins,
                .github_api_url = "off",
            }, git, hf, "", .{});
            defer bound.deinit(alloc);
            // The release is found by its tag, so an edge that needs one must carry it.
            if (bound.source == .signed_release and bound.tag == null) return FetchError.UnboundEdge;
            return bound.source;
        }
    };

    const refused = FetchError.UnsignedPublisherSource;
    const Row = struct { ref: []const u8, files: bool = false, known: FetchError!ByteSource, unknown: ByteSource = .unsigned_allowed };
    const rows = [_]Row{
        .{ .ref = "    version: \"^1.0.0\"\n", .known = .signed_release },
        .{ .ref = "    rev: v1.0.0\n", .known = .signed_release },
        .{ .ref = "    tag: v1.0.0\n", .known = .signed_release },
        .{ .ref = "    rev: main\n", .known = refused },
        .{ .ref = "", .known = refused },
        .{ .ref = "    rev: \"" ++ main_commit ++ "\"\n", .known = .named_commit, .unknown = .named_commit },
        .{ .ref = "    version: \"^1.0.0\"\n", .files = true, .known = refused },
        .{ .ref = "    rev: v1.0.0\n", .files = true, .known = refused },
        .{ .ref = "    rev: main\n", .files = true, .known = refused },
        .{ .ref = "    rev: \"" ++ tag_commit ++ "\"\n", .files = true, .known = .named_commit, .unknown = .named_commit },
        // `files:` that hold the package folder are a closure, and a release can hold one.
        .{ .ref = "    subdir: src\n    rev: v1.0.0\n", .files = true, .known = .signed_release },
        .{ .ref = "    subdir: src\n    rev: main\n", .files = true, .known = refused },
    };
    const Source = struct { text: []const u8, known: bool };
    const sources = [_]Source{
        .{ .text = "source: github\n    repo: trustedpub/pkg", .known = true },
        .{ .text = "source: github\n    repo: TrustedPub/pkg", .known = true },
        .{ .text = "source: git\n    url: https://github.com/trustedpub/pkg.git", .known = true },
        .{ .text = "source: github\n    repo: stranger/pkg", .known = false },
        .{ .text = "source: git\n    url: https://github.com/stranger/pkg.git", .known = false },
        .{ .text = "source: git\n    url: https://git.example.com/trustedpub/pkg.git", .known = false },
    };
    try listings.entries.put(a, try a.dupe(u8, "https://github.com/TrustedPub/pkg.git"), try a.dupe(u8, listing));
    for (sources) |s| for (rows) |row| {
        var m = try Bind.dep(a, s.text, row.ref, row.files);
        defer m.deinit();
        const got = Bind.run(a, io, &m, &.{}, host, &empty, &listings, &no_hf);
        const want: FetchError!ByteSource = if (s.known) row.known else row.unknown;
        std.testing.expectEqual(want, got) catch |err| {
            std.debug.print("{s}\n{s}files={}\n", .{ s.text, row.ref, row.files });
            return err;
        };
    };

    // A full commit in the user's manifest names it for other edges of the same repository only.
    var range = try Bind.dep(a, sources[0].text, "    version: \"^1.0.0\"\n", true);
    defer range.deinit();
    const pin_ref = "    subdir: other\n    rev: \"" ++ tag_commit ++ "\"\n";
    var same_repo = try Bind.dep(a, sources[2].text, pin_ref, false);
    defer same_repo.deinit();
    var other_repo = try Bind.dep(a, sources[3].text, pin_ref, false);
    defer other_repo.deinit();
    try std.testing.expectEqual(ByteSource.named_commit, try Bind.run(a, io, &range, same_repo.deps.items, host, &empty, &listings, &no_hf));
    try std.testing.expectError(refused, Bind.run(a, io, &range, other_repo.deps.items, host, &empty, &listings, &no_hf));

    // Without a ref, Quicksilver's own repository means the commit built into this qpk.
    if (manifest.isFullCommitSha(manifest.defaultHostRev())) {
        var own = try Bind.dep(a, "source: github\n    repo: quicksilver-ai/quicksilver", "", true);
        defer own.deinit();
        try std.testing.expectEqual(ByteSource.named_commit, try Bind.run(a, io, &own, &.{}, host, &empty, &listings, &no_hf));
    }

    var tagged = try Bind.dep(a, sources[0].text, rows[1].ref, false);
    defer tagged.deinit();
    var ranged = try Bind.dep(a, sources[0].text, rows[0].ref, false);
    defer ranged.deinit();
    var pinned = try Bind.dep(a, sources[0].text, rows[5].ref, false);
    defer pinned.deinit();
    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, io_h: std.Io, deps: [3]*const manifest.Manifest, h: release_fetch.PrebuiltHost, lock: *const manifest.Lockfile, git: *GitListingCache, hf: *HfRevisionCache) !void {
            var known: release_fetch.KnownPublishers = try .init(alloc, h);
            defer known.deinit(alloc);
            const tiers: BindTiers = .{ .publishers = &known, .github_api_url = "off" };
            for (deps[0..2]) |m| {
                var bound = try bindEdge(alloc, io_h, lock, &m.deps.items[0], "base", "root:app", true, tiers, git, hf, "", .{});
                bound.deinit(alloc);
            }
            _ = try resolvedByteSource(&deps[0].deps.items[0], tiers, "v1.0.0", "v1.0.0", "11");
            var replay = try bindEdgeReplay(alloc, lock, &deps[2].deps.items[0], "base", "root:app");
            replay.deinit(alloc);
        }
    }.body, .{ io, .{ &tagged, &ranged, &pinned }, host, &empty, &listings, &no_hf });
    try std.testing.expect(runs >= 2);
}

test "error-path: newestReleaseAlloc" {
    const runs = try @import("qsgate").run(struct {
        fn body(a: Allocator, io: std.Io) !void {
            const commit: [40]u8 = @splat('1');
            var git: GitListingCache = .{};
            defer git.deinit(a);
            {
                const key = try a.dupe(u8, "https://github.com/quicksilver-ai/pkg.git");
                errdefer a.free(key);
                const text = try a.dupe(u8, commit ++ "\trefs/heads/main\n" ++ commit ++ "\trefs/tags/v0.1.0\n" ++ commit ++ "\trefs/tags/v0.2.0\n" ++
                    commit ++ "\trefs/tags/v0.3.0-rc.1\n" ++ commit ++ "\trefs/tags/v0.4.0\n" ++ commit ++ "\trefs/tags/tool-v0.8.10\n" ++ commit ++ "\trefs/tags/bare-v1.0.0\n");
                errdefer a.free(text);
                try git.entries.put(a, key, text);
            }
            var releases: release_fetch.ReleaseListingCache = .{};
            defer releases.deinit(a);
            {
                // The newest tag, v0.4.0, has no release, and `bare` has only a tag.
                var list: std.ArrayListUnmanaged(release_fetch.PublicRelease) = .empty;
                errdefer {
                    for (list.items) |*r| r.deinit(a);
                    list.deinit(a);
                }
                for ([_][]const u8{ "v0.1.0", "v0.3.0-rc.1", "v0.2.0", "tool-v0.8.10" }) |tag| {
                    try list.ensureUnusedCapacity(a, 1);
                    list.appendAssumeCapacity(.{ .tag = try a.dupe(u8, tag) });
                }
                const key = try a.dupe(u8, "https://api.github.com\x00quicksilver-ai/pkg");
                errdefer a.free(key);
                try releases.entries.ensureUnusedCapacity(a, 1);
                releases.entries.putAssumeCapacity(key, .{ .releases = try list.toOwnedSlice(a) });
            }
            const known: release_fetch.KnownPublishers = .{ .host = .{}, .load_error = null };
            for ([_]struct { []const u8, ?[]const u8, ?[]const u8 }{
                .{ "quicksilver-ai/pkg", null, "0.2.0" },
                .{ "quicksilver-ai/pkg", "packages/tool", "0.8.10" },
                .{ "quicksilver-ai/pkg", "packages/bare", null },
                .{ "stranger/pkg", null, null },
            }) |row| {
                const dep: manifest.DepSpec = .{
                    .name = @constCast(if (row[1]) |folder| std.fs.path.basename(folder) else "pkg"),
                    .source = .github,
                    .repo = @constCast(row[0]),
                    .subdir = if (row[1]) |folder| @constCast(folder) else null,
                };
                const got = try newestReleaseAlloc(a, io, &dep, &known, &git, &releases, null, .{});
                defer if (got) |version| a.free(version);
                try std.testing.expectEqualDeep(row[2], @as(?[]const u8, got));
            }
        }
    }.body, .{std.testing.io});
    try std.testing.expect(runs >= 2);
}

test "afterCommit: every error but OutOfMemory is a note (#1809)" {
    try afterCommit({}, "ok", process_scope.here(&.{.{ .id = .gc }}));
    try afterCommit(error.AccessDenied, "could not clean up", process_scope.here(&.{.{ .id = .gc }}));
    try std.testing.expectError(error.OutOfMemory, afterCommit(error.OutOfMemory, "oom", process_scope.here(&.{.{ .id = .gc }})));
}

test "error-path: openGenerationWriteLinksLater, openGenerationWrite, openGenerationRead, recoverProject, reconcileUserScopeFromLiveStore, publishGeneration, runPostPublishStoreMaintenance, discardUnusedSlot, reportRollback, extractArchiveRootInStagingWithLimits, extractVerifiedTarballToDir, validateArchiveWithLimits, validateArchiveWithLimitsAndEnv, validateMembersWithLimits, verifyFrozenSectionReleasePins" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const prev_cwd = try std.process.currentPathAlloc(io, gpa);
    defer gpa.free(prev_cwd);
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(tmp_abs);
    try fsopen.changeDirPath(gpa, tmp_abs);
    defer fsopen.changeDirPath(gpa, prev_cwd) catch {};

    const runs = try qsgate.run(struct {
        fn runAll(a: Allocator, io_h: std.Io) !void {
            {
                var gwl = try openGenerationWriteLinksLater(a, io_h, .{});
                gwl.deinit();
                var gwe = try openGenerationWrite(a, io_h, .{}, null);
                defer gwe.deinit();
                try runPostPublishStoreMaintenance(a, a, .{}, false, &.{});
                var slot_dir = try fsopen.makeDirBeneath(a, fsopen.CWD, ".qpk-history/ep1-slot", .{ .source = .project, .max_bytes = 0 });
                slot_dir.close();
                defer fsopen.deleteRelTreeBestEffort(a, ".qpk-history/ep1-slot");
                try discardUnusedSlot(a, ".qpk-history/ep1-slot");
                var report_arena = std.heap.ArenaAllocator.init(a);
                defer report_arena.deinit();
                const after = manifest.Lockfile.init(report_arena.allocator());
                try reportRollback(report_arena.allocator(), "version: 5\nsections: {}\n", &after, .{ .entries = &.{}, .key = null });
                var stg_dir = try fsopen.makeDirBeneath(a, fsopen.CWD, ".qpk-history/ep1-stg", .{ .source = .project, .max_bytes = 0 });
                stg_dir.close();
                defer fsopen.deleteRelTreeBestEffort(a, ".qpk-history/ep1-stg");
                const empty_lock = "version: 5\nsections: {}\n";
                try activation.writeFileDurable(a, io_h, ".qpk-history/ep1-stg/.qpk-lock", empty_lock);
                _ = try publishGeneration(
                    a,
                    io_h,
                    &gwe,
                    ".qpk-history/ep1-stg",
                    .{ .replace = .{ .bytes = empty_lock, .prior_payload_path = null } },
                    .{},
                    .{},
                    null,
                    &.{},
                    true,
                    null,
                );
            }
            {
                var gr = try openGenerationRead(a, io_h);
                gr.deinit();
            }
            _ = try recoverProject(a, io_h, .{}, null);
            _ = try reconcileUserScopeFromLiveStore(a, io_h, .{}, null, false);
            if (extractArchiveRootInStagingWithLimits(a, io_h, "missing.unknown", "out", "demo", ".staging", .{}, false)) |_| {} else |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
            }
            if (extractVerifiedTarballToDir(a, io_h, "missing.unknown", "out", "demo", ".staging", .{})) |_| {} else |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
            }
            if (validateArchiveWithLimits(a, io_h, "-bad", false, .{})) |_| {} else |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
            }
            if (validateArchiveWithLimitsAndEnv(a, io_h, "-bad", false, .{}, .{})) |_| {} else |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
            }
            try validateMembersWithLimits(a, "pkg/f\n", "-rw-r--r-- 0 0 4 2026-12-16 10:00 f\n", false, .{});
            var empty_sec: manifest.LockSection = .{
                .key = @constCast("cpu/macos/arm64"),
                .backend = @constCast("cpu"),
                .os = @constCast("macos"),
                .arch = @constCast("arm64"),
            };
            try verifyFrozenSectionReleasePins(a, io_h, &empty_sec, .{ .os = "macos", .arch = "arm64", .backend = "cpu" }, false, null, .{});
        }
    }.runAll, .{io});
    try std.testing.expect(runs >= 2);
}

test "error-path: keptEntriesProven, unsealAfterRollback" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const prev_cwd = try std.process.currentPathAlloc(io, gpa);
    defer gpa.free(prev_cwd);
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(tmp_abs);
    try tmp.dir.writeFile(io, .{ .sub_path = manifest.MANIFEST_FILE, .data = "package:\n  name: app\n" });
    try fsopen.changeDirPath(gpa, tmp_abs);
    defer fsopen.changeDirPath(gpa, prev_cwd) catch {};

    const runs = try @import("qsgate").run(struct {
        fn body(alloc: Allocator, io_h: std.Io) !void {
            var arena: std.heap.ArenaAllocator = .init(alloc);
            defer arena.deinit();
            const a = arena.allocator();
            var gen = try openGenerationWrite(a, io_h, .{}, null);
            defer gen.deinit();
            var lf = manifest.Lockfile.init(a);
            var sec = try manifest.LockSection.initCopy(a, "cpu/macos/arm64", "cpu", "macos", "arm64");
            try std.testing.expect(try keptEntriesProven(a, io_h, &gen, &lf, null, .{}));
            try std.testing.expect(try keptEntriesProven(a, io_h, &gen, &lf, &sec, .{}));
            try sec.entries.append(a, .{
                .name = try a.dupe(u8, "dep"),
                .kind = .lib,
                .source = .path,
                .resolved = try a.dupe(u8, "path:../dep"),
                .base_identity_sha256 = try a.dupe(u8, manifest.BASE_INPUTS_PREFIX ++ "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"),
                .sha256 = try a.dupe(u8, manifest.TREE_DIGEST_PREFIX ++ "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
            });
            try sec.entries.items[0].addEdge(a, .{ .from = try a.dupe(u8, "root:app"), .want = try a.dupe(u8, "*") });
            var m = try manifest.Manifest.parseFromYaml(a, "package:\n  name: app\n");
            sec.resolution = try sec.fingerprint(a, &m, false, try manifest.LockSection.prepareInputsInDir(&m, fsopen.CWD));
            try std.testing.expect(try keptEntriesProven(a, io_h, &gen, &lf, &sec, .{}));
            try lf.upsertSection(try sec.clone(a));
            try unsealAfterRollback(a, &gen, &lf);
            try std.testing.expect(lf.sections.items[0].resolution != null);

            lf.sections.items[0].resolution = @splat('0');
            try std.testing.expect(!try keptEntriesProven(a, io_h, &gen, &lf, &lf.sections.items[0], .{}));
            try unsealAfterRollback(a, &gen, &lf);
            try std.testing.expect(lf.sections.items[0].resolution == null);
        }
    }.body, .{io});
    try std.testing.expect(runs >= 2);
}

test "error-path: compareWithLock, confirmCommit, fitsUnderOtherUmask" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "tree");
    try tmp.dir.writeFile(io, .{ .sub_path = "tree/data", .data = "x\n" });
    const tree = try tmp.dir.realPathFileAlloc(io, "tree", gpa);
    defer gpa.free(tree);

    const runs = try @import("qsgate").run(struct {
        const commit = "abababababababababababababababababababab";
        const locked = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        const derived = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        const url = "https://fixture.local/dep.git";

        fn section(a: Allocator, digest: ?[]const u8, want: []const u8, tag: ?[]const u8) !manifest.LockSection {
            var sec = try manifest.LockSection.initCopy(a, "cpu/macos/arm64", "cpu", "macos", "arm64");
            try sec.entries.append(a, .{
                .name = try a.dupe(u8, "dep"),
                .kind = .lib,
                .source = .git,
                .resolved = try a.dupe(u8, "git+" ++ url),
                .commit = try a.dupe(u8, commit),
                .sha256 = try a.dupe(u8, digest orelse derived),
                .prepared_sha256 = if (digest) |d| try std.fmt.allocPrint(a, "{s}{s}", .{ manifest.TREE_DIGEST_PREFIX, d }) else null,
            });
            try sec.entries.items[0].addEdge(a, .{
                .from = try a.dupe(u8, "root:app"),
                .want = try a.dupe(u8, want),
                .tag = if (tag) |t| try a.dupe(u8, t) else null,
            });
            return sec;
        }

        fn body(alloc: Allocator, io_h: std.Io, dir: []const u8) !void {
            var arena: std.heap.ArenaAllocator = .init(alloc);
            defer arena.deinit();
            const a = arena.allocator();
            var git: GitListingCache = .{};
            defer git.deinit(alloc);
            {
                const key = try alloc.dupe(u8, url);
                errdefer alloc.free(key);
                const text = try alloc.dupe(u8, commit ++ "\trefs/tags/v1.0.0\n1111111111111111111111111111111111111111\trefs/tags/v2.0.0\n");
                errdefer alloc.free(text);
                try git.entries.put(alloc, key, text);
            }
            const Row = struct { was: ?[]const u8 = locked, unread: bool = false, digest: []const u8 = locked, want: []const u8 = "rev:main", tag: ?[]const u8 = null, umask: bool = false, gives: error{LockedCommitMismatch}!bool = true };
            for ([_]Row{
                .{},
                .{ .digest = derived, .gives = error.LockedCommitMismatch },
                .{ .digest = derived, .umask = true },
                .{ .digest = derived, .want = "rev:" ++ commit },
                .{ .digest = derived, .want = "^1.0.0", .tag = "v1.0.0" },
                .{ .want = "^2.0.0", .tag = "v2.0.0", .gives = error.LockedCommitMismatch },
                // The tag is gone, so the files decide.
                .{ .want = "^3.0.0", .tag = "v3.0.0" },
                .{ .digest = derived, .want = "^3.0.0", .tag = "v3.0.0", .gives = error.LockedCommitMismatch },
                // Without a digest in the lock, only a tag or a full commit confirms.
                .{ .was = null, .gives = error.LockedCommitMismatch },
                .{ .was = null, .want = "^1.0.0", .tag = "v1.0.0" },
                .{ .unread = true, .gives = false },
            }) |row| {
                const was = try section(a, row.was, row.want, row.tag);
                const now = try section(a, row.digest, row.want, row.tag);
                var compared: ComparedFiles = .{ .allocator = a, .archive_unread = row.unread };
                if (row.umask) try compared.other_umask.append(a, derived.*);
                const got: anyerror!bool = compareWithLock(alloc, io_h, was.entries.items, now.entries.items, &compared, &git, .{});
                if (got) |_| {} else |err| if (err == error.OutOfMemory) return err;
                try std.testing.expectEqual(@as(anyerror!bool, row.gives), got);
            }
            for ([_]struct { []const u8, ?[]const u8, Confirmed }{
                .{ "rev:main", null, .no },
                .{ "rev:" ++ commit, null, .yes },
                .{ "^1.0.0", "v1.0.0", .yes },
                .{ "^3.0.0", "v3.0.0", .no },
            }) |row| {
                const sec = try section(a, locked, row[0], row[1]);
                const e = &sec.entries.items[0];
                try std.testing.expectEqual(row[2], try confirmCommit(alloc, io_h, e.name, e.resolved, commit, e.edges.items, &git, .{}, false));
            }
            const own = try sha256Path(alloc, dir);
            try std.testing.expect(try fitsUnderOtherUmask(alloc, dir, &own));
            try std.testing.expect(!try fitsUnderOtherUmask(alloc, dir, locked));
        }
    }.body, .{ io, tree });
    try std.testing.expect(runs >= 2);
}

test "error-path: readNoticesFileOptional, joinProjectRootFileAlloc, syncProjectAttributionFiles" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root_abs);
    const out_file = try std.fmt.allocPrint(gpa, "{s}/sample.md", .{root_abs});
    defer gpa.free(out_file);

    // Larger than any single licence file that qpk reads (#2362).
    const long = try gpa.alloc(u8, license.LICENSE_FILE_MAX_BYTES + 1);
    defer gpa.free(long);
    @memset(long, 'x');
    try writeNoticesFile(gpa, out_file, long);
    const long_back = (try readNoticesFileOptional(gpa, out_file)).?;
    defer gpa.free(long_back);
    try std.testing.expect(std.mem.eql(u8, long, long_back));
    try writeNoticesFile(gpa, out_file, "updated\n");
    const read_back = (try readNoticesFileOptional(gpa, out_file)).?;
    defer gpa.free(read_back);
    try std.testing.expectEqualStrings("updated\n", read_back);

    try tmp.dir.createDirPath(io, "store/libs/dep");
    try tmp.dir.writeFile(io, .{ .sub_path = "store/libs/dep/LICENSE", .data = "MIT License\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "store/libs/dep/CITATION.cff", .data = "cff-version: 1.2.0\ntitle: Dep\n" });
    const store_abs = try std.fmt.allocPrint(gpa, "{s}/store", .{root_abs});
    defer gpa.free(store_abs);
    const d0 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    var lf = manifest.Lockfile.init(gpa);
    defer lf.deinit();
    try lf.entries.append(gpa, .{
        .name = try gpa.dupe(u8, "dep"),
        .kind = .lib,
        .source = .path,
        .resolved = try gpa.dupe(u8, "path:../dep"),
        .base_identity_sha256 = try gpa.dupe(u8, manifest.BASE_INPUTS_PREFIX ++ d0),
        .sha256 = try gpa.dupe(u8, d0),
    });

    const runs = try qsgate.run(struct {
        fn body(a: Allocator, io_h: std.Io, proj_root: []const u8, file_p: []const u8, st_abs: []const u8, ents: []const manifest.LockEntry) !void {
            const joined = try joinProjectRootFileAlloc(a, proj_root, license.CITATIONS_FILE);
            a.free(joined);
            const cur = try readNoticesFileOptional(a, file_p);
            if (cur) |c| a.free(c);
            var res: AttributionSyncResult = .{};
            try syncProjectAttributionFiles(a, io_h, proj_root, "demo", "0.1.0", null, null, &.{}, true, &res);
            var ost = try store.Store.openRoot(a, st_abs);
            defer ost.deinit(a);
            const st = switch (ost) {
                .ok => |*s| s,
                else => return error.IoFailed,
            };
            try syncProjectAttributionFiles(a, io_h, proj_root, "demo", "0.1.0", null, st, ents, false, &res);
        }
    }.body, .{ io, root_abs, out_file, store_abs, lf.entries.items });
    try std.testing.expect(runs >= 2);

    // Files that are right already are not written again.
    var opened_store = try store.Store.openRoot(gpa, store_abs);
    defer opened_store.deinit(gpa);
    var res: AttributionSyncResult = .{};
    try syncProjectAttributionFiles(gpa, io, root_abs, "demo", "0.1.0", null, &opened_store.ok, lf.entries.items, false, &res);
    try std.testing.expect(!res.notices_written and !res.citations_written);

    // A file that cannot be read stops the sync before the other one is written, and is named.
    try tmp.dir.writeFile(io, .{ .sub_path = license.NOTICES_FILE, .data = "old\n" });
    try tmp.dir.deleteFile(io, license.CITATIONS_FILE);
    try tmp.dir.symLink(io, "sample.md", license.CITATIONS_FILE, .{});
    try std.testing.expectError(fsopen.Error.IsSymlink, syncProjectAttributionFiles(gpa, io, root_abs, "demo", "0.1.0", null, &opened_store.ok, lf.entries.items, false, &res));
    try std.testing.expectEqualStrings(license.CITATIONS_FILE, res.file);
    try std.testing.expect(!res.notices_written);
    const kept = try tmp.dir.readFileAlloc(io, license.NOTICES_FILE, gpa, .limited(1024));
    defer gpa.free(kept);
    try std.testing.expectEqualStrings("old\n", kept);
}
