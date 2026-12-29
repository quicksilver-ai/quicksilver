// SPDX-License-Identifier: Apache-2.0
//! Fail-closed directory walker for `tools/zigcheck/`.
//!
//! In a git checkout the sources are what git tracks or reports as new and not ignored (`GitSources`), so build
//! output is never read, at any depth, while a committed file inside such a folder still is.
//! Without `.git` at `root_dir` (archives, fixtures) everything is walked except `.git`, `zig-out`, `.zig-cache`,
//! and `.quickpack` at the root level (`rel_prefix.len == 0`). Nested folders with those names are walked normally.
//! In both cases an optional active Zig toolchain root directory passed by `build.zig` is skipped at the root level.
//! - `.zig` extensions are matched case-insensitively (e.g. `.ZIG` on APFS is walked).
//! - `.unknown` entries (`DT_UNKNOWN` on filesystems without `d_type`) are `lstat`-classified via
//!   `statFile(..., .{ .follow_symlinks = false })` and fail closed with `ZC-READ` if unreadable or
//!   still `.unknown`.
//! - Symlinked directories and symlinked `*.zig` files emit `ZC-SYMLINK` (other symlinks ignored).
//! - Unreadable directories/files or non-regular `*.zig` entries (e.g. FIFOs) emit `ZC-READ`.
//! - Files over 16 MiB emit `ZC-BYTES`.

const std = @import("std");
const root = @import("root.zig");
const mlx_attribution = @import("mlx_attribution.zig");
const roots = @import("roots.zig");

pub const MAX_FILE_BYTES: usize = 16 * 1024 * 1024;

pub const ReadFileResult = union(enum) {
    ok: []u8,
    too_large,
    read_err: anyerror,
};

/// Single-owner bounded file reader shared by `walk.zig` and `resolved_graph.zig` (#467).
/// Reads up to `MAX_FILE_BYTES + 1` bytes so files of exact size `MAX_FILE_BYTES` (16 MiB)
/// succeed and only files strictly over `MAX_FILE_BYTES` return `.too_large`.
pub fn readFileLimited(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
) std.mem.Allocator.Error!ReadFileResult {
    const raw = std.Io.Dir.cwd().readFileAlloc(
        io,
        path,
        allocator,
        .limited(MAX_FILE_BYTES + 1),
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.StreamTooLong => return .too_large,
        else => return .{ .read_err = err },
    };
    if (raw.len > MAX_FILE_BYTES) {
        allocator.free(raw);
        return .too_large;
    }
    return .{ .ok = raw };
}

pub const SKIP_ROOT_DIRS = [_][]const u8{
    ".git",
    "zig-out",
    ".zig-cache",
    ".quickpack",
};

pub const WalkOptions = struct {
    /// Optional single root-level directory name to skip (used by `build.zig` when the active
    /// Zig toolchain itself is unpacked directly inside the repo root in CI).
    extra_skip_root_dir: ?[]const u8 = null,
    /// When true, a missing `root_dir` (`error.FileNotFound`) yields an empty tree instead of `ZC-READ`.
    allow_missing_root: bool = false,
    /// When false, walk the filesystem directly without querying `git` (for gitignored vendored dirs).
    use_git_sources: bool = true,
};

pub const WalkedFile = struct {
    rel_path: []u8,
    bytes: []u8,

    pub fn deinit(self: *WalkedFile, allocator: std.mem.Allocator) void {
        allocator.free(self.rel_path);
        allocator.free(self.bytes);
    }
};

pub const WalkResult = struct {
    files: std.ArrayListUnmanaged(WalkedFile) = .empty,
    /// All regular `build.zig.zon` files at any depth, sorted by `rel_path`.
    zon_files: std.ArrayListUnmanaged(WalkedFile) = .empty,
    /// All regular files walked (repo-relative paths, sorted).
    all_files: std.ArrayListUnmanaged([]u8) = .empty,
    /// All directories walked (repo-relative paths, sorted).
    all_dirs: std.ArrayListUnmanaged([]u8) = .empty,
    attr_files: std.ArrayListUnmanaged(WalkedFile) = .empty,
    mlx_kernel_names: std.ArrayListUnmanaged([]const u8) = .empty,
    root_zon_read_failed: bool = false,
    /// A package root of `roots.tsv` is at the top level.
    has_package_root: bool = false,
    /// Folders and regular files directly under a package root, as repo-relative paths (`packages/quickpack`).
    package_dirs: std.ArrayListUnmanaged([]u8) = .empty,
    package_files: std.ArrayListUnmanaged([]u8) = .empty,

    pub fn deinit(self: *WalkResult, allocator: std.mem.Allocator) void {
        for (self.files.items) |*f| f.deinit(allocator);
        self.files.deinit(allocator);
        for (self.zon_files.items) |*z| z.deinit(allocator);
        self.zon_files.deinit(allocator);
        for (self.all_files.items) |f| allocator.free(f);
        self.all_files.deinit(allocator);
        for (self.all_dirs.items) |d| allocator.free(d);
        self.all_dirs.deinit(allocator);
        for (self.attr_files.items) |*f| f.deinit(allocator);
        self.attr_files.deinit(allocator);
        for (self.mlx_kernel_names.items) |n| allocator.free(n);
        self.mlx_kernel_names.deinit(allocator);
        for (self.package_dirs.items) |d| allocator.free(d);
        self.package_dirs.deinit(allocator);
        for (self.package_files.items) |f| allocator.free(f);
        self.package_files.deinit(allocator);
    }
};

fn isSkippedRootDir(name: []const u8, have_git: bool, opts: WalkOptions) bool {
    // With git, a listed folder holds sources whatever its name is.
    if (!have_git) for (SKIP_ROOT_DIRS) |skip| {
        if (std.mem.eql(u8, name, skip)) return true;
    };
    if (opts.extra_skip_root_dir) |extra| {
        if (std.mem.eql(u8, name, extra)) return true;
    }
    return false;
}

/// Case-insensitive `.zig` suffix check so `.ZIG` / `.Zig` on case-insensitive filesystems
/// cannot evade the checker while still being resolved by `@import("...zig")`.
pub fn isZigFilename(name: []const u8) bool {
    return name.len >= 4 and std.ascii.eqlIgnoreCase(name[name.len - 4 ..], ".zig");
}

/// Resolves an `.unknown` directory-entry kind via `lstat` (`follow_symlinks = false`).
/// Exposed for unit testing of filesystems without `d_type` (F4).
pub fn resolveEntryKind(
    dir: std.Io.Dir,
    io: std.Io,
    name: []const u8,
    kind: std.Io.File.Kind,
) !std.Io.File.Kind {
    if (kind != .unknown) return kind;
    const st = try dir.statFile(io, name, .{ .follow_symlinks = false });
    return st.kind;
}

/// The sources git knows: tracked files plus new files that no ignore rule matches. Keys are ASCII-lowercase, because
/// on a case-insensitive filesystem the name on disk can differ from the name in the index.
const GitSources = struct {
    files: std.StringHashMapUnmanaged(void) = .empty,
    dirs: std.StringHashMapUnmanaged(void) = .empty,
    arena: std.heap.ArenaAllocator,

    fn deinit(self: *GitSources) void {
        self.arena.deinit();
    }

    fn addPath(self: *GitSources, raw: []const u8) std.mem.Allocator.Error!void {
        const a = self.arena.allocator();
        // `git ls-files --others` reports a nested repository as `dir/`, without its files.
        const path = try std.ascii.allocLowerString(a, std.mem.trimEnd(u8, raw, "/"));
        try self.files.put(a, path, {});
        var parent = std.fs.path.dirname(path);
        while (parent) |p| : (parent = std.fs.path.dirname(p)) try self.dirs.put(a, p, {});
    }

    const Match = enum { skip, walk, walk_whole };

    fn match(self: *GitSources, allocator: std.mem.Allocator, rel_path: []const u8, kind: std.Io.File.Kind) std.mem.Allocator.Error!Match {
        const key = try std.ascii.allocLowerString(allocator, rel_path);
        defer allocator.free(key);
        if (self.files.contains(key)) return if (kind == .directory) .walk_whole else .walk;
        if (self.dirs.contains(key)) return .walk;
        // Git and the filesystem can spell a non-ASCII name differently, so such a name is always read.
        for (rel_path) |c| if (!std.ascii.isAscii(c)) return .walk_whole;
        return .skip;
    }
};

/// Returns null when `root_dir` is not a git checkout. When git fails in a checkout, reports `ZC-READ` and returns null.
fn listGitSources(
    allocator: std.mem.Allocator,
    io: std.Io,
    root_dir: []const u8,
    report: *root.Report,
) !?GitSources {
    const dot_git = try std.fmt.allocPrint(allocator, "{s}/.git", .{root_dir});
    defer allocator.free(dot_git);
    _ = resolveEntryKind(std.Io.Dir.cwd(), io, dot_git, .unknown) catch return null;

    const res = std.process.run(allocator, io, .{
        .argv = &.{ "git", "-C", root_dir, "ls-files", "-z", "--cached", "--others", "--exclude-standard" },
        .stdout_limit = .limited(MAX_FILE_BYTES),
        .stderr_limit = .limited(64 * 1024),
    }) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        try report.addFinding(allocator, ".", 1, 1, "ZC-READ", "cannot run git ls-files", "");
        return null;
    };
    defer allocator.free(res.stdout);
    defer allocator.free(res.stderr);
    if (res.term != .exited or res.term.exited != 0) {
        try report.addFinding(allocator, ".", 1, 1, "ZC-READ", "git ls-files failed", "");
        return null;
    }
    var out: GitSources = .{ .arena = .init(allocator) };
    errdefer out.deinit();
    var it = std.mem.tokenizeScalar(u8, res.stdout, 0);
    while (it.next()) |path| try out.addPath(path);
    return out;
}

fn lessThanWalkedFile(_: void, a: WalkedFile, b: WalkedFile) bool {
    return std.mem.order(u8, a.rel_path, b.rel_path) == .lt;
}

fn lessThanName(_: void, a: []u8, b: []u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

fn lessThanSlice(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

fn walkDir(
    allocator: std.mem.Allocator,
    io: std.Io,
    root_dir: []const u8,
    rel_prefix: []const u8,
    opts: WalkOptions,
    sources: ?*GitSources,
    out: *WalkResult,
    report: *root.Report,
) !void {
    const fs_dir = if (rel_prefix.len == 0)
        try allocator.dupe(u8, root_dir)
    else
        try std.fmt.allocPrint(allocator, "{s}/{s}", .{ root_dir, rel_prefix });
    defer allocator.free(fs_dir);

    var dir = std.Io.Dir.cwd().openDir(io, fs_dir, .{ .iterate = true }) catch |err| {
        if (rel_prefix.len == 0 and opts.allow_missing_root and err == error.FileNotFound) return;
        const msg = try std.fmt.allocPrint(allocator, "cannot open directory: {s}", .{@errorName(err)});
        defer allocator.free(msg);
        try report.addFinding(allocator, if (rel_prefix.len == 0) "." else rel_prefix, 1, 1, "ZC-READ", msg, "");
        return;
    };
    defer dir.close(io);

    var it = dir.iterate();
    while (true) {
        const opt_entry = it.next(io) catch |err| {
            const msg = try std.fmt.allocPrint(allocator, "cannot iterate directory: {s}", .{@errorName(err)});
            defer allocator.free(msg);
            try report.addFinding(allocator, if (rel_prefix.len == 0) "." else rel_prefix, 1, 1, "ZC-READ", msg, "");
            return;
        };
        const entry = opt_entry orelse break;

        const child_rel = if (rel_prefix.len == 0)
            try allocator.dupe(u8, entry.name)
        else
            try std.fmt.allocPrint(allocator, "{s}/{s}", .{ rel_prefix, entry.name });
        defer allocator.free(child_rel);

        // Decide before the entry is classified: git lists no directories, so ignored entries need no lstat.
        const match: GitSources.Match = if (sources) |src| try src.match(allocator, child_rel, entry.kind) else .walk_whole;
        if (match == .skip) continue;

        const is_zon = std.mem.eql(u8, entry.name, "build.zig.zon");
        const is_root_zon = rel_prefix.len == 0 and is_zon;
        const in_package_root = roots.kindOf(rel_prefix) == .package;

        const kind = resolveEntryKind(dir, io, entry.name, entry.kind) catch |err| {
            if (is_root_zon) out.root_zon_read_failed = true;
            const msg = try std.fmt.allocPrint(allocator, "cannot stat directory entry: {s}", .{@errorName(err)});
            defer allocator.free(msg);
            try report.addFinding(allocator, child_rel, 1, 1, "ZC-READ", msg, "");
            continue;
        };

        // Without git, only skip build/VCS directories at the repository root (F3).
        if (rel_prefix.len == 0 and kind == .directory and isSkippedRootDir(entry.name, sources != null, opts)) continue;

        const child_fs = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ root_dir, child_rel });
        defer allocator.free(child_fs);

        switch (kind) {
            .directory => {
                if (is_zon) {
                    if (is_root_zon) out.root_zon_read_failed = true;
                    try report.addFinding(allocator, child_rel, 1, 1, "ZC-READ", "non-regular build.zig.zon entry (directory) is forbidden", "");
                    continue;
                }
                {
                    const dir_rel_owned = try allocator.dupe(u8, child_rel);
                    errdefer allocator.free(dir_rel_owned);
                    try out.all_dirs.append(allocator, dir_rel_owned);
                }
                if (rel_prefix.len == 0 and roots.kindOf(entry.name) == .package) {
                    out.has_package_root = true;
                } else if (in_package_root) {
                    const dir_owned = try allocator.dupe(u8, child_rel);
                    errdefer allocator.free(dir_owned);
                    try out.package_dirs.append(allocator, dir_owned);
                }
                const child_sources = if (match == .walk_whole) null else sources;
                try walkDir(allocator, io, root_dir, child_rel, opts, child_sources, out, report);
            },
            .sym_link => {
                if (is_zon) {
                    if (is_root_zon) out.root_zon_read_failed = true;
                    try report.addFinding(allocator, child_rel, 1, 1, "ZC-SYMLINK", "symlinked build.zig.zon is forbidden", "");
                    continue;
                }
                if (isZigFilename(entry.name)) {
                    try report.addFinding(allocator, child_rel, 1, 1, "ZC-SYMLINK", "symlinked .zig file is forbidden", "");
                    continue;
                }
                // Check whether the symlink targets a directory (fail closed on loops/access errors too).
                if (std.Io.Dir.cwd().openDir(io, child_fs, .{})) |opened_dir| {
                    var d = opened_dir;
                    d.close(io);
                    try report.addFinding(allocator, child_rel, 1, 1, "ZC-SYMLINK", "symlinked directory is forbidden", "");
                } else |err| switch (err) {
                    error.NotDir, error.FileNotFound => {},
                    error.SymLinkLoop => {
                        try report.addFinding(allocator, child_rel, 1, 1, "ZC-SYMLINK", "symlink loop in walked tree", "");
                    },
                    else => {
                        const msg = try std.fmt.allocPrint(allocator, "cannot inspect symlink: {s}", .{@errorName(err)});
                        defer allocator.free(msg);
                        try report.addFinding(allocator, child_rel, 1, 1, "ZC-READ", msg, "");
                    },
                }
            },
            .file => {
                {
                    const file_rel_owned = try allocator.dupe(u8, child_rel);
                    errdefer allocator.free(file_rel_owned);
                    try out.all_files.append(allocator, file_rel_owned);
                }
                if (is_zon) {
                    switch (try readFileLimited(allocator, io, child_fs)) {
                        .ok => |b| {
                            errdefer allocator.free(b);
                            const rel_owned = try allocator.dupe(u8, child_rel);
                            errdefer allocator.free(rel_owned);
                            try out.zon_files.append(allocator, .{ .rel_path = rel_owned, .bytes = b });
                        },
                        .too_large => {
                            if (is_root_zon) out.root_zon_read_failed = true;
                            try report.addFinding(allocator, child_rel, 1, 1, "ZC-BYTES", "file exceeds 16 MiB limit", "");
                        },
                        .read_err => |err| {
                            if (is_root_zon) out.root_zon_read_failed = true;
                            const msg = try std.fmt.allocPrint(allocator, "cannot read file: {s}", .{@errorName(err)});
                            defer allocator.free(msg);
                            try report.addFinding(allocator, child_rel, 1, 1, "ZC-READ", msg, "");
                        },
                    }
                    continue;
                }
                if (in_package_root) {
                    const file_owned = try allocator.dupe(u8, child_rel);
                    errdefer allocator.free(file_owned);
                    try out.package_files.append(allocator, file_owned);
                }
                if (mlx_attribution.isVendoredMlxKernelPath(child_rel)) {
                    const bn = try allocator.dupe(u8, entry.name);
                    errdefer allocator.free(bn);
                    try out.mlx_kernel_names.append(allocator, bn);
                }
                const want_zig = isZigFilename(entry.name);
                const want_attr = mlx_attribution.wantsFileBytes(child_rel);
                if (!want_zig and !want_attr) continue;
                const raw = switch (try readFileLimited(allocator, io, child_fs)) {
                    .ok => |b| b,
                    .too_large => {
                        try report.addFinding(allocator, child_rel, 1, 1, "ZC-BYTES", "file exceeds 16 MiB limit", "");
                        continue;
                    },
                    .read_err => |err| {
                        const msg = try std.fmt.allocPrint(allocator, "cannot read file: {s}", .{@errorName(err)});
                        defer allocator.free(msg);
                        try report.addFinding(allocator, child_rel, 1, 1, "ZC-READ", msg, "");
                        continue;
                    },
                };
                errdefer allocator.free(raw);
                const rel_owned = try allocator.dupe(u8, child_rel);
                errdefer allocator.free(rel_owned);
                if (want_zig) {
                    try out.files.append(allocator, .{ .rel_path = rel_owned, .bytes = raw });
                } else {
                    try out.attr_files.append(allocator, .{ .rel_path = rel_owned, .bytes = raw });
                }
            },
            .unknown => {
                if (is_root_zon) out.root_zon_read_failed = true;
                try report.addFinding(allocator, child_rel, 1, 1, "ZC-READ", "directory entry has unknown kind after stat", "");
            },
            else => {
                if (is_zon) {
                    if (is_root_zon) out.root_zon_read_failed = true;
                    const msg = try std.fmt.allocPrint(allocator, "non-regular build.zig.zon entry ({s}) is forbidden", .{@tagName(kind)});
                    defer allocator.free(msg);
                    try report.addFinding(allocator, child_rel, 1, 1, "ZC-READ", msg, "");
                    continue;
                }
                if (isZigFilename(entry.name)) {
                    const msg = try std.fmt.allocPrint(allocator, "non-regular .zig entry ({s}) is forbidden", .{@tagName(kind)});
                    defer allocator.free(msg);
                    try report.addFinding(allocator, child_rel, 1, 1, "ZC-READ", msg, "");
                }
            },
        }
    }
}

/// Walks `root_dir`, collecting regular `.zig` files plus root `build.zig.zon` and direct
/// `packages/` entries in deterministic sorted order, recording `ZC-SYMLINK`, `ZC-READ`, and
/// oversize `ZC-BYTES` findings in `report`.
pub fn collectTree(
    allocator: std.mem.Allocator,
    io: std.Io,
    root_dir: []const u8,
    opts: WalkOptions,
    report: *root.Report,
) !WalkResult {
    var out: WalkResult = .{};
    errdefer out.deinit(allocator);

    var sources = if (opts.use_git_sources) try listGitSources(allocator, io, root_dir, report) else null;
    defer if (sources) |*src| src.deinit();
    try walkDir(allocator, io, root_dir, "", opts, if (sources) |*src| src else null, &out, report);
    std.mem.sort(WalkedFile, out.files.items, {}, lessThanWalkedFile);
    std.mem.sort(WalkedFile, out.zon_files.items, {}, lessThanWalkedFile);
    std.mem.sort([]u8, out.all_files.items, {}, lessThanName);
    std.mem.sort([]u8, out.all_dirs.items, {}, lessThanName);
    std.mem.sort(WalkedFile, out.attr_files.items, {}, lessThanWalkedFile);
    std.mem.sort([]const u8, out.mlx_kernel_names.items, {}, lessThanSlice);
    std.mem.sort([]u8, out.package_dirs.items, {}, lessThanName);
    std.mem.sort([]u8, out.package_files.items, {}, lessThanName);
    return out;
}

/// Collects all regular `.zig` files under `root_dir` in deterministic sorted order, recording
/// `ZC-SYMLINK`, `ZC-READ`, and oversize `ZC-BYTES` findings in `report`.
pub fn collectZigFiles(
    allocator: std.mem.Allocator,
    io: std.Io,
    root_dir: []const u8,
    opts: WalkOptions,
    report: *root.Report,
) !std.ArrayListUnmanaged(WalkedFile) {
    var tree = try collectTree(allocator, io, root_dir, opts, report);
    const files = tree.files;
    tree.files = .empty;
    tree.deinit(allocator);
    return files;
}

test "error-path: collectTree, collectZigFiles" {
    const qsgate = @import("qsgate");
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.createDirPath(io, "src");
    try tmp.dir.writeFile(io, .{ .sub_path = "src/a.zig", .data = "pub const x: u32 = 1;\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "build.zig", .data = "pub fn build() void {}\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "LICENSE", .data = "Apache-2.0\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "build.zig.zon", .data = ".{ .paths = .{ \"packages/p\" } }\n" });
    try tmp.dir.createDirPath(io, "packages/p");
    try tmp.dir.writeFile(io, .{ .sub_path = "packages/README.md", .data = "# p\n" });
    try tmp.dir.createDirPath(io, "packages/mlx_stock_metal/mlx/backend/metal/kernels");
    try tmp.dir.writeFile(io, .{ .sub_path = "packages/mlx_stock_metal/mlx/backend/metal/kernels/gemv.h", .data = "" });
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir_path);

    const runs = try qsgate.run(struct {
        fn runCheck(a: std.mem.Allocator, root_path: []const u8, test_io: std.Io) !void {
            var rep: root.Report = .{};
            defer rep.deinit(a);
            var tree = try collectTree(a, test_io, root_path, .{}, &rep);
            defer tree.deinit(a);
            var tree_files = try collectZigFiles(a, test_io, root_path, .{}, &rep);
            defer {
                for (tree_files.items) |*f| f.deinit(a);
                tree_files.deinit(a);
            }
        }
    }.runCheck, .{ dir_path, io });
    try std.testing.expect(runs >= 3);
}

test "error-path: readFileLimited" {
    const qsgate = @import("qsgate");
    const setup_alloc = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const sample = "pub const ok: u32 = 42;\n";
    try tmp.dir.writeFile(io, .{ .sub_path = "ok.zig", .data = sample });
    const ok_path = try tmp.dir.realPathFileAlloc(io, "ok.zig", setup_alloc);
    defer setup_alloc.free(ok_path);

    const over_buf = try setup_alloc.alloc(u8, MAX_FILE_BYTES + 1);
    defer setup_alloc.free(over_buf);
    @memset(over_buf, ' ');
    try tmp.dir.writeFile(io, .{ .sub_path = "over.zig", .data = over_buf });
    const over_path = try tmp.dir.realPathFileAlloc(io, "over.zig", setup_alloc);
    defer setup_alloc.free(over_path);

    try tmp.dir.createDir(io, "sub_dir", .default_dir);
    const dir_path = try tmp.dir.realPathFileAlloc(io, "sub_dir", setup_alloc);
    defer setup_alloc.free(dir_path);

    const missing_path = try std.fmt.allocPrint(setup_alloc, "{s}/does_not_exist.zig", .{dir_path});
    defer setup_alloc.free(missing_path);

    const Ctx = struct {
        io: std.Io,
        ok_path: []const u8,
        over_path: []const u8,
        missing_path: []const u8,
        dir_path: []const u8,
    };
    const ctx: Ctx = .{
        .io = io,
        .ok_path = ok_path,
        .over_path = over_path,
        .missing_path = missing_path,
        .dir_path = dir_path,
    };

    const runs = try qsgate.run(struct {
        fn f(a: std.mem.Allocator, c: Ctx) !void {
            for ([_][]const u8{ c.ok_path, c.over_path, c.missing_path, c.dir_path }) |p| {
                switch (try readFileLimited(a, c.io, p)) {
                    .ok => |bytes| a.free(bytes),
                    .too_large, .read_err => {},
                }
            }
        }
    }.f, .{ctx});
    try std.testing.expect(runs >= 2);

    // Assert exact results outside qsgate.run (which catches errors from injected OOM runs).
    switch (try readFileLimited(setup_alloc, io, ok_path)) {
        .ok => |bytes| {
            defer setup_alloc.free(bytes);
            try std.testing.expectEqualStrings(sample, bytes);
        },
        else => return error.TestUnexpectedResult,
    }
    switch (try readFileLimited(setup_alloc, io, over_path)) {
        .too_large => {},
        .ok => |bytes| {
            setup_alloc.free(bytes);
            return error.TestUnexpectedResult;
        },
        .read_err => return error.TestUnexpectedResult,
    }
    switch (try readFileLimited(setup_alloc, io, missing_path)) {
        .read_err => {},
        .ok => |bytes| {
            setup_alloc.free(bytes);
            return error.TestUnexpectedResult;
        },
        .too_large => return error.TestUnexpectedResult,
    }
    switch (try readFileLimited(setup_alloc, io, dir_path)) {
        .read_err => {},
        .ok => |bytes| {
            setup_alloc.free(bytes);
            return error.TestUnexpectedResult;
        },
        .too_large => return error.TestUnexpectedResult,
    }
    var fail_alloc = std.testing.FailingAllocator.init(setup_alloc, .{ .fail_index = 0 });
    try std.testing.expectError(error.OutOfMemory, readFileLimited(fail_alloc.allocator(), io, ok_path));
}
