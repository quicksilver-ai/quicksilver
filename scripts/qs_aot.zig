// SPDX-License-Identifier: Apache-2.0
//! Host AOT Metal precompiler (`qs-aot`) and single-owner toolchain identity record.
//!
//! Three-step architecture (r2.1 approved toolchain-identity design):
//!   Step 1 (`--identity <base_record_out> <fetch_pinned_sh> [--hash-cache <cache_file>]`):
//!     Runs every build (fail-closed verification even on cache hits), fixes DEVELOPER_DIR
//!     from `fetch-pinned.sh --verify-only`, queries SDK path/version/build under an allow-listed
//!     environment, and hashes `metallib`, every executable in `InstalledDir`, and every file
//!     under the toolchain include directory (reusing file hashes via a separate `(dev,ino,size,ctime)`
//!     cache file so the record stays strictly deterministic).
//!   Step 2 (`--probe <probe_record_out> <base_record_in> <pins_tsv> [--need-metal4=0|1]`):
//!     Cached by Zig on the base record + `pins.tsv`. Runs the compiler flag/std probes using
//!     ONLY the base record and allow-listed env. A probe must exit 0 or match an admitted
//!     `(exit_code, diagnostic_class)` known-reject listed in `pins.tsv` for the admitted version;
//!     any crash, signal, I/O error, or unknown diagnostic fails closed with no output written.
//!   Step 3 (`<out_dir> --identity-file <base_record> --probe-file <probe_record> [--test-unit ...]`):
//!     Cached by Zig on both records + unit sources. Compiles every `.precompiled` `(unit, mode)`
//!     entry from `src/metal_units.zig` using ONLY the records' absolute `metal`/`metallib`,
//!     `-isysroot <sdk_path>`, a strict allow-listed env, and a per-record private `TMPDIR`
//!     (never invokes `xcrun`, never reads caller `PATH`).

const std = @import("std");
const builtin = @import("builtin");
const metal_units = @import("metal_units");
const metal_verify_record = @import("metal_verify_record");

const IDENTITY_FORMAT = "qs-aot-identity-v1";
const PROBE_FORMAT = "qs-aot-probe-v2";
const UNIT_DUMP_FORMAT = "qs-aot-unit-dump-v1";

const MathFlagKind = enum {
    fmetal_math_mode,
    fmath_mode,
    legacy_fast_math,
};

const IdentityRecord = struct {
    metal_bin: []const u8,
    metallib_bin: []const u8,
    installed_dir: []const u8,
    developer_dir: []const u8,
    admitted_version: []const u8,
    compiler_version: []const u8,
    sdk_path: []const u8,
    sdk_version: []const u8,
    sdk_build_version: []const u8,
    metal_bin_sha256: []const u8,
    metallib_sha256: []const u8,
    installed_dir_manifest_sha256: []const u8,
    toolchain_include_dir: []const u8,
    toolchain_include_manifest_sha256: []const u8,

    fn deinit(self: IdentityRecord, allocator: std.mem.Allocator) void {
        allocator.free(self.metal_bin);
        allocator.free(self.metallib_bin);
        allocator.free(self.installed_dir);
        allocator.free(self.developer_dir);
        allocator.free(self.admitted_version);
        allocator.free(self.compiler_version);
        allocator.free(self.sdk_path);
        allocator.free(self.sdk_version);
        allocator.free(self.sdk_build_version);
        allocator.free(self.metal_bin_sha256);
        allocator.free(self.metallib_sha256);
        allocator.free(self.installed_dir_manifest_sha256);
        allocator.free(self.toolchain_include_dir);
        allocator.free(self.toolchain_include_manifest_sha256);
    }
};

const ProbeRecord = struct {
    math_flag_kind: MathFlagKind,
    metal32_needs_min_os: bool,
    has_metal4: bool,
    metal4_needs_min_os: bool,
    probe_metal32_base: []const u8,
    probe_metal32_minos: []const u8,
    probe_math_fmetal: []const u8,
    probe_math_fmath: []const u8,
    probe_metal4_base: []const u8,
    probe_metal4_minos: []const u8,

    fn deinit(self: ProbeRecord, allocator: std.mem.Allocator) void {
        allocator.free(self.probe_metal32_base);
        allocator.free(self.probe_metal32_minos);
        allocator.free(self.probe_math_fmetal);
        allocator.free(self.probe_math_fmath);
        allocator.free(self.probe_metal4_base);
        allocator.free(self.probe_metal4_minos);
    }
};

const KnownReject = struct {
    exit_code: u8,
    diag_class: []const u8,
};

const HashCacheKey = struct {
    dev: u64,
    ino: u64,
    size: u64,
    ctime_ns: i128,
};

const HashCacheEntry = struct {
    key: HashCacheKey,
    sha256_hex: [64]u8,
};

const HashCache = struct {
    allocator: std.mem.Allocator,
    entries: std.StringHashMapUnmanaged(HashCacheEntry) = .empty,
    dirty: bool = false,

    fn deinit(self: *HashCache) void {
        var it = self.entries.keyIterator();
        while (it.next()) |k| self.allocator.free(k.*);
        self.entries.deinit(self.allocator);
    }

    fn load(allocator: std.mem.Allocator, io: std.Io, path: []const u8) HashCache {
        var hc: HashCache = .{ .allocator = allocator };
        const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(32 * 1024 * 1024)) catch return hc;
        defer allocator.free(bytes);

        var lines = std.mem.splitScalar(u8, bytes, '\n');
        while (lines.next()) |raw| {
            const line = std.mem.trimEnd(u8, raw, "\r");
            if (line.len == 0) continue;
            var it = std.mem.splitScalar(u8, line, '\t');
            const p = it.next() orelse continue;
            const dev_s = it.next() orelse continue;
            const ino_s = it.next() orelse continue;
            const size_s = it.next() orelse continue;
            const ctime_s = it.next() orelse continue;
            const sha_s = it.next() orelse continue;
            if (it.next() != null or sha_s.len != 64) continue;
            const dev = std.fmt.parseInt(u64, dev_s, 10) catch continue;
            const ino = std.fmt.parseInt(u64, ino_s, 10) catch continue;
            const size = std.fmt.parseInt(u64, size_s, 10) catch continue;
            const ctime_ns = std.fmt.parseInt(i128, ctime_s, 10) catch continue;

            var hex: [64]u8 = undefined;
            @memcpy(&hex, sha_s);
            const p_dup = allocator.dupe(u8, p) catch continue;
            const gop = hc.entries.getOrPut(allocator, p_dup) catch {
                allocator.free(p_dup);
                continue;
            };
            if (gop.found_existing) {
                allocator.free(p_dup);
            }
            gop.value_ptr.* = .{
                .key = .{ .dev = dev, .ino = ino, .size = size, .ctime_ns = ctime_ns },
                .sha256_hex = hex,
            };
        }
        return hc;
    }

    fn save(self: *HashCache, io: std.Io, path: []const u8) void {
        if (!self.dirty) return;
        const parent_path = std.fs.path.dirname(path) orelse ".";
        std.Io.Dir.cwd().createDirPath(io, parent_path) catch return;
        var parent_dir = std.Io.Dir.cwd().openDir(io, parent_path, .{}) catch return;
        defer parent_dir.close(io);

        var out: std.ArrayListUnmanaged(u8) = .empty;
        defer out.deinit(self.allocator);
        var it = self.entries.iterator();
        while (it.next()) |kv| {
            const e = kv.value_ptr.*;
            const row = std.fmt.allocPrint(
                self.allocator,
                "{s}\t{d}\t{d}\t{d}\t{d}\t{s}\n",
                .{ kv.key_ptr.*, e.key.dev, e.key.ino, e.key.size, e.key.ctime_ns, e.sha256_hex[0..] },
            ) catch return;
            defer self.allocator.free(row);
            out.appendSlice(self.allocator, row) catch return;
        }

        const base = std.fs.path.basename(path);
        const pid: i64 = if (@import("builtin").os.tag != .windows) @intCast(std.c.getpid()) else 0;
        const tmp_name = std.fmt.allocPrint(self.allocator, ".{s}.{d}.tmp", .{ base, pid }) catch return;
        defer self.allocator.free(tmp_name);
        {
            var f = parent_dir.createFile(io, tmp_name, .{}) catch return;
            defer f.close(io);
            f.writeStreamingAll(io, out.items) catch {
                parent_dir.deleteFile(io, tmp_name) catch {};
                return;
            };
        }
        parent_dir.rename(tmp_name, parent_dir, base, io) catch {
            parent_dir.deleteFile(io, tmp_name) catch {};
        };
    }

    fn hashFile(self: *HashCache, io: std.Io, path: []const u8) ![64]u8 {
        var f = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer f.close(io);
        const st = try statOpenFile(io, f);
        if (!st.is_reg) return error.NotRegularFile;

        if (self.entries.get(path)) |cached| {
            if (cached.key.dev == st.key.dev and
                cached.key.ino == st.key.ino and
                cached.key.size == st.key.size and
                cached.key.ctime_ns == st.key.ctime_ns)
            {
                return cached.sha256_hex;
            }
        }

        var hasher = std.crypto.hash.sha2.Sha256.init(.{});
        var buf: [64 * 1024]u8 = undefined;
        var reader = f.reader(io, &.{});
        while (true) {
            const n = try reader.interface.readSliceShort(&buf);
            if (n == 0) break;
            hasher.update(buf[0..n]);
        }
        var digest: [32]u8 = undefined;
        hasher.final(&digest);
        const hex = std.fmt.bytesToHex(digest, .lower);

        if (self.entries.getPtr(path)) |ptr| {
            ptr.* = .{ .key = st.key, .sha256_hex = hex };
        } else {
            const p_dup = try self.allocator.dupe(u8, path);
            try self.entries.put(self.allocator, p_dup, .{ .key = st.key, .sha256_hex = hex });
        }
        self.dirty = true;
        return hex;
    }
};

const FileStatInfo = struct {
    key: HashCacheKey,
    is_reg: bool,
    is_exec: bool,
};

fn statOpenFile(io: std.Io, file: std.Io.File) !FileStatInfo {
    if (comptime std.posix.Stat != void) {
        var st = std.mem.zeroes(std.posix.Stat);
        switch (std.posix.errno(std.posix.system.fstat(file.handle, &st))) {
            .SUCCESS => {
                const ct = st.ctime();
                const ctime_ns: i128 = @as(i128, ct.sec) * std.time.ns_per_s + @as(i128, ct.nsec);
                const is_reg = (st.mode & std.posix.S.IFMT) == std.posix.S.IFREG;
                const is_exec = (st.mode & 0o111) != 0;
                return .{
                    .key = .{
                        .dev = @intCast(st.dev),
                        .ino = @intCast(st.ino),
                        .size = @bitCast(st.size),
                        .ctime_ns = ctime_ns,
                    },
                    .is_reg = is_reg,
                    .is_exec = is_exec,
                };
            },
            else => return error.StatFailed,
        }
    } else {
        const st = try file.stat(io);
        return .{
            .key = .{
                .dev = 0,
                .ino = @intCast(st.inode),
                .size = st.size,
                .ctime_ns = st.ctime.nanoseconds,
            },
            .is_reg = st.kind == .file,
            .is_exec = (st.permissions.toMode() & 0o111) != 0,
        };
    }
}

const Job = struct {
    name: []const u8,
    stable_stem: []const u8,
    source: []const u8,
    mode: metal_units.MathMode,
    metal_std: metal_units.MetalStd,
    prewarm: bool = false,
    sha256: [32]u8,
    lib_filename: []const u8,
    lang_ver: u32 = 0,
    ok: bool = false,
    err_msg: ?[]const u8 = null,
};

/// Derives a stable, index-independent filename stem for a Metal compilation unit so
/// Apple's `metal` compiler emits identical `_GLOBAL__sub_I_<stem>.metal` global-ctor
/// symbols (and byte-identical `.metallib` bytes) even when unrelated units are added
/// or reordered in `metal_units.units` (#1406).
fn stableUnitStem(
    allocator: std.mem.Allocator,
    unit_id_opt: ?metal_units.UnitId,
    name: []const u8,
) ![]u8 {
    if (unit_id_opt) |uid| {
        return allocator.dupe(u8, @tagName(uid));
    }
    if (name.len == 0) return error.InvalidUnitName;
    var out = try allocator.alloc(u8, name.len);
    for (name, 0..) |c, i| {
        const ok = (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9') or c == '_' or c == '-';
        out[i] = if (ok) c else '_';
    }
    if (out[0] == '-') out[0] = '_';
    return out;
}

fn stableLibFilename(
    allocator: std.mem.Allocator,
    stable_stem: []const u8,
    mode: metal_units.MathMode,
) ![]u8 {
    return std.fmt.allocPrint(allocator, "{s}__{s}.metallib", .{ stable_stem, mode.name() });
}

fn checkUniqueJobLibFilenames(allocator: std.mem.Allocator, jobs: []const Job) !void {
    var seen = std.StringHashMap(void).init(allocator);
    defer seen.deinit();
    for (jobs) |job| {
        const gop = try seen.getOrPut(job.lib_filename);
        if (gop.found_existing) {
            std.debug.print(
                "[qs-aot] ERROR: duplicate stable unit output filename '{s}' (unit '{s}', mode '{s}')\n",
                .{ job.lib_filename, job.name, job.mode.name() },
            );
            return error.DuplicateUnitStem;
        }
    }
}

fn buildAllowListedEnv(
    allocator: std.mem.Allocator,
    developer_dir: []const u8,
    tmp_dir: []const u8,
    home_dir: []const u8,
) !std.process.Environ.Map {
    var env = std.process.Environ.Map.init(allocator);
    errdefer env.deinit();
    try env.put("DEVELOPER_DIR", developer_dir);
    try env.put("PATH", "/usr/bin:/bin");
    try env.put("TMPDIR", tmp_dir);
    try env.put("HOME", home_dir);
    return env;
}

fn runProcess(
    allocator: std.mem.Allocator,
    io: std.Io,
    argv: []const []const u8,
    env_map: *const std.process.Environ.Map,
) !std.process.RunResult {
    return std.process.run(allocator, io, .{
        .argv = argv,
        .environ_map = env_map,
        .stdout_limit = .limited(256 * 1024),
        .stderr_limit = .limited(4 * 1024 * 1024),
    });
}

fn runProcessInDir(
    allocator: std.mem.Allocator,
    io: std.Io,
    argv: []const []const u8,
    env_map: *const std.process.Environ.Map,
    cwd_path: []const u8,
) !std.process.RunResult {
    return std.process.run(allocator, io, .{
        .argv = argv,
        .environ_map = env_map,
        .cwd = .{ .path = cwd_path },
        .stdout_limit = .limited(256 * 1024),
        .stderr_limit = .limited(4 * 1024 * 1024),
    });
}

fn parseMode(s: []const u8) !metal_units.MathMode {
    if (std.mem.eql(u8, s, "fast")) return .fast;
    if (std.mem.eql(u8, s, "precise")) return .precise;
    if (std.mem.eql(u8, s, "mlx_safe")) return .mlx_safe;
    if (std.mem.eql(u8, s, "mlx_stock")) return .mlx_stock;
    std.debug.print("[qs-aot] ERROR: unknown mode '{s}' (expected fast|precise|mlx_safe|mlx_stock)\n", .{s});
    return error.InvalidMathMode;
}

fn parseStd(s: []const u8) !metal_units.MetalStd {
    if (std.mem.eql(u8, s, "metal3.2") or std.mem.eql(u8, s, "metal3_2")) return .metal3_2;
    if (std.mem.eql(u8, s, "metal4.0") or std.mem.eql(u8, s, "metal4") or std.mem.eql(u8, s, "metal4_0")) return .metal4_0;
    return error.InvalidMetalStd;
}

fn parseMathFlagKind(s: []const u8) !MathFlagKind {
    if (std.mem.eql(u8, s, "fmetal_math_mode")) return .fmetal_math_mode;
    if (std.mem.eql(u8, s, "fmath_mode")) return .fmath_mode;
    if (std.mem.eql(u8, s, "legacy_fast_math")) return .legacy_fast_math;
    return error.InvalidProbeRecord;
}

fn parseBool01(s: []const u8) !bool {
    if (std.mem.eql(u8, s, "1")) return true;
    if (std.mem.eql(u8, s, "0")) return false;
    return error.InvalidProbeRecord;
}

fn tableNeedsMetal4() bool {
    for (metal_units.units) |u| {
        if (u.aot == .precompiled and u.metal_std == .metal4_0) return true;
    }
    return false;
}

fn writeFileIfChanged(
    allocator: std.mem.Allocator,
    io: std.Io,
    out_path: []const u8,
    bytes: []const u8,
) !void {
    const parent_path = std.fs.path.dirname(out_path) orelse ".";
    try std.Io.Dir.cwd().createDirPath(io, parent_path);
    var parent_dir = try std.Io.Dir.cwd().openDir(io, parent_path, .{});
    defer parent_dir.close(io);
    const base = std.fs.path.basename(out_path);

    if (parent_dir.readFileAlloc(io, base, allocator, .limited(256 * 1024))) |existing| {
        defer allocator.free(existing);
        if (std.mem.eql(u8, existing, bytes)) return;
    } else |_| {}

    const tmp_name = try std.fmt.allocPrint(allocator, ".{s}.tmp", .{base});
    defer allocator.free(tmp_name);
    {
        var f = try parent_dir.createFile(io, tmp_name, .{});
        defer f.close(io);
        try f.writeStreamingAll(io, bytes);
    }
    try parent_dir.rename(tmp_name, parent_dir, base, io);
}

fn deleteFileQuiet(io: std.Io, path: []const u8) void {
    const parent_path = std.fs.path.dirname(path) orelse ".";
    var parent_dir = std.Io.Dir.cwd().openDir(io, parent_path, .{}) catch return;
    defer parent_dir.close(io);
    parent_dir.deleteFile(io, std.fs.path.basename(path)) catch {};
}

// ---------------------------------------------------------------------------
// Step 1: Identity Record (`--identity`)
// ---------------------------------------------------------------------------

const VerifiedToolchain = struct {
    metal_bin: []u8,
    metallib_bin: []u8,
    admitted: []u8,
    compiler: []u8,
    installed_dir: []u8,
    developer_dir: []u8,

    fn deinit(self: VerifiedToolchain, allocator: std.mem.Allocator) void {
        allocator.free(self.metal_bin);
        allocator.free(self.metallib_bin);
        allocator.free(self.admitted);
        allocator.free(self.compiler);
        allocator.free(self.installed_dir);
        allocator.free(self.developer_dir);
    }
};

fn parseVerifyStdout(allocator: std.mem.Allocator, stdout: []const u8) !VerifiedToolchain {
    const rec = metal_verify_record.parse(stdout) catch return error.ToolchainVerificationFailed;

    const mb = try allocator.dupe(u8, rec.metal_bin);
    errdefer allocator.free(mb);
    const mlb = try allocator.dupe(u8, rec.metallib_bin);
    errdefer allocator.free(mlb);
    const adm = try allocator.dupe(u8, rec.admitted_ver);
    errdefer allocator.free(adm);
    const cmp = try allocator.dupe(u8, rec.full_ver);
    errdefer allocator.free(cmp);
    const inst = try allocator.dupe(u8, rec.installed_dir);
    errdefer allocator.free(inst);
    const dev = try allocator.dupe(u8, rec.developer_dir);
    return .{
        .metal_bin = mb,
        .metallib_bin = mlb,
        .admitted = adm,
        .compiler = cmp,
        .installed_dir = inst,
        .developer_dir = dev,
    };
}

fn verifyToolchain(
    allocator: std.mem.Allocator,
    io: std.Io,
    fetch_pinned_path: []const u8,
    env_map: *const std.process.Environ.Map,
) !VerifiedToolchain {
    const res = try runProcess(
        allocator,
        io,
        &.{ "/bin/bash", fetch_pinned_path, "--verify-only", "metal-toolchain" },
        env_map,
    );
    defer allocator.free(res.stdout);
    defer allocator.free(res.stderr);

    switch (res.term) {
        .exited => |code| {
            if (code == 3) {
                std.debug.print(
                    "[qs-aot] ERROR: Metal toolchain unavailable (pass -Dprecompile-metal=false to build without AOT precompilation)\n",
                    .{},
                );
                if (res.stderr.len > 0) std.debug.print("{s}", .{res.stderr});
                return error.ToolchainAbsent;
            }
            if (code != 0) {
                std.debug.print(
                    "[qs-aot] ERROR: Metal toolchain verification failed (rc={d}; pass -Dprecompile-metal=false to build without AOT precompilation, or add the version to scripts/ci/pins.tsv in a reviewed PR)\n",
                    .{code},
                );
                if (res.stderr.len > 0) std.debug.print("{s}", .{res.stderr});
                return error.ToolchainVerificationFailed;
            }
        },
        else => {
            std.debug.print("[qs-aot] ERROR: fetch-pinned.sh terminated abnormally\n", .{});
            if (res.stderr.len > 0) std.debug.print("{s}", .{res.stderr});
            return error.ToolchainVerificationFailed;
        },
    }

    return parseVerifyStdout(allocator, res.stdout) catch |err| {
        if (err == error.ToolchainVerificationFailed) {
            std.debug.print("[qs-aot] ERROR: fetch-pinned.sh --verify-only returned a malformed 6-field record\n", .{});
        }
        return err;
    };
}

fn isExecutableFile(io: std.Io, path: []const u8) bool {
    var f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return false;
    defer f.close(io);
    const st = statOpenFile(io, f) catch return false;
    return st.is_reg and st.is_exec;
}

fn runXcrunQuery(
    allocator: std.mem.Allocator,
    io: std.Io,
    xcrun_bin: []const u8,
    clean_env: *const std.process.Environ.Map,
    arg: []const u8,
) ![]u8 {
    const res = try runProcess(allocator, io, &.{ xcrun_bin, "-sdk", "macosx", arg }, clean_env);
    defer allocator.free(res.stdout);
    defer allocator.free(res.stderr);
    const ok = switch (res.term) {
        .exited => |c| c == 0,
        else => false,
    };
    if (!ok) {
        std.debug.print("[qs-aot] ERROR: '{s} -sdk macosx {s}' failed:\n{s}\n", .{ xcrun_bin, arg, res.stderr });
        return error.XcrunQueryFailed;
    }
    const trimmed = std.mem.trim(u8, res.stdout, " \t\r\n");
    if (trimmed.len == 0 or std.mem.indexOfAny(u8, trimmed, "\r\n") != null) {
        std.debug.print("[qs-aot] ERROR: '{s} -sdk macosx {s}' returned empty or multi-line value\n", .{ xcrun_bin, arg });
        return error.XcrunQueryFailed;
    }
    return try allocator.dupe(u8, trimmed);
}

fn lessThanStrings(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.lessThan(u8, a, b);
}

fn hashInstalledDirManifest(
    allocator: std.mem.Allocator,
    io: std.Io,
    hc: *HashCache,
    installed_dir: []const u8,
) ![64]u8 {
    var dir = std.Io.Dir.cwd().openDir(io, installed_dir, .{ .iterate = true }) catch {
        std.debug.print("[qs-aot] ERROR: cannot open InstalledDir '{s}'\n", .{installed_dir});
        return error.InstalledDirMissing;
    };
    defer dir.close(io);

    var names: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (names.items) |n| allocator.free(n);
        names.deinit(allocator);
    }

    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file and entry.kind != .sym_link) continue;
        const full = try std.fs.path.join(allocator, &.{ installed_dir, entry.name });
        defer allocator.free(full);
        if (!isExecutableFile(io, full)) continue;
        try names.append(allocator, try allocator.dupe(u8, entry.name));
    }
    if (names.items.len == 0) {
        std.debug.print("[qs-aot] ERROR: InstalledDir '{s}' contains no executables\n", .{installed_dir});
        return error.InstalledDirEmpty;
    }

    std.mem.sort([]u8, names.items, {}, struct {
        fn cmp(_: void, a: []u8, b: []u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.cmp);

    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    for (names.items) |name| {
        const full = try std.fs.path.join(allocator, &.{ installed_dir, name });
        defer allocator.free(full);
        const hex = try hc.hashFile(io, full);
        hasher.update(name);
        hasher.update("\t");
        hasher.update(hex[0..]);
        hasher.update("\n");
    }
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    return std.fmt.bytesToHex(digest, .lower);
}

fn dirExists(io: std.Io, path: []const u8) bool {
    var d = std.Io.Dir.cwd().openDir(io, path, .{}) catch return false;
    d.close(io);
    return true;
}

fn locateToolchainIncludeDir(allocator: std.mem.Allocator, io: std.Io, installed_dir: []const u8) ![]u8 {
    const tc_root = std.fs.path.dirname(installed_dir) orelse return error.ToolchainIncludeMissing;

    // 1. Real Apple Metal toolchain layout: <tc_root>/lib/clang/<ver>/include
    const clang_root = try std.fs.path.join(allocator, &.{ tc_root, "lib", "clang" });
    defer allocator.free(clang_root);
    if (std.Io.Dir.cwd().openDir(io, clang_root, .{ .iterate = true })) |*clang_dir_val| {
        var clang_dir = clang_dir_val.*;
        defer clang_dir.close(io);
        var subdirs: std.ArrayListUnmanaged([]u8) = .empty;
        defer {
            for (subdirs.items) |s| allocator.free(s);
            subdirs.deinit(allocator);
        }
        var it = clang_dir.iterate();
        while (try it.next(io)) |entry| {
            if (entry.kind == .directory or entry.kind == .sym_link) {
                try subdirs.append(allocator, try allocator.dupe(u8, entry.name));
            }
        }
        std.mem.sort([]u8, subdirs.items, {}, struct {
            fn cmp(_: void, a: []u8, b: []u8) bool {
                return std.mem.lessThan(u8, a, b);
            }
        }.cmp);
        for (subdirs.items) |sub| {
            const cand = try std.fs.path.join(allocator, &.{ clang_root, sub, "include" });
            if (dirExists(io, cand)) return cand;
            allocator.free(cand);
        }
    } else |_| {}

    // 2. Direct <tc_root>/include layout (fallback / mock toolchains)
    const direct_inc = try std.fs.path.join(allocator, &.{ tc_root, "include" });
    if (dirExists(io, direct_inc)) return direct_inc;
    allocator.free(direct_inc);

    std.debug.print("[qs-aot] ERROR: cannot locate toolchain include directory under '{s}'\n", .{tc_root});
    return error.ToolchainIncludeMissing;
}

fn collectFilesRecursive(
    allocator: std.mem.Allocator,
    io: std.Io,
    root_dir: []const u8,
    rel_prefix: []const u8,
    out: *std.ArrayListUnmanaged([]u8),
) !void {
    const abs_dir = if (rel_prefix.len == 0)
        try allocator.dupe(u8, root_dir)
    else
        try std.fs.path.join(allocator, &.{ root_dir, rel_prefix });
    defer allocator.free(abs_dir);

    var dir = try std.Io.Dir.cwd().openDir(io, abs_dir, .{ .iterate = true });
    defer dir.close(io);
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        const rel = if (rel_prefix.len == 0)
            try allocator.dupe(u8, entry.name)
        else
            try std.fmt.allocPrint(allocator, "{s}/{s}", .{ rel_prefix, entry.name });
        errdefer allocator.free(rel);

        if (entry.kind == .directory) {
            defer allocator.free(rel);
            try collectFilesRecursive(allocator, io, root_dir, rel, out);
        } else if (entry.kind == .file or entry.kind == .sym_link) {
            const full = try std.fs.path.join(allocator, &.{ root_dir, rel });
            defer allocator.free(full);
            if (dirExists(io, full)) {
                defer allocator.free(rel);
                try collectFilesRecursive(allocator, io, root_dir, rel, out);
            } else {
                try out.append(allocator, rel);
            }
        } else {
            allocator.free(rel);
        }
    }
}

fn isRegularFile(io: std.Io, path: []const u8) bool {
    var f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return false;
    defer f.close(io);
    const st = statOpenFile(io, f) catch return false;
    return st.is_reg;
}

fn hashIncludeDirManifest(
    allocator: std.mem.Allocator,
    io: std.Io,
    hc: *HashCache,
    include_dir: []const u8,
) ![64]u8 {
    // S4: Require metal/metal_stdlib inside the hashed include directory so a toolchain
    // layout change cannot silently hash the wrong directory.
    const stdlib_hdr = try std.fs.path.join(allocator, &.{ include_dir, "metal", "metal_stdlib" });
    defer allocator.free(stdlib_hdr);
    if (!isRegularFile(io, stdlib_hdr)) {
        std.debug.print(
            "[qs-aot] ERROR: toolchain include directory '{s}' is missing required header 'metal/metal_stdlib'\n",
            .{include_dir},
        );
        return error.ToolchainIncludeInvalid;
    }

    var rels: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (rels.items) |r| allocator.free(r);
        rels.deinit(allocator);
    }
    try collectFilesRecursive(allocator, io, include_dir, "", &rels);
    if (rels.items.len == 0) {
        std.debug.print("[qs-aot] ERROR: toolchain include directory '{s}' is empty\n", .{include_dir});
        return error.ToolchainIncludeEmpty;
    }

    std.mem.sort([]u8, rels.items, {}, struct {
        fn cmp(_: void, a: []u8, b: []u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.cmp);

    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    for (rels.items) |rel| {
        const full = try std.fs.path.join(allocator, &.{ include_dir, rel });
        defer allocator.free(full);
        const hex = try hc.hashFile(io, full);
        hasher.update(rel);
        hasher.update("\t");
        hasher.update(hex[0..]);
        hasher.update("\n");
    }
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    return std.fmt.bytesToHex(digest, .lower);
}

fn serializeIdentityRecord(allocator: std.mem.Allocator, rec: IdentityRecord) ![]u8 {
    return std.fmt.allocPrint(
        allocator,
        "format=" ++ IDENTITY_FORMAT ++ "\n" ++
            "metal_bin={s}\n" ++
            "metallib_bin={s}\n" ++
            "installed_dir={s}\n" ++
            "developer_dir={s}\n" ++
            "admitted_version={s}\n" ++
            "compiler_version={s}\n" ++
            "sdk_path={s}\n" ++
            "sdk_version={s}\n" ++
            "sdk_build_version={s}\n" ++
            "metal_bin_sha256={s}\n" ++
            "metallib_sha256={s}\n" ++
            "installed_dir_manifest_sha256={s}\n" ++
            "toolchain_include_dir={s}\n" ++
            "toolchain_include_manifest_sha256={s}\n",
        .{
            rec.metal_bin,
            rec.metallib_bin,
            rec.installed_dir,
            rec.developer_dir,
            rec.admitted_version,
            rec.compiler_version,
            rec.sdk_path,
            rec.sdk_version,
            rec.sdk_build_version,
            rec.metal_bin_sha256,
            rec.metallib_sha256,
            rec.installed_dir_manifest_sha256,
            rec.toolchain_include_dir,
            rec.toolchain_include_manifest_sha256,
        },
    );
}

fn parseIdentityRecord(allocator: std.mem.Allocator, content: []const u8) !IdentityRecord {
    var format_ok = false;
    var metal_bin: ?[]const u8 = null;
    var metallib_bin: ?[]const u8 = null;
    var installed_dir: ?[]const u8 = null;
    var developer_dir: ?[]const u8 = null;
    var admitted_version: ?[]const u8 = null;
    var compiler_version: ?[]const u8 = null;
    var sdk_path: ?[]const u8 = null;
    var sdk_version: ?[]const u8 = null;
    var sdk_build_version: ?[]const u8 = null;
    var metal_bin_sha256: ?[]const u8 = null;
    var metallib_sha256: ?[]const u8 = null;
    var installed_dir_manifest_sha256: ?[]const u8 = null;
    var toolchain_include_dir: ?[]const u8 = null;
    var toolchain_include_manifest_sha256: ?[]const u8 = null;

    var lines = std.mem.splitScalar(u8, content, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (line.len == 0) continue;
        const eq = std.mem.indexOfScalar(u8, line, '=') orelse return error.InvalidIdentityRecord;
        const key = line[0..eq];
        const val = line[eq + 1 ..];
        if (val.len == 0) return error.InvalidIdentityRecord;
        if (std.mem.eql(u8, key, "format")) {
            if (!std.mem.eql(u8, val, IDENTITY_FORMAT)) return error.InvalidIdentityRecord;
            format_ok = true;
        } else if (std.mem.eql(u8, key, "metal_bin")) {
            metal_bin = val;
        } else if (std.mem.eql(u8, key, "metallib_bin")) {
            metallib_bin = val;
        } else if (std.mem.eql(u8, key, "installed_dir")) {
            installed_dir = val;
        } else if (std.mem.eql(u8, key, "developer_dir")) {
            developer_dir = val;
        } else if (std.mem.eql(u8, key, "admitted_version")) {
            admitted_version = val;
        } else if (std.mem.eql(u8, key, "compiler_version")) {
            compiler_version = val;
        } else if (std.mem.eql(u8, key, "sdk_path")) {
            sdk_path = val;
        } else if (std.mem.eql(u8, key, "sdk_version")) {
            sdk_version = val;
        } else if (std.mem.eql(u8, key, "sdk_build_version")) {
            sdk_build_version = val;
        } else if (std.mem.eql(u8, key, "metal_bin_sha256")) {
            metal_bin_sha256 = val;
        } else if (std.mem.eql(u8, key, "metallib_sha256")) {
            metallib_sha256 = val;
        } else if (std.mem.eql(u8, key, "installed_dir_manifest_sha256")) {
            installed_dir_manifest_sha256 = val;
        } else if (std.mem.eql(u8, key, "toolchain_include_dir")) {
            toolchain_include_dir = val;
        } else if (std.mem.eql(u8, key, "toolchain_include_manifest_sha256")) {
            toolchain_include_manifest_sha256 = val;
        } else {
            return error.InvalidIdentityRecord;
        }
    }

    if (!format_ok) return error.InvalidIdentityRecord;
    const mb = metal_bin orelse return error.InvalidIdentityRecord;
    const mlb = metallib_bin orelse return error.InvalidIdentityRecord;
    const idir = installed_dir orelse return error.InvalidIdentityRecord;
    const ddir = developer_dir orelse return error.InvalidIdentityRecord;
    const aver = admitted_version orelse return error.InvalidIdentityRecord;
    const cver = compiler_version orelse return error.InvalidIdentityRecord;
    const spath = sdk_path orelse return error.InvalidIdentityRecord;
    const sver = sdk_version orelse return error.InvalidIdentityRecord;
    const sbver = sdk_build_version orelse return error.InvalidIdentityRecord;
    const mbsha = metal_bin_sha256 orelse return error.InvalidIdentityRecord;
    const msha = metallib_sha256 orelse return error.InvalidIdentityRecord;
    const idmsha = installed_dir_manifest_sha256 orelse return error.InvalidIdentityRecord;
    const tidir = toolchain_include_dir orelse return error.InvalidIdentityRecord;
    const timsha = toolchain_include_manifest_sha256 orelse return error.InvalidIdentityRecord;

    if (!std.fs.path.isAbsolute(mb) or !std.fs.path.isAbsolute(mlb) or
        !std.fs.path.isAbsolute(idir) or !std.fs.path.isAbsolute(ddir) or
        !std.fs.path.isAbsolute(spath) or !std.fs.path.isAbsolute(tidir))
    {
        return error.InvalidIdentityRecord;
    }
    if (mbsha.len != 64 or msha.len != 64 or idmsha.len != 64 or timsha.len != 64) return error.InvalidIdentityRecord;

    const dup_mb = try allocator.dupe(u8, mb);
    errdefer allocator.free(dup_mb);
    const dup_mlb = try allocator.dupe(u8, mlb);
    errdefer allocator.free(dup_mlb);
    const dup_idir = try allocator.dupe(u8, idir);
    errdefer allocator.free(dup_idir);
    const dup_ddir = try allocator.dupe(u8, ddir);
    errdefer allocator.free(dup_ddir);
    const dup_aver = try allocator.dupe(u8, aver);
    errdefer allocator.free(dup_aver);
    const dup_cver = try allocator.dupe(u8, cver);
    errdefer allocator.free(dup_cver);
    const dup_spath = try allocator.dupe(u8, spath);
    errdefer allocator.free(dup_spath);
    const dup_sver = try allocator.dupe(u8, sver);
    errdefer allocator.free(dup_sver);
    const dup_sbver = try allocator.dupe(u8, sbver);
    errdefer allocator.free(dup_sbver);
    const dup_mbsha = try allocator.dupe(u8, mbsha);
    errdefer allocator.free(dup_mbsha);
    const dup_msha = try allocator.dupe(u8, msha);
    errdefer allocator.free(dup_msha);
    const dup_idmsha = try allocator.dupe(u8, idmsha);
    errdefer allocator.free(dup_idmsha);
    const dup_tidir = try allocator.dupe(u8, tidir);
    errdefer allocator.free(dup_tidir);
    const dup_timsha = try allocator.dupe(u8, timsha);

    return .{
        .metal_bin = dup_mb,
        .metallib_bin = dup_mlb,
        .installed_dir = dup_idir,
        .developer_dir = dup_ddir,
        .admitted_version = dup_aver,
        .compiler_version = dup_cver,
        .sdk_path = dup_spath,
        .sdk_version = dup_sver,
        .sdk_build_version = dup_sbver,
        .metal_bin_sha256 = dup_mbsha,
        .metallib_sha256 = dup_msha,
        .installed_dir_manifest_sha256 = dup_idmsha,
        .toolchain_include_dir = dup_tidir,
        .toolchain_include_manifest_sha256 = dup_timsha,
    };
}

fn verifyMetalInCleanEnv(
    gpa: std.mem.Allocator,
    io: std.Io,
    clean_env: *const std.process.Environ.Map,
    metal_bin: []const u8,
    expected_admitted: []const u8,
    expected_installed_dir: []const u8,
) !void {
    const res = runProcess(gpa, io, &.{ metal_bin, "--version" }, clean_env) catch |err| {
        std.debug.print("[qs-aot] ERROR: failed to re-check '{s} --version' under clean env: {}\n", .{ metal_bin, err });
        return error.ReportedFailure;
    };
    defer gpa.free(res.stdout);
    defer gpa.free(res.stderr);
    const ok = switch (res.term) {
        .exited => |c| c == 0,
        else => false,
    };
    if (!ok) {
        std.debug.print("[qs-aot] ERROR: '{s} --version' failed under clean env:\n{s}\n", .{ metal_bin, res.stderr });
        return error.ReportedFailure;
    }
    const combined = try std.fmt.allocPrint(gpa, "{s}\n{s}", .{ res.stdout, res.stderr });
    defer gpa.free(combined);

    var found_ver = false;
    var found_inst = false;
    var lines = std.mem.splitScalar(u8, combined, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (std.mem.startsWith(u8, line, "Apple metal version ")) {
            const rest = line["Apple metal version ".len..];
            const end = std.mem.indexOfAny(u8, rest, " \t(") orelse rest.len;
            const ver = rest[0..end];
            if (!std.mem.eql(u8, ver, expected_admitted)) {
                std.debug.print(
                    "[qs-aot] ERROR: clean-env metal version '{s}' disagrees with verified '{s}'\n",
                    .{ ver, expected_admitted },
                );
                return error.ReportedFailure;
            }
            found_ver = true;
        } else if (std.mem.startsWith(u8, line, "InstalledDir: ")) {
            const idir = line["InstalledDir: ".len..];
            if (!std.mem.eql(u8, idir, expected_installed_dir)) {
                std.debug.print(
                    "[qs-aot] ERROR: clean-env InstalledDir '{s}' disagrees with verified '{s}'\n",
                    .{ idir, expected_installed_dir },
                );
                return error.ReportedFailure;
            }
            found_inst = true;
        }
    }
    if (!found_ver or !found_inst) {
        std.debug.print("[qs-aot] ERROR: clean-env '{s} --version' missing version or InstalledDir\n", .{metal_bin});
        return error.ReportedFailure;
    }
}

fn runIdentityMode(
    gpa: std.mem.Allocator,
    io: std.Io,
    init: std.process.Init,
    record_out_path: []const u8,
    fetch_pinned_path: []const u8,
    hash_cache_path: ?[]const u8,
) !void {
    errdefer deleteFileQuiet(io, record_out_path);

    // Prepare private temp dir FIRST so both --verify-only and SDK queries run with isolated TMPDIR.
    const parent_path = std.fs.path.dirname(record_out_path) orelse ".";
    try std.Io.Dir.cwd().createDirPath(io, parent_path);
    var parent_dir = try std.Io.Dir.cwd().openDir(io, parent_path, .{});
    defer parent_dir.close(io);

    const tmp_rel = ".qs_aot_id_tmp";
    parent_dir.deleteTree(io, tmp_rel) catch {};
    try parent_dir.createDir(io, tmp_rel, .default_dir);
    defer parent_dir.deleteTree(io, tmp_rel) catch {};
    const tmp_abs = try std.fs.path.join(gpa, &.{ parent_path, tmp_rel });
    defer gpa.free(tmp_abs);

    // 1. Fail-closed verification via fetch-pinned.sh --verify-only under strict allow-list env (B1):
    //    never inherit caller PATH, TOOLCHAINS, SDKROOT, CPATH, CCC_OVERRIDE_OPTIONS, or TMPDIR.
    var verify_env = std.process.Environ.Map.init(gpa);
    defer verify_env.deinit();
    try verify_env.put("PATH", "/usr/bin:/bin");
    try verify_env.put("TMPDIR", tmp_abs);
    try verify_env.put("HOME", tmp_abs);
    if (init.environ_map.get("CI")) |v| try verify_env.put("CI", v);
    if (init.environ_map.get("DEVELOPER_DIR")) |v| try verify_env.put("DEVELOPER_DIR", v);
    if (init.environ_map.get("QS_REQUIRE_METAL_AOT")) |v| try verify_env.put("QS_REQUIRE_METAL_AOT", v);

    const verified = verifyToolchain(gpa, io, fetch_pinned_path, &verify_env) catch {
        return error.ReportedFailure;
    };
    defer verified.deinit(gpa);

    // 2. Fix DEVELOPER_DIR from verified result and run all SDK queries + metal_bin re-check under clean_env.
    var clean_env = try buildAllowListedEnv(gpa, verified.developer_dir, tmp_abs, tmp_abs);
    defer clean_env.deinit();

    try verifyMetalInCleanEnv(gpa, io, &clean_env, verified.metal_bin, verified.admitted, verified.installed_dir);

    const dev_xcrun = try std.fs.path.join(gpa, &.{ verified.developer_dir, "usr", "bin", "xcrun" });
    defer gpa.free(dev_xcrun);
    const xcrun_bin: []const u8 = if (isExecutableFile(io, dev_xcrun)) dev_xcrun else "/usr/bin/xcrun";

    const sdk_path = runXcrunQuery(gpa, io, xcrun_bin, &clean_env, "--show-sdk-path") catch return error.ReportedFailure;
    defer gpa.free(sdk_path);
    const sdk_version = runXcrunQuery(gpa, io, xcrun_bin, &clean_env, "--show-sdk-version") catch return error.ReportedFailure;
    defer gpa.free(sdk_version);
    const sdk_build_version = runXcrunQuery(gpa, io, xcrun_bin, &clean_env, "--show-sdk-build-version") catch return error.ReportedFailure;
    defer gpa.free(sdk_build_version);

    if (!std.fs.path.isAbsolute(sdk_path)) {
        std.debug.print("[qs-aot] ERROR: xcrun --show-sdk-path returned non-absolute path '{s}'\n", .{sdk_path});
        return error.ReportedFailure;
    }

    // 3. Content manifests using separate (dev, ino, size, ctime) reuse cache.
    var hc = if (hash_cache_path) |hcp|
        HashCache.load(gpa, io, hcp)
    else
        HashCache{ .allocator = gpa };
    defer hc.deinit();

    const metal_bin_hex = hc.hashFile(io, verified.metal_bin) catch |err| {
        std.debug.print("[qs-aot] ERROR: failed to hash metal '{s}': {}\n", .{ verified.metal_bin, err });
        return error.ReportedFailure;
    };
    const metallib_hex = hc.hashFile(io, verified.metallib_bin) catch |err| {
        std.debug.print("[qs-aot] ERROR: failed to hash metallib '{s}': {}\n", .{ verified.metallib_bin, err });
        return error.ReportedFailure;
    };
    const inst_manifest_hex = hashInstalledDirManifest(gpa, io, &hc, verified.installed_dir) catch {
        return error.ReportedFailure;
    };
    const tc_include_dir = locateToolchainIncludeDir(gpa, io, verified.installed_dir) catch {
        return error.ReportedFailure;
    };
    defer gpa.free(tc_include_dir);
    const inc_manifest_hex = hashIncludeDirManifest(gpa, io, &hc, tc_include_dir) catch {
        return error.ReportedFailure;
    };

    if (hash_cache_path) |hcp| {
        hc.save(io, hcp);
    }

    const rec: IdentityRecord = .{
        .metal_bin = verified.metal_bin,
        .metallib_bin = verified.metallib_bin,
        .installed_dir = verified.installed_dir,
        .developer_dir = verified.developer_dir,
        .admitted_version = verified.admitted,
        .compiler_version = verified.compiler,
        .sdk_path = sdk_path,
        .sdk_version = sdk_version,
        .sdk_build_version = sdk_build_version,
        .metal_bin_sha256 = metal_bin_hex[0..],
        .metallib_sha256 = metallib_hex[0..],
        .installed_dir_manifest_sha256 = inst_manifest_hex[0..],
        .toolchain_include_dir = tc_include_dir,
        .toolchain_include_manifest_sha256 = inc_manifest_hex[0..],
    };
    const rec_bytes = try serializeIdentityRecord(gpa, rec);
    defer gpa.free(rec_bytes);

    try writeFileIfChanged(gpa, io, record_out_path, rec_bytes);
}

// ---------------------------------------------------------------------------
// Step 2: Probes (`--probe`)
// ---------------------------------------------------------------------------

// Single owner of pins.tsv parsing (S5): query fetch-pinned.sh --probe-rejects
// (which enforces host filtering and format validation) instead of re-parsing pins.tsv.
fn loadKnownRejectsFromFetchPinned(
    allocator: std.mem.Allocator,
    io: std.Io,
    clean_env: *const std.process.Environ.Map,
    fetch_pinned_path: []const u8,
    admitted_version: []const u8,
) !std.ArrayListUnmanaged(KnownReject) {
    const pin_name = try std.fmt.allocPrint(allocator, "metal-probe-rejects-{s}", .{admitted_version});
    defer allocator.free(pin_name);

    const res = runProcess(allocator, io, &.{ fetch_pinned_path, "--probe-rejects", pin_name }, clean_env) catch |err| {
        std.debug.print("[qs-aot] ERROR: failed to spawn '{s} --probe-rejects {s}': {}\n", .{ fetch_pinned_path, pin_name, err });
        return error.ReportedFailure;
    };
    defer allocator.free(res.stdout);
    defer allocator.free(res.stderr);

    const ok = switch (res.term) {
        .exited => |code| code == 0,
        else => false,
    };
    if (!ok) {
        std.debug.print(
            "[qs-aot] ERROR: '{s} --probe-rejects {s}' failed:\n{s}\n",
            .{ fetch_pinned_path, pin_name, res.stderr },
        );
        return error.ReportedFailure;
    }

    const pin = std.mem.trim(u8, res.stdout, " \t\r\n");
    if (pin.len == 0) {
        std.debug.print("[qs-aot] ERROR: empty probe-rejects list for '{s}'\n", .{pin_name});
        return error.ReportedFailure;
    }

    var out: std.ArrayListUnmanaged(KnownReject) = .empty;
    errdefer {
        for (out.items) |r| allocator.free(r.diag_class);
        out.deinit(allocator);
    }
    var items = std.mem.splitScalar(u8, pin, ',');
    while (items.next()) |item| {
        const colon = std.mem.indexOfScalar(u8, item, ':') orelse {
            std.debug.print("[qs-aot] ERROR: malformed metal-probe-rejects entry '{s}'\n", .{item});
            return error.ReportedFailure;
        };
        const rc_val = std.fmt.parseInt(u8, item[0..colon], 10) catch {
            std.debug.print("[qs-aot] ERROR: invalid exit code in metal-probe-rejects '{s}'\n", .{item});
            return error.ReportedFailure;
        };
        const cls = item[colon + 1 ..];
        if (rc_val == 0 or cls.len == 0) return error.ReportedFailure;
        try out.append(allocator, .{
            .exit_code = rc_val,
            .diag_class = try allocator.dupe(u8, cls),
        });
    }
    return out;
}

fn classifyProbeDiagnostic(stderr: []const u8) []const u8 {
    if (std.mem.indexOf(u8, stderr, "unknown argument:") != null or
        std.mem.indexOf(u8, stderr, "unsupported option") != null or
        std.mem.indexOf(u8, stderr, "unrecognized command-line option") != null or
        std.mem.indexOf(u8, stderr, "unknown option") != null)
    {
        return "unknown_flag";
    }
    if (std.mem.indexOf(u8, stderr, "version-min") != null or
        std.mem.indexOf(u8, stderr, "deployment target") != null or
        std.mem.indexOf(u8, stderr, "requires macOS") != null or
        std.mem.indexOf(u8, stderr, "is only available on") != null)
    {
        return "min_os_required";
    }
    if (std.mem.indexOf(u8, stderr, "invalid value 'metal4") != null or
        std.mem.indexOf(u8, stderr, "unsupported metal4") != null or
        (std.mem.indexOf(u8, stderr, "metal4") != null and
            (std.mem.indexOf(u8, stderr, "not supported") != null or std.mem.indexOf(u8, stderr, "unsupported") != null)))
    {
        return "unsupported_std";
    }
    return "unknown_diagnostic";
}

fn isKnownReject(rejects: []const KnownReject, exit_code: u8, diag_class: []const u8) bool {
    for (rejects) |r| {
        if (r.exit_code == exit_code and std.mem.eql(u8, r.diag_class, diag_class)) return true;
    }
    return false;
}

const ProbeOutcome = struct {
    accepted: bool,
    tag: []u8,
};

fn runClassifiedProbe(
    allocator: std.mem.Allocator,
    io: std.Io,
    clean_env: *const std.process.Environ.Map,
    id: IdentityRecord,
    rejects: []const KnownReject,
    probe_name: []const u8,
    src_path: []const u8,
    air_path: []const u8,
    lib_path: []const u8,
    extra_flags: []const []const u8,
) !ProbeOutcome {
    var argv: std.ArrayListUnmanaged([]const u8) = .empty;
    defer argv.deinit(allocator);
    try argv.append(allocator, id.metal_bin);
    try argv.appendSlice(allocator, &.{ "-isysroot", id.sdk_path });
    try argv.appendSlice(allocator, extra_flags);
    try argv.appendSlice(allocator, &.{ "-c", src_path, "-o", air_path });

    const r1 = runProcess(allocator, io, argv.items, clean_env) catch |err| {
        std.debug.print("[qs-aot] ERROR: probe '{s}' failed to spawn metal '{s}': {}\n", .{ probe_name, id.metal_bin, err });
        return error.ReportedFailure;
    };
    defer allocator.free(r1.stdout);
    defer allocator.free(r1.stderr);

    switch (r1.term) {
        .exited => |code| {
            if (code == 0) {
                const r2 = runProcess(allocator, io, &.{ id.metallib_bin, air_path, "-o", lib_path }, clean_env) catch |err| {
                    std.debug.print("[qs-aot] ERROR: probe '{s}' failed to spawn metallib '{s}': {}\n", .{ probe_name, id.metallib_bin, err });
                    return error.ReportedFailure;
                };
                defer allocator.free(r2.stdout);
                defer allocator.free(r2.stderr);
                const link_ok = switch (r2.term) {
                    .exited => |lc| lc == 0,
                    else => false,
                };
                if (!link_ok) {
                    std.debug.print("[qs-aot] ERROR: probe '{s}' metallib link failed:\n{s}\n", .{ probe_name, r2.stderr });
                    return error.ReportedFailure;
                }
                return .{ .accepted = true, .tag = try allocator.dupe(u8, "ok:0") };
            }
            const diag_class = classifyProbeDiagnostic(r1.stderr);
            if (!isKnownReject(rejects, code, diag_class)) {
                std.debug.print(
                    "[qs-aot] ERROR: probe '{s}' failed with unadmitted reject (rc={d}, class={s}); refusing fallback:\n{s}\n",
                    .{ probe_name, code, diag_class, r1.stderr },
                );
                return error.ReportedFailure;
            }
            return .{
                .accepted = false,
                .tag = try std.fmt.allocPrint(allocator, "reject:{d}:{s}", .{ code, diag_class }),
            };
        },
        else => {
            std.debug.print("[qs-aot] ERROR: probe '{s}' terminated abnormally (signal/fault); refusing fallback:\n{s}\n", .{ probe_name, r1.stderr });
            return error.ReportedFailure;
        },
    }
}

fn serializeProbeRecord(allocator: std.mem.Allocator, pr: ProbeRecord) ![]u8 {
    return std.fmt.allocPrint(
        allocator,
        "format=" ++ PROBE_FORMAT ++ "\n" ++
            "math_flag_kind={s}\n" ++
            "metal32_needs_min_os={d}\n" ++
            "has_metal4={d}\n" ++
            "metal4_needs_min_os={d}\n" ++
            "probe_metal32_base={s}\n" ++
            "probe_metal32_minos={s}\n" ++
            "probe_math_fmetal={s}\n" ++
            "probe_math_fmath={s}\n" ++
            "probe_metal4_base={s}\n" ++
            "probe_metal4_minos={s}\n",
        .{
            @tagName(pr.math_flag_kind),
            @intFromBool(pr.metal32_needs_min_os),
            @intFromBool(pr.has_metal4),
            @intFromBool(pr.metal4_needs_min_os),
            pr.probe_metal32_base,
            pr.probe_metal32_minos,
            pr.probe_math_fmetal,
            pr.probe_math_fmath,
            pr.probe_metal4_base,
            pr.probe_metal4_minos,
        },
    );
}

fn parseProbeRecord(allocator: std.mem.Allocator, content: []const u8) !ProbeRecord {
    var format_ok = false;
    var math_flag_kind: ?MathFlagKind = null;
    var metal32_needs_min_os: ?bool = null;
    var has_metal4: ?bool = null;
    var metal4_needs_min_os: ?bool = null;
    var probe_metal32_base: ?[]const u8 = null;
    var probe_metal32_minos: ?[]const u8 = null;
    var probe_math_fmetal: ?[]const u8 = null;
    var probe_math_fmath: ?[]const u8 = null;
    var probe_metal4_base: ?[]const u8 = null;
    var probe_metal4_minos: ?[]const u8 = null;

    var lines = std.mem.splitScalar(u8, content, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (line.len == 0) continue;
        const eq = std.mem.indexOfScalar(u8, line, '=') orelse return error.InvalidProbeRecord;
        const key = line[0..eq];
        const val = line[eq + 1 ..];
        if (val.len == 0) return error.InvalidProbeRecord;
        if (std.mem.eql(u8, key, "format")) {
            if (!std.mem.eql(u8, val, PROBE_FORMAT)) return error.InvalidProbeRecord;
            format_ok = true;
        } else if (std.mem.eql(u8, key, "math_flag_kind")) {
            math_flag_kind = try parseMathFlagKind(val);
        } else if (std.mem.eql(u8, key, "metal32_needs_min_os")) {
            metal32_needs_min_os = try parseBool01(val);
        } else if (std.mem.eql(u8, key, "has_metal4")) {
            has_metal4 = try parseBool01(val);
        } else if (std.mem.eql(u8, key, "metal4_needs_min_os")) {
            metal4_needs_min_os = try parseBool01(val);
        } else if (std.mem.eql(u8, key, "probe_metal32_base")) {
            probe_metal32_base = val;
        } else if (std.mem.eql(u8, key, "probe_metal32_minos")) {
            probe_metal32_minos = val;
        } else if (std.mem.eql(u8, key, "probe_math_fmetal")) {
            probe_math_fmetal = val;
        } else if (std.mem.eql(u8, key, "probe_math_fmath")) {
            probe_math_fmath = val;
        } else if (std.mem.eql(u8, key, "probe_metal4_base")) {
            probe_metal4_base = val;
        } else if (std.mem.eql(u8, key, "probe_metal4_minos")) {
            probe_metal4_minos = val;
        } else {
            return error.InvalidProbeRecord;
        }
    }

    if (!format_ok) return error.InvalidProbeRecord;
    const p32b = try allocator.dupe(u8, probe_metal32_base orelse return error.InvalidProbeRecord);
    errdefer allocator.free(p32b);
    const p32m = try allocator.dupe(u8, probe_metal32_minos orelse return error.InvalidProbeRecord);
    errdefer allocator.free(p32m);
    const pfm = try allocator.dupe(u8, probe_math_fmetal orelse return error.InvalidProbeRecord);
    errdefer allocator.free(pfm);
    const pfa = try allocator.dupe(u8, probe_math_fmath orelse return error.InvalidProbeRecord);
    errdefer allocator.free(pfa);
    const p4b = try allocator.dupe(u8, probe_metal4_base orelse return error.InvalidProbeRecord);
    errdefer allocator.free(p4b);
    const p4m = try allocator.dupe(u8, probe_metal4_minos orelse return error.InvalidProbeRecord);

    return .{
        .math_flag_kind = math_flag_kind orelse return error.InvalidProbeRecord,
        .metal32_needs_min_os = metal32_needs_min_os orelse return error.InvalidProbeRecord,
        .has_metal4 = has_metal4 orelse return error.InvalidProbeRecord,
        .metal4_needs_min_os = metal4_needs_min_os orelse return error.InvalidProbeRecord,
        .probe_metal32_base = p32b,
        .probe_metal32_minos = p32m,
        .probe_math_fmetal = pfm,
        .probe_math_fmath = pfa,
        .probe_metal4_base = p4b,
        .probe_metal4_minos = p4m,
    };
}

fn runProbeMode(
    gpa: std.mem.Allocator,
    io: std.Io,
    probe_out_path: []const u8,
    base_record_path: []const u8,
    fetch_pinned_path: []const u8,
    need_metal4: bool,
) !void {
    errdefer deleteFileQuiet(io, probe_out_path);

    const id_bytes = std.Io.Dir.cwd().readFileAlloc(io, base_record_path, gpa, .limited(256 * 1024)) catch {
        std.debug.print("[qs-aot] ERROR: failed to read identity record '{s}'\n", .{base_record_path});
        return error.ReportedFailure;
    };
    defer gpa.free(id_bytes);
    const id = parseIdentityRecord(gpa, id_bytes) catch {
        std.debug.print("[qs-aot] ERROR: malformed identity record '{s}'\n", .{base_record_path});
        return error.ReportedFailure;
    };
    defer id.deinit(gpa);

    const parent_path = std.fs.path.dirname(probe_out_path) orelse ".";
    try std.Io.Dir.cwd().createDirPath(io, parent_path);
    var parent_dir = try std.Io.Dir.cwd().openDir(io, parent_path, .{});
    defer parent_dir.close(io);

    const tmp_rel = ".qs_aot_probe_tmp";
    parent_dir.deleteTree(io, tmp_rel) catch {};
    try parent_dir.createDir(io, tmp_rel, .default_dir);
    defer parent_dir.deleteTree(io, tmp_rel) catch {};
    var tmp_dir = try parent_dir.openDir(io, tmp_rel, .{});
    defer tmp_dir.close(io);
    const tmp_abs = try std.fs.path.join(gpa, &.{ parent_path, tmp_rel });
    defer gpa.free(tmp_abs);

    var clean_env = try buildAllowListedEnv(gpa, id.developer_dir, tmp_abs, tmp_abs);
    defer clean_env.deinit();

    var rejects = try loadKnownRejectsFromFetchPinned(gpa, io, &clean_env, fetch_pinned_path, id.admitted_version);
    defer {
        for (rejects.items) |r| gpa.free(r.diag_class);
        rejects.deinit(gpa);
    }

    // Write probe32.metal
    {
        var f = try tmp_dir.createFile(io, "probe32.metal", .{});
        defer f.close(io);
        try f.writeStreamingAll(io, "kernel void _qs_probe32(device int* p [[buffer(0)]]) { p[0] = 1; }\n");
    }
    const p32_src = try std.fs.path.join(gpa, &.{ tmp_abs, "probe32.metal" });
    defer gpa.free(p32_src);
    const p32_air = try std.fs.path.join(gpa, &.{ tmp_abs, "probe32.air" });
    defer gpa.free(p32_air);
    const p32_lib = try std.fs.path.join(gpa, &.{ tmp_abs, "probe32.metallib" });
    defer gpa.free(p32_lib);

    // Single owner for std and min-OS flags (S3: metal_units.MetalStd).
    const m32_std = metal_units.MetalStd.metal3_2.stdFlag();
    const m32_min_os = metal_units.MetalStd.metal3_2.minOsFlag();
    const m40_std = metal_units.MetalStd.metal4_0.stdFlag();
    const m40_min_os = metal_units.MetalStd.metal4_0.minOsFlag();

    // Probe 1: metal3.2 — probe bare `-std=metal3.2` (with `-isysroot <sdk>`) FIRST and omit
    // `-mmacosx-version-min=15.0` whenever accepted so every precompiled unit's AIR target triple
    // matches `xcrun -sdk macosx` and runtime Metal JIT (no silent AIR version downgrade).
    // Fall back to `m32_min_os` only if rejected with an admitted pins.tsv class.
    const r_m32_base = try runClassifiedProbe(
        gpa,
        io,
        &clean_env,
        id,
        rejects.items,
        "metal32_base",
        p32_src,
        p32_air,
        p32_lib,
        &.{m32_std},
    );
    const p32_base_tag: []u8 = r_m32_base.tag;
    defer gpa.free(p32_base_tag);
    var p32_minos_tag: []u8 = try gpa.dupe(u8, "skipped");
    defer gpa.free(p32_minos_tag);

    var metal32_needs_min_os = false;
    if (!r_m32_base.accepted) {
        const r_m32_min = try runClassifiedProbe(
            gpa,
            io,
            &clean_env,
            id,
            rejects.items,
            "metal32_minos",
            p32_src,
            p32_air,
            p32_lib,
            &.{ m32_std, m32_min_os },
        );
        gpa.free(p32_minos_tag);
        p32_minos_tag = r_m32_min.tag;
        if (!r_m32_min.accepted) {
            std.debug.print("[qs-aot] ERROR: Metal 3.2 probe rejected with and without {s} ({s})\n", .{ m32_min_os, p32_minos_tag });
            return error.ReportedFailure;
        }
        metal32_needs_min_os = true;
    }

    // Probe 2: math mode + fp32-functions flags from `math_mode.zig` (-fmetal-math-mode=safe -fmetal-math-fp32-functions=precise -> -fmath-mode=safe -> -fno-fast-math)
    const prec_opts = metal_units.compileOptions(.precise, .metal3_2);
    const m32_fmetal: []const []const u8 = if (metal32_needs_min_os)
        &.{ m32_std, m32_min_os, "-O2", prec_opts.metal_math_mode_flag, prec_opts.metal_fp32_functions_flag }
    else
        &.{ m32_std, "-O2", prec_opts.metal_math_mode_flag, prec_opts.metal_fp32_functions_flag };
    const r_fmetal = try runClassifiedProbe(
        gpa,
        io,
        &clean_env,
        id,
        rejects.items,
        "math_fmetal",
        p32_src,
        p32_air,
        p32_lib,
        m32_fmetal,
    );
    defer gpa.free(r_fmetal.tag);

    var math_flag_kind: MathFlagKind = .fmetal_math_mode;
    var r_fmath_tag: []u8 = try gpa.dupe(u8, "skipped");
    defer gpa.free(r_fmath_tag);

    if (!r_fmetal.accepted) {
        const m32_fmath: []const []const u8 = if (metal32_needs_min_os)
            &.{ m32_std, m32_min_os, "-O2", "-fmath-mode=safe" }
        else
            &.{ m32_std, "-O2", "-fmath-mode=safe" };
        const r_fmath = try runClassifiedProbe(
            gpa,
            io,
            &clean_env,
            id,
            rejects.items,
            "math_fmath",
            p32_src,
            p32_air,
            p32_lib,
            m32_fmath,
        );
        gpa.free(r_fmath_tag);
        r_fmath_tag = r_fmath.tag;

        if (r_fmath.accepted) {
            math_flag_kind = .fmath_mode;
        } else {
            const m32_legacy: []const []const u8 = if (metal32_needs_min_os)
                &.{ m32_std, m32_min_os, "-O2", "-fno-fast-math" }
            else
                &.{ m32_std, "-O2", "-fno-fast-math" };
            const r_legacy = try runClassifiedProbe(
                gpa,
                io,
                &clean_env,
                id,
                rejects.items,
                "math_legacy",
                p32_src,
                p32_air,
                p32_lib,
                m32_legacy,
            );
            defer gpa.free(r_legacy.tag);
            if (!r_legacy.accepted) {
                std.debug.print("[qs-aot] ERROR: all math-mode probes rejected ({s})\n", .{r_legacy.tag});
                return error.ReportedFailure;
            }
            math_flag_kind = .legacy_fast_math;
        }
    }

    // Probe 3 & 4: declared metal4.0 std (no silent 4.1 override, no silent Metal 3.2 fallback).
    var has_metal4 = false;
    var metal4_needs_min_os = false;
    var p4_base_tag: []u8 = try gpa.dupe(u8, "skipped");
    defer gpa.free(p4_base_tag);
    var p4_minos_tag: []u8 = try gpa.dupe(u8, "skipped");
    defer gpa.free(p4_minos_tag);

    if (need_metal4) {
        {
            var f = try tmp_dir.createFile(io, "probe40.metal", .{});
            defer f.close(io);
            try f.writeStreamingAll(io,
                \\#include <metal_stdlib>
                \\#include <metal_tensor>
                \\using namespace metal;
                \\kernel void _qs_probe40(device int* p [[buffer(0)]]) { p[0] = 1; }
                \\
            );
        }
        const p40_src = try std.fs.path.join(gpa, &.{ tmp_abs, "probe40.metal" });
        defer gpa.free(p40_src);
        const p40_air = try std.fs.path.join(gpa, &.{ tmp_abs, "probe40.air" });
        defer gpa.free(p40_air);
        const p40_lib = try std.fs.path.join(gpa, &.{ tmp_abs, "probe40.metallib" });
        defer gpa.free(p40_lib);

        // Probe bare `-std=metal4.0` (with `-isysroot <sdk>`) FIRST and omit `-mmacosx-version-min=26.0`
        // whenever accepted. Pinning `-mmacosx-version-min=26.0` downgrades Metal 4.0 NAX
        // `mpp::tensor_ops::matmul2d` AIR from `air64_v29-apple-macosx27.2.0` to
        // `air64_v28-apple-macosx26.0.0`, which causes silent numerical corruption (e.g. half-scale
        // Q4-G64 NAX accumulation and SDPA drift) on Metal 4.1 / M5 NAX hardware.
        // Fall back to `m40_min_os` only if the toolchain rejects bare `-std=metal4.0` with an
        // admitted pins.tsv reject class.
        const r_m4_base = try runClassifiedProbe(
            gpa,
            io,
            &clean_env,
            id,
            rejects.items,
            "metal40_base",
            p40_src,
            p40_air,
            p40_lib,
            &.{m40_std},
        );
        gpa.free(p4_base_tag);
        p4_base_tag = r_m4_base.tag;

        if (r_m4_base.accepted) {
            has_metal4 = true;
            metal4_needs_min_os = false;
        } else {
            const r_m4_min = try runClassifiedProbe(
                gpa,
                io,
                &clean_env,
                id,
                rejects.items,
                "metal40_minos",
                p40_src,
                p40_air,
                p40_lib,
                &.{ m40_std, m40_min_os },
            );
            gpa.free(p4_minos_tag);
            p4_minos_tag = r_m4_min.tag;
            if (r_m4_min.accepted) {
                has_metal4 = true;
                metal4_needs_min_os = true;
            } else {
                std.debug.print(
                    "[qs-aot] ERROR: declared metal4.0 units require a Metal 4 SDK, but '{s}' rejected {s} (refusing silent Metal 3.2 fallback)\n",
                    .{ id.metal_bin, m40_std },
                );
                return error.ReportedFailure;
            }
        }
    }

    const pr: ProbeRecord = .{
        .math_flag_kind = math_flag_kind,
        .metal32_needs_min_os = metal32_needs_min_os,
        .has_metal4 = has_metal4,
        .metal4_needs_min_os = metal4_needs_min_os,
        .probe_metal32_base = p32_base_tag,
        .probe_metal32_minos = p32_minos_tag,
        .probe_math_fmetal = r_fmetal.tag,
        .probe_math_fmath = r_fmath_tag,
        .probe_metal4_base = p4_base_tag,
        .probe_metal4_minos = p4_minos_tag,
    };
    const pr_bytes = try serializeProbeRecord(gpa, pr);
    defer gpa.free(pr_bytes);
    try writeFileIfChanged(gpa, io, probe_out_path, pr_bytes);
}

// ---------------------------------------------------------------------------
// Step 3: Compile from Records (zero xcrun / PATH lookups)
// ---------------------------------------------------------------------------

const WorkerCtx = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    clean_env: *const std.process.Environ.Map,
    id: *const IdentityRecord,
    probe: *const ProbeRecord,
    tmp_dir: std.Io.Dir,
    tmp_dir_abs: []const u8,
    jobs: []Job,
    next_idx: std.atomic.Value(usize),
};

fn compileOneJob(ctx: *WorkerCtx, idx: usize) void {
    const job = &ctx.jobs[idx];
    const opts = metal_units.compileOptions(job.mode, job.metal_std);
    job.lang_ver = opts.lang_ver;

    const src_name = std.fmt.allocPrint(ctx.allocator, "{s}.metal", .{job.stable_stem}) catch {
        job.err_msg = "oom";
        return;
    };
    defer ctx.allocator.free(src_name);
    const air_name = std.fmt.allocPrint(ctx.allocator, "{s}.air", .{job.stable_stem}) catch {
        job.err_msg = "oom";
        return;
    };
    defer ctx.allocator.free(air_name);

    const mode_name = job.mode.name();
    const rel_src_in_tmp = std.fmt.allocPrint(ctx.allocator, "{s}/{s}", .{ mode_name, src_name }) catch {
        job.err_msg = "oom";
        return;
    };
    defer ctx.allocator.free(rel_src_in_tmp);

    {
        var f = ctx.tmp_dir.createFile(ctx.io, rel_src_in_tmp, .{}) catch {
            job.err_msg = "failed to create temp .metal source";
            return;
        };
        defer f.close(ctx.io);
        f.writeStreamingAll(ctx.io, job.source) catch {
            job.err_msg = "failed to write temp .metal source";
            return;
        };
    }

    const mode_dir_path = std.fs.path.join(ctx.allocator, &.{ ctx.tmp_dir_abs, mode_name }) catch {
        job.err_msg = "oom";
        return;
    };
    defer ctx.allocator.free(mode_dir_path);

    const lib_rel = std.fmt.allocPrint(ctx.allocator, "../../{s}", .{job.lib_filename}) catch {
        job.err_msg = "oom";
        return;
    };
    defer ctx.allocator.free(lib_rel);

    var argv: std.ArrayListUnmanaged([]const u8) = .empty;
    defer argv.deinit(ctx.allocator);
    argv.append(ctx.allocator, ctx.id.metal_bin) catch return;
    argv.appendSlice(ctx.allocator, &.{ "-isysroot", ctx.id.sdk_path }) catch return;
    argv.append(ctx.allocator, opts.std_flag) catch return;
    switch (job.metal_std) {
        .metal3_2 => {
            if (ctx.probe.metal32_needs_min_os) {
                argv.append(ctx.allocator, opts.min_os_flag) catch return;
            }
        },
        .metal4_0 => {
            if (ctx.probe.metal4_needs_min_os) {
                argv.append(ctx.allocator, opts.min_os_flag) catch return;
            }
        },
    }
    argv.append(ctx.allocator, "-O2") catch return;
    switch (ctx.probe.math_flag_kind) {
        .fmetal_math_mode => {
            argv.append(ctx.allocator, opts.metal_math_mode_flag) catch return;
            argv.append(ctx.allocator, opts.metal_fp32_functions_flag) catch return;
        },
        .fmath_mode, .legacy_fast_math => {
            if (job.mode != .fast) {
                job.err_msg = std.fmt.allocPrint(
                    ctx.allocator,
                    "refusing mislabelled entry for '{s}' mode '{s}': legacy math flag kind '{s}' cannot express '{s}'",
                    .{ job.name, job.mode.name(), @tagName(ctx.probe.math_flag_kind), opts.metal_fp32_functions_flag },
                ) catch "oom";
                return;
            }
            const legacy_flag = if (ctx.probe.math_flag_kind == .fmath_mode)
                opts.legacy_math_mode_flag
            else
                opts.fallback_fast_math_flag;
            argv.append(ctx.allocator, legacy_flag) catch return;
        },
    }
    argv.appendSlice(ctx.allocator, opts.macros) catch return;
    // Compile with relative `<stable_stem>.metal` / `<stable_stem>.air` inside `<tmp>/<mode>/`
    // so zero build-directory path or positional job index enters AIR or `.metallib` (#1406).
    argv.appendSlice(ctx.allocator, &.{ "-c", src_name, "-o", air_name }) catch return;

    const r1 = runProcessInDir(ctx.allocator, ctx.io, argv.items, ctx.clean_env, mode_dir_path) catch {
        job.err_msg = "failed to spawn metal compiler";
        return;
    };
    defer ctx.allocator.free(r1.stdout);
    defer ctx.allocator.free(r1.stderr);
    const compile_ok = switch (r1.term) {
        .exited => |c| c == 0,
        else => false,
    };
    if (!compile_ok) {
        job.err_msg = ctx.allocator.dupe(u8, if (r1.stderr.len > 0) r1.stderr else "metal compile failed") catch "metal compile failed";
        return;
    }

    const r2 = runProcessInDir(ctx.allocator, ctx.io, &.{ ctx.id.metallib_bin, air_name, "-o", lib_rel }, ctx.clean_env, mode_dir_path) catch {
        job.err_msg = "failed to spawn metallib linker";
        return;
    };
    defer ctx.allocator.free(r2.stdout);
    defer ctx.allocator.free(r2.stderr);
    const link_ok = switch (r2.term) {
        .exited => |c| c == 0,
        else => false,
    };
    if (!link_ok) {
        job.err_msg = ctx.allocator.dupe(u8, if (r2.stderr.len > 0) r2.stderr else "metallib link failed") catch "metallib link failed";
        return;
    }

    job.ok = true;
}

fn workerMain(ctx: *WorkerCtx) void {
    while (true) {
        const idx = ctx.next_idx.fetchAdd(1, .monotonic);
        if (idx >= ctx.jobs.len) break;
        compileOneJob(ctx, idx);
    }
}

fn cleanupPartialOut(io: std.Io, out_dir: std.Io.Dir, jobs: []const Job) void {
    out_dir.deleteFile(io, "precompiled_metallibs.zig") catch {};
    out_dir.deleteFile(io, ".precompiled_metallibs.zig.tmp") catch {};
    for (jobs) |job| {
        out_dir.deleteFile(io, job.lib_filename) catch {};
    }
}

pub fn main(init: std.process.Init) !void {
    runMain(init) catch |err| switch (err) {
        error.ReportedFailure => std.process.exit(1),
        error.UsageFailure => std.process.exit(2),
        else => return err,
    };
}

fn metalStdName(s: metal_units.MetalStd) []const u8 {
    return switch (s) {
        .metal3_2 => "metal3.2",
        .metal4_0 => "metal4.0",
    };
}

fn sanitizeUnitFilename(allocator: std.mem.Allocator, idx: usize, name: []const u8) ![]u8 {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(allocator);
    const prefix = try std.fmt.allocPrint(allocator, "unit_{d:0>3}_", .{idx});
    defer allocator.free(prefix);
    try out.appendSlice(allocator, prefix);
    for (name) |c| {
        const ok = (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9') or c == '.' or c == '_' or c == '-';
        try out.append(allocator, if (ok) c else '_');
    }
    if (!std.mem.endsWith(u8, out.items, ".metal")) {
        try out.appendSlice(allocator, ".metal");
    }
    return out.toOwnedSlice(allocator);
}

const DumpModeRecord = struct {
    mode: []const u8,
    cli_flags: []const []const u8,
    metal_math_mode_flag: []const u8,
    metal_fp32_functions_flag: []const u8,
    macros: []const []const u8,
    metal_api_math_mode: []const u8,
    metal_fp_functions: []const u8,
    macro_mask: u32,
};

const DumpHeaderRecord = struct {
    path: []const u8,
    sha256: [64]u8,
};

const DumpUnitRecord = struct {
    id: ?[]const u8,
    name: []const u8,
    source_file: []const u8,
    source_sha256: [64]u8,
    metal_std: []const u8,
    std_flag: []const u8,
    lang_ver: u32,
    aot: []const u8,
    is_generated: bool,
    entries: []const []const u8,
    headers: []const DumpHeaderRecord,
    modes: []const DumpModeRecord,
};

const DumpManifest = struct {
    format: []const u8,
    units: []const DumpUnitRecord,
};

/// Emit every unit's assembled MSL source, math-mode compile flags, and entry points directly
/// from `metal_units` + `metal_units.compileOptions` (single owner; zero duplicate tables).
fn writeUnitDump(
    gpa: std.mem.Allocator,
    io: std.Io,
    out_dir: std.Io.Dir,
    units: []const metal_units.Unit,
) !void {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const aa = arena_state.allocator();

    const dumped = try aa.alloc(DumpUnitRecord, units.len);
    for (units, 0..) |u, idx| {
        const src_file = try sanitizeUnitFilename(aa, idx, u.name);
        {
            var f = try out_dir.createFile(io, src_file, .{});
            defer f.close(io);
            try f.writeStreamingAll(io, u.source);
        }

        const sha_hex = std.fmt.bytesToHex(metal_units.sourceSha256(u.source), .lower);

        const entries_slice: []const []const u8 = if (u.entries.len > 0) blk: {
            const arr = try aa.alloc([]const u8, u.entries.len);
            for (u.entries, 0..) |e, ei| arr[ei] = e;
            break :blk arr;
        } else if (u.fn_name) |fn_n| blk: {
            const arr = try aa.alloc([]const u8, 1);
            arr[0] = fn_n;
            break :blk arr;
        } else &.{};

        const header_recs = try aa.alloc(DumpHeaderRecord, u.headers.len);
        for (u.headers, 0..) |hdr, hi| {
            header_recs[hi] = .{
                .path = hdr.path,
                .sha256 = std.fmt.bytesToHex(metal_units.sourceSha256(hdr.source), .lower),
            };
        }

        const mode_recs = try aa.alloc(DumpModeRecord, u.modes.len);
        for (u.modes, 0..) |mode, mi| {
            const opts = metal_units.compileOptions(mode, u.metal_std);
            mode_recs[mi] = .{
                .mode = mode.name(),
                .cli_flags = opts.cli_flags,
                .metal_math_mode_flag = opts.metal_math_mode_flag,
                .metal_fp32_functions_flag = opts.metal_fp32_functions_flag,
                .macros = opts.macros,
                .metal_api_math_mode = @tagName(opts.metal_api_math_mode),
                .metal_fp_functions = @tagName(opts.metal_fp_functions),
                .macro_mask = opts.macro_mask,
            };
        }

        dumped[idx] = .{
            .id = if (u.id) |uid| @tagName(uid) else null,
            .name = u.name,
            .source_file = src_file,
            .source_sha256 = sha_hex,
            .metal_std = metalStdName(u.metal_std),
            .std_flag = u.metal_std.stdFlag(),
            .lang_ver = u.metal_std.langVer(),
            .aot = @tagName(u.aot),
            .is_generated = u.is_generated,
            .entries = entries_slice,
            .headers = header_recs,
            .modes = mode_recs,
        };
    }

    const manifest: DumpManifest = .{
        .format = UNIT_DUMP_FORMAT,
        .units = dumped,
    };
    const json_bytes = try std.json.Stringify.valueAlloc(aa, manifest, .{ .whitespace = .indent_2 });

    const tmp_name = ".manifest.json.tmp";
    {
        var f = try out_dir.createFile(io, tmp_name, .{});
        defer f.close(io);
        try f.writeStreamingAll(io, json_bytes);
        try f.writeStreamingAll(io, "\n");
    }
    try out_dir.rename(tmp_name, out_dir, "manifest.json", io);
}

fn runDumpUnitsMode(gpa: std.mem.Allocator, io: std.Io, out_dir_path: []const u8) !void {
    try std.Io.Dir.cwd().createDirPath(io, out_dir_path);
    var out_dir = try std.Io.Dir.cwd().openDir(io, out_dir_path, .{});
    defer out_dir.close(io);
    try writeUnitDump(gpa, io, out_dir, &metal_units.units);
}

fn runMain(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var args: std.ArrayListUnmanaged([]const u8) = .empty;
    defer args.deinit(gpa);
    var it = try init.minimal.args.iterateAllocator(gpa);
    defer it.deinit();
    while (it.next()) |a| try args.append(gpa, a);

    // Inspection dump: --dump-units <out_dir>
    if (args.items.len >= 2 and std.mem.eql(u8, args.items[1], "--dump-units")) {
        if (args.items.len != 3) {
            std.debug.print("usage: qs-aot --dump-units <out_dir>\n", .{});
            return error.UsageFailure;
        }
        return runDumpUnitsMode(gpa, io, args.items[2]);
    }

    // Canonical identity+probe digest: --identity-hash <base_record_in> <probe_record_in>
    if (args.items.len >= 2 and std.mem.eql(u8, args.items[1], "--identity-hash")) {
        if (args.items.len != 4) {
            std.debug.print("usage: qs-aot --identity-hash <base_record_in> <probe_record_in>\n", .{});
            return error.UsageFailure;
        }
        const id_bytes = std.Io.Dir.cwd().readFileAlloc(io, args.items[2], gpa, .limited(256 * 1024)) catch {
            std.debug.print("[qs-aot] ERROR: failed to read identity record '{s}'\n", .{args.items[2]});
            return error.ReportedFailure;
        };
        defer gpa.free(id_bytes);
        const id = parseIdentityRecord(gpa, id_bytes) catch {
            std.debug.print("[qs-aot] ERROR: malformed identity record '{s}'\n", .{args.items[2]});
            return error.ReportedFailure;
        };
        defer id.deinit(gpa);
        const pr_bytes = std.Io.Dir.cwd().readFileAlloc(io, args.items[3], gpa, .limited(256 * 1024)) catch {
            std.debug.print("[qs-aot] ERROR: failed to read probe record '{s}'\n", .{args.items[3]});
            return error.ReportedFailure;
        };
        defer gpa.free(pr_bytes);
        const pr = parseProbeRecord(gpa, pr_bytes) catch {
            std.debug.print("[qs-aot] ERROR: malformed probe record '{s}'\n", .{args.items[3]});
            return error.ReportedFailure;
        };
        defer pr.deinit(gpa);
        const digest_hex = computeIdentityProbeSha256Hex(id_bytes, pr_bytes);
        var stdout_buf: [128]u8 = undefined;
        var stdout_w = std.Io.File.stdout().writer(io, &stdout_buf);
        try stdout_w.interface.print("{s}\n", .{digest_hex});
        try stdout_w.interface.flush();
        return;
    }

    // Step 1: --identity <base_record_out> <fetch_pinned_sh> [--hash-cache <cache_file>]
    if (args.items.len >= 2 and std.mem.eql(u8, args.items[1], "--identity")) {
        if (args.items.len < 4) {
            std.debug.print("usage: qs-aot --identity <base_record_out> <fetch_pinned_sh> [--hash-cache <cache_file>]\n", .{});
            return error.UsageFailure;
        }
        const rec_out = args.items[2];
        const fp_sh = args.items[3];
        var hash_cache_path: ?[]const u8 = null;
        var hash_cache_owned: ?[]u8 = null;
        defer if (hash_cache_owned) |p| gpa.free(p);
        var ai: usize = 4;
        while (ai < args.items.len) : (ai += 1) {
            if (std.mem.eql(u8, args.items[ai], "--hash-cache")) {
                if (ai + 1 >= args.items.len) return error.UsageFailure;
                ai += 1;
                hash_cache_path = args.items[ai];
            } else if (std.mem.startsWith(u8, args.items[ai], "--hash-cache-dir=")) {
                const dir_s = args.items[ai]["--hash-cache-dir=".len..];
                if (dir_s.len == 0) return error.UsageFailure;
                if (hash_cache_owned) |old| gpa.free(old);
                hash_cache_owned = try std.fs.path.join(gpa, &.{ dir_s, "qs-aot-hash-cache.tsv" });
                hash_cache_path = hash_cache_owned;
            } else {
                std.debug.print("[qs-aot] ERROR: unknown argument '{s}'\n", .{args.items[ai]});
                return error.UsageFailure;
            }
        }
        return runIdentityMode(gpa, io, init, rec_out, fp_sh, hash_cache_path);
    }

    // Step 2: --probe <probe_record_out> <base_record_in> <fetch_pinned_sh> [--need-metal4=0|1]
    if (args.items.len >= 2 and std.mem.eql(u8, args.items[1], "--probe")) {
        if (args.items.len < 5) {
            std.debug.print("usage: qs-aot --probe <probe_record_out> <base_record_in> <fetch_pinned_sh> [--need-metal4=0|1]\n", .{});
            return error.UsageFailure;
        }
        const probe_out = args.items[2];
        const base_in = args.items[3];
        const fetch_pinned_in = args.items[4];
        var need_m4 = tableNeedsMetal4();
        var ai: usize = 5;
        while (ai < args.items.len) : (ai += 1) {
            if (std.mem.eql(u8, args.items[ai], "--need-metal4=0")) {
                need_m4 = false;
            } else if (std.mem.eql(u8, args.items[ai], "--need-metal4=1")) {
                need_m4 = true;
            } else {
                std.debug.print("[qs-aot] ERROR: unknown argument '{s}'\n", .{args.items[ai]});
                return error.UsageFailure;
            }
        }
        return runProbeMode(gpa, io, probe_out, base_in, fetch_pinned_in, need_m4);
    }

    // Step 3: <out_dir> --identity-file <base_record> --probe-file <probe_record> [--test-unit ...]
    if (args.items.len < 6) {
        std.debug.print(
            "usage: qs-aot <out_dir> --identity-file <base_record> --probe-file <probe_record> [--test-unit <name>:<mode>:<std>:<file>]...\n",
            .{},
        );
        return error.UsageFailure;
    }

    const out_dir_path = args.items[1];
    var identity_file_path: ?[]const u8 = null;
    var probe_file_path: ?[]const u8 = null;

    const TestUnitSpec = struct {
        name: []const u8,
        mode: metal_units.MathMode,
        metal_std: metal_units.MetalStd,
        source: []u8,
    };
    var test_specs: std.ArrayListUnmanaged(TestUnitSpec) = .empty;
    defer {
        for (test_specs.items) |s| gpa.free(s.source);
        test_specs.deinit(gpa);
    }

    var ai: usize = 2;
    while (ai < args.items.len) : (ai += 1) {
        if (std.mem.eql(u8, args.items[ai], "--identity-file")) {
            if (ai + 1 >= args.items.len) return error.UsageFailure;
            ai += 1;
            identity_file_path = args.items[ai];
        } else if (std.mem.eql(u8, args.items[ai], "--probe-file")) {
            if (ai + 1 >= args.items.len) return error.UsageFailure;
            ai += 1;
            probe_file_path = args.items[ai];
        } else if (std.mem.eql(u8, args.items[ai], "--test-unit")) {
            if (ai + 1 >= args.items.len) {
                std.debug.print("[qs-aot] ERROR: --test-unit requires <name>:<mode>:<std>:<file>\n", .{});
                return error.UsageFailure;
            }
            ai += 1;
            const raw = args.items[ai];
            var parts = std.mem.splitScalar(u8, raw, ':');
            const nm = parts.next() orelse return error.InvalidTestUnit;
            const mode_s = parts.next() orelse return error.InvalidTestUnit;
            const std_s = parts.next() orelse return error.InvalidTestUnit;
            const file_path = parts.rest();
            if (nm.len == 0 or file_path.len == 0) return error.InvalidTestUnit;
            const src_bytes = try std.Io.Dir.cwd().readFileAlloc(io, file_path, gpa, .limited(16 * 1024 * 1024));
            try test_specs.append(gpa, .{
                .name = nm,
                .mode = try parseMode(mode_s),
                .metal_std = try parseStd(std_s),
                .source = src_bytes,
            });
        } else {
            std.debug.print("[qs-aot] ERROR: unknown argument '{s}'\n", .{args.items[ai]});
            return error.UsageFailure;
        }
    }

    const id_path = identity_file_path orelse {
        std.debug.print("[qs-aot] ERROR: --identity-file is required\n", .{});
        return error.UsageFailure;
    };
    const pr_path = probe_file_path orelse {
        std.debug.print("[qs-aot] ERROR: --probe-file is required\n", .{});
        return error.UsageFailure;
    };

    try std.Io.Dir.cwd().createDirPath(io, out_dir_path);
    var out_dir = try std.Io.Dir.cwd().openDir(io, out_dir_path, .{});
    defer out_dir.close(io);

    // Build job list from single authoritative comptime table (or --test-unit fixtures).
    var jobs: std.ArrayListUnmanaged(Job) = .empty;
    defer {
        for (jobs.items) |j| {
            gpa.free(j.stable_stem);
            gpa.free(j.lib_filename);
            if (j.err_msg) |m| {
                if (!std.mem.eql(u8, m, "oom") and
                    !std.mem.eql(u8, m, "metal compile failed") and
                    !std.mem.eql(u8, m, "metallib link failed") and
                    !std.mem.startsWith(u8, m, "failed to "))
                {
                    gpa.free(m);
                }
            }
        }
        jobs.deinit(gpa);
    }

    var need_metal4 = false;
    if (test_specs.items.len > 0) {
        for (test_specs.items) |s| {
            if (s.metal_std == .metal4_0) need_metal4 = true;
            const sha = metal_units.sourceSha256(s.source);
            const stem = try stableUnitStem(gpa, null, s.name);
            errdefer gpa.free(stem);
            const lib_fn = try stableLibFilename(gpa, stem, s.mode);
            errdefer gpa.free(lib_fn);
            try jobs.append(gpa, .{
                .name = s.name,
                .stable_stem = stem,
                .source = s.source,
                .mode = s.mode,
                .metal_std = s.metal_std,
                .sha256 = sha,
                .lib_filename = lib_fn,
            });
        }
    } else {
        for (metal_units.units) |u| {
            if (u.aot != .precompiled) continue;
            if (u.metal_std == .metal4_0) need_metal4 = true;
            const sha = metal_units.sourceSha256(u.source);
            for (u.modes) |mode| {
                const stem = try stableUnitStem(gpa, u.id, u.name);
                errdefer gpa.free(stem);
                const lib_fn = try stableLibFilename(gpa, stem, mode);
                errdefer gpa.free(lib_fn);
                try jobs.append(gpa, .{
                    .name = u.name,
                    .stable_stem = stem,
                    .source = u.source,
                    .mode = mode,
                    .metal_std = u.metal_std,
                    .prewarm = metal_units.unitPrewarmsMode(u, mode),
                    .sha256 = sha,
                    .lib_filename = lib_fn,
                });
            }
        }
    }

    try checkUniqueJobLibFilenames(gpa, jobs.items);

    cleanupPartialOut(io, out_dir, jobs.items);

    const id_bytes = std.Io.Dir.cwd().readFileAlloc(io, id_path, gpa, .limited(256 * 1024)) catch {
        std.debug.print("[qs-aot] ERROR: failed to read identity record '{s}'\n", .{id_path});
        cleanupPartialOut(io, out_dir, jobs.items);
        return error.ReportedFailure;
    };
    defer gpa.free(id_bytes);
    const id = parseIdentityRecord(gpa, id_bytes) catch {
        std.debug.print("[qs-aot] ERROR: malformed identity record '{s}'\n", .{id_path});
        cleanupPartialOut(io, out_dir, jobs.items);
        return error.ReportedFailure;
    };
    defer id.deinit(gpa);

    const pr_bytes = std.Io.Dir.cwd().readFileAlloc(io, pr_path, gpa, .limited(256 * 1024)) catch {
        std.debug.print("[qs-aot] ERROR: failed to read probe record '{s}'\n", .{pr_path});
        cleanupPartialOut(io, out_dir, jobs.items);
        return error.ReportedFailure;
    };
    defer gpa.free(pr_bytes);
    const probe = parseProbeRecord(gpa, pr_bytes) catch {
        std.debug.print("[qs-aot] ERROR: malformed probe record '{s}'\n", .{pr_path});
        cleanupPartialOut(io, out_dir, jobs.items);
        return error.ReportedFailure;
    };
    defer probe.deinit(gpa);

    if (need_metal4 and !probe.has_metal4) {
        std.debug.print("[qs-aot] ERROR: probe record '{s}' reports no Metal 4 SDK (refusing silent Metal 3.2 fallback)\n", .{pr_path});
        cleanupPartialOut(io, out_dir, jobs.items);
        return error.ReportedFailure;
    }

    // Per-record private TMPDIR inside out_dir (isolated from any other toolchain's xcrun cache; deleted on exit).
    const tmp_rel = ".qs_aot_tmp";
    out_dir.deleteTree(io, tmp_rel) catch {};
    try out_dir.createDir(io, tmp_rel, .default_dir);
    defer out_dir.deleteTree(io, tmp_rel) catch {};
    var tmp_dir = try out_dir.openDir(io, tmp_rel, .{});
    defer tmp_dir.close(io);
    const tmp_dir_abs = try out_dir.realPathFileAlloc(io, tmp_rel, gpa);
    defer gpa.free(tmp_dir_abs);

    // Pre-create per-mode subdirs before spawning workers so concurrent compiles of the same unit
    // in different math modes never race on `<stable_stem>.metal` / `<stable_stem>.air`.
    for (jobs.items) |job| {
        try tmp_dir.createDirPath(io, job.mode.name());
    }

    var clean_env = try buildAllowListedEnv(gpa, id.developer_dir, tmp_dir_abs, tmp_dir_abs);
    defer clean_env.deinit();

    var wctx: WorkerCtx = .{
        .allocator = gpa,
        .io = io,
        .clean_env = &clean_env,
        .id = &id,
        .probe = &probe,
        .tmp_dir = tmp_dir,
        .tmp_dir_abs = tmp_dir_abs,
        .jobs = jobs.items,
        .next_idx = .init(0),
    };

    const max_threads: usize = @min(jobs.items.len, 8);
    if (max_threads <= 1) {
        workerMain(&wctx);
    } else {
        const threads = try gpa.alloc(std.Thread, max_threads - 1);
        defer gpa.free(threads);
        var spawned: usize = 0;
        errdefer for (threads[0..spawned]) |t| t.join();
        for (threads) |*t| {
            t.* = try std.Thread.spawn(.{}, workerMain, .{&wctx});
            spawned += 1;
        }
        workerMain(&wctx);
        for (threads[0..spawned]) |t| t.join();
    }

    var failed_count: usize = 0;
    for (jobs.items) |job| {
        if (!job.ok) {
            failed_count += 1;
            std.debug.print("[qs-aot] ERROR: failed to compile '{s}' ({s}):\n{s}\n", .{
                job.name,
                job.mode.name(),
                job.err_msg orelse "unknown error",
            });
        }
    }
    if (failed_count > 0) {
        cleanupPartialOut(io, out_dir, jobs.items);
        return error.ReportedFailure;
    }

    // Generate precompiled_metallibs.zig atomically.
    const identity_probe_hex = computeIdentityProbeSha256Hex(id_bytes, pr_bytes);
    var zig_out: std.ArrayListUnmanaged(u8) = .empty;
    defer zig_out.deinit(gpa);
    try zig_out.appendSlice(gpa,
        \\//! Auto-generated by qs-aot from src/metal_units.zig (do not edit or commit).
        \\pub const Entry = struct {
        \\    name: []const u8,
        \\    source_sha256: [32]u8,
        \\    lang_ver: u32,
        \\    math_mode: c_int,
        \\    prewarm: bool = false,
        \\    metallib: []const u8,
        \\};
        \\pub const precompile_enabled: bool = true;
        \\
    );
    const id_line = try std.fmt.allocPrint(
        gpa,
        "pub const toolchain_identity_sha256: [64]u8 = \"{s}\".*;\n",
        .{identity_probe_hex},
    );
    defer gpa.free(id_line);
    try zig_out.appendSlice(gpa, id_line);
    try zig_out.appendSlice(gpa, "pub const entries = [_]Entry{\n");
    for (jobs.items) |job| {
        const header = try std.fmt.allocPrint(gpa, "    .{{\n        .name = \"{s}\",\n        .source_sha256 = .{{ ", .{job.name});
        defer gpa.free(header);
        try zig_out.appendSlice(gpa, header);
        for (job.sha256, 0..) |b, bi| {
            const hex = try std.fmt.allocPrint(gpa, "0x{x:0>2}{s}", .{ b, if (bi + 1 < 32) ", " else "" });
            defer gpa.free(hex);
            try zig_out.appendSlice(gpa, hex);
        }
        const tail = try std.fmt.allocPrint(
            gpa,
            " }},\n        .lang_ver = 0x{x:0>8},\n        .math_mode = {d},\n        .prewarm = {s},\n        .metallib = @embedFile(\"{s}\"),\n    }},\n",
            .{ job.lang_ver, @backingInt(job.mode), if (job.prewarm) "true" else "false", job.lib_filename },
        );
        defer gpa.free(tail);
        try zig_out.appendSlice(gpa, tail);
    }
    try zig_out.appendSlice(gpa, "};\n");

    const tmp_zig_name = ".precompiled_metallibs.zig.tmp";
    {
        var f = try out_dir.createFile(io, tmp_zig_name, .{});
        defer f.close(io);
        try f.writeStreamingAll(io, zig_out.items);
    }
    try out_dir.rename(tmp_zig_name, out_dir, "precompiled_metallibs.zig", io);
}

fn computeIdentityProbeSha256Hex(id_bytes: []const u8, pr_bytes: []const u8) [64]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("qs-aot-identity-probe-v1\n");
    h.update(id_bytes);
    h.update("\n---\n");
    h.update(pr_bytes);
    return std.fmt.bytesToHex(h.finalResult(), .lower);
}

test "qs_aot: parseVerifyStdout conforms to metal_verify_record single-owner rules" {
    const allocator = std.testing.allocator;
    for (metal_verify_record.conformance_cases) |tc| {
        if (tc.expected_error != null) {
            try std.testing.expectError(error.ToolchainVerificationFailed, parseVerifyStdout(allocator, tc.input));
        } else {
            const parsed = try parseVerifyStdout(allocator, tc.input);
            defer parsed.deinit(allocator);
            try std.testing.expectEqualStrings("/tc/bin/metal", parsed.metal_bin);
            try std.testing.expectEqualStrings("/tc/bin/metallib", parsed.metallib_bin);
            try std.testing.expectEqualStrings("32023.922", parsed.admitted);
            try std.testing.expectEqualStrings("32023.922.4", parsed.compiler);
            try std.testing.expectEqualStrings("/tc/bin", parsed.installed_dir);
            try std.testing.expectEqualStrings("/dev/dir", parsed.developer_dir);
        }
    }
}

test "qs_aot: writeUnitDump emits assembled LLM sources, compile flags, and entry points" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try writeUnitDump(allocator, io, tmp.dir, &metal_units.units);

    const raw_manifest = try tmp.dir.readFileAlloc(io, "manifest.json", allocator, .limited(8 * 1024 * 1024));
    defer allocator.free(raw_manifest);

    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw_manifest, .{});
    defer parsed.deinit();

    const root = parsed.value.object;
    try std.testing.expectEqualStrings(UNIT_DUMP_FORMAT, root.get("format").?.string);

    const units_arr = root.get("units").?.array.items;
    try std.testing.expectEqual(metal_units.units.len, units_arr.len);

    var saw_core = false;
    var saw_argmax = false;
    var saw_trans = false;
    for (units_arr) |uval| {
        const uobj = uval.object;
        const id_val = uobj.get("id").?;
        if (id_val != .string) continue;
        const id_str = id_val.string;
        if (std.mem.eql(u8, id_str, "kg_llm_core")) {
            saw_core = true;
            const hdrs_arr = uobj.get("headers").?.array.items;
            try std.testing.expectEqual(@as(usize, 1), hdrs_arr.len);
            try std.testing.expectEqualStrings("packages/groups/common/include/qs_kernel.h", hdrs_arr[0].object.get("path").?.string);
        }
        if (std.mem.eql(u8, id_str, "kg_llm_argmax_partials")) {
            saw_argmax = true;
            const hdrs_arr = uobj.get("headers").?.array.items;
            try std.testing.expectEqual(@as(usize, 1), hdrs_arr.len);
            try std.testing.expectEqualStrings("packages/groups/common/include/qs_kernel.h", hdrs_arr[0].object.get("path").?.string);
        }
        if (std.mem.eql(u8, id_str, "kg_llm_transcendental")) {
            saw_trans = true;
            const hdrs_arr = uobj.get("headers").?.array.items;
            try std.testing.expectEqual(@as(usize, 2), hdrs_arr.len);
            try std.testing.expectEqualStrings("packages/groups/common/include/qs_kernel.h", hdrs_arr[0].object.get("path").?.string);
            try std.testing.expectEqualStrings("packages/groups/common/include/qs_rope_math.h", hdrs_arr[1].object.get("path").?.string);
            const src_file = uobj.get("source_file").?.string;
            const dumped_msl = try tmp.dir.readFileAlloc(io, src_file, allocator, .limited(8 * 1024 * 1024));
            defer allocator.free(dumped_msl);
            const expected_unit = metal_units.get(.kg_llm_transcendental);
            try std.testing.expectEqualStrings(expected_unit.source, dumped_msl);
            try std.testing.expect(std.mem.indexOf(u8, dumped_msl, "#include \"qs_kernel.h\"") == null);
            try std.testing.expect(std.mem.indexOf(u8, dumped_msl, "#include \"qs_rope_math.h\"") == null);

            const entries_arr = uobj.get("entries").?.array.items;
            try std.testing.expectEqual(expected_unit.entries.len, entries_arr.len);
            for (expected_unit.entries, entries_arr) |exp_e, got_e| {
                try std.testing.expectEqualStrings(exp_e, got_e.string);
            }

            const modes_arr = uobj.get("modes").?.array.items;
            try std.testing.expectEqual(expected_unit.modes.len, modes_arr.len);
            const expected_opts = metal_units.compileOptions(expected_unit.modes[0], expected_unit.metal_std);
            const cli_arr = modes_arr[0].object.get("cli_flags").?.array.items;
            try std.testing.expectEqual(expected_opts.cli_flags.len, cli_arr.len);
            for (expected_opts.cli_flags, cli_arr) |exp_f, got_f| {
                try std.testing.expectEqualStrings(exp_f, got_f.string);
            }
        }
    }
    try std.testing.expect(saw_core);
    try std.testing.expect(saw_argmax);
    try std.testing.expect(saw_trans);
}

test "qs_aot: stableUnitStem and stableLibFilename are index-independent and unique across all metal_units" {
    const allocator = std.testing.allocator;

    const s_static = try stableUnitStem(allocator, .kg_ops_mlx_steel_attention_nax, "qs_mlx_steel_attention_nax.metal");
    defer allocator.free(s_static);
    try std.testing.expectEqualStrings("kg_ops_mlx_steel_attention_nax", s_static);

    const s_dyn = try stableUnitStem(allocator, null, "fusion/foo.bar.metal");
    defer allocator.free(s_dyn);
    try std.testing.expectEqualStrings("fusion_foo_bar_metal", s_dyn);

    const s_dash = try stableUnitStem(allocator, null, "-leading.metal");
    defer allocator.free(s_dash);
    try std.testing.expectEqualStrings("_leading_metal", s_dash);

    try std.testing.expectError(error.InvalidUnitName, stableUnitStem(allocator, null, ""));

    var jobs: std.ArrayListUnmanaged(Job) = .empty;
    defer {
        for (jobs.items) |j| {
            allocator.free(j.stable_stem);
            allocator.free(j.lib_filename);
        }
        jobs.deinit(allocator);
    }

    for (metal_units.units) |u| {
        if (u.aot != .precompiled) continue;
        for (u.modes) |mode| {
            const stem = try stableUnitStem(allocator, u.id, u.name);
            errdefer allocator.free(stem);
            const lib_fn = try stableLibFilename(allocator, stem, mode);
            errdefer allocator.free(lib_fn);
            try std.testing.expect(stem.len > 0);
            try std.testing.expect(!std.mem.startsWith(u8, lib_fn, "unit_"));
            try jobs.append(allocator, .{
                .name = u.name,
                .stable_stem = stem,
                .source = u.source,
                .mode = mode,
                .metal_std = u.metal_std,
                .sha256 = @splat(0),
                .lib_filename = lib_fn,
            });
        }
    }
    try checkUniqueJobLibFilenames(allocator, jobs.items);
}

test "qs_aot: checkUniqueJobLibFilenames refuses duplicate (stable_stem, mode) collisions" {
    const allocator = std.testing.allocator;
    const dup_jobs = [_]Job{
        .{
            .name = "a.metal",
            .stable_stem = "a_metal",
            .source = "",
            .mode = .mlx_safe,
            .metal_std = .metal3_2,
            .sha256 = @splat(0),
            .lib_filename = "a_metal__mlx_safe.metallib",
        },
        .{
            .name = "a_metal",
            .stable_stem = "a_metal",
            .source = "",
            .mode = .mlx_safe,
            .metal_std = .metal3_2,
            .sha256 = @splat(0),
            .lib_filename = "a_metal__mlx_safe.metallib",
        },
    };
    try std.testing.expectError(error.DuplicateUnitStem, checkUniqueJobLibFilenames(allocator, &dup_jobs));
}
