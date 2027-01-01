// SPDX-License-Identifier: Apache-2.0
//! Single owner of Apple Metal SDK resolution (`-isysroot <sdk_path>`) and `metal` compiler
//! command-line construction across Quicksilver (`packages/quickgroup-catalog/src/qs_aot.zig`,
//! `tools/fusion_zero_overhead_check.zig`, `packages/quickgroup-common/src/validators.zig`,
//! and `qs-kg-validate` for `scripts/check-kernel-groups-aot.sh`).
//!
//! Every `metal` invocation must name the verified macOS SDK via `-isysroot <sdk_path>` so AIR
//! checks and unit tests compile against the exact same headers as shipping AOT builds rather
//! than silently picking up the host OS's installed Metal headers.
//!
//! `checkAirHygiene` checks the AIR that such a command writes. The module is exported, so a kernel
//! package outside this repository can use it too.

const std = @import("std");
const builtin = @import("builtin");

pub const MetalCliError = error{
    InvalidMetalBin,
    InvalidDeveloperDir,
    InvalidSdkPath,
    InvalidStdFlag,
    InvalidMinOsFlag,
    InvalidPath,
    XcrunQueryFailed,
    MetalSpawnFailed,
    MetalProbeFailed,
    MetalProbeUnadmittedReject,
    MetalProbeLinkFailed,
    InvalidSdkVersion,
    InvalidMetallib,
    UnsupportedMetallibPlatform,
    MetallibVersionBelowSdk,
    MetallibVersionAboveMaxOs,
    MetallibMixedAirVersion,
    OutOfMemory,
};

pub const MetalCompileOutput = enum {
    air_object,
    llvm_ir,
};

pub const MetalCompileFlagsSpec = struct {
    sdk_path: []const u8,
    lang_flag: ?[]const u8 = null,
    std_flag: ?[]const u8 = null,
    min_os_flag: ?[]const u8 = null,
    opt_flag: ?[]const u8 = "-O2",
    math_flags: []const []const u8 = &.{},
    extra_flags: []const []const u8 = &.{},
};

pub const MetalCompileSpec = struct {
    metal_bin: []const u8,
    flags: MetalCompileFlagsSpec,
    output_kind: MetalCompileOutput = .air_object,
    src_path: []const u8,
    out_path: []const u8,
};

pub const ProcessOutput = struct {
    exit_code: ?u8,
    stdout: []u8,
    stderr: []u8,

    pub fn deinit(self: ProcessOutput, allocator: std.mem.Allocator) void {
        allocator.free(self.stdout);
        allocator.free(self.stderr);
    }
};

/// Build the strict allow-listed environment used for `xcrun` SDK queries and `metal` compiles:
/// pins `DEVELOPER_DIR` and strips caller `SDKROOT`, `CPATH`, `CCC_OVERRIDE_OPTIONS`, and `PATH`.
pub fn buildAllowListedEnv(
    allocator: std.mem.Allocator,
    developer_dir: []const u8,
    tmp_dir: []const u8,
    home_dir: []const u8,
) (error{InvalidDeveloperDir} || std.mem.Allocator.Error)!std.process.Environ.Map {
    if (developer_dir.len == 0 or !std.fs.path.isAbsolute(developer_dir)) {
        return error.InvalidDeveloperDir;
    }
    var env = std.process.Environ.Map.init(allocator);
    errdefer env.deinit();
    try env.put("DEVELOPER_DIR", developer_dir);
    try env.put("PATH", "/usr/bin:/bin");
    try env.put("TMPDIR", tmp_dir);
    try env.put("HOME", home_dir);
    return env;
}

/// Query `<developer_dir>/usr/bin/xcrun -sdk macosx <arg>` (falling back to `/usr/bin/xcrun`
/// only when the developer-dir `xcrun` does not exist or is not executable; never searches `PATH`).
pub fn queryXcrun(
    allocator: std.mem.Allocator,
    io: std.Io,
    developer_dir: []const u8,
    clean_env: *const std.process.Environ.Map,
    arg: []const u8,
) MetalCliError![]u8 {
    if (developer_dir.len == 0 or !std.fs.path.isAbsolute(developer_dir)) {
        return MetalCliError.InvalidDeveloperDir;
    }
    const dev_xcrun = std.fs.path.join(allocator, &.{ developer_dir, "usr", "bin", "xcrun" }) catch
        return MetalCliError.OutOfMemory;
    defer allocator.free(dev_xcrun);

    const res = runXcrunCandidate(allocator, io, dev_xcrun, clean_env, arg) catch |err| switch (err) {
        error.FileNotFound, error.NotDir, error.AccessDenied => runXcrunCandidate(allocator, io, "/usr/bin/xcrun", clean_env, arg) catch |fb_err| switch (fb_err) {
            error.OutOfMemory => return MetalCliError.OutOfMemory,
            else => return MetalCliError.XcrunQueryFailed,
        },
        error.OutOfMemory => return MetalCliError.OutOfMemory,
        else => return MetalCliError.XcrunQueryFailed,
    };
    defer res.deinit(allocator);

    if (res.exit_code == null or res.exit_code.? != 0) return MetalCliError.XcrunQueryFailed;

    const trimmed = std.mem.trim(u8, res.stdout, " \t\r\n");
    if (trimmed.len == 0 or std.mem.indexOfAny(u8, trimmed, "\r\n") != null) {
        return MetalCliError.XcrunQueryFailed;
    }
    return allocator.dupe(u8, trimmed) catch return MetalCliError.OutOfMemory;
}

fn runXcrunCandidate(
    allocator: std.mem.Allocator,
    io: std.Io,
    xcrun_bin: []const u8,
    clean_env: *const std.process.Environ.Map,
    arg: []const u8,
) !ProcessOutput {
    const query_cmd = [_][]const u8{ xcrun_bin, "-sdk", "macosx", arg };
    const raw = try std.process.run(allocator, io, .{
        .argv = &query_cmd,
        .environ_map = clean_env,
        .stdout_limit = .limited(256 * 1024),
        .stderr_limit = .limited(4 * 1024 * 1024),
    });
    return .{
        .exit_code = switch (raw.term) {
            .exited => |c| c,
            else => null,
        },
        .stdout = raw.stdout,
        .stderr = raw.stderr,
    };
}

/// Resolve the absolute macOS SDK path for `developer_dir` under an allow-listed environment.
pub fn resolveSdkPath(
    allocator: std.mem.Allocator,
    io: std.Io,
    developer_dir: []const u8,
) MetalCliError![]u8 {
    var clean_env = try buildAllowListedEnv(allocator, developer_dir, "/tmp", "/tmp");
    defer clean_env.deinit();

    const sdk_path = try queryXcrun(allocator, io, developer_dir, &clean_env, "--show-sdk-path");
    errdefer allocator.free(sdk_path);
    if (!std.fs.path.isAbsolute(sdk_path)) {
        return MetalCliError.InvalidSdkPath;
    }
    return sdk_path;
}

/// Append canonical `metal` compiler flags starting with `-isysroot <sdk_path>`.
/// Fails closed if `sdk_path` is empty or relative, or if `std_flag` is malformed.
pub fn appendMetalCompileFlags(
    allocator: std.mem.Allocator,
    out_flags: *std.ArrayListUnmanaged([]const u8),
    spec: MetalCompileFlagsSpec,
) MetalCliError!void {
    if (spec.sdk_path.len == 0 or !std.fs.path.isAbsolute(spec.sdk_path)) {
        return MetalCliError.InvalidSdkPath;
    }
    if (spec.std_flag) |sf| {
        if (!std.mem.startsWith(u8, sf, "-std=") or sf.len <= "-std=".len) {
            return MetalCliError.InvalidStdFlag;
        }
    }
    if (spec.min_os_flag) |mf| {
        if (!std.mem.startsWith(u8, mf, "-mmacosx-version-min=") or mf.len <= "-mmacosx-version-min=".len) {
            return MetalCliError.InvalidMinOsFlag;
        }
    }

    out_flags.appendSlice(allocator, &.{ "-isysroot", spec.sdk_path }) catch return MetalCliError.OutOfMemory;
    if (spec.lang_flag) |lf| {
        out_flags.appendSlice(allocator, &.{ "-x", lf }) catch return MetalCliError.OutOfMemory;
    }
    if (spec.std_flag) |sf| {
        out_flags.append(allocator, sf) catch return MetalCliError.OutOfMemory;
    }
    if (spec.min_os_flag) |mf| {
        out_flags.append(allocator, mf) catch return MetalCliError.OutOfMemory;
    }
    if (spec.opt_flag) |of| {
        out_flags.append(allocator, of) catch return MetalCliError.OutOfMemory;
    }
    out_flags.appendSlice(allocator, spec.math_flags) catch return MetalCliError.OutOfMemory;
    out_flags.appendSlice(allocator, spec.extra_flags) catch return MetalCliError.OutOfMemory;
}

/// Append the output-mode flag (`-c` or `-S -emit-llvm`) and `<src_path> -o <out_path>`.
pub fn appendMetalCompileFinalArgs(
    allocator: std.mem.Allocator,
    out_args: *std.ArrayListUnmanaged([]const u8),
    output_kind: MetalCompileOutput,
    src_path: []const u8,
    out_path: []const u8,
) MetalCliError!void {
    if (src_path.len == 0 or out_path.len == 0) {
        return MetalCliError.InvalidPath;
    }
    switch (output_kind) {
        .air_object => out_args.append(allocator, "-c") catch return MetalCliError.OutOfMemory,
        .llvm_ir => out_args.appendSlice(allocator, &.{ "-S", "-emit-llvm" }) catch return MetalCliError.OutOfMemory,
    }
    out_args.appendSlice(allocator, &.{ src_path, "-o", out_path }) catch return MetalCliError.OutOfMemory;
}

/// Append the complete `metal` compiler invocation (`<metal_bin> -isysroot <sdk> ... <src> -o <out>`).
pub fn appendMetalCompileArgs(
    allocator: std.mem.Allocator,
    out_args: *std.ArrayListUnmanaged([]const u8),
    spec: MetalCompileSpec,
) MetalCliError!void {
    if (spec.metal_bin.len == 0 or !std.fs.path.isAbsolute(spec.metal_bin)) {
        return MetalCliError.InvalidMetalBin;
    }
    out_args.append(allocator, spec.metal_bin) catch return MetalCliError.OutOfMemory;
    try appendMetalCompileFlags(allocator, out_args, spec.flags);
    try appendMetalCompileFinalArgs(allocator, out_args, spec.output_kind, spec.src_path, spec.out_path);
}

/// Spawn `metal` using the canonical command line built by `appendMetalCompileArgs`.
pub fn runMetalCompile(
    allocator: std.mem.Allocator,
    io: std.Io,
    spec: MetalCompileSpec,
    env_map: ?*const std.process.Environ.Map,
) MetalCliError!ProcessOutput {
    var cmd: std.ArrayListUnmanaged([]const u8) = .empty;
    defer cmd.deinit(allocator);
    try appendMetalCompileArgs(allocator, &cmd, spec);

    const raw = std.process.run(allocator, io, .{
        .argv = cmd.items,
        .environ_map = env_map,
        .stdout_limit = .limited(256 * 1024),
        .stderr_limit = .limited(4 * 1024 * 1024),
    }) catch |err| switch (err) {
        error.OutOfMemory => return MetalCliError.OutOfMemory,
        else => return MetalCliError.MetalSpawnFailed,
    };
    return .{
        .exit_code = switch (raw.term) {
            .exited => |c| c,
            else => null,
        },
        .stdout = raw.stdout,
        .stderr = raw.stderr,
    };
}

/// Canonical minimal MSL probe source for testing whether a `metal` compiler accepts `std_flag`
/// without `-mmacosx-version-min`. Metal 4 standards include `<metal_tensor>`.
pub fn defaultProbeSource(std_flag: []const u8) []const u8 {
    if (std.mem.startsWith(u8, std_flag, "-std=metal4")) {
        return "#include <metal_stdlib>\n" ++
            "#include <metal_tensor>\n" ++
            "using namespace metal;\n" ++
            "kernel void _qs_probe40(device int* p [[buffer(0)]]) { p[0] = 1; }\n";
    }
    return "kernel void _qs_probe32(device int* p [[buffer(0)]]) { p[0] = 1; }\n";
}

/// Single-owner min-OS flag rule: omit `-mmacosx-version-min` whenever the compiler accepts
/// `-std=<std>` + `-isysroot <sdk>` without it so AIR and `.metallib` versions match the SDK
/// instead of silently downgrading (e.g. AIR 2.9 -> 2.8 / `matmul2d` v2 -> v1).
pub fn resolveMinOsFlag(needs_min_os: bool, fallback_min_os_flag: []const u8) ?[]const u8 {
    return if (needs_min_os) fallback_min_os_flag else null;
}

pub const KnownReject = struct {
    exit_code: u8,
    diag_class: []const u8,
};

/// Default admitted reject class for bare `-std=<std>` min-OS probes when a caller does not
/// supply a custom `metal_toolchain.tsv` reject list: only explicit min-OS / deployment-target rejections
/// may fall back to `-mmacosx-version-min=...`; crashes, syntax errors, and unknown diagnostics
/// fail closed.
pub const DEFAULT_MIN_OS_REJECTS = [_]KnownReject{
    .{ .exit_code = 1, .diag_class = "min_os_required" },
};

/// Single-owner classifier for `metal` compiler probe diagnostics (used by both `qs-aot` and
/// downstream AOT tools via `probeMinOsFlag`).
pub fn classifyProbeDiagnostic(stderr: []const u8) []const u8 {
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

pub fn isKnownReject(rejects: []const KnownReject, exit_code: u8, diag_class: []const u8) bool {
    for (rejects) |r| {
        if (r.exit_code == exit_code and std.mem.eql(u8, r.diag_class, diag_class)) return true;
    }
    return false;
}

pub const MinOsProbeSpec = struct {
    metal_bin: []const u8,
    sdk_path: []const u8,
    std_flag: []const u8,
    fallback_min_os_flag: []const u8,
    /// Optional verified `DEVELOPER_DIR` (absolute path). When set, probe compiles run under
    /// `buildAllowListedEnv(allocator, developer_dir, tmp_dir, tmp_dir)`.
    developer_dir: ?[]const u8 = null,
    /// Directory passed as `TMPDIR`/`HOME` when `developer_dir` is set.
    tmp_dir: []const u8 = "/tmp",
    /// Pre-written minimal `.metal` probe source file (e.g. `defaultProbeSource(std_flag)`).
    src_path: []const u8,
    /// Output `.air` path written by the probe compile.
    out_path: []const u8,
    /// Admitted `(exit_code, diag_class)` reject table permitting fallback to `fallback_min_os_flag`.
    /// Defaults to `DEFAULT_MIN_OS_REJECTS` (`1:min_os_required`); unadmitted rejects fail closed.
    admitted_rejects: []const KnownReject = &DEFAULT_MIN_OS_REJECTS,
};

pub const MinOsProbeResult = struct {
    /// `null` when bare `-std=<std>` + `-isysroot <sdk>` succeeded; `fallback_min_os_flag` only
    /// when bare compilation failed with an admitted reject and retrying with `fallback_min_os_flag` succeeded.
    min_os_flag: ?[]const u8,
    bare_accepted: bool,
    bare_tag: []u8,
    minos_tag: []u8,

    pub fn deinit(self: MinOsProbeResult, allocator: std.mem.Allocator) void {
        allocator.free(self.bare_tag);
        allocator.free(self.minos_tag);
    }
};

fn formatRejectTag(allocator: std.mem.Allocator, code: u8, diag_class: []const u8) MetalCliError![]u8 {
    return std.fmt.allocPrint(allocator, "reject:{d}:{s}", .{ code, diag_class }) catch
        return MetalCliError.OutOfMemory;
}

/// Single-owner min-OS probe with an optional post-compile hook (e.g. `qs-aot` verifying
/// `metallib` linking on the probe `.air`). Both `packages/quickgroup-catalog/src/qs_aot.zig` and downstream tools
/// (`probeMinOsFlag`) execute this exact body so the min-OS decision and fail-closed reject
/// classification cannot drift.
pub fn probeMinOsFlagWithHook(
    allocator: std.mem.Allocator,
    io: std.Io,
    spec: MinOsProbeSpec,
    hook_ctx: anytype,
    comptime after_compile_ok: fn (@TypeOf(hook_ctx)) bool,
) MetalCliError!MinOsProbeResult {
    if (!std.mem.startsWith(u8, spec.std_flag, "-std=") or spec.std_flag.len <= "-std=".len) {
        return MetalCliError.InvalidStdFlag;
    }
    if (!std.mem.startsWith(u8, spec.fallback_min_os_flag, "-mmacosx-version-min=") or
        spec.fallback_min_os_flag.len <= "-mmacosx-version-min=".len)
    {
        return MetalCliError.InvalidMinOsFlag;
    }

    var clean_env_opt = if (spec.developer_dir) |dev_dir|
        try buildAllowListedEnv(allocator, dev_dir, spec.tmp_dir, spec.tmp_dir)
    else
        null;
    defer if (clean_env_opt) |*e| e.deinit();
    const env_ptr = if (clean_env_opt) |*e| e else null;

    const bare = try runMetalCompile(allocator, io, .{
        .metal_bin = spec.metal_bin,
        .flags = .{
            .sdk_path = spec.sdk_path,
            .std_flag = spec.std_flag,
            .min_os_flag = null,
            .opt_flag = null,
        },
        .output_kind = .air_object,
        .src_path = spec.src_path,
        .out_path = spec.out_path,
    }, env_ptr);
    defer bare.deinit(allocator);

    const bare_code = bare.exit_code orelse return MetalCliError.MetalProbeUnadmittedReject;
    if (bare_code == 0) {
        if (!after_compile_ok(hook_ctx)) return MetalCliError.MetalProbeLinkFailed;
        const bare_tag = allocator.dupe(u8, "ok:0") catch return MetalCliError.OutOfMemory;
        errdefer allocator.free(bare_tag);
        const minos_tag = allocator.dupe(u8, "skipped") catch return MetalCliError.OutOfMemory;
        return .{
            .min_os_flag = null,
            .bare_accepted = true,
            .bare_tag = bare_tag,
            .minos_tag = minos_tag,
        };
    }

    const bare_class = classifyProbeDiagnostic(bare.stderr);
    if (!isKnownReject(spec.admitted_rejects, bare_code, bare_class)) {
        return MetalCliError.MetalProbeUnadmittedReject;
    }
    const bare_tag = try formatRejectTag(allocator, bare_code, bare_class);
    errdefer allocator.free(bare_tag);

    const with_min_os = try runMetalCompile(allocator, io, .{
        .metal_bin = spec.metal_bin,
        .flags = .{
            .sdk_path = spec.sdk_path,
            .std_flag = spec.std_flag,
            .min_os_flag = spec.fallback_min_os_flag,
            .opt_flag = null,
        },
        .output_kind = .air_object,
        .src_path = spec.src_path,
        .out_path = spec.out_path,
    }, env_ptr);
    defer with_min_os.deinit(allocator);

    const fb_code = with_min_os.exit_code orelse return MetalCliError.MetalProbeUnadmittedReject;
    if (fb_code == 0) {
        if (!after_compile_ok(hook_ctx)) return MetalCliError.MetalProbeLinkFailed;
        const minos_tag = allocator.dupe(u8, "ok:0") catch return MetalCliError.OutOfMemory;
        return .{
            .min_os_flag = spec.fallback_min_os_flag,
            .bare_accepted = false,
            .bare_tag = bare_tag,
            .minos_tag = minos_tag,
        };
    }

    const fb_class = classifyProbeDiagnostic(with_min_os.stderr);
    if (!isKnownReject(spec.admitted_rejects, fb_code, fb_class)) {
        return MetalCliError.MetalProbeUnadmittedReject;
    }
    return MetalCliError.MetalProbeFailed;
}

fn noopProbeHook(_: void) bool {
    return true;
}

/// Convenience wrapper over `probeMinOsFlagWithHook` for callers without a custom post-compile hook.
pub fn probeMinOsFlag(
    allocator: std.mem.Allocator,
    io: std.Io,
    spec: MinOsProbeSpec,
) MetalCliError!MinOsProbeResult {
    return probeMinOsFlagWithHook(allocator, io, spec, {}, noopProbeHook);
}

pub const METALLIB_MAGIC = "MTLB";
pub const METALLIB_HEADER_SIZE: usize = 88;
pub const METALLIB_PLATFORM_MACOS: u8 = 1;

pub const SemVer3 = struct {
    major: u16,
    minor: u8,
    patch: u8 = 0,

    pub fn order(self: SemVer3, other: SemVer3) std.math.Order {
        if (self.major != other.major) return std.math.order(self.major, other.major);
        if (self.minor != other.minor) return std.math.order(self.minor, other.minor);
        return std.math.order(self.patch, other.patch);
    }

    pub fn lessThan(self: SemVer3, other: SemVer3) bool {
        return self.order(other) == .lt;
    }

    pub fn formatBuf(self: SemVer3, buf: *[16]u8) []const u8 {
        if (self.patch == 0) {
            return std.fmt.bufPrint(buf, "{d}.{d}", .{ self.major, self.minor }) catch unreachable;
        }
        return std.fmt.bufPrint(buf, "{d}.{d}.{d}", .{ self.major, self.minor, self.patch }) catch unreachable;
    }
};

pub const AirVersion = struct {
    major: u16,
    minor: u16,

    pub fn order(self: AirVersion, other: AirVersion) std.math.Order {
        if (self.major != other.major) return std.math.order(self.major, other.major);
        return std.math.order(self.minor, other.minor);
    }

    pub fn lessThan(self: AirVersion, other: AirVersion) bool {
        return self.order(other) == .lt;
    }

    pub fn formatBuf(self: AirVersion, buf: *[16]u8) []const u8 {
        return std.fmt.bufPrint(buf, "{d}.{d}", .{ self.major, self.minor }) catch unreachable;
    }
};

pub const MetallibVersionInfo = struct {
    file_major: u16,
    file_minor: u16,
    file_bugfix: u16,
    macos_target: bool,
    arch_64bit: bool,
    platform: u8,
    platform_version: SemVer3,
    function_count: u32,
    min_air_version: ?AirVersion,
    max_air_version: ?AirVersion,
};

/// Parse a macOS SDK version string (`"MAJOR.MINOR"` or `"MAJOR.MINOR.PATCH"`, e.g. `"27.2"`).
pub fn parseSdkVersion(raw: []const u8) MetalCliError!SemVer3 {
    const s = std.mem.trim(u8, raw, " \t\r\n");
    if (s.len == 0) return MetalCliError.InvalidSdkVersion;
    var it = std.mem.splitScalar(u8, s, '.');
    const maj_s = it.next() orelse return MetalCliError.InvalidSdkVersion;
    const min_s = it.next() orelse return MetalCliError.InvalidSdkVersion;
    const pat_s = it.next();
    if (it.next() != null) return MetalCliError.InvalidSdkVersion;
    if (maj_s.len == 0 or min_s.len == 0) return MetalCliError.InvalidSdkVersion;
    const major = std.fmt.parseInt(u16, maj_s, 10) catch return MetalCliError.InvalidSdkVersion;
    const minor = std.fmt.parseInt(u8, min_s, 10) catch return MetalCliError.InvalidSdkVersion;
    const patch: u8 = if (pat_s) |ps| blk: {
        if (ps.len == 0) return MetalCliError.InvalidSdkVersion;
        break :blk std.fmt.parseInt(u8, ps, 10) catch return MetalCliError.InvalidSdkVersion;
    } else 0;
    return .{ .major = major, .minor = minor, .patch = patch };
}

/// Parse Apple `.metallib` (`MTLB`) header platform version and scan `FUNCTION_LIST` `VERS` tags
/// for per-function AIR version range (`min_air_version`..`max_air_version`).
pub fn parseMetallibVersionInfo(bytes: []const u8) MetalCliError!MetallibVersionInfo {
    if (bytes.len < METALLIB_HEADER_SIZE or !std.mem.eql(u8, bytes[0..4], METALLIB_MAGIC)) {
        return MetalCliError.InvalidMetallib;
    }
    const raw_maj = std.mem.readInt(u16, bytes[4..6], .little);
    const file_major: u16 = raw_maj & 0x7fff;
    const macos_target: bool = (raw_maj & 0x8000) != 0;
    const file_minor = std.mem.readInt(u16, bytes[6..8], .little);
    const file_bugfix = std.mem.readInt(u16, bytes[8..10], .little);
    const raw_plat = bytes[11];
    const arch_64bit: bool = (raw_plat & 0x80) != 0;
    const platform: u8 = raw_plat & 0x7f;
    const platform_version: SemVer3 = .{
        .major = std.mem.readInt(u16, bytes[12..14], .little),
        .minor = bytes[14],
        .patch = bytes[15],
    };

    const file_size_u64 = std.mem.readInt(u64, bytes[16..24], .little);
    const file_size = std.math.cast(usize, file_size_u64) orelse return MetalCliError.InvalidMetallib;
    if (file_size < METALLIB_HEADER_SIZE or file_size > bytes.len) return MetalCliError.InvalidMetallib;

    const fn_list_off_u64 = std.mem.readInt(u64, bytes[24..32], .little);
    const fn_list_size_u64 = std.mem.readInt(u64, bytes[32..40], .little);
    const fn_list_off = std.math.cast(usize, fn_list_off_u64) orelse return MetalCliError.InvalidMetallib;
    const fn_list_size = std.math.cast(usize, fn_list_size_u64) orelse return MetalCliError.InvalidMetallib;
    if (fn_list_off < METALLIB_HEADER_SIZE) return MetalCliError.InvalidMetallib;

    const entries_start = std.math.add(usize, fn_list_off, 4) catch return MetalCliError.InvalidMetallib;
    const entries_end = std.math.add(usize, entries_start, fn_list_size) catch return MetalCliError.InvalidMetallib;
    if (entries_end > file_size) return MetalCliError.InvalidMetallib;

    const fn_count = std.mem.readInt(u32, bytes[fn_list_off..][0..4], .little);
    var min_air: ?AirVersion = null;
    var max_air: ?AirVersion = null;
    var cursor: usize = entries_start;
    var idx: u32 = 0;
    while (idx < fn_count) : (idx += 1) {
        if (cursor + 4 > entries_end) return MetalCliError.InvalidMetallib;
        const rec_size = std.mem.readInt(u32, bytes[cursor..][0..4], .little);
        if (rec_size < 4) return MetalCliError.InvalidMetallib;
        const rec_end = std.math.add(usize, cursor, rec_size) catch return MetalCliError.InvalidMetallib;
        if (rec_end > entries_end) return MetalCliError.InvalidMetallib;

        var seen_vers = false;
        var pos = cursor + 4;
        while (pos + 4 <= rec_end) {
            const tag = bytes[pos..][0..4];
            pos += 4;
            if (std.mem.eql(u8, tag, "ENDT")) break;
            if (pos + 2 > rec_end) return MetalCliError.InvalidMetallib;
            const val_len = std.mem.readInt(u16, bytes[pos..][0..2], .little);
            pos += 2;
            const val_end = std.math.add(usize, pos, val_len) catch return MetalCliError.InvalidMetallib;
            if (val_end > rec_end) return MetalCliError.InvalidMetallib;
            if (std.mem.eql(u8, tag, "VERS")) {
                if (val_len < 4) return MetalCliError.InvalidMetallib;
                const ver: AirVersion = .{
                    .major = std.mem.readInt(u16, bytes[pos..][0..2], .little),
                    .minor = std.mem.readInt(u16, bytes[pos + 2 ..][0..2], .little),
                };
                min_air = if (min_air) |lo| (if (ver.lessThan(lo)) ver else lo) else ver;
                max_air = if (max_air) |hi| (if (hi.lessThan(ver)) ver else hi) else ver;
                seen_vers = true;
            }
            pos = val_end;
        }
        if (!seen_vers) return MetalCliError.InvalidMetallib;
        cursor = rec_end;
    }

    return .{
        .file_major = file_major,
        .file_minor = file_minor,
        .file_bugfix = file_bugfix,
        .macos_target = macos_target,
        .arch_64bit = arch_64bit,
        .platform = platform,
        .platform_version = platform_version,
        .function_count = fn_count,
        .min_air_version = min_air,
        .max_air_version = max_air,
    };
}

/// Fail-closed check ensuring a macOS `.metallib` targets at least `min_os`, is not built for a
/// newer macOS than `max_os` (`(major, minor) <= (max_os.major, max_os.minor)`, accepting patch
/// updates such as `27.2.1` on `27.2`), and does not mix downgraded AIR units.
pub fn verifyMetallibInOsRange(
    bytes: []const u8,
    min_os: []const u8,
    max_os: []const u8,
) MetalCliError!MetallibVersionInfo {
    const min_ver = try parseSdkVersion(min_os);
    const max_ver = try parseSdkVersion(max_os);
    const info = try parseMetallibVersionInfo(bytes);
    if (info.platform != METALLIB_PLATFORM_MACOS) {
        return MetalCliError.UnsupportedMetallibPlatform;
    }
    if (info.function_count == 0 or info.min_air_version == null or info.max_air_version == null) {
        return MetalCliError.InvalidMetallib;
    }
    if (info.platform_version.lessThan(min_ver)) {
        return MetalCliError.MetallibVersionBelowSdk;
    }
    if (info.platform_version.major > max_ver.major or
        (info.platform_version.major == max_ver.major and info.platform_version.minor > max_ver.minor))
    {
        return MetalCliError.MetallibVersionAboveMaxOs;
    }
    if (info.min_air_version.?.lessThan(info.max_air_version.?)) {
        return MetalCliError.MetallibMixedAirVersion;
    }
    return info;
}

/// Fail-closed check ensuring a macOS `.metallib` matches `sdk_version` (neither below it nor
/// built for a newer macOS `(major, minor)`, accepting patch updates) and has uniform AIR versions.
pub fn verifyMetallibMatchesSdk(bytes: []const u8, sdk_version: []const u8) MetalCliError!MetallibVersionInfo {
    return verifyMetallibInOsRange(bytes, sdk_version, sdk_version);
}

/// The archive that `verifyEmbeddedMetallibs` refused.
pub const EmbeddedMetallibFailure = struct {
    offset: usize = 0,
    platform_version: ?SemVer3 = null,
};

/// Verify every metallib inside a built library with `verifyMetallibMatchesSdk` and return how many there are.
/// The text `MTLB` alone (a string constant) is not an archive: a 64-bit header has the 64-bit flag and a function
/// list directly after the header.
pub fn verifyEmbeddedMetallibs(
    bytes: []const u8,
    os_version: []const u8,
    failure: *EmbeddedMetallibFailure,
) MetalCliError!usize {
    var found: usize = 0;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, bytes, pos, METALLIB_MAGIC)) |at| {
        pos = at + METALLIB_MAGIC.len;
        const lib = bytes[at..];
        if (lib.len < METALLIB_HEADER_SIZE) break;
        if (lib[11] & 0x80 == 0) continue;
        if (std.mem.readInt(u64, lib[24..32], .little) != METALLIB_HEADER_SIZE) continue;
        _ = verifyMetallibMatchesSdk(lib, os_version) catch |err| {
            failure.* = .{
                .offset = at,
                .platform_version = if (parseMetallibVersionInfo(lib)) |info| info.platform_version else |_| null,
            };
            return err;
        };
        found += 1;
    }
    return found;
}

/// Checks the text AIR of one kernel (`MetalCompileOutput.llvm_ir`): it holds the function `expected_kernel_sym`,
/// no helper that was not inlined, and no array on the private stack.
pub fn checkAirHygiene(
    ir_text: []const u8,
    expected_kernel_sym: []const u8,
    is_metal4: bool,
) !void {
    // 1. Refuse any outlined user helper `define` (only the kernel entry + Metal 4.0 `metal::`/`mpp::` tensor intrinsics).
    var pos: usize = 0;
    var found_kernel = false;
    while (std.mem.indexOfPos(u8, ir_text, pos, "define ")) |dpos| {
        const line_end = std.mem.indexOfScalarPos(u8, ir_text, dpos, '\n') orelse ir_text.len;
        const line = ir_text[dpos..line_end];
        if (std.mem.indexOfScalar(u8, line, '@')) |at| {
            const after = line[at + 1 ..];
            const sym_end = std.mem.indexOfAny(u8, after, " (") orelse after.len;
            const sym = after[0..sym_end];
            if (std.mem.eql(u8, sym, expected_kernel_sym)) {
                found_kernel = true;
            } else if (is_metal4 and (std.mem.startsWith(u8, sym, "_ZN5metal") or std.mem.startsWith(u8, sym, "_ZN3mpp"))) {
                // Metal 4.0 tensor / cooperative_tensor intrinsic wrapper.
            } else {
                if (!builtin.is_test) {
                    std.debug.print("[zero-overhead] FAIL (air-hygiene): unexpected outlined define @{s} in {s}\n", .{ sym, expected_kernel_sym });
                }
                return error.OutlinedHelperCallDetected;
            }
        }
        pos = line_end;
    }
    if (!found_kernel) return error.MissingFunctionInIr;

    // 2. Refuse unexpected private stack allocas (spills). Only hardware simdgroup_matrix (Metal 3.2)
    //    and Metal 4.0 tensor/matmul2d descriptor/cooperative_tensor handles are permitted.
    var line_it = std.mem.splitScalar(u8, ir_text, '\n');
    while (line_it.next()) |line| {
        if (std.mem.indexOf(u8, line, " alloca ") == null) continue;
        if (std.mem.indexOf(u8, line, "struct.metal::simdgroup_matrix") != null) continue;
        if (is_metal4 and (std.mem.indexOf(u8, line, "struct.mpp::tensor_ops::matmul2d_descriptor") != null or
            std.mem.indexOf(u8, line, "struct.metal::array") != null or
            std.mem.indexOf(u8, line, "alloca [2 x i32]") != null or
            std.mem.indexOf(u8, line, "alloca i8, i64 %") != null))
        {
            continue;
        }
        if (!builtin.is_test) {
            std.debug.print("[zero-overhead] FAIL (air-hygiene): unexpected private stack alloca in {s}: {s}\n", .{ expected_kernel_sym, line });
        }
        return error.UnexpectedAllocaInMetalAir;
    }
}

test "metal_cli: checkAirHygiene rejects outlined helpers and private spills" {
    const clean_ir =
        \\define void @qs_fus__ops_rms_norm_bf16() {
        \\  ret void
        \\}
        \\
    ;
    try checkAirHygiene(clean_ir, "qs_fus__ops_rms_norm_bf16", false);
    try std.testing.expectError(error.MissingFunctionInIr, checkAirHygiene("declare void @qs_fus__ops_rms_norm_bf16()\n", "qs_fus__ops_rms_norm_bf16", false));

    const outlined_ir =
        \\define void @qs_fus__ops_rms_norm_bf16() {
        \\  ret void
        \\}
        \\define float @qs_helper_outlined() {
        \\  ret float 0.0
        \\}
        \\
    ;
    try std.testing.expectError(error.OutlinedHelperCallDetected, checkAirHygiene(outlined_ir, "qs_fus__ops_rms_norm_bf16", false));

    const spill_ir =
        \\define void @qs_fus__ops_rms_norm_bf16() {
        \\  %s = alloca [16 x float], align 4
        \\  ret void
        \\}
        \\
    ;
    for ([_]bool{ false, true }) |is_metal4| {
        try std.testing.expectError(error.UnexpectedAllocaInMetalAir, checkAirHygiene(spill_ir, "qs_fus__ops_rms_norm_bf16", is_metal4));
    }
}

test "metal_cli: appendMetalCompileArgs enforces -isysroot and canonical flag order" {
    const a = std.testing.allocator;

    // 1. AIR object build matches qs-aot B-T8 canonical order.
    {
        var args: std.ArrayListUnmanaged([]const u8) = .empty;
        defer args.deinit(a);
        try appendMetalCompileArgs(a, &args, .{
            .metal_bin = "/tc/bin/metal",
            .flags = .{
                .sdk_path = "/sdk/MacOSX.sdk",
                .std_flag = "-std=metal3.2",
                .math_flags = &.{ "-fmetal-math-mode=safe", "-fmetal-math-fp32-functions=precise" },
                .extra_flags = &.{"-DQS_REQUIRE_PRECISE=1"},
            },
            .output_kind = .air_object,
            .src_path = "unit.metal",
            .out_path = "unit.air",
        });
        const expected = [_][]const u8{
            "/tc/bin/metal",
            "-isysroot",
            "/sdk/MacOSX.sdk",
            "-std=metal3.2",
            "-O2",
            "-fmetal-math-mode=safe",
            "-fmetal-math-fp32-functions=precise",
            "-DQS_REQUIRE_PRECISE=1",
            "-c",
            "unit.metal",
            "-o",
            "unit.air",
        };
        try std.testing.expectEqual(expected.len, args.items.len);
        for (expected, args.items) |want, got| {
            try std.testing.expectEqualStrings(want, got);
        }
    }

    // 2. LLVM AIR IR build emits -S -emit-llvm and optional -x metal / min-os flag.
    {
        var args: std.ArrayListUnmanaged([]const u8) = .empty;
        defer args.deinit(a);
        try appendMetalCompileArgs(a, &args, .{
            .metal_bin = "/tc/bin/metal",
            .flags = .{
                .sdk_path = "/sdk/MacOSX.sdk",
                .lang_flag = "metal",
                .std_flag = "-std=metal4.0",
                .min_os_flag = "-mmacosx-version-min=26.0",
                .math_flags = &.{"-fmetal-math-mode=fast"},
                .extra_flags = &.{"-I/inc"},
            },
            .output_kind = .llvm_ir,
            .src_path = "k.qk.hpp",
            .out_path = "k.ll",
        });
        const expected = [_][]const u8{
            "/tc/bin/metal",
            "-isysroot",
            "/sdk/MacOSX.sdk",
            "-x",
            "metal",
            "-std=metal4.0",
            "-mmacosx-version-min=26.0",
            "-O2",
            "-fmetal-math-mode=fast",
            "-I/inc",
            "-S",
            "-emit-llvm",
            "k.qk.hpp",
            "-o",
            "k.ll",
        };
        try std.testing.expectEqual(expected.len, args.items.len);
        for (expected, args.items) |want, got| {
            try std.testing.expectEqualStrings(want, got);
        }
    }

    // 3. Fail-closed validation: empty/relative sdk_path, metal_bin, bad std_flag, empty paths.
    var bad: std.ArrayListUnmanaged([]const u8) = .empty;
    defer bad.deinit(a);
    try std.testing.expectError(MetalCliError.InvalidSdkPath, appendMetalCompileFlags(a, &bad, .{ .sdk_path = "" }));
    try std.testing.expectError(MetalCliError.InvalidSdkPath, appendMetalCompileFlags(a, &bad, .{ .sdk_path = "rel/sdk" }));
    try std.testing.expectError(MetalCliError.InvalidStdFlag, appendMetalCompileFlags(a, &bad, .{
        .sdk_path = "/sdk",
        .std_flag = "metal3.2",
    }));
    try std.testing.expectError(MetalCliError.InvalidMinOsFlag, appendMetalCompileFlags(a, &bad, .{
        .sdk_path = "/sdk",
        .min_os_flag = "26.0",
    }));
    try std.testing.expectError(MetalCliError.InvalidMinOsFlag, appendMetalCompileFlags(a, &bad, .{
        .sdk_path = "/sdk",
        .min_os_flag = "-mmacosx-version-min=",
    }));
    try std.testing.expectError(MetalCliError.InvalidMetalBin, appendMetalCompileArgs(a, &bad, .{
        .metal_bin = "metal",
        .flags = .{ .sdk_path = "/sdk" },
        .src_path = "a.metal",
        .out_path = "a.air",
    }));
    try std.testing.expectError(MetalCliError.InvalidPath, appendMetalCompileFinalArgs(a, &bad, .air_object, "", "a.air"));
    try std.testing.expectError(MetalCliError.InvalidPath, appendMetalCompileFinalArgs(a, &bad, .air_object, "a.metal", ""));
}

test "metal_cli: resolveSdkPath and runMetalCompile use verified developer_dir xcrun and pass -isysroot" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    try std.testing.expectError(MetalCliError.InvalidDeveloperDir, resolveSdkPath(a, io, ""));
    try std.testing.expectError(MetalCliError.InvalidDeveloperDir, resolveSdkPath(a, io, "rel/dev"));

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);

    // Valid mock developer_dir with usr/bin/xcrun returning an absolute SDK path.
    try tmp.dir.createDirPath(io, "dev_ok/usr/bin");
    try tmp.dir.writeFile(io, .{
        .sub_path = "dev_ok/usr/bin/xcrun",
        .data = "#!/bin/sh\nif [ \"$1\" = \"-sdk\" ] && [ \"$2\" = \"macosx\" ] && [ \"$3\" = \"--show-sdk-path\" ]; then\n  printf '/mock/MacOSX.sdk\\n'\n  exit 0\nfi\nexit 1\n",
        .flags = .{ .permissions = .executable_file },
    });
    const dev_ok = try std.fs.path.join(a, &.{ tmp_abs, "dev_ok" });
    defer a.free(dev_ok);
    const sdk = try resolveSdkPath(a, io, dev_ok);
    defer a.free(sdk);
    try std.testing.expectEqualStrings("/mock/MacOSX.sdk", sdk);

    // Relative SDK path from xcrun must fail closed with InvalidSdkPath.
    try tmp.dir.createDirPath(io, "dev_rel/usr/bin");
    try tmp.dir.writeFile(io, .{
        .sub_path = "dev_rel/usr/bin/xcrun",
        .data = "#!/bin/sh\nprintf 'relative/MacOSX.sdk\\n'\n",
        .flags = .{ .permissions = .executable_file },
    });
    const dev_rel = try std.fs.path.join(a, &.{ tmp_abs, "dev_rel" });
    defer a.free(dev_rel);
    try std.testing.expectError(MetalCliError.InvalidSdkPath, resolveSdkPath(a, io, dev_rel));

    // Failing xcrun must fail closed with XcrunQueryFailed.
    try tmp.dir.createDirPath(io, "dev_fail/usr/bin");
    try tmp.dir.writeFile(io, .{
        .sub_path = "dev_fail/usr/bin/xcrun",
        .data = "#!/bin/sh\nexit 1\n",
        .flags = .{ .permissions = .executable_file },
    });
    const dev_fail = try std.fs.path.join(a, &.{ tmp_abs, "dev_fail" });
    defer a.free(dev_fail);
    try std.testing.expectError(MetalCliError.XcrunQueryFailed, resolveSdkPath(a, io, dev_fail));

    // runMetalCompile passes -isysroot <sdk> to the mock metal binary.
    try tmp.dir.writeFile(io, .{
        .sub_path = "mock_metal",
        .data = "#!/bin/sh\nprintf '%s\\n' \"$@\"\n",
        .flags = .{ .permissions = .executable_file },
    });
    const mock_metal = try std.fs.path.join(a, &.{ tmp_abs, "mock_metal" });
    defer a.free(mock_metal);
    const res = try runMetalCompile(a, io, .{
        .metal_bin = mock_metal,
        .flags = .{
            .sdk_path = sdk,
            .std_flag = "-std=metal4.0",
        },
        .output_kind = .llvm_ir,
        .src_path = "a.metal",
        .out_path = "a.ll",
    }, null);
    defer res.deinit(a);
    try std.testing.expectEqual(@as(?u8, 0), res.exit_code);
    try std.testing.expect(std.mem.indexOf(u8, res.stdout, "-isysroot\n/mock/MacOSX.sdk\n-std=metal4.0\n-O2\n-S\n-emit-llvm\na.metal\n-o\na.ll\n") != null);
}

test "metal_cli: probeMinOsFlag omits -mmacosx-version-min when bare -std succeeds and falls back only when rejected" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    try std.testing.expect(std.mem.indexOf(u8, defaultProbeSource("-std=metal4.0"), "<metal_tensor>") != null);
    try std.testing.expect(std.mem.indexOf(u8, defaultProbeSource("-std=metal3.2"), "<metal_tensor>") == null);
    try std.testing.expectEqual(@as(?[]const u8, null), resolveMinOsFlag(false, "-mmacosx-version-min=26.0"));
    try std.testing.expectEqualStrings("-mmacosx-version-min=26.0", resolveMinOsFlag(true, "-mmacosx-version-min=26.0").?);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);

    try tmp.dir.writeFile(io, .{ .sub_path = "probe.metal", .data = defaultProbeSource("-std=metal4.0") });
    const probe_src = try std.fs.path.join(a, &.{ tmp_abs, "probe.metal" });
    defer a.free(probe_src);
    const probe_air = try std.fs.path.join(a, &.{ tmp_abs, "probe.air" });
    defer a.free(probe_air);

    // 1. Compiler accepts bare -std=metal4.0 -> probe omits -mmacosx-version-min.
    try tmp.dir.writeFile(io, .{
        .sub_path = "metal_bare_ok",
        .data = "#!/bin/sh\nfor arg in \"$@\"; do\n  case \"$arg\" in -mmacosx-version-min=*) exit 9 ;; esac\ndone\nexit 0\n",
        .flags = .{ .permissions = .executable_file },
    });
    const metal_bare_ok = try std.fs.path.join(a, &.{ tmp_abs, "metal_bare_ok" });
    defer a.free(metal_bare_ok);
    const r_bare = try probeMinOsFlag(a, io, .{
        .metal_bin = metal_bare_ok,
        .sdk_path = "/mock/MacOSX.sdk",
        .std_flag = "-std=metal4.0",
        .fallback_min_os_flag = "-mmacosx-version-min=26.0",
        .src_path = probe_src,
        .out_path = probe_air,
    });
    defer r_bare.deinit(a);
    try std.testing.expect(r_bare.bare_accepted);
    try std.testing.expectEqual(@as(?[]const u8, null), r_bare.min_os_flag);
    try std.testing.expectEqualStrings("ok:0", r_bare.bare_tag);
    try std.testing.expectEqualStrings("skipped", r_bare.minos_tag);

    // 2. Compiler rejects bare -std=metal4.0 with an admitted min_os_required diagnostic and accepts fallback.
    try tmp.dir.writeFile(io, .{
        .sub_path = "metal_needs_minos",
        .data = "#!/bin/sh\nfor arg in \"$@\"; do\n  if [ \"$arg\" = \"-mmacosx-version-min=26.0\" ]; then exit 0; fi\ndone\necho 'error: metal4.0 requires macOS 26.0 deployment target' >&2\nexit 1\n",
        .flags = .{ .permissions = .executable_file },
    });
    const metal_needs_minos = try std.fs.path.join(a, &.{ tmp_abs, "metal_needs_minos" });
    defer a.free(metal_needs_minos);
    const r_fb = try probeMinOsFlag(a, io, .{
        .metal_bin = metal_needs_minos,
        .sdk_path = "/mock/MacOSX.sdk",
        .std_flag = "-std=metal4.0",
        .fallback_min_os_flag = "-mmacosx-version-min=26.0",
        .src_path = probe_src,
        .out_path = probe_air,
    });
    defer r_fb.deinit(a);
    try std.testing.expect(!r_fb.bare_accepted);
    try std.testing.expectEqualStrings("-mmacosx-version-min=26.0", r_fb.min_os_flag.?);
    try std.testing.expectEqualStrings("reject:1:min_os_required", r_fb.bare_tag);
    try std.testing.expectEqualStrings("ok:0", r_fb.minos_tag);

    // 3. Unadmitted diagnostic on bare compile fails closed WITHOUT falling back.
    try tmp.dir.writeFile(io, .{
        .sub_path = "metal_unadmitted",
        .data = "#!/bin/sh\nfor arg in \"$@\"; do\n  if [ \"$arg\" = \"-mmacosx-version-min=26.0\" ]; then exit 0; fi\ndone\necho 'internal compiler error: backend crash' >&2\nexit 1\n",
        .flags = .{ .permissions = .executable_file },
    });
    const metal_unadmitted = try std.fs.path.join(a, &.{ tmp_abs, "metal_unadmitted" });
    defer a.free(metal_unadmitted);
    try std.testing.expectError(MetalCliError.MetalProbeUnadmittedReject, probeMinOsFlag(a, io, .{
        .metal_bin = metal_unadmitted,
        .sdk_path = "/mock/MacOSX.sdk",
        .std_flag = "-std=metal4.0",
        .fallback_min_os_flag = "-mmacosx-version-min=26.0",
        .src_path = probe_src,
        .out_path = probe_air,
    }));

    // 4. Admitted reject on both bare and fallback fails closed with MetalProbeFailed.
    try tmp.dir.writeFile(io, .{
        .sub_path = "metal_fail",
        .data = "#!/bin/sh\necho 'error: metal4.0 requires macOS 26.0' >&2\nexit 1\n",
        .flags = .{ .permissions = .executable_file },
    });
    const metal_fail = try std.fs.path.join(a, &.{ tmp_abs, "metal_fail" });
    defer a.free(metal_fail);
    try std.testing.expectError(MetalCliError.MetalProbeFailed, probeMinOsFlag(a, io, .{
        .metal_bin = metal_fail,
        .sdk_path = "/mock/MacOSX.sdk",
        .std_flag = "-std=metal4.0",
        .fallback_min_os_flag = "-mmacosx-version-min=26.0",
        .src_path = probe_src,
        .out_path = probe_air,
    }));
}

fn buildSyntheticMetallibForTest(
    allocator: std.mem.Allocator,
    platform: u8,
    plat_ver: SemVer3,
    air_versions: []const AirVersion,
) ![]u8 {
    var fn_list: std.ArrayListUnmanaged(u8) = .empty;
    defer fn_list.deinit(allocator);

    for (air_versions) |av| {
        // Record: u32 rec_size (22) + "VERS"(4) + u16 len(8) + air_maj(2) + air_min(2) + mtl_maj(2) + mtl_min(2) + "ENDT"(4)
        var rec: [22]u8 = undefined;
        std.mem.writeInt(u32, rec[0..4], 22, .little);
        @memcpy(rec[4..8], "VERS");
        std.mem.writeInt(u16, rec[8..10], 8, .little);
        std.mem.writeInt(u16, rec[10..12], av.major, .little);
        std.mem.writeInt(u16, rec[12..14], av.minor, .little);
        std.mem.writeInt(u16, rec[14..16], 4, .little);
        std.mem.writeInt(u16, rec[16..18], 0, .little);
        @memcpy(rec[18..22], "ENDT");
        try fn_list.appendSlice(allocator, &rec);
    }

    const total = METALLIB_HEADER_SIZE + 4 + fn_list.items.len;
    const buf = try allocator.alloc(u8, total);
    @memset(buf, 0);
    @memcpy(buf[0..4], METALLIB_MAGIC);
    std.mem.writeInt(u16, buf[4..6], 0x8001, .little);
    std.mem.writeInt(u16, buf[6..8], 2, .little);
    std.mem.writeInt(u16, buf[8..10], 9, .little);
    buf[11] = 0x80 | (platform & 0x7f);
    std.mem.writeInt(u16, buf[12..14], plat_ver.major, .little);
    buf[14] = plat_ver.minor;
    buf[15] = plat_ver.patch;
    std.mem.writeInt(u64, buf[16..24], total, .little);
    std.mem.writeInt(u64, buf[24..32], METALLIB_HEADER_SIZE, .little);
    std.mem.writeInt(u64, buf[32..40], fn_list.items.len, .little);
    std.mem.writeInt(u32, buf[METALLIB_HEADER_SIZE..][0..4], @intCast(air_versions.len), .little);
    @memcpy(buf[METALLIB_HEADER_SIZE + 4 ..], fn_list.items);
    return buf;
}

test "metal_cli: parseSdkVersion and verifyMetallibMatchesSdk fail closed on downgraded or mixed MTLB" {
    const a = std.testing.allocator;

    const v27_2 = try parseSdkVersion("27.2");
    try std.testing.expectEqual(@as(u16, 27), v27_2.major);
    try std.testing.expectEqual(@as(u8, 2), v27_2.minor);
    try std.testing.expectEqual(@as(u8, 0), v27_2.patch);
    const v26_3_4 = try parseSdkVersion("26.3.4\n");
    try std.testing.expectEqual(@as(u16, 26), v26_3_4.major);
    try std.testing.expectEqual(@as(u8, 3), v26_3_4.minor);
    try std.testing.expectEqual(@as(u8, 4), v26_3_4.patch);

    try std.testing.expectError(MetalCliError.InvalidSdkVersion, parseSdkVersion(""));
    try std.testing.expectError(MetalCliError.InvalidSdkVersion, parseSdkVersion("27"));
    try std.testing.expectError(MetalCliError.InvalidSdkVersion, parseSdkVersion("27.2.0.1"));
    try std.testing.expectError(MetalCliError.InvalidSdkVersion, parseSdkVersion("27.abc"));
    try std.testing.expectError(MetalCliError.InvalidSdkVersion, parseSdkVersion("27.256"));

    // 1. Valid macOS 27.2 metallib (and patch update 27.2.1) with uniform AIR 2.9 passes against SDK 27.2.
    const ok_lib = try buildSyntheticMetallibForTest(a, METALLIB_PLATFORM_MACOS, .{ .major = 27, .minor = 2 }, &.{
        .{ .major = 2, .minor = 9 },
        .{ .major = 2, .minor = 9 },
    });
    defer a.free(ok_lib);
    const info = try verifyMetallibMatchesSdk(ok_lib, "27.2");
    try std.testing.expectEqual(@as(u32, 2), info.function_count);
    try std.testing.expectEqual(@as(u16, 27), info.platform_version.major);
    try std.testing.expectEqual(@as(u8, 2), info.platform_version.minor);
    try std.testing.expectEqual(@as(u16, 2), info.min_air_version.?.major);
    try std.testing.expectEqual(@as(u16, 9), info.min_air_version.?.minor);

    const patch_lib = try buildSyntheticMetallibForTest(a, METALLIB_PLATFORM_MACOS, .{ .major = 27, .minor = 2, .patch = 1 }, &.{
        .{ .major = 2, .minor = 9 },
    });
    defer a.free(patch_lib);
    _ = try verifyMetallibMatchesSdk(patch_lib, "27.2");
    _ = try verifyMetallibInOsRange(ok_lib, "26.0", "27.2");

    // 2. Downgraded 26.2 metallib fails closed against SDK 27.2.
    const down_lib = try buildSyntheticMetallibForTest(a, METALLIB_PLATFORM_MACOS, .{ .major = 26, .minor = 2 }, &.{
        .{ .major = 2, .minor = 8 },
    });
    defer a.free(down_lib);
    try std.testing.expectError(MetalCliError.MetallibVersionBelowSdk, verifyMetallibMatchesSdk(down_lib, "27.2"));

    // 2b. Newer macOS metallib (minor 27.3 or major 28.0) fails closed against max OS 27.2.
    const newer_minor = try buildSyntheticMetallibForTest(a, METALLIB_PLATFORM_MACOS, .{ .major = 27, .minor = 3 }, &.{
        .{ .major = 2, .minor = 9 },
    });
    defer a.free(newer_minor);
    try std.testing.expectError(MetalCliError.MetallibVersionAboveMaxOs, verifyMetallibMatchesSdk(newer_minor, "27.2"));
    try std.testing.expectError(MetalCliError.MetallibVersionAboveMaxOs, verifyMetallibInOsRange(newer_minor, "26.0", "27.2"));

    const newer_major = try buildSyntheticMetallibForTest(a, METALLIB_PLATFORM_MACOS, .{ .major = 28, .minor = 0 }, &.{
        .{ .major = 2, .minor = 9 },
    });
    defer a.free(newer_major);
    try std.testing.expectError(MetalCliError.MetallibVersionAboveMaxOs, verifyMetallibMatchesSdk(newer_major, "27.2"));
    try std.testing.expectError(MetalCliError.MetallibVersionAboveMaxOs, verifyMetallibInOsRange(ok_lib, "27.2", "26.2"));
    try std.testing.expectError(MetalCliError.InvalidSdkVersion, verifyMetallibInOsRange(ok_lib, "27.2", "bogus"));

    // 3. Mixed AIR (2.9 + 2.8) inside a 27.2 header fails closed with MetallibMixedAirVersion.
    const mixed_lib = try buildSyntheticMetallibForTest(a, METALLIB_PLATFORM_MACOS, .{ .major = 27, .minor = 2 }, &.{
        .{ .major = 2, .minor = 9 },
        .{ .major = 2, .minor = 8 },
    });
    defer a.free(mixed_lib);
    try std.testing.expectError(MetalCliError.MetallibMixedAirVersion, verifyMetallibMatchesSdk(mixed_lib, "27.2"));

    // 4. Non-macOS platform, empty archive, truncated file_size, missing VERS, and bad magic fail closed.
    const ios_lib = try buildSyntheticMetallibForTest(a, 2, .{ .major = 27, .minor = 2 }, &.{
        .{ .major = 2, .minor = 9 },
    });
    defer a.free(ios_lib);
    try std.testing.expectError(MetalCliError.UnsupportedMetallibPlatform, verifyMetallibMatchesSdk(ios_lib, "27.2"));

    const empty_lib = try buildSyntheticMetallibForTest(a, METALLIB_PLATFORM_MACOS, .{ .major = 27, .minor = 2 }, &.{});
    defer a.free(empty_lib);
    try std.testing.expectError(MetalCliError.InvalidMetallib, verifyMetallibMatchesSdk(empty_lib, "27.2"));

    // Truncated file (header file_size exceeds slice length).
    try std.testing.expectError(MetalCliError.InvalidMetallib, verifyMetallibMatchesSdk(ok_lib[0 .. ok_lib.len - 1], "27.2"));

    // Function record missing VERS tag fails closed.
    const no_vers = try a.dupe(u8, ok_lib);
    defer a.free(no_vers);
    @memcpy(no_vers[METALLIB_HEADER_SIZE + 8 ..][0..4], "XXXX");
    try std.testing.expectError(MetalCliError.InvalidMetallib, verifyMetallibMatchesSdk(no_vers, "27.2"));

    try std.testing.expectError(MetalCliError.InvalidMetallib, verifyMetallibMatchesSdk("MTLBshort", "27.2"));
    var bad_magic: [100]u8 = @splat(0);
    @memcpy(bad_magic[0..4], "NOPE");
    try std.testing.expectError(MetalCliError.InvalidMetallib, verifyMetallibMatchesSdk(&bad_magic, "27.2"));
}

test "metal_cli: verifyEmbeddedMetallibs checks every archive in a library and skips the bare magic text" {
    const a = std.testing.allocator;
    const air: []const AirVersion = &.{.{ .major = 2, .minor = 9 }};
    const lib = try buildSyntheticMetallibForTest(a, METALLIB_PLATFORM_MACOS, .{ .major = 27, .minor = 2 }, air);
    defer a.free(lib);
    const patch = try buildSyntheticMetallibForTest(a, METALLIB_PLATFORM_MACOS, .{ .major = 27, .minor = 2, .patch = 1 }, air);
    defer a.free(patch);
    const old = try buildSyntheticMetallibForTest(a, METALLIB_PLATFORM_MACOS, .{ .major = 26, .minor = 2 }, air);
    defer a.free(old);
    const ios = try buildSyntheticMetallibForTest(a, 2, .{ .major = 27, .minor = 2 }, air);
    defer a.free(ios);
    const filler_bytes = "QSMTLBC1".* ++ @as([120]u8, @splat('x'));
    const filler: []const u8 = &filler_bytes;
    var failure: EmbeddedMetallibFailure = .{};

    const good = try std.mem.concat(a, u8, &.{ filler, lib, "code", patch, "MTLB" });
    defer a.free(good);
    try std.testing.expectEqual(@as(usize, 2), try verifyEmbeddedMetallibs(good, "27.2", &failure));
    try std.testing.expectEqual(@as(usize, 0), try verifyEmbeddedMetallibs(filler, "27.2", &failure));

    // One old archive after a good one is refused, and the failure names it.
    const mixed = try std.mem.concat(a, u8, &.{ filler, lib, old });
    defer a.free(mixed);
    try std.testing.expectError(MetalCliError.MetallibVersionBelowSdk, verifyEmbeddedMetallibs(mixed, "27.2", &failure));
    try std.testing.expectEqual(filler.len + lib.len, failure.offset);
    try std.testing.expectEqual(SemVer3{ .major = 26, .minor = 2 }, failure.platform_version.?);

    // An archive for another platform and a cut-off archive are refused, not skipped.
    try std.testing.expectError(MetalCliError.UnsupportedMetallibPlatform, verifyEmbeddedMetallibs(ios, "27.2", &failure));
    try std.testing.expectError(MetalCliError.InvalidMetallib, verifyEmbeddedMetallibs(lib[0 .. lib.len - 1], "27.2", &failure));
    try std.testing.expectEqual(@as(?SemVer3, null), failure.platform_version);
}
