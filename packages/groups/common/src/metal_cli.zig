// SPDX-License-Identifier: Apache-2.0
//! Single owner of Apple Metal SDK resolution (`-isysroot <sdk_path>`) and `metal` compiler
//! command-line construction across Quicksilver (`scripts/qs_aot.zig`,
//! `packages/groups/fusion_zero_overhead_check.zig`, `packages/groups/common/src/validators.zig`,
//! and `qs-kg-validate` for `scripts/check-kernel-groups-aot.sh`).
//!
//! Every `metal` invocation must name the verified macOS SDK via `-isysroot <sdk_path>` so AIR
//! checks and unit tests compile against the exact same headers as shipping AOT builds rather
//! than silently picking up the host OS's installed Metal headers.

const std = @import("std");

pub const MetalCliError = error{
    InvalidMetalBin,
    InvalidDeveloperDir,
    InvalidSdkPath,
    InvalidStdFlag,
    InvalidPath,
    XcrunQueryFailed,
    MetalSpawnFailed,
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
