// SPDX-License-Identifier: Apache-2.0
//! Host AOT Metal precompiler (`qs-aot`).
//!
//! Reads the single authoritative `metal_units` comptime table directly (zero manifest
//! parsing, zero file discovery, zero Perl splicing) and compiles every `.precompiled`
//! `(unit, mode)` entry using the verified pinned Metal toolchain into `<out_dir>/*.metallib`
//! plus `<out_dir>/precompiled_metallibs.zig`.
//!
//! Fails closed whenever the Metal toolchain is absent, unadmitted, or any compilation
//! fails (no silent empty stub; pass `-Dprecompile-metal=false` to build without AOT).

const std = @import("std");
const metal_units = @import("metal_units");

const MathFlagKind = enum {
    fmetal_math_mode,
    fmath_mode,
    legacy_fast_math,
};

fn parseMathFlagKind(s: []const u8) !MathFlagKind {
    if (std.mem.eql(u8, s, "fmetal_math_mode")) return .fmetal_math_mode;
    if (std.mem.eql(u8, s, "fmath_mode")) return .fmath_mode;
    if (std.mem.eql(u8, s, "legacy_fast_math")) return .legacy_fast_math;
    return error.InvalidToolchainStamp;
}

fn parseBool01(s: []const u8) !bool {
    if (std.mem.eql(u8, s, "1")) return true;
    if (std.mem.eql(u8, s, "0")) return false;
    return error.InvalidToolchainStamp;
}

fn serializeToolchainStamp(allocator: std.mem.Allocator, tc: Toolchain) ![]u8 {
    return std.fmt.allocPrint(
        allocator,
        "metal_bin={s}\nmetallib_bin={s}\nadmitted_version={s}\ncompiler_version={s}\nmath_flag_kind={s}\nmetal32_needs_min_os={d}\nhas_metal4={d}\nmetal4_needs_min_os={d}\n",
        .{
            tc.metal_bin,
            tc.metallib_bin,
            tc.admitted_version,
            tc.compiler_version,
            @tagName(tc.math_flag_kind),
            @intFromBool(tc.metal32_needs_min_os),
            @intFromBool(tc.has_metal4),
            @intFromBool(tc.metal4_needs_min_os),
        },
    );
}

fn parseToolchainStamp(allocator: std.mem.Allocator, content: []const u8) !Toolchain {
    var metal_bin: ?[]const u8 = null;
    var metallib_bin: ?[]const u8 = null;
    var admitted_version: ?[]const u8 = null;
    var compiler_version: ?[]const u8 = null;
    var math_flag_kind: ?MathFlagKind = null;
    var metal32_needs_min_os: ?bool = null;
    var has_metal4: ?bool = null;
    var metal4_needs_min_os: ?bool = null;

    var lines = std.mem.splitScalar(u8, content, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0) continue;
        const eq = std.mem.indexOfScalar(u8, line, '=') orelse return error.InvalidToolchainStamp;
        const key = line[0..eq];
        const val = line[eq + 1 ..];
        if (std.mem.eql(u8, key, "metal_bin")) {
            metal_bin = val;
        } else if (std.mem.eql(u8, key, "metallib_bin")) {
            metallib_bin = val;
        } else if (std.mem.eql(u8, key, "admitted_version")) {
            admitted_version = val;
        } else if (std.mem.eql(u8, key, "compiler_version")) {
            compiler_version = val;
        } else if (std.mem.eql(u8, key, "math_flag_kind")) {
            math_flag_kind = try parseMathFlagKind(val);
        } else if (std.mem.eql(u8, key, "metal32_needs_min_os")) {
            metal32_needs_min_os = try parseBool01(val);
        } else if (std.mem.eql(u8, key, "has_metal4")) {
            has_metal4 = try parseBool01(val);
        } else if (std.mem.eql(u8, key, "metal4_needs_min_os")) {
            metal4_needs_min_os = try parseBool01(val);
        } else {
            return error.InvalidToolchainStamp;
        }
    }

    const mb = metal_bin orelse return error.InvalidToolchainStamp;
    const mlb = metallib_bin orelse return error.InvalidToolchainStamp;
    const av = admitted_version orelse return error.InvalidToolchainStamp;
    const cv = compiler_version orelse return error.InvalidToolchainStamp;
    if (mb.len == 0 or mlb.len == 0 or av.len == 0 or cv.len == 0) return error.InvalidToolchainStamp;

    const mb_dup = try allocator.dupe(u8, mb);
    errdefer allocator.free(mb_dup);
    const mlb_dup = try allocator.dupe(u8, mlb);
    errdefer allocator.free(mlb_dup);
    const av_dup = try allocator.dupe(u8, av);
    errdefer allocator.free(av_dup);
    const cv_dup = try allocator.dupe(u8, cv);

    return .{
        .metal_bin = mb_dup,
        .metallib_bin = mlb_dup,
        .admitted_version = av_dup,
        .compiler_version = cv_dup,
        .math_flag_kind = math_flag_kind orelse return error.InvalidToolchainStamp,
        .metal32_needs_min_os = metal32_needs_min_os orelse return error.InvalidToolchainStamp,
        .has_metal4 = has_metal4 orelse return error.InvalidToolchainStamp,
        .metal4_needs_min_os = metal4_needs_min_os orelse return error.InvalidToolchainStamp,
    };
}

fn freeToolchain(allocator: std.mem.Allocator, tc: Toolchain) void {
    allocator.free(tc.metal_bin);
    allocator.free(tc.metallib_bin);
    allocator.free(tc.admitted_version);
    allocator.free(tc.compiler_version);
}

fn tableNeedsMetal4() bool {
    for (metal_units.units) |u| {
        if (u.aot == .precompiled and u.metal_std == .metal4_0) return true;
    }
    return false;
}

fn runToolchainIdMode(
    gpa: std.mem.Allocator,
    io: std.Io,
    init: std.process.Init,
    stamp_path: []const u8,
    fetch_pinned_path: []const u8,
) !void {
    const parent_path = std.fs.path.dirname(stamp_path) orelse ".";
    try std.Io.Dir.cwd().createDirPath(io, parent_path);
    var parent_dir = try std.Io.Dir.cwd().openDir(io, parent_path, .{});
    defer parent_dir.close(io);

    const stamp_base = std.fs.path.basename(stamp_path);

    var env_map = try init.environ_map.clone(gpa);
    defer env_map.deinit();
    _ = env_map.swapRemove("MACOSX_DEPLOYMENT_TARGET");

    const verified = verifyToolchain(gpa, io, fetch_pinned_path, &env_map) catch {
        parent_dir.deleteFile(io, stamp_base) catch {};
        return error.ReportedFailure;
    };
    defer gpa.free(verified.metal);
    defer gpa.free(verified.metallib);
    defer gpa.free(verified.admitted);
    defer gpa.free(verified.compiler);

    const tmp_rel = ".qs_aot_tc_probe";
    parent_dir.deleteTree(io, tmp_rel) catch {};
    try parent_dir.createDir(io, tmp_rel, .default_dir);
    defer parent_dir.deleteTree(io, tmp_rel) catch {};
    var tmp_dir = try parent_dir.openDir(io, tmp_rel, .{});
    defer tmp_dir.close(io);
    const tmp_dir_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ parent_path, tmp_rel });
    defer gpa.free(tmp_dir_path);

    const tc = probeToolchain(
        gpa,
        io,
        &env_map,
        tmp_dir,
        tmp_dir_path,
        verified.metal,
        verified.metallib,
        verified.admitted,
        verified.compiler,
        tableNeedsMetal4(),
    ) catch {
        parent_dir.deleteFile(io, stamp_base) catch {};
        return error.ReportedFailure;
    };

    const stamp_bytes = try serializeToolchainStamp(gpa, tc);
    defer gpa.free(stamp_bytes);

    // Keep existing file untouched when byte-identical so Zig's downstream Run cache hits cleanly.
    if (parent_dir.readFileAlloc(io, stamp_base, gpa, .limited(64 * 1024))) |existing| {
        defer gpa.free(existing);
        if (std.mem.eql(u8, existing, stamp_bytes)) return;
    } else |_| {}

    const tmp_stamp_name = ".toolchain_id.txt.tmp";
    {
        var f = try parent_dir.createFile(io, tmp_stamp_name, .{});
        defer f.close(io);
        try f.writeStreamingAll(io, stamp_bytes);
    }
    try parent_dir.rename(tmp_stamp_name, parent_dir, stamp_base, io);
}

const Toolchain = struct {
    metal_bin: []const u8,
    metallib_bin: []const u8,
    admitted_version: []const u8,
    compiler_version: []const u8,
    math_flag_kind: MathFlagKind,
    metal32_needs_min_os: bool,
    has_metal4: bool,
    metal4_needs_min_os: bool,
};

const Job = struct {
    name: []const u8,
    source: []const u8,
    mode: metal_units.MathMode,
    metal_std: metal_units.MetalStd,
    sha256: [32]u8,
    lib_filename: []const u8,
    lang_ver: u32 = 0,
    ok: bool = false,
    err_msg: ?[]const u8 = null,
};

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

fn exitedZero(term: std.process.Child.Term) bool {
    return switch (term) {
        .exited => |c| c == 0,
        else => false,
    };
}

fn parseMode(s: []const u8) !metal_units.MathMode {
    if (std.mem.eql(u8, s, "fast")) return .fast;
    if (std.mem.eql(u8, s, "precise")) return .precise;
    if (std.mem.eql(u8, s, "relaxed")) return .relaxed;
    if (std.mem.eql(u8, s, "mlx_safe")) return .mlx_safe;
    return error.InvalidMathMode;
}

fn parseStd(s: []const u8) !metal_units.MetalStd {
    if (std.mem.eql(u8, s, "metal3.2") or std.mem.eql(u8, s, "metal3_2")) return .metal3_2;
    if (std.mem.eql(u8, s, "metal4.0") or std.mem.eql(u8, s, "metal4") or std.mem.eql(u8, s, "metal4_0")) return .metal4_0;
    return error.InvalidMetalStd;
}

fn verifyToolchain(
    allocator: std.mem.Allocator,
    io: std.Io,
    fetch_pinned_path: []const u8,
    env_map: *const std.process.Environ.Map,
) !struct { metal: []const u8, metallib: []const u8, admitted: []const u8, compiler: []const u8 } {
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
                    "[qs-aot] ERROR: Metal toolchain verification failed (rc={d}; pass -Dprecompile-metal=false to build without AOT precompilation)\n",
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

    const trimmed = std.mem.trim(u8, res.stdout, " \t\r\n");
    var fields = std.mem.splitScalar(u8, trimmed, '\t');
    const metal_bin = fields.next() orelse return error.ToolchainVerificationFailed;
    const metallib_bin = fields.next() orelse return error.ToolchainVerificationFailed;
    const admitted = fields.next() orelse return error.ToolchainVerificationFailed;
    const compiler = fields.next() orelse return error.ToolchainVerificationFailed;
    if (metal_bin.len == 0 or metallib_bin.len == 0 or admitted.len == 0 or compiler.len == 0) {
        return error.ToolchainVerificationFailed;
    }

    return .{
        .metal = try allocator.dupe(u8, metal_bin),
        .metallib = try allocator.dupe(u8, metallib_bin),
        .admitted = try allocator.dupe(u8, admitted),
        .compiler = try allocator.dupe(u8, compiler),
    };
}

fn tryCompileProbe(
    allocator: std.mem.Allocator,
    io: std.Io,
    env_map: *const std.process.Environ.Map,
    metal_bin: []const u8,
    metallib_bin: []const u8,
    src_path: []const u8,
    air_path: []const u8,
    lib_path: []const u8,
    extra_flags: []const []const u8,
) !bool {
    var argv: std.ArrayListUnmanaged([]const u8) = .empty;
    defer argv.deinit(allocator);
    try argv.append(allocator, metal_bin);
    try argv.appendSlice(allocator, extra_flags);
    try argv.appendSlice(allocator, &.{ "-c", src_path, "-o", air_path });

    const r1 = try runProcess(allocator, io, argv.items, env_map);
    defer allocator.free(r1.stdout);
    defer allocator.free(r1.stderr);
    if (!exitedZero(r1.term)) return false;

    const r2 = try runProcess(allocator, io, &.{ metallib_bin, air_path, "-o", lib_path }, env_map);
    defer allocator.free(r2.stdout);
    defer allocator.free(r2.stderr);
    return exitedZero(r2.term);
}

fn probeToolchain(
    allocator: std.mem.Allocator,
    io: std.Io,
    env_map: *const std.process.Environ.Map,
    tmp_dir: std.Io.Dir,
    tmp_dir_path: []const u8,
    metal_bin: []const u8,
    metallib_bin: []const u8,
    admitted: []const u8,
    compiler: []const u8,
    need_metal4: bool,
) !Toolchain {
    // Write minimal Metal 3.2 probe.
    {
        var f = try tmp_dir.createFile(io, "probe32.metal", .{});
        defer f.close(io);
        try f.writeStreamingAll(io, "#include <metal_stdlib>\nusing namespace metal;\nkernel void qs_probe32() {}\n");
    }
    const p32_src = try std.fmt.allocPrint(allocator, "{s}/probe32.metal", .{tmp_dir_path});
    defer allocator.free(p32_src);
    const p32_air = try std.fmt.allocPrint(allocator, "{s}/probe32.air", .{tmp_dir_path});
    defer allocator.free(p32_air);
    const p32_lib = try std.fmt.allocPrint(allocator, "{s}/probe32.metallib", .{tmp_dir_path});
    defer allocator.free(p32_lib);

    var metal32_needs_min_os = false;
    if (try tryCompileProbe(allocator, io, env_map, metal_bin, metallib_bin, p32_src, p32_air, p32_lib, &.{"-std=metal3.2"})) {
        metal32_needs_min_os = false;
    } else if (try tryCompileProbe(allocator, io, env_map, metal_bin, metallib_bin, p32_src, p32_air, p32_lib, &.{ "-std=metal3.2", "-mmacosx-version-min=15.0" })) {
        metal32_needs_min_os = true;
    } else {
        std.debug.print("[qs-aot] ERROR: Metal 3.2 probe compile/link failed for '{s}'\n", .{metal_bin});
        return error.Metal32ProbeFailed;
    }

    // Probe supported math-mode flag style.
    const m32_flags: []const []const u8 = if (metal32_needs_min_os)
        &.{ "-std=metal3.2", "-mmacosx-version-min=15.0", "-O2", "-fmetal-math-mode=safe" }
    else
        &.{ "-std=metal3.2", "-O2", "-fmetal-math-mode=safe" };
    const m32_legacy_flags: []const []const u8 = if (metal32_needs_min_os)
        &.{ "-std=metal3.2", "-mmacosx-version-min=15.0", "-O2", "-fmath-mode=safe" }
    else
        &.{ "-std=metal3.2", "-O2", "-fmath-mode=safe" };

    const math_flag_kind: MathFlagKind = if (try tryCompileProbe(allocator, io, env_map, metal_bin, metallib_bin, p32_src, p32_air, p32_lib, m32_flags))
        .fmetal_math_mode
    else if (try tryCompileProbe(allocator, io, env_map, metal_bin, metallib_bin, p32_src, p32_air, p32_lib, m32_legacy_flags))
        .fmath_mode
    else
        .legacy_fast_math;

    // Probe ONLY the declared metal4.0 std (no silent 4.1 override; runtime matches entry_lang_ver <= runtime_lang_ver).
    var has_metal4 = false;
    var metal4_needs_min_os = false;

    if (need_metal4) {
        {
            var f = try tmp_dir.createFile(io, "probe40.metal", .{});
            defer f.close(io);
            try f.writeStreamingAll(io,
                \\#include <metal_stdlib>
                \\#include <metal_tensor>
                \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
                \\using namespace metal;
                \\kernel void qs_probe40() {}
                \\
            );
        }
        const p40_src = try std.fmt.allocPrint(allocator, "{s}/probe40.metal", .{tmp_dir_path});
        defer allocator.free(p40_src);
        const p40_air = try std.fmt.allocPrint(allocator, "{s}/probe40.air", .{tmp_dir_path});
        defer allocator.free(p40_air);
        const p40_lib = try std.fmt.allocPrint(allocator, "{s}/probe40.metallib", .{tmp_dir_path});
        defer allocator.free(p40_lib);

        if (try tryCompileProbe(allocator, io, env_map, metal_bin, metallib_bin, p40_src, p40_air, p40_lib, &.{"-std=metal4.0"})) {
            has_metal4 = true;
            metal4_needs_min_os = false;
        } else if (try tryCompileProbe(allocator, io, env_map, metal_bin, metallib_bin, p40_src, p40_air, p40_lib, &.{ "-std=metal4.0", "-mmacosx-version-min=26.0" })) {
            has_metal4 = true;
            metal4_needs_min_os = true;
        } else {
            std.debug.print("[qs-aot] ERROR: declared metal4.0 units require a Metal 4 SDK, but Metal 4.0 probe failed (refusing silent Metal 3.2 fallback)\n", .{});
            return error.Metal4SdkUnavailable;
        }
    }

    return .{
        .metal_bin = metal_bin,
        .metallib_bin = metallib_bin,
        .admitted_version = admitted,
        .compiler_version = compiler,
        .math_flag_kind = math_flag_kind,
        .metal32_needs_min_os = metal32_needs_min_os,
        .has_metal4 = has_metal4,
        .metal4_needs_min_os = metal4_needs_min_os,
    };
}

const WorkerCtx = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    env_map: *const std.process.Environ.Map,
    tc: *const Toolchain,
    tmp_dir: std.Io.Dir,
    tmp_dir_path: []const u8,
    out_dir_path: []const u8,
    jobs: []Job,
    next_idx: std.atomic.Value(usize),
};

fn compileOneJob(ctx: *WorkerCtx, idx: usize) void {
    const job = &ctx.jobs[idx];
    const opts = metal_units.compileOptions(job.mode, job.metal_std);
    job.lang_ver = opts.lang_ver;

    const src_rel = std.fmt.allocPrint(ctx.allocator, "job_{d}.metal", .{idx}) catch {
        job.err_msg = "oom";
        return;
    };
    defer ctx.allocator.free(src_rel);

    {
        var f = ctx.tmp_dir.createFile(ctx.io, src_rel, .{}) catch {
            job.err_msg = "failed to create temp source file";
            return;
        };
        defer f.close(ctx.io);
        f.writeStreamingAll(ctx.io, job.source) catch {
            job.err_msg = "failed to write temp source file";
            return;
        };
    }

    const src_path = std.fmt.allocPrint(ctx.allocator, "{s}/{s}", .{ ctx.tmp_dir_path, src_rel }) catch {
        job.err_msg = "oom";
        return;
    };
    defer ctx.allocator.free(src_path);
    const air_path = std.fmt.allocPrint(ctx.allocator, "{s}/job_{d}.air", .{ ctx.tmp_dir_path, idx }) catch {
        job.err_msg = "oom";
        return;
    };
    defer ctx.allocator.free(air_path);
    const lib_path = std.fmt.allocPrint(ctx.allocator, "{s}/{s}", .{ ctx.out_dir_path, job.lib_filename }) catch {
        job.err_msg = "oom";
        return;
    };
    defer ctx.allocator.free(lib_path);

    var argv: std.ArrayListUnmanaged([]const u8) = .empty;
    defer argv.deinit(ctx.allocator);

    argv.append(ctx.allocator, ctx.tc.metal_bin) catch {
        job.err_msg = "oom";
        return;
    };
    argv.append(ctx.allocator, opts.std_flag) catch return;
    switch (job.metal_std) {
        .metal3_2 => {
            if (ctx.tc.metal32_needs_min_os) {
                argv.append(ctx.allocator, opts.min_os_flag) catch return;
            }
        },
        .metal4_0 => {
            if (ctx.tc.metal4_needs_min_os) {
                argv.append(ctx.allocator, opts.min_os_flag) catch return;
            }
        },
    }
    argv.append(ctx.allocator, "-O2") catch return;
    if (ctx.tc.math_flag_kind == .legacy_fast_math and job.mode == .relaxed) {
        job.err_msg = "failed to compile relaxed math mode under legacy -fno-fast-math fallback (refusing mislabelled entry)";
        return;
    }
    const math_flag = switch (ctx.tc.math_flag_kind) {
        .fmetal_math_mode => opts.metal_math_mode_flag,
        .fmath_mode => opts.legacy_math_mode_flag,
        .legacy_fast_math => opts.fallback_fast_math_flag,
    };
    argv.append(ctx.allocator, math_flag) catch return;
    argv.appendSlice(ctx.allocator, opts.macros) catch return;
    argv.appendSlice(ctx.allocator, &.{ "-c", src_path, "-o", air_path }) catch return;

    const r1 = runProcess(ctx.allocator, ctx.io, argv.items, ctx.env_map) catch {
        job.err_msg = "failed to spawn metal compiler";
        return;
    };
    defer ctx.allocator.free(r1.stdout);
    defer ctx.allocator.free(r1.stderr);
    if (!exitedZero(r1.term)) {
        job.err_msg = ctx.allocator.dupe(u8, if (r1.stderr.len > 0) r1.stderr else "metal compile failed") catch "metal compile failed";
        return;
    }

    const r2 = runProcess(ctx.allocator, ctx.io, &.{ ctx.tc.metallib_bin, air_path, "-o", lib_path }, ctx.env_map) catch {
        job.err_msg = "failed to spawn metallib linker";
        return;
    };
    defer ctx.allocator.free(r2.stdout);
    defer ctx.allocator.free(r2.stderr);
    if (!exitedZero(r2.term)) {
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

fn writeZigEscaped(out: *std.ArrayListUnmanaged(u8), gpa: std.mem.Allocator, s: []const u8) !void {
    for (s) |ch| {
        switch (ch) {
            '\\' => try out.appendSlice(gpa, "\\\\"),
            '"' => try out.appendSlice(gpa, "\\\""),
            '\n' => try out.appendSlice(gpa, "\\n"),
            '\r' => try out.appendSlice(gpa, "\\r"),
            '\t' => try out.appendSlice(gpa, "\\t"),
            else => try out.append(gpa, ch),
        }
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

fn runMain(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var args: std.ArrayListUnmanaged([]const u8) = .empty;
    defer args.deinit(gpa);
    var it = try init.minimal.args.iterateAllocator(gpa);
    defer it.deinit();
    while (it.next()) |a| try args.append(gpa, a);

    if (args.items.len >= 2 and std.mem.eql(u8, args.items[1], "--toolchain-id")) {
        if (args.items.len != 4) {
            std.debug.print("usage: qs-aot --toolchain-id <stamp_file> <fetch_pinned_sh>\n", .{});
            return error.UsageFailure;
        }
        return runToolchainIdMode(gpa, io, init, args.items[2], args.items[3]);
    }

    if (args.items.len < 3) {
        std.debug.print("usage: qs-aot <out_dir> <fetch_pinned_sh> [--toolchain-id-file <stamp_file>] [--test-unit <name>:<mode>:<std>:<file>]...\n", .{});
        return error.UsageFailure;
    }

    const out_dir_path = args.items[1];
    const fetch_pinned_path = args.items[2];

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

    var tc_stamp_path: ?[]const u8 = null;
    var ai: usize = 3;
    while (ai < args.items.len) : (ai += 1) {
        if (std.mem.eql(u8, args.items[ai], "--toolchain-id-file")) {
            if (ai + 1 >= args.items.len) return error.UsageFailure;
            ai += 1;
            tc_stamp_path = args.items[ai];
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

    try std.Io.Dir.cwd().createDirPath(io, out_dir_path);
    var out_dir = try std.Io.Dir.cwd().openDir(io, out_dir_path, .{});
    defer out_dir.close(io);

    // Build job list from single authoritative comptime table (or --test-unit fixtures).
    var jobs: std.ArrayListUnmanaged(Job) = .empty;
    defer {
        for (jobs.items) |j| {
            gpa.free(j.lib_filename);
            if (j.err_msg) |m| {
                // Only free dynamically allocated stderr messages.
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
        for (test_specs.items, 0..) |s, idx| {
            if (s.metal_std == .metal4_0) need_metal4 = true;
            const sha = metal_units.sourceSha256(s.source);
            const lib_fn = try std.fmt.allocPrint(gpa, "unit_{d}_{s}.metallib", .{ idx, s.mode.name() });
            try jobs.append(gpa, .{
                .name = s.name,
                .source = s.source,
                .mode = s.mode,
                .metal_std = s.metal_std,
                .sha256 = sha,
                .lib_filename = lib_fn,
            });
        }
    } else {
        var j_idx: usize = 0;
        for (metal_units.units) |u| {
            if (u.aot != .precompiled) continue;
            if (u.metal_std == .metal4_0) need_metal4 = true;
            const sha = metal_units.sourceSha256(u.source);
            for (u.modes) |mode| {
                const lib_fn = try std.fmt.allocPrint(gpa, "unit_{d}_{s}.metallib", .{ j_idx, mode.name() });
                j_idx += 1;
                try jobs.append(gpa, .{
                    .name = u.name,
                    .source = u.source,
                    .mode = mode,
                    .metal_std = u.metal_std,
                    .sha256 = sha,
                    .lib_filename = lib_fn,
                });
            }
        }
    }

    // Clear stale outputs before verification/compilation.
    cleanupPartialOut(io, out_dir, jobs.items);

    // Clone environment and unset MACOSX_DEPLOYMENT_TARGET so inherited env never blocks Metal 4.
    var env_map = try init.environ_map.clone(gpa);
    defer env_map.deinit();
    _ = env_map.swapRemove("MACOSX_DEPLOYMENT_TARGET");

    // Create scratch subdir inside out_dir for .metal/.air intermediates; always remove on exit.
    const tmp_rel = ".qs_aot_tmp";
    out_dir.deleteTree(io, tmp_rel) catch {};
    try out_dir.createDir(io, tmp_rel, .default_dir);
    defer out_dir.deleteTree(io, tmp_rel) catch {};
    var tmp_dir = try out_dir.openDir(io, tmp_rel, .{});
    defer tmp_dir.close(io);
    const tmp_dir_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ out_dir_path, tmp_rel });
    defer gpa.free(tmp_dir_path);

    const tc: Toolchain = if (tc_stamp_path) |sp| blk: {
        const stamp_bytes = std.Io.Dir.cwd().readFileAlloc(io, sp, gpa, .limited(64 * 1024)) catch {
            std.debug.print("[qs-aot] ERROR: failed to read toolchain stamp '{s}'\n", .{sp});
            cleanupPartialOut(io, out_dir, jobs.items);
            return error.ReportedFailure;
        };
        defer gpa.free(stamp_bytes);
        const parsed = parseToolchainStamp(gpa, stamp_bytes) catch {
            std.debug.print("[qs-aot] ERROR: malformed toolchain stamp '{s}'\n", .{sp});
            cleanupPartialOut(io, out_dir, jobs.items);
            return error.ReportedFailure;
        };
        if (need_metal4 and !parsed.has_metal4) {
            std.debug.print("[qs-aot] ERROR: toolchain stamp '{s}' reports no Metal 4 SDK (refusing silent Metal 3.2 fallback)\n", .{sp});
            freeToolchain(gpa, parsed);
            cleanupPartialOut(io, out_dir, jobs.items);
            return error.ReportedFailure;
        }
        break :blk parsed;
    } else blk: {
        const verified = verifyToolchain(gpa, io, fetch_pinned_path, &env_map) catch {
            cleanupPartialOut(io, out_dir, jobs.items);
            return error.ReportedFailure;
        };
        const probed = probeToolchain(
            gpa,
            io,
            &env_map,
            tmp_dir,
            tmp_dir_path,
            verified.metal,
            verified.metallib,
            verified.admitted,
            verified.compiler,
            need_metal4,
        ) catch {
            gpa.free(verified.metal);
            gpa.free(verified.metallib);
            gpa.free(verified.admitted);
            gpa.free(verified.compiler);
            cleanupPartialOut(io, out_dir, jobs.items);
            return error.ReportedFailure;
        };
        break :blk probed;
    };
    defer freeToolchain(gpa, tc);

    var wctx: WorkerCtx = .{
        .allocator = gpa,
        .io = io,
        .env_map = &env_map,
        .tc = &tc,
        .tmp_dir = tmp_dir,
        .tmp_dir_path = tmp_dir_path,
        .out_dir_path = out_dir_path,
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
    var zig_out: std.ArrayListUnmanaged(u8) = .empty;
    defer zig_out.deinit(gpa);
    try zig_out.appendSlice(gpa,
        \\//! Auto-generated by qs-aot from src/metal_units.zig (do not edit or commit).
        \\pub const Entry = struct {
        \\    name: []const u8,
        \\    source_sha256: [32]u8,
        \\    lang_ver: u32,
        \\    math_mode: c_int,
        \\    metallib: []const u8,
        \\};
        \\pub const precompile_enabled: bool = true;
        \\pub const entries = [_]Entry{
        \\
    );

    for (jobs.items) |job| {
        try zig_out.appendSlice(gpa, "    .{\n        .name = \"");
        try writeZigEscaped(&zig_out, gpa, job.name);
        try zig_out.appendSlice(gpa, "\",\n        .source_sha256 = .{ ");
        for (job.sha256, 0..) |b, bi| {
            var num_buf: [8]u8 = undefined;
            const fmt = std.fmt.bufPrint(&num_buf, "0x{x:0>2}{s}", .{ b, if (bi + 1 < 32) ", " else " " }) catch unreachable;
            try zig_out.appendSlice(gpa, fmt);
        }
        var meta_buf: [128]u8 = undefined;
        const meta = std.fmt.bufPrint(&meta_buf, "}},\n        .lang_ver = 0x{x:0>8},\n        .math_mode = {d},\n        .metallib = @embedFile(\"", .{
            job.lang_ver,
            @intFromEnum(job.mode),
        }) catch unreachable;
        try zig_out.appendSlice(gpa, meta);
        try writeZigEscaped(&zig_out, gpa, job.lib_filename);
        try zig_out.appendSlice(gpa, "\"),\n    },\n");
    }
    try zig_out.appendSlice(gpa, "};\n");

    {
        var tf = try out_dir.createFile(io, ".precompiled_metallibs.zig.tmp", .{});
        defer tf.close(io);
        try tf.writeStreamingAll(io, zig_out.items);
    }
    try out_dir.rename(".precompiled_metallibs.zig.tmp", out_dir, "precompiled_metallibs.zig", io);
}
