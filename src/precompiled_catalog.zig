// SPDX-License-Identifier: Apache-2.0
//! Single owner of AOT precompiled Metal catalog registration and cataloged static/bundle
//! pipeline compilation (`#1644` PR 2, enforced by `MU-3`).
//!
//! Keeps `src/backend/metal.zig` completely free of `metal_units` and `precompiled_metallibs`
//! without altering `hal.VTable`, `QsBackendVTable`, or `QS_BACKEND_ABI_VERSION` (stays 8):
//! - Registers compatible build-time `.metallib` entries (`entry.lang_ver <= api_version`) at
//!   the active device's `api_version` through `VTable.kernelRegisterPrecompiled` (at most once
//!   per `(reg_fn, api_version)` pair, supporting both built-in Metal and dynamically loaded
//!   `libquickmetal.dylib` in one process with zero ping-pong).
//! - Performs loud AOT miss detection on compiled catalog units (`Debug`: panic; `Release`:
//!   once-logged warning + atomic `missCount()`).

const std = @import("std");
const builtin = @import("builtin");
const types = @import("types.zig");
const hal = @import("backend/backend.zig");
const device = @import("device.zig");
const metal_units = @import("metal_units");
const precompiled_metallibs = @import("precompiled_metallibs");

const Error = types.Error;
const MathMode = types.MathMode;
const Device = device.Device;
const Pipeline = device.Pipeline;
const PipelineCache = device.PipelineCache;
const KernelLanguage = hal.KernelLanguage;
const KernelBundle = hal.KernelBundle;
const FnConstants = hal.FnConstants;

pub const precompile_enabled: bool = precompiled_metallibs.precompile_enabled;

const MAX_REG_SLOTS = 8;

const RegKey = struct {
    reg_fn_addr: usize = 0,
    api_version: u32 = 0,
};

var g_reg_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_reg_slots: [MAX_REG_SLOTS]RegKey = @splat(.{});
var g_reg_count: std.atomic.Value(usize) = .init(0);
var g_reg_slots_full_logged: std.atomic.Value(u8) = .init(0);

var g_miss_count: std.atomic.Value(u64) = .init(0);
var g_miss_logged: std.atomic.Value(u8) = .init(0);

const static_unit_precompiled_shas: [metal_units.units.len]?[32]u8 = blk: {
    @setEvalBranchQuota(2_000_000);
    var out: [metal_units.units.len]?[32]u8 = @splat(null);
    if (precompiled_metallibs.precompile_enabled) {
        for (metal_units.units, 0..) |u, idx| {
            for (precompiled_metallibs.entries) |entry| {
                if (entry.metallib.len == 0) continue;
                if (std.mem.eql(u8, entry.name, u.name)) {
                    out[idx] = entry.source_sha256;
                    break;
                }
            }
        }
    }
    break :blk out;
};

/// Returns the build-time SHA-256 digest for an immutable cataloged static unit matching `source`
/// by exact `(ptr, len)` identity, or `null` for dynamic / heap-copied sources (and when
/// precompile is disabled). Zero runtime hashing and zero locks (`#1644` D3).
pub fn staticUnitSha256(source: []const u8) ?*const [32]u8 {
    if (comptime !precompiled_metallibs.precompile_enabled) return null;
    for (metal_units.units, 0..) |u, idx| {
        if (source.ptr == u.source.ptr and source.len == u.source.len) {
            if (static_unit_precompiled_shas[idx]) |*sha| return sha;
            return null;
        }
    }
    return null;
}

/// Number of AOT precompiled entries compatible with `api_version` (`entry.lang_ver <= api_version`).
pub fn expectedRegisteredCountForApiVersion(api_version: u32) usize {
    if (api_version == 0) return 0;
    var count: usize = 0;
    for (precompiled_metallibs.entries) |entry| {
        if (entry.metallib.len == 0) continue;
        if (entry.lang_ver <= api_version) count += 1;
    }
    return count;
}

/// Single registration owner shared by both host `ensureRegistered(dev)` and
/// `packages/backends/quickmetal/src/plugin.zig`'s `deviceInitDefault` wrapper (`#1644` B1).
///
/// Registers every compatible build-time `.metallib` entry (`entry.lang_ver <= api_version`)
/// relabelled to `api_version` so lookups by `resolveMetalLangVer(dev)` hit with exact
/// `(source_sha256, lang_ver, math_mode)` matching while Metal 4.0 NAX entries never register
/// on Metal 3.2 devices (`0x00030002`). Idempotent and lock-free after the first call per
/// `(vt.kernelRegisterPrecompiled, api_version)` pair.
pub fn ensureRegisteredVTable(vt: *const hal.VTable, raw_dev: *anyopaque, api_version: u32) Error!void {
    if (comptime !precompiled_metallibs.precompile_enabled) return;
    if (vt.kind != .metal) return;
    if (api_version == 0) return;
    const reg_fn = vt.kernelRegisterPrecompiled orelse return;
    const addr = @intFromPtr(reg_fn);

    const observed_n = g_reg_count.load(.acquire);
    for (g_reg_slots[0..observed_n]) |k| {
        if (k.reg_fn_addr == addr and k.api_version == api_version) return;
    }

    _ = std.c.pthread_mutex_lock(&g_reg_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_reg_mu);
    const cur_n = g_reg_count.load(.monotonic);
    for (g_reg_slots[0..cur_n]) |k| {
        if (k.reg_fn_addr == addr and k.api_version == api_version) return;
    }

    for (precompiled_metallibs.entries) |entry| {
        if (entry.metallib.len == 0) continue;
        if (entry.lang_ver > api_version) continue;
        const pe = hal.PrecompiledEntry{
            .source_sha256 = entry.source_sha256,
            .lang_ver = api_version,
            .math_mode = entry.math_mode,
        };
        try reg_fn(raw_dev, entry.metallib, &.{pe});
    }

    if (cur_n < MAX_REG_SLOTS) {
        g_reg_slots[cur_n] = .{ .reg_fn_addr = addr, .api_version = api_version };
        g_reg_count.store(cur_n + 1, .release);
    } else if (g_reg_slots_full_logged.cmpxchgStrong(0, 1, .acq_rel, .monotonic) == null) {
        std.debug.print(
            "[quicksilver] precompiled_catalog registration cache full ({d} slots); repeating idempotent registration\n",
            .{MAX_REG_SLOTS},
        );
    }
}

/// Ensures all compatible precompiled `.metallib` entries are registered on `dev`,
/// using the single latched effective Metal language version shared with `metal.zig`.
pub fn ensureRegistered(dev: Device) Error!void {
    return ensureRegisteredVTable(dev.vt, dev.raw, hal.effectiveMetalLangVer(dev.info.api_version));
}

/// Process-wide count of cataloged AOT precompiled units that fell back to runtime JIT.
pub fn missCount() u64 {
    return g_miss_count.load(.acquire);
}

/// Records a loud AOT precompile miss when a cataloged `(source, mode)` unit falls back to JIT.
/// Returns `true` iff a miss was recorded. Debug builds panic when `panic_on_miss` is true;
/// Release builds record the atomic telemetry counter and log once so serving continues.
fn checkPrecompiledHitOrMiss(
    enabled: bool,
    source: []const u8,
    mode: MathMode,
    hit: bool,
    fn_name_z: [:0]const u8,
    panic_on_miss: bool,
) bool {
    if (!enabled or hit) return false;
    if (!metal_units.expectsPrecompiled(source, mode)) return false;
    const misses = g_miss_count.fetchAdd(1, .acq_rel) + 1;
    if (panic_on_miss) {
        @panic("precompiled Metal unit missed AOT registry and fell back to JIT");
    }
    if (g_miss_logged.cmpxchgStrong(0, 1, .acq_rel, .monotonic) == null) {
        std.debug.print(
            "[quicksilver] precompiled Metal unit missed AOT registry and fell back to JIT (fn={s}, mode={s}, misses={d}); serving continues\n",
            .{ fn_name_z, mode.name(), misses },
        );
    }
    return true;
}

/// Test-only access to `checkPrecompiledHitOrMiss` for verifying miss telemetry and panic gate.
pub fn checkPrecompiledHitOrMissForTest(
    enabled: bool,
    source: []const u8,
    mode: MathMode,
    hit: bool,
    fn_name_z: [:0]const u8,
    panic_on_miss: bool,
) bool {
    comptime {
        if (!builtin.is_test) @compileError("checkPrecompiledHitOrMissForTest is test-only");
    }
    return checkPrecompiledHitOrMiss(enabled, source, mode, hit, fn_name_z, panic_on_miss);
}

/// Test-only lookup of raw build-time AOT `.metallib` bytes by shader filename (e.g. `"qs_mlx_nax_qmm.metal"`).
pub fn precompiledMetallibBytes(name: []const u8) ?[]const u8 {
    comptime {
        if (!builtin.is_test) @compileError("precompiledMetallibBytes is test-only");
    }
    if (comptime builtin.os.tag != .macos) return null;
    for (precompiled_metallibs.entries) |entry| {
        if (entry.metallib.len > 0 and std.mem.eql(u8, entry.name, name)) {
            return entry.metallib;
        }
    }
    return null;
}

/// Compile or retrieve a cached static catalog unit (zero-overhead fast path on cache hit).
pub fn compileUnit(
    cache: *PipelineCache,
    dev: Device,
    lang: KernelLanguage,
    source: []const u8,
    fn_name_z: [:0]const u8,
    math_mode: MathMode,
) Error!Pipeline {
    return compileUnitFc(cache, dev, lang, source, fn_name_z, math_mode, &.none);
}

/// Compile or retrieve a cached static catalog unit with function constants `fc`.
pub fn compileUnitFc(
    cache: *PipelineCache,
    dev: Device,
    lang: KernelLanguage,
    source: []const u8,
    fn_name_z: [:0]const u8,
    math_mode: MathMode,
    fc: *const FnConstants,
) Error!Pipeline {
    if (cache.findStaticFc(dev, lang, .{ .source = source, .name = fn_name_z, .math_mode = math_mode }, fc)) |cached| {
        return cached;
    }
    return compileUnitFcSlow(false, cache, dev, lang, source, fn_name_z, math_mode, fc);
}

/// Background pre-warm variant of `compileUnitFc` (`#1477`).
pub fn compileUnitFcBackground(
    cache: *PipelineCache,
    dev: Device,
    lang: KernelLanguage,
    source: []const u8,
    fn_name_z: [:0]const u8,
    math_mode: MathMode,
    fc: *const FnConstants,
) Error!Pipeline {
    if (cache.findStaticFc(dev, lang, .{ .source = source, .name = fn_name_z, .math_mode = math_mode }, fc)) |cached| {
        return cached;
    }
    return compileUnitFcSlow(true, cache, dev, lang, source, fn_name_z, math_mode, fc);
}

fn compileUnitFcSlow(
    comptime is_background: bool,
    cache: *PipelineCache,
    dev: Device,
    lang: KernelLanguage,
    source: []const u8,
    fn_name_z: [:0]const u8,
    math_mode: MathMode,
    fc: *const FnConstants,
) Error!Pipeline {
    const check_aot = (comptime precompiled_metallibs.precompile_enabled) and
        dev.vt.kind == .metal and lang == .msl;
    if (check_aot) {
        try ensureRegistered(dev);
    }
    const maybe_sha = if (check_aot) staticUnitSha256(source) else null;
    const prev_sha_hint = if (maybe_sha) |sha| hal.pushSourceShaHint(source, sha.*) else null;
    defer if (maybe_sha != null) hal.popSourceShaHint(prev_sha_hint);
    const rt_mark = if (check_aot) dev.markRuntimeCompiles() else undefined;
    const pso = if (comptime is_background)
        try cache.getOrCompileStaticFcBackground(dev, lang, source, fn_name_z, math_mode, fc)
    else
        try cache.getOrCompileStaticFc(dev, lang, source, fn_name_z, math_mode, fc);
    if (check_aot) _ = checkJitLog(dev, rt_mark, source, math_mode, fn_name_z, comptime builtin.mode == .debug);
    return pso;
}

/// Records a miss if `fn_name_z` was compiled at runtime since `mark`, or if the log no longer shows
/// it. The second is only possible, so it does not panic. Returns `true` iff a miss was recorded.
fn checkJitLog(
    dev: Device,
    mark: Device.RuntimeCompileMark,
    source: []const u8,
    math_mode: MathMode,
    fn_name_z: [:0]const u8,
    panic_on_miss: bool,
) bool {
    const jit_hits = dev.runtimeCompileCountForName(mark, fn_name_z) catch |err| {
        const counted = checkPrecompiledHitOrMiss(true, source, math_mode, false, fn_name_z, false);
        if (counted) std.log.warn("precompiled Metal unit '{s}': cannot tell if it was compiled at runtime ({s}); counted as a miss", .{ fn_name_z, @errorName(err) });
        return counted;
    };
    return checkPrecompiledHitOrMiss(true, source, math_mode, jit_hits == 0, fn_name_z, panic_on_miss);
}

/// Test-only access to `checkJitLog`.
pub fn checkJitLogForTest(
    dev: Device,
    mark: Device.RuntimeCompileMark,
    source: []const u8,
    math_mode: MathMode,
    fn_name_z: [:0]const u8,
    panic_on_miss: bool,
) bool {
    comptime {
        if (!builtin.is_test) @compileError("checkJitLogForTest is test-only");
    }
    return checkJitLog(dev, mark, source, math_mode, fn_name_z, panic_on_miss);
}

/// Compile or retrieve a cached catalog `KernelBundle`.
pub fn compileUnitBundle(
    cache: *PipelineCache,
    dev: Device,
    bundle: KernelBundle,
) Error!Pipeline {
    return compileUnitBundleFc(cache, dev, bundle, &.none);
}

/// Compile or retrieve a cached catalog `KernelBundle` specialized with function constants `fc`.
pub fn compileUnitBundleFc(
    cache: *PipelineCache,
    dev: Device,
    bundle: KernelBundle,
    fc: *const FnConstants,
) Error!Pipeline {
    const target = bundle.sourceFor(dev.vt.kind) orelse return Error.UnsupportedOperation;
    return compileUnitFc(cache, dev, target.lang, target.src, bundle.fn_name_z, bundle.math_mode, fc);
}

/// Background pre-warm variant of `compileUnitBundleFc` (`#1477`).
pub fn compileUnitBundleFcBackground(
    cache: *PipelineCache,
    dev: Device,
    bundle: KernelBundle,
    fc: *const FnConstants,
) Error!Pipeline {
    const target = bundle.sourceFor(dev.vt.kind) orelse return Error.UnsupportedOperation;
    return compileUnitFcBackground(cache, dev, target.lang, target.src, bundle.fn_name_z, bundle.math_mode, fc);
}
