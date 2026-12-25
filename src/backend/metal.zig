//! Apple Metal 3.2 / 4.0 (NAX MPP) implementation of the Quicksilver Backend VTable.
//! Uses explicit `extern "c"` declarations (Zig 0.17.1 compliant; zero `@cImport`).

const std = @import("std");
const builtin = @import("builtin");
const qs_image_opts = @import("qs_image_opts");
const qs_metal_c = @import("qs_metal_c");
const objc_pool = @import("objc_pool");
const qd_observe = @import("qd_observe");
const capability = @import("capability");
const types = @import("../types.zig");
const hal = @import("backend.zig");
const precompiled_metallibs = @import("precompiled_metallibs");
const math_mode_mod = @import("math_mode");
const metal_units = @import("metal_units");
const Error = types.Error;
const MathMode = types.MathMode;

const is_macos = builtin.os.tag == .macos;

// Detect a C function declared exclusively under `#ifdef QS_ENABLE_TEST_PROBES` in
// `src/c/qs_metal.h` rather than a command-line macro name so `translate-c` always emits it
// when test probes are linked.
const has_test_probes = @hasDecl(qs_metal_c, "qs_metal_set_residency_refresh_ms_override");
const QsCmdBufCompletedFn = hal.CmdCompletedFn;

const c_raw_probes = if (has_test_probes) struct {
    pub extern "c" fn qs_metal_set_residency_refresh_ms_override(ms: c_long) void;
    pub extern "c" fn qs_metal_reset_eager_imp_hits() void;
    pub extern "c" fn qs_metal_eager_imp_hits() u64;
    pub extern "c" fn qs_metal_reset_wait_stats() void;
    pub extern "c" fn qs_metal_wait_stats(
        out_spin_polls: ?*u64,
        out_spin_bounded_exits: ?*u64,
        out_blocked: ?*u64,
    ) void;
    pub extern "c" fn qs_metal_test_autorelease_cfdata(tag: u32) void;
    pub extern "c" fn qs_metal_test_unpooled_buffer_contents(buf: ?*anyopaque) ?*const anyopaque;
    pub extern "c" fn qs_metal_test_is_debug_device(dev: ?*anyopaque) c_int;
    pub extern "c" fn qs_queue_residency_stats(
        queue: ?*anyopaque,
        out_refs: ?*u32,
        out_commits: ?*u64,
        out_timer_fires: ?*u64,
        out_dirty: ?*c_int,
    ) c_int;
    pub extern "c" fn qs_queue_residency_contains(queue: ?*anyopaque, buf: ?*anyopaque) c_int;
    pub extern "c" fn qs_buffer_tracking_info(
        buf: ?*anyopaque,
        out_is_untracked: ?*c_int,
        out_has_heap: ?*c_int,
    ) c_int;
    pub extern "c" fn qs_buffer_retain_count(buf: ?*anyopaque) usize;
} else struct {};

const c_raw = struct {
    pub extern "c" fn qs_metal_last_error() ?[*:0]const u8;

    pub extern "c" fn qs_device_default() ?*anyopaque;
    pub extern "c" fn qs_device_release(dev: ?*anyopaque) void;
    pub extern "c" fn qs_metal_start_capture(dev: ?*anyopaque, path: ?[*:0]const u8) c_int;
    pub extern "c" fn qs_metal_stop_capture(dev: ?*anyopaque) void;

    pub extern "c" fn qs_queue_create(dev: ?*anyopaque, enable_residency_sets: c_int) ?*anyopaque;
    pub extern "c" fn qs_queue_release(queue: ?*anyopaque) void;
    pub extern "c" fn qs_queue_make_resident(queue: ?*anyopaque, buf: ?*anyopaque) void;
    pub extern "c" fn qs_queue_evict_resident(queue: ?*anyopaque, buf: ?*anyopaque) void;
    pub extern "c" fn qs_queue_commit_residency(queue: ?*anyopaque) void;

    pub extern "c" fn qs_buffer_alloc(dev: ?*anyopaque, length: usize) ?*anyopaque;
    pub extern "c" fn qs_buffer_wrap_nocopy(dev: ?*anyopaque, page_aligned_ptr: ?*anyopaque, page_aligned_len: usize) ?*anyopaque;
    pub extern "c" fn qs_buffer_retain(buf: ?*anyopaque) ?*anyopaque;
    pub extern "c" fn qs_buffer_release(buf: ?*anyopaque) void;
    pub extern "c" fn qs_buffer_contents(buf: ?*anyopaque) ?*anyopaque;
    pub extern "c" fn qs_buffer_length(buf: ?*anyopaque) usize;
    pub extern "c" fn qs_buffer_copy_to_host(queue: ?*anyopaque, buf: ?*anyopaque, dst: ?*anyopaque, len: usize) c_int;

    pub extern "c" fn qs_library_register_precompiled(
        source_sha256: *const [32]u8,
        lang_ver: u32,
        math_mode: c_int,
        metallib_bytes: [*]const u8,
        metallib_len: usize,
    ) c_int;
    pub extern "c" fn qs_library_precompiled_count() c_int;
    pub extern "c" fn qs_library_precompiled_loaded_count() c_int;
    pub extern "c" fn qs_library_is_precompiled(
        dev: ?*anyopaque,
        source: [*]const u8,
        source_len: usize,
        lang_ver: u32,
        math_mode: c_int,
    ) c_int;
    pub extern "c" fn qs_precompiled_lang_ver_matches(entry_lang_ver: u32, runtime_lang_ver: u32) c_int;
    pub extern "c" fn qs_library_record_precompiled_miss() u64;
    pub extern "c" fn qs_library_precompiled_miss_count() u64;
    pub extern "c" fn qs_library_runtime_compile_count() u64;
    pub extern "c" fn qs_library_runtime_compile_name(
        index: u64,
        out_total: ?*u64,
        out_buf: ?[*]u8,
        out_cap: usize,
    ) usize;

    pub extern "c" fn qs_pipeline_compile(
        dev: ?*anyopaque,
        source: [*]const u8,
        source_len: usize,
        fn_name: [*:0]const u8,
        lang_ver: u32,
        math_mode: c_int,
        mtl_math_mode: u32,
        mtl_fp_functions: u32,
        macro_mask: u32,
        constants: ?[*]const hal.FnConstant,
        n_constants: u32,
        out_max_tg_threads: ?*u32,
        out_simd_width: ?*u32,
        out_written_slots: ?*u32,
        out_has_written_slots: ?*u8,
    ) ?*anyopaque;
    pub extern "c" fn qs_pipeline_compile_with_sha(
        dev: ?*anyopaque,
        source: [*]const u8,
        source_len: usize,
        precomputed_sha256: ?*const [32]u8,
        fn_name: [*:0]const u8,
        lang_ver: u32,
        math_mode: c_int,
        mtl_math_mode: u32,
        mtl_fp_functions: u32,
        macro_mask: u32,
        constants: ?[*]const hal.FnConstant,
        n_constants: u32,
        out_max_tg_threads: ?*u32,
        out_simd_width: ?*u32,
        out_written_slots: ?*u32,
        out_has_written_slots: ?*u8,
        out_is_precompiled: ?*u8,
    ) ?*anyopaque;
    pub extern "c" fn qs_pipeline_compile_metallib(
        dev: ?*anyopaque,
        metallib_bytes: [*]const u8,
        metallib_len: usize,
        fn_name: [*:0]const u8,
        constants: ?[*]const hal.FnConstant,
        n_constants: u32,
        out_max_tg_threads: ?*u32,
        out_simd_width: ?*u32,
        out_written_slots: ?*u32,
        out_has_written_slots: ?*u8,
    ) ?*anyopaque;
    pub extern "c" fn qs_pipeline_static_tg_memory_length(pso: ?*anyopaque) u32;
    pub extern "c" fn qs_pipeline_release(pso: ?*anyopaque) void;

    pub extern "c" fn qs_shared_event_create(dev: ?*anyopaque) ?*anyopaque;
    pub extern "c" fn qs_shared_event_release(ev: ?*anyopaque) void;
    pub extern "c" fn qs_shared_event_value(ev: ?*anyopaque) u64;
    pub extern "c" fn qs_shared_event_signal_cpu(ev: ?*anyopaque, value: u64) void;

    pub extern "c" fn qs_cmdbuf_begin(queue: ?*anyopaque, unretained: c_int) ?*anyopaque;
    pub extern "c" fn qs_cmdbuf_wait_shared_event(cb: ?*anyopaque, shared_event: ?*anyopaque, value: u64) c_int;
    pub extern "c" fn qs_cmdbuf_signal_shared_event(cb: ?*anyopaque, shared_event: ?*anyopaque, value: u64) c_int;

    pub extern "c" fn qs_cmdbuf_begin_compute(cb: ?*anyopaque) ?*anyopaque;
    pub extern "c" fn qs_cmdbuf_begin_compute_concurrent(cb: ?*anyopaque) ?*anyopaque;
    pub extern "c" fn qs_encoder_set_pso(enc: ?*anyopaque, pso: ?*anyopaque) void;
    pub extern "c" fn qs_encoder_set_buffer(enc: ?*anyopaque, buf: ?*anyopaque, offset: usize, index: u32) void;
    pub extern "c" fn qs_encoder_set_buffers(enc: ?*anyopaque, bufs: ?[*]const *anyopaque, offsets: ?[*]const usize, start_index: u32, count: u32) c_int;
    pub extern "c" fn qs_encoder_set_bytes(enc: ?*anyopaque, bytes: *const anyopaque, length: usize, index: u32) void;
    pub extern "c" fn qs_encoder_set_tgmem(enc: ?*anyopaque, length: usize, index: u32) void;
    pub extern "c" fn qs_encoder_barrier_buffers(enc: ?*anyopaque) void;
    pub extern "c" fn qs_encoder_replay_batch(
        enc: ?*anyopaque,
        cmds: [*]const hal.ReplayCmd,
        n_cmds: u32,
        binds: [*]const hal.ReplayBind,
        n_binds: u32,
        bytes_pool: ?[*]const u8,
        bytes_pool_len: usize,
        patches: ?[*]const hal.ReplayPatchTensor,
        n_patches: u32,
        barrier_mode: u8,
    ) c_int;
    pub extern "c" fn qs_encoder_dispatch_threadgroups(
        enc: ?*anyopaque,
        gx: u32,
        gy: u32,
        gz: u32,
        tx: u32,
        ty: u32,
        tz: u32,
    ) void;
    pub extern "c" fn qs_encoder_dispatch_threads(
        enc: ?*anyopaque,
        gx: u32,
        gy: u32,
        gz: u32,
        tx: u32,
        ty: u32,
        tz: u32,
    ) void;
    pub extern "c" fn qs_encoder_end(enc: ?*anyopaque) void;

    pub extern "c" fn qs_metal_map_cmdbuf_status(mtl_status: c_int) c_int;
    pub extern "c" fn qs_cmdbuf_add_completed_handler(cb: ?*anyopaque, fn_ptr: QsCmdBufCompletedFn, ctx: ?*anyopaque) c_int;
    pub extern "c" fn qs_cmdbuf_commit(cb: ?*anyopaque) c_int;
    pub extern "c" fn qs_cmdbuf_wait(cb: ?*anyopaque, spin_ns: u64, out_gpu_start_s: ?*f64, out_gpu_end_s: ?*f64) c_int;
    pub extern "c" fn qs_cmdbuf_commit_and_wait(cb: ?*anyopaque, spin_ns: u64, out_gpu_start_s: ?*f64, out_gpu_end_s: ?*f64) c_int;
    pub extern "c" fn qs_cmdbuf_release(cb: ?*anyopaque) void;
};

/// Exact list of per-dispatch C entry points called without an autorelease pool (`#906`).
/// Each entry is verified zero-autorelease by the GPU runtime measurement test
/// (default and `MTL_DEBUG_LAYER=1`).
/// Note: `qs_encoder_set_bytes` (2 autoreleases on serial encoder growth) and
/// `qs_encoder_barrier_buffers` (5 autoreleases on concurrent encoder) were empirically caught
/// autoreleasing under `MTL_DEBUG_LAYER=1` and therefore route through `C.call(...)`.
const HOT = [_][]const u8{
    "qs_encoder_set_pso",
    "qs_encoder_set_buffer",
    "qs_encoder_set_buffers",
    "qs_encoder_set_tgmem",
    "qs_encoder_dispatch_threadgroups",
    "qs_encoder_dispatch_threads",
};

const C = objc_pool.Caller(c_raw, &HOT);
const CP = objc_pool.Caller(c_raw_probes, &.{});
const CP_measure = if (builtin.is_test and has_test_probes)
    objc_pool.Caller(c_raw_probes, &.{
        "qs_metal_test_autorelease_cfdata",
        "qs_metal_test_unpooled_buffer_contents",
    })
else
    struct {};
const root_C = C;
const root_CP = CP;
const root_CP_measure = CP_measure;

const test_c_export = struct {
    pub const C = root_C;
    pub const CP = root_CP;
    pub const CP_measure = root_CP_measure;
    pub const QsCmdBufCompletedFn = hal.CmdCompletedFn;
    pub const checkPrecompiledHitOrMissForTest = checkPrecompiledHitOrMiss;
    pub const bufferViewForVerify = verify_c_impl.bufferViewForVerify;
    pub const copyBufferToHostForVerify = verify_c_impl.copyBufferToHostForVerify;
};

const verify_c_impl = struct {
    /// Read-only buffer view helper for `-Dverify-readonly-inputs` (#875): returns the direct
    /// host pointer (or `null` for `MTLStorageModePrivate`) and total backing byte length.
    pub fn bufferViewForVerify(buf: *anyopaque) struct { ptr: ?[*]const u8, len: usize } {
        if (comptime !is_macos) return .{ .ptr = null, .len = 0 };
        const p = C.call(.qs_buffer_contents, .{ buf });
        const len = C.call(.qs_buffer_length, .{ buf });
        return .{
            .ptr = if (p) |raw| @ptrCast(raw) else null,
            .len = len,
        };
    }

    /// Copy a host-visible (`MTLStorageModeShared`) Metal buffer into `dst` for
    /// `-Dverify-readonly-inputs` hashing (#875). Fails closed (`Error.CommandBufferExecutionFailed`)
    /// on `MTLStorageModePrivate` buffers (`[src contents] == NULL`) rather than allocating an
    /// untracked staging `MTLBuffer` (#1028).
    pub fn copyBufferToHostForVerify(queue: *anyopaque, buf: *anyopaque, dst: []u8) Error!void {
        if (comptime !is_macos) return Error.UnsupportedOperation;
        if (dst.len == 0) return;
        const rc = C.call(.qs_buffer_copy_to_host, .{ queue, buf, dst.ptr, dst.len });
        if (rc != 0) {
            if (rc == -2) logCmdBufFailure("metal.copyBufferToHostForVerify");
            return Error.CommandBufferExecutionFailed;
        }
    }
};

/// Test-only (and `-Dverify-readonly-inputs` buffer-inspection) access to raw Metal C helpers
/// (PG-V1 / F8): non-test production callers MUST go through `hal.VTable` so host C never
/// dereferences handles created by a dynamically loaded plugin.
pub const c = if (builtin.is_test)
    test_c_export
else if (qs_image_opts.verify_readonly_inputs)
    verify_c_impl
else
    @compileError("backend.metal.c is test-only; route Metal calls through hal.VTable");

var g_precompiled_registered: std.atomic.Value(u8) = .init(0);
var g_precompiled_reg_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_precompiled_miss_logged: std.atomic.Value(u8) = .init(0);
var g_static_sha_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_static_unit_shas: [metal_units.units.len][32]u8 = undefined;
var g_static_unit_sha_ready: [metal_units.units.len]std.atomic.Value(u8) = @splat(.init(0));
// Cached host Metal language version from the first observed device. Assumes a single
// Metal device per process (Apple Silicon Macs expose one integrated GPU).
var g_metal_lang_ver: std.atomic.Value(u32) = .init(0);

// ── Temporary #528 Legacy `pub` Allow-List ─────────────────────────────────────────────────────
// No new `pub` free functions may be added here; new backend operations MUST be `hal.VTable` slots.
// PG-V2a emptied `purgeBuffer`, `deviceArchName`, `registerPrecompiledLibraries`, and `latchEagerV2`.
// ENV-D1 emptied `fenceCreate`, `fenceRelease`, `encoderWaitFence`, and `encoderUpdateFence`.
// ENV-D1b emptied `streamCreateSharingResidency`.
// PG-V2b emptied `makeBufferResident`, `evictBufferResident`, and `commitResidency`.
// #528 emptied `notifySharedEvent`.
// Temporary migration list is now empty; no legacy `pub` free functions remain.

/// Register all build-time AOT precompiled `.metallib` archives with the Metal C runtime.
/// Zero Metal API calls; safe before `MTLCreateSystemDefaultDevice()`, thread-safe, and idempotent.
fn registerPrecompiledLibraries() void {
    if (comptime !is_macos) return;
    if (g_precompiled_registered.load(.acquire) != 0) return;
    _ = std.c.pthread_mutex_lock(&g_precompiled_reg_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_precompiled_reg_mu);
    if (g_precompiled_registered.load(.monotonic) != 0) return;
    for (precompiled_metallibs.entries) |entry| {
        if (entry.metallib.len == 0) continue;
        const rc = C.call(.qs_library_register_precompiled, .{
            &entry.source_sha256,
            entry.lang_ver,
            entry.math_mode,
            entry.metallib.ptr,
            entry.metallib.len,
        });
        if (rc != 0) {
            if (comptime builtin.mode == .debug) {
                @panic("qs_library_register_precompiled failed");
            }
            std.log.err("[quicksilver] failed to register precompiled metallib '{s}' (rc={d})", .{ entry.name, rc });
        }
        // Seed the static-unit SHA cache directly from build-time precompiled digests so
        // AOT-precompiled units never hash their MSL source at runtime.
        for (metal_units.units, 0..) |u, idx| {
            if (std.mem.eql(u8, u.name, entry.name)) {
                if (g_static_unit_sha_ready[idx].load(.acquire) == 0) {
                    _ = std.c.pthread_mutex_lock(&g_static_sha_mu);
                    if (g_static_unit_sha_ready[idx].load(.monotonic) == 0) {
                        g_static_unit_shas[idx] = entry.source_sha256;
                        g_static_unit_sha_ready[idx].store(1, .release);
                    }
                    _ = std.c.pthread_mutex_unlock(&g_static_sha_mu);
                }
                break;
            }
        }
    }
    g_precompiled_registered.store(1, .release);
}

/// Returns a pointer to the cached SHA-256 digest for an immutable cataloged static unit
/// matching `source` by exact `(ptr, len)` identity (computed at most once per process, or
/// seeded at zero runtime cost from build-time `precompiled_metallibs.entries`). Returns `null`
/// for dynamic / non-cataloged sources so mutable or reused heap buffers are always hashed fresh.
fn staticUnitSha256(source: []const u8) ?*const [32]u8 {
    for (metal_units.units, 0..) |u, idx| {
        if (source.ptr == u.source.ptr and source.len == u.source.len) {
            if (g_static_unit_sha_ready[idx].load(.acquire) != 0) {
                return &g_static_unit_shas[idx];
            }
            _ = std.c.pthread_mutex_lock(&g_static_sha_mu);
            defer _ = std.c.pthread_mutex_unlock(&g_static_sha_mu);
            if (g_static_unit_sha_ready[idx].load(.monotonic) == 0) {
                g_static_unit_shas[idx] = metal_units.sourceSha256(u.source);
                g_static_unit_sha_ready[idx].store(1, .release);
            }
            return &g_static_unit_shas[idx];
        }
    }
    return null;
}

/// Test-only lookup of raw build-time AOT `.metallib` bytes by shader filename (e.g. `"qs_ops.metal"`).
pub fn precompiledMetallibBytes(name: []const u8) ?[]const u8 {
    comptime {
        if (!builtin.is_test) @compileError("precompiledMetallibBytes is test-only");
    }
    if (comptime !is_macos) return null;
    for (precompiled_metallibs.entries) |entry| {
        if (entry.metallib.len > 0 and std.mem.eql(u8, entry.name, name)) {
            return entry.metallib;
        }
    }
    return null;
}

/// Pure derivation of Metal `DeviceInfo` from a single `qd_observe.QdObservation` via `capability.zig`.
/// Delegates to `hal.DeviceInfo.fromMetalObservation` (single owner shared with `registry.zig`).
pub fn deviceInfoFromObservation(obs: qd_observe.QdObservation) hal.DeviceInfo {
    return hal.DeviceInfo.fromMetalObservation(obs);
}

/// Test builds only: `QS_TEST_HIDE_NAX=1` hides NAX, so a Mac that has it also runs the paths of one that has not. Null: not a valid value.
pub fn naxHiddenForTest() ?bool {
    comptime {
        if (!builtin.is_test) @compileError("naxHiddenForTest is test-only");
    }
    const raw = if (std.c.getenv("QS_TEST_HIDE_NAX")) |p| std.mem.span(p) else "";
    if (raw.len == 0 or std.mem.eql(u8, raw, "0")) return false;
    return if (std.mem.eql(u8, raw, "1")) true else null;
}

/// The observation that `DeviceInfo` comes from.
fn observeForInfo(dev: *anyopaque) ?qd_observe.QdObservation {
    var obs = qd_observe.observeDevice(dev) orelse return null;
    if (comptime builtin.is_test) {
        // The state of a macOS before 26.2, on which the same chip has no NAX.
        if (naxHiddenForTest() orelse return null) obs.os_at_least_macos_26_2 = 0;
    }
    return obs;
}

fn resolveMetalLangVer(dev: *anyopaque) Error!u32 {
    const cached = g_metal_lang_ver.load(.acquire);
    if (cached != 0) return cached;
    const obs = qd_observe.observeDevice(dev) orelse return Error.DeviceInfoFailed;
    const lang_ver = capability.metalLanguageVersion(obs);
    g_metal_lang_ver.store(lang_ver, .release);
    return lang_ver;
}

fn deviceInitDefault(cfg: hal.BackendConfig, out_info: *hal.DeviceInfo) Error!*anyopaque {
    try hal.validateBackendConfig(cfg);

    const raw = C.call(.qs_device_default, .{}) orelse return Error.NoMetalDevice;
    const obs = observeForInfo(raw) orelse {
        C.call(.qs_device_release, .{ raw });
        return Error.DeviceInfoFailed;
    };
    const info = deviceInfoFromObservation(obs);
    const effective_lang_ver = if (cfg.metal_language_version != 0) cfg.metal_language_version else info.api_version;
    g_metal_lang_ver.store(effective_lang_ver, .release);
    out_info.* = info;
    return raw;
}

fn deviceRelease(dev: *anyopaque) void {
    C.call(.qs_device_release, .{ dev });
}

fn streamCreateWith(
    comptime create_fn: fn (?*anyopaque, c_int) ?*anyopaque,
    comptime observe_fn: fn (*anyopaque) ?qd_observe.QdObservation,
    dev: *anyopaque,
) Error!*anyopaque {
    // Single owner of Metal residency-set capability: `quickdevice` (`qd_observe.m`).
    // Never call `newResidencySetWithDescriptor:` on devices where `quickdevice` reports
    // `supports_residency_sets == 0` (e.g. paravirtual VMs without Metal3), which aborts
    // under `MTL_DEBUG_LAYER=1 MTL_DEBUG_LAYER_ERROR_MODE=assert`.
    const enable_residency: c_int = if (observe_fn(dev)) |obs|
        (if (obs.supports_residency_sets != 0) 1 else 0)
    else
        0;
    return create_fn(dev, enable_residency) orelse Error.QueueCreateFailed;
}

fn callQueueCreate(dev: ?*anyopaque, enable_residency_sets: c_int) ?*anyopaque {
    return C.call(.qs_queue_create, .{ dev, enable_residency_sets });
}

fn streamCreate(dev: *anyopaque) Error!*anyopaque {
    if (comptime !is_macos) return Error.QueueCreateFailed;
    return streamCreateWith(callQueueCreate, qd_observe.observeDevice, dev);
}

fn deviceArchName(dev_raw: *anyopaque, out: []u8) []const u8 {
    if (out.len == 0) return "";
    if (comptime is_macos) {
        const obs = qd_observe.observeDevice(dev_raw) orelse return "";
        const arch = obs.archNameSlice();
        const len: usize = @min(arch.len, out.len);
        @memcpy(out[0..len], arch[0..len]);
        return out[0..len];
    }
    return "";
}

fn captureStart(dev_raw: *anyopaque, path: [:0]const u8) Error!void {
    if (comptime !is_macos) return Error.UnsupportedOperation;
    if (C.call(.qs_metal_start_capture, .{ dev_raw, path.ptr }) != 0) {
        return Error.CaptureStartFailed;
    }
}

fn captureStop(dev_raw: *anyopaque) void {
    if (comptime is_macos) {
        C.call(.qs_metal_stop_capture, .{dev_raw});
    }
}

fn makeBufferResident(stream_raw: *anyopaque, buf_raw: *anyopaque) void {
    if (comptime is_macos) {
        C.call(.qs_queue_make_resident, .{ stream_raw, buf_raw });
    }
}

fn evictBufferResident(stream_raw: *anyopaque, buf_raw: *anyopaque) void {
    if (comptime is_macos) {
        C.call(.qs_queue_evict_resident, .{ stream_raw, buf_raw });
    }
}

fn commitResidency(stream_raw: *anyopaque) void {
    if (comptime is_macos) {
        C.call(.qs_queue_commit_residency, .{ stream_raw });
    }
}

pub const ResidencyStats = struct {
    refs: u32 = 0,
    commits: u64 = 0,
    timer_fires: u64 = 0,
    dirty: bool = false,
};

pub fn setResidencyRefreshMsOverrideForTest(ms: ?u32) void {
    comptime {
        if (!builtin.is_test) @compileError("setResidencyRefreshMsOverrideForTest is test-only");
    }
    if (hal.registry.isDynamicallyLoaded(.metal)) return;
    if (comptime is_macos and has_test_probes) {
        CP.call(.qs_metal_set_residency_refresh_ms_override, .{ if (ms) |v| @as(c_long, @intCast(v)) else -1 });
    }
}

pub fn supportsResidencySetsForTest(dev_raw: *anyopaque) bool {
    comptime {
        if (!builtin.is_test) @compileError("supportsResidencySetsForTest is test-only");
    }
    if (hal.registry.isDynamicallyLoaded(.metal)) return false;
    if (comptime is_macos and has_test_probes) {
        const obs = qd_observe.observeDevice(dev_raw) orelse return false;
        return obs.supports_residency_sets != 0;
    }
    return false;
}

pub fn residencyStatsForTest(stream_raw: *anyopaque) ?ResidencyStats {
    comptime {
        if (!builtin.is_test) @compileError("residencyStatsForTest is test-only");
    }
    if (hal.registry.isDynamicallyLoaded(.metal)) return null;
    if (comptime is_macos and has_test_probes) {
        var refs: u32 = 0;
        var commits: u64 = 0;
        var timer_fires: u64 = 0;
        var dirty: c_int = 0;
        if (CP.call(.qs_queue_residency_stats, .{ stream_raw, &refs, &commits, &timer_fires, &dirty }) != 0) return null;
        return .{
            .refs = refs,
            .commits = commits,
            .timer_fires = timer_fires,
            .dirty = dirty != 0,
        };
    }
    return null;
}

pub fn residencyContainsForTest(stream_raw: *anyopaque, buf_raw: *anyopaque) ?bool {
    comptime {
        if (!builtin.is_test) @compileError("residencyContainsForTest is test-only");
    }
    if (hal.registry.isDynamicallyLoaded(.metal)) return null;
    if (comptime is_macos and has_test_probes) {
        const rc = CP.call(.qs_queue_residency_contains, .{ stream_raw, buf_raw });
        if (rc < 0) return null;
        return rc != 0;
    }
    return null;
}

pub fn bufferTrackingInfoForTest(buf_raw: *anyopaque) ?struct { is_untracked: bool, has_heap: bool, retain_count: usize } {
    comptime {
        if (!builtin.is_test) @compileError("bufferTrackingInfoForTest is test-only");
    }
    if (hal.registry.isDynamicallyLoaded(.metal)) return null;
    if (comptime is_macos and has_test_probes) {
        var untracked: c_int = 0;
        var has_heap: c_int = 0;
        if (CP.call(.qs_buffer_tracking_info, .{ buf_raw, &untracked, &has_heap }) != 0) return null;
        return .{
            .is_untracked = untracked != 0,
            .has_heap = has_heap != 0,
            .retain_count = CP.call(.qs_buffer_retain_count, .{ buf_raw }),
        };
    }
    return null;
}

pub const WaitStats = struct {
    spin_polls: u64 = 0,
    spin_bounded_exits: u64 = 0,
    blocked: u64 = 0,
};

pub fn resetEagerImpHitsForTest() void {
    comptime {
        if (!builtin.is_test) @compileError("resetEagerImpHitsForTest is test-only");
    }
    if (hal.registry.isDynamicallyLoaded(.metal)) return;
    if (comptime is_macos and has_test_probes) {
        CP.call(.qs_metal_reset_eager_imp_hits, .{});
    }
}

pub fn eagerImpHitsForTest() ?u64 {
    comptime {
        if (!builtin.is_test) @compileError("eagerImpHitsForTest is test-only");
    }
    if (hal.registry.isDynamicallyLoaded(.metal)) return null;
    if (comptime is_macos and has_test_probes) {
        return CP.call(.qs_metal_eager_imp_hits, .{});
    }
    return null;
}

pub fn resetWaitStatsForTest() void {
    comptime {
        if (!builtin.is_test) @compileError("resetWaitStatsForTest is test-only");
    }
    if (hal.registry.isDynamicallyLoaded(.metal)) return;
    if (comptime is_macos and has_test_probes) {
        CP.call(.qs_metal_reset_wait_stats, .{});
    }
}

pub fn waitStatsForTest() ?WaitStats {
    comptime {
        if (!builtin.is_test) @compileError("waitStatsForTest is test-only");
    }
    if (hal.registry.isDynamicallyLoaded(.metal)) return null;
    if (comptime is_macos and has_test_probes) {
        var polls: u64 = 0;
        var bounded_exits: u64 = 0;
        var blocked: u64 = 0;
        CP.call(.qs_metal_wait_stats, .{ &polls, &bounded_exits, &blocked });
        return .{
            .spin_polls = polls,
            .spin_bounded_exits = bounded_exits,
            .blocked = blocked,
        };
    }
    return null;
}

fn streamRelease(stream: *anyopaque) void {
    C.call(.qs_queue_release, .{ stream });
}

fn bufferAlloc(dev: *anyopaque, len: usize, domain: hal.MemoryDomain) Error!hal.RawBuffer {
    _ = domain;
    const actual_len = if (len == 0) types.MIN_METAL_BUFFER_LEN else len;
    const raw = C.call(.qs_buffer_alloc, .{ dev, actual_len }) orelse return Error.BufferAllocFailed;
    const contents = C.call(.qs_buffer_contents, .{ raw }) orelse {
        C.call(.qs_buffer_release, .{ raw });
        return Error.BufferAllocFailed;
    };
    return .{
        .raw = raw,
        .host_ptr = @ptrCast(contents),
        .len = C.call(.qs_buffer_length, .{ raw }),
        .domain = .unified_shared,
    };
}

fn bufferWrapHostNoCopy(dev: *anyopaque, aligned_ptr: *anyopaque, aligned_len: usize) Error!*anyopaque {
    return C.call(.qs_buffer_wrap_nocopy, .{ dev, aligned_ptr, aligned_len }) orelse Error.BufferWrapFailed;
}

fn bufferRetain(buf: *anyopaque) ?*anyopaque {
    return C.call(.qs_buffer_retain, .{ buf });
}

fn bufferRelease(buf: *anyopaque) void {
    C.call(.qs_buffer_release, .{ buf });
}

fn copyH2D(_: *anyopaque, _: *anyopaque, dst_host_ptr: ?[*]u8, dst_len: usize, dst_off: usize, src: []const u8) Error!void {
    if (src.len == 0) {
        if (dst_off > dst_len) return Error.InvalidShape;
        return;
    }
    const dst_ptr = dst_host_ptr orelse return Error.BufferAllocFailed;
    if (dst_off > dst_len or src.len > dst_len - dst_off) return Error.InvalidShape;
    @memcpy(dst_ptr[dst_off .. dst_off + src.len], src);
}

fn copyD2H(_: *anyopaque, dst: []u8, _: *anyopaque, src_host_ptr: ?[*]const u8, src_len: usize, src_off: usize) Error!void {
    if (dst.len == 0) {
        if (src_off > src_len) return Error.InvalidShape;
        return;
    }
    const src_ptr = src_host_ptr orelse return Error.BufferAllocFailed;
    if (src_off > src_len or dst.len > src_len - src_off) return Error.InvalidShape;
    @memcpy(dst, src_ptr[src_off .. src_off + dst.len]);
}

/// Records a loud AOT precompile miss when a cataloged `(source, mode)` unit falls back to JIT.
/// Returns `true` iff a miss was recorded. Debug builds panic when `panic_on_miss` is true;
/// Release builds record the telemetry counter and log once so serving continues.
fn checkPrecompiledHitOrMiss(
    precompile_enabled: bool,
    source: []const u8,
    mu_mode: metal_units.MathMode,
    hit: bool,
    fn_name_z: [:0]const u8,
    panic_on_miss: bool,
) bool {
    if (!precompile_enabled or hit) return false;
    if (!metal_units.expectsPrecompiled(source, mu_mode)) return false;
    const misses = C.call(.qs_library_record_precompiled_miss, .{});
    if (panic_on_miss) {
        @panic("precompiled Metal unit missed AOT registry and fell back to JIT");
    }
    if (g_precompiled_miss_logged.cmpxchgStrong(0, 1, .acq_rel, .monotonic) == null) {
        std.debug.print(
            "[quicksilver] precompiled Metal unit missed AOT registry and fell back to JIT (fn={s}, mode={s}, misses={d}); serving continues\n",
            .{ fn_name_z, mu_mode.name(), misses },
        );
    }
    return true;
}

fn compileMslResolved(
    comptime compile_fn: anytype,
    dev: *anyopaque,
    source: []const u8,
    fn_name_z: [:0]const u8,
    resolved: ResolvedSourceLangVer,
    math_mode: MathMode,
    constants: []const hal.FnConstant,
    out_max_tg: *u32,
    out_simd_w: *u32,
    out_written_slots: *u32,
    out_has_written_slots: *u8,
) ?*anyopaque {
    const co = math_mode_mod.metalCompileOptions(math_mode, resolved.metal_std);
    const cs_ptr: ?[*]const hal.FnConstant = if (constants.len == 0) null else constants.ptr;
    return compile_fn(
        dev,
        source.ptr,
        source.len,
        fn_name_z.ptr,
        resolved.lang_ver,
        @intFromEnum(math_mode),
        @intFromEnum(co.metal_api_math_mode),
        @intFromEnum(co.metal_fp_functions),
        co.macro_mask,
        cs_ptr,
        @intCast(constants.len),
        out_max_tg,
        out_simd_w,
        out_written_slots,
        out_has_written_slots,
    );
}

const ResolvedSourceLangVer = struct { lang_ver: u32, metal_std: metal_units.MetalStd };

fn resolveSourceLangVer(dev: *anyopaque, source: []const u8) Error!ResolvedSourceLangVer {
    if (metal_units.declaredMetalStd(source)) |ms| {
        return .{ .lang_ver = ms.langVer(), .metal_std = ms };
    }
    return .{ .lang_ver = try resolveMetalLangVer(dev), .metal_std = .metal3_2 };
}

fn compileMslWith(
    comptime compile_fn: anytype,
    dev: *anyopaque,
    source: []const u8,
    fn_name_z: [:0]const u8,
    math_mode: MathMode,
    constants: []const hal.FnConstant,
    out_max_tg: *u32,
    out_simd_w: *u32,
    out_written_slots: *u32,
    out_has_written_slots: *u8,
) Error!?*anyopaque {
    registerPrecompiledLibraries();
    const resolved = try resolveSourceLangVer(dev, source);
    return compileMslResolved(
        compile_fn,
        dev,
        source,
        fn_name_z,
        resolved,
        math_mode,
        constants,
        out_max_tg,
        out_simd_w,
        out_written_slots,
        out_has_written_slots,
    );
}

fn compileWithConstants(
    dev: *anyopaque,
    lang: hal.KernelLanguage,
    source: []const u8,
    fn_name_z: [:0]const u8,
    math_mode: MathMode,
    fc: *const hal.FnConstants,
) Error!hal.CompiledKernel {
    const constants = fc.slice();
    const cs_ptr: ?[*]const hal.FnConstant = if (constants.len == 0) null else constants.ptr;
    var max_tg: u32 = 0;
    var simd_w: u32 = 0;
    var written_slots: u32 = 0;
    var has_written_slots: u8 = 0;
    const pso = switch (lang) {
        .msl => blk: {
            registerPrecompiledLibraries();
            const resolved = try resolveSourceLangVer(dev, source);
            const co = math_mode_mod.metalCompileOptions(math_mode, resolved.metal_std);
            const static_sha = staticUnitSha256(source);
            var is_precompiled: u8 = 0;
            const compiled = C.call(.qs_pipeline_compile_with_sha, .{
                dev,
                source.ptr,
                source.len,
                static_sha,
                fn_name_z.ptr,
                resolved.lang_ver,
                @intFromEnum(math_mode),
                @intFromEnum(co.metal_api_math_mode),
                @intFromEnum(co.metal_fp_functions),
                co.macro_mask,
                cs_ptr,
                @as(u32, @intCast(constants.len)),
                &max_tg,
                &simd_w,
                &written_slots,
                &has_written_slots,
                &is_precompiled,
            });
            if (compiled != null and comptime precompiled_metallibs.precompile_enabled) {
                _ = checkPrecompiledHitOrMiss(true, source, math_mode, is_precompiled == 1, fn_name_z, comptime builtin.mode == .debug);
            }
            break :blk compiled;
        },
        .metallib => blk: {
            if (math_mode.forbidsPrebuilt()) return Error.PipelineCompileFailed;
            break :blk C.call(.qs_pipeline_compile_metallib, .{
                dev,
                source.ptr,
                source.len,
                fn_name_z.ptr,
                cs_ptr,
                @as(u32, @intCast(constants.len)),
                &max_tg,
                &simd_w,
                &written_slots,
                &has_written_slots,
            });
        },
        else => return Error.UnsupportedOperation,
    } orelse return Error.PipelineCompileFailed;
    const static_tg_bytes = C.call(.qs_pipeline_static_tg_memory_length, .{ pso });
    return .{
        .raw = pso,
        .max_threads_per_block = max_tg,
        .warp_size = simd_w,
        .static_tg_memory_bytes = static_tg_bytes,
        .written_slots = if (has_written_slots != 0) written_slots else null,
    };
}

fn kernelCompile(
    dev: *anyopaque,
    lang: hal.KernelLanguage,
    source: []const u8,
    fn_name_z: [:0]const u8,
    math_mode: MathMode,
) Error!hal.CompiledKernel {
    return compileWithConstants(dev, lang, source, fn_name_z, math_mode, &.none);
}

fn kernelCompileFc(
    dev: *anyopaque,
    lang: hal.KernelLanguage,
    source: []const u8,
    fn_name_z: [:0]const u8,
    math_mode: MathMode,
    fc: *const hal.FnConstants,
) Error!hal.CompiledKernel {
    return compileWithConstants(dev, lang, source, fn_name_z, math_mode, fc);
}

fn kernelRegisterPrecompiled(
    _: *anyopaque,
    bytes: []const u8,
    entries: []const hal.PrecompiledEntry,
) Error!void {
    if (comptime !is_macos) return Error.UnsupportedOperation;
    if (bytes.len == 0) return Error.PipelineCompileFailed;
    for (entries) |entry| {
        if (entry.lang_ver == 0) return Error.PipelineCompileFailed;
        if (MathMode.fromInt(entry.math_mode) == null) return Error.PipelineCompileFailed;
    }
    registerPrecompiledLibraries();
    for (entries) |entry| {
        const rc = C.call(.qs_library_register_precompiled, .{
            &entry.source_sha256,
            entry.lang_ver,
            entry.math_mode,
            bytes.ptr,
            bytes.len,
        });
        if (rc != 0) return Error.PipelineCompileFailed;
    }
}

fn kernelRuntimeCompileEntry(
    _: *anyopaque,
    index: u64,
    out_total: *u64,
    out_name: []u8,
) []const u8 {
    if (comptime !is_macos) {
        out_total.* = 0;
        return "";
    }
    var total: u64 = 0;
    const ptr: ?[*]u8 = if (out_name.len == 0) null else out_name.ptr;
    const n = C.call(.qs_library_runtime_compile_name, .{ index, &total, ptr, out_name.len });
    out_total.* = total;
    if (n == 0 or out_name.len == 0) return "";
    const clamped = @min(n, out_name.len - 1);
    return out_name[0..clamped];
}

fn kernelRelease(kernel: *anyopaque) void {
    C.call(.qs_pipeline_release, .{ kernel });
}

fn eventCreate(dev: *anyopaque) Error!*anyopaque {
    return C.call(.qs_shared_event_create, .{ dev }) orelse Error.SharedEventCreateFailed;
}

fn eventRelease(ev: *anyopaque) void {
    C.call(.qs_shared_event_release, .{ ev });
}

fn eventValue(ev: *anyopaque) u64 {
    return C.call(.qs_shared_event_value, .{ ev });
}

fn eventSignalCpu(ev: *anyopaque, value: u64) void {
    C.call(.qs_shared_event_signal_cpu, .{ ev, value });
}

fn cmdBegin(stream: *anyopaque, unretained: bool) Error!*anyopaque {
    return C.call(.qs_cmdbuf_begin, .{ stream, if (unretained) @as(c_int, 1) else @as(c_int, 0) }) orelse Error.CommandBufferBeginFailed;
}

fn cmdWaitEvent(cmd: *anyopaque, ev: *anyopaque, value: u64) Error!void {
    if (C.call(.qs_cmdbuf_wait_shared_event, .{ cmd, ev, value }) != 0) return Error.SharedEventOpFailed;
}

fn cmdSignalEvent(cmd: *anyopaque, ev: *anyopaque, value: u64) Error!void {
    if (C.call(.qs_cmdbuf_signal_shared_event, .{ cmd, ev, value }) != 0) return Error.SharedEventOpFailed;
}

fn cmdBeginCompute(cmd: *anyopaque) Error!*anyopaque {
    return C.call(.qs_cmdbuf_begin_compute, .{ cmd }) orelse Error.EncoderBeginFailed;
}

fn cmdBeginComputeConcurrent(cmd: *anyopaque) Error!*anyopaque {
    return C.call(.qs_cmdbuf_begin_compute_concurrent, .{ cmd }) orelse Error.EncoderBeginFailed;
}

fn encSetKernel(enc: *anyopaque, kernel: *anyopaque) void {
    C.hot(.qs_encoder_set_pso, .{ enc, kernel });
}

fn encSetBuffer(enc: *anyopaque, buf: *anyopaque, offset: usize, slot: u32) void {
    C.hot(.qs_encoder_set_buffer, .{ enc, buf, offset, slot });
}

pub fn comptimeAssertSameLayout(comptime ZigT: type, comptime CT: type) void {
    comptime {
        if (@sizeOf(ZigT) != @sizeOf(CT)) {
            @compileError("size mismatch between " ++ @typeName(ZigT) ++ " and " ++ @typeName(CT));
        }
        if (@alignOf(ZigT) != @alignOf(CT)) {
            @compileError("align mismatch between " ++ @typeName(ZigT) ++ " and " ++ @typeName(CT));
        }
        const z_fields = @typeInfo(ZigT).@"struct".field_names;
        const c_fields = @typeInfo(CT).@"struct".field_names;
        if (z_fields.len != c_fields.len) {
            @compileError("field count mismatch between " ++ @typeName(ZigT) ++ " and " ++ @typeName(CT));
        }
        for (z_fields) |fname| {
            if (!@hasField(CT, fname)) {
                @compileError("missing field '" ++ fname ++ "' in " ++ @typeName(CT));
            }
            if (@offsetOf(ZigT, fname) != @offsetOf(CT, fname)) {
                @compileError("offset mismatch on field '" ++ fname ++ "' between " ++ @typeName(ZigT) ++ " and " ++ @typeName(CT));
            }
            if (@sizeOf(@FieldType(ZigT, fname)) != @sizeOf(@FieldType(CT, fname))) {
                @compileError("field size mismatch on '" ++ fname ++ "' between " ++ @typeName(ZigT) ++ " and " ++ @typeName(CT));
            }
            if (@alignOf(@FieldType(ZigT, fname)) != @alignOf(@FieldType(CT, fname))) {
                @compileError("field align mismatch on '" ++ fname ++ "' between " ++ @typeName(ZigT) ++ " and " ++ @typeName(CT));
            }
        }
    }
}

comptime {
    @setEvalBranchQuota(100_000);
    comptimeAssertSameLayout(hal.ReplayCmd, qs_metal_c.QsMetalReplayCmd);
    comptimeAssertSameLayout(hal.ReplayBind, qs_metal_c.QsMetalReplayBind);
    comptimeAssertSameLayout(hal.ReplayPatchTensor, qs_metal_c.QsMetalPatchTensor);

    if (qs_metal_c.QS_METAL_RC_OK != qs_metal_c.QS_BACKEND_RC_OK or
        qs_metal_c.QS_METAL_RC_BAD_ARG != qs_metal_c.QS_BACKEND_RC_BAD_ARG or
        qs_metal_c.QS_METAL_RC_SLOT_OVERFLOW != qs_metal_c.QS_BACKEND_RC_SLOT_OVERFLOW or
        qs_metal_c.QS_METAL_RC_BAD_SHAPE != qs_metal_c.QS_BACKEND_RC_BAD_SHAPE)
    {
        @compileError("QsMetalReplayRc mismatch with QsBackendReplayRc");
    }
    if (types.MAX_METAL_BUFFERS != qs_metal_c.QS_METAL_MAX_BUFFERS or
        types.MIN_METAL_BUFFER_LEN != qs_metal_c.QS_METAL_MIN_BUFFER_LEN or
        types.MAX_INLINE_BYTES != qs_metal_c.QS_METAL_MAX_INLINE_BYTES)
    {
        @compileError("types.MAX_METAL_BUFFERS / MIN_METAL_BUFFER_LEN / MAX_INLINE_BYTES mismatch with qs_metal.h");
    }
    if (qs_metal_c.QS_METAL_BARRIER_SCHEDULED != qs_metal_c.QS_BACKEND_BARRIER_SCHEDULED or
        qs_metal_c.QS_METAL_BARRIER_NONE != qs_metal_c.QS_BACKEND_BARRIER_NONE or
        qs_metal_c.QS_METAL_BARRIER_ALL != qs_metal_c.QS_BACKEND_BARRIER_ALL)
    {
        @compileError("QsMetalBarrierMode mismatch with QsBackendBarrierMode");
    }
    if (qs_metal_c.QS_MATH_FAST != @intFromEnum(types.MathMode.fast) or
        qs_metal_c.QS_MATH_PRECISE != @intFromEnum(types.MathMode.precise) or
        qs_metal_c.QS_MATH_MLX_SAFE != @intFromEnum(types.MathMode.mlx_safe) or
        qs_metal_c.QS_MATH_MLX_STOCK != @intFromEnum(types.MathMode.mlx_stock) or
        qs_metal_c.QS_MATH_FAST != @intFromEnum(math_mode_mod.MathMode.fast) or
        qs_metal_c.QS_MATH_PRECISE != @intFromEnum(math_mode_mod.MathMode.precise) or
        qs_metal_c.QS_MATH_MLX_SAFE != @intFromEnum(math_mode_mod.MathMode.mlx_safe) or
        qs_metal_c.QS_MATH_MLX_STOCK != @intFromEnum(math_mode_mod.MathMode.mlx_stock))
    {
        @compileError("QS_MATH_* mismatch with types.MathMode / math_mode.MathMode");
    }
    if (qs_metal_c.QS_MTL_MATH_MODE_SAFE != @intFromEnum(math_mode_mod.MetalApiMathMode.safe) or
        qs_metal_c.QS_MTL_MATH_MODE_FAST != @intFromEnum(math_mode_mod.MetalApiMathMode.fast))
    {
        @compileError("QS_MTL_MATH_MODE_* mismatch with math_mode.MetalApiMathMode");
    }
    if (qs_metal_c.QS_MTL_FP_FUNCTIONS_FAST != @intFromEnum(math_mode_mod.MetalFpFunctions.fast) or
        qs_metal_c.QS_MTL_FP_FUNCTIONS_PRECISE != @intFromEnum(math_mode_mod.MetalFpFunctions.precise))
    {
        @compileError("QS_MTL_FP_FUNCTIONS_* mismatch with math_mode.MetalFpFunctions");
    }
    if (qs_metal_c.QS_MACRO_REQUIRE_PRECISE != math_mode_mod.MACRO_REQUIRE_PRECISE or
        qs_metal_c.QS_MACRO_FP_CONTRACT_ON != math_mode_mod.MACRO_FP_CONTRACT_ON or
        qs_metal_c.QS_MACRO_FAST_MATH != math_mode_mod.MACRO_FAST_MATH)
    {
        @compileError("QS_MACRO_* mismatch with math_mode.MACRO_*");
    }

    for (@typeInfo(qs_metal_c).@"struct".decl_names) |dname| {
        if (std.mem.startsWith(u8, dname, "QS_MTL_MATH_MODE_")) {
            const known = std.mem.eql(u8, dname, "QS_MTL_MATH_MODE_SAFE") or
                std.mem.eql(u8, dname, "QS_MTL_MATH_MODE_FAST");
            if (!known) @compileError("unmapped QS_MTL_MATH_MODE_* enumerator in qs_metal.h: " ++ dname);
        }
        if (std.mem.startsWith(u8, dname, "QS_MTL_FP_FUNCTIONS_")) {
            const known = std.mem.eql(u8, dname, "QS_MTL_FP_FUNCTIONS_FAST") or
                std.mem.eql(u8, dname, "QS_MTL_FP_FUNCTIONS_PRECISE");
            if (!known) @compileError("unmapped QS_MTL_FP_FUNCTIONS_* enumerator in qs_metal.h: " ++ dname);
        }
        if (std.mem.startsWith(u8, dname, "QS_MACRO_")) {
            const known = std.mem.eql(u8, dname, "QS_MACRO_REQUIRE_PRECISE") or
                std.mem.eql(u8, dname, "QS_MACRO_FP_CONTRACT_ON") or
                std.mem.eql(u8, dname, "QS_MACRO_FAST_MATH");
            if (!known) @compileError("unmapped QS_MACRO_* enumerator in qs_metal.h: " ++ dname);
        }
        if (std.mem.startsWith(u8, dname, "QS_MATH_")) {
            const known = std.mem.eql(u8, dname, "QS_MATH_FAST") or
                std.mem.eql(u8, dname, "QS_MATH_PRECISE") or
                std.mem.eql(u8, dname, "QS_MATH_MLX_SAFE") or
                std.mem.eql(u8, dname, "QS_MATH_MLX_STOCK");
            if (!known) @compileError("unmapped QS_MATH_* enumerator in qs_metal.h: " ++ dname);
        }
        if (std.mem.startsWith(u8, dname, "QS_METAL_RC_")) {
            const known = std.mem.eql(u8, dname, "QS_METAL_RC_OK") or
                std.mem.eql(u8, dname, "QS_METAL_RC_BAD_ARG") or
                std.mem.eql(u8, dname, "QS_METAL_RC_SLOT_OVERFLOW") or
                std.mem.eql(u8, dname, "QS_METAL_RC_BAD_SHAPE");
            if (!known) @compileError("unmapped QsMetalReplayRc enumerator in qs_metal.h: " ++ dname);
        }
        if (std.mem.startsWith(u8, dname, "QS_METAL_BARRIER_")) {
            const known = std.mem.eql(u8, dname, "QS_METAL_BARRIER_SCHEDULED") or
                std.mem.eql(u8, dname, "QS_METAL_BARRIER_NONE") or
                std.mem.eql(u8, dname, "QS_METAL_BARRIER_ALL");
            if (!known) @compileError("unmapped QsMetalBarrierMode enumerator in qs_metal.h: " ++ dname);
        }
    }
}

fn mapMetalReplayRc(rc: c_int) Error!void {
    return switch (rc) {
        qs_metal_c.QS_METAL_RC_OK => {},
        qs_metal_c.QS_METAL_RC_SLOT_OVERFLOW => Error.BufferSlotOverflow,
        qs_metal_c.QS_METAL_RC_BAD_SHAPE => Error.InvalidShape,
        qs_metal_c.QS_METAL_RC_BAD_ARG => Error.EncoderBeginFailed,
        else => Error.EncoderBeginFailed,
    };
}

fn encSetBuffers(enc: *anyopaque, bufs: [*]const *anyopaque, offsets: [*]const usize, start_slot: u32, count: u32) Error!void {
    return mapMetalReplayRc(C.hot(.qs_encoder_set_buffers, .{ enc, bufs, offsets, start_slot, count }));
}

fn encReplayBatch(
    enc: *anyopaque,
    cmds: [*]const hal.ReplayCmd,
    n_cmds: u32,
    binds: [*]const hal.ReplayBind,
    n_binds: u32,
    bytes_pool: ?[*]const u8,
    bytes_pool_len: usize,
    patches: ?[*]const hal.ReplayPatchTensor,
    n_patches: u32,
    barrier_mode: u8,
) Error!void {
    const rc = C.call(.qs_encoder_replay_batch, .{
        enc,
        cmds,
        n_cmds,
        binds,
        n_binds,
        bytes_pool,
        bytes_pool_len,
        patches,
        n_patches,
        barrier_mode,
    });
    return mapMetalReplayRc(rc);
}

fn encSetBytes(enc: *anyopaque, ptr: *const anyopaque, len: usize, slot: u32) void {
    C.call(.qs_encoder_set_bytes, .{ enc, ptr, len, slot });
}

fn encSetSharedMem(enc: *anyopaque, len: usize, slot: u32) void {
    C.hot(.qs_encoder_set_tgmem, .{ enc, len, slot });
}

fn encBarrier(enc: *anyopaque) void {
    C.call(.qs_encoder_barrier_buffers, .{ enc });
}

fn encLaunchBlocks(enc: *anyopaque, grid: [3]u32, block: [3]u32) void {
    C.hot(.qs_encoder_dispatch_threadgroups, .{ enc, grid[0], grid[1], grid[2], block[0], block[1], block[2] });
}

fn encLaunchThreads(enc: *anyopaque, grid: [3]u32, block: [3]u32) void {
    C.hot(.qs_encoder_dispatch_threads, .{ enc, grid[0], grid[1], grid[2], block[0], block[1], block[2] });
}

fn encEnd(enc: *anyopaque) void {
    C.call(.qs_encoder_end, .{ enc });
}

fn cmdAddCompletedHandler(cmd: *anyopaque, fn_ptr: hal.CmdCompletedFn, ctx: ?*anyopaque) Error!void {
    if (C.call(.qs_cmdbuf_add_completed_handler, .{ cmd, fn_ptr, ctx }) != 0) return Error.CommandBufferCommitFailed;
}

fn cmdCommitAsync(cmd: *anyopaque) Error!void {
    if (C.call(.qs_cmdbuf_commit, .{ cmd }) != 0) return Error.CommandBufferCommitFailed;
}

fn logCmdBufFailure(site: []const u8) void {
    const detail = lastError();
    if (detail.len > 0) {
        std.log.warn("quicksilver: {s}: {s}", .{ site, detail });
    } else {
        std.log.warn("quicksilver: {s}: CommandBufferExecutionFailed", .{site});
    }
}

fn cmdWait(cmd: *anyopaque, spin_ns: u64) Error!hal.Timing {
    var t: hal.Timing = .{};
    if (C.call(.qs_cmdbuf_wait, .{ cmd, spin_ns, &t.start_s, &t.end_s }) != 0) {
        logCmdBufFailure("metal.cmdWait");
        return Error.CommandBufferExecutionFailed;
    }
    return t;
}

fn cmdCommitAndWait(cmd: *anyopaque, spin_ns: u64) Error!hal.Timing {
    var t: hal.Timing = .{};
    if (C.call(.qs_cmdbuf_commit_and_wait, .{ cmd, spin_ns, &t.start_s, &t.end_s }) != 0) {
        logCmdBufFailure("metal.cmdCommitAndWait");
        return Error.CommandBufferExecutionFailed;
    }
    return t;
}

fn cmdRelease(cmd: *anyopaque) void {
    C.call(.qs_cmdbuf_release, .{ cmd });
}

fn lastError() []const u8 {
    const ptr = C.call(.qs_metal_last_error, .{}) orelse return "";
    return std.mem.span(ptr);
}

pub const vtable: hal.VTable = if (is_macos) .{
    .kind = .metal,
    .deviceInitDefault = deviceInitDefault,
    .deviceRelease = deviceRelease,
    .deviceArchName = deviceArchName,
    .captureStart = captureStart,
    .captureStop = captureStop,
    .streamCreate = streamCreate,
    .streamRelease = streamRelease,
    .residencyAdd = makeBufferResident,
    .residencyRemove = evictBufferResident,
    .residencyCommit = commitResidency,
    .bufferAlloc = bufferAlloc,
    .bufferWrapHostNoCopy = bufferWrapHostNoCopy,
    .bufferRetain = bufferRetain,
    .bufferRelease = bufferRelease,
    .copyH2D = copyH2D,
    .copyD2H = copyD2H,
    .kernelCompile = kernelCompile,
    .kernelCompileFc = kernelCompileFc,
    .kernelRegisterPrecompiled = kernelRegisterPrecompiled,
    .kernelRuntimeCompileEntry = kernelRuntimeCompileEntry,
    .kernelRelease = kernelRelease,
    .eventCreate = eventCreate,
    .eventRelease = eventRelease,
    .eventValue = eventValue,
    .eventSignalCpu = eventSignalCpu,
    .cmdBegin = cmdBegin,
    .cmdWaitEvent = cmdWaitEvent,
    .cmdSignalEvent = cmdSignalEvent,
    .cmdBeginCompute = cmdBeginCompute,
    .cmdBeginComputeConcurrent = cmdBeginComputeConcurrent,
    .encSetKernel = encSetKernel,
    .encSetBuffer = encSetBuffer,
    .encSetBuffers = encSetBuffers,
    .encReplayBatch = encReplayBatch,
    .encSetBytes = encSetBytes,
    .encSetSharedMem = encSetSharedMem,
    .encBarrier = encBarrier,
    .encLaunchBlocks = encLaunchBlocks,
    .encLaunchThreads = encLaunchThreads,
    .encEnd = encEnd,
    .cmdAddCompletedHandler = cmdAddCompletedHandler,
    .cmdCommitAsync = cmdCommitAsync,
    .cmdWait = cmdWait,
    .cmdCommitAndWait = cmdCommitAndWait,
    .cmdRelease = cmdRelease,
    .lastError = lastError,
} else stub_vtable;

fn stubDevice(cfg: hal.BackendConfig, _: *hal.DeviceInfo) Error!*anyopaque {
    try hal.validateBackendConfig(cfg);
    return Error.UnsupportedOperation;
}
fn stubRelease(_: *anyopaque) void {}
fn stubStream(_: *anyopaque) Error!*anyopaque {
    return Error.UnsupportedOperation;
}
fn stubBufAlloc(_: *anyopaque, _: usize, _: hal.MemoryDomain) Error!hal.RawBuffer {
    return Error.UnsupportedOperation;
}
fn stubWrap(_: *anyopaque, _: *anyopaque, _: usize) Error!*anyopaque {
    return Error.UnsupportedOperation;
}
fn stubRetain(_: *anyopaque) ?*anyopaque {
    return null;
}
fn stubCopyH2D(_: *anyopaque, _: *anyopaque, _: ?[*]u8, _: usize, _: usize, _: []const u8) Error!void {
    return Error.UnsupportedOperation;
}
fn stubCopyD2H(_: *anyopaque, _: []u8, _: *anyopaque, _: ?[*]const u8, _: usize, _: usize) Error!void {
    return Error.UnsupportedOperation;
}
fn stubCompile(_: *anyopaque, _: hal.KernelLanguage, _: []const u8, _: [:0]const u8, _: MathMode) Error!hal.CompiledKernel {
    return Error.UnsupportedOperation;
}
fn stubEvent(_: *anyopaque) Error!*anyopaque {
    return Error.UnsupportedOperation;
}
fn stubEventVal(_: *anyopaque) u64 {
    return 0;
}
fn stubEventSig(_: *anyopaque, _: u64) void {}
fn stubCmd(_: *anyopaque, _: bool) Error!*anyopaque {
    return Error.UnsupportedOperation;
}
fn stubCmdEv(_: *anyopaque, _: *anyopaque, _: u64) Error!void {
    return Error.UnsupportedOperation;
}
fn stubEncBegin(_: *anyopaque) Error!*anyopaque {
    return Error.UnsupportedOperation;
}
fn stubSetKernel(_: *anyopaque, _: *anyopaque) void {}
fn stubSetBuf(_: *anyopaque, _: *anyopaque, _: usize, _: u32) void {}
fn stubSetBytes(_: *anyopaque, _: *const anyopaque, _: usize, _: u32) void {}
fn stubSetShared(_: *anyopaque, _: usize, _: u32) void {}
fn stubBarrier(_: *anyopaque) void {}
fn stubLaunch(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
fn stubCommit(_: *anyopaque) Error!void {
    return Error.UnsupportedOperation;
}
fn stubWait(_: *anyopaque, _: u64) Error!hal.Timing {
    return Error.UnsupportedOperation;
}
fn stubAddCompletedHandler(_: *anyopaque, _: hal.CmdCompletedFn, _: ?*anyopaque) Error!void {
    return Error.UnsupportedOperation;
}
fn stubLastError() []const u8 {
    return "Apple Metal backend is only available on macOS";
}

const stub_vtable: hal.VTable = .{
    .kind = .metal,
    .deviceInitDefault = stubDevice,
    .deviceRelease = stubRelease,
    .deviceArchName = null,
    .captureStart = null,
    .captureStop = null,
    .streamCreate = stubStream,
    .streamRelease = stubRelease,
    .residencyAdd = null,
    .residencyRemove = null,
    .residencyCommit = null,
    .bufferAlloc = stubBufAlloc,
    .bufferWrapHostNoCopy = stubWrap,
    .bufferRetain = stubRetain,
    .bufferRelease = stubRelease,
    .copyH2D = stubCopyH2D,
    .copyD2H = stubCopyD2H,
    .kernelCompile = stubCompile,
    .kernelCompileFc = null,
    .kernelRegisterPrecompiled = null,
    .kernelRuntimeCompileEntry = null,
    .kernelRelease = stubRelease,
    .eventCreate = stubEvent,
    .eventRelease = stubRelease,
    .eventValue = stubEventVal,
    .eventSignalCpu = stubEventSig,
    .cmdBegin = stubCmd,
    .cmdWaitEvent = stubCmdEv,
    .cmdSignalEvent = stubCmdEv,
    .cmdBeginCompute = stubEncBegin,
    .cmdBeginComputeConcurrent = null,
    .encSetKernel = stubSetKernel,
    .encSetBuffer = stubSetBuf,
    .encSetBuffers = null,
    .encReplayBatch = null,
    .encSetBytes = stubSetBytes,
    .encSetSharedMem = stubSetShared,
    .encBarrier = stubBarrier,
    .encLaunchBlocks = stubLaunch,
    .encLaunchThreads = stubLaunch,
    .encEnd = stubRelease,
    .cmdAddCompletedHandler = stubAddCompletedHandler,
    .cmdCommitAsync = stubCommit,
    .cmdWait = stubWait,
    .cmdCommitAndWait = stubWait,
    .cmdRelease = stubRelease,
    .lastError = stubLastError,
};

// Exact comptime enforcement of the `pub` surface of `backend.metal`.
// Adding any new `pub` declaration fails compilation immediately; new backend ops
// must be added to `hal.VTable` instead.
const PERMANENT_PUB_DECLS = [_][]const u8{
    "vtable",
    "comptimeAssertSameLayout",
    "c",
    "precompiledMetallibBytes",
    "deviceInfoFromObservation",
    "ResidencyStats",
    "WaitStats",
    "setResidencyRefreshMsOverrideForTest",
    "naxHiddenForTest",
    "supportsResidencySetsForTest",
    "residencyStatsForTest",
    "residencyContainsForTest",
    "bufferTrackingInfoForTest",
    "resetEagerImpHitsForTest",
    "eagerImpHitsForTest",
    "resetWaitStatsForTest",
    "waitStatsForTest",
};

comptime {
    @setEvalBranchQuota(10_000);
    const allowed = PERMANENT_PUB_DECLS;
    const decl_names = @typeInfo(@This()).@"struct".decl_names;

    for (decl_names) |dname| {
        var found = false;
        for (allowed) |name| {
            if (std.mem.eql(u8, dname, name)) {
                found = true;
                break;
            }
        }
        if (!found) {
            @compileError("unexpected pub decl in backend.metal: '" ++ dname ++ "'; add new backend ops to hal.VTable instead");
        }
    }
    for (allowed) |name| {
        var found = false;
        for (decl_names) |dname| {
            if (std.mem.eql(u8, dname, name)) {
                found = true;
                break;
            }
        }
        if (!found) {
            @compileError("stale entry in backend.metal pub allow-list: '" ++ name ++ "'; remove it now that the decl is gone");
        }
    }
    if (decl_names.len != allowed.len) {
        @compileError("backend.metal pub decl count mismatch against shrink-only allow-list");
    }
}

test "metal.deviceInfoFromObservation: shares QdObservation and capability.zig rules with quickdevice" {
    var obs_m5_261: qd_observe.QdObservation = .{
        .max_buffer_length = 64 * 1024 * 1024 * 1024,
        .recommended_working_set_size = 96 * 1024 * 1024 * 1024,
        .memory_size_bytes = 128 * 1024 * 1024 * 1024,
        .max_threadgroup_memory_length = 32768,
        .max_threads_per_threadgroup = 1024,
        .iogpu_resource_limit = 0,
        .gpu_cores = 40,
        .os_major = 26,
        .os_minor = 1,
        .os_patch = 0,
        .has_unified_memory = 1,
        .supports_apple7 = 1,
        .supports_apple8 = 1,
        .supports_apple9 = 1,
        .supports_apple10 = 1,
        .supports_metal3 = 1,
        .os_at_least_macos_15 = 1,
        .os_at_least_macos_26 = 1,
        .os_at_least_macos_26_2 = 0,
        .os_at_least_macos_27 = 0,
    };
    obs_m5_261.setName("Apple M5 Max");
    obs_m5_261.setArchName("applegpu_g17s");

    const info_261 = deviceInfoFromObservation(obs_m5_261);
    try std.testing.expectEqual(hal.BackendKind.metal, info_261.backend);
    try std.testing.expectEqualStrings("Apple M5 Max", info_261.name());
    try std.testing.expectEqualStrings("applegpu_g17s", info_261.archName());
    try std.testing.expectEqual(@as(u64, 128 * 1024 * 1024 * 1024), info_261.memory_size_bytes);
    try std.testing.expectEqual(@as(u32, 499_000), info_261.resource_limit);
    try std.testing.expectEqual(@as(u32, 40), info_261.gpu_core_count);
    try std.testing.expectEqual(@as(u32, 4 << 16), info_261.api_version);
    try std.testing.expectEqual(hal.MatrixAccel.apple_simdgroup, info_261.matrix_accel);
    try std.testing.expect(!info_261.supportsNax());

    var obs_m5_262 = obs_m5_261;
    obs_m5_262.os_minor = 2;
    obs_m5_262.os_at_least_macos_26_2 = 1;
    obs_m5_262.iogpu_resource_limit = 888_000;
    const info_262 = deviceInfoFromObservation(obs_m5_262);
    try std.testing.expectEqual(@as(u32, 4 << 16), info_262.api_version);
    try std.testing.expectEqual(@as(u32, 888_000), info_262.resource_limit);
    try std.testing.expectEqual(hal.MatrixAccel.apple_nax, info_262.matrix_accel);
    try std.testing.expect(info_262.supportsNax());

    var obs_m4_262 = obs_m5_262;
    obs_m4_262.supports_apple10 = 0;
    obs_m4_262.setName("Apple M4 Max");
    obs_m4_262.setArchName("applegpu_g16s");
    const info_m4 = deviceInfoFromObservation(obs_m4_262);
    try std.testing.expectEqual(hal.MatrixAccel.apple_simdgroup, info_m4.matrix_accel);
    try std.testing.expect(!info_m4.supportsNax());
}

test "metal.compileMslWith: forwards declared unit lang_ver (or latched device version for custom kernels) and math_mode spec" {
    const Spy = struct {
        var captured_lang_ver: u32 = 0;
        var captured_math_mode: c_int = -1;
        var captured_mtl_math_mode: u32 = 99;
        var captured_mtl_fp_fn: u32 = 99;
        var captured_macro_mask: u32 = 99;
        var dummy_pso: u8 = 0;

        fn compile(
            _: ?*anyopaque,
            _: [*]const u8,
            _: usize,
            _: [*:0]const u8,
            lang_ver: u32,
            math_mode: c_int,
            mtl_math_mode: u32,
            mtl_fp_functions: u32,
            macro_mask: u32,
            _: ?[*]const hal.FnConstant,
            _: u32,
            out_max_tg: ?*u32,
            out_simd_w: ?*u32,
            out_written: ?*u32,
            out_has_written: ?*u8,
        ) ?*anyopaque {
            captured_lang_ver = lang_ver;
            captured_math_mode = math_mode;
            captured_mtl_math_mode = mtl_math_mode;
            captured_mtl_fp_fn = mtl_fp_functions;
            captured_macro_mask = macro_mask;
            if (out_max_tg) |p| p.* = 1024;
            if (out_simd_w) |p| p.* = 32;
            if (out_written) |p| p.* = 0;
            if (out_has_written) |p| p.* = 1;
            return @ptrCast(&dummy_pso);
        }
    };

    const prev_lang_ver = g_metal_lang_ver.swap((4 << 16) | 1, .acq_rel);
    defer g_metal_lang_ver.store(prev_lang_ver, .release);

    var dummy_dev: u8 = 0;
    var max_tg: u32 = 0;
    var simd_w: u32 = 0;
    var written: u32 = 0;
    var has_written: u8 = 0;
    // Undeclared custom kernel uses latched device language version and precise fp32 functions.
    const pso = try compileMslWith(
        Spy.compile,
        @ptrCast(&dummy_dev),
        "kernel void noop() {}",
        "noop",
        .precise,
        &.{},
        &max_tg,
        &simd_w,
        &written,
        &has_written,
    );
    try std.testing.expect(pso != null);
    try std.testing.expectEqual(@as(u32, (4 << 16) | 1), Spy.captured_lang_ver);
    try std.testing.expectEqual(@as(c_int, @intFromEnum(MathMode.precise)), Spy.captured_math_mode);
    try std.testing.expectEqual(@as(u32, @intFromEnum(math_mode_mod.MetalApiMathMode.safe)), Spy.captured_mtl_math_mode);
    try std.testing.expectEqual(@as(u32, @intFromEnum(math_mode_mod.MetalFpFunctions.precise)), Spy.captured_mtl_fp_fn);
    try std.testing.expectEqual(math_mode_mod.MACRO_REQUIRE_PRECISE, Spy.captured_macro_mask);
    try std.testing.expectEqual(@as(u32, 1024), max_tg);
    try std.testing.expectEqual(@as(u32, 32), simd_w);
    try std.testing.expectEqual(@as(u8, 1), has_written);

    // Cataloged Metal 3.2 unit pins to declared 0x00030002 even on a Metal 4.1 device.
    _ = try compileMslWith(
        Spy.compile,
        @ptrCast(&dummy_dev),
        metal_units.get(.kg_ops_copy).source,
        "qs_embed_take_bf16",
        .mlx_safe,
        &.{},
        &max_tg,
        &simd_w,
        &written,
        &has_written,
    );
    try std.testing.expectEqual(@as(u32, 0x00030002), Spy.captured_lang_ver);
    try std.testing.expectEqual(@as(u32, @intFromEnum(math_mode_mod.MetalApiMathMode.safe)), Spy.captured_mtl_math_mode);
    try std.testing.expectEqual(@as(u32, @intFromEnum(math_mode_mod.MetalFpFunctions.fast)), Spy.captured_mtl_fp_fn);
    try std.testing.expectEqual(math_mode_mod.MACRO_REQUIRE_PRECISE | math_mode_mod.MACRO_FP_CONTRACT_ON, Spy.captured_macro_mask);

    // `.mlx_stock` forwards safe math + precise fp32 functions + FP_CONTRACT_ON.
    _ = try compileMslWith(
        Spy.compile,
        @ptrCast(&dummy_dev),
        metal_units.get(.kg_ops_copy).source,
        "qs_embed_take_bf16",
        .mlx_stock,
        &.{},
        &max_tg,
        &simd_w,
        &written,
        &has_written,
    );
    try std.testing.expectEqual(@as(u32, 0x00030002), Spy.captured_lang_ver);
    try std.testing.expectEqual(@as(c_int, @intFromEnum(MathMode.mlx_stock)), Spy.captured_math_mode);
    try std.testing.expectEqual(@as(u32, @intFromEnum(math_mode_mod.MetalApiMathMode.safe)), Spy.captured_mtl_math_mode);
    try std.testing.expectEqual(@as(u32, @intFromEnum(math_mode_mod.MetalFpFunctions.precise)), Spy.captured_mtl_fp_fn);
    try std.testing.expectEqual(math_mode_mod.MACRO_REQUIRE_PRECISE | math_mode_mod.MACRO_FP_CONTRACT_ON, Spy.captured_macro_mask);

    // Cataloged Metal 4.0 unit pins to declared 0x00040000 even when device reports 4.1.
    const ops_kernels = metal_units.ops_kernels;
    _ = try compileMslWith(
        Spy.compile,
        @ptrCast(&dummy_dev),
        metal_units.getDeclared(&ops_kernels.NAX_OPS, "qs_fus__nax_bf16_gemm_nt_nax").source,
        "qs_fus__nax_bf16_gemm_nt_nax",
        .fast,
        &.{},
        &max_tg,
        &simd_w,
        &written,
        &has_written,
    );
    try std.testing.expectEqual(@as(u32, 0x00040000), Spy.captured_lang_ver);
    try std.testing.expectEqual(@as(u32, @intFromEnum(math_mode_mod.MetalApiMathMode.fast)), Spy.captured_mtl_math_mode);
    try std.testing.expectEqual(@as(u32, @intFromEnum(math_mode_mod.MetalFpFunctions.fast)), Spy.captured_mtl_fp_fn);
    try std.testing.expectEqual(math_mode_mod.MACRO_FAST_MATH, Spy.captured_macro_mask);

    // Also verify a distinct non-4.0 version (Metal 3.2) propagates for undeclared custom kernels.
    g_metal_lang_ver.store((3 << 16) | 2, .release);
    _ = try compileMslWith(
        Spy.compile,
        @ptrCast(&dummy_dev),
        "kernel void noop() {}",
        "noop",
        .fast,
        &.{},
        &max_tg,
        &simd_w,
        &written,
        &has_written,
    );
    try std.testing.expectEqual(@as(u32, (3 << 16) | 2), Spy.captured_lang_ver);
}

test "metal.copyH2D and copyD2H: reuse host_ptr and dst_len with zero qs_buffer_contents calls" {
    var backing: [64]u8 align(16) = @splat(0);
    // Sentinel non-Metal pointers prove `copyH2D`/`copyD2H` never invoke `qs_buffer_contents`
    // or `qs_buffer_length` on the buffer handle (which would immediately fault on 0xdead2000).
    const fake_stream: *anyopaque = @ptrFromInt(0xdead_1000);
    const fake_buf: *anyopaque = @ptrFromInt(0xdead_2000);
    const payload = [_]u8{ 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88 };

    try copyH2D(fake_stream, fake_buf, &backing, backing.len, 8, &payload);
    try std.testing.expectEqualSlices(u8, &payload, backing[8..16]);

    var readback: [8]u8 = @splat(0);
    try copyD2H(fake_stream, &readback, fake_buf, &backing, backing.len, 8);
    try std.testing.expectEqualSlices(u8, &payload, &readback);

    // Out-of-bounds offset/length and null host_ptr fail closed.
    try std.testing.expectError(Error.InvalidShape, copyH2D(fake_stream, fake_buf, &backing, backing.len, 60, &payload));
    try std.testing.expectError(Error.InvalidShape, copyD2H(fake_stream, &readback, fake_buf, &backing, backing.len, 60));
    try std.testing.expectError(Error.BufferAllocFailed, copyH2D(fake_stream, fake_buf, null, backing.len, 0, &payload));
    try std.testing.expectError(Error.BufferAllocFailed, copyD2H(fake_stream, &readback, fake_buf, null, backing.len, 0));
}

test "metal.staticUnitSha256: caches exact digest for static units and returns null for dynamic copies" {
    const unit_src = metal_units.get(.kg_ops_mlx_all_reduce).source;
    const expected = metal_units.sourceSha256(unit_src);
    const first = staticUnitSha256(unit_src) orelse return error.TestUnexpectedResult;
    const second = staticUnitSha256(unit_src) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@intFromPtr(first), @intFromPtr(second));
    try std.testing.expectEqualSlices(u8, &expected, first);

    // Heap copy with identical bytes MUST return null so dynamic/reused buffers are always hashed fresh.
    const dup = try std.testing.allocator.dupe(u8, unit_src);
    defer std.testing.allocator.free(dup);
    try std.testing.expect(staticUnitSha256(dup) == null);
}

test "metal.streamCreateWith: forwards quickdevice supports_residency_sets and fails closed to 0" {
    const Spy = struct {
        var fake_queue: u8 = 0;
        var next_obs: ?qd_observe.QdObservation = null;
        var captured_enable: c_int = -1;

        fn observe(_: *anyopaque) ?qd_observe.QdObservation {
            return next_obs;
        }

        fn create(_: ?*anyopaque, enable: c_int) ?*anyopaque {
            captured_enable = enable;
            return @ptrCast(&fake_queue);
        }
    };

    var dummy_dev: u8 = 0;
    const dev_ptr: *anyopaque = @ptrCast(&dummy_dev);

    // Metal3 device with residency-set support -> forwards 1.
    var obs_yes: qd_observe.QdObservation = .{};
    obs_yes.supports_residency_sets = 1;
    Spy.next_obs = obs_yes;
    Spy.captured_enable = -1;
    _ = try streamCreateWith(Spy.create, Spy.observe, dev_ptr);
    try std.testing.expectEqual(@as(c_int, 1), Spy.captured_enable);

    // Paravirtual / non-Metal3 device without residency-set support -> forwards 0.
    var obs_no: qd_observe.QdObservation = .{};
    obs_no.supports_residency_sets = 0;
    Spy.next_obs = obs_no;
    Spy.captured_enable = -1;
    _ = try streamCreateWith(Spy.create, Spy.observe, dev_ptr);
    try std.testing.expectEqual(@as(c_int, 0), Spy.captured_enable);

    // Failed observation fails closed to 0 (never probes newResidencySetWithDescriptor blindly).
    Spy.next_obs = null;
    Spy.captured_enable = -1;
    _ = try streamCreateWith(Spy.create, Spy.observe, dev_ptr);
    try std.testing.expectEqual(@as(c_int, 0), Spy.captured_enable);
}
