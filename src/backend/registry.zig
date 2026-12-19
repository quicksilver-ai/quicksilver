//! Dynamic Backend Extension Registry & C ABI Bridge (`QS_BACKEND_ABI_VERSION = 3`).
//!
//! Enables every GPU engine backend (`quickmetal`, `quickcuda`, `quickrdna4`,
//! `quickhip`) to be packaged, distributed, and installed independently via `quickpack`
//! (`qpk`) into `.quickpack/backends/` and loaded dynamically at runtime via `dlopen` +
//! `QUICKSILVER_BACKEND_PATH`, while keeping zero-overhead static linking available too.

const std = @import("std");
const builtin = @import("builtin");
const fsopen = @import("fsopen");
const types = @import("../types.zig");
const hal = @import("backend.zig");

const Error = types.Error;
const MathMode = types.MathMode;
const BackendKind = hal.BackendKind;
const BackendConfig = hal.BackendConfig;
const DeviceInfo = hal.DeviceInfo;
const RawBuffer = hal.RawBuffer;
const CompiledKernel = hal.CompiledKernel;
const MemoryDomain = hal.MemoryDomain;
const KernelLanguage = hal.KernelLanguage;
const Timing = hal.Timing;
const ReplayCmd = hal.ReplayCmd;
const ReplayBind = hal.ReplayBind;
const ReplayPatchTensor = hal.ReplayPatchTensor;
const CmdCompletedFn = hal.CmdCompletedFn;
const FnConstant = hal.FnConstant;
const VTable = hal.VTable;

pub const QS_BACKEND_ABI_VERSION: u32 = 3;

pub const QS_BACKEND_CONFIG_FLAG_EAGER_V2: u32 = hal.BACKEND_CONFIG_FLAG_EAGER_V2;

pub const QS_BACKEND_INIT_OK: c_int = 0;
pub const QS_BACKEND_INIT_ERR_NO_DEVICE: c_int = -1;
pub const QS_BACKEND_INIT_ERR_DEVICE_INFO: c_int = -2;
pub const QS_BACKEND_INIT_ERR_CONFIG: c_int = -3;
pub const QS_BACKEND_INIT_ERR_UNSUPPORTED: c_int = -4;

pub const QS_BACKEND_RC_OK: c_int = 0;
pub const QS_BACKEND_RC_BAD_ARG: c_int = -1;
pub const QS_BACKEND_RC_SLOT_OVERFLOW: c_int = -2;
pub const QS_BACKEND_RC_BAD_SHAPE: c_int = -3;

pub const QS_BACKEND_BARRIER_SCHEDULED: u8 = 0;
pub const QS_BACKEND_BARRIER_NONE: u8 = 1;
pub const QS_BACKEND_BARRIER_ALL: u8 = 2;

pub const QsBackendConfig = extern struct {
    flags: u32 = 0,
};

pub const QsBackendDeviceInfo = extern struct {
    backend: u8 = 0,
    name: [128]u8 = @splat(0),
    max_buffer_bytes: u64 = 0,
    recommended_working_set_bytes: u64 = 0,
    shared_mem_per_block_bytes: u32 = 0,
    max_threads_per_block: u32 = 0,
    warp_size: u32 = 0,
    api_version: u32 = 0,
    has_unified_memory: u8 = 0,
    matrix_accel: u8 = 0,
};

pub const QsBackendRawBuffer = extern struct {
    raw: ?*anyopaque = null,
    host_ptr: ?[*]u8 = null,
    len: usize = 0,
    domain: u8 = 0,
};

pub const QsBackendCompiledKernel = extern struct {
    raw: ?*anyopaque = null,
    max_threads_per_block: u32 = 0,
    warp_size: u32 = 0,
};

pub const QsBackendFnConstant = extern struct {
    index: u16 = 0,
    kind: u8 = 0,
    _pad: u8 = 0,
    value: u32 = 0,
};

pub const QsBackendTiming = extern struct {
    start_s: f64 = 0.0,
    end_s: f64 = 0.0,
};

/// Versioned C ABI backend vtable (`QS_BACKEND_ABI_VERSION = 3`).
/// Every function slot is nullable for safe validation of external C plugins, and NO field
/// carries a `= null` default so every Zig literal must name every slot explicitly.
pub const QsBackendVTable = extern struct {
    struct_size: u32,
    kind: u8,
    name: ?[*:0]const u8,
    version: ?[*:0]const u8,

    device_init_default: ?*const fn (?*const QsBackendConfig, *QsBackendDeviceInfo, *?*anyopaque) callconv(.c) c_int,
    device_release: ?*const fn (*anyopaque) callconv(.c) void,
    device_arch_name: ?*const fn (*anyopaque, ?[*]u8, usize) callconv(.c) c_int,
    stream_create: ?*const fn (*anyopaque, *?*anyopaque) callconv(.c) c_int,
    stream_release: ?*const fn (*anyopaque) callconv(.c) void,

    residency_add: ?*const fn (*anyopaque, *anyopaque) callconv(.c) void,
    residency_remove: ?*const fn (*anyopaque, *anyopaque) callconv(.c) void,
    residency_commit: ?*const fn (*anyopaque) callconv(.c) void,

    buffer_alloc: ?*const fn (*anyopaque, usize, u8, *QsBackendRawBuffer) callconv(.c) c_int,
    buffer_wrap_host_nocopy: ?*const fn (*anyopaque, *anyopaque, usize, *?*anyopaque) callconv(.c) c_int,
    buffer_retain: ?*const fn (*anyopaque) callconv(.c) ?*anyopaque,
    buffer_purge: ?*const fn (*anyopaque) callconv(.c) void,
    buffer_release: ?*const fn (*anyopaque) callconv(.c) void,
    copy_h2d: ?*const fn (*anyopaque, *anyopaque, usize, [*]const u8, usize) callconv(.c) c_int,
    copy_d2h: ?*const fn (*anyopaque, [*]u8, usize, *anyopaque, usize) callconv(.c) c_int,

    kernel_compile: ?*const fn (*anyopaque, u8, [*]const u8, usize, [*:0]const u8, i32, *QsBackendCompiledKernel) callconv(.c) c_int,
    kernel_compile_fc: ?*const fn (*anyopaque, u8, [*]const u8, usize, [*:0]const u8, i32, ?[*]const QsBackendFnConstant, u32, *QsBackendCompiledKernel) callconv(.c) c_int,
    kernel_release: ?*const fn (*anyopaque) callconv(.c) void,

    event_create: ?*const fn (*anyopaque, *?*anyopaque) callconv(.c) c_int,
    event_release: ?*const fn (*anyopaque) callconv(.c) void,
    event_value: ?*const fn (*anyopaque) callconv(.c) u64,
    event_signal_cpu: ?*const fn (*anyopaque, u64) callconv(.c) void,

    cmd_begin: ?*const fn (*anyopaque, c_int, *?*anyopaque) callconv(.c) c_int,
    cmd_wait_event: ?*const fn (*anyopaque, *anyopaque, u64) callconv(.c) c_int,
    cmd_signal_event: ?*const fn (*anyopaque, *anyopaque, u64) callconv(.c) c_int,
    cmd_begin_compute: ?*const fn (*anyopaque, *?*anyopaque) callconv(.c) c_int,
    cmd_begin_compute_concurrent: ?*const fn (*anyopaque, *?*anyopaque) callconv(.c) c_int,
    enc_set_kernel: ?*const fn (*anyopaque, *anyopaque) callconv(.c) void,
    enc_set_buffer: ?*const fn (*anyopaque, *anyopaque, usize, u32) callconv(.c) void,
    enc_set_buffers: ?*const fn (*anyopaque, ?[*]const *anyopaque, ?[*]const usize, u32, u32) callconv(.c) c_int,
    enc_replay_batch: ?*const fn (
        *anyopaque,
        ?[*]const ReplayCmd,
        u32,
        ?[*]const ReplayBind,
        u32,
        ?[*]const u8,
        usize,
        ?[*]const ReplayPatchTensor,
        u32,
        u8,
    ) callconv(.c) c_int,
    enc_set_bytes: ?*const fn (*anyopaque, *const anyopaque, usize, u32) callconv(.c) void,
    enc_set_shared_mem: ?*const fn (*anyopaque, usize, u32) callconv(.c) void,
    enc_barrier: ?*const fn (*anyopaque) callconv(.c) void,
    enc_launch_blocks: ?*const fn (*anyopaque, u32, u32, u32, u32, u32, u32) callconv(.c) void,
    enc_launch_threads: ?*const fn (*anyopaque, u32, u32, u32, u32, u32, u32) callconv(.c) void,
    enc_end: ?*const fn (*anyopaque) callconv(.c) void,
    cmd_add_completed_handler: ?*const fn (*anyopaque, CmdCompletedFn, ?*anyopaque) callconv(.c) c_int,
    cmd_commit_async: ?*const fn (*anyopaque) callconv(.c) c_int,
    cmd_wait: ?*const fn (*anyopaque, *QsBackendTiming) callconv(.c) c_int,
    cmd_commit_and_wait: ?*const fn (*anyopaque, *QsBackendTiming) callconv(.c) c_int,
    cmd_release: ?*const fn (*anyopaque) callconv(.c) void,

    last_error: ?*const fn () callconv(.c) [*:0]const u8,
};

pub const SlotShape = enum {
    device_init_default,
    void_1,
    device_arch_name,
    create_handle,
    void_2,
    buffer_alloc,
    buffer_wrap,
    buffer_retain,
    copy_h2d,
    copy_d2h,
    kernel_compile,
    kernel_compile_fc,
    event_value,
    event_signal_cpu,
    cmd_begin,
    cmd_event_op,
    enc_set_buffer,
    enc_set_buffers,
    enc_replay_batch,
    enc_set_bytes,
    enc_set_shared_mem,
    enc_launch,
    cmd_add_completed_handler,
    cmd_commit_async,
    cmd_timing,
    last_error,
};

pub const SlotMapping = struct {
    hal_name: []const u8,
    c_name: [:0]const u8,
    shape: SlotShape,
    fail_err: ?Error = null,
};

/// Single authoritative 1-to-1 bijection between `hal.VTable` function fields and
/// `QsBackendVTable` C ABI slots. Optionality is derived directly from `hal.VTable`'s
/// field types; every slot in this table is mandatory for `.metal` plugins, and all
/// forwarding, dynamic binding, presence checks, and parity proofs iterate this table.
pub const SLOT_MAP = [_]SlotMapping{
    .{ .hal_name = "deviceInitDefault", .c_name = "device_init_default", .shape = .device_init_default },
    .{ .hal_name = "deviceRelease", .c_name = "device_release", .shape = .void_1 },
    .{ .hal_name = "deviceArchName", .c_name = "device_arch_name", .shape = .device_arch_name },
    .{ .hal_name = "streamCreate", .c_name = "stream_create", .shape = .create_handle, .fail_err = Error.QueueCreateFailed },
    .{ .hal_name = "streamRelease", .c_name = "stream_release", .shape = .void_1 },
    .{ .hal_name = "residencyAdd", .c_name = "residency_add", .shape = .void_2 },
    .{ .hal_name = "residencyRemove", .c_name = "residency_remove", .shape = .void_2 },
    .{ .hal_name = "residencyCommit", .c_name = "residency_commit", .shape = .void_1 },
    .{ .hal_name = "bufferAlloc", .c_name = "buffer_alloc", .shape = .buffer_alloc },
    .{ .hal_name = "bufferWrapHostNoCopy", .c_name = "buffer_wrap_host_nocopy", .shape = .buffer_wrap },
    .{ .hal_name = "bufferRetain", .c_name = "buffer_retain", .shape = .buffer_retain },
    .{ .hal_name = "bufferPurge", .c_name = "buffer_purge", .shape = .void_1 },
    .{ .hal_name = "bufferRelease", .c_name = "buffer_release", .shape = .void_1 },
    .{ .hal_name = "copyH2D", .c_name = "copy_h2d", .shape = .copy_h2d },
    .{ .hal_name = "copyD2H", .c_name = "copy_d2h", .shape = .copy_d2h },
    .{ .hal_name = "kernelCompile", .c_name = "kernel_compile", .shape = .kernel_compile },
    .{ .hal_name = "kernelCompileFc", .c_name = "kernel_compile_fc", .shape = .kernel_compile_fc },
    .{ .hal_name = "kernelRelease", .c_name = "kernel_release", .shape = .void_1 },
    .{ .hal_name = "eventCreate", .c_name = "event_create", .shape = .create_handle, .fail_err = Error.SharedEventCreateFailed },
    .{ .hal_name = "eventRelease", .c_name = "event_release", .shape = .void_1 },
    .{ .hal_name = "eventValue", .c_name = "event_value", .shape = .event_value },
    .{ .hal_name = "eventSignalCpu", .c_name = "event_signal_cpu", .shape = .event_signal_cpu },
    .{ .hal_name = "cmdBegin", .c_name = "cmd_begin", .shape = .cmd_begin },
    .{ .hal_name = "cmdWaitEvent", .c_name = "cmd_wait_event", .shape = .cmd_event_op },
    .{ .hal_name = "cmdSignalEvent", .c_name = "cmd_signal_event", .shape = .cmd_event_op },
    .{ .hal_name = "cmdBeginCompute", .c_name = "cmd_begin_compute", .shape = .create_handle, .fail_err = Error.EncoderBeginFailed },
    .{ .hal_name = "cmdBeginComputeConcurrent", .c_name = "cmd_begin_compute_concurrent", .shape = .create_handle, .fail_err = Error.EncoderBeginFailed },
    .{ .hal_name = "encSetKernel", .c_name = "enc_set_kernel", .shape = .void_2 },
    .{ .hal_name = "encSetBuffer", .c_name = "enc_set_buffer", .shape = .enc_set_buffer },
    .{ .hal_name = "encSetBuffers", .c_name = "enc_set_buffers", .shape = .enc_set_buffers },
    .{ .hal_name = "encReplayBatch", .c_name = "enc_replay_batch", .shape = .enc_replay_batch },
    .{ .hal_name = "encSetBytes", .c_name = "enc_set_bytes", .shape = .enc_set_bytes },
    .{ .hal_name = "encSetSharedMem", .c_name = "enc_set_shared_mem", .shape = .enc_set_shared_mem },
    .{ .hal_name = "encBarrier", .c_name = "enc_barrier", .shape = .void_1 },
    .{ .hal_name = "encLaunchBlocks", .c_name = "enc_launch_blocks", .shape = .enc_launch },
    .{ .hal_name = "encLaunchThreads", .c_name = "enc_launch_threads", .shape = .enc_launch },
    .{ .hal_name = "encEnd", .c_name = "enc_end", .shape = .void_1 },
    .{ .hal_name = "cmdAddCompletedHandler", .c_name = "cmd_add_completed_handler", .shape = .cmd_add_completed_handler },
    .{ .hal_name = "cmdCommitAsync", .c_name = "cmd_commit_async", .shape = .cmd_commit_async },
    .{ .hal_name = "cmdWait", .c_name = "cmd_wait", .shape = .cmd_timing },
    .{ .hal_name = "cmdCommitAndWait", .c_name = "cmd_commit_and_wait", .shape = .cmd_timing },
    .{ .hal_name = "cmdRelease", .c_name = "cmd_release", .shape = .void_1 },
    .{ .hal_name = "lastError", .c_name = "last_error", .shape = .last_error },
};

pub fn isOptionalHalSlot(comptime row: SlotMapping) bool {
    return @typeInfo(@FieldType(VTable, row.hal_name)) == .optional;
}

/// Returns the first mandatory C field/slot name that is NULL for `kind`, or null if every
/// mandatory header string and function slot is populated.
pub fn firstMissingMandatorySlot(c_vt: *const QsBackendVTable, kind: BackendKind) ?[]const u8 {
    if (c_vt.name == null) return "name";
    if (c_vt.version == null) return "version";
    inline for (SLOT_MAP) |row| {
        const required = (kind == .metal) or comptime !isOptionalHalSlot(row);
        if (required and @field(c_vt, row.c_name) == null) {
            return row.c_name;
        }
    }
    // Residency hooks are all-or-none for every backend kind so callers never observe a
    // partial residency set (e.g. add without remove/commit).
    const has_any_residency = (c_vt.residency_add != null) or
        (c_vt.residency_remove != null) or
        (c_vt.residency_commit != null);
    if (has_any_residency) {
        if (c_vt.residency_add == null) return "residency_add";
        if (c_vt.residency_remove == null) return "residency_remove";
        if (c_vt.residency_commit == null) return "residency_commit";
    }
    return null;
}

/// Single validator for plugin `QsBackendVTable` layout, kind, and mandatory slots, called
/// directly by both `loadBackendPlugin` and unit tests. When `expected_kind` is non-null,
/// also verifies `c_vt.kind` matches it. Returns the validated `BackendKind` on success, or
/// writes a diagnostic naming the exact mismatch/missing slot into `diag_out` and returns
/// `Error.PluginAbiMismatch`.
pub fn validatePluginVTable(
    c_vt: *const QsBackendVTable,
    expected_kind: ?BackendKind,
    diag_out: ?*[MAX_DISCOVERY_DIAG_BYTES]u8,
) Error!BackendKind {
    const id = pluginIdentity(c_vt);
    const host_size: u32 = @sizeOf(QsBackendVTable);
    if (c_vt.struct_size != host_size) {
        if (diag_out) |out| {
            const msg = std.fmt.bufPrint(
                out[0 .. MAX_DISCOVERY_DIAG_BYTES - 1],
                "backend plugin struct_size mismatch (PluginAbiMismatch, plugin={s} version={s} host_abi={d} plugin_size={d} host_size={d}; rebuild plugin or remove it)",
                .{ id.name, id.version, QS_BACKEND_ABI_VERSION, c_vt.struct_size, host_size },
            ) catch "backend plugin struct_size mismatch (PluginAbiMismatch)";
            _ = sanitizeDiagInPlace(out, msg.len);
        }
        return Error.PluginAbiMismatch;
    }
    const kind = std.enums.fromInt(BackendKind, c_vt.kind) orelse {
        if (diag_out) |out| {
            const msg = std.fmt.bufPrint(
                out[0 .. MAX_DISCOVERY_DIAG_BYTES - 1],
                "backend plugin unknown kind {d} (PluginAbiMismatch, plugin={s} version={s}; rebuild plugin or remove it)",
                .{ c_vt.kind, id.name, id.version },
            ) catch "backend plugin unknown kind (PluginAbiMismatch)";
            _ = sanitizeDiagInPlace(out, msg.len);
        }
        return Error.PluginAbiMismatch;
    };
    if (expected_kind) |exp| {
        if (kind != exp) {
            if (diag_out) |out| {
                const msg = std.fmt.bufPrint(
                    out[0 .. MAX_DISCOVERY_DIAG_BYTES - 1],
                    "backend plugin kind mismatch (PluginAbiMismatch, plugin={s} version={s} reported_kind={d} expected_kind={s})",
                    .{ id.name, id.version, c_vt.kind, @tagName(exp) },
                ) catch "backend plugin kind mismatch (PluginAbiMismatch)";
                _ = sanitizeDiagInPlace(out, msg.len);
            }
            return Error.PluginAbiMismatch;
        }
    }
    if (firstMissingMandatorySlot(c_vt, kind)) |missing_slot| {
        if (diag_out) |out| {
            const msg = std.fmt.bufPrint(
                out[0 .. MAX_DISCOVERY_DIAG_BYTES - 1],
                "backend plugin missing mandatory slot '{s}' (PluginAbiMismatch, plugin={s} version={s} kind={s} host_abi={d}; rebuild plugin or remove it)",
                .{ missing_slot, id.name, id.version, @tagName(kind), QS_BACKEND_ABI_VERSION },
            ) catch "backend plugin missing mandatory slot (PluginAbiMismatch)";
            _ = sanitizeDiagInPlace(out, msg.len);
        }
        return Error.PluginAbiMismatch;
    }
    return kind;
}

pub const QsBackendPluginInitFn = *const fn (*?*const QsBackendVTable, *u32) callconv(.c) c_int;

const NUM_KINDS = 4;

var g_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_discover_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_discovered: bool = false;
var g_c_vtables: [NUM_KINDS]?*const QsBackendVTable = @splat(null);
var g_dl_handles: [NUM_KINDS]?*anyopaque = @splat(null);
var g_registered_vtables: [NUM_KINDS]?*const VTable = @splat(null);

pub const MAX_DISCOVERY_DIAG_BYTES = 512;

const LoadFailure = struct {
    kind: ?BackendKind = null,
    err: Error = Error.PluginLoadFailed,
    diag_buf: [MAX_DISCOVERY_DIAG_BYTES]u8 = @splat(0),
    diag_len: usize = 0,

    fn diag(self: *const LoadFailure) []const u8 {
        return self.diag_buf[0..self.diag_len];
    }
};

var g_discovery_failures: usize = 0;
var g_kind_failures: [NUM_KINDS]?LoadFailure = @splat(null);
var g_kind_failure_counts: [NUM_KINDS]usize = @splat(0);
var g_unclassified_failure: ?LoadFailure = null;
var g_last_failure: ?LoadFailure = null;
var g_first_failure: ?LoadFailure = null;

threadlocal var tl_diag_buf: [MAX_DISCOVERY_DIAG_BYTES]u8 = @splat(0);
threadlocal var tl_last_load_diag_buf: [MAX_DISCOVERY_DIAG_BYTES]u8 = @splat(0);
threadlocal var tl_last_load_diag_len: usize = 0;
threadlocal var tl_last_load_kind: ?BackendKind = null;

fn clearLastLoadDiag() void {
    tl_last_load_diag_len = 0;
    tl_last_load_kind = null;
}

fn sanitizeDiagInPlace(buf: *[MAX_DISCOVERY_DIAG_BYTES]u8, len: usize) []const u8 {
    const n = @min(len, MAX_DISCOVERY_DIAG_BYTES - 1);
    for (buf[0..n]) |*ch| {
        if (ch.* == 0) ch.* = ' ';
    }
    buf[n] = 0;
    return buf[0..n];
}

fn appendTruncatedPath(out: *[MAX_DISCOVERY_DIAG_BYTES]u8, prefix_len: usize, path: []const u8) []const u8 {
    const max_len: usize = MAX_DISCOVERY_DIAG_BYTES - 1;
    var total: usize = @min(prefix_len, max_len);
    const rem: usize = max_len - total;
    if (path.len <= rem) {
        @memcpy(out[total .. total + path.len], path);
        total += path.len;
    } else if (rem > 3) {
        @memcpy(out[total .. total + 3], "...");
        total += 3;
        const tail_len = rem - 3;
        @memcpy(out[total .. total + tail_len], path[path.len - tail_len ..]);
        total += tail_len;
    } else if (rem > 0) {
        @memcpy(out[total .. total + rem], path[path.len - rem ..]);
        total += rem;
    }
    return sanitizeDiagInPlace(out, total);
}

fn setLastLoadDiag(kind: ?BackendKind, prefix: []const u8, path: []const u8) []const u8 {
    const max_len = MAX_DISCOVERY_DIAG_BYTES - 1;
    const p_len = @min(prefix.len, max_len);
    @memcpy(tl_last_load_diag_buf[0..p_len], prefix[0..p_len]);
    const diag = appendTruncatedPath(&tl_last_load_diag_buf, p_len, path);
    tl_last_load_diag_len = diag.len;
    tl_last_load_kind = kind;
    return diag;
}

/// Diagnostic produced by the most recent `loadBackendPlugin` call on this thread, or empty.
pub fn lastLoadError() []const u8 {
    return tl_last_load_diag_buf[0..tl_last_load_diag_len];
}

fn pluginIdentity(c_vt_opt: ?*const QsBackendVTable) struct {
    name: []const u8,
    version: []const u8,
    struct_size: ?u32,
} {
    const c_vt = c_vt_opt orelse return .{ .name = "<null>", .version = "<unknown>", .struct_size = null };
    const header_min_size: u32 = @offsetOf(QsBackendVTable, "version") + @sizeOf(?[*:0]const u8);
    const name = if (c_vt.struct_size >= header_min_size)
        if (c_vt.name) |n| std.mem.span(n) else "<null>"
    else
        "<unknown>";
    const version = if (c_vt.struct_size >= header_min_size)
        if (c_vt.version) |v| std.mem.span(v) else "<null>"
    else
        "<unknown>";
    return .{ .name = name, .version = version, .struct_size = c_vt.struct_size };
}

/// Single owner of which backend kinds are refused from dynamic plugin loading and why.
/// Lifting the refusal when the versioned backend plugin vtable lands is a one-line change here.
pub fn isRefusedPluginKind(kind: BackendKind) bool {
    return kind == .metal;
}

pub const REFUSED_PLUGIN_REASON =
    "Metal backend plugins are refused until the versioned vtable lands; remove the plugin to use the built-in Metal backend";

fn formatRefusedPluginDiag(
    out: *[MAX_DISCOVERY_DIAG_BYTES]u8,
    kind: BackendKind,
    stage: []const u8,
    id_opt: ?struct { name: []const u8, version: []const u8 },
    path: []const u8,
) []const u8 {
    var pbuf: [320]u8 = undefined;
    const prefix = if (id_opt) |id|
        std.fmt.bufPrint(
            &pbuf,
            "{s} backend plugin refused {s} (PluginRefused, plugin={s} version={s} host_abi={d}; {s}): ",
            .{ @tagName(kind), stage, id.name, id.version, QS_BACKEND_ABI_VERSION, REFUSED_PLUGIN_REASON },
        ) catch "backend plugin refused (PluginRefused): "
    else
        std.fmt.bufPrint(
            &pbuf,
            "{s} backend plugin refused {s} (PluginRefused, host_abi={d}; {s}): ",
            .{ @tagName(kind), stage, QS_BACKEND_ABI_VERSION, REFUSED_PLUGIN_REASON },
        ) catch "backend plugin refused (PluginRefused): ";
    const p_len = @min(prefix.len, MAX_DISCOVERY_DIAG_BYTES - 1);
    @memcpy(out[0..p_len], prefix[0..p_len]);
    return appendTruncatedPath(out, p_len, path);
}

/// Copy a failure diagnostic into a threadlocal buffer so callers can keep the slice
/// after releasing `g_mu` without racing a concurrent failure write.
fn copyDiagToThreadlocal(f: *const LoadFailure) []const u8 {
    const d = f.diag();
    const n = @min(d.len, tl_diag_buf.len - 1);
    @memcpy(tl_diag_buf[0..n], d[0..n]);
    tl_diag_buf[n] = 0;
    return tl_diag_buf[0..n];
}

/// Formats a non-empty, NUL-terminated backend load failure diagnostic into `out`.
/// When `path` does not fit alongside the prefix, truncates the leading directory portion
/// with `"..."` so the error name and trailing filename are always preserved.
pub fn formatLoadFailureDiag(out: *[MAX_DISCOVERY_DIAG_BYTES]u8, err: Error, path: []const u8) []const u8 {
    const max_len = MAX_DISCOVERY_DIAG_BYTES - 1;
    const prefix = std.fmt.bufPrint(out[0..max_len], "backend plugin load failed ({s}): ", .{@errorName(err)}) catch blk: {
        const fallback = "backend plugin load failed: ";
        @memcpy(out[0..fallback.len], fallback);
        break :blk out[0..fallback.len];
    };
    return appendTruncatedPath(out, prefix.len, path);
}

fn kindFailureErr(idx: usize) ?Error {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (g_kind_failures[idx]) |f| return f.err;
    return null;
}

fn kindFailureDiag(idx: usize) ?[]const u8 {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (g_kind_failures[idx]) |*f| return copyDiagToThreadlocal(f);
    return null;
}

fn findRemainingFailureLocked() ?LoadFailure {
    for (g_kind_failures) |opt_f| {
        if (opt_f) |f| return f;
    }
    return g_unclassified_failure;
}

/// Clears any recorded per-kind failure when a plugin of `kind` loads successfully.
/// Caller must hold `g_mu`.
fn clearKindFailureLocked(kind: BackendKind) void {
    const idx = @backingInt(kind);
    g_kind_failures[idx] = null;
    g_discovery_failures -|= g_kind_failure_counts[idx];
    g_kind_failure_counts[idx] = 0;
    if (g_first_failure) |f| {
        if (f.kind == kind) g_first_failure = findRemainingFailureLocked();
    }
    if (g_last_failure) |f| {
        if (f.kind == kind) g_last_failure = findRemainingFailureLocked();
    }
}

/// Populate `g_dyn_vtables[idx]` from `g_dyn_vtable_templates[idx]` under `g_mu`, clearing any
/// optional slot that the loaded C plugin left NULL so callers inspecting `vt.<optionalSlot>`
/// observe exact backend capability parity (derived from `SLOT_MAP`).
fn bindDynamicVTableLocked(kind: BackendKind, c_vt: *const QsBackendVTable) *const VTable {
    const idx = @backingInt(kind);
    var vt = g_dyn_vtable_templates[idx];
    inline for (SLOT_MAP) |row| {
        if (comptime isOptionalHalSlot(row)) {
            if (@field(c_vt, row.c_name) == null) {
                @field(vt, row.hal_name) = null;
            }
        }
    }
    g_dyn_vtables[idx] = vt;
    return &g_dyn_vtables[idx];
}

/// Single commit point for registering a loaded backend plugin VTable under `g_mu`.
/// Supersedes any earlier failure record for `kind` atomically with publishing the VTable.
fn commitLoadedVTableLocked(kind: BackendKind, c_vt: *const QsBackendVTable, handle: ?*anyopaque) void {
    const idx = @backingInt(kind);
    const dyn_vt = bindDynamicVTableLocked(kind, c_vt);
    @atomicStore(?*const QsBackendVTable, &g_c_vtables[idx], c_vt, .release);
    g_registered_vtables[idx] = dyn_vt;
    if (handle) |h| g_dl_handles[idx] = h;
    clearKindFailureLocked(kind);
}

fn recordLoadFailureWithDiag(kind: ?BackendKind, diag_text: []const u8, err: Error) void {
    var failure: LoadFailure = .{ .kind = kind, .err = err };
    const n = @min(diag_text.len, MAX_DISCOVERY_DIAG_BYTES - 1);
    @memcpy(failure.diag_buf[0..n], diag_text[0..n]);
    const clean = sanitizeDiagInPlace(&failure.diag_buf, n);
    failure.diag_len = clean.len;
    {
        _ = std.c.pthread_mutex_lock(&g_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_mu);
        if (kind) |k| {
            const idx = @backingInt(k);
            // A failed load attempt for a kind that is already loaded must not poison
            // the live backend slot; keep only the most recent diagnostic.
            if (g_registered_vtables[idx] != null) {
                g_last_failure = failure;
            } else {
                g_discovery_failures += 1;
                g_kind_failure_counts[idx] += 1;
                if (g_first_failure == null) g_first_failure = failure;
                g_last_failure = failure;
                if (g_kind_failures[idx] == null) g_kind_failures[idx] = failure;
            }
        } else {
            g_discovery_failures += 1;
            if (g_first_failure == null) g_first_failure = failure;
            if (g_unclassified_failure == null) g_unclassified_failure = failure;
            g_last_failure = failure;
        }
    }
    std.debug.print("[quicksilver] {s}\n", .{failure.diag()});
}

fn recordLoadFailure(kind: ?BackendKind, path: []const u8, err: Error) void {
    var buf: [MAX_DISCOVERY_DIAG_BYTES]u8 = @splat(0);
    const diag = formatLoadFailureDiag(&buf, err, path);
    recordLoadFailureWithDiag(kind, diag, err);
}

fn mapInitRc(rc: c_int) Error {
    return switch (rc) {
        QS_BACKEND_INIT_ERR_CONFIG => Error.InvalidEnvValue,
        QS_BACKEND_INIT_ERR_DEVICE_INFO => Error.DeviceInfoFailed,
        QS_BACKEND_INIT_ERR_UNSUPPORTED => Error.UnsupportedOperation,
        else => Error.NoMetalDevice,
    };
}

fn mapInitErr(err: Error) c_int {
    return switch (err) {
        Error.InvalidEnvValue => QS_BACKEND_INIT_ERR_CONFIG,
        Error.DeviceInfoFailed => QS_BACKEND_INIT_ERR_DEVICE_INFO,
        Error.UnsupportedOperation => QS_BACKEND_INIT_ERR_UNSUPPORTED,
        else => QS_BACKEND_INIT_ERR_NO_DEVICE,
    };
}

fn mapReplayRc(rc: c_int) Error!void {
    return switch (rc) {
        QS_BACKEND_RC_OK => {},
        QS_BACKEND_RC_SLOT_OVERFLOW => Error.BufferSlotOverflow,
        QS_BACKEND_RC_BAD_SHAPE => Error.InvalidShape,
        QS_BACKEND_RC_BAD_ARG => Error.EncoderBeginFailed,
        else => Error.EncoderBeginFailed,
    };
}

fn mapReplayErr(err: Error) c_int {
    return switch (err) {
        Error.BufferSlotOverflow => QS_BACKEND_RC_SLOT_OVERFLOW,
        Error.InvalidShape => QS_BACKEND_RC_BAD_SHAPE,
        else => QS_BACKEND_RC_BAD_ARG,
    };
}

/// Generates the single Zig `hal.VTable` trampoline function for `row`, bound exclusively
/// to `QsBackendVTable.<row.c_name>` so cross-wiring same-signature slots is impossible.
fn dynSlotAdapter(comptime kind: BackendKind, comptime row: SlotMapping) @FieldType(VTable, row.hal_name) {
    const idx = @backingInt(kind);
    const missing_err = if (comptime isOptionalHalSlot(row)) Error.UnsupportedOperation else Error.PluginAbiMismatch;
    const SlotFn = @FieldType(QsBackendVTable, row.c_name);
    const S = struct {
        inline fn cvt() ?*const QsBackendVTable {
            return @atomicLoad(?*const QsBackendVTable, &g_c_vtables[idx], .acquire);
        }
        inline fn slotFn(c: *const QsBackendVTable) SlotFn {
            return @field(c, row.c_name);
        }
        fn requireC() Error!*const QsBackendVTable {
            if (cvt()) |c| return c;
            if (kindFailureErr(idx)) |e| return e;
            return Error.UnsupportedOperation;
        }
        fn callDeviceInitDefault(cfg: BackendConfig, out_info: *DeviceInfo) Error!*anyopaque {
            const c = try requireC();
            const f = slotFn(c) orelse return missing_err;
            const c_cfg: QsBackendConfig = .{ .flags = cfg.flags };
            var ci: QsBackendDeviceInfo = .{};
            var raw: ?*anyopaque = null;
            const rc = f(&c_cfg, &ci, &raw);
            if (rc != QS_BACKEND_INIT_OK) return mapInitRc(rc);
            out_info.* = .{
                .backend = kind,
                .name_buf = ci.name,
                .name_len = std.mem.indexOfScalar(u8, &ci.name, 0) orelse ci.name.len,
                .max_buffer_bytes = ci.max_buffer_bytes,
                .recommended_working_set_bytes = ci.recommended_working_set_bytes,
                .shared_mem_per_block_bytes = ci.shared_mem_per_block_bytes,
                .max_threads_per_block = ci.max_threads_per_block,
                .warp_size = ci.warp_size,
                .api_version = ci.api_version,
                .has_unified_memory = ci.has_unified_memory != 0,
                .matrix_accel = std.enums.fromInt(hal.MatrixAccel, ci.matrix_accel) orelse .none,
            };
            return raw orelse Error.NoMetalDevice;
        }
        fn callVoid1(a: *anyopaque) void {
            if (cvt()) |c| if (slotFn(c)) |f| f(a);
        }
        fn callDeviceArchName(dev: *anyopaque, out: []u8) []const u8 {
            if (out.len == 0) return "";
            const c = cvt() orelse return "";
            const f = slotFn(c) orelse return "";
            const n = f(dev, out.ptr, out.len);
            if (n <= 0) return "";
            const len: usize = @min(@as(usize, @intCast(n)), out.len - 1);
            return out[0..len];
        }
        fn callCreateHandle(parent: *anyopaque) Error!*anyopaque {
            const c = try requireC();
            const f = slotFn(c) orelse return missing_err;
            var raw: ?*anyopaque = null;
            if (f(parent, &raw) != 0) return row.fail_err.?;
            return raw orelse row.fail_err.?;
        }
        fn callVoid2(a: *anyopaque, b: *anyopaque) void {
            if (cvt()) |c| if (slotFn(c)) |f| f(a, b);
        }
        fn callBufferAlloc(dev: *anyopaque, len: usize, domain: MemoryDomain) Error!RawBuffer {
            const c = try requireC();
            const f = slotFn(c) orelse return missing_err;
            var rb: QsBackendRawBuffer = .{};
            if (f(dev, len, @backingInt(domain), &rb) != 0) return Error.BufferAllocFailed;
            return .{
                .raw = rb.raw orelse return Error.BufferAllocFailed,
                .host_ptr = rb.host_ptr,
                .len = rb.len,
                .domain = std.enums.fromInt(MemoryDomain, rb.domain) orelse domain,
            };
        }
        fn callBufferWrap(dev: *anyopaque, ptr: *anyopaque, len: usize) Error!*anyopaque {
            const c = try requireC();
            const f = slotFn(c) orelse return missing_err;
            var raw: ?*anyopaque = null;
            if (f(dev, ptr, len, &raw) != 0) return Error.BufferWrapFailed;
            return raw orelse Error.BufferWrapFailed;
        }
        fn callBufferRetain(buf: *anyopaque) ?*anyopaque {
            const c = cvt() orelse return null;
            const f = slotFn(c) orelse return null;
            return f(buf);
        }
        fn callCopyH2D(s: *anyopaque, dst_buf: *anyopaque, dst_off: usize, src: []const u8) Error!void {
            const c = try requireC();
            const f = slotFn(c) orelse return missing_err;
            if (f(s, dst_buf, dst_off, src.ptr, src.len) != 0) return Error.CommandBufferExecutionFailed;
        }
        fn callCopyD2H(s: *anyopaque, dst: []u8, src_buf: *anyopaque, src_off: usize) Error!void {
            const c = try requireC();
            const f = slotFn(c) orelse return missing_err;
            if (f(s, dst.ptr, dst.len, src_buf, src_off) != 0) return Error.CommandBufferExecutionFailed;
        }
        fn callKernelCompile(dev: *anyopaque, lang: KernelLanguage, src: []const u8, fn_z: [:0]const u8, mm: MathMode) Error!CompiledKernel {
            const c = try requireC();
            const f = slotFn(c) orelse return missing_err;
            var ck: QsBackendCompiledKernel = .{};
            if (f(dev, @backingInt(lang), src.ptr, src.len, fn_z.ptr, @backingInt(mm), &ck) != 0) {
                return Error.PipelineCompileFailed;
            }
            return .{
                .raw = ck.raw orelse return Error.PipelineCompileFailed,
                .max_threads_per_block = ck.max_threads_per_block,
                .warp_size = ck.warp_size,
            };
        }
        fn callKernelCompileFc(dev: *anyopaque, lang: KernelLanguage, src: []const u8, fn_z: [:0]const u8, mm: MathMode, constants: []const FnConstant) Error!CompiledKernel {
            const c = try requireC();
            const f = slotFn(c) orelse return missing_err;
            var ck: QsBackendCompiledKernel = .{};
            const raw: [*]const QsBackendFnConstant = @ptrCast(constants.ptr);
            if (f(dev, @backingInt(lang), src.ptr, src.len, fn_z.ptr, @backingInt(mm), raw, @intCast(constants.len), &ck) != 0) {
                return Error.PipelineCompileFailed;
            }
            return .{
                .raw = ck.raw orelse return Error.PipelineCompileFailed,
                .max_threads_per_block = ck.max_threads_per_block,
                .warp_size = ck.warp_size,
            };
        }
        fn callEventValue(ev: *anyopaque) u64 {
            const c = cvt() orelse return 0;
            const f = slotFn(c) orelse return 0;
            return f(ev);
        }
        fn callEventSignalCpu(ev: *anyopaque, val: u64) void {
            if (cvt()) |c| if (slotFn(c)) |f| f(ev, val);
        }
        fn callCmdBegin(s: *anyopaque, unretained: bool) Error!*anyopaque {
            const c = try requireC();
            const f = slotFn(c) orelse return missing_err;
            var raw: ?*anyopaque = null;
            if (f(s, if (unretained) 1 else 0, &raw) != 0) return Error.CommandBufferBeginFailed;
            return raw orelse Error.CommandBufferBeginFailed;
        }
        fn callCmdEventOp(cmd: *anyopaque, ev: *anyopaque, val: u64) Error!void {
            const c = try requireC();
            const f = slotFn(c) orelse return missing_err;
            if (f(cmd, ev, val) != 0) return Error.SharedEventOpFailed;
        }
        fn callEncSetBuffer(enc: *anyopaque, buf: *anyopaque, off: usize, slot: u32) void {
            if (cvt()) |c| if (slotFn(c)) |f| f(enc, buf, off, slot);
        }
        fn callEncSetBuffers(enc: *anyopaque, bufs: [*]const *anyopaque, offsets: [*]const usize, start_slot: u32, count: u32) Error!void {
            const c = try requireC();
            const f = slotFn(c) orelse return missing_err;
            return mapReplayRc(f(enc, bufs, offsets, start_slot, count));
        }
        fn callEncReplayBatch(
            enc: *anyopaque,
            cmds: [*]const ReplayCmd,
            n_cmds: u32,
            binds: [*]const ReplayBind,
            n_binds: u32,
            bytes_pool: ?[*]const u8,
            bytes_pool_len: usize,
            patches: ?[*]const ReplayPatchTensor,
            n_patches: u32,
            barrier_mode: u8,
        ) Error!void {
            const c = try requireC();
            const f = slotFn(c) orelse return missing_err;
            return mapReplayRc(f(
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
            ));
        }
        fn callEncSetBytes(enc: *anyopaque, ptr: *const anyopaque, len: usize, slot: u32) void {
            if (cvt()) |c| if (slotFn(c)) |f| f(enc, ptr, len, slot);
        }
        fn callEncSetSharedMem(enc: *anyopaque, len: usize, slot: u32) void {
            if (cvt()) |c| if (slotFn(c)) |f| f(enc, len, slot);
        }
        fn callEncLaunch(enc: *anyopaque, g: [3]u32, b: [3]u32) void {
            if (cvt()) |c| if (slotFn(c)) |f| f(enc, g[0], g[1], g[2], b[0], b[1], b[2]);
        }
        fn callCmdAddCompletedHandler(cmd: *anyopaque, fn_ptr: CmdCompletedFn, ctx: ?*anyopaque) Error!void {
            const c = try requireC();
            const f = slotFn(c) orelse return missing_err;
            if (f(cmd, fn_ptr, ctx) != 0) return Error.CommandBufferCommitFailed;
        }
        fn callCmdCommitAsync(cmd: *anyopaque) Error!void {
            const c = try requireC();
            const f = slotFn(c) orelse return missing_err;
            if (f(cmd) != 0) return Error.CommandBufferCommitFailed;
        }
        fn callCmdTiming(cmd: *anyopaque) Error!Timing {
            const c = try requireC();
            const f = slotFn(c) orelse return missing_err;
            var t: QsBackendTiming = .{};
            if (f(cmd, &t) != 0) return Error.CommandBufferExecutionFailed;
            return .{ .start_s = t.start_s, .end_s = t.end_s };
        }
        fn callLastError() []const u8 {
            if (cvt()) |c| {
                if (slotFn(c)) |f| return std.mem.span(f());
            }
            if (kindFailureDiag(idx)) |d| return d;
            return "quicksilver backend extension not loaded";
        }
    };
    return switch (row.shape) {
        .device_init_default => S.callDeviceInitDefault,
        .void_1 => S.callVoid1,
        .device_arch_name => S.callDeviceArchName,
        .create_handle => S.callCreateHandle,
        .void_2 => S.callVoid2,
        .buffer_alloc => S.callBufferAlloc,
        .buffer_wrap => S.callBufferWrap,
        .buffer_retain => S.callBufferRetain,
        .copy_h2d => S.callCopyH2D,
        .copy_d2h => S.callCopyD2H,
        .kernel_compile => S.callKernelCompile,
        .kernel_compile_fc => S.callKernelCompileFc,
        .event_value => S.callEventValue,
        .event_signal_cpu => S.callEventSignalCpu,
        .cmd_begin => S.callCmdBegin,
        .cmd_event_op => S.callCmdEventOp,
        .enc_set_buffer => S.callEncSetBuffer,
        .enc_set_buffers => S.callEncSetBuffers,
        .enc_replay_batch => S.callEncReplayBatch,
        .enc_set_bytes => S.callEncSetBytes,
        .enc_set_shared_mem => S.callEncSetSharedMem,
        .enc_launch => S.callEncLaunch,
        .cmd_add_completed_handler => S.callCmdAddCompletedHandler,
        .cmd_commit_async => S.callCmdCommitAsync,
        .cmd_timing => S.callCmdTiming,
        .last_error => S.callLastError,
    };
}

/// Comptime-generated Zig `hal.VTable` trampoline forwarding directly into the dynamically
/// loaded C ABI `QsBackendVTable` for backend slot `kind`, derived solely from `SLOT_MAP`.
fn makeDynamicVTable(comptime kind: BackendKind) VTable {
    var out: VTable = undefined;
    out.kind = kind;
    inline for (SLOT_MAP) |row| {
        @field(out, row.hal_name) = dynSlotAdapter(kind, row);
    }
    return out;
}

const g_dyn_vtable_templates = [NUM_KINDS]VTable{
    makeDynamicVTable(.metal),
    makeDynamicVTable(.cuda),
    makeDynamicVTable(.hip),
    makeDynamicVTable(.rdna4_hsa),
};

var g_dyn_vtables: [NUM_KINDS]VTable = g_dyn_vtable_templates;

/// Generates the single C ABI exporter function for `row`, bound exclusively to
/// `hal.VTable.<row.hal_name>` so cross-wiring same-signature slots is impossible.
fn expSlotAdapter(comptime vt: *const VTable, comptime row: SlotMapping) @FieldType(QsBackendVTable, row.c_name) {
    const raw_field = @field(vt, row.hal_name);
    const hal_fn = if (comptime isOptionalHalSlot(row))
        raw_field orelse return null
    else
        raw_field;
    const S = struct {
        threadlocal var err_buf: [256]u8 = @splat(0);

        fn callDeviceInitDefault(cfg_opt: ?*const QsBackendConfig, out_info: *QsBackendDeviceInfo, out_dev: *?*anyopaque) callconv(.c) c_int {
            const c_cfg = cfg_opt orelse return QS_BACKEND_INIT_ERR_CONFIG;
            var di: DeviceInfo = .{};
            const raw = hal_fn(.{ .flags = c_cfg.flags }, &di) catch |err| return mapInitErr(err);
            out_info.* = .{
                .backend = @backingInt(vt.kind),
                .name = di.name_buf,
                .max_buffer_bytes = di.max_buffer_bytes,
                .recommended_working_set_bytes = di.recommended_working_set_bytes,
                .shared_mem_per_block_bytes = di.shared_mem_per_block_bytes,
                .max_threads_per_block = di.max_threads_per_block,
                .warp_size = di.warp_size,
                .api_version = di.api_version,
                .has_unified_memory = if (di.has_unified_memory) 1 else 0,
                .matrix_accel = @backingInt(di.matrix_accel),
            };
            out_dev.* = raw;
            return QS_BACKEND_INIT_OK;
        }
        fn callVoid1(a: *anyopaque) callconv(.c) void {
            hal_fn(a);
        }
        fn callDeviceArchName(d: *anyopaque, out_buf_opt: ?[*]u8, cap: usize) callconv(.c) c_int {
            const out_buf = out_buf_opt orelse return -1;
            if (cap == 0) return -1;
            const s = hal_fn(d, out_buf[0..cap]);
            if (s.len == 0) {
                out_buf[0] = 0;
                return 0;
            }
            const n = @min(s.len, cap - 1);
            if (s.ptr != out_buf) {
                @memcpy(out_buf[0..n], s[0..n]);
            }
            out_buf[n] = 0;
            return @intCast(@min(n, @as(usize, std.math.maxInt(c_int))));
        }
        fn callCreateHandle(parent: *anyopaque, out_h: *?*anyopaque) callconv(.c) c_int {
            out_h.* = hal_fn(parent) catch return -1;
            return 0;
        }
        fn callVoid2(a: *anyopaque, b: *anyopaque) callconv(.c) void {
            hal_fn(a, b);
        }
        fn callBufferAlloc(d: *anyopaque, len: usize, dom: u8, out_b: *QsBackendRawBuffer) callconv(.c) c_int {
            const md = std.enums.fromInt(MemoryDomain, dom) orelse return -1;
            const rb = hal_fn(d, len, md) catch return -1;
            out_b.* = .{ .raw = rb.raw, .host_ptr = rb.host_ptr, .len = rb.len, .domain = @backingInt(rb.domain) };
            return 0;
        }
        fn callBufferWrap(d: *anyopaque, ptr: *anyopaque, len: usize, out_b: *?*anyopaque) callconv(.c) c_int {
            out_b.* = hal_fn(d, ptr, len) catch return -1;
            return 0;
        }
        fn callBufferRetain(b: *anyopaque) callconv(.c) ?*anyopaque {
            return hal_fn(b);
        }
        fn callCopyH2D(s: *anyopaque, dst: *anyopaque, off: usize, src: [*]const u8, len: usize) callconv(.c) c_int {
            hal_fn(s, dst, off, src[0..len]) catch return -1;
            return 0;
        }
        fn callCopyD2H(s: *anyopaque, dst: [*]u8, len: usize, src: *anyopaque, off: usize) callconv(.c) c_int {
            hal_fn(s, dst[0..len], src, off) catch return -1;
            return 0;
        }
        fn callKernelCompile(d: *anyopaque, lang_u: u8, src: [*]const u8, src_len: usize, fn_z: [*:0]const u8, mm_i: i32, out_k: *QsBackendCompiledKernel) callconv(.c) c_int {
            const lang = std.enums.fromInt(KernelLanguage, lang_u) orelse return -1;
            const mm = std.enums.fromInt(MathMode, mm_i) orelse return -1;
            const ck = hal_fn(d, lang, src[0..src_len], std.mem.span(fn_z), mm) catch return -1;
            out_k.* = .{ .raw = ck.raw, .max_threads_per_block = ck.max_threads_per_block, .warp_size = ck.warp_size };
            return 0;
        }
        fn callKernelCompileFc(d: *anyopaque, lang_u: u8, src: [*]const u8, src_len: usize, fn_z: [*:0]const u8, mm_i: i32, cs_opt: ?[*]const QsBackendFnConstant, n_cs: u32, out_k: *QsBackendCompiledKernel) callconv(.c) c_int {
            const lang = std.enums.fromInt(KernelLanguage, lang_u) orelse return -1;
            const mm = std.enums.fromInt(MathMode, mm_i) orelse return -1;
            const cs = cs_opt orelse return -1;
            if (n_cs == 0) return -1;
            var fc: hal.FnConstants = .{};
            for (cs[0..n_cs]) |c| {
                const kind = std.enums.fromInt(hal.FnConstantKind, c.kind) orelse return -1;
                fc.put(.{ .index = c.index, .kind = kind, .value = c.value }) catch return -1;
            }
            const ck = hal_fn(d, lang, src[0..src_len], std.mem.span(fn_z), mm, fc.slice()) catch return -1;
            out_k.* = .{ .raw = ck.raw, .max_threads_per_block = ck.max_threads_per_block, .warp_size = ck.warp_size };
            return 0;
        }
        fn callEventValue(e: *anyopaque) callconv(.c) u64 {
            return hal_fn(e);
        }
        fn callEventSignalCpu(e: *anyopaque, v: u64) callconv(.c) void {
            hal_fn(e, v);
        }
        fn callCmdBegin(s: *anyopaque, unret: c_int, out_c: *?*anyopaque) callconv(.c) c_int {
            out_c.* = hal_fn(s, unret != 0) catch return -1;
            return 0;
        }
        fn callCmdEventOp(c: *anyopaque, e: *anyopaque, v: u64) callconv(.c) c_int {
            hal_fn(c, e, v) catch return -1;
            return 0;
        }
        fn callEncSetBuffer(e: *anyopaque, b: *anyopaque, off: usize, slot: u32) callconv(.c) void {
            hal_fn(e, b, off, slot);
        }
        fn callEncSetBuffers(e: *anyopaque, bufs_opt: ?[*]const *anyopaque, offs_opt: ?[*]const usize, start_slot: u32, count: u32) callconv(.c) c_int {
            if (count == 0) {
                var empty_bufs: [1]*anyopaque = undefined;
                var empty_offs: [1]usize = undefined;
                hal_fn(e, &empty_bufs, &empty_offs, start_slot, 0) catch |err| return mapReplayErr(err);
                return QS_BACKEND_RC_OK;
            }
            const bufs = bufs_opt orelse return QS_BACKEND_RC_BAD_ARG;
            const offs = offs_opt orelse return QS_BACKEND_RC_BAD_ARG;
            hal_fn(e, bufs, offs, start_slot, count) catch |err| return mapReplayErr(err);
            return QS_BACKEND_RC_OK;
        }
        fn callEncReplayBatch(
            e: *anyopaque,
            cmds_opt: ?[*]const ReplayCmd,
            n_cmds: u32,
            binds_opt: ?[*]const ReplayBind,
            n_binds: u32,
            bytes_pool: ?[*]const u8,
            bytes_pool_len: usize,
            patches: ?[*]const ReplayPatchTensor,
            n_patches: u32,
            barrier_mode: u8,
        ) callconv(.c) c_int {
            if (barrier_mode > QS_BACKEND_BARRIER_ALL) return QS_BACKEND_RC_BAD_SHAPE;
            if (n_cmds == 0) return QS_BACKEND_RC_OK;
            const cmds = cmds_opt orelse return QS_BACKEND_RC_BAD_ARG;
            var empty_bind: [1]ReplayBind = undefined;
            const binds: [*]const ReplayBind = if (n_binds == 0)
                &empty_bind
            else
                binds_opt orelse return QS_BACKEND_RC_BAD_ARG;
            hal_fn(e, cmds, n_cmds, binds, n_binds, bytes_pool, bytes_pool_len, patches, n_patches, barrier_mode) catch |err| return mapReplayErr(err);
            return QS_BACKEND_RC_OK;
        }
        fn callEncSetBytes(e: *anyopaque, ptr: *const anyopaque, len: usize, slot: u32) callconv(.c) void {
            hal_fn(e, ptr, len, slot);
        }
        fn callEncSetSharedMem(e: *anyopaque, len: usize, slot: u32) callconv(.c) void {
            hal_fn(e, len, slot);
        }
        fn callEncLaunch(e: *anyopaque, gx: u32, gy: u32, gz: u32, bx: u32, by: u32, bz: u32) callconv(.c) void {
            hal_fn(e, .{ gx, gy, gz }, .{ bx, by, bz });
        }
        fn callCmdAddCompletedHandler(c: *anyopaque, fn_ptr: CmdCompletedFn, ctx: ?*anyopaque) callconv(.c) c_int {
            hal_fn(c, fn_ptr, ctx) catch return -1;
            return 0;
        }
        fn callCmdCommitAsync(c: *anyopaque) callconv(.c) c_int {
            hal_fn(c) catch return -1;
            return 0;
        }
        fn callCmdTiming(c: *anyopaque, out_t: *QsBackendTiming) callconv(.c) c_int {
            const t = hal_fn(c) catch return -1;
            out_t.* = .{ .start_s = t.start_s, .end_s = t.end_s };
            return 0;
        }
        fn callLastError() callconv(.c) [*:0]const u8 {
            const msg = hal_fn();
            const n = @min(msg.len, err_buf.len - 1);
            @memcpy(err_buf[0..n], msg[0..n]);
            err_buf[n] = 0;
            return @ptrCast(&err_buf);
        }
    };
    return switch (row.shape) {
        .device_init_default => S.callDeviceInitDefault,
        .void_1 => S.callVoid1,
        .device_arch_name => S.callDeviceArchName,
        .create_handle => S.callCreateHandle,
        .void_2 => S.callVoid2,
        .buffer_alloc => S.callBufferAlloc,
        .buffer_wrap => S.callBufferWrap,
        .buffer_retain => S.callBufferRetain,
        .copy_h2d => S.callCopyH2D,
        .copy_d2h => S.callCopyD2H,
        .kernel_compile => S.callKernelCompile,
        .kernel_compile_fc => S.callKernelCompileFc,
        .event_value => S.callEventValue,
        .event_signal_cpu => S.callEventSignalCpu,
        .cmd_begin => S.callCmdBegin,
        .cmd_event_op => S.callCmdEventOp,
        .enc_set_buffer => S.callEncSetBuffer,
        .enc_set_buffers => S.callEncSetBuffers,
        .enc_replay_batch => S.callEncReplayBatch,
        .enc_set_bytes => S.callEncSetBytes,
        .enc_set_shared_mem => S.callEncSetSharedMem,
        .enc_launch => S.callEncLaunch,
        .cmd_add_completed_handler => S.callCmdAddCompletedHandler,
        .cmd_commit_async => S.callCmdCommitAsync,
        .cmd_timing => S.callCmdTiming,
        .last_error => S.callLastError,
    };
}

/// Build a C ABI `QsBackendVTable` exporter from any Zig `hal.VTable` (used by all 4
/// standalone backend extension `.dylib`/`.so` packages: `quickmetal`, `quickcuda`, `quickrdna4`, `quickhip`).
/// Derived solely from `SLOT_MAP`.
pub fn exportZigVTable(
    comptime vt: *const VTable,
    comptime pkg_name: [:0]const u8,
    comptime pkg_version: [:0]const u8,
) QsBackendVTable {
    var out: QsBackendVTable = undefined;
    out.struct_size = @sizeOf(QsBackendVTable);
    out.kind = @backingInt(vt.kind);
    out.name = pkg_name.ptr;
    out.version = pkg_version.ptr;
    inline for (SLOT_MAP) |row| {
        @field(out, row.c_name) = expSlotAdapter(vt, row);
    }
    return out;
}

// ── Comptime VTable Parity & Zero-Default Proof (PG-V1 / F9a, F9b) ───────────────────────────────
comptime {
    @setEvalBranchQuota(100_000);
    const hal_info = @typeInfo(VTable).@"struct";
    const c_info = @typeInfo(QsBackendVTable).@"struct";

    // 1. Zero default values on `hal.VTable` and `QsBackendVTable` so every literal names every slot.
    for (hal_info.field_names, hal_info.field_attrs) |fname, fattr| {
        if (fattr.default_value_ptr != null) {
            @compileError("hal.VTable." ++ fname ++ " must not have a default value");
        }
    }
    for (c_info.field_names, c_info.field_attrs) |fname, fattr| {
        if (fattr.default_value_ptr != null) {
            @compileError("QsBackendVTable." ++ fname ++ " must not have a default value");
        }
    }

    // 2. Exact bijection: hal.VTable (minus `kind`) <-> SLOT_MAP <-> QsBackendVTable (minus 4 header fields).
    var hal_fn_count: usize = 0;
    for (hal_info.field_names) |fname| {
        if (std.mem.eql(u8, fname, "kind")) continue;
        hal_fn_count += 1;
        var matches: usize = 0;
        for (SLOT_MAP) |m| {
            if (std.mem.eql(u8, m.hal_name, fname)) matches += 1;
        }
        if (matches != 1) {
            @compileError("hal.VTable." ++ fname ++ " must appear exactly once in SLOT_MAP");
        }
    }
    if (hal_fn_count != SLOT_MAP.len) {
        @compileError("SLOT_MAP count does not match hal.VTable function slot count");
    }

    var c_fn_count: usize = 0;
    for (c_info.field_names) |fname| {
        if (std.mem.eql(u8, fname, "struct_size") or
            std.mem.eql(u8, fname, "kind") or
            std.mem.eql(u8, fname, "name") or
            std.mem.eql(u8, fname, "version"))
        {
            continue;
        }
        c_fn_count += 1;
        var matches: usize = 0;
        for (SLOT_MAP) |m| {
            if (std.mem.eql(u8, m.c_name, fname)) matches += 1;
        }
        if (matches != 1) {
            @compileError("QsBackendVTable." ++ fname ++ " must appear exactly once in SLOT_MAP");
        }
    }
    if (c_fn_count != SLOT_MAP.len) {
        @compileError("SLOT_MAP count does not match QsBackendVTable function slot count");
    }

    // 3. Both `makeDynamicVTable` and `exportZigVTable` must forward every slot in SLOT_MAP.
    //    Dropping or nulling any forwarded slot in either trampoline is a compile error (T1).
    const full_dyn = g_dyn_vtable_templates[@backingInt(BackendKind.metal)];
    const full_c = exportZigVTable(&g_dyn_vtable_templates[@backingInt(BackendKind.metal)], "comptime-check", "0.0.0");
    for (SLOT_MAP) |row| {
        if (isOptionalHalSlot(row)) {
            if (@field(full_dyn, row.hal_name) == null) {
                @compileError("makeDynamicVTable dropped slot hal.VTable." ++ row.hal_name);
            }
        }
        if (@field(full_c, row.c_name) == null) {
            @compileError("exportZigVTable dropped slot QsBackendVTable." ++ row.c_name);
        }
    }
}

/// Infers the backend kind from a library path's basename (`.dylib` / `.so`).
pub fn inferBackendKindFromPath(path: []const u8) ?BackendKind {
    const basename = if (std.mem.lastIndexOfScalar(u8, path, '/')) |slash| path[slash + 1 ..] else path;
    const suffix = if (std.mem.endsWith(u8, basename, ".dylib"))
        ".dylib"
    else if (std.mem.endsWith(u8, basename, ".so"))
        ".so"
    else if (builtin.os.tag == .macos)
        ".dylib"
    else
        ".so";
    return backendKindForLibFilename(basename, suffix);
}

/// Dynamically load a backend extension shared library (`.dylib` / `.so`) exporting
/// `qs_backend_plugin_init` and register its `QsBackendVTable` into the active registry.
///
/// A library with a Metal plugin filename (`libquickmetal.dylib` / `libquickmetal.so`)
/// is refused with `Error.PluginRefused` before it is loaded; any other library that
/// reports `.metal` kind is refused with `Error.PluginRefused` after
/// `qs_backend_plugin_init` returns and is never registered. CUDA, HIP, and RDNA4
/// plugins remain unaffected.
pub fn loadBackendPlugin(path_z: [:0]const u8) Error!BackendKind {
    clearLastLoadDiag();
    fsopen.checkLoadable(std.heap.c_allocator, path_z, .{
        .source = .typed,
        .max_bytes = std.math.maxInt(usize),
    }) catch return Error.PluginLoadFailed;

    // Refuse plugins whose filename identifies a refused backend kind BEFORE `dlopen` so
    // their image constructors and `qs_backend_plugin_init` never execute.
    if (inferBackendKindFromPath(path_z)) |inferred| {
        if (isRefusedPluginKind(inferred)) {
            const diag = formatRefusedPluginDiag(&tl_last_load_diag_buf, inferred, "before dlopen", null, path_z);
            tl_last_load_diag_len = diag.len;
            tl_last_load_kind = inferred;
            return Error.PluginRefused;
        }
    }

    const handle = std.c.dlopen(path_z.ptr, if (comptime builtin.os.tag == .linux) .{ .LAZY = true } else .{ .LAZY = true, .LOCAL = true }) orelse {
        return Error.PluginLoadFailed;
    };
    const sym = std.c.dlsym(handle, "qs_backend_plugin_init") orelse {
        _ = std.c.dlclose(handle);
        return Error.PluginLoadFailed;
    };
    const init_fn: QsBackendPluginInitFn = @ptrCast(@alignCast(sym));
    var c_vt_opt: ?*const QsBackendVTable = null;
    var abi_ver: u32 = 0;
    const init_rc = init_fn(&c_vt_opt, &abi_ver);
    const id = pluginIdentity(c_vt_opt);
    const host_size: u32 = @sizeOf(QsBackendVTable);
    const inferred_kind = inferBackendKindFromPath(path_z);

    // Check refused kind BEFORE init_rc, abi_ver, and struct_size checks so any library
    // reporting a refused kind returns `PluginRefused` (not `PluginAbiMismatch`) as soon as
    // the vtable pointer is non-null and `struct_size` covers the header's `kind` field.
    // Never `dlclose` after `qs_backend_plugin_init` has run (process-lifetime residency invariant).
    const kind_header_min_size: u32 = @offsetOf(QsBackendVTable, "kind") + @sizeOf(u8);
    if (c_vt_opt) |c_vt| {
        if (c_vt.struct_size >= kind_header_min_size) {
            if (std.enums.fromInt(BackendKind, c_vt.kind)) |reported_kind| {
                if (isRefusedPluginKind(reported_kind)) {
                    const diag = formatRefusedPluginDiag(
                        &tl_last_load_diag_buf,
                        reported_kind,
                        "after init",
                        .{ .name = id.name, .version = id.version },
                        path_z,
                    );
                    tl_last_load_diag_len = diag.len;
                    tl_last_load_kind = reported_kind;
                    return Error.PluginRefused;
                }
            }
        }
    }

    if (init_rc != 0) {
        var pbuf: [320]u8 = undefined;
        const prefix = std.fmt.bufPrint(
            &pbuf,
            "backend plugin init failed (PluginAbiMismatch, plugin={s} version={s} rc={d} plugin_abi={d} host_abi={d}; rebuild plugin or remove it): ",
            .{ id.name, id.version, init_rc, abi_ver, QS_BACKEND_ABI_VERSION },
        ) catch "backend plugin init failed (PluginAbiMismatch): ";
        _ = setLastLoadDiag(inferred_kind, prefix, path_z);
        _ = std.c.dlclose(handle);
        return Error.PluginAbiMismatch;
    }
    if (abi_ver != QS_BACKEND_ABI_VERSION) {
        var pbuf: [320]u8 = undefined;
        const plugin_size = id.struct_size orelse 0;
        const prefix = std.fmt.bufPrint(
            &pbuf,
            "backend plugin ABI mismatch (PluginAbiMismatch, plugin={s} version={s} plugin_abi={d} host_abi={d} plugin_size={d} host_size={d}; rebuild plugin or remove it): ",
            .{ id.name, id.version, abi_ver, QS_BACKEND_ABI_VERSION, plugin_size, host_size },
        ) catch "backend plugin ABI mismatch (PluginAbiMismatch): ";
        _ = setLastLoadDiag(inferred_kind, prefix, path_z);
        _ = std.c.dlclose(handle);
        return Error.PluginAbiMismatch;
    }
    const c_vt = c_vt_opt orelse {
        var pbuf: [320]u8 = undefined;
        const prefix = std.fmt.bufPrint(
            &pbuf,
            "backend plugin returned null vtable (PluginAbiMismatch, plugin_abi={d} host_abi={d} host_size={d}; rebuild plugin or remove it): ",
            .{ abi_ver, QS_BACKEND_ABI_VERSION, host_size },
        ) catch "backend plugin returned null vtable (PluginAbiMismatch): ";
        _ = setLastLoadDiag(inferred_kind, prefix, path_z);
        _ = std.c.dlclose(handle);
        return Error.PluginAbiMismatch;
    };
    var vdiag: [MAX_DISCOVERY_DIAG_BYTES]u8 = @splat(0);
    const kind = validatePluginVTable(c_vt, null, &vdiag) catch |err| {
        const vmsg = std.mem.sliceTo(&vdiag, 0);
        var pbuf: [MAX_DISCOVERY_DIAG_BYTES]u8 = undefined;
        const prefix = std.fmt.bufPrint(&pbuf, "{s}: ", .{vmsg}) catch "backend plugin validation failed (PluginAbiMismatch): ";
        const diag_kind = if (c_vt.struct_size >= kind_header_min_size)
            std.enums.fromInt(BackendKind, c_vt.kind) orelse inferred_kind
        else
            inferred_kind;
        _ = setLastLoadDiag(diag_kind, prefix, path_z);
        // Never `dlclose` after `qs_backend_plugin_init` has run (process-lifetime residency invariant).
        return err;
    };

    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    const idx = @backingInt(kind);
    if (@atomicLoad(?*const QsBackendVTable, &g_c_vtables[idx], .acquire) != null) {
        // Never `dlclose` after `qs_backend_plugin_init` has run: the image may have registered
        // static state or pointers during init (same process-lifetime residency invariant as #263).
        return Error.AlreadyLoaded;
    }
    // Keep handle resident for the lifetime of the process (GPUs may hold async callbacks/strings).
    commitLoadedVTableLocked(kind, c_vt, handle);
    return kind;
}

/// Discover and load backend extensions from `QUICKSILVER_BACKEND_PATH` (colon-separated dirs)
/// and `.quickpack/backends/` (installed by `qpk`). Returns count of newly loaded backends.
pub fn discoverBackends() usize {
    _ = std.c.pthread_mutex_lock(&g_discover_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_discover_mu);
    return discoverLocked();
}

/// Like `discoverBackends`, but returns the recorded load error when any discovered backend
/// library failed to load instead of treating the run as clean.
pub fn discoverBackendsChecked() Error!usize {
    _ = std.c.pthread_mutex_lock(&g_discover_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_discover_mu);
    const loaded = discoverLocked();
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (g_discovery_failures > 0) {
        return if (g_first_failure) |f| f.err else Error.PluginLoadFailed;
    }
    return loaded;
}

fn discoverLocked() usize {
    if (g_discovered) return 0;

    var loaded: usize = 0;
    if (std.c.getenv("QUICKSILVER_BACKEND_PATH")) |env_p| {
        const span = std.mem.span(env_p);
        var it = std.mem.splitScalar(u8, span, ':');
        while (it.next()) |dir| {
            if (dir.len > 0) loaded += scanBackendDir(dir, false);
        }
    }
    loaded += scanBackendDir(".quickpack/backends", true);
    g_discovered = true;
    return loaded;
}

/// Number of backend extension libraries that failed to load during discovery.
pub fn discoveryFailureCount() usize {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    return g_discovery_failures;
}

/// Diagnostic for the most recent backend load failure, or an empty slice.
/// The returned slice lives in a threadlocal buffer and stays valid until this
/// thread calls `lastDiscoveryError` again.
pub fn lastDiscoveryError() []const u8 {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (g_last_failure) |*f| return copyDiagToThreadlocal(f);
    return "";
}

/// True when a discovered plugin for `kind` failed to load.
pub fn hasLoadFailure(kind: BackendKind) bool {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    return g_kind_failures[@backingInt(kind)] != null;
}

/// Recorded load error for `kind`, if its plugin failed to load.
pub fn loadFailureError(kind: BackendKind) ?Error {
    return kindFailureErr(@backingInt(kind));
}

/// Maps a recognized backend extension library filename to its backend kind.
pub fn backendKindForLibFilename(name: []const u8, suffix: []const u8) ?BackendKind {
    if (!std.mem.endsWith(u8, name, suffix)) return null;
    const stem = name[0 .. name.len - suffix.len];
    if (std.mem.eql(u8, stem, "libquickmetal") or std.mem.eql(u8, stem, "quickmetal") or std.mem.eql(u8, stem, "libquicksilver_backend_metal")) return .metal;
    if (std.mem.eql(u8, stem, "libquickcuda") or std.mem.eql(u8, stem, "quickcuda") or std.mem.eql(u8, stem, "libquicksilver_backend_cuda")) return .cuda;
    if (std.mem.eql(u8, stem, "libquickrdna4") or std.mem.eql(u8, stem, "quickrdna4") or std.mem.eql(u8, stem, "libquicksilver_backend_rdna4")) return .rdna4_hsa;
    if (std.mem.eql(u8, stem, "libquickhip") or std.mem.eql(u8, stem, "quickhip") or std.mem.eql(u8, stem, "libquicksilver_backend_hip")) return .hip;
    return null;
}

/// Returns `true` if `name` matches one of the recognized modular backend extension library filenames
/// (`libquickmetal`, `libquickcuda`, `libquickrdna4`, `libquickhip`, with or without `lib` prefix,
/// or `libquicksilver_backend_<metal|cuda|rdna4|hip>`) for the given shared-library `suffix` (`.dylib` or `.so`).
/// Explicitly rejects generic `libquickrdna.{dylib,so}` so only RDNA 4 (`quickrdna4`) extensions are discovered.
pub fn isBackendLibFilename(name: []const u8, suffix: []const u8) bool {
    return backendKindForLibFilename(name, suffix) != null;
}

fn lessThanBackendName(_: void, a: []u8, b: []u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

fn scanBackendDir(dir_path: []const u8, is_store: bool) usize {
    const suffix = if (builtin.os.tag == .macos) ".dylib" else ".so";
    const allocator = std.heap.c_allocator;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    if (dir_path.len >= path_buf.len) return 0;

    var dir = (if (is_store)
        fsopen.openDir(allocator, fsopen.CWD, dir_path, .{ .source = .project, .max_bytes = 0 })
    else
        fsopen.openDir(allocator, fsopen.CWD, dir_path, .{ .source = .typed, .max_bytes = 0 })) catch return 0;
    defer dir.close();

    var it = fsopen.iterate(allocator, dir.fd) catch return 0;
    defer it.deinit();

    var names: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (names.items) |n| allocator.free(n);
        names.deinit(allocator);
    }

    while (it.next() catch null) |ent| {
        if (!isBackendLibFilename(ent.name, suffix)) continue;
        if (dir_path.len + 1 + ent.name.len >= path_buf.len) continue;
        const dup = allocator.dupe(u8, ent.name) catch {
            std.log.warn("backend discovery out of memory while scanning '{s}'", .{dir_path});
            break;
        };
        names.append(allocator, dup) catch {
            allocator.free(dup);
            std.log.warn("backend discovery out of memory while scanning '{s}'", .{dir_path});
            break;
        };
    }

    std.mem.sort([]u8, names.items, {}, lessThanBackendName);

    var count: usize = 0;
    for (names.items) |name| {
        const expected_kind = backendKindForLibFilename(name, suffix) orelse continue;
        @memcpy(path_buf[0..dir_path.len], dir_path);
        path_buf[dir_path.len] = '/';
        @memcpy(path_buf[dir_path.len + 1 .. dir_path.len + 1 + name.len], name);
        path_buf[dir_path.len + 1 + name.len] = 0;
        const full_z: [:0]const u8 = path_buf[0 .. dir_path.len + 1 + name.len :0];
        const check_res = if (is_store)
            fsopen.checkLoadableInDir(allocator, dir.fd, name, .{ .source = .walk, .max_bytes = std.math.maxInt(usize) })
        else
            fsopen.checkLoadableInDir(allocator, dir.fd, name, .{ .source = .entry, .max_bytes = std.math.maxInt(usize) });
        if (check_res) |_| {} else |_| {
            recordLoadFailure(expected_kind, full_z, Error.PluginLoadFailed);
            continue;
        }
        if (loadBackendPlugin(full_z)) |loaded_kind| {
            _ = loaded_kind;
            count += 1;
        } else |err| {
            if (err == Error.AlreadyLoaded) {
                std.log.warn("backend discovery skipped '{s}': {t}", .{ full_z, err });
            } else {
                const detail = lastLoadError();
                if (detail.len > 0) {
                    recordLoadFailureWithDiag(tl_last_load_kind orelse expected_kind, detail, err);
                } else {
                    recordLoadFailure(expected_kind, full_z, err);
                }
            }
        }
    }
    return count;
}

/// Installs or clears a dynamic C-bridge VTable for `kind` (test seam for exercising the
/// dlopen-free dynamic trampoline without loading a shared library).
pub fn registerCBridgeForTest(kind: BackendKind, c_vt: ?*const QsBackendVTable) void {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (c_vt) |vt| {
        commitLoadedVTableLocked(kind, vt, null);
    } else {
        const idx = @backingInt(kind);
        @atomicStore(?*const QsBackendVTable, &g_c_vtables[idx], null, .release);
        g_registered_vtables[idx] = null;
    }
}

/// Clears recorded load-failure diagnostics between tests.
pub fn clearDiscoveryFailuresForTest() void {
    _ = std.c.pthread_mutex_lock(&g_discover_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_discover_mu);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    g_discovery_failures = 0;
    g_kind_failures = @splat(null);
    g_kind_failure_counts = @splat(0);
    g_unclassified_failure = null;
    g_last_failure = null;
    g_first_failure = null;
}

/// Scans a single backend directory and records any load failures; test seam for
/// exercising discovery against a temporary directory.
pub fn scanBackendDirForTest(dir_path: []const u8) usize {
    return scanBackendDir(dir_path, false);
}

/// Returns a dynamically registered backend VTable for `kind`, if one has been loaded.
/// Returns null when no plugin for `kind` was registered or when its plugin failed to load,
/// so callers that must not silently substitute a built-in backend (see `resolveVTable`)
/// can tell the two cases apart via `hasLoadFailure(kind)`.
pub fn lookupRegistered(kind: BackendKind) ?*const VTable {
    _ = discoverBackends();
    const idx = @backingInt(kind);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (g_kind_failures[idx] != null) return null;
    return g_registered_vtables[idx];
}

/// Resolve the VTable for `kind` without silent fallback: a plugin that failed to load
/// returns its recorded error instead of resolving to the built-in backend.
pub fn resolveVTable(kind: BackendKind) Error!*const VTable {
    _ = discoverBackends();
    const idx = @backingInt(kind);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (g_kind_failures[idx]) |f| return f.err;
    if (g_registered_vtables[idx]) |vt| return vt;
    return switch (kind) {
        .metal => &hal.metal.vtable,
        .cuda => &hal.cuda.vtable,
        .hip => &hal.hip.vtable,
        .rdna4_hsa => &hal.rdna4_hsa.vtable,
    };
}

pub fn isDynamicallyLoaded(kind: BackendKind) bool {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    return g_registered_vtables[@backingInt(kind)] != null;
}

pub fn loadedBackendName(kind: BackendKind) ?[]const u8 {
    const idx = @backingInt(kind);
    if (@atomicLoad(?*const QsBackendVTable, &g_c_vtables[idx], .acquire)) |cvt| {
        if (cvt.name) |n| return std.mem.span(n);
    }
    return null;
}

/// Shared loader for C-ABI (`qs_backend_load`) and `cBackendLoad`: delegates to
/// `loadBackendPlugin` and records non-`AlreadyLoaded` failures against the inferred
/// `BackendKind` so built-in fallbacks stay blocked per the VL-E1 R12 contract.
pub fn loadBackendPluginRecorded(path_z: [:0]const u8) Error!BackendKind {
    return loadBackendPlugin(path_z) catch |err| {
        if (err != Error.AlreadyLoaded) {
            const detail = lastLoadError();
            const kind = tl_last_load_kind orelse inferBackendKindFromPath(path_z);
            if (detail.len > 0) {
                recordLoadFailureWithDiag(kind, detail, err);
            } else {
                recordLoadFailure(kind, path_z, err);
            }
        }
        return err;
    };
}

// ── C ABI Helpers (exported via `src/mlx_compat/c_abi.zig` in `libquicksilver`) ──

pub fn cBackendLoad(path_z: ?[*:0]const u8) c_int {
    const p = path_z orelse return -1;
    _ = loadBackendPluginRecorded(std.mem.span(p)) catch return -1;
    return 0;
}

pub fn cBackendDiscover() c_int {
    return @intCast(discoverBackends());
}

pub fn cBackendIsLoaded(kind_u: u8) c_int {
    const kind = std.enums.fromInt(BackendKind, kind_u) orelse return 0;
    return if (isDynamicallyLoaded(kind)) 1 else 0;
}

pub fn cBackendName(kind_u: u8) ?[*:0]const u8 {
    const kind = std.enums.fromInt(BackendKind, kind_u) orelse return null;
    const idx = @backingInt(kind);
    if (@atomicLoad(?*const QsBackendVTable, &g_c_vtables[idx], .acquire)) |cvt| {
        return cvt.name;
    }
    return null;
}
