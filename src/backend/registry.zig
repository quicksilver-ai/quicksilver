//! Dynamic Backend Extension Registry & C ABI Bridge (`QS_BACKEND_ABI_VERSION = 8`).
//!
//! Enables every GPU engine backend (`quickmetal`, `quickcuda`, `quickrdna4`,
//! `quickhip`) to be packaged, distributed, and installed independently via `quickpack`
//! (`qpk`) into `.quickpack/backends/` and loaded dynamically at runtime via `dlopen` +
//! `QUICKSILVER_BACKEND_PATH`, while keeping zero-overhead static linking available too.

const std = @import("std");
const builtin = @import("builtin");
const fsopen = @import("fsopen");
const config = @import("../config.zig");
const types = @import("../types.zig");
const plugin_boundary = @import("../plugin_boundary.zig");
const hal = @import("backend.zig");
const raw_enc = @import("raw_encoder_vtable");
const RawEncVt = raw_enc.Table(Error, hal.ReplayCmd, hal.ReplayBind, hal.ReplayPatchTensor);
const qd_observe = @import("qd_observe");
const capability = @import("capability");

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
const VTable = hal.VTable;

pub const QS_BACKEND_ABI_VERSION: u32 = 8;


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
    metal_language_version: u32 = 0,
};

pub const QsBackendDeviceInfo = extern struct {
    backend: u8 = 0,
    name: [128]u8 = @splat(0),
    arch_name: [64]u8 = @splat(0),
    max_buffer_bytes: u64 = 0,
    recommended_working_set_bytes: u64 = 0,
    memory_size_bytes: u64 = 0,
    shared_mem_per_block_bytes: u32 = 0,
    max_threads_per_block: u32 = 0,
    warp_size: u32 = 0,
    api_version: u32 = 0,
    iogpu_resource_limit: u32 = 0,
    gpu_core_count: u32 = 0,
    os_major: u32 = 0,
    os_minor: u32 = 0,
    os_patch: u32 = 0,
    has_unified_memory: u8 = 0,
    matrix_accel: u8 = 0,
    supports_apple7: u8 = 0,
    supports_apple8: u8 = 0,
    supports_apple9: u8 = 0,
    supports_apple10: u8 = 0,
    supports_metal3: u8 = 0,
    supports_residency_sets: u8 = 0,
    os_at_least_macos_15: u8 = 0,
    os_at_least_macos_26: u8 = 0,
    os_at_least_macos_26_2: u8 = 0,
    os_at_least_macos_27: u8 = 0,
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
    written_slots: u32 = 0,
    has_written_slots: u8 = 0,
    _pad: [3]u8 = @splat(0),
};

pub const QS_BACKEND_FN_CONSTANT_BOOL: u8 = 0;
pub const QS_BACKEND_FN_CONSTANT_INT32: u8 = 1;
pub const QS_BACKEND_FN_CONSTANT_UINT32: u8 = 2;

pub const QsBackendFnConstant = extern struct {
    index: u16 = 0,
    kind: u8 = 0,
    _pad: u8 = 0,
    value: u32 = 0,
};

pub const QsBackendPrecompiledEntry = hal.PrecompiledEntry;

pub const QsBackendTiming = extern struct {
    start_s: f64 = 0.0,
    end_s: f64 = 0.0,
};

/// Versioned C ABI backend vtable.
/// Every function slot is nullable for safe validation of external C plugins, and NO field
/// carries a `= null` default so every Zig literal must name every slot explicitly.
pub const QsBackendVTable = extern struct {
    struct_size: u32,
    kind: u8,
    name: [64]u8,
    version: [32]u8,

    device_init_default: ?*const fn (?*const QsBackendConfig, ?*QsBackendDeviceInfo, ?*?*anyopaque) callconv(.c) c_int,
    device_release: ?*const fn (?*anyopaque) callconv(.c) void,
    device_arch_name: ?*const fn (?*anyopaque, ?[*]u8, usize) callconv(.c) c_int,
    capture_start: ?*const fn (?*anyopaque, ?[*:0]const u8) callconv(.c) c_int,
    capture_stop: ?*const fn (?*anyopaque) callconv(.c) void,
    stream_create: ?*const fn (?*anyopaque, ?*?*anyopaque) callconv(.c) c_int,
    stream_release: ?*const fn (?*anyopaque) callconv(.c) void,

    residency_add: ?*const fn (?*anyopaque, ?*anyopaque) callconv(.c) void,
    residency_remove: ?*const fn (?*anyopaque, ?*anyopaque) callconv(.c) void,
    residency_commit: ?*const fn (?*anyopaque) callconv(.c) void,

    buffer_alloc: ?*const fn (?*anyopaque, usize, u8, ?*QsBackendRawBuffer) callconv(.c) c_int,
    buffer_wrap_host_nocopy: ?*const fn (?*anyopaque, ?*anyopaque, usize, ?*?*anyopaque) callconv(.c) c_int,
    buffer_retain: ?*const fn (?*anyopaque) callconv(.c) ?*anyopaque,
    buffer_release: ?*const fn (?*anyopaque) callconv(.c) void,
    copy_h2d: ?*const fn (?*anyopaque, ?*anyopaque, ?[*]u8, usize, usize, ?[*]const u8, usize) callconv(.c) c_int,
    copy_d2h: ?*const fn (?*anyopaque, ?[*]u8, usize, ?*anyopaque, ?[*]const u8, usize, usize) callconv(.c) c_int,

    kernel_compile: ?*const fn (?*anyopaque, u8, ?[*]const u8, usize, ?[*:0]const u8, i32, ?*QsBackendCompiledKernel) callconv(.c) c_int,
    kernel_compile_fc: ?*const fn (?*anyopaque, u8, ?[*]const u8, usize, ?[*:0]const u8, i32, ?[*]const QsBackendFnConstant, u32, ?*QsBackendCompiledKernel) callconv(.c) c_int,
    kernel_register_precompiled: ?*const fn (?*anyopaque, ?[*]const u8, usize, ?[*]const QsBackendPrecompiledEntry, usize) callconv(.c) c_int,
    kernel_runtime_compile_entry: ?*const fn (?*anyopaque, u64, ?*u64, ?[*]u8, usize) callconv(.c) usize,
    kernel_release: ?*const fn (?*anyopaque) callconv(.c) void,

    event_create: ?*const fn (?*anyopaque, ?*?*anyopaque) callconv(.c) c_int,
    event_release: ?*const fn (?*anyopaque) callconv(.c) void,
    event_value: ?*const fn (?*anyopaque) callconv(.c) u64,
    event_signal_cpu: ?*const fn (?*anyopaque, u64) callconv(.c) void,

    cmd_begin: ?*const fn (?*anyopaque, c_int, ?*?*anyopaque) callconv(.c) c_int,
    cmd_wait_event: ?*const fn (?*anyopaque, ?*anyopaque, u64) callconv(.c) c_int,
    cmd_signal_event: ?*const fn (?*anyopaque, ?*anyopaque, u64) callconv(.c) c_int,
    cmd_begin_compute: ?*const fn (?*anyopaque, ?*?*anyopaque) callconv(.c) c_int,
    cmd_begin_compute_concurrent: ?*const fn (?*anyopaque, ?*?*anyopaque) callconv(.c) c_int,
    enc_set_kernel: ?*const fn (?*anyopaque, ?*anyopaque) callconv(.c) void,
    enc_set_buffer: ?*const fn (?*anyopaque, ?*anyopaque, usize, u32) callconv(.c) void,
    enc_set_buffers: ?*const fn (?*anyopaque, ?[*]const ?*anyopaque, ?[*]const usize, u32, u32) callconv(.c) c_int,
    enc_replay_batch: ?*const fn (
        ?*anyopaque,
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
    enc_set_bytes: ?*const fn (?*anyopaque, ?*const anyopaque, usize, u32) callconv(.c) void,
    enc_set_shared_mem: ?*const fn (?*anyopaque, usize, u32) callconv(.c) void,
    enc_barrier: ?*const fn (?*anyopaque) callconv(.c) void,
    enc_launch_blocks: ?*const fn (?*anyopaque, u32, u32, u32, u32, u32, u32) callconv(.c) void,
    enc_launch_threads: ?*const fn (?*anyopaque, u32, u32, u32, u32, u32, u32) callconv(.c) void,
    enc_end: ?*const fn (?*anyopaque) callconv(.c) void,
    cmd_add_completed_handler: ?*const fn (?*anyopaque, ?CmdCompletedFn, ?*anyopaque) callconv(.c) c_int,
    cmd_commit_async: ?*const fn (?*anyopaque) callconv(.c) c_int,
    cmd_wait: ?*const fn (?*anyopaque, u64, ?*QsBackendTiming) callconv(.c) c_int,
    cmd_commit_and_wait: ?*const fn (?*anyopaque, u64, ?*QsBackendTiming) callconv(.c) c_int,
    cmd_release: ?*const fn (?*anyopaque) callconv(.c) void,

    last_error: ?*const fn (?[*]u8, usize) callconv(.c) usize,
};

pub const SlotShape = enum {
    device_init_default,
    void_1,
    device_arch_name,
    capture_start,
    create_handle,
    void_2,
    buffer_alloc,
    buffer_wrap,
    buffer_retain,
    copy_h2d,
    copy_d2h,
    kernel_compile,
    kernel_compile_fc,
    kernel_register_precompiled,
    kernel_runtime_compile_entry,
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
    .{ .hal_name = "captureStart", .c_name = "capture_start", .shape = .capture_start },
    .{ .hal_name = "captureStop", .c_name = "capture_stop", .shape = .void_1 },
    .{ .hal_name = "streamCreate", .c_name = "stream_create", .shape = .create_handle, .fail_err = Error.QueueCreateFailed },
    .{ .hal_name = "streamRelease", .c_name = "stream_release", .shape = .void_1 },
    .{ .hal_name = "residencyAdd", .c_name = "residency_add", .shape = .void_2 },
    .{ .hal_name = "residencyRemove", .c_name = "residency_remove", .shape = .void_2 },
    .{ .hal_name = "residencyCommit", .c_name = "residency_commit", .shape = .void_1 },
    .{ .hal_name = "bufferAlloc", .c_name = "buffer_alloc", .shape = .buffer_alloc },
    .{ .hal_name = "bufferWrapHostNoCopy", .c_name = "buffer_wrap_host_nocopy", .shape = .buffer_wrap },
    .{ .hal_name = "bufferRetain", .c_name = "buffer_retain", .shape = .buffer_retain },
    .{ .hal_name = "bufferRelease", .c_name = "buffer_release", .shape = .void_1 },
    .{ .hal_name = "copyH2D", .c_name = "copy_h2d", .shape = .copy_h2d },
    .{ .hal_name = "copyD2H", .c_name = "copy_d2h", .shape = .copy_d2h },
    .{ .hal_name = "kernelCompile", .c_name = "kernel_compile", .shape = .kernel_compile },
    .{ .hal_name = "kernelCompileFc", .c_name = "kernel_compile_fc", .shape = .kernel_compile_fc },
    .{ .hal_name = "kernelRegisterPrecompiled", .c_name = "kernel_register_precompiled", .shape = .kernel_register_precompiled },
    .{ .hal_name = "kernelRuntimeCompileEntry", .c_name = "kernel_runtime_compile_entry", .shape = .kernel_runtime_compile_entry },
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

fn isRawEncSlot(comptime row: SlotMapping) bool {
    return @hasField(RawEncVt, row.hal_name);
}

fn HalSlotType(comptime row: SlotMapping) type {
    return if (comptime isRawEncSlot(row))
        @FieldType(RawEncVt, row.hal_name)
    else
        @FieldType(VTable, row.hal_name);
}

pub fn isOptionalHalSlot(comptime row: SlotMapping) bool {
    return @typeInfo(HalSlotType(row)) == .optional;
}

/// Returns the first mandatory C field/slot name that is missing/invalid for `kind`, or null
/// if every mandatory header string and function slot is populated.
/// Single `SLOT_MAP` defect scanner: checks inline strings, mandatory non-null slots,
/// all-or-none residency hooks, and (when `image_opt` is provided) B09 `acceptCode` for
/// every non-null slot in one pass.
fn firstSlotDefect(
    c_vt: *const QsBackendVTable,
    kind: BackendKind,
    image_opt: ?plugin_boundary.Image,
    bad_addr_out: ?*usize,
) ?[]const u8 {
    if (bad_addr_out) |out| out.* = 0;
    const nm = plugin_boundary.acceptStr(&c_vt.name) catch return "name";
    if (nm.len == 0) return "name";
    const ver = plugin_boundary.acceptStr(&c_vt.version) catch return "version";
    if (ver.len == 0) return "version";
    inline for (SLOT_MAP) |row| {
        const slot_val = @field(c_vt, row.c_name);
        const required = (kind == .metal) or comptime !isOptionalHalSlot(row);
        if (slot_val == null) {
            if (required) return row.c_name;
        } else if (image_opt) |image| {
            const addr = @intFromPtr(slot_val.?);
            if (!plugin_boundary.acceptCode(image, addr)) {
                if (bad_addr_out) |out| out.* = addr;
                return row.c_name;
            }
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

pub fn firstMissingMandatorySlot(c_vt: *const QsBackendVTable, kind: BackendKind) ?[]const u8 {
    return firstSlotDefect(c_vt, kind, null, null);
}

/// Single validator for a host-copied `QsBackendVTable` layout, inline NUL-terminated strings,
/// kind enum, and mandatory slots, called directly by both `loadBackendPlugin` and unit tests.
/// When `expected_kind` is non-null, also verifies `c_vt.kind` matches it. Returns the
/// validated `BackendKind` on success, or writes a diagnostic naming the exact mismatch/missing
/// slot into `diag_out` and returns `Error.PluginAbiMismatch`.
pub fn validatePluginVTable(
    c_vt: *const QsBackendVTable,
    expected_kind: ?BackendKind,
    diag_out: ?*[MAX_DISCOVERY_DIAG_BYTES]u8,
) Error!BackendKind {
    return validatePluginVTableWithImage(c_vt, expected_kind, null, diag_out);
}

fn validatePluginVTableWithImage(
    c_vt: *const QsBackendVTable,
    expected_kind: ?BackendKind,
    image_opt: ?plugin_boundary.Image,
    diag_out: ?*[MAX_DISCOVERY_DIAG_BYTES]u8,
) Error!BackendKind {
    const host_size: u32 = @sizeOf(QsBackendVTable);
    if (c_vt.struct_size != host_size) {
        if (diag_out) |out| {
            const msg = std.fmt.bufPrint(
                out[0 .. MAX_DISCOVERY_DIAG_BYTES - 1],
                "backend plugin struct_size mismatch (PluginAbiMismatch, host_abi={d} plugin_size={d} host_size={d}; rebuild plugin or remove it)",
                .{ QS_BACKEND_ABI_VERSION, c_vt.struct_size, host_size },
            ) catch "backend plugin struct_size mismatch (PluginAbiMismatch)";
            _ = sanitizeDiagInPlace(out, msg.len);
        }
        return Error.PluginAbiMismatch;
    }
    // B05/B15: require NUL-terminated inline name and version inside the host copy.
    const nm = plugin_boundary.acceptStr(&c_vt.name) catch {
        if (diag_out) |out| {
            const msg = std.fmt.bufPrint(
                out[0 .. MAX_DISCOVERY_DIAG_BYTES - 1],
                "backend plugin missing NUL terminator in inline 'name' (PluginAbiMismatch, host_abi={d}; rebuild plugin or remove it)",
                .{QS_BACKEND_ABI_VERSION},
            ) catch "backend plugin missing NUL terminator in inline 'name' (PluginAbiMismatch)";
            _ = sanitizeDiagInPlace(out, msg.len);
        }
        return Error.PluginAbiMismatch;
    };
    const ver = plugin_boundary.acceptStr(&c_vt.version) catch {
        if (diag_out) |out| {
            const msg = std.fmt.bufPrint(
                out[0 .. MAX_DISCOVERY_DIAG_BYTES - 1],
                "backend plugin missing NUL terminator in inline 'version' (PluginAbiMismatch, plugin={s} host_abi={d}; rebuild plugin or remove it)",
                .{ nm, QS_BACKEND_ABI_VERSION },
            ) catch "backend plugin missing NUL terminator in inline 'version' (PluginAbiMismatch)";
            _ = sanitizeDiagInPlace(out, msg.len);
        }
        return Error.PluginAbiMismatch;
    };
    const kind = std.enums.fromInt(BackendKind, c_vt.kind) orelse {
        if (diag_out) |out| {
            const msg = std.fmt.bufPrint(
                out[0 .. MAX_DISCOVERY_DIAG_BYTES - 1],
                "backend plugin unknown kind {d} (PluginAbiMismatch, plugin={s} version={s}; rebuild plugin or remove it)",
                .{ c_vt.kind, nm, ver },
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
                    .{ nm, ver, c_vt.kind, @tagName(exp) },
                ) catch "backend plugin kind mismatch (PluginAbiMismatch)";
                _ = sanitizeDiagInPlace(out, msg.len);
            }
            return Error.PluginAbiMismatch;
        }
    }
    var bad_addr: usize = 0;
    if (firstSlotDefect(c_vt, kind, image_opt, &bad_addr)) |bad_slot| {
        if (diag_out) |out| {
            const msg = if (bad_addr != 0)
                std.fmt.bufPrint(
                    out[0 .. MAX_DISCOVERY_DIAG_BYTES - 1],
                    "backend plugin slot '{s}' failed acceptCode (PluginAbiMismatch, plugin={s} version={s} kind={s} addr=0x{x} image_base=0x{x} host_abi={d}; rebuild plugin or remove it)",
                    .{ bad_slot, nm, ver, @tagName(kind), bad_addr, if (image_opt) |img| img.base else 0, QS_BACKEND_ABI_VERSION },
                ) catch "backend plugin slot failed acceptCode (PluginAbiMismatch)"
            else
                std.fmt.bufPrint(
                    out[0 .. MAX_DISCOVERY_DIAG_BYTES - 1],
                    "backend plugin missing mandatory slot '{s}' (PluginAbiMismatch, plugin={s} version={s} kind={s} host_abi={d}; rebuild plugin or remove it)",
                    .{ bad_slot, nm, ver, @tagName(kind), QS_BACKEND_ABI_VERSION },
                ) catch "backend plugin missing mandatory slot (PluginAbiMismatch)";
            _ = sanitizeDiagInPlace(out, msg.len);
        }
        return Error.PluginAbiMismatch;
    }
    return kind;
}

/// Versioned copy-out C ABI entry-point symbol exported by every ABI-3+ backend plugin.
pub const INIT_SYMBOL_V3: [:0]const u8 = hal.catalog.PLUGIN_INIT_SYMBOL;
/// Legacy ABI-2 unversioned entry-point symbol: checked ONLY for presence (never cast or called)
/// so pre-v3 plugins fail cleanly with `PluginAbiMismatch` instead of crashing on the old 2-arg ABI.
const LEGACY_INIT_SYMBOL_V2: [:0]const u8 = "qs_backend_plugin_init";

/// Single authoritative C ABI declaration for `"qs_backend_plugin_init_v3"` (copy-out, §5.1 / §8.1).
pub const QsBackendPluginInitFn = *const fn (?*QsBackendVTable, u32, ?*u32, ?*u32) callconv(.c) c_int;

/// Single helper used by all four in-tree backend plugins to implement copy-out `qs_backend_plugin_init_v3`.
pub fn copyOutPluginInit(
    src: *const QsBackendVTable,
    out_vt_opt: ?*QsBackendVTable,
    out_cap: u32,
    out_written_opt: ?*u32,
    out_abi_version_opt: ?*u32,
) callconv(.c) c_int {
    const out_vt = out_vt_opt orelse return -1;
    const out_written = out_written_opt orelse return -1;
    const out_abi_version = out_abi_version_opt orelse return -1;
    const needed: u32 = @sizeOf(QsBackendVTable);
    out_abi_version.* = QS_BACKEND_ABI_VERSION;
    out_written.* = needed;
    if (out_cap < needed) return -1;
    out_vt.* = src.*;
    return 0;
}

/// Single-owner C ABI plugin entry point exporter (#787).
/// Exports `INIT_SYMBOL_V3` (`backend_catalog.PLUGIN_INIT_SYMBOL`) via `@export`, forwarding
/// directly to `copyOutPluginInit` so backend packages never duplicate the symbol name or body.
pub fn exportPluginInit(comptime c_vtable_ptr: *const QsBackendVTable) void {
    const Exported = struct {
        fn init(
            out_vt_opt: ?*QsBackendVTable,
            out_cap: u32,
            out_written_opt: ?*u32,
            out_abi_version_opt: ?*u32,
        ) callconv(.c) c_int {
            return copyOutPluginInit(c_vtable_ptr, out_vt_opt, out_cap, out_written_opt, out_abi_version_opt);
        }
    };
    comptime {
        if (!std.mem.eql(u8, INIT_SYMBOL_V3, "qs_backend_plugin_init_v3")) {
            @compileError("exportPluginInit symbol literal drifted from backend_catalog.PLUGIN_INIT_SYMBOL");
        }
    }
    @export(&Exported.init, .{ .name = "qs_backend_plugin_init_v3" });
}

pub const NUM_KINDS: usize = @typeInfo(BackendKind).@"enum".field_names.len;
comptime {
    const vals = @typeInfo(BackendKind).@"enum".field_values;
    for (vals, 0..) |v, i| {
        if (v != i) @compileError("BackendKind enum values must be dense 0..NUM_KINDS-1");
    }
}

var g_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_discover_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_discovered: bool = false;
// Host-owned copies of accepted plugin vtables (B08: host never re-reads plugin memory after load).
var g_c_vtables: [NUM_KINDS]QsBackendVTable = @splat(std.mem.zeroes(QsBackendVTable));
var g_c_vtable_loaded: [NUM_KINDS]std.atomic.Value(bool) = @splat(.init(false));
var g_dl_handles: [NUM_KINDS]?*anyopaque = @splat(null);
var g_registered_vtables: [NUM_KINDS]?*const VTable = @splat(null);
var g_load_count: std.atomic.Value(u32) = .init(0);

/// How many plugins loaded so far. What was refused before the last one can be possible now.
pub fn loadCount() u32 {
    return g_load_count.load(.acquire);
}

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

fn publishLastLoadDiag(diag: []const u8) void {
    const n = @min(diag.len, MAX_DISCOVERY_DIAG_BYTES - 1);
    if (n > 0) @memcpy(tl_last_load_diag_buf[0..n], diag[0..n]);
    const clean = sanitizeDiagInPlace(&tl_last_load_diag_buf, n);
    tl_last_load_diag_len = clean.len;
}

fn formatDiagInto(out: *[MAX_DISCOVERY_DIAG_BYTES]u8, prefix: []const u8, path: []const u8) []const u8 {
    const max_len = MAX_DISCOVERY_DIAG_BYTES - 1;
    const p_len = @min(prefix.len, max_len);
    @memcpy(out[0..p_len], prefix[0..p_len]);
    return appendTruncatedPath(out, p_len, path);
}

fn setLastLoadDiag(prefix: []const u8, path: []const u8) []const u8 {
    const diag = formatDiagInto(&tl_last_load_diag_buf, prefix, path);
    tl_last_load_diag_len = diag.len;
    return diag;
}

/// Diagnostic produced by the most recent `loadBackendPlugin` call on this thread, or empty.
pub fn lastLoadError() []const u8 {
    return tl_last_load_diag_buf[0..tl_last_load_diag_len];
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
    @setEvalBranchQuota(10_000);
    const idx = @backingInt(kind);
    var vt = g_dyn_vtable_templates[idx];
    var enc_vt = g_dyn_raw_enc_templates[idx];
    inline for (SLOT_MAP) |row| {
        if (comptime isOptionalHalSlot(row)) {
            if (@field(c_vt, row.c_name) == null) {
                if (comptime isRawEncSlot(row)) {
                    @field(enc_vt, row.hal_name) = null;
                } else {
                    @field(vt, row.hal_name) = null;
                }
            }
        }
    }
    g_dyn_raw_enc_vtables[idx] = enc_vt;
    vt._raw_enc_vt = g_dyn_raw_enc_vtables[idx].erase();
    g_dyn_vtables[idx] = vt;
    return &g_dyn_vtables[idx];
}

/// Single commit point for registering a host-copied backend plugin VTable under `g_mu`.
/// Supersedes any earlier failure record for `kind` atomically with publishing the VTable.
fn commitLoadedVTableLocked(kind: BackendKind, c_vt_copy: *const QsBackendVTable, handle: ?*anyopaque) void {
    const idx = @backingInt(kind);
    g_c_vtables[idx] = c_vt_copy.*;
    const dyn_vt = bindDynamicVTableLocked(kind, &g_c_vtables[idx]);
    g_c_vtable_loaded[idx].store(true, .release);
    g_registered_vtables[idx] = dyn_vt;
    if (handle) |h| g_dl_handles[idx] = h;
    clearKindFailureLocked(kind);
    _ = g_load_count.fetchAdd(1, .release);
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
        QS_BACKEND_INIT_ERR_NO_DEVICE => Error.NoMetalDevice,
        QS_BACKEND_INIT_ERR_CONFIG => Error.InvalidEnvValue,
        QS_BACKEND_INIT_ERR_DEVICE_INFO => Error.DeviceInfoFailed,
        QS_BACKEND_INIT_ERR_UNSUPPORTED => Error.UnsupportedOperation,
        else => blk: {
            var pbuf: [160]u8 = undefined;
            const msg = std.fmt.bufPrint(
                &pbuf,
                "backend plugin returned unknown init return code rc={d} (PluginAbiMismatch)",
                .{rc},
            ) catch "backend plugin returned unknown init return code (PluginAbiMismatch)";
            _ = setLastLoadDiag(msg, "");
            break :blk Error.PluginAbiMismatch;
        },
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
        Error.InvalidShape, Error.ElementLimitExceeded, Error.DispatchGridExceeded => QS_BACKEND_RC_BAD_SHAPE,
        else => QS_BACKEND_RC_BAD_ARG,
    };
}

/// Generates the single Zig `hal.VTable` trampoline function for `row`, bound exclusively
/// to `QsBackendVTable.<row.c_name>` so cross-wiring same-signature slots is impossible.
fn dynSlotAdapter(comptime kind: BackendKind, comptime row: SlotMapping) HalSlotType(row) {
    const idx = @backingInt(kind);
    const missing_err = if (comptime isOptionalHalSlot(row)) Error.UnsupportedOperation else Error.PluginAbiMismatch;
    const SlotFn = @FieldType(QsBackendVTable, row.c_name);
    const S = struct {
        threadlocal var tl_plugin_last_err: [1024]u8 = @splat(0);

        inline fn cvt() ?*const QsBackendVTable {
            if (!g_c_vtable_loaded[idx].load(.acquire)) return null;
            return &g_c_vtables[idx];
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
            const lang_ver: u32 = if (cfg.metal_language_version != 0)
                cfg.metal_language_version
            else if (kind == .metal)
                if (qd_observe.observeDefault()) |host_obs| capability.metalLanguageVersion(host_obs) else 0
            else
                0;
            const c_cfg: QsBackendConfig = .{
                .flags = cfg.flags,
                .metal_language_version = lang_ver,
            };
            var ci: QsBackendDeviceInfo = .{};
            var raw: ?*anyopaque = null;
            const rc = f(&c_cfg, &ci, &raw);
            if (rc != QS_BACKEND_INIT_OK) return mapInitRc(rc);
            // §8.1: OK with a null device handle is an ABI violation (never silently report NoMetalDevice).
            const dev_handle = raw orelse {
                _ = setLastLoadDiag("backend plugin device_init_default returned OK with null handle (PluginAbiMismatch)", "");
                return Error.PluginAbiMismatch;
            };
            if (kind == .metal) {
                // NAX-eligibility D6 / N5: Metal plugins report raw hardware/OS observation facts;
                // the host derives `api_version`, `matrix_accel`, and `resource_limit` via
                // `capability.zig`, ignoring plugin-side derived answers.
                var obs: qd_observe.QdObservation = .{
                    .name = ci.name,
                    .arch_name = ci.arch_name,
                    .max_buffer_length = ci.max_buffer_bytes,
                    .recommended_working_set_size = ci.recommended_working_set_bytes,
                    .memory_size_bytes = ci.memory_size_bytes,
                    .max_threadgroup_memory_length = ci.shared_mem_per_block_bytes,
                    .max_threads_per_threadgroup = ci.max_threads_per_block,
                    .iogpu_resource_limit = ci.iogpu_resource_limit,
                    .gpu_cores = ci.gpu_core_count,
                    .os_major = ci.os_major,
                    .os_minor = ci.os_minor,
                    .os_patch = ci.os_patch,
                    .has_unified_memory = ci.has_unified_memory,
                    .supports_apple7 = ci.supports_apple7,
                    .supports_apple8 = ci.supports_apple8,
                    .supports_apple9 = ci.supports_apple9,
                    .supports_apple10 = ci.supports_apple10,
                    .supports_metal3 = ci.supports_metal3,
                    .supports_residency_sets = ci.supports_residency_sets,
                    .os_at_least_macos_15 = ci.os_at_least_macos_15,
                    .os_at_least_macos_26 = ci.os_at_least_macos_26,
                    .os_at_least_macos_26_2 = ci.os_at_least_macos_26_2,
                    .os_at_least_macos_27 = ci.os_at_least_macos_27,
                };
                obs.name[obs.name.len - 1] = 0;
                obs.arch_name[obs.arch_name.len - 1] = 0;
                const info = DeviceInfo.fromMetalObservation(obs);
                // When the host computed `lang_ver` from its own observation (`cfg.metal_language_version == 0`),
                // verify the plugin's reported raw observation derives the same Metal language version.
                if (cfg.metal_language_version == 0 and lang_ver != 0 and info.api_version != lang_ver) {
                    if (c.device_release) |rel| rel(dev_handle);
                    var pbuf: [256]u8 = undefined;
                    const msg = std.fmt.bufPrint(
                        &pbuf,
                        "backend plugin Metal language version mismatch (PluginAbiMismatch, host_lang_ver=0x{x} plugin_api_version=0x{x})",
                        .{ lang_ver, info.api_version },
                    ) catch "backend plugin Metal language version mismatch (PluginAbiMismatch)";
                    _ = setLastLoadDiag(msg, "");
                    return Error.PluginAbiMismatch;
                }
                out_info.* = info;
            } else {
                const decoded_accel = std.enums.fromInt(hal.MatrixAccel, ci.matrix_accel) orelse {
                    if (c.device_release) |rel| rel(dev_handle);
                    return Error.PluginAbiMismatch;
                };
                out_info.* = .{
                    .backend = kind,
                    .name_buf = ci.name,
                    .name_len = std.mem.indexOfScalar(u8, &ci.name, 0) orelse ci.name.len,
                    .arch_name_buf = ci.arch_name,
                    .arch_name_len = std.mem.indexOfScalar(u8, &ci.arch_name, 0) orelse ci.arch_name.len,
                    .max_buffer_bytes = ci.max_buffer_bytes,
                    .recommended_working_set_bytes = ci.recommended_working_set_bytes,
                    .memory_size_bytes = ci.memory_size_bytes,
                    .shared_mem_per_block_bytes = ci.shared_mem_per_block_bytes,
                    .max_threads_per_block = ci.max_threads_per_block,
                    .warp_size = ci.warp_size,
                    .api_version = ci.api_version,
                    .resource_limit = ci.iogpu_resource_limit,
                    .gpu_core_count = ci.gpu_core_count,
                    .has_unified_memory = ci.has_unified_memory != 0,
                    .matrix_accel = decoded_accel,
                };
            }
            return dev_handle;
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
        fn callCaptureStart(dev: *anyopaque, path: [:0]const u8) Error!void {
            const c = try requireC();
            const f = slotFn(c) orelse return missing_err;
            if (f(dev, path.ptr) != 0) return Error.CaptureStartFailed;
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
            const raw = rb.raw orelse return Error.PluginAbiMismatch;
            errdefer if (c.buffer_release) |rel| rel(raw);

            // B13: validate returned domain enum, exact length, host_ptr nullness, and alignment.
            const decoded_domain = std.enums.fromInt(MemoryDomain, rb.domain) orelse return Error.PluginAbiMismatch;
            const expected_len: usize = if (len == 0 and kind == .metal) types.MIN_METAL_BUFFER_LEN else len;
            try plugin_boundary.acceptLen(expected_len, rb.len);
            if (decoded_domain == .device_local) {
                if (rb.host_ptr != null) return Error.PluginAbiMismatch;
            } else {
                const hp = rb.host_ptr orelse return Error.PluginAbiMismatch;
                const hp_addr = @intFromPtr(hp);
                if (hp_addr < hal.quickdevice.hostPageSize() or !std.mem.isAligned(hp_addr, @alignOf(u64))) {
                    return Error.PluginAbiMismatch;
                }
            }
            return .{
                .raw = raw,
                .host_ptr = rb.host_ptr,
                .len = rb.len,
                .domain = decoded_domain,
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
        fn callCopyH2D(s: *anyopaque, dst_buf: *anyopaque, dst_host_ptr: ?[*]u8, dst_len: usize, dst_off: usize, src: []const u8) Error!void {
            const c = try requireC();
            const f = slotFn(c) orelse return missing_err;
            if (f(s, dst_buf, dst_host_ptr, dst_len, dst_off, src.ptr, src.len) != 0) return Error.CommandBufferExecutionFailed;
        }
        fn callCopyD2H(s: *anyopaque, dst: []u8, src_buf: *anyopaque, src_host_ptr: ?[*]const u8, src_len: usize, src_off: usize) Error!void {
            const c = try requireC();
            const f = slotFn(c) orelse return missing_err;
            if (f(s, dst.ptr, dst.len, src_buf, src_host_ptr, src_len, src_off) != 0) return Error.CommandBufferExecutionFailed;
        }
        fn callKernelCompile(dev: *anyopaque, lang: KernelLanguage, src: []const u8, fn_z: [:0]const u8, mm: MathMode) Error!CompiledKernel {
            const c = try requireC();
            const f = slotFn(c) orelse return missing_err;
            var ck: QsBackendCompiledKernel = .{};
            if (f(dev, @backingInt(lang), src.ptr, src.len, fn_z.ptr, @backingInt(mm), &ck) != 0) {
                return Error.PipelineCompileFailed;
            }
            const raw = ck.raw orelse return Error.PipelineCompileFailed;
            if (ck.has_written_slots > 1) {
                if (c.kernel_release) |rel| rel(raw);
                return Error.PluginAbiMismatch;
            }
            return .{
                .raw = raw,
                .max_threads_per_block = ck.max_threads_per_block,
                .warp_size = ck.warp_size,
                // ABI v4 QsBackendCompiledKernel does not carry static threadgroup memory length;
                // set explicitly to null so occupancy-floor gates fail closed.
                .static_tg_memory_bytes = null,
                .written_slots = if (ck.has_written_slots != 0) ck.written_slots else null,
            };
        }
        fn callKernelCompileFc(dev: *anyopaque, lang: KernelLanguage, src: []const u8, fn_z: [:0]const u8, mm: MathMode, fc: *const hal.FnConstants) Error!CompiledKernel {
            const c = try requireC();
            const f = slotFn(c) orelse return missing_err;
            const cs = fc.slice();
            var ck: QsBackendCompiledKernel = .{};
            const raw_cs: ?[*]const QsBackendFnConstant = if (cs.len == 0) null else @ptrCast(cs.ptr);
            if (f(dev, @backingInt(lang), src.ptr, src.len, fn_z.ptr, @backingInt(mm), raw_cs, @intCast(cs.len), &ck) != 0) {
                return Error.PipelineCompileFailed;
            }
            const raw = ck.raw orelse return Error.PipelineCompileFailed;
            if (ck.has_written_slots > 1) {
                if (c.kernel_release) |rel| rel(raw);
                return Error.PluginAbiMismatch;
            }
            return .{
                .raw = raw,
                .max_threads_per_block = ck.max_threads_per_block,
                .warp_size = ck.warp_size,
                .static_tg_memory_bytes = null,
                .written_slots = if (ck.has_written_slots != 0) ck.written_slots else null,
            };
        }
        fn callKernelRegisterPrecompiled(dev: *anyopaque, bytes: []const u8, entries: []const hal.PrecompiledEntry) Error!void {
            const c = try requireC();
            const f = slotFn(c) orelse return missing_err;
            const e_ptr: ?[*]const QsBackendPrecompiledEntry = if (entries.len == 0) null else entries.ptr;
            if (f(dev, bytes.ptr, bytes.len, e_ptr, entries.len) != 0) return Error.PipelineCompileFailed;
        }
        fn callKernelRuntimeCompileEntry(dev: *anyopaque, index: u64, out_total: *u64, out_name: []u8) []const u8 {
            const c = cvt() orelse {
                out_total.* = 0;
                return "";
            };
            const f = slotFn(c) orelse {
                out_total.* = 0;
                return "";
            };
            var total: u64 = 0;
            const ptr: ?[*]u8 = if (out_name.len == 0) null else out_name.ptr;
            const n = f(dev, index, &total, ptr, out_name.len);
            out_total.* = total;
            if (n == 0 or out_name.len == 0) return "";
            const clamped = @min(n, out_name.len - 1);
            return out_name[0..clamped];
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
            return mapReplayRc(f(enc, @ptrCast(bufs), offsets, start_slot, count));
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
        fn callCmdTiming(cmd: *anyopaque, spin_ns: u64) Error!Timing {
            const c = try requireC();
            const f = slotFn(c) orelse return missing_err;
            var t: QsBackendTiming = .{};
            if (f(cmd, spin_ns, &t) != 0) return Error.CommandBufferExecutionFailed;
            return .{ .start_s = t.start_s, .end_s = t.end_s };
        }
        fn callLastError() []const u8 {
            if (cvt()) |c| {
                if (slotFn(c)) |f| {
                    tl_plugin_last_err = @splat(0);
                    const written = f(&tl_plugin_last_err, tl_plugin_last_err.len);
                    const clamped = @min(written, tl_plugin_last_err.len - 1);
                    tl_plugin_last_err[clamped] = 0;
                    const nul = std.mem.indexOfScalar(u8, tl_plugin_last_err[0..clamped], 0) orelse clamped;
                    return tl_plugin_last_err[0..nul];
                }
            }
            if (kindFailureDiag(idx)) |d| return d;
            return "quicksilver backend extension not loaded";
        }
    };
    return switch (row.shape) {
        .device_init_default => S.callDeviceInitDefault,
        .void_1 => S.callVoid1,
        .device_arch_name => S.callDeviceArchName,
        .capture_start => S.callCaptureStart,
        .create_handle => S.callCreateHandle,
        .void_2 => S.callVoid2,
        .buffer_alloc => S.callBufferAlloc,
        .buffer_wrap => S.callBufferWrap,
        .buffer_retain => S.callBufferRetain,
        .copy_h2d => S.callCopyH2D,
        .copy_d2h => S.callCopyD2H,
        .kernel_compile => S.callKernelCompile,
        .kernel_compile_fc => S.callKernelCompileFc,
        .kernel_register_precompiled => S.callKernelRegisterPrecompiled,
        .kernel_runtime_compile_entry => S.callKernelRuntimeCompileEntry,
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

fn makeDynamicRawEncVTable(comptime kind: BackendKind) RawEncVt {
    @setEvalBranchQuota(10_000);
    var out: RawEncVt = undefined;
    inline for (SLOT_MAP) |row| {
        if (comptime isRawEncSlot(row)) {
            @field(out, row.hal_name) = dynSlotAdapter(kind, row);
        }
    }
    return out;
}

const g_dyn_raw_enc_templates = [NUM_KINDS]RawEncVt{
    makeDynamicRawEncVTable(.metal),
    makeDynamicRawEncVTable(.cuda),
    makeDynamicRawEncVTable(.hip),
    makeDynamicRawEncVTable(.rdna4_hsa),
};

var g_dyn_raw_enc_vtables: [NUM_KINDS]RawEncVt = g_dyn_raw_enc_templates;

/// Comptime-generated Zig `hal.VTable` trampoline forwarding directly into the dynamically
/// loaded C ABI `QsBackendVTable` for backend slot `kind`, derived solely from `SLOT_MAP`.
fn makeDynamicVTable(comptime kind: BackendKind, raw_enc_vt: *const hal.OpaqueEncoderVTable) VTable {
    @setEvalBranchQuota(10_000);
    var out: VTable = undefined;
    out.kind = kind;
    out._raw_enc_vt = raw_enc_vt;
    inline for (SLOT_MAP) |row| {
        if (comptime !isRawEncSlot(row)) {
            @field(out, row.hal_name) = dynSlotAdapter(kind, row);
        }
    }
    return out;
}

const g_dyn_vtable_templates = [NUM_KINDS]VTable{
    makeDynamicVTable(.metal, g_dyn_raw_enc_templates[@backingInt(BackendKind.metal)].erase()),
    makeDynamicVTable(.cuda, g_dyn_raw_enc_templates[@backingInt(BackendKind.cuda)].erase()),
    makeDynamicVTable(.hip, g_dyn_raw_enc_templates[@backingInt(BackendKind.hip)].erase()),
    makeDynamicVTable(.rdna4_hsa, g_dyn_raw_enc_templates[@backingInt(BackendKind.rdna4_hsa)].erase()),
};

var g_dyn_vtables: [NUM_KINDS]VTable = .{
    makeDynamicVTable(.metal, g_dyn_raw_enc_vtables[@backingInt(BackendKind.metal)].erase()),
    makeDynamicVTable(.cuda, g_dyn_raw_enc_vtables[@backingInt(BackendKind.cuda)].erase()),
    makeDynamicVTable(.hip, g_dyn_raw_enc_vtables[@backingInt(BackendKind.hip)].erase()),
    makeDynamicVTable(.rdna4_hsa, g_dyn_raw_enc_vtables[@backingInt(BackendKind.rdna4_hsa)].erase()),
};

/// Reports whether `vt` is one of the registry's dynamically loaded plugin VTables.
pub fn isDynamicVTable(vt: *const VTable) bool {
    const addr = @intFromPtr(vt);
    for (&g_dyn_vtables) |*slot| {
        if (addr == @intFromPtr(slot)) return true;
    }
    return false;
}

/// Generates the single C ABI exporter function for `row`, bound exclusively to
/// `hal.VTable.<row.hal_name>` so cross-wiring same-signature slots is impossible.
fn expSlotAdapter(comptime vt: *const VTable, comptime row: SlotMapping) @FieldType(QsBackendVTable, row.c_name) {
    const raw_field = if (comptime isRawEncSlot(row))
        @field(RawEncVt.unwrap(vt._raw_enc_vt), row.hal_name)
    else
        @field(vt, row.hal_name);
    const hal_fn = if (comptime isOptionalHalSlot(row))
        raw_field orelse return null
    else
        raw_field;
    const S = struct {
        fn callDeviceInitDefault(cfg_opt: ?*const QsBackendConfig, out_info_opt: ?*QsBackendDeviceInfo, out_dev_opt: ?*?*anyopaque) callconv(.c) c_int {
            const c_cfg = cfg_opt orelse return QS_BACKEND_INIT_ERR_CONFIG;
            const out_info = out_info_opt orelse return QS_BACKEND_INIT_ERR_DEVICE_INFO;
            const out_dev = out_dev_opt orelse return QS_BACKEND_INIT_ERR_NO_DEVICE;
            var di: DeviceInfo = .{};
            const raw = hal_fn(.{
                .flags = c_cfg.flags,
                .metal_language_version = c_cfg.metal_language_version,
            }, &di) catch |err| return mapInitErr(err);
            var safe_name = di.name_buf;
            safe_name[safe_name.len - 1] = 0;
            var safe_arch = di.arch_name_buf;
            safe_arch[safe_arch.len - 1] = 0;
            const obs = di.observation;
            out_info.* = .{
                .backend = @backingInt(vt.kind),
                .name = safe_name,
                .arch_name = safe_arch,
                .max_buffer_bytes = if (vt.kind == .metal) obs.max_buffer_length else di.max_buffer_bytes,
                .recommended_working_set_bytes = if (vt.kind == .metal) obs.recommended_working_set_size else di.recommended_working_set_bytes,
                .memory_size_bytes = di.memory_size_bytes,
                .shared_mem_per_block_bytes = di.shared_mem_per_block_bytes,
                .max_threads_per_block = di.max_threads_per_block,
                .warp_size = di.warp_size,
                .api_version = di.api_version,
                .iogpu_resource_limit = if (vt.kind == .metal) obs.iogpu_resource_limit else di.resource_limit,
                .gpu_core_count = di.gpu_core_count,
                .os_major = obs.os_major,
                .os_minor = obs.os_minor,
                .os_patch = obs.os_patch,
                .has_unified_memory = if (di.has_unified_memory) 1 else 0,
                .matrix_accel = @backingInt(di.matrix_accel),
                .supports_apple7 = obs.supports_apple7,
                .supports_apple8 = obs.supports_apple8,
                .supports_apple9 = obs.supports_apple9,
                .supports_apple10 = obs.supports_apple10,
                .supports_metal3 = obs.supports_metal3,
                .supports_residency_sets = obs.supports_residency_sets,
                .os_at_least_macos_15 = obs.os_at_least_macos_15,
                .os_at_least_macos_26 = obs.os_at_least_macos_26,
                .os_at_least_macos_26_2 = obs.os_at_least_macos_26_2,
                .os_at_least_macos_27 = obs.os_at_least_macos_27,
            };
            out_dev.* = raw;
            return QS_BACKEND_INIT_OK;
        }
        fn callVoid1(a_opt: ?*anyopaque) callconv(.c) void {
            const a = a_opt orelse return;
            hal_fn(a);
        }
        fn callDeviceArchName(d_opt: ?*anyopaque, out_buf_opt: ?[*]u8, cap: usize) callconv(.c) c_int {
            const d = d_opt orelse return -1;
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
        fn callCaptureStart(d_opt: ?*anyopaque, path_opt: ?[*:0]const u8) callconv(.c) c_int {
            const d = d_opt orelse return -1;
            const path_slice: [:0]const u8 = if (path_opt) |p| std.mem.span(p) else "";
            hal_fn(d, path_slice) catch return -1;
            return 0;
        }
        fn callCreateHandle(parent_opt: ?*anyopaque, out_h_opt: ?*?*anyopaque) callconv(.c) c_int {
            const parent = parent_opt orelse return -1;
            const out_h = out_h_opt orelse return -1;
            out_h.* = hal_fn(parent) catch return -1;
            return 0;
        }
        fn callVoid2(a_opt: ?*anyopaque, b_opt: ?*anyopaque) callconv(.c) void {
            const a = a_opt orelse return;
            const b = b_opt orelse return;
            hal_fn(a, b);
        }
        fn callBufferAlloc(d_opt: ?*anyopaque, len: usize, dom: u8, out_b_opt: ?*QsBackendRawBuffer) callconv(.c) c_int {
            const d = d_opt orelse return -1;
            const out_b = out_b_opt orelse return -1;
            const md = std.enums.fromInt(MemoryDomain, dom) orelse return -1;
            const rb = hal_fn(d, len, md) catch return -1;
            out_b.* = .{ .raw = rb.raw, .host_ptr = rb.host_ptr, .len = rb.len, .domain = @backingInt(rb.domain) };
            return 0;
        }
        fn callBufferWrap(d_opt: ?*anyopaque, ptr_opt: ?*anyopaque, len: usize, out_b_opt: ?*?*anyopaque) callconv(.c) c_int {
            const d = d_opt orelse return -1;
            const ptr = ptr_opt orelse return -1;
            const out_b = out_b_opt orelse return -1;
            out_b.* = hal_fn(d, ptr, len) catch return -1;
            return 0;
        }
        fn callBufferRetain(b_opt: ?*anyopaque) callconv(.c) ?*anyopaque {
            const b = b_opt orelse return null;
            return hal_fn(b);
        }
        fn callCopyH2D(s_opt: ?*anyopaque, dst_opt: ?*anyopaque, dst_host_ptr: ?[*]u8, dst_len: usize, off: usize, src_opt: ?[*]const u8, len: usize) callconv(.c) c_int {
            if (len == 0) return 0;
            const s = s_opt orelse return -1;
            const dst = dst_opt orelse return -1;
            const src = src_opt orelse return -1;
            hal_fn(s, dst, dst_host_ptr, dst_len, off, src[0..len]) catch return -1;
            return 0;
        }
        fn callCopyD2H(s_opt: ?*anyopaque, dst_opt: ?[*]u8, len: usize, src_opt: ?*anyopaque, src_host_ptr: ?[*]const u8, src_len: usize, off: usize) callconv(.c) c_int {
            if (len == 0) return 0;
            const s = s_opt orelse return -1;
            const src = src_opt orelse return -1;
            const dst = dst_opt orelse return -1;
            hal_fn(s, dst[0..len], src, src_host_ptr, src_len, off) catch return -1;
            return 0;
        }
        fn callKernelCompile(d_opt: ?*anyopaque, lang_u: u8, src_opt: ?[*]const u8, src_len: usize, fn_z_opt: ?[*:0]const u8, mm_i: i32, out_k_opt: ?*QsBackendCompiledKernel) callconv(.c) c_int {
            const d = d_opt orelse return -1;
            const fn_z = fn_z_opt orelse return -1;
            const out_k = out_k_opt orelse return -1;
            const src_slice: []const u8 = if (src_len == 0)
                ""
            else
                (src_opt orelse return -1)[0..src_len];
            const lang = std.enums.fromInt(KernelLanguage, lang_u) orelse return -1;
            const mm = std.enums.fromInt(MathMode, mm_i) orelse return -1;
            const ck = hal_fn(d, lang, src_slice, std.mem.span(fn_z), mm) catch return -1;
            out_k.* = .{
                .raw = ck.raw,
                .max_threads_per_block = ck.max_threads_per_block,
                .warp_size = ck.warp_size,
                .written_slots = ck.written_slots orelse 0,
                .has_written_slots = if (ck.written_slots != null) 1 else 0,
                ._pad = @splat(0),
            };
            return 0;
        }
        fn callKernelCompileFc(d_opt: ?*anyopaque, lang_u: u8, src_opt: ?[*]const u8, src_len: usize, fn_z_opt: ?[*:0]const u8, mm_i: i32, cs_opt: ?[*]const QsBackendFnConstant, n_cs: u32, out_k_opt: ?*QsBackendCompiledKernel) callconv(.c) c_int {
            const d = d_opt orelse return -1;
            const fn_z = fn_z_opt orelse return -1;
            const out_k = out_k_opt orelse return -1;
            const src_slice: []const u8 = if (src_len == 0)
                ""
            else
                (src_opt orelse return -1)[0..src_len];
            const lang = std.enums.fromInt(KernelLanguage, lang_u) orelse return -1;
            const mm = std.enums.fromInt(MathMode, mm_i) orelse return -1;
            const cs = cs_opt orelse return -1;
            if (n_cs == 0) return -1;
            var fc: hal.FnConstants = .{};
            for (cs[0..n_cs]) |c| {
                const c_kind = std.enums.fromInt(hal.FnConstantKind, c.kind) orelse return -1;
                fc.put(.{ .index = c.index, .kind = c_kind, .value = c.value }) catch return -1;
            }
            const ck = hal_fn(d, lang, src_slice, std.mem.span(fn_z), mm, &fc) catch return -1;
            out_k.* = .{
                .raw = ck.raw,
                .max_threads_per_block = ck.max_threads_per_block,
                .warp_size = ck.warp_size,
                .written_slots = ck.written_slots orelse 0,
                .has_written_slots = if (ck.written_slots != null) 1 else 0,
                ._pad = @splat(0),
            };
            return 0;
        }
        fn callKernelRegisterPrecompiled(d_opt: ?*anyopaque, bytes_opt: ?[*]const u8, len: usize, entries_opt: ?[*]const QsBackendPrecompiledEntry, n_entries: usize) callconv(.c) c_int {
            const d = d_opt orelse return -1;
            const bytes = if (len == 0) "" else (bytes_opt orelse return -1)[0..len];
            const entries: []const hal.PrecompiledEntry = if (n_entries == 0)
                &.{}
            else
                (entries_opt orelse return -1)[0..n_entries];
            hal_fn(d, bytes, entries) catch return -1;
            return 0;
        }
        fn callKernelRuntimeCompileEntry(d_opt: ?*anyopaque, index: u64, out_total_opt: ?*u64, out_buf_opt: ?[*]u8, cap: usize) callconv(.c) usize {
            const d = d_opt orelse {
                if (out_total_opt) |ot| ot.* = 0;
                return 0;
            };
            var total: u64 = 0;
            const buf: []u8 = if (out_buf_opt) |b| b[0..cap] else &.{};
            const name = hal_fn(d, index, &total, buf);
            if (out_total_opt) |ot| ot.* = total;
            if (out_buf_opt) |b| {
                if (cap > 0) {
                    const n = @min(name.len, cap - 1);
                    if (n > 0 and name.ptr != b) @memcpy(b[0..n], name[0..n]);
                    b[n] = 0;
                    return n;
                }
            }
            return name.len;
        }
        fn callEventValue(e_opt: ?*anyopaque) callconv(.c) u64 {
            const e = e_opt orelse return 0;
            return hal_fn(e);
        }
        fn callEventSignalCpu(e_opt: ?*anyopaque, v: u64) callconv(.c) void {
            const e = e_opt orelse return;
            hal_fn(e, v);
        }
        fn callCmdBegin(s_opt: ?*anyopaque, unret: c_int, out_c_opt: ?*?*anyopaque) callconv(.c) c_int {
            const s = s_opt orelse return -1;
            const out_c = out_c_opt orelse return -1;
            out_c.* = hal_fn(s, unret != 0) catch return -1;
            return 0;
        }
        fn callCmdEventOp(c_opt: ?*anyopaque, e_opt: ?*anyopaque, v: u64) callconv(.c) c_int {
            const c = c_opt orelse return -1;
            const e = e_opt orelse return -1;
            hal_fn(c, e, v) catch return -1;
            return 0;
        }
        fn callEncSetBuffer(e_opt: ?*anyopaque, b_opt: ?*anyopaque, off: usize, slot: u32) callconv(.c) void {
            const e = e_opt orelse return;
            const b = b_opt orelse return;
            hal_fn(e, b, off, slot);
        }
        fn callEncSetBuffers(e_opt: ?*anyopaque, bufs_opt: ?[*]const ?*anyopaque, offs_opt: ?[*]const usize, start_slot: u32, count: u32) callconv(.c) c_int {
            const e = e_opt orelse return QS_BACKEND_RC_BAD_ARG;
            if (count == 0) {
                var empty_bufs: [1]*anyopaque = undefined;
                var empty_offs: [1]usize = undefined;
                hal_fn(e, &empty_bufs, &empty_offs, start_slot, 0) catch |err| return mapReplayErr(err);
                return QS_BACKEND_RC_OK;
            }
            const bufs = bufs_opt orelse return QS_BACKEND_RC_BAD_ARG;
            const offs = offs_opt orelse return QS_BACKEND_RC_BAD_ARG;
            for (bufs[0..count]) |b_opt| {
                if (b_opt == null) return QS_BACKEND_RC_BAD_ARG;
            }
            hal_fn(e, @ptrCast(bufs), offs, start_slot, count) catch |err| return mapReplayErr(err);
            return QS_BACKEND_RC_OK;
        }
        fn callEncReplayBatch(
            e_opt: ?*anyopaque,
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
            const e = e_opt orelse return QS_BACKEND_RC_BAD_ARG;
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
        fn callEncSetBytes(e_opt: ?*anyopaque, ptr_opt: ?*const anyopaque, len: usize, slot: u32) callconv(.c) void {
            const e = e_opt orelse return;
            const ptr = ptr_opt orelse return;
            hal_fn(e, ptr, len, slot);
        }
        fn callEncSetSharedMem(e_opt: ?*anyopaque, len: usize, slot: u32) callconv(.c) void {
            const e = e_opt orelse return;
            hal_fn(e, len, slot);
        }
        fn callEncLaunch(e_opt: ?*anyopaque, gx: u32, gy: u32, gz: u32, bx: u32, by: u32, bz: u32) callconv(.c) void {
            const e = e_opt orelse return;
            hal_fn(e, .{ gx, gy, gz }, .{ bx, by, bz });
        }
        fn callCmdAddCompletedHandler(c_opt: ?*anyopaque, fn_ptr_opt: ?CmdCompletedFn, ctx: ?*anyopaque) callconv(.c) c_int {
            const c = c_opt orelse return -1;
            const fn_ptr = fn_ptr_opt orelse return -1;
            hal_fn(c, fn_ptr, ctx) catch return -1;
            return 0;
        }
        fn callCmdCommitAsync(c_opt: ?*anyopaque) callconv(.c) c_int {
            const c = c_opt orelse return -1;
            hal_fn(c) catch return -1;
            return 0;
        }
        fn callCmdTiming(c_opt: ?*anyopaque, spin_ns: u64, out_t_opt: ?*QsBackendTiming) callconv(.c) c_int {
            const c = c_opt orelse return -1;
            const t = hal_fn(c, spin_ns) catch return -1;
            if (out_t_opt) |out_t| {
                out_t.* = .{ .start_s = t.start_s, .end_s = t.end_s };
            }
            return 0;
        }
        fn callLastError(buf_opt: ?[*]u8, cap: usize) callconv(.c) usize {
            const msg = hal_fn();
            if (buf_opt) |buf| {
                if (cap > 0) {
                    const n = @min(msg.len, cap - 1);
                    if (n > 0) @memcpy(buf[0..n], msg[0..n]);
                    buf[n] = 0;
                }
            }
            return msg.len;
        }
    };
    return switch (row.shape) {
        .device_init_default => S.callDeviceInitDefault,
        .void_1 => S.callVoid1,
        .device_arch_name => S.callDeviceArchName,
        .capture_start => S.callCaptureStart,
        .create_handle => S.callCreateHandle,
        .void_2 => S.callVoid2,
        .buffer_alloc => S.callBufferAlloc,
        .buffer_wrap => S.callBufferWrap,
        .buffer_retain => S.callBufferRetain,
        .copy_h2d => S.callCopyH2D,
        .copy_d2h => S.callCopyD2H,
        .kernel_compile => S.callKernelCompile,
        .kernel_compile_fc => S.callKernelCompileFc,
        .kernel_register_precompiled => S.callKernelRegisterPrecompiled,
        .kernel_runtime_compile_entry => S.callKernelRuntimeCompileEntry,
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
/// Derived solely from `SLOT_MAP`, with `out.name` derived directly from `vt.kind` via
/// `hal.catalog` so exported plugin names cannot drift from the single-owner catalog (#787).
pub fn exportZigVTable(
    comptime vt: *const VTable,
    comptime pkg_version: [:0]const u8,
) QsBackendVTable {
    @setEvalBranchQuota(10_000);
    var out: QsBackendVTable = undefined;
    out.struct_size = @sizeOf(QsBackendVTable);
    out.kind = @backingInt(vt.kind);
    const lib_name = comptime hal.catalog.byKind(vt.kind.toCatalogKind()).lib_name;
    comptime {
        if (lib_name.len >= @typeInfo(@FieldType(QsBackendVTable, "name")).array.len) {
            @compileError("backend lib_name exceeds QsBackendVTable.name[64]");
        }
        if (pkg_version.len >= @typeInfo(@FieldType(QsBackendVTable, "version")).array.len) {
            @compileError("backend version exceeds QsBackendVTable.version[32]");
        }
    }
    out.name = @splat(0);
    @memcpy(out.name[0..lib_name.len], lib_name);
    out.version = @splat(0);
    @memcpy(out.version[0..pkg_version.len], pkg_version);
    inline for (SLOT_MAP) |row| {
        @field(out, row.c_name) = expSlotAdapter(vt, row);
    }
    return out;
}

// ── Comptime VTable Parity & Zero-Default Proof (PG-V1 / F9a, F9b) ───────────────────────────────
comptime {
    @setEvalBranchQuota(100_000);
    const hal_info = @typeInfo(VTable).@"struct";
    const raw_info = @typeInfo(RawEncVt).@"struct";
    const c_info = @typeInfo(QsBackendVTable).@"struct";

    // 1. Zero default values on `hal.VTable`, `RawEncVt`, and `QsBackendVTable` so every literal names every slot.
    for (hal_info.field_names, hal_info.field_attrs) |fname, fattr| {
        if (fattr.default_value_ptr != null) {
            @compileError("hal.VTable." ++ fname ++ " must not have a default value");
        }
    }
    for (raw_info.field_names, raw_info.field_attrs) |fname, fattr| {
        if (fattr.default_value_ptr != null) {
            @compileError("RawEncoderVTable." ++ fname ++ " must not have a default value");
        }
    }
    for (c_info.field_names, c_info.field_attrs) |fname, fattr| {
        if (fattr.default_value_ptr != null) {
            @compileError("QsBackendVTable." ++ fname ++ " must not have a default value");
        }
    }

    // 2. Exact bijection: (hal.VTable minus `kind`, `_raw_enc_vt`) U RawEncVt <-> SLOT_MAP <-> QsBackendVTable (minus 4 header fields).
    var hal_fn_count: usize = 0;
    for (hal_info.field_names) |fname| {
        if (std.mem.eql(u8, fname, "kind") or std.mem.eql(u8, fname, "_raw_enc_vt")) continue;
        hal_fn_count += 1;
        var matches: usize = 0;
        for (SLOT_MAP) |m| {
            if (std.mem.eql(u8, m.hal_name, fname)) matches += 1;
        }
        if (matches != 1) {
            @compileError("hal.VTable." ++ fname ++ " must appear exactly once in SLOT_MAP");
        }
    }
    for (raw_info.field_names) |fname| {
        hal_fn_count += 1;
        var matches: usize = 0;
        for (SLOT_MAP) |m| {
            if (std.mem.eql(u8, m.hal_name, fname)) matches += 1;
        }
        if (matches != 1) {
            @compileError("RawEncoderVTable." ++ fname ++ " must appear exactly once in SLOT_MAP");
        }
    }
    if (hal_fn_count != SLOT_MAP.len) {
        @compileError("SLOT_MAP count does not match hal.VTable + RawEncoderVTable function slot count");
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

    // 3. Both `makeDynamicVTable`/`makeDynamicRawEncVTable` and `exportZigVTable` must forward every slot in SLOT_MAP.
    //    Dropping or nulling any forwarded slot in either trampoline is a compile error (T1).
    const full_dyn = g_dyn_vtable_templates[@backingInt(BackendKind.metal)];
    const full_dyn_raw = g_dyn_raw_enc_templates[@backingInt(BackendKind.metal)];
    const full_c = exportZigVTable(&g_dyn_vtable_templates[@backingInt(BackendKind.metal)], "0.0.0");
    for (SLOT_MAP) |row| {
        if (isOptionalHalSlot(row)) {
            if (isRawEncSlot(row)) {
                if (@field(full_dyn_raw, row.hal_name) == null) {
                    @compileError("makeDynamicRawEncVTable dropped slot RawEncoderVTable." ++ row.hal_name);
                }
            } else {
                if (@field(full_dyn, row.hal_name) == null) {
                    @compileError("makeDynamicVTable dropped slot hal.VTable." ++ row.hal_name);
                }
            }
        }
        if (@field(full_c, row.c_name) == null) {
            @compileError("exportZigVTable dropped slot QsBackendVTable." ++ row.c_name);
        }
    }
}

/// Single parser for backend plugin library names/paths (#943 / #466 P21).
/// Delegates to the single owner `hal.catalog.kindOfLibName` (shared with quickpack).
pub fn kindOfLibName(name_or_path: []const u8) ?BackendKind {
    const k = hal.catalog.kindOfLibName(name_or_path) orelse return null;
    return BackendKind.fromCatalogKind(k);
}

fn failBackendLoad(
    declared: BackendKind,
    local_diag: *[MAX_DISCOVERY_DIAG_BYTES]u8,
    prefix: []const u8,
    path_z: [:0]const u8,
    err: Error,
) Error {
    const diag = formatDiagInto(local_diag, prefix, path_z);
    recordLoadFailureWithDiag(declared, diag, err);
    publishLastLoadDiag(diag);
    return err;
}

fn failBackendLoadDefault(
    declared: BackendKind,
    local_diag: *[MAX_DISCOVERY_DIAG_BYTES]u8,
    path_z: [:0]const u8,
    err: Error,
) Error {
    const diag = formatLoadFailureDiag(local_diag, err, path_z);
    recordLoadFailureWithDiag(declared, diag, err);
    publishLastLoadDiag(diag);
    return err;
}

/// Dynamically load a backend extension shared library (`.dylib` / `.so` / `.so.N[.M...]`)
/// exporting `qs_backend_plugin_init_v3` and register its host-copied `QsBackendVTable`.
///
/// Single owner of backend-kind attribution (#943):
/// 1. Declares `declared = kindOfLibName(path_z)` BEFORE `open`. Unknown library names return
///    `Error.UnknownBackendLibrary` to the caller only (never recorded as a discovery failure).
/// 2. Always validates `vt_copy.kind == declared` (`PluginAbiMismatch` on disagreement).
/// 3. Records every load/ABI/validation failure under `declared` using a local diagnostic buffer
///    (so nested loads inside `init` cannot leak diagnostics). `AlreadyLoaded` is returned
///    without recording a failure. Success clears only `declared`'s failure record.
pub fn loadBackendPlugin(path_z: [:0]const u8) Error!BackendKind {
    var local_diag: [MAX_DISCOVERY_DIAG_BYTES]u8 = @splat(0);
    const declared = kindOfLibName(path_z) orelse {
        const diag = formatLoadFailureDiag(&local_diag, Error.UnknownBackendLibrary, path_z);
        publishLastLoadDiag(diag);
        return Error.UnknownBackendLibrary;
    };

    const image = plugin_boundary.open(path_z) catch |err| {
        if (err == error.HostOsTooOld) {
            var pbuf: [160]u8 = undefined;
            const prefix = std.fmt.bufPrint(&pbuf, "backend plugin {s}: ", .{plugin_boundary.lastOpenError()}) catch "backend plugin needs a newer macOS: ";
            return failBackendLoad(declared, &local_diag, prefix, path_z, Error.PluginLoadFailed);
        }
        return failBackendLoadDefault(declared, &local_diag, path_z, Error.PluginLoadFailed);
    };
    const sym = plugin_boundary.lookupSymbol(image, INIT_SYMBOL_V3) orelse {
        // Presence check only: never cast or call the legacy 2-arg ABI-2 init symbol.
        const has_legacy = plugin_boundary.lookupSymbol(image, LEGACY_INIT_SYMBOL_V2) != null;
        plugin_boundary.closeUnused(image);
        if (has_legacy) {
            return failBackendLoad(
                declared,
                &local_diag,
                "ABI 2 plugin: rebuild against QS_BACKEND_ABI_VERSION 8 (PluginAbiMismatch): ",
                path_z,
                Error.PluginAbiMismatch,
            );
        }
        return failBackendLoadDefault(declared, &local_diag, path_z, Error.PluginLoadFailed);
    };
    // B01: verify `qs_backend_plugin_init_v3` is executable code inside THIS opened image (never a
    // dependent library or data symbol) strictly BEFORE calling it.
    if (!plugin_boundary.acceptCode(image, @intFromPtr(sym))) {
        plugin_boundary.closeUnused(image);
        var pbuf: [320]u8 = undefined;
        const prefix = std.fmt.bufPrint(
            &pbuf,
            "backend plugin init symbol failed acceptCode (PluginAbiMismatch, addr=0x{x} image_base=0x{x} host_abi={d}; rebuild plugin or remove it): ",
            .{ @intFromPtr(sym), image.base, QS_BACKEND_ABI_VERSION },
        ) catch "backend plugin init symbol failed acceptCode (PluginAbiMismatch): ";
        return failBackendLoad(declared, &local_diag, prefix, path_z, Error.PluginAbiMismatch);
    }

    const init_fn: QsBackendPluginInitFn = @ptrCast(@alignCast(sym));
    const host_size: u32 = @sizeOf(QsBackendVTable);
    var vt_copy: QsBackendVTable = std.mem.zeroes(QsBackendVTable);
    var written: u32 = 0;
    var abi_ver: u32 = 0;
    const init_rc = init_fn(&vt_copy, host_size, &written, &abi_ver);

    // Never `dlclose` after `qs_backend_plugin_init_v3` has run (process-lifetime residency invariant).
    if (init_rc != 0) {
        var pbuf: [320]u8 = undefined;
        const prefix = std.fmt.bufPrint(
            &pbuf,
            "backend plugin init failed (PluginAbiMismatch, rc={d} plugin_abi={d} host_abi={d}; rebuild plugin or remove it): ",
            .{ init_rc, abi_ver, QS_BACKEND_ABI_VERSION },
        ) catch "backend plugin init failed (PluginAbiMismatch): ";
        return failBackendLoad(declared, &local_diag, prefix, path_z, Error.PluginAbiMismatch);
    }
    if (abi_ver != QS_BACKEND_ABI_VERSION) {
        var pbuf: [320]u8 = undefined;
        const prefix = std.fmt.bufPrint(
            &pbuf,
            "backend plugin ABI mismatch (PluginAbiMismatch, plugin_abi={d} host_abi={d} host_size={d}; rebuild plugin or remove it): ",
            .{ abi_ver, QS_BACKEND_ABI_VERSION, host_size },
        ) catch "backend plugin ABI mismatch (PluginAbiMismatch): ";
        return failBackendLoad(declared, &local_diag, prefix, path_z, Error.PluginAbiMismatch);
    }
    plugin_boundary.acceptStruct(QsBackendVTable, written, abi_ver, QS_BACKEND_ABI_VERSION) catch {
        var pbuf: [320]u8 = undefined;
        const prefix = std.fmt.bufPrint(
            &pbuf,
            "backend plugin written size mismatch (PluginAbiMismatch, out_written={d} host_size={d} host_abi={d}; rebuild plugin or remove it): ",
            .{ written, host_size, QS_BACKEND_ABI_VERSION },
        ) catch "backend plugin written size mismatch (PluginAbiMismatch): ";
        return failBackendLoad(declared, &local_diag, prefix, path_z, Error.PluginAbiMismatch);
    };

    var vdiag: [MAX_DISCOVERY_DIAG_BYTES]u8 = @splat(0);
    // Validates struct_size, inline NUL-terminated name/version, kind == declared, mandatory slots,
    // and B09 `acceptCode` on every non-null slot inside THIS opened plugin image.
    const kind = validatePluginVTableWithImage(&vt_copy, declared, image, &vdiag) catch |err| {
        const vmsg = std.mem.sliceTo(&vdiag, 0);
        var pbuf: [MAX_DISCOVERY_DIAG_BYTES]u8 = undefined;
        const prefix = std.fmt.bufPrint(&pbuf, "{s}: ", .{vmsg}) catch "backend plugin validation failed (PluginAbiMismatch): ";
        return failBackendLoad(declared, &local_diag, prefix, path_z, err);
    };
    std.debug.assert(kind == declared);

    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    const idx = @backingInt(declared);
    if (g_c_vtable_loaded[idx].load(.acquire)) {
        publishLastLoadDiag("");
        return Error.AlreadyLoaded;
    }
    commitLoadedVTableLocked(declared, &vt_copy, image.handle);
    publishLastLoadDiag("");
    return declared;
}

/// Test-only seam to reset discovery state so a test can re-run discovery against a new
/// test config installed via `config.setForTest(...)`.
pub fn resetDiscoveryForTest() void {
    if (comptime !@import("builtin").is_test) @compileError("resetDiscoveryForTest is test-only");
    _ = std.c.pthread_mutex_lock(&g_discover_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_discover_mu);
    g_discovered = false;
}

/// Discover and load backend extensions from `config.backendSearchPath()` (colon-separated dirs)
/// and `.quickpack/backends/` (installed by `qpk`). Returns count of newly loaded backends,
/// or `0` if loading the environment config failed.
pub fn discoverBackends() usize {
    return discoverWithEnvCheck() catch 0;
}

/// Like `discoverBackends`, but returns the environment error or the recorded plugin load error
/// when discovery or any discovered backend library failed instead of treating the run as clean.
pub fn discoverBackendsChecked() Error!usize {
    const loaded = try discoverWithEnvCheck();
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (g_discovery_failures > 0) {
        return if (g_first_failure) |f| f.err else Error.PluginLoadFailed;
    }
    return loaded;
}

fn discoverWithEnvCheck() Error!usize {
    _ = std.c.pthread_mutex_lock(&g_discover_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_discover_mu);
    return discoverLocked();
}

fn discoverLocked() Error!usize {
    if (g_discovered) return 0;
    const search_path = try config.backendSearchPath();

    var loaded: usize = 0;
    if (search_path) |span| {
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

/// Diagnostic for the recorded load failure on `kind`, or empty if `kind` has no failure.
pub fn lastDiscoveryErrorFor(kind: BackendKind) []const u8 {
    return kindFailureDiag(@backingInt(kind)) orelse "";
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

/// Returns `true` if bare filename `name` matches a recognized modular backend library
/// with the exact shared-library `suffix` (`.dylib` or `.so`) for directory scanning.
/// Delegates to the single owner `hal.catalog.isBackendLibFilename` (shared with quickpack).
pub fn isBackendLibFilename(name: []const u8, suffix: []const u8) bool {
    return hal.catalog.isBackendLibFilename(name, suffix);
}

fn lessThanBackendName(_: void, a: []u8, b: []u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

fn scanBackendDir(dir_path: []const u8, is_store: bool) usize {
    const lib_target = hal.catalog.sharedLibTargetForOs(hal.catalog.osNameFromTag(builtin.os.tag)) orelse return 0;
    const suffix = lib_target.suffix;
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
        const declared_kind = kindOfLibName(name) orelse continue;
        @memcpy(path_buf[0..dir_path.len], dir_path);
        path_buf[dir_path.len] = '/';
        @memcpy(path_buf[dir_path.len + 1 .. dir_path.len + 1 + name.len], name);
        path_buf[dir_path.len + 1 + name.len] = 0;
        const full_z: [:0]const u8 = path_buf[0 .. dir_path.len + 1 + name.len :0];
        // Skip it before `open`: a library whose init has run stays in memory (#1871).
        if (g_c_vtable_loaded[@backingInt(declared_kind)].load(.acquire)) {
            std.log.warn("backend discovery skipped '{s}': {t}", .{ full_z, Error.AlreadyLoaded });
            continue;
        }
        const check_res = if (is_store)
            fsopen.checkLoadableInDir(allocator, dir.fd, name, .{ .source = .walk, .max_bytes = std.math.maxInt(usize) })
        else
            fsopen.checkLoadableInDir(allocator, dir.fd, name, .{ .source = .entry, .max_bytes = std.math.maxInt(usize) });
        if (check_res) |_| {} else |_| {
            recordLoadFailure(declared_kind, full_z, Error.PluginLoadFailed);
            continue;
        }
        if (loadBackendPlugin(full_z)) |_| {
            count += 1;
        } else |err| {
            if (err == Error.AlreadyLoaded) {
                std.log.warn("backend discovery skipped '{s}': {t}", .{ full_z, err });
            }
        }
    }
    return count;
}

/// Installs or clears a dynamic C-bridge VTable for `kind` (comptime-gated to test builds).
pub fn registerCBridgeForTest(kind: BackendKind, c_vt: ?*const QsBackendVTable) void {
    if (comptime !@import("builtin").is_test) @compileError("registerCBridgeForTest is test-only");
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (c_vt) |vt| {
        commitLoadedVTableLocked(kind, vt, null);
    } else {
        const idx = @backingInt(kind);
        g_c_vtable_loaded[idx].store(false, .release);
        g_c_vtables[idx] = std.mem.zeroes(QsBackendVTable);
        g_registered_vtables[idx] = null;
    }
}

/// Clears recorded load-failure diagnostics between tests (comptime-gated to test builds).
pub fn clearDiscoveryFailuresForTest() void {
    if (comptime !@import("builtin").is_test) @compileError("clearDiscoveryFailuresForTest is test-only");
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
/// Propagates `Error.InvalidEnvValue` if loading the environment config failed.
/// Returns null when no plugin for `kind` was registered or when its plugin failed to load,
/// so callers that must not silently substitute a built-in backend (see `resolveVTable`)
/// can tell the two cases apart via `hasLoadFailure(kind)`.
pub fn lookupRegistered(kind: BackendKind) Error!?*const VTable {
    _ = try discoverWithEnvCheck();
    const idx = @backingInt(kind);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (g_kind_failures[idx] != null) return null;
    return g_registered_vtables[idx];
}

/// Resolve the VTable for `kind` without silent fallback: an environment error or a plugin
/// that failed to load returns its error instead of resolving to the built-in backend.
pub fn resolveVTable(kind: BackendKind) Error!*const VTable {
    _ = try discoverWithEnvCheck();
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
    if (g_c_vtable_loaded[idx].load(.acquire)) {
        return plugin_boundary.acceptStr(&g_c_vtables[idx].name) catch null;
    }
    return null;
}

/// Alias of `loadBackendPlugin`, which is the single owner of backend-kind declaration
/// and failure recording (#943).
pub const loadBackendPluginRecorded = loadBackendPlugin;

// ── C ABI Helpers (exported via `src/c_abi.zig` in `libquicksilver`) ──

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
    if (g_c_vtable_loaded[idx].load(.acquire)) {
        _ = plugin_boundary.acceptStr(&g_c_vtables[idx].name) catch return null;
        return @ptrCast(&g_c_vtables[idx].name);
    }
    return null;
}
