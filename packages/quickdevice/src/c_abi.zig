//! Pinned C11 ABI implementation matching `include/quickdevice.h` bit-for-bit.
//!
//! Uses `std.heap.c_allocator` for opaque `QsDeviceHandle` objects and `std.c.malloc`/`std.c.free`
//! for returned NUL-terminated YAML/JSON strings so FFI callers in C, Swift, Rust, Python, and Go
//! can consume `libquickdevice` safely with zero allocator coupling.
//!
//! Every exported C function (except `qs_device_last_error`) enters through the shared
//! `cabi_error.Slot` wrapper so the calling thread's last error is cleared on entry and
//! populated on every failing return.

const std = @import("std");
const cabi_error = @import("cabi_error");
const prof = @import("profile.zig");
const yaml = @import("yaml.zig");
const probe = @import("probe.zig");
const matcher = @import("matcher.zig");

/// Shared thread-local last-error slot for the `quickdevice` C ABI (same slot as `profile.Err`).
pub const Err = cabi_error.Slot(prof.ErrorSlotTag, 1024);

comptime {
    std.debug.assert(Err == prof.Err);
}

pub const ABI_VERSION: u32 = 2;

pub const PROBE_DEFAULT: u32 = 0;
pub const PROBE_NO_METAL: u32 = 1 << 0;
pub const PROBE_NO_OVERLAY: u32 = 1 << 1;
pub const PROBE_NO_CUDA: u32 = 1 << 2;
pub const PROBE_NO_HOOKS: u32 = 1 << 3;

pub const Status = enum(c_int) {
    ok = 0,
    invalid_arg = -1,
    parse_err = -2,
    io_err = -3,
    nomem = -4,
    probe_err = -5,
    not_found = -6,
    full = -7,
};

const AbiError = error{
    InvalidArg,
    ParseErr,
    IoErr,
    OutOfMemory,
    ProbeErr,
    NotFound,
    Full,
};

fn mapStatus(err: AbiError) c_int {
    return switch (err) {
        error.InvalidArg => @backingInt(Status.invalid_arg),
        error.ParseErr => @backingInt(Status.parse_err),
        error.IoErr => @backingInt(Status.io_err),
        error.OutOfMemory => @backingInt(Status.nomem),
        error.ProbeErr => @backingInt(Status.probe_err),
        error.NotFound => @backingInt(Status.not_found),
        error.Full => @backingInt(Status.full),
    };
}

pub const QsDeviceSummary = extern struct {
    size: u32 = @sizeOf(QsDeviceSummary),
    schema_version: u32 = prof.CURRENT_SCHEMA_VERSION,
    vendor: u8 = 0,
    arch: u8 = 0,
    os: u8 = 0,
    unified_memory: u8 = 0,
    gpu_cores: u32 = 0,
    cpu_cores: u32 = 0,
    vram_gb: u32 = 0,
    memory_bandwidth_gbs: u32 = 0,
    shared_mem_kb: u32 = 0,
    max_threads_per_group: u32 = 0,
    reserved: u32 = 0,
};

pub const QsDeviceMatchResult = extern struct {
    size: u32 = @sizeOf(QsDeviceMatchResult),
    specificity_score: u32 = 0,
    matched: u8 = 0,
    reserved: [7]u8 = @splat(0),
    mismatch_reason: ?[*:0]const u8 = null,
    mismatch_reason_len: usize = 0,
};

pub const QsDeviceCapabilities = extern struct {
    size: u32 = @sizeOf(QsDeviceCapabilities),
    wave_size: u32 = 0,
    max_buffer_bytes: u64 = 0,
    recommended_working_set_bytes: u64 = 0,
    shared_mem_per_block_bytes: u32 = 0,
    page_size: u32 = 0,
    api_version: u32 = 0,
    compute_capability_major: u16 = 0,
    compute_capability_minor: u16 = 0,
    sku_tier: u8 = 0,
    is_virtual: u8 = 0,
    reserved: [6]u8 = @splat(0),
};

pub const QsDeviceProbeReport = extern struct {
    size: u32 = @sizeOf(QsDeviceProbeReport),
    vendor: u8 = 0,
    unified_memory_known: u8 = 0,
    unified_memory: u8 = 0,
    is_virtual_known: u8 = 0,
    is_virtual: u8 = 0,
    sku_tier: u8 = 0,
    compute_capability_major: u16 = 0,
    compute_capability_minor: u16 = 0,
    reserved0: u16 = 0,
    max_buffer_bytes: u64 = 0,
    recommended_working_set_bytes: u64 = 0,
    gpu_cores: u32 = 0,
    vram_gb: u32 = 0,
    shared_mem_kb: u32 = 0,
    shared_mem_per_block_bytes: u32 = 0,
    max_threads_per_group: u32 = 0,
    wave_size: u32 = 0,
    api_version: u32 = 0,
    reserved1: u32 = 0,
    chip: [128]u8 = @splat(0),
    gpu_family: [64]u8 = @splat(0),
    gpu_arch: [64]u8 = @splat(0),
    compile_target: [64]u8 = @splat(0),
    driver_version: [64]u8 = @splat(0),
    device_join_key: [128]u8 = @splat(0),
    endpoint: [32]u8 = @splat(0),
    features_csv: [256]u8 = @splat(0),
};

pub const QsDeviceProbeHookFn = *const fn (*QsDeviceProbeReport, ?*anyopaque) callconv(.c) c_int;

/// Opaque handle backing `QsDeviceHandle*` in C.
pub const QsDeviceHandle = struct {
    profile: prof.DeviceProfile,
};

// Compile-time layout assertions mirroring `_Static_assert` guards in `include/quickdevice.h`.
comptime {
    if (@sizeOf(usize) == 8) {
        std.debug.assert(@sizeOf(QsDeviceSummary) == 40);
        std.debug.assert(@offsetOf(QsDeviceSummary, "schema_version") == 4);
        std.debug.assert(@offsetOf(QsDeviceSummary, "vendor") == 8);
        std.debug.assert(@offsetOf(QsDeviceSummary, "gpu_cores") == 12);
        std.debug.assert(@offsetOf(QsDeviceSummary, "vram_gb") == 20);
        std.debug.assert(@offsetOf(QsDeviceSummary, "max_threads_per_group") == 32);

        std.debug.assert(@sizeOf(QsDeviceMatchResult) == 32);
        std.debug.assert(@offsetOf(QsDeviceMatchResult, "specificity_score") == 4);
        std.debug.assert(@offsetOf(QsDeviceMatchResult, "matched") == 8);
        std.debug.assert(@offsetOf(QsDeviceMatchResult, "mismatch_reason") == 16);
        std.debug.assert(@offsetOf(QsDeviceMatchResult, "mismatch_reason_len") == 24);

        std.debug.assert(@sizeOf(QsDeviceCapabilities) == 48);
        std.debug.assert(@offsetOf(QsDeviceCapabilities, "size") == 0);
        std.debug.assert(@offsetOf(QsDeviceCapabilities, "wave_size") == 4);
        std.debug.assert(@offsetOf(QsDeviceCapabilities, "max_buffer_bytes") == 8);
        std.debug.assert(@offsetOf(QsDeviceCapabilities, "recommended_working_set_bytes") == 16);
        std.debug.assert(@offsetOf(QsDeviceCapabilities, "shared_mem_per_block_bytes") == 24);
        std.debug.assert(@offsetOf(QsDeviceCapabilities, "page_size") == 28);
        std.debug.assert(@offsetOf(QsDeviceCapabilities, "api_version") == 32);
        std.debug.assert(@offsetOf(QsDeviceCapabilities, "compute_capability_major") == 36);
        std.debug.assert(@offsetOf(QsDeviceCapabilities, "compute_capability_minor") == 38);
        std.debug.assert(@offsetOf(QsDeviceCapabilities, "sku_tier") == 40);
        std.debug.assert(@offsetOf(QsDeviceCapabilities, "is_virtual") == 41);
        std.debug.assert(@offsetOf(QsDeviceCapabilities, "reserved") == 42);

        std.debug.assert(@sizeOf(QsDeviceProbeReport) == 864);
        std.debug.assert(@offsetOf(QsDeviceProbeReport, "size") == 0);
        std.debug.assert(@offsetOf(QsDeviceProbeReport, "vendor") == 4);
        std.debug.assert(@offsetOf(QsDeviceProbeReport, "unified_memory_known") == 5);
        std.debug.assert(@offsetOf(QsDeviceProbeReport, "unified_memory") == 6);
        std.debug.assert(@offsetOf(QsDeviceProbeReport, "is_virtual_known") == 7);
        std.debug.assert(@offsetOf(QsDeviceProbeReport, "is_virtual") == 8);
        std.debug.assert(@offsetOf(QsDeviceProbeReport, "sku_tier") == 9);
        std.debug.assert(@offsetOf(QsDeviceProbeReport, "compute_capability_major") == 10);
        std.debug.assert(@offsetOf(QsDeviceProbeReport, "compute_capability_minor") == 12);
        std.debug.assert(@offsetOf(QsDeviceProbeReport, "reserved0") == 14);
        std.debug.assert(@offsetOf(QsDeviceProbeReport, "max_buffer_bytes") == 16);
        std.debug.assert(@offsetOf(QsDeviceProbeReport, "recommended_working_set_bytes") == 24);
        std.debug.assert(@offsetOf(QsDeviceProbeReport, "gpu_cores") == 32);
        std.debug.assert(@offsetOf(QsDeviceProbeReport, "vram_gb") == 36);
        std.debug.assert(@offsetOf(QsDeviceProbeReport, "shared_mem_kb") == 40);
        std.debug.assert(@offsetOf(QsDeviceProbeReport, "shared_mem_per_block_bytes") == 44);
        std.debug.assert(@offsetOf(QsDeviceProbeReport, "max_threads_per_group") == 48);
        std.debug.assert(@offsetOf(QsDeviceProbeReport, "wave_size") == 52);
        std.debug.assert(@offsetOf(QsDeviceProbeReport, "api_version") == 56);
        std.debug.assert(@offsetOf(QsDeviceProbeReport, "reserved1") == 60);
        std.debug.assert(@offsetOf(QsDeviceProbeReport, "chip") == 64);
        std.debug.assert(@offsetOf(QsDeviceProbeReport, "gpu_family") == 192);
        std.debug.assert(@offsetOf(QsDeviceProbeReport, "gpu_arch") == 256);
        std.debug.assert(@offsetOf(QsDeviceProbeReport, "compile_target") == 320);
        std.debug.assert(@offsetOf(QsDeviceProbeReport, "driver_version") == 384);
        std.debug.assert(@offsetOf(QsDeviceProbeReport, "device_join_key") == 448);
        std.debug.assert(@offsetOf(QsDeviceProbeReport, "endpoint") == 576);
        std.debug.assert(@offsetOf(QsDeviceProbeReport, "features_csv") == 608);
    }
}

const CHookSlot = struct {
    active: bool = false,
    removing: bool = false,
    hook: ?QsDeviceProbeHookFn = null,
    user_ctx: ?*anyopaque = null,
};

const MAX_C_HOOKS: usize = 16;
var g_c_hooks_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_c_hooks: [MAX_C_HOOKS]CHookSlot = @splat(.{});

pub fn clearCHooksForTest() void {
    {
        _ = std.c.pthread_mutex_lock(&g_c_hooks_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_c_hooks_mu);
        g_c_hooks = @splat(.{});
    }
    probe.clearProbeHooksForTest();
}

fn checkOrSetScalar(
    profile: *prof.DeviceProfile,
    comptime field: []const u8,
    val: @TypeOf(@field(profile.*, field)),
    out_conflict_field: ?*?[]const u8,
) probe.PluginError!void {
    if (@field(profile.provenance, field) != .missing) {
        if (@field(profile.*, field) != val) {
            if (out_conflict_field) |cf| cf.* = field;
            return probe.PluginError.PluginFieldConflict;
        }
        return;
    }
    @field(profile.*, field) = val;
    @field(profile.provenance, field) = .plugin;
}

fn checkOrSetStr(
    allocator: std.mem.Allocator,
    profile: *prof.DeviceProfile,
    comptime field: []const u8,
    val: []const u8,
    setter: anytype,
    out_conflict_field: ?*?[]const u8,
) probe.PluginError!void {
    if (val.len == 0) return;
    if (@field(profile.provenance, field) != .missing) {
        if (!std.mem.eql(u8, @field(profile.*, field), val)) {
            if (out_conflict_field) |cf| cf.* = field;
            return probe.PluginError.PluginFieldConflict;
        }
        return;
    }
    try setter(profile, allocator, val);
}

/// Applies a C plugin `QsDeviceProbeReport` onto `profile` atomically.
/// Only `.missing` fields may be populated (`.plugin` provenance); any conflicting value
/// against an already-detected field returns `PluginFieldConflict` and names the field in
/// `out_conflict_field`. Any `nax_*` or `metal4` feature is rejected with `UnverifiedHardwareFeature`.
pub fn applyProbeReport(
    allocator: std.mem.Allocator,
    profile: *prof.DeviceProfile,
    report: *const QsDeviceProbeReport,
    out_conflict_field: ?*?[]const u8,
) probe.PluginError!void {
    if (out_conflict_field) |cf| cf.* = null;
    var candidate = try profile.clone(allocator);
    errdefer candidate.deinit(allocator);
    const prior = candidate.source;
    candidate.source = .plugin;
    defer candidate.source = prior;

    if (report.vendor != 0 and report.vendor <= @intFromEnum(prof.Vendor.intel)) {
        try checkOrSetScalar(&candidate, "vendor", @enumFromInt(report.vendor), out_conflict_field);
    }
    if (report.unified_memory_known != 0) {
        try checkOrSetScalar(&candidate, "unified_memory", report.unified_memory != 0, out_conflict_field);
    }
    if (report.is_virtual_known != 0) {
        try checkOrSetScalar(&candidate, "is_virtual", report.is_virtual != 0, out_conflict_field);
    }
    if (report.sku_tier != 0 and report.sku_tier <= @intFromEnum(prof.SkuTier.ultra)) {
        try checkOrSetScalar(&candidate, "sku_tier", @enumFromInt(report.sku_tier), out_conflict_field);
    }
    if (report.compute_capability_major != 0) {
        try checkOrSetScalar(&candidate, "compute_capability_major", report.compute_capability_major, out_conflict_field);
        try checkOrSetScalar(&candidate, "compute_capability_minor", report.compute_capability_minor, out_conflict_field);
    }
    if (report.max_buffer_bytes != 0) {
        try checkOrSetScalar(&candidate, "max_buffer_bytes", report.max_buffer_bytes, out_conflict_field);
    }
    if (report.recommended_working_set_bytes != 0) {
        try checkOrSetScalar(&candidate, "recommended_working_set_bytes", report.recommended_working_set_bytes, out_conflict_field);
    }
    if (report.gpu_cores != 0) {
        try checkOrSetScalar(&candidate, "gpu_cores", report.gpu_cores, out_conflict_field);
    }
    if (report.vram_gb != 0) {
        try checkOrSetScalar(&candidate, "vram_gb", report.vram_gb, out_conflict_field);
    }
    if (report.shared_mem_kb != 0) {
        try checkOrSetScalar(&candidate, "shared_mem_kb", report.shared_mem_kb, out_conflict_field);
    }
    if (report.shared_mem_per_block_bytes != 0) {
        try checkOrSetScalar(&candidate, "shared_mem_per_block_bytes", report.shared_mem_per_block_bytes, out_conflict_field);
    }
    if (report.max_threads_per_group != 0) {
        try checkOrSetScalar(&candidate, "max_threads_per_group", report.max_threads_per_group, out_conflict_field);
    }
    if (report.wave_size != 0) {
        try checkOrSetScalar(&candidate, "wave_size", report.wave_size, out_conflict_field);
    }
    if (report.api_version != 0) {
        try checkOrSetScalar(&candidate, "api_version", report.api_version, out_conflict_field);
    }

    const chip = std.mem.trim(u8, std.mem.sliceTo(&report.chip, 0), " \t\r\n");
    try checkOrSetStr(allocator, &candidate, "chip", chip, prof.DeviceProfile.setChip, out_conflict_field);
    const fam = std.mem.trim(u8, std.mem.sliceTo(&report.gpu_family, 0), " \t\r\n");
    try checkOrSetStr(allocator, &candidate, "gpu_family", fam, prof.DeviceProfile.setGpuFamily, out_conflict_field);
    const arch = std.mem.trim(u8, std.mem.sliceTo(&report.gpu_arch, 0), " \t\r\n");
    try checkOrSetStr(allocator, &candidate, "gpu_arch", arch, prof.DeviceProfile.setGpuArch, out_conflict_field);
    const ct = std.mem.trim(u8, std.mem.sliceTo(&report.compile_target, 0), " \t\r\n");
    try checkOrSetStr(allocator, &candidate, "compile_target", ct, prof.DeviceProfile.setCompileTarget, out_conflict_field);
    const drv = std.mem.trim(u8, std.mem.sliceTo(&report.driver_version, 0), " \t\r\n");
    try checkOrSetStr(allocator, &candidate, "driver_version", drv, prof.DeviceProfile.setDriverVersion, out_conflict_field);
    const jk = std.mem.trim(u8, std.mem.sliceTo(&report.device_join_key, 0), " \t\r\n");
    try checkOrSetStr(allocator, &candidate, "device_join_key", jk, prof.DeviceProfile.setDeviceJoinKey, out_conflict_field);

    const ep = std.mem.trim(u8, std.mem.sliceTo(&report.endpoint, 0), " \t\r\n");
    if (ep.len > 0) {
        try candidate.addEndpoint(allocator, ep);
    }
    const csv = std.mem.sliceTo(&report.features_csv, 0);
    if (csv.len > 0) {
        var it = std.mem.splitScalar(u8, csv, ',');
        while (it.next()) |raw| {
            const feat = std.mem.trim(u8, raw, " \t\r\n");
            if (feat.len > 0) try candidate.addFeature(allocator, feat);
        }
    }

    profile.deinit(allocator);
    profile.* = candidate;
}

fn cHookAdapter(allocator: std.mem.Allocator, profile: *prof.DeviceProfile, userdata: ?*anyopaque) anyerror!void {
    const slot: *const CHookSlot = @ptrCast(@alignCast(userdata orelse return));
    const hook_fn = slot.hook orelse return;
    var report: QsDeviceProbeReport = .{};
    if (hook_fn(&report, slot.user_ctx) != 0) return;
    var conflict_field: ?[]const u8 = null;
    applyProbeReport(allocator, profile, &report, &conflict_field) catch |err| {
        if (err == probe.PluginError.PluginFieldConflict) {
            if (conflict_field) |cf| {
                Err.setFmt("plugin hook conflict on field '{s}'", .{cf});
            }
        }
        return err;
    };
}

fn allocCStringCopy(bytes: []const u8) error{OutOfMemory}![*:0]u8 {
    const raw = std.c.malloc(bytes.len + 1) orelse return error.OutOfMemory;
    const dst: [*]u8 = @ptrCast(raw);
    if (bytes.len > 0) {
        @memcpy(dst[0..bytes.len], bytes);
    }
    dst[bytes.len] = 0;
    const zslice: [:0]u8 = dst[0..bytes.len :0];
    return zslice.ptr;
}

fn wrapProfile(profile_val: prof.DeviceProfile) error{OutOfMemory}!*QsDeviceHandle {
    const alloc = std.heap.c_allocator;
    const h = alloc.create(QsDeviceHandle) catch {
        var mutable = profile_val;
        mutable.deinit(alloc);
        return error.OutOfMemory;
    };
    h.* = .{ .profile = profile_val };
    return h;
}

// ── Internal Implementations ─────────────────────────────────────────────────

fn implAbiVersion() u32 {
    return ABI_VERSION;
}

fn implProbe(flags: u32) AbiError!*QsDeviceHandle {
    const alloc = std.heap.c_allocator;
    const opts: probe.ProbeOptions = .{
        .query_metal = (flags & PROBE_NO_METAL) == 0,
        .query_cuda = (flags & PROBE_NO_CUDA) == 0,
        .run_probe_hooks = (flags & PROBE_NO_HOOKS) == 0,
        .load_overlays = (flags & PROBE_NO_OVERLAY) == 0,
    };
    const p = probe.probeHost(alloc, opts) catch |err| {
        Err.setFmtIfEmpty("qs_device_probe: {s}", .{@errorName(err)});
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.ProbeErr,
        };
    };
    return wrapProfile(p) catch {
        Err.set("qs_device_probe: out of memory");
        return error.OutOfMemory;
    };
}

fn implLoadYaml(yaml_ptr: ?[*]const u8, yaml_len: usize) AbiError!*QsDeviceHandle {
    const ptr = yaml_ptr orelse {
        Err.set("qs_device_load_yaml: null yaml pointer");
        return error.InvalidArg;
    };
    if (yaml_len == 0) {
        Err.set("qs_device_load_yaml: empty yaml input");
        return error.InvalidArg;
    }
    const alloc = std.heap.c_allocator;
    const p = yaml.parseProfileYaml(alloc, ptr[0..yaml_len]) catch |err| {
        Err.setFmtIfEmpty("qs_device_load_yaml: {s}", .{@errorName(err)});
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.ParseErr,
        };
    };
    return wrapProfile(p) catch {
        Err.set("qs_device_load_yaml: out of memory");
        return error.OutOfMemory;
    };
}

fn implLoadFile(path_z: ?[*:0]const u8) AbiError!*QsDeviceHandle {
    const pz = path_z orelse {
        Err.set("qs_device_load_file: null path");
        return error.InvalidArg;
    };
    const path = std.mem.span(pz);
    if (path.len == 0) {
        Err.set("qs_device_load_file: empty path");
        return error.InvalidArg;
    }
    const alloc = std.heap.c_allocator;
    const bytes = probe.readFileAllocPosix(alloc, path, 2 * 1024 * 1024) catch |err| {
        Err.setFmt("qs_device_load_file: read failed ({s})", .{@errorName(err)});
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.IoErr,
        };
    };
    defer alloc.free(bytes);
    const p = yaml.parseProfileYaml(alloc, bytes) catch |err| {
        Err.setFmtIfEmpty("qs_device_load_file: parse failed ({s})", .{@errorName(err)});
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.ParseErr,
        };
    };
    return wrapProfile(p) catch {
        Err.set("qs_device_load_file: out of memory");
        return error.OutOfMemory;
    };
}

fn implFree(handle: ?*QsDeviceHandle) void {
    const h = handle orelse return;
    const alloc = std.heap.c_allocator;
    h.profile.deinit(alloc);
    alloc.destroy(h);
}

fn implToYaml(handle: ?*const QsDeviceHandle, out_len: ?*usize) AbiError![*:0]u8 {
    if (out_len) |ol| ol.* = 0;
    const h = handle orelse {
        Err.set("qs_device_to_yaml: null handle");
        return error.InvalidArg;
    };
    const alloc = std.heap.c_allocator;
    const text = yaml.serializeYaml(alloc, &h.profile) catch |err| {
        Err.setFmt("qs_device_to_yaml: {s}", .{@errorName(err)});
        return error.OutOfMemory;
    };
    defer alloc.free(text);
    const cstr = allocCStringCopy(text) catch {
        Err.set("qs_device_to_yaml: out of memory");
        return error.OutOfMemory;
    };
    if (out_len) |ol| ol.* = text.len;
    return cstr;
}

fn implToJson(handle: ?*const QsDeviceHandle, out_len: ?*usize) AbiError![*:0]u8 {
    if (out_len) |ol| ol.* = 0;
    const h = handle orelse {
        Err.set("qs_device_to_json: null handle");
        return error.InvalidArg;
    };
    const alloc = std.heap.c_allocator;
    const text = yaml.toJson(alloc, &h.profile) catch |err| {
        Err.setFmt("qs_device_to_json: {s}", .{@errorName(err)});
        return error.OutOfMemory;
    };
    defer alloc.free(text);
    const cstr = allocCStringCopy(text) catch {
        Err.set("qs_device_to_json: out of memory");
        return error.OutOfMemory;
    };
    if (out_len) |ol| ol.* = text.len;
    return cstr;
}

fn implFreeString(str: ?[*:0]u8) void {
    const p = str orelse return;
    std.c.free(@ptrCast(p));
}

fn implHasFeature(
    handle: ?*const QsDeviceHandle,
    feature_ptr: ?[*]const u8,
    feature_len: usize,
) AbiError!c_int {
    const h = handle orelse {
        Err.set("qs_device_has_feature: null handle");
        return error.InvalidArg;
    };
    const fp = feature_ptr orelse {
        Err.set("qs_device_has_feature: null feature pointer");
        return error.InvalidArg;
    };
    if (feature_len == 0) {
        Err.set("qs_device_has_feature: empty feature name");
        return error.InvalidArg;
    }
    return if (h.profile.hasFeature(fp[0..feature_len])) 1 else 0;
}

fn implHasObservedFeature(
    handle: ?*const QsDeviceHandle,
    feature_ptr: ?[*]const u8,
    feature_len: usize,
) AbiError!c_int {
    const h = handle orelse {
        Err.set("qs_device_has_observed_feature: null handle");
        return error.InvalidArg;
    };
    const fp = feature_ptr orelse {
        Err.set("qs_device_has_observed_feature: null feature pointer");
        return error.InvalidArg;
    };
    if (feature_len == 0) {
        Err.set("qs_device_has_observed_feature: empty feature name");
        return error.InvalidArg;
    }
    return if (h.profile.hasObservedFeature(fp[0..feature_len])) 1 else 0;
}

fn implHasEndpoint(
    handle: ?*const QsDeviceHandle,
    endpoint_ptr: ?[*]const u8,
    endpoint_len: usize,
) AbiError!c_int {
    const h = handle orelse {
        Err.set("qs_device_has_endpoint: null handle");
        return error.InvalidArg;
    };
    const ep = endpoint_ptr orelse {
        Err.set("qs_device_has_endpoint: null endpoint pointer");
        return error.InvalidArg;
    };
    if (endpoint_len == 0) {
        Err.set("qs_device_has_endpoint: empty endpoint name");
        return error.InvalidArg;
    }
    return if (h.profile.hasEndpoint(ep[0..endpoint_len])) 1 else 0;
}

fn implHasTag(
    handle: ?*const QsDeviceHandle,
    tag_ptr: ?[*]const u8,
    tag_len: usize,
) AbiError!c_int {
    const h = handle orelse {
        Err.set("qs_device_has_tag: null handle");
        return error.InvalidArg;
    };
    const tp = tag_ptr orelse {
        Err.set("qs_device_has_tag: null tag pointer");
        return error.InvalidArg;
    };
    if (tag_len == 0) {
        Err.set("qs_device_has_tag: empty tag name");
        return error.InvalidArg;
    }
    return if (h.profile.hasTag(tp[0..tag_len])) 1 else 0;
}

fn implGetSummary(
    handle: ?*const QsDeviceHandle,
    out_summary: ?*QsDeviceSummary,
) AbiError!c_int {
    const h = handle orelse {
        Err.set("qs_device_get_summary: null handle");
        return error.InvalidArg;
    };
    const out = out_summary orelse {
        Err.set("qs_device_get_summary: null output summary pointer");
        return error.InvalidArg;
    };
    out.* = .{
        .size = @sizeOf(QsDeviceSummary),
        .schema_version = h.profile.schema_version,
        .vendor = @backingInt(h.profile.vendor),
        .arch = @backingInt(h.profile.arch),
        .os = @backingInt(h.profile.os),
        .unified_memory = if (h.profile.unified_memory) 1 else 0,
        .gpu_cores = h.profile.gpu_cores,
        .cpu_cores = h.profile.cpu_cores,
        .vram_gb = h.profile.vram_gb,
        .memory_bandwidth_gbs = h.profile.memory_bandwidth_gbs,
        .shared_mem_kb = h.profile.shared_mem_kb,
        .max_threads_per_group = h.profile.max_threads_per_group,
        .reserved = 0,
    };
    return @backingInt(Status.ok);
}

fn implGetCapabilities(
    handle: ?*const QsDeviceHandle,
    out_caps: ?*QsDeviceCapabilities,
) AbiError!c_int {
    const h = handle orelse {
        Err.set("qs_device_get_capabilities: null handle");
        return error.InvalidArg;
    };
    const out = out_caps orelse {
        Err.set("qs_device_get_capabilities: null output capabilities pointer");
        return error.InvalidArg;
    };
    out.* = .{
        .size = @sizeOf(QsDeviceCapabilities),
        .wave_size = h.profile.wave_size,
        .max_buffer_bytes = h.profile.max_buffer_bytes,
        .recommended_working_set_bytes = h.profile.recommended_working_set_bytes,
        .shared_mem_per_block_bytes = h.profile.effectiveSharedMemPerBlockBytes(),
        .page_size = h.profile.page_size,
        .api_version = h.profile.api_version,
        .compute_capability_major = h.profile.compute_capability_major,
        .compute_capability_minor = h.profile.compute_capability_minor,
        .sku_tier = @backingInt(h.profile.sku_tier),
        .is_virtual = if (h.profile.is_virtual) 1 else 0,
        .reserved = @splat(0),
    };
    return @backingInt(Status.ok);
}

fn implRegisterProbeHook(
    hook: ?QsDeviceProbeHookFn,
    user_ctx: ?*anyopaque,
) AbiError!c_int {
    const fn_ptr = hook orelse {
        Err.set("qs_device_register_probe_hook: null hook function");
        return error.InvalidArg;
    };
    _ = std.c.pthread_mutex_lock(&g_c_hooks_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_c_hooks_mu);

    var free_idx: ?usize = null;
    for (&g_c_hooks, 0..) |*slot, idx| {
        if (slot.active) {
            if (!slot.removing and slot.hook == fn_ptr and slot.user_ctx == user_ctx) {
                return @backingInt(Status.ok);
            }
        } else if (free_idx == null) {
            free_idx = idx;
        }
    }
    const idx = free_idx orelse {
        Err.set("qs_device_register_probe_hook: hook table full");
        return error.Full;
    };
    g_c_hooks[idx] = .{ .active = true, .removing = false, .hook = fn_ptr, .user_ctx = user_ctx };
    probe.registerProbeHook(&cHookAdapter, @ptrCast(&g_c_hooks[idx])) catch {
        // Atomic rollback on underlying table failure.
        g_c_hooks[idx] = .{};
        Err.set("qs_device_register_probe_hook: hook table full");
        return error.Full;
    };
    return @backingInt(Status.ok);
}

fn implUnregisterProbeHook(
    hook: ?QsDeviceProbeHookFn,
    user_ctx: ?*anyopaque,
) AbiError!c_int {
    const fn_ptr = hook orelse {
        Err.set("qs_device_unregister_probe_hook: null hook function");
        return error.InvalidArg;
    };
    var target: ?*CHookSlot = null;
    {
        _ = std.c.pthread_mutex_lock(&g_c_hooks_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_c_hooks_mu);
        for (&g_c_hooks) |*slot| {
            if (slot.active and !slot.removing and slot.hook == fn_ptr and slot.user_ctx == user_ctx) {
                slot.removing = true;
                target = slot;
                break;
            }
        }
    }
    const slot = target orelse {
        Err.set("qs_device_unregister_probe_hook: hook not registered");
        return error.NotFound;
    };
    // Waits until all in-flight probe hook calls finish before returning (safe for dlclose).
    _ = probe.unregisterProbeHook(&cHookAdapter, @ptrCast(slot));
    {
        _ = std.c.pthread_mutex_lock(&g_c_hooks_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_c_hooks_mu);
        slot.* = .{};
    }
    return @backingInt(Status.ok);
}

fn implMatchYaml(
    handle: ?*const QsDeviceHandle,
    recipe_yaml_ptr: ?[*]const u8,
    recipe_yaml_len: usize,
    out_result: ?*QsDeviceMatchResult,
) AbiError!c_int {
    const h = handle orelse {
        Err.set("qs_device_match_yaml: null handle");
        return error.InvalidArg;
    };
    const rp = recipe_yaml_ptr orelse {
        Err.set("qs_device_match_yaml: null recipe yaml pointer");
        return error.InvalidArg;
    };
    const out = out_result orelse {
        Err.set("qs_device_match_yaml: null output result pointer");
        return error.InvalidArg;
    };
    if (recipe_yaml_len == 0) {
        Err.set("qs_device_match_yaml: empty recipe yaml input");
        return error.InvalidArg;
    }

    const alloc = std.heap.c_allocator;
    var spec = matcher.parseTargetSpecFromYaml(alloc, rp[0..recipe_yaml_len]) catch |err| {
        Err.setFmt("qs_device_match_yaml: {s}", .{@errorName(err)});
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.ParseErr,
        };
    };
    defer spec.deinit(alloc);

    const res = matcher.match(&h.profile, &spec);
    out.* = .{
        .size = @sizeOf(QsDeviceMatchResult),
        .specificity_score = res.specificity_score,
        .matched = if (res.matched) 1 else 0,
        .reserved = @splat(0),
        .mismatch_reason = if (res.mismatch_reason) |r| r.ptr else null,
        .mismatch_reason_len = if (res.mismatch_reason) |r| r.len else 0,
    };
    return @backingInt(Status.ok);
}

// ── Exported C11 Entry Points (audited by `cabi_error.auditExports`) ─────────

pub export fn qs_device_last_error() callconv(.c) [*:0]const u8 {
    return Err.getCString();
}

pub export fn qs_device_abi_version() callconv(.c) u32 {
    return Err.callValue(u32, implAbiVersion, .{});
}

pub export fn qs_device_probe(flags: u32) callconv(.c) ?*QsDeviceHandle {
    return Err.callPtr(*QsDeviceHandle, "qs_device_probe", implProbe, .{flags});
}

pub export fn qs_device_load_yaml(yaml_ptr: ?[*]const u8, yaml_len: usize) callconv(.c) ?*QsDeviceHandle {
    return Err.callPtr(*QsDeviceHandle, "qs_device_load_yaml", implLoadYaml, .{ yaml_ptr, yaml_len });
}

pub export fn qs_device_load_file(path_z: ?[*:0]const u8) callconv(.c) ?*QsDeviceHandle {
    return Err.callPtr(*QsDeviceHandle, "qs_device_load_file", implLoadFile, .{path_z});
}

pub export fn qs_device_free(handle: ?*QsDeviceHandle) callconv(.c) void {
    Err.callValue(void, implFree, .{handle});
}

pub export fn qs_device_to_yaml(handle: ?*const QsDeviceHandle, out_len: ?*usize) callconv(.c) ?[*:0]u8 {
    return Err.callPtr([*:0]u8, "qs_device_to_yaml", implToYaml, .{ handle, out_len });
}

pub export fn qs_device_to_json(handle: ?*const QsDeviceHandle, out_len: ?*usize) callconv(.c) ?[*:0]u8 {
    return Err.callPtr([*:0]u8, "qs_device_to_json", implToJson, .{ handle, out_len });
}

pub export fn qs_device_free_string(str: ?[*:0]u8) callconv(.c) void {
    Err.callValue(void, implFreeString, .{str});
}

pub export fn qs_device_has_feature(
    handle: ?*const QsDeviceHandle,
    feature_ptr: ?[*]const u8,
    feature_len: usize,
) callconv(.c) c_int {
    return Err.callStatus("qs_device_has_feature", mapStatus, implHasFeature, .{ handle, feature_ptr, feature_len });
}

pub export fn qs_device_has_observed_feature(
    handle: ?*const QsDeviceHandle,
    feature_ptr: ?[*]const u8,
    feature_len: usize,
) callconv(.c) c_int {
    return Err.callStatus("qs_device_has_observed_feature", mapStatus, implHasObservedFeature, .{ handle, feature_ptr, feature_len });
}

pub export fn qs_device_has_endpoint(
    handle: ?*const QsDeviceHandle,
    endpoint_ptr: ?[*]const u8,
    endpoint_len: usize,
) callconv(.c) c_int {
    return Err.callStatus("qs_device_has_endpoint", mapStatus, implHasEndpoint, .{ handle, endpoint_ptr, endpoint_len });
}

pub export fn qs_device_has_tag(
    handle: ?*const QsDeviceHandle,
    tag_ptr: ?[*]const u8,
    tag_len: usize,
) callconv(.c) c_int {
    return Err.callStatus("qs_device_has_tag", mapStatus, implHasTag, .{ handle, tag_ptr, tag_len });
}

pub export fn qs_device_get_summary(
    handle: ?*const QsDeviceHandle,
    out_summary: ?*QsDeviceSummary,
) callconv(.c) c_int {
    return Err.callStatus("qs_device_get_summary", mapStatus, implGetSummary, .{ handle, out_summary });
}

pub export fn qs_device_get_capabilities(
    handle: ?*const QsDeviceHandle,
    out_caps: ?*QsDeviceCapabilities,
) callconv(.c) c_int {
    return Err.callStatus("qs_device_get_capabilities", mapStatus, implGetCapabilities, .{ handle, out_caps });
}

pub export fn qs_device_register_probe_hook(
    hook: ?QsDeviceProbeHookFn,
    user_ctx: ?*anyopaque,
) callconv(.c) c_int {
    return Err.callStatus("qs_device_register_probe_hook", mapStatus, implRegisterProbeHook, .{ hook, user_ctx });
}

pub export fn qs_device_unregister_probe_hook(
    hook: ?QsDeviceProbeHookFn,
    user_ctx: ?*anyopaque,
) callconv(.c) c_int {
    return Err.callStatus("qs_device_unregister_probe_hook", mapStatus, implUnregisterProbeHook, .{ hook, user_ctx });
}

pub export fn qs_device_match_yaml(
    handle: ?*const QsDeviceHandle,
    recipe_yaml_ptr: ?[*]const u8,
    recipe_yaml_len: usize,
    out_result: ?*QsDeviceMatchResult,
) callconv(.c) c_int {
    return Err.callStatus("qs_device_match_yaml", mapStatus, implMatchYaml, .{ handle, recipe_yaml_ptr, recipe_yaml_len, out_result });
}

/// Exhaustive list of C-ABI exports enforced by `cabi_error.auditExports`.
pub const exported_symbols = [_][]const u8{
    "qs_device_last_error",
    "qs_device_abi_version",
    "qs_device_probe",
    "qs_device_load_yaml",
    "qs_device_load_file",
    "qs_device_free",
    "qs_device_to_yaml",
    "qs_device_to_json",
    "qs_device_free_string",
    "qs_device_has_feature",
    "qs_device_has_observed_feature",
    "qs_device_has_endpoint",
    "qs_device_has_tag",
    "qs_device_get_summary",
    "qs_device_get_capabilities",
    "qs_device_register_probe_hook",
    "qs_device_unregister_probe_hook",
    "qs_device_match_yaml",
};

/// Explicit allowlist of strictly infallible / void exports permitted to use `Err.callValue`.
pub const infallible_symbols = [_][]const u8{
    "qs_device_abi_version",
    "qs_device_free",
    "qs_device_free_string",
};

/// Ensures every `export fn` symbol is referenced and emitted into `libquickdevice`.
pub fn forceExports() void {
    inline for (exported_symbols) |sym_name| {
        _ = &@field(@This(), sym_name);
    }
}
