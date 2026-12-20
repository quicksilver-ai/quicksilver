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
const fsopen = @import("fsopen");
const qsenv = @import("qsenv");
const prof = @import("profile.zig");
const yaml = @import("yaml.zig");
const probe = @import("probe.zig");
const matcher = @import("matcher.zig");
const devmatch = @import("devmatch.zig");

const QuickdeviceErrorTag = struct {};

/// Shared thread-local last-error slot for the `quickdevice` C ABI.
pub const Err = cabi_error.Slot(QuickdeviceErrorTag, 1024);

pub const ABI_VERSION: u32 = 2;

pub const PROBE_DEFAULT: u32 = 0;
pub const PROBE_NO_METAL: u32 = 1 << 0;
pub const PROBE_NO_OVERLAY: u32 = 1 << 1;

pub const Status = enum(c_int) {
    ok = 0,
    invalid_arg = -1,
    parse_err = -2,
    io_err = -3,
    nomem = -4,
    probe_err = -5,
};

const AbiError = error{
    InvalidArg,
    ParseErr,
    IoErr,
    OutOfMemory,
    ProbeErr,
};

fn mapStatus(err: AbiError) c_int {
    return switch (err) {
        error.InvalidArg => @backingInt(Status.invalid_arg),
        error.ParseErr => @backingInt(Status.parse_err),
        error.IoErr => @backingInt(Status.io_err),
        error.OutOfMemory => @backingInt(Status.nomem),
        error.ProbeErr => @backingInt(Status.probe_err),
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
    }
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

var g_qd_env_state: enum { unloaded, loaded, failed } = .unloaded;
var g_qd_env_cfg: qsenv.Config = qsenv.Config.defaults;
var g_qd_env_err_buf: [256]u8 = undefined;
var g_qd_env_err_len: usize = 0;

fn loadQuickdeviceEnv() AbiError!qsenv.Config {
    switch (g_qd_env_state) {
        .loaded => return g_qd_env_cfg,
        .failed => {
            Err.set(g_qd_env_err_buf[0..g_qd_env_err_len]);
            return error.ProbeErr;
        },
        .unloaded => {},
    }
    var diag: qsenv.ParseDiagnostic = .{};
    if (qsenv.Config.initForImageFromEnv(.quickdevice, &diag)) |cfg| {
        g_qd_env_cfg = cfg;
        g_qd_env_state = .loaded;
        return cfg;
    } else |_| {
        const msg = std.fmt.bufPrint(
            &g_qd_env_err_buf,
            "qs_device_probe: invalid environment variable {s}='{s}'",
            .{ diag.var_name, diag.raw_value },
        ) catch "qs_device_probe: invalid environment variable";
        g_qd_env_err_len = msg.len;
        g_qd_env_state = .failed;
        Err.set(msg);
        return error.ProbeErr;
    }
}

/// Probes the host device profile. When `PROBE_NO_OVERLAY` is set, `HOME` and
/// `QUICKDEVICE_FILE` are not used so the once-per-image env load is intentionally skipped.
fn implProbe(flags: u32) AbiError!*QsDeviceHandle {
    const alloc = std.heap.c_allocator;
    const load_overlays = (flags & PROBE_NO_OVERLAY) == 0;
    const env_cfg = if (load_overlays) try loadQuickdeviceEnv() else qsenv.Config.defaults;
    const opts: probe.ProbeOptions = .{
        .query_metal = (flags & PROBE_NO_METAL) == 0,
        .load_overlays = load_overlays,
        .home = if (load_overlays) env_cfg.get(.home) else null,
        .overlay_path = if (load_overlays) env_cfg.get(.quickdevice_file) else null,
    };
    const p = probe.probeHost(alloc, opts) catch |err| {
        Err.setFmt("qs_device_probe: {s}", .{@errorName(err)});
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
        Err.setFmt("qs_device_load_yaml: {s}", .{@errorName(err)});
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
    const bytes = fsopen.readAlloc(alloc, fsopen.CWD, path, .{ .source = .typed, .max_bytes = 2 * 1024 * 1024 }) catch |err| {
        Err.setFmt("qs_device_load_file: read failed ({s})", .{@errorName(err)});
        return switch (err) {
            fsopen.Error.OutOfMemory => error.OutOfMemory,
            else => error.IoErr,
        };
    };
    defer alloc.free(bytes);
    const p = yaml.parseProfileYaml(alloc, bytes) catch |err| {
        Err.setFmt("qs_device_load_file: parse failed ({s})", .{@errorName(err)});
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
        return if (err == error.UnrepresentableScalar) error.InvalidArg else error.OutOfMemory;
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
    var parsed = matcher.parseTargetSpecFromYaml(alloc, rp[0..recipe_yaml_len]) catch |err| {
        if (err == error.MissingTarget) {
            Err.set("qs_device_match_yaml: MissingTarget (no target: section; inline target maps are not supported)");
        } else {
            Err.setFmt("qs_device_match_yaml: {s}", .{@errorName(err)});
        }
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.ParseErr,
        };
    };
    defer parsed.deinit(alloc);

    const res = matcher.match(&h.profile, &parsed.target);
    out.* = .{
        .size = @sizeOf(QsDeviceMatchResult),
        .specificity_score = 0,
        .matched = if (res.matched) 1 else 0,
        .reserved = @splat(0),
        .mismatch_reason = if (res.mismatch_reason) |r| r.ptr else null,
        .mismatch_reason_len = if (res.mismatch_reason) |r| r.len else 0,
    };
    return @backingInt(Status.ok);
}

fn setReason(out_reason: ?*?[*:0]u8, text: []const u8) error{OutOfMemory}!void {
    const slot = out_reason orelse return;
    slot.* = try allocCStringCopy(text);
}

/// Selects the winning recipe among `n` YAML documents using the sealed fallback chain.
///
/// - On match: `out_index` is the winning recipe index and `*out_reason` is NULL.
/// - On no match: `out_index` is `SIZE_MAX` and `*out_reason` is a heap-allocated NUL-terminated
///   summary of the detected profile (release with `qs_device_free_string`).
/// - On a seal conflict: returns a negative status and `*out_reason` names both conflicting entries.
fn implSelectYaml(
    handle: ?*const QsDeviceHandle,
    recipes: ?[*]const ?[*]const u8,
    recipe_lens: ?[*]const usize,
    n: usize,
    out_index: ?*usize,
    out_reason: ?*?[*:0]u8,
) AbiError!c_int {
    const h = handle orelse {
        Err.set("qs_device_select_yaml: null handle");
        return error.InvalidArg;
    };
    const rp = recipes orelse {
        Err.set("qs_device_select_yaml: null recipes array");
        return error.InvalidArg;
    };
    const lp = recipe_lens orelse {
        Err.set("qs_device_select_yaml: null recipe_lens array");
        return error.InvalidArg;
    };
    const out_idx = out_index orelse {
        Err.set("qs_device_select_yaml: null output index pointer");
        return error.InvalidArg;
    };
    if (n == 0) {
        Err.set("qs_device_select_yaml: zero recipes");
        return error.InvalidArg;
    }
    if (out_reason) |or_slot| or_slot.* = null;
    out_idx.* = std.math.maxInt(usize);

    const alloc = std.heap.c_allocator;
    const parsed = alloc.alloc(devmatch.ParsedTarget, n) catch {
        Err.set("qs_device_select_yaml: out of memory");
        return error.OutOfMemory;
    };
    defer alloc.free(parsed);
    var filled: usize = 0;
    defer for (parsed[0..filled]) |*p| p.deinit(alloc);

    const entries = alloc.alloc(devmatch.Entry, n) catch {
        Err.set("qs_device_select_yaml: out of memory");
        return error.OutOfMemory;
    };
    defer alloc.free(entries);
    var synthesized_count: usize = 0;
    const synthesized = alloc.alloc([]const u8, n) catch {
        Err.set("qs_device_select_yaml: out of memory");
        return error.OutOfMemory;
    };
    defer {
        for (synthesized[0..synthesized_count]) |s| alloc.free(s);
        alloc.free(synthesized);
    }

    for (0..n) |i| {
        const ptr = rp[i] orelse {
            Err.setFmt("qs_device_select_yaml: null recipe pointer at index {d}", .{i});
            return error.InvalidArg;
        };
        const len = lp[i];
        if (len == 0) {
            Err.setFmt("qs_device_select_yaml: empty recipe yaml at index {d}", .{i});
            return error.InvalidArg;
        }
        const doc = ptr[0..len];
        parsed[i] = matcher.parseTargetSpecFromYaml(alloc, doc) catch |err| {
            if (err == error.MissingTarget) {
                Err.set("qs_device_select_yaml: MissingTarget (no target: section; inline target maps are not supported)");
            } else {
                Err.setFmt("qs_device_select_yaml: {s}", .{@errorName(err)});
            }
            return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                else => error.ParseErr,
            };
        };
        filled += 1;
        const name: []const u8 = devmatch.resolveEntryName(alloc, &parsed[i], doc) catch {
            Err.set("qs_device_select_yaml: out of memory");
            return error.OutOfMemory;
        };
        synthesized[synthesized_count] = name;
        synthesized_count += 1;
        entries[i] = .{ .name = name, .fallback = parsed[i].fallback, .target = parsed[i].target };
    }

    var conflict: devmatch.SealConflict = undefined;
    const sealed = devmatch.seal(entries, &conflict) catch |err| {
        const text = if (conflict.second_name.len == 0)
            std.fmt.allocPrint(alloc, "seal {s}: {s}", .{
                @errorName(err),
                conflict.first_name,
            }) catch {
                Err.set("qs_device_select_yaml: out of memory");
                return error.OutOfMemory;
            }
        else if (conflict.field) |f|
            std.fmt.allocPrint(alloc, "seal {s}: {s} conflicts with {s} on field {s}", .{
                @errorName(err),
                conflict.first_name,
                conflict.second_name,
                f,
            }) catch {
                Err.set("qs_device_select_yaml: out of memory");
                return error.OutOfMemory;
            }
        else
            std.fmt.allocPrint(alloc, "seal {s}: {s} conflicts with {s}", .{
                @errorName(err),
                conflict.first_name,
                conflict.second_name,
            }) catch {
                Err.set("qs_device_select_yaml: out of memory");
                return error.OutOfMemory;
            };
        defer alloc.free(text);
        setReason(out_reason, text) catch {
            Err.set("qs_device_select_yaml: out of memory");
            return error.OutOfMemory;
        };
        Err.setFmt("qs_device_select_yaml: {s}", .{text});
        return error.InvalidArg;
    };

    const view = devmatch.MatchProfile.fromDeviceProfile(&h.profile);
    if (devmatch.select(sealed, &view)) |winner| {
        out_idx.* = winner;
        return @backingInt(Status.ok);
    }
    const summary = view.formatSummary(alloc) catch {
        Err.set("qs_device_select_yaml: out of memory");
        return error.OutOfMemory;
    };
    defer alloc.free(summary);
    const text = std.fmt.allocPrint(alloc, "no recipe matches detected profile: {s}", .{summary}) catch {
        Err.set("qs_device_select_yaml: out of memory");
        return error.OutOfMemory;
    };
    defer alloc.free(text);
    setReason(out_reason, text) catch {
        Err.set("qs_device_select_yaml: out of memory");
        return error.OutOfMemory;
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

pub export fn qs_device_match_yaml(
    handle: ?*const QsDeviceHandle,
    recipe_yaml_ptr: ?[*]const u8,
    recipe_yaml_len: usize,
    out_result: ?*QsDeviceMatchResult,
) callconv(.c) c_int {
    return Err.callStatus("qs_device_match_yaml", mapStatus, implMatchYaml, .{ handle, recipe_yaml_ptr, recipe_yaml_len, out_result });
}

pub export fn qs_device_select_yaml(
    handle: ?*const QsDeviceHandle,
    recipes: ?[*]const ?[*]const u8,
    recipe_lens: ?[*]const usize,
    n: usize,
    out_index: ?*usize,
    out_reason: ?*?[*:0]u8,
) callconv(.c) c_int {
    return Err.callStatus("qs_device_select_yaml", mapStatus, implSelectYaml, .{ handle, recipes, recipe_lens, n, out_index, out_reason });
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
    "qs_device_has_endpoint",
    "qs_device_has_tag",
    "qs_device_get_summary",
    "qs_device_match_yaml",
    "qs_device_select_yaml",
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
