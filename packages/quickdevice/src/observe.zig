// SPDX-License-Identifier: Apache-2.0
//! Single-owner hardware observation module (`qd_observe`).
//!
//! Imported by both `quickdevice` and the Quicksilver runtime (`packages/quicksilver-core/backend/metal.zig`).
//! Neither consumer compiles `qd_observe.m` directly, so one static link never gets
//! duplicate `_qd_observe` definitions, and layout parity with `src/c/qd_observe.h` is
//! pinned once at comptime here.

const std = @import("std");
const builtin = @import("builtin");
const qd_observe_c = @import("qd_observe_c");
const objc_pool = @import("objc_pool");

const is_macos = builtin.os.tag == .macos;

/// Raw observed Metal hardware and host OS facts.
/// Layout is pinned against `src/c/qd_observe.h` (`QdObservation`) at comptime below.
pub const QdObservation = extern struct {
    name: [128]u8 = @splat(0),
    arch_name: [64]u8 = @splat(0),
    registry_id: u64 = 0,
    max_buffer_length: u64 = 0,
    recommended_working_set_size: u64 = 0,
    memory_size_bytes: u64 = 0,
    max_threadgroup_memory_length: u32 = 0,
    max_threads_per_threadgroup: u32 = 0,
    gpu_cores: u32 = 0,
    iogpu_resource_limit: u32 = 0,
    os_major: u32 = 0,
    os_minor: u32 = 0,
    os_patch: u32 = 0,
    has_unified_memory: u8 = 0,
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
    _pad0: u8 = 0,
    _pad1: u32 = 0,

    pub fn nameSlice(self: *const QdObservation) []const u8 {
        return std.mem.sliceTo(&self.name, 0);
    }

    pub fn archNameSlice(self: *const QdObservation) []const u8 {
        return std.mem.sliceTo(&self.arch_name, 0);
    }

    pub fn setName(self: *QdObservation, s: []const u8) void {
        self.name = @splat(0);
        const n = @min(s.len, self.name.len - 1);
        @memcpy(self.name[0..n], s[0..n]);
    }

    pub fn setArchName(self: *QdObservation, s: []const u8) void {
        self.arch_name = @splat(0);
        const n = @min(s.len, self.arch_name.len - 1);
        @memcpy(self.arch_name[0..n], s[0..n]);
    }
};

const c_ffi = if (is_macos) struct {
    pub extern "c" fn qd_observe(out_obs: *QdObservation) c_int;
    pub extern "c" fn qd_observe_device(dev: ?*anyopaque, out_obs: *QdObservation) c_int;
    pub extern "c" fn qd_observe_all(out_obs: [*]QdObservation, max_obs: usize, out_count: *usize, out_total_count: ?*usize) c_int;
    pub extern "c" fn qd_observe_parse_os_version(
        version_str: ?[*:0]const u8,
        out_major: *u32,
        out_minor: *u32,
        out_patch: *u32,
    ) void;
} else struct {};

const C = objc_pool.Caller(c_ffi, &.{});

/// Lazily observes the system default Metal device and host OS version triple.
/// Returns `null` on non-macOS or when no Metal device is available.
pub fn observeDefault() ?QdObservation {
    if (comptime !is_macos) return null;
    var obs: QdObservation = .{};
    if (C.call(.qd_observe, .{&obs}) != 0) return null;
    return obs;
}

/// Observes an existing retained `id<MTLDevice>` handle and host OS version triple.
/// Returns `null` on non-macOS or invalid argument.
pub fn observeDevice(dev_raw: *anyopaque) ?QdObservation {
    if (comptime !is_macos) return null;
    var obs: QdObservation = .{};
    if (C.call(.qd_observe_device, .{ dev_raw, &obs }) != 0) return null;
    return obs;
}

pub const ObserveAllResult = struct {
    slice: []QdObservation,
    /// Raw total count reported by `MTLCopyAllDevices().count` (may exceed `slice.len` if truncated).
    total_count: usize,
};

/// Enumerates all Metal GPUs on macOS into `buf` and returns both the populated slice and raw
/// `MTLCopyAllDevices().count` total.
pub fn observeAllWithTotal(buf: []QdObservation) ObserveAllResult {
    if (comptime !is_macos) return .{ .slice = buf[0..0], .total_count = 0 };
    if (buf.len == 0) return .{ .slice = buf[0..0], .total_count = 0 };
    var count: usize = 0;
    var total_count: usize = 0;
    if (C.call(.qd_observe_all, .{ buf.ptr, buf.len, &count, &total_count }) != 0) return .{ .slice = buf[0..0], .total_count = 0 };
    return .{ .slice = buf[0..@min(count, buf.len)], .total_count = @max(total_count, count) };
}

/// Enumerates all Metal GPUs on macOS into `buf` and returns the populated slice.
/// Returns an empty slice on non-macOS or when no Metal devices are available.
pub fn observeAll(buf: []QdObservation) []QdObservation {
    return observeAllWithTotal(buf).slice;
}

pub const OsVersionTriple = struct {
    major: u32 = 0,
    minor: u32 = 0,
    patch: u32 = 0,
};

/// Test helper exposing `qd_observe_parse_os_version` on macOS.
pub fn parseOsVersionCForTest(version_str: [*:0]const u8) OsVersionTriple {
    if (comptime !is_macos) return .{};
    var maj: u32 = 0;
    var min: u32 = 0;
    var pat: u32 = 0;
    C.call(.qd_observe_parse_os_version, .{ version_str, &maj, &min, &pat });
    return .{ .major = maj, .minor = min, .patch = pat };
}

comptime {
    const ZigT = QdObservation;
    const CT = qd_observe_c.QdObservation;
    if (@sizeOf(ZigT) != @sizeOf(CT)) {
        @compileError("QdObservation size mismatch with qd_observe.h");
    }
    if (@alignOf(ZigT) != @alignOf(CT)) {
        @compileError("QdObservation align mismatch with qd_observe.h");
    }
    const z_info = @typeInfo(ZigT).@"struct";
    const c_info = @typeInfo(CT).@"struct";
    if (z_info.field_names.len != c_info.field_names.len) {
        @compileError("QdObservation field count mismatch with qd_observe.h");
    }
    for (z_info.field_names, c_info.field_names, z_info.field_types, c_info.field_types) |zn, cn, zt, ct| {
        if (!std.mem.eql(u8, zn, cn)) {
            @compileError("QdObservation field name/order mismatch: " ++ zn ++ " vs " ++ cn);
        }
        if (@sizeOf(zt) != @sizeOf(ct)) {
            @compileError("QdObservation field size mismatch: " ++ zn);
        }
        if (@alignOf(zt) != @alignOf(ct)) {
            @compileError("QdObservation field align mismatch: " ++ zn);
        }
    }
    if (@offsetOf(ZigT, "name") != @offsetOf(CT, "name") or
        @offsetOf(ZigT, "arch_name") != @offsetOf(CT, "arch_name") or
        @offsetOf(ZigT, "registry_id") != @offsetOf(CT, "registry_id") or
        @offsetOf(ZigT, "max_buffer_length") != @offsetOf(CT, "max_buffer_length") or
        @offsetOf(ZigT, "recommended_working_set_size") != @offsetOf(CT, "recommended_working_set_size") or
        @offsetOf(ZigT, "memory_size_bytes") != @offsetOf(CT, "memory_size_bytes") or
        @offsetOf(ZigT, "max_threadgroup_memory_length") != @offsetOf(CT, "max_threadgroup_memory_length") or
        @offsetOf(ZigT, "max_threads_per_threadgroup") != @offsetOf(CT, "max_threads_per_threadgroup") or
        @offsetOf(ZigT, "gpu_cores") != @offsetOf(CT, "gpu_cores") or
        @offsetOf(ZigT, "iogpu_resource_limit") != @offsetOf(CT, "iogpu_resource_limit") or
        @offsetOf(ZigT, "os_major") != @offsetOf(CT, "os_major") or
        @offsetOf(ZigT, "os_minor") != @offsetOf(CT, "os_minor") or
        @offsetOf(ZigT, "os_patch") != @offsetOf(CT, "os_patch") or
        @offsetOf(ZigT, "has_unified_memory") != @offsetOf(CT, "has_unified_memory") or
        @offsetOf(ZigT, "supports_apple7") != @offsetOf(CT, "supports_apple7") or
        @offsetOf(ZigT, "supports_apple8") != @offsetOf(CT, "supports_apple8") or
        @offsetOf(ZigT, "supports_apple9") != @offsetOf(CT, "supports_apple9") or
        @offsetOf(ZigT, "supports_apple10") != @offsetOf(CT, "supports_apple10") or
        @offsetOf(ZigT, "supports_metal3") != @offsetOf(CT, "supports_metal3") or
        @offsetOf(ZigT, "supports_residency_sets") != @offsetOf(CT, "supports_residency_sets") or
        @offsetOf(ZigT, "os_at_least_macos_15") != @offsetOf(CT, "os_at_least_macos_15") or
        @offsetOf(ZigT, "os_at_least_macos_26") != @offsetOf(CT, "os_at_least_macos_26") or
        @offsetOf(ZigT, "os_at_least_macos_26_2") != @offsetOf(CT, "os_at_least_macos_26_2") or
        @offsetOf(ZigT, "os_at_least_macos_27") != @offsetOf(CT, "os_at_least_macos_27") or
        @offsetOf(ZigT, "_pad0") != @offsetOf(CT, "_pad0") or
        @offsetOf(ZigT, "_pad1") != @offsetOf(CT, "_pad1"))
    {
        @compileError("QdObservation field offset mismatch with qd_observe.h");
    }
}

test "qd_observe: C OS version triple parser handles dotted triples and malformed strings" {
    if (comptime !is_macos) return;
    try std.testing.expectEqual(OsVersionTriple{ .major = 26, .minor = 2, .patch = 1 }, parseOsVersionCForTest("26.2.1"));
    try std.testing.expectEqual(OsVersionTriple{ .major = 26, .minor = 2, .patch = 0 }, parseOsVersionCForTest("26.2"));
    try std.testing.expectEqual(OsVersionTriple{ .major = 26, .minor = 1, .patch = 0 }, parseOsVersionCForTest("26.1"));
    try std.testing.expectEqual(OsVersionTriple{ .major = 27, .minor = 0, .patch = 0 }, parseOsVersionCForTest("27"));
    try std.testing.expectEqual(OsVersionTriple{ .major = 15, .minor = 4, .patch = 2 }, parseOsVersionCForTest("15.4.2"));
    try std.testing.expectEqual(OsVersionTriple{ .major = 0, .minor = 0, .patch = 0 }, parseOsVersionCForTest(""));
    try std.testing.expectEqual(OsVersionTriple{ .major = 0, .minor = 0, .patch = 0 }, parseOsVersionCForTest("invalid"));
}
