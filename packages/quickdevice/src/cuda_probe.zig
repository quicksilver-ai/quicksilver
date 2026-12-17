//! Runtime-only CUDA Driver capability probe for `quickdevice` (#296 Step 1).
//!
//! Lazily opens `libcuda.so.1` on 64-bit Linux (never at library load time; opt-out via
//! `QUICKDEVICE_NO_CUDA=1` or `ProbeOptions.query_cuda = false`) and populates `DeviceProfile`
//! with `Origin.cuda` provenance for directly queried driver attributes (`Origin.derived` for
//! derived features/working-set estimates, `Origin.host` for host-RAM unified fallback).
//! Zero CUDA headers, SDK, or link-time dependencies.
//!
//! Exposes `queryDriver`, `applyCudaProbe`, and `probeWithLoader` so headless unit tests on
//! macOS and Linux exercise missing-library (`dlopen == null`), missing-symbol (`dlsym == null`),
//! failed `cuInit`, and failed attribute queries deterministically.

const std = @import("std");
const builtin = @import("builtin");
const prof = @import("profile.zig");
const devmatch = @import("devmatch.zig");

const Allocator = std.mem.Allocator;
const DeviceProfile = prof.DeviceProfile;

// CUDA driver `CUdevice_attribute` IDs (ABI-stable across CUDA 11/12/13).
pub const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 1;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: c_int = 8;
pub const CU_DEVICE_ATTRIBUTE_WARP_SIZE: c_int = 10;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CU_DEVICE_ATTRIBUTE_INTEGRATED: c_int = 18;
pub const CU_DEVICE_ATTRIBUTE_PCI_BUS_ID: c_int = 33;
pub const CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID: c_int = 34;
pub const CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING: c_int = 41;
pub const CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID: c_int = 50;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS: c_int = 88;
pub const CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS: c_int = 89;

pub const DriverApi = struct {
    cuInit: *const fn (u32) callconv(.c) c_int,
    cuDeviceGet: *const fn (*c_int, c_int) callconv(.c) c_int,
    cuDriverGetVersion: *const fn (*c_int) callconv(.c) c_int,
    cuDeviceGetName: *const fn ([*]u8, c_int, c_int) callconv(.c) c_int,
    cuDeviceGetAttribute: *const fn (*c_int, c_int, c_int) callconv(.c) c_int,
    cuDeviceTotalMem_v2: *const fn (*usize, c_int) callconv(.c) c_int,
};

pub const DlLoader = struct {
    dlopen_fn: *const fn ([*:0]const u8) ?*anyopaque,
    dlsym_fn: *const fn (*anyopaque, [*:0]const u8) ?*anyopaque,
    dlclose_fn: *const fn (*anyopaque) void,
};

pub const CudaProbeInfo = struct {
    ordinal: u32 = 0,
    name_buf: [128]u8 = @splat(0),
    name_len: usize = 0,
    driver_version_raw: u32 = 0,
    total_mem_bytes: u64 = 0,
    max_threads_per_block: u32 = 0,
    shared_mem_per_block_bytes: u32 = 0,
    warp_size: u32 = 0,
    multiprocessor_count: u32 = 0,
    has_cc_major: bool = false,
    has_cc_minor: bool = false,
    cc_major: u16 = 0,
    cc_minor: u16 = 0,
    has_integrated: bool = false,
    integrated: bool = false,
    has_unified_addressing: bool = false,
    unified_addressing: bool = false,
    has_pageable_memory_access: bool = false,
    pageable_memory_access: bool = false,
    has_concurrent_managed_access: bool = false,
    concurrent_managed_access: bool = false,
    has_pci: bool = false,
    pci_domain: u32 = 0,
    pci_bus: u32 = 0,
    pci_device: u32 = 0,

    pub fn name(self: *const CudaProbeInfo) []const u8 {
        return self.name_buf[0..self.name_len];
    }
};

fn queryAttr(cu: *const DriverApi, ordinal: c_int, attr_id: c_int) ?i32 {
    var val: c_int = 0;
    if (cu.cuDeviceGetAttribute(&val, attr_id, ordinal) != 0) return null;
    return @intCast(val);
}

/// Query CUDA driver attributes using an already-bound `DriverApi` (works in headless unit tests).
/// Any failed attribute query stays unset (`0`/`false` with `has_* == false`) — never fabricated.
pub fn queryDriver(cu: *const DriverApi, ordinal_req: u32) ?CudaProbeInfo {
    if (cu.cuInit(0) != 0) return null;
    var ordinal: c_int = 0;
    if (cu.cuDeviceGet(&ordinal, @intCast(ordinal_req)) != 0) return null;

    var info: CudaProbeInfo = .{ .ordinal = ordinal_req };
    if (cu.cuDeviceGetName(&info.name_buf, @intCast(info.name_buf.len), ordinal) == 0) {
        info.name_len = std.mem.sliceTo(&info.name_buf, 0).len;
    }

    var drv_ver: c_int = 0;
    if (cu.cuDriverGetVersion(&drv_ver) == 0 and drv_ver > 0) {
        info.driver_version_raw = @intCast(drv_ver);
    }

    var mem_bytes: usize = 0;
    if (cu.cuDeviceTotalMem_v2(&mem_bytes, ordinal) == 0) {
        info.total_mem_bytes = mem_bytes;
    }

    if (queryAttr(cu, ordinal, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)) |v| {
        if (v > 0) info.max_threads_per_block = @intCast(v);
    }
    if (queryAttr(cu, ordinal, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)) |v| {
        if (v > 0) info.shared_mem_per_block_bytes = @intCast(v);
    }
    if (queryAttr(cu, ordinal, CU_DEVICE_ATTRIBUTE_WARP_SIZE)) |v| {
        if (v > 0) info.warp_size = @intCast(v);
    }
    if (queryAttr(cu, ordinal, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)) |v| {
        if (v > 0) info.multiprocessor_count = @intCast(v);
    }
    if (queryAttr(cu, ordinal, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)) |v| {
        if (v > 0) {
            info.has_cc_major = true;
            info.cc_major = @intCast(v);
        }
    }
    if (queryAttr(cu, ordinal, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)) |v| {
        if (v >= 0) {
            info.has_cc_minor = true;
            info.cc_minor = @intCast(v);
        }
    }
    if (queryAttr(cu, ordinal, CU_DEVICE_ATTRIBUTE_INTEGRATED)) |v| {
        info.has_integrated = true;
        info.integrated = v != 0;
    }
    if (queryAttr(cu, ordinal, CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING)) |v| {
        info.has_unified_addressing = true;
        info.unified_addressing = v != 0;
    }
    if (queryAttr(cu, ordinal, CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS)) |v| {
        info.has_pageable_memory_access = true;
        info.pageable_memory_access = v != 0;
    }
    if (queryAttr(cu, ordinal, CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS)) |v| {
        info.has_concurrent_managed_access = true;
        info.concurrent_managed_access = v != 0;
    }

    const bus_opt = queryAttr(cu, ordinal, CU_DEVICE_ATTRIBUTE_PCI_BUS_ID);
    const dev_opt = queryAttr(cu, ordinal, CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID);
    if (bus_opt != null and dev_opt != null and (bus_opt.? != 0 or dev_opt.? != 0)) {
        const dom = queryAttr(cu, ordinal, CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID) orelse 0;
        info.has_pci = true;
        info.pci_domain = if (dom >= 0) @intCast(dom) else 0;
        info.pci_bus = if (bus_opt.? >= 0) @intCast(bus_opt.?) else 0;
        info.pci_device = if (dev_opt.? >= 0) @intCast(dev_opt.?) else 0;
    }
    return info;
}

/// Applies a completed `CudaProbeInfo` to `profile` with exact provenance:
/// - `.cuda` for directly queried CUDA driver attributes
/// - `.host` for host-RAM unified-memory fallback
/// - `.derived` for working-set estimate and CC-derived ISA feature tags
pub fn applyCudaProbe(
    allocator: Allocator,
    profile: *DeviceProfile,
    info: CudaProbeInfo,
    host_ram_bytes: u64,
) !void {
    const prior = profile.source;
    profile.source = .cuda;
    defer profile.source = prior;

    profile.vendor = .nvidia;
    profile.provenance.vendor = .cuda;

    const clean_name = std.mem.trim(u8, info.name(), " \t\r\n");
    if (clean_name.len > 0) {
        try profile.setChip(allocator, clean_name);
    }

    if (info.driver_version_raw > 0) {
        const major: u32 = info.driver_version_raw / 1000;
        const minor: u32 = (info.driver_version_raw % 1000) / 10;
        profile.api_version = (major << 16) | (minor & 0xffff);
        profile.provenance.api_version = .cuda;
        const drv_s = try std.fmt.allocPrint(allocator, "CUDA {d}.{d}", .{ major, minor });
        defer allocator.free(drv_s);
        try profile.setDriverVersion(allocator, drv_s);
        profile.provenance.driver_version = .derived;
    }

    const coherent_unified = info.has_pageable_memory_access and info.pageable_memory_access and
        info.has_concurrent_managed_access and info.concurrent_managed_access and
        info.has_cc_major and info.has_cc_minor and info.cc_major >= 12 and info.cc_minor == 1;
    var is_unified = false;
    if (info.has_integrated) {
        is_unified = info.integrated or coherent_unified;
        profile.unified_memory = is_unified;
        profile.provenance.unified_memory = if (info.integrated or !coherent_unified) .cuda else .derived;
    } else if (coherent_unified) {
        is_unified = true;
        profile.unified_memory = true;
        profile.provenance.unified_memory = .derived;
    }

    if (info.total_mem_bytes > 0) {
        profile.max_buffer_bytes = info.total_mem_bytes;
        profile.provenance.max_buffer_bytes = .cuda;
        profile.recommended_working_set_bytes = info.total_mem_bytes - (info.total_mem_bytes / 8);
        profile.provenance.recommended_working_set_bytes = .derived;
        profile.vram_gb = devmatch.bytesToMemoryGb(info.total_mem_bytes);
        profile.provenance.vram_gb = .cuda;
    } else if (is_unified and host_ram_bytes > 0) {
        profile.max_buffer_bytes = host_ram_bytes;
        profile.provenance.max_buffer_bytes = .host;
        profile.recommended_working_set_bytes = host_ram_bytes - (host_ram_bytes / 8);
        profile.provenance.recommended_working_set_bytes = .derived;
        profile.vram_gb = devmatch.bytesToMemoryGb(host_ram_bytes);
        profile.provenance.vram_gb = .host;
    }

    if (info.max_threads_per_block > 0) {
        profile.max_threads_per_group = info.max_threads_per_block;
        profile.provenance.max_threads_per_group = .cuda;
    }
    if (info.shared_mem_per_block_bytes > 0) {
        profile.shared_mem_per_block_bytes = info.shared_mem_per_block_bytes;
        profile.provenance.shared_mem_per_block_bytes = .cuda;
        profile.shared_mem_kb = info.shared_mem_per_block_bytes / 1024;
        profile.provenance.shared_mem_kb = .cuda;
    }
    if (info.warp_size > 0) {
        profile.wave_size = info.warp_size;
        profile.provenance.wave_size = .cuda;
    }
    if (info.multiprocessor_count > 0) {
        profile.gpu_cores = info.multiprocessor_count;
        profile.provenance.gpu_cores = .cuda;
    }

    if (info.has_cc_major and info.has_cc_minor) {
        profile.compute_capability_major = info.cc_major;
        profile.provenance.compute_capability_major = .cuda;
        profile.compute_capability_minor = info.cc_minor;
        profile.provenance.compute_capability_minor = .cuda;

        const fam = try std.fmt.allocPrint(allocator, "sm_{d}{d}", .{ info.cc_major, info.cc_minor });
        defer allocator.free(fam);
        try profile.setGpuFamily(allocator, fam);

        const ct = try std.fmt.allocPrint(allocator, "compute_{d}{d}", .{ info.cc_major, info.cc_minor });
        defer allocator.free(ct);
        try profile.setCompileTarget(allocator, ct);
        profile.provenance.compile_target = .derived;

        profile.source = .derived;
        if (info.cc_major >= 7) try profile.addFeature(allocator, "tensor_cores");
        if (info.cc_major >= 8) {
            try profile.addFeature(allocator, "bf16");
            try profile.addFeature(allocator, "fp16");
            try profile.addFeature(allocator, "int8");
        }
        if (info.cc_major >= 9 or (info.cc_major == 8 and info.cc_minor >= 9)) {
            try profile.addFeature(allocator, "fp8");
        }
        if (info.cc_major >= 9) {
            try profile.addFeature(allocator, "tma");
        }
        if (info.cc_major >= 10) {
            try profile.addFeature(allocator, "fp4");
        }
        profile.source = .cuda;
    }

    if (info.has_pageable_memory_access and info.pageable_memory_access) {
        try profile.addFeature(allocator, "pageable_memory_access");
    }
    if (info.has_concurrent_managed_access and info.concurrent_managed_access) {
        try profile.addFeature(allocator, "concurrent_managed_access");
    }

    const join_key = if (info.has_pci)
        try std.fmt.allocPrint(allocator, "pci:{x:0>4}:{x:0>2}:{x:0>2}.0", .{ info.pci_domain, info.pci_bus, info.pci_device })
    else
        try std.fmt.allocPrint(allocator, "ordinal:{d}", .{info.ordinal});
    defer allocator.free(join_key);
    try profile.setDeviceJoinKey(allocator, join_key);

    try profile.addEndpoint(allocator, "cuda");
}

pub const NvidiaProcInfo = struct {
    model: []const u8 = "",
    bus_location: []const u8 = "",
};

/// Parses `/proc/driver/nvidia/gpus/<bus>/information` text (pure helper for fallback & unit tests).
pub fn parseNvidiaGpuInfo(text: []const u8) NvidiaProcInfo {
    var out: NvidiaProcInfo = .{};
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (std.mem.startsWith(u8, trimmed, "Model:")) {
            out.model = std.mem.trim(u8, trimmed["Model:".len..], " \t\r");
        } else if (std.mem.startsWith(u8, trimmed, "Bus Location:")) {
            out.bus_location = std.mem.trim(u8, trimmed["Bus Location:".len..], " \t\r");
        }
    }
    return out;
}

/// Resolves CUDA driver symbols through `loader` and probes device 0 (testable on all OSes).
/// Returns `true` when `libcuda.so.1` opened, every symbol resolved, and `queryDriver` succeeded.
pub fn probeWithLoader(
    allocator: Allocator,
    profile: *DeviceProfile,
    host_ram_bytes: u64,
    loader: DlLoader,
) !bool {
    const lib = loader.dlopen_fn("libcuda.so.1") orelse return false;
    defer loader.dlclose_fn(lib);

    var cu: DriverApi = undefined;
    inline for (comptime std.meta.fieldNames(DriverApi)) |fname| {
        const sym = loader.dlsym_fn(lib, fname) orelse return false;
        @field(cu, fname) = @ptrCast(@alignCast(sym));
    }
    const info = queryDriver(&cu, 0) orelse return false;
    try applyCudaProbe(allocator, profile, info, host_ram_bytes);
    return true;
}

fn posixDlopen(name: [*:0]const u8) ?*anyopaque {
    return std.c.dlopen(name, .{ .LAZY = true });
}

fn posixDlsym(lib: *anyopaque, name: [*:0]const u8) ?*anyopaque {
    return std.c.dlsym(lib, name);
}

fn posixDlclose(lib: *anyopaque) void {
    _ = std.c.dlclose(lib);
}

/// Live runtime-only Linux CUDA driver probe via `dlopen("libcuda.so.1")`.
/// Returns `true` if a CUDA device was probed and applied, `false` otherwise.
pub fn probeLive(allocator: Allocator, profile: *DeviceProfile, host_ram_bytes: u64) !bool {
    if (comptime builtin.os.tag != .linux or @sizeOf(usize) != 8) return false;
    return probeWithLoader(allocator, profile, host_ram_bytes, .{
        .dlopen_fn = &posixDlopen,
        .dlsym_fn = &posixDlsym,
        .dlclose_fn = &posixDlclose,
    });
}
