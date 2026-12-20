//! Zero-stub hardware capability probing, device catalog enrichment, and declared-YAML
//! overlay resolution for `quickdevice`.
//!
//! - macOS: `sysctlbyname` (`machdep.cpu.brand_string`, `hw.ncpu`, `hw.memsize`,
//!   `kern.osproductversion`) + lazy Objective-C Metal probe (`qd_metal_probe`)
//! - Linux: `/proc/cpuinfo`, `/proc/meminfo`, `/etc/os-release`, `/sys/class/drm/card*`,
//!   AMD KFD topology (`/sys/class/kfd/kfd/topology/nodes/*/properties` for RDNA4 `gfx1200`/`gfx1201`),
//!   NVIDIA `/proc/driver/nvidia/*`, plus clean CPU fallback
//! - Built-in device catalog for Apple M1..M5 Max/Ultra, AMD RDNA 4 (RX 9070 / 9070 XT / 9060 XT),
//!   AMD MI300X, and NVIDIA RTX 4090 / 5090 / H100 / B200
//! - Overlay merge order (later wins): probed -> `~/.quickdevice/device.yaml` -> `./quickdevice.yaml` -> explicit file;
//!   the project-local `./quickdevice.yaml` may only narrow the probed profile, never add capabilities or identity.

const std = @import("std");
const builtin = @import("builtin");
const fsopen = @import("fsopen");
const prof = @import("profile.zig");
const yaml = @import("yaml.zig");
const devmatch = @import("devmatch.zig");

const Allocator = std.mem.Allocator;
const DeviceProfile = prof.DeviceProfile;
const Vendor = prof.Vendor;
const Arch = prof.Arch;
const Os = prof.Os;

pub const ProbeOptions = struct {
    /// On macOS, whether to invoke `MTLCreateSystemDefaultDevice()` via `qd_metal_probe`.
    /// Headless unit tests set this to `false`.
    query_metal: bool = true,
    /// Whether to apply declared overlays (`~/.quickdevice/device.yaml`, `./quickdevice.yaml`, `QUICKDEVICE_FILE`).
    load_overlays: bool = true,
    /// Optional home directory resolved once by the caller (`qsenv` `.home`) for `~/.quickdevice/device.yaml`.
    home: ?[]const u8 = null,
    /// Optional environment overlay path resolved once by the caller (`qsenv` `.quickdevice_file`).
    overlay_path: ?[]const u8 = null,
    /// Optional explicit declared YAML path overlaid last (highest priority).
    explicit_overlay_path: ?[]const u8 = null,
};

// ── Built-In Hardware Catalog ────────────────────────────────────────────────

pub const CatalogEntry = struct {
    match_substring: []const u8,
    device_id: []const u8,
    chip: []const u8,
    vendor: Vendor,
    gpu_family: []const u8,
    pci_vendor: u16 = 0,
    pci_device: u16 = 0,
    default_gpu_cores: u32,
    default_vram_gb: u32,
    unified_memory: bool,
    memory_bandwidth_gbs: u32,
    shared_mem_kb: u32,
    max_threads_per_group: u32,
    endpoints: []const []const u8,
    features: []const []const u8,
};

const EP_APPLE_METAL4 = [_][]const u8{ "metal", "metal4", "cpu" };
const EP_APPLE_METAL = [_][]const u8{ "metal", "cpu" };
const EP_AMD_RDNA4 = [_][]const u8{ "rdna4", "hip", "cpu" };
const EP_AMD_HIP = [_][]const u8{ "hip", "cpu" };
const EP_NVIDIA_CUDA = [_][]const u8{ "cuda", "cpu" };

const FEAT_APPLE_M5 = [_][]const u8{
    "metal4",
    "nax_int8",
    "nax_bf16",
    "bf16",
    "fp16",
    "int8",
    "simdgroup_matrix",
    "flash_attn",
};
const FEAT_APPLE_M4 = [_][]const u8{
    "bf16",
    "fp16",
    "int8",
    "simdgroup_matrix",
    "flash_attn",
};
const FEAT_APPLE_M3 = [_][]const u8{
    "bf16",
    "fp16",
    "int8",
    "simdgroup_matrix",
    "flash_attn",
};
const FEAT_APPLE_M1_M2 = [_][]const u8{
    "fp16",
    "int8",
    "simdgroup_matrix",
    "flash_attn",
};
const FEAT_AMD_RDNA4 = [_][]const u8{
    "rdna4",
    "wmma_bf16",
    "wmma_fp8",
    "fp8",
    "bf16",
    "fp16",
    "int8",
    "wave32",
    "flash_attn",
};
const FEAT_AMD_CDNA3 = [_][]const u8{
    "mfma",
    "fp8",
    "bf16",
    "fp16",
    "int8",
    "wave64",
    "flash_attn",
};
const FEAT_NVIDIA_BLACKWELL = [_][]const u8{
    "fp4",
    "fp8",
    "bf16",
    "fp16",
    "int8",
    "tma",
    "tensor_cores",
    "flash_attn",
};
const FEAT_NVIDIA_HOPPER = [_][]const u8{
    "fp8",
    "bf16",
    "fp16",
    "int8",
    "tma",
    "tensor_cores",
    "flash_attn",
};
const FEAT_NVIDIA_ADA = [_][]const u8{
    "fp8",
    "bf16",
    "fp16",
    "int8",
    "tensor_cores",
    "flash_attn",
};

/// Ordered most-specific-first so "M5 Ultra" matches before "M5", and "RX 9070 XT" before "RX 9070".
pub const CATALOG = [_]CatalogEntry{
    // Apple Silicon M5 (Apple10 + Metal 4 + NAX)
    .{
        .match_substring = "M5 Ultra",
        .device_id = "apple-m5-ultra-80c",
        .chip = "Apple M5 Ultra",
        .vendor = .apple,
        .gpu_family = "apple10",
        .default_gpu_cores = 80,
        .default_vram_gb = 512,
        .unified_memory = true,
        .memory_bandwidth_gbs = 1228,
        .shared_mem_kb = 32,
        .max_threads_per_group = 1024,
        .endpoints = &EP_APPLE_METAL4,
        .features = &FEAT_APPLE_M5,
    },
    .{
        .match_substring = "M5 Max",
        .device_id = "apple-m5-max",
        .chip = "Apple M5 Max",
        .vendor = .apple,
        .gpu_family = "apple10",
        .default_gpu_cores = 40,
        .default_vram_gb = 128,
        .unified_memory = true,
        .memory_bandwidth_gbs = 614,
        .shared_mem_kb = 32,
        .max_threads_per_group = 1024,
        .endpoints = &EP_APPLE_METAL4,
        .features = &FEAT_APPLE_M5,
    },
    .{
        .match_substring = "M5 Pro",
        .device_id = "apple-m5-pro",
        .chip = "Apple M5 Pro",
        .vendor = .apple,
        .gpu_family = "apple10",
        .default_gpu_cores = 20,
        .default_vram_gb = 48,
        .unified_memory = true,
        .memory_bandwidth_gbs = 307,
        .shared_mem_kb = 32,
        .max_threads_per_group = 1024,
        .endpoints = &EP_APPLE_METAL4,
        .features = &FEAT_APPLE_M5,
    },
    .{
        .match_substring = "M5",
        .device_id = "apple-m5",
        .chip = "Apple M5",
        .vendor = .apple,
        .gpu_family = "apple10",
        .default_gpu_cores = 10,
        .default_vram_gb = 24,
        .unified_memory = true,
        .memory_bandwidth_gbs = 153,
        .shared_mem_kb = 32,
        .max_threads_per_group = 1024,
        .endpoints = &EP_APPLE_METAL4,
        .features = &FEAT_APPLE_M5,
    },
    // Apple Silicon M4 (Apple9)
    .{
        .match_substring = "M4 Max",
        .device_id = "apple-m4-max",
        .chip = "Apple M4 Max",
        .vendor = .apple,
        .gpu_family = "apple9",
        .default_gpu_cores = 40,
        .default_vram_gb = 128,
        .unified_memory = true,
        .memory_bandwidth_gbs = 546,
        .shared_mem_kb = 32,
        .max_threads_per_group = 1024,
        .endpoints = &EP_APPLE_METAL,
        .features = &FEAT_APPLE_M4,
    },
    .{
        .match_substring = "M4 Pro",
        .device_id = "apple-m4-pro",
        .chip = "Apple M4 Pro",
        .vendor = .apple,
        .gpu_family = "apple9",
        .default_gpu_cores = 20,
        .default_vram_gb = 48,
        .unified_memory = true,
        .memory_bandwidth_gbs = 273,
        .shared_mem_kb = 32,
        .max_threads_per_group = 1024,
        .endpoints = &EP_APPLE_METAL,
        .features = &FEAT_APPLE_M4,
    },
    .{
        .match_substring = "M4",
        .device_id = "apple-m4",
        .chip = "Apple M4",
        .vendor = .apple,
        .gpu_family = "apple9",
        .default_gpu_cores = 10,
        .default_vram_gb = 24,
        .unified_memory = true,
        .memory_bandwidth_gbs = 120,
        .shared_mem_kb = 32,
        .max_threads_per_group = 1024,
        .endpoints = &EP_APPLE_METAL,
        .features = &FEAT_APPLE_M4,
    },
    // Apple Silicon M3 (Apple9)
    .{
        .match_substring = "M3 Ultra",
        .device_id = "apple-m3-ultra",
        .chip = "Apple M3 Ultra",
        .vendor = .apple,
        .gpu_family = "apple9",
        .default_gpu_cores = 80,
        .default_vram_gb = 512,
        .unified_memory = true,
        .memory_bandwidth_gbs = 819,
        .shared_mem_kb = 32,
        .max_threads_per_group = 1024,
        .endpoints = &EP_APPLE_METAL,
        .features = &FEAT_APPLE_M3,
    },
    .{
        .match_substring = "M3 Max",
        .device_id = "apple-m3-max",
        .chip = "Apple M3 Max",
        .vendor = .apple,
        .gpu_family = "apple9",
        .default_gpu_cores = 40,
        .default_vram_gb = 128,
        .unified_memory = true,
        .memory_bandwidth_gbs = 400,
        .shared_mem_kb = 32,
        .max_threads_per_group = 1024,
        .endpoints = &EP_APPLE_METAL,
        .features = &FEAT_APPLE_M3,
    },
    .{
        .match_substring = "M3 Pro",
        .device_id = "apple-m3-pro",
        .chip = "Apple M3 Pro",
        .vendor = .apple,
        .gpu_family = "apple9",
        .default_gpu_cores = 18,
        .default_vram_gb = 36,
        .unified_memory = true,
        .memory_bandwidth_gbs = 150,
        .shared_mem_kb = 32,
        .max_threads_per_group = 1024,
        .endpoints = &EP_APPLE_METAL,
        .features = &FEAT_APPLE_M3,
    },
    .{
        .match_substring = "M3",
        .device_id = "apple-m3",
        .chip = "Apple M3",
        .vendor = .apple,
        .gpu_family = "apple9",
        .default_gpu_cores = 10,
        .default_vram_gb = 16,
        .unified_memory = true,
        .memory_bandwidth_gbs = 100,
        .shared_mem_kb = 32,
        .max_threads_per_group = 1024,
        .endpoints = &EP_APPLE_METAL,
        .features = &FEAT_APPLE_M3,
    },
    // Apple Silicon M2 (Apple8)
    .{
        .match_substring = "M2 Ultra",
        .device_id = "apple-m2-ultra",
        .chip = "Apple M2 Ultra",
        .vendor = .apple,
        .gpu_family = "apple8",
        .default_gpu_cores = 76,
        .default_vram_gb = 192,
        .unified_memory = true,
        .memory_bandwidth_gbs = 800,
        .shared_mem_kb = 32,
        .max_threads_per_group = 1024,
        .endpoints = &EP_APPLE_METAL,
        .features = &FEAT_APPLE_M1_M2,
    },
    .{
        .match_substring = "M2 Max",
        .device_id = "apple-m2-max",
        .chip = "Apple M2 Max",
        .vendor = .apple,
        .gpu_family = "apple8",
        .default_gpu_cores = 38,
        .default_vram_gb = 96,
        .unified_memory = true,
        .memory_bandwidth_gbs = 400,
        .shared_mem_kb = 32,
        .max_threads_per_group = 1024,
        .endpoints = &EP_APPLE_METAL,
        .features = &FEAT_APPLE_M1_M2,
    },
    .{
        .match_substring = "M2 Pro",
        .device_id = "apple-m2-pro",
        .chip = "Apple M2 Pro",
        .vendor = .apple,
        .gpu_family = "apple8",
        .default_gpu_cores = 19,
        .default_vram_gb = 32,
        .unified_memory = true,
        .memory_bandwidth_gbs = 200,
        .shared_mem_kb = 32,
        .max_threads_per_group = 1024,
        .endpoints = &EP_APPLE_METAL,
        .features = &FEAT_APPLE_M1_M2,
    },
    .{
        .match_substring = "M2",
        .device_id = "apple-m2",
        .chip = "Apple M2",
        .vendor = .apple,
        .gpu_family = "apple8",
        .default_gpu_cores = 10,
        .default_vram_gb = 16,
        .unified_memory = true,
        .memory_bandwidth_gbs = 100,
        .shared_mem_kb = 32,
        .max_threads_per_group = 1024,
        .endpoints = &EP_APPLE_METAL,
        .features = &FEAT_APPLE_M1_M2,
    },
    // Apple Silicon M1 (Apple7)
    .{
        .match_substring = "M1 Ultra",
        .device_id = "apple-m1-ultra",
        .chip = "Apple M1 Ultra",
        .vendor = .apple,
        .gpu_family = "apple7",
        .default_gpu_cores = 64,
        .default_vram_gb = 128,
        .unified_memory = true,
        .memory_bandwidth_gbs = 800,
        .shared_mem_kb = 32,
        .max_threads_per_group = 1024,
        .endpoints = &EP_APPLE_METAL,
        .features = &FEAT_APPLE_M1_M2,
    },
    .{
        .match_substring = "M1 Max",
        .device_id = "apple-m1-max",
        .chip = "Apple M1 Max",
        .vendor = .apple,
        .gpu_family = "apple7",
        .default_gpu_cores = 32,
        .default_vram_gb = 64,
        .unified_memory = true,
        .memory_bandwidth_gbs = 400,
        .shared_mem_kb = 32,
        .max_threads_per_group = 1024,
        .endpoints = &EP_APPLE_METAL,
        .features = &FEAT_APPLE_M1_M2,
    },
    .{
        .match_substring = "M1 Pro",
        .device_id = "apple-m1-pro",
        .chip = "Apple M1 Pro",
        .vendor = .apple,
        .gpu_family = "apple7",
        .default_gpu_cores = 16,
        .default_vram_gb = 32,
        .unified_memory = true,
        .memory_bandwidth_gbs = 200,
        .shared_mem_kb = 32,
        .max_threads_per_group = 1024,
        .endpoints = &EP_APPLE_METAL,
        .features = &FEAT_APPLE_M1_M2,
    },
    .{
        .match_substring = "M1",
        .device_id = "apple-m1",
        .chip = "Apple M1",
        .vendor = .apple,
        .gpu_family = "apple7",
        .default_gpu_cores = 8,
        .default_vram_gb = 16,
        .unified_memory = true,
        .memory_bandwidth_gbs = 68,
        .shared_mem_kb = 32,
        .max_threads_per_group = 1024,
        .endpoints = &EP_APPLE_METAL,
        .features = &FEAT_APPLE_M1_M2,
    },
    // AMD RDNA 4 (GFX12) & CDNA3
    .{
        .match_substring = "RX 9070 XT",
        .device_id = "amd-rx-9070-xt-rdna4",
        .chip = "AMD Radeon RX 9070 XT",
        .vendor = .amd,
        .gpu_family = "gfx1201",
        .pci_vendor = 0x1002,
        .pci_device = 0x7550,
        .default_gpu_cores = 64,
        .default_vram_gb = 16,
        .unified_memory = false,
        .memory_bandwidth_gbs = 640,
        .shared_mem_kb = 64,
        .max_threads_per_group = 1024,
        .endpoints = &EP_AMD_RDNA4,
        .features = &FEAT_AMD_RDNA4,
    },
    .{
        .match_substring = "RX 9070",
        .device_id = "amd-rx-9070-rdna4",
        .chip = "AMD Radeon RX 9070",
        .vendor = .amd,
        .gpu_family = "gfx1201",
        .pci_vendor = 0x1002,
        .pci_device = 0x7551,
        .default_gpu_cores = 56,
        .default_vram_gb = 16,
        .unified_memory = false,
        .memory_bandwidth_gbs = 640,
        .shared_mem_kb = 64,
        .max_threads_per_group = 1024,
        .endpoints = &EP_AMD_RDNA4,
        .features = &FEAT_AMD_RDNA4,
    },
    .{
        .match_substring = "RX 9060 XT",
        .device_id = "amd-rx-9060-xt-rdna4",
        .chip = "AMD Radeon RX 9060 XT",
        .vendor = .amd,
        .gpu_family = "gfx1200",
        .pci_vendor = 0x1002,
        .pci_device = 0x7590,
        .default_gpu_cores = 32,
        .default_vram_gb = 16,
        .unified_memory = false,
        .memory_bandwidth_gbs = 320,
        .shared_mem_kb = 64,
        .max_threads_per_group = 1024,
        .endpoints = &EP_AMD_RDNA4,
        .features = &FEAT_AMD_RDNA4,
    },
    .{
        .match_substring = "MI300X",
        .device_id = "amd-mi300x",
        .chip = "AMD Instinct MI300X",
        .vendor = .amd,
        .gpu_family = "gfx942",
        .pci_vendor = 0x1002,
        .pci_device = 0x74a1,
        .default_gpu_cores = 304,
        .default_vram_gb = 192,
        .unified_memory = false,
        .memory_bandwidth_gbs = 5300,
        .shared_mem_kb = 64,
        .max_threads_per_group = 1024,
        .endpoints = &EP_AMD_HIP,
        .features = &FEAT_AMD_CDNA3,
    },
    // NVIDIA CUDA (Blackwell / Hopper / Ada)
    .{
        .match_substring = "B200",
        .device_id = "nvidia-b200",
        .chip = "NVIDIA B200",
        .vendor = .nvidia,
        .gpu_family = "sm_100",
        .pci_vendor = 0x10de,
        .pci_device = 0x2901,
        .default_gpu_cores = 148,
        .default_vram_gb = 192,
        .unified_memory = false,
        .memory_bandwidth_gbs = 8000,
        .shared_mem_kb = 228,
        .max_threads_per_group = 1024,
        .endpoints = &EP_NVIDIA_CUDA,
        .features = &FEAT_NVIDIA_BLACKWELL,
    },
    .{
        .match_substring = "RTX 5090",
        .device_id = "nvidia-rtx-5090",
        .chip = "NVIDIA RTX 5090",
        .vendor = .nvidia,
        .gpu_family = "sm_100",
        .pci_vendor = 0x10de,
        .pci_device = 0x2b85,
        .default_gpu_cores = 170,
        .default_vram_gb = 32,
        .unified_memory = false,
        .memory_bandwidth_gbs = 1792,
        .shared_mem_kb = 128,
        .max_threads_per_group = 1024,
        .endpoints = &EP_NVIDIA_CUDA,
        .features = &FEAT_NVIDIA_BLACKWELL,
    },
    .{
        .match_substring = "H100",
        .device_id = "nvidia-h100",
        .chip = "NVIDIA H100",
        .vendor = .nvidia,
        .gpu_family = "sm_90",
        .pci_vendor = 0x10de,
        .pci_device = 0x2330,
        .default_gpu_cores = 132,
        .default_vram_gb = 80,
        .unified_memory = false,
        .memory_bandwidth_gbs = 3350,
        .shared_mem_kb = 228,
        .max_threads_per_group = 1024,
        .endpoints = &EP_NVIDIA_CUDA,
        .features = &FEAT_NVIDIA_HOPPER,
    },
    .{
        .match_substring = "RTX 4090",
        .device_id = "nvidia-rtx-4090",
        .chip = "NVIDIA RTX 4090",
        .vendor = .nvidia,
        .gpu_family = "sm_89",
        .pci_vendor = 0x10de,
        .pci_device = 0x2684,
        .default_gpu_cores = 128,
        .default_vram_gb = 24,
        .unified_memory = false,
        .memory_bandwidth_gbs = 1008,
        .shared_mem_kb = 100,
        .max_threads_per_group = 1024,
        .endpoints = &EP_NVIDIA_CUDA,
        .features = &FEAT_NVIDIA_ADA,
    },
};

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

pub fn lookupCatalogByChip(chip: []const u8) ?*const CatalogEntry {
    if (chip.len == 0) return null;
    for (&CATALOG) |*entry| {
        if (containsIgnoreCase(chip, entry.match_substring)) return entry;
    }
    return null;
}

pub fn lookupCatalogByPci(pci_vendor: u16, pci_device: u16) ?*const CatalogEntry {
    if (pci_vendor == 0 or pci_device == 0) return null;
    for (&CATALOG) |*entry| {
        if (entry.pci_vendor == pci_vendor and entry.pci_device == pci_device) return entry;
    }
    return null;
}

pub fn lookupCatalogByGfxFamily(gfx_family: []const u8) ?*const CatalogEntry {
    if (gfx_family.len == 0) return null;
    for (&CATALOG) |*entry| {
        if (std.ascii.eqlIgnoreCase(entry.gpu_family, gfx_family)) return entry;
    }
    return null;
}

/// Fills missing fields on `profile` from a matched `CatalogEntry` without clobbering
/// values already measured directly from hardware.
pub fn applyCatalogEntry(allocator: Allocator, profile: *DeviceProfile, entry: *const CatalogEntry) !void {
    const prior = profile.source;
    profile.source = .catalog;
    defer profile.source = prior;
    if (!profile.present(.device_id)) try profile.setField(allocator, .device_id, entry.device_id, .catalog);
    if (!profile.present(.name)) try profile.setField(allocator, .name, entry.device_id, .catalog);
    if (!profile.present(.chip)) try profile.setField(allocator, .chip, entry.chip, .catalog);
    if (!profile.present(.vendor)) try profile.setField(allocator, .vendor, entry.vendor, .catalog);
    if (!profile.present(.gpu_family)) try profile.setField(allocator, .gpu_family, entry.gpu_family, .catalog);
    if (!profile.present(.unified_memory)) try profile.setField(allocator, .unified_memory, entry.unified_memory, .catalog);
    inline for (.{ prof.ScalarField.memory_bandwidth_gbs, prof.ScalarField.shared_mem_kb, prof.ScalarField.max_threads_per_group }) |f| {
        if (!profile.present(f)) {
            try profile.setField(allocator, f, @field(entry, @tagName(f)), .catalog);
        }
    }
    // Configurable capacities and NAX eligibility require observations or declarations.
    for (entry.endpoints) |ep| {
        if (!std.mem.eql(u8, ep, "metal4")) try profile.addEndpoint(allocator, ep);
    }
    for (entry.features) |feat| {
        if (std.mem.startsWith(u8, feat, "nax_") or std.mem.eql(u8, feat, "metal4")) continue;
        try profile.addFeature(allocator, feat);
    }
}

// ── macOS Probing (`sysctlbyname` + lazy `qd_metal_probe`) ───────────────────

pub const QdMetalInfo = extern struct {
    name: [128]u8,
    max_buffer_length: u64,
    recommended_working_set_size: u64,
    max_threadgroup_memory_length: u32,
    max_threads_per_threadgroup: u32,
    language_version: u32,
    apple_family: u32,
    has_unified_memory: u8,
    supports_nax: u8,
    supports_metal4: u8,
    supports_bfloat: u8,
};

const macos_ffi = if (builtin.os.tag == .macos) struct {
    extern "c" fn sysctlbyname(
        name: [*:0]const u8,
        oldp: ?*anyopaque,
        oldlenp: *usize,
        newp: ?*const anyopaque,
        newlen: usize,
    ) c_int;
    extern "c" fn qd_metal_probe(out_info: *QdMetalInfo) c_int;
} else struct {};

fn sysctlStringAlloc(allocator: Allocator, name: [*:0]const u8) ?[]u8 {
    if (builtin.os.tag != .macos) return null;
    var len: usize = 0;
    if (macos_ffi.sysctlbyname(name, null, &len, null, 0) != 0 or len == 0) return null;
    if (len > 4096) len = 4096;
    const buf = allocator.alloc(u8, len) catch return null;
    if (macos_ffi.sysctlbyname(name, buf.ptr, &len, null, 0) != 0) {
        allocator.free(buf);
        return null;
    }
    const trimmed = std.mem.sliceTo(buf[0..len], 0);
    const clean = std.mem.trim(u8, trimmed, " \t\r\n");
    const out = allocator.dupe(u8, clean) catch {
        allocator.free(buf);
        return null;
    };
    allocator.free(buf);
    return out;
}

fn sysctlU64(name: [*:0]const u8) ?u64 {
    if (builtin.os.tag != .macos) return null;
    var val: u64 = 0;
    var len: usize = @sizeOf(u64);
    if (macos_ffi.sysctlbyname(name, &val, &len, null, 0) != 0) return null;
    if (len == 4) {
        const lo: u32 = @truncate(val);
        return lo;
    }
    return val;
}

fn sysctlU32(name: [*:0]const u8) ?u32 {
    if (builtin.os.tag != .macos) return null;
    var val: u32 = 0;
    var len: usize = @sizeOf(u32);
    if (macos_ffi.sysctlbyname(name, &val, &len, null, 0) != 0) return null;
    return val;
}

/// Applies a completed Metal probe result to `profile` (stamping `.metal` origins).
pub fn applyMetalProbe(allocator: Allocator, profile: *DeviceProfile, minfo: QdMetalInfo) !void {
    profile.source = .metal;
    defer profile.source = .host;
    try profile.setField(allocator, .unified_memory, minfo.has_unified_memory != 0, .metal);
    const metal_name = std.mem.trim(u8, std.mem.sliceTo(&minfo.name, 0), " \t\r\n");
    if (!prof.isUnsetString(metal_name)) {
        try profile.setField(allocator, .chip, metal_name, .metal);
    }
    if (minfo.max_threadgroup_memory_length >= 1024) {
        try profile.setField(allocator, .shared_mem_kb, minfo.max_threadgroup_memory_length / 1024, .metal);
    }
    if (minfo.max_threads_per_threadgroup > 0) {
        try profile.setField(allocator, .max_threads_per_group, minfo.max_threads_per_threadgroup, .metal);
    }
    if (minfo.apple_family >= 7) {
        try profile.setField(allocator, .vendor, .apple, .metal);
        const fam = try std.fmt.allocPrint(allocator, "apple{d}", .{minfo.apple_family});
        defer allocator.free(fam);
        try profile.setField(allocator, .gpu_family, fam, .metal);
    }
    if (minfo.language_version > 0) {
        const major = minfo.language_version >> 16;
        const minor = minfo.language_version & 0xffff;
        const drv = try std.fmt.allocPrint(allocator, "Metal {d}.{d}", .{ major, minor });
        defer allocator.free(drv);
        try profile.setField(allocator, .driver_version, drv, .derived);
    }
    try profile.addEndpoint(allocator, "metal");
    if (minfo.supports_metal4 != 0) {
        try profile.addEndpoint(allocator, "metal4");
        try profile.addFeature(allocator, "metal4");
    }
    if (minfo.supports_nax != 0) {
        try profile.addFeature(allocator, "nax_int8");
        try profile.addFeature(allocator, "nax_bf16");
    }
    if (minfo.supports_bfloat != 0) {
        try profile.addFeature(allocator, "bf16");
    }
    if (!profile.unified_memory and minfo.recommended_working_set_size > 0) {
        const vram = devmatch.bytesToMemoryGb(minfo.recommended_working_set_size);
        if (vram > 0) try profile.setField(allocator, .vram_gb, vram, .metal);
    }
}

fn probeMacOs(allocator: Allocator, profile: *DeviceProfile, options: ProbeOptions) !void {
    if (builtin.os.tag != .macos) return;

    if (sysctlStringAlloc(allocator, "machdep.cpu.brand_string")) |brand| {
        defer allocator.free(brand);
        if (!prof.isUnsetString(brand)) try profile.setField(allocator, .chip, brand, .host);
    }
    if (sysctlU32("hw.ncpu")) |ncpu| {
        if (ncpu > 0) try profile.setField(allocator, .cpu_cores, ncpu, .host);
    }
    if (profile.arch == .arm64) {
        if (sysctlU64("hw.memsize")) |mem_bytes| {
            const vram = devmatch.bytesToMemoryGb(mem_bytes);
            if (vram > 0) try profile.setField(allocator, .vram_gb, vram, .host);
        }
    }
    if (sysctlStringAlloc(allocator, "kern.osproductversion")) |os_ver| {
        defer allocator.free(os_ver);
        if (!prof.isUnsetString(os_ver)) try profile.setField(allocator, .os_version, os_ver, .host);
    }

    if (profile.arch == .arm64 or containsIgnoreCase(profile.chip, "Apple")) {
        try profile.setField(allocator, .vendor, .apple, .host);
        try profile.setField(allocator, .unified_memory, true, .derived);
    }

    // Optional live Metal GPU probe (skipped when `options.query_metal == false`).
    if (options.query_metal) {
        var minfo: QdMetalInfo = std.mem.zeroes(QdMetalInfo);
        if (macos_ffi.qd_metal_probe(&minfo) == 0) {
            try applyMetalProbe(allocator, profile, minfo);
        }
    }

    if (lookupCatalogByChip(profile.chip)) |entry| {
        try applyCatalogEntry(allocator, profile, entry);
    } else if (profile.vendor == .apple) {
        try profile.addEndpoint(allocator, "metal");
    }

    try profile.addEndpoint(allocator, "cpu");
    try profile.normalizeIdentity(allocator);
}

// ── Linux Pure Parsers (exported for cross-platform unit testing!) ───────────

pub const CpuInfoParsed = struct {
    cpu_cores: u32 = 0,
    model_name: []const u8 = "",
};

/// Parses `/proc/cpuinfo` text for logical CPU count and `model name` (borrowed slice into `text`).
pub fn parseProcCpuinfo(text: []const u8) CpuInfoParsed {
    var result: CpuInfoParsed = .{};
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (std.mem.startsWith(u8, trimmed, "processor")) {
            if (std.mem.indexOfScalar(u8, trimmed, ':') != null) {
                result.cpu_cores += 1;
            }
        } else if (result.model_name.len == 0 and std.mem.startsWith(u8, trimmed, "model name")) {
            if (std.mem.indexOfScalar(u8, trimmed, ':')) |cidx| {
                result.model_name = std.mem.trim(u8, trimmed[cidx + 1 ..], " \t\r");
            }
        }
    }
    return result;
}

/// Parses `MemTotal:` from `/proc/meminfo` and returns total RAM rounded to GiB.
pub fn parseProcMeminfoGb(text: []const u8) u32 {
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (std.mem.startsWith(u8, trimmed, "MemTotal:")) {
            const rest = std.mem.trim(u8, trimmed["MemTotal:".len..], " \t\r");
            var tok_it = std.mem.tokenizeAny(u8, rest, " \t");
            const num_s = tok_it.next() orelse return 0;
            const kib = std.fmt.parseInt(u64, num_s, 10) catch return 0;
            return devmatch.bytesToMemoryGb(kib *| 1024);
        }
    }
    return 0;
}

pub const KfdNodeProps = struct {
    drm_render_minor: u32 = 0,
    gfx_target_version: u32 = 0,
    simd_count: u32 = 0,
    simd_per_cu: u32 = 0,
    lds_size_in_kb: u32 = 0,
    max_waves_per_simd: u32 = 0,
    wave_front_size: u32 = 0,

    pub fn computeUnits(self: KfdNodeProps) u32 {
        if (self.simd_count == 0) return 0;
        const div: u32 = if (self.simd_per_cu > 0) self.simd_per_cu else 4;
        return self.simd_count / div;
    }
};

/// Parses `/sys/class/kfd/kfd/topology/nodes/<N>/properties` for AMD GPU ISA & CU geometry.
pub fn parseKfdProperties(text: []const u8) KfdNodeProps {
    var out: KfdNodeProps = .{};
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (trimmed.len == 0) continue;
        var toks = std.mem.tokenizeAny(u8, trimmed, " \t");
        const key = toks.next() orelse continue;
        const val_s = toks.next() orelse continue;
        const val = std.fmt.parseInt(u32, val_s, 10) catch continue;

        if (std.mem.eql(u8, key, "drm_render_minor")) {
            out.drm_render_minor = val;
        } else if (std.mem.eql(u8, key, "gfx_target_version")) {
            out.gfx_target_version = val;
        } else if (std.mem.eql(u8, key, "simd_count")) {
            out.simd_count = val;
        } else if (std.mem.eql(u8, key, "simd_per_cu")) {
            out.simd_per_cu = val;
        } else if (std.mem.eql(u8, key, "lds_size_in_kb")) {
            out.lds_size_in_kb = val;
        } else if (std.mem.eql(u8, key, "max_waves_per_simd")) {
            out.max_waves_per_simd = val;
        } else if (std.mem.eql(u8, key, "wave_front_size")) {
            out.wave_front_size = val;
        }
    }
    return out;
}

/// Converts KFD decimal `gfx_target_version` (e.g. `120001` -> `"gfx1201"`, `90402` -> `"gfx942"`).
pub fn gfxTargetVersionToFamilyAlloc(allocator: Allocator, version: u32) ![]u8 {
    const major = version / 10000;
    const minor = (version / 100) % 100;
    const step = version % 100;
    return std.fmt.allocPrint(allocator, "gfx{d}{x}{x}", .{ major, minor, step });
}

pub const KfdNodeCandidate = struct {
    node_index: u32,
    props: KfdNodeProps,
};

/// Picks the KFD GPU topology node with the lowest numeric node index. Candidate order
/// (filesystem enumeration order) never affects the result; nodes without a gfx target are
/// ignored.
pub fn pickKfdNode(candidates: []const KfdNodeCandidate) ?KfdNodeCandidate {
    var best: ?KfdNodeCandidate = null;
    var best_index: u32 = std.math.maxInt(u32);
    for (candidates) |cand| {
        if (cand.props.gfx_target_version == 0) continue;
        if (cand.node_index >= best_index) continue;
        best_index = cand.node_index;
        best = cand;
    }
    return best;
}

fn parseHexU16(raw: []const u8) ?u16 {
    var s = std.mem.trim(u8, raw, " \t\r\n");
    if (std.mem.startsWith(u8, s, "0x") or std.mem.startsWith(u8, s, "0X")) {
        s = s[2..];
    }
    return std.fmt.parseInt(u16, s, 16) catch null;
}

/// Prefer discrete vendors, then the lowest numeric DRM card index.
pub fn preferCard(vendor: u16, index: u32, current: u16, current_index: u32) bool {
    const discrete = vendor == 0x1002 or vendor == 0x10de;
    const previous = current == 0x1002 or current == 0x10de;
    return current == 0 or (if (discrete != previous) discrete else index < current_index);
}

/// Reads a Linux sysfs attribute file through `fsopen`.
/// Reads a Linux sysfs attribute file. Linux sysfs attributes report `st_size = PAGE_SIZE`
/// (4 KiB on 4K kernels, 64 KiB on 64K-page arm64 kernels), so the read cap is 64 KiB.
pub fn readSysfsAttr(allocator: Allocator, path: []const u8) ![]u8 {
    return fsopen.readAlloc(allocator, fsopen.CWD, path, .{ .source = .typed, .max_bytes = 64 * 1024 });
}

fn probeLinux(allocator: Allocator, profile: *DeviceProfile) !void {
    if (builtin.os.tag != .linux) return;

    if (fsopen.readAlloc(allocator, fsopen.CWD, "/proc/cpuinfo", .{ .source = .typed, .max_bytes = 2 * 1024 * 1024 })) |cpu_txt| {
        defer allocator.free(cpu_txt);
        const parsed = parseProcCpuinfo(cpu_txt);
        if (parsed.cpu_cores > 0) try profile.setField(allocator, .cpu_cores, parsed.cpu_cores, .host);
        if (!prof.isUnsetString(parsed.model_name)) {
            try profile.setField(allocator, .chip, parsed.model_name, .host);
        }
    } else |_| {}

    if (fsopen.readAlloc(allocator, fsopen.CWD, "/proc/sys/kernel/osrelease", .{ .source = .typed, .max_bytes = 4096 })) |osrel| {
        defer allocator.free(osrel);
        const clean = std.mem.trim(u8, osrel, " \t\r\n");
        if (!prof.isUnsetString(clean)) try profile.setField(allocator, .os_version, clean, .host);
    } else |_| {}

    var card_index: u32 = std.math.maxInt(u32);
    var pci_vendor: u16 = 0;
    var pci_device: u16 = 0;
    var drm_vram_gb: u32 = 0;

    // 1. Scan `/sys/class/drm/card*` for discrete/integrated GPUs.
    if (fsopen.openDir(allocator, fsopen.CWD, "/sys/class/drm", .{ .source = .typed, .max_bytes = 0 })) |drm_val| {
        var drm_dir = drm_val;
        defer drm_dir.close();
        if (fsopen.iterate(allocator, drm_dir.fd)) |it_val| {
            var drm_it = it_val;
            defer drm_it.deinit();
            while (drm_it.next() catch null) |ent| {
                const ename = ent.name;
                if (!std.mem.startsWith(u8, ename, "card")) continue;
                // Skip connector entries like `card0-DP-1`.
                if (std.mem.indexOfScalar(u8, ename, '-') != null) continue;

                const vpath = try std.fmt.allocPrint(allocator, "/sys/class/drm/{s}/device/vendor", .{ename});
                defer allocator.free(vpath);
                const vtxt = readSysfsAttr(allocator, vpath) catch continue;
                defer allocator.free(vtxt);
                const vid = parseHexU16(vtxt) orelse continue;

                const dpath = try std.fmt.allocPrint(allocator, "/sys/class/drm/{s}/device/device", .{ename});
                defer allocator.free(dpath);
                var did: u16 = 0;
                if (readSysfsAttr(allocator, dpath)) |dtxt| {
                    defer allocator.free(dtxt);
                    did = parseHexU16(dtxt) orelse 0;
                } else |_| {}

                // Prefer AMD (0x1002) or NVIDIA (0x10de) discrete GPUs over Intel iGPU if multiple cards exist.
                const index = std.fmt.parseInt(u32, ename[4..], 10) catch continue;
                if (vid != 0 and preferCard(vid, index, pci_vendor, card_index)) {
                    card_index = index;
                    drm_vram_gb = 0;
                    pci_vendor = vid;
                    pci_device = did;

                    const vrampath = try std.fmt.allocPrint(allocator, "/sys/class/drm/{s}/device/mem_info_vram_total", .{ename});
                    defer allocator.free(vrampath);
                    if (readSysfsAttr(allocator, vrampath)) |vrtxt| {
                        defer allocator.free(vrtxt);
                        const vr_clean = std.mem.trim(u8, vrtxt, " \t\r\n");
                        if (std.fmt.parseInt(u64, vr_clean, 10)) |vbytes| {
                            drm_vram_gb = devmatch.bytesToMemoryGb(vbytes);
                        } else |_| {}
                    } else |_| {}
                }
            }
        } else |_| {}
    } else |_| {}

    // 2. Scan AMD KFD topology (`/sys/class/kfd/kfd/topology/nodes/*/properties`) for RDNA4 / HIP GPUs.
    var kfd_candidates: std.ArrayListUnmanaged(KfdNodeCandidate) = .empty;
    defer kfd_candidates.deinit(allocator);
    if (fsopen.openDir(allocator, fsopen.CWD, "/sys/class/kfd/kfd/topology/nodes", .{ .source = .typed, .max_bytes = 0 })) |kfd_val| {
        var kfd_dir = kfd_val;
        defer kfd_dir.close();
        if (fsopen.iterate(allocator, kfd_dir.fd)) |it_val| {
            var kfd_it = it_val;
            defer kfd_it.deinit();
            while (kfd_it.next() catch null) |ent| {
                const ename = ent.name;
                const index = std.fmt.parseInt(u32, ename, 10) catch continue;
                const ppath = try std.fmt.allocPrint(allocator, "/sys/class/kfd/kfd/topology/nodes/{s}/properties", .{ename});
                defer allocator.free(ppath);
                const ptxt = readSysfsAttr(allocator, ppath) catch continue;
                defer allocator.free(ptxt);
                const kfd = parseKfdProperties(ptxt);
                if (kfd.gfx_target_version == 0) continue;
                if (pci_vendor != 0 and pci_vendor != 0x1002) continue;
                if (pci_vendor == 0x1002 and kfd.drm_render_minor != 0) {
                    const render = try std.fmt.allocPrint(allocator, "/sys/class/drm/card{d}/device/drm/renderD{d}", .{ card_index, kfd.drm_render_minor });
                    defer allocator.free(render);
                    var rdir = fsopen.openDir(allocator, fsopen.CWD, render, .{ .source = .typed, .max_bytes = 0 }) catch continue;
                    rdir.close();
                } else if (pci_vendor != 0) continue;
                try kfd_candidates.append(allocator, .{ .node_index = index, .props = kfd });
            }
        } else |_| {}
    } else |_| {}
    if (pickKfdNode(kfd_candidates.items)) |best| {
        const kfd = best.props;
        try profile.setField(allocator, .vendor, .amd, .host);
        const fam = try gfxTargetVersionToFamilyAlloc(allocator, kfd.gfx_target_version);
        defer allocator.free(fam);
        try profile.setField(allocator, .gpu_family, fam, .host);
        const cus = kfd.computeUnits();
        if (cus > 0) try profile.setField(allocator, .gpu_cores, cus, .host);
        if (kfd.lds_size_in_kb > 0) try profile.setField(allocator, .shared_mem_kb, kfd.lds_size_in_kb, .host);
        try profile.setField(allocator, .max_threads_per_group, 1024, .derived);
        if (std.mem.startsWith(u8, fam, "gfx12")) {
            try profile.addEndpoint(allocator, "rdna4");
            try profile.addFeature(allocator, "rdna4");
            try profile.addFeature(allocator, "wmma_bf16");
            try profile.addFeature(allocator, "wmma_fp8");
            try profile.addFeature(allocator, "wave32");
        }
        try profile.addEndpoint(allocator, "hip");
    }

    // 3. Apply PCI vendor / NVIDIA driver enrichment.
    if (pci_vendor == 0x1002) {
        try profile.setField(allocator, .vendor, .amd, .host);
        if (drm_vram_gb > 0) try profile.setField(allocator, .vram_gb, drm_vram_gb, .host);
        if (lookupCatalogByPci(pci_vendor, pci_device)) |entry| {
            // Replace CPU model name with GPU chip name from catalog.
            try profile.setField(allocator, .chip, entry.chip, .catalog);
            try applyCatalogEntry(allocator, profile, entry);
        } else if (lookupCatalogByGfxFamily(profile.gpu_family)) |entry| {
            try profile.setField(allocator, .chip, entry.chip, .catalog);
            try applyCatalogEntry(allocator, profile, entry);
        } else {
            try profile.addEndpoint(allocator, "hip");
        }
    } else if (pci_vendor == 0x10de) {
        try profile.setField(allocator, .vendor, .nvidia, .host);
        if (fsopen.readAlloc(allocator, fsopen.CWD, "/proc/driver/nvidia/version", .{ .source = .typed, .max_bytes = 4096 })) |nv_ver| {
            defer allocator.free(nv_ver);
            const first_line = std.mem.sliceTo(nv_ver, '\n');
            const clean = std.mem.trim(u8, first_line, " \t\r");
            if (!prof.isUnsetString(clean)) try profile.setField(allocator, .driver_version, clean, .host);
        } else |_| {}
        if (lookupCatalogByPci(pci_vendor, pci_device)) |entry| {
            try profile.setField(allocator, .chip, entry.chip, .catalog);
            try applyCatalogEntry(allocator, profile, entry);
        } else {
            try profile.addEndpoint(allocator, "cuda");
            try profile.addFeature(allocator, "bf16");
            try profile.addFeature(allocator, "fp16");
            try profile.addFeature(allocator, "int8");
        }
    } else if (pci_vendor == 0x8086) {
        try profile.setField(allocator, .vendor, .intel, .host);
    }

    try profile.addEndpoint(allocator, "cpu");
    try profile.normalizeIdentity(allocator);
}

// ── Overlay Discovery & Unified `probeHost` Entry Point ──────────────────────

fn loadOverlayWithSource(allocator: Allocator, path: []const u8, origin: prof.Origin) !?yaml.ProfileOverlay {
    const raw = (switch (origin) {
        .user => fsopen.readAlloc(allocator, fsopen.CWD, path, .{ .source = .home_config, .max_bytes = 1024 * 1024 }),
        .project => fsopen.readAlloc(allocator, fsopen.CWD, path, .{ .source = .project, .max_bytes = 1024 * 1024 }),
        else => fsopen.readAlloc(allocator, fsopen.CWD, path, .{ .source = .typed, .max_bytes = 1024 * 1024 }),
    }) catch |err| switch (err) {
        fsopen.Error.NotFound => return null,
        else => return err,
    };
    defer allocator.free(raw);
    const ov = try yaml.parseOverlayYaml(allocator, raw);
    return ov;
}

pub fn loadOverlayFileIfExists(allocator: Allocator, path: []const u8) !?yaml.ProfileOverlay {
    return loadOverlayWithSource(allocator, path, .explicit);
}

fn applyOverlayPathIfExists(allocator: Allocator, profile: *DeviceProfile, path: []const u8, source: prof.Origin) !void {
    const ov_opt = try loadOverlayWithSource(allocator, path, source);
    if (ov_opt == null and (source == .environment or source == .explicit)) return error.FileNotFound;
    if (ov_opt) |ov_val| {
        var ov = ov_val;
        defer ov.deinit(allocator);
        const merged = try yaml.mergeFrom(allocator, profile, &ov, source);
        profile.deinit(allocator);
        profile.* = merged;
    }
}

/// Probes the current machine's hardware and optionally merges declared YAML overlays:
/// 1. Live OS/CPU/GPU probe + built-in catalog enrichment
/// 2. `~/.quickdevice/device.yaml` (if present)
/// 3. `./quickdevice.yaml` (if present)
/// 4. `$QUICKDEVICE_FILE` (if set and present)
/// 5. `options.explicit_overlay_path` (if provided)
pub fn probeHost(allocator: Allocator, options: ProbeOptions) !DeviceProfile {
    var profile: DeviceProfile = .{
        .schema_version = prof.CURRENT_SCHEMA_VERSION,
        .source = .host,
    };
    errdefer profile.deinit(allocator);
    try profile.setField(allocator, .arch, Arch.fromBuiltin(), .host);
    try profile.setField(allocator, .os, Os.fromBuiltin(), .host);

    switch (builtin.os.tag) {
        .macos => try probeMacOs(allocator, &profile, options),
        .linux => try probeLinux(allocator, &profile),
        else => {
            try profile.addEndpoint(allocator, "cpu");
            try profile.normalizeIdentity(allocator);
        },
    }

    profile.source = .declared;
    try profile.checkPresence();
    if (options.load_overlays) {
        if (options.home) |home| {
            if (home.len > 0) {
                const user_path = try std.fmt.allocPrint(allocator, "{s}/.quickdevice/device.yaml", .{home});
                defer allocator.free(user_path);
                try applyOverlayPathIfExists(allocator, &profile, user_path, .user);
            }
        }
        try applyOverlayPathIfExists(allocator, &profile, "quickdevice.yaml", .project);

        if (options.overlay_path) |env_path| {
            const trimmed = std.mem.trim(u8, env_path, " \t\r\n");
            if (trimmed.len > 0) {
                try applyOverlayPathIfExists(allocator, &profile, trimmed, .environment);
            }
        }
    }

    if (options.explicit_overlay_path) |exp_path| {
        try applyOverlayPathIfExists(allocator, &profile, exp_path, .explicit);
    }

    try profile.checkPresence();
    return profile;
}

/// Probes live host hardware (without overlays) and answers one question for runtime
/// NAX export gating: did this host directly observe Apple10 + Metal 4 + NAX provenance?
/// Callers never receive the probed `DeviceProfile`, keeping observed facts out of resolution.
pub fn observeHostNax(allocator: Allocator) !bool {
    var profile = try probeHost(allocator, .{
        .query_metal = true,
        .load_overlays = false,
    });
    defer profile.deinit(allocator);
    return profile.hasObservedNaxProvenance();
}
