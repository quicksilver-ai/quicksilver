//! Zero-stub hardware capability probing, device catalog enrichment, and declared-YAML
//! overlay resolution for `quickdevice`.
//!
//! - macOS: `sysctlbyname` (`machdep.cpu.brand_string`, `hw.ncpu`, `hw.memsize`,
//!   `kern.osproductversion`) + lazy Objective-C Metal observer (`qd_observe`)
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
const qd_observe = @import("qd_observe");
const capability = @import("capability");
const prof = @import("profile.zig");
const yaml = @import("yaml.zig");
const devmatch = @import("devmatch.zig");
const backend_catalog = @import("backend_catalog");
const visible_devices = @import("visible_devices.zig");

const Allocator = std.mem.Allocator;
const DeviceProfile = prof.DeviceProfile;
const Vendor = prof.Vendor;
const Arch = prof.Arch;
const Os = prof.Os;

/// Where the caller found the user's device files. Neither field has a default, so a caller
/// cannot load `./quickdevice.yaml` and silently miss the other two files (#2319).
pub const OverlaySources = struct {
    /// Home directory (`qsenv` `.home`) for `~/.quickdevice/device.yaml`.
    home: ?[]const u8,
    /// Environment overlay path (`qsenv` `.quickdevice_file`).
    env_file: ?[]const u8,
};

pub const ProbeOptions = struct {
    /// On macOS, whether to invoke `MTLCreateSystemDefaultDevice()` via `qd_observe`.
    /// Headless unit tests set this to `false`.
    query_metal: bool = true,
    /// Applies `~/.quickdevice/device.yaml`, `./quickdevice.yaml` and `QUICKDEVICE_FILE`;
    /// `null` reads the hardware only.
    overlays: ?OverlaySources,
    /// Optional explicit declared YAML path overlaid last (highest priority).
    explicit_overlay_path: ?[]const u8 = null,
    /// Optional out-parameter recording the failing overlay origin and path on probe error.
    failed_overlay: ?*FailedOverlay = null,
    /// Vendor GPU visibility variables (`ROCR_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`,
    /// `CUDA_VISIBLE_DEVICES`, `CUDA_DEVICE_ORDER`, #2439). Default is all unset.
    visible_devices: visible_devices.VisibleDevices = .{},
    /// Optional out-parameter recording why a vendor visibility variable was refused.
    visible_diag: ?*visible_devices.VisibleDeviceDiagnostic = null,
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
    "wmma_int8",
    "fp8",
    "bf16",
    "fp16",
    "int8",
    "wave32",
    "flash_attn",
};
const FEAT_AMD_RDNA35 = [_][]const u8{
    "rdna35",
    "wmma_bf16",
    "wmma_int8",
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
const FEAT_NVIDIA_AMPERE = [_][]const u8{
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
    // AMD RDNA 3.5 (Strix Halo APU, gfx1151), RDNA 4 (GFX12) & CDNA3
    .{
        .match_substring = "8060S",
        .device_id = "amd-strix-halo-gfx1151",
        .chip = "AMD Radeon 8060S Graphics",
        .vendor = .amd,
        .gpu_family = "gfx1151",
        .pci_vendor = 0x1002,
        .pci_device = 0x1586,
        .default_gpu_cores = 40,
        .default_vram_gb = 128,
        .unified_memory = true,
        .memory_bandwidth_gbs = 256,
        .shared_mem_kb = 64,
        .max_threads_per_group = 1024,
        .endpoints = &EP_AMD_RDNA4,
        .features = &FEAT_AMD_RDNA35,
    },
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
        .pci_device = 0x7550,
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
        .match_substring = "R9700",
        .device_id = "amd-r9700-rdna4",
        .chip = "AMD Radeon AI PRO R9700",
        .vendor = .amd,
        .gpu_family = "gfx1201",
        .pci_vendor = 0x1002,
        .pci_device = 0x7551,
        .default_gpu_cores = 64,
        .default_vram_gb = 32,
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
        .match_substring = "RTX PRO 6000",
        .device_id = "nvidia-rtx-pro-6000",
        .chip = "NVIDIA RTX PRO 6000 Blackwell",
        .vendor = .nvidia,
        .gpu_family = "sm_120",
        .pci_vendor = 0x10de,
        .pci_device = 0x2bb1,
        .default_gpu_cores = 188,
        .default_vram_gb = 96,
        .unified_memory = false,
        .memory_bandwidth_gbs = 1792,
        .shared_mem_kb = 100,
        .max_threads_per_group = 1024,
        .endpoints = &EP_NVIDIA_CUDA,
        .features = &FEAT_NVIDIA_BLACKWELL,
    },
    .{
        .match_substring = "RTX 5090",
        .device_id = "nvidia-rtx-5090",
        .chip = "NVIDIA RTX 5090",
        .vendor = .nvidia,
        .gpu_family = "sm_120",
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
        .match_substring = "GB10",
        .device_id = "nvidia-gb10",
        .chip = "NVIDIA GB10",
        .vendor = .nvidia,
        .gpu_family = "sm_121",
        .pci_vendor = 0x10de,
        .pci_device = 0x2e12,
        .default_gpu_cores = 48,
        .default_vram_gb = 128,
        .unified_memory = true,
        .memory_bandwidth_gbs = 273,
        .shared_mem_kb = 100,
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
    .{
        .match_substring = "RTX 3090",
        .device_id = "nvidia-rtx-3090",
        .chip = "NVIDIA GeForce RTX 3090",
        .vendor = .nvidia,
        .gpu_family = "sm86",
        .pci_vendor = 0x10de,
        .pci_device = 0x2204,
        .default_gpu_cores = 82,
        .default_vram_gb = 24,
        .unified_memory = false,
        .memory_bandwidth_gbs = 936,
        .shared_mem_kb = 100,
        .max_threads_per_group = 1024,
        .endpoints = &EP_NVIDIA_CUDA,
        .features = &FEAT_NVIDIA_AMPERE,
    },
};

comptime {
    @setEvalBranchQuota(100_000);
    // Every feature referenced by a hardware CATALOG entry must exist in `profile.FEATURE_CATALOG`
    // so attested vs non-attested gating has a single source of truth (#826).
    for (CATALOG) |entry| {
        for (entry.features) |feat| {
            if (prof.lookupFeatureSpec(feat) == null) {
                @compileError("CATALOG feature '" ++ feat ++ "' missing from profile.FEATURE_CATALOG");
            }
        }
    }
    // `applyFamilyFacts` reads the first entry of a family for all its cards, and `matchCard` takes
    // the family of a PCI ID from any entry with that ID.
    for (CATALOG, 0..) |a, i| {
        if (a.vendor != .amd) continue;
        for (CATALOG[i + 1 ..]) |b| {
            if (b.vendor != .amd) continue;
            const same_family = std.mem.eql(u8, a.gpu_family, b.gpu_family);
            if (a.pci_device == b.pci_device and !same_family) {
                @compileError("CATALOG: '" ++ a.device_id ++ "' and '" ++ b.device_id ++ "' share a PCI ID but not the gpu_family");
            }
            if (same_family and (a.unified_memory != b.unified_memory or
                a.shared_mem_kb != b.shared_mem_kb or
                a.max_threads_per_group != b.max_threads_per_group or
                a.endpoints.ptr != b.endpoints.ptr or
                a.features.ptr != b.features.ptr))
            {
                @compileError("CATALOG: '" ++ a.device_id ++ "' and '" ++ b.device_id ++ "' disagree about their gpu_family");
            }
        }
    }
}

/// Looks up a built-in hardware catalog entry by exact `device_id` (case-insensitive, F7 #826).
pub fn findCatalogEntryById(id: []const u8) ?*const CatalogEntry {
    const trimmed = std.mem.trim(u8, id, " \t\r\n");
    if (trimmed.len == 0) return null;
    for (&CATALOG) |*entry| {
        if (std.ascii.eqlIgnoreCase(entry.device_id, trimmed)) return entry;
    }
    return null;
}

/// Formats the comma-separated list of all built-in catalog `device_id` values for F7 diagnostics.
pub fn formatCatalogIds(allocator: Allocator) Allocator.Error![]u8 {
    var buf: std.ArrayListUnmanaged(u8) = .empty;
    errdefer buf.deinit(allocator);
    for (CATALOG, 0..) |entry, i| {
        if (i > 0) try buf.appendSlice(allocator, ", ");
        try buf.appendSlice(allocator, entry.device_id);
    }
    return buf.toOwnedSlice(allocator);
}

/// Materializes a built-in `CatalogEntry` into a standalone declared `DeviceProfile` (F7, #826, #306).
/// Every field and feature carries `.declared` provenance/origin so attested features
/// (`metal4`, `nax_*`) never pretend to be live hardware observations unless the live probe
/// on matching vendor/OS also attested them.
pub fn catalogEntryToProfile(allocator: Allocator, entry: *const CatalogEntry) Allocator.Error!DeviceProfile {
    var dp: DeviceProfile = .{
        .schema_version = prof.CURRENT_SCHEMA_VERSION,
        .standalone = true,
        .source = .declared,
        .vendor = entry.vendor,
        .gpu_cores = entry.default_gpu_cores,
        .vram_gb = entry.default_vram_gb,
        .unified_memory = entry.unified_memory,
        .memory_bandwidth_gbs = entry.memory_bandwidth_gbs,
        .shared_mem_kb = entry.shared_mem_kb,
        .max_threads_per_group = entry.max_threads_per_group,
    };
    errdefer dp.deinit(allocator);

    dp.device_id = try prof.dupStr(allocator, entry.device_id);
    dp.chip = try prof.dupStr(allocator, entry.chip);
    dp.gpu_family = try prof.dupStr(allocator, entry.gpu_family);
    dp.provenance.device_id = .declared;
    dp.provenance.chip = .declared;
    dp.provenance.vendor = .declared;
    dp.provenance.gpu_family = .declared;
    if (entry.default_gpu_cores > 0) dp.provenance.gpu_cores = .declared;
    if (entry.default_vram_gb > 0) dp.provenance.vram_gb = .declared;
    dp.provenance.unified_memory = .declared;
    if (entry.memory_bandwidth_gbs > 0) dp.provenance.memory_bandwidth_gbs = .declared;
    if (entry.shared_mem_kb > 0) dp.provenance.shared_mem_kb = .declared;
    if (entry.max_threads_per_group > 0) dp.provenance.max_threads_per_group = .declared;

    if (entry.vendor == .apple) {
        dp.os = .macos;
        dp.arch = .arm64;
        dp.provenance.os = .declared;
        dp.provenance.arch = .declared;
    }

    dp.endpoints = try prof.cloneStrList(allocator, entry.endpoints);
    try dp.endpoints_origins.ensureTotalCapacity(allocator, dp.endpoints.len);
    for (0..dp.endpoints.len) |_| dp.endpoints_origins.appendAssumeCapacity(.declared);

    dp.features = try prof.cloneStrList(allocator, entry.features);
    try dp.features_origins.ensureTotalCapacity(allocator, dp.features.len);
    for (0..dp.features.len) |_| dp.features_origins.appendAssumeCapacity(.declared);

    return dp;
}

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

/// Which catalog entry a PCI card is.
pub const CardMatch = struct {
    /// The one entry that fits, or null: then the card has no model name.
    entry: ?*const CatalogEntry = null,
    /// The entries that fit. More than one means that the measured data cannot tell them apart.
    fitting_buf: [CATALOG.len]*const CatalogEntry = undefined,
    fitting_len: usize = 0,
    /// Chip family of the PCI ID, also when no single entry fits. Empty if the ID is not in the catalog.
    gpu_family: []const u8 = "",

    pub fn fitting(self: *const CardMatch) []const *const CatalogEntry {
        return self.fitting_buf[0..self.fitting_len];
    }
};

/// Matches a card by its PCI ID and, if they were measured (not 0), its compute units: several
/// models share a PCI ID. The chip family never names a card, because it does not belong to one model.
pub fn matchCard(pci_vendor: u16, pci_device: u16, compute_units: u32) CardMatch {
    var out: CardMatch = .{};
    if (pci_vendor == 0 or pci_device == 0) return out;
    for (&CATALOG) |*entry| {
        if (entry.pci_vendor != pci_vendor or entry.pci_device != pci_device) continue;
        out.gpu_family = entry.gpu_family;
        if (compute_units != 0 and entry.default_gpu_cores != compute_units) continue;
        out.fitting_buf[out.fitting_len] = entry;
        out.fitting_len += 1;
    }
    if (out.fitting_len == 1) out.entry = out.fitting_buf[0];
    return out;
}

/// Fills what the catalog knows about the chip family of `profile`, for a card without a model name.
/// Nothing here belongs to one model: no name, no bandwidth.
fn applyFamilyFacts(allocator: Allocator, profile: *DeviceProfile) !void {
    for (&CATALOG) |*entry| {
        if (entry.vendor != .amd or !std.ascii.eqlIgnoreCase(entry.gpu_family, profile.gpu_family)) continue;
        return applyChipFacts(allocator, profile, entry);
    }
}

/// Gives a card that no single catalog entry fits a neutral name, and returns the note that says why.
fn nameUnlistedCard(allocator: Allocator, profile: *DeviceProfile, card: LinuxDrmCard, match: *const CardMatch) ![]u8 {
    const chip = if (prof.isUnsetString(profile.gpu_family))
        try std.fmt.allocPrint(allocator, "{s} GPU", .{if (card.pci_vendor == 0x1002) "AMD" else "NVIDIA"})
    else
        try std.fmt.allocPrint(allocator, "AMD {s} GPU", .{profile.gpu_family});
    defer allocator.free(chip);
    // The profile starts as a copy of the host profile, so `chip` holds the name of the CPU.
    try profile.setField(allocator, .chip, chip, .derived);

    var note: std.ArrayListUnmanaged(u8) = .empty;
    errdefer note.deinit(allocator);
    try note.print(allocator, "the card {x:0>4}:{x:0>4}", .{ card.pci_vendor, card.pci_device });
    if (profile.gpu_cores > 0) try note.print(allocator, " with {d} compute units", .{profile.gpu_cores});
    if (match.fitting_len == 0) {
        try note.print(allocator, " is not in the device catalog; it is used as '{s}'", .{chip});
    } else {
        try note.appendSlice(allocator, " can be one of these: ");
        for (match.fitting(), 0..) |entry, i| {
            if (i > 0) try note.appendSlice(allocator, ", ");
            try note.appendSlice(allocator, entry.device_id);
        }
        try note.print(allocator, "; it is used as '{s}'. To name it, set device_id in ~/.quickdevice/device.yaml", .{chip});
    }
    return note.toOwnedSlice(allocator);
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
    if (!profile.present(.memory_bandwidth_gbs)) try profile.setField(allocator, .memory_bandwidth_gbs, entry.memory_bandwidth_gbs, .catalog);
    try applyChipFacts(allocator, profile, entry);
}

/// The part of `applyCatalogEntry` that is the same for every card with this chip.
fn applyChipFacts(allocator: Allocator, profile: *DeviceProfile, entry: *const CatalogEntry) !void {
    const prior = profile.source;
    profile.source = .catalog;
    defer profile.source = prior;
    inline for (.{ prof.ScalarField.unified_memory, prof.ScalarField.shared_mem_kb, prof.ScalarField.max_threads_per_group }) |f| {
        if (!profile.present(f)) {
            try profile.setField(allocator, f, @field(entry, @tagName(f)), .catalog);
        }
    }
    const wave_known = profile.hasFeature("wave32") or profile.hasFeature("wave64");
    // Configurable capacities and attested hardware features require live probe observations (#826).
    for (entry.endpoints) |ep| {
        if (!prof.isAttestedFeature(ep)) try profile.addEndpoint(allocator, ep);
    }
    for (entry.features) |feat| {
        if (prof.isAttestedFeature(feat)) continue;
        if (wave_known and std.mem.startsWith(u8, feat, "wave")) continue;
        try profile.addFeature(allocator, feat);
    }
}

// ── Host Page Size (single owner in quickdevice, #306) ──────────────────────

/// Single owner of the runtime host OS page size (#306).
/// Returns `0` (unknown) if the OS reports a non-power-of-two or out-of-range page size
/// outside `[4096, 65536]` so callers fail closed.
pub fn hostPageSize() u64 {
    const ps: u64 = @intCast(std.heap.pageSize());
    return if (prof.isValidPageSize(ps)) ps else 0;
}

// ── macOS Probing (`sysctlbyname` + lazy `qd_observe`) ───────────────────────

pub const QdObservation = qd_observe.QdObservation;

const macos_ffi = if (builtin.os.tag == .macos) struct {
    extern "c" fn sysctlbyname(
        name: [*:0]const u8,
        oldp: ?*anyopaque,
        oldlenp: *usize,
        newp: ?*const anyopaque,
        newlen: usize,
    ) c_int;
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

/// Applies a completed hardware observation from `qd_observe` to `profile`.
/// Raw hardware facts receive `.metal` provenance; capabilities derived through
/// `capability.zig` (`driver_version`, `metal4`, `nax_int8`, `nax_bf16`, `bf16`)
/// receive `.derived` provenance.
pub fn applyMetalProbe(allocator: Allocator, profile: *DeviceProfile, obs: QdObservation) !void {
    profile.source = .metal;
    defer profile.source = .host;
    try profile.setField(allocator, .unified_memory, obs.has_unified_memory != 0, .metal);
    const metal_name = std.mem.trim(u8, obs.nameSlice(), " \t\r\n");
    if (!prof.isUnsetString(metal_name)) {
        try profile.setField(allocator, .chip, metal_name, .metal);
    }
    if (obs.max_threadgroup_memory_length >= 1024) {
        try profile.setField(allocator, .shared_mem_kb, obs.max_threadgroup_memory_length / 1024, .metal);
    }
    if (obs.max_threads_per_threadgroup > 0) {
        try profile.setField(allocator, .max_threads_per_group, obs.max_threads_per_threadgroup, .metal);
    }
    if (obs.gpu_cores > 0) {
        try profile.setField(allocator, .gpu_cores, obs.gpu_cores, .host);
    }
    const family = capability.appleFamily(obs);
    if (family >= 7) {
        try profile.setField(allocator, .vendor, .apple, .metal);
        const fam = try std.fmt.allocPrint(allocator, "apple{d}", .{family});
        defer allocator.free(fam);
        try profile.setField(allocator, .gpu_family, fam, .metal);
    }
    const lang_ver = capability.metalLanguageVersion(obs);
    if (lang_ver > 0) {
        const major = lang_ver >> 16;
        const minor = lang_ver & 0xffff;
        const drv = try std.fmt.allocPrint(allocator, "Metal {d}.{d}", .{ major, minor });
        defer allocator.free(drv);
        try profile.setField(allocator, .driver_version, drv, .derived);
    }
    try profile.addEndpointWithOrigin(allocator, "metal", .metal);
    if (capability.metal4(obs)) {
        try profile.addEndpointWithOrigin(allocator, "metal4", .derived);
        try profile.addFeatureWithOrigin(allocator, "metal4", .derived);
    }
    if (capability.naxEligible(obs)) {
        try profile.addFeatureWithOrigin(allocator, "nax_int8", .derived);
        try profile.addFeatureWithOrigin(allocator, "nax_bf16", .derived);
    }
    if (capability.bf16(obs)) {
        try profile.addFeatureWithOrigin(allocator, "bf16", .derived);
    }
    if (capability.simdgroupMatrix(obs)) {
        try profile.addFeatureWithOrigin(allocator, "simdgroup_matrix", .derived);
    }
    if (obs.max_buffer_length > 0) {
        try profile.setField(allocator, .max_buffer_bytes, obs.max_buffer_length, .metal);
    }
    if (obs.recommended_working_set_size > 0) {
        try profile.setField(allocator, .recommended_working_set_bytes, obs.recommended_working_set_size, .metal);
    }
    if (obs.memory_size_bytes > 0 and !profile.present(.total_memory_bytes)) {
        try profile.setField(allocator, .total_memory_bytes, obs.memory_size_bytes, .host);
        const vram = devmatch.bytesToMemoryGb(obs.memory_size_bytes);
        if (vram > 0) try profile.setField(allocator, .vram_gb, vram, .derived);
    }
}

fn probeMacOs(allocator: Allocator, profile: *DeviceProfile, options: ProbeOptions) !void {
    if (builtin.os.tag != .macos) return;

    const ps = hostPageSize();
    if (ps > 0) try profile.setField(allocator, .page_size, ps, .host);

    if (sysctlStringAlloc(allocator, "machdep.cpu.brand_string")) |brand| {
        defer allocator.free(brand);
        if (!prof.isUnsetString(brand)) try profile.setField(allocator, .chip, brand, .host);
    }
    if (sysctlU32("hw.ncpu")) |ncpu| {
        if (ncpu > 0) try profile.setField(allocator, .cpu_cores, ncpu, .host);
    }
    if (sysctlU64("hw.memsize")) |mem_bytes| {
        if (mem_bytes > 0) {
            try profile.setField(allocator, .total_memory_bytes, mem_bytes, .host);
            const vram = devmatch.bytesToMemoryGb(mem_bytes);
            if (vram > 0) try profile.setField(allocator, .vram_gb, vram, .derived);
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
        if (qd_observe.observeDefault()) |obs| {
            try applyMetalProbe(allocator, profile, obs);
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

/// Parses `MemTotal:` from `/proc/meminfo` and returns total RAM in bytes (0 if absent/invalid).
pub fn parseProcMeminfoBytes(text: []const u8) u64 {
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (std.mem.startsWith(u8, trimmed, "MemTotal:")) {
            const rest = std.mem.trim(u8, trimmed["MemTotal:".len..], " \t\r");
            var tok_it = std.mem.tokenizeAny(u8, rest, " \t");
            const num_s = tok_it.next() orelse return 0;
            const kib = std.fmt.parseInt(u64, num_s, 10) catch return 0;
            return kib *| 1024;
        }
    }
    return 0;
}

/// Parses `MemTotal:` from `/proc/meminfo` and returns total RAM rounded to GiB.
pub fn parseProcMeminfoGb(text: []const u8) u32 {
    return devmatch.bytesToMemoryGb(parseProcMeminfoBytes(text));
}

pub const KfdNodeProps = struct {
    drm_render_minor: u32 = 0,
    gfx_target_version: u32 = 0,
    cpu_cores_count: u32 = 0,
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

    /// The profile feature for the measured wave size, or null if the driver reports none.
    pub fn waveFeature(self: KfdNodeProps) ?[]const u8 {
        return switch (self.wave_front_size) {
            32 => "wave32",
            64 => "wave64",
            else => null,
        };
    }

    /// True when the KFD topology node also exposes host CPU cores (unified-memory APU).
    pub fn isApu(self: KfdNodeProps) bool {
        return self.cpu_cores_count > 0;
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
        } else if (std.mem.eql(u8, key, "cpu_cores_count")) {
            out.cpu_cores_count = val;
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

pub const LinuxProbeRoots = struct {
    proc_root: []const u8 = "/proc",
    sys_root: []const u8 = "/sys",
    allow_non_linux_for_test: bool = false,
};

pub fn probeLinux(allocator: Allocator, roots: LinuxProbeRoots) !HostProbe {
    if (builtin.os.tag != .linux and !roots.allow_non_linux_for_test) return .{};

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cpuinfo_path = std.fmt.bufPrint(&path_buf, "{s}/cpuinfo", .{roots.proc_root}) catch "";
    const cpu_txt = if (cpuinfo_path.len > 0)
        fsopen.readAlloc(allocator, fsopen.CWD, cpuinfo_path, .{ .source = .typed, .max_bytes = 2 * 1024 * 1024 }) catch null
    else
        null;
    defer if (cpu_txt) |t| allocator.free(t);
    const cpu_info = if (cpu_txt) |t| parseProcCpuinfo(t) else CpuInfoParsed{};

    const meminfo_path = std.fmt.bufPrint(&path_buf, "{s}/meminfo", .{roots.proc_root}) catch "";
    const mem_txt = if (meminfo_path.len > 0)
        fsopen.readAlloc(allocator, fsopen.CWD, meminfo_path, .{ .source = .typed, .max_bytes = 256 * 1024 }) catch null
    else
        null;
    defer if (mem_txt) |t| allocator.free(t);
    const host_mem_bytes = if (mem_txt) |t| parseProcMeminfoBytes(t) else 0;

    const osrel_path = std.fmt.bufPrint(&path_buf, "{s}/sys/kernel/osrelease", .{roots.proc_root}) catch "";
    const osrel = if (osrel_path.len > 0)
        fsopen.readAlloc(allocator, fsopen.CWD, osrel_path, .{ .source = .typed, .max_bytes = 4096 }) catch null
    else
        null;
    defer if (osrel) |t| allocator.free(t);
    const os_ver = if (osrel) |t| std.mem.trim(u8, t, " \t\r\n") else "";

    const nv_path = std.fmt.bufPrint(&path_buf, "{s}/driver/nvidia/version", .{roots.proc_root}) catch "";
    const nv_ver = if (nv_path.len > 0)
        fsopen.readAlloc(allocator, fsopen.CWD, nv_path, .{ .source = .typed, .max_bytes = 4096 }) catch null
    else
        null;
    defer if (nv_ver) |t| allocator.free(t);
    const nv_drv = if (nv_ver) |t| std.mem.trim(u8, std.mem.sliceTo(t, '\n'), " \t\r") else "";

    // Collect all KFD nodes once so every AMD DRM card can match by `drm_render_minor`.
    var kfd_nodes: std.ArrayListUnmanaged(KfdNodeCandidate) = .empty;
    defer kfd_nodes.deinit(allocator);
    const kfd_root_path = std.fmt.bufPrint(&path_buf, "{s}/class/kfd/kfd/topology/nodes", .{roots.sys_root}) catch "";
    if (if (kfd_root_path.len > 0) fsopen.openDir(allocator, fsopen.CWD, kfd_root_path, .{ .source = .typed, .max_bytes = 0 }) else error.PathTooLong) |kfd_val| {
        var kfd_dir = kfd_val;
        defer kfd_dir.close();
        if (fsopen.iterate(allocator, kfd_dir.fd)) |it_val| {
            var kfd_it = it_val;
            defer kfd_it.deinit();
            while (kfd_it.next() catch null) |ent| {
                const index = std.fmt.parseInt(u32, ent.name, 10) catch continue;
                const ppath = try std.fmt.allocPrint(allocator, "{s}/class/kfd/kfd/topology/nodes/{s}/properties", .{ roots.sys_root, ent.name });
                defer allocator.free(ppath);
                const ptxt = readSysfsAttr(allocator, ppath) catch continue;
                defer allocator.free(ptxt);
                const kfd = parseKfdProperties(ptxt);
                if (kfd.gfx_target_version == 0) continue;
                try kfd_nodes.append(allocator, .{ .node_index = index, .props = kfd });
            }
        } else |_| {}
    } else |_| {}

    // Enumerate all `{sys_root}/class/drm/card[0-9]+` GPUs.
    var cards: std.ArrayListUnmanaged(LinuxDrmCard) = .empty;
    var slot_allocs: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (slot_allocs.items) |s| allocator.free(s);
        slot_allocs.deinit(allocator);
        cards.deinit(allocator);
    }
    const drm_root_path = std.fmt.bufPrint(&path_buf, "{s}/class/drm", .{roots.sys_root}) catch "";
    if (if (drm_root_path.len > 0) fsopen.openDir(allocator, fsopen.CWD, drm_root_path, .{ .source = .typed, .max_bytes = 0 }) else error.PathTooLong) |drm_val| {
        var drm_dir = drm_val;
        defer drm_dir.close();
        if (fsopen.iterate(allocator, drm_dir.fd)) |it_val| {
            var drm_it = it_val;
            defer drm_it.deinit();
            while (drm_it.next() catch null) |ent| {
                const ename = ent.name;
                const index = parseDrmCardIndex(ename) orelse continue;

                const vpath = try std.fmt.allocPrint(allocator, "{s}/class/drm/{s}/device/vendor", .{ roots.sys_root, ename });
                defer allocator.free(vpath);
                const vtxt = readSysfsAttr(allocator, vpath) catch continue;
                defer allocator.free(vtxt);
                const vid = parseHexU16(vtxt) orelse continue;
                if (vid == 0) continue;

                const dpath = try std.fmt.allocPrint(allocator, "{s}/class/drm/{s}/device/device", .{ roots.sys_root, ename });
                defer allocator.free(dpath);
                var did: u16 = 0;
                if (readSysfsAttr(allocator, dpath)) |dtxt| {
                    defer allocator.free(dtxt);
                    did = parseHexU16(dtxt) orelse 0;
                } else |_| {}

                var vram_bytes: u64 = 0;
                const vrampath = try std.fmt.allocPrint(allocator, "{s}/class/drm/{s}/device/mem_info_vram_total", .{ roots.sys_root, ename });
                defer allocator.free(vrampath);
                if (readSysfsAttr(allocator, vrampath)) |vrtxt| {
                    defer allocator.free(vrtxt);
                    const vr_clean = std.mem.trim(u8, vrtxt, " \t\r\n");
                    if (std.fmt.parseInt(u64, vr_clean, 10)) |vbytes| {
                        vram_bytes = vbytes;
                    } else |_| {}
                } else |_| {}

                var pci_slot: []const u8 = "";
                const upath = try std.fmt.allocPrint(allocator, "{s}/class/drm/{s}/device/uevent", .{ roots.sys_root, ename });
                defer allocator.free(upath);
                if (readSysfsAttr(allocator, upath)) |utxt| {
                    defer allocator.free(utxt);
                    if (parsePciSlotFromUevent(utxt)) |slot| {
                        try slot_allocs.ensureUnusedCapacity(allocator, 1);
                        const dup = try allocator.dupe(u8, slot);
                        slot_allocs.appendAssumeCapacity(dup);
                        pci_slot = dup;
                    }
                } else |_| {}

                var matched_kfd: ?KfdNodeProps = null;
                var matched_kfd_node: ?u32 = null;
                if (vid == 0x1002) {
                    var matched: std.ArrayListUnmanaged(KfdNodeCandidate) = .empty;
                    defer matched.deinit(allocator);
                    for (kfd_nodes.items) |cand| {
                        if (cand.props.drm_render_minor == 0) continue;
                        const render = try std.fmt.allocPrint(allocator, "{s}/class/drm/{s}/device/drm/renderD{d}", .{ roots.sys_root, ename, cand.props.drm_render_minor });
                        defer allocator.free(render);
                        var rdir = fsopen.openDir(allocator, fsopen.CWD, render, .{ .source = .typed, .max_bytes = 0 }) catch continue;
                        rdir.close();
                        try matched.append(allocator, cand);
                    }
                    if (pickKfdNode(matched.items)) |best| {
                        matched_kfd = best.props;
                        matched_kfd_node = best.node_index;
                    }
                }

                try cards.append(allocator, .{
                    .card_index = index,
                    .pci_slot = pci_slot,
                    .pci_vendor = vid,
                    .pci_device = did,
                    .vram_bytes = vram_bytes,
                    .kfd = matched_kfd,
                    .kfd_node_index = matched_kfd_node,
                });
            }
        } else |_| {}
    } else |_| {}

    var hp = try buildLinuxHostProbeWithMem(allocator, cpu_info, os_ver, nv_drv, Arch.fromBuiltin(), host_mem_bytes, cards.items);
    const kfd_count: u32 = @intCast(@min(kfd_nodes.items.len, std.math.maxInt(u32)));
    if (kfd_count > hp.vendor_gpu_counts.amd) hp.vendor_gpu_counts.amd = kfd_count;
    return hp;
}

// ── Overlay Slot Naming, Classification & Complete-Profile Reader (#366/#687) ─

/// Single source of truth for the narrowing project overlay filename.
pub const project_overlay_name = "quickdevice.yaml";

pub const WriteTargetKind = enum {
    project_overlay,
    profile,
};

pub const CompleteProfileError = error{
    ProjectOverlayNotCompleteProfile,
} || fsopen.Error || yaml.OverlayError || Allocator.Error;

/// Returns true iff `path`'s leaf name equals `project_overlay_name` ignoring ASCII case.
pub fn isProjectOverlayName(path: []const u8) bool {
    const trimmed = std.mem.trimEnd(u8, path, "/");
    if (trimmed.len == 0) return false;
    const base = std.fs.path.basename(trimmed);
    return std.ascii.eqlIgnoreCase(base, project_overlay_name);
}

/// Classifies an output path by leaf name alone: `project_overlay` iff `isProjectOverlayName`.
pub fn writeTarget(path: []const u8) WriteTargetKind {
    return if (isProjectOverlayName(path)) .project_overlay else .profile;
}

/// Returns `$HOME/.quickdevice/device.yaml` iff `home` is an absolute path (`home[0] == '/'`),
/// else `null` (relative or empty `HOME` has no user overlay slot, #366/#687 Invariant 4).
pub fn userOverlayPath(allocator: Allocator, home: ?[]const u8) Allocator.Error!?[]u8 {
    const h = home orelse return null;
    if (h.len == 0 or h[0] != '/') return null;
    const trimmed = std.mem.trimEnd(u8, h, "/");
    const prefix = if (trimmed.len == 0) "" else trimmed;
    return try std.fmt.allocPrint(allocator, "{s}/.quickdevice/device.yaml", .{prefix});
}

/// Single-owner reader for complete device profile files (`show --file`, `check --file`,
/// `qs_device_load_file`, `qpk --device`, path-form `QPK_DEVICE`, #366/#687).
/// Refuses any path whose leaf name is the narrowing project overlay (`project_overlay_name`).
pub fn readCompleteProfileFile(
    allocator: Allocator,
    path: []const u8,
    diag: ?*yaml.ProfileDiagnostic,
) CompleteProfileError!DeviceProfile {
    if (isProjectOverlayName(path)) return error.ProjectOverlayNotCompleteProfile;
    const raw = try fsopen.readAlloc(allocator, fsopen.CWD, path, .{
        .source = .typed,
        .max_bytes = yaml.COMPLETE_PROFILE_MAX_BYTES,
    });
    defer allocator.free(raw);
    return yaml.parseCompleteProfile(allocator, raw, diag);
}

pub const project_overlay_not_complete_profile_msg: []const u8 =
    project_overlay_name ++
    " is a narrowing project overlay, not a complete device profile; pass a profile under another name (for example device.yaml)";

pub fn projectOverlayRepairHint(allocator: Allocator) Allocator.Error![]u8 {
    return std.fmt.allocPrint(
        allocator,
        "./{s} holds a full profile; move it to ~/.quickdevice/device.yaml, or pass it with --file under another name",
        .{project_overlay_name},
    );
}

pub fn declareProjectOverlayRefusalMsg(allocator: Allocator) Allocator.Error![]u8 {
    return std.fmt.allocPrint(
        allocator,
        "{s} is the project overlay, which may only narrow the probe; declare writes a full profile",
        .{project_overlay_name},
    );
}

// ── Overlay Discovery & Unified `probeHost` Entry Point ──────────────────────

pub fn loadOverlayWithSource(allocator: Allocator, path: []const u8, origin: prof.Origin, diag: ?*yaml.ProfileDiagnostic) !?yaml.ProfileOverlay {
    const raw = (switch (origin) {
        .user => fsopen.readAlloc(allocator, fsopen.CWD, path, .{ .source = .home_config, .max_bytes = yaml.OVERLAY_MAX_BYTES }),
        .project => fsopen.readAlloc(allocator, fsopen.CWD, path, .{ .source = .project, .max_bytes = yaml.OVERLAY_MAX_BYTES }),
        else => fsopen.readAlloc(allocator, fsopen.CWD, path, .{ .source = .typed, .max_bytes = yaml.OVERLAY_MAX_BYTES }),
    }) catch |err| switch (err) {
        fsopen.Error.NotFound => return null,
        else => return err,
    };
    defer allocator.free(raw);
    const ov = try yaml.parseOverlayYamlWithMode(allocator, raw, .overlay, diag);
    return ov;
}

pub fn loadOverlayFileIfExists(allocator: Allocator, path: []const u8) !?yaml.ProfileOverlay {
    return loadOverlayWithSource(allocator, path, .explicit, null);
}

fn summarizeOverlayDelta(
    allocator: Allocator,
    before: *const DeviceProfile,
    after: *const DeviceProfile,
    path: []const u8,
    source: prof.Origin,
) Allocator.Error!?[]u8 {
    var parts: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (parts.items) |s| allocator.free(s);
        parts.deinit(allocator);
    }

    // Features removed or added.
    var removed_feats: std.ArrayListUnmanaged([]const u8) = .empty;
    defer removed_feats.deinit(allocator);
    for (before.features) |f| {
        if (!after.hasFeature(f)) try removed_feats.append(allocator, f);
    }
    if (removed_feats.items.len > 0) {
        var buf: std.ArrayListUnmanaged(u8) = .empty;
        errdefer buf.deinit(allocator);
        try buf.appendSlice(allocator, "removed ");
        for (removed_feats.items, 0..) |f, i| {
            if (i > 0) try buf.appendSlice(allocator, ", ");
            try buf.appendSlice(allocator, f);
        }
        try parts.append(allocator, try buf.toOwnedSlice(allocator));
    }

    var removed_eps: std.ArrayListUnmanaged([]const u8) = .empty;
    defer removed_eps.deinit(allocator);
    for (before.endpoints) |ep| {
        if (!after.hasEndpoint(ep)) try removed_eps.append(allocator, ep);
    }
    if (removed_eps.items.len > 0) {
        var buf: std.ArrayListUnmanaged(u8) = .empty;
        errdefer buf.deinit(allocator);
        try buf.appendSlice(allocator, "removed endpoint ");
        for (removed_eps.items, 0..) |ep, i| {
            if (i > 0) try buf.appendSlice(allocator, ", ");
            try buf.appendSlice(allocator, ep);
        }
        try parts.append(allocator, try buf.toOwnedSlice(allocator));
    }

    // Overrides or scalar changes (only when value actually differs).
    var changed_other = false;
    inline for (std.enums.values(prof.ScalarField)) |f| {
        const bval = before.getField(f);
        const aval = after.getField(f);
        const T = prof.ScalarFieldType(f);
        const differs = switch (T) {
            []const u8 => !std.mem.eql(u8, bval, aval),
            else => bval != aval,
        };
        if (differs) changed_other = true;
    }
    if (before.overrides.len != after.overrides.len or before.tags.len != after.tags.len) {
        changed_other = true;
    } else {
        for (after.overrides) |kv| {
            const prev = before.getOverride(kv.key);
            if (prev == null or !std.mem.eql(u8, prev.?, kv.value)) {
                changed_other = true;
                break;
            }
        }
    }
    if (parts.items.len == 0 and !changed_other) return null;
    if (parts.items.len == 0 and changed_other) {
        try parts.append(allocator, try allocator.dupe(u8, "updated device fields"));
    }

    const slot_label = switch (source) {
        .project => "project overlay",
        .user => "user overlay",
        .environment => "env overlay",
        .explicit => "overlay",
        else => "overlay",
    };
    const display_path = if (source == .project and std.mem.eql(u8, path, project_overlay_name))
        "./" ++ project_overlay_name
    else
        path;

    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.print(allocator, "{s} {s} ", .{ slot_label, display_path });
    for (parts.items, 0..) |p, i| {
        if (i > 0) try out.appendSlice(allocator, "; ");
        try out.appendSlice(allocator, p);
    }
    return try out.toOwnedSlice(allocator);
}

fn applyOverlayPathIfExists(
    allocator: Allocator,
    profile: *DeviceProfile,
    path: []const u8,
    source: prof.Origin,
    note_out: ?*std.ArrayListUnmanaged(u8),
    diag: ?*yaml.ProfileDiagnostic,
) !void {
    const ov_opt = try loadOverlayWithSource(allocator, path, source, diag);
    if (ov_opt == null and (source == .environment or source == .explicit)) return error.FileNotFound;
    if (ov_opt) |ov_val| {
        var ov = ov_val;
        defer ov.deinit(allocator);
        const merged = try yaml.mergeFrom(allocator, profile, &ov, source);
        if (note_out) |notes| {
            if (try summarizeOverlayDelta(allocator, profile, &merged, path, source)) |delta| {
                defer allocator.free(delta);
                if (notes.items.len > 0) try notes.appendSlice(allocator, "; ");
                try notes.appendSlice(allocator, delta);
            }
        }
        profile.deinit(allocator);
        profile.* = merged;
    }
}

/// Gives a card that the probe could not name the name, the chip and the bandwidth of the catalog entry
/// that a device file names in `device_id`, if it is for the same chip family. Everything else, such as
/// the memory size, stays as it was detected. `unnamed` is `isUnnamedCard` before the device files.
fn nameCardFromCatalog(allocator: Allocator, unnamed: bool, profile: *DeviceProfile) !void {
    if (!unnamed or profile.getOrigin(.device_id) == .derived) return;
    const entry = findCatalogEntryById(profile.device_id) orelse return;
    if (entry.vendor != profile.vendor) return;
    if (profile.present(.gpu_family) and !std.ascii.eqlIgnoreCase(entry.gpu_family, profile.gpu_family)) return;
    if (profile.getOrigin(.chip) == .derived) try profile.setField(allocator, .chip, entry.chip, .catalog);
    if (profile.getOrigin(.name) == .derived) try profile.setField(allocator, .name, entry.device_id, .catalog);
    if (!profile.present(.memory_bandwidth_gbs)) {
        try profile.setField(allocator, .memory_bandwidth_gbs, entry.memory_bandwidth_gbs, .catalog);
    }
}

/// Only `nameUnlistedCard` derives a chip name. Every other chip name is measured or from the catalog.
fn isUnnamedCard(profile: *const DeviceProfile) bool {
    return profile.getOrigin(.chip) == .derived;
}

/// `probed` as a probe returns it when `ov` is the only device file.
pub fn withDeviceFile(
    allocator: Allocator,
    probed: *const DeviceProfile,
    ov: *const yaml.ProfileOverlay,
    source: prof.Origin,
) !DeviceProfile {
    var out = try yaml.mergeFrom(allocator, probed, ov, source);
    errdefer out.deinit(allocator);
    try nameCardFromCatalog(allocator, isUnnamedCard(probed), &out);
    return out;
}

/// Probes the current machine's hardware and optionally merges declared YAML overlays:
/// 1. Live OS/CPU/GPU probe + built-in catalog enrichment
/// 2. `~/.quickdevice/device.yaml` (if HOME is absolute and file present)
/// 3. `./quickdevice.yaml` (if present)
/// 4. `$QUICKDEVICE_FILE` (if set and present; refused if leaf name is `quickdevice.yaml`)
/// 5. `options.explicit_overlay_path` (if provided)
pub fn probeHost(allocator: Allocator, options: ProbeOptions) !DeviceProfile {
    const hp = try probeHostDevices(allocator, options);
    defer {
        for (hp.gpus) |*g| g.deinit(allocator);
        if (hp.gpus.len > 0) allocator.free(hp.gpus);
        prof.freeStr(allocator, hp.overlay_note);
    }
    return hp.host_profile;
}

/// Evaluates live NAX eligibility from one `QdObservation` via the single `capability` rule.
pub fn observeNaxFromObservation(obs: QdObservation) bool {
    return capability.naxEligible(obs);
}

/// Probes live host hardware directly via `qd_observe` (zero overlays, zero declared YAML)
/// and applies `capability.naxEligible`, guaranteeing the exact same answer as the runtime.
pub fn observeHostNax(_: Allocator) !bool {
    const obs = qd_observe.observeDefault() orelse return false;
    return observeNaxFromObservation(obs);
}

// ── Multi-Device GPU Probing (#826 S1) ───────────────────────────────────────

pub const MAX_PROBED_GPUS: usize = 32;

/// One probed physical GPU with its stable hardware id, full per-GPU `DeviceProfile`,
/// and ordered GPU backend endpoints (preference order, e.g. `["rdna4", "hip"]`).
pub const ProbedGpu = struct {
    /// Stable hardware identifier: PCI slot address on Linux (e.g. `"0000:01:00.0"`),
    /// Metal registry id on macOS (e.g. `"metal:0x1000004a2"`).
    id: []const u8 = "",
    profile: DeviceProfile = .{},
    /// Ordered GPU backend endpoints (filtered through `backend_catalog`, excluding `"cpu"`).
    endpoints: []const []const u8 = &.{},
    /// Why the card has no model name (`matchCard`), and which entries it can be. Empty if it has one.
    catalog_note: []const u8 = "",
    /// Linux KFD topology node index (`/sys/class/kfd/kfd/topology/nodes/<N>`) for AMD GPUs,
    /// used to match ROCr HSA / direct PM4 `ROCR_VISIBLE_DEVICES` ordinal ordering (#2439).
    kfd_node_index: ?u32 = null,

    pub fn deinit(self: *ProbedGpu, allocator: Allocator) void {
        prof.freeStr(allocator, self.id);
        prof.freeStr(allocator, self.catalog_note);
        self.profile.deinit(allocator);
        prof.freeStrList(allocator, self.endpoints);
        self.* = .{};
    }

    pub fn clone(self: *const ProbedGpu, allocator: Allocator) !ProbedGpu {
        var out: ProbedGpu = .{};
        errdefer out.deinit(allocator);
        out.id = try prof.dupStr(allocator, self.id);
        out.catalog_note = try prof.dupStr(allocator, self.catalog_note);
        out.profile = try self.profile.clone(allocator);
        out.endpoints = try prof.cloneStrList(allocator, self.endpoints);
        out.kfd_node_index = self.kfd_node_index;
        return out;
    }

    pub fn supportsBackend(self: *const ProbedGpu, backend: []const u8) bool {
        for (self.endpoints) |ep| {
            if (std.ascii.eqlIgnoreCase(ep, backend)) return true;
        }
        return false;
    }
};

/// Canonical parsed PCI bus address (`dddd:bb:dd.f`, lowercase hex, #306 P1-3).
pub const PciBusId = struct {
    domain: u16,
    bus: u8,
    device: u8,
    function: u8,

    pub fn eql(self: PciBusId, other: PciBusId) bool {
        return self.domain == other.domain and
            self.bus == other.bus and
            self.device == other.device and
            self.function == other.function;
    }
};

/// Single-owner device join key connecting a runtime backend handle to its probed
/// `quickdevice` GPU record (#306 Slice B, P1-3).
pub const JoinKey = union(enum) {
    metal_registry: u64,
    pci_bus_id: PciBusId,
    drm_card: u32,

    pub fn eql(self: JoinKey, other: JoinKey) bool {
        return switch (self) {
            .metal_registry => |a| switch (other) {
                .metal_registry => |b| a == b,
                else => false,
            },
            .pci_bus_id => |a| switch (other) {
                .pci_bus_id => |b| a.eql(b),
                else => false,
            },
            .drm_card => |a| switch (other) {
                .drm_card => |b| a == b,
                else => false,
            },
        };
    }

    pub fn formatBuf(self: JoinKey, buf: []u8) error{NoSpaceLeft}![]const u8 {
        return switch (self) {
            .metal_registry => |reg| std.fmt.bufPrint(buf, "metal:0x{x}", .{reg}),
            .pci_bus_id => |p| std.fmt.bufPrint(buf, "{x:0>4}:{x:0>2}:{x:0>2}.{x:0>1}", .{ p.domain, p.bus, p.device, p.function }),
            .drm_card => |idx| std.fmt.bufPrint(buf, "drm:card{d}", .{idx}),
        };
    }
};

/// Formats a Metal `registryID` as the canonical join key `"metal:0x<hex>"`.
/// Returns `error.InvalidJoinKey` when `registry_id == 0`.
pub fn formatMetalJoinKey(buf: []u8, registry_id: u64) error{ InvalidJoinKey, NoSpaceLeft }![]const u8 {
    if (registry_id == 0) return error.InvalidJoinKey;
    return (JoinKey{ .metal_registry = registry_id }).formatBuf(buf);
}

/// Parses and canonicalizes a PCI bus ID (`[dddd:]bb:dd.f`, case-insensitive, optional `"pci:"` prefix)
/// into canonical lowercase `"dddd:bb:dd.f"`.
pub fn formatPciJoinKey(buf: []u8, raw_pci: []const u8) error{ InvalidJoinKey, NoSpaceLeft }![]const u8 {
    const parsed = parsePciBusId(raw_pci) orelse return error.InvalidJoinKey;
    return (JoinKey{ .pci_bus_id = parsed }).formatBuf(buf);
}

fn parsePciBusId(raw_in: []const u8) ?PciBusId {
    var s = std.mem.trim(u8, raw_in, " \t\r\n");
    if (s.len == 0) return null;
    if (std.ascii.startsWithIgnoreCase(s, "pci:")) s = s[4..];
    const dot = std.mem.lastIndexOfScalar(u8, s, '.') orelse return null;
    const func_str = s[dot + 1 ..];
    const head = s[0..dot];
    if (func_str.len == 0 or func_str.len > 2) return null;
    const func = std.fmt.parseInt(u8, func_str, 16) catch return null;
    if (func > 7) return null;

    var parts = std.mem.splitScalar(u8, head, ':');
    const p0 = parts.next() orelse return null;
    const p1 = parts.next() orelse return null;
    const p2_opt = parts.next();
    if (parts.next() != null) return null;

    var domain: u16 = 0;
    var bus_str: []const u8 = p0;
    var dev_str: []const u8 = p1;
    if (p2_opt) |p2| {
        if (p0.len == 0 or p0.len > 4) return null;
        domain = std.fmt.parseInt(u16, p0, 16) catch return null;
        bus_str = p1;
        dev_str = p2;
    }
    if (bus_str.len == 0 or bus_str.len > 2 or dev_str.len == 0 or dev_str.len > 2) return null;
    const bus = std.fmt.parseInt(u8, bus_str, 16) catch return null;
    const dev = std.fmt.parseInt(u8, dev_str, 16) catch return null;
    if (dev > 31) return null;
    return .{ .domain = domain, .bus = bus, .device = dev, .function = func };
}

/// Parses a canonical device join key (`metal:0x<hex>`, `[pci:]<dddd:bb:dd.f>`, or `drm:card<N>`).
/// Returns `null` on unknown or malformed syntax.
pub fn parseJoinKey(raw_in: []const u8) ?JoinKey {
    const s = std.mem.trim(u8, raw_in, " \t\r\n");
    if (s.len == 0) return null;
    if (std.ascii.startsWithIgnoreCase(s, "metal:0x")) {
        const hex = s["metal:0x".len..];
        if (hex.len == 0) return null;
        const reg = std.fmt.parseInt(u64, hex, 16) catch return null;
        if (reg == 0) return null;
        return .{ .metal_registry = reg };
    }
    if (std.ascii.startsWithIgnoreCase(s, "drm:card")) {
        const digits = s["drm:card".len..];
        if (digits.len == 0) return null;
        const idx = std.fmt.parseInt(u32, digits, 10) catch return null;
        return .{ .drm_card = idx };
    }
    if (parsePciBusId(s)) |pci| {
        return .{ .pci_bus_id = pci };
    }
    return null;
}

/// Returns true iff `a` and `b` both parse as valid `JoinKey`s representing the same hardware device.
pub fn joinKeysEqual(a: []const u8, b: []const u8) bool {
    const ka = parseJoinKey(a) orelse return false;
    const kb = parseJoinKey(b) orelse return false;
    return ka.eql(kb);
}

/// Raw per-vendor GPU counts observed during host probing (B-1: `MTLCopyAllDevices().count`
/// for Apple, raw KFD candidate list length before `pickKfdNode` / DRM cards for AMD, and
/// NVIDIA DRM card count / `cuDeviceGetCount` for NVIDIA).
pub const VendorGpuCounts = struct {
    apple: u32 = 0,
    amd: u32 = 0,
    nvidia: u32 = 0,

    pub fn forVendor(self: VendorGpuCounts, vendor: Vendor) u32 {
        return switch (vendor) {
            .apple => self.apple,
            .amd => self.amd,
            .nvidia => self.nvidia,
            else => 0,
        };
    }
};

/// Result of multi-device host probing: CPU/OS baseline profile plus every discovered GPU.
pub const HostProbe = struct {
    /// Host baseline profile (CPU/OS facts; when 1+ GPU exists, matches `gpus[0].profile`).
    host_profile: DeviceProfile = .{},
    /// Every discovered GPU in deterministic preference order.
    gpus: []ProbedGpu = &.{},
    /// Raw per-vendor GPU counts observed on the host (B-1 plugin-join gate).
    vendor_gpu_counts: VendorGpuCounts = .{},
    /// Probed host physical RAM in bytes (0 if unknown); used for discrete GPU `host_mapped`
    /// admission budgets (#1121 D5).
    host_memory_bytes: u64 = 0,
    /// Non-empty summary when a loaded overlay modified the probed device record (#826 S1c).
    overlay_note: []const u8 = "",

    pub fn deinit(self: *HostProbe, allocator: Allocator) void {
        self.host_profile.deinit(allocator);
        for (self.gpus) |*g| g.deinit(allocator);
        if (self.gpus.len > 0) allocator.free(self.gpus);
        prof.freeStr(allocator, self.overlay_note);
        self.* = .{};
    }

    pub fn findGpuById(self: *const HostProbe, id: []const u8) ?*const ProbedGpu {
        for (self.gpus) |*g| {
            if (joinKeysEqual(g.id, id) or std.ascii.eqlIgnoreCase(g.id, id)) return g;
        }
        return null;
    }
};

/// One Linux DRM card plus optional matched KFD topology node (pure data for cross-OS testing).
pub const LinuxDrmCard = struct {
    card_index: u32,
    pci_slot: []const u8 = "",
    pci_vendor: u16,
    pci_device: u16 = 0,
    vram_bytes: u64 = 0,
    kfd: ?KfdNodeProps = null,
    kfd_node_index: ?u32 = null,
};

/// Strictly matches Linux DRM card entries `^card[0-9]+$` (refusing connectors such as
/// `card0-HDMI-A-1`, `card+0`, or `card0_1`).
pub fn parseDrmCardIndex(name: []const u8) ?u32 {
    if (!std.mem.startsWith(u8, name, "card")) return null;
    const digits = name[4..];
    if (digits.len == 0) return null;
    for (digits) |c| {
        if (c < '0' or c > '9') return null;
    }
    return std.fmt.parseInt(u32, digits, 10) catch null;
}

/// Parses `PCI_SLOT_NAME=<addr>` from `/sys/class/drm/cardN/device/uevent`.
pub fn parsePciSlotFromUevent(text: []const u8) ?[]const u8 {
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (std.mem.startsWith(u8, trimmed, "PCI_SLOT_NAME=")) {
            const val = std.mem.trim(u8, trimmed["PCI_SLOT_NAME=".len..], " \t\r");
            if (val.len > 0) return val;
        }
    }
    return null;
}

/// Extracts ordered canonical GPU backend endpoints (matching `backend_catalog.byShorthand`)
/// from `p.endpoints`, excluding `"cpu"` and non-backend feature tokens such as `"metal4"`.
pub fn gpuEndpointsFromProfile(allocator: Allocator, p: *const DeviceProfile) ![]const []const u8 {
    var list: std.ArrayListUnmanaged([]const u8) = .empty;
    errdefer {
        for (list.items) |s| allocator.free(s);
        list.deinit(allocator);
    }
    for (p.endpoints) |ep| {
        const entry = backend_catalog.byShorthand(ep) orelse continue;
        var dup = false;
        for (list.items) |existing| {
            if (std.ascii.eqlIgnoreCase(existing, entry.shorthand)) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        try list.ensureUnusedCapacity(allocator, 1);
        list.appendAssumeCapacity(try allocator.dupe(u8, entry.shorthand));
    }
    return list.toOwnedSlice(allocator);
}

fn linuxCardOrder(_: void, a: LinuxDrmCard, b: LinuxDrmCard) bool {
    const a_disc = a.pci_vendor == 0x1002 or a.pci_vendor == 0x10de;
    const b_disc = b.pci_vendor == 0x1002 or b.pci_vendor == 0x10de;
    if (a_disc != b_disc) return a_disc;
    if (a.card_index != b.card_index) return a.card_index < b.card_index;
    return std.mem.lessThan(u8, a.pci_slot, b.pci_slot);
}

/// Pure, cross-platform builder for Linux multi-device probing (used by live Linux probing
/// and headless unit tests across all OSes).
pub fn buildLinuxHostProbe(
    allocator: Allocator,
    cpu_info: CpuInfoParsed,
    os_version: []const u8,
    nvidia_driver: []const u8,
    arch: Arch,
    cards_in: []const LinuxDrmCard,
) !HostProbe {
    return buildLinuxHostProbeWithMem(allocator, cpu_info, os_version, nvidia_driver, arch, 0, cards_in);
}

/// Pure, cross-platform Linux multi-device probe builder with host `/proc/meminfo` `MemTotal` bytes
/// (used by KFD unified-memory APUs; discrete GPUs use DRM `mem_info_vram_total`, #306).
pub fn buildLinuxHostProbeWithMem(
    allocator: Allocator,
    cpu_info: CpuInfoParsed,
    os_version: []const u8,
    nvidia_driver: []const u8,
    arch: Arch,
    host_mem_bytes: u64,
    cards_in: []const LinuxDrmCard,
) !HostProbe {
    var base: DeviceProfile = .{
        .schema_version = prof.CURRENT_SCHEMA_VERSION,
        .source = .host,
    };
    errdefer base.deinit(allocator);
    try base.setField(allocator, .arch, arch, .host);
    try base.setField(allocator, .os, .linux, .host);
    const ps = hostPageSize();
    if (ps > 0) try base.setField(allocator, .page_size, ps, .host);
    if (cpu_info.cpu_cores > 0) try base.setField(allocator, .cpu_cores, cpu_info.cpu_cores, .host);
    if (!prof.isUnsetString(cpu_info.model_name)) try base.setField(allocator, .chip, cpu_info.model_name, .host);
    if (!prof.isUnsetString(os_version)) try base.setField(allocator, .os_version, os_version, .host);

    const cards = try allocator.dupe(LinuxDrmCard, cards_in);
    defer allocator.free(cards);
    std.mem.sort(LinuxDrmCard, cards, {}, linuxCardOrder);

    var gpus: std.ArrayListUnmanaged(ProbedGpu) = .empty;
    errdefer {
        for (gpus.items) |*g| g.deinit(allocator);
        gpus.deinit(allocator);
    }

    var amd_count: u32 = 0;
    var nvidia_count: u32 = 0;
    for (cards) |card| {
        if (card.pci_vendor == 0x1002) amd_count += 1 else if (card.pci_vendor == 0x10de) nvidia_count += 1;
    }

    for (cards) |card| {
        if (card.pci_vendor == 0) continue;
        var p = try base.clone(allocator);
        errdefer p.deinit(allocator);
        p.source = .host;

        if (card.kfd) |kfd| {
            if (kfd.gfx_target_version != 0) {
                try p.setField(allocator, .vendor, .amd, .host);
                const fam = try gfxTargetVersionToFamilyAlloc(allocator, kfd.gfx_target_version);
                defer allocator.free(fam);
                try p.setField(allocator, .gpu_family, fam, .host);
                if (kfd.isApu()) try p.setField(allocator, .unified_memory, true, .host);
                const cus = kfd.computeUnits();
                if (cus > 0) try p.setField(allocator, .gpu_cores, cus, .host);
                if (kfd.lds_size_in_kb > 0) try p.setField(allocator, .shared_mem_kb, kfd.lds_size_in_kb, .host);
                try p.setField(allocator, .max_threads_per_group, 1024, .derived);
                if (std.mem.startsWith(u8, fam, "gfx12")) {
                    try p.addEndpoint(allocator, "rdna4");
                    try p.addFeature(allocator, "rdna4");
                    try p.addFeature(allocator, "wmma_bf16");
                    try p.addFeature(allocator, "wmma_fp8");
                    try p.addFeature(allocator, "wmma_int8");
                    try p.addFeature(allocator, kfd.waveFeature() orelse "wave32");
                } else if (std.mem.eql(u8, fam, "gfx1151")) {
                    try p.addEndpoint(allocator, "rdna4");
                    try p.addFeature(allocator, "rdna35");
                    try p.addFeature(allocator, "wmma_bf16");
                    try p.addFeature(allocator, "wmma_int8");
                    try p.addFeature(allocator, kfd.waveFeature() orelse "wave32");
                } else if (kfd.waveFeature()) |wave| {
                    try p.addFeature(allocator, wave);
                }
                try p.addEndpoint(allocator, "hip");
            }
        }

        const match = matchCard(card.pci_vendor, card.pci_device, if (card.kfd) |kfd| kfd.computeUnits() else 0);
        var catalog_note: []const u8 = "";
        errdefer prof.freeStr(allocator, catalog_note);

        if (card.pci_vendor == 0x1002) {
            try p.setField(allocator, .vendor, .amd, .host);
            if (match.entry) |entry| {
                try p.setField(allocator, .chip, entry.chip, .catalog);
                try applyCatalogEntry(allocator, &p, entry);
            } else {
                if (!p.present(.gpu_family) and match.gpu_family.len > 0) {
                    try p.setField(allocator, .gpu_family, match.gpu_family, .catalog);
                }
                try applyFamilyFacts(allocator, &p);
                try p.addEndpoint(allocator, "hip");
                catalog_note = try nameUnlistedCard(allocator, &p, card, &match);
            }
            const is_apu = p.present(.unified_memory) and p.unified_memory;
            const total_mem: u64 = if (is_apu) host_mem_bytes else card.vram_bytes;
            if (total_mem > 0) {
                try p.setField(allocator, .total_memory_bytes, total_mem, .host);
                const vram = devmatch.bytesToMemoryGb(total_mem);
                if (vram > 0) try p.setField(allocator, .vram_gb, vram, .derived);
                try p.setField(allocator, .max_buffer_bytes, total_mem, .derived);
                try p.setField(allocator, .recommended_working_set_bytes, prof.derivedWorkingSet(total_mem), .derived);
            }
        } else if (card.pci_vendor == 0x10de) {
            try p.setField(allocator, .vendor, .nvidia, .host);
            if (!prof.isUnsetString(nvidia_driver)) {
                try p.setField(allocator, .driver_version, nvidia_driver, .host);
            }
            if (match.entry) |entry| {
                try p.setField(allocator, .chip, entry.chip, .catalog);
                try applyCatalogEntry(allocator, &p, entry);
            } else {
                try p.addEndpoint(allocator, "cuda");
                try p.addFeature(allocator, "bf16");
                try p.addFeature(allocator, "fp16");
                try p.addFeature(allocator, "int8");
                catalog_note = try nameUnlistedCard(allocator, &p, card, &match);
            }
            const is_unified = p.present(.unified_memory) and p.unified_memory;
            const total_mem: u64 = if (card.vram_bytes > 0) card.vram_bytes else if (is_unified) host_mem_bytes else 0;
            if (total_mem > 0) {
                try p.setField(allocator, .total_memory_bytes, total_mem, .host);
                const vram = devmatch.bytesToMemoryGb(total_mem);
                if (vram > 0) try p.setField(allocator, .vram_gb, vram, .derived);
                try p.setField(allocator, .max_buffer_bytes, total_mem, .derived);
                try p.setField(allocator, .recommended_working_set_bytes, prof.derivedWorkingSet(total_mem), .derived);
            }
        } else if (card.pci_vendor == 0x8086) {
            try p.setField(allocator, .vendor, .intel, .host);
        }

        try p.addEndpoint(allocator, "cpu");
        try p.normalizeIdentity(allocator);
        p.source = .declared;
        try p.checkPresence();

        const eps = try gpuEndpointsFromProfile(allocator, &p);
        errdefer prof.freeStrList(allocator, eps);
        if (eps.len == 0) {
            prof.freeStrList(allocator, eps);
            prof.freeStr(allocator, catalog_note);
            p.deinit(allocator);
            continue;
        }
        var id_buf: [64]u8 = undefined;
        const id = if (card.pci_slot.len > 0) blk_id: {
            const canon = formatPciJoinKey(&id_buf, card.pci_slot) catch card.pci_slot;
            break :blk_id try allocator.dupe(u8, canon);
        } else blk_id: {
            const drm_id = (JoinKey{ .drm_card = card.card_index }).formatBuf(&id_buf) catch unreachable;
            break :blk_id try allocator.dupe(u8, drm_id);
        };
        errdefer allocator.free(id);

        try gpus.append(allocator, .{
            .id = id,
            .profile = p,
            .endpoints = eps,
            .catalog_note = catalog_note,
            .kfd_node_index = card.kfd_node_index,
        });
    }

    try base.addEndpoint(allocator, "cpu");
    try base.normalizeIdentity(allocator);
    base.source = .declared;
    try base.checkPresence();

    const gpus_owned = try gpus.toOwnedSlice(allocator);
    errdefer {
        for (gpus_owned) |*g| g.deinit(allocator);
        if (gpus_owned.len > 0) allocator.free(gpus_owned);
    }

    const host_profile = if (gpus_owned.len > 0) blk: {
        const cloned = try gpus_owned[0].profile.clone(allocator);
        base.deinit(allocator);
        break :blk cloned;
    } else base;

    return .{
        .host_profile = host_profile,
        .gpus = gpus_owned,
        .vendor_gpu_counts = .{
            .amd = amd_count,
            .nvidia = nvidia_count,
        },
        .host_memory_bytes = host_mem_bytes,
    };
}

/// Pure, cross-platform builder for macOS multi-device probing (used by live macOS probing
/// and headless unit tests across all OSes).
pub fn buildMacOsHostProbe(
    allocator: Allocator,
    brand: []const u8,
    ncpu: u32,
    mem_bytes: u64,
    os_ver: []const u8,
    arch: Arch,
    metal_devs: []const QdObservation,
) !HostProbe {
    return buildMacOsHostProbeWithTotal(allocator, brand, ncpu, mem_bytes, os_ver, arch, metal_devs, metal_devs.len);
}

/// Same as `buildMacOsHostProbe`, recording the raw `MTLCopyAllDevices().count` in
/// `vendor_gpu_counts.apple` even when truncated to `MAX_PROBED_GPUS` (B-1).
pub fn buildMacOsHostProbeWithTotal(
    allocator: Allocator,
    brand: []const u8,
    ncpu: u32,
    mem_bytes: u64,
    os_ver: []const u8,
    arch: Arch,
    metal_devs: []const QdObservation,
    total_apple_gpus: usize,
) !HostProbe {
    var base: DeviceProfile = .{
        .schema_version = prof.CURRENT_SCHEMA_VERSION,
        .source = .host,
    };
    errdefer base.deinit(allocator);
    try base.setField(allocator, .arch, arch, .host);
    try base.setField(allocator, .os, .macos, .host);
    const ps = hostPageSize();
    if (ps > 0) try base.setField(allocator, .page_size, ps, .host);
    if (!prof.isUnsetString(brand)) try base.setField(allocator, .chip, brand, .host);
    if (ncpu > 0) try base.setField(allocator, .cpu_cores, ncpu, .host);
    if (mem_bytes > 0) {
        try base.setField(allocator, .total_memory_bytes, mem_bytes, .host);
        const vram = devmatch.bytesToMemoryGb(mem_bytes);
        if (vram > 0) try base.setField(allocator, .vram_gb, vram, .derived);
    }
    if (!prof.isUnsetString(os_ver)) try base.setField(allocator, .os_version, os_ver, .host);
    if (arch == .arm64 or containsIgnoreCase(brand, "Apple")) {
        try base.setField(allocator, .vendor, .apple, .host);
        try base.setField(allocator, .unified_memory, true, .derived);
    }

    var gpus: std.ArrayListUnmanaged(ProbedGpu) = .empty;
    errdefer {
        for (gpus.items) |*g| g.deinit(allocator);
        gpus.deinit(allocator);
    }

    for (metal_devs, 0..) |minfo, idx| {
        var p = try base.clone(allocator);
        errdefer p.deinit(allocator);
        p.source = .host;
        try applyMetalProbe(allocator, &p, minfo);
        if (lookupCatalogByChip(p.chip)) |entry| {
            try applyCatalogEntry(allocator, &p, entry);
        } else if (p.vendor == .apple) {
            try p.addEndpoint(allocator, "metal");
        }
        try p.addEndpoint(allocator, "cpu");
        try p.normalizeIdentity(allocator);
        p.source = .declared;
        try p.checkPresence();

        const eps = try gpuEndpointsFromProfile(allocator, &p);
        errdefer prof.freeStrList(allocator, eps);
        var id_buf: [64]u8 = undefined;
        const id = if (minfo.registry_id != 0) blk_id: {
            const k = formatMetalJoinKey(&id_buf, minfo.registry_id) catch unreachable;
            break :blk_id try allocator.dupe(u8, k);
        } else try std.fmt.allocPrint(allocator, "metal:idx-{d}", .{idx});
        errdefer allocator.free(id);

        try gpus.append(allocator, .{
            .id = id,
            .profile = p,
            .endpoints = eps,
        });
    }

    if (gpus.items.len == 0) {
        if (lookupCatalogByChip(base.chip)) |entry| {
            try applyCatalogEntry(allocator, &base, entry);
        } else if (base.vendor == .apple) {
            try base.addEndpoint(allocator, "metal");
        }
        try base.addEndpoint(allocator, "cpu");
        try base.normalizeIdentity(allocator);
        base.source = .declared;
        try base.checkPresence();

        const eps = try gpuEndpointsFromProfile(allocator, &base);
        errdefer prof.freeStrList(allocator, eps);
        if (eps.len > 0) {
            try gpus.ensureUnusedCapacity(allocator, 1);
            var p = try base.clone(allocator);
            errdefer p.deinit(allocator);
            const id = try std.fmt.allocPrint(allocator, "metal:host-{s}", .{if (base.device_id.len > 0) base.device_id else "default"});
            gpus.appendAssumeCapacity(.{
                .id = id,
                .profile = p,
                .endpoints = eps,
            });
        } else {
            prof.freeStrList(allocator, eps);
        }
    }

    const gpus_owned = try gpus.toOwnedSlice(allocator);
    errdefer {
        for (gpus_owned) |*g| g.deinit(allocator);
        if (gpus_owned.len > 0) allocator.free(gpus_owned);
    }

    const host_profile = if (gpus_owned.len > 0) blk: {
        const cloned = try gpus_owned[0].profile.clone(allocator);
        base.deinit(allocator);
        break :blk cloned;
    } else base;

    return .{
        .host_profile = host_profile,
        .gpus = gpus_owned,
        .vendor_gpu_counts = .{
            .apple = @intCast(@min(@max(total_apple_gpus, metal_devs.len), std.math.maxInt(u32))),
        },
        .host_memory_bytes = mem_bytes,
    };
}

/// The overlay that stopped a probe, and why. Every caller prints it with `{f}`, so quickdevice,
/// qpk, qsrv, the runtime and the C interface name the same file and key (#2021).
pub const FailedOverlay = struct {
    source: prof.Origin = .host,
    path: []const u8 = "",
    err: ?anyerror = null,
    /// The key and the reason, when the file itself is wrong.
    diag: yaml.ProfileDiagnostic = .{},

    pub fn deinit(self: *FailedOverlay, allocator: Allocator) void {
        prof.freeStr(allocator, self.path);
        self.* = .{};
    }

    fn record(self: *FailedOverlay, allocator: Allocator, source: prof.Origin, path: []const u8, err: anyerror) void {
        const shown = if (source == .project) "./" ++ project_overlay_name else path;
        prof.freeStr(allocator, self.path);
        self.source = source;
        self.path = prof.dupStr(allocator, shown) catch "";
        self.err = err;
    }

    pub fn format(self: *const FailedOverlay, w: *std.Io.Writer) std.Io.Writer.Error!void {
        const err = self.err orelse return w.writeAll("no device overlay failed");
        if (self.source == .environment) {
            try w.print("{s}='{s}' ", .{ devmatch.quickdevice_file_env_name, self.path });
        } else {
            try w.print("device overlay '{s}' ", .{self.path});
        }
        if (err == error.FileNotFound) return w.writeAll("not found");
        if (err == error.ProjectOverlayNotCompleteProfile) {
            return w.writeAll("cannot point to a project overlay named '" ++ project_overlay_name ++ "'");
        }
        if (self.diag.hasMessage()) {
            return w.print("is refused (key '{s}'): {s} ({s})", .{ self.diag.key(), self.diag.reason(), @errorName(err) });
        }
        try w.print("failed to load ({s})", .{@errorName(err)});
    }
};

pub fn applyOverlaysToProfile(
    allocator: Allocator,
    profile: *DeviceProfile,
    options: ProbeOptions,
    note_out: ?*std.ArrayListUnmanaged(u8),
    failed_out: ?*FailedOverlay,
) !void {
    const Slot = struct { source: prof.Origin, path: ?[]const u8 = null };
    // In merge order: a later file wins.
    var slots = [_]Slot{ .{ .source = .user }, .{ .source = .project }, .{ .source = .environment }, .{ .source = .explicit } };

    const user_path: ?[]u8 = if (options.overlays) |src| try userOverlayPath(allocator, src.home) else null;
    defer if (user_path) |p| allocator.free(p);
    if (options.overlays) |src| {
        slots[0].path = user_path;
        slots[1].path = project_overlay_name;
        if (src.env_file) |env_path| {
            const trimmed = std.mem.trim(u8, env_path, " \t\r\n");
            if (trimmed.len > 0) slots[2].path = trimmed;
            // Check `QUICKDEVICE_FILE` leaf name BEFORE loading any overlay (#366/#687 Nit 3) so
            // `QUICKDEVICE_FILE=quickdevice.yaml` gets the overlay refusal rather than UntrustedOverlayElevation.
            if (trimmed.len > 0 and isProjectOverlayName(trimmed)) {
                if (failed_out) |fo| fo.record(allocator, .environment, trimmed, error.ProjectOverlayNotCompleteProfile);
                return error.ProjectOverlayNotCompleteProfile;
            }
        }
    }
    slots[3].path = options.explicit_overlay_path;

    const unnamed = isUnnamedCard(profile);
    for (slots) |slot| {
        const path = slot.path orelse continue;
        applyOverlayPathIfExists(allocator, profile, path, slot.source, note_out, if (failed_out) |fo| &fo.diag else null) catch |err| {
            if (failed_out) |fo| fo.record(allocator, slot.source, path, err);
            return err;
        };
    }
    try nameCardFromCatalog(allocator, unnamed, profile);
    try profile.checkPresence();
}

/// Probes every GPU device on the host with stable hardware IDs (Metal registry ID on macOS,
/// PCI slot address on Linux) and applies optional declared overlays (#826 S1).
pub fn probeHostDevices(allocator: Allocator, options: ProbeOptions) !HostProbe {
    var result: HostProbe = switch (builtin.os.tag) {
        .macos => blk: {
            const brand = sysctlStringAlloc(allocator, "machdep.cpu.brand_string");
            defer if (brand) |b| allocator.free(b);
            const ncpu = sysctlU32("hw.ncpu") orelse 0;
            const mem_bytes = sysctlU64("hw.memsize") orelse 0;
            const os_ver = sysctlStringAlloc(allocator, "kern.osproductversion");
            defer if (os_ver) |o| allocator.free(o);

            var obs_buf: [MAX_PROBED_GPUS]QdObservation = undefined;
            const obs_res: qd_observe.ObserveAllResult = if (options.query_metal)
                qd_observe.observeAllWithTotal(&obs_buf)
            else
                .{ .slice = &.{}, .total_count = 0 };
            break :blk try buildMacOsHostProbeWithTotal(
                allocator,
                brand orelse "",
                ncpu,
                mem_bytes,
                os_ver orelse "",
                Arch.fromBuiltin(),
                obs_res.slice,
                obs_res.total_count,
            );
        },
        .linux => try probeLinux(allocator, .{}),
        else => blk: {
            var base: DeviceProfile = .{
                .schema_version = prof.CURRENT_SCHEMA_VERSION,
                .source = .host,
            };
            errdefer base.deinit(allocator);
            try base.setField(allocator, .arch, Arch.fromBuiltin(), .host);
            try base.setField(allocator, .os, Os.fromBuiltin(), .host);
            const ps = hostPageSize();
            if (ps > 0) try base.setField(allocator, .page_size, ps, .host);
            try base.addEndpoint(allocator, "cpu");
            try base.normalizeIdentity(allocator);
            base.source = .declared;
            try base.checkPresence();
            break :blk .{ .host_profile = base, .gpus = &.{} };
        },
    };
    errdefer result.deinit(allocator);

    try visible_devices.applyToHostProbe(allocator, &result, options.visible_devices, options.visible_diag);

    var overlay_notes: std.ArrayListUnmanaged(u8) = .empty;
    defer overlay_notes.deinit(allocator);
    try applyOverlaysToProfile(allocator, &result.host_profile, options, &overlay_notes, options.failed_overlay);
    if (overlay_notes.items.len > 0) {
        result.overlay_note = try prof.dupStr(allocator, overlay_notes.items);
    }
    for (result.gpus) |*g| {
        try applyOverlaysToProfile(allocator, &g.profile, options, null, options.failed_overlay);
        const updated_eps = try gpuEndpointsFromProfile(allocator, &g.profile);
        prof.freeStrList(allocator, g.endpoints);
        g.endpoints = updated_eps;
    }
    logUnlistedCards(result.gpus);
    return result;
}

var unlisted_cards_logged: std.atomic.Value(bool) = .init(false);

/// Logs the cards without a model name, once per process: one command can probe more than once.
fn logUnlistedCards(gpus: []const ProbedGpu) void {
    for (gpus) |*g| {
        if (needsCatalogNote(g)) break;
    } else return;
    if (unlisted_cards_logged.swap(true, .monotonic)) return;
    for (gpus) |*g| {
        if (needsCatalogNote(g)) std.log.warn("quickdevice: {s}", .{g.catalog_note});
    }
}

/// False if the card has a model name, or if the user named it in a device file.
pub fn needsCatalogNote(gpu: *const ProbedGpu) bool {
    return gpu.catalog_note.len > 0 and gpu.profile.provenance.device_id == .derived;
}

test "error-path: applyFamilyFacts, applyChipFacts, nameUnlistedCard, withDeviceFile, nameCardFromCatalog" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn runCheck(allocator: Allocator) !void {
            var p: DeviceProfile = .{ .source = .host };
            defer p.deinit(allocator);
            try p.setField(allocator, .chip, "a processor", .host);
            try p.setField(allocator, .gpu_family, "gfx1201", .host);
            try applyFamilyFacts(allocator, &p);
            try applyChipFacts(allocator, &p, findCatalogEntryById("amd-r9700-rdna4").?);
            const card: LinuxDrmCard = .{ .card_index = 0, .pci_vendor = 0x1002, .pci_device = 0x7550 };
            const match = matchCard(card.pci_vendor, card.pci_device, 0);
            const note = try nameUnlistedCard(allocator, &p, card, &match);
            defer allocator.free(note);
            try std.testing.expectEqualStrings("AMD gfx1201 GPU", p.chip);
            try std.testing.expect(std.mem.indexOf(u8, note, "amd-rx-9070-rdna4") != null);

            try p.setField(allocator, .vendor, .amd, .host);
            var named = try withDeviceFile(allocator, &p, &.{ .device_id = "amd-rx-9070-rdna4" }, .user);
            defer named.deinit(allocator);
            try nameCardFromCatalog(allocator, true, &named);
            try std.testing.expectEqualStrings("AMD Radeon RX 9070", named.chip);
        }
    }.runCheck, .{});
    try std.testing.expect(runs >= 2);
}
