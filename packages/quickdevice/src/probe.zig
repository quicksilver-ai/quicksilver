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
const prof = @import("profile.zig");
const yaml = @import("yaml.zig");
const devmatch = @import("devmatch.zig");
const cuda_probe = @import("cuda_probe.zig");

const Allocator = std.mem.Allocator;
const DeviceProfile = prof.DeviceProfile;
const Vendor = prof.Vendor;
const Arch = prof.Arch;
const Os = prof.Os;
const SkuTier = prof.SkuTier;

pub const ProbeOptions = struct {
    /// On macOS, whether to invoke `MTLCreateSystemDefaultDevice()` via `qd_metal_probe`.
    /// Headless unit tests set this to `false` (or set `QUICKDEVICE_NO_METAL=1`).
    query_metal: bool = true,
    /// On Linux, whether to lazily `dlopen("libcuda.so.1")` to probe live CUDA driver attributes.
    /// Headless unit tests may set `false` (or set `QUICKDEVICE_NO_CUDA=1`).
    query_cuda: bool = true,
    /// Whether to invoke registered out-of-tree backend probe hooks (`Origin.plugin`).
    run_probe_hooks: bool = true,
    /// Whether to apply declared overlays (`~/.quickdevice/device.yaml`, `./quickdevice.yaml`, `QUICKDEVICE_FILE`).
    load_overlays: bool = true,
    /// Optional explicit declared YAML path overlaid last (highest priority).
    explicit_overlay_path: ?[]const u8 = null,
};

// ── Out-of-Tree Backend Probe Hook Registry (#296 D33/D34) ───────────────────
// Out-of-tree backend extensions push hardware facts into `quickdevice` with
// `Origin.plugin` provenance; `quickdevice` never imports any backend.

pub const ProbeHookFn = *const fn (allocator: Allocator, profile: *DeviceProfile, userdata: ?*anyopaque) anyerror!void;

pub const PluginError = error{
    PluginFieldConflict,
    UnverifiedHardwareFeature,
    OutOfMemory,
};

const HookEntry = struct {
    func: ProbeHookFn,
    userdata: ?*anyopaque,
};

const MAX_PROBE_HOOKS: usize = 16;
var g_hooks_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_hooks_cond: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER;
var g_hooks: [MAX_PROBE_HOOKS]?HookEntry = @splat(null);
var g_hook_count: usize = 0;
var g_hooks_in_flight: usize = 0;
threadlocal var g_hook_call_depth: usize = 0;

pub fn registerProbeHook(func: ProbeHookFn, userdata: ?*anyopaque) error{TooManyHooks}!void {
    _ = std.c.pthread_mutex_lock(&g_hooks_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_hooks_mu);
    for (g_hooks[0..g_hook_count]) |ent_opt| {
        if (ent_opt) |ent| {
            if (ent.func == func and ent.userdata == userdata) return;
        }
    }
    if (g_hook_count >= MAX_PROBE_HOOKS) return error.TooManyHooks;
    g_hooks[g_hook_count] = .{ .func = func, .userdata = userdata };
    g_hook_count += 1;
}

/// Unregisters a previously registered probe hook and waits until all in-flight probe
/// hook invocations have returned, making subsequent `dlclose` of the plugin safe.
/// Returns `true` if a matching entry was removed, `false` if not found.
pub fn unregisterProbeHook(func: ProbeHookFn, userdata: ?*anyopaque) bool {
    _ = std.c.pthread_mutex_lock(&g_hooks_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_hooks_mu);
    var removed = false;
    var idx: usize = 0;
    while (idx < g_hook_count) : (idx += 1) {
        if (g_hooks[idx]) |ent| {
            if (ent.func == func and ent.userdata == userdata) {
                var j = idx;
                while (j + 1 < g_hook_count) : (j += 1) {
                    g_hooks[j] = g_hooks[j + 1];
                }
                g_hook_count -= 1;
                g_hooks[g_hook_count] = null;
                removed = true;
                break;
            }
        }
    }
    if (!removed) return false;
    // If called re-entrantly from inside an executing hook on this thread, remove immediately
    // without waiting on ourselves (caller is still on the stack, not dlclose'ing itself).
    if (g_hook_call_depth == 0) {
        while (g_hooks_in_flight > 0) {
            _ = std.c.pthread_cond_wait(&g_hooks_cond, &g_hooks_mu);
        }
    }
    return true;
}

pub fn clearProbeHooksForTest() void {
    _ = std.c.pthread_mutex_lock(&g_hooks_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_hooks_mu);
    g_hooks = @splat(null);
    g_hook_count = 0;
    while (g_hooks_in_flight > 0) {
        _ = std.c.pthread_cond_wait(&g_hooks_cond, &g_hooks_mu);
    }
}

fn scalarFieldEqual(a: anytype, b: @TypeOf(a)) bool {
    const T = @TypeOf(a);
    if (T == []const u8) return std.mem.eql(u8, a, b);
    return a == b;
}

/// Returns the first field name whose non-`.missing` value in `before` was overwritten with
/// a conflicting value in `after` (or `"features"`/`"endpoints"` if an observed entry was
/// removed), or `null` if `after` only filled previously `.missing` fields.
pub fn findPluginFieldConflict(before: *const DeviceProfile, after: *const DeviceProfile) ?[]const u8 {
    inline for (@typeInfo(prof.Provenance).@"struct".field_names) |field| {
        if (@field(before.provenance, field) != .missing) {
            if (!scalarFieldEqual(@field(before, field), @field(after, field))) {
                return field;
            }
        }
    }
    for (before.features, 0..) |feat, idx| {
        if (idx < before.features_origins.items.len) {
            switch (before.features_origins.items[idx]) {
                .metal, .cuda, .kfd => if (!after.hasObservedFeature(feat)) return "features",
                else => {},
            }
        }
    }
    for (before.endpoints, 0..) |ep, idx| {
        if (idx < before.endpoints_origins.items.len) {
            switch (before.endpoints_origins.items[idx]) {
                .metal, .cuda, .kfd => if (after.observedEndpointOrigin(ep) == null) return "endpoints",
                else => {},
            }
        }
    }
    return null;
}

fn runRegisteredProbeHooks(allocator: Allocator, profile: *DeviceProfile) !void {
    var snapshot: [MAX_PROBE_HOOKS]HookEntry = undefined;
    var n: usize = 0;
    {
        _ = std.c.pthread_mutex_lock(&g_hooks_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_hooks_mu);
        for (g_hooks[0..g_hook_count]) |ent_opt| {
            if (ent_opt) |ent| {
                snapshot[n] = ent;
                n += 1;
            }
        }
        if (n == 0) return;
        g_hooks_in_flight += 1;
    }
    defer {
        _ = std.c.pthread_mutex_lock(&g_hooks_mu);
        g_hooks_in_flight -= 1;
        if (g_hooks_in_flight == 0) {
            _ = std.c.pthread_cond_broadcast(&g_hooks_cond);
        }
        _ = std.c.pthread_mutex_unlock(&g_hooks_mu);
    }

    for (snapshot[0..n], 0..) |ent, hook_idx| {
        var candidate = try profile.clone(allocator);
        errdefer candidate.deinit(allocator);
        const prior = candidate.source;
        candidate.source = .plugin;
        g_hook_call_depth += 1;
        defer g_hook_call_depth -= 1;
        ent.func(allocator, &candidate, ent.userdata) catch |err| {
            if (prof.getLastError().len == 0) {
                prof.setLastError("plugin hook #{d} failed: {s}", .{ hook_idx, @errorName(err) });
            }
            return err;
        };
        candidate.source = prior;

        if (findPluginFieldConflict(profile, &candidate)) |conflict_field| {
            prof.setLastError("plugin hook #{d} conflict on field '{s}'", .{ hook_idx, conflict_field });
            return PluginError.PluginFieldConflict;
        }
        // Double-check Rule A: no hook may have added nax_* or metal4 features or metal4 endpoint.
        for (candidate.features) |feat| {
            if (prof.isHardwareGatedFeature(feat) and !profile.hasFeature(feat)) {
                prof.setLastError("plugin hook #{d} attempted unverified hardware feature '{s}'", .{ hook_idx, feat });
                return PluginError.UnverifiedHardwareFeature;
            }
        }
        for (candidate.endpoints) |ep| {
            if (prof.isHardwareGatedEndpoint(ep) and !profile.hasEndpoint(ep)) {
                prof.setLastError("plugin hook #{d} attempted unverified hardware endpoint '{s}'", .{ hook_idx, ep });
                return PluginError.UnverifiedHardwareFeature;
            }
        }
        profile.deinit(allocator);
        profile.* = candidate;
    }
}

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
    shared_mem_per_block_bytes: u32 = 0,
    wave_size: u32 = 32,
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
const FEAT_AMD_RDNA35 = [_][]const u8{
    "rdna35",
    "wmma_bf16",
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
const FEAT_NVIDIA_AMPERE = [_][]const u8{
    "bf16",
    "fp16",
    "int8",
    "tensor_cores",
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
        .match_substring = "Radeon 8060S",
        .device_id = "amd-strix-halo-gfx1151",
        .chip = "AMD Radeon 8060S",
        .vendor = .amd,
        .gpu_family = "gfx1151",
        .default_gpu_cores = 40,
        .default_vram_gb = 128,
        .unified_memory = true,
        .memory_bandwidth_gbs = 256,
        .shared_mem_kb = 64,
        .shared_mem_per_block_bytes = 64 * 1024,
        .wave_size = 32,
        .max_threads_per_group = 1024,
        .endpoints = &EP_AMD_HIP,
        .features = &FEAT_AMD_RDNA35,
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
        .shared_mem_per_block_bytes = 64 * 1024,
        .wave_size = 64,
        .max_threads_per_group = 1024,
        .endpoints = &EP_AMD_HIP,
        .features = &FEAT_AMD_CDNA3,
    },
    // NVIDIA CUDA (Blackwell / Hopper / Ada / Ampere)
    .{
        .match_substring = "GB10",
        .device_id = "nvidia-gb10",
        .chip = "NVIDIA GB10",
        .vendor = .nvidia,
        .gpu_family = "sm_121",
        .default_gpu_cores = 48,
        .default_vram_gb = 128,
        .unified_memory = true,
        .memory_bandwidth_gbs = 273,
        .shared_mem_kb = 48,
        .shared_mem_per_block_bytes = 48 * 1024,
        .wave_size = 32,
        .max_threads_per_group = 1024,
        .endpoints = &EP_NVIDIA_CUDA,
        .features = &FEAT_NVIDIA_BLACKWELL,
    },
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
        .shared_mem_kb = 48,
        .shared_mem_per_block_bytes = 48 * 1024,
        .wave_size = 32,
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
        .shared_mem_kb = 48,
        .shared_mem_per_block_bytes = 48 * 1024,
        .wave_size = 32,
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
        .shared_mem_kb = 48,
        .shared_mem_per_block_bytes = 48 * 1024,
        .wave_size = 32,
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
        .shared_mem_kb = 48,
        .shared_mem_per_block_bytes = 48 * 1024,
        .wave_size = 32,
        .max_threads_per_group = 1024,
        .endpoints = &EP_NVIDIA_CUDA,
        .features = &FEAT_NVIDIA_ADA,
    },
    .{
        .match_substring = "RTX 3090",
        .device_id = "nvidia-rtx-3090",
        .chip = "NVIDIA GeForce RTX 3090",
        .vendor = .nvidia,
        .gpu_family = "sm_86",
        .pci_vendor = 0x10de,
        .pci_device = 0x2204,
        .default_gpu_cores = 82,
        .default_vram_gb = 24,
        .unified_memory = false,
        .memory_bandwidth_gbs = 936,
        .shared_mem_kb = 48,
        .shared_mem_per_block_bytes = 48 * 1024,
        .wave_size = 32,
        .max_threads_per_group = 1024,
        .endpoints = &EP_NVIDIA_CUDA,
        .features = &FEAT_NVIDIA_AMPERE,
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

fn isVariantSuffixToken(tok: []const u8) bool {
    return std.ascii.eqlIgnoreCase(tok, "ti") or
        std.ascii.eqlIgnoreCase(tok, "super") or
        std.ascii.eqlIgnoreCase(tok, "xt") or
        std.ascii.eqlIgnoreCase(tok, "xtx") or
        std.ascii.eqlIgnoreCase(tok, "pro") or
        std.ascii.eqlIgnoreCase(tok, "max") or
        std.ascii.eqlIgnoreCase(tok, "ultra");
}

fn containsWordIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (!std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) continue;
        const left_ok = (i == 0) or !std.ascii.isAlphanumeric(haystack[i - 1]);
        const end = i + needle.len;
        const right_ok = (end == haystack.len) or !std.ascii.isAlphanumeric(haystack[end]);
        if (left_ok and right_ok) return true;
    }
    return false;
}

/// Word-boundary chip match that refuses substring hits inside unrelated tokens (e.g. "HBM3"
/// never matches "M3", "SXM4" never matches "M4") and refuses base-SKU matches when followed
/// by a variant suffix (e.g. "RTX 3090 Ti" never matches "RTX 3090", #275 M25).
fn matchesCatalogChip(chip: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > chip.len) return false;
    var i: usize = 0;
    while (i + needle.len <= chip.len) : (i += 1) {
        if (!std.ascii.eqlIgnoreCase(chip[i .. i + needle.len], needle)) continue;
        const left_ok = (i == 0) or !std.ascii.isAlphanumeric(chip[i - 1]);
        const end = i + needle.len;
        const right_ok = (end == chip.len) or !std.ascii.isAlphanumeric(chip[end]);
        if (!left_ok or !right_ok) continue;
        // Reject when the next whitespace/hyphen-separated token is a distinct GPU SKU variant.
        var j = end;
        while (j < chip.len and (chip[j] == ' ' or chip[j] == '\t' or chip[j] == '-')) : (j += 1) {}
        if (j < chip.len) {
            var k = j;
            while (k < chip.len and std.ascii.isAlphanumeric(chip[k])) : (k += 1) {}
            if (k > j and isVariantSuffixToken(chip[j..k])) continue;
        }
        return true;
    }
    return false;
}

pub fn lookupCatalogByChipForVendor(chip: []const u8, vendor: Vendor) ?*const CatalogEntry {
    if (chip.len == 0) return null;
    for (&CATALOG) |*entry| {
        if (vendor != .unknown and entry.vendor != vendor) continue;
        if (matchesCatalogChip(chip, entry.match_substring)) return entry;
    }
    return null;
}

pub fn lookupCatalogByChip(chip: []const u8) ?*const CatalogEntry {
    return lookupCatalogByChipForVendor(chip, .unknown);
}

pub fn lookupCatalogByPciForVendor(pci_vendor: u16, pci_device: u16, vendor: Vendor) ?*const CatalogEntry {
    if (pci_vendor == 0 or pci_device == 0) return null;
    for (&CATALOG) |*entry| {
        if (vendor != .unknown and entry.vendor != vendor) continue;
        if (entry.pci_vendor == pci_vendor and entry.pci_device == pci_device) return entry;
    }
    return null;
}

pub fn lookupCatalogByPci(pci_vendor: u16, pci_device: u16) ?*const CatalogEntry {
    return lookupCatalogByPciForVendor(pci_vendor, pci_device, .unknown);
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
    if (profile.device_id.len == 0) try profile.setDeviceId(allocator, entry.device_id);
    if (profile.name.len == 0) try profile.setName(allocator, entry.device_id);
    if (profile.chip.len == 0) try profile.setChip(allocator, entry.chip);
    if (profile.vendor == .unknown) {
        profile.vendor = entry.vendor;
        profile.provenance.vendor = .catalog;
    }
    if (profile.gpu_family.len == 0) try profile.setGpuFamily(allocator, entry.gpu_family);
    if (profile.provenance.unified_memory == .missing and !profile.unified_memory) {
        profile.unified_memory = entry.unified_memory;
        profile.provenance.unified_memory = .catalog;
    }
    inline for (.{ "memory_bandwidth_gbs", "shared_mem_kb", "max_threads_per_group", "wave_size" }) |field| {
        if (@field(profile, field) == 0 and @field(entry, field) != 0) {
            @field(profile, field) = @field(entry, field);
            @field(profile.provenance, field) = .catalog;
        }
    }
    if (profile.shared_mem_per_block_bytes == 0) {
        const block_bytes: u32 = if (entry.shared_mem_per_block_bytes > 0)
            entry.shared_mem_per_block_bytes
        else
            entry.shared_mem_kb *| 1024;
        if (block_bytes > 0) {
            profile.shared_mem_per_block_bytes = block_bytes;
            profile.provenance.shared_mem_per_block_bytes = .catalog;
        }
    }
    if (profile.sku_tier == .unknown and entry.vendor == .apple) {
        const tier = SkuTier.inferFromChip(entry.chip);
        if (tier != .unknown) {
            profile.sku_tier = tier;
            profile.provenance.sku_tier = .catalog;
        }
    }
    if (profile.gpu_arch.len == 0 and entry.vendor == .apple) {
        const fam_num: u32 = if (std.mem.startsWith(u8, entry.gpu_family, "apple"))
            std.fmt.parseInt(u32, entry.gpu_family["apple".len..], 10) catch 0
        else
            0;
        const arch_s = deriveAppleGpuArch(entry.chip, fam_num, profile.sku_tier);
        if (arch_s.len > 0) try profile.setGpuArch(allocator, arch_s);
    }
    if (profile.compile_target.len == 0 and entry.gpu_family.len > 0) {
        if (std.mem.startsWith(u8, entry.gpu_family, "sm_")) {
            const ct = try std.fmt.allocPrint(allocator, "compute_{s}", .{entry.gpu_family["sm_".len..]});
            defer allocator.free(ct);
            try profile.setCompileTarget(allocator, ct);
        } else if (std.mem.startsWith(u8, entry.gpu_family, "gfx")) {
            try profile.setCompileTarget(allocator, entry.gpu_family);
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

// ── POSIX File Helper (works cleanly from C ABI without requiring `std.Io`) ──

pub fn readFileAllocPosix(allocator: Allocator, path: []const u8, max_bytes: usize) ![]u8 {
    const path_z = try allocator.dupeSentinel(u8, path, 0);
    defer allocator.free(path_z);

    const fd = try std.posix.openatZ(
        std.posix.AT.FDCWD,
        path_z,
        .{ .ACCMODE = .RDONLY, .CLOEXEC = true },
        0,
    );
    defer _ = std.c.close(fd);

    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(allocator);

    var buf: [4096]u8 = undefined;
    while (out.items.len < max_bytes) {
        const want = @min(buf.len, max_bytes - out.items.len);
        const n = std.posix.read(fd, buf[0..want]) catch return error.ReadFailed;
        if (n == 0) break;
        try out.appendSlice(allocator, buf[0..n]);
    }
    return out.toOwnedSlice(allocator);
}

// ── macOS Probing (`sysctlbyname` + lazy `qd_metal_probe`) ───────────────────

pub const QdMetalInfo = extern struct {
    name: [128]u8,
    architecture: [64]u8 = @splat(0),
    registry_id: u64 = 0,
    max_buffer_length: u64,
    recommended_working_set_size: u64,
    max_threadgroup_memory_length: u32,
    max_threads_per_threadgroup: u32,
    wave_size: u32 = 32,
    language_version: u32,
    apple_family: u32,
    has_unified_memory: u8,
    supports_nax: u8,
    supports_metal4: u8,
    supports_bfloat: u8,
    is_virtual: u8 = 0,
};

/// Derives the canonical MLX Apple GPU architecture identifier (`applegpu_g<gen><sku>`),
/// distinguishing SKU suffix (`g` base, `s` Pro, `c` Max, `d` Ultra) per generation (#296 D10).
/// Refuses to guess between M3 (g15) and M4 (g16) when `apple_family == 9` has no M-name.
pub fn deriveAppleGpuArch(chip: []const u8, apple_family: u32, sku_tier: SkuTier) []const u8 {
    const gen: u8 = if (containsWordIgnoreCase(chip, "M5") or apple_family >= 10)
        17
    else if (containsWordIgnoreCase(chip, "M4"))
        16
    else if (containsWordIgnoreCase(chip, "M3"))
        15
    else if (containsWordIgnoreCase(chip, "M2") or apple_family == 8)
        14
    else if (containsWordIgnoreCase(chip, "M1") or apple_family == 7)
        13
    else
        return "";

    return switch (gen) {
        17 => switch (sku_tier) {
            .ultra => "applegpu_g17d",
            .max => "applegpu_g17c",
            .pro => "applegpu_g17s",
            .base, .unknown => "applegpu_g17g",
        },
        16 => switch (sku_tier) {
            .ultra => "applegpu_g16d",
            .max => "applegpu_g16c",
            .pro => "applegpu_g16s",
            .base, .unknown => "applegpu_g16g",
        },
        15 => switch (sku_tier) {
            .ultra => "applegpu_g15d",
            .max => "applegpu_g15c",
            .pro => "applegpu_g15s",
            .base, .unknown => "applegpu_g15g",
        },
        14 => switch (sku_tier) {
            .ultra => "applegpu_g14d",
            .max => "applegpu_g14c",
            .pro => "applegpu_g14s",
            .base, .unknown => "applegpu_g14g",
        },
        13 => switch (sku_tier) {
            .ultra => "applegpu_g13d",
            .max => "applegpu_g13c",
            .pro => "applegpu_g13s",
            .base, .unknown => "applegpu_g13g",
        },
        else => "",
    };
}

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

fn envFlagEnabled(key: [:0]const u8) bool {
    const raw = std.c.getenv(key.ptr) orelse return false;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "yes");
}

/// Applies a completed Metal probe result to `profile` (stamping `.metal` origins).
pub fn applyMetalProbe(allocator: Allocator, profile: *DeviceProfile, minfo: QdMetalInfo) !void {
    profile.source = .metal;
    defer profile.source = .host;
    profile.provenance.unified_memory = .metal;
    const metal_name = std.mem.trim(u8, std.mem.sliceTo(&minfo.name, 0), " \t\r\n");
    if (metal_name.len > 0) {
        try profile.setChip(allocator, metal_name);
        const tier = SkuTier.inferFromChip(metal_name);
        if (tier != .unknown) {
            profile.sku_tier = tier;
            profile.provenance.sku_tier = .derived;
        }
    }
    profile.unified_memory = minfo.has_unified_memory != 0;
    profile.is_virtual = minfo.is_virtual != 0;
    profile.provenance.is_virtual = .derived;
    if (minfo.max_buffer_length > 0) {
        profile.max_buffer_bytes = minfo.max_buffer_length;
        profile.provenance.max_buffer_bytes = .metal;
    }
    if (minfo.recommended_working_set_size > 0) {
        profile.recommended_working_set_bytes = minfo.recommended_working_set_size;
        profile.provenance.recommended_working_set_bytes = .metal;
    }
    if (minfo.max_threadgroup_memory_length > 0) {
        profile.shared_mem_per_block_bytes = minfo.max_threadgroup_memory_length;
        profile.provenance.shared_mem_per_block_bytes = .metal;
        profile.provenance.shared_mem_kb = .metal;
        profile.shared_mem_kb = minfo.max_threadgroup_memory_length / 1024;
    }
    if (minfo.max_threads_per_threadgroup > 0) {
        profile.provenance.max_threads_per_group = .metal;
        profile.max_threads_per_group = minfo.max_threads_per_threadgroup;
    }
    const wave = if (minfo.wave_size > 0) minfo.wave_size else 32;
    profile.wave_size = wave;
    profile.provenance.wave_size = .derived;

    if (minfo.registry_id != 0) {
        const jk = try std.fmt.allocPrint(allocator, "metal:0x{x}", .{minfo.registry_id});
        defer allocator.free(jk);
        try profile.setDeviceJoinKey(allocator, jk);
    }

    const metal_arch = std.mem.trim(u8, std.mem.sliceTo(&minfo.architecture, 0), " \t\r\n");
    if (metal_arch.len > 0) {
        try profile.setGpuArch(allocator, metal_arch);
        profile.provenance.gpu_arch = .metal;
    }

    if (minfo.apple_family >= 7) {
        profile.vendor = .apple;
        profile.provenance.vendor = .metal;
        const fam = try std.fmt.allocPrint(allocator, "apple{d}", .{minfo.apple_family});
        defer allocator.free(fam);
        try profile.setGpuFamily(allocator, fam);
        if (profile.gpu_arch.len == 0) {
            const arch_s = deriveAppleGpuArch(metal_name, minfo.apple_family, profile.sku_tier);
            if (arch_s.len > 0) {
                try profile.setGpuArch(allocator, arch_s);
                profile.provenance.gpu_arch = .derived;
            }
        }
    }
    if (minfo.language_version > 0) {
        profile.api_version = minfo.language_version;
        profile.provenance.api_version = .metal;
        const major = minfo.language_version >> 16;
        const minor = minfo.language_version & 0xffff;
        const drv = try std.fmt.allocPrint(allocator, "Metal {d}.{d}", .{ major, minor });
        defer allocator.free(drv);
        try profile.setDriverVersion(allocator, drv);
        profile.provenance.driver_version = .derived;
        const ct = try std.fmt.allocPrint(allocator, "msl{d}.{d}", .{ major, minor });
        defer allocator.free(ct);
        try profile.setCompileTarget(allocator, ct);
        profile.provenance.compile_target = .derived;
    }
    try profile.addEndpoint(allocator, "metal");
    if (minfo.supports_metal4 != 0 and profile.apiMajor() >= 4) {
        try profile.addEndpoint(allocator, "metal4");
        try profile.addFeature(allocator, "metal4");
    }
    // #296 D09 invariant (Rule B): NAX requires BOTH Metal 4 AND Apple10+ (never Apple9 / M3 / M4).
    if (minfo.supports_nax != 0 and minfo.supports_metal4 != 0 and minfo.apple_family >= 10 and profile.apiMajor() >= 4) {
        try profile.addFeature(allocator, "nax_int8");
        try profile.addFeature(allocator, "nax_bf16");
    }
    if (minfo.supports_bfloat != 0) {
        try profile.addFeature(allocator, "bf16");
    }
    if (!profile.unified_memory and minfo.recommended_working_set_size > 0) {
        profile.provenance.vram_gb = .metal;
        profile.vram_gb = devmatch.bytesToMemoryGb(minfo.recommended_working_set_size);
    }
}

/// Enriches a macOS-probed profile from the built-in catalog restricted strictly to `profile.vendor`.
pub fn enrichMacOsFromCatalog(allocator: Allocator, profile: *DeviceProfile) !void {
    if (lookupCatalogByChipForVendor(profile.chip, profile.vendor)) |entry| {
        try applyCatalogEntry(allocator, profile, entry);
    } else if (profile.vendor == .apple) {
        try profile.addEndpoint(allocator, "metal");
    }
}

fn probeMacOs(allocator: Allocator, profile: *DeviceProfile, options: ProbeOptions) !void {
    if (builtin.os.tag != .macos) return;

    if (sysctlStringAlloc(allocator, "machdep.cpu.brand_string")) |brand| {
        defer allocator.free(brand);
        if (brand.len > 0) {
            try profile.setChip(allocator, brand);
            const tier = SkuTier.inferFromChip(brand);
            if (tier != .unknown) {
                profile.sku_tier = tier;
                profile.provenance.sku_tier = .derived;
            }
        }
    }
    profile.page_size = @intCast(std.heap.pageSize());
    profile.provenance.page_size = .host;
    if (sysctlU32("hw.ncpu")) |ncpu| {
        profile.cpu_cores = ncpu;
    }
    if (profile.arch == .arm64) {
        if (sysctlU64("hw.memsize")) |mem_bytes| {
            profile.vram_gb = devmatch.bytesToMemoryGb(mem_bytes);
        }
    }
    if (sysctlStringAlloc(allocator, "kern.osproductversion")) |os_ver| {
        defer allocator.free(os_ver);
        if (os_ver.len > 0) try profile.setOsVersion(allocator, os_ver);
    }

    if (profile.arch == .arm64 or containsIgnoreCase(profile.chip, "Apple")) {
        profile.vendor = .apple;
        profile.unified_memory = true;
        profile.provenance.unified_memory = .derived;
    }

    // Optional live Metal GPU probe (skipped in headless unit tests or when QUICKDEVICE_NO_METAL=1).
    if (options.query_metal and !envFlagEnabled("QUICKDEVICE_NO_METAL")) {
        var minfo: QdMetalInfo = std.mem.zeroes(QdMetalInfo);
        if (macos_ffi.qd_metal_probe(&minfo) == 0) {
            try applyMetalProbe(allocator, profile, minfo);
        }
    }

    try enrichMacOsFromCatalog(allocator, profile);

    try profile.addEndpoint(allocator, "cpu");
}

// ── Linux Pure Parsers (exported for cross-platform unit testing!) ───────────

pub const CpuInfoParsed = struct {
    cpu_cores: u32 = 0,
    model_name: []const u8 = "",
};

/// Parses `/proc/cpuinfo` text for logical CPU count and `model name` (with ARM64
/// `Model`/`Hardware` fallback when `model name` is absent; borrowed slice into `text`).
pub fn parseProcCpuinfo(text: []const u8) CpuInfoParsed {
    var result: CpuInfoParsed = .{};
    var fallback_model: []const u8 = "";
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
        } else if (fallback_model.len == 0 and (std.mem.startsWith(u8, trimmed, "Model") or std.mem.startsWith(u8, trimmed, "Hardware"))) {
            if (std.mem.indexOfScalar(u8, trimmed, ':')) |cidx| {
                fallback_model = std.mem.trim(u8, trimmed[cidx + 1 ..], " \t\r");
            }
        }
    }
    if (result.model_name.len == 0) result.model_name = fallback_model;
    return result;
}

/// Parses `MemTotal:` from `/proc/meminfo` and returns total RAM in bytes.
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
    cpu_cores_count: u32 = 0,
    drm_render_minor: u32 = 0,
    domain: u32 = 0,
    location_id: u32 = 0,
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

    pub fn isApu(self: KfdNodeProps) bool {
        return self.cpu_cores_count > 0 or self.gfx_target_version == 110501;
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

        if (std.mem.eql(u8, key, "cpu_cores_count")) {
            out.cpu_cores_count = val;
        } else if (std.mem.eql(u8, key, "drm_render_minor")) {
            out.drm_render_minor = val;
        } else if (std.mem.eql(u8, key, "domain")) {
            out.domain = val;
        } else if (std.mem.eql(u8, key, "location_id")) {
            out.location_id = val;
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

/// Applies a parsed KFD node to `profile` (pure testable helper covering RDNA 4 `gfx12*`,
/// Strix Halo RDNA 3.5 `gfx1151` unified-memory APU, and CDNA `gfx9*`).
pub fn applyKfdNode(
    allocator: Allocator,
    profile: *DeviceProfile,
    kfd: KfdNodeProps,
    host_ram_bytes: u64,
) !void {
    const prior = profile.source;
    profile.source = .kfd;
    defer profile.source = prior;

    profile.vendor = .amd;
    profile.provenance.vendor = .kfd;

    const fam = try gfxTargetVersionToFamilyAlloc(allocator, kfd.gfx_target_version);
    defer allocator.free(fam);
    try profile.setGpuFamily(allocator, fam);
    try profile.setCompileTarget(allocator, fam);

    const cus = kfd.computeUnits();
    if (cus > 0) {
        profile.gpu_cores = cus;
        profile.provenance.gpu_cores = .kfd;
    }
    if (kfd.lds_size_in_kb > 0) {
        profile.shared_mem_kb = kfd.lds_size_in_kb;
        profile.provenance.shared_mem_kb = .kfd;
        profile.shared_mem_per_block_bytes = kfd.lds_size_in_kb * 1024;
        profile.provenance.shared_mem_per_block_bytes = .kfd;
    }
    const wave: u32 = if (kfd.wave_front_size > 0)
        kfd.wave_front_size
    else if (std.mem.startsWith(u8, fam, "gfx9"))
        64
    else
        32;
    profile.wave_size = wave;
    profile.provenance.wave_size = if (kfd.wave_front_size > 0) .kfd else .derived;

    profile.max_threads_per_group = 1024;
    profile.provenance.max_threads_per_group = .derived;

    if (kfd.isApu()) {
        profile.unified_memory = true;
        profile.provenance.unified_memory = .kfd;
        if (host_ram_bytes > 0) {
            profile.max_buffer_bytes = host_ram_bytes;
            profile.provenance.max_buffer_bytes = .host;
            profile.recommended_working_set_bytes = host_ram_bytes - (host_ram_bytes / 8);
            profile.provenance.recommended_working_set_bytes = .derived;
            profile.vram_gb = devmatch.bytesToMemoryGb(host_ram_bytes);
            profile.provenance.vram_gb = .host;
        }
    }

    if (std.mem.startsWith(u8, fam, "gfx12")) {
        try profile.addEndpoint(allocator, "rdna4");
        try profile.addFeature(allocator, "rdna4");
        try profile.addFeature(allocator, "wmma_bf16");
        try profile.addFeature(allocator, "wmma_fp8");
        try profile.addFeature(allocator, "wave32");
    } else if (kfd.gfx_target_version == 110501) {
        try profile.addFeature(allocator, "rdna35");
        try profile.addFeature(allocator, "wmma_bf16");
        try profile.addFeature(allocator, "bf16");
        try profile.addFeature(allocator, "fp16");
        try profile.addFeature(allocator, "int8");
        try profile.addFeature(allocator, "wave32");
    }
    try profile.addEndpoint(allocator, "hip");

    if (profile.device_join_key.len == 0) {
        if (kfd.location_id != 0) {
            const bus: u32 = (kfd.location_id >> 8) & 0xff;
            const dev: u32 = (kfd.location_id >> 3) & 0x1f;
            const func: u32 = kfd.location_id & 0x7;
            const jk = try std.fmt.allocPrint(allocator, "pci:{x:0>4}:{x:0>2}:{x:0>2}.{d}", .{ kfd.domain, bus, dev, func });
            defer allocator.free(jk);
            try profile.setDeviceJoinKey(allocator, jk);
        } else if (kfd.drm_render_minor != 0) {
            const jk = try std.fmt.allocPrint(allocator, "drm_render:{d}", .{kfd.drm_render_minor});
            defer allocator.free(jk);
            try profile.setDeviceJoinKey(allocator, jk);
        }
    }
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

pub const SysfsReaderFn = *const fn (allocator: Allocator, path: []const u8) ?[]u8;

fn defaultSysfsReader(allocator: Allocator, path: []const u8) ?[]u8 {
    return readFileAllocPosix(allocator, path, 64) catch null;
}

/// Pure, testable PCI-only catalog enrichment for a live CUDA-probed profile.
/// Reads `/sys/bus/pci/devices/<bus>/{vendor,device}` via `reader` and matches ONLY
/// NVIDIA entries by exact PCI vendor:device (never marketing-name substrings).
pub fn enrichCudaFromSysfs(allocator: Allocator, profile: *DeviceProfile, reader: SysfsReaderFn) !bool {
    switch (prof.parseJoinKey(profile.device_join_key)) {
        .pci_bus_id => |bus_id| {
            const vpath = try std.fmt.allocPrint(allocator, "/sys/bus/pci/devices/{s}/vendor", .{bus_id});
            defer allocator.free(vpath);
            const dpath = try std.fmt.allocPrint(allocator, "/sys/bus/pci/devices/{s}/device", .{bus_id});
            defer allocator.free(dpath);
            const vtxt = reader(allocator, vpath) orelse return false;
            defer allocator.free(vtxt);
            const dtxt = reader(allocator, dpath) orelse return false;
            defer allocator.free(dtxt);
            const vid = parseHexU16(vtxt) orelse return false;
            const did = parseHexU16(dtxt) orelse return false;
            if (lookupCatalogByPciForVendor(vid, did, .nvidia)) |entry| {
                try applyCatalogEntry(allocator, profile, entry);
                return true;
            }
            return false;
        },
        else => return false,
    }
}

fn probeLinux(allocator: Allocator, profile: *DeviceProfile, options: ProbeOptions) !void {
    if (builtin.os.tag != .linux) return;

    profile.page_size = @intCast(std.heap.pageSize());
    profile.provenance.page_size = .host;

    var host_ram_bytes: u64 = 0;
    if (readFileAllocPosix(allocator, "/proc/meminfo", 256 * 1024)) |mem_txt| {
        defer allocator.free(mem_txt);
        host_ram_bytes = parseProcMeminfoBytes(mem_txt);
    } else |_| {}

    if (readFileAllocPosix(allocator, "/proc/cpuinfo", 2 * 1024 * 1024)) |cpu_txt| {
        defer allocator.free(cpu_txt);
        const parsed = parseProcCpuinfo(cpu_txt);
        profile.cpu_cores = parsed.cpu_cores;
        if (parsed.model_name.len > 0) {
            try profile.setChip(allocator, parsed.model_name);
        }
    } else |_| {}

    if (readFileAllocPosix(allocator, "/proc/sys/kernel/osrelease", 4096)) |osrel| {
        defer allocator.free(osrel);
        const clean = std.mem.trim(u8, osrel, " \t\r\n");
        if (clean.len > 0) try profile.setOsVersion(allocator, clean);
    } else |_| {}

    var card_index: u32 = std.math.maxInt(u32);
    var pci_vendor: u16 = 0;
    var pci_device: u16 = 0;
    var drm_vram_bytes: u64 = 0;
    var drm_vram_gb: u32 = 0;

    // 1. Scan `/sys/class/drm/card*` for discrete/integrated GPUs.
    if (std.c.opendir("/sys/class/drm")) |drm_dir| {
        defer _ = std.c.closedir(drm_dir);
        while (std.c.readdir(drm_dir)) |ent| {
            const ename = std.mem.sliceTo(&ent.name, 0);
            if (!std.mem.startsWith(u8, ename, "card")) continue;
            // Skip connector entries like `card0-DP-1`.
            if (std.mem.indexOfScalar(u8, ename, '-') != null) continue;

            const vpath = try std.fmt.allocPrint(allocator, "/sys/class/drm/{s}/device/vendor", .{ename});
            defer allocator.free(vpath);
            const vtxt = readFileAllocPosix(allocator, vpath, 64) catch continue;
            defer allocator.free(vtxt);
            const vid = parseHexU16(vtxt) orelse continue;

            const dpath = try std.fmt.allocPrint(allocator, "/sys/class/drm/{s}/device/device", .{ename});
            defer allocator.free(dpath);
            var did: u16 = 0;
            if (readFileAllocPosix(allocator, dpath, 64)) |dtxt| {
                defer allocator.free(dtxt);
                did = parseHexU16(dtxt) orelse 0;
            } else |_| {}

            // Prefer AMD (0x1002) or NVIDIA (0x10de) discrete GPUs over Intel iGPU if multiple cards exist.
            const index = std.fmt.parseInt(u32, ename[4..], 10) catch continue;
            if (vid != 0 and preferCard(vid, index, pci_vendor, card_index)) {
                card_index = index;
                drm_vram_bytes = 0;
                drm_vram_gb = 0;
                pci_vendor = vid;
                pci_device = did;

                const vrampath = try std.fmt.allocPrint(allocator, "/sys/class/drm/{s}/device/mem_info_vram_total", .{ename});
                defer allocator.free(vrampath);
                if (readFileAllocPosix(allocator, vrampath, 64)) |vrtxt| {
                    defer allocator.free(vrtxt);
                    const vr_clean = std.mem.trim(u8, vrtxt, " \t\r\n");
                    if (std.fmt.parseInt(u64, vr_clean, 10)) |vbytes| {
                        drm_vram_bytes = vbytes;
                        drm_vram_gb = devmatch.bytesToMemoryGb(vbytes);
                    } else |_| {}
                } else |_| {}
            }
        }
    }

    // 2. Scan AMD KFD topology (`/sys/class/kfd/kfd/topology/nodes/*/properties`) for RDNA / HIP GPUs.
    var kfd_candidates: std.ArrayListUnmanaged(KfdNodeCandidate) = .empty;
    defer kfd_candidates.deinit(allocator);
    if (std.c.opendir("/sys/class/kfd/kfd/topology/nodes")) |kfd_dir| {
        defer _ = std.c.closedir(kfd_dir);
        while (std.c.readdir(kfd_dir)) |ent| {
            const ename = std.mem.sliceTo(&ent.name, 0);
            if (std.mem.eql(u8, ename, ".") or std.mem.eql(u8, ename, "..")) continue;
            const index = std.fmt.parseInt(u32, ename, 10) catch continue;
            const ppath = try std.fmt.allocPrint(allocator, "/sys/class/kfd/kfd/topology/nodes/{s}/properties", .{ename});
            defer allocator.free(ppath);
            const ptxt = readFileAllocPosix(allocator, ppath, 64 * 1024) catch continue;
            defer allocator.free(ptxt);
            const kfd = parseKfdProperties(ptxt);
            if (kfd.gfx_target_version == 0) continue;
            if (pci_vendor != 0 and pci_vendor != 0x1002) continue;
            if (pci_vendor == 0x1002 and kfd.drm_render_minor != 0) {
                const render = try std.fmt.allocPrintSentinel(allocator, "/sys/class/drm/card{d}/device/drm/renderD{d}", .{ card_index, kfd.drm_render_minor }, 0);
                defer allocator.free(render);
                const dir = std.c.opendir(render) orelse continue;
                _ = std.c.closedir(dir);
            } else if (pci_vendor != 0) continue;
            try kfd_candidates.append(allocator, .{ .node_index = index, .props = kfd });
        }
    }
    if (pickKfdNode(kfd_candidates.items)) |best| {
        try applyKfdNode(allocator, profile, best.props, host_ram_bytes);
    }

    // 3. Lazy live CUDA driver probe (queries driver attributes directly, incl. GB10 arm64 without DRM).
    var cuda_probed = false;
    if (options.query_cuda and !envFlagEnabled("QUICKDEVICE_NO_CUDA") and profile.vendor != .amd) {
        cuda_probed = try cuda_probe.probeLive(allocator, profile, host_ram_bytes);
    }

    // 4. Apply exact PCI vendor:device catalog enrichment without clobbering live-probed facts.
    // Never look up live CUDA/AMD hardware by marketing-name substring or gfx family fallback.
    if (cuda_probed) {
        _ = try enrichCudaFromSysfs(allocator, profile, &defaultSysfsReader);
    } else if (pci_vendor == 0x1002 or profile.vendor == .amd) {
        profile.vendor = .amd;
        if (!profile.unified_memory and drm_vram_gb > 0) {
            profile.vram_gb = drm_vram_gb;
            if (drm_vram_bytes > 0 and profile.max_buffer_bytes == 0) {
                profile.max_buffer_bytes = drm_vram_bytes;
                profile.provenance.max_buffer_bytes = .host;
                profile.recommended_working_set_bytes = drm_vram_bytes - (drm_vram_bytes / 8);
                profile.provenance.recommended_working_set_bytes = .derived;
            }
        }
        if (lookupCatalogByPciForVendor(pci_vendor, pci_device, .amd)) |entry| {
            try applyCatalogEntry(allocator, profile, entry);
        } else {
            try profile.addEndpoint(allocator, "hip");
        }
    } else if (pci_vendor == 0x10de) {
        profile.vendor = .nvidia;
        if (readFileAllocPosix(allocator, "/proc/driver/nvidia/version", 4096)) |nv_ver| {
            defer allocator.free(nv_ver);
            const first_line = std.mem.sliceTo(nv_ver, '\n');
            const clean = std.mem.trim(u8, first_line, " \t\r");
            if (clean.len > 0) try profile.setDriverVersion(allocator, clean);
        } else |_| {}
        if (lookupCatalogByPciForVendor(pci_vendor, pci_device, .nvidia)) |entry| {
            try applyCatalogEntry(allocator, profile, entry);
        } else {
            try profile.addEndpoint(allocator, "cuda");
            try profile.addFeature(allocator, "bf16");
            try profile.addFeature(allocator, "fp16");
            try profile.addFeature(allocator, "int8");
        }
    } else if (pci_vendor == 0x8086) {
        profile.vendor = .intel;
    }

    try profile.addEndpoint(allocator, "cpu");
}

// ── Overlay Discovery & Unified `probeHost` Entry Point ──────────────────────

pub fn loadOverlayFileIfExists(allocator: Allocator, path: []const u8) !?yaml.ProfileOverlay {
    const raw = readFileAllocPosix(allocator, path, 1024 * 1024) catch |err| switch (err) {
        error.FileNotFound => return null,
        else => return err,
    };
    defer allocator.free(raw);
    const ov = try yaml.parseOverlayYaml(allocator, raw);
    return ov;
}

fn applyOverlayPathIfExists(allocator: Allocator, profile: *DeviceProfile, path: []const u8, source: prof.Origin) !void {
    const ov_opt = try loadOverlayFileIfExists(allocator, path);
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
    prof.clearLastError();
    var profile: DeviceProfile = .{
        .schema_version = prof.CURRENT_SCHEMA_VERSION,
        .source = .host,
        .arch = Arch.fromBuiltin(),
        .os = Os.fromBuiltin(),
    };
    errdefer profile.deinit(allocator);

    switch (builtin.os.tag) {
        .macos => try probeMacOs(allocator, &profile, options),
        .linux => try probeLinux(allocator, &profile, options),
        else => {
            profile.page_size = @intCast(std.heap.pageSize());
            profile.provenance.page_size = .host;
            try profile.addEndpoint(allocator, "cpu");
        },
    }

    // Stamp host-detected scalar provenances BEFORE running plugin hooks so hooks cannot
    // overwrite hardware-detected fields (Finding 2).
    inline for (.{ "vendor", "arch", "os" }) |field| {
        if (@field(profile, field) != .unknown and @field(profile.provenance, field) == .missing)
            @field(profile.provenance, field) = .host;
    }
    inline for (.{ "cpu_cores", "gpu_cores", "vram_gb", "shared_mem_kb", "max_threads_per_group" }) |field| {
        if (@field(profile, field) != 0 and @field(profile.provenance, field) == .missing)
            @field(profile.provenance, field) = .host;
    }

    if (options.run_probe_hooks) {
        try runRegisteredProbeHooks(allocator, &profile);
    }

    // Compute/recompute normalized identity after hardware probes and plugin hooks finish.
    try profile.normalizeIdentity(allocator);
    if (profile.device_id.len == 0) {
        profile.source = .derived;
        try profile.setDeviceId(allocator, "unknown");
    }
    profile.source = .missing;
    if (options.load_overlays) {
        if (std.c.getenv("HOME")) |home_c| {
            const home = std.mem.span(home_c);
            if (home.len > 0) {
                const user_path = try std.fmt.allocPrint(allocator, "{s}/.quickdevice/device.yaml", .{home});
                defer allocator.free(user_path);
                try applyOverlayPathIfExists(allocator, &profile, user_path, .user);
            }
        }
        try applyOverlayPathIfExists(allocator, &profile, "quickdevice.yaml", .project);

        if (std.c.getenv("QUICKDEVICE_FILE")) |env_path_c| {
            const env_path = std.mem.trim(u8, std.mem.span(env_path_c), " \t\r\n");
            if (env_path.len > 0) {
                try applyOverlayPathIfExists(allocator, &profile, env_path, .environment);
            }
        }
    }

    if (options.explicit_overlay_path) |exp_path| {
        try applyOverlayPathIfExists(allocator, &profile, exp_path, .explicit);
    }

    prof.clearLastError();
    return profile;
}
