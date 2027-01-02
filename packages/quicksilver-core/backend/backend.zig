//! Quicksilver Multi-Backend Hardware Abstraction Layer (HAL).
//!
//! Keeps all high-level Quicksilver primitives (`Context`, `Stream`, `Buffer`, `Arena`, `Tensor`,
//! `Event`, `Encoder`, `ReplayGraph`, `ops`, `weights`, `scheduler`) 100% backend-agnostic so
//! the same LLM engine code runs across:
//!   - Apple Metal 3.2 / 4.0 (NAX / MetalPerformancePrimitives) on macOS / Apple Silicon
//!   - NVIDIA CUDA (NVRTC / Tensor Cores / CUDA Graphs) on Linux & Windows (future / pluggable)
//!   - AMD ROCm / HIP (hipRTC / MFMA / HIP Graphs) on Linux & MI300X / ROCm hosts (future / pluggable)
//!   - Direct AMD RDNA 4 (GFX12: `gfx1200`/`gfx1201`, `/dev/kfd` HSA-AQL + HSACO, Wave32 WMMA v2)

const std = @import("std");
const builtin = @import("builtin");
const raw_enc = @import("raw_encoder_vtable");
pub const catalog = @import("backend_catalog");
pub const math_mode = @import("math_mode");
pub const quickdevice = @import("quickdevice");
const qs_config = @import("../config.zig");
const capability = @import("capability");
const types = @import("../types.zig");
const Error = types.Error;
const MathMode = types.MathMode;

pub const BackendKind = enum(u8) {
    metal = 0,
    cuda = 1,
    hip = 2,
    rdna4_hsa = 3, // Direct AMD RDNA 4 (GFX12: gfx1200/gfx1201) over /dev/kfd HSA AQL queues + HSACO

    pub fn toCatalogKind(self: BackendKind) catalog.Kind {
        return switch (self) {
            .metal => .metal,
            .cuda => .cuda,
            .hip => .hip,
            .rdna4_hsa => .rdna4_hsa,
        };
    }

    pub fn fromCatalogKind(k: catalog.Kind) BackendKind {
        return switch (k) {
            .metal => .metal,
            .cuda => .cuda,
            .hip => .hip,
            .rdna4_hsa => .rdna4_hsa,
        };
    }

    pub fn endpointName(self: BackendKind) []const u8 {
        return catalog.byKind(self.toCatalogKind()).shorthand;
    }

    /// Parse a canonical backend endpoint name (`"metal"`, `"cuda"`, `"hip"`, `"rdna4"`, `"rdna4_hsa"`).
    /// Explicitly rejects generic `"rdna"` and older `"rdna3"`.
    pub fn fromEndpointName(name: []const u8) ?BackendKind {
        if (catalog.byShorthand(name)) |entry| return fromCatalogKind(entry.kind);
        if (std.mem.eql(u8, name, "rdna4_hsa")) return .rdna4_hsa;
        return null;
    }
};

pub const MatrixAccel = enum(u8) {
    none = 0,
    apple_simdgroup = 1,
    apple_nax = 2, // Apple M5 (Apple10) Metal 4.0 MPP matmul2d
    nvidia_wmma = 3, // NVIDIA Tensor Cores (WMMA / MMA / WGMMA)
    amd_rdna4_wmma = 4, // AMD RDNA 4 (GFX12) Wave32 WMMA v2 (FP8/BF16/FP16/INT8)
    amd_mfma = 5, // AMD CDNA (MI300X) Wave64 MFMA
};

pub const MemoryDomain = enum(u8) {
    /// Unified CPU+GPU shared memory (Apple Silicon, Grace Hopper, AMD Strix Halo APU). Zero copy!
    unified_shared = 0,
    /// Discrete GPU VRAM (NVIDIA RTX/H100/B200, AMD MI300X). Requires copyH2D / copyD2H.
    device_local = 1,
    /// Page-locked host staging memory for async DMA transfers.
    host_pinned = 2,
};

pub const KernelLanguage = enum(u8) {
    msl = 0,
    cuda_c = 1,
    ptx = 2,
    hip_c = 3,
    hsaco = 4,
    metallib = 5,
    /// CUDA ELF for one GPU architecture, as `nvcc -cubin` writes it.
    cubin = 6,

    pub fn isPrebuilt(self: KernelLanguage) bool {
        return switch (self) {
            .ptx, .hsaco, .metallib, .cubin => true,
            .msl, .cuda_c, .hip_c => false,
        };
    }
};

/// Multi-target kernel bundle allowing a single high-level op to ship native shader/kernel
/// implementations for Apple Metal, NVIDIA CUDA, and AMD ROCm/HIP/RDNA 4 side by side.
pub const KernelBundle = struct {
    fn_name_z: [:0]const u8,
    msl_source: ?[]const u8 = null,
    metallib_binary: ?[]const u8 = null,
    cuda_source: ?[]const u8 = null,
    ptx_source: ?[]const u8 = null,
    cubin_binary: ?[]const u8 = null,
    hip_source: ?[]const u8 = null,
    hsaco_binary: ?[]const u8 = null,
    math_mode: MathMode = .fast,

    pub fn sourceFor(self: KernelBundle, kind: BackendKind) ?struct { lang: KernelLanguage, src: []const u8 } {
        return switch (kind) {
            .metal => if (self.metallib_binary) |b| .{ .lang = .metallib, .src = b } else if (self.msl_source) |s| .{ .lang = .msl, .src = s } else null,
            .cuda => if (self.cubin_binary) |b| .{ .lang = .cubin, .src = b } else if (self.ptx_source) |p| .{ .lang = .ptx, .src = p } else if (self.cuda_source) |s| .{ .lang = .cuda_c, .src = s } else null,
            .hip => if (self.hip_source) |s| .{ .lang = .hip_c, .src = s } else null,
            .rdna4_hsa => if (self.hsaco_binary) |b| .{ .lang = .hsaco, .src = b } else if (self.hip_source) |s| .{ .lang = .hip_c, .src = s } else null,
        };
    }

    /// Fail loudly at preflight when a target backend has no loadable artifact, has an empty payload,
    /// requests a Metal-only mode (`.mlx_safe`/`.mlx_stock`) on a non-Metal backend, or requests a
    /// non-`.fast` mode on a prebuilt binary (math mode is `unknown` until verified precision lands).
    pub fn preflight(self: KernelBundle, kind: BackendKind) Error!void {
        const entry = self.sourceFor(kind) orelse return Error.UnsupportedOperation;
        if (entry.src.len == 0) return Error.PipelineCompileFailed;
        if (self.math_mode.isMetalOnly() and kind != .metal) return Error.UnsupportedOperation;
        if (entry.lang.isPrebuilt() and self.math_mode.forbidsPrebuilt()) return Error.PipelineCompileFailed;
    }
};

pub const DeviceInfo = struct {
    backend: BackendKind = .metal,
    name_buf: [128]u8 = @splat(0),
    name_len: usize = 0,
    arch_name_buf: [64]u8 = @splat(0),
    arch_name_len: usize = 0,
    pci_bus_id_buf: [32]u8 = @splat(0),
    pci_bus_id_len: usize = 0,
    max_buffer_bytes: u64 = 0,
    recommended_working_set_bytes: u64 = 0,
    memory_size_bytes: u64 = 0,
    /// Optional static chip SLC exclusive budget (bytes; `0` = unset), populated once from
    /// `quickdevice`'s resolved `DeviceProfile.slc_exclusive_bytes` (#483 Rev 2.8 §4.4).
    slc_exclusive_bytes: u64 = 0,
    shared_mem_per_block_bytes: u32 = 0,
    max_threads_per_block: u32 = 0,
    warp_size: u32 = 0,
    api_version: u32 = 0,
    resource_limit: u32 = 0,
    gpu_core_count: u32 = 0,
    has_unified_memory: bool = false,
    matrix_accel: MatrixAccel = .none,
    /// Raw Metal hardware and host OS observation (populated for Metal backends; zeroed for non-Metal).
    observation: capability.QdObservation = .{},

    /// Single-owner pure derivation of Metal `DeviceInfo` from a `QdObservation` via `capability.zig`.
    /// Shared by both the built-in Metal backend (`metal.zig`) and host-side Metal plugin derivation (`registry.zig`).
    /// Note (#306 P1-2): capacity fields (`max_buffer_bytes`, `recommended_working_set_bytes`) remain 0 here
    /// and are populated from the joined `quickdevice.DeviceProfile` during `Device.initWithVTable`.
    pub fn fromMetalObservation(obs: capability.QdObservation) DeviceInfo {
        var info: DeviceInfo = .{
            .backend = .metal,
            .memory_size_bytes = obs.memory_size_bytes,
            .shared_mem_per_block_bytes = obs.max_threadgroup_memory_length,
            .max_threads_per_block = obs.max_threads_per_threadgroup,
            .warp_size = 32,
            .api_version = capability.metalLanguageVersion(obs),
            .resource_limit = capability.resourceLimit(obs),
            .gpu_core_count = obs.gpu_cores,
            .has_unified_memory = obs.has_unified_memory != 0,
            .matrix_accel = if (capability.naxEligible(obs)) .apple_nax else .apple_simdgroup,
            .observation = obs,
        };
        const span = obs.nameSlice();
        const n = @min(span.len, info.name_buf.len);
        @memcpy(info.name_buf[0..n], span[0..n]);
        info.name_len = n;
        const arch_span = obs.archNameSlice();
        const an = @min(arch_span.len, info.arch_name_buf.len);
        @memcpy(info.arch_name_buf[0..an], arch_span[0..an]);
        info.arch_name_len = an;
        return info;
    }

    pub fn name(self: *const DeviceInfo) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn archName(self: *const DeviceInfo) []const u8 {
        return self.arch_name_buf[0..self.arch_name_len];
    }

    pub fn pciBusId(self: *const DeviceInfo) []const u8 {
        return self.pci_bus_id_buf[0..self.pci_bus_id_len];
    }

    pub fn apiMajor(self: DeviceInfo) u16 {
        return @intCast(self.api_version >> 16);
    }

    pub fn apiMinor(self: DeviceInfo) u16 {
        return @intCast(self.api_version & 0xffff);
    }

    pub fn supportsNax(self: DeviceInfo) bool {
        return self.matrix_accel == .apple_nax;
    }

    /// Single-owner Apple Silicon SKU tier classifier delegating strictly to `capability.skuTier`.
    pub fn skuTier(self: DeviceInfo) capability.SkuTier {
        var obs = self.observation;
        if (obs.nameSlice().len == 0 and self.name_len > 0) {
            obs.setName(self.name());
        }
        return capability.skuTier(obs);
    }

    /// Reported GPU core count, or the full SKU tier fallback when the backend does not report one
    /// (matches MLX `metal::gpu_core_count()` for split-K sizing).
    pub fn gpuCoreCount(self: DeviceInfo) u32 {
        if (self.gpu_core_count != 0) return self.gpu_core_count;
        return switch (self.skuTier()) {
            .ultra => 80,
            .max => 40,
            .pro => 20,
            .base => 10,
        };
    }

    /// Single-owner Apple Silicon Mac chip family (`"M1"`..`"M5"`) delegating strictly to
    /// `capability.appleChipFamily`. Returns `null` on non-Metal backends.
    pub fn appleChipFamily(self: DeviceInfo) ?[]const u8 {
        if (self.backend != .metal) return null;
        return capability.appleChipFamily(self.observation);
    }

    /// Single-owner Apple GPU architecture generation delegating strictly to
    /// `capability.archGen`. Returns `0` when absent/malformed or on non-Metal backends.
    pub fn gpuArchGen(self: DeviceInfo) u32 {
        if (self.backend != .metal) return 0;
        var obs = self.observation;
        if (obs.archNameSlice().len == 0 and self.arch_name_len > 0) {
            obs.setArchName(self.archName());
        }
        return capability.archGen(obs);
    }

    /// Single-owner Apple GPU architecture suffix (`'d'` Ultra, `'s'` Max, `'c'` Pro, `'g'`/`'p'` Base/Phone)
    /// delegating strictly to `capability.archSuffix`. Returns `0` when absent.
    pub fn archSuffix(self: DeviceInfo) u8 {
        if (self.backend != .metal) return 0;
        var obs = self.observation;
        if (obs.archNameSlice().len == 0 and self.arch_name_len > 0) {
            obs.setArchName(self.archName());
        }
        return capability.archSuffix(obs);
    }
};

pub const CompiledKernel = struct {
    raw: *anyopaque,
    max_threads_per_block: u32,
    warp_size: u32,
    /// Static threadgroup/shared memory length in bytes reported by the backend PSO,
    /// or `null` when unavailable (e.g. backends or C ABI v2 plugins that do not report it).
    /// Callers enforcing an SRAM ceiling MUST treat `null` as fail-closed.
    static_tg_memory_bytes: ?u32,
    /// Bitmask of buffer binding slots (`0..30`) with write access (`MTLBindingAccessReadWrite`
    /// or `MTLBindingAccessWriteOnly`) reported by backend reflection (`#875`), or `null` when
    /// reflection is unavailable (non-Metal backends / unreflected plugins).
    written_slots: ?u32 = null,
};

pub const FnConstantKind = enum(u8) {
    bool = 0,
    int32 = 1,
    uint32 = 2,
};

/// One Metal function-constant value (`[[function_constant(index)]]`). A bool holds 0 or 1.
pub const FnConstant = extern struct {
    index: u16,
    kind: FnConstantKind,
    _pad: u8 = 0,
    value: u32,
};

/// One entry in an AOT precompiled library manifest mapping `(source_sha256, lang_ver, math_mode)`
/// to a shared precompiled library archive (e.g. one `.metallib` per model/QPK package).
pub const PrecompiledEntry = extern struct {
    source_sha256: [32]u8,
    lang_ver: u32,
    math_mode: i32,

    pub fn init(source_sha256: [32]u8, lang_ver: u32, mode: MathMode) PrecompiledEntry {
        return .{
            .source_sha256 = source_sha256,
            .lang_ver = lang_ver,
            .math_mode = @backingInt(mode),
        };
    }
};

/// Function-constant values for one pipeline, kept sorted by index with no duplicates, so equal
/// sets have equal bytes. The empty set compiles exactly as `kernelCompile` does.
pub const FnConstants = struct {
    pub const capacity = 24;
    pub const none: FnConstants = .{};

    items: [capacity]FnConstant = undefined,
    len: u8 = 0,

    pub fn slice(self: *const FnConstants) []const FnConstant {
        return self.items[0..self.len];
    }

    pub fn putBool(self: *FnConstants, index: u16, value: bool) Error!void {
        return self.put(.{ .index = index, .kind = .bool, .value = @intFromBool(value) });
    }

    pub fn putInt32(self: *FnConstants, index: u16, value: i32) Error!void {
        return self.put(.{ .index = index, .kind = .int32, .value = @bitCast(value) });
    }

    pub fn putUint32(self: *FnConstants, index: u16, value: u32) Error!void {
        return self.put(.{ .index = index, .kind = .uint32, .value = value });
    }

    /// The one validator for a constant set: refuses a full set, a repeated index and a bool
    /// that isn't 0 or 1.
    pub fn put(self: *FnConstants, c: FnConstant) Error!void {
        if (self.len == capacity) return Error.PipelineCompileFailed;
        if (c.kind == .bool and c.value > 1) return Error.PipelineCompileFailed;
        var at: usize = self.len;
        while (at > 0 and self.items[at - 1].index > c.index) : (at -= 1) {}
        if (at > 0 and self.items[at - 1].index == c.index) return Error.PipelineCompileFailed;
        std.mem.copyBackwards(FnConstant, self.items[at + 1 .. self.len + 1], self.items[at..self.len]);
        self.items[at] = .{ .index = c.index, .kind = c.kind, .value = c.value };
        self.len += 1;
    }
};

pub const RawBuffer = struct {
    raw: *anyopaque,
    host_ptr: ?[*]u8, // non-null for unified_shared / host_pinned; null for discrete device_local
    len: usize,
    domain: MemoryDomain,
};

pub const Timing = struct {
    start_s: f64 = 0.0,
    end_s: f64 = 0.0,

    pub fn elapsedMs(self: Timing) f64 {
        if (self.end_s <= self.start_s) return 0.0;
        return (self.end_s - self.start_s) * 1000.0;
    }
};

/// Command-buffer completion status indicating the backend could not prove the GPU stopped
/// executing (e.g., completion thread/sync failure). Holds remain elevated, every touched
/// `HoldContext` becomes permanently lost, and the user callback still runs with this status.
/// Terminal GPU faults (such as Metal `MTLCommandBufferStatusError`) use other non-zero values
/// (e.g. `-1`) and drop holds normally without marking the context lost.
pub const CMD_STATUS_NOT_TERMINAL: c_int = -2;

/// Command-buffer completion callback installed via `VTable.cmdAddCompletedHandler`.
/// `status == 0` indicates successful GPU completion; `CMD_STATUS_NOT_TERMINAL` (`-2`) indicates
/// unproven completion (context lost); any other non-zero value indicates a terminal GPU fault.
pub const CmdCompletedFn = *const fn (ctx: ?*anyopaque, status: c_int) callconv(.c) void;

pub const BACKEND_CONFIG_RDNA_TRANSPORT_MASK: u32 = 0x3;
pub const BACKEND_CONFIG_RDNA_TRANSPORT_UNSPECIFIED: u32 = 0;
pub const BACKEND_CONFIG_RDNA_TRANSPORT_AUTO: u32 = 1;
pub const BACKEND_CONFIG_RDNA_TRANSPORT_PM4: u32 = 2;
pub const BACKEND_CONFIG_RDNA_TRANSPORT_AQL: u32 = 3;
pub const BACKEND_CONFIG_FLAG_RDNA_ORDINAL_SET: u32 = 1 << 2;
pub const BACKEND_CONFIG_FLAG_RDNA_ORDINAL_NON_NUMERIC: u32 = 1 << 3;
pub const BACKEND_CONFIG_FLAG_RDNA_AQL_ORDINAL_SET: u32 = 1 << 4;
pub const BACKEND_CONFIG_RDNA_AQL_ORDINAL_SHIFT: u5 = 8;
pub const BACKEND_CONFIG_RDNA_AQL_ORDINAL_MASK: u32 = 0x0000_FF00;
pub const BACKEND_CONFIG_RDNA_ORDINAL_SHIFT: u5 = 16;
pub const BACKEND_CONFIG_RDNA_ORDINAL_MASK: u32 = 0xFFFF_0000;
pub const BACKEND_CONFIG_RDNA_RESERVED_MASK: u32 = 0x0000_00E0;

pub const RdnaTransport = enum(u2) {
    auto = 1,
    pm4 = 2,
    aql = 3,
};

pub const RdnaVisibleOrdinal = union(enum) {
    any,
    ordinal: u16,
    non_numeric,
};

pub const DecodedRdnaConfig = struct {
    transport: RdnaTransport,
    visible: RdnaVisibleOrdinal,
    /// Optional post-ROCr GPU agent ordinal for ROCr HSA AQL (`hsa_iterate_agents`),
    /// populated only when `HIP_VISIBLE_DEVICES` is set (#2439).
    aql_ordinal: ?u8 = null,
};

pub const BackendConfig = extern struct {
    flags: u32 = 0,
    metal_language_version: u32 = 0,
};

/// Single-owner host encoder for RDNA4/HSA `BackendConfig.flags` from already-resolved
/// `quickdevice.resolveAmdRuntimeOrdinals` outputs.
/// Always emits a non-zero transport selector (`1=auto`, `2=pm4`, `3=aql`) so an older host
/// passing `flags=0` is never mistaken for `auto`.
pub fn encodeRdnaBackendConfigFlagsResolved(
    rdna_backend: ?[]const u8,
    kfd_ordinal: ?u16,
    kfd_non_numeric: bool,
    aql_ordinal: ?u8,
) Error!u32 {
    const transport_bits: u32 = if (rdna_backend) |raw| blk: {
        if (raw.len == 0 or std.mem.eql(u8, raw, "auto")) break :blk BACKEND_CONFIG_RDNA_TRANSPORT_AUTO;
        if (std.mem.eql(u8, raw, "pm4")) break :blk BACKEND_CONFIG_RDNA_TRANSPORT_PM4;
        if (std.mem.eql(u8, raw, "aql")) break :blk BACKEND_CONFIG_RDNA_TRANSPORT_AQL;
        return Error.InvalidEnvValue;
    } else BACKEND_CONFIG_RDNA_TRANSPORT_AUTO;

    if (kfd_ordinal != null and kfd_non_numeric) return Error.InvalidEnvValue;
    const ordinal_bits: u32 = if (kfd_ordinal) |ord|
        BACKEND_CONFIG_FLAG_RDNA_ORDINAL_SET | (@as(u32, ord) << BACKEND_CONFIG_RDNA_ORDINAL_SHIFT)
    else if (kfd_non_numeric)
        BACKEND_CONFIG_FLAG_RDNA_ORDINAL_NON_NUMERIC
    else
        0;

    const aql_bits: u32 = if (aql_ordinal) |aord|
        BACKEND_CONFIG_FLAG_RDNA_AQL_ORDINAL_SET | (@as(u32, aord) << BACKEND_CONFIG_RDNA_AQL_ORDINAL_SHIFT)
    else
        0;

    return transport_bits | ordinal_bits | aql_bits;
}

/// Single-owner host encoder for RDNA4/HSA `BackendConfig.flags`.
/// Always emits a non-zero transport selector (`1=auto`, `2=pm4`, `3=aql`) so an older host
/// passing `flags=0` is never mistaken for `auto`.
pub fn encodeRdnaBackendConfigFlags(rdna_backend: ?[]const u8, rocr_visible_devices: ?[]const u8) Error!u32 {
    var kfd_ord: ?u16 = null;
    var kfd_non_numeric = false;
    if (rocr_visible_devices) |raw| {
        const trimmed = std.mem.trim(u8, raw, " \t");
        if (trimmed.len > 0) {
            const first_tok = std.mem.trim(u8, std.mem.sliceTo(trimmed, ','), " \t");
            if (std.fmt.parseInt(u16, first_tok, 10)) |parsed| {
                kfd_ord = parsed;
            } else |_| {
                kfd_non_numeric = true;
            }
        }
    }
    return encodeRdnaBackendConfigFlagsResolved(rdna_backend, kfd_ord, kfd_non_numeric, null);
}

/// Single-owner decoder/validator for RDNA4/HSA `BackendConfig.flags`.
/// Rejects `transport=0` (legacy host), reserved bits, conflicting ordinal flags, and
/// stray ordinal bits with `Error.InvalidEnvValue`.
pub fn decodeRdnaBackendConfig(cfg: BackendConfig) Error!DecodedRdnaConfig {
    if ((cfg.flags & BACKEND_CONFIG_RDNA_RESERVED_MASK) != 0) return Error.InvalidEnvValue;
    const transport: RdnaTransport = switch (cfg.flags & BACKEND_CONFIG_RDNA_TRANSPORT_MASK) {
        BACKEND_CONFIG_RDNA_TRANSPORT_AUTO => .auto,
        BACKEND_CONFIG_RDNA_TRANSPORT_PM4 => .pm4,
        BACKEND_CONFIG_RDNA_TRANSPORT_AQL => .aql,
        else => return Error.InvalidEnvValue,
    };
    const has_ord = (cfg.flags & BACKEND_CONFIG_FLAG_RDNA_ORDINAL_SET) != 0;
    const has_non_num = (cfg.flags & BACKEND_CONFIG_FLAG_RDNA_ORDINAL_NON_NUMERIC) != 0;
    if (has_ord and has_non_num) return Error.InvalidEnvValue;
    if (!has_ord and (cfg.flags & BACKEND_CONFIG_RDNA_ORDINAL_MASK) != 0) return Error.InvalidEnvValue;
    const has_aql_ord = (cfg.flags & BACKEND_CONFIG_FLAG_RDNA_AQL_ORDINAL_SET) != 0;
    if (!has_aql_ord and (cfg.flags & BACKEND_CONFIG_RDNA_AQL_ORDINAL_MASK) != 0) return Error.InvalidEnvValue;
    const visible: RdnaVisibleOrdinal = if (has_ord)
        .{ .ordinal = @intCast((cfg.flags & BACKEND_CONFIG_RDNA_ORDINAL_MASK) >> BACKEND_CONFIG_RDNA_ORDINAL_SHIFT) }
    else if (has_non_num)
        .non_numeric
    else
        .any;
    const aql_ordinal: ?u8 = if (has_aql_ord)
        @intCast((cfg.flags & BACKEND_CONFIG_RDNA_AQL_ORDINAL_MASK) >> BACKEND_CONFIG_RDNA_AQL_ORDINAL_SHIFT)
    else
        null;
    return .{ .transport = transport, .visible = visible, .aql_ordinal = aql_ordinal };
}

/// Single validator for non-RDNA `BackendConfig.flags` (`metal`, `cuda`, `hip`).
/// Refuses any non-zero flag bit with `Error.InvalidEnvValue`.
pub fn validateBackendConfig(cfg: BackendConfig) Error!void {
    if (cfg.flags != 0) return Error.InvalidEnvValue;
}

/// Kind-aware validator for `BackendConfig.flags`: enforces strict `flags == 0` on
/// Metal/CUDA/HIP and validates the RDNA transport/ordinal flag contract on `.rdna4_hsa`.
pub fn validateBackendConfigForKind(kind: BackendKind, cfg: BackendConfig) Error!void {
    switch (kind) {
        .rdna4_hsa => _ = try decodeRdnaBackendConfig(cfg),
        .metal, .cuda, .hip => try validateBackendConfig(cfg),
    }
}

// Single owner of the active Metal language version latched by `metal.deviceInitDefault`
// (`cfg.metal_language_version` when non-zero, otherwise observed `info.api_version`).
// Shared between `metal.zig` compiles and `precompiled_catalog` registration (`#1644`).
var g_metal_lang_ver: std.atomic.Value(u32) = .init(0);

pub fn latchMetalLangVer(lang_ver: u32) void {
    g_metal_lang_ver.store(lang_ver, .release);
}

pub fn latchedMetalLangVer() u32 {
    return g_metal_lang_ver.load(.acquire);
}

pub fn effectiveMetalLangVer(fallback_api_version: u32) u32 {
    if (fallback_api_version == 0) return 0;
    const cached = g_metal_lang_ver.load(.acquire);
    return if (cached != 0) cached else fallback_api_version;
}

pub fn swapMetalLangVerForTest(lang_ver: u32) u32 {
    comptime {
        if (!builtin.is_test) @compileError("swapMetalLangVerForTest is test-only");
    }
    return g_metal_lang_ver.swap(lang_ver, .acq_rel);
}

/// Flat C-ABI replay descriptors for single-call backend batch encoding (`VTable.encReplayBatch`).
pub const ReplayCmd = extern struct {
    pso: *anyopaque,
    binding_start: u32,
    binding_count: u8,
    barrier_before: u8,
    use_threadgroups: u8,
    _pad0: u8 = 0,
    grid: [3]u32,
    tg: [3]u32,
    tgmem_len: usize,
    tgmem_idx: u32,
    _pad1: u32 = 0,
};

pub const ReplayBind = extern struct {
    mtl_buf: ?*anyopaque,
    offset_or_len: usize,
    bytes_pool_off: u32,
    patch_id: u16,
    slot: u8,
    kind: u8, // 0=buffer, 1=inline_bytes, 2=patch_tensor
};

pub const ReplayPatchTensor = extern struct {
    mtl_buf: ?*anyopaque = null,
    byte_offset: usize = 0,
    inline_ptr: ?[*]const u8 = null,
    inline_len: usize = 0,
};

pub const ResolvedReplayPatch = union(enum) {
    buffer: struct { raw: *anyopaque, offset: usize },
    inline_bytes: []const u8,
};

/// Resolve a `.patch_tensor` bind against the live patches of one replay. Owns the patch rules of
/// `enc_replay_batch` (`packages/quicksilver-core/include/quicksilver_backend.h`) for CUDA and AMD; `qs_encoder_replay_batch`
/// applies the same rules in C. Whether a buffer offset is inside the buffer is the backend's check.
pub fn resolveReplayPatch(bind: ReplayBind, patches: ?[*]const ReplayPatchTensor, n_patches: u32) Error!ResolvedReplayPatch {
    const live = patches orelse return Error.InvalidShape;
    if (bind.patch_id >= n_patches) return Error.InvalidShape;
    const pt = live[bind.patch_id];
    if (pt.mtl_buf) |raw| {
        if (pt.inline_ptr != null) return Error.InvalidShape;
        const offset = std.math.add(usize, pt.byte_offset, bind.offset_or_len) catch return Error.InvalidShape;
        return .{ .buffer = .{ .raw = raw, .offset = offset } };
    }
    const ptr = pt.inline_ptr orelse return Error.InvalidShape;
    const offset = bind.offset_or_len;
    if (offset > pt.inline_len) return Error.InvalidShape;
    const rest = ptr[offset..pt.inline_len];
    const recorded_len: usize = bind.bytes_pool_off;
    if (recorded_len > rest.len or (recorded_len == 0 and offset > 0)) return Error.InvalidShape;
    const bytes = if (recorded_len == 0) rest else rest[0..recorded_len];
    if (bytes.len == 0 or bytes.len > types.MAX_INLINE_BYTES) return Error.InvalidShape;
    return .{ .inline_bytes = bytes };
}

pub const replay_patch_cases = if (builtin.is_test) @import("replay_patch_cases.zig") else struct {};

test "backend: resolveReplayPatch applies every patch rule of the backend header" {
    const table = replay_patch_cases;
    var buf: u8 = 0;
    for (table.cases) |case| {
        errdefer std.debug.print("case: {s}\n", .{case.name});
        const bind: ReplayBind = .{ .mtl_buf = null, .offset_or_len = case.offset, .bytes_pool_off = case.len, .patch_id = case.patch_id, .slot = 0, .kind = 2 };
        const got = resolveReplayPatch(bind, &.{case.patch(&buf)}, 1);
        const want = case.want orelse {
            try std.testing.expectError(Error.InvalidShape, got);
            continue;
        };
        switch (try got) {
            .buffer => |b| {
                try std.testing.expect(case.buffer_offset != null);
                try std.testing.expectEqual(@as(*anyopaque, &buf), b.raw);
                try std.testing.expectEqual(want, b.offset);
            },
            .inline_bytes => |bytes| {
                try std.testing.expectEqual(@as([*]const u8, table.source[want..].ptr), bytes.ptr);
                try std.testing.expectEqual(@as(usize, table.VALUE_BYTES), bytes.len);
            },
        }
    }
    const largest: table.Case = .{ .name = "", .inline_len = types.MAX_INLINE_BYTES, .want = 0 };
    const whole_bind: ReplayBind = .{ .mtl_buf = null, .offset_or_len = 0, .bytes_pool_off = 0, .patch_id = 0, .slot = 0, .kind = 2 };
    const whole = try resolveReplayPatch(whole_bind, &.{largest.patch(&buf)}, 1);
    try std.testing.expectEqual(@as(usize, types.MAX_INLINE_BYTES), whole.inline_bytes.len);
    try std.testing.expectError(Error.InvalidShape, resolveReplayPatch(whole_bind, null, 0));
}

pub const OpaqueEncoderVTable = raw_enc.OpaqueEncoderVTable;
const RawEncoderVTable = raw_enc.Table(Error, ReplayCmd, ReplayBind, ReplayPatchTensor);

/// Backend VTable: 1-to-1 portable abstraction over Apple Metal, NVIDIA CUDA, and AMD ROCm/HIP.
/// Every hot-path operation maps directly to a single native GPU API call (zero dynamic allocation).
/// No field carries a `= null` default so every vtable literal must name every slot explicitly.
pub const VTable = struct {
    kind: BackendKind,

    // Device & Stream lifecycle
    deviceInitDefault: *const fn (cfg: BackendConfig, out_info: *DeviceInfo) Error!*anyopaque,
    deviceRelease: *const fn (dev: *anyopaque) void,
    deviceArchName: ?*const fn (dev: *anyopaque, out: []u8) []const u8,
    captureStart: ?*const fn (dev: *anyopaque, path: [:0]const u8) Error!void,
    captureStop: ?*const fn (dev: *anyopaque) void,
    streamCreate: *const fn (dev: *anyopaque) Error!*anyopaque,
    streamRelease: *const fn (stream: *anyopaque) void,

    // Optional stream residency hooks (required on Metal; null if unused)
    residencyAdd: ?*const fn (stream: *anyopaque, buf: *anyopaque) void,
    residencyRemove: ?*const fn (stream: *anyopaque, buf: *anyopaque) void,
    residencyCommit: ?*const fn (stream: *anyopaque) void,

    // Buffer allocation, zero-copy wrap, and explicit H2D/D2H transfers (0-copy on unified RAM)
    bufferAlloc: *const fn (dev: *anyopaque, len: usize, domain: MemoryDomain) Error!RawBuffer,
    bufferWrapHostNoCopy: *const fn (dev: *anyopaque, aligned_ptr: *anyopaque, aligned_len: usize) Error!*anyopaque,
    bufferRetain: *const fn (buf: *anyopaque) ?*anyopaque,
    bufferRelease: *const fn (buf: *anyopaque) void,
    /// Both copies return when they are done. `CommandBufferExecutionFailed` means that the copy may still run; the buffer
    /// then stays reserved for ever and its context is lost. So call them through `Buffer`, which does that.
    copyH2D: *const fn (stream: *anyopaque, dst_buf: *anyopaque, dst_host_ptr: ?[*]u8, dst_len: usize, dst_off: usize, src: []const u8) Error!void,
    copyD2H: *const fn (stream: *anyopaque, dst: []u8, src_buf: *anyopaque, src_host_ptr: ?[*]const u8, src_len: usize, src_off: usize) Error!void,

    // Kernel compilation (MSL / NVRTC-PTX / hipRTC-HSACO)
    kernelCompile: *const fn (
        dev: *anyopaque,
        lang: KernelLanguage,
        source: []const u8,
        fn_name_z: [:0]const u8,
        math_mode: MathMode,
    ) Error!CompiledKernel,
    // Optional: compile with validated function-constant values (`FnConstants.put` owns set form).
    kernelCompileFc: ?*const fn (
        dev: *anyopaque,
        lang: KernelLanguage,
        source: []const u8,
        fn_name_z: [:0]const u8,
        math_mode: MathMode,
        fc: *const FnConstants,
    ) Error!CompiledKernel,
    // Optional: register one precompiled library archive with its manifest (shared library handle).
    kernelRegisterPrecompiled: ?*const fn (
        dev: *anyopaque,
        bytes: []const u8,
        entries: []const PrecompiledEntry,
    ) Error!void,
    // Optional: query runtime-compiled (JIT) kernel count and the `index`-th kernel's function name.
    kernelRuntimeCompileEntry: ?*const fn (
        dev: *anyopaque,
        index: u64,
        out_total: *u64,
        out_name: []u8,
    ) []const u8,
    kernelRelease: *const fn (kernel: *anyopaque) void,

    // GPU Timeline Events. `ev` is what `eventCreate` returned. Only Metal also takes an external `MTLSharedEvent`.
    eventCreate: *const fn (dev: *anyopaque) Error!*anyopaque,
    eventRelease: *const fn (ev: *anyopaque) void,
    eventValue: *const fn (ev: *anyopaque) u64,
    eventSignalCpu: *const fn (ev: *anyopaque, value: u64) void,

    // Command Stream & Dispatch Encoding
    /// Begins a command buffer on `stream`. When `unretained` is `true`, bound buffers/kernels are
    /// not retained by the command buffer and, on `rdna4_hsa`, streaming submission is enabled:
    /// - The GPU may start executing before `cmdCommitAsync`; all host-written inputs must be ready
    ///   before the first launch and remain unmodified until completion.
    /// - On mid-encode failure, earlier launches have already run so device state they wrote has changed.
    /// - While open, no other buffer may submit on `stream` (same thread returns an error; other threads wait).
    /// - `cmdBegin(stream, true)` and `cmdCommitAsync` / `cmdRelease` must run on the same thread.
    cmdBegin: *const fn (stream: *anyopaque, unretained: bool) Error!*anyopaque,
    cmdWaitEvent: *const fn (cmd: *anyopaque, ev: *anyopaque, value: u64) Error!void,
    cmdSignalEvent: *const fn (cmd: *anyopaque, ev: *anyopaque, value: u64) Error!void,
    cmdBeginCompute: *const fn (cmd: *anyopaque) Error!*anyopaque,
    cmdBeginComputeConcurrent: ?*const fn (cmd: *anyopaque) Error!*anyopaque,
    /// Opaque handle to raw compute-encoder dispatch hooks (`#1747` PR 2).
    /// External packages importing `quicksilver` cannot dereference or call raw encoder
    /// dispatch hooks; only Quicksilver's internal `raw_encoder_vtable` exemption unwraps this.
    _raw_enc_vt: *const OpaqueEncoderVTable,
    cmdAddCompletedHandler: *const fn (cmd: *anyopaque, fn_ptr: CmdCompletedFn, ctx: ?*anyopaque) Error!void,
    /// An error means that nothing of the command buffer can still run on the GPU; its handler is
    /// never called. If launches are in the queue and the GPU cannot be proven done with them, the
    /// commit succeeds, the handler gets `CMD_STATUS_NOT_TERMINAL` and `cmdWait` returns the error.
    cmdCommitAsync: *const fn (cmd: *anyopaque) Error!void,
    /// Polls for at most `spin_ns` before it blocks; 0 blocks at once. The caller owns the policy
    /// (`CommandBuffer.wait_spin_ns`); a backend may ignore it.
    cmdWait: *const fn (cmd: *anyopaque, spin_ns: u64) Error!Timing,
    /// Unused by the runtime (`CommandBuffer.commitAndWait` delegates to `commitAsync` + `wait`
    /// so every committed command buffer completes through the mandatory completion hook).
    /// Retained for C ABI v2 `QsBackendVTable` layout stability.
    cmdCommitAndWait: *const fn (cmd: *anyopaque, spin_ns: u64) Error!Timing,
    /// A command buffer that was never committed calls its handler only if its launches are in the
    /// queue and the GPU cannot be proven done with them: before this returns, on the calling thread,
    /// with `CMD_STATUS_NOT_TERMINAL`.
    cmdRelease: *const fn (cmd: *anyopaque) void,

    lastError: *const fn () []const u8,

    /// Read-only capability query: true iff this backend provides single-call batch replay.
    pub fn hasReplayBatch(self: *const VTable) bool {
        return RawEncoderVTable.unwrap(self._raw_enc_vt).encReplayBatch != null;
    }

    /// Read-only capability query: true iff this backend provides multi-slot buffer binding.
    pub fn hasSetBuffers(self: *const VTable) bool {
        return RawEncoderVTable.unwrap(self._raw_enc_vt).encSetBuffers != null;
    }
};

/// Test-only mock compute-encoder hook overrides for `setTestEncoderHooksForTest` (`#1747` PR 2, B2).
/// Fields left `null` fall back to `stubVTable(.metal)` no-op hooks (optional `encSetBuffers`
/// and `encReplayBatch` remain `null` unless provided). This type is write-only via
/// `setTestEncoderHooksForTest` and is never returned by any public API.
pub const TestEncoderHooks = struct {
    encSetKernel: ?*const fn (enc: *anyopaque, kernel: *anyopaque) void = null,
    encSetBuffer: ?*const fn (enc: *anyopaque, buf: *anyopaque, offset: usize, slot: u32) void = null,
    encSetBuffers: ?*const fn (enc: *anyopaque, bufs: [*]const *anyopaque, offsets: [*]const usize, start_slot: u32, count: u32) Error!void = null,
    encReplayBatch: ?*const fn (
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
    ) Error!void = null,
    encSetBytes: ?*const fn (enc: *anyopaque, ptr: *const anyopaque, len: usize, slot: u32) void = null,
    encSetSharedMem: ?*const fn (enc: *anyopaque, len: usize, slot: u32) void = null,
    encBarrier: ?*const fn (enc: *anyopaque) void = null,
    encLaunchBlocks: ?*const fn (enc: *anyopaque, grid: [3]u32, block: [3]u32) void = null,
    encLaunchThreads: ?*const fn (enc: *anyopaque, grid: [3]u32, block: [3]u32) void = null,
    encEnd: ?*const fn (enc: *anyopaque) void = null,
};

/// Test-only helper: install custom mock compute-encoder hooks onto a `VTable` (`#1747` PR 2, B2).
/// Refused at compile time outside `builtin.is_test`, so served/production builds cannot construct
/// or replace raw compute-encoder dispatch tables.
pub fn setTestEncoderHooksForTest(vt: *VTable, comptime hooks: TestEncoderHooks) void {
    comptime {
        if (!builtin.is_test) {
            @compileError("setTestEncoderHooksForTest is only available in test builds (`builtin.is_test`)");
        }
    }
    const base = comptime RawEncoderVTable.unwrap(stubVTable(.metal)._raw_enc_vt).*;
    const Storage = struct {
        const table: RawEncoderVTable = .{
            .encSetKernel = hooks.encSetKernel orelse base.encSetKernel,
            .encSetBuffer = hooks.encSetBuffer orelse base.encSetBuffer,
            .encSetBuffers = hooks.encSetBuffers,
            .encReplayBatch = hooks.encReplayBatch,
            .encSetBytes = hooks.encSetBytes orelse base.encSetBytes,
            .encSetSharedMem = hooks.encSetSharedMem orelse base.encSetSharedMem,
            .encBarrier = hooks.encBarrier orelse base.encBarrier,
            .encLaunchBlocks = hooks.encLaunchBlocks orelse base.encLaunchBlocks,
            .encLaunchThreads = hooks.encLaunchThreads orelse base.encLaunchThreads,
            .encEnd = hooks.encEnd orelse base.encEnd,
        };
    };
    vt._raw_enc_vt = Storage.table.erase();
}

/// Install built-in no-op compute-encoder hooks onto a mock `VTable` (for non-test dry-run
/// tools such as build-time AOT kernel capture). Write-only: binds the static internal no-op
/// stub table and never exposes `RawEncoderVTable` or any callable hook pointer.
pub fn setNoopEncoderHooks(vt: *VTable) void {
    vt._raw_enc_vt = stubVTable(.metal)._raw_enc_vt;
}

pub const registry = @import("registry.zig");
pub const metal = @import("metal.zig");
pub const cuda = @import("cuda.zig");
pub const hip = @import("hip.zig");
pub const rdna4_hsa = @import("rdna4_hsa.zig");

/// Select the default native backend for the current compilation target.
/// Checks dynamically loaded `quickpack` backend extensions in `.quickpack/backends/`
/// and `QUICKSILVER_BACKEND_PATH` before falling back to builtin static VTables.
/// Fails loudly with the recorded load error if a backend plugin failed to load or was refused.
pub fn defaultVTable() Error!*const VTable {
    return defaultVTableChecked();
}

/// Resolve the VTable for `kind`, failing loudly if a plugin for `kind` failed to load
/// or was refused instead of silently falling back or returning a do-nothing vtable.
pub fn getVTable(kind: BackendKind) Error!*const VTable {
    return getVTableChecked(kind);
}

/// Resolve the VTable for `kind` without silent fallback: a plugin that failed to load
/// returns its recorded error instead of resolving to the built-in backend.
pub fn getVTableChecked(kind: BackendKind) Error!*const VTable {
    return registry.resolveVTable(kind);
}

const LastResolveDiag = struct {
    resolved_kind: ?BackendKind = null,
    msg_buf: [512]u8 = @splat(0),
    msg_len: usize = 0,

    fn setMessage(self: *LastResolveDiag, text: []const u8) void {
        self.resolved_kind = null;
        const n = @min(text.len, self.msg_buf.len);
        @memcpy(self.msg_buf[0..n], text[0..n]);
        self.msg_len = n;
    }

    fn setKind(self: *LastResolveDiag, kind: BackendKind) void {
        self.resolved_kind = kind;
        self.msg_len = 0;
    }
};

threadlocal var tl_last_resolve: LastResolveDiag = .{};

const DefaultResolveCache = struct {
    state: enum(u8) { uninit, ok, err } = .uninit,
    kind: BackendKind = .metal,
    slc_exclusive_bytes: u64 = 0,
    err_val: Error = Error.BackendUnavailable,
    /// `registry.loadCount()` before the resolution that failed.
    err_load_count: u32 = 0,
    msg_buf: [512]u8 = @splat(0),
    msg_len: usize = 0,
};

var g_default_resolve_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_default_resolve_cache: DefaultResolveCache = .{};
var g_default_probe_calls: std.atomic.Value(u32) = .init(0);

/// Collects the backends this process can actually use (compiled-in backends plus any
/// dynamically discovered/failed-to-load plugins in `registry`), as validated catalog shorthands.
/// Never returns an unvalidated name; runtime always passes this non-null slice to `resolveDevice`.
fn collectProcessUsableBackends(buf: *[catalog.ENTRIES.len][]const u8) []const []const u8 {
    _ = registry.discoverBackends();
    var n: usize = 0;
    for (catalog.ENTRIES) |entry| {
        const k = BackendKind.fromCatalogKind(entry.kind);
        const compiled_in = (builtin.os.tag == .macos and k == .metal) or
            (builtin.os.tag == .linux and (k == .cuda or k == .rdna4_hsa));
        if (compiled_in or registry.isDynamicallyLoaded(k) or registry.hasLoadFailure(k)) {
            buf[n] = entry.shorthand;
            n += 1;
        }
    }
    return buf[0..n];
}

const ResolvedKindOutcome = struct {
    kind: ?BackendKind = null,
    slc_exclusive_bytes: u64 = 0,
    err_val: Error = Error.BackendUnavailable,
    msg_buf: [512]u8 = @splat(0),
    msg_len: usize = 0,

    fn fail(err_val: Error, text: []const u8) ResolvedKindOutcome {
        var out: ResolvedKindOutcome = .{ .kind = null, .err_val = err_val };
        const n = @min(text.len, out.msg_buf.len);
        @memcpy(out.msg_buf[0..n], text[0..n]);
        out.msg_len = n;
        return out;
    }
};

fn resolveDefaultKindUncached(
    synthetic_host: ?*const quickdevice.HostProbe,
    env_endpoint_override: ?[]const u8,
    use_env_override: bool,
    provided_override: ?[]const []const u8,
) ResolvedKindOutcome {
    _ = g_default_probe_calls.fetchAdd(1, .monotonic);
    const allocator = std.heap.c_allocator;

    const env_ep: ?[]const u8 = if (use_env_override)
        env_endpoint_override
    else
        qs_config.endpoint() catch |err| {
            return ResolvedKindOutcome.fail(err, qs_config.lastEnvError());
        };

    var usable_buf: [catalog.ENTRIES.len][]const u8 = undefined;
    const provided: []const []const u8 = provided_override orelse collectProcessUsableBackends(&usable_buf);

    var choice: quickdevice.BackendChoicePrompt = .{};
    defer choice.deinit(allocator);

    var res = quickdevice.resolveDevice(allocator, null, .{
        .explicit_endpoint = null,
        .env_endpoint = env_ep,
        .declared_profile = null,
        // Runtime MUST pass project_dir = null so it never reads saved choices (#826).
        .project_dir = null,
        .home_dir = null,
        .provided = provided,
        .warn_malformed_choice = false,
        .probe_options = .{
            .query_metal = (builtin.os.tag == .macos),
            .overlays = null,
        },
        .synthetic_host = synthetic_host,
    }, &choice) catch |err| switch (err) {
        error.OutOfMemory => return ResolvedKindOutcome.fail(Error.OutOfMemory, "out of memory resolving backend"),
        error.InvalidEndpoint => return ResolvedKindOutcome.fail(Error.InvalidEnvValue, "invalid backend endpoint in QUICKSILVER_ENDPOINT"),
        error.BackendChoiceNeeded, error.UnsupportedEndpoint, error.NoUsableBackend => {
            if (choice.formatRefusal(allocator)) |msg| {
                defer allocator.free(msg);
                return ResolvedKindOutcome.fail(Error.BackendUnavailable, msg);
            } else |_| {
                return ResolvedKindOutcome.fail(Error.BackendUnavailable, "backend resolution refused: specify QUICKSILVER_ENDPOINT=<backend>");
            }
        },
        else => return ResolvedKindOutcome.fail(Error.BackendUnavailable, "quickdevice backend resolution failed"),
    };
    defer res.deinit(allocator);

    const kind = BackendKind.fromEndpointName(res.backend) orelse {
        var buf: [256]u8 = undefined;
        const msg = std.fmt.bufPrint(
            &buf,
            "backend resolution selected '{s}', which has no GPU VTable (set QUICKSILVER_ENDPOINT=<backend>)",
            .{res.backend},
        ) catch "backend resolution selected a non-GPU backend";
        return ResolvedKindOutcome.fail(Error.BackendUnavailable, msg);
    };
    return .{
        .kind = kind,
        .slc_exclusive_bytes = res.profile.slc_exclusive_bytes,
    };
}

fn finishDefaultResolution(outcome: ResolvedKindOutcome) Error!*const VTable {
    if (outcome.kind) |kind| {
        tl_last_resolve.setKind(kind);
        return getVTableChecked(kind);
    }
    tl_last_resolve.setMessage(outcome.msg_buf[0..outcome.msg_len]);
    return outcome.err_val;
}

fn resolveDefaultVTableCached(
    synthetic_host: ?*const quickdevice.HostProbe,
    env_endpoint_override: ?[]const u8,
    use_env_override: bool,
    provided_override: ?[]const []const u8,
) Error!*const VTable {
    var outcome: ResolvedKindOutcome = .{};
    {
        _ = std.c.pthread_mutex_lock(&g_default_resolve_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_default_resolve_mu);

        // A refusal counts until another plugin loads (#1627).
        const load_count = registry.loadCount();
        if (g_default_resolve_cache.state == .err and g_default_resolve_cache.err_load_count != load_count) {
            g_default_resolve_cache = .{};
        }
        if (g_default_resolve_cache.state == .uninit) {
            const computed = resolveDefaultKindUncached(
                synthetic_host,
                env_endpoint_override,
                use_env_override,
                provided_override,
            );
            if (computed.kind == null and computed.err_val == Error.OutOfMemory) {
                // Transient OOM must never poison the process-wide cache (#826).
                outcome = computed;
            } else if (computed.kind) |k| {
                g_default_resolve_cache.state = .ok;
                g_default_resolve_cache.kind = k;
                g_default_resolve_cache.slc_exclusive_bytes = computed.slc_exclusive_bytes;
                g_default_resolve_cache.msg_len = 0;
            } else {
                g_default_resolve_cache.state = .err;
                g_default_resolve_cache.slc_exclusive_bytes = 0;
                g_default_resolve_cache.err_val = computed.err_val;
                g_default_resolve_cache.err_load_count = load_count;
                g_default_resolve_cache.msg_buf = computed.msg_buf;
                g_default_resolve_cache.msg_len = computed.msg_len;
            }
        }
        if (g_default_resolve_cache.state == .ok) {
            outcome = .{
                .kind = g_default_resolve_cache.kind,
                .slc_exclusive_bytes = g_default_resolve_cache.slc_exclusive_bytes,
            };
        } else if (g_default_resolve_cache.state == .err) {
            outcome = .{
                .kind = null,
                .err_val = g_default_resolve_cache.err_val,
                .msg_buf = g_default_resolve_cache.msg_buf,
                .msg_len = g_default_resolve_cache.msg_len,
            };
        }
    }
    return finishDefaultResolution(outcome);
}

/// Select the default native backend for this host via the single `quickdevice.resolveDevice`
/// decider (reading `QUICKSILVER_ENDPOINT` through `qsenv` and passing process-usable backends).
/// Resolves and caches the selected backend kind (or refusal diagnostic) once per process so
/// hot per-op callers never re-probe hardware or re-discover plugins.
pub fn defaultVTableChecked() Error!*const VTable {
    return resolveDefaultVTableCached(null, null, false, null);
}

/// Returns the cached `slc_exclusive_bytes` (`0` = unset) observed by the single
/// `quickdevice.resolveDevice` reader (`resolveDefaultKindUncached`) during default backend
/// resolution (#483 Rev 2.8 §4.4).
pub fn defaultResolvedSlcExclusiveBytes() u64 {
    _ = std.c.pthread_mutex_lock(&g_default_resolve_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_default_resolve_mu);
    if (g_default_resolve_cache.state != .ok) return 0;
    return g_default_resolve_cache.slc_exclusive_bytes;
}

/// Diagnostic for the most recent `defaultVTableChecked()` failure:
/// returns the resolver's refusal message if resolution refused, or the discovery/load
/// diagnostic for the exact `BackendKind` resolved by `quickdevice` (never a hardcoded kind).
pub fn lastDefaultError() []const u8 {
    if (tl_last_resolve.msg_len > 0) {
        return tl_last_resolve.msg_buf[0..tl_last_resolve.msg_len];
    }
    if (tl_last_resolve.resolved_kind) |kind| {
        return registry.lastDiscoveryErrorFor(kind);
    }
    return registry.lastDiscoveryError();
}

/// Test seam: resolves a VTable against a synthetic multi-device `HostProbe` without
/// touching host hardware, reading saved choices, or mutating the process cache.
pub fn resolveVTableWithProbeForTest(
    synthetic_host: *const quickdevice.HostProbe,
    env_endpoint: ?[]const u8,
    provided_override: ?[]const []const u8,
) Error!*const VTable {
    return finishDefaultResolution(resolveDefaultKindUncached(synthetic_host, env_endpoint, true, provided_override));
}

/// Test seam: resolves through the exact once-per-process cache path using a synthetic host.
pub fn resolveDefaultCachedWithProbeForTest(
    synthetic_host: *const quickdevice.HostProbe,
    env_endpoint: ?[]const u8,
    provided_override: ?[]const []const u8,
) Error!*const VTable {
    return resolveDefaultVTableCached(synthetic_host, env_endpoint, true, provided_override);
}

/// Test seam: resets the once-per-process default backend resolution cache and probe counter.
pub fn resetDefaultResolutionCacheForTest() void {
    _ = std.c.pthread_mutex_lock(&g_default_resolve_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_default_resolve_mu);
    g_default_resolve_cache = .{};
    g_default_probe_calls.store(0, .monotonic);
}

/// Test seam: returns the number of uncached host-resolution probes performed since reset.
pub fn defaultProbeCallCountForTest() u32 {
    return g_default_probe_calls.load(.monotonic);
}

/// Test seam: returns the exact `BackendKind` resolved by the most recent `defaultVTableChecked`
/// or `resolveVTableWithProbeForTest` call on this thread (`null` if resolution itself refused).
pub fn lastResolvedKindForTest() ?BackendKind {
    return tl_last_resolve.resolved_kind;
}

/// Headless fail-closed `VTable` template for custom-vtable callers and downstream plugin tests.
///
/// Satisfies every mandatory `VTable` slot with safe sentinel device/stream lifecycle hooks
/// (no built-in Metal/CUDA/HIP/RDNA4 calls, not gated on `builtin.is_test`) so callers can
/// override only the hooks they inspect and use standard `Context.initWithVTable` + `Context.deinit`.
pub fn stubVTable(kind: BackendKind) VTable {
    const Stub = struct {
        var dev_sentinel: u8 = 0;
        var stream_sentinel: u8 = 0;

        fn deviceInitDefaultMetal(cfg: BackendConfig, out_info: *DeviceInfo) Error!*anyopaque {
            try validateBackendConfig(cfg);
            out_info.* = .{ .backend = .metal, .has_unified_memory = true };
            return @ptrCast(&dev_sentinel);
        }
        fn deviceInitDefaultCuda(cfg: BackendConfig, out_info: *DeviceInfo) Error!*anyopaque {
            try validateBackendConfig(cfg);
            out_info.* = .{ .backend = .cuda, .has_unified_memory = true };
            return @ptrCast(&dev_sentinel);
        }
        fn deviceInitDefaultHip(cfg: BackendConfig, out_info: *DeviceInfo) Error!*anyopaque {
            try validateBackendConfig(cfg);
            out_info.* = .{ .backend = .hip, .has_unified_memory = true };
            return @ptrCast(&dev_sentinel);
        }
        fn deviceInitDefaultRdna4(cfg: BackendConfig, out_info: *DeviceInfo) Error!*anyopaque {
            try validateBackendConfigForKind(.rdna4_hsa, cfg);
            out_info.* = .{ .backend = .rdna4_hsa, .has_unified_memory = true };
            return @ptrCast(&dev_sentinel);
        }
        fn deviceRelease(_: *anyopaque) void {}
        fn streamCreate(_: *anyopaque) Error!*anyopaque {
            return @ptrCast(&stream_sentinel);
        }
        fn streamRelease(_: *anyopaque) void {}
        fn bufferAlloc(_: *anyopaque, _: usize, _: MemoryDomain) Error!RawBuffer {
            return Error.UnsupportedOperation;
        }
        fn bufferWrapHostNoCopy(_: *anyopaque, _: *anyopaque, _: usize) Error!*anyopaque {
            return Error.UnsupportedOperation;
        }
        fn bufferRetain(_: *anyopaque) ?*anyopaque {
            return null;
        }
        fn bufferRelease(_: *anyopaque) void {}
        fn copyH2D(_: *anyopaque, _: *anyopaque, _: ?[*]u8, _: usize, _: usize, _: []const u8) Error!void {
            return Error.UnsupportedOperation;
        }
        fn copyD2H(_: *anyopaque, _: []u8, _: *anyopaque, _: ?[*]const u8, _: usize, _: usize) Error!void {
            return Error.UnsupportedOperation;
        }
        fn kernelCompile(_: *anyopaque, _: KernelLanguage, _: []const u8, _: [:0]const u8, _: MathMode) Error!CompiledKernel {
            return Error.UnsupportedOperation;
        }
        fn kernelRelease(_: *anyopaque) void {}
        fn eventCreate(_: *anyopaque) Error!*anyopaque {
            return Error.UnsupportedOperation;
        }
        fn eventRelease(_: *anyopaque) void {}
        fn eventValue(_: *anyopaque) u64 {
            return 0;
        }
        fn eventSignalCpu(_: *anyopaque, _: u64) void {}
        fn cmdBegin(_: *anyopaque, _: bool) Error!*anyopaque {
            return Error.UnsupportedOperation;
        }
        fn cmdEventOp(_: *anyopaque, _: *anyopaque, _: u64) Error!void {
            return Error.UnsupportedOperation;
        }
        fn cmdBeginCompute(_: *anyopaque) Error!*anyopaque {
            return Error.UnsupportedOperation;
        }
        fn encSetKernel(_: *anyopaque, _: *anyopaque) void {}
        fn encSetBuffer(_: *anyopaque, _: *anyopaque, _: usize, _: u32) void {}
        fn encSetBytes(_: *anyopaque, _: *const anyopaque, _: usize, _: u32) void {}
        fn encSetSharedMem(_: *anyopaque, _: usize, _: u32) void {}
        fn encBarrier(_: *anyopaque) void {}
        fn encLaunch(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
        fn encEnd(_: *anyopaque) void {}
        fn cmdAddCompletedHandler(_: *anyopaque, _: CmdCompletedFn, _: ?*anyopaque) Error!void {
            return Error.UnsupportedOperation;
        }
        fn cmdCommitAsync(_: *anyopaque) Error!void {
            return Error.UnsupportedOperation;
        }
        fn cmdTiming(_: *anyopaque, _: u64) Error!Timing {
            return Error.UnsupportedOperation;
        }
        fn cmdRelease(_: *anyopaque) void {}
        fn lastError() []const u8 {
            return "";
        }
    };
    return .{
        .kind = kind,
        .deviceInitDefault = switch (kind) {
            .metal => &Stub.deviceInitDefaultMetal,
            .cuda => &Stub.deviceInitDefaultCuda,
            .hip => &Stub.deviceInitDefaultHip,
            .rdna4_hsa => &Stub.deviceInitDefaultRdna4,
        },
        .deviceRelease = &Stub.deviceRelease,
        .deviceArchName = null,
        .captureStart = null,
        .captureStop = null,
        .streamCreate = &Stub.streamCreate,
        .streamRelease = &Stub.streamRelease,
        .residencyAdd = null,
        .residencyRemove = null,
        .residencyCommit = null,
        .bufferAlloc = &Stub.bufferAlloc,
        .bufferWrapHostNoCopy = &Stub.bufferWrapHostNoCopy,
        .bufferRetain = &Stub.bufferRetain,
        .bufferRelease = &Stub.bufferRelease,
        .copyH2D = &Stub.copyH2D,
        .copyD2H = &Stub.copyD2H,
        .kernelCompile = &Stub.kernelCompile,
        .kernelCompileFc = null,
        .kernelRegisterPrecompiled = null,
        .kernelRuntimeCompileEntry = null,
        .kernelRelease = &Stub.kernelRelease,
        .eventCreate = &Stub.eventCreate,
        .eventRelease = &Stub.eventRelease,
        .eventValue = &Stub.eventValue,
        .eventSignalCpu = &Stub.eventSignalCpu,
        .cmdBegin = &Stub.cmdBegin,
        .cmdWaitEvent = &Stub.cmdEventOp,
        .cmdSignalEvent = &Stub.cmdEventOp,
        .cmdBeginCompute = &Stub.cmdBeginCompute,
        .cmdBeginComputeConcurrent = null,
        ._raw_enc_vt = comptime (&RawEncoderVTable{
            .encSetKernel = &Stub.encSetKernel,
            .encSetBuffer = &Stub.encSetBuffer,
            .encSetBuffers = null,
            .encReplayBatch = null,
            .encSetBytes = &Stub.encSetBytes,
            .encSetSharedMem = &Stub.encSetSharedMem,
            .encBarrier = &Stub.encBarrier,
            .encLaunchBlocks = &Stub.encLaunch,
            .encLaunchThreads = &Stub.encLaunch,
            .encEnd = &Stub.encEnd,
        }).erase(),
        .cmdAddCompletedHandler = &Stub.cmdAddCompletedHandler,
        .cmdCommitAsync = &Stub.cmdCommitAsync,
        .cmdWait = &Stub.cmdTiming,
        .cmdCommitAndWait = &Stub.cmdTiming,
        .cmdRelease = &Stub.cmdRelease,
        .lastError = &Stub.lastError,
    };
}
