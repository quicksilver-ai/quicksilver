// SPDX-License-Identifier: Apache-2.0
//! Direct AMD RDNA 3.5 / RDNA 4 (`gfx1151` Strix Halo & `gfx1200`/`gfx1201` GFX12) Backend
//! VTable over Direct ROCr HSA / KFD AQL Queues (`libhsa-runtime64.so` + AOT HSACO).
//!
//! Zero ROCm/HIP (`libamdhip64`) userspace dependencies and zero runtime JIT:
//!   - Loads `libhsa-runtime64.so` dynamically on 64-bit Linux through `plugin_boundary` (`PLG-DLOPEN`).
//!   - Loads AOT-compiled AMDGPU `HSACO` ELF code objects (`clang --target=amdgcn-amd-amdhsa`)
//!     via `hsa_code_object_reader_create_from_memory` + `hsa_executable_load_agent_code_object`.
//!   - Dispatches hardware AQL (`hsa_kernel_dispatch_packet_t`) packets directly to per-stream
//!     HSA queues with explicit system-scope fences and barrier bits.
//!   - Supports both unified-memory APUs (`gfx1151` Strix Halo: zero-copy CPU/GPU access) and
//!     discrete VRAM (`gfx1200`/`gfx1201`: `hsa_amd_memory_async_copy`), plus `hsa_amd_memory_lock`
//!     zero-copy host buffer wrapping.
//!   - Accepts an injected `hsa_api.HsaRuntime` (`initWithRuntime`) so every lifecycle, kernarg,
//!     AQL packet, barrier, completion-handler, and replay path runs headlessly in CI.
//!   - Every command whose packets are in the queue ends in the `Completer` of its stream, in queue
//!     order. Its handler runs on the completion thread or on a thread in `cmdWait`.
//!   - Without proof that the GPU is done, a command ends as `CMD_STATUS_NOT_TERMINAL`. The device is
//!     lost then: it refuses all work and keeps all memory the GPU can reach until the process ends.

const std = @import("std");
const types = @import("../types.zig");
const plugin_boundary = @import("../plugin_boundary.zig");
const hal = @import("backend.zig");
const raw_enc = @import("raw_encoder_vtable");
const RawEncVt = raw_enc.Table(Error, hal.ReplayCmd, hal.ReplayBind, hal.ReplayPatchTensor);
const hsa = @import("hsa_api.zig");
const kfd_pm4 = @import("rdna_kfd_pm4.zig");
const completion = @import("completer.zig");
const Completer = completion.Completer;
const monotonicNs = completion.monotonicNs;

comptime {
    _ = hsa;
    _ = kfd_pm4;
    _ = completion;
}

const Error = types.Error;
const MathMode = types.MathMode;
const H = *anyopaque;
const alloc = std.heap.c_allocator;
const Ref = std.atomic.Value(usize);
const MAX_SLOTS = types.MAX_METAL_BUFFERS;

/// Default LLVM AMDGPU target CPU for RDNA 4 (Navi 48 / GFX12).
pub const DEFAULT_MCPU: []const u8 = "gfx1201";
/// Default LLVM AMDGPU target CPU for RDNA 3.5 (Strix Halo APU).
pub const STRIX_HALO_MCPU: []const u8 = "gfx1151";
/// RDNA 3.5 / RDNA 4 native wavefront width (Wave32).
pub const WAVE_SIZE: u32 = 32;
/// RDNA 3.5 / RDNA 4 Local Data Share (LDS) per Compute Unit (64 KiB).
pub const LDS_BYTES_PER_CU: u32 = 64 * 1024;
/// RDNA 4 hardware dynamic VGPR allocation support.
pub const SUPPORTS_DYNAMIC_VGPR: bool = true;

const DEFAULT_QUEUE_SIZE: u32 = 4096;
const KERNARG_SLAB_ALIGN: usize = 64;
const KERNARG_SLAB_MIN_BYTES: usize = 64 * 1024;
const STREAM_MAX_POOLED_SLABS: usize = 4;
const STREAM_MAX_POOLED_SIGNALS: usize = 4;
const DEFAULT_DISPATCH_TIMEOUT_NS: u64 = 30 * std.time.ns_per_s;

fn splitIsaBase(isa: []const u8) ?[]const u8 {
    if (isa.len == 0) return null;
    if (std.mem.indexOfScalar(u8, isa, ':')) |sep| {
        const features = isa[sep + 1 ..];
        if (features.len == 0) return null;
        var seg_it = std.mem.splitScalar(u8, features, ':');
        while (seg_it.next()) |seg| {
            if (seg.len == 0) return null;
            for (seg) |c| {
                const ok = (c >= 'a' and c <= 'z') or
                    (c >= '0' and c <= '9') or
                    c == '_' or c == '+' or c == '-';
                if (!ok) return null;
            }
        }
        return isa[0..sep];
    }
    return isa;
}

fn isRdna4Family(isa: []const u8) bool {
    const base = splitIsaBase(isa) orelse return false;
    if (!std.mem.startsWith(u8, base, "gfx12")) return false;
    if (base.len == 5) return true;
    if (base.len != 7) return false;
    if (base[5] < '0' or base[5] > '9') return false;
    const c6 = base[6];
    return (c6 >= '0' and c6 <= '9') or (c6 >= 'a' and c6 <= 'f') or c6 == 'x';
}

/// Explicit RDNA 4 (GFX12) ISA guard.
/// Accepts `"gfx1200"`, `"gfx1201"`, `"gfx1202"`, `"gfx120x"`, and the `"gfx12"` family prefix
/// (with optional HSA target feature suffix such as `":xnack-"`).
/// Explicitly rejects RDNA 1/2/3/3.5 (`gfx10xx`, `gfx11xx`), CDNA (`gfx9xx`), and malformed IDs.
pub fn isSupportedRdna4Isa(isa: []const u8) bool {
    return isRdna4Family(isa);
}

/// Explicit RDNA 3.5 Strix Halo (`gfx1151`) ISA guard.
pub fn isSupportedRdna35Isa(isa: []const u8) bool {
    const base = splitIsaBase(isa) orelse return false;
    return std.mem.eql(u8, base, "gfx1151");
}

/// Direct ROCr HSA ISA guard: accepts both RDNA 3.5 Strix Halo (`gfx1151`) and RDNA 4 (`gfx12*`).
/// Explicitly rejects RDNA 1/2/3 (`gfx10*`, `gfx1100`), CDNA (`gfx9*`), and malformed IDs.
pub fn isSupportedRdnaHsaIsa(isa: []const u8) bool {
    return isSupportedRdna35Isa(isa) or isRdna4Family(isa);
}

/// Returns true when the ISA is a unified-memory APU (Strix Halo `gfx1151`).
pub fn isUnifiedApuIsa(isa: []const u8) bool {
    return isSupportedRdna35Isa(isa);
}

fn as(comptime T: type, p: H) *T {
    return @ptrCast(@alignCast(p));
}

fn retain(p: anytype) void {
    _ = p.refs.fetchAdd(1, .monotonic);
}

fn release(p: anytype) void {
    if (p.refs.fetchSub(1, .acq_rel) == 1) {
        p.destroy();
        alloc.destroy(p);
    }
}

fn hasElfMagic(bytes: []const u8) bool {
    return bytes.len >= 4 and bytes[0] == 0x7f and bytes[1] == 'E' and bytes[2] == 'L' and bytes[3] == 'F';
}

fn formatPciBdf(out: *[32]u8, domain: u32, bdfid: u32) usize {
    const bus: u32 = (bdfid >> 8) & 0xFF;
    const dev: u32 = (bdfid >> 3) & 0x1F;
    const func: u32 = bdfid & 0x7;
    const s = std.fmt.bufPrint(out, "{x:0>4}:{x:0>2}:{x:0>2}.{x}", .{ domain & 0xFFFF, bus, dev, func }) catch return 0;
    return s.len;
}

// ============================================================================
// Device & Precompiled HSACO Archive Cache
// ============================================================================

const LoadedArchive = struct {
    refs: Ref = .init(1),
    d: *Device,
    reader: hsa.CodeObjectReader = .{},
    executable: hsa.Executable = .{},
    kfd_mod: ?*kfd_pm4.HsacoModule = null,
    owned_by_device: bool = false,
    source_ptr: ?[*]const u8 = null,
    source_len: usize = 0,

    fn destroy(a: *LoadedArchive) void {
        if (a.d.isLost()) {
            // The GPU may still run this code.
        } else if (a.kfd_mod) |mod| {
            a.d.kfd.?.destroyHsaco(mod);
        } else {
            _ = a.d.rt.hsa_executable_destroy(a.executable);
            _ = a.d.rt.hsa_code_object_reader_destroy(a.reader);
        }
        if (!a.owned_by_device) {
            release(a.d);
        }
    }
};

const RegisteredEntry = struct {
    source_sha256: [32]u8,
    math_mode: i32,
    archive: *LoadedArchive,
};

const Device = struct {
    refs: Ref = .init(1),
    lib_image: ?plugin_boundary.Image = null,
    rt: hsa.HsaRuntime = undefined,
    kfd: ?*kfd_pm4.Context = null,
    gpu: hsa.Agent = .{},
    cpu: hsa.Agent = .{},
    kernarg_region: hsa.Region = .{},
    coarse_pool: hsa.AmdMemoryPool = .{},
    host_fine_pool: ?hsa.AmdMemoryPool = null,
    has_unified_memory: bool = false,
    dispatch_timeout_ns: u64 = DEFAULT_DISPATCH_TIMEOUT_NS,
    max_threads_per_block: u32 = 1024,
    warp_size: u32 = WAVE_SIZE,
    arch_buf: [64]u8 = @splat(0),
    arch_len: usize = 0,
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    archives: std.ArrayList(*LoadedArchive) = .empty,
    entries: std.ArrayList(RegisteredEntry) = .empty,
    /// The GPU may still run a command or a copy that ended without proof.
    lost: std.atomic.Value(bool) = .init(false),

    fn isLost(d: *const Device) bool {
        return d.lost.load(.acquire);
    }

    /// The device keeps one reference to itself, so `destroy` never takes its memory from the GPU.
    fn markLost(d: *Device) void {
        if (!d.lost.swap(true, .acq_rel)) retain(d);
    }

    fn failIfLost(d: *const Device) Error!void {
        if (d.isLost()) {
            return hsa.fail(Error.CommandBufferExecutionFailed, "this device is lost: the GPU did not finish earlier work in time (restart the process)", .{});
        }
    }

    fn destroy(d: *Device) void {
        d.entries.deinit(alloc);
        for (d.archives.items) |a| {
            release(a);
        }
        d.archives.deinit(alloc);
        if (d.kfd) |kfd| {
            kfd.deinit();
            d.kfd = null;
        } else {
            _ = d.rt.hsa_shut_down();
        }
        if (d.lib_image) |img| {
            // Keep libhsa-runtime64 resident once hsa_init has run (process-lifetime shared lib).
            _ = img;
        }
    }

    fn loadExecutable(d: *Device, hsaco_bytes: []const u8) Error!struct { reader: hsa.CodeObjectReader, exe: hsa.Executable } {
        if (!hasElfMagic(hsaco_bytes)) {
            return hsa.fail(Error.PipelineCompileFailed, "HSACO payload missing ELF magic (len={d})", .{hsaco_bytes.len});
        }
        var reader: hsa.CodeObjectReader = .{};
        if (d.rt.hsa_code_object_reader_create_from_memory(hsaco_bytes.ptr, hsaco_bytes.len, &reader) != .success) {
            return hsa.fail(Error.PipelineCompileFailed, "hsa_code_object_reader_create_from_memory failed", .{});
        }
        errdefer _ = d.rt.hsa_code_object_reader_destroy(reader);

        var exe: hsa.Executable = .{};
        if (d.rt.hsa_executable_create_alt(.full, .default, null, &exe) != .success) {
            return hsa.fail(Error.PipelineCompileFailed, "hsa_executable_create_alt failed", .{});
        }
        errdefer _ = d.rt.hsa_executable_destroy(exe);

        if (d.rt.hsa_executable_load_agent_code_object(exe, d.gpu, reader, null, null) != .success) {
            return hsa.fail(Error.PipelineCompileFailed, "hsa_executable_load_agent_code_object failed", .{});
        }
        if (d.rt.hsa_executable_freeze(exe, null) != .success) {
            return hsa.fail(Error.PipelineCompileFailed, "hsa_executable_freeze failed", .{});
        }
        return .{ .reader = reader, .exe = exe };
    }

    fn findRegisteredArchive(d: *Device, source_sha256: [32]u8, mode: MathMode) ?*LoadedArchive {
        const want_mode: i32 = @backingInt(mode);
        _ = std.c.pthread_mutex_lock(&d.mu);
        defer _ = std.c.pthread_mutex_unlock(&d.mu);
        for (d.entries.items) |e| {
            if (e.math_mode == want_mode and std.mem.eql(u8, &e.source_sha256, &source_sha256)) {
                retain(e.archive);
                return e.archive;
            }
        }
        return null;
    }
};

/// Initialize an RDNA HSA device handle using an explicit `HsaRuntime` function table.
/// Production `deviceInitDefault` passes the dynamically loaded `libhsa-runtime64.so` table;
/// headless CI tests pass a mock `HsaRuntime` table to exercise the full backend deterministically.
pub fn initWithRuntime(
    rt: hsa.HsaRuntime,
    lib_image: ?plugin_boundary.Image,
    cfg: hal.BackendConfig,
    out_info: *hal.DeviceInfo,
) Error!H {
    hsa.clearError();
    const decoded = try decodeAndValidateRdnaConfig(cfg);
    if (rt.hsa_init() != .success) {
        return hsa.fail(Error.BackendUnavailable, "hsa_init failed", .{});
    }
    errdefer _ = rt.hsa_shut_down();

    const AgentSearch = struct {
        rt: *const hsa.HsaRuntime,
        target_gpu_ord: ?u8 = null,
        gpu_seen: usize = 0,
        target_matched: bool = false,
        target_unsupported_isa: bool = false,
        gpu: hsa.Agent = .{},
        cpu: hsa.Agent = .{},
        isa_buf: [64]u8 = @splat(0),
        isa_len: usize = 0,
        saw_any_gpu: bool = false,

        fn cb(a: hsa.Agent, data: ?*anyopaque) callconv(.c) hsa.Status {
            const self: *@This() = @ptrCast(@alignCast(data.?));
            var dtype: hsa.DeviceType = .cpu;
            if (self.rt.hsa_agent_get_info(a, .device, &dtype) != .success) return .success;
            if (dtype == .cpu and self.cpu.handle == 0) {
                self.cpu = a;
            } else if (dtype == .gpu) {
                self.saw_any_gpu = true;
                const cur_ord = self.gpu_seen;
                self.gpu_seen += 1;
                var name_buf: [64]u8 = @splat(0);
                if (self.rt.hsa_agent_get_info(a, .name, &name_buf) != .success) return .success;
                const isa = std.mem.sliceTo(&name_buf, 0);
                if (self.target_gpu_ord) |want| {
                    if (cur_ord == want) {
                        self.target_matched = true;
                        if (isSupportedRdnaHsaIsa(isa)) {
                            self.gpu = a;
                            self.isa_buf = name_buf;
                            self.isa_len = isa.len;
                        } else {
                            self.target_unsupported_isa = true;
                        }
                    }
                } else if (self.gpu.handle == 0 and isSupportedRdnaHsaIsa(isa)) {
                    self.gpu = a;
                    self.isa_buf = name_buf;
                    self.isa_len = isa.len;
                }
            }
            return .success;
        }
    };

    var asearch: AgentSearch = .{ .rt = &rt, .target_gpu_ord = decoded.aql_ordinal };
    const iter_st = rt.hsa_iterate_agents(AgentSearch.cb, &asearch);
    if (iter_st != .success and iter_st != .info_break) {
        return hsa.fail(Error.BackendUnavailable, "hsa_iterate_agents failed", .{});
    }
    if (!asearch.saw_any_gpu) {
        return hsa.fail(Error.BackendUnavailable, "no HSA GPU agent discovered", .{});
    }
    if (decoded.aql_ordinal) |want| {
        if (!asearch.target_matched) {
            return hsa.fail(
                Error.BackendUnavailable,
                "HIP_VISIBLE_DEVICES selected GPU ordinal {d}, but only {d} HSA GPU agent(s) are visible",
                .{ want, asearch.gpu_seen },
            );
        }
        if (asearch.target_unsupported_isa) {
            return hsa.fail(
                Error.UnsupportedOperation,
                "selected HSA GPU agent (ordinal {d}) is not a supported RDNA 3.5 (gfx1151) or RDNA 4 (gfx12*) GPU",
                .{want},
            );
        }
    }
    if (asearch.gpu.handle == 0) {
        return hsa.fail(Error.UnsupportedOperation, "no supported RDNA 3.5 (gfx1151) or RDNA 4 (gfx12*) HSA GPU agent found", .{});
    }
    if (asearch.cpu.handle == 0) {
        return hsa.fail(Error.BackendUnavailable, "no HSA CPU agent discovered", .{});
    }

    const KernargSearch = struct {
        rt: *const hsa.HsaRuntime,
        region: hsa.Region = .{},

        fn cb(r: hsa.Region, data: ?*anyopaque) callconv(.c) hsa.Status {
            const self: *@This() = @ptrCast(@alignCast(data.?));
            var seg: u32 = 0xFFFF_FFFF;
            if (self.rt.hsa_region_get_info(r, .segment, &seg) != .success) return .success;
            if (seg != hsa.REGION_SEGMENT_GLOBAL) return .success;
            var flags: u32 = 0;
            if (self.rt.hsa_region_get_info(r, .global_flags, &flags) != .success) return .success;
            if ((flags & hsa.REGION_GLOBAL_FLAG_KERNARG) != 0) {
                self.region = r;
                return .info_break;
            }
            return .success;
        }
    };

    var ksearch: KernargSearch = .{ .rt = &rt };
    const r_st = rt.hsa_agent_iterate_regions(asearch.gpu, KernargSearch.cb, &ksearch);
    if ((r_st != .success and r_st != .info_break) or ksearch.region.handle == 0) {
        return hsa.fail(Error.BackendUnavailable, "no HSA kernarg region on GPU agent", .{});
    }

    const GpuPoolSearch = struct {
        rt: *const hsa.HsaRuntime,
        coarse: hsa.AmdMemoryPool = .{},
        coarse_found: bool = false,
        coarse_size: usize = 0,
        coarse_all_access: bool = false,

        fn cb(p: hsa.AmdMemoryPool, data: ?*anyopaque) callconv(.c) hsa.Status {
            const self: *@This() = @ptrCast(@alignCast(data.?));
            var seg: hsa.AmdSegment = @fromBackingInt(@as(u32, 0xFFFF_FFFF));
            if (self.rt.hsa_amd_memory_pool_get_info(p, .segment, &seg) != .success) return .success;
            if (seg != .global) return .success;
            var flags: u32 = 0;
            if (self.rt.hsa_amd_memory_pool_get_info(p, .global_flags, &flags) != .success) return .success;
            if (!self.coarse_found and (flags & hsa.AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) != 0) {
                var sz: usize = 0;
                _ = self.rt.hsa_amd_memory_pool_get_info(p, .size, &sz);
                var all_acc: bool = false;
                _ = self.rt.hsa_amd_memory_pool_get_info(p, .accessible_by_all, &all_acc);
                self.coarse = p;
                self.coarse_size = sz;
                self.coarse_all_access = all_acc;
                self.coarse_found = true;
                return .info_break;
            }
            return .success;
        }
    };

    var psearch: GpuPoolSearch = .{ .rt = &rt };
    const p_st = rt.hsa_amd_agent_iterate_memory_pools(asearch.gpu, GpuPoolSearch.cb, &psearch);
    if ((p_st != .success and p_st != .info_break) or !psearch.coarse_found) {
        return hsa.fail(Error.BackendUnavailable, "no coarse-grained global HSA memory pool on GPU agent", .{});
    }

    const CpuPoolSearch = struct {
        rt: *const hsa.HsaRuntime,
        fine: ?hsa.AmdMemoryPool = null,

        fn cb(p: hsa.AmdMemoryPool, data: ?*anyopaque) callconv(.c) hsa.Status {
            const self: *@This() = @ptrCast(@alignCast(data.?));
            var seg: hsa.AmdSegment = @fromBackingInt(@as(u32, 0xFFFF_FFFF));
            if (self.rt.hsa_amd_memory_pool_get_info(p, .segment, &seg) != .success) return .success;
            if (seg != .global) return .success;
            var flags: u32 = 0;
            if (self.rt.hsa_amd_memory_pool_get_info(p, .global_flags, &flags) != .success) return .success;
            if ((flags & hsa.AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED) != 0) {
                self.fine = p;
                return .info_break;
            }
            return .success;
        }
    };

    var csearch: CpuPoolSearch = .{ .rt = &rt };
    _ = rt.hsa_amd_agent_iterate_memory_pools(asearch.cpu, CpuPoolSearch.cb, &csearch);

    const isa = asearch.isa_buf[0..asearch.isa_len];
    var wave_size: u32 = 0;
    _ = rt.hsa_agent_get_info(asearch.gpu, .wavefront_size, &wave_size);
    if (wave_size == 0) wave_size = WAVE_SIZE;

    var max_wg: u32 = 0;
    _ = rt.hsa_agent_get_info(asearch.gpu, .workgroup_max_size, &max_wg);
    if (max_wg == 0) max_wg = 1024;

    var cu_count: u32 = 0;
    _ = rt.hsa_agent_get_info(asearch.gpu, .amd_compute_unit_count, &cu_count);

    var prod_buf: [64]u8 = @splat(0);
    const have_prod = rt.hsa_agent_get_info(asearch.gpu, .amd_product_name, &prod_buf) == .success and prod_buf[0] != 0;
    const prod_name = if (have_prod) std.mem.sliceTo(&prod_buf, 0) else isa;

    var bdfid: u32 = 0;
    const have_bdf = rt.hsa_agent_get_info(asearch.gpu, .amd_bdfid, &bdfid) == .success and bdfid != 0;
    var domain: u32 = 0;
    _ = rt.hsa_agent_get_info(asearch.gpu, .amd_domain, &domain);

    const unified = isUnifiedApuIsa(isa) or psearch.coarse_all_access;
    var info: hal.DeviceInfo = .{
        .backend = .rdna4_hsa,
        .memory_size_bytes = psearch.coarse_size,
        .shared_mem_per_block_bytes = LDS_BYTES_PER_CU,
        .max_threads_per_block = max_wg,
        .warp_size = wave_size,
        .api_version = (1 << 16) | 1, // HSA 1.1
        .gpu_core_count = cu_count,
        .has_unified_memory = unified,
        .matrix_accel = if (isRdna4Family(isa)) .amd_rdna4_wmma else .none,
    };
    const nlen = @min(prod_name.len, info.name_buf.len);
    @memcpy(info.name_buf[0..nlen], prod_name[0..nlen]);
    info.name_len = nlen;
    const alen = @min(isa.len, info.arch_name_buf.len);
    @memcpy(info.arch_name_buf[0..alen], isa[0..alen]);
    info.arch_name_len = alen;
    if (have_bdf) {
        info.pci_bus_id_len = formatPciBdf(&info.pci_bus_id_buf, domain, bdfid);
    }

    const d = alloc.create(Device) catch return Error.OutOfMemory;
    d.* = .{
        .lib_image = lib_image,
        .rt = rt,
        .gpu = asearch.gpu,
        .cpu = asearch.cpu,
        .kernarg_region = ksearch.region,
        .coarse_pool = psearch.coarse,
        .host_fine_pool = csearch.fine,
        .has_unified_memory = unified,
        .max_threads_per_block = max_wg,
        .warp_size = wave_size,
        .arch_buf = asearch.isa_buf,
        .arch_len = asearch.isa_len,
    };
    out_info.* = info;
    return d;
}

fn decodeAndValidateRdnaConfig(cfg: hal.BackendConfig) Error!hal.DecodedRdnaConfig {
    if ((cfg.flags & hal.BACKEND_CONFIG_RDNA_RESERVED_MASK) != 0) {
        return hsa.fail(
            Error.InvalidEnvValue,
            "invalid quickrdna4 BackendConfig flags=0x{x}: reserved bits set",
            .{cfg.flags},
        );
    }
    if ((cfg.flags & hal.BACKEND_CONFIG_RDNA_TRANSPORT_MASK) == hal.BACKEND_CONFIG_RDNA_TRANSPORT_UNSPECIFIED) {
        return hsa.fail(
            Error.InvalidEnvValue,
            "quickrdna4 requires host BackendConfig transport flags (flags=0x{x}); update host Quicksilver runtime",
            .{cfg.flags},
        );
    }
    return hal.decodeRdnaBackendConfig(cfg) catch {
        return hsa.fail(
            Error.InvalidEnvValue,
            "invalid quickrdna4 BackendConfig ordinal flags=0x{x}",
            .{cfg.flags},
        );
    };
}

fn deviceInitDefault(cfg: hal.BackendConfig, out_info: *hal.DeviceInfo) Error!H {
    hsa.clearError();
    const decoded = try decodeAndValidateRdnaConfig(cfg);
    const transport = decoded.transport;
    if (transport != .aql) {
        const dev_ord_opt: ?c_int = switch (decoded.visible) {
            .any => -1,
            .ordinal => |ord| @intCast(ord),
            .non_numeric => blk_nonnum: {
                if (transport == .pm4) {
                    return hsa.fail(Error.InvalidEnvValue, "QUICKSILVER_RDNA_BACKEND=pm4 requires numeric ROCR_VISIBLE_DEVICES ordinal", .{});
                }
                break :blk_nonnum null;
            },
        };
        if (dev_ord_opt) |dev_ord| {
            var acquired_vm = false;
            const kfd_opt = kfd_pm4.Context.tryInitOrdinal(dev_ord, out_info, &acquired_vm) catch |err| {
                std.log.warn("rdna4_hsa: direct KFD PM4 init failed (acquired_vm={}, err={s}): {s}", .{ acquired_vm, @errorName(err), hsa.lastError() });
                // Once AMDKFD_IOC_ACQUIRE_VM has bound the process mm_struct, ROCr hsa_init() cannot
                // acquire the VM (returns HSA_STATUS_ERROR_OUT_OF_RESOURCES); fail closed with the clear PM4 error.
                if (acquired_vm and transport == .auto) {
                    var detail_buf: [512]u8 = undefined;
                    const prev = hsa.lastError();
                    const n = @min(prev.len, detail_buf.len);
                    @memcpy(detail_buf[0..n], prev[0..n]);
                    return hsa.fail(err, "direct KFD PM4 init failed after AMDKFD_IOC_ACQUIRE_VM (ROCr fallback unavailable in this process; set QUICKSILVER_RDNA_BACKEND=aql to use ROCr HSA): {s}", .{detail_buf[0..n]});
                }
                if (transport == .pm4 or acquired_vm) return err;
                return initWithLiveHsa(cfg, out_info);
            };
            if (kfd_opt) |kfd| {
                errdefer kfd.deinit();
                const d = alloc.create(Device) catch return Error.OutOfMemory;
                var arch_buf: [64]u8 = @splat(0);
                const arch_len = @min(out_info.arch_name_len, arch_buf.len);
                @memcpy(arch_buf[0..arch_len], out_info.arch_name_buf[0..arch_len]);
                d.* = .{
                    .kfd = kfd,
                    .has_unified_memory = out_info.has_unified_memory,
                    .max_threads_per_block = out_info.max_threads_per_block,
                    .warp_size = out_info.warp_size,
                    .arch_buf = arch_buf,
                    .arch_len = arch_len,
                };
                return d;
            }
            if (transport == .pm4) {
                return hsa.fail(Error.BackendUnavailable, "QUICKSILVER_RDNA_BACKEND=pm4 requested but direct /dev/kfd PM4 is unavailable on this host/GPU", .{});
            }
        }
    }
    return initWithLiveHsa(cfg, out_info);
}

fn initWithLiveHsa(cfg: hal.BackendConfig, out_info: *hal.DeviceInfo) Error!H {
    const opened = try hsa.openLiveRuntime();
    return initWithRuntime(opened.rt, opened.image, cfg, out_info) catch |err| {
        plugin_boundary.closeUnused(opened.image);
        return err;
    };
}

fn deviceRelease(p: H) void {
    release(as(Device, p));
}

fn deviceArchName(p: H, out: []u8) []const u8 {
    if (out.len == 0) return "";
    const d = as(Device, p);
    const n = @min(d.arch_len, out.len);
    @memcpy(out[0..n], d.arch_buf[0..n]);
    return out[0..n];
}

// ============================================================================
// Stream (HSA AQL Queue)
// ============================================================================

const KernargSlab = struct {
    ptr: *anyopaque,
    cap: usize,
    kfd_alloc: kfd_pm4.GpuAlloc = .{ .va = 0, .size = 0, .handle = 0, .cpu_mapped = false },
};

const Stream = struct {
    const COPY_STAGE_MIN_BYTES: usize = 64 * 1024;
    const COPY_STAGE_MAX_BYTES: usize = 16 * 1024 * 1024;

    refs: Ref = .init(1),
    d: *Device,
    queue: ?*hsa.Queue = null,
    completer: *Completer,
    /// Guards AQL ring publication (held across a streaming command buffer from begin to commit/dispose).
    submit_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    /// Non-zero thread tag of the thread currently holding `submit_mu` for an open streaming CB (0 = none).
    stream_owner_tid: std.atomic.Value(u64) = .init(0),
    /// Leaf mutex guarding `free_slabs` and `free_signals` (never taken in reverse order with `submit_mu`).
    pool_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    free_slabs: std.ArrayList(KernargSlab) = .empty,
    free_signals: std.ArrayList(hsa.Signal) = .empty,
    copy_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    copy_stage_ptr: ?*anyopaque = null,
    copy_stage_cap: usize = 0,
    copy_sig: ?hsa.Signal = null,

    fn currentThreadTag() u64 {
        const raw: u64 = @intCast(std.Thread.getCurrentId());
        return if (raw == 0) std.math.maxInt(u64) else raw;
    }

    fn acquireKernargSlab(s: *Stream, min_bytes: usize) Error!KernargSlab {
        _ = std.c.pthread_mutex_lock(&s.pool_mu);
        defer _ = std.c.pthread_mutex_unlock(&s.pool_mu);
        // Best-fit reuse of an idle kernarg slab on this stream (0 ROCr allocs in steady state).
        var best_idx: ?usize = null;
        var best_cap: usize = std.math.maxInt(usize);
        for (s.free_slabs.items, 0..) |slab, i| {
            if (slab.cap >= min_bytes and slab.cap < best_cap) {
                best_cap = slab.cap;
                best_idx = i;
            }
        }
        if (best_idx) |idx| {
            return s.free_slabs.swapRemove(idx);
        }
        const cap = std.mem.alignForward(usize, @max(min_bytes, KERNARG_SLAB_MIN_BYTES), KERNARG_SLAB_MIN_BYTES);
        if (s.d.kfd) |kfd| {
            const mem = try kfd.allocGpuMem(cap, kfd_pm4.KFD_ALLOC_GTT_COHERENT);
            return .{ .ptr = @ptrFromInt(mem.va), .cap = mem.size, .kfd_alloc = mem };
        }
        var ptr: ?*anyopaque = null;
        if (s.d.rt.hsa_memory_allocate(s.d.kernarg_region, cap, &ptr) != .success or ptr == null) {
            return hsa.fail(Error.CommandBufferCommitFailed, "hsa_memory_allocate(kernarg slab {d} B) failed", .{cap});
        }
        return .{ .ptr = ptr.?, .cap = cap };
    }

    /// Only for a slab that the GPU is proven done with.
    fn releaseKernargSlab(s: *Stream, slab: KernargSlab) void {
        _ = std.c.pthread_mutex_lock(&s.pool_mu);
        defer _ = std.c.pthread_mutex_unlock(&s.pool_mu);
        if (s.free_slabs.items.len < STREAM_MAX_POOLED_SLABS) {
            s.free_slabs.append(alloc, slab) catch {
                if (s.d.kfd) |kfd| kfd.freeGpuMem(slab.kfd_alloc) else _ = s.d.rt.hsa_memory_free(slab.ptr);
            };
        } else {
            if (s.d.kfd) |kfd| kfd.freeGpuMem(slab.kfd_alloc) else _ = s.d.rt.hsa_memory_free(slab.ptr);
        }
    }

    fn acquireSignal(s: *Stream) Error!hsa.Signal {
        _ = std.c.pthread_mutex_lock(&s.pool_mu);
        defer _ = std.c.pthread_mutex_unlock(&s.pool_mu);
        if (s.free_signals.items.len > 0) {
            const sig = s.free_signals.pop().?;
            s.d.rt.hsa_signal_store_screlease(sig, 1);
            return sig;
        }
        var sig: hsa.Signal = .{};
        if (s.d.rt.hsa_signal_create(1, 0, null, &sig) != .success) {
            return hsa.fail(Error.CommandBufferCommitFailed, "hsa_signal_create failed for command buffer", .{});
        }
        return sig;
    }

    fn releaseSignal(s: *Stream, sig: hsa.Signal) void {
        _ = std.c.pthread_mutex_lock(&s.pool_mu);
        defer _ = std.c.pthread_mutex_unlock(&s.pool_mu);
        if (s.free_signals.items.len < STREAM_MAX_POOLED_SIGNALS) {
            s.free_signals.append(alloc, sig) catch {
                _ = s.d.rt.hsa_signal_destroy(sig);
            };
        } else {
            _ = s.d.rt.hsa_signal_destroy(sig);
        }
    }

    fn acquireCopyStageLocked(s: *Stream, min_bytes: usize) Error!*anyopaque {
        const need = @min(std.mem.alignForward(usize, @max(min_bytes, COPY_STAGE_MIN_BYTES), 4096), COPY_STAGE_MAX_BYTES);
        if (s.copy_stage_ptr) |ptr| {
            if (s.copy_stage_cap >= need) return ptr;
        }
        const hpool = s.d.host_fine_pool orelse {
            return hsa.fail(Error.UnsupportedOperation, "discrete VRAM copy requires a host fine-grained staging pool", .{});
        };
        var stage_opt: ?*anyopaque = null;
        if (s.d.rt.hsa_amd_memory_pool_allocate(hpool, need, 0, &stage_opt) != .success or stage_opt == null) {
            return hsa.fail(Error.BufferAllocFailed, "DMA staging alloc failed (bytes={d})", .{need});
        }
        const new_stage = stage_opt.?;
        const gpu_agents = [_]hsa.Agent{s.d.gpu};
        if (s.d.rt.hsa_amd_agents_allow_access(1, &gpu_agents, null, new_stage) != .success) {
            _ = s.d.rt.hsa_amd_memory_pool_free(new_stage);
            return hsa.fail(Error.BufferAllocFailed, "hsa_amd_agents_allow_access failed for DMA stage", .{});
        }
        if (s.copy_stage_ptr) |old| {
            _ = s.d.rt.hsa_amd_memory_pool_free(old);
        }
        s.copy_stage_ptr = new_stage;
        s.copy_stage_cap = need;
        return new_stage;
    }

    fn acquireCopySignalLocked(s: *Stream) Error!hsa.Signal {
        if (s.copy_sig) |sig| {
            s.d.rt.hsa_signal_store_screlease(sig, 1);
            return sig;
        }
        var sig: hsa.Signal = .{};
        if (s.d.rt.hsa_signal_create(1, 0, null, &sig) != .success) {
            return hsa.fail(Error.CommandBufferExecutionFailed, "hsa_signal_create failed for async copy", .{});
        }
        s.copy_sig = sig;
        return sig;
    }

    fn asyncCopyLocked(s: *Stream, dst: *anyopaque, dst_agent: hsa.Agent, src: *const anyopaque, src_agent: hsa.Agent, len: usize) Error!void {
        try s.d.failIfLost();
        const sig = try s.acquireCopySignalLocked();
        if (s.d.rt.hsa_amd_memory_async_copy(dst, dst_agent, src, src_agent, len, 0, null, sig) != .success) {
            return hsa.fail(Error.CommandBufferExecutionFailed, "hsa_amd_memory_async_copy failed", .{});
        }
        if (!waitSignalWithDeadline(s.d, sig, monotonicNs(), .blocked)) {
            s.d.markLost();
            // Abandon BOTH stage and signal on timeout because DMA may still reference them.
            s.copy_stage_ptr = null;
            s.copy_stage_cap = 0;
            s.copy_sig = null;
            return hsa.fail(Error.CommandBufferExecutionFailed, "hsa_amd_memory_async_copy timed out", .{});
        }
    }

    fn destroy(s: *Stream) void {
        s.completer.unref();
        defer release(s.d);
        if (s.d.isLost()) return;
        if (s.copy_stage_ptr) |stage| {
            _ = s.d.rt.hsa_amd_memory_pool_free(stage);
        }
        if (s.copy_sig) |sig| {
            _ = s.d.rt.hsa_signal_destroy(sig);
        }
        for (s.free_slabs.items) |slab| {
            if (s.d.kfd) |kfd| kfd.freeGpuMem(slab.kfd_alloc) else _ = s.d.rt.hsa_memory_free(slab.ptr);
        }
        s.free_slabs.deinit(alloc);
        for (s.free_signals.items) |sig| {
            _ = s.d.rt.hsa_signal_destroy(sig);
        }
        s.free_signals.deinit(alloc);
        if (s.queue) |q| {
            _ = s.d.rt.hsa_queue_destroy(q);
        }
    }
};

fn startCompleter() Error!*Completer {
    return Completer.start() catch |err| switch (err) {
        error.OutOfMemory => return Error.OutOfMemory,
        error.ThreadStartFailed => return hsa.fail(Error.QueueCreateFailed, "cannot start the RDNA completion thread", .{}),
    };
}

fn clampedQueueSize(desired: u32, agent_max: u32) u32 {
    if (agent_max == 0 or agent_max >= desired) return desired;
    // Largest power of two <= agent_max (HSA requires power-of-two ring sizes).
    const shift: u5 = @intCast(31 - @clz(agent_max));
    return @as(u32, 1) << shift;
}

fn streamCreate(p: H) Error!H {
    const d = as(Device, p);
    if (d.kfd != null) {
        const s = alloc.create(Stream) catch return Error.OutOfMemory;
        errdefer alloc.destroy(s);
        const completer = try startCompleter();
        retain(d);
        s.* = .{ .d = d, .completer = completer };
        return s;
    }
    var agent_max_q: u32 = 0;
    _ = d.rt.hsa_agent_get_info(d.gpu, .queue_max_size, &agent_max_q);
    const req_q_size = clampedQueueSize(DEFAULT_QUEUE_SIZE, agent_max_q);
    var q_opt: ?*hsa.Queue = null;
    if (d.rt.hsa_queue_create(
        d.gpu,
        req_q_size,
        .single,
        null,
        null,
        std.math.maxInt(u32),
        std.math.maxInt(u32),
        &q_opt,
    ) != .success or q_opt == null) {
        return hsa.fail(Error.QueueCreateFailed, "hsa_queue_create failed", .{});
    }
    const queue = q_opt.?;
    errdefer _ = d.rt.hsa_queue_destroy(queue);
    if (queue.size == 0 or !std.math.isPowerOfTwo(queue.size) or queue.base_address == null) {
        return hsa.fail(Error.QueueCreateFailed, "hsa_queue_create returned invalid ring geometry", .{});
    }
    const s = alloc.create(Stream) catch return Error.OutOfMemory;
    errdefer alloc.destroy(s);
    const completer = try startCompleter();
    retain(d);
    s.* = .{ .d = d, .queue = queue, .completer = completer };
    return s;
}

fn streamRelease(p: H) void {
    const s = as(Stream, p);
    s.completer.stop();
    release(s);
}

// ============================================================================
// Buffers & H2D / D2H Transfers
// ============================================================================

const BackingKind = enum(u8) {
    pool_alloc,
    locked_host,
    kfd_mem,
};

const Buffer = struct {
    refs: Ref = .init(1),
    d: *Device,
    kind: BackingKind,
    raw_ptr: *anyopaque,
    dev_addr: u64,
    host_ptr: ?[*]u8,
    len: usize,
    domain: hal.MemoryDomain,
    kfd_alloc: kfd_pm4.GpuAlloc = .{ .va = 0, .size = 0, .handle = 0, .cpu_mapped = false },

    fn destroy(b: *Buffer) void {
        defer release(b.d);
        if (b.d.isLost()) return;
        switch (b.kind) {
            .pool_alloc => _ = b.d.rt.hsa_amd_memory_pool_free(b.raw_ptr),
            .locked_host => _ = b.d.rt.hsa_amd_memory_unlock(b.raw_ptr),
            .kfd_mem => b.d.kfd.?.freeGpuMem(b.kfd_alloc),
        }
    }

    fn range(b: *const Buffer, d: *const Device, off: usize, span: usize) Error!u64 {
        if (b.d != d or off > b.len or span > b.len - off) return Error.InvalidShape;
        return b.dev_addr + off;
    }
};

fn bufferAlloc(p: H, len: usize, domain: hal.MemoryDomain) Error!hal.RawBuffer {
    if (len == 0) return Error.InvalidShape;
    const d = as(Device, p);
    if (d.kfd) |kfd| {
        const flags: u32 = switch (domain) {
            .host_pinned => kfd_pm4.KFD_ALLOC_GTT_COHERENT,
            .unified_shared, .device_local => kfd_pm4.KFD_ALLOC_VRAM_PUBLIC,
        };
        const mem = try kfd.allocGpuMem(len, flags);
        errdefer kfd.freeGpuMem(mem);
        const host_ptr: [*]u8 = @ptrFromInt(mem.va);
        const b = alloc.create(Buffer) catch return Error.OutOfMemory;
        retain(d);
        b.* = .{
            .d = d,
            .kind = .kfd_mem,
            .raw_ptr = @ptrFromInt(mem.va),
            .dev_addr = mem.va,
            .host_ptr = host_ptr,
            .len = len,
            .domain = domain,
            .kfd_alloc = mem,
        };
        return .{
            .raw = b,
            .host_ptr = host_ptr,
            .len = len,
            .domain = domain,
        };
    }
    const alloc_len = std.mem.alignForward(usize, @max(len, 64), 64);

    const pool: hsa.AmdMemoryPool = switch (domain) {
        .unified_shared, .device_local => d.coarse_pool,
        .host_pinned => d.host_fine_pool orelse if (d.has_unified_memory) d.coarse_pool else return Error.UnsupportedOperation,
    };

    var ptr_opt: ?*anyopaque = null;
    if (d.rt.hsa_amd_memory_pool_allocate(pool, alloc_len, 0, &ptr_opt) != .success or ptr_opt == null) {
        return hsa.fail(Error.BufferAllocFailed, "hsa_amd_memory_pool_allocate failed (bytes={d})", .{alloc_len});
    }
    const raw_ptr = ptr_opt.?;
    errdefer _ = d.rt.hsa_amd_memory_pool_free(raw_ptr);

    var host_ptr: ?[*]u8 = null;
    switch (domain) {
        .unified_shared => {
            const agents = [_]hsa.Agent{d.cpu};
            if (d.rt.hsa_amd_agents_allow_access(1, &agents, null, raw_ptr) != .success) {
                return hsa.fail(Error.BufferAllocFailed, "hsa_amd_agents_allow_access(cpu) failed", .{});
            }
            host_ptr = @ptrCast(raw_ptr);
        },
        .device_local => {
            if (d.has_unified_memory) {
                const agents = [_]hsa.Agent{d.cpu};
                if (d.rt.hsa_amd_agents_allow_access(1, &agents, null, raw_ptr) == .success) {
                    host_ptr = @ptrCast(raw_ptr);
                }
            }
        },
        .host_pinned => {
            const agents = [_]hsa.Agent{d.gpu};
            if (d.rt.hsa_amd_agents_allow_access(1, &agents, null, raw_ptr) != .success) {
                return hsa.fail(Error.BufferAllocFailed, "hsa_amd_agents_allow_access(gpu) failed", .{});
            }
            host_ptr = @ptrCast(raw_ptr);
        },
    }

    const b = alloc.create(Buffer) catch return Error.OutOfMemory;
    retain(d);
    b.* = .{
        .d = d,
        .kind = .pool_alloc,
        .raw_ptr = raw_ptr,
        .dev_addr = @intFromPtr(raw_ptr),
        .host_ptr = host_ptr,
        .len = len,
        .domain = domain,
    };
    return .{
        .raw = b,
        .host_ptr = host_ptr,
        .len = len,
        .domain = domain,
    };
}

fn bufferWrapHostNoCopy(p: H, aligned_ptr: H, aligned_len: usize) Error!H {
    if (aligned_len == 0) return Error.InvalidShape;
    const d = as(Device, p);
    if (d.kfd != null) return Error.UnsupportedOperation;
    var gpu_agents = [_]hsa.Agent{d.gpu};
    var agent_ptr_opt: ?*anyopaque = null;
    if (d.rt.hsa_amd_memory_lock(aligned_ptr, aligned_len, &gpu_agents, 1, &agent_ptr_opt) != .success or agent_ptr_opt == null) {
        return hsa.fail(Error.BufferAllocFailed, "hsa_amd_memory_lock failed (bytes={d})", .{aligned_len});
    }
    const b = alloc.create(Buffer) catch {
        _ = d.rt.hsa_amd_memory_unlock(aligned_ptr);
        return Error.OutOfMemory;
    };
    retain(d);
    b.* = .{
        .d = d,
        .kind = .locked_host,
        .raw_ptr = aligned_ptr,
        .dev_addr = @intFromPtr(agent_ptr_opt.?),
        .host_ptr = @ptrCast(aligned_ptr),
        .len = aligned_len,
        .domain = .unified_shared,
    };
    return b;
}

fn bufferRetain(p: H) ?H {
    retain(as(Buffer, p));
    return p;
}

fn bufferRelease(p: H) void {
    release(as(Buffer, p));
}

/// Asks for the signal at least once, also if the time limit since `start_ns` is over or the device is lost.
fn waitSignalWithDeadline(d: *Device, sig: hsa.Signal, start_ns: i128, wait_state: hsa.WaitState) bool {
    const deadline_ns: i128 = if (d.isLost()) start_ns else start_ns + d.dispatch_timeout_ns;
    while (true) {
        const now_ns = monotonicNs();
        const remaining_ns: u64 = if (now_ns < deadline_ns) @intCast(deadline_ns - now_ns) else 0;
        const val = d.rt.hsa_signal_wait_scacquire(sig, .eq, 0, remaining_ns, wait_state);
        if (val == 0) return true;
        if (monotonicNs() >= deadline_ns) return false;
    }
}

fn copyH2D(p: H, dst_raw: H, dst_host_ptr: ?[*]u8, dst_len: usize, dst_off: usize, src: []const u8) Error!void {
    if (dst_off > dst_len or src.len > dst_len - dst_off) return Error.InvalidShape;
    const s = as(Stream, p);
    const b = as(Buffer, dst_raw);
    const dst_addr = try b.range(s.d, dst_off, src.len);
    if (src.len == 0) return;
    try s.d.failIfLost();

    if (dst_host_ptr orelse b.host_ptr) |hp| {
        @memcpy(hp[dst_off .. dst_off + src.len], src);
        return;
    }

    // Discrete device-local VRAM copy via per-stream reusable host fine-grained DMA staging buffer.
    _ = std.c.pthread_mutex_lock(&s.copy_mu);
    defer _ = std.c.pthread_mutex_unlock(&s.copy_mu);
    var off: usize = 0;
    while (off < src.len) {
        const chunk_len = @min(src.len - off, Stream.COPY_STAGE_MAX_BYTES);
        const stage = try s.acquireCopyStageLocked(chunk_len);
        const stage_bytes: [*]u8 = @ptrCast(stage);
        @memcpy(stage_bytes[0..chunk_len], src[off .. off + chunk_len]);
        try s.asyncCopyLocked(@ptrFromInt(dst_addr + off), s.d.gpu, stage, s.d.cpu, chunk_len);
        off += chunk_len;
    }
}

fn copyD2H(p: H, dst: []u8, src_raw: H, src_host_ptr: ?[*]const u8, src_len: usize, src_off: usize) Error!void {
    if (src_off > src_len or dst.len > src_len - src_off) return Error.InvalidShape;
    const s = as(Stream, p);
    const b = as(Buffer, src_raw);
    const src_addr = try b.range(s.d, src_off, dst.len);
    if (dst.len == 0) return;
    try s.d.failIfLost();

    const host_ptr: ?[*]const u8 = src_host_ptr orelse b.host_ptr;
    if (host_ptr) |hp| {
        @memcpy(dst, hp[src_off .. src_off + dst.len]);
        return;
    }

    _ = std.c.pthread_mutex_lock(&s.copy_mu);
    defer _ = std.c.pthread_mutex_unlock(&s.copy_mu);
    var off: usize = 0;
    while (off < dst.len) {
        const chunk_len = @min(dst.len - off, Stream.COPY_STAGE_MAX_BYTES);
        const stage = try s.acquireCopyStageLocked(chunk_len);
        try s.asyncCopyLocked(stage, s.d.cpu, @ptrFromInt(src_addr + off), s.d.gpu, chunk_len);
        const stage_bytes: [*]u8 = @ptrCast(stage);
        @memcpy(dst[off .. off + chunk_len], stage_bytes[0..chunk_len]);
        off += chunk_len;
    }
}

// ============================================================================
// AOT HSACO Registration & Kernel Lookup
// ============================================================================

const Kernel = struct {
    refs: Ref = .init(1),
    d: *Device,
    archive: *LoadedArchive,
    kernel_object: u64,
    group_segment_size: u32,
    private_segment_size: u32,
    kernarg_segment_size: u32,
    kernarg_segment_alignment: u32,
    kfd_desc: kfd_pm4.KernelDesc = .{
        .desc_va = 0,
        .entry_va_shr8 = 0,
        .rsrc1 = 0,
        .rsrc2_base = 0,
        .static_lds = 0,
        .private_seg = 0,
        .kernarg_size = 0,
    },

    fn destroy(k: *Kernel) void {
        release(k.archive);
        release(k.d);
    }
};

fn kernelRegisterPrecompiled(p: H, bytes: []const u8, entries: []const hal.PrecompiledEntry) Error!void {
    const d = as(Device, p);
    if (bytes.len == 0 or entries.len == 0) return Error.PipelineCompileFailed;
    for (entries) |ent| {
        if (ent.lang_ver == 0) return Error.PipelineCompileFailed;
        if (MathMode.fromInt(ent.math_mode) == null) return Error.PipelineCompileFailed;
    }
    var archive: *LoadedArchive = undefined;
    if (d.kfd) |kfd| {
        const mod = try kfd.loadHsaco(bytes);
        errdefer kfd.destroyHsaco(mod);
        archive = alloc.create(LoadedArchive) catch return Error.OutOfMemory;
        archive.* = .{
            .d = d,
            .kfd_mod = mod,
            .owned_by_device = true,
            .source_ptr = bytes.ptr,
            .source_len = bytes.len,
        };
    } else {
        const loaded = try d.loadExecutable(bytes);
        errdefer {
            _ = d.rt.hsa_executable_destroy(loaded.exe);
            _ = d.rt.hsa_code_object_reader_destroy(loaded.reader);
        }

        archive = alloc.create(LoadedArchive) catch return Error.OutOfMemory;
        archive.* = .{
            .d = d,
            .reader = loaded.reader,
            .executable = loaded.exe,
            .owned_by_device = true,
            .source_ptr = bytes.ptr,
            .source_len = bytes.len,
        };
    }

    _ = std.c.pthread_mutex_lock(&d.mu);
    defer _ = std.c.pthread_mutex_unlock(&d.mu);
    d.archives.append(alloc, archive) catch {
        release(archive);
        return Error.OutOfMemory;
    };
    for (entries) |ent| {
        d.entries.append(alloc, .{
            .source_sha256 = ent.source_sha256,
            .math_mode = ent.math_mode,
            .archive = archive,
        }) catch return Error.OutOfMemory;
    }
}

fn kernelCompile(
    p: H,
    lang: hal.KernelLanguage,
    source: []const u8,
    fn_name_z: [:0]const u8,
    mode: MathMode,
) Error!hal.CompiledKernel {
    if (mode.isMetalOnly()) return Error.UnsupportedOperation;
    if (lang != .hsaco) {
        return hsa.fail(Error.UnsupportedOperation, "Direct ROCr HSA accepts AOT HSACO only (got {s})", .{@tagName(lang)});
    }
    if (mode.forbidsPrebuilt()) return Error.PipelineCompileFailed;

    const d = as(Device, p);
    const fn_name: []const u8 = fn_name_z;

    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(source, &digest, .{});

    var archive: *LoadedArchive = undefined;
    if (d.findRegisteredArchive(digest, mode)) |cached| {
        archive = cached;
    } else {
        if (source.len == 0) return Error.PipelineCompileFailed;
        if (d.kfd) |kfd| {
            const mod = try kfd.loadHsaco(source);
            errdefer kfd.destroyHsaco(mod);
            archive = alloc.create(LoadedArchive) catch return Error.OutOfMemory;
            retain(d);
            archive.* = .{
                .d = d,
                .kfd_mod = mod,
            };
        } else {
            const loaded = try d.loadExecutable(source);
            errdefer {
                _ = d.rt.hsa_executable_destroy(loaded.exe);
                _ = d.rt.hsa_code_object_reader_destroy(loaded.reader);
            }
            archive = alloc.create(LoadedArchive) catch return Error.OutOfMemory;
            retain(d);
            archive.* = .{
                .d = d,
                .reader = loaded.reader,
                .executable = loaded.exe,
            };
        }
    }
    errdefer release(archive);

    if (d.kfd != null) {
        const kd = try archive.kfd_mod.?.lookup(fn_name);
        const k = alloc.create(Kernel) catch return Error.OutOfMemory;
        retain(d);
        k.* = .{
            .d = d,
            .archive = archive,
            .kernel_object = kd.desc_va,
            .group_segment_size = kd.static_lds,
            .private_segment_size = kd.private_seg,
            .kernarg_segment_size = kd.kernarg_size,
            .kernarg_segment_alignment = 16,
            .kfd_desc = kd,
        };
        return .{
            .raw = k,
            .max_threads_per_block = d.max_threads_per_block,
            .warp_size = d.warp_size,
            .static_tg_memory_bytes = kd.static_lds,
        };
    }

    var sym_buf: [256]u8 = undefined;
    const sym_z = std.fmt.bufPrintSentinel(&sym_buf, "{s}.kd", .{fn_name}, 0) catch return Error.FunctionNotFound;
    var sym: hsa.ExecutableSymbol = .{};
    if (d.rt.hsa_executable_get_symbol_by_name(archive.executable, sym_z.ptr, &d.gpu, &sym) != .success) {
        return hsa.fail(Error.FunctionNotFound, "HSACO kernel symbol '{s}' not found", .{sym_z});
    }

    var kobj: u64 = 0;
    var grp_sz: u32 = 0;
    var priv_sz: u32 = 0;
    var ka_sz: u32 = 0;
    var ka_align: u32 = 16;
    if (d.rt.hsa_executable_symbol_get_info(sym, .kernel_object, &kobj) != .success or kobj == 0) {
        return hsa.fail(Error.PipelineCompileFailed, "HSACO kernel_object query failed for '{s}'", .{fn_name});
    }
    if (d.rt.hsa_executable_symbol_get_info(sym, .kernel_group_segment_size, &grp_sz) != .success) {
        return hsa.fail(Error.PipelineCompileFailed, "HSACO group_segment_size query failed for '{s}'", .{fn_name});
    }
    if (d.rt.hsa_executable_symbol_get_info(sym, .kernel_private_segment_size, &priv_sz) != .success) {
        return hsa.fail(Error.PipelineCompileFailed, "HSACO private_segment_size query failed for '{s}'", .{fn_name});
    }
    if (d.rt.hsa_executable_symbol_get_info(sym, .kernel_kernarg_segment_size, &ka_sz) != .success) {
        return hsa.fail(Error.PipelineCompileFailed, "HSACO kernarg_segment_size query failed for '{s}'", .{fn_name});
    }
    _ = d.rt.hsa_executable_symbol_get_info(sym, .kernel_kernarg_segment_alignment, &ka_align);
    if (ka_align == 0 or !std.math.isPowerOfTwo(ka_align)) ka_align = 16;

    if (priv_sz != 0) {
        return hsa.fail(Error.PipelineCompileFailed, "HSACO kernel '{s}' has non-zero private_segment_size ({d})", .{ fn_name, priv_sz });
    }
    if (grp_sz > LDS_BYTES_PER_CU) {
        return hsa.fail(Error.PipelineCompileFailed, "HSACO kernel '{s}' static LDS ({d}) exceeds CU limit ({d})", .{ fn_name, grp_sz, LDS_BYTES_PER_CU });
    }

    const k = alloc.create(Kernel) catch return Error.OutOfMemory;
    retain(d);
    k.* = .{
        .d = d,
        .archive = archive,
        .kernel_object = kobj,
        .group_segment_size = grp_sz,
        .private_segment_size = priv_sz,
        .kernarg_segment_size = ka_sz,
        .kernarg_segment_alignment = ka_align,
    };
    return .{
        .raw = k,
        .max_threads_per_block = d.max_threads_per_block,
        .warp_size = d.warp_size,
        .static_tg_memory_bytes = grp_sz,
    };
}

fn kernelRelease(p: H) void {
    release(as(Kernel, p));
}

// ============================================================================
// GPU Timeline Events
// ============================================================================

const Timeline = struct {
    refs: Ref = .init(1),
    d: *Device,
    producer: std.atomic.Value(?*Stream) = .init(null),
    value: std.atomic.Value(u64) = .init(0),

    fn destroy(ev: *Timeline) void {
        if (ev.producer.load(.acquire)) |s| release(s);
        release(ev.d);
    }
};

const SignalReq = struct { event: *Timeline, value: u64 };

fn eventCreate(p: H) Error!H {
    const d = as(Device, p);
    const ev = alloc.create(Timeline) catch return Error.OutOfMemory;
    retain(d);
    ev.* = .{ .d = d };
    return ev;
}

fn eventRelease(p: H) void {
    release(as(Timeline, p));
}

fn eventValue(p: H) u64 {
    return as(Timeline, p).value.load(.acquire);
}

fn eventSignalCpu(p: H, value: u64) void {
    _ = as(Timeline, p).value.fetchMax(value, .release);
}

fn cmdSignalEvent(p: H, raw: H, value: u64) Error!void {
    const c = as(Command, p);
    const ev = as(Timeline, raw);
    if (ev.d != c.stream.d) return Error.UnsupportedOperation;
    c.signals.ensureUnusedCapacity(c.arena.allocator(), 1) catch return Error.OutOfMemory;
    if (ev.producer.cmpxchgStrong(null, c.stream, .acq_rel, .acquire)) |owner| {
        if (owner != c.stream) return Error.UnsupportedOperation;
    } else {
        retain(c.stream);
    }
    retain(ev);
    c.signals.appendAssumeCapacity(.{ .event = ev, .value = value });
}

fn cmdWaitEvent(p: H, raw: H, value: u64) Error!void {
    const c = as(Command, p);
    const ev = as(Timeline, raw);
    if (ev.d != c.stream.d) return Error.UnsupportedOperation;
    if (ev.producer.load(.acquire)) |owner| {
        // Every commit on a stream begins with AQL barrier=1, so same-stream waits
        // are already serialized in queue order and succeed immediately.
        if (owner == c.stream) return;
        if (eventValue(raw) >= value) return;
        return Error.UnsupportedOperation;
    }
    if (eventValue(raw) < value) return Error.UnsupportedOperation;
}

// ============================================================================
// Command Buffer, Compute Encoder, AQL Packet Emission & Replay
// ============================================================================

const STREAM_KERNARG_SLAB_BYTES: usize = 512 * 1024;
const STREAM_KICK_FIRST: u32 = 8;
const STREAM_KICK_MASK: u32 = 31;
const DRAIN_SPIN_NS: u64 = 256 * std.time.ns_per_us;

const SlotArg = struct {
    bound: bool = false,
    is_buffer: bool = false,
    len: u16 = 0,
    inline_buf: [64]u8 = undefined,
    overflow: []const u8 = &.{},

    inline fn slice(self: *const SlotArg) []const u8 {
        return if (self.len <= self.inline_buf.len)
            self.inline_buf[0..self.len]
        else
            self.overflow;
    }
};

const Bindings = struct {
    kernel: ?*Kernel = null,
    slots: [MAX_SLOTS]SlotArg = @splat(.{}),
    shared: u32 = 0,
    concurrent: bool = false,
    barrier_pending: bool = false,
};

const Launch = struct {
    kernel: *Kernel,
    grid_blocks: [3]u32,
    grid_threads: [3]u32,
    block: [3]u16,
    dynamic_lds: u32,
    barrier_before: bool,
    kernarg_bytes: []const u8,
};

const Command = struct {
    refs: Ref = .init(1),
    stream: *Stream,
    arena: std.heap.ArenaAllocator = .init(alloc),
    kernels: std.ArrayList(*Kernel) = .empty,
    buffers: std.ArrayList(*Buffer) = .empty,
    signals: std.ArrayList(SignalReq) = .empty,
    launches: std.ArrayList(Launch) = .empty,
    kernarg_slab: ?KernargSlab = null,
    extra_slabs: std.ArrayList(KernargSlab) = .empty,
    bindings: Bindings = .{},
    completion_signal: hsa.Signal = .{},
    kfd_fence_pos: u64 = 0,
    completed_fn: ?hal.CmdCompletedFn = null,
    completed_ctx: ?*anyopaque = null,
    entry: Completer.Entry = .{ .vt = &entry_vt },
    /// What can prove that the GPU is done with this command.
    end: enum {
        /// No packets: done as soon as all earlier commands are.
        none,
        /// `kfd_fence_pos` or `completion_signal` is in the queue behind the last packet.
        marker,
        /// There are packets in the queue, but no marker.
        unproven,
    } = .none,
    /// `cmdCommitAsync` has seen this command.
    submitted: bool = false,
    /// The commit was accepted: the completer calls the handler, after a proven end also the events.
    committed: bool = false,
    /// The completer ends this command.
    queued: bool = false,
    /// Ended without proof. Written before `entry.done`, like `failure` and `end_ns` at the end.
    not_terminal: bool = false,
    unretained: bool = false,
    streaming: bool = false,
    stream_locked: bool = false,
    stream_slab_off: usize = 0,
    streamed_count: u32 = 0,
    stream_last_idx: u64 = 0,
    failure: ?Error = null,
    start_ns: i128 = 0,
    end_ns: i128 = 0,

    fn bindSlot(c: *Command, slot: u32, bytes: []const u8, is_buffer: bool) void {
        if (slot >= MAX_SLOTS) {
            c.failure = Error.BufferSlotOverflow;
            return;
        }
        if (bytes.len <= 64) {
            var arg: SlotArg = .{
                .bound = true,
                .is_buffer = is_buffer,
                .len = @intCast(bytes.len),
            };
            @memcpy(arg.inline_buf[0..bytes.len], bytes);
            c.bindings.slots[slot] = arg;
            return;
        }
        const dup = c.arena.allocator().dupe(u8, bytes) catch {
            c.failure = Error.OutOfMemory;
            return;
        };
        c.bindings.slots[slot] = .{ .bound = true, .is_buffer = is_buffer, .len = @intCast(bytes.len), .overflow = dup };
    }

    fn lockStreamForStreaming(c: *Command) Error!void {
        const tid = Stream.currentThreadTag();
        if (c.stream.stream_owner_tid.load(.acquire) == tid) {
            return hsa.fail(Error.CommandBufferCommitFailed, "streaming command buffer already open on this thread", .{});
        }
        _ = std.c.pthread_mutex_lock(&c.stream.submit_mu);
        c.stream.stream_owner_tid.store(tid, .release);
        c.stream_locked = true;
    }

    fn unlockStreamIfHeld(c: *Command) void {
        if (c.stream_locked) {
            c.stream_locked = false;
            c.stream.stream_owner_tid.store(0, .release);
            _ = std.c.pthread_mutex_unlock(&c.stream.submit_mu);
        }
    }

    fn releaseSlabs(c: *Command) void {
        if (c.kernarg_slab) |slab| {
            c.kernarg_slab = null;
            c.stream.releaseKernargSlab(slab);
        }
        for (c.extra_slabs.items) |slab| {
            c.stream.releaseKernargSlab(slab);
        }
        c.extra_slabs.clearRetainingCapacity();
    }

    /// Puts the end marker behind the last packet. `submit_mu` is held.
    fn publishEnd(c: *Command, last_idx: u64) void {
        const d = c.stream.d;
        if (d.kfd) |kfd| {
            c.kfd_fence_pos = kfd.fence(d.dispatch_timeout_ns) catch |err| return c.markUnproven(err);
            c.end = .marker;
            return;
        }
        const queue = c.stream.queue.?;
        const idx = acquireQueueSlot(d, queue, true, last_idx) catch |err| return c.markUnproven(err);
        const barrier_base: [*]hsa.BarrierAndPacket = @ptrCast(@alignCast(queue.base_address.?));
        const bpkt: *hsa.BarrierAndPacket = &barrier_base[@intCast(idx & (@as(u64, queue.size) - 1))];
        const body_bytes: [*]u8 = @ptrCast(bpkt);
        @memset(body_bytes[4..@sizeOf(hsa.BarrierAndPacket)], 0);
        bpkt.completion_signal = c.completion_signal;
        @atomicStore(u32, &bpkt.full_header, hsa.buildBarrierAndFullHeader(), .release);
        d.rt.hsa_signal_store_screlease(queue.doorbell_signal, @intCast(idx));
        c.end = .marker;
    }

    fn markUnproven(c: *Command, err: Error) void {
        if (c.stream.d.kfd) |kfd| kfd.markAbandonedUnfenced();
        c.end = .unproven;
        if (c.failure == null) c.failure = err;
    }

    /// `submit_mu` is held, so the order of the completer is the order of the queue.
    fn enqueue(c: *Command) void {
        c.queued = true;
        retain(c);
        c.stream.completer.push(&c.entry);
    }

    /// Ends an open streaming command that has packets in the queue but no accepted commit, and gives
    /// up `submit_mu`. `not_terminal` tells the result. Its handler runs here and not in `complete`,
    /// because the caller must get it on its own thread.
    fn endUncommitted(c: *Command) void {
        c.publishEnd(c.stream_last_idx);
        const q = c.stream.completer;
        if (q.inHandler()) {
            // A wait for the older commands would never end here, so there is no proof.
            complete(&c.entry, false);
            c.unlockStreamIfHeld();
        } else {
            c.enqueue();
            c.unlockStreamIfHeld();
            q.helpUntilDone(&c.entry, DRAIN_SPIN_NS);
        }
        if (!c.not_terminal) return;
        if (c.stream.d.kfd) |kfd| kfd.markAbandonedUnfenced();
        // The error text is kept per thread, and the completion thread may have found the timeout.
        c.failure = c.reportNotTerminal();
        if (c.completed_fn) |f| f(c.completed_ctx, hal.CMD_STATUS_NOT_TERMINAL);
    }

    fn reportNotTerminal(c: *const Command) Error {
        const cause = c.failure orelse Error.CommandBufferExecutionFailed;
        const fault_va: u64 = if (c.stream.d.kfd) |kfd| kfd.lastFaultVa() else 0;
        return hsa.fail(cause, "the GPU is not proven done with this command buffer ({t}, fault=0x{x}); the device is lost", .{ cause, fault_va });
    }

    fn destroy(c: *Command) void {
        // After an end without proof the GPU may still use all of this.
        if (!c.not_terminal) {
            c.releaseSlabs();
            if (c.completion_signal.handle != 0) c.stream.releaseSignal(c.completion_signal);
            for (c.kernels.items) |k| release(k);
            for (c.buffers.items) |b| release(b);
        }
        for (c.signals.items) |sig| release(sig.event);
        c.arena.deinit();
        release(c.stream);
    }

    const entry_vt: Completer.Entry.VTable = .{
        .awaitGpu = awaitGpu,
        .complete = complete,
        .retain = retainEntry,
        .release = releaseEntry,
    };

    fn fromEntry(e: *Completer.Entry) *Command {
        return @fieldParentPtr("entry", e);
    }

    fn retainEntry(e: *Completer.Entry) void {
        retain(fromEntry(e));
    }

    fn releaseEntry(e: *Completer.Entry) void {
        release(fromEntry(e));
    }

    fn awaitGpu(e: *Completer.Entry, spin_ns: u64) bool {
        const c = fromEntry(e);
        const d = c.stream.d;
        switch (c.end) {
            .none => return !d.isLost(),
            .unproven => return false,
            .marker => {},
        }
        if (d.kfd) |kfd| {
            const timeout_ns = if (d.isLost()) 0 else d.dispatch_timeout_ns;
            return kfd.wait(c.kfd_fence_pos, e.head_ns, timeout_ns, spin_ns, false);
        }
        return waitSignalWithDeadline(d, c.completion_signal, e.head_ns, if (spin_ns > 0) .active else .blocked);
    }

    fn complete(e: *Completer.Entry, proven: bool) void {
        const c = fromEntry(e);
        c.end_ns = monotonicNs();
        if (proven) {
            // The signal goes back in `destroy`: another thread may still wait for it.
            c.releaseSlabs();
        } else {
            c.not_terminal = true;
            c.failure = c.reportNotTerminal();
            c.stream.d.markLost();
        }
        if (!c.committed) return;
        if (proven) {
            for (c.signals.items) |sig| eventSignalCpu(sig.event, sig.value);
        }
        if (c.completed_fn) |f| f(c.completed_ctx, if (proven) 0 else hal.CMD_STATUS_NOT_TERMINAL);
    }
};

fn slotAlign(arg: SlotArg) usize {
    if (arg.is_buffer) return 8;
    if (arg.len >= 8) return 8;
    if (arg.len >= 4) return 4;
    if (arg.len >= 2) return 2;
    return 1;
}

fn measureKernargs(k: *const Kernel, bindings: *const Bindings) Error!struct { max_slot_plus1: usize, bound_count: usize, total: usize } {
    var max_slot_plus1: usize = 0;
    var bound_count: usize = 0;
    for (bindings.slots, 0..) |s, idx| {
        if (s.bound) {
            max_slot_plus1 = idx + 1;
            bound_count += 1;
        }
    }
    if (bound_count == 0) {
        return .{ .max_slot_plus1 = 0, .bound_count = 0, .total = k.kernarg_segment_size };
    }
    if (bound_count == 1 and bindings.slots[0].bound and !bindings.slots[0].is_buffer) {
        const raw_len: usize = bindings.slots[0].len;
        if (k.kernarg_segment_size > 0 and raw_len > k.kernarg_segment_size) {
            return hsa.fail(Error.InvalidShape, "kernarg slot 0 size ({d}) exceeds kernel kernarg_segment_size ({d})", .{ raw_len, k.kernarg_segment_size });
        }
        return .{ .max_slot_plus1 = 1, .bound_count = 1, .total = @max(k.kernarg_segment_size, raw_len) };
    }
    var cursor: usize = 0;
    for (0..max_slot_plus1) |i| {
        const s = bindings.slots[i];
        if (!s.bound) {
            return hsa.fail(Error.InvalidShape, "unbound kernarg gap at slot {d}", .{i});
        }
        cursor = std.mem.alignForward(usize, cursor, slotAlign(s));
        cursor += s.len;
    }
    if (k.kernarg_segment_size > 0 and cursor > k.kernarg_segment_size) {
        return hsa.fail(Error.InvalidShape, "packed kernarg size ({d}) exceeds kernel kernarg_segment_size ({d})", .{ cursor, k.kernarg_segment_size });
    }
    return .{ .max_slot_plus1 = max_slot_plus1, .bound_count = bound_count, .total = @max(k.kernarg_segment_size, cursor) };
}

fn writePackedKernargs(dst: []u8, bindings: *const Bindings, max_slot_plus1: usize, bound_count: usize) void {
    @memset(dst, 0);
    if (bound_count == 0) return;
    if (bound_count == 1 and bindings.slots[0].bound and !bindings.slots[0].is_buffer) {
        const raw = bindings.slots[0].slice();
        @memcpy(dst[0..raw.len], raw);
        return;
    }
    var off: usize = 0;
    for (0..max_slot_plus1) |i| {
        const s = &bindings.slots[i];
        off = std.mem.alignForward(usize, off, slotAlign(s.*));
        const sl = s.slice();
        @memcpy(dst[off .. off + sl.len], sl);
        off += sl.len;
    }
}

/// Pack bound encoder slots into a flat HSA kernarg byte buffer.
/// Supports both:
///   1) Single-slot packed struct (`slot 0` raw bytes matching `plasm` `.s` / `op_contract` kernargs), and
///   2) Multi-slot sequential binding (`encSetBuffer` / `encSetBytes` slots `0..max_slot`).
fn packKernargs(arena: std.mem.Allocator, k: *const Kernel, bindings: *const Bindings) Error![]const u8 {
    const m = try measureKernargs(k, bindings);
    if (m.total == 0) return &.{};
    const buf = arena.alloc(u8, m.total) catch return Error.OutOfMemory;
    writePackedKernargs(buf, bindings, m.max_slot_plus1, m.bound_count);
    return buf;
}

fn cmdBegin(p: H, unretained: bool) Error!H {
    const s = as(Stream, p);
    const c = alloc.create(Command) catch return Error.OutOfMemory;
    retain(s);
    c.* = .{ .stream = s, .unretained = unretained };
    if (unretained) {
        errdefer release(c);
        if (s.completer.inHandler()) {
            return hsa.fail(Error.CommandBufferCommitFailed, "a completion handler cannot open a streaming command buffer on its own stream", .{});
        }
        try c.lockStreamForStreaming();
        errdefer c.unlockStreamIfHeld();
        c.kernarg_slab = try s.acquireKernargSlab(STREAM_KERNARG_SLAB_BYTES);
        // Taken now, so that a missing signal cannot fail the commit after packets are in the queue.
        if (s.d.kfd == null) c.completion_signal = try s.acquireSignal();
        c.streaming = true;
        c.start_ns = monotonicNs();
    }
    return c;
}

fn beginComputeImpl(p: H, concurrent: bool) Error!H {
    const c = as(Command, p);
    c.bindings.kernel = null;
    for (&c.bindings.slots) |*sl| sl.bound = false;
    c.bindings.shared = 0;
    c.bindings.concurrent = concurrent;
    c.bindings.barrier_pending = false;
    return p;
}

fn cmdBeginCompute(p: H) Error!H {
    return beginComputeImpl(p, false);
}

fn cmdBeginComputeConcurrent(p: H) Error!H {
    return beginComputeImpl(p, true);
}

fn encEnd(_: H) void {}

fn encSetKernel(p: H, raw: H) void {
    const c = as(Command, p);
    const k = as(Kernel, raw);
    if (k.d != c.stream.d) {
        c.failure = Error.UnsupportedOperation;
        return;
    }
    // Also for an unretained command: no hold of the core covers the code of a kernel.
    c.kernels.append(c.arena.allocator(), k) catch {
        c.failure = Error.OutOfMemory;
        return;
    };
    retain(k);
    c.bindings.kernel = k;
}

fn encSetBuffer(p: H, raw: H, off: usize, slot: u32) void {
    const c = as(Command, p);
    const b = as(Buffer, raw);
    const addr = b.range(c.stream.d, off, 0) catch |err| {
        c.failure = err;
        return;
    };
    if (!c.unretained) {
        c.buffers.append(c.arena.allocator(), b) catch {
            c.failure = Error.OutOfMemory;
            return;
        };
        retain(b);
    }
    c.bindSlot(slot, std.mem.asBytes(&addr), true);
}

fn encSetBuffers(p: H, bufs: [*]const H, offsets: [*]const usize, start_slot: u32, count: u32) Error!void {
    if (start_slot + count > MAX_SLOTS) return Error.BufferSlotOverflow;
    const c = as(Command, p);
    for (0..count) |i| {
        encSetBuffer(p, bufs[i], offsets[i], start_slot + @as(u32, @intCast(i)));
        if (c.failure) |err| return err;
    }
}

fn encSetBytes(p: H, ptr: *const anyopaque, len: usize, slot: u32) void {
    const bytes: [*]const u8 = @ptrCast(ptr);
    as(Command, p).bindSlot(slot, bytes[0..len], false);
}

fn encSetSharedMem(p: H, len: usize, slot: u32) void {
    const c = as(Command, p);
    if (slot != 0 or len > LDS_BYTES_PER_CU) {
        c.failure = Error.UnsupportedOperation;
        return;
    }
    c.bindings.shared = @intCast(len);
}

fn encBarrier(p: H) void {
    as(Command, p).bindings.barrier_pending = true;
}

fn stageLaunch(c: *Command, grid_blocks: [3]u32, block: [3]u32, barrier_override: ?bool) void {
    if (c.failure != null) return;
    const k = c.bindings.kernel orelse {
        c.failure = Error.FunctionNotFound;
        return;
    };
    var wg_threads: u64 = 1;
    var grid_threads: [3]u32 = undefined;
    var block16: [3]u16 = undefined;
    for (0..3) |axis| {
        if (grid_blocks[axis] == 0 or block[axis] == 0 or block[axis] > std.math.maxInt(u16)) {
            c.failure = Error.InvalidShape;
            return;
        }
        wg_threads *= block[axis];
        const total = @as(u64, grid_blocks[axis]) * @as(u64, block[axis]);
        if (total > std.math.maxInt(u32)) {
            c.failure = Error.InvalidShape;
            return;
        }
        grid_threads[axis] = @intCast(total);
        block16[axis] = @intCast(block[axis]);
    }
    if (wg_threads > c.stream.d.max_threads_per_block) {
        c.failure = Error.InvalidShape;
        return;
    }
    if (@as(u64, k.group_segment_size) + @as(u64, c.bindings.shared) > LDS_BYTES_PER_CU) {
        c.failure = Error.InvalidShape;
        return;
    }
    // Non-concurrent encoders serialize dispatches with an AQL barrier between launches;
    // concurrent encoders only insert an AQL barrier when `encBarrier` was requested.
    const prior_count = if (c.streaming) c.streamed_count else @as(u32, @intCast(c.launches.items.len));
    const barrier_before = barrier_override orelse
        (c.bindings.barrier_pending or (!c.bindings.concurrent and prior_count > 0));
    c.bindings.barrier_pending = false;

    if (c.streaming) {
        c.stream.d.failIfLost() catch |err| {
            c.failure = err;
            return;
        };
        const m = measureKernargs(k, &c.bindings) catch |err| {
            c.failure = err;
            return;
        };
        var ka_ptr: ?*anyopaque = null;
        if (m.total > 0) {
            const alloc_sz = std.mem.alignForward(usize, @max(m.total, KERNARG_SLAB_ALIGN), KERNARG_SLAB_ALIGN);
            var slab = c.kernarg_slab.?;
            if (c.stream_slab_off + alloc_sz > slab.cap) {
                c.extra_slabs.append(c.arena.allocator(), slab) catch {
                    c.failure = Error.OutOfMemory;
                    return;
                };
                // Transfer ownership to extra_slabs BEFORE allocating the next slab so an alloc failure never double-pools it.
                c.kernarg_slab = null;
                slab = c.stream.acquireKernargSlab(@max(STREAM_KERNARG_SLAB_BYTES, alloc_sz)) catch |err| {
                    c.failure = err;
                    return;
                };
                c.kernarg_slab = slab;
                c.stream_slab_off = 0;
            }
            const ka_base: [*]u8 = @ptrCast(slab.ptr);
            const ka_dst = ka_base[c.stream_slab_off .. c.stream_slab_off + alloc_sz];
            c.stream_slab_off += alloc_sz;
            writePackedKernargs(ka_dst[0..m.total], &c.bindings, m.max_slot_plus1, m.bound_count);
            if (alloc_sz > m.total) @memset(ka_dst[m.total..alloc_sz], 0);
            ka_ptr = @ptrCast(ka_dst.ptr);
        }

        const s = c.stream;
        const d = s.d;
        if (d.kfd) |kfd| {
            const is_first = (c.streamed_count == 0);
            const bar: kfd_pm4.BarrierKind = if (is_first) .sys else if (barrier_before) .bar else .none;
            const ka_va: u64 = if (ka_ptr) |kp| @intFromPtr(kp) else 0;
            kfd.append(k.kfd_desc, ka_va, grid_blocks, block, c.bindings.shared, bar, true, d.dispatch_timeout_ns) catch |err| {
                c.failure = err;
                return;
            };
            c.streamed_count += 1;
            return;
        }
        const queue = s.queue.?;
        const ring_mask: u64 = @as(u64, queue.size) - 1;
        const idx = acquireQueueSlot(d, queue, c.streamed_count > 0, c.stream_last_idx) catch |err| {
            c.failure = err;
            return;
        };
        c.stream_last_idx = idx;
        const pkt_base: [*]hsa.KernelDispatchPacket = @ptrCast(@alignCast(queue.base_address.?));
        const pkt: *hsa.KernelDispatchPacket = &pkt_base[@intCast(idx & ring_mask)];
        pkt.workgroup_size_x = block16[0];
        pkt.workgroup_size_y = block16[1];
        pkt.workgroup_size_z = block16[2];
        pkt.reserved0 = 0;
        pkt.grid_size_x = grid_threads[0];
        pkt.grid_size_y = grid_threads[1];
        pkt.grid_size_z = grid_threads[2];
        pkt.private_segment_size = k.private_segment_size;
        pkt.group_segment_size = k.group_segment_size + c.bindings.shared;
        pkt.kernel_object = k.kernel_object;
        pkt.kernarg_address = ka_ptr;
        pkt.reserved2 = 0;
        pkt.completion_signal = .{ .handle = 0 };

        const dims: u16 = if (grid_threads[2] > 1 or block16[2] > 1)
            3
        else if (grid_threads[1] > 1 or block16[1] > 1)
            2
        else
            1;
        const is_first = (c.streamed_count == 0);
        const pkt_barrier = is_first or barrier_before;
        const acq_scope: u16 = if (is_first) hsa.FENCE_SCOPE_SYSTEM else hsa.FENCE_SCOPE_AGENT;
        const full_hdr = hsa.buildDispatchFullHeaderWithScope(dims, pkt_barrier, acq_scope, hsa.FENCE_SCOPE_AGENT);
        @atomicStore(u32, &pkt.full_header, full_hdr, .release);
        c.streamed_count += 1;
        if (c.streamed_count == STREAM_KICK_FIRST or (c.streamed_count & STREAM_KICK_MASK) == 0) {
            d.rt.hsa_signal_store_screlease(queue.doorbell_signal, @intCast(idx));
        }
        return;
    }

    const ka_bytes = packKernargs(c.arena.allocator(), k, &c.bindings) catch |err| {
        c.failure = err;
        return;
    };

    c.launches.append(c.arena.allocator(), .{
        .kernel = k,
        .grid_blocks = grid_blocks,
        .grid_threads = grid_threads,
        .block = block16,
        .dynamic_lds = c.bindings.shared,
        .barrier_before = barrier_before,
        .kernarg_bytes = ka_bytes,
    }) catch {
        c.failure = Error.OutOfMemory;
    };
}

fn encLaunchBlocks(p: H, grid: [3]u32, block: [3]u32) void {
    stageLaunch(as(Command, p), grid, block, null);
}

fn encLaunchThreads(p: H, threads: [3]u32, block: [3]u32) void {
    const c = as(Command, p);
    var grid: [3]u32 = undefined;
    for (0..3) |axis| {
        if (threads[axis] == 0 or block[axis] == 0) {
            c.failure = Error.InvalidShape;
            return;
        }
        grid[axis] = 1 + (threads[axis] - 1) / block[axis];
    }
    stageLaunch(c, grid, block, null);
}

fn encReplayBatch(
    p: H,
    cmds: [*]const hal.ReplayCmd,
    n_cmds: u32,
    binds: [*]const hal.ReplayBind,
    n_binds: u32,
    bytes_pool: ?[*]const u8,
    bytes_pool_len: usize,
    patches: ?[*]const hal.ReplayPatchTensor,
    n_patches: u32,
    barrier_mode: u8,
) Error!void {
    const c = as(Command, p);
    for (0..n_cmds) |ci| {
        const rc = cmds[ci];
        c.bindings.slots = @splat(.{});
        c.bindings.shared = 0;
        encSetKernel(p, rc.pso);
        if (c.failure) |err| return err;

        const end_bind = @as(u64, rc.binding_start) + @as(u64, rc.binding_count);
        if (end_bind > n_binds) return Error.InvalidShape;
        for (rc.binding_start..@intCast(end_bind)) |bi| {
            const b = binds[bi];
            switch (b.kind) {
                0 => {
                    const buf = b.mtl_buf orelse return Error.InvalidShape;
                    encSetBuffer(p, buf, b.offset_or_len, b.slot);
                },
                1 => {
                    const pool = bytes_pool orelse return Error.InvalidShape;
                    const end_off = @as(u64, b.bytes_pool_off) + @as(u64, b.offset_or_len);
                    if (end_off > bytes_pool_len) return Error.InvalidShape;
                    c.bindSlot(b.slot, pool[b.bytes_pool_off..@intCast(end_off)], false);
                },
                2 => switch (try hal.resolveReplayPatch(b, patches, n_patches)) {
                    .buffer => |buf| encSetBuffer(p, buf.raw, buf.offset, b.slot),
                    .inline_bytes => |bytes| c.bindSlot(b.slot, bytes, false),
                },
                else => return Error.InvalidShape,
            }
            if (c.failure) |err| return err;
        }

        if (rc.tgmem_len > 0) {
            encSetSharedMem(p, rc.tgmem_len, rc.tgmem_idx);
            if (c.failure) |err| return err;
        }

        const want_barrier: bool = switch (barrier_mode) {
            1 => false, // QS_BACKEND_BARRIER_NONE
            2 => ci > 0 or rc.barrier_before != 0, // QS_BACKEND_BARRIER_ALL
            else => rc.barrier_before != 0, // QS_BACKEND_BARRIER_SCHEDULED
        };
        if (rc.use_threadgroups != 0) {
            stageLaunch(c, rc.grid, rc.tg, want_barrier);
        } else {
            var blocks: [3]u32 = undefined;
            for (0..3) |axis| {
                if (rc.grid[axis] == 0 or rc.tg[axis] == 0) return Error.InvalidShape;
                blocks[axis] = 1 + (rc.grid[axis] - 1) / rc.tg[axis];
            }
            stageLaunch(c, blocks, rc.tg, want_barrier);
        }
        if (c.failure) |err| return err;
    }
}

fn cmdAddCompletedHandler(p: H, fn_ptr: hal.CmdCompletedFn, ctx: ?*anyopaque) Error!void {
    const c = as(Command, p);
    if (c.submitted) return Error.CommandBufferCommitFailed;
    c.completed_fn = fn_ptr;
    c.completed_ctx = ctx;
}

fn acquireQueueSlot(
    d: *Device,
    queue: *hsa.Queue,
    has_published: bool,
    last_published_idx: u64,
) Error!u64 {
    const next_idx = d.rt.hsa_queue_add_write_index_relaxed(queue, 0);
    var flushed = false;
    var last_read_idx: ?u64 = null;
    var deadline_ns: i128 = 0;
    while (true) {
        const read_idx = d.rt.hsa_queue_load_read_index_scacquire(queue);
        if (last_read_idx != read_idx) {
            // The queue moves, so the time limit starts again.
            last_read_idx = read_idx;
            deadline_ns = monotonicNs() + d.dispatch_timeout_ns;
        }
        if (next_idx -% read_idx < queue.size) {
            return d.rt.hsa_queue_add_write_index_relaxed(queue, 1);
        }
        if (has_published and !flushed) {
            // Wake the CP so packets already written into the ring can retire and free slots.
            d.rt.hsa_signal_store_screlease(queue.doorbell_signal, @intCast(last_published_idx));
            flushed = true;
        }
        if (monotonicNs() >= deadline_ns) {
            return hsa.fail(Error.CommandBufferCommitFailed, "AQL queue ring full timeout (write={d}, read={d}, size={d})", .{ next_idx, read_idx, queue.size });
        }
        std.atomic.spinLoopHint();
    }
}

/// Refuses a commit of which nothing is in the queue yet.
fn failIfRefused(c: *const Command) Error!void {
    if (c.failure) |err| return err;
    if (c.stream.completer.inHandler()) {
        return hsa.fail(Error.CommandBufferCommitFailed, "a completion handler cannot commit on its own stream", .{});
    }
    try c.stream.d.failIfLost();
}

fn commitStreaming(c: *Command) Error!void {
    defer c.unlockStreamIfHeld();
    if (c.streamed_count == 0) {
        try failIfRefused(c);
    } else if (c.failure) |err| {
        c.endUncommitted();
        if (c.not_terminal) return;
        return err;
    } else {
        c.publishEnd(c.stream_last_idx);
    }
    c.committed = true;
    c.enqueue();
}

fn cmdCommitAsync(p: H) Error!void {
    const c = as(Command, p);
    if (c.submitted) return Error.CommandBufferCommitFailed;
    if (c.streaming) {
        c.submitted = true;
        return commitStreaming(c);
    }
    try failIfRefused(c);
    const s = c.stream;
    const tid = Stream.currentThreadTag();
    if (s.stream_owner_tid.load(.acquire) == tid) {
        c.failure = hsa.fail(Error.CommandBufferCommitFailed, "cannot commit normal command buffer on thread with open streaming command buffer", .{});
        return c.failure.?;
    }
    c.submitted = true;
    c.start_ns = monotonicNs();

    _ = std.c.pthread_mutex_lock(&s.submit_mu);
    defer _ = std.c.pthread_mutex_unlock(&s.submit_mu);
    submitLaunches(c) catch |err| {
        c.failure = err;
        return err;
    };
    c.committed = true;
    c.enqueue();
}

/// Puts the launches and the end marker of a retained command into the queue. `submit_mu` is held.
/// An error means that no packet is in the queue; a later failure makes the command unproven.
fn submitLaunches(c: *Command) Error!void {
    if (c.launches.items.len == 0) return;
    const s = c.stream;
    const d = s.d;

    var total_ka_bytes: usize = 0;
    for (c.launches.items) |*launch| {
        if (launch.kernarg_bytes.len > 0) {
            const slot_sz = std.mem.alignForward(usize, @max(launch.kernarg_bytes.len, KERNARG_SLAB_ALIGN), KERNARG_SLAB_ALIGN);
            total_ka_bytes = std.math.add(usize, total_ka_bytes, slot_sz) catch return Error.OutOfMemory;
        }
    }

    if (d.kfd) |kfd| {
        try kfd.failIfStalledOrFaulted();

        var slab_bytes: ?[*]u8 = null;
        if (total_ka_bytes > 0) {
            const slab = try s.acquireKernargSlab(total_ka_bytes);
            c.kernarg_slab = slab;
            slab_bytes = @ptrCast(slab.ptr);
        }

        var slab_off: usize = 0;
        for (c.launches.items, 0..) |*launch, li| {
            var ka_va: u64 = 0;
            if (launch.kernarg_bytes.len > 0) {
                const alloc_sz = std.mem.alignForward(usize, @max(launch.kernarg_bytes.len, KERNARG_SLAB_ALIGN), KERNARG_SLAB_ALIGN);
                const ka_dst: [*]u8 = slab_bytes.? + slab_off;
                slab_off += alloc_sz;
                @memset(ka_dst[0..alloc_sz], 0);
                @memcpy(ka_dst[0..launch.kernarg_bytes.len], launch.kernarg_bytes);
                ka_va = @intFromPtr(ka_dst);
            }
            const bar: kfd_pm4.BarrierKind = if (li == 0) .sys else if (launch.barrier_before) .bar else .none;
            const blk = [3]u32{ launch.block[0], launch.block[1], launch.block[2] };
            kfd.append(launch.kernel.kfd_desc, ka_va, launch.grid_blocks, blk, launch.dynamic_lds, bar, true, d.dispatch_timeout_ns) catch |err| {
                if (li > 0) return c.markUnproven(err);
                return err;
            };
        }
        c.publishEnd(0);
        return;
    }

    const sig = try s.acquireSignal();
    c.completion_signal = sig;

    var slab_bytes: ?[*]u8 = null;
    if (total_ka_bytes > 0) {
        const slab = try s.acquireKernargSlab(total_ka_bytes);
        c.kernarg_slab = slab;
        slab_bytes = @ptrCast(slab.ptr);
    }

    const queue = s.queue.?;
    const ring_mask: u64 = @as(u64, queue.size) - 1;
    const pkt_base: [*]hsa.KernelDispatchPacket = @ptrCast(@alignCast(queue.base_address.?));
    var has_published = false;
    var last_idx: u64 = 0;
    var slab_off: usize = 0;

    // AQL executes packets out of order unless the barrier bit is set.
    // 1) Packet 0 always sets barrier=1 to preserve stream order across commits.
    // 2) If the last dispatch has barrier=0 (e.g. concurrent encoder or NONE/SCHEDULED replay),
    //    we emit a trailing barrier-AND packet (barrier=1) carrying completion_signal so
    //    completion never fires while earlier dispatches are still running.
    const n_launches = c.launches.items.len;
    const last_launch_has_barrier = (n_launches == 1) or c.launches.items[n_launches - 1].barrier_before;

    for (c.launches.items, 0..) |*launch, li| {
        var ka_ptr: ?*anyopaque = null;
        if (launch.kernarg_bytes.len > 0) {
            const alloc_sz = std.mem.alignForward(usize, @max(launch.kernarg_bytes.len, KERNARG_SLAB_ALIGN), KERNARG_SLAB_ALIGN);
            const ka_dst: [*]u8 = slab_bytes.? + slab_off;
            slab_off += alloc_sz;
            @memset(ka_dst[0..alloc_sz], 0);
            @memcpy(ka_dst[0..launch.kernarg_bytes.len], launch.kernarg_bytes);
            ka_ptr = @ptrCast(ka_dst);
        }

        const idx = acquireQueueSlot(d, queue, has_published, last_idx) catch |err| {
            if (has_published) return c.markUnproven(err);
            return err;
        };
        last_idx = idx;
        const pkt: *hsa.KernelDispatchPacket = &pkt_base[@intCast(idx & ring_mask)];

        // Zero body before writing fields; publish `full_header` last with release semantics.
        const body_bytes: [*]u8 = @ptrCast(pkt);
        @memset(body_bytes[4..@sizeOf(hsa.KernelDispatchPacket)], 0);

        pkt.workgroup_size_x = launch.block[0];
        pkt.workgroup_size_y = launch.block[1];
        pkt.workgroup_size_z = launch.block[2];
        pkt.grid_size_x = launch.grid_threads[0];
        pkt.grid_size_y = launch.grid_threads[1];
        pkt.grid_size_z = launch.grid_threads[2];
        pkt.private_segment_size = launch.kernel.private_segment_size;
        pkt.group_segment_size = launch.kernel.group_segment_size + launch.dynamic_lds;
        pkt.kernel_object = launch.kernel.kernel_object;
        pkt.kernarg_address = ka_ptr;
        pkt.completion_signal = if (last_launch_has_barrier and (li + 1 == n_launches)) sig else .{ .handle = 0 };

        const dims: u16 = if (launch.grid_threads[2] > 1 or launch.block[2] > 1)
            3
        else if (launch.grid_threads[1] > 1 or launch.block[1] > 1)
            2
        else
            1;
        const pkt_barrier = (li == 0) or launch.barrier_before;
        // System-scope acquire on first packet (host kernargs/H2D -> GPU L2) and system-scope
        // release on final completion-signaling packet (GPU L2 -> host); internal dispatches use
        // agent-scope fences matching ROCm/plasm (`0x0B02`/`0x0A02`).
        const acq_scope: u16 = if (li == 0) hsa.FENCE_SCOPE_SYSTEM else hsa.FENCE_SCOPE_AGENT;
        const rel_scope: u16 = if (last_launch_has_barrier and (li + 1 == n_launches)) hsa.FENCE_SCOPE_SYSTEM else hsa.FENCE_SCOPE_AGENT;
        const full_hdr = hsa.buildDispatchFullHeaderWithScope(dims, pkt_barrier, acq_scope, rel_scope);
        @atomicStore(u32, &pkt.full_header, full_hdr, .release);
        has_published = true;
    }

    // Either way the doorbell rings once, for the last packet of the command.
    if (!last_launch_has_barrier) return c.publishEnd(last_idx);
    d.rt.hsa_signal_store_screlease(queue.doorbell_signal, @intCast(last_idx));
    c.end = .marker;
}

fn cmdWait(p: H, spin_ns: u64) Error!hal.Timing {
    const c = as(Command, p);
    defer cmdRelease(p);
    if (!c.queued) return c.failure orelse Error.CommandBufferExecutionFailed;
    const q = c.stream.completer;
    if (!q.inHandler()) {
        q.helpUntilDone(&c.entry, spin_ns);
    } else if (!q.isDone(&c.entry)) {
        return hsa.fail(Error.CommandBufferExecutionFailed, "a completion handler cannot wait for an unfinished command of its own stream", .{});
    }
    if (c.not_terminal) return c.reportNotTerminal();
    if (c.failure) |err| return err;
    return .{
        .start_s = @as(f64, @floatFromInt(c.start_ns)) / 1e9,
        .end_s = @as(f64, @floatFromInt(c.end_ns)) / 1e9,
    };
}

fn cmdRelease(p: H) void {
    const c = as(Command, p);
    if (!c.submitted and c.streamed_count > 0) c.endUncommitted();
    c.unlockStreamIfHeld();
    release(c);
}

fn cmdCommitAndWait(p: H, spin_ns: u64) Error!hal.Timing {
    cmdCommitAsync(p) catch |err| {
        cmdRelease(p);
        return err;
    };
    return cmdWait(p, spin_ns);
}

fn lastError() []const u8 {
    return hsa.lastError();
}

pub const vtable: hal.VTable = .{
    .kind = .rdna4_hsa,
    .deviceInitDefault = deviceInitDefault,
    .deviceRelease = deviceRelease,
    .deviceArchName = deviceArchName,
    .captureStart = null,
    .captureStop = null,
    .streamCreate = streamCreate,
    .streamRelease = streamRelease,
    .residencyAdd = null,
    .residencyRemove = null,
    .residencyCommit = null,
    .bufferAlloc = bufferAlloc,
    .bufferWrapHostNoCopy = bufferWrapHostNoCopy,
    .bufferRetain = bufferRetain,
    .bufferRelease = bufferRelease,
    .copyH2D = copyH2D,
    .copyD2H = copyD2H,
    .kernelCompile = kernelCompile,
    .kernelCompileFc = null,
    .kernelRegisterPrecompiled = kernelRegisterPrecompiled,
    .kernelRuntimeCompileEntry = null,
    .kernelRelease = kernelRelease,
    .eventCreate = eventCreate,
    .eventRelease = eventRelease,
    .eventValue = eventValue,
    .eventSignalCpu = eventSignalCpu,
    .cmdBegin = cmdBegin,
    .cmdWaitEvent = cmdWaitEvent,
    .cmdSignalEvent = cmdSignalEvent,
    .cmdBeginCompute = cmdBeginCompute,
    .cmdBeginComputeConcurrent = cmdBeginComputeConcurrent,
    ._raw_enc_vt = (&RawEncVt{
        .encSetKernel = encSetKernel,
        .encSetBuffer = encSetBuffer,
        .encSetBuffers = encSetBuffers,
        .encReplayBatch = encReplayBatch,
        .encSetBytes = encSetBytes,
        .encSetSharedMem = encSetSharedMem,
        .encBarrier = encBarrier,
        .encLaunchBlocks = encLaunchBlocks,
        .encLaunchThreads = encLaunchThreads,
        .encEnd = encEnd,
    }).erase(),
    .cmdAddCompletedHandler = cmdAddCompletedHandler,
    .cmdCommitAsync = cmdCommitAsync,
    .cmdWait = cmdWait,
    .cmdCommitAndWait = cmdCommitAndWait,
    .cmdRelease = cmdRelease,
    .lastError = lastError,
};

// ============================================================================
// Unit Tests & Headless MockHSA Backend Proofs
// ============================================================================

test "rdna4_hsa: isSupportedRdna4Isa accepts GFX12 and rejects RDNA 1-3.5 / CDNA" {
    try std.testing.expect(isSupportedRdna4Isa("gfx1200"));
    try std.testing.expect(isSupportedRdna4Isa("gfx1201"));
    try std.testing.expect(isSupportedRdna4Isa("gfx1202"));
    try std.testing.expect(isSupportedRdna4Isa("gfx120x"));
    try std.testing.expect(isSupportedRdna4Isa("gfx12"));
    try std.testing.expect(isSupportedRdna4Isa("gfx1201:xnack-"));
    try std.testing.expect(isSupportedRdna4Isa("gfx1201:sramecc+:xnack-"));

    try std.testing.expect(!isSupportedRdna4Isa(""));
    try std.testing.expect(!isSupportedRdna4Isa("gfx1030"));
    try std.testing.expect(!isSupportedRdna4Isa("gfx1100"));
    try std.testing.expect(!isSupportedRdna4Isa("gfx1151"));
    try std.testing.expect(!isSupportedRdna4Isa("gfx90a"));
    try std.testing.expect(!isSupportedRdna4Isa("gfx942"));
    try std.testing.expect(!isSupportedRdna4Isa("gfx1201:"));
    try std.testing.expect(!isSupportedRdna4Isa("gfx1201:xnack-:"));
    try std.testing.expect(!isSupportedRdna4Isa("gfx1201::xnack-"));
    try std.testing.expect(!isSupportedRdna4Isa("gfx1201:foo bar"));
    try std.testing.expect(!isSupportedRdna4Isa("gfx12000"));
    try std.testing.expect(!isSupportedRdna4Isa("GFX1201"));
}

test "rdna4_hsa: isSupportedRdnaHsaIsa accepts Strix Halo gfx1151 and RDNA 4 gfx12*" {
    try std.testing.expect(isSupportedRdnaHsaIsa("gfx1151"));
    try std.testing.expect(isSupportedRdnaHsaIsa("gfx1151:xnack-"));
    try std.testing.expect(isSupportedRdnaHsaIsa("gfx1200"));
    try std.testing.expect(isSupportedRdnaHsaIsa("gfx1201"));
    try std.testing.expect(isUnifiedApuIsa("gfx1151"));
    try std.testing.expect(!isUnifiedApuIsa("gfx1201"));

    try std.testing.expect(!isSupportedRdnaHsaIsa(""));
    try std.testing.expect(!isSupportedRdnaHsaIsa("gfx1100"));
    try std.testing.expect(!isSupportedRdnaHsaIsa("gfx1150"));
    try std.testing.expect(!isSupportedRdnaHsaIsa("gfx1030"));
    try std.testing.expect(!isSupportedRdnaHsaIsa("gfx942"));
}

const MOCK_QUEUE_CAP: u32 = 64;

const MockHsaState = struct {
    gpu_isa: []const u8 = "gfx1151",
    product_name: []const u8 = "AMD Radeon 8060S Graphics",
    cu_count: u32 = 40,
    bdfid: u32 = (0xc3 << 8) | (0x00 << 3) | 0,
    domain: u32 = 0,
    coarse_size: usize = 96 * 1024 * 1024 * 1024,
    coarse_all_access: bool = true,
    kernel_object: u64 = 0xDEAD_BEEF_1000,
    static_lds: u32 = 17920,
    private_seg: u32 = 0,
    kernarg_size: u32 = 32,
    // Atomic, because the completion thread waits too.
    wait_return_val: std.atomic.Value(i64) = .init(0),
    spurious_wait_returns: std.atomic.Value(i32) = .init(0),
    queue_max_size: u32 = 16384,
    queue_size_override: u32 = MOCK_QUEUE_CAP,
    requested_queue_size: u32 = 0,
    auto_retire_on_doorbell: bool = true,
    read_index: u64 = 0,
    retired_packet_count: u32 = 0,
    retired_headers: [16]u32 = @splat(0),
    retired_grid_x: [16]u32 = @splat(0),

    // Observable runtime counters & captured state
    init_calls: u32 = 0,
    shutdown_calls: u32 = 0,
    pool_allocs: u32 = 0,
    pool_frees: u32 = 0,
    allow_access_calls: u32 = 0,
    locks: u32 = 0,
    unlocks: u32 = 0,
    async_copies: u32 = 0,
    exe_loads: u32 = 0,
    exe_destroys: u32 = 0,
    ka_allocs: u32 = 0,
    ka_frees: u32 = 0,
    fail_ka_alloc_after: ?u32 = null,
    last_ka_alloc_size: usize = 0,
    sig_creates: u32 = 0,
    sig_destroys: u32 = 0,
    sig_resets: u32 = 0,
    wait_calls: std.atomic.Value(u32) = .init(0),
    on_wait: ?*const fn () void = null,
    doorbell_rings: u32 = 0,
    last_doorbell_val: i64 = -1,
    write_index: u64 = 0,
    queue_packets: [MOCK_QUEUE_CAP]hsa.KernelDispatchPacket = undefined,
    queue: hsa.Queue = undefined,
    captured_ka_count: usize = 0,
    captured_ka: [8][64]u8 = @splat(@splat(0)),
    captured_ka_len: [8]usize = @splat(0),
    second_gpu_isa: ?[]const u8 = null,
    second_gpu_bdfid: u32 = 0x0200,
    second_gpu_domain: u32 = 0,

    var current: *MockHsaState = undefined;

    fn reset(self: *MockHsaState) void {
        @memset(std.mem.asBytes(&self.queue_packets), 0);
        self.queue = .{
            .type = @backingInt(hsa.QueueType.single),
            .features = 1,
            .base_address = &self.queue_packets,
            .doorbell_signal = .{ .handle = 0xD00B_E11 },
            .size = self.queue_size_override,
            .reserved1 = 0,
            .id = 1,
        };
        current = self;
    }

    fn runtime() hsa.HsaRuntime {
        return .{
            .hsa_init = mInit,
            .hsa_shut_down = mShutDown,
            .hsa_iterate_agents = mIterateAgents,
            .hsa_agent_get_info = mAgentGetInfo,
            .hsa_agent_iterate_regions = mIterateRegions,
            .hsa_region_get_info = mRegionGetInfo,
            .hsa_memory_allocate = mMemAlloc,
            .hsa_memory_free = mMemFree,
            .hsa_amd_agent_iterate_memory_pools = mIteratePools,
            .hsa_amd_memory_pool_get_info = mPoolGetInfo,
            .hsa_amd_memory_pool_allocate = mPoolAlloc,
            .hsa_amd_memory_pool_free = mPoolFree,
            .hsa_amd_agents_allow_access = mAllowAccess,
            .hsa_amd_memory_async_copy = mAsyncCopy,
            .hsa_amd_memory_lock = mMemLock,
            .hsa_amd_memory_unlock = mMemUnlock,
            .hsa_code_object_reader_create_from_memory = mReaderCreate,
            .hsa_code_object_reader_destroy = mReaderDestroy,
            .hsa_executable_create_alt = mExeCreate,
            .hsa_executable_destroy = mExeDestroy,
            .hsa_executable_load_agent_code_object = mExeLoad,
            .hsa_executable_freeze = mExeFreeze,
            .hsa_executable_get_symbol_by_name = mExeGetSym,
            .hsa_executable_symbol_get_info = mSymGetInfo,
            .hsa_queue_create = mQueueCreate,
            .hsa_queue_destroy = mQueueDestroy,
            .hsa_queue_load_read_index_scacquire = mQueueLoadReadIdx,
            .hsa_queue_add_write_index_relaxed = mQueueAddWriteIdx,
            .hsa_signal_create = mSigCreate,
            .hsa_signal_destroy = mSigDestroy,
            .hsa_signal_store_relaxed = mSigStoreRelaxed,
            .hsa_signal_store_screlease = mSigStoreRelease,
            .hsa_signal_wait_scacquire = mSigWait,
        };
    }

    const GPU_AGENT: u64 = 0x101;
    const GPU_AGENT_1: u64 = 0x103;
    const CPU_AGENT: u64 = 0x102;
    const KERNARG_REGION: u64 = 0x201;
    const GPU_COARSE_POOL: u64 = 0x301;
    const CPU_FINE_POOL: u64 = 0x302;

    fn isGpuHandle(h: u64) bool {
        return h == GPU_AGENT or h == GPU_AGENT_1;
    }

    fn mInit() callconv(.c) hsa.Status {
        current.init_calls += 1;
        return .success;
    }
    fn mShutDown() callconv(.c) hsa.Status {
        current.shutdown_calls += 1;
        return .success;
    }
    fn mIterateAgents(cb: hsa.IterateAgentsCb, data: ?*anyopaque) callconv(.c) hsa.Status {
        if (cb(.{ .handle = CPU_AGENT }, data) == .info_break) return .info_break;
        if (cb(.{ .handle = GPU_AGENT }, data) == .info_break) return .info_break;
        if (current.second_gpu_isa != null) {
            return cb(.{ .handle = GPU_AGENT_1 }, data);
        }
        return .success;
    }
    fn mAgentGetInfo(a: hsa.Agent, attr: hsa.AgentInfo, out: *anyopaque) callconv(.c) hsa.Status {
        switch (attr) {
            .device => {
                const p: *hsa.DeviceType = @ptrCast(@alignCast(out));
                p.* = if (isGpuHandle(a.handle)) .gpu else .cpu;
                return .success;
            },
            .name => {
                const dst: [*]u8 = @ptrCast(out);
                const s = if (a.handle == GPU_AGENT)
                    current.gpu_isa
                else if (a.handle == GPU_AGENT_1)
                    (current.second_gpu_isa orelse "gfx1201")
                else
                    "x86_64";
                @memset(dst[0..64], 0);
                @memcpy(dst[0..s.len], s);
                return .success;
            },
            .wavefront_size => {
                const p: *u32 = @ptrCast(@alignCast(out));
                p.* = WAVE_SIZE;
                return .success;
            },
            .workgroup_max_size => {
                const p: *u32 = @ptrCast(@alignCast(out));
                p.* = 1024;
                return .success;
            },
            .queue_max_size => {
                const p: *u32 = @ptrCast(@alignCast(out));
                p.* = current.queue_max_size;
                return .success;
            },
            .amd_compute_unit_count => {
                const p: *u32 = @ptrCast(@alignCast(out));
                p.* = current.cu_count;
                return .success;
            },
            .amd_product_name => {
                const dst: [*]u8 = @ptrCast(out);
                @memset(dst[0..64], 0);
                @memcpy(dst[0..current.product_name.len], current.product_name);
                return .success;
            },
            .amd_bdfid => {
                const p: *u32 = @ptrCast(@alignCast(out));
                p.* = if (a.handle == GPU_AGENT_1) current.second_gpu_bdfid else current.bdfid;
                return .success;
            },
            .amd_domain => {
                const p: *u32 = @ptrCast(@alignCast(out));
                p.* = if (a.handle == GPU_AGENT_1) current.second_gpu_domain else current.domain;
                return .success;
            },
            else => return .error_invalid_argument,
        }
    }
    fn mIterateRegions(a: hsa.Agent, cb: hsa.IterateRegionsCb, data: ?*anyopaque) callconv(.c) hsa.Status {
        if (!isGpuHandle(a.handle)) return .success;
        return cb(.{ .handle = KERNARG_REGION }, data);
    }
    fn mRegionGetInfo(r: hsa.Region, attr: hsa.RegionInfo, out: *anyopaque) callconv(.c) hsa.Status {
        if (r.handle != KERNARG_REGION) return .error_invalid_argument;
        const p: *u32 = @ptrCast(@alignCast(out));
        p.* = switch (attr) {
            .segment => hsa.REGION_SEGMENT_GLOBAL,
            .global_flags => hsa.REGION_GLOBAL_FLAG_KERNARG,
        };
        return .success;
    }
    fn mMemAlloc(_: hsa.Region, size: usize, out: *?*anyopaque) callconv(.c) hsa.Status {
        if (current.fail_ka_alloc_after) |lim| {
            if (current.ka_allocs >= lim) return .error_out_of_resources;
        }
        const ptr = std.c.malloc(size) orelse return .error_out_of_resources;
        current.ka_allocs += 1;
        current.last_ka_alloc_size = size;
        out.* = ptr;
        return .success;
    }
    fn mMemFree(ptr: *anyopaque) callconv(.c) hsa.Status {
        current.ka_frees += 1;
        std.c.free(ptr);
        return .success;
    }
    fn mIteratePools(a: hsa.Agent, cb: hsa.IteratePoolsCb, data: ?*anyopaque) callconv(.c) hsa.Status {
        const pool: hsa.AmdMemoryPool = .{ .handle = if (isGpuHandle(a.handle)) GPU_COARSE_POOL else CPU_FINE_POOL };
        return cb(pool, data);
    }
    fn mPoolGetInfo(pool: hsa.AmdMemoryPool, attr: hsa.AmdMemoryPoolInfo, out: *anyopaque) callconv(.c) hsa.Status {
        switch (attr) {
            .segment => {
                const p: *hsa.AmdSegment = @ptrCast(@alignCast(out));
                p.* = .global;
                return .success;
            },
            .global_flags => {
                const p: *u32 = @ptrCast(@alignCast(out));
                p.* = if (pool.handle == GPU_COARSE_POOL) hsa.AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED else hsa.AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED;
                return .success;
            },
            .size => {
                const p: *usize = @ptrCast(@alignCast(out));
                p.* = current.coarse_size;
                return .success;
            },
            .accessible_by_all => {
                const p: *bool = @ptrCast(@alignCast(out));
                p.* = current.coarse_all_access;
                return .success;
            },
            else => return .error_invalid_argument,
        }
    }
    fn mPoolAlloc(_: hsa.AmdMemoryPool, size: usize, _: u32, out: *?*anyopaque) callconv(.c) hsa.Status {
        const ptr = std.c.malloc(size) orelse return .error_out_of_resources;
        current.pool_allocs += 1;
        out.* = ptr;
        return .success;
    }
    fn mPoolFree(ptr: *anyopaque) callconv(.c) hsa.Status {
        current.pool_frees += 1;
        std.c.free(ptr);
        return .success;
    }
    fn mAllowAccess(_: u32, _: [*]const hsa.Agent, _: ?[*]const u32, _: *anyopaque) callconv(.c) hsa.Status {
        current.allow_access_calls += 1;
        return .success;
    }
    fn mAsyncCopy(dst: *anyopaque, _: hsa.Agent, src: *const anyopaque, _: hsa.Agent, size: usize, _: u32, _: ?[*]const hsa.Signal, _: hsa.Signal) callconv(.c) hsa.Status {
        current.async_copies += 1;
        const d: [*]u8 = @ptrCast(dst);
        const s: [*]const u8 = @ptrCast(src);
        @memcpy(d[0..size], s[0..size]);
        return .success;
    }
    fn mMemLock(host_ptr: *anyopaque, _: usize, _: ?[*]hsa.Agent, _: c_int, agent_ptr: *?*anyopaque) callconv(.c) hsa.Status {
        current.locks += 1;
        agent_ptr.* = host_ptr;
        return .success;
    }
    fn mMemUnlock(_: *anyopaque) callconv(.c) hsa.Status {
        current.unlocks += 1;
        return .success;
    }
    fn mReaderCreate(_: *const anyopaque, _: usize, out: *hsa.CodeObjectReader) callconv(.c) hsa.Status {
        out.* = .{ .handle = 0x401 };
        return .success;
    }
    fn mReaderDestroy(_: hsa.CodeObjectReader) callconv(.c) hsa.Status {
        return .success;
    }
    fn mExeCreate(_: hsa.Profile, _: hsa.DefaultFloatRoundingMode, _: ?[*:0]const u8, out: *hsa.Executable) callconv(.c) hsa.Status {
        out.* = .{ .handle = 0x501 };
        return .success;
    }
    fn mExeDestroy(_: hsa.Executable) callconv(.c) hsa.Status {
        current.exe_destroys += 1;
        return .success;
    }
    fn mExeLoad(_: hsa.Executable, _: hsa.Agent, _: hsa.CodeObjectReader, _: ?[*:0]const u8, _: ?*anyopaque) callconv(.c) hsa.Status {
        current.exe_loads += 1;
        return .success;
    }
    fn mExeFreeze(_: hsa.Executable, _: ?[*:0]const u8) callconv(.c) hsa.Status {
        return .success;
    }
    fn mExeGetSym(_: hsa.Executable, name_z: [*:0]const u8, _: *const hsa.Agent, out: *hsa.ExecutableSymbol) callconv(.c) hsa.Status {
        const name = std.mem.span(name_z);
        if (std.mem.eql(u8, name, "missing_kernel.kd")) return .error_invalid_symbol_name;
        out.* = .{ .handle = 0x601 };
        return .success;
    }
    fn mSymGetInfo(_: hsa.ExecutableSymbol, attr: hsa.ExecutableSymbolInfo, out: *anyopaque) callconv(.c) hsa.Status {
        switch (attr) {
            .kernel_object => {
                const p: *u64 = @ptrCast(@alignCast(out));
                p.* = current.kernel_object;
                return .success;
            },
            .kernel_group_segment_size => {
                const p: *u32 = @ptrCast(@alignCast(out));
                p.* = current.static_lds;
                return .success;
            },
            .kernel_private_segment_size => {
                const p: *u32 = @ptrCast(@alignCast(out));
                p.* = current.private_seg;
                return .success;
            },
            .kernel_kernarg_segment_size => {
                const p: *u32 = @ptrCast(@alignCast(out));
                p.* = current.kernarg_size;
                return .success;
            },
            .kernel_kernarg_segment_alignment => {
                const p: *u32 = @ptrCast(@alignCast(out));
                p.* = 16;
                return .success;
            },
        }
    }
    fn mQueueCreate(_: hsa.Agent, size: u32, _: hsa.QueueType, _: ?hsa.QueueErrCb, _: ?*anyopaque, _: u32, _: u32, out: *?*hsa.Queue) callconv(.c) hsa.Status {
        current.requested_queue_size = size;
        out.* = &current.queue;
        return .success;
    }
    fn mQueueDestroy(_: *hsa.Queue) callconv(.c) hsa.Status {
        return .success;
    }
    fn mQueueLoadReadIdx(_: *const hsa.Queue) callconv(.c) u64 {
        return current.read_index;
    }
    fn mQueueAddWriteIdx(_: *const hsa.Queue, value: u64) callconv(.c) u64 {
        const old = current.write_index;
        current.write_index += value;
        return old;
    }
    fn mSigCreate(_: i64, _: u32, _: ?[*]const hsa.Agent, out: *hsa.Signal) callconv(.c) hsa.Status {
        current.sig_creates += 1;
        out.* = .{ .handle = 0x700 + current.sig_creates };
        return .success;
    }
    fn mSigDestroy(_: hsa.Signal) callconv(.c) hsa.Status {
        current.sig_destroys += 1;
        return .success;
    }
    fn mSigStoreRelaxed(_: hsa.Signal, _: i64) callconv(.c) void {}
    fn mSigStoreRelease(sig: hsa.Signal, val: i64) callconv(.c) void {
        if (sig.handle == current.queue.doorbell_signal.handle) {
            current.doorbell_rings += 1;
            current.last_doorbell_val = val;
            const ring_mask: u64 = @as(u64, current.queue.size) - 1;
            // Snapshot kernargs and optionally retire packets up to val + 1 (mock CP).
            var idx: u64 = current.read_index;
            const target: u64 = if (val >= 0) @as(u64, @intCast(val)) + 1 else current.read_index;
            while (idx < target and idx < current.write_index) : (idx += 1) {
                const slot: usize = @intCast(idx & ring_mask);
                const pkt = current.queue_packets[slot];
                if (idx < current.captured_ka.len) {
                    if (pkt.kernarg_address) |kp| {
                        const src: [*]const u8 = @ptrCast(kp);
                        const n = @min(@as(usize, current.kernarg_size), current.captured_ka[@intCast(idx)].len);
                        @memcpy(current.captured_ka[@intCast(idx)][0..n], src[0..n]);
                        current.captured_ka_len[@intCast(idx)] = n;
                    }
                }
                if (current.retired_packet_count < current.retired_headers.len) {
                    current.retired_headers[current.retired_packet_count] = pkt.full_header;
                    current.retired_grid_x[current.retired_packet_count] = pkt.grid_size_x;
                    current.retired_packet_count += 1;
                }
            }
            if (current.auto_retire_on_doorbell and target > current.read_index) {
                current.read_index = @min(target, current.write_index);
            }
            current.captured_ka_count = @intCast(current.write_index);
        } else if (val == 1) {
            current.sig_resets += 1;
        }
    }
    fn mSigWait(_: hsa.Signal, _: hsa.SignalCondition, _: i64, _: u64, _: hsa.WaitState) callconv(.c) i64 {
        _ = current.wait_calls.fetchAdd(1, .acq_rel);
        if (current.on_wait) |hook| hook();
        if (current.spurious_wait_returns.fetchSub(1, .acq_rel) > 0) return 1;
        return current.wait_return_val.load(.acquire);
    }
};

/// A thread that waited for the same signal gives it back a little later than `cmdWait` returns.
fn expectPooledSignals(stream: H, n: usize) !void {
    const s = as(Stream, stream);
    for (0..2000) |_| {
        _ = std.c.pthread_mutex_lock(&s.pool_mu);
        const len = s.free_signals.items.len;
        _ = std.c.pthread_mutex_unlock(&s.pool_mu);
        if (len == n) return;
        var ts = std.c.timespec{ .sec = 0, .nsec = 1 * std.time.ns_per_ms };
        _ = std.c.nanosleep(&ts, null);
    }
    return error.TestUnexpectedResult;
}

test "rdna4_hsa: MockHSA Strix Halo device init, PCI BDF, buffers, precompiled HSACO, AQL batch, and completion hook" {
    var mock: MockHsaState = .{};
    mock.reset();

    {
        var info: hal.DeviceInfo = .{};
        const dev = try initWithRuntime(MockHsaState.runtime(), null, .{ .flags = hal.BACKEND_CONFIG_RDNA_TRANSPORT_AQL }, &info);
        defer deviceRelease(dev);

        try std.testing.expectEqual(hal.BackendKind.rdna4_hsa, info.backend);
        try std.testing.expectEqualStrings("AMD Radeon 8060S Graphics", info.name());
        try std.testing.expectEqualStrings("gfx1151", info.archName());
        try std.testing.expectEqualStrings("0000:c3:00.0", info.pciBusId());
        try std.testing.expectEqual(@as(u32, 40), info.gpu_core_count);
        try std.testing.expectEqual(@as(u32, 32), info.warp_size);
        try std.testing.expectEqual(@as(u32, 1024), info.max_threads_per_block);
        try std.testing.expect(info.has_unified_memory);

        var arch_out: [32]u8 = undefined;
        try std.testing.expectEqualStrings("gfx1151", deviceArchName(dev, &arch_out));

        // Stream + unified buffer + host wrap + H2D/D2H round-trip
        const stream = try streamCreate(dev);
        defer streamRelease(stream);

        const raw_buf = try bufferAlloc(dev, 256, .unified_shared);
        defer bufferRelease(raw_buf.raw);
        try std.testing.expect(raw_buf.host_ptr != null);

        var src_data: [16]u8 = undefined;
        for (&src_data, 0..) |*b, i| b.* = @intCast(i * 7 + 3);
        try copyH2D(stream, raw_buf.raw, raw_buf.host_ptr, raw_buf.len, 16, &src_data);
        var dst_data: [16]u8 = @splat(0);
        try copyD2H(stream, &dst_data, raw_buf.raw, raw_buf.host_ptr, raw_buf.len, 16);
        try std.testing.expectEqualSlices(u8, &src_data, &dst_data);

        var host_backing: [128]u8 align(64) = @splat(0x5A);
        const wrapped = try bufferWrapHostNoCopy(dev, &host_backing, host_backing.len);
        try std.testing.expectEqual(@as(u32, 1), mock.locks);
        bufferRelease(wrapped);
        try std.testing.expectEqual(@as(u32, 1), mock.unlocks);

        // Precompiled HSACO registration (1 executable load shared across lookups)
        const fake_elf = "\x7fELF\x02\x01\x01\x40fake-hsaco-payload";
        var fake_sha: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(fake_elf, &fake_sha, .{});
        const entries = [_]hal.PrecompiledEntry{
            hal.PrecompiledEntry.init(fake_sha, 1, .fast),
        };
        try kernelRegisterPrecompiled(dev, fake_elf, &entries);
        try std.testing.expectEqual(@as(u32, 1), mock.exe_loads);

        // Refuses HIP C JIT, refuses non-ELF, refuses missing symbol, refuses precise on prebuilt
        try std.testing.expectError(Error.UnsupportedOperation, kernelCompile(dev, .hip_c, "extern \"C\" __global__ void f(){}", "f", .fast));
        try std.testing.expectError(Error.PipelineCompileFailed, kernelCompile(dev, .hsaco, "NOT_ELF", "other", .fast));
        try std.testing.expectError(Error.PipelineCompileFailed, kernelCompile(dev, .hsaco, fake_elf, "k_qsa_samp_topk", .precise));
        try std.testing.expectError(Error.FunctionNotFound, kernelCompile(dev, .hsaco, fake_elf, "missing_kernel", .fast));

        const ck = try kernelCompile(dev, .hsaco, fake_elf, "k_qsa_samp_topk", .fast);
        defer kernelRelease(ck.raw);
        try std.testing.expectEqual(@as(u32, 1), mock.exe_loads); // Reused registered archive
        try std.testing.expectEqual(@as(?u32, 17920), ck.static_tg_memory_bytes);

        // Multi-dispatch single-CB concurrent encoder + explicit barrier + timeline event + completion hook
        const ev = try eventCreate(dev);
        defer eventRelease(ev);

        const HookCtx = struct {
            calls: u32 = 0,
            last_status: c_int = 999,
            fn cb(ctx: ?*anyopaque, status: c_int) callconv(.c) void {
                const self: *@This() = @ptrCast(@alignCast(ctx.?));
                self.calls += 1;
                self.last_status = status;
            }
        };
        var hctx: HookCtx = .{};

        const cmd = try cmdBegin(stream, false);
        try cmdSignalEvent(cmd, ev, 7);
        try cmdAddCompletedHandler(cmd, HookCtx.cb, &hctx);

        const enc = try cmdBeginComputeConcurrent(cmd);
        encSetKernel(enc, ck.raw);
        // Dispatch 0: single packed struct in slot 0 (plasm ABI)
        var ka0: [32]u8 = @splat(0);
        ka0[0] = 1;
        ka0[1] = 2;
        ka0[2] = 3;
        ka0[3] = 4;
        encSetBytes(enc, &ka0, ka0.len, 0);
        encSetSharedMem(enc, 1024, 0);
        encLaunchBlocks(enc, .{ 4, 1, 1 }, .{ 256, 1, 1 });

        // Dispatch 1: after explicit barrier, multi-slot buffer + u32 params
        encBarrier(enc);
        encSetBuffer(enc, raw_buf.raw, 64, 0);
        const param_u32: u32 = 0x1234_5678;
        encSetBytes(enc, &param_u32, @sizeOf(u32), 1);
        encSetSharedMem(enc, 0, 0);
        encLaunchThreads(enc, .{ 300, 1, 1 }, .{ 64, 1, 1 });
        encEnd(enc);

        try cmdCommitAsync(cmd);
        try std.testing.expectEqual(@as(u32, 1), mock.doorbell_rings);
        try std.testing.expectEqual(@as(i64, 1), mock.last_doorbell_val);
        try std.testing.expectEqual(@as(u64, 2), mock.write_index);

        // Verify AQL packet 0 (barrier=1 for commit stream order, AGENT release scope, grid = 4*256 = 1024, LDS = 17920 + 1024, no completion signal)
        const p0 = mock.queue_packets[0];
        try std.testing.expectEqual(hsa.buildDispatchFullHeaderWithScope(1, true, hsa.FENCE_SCOPE_SYSTEM, hsa.FENCE_SCOPE_AGENT), p0.full_header);
        try std.testing.expectEqual(@as(u32, 1024), p0.grid_size_x);
        try std.testing.expectEqual(@as(u16, 256), p0.workgroup_size_x);
        try std.testing.expectEqual(@as(u32, 17920 + 1024), p0.group_segment_size);
        try std.testing.expectEqual(@as(u64, 0), p0.completion_signal.handle);
        try std.testing.expectEqualSlices(u8, &ka0, mock.captured_ka[0][0..32]);

        // Verify AQL packet 1 (barrier set, AGENT acquire / SYSTEM release on final packet, grid = ceil(300/64)*64 = 320, completion signal attached, packed buffer+u32)
        const p1 = mock.queue_packets[1];
        try std.testing.expectEqual(hsa.buildDispatchFullHeaderWithScope(1, true, hsa.FENCE_SCOPE_AGENT, hsa.FENCE_SCOPE_SYSTEM), p1.full_header);
        try std.testing.expectEqual(@as(u32, 320), p1.grid_size_x);
        try std.testing.expectEqual(@as(u16, 64), p1.workgroup_size_x);
        try std.testing.expect(p1.completion_signal.handle != 0);
        const want_addr: u64 = @intFromPtr(raw_buf.host_ptr.?) + 64;
        try std.testing.expectEqual(want_addr, std.mem.readInt(u64, mock.captured_ka[1][0..8], .little));
        try std.testing.expectEqual(param_u32, std.mem.readInt(u32, mock.captured_ka[1][8..12], .little));

        _ = try cmdWait(cmd, 0);
        try std.testing.expectEqual(@as(u32, 1), hctx.calls);
        try std.testing.expectEqual(@as(c_int, 0), hctx.last_status);
        try std.testing.expectEqual(@as(u64, 7), eventValue(ev));
    }
    // Zero-leak lifecycle proof after deviceRelease
    try std.testing.expectEqual(@as(u32, 1), mock.init_calls);
    try std.testing.expectEqual(@as(u32, 1), mock.shutdown_calls);
    try std.testing.expectEqual(mock.pool_allocs, mock.pool_frees);
    try std.testing.expectEqual(mock.locks, mock.unlocks);
    try std.testing.expectEqual(mock.exe_loads, mock.exe_destroys);
    try std.testing.expectEqual(mock.ka_allocs, mock.ka_frees);
}

test "rdna4_hsa: MockHSA discrete RDNA 4 DMA copy, non-zero private_segment refusal, and timeout callback" {
    var mock: MockHsaState = .{
        .gpu_isa = "gfx1201",
        .product_name = "AMD Radeon AI PRO R9700",
        .cu_count = 64,
        .coarse_all_access = false,
        .kernarg_size = 16,
    };
    mock.reset();

    var info: hal.DeviceInfo = .{};
    const dev = try initWithRuntime(MockHsaState.runtime(), null, .{ .flags = hal.BACKEND_CONFIG_RDNA_TRANSPORT_AQL }, &info);
    defer deviceRelease(dev);

    try std.testing.expect(!info.has_unified_memory);
    try std.testing.expectEqual(hal.MatrixAccel.amd_rdna4_wmma, info.matrix_accel);

    const stream = try streamCreate(dev);
    defer streamRelease(stream);

    // Discrete device_local buffer uses HSA DMA async copy
    const dev_buf = try bufferAlloc(dev, 128, .device_local);
    defer bufferRelease(dev_buf.raw);
    try std.testing.expect(dev_buf.host_ptr == null);

    const payload = "rdna4-dma-check!";
    try copyH2D(stream, dev_buf.raw, dev_buf.host_ptr, dev_buf.len, 0, payload);
    var readback: [payload.len]u8 = @splat(0);
    try copyD2H(stream, &readback, dev_buf.raw, dev_buf.host_ptr, dev_buf.len, 0);
    try std.testing.expectEqualSlices(u8, payload, &readback);
    try std.testing.expectEqual(@as(u32, 2), mock.async_copies);

    // Non-zero private_segment_size (register spill) refused fail-closed
    mock.private_seg = 64;
    const fake_elf = "\x7fELF\x02\x01\x01\x40spill-kernel";
    try std.testing.expectError(Error.PipelineCompileFailed, kernelCompile(dev, .hsaco, fake_elf, "spiller", .fast));
    mock.private_seg = 0;

    // Dispatch timeout loops until deadline, fires completion handler with -2 (N3/A3), and leaks GPU-visible kernargs + signal safely (B4).
    const ck = try kernelCompile(dev, .hsaco, fake_elf, "ok_kernel", .fast);
    defer kernelRelease(ck.raw);

    const HookCtx = struct {
        calls: u32 = 0,
        last_status: c_int = 0,
        fn cb(ctx: ?*anyopaque, status: c_int) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.calls += 1;
            self.last_status = status;
        }
    };
    var hctx: HookCtx = .{};
    as(Device, dev).dispatch_timeout_ns = 2 * std.time.ns_per_ms;
    mock.wait_return_val.store(1, .release); // Simulate real timeout (signal never reaches 0)

    const ka_frees_before = mock.ka_frees;
    const sig_destroys_before = mock.sig_destroys;
    const cmd = try cmdBegin(stream, false);
    try cmdAddCompletedHandler(cmd, HookCtx.cb, &hctx);
    const enc = try cmdBeginCompute(cmd);
    encSetKernel(enc, ck.raw);
    encSetBuffer(enc, dev_buf.raw, 0, 0);
    encLaunchBlocks(enc, .{ 1, 1, 1 }, .{ 32, 1, 1 });
    encEnd(enc);
    try cmdCommitAsync(cmd);
    try std.testing.expectError(Error.CommandBufferExecutionFailed, cmdWait(cmd, 0));
    try std.testing.expectEqual(@as(u32, 1), hctx.calls);
    try std.testing.expectEqual(@as(c_int, -2), hctx.last_status);
    try std.testing.expectEqual(ka_frees_before, mock.ka_frees);
    try std.testing.expectEqual(sig_destroys_before, mock.sig_destroys);
    try std.testing.expect(mock.wait_calls.load(.acquire) >= 1);
}

test "rdna4_hsa: MockHSA encReplayBatch patches buffer addresses and honors barrier modes" {
    var mock: MockHsaState = .{ .kernarg_size = 16 };
    mock.reset();

    var info: hal.DeviceInfo = .{};
    const dev = try initWithRuntime(MockHsaState.runtime(), null, .{ .flags = hal.BACKEND_CONFIG_RDNA_TRANSPORT_AQL }, &info);
    defer deviceRelease(dev);

    const stream = try streamCreate(dev);
    defer streamRelease(stream);

    const b0 = try bufferAlloc(dev, 256, .unified_shared);
    defer bufferRelease(b0.raw);
    const b1 = try bufferAlloc(dev, 256, .unified_shared);
    defer bufferRelease(b1.raw);

    const fake_elf = "\x7fELF\x02\x01\x01\x40replay-kernel";
    const ck = try kernelCompile(dev, .hsaco, fake_elf, "k_replay", .fast);
    defer kernelRelease(ck.raw);

    const scalar_pool = [_]u8{ 0xAA, 0xBB, 0xCC, 0xDD };
    const cmds = [_]hal.ReplayCmd{
        .{
            .pso = ck.raw,
            .binding_start = 0,
            .binding_count = 2,
            .barrier_before = 0,
            .use_threadgroups = 1,
            .grid = .{ 2, 1, 1 },
            .tg = .{ 64, 1, 1 },
            .tgmem_len = 0,
            .tgmem_idx = 0,
        },
        .{
            .pso = ck.raw,
            .binding_start = 2,
            .binding_count = 2,
            .barrier_before = 1,
            .use_threadgroups = 1,
            .grid = .{ 4, 1, 1 },
            .tg = .{ 32, 1, 1 },
            .tgmem_len = 512,
            .tgmem_idx = 0,
        },
    };
    const binds = [_]hal.ReplayBind{
        .{ .mtl_buf = b0.raw, .offset_or_len = 32, .bytes_pool_off = 0, .patch_id = 0, .slot = 0, .kind = 0 },
        .{ .mtl_buf = null, .offset_or_len = 4, .bytes_pool_off = 0, .patch_id = 0, .slot = 1, .kind = 1 },
        .{ .mtl_buf = null, .offset_or_len = 16, .bytes_pool_off = 0, .patch_id = 0, .slot = 0, .kind = 2 },
        .{ .mtl_buf = null, .offset_or_len = 4, .bytes_pool_off = 0, .patch_id = 0, .slot = 1, .kind = 1 },
    };
    const patches = [_]hal.ReplayPatchTensor{
        .{ .mtl_buf = b1.raw, .byte_offset = 64 },
    };

    const cmd = try cmdBegin(stream, false);
    const enc = try cmdBeginComputeConcurrent(cmd);
    try encReplayBatch(enc, &cmds, cmds.len, &binds, binds.len, &scalar_pool, scalar_pool.len, &patches, patches.len, 0);
    encEnd(enc);
    _ = try cmdCommitAndWait(cmd, 0);

    try std.testing.expectEqual(@as(u64, 2), mock.write_index);
    try std.testing.expectEqual(hsa.buildDispatchFullHeaderWithScope(1, true, hsa.FENCE_SCOPE_SYSTEM, hsa.FENCE_SCOPE_AGENT), mock.queue_packets[0].full_header);
    try std.testing.expectEqual(hsa.buildDispatchFullHeaderWithScope(1, true, hsa.FENCE_SCOPE_AGENT, hsa.FENCE_SCOPE_SYSTEM), mock.queue_packets[1].full_header);
    try std.testing.expectEqual(@as(u32, 128), mock.queue_packets[0].grid_size_x);
    try std.testing.expectEqual(@as(u32, 128), mock.queue_packets[1].grid_size_x);
    try std.testing.expectEqual(@as(u32, 17920 + 512), mock.queue_packets[1].group_segment_size);

    const addr0: u64 = @intFromPtr(b0.host_ptr.?) + 32;
    const addr1: u64 = @intFromPtr(b1.host_ptr.?) + 64 + 16;
    try std.testing.expectEqual(addr0, std.mem.readInt(u64, mock.captured_ka[0][0..8], .little));
    try std.testing.expectEqual(addr1, std.mem.readInt(u64, mock.captured_ka[1][0..8], .little));
    try std.testing.expectEqualSlices(u8, &scalar_pool, mock.captured_ka[1][8..12]);
}

test "rdna4_hsa: MockHSA encReplayBatch applies every patch rule of the backend header" {
    var mock: MockHsaState = .{ .kernarg_size = 16 };
    mock.reset();

    var info: hal.DeviceInfo = .{};
    const dev = try initWithRuntime(MockHsaState.runtime(), null, .{ .flags = hal.BACKEND_CONFIG_RDNA_TRANSPORT_AQL }, &info);
    defer deviceRelease(dev);
    const stream = try streamCreate(dev);
    defer streamRelease(stream);
    const buf = try bufferAlloc(dev, 256, .unified_shared);
    defer bufferRelease(buf.raw);
    const ck = try kernelCompile(dev, .hsaco, "\x7fELF\x02\x01\x01\x40patch-kernel", "k_patch", .fast);
    defer kernelRelease(ck.raw);

    const table = hal.replay_patch_cases;
    const cmds = [_]hal.ReplayCmd{.{
        .pso = ck.raw,
        .binding_start = 0,
        .binding_count = 1,
        .barrier_before = 0,
        .use_threadgroups = 1,
        .grid = .{ 1, 1, 1 },
        .tg = .{ 64, 1, 1 },
        .tgmem_len = 0,
        .tgmem_idx = 0,
    }};
    var failed: usize = 0;
    for (table.cases) |case| {
        const binds = [_]hal.ReplayBind{.{ .mtl_buf = null, .offset_or_len = case.offset, .bytes_pool_off = case.len, .patch_id = case.patch_id, .slot = 0, .kind = 2 }};
        const patches = [_]hal.ReplayPatchTensor{case.patch(buf.raw)};
        const cmd = try cmdBegin(stream, false);
        const enc = try cmdBeginCompute(cmd);
        const got = encReplayBatch(enc, &cmds, 1, &binds, 1, null, 0, &patches, 1, 0);
        const ok = if (case.want) |want| ok: {
            const packet: usize = @intCast(mock.write_index);
            got catch {
                cmdRelease(cmd);
                break :ok false;
            };
            _ = try cmdCommitAndWait(cmd, 0);
            var want_ka: [16]u8 = @splat(0);
            if (case.buffer_offset != null) {
                std.mem.writeInt(u64, want_ka[0..8], @intFromPtr(buf.host_ptr.?) + want, .little);
            } else {
                want_ka[0..table.VALUE_BYTES].* = table.source[want..][0..table.VALUE_BYTES].*;
            }
            break :ok std.mem.eql(u8, &want_ka, mock.captured_ka[packet][0..want_ka.len]);
        } else ok: {
            defer cmdRelease(cmd);
            break :ok got == Error.InvalidShape and as(Command, cmd).launches.items.len == 0;
        };
        if (!ok) {
            std.debug.print("case: {s}\n", .{case.name});
            failed += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), failed);
}

test "rdna4_hsa: B1 ring backpressure handles 6 launches on a 4-slot ring without overwrite" {
    var mock: MockHsaState = .{
        .queue_size_override = 4,
        .kernarg_size = 16,
    };
    mock.reset();

    var info: hal.DeviceInfo = .{};
    const dev = try initWithRuntime(MockHsaState.runtime(), null, .{ .flags = hal.BACKEND_CONFIG_RDNA_TRANSPORT_AQL }, &info);
    defer deviceRelease(dev);

    const stream = try streamCreate(dev);
    defer streamRelease(stream);
    const buf = try bufferAlloc(dev, 128, .unified_shared);
    defer bufferRelease(buf.raw);

    const fake_elf = "\x7fELF\x02\x01\x01\x40ring-wrap";
    const ck = try kernelCompile(dev, .hsaco, fake_elf, "k_ring", .fast);
    defer kernelRelease(ck.raw);

    const cmd = try cmdBegin(stream, false);
    const enc = try cmdBeginCompute(cmd);
    encSetKernel(enc, ck.raw);
    encSetBuffer(enc, buf.raw, 0, 0);
    for (1..7) |i| {
        encLaunchBlocks(enc, .{ @intCast(i), 1, 1 }, .{ 32, 1, 1 });
    }
    encEnd(enc);
    _ = try cmdCommitAndWait(cmd, 0);

    try std.testing.expectEqual(@as(u64, 6), mock.write_index);
    try std.testing.expectEqual(@as(u64, 6), mock.read_index);
    try std.testing.expect(mock.doorbell_rings >= 2); // Flushed ring at slot 4 before wrapping
    try std.testing.expectEqual(@as(u32, 6), mock.retired_packet_count);
    for (0..6) |i| {
        try std.testing.expectEqual(@as(u32, @intCast((i + 1) * 32)), mock.retired_grid_x[i]);
    }
}

test "rdna4_hsa: B2 concurrent 2-launch CB appends barrier-AND packet carrying completion signal" {
    var mock: MockHsaState = .{ .kernarg_size = 16 };
    mock.reset();

    var info: hal.DeviceInfo = .{};
    const dev = try initWithRuntime(MockHsaState.runtime(), null, .{ .flags = hal.BACKEND_CONFIG_RDNA_TRANSPORT_AQL }, &info);
    defer deviceRelease(dev);

    const stream = try streamCreate(dev);
    defer streamRelease(stream);
    const buf = try bufferAlloc(dev, 128, .unified_shared);
    defer bufferRelease(buf.raw);

    const fake_elf = "\x7fELF\x02\x01\x01\x40concurrent-b2";
    const ck = try kernelCompile(dev, .hsaco, fake_elf, "k_conc", .fast);
    defer kernelRelease(ck.raw);

    const cmd = try cmdBegin(stream, false);
    const enc = try cmdBeginComputeConcurrent(cmd);
    encSetKernel(enc, ck.raw);
    encSetBuffer(enc, buf.raw, 0, 0);
    encLaunchBlocks(enc, .{ 1, 1, 1 }, .{ 32, 1, 1 });
    encLaunchBlocks(enc, .{ 2, 1, 1 }, .{ 32, 1, 1 });
    encEnd(enc);
    try cmdCommitAsync(cmd);

    // 2 dispatches (p0 barrier=1, p1 barrier=0 concurrent) + 1 trailing barrier-AND carrying signal
    try std.testing.expectEqual(@as(u64, 3), mock.write_index);
    try std.testing.expectEqual(hsa.buildDispatchFullHeaderWithScope(1, true, hsa.FENCE_SCOPE_SYSTEM, hsa.FENCE_SCOPE_AGENT), mock.queue_packets[0].full_header);
    try std.testing.expectEqual(@as(u64, 0), mock.queue_packets[0].completion_signal.handle);
    try std.testing.expectEqual(hsa.buildDispatchFullHeaderWithScope(1, false, hsa.FENCE_SCOPE_AGENT, hsa.FENCE_SCOPE_AGENT), mock.queue_packets[1].full_header);
    try std.testing.expectEqual(@as(u64, 0), mock.queue_packets[1].completion_signal.handle);

    const bpkt: *const hsa.BarrierAndPacket = @ptrCast(@alignCast(&mock.queue_packets[2]));
    try std.testing.expectEqual(hsa.buildBarrierAndFullHeader(), bpkt.full_header);
    try std.testing.expect((bpkt.full_header & (@as(u32, 1) << hsa.PACKET_HEADER_BARRIER_SHIFT)) != 0);
    try std.testing.expect(bpkt.completion_signal.handle != 0);
    _ = try cmdWait(cmd, 0);
}

test "rdna4_hsa: B3 two commits set barrier=1 on first packet and allow pipelined same-stream cmdWaitEvent" {
    var mock: MockHsaState = .{ .kernarg_size = 16 };
    mock.reset();

    var info: hal.DeviceInfo = .{};
    const dev = try initWithRuntime(MockHsaState.runtime(), null, .{ .flags = hal.BACKEND_CONFIG_RDNA_TRANSPORT_AQL }, &info);
    defer deviceRelease(dev);

    const stream = try streamCreate(dev);
    defer streamRelease(stream);
    const buf = try bufferAlloc(dev, 128, .unified_shared);
    defer bufferRelease(buf.raw);
    const ev = try eventCreate(dev);
    defer eventRelease(ev);

    const fake_elf = "\x7fELF\x02\x01\x01\x40stream-order-b3";
    const ck = try kernelCompile(dev, .hsaco, fake_elf, "k_ord", .fast);
    defer kernelRelease(ck.raw);

    // Commit 1 signals event=1 (not yet awaited on host)
    const cmd1 = try cmdBegin(stream, false);
    try cmdSignalEvent(cmd1, ev, 1);
    const enc1 = try cmdBeginComputeConcurrent(cmd1);
    encSetKernel(enc1, ck.raw);
    encSetBuffer(enc1, buf.raw, 0, 0);
    encLaunchBlocks(enc1, .{ 1, 1, 1 }, .{ 32, 1, 1 });
    encEnd(enc1);
    try cmdCommitAsync(cmd1);

    // Commit 2 pipelines a same-stream wait on event=1 before cmd1 has drained on CPU
    const cmd2 = try cmdBegin(stream, false);
    try cmdWaitEvent(cmd2, ev, 1);
    const enc2 = try cmdBeginComputeConcurrent(cmd2);
    encSetKernel(enc2, ck.raw);
    encSetBuffer(enc2, buf.raw, 0, 0);
    encLaunchBlocks(enc2, .{ 2, 1, 1 }, .{ 32, 1, 1 });
    encEnd(enc2);
    try cmdCommitAsync(cmd2);

    try std.testing.expectEqual(@as(u64, 2), mock.write_index);
    try std.testing.expectEqual(hsa.buildDispatchFullHeader(1, true), mock.queue_packets[0].full_header);
    try std.testing.expectEqual(hsa.buildDispatchFullHeader(1, true), mock.queue_packets[1].full_header);

    _ = try cmdWait(cmd1, 0);
    _ = try cmdWait(cmd2, 0);
    try std.testing.expectEqual(@as(u64, 1), eventValue(ev));
}

test "rdna4_hsa: B4 spurious early signal wait returns loop until signal reaches 0" {
    var mock: MockHsaState = .{
        .kernarg_size = 16,
        .spurious_wait_returns = .init(3),
    };
    mock.reset();

    var info: hal.DeviceInfo = .{};
    const dev = try initWithRuntime(MockHsaState.runtime(), null, .{ .flags = hal.BACKEND_CONFIG_RDNA_TRANSPORT_AQL }, &info);
    defer deviceRelease(dev);

    {
        const stream = try streamCreate(dev);
        defer streamRelease(stream);
        const buf = try bufferAlloc(dev, 128, .unified_shared);
        defer bufferRelease(buf.raw);

        const fake_elf = "\x7fELF\x02\x01\x01\x40spurious-wait-b4";
        const ck = try kernelCompile(dev, .hsaco, fake_elf, "k_wait", .fast);
        defer kernelRelease(ck.raw);

        const cmd = try cmdBegin(stream, false);
        const enc = try cmdBeginCompute(cmd);
        encSetKernel(enc, ck.raw);
        encSetBuffer(enc, buf.raw, 0, 0);
        encLaunchBlocks(enc, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        encEnd(enc);
        _ = try cmdCommitAndWait(cmd, 0);
    }

    try std.testing.expect(mock.wait_calls.load(.acquire) >= 4);
    try std.testing.expectEqual(mock.ka_allocs, mock.ka_frees);
    try std.testing.expectEqual(mock.sig_creates, mock.sig_destroys);
}

test "rdna4_hsa: stream requests 4096-entry queue and clamps to agent power-of-two max" {
    try std.testing.expectEqual(@as(u32, 4096), clampedQueueSize(4096, 16384));
    try std.testing.expectEqual(@as(u32, 4096), clampedQueueSize(4096, 0));
    try std.testing.expectEqual(@as(u32, 2048), clampedQueueSize(4096, 3000));
    try std.testing.expectEqual(@as(u32, 1024), clampedQueueSize(4096, 1024));
    try std.testing.expectEqual(@as(u32, 1), clampedQueueSize(4096, 1));

    var mock: MockHsaState = .{ .queue_max_size = 16384 };
    mock.reset();
    var info: hal.DeviceInfo = .{};
    const dev = try initWithRuntime(MockHsaState.runtime(), null, .{ .flags = hal.BACKEND_CONFIG_RDNA_TRANSPORT_AQL }, &info);
    defer deviceRelease(dev);

    const s1 = try streamCreate(dev);
    defer streamRelease(s1);
    try std.testing.expectEqual(@as(u32, 4096), mock.requested_queue_size);

    mock.queue_max_size = 3000;
    const s2 = try streamCreate(dev);
    defer streamRelease(s2);
    try std.testing.expectEqual(@as(u32, 2048), mock.requested_queue_size);
}

test "rdna4_hsa: stream kernarg slab + signal pool yields 1 alloc on first CB and 0 allocs/frees in steady state" {
    var mock: MockHsaState = .{ .kernarg_size = 16 };
    mock.reset();

    var info: hal.DeviceInfo = .{};
    const dev = try initWithRuntime(MockHsaState.runtime(), null, .{ .flags = hal.BACKEND_CONFIG_RDNA_TRANSPORT_AQL }, &info);
    defer deviceRelease(dev);

    const fake_elf = "\x7fELF\x02\x01\x01\x40slab-reuse";
    const ck = try kernelCompile(dev, .hsaco, fake_elf, "k_slab", .fast);
    defer kernelRelease(ck.raw);

    {
        const stream = try streamCreate(dev);
        defer streamRelease(stream);

        // Commit 1: 8 launches pack into ONE 64 KiB kernarg slab and ONE completion signal.
        const cmd1 = try cmdBegin(stream, false);
        const enc1 = try cmdBeginCompute(cmd1);
        encSetKernel(enc1, ck.raw);
        for (0..8) |i| {
            const tag: u32 = @intCast(0xA000 + i);
            encSetBytes(enc1, &tag, @sizeOf(u32), 0);
            encLaunchBlocks(enc1, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        }
        encEnd(enc1);
        _ = try cmdCommitAndWait(cmd1, 0);
        try expectPooledSignals(stream, 1);

        try std.testing.expectEqual(@as(u32, 1), mock.ka_allocs);
        try std.testing.expectEqual(@as(u32, 0), mock.ka_frees);
        try std.testing.expectEqual(KERNARG_SLAB_MIN_BYTES, mock.last_ka_alloc_size);
        try std.testing.expectEqual(@as(u32, 1), mock.sig_creates);
        try std.testing.expectEqual(@as(u32, 0), mock.sig_destroys);
        // Every launch received its own distinct 64-byte-aligned slice inside the slab.
        for (0..8) |i| {
            try std.testing.expectEqual(@as(u32, @intCast(0xA000 + i)), std.mem.readInt(u32, mock.captured_ka[i][0..4], .little));
            if (i > 0) {
                const prev_addr = @intFromPtr(mock.queue_packets[i - 1].kernarg_address.?);
                const cur_addr = @intFromPtr(mock.queue_packets[i].kernarg_address.?);
                try std.testing.expectEqual(@as(usize, KERNARG_SLAB_ALIGN), cur_addr - prev_addr);
            }
        }

        // Commit 2: steady-state reuse -> ZERO new kernarg allocations, ZERO frees, signal reset once.
        const cmd2 = try cmdBegin(stream, false);
        const enc2 = try cmdBeginCompute(cmd2);
        encSetKernel(enc2, ck.raw);
        for (0..8) |i| {
            const tag: u32 = @intCast(0xB000 + i);
            encSetBytes(enc2, &tag, @sizeOf(u32), 0);
            encLaunchBlocks(enc2, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        }
        encEnd(enc2);
        _ = try cmdCommitAndWait(cmd2, 0);
        try expectPooledSignals(stream, 1);

        try std.testing.expectEqual(@as(u32, 1), mock.ka_allocs);
        try std.testing.expectEqual(@as(u32, 0), mock.ka_frees);
        try std.testing.expectEqual(@as(u32, 1), mock.sig_creates);
        try std.testing.expectEqual(@as(u32, 0), mock.sig_destroys);
        try std.testing.expectEqual(@as(u32, 1), mock.sig_resets);

        // Commit 3: >64 KiB total kernarg bytes (1100 launches * 64 B = 70,400 B -> 128 KiB slab) grows cleanly.
        const cmd3 = try cmdBegin(stream, false);
        const enc3 = try cmdBeginCompute(cmd3);
        encSetKernel(enc3, ck.raw);
        const tag3: u32 = 0xC001;
        encSetBytes(enc3, &tag3, @sizeOf(u32), 0);
        for (0..1100) |_| {
            encLaunchBlocks(enc3, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        }
        encEnd(enc3);
        _ = try cmdCommitAndWait(cmd3, 0);

        try std.testing.expectEqual(@as(u32, 2), mock.ka_allocs);
        try std.testing.expectEqual(@as(usize, 2 * KERNARG_SLAB_MIN_BYTES), mock.last_ka_alloc_size);
        try std.testing.expectEqual(@as(u32, 1), mock.sig_creates);
        try std.testing.expectEqual(@as(u32, 2), mock.sig_resets);
    }

    // Stream teardown frees every pooled slab and destroys every pooled signal cleanly.
    try std.testing.expectEqual(mock.ka_allocs, mock.ka_frees);
    try std.testing.expectEqual(mock.sig_creates, mock.sig_destroys);
}

test "rdna4_hsa: two async in-flight CBs use distinct slabs and signals without aliasing, and timeout never recycles" {
    var mock: MockHsaState = .{ .kernarg_size = 16 };
    mock.reset();

    var info: hal.DeviceInfo = .{};
    const dev = try initWithRuntime(MockHsaState.runtime(), null, .{ .flags = hal.BACKEND_CONFIG_RDNA_TRANSPORT_AQL }, &info);
    defer deviceRelease(dev);

    const fake_elf = "\x7fELF\x02\x01\x01\x40slab-async";
    const ck = try kernelCompile(dev, .hsaco, fake_elf, "k_async", .fast);
    defer kernelRelease(ck.raw);

    {
        const stream = try streamCreate(dev);
        defer streamRelease(stream);

        mock.wait_return_val.store(1, .release); // The GPU runs both until the checks below are done.
        const c1 = try cmdBegin(stream, false);
        const e1 = try cmdBeginCompute(c1);
        encSetKernel(e1, ck.raw);
        const v1: u32 = 0x1111_2222;
        encSetBytes(e1, &v1, @sizeOf(u32), 0);
        encLaunchBlocks(e1, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        encEnd(e1);
        try cmdCommitAsync(c1);

        const c2 = try cmdBegin(stream, false);
        const e2 = try cmdBeginCompute(c2);
        encSetKernel(e2, ck.raw);
        const v2: u32 = 0x3333_4444;
        encSetBytes(e2, &v2, @sizeOf(u32), 0);
        encLaunchBlocks(e2, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        encEnd(e2);
        try cmdCommitAsync(c2);

        // Both in-flight CBs must have distinct slabs and distinct signals.
        try std.testing.expectEqual(@as(u32, 2), mock.ka_allocs);
        try std.testing.expectEqual(@as(u32, 2), mock.sig_creates);
        try std.testing.expect(mock.queue_packets[0].kernarg_address != mock.queue_packets[1].kernarg_address);
        try std.testing.expect(mock.queue_packets[0].completion_signal.handle != mock.queue_packets[1].completion_signal.handle);

        mock.wait_return_val.store(0, .release);
        _ = try cmdWait(c1, 0);
        _ = try cmdWait(c2, 0);
        try expectPooledSignals(stream, 2);
        try std.testing.expectEqual(@as(u32, 0), mock.ka_frees);

        // Force timeout on a single-slab stream to prove timed-out slab + signal are NEVER recycled.
        as(Device, dev).dispatch_timeout_ns = 1;
        mock.wait_return_val.store(1, .release);

        const c_to = try cmdBegin(stream, false);
        const e_to = try cmdBeginCompute(c_to);
        encSetKernel(e_to, ck.raw);
        encSetBytes(e_to, &v1, @sizeOf(u32), 0);
        encLaunchBlocks(e_to, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        encEnd(e_to);
        try std.testing.expectError(Error.CommandBufferExecutionFailed, cmdCommitAndWait(c_to, 0));
        try expectPooledSignals(stream, 1);
    }

    // The timed-out command used one of the two slabs and signals, and the lost device frees nothing.
    try std.testing.expectEqual(@as(u32, 2), mock.ka_allocs);
    try std.testing.expectEqual(@as(u32, 0), mock.ka_frees);
    try std.testing.expectEqual(@as(u32, 2), mock.sig_creates);
    try std.testing.expectEqual(@as(u32, 0), mock.sig_destroys);
}

test "rdna4_hsa: discrete VRAM copy reuses stream DMA stage + signal across steady-state H2D/D2H and grows cleanly" {
    var mock: MockHsaState = .{ .gpu_isa = "gfx1201", .coarse_all_access = false };
    mock.reset();

    {
        var info: hal.DeviceInfo = undefined;
        const dev = try initWithRuntime(MockHsaState.runtime(), null, .{ .flags = hal.BACKEND_CONFIG_RDNA_TRANSPORT_AQL }, &info);
        defer deviceRelease(dev);
        const stream = try streamCreate(dev);
        defer streamRelease(stream);

        const buf_sz: usize = 128 * 1024;
        const buf = try bufferAlloc(dev, buf_sz, .device_local);
        defer bufferRelease(buf.raw);
        try std.testing.expect(buf.host_ptr == null);
        // 1 pool alloc for device buffer so far, 0 staging allocs.
        try std.testing.expectEqual(@as(u32, 1), mock.pool_allocs);

        var src_small: [1024]u8 = undefined;
        var dst_small: [1024]u8 = @splat(0);
        for (&src_small, 0..) |*v, i| v.* = @truncate(i * 13 + 7);

        // 5 H2D + 5 D2H copies <= 64 KiB: 1 staging alloc + 1 allow_access + 1 signal create, 0 frees!
        for (0..5) |_| {
            try copyH2D(stream, buf.raw, buf.host_ptr, buf_sz, 0, &src_small);
            try copyD2H(stream, &dst_small, buf.raw, buf.host_ptr, buf_sz, 0);
            try std.testing.expectEqualSlices(u8, &src_small, &dst_small);
        }
        try std.testing.expectEqual(@as(u32, 10), mock.async_copies);
        try std.testing.expectEqual(@as(u32, 2), mock.pool_allocs); // 1 dev buf + 1 reusable 64 KiB stage
        try std.testing.expectEqual(@as(u32, 0), mock.pool_frees);
        try std.testing.expectEqual(@as(u32, 1), mock.allow_access_calls);
        try std.testing.expectEqual(@as(u32, 1), mock.sig_creates);
        try std.testing.expectEqual(@as(u32, 0), mock.sig_destroys);
        try std.testing.expectEqual(@as(u32, 9), mock.sig_resets);

        // Growing to 128 KiB replaces the 64 KiB stage cleanly (1 more alloc + 1 free of old stage).
        const src_big = try std.testing.allocator.alloc(u8, buf_sz);
        defer std.testing.allocator.free(src_big);
        const dst_big = try std.testing.allocator.alloc(u8, buf_sz);
        defer std.testing.allocator.free(dst_big);
        for (src_big, 0..) |*v, i| v.* = @truncate(i * 31 + 3);
        try copyH2D(stream, buf.raw, buf.host_ptr, buf_sz, 0, src_big);
        try copyD2H(stream, dst_big, buf.raw, buf.host_ptr, buf_sz, 0);
        try std.testing.expectEqualSlices(u8, src_big, dst_big);
        try std.testing.expectEqual(@as(u32, 3), mock.pool_allocs);
        try std.testing.expectEqual(@as(u32, 1), mock.pool_frees);
        try std.testing.expectEqual(@as(u32, 2), mock.allow_access_calls);
        try std.testing.expectEqual(@as(u32, 1), mock.sig_creates);
    }

    // Teardown frees device buffer + final 128 KiB stage and destroys the reusable copy signal.
    try std.testing.expectEqual(mock.pool_allocs, mock.pool_frees);
    try std.testing.expectEqual(mock.sig_creates, mock.sig_destroys);
}

test "rdna4_hsa: discrete VRAM copy timeout loses the device: no reuse, no free, no more work on any stream" {
    var mock: MockHsaState = .{ .gpu_isa = "gfx1201", .coarse_all_access = false };
    mock.reset();

    {
        var info: hal.DeviceInfo = undefined;
        const dev = try initWithRuntime(MockHsaState.runtime(), null, .{ .flags = hal.BACKEND_CONFIG_RDNA_TRANSPORT_AQL }, &info);
        defer deviceRelease(dev);
        const stream = try streamCreate(dev);
        defer streamRelease(stream);

        const other = try streamCreate(dev);
        defer streamRelease(other);
        const ck = try kernelCompile(dev, .hsaco, "\x7fELF\x02\x01\x01\x40copy-lost", "k_copy", .fast);
        defer kernelRelease(ck.raw);

        const buf = try bufferAlloc(dev, 4096, .device_local);
        defer bufferRelease(buf.raw);

        var data: [64]u8 = @splat(0x5A);
        as(Device, dev).dispatch_timeout_ns = 1;
        mock.wait_return_val.store(1, .release);
        try std.testing.expectError(Error.CommandBufferExecutionFailed, copyH2D(stream, buf.raw, buf.host_ptr, 4096, 0, &data));

        // Timed-out stage + signal must be abandoned (not freed, not reused on next copy).
        const s_ptr = as(Stream, stream);
        try std.testing.expect(s_ptr.copy_stage_ptr == null);
        try std.testing.expect(s_ptr.copy_sig == null);

        // The old copy may still write its target, so nothing else may touch it, although the GPU answers again.
        mock.wait_return_val.store(0, .release);
        for ([_]H{ stream, other }) |s| {
            var out: [64]u8 = @splat(0);
            try std.testing.expectError(Error.CommandBufferExecutionFailed, copyH2D(s, buf.raw, buf.host_ptr, 4096, 0, &data));
            try std.testing.expectError(Error.CommandBufferExecutionFailed, copyD2H(s, &out, buf.raw, buf.host_ptr, 4096, 0));
            try std.testing.expectError(Error.CommandBufferExecutionFailed, pm4SubmitNormal(s, ck.raw, 1));
        }
        try std.testing.expectEqual(@as(u32, 1), mock.async_copies);
        try std.testing.expectEqual(@as(u64, 0), mock.write_index);
    }

    // The target and the stage stay, and the HSA runtime stays up.
    try std.testing.expectEqual(@as(u32, 2), mock.pool_allocs);
    try std.testing.expectEqual(@as(u32, 0), mock.pool_frees);
    try std.testing.expectEqual(@as(u32, 1), mock.sig_creates);
    try std.testing.expectEqual(@as(u32, 0), mock.sig_destroys);
    try std.testing.expectEqual(@as(u32, 0), mock.shutdown_calls);
}

test "rdna4_hsa: streaming submit B1a drains published packets on mid-encode failure and leaks slabs on drain timeout" {
    var mock: MockHsaState = .{ .kernarg_size = 16 };
    mock.reset();

    {
        var info: hal.DeviceInfo = .{};
        const dev = try initWithRuntime(MockHsaState.runtime(), null, .{ .flags = hal.BACKEND_CONFIG_RDNA_TRANSPORT_AQL }, &info);
        defer deviceRelease(dev);
        const stream = try streamCreate(dev);
        defer streamRelease(stream);
        const ck = try kernelCompile(dev, .hsaco, "\x7fELF\x02\x01\x01\x40stream-b1a", "k_s", .fast);
        defer kernelRelease(ck.raw);

        // Case 1: 3 valid launches, then invalid launch (grid_x=0). cmdCommitAsync must drain via BarrierAndPacket before releasing slab!
        const c1 = try cmdBegin(stream, true);
        const e1 = try cmdBeginCompute(c1);
        const v: u32 = 0x1234_5678;
        for (0..3) |_| {
            encSetKernel(e1, ck.raw);
            encSetBytes(e1, &v, @sizeOf(u32), 0);
            encLaunchBlocks(e1, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        }
        encSetKernel(e1, ck.raw);
        encLaunchBlocks(e1, .{ 0, 1, 1 }, .{ 32, 1, 1 }); // sets c1.failure = InvalidShape
        encEnd(e1);
        try std.testing.expectError(Error.InvalidShape, cmdCommitAsync(c1));
        // Drain barrier packet was emitted (3 dispatches + 1 barrier = 4) and waited on before returning slab!
        try std.testing.expectEqual(@as(u64, 4), mock.write_index);
        try std.testing.expect(mock.wait_calls.load(.acquire) >= 1);
        try std.testing.expectEqual(@as(u32, 1), mock.ka_allocs);
        cmdRelease(c1);
        try expectPooledSignals(stream, 1);

        // Case 2: mid-encode failure where the drain wait times out -> slab MUST stay leaked (not recycled!).
        // The packet may still run, so the commit is accepted and the wait returns the first error.
        as(Device, dev).dispatch_timeout_ns = 1;
        mock.wait_return_val.store(1, .release);

        const c2 = try cmdBegin(stream, true);
        const e2 = try cmdBeginCompute(c2);
        encSetKernel(e2, ck.raw);
        encSetBytes(e2, &v, @sizeOf(u32), 0);
        encLaunchBlocks(e2, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        encLaunchBlocks(e2, .{ 0, 1, 1 }, .{ 32, 1, 1 });
        encEnd(e2);
        try cmdCommitAsync(c2);
        try std.testing.expectError(Error.InvalidShape, cmdWait(c2, 0));

        // The next streaming CB must allocate a NEW slab (ka_allocs 1 -> 2), never reuse timed-out slab 1,
        // and the lost device refuses its commit although the GPU answers again.
        mock.wait_return_val.store(0, .release);
        const c3 = try cmdBegin(stream, true);
        try std.testing.expectEqual(@as(u32, 2), mock.ka_allocs);
        try std.testing.expectError(Error.CommandBufferExecutionFailed, cmdCommitAndWait(c3, 0));
    }

    try std.testing.expectEqual(@as(u32, 2), mock.ka_allocs);
    try std.testing.expectEqual(@as(u32, 0), mock.ka_frees);
}

test "rdna4_hsa: streaming submit B1b slab-growth alloc failure never double-pools the full slab" {
    var mock: MockHsaState = .{ .kernarg_size = 64, .fail_ka_alloc_after = 1 };
    mock.reset();

    {
        var info: hal.DeviceInfo = .{};
        const dev = try initWithRuntime(MockHsaState.runtime(), null, .{ .flags = hal.BACKEND_CONFIG_RDNA_TRANSPORT_AQL }, &info);
        defer deviceRelease(dev);
        const stream = try streamCreate(dev);
        defer streamRelease(stream);
        const ck = try kernelCompile(dev, .hsaco, "\x7fELF\x02\x01\x01\x40stream-b1b", "k_grow", .fast);
        defer kernelRelease(ck.raw);

        const c = try cmdBegin(stream, true);
        const s_ptr = as(Stream, stream);
        const cmd_ptr = as(Command, c);
        // Fast-forward slab offset so the next 64-byte launch forces slab growth (which fails because fail_ka_alloc_after=1).
        cmd_ptr.stream_slab_off = cmd_ptr.kernarg_slab.?.cap;

        const e = try cmdBeginCompute(c);
        const v: u32 = 42;
        encSetKernel(e, ck.raw);
        encSetBytes(e, &v, @sizeOf(u32), 0);
        encLaunchBlocks(e, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        encEnd(e);

        try std.testing.expectError(Error.CommandBufferCommitFailed, cmdCommitAsync(c));
        cmdRelease(c);
        // Exactly 1 slab in free_slabs (never 2!).
        try std.testing.expectEqual(@as(usize, 1), s_ptr.free_slabs.items.len);
    }

    try std.testing.expectEqual(@as(u32, 1), mock.ka_allocs);
    try std.testing.expectEqual(@as(u32, 1), mock.ka_frees);
}

test "rdna4_hsa: streaming submit B1c avoids deadlock on older CB wait/release and fails closed on same-thread reentrant submit" {
    var mock: MockHsaState = .{ .kernarg_size = 16 };
    mock.reset();

    var info: hal.DeviceInfo = .{};
    const dev = try initWithRuntime(MockHsaState.runtime(), null, .{ .flags = hal.BACKEND_CONFIG_RDNA_TRANSPORT_AQL }, &info);
    defer deviceRelease(dev);
    const stream = try streamCreate(dev);
    defer streamRelease(stream);
    const ck = try kernelCompile(dev, .hsaco, "\x7fELF\x02\x01\x01\x40stream-b1c", "k_reent", .fast);
    defer kernelRelease(ck.raw);
    const v: u32 = 7;

    // 1. Submit an older async normal CB `c_old`.
    const c_old = try cmdBegin(stream, false);
    const e_old = try cmdBeginCompute(c_old);
    encSetKernel(e_old, ck.raw);
    encSetBytes(e_old, &v, @sizeOf(u32), 0);
    encLaunchBlocks(e_old, .{ 1, 1, 1 }, .{ 32, 1, 1 });
    encEnd(e_old);
    try cmdCommitAsync(c_old);

    // 2. Open a streaming CB `c_stream` on the same thread while `c_old` is still unreleased.
    const c_stream = try cmdBegin(stream, true);

    // 3. Waiting/releasing `c_old` while `c_stream` holds `submit_mu` must succeed (pool_mu is separate).
    _ = try cmdWait(c_old, 0);

    // 4. Opening a second streaming CB on the same thread must fail closed (no deadlock).
    try std.testing.expectError(Error.CommandBufferCommitFailed, cmdBegin(stream, true));

    // 5. Committing a normal CB on the same thread while `c_stream` is open must fail closed (no deadlock).
    const c_norm = try cmdBegin(stream, false);
    const e_norm = try cmdBeginCompute(c_norm);
    encSetKernel(e_norm, ck.raw);
    encSetBytes(e_norm, &v, @sizeOf(u32), 0);
    encLaunchBlocks(e_norm, .{ 1, 1, 1 }, .{ 32, 1, 1 });
    encEnd(e_norm);
    try std.testing.expectError(Error.CommandBufferCommitFailed, cmdCommitAsync(c_norm));
    cmdRelease(c_norm);

    // 6. Now encode & commit `c_stream` cleanly.
    const e_s = try cmdBeginCompute(c_stream);
    encSetKernel(e_s, ck.raw);
    encSetBytes(e_s, &v, @sizeOf(u32), 0);
    encLaunchBlocks(e_s, .{ 1, 1, 1 }, .{ 32, 1, 1 });
    encEnd(e_s);
    _ = try cmdCommitAndWait(c_stream, 0);
}

test "rdna4_hsa: streaming submit handles ring wrap and multi-slab growth cleanly" {
    var mock: MockHsaState = .{
        .kernarg_size = 64,
        .queue_size_override = 16,
        .auto_retire_on_doorbell = true,
    };
    mock.reset();

    {
        var info: hal.DeviceInfo = .{};
        const dev = try initWithRuntime(MockHsaState.runtime(), null, .{ .flags = hal.BACKEND_CONFIG_RDNA_TRANSPORT_AQL }, &info);
        defer deviceRelease(dev);
        const stream = try streamCreate(dev);
        defer streamRelease(stream);
        const ck = try kernelCompile(dev, .hsaco, "\x7fELF\x02\x01\x01\x40stream-wrap", "k_wrap", .fast);
        defer kernelRelease(ck.raw);

        const c = try cmdBegin(stream, true);
        const cmd_ptr = as(Command, c);
        const e = try cmdBeginCompute(c);
        // Position slab near its end so dispatch #2 triggers a slab roll into extra_slabs.
        cmd_ptr.stream_slab_off = cmd_ptr.kernarg_slab.?.cap - 64;

        // Launch 36 packets across a 16-slot AQL ring (forces 2+ ring wraps, both STREAM_KICK_FIRST=8 and
        // STREAM_KICK_MASK=31 periodic kicks, plus a slab roll into extra_slabs).
        for (0..36) |i| {
            const val: u32 = @intCast(i + 1);
            encSetKernel(e, ck.raw);
            encSetBytes(e, &val, @sizeOf(u32), 0);
            encLaunchBlocks(e, .{ @intCast(i + 1), 1, 1 }, .{ 32, 1, 1 });
        }
        encEnd(e);
        try std.testing.expectEqual(@as(usize, 1), cmd_ptr.extra_slabs.items.len);
        try std.testing.expectEqual(@as(u32, 2), mock.ka_allocs);
        try std.testing.expect(mock.doorbell_rings >= 2);

        _ = try cmdCommitAndWait(c, 0);
        // 36 dispatches + 1 trailing BarrierAndPacket = 37 total packets published across ring wrap.
        try std.testing.expectEqual(@as(u64, 37), mock.write_index);
        try std.testing.expectEqual(@as(u64, 37), mock.read_index);
        // Packet 0 used SYSTEM acquire + AGENT release; packet 1 used AGENT acquire + AGENT release.
        const exp_hdr0 = hsa.buildDispatchFullHeaderWithScope(1, true, hsa.FENCE_SCOPE_SYSTEM, hsa.FENCE_SCOPE_AGENT);
        const exp_hdr1 = hsa.buildDispatchFullHeaderWithScope(1, true, hsa.FENCE_SCOPE_AGENT, hsa.FENCE_SCOPE_AGENT);
        try std.testing.expectEqual(exp_hdr0, mock.retired_headers[0]);
        try std.testing.expectEqual(exp_hdr1, mock.retired_headers[1]);
    }

    try std.testing.expectEqual(@as(u32, 2), mock.ka_allocs);
    try std.testing.expectEqual(@as(u32, 2), mock.ka_frees);
    try std.testing.expectEqual(mock.sig_creates, mock.sig_destroys);
}

test "rdna4_hsa: BackendConfig transport & ordinal flags encode/decode and refuse legacy flags=0 or reserved bits" {
    const f_auto = try hal.encodeRdnaBackendConfigFlags(null, null);
    try std.testing.expectEqual(hal.BACKEND_CONFIG_RDNA_TRANSPORT_AUTO, f_auto);
    const d_auto = try decodeAndValidateRdnaConfig(.{ .flags = f_auto });
    try std.testing.expectEqual(hal.RdnaTransport.auto, d_auto.transport);
    try std.testing.expectEqual(hal.RdnaVisibleOrdinal.any, d_auto.visible);

    const f_auto2 = try hal.encodeRdnaBackendConfigFlags("", "");
    try std.testing.expectEqual(f_auto, f_auto2);
    const f_auto3 = try hal.encodeRdnaBackendConfigFlags("auto", "   ");
    try std.testing.expectEqual(f_auto, f_auto3);

    const f_pm4 = try hal.encodeRdnaBackendConfigFlags("pm4", "1");
    const d_pm4 = try decodeAndValidateRdnaConfig(.{ .flags = f_pm4 });
    try std.testing.expectEqual(hal.RdnaTransport.pm4, d_pm4.transport);
    try std.testing.expectEqual(hal.RdnaVisibleOrdinal{ .ordinal = 1 }, d_pm4.visible);

    const f_aql = try hal.encodeRdnaBackendConfigFlags("aql", "2,0");
    const d_aql = try decodeAndValidateRdnaConfig(.{ .flags = f_aql });
    try std.testing.expectEqual(hal.RdnaTransport.aql, d_aql.transport);
    try std.testing.expectEqual(hal.RdnaVisibleOrdinal{ .ordinal = 2 }, d_aql.visible);

    const f_nonnum = try hal.encodeRdnaBackendConfigFlags("auto", "GPU-deadbeef");
    const d_nonnum = try decodeAndValidateRdnaConfig(.{ .flags = f_nonnum });
    try std.testing.expectEqual(hal.RdnaTransport.auto, d_nonnum.transport);
    try std.testing.expectEqual(hal.RdnaVisibleOrdinal.non_numeric, d_nonnum.visible);

    const f_neg = try hal.encodeRdnaBackendConfigFlags("pm4", "-1");
    const d_neg = try decodeAndValidateRdnaConfig(.{ .flags = f_neg });
    try std.testing.expectEqual(hal.RdnaTransport.pm4, d_neg.transport);
    try std.testing.expectEqual(hal.RdnaVisibleOrdinal.non_numeric, d_neg.visible);

    try std.testing.expectError(Error.InvalidEnvValue, hal.encodeRdnaBackendConfigFlags("bogus", null));
    try std.testing.expectError(Error.InvalidEnvValue, hal.encodeRdnaBackendConfigFlags("PM4", null));

    // Legacy host (flags == 0) must be refused with an update-host message.
    try std.testing.expectError(Error.InvalidEnvValue, decodeAndValidateRdnaConfig(.{ .flags = 0 }));
    try std.testing.expect(std.mem.indexOf(u8, lastError(), "update host") != null);

    // Reserved bit and mutually exclusive/stray ordinal bits must be refused.
    try std.testing.expectError(Error.InvalidEnvValue, decodeAndValidateRdnaConfig(.{ .flags = hal.BACKEND_CONFIG_RDNA_TRANSPORT_AUTO | (1 << 5) }));
    try std.testing.expect(std.mem.indexOf(u8, lastError(), "reserved") != null);
    try std.testing.expectError(Error.InvalidEnvValue, decodeAndValidateRdnaConfig(.{
        .flags = hal.BACKEND_CONFIG_RDNA_TRANSPORT_AUTO | hal.BACKEND_CONFIG_FLAG_RDNA_ORDINAL_SET | hal.BACKEND_CONFIG_FLAG_RDNA_ORDINAL_NON_NUMERIC,
    }));
    try std.testing.expectError(Error.InvalidEnvValue, decodeAndValidateRdnaConfig(.{
        .flags = hal.BACKEND_CONFIG_RDNA_TRANSPORT_AUTO | (@as(u32, 3) << hal.BACKEND_CONFIG_RDNA_ORDINAL_SHIFT),
    }));

    // Mock AQL initWithRuntime accepts valid auto/aql + ordinal flags and refuses flags=0.
    var mock: MockHsaState = .{};
    mock.reset();
    var info: hal.DeviceInfo = .{};
    try std.testing.expectError(Error.InvalidEnvValue, initWithRuntime(MockHsaState.runtime(), null, .{ .flags = 0 }, &info));
    const dev = try initWithRuntime(MockHsaState.runtime(), null, .{ .flags = f_aql }, &info);
    deviceRelease(dev);
}

// ============================================================================
// PM4 Queue Locking & Wait Test Suite (T1-T20, work/rdna-pm4-locking/map-and-design.md)
// Runs through real Command/Stream/Device entry points with a host-memory fake Context
// and fake GPU packet-parser thread (zero /dev/kfd ioctls, zero production hooks).
// ============================================================================

const FakePm4Harness = struct {
    ring: []u32,
    wptr_mem: u64 = 0,
    rptr_mem: u64 = 0,
    db_mem: u64 = 0,
    sig_mem: u64 = 0,
    hdp_mem: u32 = 0,

    ctx: *kfd_pm4.Context,
    dev: H,
    kern: H,

    slabs_to_free: std.ArrayList([]align(4096) u8) = .empty,

    // Fake GPU controls & observations (atomic for thread safety).
    stop_gpu: std.atomic.Value(bool) = .init(false),
    paused: std.atomic.Value(bool) = .init(false),
    drop_doorbells: std.atomic.Value(u32) = .init(0),
    fences_executed: std.atomic.Value(u32) = .init(0),
    dispatches_executed: std.atomic.Value(u32) = .init(0),
    max_db_seen: std.atomic.Value(u64) = .init(0),
    db_violation: std.atomic.Value(bool) = .init(false),
    gpu_thread: ?std.c.pthread_t = null,

    const Opts = struct {
        ring_dwords: usize = 512,
        timeout_ns: u64 = 120 * std.time.ns_per_ms,
        is_gfx12: bool = false,
        paused: bool = false,
        drop_doorbells: u32 = 0,
    };

    fn init(opts: Opts) !*FakePm4Harness {
        const self = try alloc.create(FakePm4Harness);
        errdefer alloc.destroy(self);

        const ring = try alloc.alloc(u32, opts.ring_dwords);
        errdefer alloc.free(ring);
        @memset(ring, 0);

        const ctx = try alloc.create(kfd_pm4.Context);
        errdefer alloc.destroy(ctx);
        ctx.* = .{};

        const d = try alloc.create(Device);
        errdefer alloc.destroy(d);
        d.* = .{
            .kfd = ctx,
            .has_unified_memory = true,
            .dispatch_timeout_ns = opts.timeout_ns,
            .max_threads_per_block = 1024,
            .warp_size = 32,
        };

        const k = try makeKernelForDev(d);
        errdefer kernelRelease(k);

        self.* = .{
            .ring = ring,
            .ctx = ctx,
            .dev = d,
            .kern = k,
            .paused = .init(opts.paused),
            .drop_doorbells = .init(opts.drop_doorbells),
        };
        ctx.pm4 = .{
            .ring = @ptrCast(ring.ptr),
            .ring_dwords = ring.len,
            .ring_mask = ring.len - 1,
            .wptr_ptr = @ptrCast(&self.wptr_mem),
            .rptr_ptr = @ptrCast(&self.rptr_mem),
            .doorbell_ptr = @ptrCast(&self.db_mem),
            .sig_ptr = @ptrCast(&self.sig_mem),
            .sig_va = @intFromPtr(&self.sig_mem),
            .is_gfx12 = opts.is_gfx12,
            .hdp_ptr = if (opts.is_gfx12) @ptrCast(&self.hdp_mem) else null,
        };
        ctx.pm4.emitInitPackets();
        // Publish init packets cleanly so FakeGpuWorker starts from init end.
        ctx.pm4.kick();
        var tid: std.c.pthread_t = undefined;
        if (std.c.pthread_create(&tid, null, &gpuWorkerEntry, self) != .SUCCESS) {
            return error.OutOfMemory;
        }
        self.gpu_thread = tid;
        return self;
    }

    fn gpuWorkerEntry(raw: ?*anyopaque) callconv(.c) ?*anyopaque {
        const self: *FakePm4Harness = @ptrCast(@alignCast(raw.?));
        self.gpuWorkerMain();
        return null;
    }

    fn deinit(self: *FakePm4Harness, release_dev_and_kern: bool) void {
        self.stop_gpu.store(true, .release);
        if (self.gpu_thread) |th| {
            _ = std.c.pthread_join(th, null);
            self.gpu_thread = null;
        }
        if (release_dev_and_kern) {
            kernelRelease(self.kern);
            deviceRelease(self.dev);
        }
        for (self.slabs_to_free.items) |buf| {
            alloc.free(buf);
        }
        self.slabs_to_free.deinit(alloc);
        // Note: `self.ctx` is destroyed by `Device.destroy()` -> `kfd.deinit()` -> `destroyInternal()`.
        alloc.free(self.ring);
        alloc.destroy(self);
    }

    fn makeStream(self: *FakePm4Harness, n_slabs: usize) !H {
        const s = try streamCreate(self.dev);
        errdefer streamRelease(s);
        const s_ptr = as(Stream, s);
        for (0..n_slabs) |_| {
            const buf = try alloc.alignedAlloc(u8, comptime std.mem.Alignment.fromByteUnits(4096), 512 * 1024);
            try self.slabs_to_free.append(alloc, buf);
            try s_ptr.free_slabs.append(alloc, .{
                .ptr = @ptrCast(buf.ptr),
                .cap = buf.len,
                .kfd_alloc = .{ .va = @intFromPtr(buf.ptr), .size = buf.len, .handle = 0, .cpu_mapped = false },
            });
        }
        return s;
    }

    fn mockHsaShutDown() callconv(.c) hsa.Status {
        return .success;
    }

    fn makeExtraDevice(self: *FakePm4Harness, timeout_ns: u64) !H {
        const d = try alloc.create(Device);
        d.* = .{
            .kfd = self.ctx,
            .has_unified_memory = true,
            .dispatch_timeout_ns = timeout_ns,
            .max_threads_per_block = 1024,
            .warp_size = 32,
        };
        d.rt.hsa_shut_down = &mockHsaShutDown;
        return d;
    }

    fn makeKernelForDev(dev: H) !H {
        const d = as(Device, dev);
        const mod = try alloc.create(kfd_pm4.HsacoModule);
        errdefer alloc.destroy(mod);
        mod.* = .{
            .mem = .{ .va = 0, .size = 0, .handle = 0, .cpu_mapped = false },
            .parsed = .{
                .image_span = 0,
                .segments = .empty,
                .symbols = .empty,
                .strtab_copy = &.{},
            },
        };
        const arch = try alloc.create(LoadedArchive);
        errdefer alloc.destroy(arch);
        retain(d);
        arch.* = .{
            .d = d,
            .kfd_mod = mod,
            .owned_by_device = false,
        };
        const k = try alloc.create(Kernel);
        retain(d);
        k.* = .{
            .d = d,
            .archive = arch,
            .kernel_object = 0,
            .group_segment_size = 0,
            .private_segment_size = 0,
            .kernarg_segment_size = 64,
            .kernarg_segment_alignment = 8,
            .kfd_desc = .{
                .desc_va = 0x10_0400_1000,
                .entry_va_shr8 = 0x1000,
                .rsrc1 = 0xE00F_001D,
                .rsrc2_base = 0x84,
                .rsrc3 = 0x0000_0010,
                .static_lds = 0,
                .private_seg = 0,
                .kernarg_size = 64,
            },
        };
        return k;
    }

    fn gpuWorkerMain(self: *FakePm4Harness) void {
        var parsed_wptr: u64 = 0;
        var last_seen_db: u64 = 0;
        var dropped_target: u64 = 0;
        const mask = self.ring.len - 1;
        while (!self.stop_gpu.load(.acquire)) {
            if (self.paused.load(.acquire)) {
                var ts = std.c.timespec{ .sec = 0, .nsec = 200_000 };
                _ = std.c.nanosleep(&ts, null);
                continue;
            }
            const db_val = @atomicLoad(u64, &self.db_mem, .acquire);
            const hdp_val = @atomicLoad(u32, &self.hdp_mem, .acquire);

            // Detect dropped doorbell vs fresh/repeated ring:
            var wake_db: u64 = 0;
            if (db_val > last_seen_db) {
                if (db_val < self.max_db_seen.load(.acquire)) {
                    self.db_violation.store(true, .release);
                } else {
                    self.max_db_seen.store(db_val, .release);
                }
                const drops = self.drop_doorbells.load(.acquire);
                if (drops > 0 and parsed_wptr > 0) {
                    // Drop this non-init doorbell; clear hdp_mem so we can detect a real re-ring!
                    _ = self.drop_doorbells.fetchSub(1, .acq_rel);
                    dropped_target = db_val;
                    last_seen_db = db_val;
                    @atomicStore(u32, &self.hdp_mem, 0, .release);
                    continue;
                }
                last_seen_db = db_val;
                wake_db = db_val;
            } else if (dropped_target > parsed_wptr and db_val == dropped_target and hdp_val == 1) {
                // Re-ring arrived with gfx12 HDP flush (write 1)!
                dropped_target = 0;
                wake_db = db_val;
            }

            if (wake_db > parsed_wptr) {
                while (parsed_wptr < wake_db) {
                    const hdr = @atomicLoad(u32, &self.ring[@intCast(parsed_wptr & mask)], .acquire);
                    if (hdr == 0xFFFF_1000) { // PM4_NOP_1DW
                        parsed_wptr += 1;
                        continue;
                    }
                    const count: u64 = ((hdr >> 16) & 0x3FFF) + 2;
                    const op: u8 = @truncate((hdr >> 8) & 0xFF);
                    if (op == 0x15) { // DISPATCH_DIRECT
                        _ = self.dispatches_executed.fetchAdd(1, .acq_rel);
                    } else if (op == 0x49 and count == 8) { // RELEASE_MEM
                        const dlo = @atomicLoad(u32, &self.ring[@intCast((parsed_wptr + 5) & mask)], .acquire);
                        const dhi = @atomicLoad(u32, &self.ring[@intCast((parsed_wptr + 6) & mask)], .acquire);
                        const val: u64 = (@as(u64, dhi) << 32) | @as(u64, dlo);
                        @atomicStore(u64, &self.sig_mem, val, .release);
                        _ = self.fences_executed.fetchAdd(1, .acq_rel);
                    }
                    parsed_wptr += count;
                }
                @atomicStore(u64, &self.rptr_mem, parsed_wptr, .release);
            } else {
                var ts = std.c.timespec{ .sec = 0, .nsec = 100_000 };
                _ = std.c.nanosleep(&ts, null);
            }
        }
    }
};

fn pm4EncodeDispatch(cmd: H, kern: H, tag: u32) !void {
    const e = try cmdBeginCompute(cmd);
    encSetKernel(e, kern);
    encSetBytes(e, &tag, @sizeOf(u32), 0);
    encLaunchBlocks(e, .{ 1, 1, 1 }, .{ 32, 1, 1 });
    encEnd(e);
}

fn pm4SubmitNormal(stream: H, kern: H, tag: u32) !H {
    const c = try cmdBegin(stream, false);
    errdefer cmdRelease(c);
    try pm4EncodeDispatch(c, kern, tag);
    try cmdCommitAsync(c);
    return c;
}

/// Runs `func` on a worker thread with a hard wall-clock bound (`limit_ms`) so red deadlocks fail
/// immediately with `error.TestTimedOut` instead of hanging the test suite.
fn runBounded(comptime limit_ms: u64, comptime func: fn () anyerror!void) !void {
    const Box = struct {
        done: std.atomic.Value(bool) = .init(false),
        err_code: ?anyerror = null,

        fn entry(raw: ?*anyopaque) callconv(.c) ?*anyopaque {
            const b: *@This() = @ptrCast(@alignCast(raw.?));
            func() catch |e| {
                b.err_code = e;
            };
            b.done.store(true, .release);
            return null;
        }
    };
    const box = try alloc.create(Box);
    box.* = .{};
    var th: std.c.pthread_t = undefined;
    if (std.c.pthread_create(&th, null, &Box.entry, box) != .SUCCESS) {
        alloc.destroy(box);
        return error.OutOfMemory;
    }
    const deadline = monotonicNs() + limit_ms * std.time.ns_per_ms;
    while (!box.done.load(.acquire)) {
        if (monotonicNs() >= deadline) {
            _ = std.c.pthread_detach(th);
            return error.TestTimedOut;
        }
        var ts = std.c.timespec{ .sec = 0, .nsec = 2 * std.time.ns_per_ms };
        _ = std.c.nanosleep(&ts, null);
    }
    _ = std.c.pthread_join(th, null);
    const err_opt = box.err_code;
    alloc.destroy(box);
    if (err_opt) |e| return e;
}

test "rdna4_hsa pm4 locking T1: B1c commit A, open B, wait A, reentrant refusals, commit B" {
    try runBounded(1500, struct {
        fn body() !void {
            const h = try FakePm4Harness.init(.{});
            defer h.deinit(true);
            const s = try h.makeStream(4);
            defer streamRelease(s);

            const c_a = try pm4SubmitNormal(s, h.kern, 1);
            const c_b = try cmdBegin(s, true);

            // Wait A while streaming B is open on the same thread (O1).
            _ = try cmdWait(c_a, 0);

            // Second streaming begin on same thread & stream refused (O3).
            try std.testing.expectError(Error.CommandBufferCommitFailed, cmdBegin(s, true));

            // Normal commit on same thread & stream refused (O4).
            const c_n = try cmdBegin(s, false);
            try pm4EncodeDispatch(c_n, h.kern, 2);
            try std.testing.expectError(Error.CommandBufferCommitFailed, cmdCommitAsync(c_n));
            cmdRelease(c_n);

            // B still encodes, commits, and completes cleanly (O5).
            try pm4EncodeDispatch(c_b, h.kern, 3);
            _ = try cmdCommitAndWait(c_b, 0);
        }
    }.body);
}

test "rdna4_hsa pm4 locking T2: commit A, open B, release A" {
    try runBounded(1500, struct {
        fn body() !void {
            const h = try FakePm4Harness.init(.{});
            defer h.deinit(true);
            const s = try h.makeStream(4);
            defer streamRelease(s);

            const c_a = try pm4SubmitNormal(s, h.kern, 1);
            const c_b = try cmdBegin(s, true);
            cmdRelease(c_a);
            try pm4EncodeDispatch(c_b, h.kern, 2);
            _ = try cmdCommitAndWait(c_b, 0);
        }
    }.body);
}

test "rdna4_hsa pm4 locking T3: commit A paused, open B, wait A returns timeout in time" {
    try runBounded(1500, struct {
        fn body() !void {
            const h = try FakePm4Harness.init(.{ .timeout_ns = 80 * std.time.ns_per_ms, .paused = true });
            defer h.deinit(true);
            const s = try h.makeStream(4);
            defer streamRelease(s);

            const c_a = try pm4SubmitNormal(s, h.kern, 1);
            const c_b = try cmdBegin(s, true);
            try std.testing.expectError(Error.CommandBufferExecutionFailed, cmdWait(c_a, 0));
            // Unpause and release B cleanly.
            h.paused.store(false, .release);
            cmdRelease(c_b);
        }
    }.body);
}

test "rdna4_hsa pm4 locking T4: T1 holds streaming B open while T2 waits for finished A" {
    try runBounded(1500, struct {
        fn body() !void {
            const h = try FakePm4Harness.init(.{});
            defer h.deinit(true);
            const s = try h.makeStream(4);
            defer streamRelease(s);

            const c_a = try pm4SubmitNormal(s, h.kern, 1);
            const c_b = try cmdBegin(s, true);

            const Waiter = struct {
                cmd: H,
                ok: std.atomic.Value(bool) = .init(false),
                fn run(w: *@This()) void {
                    _ = cmdWait(w.cmd, 0) catch return;
                    w.ok.store(true, .release);
                }
            };
            var w: Waiter = .{ .cmd = c_a };
            const t2 = try std.Thread.spawn(.{}, Waiter.run, .{&w});
            t2.join();
            try std.testing.expect(w.ok.load(.acquire));

            try pm4EncodeDispatch(c_b, h.kern, 2);
            _ = try cmdCommitAndWait(c_b, 0);
        }
    }.body);
}

test "rdna4_hsa pm4 locking T5: streaming B open on stream 1, same thread submits normal and streaming on stream 2" {
    try runBounded(1500, struct {
        fn body() !void {
            const h = try FakePm4Harness.init(.{});
            defer h.deinit(true);
            const s1 = try h.makeStream(2);
            defer streamRelease(s1);
            const s2 = try h.makeStream(4);
            defer streamRelease(s2);

            const c1 = try cmdBegin(s1, true);
            try pm4EncodeDispatch(c1, h.kern, 1);

            const c2_norm = try pm4SubmitNormal(s2, h.kern, 2);
            _ = try cmdWait(c2_norm, 0);

            const c2_str = try cmdBegin(s2, true);
            try pm4EncodeDispatch(c2_str, h.kern, 3);
            _ = try cmdCommitAndWait(c2_str, 0);

            _ = try cmdCommitAndWait(c1, 0);
        }
    }.body);
}

test "rdna4_hsa pm4 locking T6: T1 holds streaming B open on stream 1 while T2 submits on stream 2" {
    try runBounded(1500, struct {
        fn body() !void {
            const h = try FakePm4Harness.init(.{});
            defer h.deinit(true);
            const s1 = try h.makeStream(2);
            defer streamRelease(s1);
            const s2 = try h.makeStream(4);
            defer streamRelease(s2);

            const c1 = try cmdBegin(s1, true);
            try pm4EncodeDispatch(c1, h.kern, 1);

            const Worker = struct {
                s: H,
                k: H,
                ok: std.atomic.Value(bool) = .init(false),
                fn run(w: *@This()) void {
                    const c = pm4SubmitNormal(w.s, w.k, 2) catch return;
                    _ = cmdWait(c, 0) catch return;
                    w.ok.store(true, .release);
                }
            };
            var w: Worker = .{ .s = s2, .k = h.kern };
            const t2 = try std.Thread.spawn(.{}, Worker.run, .{&w});
            t2.join();
            try std.testing.expect(w.ok.load(.acquire));

            _ = try cmdCommitAndWait(c1, 0);
        }
    }.body);
}

test "rdna4_hsa pm4 locking T7: alternating dispatches on two streams fence after all dispatches of each command" {
    try runBounded(1500, struct {
        fn body() !void {
            const h = try FakePm4Harness.init(.{});
            defer h.deinit(true);
            const s1 = try h.makeStream(2);
            defer streamRelease(s1);
            const s2 = try h.makeStream(2);
            defer streamRelease(s2);

            const c1 = try cmdBegin(s1, true);
            const c2 = try cmdBegin(s2, true);
            try pm4EncodeDispatch(c1, h.kern, 11);
            try pm4EncodeDispatch(c2, h.kern, 21);
            try pm4EncodeDispatch(c1, h.kern, 12);
            try pm4EncodeDispatch(c2, h.kern, 22);
            try cmdCommitAsync(c1);
            try cmdCommitAsync(c2);
            _ = try cmdWait(c1, 0);
            _ = try cmdWait(c2, 0);
            try std.testing.expectEqual(@as(u32, 4), h.dispatches_executed.load(.acquire));
        }
    }.body);
}

test "rdna4_hsa pm4 locking T8: fake GPU drops first doorbell, gfx1201 HDP + re-ring succeeds well before deadline" {
    try runBounded(1500, struct {
        fn body() !void {
            const h = try FakePm4Harness.init(.{
                .timeout_ns = 400 * std.time.ns_per_ms,
                .is_gfx12 = true,
                .drop_doorbells = 1,
            });
            defer h.deinit(true);
            const s = try h.makeStream(2);
            defer streamRelease(s);

            const t0 = monotonicNs();
            const c = try pm4SubmitNormal(s, h.kern, 8);
            _ = try cmdWait(c, 0);
            const dt_ms = @divTrunc(monotonicNs() - t0, std.time.ns_per_ms);
            try std.testing.expect(dt_ms < 250);
        }
    }.body);
}

test "rdna4_hsa pm4 locking T9: B times out then older finished A wait succeeds; queue stays stalled and rejects new commit" {
    try runBounded(1500, struct {
        fn body() !void {
            const h = try FakePm4Harness.init(.{ .timeout_ns = 80 * std.time.ns_per_ms });
            defer h.deinit(true);
            const s = try h.makeStream(4);
            defer streamRelease(s);

            const c_a = try pm4SubmitNormal(s, h.kern, 1);
            // Let A finish in the fake GPU, then pause before B.
            const wait_start = monotonicNs();
            while (h.fences_executed.load(.acquire) < 1 and monotonicNs() - wait_start < 500 * std.time.ns_per_ms) {
                var ts = std.c.timespec{ .sec = 0, .nsec = 1 * std.time.ns_per_ms };
                _ = std.c.nanosleep(&ts, null);
            }
            h.paused.store(true, .release);

            const c_b = try pm4SubmitNormal(s, h.kern, 2);
            try std.testing.expectError(Error.CommandBufferExecutionFailed, cmdWait(c_b, 0));

            // Older finished A still succeeds, and MUST NOT clear the stalled state for B!
            _ = try cmdWait(c_a, 0);

            // New commit while B is still stalled must be refused immediately.
            const c_c = try cmdBegin(s, false);
            try pm4EncodeDispatch(c_c, h.kern, 3);
            try std.testing.expectError(Error.CommandBufferExecutionFailed, cmdCommitAsync(c_c));
            cmdRelease(c_c);
        }
    }.body);
}

test "rdna4_hsa pm4 locking T10: after timeout signal arrives late, fresh context succeeds while old context stays lost" {
    try runBounded(1500, struct {
        fn body() !void {
            const h = try FakePm4Harness.init(.{ .timeout_ns = 80 * std.time.ns_per_ms, .paused = true });
            defer h.deinit(true);
            const s1 = try h.makeStream(3);
            defer streamRelease(s1);

            const c_b = try pm4SubmitNormal(s1, h.kern, 1);
            try std.testing.expectError(Error.CommandBufferExecutionFailed, cmdWait(c_b, 0));

            // Unpause GPU so the timed-out fence arrives late.
            h.paused.store(false, .release);
            const wait_start = monotonicNs();
            while (h.fences_executed.load(.acquire) < 1 and monotonicNs() - wait_start < 500 * std.time.ns_per_ms) {
                var ts = std.c.timespec{ .sec = 0, .nsec = 1 * std.time.ns_per_ms };
                _ = std.c.nanosleep(&ts, null);
            }
            try std.testing.expect(h.fences_executed.load(.acquire) >= 1);

            // A fresh device/context sharing the recovered PM4 queue succeeds immediately.
            const dev2 = try h.makeExtraDevice(120 * std.time.ns_per_ms);
            defer {
                as(Device, dev2).kfd = null;
                deviceRelease(dev2);
            }
            const k2 = try FakePm4Harness.makeKernelForDev(dev2);
            defer kernelRelease(k2);
            const s2 = try streamCreate(dev2);
            defer streamRelease(s2);
            const s2_ptr = as(Stream, s2);
            const buf = try alloc.alignedAlloc(u8, comptime std.mem.Alignment.fromByteUnits(4096), 512 * 1024);
            try h.slabs_to_free.append(alloc, buf);
            try s2_ptr.free_slabs.append(alloc, .{
                .ptr = @ptrCast(buf.ptr),
                .cap = buf.len,
                .kfd_alloc = .{ .va = @intFromPtr(buf.ptr), .size = buf.len, .handle = 0, .cpu_mapped = false },
            });
            const c2 = try pm4SubmitNormal(s2, k2, 2);
            _ = try cmdWait(c2, 0);
        }
    }.body);
}

test "rdna4_hsa pm4 locking T11: B open while another thread wait times out; B next launch and commit refused at once" {
    try runBounded(1500, struct {
        fn body() !void {
            const h = try FakePm4Harness.init(.{ .timeout_ns = 80 * std.time.ns_per_ms, .paused = true });
            defer h.deinit(true);
            const s1 = try h.makeStream(3);
            defer streamRelease(s1);
            const s2 = try h.makeStream(3);
            defer streamRelease(s2);

            const c_a = try pm4SubmitNormal(s1, h.kern, 1);
            const c_b = try cmdBegin(s2, true);

            const Waiter = struct {
                cmd: H,
                timed_out: std.atomic.Value(bool) = .init(false),
                fn run(w: *@This()) void {
                    _ = cmdWait(w.cmd, 0) catch {
                        w.timed_out.store(true, .release);
                    };
                }
            };
            var w: Waiter = .{ .cmd = c_a };
            const t2 = try std.Thread.spawn(.{}, Waiter.run, .{&w});
            t2.join();
            try std.testing.expect(w.timed_out.load(.acquire));

            try pm4EncodeDispatch(c_b, h.kern, 2);
            try std.testing.expectError(Error.CommandBufferExecutionFailed, cmdCommitAsync(c_b));
            cmdRelease(c_b);
        }
    }.body);
}

test "rdna4_hsa pm4 locking T12: ring full and submitter waits; another thread wait for finished command returns at once" {
    try runBounded(1500, struct {
        fn body() !void {
            const h = try FakePm4Harness.init(.{ .ring_dwords = 256, .timeout_ns = 250 * std.time.ns_per_ms });
            defer h.deinit(true);
            const s1 = try h.makeStream(3);
            defer streamRelease(s1);
            const s2 = try h.makeStream(3);
            defer streamRelease(s2);

            const c_a = try pm4SubmitNormal(s1, h.kern, 1);
            const wait_start = monotonicNs();
            while (h.fences_executed.load(.acquire) < 1 and monotonicNs() - wait_start < 500 * std.time.ns_per_ms) {
                var ts = std.c.timespec{ .sec = 0, .nsec = 1 * std.time.ns_per_ms };
                _ = std.c.nanosleep(&ts, null);
            }
            // Pause GPU and fill the tiny 256-DW ring on a submitter thread so it blocks waiting for space.
            h.paused.store(true, .release);

            const Submitter = struct {
                s: H,
                k: H,
                started: std.atomic.Value(bool) = .init(false),
                fn run(sub: *@This()) void {
                    const c = cmdBegin(sub.s, true) catch return;
                    sub.started.store(true, .release);
                    for (0..32) |i| {
                        pm4EncodeDispatch(c, sub.k, @intCast(i)) catch break;
                    }
                    cmdRelease(c);
                }
            };
            var sub: Submitter = .{ .s = s2, .k = h.kern };
            const t_sub = try std.Thread.spawn(.{}, Submitter.run, .{&sub});
            while (!sub.started.load(.acquire)) {
                var ts = std.c.timespec{ .sec = 0, .nsec = 1 * std.time.ns_per_ms };
                _ = std.c.nanosleep(&ts, null);
            }
            var ts20 = std.c.timespec{ .sec = 0, .nsec = 20 * std.time.ns_per_ms };
            _ = std.c.nanosleep(&ts20, null);

            // Waiting on finished c_a MUST return immediately (< 50 ms), NOT wait for submitter's 250 ms timeout!
            const t0 = monotonicNs();
            _ = try cmdWait(c_a, 0);
            const dt_ms = @divTrunc(monotonicNs() - t0, std.time.ns_per_ms);
            h.paused.store(false, .release);
            t_sub.join();
            try std.testing.expect(dt_ms < 80);
        }
    }.body);
}

test "rdna4_hsa pm4 locking T13: ring full, all fences done, nobody waited; next append reclaims without a new sync fence" {
    try runBounded(1500, struct {
        fn body() !void {
            const h = try FakePm4Harness.init(.{ .ring_dwords = 256 });
            defer h.deinit(true);
            const s = try h.makeStream(8);
            defer streamRelease(s);

            var cmds: [6]H = undefined;
            for (0..6) |i| {
                cmds[i] = try pm4SubmitNormal(s, h.kern, @intCast(i + 1));
                // Wait for fake GPU to execute the fence WITHOUT calling cmdWait!
                const target: u32 = @intCast(i + 1);
                const t0 = monotonicNs();
                while (h.fences_executed.load(.acquire) < target and monotonicNs() - t0 < 500 * std.time.ns_per_ms) {
                    var ts = std.c.timespec{ .sec = 0, .nsec = 500_000 };
                    _ = std.c.nanosleep(&ts, null);
                }
            }
            // Exactly 6 commit fences must have run (zero extra sync fences emitted during append!).
            try std.testing.expectEqual(@as(u32, 6), h.fences_executed.load(.acquire));
            for (cmds) |c| _ = try cmdWait(c, 0);
        }
    }.body);
}

test "rdna4_hsa pm4 locking T14: completion handler of empty streaming commit waits for older command" {
    try runBounded(1500, struct {
        fn body() !void {
            const h = try FakePm4Harness.init(.{});
            defer h.deinit(true);
            const s = try h.makeStream(4);
            defer streamRelease(s);

            const c_a = try pm4SubmitNormal(s, h.kern, 1);
            const c_b = try cmdBegin(s, true);

            const Cb = struct {
                older: H,
                ok: std.atomic.Value(bool) = .init(false),
                fn call(ctx_raw: ?*anyopaque, _: c_int) callconv(.c) void {
                    const self: *@This() = @ptrCast(@alignCast(ctx_raw.?));
                    _ = cmdWait(self.older, 0) catch return;
                    self.ok.store(true, .release);
                }
            };
            var cb: Cb = .{ .older = c_a };
            try cmdAddCompletedHandler(c_b, Cb.call, &cb);
            try cmdCommitAsync(c_b);
            _ = try cmdWait(c_b, 0);
            try std.testing.expect(cb.ok.load(.acquire));
        }
    }.body);
}

test "rdna4_hsa pm4 locking T15: one streaming buffer fills the ring more than twice" {
    try runBounded(1500, struct {
        fn body() !void {
            const h = try FakePm4Harness.init(.{ .ring_dwords = 256 });
            defer h.deinit(true);
            const s = try h.makeStream(4);
            defer streamRelease(s);

            const c = try cmdBegin(s, true);
            for (0..40) |i| {
                try pm4EncodeDispatch(c, h.kern, @intCast(i));
            }
            _ = try cmdCommitAndWait(c, 0);
            try std.testing.expectEqual(@as(u32, 40), h.dispatches_executed.load(.acquire));
        }
    }.body);
}

test "rdna4_hsa pm4 locking T16: mid-encoding failure drains then frees; drain timeout leaks slab" {
    try runBounded(1500, struct {
        fn body() !void {
            // Part A: normal mid-encoding abandon drains and returns slab to free_slabs.
            {
                const h = try FakePm4Harness.init(.{});
                defer h.deinit(true);
                const s = try h.makeStream(1);
                defer streamRelease(s);
                const s_ptr = as(Stream, s);

                const c = try cmdBegin(s, true);
                try pm4EncodeDispatch(c, h.kern, 1);
                cmdRelease(c);
                try std.testing.expectEqual(@as(usize, 1), s_ptr.free_slabs.items.len);
            }
            // Part B: paused GPU causes drain timeout -> slab MUST be leaked (not returned to free_slabs).
            {
                const h = try FakePm4Harness.init(.{ .timeout_ns = 60 * std.time.ns_per_ms, .paused = true });
                defer h.deinit(true);
                const s = try h.makeStream(1);
                defer streamRelease(s);
                const s_ptr = as(Stream, s);

                const c = try cmdBegin(s, true);
                try pm4EncodeDispatch(c, h.kern, 1);
                cmdRelease(c);
                try std.testing.expectEqual(@as(usize, 0), s_ptr.free_slabs.items.len);
            }
        }
    }.body);
}

test "rdna4_hsa pm4 locking T17: two threads submit and wait in a loop with monotonic doorbell" {
    try runBounded(3000, struct {
        fn body() !void {
            const h = try FakePm4Harness.init(.{ .ring_dwords = 512 });
            defer h.deinit(true);
            const s1 = try h.makeStream(4);
            defer streamRelease(s1);
            const s2 = try h.makeStream(4);
            defer streamRelease(s2);

            const Loop = struct {
                s: H,
                k: H,
                ok: std.atomic.Value(bool) = .init(false),
                fn run(l: *@This()) void {
                    for (0..25) |i| {
                        const c = pm4SubmitNormal(l.s, l.k, @intCast(i)) catch return;
                        _ = cmdWait(c, 0) catch return;
                    }
                    l.ok.store(true, .release);
                }
            };
            var l1: Loop = .{ .s = s1, .k = h.kern };
            var l2: Loop = .{ .s = s2, .k = h.kern };
            const t1 = try std.Thread.spawn(.{}, Loop.run, .{&l1});
            const t2 = try std.Thread.spawn(.{}, Loop.run, .{&l2});
            t1.join();
            t2.join();
            try std.testing.expect(l1.ok.load(.acquire));
            try std.testing.expect(l2.ok.load(.acquire));
            try std.testing.expect(!h.db_violation.load(.acquire));
        }
    }.body);
}

test "rdna4_hsa pm4 locking T18: release stream and device handles before cmdWait" {
    try runBounded(1500, struct {
        fn body() !void {
            const h = try FakePm4Harness.init(.{});
            defer h.deinit(false);
            const s = try h.makeStream(2);
            const c = try pm4SubmitNormal(s, h.kern, 1);
            kernelRelease(h.kern);
            streamRelease(s);
            deviceRelease(h.dev);
            _ = try cmdWait(c, 0);
        }
    }.body);
}

test "rdna4_hsa pm4 locking T19: eight streams with open buffers and nearly full ring commit back to back" {
    try runBounded(1500, struct {
        fn body() !void {
            const h = try FakePm4Harness.init(.{ .ring_dwords = 256 });
            defer h.deinit(true);
            var streams: [8]H = undefined;
            var cmds: [8]H = undefined;
            for (0..8) |i| {
                streams[i] = try h.makeStream(2);
            }
            defer for (streams) |s| streamRelease(s);

            for (0..8) |i| {
                cmds[i] = try cmdBegin(streams[i], true);
                try pm4EncodeDispatch(cmds[i], h.kern, @intCast(i + 1));
            }
            // Commit all 8 back-to-back without any intervening append or wait (A1).
            for (cmds) |c| {
                try cmdCommitAsync(c);
            }
            for (cmds) |c| {
                _ = try cmdWait(c, 0);
            }
            try std.testing.expectEqual(@as(u32, 8), h.dispatches_executed.load(.acquire));
        }
    }.body);
}

test "rdna4_hsa pm4 locking T20: timeout reports completion status -2 and retains held slab on both PM4 and AQL" {
    const StatusRec = struct {
        called: bool = false,
        status: c_int = 99,
        fn cb(raw: ?*anyopaque, st: c_int) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(raw.?));
            self.called = true;
            self.status = st;
        }
    };

    // 1. PM4 timeout -> status must be -2 (not proven GPU stopped) and slab must not return to free_slabs.
    {
        const h = try FakePm4Harness.init(.{ .timeout_ns = 60 * std.time.ns_per_ms, .paused = true });
        defer h.deinit(true);
        const s = try h.makeStream(1);
        defer streamRelease(s);
        const s_ptr = as(Stream, s);

        const c = try cmdBegin(s, false);
        var rec: StatusRec = .{};
        try cmdAddCompletedHandler(c, StatusRec.cb, &rec);
        try pm4EncodeDispatch(c, h.kern, 1);
        try cmdCommitAsync(c);
        try std.testing.expectError(Error.CommandBufferExecutionFailed, cmdWait(c, 0));
        try std.testing.expect(rec.called);
        try std.testing.expectEqual(@as(c_int, -2), rec.status);
        try std.testing.expectEqual(@as(usize, 0), s_ptr.free_slabs.items.len);
    }

    // 2. AQL timeout -> status must ALSO be -2 and slab must not return to free_slabs.
    {
        var mock: MockHsaState = .{ .kernarg_size = 16, .wait_return_val = .init(1) };
        mock.reset();
        var info: hal.DeviceInfo = .{};
        const dev = try initWithRuntime(MockHsaState.runtime(), null, .{ .flags = hal.BACKEND_CONFIG_RDNA_TRANSPORT_AQL }, &info);
        defer deviceRelease(dev);
        as(Device, dev).dispatch_timeout_ns = 30 * std.time.ns_per_ms;
        const s = try streamCreate(dev);
        defer streamRelease(s);
        const s_ptr = as(Stream, s);
        const ck = try kernelCompile(dev, .hsaco, "\x7fELF\x02\x01\x01\x40t20-aql", "k_t20", .fast);
        defer kernelRelease(ck.raw);

        const c = try cmdBegin(s, false);
        var rec: StatusRec = .{};
        try cmdAddCompletedHandler(c, StatusRec.cb, &rec);
        try pm4EncodeDispatch(c, ck.raw, 1);
        try cmdCommitAsync(c);
        try std.testing.expectError(Error.CommandBufferExecutionFailed, cmdWait(c, 0));
        try std.testing.expect(rec.called);
        try std.testing.expectEqual(@as(c_int, -2), rec.status);
        try std.testing.expectEqual(@as(usize, 0), s_ptr.free_slabs.items.len);
    }
}

test "rdna4_hsa pm4 locking T21: B1 two contexts; unfenced streaming launch abandoned on timeout keeps queue permanently dead after GPU catches up" {
    try runBounded(2000, struct {
        fn body() !void {
            const h = try FakePm4Harness.init(.{ .timeout_ns = 70 * std.time.ns_per_ms, .paused = true });
            defer h.deinit(true);
            const s1 = try h.makeStream(2);
            defer streamRelease(s1);

            // Context 1 submits A while GPU is paused.
            const c1 = try pm4SubmitNormal(s1, h.kern, 1);

            // Context 2 opens streaming B and puts 1 launch into the PM4 ring.
            const dev2 = try h.makeExtraDevice(70 * std.time.ns_per_ms);
            defer {
                as(Device, dev2).kfd = null;
                deviceRelease(dev2);
            }
            const k2 = try FakePm4Harness.makeKernelForDev(dev2);
            defer kernelRelease(k2);
            const s2 = try streamCreate(dev2);
            defer streamRelease(s2);
            {
                const buf = try alloc.alignedAlloc(u8, comptime std.mem.Alignment.fromByteUnits(4096), 512 * 1024);
                try h.slabs_to_free.append(alloc, buf);
                try as(Stream, s2).free_slabs.append(alloc, .{
                    .ptr = @ptrCast(buf.ptr),
                    .cap = buf.len,
                    .kfd_alloc = .{ .va = @intFromPtr(buf.ptr), .size = buf.len, .handle = 0, .cpu_mapped = false },
                });
            }
            const c2 = try cmdBegin(s2, true);
            try pm4EncodeDispatch(c2, k2, 2);

            // Context 1 times out waiting for A.
            try std.testing.expectError(Error.CommandBufferExecutionFailed, cmdWait(c1, 0));

            // Context 2's next launch sees stalled queue and fails. Its first launch may still run, so the
            // commit is accepted and the wait returns the error.
            try pm4EncodeDispatch(c2, k2, 3);
            try cmdCommitAsync(c2);
            try std.testing.expectError(Error.CommandBufferExecutionFailed, cmdWait(c2, 0));

            // GPU now catches up and completes c1's late fence (sig >= failed_at).
            h.paused.store(false, .release);
            const wait_start = monotonicNs();
            while (h.fences_executed.load(.acquire) < 1 and monotonicNs() - wait_start < 500 * std.time.ns_per_ms) {
                var ts = std.c.timespec{ .sec = 0, .nsec = 1 * std.time.ns_per_ms };
                _ = std.c.nanosleep(&ts, null);
            }
            try std.testing.expect(h.fences_executed.load(.acquire) >= 1);

            // Fresh Context 3 MUST STILL BE REFUSED because Context 2 left unfenced launches in the ring!
            const dev3 = try h.makeExtraDevice(100 * std.time.ns_per_ms);
            defer {
                as(Device, dev3).kfd = null;
                deviceRelease(dev3);
            }
            const k3 = try FakePm4Harness.makeKernelForDev(dev3);
            defer kernelRelease(k3);
            const s3 = try streamCreate(dev3);
            defer streamRelease(s3);
            {
                const buf = try alloc.alignedAlloc(u8, comptime std.mem.Alignment.fromByteUnits(4096), 512 * 1024);
                try h.slabs_to_free.append(alloc, buf);
                try as(Stream, s3).free_slabs.append(alloc, .{
                    .ptr = @ptrCast(buf.ptr),
                    .cap = buf.len,
                    .kfd_alloc = .{ .va = @intFromPtr(buf.ptr), .size = buf.len, .handle = 0, .cpu_mapped = false },
                });
            }
            const c3 = try cmdBegin(s3, false);
            defer cmdRelease(c3);
            try pm4EncodeDispatch(c3, k3, 4);
            try std.testing.expectError(Error.CommandBufferExecutionFailed, cmdCommitAsync(c3));
        }
    }.body);
}

test "rdna4_hsa pm4 locking T22: B1 ring-full timeout mid normal commit keeps queue permanently dead after GPU catches up" {
    try runBounded(2000, struct {
        fn body() !void {
            const h = try FakePm4Harness.init(.{ .ring_dwords = 256, .timeout_ns = 70 * std.time.ns_per_ms, .paused = true });
            defer h.deinit(true);
            const s1 = try h.makeStream(2);
            defer streamRelease(s1);

            // Normal CB with enough dispatches to put li>0 into the 256-DW ring then hit ring-full timeout.
            const c1 = try cmdBegin(s1, false);
            for (0..12) |i| {
                try pm4EncodeDispatch(c1, h.kern, @intCast(i + 1));
            }
            try cmdCommitAsync(c1);
            try std.testing.expectError(Error.CommandBufferExecutionFailed, cmdWait(c1, 0));

            // Unpause GPU so the internal mid-ring fence arrives and drains the ring (sig >= failed_at).
            h.paused.store(false, .release);
            const wait_start = monotonicNs();
            while (h.fences_executed.load(.acquire) < 1 and monotonicNs() - wait_start < 500 * std.time.ns_per_ms) {
                var ts = std.c.timespec{ .sec = 0, .nsec = 1 * std.time.ns_per_ms };
                _ = std.c.nanosleep(&ts, null);
            }
            try std.testing.expect(h.fences_executed.load(.acquire) >= 1);

            // Fresh context MUST STILL BE REFUSED because c1 abandoned unfenced launches in the ring!
            const dev2 = try h.makeExtraDevice(100 * std.time.ns_per_ms);
            defer {
                as(Device, dev2).kfd = null;
                deviceRelease(dev2);
            }
            const k2 = try FakePm4Harness.makeKernelForDev(dev2);
            defer kernelRelease(k2);
            const s2 = try streamCreate(dev2);
            defer streamRelease(s2);
            {
                const buf = try alloc.alignedAlloc(u8, comptime std.mem.Alignment.fromByteUnits(4096), 512 * 1024);
                try h.slabs_to_free.append(alloc, buf);
                try as(Stream, s2).free_slabs.append(alloc, .{
                    .ptr = @ptrCast(buf.ptr),
                    .cap = buf.len,
                    .kfd_alloc = .{ .va = @intFromPtr(buf.ptr), .size = buf.len, .handle = 0, .cpu_mapped = false },
                });
            }
            const c2 = try cmdBegin(s2, false);
            defer cmdRelease(c2);
            try pm4EncodeDispatch(c2, k2, 99);
            try std.testing.expectError(Error.CommandBufferExecutionFailed, cmdCommitAsync(c2));
        }
    }.body);
}

test "rdna4_hsa pm4 locking T23: B1 drain timeout on uncommitted streaming release keeps queue permanently dead after GPU catches up" {
    try runBounded(2000, struct {
        fn body() !void {
            const h = try FakePm4Harness.init(.{ .timeout_ns = 70 * std.time.ns_per_ms, .paused = true });
            defer h.deinit(true);
            const s1 = try h.makeStream(1);
            defer streamRelease(s1);

            // Streaming CB puts 1 launch in ring, then is released uncommitted while GPU is paused.
            const c1 = try cmdBegin(s1, true);
            try pm4EncodeDispatch(c1, h.kern, 1);
            cmdRelease(c1);

            // Unpause GPU so drain's fence completes late (sig >= failed_at).
            h.paused.store(false, .release);
            const wait_start = monotonicNs();
            while (h.fences_executed.load(.acquire) < 1 and monotonicNs() - wait_start < 500 * std.time.ns_per_ms) {
                var ts = std.c.timespec{ .sec = 0, .nsec = 1 * std.time.ns_per_ms };
                _ = std.c.nanosleep(&ts, null);
            }
            try std.testing.expect(h.fences_executed.load(.acquire) >= 1);

            // Fresh context MUST STILL BE REFUSED because uncommitted streaming drain timed out!
            const dev2 = try h.makeExtraDevice(100 * std.time.ns_per_ms);
            defer {
                as(Device, dev2).kfd = null;
                deviceRelease(dev2);
            }
            const k2 = try FakePm4Harness.makeKernelForDev(dev2);
            defer kernelRelease(k2);
            const s2 = try streamCreate(dev2);
            defer streamRelease(s2);
            {
                const buf = try alloc.alignedAlloc(u8, comptime std.mem.Alignment.fromByteUnits(4096), 512 * 1024);
                try h.slabs_to_free.append(alloc, buf);
                try as(Stream, s2).free_slabs.append(alloc, .{
                    .ptr = @ptrCast(buf.ptr),
                    .cap = buf.len,
                    .kfd_alloc = .{ .va = @intFromPtr(buf.ptr), .size = buf.len, .handle = 0, .cpu_mapped = false },
                });
            }
            const c2 = try cmdBegin(s2, false);
            defer cmdRelease(c2);
            try pm4EncodeDispatch(c2, k2, 2);
            try std.testing.expectError(Error.CommandBufferExecutionFailed, cmdCommitAsync(c2));
        }
    }.body);
}

// ============================================================================
// AQL Mock Locking Parity Tests (T1-T6, work/rdna-pm4-locking/map-and-design.md)
// ============================================================================

test "rdna4_hsa aql locking T1: commit A, open B, wait A, reentrant refusals, commit B" {
    var mock: MockHsaState = .{ .kernarg_size = 64 };
    mock.reset();
    var info: hal.DeviceInfo = .{};
    const dev = try initWithRuntime(MockHsaState.runtime(), null, .{ .flags = hal.BACKEND_CONFIG_RDNA_TRANSPORT_AQL }, &info);
    defer deviceRelease(dev);
    const s = try streamCreate(dev);
    defer streamRelease(s);
    const ck = try kernelCompile(dev, .hsaco, "\x7fELF\x02\x01\x01\x40aql-t1", "k_t1", .fast);
    defer kernelRelease(ck.raw);

    const c_a = try pm4SubmitNormal(s, ck.raw, 1);
    const c_b = try cmdBegin(s, true);
    _ = try cmdWait(c_a, 0);
    try std.testing.expectError(Error.CommandBufferCommitFailed, cmdBegin(s, true));
    const c_n = try cmdBegin(s, false);
    try pm4EncodeDispatch(c_n, ck.raw, 2);
    try std.testing.expectError(Error.CommandBufferCommitFailed, cmdCommitAsync(c_n));
    cmdRelease(c_n);
    try pm4EncodeDispatch(c_b, ck.raw, 3);
    _ = try cmdCommitAndWait(c_b, 0);
}

test "rdna4_hsa aql locking T2: commit A, open B, release A, commit B" {
    var mock: MockHsaState = .{ .kernarg_size = 64 };
    mock.reset();
    var info: hal.DeviceInfo = .{};
    const dev = try initWithRuntime(MockHsaState.runtime(), null, .{ .flags = hal.BACKEND_CONFIG_RDNA_TRANSPORT_AQL }, &info);
    defer deviceRelease(dev);
    const s = try streamCreate(dev);
    defer streamRelease(s);
    const ck = try kernelCompile(dev, .hsaco, "\x7fELF\x02\x01\x01\x40aql-t2", "k_t2", .fast);
    defer kernelRelease(ck.raw);

    const c_a = try pm4SubmitNormal(s, ck.raw, 1);
    const c_b = try cmdBegin(s, true);
    cmdRelease(c_a);
    try pm4EncodeDispatch(c_b, ck.raw, 2);
    _ = try cmdCommitAndWait(c_b, 0);
}

test "rdna4_hsa aql locking T3: commit A times out while B open; wait A returns timeout in time" {
    var mock: MockHsaState = .{ .kernarg_size = 64, .wait_return_val = .init(1) };
    mock.reset();
    var info: hal.DeviceInfo = .{};
    const dev = try initWithRuntime(MockHsaState.runtime(), null, .{ .flags = hal.BACKEND_CONFIG_RDNA_TRANSPORT_AQL }, &info);
    defer deviceRelease(dev);
    as(Device, dev).dispatch_timeout_ns = 40 * std.time.ns_per_ms;
    const s = try streamCreate(dev);
    defer streamRelease(s);
    const ck = try kernelCompile(dev, .hsaco, "\x7fELF\x02\x01\x01\x40aql-t3", "k_t3", .fast);
    defer kernelRelease(ck.raw);

    const c_a = try pm4SubmitNormal(s, ck.raw, 1);
    const c_b = try cmdBegin(s, true);
    try std.testing.expectError(Error.CommandBufferExecutionFailed, cmdWait(c_a, 0));
    cmdRelease(c_b);
}

test "rdna4_hsa aql locking T4: T1 holds streaming B open while T2 waits for finished A" {
    var mock: MockHsaState = .{ .kernarg_size = 64 };
    mock.reset();
    var info: hal.DeviceInfo = .{};
    const dev = try initWithRuntime(MockHsaState.runtime(), null, .{ .flags = hal.BACKEND_CONFIG_RDNA_TRANSPORT_AQL }, &info);
    defer deviceRelease(dev);
    const s = try streamCreate(dev);
    defer streamRelease(s);
    const ck = try kernelCompile(dev, .hsaco, "\x7fELF\x02\x01\x01\x40aql-t4", "k_t4", .fast);
    defer kernelRelease(ck.raw);

    const c_a = try pm4SubmitNormal(s, ck.raw, 1);
    const c_b = try cmdBegin(s, true);

    const Waiter = struct {
        cmd: H,
        ok: std.atomic.Value(bool) = .init(false),
        fn run(w: *@This()) void {
            _ = cmdWait(w.cmd, 0) catch return;
            w.ok.store(true, .release);
        }
    };
    var w: Waiter = .{ .cmd = c_a };
    const t2 = try std.Thread.spawn(.{}, Waiter.run, .{&w});
    t2.join();
    try std.testing.expect(w.ok.load(.acquire));

    try pm4EncodeDispatch(c_b, ck.raw, 2);
    _ = try cmdCommitAndWait(c_b, 0);
}

test "rdna4_hsa aql locking T5: streaming B open on stream 1, same thread submits normal and streaming on stream 2" {
    var mock: MockHsaState = .{ .kernarg_size = 64 };
    mock.reset();
    var info: hal.DeviceInfo = .{};
    const dev = try initWithRuntime(MockHsaState.runtime(), null, .{ .flags = hal.BACKEND_CONFIG_RDNA_TRANSPORT_AQL }, &info);
    defer deviceRelease(dev);
    const s1 = try streamCreate(dev);
    defer streamRelease(s1);
    const s2 = try streamCreate(dev);
    defer streamRelease(s2);
    const ck = try kernelCompile(dev, .hsaco, "\x7fELF\x02\x01\x01\x40aql-t5", "k_t5", .fast);
    defer kernelRelease(ck.raw);

    const c1 = try cmdBegin(s1, true);
    try pm4EncodeDispatch(c1, ck.raw, 1);

    const c2_norm = try pm4SubmitNormal(s2, ck.raw, 2);
    _ = try cmdWait(c2_norm, 0);

    const c2_str = try cmdBegin(s2, true);
    try pm4EncodeDispatch(c2_str, ck.raw, 3);
    _ = try cmdCommitAndWait(c2_str, 0);

    _ = try cmdCommitAndWait(c1, 0);
}

test "rdna4_hsa aql locking T6: T1 holds streaming B open on stream 1 while T2 submits on stream 2" {
    var mock: MockHsaState = .{ .kernarg_size = 64 };
    mock.reset();
    var info: hal.DeviceInfo = .{};
    const dev = try initWithRuntime(MockHsaState.runtime(), null, .{ .flags = hal.BACKEND_CONFIG_RDNA_TRANSPORT_AQL }, &info);
    defer deviceRelease(dev);
    const s1 = try streamCreate(dev);
    defer streamRelease(s1);
    const s2 = try streamCreate(dev);
    defer streamRelease(s2);
    const ck = try kernelCompile(dev, .hsaco, "\x7fELF\x02\x01\x01\x40aql-t6", "k_t6", .fast);
    defer kernelRelease(ck.raw);

    const c1 = try cmdBegin(s1, true);
    try pm4EncodeDispatch(c1, ck.raw, 1);

    const Worker = struct {
        s: H,
        k: H,
        ok: std.atomic.Value(bool) = .init(false),
        fn run(w: *@This()) void {
            const c = pm4SubmitNormal(w.s, w.k, 2) catch return;
            _ = cmdWait(c, 0) catch return;
            w.ok.store(true, .release);
        }
    };
    var w: Worker = .{ .s = s2, .k = ck.raw };
    const t2 = try std.Thread.spawn(.{}, Worker.run, .{&w});
    t2.join();
    try std.testing.expect(w.ok.load(.acquire));

    _ = try cmdCommitAndWait(c1, 0);
}

// ============================================================================
// Command life (#2116, #2100, #2099): a command whose packets reached the queue ends only after the
// GPU is proven done with it, or as `-2` with its buffers still reserved.
// ============================================================================

const life = struct {
    const encoder = @import("../encoder.zig");
    const lifecycle = @import("../lifecycle/hold.zig");
    const Ledger = @import("../device_facts.zig").MemoryLedger;

    fn onDrop(_: *lifecycle.Hold) void {}

    /// One bound resource on the queue of `stream`, as the core keeps it.
    const Core = struct {
        ledger: Ledger = undefined,
        hc: *lifecycle.HoldContext = undefined,
        hold: lifecycle.Hold = undefined,
        stream: H = undefined,

        fn init(self: *Core, stream: H) !void {
            self.ledger = Ledger.init(std.math.maxInt(u64));
            self.hc = try lifecycle.HoldContext.createForQueue(stream, null, null, null, &self.ledger);
            self.hold = lifecycle.Hold.init(onDrop, self.hc);
            self.stream = stream;
        }

        fn begin(self: *Core, streaming: bool) !encoder.CommandBuffer {
            var cb = try encoder.CommandBuffer.beginWithHoldContext(.{ .vt = &vtable, .raw = self.stream }, streaming, self.hc);
            errdefer cb.release();
            try cb.addHold(&self.hold);
            return cb;
        }

        fn expectReserved(self: *Core) !void {
            try std.testing.expect(!self.hold.isIdle());
            try std.testing.expect(self.hc.isFaulted());
        }
    };

    const Aql = struct {
        mock: MockHsaState,
        dev: H = undefined,
        stream: H = undefined,
        kern: H = undefined,
        core: Core = .{},

        fn init(self: *Aql) !void {
            self.mock.reset();
            var info: hal.DeviceInfo = .{};
            self.dev = try initWithRuntime(MockHsaState.runtime(), null, .{ .flags = hal.BACKEND_CONFIG_RDNA_TRANSPORT_AQL }, &info);
            as(Device, self.dev).dispatch_timeout_ns = 2 * std.time.ns_per_ms;
            self.stream = try streamCreate(self.dev);
            self.kern = (try kernelCompile(self.dev, .hsaco, "\x7fELF\x02\x01\x01\x40life", "k_life", .fast)).raw;
            try self.core.init(self.stream);
        }

        fn deinit(self: *Aql) void {
            kernelRelease(self.kern);
            streamRelease(self.stream);
            deviceRelease(self.dev);
        }
    };

    /// A queue of four packets on a GPU that never runs one.
    const stuck_ring: MockHsaState = .{ .kernarg_size = 16, .queue_size_override = 4, .auto_retire_on_doorbell = false, .wait_return_val = .init(1) };
    /// The GPU never signals completion.
    const stuck_signal: MockHsaState = .{ .kernarg_size = 16, .wait_return_val = .init(1) };

    const Fired = struct {
        count: std.atomic.Value(u32) = .init(0),
        status: std.atomic.Value(c_int) = .init(99),
        fn cb(raw: ?*anyopaque, status: c_int) callconv(.c) void {
            const self: *Fired = @ptrCast(@alignCast(raw.?));
            self.status.store(status, .release);
            _ = self.count.fetchAdd(1, .acq_rel);
        }
    };

    /// Handler of a command that must end without proof on the thread that gave it up.
    const EndedHere = struct {
        calls: std.atomic.Value(u32) = .init(0),
        thread: std.atomic.Value(std.Thread.Id) = .init(0),
        status: c_int = 0,
        has_text: bool = false,
        fn cb(raw: ?*anyopaque, status: c_int) callconv(.c) void {
            const self: *EndedHere = @ptrCast(@alignCast(raw.?));
            self.status = status;
            self.has_text = std.mem.indexOf(u8, lastError(), "not proven done") != null;
            self.thread.store(std.Thread.getCurrentId(), .release);
            _ = self.calls.fetchAdd(1, .acq_rel);
        }
        fn expectOnce(self: *const EndedHere) !void {
            try std.testing.expectEqual(@as(u32, 1), self.calls.load(.acquire));
            try std.testing.expectEqual(std.Thread.getCurrentId(), self.thread.load(.acquire));
            try std.testing.expectEqual(hal.CMD_STATUS_NOT_TERMINAL, self.status);
        }
    };

    fn commitWithHandler(stream: H, kern: H, fn_ptr: hal.CmdCompletedFn, ctx: *anyopaque) !H {
        const c = try cmdBegin(stream, false);
        errdefer cmdRelease(c);
        try cmdAddCompletedHandler(c, fn_ptr, ctx);
        try pm4EncodeDispatch(c, kern, 1);
        try cmdCommitAsync(c);
        return c;
    }

    fn sleepMs(ms: isize) void {
        var ts = std.c.timespec{ .sec = 0, .nsec = ms * std.time.ns_per_ms };
        _ = std.c.nanosleep(&ts, null);
    }

    /// Commits `cb` and waits for it. Either call may report the failure.
    fn commitFails(cb: *encoder.CommandBuffer) !void {
        cb.commitAsync() catch return;
        _ = cb.wait() catch return;
        return error.TestUnexpectedResult;
    }

    fn emptyWaitsForOlder(streaming: bool) !void {
        const h = try FakePm4Harness.init(.{ .timeout_ns = 5 * std.time.ns_per_s, .paused = true });
        defer h.deinit(true);
        const s = try h.makeStream(3);
        defer streamRelease(s);
        const a = try pm4SubmitNormal(s, h.kern, 1);
        var fired: Fired = .{};
        const b = try cmdBegin(s, streaming);
        try cmdAddCompletedHandler(b, Fired.cb, &fired);
        try cmdCommitAsync(b);
        sleepMs(20);
        const early = fired.count.load(.acquire);
        h.paused.store(false, .release);
        _ = try cmdWait(b, 0);
        _ = try cmdWait(a, 0);
        try std.testing.expectEqual(@as(u32, 0), early);
        try std.testing.expectEqual(@as(u32, 1), fired.count.load(.acquire));
    }
};

test "rdna4_hsa command life L1: aql normal commit that fails after its first packets keeps its buffers reserved" {
    var t: life.Aql = .{ .mock = life.stuck_ring };
    try t.init();
    defer t.deinit();
    var cb = try t.core.begin(false);
    defer cb.release();
    for (0..6) |i| try pm4EncodeDispatch(cb.raw.?, t.kern, @intCast(i));
    try life.commitFails(&cb);
    try std.testing.expectEqual(@as(u64, 4), t.mock.write_index);
    try t.core.expectReserved();
}

test "rdna4_hsa command life L2: aql streaming commit without room for its end packet keeps its buffers reserved" {
    var t: life.Aql = .{ .mock = life.stuck_ring };
    try t.init();
    defer t.deinit();
    var cb = try t.core.begin(true);
    defer cb.release();
    for (0..4) |i| try pm4EncodeDispatch(cb.raw.?, t.kern, @intCast(i));
    try life.commitFails(&cb);
    try std.testing.expectEqual(@as(u64, 4), t.mock.write_index);
    try t.core.expectReserved();
}

test "rdna4_hsa command life L3: aql release of an open streaming buffer keeps its buffers reserved when the drain times out" {
    var t: life.Aql = .{ .mock = life.stuck_signal };
    try t.init();
    defer t.deinit();
    var cb = try t.core.begin(true);
    try pm4EncodeDispatch(cb.raw.?, t.kern, 1);
    cb.release();
    try t.core.expectReserved();
}

test "rdna4_hsa command life L4: release of an open streaming buffer drops the holds only after the drain" {
    const S = struct {
        var hold: *life.lifecycle.Hold = undefined;
        /// What the first wait saw. The completion thread may still wait after the drain is over.
        var held_in_drain: std.atomic.Value(u32) = .init(std.math.maxInt(u32));
        fn onWait() void {
            _ = held_in_drain.cmpxchgStrong(std.math.maxInt(u32), hold.openCount() + hold.gpuCount(), .acq_rel, .acquire);
        }
    };
    var t: life.Aql = .{ .mock = .{ .kernarg_size = 16, .on_wait = S.onWait } };
    try t.init();
    defer t.deinit();
    S.hold = &t.core.hold;
    var cb = try t.core.begin(true);
    try pm4EncodeDispatch(cb.raw.?, t.kern, 1);
    cb.release();
    try std.testing.expectEqual(@as(u32, 1), S.held_in_drain.load(.acquire));
    try std.testing.expect(t.core.hold.isIdle());
    try std.testing.expect(!t.core.hc.isFaulted());
}

test "rdna4_hsa command life L5: a commit the core refuses keeps the streamed buffers reserved when the drain times out" {
    var t: life.Aql = .{ .mock = life.stuck_signal };
    try t.init();
    defer t.deinit();
    var cb = try t.core.begin(true);
    defer cb.release();
    try pm4EncodeDispatch(cb.raw.?, t.kern, 1);
    life.encoder.setTestFailRegisterIdForTest(true);
    defer life.encoder.setTestFailRegisterIdForTest(false);
    try std.testing.expectError(Error.OutOfMemory, cb.commitAsync());
    try t.core.expectReserved();
}

test "rdna4_hsa command life L6: an encode error after streamed launches keeps the buffers reserved when the drain times out" {
    var t: life.Aql = .{ .mock = life.stuck_signal };
    try t.init();
    defer t.deinit();
    var cb = try t.core.begin(true);
    defer cb.release();
    try pm4EncodeDispatch(cb.raw.?, t.kern, 1);
    encLaunchBlocks(cb.raw.?, .{ 0, 1, 1 }, .{ 32, 1, 1 });
    try life.commitFails(&cb);
    try t.core.expectReserved();
}

test "rdna4_hsa command life L7: pm4 commit that fails after its first launches keeps its buffers reserved" {
    const h = try FakePm4Harness.init(.{ .ring_dwords = 256, .timeout_ns = 60 * std.time.ns_per_ms, .paused = true });
    defer h.deinit(true);
    const s = try h.makeStream(2);
    defer streamRelease(s);
    var core: life.Core = .{};
    try core.init(s);
    var cb = try core.begin(false);
    defer cb.release();
    for (0..12) |i| try pm4EncodeDispatch(cb.raw.?, h.kern, @intCast(i));
    try life.commitFails(&cb);
    try std.testing.expect(h.ctx.isStalledOrFaulted());
    try core.expectReserved();
}

test "rdna4_hsa command life L8: pm4 release of an open streaming buffer keeps its buffers reserved when the drain times out" {
    const h = try FakePm4Harness.init(.{ .timeout_ns = 60 * std.time.ns_per_ms, .paused = true });
    defer h.deinit(true);
    const s = try h.makeStream(1);
    defer streamRelease(s);
    var core: life.Core = .{};
    try core.init(s);
    var cb = try core.begin(true);
    try pm4EncodeDispatch(cb.raw.?, h.kern, 1);
    cb.release();
    try core.expectReserved();
}

test "rdna4_hsa command life L9: an empty normal buffer completes after earlier work on the stream" {
    try life.emptyWaitsForOlder(false);
}

test "rdna4_hsa command life L10: an empty streaming buffer completes after earlier work on the stream" {
    try life.emptyWaitsForOlder(true);
}

test "rdna4_hsa command life L11: a completion handler runs without a wait or a release" {
    const h = try FakePm4Harness.init(.{});
    defer h.deinit(true);
    const s = try h.makeStream(1);
    defer streamRelease(s);
    var fired: life.Fired = .{};
    const c = try cmdBegin(s, false);
    try cmdAddCompletedHandler(c, life.Fired.cb, &fired);
    try pm4EncodeDispatch(c, h.kern, 1);
    try cmdCommitAsync(c);
    for (0..100) |_| {
        if (fired.count.load(.acquire) != 0) break;
        life.sleepMs(5);
    }
    const without_wait = fired.count.load(.acquire);
    _ = try cmdWait(c, 0);
    try std.testing.expectEqual(@as(u32, 1), without_wait);
}

test "rdna4_hsa command life L13: a commit refused before its first packet gives its buffers back and calls no handler" {
    var t: life.Aql = .{ .mock = .{ .kernarg_size = 16 } };
    try t.init();
    defer t.deinit();
    var cb = try t.core.begin(false);
    defer cb.release();
    try pm4EncodeDispatch(cb.raw.?, t.kern, 1);
    as(Device, t.dev).markLost();
    try std.testing.expectError(Error.CommandBufferExecutionFailed, cb.commitAsync());
    try std.testing.expectEqual(@as(u64, 0), t.mock.write_index);
    try std.testing.expect(t.core.hold.isIdle());
    try std.testing.expect(!t.core.hc.isFaulted());

    const h = try FakePm4Harness.init(.{});
    defer h.deinit(true);
    const s = try h.makeStream(1);
    defer streamRelease(s);
    var core: life.Core = .{};
    try core.init(s);
    var cb2 = try core.begin(false);
    defer cb2.release();
    try pm4EncodeDispatch(cb2.raw.?, h.kern, 1);
    h.ctx.markAbandonedUnfenced();
    try std.testing.expectError(Error.CommandBufferExecutionFailed, cb2.commitAsync());
    try std.testing.expect(core.hold.isIdle());
    try std.testing.expect(!core.hc.isFaulted());
}

test "rdna4_hsa command life L14: an encode error with a proven drain is a commit error without handler or event" {
    var t: life.Aql = .{ .mock = .{ .kernarg_size = 16 } };
    try t.init();
    defer t.deinit();
    const ev = try eventCreate(t.dev);
    defer eventRelease(ev);
    var fired: life.Fired = .{};
    const c = try cmdBegin(t.stream, true);
    try cmdSignalEvent(c, ev, 3);
    try cmdAddCompletedHandler(c, life.Fired.cb, &fired);
    try pm4EncodeDispatch(c, t.kern, 1);
    encLaunchBlocks(c, .{ 0, 1, 1 }, .{ 32, 1, 1 });
    try std.testing.expectError(Error.InvalidShape, cmdCommitAsync(c));
    try std.testing.expectError(Error.CommandBufferCommitFailed, cmdCommitAsync(c));
    cmdRelease(c);
    try std.testing.expectEqual(@as(u32, 0), fired.count.load(.acquire));
    try std.testing.expectEqual(@as(u64, 0), eventValue(ev));
    try std.testing.expect(!as(Device, t.dev).isLost());
    const next = try pm4SubmitNormal(t.stream, t.kern, 2);
    _ = try cmdWait(next, 0);
}

test "rdna4_hsa command life L15: commands behind one without proof end at once, in order, without proof" {
    const h = try FakePm4Harness.init(.{ .timeout_ns = 300 * std.time.ns_per_ms, .paused = true });
    defer h.deinit(true);
    const s = try h.makeStream(3);
    defer streamRelease(s);
    var fired: [3]life.Fired = @splat(.{});
    var cmds: [3]H = undefined;
    for (&cmds, &fired) |*c, *f| c.* = try life.commitWithHandler(s, h.kern, life.Fired.cb, f);
    try std.testing.expectError(Error.CommandBufferExecutionFailed, cmdWait(cmds[0], 0));
    const t0 = monotonicNs();
    try std.testing.expectError(Error.CommandBufferExecutionFailed, cmdWait(cmds[2], 0));
    try std.testing.expectEqual(@as(u32, 1), fired[1].count.load(.acquire));
    try std.testing.expectError(Error.CommandBufferExecutionFailed, cmdWait(cmds[1], 0));
    try std.testing.expect(monotonicNs() - t0 < 150 * std.time.ns_per_ms);
    for (&fired) |*f| {
        try std.testing.expectEqual(@as(u32, 1), f.count.load(.acquire));
        try std.testing.expectEqual(hal.CMD_STATUS_NOT_TERMINAL, f.status.load(.acquire));
    }
}

test "rdna4_hsa command life L16: a handler may drop the last reference to its stream" {
    const h = try FakePm4Harness.init(.{ .timeout_ns = 5 * std.time.ns_per_s, .paused = true });
    defer h.deinit(true);
    const dev_refs = &as(Device, h.dev).refs;
    const before = dev_refs.load(.acquire);
    const s = try h.makeStream(1);
    const Drop = struct {
        fn cb(raw: ?*anyopaque, _: c_int) callconv(.c) void {
            streamRelease(raw.?);
        }
    };
    cmdRelease(try life.commitWithHandler(s, h.kern, Drop.cb, s));
    h.paused.store(false, .release);
    for (0..400) |_| {
        if (dev_refs.load(.acquire) == before) break;
        life.sleepMs(5);
    }
    try std.testing.expectEqual(before, dev_refs.load(.acquire));
}

test "rdna4_hsa command life L17: a handler cannot wait for unfinished work, commit or stream on its own stream" {
    const h = try FakePm4Harness.init(.{ .timeout_ns = 5 * std.time.ns_per_s, .paused = true });
    defer h.deinit(true);
    const s = try h.makeStream(3);
    defer streamRelease(s);
    const Handler = struct {
        stream: H,
        kern: H,
        unfinished: H,
        wait_err: ?anyerror = null,
        commit_err: ?anyerror = null,
        begin_err: ?anyerror = null,
        fn cb(raw: ?*anyopaque, _: c_int) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(raw.?));
            if (cmdWait(self.unfinished, 0)) |_| {} else |err| self.wait_err = err;
            if (pm4SubmitNormal(self.stream, self.kern, 9)) |_| {} else |err| self.commit_err = err;
            if (cmdBegin(self.stream, true)) |_| {} else |err| self.begin_err = err;
        }
    };
    var hd: Handler = .{ .stream = s, .kern = h.kern, .unfinished = undefined };
    const first = try life.commitWithHandler(s, h.kern, Handler.cb, &hd);
    hd.unfinished = try pm4SubmitNormal(s, h.kern, 2);
    h.paused.store(false, .release);
    _ = try cmdWait(first, 0);
    try std.testing.expectEqual(@as(?anyerror, Error.CommandBufferExecutionFailed), hd.wait_err);
    try std.testing.expectEqual(@as(?anyerror, Error.CommandBufferCommitFailed), hd.commit_err);
    try std.testing.expectEqual(@as(?anyerror, Error.CommandBufferCommitFailed), hd.begin_err);
}

test "rdna4_hsa command life L18: after an end without proof, released handles free nothing the GPU can reach" {
    var mock = life.stuck_signal;
    mock.reset();
    {
        var info: hal.DeviceInfo = .{};
        const dev = try initWithRuntime(MockHsaState.runtime(), null, .{ .flags = hal.BACKEND_CONFIG_RDNA_TRANSPORT_AQL }, &info);
        as(Device, dev).dispatch_timeout_ns = 2 * std.time.ns_per_ms;
        const s = try streamCreate(dev);
        const buf = try bufferAlloc(dev, 4096, .unified_shared);
        const ck = try kernelCompile(dev, .hsaco, "\x7fELF\x02\x01\x01\x40life-l18", "k_l18", .fast);
        const c = try cmdBegin(s, true);
        const e = try cmdBeginCompute(c);
        encSetKernel(e, ck.raw);
        encSetBuffer(e, buf.raw, 0, 0);
        encLaunchBlocks(e, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        encEnd(e);
        try std.testing.expectError(Error.CommandBufferExecutionFailed, cmdCommitAndWait(c, 0));
        kernelRelease(ck.raw);
        bufferRelease(buf.raw);
        streamRelease(s);
        deviceRelease(dev);
    }
    try std.testing.expectEqual(@as(u32, 1), mock.exe_loads);
    try std.testing.expectEqual(@as(u32, 0), mock.exe_destroys);
    try std.testing.expectEqual(@as(u32, 0), mock.pool_frees);
    try std.testing.expectEqual(@as(u32, 0), mock.ka_frees);
    try std.testing.expectEqual(@as(u32, 0), mock.sig_destroys);
    try std.testing.expectEqual(@as(u32, 0), mock.shutdown_calls);
}

test "rdna4_hsa command life L19: an open streaming buffer released after its owner closed keeps its buffers reserved" {
    var t: life.Aql = .{ .mock = life.stuck_signal };
    try t.init();
    defer t.deinit();
    var cb = try t.core.begin(true);
    try pm4EncodeDispatch(cb.raw.?, t.kern, 1);
    t.core.hc.closeOwner();
    cb.release();
    try t.core.expectReserved();
}

test "rdna4_hsa command life L20: a long job of another context is no timeout as long as the shared ring moves" {
    const h = try FakePm4Harness.init(.{ .timeout_ns = 200 * std.time.ns_per_ms, .paused = true });
    defer h.deinit(true);
    const s = try h.makeStream(1);
    defer streamRelease(s);
    const c = try pm4SubmitNormal(s, h.kern, 1);
    const start = @atomicLoad(u64, &h.sig_mem, .acquire);
    for (1..7) |i| {
        life.sleepMs(60);
        @atomicStore(u64, &h.sig_mem, start + i, .release);
    }
    h.paused.store(false, .release);
    _ = try cmdWait(c, 0);
    try std.testing.expect(!as(Device, h.dev).isLost());
}

test "rdna4_hsa command life L21: the caller and the completion thread share an AQL signal that is reused at once" {
    var t: life.Aql = .{ .mock = .{ .kernarg_size = 16 } };
    try t.init();
    defer t.deinit();
    var fired: life.Fired = .{};
    for (0..300) |i| {
        const c = try life.commitWithHandler(t.stream, t.kern, life.Fired.cb, &fired);
        _ = try cmdWait(c, 0);
        try std.testing.expectEqual(@as(u32, @intCast(i + 1)), fired.count.load(.acquire));
    }
    try std.testing.expectEqual(@as(c_int, 0), fired.status.load(.acquire));
}

test "rdna4_hsa command life L22: the handler of a command that was never committed runs on the releasing thread" {
    // Either thread may find the timeout first, so one round proves little.
    for (0..20) |_| {
        var t: life.Aql = .{ .mock = life.stuck_signal };
        try t.init();
        defer t.deinit();
        var here: life.EndedHere = .{};
        const c = try cmdBegin(t.stream, true);
        try cmdAddCompletedHandler(c, life.EndedHere.cb, &here);
        try pm4EncodeDispatch(c, t.kern, 1);
        cmdRelease(c);
        try here.expectOnce();
    }
}

test "rdna4_hsa command life L23: the handler of a failed commit without proof finds the error text on its thread" {
    for (0..20) |_| {
        var t: life.Aql = .{ .mock = life.stuck_signal };
        try t.init();
        defer t.deinit();
        var here: life.EndedHere = .{};
        const c = try cmdBegin(t.stream, true);
        try cmdAddCompletedHandler(c, life.EndedHere.cb, &here);
        try pm4EncodeDispatch(c, t.kern, 1);
        encLaunchBlocks(c, .{ 0, 1, 1 }, .{ 32, 1, 1 });
        hsa.clearError();
        try cmdCommitAsync(c);
        try here.expectOnce();
        try std.testing.expect(here.has_text);
        try std.testing.expectError(Error.InvalidShape, cmdWait(c, 0));
    }
}

test "rdna4_hsa command life L24: a handler that releases an open command of its own stream ends it without proof and without a hang" {
    const S = struct {
        var caller: std.Thread.Id = 0;
        var go: std.atomic.Value(bool) = .init(false);
        /// Keeps the completion thread in its wait, so that the handler runs on the caller's thread,
        /// which holds the submit lock of the open command.
        fn onWait() void {
            if (std.Thread.getCurrentId() == caller) return;
            while (!go.load(.acquire)) std.atomic.spinLoopHint();
        }
        fn releaseRaw(raw: ?*anyopaque, _: c_int) callconv(.c) void {
            const open: *H = @ptrCast(@alignCast(raw.?));
            cmdRelease(open.*);
        }
        fn releaseCore(raw: ?*anyopaque, _: c_int) callconv(.c) void {
            const cb: *life.encoder.CommandBuffer = @ptrCast(@alignCast(raw.?));
            cb.release();
        }
    };
    S.caller = std.Thread.getCurrentId();
    for ([_]bool{ false, true }) |through_core| {
        S.go.store(false, .release);
        var t: life.Aql = .{ .mock = .{ .kernarg_size = 16, .on_wait = S.onWait } };
        try t.init();
        defer t.deinit();
        defer S.go.store(true, .release);
        const first = try cmdBegin(t.stream, false);
        try pm4EncodeDispatch(first, t.kern, 1);
        if (through_core) {
            // The core holds one buffer for the open command.
            var cb: life.encoder.CommandBuffer = undefined;
            try cmdAddCompletedHandler(first, S.releaseCore, &cb);
            try cmdCommitAsync(first);
            cb = try t.core.begin(true);
            try pm4EncodeDispatch(cb.raw.?, t.kern, 2);
            _ = try cmdWait(first, 0);
            try t.core.expectReserved();
        } else {
            var here: life.EndedHere = .{};
            var open: H = undefined;
            try cmdAddCompletedHandler(first, S.releaseRaw, @ptrCast(&open));
            try cmdCommitAsync(first);
            open = try cmdBegin(t.stream, true);
            try cmdAddCompletedHandler(open, life.EndedHere.cb, &here);
            try pm4EncodeDispatch(open, t.kern, 2);
            _ = try cmdWait(first, 0);
            try here.expectOnce();
            try std.testing.expect(here.has_text);
        }
        try std.testing.expect(as(Device, t.dev).isLost());
    }
}

test "rdna4_hsa command life L12: more commits than the in-flight limit return without a wait" {
    try runBounded(3000, struct {
        fn body() !void {
            const n = life.lifecycle.HoldContext.MAX_INFLIGHT_CBS + 2;
            const h = try FakePm4Harness.init(.{ .ring_dwords = 2048 });
            defer h.deinit(true);
            const s = try h.makeStream(n);
            defer streamRelease(s);
            var core: life.Core = .{};
            try core.init(s);
            var cbs: [n]life.encoder.CommandBuffer = undefined;
            for (&cbs, 0..) |*cb, i| {
                cb.* = try core.begin(false);
                try pm4EncodeDispatch(cb.raw.?, h.kern, @intCast(i));
                try cb.commitAsync();
            }
            for (&cbs) |*cb| _ = try cb.wait();
            try std.testing.expect(core.hold.isIdle());
        }
    }.body);
}

test "rdna4_hsa (#2439): AQL agent selection honors HIP_VISIBLE_DEVICES aql_ordinal and fails closed out-of-range or unsupported" {
    var st: MockHsaState = .{
        .gpu_isa = "gfx1036", // ordinal 0: unsupported integrated GPU
        .bdfid = 0x0c00,
        .second_gpu_isa = "gfx1201", // ordinal 1: discrete RDNA 4 GPU
        .second_gpu_bdfid = 0x0300,
    };
    st.reset();

    // Selecting aql_ordinal=1 opens GPU 1 (0000:03:00.0, gfx1201).
    var info: hal.DeviceInfo = .{};
    const flags_ord1 = try hal.encodeRdnaBackendConfigFlagsResolved("aql", 1, false, 1);
    const dev = try initWithRuntime(MockHsaState.runtime(), null, .{ .flags = flags_ord1 }, &info);
    defer deviceRelease(dev);
    try std.testing.expectEqualStrings("0000:03:00.0", info.pciBusId());
    try std.testing.expectEqualStrings("gfx1201", info.archName());

    // Selecting aql_ordinal=0 (unsupported gfx1036) fails closed instead of skipping to GPU 1.
    var info0: hal.DeviceInfo = .{};
    const flags_ord0 = try hal.encodeRdnaBackendConfigFlagsResolved("aql", 0, false, 0);
    try std.testing.expectError(Error.UnsupportedOperation, initWithRuntime(MockHsaState.runtime(), null, .{ .flags = flags_ord0 }, &info0));

    // Selecting out-of-range aql_ordinal=2 fails closed with BackendUnavailable.
    var info2: hal.DeviceInfo = .{};
    const flags_ord2 = try hal.encodeRdnaBackendConfigFlagsResolved("aql", 2, false, 2);
    try std.testing.expectError(Error.BackendUnavailable, initWithRuntime(MockHsaState.runtime(), null, .{ .flags = flags_ord2 }, &info2));
}
