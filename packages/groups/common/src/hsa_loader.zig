// SPDX-License-Identifier: Apache-2.0
//! Direct ROCr HSA 1.x code-object loader and AQL kernel dispatcher (`libhsa-runtime64.so`).
//!
//! Zero ROCm SDK compile-time headers and zero HIP (`libamdhip64`) dependencies.
//! All C ABI structs and constants follow the upstream HSA 1.x / ROCR-Runtime ABI
//! (`hsa.h` and `hsa_ext_amd.h`) with comptime size and offset proofs.
//!
//! Dynamic library opening is injected via `HsaRuntime` so:
//!   - live Linux runs bind `libhsa-runtime64.so` strictly through `plugin_boundary` (`PLG-DLOPEN`),
//!   - headless macOS and Linux CI tests exercise the full SHA-256 gate, agent/ISA check,
//!     AQL packet layout, dispatch timeout, and comparison-failure paths via `MockRuntime`.

const std = @import("std");

// ============================================================================
// Upstream ROCr HSA 1.x C ABI Types & Constants (hsa.h / hsa_ext_amd.h)
// ============================================================================

pub const Status = enum(u32) {
    success = 0x0,
    info_break = 0x1,
    _,
};

pub const Agent = extern struct { handle: u64 = 0 };
pub const Region = extern struct { handle: u64 = 0 };
pub const AmdMemoryPool = extern struct { handle: u64 = 0 };
pub const CodeObjectReader = extern struct { handle: u64 = 0 };
pub const Executable = extern struct { handle: u64 = 0 };
pub const ExecutableSymbol = extern struct { handle: u64 = 0 };
pub const Signal = extern struct { handle: u64 = 0 };

pub const DeviceType = enum(u32) {
    cpu = 0,
    gpu = 1,
    dsp = 2,
    aie = 3,
    _,
};

pub const Profile = enum(u32) {
    base = 0,
    full = 1,
};

pub const DefaultFloatRoundingMode = enum(u32) {
    default = 0,
    zero = 1,
    near = 2,
};

pub const AgentInfo = enum(u32) {
    name = 0,
    device = 17,
};

pub const RegionInfo = enum(u32) {
    segment = 0,
    global_flags = 1,
};

pub const REGION_SEGMENT_GLOBAL: u32 = 0;
pub const REGION_GLOBAL_FLAG_KERNARG: u32 = 1;

pub const AmdSegment = enum(u32) {
    global = 0,
    _,
};

pub const AmdMemoryPoolInfo = enum(u32) {
    segment = 0,
    global_flags = 1,
};

pub const AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT: u32 = 1;
pub const AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED: u32 = 2;
pub const AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED: u32 = 4;

pub const ExecutableSymbolInfo = enum(u32) {
    kernel_kernarg_segment_size = 11,
    kernel_kernarg_segment_alignment = 12,
    kernel_group_segment_size = 13,
    kernel_private_segment_size = 14,
    kernel_object = 22,
};

pub const QueueType = enum(u32) {
    multi = 0,
    single = 1,
};

pub const SignalCondition = enum(u32) {
    eq = 0,
    ne = 1,
    lt = 2,
    gte = 3,
};

pub const WaitState = enum(u32) {
    blocked = 0,
    active = 1,
};

pub const PACKET_TYPE_KERNEL_DISPATCH: u16 = 2;
pub const PACKET_HEADER_TYPE_SHIFT: u4 = 0;
pub const PACKET_HEADER_BARRIER_SHIFT: u4 = 8;
pub const PACKET_HEADER_SCACQUIRE_SHIFT: u4 = 9;
pub const PACKET_HEADER_SCRELEASE_SHIFT: u4 = 11;
pub const FENCE_SCOPE_SYSTEM: u16 = 2;
pub const SETUP_DIMENSIONS_SHIFT: u4 = 0;

pub const Queue = extern struct {
    type: u32,
    features: u32,
    base_address: ?*anyopaque,
    doorbell_signal: Signal,
    size: u32,
    reserved1: u32,
    id: u64,
};

pub const KernelDispatchPacket = extern struct {
    full_header: u32,
    workgroup_size_x: u16,
    workgroup_size_y: u16,
    workgroup_size_z: u16,
    reserved0: u16,
    grid_size_x: u32,
    grid_size_y: u32,
    grid_size_z: u32,
    private_segment_size: u32,
    group_segment_size: u32,
    kernel_object: u64,
    kernarg_address: ?*anyopaque,
    reserved2: u64,
    completion_signal: Signal,
};

comptime {
    if (@sizeOf(Agent) != 8) @compileError("hsa_agent_t size mismatch");
    if (@sizeOf(Signal) != 8) @compileError("hsa_signal_t size mismatch");
    if (@sizeOf(Queue) != 40) @compileError("hsa_queue_t size mismatch on 64-bit");
    if (@offsetOf(Queue, "base_address") != 8) @compileError("hsa_queue_t.base_address offset mismatch");
    if (@offsetOf(Queue, "doorbell_signal") != 16) @compileError("hsa_queue_t.doorbell_signal offset mismatch");
    if (@offsetOf(Queue, "size") != 24) @compileError("hsa_queue_t.size offset mismatch");
    if (@offsetOf(Queue, "id") != 32) @compileError("hsa_queue_t.id offset mismatch");

    if (@sizeOf(KernelDispatchPacket) != 64) @compileError("hsa_kernel_dispatch_packet_t size mismatch");
    if (@offsetOf(KernelDispatchPacket, "full_header") != 0) @compileError("packet.full_header offset mismatch");
    if (@offsetOf(KernelDispatchPacket, "workgroup_size_x") != 4) @compileError("packet.workgroup_size_x offset mismatch");
    if (@offsetOf(KernelDispatchPacket, "workgroup_size_y") != 6) @compileError("packet.workgroup_size_y offset mismatch");
    if (@offsetOf(KernelDispatchPacket, "workgroup_size_z") != 8) @compileError("packet.workgroup_size_z offset mismatch");
    if (@offsetOf(KernelDispatchPacket, "grid_size_x") != 12) @compileError("packet.grid_size_x offset mismatch");
    if (@offsetOf(KernelDispatchPacket, "grid_size_y") != 16) @compileError("packet.grid_size_y offset mismatch");
    if (@offsetOf(KernelDispatchPacket, "grid_size_z") != 20) @compileError("packet.grid_size_z offset mismatch");
    if (@offsetOf(KernelDispatchPacket, "private_segment_size") != 24) @compileError("packet.private_segment_size offset mismatch");
    if (@offsetOf(KernelDispatchPacket, "group_segment_size") != 28) @compileError("packet.group_segment_size offset mismatch");
    if (@offsetOf(KernelDispatchPacket, "kernel_object") != 32) @compileError("packet.kernel_object offset mismatch");
    if (@offsetOf(KernelDispatchPacket, "kernarg_address") != 40) @compileError("packet.kernarg_address offset mismatch");
    if (@offsetOf(KernelDispatchPacket, "completion_signal") != 56) @compileError("packet.completion_signal offset mismatch");
}

pub const IterateAgentsCb = *const fn (Agent, ?*anyopaque) callconv(.c) Status;
pub const IterateRegionsCb = *const fn (Region, ?*anyopaque) callconv(.c) Status;
pub const IteratePoolsCb = *const fn (AmdMemoryPool, ?*anyopaque) callconv(.c) Status;
pub const QueueErrCb = *const fn (Status, ?*Queue, ?*anyopaque) callconv(.c) void;

/// Raw ROCr HSA 1.x function table (matches exported symbols in `libhsa-runtime64.so.1`).
pub const HsaRuntime = struct {
    hsa_init: *const fn () callconv(.c) Status,
    hsa_shut_down: *const fn () callconv(.c) Status,
    hsa_iterate_agents: *const fn (IterateAgentsCb, ?*anyopaque) callconv(.c) Status,
    hsa_agent_get_info: *const fn (Agent, AgentInfo, *anyopaque) callconv(.c) Status,
    hsa_agent_iterate_regions: *const fn (Agent, IterateRegionsCb, ?*anyopaque) callconv(.c) Status,
    hsa_region_get_info: *const fn (Region, RegionInfo, *anyopaque) callconv(.c) Status,
    hsa_memory_allocate: *const fn (Region, usize, *?*anyopaque) callconv(.c) Status,
    hsa_memory_free: *const fn (*anyopaque) callconv(.c) Status,
    hsa_amd_agent_iterate_memory_pools: *const fn (Agent, IteratePoolsCb, ?*anyopaque) callconv(.c) Status,
    hsa_amd_memory_pool_get_info: *const fn (AmdMemoryPool, AmdMemoryPoolInfo, *anyopaque) callconv(.c) Status,
    hsa_amd_memory_pool_allocate: *const fn (AmdMemoryPool, usize, u32, *?*anyopaque) callconv(.c) Status,
    hsa_amd_memory_pool_free: *const fn (*anyopaque) callconv(.c) Status,
    hsa_amd_agents_allow_access: *const fn (u32, [*]const Agent, ?[*]const u32, *anyopaque) callconv(.c) Status,
    hsa_code_object_reader_create_from_memory: *const fn (*const anyopaque, usize, *CodeObjectReader) callconv(.c) Status,
    hsa_code_object_reader_destroy: *const fn (CodeObjectReader) callconv(.c) Status,
    hsa_executable_create_alt: *const fn (Profile, DefaultFloatRoundingMode, ?[*:0]const u8, *Executable) callconv(.c) Status,
    hsa_executable_destroy: *const fn (Executable) callconv(.c) Status,
    hsa_executable_load_agent_code_object: *const fn (Executable, Agent, CodeObjectReader, ?[*:0]const u8, ?*anyopaque) callconv(.c) Status,
    hsa_executable_freeze: *const fn (Executable, ?[*:0]const u8) callconv(.c) Status,
    hsa_executable_get_symbol_by_name: *const fn (Executable, [*:0]const u8, *const Agent, *ExecutableSymbol) callconv(.c) Status,
    hsa_executable_symbol_get_info: *const fn (ExecutableSymbol, ExecutableSymbolInfo, *anyopaque) callconv(.c) Status,
    hsa_queue_create: *const fn (Agent, u32, QueueType, ?QueueErrCb, ?*anyopaque, u32, u32, *?*Queue) callconv(.c) Status,
    hsa_queue_destroy: *const fn (*Queue) callconv(.c) Status,
    hsa_queue_add_write_index_relaxed: *const fn (*const Queue, u64) callconv(.c) u64,
    hsa_signal_create: *const fn (i64, u32, ?[*]const Agent, *Signal) callconv(.c) Status,
    hsa_signal_destroy: *const fn (Signal) callconv(.c) Status,
    hsa_signal_store_relaxed: *const fn (Signal, i64) callconv(.c) void,
    hsa_signal_store_screlease: *const fn (Signal, i64) callconv(.c) void,
    hsa_signal_wait_scacquire: *const fn (Signal, SignalCondition, i64, u64, WaitState) callconv(.c) i64,
};

pub const HsaError = error{
    HsaRuntimeUnavailable,
    HsaInitFailed,
    NoGpuAgent,
    NoCpuAgent,
    UnexpectedGpuIsa,
    NoKernargRegion,
    NoCoarseMemoryPool,
    QueueCreateFailed,
    SignalCreateFailed,
    InvalidExpectedSha256,
    HsacoSha256Mismatch,
    CodeObjectLoadFailed,
    KernelSymbolNotFound,
    KernelSymbolQueryFailed,
    NonZeroPrivateSegment,
    KernargSizeMismatch,
    MemoryAllocateFailed,
    AllowAccessFailed,
    InvalidDispatchGeometry,
    DispatchTimeout,
    OutOfMemory,
};

pub const LoadedCodeObject = struct {
    reader: CodeObjectReader,
    executable: Executable,
    sha256_hex: [64]u8,
};

pub const KernelInfo = struct {
    kernel_object: u64,
    group_segment_size: u32,
    private_segment_size: u32,
    kernarg_segment_size: u32,
};

pub const DispatchDims = struct {
    workgroups_x: u32,
    workgroups_y: u32 = 1,
    workgroups_z: u32 = 1,
    workgroup_size_x: u16,
    workgroup_size_y: u16 = 1,
    workgroup_size_z: u16 = 1,
};

pub fn computeSha256Hex(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

pub fn isLowerHex64(s: []const u8) bool {
    if (s.len != 64) return false;
    for (s) |c| {
        const ok = (c >= '0' and c <= '9') or (c >= 'a' and c <= 'f');
        if (!ok) return false;
    }
    return true;
}

/// Build the standard 1-word `(header | (setup << 16))` AQL kernel dispatch header with
/// system-scope acquire/release fences and barrier bit, matching `hsa_ref.c`.
pub fn buildDispatchFullHeader(dims: u16) u32 {
    const hdr: u16 = (PACKET_TYPE_KERNEL_DISPATCH << PACKET_HEADER_TYPE_SHIFT) |
        (@as(u16, 1) << PACKET_HEADER_BARRIER_SHIFT) |
        (FENCE_SCOPE_SYSTEM << PACKET_HEADER_SCACQUIRE_SHIFT) |
        (FENCE_SCOPE_SYSTEM << PACKET_HEADER_SCRELEASE_SHIFT);
    const setup: u16 = dims << SETUP_DIMENSIONS_SHIFT;
    return @as(u32, hdr) | (@as(u32, setup) << 16);
}

pub const HsaSession = struct {
    rt: HsaRuntime,
    gpu: Agent,
    cpu: Agent,
    gpu_name: [64]u8,
    gpu_name_len: usize,
    kernarg_region: Region,
    coarse_pool: AmdMemoryPool,
    queue: *Queue,
    signal: Signal,

    pub fn init(rt: HsaRuntime, expected_isa: []const u8) HsaError!HsaSession {
        if (rt.hsa_init() != .success) return HsaError.HsaInitFailed;
        errdefer _ = rt.hsa_shut_down();

        const AgentSearch = struct {
            rt: *const HsaRuntime,
            expected_isa: []const u8,
            gpu: Agent = .{},
            cpu: Agent = .{},
            matched_name: [64]u8 = @splat(0),
            matched_len: usize = 0,
            saw_any_gpu: bool = false,

            fn cb(a: Agent, data: ?*anyopaque) callconv(.c) Status {
                const self: *@This() = @ptrCast(@alignCast(data.?));
                var dtype: DeviceType = .cpu;
                if (self.rt.hsa_agent_get_info(a, .device, &dtype) != .success) return .success;
                if (dtype == .cpu and self.cpu.handle == 0) {
                    self.cpu = a;
                } else if (dtype == .gpu) {
                    self.saw_any_gpu = true;
                    var name_buf: [64]u8 = @splat(0);
                    if (self.rt.hsa_agent_get_info(a, .name, &name_buf) != .success) return .success;
                    const name_slice = std.mem.sliceTo(&name_buf, 0);
                    if (self.gpu.handle == 0 and std.mem.eql(u8, name_slice, self.expected_isa)) {
                        self.gpu = a;
                        self.matched_name = name_buf;
                        self.matched_len = name_slice.len;
                    }
                }
                return .success;
            }
        };

        var search: AgentSearch = .{ .rt = &rt, .expected_isa = expected_isa };
        const iter_st = rt.hsa_iterate_agents(AgentSearch.cb, &search);
        if (iter_st != .success and iter_st != .info_break) return HsaError.NoGpuAgent;
        if (!search.saw_any_gpu) return HsaError.NoGpuAgent;
        if (search.gpu.handle == 0) return HsaError.UnexpectedGpuIsa;
        if (search.cpu.handle == 0) return HsaError.NoCpuAgent;

        const KernargSearch = struct {
            rt: *const HsaRuntime,
            region: Region = .{},

            fn cb(r: Region, data: ?*anyopaque) callconv(.c) Status {
                const self: *@This() = @ptrCast(@alignCast(data.?));
                var seg: u32 = 0xFFFF_FFFF;
                if (self.rt.hsa_region_get_info(r, .segment, &seg) != .success) return .success;
                if (seg != REGION_SEGMENT_GLOBAL) return .success;
                var flags: u32 = 0;
                if (self.rt.hsa_region_get_info(r, .global_flags, &flags) != .success) return .success;
                if ((flags & REGION_GLOBAL_FLAG_KERNARG) != 0) {
                    self.region = r;
                    return .info_break;
                }
                return .success;
            }
        };

        var ksearch: KernargSearch = .{ .rt = &rt };
        const r_st = rt.hsa_agent_iterate_regions(search.gpu, KernargSearch.cb, &ksearch);
        if ((r_st != .success and r_st != .info_break) or ksearch.region.handle == 0) {
            return HsaError.NoKernargRegion;
        }

        const PoolSearch = struct {
            rt: *const HsaRuntime,
            pool: AmdMemoryPool = .{},
            found: bool = false,

            fn cb(p: AmdMemoryPool, data: ?*anyopaque) callconv(.c) Status {
                const self: *@This() = @ptrCast(@alignCast(data.?));
                var seg: AmdSegment = @fromBackingInt(@intCast(0xFFFF_FFFF));
                if (self.rt.hsa_amd_memory_pool_get_info(p, .segment, &seg) != .success) return .success;
                if (seg != .global) return .success;
                var flags: u32 = 0;
                if (self.rt.hsa_amd_memory_pool_get_info(p, .global_flags, &flags) != .success) return .success;
                if ((flags & AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) != 0) {
                    self.pool = p;
                    self.found = true;
                    return .info_break;
                }
                return .success;
            }
        };

        var psearch: PoolSearch = .{ .rt = &rt };
        const p_st = rt.hsa_amd_agent_iterate_memory_pools(search.gpu, PoolSearch.cb, &psearch);
        if ((p_st != .success and p_st != .info_break) or !psearch.found) {
            return HsaError.NoCoarseMemoryPool;
        }

        var q_opt: ?*Queue = null;
        if (rt.hsa_queue_create(
            search.gpu,
            1024,
            .single,
            null,
            null,
            std.math.maxInt(u32),
            std.math.maxInt(u32),
            &q_opt,
        ) != .success or q_opt == null) {
            return HsaError.QueueCreateFailed;
        }
        const queue = q_opt.?;
        if (queue.size == 0 or !std.math.isPowerOfTwo(queue.size) or queue.base_address == null) {
            _ = rt.hsa_queue_destroy(queue);
            return HsaError.QueueCreateFailed;
        }
        errdefer _ = rt.hsa_queue_destroy(queue);

        var sig: Signal = .{};
        if (rt.hsa_signal_create(1, 0, null, &sig) != .success) {
            return HsaError.SignalCreateFailed;
        }

        return .{
            .rt = rt,
            .gpu = search.gpu,
            .cpu = search.cpu,
            .gpu_name = search.matched_name,
            .gpu_name_len = search.matched_len,
            .kernarg_region = ksearch.region,
            .coarse_pool = psearch.pool,
            .queue = queue,
            .signal = sig,
        };
    }

    pub fn deinit(self: *HsaSession) void {
        _ = self.rt.hsa_signal_destroy(self.signal);
        _ = self.rt.hsa_queue_destroy(self.queue);
        _ = self.rt.hsa_shut_down();
        self.* = undefined;
    }

    pub fn gpuIsaName(self: *const HsaSession) []const u8 {
        return self.gpu_name[0..self.gpu_name_len];
    }

    /// Verify `Sha256(hsaco_bytes) == expected_sha256_hex` BEFORE touching ROCr HSA, then load
    /// and freeze the code object for `self.gpu`.
    pub fn loadCodeObjectVerified(
        self: *const HsaSession,
        hsaco_bytes: []const u8,
        expected_sha256_hex: []const u8,
    ) HsaError!LoadedCodeObject {
        if (!isLowerHex64(expected_sha256_hex)) return HsaError.InvalidExpectedSha256;
        if (hsaco_bytes.len == 0) return HsaError.HsacoSha256Mismatch;
        const actual_hex = computeSha256Hex(hsaco_bytes);
        if (!std.mem.eql(u8, &actual_hex, expected_sha256_hex)) {
            return HsaError.HsacoSha256Mismatch;
        }

        var reader: CodeObjectReader = .{};
        if (self.rt.hsa_code_object_reader_create_from_memory(hsaco_bytes.ptr, hsaco_bytes.len, &reader) != .success) {
            return HsaError.CodeObjectLoadFailed;
        }
        errdefer _ = self.rt.hsa_code_object_reader_destroy(reader);

        var exe: Executable = .{};
        if (self.rt.hsa_executable_create_alt(.full, .default, null, &exe) != .success) {
            return HsaError.CodeObjectLoadFailed;
        }
        errdefer _ = self.rt.hsa_executable_destroy(exe);

        if (self.rt.hsa_executable_load_agent_code_object(exe, self.gpu, reader, null, null) != .success) {
            return HsaError.CodeObjectLoadFailed;
        }
        if (self.rt.hsa_executable_freeze(exe, null) != .success) {
            return HsaError.CodeObjectLoadFailed;
        }

        return .{
            .reader = reader,
            .executable = exe,
            .sha256_hex = actual_hex,
        };
    }

    pub fn unloadCodeObject(self: *const HsaSession, loaded: LoadedCodeObject) void {
        _ = self.rt.hsa_executable_destroy(loaded.executable);
        _ = self.rt.hsa_code_object_reader_destroy(loaded.reader);
    }

    pub fn lookupKernel(
        self: *const HsaSession,
        loaded: LoadedCodeObject,
        entry_name: []const u8,
    ) HsaError!KernelInfo {
        var sym_buf: [256]u8 = undefined;
        const sym_z = std.fmt.bufPrintSentinel(&sym_buf, "{s}.kd", .{entry_name}, 0) catch return HsaError.KernelSymbolNotFound;

        var sym: ExecutableSymbol = .{};
        if (self.rt.hsa_executable_get_symbol_by_name(loaded.executable, sym_z.ptr, &self.gpu, &sym) != .success) {
            return HsaError.KernelSymbolNotFound;
        }

        var kobj: u64 = 0;
        var grp_sz: u32 = 0;
        var priv_sz: u32 = 0;
        var ka_sz: u32 = 0;
        if (self.rt.hsa_executable_symbol_get_info(sym, .kernel_object, &kobj) != .success) {
            return HsaError.KernelSymbolQueryFailed;
        }
        if (self.rt.hsa_executable_symbol_get_info(sym, .kernel_group_segment_size, &grp_sz) != .success) {
            return HsaError.KernelSymbolQueryFailed;
        }
        if (self.rt.hsa_executable_symbol_get_info(sym, .kernel_private_segment_size, &priv_sz) != .success) {
            return HsaError.KernelSymbolQueryFailed;
        }
        if (self.rt.hsa_executable_symbol_get_info(sym, .kernel_kernarg_segment_size, &ka_sz) != .success) {
            return HsaError.KernelSymbolQueryFailed;
        }
        if (kobj == 0) return HsaError.KernelSymbolQueryFailed;
        if (priv_sz != 0) return HsaError.NonZeroPrivateSegment;

        return .{
            .kernel_object = kobj,
            .group_segment_size = grp_sz,
            .private_segment_size = priv_sz,
            .kernarg_segment_size = ka_sz,
        };
    }

    pub fn allocCoarseZeroed(self: *const HsaSession, size_bytes: usize) HsaError![]u8 {
        const alloc_bytes = @max(size_bytes, 64);
        var ptr_opt: ?*anyopaque = null;
        if (self.rt.hsa_amd_memory_pool_allocate(self.coarse_pool, alloc_bytes, 0, &ptr_opt) != .success or ptr_opt == null) {
            return HsaError.MemoryAllocateFailed;
        }
        const ptr = ptr_opt.?;
        errdefer _ = self.rt.hsa_amd_memory_pool_free(ptr);

        const cpu_agents = [_]Agent{self.cpu};
        if (self.rt.hsa_amd_agents_allow_access(1, &cpu_agents, null, ptr) != .success) {
            return HsaError.AllowAccessFailed;
        }
        const bytes: [*]u8 = @ptrCast(ptr);
        @memset(bytes[0..alloc_bytes], 0);
        return bytes[0..size_bytes];
    }

    pub fn freeCoarse(self: *const HsaSession, buf: []u8) void {
        _ = self.rt.hsa_amd_memory_pool_free(buf.ptr);
    }

    pub fn dispatchSync(
        self: *const HsaSession,
        kernel: KernelInfo,
        dims: DispatchDims,
        kernarg_bytes: []const u8,
        timeout_ns: u64,
    ) HsaError!void {
        if (dims.workgroups_x == 0 or dims.workgroups_y == 0 or dims.workgroups_z == 0 or
            dims.workgroup_size_x == 0 or dims.workgroup_size_y == 0 or dims.workgroup_size_z == 0)
        {
            return HsaError.InvalidDispatchGeometry;
        }
        const gx = std.math.mul(u32, dims.workgroups_x, dims.workgroup_size_x) catch return HsaError.InvalidDispatchGeometry;
        const gy = std.math.mul(u32, dims.workgroups_y, dims.workgroup_size_y) catch return HsaError.InvalidDispatchGeometry;
        const gz = std.math.mul(u32, dims.workgroups_z, dims.workgroup_size_z) catch return HsaError.InvalidDispatchGeometry;

        if (kernel.kernarg_segment_size > 0 and kernarg_bytes.len > kernel.kernarg_segment_size) {
            return HsaError.KernargSizeMismatch;
        }
        const ka_alloc_sz = @max(@max(kernarg_bytes.len, kernel.kernarg_segment_size), 64);
        var ka_opt: ?*anyopaque = null;
        if (self.rt.hsa_memory_allocate(self.kernarg_region, ka_alloc_sz, &ka_opt) != .success or ka_opt == null) {
            return HsaError.MemoryAllocateFailed;
        }
        const ka_ptr = ka_opt.?;
        // On DispatchTimeout the GPU kernel may still be reading kernargs; leak rather than UAF.
        var timed_out = false;
        defer if (!timed_out) {
            _ = self.rt.hsa_memory_free(ka_ptr);
        };

        const ka_dst: [*]u8 = @ptrCast(ka_ptr);
        @memset(ka_dst[0..ka_alloc_sz], 0);
        @memcpy(ka_dst[0..kernarg_bytes.len], kernarg_bytes);

        const pkt_idx = self.rt.hsa_queue_add_write_index_relaxed(self.queue, 1);
        const ring: [*]KernelDispatchPacket = @ptrCast(@alignCast(self.queue.base_address.?));
        const pkt: *KernelDispatchPacket = &ring[@intCast(pkt_idx & (self.queue.size - 1))];

        pkt.workgroup_size_x = dims.workgroup_size_x;
        pkt.workgroup_size_y = dims.workgroup_size_y;
        pkt.workgroup_size_z = dims.workgroup_size_z;
        pkt.reserved0 = 0;
        pkt.grid_size_x = gx;
        pkt.grid_size_y = gy;
        pkt.grid_size_z = gz;
        pkt.private_segment_size = kernel.private_segment_size;
        pkt.group_segment_size = kernel.group_segment_size;
        pkt.kernel_object = kernel.kernel_object;
        pkt.kernarg_address = ka_ptr;
        pkt.reserved2 = 0;
        pkt.completion_signal = self.signal;

        const ndims: u16 = if (dims.workgroups_z > 1 or dims.workgroup_size_z > 1)
            3
        else if (dims.workgroups_y > 1 or dims.workgroup_size_y > 1)
            2
        else
            1;
        const full_hdr = buildDispatchFullHeader(ndims);

        self.rt.hsa_signal_store_relaxed(self.signal, 1);
        @atomicStore(u32, &pkt.full_header, full_hdr, .release);
        self.rt.hsa_signal_store_screlease(self.queue.doorbell_signal, @intCast(pkt_idx));

        const done = self.rt.hsa_signal_wait_scacquire(self.signal, .lt, 1, timeout_ns, .blocked);
        if (done != 0) {
            timed_out = true;
            return HsaError.DispatchTimeout;
        }
    }
};

// ============================================================================
// Headless In-Process Mock HSA Runtime (for macOS & Linux CI Unit Tests)
// ============================================================================

pub const MockDispatchHandler = *const fn (
    ctx: ?*anyopaque,
    code_object_id: u64,
    pkt: *const KernelDispatchPacket,
) void;

pub const MockState = struct {
    allocator: std.mem.Allocator,
    gpu_isa: []const u8 = "gfx1151",
    has_gpu: bool = true,
    has_cpu: bool = true,
    has_kernarg_region: bool = true,
    has_coarse_pool: bool = true,
    group_segment_size: u32 = 17920,
    private_segment_size: u32 = 0,
    kernarg_segment_size: u32 = 32,
    simulate_timeout: bool = false,
    handler: ?MockDispatchHandler = null,
    handler_ctx: ?*anyopaque = null,

    // Observable counters & captured state:
    init_calls: usize = 0,
    shutdown_calls: usize = 0,
    reader_create_calls: usize = 0,
    dispatch_calls: usize = 0,
    next_code_id: u64 = 1,
    last_packet: ?KernelDispatchPacket = null,

    ring: [64]KernelDispatchPacket = undefined,
    queue: Queue = undefined,
    write_idx: u64 = 0,
    allocs: std.ArrayList([]align(64) u8) = .empty,

    pub fn init(allocator: std.mem.Allocator) MockState {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *MockState) void {
        for (self.allocs.items) |buf| self.allocator.free(buf);
        self.allocs.deinit(self.allocator);
    }

    pub fn runtime(self: *MockState) HsaRuntime {
        active_mock = self;
        return .{
            .hsa_init = mockHsaInit,
            .hsa_shut_down = mockHsaShutDown,
            .hsa_iterate_agents = mockIterateAgents,
            .hsa_agent_get_info = mockAgentGetInfo,
            .hsa_agent_iterate_regions = mockIterateRegions,
            .hsa_region_get_info = mockRegionGetInfo,
            .hsa_memory_allocate = mockMemAlloc,
            .hsa_memory_free = mockMemFree,
            .hsa_amd_agent_iterate_memory_pools = mockIteratePools,
            .hsa_amd_memory_pool_get_info = mockPoolGetInfo,
            .hsa_amd_memory_pool_allocate = mockPoolAlloc,
            .hsa_amd_memory_pool_free = mockMemFree,
            .hsa_amd_agents_allow_access = mockAllowAccess,
            .hsa_code_object_reader_create_from_memory = mockReaderCreate,
            .hsa_code_object_reader_destroy = mockReaderDestroy,
            .hsa_executable_create_alt = mockExeCreate,
            .hsa_executable_destroy = mockExeDestroy,
            .hsa_executable_load_agent_code_object = mockExeLoad,
            .hsa_executable_freeze = mockExeFreeze,
            .hsa_executable_get_symbol_by_name = mockExeGetSym,
            .hsa_executable_symbol_get_info = mockSymGetInfo,
            .hsa_queue_create = mockQueueCreate,
            .hsa_queue_destroy = mockQueueDestroy,
            .hsa_queue_add_write_index_relaxed = mockQueueAddWrite,
            .hsa_signal_create = mockSigCreate,
            .hsa_signal_destroy = mockSigDestroy,
            .hsa_signal_store_relaxed = mockSigStore,
            .hsa_signal_store_screlease = mockDoorbellRing,
            .hsa_signal_wait_scacquire = mockSigWait,
        };
    }
};

threadlocal var active_mock: ?*MockState = null;

fn mockState() *MockState {
    return active_mock.?;
}

fn mockHsaInit() callconv(.c) Status {
    mockState().init_calls += 1;
    return .success;
}
fn mockHsaShutDown() callconv(.c) Status {
    mockState().shutdown_calls += 1;
    return .success;
}
fn mockIterateAgents(cb: IterateAgentsCb, data: ?*anyopaque) callconv(.c) Status {
    const m = mockState();
    if (m.has_cpu) {
        const st = cb(.{ .handle = 0xC001 }, data);
        if (st != .success) return st;
    }
    if (m.has_gpu) {
        const st = cb(.{ .handle = 0x6001 }, data);
        if (st != .success) return st;
    }
    return .success;
}
fn mockAgentGetInfo(agent: Agent, attr: AgentInfo, out: *anyopaque) callconv(.c) Status {
    const m = mockState();
    switch (attr) {
        .device => {
            const p: *DeviceType = @ptrCast(@alignCast(out));
            p.* = if (agent.handle == 0x6001) .gpu else .cpu;
            return .success;
        },
        .name => {
            const p: *[64]u8 = @ptrCast(out);
            @memset(p, 0);
            if (agent.handle == 0x6001) {
                const n = @min(m.gpu_isa.len, 63);
                @memcpy(p[0..n], m.gpu_isa[0..n]);
            } else {
                @memcpy(p[0..3], "cpu");
            }
            return .success;
        },
    }
}
fn mockIterateRegions(_: Agent, cb: IterateRegionsCb, data: ?*anyopaque) callconv(.c) Status {
    if (!mockState().has_kernarg_region) return .success;
    return cb(.{ .handle = 0xAA01 }, data);
}
fn mockRegionGetInfo(_: Region, attr: RegionInfo, out: *anyopaque) callconv(.c) Status {
    const p: *u32 = @ptrCast(@alignCast(out));
    p.* = switch (attr) {
        .segment => REGION_SEGMENT_GLOBAL,
        .global_flags => REGION_GLOBAL_FLAG_KERNARG,
    };
    return .success;
}
fn mockIteratePools(_: Agent, cb: IteratePoolsCb, data: ?*anyopaque) callconv(.c) Status {
    if (!mockState().has_coarse_pool) return .success;
    return cb(.{ .handle = 0xBB01 }, data);
}
fn mockPoolGetInfo(_: AmdMemoryPool, attr: AmdMemoryPoolInfo, out: *anyopaque) callconv(.c) Status {
    const p: *u32 = @ptrCast(@alignCast(out));
    p.* = switch (attr) {
        .segment => @backingInt(AmdSegment.global),
        .global_flags => AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED,
    };
    return .success;
}
fn mockAllocCommon(size: usize, out: *?*anyopaque) Status {
    const m = mockState();
    const buf = m.allocator.alignedAlloc(u8, .@"64", @max(size, 64)) catch return @fromBackingInt(@intCast(0x1008));
    m.allocs.append(m.allocator, buf) catch {
        m.allocator.free(buf);
        return @fromBackingInt(@intCast(0x1008));
    };
    out.* = buf.ptr;
    return .success;
}
fn mockMemAlloc(_: Region, size: usize, out: *?*anyopaque) callconv(.c) Status {
    return mockAllocCommon(size, out);
}
fn mockPoolAlloc(_: AmdMemoryPool, size: usize, _: u32, out: *?*anyopaque) callconv(.c) Status {
    return mockAllocCommon(size, out);
}
fn mockMemFree(ptr: *anyopaque) callconv(.c) Status {
    const m = mockState();
    for (m.allocs.items, 0..) |buf, i| {
        if (@intFromPtr(buf.ptr) == @intFromPtr(ptr)) {
            m.allocator.free(buf);
            _ = m.allocs.swapRemove(i);
            return .success;
        }
    }
    return .success;
}
fn mockAllowAccess(_: u32, _: [*]const Agent, _: ?[*]const u32, _: *anyopaque) callconv(.c) Status {
    return .success;
}
fn mockReaderCreate(_: *const anyopaque, _: usize, out: *CodeObjectReader) callconv(.c) Status {
    const m = mockState();
    m.reader_create_calls += 1;
    out.* = .{ .handle = m.next_code_id };
    m.next_code_id += 1;
    return .success;
}
fn mockReaderDestroy(_: CodeObjectReader) callconv(.c) Status {
    return .success;
}
fn mockExeCreate(_: Profile, _: DefaultFloatRoundingMode, _: ?[*:0]const u8, out: *Executable) callconv(.c) Status {
    out.* = .{ .handle = 0xE000 };
    return .success;
}
fn mockExeDestroy(_: Executable) callconv(.c) Status {
    return .success;
}
fn mockExeLoad(exe: Executable, _: Agent, reader: CodeObjectReader, _: ?[*:0]const u8, _: ?*anyopaque) callconv(.c) Status {
    _ = exe;
    // Tag the next looked-up symbol with reader.handle so mock dispatch knows WHICH code object ran.
    mockState().queue.id = reader.handle;
    return .success;
}
fn mockExeFreeze(_: Executable, _: ?[*:0]const u8) callconv(.c) Status {
    return .success;
}
fn mockExeGetSym(_: Executable, name_z: [*:0]const u8, _: *const Agent, out: *ExecutableSymbol) callconv(.c) Status {
    const name = std.mem.span(name_z);
    if (!std.mem.endsWith(u8, name, ".kd")) return @fromBackingInt(@intCast(0x1013));
    out.* = .{ .handle = mockState().queue.id };
    return .success;
}
fn mockSymGetInfo(sym: ExecutableSymbol, attr: ExecutableSymbolInfo, out: *anyopaque) callconv(.c) Status {
    const m = mockState();
    switch (attr) {
        .kernel_object => {
            const p: *u64 = @ptrCast(@alignCast(out));
            p.* = sym.handle;
        },
        .kernel_group_segment_size => {
            const p: *u32 = @ptrCast(@alignCast(out));
            p.* = m.group_segment_size;
        },
        .kernel_private_segment_size => {
            const p: *u32 = @ptrCast(@alignCast(out));
            p.* = m.private_segment_size;
        },
        .kernel_kernarg_segment_size => {
            const p: *u32 = @ptrCast(@alignCast(out));
            p.* = m.kernarg_segment_size;
        },
        .kernel_kernarg_segment_alignment => {
            const p: *u32 = @ptrCast(@alignCast(out));
            p.* = 8;
        },
    }
    return .success;
}
fn mockQueueCreate(_: Agent, _: u32, qtype: QueueType, _: ?QueueErrCb, _: ?*anyopaque, _: u32, _: u32, out: *?*Queue) callconv(.c) Status {
    const m = mockState();
    m.write_idx = 0;
    m.queue = .{
        .type = @backingInt(qtype),
        .features = 1,
        .base_address = &m.ring,
        .doorbell_signal = .{ .handle = 0xD001 },
        .size = m.ring.len,
        .reserved1 = 0,
        .id = 0,
    };
    out.* = &m.queue;
    return .success;
}
fn mockQueueDestroy(_: *Queue) callconv(.c) Status {
    return .success;
}
fn mockQueueAddWrite(_: *const Queue, delta: u64) callconv(.c) u64 {
    const m = mockState();
    const prev = m.write_idx;
    m.write_idx += delta;
    return prev;
}
fn mockSigCreate(_: i64, _: u32, _: ?[*]const Agent, out: *Signal) callconv(.c) Status {
    out.* = .{ .handle = 0x5101 };
    return .success;
}
fn mockSigDestroy(_: Signal) callconv(.c) Status {
    return .success;
}
fn mockSigStore(_: Signal, _: i64) callconv(.c) void {}
fn mockDoorbellRing(_: Signal, val: i64) callconv(.c) void {
    const m = mockState();
    const slot: usize = @intCast(@as(u64, @bitCast(val)) & (m.ring.len - 1));
    const pkt = &m.ring[slot];
    m.dispatch_calls += 1;
    m.last_packet = pkt.*;
    if (m.handler) |h| {
        h(m.handler_ctx, pkt.kernel_object, pkt);
    }
}
fn mockSigWait(_: Signal, _: SignalCondition, _: i64, _: u64, _: WaitState) callconv(.c) i64 {
    return if (mockState().simulate_timeout) 1 else 0;
}

// ============================================================================
// Unit Tests
// ============================================================================

test "hsa_loader: SHA-256 mismatch refuses BEFORE loading into ROCr" {
    var mock = MockState.init(std.testing.allocator);
    defer mock.deinit();

    var sess = try HsaSession.init(mock.runtime(), "gfx1151");
    defer sess.deinit();

    const fake_co = "fake-hsaco-bytes";
    const good_sha = computeSha256Hex(fake_co);
    var bad_sha = good_sha;
    bad_sha[0] = if (bad_sha[0] == 'a') 'b' else 'a';

    try std.testing.expectError(HsaError.HsacoSha256Mismatch, sess.loadCodeObjectVerified(fake_co, &bad_sha));
    // Must NEVER call hsa_code_object_reader_create_from_memory on SHA mismatch.
    try std.testing.expectEqual(@as(usize, 0), mock.reader_create_calls);

    // Malformed / uppercase expected hash also refused before load.
    try std.testing.expectError(HsaError.InvalidExpectedSha256, sess.loadCodeObjectVerified(fake_co, "NOT_A_HASH"));
    try std.testing.expectEqual(@as(usize, 0), mock.reader_create_calls);

    const loaded = try sess.loadCodeObjectVerified(fake_co, &good_sha);
    defer sess.unloadCodeObject(loaded);
    try std.testing.expectEqual(@as(usize, 1), mock.reader_create_calls);
}

test "hsa_loader: agent ISA mismatch, missing regions, private_segment, AQL packet fields, and timeout" {
    const a = std.testing.allocator;

    // Wrong GPU ISA fails closed.
    {
        var mock = MockState.init(a);
        defer mock.deinit();
        mock.gpu_isa = "gfx1201";
        try std.testing.expectError(HsaError.UnexpectedGpuIsa, HsaSession.init(mock.runtime(), "gfx1151"));
        try std.testing.expectEqual(@as(usize, 1), mock.shutdown_calls);
    }

    // Missing kernarg region / coarse pool fail closed.
    {
        var mock = MockState.init(a);
        defer mock.deinit();
        mock.has_kernarg_region = false;
        try std.testing.expectError(HsaError.NoKernargRegion, HsaSession.init(mock.runtime(), "gfx1151"));
    }
    {
        var mock = MockState.init(a);
        defer mock.deinit();
        mock.has_coarse_pool = false;
        try std.testing.expectError(HsaError.NoCoarseMemoryPool, HsaSession.init(mock.runtime(), "gfx1151"));
    }

    // Non-zero private segment fails closed on lookupKernel.
    {
        var mock = MockState.init(a);
        defer mock.deinit();
        mock.private_segment_size = 64;
        var sess = try HsaSession.init(mock.runtime(), "gfx1151");
        defer sess.deinit();
        const co = "elf";
        const sha = computeSha256Hex(co);
        const loaded = try sess.loadCodeObjectVerified(co, &sha);
        defer sess.unloadCodeObject(loaded);
        try std.testing.expectError(HsaError.NonZeroPrivateSegment, sess.lookupKernel(loaded, "k_test"));
    }

    // Valid dispatch populates exact AQL packet fields (including LDS and grid_size = workgroups * wg_size)
    // and fails closed on timeout.
    {
        var mock = MockState.init(a);
        defer mock.deinit();
        mock.group_segment_size = 17920;
        mock.kernarg_segment_size = 32;
        var sess = try HsaSession.init(mock.runtime(), "gfx1151");
        defer sess.deinit();
        const co = "elf-ok";
        const sha = computeSha256Hex(co);
        const loaded = try sess.loadCodeObjectVerified(co, &sha);
        defer sess.unloadCodeObject(loaded);
        const k = try sess.lookupKernel(loaded, "k_qsa_samp_topk");
        try std.testing.expectEqual(@as(u32, 17920), k.group_segment_size);

        const ka: [32]u8 = @splat(0x5A);
        try sess.dispatchSync(k, .{ .workgroups_x = 4, .workgroup_size_x = 1024 }, &ka, 5_000_000_000);
        const pkt = mock.last_packet.?;
        try std.testing.expectEqual(@as(u16, 1024), pkt.workgroup_size_x);
        try std.testing.expectEqual(@as(u32, 4096), pkt.grid_size_x);
        try std.testing.expectEqual(@as(u32, 17920), pkt.group_segment_size);
        try std.testing.expectEqual(@as(u32, 0), pkt.private_segment_size);
        try std.testing.expectEqual(buildDispatchFullHeader(1), pkt.full_header);

        // Overflowing grid_size_x fails closed.
        try std.testing.expectError(
            HsaError.InvalidDispatchGeometry,
            sess.dispatchSync(k, .{ .workgroups_x = std.math.maxInt(u32), .workgroup_size_x = 2 }, &ka, 1_000),
        );

        // Oversized kernarg buffer fails closed before allocation/dispatch.
        const big_ka: [33]u8 = @splat(0);
        try std.testing.expectError(
            HsaError.KernargSizeMismatch,
            sess.dispatchSync(k, .{ .workgroups_x = 1, .workgroup_size_x = 1024 }, &big_ka, 1_000),
        );

        // Timeout fails closed and leaves kernarg allocated (never frees while GPU may still run).
        const allocs_before = mock.allocs.items.len;
        mock.simulate_timeout = true;
        try std.testing.expectError(
            HsaError.DispatchTimeout,
            sess.dispatchSync(k, .{ .workgroups_x = 1, .workgroup_size_x = 1024 }, &ka, 1_000),
        );
        try std.testing.expectEqual(allocs_before + 1, mock.allocs.items.len);
    }
}
