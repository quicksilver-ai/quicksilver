// SPDX-License-Identifier: Apache-2.0
//! Runtime-only Linux Direct ROCr HSA 1.x bindings (`libhsa-runtime64.so`).
//!
//! Zero ROCm SDK compile-time headers and zero HIP (`libamdhip64`) dependencies.
//! All C ABI structs and constants follow the upstream HSA 1.x / ROCR-Runtime ABI
//! (`hsa.h` and `hsa_ext_amd.h`) with comptime size and offset proofs.
//!
//! Dynamic loading routes strictly through `packages/quicksilver-core/plugin_boundary.zig` (`PLG-DLOPEN`).
//! Unit tests inject a `HsaRuntime` mock table directly so every backend path runs
//! headlessly on macOS and Linux CI without AMD hardware.

const std = @import("std");
const builtin = @import("builtin");
const types = @import("../types.zig");
const plugin_boundary = @import("../plugin_boundary.zig");

const Error = types.Error;

// ============================================================================
// Upstream ROCr HSA 1.x C ABI Types & Constants (hsa.h / hsa_ext_amd.h)
// ============================================================================

pub const Status = enum(u32) {
    success = 0x0,
    info_break = 0x1,
    err = 0x1000,
    error_invalid_argument = 0x1001,
    error_out_of_resources = 0x1008,
    error_invalid_symbol_name = 0x1018,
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
    wavefront_size = 6,
    workgroup_max_size = 8,
    queue_max_size = 14,
    device = 17,
    // AMD extensions (hsa_amd_agent_info_t in hsa_ext_amd.h)
    amd_chip_id = 0xA000,
    amd_compute_unit_count = 0xA002,
    amd_bdfid = 0xA006,
    amd_product_name = 0xA009,
    amd_domain = 0xA00F,
    _,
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
    size = 2,
    runtime_alloc_allowed = 5,
    runtime_alloc_granule = 6,
    runtime_alloc_alignment = 7,
    accessible_by_all = 15,
    alloc_max_size = 16,
    _,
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
pub const PACKET_TYPE_BARRIER_AND: u16 = 3;
pub const PACKET_HEADER_TYPE_SHIFT: u4 = 0;
pub const PACKET_HEADER_BARRIER_SHIFT: u4 = 8;
pub const PACKET_HEADER_SCACQUIRE_SHIFT: u4 = 9;
pub const PACKET_HEADER_SCRELEASE_SHIFT: u4 = 11;
pub const FENCE_SCOPE_AGENT: u16 = 1;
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

pub const BarrierAndPacket = extern struct {
    full_header: u32,
    reserved1: u32,
    dep_signal: [5]Signal,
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

    if (@sizeOf(BarrierAndPacket) != 64) @compileError("hsa_barrier_and_packet_t size mismatch");
    if (@offsetOf(BarrierAndPacket, "full_header") != 0) @compileError("barrier.full_header offset mismatch");
    if (@offsetOf(BarrierAndPacket, "dep_signal") != 8) @compileError("barrier.dep_signal offset mismatch");
    if (@offsetOf(BarrierAndPacket, "completion_signal") != 56) @compileError("barrier.completion_signal offset mismatch");
}

pub const IterateAgentsCb = *const fn (Agent, ?*anyopaque) callconv(.c) Status;
pub const IterateRegionsCb = *const fn (Region, ?*anyopaque) callconv(.c) Status;
pub const IteratePoolsCb = *const fn (AmdMemoryPool, ?*anyopaque) callconv(.c) Status;
pub const QueueErrCb = *const fn (Status, ?*Queue, ?*anyopaque) callconv(.c) void;

/// Raw ROCr HSA 1.x function table (exported by `libhsa-runtime64.so.1`).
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
    hsa_amd_memory_async_copy: *const fn (*anyopaque, Agent, *const anyopaque, Agent, usize, u32, ?[*]const Signal, Signal) callconv(.c) Status,
    hsa_amd_memory_lock: *const fn (*anyopaque, usize, ?[*]Agent, c_int, *?*anyopaque) callconv(.c) Status,
    hsa_amd_memory_unlock: *const fn (*anyopaque) callconv(.c) Status,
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
    hsa_queue_load_read_index_scacquire: *const fn (*const Queue) callconv(.c) u64,
    hsa_queue_add_write_index_relaxed: *const fn (*const Queue, u64) callconv(.c) u64,
    hsa_signal_create: *const fn (i64, u32, ?[*]const Agent, *Signal) callconv(.c) Status,
    hsa_signal_destroy: *const fn (Signal) callconv(.c) Status,
    hsa_signal_store_relaxed: *const fn (Signal, i64) callconv(.c) void,
    hsa_signal_store_screlease: *const fn (Signal, i64) callconv(.c) void,
    hsa_signal_wait_scacquire: *const fn (Signal, SignalCondition, i64, u64, WaitState) callconv(.c) i64,
};

/// Build the 32-bit AQL `(header | (setup << 16))` word for a kernel dispatch packet with
/// explicit acquire/release fence scopes (`FENCE_SCOPE_AGENT` for internal dispatches,
/// `FENCE_SCOPE_SYSTEM` at host-boundary command-buffer entry/exit).
pub fn buildDispatchFullHeaderWithScope(dimensions: u16, barrier: bool, scacquire: u16, screlease: u16) u32 {
    const barrier_bit: u16 = if (barrier) (@as(u16, 1) << PACKET_HEADER_BARRIER_SHIFT) else 0;
    const hdr: u16 = (PACKET_TYPE_KERNEL_DISPATCH << PACKET_HEADER_TYPE_SHIFT) |
        barrier_bit |
        (scacquire << PACKET_HEADER_SCACQUIRE_SHIFT) |
        (screlease << PACKET_HEADER_SCRELEASE_SHIFT);
    const setup: u16 = dimensions << SETUP_DIMENSIONS_SHIFT;
    return @as(u32, hdr) | (@as(u32, setup) << 16);
}

/// Build the 32-bit AQL `(header | (setup << 16))` word for a kernel dispatch packet.
/// Uses system-scope acquire/release fences so host-written kernargs and buffers are visible
/// to the GPU and GPU writes are visible to the host upon completion signal.
pub fn buildDispatchFullHeader(dimensions: u16, barrier: bool) u32 {
    return buildDispatchFullHeaderWithScope(dimensions, barrier, FENCE_SCOPE_SYSTEM, FENCE_SCOPE_SYSTEM);
}

/// Build the 32-bit AQL header word for a barrier-AND packet with `barrier = 1`
/// and system-scope acquire/release fences so completion waits for all preceding
/// packets in the queue before decrementing its completion signal.
pub fn buildBarrierAndFullHeader() u32 {
    const hdr: u16 = (PACKET_TYPE_BARRIER_AND << PACKET_HEADER_TYPE_SHIFT) |
        (@as(u16, 1) << PACKET_HEADER_BARRIER_SHIFT) |
        (FENCE_SCOPE_SYSTEM << PACKET_HEADER_SCACQUIRE_SHIFT) |
        (FENCE_SCOPE_SYSTEM << PACKET_HEADER_SCRELEASE_SHIFT);
    return @as(u32, hdr);
}

// ============================================================================
// Thread-local Diagnostics & Dynamic ROCr Loader (`PLG-DLOPEN`)
// ============================================================================

threadlocal var tl_message: [2048]u8 = @splat(0);

pub fn lastError() []const u8 {
    return std.mem.sliceTo(&tl_message, 0);
}

pub fn clearError() void {
    tl_message[0] = 0;
}

pub fn fail(err: Error, comptime fmt: []const u8, args: anytype) Error {
    _ = std.fmt.bufPrintSentinel(&tl_message, fmt, args, 0) catch {
        tl_message[tl_message.len - 1] = 0;
    };
    return err;
}

pub const OpenedHsaLib = struct {
    image: plugin_boundary.Image,
    rt: HsaRuntime,
};

const DEFAULT_HSA_LIB_PATHS = [_][:0]const u8{
    "/opt/rocm/lib/libhsa-runtime64.so.1",
    "/opt/rocm/lib/libhsa-runtime64.so",
    "/usr/lib/x86_64-linux-gnu/libhsa-runtime64.so.1",
    "/usr/lib/libhsa-runtime64.so.1",
    "/usr/lib64/libhsa-runtime64.so.1",
};

fn loadSym(img: plugin_boundary.Image, comptime FnPtr: type, comptime name: [:0]const u8) Error!FnPtr {
    const sym = plugin_boundary.lookupSymbol(img, name) orelse {
        return fail(Error.BackendUnavailable, "ROCr HSA missing symbol {s}", .{name});
    };
    return @ptrCast(@alignCast(sym));
}

fn bindRuntime(img: plugin_boundary.Image) Error!HsaRuntime {
    return .{
        .hsa_init = try loadSym(img, *const fn () callconv(.c) Status, "hsa_init"),
        .hsa_shut_down = try loadSym(img, *const fn () callconv(.c) Status, "hsa_shut_down"),
        .hsa_iterate_agents = try loadSym(img, *const fn (IterateAgentsCb, ?*anyopaque) callconv(.c) Status, "hsa_iterate_agents"),
        .hsa_agent_get_info = try loadSym(img, *const fn (Agent, AgentInfo, *anyopaque) callconv(.c) Status, "hsa_agent_get_info"),
        .hsa_agent_iterate_regions = try loadSym(img, *const fn (Agent, IterateRegionsCb, ?*anyopaque) callconv(.c) Status, "hsa_agent_iterate_regions"),
        .hsa_region_get_info = try loadSym(img, *const fn (Region, RegionInfo, *anyopaque) callconv(.c) Status, "hsa_region_get_info"),
        .hsa_memory_allocate = try loadSym(img, *const fn (Region, usize, *?*anyopaque) callconv(.c) Status, "hsa_memory_allocate"),
        .hsa_memory_free = try loadSym(img, *const fn (*anyopaque) callconv(.c) Status, "hsa_memory_free"),
        .hsa_amd_agent_iterate_memory_pools = try loadSym(img, *const fn (Agent, IteratePoolsCb, ?*anyopaque) callconv(.c) Status, "hsa_amd_agent_iterate_memory_pools"),
        .hsa_amd_memory_pool_get_info = try loadSym(img, *const fn (AmdMemoryPool, AmdMemoryPoolInfo, *anyopaque) callconv(.c) Status, "hsa_amd_memory_pool_get_info"),
        .hsa_amd_memory_pool_allocate = try loadSym(img, *const fn (AmdMemoryPool, usize, u32, *?*anyopaque) callconv(.c) Status, "hsa_amd_memory_pool_allocate"),
        .hsa_amd_memory_pool_free = try loadSym(img, *const fn (*anyopaque) callconv(.c) Status, "hsa_amd_memory_pool_free"),
        .hsa_amd_agents_allow_access = try loadSym(img, *const fn (u32, [*]const Agent, ?[*]const u32, *anyopaque) callconv(.c) Status, "hsa_amd_agents_allow_access"),
        .hsa_amd_memory_async_copy = try loadSym(img, *const fn (*anyopaque, Agent, *const anyopaque, Agent, usize, u32, ?[*]const Signal, Signal) callconv(.c) Status, "hsa_amd_memory_async_copy"),
        .hsa_amd_memory_lock = try loadSym(img, *const fn (*anyopaque, usize, ?[*]Agent, c_int, *?*anyopaque) callconv(.c) Status, "hsa_amd_memory_lock"),
        .hsa_amd_memory_unlock = try loadSym(img, *const fn (*anyopaque) callconv(.c) Status, "hsa_amd_memory_unlock"),
        .hsa_code_object_reader_create_from_memory = try loadSym(img, *const fn (*const anyopaque, usize, *CodeObjectReader) callconv(.c) Status, "hsa_code_object_reader_create_from_memory"),
        .hsa_code_object_reader_destroy = try loadSym(img, *const fn (CodeObjectReader) callconv(.c) Status, "hsa_code_object_reader_destroy"),
        .hsa_executable_create_alt = try loadSym(img, *const fn (Profile, DefaultFloatRoundingMode, ?[*:0]const u8, *Executable) callconv(.c) Status, "hsa_executable_create_alt"),
        .hsa_executable_destroy = try loadSym(img, *const fn (Executable) callconv(.c) Status, "hsa_executable_destroy"),
        .hsa_executable_load_agent_code_object = try loadSym(img, *const fn (Executable, Agent, CodeObjectReader, ?[*:0]const u8, ?*anyopaque) callconv(.c) Status, "hsa_executable_load_agent_code_object"),
        .hsa_executable_freeze = try loadSym(img, *const fn (Executable, ?[*:0]const u8) callconv(.c) Status, "hsa_executable_freeze"),
        .hsa_executable_get_symbol_by_name = try loadSym(img, *const fn (Executable, [*:0]const u8, *const Agent, *ExecutableSymbol) callconv(.c) Status, "hsa_executable_get_symbol_by_name"),
        .hsa_executable_symbol_get_info = try loadSym(img, *const fn (ExecutableSymbol, ExecutableSymbolInfo, *anyopaque) callconv(.c) Status, "hsa_executable_symbol_get_info"),
        .hsa_queue_create = try loadSym(img, *const fn (Agent, u32, QueueType, ?QueueErrCb, ?*anyopaque, u32, u32, *?*Queue) callconv(.c) Status, "hsa_queue_create"),
        .hsa_queue_destroy = try loadSym(img, *const fn (*Queue) callconv(.c) Status, "hsa_queue_destroy"),
        .hsa_queue_load_read_index_scacquire = try loadSym(img, *const fn (*const Queue) callconv(.c) u64, "hsa_queue_load_read_index_scacquire"),
        .hsa_queue_add_write_index_relaxed = try loadSym(img, *const fn (*const Queue, u64) callconv(.c) u64, "hsa_queue_add_write_index_relaxed"),
        .hsa_signal_create = try loadSym(img, *const fn (i64, u32, ?[*]const Agent, *Signal) callconv(.c) Status, "hsa_signal_create"),
        .hsa_signal_destroy = try loadSym(img, *const fn (Signal) callconv(.c) Status, "hsa_signal_destroy"),
        .hsa_signal_store_relaxed = try loadSym(img, *const fn (Signal, i64) callconv(.c) void, "hsa_signal_store_relaxed"),
        .hsa_signal_store_screlease = try loadSym(img, *const fn (Signal, i64) callconv(.c) void, "hsa_signal_store_screlease"),
        .hsa_signal_wait_scacquire = try loadSym(img, *const fn (Signal, SignalCondition, i64, u64, WaitState) callconv(.c) i64, "hsa_signal_wait_scacquire"),
    };
}

pub fn openLiveRuntimeFromOps(
    paths: []const [:0]const u8,
    comptime open_fn: anytype,
    comptime close_fn: anytype,
    comptime bind_fn: anytype,
) Error!OpenedHsaLib {
    var last_bind_err: ?Error = null;
    var last_bind_path: []const u8 = "";
    var last_bind_msg_buf: [512]u8 = @splat(0);
    var last_bind_msg_len: usize = 0;

    for (paths) |cand| {
        const img = open_fn(cand) catch continue;
        const rt = bind_fn(img) catch |err| {
            last_bind_err = err;
            last_bind_path = cand;
            const detail = lastError();
            last_bind_msg_len = @min(detail.len, last_bind_msg_buf.len);
            @memcpy(last_bind_msg_buf[0..last_bind_msg_len], detail[0..last_bind_msg_len]);
            close_fn(img);
            continue;
        };
        return .{ .image = img, .rt = rt };
    }
    if (last_bind_err) |err| {
        const detail = last_bind_msg_buf[0..last_bind_msg_len];
        if (detail.len > 0) {
            return fail(err, "{s} in {s} (install a newer ROCm/ROCr runtime)", .{ detail, last_bind_path });
        }
        return fail(err, "ROCr HSA runtime {s} failed to bind required symbols (install a newer ROCm/ROCr runtime)", .{last_bind_path});
    }
    return fail(Error.UnsupportedOperation, "ROCr HSA runtime (libhsa-runtime64.so.1) not found in standard system paths", .{});
}

pub fn openLiveRuntime() Error!OpenedHsaLib {
    if (comptime builtin.os.tag != .linux or @sizeOf(usize) != 8) {
        return fail(Error.UnsupportedOperation, "Direct ROCr HSA backend requires 64-bit Linux", .{});
    }
    return openLiveRuntimeFromOps(
        &DEFAULT_HSA_LIB_PATHS,
        plugin_boundary.open,
        plugin_boundary.closeUnused,
        bindRuntime,
    );
}

test "hsa_api: openLiveRuntimeFromOps keeps missing-symbol error when a ROCr library opened but could not bind" {
    const t = std.testing;
    const paths = [_][:0]const u8{ "/opt/rocm/lib/libhsa-runtime64.so.1", "/usr/lib/libhsa-runtime64.so.1" };
    const dummy_img: plugin_boundary.Image = .{ .handle = @ptrFromInt(0x1000) };

    // 1. No candidate opens -> UnsupportedOperation "not found in standard system paths".
    {
        clearError();
        const Ops = struct {
            fn open(_: [:0]const u8) error{NotFound}!plugin_boundary.Image {
                return error.NotFound;
            }
            fn close(_: plugin_boundary.Image) void {}
            fn bind(_: plugin_boundary.Image) Error!HsaRuntime {
                unreachable;
            }
        };
        try t.expectError(Error.UnsupportedOperation, openLiveRuntimeFromOps(&paths, Ops.open, Ops.close, Ops.bind));
        try t.expect(std.mem.indexOf(u8, lastError(), "not found in standard system paths") != null);
    }

    // 2. First candidate opens, misses a symbol, second fails to open -> preserves missing-symbol reason + path + next step.
    {
        clearError();
        const State = struct {
            var closed: usize = 0;
            fn open(path: [:0]const u8) error{NotFound}!plugin_boundary.Image {
                if (std.mem.eql(u8, path, "/opt/rocm/lib/libhsa-runtime64.so.1")) return dummy_img;
                return error.NotFound;
            }
            fn close(_: plugin_boundary.Image) void {
                closed += 1;
            }
            fn bind(_: plugin_boundary.Image) Error!HsaRuntime {
                return fail(Error.BackendUnavailable, "ROCr HSA missing symbol {s}", .{"hsa_amd_memory_pool_get_info"});
            }
        };
        State.closed = 0;
        try t.expectError(Error.BackendUnavailable, openLiveRuntimeFromOps(&paths, State.open, State.close, State.bind));
        try t.expectEqual(@as(usize, 1), State.closed);
        try t.expect(std.mem.indexOf(u8, lastError(), "ROCr HSA missing symbol hsa_amd_memory_pool_get_info") != null);
        try t.expect(std.mem.indexOf(u8, lastError(), "/opt/rocm/lib/libhsa-runtime64.so.1") != null);
        try t.expect(std.mem.indexOf(u8, lastError(), "install a newer ROCm/ROCr runtime") != null);
        try t.expect(std.mem.indexOf(u8, lastError(), "not found in standard system paths") == null);
    }

    // 3. First candidate misses a symbol, second candidate binds cleanly -> succeeds and closes first.
    {
        clearError();
        const good_img: plugin_boundary.Image = .{ .handle = @ptrFromInt(0x2000) };
        const State = struct {
            var closed: usize = 0;
            fn open(path: [:0]const u8) error{NotFound}!plugin_boundary.Image {
                if (std.mem.eql(u8, path, "/opt/rocm/lib/libhsa-runtime64.so.1")) return dummy_img;
                return good_img;
            }
            fn close(_: plugin_boundary.Image) void {
                closed += 1;
            }
            fn bind(img: plugin_boundary.Image) Error!HsaRuntime {
                if (@intFromPtr(img.handle.?) == 0x1000) {
                    return fail(Error.BackendUnavailable, "ROCr HSA missing symbol {s}", .{"hsa_init"});
                }
                return undefined;
            }
        };
        State.closed = 0;
        const opened = try openLiveRuntimeFromOps(&paths, State.open, State.close, State.bind);
        try t.expectEqual(@as(usize, 1), State.closed);
        try t.expectEqual(@as(usize, 0x2000), @intFromPtr(opened.image.handle.?));
    }
}
