//! CUDA Driver + NVRTC backend for 64-bit Linux/WSL. Device children hold
//! references to the primary context. Push/pop preserves the caller's context.
const std = @import("std");
const builtin = @import("builtin");
const math_mode = @import("math_mode");
const types = @import("../types.zig");
const device = @import("../device.zig");
const buffer = @import("../buffer.zig");
const encoder = @import("../encoder.zig");
const hal = @import("backend.zig");
const raw_enc = @import("raw_encoder_vtable");
const RawEncVt = raw_enc.Table(Error, hal.ReplayCmd, hal.ReplayBind, hal.ReplayPatchTensor);
const api = @import("cuda_api.zig");
const Completer = @import("completer.zig").Completer;
const hold_mod = @import("../lifecycle/hold.zig");
const Hold = hold_mod.Hold;
const HoldContext = hold_mod.HoldContext;
const check = api.check;
const Error = types.Error;
const H = *anyopaque;
const alloc = std.heap.c_allocator;
var test_graph_alloc: ?std.mem.Allocator = null;
inline fn graphAlloc() std.mem.Allocator {
    if (builtin.is_test) {
        if (test_graph_alloc) |a| return a;
    }
    return alloc;
}
const Ref = std.atomic.Value(usize);
const slots = types.MAX_METAL_BUFFERS;

fn as(comptime T: type, p: H) *T {
    return @ptrCast(@alignCast(p));
}
fn retain(p: anytype) void {
    _ = p.refs.fetchAdd(1, .monotonic);
}
fn release(p: anytype) void {
    if (p.refs.fetchSub(1, .acq_rel) == 1) {
        p.destroy();
        if (@TypeOf(p) == *CapturedGraph) {
            graphAlloc().destroy(p);
        } else {
            alloc.destroy(p);
        }
    }
}

const Device = struct {
    refs: Ref = .init(1),
    /// Null only for the fake driver of the tests.
    driver: ?H,
    cu: api.Driver,
    ordinal: c_int,
    ctx: H,
    major: u32,
    minor: u32,
    warp: u32,
    sm_count: u32,
    modules_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    /// The loaded cubin files, each referenced by its kernels only. Guarded by `modules_mu`.
    modules: std.ArrayList(*Module) = .empty,

    fn push(d: *Device) Error!void {
        try check(d.cu.cuCtxPushCurrent_v2(d.ctx), "cuCtxPushCurrent", error.BackendUnavailable);
    }
    fn pop(d: *Device) void {
        var prev: H = undefined;
        _ = d.cu.cuCtxPopCurrent_v2(&prev);
    }
    fn destroy(d: *Device) void {
        d.modules.deinit(alloc);
        _ = std.c.pthread_mutex_destroy(&d.modules_mu);
        _ = d.cu.cuDevicePrimaryCtxRelease_v2(d.ordinal);
        if (d.driver) |lib| api.close(lib);
    }
};

fn attribute(cu: *const api.Driver, ordinal: c_int, id: c_int) Error!u32 {
    var value: c_int = 0;
    try check(cu.cuDeviceGetAttribute(&value,id,ordinal),"cuDeviceGetAttribute",error.DeviceInfoFailed);
    return @intCast(value);
}
fn init(cfg: hal.BackendConfig, info: *hal.DeviceInfo) Error!H {
    try hal.validateBackendConfig(cfg);
    if (comptime builtin.is_test) {
        if (test_driver_installed) return FakeDriver.initBackend(info);
    }
    const lib = try api.open(&.{"libcuda.so.1"});
    errdefer api.close(lib);
    const cu = try api.bind(api.Driver,lib);
    var ordinal: c_int = undefined;
    try check(cu.cuInit(0),"cuInit",error.UnsupportedOperation);
    try check(cu.cuDeviceGet(&ordinal,0),"cuDeviceGet",error.UnsupportedOperation);
    var version: c_int = 0;
    var mem: usize = 0;
    const major = try attribute(&cu, ordinal, 75);
    const minor = try attribute(&cu, ordinal, 76);
    const sm_count = try attribute(&cu, ordinal, 16);
    try check(cu.cuDriverGetVersion(&version),"cuDriverGetVersion",error.DeviceInfoFailed);
    try check(cu.cuDeviceTotalMem_v2(&mem,ordinal),"cuDeviceTotalMem",error.DeviceInfoFailed);
    info.* = .{
        .backend = .cuda,
        .api_version = @intCast(@divTrunc(version,1000)*65536 + @divTrunc(@mod(version,1000),10)),
        .memory_size_bytes = mem,
        .max_threads_per_block = try attribute(&cu,ordinal,1),
        .shared_mem_per_block_bytes = try attribute(&cu,ordinal,8),
        .warp_size = try attribute(&cu,ordinal,10),
        .matrix_accel = if (major >= 7) .nvidia_wmma else .none,
        // Managed allocations are opt-in on discrete devices.
        .has_unified_memory = false,
    };
    try check(cu.cuDeviceGetName(&info.name_buf,info.name_buf.len,ordinal),"cuDeviceGetName",error.DeviceInfoFailed);
    info.name_len = std.mem.sliceTo(&info.name_buf,0).len;
    try check(cu.cuDeviceGetPCIBusId(&info.pci_bus_id_buf,info.pci_bus_id_buf.len,ordinal),"cuDeviceGetPCIBusId",error.DeviceInfoFailed);
    info.pci_bus_id_len = std.mem.sliceTo(&info.pci_bus_id_buf,0).len;
    const d = try alloc.create(Device);
    errdefer alloc.destroy(d);
    var ctx: H = undefined;
    try check(cu.cuDevicePrimaryCtxRetain(&ctx,ordinal),"cuDevicePrimaryCtxRetain",error.BackendUnavailable);
    d.* = .{.driver=lib,.cu=cu,.ctx=ctx,.ordinal=ordinal,.major=major,.minor=minor,.warp=info.warp_size,.sm_count=sm_count};
    return d;
}
fn deviceRelease(p: H) void { release(as(Device,p)); }

/// Maximum number of captured CUDA Graphs cached per stream before FIFO eviction.
/// Each cached graph retains every kernel and buffer it references until evicted or the stream
/// is released. Callers whose per-step arguments change should keep varying values in device
/// memory rather than changing inline bytes, which produces a new fingerprint and recaptures.
const max_cached_graphs: usize = 64;

/// Bumped whenever `setKernelLaunchAttrs` updates a kernel's cluster/PDL attributes,
/// invalidating any fast-path replay key computed under an older attribute snapshot.
var launch_attrs_epoch: std.atomic.Value(u64) = .init(1);

const FastReplayKey = struct {
    attrs_epoch: u64,
    lo: u64,
    hi: u64,
};

fn computeFastReplayKey(
    attrs_epoch: u64,
    cmds: []const hal.ReplayCmd,
    binds: []const hal.ReplayBind,
    bytes_pool: ?[*]const u8,
    bytes_pool_len: usize,
    patches: ?[*]const hal.ReplayPatchTensor,
    n_patches: u32,
) ?FastReplayKey {
    if (bytes_pool_len > 0 and bytes_pool == null) return null;
    if (n_patches > 0 and patches == null) return null;
    var h0 = std.hash.Wyhash.init(0x243f6a8885a308d3);
    var h1 = std.hash.Wyhash.init(0x13198a2e03707344);
    const meta = [_]u64{ attrs_epoch, cmds.len, binds.len, bytes_pool_len, n_patches };
    h0.update(std.mem.sliceAsBytes(&meta));
    h1.update(std.mem.sliceAsBytes(&meta));
    h0.update(std.mem.sliceAsBytes(cmds));
    h1.update(std.mem.sliceAsBytes(cmds));
    h0.update(std.mem.sliceAsBytes(binds));
    h1.update(std.mem.sliceAsBytes(binds));
    if (bytes_pool_len > 0) {
        const pool = bytes_pool.?[0..bytes_pool_len];
        h0.update(pool);
        h1.update(pool);
    }
    if (n_patches > 0) {
        for (patches.?[0..n_patches]) |pt| {
            const pmeta = [_]u64{
                if (pt.mtl_buf) |b| @intFromPtr(b) else 0,
                pt.byte_offset,
                pt.inline_len,
                @intFromBool(pt.inline_ptr != null),
            };
            h0.update(std.mem.sliceAsBytes(&pmeta));
            h1.update(std.mem.sliceAsBytes(&pmeta));
            if (pt.inline_ptr) |iptr| {
                const slice = iptr[0..pt.inline_len];
                h0.update(slice);
                h1.update(slice);
            }
        }
    }
    return .{ .attrs_epoch = attrs_epoch, .lo = h0.final(), .hi = h1.final() };
}

const CapturedGraph = struct {
    refs: Ref = .init(1),
    d: *Device,
    digest: Digest,
    fast_key: ?FastReplayKey = null,
    exec: H,
    kernels: []*Kernel,
    buffers: []*Buffer,

    fn destroy(g: *CapturedGraph) void {
        if (g.d.push()) |_| {
            _ = g.d.cu.cuGraphExecDestroy(g.exec);
            g.d.pop();
        } else |_| {}
        for (g.kernels) |k| release(k);
        for (g.buffers) |b| release(b);
        graphAlloc().free(g.kernels);
        graphAlloc().free(g.buffers);
        release(g.d);
    }
};

/// Maximum number of concurrent side streams supported during multi-stream CUDA Graph capture.
pub const MAX_GRAPH_LANES: u8 = 3;

/// Marks a contiguous range `[start_cmd, end_cmd)` in a baked `ReplayGraph` to execute on side
/// stream `lane` (`1..MAX_GRAPH_LANES`), forked from the main capture stream before
/// `fork_before_cmd` and joined back onto the main stream before `join_before_cmd`.
pub const GraphLaneSpan = struct {
    fork_before_cmd: u32,
    start_cmd: u32,
    end_cmd: u32,
    join_before_cmd: u32,
    lane: u8,
    /// If `extra_wait_after_cmd != maxInt(u32)`, main stream records an event immediately after
    /// `extra_wait_after_cmd` and this side lane waits on it immediately before `extra_wait_before_cmd`.
    extra_wait_after_cmd: u32 = std.math.maxInt(u32),
    extra_wait_before_cmd: u32 = std.math.maxInt(u32),
    /// Disable programmatic dependent launch on every command in `[start_cmd, end_cmd)`.
    disable_pdl: bool = false,
    /// Disable programmatic dependent launch on `start_cmd` (the first command after `cuStreamWaitEvent`).
    first_plain: bool = true,
    /// Ask the GPU to prefer this span over other work that is ready. A hint: it never changes the order of dependent work.
    high_priority: bool = false,
};

fn validateGraphLanes(lanes: []const GraphLaneSpan, n_cmds: usize) Error!void {
    for (lanes, 0..) |a, i| {
        if (a.lane < 1 or a.lane > MAX_GRAPH_LANES) return error.InvalidShape;
        if (a.start_cmd >= a.end_cmd) return error.InvalidShape;
        if (a.fork_before_cmd > a.start_cmd) return error.InvalidShape;
        if (a.end_cmd > a.join_before_cmd) return error.InvalidShape;
        if (a.join_before_cmd > n_cmds) return error.InvalidShape;
        const has_extra = a.extra_wait_after_cmd != std.math.maxInt(u32) or a.extra_wait_before_cmd != std.math.maxInt(u32);
        if (has_extra) {
            if (a.extra_wait_after_cmd >= a.start_cmd or a.extra_wait_after_cmd < a.fork_before_cmd) return error.InvalidShape;
            if (a.extra_wait_before_cmd < a.start_cmd or a.extra_wait_before_cmd >= a.end_cmd) return error.InvalidShape;
            // `extra_wait_after_cmd` records on the main capture stream immediately after that command;
            // refuse if any lane span claims that command index.
            for (lanes) |b| {
                if (a.extra_wait_after_cmd >= b.start_cmd and a.extra_wait_after_cmd < b.end_cmd) {
                    return error.InvalidShape;
                }
            }
        }
        for (lanes[i + 1 ..]) |b| {
            // No two spans may claim the same command index.
            if (a.start_cmd < b.end_cmd and b.start_cmd < a.end_cmd) return error.InvalidShape;
            // Spans sharing a lane must be non-overlapping in [fork_before_cmd, join_before_cmd).
            if (a.lane == b.lane and a.fork_before_cmd < b.join_before_cmd and b.fork_before_cmd < a.join_before_cmd) {
                return error.InvalidShape;
            }
        }
    }
}

/// Attaches multi-stream fork/join spans to the next `ReplayGraph` capture on `stream`.
/// Consumed and cleared automatically by the next `encReplayBatch` call on `stream`. Later replays of the
/// same commands without spans launch the graph that has them, so a caller attaches them only once.
/// Passing an empty slice clears any previously staged spans.
pub fn setNextReplayGraphLanes(stream: device.Stream, lanes: []const GraphLaneSpan) Error!void {
    try requireCuda(stream.vt, "setNextReplayGraphLanes");
    try validateGraphLanes(lanes, std.math.maxInt(u32));
    const s = as(Stream, stream.raw);
    const owned: []GraphLaneSpan = if (lanes.len > 0)
        alloc.dupe(GraphLaneSpan, lanes) catch return error.OutOfMemory
    else
        &.{};
    _ = std.c.pthread_mutex_lock(&s.graphs_mu);
    const prev = s.next_lanes;
    s.next_lanes = owned;
    _ = std.c.pthread_mutex_unlock(&s.graphs_mu);
    if (prev.len > 0) alloc.free(prev);
}

const Stream = struct {
    refs: Ref = .init(1),
    d: *Device,
    raw: H,
    /// CUDA forbids driver calls inside `cuLaunchHostFunc` callbacks, and the completion handler
    /// releases GPU buffers, so the handler runs here and not in a CUDA callback.
    completer: *Completer,
    /// Held by an open `Submission`.
    submit_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    graphs_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    capture_stream: ?H = null,
    capture_side_streams: [MAX_GRAPH_LANES]?H = @splat(null),
    /// The same lanes for spans with `high_priority`.
    capture_priority_streams: [MAX_GRAPH_LANES]?H = @splat(null),
    capture_fork_ev: ?H = null,
    capture_extra_evs: [MAX_GRAPH_LANES]?H = @splat(null),
    capture_join_evs: [MAX_GRAPH_LANES]?H = @splat(null),
    next_lanes: []GraphLaneSpan = &.{},
    graphs: std.ArrayList(*CapturedGraph) = .empty,
    fn sideStream(s: *Stream, span: GraphLaneSpan) *?H {
        const streams = if (span.high_priority) &s.capture_priority_streams else &s.capture_side_streams;
        return &streams[span.lane - 1];
    }
    /// Waits until no other thread puts work on the stream. The caller ends the submission.
    fn submit(s: *Stream) Submission {
        _ = std.c.pthread_mutex_lock(&s.submit_mu);
        return .{ .s = s };
    }
    /// Waits for the GPU, so never call it with an open `Submission`: that would block every commit on the stream.
    /// Only a commit that failed part way waits with its `Submission` open, in `Command.waitGpu`.
    fn sync(s: *Stream) Error!void {
        try check(s.d.cu.cuStreamSynchronize(s.raw),"cuStreamSynchronize",error.CommandBufferExecutionFailed);
    }
    /// `sync` for a caller that has not pushed the context.
    fn syncFromOutside(s: *Stream) Error!void {
        try s.d.push();
        defer s.d.pop();
        try s.sync();
    }
    fn destroy(s: *Stream) void {
        defer release(s.d);
        // The queue is empty here: every queued command holds a reference to the stream.
        s.completer.stop();
        s.completer.unref();
        if (s.next_lanes.len > 0) alloc.free(s.next_lanes);
        for (s.graphs.items) |g| release(g);
        s.graphs.deinit(graphAlloc());
        _ = std.c.pthread_mutex_destroy(&s.graphs_mu);
        _ = std.c.pthread_mutex_destroy(&s.submit_mu);
        s.d.push() catch return;
        defer s.d.pop();
        if (s.capture_fork_ev) |ev| _ = s.d.cu.cuEventDestroy_v2(ev);
        for (s.capture_extra_evs) |ev_opt| {
            if (ev_opt) |ev| _ = s.d.cu.cuEventDestroy_v2(ev);
        }
        for (s.capture_join_evs) |ev_opt| {
            if (ev_opt) |ev| _ = s.d.cu.cuEventDestroy_v2(ev);
        }
        for (s.capture_side_streams ++ s.capture_priority_streams) |st_opt| {
            if (st_opt) |st| _ = s.d.cu.cuStreamDestroy_v2(st);
        }
        if (s.capture_stream) |cap| _ = s.d.cu.cuStreamDestroy_v2(cap);
        _ = s.d.cu.cuStreamDestroy_v2(s.raw);
    }
};
/// The only way to put work on a compute stream (zigcheck row CU-1). The driver orders single calls, so the lock keeps
/// the calls of one command together, and in the order of the completion queue. The caller has pushed the context.
const Submission = struct {
    s: *Stream,

    fn end(sub: Submission) void {
        _ = std.c.pthread_mutex_unlock(&sub.s.submit_mu);
    }
    /// The next three do not hold the buffer, so only `StreamWork` and the copies that wait may call them (zigcheck row CU-2).
    fn enqueueCopyIn(sub: Submission, addr: u64, src: []const u8) Error!void {
        try check(sub.s.d.cu.cuMemcpyHtoDAsync_v2(addr, src.ptr, src.len, sub.s.raw), "cuMemcpyHtoDAsync", error.CommandBufferCommitFailed);
    }
    fn enqueueCopyOut(sub: Submission, dst: []u8, addr: u64) Error!void {
        try check(sub.s.d.cu.cuMemcpyDtoHAsync_v2(dst.ptr, addr, dst.len, sub.s.raw), "cuMemcpyDtoHAsync", error.CommandBufferCommitFailed);
    }
    fn enqueueFill(sub: Submission, addr: u64, value: u8, bytes: usize) Error!void {
        try check(sub.s.d.cu.cuMemsetD8Async(addr, value, bytes, sub.s.raw), "cuMemsetD8Async", error.CommandBufferCommitFailed);
    }
    fn record(sub: Submission, event: H, failed: Error) Error!void {
        try check(sub.s.d.cu.cuEventRecord(event, sub.s.raw), "cuEventRecord", failed);
    }
    fn wait(sub: Submission, event: H) Error!void {
        try check(sub.s.d.cu.cuStreamWaitEvent(sub.s.raw, event, 0), "cuStreamWaitEvent", error.CommandBufferExecutionFailed);
    }
    fn launch(sub: Submission, item: *const Launch, failed: Error) Error!void {
        try launchOne(&sub.s.d.cu, sub.s.raw, item, failed);
    }
    fn launchGraph(sub: Submission, exec: H, failed: Error) Error!void {
        try check(sub.s.d.cu.cuGraphLaunch(exec, sub.s.raw), "cuGraphLaunch", failed);
    }
};
fn streamCreate(p: H) Error!H {
    const d = as(Device,p);
    try d.push();
    defer d.pop();
    const s = try alloc.create(Stream);
    errdefer alloc.destroy(s);
    var raw: H = undefined;
    try check(d.cu.cuStreamCreate(&raw,1),"cuStreamCreate",error.QueueCreateFailed);
    errdefer _ = d.cu.cuStreamDestroy_v2(raw);
    const completer = Completer.start() catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.ThreadStartFailed => return api.fail(error.QueueCreateFailed,"cannot start the CUDA completion thread",.{}),
    };
    retain(d);
    s.* = .{.d=d,.raw=raw,.completer=completer};
    if (comptime builtin.is_test) {
        if (d.driver == null) as(FakeDriver.FakeStream,raw).lock = &s.submit_mu;
    }
    return s;
}
fn streamRelease(p: H) void { release(as(Stream,p)); }

const Buffer = struct {
    refs: Ref = .init(1),
    d: *Device,
    addr: u64,
    len: usize,
    from: union(enum) {
        /// `cuMemAlloc` or `cuMemAllocManaged`.
        device,
        /// `cuMemHostAlloc`.
        pinned: H,
        /// Memory of the caller, who keeps it mapped until the buffer is gone.
        registered: H,
    } = .device,
    fn destroy(b: *Buffer) void {
        defer release(b.d);
        b.d.push() catch return;
        defer b.d.pop();
        _ = switch (b.from) {
            .device => b.d.cu.cuMemFree_v2(b.addr),
            .pinned => |host| b.d.cu.cuMemFreeHost(host),
            .registered => |host| b.d.cu.cuMemHostUnregister(host),
        };
    }
    fn range(b: *Buffer,s: *Stream,off: usize,len: usize) Error!u64 {
        if (s.d != b.d or off > b.len or len > b.len-off) return error.InvalidShape;
        return b.addr+off;
    }
};
fn bufferAlloc(p: H,len: usize,domain: hal.MemoryDomain) Error!hal.RawBuffer {
    if (len == 0) return error.InvalidShape;
    const d = as(Device,p);
    try d.push();
    defer d.pop();
    const b = try alloc.create(Buffer);
    errdefer alloc.destroy(b);
    var addr: u64 = 0;
    var pinned: ?H = null;
    switch (domain) {
        .device_local => try check(d.cu.cuMemAlloc_v2(&addr,len),"cuMemAlloc",error.BufferAllocFailed),
        .unified_shared => try check(d.cu.cuMemAllocManaged(&addr,len,1),"cuMemAllocManaged",error.BufferAllocFailed),
        .host_pinned => {
            try check(d.cu.cuMemHostAlloc(&pinned,len,host_device_map),"cuMemHostAlloc",error.BufferAllocFailed);
            errdefer _ = d.cu.cuMemFreeHost(pinned.?);
            try check(d.cu.cuMemHostGetDevicePointer_v2(&addr,pinned.?,0),"cuMemHostGetDevicePointer",error.BufferAllocFailed);
        },
    }
    retain(d);
    b.* = .{.d=d,.addr=addr,.len=len,.from=if (pinned) |host| .{.pinned=host} else .device};
    return .{.raw=b,.len=len,.domain=domain,.host_ptr=switch (domain) {
        .unified_shared => @ptrFromInt(addr),
        .host_pinned => @ptrCast(pinned.?),
        .device_local => null,
    }};
}
// CU_MEMHOSTALLOC_DEVICEMAP and CU_MEMHOSTREGISTER_DEVICEMAP.
const host_device_map = 2;
/// Pins memory of the caller and maps it for the GPU, without a copy. On a discrete GPU every access
/// crosses PCIe. CUDA refuses a range that overlaps memory which is pinned already,
/// and on an RTX 5090 a read-only mapping: map a file private and writable instead.
fn wrapHost(p: H,ptr: H,len: usize) Error!H {
    if (len == 0) return error.InvalidShape;
    const d = as(Device,p);
    try d.push();
    defer d.pop();
    const b = try alloc.create(Buffer);
    errdefer alloc.destroy(b);
    try check(d.cu.cuMemHostRegister_v2(ptr,len,host_device_map),"cuMemHostRegister",error.BufferWrapFailed);
    errdefer _ = d.cu.cuMemHostUnregister(ptr);
    var addr: u64 = 0;
    try check(d.cu.cuMemHostGetDevicePointer_v2(&addr,ptr,0),"cuMemHostGetDevicePointer",error.BufferWrapFailed);
    retain(d);
    b.* = .{.d=d,.addr=addr,.len=len,.from=.{.registered=ptr}};
    return b;
}
fn bufferRetain(p: H) ?H { retain(as(Buffer,p)); return p; }
fn bufferRelease(p: H) void { release(as(Buffer,p)); }
fn requireCuda(vt: *const hal.VTable, comptime op: []const u8) Error!void {
    if (vt.kind != .cuda) return api.fail(error.UnsupportedOperation, "{s} requires a CUDA backend handle", .{op});
}

fn tensorMapElementBytes(data_type: c_int) ?u64 {
    return switch (data_type) {
        api.CU_TENSOR_MAP_DATA_TYPE_UINT8 => 1,
        api.CU_TENSOR_MAP_DATA_TYPE_UINT16,
        api.CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
        api.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        => 2,
        api.CU_TENSOR_MAP_DATA_TYPE_UINT32,
        api.CU_TENSOR_MAP_DATA_TYPE_INT32,
        api.CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
        api.CU_TENSOR_MAP_DATA_TYPE_FLOAT32_FTZ,
        api.CU_TENSOR_MAP_DATA_TYPE_TFLOAT32,
        api.CU_TENSOR_MAP_DATA_TYPE_TFLOAT32_FTZ,
        => 4,
        api.CU_TENSOR_MAP_DATA_TYPE_UINT64,
        api.CU_TENSOR_MAP_DATA_TYPE_INT64,
        api.CU_TENSOR_MAP_DATA_TYPE_FLOAT64,
        => 8,
        else => null,
    };
}

/// Live free and total VRAM reported by `cuMemGetInfo_v2` on the active CUDA device context.
pub const MemInfo = struct {
    free_bytes: usize,
    total_bytes: usize,
};

/// Queries live free and total GPU VRAM (`cuMemGetInfo_v2`) for a CUDA device.
pub fn memGetInfo(dev: device.Device) Error!MemInfo {
    try requireCuda(dev.vt, "memGetInfo");
    const d = as(Device, dev.raw);
    try d.push();
    defer d.pop();
    var free_b: usize = 0;
    var total_b: usize = 0;
    try check(d.cu.cuMemGetInfo_v2(&free_b, &total_b), "cuMemGetInfo_v2", error.DeviceInfoFailed);
    return .{ .free_bytes = free_b, .total_bytes = total_b };
}

/// CUDA compute capability (`major.minor`) reported by the opened CUDA device.
pub const ComputeCap = struct {
    major: u32,
    minor: u32,
};

/// Returns the compute capability (`major.minor`) of an opened CUDA device without reopening `libcuda`.
pub fn computeCap(dev: device.Device) Error!ComputeCap {
    try requireCuda(dev.vt, "computeCap");
    const d = as(Device, dev.raw);
    return .{ .major = d.major, .minor = d.minor };
}

/// Returns the hardware SM count (`CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT`) of an opened CUDA device.
pub fn smCount(dev: device.Device) Error!u32 {
    try requireCuda(dev.vt, "smCount");
    const d = as(Device, dev.raw);
    return d.sm_count;
}

/// Single fills and copies on a stream, without a command buffer. It holds every buffer that it writes until `wait` or
/// `deinit` proves that the GPU is done (#2488). Until then no pool hands such a buffer out again, and a check for its
/// reuse returns `error.Busy`. A buffer without a hold is the duty of the caller. Only one thread may use it at a time.
pub const StreamWork = struct {
    stream: *Stream,
    holds: hold_mod.HoldList = .{},

    pub fn init(stream: device.Stream) Error!StreamWork {
        try requireCuda(stream.vt, "StreamWork.init");
        const s = as(Stream, stream.raw);
        retain(s);
        return .{ .stream = s };
    }

    pub fn fill(self: *StreamWork, dst: buffer.Buffer, dst_offset: usize, value: u8, bytes: usize) Error!void {
        const addr = try self.reserve(dst, dst_offset, bytes);
        if (bytes == 0) return;
        const s = self.stream;
        try s.d.push();
        defer s.d.pop();
        const sub = s.submit();
        defer sub.end();
        try sub.enqueueFill(addr, value, bytes);
    }

    /// Keep `src` valid until the GPU is done. Pass pinned memory: the driver may block on other memory, and every
    /// commit on the stream waits meanwhile.
    pub fn copyIn(self: *StreamWork, dst: buffer.Buffer, dst_offset: usize, src: []const u8) Error!void {
        const addr = try self.reserve(dst, dst_offset, src.len);
        if (src.len == 0) return;
        const s = self.stream;
        try s.d.push();
        defer s.d.pop();
        const sub = s.submit();
        defer sub.end();
        try sub.enqueueCopyIn(addr, src);
    }

    /// Waits for all work on the stream, then gives the buffers back. After an error they stay held for ever, and their
    /// context is lost.
    pub fn wait(self: *StreamWork) Error!void {
        self.stream.syncFromOutside() catch |err| {
            if (self.holds.len > 0) {
                const hc = self.holds.inline_items[0].ctx;
                self.holds.promoteAllOpenToGpu();
                self.holds.markAllFaulted(hc);
            }
            return err;
        };
        self.holds.releaseAllOpen();
    }

    /// Waits like `wait`. An error shows in the lost context.
    pub fn deinit(self: *StreamWork) void {
        self.wait() catch {};
        release(self.stream);
    }

    fn reserve(self: *StreamWork, dst: buffer.Buffer, offset: usize, bytes: usize) Error!u64 {
        try requireCuda(dst.vt, "StreamWork");
        const addr = try as(Buffer, dst.raw).range(self.stream, offset, bytes);
        if (bytes > 0) {
            if (dst.ownerHold()) |h| try self.holds.appendOpen(h);
        }
        return addr;
    }
};

/// Synchronize the host thread until all work enqueued on `stream` completes.
pub fn streamSynchronize(stream: device.Stream) Error!void {
    try requireCuda(stream.vt, "streamSynchronize");
    try as(Stream, stream.raw).syncFromOutside();
}

/// Owned RAII handle for a host memory range page-locked via `cuMemHostRegister_v2` (flags = 0)
/// so `StreamWork.copyIn` reads directly via the hardware DMA engine without a staging copy.
/// Retains the parent CUDA device and unregisters automatically in `deinit`.
pub const HostRegistration = struct {
    dev: *Device,
    ptr: *anyopaque,

    pub fn init(dev: device.Device, ptr: *anyopaque, byte_len: usize) Error!HostRegistration {
        try requireCuda(dev.vt, "HostRegistration.init");
        if (byte_len == 0) return error.InvalidShape;
        const d = as(Device, dev.raw);
        try d.push();
        defer d.pop();
        try check(d.cu.cuMemHostRegister_v2(ptr, byte_len, 0), "cuMemHostRegister_v2", error.BufferWrapFailed);
        retain(d);
        return .{ .dev = d, .ptr = ptr };
    }

    pub fn deinit(self: *HostRegistration) void {
        defer release(self.dev);
        self.dev.push() catch return;
        defer self.dev.pop();
        _ = self.dev.cu.cuMemHostUnregister(self.ptr);
    }
};

/// Lightweight RAII wrapper around a hardware `CUevent` (`CU_EVENT_DISABLE_TIMING`) for
/// cross-stream DMA-to-compute dependencies (`cuEventRecord` / `cuStreamWaitEvent`) and
/// zero-allocation host fence waits.
pub const GpuEvent = struct {
    dev: *Device,
    raw: H,

    const CU_EVENT_DISABLE_TIMING: u32 = 2;
    const CUDA_ERROR_NOT_READY: c_int = 600;

    pub fn init(dev: device.Device) Error!GpuEvent {
        try requireCuda(dev.vt, "GpuEvent.init");
        const d = as(Device, dev.raw);
        try d.push();
        defer d.pop();
        var ev: H = undefined;
        try check(d.cu.cuEventCreate(&ev, CU_EVENT_DISABLE_TIMING), "cuEventCreate", error.SharedEventCreateFailed);
        retain(d);
        return .{ .dev = d, .raw = ev };
    }

    pub fn deinit(self: *GpuEvent) void {
        defer release(self.dev);
        self.dev.push() catch return;
        defer self.dev.pop();
        _ = self.dev.cu.cuEventDestroy_v2(self.raw);
    }

    pub fn record(self: *const GpuEvent, stream: device.Stream) Error!void {
        try requireCuda(stream.vt, "GpuEvent.record");
        const s = as(Stream, stream.raw);
        if (s.d != self.dev) return error.InvalidShape;
        try self.dev.push();
        defer self.dev.pop();
        const sub = s.submit();
        defer sub.end();
        try sub.record(self.raw, error.CommandBufferExecutionFailed);
    }

    pub fn waitOnStream(self: *const GpuEvent, stream: device.Stream) Error!void {
        try requireCuda(stream.vt, "GpuEvent.waitOnStream");
        const s = as(Stream, stream.raw);
        if (s.d != self.dev) return error.InvalidShape;
        try self.dev.push();
        defer self.dev.pop();
        const sub = s.submit();
        defer sub.end();
        try sub.wait(self.raw);
    }

    pub fn synchronize(self: *const GpuEvent) Error!void {
        try self.dev.push();
        defer self.dev.pop();
        try check(self.dev.cu.cuEventSynchronize(self.raw), "cuEventSynchronize", error.CommandBufferExecutionFailed);
    }

    pub fn isComplete(self: *const GpuEvent) Error!bool {
        try self.dev.push();
        defer self.dev.pop();
        const st = self.dev.cu.cuEventQuery(self.raw);
        if (st == 0) return true;
        if (st == CUDA_ERROR_NOT_READY) return false;
        try check(st, "cuEventQuery", error.CommandBufferExecutionFailed);
        unreachable;
    }
};

/// A captured graph that its owner launches many times without a command buffer. A launch ends in an event of the
/// owner and never wakes the completion thread, so nothing but that event reports its end or a GPU error.
/// Every launch uses the same addresses. So everything that the command buffer holds stays reserved from `init` until
/// `deinit` proves that the GPU is done: no pool hands it out again, and a wait for its reuse lasts that long.
/// As with a commit, a buffer that was bound without a hold is the duty of the caller.
pub const PinnedGraph = struct {
    stream: *Stream,
    graph: *CapturedGraph,
    holds: hold_mod.PinnedHolds,
    launched: bool = false,

    /// Takes the graph that `ReplayGraph.replay` encoded into `enc`, as its only work. Call it before `enc.end()`.
    /// The command buffer of `enc` may be committed or released afterwards.
    pub fn init(enc: *const encoder.Encoder) Error!PinnedGraph {
        try requireCuda(enc.vt, "PinnedGraph.init");
        const c = as(Command, enc.raw orelse return error.UnsupportedOperation);
        if (c.failure) |err| return err;
        if (c.work.items.len != 1) return error.InvalidShape;
        const graph = switch (c.work.items[0]) {
            .graph => |g| g,
            .launch => return error.InvalidShape,
        };
        const holds = try enc.pinHolds();
        retain(c.stream);
        retain(graph);
        return .{ .stream = c.stream, .graph = graph, .holds = holds };
    }

    /// After an error `done` may still show an earlier launch, so do not wait for it.
    pub fn launch(self: *PinnedGraph, done: *const GpuEvent) Error!void {
        const s = self.stream;
        if (done.dev != s.d) return error.InvalidShape;
        try s.d.push();
        defer s.d.pop();
        const sub = s.submit();
        defer sub.end();
        self.launched = true;
        try sub.launchGraph(self.graph.exec, error.CommandBufferCommitFailed);
        try sub.record(done.raw, error.CommandBufferCommitFailed);
    }

    /// Waits for the stream after a launch. Without proof that the GPU is done, the graph is never freed and its
    /// buffers stay reserved.
    pub fn deinit(self: *PinnedGraph) void {
        if (!self.launched or self.streamIsDone()) {
            release(self.graph);
            self.holds.release();
        } else {
            self.holds.abandon();
        }
        release(self.stream);
    }

    fn streamIsDone(self: *const PinnedGraph) bool {
        self.stream.syncFromOutside() catch return false;
        return true;
    }
};

/// Returns the 64-bit CUDA device address of a buffer allocated or wrapped by this backend.
/// Refuses handles from non-CUDA backends. Used by CUDA executors that embed device pointers
/// inside by-value kernel parameter structs.
pub fn bufferDeviceAddress(buf: buffer.Buffer) Error!u64 {
    try requireCuda(buf.vt, "bufferDeviceAddress");
    return as(Buffer, buf.raw).addr;
}

pub const TensorMap = api.TensorMap;
pub const CU_TENSOR_MAP_DATA_TYPE_UINT8 = api.CU_TENSOR_MAP_DATA_TYPE_UINT8;
pub const CU_TENSOR_MAP_DATA_TYPE_FLOAT16 = api.CU_TENSOR_MAP_DATA_TYPE_FLOAT16;
pub const CU_TENSOR_MAP_DATA_TYPE_FLOAT32 = api.CU_TENSOR_MAP_DATA_TYPE_FLOAT32;
pub const CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 = api.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
pub const CU_TENSOR_MAP_SWIZZLE_NONE = api.CU_TENSOR_MAP_SWIZZLE_NONE;
pub const CU_TENSOR_MAP_SWIZZLE_32B = api.CU_TENSOR_MAP_SWIZZLE_32B;
pub const CU_TENSOR_MAP_SWIZZLE_64B = api.CU_TENSOR_MAP_SWIZZLE_64B;
pub const CU_TENSOR_MAP_SWIZZLE_128B = api.CU_TENSOR_MAP_SWIZZLE_128B;
pub const CU_TENSOR_MAP_L2_PROMOTION_NONE = api.CU_TENSOR_MAP_L2_PROMOTION_NONE;
pub const CU_TENSOR_MAP_L2_PROMOTION_L2_256B = api.CU_TENSOR_MAP_L2_PROMOTION_L2_256B;

/// Encodes a 2D Hopper/Blackwell TMA tensor map (`cuTensorMapEncodeTiled`) for a row-major
/// `[rows][cols]` matrix at `byte_offset` inside `buf` with `row_stride_bytes` between rows
/// and box `[box_rows][box_cols]`. Refuses non-CUDA handles, cross-device buffers, unknown
/// data types, and out-of-bounds spans before invoking the driver.
pub fn encodeTensorMap2D(
    dev: device.Device,
    data_type: c_int,
    buf: buffer.Buffer,
    byte_offset: usize,
    cols: u64,
    rows: u64,
    row_stride_bytes: u64,
    box_cols: u32,
    box_rows: u32,
) Error!TensorMap {
    return encodeTensorMap2DEx(
        dev,
        data_type,
        buf,
        byte_offset,
        cols,
        rows,
        row_stride_bytes,
        box_cols,
        box_rows,
        api.CU_TENSOR_MAP_SWIZZLE_NONE,
        api.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
    );
}

/// Encodes a 2D TMA tensor map with explicit swizzle (`CU_TENSOR_MAP_SWIZZLE_*`) and L2 promotion,
/// checking CUDA backend ownership, device match, data type, stride, and buffer bounds.
pub fn encodeTensorMap2DEx(
    dev: device.Device,
    data_type: c_int,
    buf: buffer.Buffer,
    byte_offset: usize,
    cols: u64,
    rows: u64,
    row_stride_bytes: u64,
    box_cols: u32,
    box_rows: u32,
    swizzle: c_int,
    l2_promotion: c_int,
) Error!TensorMap {
    try requireCuda(dev.vt, "encodeTensorMap2DEx");
    try requireCuda(buf.vt, "encodeTensorMap2DEx");
    const d = as(Device, dev.raw);
    const b = as(Buffer, buf.raw);
    if (b.d != d) return api.fail(error.InvalidShape, "encodeTensorMap2DEx: buffer belongs to a different CUDA device", .{});
    const elem_bytes = tensorMapElementBytes(data_type) orelse return error.InvalidShape;
    if (cols == 0 or rows == 0 or box_cols == 0 or box_rows == 0) return error.InvalidShape;
    const row_bytes = std.math.mul(u64, cols, elem_bytes) catch return error.InvalidShape;
    if (row_stride_bytes < row_bytes) return error.InvalidShape;
    const span_rows = std.math.mul(u64, rows - 1, row_stride_bytes) catch return error.InvalidShape;
    const total_bytes = std.math.add(u64, span_rows, row_bytes) catch return error.InvalidShape;
    const end_bytes = std.math.add(u64, @as(u64, byte_offset), total_bytes) catch return error.InvalidShape;
    if (end_bytes > b.len) return error.InvalidShape;
    const base_addr = std.math.add(u64, b.addr, @as(u64, byte_offset)) catch return error.InvalidShape;
    if (base_addr == 0) return error.InvalidShape;
    try d.push();
    defer d.pop();
    var map: TensorMap = .{};
    const dims: [2]u64 = .{ cols, rows };
    const strides: [1]u64 = .{row_stride_bytes};
    const box: [2]u32 = .{ box_cols, box_rows };
    const elem_strides: [2]u32 = .{ 1, 1 };
    try check(
        d.cu.cuTensorMapEncodeTiled(
            &map,
            data_type,
            2,
            base_addr,
            &dims,
            &strides,
            &box,
            &elem_strides,
            api.CU_TENSOR_MAP_INTERLEAVE_NONE,
            swizzle,
            l2_promotion,
            api.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        ),
        "cuTensorMapEncodeTiled",
        error.InvalidShape,
    );
    return map;
}
fn copyH2D(p: H, dst: H, _: ?[*]u8, dst_len: usize, off: usize, src: []const u8) Error!void {
    if (off > dst_len or src.len > dst_len - off) return Error.InvalidShape;
    const s = as(Stream,p);
    const addr = try as(Buffer,dst).range(s,off,src.len);
    if (src.len == 0) return;
    try s.d.push();
    defer s.d.pop();
    const enqueued = blk: {
        const sub = s.submit();
        defer sub.end();
        break :blk sub.enqueueCopyIn(addr,src);
    };
    // Also after a refused copy: only the wait proves that no part of it runs.
    try s.sync();
    return enqueued;
}
fn copyD2H(p: H, dst: []u8, src: H, _: ?[*]const u8, src_len: usize, off: usize) Error!void {
    if (off > src_len or dst.len > src_len - off) return Error.InvalidShape;
    const s = as(Stream,p);
    const addr = try as(Buffer,src).range(s,off,dst.len);
    if (dst.len == 0) return;
    try s.d.push();
    defer s.d.pop();
    const enqueued = blk: {
        const sub = s.submit();
        defer sub.end();
        break :blk sub.enqueueCopyOut(dst,addr);
    };
    try s.sync();
    return enqueued;
}

const Digest = [std.crypto.hash.sha2.Sha256.digest_length]u8;
/// One loaded image. The kernels of one cubin share it.
const Module = struct {
    d: *Device,
    raw: H,
    /// Set for a cubin, which is listed in `Device.modules`.
    digest: ?Digest = null,
    /// Guarded by `Device.modules_mu`.
    users: u32 = 1,

    /// The caller has pushed the context.
    fn load(d: *Device, image: [*]const u8) Error!*Module {
        const m = try alloc.create(Module);
        errdefer alloc.destroy(m);
        var raw: H = undefined;
        try check(d.cu.cuModuleLoadData(&raw, image), "cuModuleLoadData", error.PipelineCompileFailed);
        m.* = .{ .d = d, .raw = raw };
        return m;
    }
    fn shared(d: *Device, cubin: []const u8) Error!*Module {
        var digest: Digest = undefined;
        std.crypto.hash.sha2.Sha256.hash(cubin, &digest, .{});
        _ = std.c.pthread_mutex_lock(&d.modules_mu);
        defer _ = std.c.pthread_mutex_unlock(&d.modules_mu);
        for (d.modules.items) |m| {
            if (std.mem.eql(u8, &m.digest.?, &digest)) {
                m.users += 1;
                return m;
            }
        }
        try d.modules.ensureUnusedCapacity(alloc, 1);
        const m = try load(d, cubin.ptr);
        m.digest = digest;
        d.modules.appendAssumeCapacity(m);
        return m;
    }
    /// The caller has pushed the context.
    fn drop(m: *Module) void {
        const d = m.d;
        _ = std.c.pthread_mutex_lock(&d.modules_mu);
        defer _ = std.c.pthread_mutex_unlock(&d.modules_mu);
        m.users -= 1;
        if (m.users != 0) return;
        if (m.digest != null) {
            const i = std.mem.indexOfScalar(*Module, d.modules.items, m).?;
            _ = d.modules.swapRemove(i);
        }
        _ = d.cu.cuModuleUnload(m.raw);
        alloc.destroy(m);
    }
};

/// The driver takes an image without its length. Refuse one whose tables, segments or sections
/// end past the buffer, so that a truncated file cannot make the driver read other memory.
/// Core cannot import `packages/quickpack`, so this keeps a minimal bounds-only ELF64 check here
/// rather than depending on quickpack's full inspector.
fn checkCubin(image: []const u8) Error!void {
    const bad = error.PipelineCompileFailed;
    if (image.len < @sizeOf(api.Elf64Header) or !std.mem.eql(u8, image[0..4], "\x7fELF"))
        return api.fail(bad, "not a cubin: no ELF header", .{});
    const h = std.mem.bytesToValue(api.Elf64Header, image[0..@sizeOf(api.Elf64Header)]);
    if (image[api.elf_ei_class] != api.elf_class_64 or image[api.elf_ei_data] != api.elf_data_2lsb or h.e_machine != api.elf_machine_cuda)
        return api.fail(bad, "not a cubin: the ELF file is not for a CUDA GPU", .{});
    if ((h.e_shnum == 0 and h.e_shoff != 0) or
        (h.e_shnum != 0 and h.e_shentsize != @sizeOf(api.Elf64SectionHeader)) or
        !inside(image, h.e_shoff, @as(u64, h.e_shnum) * h.e_shentsize) or
        (h.e_phnum != 0 and h.e_phentsize != @sizeOf(api.Elf64ProgramHeader)) or
        !inside(image, h.e_phoff, @as(u64, h.e_phnum) * h.e_phentsize))
        return api.fail(bad, "truncated cubin: a table ends past the file", .{});
    for (0..h.e_phnum) |i| {
        const at: usize = @intCast(h.e_phoff + i * h.e_phentsize);
        const ph = std.mem.bytesToValue(api.Elf64ProgramHeader, image[at..][0..@sizeOf(api.Elf64ProgramHeader)]);
        if (!inside(image, ph.p_offset, ph.p_filesz))
            return api.fail(bad, "truncated cubin: segment {d} ends past the file", .{i});
    }
    for (0..h.e_shnum) |i| {
        const at: usize = @intCast(h.e_shoff + i * h.e_shentsize);
        const sh = std.mem.bytesToValue(api.Elf64SectionHeader, image[at..][0..@sizeOf(api.Elf64SectionHeader)]);
        if (sh.sh_type != api.elf_sht_nobits and !inside(image, sh.sh_offset, sh.sh_size))
            return api.fail(bad, "truncated cubin: section {d} ends past the file", .{i});
    }
}
fn inside(image: []const u8, off: u64, len: u64) bool {
    return off <= image.len and len <= image.len - off;
}

/// Optional CUDA launch attributes attached to a compiled kernel (thread-block clusters and
/// Hopper/Blackwell programmatic dependent launch). Kept inside `cuda.zig` so the shared HAL
/// VTable does not change.
pub const LaunchAttrs = struct {
    /// Zero means no cluster launch. Non-zero requires all three axes >= 1 and grid % cluster == 0.
    cluster_dim: [3]u32 = .{ 0, 0, 0 },
    /// Sets `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION = 1` via `cuLaunchKernelEx`.
    /// Because dependent kernels may begin executing before the prior kernel finishes, any kernel
    /// launched with this flag MUST execute `griddepcontrol.wait` before reading outputs of the
    /// preceding kernel.
    programmatic_dependent_launch: bool = false,
};

const default_dynamic_shared_limit: u32 = 48 * 1024;

const Kernel = struct {
    refs: Ref = .init(1),
    d: *Device,
    module: *Module,
    function: H,
    argc: usize = 0,
    sizes: [slots]usize = @splat(0),
    attrs_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    cluster_dim: [3]u32 = .{ 0, 0, 0 },
    pdl: bool = false,
    max_dynamic_shared: std.atomic.Value(u32) = .init(default_dynamic_shared_limit),
    fn destroy(k: *Kernel) void {
        defer release(k.d);
        _ = std.c.pthread_mutex_destroy(&k.attrs_mu);
        k.d.push() catch return;
        defer k.d.pop();
        k.module.drop();
    }
};

/// Configures thread-block cluster dimensions and programmatic dependent launch on a compiled
/// CUDA `Pipeline`. Refuses pipelines from non-CUDA backends.
pub fn setKernelLaunchAttrs(pipe: device.Pipeline, attrs: LaunchAttrs) Error!void {
    try requireCuda(pipe.vt, "setKernelLaunchAttrs");
    const k = as(Kernel, pipe.raw);
    const cd = attrs.cluster_dim;
    const any_cd = cd[0] != 0 or cd[1] != 0 or cd[2] != 0;
    if (any_cd and (cd[0] == 0 or cd[1] == 0 or cd[2] == 0)) return error.InvalidShape;
    const total = if (any_cd)
        std.math.mul(u64, std.math.mul(u64, cd[0], cd[1]) catch return error.InvalidShape, cd[2]) catch return error.InvalidShape
    else
        0;
    _ = std.c.pthread_mutex_lock(&k.attrs_mu);
    defer _ = std.c.pthread_mutex_unlock(&k.attrs_mu);
    if (total > 8) {
        try k.d.push();
        defer k.d.pop();
        try check(
            k.d.cu.cuFuncSetAttribute(k.function, api.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1),
            "cuFuncSetAttribute(NON_PORTABLE_CLUSTER_SIZE_ALLOWED)",
            error.UnsupportedOperation,
        );
    }
    k.cluster_dim = cd;
    k.pdl = attrs.programmatic_dependent_launch;
    _ = launch_attrs_epoch.fetchAdd(1, .acq_rel);
}
pub fn nvrtcCompileFlags(mode: types.MathMode) Error![]const [*:0]const u8 {
    return (try math_mode.spec(mode, .nvrtc)).c_flags;
}

/// Compiles CUDA C source directly to a CUBIN for `arch` (e.g. `"--gpu-architecture=sm_120"`)
/// via NVRTC. Used by hardware driver tests so `cuda_api` stays private to this backend.
pub fn compileCubinWithNvrtc(allocator: std.mem.Allocator, source: [*:0]const u8, arch: [*:0]const u8) Error![]u8 {
    const lib = try api.open(&.{ "libnvrtc.so.12", "libnvrtc.so.13", "libnvrtc.so" });
    defer api.close(lib);
    const rtc = try api.bind(api.CubinCompiler, lib);
    const failed = error.PipelineCompileFailed;
    var prog: H = undefined;
    try check(rtc.nvrtcCreateProgram(&prog, source, "cubin.cu", 0, null, null), "nvrtcCreateProgram", failed);
    defer _ = rtc.nvrtcDestroyProgram(&prog);
    const opts = [_][*:0]const u8{arch};
    try check(rtc.nvrtcCompileProgram(prog, 1, &opts), "nvrtcCompileProgram", failed);
    var size: usize = 0;
    try check(rtc.nvrtcGetCUBINSize(prog, &size), "nvrtcGetCUBINSize", failed);
    const cubin = allocator.alloc(u8, size) catch return error.OutOfMemory;
    errdefer allocator.free(cubin);
    try check(rtc.nvrtcGetCUBIN(prog, cubin.ptr), "nvrtcGetCUBIN", failed);
    return cubin;
}

fn kernelRelease(p: H) void { release(as(Kernel,p)); }
fn loadPtx(d: *Device, ptx: [*:0]const u8, name: [:0]const u8) Error!hal.CompiledKernel {
    try d.push();
    defer d.pop();
    const module = try Module.load(d, ptx);
    errdefer module.drop();
    return kernelOf(d, module, name);
}
fn loadCubin(d: *Device, cubin: []const u8, name: [:0]const u8) Error!hal.CompiledKernel {
    try checkCubin(cubin);
    try d.push();
    defer d.pop();
    const module = try Module.shared(d, cubin);
    errdefer module.drop();
    return kernelOf(d, module, name);
}
/// The kernel takes over the caller's use of `module`. The caller has pushed the context.
fn kernelOf(d: *Device, module: *Module, name: [:0]const u8) Error!hal.CompiledKernel {
    const failed = error.PipelineCompileFailed;
    var function: H = undefined;
    try check(d.cu.cuModuleGetFunction(&function, module.raw, name.ptr), "cuModuleGetFunction", error.FunctionNotFound);
    var max_threads: c_int = 0;
    try check(d.cu.cuFuncGetAttribute(&max_threads, 0, function), "cuFuncGetAttribute", failed);
    const k = try alloc.create(Kernel);
    errdefer alloc.destroy(k);
    k.* = .{ .d = d, .module = module, .function = function };
    // The driver reads exactly the declared argument sizes from kernelParams.
    // Reject missing or undersized bindings before handing it host pointers.
    var size: usize = 0;
    while (true) {
        var offset: usize = 0;
        const status = d.cu.cuFuncGetParamInfo(function, k.argc, &offset, &size);
        if (status == 1) break; // CUDA_ERROR_INVALID_VALUE at end of parameter list
        try check(status, "cuFuncGetParamInfo", failed);
        if (k.argc == slots) return error.BufferSlotOverflow;
        k.sizes[k.argc] = size;
        k.argc += 1;
    }
    retain(d);
    return .{ .raw = k, .max_threads_per_block = @intCast(max_threads), .warp_size = d.warp, .static_tg_memory_bytes = null };
}

fn compile(p: H, lang: hal.KernelLanguage, source: []const u8, name: [:0]const u8, mode: types.MathMode) Error!hal.CompiledKernel {
    if (mode.isMetalOnly()) return error.UnsupportedOperation;
    const d = as(Device, p);
    if (lang == .ptx) {
        if (mode.forbidsPrebuilt()) return error.PipelineCompileFailed;
        if (source.len == 0 or std.mem.indexOfScalar(u8, source, 0) != null) return error.PipelineCompileFailed;
        const ptx_z = try alloc.dupeSentinel(u8, source, 0);
        defer alloc.free(ptx_z);
        return loadPtx(d, ptx_z.ptr, name);
    }
    if (lang == .cubin) {
        if (mode.forbidsPrebuilt()) return error.PipelineCompileFailed;
        return loadCubin(d, source, name);
    }
    if (lang != .cuda_c) return error.UnsupportedOperation;
    if (std.mem.indexOfScalar(u8,source,0) != null) return error.PipelineCompileFailed;
    const lib = try api.open(&.{"libnvrtc.so.12","libnvrtc.so.13","libnvrtc.so"});
    defer api.close(lib);
    const rtc = try api.bind(api.Compiler,lib);
    const src = try alloc.dupeSentinel(u8,source,0);
    defer alloc.free(src);
    const failed = error.PipelineCompileFailed;
    var prog: H = undefined;
    try check(rtc.nvrtcCreateProgram(&prog,src.ptr,"quickcuda.cu",0,null,null),"nvrtcCreateProgram",failed);
    defer _ = rtc.nvrtcDestroyProgram(&prog);
    var buf: [64]u8 = undefined;
    const arch = std.fmt.bufPrintSentinel(&buf,"--gpu-architecture=compute_{d}{d}",.{d.major,d.minor},0) catch return failed;
    const mode_flags = try nvrtcCompileFlags(mode);
    var opts: [8][*:0]const u8 = undefined;
    opts[0] = arch.ptr;
    for (mode_flags, 0..) |flag, i| opts[i + 1] = flag;
    var size: usize = 0;
    if (rtc.nvrtcCompileProgram(prog, @intCast(mode_flags.len + 1), &opts) != 0) {
        try check(rtc.nvrtcGetProgramLogSize(prog,&size),"nvrtcGetProgramLogSize",failed);
        const log = try alloc.alloc(u8,size);
        defer alloc.free(log);
        try check(rtc.nvrtcGetProgramLog(prog,log.ptr),"nvrtcGetProgramLog",failed);
        return api.fail(failed,"NVRTC: {s}",.{std.mem.sliceTo(log,0)});
    }
    try check(rtc.nvrtcGetPTXSize(prog,&size),"nvrtcGetPTXSize",failed);
    const ptx = try alloc.alloc(u8,size);
    defer alloc.free(ptx);
    try check(rtc.nvrtcGetPTX(prog,ptx.ptr),"nvrtcGetPTX",failed);
    return loadPtx(d, @ptrCast(ptx.ptr), name);
}

// CPU-observable timeline for MemPool. A single producer stream owns each
// timeline; completing a later value must never retire another stream's work.
const Timeline = struct {
    refs: Ref = .init(1),
    d: *Device,
    producer: std.atomic.Value(?*Stream) = .init(null),
    value: std.atomic.Value(u64) = .init(0),
    /// Highest value whose signalling command buffer is committed on the producer stream.
    submitted: std.atomic.Value(u64) = .init(0),
    fn destroy(ev: *Timeline) void {
        if (ev.producer.load(.acquire)) |s| release(s);
        release(ev.d);
    }
};
const Signal = struct { event: *Timeline, value: u64 };

fn eventCreate(p: H) Error!H {
    const ev = try alloc.create(Timeline);
    const d = as(Device,p);
    retain(d);
    ev.* = .{.d=d};
    return ev;
}
fn eventRelease(p: H) void { release(as(Timeline,p)); }
fn eventValue(p: H) u64 { return as(Timeline,p).value.load(.acquire); }
fn signalCpu(p: H,value: u64) void {
    _ = as(Timeline,p).value.fetchMax(value,.release);
}
fn signalEvent(p: H,raw: H,value: u64) Error!void {
    const c = as(Command,p);
    const ev = as(Timeline,raw);
    if (ev.d != c.stream.d) return error.UnsupportedOperation;
    try c.signals.ensureUnusedCapacity(c.arena.allocator(),1);
    if (ev.producer.cmpxchgStrong(null,c.stream,.acq_rel,.acquire)) |owner| {
        if (owner != c.stream) return error.UnsupportedOperation;
    } else retain(c.stream);
    retain(ev);
    c.signals.appendAssumeCapacity(.{.event=ev,.value=value});
}
fn waitEvent(p: H,raw: H,value: u64) Error!void {
    const c = as(Command,p);
    const ev = as(Timeline,raw);
    if (ev.d != c.stream.d) return error.UnsupportedOperation;
    if (ev.producer.load(.acquire)) |owner| {
        if (owner != c.stream) return error.UnsupportedOperation;
    }
    if (eventValue(raw) >= value) return;
    // The stream runs its command buffers in commit order, so a committed signal needs no GPU wait.
    if (ev.submitted.load(.acquire) < value) return error.UnsupportedOperation;
}

// All captured pointers live in the command arena or retained CUDA resources.
// Even unretained callers get safe lifetimes through completion.
const Launch = struct {
    kernel: ?*Kernel,
    function: H,
    grid: [3]u32,
    block: [3]u32,
    shared: u32,
    cluster_dim: [3]u32 = .{ 0, 0, 0 },
    pdl: bool = false,
    params: [slots]*const anyopaque,
};
const Bindings = struct {
    kernel: ?*Kernel = null,
    args: [slots][]const u8 = @splat(&.{}),
    shared: u32 = 0,
};
const WorkItem = union(enum) {
    launch: Launch,
    graph: *CapturedGraph,
};
const Command = struct {
    /// One reference for the caller, one for the completion thread from commit to completion.
    refs: Ref = .init(1),
    stream: *Stream,
    arena: std.heap.ArenaAllocator,
    kernels: std.ArrayList(*Kernel) = .empty,
    buffers: std.ArrayList(*Buffer) = .empty,
    signals: std.ArrayList(Signal) = .empty,
    work: std.ArrayList(WorkItem) = .empty,
    bindings: Bindings = .{},
    submitted: bool = false,
    failure: ?Error = null,
    completed_fn: ?hal.CmdCompletedFn = null,
    completed_ctx: ?H = null,
    /// Recorded after the last launch.
    marker: ?H = null,
    /// The completion thread owns the completion from here on.
    queued: bool = false,
    entry: Completer.Entry = .{ .vt = &entry_vt },
    /// Written before `entry.done`.
    status: c_int = 0,
    /// The CUDA error behind a status other than 0.
    result: c_int = 0,

    fn bind(c: *Command, slot: u32, bytes: []const u8) void {
        if (slot >= slots) { c.failure = error.BufferSlotOverflow; return; }
        c.bindings.args[slot] = c.arena.allocator().dupe(u8,bytes) catch {
            c.failure = error.OutOfMemory;
            return;
        };
    }
    fn destroy(c: *Command) void {
        if (c.marker) |ev| {
            if (c.stream.d.push()) |_| {
                _ = c.stream.d.cu.cuEventDestroy_v2(ev);
                c.stream.d.pop();
            } else |_| {}
        }
        // After an end without proof the GPU may still use all of this.
        if (c.status != hal.CMD_STATUS_NOT_TERMINAL) {
            for (c.work.items) |item| switch (item) {
                .graph => |g| release(g),
                .launch => {},
            };
            for (c.kernels.items) |k| release(k);
            for (c.buffers.items) |b| release(b);
        }
        for (c.signals.items) |signal| release(signal.event);
        c.arena.deinit();
        release(c.stream);
    }
    /// A commit that failed part way has no marker behind its launches, so this waits for the whole
    /// stream then. Its `Submission` stays open meanwhile: no later work joins that wait, and the command
    /// keeps its place in the completion queue. The GPU never waits for the host here, so this ends.
    /// Returns the CUDA error, 0 if the GPU is proven done with the command.
    fn waitGpu(c: *Command) c_int {
        const d = c.stream.d;
        const pushed = d.cu.cuCtxPushCurrent_v2(d.ctx);
        if (pushed != 0) return pushed;
        defer d.pop();
        if (c.failure != null) return d.cu.cuStreamSynchronize(c.stream.raw);
        return d.cu.cuEventSynchronize(c.marker.?);
    }
    fn failed(c: *Command) Error!void {
        var name: ?[*:0]const u8 = null;
        _ = c.stream.d.cu.cuGetErrorName(c.result,&name);
        return api.fail(error.CommandBufferExecutionFailed,"the GPU did not finish this command buffer: {s} ({d})",.{name orelse "unknown CUDA error",c.result});
    }
    const entry_vt: Completer.Entry.VTable = .{
        .awaitGpu = awaitGpu,
        .complete = complete,
        .retain = retainEntry,
        .release = releaseEntry,
    };
    fn fromEntry(e: *Completer.Entry) *Command {
        return @fieldParentPtr("entry",e);
    }
    fn retainEntry(e: *Completer.Entry) void { retain(fromEntry(e)); }
    fn releaseEntry(e: *Completer.Entry) void { release(fromEntry(e)); }
    /// Completion thread only: `wait` sleeps until `entry.done`.
    fn awaitGpu(e: *Completer.Entry, _: u64) bool {
        const c = fromEntry(e);
        // A commit that failed part way has its result already.
        if (c.result == 0) c.result = c.waitGpu();
        return c.result == 0;
    }
    fn complete(e: *Completer.Entry, proven: bool) void {
        const c = fromEntry(e);
        // After an error CUDA refuses all further work in the context, so it cannot show that the
        // GPU stopped. Report the context as lost; the buffers of this command stay held.
        if (!proven) {
            c.status = hal.CMD_STATUS_NOT_TERMINAL;
            c.failed() catch {}; // The handler reads the message on this thread.
        }
        if (c.status == 0) {
            for (c.signals.items) |signal| signalCpu(signal.event,signal.value);
        }
        if (c.completed_fn) |f| f(c.completed_ctx,c.status);
    }
};
fn cmdBegin(p: H, _: bool) Error!H {
    const s = as(Stream,p);
    const c = try alloc.create(Command);
    retain(s);
    c.* = .{ .stream = s, .arena = .init(graphAlloc()) };
    return c;
}
fn beginCompute(p: H) Error!H {
    const c = as(Command,p);
    c.bindings = .{};
    return p;
}
fn end(_: H) void {}
fn setKernel(p: H, raw: H) void {
    const c = as(Command,p);
    const k = as(Kernel,raw);
    if (k.d != c.stream.d) { c.failure = error.UnsupportedOperation; return; }
    c.kernels.append(c.arena.allocator(),k) catch { c.failure = error.OutOfMemory; return; };
    retain(k);
    c.bindings.kernel = k;
}
fn setBuffer(p: H,raw: H,off: usize,slot: u32) void {
    const c = as(Command,p);
    const b = as(Buffer,raw);
    const addr = b.range(c.stream,off,1) catch |err| { c.failure = err; return; };
    c.buffers.append(c.arena.allocator(),b) catch { c.failure = error.OutOfMemory; return; };
    retain(b);
    c.bind(slot,std.mem.asBytes(&addr));
}
fn setBytes(p: H,ptr: *const anyopaque,len: usize,slot: u32) void {
    const bytes: [*]const u8 = @ptrCast(ptr);
    as(Command,p).bind(slot,bytes[0..len]);
}
fn setShared(p: H,len: usize,slot: u32) void {
    const c = as(Command,p);
    if (slot != 0 or len > std.math.maxInt(c_int)) { c.failure = error.UnsupportedOperation; return; }
    c.bindings.shared = @intCast(len);
}
fn launch(p: H,grid: [3]u32,block: [3]u32) void {
    const c = as(Command,p);
    if (c.failure != null) return;
    const k = c.bindings.kernel orelse { c.failure = error.FunctionNotFound; return; };
    for (grid,block) |g,b| {
        if (g == 0 or b == 0) { c.failure = error.InvalidShape; return; }
    }
    _ = std.c.pthread_mutex_lock(&k.attrs_mu);
    const cd = k.cluster_dim;
    const pdl = k.pdl;
    _ = std.c.pthread_mutex_unlock(&k.attrs_mu);
    if (cd[0] != 0) {
        for (grid, cd) |g, d| {
            if (g % d != 0) { c.failure = error.InvalidShape; return; }
        }
    }
    var item: Launch = .{.kernel=k,.function=k.function,.grid=grid,.block=block,.shared=c.bindings.shared,.cluster_dim=cd,.pdl=pdl,.params=undefined};
    for (0..k.argc) |i| {
        const arg = c.bindings.args[i];
        if (arg.len != k.sizes[i]) { c.failure = error.InvalidShape; return; }
        item.params[i] = arg.ptr;
    }
    c.work.append(c.arena.allocator(), .{ .launch = item }) catch { c.failure = error.OutOfMemory; };
}
fn launchThreads(p: H,threads: [3]u32,block: [3]u32) void {
    var grid: [3]u32 = undefined;
    for (&grid,threads,block) |*g,t,b| {
        if (b == 0 or t == 0) { as(Command,p).failure = error.InvalidShape; return; }
        g.* = 1 + (t-1)/b;
    }
    launch(p,grid,block);
}
fn ensureDynamicShared(cu: *const api.Driver, item: *const Launch, failed: Error) Error!void {
    if (item.kernel) |k| {
        if (item.shared > k.max_dynamic_shared.load(.acquire)) {
            _ = std.c.pthread_mutex_lock(&k.attrs_mu);
            defer _ = std.c.pthread_mutex_unlock(&k.attrs_mu);
            if (item.shared > k.max_dynamic_shared.load(.acquire)) {
                try check(
                    cu.cuFuncSetAttribute(item.function, api.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, @intCast(item.shared)),
                    "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
                    failed,
                );
                k.max_dynamic_shared.store(item.shared, .release);
            }
        }
    }
}
fn launchOne(cu: *const api.Driver, stream_raw: H, item: *const Launch, failed: Error) Error!void {
    const g = item.grid;
    const b = item.block;
    if (item.cluster_dim[0] != 0 or item.pdl) {
        var attrs: [2]api.LaunchAttribute = .{ .{}, .{} };
        var n_attrs: u32 = 0;
        if (item.cluster_dim[0] != 0) {
            attrs[n_attrs].id = api.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
            @memcpy(attrs[n_attrs].value[0..12], std.mem.asBytes(&item.cluster_dim));
            n_attrs += 1;
        }
        if (item.pdl) {
            attrs[n_attrs].id = api.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
            const one: c_int = 1;
            @memcpy(attrs[n_attrs].value[0..4], std.mem.asBytes(&one));
            n_attrs += 1;
        }
        const cfg: api.LaunchConfig = .{
            .grid = g,
            .block = b,
            .shared_mem_bytes = item.shared,
            .stream = stream_raw,
            .attrs = &attrs,
            .num_attrs = n_attrs,
        };
        try check(cu.cuLaunchKernelEx(&cfg, item.function, &item.params, null), "cuLaunchKernelEx", failed);
    } else {
        try check(cu.cuLaunchKernel(item.function, g[0], g[1], g[2], b[0], b[1], b[2], item.shared, stream_raw, &item.params, null), "cuLaunchKernel", failed);
    }
}
fn captureGraph(
    s: *Stream,
    digest: Digest,
    launches: []const Launch,
    kernels_src: []const *Kernel,
    buffers_src: []const *Buffer,
    lanes: []const GraphLaneSpan,
) Error!*CapturedGraph {
    try validateGraphLanes(lanes, launches.len);
    const d = s.d;
    const cu = &d.cu;
    const failed = error.CommandBufferCommitFailed;
    try d.push();
    defer d.pop();
    if (s.capture_stream == null) {
        var cap: H = undefined;
        try check(cu.cuStreamCreate(&cap, 1), "cuStreamCreate(capture)", failed);
        s.capture_stream = cap;
    }
    var instantiate_flags: u64 = 0;
    if (lanes.len > 0) {
        if (s.capture_fork_ev == null) {
            var ev: H = undefined;
            try check(cu.cuEventCreate(&ev, 2), "cuEventCreate(fork)", failed);
            s.capture_fork_ev = ev;
        }
        for (lanes) |sp| {
            const idx: usize = sp.lane - 1;
            if (sp.high_priority) instantiate_flags = api.CU_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY;
            const side = s.sideStream(sp);
            if (side.* == null) {
                var st: H = undefined;
                if (sp.high_priority) {
                    var least: c_int = 0;
                    var greatest: c_int = 0;
                    try check(cu.cuCtxGetStreamPriorityRange(&least, &greatest), "cuCtxGetStreamPriorityRange", failed);
                    try check(cu.cuStreamCreateWithPriority(&st, 1, greatest), "cuStreamCreateWithPriority(side)", failed);
                } else {
                    try check(cu.cuStreamCreate(&st, 1), "cuStreamCreate(side)", failed);
                }
                side.* = st;
            }
            if (s.capture_join_evs[idx] == null) {
                var ev: H = undefined;
                try check(cu.cuEventCreate(&ev, 2), "cuEventCreate(join)", failed);
                s.capture_join_evs[idx] = ev;
            }
            if (sp.extra_wait_after_cmd != std.math.maxInt(u32) and s.capture_extra_evs[idx] == null) {
                var ev: H = undefined;
                try check(cu.cuEventCreate(&ev, 2), "cuEventCreate(extra)", failed);
                s.capture_extra_evs[idx] = ev;
            }
        }
    }
    const cap_stream = s.capture_stream.?;
    // Raise dynamic shared memory limits before stream capture begins (forbidden during capture).
    for (launches) |*item| try ensureDynamicShared(cu, item, failed);
    try check(cu.cuStreamBeginCapture_v2(cap_stream, api.CU_STREAM_CAPTURE_MODE_THREAD_LOCAL), "cuStreamBeginCapture", failed);
    var capturing = true;
    errdefer if (capturing) {
        var discard: ?H = null;
        if (cu.cuStreamEndCapture(cap_stream, @ptrCast(&discard)) == 0) {
            if (discard) |dg| _ = cu.cuGraphDestroy(dg);
        }
    };
    if (lanes.len == 0) {
        for (launches) |*item| try launchOne(cu, cap_stream, item, failed);
    } else {
        for (launches, 0..) |*item, idx_usize| {
            const i: u32 = @intCast(idx_usize);
            // 1. Join any completed side lanes whose join point is before command `i`.
            for (lanes) |sp| {
                if (sp.join_before_cmd == i) {
                    try check(cu.cuStreamWaitEvent(cap_stream, s.capture_join_evs[sp.lane - 1].?, 0), "cuStreamWaitEvent(join)", failed);
                }
            }
            // 2. Fork any side lanes whose fork point is before command `i`.
            var any_fork = false;
            for (lanes) |sp| {
                if (sp.fork_before_cmd == i) {
                    any_fork = true;
                    break;
                }
            }
            if (any_fork) {
                try check(cu.cuEventRecord(s.capture_fork_ev.?, cap_stream), "cuEventRecord(fork)", failed);
                for (lanes) |sp| {
                    if (sp.fork_before_cmd == i) {
                        try check(cu.cuStreamWaitEvent(s.sideStream(sp).*.?, s.capture_fork_ev.?, 0), "cuStreamWaitEvent(fork)", failed);
                    }
                }
            }
            // 3. Launch command `i` on its assigned lane (or main stream), honoring extra wait and PDL rules.
            var target_stream = cap_stream;
            var launch_item = item.*;
            var ending_lane: u8 = 0;
            for (lanes) |sp| {
                if (i >= sp.start_cmd and i < sp.end_cmd) {
                    const lidx: usize = sp.lane - 1;
                    target_stream = s.sideStream(sp).*.?;
                    if (sp.extra_wait_before_cmd == i) {
                        try check(cu.cuStreamWaitEvent(target_stream, s.capture_extra_evs[lidx].?, 0), "cuStreamWaitEvent(extra)", failed);
                    }
                    if (sp.disable_pdl or (sp.first_plain and i == sp.start_cmd)) {
                        launch_item.pdl = false;
                    }
                    if (i + 1 == sp.end_cmd) ending_lane = sp.lane;
                    break;
                }
            }
            try launchOne(cu, target_stream, &launch_item, failed);
            // 4. Record any extra main-stream event after command `i`.
            for (lanes) |sp| {
                if (sp.extra_wait_after_cmd == i) {
                    try check(cu.cuEventRecord(s.capture_extra_evs[sp.lane - 1].?, cap_stream), "cuEventRecord(extra)", failed);
                }
            }
            // 5. Record join event at the end of a side lane span.
            if (ending_lane != 0) {
                const lidx: usize = ending_lane - 1;
                try check(cu.cuEventRecord(s.capture_join_evs[lidx].?, target_stream), "cuEventRecord(join)", failed);
            }
        }
        // Join any side lanes terminating at the end of the graph.
        const end_idx: u32 = @intCast(launches.len);
        for (lanes) |sp| {
            if (sp.join_before_cmd == end_idx) {
                try check(cu.cuStreamWaitEvent(cap_stream, s.capture_join_evs[sp.lane - 1].?, 0), "cuStreamWaitEvent(join_end)", failed);
            }
        }
    }
    var raw_graph: H = undefined;
    capturing = false;
    try check(cu.cuStreamEndCapture(cap_stream, &raw_graph), "cuStreamEndCapture", failed);
    defer _ = cu.cuGraphDestroy(raw_graph);
    var exec: H = undefined;
    try check(cu.cuGraphInstantiateWithFlags(&exec, raw_graph, instantiate_flags), "cuGraphInstantiateWithFlags", failed);
    errdefer _ = cu.cuGraphExecDestroy(exec);
    try check(cu.cuGraphUpload(exec, cap_stream), "cuGraphUpload", failed);
    try check(cu.cuStreamSynchronize(cap_stream), "cuStreamSynchronize(capture)", failed);
    const ga = graphAlloc();
    const cg = try ga.create(CapturedGraph);
    errdefer ga.destroy(cg);
    const k_owned = try ga.dupe(*Kernel, kernels_src);
    errdefer ga.free(k_owned);
    const b_owned = try ga.dupe(*Buffer, buffers_src);
    errdefer ga.free(b_owned);
    retain(d);
    for (k_owned) |k| retain(k);
    for (b_owned) |b| retain(b);
    cg.* = .{ .d = d, .digest = digest, .exec = exec, .kernels = k_owned, .buffers = b_owned };
    return cg;
}
/// Encodes a baked `ReplayGraph` batch on CUDA via stream-cached CUDA Graph capture and
/// `cuGraphLaunch`. Cached graphs (up to `max_cached_graphs` per stream, FIFO-evicted) retain
/// their referenced kernels and buffers until eviction or stream release. Varying inline bytes
/// across steps produce distinct fingerprints and trigger recapture/eviction; keep per-step
/// changing parameters in device memory to stay on the cached replay path.
fn replayBatch(
    p: H,
    cmds_ptr: [*]const hal.ReplayCmd,
    n_cmds: u32,
    binds_ptr: [*]const hal.ReplayBind,
    n_binds: u32,
    bytes_pool: ?[*]const u8,
    bytes_pool_len: usize,
    patches: ?[*]const hal.ReplayPatchTensor,
    n_patches: u32,
    _: u8,
) Error!void {
    const c = as(Command, p);
    if (c.failure) |err| return err;
    if (n_cmds == 0) return;
    const s = c.stream;
    const cmds = cmds_ptr[0..n_cmds];
    const binds = binds_ptr[0..n_binds];

    // Atomically consume any staged multi-stream lane spans for this capture.
    _ = std.c.pthread_mutex_lock(&s.graphs_mu);
    const pending_lanes = s.next_lanes;
    s.next_lanes = &.{};
    _ = std.c.pthread_mutex_unlock(&s.graphs_mu);
    defer if (pending_lanes.len > 0) alloc.free(pending_lanes);

    const attrs_epoch = launch_attrs_epoch.load(.acquire);
    const fast_key = computeFastReplayKey(attrs_epoch, cmds, binds, bytes_pool, bytes_pool_len, patches, n_patches);
    if (pending_lanes.len == 0) {
        if (fast_key) |fk| {
            _ = std.c.pthread_mutex_lock(&s.graphs_mu);
            for (s.graphs.items) |g| {
                if (g.fast_key) |gk| {
                    if (gk.attrs_epoch == fk.attrs_epoch and gk.lo == fk.lo and gk.hi == fk.hi) {
                        retain(g);
                        _ = std.c.pthread_mutex_unlock(&s.graphs_mu);
                        errdefer release(g);
                        try c.work.append(c.arena.allocator(), .{ .graph = g });
                        return;
                    }
                }
            }
            _ = std.c.pthread_mutex_unlock(&s.graphs_mu);
        }
    } else {
        try validateGraphLanes(pending_lanes, n_cmds);
    }

    var scratch = std.heap.ArenaAllocator.init(graphAlloc());
    defer scratch.deinit();
    const ta = scratch.allocator();

    var launches: std.ArrayList(Launch) = .empty;
    try launches.ensureTotalCapacity(ta, n_cmds);
    var seen_kernels: std.ArrayList(*Kernel) = .empty;
    var seen_buffers: std.ArrayList(*Buffer) = .empty;

    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    hasher.update(std.mem.asBytes(&n_cmds));

    for (cmds) |rc| {
        const k = as(Kernel, rc.pso);
        if (k.d != s.d) return error.UnsupportedOperation;
        if (rc.tgmem_len > 0 and (rc.tgmem_idx != 0 or rc.tgmem_len > std.math.maxInt(c_int))) {
            return error.UnsupportedOperation;
        }
        const b_start: usize = rc.binding_start;
        const b_count: usize = rc.binding_count;
        if (b_start > binds.len or b_count > binds.len - b_start) return error.InvalidShape;

        var grid = rc.grid;
        const block = rc.tg;
        for (grid, block) |g, b| {
            if (g == 0 or b == 0) return error.InvalidShape;
        }
        if (rc.use_threadgroups == 0) {
            for (&grid, rc.grid, block) |*g, t, b| g.* = 1 + (t - 1) / b;
        }
        _ = std.c.pthread_mutex_lock(&k.attrs_mu);
        const cd = k.cluster_dim;
        const pdl = k.pdl;
        _ = std.c.pthread_mutex_unlock(&k.attrs_mu);
        if (cd[0] != 0) {
            for (grid, cd) |g, d| {
                if (g % d != 0) return error.InvalidShape;
            }
        }

        var args: [slots][]const u8 = @splat(&.{});
        for (binds[b_start .. b_start + b_count]) |rb| {
            if (rb.slot >= slots) return error.BufferSlotOverflow;
            switch (rb.kind) {
                0 => { // static buffer
                    const raw_buf = rb.mtl_buf orelse return error.InvalidShape;
                    const buf = as(Buffer, raw_buf);
                    const addr = try buf.range(s, rb.offset_or_len, 1);
                    args[rb.slot] = try ta.dupe(u8, std.mem.asBytes(&addr));
                    try seen_buffers.append(ta, buf);
                },
                1 => { // inline bytes
                    const pool = bytes_pool orelse return error.InvalidShape;
                    const off: usize = rb.bytes_pool_off;
                    const len = rb.offset_or_len;
                    if (len == 0 or len > types.MAX_INLINE_BYTES or off > bytes_pool_len or len > bytes_pool_len - off) {
                        return error.InvalidShape;
                    }
                    args[rb.slot] = pool[off .. off + len];
                },
                2 => switch (try hal.resolveReplayPatch(rb, patches, n_patches)) { // patch tensor
                    .buffer => |b| {
                        const buf = as(Buffer, b.raw);
                        const addr = try buf.range(s, b.offset, 1);
                        args[rb.slot] = try ta.dupe(u8, std.mem.asBytes(&addr));
                        try seen_buffers.append(ta, buf);
                    },
                    .inline_bytes => |bytes| args[rb.slot] = bytes,
                },
                else => return error.InvalidShape,
            }
        }

        const shared: u32 = @intCast(rc.tgmem_len);
        var item: Launch = .{
            .kernel = k,
            .function = k.function,
            .grid = grid,
            .block = block,
            .shared = shared,
            .cluster_dim = cd,
            .pdl = pdl,
            .params = undefined,
        };
        const fn_addr: usize = @intFromPtr(k.function);
        hasher.update(std.mem.asBytes(&fn_addr));
        hasher.update(std.mem.asBytes(&grid));
        hasher.update(std.mem.asBytes(&block));
        hasher.update(std.mem.asBytes(&shared));
        hasher.update(std.mem.asBytes(&cd));
        const pdl_u8: u8 = @intFromBool(pdl);
        hasher.update(std.mem.asBytes(&pdl_u8));
        hasher.update(std.mem.asBytes(&k.argc));
        for (0..k.argc) |i| {
            const arg = args[i];
            if (arg.len != k.sizes[i]) return error.InvalidShape;
            item.params[i] = arg.ptr;
            hasher.update(std.mem.asBytes(&arg.len));
            hasher.update(arg);
        }
        launches.appendAssumeCapacity(item);
        try seen_kernels.append(ta, k);
    }

    var digest: Digest = undefined;
    hasher.final(&digest);

    _ = std.c.pthread_mutex_lock(&s.graphs_mu);
    defer _ = std.c.pthread_mutex_unlock(&s.graphs_mu);

    var found_idx: ?usize = null;
    for (s.graphs.items, 0..) |g, gi| {
        if (std.mem.eql(u8, &g.digest, &digest)) {
            found_idx = gi;
            break;
        }
    }
    const graph = if (found_idx != null and pending_lanes.len == 0) blk: {
        const g = s.graphs.items[found_idx.?];
        g.fast_key = fast_key;
        break :blk g;
    } else blk: {
        if (found_idx == null and s.graphs.items.len < max_cached_graphs) {
            try s.graphs.ensureUnusedCapacity(graphAlloc(), 1);
        }
        const cg = try captureGraph(s, digest, launches.items, seen_kernels.items, seen_buffers.items, pending_lanes);
        cg.fast_key = fast_key;
        if (found_idx) |gi| {
            release(s.graphs.items[gi]);
            s.graphs.items[gi] = cg;
        } else {
            if (s.graphs.items.len >= max_cached_graphs) {
                const evicted = s.graphs.orderedRemove(0);
                release(evicted);
            }
            s.graphs.appendAssumeCapacity(cg);
        }
        break :blk cg;
    };
    retain(graph);
    errdefer release(graph);
    try c.work.append(c.arena.allocator(), .{ .graph = graph });
}
fn enqueue(c: *Command, sub: Submission) Error!void {
    const s = c.stream;
    const cu = &s.d.cu;
    const failed = error.CommandBufferCommitFailed;
    try s.d.push();
    defer s.d.pop();
    c.submitted = true;
    for (c.work.items) |*w| {
        switch (w.*) {
            .launch => |*item| {
                try ensureDynamicShared(cu, item, failed);
                try sub.launch(item, failed);
            },
            .graph => |g| try sub.launchGraph(g.exec, failed),
        }
    }
    var marker: H = undefined;
    // CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING: the completion thread sleeps while it waits.
    try check(cu.cuEventCreate(&marker,1|2),"cuEventCreate",failed);
    c.marker = marker;
    try sub.record(marker,failed);
}
fn commit(p: H) Error!void {
    const c = as(Command,p);
    if (c.failure) |err| return err;
    if (c.submitted) return error.CommandBufferCommitFailed;
    const s = c.stream;
    if (s.completer.inHandler()) return api.fail(error.CommandBufferCommitFailed,"a completion handler cannot commit on its own stream",.{});
    const sub = s.submit();
    defer sub.end();
    if (enqueue(c, sub)) |_| {
        for (c.signals.items) |signal| _ = signal.event.submitted.fetchMax(signal.value,.release);
    } else |err| {
        c.failure = err;
        if (c.submitted) c.result = c.waitGpu();
        if (c.result == 0) return err;
        // Not proven done: the commit succeeds and the command ends as `CMD_STATUS_NOT_TERMINAL`. Its
        // signals stay unsubmitted, so no later command can depend on them.
    }
    c.queued = true;
    retain(c);
    s.completer.push(&c.entry);
}
fn addCompletedHandler(p: H,fn_ptr: hal.CmdCompletedFn,ctx: ?H) Error!void {
    const c = as(Command,p);
    if (c.submitted or c.completed_fn != null) return error.CommandBufferCommitFailed;
    c.completed_fn = fn_ptr;
    c.completed_ctx = ctx;
}
fn wait(p: H, _: u64) Error!hal.Timing {
    const c = as(Command,p);
    defer cmdRelease(p);
    if (!c.queued) return c.failure orelse error.CommandBufferExecutionFailed;
    if (c.stream.completer.inHandler()) return api.fail(error.CommandBufferExecutionFailed,"a completion handler cannot wait on its own stream",.{});
    c.stream.completer.waitDone(&c.entry);
    if (c.status != 0) try c.failed();
    return .{};
}
fn cmdRelease(p: H) void { release(as(Command,p)); }
fn commitWait(p: H, spin_ns: u64) Error!hal.Timing {
    commit(p) catch |err| { cmdRelease(p); return err; };
    return wait(p, spin_ns);
}
fn noop(_: H) void {}

pub const vtable: hal.VTable = .{
    .kind=.cuda,
    .deviceInitDefault=init,.deviceRelease=deviceRelease,.deviceArchName=null,.captureStart=null,.captureStop=null,
    .streamCreate=streamCreate,.streamRelease=streamRelease,
    .residencyAdd=null,.residencyRemove=null,.residencyCommit=null,
    .bufferAlloc=bufferAlloc,.bufferWrapHostNoCopy=wrapHost,
    .bufferRetain=bufferRetain,.bufferRelease=bufferRelease,
    .copyH2D=copyH2D,.copyD2H=copyD2H,
    .kernelCompile=compile,.kernelCompileFc=null,.kernelRegisterPrecompiled=null,.kernelRuntimeCompileEntry=null,.kernelRelease=kernelRelease,
    .eventCreate=eventCreate,.eventRelease=eventRelease,.eventValue=eventValue,.eventSignalCpu=signalCpu,
    .cmdBegin=cmdBegin,.cmdWaitEvent=waitEvent,.cmdSignalEvent=signalEvent,.cmdBeginCompute=beginCompute,
    .cmdBeginComputeConcurrent=null,
    ._raw_enc_vt = (&RawEncVt{
        .encSetKernel = setKernel,
        .encSetBuffer = setBuffer,
        .encSetBuffers = null,
        .encReplayBatch = replayBatch,
        .encSetBytes = setBytes,
        .encSetSharedMem = setShared,
        .encBarrier = noop, // CUDA stream order serializes these launches.
        .encLaunchBlocks = launch,
        .encLaunchThreads = launchThreads,
        .encEnd = end,
    }).erase(),
    .cmdAddCompletedHandler=addCompletedHandler,
    .cmdCommitAsync=commit,.cmdWait=wait,.cmdCommitAndWait=commitWait,.cmdRelease=cmdRelease,
    .lastError=api.lastError,
};

var test_driver_installed: bool = false;

// A driver without a GPU: `cuEventSynchronize` blocks until the test opens the gate.
const FakeDriver = struct {
    var gate: std.atomic.Value(bool) = .init(true);
    var sync_status: c_int = 0;
    var stream_sync_status: c_int = 0;
    /// The completion thread reads it too.
    var push_status: std.atomic.Value(c_int) = .init(0);
    /// `push_status` from the first failed launch on.
    var push_status_after_failed_launch: c_int = 0;
    var launch_status: c_int = 0;
    var launches: u32 = 0;
    var launches_ex: u32 = 0;
    var last_cluster: [3]u32 = .{ 0, 0, 0 };
    var last_pdl: c_int = 0;
    var last_set_attr: c_int = 0;
    var last_set_attr_val: c_int = 0;
    var set_attr_calls: u32 = 0;
    var tmap_status: c_int = 0;
    var tmap_calls: u32 = 0;
    var last_tmap_addr: u64 = 0;
    var last_tmap_swizzle: c_int = -1;
    var last_tmap_l2: c_int = -1;
    var events: std.atomic.Value(i32) = .init(0);
    var streams: std.atomic.Value(i32) = .init(0);
    var contexts_released: std.atomic.Value(u32) = .init(0);
    var stream_syncs: u32 = 0;
    var memset_calls: u32 = 0;
    var last_memset_addr: u64 = 0;
    var last_memset_val: u8 = 0;
    var last_memset_len: usize = 0;
    var accept_all_kernels: bool = false;
    var fail_at_call: ?u32 = null;
    var fault_calls: std.atomic.Value(u32) = .init(0);
    var fake_major: u32 = 12;
    var fake_minor: u32 = 0;
    var fake_sm_count: u32 = 170;

    fn shouldInjectFault() bool {
        const idx = fault_calls.fetchAdd(1, .acq_rel);
        if (fail_at_call) |target| return idx == target;
        return false;
    }
    var token: u8 = 0;
    /// Closed, it holds every launch inside the driver.
    var launch_gate: std.atomic.Value(bool) = .init(true);
    var launches_entered: std.atomic.Value(u32) = .init(0);

    /// What a stream handle of this driver points to.
    const FakeStream = struct {
        /// `Stream.submit_mu` of the stream behind the handle. Null for the streams of a graph capture.
        lock: ?*std.c.pthread_mutex_t = null,
        /// The next synchronize is the one of the failed commit, which must still hold the lock.
        launch_failed: bool = false,
        priority: c_int = 0,

        fn lockIsFree(st: *FakeStream) bool {
            const mu = st.lock orelse return false;
            if (std.c.pthread_mutex_trylock(mu) != .SUCCESS) return false;
            _ = std.c.pthread_mutex_unlock(mu);
            return true;
        }
        /// Another thread may hold the lock for the moment of a commit; the caller itself never lets go.
        fn lockStaysHeld(st: *FakeStream) bool {
            if (st.lock == null) return false;
            for (0..1_000_000) |_| {
                if (st.lockIsFree()) return false;
                std.Thread.yield() catch {};
            }
            return true;
        }
    };
    /// CUDA_ERROR_UNKNOWN: the backend broke the rule of `Stream.submit_mu`.
    const lock_rule_broken: c_int = 999;
    fn putsWorkOn(st: H) c_int {
        return if (as(FakeStream, st).lockIsFree()) lock_rule_broken else 0;
    }
    var event_tokens: [64]u8 = @splat(0);
    var next_event_id: std.atomic.Value(usize) = .init(0);
    var func_tokens: [32]u8 = @splat(0);
    var next_func_id: usize = 0;
    var param_sizes: []const usize = &.{};
    var fail_launch_on_call: u32 = 0;
    var pinned_token: [64]u8 = @splat(0);
    var modules: i32 = 0;
    var module_loads: u32 = 0;
    var device_allocs: u32 = 0;
    var device_frees: u32 = 0;
    var device_live: i32 = 0;
    var host_allocs: u32 = 0;
    var host_frees: u32 = 0;
    var pinned_live: i32 = 0;
    var host_registers: u32 = 0;
    var host_unregisters: u32 = 0;
    var registered_live: i32 = 0;
    var get_dev_ptr_status: c_int = 0;
    var graph_captures: u32 = 0;
    var graph_end_captures: u32 = 0;
    var graph_destroys: u32 = 0;
    var graph_uploads: u32 = 0;
    var last_instantiate_flags: u64 = 0;
    var graph_launches: u32 = 0;
    var graph_launch_status: c_int = 0;
    var record_status: c_int = 0;
    var event_records: u32 = 0;
    var stream_waits: u32 = 0;
    var graph_execs_live: std.atomic.Value(i32) = .init(0);
    var graphs_live: std.atomic.Value(i32) = .init(0);
    var mem_free_bytes: usize = 32 * 1024 * 1024 * 1024;
    var mem_total_bytes: usize = 32 * 1024 * 1024 * 1024;
    var h2d_calls: u32 = 0;
    var last_h2d_addr: u64 = 0;
    var last_h2d_len: usize = 0;
    var event_query_status: c_int = 0;

    const OpKind = enum { launch, launch_ex, event_record, stream_wait, copy_in, copy_out, fill };
    const OpEntry = struct {
        kind: OpKind,
        stream: H,
        handle: H,
        pdl: c_int = 0,
        cluster: [3]u32 = .{ 0, 0, 0 },
        param_count: usize = 0,
        param_lens: [8]usize = @splat(0),
        param_bytes: [8][16]u8 = @splat(@splat(0)),
    };
    var op_log: [128]OpEntry = undefined;
    var op_log_len: usize = 0;

    fn clearOps() void {
        op_log_len = 0;
    }

    fn logOp(entry: OpEntry) void {
        if (op_log_len < op_log.len) {
            op_log[op_log_len] = entry;
            op_log_len += 1;
        }
    }

    fn recordParams(entry: *OpEntry, params: [*]const *const anyopaque) void {
        const n = @min(param_sizes.len, entry.param_bytes.len);
        entry.param_count = n;
        for (0..n) |i| {
            const len = @min(param_sizes[i], entry.param_bytes[i].len);
            entry.param_lens[i] = len;
            const src: [*]const u8 = @ptrCast(params[i]);
            @memcpy(entry.param_bytes[i][0..len], src[0..len]);
        }
    }

    fn loadModule(out: *H,_: [*]const u8) callconv(.c) c_int {
        if (shouldInjectFault()) return 2;
        out.* = &token;
        modules += 1;
        module_loads += 1;
        return 0;
    }
    fn unloadModule(_: H) callconv(.c) c_int { modules -= 1; return 0; }
    /// Knows the kernels whose name starts with `k` (or all names when `accept_all_kernels` is set).
    fn getFunction(out: *H,_: H,name: [*:0]const u8) callconv(.c) c_int {
        if (shouldInjectFault()) return 500;
        if (!accept_all_kernels and name[0] != 'k') return 500;
        const idx = next_func_id % func_tokens.len;
        next_func_id += 1;
        out.* = &func_tokens[idx];
        return 0;
    }
    fn functionAttribute(out: *c_int,_: c_int,_: H) callconv(.c) c_int { out.* = 1024; return 0; }
    fn getParamInfo(_: H, idx: usize, off: *usize, sz: *usize) callconv(.c) c_int {
        if (idx >= param_sizes.len) return 1;
        off.* = idx * 8;
        sz.* = param_sizes[idx];
        return 0;
    }
    fn memAlloc(out: *u64, bytes: usize) callconv(.c) c_int {
        if (shouldInjectFault()) return 2;
        out.* = 0x1000 * @as(u64, device_allocs + 1);
        mem_free_bytes -|= bytes;
        device_allocs += 1;
        device_live += 1;
        return 0;
    }
    fn memAllocManaged(out: *u64, _: usize, _: u32) callconv(.c) c_int {
        if (shouldInjectFault()) return 2;
        out.* = @intFromPtr(&pinned_token);
        device_allocs += 1;
        device_live += 1;
        return 0;
    }
    fn memFree(_: u64) callconv(.c) c_int { device_frees += 1; device_live -= 1; return 0; }
    fn memHostAlloc(out: *?*anyopaque, bytes: usize, _: u32) callconv(.c) c_int {
        if (shouldInjectFault()) return 2;
        out.* = std.c.malloc(bytes) orelse return 2;
        host_allocs += 1;
        pinned_live += 1;
        return 0;
    }
    fn memFreeHost(ptr: *anyopaque) callconv(.c) c_int { std.c.free(ptr); host_frees += 1; pinned_live -= 1; return 0; }
    fn memHostRegister(_: *anyopaque, _: usize, _: u32) callconv(.c) c_int {
        if (shouldInjectFault()) return 2;
        host_registers += 1;
        registered_live += 1;
        return 0;
    }
    fn memHostUnregister(_: *anyopaque) callconv(.c) c_int { host_unregisters += 1; registered_live -= 1; return 0; }
    fn memHostGetDevicePointer(out: *u64, ptr: *anyopaque, _: u32) callconv(.c) c_int {
        if (get_dev_ptr_status != 0) return get_dev_ptr_status;
        if (shouldInjectFault()) return 1;
        out.* = @intFromPtr(ptr);
        return 0;
    }
    fn beginCapture(_: H, _: c_int) callconv(.c) c_int { graph_captures += 1; return 0; }
    fn endCapture(_: H, out: *H) callconv(.c) c_int {
        if (shouldInjectFault()) return 901;
        graph_end_captures += 1;
        out.* = &token;
        _ = graphs_live.fetchAdd(1, .acq_rel);
        return 0;
    }
    fn graphInstantiate(out: *H, _: H, flags: u64) callconv(.c) c_int {
        if (shouldInjectFault()) return 2;
        last_instantiate_flags = flags;
        out.* = &token;
        _ = graph_execs_live.fetchAdd(1, .acq_rel);
        return 0;
    }
    fn graphUpload(_: H, _: H) callconv(.c) c_int {
        if (shouldInjectFault()) return 2;
        graph_uploads += 1;
        return 0;
    }
    fn graphLaunch(_: H, st: H) callconv(.c) c_int {
        graph_launches += 1;
        return if (graph_launch_status != 0) graph_launch_status else putsWorkOn(st);
    }
    fn graphDestroy(_: H) callconv(.c) c_int { graph_destroys += 1; _ = graphs_live.fetchSub(1, .acq_rel); return 0; }
    fn graphExecDestroy(_: H) callconv(.c) c_int { _ = graph_execs_live.fetchSub(1, .acq_rel); return 0; }
    fn memsetD8AsyncFake(addr: u64, val: u8, bytes: usize, st: H) callconv(.c) c_int {
        if (shouldInjectFault()) return 2;
        memset_calls += 1;
        last_memset_addr = addr;
        last_memset_val = val;
        last_memset_len = bytes;
        logOp(.{ .kind = .fill, .stream = st, .handle = &token });
        return putsWorkOn(st);
    }

    fn reset() void {
        launch_gate.store(true, .release);
        launches_entered.store(0, .release);
        next_event_id.store(0, .release);
        next_func_id = 0;
        param_sizes = &.{};
        fail_launch_on_call = 0;
        op_log_len = 0;
        modules = 0;
        module_loads = 0;
        device_allocs = 0;
        device_frees = 0;
        device_live = 0;
        host_allocs = 0;
        host_frees = 0;
        pinned_live = 0;
        host_registers = 0;
        host_unregisters = 0;
        registered_live = 0;
        get_dev_ptr_status = 0;
        graph_captures = 0;
        graph_end_captures = 0;
        graph_destroys = 0;
        graph_uploads = 0;
        last_instantiate_flags = 0;
        graph_launches = 0;
        graph_launch_status = 0;
        record_status = 0;
        event_records = 0;
        stream_waits = 0;
        graph_execs_live.store(0, .release);
        graphs_live.store(0, .release);
        mem_free_bytes = 32 * 1024 * 1024 * 1024;
        mem_total_bytes = 32 * 1024 * 1024 * 1024;
        h2d_calls = 0;
        last_h2d_addr = 0;
        last_h2d_len = 0;
        event_query_status = 0;
        gate.store(true,.release);
        sync_status = 0;
        stream_sync_status = 0;
        push_status.store(0, .release);
        push_status_after_failed_launch = 0;
        launch_status = 0;
        launches = 0;
        launches_ex = 0;
        last_cluster = .{ 0, 0, 0 };
        last_pdl = 0;
        last_set_attr = 0;
        last_set_attr_val = 0;
        set_attr_calls = 0;
        tmap_status = 0;
        tmap_calls = 0;
        last_tmap_addr = 0;
        last_tmap_swizzle = -1;
        last_tmap_l2 = -1;
        stream_syncs = 0;
        memset_calls = 0;
        last_memset_addr = 0;
        last_memset_val = 0;
        last_memset_len = 0;
        accept_all_kernels = false;
        fail_at_call = null;
        fault_calls.store(0, .release);
        fake_major = 12;
        fake_minor = 0;
        fake_sm_count = 170;
        contexts_released.store(0,.release);
    }
    fn push(_: H) callconv(.c) c_int { return push_status.load(.acquire); }
    fn errorName(code: c_int,out: *?[*:0]const u8) callconv(.c) c_int {
        if (code != 700) return 1;
        out.* = "CUDA_ERROR_ILLEGAL_ADDRESS";
        return 0;
    }
    fn popCtx(out: *H) callconv(.c) c_int { out.* = &token; return 0; }
    fn ctxRelease(_: c_int) callconv(.c) c_int { _ = contexts_released.fetchAdd(1,.acq_rel); return 0; }
    fn newStream(out: *H,_: u32) callconv(.c) c_int {
        if (shouldInjectFault()) return 2;
        const st = alloc.create(FakeStream) catch return 2;
        st.* = .{};
        out.* = st;
        _ = streams.fetchAdd(1,.acq_rel);
        return 0;
    }
    fn priorityRange(least: *c_int, greatest: *c_int) callconv(.c) c_int {
        least.* = 0;
        greatest.* = -5;
        return 0;
    }
    fn newPriorityStream(out: *H, flags: u32, priority: c_int) callconv(.c) c_int {
        const rc = newStream(out, flags);
        if (rc == 0) as(FakeStream, out.*).priority = priority;
        return rc;
    }
    fn freeStream(st: H) callconv(.c) c_int {
        alloc.destroy(as(FakeStream, st));
        _ = streams.fetchSub(1,.acq_rel);
        return 0;
    }
    fn syncStream(st: H) callconv(.c) c_int {
        stream_syncs += 1;
        const fs = as(FakeStream, st);
        const broken = if (fs.launch_failed) fs.lockIsFree() else fs.lockStaysHeld();
        return if (broken) lock_rule_broken else stream_sync_status;
    }
    fn memGetInfoFake(free_out: *usize, total_out: *usize) callconv(.c) c_int {
        free_out.* = mem_free_bytes;
        total_out.* = mem_total_bytes;
        return 0;
    }
    fn memcpyH2D(dst: u64, _: [*]const u8, len: usize, st: H) callconv(.c) c_int {
        if (shouldInjectFault()) return 2;
        h2d_calls += 1;
        last_h2d_addr = dst;
        last_h2d_len = len;
        logOp(.{ .kind = .copy_in, .stream = st, .handle = &token });
        return putsWorkOn(st);
    }
    fn memcpyD2H(_: [*]u8, _: u64, _: usize, st: H) callconv(.c) c_int {
        logOp(.{ .kind = .copy_out, .stream = st, .handle = &token });
        return putsWorkOn(st);
    }
    fn newEvent(out: *H,_: u32) callconv(.c) c_int {
        if (shouldInjectFault()) return 2;
        const idx = next_event_id.fetchAdd(1, .acq_rel) % event_tokens.len;
        out.* = &event_tokens[idx];
        _ = events.fetchAdd(1,.acq_rel);
        return 0;
    }
    fn freeEvent(_: H) callconv(.c) c_int { _ = events.fetchSub(1,.acq_rel); return 0; }
    fn record(ev: H, st: H) callconv(.c) c_int {
        event_records += 1;
        logOp(.{ .kind = .event_record, .stream = st, .handle = ev });
        return if (record_status != 0) record_status else putsWorkOn(st);
    }
    fn streamWaitEvent(st: H, ev: H, _: u32) callconv(.c) c_int {
        stream_waits += 1;
        logOp(.{ .kind = .stream_wait, .stream = st, .handle = ev });
        return putsWorkOn(st);
    }
    fn queryEvent(_: H) callconv(.c) c_int { return event_query_status; }
    fn syncEvent(_: H) callconv(.c) c_int {
        while (!gate.load(.acquire)) std.Thread.yield() catch {};
        return sync_status;
    }
    fn setFunctionAttribute(_: H, attr: c_int, value: c_int) callconv(.c) c_int {
        set_attr_calls += 1;
        last_set_attr = attr;
        last_set_attr_val = value;
        return 0;
    }
    fn launchKernel(func: H,_: u32,_: u32,_: u32,_: u32,_: u32,_: u32,_: u32,st: H,params: [*]const *const anyopaque,_: ?H) callconv(.c) c_int {
        launches += 1;
        var entry: OpEntry = .{ .kind = .launch, .stream = st, .handle = func, .pdl = 0 };
        recordParams(&entry, params);
        logOp(entry);
        return finishLaunch(st);
    }
    fn finishLaunch(st: H) c_int {
        _ = launches_entered.fetchAdd(1, .acq_rel);
        while (!launch_gate.load(.acquire)) std.Thread.yield() catch {};
        const planned = fail_launch_on_call != 0 and launches + launches_ex == fail_launch_on_call;
        const status = if (planned) 1 else launch_status;
        if (status == 0) return putsWorkOn(st);
        as(FakeStream, st).launch_failed = true;
        push_status.store(push_status_after_failed_launch, .release);
        return status;
    }
    fn launchKernelEx(cfg: *const api.LaunchConfig, func: H, params: [*]const *const anyopaque, _: ?H) callconv(.c) c_int {
        launches_ex += 1;
        last_cluster = .{ 0, 0, 0 };
        last_pdl = 0;
        if (cfg.attrs) |attrs| {
            for (0..cfg.num_attrs) |i| {
                const a = attrs[i];
                if (a.id == api.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION) {
                    last_cluster = std.mem.bytesToValue([3]u32, a.value[0..12]);
                } else if (a.id == api.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION) {
                    last_pdl = std.mem.bytesToValue(c_int, a.value[0..4]);
                }
            }
        }
        var entry: OpEntry = .{
            .kind = .launch_ex,
            .stream = cfg.stream,
            .handle = func,
            .pdl = last_pdl,
            .cluster = last_cluster,
        };
        recordParams(&entry, params);
        logOp(entry);
        return finishLaunch(cfg.stream);
    }
    fn encodeTensorMapTiled(out: *api.TensorMap, _: c_int, _: u32, addr: u64, _: [*]const u64, _: [*]const u64, _: [*]const u32, _: [*]const u32, _: c_int, swizzle: c_int, l2_promo: c_int, _: c_int) callconv(.c) c_int {
        tmap_calls += 1;
        last_tmap_addr = addr;
        last_tmap_swizzle = swizzle;
        last_tmap_l2 = l2_promo;
        if (tmap_status != 0) return tmap_status;
        out.opaque_words[0] = addr;
        return 0;
    }
    fn makeDevice() !*Device {
        var cu: api.Driver = undefined;
        cu.cuCtxPushCurrent_v2 = push;
        cu.cuGetErrorName = errorName;
        cu.cuCtxPopCurrent_v2 = popCtx;
        cu.cuDevicePrimaryCtxRelease_v2 = ctxRelease;
        cu.cuStreamCreate = newStream;
        cu.cuStreamCreateWithPriority = newPriorityStream;
        cu.cuCtxGetStreamPriorityRange = priorityRange;
        cu.cuStreamDestroy_v2 = freeStream;
        cu.cuStreamSynchronize = syncStream;
        cu.cuMemGetInfo_v2 = memGetInfoFake;
        cu.cuMemcpyHtoDAsync_v2 = memcpyH2D;
        cu.cuMemcpyDtoHAsync_v2 = memcpyD2H;
        cu.cuMemsetD8Async = memsetD8AsyncFake;
        cu.cuEventCreate = newEvent;
        cu.cuEventDestroy_v2 = freeEvent;
        cu.cuEventRecord = record;
        cu.cuEventSynchronize = syncEvent;
        cu.cuEventQuery = queryEvent;
        cu.cuStreamWaitEvent = streamWaitEvent;
        cu.cuLaunchKernel = launchKernel;
        cu.cuLaunchKernelEx = launchKernelEx;
        cu.cuTensorMapEncodeTiled = encodeTensorMapTiled;
        cu.cuStreamBeginCapture_v2 = beginCapture;
        cu.cuStreamEndCapture = endCapture;
        cu.cuGraphInstantiateWithFlags = graphInstantiate;
        cu.cuGraphUpload = graphUpload;
        cu.cuGraphLaunch = graphLaunch;
        cu.cuGraphDestroy = graphDestroy;
        cu.cuGraphExecDestroy = graphExecDestroy;
        cu.cuModuleLoadData = loadModule;
        cu.cuModuleUnload = unloadModule;
        cu.cuModuleGetFunction = getFunction;
        cu.cuFuncGetAttribute = functionAttribute;
        cu.cuFuncSetAttribute = setFunctionAttribute;
        cu.cuFuncGetParamInfo = getParamInfo;
        cu.cuMemAlloc_v2 = memAlloc;
        cu.cuMemAllocManaged = memAllocManaged;
        cu.cuMemFree_v2 = memFree;
        cu.cuMemHostAlloc = memHostAlloc;
        cu.cuMemFreeHost = memFreeHost;
        cu.cuMemHostRegister_v2 = memHostRegister;
        cu.cuMemHostUnregister = memHostUnregister;
        cu.cuMemHostGetDevicePointer_v2 = memHostGetDevicePointer;
        const d = try alloc.create(Device);
        d.* = .{.driver=null,.cu=cu,.ordinal=0,.ctx=&token,.major=fake_major,.minor=fake_minor,.warp=32,.sm_count=fake_sm_count};
        return d;
    }
    fn device() !*Device {
        reset();
        return makeDevice();
    }
    fn initBackend(info: *hal.DeviceInfo) Error!H {
        const d = makeDevice() catch return error.OutOfMemory;
        info.* = .{
            .backend = .cuda,
            .api_version = 12 * 65536 + 8,
            .memory_size_bytes = mem_total_bytes,
            .max_threads_per_block = 1024,
            .shared_mem_per_block_bytes = 49152,
            .warp_size = 32,
            .matrix_accel = .nvidia_wmma,
            .has_unified_memory = false,
        };
        const name_s = "fake-cuda-device";
        @memcpy(info.name_buf[0..name_s.len], name_s);
        info.name_len = name_s.len;
        const pci_s = "0000:01:00.0";
        @memcpy(info.pci_bus_id_buf[0..pci_s.len], pci_s);
        info.pci_bus_id_len = pci_s.len;
        return d;
    }
    /// One launch of a kernel without arguments.
    fn stageLaunch(c: *Command) !void {
        try c.work.append(c.arena.allocator(), .{ .launch = .{.kernel=null,.function=&token,.grid=.{1,1,1},.block=.{1,1,1},.shared=0,.params=undefined} });
    }
    /// The completion thread drops the last references, so the test waits for them.
    fn expectAllFreed() !void {
        var n: u32 = 0;
        while (contexts_released.load(.acquire) == 0) : (n += 1) {
            if (n > 50_000_000) return error.TestUnexpectedResult;
            std.Thread.yield() catch {};
        }
        try std.testing.expectEqual(@as(i32,0),events.load(.acquire));
        try std.testing.expectEqual(@as(i32,0),streams.load(.acquire));
        try std.testing.expectEqual(@as(i32,0),device_live);
        try std.testing.expectEqual(@as(i32,0),pinned_live);
        try std.testing.expectEqual(@as(i32,0),registered_live);
        try std.testing.expectEqual(@as(i32,0),graphs_live.load(.acquire));
        try std.testing.expectEqual(@as(i32,0),graph_execs_live.load(.acquire));
    }
};
const HandlerLog = struct {
    calls: std.atomic.Value(u32) = .init(0),
    status: c_int = 999,
    event: ?H = null,
    event_value: u64 = 0,
    fn cb(ctx: ?*anyopaque,status: c_int) callconv(.c) void {
        const log = as(HandlerLog,ctx.?);
        log.status = status;
        if (log.event) |ev| log.event_value = eventValue(ev);
        _ = log.calls.fetchAdd(1,.acq_rel);
    }
};

test "cuda: commit returns before the GPU finishes, then the handler runs once and before wait returns" {
    const d = try FakeDriver.device();
    const s = try streamCreate(d);
    const ev = try eventCreate(d);
    var log: HandlerLog = .{.event=ev};
    FakeDriver.gate.store(false,.release);
    const c = try cmdBegin(s,false);
    try FakeDriver.stageLaunch(as(Command,c));
    try signalEvent(c,ev,7);
    try addCompletedHandler(c,HandlerLog.cb,&log);
    try commit(c);
    try std.testing.expectEqual(@as(u32,1),FakeDriver.launches);
    try std.testing.expectEqual(@as(u32,0),log.calls.load(.acquire));
    try std.testing.expectEqual(@as(u64,0),eventValue(ev));
    // The same stream may depend on the committed value; a value nobody committed is refused.
    const later = try cmdBegin(s,false);
    try waitEvent(later,ev,7);
    try std.testing.expectError(error.UnsupportedOperation,waitEvent(later,ev,8));
    cmdRelease(later);
    try std.testing.expectError(error.CommandBufferCommitFailed,commit(c));
    try std.testing.expectError(error.CommandBufferCommitFailed,addCompletedHandler(c,HandlerLog.cb,&log));
    FakeDriver.gate.store(true,.release);
    _ = try wait(c,0);
    try std.testing.expectEqual(@as(u32,1),log.calls.load(.acquire));
    try std.testing.expectEqual(@as(c_int,0),log.status);
    try std.testing.expectEqual(@as(u64,7),log.event_value);
    eventRelease(ev);
    streamRelease(s);
    deviceRelease(d);
    try FakeDriver.expectAllFreed();
}

test "cuda: a released command buffer still completes, and the completion thread can free the stream" {
    const d = try FakeDriver.device();
    const s = try streamCreate(d);
    var log: HandlerLog = .{};
    FakeDriver.gate.store(false,.release);
    for (0..12) |_| {
        const c = try cmdBegin(s,false);
        try FakeDriver.stageLaunch(as(Command,c));
        try addCompletedHandler(c,HandlerLog.cb,&log);
        try commit(c);
        cmdRelease(c);
    }
    streamRelease(s);
    deviceRelease(d);
    try std.testing.expectEqual(@as(u32,0),log.calls.load(.acquire));
    try std.testing.expectEqual(@as(u32,0),FakeDriver.contexts_released.load(.acquire));
    FakeDriver.gate.store(true,.release);
    try FakeDriver.expectAllFreed();
    try std.testing.expectEqual(@as(u32,12),log.calls.load(.acquire));
}

test "cuda: a GPU error reaches the handler as not terminal, fails wait and signals no event" {
    const d = try FakeDriver.device();
    const s = try streamCreate(d);
    const ev = try eventCreate(d);
    var log: HandlerLog = .{};
    FakeDriver.sync_status = 700; // CUDA_ERROR_ILLEGAL_ADDRESS
    const c = try cmdBegin(s,false);
    try signalEvent(c,ev,3);
    try addCompletedHandler(c,HandlerLog.cb,&log);
    try commit(c);
    try std.testing.expectError(error.CommandBufferExecutionFailed,wait(c,0));
    try std.testing.expect(std.mem.indexOf(u8,api.lastError(),"CUDA_ERROR_ILLEGAL_ADDRESS (700)") != null);
    try std.testing.expectEqual(@as(u32,1),log.calls.load(.acquire));
    try std.testing.expectEqual(hal.CMD_STATUS_NOT_TERMINAL,log.status);
    try std.testing.expectEqual(@as(u64,0),eventValue(ev));
    eventRelease(ev);
    streamRelease(s);
    deviceRelease(d);
    try FakeDriver.expectAllFreed();
}

test "cuda: a failed launch refuses the commit, never runs the handler and drains the stream" {
    const d = try FakeDriver.device();
    const s = try streamCreate(d);
    var log: HandlerLog = .{};
    FakeDriver.launch_status = 1;
    const c = try cmdBegin(s,false);
    try FakeDriver.stageLaunch(as(Command,c));
    try addCompletedHandler(c,HandlerLog.cb,&log);
    try std.testing.expectError(error.CommandBufferCommitFailed,commit(c));
    // The error says that nothing runs any more, so the wait comes before it.
    try std.testing.expectEqual(@as(u32,1),FakeDriver.stream_syncs);
    cmdRelease(c);
    try std.testing.expectEqual(@as(u32,1),FakeDriver.stream_syncs);
    try std.testing.expectEqual(@as(u32,0),log.calls.load(.acquire));
    streamRelease(s);
    deviceRelease(d);
    try FakeDriver.expectAllFreed();
}

test "cuda: a commit that fails part way without proof from the GPU ends as not terminal and keeps its buffers" {
    for ([_]enum { sync, push }{ .sync, .push }) |refused| {
        const d = try FakeDriver.device();
        const s = try streamCreate(d);
        const ev = try eventCreate(d);
        const b = (try bufferAlloc(d,64,.device_local)).raw;
        var log: HandlerLog = .{};
        FakeDriver.fail_launch_on_call = 2;
        switch (refused) {
            .sync => FakeDriver.stream_sync_status = 700,
            .push => FakeDriver.push_status_after_failed_launch = 700,
        }
        const c = try cmdBegin(s,false);
        setBuffer(c,b,0,0);
        try FakeDriver.stageLaunch(as(Command,c));
        try FakeDriver.stageLaunch(as(Command,c));
        try signalEvent(c,ev,3);
        try addCompletedHandler(c,HandlerLog.cb,&log);
        try commit(c);
        try std.testing.expectEqual(@as(u32,2),FakeDriver.launches);
        try std.testing.expectError(error.CommandBufferExecutionFailed,wait(c,0));
        try std.testing.expect(std.mem.indexOf(u8,api.lastError(),"CUDA_ERROR_ILLEGAL_ADDRESS (700)") != null);
        try std.testing.expectEqual(@as(u32,1),log.calls.load(.acquire));
        try std.testing.expectEqual(hal.CMD_STATUS_NOT_TERMINAL,log.status);
        try std.testing.expectEqual(@as(u64,0),eventValue(ev));
        const later = try cmdBegin(s,false);
        try std.testing.expectError(error.UnsupportedOperation,waitEvent(later,ev,3));
        cmdRelease(later);

        FakeDriver.push_status.store(0, .release);
        bufferRelease(b);
        eventRelease(ev);
        streamRelease(s);
        deviceRelease(d);
        // The stream goes with the last reference to the command.
        var n: u32 = 0;
        while (FakeDriver.streams.load(.acquire) != 0) : (n += 1) {
            if (n > 50_000_000) return error.TestUnexpectedResult;
            std.Thread.yield() catch {};
        }
        try std.testing.expectEqual(@as(u32,0),FakeDriver.device_frees);
        try std.testing.expectEqual(@as(u32,0),FakeDriver.contexts_released.load(.acquire));
    }
}

test "cuda: a completion handler cannot wait or commit on its own stream, and has no rival" {
    const Handler = struct {
        stream: H,
        wait_err: ?anyerror = null,
        commit_err: ?anyerror = null,
        queued: H,
        fn cb(ctx: ?*anyopaque,_: c_int) callconv(.c) void {
            const h = as(@This(),ctx.?);
            if (wait(h.queued,0)) |_| {} else |err| h.wait_err = err;
            const c = cmdBegin(h.stream,false) catch return;
            if (commitWait(c,0)) |_| {} else |err| h.commit_err = err;
        }
    };
    const d = try FakeDriver.device();
    const s = try streamCreate(d);
    FakeDriver.gate.store(false,.release);
    const first = try cmdBegin(s,false);
    const second = try cmdBegin(s,false);
    var h: Handler = .{.stream=s,.queued=second};
    try addCompletedHandler(first,Handler.cb,&h);
    try std.testing.expectError(error.CommandBufferCommitFailed,addCompletedHandler(first,Handler.cb,&h));
    try commit(first);
    try commit(second);
    FakeDriver.gate.store(true,.release);
    _ = try wait(first,0);
    try std.testing.expectEqual(@as(?anyerror,error.CommandBufferExecutionFailed),h.wait_err);
    try std.testing.expectEqual(@as(?anyerror,error.CommandBufferCommitFailed),h.commit_err);
    streamRelease(s);
    deviceRelease(d);
    try FakeDriver.expectAllFreed();
}

/// An ELF header and one section that covers `body` bytes after the section table.
fn fakeCubin(comptime body: usize) [@sizeOf(api.Elf64Header) + @sizeOf(api.Elf64SectionHeader) + body]u8 {
    var h = std.mem.zeroes(api.Elf64Header);
    h.e_ident[0..4].* = "\x7fELF".*;
    h.e_ident[api.elf_ei_class] = api.elf_class_64;
    h.e_ident[api.elf_ei_data] = api.elf_data_2lsb;
    h.e_machine = api.elf_machine_cuda;
    h.e_shoff = @sizeOf(api.Elf64Header);
    h.e_shentsize = @sizeOf(api.Elf64SectionHeader);
    h.e_shnum = 1;
    var sh = std.mem.zeroes(api.Elf64SectionHeader);
    sh.sh_type = api.elf_sht_progbits;
    sh.sh_offset = @sizeOf(api.Elf64Header) + @sizeOf(api.Elf64SectionHeader);
    sh.sh_size = body;
    return std.mem.toBytes(h) ++ std.mem.toBytes(sh) ++ @as([body]u8,@splat(0));
}

test "cuda: the kernels of one cubin share one module, which goes with its last kernel" {
    const d = try FakeDriver.device();
    const a = fakeCubin(8);
    const b = fakeCubin(16);
    const k1 = try compile(d,.cubin,&a,"k1",.fast);
    const k2 = try compile(d,.cubin,&a,"k2",.fast);
    try std.testing.expectEqual(@as(u32,1),FakeDriver.module_loads);
    const k3 = try compile(d,.cubin,&b,"k1",.fast);
    try std.testing.expectEqual(@as(u32,2),FakeDriver.module_loads);
    // An unknown name gives its use of the module back.
    try std.testing.expectError(error.FunctionNotFound,compile(d,.cubin,&a,"missing",.fast));
    kernelRelease(k1.raw);
    try std.testing.expectEqual(@as(i32,2),FakeDriver.modules);
    kernelRelease(k2.raw);
    try std.testing.expectEqual(@as(i32,1),FakeDriver.modules);
    kernelRelease(k3.raw);
    try std.testing.expectEqual(@as(i32,0),FakeDriver.modules);
    try std.testing.expectEqual(@as(usize,0),d.modules.items.len);
    deviceRelease(d);
    try FakeDriver.expectAllFreed();
}

test "cuda: a cubin that is cut short, foreign or asked for precise maths never reaches the driver" {
    const d = try FakeDriver.device();
    const good = fakeCubin(8);
    for (0..good.len) |n| try std.testing.expectError(error.PipelineCompileFailed,compile(d,.cubin,good[0..n],"k1",.fast));
    var foreign = good;
    foreign[@offsetOf(api.Elf64Header,"e_machine")] = 62; // x86-64
    try std.testing.expectError(error.PipelineCompileFailed,compile(d,.cubin,&foreign,"k1",.fast));
    var huge = good;
    @memset(huge[@offsetOf(api.Elf64Header,"e_shoff")..][0..8],0xff);
    try std.testing.expectError(error.PipelineCompileFailed,compile(d,.cubin,&huge,"k1",.fast));
    // Extended section numbering escape (`e_shnum == 0` with non-zero `e_shoff`) is refused.
    var ext_shnum = good;
    std.mem.writeInt(u16, ext_shnum[@offsetOf(api.Elf64Header, "e_shnum")..][0..2], 0, .little);
    try std.testing.expectError(error.PipelineCompileFailed, compile(d, .cubin, &ext_shnum, "k1", .fast));
    // Program header entry size mismatch (`e_phnum > 0` with `e_phentsize != 56`) is refused.
    var bad_phent = good;
    std.mem.writeInt(u64, bad_phent[@offsetOf(api.Elf64Header, "e_phoff")..][0..8], @sizeOf(api.Elf64Header), .little);
    std.mem.writeInt(u16, bad_phent[@offsetOf(api.Elf64Header, "e_phentsize")..][0..2], 32, .little);
    std.mem.writeInt(u16, bad_phent[@offsetOf(api.Elf64Header, "e_phnum")..][0..2], 1, .little);
    try std.testing.expectError(error.PipelineCompileFailed, compile(d, .cubin, &bad_phent, "k1", .fast));
    // Program header segment whose `[p_offset, p_offset + p_filesz)` ends past the image is refused.
    var with_ph: [@sizeOf(api.Elf64Header) + @sizeOf(api.Elf64ProgramHeader) + @sizeOf(api.Elf64SectionHeader) + 8]u8 = @splat(0);
    {
        var h = std.mem.zeroes(api.Elf64Header);
        h.e_ident[0..4].* = "\x7fELF".*;
        h.e_ident[api.elf_ei_class] = api.elf_class_64;
        h.e_ident[api.elf_ei_data] = api.elf_data_2lsb;
        h.e_machine = api.elf_machine_cuda;
        h.e_phoff = @sizeOf(api.Elf64Header);
        h.e_phentsize = @sizeOf(api.Elf64ProgramHeader);
        h.e_phnum = 1;
        h.e_shoff = @sizeOf(api.Elf64Header) + @sizeOf(api.Elf64ProgramHeader);
        h.e_shentsize = @sizeOf(api.Elf64SectionHeader);
        h.e_shnum = 1;
        var ph = std.mem.zeroes(api.Elf64ProgramHeader);
        ph.p_offset = @sizeOf(api.Elf64Header) + @sizeOf(api.Elf64ProgramHeader) + @sizeOf(api.Elf64SectionHeader);
        ph.p_filesz = 16; // 8 bytes past the end of `with_ph`
        var sh = std.mem.zeroes(api.Elf64SectionHeader);
        sh.sh_type = api.elf_sht_progbits;
        sh.sh_offset = ph.p_offset;
        sh.sh_size = 8;
        with_ph = std.mem.toBytes(h) ++ std.mem.toBytes(ph) ++ std.mem.toBytes(sh) ++ @as([8]u8, @splat(0));
    }
    try std.testing.expectError(error.PipelineCompileFailed, compile(d, .cubin, &with_ph, "k1", .fast));
    try std.testing.expectError(error.PipelineCompileFailed,compile(d,.cubin,&good,"k1",.precise));
    try std.testing.expectEqual(@as(u32,0),FakeDriver.module_loads);
    // Fixing `p_filesz` to stay in bounds allows the cubin with a program header to load.
    std.mem.writeInt(u64, with_ph[@sizeOf(api.Elf64Header) + @offsetOf(api.Elf64ProgramHeader, "p_filesz")..][0..8], 8, .little);
    const k_ok = try compile(d, .cubin, &with_ph, "k1", .fast);
    kernelRelease(k_ok.raw);
    try std.testing.expectEqual(@as(u32, 1), FakeDriver.module_loads);
    try std.testing.expectEqual(@as(i32, 0), FakeDriver.modules);
    deviceRelease(d);
    try FakeDriver.expectAllFreed();
}

test "cuda: pinned and wrapped host buffers return host pointers, unwind on failure, and call matching free" {
    const d = try FakeDriver.device();

    // Zero-length allocations and wraps are refused before calling the driver.
    var backing: [64]u8 = @splat(0);
    try std.testing.expectError(error.InvalidShape, bufferAlloc(d, 0, .host_pinned));
    try std.testing.expectError(error.InvalidShape, wrapHost(d, &backing, 0));

    // Device-local buffer calls cuMemFree_v2 on release and exposes null host_ptr.
    const dev_buf = try bufferAlloc(d, 64, .device_local);
    try std.testing.expect(dev_buf.host_ptr == null);
    try std.testing.expectEqual(@as(i32, 1), FakeDriver.device_live);
    bufferRelease(dev_buf.raw);
    try std.testing.expectEqual(@as(u32, 1), FakeDriver.device_frees);
    try std.testing.expectEqual(@as(u32, 0), FakeDriver.host_frees);
    try std.testing.expectEqual(@as(u32, 0), FakeDriver.host_unregisters);

    // Host-pinned buffer exposes non-null host_ptr and calls cuMemFreeHost on release.
    const pinned = try bufferAlloc(d, 64, .host_pinned);
    try std.testing.expect(pinned.host_ptr != null);
    try std.testing.expectEqual(@as(i32, 1), FakeDriver.pinned_live);

    // Wrapped host memory registers in place and calls cuMemHostUnregister on release.
    const wrapped = try wrapHost(d, &backing, backing.len);
    try std.testing.expectEqual(@as(i32, 1), FakeDriver.registered_live);

    bufferRelease(pinned.raw);
    try std.testing.expectEqual(@as(u32, 1), FakeDriver.host_frees);
    try std.testing.expectEqual(@as(u32, 1), FakeDriver.device_frees);
    try std.testing.expectEqual(@as(u32, 0), FakeDriver.host_unregisters);

    bufferRelease(wrapped);
    try std.testing.expectEqual(@as(u32, 1), FakeDriver.host_unregisters);
    try std.testing.expectEqual(@as(u32, 1), FakeDriver.host_frees);
    try std.testing.expectEqual(@as(u32, 1), FakeDriver.device_frees);

    // Failure in cuMemHostGetDevicePointer_v2 unwinds cuMemHostAlloc via cuMemFreeHost.
    FakeDriver.get_dev_ptr_status = 1;
    try std.testing.expectError(error.BufferAllocFailed, bufferAlloc(d, 64, .host_pinned));
    try std.testing.expectEqual(@as(u32, 2), FakeDriver.host_allocs);
    try std.testing.expectEqual(@as(u32, 2), FakeDriver.host_frees);
    try std.testing.expectEqual(@as(i32, 0), FakeDriver.pinned_live);

    // Failure in cuMemHostGetDevicePointer_v2 unwinds cuMemHostRegister_v2 via cuMemHostUnregister.
    try std.testing.expectError(error.BufferWrapFailed, wrapHost(d, &backing, backing.len));
    try std.testing.expectEqual(@as(u32, 2), FakeDriver.host_registers);
    try std.testing.expectEqual(@as(u32, 2), FakeDriver.host_unregisters);
    try std.testing.expectEqual(@as(i32, 0), FakeDriver.registered_live);

    deviceRelease(d);
    try FakeDriver.expectAllFreed();
}

test "cuda: test_driver gives every pinned buffer its own memory" {
    test_driver.install();
    defer test_driver.uninstall();
    var info: hal.DeviceInfo = .{};
    const d = try init(.{}, &info);
    const len = 1 << 20;
    const a = try bufferAlloc(d, len, .host_pinned);
    const b = try bufferAlloc(d, len, .host_pinned);
    const at_a = @intFromPtr(a.host_ptr.?);
    const at_b = @intFromPtr(b.host_ptr.?);
    try std.testing.expect(@max(at_a, at_b) - @min(at_a, at_b) >= len);
    @memset(a.host_ptr.?[0..len], 0xA5);
    @memset(b.host_ptr.?[0..len], 0x5A);
    try std.testing.expect(std.mem.allEqual(u8, a.host_ptr.?[0..len], 0xA5));
    bufferRelease(a.raw);
    bufferRelease(b.raw);
    deviceRelease(d);
    try test_driver.expectAllFreed();
}

fn fakePipeline(vt: *const hal.VTable, raw: H) device.Pipeline {
    return .{
        .vt = vt,
        .raw = raw,
        .max_tg_threads = 1024,
        .simd_width = 32,
        .static_tg_memory_bytes = null,
        .math_mode = .fast,
    };
}

fn fakeDevice(vt: *const hal.VTable, raw: H) device.Device {
    return .{
        .vt = vt,
        .raw = raw,
        .info = .{},
        .env = undefined,
    };
}

fn fakeBuffer(vt: *const hal.VTable, raw: H, len: usize) buffer.Buffer {
    return .{
        .vt = vt,
        .raw = raw,
        .ptr = null,
        .len = len,
        .domain = .device_local,
    };
}

fn fakeStream(vt: *const hal.VTable, raw: H) device.Stream {
    return .{
        .vt = vt,
        .raw = raw,
    };
}

test "cuda: launch attributes route through cuLaunchKernelEx, opt into non-portable clusters > 8, and raise dynamic shared memory above 48 KiB" {
    const d = try FakeDriver.device();
    const s = try streamCreate(d);
    const cubin = fakeCubin(8);
    const k = try compile(d, .cubin, &cubin, "k_attr", .fast);
    const kp = fakePipeline(&vtable, k.raw);

    // Non-CUDA pipeline is refused by name before dereferencing raw handle.
    var non_cuda_vt = vtable;
    non_cuda_vt.kind = .metal;
    var dummy_non_cuda: u8 = 0;
    try std.testing.expectError(error.UnsupportedOperation, setKernelLaunchAttrs(fakePipeline(&non_cuda_vt, &dummy_non_cuda), .{}));

    // Invalid partial cluster dimension is refused.
    try std.testing.expectError(error.InvalidShape, setKernelLaunchAttrs(kp, .{ .cluster_dim = .{ 8, 0, 1 } }));

    // Portable cluster (8,1,1) + PDL must NOT set NON_PORTABLE_CLUSTER_SIZE_ALLOWED.
    try setKernelLaunchAttrs(kp, .{ .cluster_dim = .{ 8, 1, 1 }, .programmatic_dependent_launch = true });
    try std.testing.expectEqual(@as(u32, 0), FakeDriver.set_attr_calls);

    // Non-portable cluster (16,1,1) (> 8 blocks) MUST opt in via cuFuncSetAttribute(14, 1).
    try setKernelLaunchAttrs(kp, .{ .cluster_dim = .{ 16, 1, 1 } });
    try std.testing.expectEqual(@as(u32, 1), FakeDriver.set_attr_calls);
    try std.testing.expectEqual(api.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, FakeDriver.last_set_attr);
    try std.testing.expectEqual(@as(c_int, 1), FakeDriver.last_set_attr_val);

    // Reset back to cluster (8,1,1) + PDL for launch tests.
    FakeDriver.set_attr_calls = 0;
    try setKernelLaunchAttrs(kp, .{ .cluster_dim = .{ 8, 1, 1 }, .programmatic_dependent_launch = true });
    try std.testing.expectEqual(@as(u32, 0), FakeDriver.set_attr_calls);

    // Grid not divisible by cluster dim is refused.
    {
        const c = try cmdBegin(s, false);
        const enc = try beginCompute(c);
        setKernel(enc, k.raw);
        launch(enc, .{ 6, 1, 1 }, .{ 256, 1, 1 });
        end(enc);
        try std.testing.expectError(error.InvalidShape, commit(c));
        cmdRelease(c);
    }

    // Valid launch raises MAX_DYNAMIC_SHARED_SIZE_BYTES once and calls cuLaunchKernelEx with both attrs.
    for (0..2) |_| {
        const c = try cmdBegin(s, false);
        const enc = try beginCompute(c);
        setKernel(enc, k.raw);
        setShared(enc, 80000, 0);
        launch(enc, .{ 8, 1, 1 }, .{ 256, 1, 1 });
        end(enc);
        _ = try commitWait(c, 0);
    }
    try std.testing.expectEqual(@as(u32, 0), FakeDriver.launches);
    try std.testing.expectEqual(@as(u32, 2), FakeDriver.launches_ex);
    try std.testing.expectEqual([3]u32{ 8, 1, 1 }, FakeDriver.last_cluster);
    try std.testing.expectEqual(@as(c_int, 1), FakeDriver.last_pdl);
    try std.testing.expectEqual(@as(u32, 1), FakeDriver.set_attr_calls);
    try std.testing.expectEqual(api.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, FakeDriver.last_set_attr);
    try std.testing.expectEqual(@as(c_int, 80000), FakeDriver.last_set_attr_val);

    kernelRelease(k.raw);
    streamRelease(s);
    deviceRelease(d);
    try FakeDriver.expectAllFreed();
}

test "cuda: bufferDeviceAddress and encodeTensorMap2D validate backend, device ownership, dtype, stride, and buffer bounds" {
    const d1 = try FakeDriver.device();
    const dev1 = fakeDevice(&vtable, d1);
    const rb1 = try bufferAlloc(d1, 16 * 16 * 4 + 64, .device_local);
    const b1 = fakeBuffer(&vtable, rb1.raw, rb1.len);

    // Non-CUDA handle refusals.
    var non_cuda_vt = vtable;
    non_cuda_vt.kind = .metal;
    var dummy_non_cuda: u8 = 0;
    const bad_dev = fakeDevice(&non_cuda_vt, &dummy_non_cuda);
    const bad_buf = fakeBuffer(&non_cuda_vt, &dummy_non_cuda, 1024);
    try std.testing.expectError(error.UnsupportedOperation, bufferDeviceAddress(bad_buf));
    try std.testing.expectError(error.UnsupportedOperation, encodeTensorMap2D(bad_dev, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, b1, 0, 16, 16, 64, 16, 16));
    try std.testing.expectError(error.UnsupportedOperation, encodeTensorMap2D(dev1, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, bad_buf, 0, 16, 16, 64, 16, 16));

    // Valid device address & valid 2D TMA tensor map with non-zero byte_offset.
    const addr = try bufferDeviceAddress(b1);
    try std.testing.expectEqual(@as(u64, 0x1000), addr);
    const tm = try encodeTensorMap2D(dev1, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, b1, 64, 16, 16, 16 * 4, 16, 16);
    try std.testing.expectEqual(@as(u64, 0x1040), tm.opaque_words[0]);
    try std.testing.expectEqual(@as(u32, 1), FakeDriver.tmap_calls);
    try std.testing.expectEqual(@as(u64, 0x1040), FakeDriver.last_tmap_addr);
    try std.testing.expectEqual(CU_TENSOR_MAP_SWIZZLE_NONE, FakeDriver.last_tmap_swizzle);
    try std.testing.expectEqual(CU_TENSOR_MAP_L2_PROMOTION_L2_256B, FakeDriver.last_tmap_l2);

    // encodeTensorMap2DEx passes explicit swizzle and L2 promotion.
    const tm_ex = try encodeTensorMap2DEx(
        dev1,
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        b1,
        64,
        32,
        16,
        32,
        16,
        16,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE,
    );
    try std.testing.expectEqual(@as(u64, 0x1040), tm_ex.opaque_words[0]);
    try std.testing.expectEqual(CU_TENSOR_MAP_SWIZZLE_128B, FakeDriver.last_tmap_swizzle);
    try std.testing.expectEqual(CU_TENSOR_MAP_L2_PROMOTION_NONE, FakeDriver.last_tmap_l2);

    // Unknown data type, zero dimension, stride < cols * elem_bytes, and out-of-bounds span are refused before calling driver.
    try std.testing.expectError(error.InvalidShape, encodeTensorMap2D(dev1, 99, b1, 0, 16, 16, 64, 16, 16));
    try std.testing.expectError(error.InvalidShape, encodeTensorMap2D(dev1, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, b1, 0, 0, 16, 64, 16, 16));
    try std.testing.expectError(error.InvalidShape, encodeTensorMap2D(dev1, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, b1, 0, 16, 16, 60, 16, 16));
    try std.testing.expectError(error.InvalidShape, encodeTensorMap2D(dev1, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, b1, 68, 16, 16, 64, 16, 16));
    try std.testing.expectEqual(@as(u32, 2), FakeDriver.tmap_calls);

    // Cross-device buffer is refused before calling driver.
    var d2_struct = d1.*;
    d2_struct.refs = .init(1);
    d2_struct.modules = .empty;
    const dev2 = fakeDevice(&vtable, &d2_struct);
    try std.testing.expectError(error.InvalidShape, encodeTensorMap2D(dev2, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, b1, 0, 16, 16, 64, 16, 16));
    try std.testing.expectEqual(@as(u32, 2), FakeDriver.tmap_calls);

    // Driver failure maps to InvalidShape (not UnsupportedOperation).
    FakeDriver.tmap_status = 1;
    try std.testing.expectError(error.InvalidShape, encodeTensorMap2D(dev1, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, b1, 0, 16, 16, 64, 16, 16));
    try std.testing.expectEqual(@as(u32, 3), FakeDriver.tmap_calls);

    bufferRelease(rb1.raw);
    deviceRelease(d1);
    try FakeDriver.expectAllFreed();
}

test "cuda: encReplayBatch captures once per fingerprint, replays via cuGraphLaunch, and cleans up on stream release" {
    const d = try FakeDriver.device();
    const s = try streamCreate(d);
    const cubin = fakeCubin(8);
    const k = try compile(d, .cubin, &cubin, "k_graph", .fast);
    try setKernelLaunchAttrs(fakePipeline(&vtable, k.raw), .{ .cluster_dim = .{ 4, 1, 1 }, .programmatic_dependent_launch = true });

    const cmds = [_]hal.ReplayCmd{
        .{
            .pso = k.raw,
            .binding_start = 0,
            .binding_count = 0,
            .barrier_before = 0,
            .use_threadgroups = 1,
            .grid = .{ 4, 1, 1 },
            .tg = .{ 128, 1, 1 },
            .tgmem_len = 80000,
            .tgmem_idx = 0,
        },
        .{
            .pso = k.raw,
            .binding_start = 0,
            .binding_count = 0,
            .barrier_before = 0,
            .use_threadgroups = 1,
            .grid = .{ 4, 1, 1 },
            .tg = .{ 128, 1, 1 },
            .tgmem_len = 0,
            .tgmem_idx = 0,
        },
    };
    const empty_binds: [1]hal.ReplayBind = undefined;

    // Replay 5 identical batches: captured + uploaded ONCE, launched 5 times via cuGraphLaunch.
    for (0..5) |_| {
        const c = try cmdBegin(s, false);
        const enc = try beginCompute(c);
        try replayBatch(enc, &cmds, cmds.len, &empty_binds, 0, null, 0, null, 0, 0);
        end(enc);
        _ = try commitWait(c, 0);
    }
    try std.testing.expectEqual(@as(u32, 1), FakeDriver.graph_captures);
    try std.testing.expectEqual(@as(u32, 1), FakeDriver.graph_uploads);
    try std.testing.expectEqual(@as(u32, 5), FakeDriver.graph_launches);
    try std.testing.expectEqual(@as(u32, 2), FakeDriver.launches_ex); // 2 kernels during the 1 capture
    try std.testing.expectEqual(@as(u32, 1), FakeDriver.set_attr_calls); // raised before capture

    // Changing grid produces a distinct fingerprint and captures a second graph.
    var cmds2 = cmds;
    cmds2[0].grid = .{ 8, 1, 1 };
    {
        const c = try cmdBegin(s, false);
        const enc = try beginCompute(c);
        try replayBatch(enc, &cmds2, cmds2.len, &empty_binds, 0, null, 0, null, 0, 0);
        end(enc);
        _ = try commitWait(c, 0);
    }
    try std.testing.expectEqual(@as(u32, 2), FakeDriver.graph_captures);
    try std.testing.expectEqual(@as(u32, 6), FakeDriver.graph_launches);

    // Invalid cluster divisibility fails closed before capture.
    var bad_cmds = cmds;
    bad_cmds[0].grid = .{ 3, 1, 1 };
    {
        const c = try cmdBegin(s, false);
        const enc = try beginCompute(c);
        try std.testing.expectError(error.InvalidShape, replayBatch(enc, &bad_cmds, 1, &empty_binds, 0, null, 0, null, 0, 0));
        end(enc);
        cmdRelease(c);
    }

    kernelRelease(k.raw);
    streamRelease(s);
    deviceRelease(d);
    try FakeDriver.expectAllFreed();
}

test "cuda: multi-stream ReplayGraph lanes validate spans, fork/join across side streams, and clean up" {
    const d = try FakeDriver.device();
    const s = try streamCreate(d);
    const qs_stream: device.Stream = .{ .vt = &vtable, .raw = s };
    const cubin = fakeCubin(8);
    const k = try compile(d, .cubin, &cubin, "k_ms", .fast);

    // Non-CUDA stream is refused.
    var non_cuda_vt = vtable;
    non_cuda_vt.kind = .metal;
    var dummy_non_cuda: u8 = 0;
    try std.testing.expectError(error.UnsupportedOperation, setNextReplayGraphLanes(.{ .vt = &non_cuda_vt, .raw = &dummy_non_cuda }, &.{}));

    // Invalid spans (lane 0, lane > MAX_GRAPH_LANES, empty range, overlapping commands, same-lane overlap) are refused.
    try std.testing.expectError(error.InvalidShape, setNextReplayGraphLanes(qs_stream, &.{.{ .fork_before_cmd = 0, .start_cmd = 0, .end_cmd = 1, .join_before_cmd = 2, .lane = 0 }}));
    try std.testing.expectError(error.InvalidShape, setNextReplayGraphLanes(qs_stream, &.{.{ .fork_before_cmd = 0, .start_cmd = 0, .end_cmd = 1, .join_before_cmd = 2, .lane = MAX_GRAPH_LANES + 1 }}));
    try std.testing.expectError(error.InvalidShape, setNextReplayGraphLanes(qs_stream, &.{.{ .fork_before_cmd = 0, .start_cmd = 1, .end_cmd = 1, .join_before_cmd = 2, .lane = 1 }}));
    try std.testing.expectError(error.InvalidShape, setNextReplayGraphLanes(qs_stream, &.{
        .{ .fork_before_cmd = 0, .start_cmd = 0, .end_cmd = 2, .join_before_cmd = 3, .lane = 1 },
        .{ .fork_before_cmd = 0, .start_cmd = 1, .end_cmd = 3, .join_before_cmd = 3, .lane = 2 },
    }));
    try std.testing.expectError(error.InvalidShape, setNextReplayGraphLanes(qs_stream, &.{
        .{ .fork_before_cmd = 0, .start_cmd = 0, .end_cmd = 1, .join_before_cmd = 3, .lane = 1 },
        .{ .fork_before_cmd = 2, .start_cmd = 2, .end_cmd = 3, .join_before_cmd = 4, .lane = 1 },
    }));

    const cmd_tpl: hal.ReplayCmd = .{
        .pso = k.raw,
        .binding_start = 0,
        .binding_count = 0,
        .barrier_before = 0,
        .use_threadgroups = 1,
        .grid = .{ 1, 1, 1 },
        .tg = .{ 32, 1, 1 },
        .tgmem_len = 0,
        .tgmem_idx = 0,
    };
    const cmds = [_]hal.ReplayCmd{ cmd_tpl, cmd_tpl, cmd_tpl, cmd_tpl, cmd_tpl };
    const empty_binds: [1]hal.ReplayBind = undefined;

    // Fork lanes 1 & 2 before cmd 1 (cmd 1 on lane 1, cmd 2 on lane 2, cmd 3 on main), join before cmd 4.
    const lanes = [_]GraphLaneSpan{
        .{ .fork_before_cmd = 1, .start_cmd = 1, .end_cmd = 2, .join_before_cmd = 4, .lane = 1 },
        .{ .fork_before_cmd = 1, .start_cmd = 2, .end_cmd = 3, .join_before_cmd = 4, .lane = 2 },
    };
    try setNextReplayGraphLanes(qs_stream, &lanes);

    for (0..3) |_| {
        const c = try cmdBegin(s, false);
        const enc = try beginCompute(c);
        try replayBatch(enc, &cmds, cmds.len, &empty_binds, 0, null, 0, null, 0, 0);
        end(enc);
        _ = try commitWait(c, 0);
    }
    try std.testing.expectEqual(@as(u32, 1), FakeDriver.graph_captures);
    try std.testing.expectEqual(@as(u32, 3), FakeDriver.graph_launches);
    try std.testing.expectEqual(@as(u32, 5), FakeDriver.launches);
    // 1 fork record + 2 side join records during capture (plus 3 completion marker records = 6 total).
    try std.testing.expectEqual(@as(u32, 6), FakeDriver.event_records);
    // 2 fork waits (lane 1, lane 2) + 2 join waits on main stream = 4 stream waits.
    try std.testing.expectEqual(@as(u32, 4), FakeDriver.stream_waits);

    kernelRelease(k.raw);
    streamRelease(s);
    deviceRelease(d);
    try FakeDriver.expectAllFreed();
}

test "cuda: replayBatch resolves kind 0 static buffer, kind 1 inline bytes, and kind 2 patch tensors with delta/span and refuses invalid patches" {
    const d = try FakeDriver.device();
    const s = try streamCreate(d);
    const cubin = fakeCubin(8);

    // 4 parameters: slot 0 = static buffer ptr (8B), slot 1 = inline u32 (4B),
    // slot 2 = buffer patch ptr (8B), slot 3 = inline patch u32 (4B).
    FakeDriver.param_sizes = &.{ 8, 4, 8, 4 };
    const k = try compile(d, .cubin, &cubin, "k_binds", .fast);
    const b_static = try bufferAlloc(d, 128, .device_local); // addr = 0x1000
    const b_patch = try bufferAlloc(d, 256, .device_local); // addr = 0x2000

    const pool = [_]u8{ 0xAA, 0xBB, 0xCC, 0xDD, 0x11, 0x22, 0x33, 0x44 };
    const inline_patch_buf = [_]u8{ 0x10, 0x20, 0x30, 0x40, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC };

    const cmds = [_]hal.ReplayCmd{.{
        .pso = k.raw,
        .binding_start = 0,
        .binding_count = 4,
        .barrier_before = 0,
        .use_threadgroups = 1,
        .grid = .{ 1, 1, 1 },
        .tg = .{ 32, 1, 1 },
        .tgmem_len = 0,
        .tgmem_idx = 0,
    }};
    const binds = [_]hal.ReplayBind{
        .{ .mtl_buf = b_static.raw, .offset_or_len = 16, .bytes_pool_off = 0, .patch_id = 0, .slot = 0, .kind = 0 },
        .{ .mtl_buf = null, .offset_or_len = 4, .bytes_pool_off = 4, .patch_id = 0, .slot = 1, .kind = 1 },
        // Buffer patch with relative delta=16 and span=8 (on top of patch byte_offset=32 => addr + 48).
        .{ .mtl_buf = null, .offset_or_len = 16, .bytes_pool_off = 8, .patch_id = 0, .slot = 2, .kind = 2 },
        // Inline patch with relative delta=4 and span=4 => inline_patch_buf[4..8].
        .{ .mtl_buf = null, .offset_or_len = 4, .bytes_pool_off = 4, .patch_id = 1, .slot = 3, .kind = 2 },
    };
    const patches = [_]hal.ReplayPatchTensor{
        .{ .mtl_buf = b_patch.raw, .byte_offset = 32, .inline_ptr = null, .inline_len = 0 },
        .{ .mtl_buf = null, .byte_offset = 0, .inline_ptr = &inline_patch_buf, .inline_len = inline_patch_buf.len },
    };

    FakeDriver.clearOps();
    {
        const c = try cmdBegin(s, false);
        const enc = try beginCompute(c);
        try replayBatch(enc, &cmds, cmds.len, &binds, binds.len, &pool, pool.len, &patches, patches.len, 0);
        end(enc);
        _ = try commitWait(c, 0);
    }
    try std.testing.expectEqual(@as(u32, 1), FakeDriver.graph_captures);
    try std.testing.expect(FakeDriver.op_log_len >= 1);
    const launch_op = FakeDriver.op_log[0];
    try std.testing.expectEqual(FakeDriver.OpKind.launch, launch_op.kind);
    try std.testing.expectEqual(@as(usize, 4), launch_op.param_count);
    const got_static_addr = std.mem.bytesToValue(u64, launch_op.param_bytes[0][0..8]);
    const got_patch_addr = std.mem.bytesToValue(u64, launch_op.param_bytes[2][0..8]);
    try std.testing.expectEqual(@as(u64, 0x1000 + 16), got_static_addr);
    try std.testing.expectEqualSlices(u8, &.{ 0x11, 0x22, 0x33, 0x44 }, launch_op.param_bytes[1][0..4]);
    try std.testing.expectEqual(@as(u64, 0x2000 + 32 + 16), got_patch_addr);
    try std.testing.expectEqualSlices(u8, &.{ 0x55, 0x66, 0x77, 0x88 }, launch_op.param_bytes[3][0..4]);

    // Refusal cases:
    // 1. Dual mtl_buf + inline_ptr on a patch tensor.
    var dual_patches = patches;
    dual_patches[0].inline_ptr = &inline_patch_buf;
    dual_patches[0].inline_len = 4;
    {
        const c = try cmdBegin(s, false);
        const enc = try beginCompute(c);
        try std.testing.expectError(error.InvalidShape, replayBatch(enc, &cmds, cmds.len, &binds, binds.len, &pool, pool.len, &dual_patches, dual_patches.len, 0));
        end(enc);
        cmdRelease(c);
    }
    // 2. Buffer patch byte_offset + delta overflow.
    var ovf_patches = patches;
    ovf_patches[0].byte_offset = std.math.maxInt(usize) - 4;
    {
        const c = try cmdBegin(s, false);
        const enc = try beginCompute(c);
        try std.testing.expectError(error.InvalidShape, replayBatch(enc, &cmds, cmds.len, &binds, binds.len, &pool, pool.len, &ovf_patches, ovf_patches.len, 0));
        end(enc);
        cmdRelease(c);
    }
    // 3. N1: negative-stride buffer patch view at end of 256-byte buffer (byte_offset=240, delta=12,
    //    baked span=16 -> off=252) MUST succeed with addr + 252 (matching qs_metal.m:1812-1815),
    //    while off == 256 (byte_offset=244, delta=12) MUST be refused with InvalidShape.
    {
        var neg_stride_patches = patches;
        neg_stride_patches[0].byte_offset = 240;
        var neg_stride_binds = binds;
        neg_stride_binds[2].offset_or_len = 12;
        neg_stride_binds[2].bytes_pool_off = 16;
        FakeDriver.clearOps();
        const c = try cmdBegin(s, false);
        const enc = try beginCompute(c);
        try replayBatch(enc, &cmds, cmds.len, &neg_stride_binds, neg_stride_binds.len, &pool, pool.len, &neg_stride_patches, neg_stride_patches.len, 0);
        end(enc);
        _ = try commitWait(c, 0);
        try std.testing.expect(FakeDriver.op_log_len >= 1);
        const got_neg_addr = std.mem.bytesToValue(u64, FakeDriver.op_log[0].param_bytes[2][0..8]);
        try std.testing.expectEqual(@as(u64, 0x2000 + 252), got_neg_addr);
    }
    var oob_buf_patches = patches;
    oob_buf_patches[0].byte_offset = 244;
    var oob_buf_binds = binds;
    oob_buf_binds[2].offset_or_len = 12;
    oob_buf_binds[2].bytes_pool_off = 4;
    {
        const c = try cmdBegin(s, false);
        const enc = try beginCompute(c);
        try std.testing.expectError(error.InvalidShape, replayBatch(enc, &cmds, cmds.len, &oob_buf_binds, oob_buf_binds.len, &pool, pool.len, &oob_buf_patches, oob_buf_patches.len, 0));
        end(enc);
        cmdRelease(c);
    }
    // 4. N2: Inline patch with inline_len=8, delta=4, span=0: `rem = inline_len - delta == 4 == k.sizes[3]`,
    //    so only the explicit `delta > 0 and span_len == 0` guard refuses it (kills mutant disabling that check).
    var span0_patches = patches;
    span0_patches[1].inline_len = 8;
    var bad_span0_binds = binds;
    bad_span0_binds[3].offset_or_len = 4;
    bad_span0_binds[3].bytes_pool_off = 0;
    {
        const c = try cmdBegin(s, false);
        const enc = try beginCompute(c);
        try std.testing.expectError(error.InvalidShape, replayBatch(enc, &cmds, cmds.len, &bad_span0_binds, bad_span0_binds.len, &pool, pool.len, &span0_patches, span0_patches.len, 0));
        end(enc);
        cmdRelease(c);
    }
    // 5. Inline patch with delta + span > inline_len.
    var bad_oob_inline = binds;
    bad_oob_inline[3].offset_or_len = 10;
    bad_oob_inline[3].bytes_pool_off = 4;
    {
        const c = try cmdBegin(s, false);
        const enc = try beginCompute(c);
        try std.testing.expectError(error.InvalidShape, replayBatch(enc, &cmds, cmds.len, &bad_oob_inline, bad_oob_inline.len, &pool, pool.len, &patches, patches.len, 0));
        end(enc);
        cmdRelease(c);
    }
    // 6. Inline patch with delta > inline_len.
    var bad_delta_inline = binds;
    bad_delta_inline[3].offset_or_len = 64;
    bad_delta_inline[3].bytes_pool_off = 4;
    {
        const c = try cmdBegin(s, false);
        const enc = try beginCompute(c);
        try std.testing.expectError(error.InvalidShape, replayBatch(enc, &cmds, cmds.len, &bad_delta_inline, bad_delta_inline.len, &pool, pool.len, &patches, patches.len, 0));
        end(enc);
        cmdRelease(c);
    }
    // 7. Empty patch (neither mtl_buf nor inline_ptr).
    var empty_patches = patches;
    empty_patches[1].inline_ptr = null;
    empty_patches[1].inline_len = 0;
    {
        const c = try cmdBegin(s, false);
        const enc = try beginCompute(c);
        try std.testing.expectError(error.InvalidShape, replayBatch(enc, &cmds, cmds.len, &binds, binds.len, &pool, pool.len, &empty_patches, empty_patches.len, 0));
        end(enc);
        cmdRelease(c);
    }

    bufferRelease(b_static.raw);
    bufferRelease(b_patch.raw);
    kernelRelease(k.raw);
    streamRelease(s);
    deviceRelease(d);
    try FakeDriver.expectAllFreed();
}

test "cuda: replayBatch applies every patch rule of the backend header" {
    const d = try FakeDriver.device();
    const s = try streamCreate(d);
    const cubin = fakeCubin(8);
    const buf = try bufferAlloc(d, 256, .device_local); // addr = 0x1000
    const table = hal.replay_patch_cases;
    for (table.cases) |case| {
        errdefer std.debug.print("case: {s}\n", .{case.name});
        FakeDriver.param_sizes = if (case.buffer_offset != null) &.{@sizeOf(u64)} else &.{table.VALUE_BYTES};
        const k = try compile(d, .cubin, &cubin, "k_patch", .fast);
        defer kernelRelease(k.raw);
        const cmds = [_]hal.ReplayCmd{.{
            .pso = k.raw,
            .binding_start = 0,
            .binding_count = 1,
            .barrier_before = 0,
            .use_threadgroups = 1,
            .grid = .{ 1, 1, 1 },
            .tg = .{ 32, 1, 1 },
            .tgmem_len = 0,
            .tgmem_idx = 0,
        }};
        const binds = [_]hal.ReplayBind{.{ .mtl_buf = null, .offset_or_len = case.offset, .bytes_pool_off = case.len, .patch_id = case.patch_id, .slot = 0, .kind = 2 }};
        const patches = [_]hal.ReplayPatchTensor{case.patch(buf.raw)};
        FakeDriver.clearOps();
        const c = try cmdBegin(s, false);
        const enc = try beginCompute(c);
        const got = replayBatch(enc, &cmds, 1, &binds, 1, null, 0, &patches, 1, 0);
        end(enc);
        const want = case.want orelse {
            defer cmdRelease(c);
            try std.testing.expectError(error.InvalidShape, got);
            continue;
        };
        got catch |err| {
            cmdRelease(c);
            return err;
        };
        _ = try commitWait(c, 0);
        const launch_op = FakeDriver.op_log[0];
        try std.testing.expectEqual(FakeDriver.OpKind.launch, launch_op.kind);
        if (case.buffer_offset != null) {
            try std.testing.expectEqual(0x1000 + @as(u64, want), std.mem.bytesToValue(u64, launch_op.param_bytes[0][0..8]));
        } else {
            try std.testing.expectEqualSlices(u8, table.source[want..][0..table.VALUE_BYTES], launch_op.param_bytes[0][0..table.VALUE_BYTES]);
        }
    }
    bufferRelease(buf.raw);
    streamRelease(s);
    deviceRelease(d);
    try FakeDriver.expectAllFreed();
}

test "cuda: replayBatch OOM at every allocation point unwinds cleanly without double-free or leak" {
    const FailAlloc = struct {
        backing: std.mem.Allocator,
        fail_at: std.atomic.Value(usize),
        count: std.atomic.Value(usize),

        fn allocator(self: *@This()) std.mem.Allocator {
            return .{
                .ptr = self,
                .vtable = &.{
                    .alloc = allocFn,
                    .resize = resizeFn,
                    .remap = remapFn,
                    .free = freeFn,
                },
            };
        }
        fn allocFn(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const idx = self.count.fetchAdd(1, .acq_rel);
            if (idx == self.fail_at.load(.acquire)) return null;
            return self.backing.rawAlloc(len, alignment, ret_addr);
        }
        fn resizeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            return self.backing.rawResize(memory, alignment, new_len, ret_addr);
        }
        fn remapFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const idx = self.count.fetchAdd(1, .acq_rel);
            if (idx == self.fail_at.load(.acquire)) return null;
            return self.backing.rawRemap(memory, alignment, new_len, ret_addr);
        }
        fn freeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.backing.rawFree(memory, alignment, ret_addr);
        }
    };

    var fa: FailAlloc = .{
        .backing = std.testing.allocator,
        .fail_at = .init(std.math.maxInt(usize)),
        .count = .init(0),
    };
    test_graph_alloc = fa.allocator();
    defer test_graph_alloc = null;

    const d = try FakeDriver.device();
    const s = try streamCreate(d);
    const cubin = fakeCubin(8);
    FakeDriver.param_sizes = &.{8};
    const k = try compile(d, .cubin, &cubin, "k_oom", .fast);
    const buf = try bufferAlloc(d, 64, .device_local);

    const cmds = [_]hal.ReplayCmd{.{
        .pso = k.raw,
        .binding_start = 0,
        .binding_count = 1,
        .barrier_before = 0,
        .use_threadgroups = 1,
        .grid = .{ 1, 1, 1 },
        .tg = .{ 32, 1, 1 },
        .tgmem_len = 0,
        .tgmem_idx = 0,
    }};
    const binds = [_]hal.ReplayBind{.{
        .mtl_buf = buf.raw,
        .offset_or_len = 0,
        .bytes_pool_off = 0,
        .patch_id = 0,
        .slot = 0,
        .kind = 0,
    }};

    var fail_idx: usize = 0;
    while (true) : (fail_idx += 1) {
        if (fail_idx > 64) return error.TestUnexpectedResult;
        fa.count.store(0, .release);
        fa.fail_at.store(fail_idx, .release);
        const c = try cmdBegin(s, false);
        const enc = try beginCompute(c);
        const res = replayBatch(enc, &cmds, cmds.len, &binds, binds.len, null, 0, null, 0, 0);
        fa.fail_at.store(std.math.maxInt(usize), .release);
        if (res) |_| {
            end(enc);
            _ = try commitWait(c, 0);
            break;
        } else |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            end(enc);
            cmdRelease(c);
            try std.testing.expectEqual(@as(i32, 0), FakeDriver.graphs_live.load(.acquire));
        }
    }
    // Must have exercised scratch, s.graphs.ensureUnusedCapacity, CapturedGraph, k_owned, b_owned, and c.work.
    try std.testing.expect(fail_idx >= 5);

    bufferRelease(buf.raw);
    kernelRelease(k.raw);
    streamRelease(s);
    deviceRelease(d);
    try FakeDriver.expectAllFreed();
}

test "cuda: replayBatch multi-stream op_log verifies exact fork/extra/join stream order, PDL flags, end-of-graph join, and all validateGraphLanes refusals" {
    const d = try FakeDriver.device();
    const s = try streamCreate(d);
    const s_ptr = as(Stream, s);
    const qs_stream: device.Stream = .{ .vt = &vtable, .raw = s };
    const cubin = fakeCubin(8);

    // Distinct kernels per command so op_log proves exact command placement and order.
    var ks: [6]hal.CompiledKernel = undefined;
    const names = [_][:0]const u8{ "k0", "k1", "k2", "k3", "k4", "k5" };
    for (&ks, names) |*slot, name| {
        slot.* = try compile(d, .cubin, &cubin, name, .fast);
        try setKernelLaunchAttrs(fakePipeline(&vtable, slot.raw), .{ .programmatic_dependent_launch = true });
    }

    // B3 + B4e: complete validateGraphLanes refusal matrix.
    // 1. fork_before_cmd > start_cmd
    try std.testing.expectError(error.InvalidShape, setNextReplayGraphLanes(qs_stream, &.{
        .{ .fork_before_cmd = 2, .start_cmd = 1, .end_cmd = 2, .join_before_cmd = 3, .lane = 1 },
    }));
    // 2. end_cmd > join_before_cmd
    try std.testing.expectError(error.InvalidShape, setNextReplayGraphLanes(qs_stream, &.{
        .{ .fork_before_cmd = 0, .start_cmd = 1, .end_cmd = 3, .join_before_cmd = 2, .lane = 1 },
    }));
    // 3. extra_wait_after_cmd >= start_cmd
    try std.testing.expectError(error.InvalidShape, setNextReplayGraphLanes(qs_stream, &.{
        .{ .fork_before_cmd = 0, .start_cmd = 1, .end_cmd = 3, .join_before_cmd = 4, .lane = 1, .extra_wait_after_cmd = 1, .extra_wait_before_cmd = 2 },
    }));
    // 4. extra_wait_after_cmd < fork_before_cmd
    try std.testing.expectError(error.InvalidShape, setNextReplayGraphLanes(qs_stream, &.{
        .{ .fork_before_cmd = 1, .start_cmd = 2, .end_cmd = 4, .join_before_cmd = 5, .lane = 1, .extra_wait_after_cmd = 0, .extra_wait_before_cmd = 3 },
    }));
    // 5. extra_wait_before_cmd < start_cmd
    try std.testing.expectError(error.InvalidShape, setNextReplayGraphLanes(qs_stream, &.{
        .{ .fork_before_cmd = 0, .start_cmd = 2, .end_cmd = 4, .join_before_cmd = 5, .lane = 1, .extra_wait_after_cmd = 1, .extra_wait_before_cmd = 1 },
    }));
    // 6. extra_wait_before_cmd >= end_cmd
    try std.testing.expectError(error.InvalidShape, setNextReplayGraphLanes(qs_stream, &.{
        .{ .fork_before_cmd = 0, .start_cmd = 1, .end_cmd = 3, .join_before_cmd = 4, .lane = 1, .extra_wait_after_cmd = 0, .extra_wait_before_cmd = 3 },
    }));
    // 7. Half-specified extra wait (only after or only before set)
    try std.testing.expectError(error.InvalidShape, setNextReplayGraphLanes(qs_stream, &.{
        .{ .fork_before_cmd = 0, .start_cmd = 1, .end_cmd = 3, .join_before_cmd = 4, .lane = 1, .extra_wait_after_cmd = 0 },
    }));
    try std.testing.expectError(error.InvalidShape, setNextReplayGraphLanes(qs_stream, &.{
        .{ .fork_before_cmd = 0, .start_cmd = 1, .end_cmd = 3, .join_before_cmd = 4, .lane = 1, .extra_wait_before_cmd = 2 },
    }));
    // 8. B3 counterexample: extra_wait_after_cmd lies inside another lane's [start_cmd, end_cmd), in both span orders.
    const b3_a: GraphLaneSpan = .{ .fork_before_cmd = 0, .start_cmd = 1, .end_cmd = 4, .join_before_cmd = 6, .lane = 1, .extra_wait_after_cmd = 0, .extra_wait_before_cmd = 2 };
    const b3_b: GraphLaneSpan = .{ .fork_before_cmd = 0, .start_cmd = 0, .end_cmd = 1, .join_before_cmd = 2, .lane = 2 };
    try std.testing.expectError(error.InvalidShape, setNextReplayGraphLanes(qs_stream, &.{ b3_a, b3_b }));
    try std.testing.expectError(error.InvalidShape, setNextReplayGraphLanes(qs_stream, &.{ b3_b, b3_a }));

    var cmds: [6]hal.ReplayCmd = undefined;
    for (&cmds, ks) |*cmd_slot, k_item| {
        cmd_slot.* = .{
            .pso = k_item.raw,
            .binding_start = 0,
            .binding_count = 0,
            .barrier_before = 0,
            .use_threadgroups = 1,
            .grid = .{ 1, 1, 1 },
            .tg = .{ 32, 1, 1 },
            .tgmem_len = 0,
            .tgmem_idx = 0,
        };
    }
    const empty_binds: [1]hal.ReplayBind = undefined;

    // 9. B4e: join_before_cmd > n_cmds reached via replayBatch.
    try setNextReplayGraphLanes(qs_stream, &.{
        .{ .fork_before_cmd = 0, .start_cmd = 1, .end_cmd = 2, .join_before_cmd = 7, .lane = 1 },
    });
    {
        const c = try cmdBegin(s, false);
        const enc = try beginCompute(c);
        try std.testing.expectError(error.InvalidShape, replayBatch(enc, &cmds, cmds.len, &empty_binds, 0, null, 0, null, 0, 0));
        end(enc);
        cmdRelease(c);
    }

    // B4 + B4a: 6 commands with:
    // - cmd 0: main stream (PDL=1), followed by extra_ev[0] record on main
    // - lane 1: fork=0, start=1, end=4, join=4, first_plain=true, disable_pdl=false, extra_after=0, extra_before=2
    //   -> cmd 1 on side1 (PDL=0 via first_plain), extra_wait on side1, cmd 2 on side1 (PDL=1), cmd 3 on side1 (PDL=1), join_ev[0] record
    // - join lane 1 on main before cmd 4
    // - lane 2: fork=4, start=4, end=6, join=6 (end-of-graph join == n_cmds!), disable_pdl=true, first_plain=false
    //   -> cmd 4 on side2 (PDL=0 via disable_pdl), cmd 5 on side2 (PDL=0 via disable_pdl), join_ev[1] record, end-of-graph join wait on main!
    const lanes = [_]GraphLaneSpan{
        .{
            .fork_before_cmd = 0,
            .start_cmd = 1,
            .end_cmd = 4,
            .join_before_cmd = 4,
            .lane = 1,
            .extra_wait_after_cmd = 0,
            .extra_wait_before_cmd = 2,
            .first_plain = true,
            .disable_pdl = false,
        },
        .{
            .fork_before_cmd = 4,
            .start_cmd = 4,
            .end_cmd = 6,
            .join_before_cmd = 6,
            .lane = 2,
            .first_plain = false,
            .disable_pdl = true,
        },
    };
    try setNextReplayGraphLanes(qs_stream, &lanes);
    FakeDriver.clearOps();
    {
        const c = try cmdBegin(s, false);
        const enc = try beginCompute(c);
        try replayBatch(enc, &cmds, cmds.len, &empty_binds, 0, null, 0, null, 0, 0);
        end(enc);
        _ = try commitWait(c, 0);
    }

    const cap = s_ptr.capture_stream.?;
    const side1 = s_ptr.capture_side_streams[0].?;
    const side2 = s_ptr.capture_side_streams[1].?;
    const fork_ev = s_ptr.capture_fork_ev.?;
    const extra1 = s_ptr.capture_extra_evs[0].?;
    const join1 = s_ptr.capture_join_evs[0].?;
    const join2 = s_ptr.capture_join_evs[1].?;
    var fn_h: [6]H = undefined;
    for (&fn_h, ks) |*dst, k_item| dst.* = as(Kernel, k_item.raw).function;

    // Expect exact 16 capture operations (plus 1 final completion marker record on s_ptr.raw = 17).
    try std.testing.expectEqual(@as(usize, 17), FakeDriver.op_log_len);
    const ops = FakeDriver.op_log[0..16];
    const Expected = struct { kind: FakeDriver.OpKind, stream: H, handle: H, pdl: c_int = 0 };
    const want = [_]Expected{
        // i=0: fork lane 1
        .{ .kind = .event_record, .stream = cap, .handle = fork_ev },
        .{ .kind = .stream_wait, .stream = side1, .handle = fork_ev },
        // cmd 0 on main (PDL=1) + extra record
        .{ .kind = .launch_ex, .stream = cap, .handle = fn_h[0], .pdl = 1 },
        .{ .kind = .event_record, .stream = cap, .handle = extra1 },
        // i=1: cmd 1 on side1 (first_plain -> plain launch, PDL=0)
        .{ .kind = .launch, .stream = side1, .handle = fn_h[1], .pdl = 0 },
        // i=2: extra wait on side1 + cmd 2 on side1 (PDL=1)
        .{ .kind = .stream_wait, .stream = side1, .handle = extra1 },
        .{ .kind = .launch_ex, .stream = side1, .handle = fn_h[2], .pdl = 1 },
        // i=3: cmd 3 on side1 (PDL=1) + join1 record
        .{ .kind = .launch_ex, .stream = side1, .handle = fn_h[3], .pdl = 1 },
        .{ .kind = .event_record, .stream = side1, .handle = join1 },
        // i=4: join lane 1 on cap, then fork lane 2, then cmd 4 on side2 (disable_pdl -> plain launch, PDL=0)
        .{ .kind = .stream_wait, .stream = cap, .handle = join1 },
        .{ .kind = .event_record, .stream = cap, .handle = fork_ev },
        .{ .kind = .stream_wait, .stream = side2, .handle = fork_ev },
        .{ .kind = .launch, .stream = side2, .handle = fn_h[4], .pdl = 0 },
        // i=5: cmd 5 on side2 (disable_pdl -> plain launch, PDL=0) + join2 record
        .{ .kind = .launch, .stream = side2, .handle = fn_h[5], .pdl = 0 },
        .{ .kind = .event_record, .stream = side2, .handle = join2 },
        // end-of-graph join (join_before_cmd == n_cmds == 6)
        .{ .kind = .stream_wait, .stream = cap, .handle = join2 },
    };
    for (want, ops) |w, got| {
        try std.testing.expectEqual(w.kind, got.kind);
        try std.testing.expectEqual(w.stream, got.stream);
        try std.testing.expectEqual(w.handle, got.handle);
        try std.testing.expectEqual(w.pdl, got.pdl);
    }

    for (ks) |k_item| kernelRelease(k_item.raw);
    streamRelease(s);
    deviceRelease(d);
    try FakeDriver.expectAllFreed();
}

test "cuda: only spans with high_priority run on a priority stream, and only their graph uses node priorities" {
    const d = try FakeDriver.device();
    const s = try streamCreate(d);
    const cubin = fakeCubin(8);
    const k = try compile(d, .cubin, &cubin, "k_prio", .fast);
    const cmd: hal.ReplayCmd = .{ .pso = k.raw, .binding_start = 0, .binding_count = 0, .barrier_before = 0, .use_threadgroups = 1, .grid = .{ 1, 1, 1 }, .tg = .{ 32, 1, 1 }, .tgmem_len = 0, .tgmem_idx = 0 };
    const cmds = [_]hal.ReplayCmd{ cmd, cmd, cmd };
    const no_binds: [1]hal.ReplayBind = undefined;

    for ([_]bool{ false, true }) |high| {
        // Both spans use lane 1, one after the other.
        try setNextReplayGraphLanes(fakeStream(&vtable, s), &.{
            .{ .fork_before_cmd = 0, .start_cmd = 0, .end_cmd = 1, .join_before_cmd = 1, .lane = 1 },
            .{ .fork_before_cmd = 1, .start_cmd = 1, .end_cmd = 2, .join_before_cmd = 2, .lane = 1, .high_priority = high },
        });
        FakeDriver.clearOps();
        const c = try cmdBegin(s, false);
        try replayBatch(try beginCompute(c), &cmds, cmds.len, &no_binds, 0, null, 0, null, 0, 0);
        _ = try commitWait(c, 0);

        try std.testing.expectEqual(@as(u64, if (high) 8 else 0), FakeDriver.last_instantiate_flags);
        try std.testing.expectEqual(high, as(Stream, s).capture_priority_streams[0] != null);
        var launched: [3]c_int = undefined;
        var joined: [2]c_int = undefined;
        var n_launched: usize = 0;
        var n_joined: usize = 0;
        for (FakeDriver.op_log[0..FakeDriver.op_log_len]) |op| {
            const priority = as(FakeDriver.FakeStream, op.stream).priority;
            if (op.kind == .launch) {
                launched[n_launched] = priority;
                n_launched += 1;
            } else if (op.kind == .event_record and op.handle == as(Stream, s).capture_join_evs[0].?) {
                joined[n_joined] = priority;
                n_joined += 1;
            }
        }
        const want: c_int = if (high) -5 else 0;
        try std.testing.expectEqual([3]c_int{ 0, want, 0 }, launched);
        try std.testing.expectEqual([2]c_int{ 0, want }, joined);
    }

    kernelRelease(k.raw);
    streamRelease(s);
    deviceRelease(d);
    try FakeDriver.expectAllFreed();
}

test "cuda: replayBatch invalidates fast cache on attrs_epoch bump and recaptures when lanes are staged after serial capture" {
    const d = try FakeDriver.device();
    const s = try streamCreate(d);
    const qs_stream: device.Stream = .{ .vt = &vtable, .raw = s };
    const cubin = fakeCubin(8);
    const k = try compile(d, .cubin, &cubin, "k_inv", .fast);
    const kp = fakePipeline(&vtable, k.raw);

    const cmds = [_]hal.ReplayCmd{
        .{ .pso = k.raw, .binding_start = 0, .binding_count = 0, .barrier_before = 0, .use_threadgroups = 1, .grid = .{ 1, 1, 1 }, .tg = .{ 32, 1, 1 }, .tgmem_len = 0, .tgmem_idx = 0 },
        .{ .pso = k.raw, .binding_start = 0, .binding_count = 0, .barrier_before = 0, .use_threadgroups = 1, .grid = .{ 1, 1, 1 }, .tg = .{ 32, 1, 1 }, .tgmem_len = 0, .tgmem_idx = 0 },
    };
    const empty_binds: [1]hal.ReplayBind = undefined;

    // 1. Capture serially with PDL=false; second replay hits fast cache.
    for (0..2) |_| {
        const c = try cmdBegin(s, false);
        const enc = try beginCompute(c);
        try replayBatch(enc, &cmds, cmds.len, &empty_binds, 0, null, 0, null, 0, 0);
        end(enc);
        _ = try commitWait(c, 0);
    }
    try std.testing.expectEqual(@as(u32, 1), FakeDriver.graph_captures);
    try std.testing.expectEqual(@as(u32, 2), FakeDriver.launches);
    try std.testing.expectEqual(@as(u32, 0), FakeDriver.launches_ex);

    // 2. Bumping launch attributes must invalidate fast cache and trigger a new capture with PDL=true.
    try setKernelLaunchAttrs(kp, .{ .programmatic_dependent_launch = true });
    {
        const c = try cmdBegin(s, false);
        const enc = try beginCompute(c);
        try replayBatch(enc, &cmds, cmds.len, &empty_binds, 0, null, 0, null, 0, 0);
        end(enc);
        _ = try commitWait(c, 0);
    }
    try std.testing.expectEqual(@as(u32, 2), FakeDriver.graph_captures);
    try std.testing.expectEqual(@as(u32, 2), FakeDriver.launches_ex);
    try std.testing.expectEqual(@as(c_int, 1), FakeDriver.last_pdl);

    // 3. Staging lanes for the EXACT same batch must bypass fast cache and recapture with side streams.
    FakeDriver.clearOps();
    try setNextReplayGraphLanes(qs_stream, &.{
        .{ .fork_before_cmd = 0, .start_cmd = 0, .end_cmd = 1, .join_before_cmd = 2, .lane = 1 },
    });
    {
        const c = try cmdBegin(s, false);
        const enc = try beginCompute(c);
        try replayBatch(enc, &cmds, cmds.len, &empty_binds, 0, null, 0, null, 0, 0);
        end(enc);
        _ = try commitWait(c, 0);
    }
    try std.testing.expectEqual(@as(u32, 3), FakeDriver.graph_captures);
    try std.testing.expect(FakeDriver.stream_waits >= 2); // fork wait + join wait

    kernelRelease(k.raw);
    streamRelease(s);
    deviceRelease(d);
    try FakeDriver.expectAllFreed();
}

test "cuda: replayBatch unwinds failed mid-capture launch cleanly and recovers on subsequent capture" {
    const d = try FakeDriver.device();
    const s = try streamCreate(d);
    const cubin = fakeCubin(8);
    const k = try compile(d, .cubin, &cubin, "k_fail", .fast);

    const cmds = [_]hal.ReplayCmd{
        .{ .pso = k.raw, .binding_start = 0, .binding_count = 0, .barrier_before = 0, .use_threadgroups = 1, .grid = .{ 1, 1, 1 }, .tg = .{ 32, 1, 1 }, .tgmem_len = 0, .tgmem_idx = 0 },
        .{ .pso = k.raw, .binding_start = 0, .binding_count = 0, .barrier_before = 0, .use_threadgroups = 1, .grid = .{ 1, 1, 1 }, .tg = .{ 32, 1, 1 }, .tgmem_len = 0, .tgmem_idx = 0 },
    };
    const empty_binds: [1]hal.ReplayBind = undefined;

    // Fail on the 2nd launch inside capture: must end capture and destroy partial raw graph.
    FakeDriver.fail_launch_on_call = 2;
    {
        const c = try cmdBegin(s, false);
        const enc = try beginCompute(c);
        try std.testing.expectError(error.CommandBufferCommitFailed, replayBatch(enc, &cmds, cmds.len, &empty_binds, 0, null, 0, null, 0, 0));
        end(enc);
        cmdRelease(c);
    }
    try std.testing.expectEqual(@as(u32, 1), FakeDriver.graph_captures);
    try std.testing.expectEqual(@as(u32, 1), FakeDriver.graph_end_captures);
    try std.testing.expectEqual(@as(u32, 1), FakeDriver.graph_destroys);
    try std.testing.expectEqual(@as(i32, 0), FakeDriver.graphs_live.load(.acquire));
    try std.testing.expectEqual(@as(i32, 0), FakeDriver.graph_execs_live.load(.acquire));

    // Next replay after clearing failure captures and executes cleanly.
    FakeDriver.fail_launch_on_call = 0;
    {
        const c = try cmdBegin(s, false);
        const enc = try beginCompute(c);
        try replayBatch(enc, &cmds, cmds.len, &empty_binds, 0, null, 0, null, 0, 0);
        end(enc);
        _ = try commitWait(c, 0);
    }
    try std.testing.expectEqual(@as(u32, 2), FakeDriver.graph_captures);
    try std.testing.expectEqual(@as(u32, 1), FakeDriver.graph_launches);

    kernelRelease(k.raw);
    streamRelease(s);
    deviceRelease(d);
    try FakeDriver.expectAllFreed();
}

test "cuda: cached graph retains referenced kernels and buffers past caller and stream release until command completion" {
    const d = try FakeDriver.device();
    const s = try streamCreate(d);
    const cubin = fakeCubin(8);
    FakeDriver.param_sizes = &.{8};
    const k = try compile(d, .cubin, &cubin, "k_ret", .fast);
    const buf = try bufferAlloc(d, 64, .device_local);

    const cmds = [_]hal.ReplayCmd{.{
        .pso = k.raw,
        .binding_start = 0,
        .binding_count = 1,
        .barrier_before = 0,
        .use_threadgroups = 1,
        .grid = .{ 1, 1, 1 },
        .tg = .{ 32, 1, 1 },
        .tgmem_len = 0,
        .tgmem_idx = 0,
    }};
    const binds = [_]hal.ReplayBind{.{
        .mtl_buf = buf.raw,
        .offset_or_len = 0,
        .bytes_pool_off = 0,
        .patch_id = 0,
        .slot = 0,
        .kind = 0,
    }};

    FakeDriver.gate.store(false, .release);
    const c = try cmdBegin(s, false);
    const enc = try beginCompute(c);
    try replayBatch(enc, &cmds, cmds.len, &binds, binds.len, null, 0, null, 0, 0);
    end(enc);
    try commit(c);

    // Caller drops kernel, buffer, stream, and command while execution is still gated.
    kernelRelease(k.raw);
    bufferRelease(buf.raw);
    streamRelease(s);
    cmdRelease(c);
    deviceRelease(d);

    try std.testing.expectEqual(@as(i32, 1), FakeDriver.device_live);
    try std.testing.expectEqual(@as(i32, 1), FakeDriver.modules);
    try std.testing.expectEqual(@as(i32, 1), FakeDriver.graph_execs_live.load(.acquire));

    // Releasing the completion gate drains the command and frees graph, kernel, buffer, stream, and device.
    FakeDriver.gate.store(true, .release);
    try FakeDriver.expectAllFreed();
    try std.testing.expectEqual(@as(i32, 0), FakeDriver.modules);
}

test "cuda: memGetInfo, checked StreamWork.copyIn, streamSynchronize, GpuEvent, and RAII HostRegistration enforce backend/device/bounds checks" {
    const d1 = try FakeDriver.device();
    const dev1 = fakeDevice(&vtable, d1);
    const s1_raw = try streamCreate(d1);
    const s1: device.Stream = .{ .vt = &vtable, .raw = s1_raw };
    const rb1 = try bufferAlloc(d1, 64, .device_local); // addr = 0x1000
    const b1 = fakeBuffer(&vtable, rb1.raw, rb1.len);

    var non_cuda_vt = vtable;
    non_cuda_vt.kind = .metal;
    var dummy_non_cuda: u8 = 0;
    const bad_dev = fakeDevice(&non_cuda_vt, &dummy_non_cuda);
    const bad_buf = fakeBuffer(&non_cuda_vt, &dummy_non_cuda, 64);

    // Point 3 (#2216 B1): querying memGetInfo ONCE before allocating fixed buffers observes full
    // pre-load free VRAM; a subsequent bufferAlloc lowers live free bytes so querying after would
    // double-count fixed allocations against fixed.loadBytes().
    FakeDriver.mem_free_bytes = 24 * 1024 * 1024 * 1024;
    FakeDriver.mem_total_bytes = 32 * 1024 * 1024 * 1024;
    const mi_before = try memGetInfo(dev1);
    try std.testing.expectEqual(@as(usize, 24 * 1024 * 1024 * 1024), mi_before.free_bytes);
    try std.testing.expectEqual(@as(usize, 32 * 1024 * 1024 * 1024), mi_before.total_bytes);
    const fixed_alloc = try bufferAlloc(d1, 4 * 1024 * 1024 * 1024, .device_local);
    const mi_after = try memGetInfo(dev1);
    try std.testing.expectEqual(@as(usize, 20 * 1024 * 1024 * 1024), mi_after.free_bytes);
    bufferRelease(fixed_alloc.raw);

    // B6: checked (Buffer, offset) StreamWork.copyIn validates handles, device ownership, and bounds.
    var payload: [16]u8 = @splat(0x5a);
    try std.testing.expectError(error.UnsupportedOperation, StreamWork.init(fakeStream(&non_cuda_vt, &dummy_non_cuda)));
    var work = try StreamWork.init(s1);
    try work.copyIn(b1, 16, &payload);
    try std.testing.expectEqual(@as(u32, 1), FakeDriver.h2d_calls);
    try std.testing.expectEqual(@as(u64, 0x1000 + 16), FakeDriver.last_h2d_addr);
    try std.testing.expectEqual(@as(usize, 16), FakeDriver.last_h2d_len);
    try std.testing.expectEqual(@as(u32, 0), FakeDriver.stream_syncs);

    // Out-of-bounds, non-CUDA buffer, and cross-device buffer are all refused before calling driver.
    try std.testing.expectError(error.InvalidShape, work.copyIn(b1, 56, &payload));
    try std.testing.expectError(error.InvalidShape, work.copyIn(b1, 65, payload[0..0]));
    try std.testing.expectError(error.UnsupportedOperation, work.copyIn(bad_buf, 0, &payload));
    var d2_struct = d1.*;
    d2_struct.refs = .init(1);
    d2_struct.modules = .empty;
    var s2_struct = as(Stream, s1_raw).*;
    s2_struct.d = &d2_struct;
    var work2: StreamWork = .{ .stream = &s2_struct };
    try std.testing.expectError(error.InvalidShape, work2.copyIn(b1, 0, &payload));
    try std.testing.expectEqual(@as(u32, 1), FakeDriver.h2d_calls);

    // S1: GpuEvent.isComplete returns true (0), false (CUDA_ERROR_NOT_READY=600), and errors on failure (700).
    var ev = try GpuEvent.init(dev1);
    try ev.record(s1);
    try ev.waitOnStream(s1);
    try std.testing.expectEqual(@as(u32, 1), FakeDriver.stream_waits);
    try std.testing.expect(try ev.isComplete());
    FakeDriver.event_query_status = 600;
    try std.testing.expect(!(try ev.isComplete()));
    FakeDriver.event_query_status = 700;
    try std.testing.expectError(error.CommandBufferExecutionFailed, ev.isComplete());
    FakeDriver.event_query_status = 0;
    try ev.synchronize();
    try streamSynchronize(s1);
    try std.testing.expectEqual(@as(u32, 1), FakeDriver.stream_syncs);

    // S6: RAII HostRegistration retains device, unregisters in deinit, and refuses non-CUDA or 0-len.
    try std.testing.expectError(error.UnsupportedOperation, HostRegistration.init(bad_dev, &payload, payload.len));
    try std.testing.expectError(error.InvalidShape, HostRegistration.init(dev1, &payload, 0));
    var reg = try HostRegistration.init(dev1, &payload, payload.len);
    try std.testing.expectEqual(@as(i32, 1), FakeDriver.registered_live);
    reg.deinit();
    try std.testing.expectEqual(@as(i32, 0), FakeDriver.registered_live);

    work.deinit();
    ev.deinit();
    bufferRelease(rb1.raw);
    streamRelease(s1_raw);
    deviceRelease(d1);
    try FakeDriver.expectAllFreed();
}

/// Every public call that puts work on a compute stream, except a commit.
const StreamCall = enum {
    copyFromHost,
    copyToHost,
    copyIn,
    fill,
    record,
    waitOnStream,
    launchPinned,

    const Target = struct { stream: device.Stream, buf: buffer.Buffer, work: *StreamWork, event: *const GpuEvent, pinned: *PinnedGraph };

    fn run(call: StreamCall, t: Target) Error!void {
        var host: [16]u8 = @splat(0);
        switch (call) {
            .copyFromHost => try t.buf.copyFromHost(t.stream, 0, &host),
            .copyToHost => try t.buf.copyToHost(t.stream, &host, 0),
            .copyIn => try t.work.copyIn(t.buf, 0, &host),
            .fill => try t.work.fill(t.buf, 0, 0, host.len),
            .record => try t.event.record(t.stream),
            .waitOnStream => try t.event.waitOnStream(t.stream),
            .launchPinned => try t.pinned.launch(t.event),
        }
    }
    fn logged(call: StreamCall) FakeDriver.OpKind {
        return switch (call) {
            .copyFromHost, .copyIn => .copy_in,
            .copyToHost => .copy_out,
            .fill => .fill,
            .record, .launchPinned => .event_record,
            .waitOnStream => .stream_wait,
        };
    }
};

/// Captures a graph of one launch of `kernel` and pins it. The command buffer is never committed.
fn pinOneLaunch(s: H, kernel: H) !PinnedGraph {
    var cb = try encoder.CommandBuffer.begin(fakeStream(&vtable, s), false);
    defer cb.release();
    return pinOneLaunchIn(&cb, kernel, &.{});
}

/// The same in a command buffer of the caller, which holds `holds`.
fn pinOneLaunchIn(cb: *encoder.CommandBuffer, kernel: H, holds: []const *Hold) !PinnedGraph {
    var enc = try cb.beginCompute();
    defer enc.end();
    for (holds) |h| try enc.addHold(h);
    try replayOneLaunch(enc.raw.?, kernel);
    return .init(&enc);
}

fn replayOneLaunch(c: H, kernel: H) !void {
    const cmd = [_]hal.ReplayCmd{.{ .pso = kernel, .binding_start = 0, .binding_count = 0, .barrier_before = 0, .use_threadgroups = 1, .grid = .{ 1, 1, 1 }, .tg = .{ 32, 1, 1 }, .tgmem_len = 0, .tgmem_idx = 0 }};
    const no_binds: [1]hal.ReplayBind = undefined;
    try replayBatch(c, &cmd, 1, &no_binds, 0, null, 0, null, 0, 0);
}

test "cuda: the pool never hands out a buffer of a pinned graph before the GPU is proven done" {
    const MemPool = @import("../pool.zig").MemPool;
    const MemoryLedger = @import("../device_facts.zig").MemoryLedger;
    for ([_]bool{ true, false }) |proven| {
        const d = try FakeDriver.device();
        const s = try streamCreate(d);
        const stream = fakeStream(&vtable, s);
        const cubin = fakeCubin(8);
        const k = try compile(d, .cubin, &cubin, "k_pin", .fast);
        var ledger = MemoryLedger.init(std.math.maxInt(u64));
        defer ledger.deinit();
        const hc = try HoldContext.createForQueue(s, null, null, null, &ledger);
        var dev = fakeDevice(&vtable, d);
        dev.info.backend = .cuda;
        var pool = try MemPool.initWithHoldContext(std.testing.allocator, dev, stream, hc);
        var done = try GpuEvent.init(dev);

        const first = try pool.acquire(4096);
        const slab = first.buf.ownerHold().?;
        var pinned = pin: {
            var cb = try encoder.CommandBuffer.beginWithHoldContext(stream, false, hc);
            defer cb.release();
            break :pin try pinOneLaunchIn(&cb, k.raw, &.{slab});
        };
        pool.release(first);
        try pinned.launch(&done);
        const during = try pool.acquire(4096);
        try std.testing.expect(during.buf.ownerHold().? != slab);

        if (!proven) FakeDriver.stream_sync_status = 700;
        const graph = pinned.graph;
        const epoch = hc.dropEpoch();
        pinned.deinit();
        try std.testing.expect(hc.dropEpoch() > epoch); // Threads that wait for reuse wake up.
        const after = try pool.acquire(4096);
        try std.testing.expectEqual(proven, after.buf.ownerHold().? == slab);
        if (!proven) try std.testing.expectError(error.CommandBufferExecutionFailed, slab.waitForReuse());

        pool.release(during);
        pool.release(after);
        pool.deinit();
        if (!proven) {
            try std.testing.expect(slab.releaseGpu());
            release(graph);
        }
        hc.destroy();
        done.deinit();
        kernelRelease(k.raw);
        streamRelease(s);
        deviceRelease(d);
        try FakeDriver.expectAllFreed();
    }
}

/// A pool on a stream of the fake driver.
const PoolRig = struct {
    const MemPool = @import("../pool.zig").MemPool;
    const PooledBuf = @import("../pool.zig").PooledBuf;
    const MemoryLedger = @import("../device_facts.zig").MemoryLedger;

    d: *Device,
    stream: device.Stream,
    ledger: MemoryLedger,
    hc: *HoldContext,
    pool: MemPool,
    taken_buf: [4]PooledBuf,
    taken: std.ArrayList(PooledBuf),

    fn init(rig: *PoolRig) !void {
        rig.taken = .initBuffer(&rig.taken_buf);
        rig.d = try FakeDriver.device();
        rig.stream = fakeStream(&vtable, try streamCreate(rig.d));
        rig.ledger = MemoryLedger.init(std.math.maxInt(u64));
        rig.hc = try HoldContext.createForQueue(rig.stream.raw, null, null, null, &rig.ledger);
        var dev = fakeDevice(&vtable, rig.d);
        dev.info.backend = .cuda;
        rig.pool = try MemPool.initWithHoldContext(std.testing.allocator, dev, rig.stream, rig.hc);
    }

    /// The next buffer of the pool is `slab` again, or not. Another buffer stays taken, so `slab` is the only free one.
    fn expectReuse(rig: *PoolRig, slab: *Hold, want: bool) !void {
        const next = try rig.pool.acquire(4096);
        const same = next.buf.ownerHold().? == slab;
        if (same) rig.pool.release(next) else rig.taken.appendAssumeCapacity(next);
        try std.testing.expectEqual(want, same);
    }

    /// `lost` is a buffer that stays held because nobody could prove that the GPU is done.
    fn deinit(rig: *PoolRig, lost: ?*Hold) !void {
        for (rig.taken.items) |other| rig.pool.release(other);
        rig.pool.deinit();
        if (lost) |h| try std.testing.expect(h.releaseGpu());
        rig.hc.destroy();
        rig.ledger.deinit();
        streamRelease(rig.stream.raw);
        deviceRelease(rig.d);
        try FakeDriver.expectAllFreed();
    }
};

test "cuda (#2488): the pool hands out a buffer after a fill or a copy into it only if the GPU is proven done" {
    const Proof = enum { wait, deinit, failed_wait, failed_push };
    for ([_]bool{ false, true }) |copy| for (std.enums.values(Proof)) |proof| {
        var rig: PoolRig = undefined;
        try rig.init();
        const host: [16]u8 = @splat(0);
        const first = try rig.pool.acquire(4096);
        const slab = first.buf.ownerHold().?;
        var work = try StreamWork.init(rig.stream);
        // A second use of the buffer takes no second hold.
        for (0..2) |_| {
            if (copy) try work.copyIn(first.buf, 0, &host) else try work.fill(first.buf, 0, 0, host.len);
        }
        try std.testing.expectEqual(@as(u32, 1), slab.openCount());
        rig.pool.release(first);
        try rig.expectReuse(slab, false);
        try std.testing.expectError(error.Busy, slab.waitForReuse());

        switch (proof) {
            .wait => try work.wait(),
            .deinit => {},
            .failed_wait => FakeDriver.stream_sync_status = 700,
            .failed_push => FakeDriver.push_status.store(700, .release),
        }
        const failed = proof == .failed_wait or proof == .failed_push;
        if (proof == .wait) try rig.expectReuse(slab, true);
        work.deinit();
        FakeDriver.push_status.store(0, .release);
        try rig.expectReuse(slab, !failed);
        if (failed) try std.testing.expectError(error.CommandBufferExecutionFailed, slab.waitForReuse());
        try rig.deinit(if (failed) slab else null);
    };
}

test "cuda (#2488): an arena is not reset while a fill into its buffer may run, and its memory outlives it until then" {
    const Arena = @import("../arena.zig").Arena;
    const device_facts = @import("../device_facts.zig");
    var profile: @import("quickdevice").DeviceProfile = .{};
    defer profile.deinit(std.testing.allocator);
    try profile.setField(std.testing.allocator, .page_size, 4096, .host);
    try profile.setField(std.testing.allocator, .max_buffer_bytes, 64 * 1024 * 1024, .host);
    try profile.setField(std.testing.allocator, .recommended_working_set_bytes, 128 * 1024 * 1024, .host);
    const facts = try device_facts.initForTest(&profile);
    defer device_facts.deinitForTest(facts);
    var rig: PoolRig = undefined;
    try rig.init();
    var dev = fakeDevice(&vtable, rig.d);
    dev.info.backend = .cuda;
    dev.facts = facts;
    var arena = try Arena.initWithHoldContext(dev, 4096, rig.hc);
    const live = FakeDriver.device_live;
    var work = try StreamWork.init(rig.stream);
    try work.fill(arena.buf, 0, 0, 64);
    try std.testing.expectError(error.Busy, arena.reset());
    try std.testing.expectError(error.Busy, arena.restore(arena.mark()));
    try work.wait();
    try arena.reset();

    try work.fill(arena.buf, 0, 0, 64);
    arena.deinit();
    try std.testing.expectEqual(live, FakeDriver.device_live);
    work.deinit();
    try std.testing.expectEqual(live - 1, FakeDriver.device_live);
    try rig.deinit(null);
}

test "cuda (#2488): a refused fill or copy keeps its buffer until the next wait, and a full hold puts nothing on the stream" {
    var rig: PoolRig = undefined;
    try rig.init();
    const host: [16]u8 = @splat(0);
    const first = try rig.pool.acquire(4096);
    const slab = first.buf.ownerHold().?;
    var work = try StreamWork.init(rig.stream);
    for ([_]bool{ false, true }) |copy| {
        test_driver.setFailAtCall(0);
        const refused = if (copy) work.copyIn(first.buf, 0, &host) else work.fill(first.buf, 0, 0, host.len);
        test_driver.setFailAtCall(null);
        try std.testing.expectError(error.CommandBufferCommitFailed, refused);
        try std.testing.expectEqual(@as(u32, 1), slab.openCount());
        try work.wait();
        try std.testing.expectEqual(@as(u32, 0), slab.openCount());
    }

    for (0..Hold.MAX_FOREIGN) |_| slab.acquireOpen();
    FakeDriver.clearOps();
    try std.testing.expectError(error.Busy, work.fill(first.buf, 0, 0, host.len));
    try std.testing.expectError(error.Busy, work.copyIn(first.buf, 0, &host));
    try std.testing.expectEqual(@as(usize, 0), FakeDriver.op_log_len);
    try std.testing.expectEqual(Hold.MAX_FOREIGN, slab.openCount());
    for (0..Hold.MAX_FOREIGN) |_| slab.releaseOpen();

    // A refused copyFromHost waits itself, so the buffer is free again and the context is not lost.
    test_driver.setFailAtCall(0);
    const refused = first.buf.copyFromHost(rig.stream, 0, &host);
    test_driver.setFailAtCall(null);
    try std.testing.expectError(error.CommandBufferCommitFailed, refused);
    try std.testing.expect(!rig.hc.isFaulted());

    work.deinit();
    rig.pool.release(first);
    try rig.expectReuse(slab, true);
    try rig.deinit(null);
}

test "cuda (#2488): the pool never hands out a buffer again if the wait of copyFromHost or copyToHost failed" {
    for ([_]bool{ false, true }) |to_host| {
        var rig: PoolRig = undefined;
        try rig.init();
        var host: [16]u8 = @splat(0);
        const first = try rig.pool.acquire(4096);
        const slab = first.buf.ownerHold().?;
        FakeDriver.stream_sync_status = 700;
        // The second failure takes no second hold.
        for (0..2) |_| {
            const result = if (to_host) first.buf.copyToHost(rig.stream, &host, 0) else first.buf.copyFromHost(rig.stream, 0, &host);
            try std.testing.expectError(error.CommandBufferExecutionFailed, result);
        }
        try std.testing.expectEqual(@as(u32, 1), slab.gpuCount());
        rig.pool.release(first);
        try rig.expectReuse(slab, false);
        try std.testing.expectError(error.CommandBufferExecutionFailed, slab.waitForReuse());
        try rig.deinit(slab);
    }
}

test "cuda: a graph is not pinned if one of its buffers cannot take another hold, and no hold is left behind" {
    const Keep = struct {
        fn drop(_: *Hold) void {}
    };
    const d = try FakeDriver.device();
    const s = try streamCreate(d);
    const cubin = fakeCubin(8);
    const k = try compile(d, .cubin, &cubin, "k_pin", .fast);
    var free: Hold = .initFallback(Keep.drop);
    var full: Hold = .initFallback(Keep.drop);
    // The command buffer takes the last one.
    for (0..Hold.MAX_FOREIGN - 1) |_| full.acquireOpen();
    {
        var cb = try encoder.CommandBuffer.begin(fakeStream(&vtable, s), false);
        defer cb.release();
        try std.testing.expectError(error.Busy, pinOneLaunchIn(&cb, k.raw, &.{ &free, &full }));
        try std.testing.expectEqual(@as(u32, 2), free.refCount());
        try std.testing.expectEqual(@as(u32, 1), free.openCount());
        try std.testing.expectEqual(@as(u32, 0), free.gpuCount());
        try std.testing.expectEqual(Hold.MAX_FOREIGN, full.openCount());
        try std.testing.expectEqual(@as(u32, 0), full.gpuCount());
    }
    for (0..Hold.MAX_FOREIGN - 1) |_| full.releaseOpen();
    {
        var cb = try encoder.CommandBuffer.begin(fakeStream(&vtable, s), false);
        defer cb.release();
        var pinned = try pinOneLaunchIn(&cb, k.raw, &.{ &free, &full });
        try std.testing.expectEqual(@as(u32, 1), full.gpuCount());
        pinned.deinit();
    }
    try std.testing.expect(free.isSoleIdle());
    try std.testing.expect(full.isSoleIdle());

    kernelRelease(k.raw);
    streamRelease(s);
    deviceRelease(d);
    try FakeDriver.expectAllFreed();
}

test "cuda: a pinned graph launches into the owner's event without a command, and outlives kernel, stream and cache" {
    const d = try FakeDriver.device();
    const s = try streamCreate(d);
    const cubin = fakeCubin(8);
    const k = try compile(d, .cubin, &cubin, "k_pin", .fast);
    var pinned = try pinOneLaunch(s, k.raw);
    var done = try GpuEvent.init(fakeDevice(&vtable, d));
    // New lanes for the same commands: the cache captures again and drops the pinned graph.
    try setNextReplayGraphLanes(fakeStream(&vtable, s), &.{.{ .fork_before_cmd = 0, .start_cmd = 0, .end_cmd = 1, .join_before_cmd = 1, .lane = 1 }});
    var again = try pinOneLaunch(s, k.raw);
    try std.testing.expect(again.graph != pinned.graph);
    again.deinit();
    try std.testing.expectEqual(@as(i32, 2), FakeDriver.graph_execs_live.load(.acquire));
    kernelRelease(k.raw);
    streamRelease(s);

    FakeDriver.clearOps();
    const events = FakeDriver.events.load(.acquire);
    for (0..3) |_| try pinned.launch(&done);
    try std.testing.expectEqual(@as(u32, 2), FakeDriver.graph_captures);
    try std.testing.expectEqual(@as(u32, 3), FakeDriver.graph_launches);
    try std.testing.expectEqual(events, FakeDriver.events.load(.acquire)); // No marker of its own.
    try std.testing.expectEqual(@as(usize, 3), FakeDriver.op_log_len);
    for (FakeDriver.op_log[0..3]) |op| {
        try std.testing.expectEqual(FakeDriver.OpKind.event_record, op.kind);
        try std.testing.expectEqual(done.raw, op.handle);
    }

    const syncs = FakeDriver.stream_syncs;
    pinned.deinit();
    try std.testing.expectEqual(syncs + 1, FakeDriver.stream_syncs);
    try std.testing.expectEqual(@as(i32, 0), FakeDriver.graph_execs_live.load(.acquire));
    try std.testing.expectEqual(@as(i32, 0), FakeDriver.modules);
    done.deinit();
    deviceRelease(d);
    try FakeDriver.expectAllFreed();
}

test "cuda: a pinned graph stays allocated if the GPU is not proven done" {
    const d = try FakeDriver.device();
    const s = try streamCreate(d);
    const cubin = fakeCubin(8);
    const k = try compile(d, .cubin, &cubin, "k_pin", .fast);
    var pinned = try pinOneLaunch(s, k.raw);
    var done = try GpuEvent.init(fakeDevice(&vtable, d));
    try pinned.launch(&done);
    kernelRelease(k.raw);
    streamRelease(s);

    FakeDriver.stream_sync_status = 700;
    const graph = pinned.graph;
    pinned.deinit();
    try std.testing.expectEqual(@as(i32, 1), FakeDriver.graph_execs_live.load(.acquire));
    try std.testing.expectEqual(@as(i32, 1), FakeDriver.modules);

    release(graph);
    done.deinit();
    deviceRelease(d);
    try FakeDriver.expectAllFreed();
}

test "cuda: a pinned launch that fails returns the error, and deinit still waits for the GPU before it frees" {
    // The launch itself fails, or only the record of the owner's event after it.
    for ([_]bool{ false, true }) |launched| {
        const d = try FakeDriver.device();
        const s = try streamCreate(d);
        const cubin = fakeCubin(8);
        const k = try compile(d, .cubin, &cubin, "k_pin", .fast);
        var pinned = try pinOneLaunch(s, k.raw);
        var done = try GpuEvent.init(fakeDevice(&vtable, d));
        kernelRelease(k.raw);
        streamRelease(s);

        FakeDriver.clearOps();
        if (launched) FakeDriver.record_status = 700 else FakeDriver.graph_launch_status = 700;
        try std.testing.expectError(error.CommandBufferCommitFailed, pinned.launch(&done));
        try std.testing.expectEqual(@as(u32, 1), FakeDriver.graph_launches);
        // After a failed launch nobody touches `done`.
        try std.testing.expectEqual(@as(usize, @intFromBool(launched)), FakeDriver.op_log_len);

        // The fake synchronize fails if the launch still held the lock of the stream.
        const syncs = FakeDriver.stream_syncs;
        pinned.deinit();
        try std.testing.expectEqual(syncs + 1, FakeDriver.stream_syncs);
        try std.testing.expectEqual(@as(i32, 0), FakeDriver.graph_execs_live.load(.acquire));
        done.deinit();
        deviceRelease(d);
        try FakeDriver.expectAllFreed();
    }
}

test "cuda: only an encoder with one graph can be pinned, and only an event of the same device ends a launch" {
    const d = try FakeDriver.device();
    const s = try streamCreate(d);
    const recording: encoder.Encoder = .{ .vt = &vtable, .raw = null };
    try std.testing.expectError(error.UnsupportedOperation, PinnedGraph.init(&recording));
    const c = try cmdBegin(s, false);
    const enc: encoder.Encoder = .{ .vt = &vtable, .raw = c };
    try std.testing.expectError(error.InvalidShape, PinnedGraph.init(&enc));
    try FakeDriver.stageLaunch(as(Command, c));
    try std.testing.expectError(error.InvalidShape, PinnedGraph.init(&enc));
    as(Command, c).failure = error.BufferSlotOverflow;
    try std.testing.expectError(error.BufferSlotOverflow, PinnedGraph.init(&enc));
    cmdRelease(c);
    var metal_vt = vtable;
    metal_vt.kind = .metal;
    const foreign: encoder.Encoder = .{ .vt = &metal_vt, .raw = null };
    try std.testing.expectError(error.UnsupportedOperation, PinnedGraph.init(&foreign));

    const cubin = fakeCubin(8);
    const k = try compile(d, .cubin, &cubin, "k_pin", .fast);
    // Without the holds of a command buffer that is still open, nothing would reserve the buffers.
    {
        var cb = try encoder.CommandBuffer.begin(fakeStream(&vtable, s), false);
        defer cb.release();
        var open = try cb.beginCompute();
        const raw = open.raw.?;
        try replayOneLaunch(raw, k.raw);
        const loose: encoder.Encoder = .{ .vt = &vtable, .raw = raw };
        try std.testing.expectError(error.UnsupportedOperation, PinnedGraph.init(&loose));
        open.end();
        try cb.commitAsync();
        const late: encoder.Encoder = .{ .vt = &vtable, .raw = raw, .handle = cb.handle };
        try std.testing.expectError(error.UnsupportedOperation, PinnedGraph.init(&late));
        _ = try cb.wait();
    }
    FakeDriver.graph_launches = 0;
    var pinned = try pinOneLaunch(s, k.raw);
    var other = d.*;
    const wrong: GpuEvent = .{ .dev = &other, .raw = &FakeDriver.token };
    try std.testing.expectError(error.InvalidShape, pinned.launch(&wrong));
    try std.testing.expectEqual(@as(u32, 0), FakeDriver.graph_launches);

    pinned.deinit();
    kernelRelease(k.raw);
    streamRelease(s);
    deviceRelease(d);
    try FakeDriver.expectAllFreed();
}

test "cuda: every call that puts work on a stream holds the stream's lock, and no synchronize does" {
    const d = try FakeDriver.device();
    const s = try streamCreate(d);
    const rb = try bufferAlloc(d, 64, .device_local);
    var ev = try GpuEvent.init(fakeDevice(&vtable, d));
    const cubin = fakeCubin(8);
    const k = try compile(d, .cubin, &cubin, "k_pin", .fast);
    var pinned = try pinOneLaunch(s, k.raw);
    var work = try StreamWork.init(fakeStream(&vtable, s));
    const target: StreamCall.Target = .{ .stream = fakeStream(&vtable, s), .buf = fakeBuffer(&vtable, rb.raw, rb.len), .work = &work, .event = &ev, .pinned = &pinned };
    FakeDriver.stream_syncs = 0;

    var names: [256]u8 = undefined;
    var broken: std.Io.Writer = .fixed(&names);
    for (std.enums.values(StreamCall)) |call| {
        call.run(target) catch |err| try broken.print("{s}: {s}\n", .{ @tagName(call), @errorName(err) });
    }
    try std.testing.expectEqualStrings("", broken.buffered());
    try std.testing.expectEqual(@as(u32, 2), FakeDriver.stream_syncs);

    work.deinit();
    pinned.deinit();
    kernelRelease(k.raw);
    ev.deinit();
    bufferRelease(rb.raw);
    streamRelease(s);
    deviceRelease(d);
    try FakeDriver.expectAllFreed();
}

test "cuda: work of another thread never lands inside a command that is being committed" {
    const Committer = struct {
        fn run(c: H, result: *Error!void) void {
            result.* = commit(c);
        }
    };
    const Rival = struct {
        fn run(call: StreamCall, target: StreamCall.Target, result: *Error!void) void {
            result.* = call.run(target);
        }
    };
    const d = try FakeDriver.device();
    const s = try streamCreate(d);
    const rb = try bufferAlloc(d, 64, .device_local);
    var ev = try GpuEvent.init(fakeDevice(&vtable, d));
    const cubin = fakeCubin(8);
    const k = try compile(d, .cubin, &cubin, "k_pin", .fast);
    var pinned = try pinOneLaunch(s, k.raw);
    var work = try StreamWork.init(fakeStream(&vtable, s));
    const target: StreamCall.Target = .{ .stream = fakeStream(&vtable, s), .buf = fakeBuffer(&vtable, rb.raw, rb.len), .work = &work, .event = &ev, .pinned = &pinned };

    var names: [256]u8 = undefined;
    var intruders: std.Io.Writer = .fixed(&names);
    for (std.enums.values(StreamCall)) |call| {
        const c = try cmdBegin(s, false);
        for (0..2) |_| try FakeDriver.stageLaunch(as(Command, c));
        FakeDriver.clearOps();
        FakeDriver.launches_entered.store(0, .release);
        FakeDriver.launch_gate.store(false, .release);

        var committed: Error!void = {};
        var called: Error!void = {};
        {
            const committer = try std.Thread.spawn(.{}, Committer.run, .{ c, &committed });
            defer committer.join();
            defer FakeDriver.launch_gate.store(true, .release);
            while (FakeDriver.launches_entered.load(.acquire) == 0) std.Thread.yield() catch {};
            const rival = try std.Thread.spawn(.{}, Rival.run, .{ call, target, &called });
            defer rival.join();
            // The first launch is still inside the driver. A rival that ignores the lock gets in now.
            const pause: std.c.timespec = .{ .sec = 0, .nsec = 20 * std.time.ns_per_ms };
            _ = std.c.nanosleep(&pause, null);
            FakeDriver.launch_gate.store(true, .release);
        }
        try committed;
        try called;
        _ = try wait(c, 0);

        const want = [_]FakeDriver.OpKind{ .launch, .launch, .event_record, call.logged() };
        try std.testing.expectEqual(want.len, FakeDriver.op_log_len);
        for (want, FakeDriver.op_log[0..want.len]) |kind, op| {
            if (op.kind == kind) continue;
            try intruders.print("{s}\n", .{@tagName(call)});
            break;
        }
    }
    try std.testing.expectEqualStrings("", intruders.buffered());

    work.deinit();
    pinned.deinit();
    kernelRelease(k.raw);
    ev.deinit();
    bufferRelease(rb.raw);
    streamRelease(s);
    deviceRelease(d);
    try FakeDriver.expectAllFreed();
}

/// Test-only CUDA driver injection hook (compiled out of non-test builds).
/// Lets downstream repositories (such as `qwen4`) run full init & runtime unwind failure-index
/// sweeps against `quicksilver`'s CUDA backend on host without a physical NVIDIA GPU.
pub const test_driver = if (builtin.is_test) struct {
    pub const LiveCounts = struct {
        device_live: i32,
        pinned_live: i32,
        registered_live: i32,
        modules_live: i32,
        streams_live: i32,
        events_live: i32,
        graphs_live: i32,
        graph_execs_live: i32,
    };

    pub fn install() void {
        FakeDriver.reset();
        FakeDriver.accept_all_kernels = true;
        test_driver_installed = true;
    }

    pub fn uninstall() void {
        test_driver_installed = false;
        FakeDriver.reset();
    }

    pub fn reset() void {
        FakeDriver.reset();
        FakeDriver.accept_all_kernels = true;
    }

    pub fn setDeviceProps(major: u32, minor: u32, sms: u32, total_bytes: usize, free_bytes: usize) void {
        FakeDriver.fake_major = major;
        FakeDriver.fake_minor = minor;
        FakeDriver.fake_sm_count = sms;
        FakeDriver.mem_total_bytes = total_bytes;
        FakeDriver.mem_free_bytes = free_bytes;
    }

    pub fn setFailAtCall(index: ?u32) void {
        FakeDriver.fail_at_call = index;
        FakeDriver.fault_calls.store(0, .release);
    }

    /// How many calls that can be made to fail ran since `setFailAtCall`.
    pub fn countedCalls() u32 {
        return FakeDriver.fault_calls.load(.acquire);
    }

    pub fn liveCounts() LiveCounts {
        return .{
            .device_live = FakeDriver.device_live,
            .pinned_live = FakeDriver.pinned_live,
            .registered_live = FakeDriver.registered_live,
            .modules_live = FakeDriver.modules,
            .streams_live = FakeDriver.streams.load(.acquire),
            .events_live = FakeDriver.events.load(.acquire),
            .graphs_live = FakeDriver.graphs_live.load(.acquire),
            .graph_execs_live = FakeDriver.graph_execs_live.load(.acquire),
        };
    }

    pub fn expectAllFreed() !void {
        try FakeDriver.expectAllFreed();
        try std.testing.expectEqual(@as(i32, 0), FakeDriver.modules);
    }
} else struct {};

test "cuda: computeCap, smCount, StreamWork.fill, and test_driver failure-index sweep" {
    const d1 = try FakeDriver.device();
    const dev1 = fakeDevice(&vtable, d1);

    var non_cuda_vt = vtable;
    non_cuda_vt.kind = .metal;
    var dummy_non_cuda: u8 = 0;
    const bad_dev = fakeDevice(&non_cuda_vt, &dummy_non_cuda);

    const cap = try computeCap(dev1);
    try std.testing.expectEqual(@as(u32, 12), cap.major);
    try std.testing.expectEqual(@as(u32, 0), cap.minor);
    try std.testing.expectEqual(@as(u32, 170), try smCount(dev1));
    try std.testing.expectError(error.UnsupportedOperation, computeCap(bad_dev));
    try std.testing.expectError(error.UnsupportedOperation, smCount(bad_dev));

    const s1_raw = try streamCreate(d1);
    const s1 = fakeStream(&vtable, s1_raw);
    const b1_res = try bufferAlloc(d1, 4096, .device_local);
    const b1 = fakeBuffer(&vtable, b1_res.raw, 4096);
    const bad_buf = fakeBuffer(&non_cuda_vt, &dummy_non_cuda, 4096);
    var work1 = try StreamWork.init(s1);

    try work1.fill(b1, 0, 0, 0);
    try std.testing.expectEqual(@as(u32, 0), FakeDriver.memset_calls);
    try work1.fill(b1, 16, 0xAB, 4080);
    try std.testing.expectEqual(@as(u32, 1), FakeDriver.memset_calls);
    try std.testing.expectEqual((try bufferDeviceAddress(b1)) + 16, FakeDriver.last_memset_addr);
    try std.testing.expectEqual(@as(u8, 0xAB), FakeDriver.last_memset_val);
    try std.testing.expectEqual(@as(usize, 4080), FakeDriver.last_memset_len);
    // Out-of-bounds and non-CUDA handle checks
    try std.testing.expectError(error.InvalidShape, work1.fill(b1, 16, 0, 4081));
    try std.testing.expectError(error.UnsupportedOperation, work1.fill(bad_buf, 0, 0, 64));
    work1.deinit();

    // Cross-device ownership check (and verifying second initBackend does NOT wipe live counters)
    test_driver_installed = true;
    defer test_driver_installed = false;
    var info2: hal.DeviceInfo = .{};
    const d2 = try init(.{}, &info2);
    const s2_raw = try streamCreate(d2);
    const s2 = fakeStream(&vtable, s2_raw);
    var work2 = try StreamWork.init(s2);
    try std.testing.expectError(error.InvalidShape, work2.fill(b1, 0, 0, 64));
    work2.deinit();
    try std.testing.expectEqual(@as(i32, 1), FakeDriver.device_live);
    streamRelease(s2_raw);
    deviceRelease(d2);

    bufferRelease(b1_res.raw);
    streamRelease(s1_raw);
    deviceRelease(d1);
    try FakeDriver.expectAllFreed();

    test_driver.install();
    defer test_driver.uninstall();

    // Failure-index sweep through public `test_driver` hook (including cuModuleGetFunction)
    const Step = struct {
        fn run(raw: H, dev: device.Device) Error!void {
            const s_raw = try streamCreate(raw);
            errdefer streamRelease(s_raw);
            const s = fakeStream(&vtable, s_raw);
            const b_res = try bufferAlloc(raw, 256, .device_local);
            errdefer bufferRelease(b_res.raw);
            const b = fakeBuffer(&vtable, b_res.raw, 256);
            var ev = try GpuEvent.init(dev);
            errdefer ev.deinit();
            var host_buf: [64]u8 = @splat(0);
            var reg = try HostRegistration.init(dev, &host_buf, host_buf.len);
            errdefer reg.deinit();
            const cubin = fakeCubin(16);
            const k = try loadCubin(as(Device, raw), &cubin, "k_sweep");
            errdefer kernelRelease(k.raw);
            var work = try StreamWork.init(s);
            errdefer work.deinit();
            try work.fill(b, 0, 0, 256);
            work.deinit();
            kernelRelease(k.raw);
            reg.deinit();
            ev.deinit();
            bufferRelease(b_res.raw);
            streamRelease(s_raw);
        }
    };
    var idx: u32 = 0;
    while (idx < 32) : (idx += 1) {
        test_driver.reset();
        test_driver.setFailAtCall(idx);
        var info: hal.DeviceInfo = .{};
        const raw = try init(.{}, &info);
        const dev = fakeDevice(&vtable, raw);
        const succeeded = blk: {
            Step.run(raw, dev) catch break :blk false;
            break :blk true;
        };
        deviceRelease(raw);
        try test_driver.expectAllFreed();
        if (succeeded) break;
    }
    try std.testing.expect(idx > 0 and idx < 32);
}
