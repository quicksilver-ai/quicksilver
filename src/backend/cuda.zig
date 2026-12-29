//! CUDA Driver + NVRTC backend for 64-bit Linux/WSL. Device children hold
//! references to the primary context. Push/pop preserves the caller's context.
const std = @import("std");
const math_mode = @import("math_mode");
const types = @import("../types.zig");
const device = @import("../device.zig");
const buffer = @import("../buffer.zig");
const hal = @import("backend.zig");
const raw_enc = @import("raw_encoder_vtable");
const RawEncVt = raw_enc.Table(Error, hal.ReplayCmd, hal.ReplayBind, hal.ReplayPatchTensor);
const api = @import("cuda_api.zig");
const check = api.check;
const Error = types.Error;
const H = *anyopaque;
const alloc = std.heap.c_allocator;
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
        alloc.destroy(p);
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
    d.* = .{.driver=lib,.cu=cu,.ctx=ctx,.ordinal=ordinal,.major=major,.minor=minor,.warp=info.warp_size};
    return d;
}
fn deviceRelease(p: H) void { release(as(Device,p)); }

/// Completes the committed command buffers of one stream, in commit order, on its own thread.
/// CUDA forbids driver calls inside `cuLaunchHostFunc` callbacks, and the completion handler
/// releases GPU buffers, so the handler runs here and not in a CUDA callback.
const Completer = struct {
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    work: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER,
    finished: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER,
    head: ?*Command = null,
    tail: ?*Command = null,
    stop: bool = false,
    thread: std.Thread = undefined,
    worker_id: std.atomic.Value(std.Thread.Id) = .init(0),
    /// Written and read on the worker only: the worker dropped the last stream reference itself.
    owns_itself: bool = false,

    fn start() Error!*Completer {
        const q = try alloc.create(Completer);
        errdefer alloc.destroy(q);
        q.* = .{};
        q.thread = std.Thread.spawn(.{}, run, .{q}) catch
            return api.fail(error.QueueCreateFailed, "cannot start the CUDA completion thread", .{});
        return q;
    }
    /// The queue is empty here: every queued command holds a reference to the stream.
    fn shutdown(q: *Completer) void {
        _ = std.c.pthread_mutex_lock(&q.mu);
        q.stop = true;
        _ = std.c.pthread_cond_signal(&q.work);
        _ = std.c.pthread_mutex_unlock(&q.mu);
        if (q.onWorker()) {
            q.owns_itself = true;
            q.thread.detach();
        } else {
            q.thread.join();
            q.free();
        }
    }
    fn free(q: *Completer) void {
        _ = std.c.pthread_cond_destroy(&q.finished);
        _ = std.c.pthread_cond_destroy(&q.work);
        _ = std.c.pthread_mutex_destroy(&q.mu);
        alloc.destroy(q);
    }
    fn push(q: *Completer, c: *Command) void {
        _ = std.c.pthread_mutex_lock(&q.mu);
        defer _ = std.c.pthread_mutex_unlock(&q.mu);
        if (q.tail) |t| t.next = c else q.head = c;
        q.tail = c;
        _ = std.c.pthread_cond_signal(&q.work);
    }
    fn pop(q: *Completer) ?*Command {
        _ = std.c.pthread_mutex_lock(&q.mu);
        defer _ = std.c.pthread_mutex_unlock(&q.mu);
        while (q.head == null) {
            if (q.stop) return null;
            _ = std.c.pthread_cond_wait(&q.work, &q.mu);
        }
        const c = q.head.?;
        q.head = c.next;
        if (q.head == null) q.tail = null;
        return c;
    }
    fn markDone(q: *Completer, c: *Command) void {
        _ = std.c.pthread_mutex_lock(&q.mu);
        defer _ = std.c.pthread_mutex_unlock(&q.mu);
        c.done = true;
        _ = std.c.pthread_cond_broadcast(&q.finished);
    }
    /// True inside a completion handler of this stream. Waiting for the stream there would never end.
    fn onWorker(q: *Completer) bool {
        return q.worker_id.load(.acquire) == std.Thread.getCurrentId();
    }
    fn waitDone(q: *Completer, c: *Command) void {
        _ = std.c.pthread_mutex_lock(&q.mu);
        defer _ = std.c.pthread_mutex_unlock(&q.mu);
        while (!c.done) _ = std.c.pthread_cond_wait(&q.finished, &q.mu);
    }
    fn run(q: *Completer) void {
        q.worker_id.store(std.Thread.getCurrentId(), .release);
        while (q.pop()) |c| c.complete();
        if (q.owns_itself) q.free();
    }
};

const Stream = struct {
    refs: Ref = .init(1),
    d: *Device,
    raw: H,
    completer: *Completer,
    /// Held over the launches of a command buffer and its place in the queue, so that threads which
    /// commit on one stream at the same time keep both in the same order.
    submit_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    fn sync(s: *Stream) Error!void {
        try check(s.d.cu.cuStreamSynchronize(s.raw),"cuStreamSynchronize",error.CommandBufferExecutionFailed);
    }
    fn destroy(s: *Stream) void {
        defer release(s.d);
        s.completer.shutdown();
        _ = std.c.pthread_mutex_destroy(&s.submit_mu);
        s.d.push() catch return;
        defer s.d.pop();
        _ = s.d.cu.cuStreamDestroy_v2(s.raw);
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
    const completer = try Completer.start();
    retain(d);
    s.* = .{.d=d,.raw=raw,.completer=completer};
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
    try requireCuda(dev.vt, "encodeTensorMap2D");
    try requireCuda(buf.vt, "encodeTensorMap2D");
    const d = as(Device, dev.raw);
    const b = as(Buffer, buf.raw);
    if (b.d != d) return api.fail(error.InvalidShape, "encodeTensorMap2D: buffer belongs to a different CUDA device", .{});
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
            api.CU_TENSOR_MAP_SWIZZLE_NONE,
            api.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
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
    try check(s.d.cu.cuMemcpyHtoDAsync_v2(addr,src.ptr,src.len,s.raw),"cuMemcpyHtoDAsync",error.CommandBufferExecutionFailed);
    try s.sync();
}
fn copyD2H(p: H, dst: []u8, src: H, _: ?[*]const u8, src_len: usize, off: usize) Error!void {
    if (off > src_len or dst.len > src_len - off) return Error.InvalidShape;
    const s = as(Stream,p);
    const addr = try as(Buffer,src).range(s,off,dst.len);
    if (dst.len == 0) return;
    try s.d.push();
    defer s.d.pop();
    try check(s.d.cu.cuMemcpyDtoHAsync_v2(dst.ptr,addr,dst.len,s.raw),"cuMemcpyDtoHAsync",error.CommandBufferExecutionFailed);
    try s.sync();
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
const Command = struct {
    /// One reference for the caller, one for the completion thread from commit to completion.
    refs: Ref = .init(1),
    stream: *Stream,
    arena: std.heap.ArenaAllocator = .init(alloc),
    kernels: std.ArrayList(*Kernel) = .empty,
    buffers: std.ArrayList(*Buffer) = .empty,
    signals: std.ArrayList(Signal) = .empty,
    launches: std.ArrayList(Launch) = .empty,
    bindings: Bindings = .{},
    submitted: bool = false,
    failure: ?Error = null,
    completed_fn: ?hal.CmdCompletedFn = null,
    completed_ctx: ?H = null,
    /// Recorded after the last launch.
    marker: ?H = null,
    /// The completion thread owns the completion from here on.
    queued: bool = false,
    next: ?*Command = null,
    /// `done` is guarded by `Completer.mu`; `status` is written before it.
    done: bool = false,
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
        for (c.kernels.items) |k| release(k);
        for (c.buffers.items) |b| release(b);
        for (c.signals.items) |signal| release(signal.event);
        c.arena.deinit();
        release(c.stream);
    }
    /// Waits for launches of a commit that failed part way. The completion thread never saw it.
    /// If the context cannot be made current, here or in `waitMarker`, nothing shows that the GPU
    /// stopped, and an unretained command still gives back its buffers.
    fn drainFailedCommit(c: *Command) void {
        const s = c.stream;
        s.d.push() catch return;
        defer s.d.pop();
        s.sync() catch {};
    }
    /// Returns the CUDA error, 0 for none.
    fn waitMarker(c: *Command) c_int {
        const d = c.stream.d;
        const pushed = d.cu.cuCtxPushCurrent_v2(d.ctx);
        if (pushed != 0) return pushed;
        defer d.pop();
        return d.cu.cuEventSynchronize(c.marker.?);
    }
    fn failed(c: *Command) Error!void {
        var name: ?[*:0]const u8 = null;
        _ = c.stream.d.cu.cuGetErrorName(c.result,&name);
        return api.fail(error.CommandBufferExecutionFailed,"the GPU did not finish this command buffer: {s} ({d})",.{name orelse "unknown CUDA error",c.result});
    }
    /// Completion thread only. The handler runs before `done`, so `cmdWait` returns after it.
    fn complete(c: *Command) void {
        // After an error CUDA refuses all further work in the context, so it cannot show that the
        // GPU stopped. Report the context as lost; the buffers of this command stay held.
        c.result = c.waitMarker();
        if (c.result != 0) {
            c.status = hal.CMD_STATUS_NOT_TERMINAL;
            c.failed() catch {}; // The handler reads the message on this thread.
        }
        if (c.status == 0) {
            for (c.signals.items) |signal| signalCpu(signal.event,signal.value);
        }
        if (c.completed_fn) |f| f(c.completed_ctx,c.status);
        c.stream.completer.markDone(c);
        release(c);
    }
};
fn cmdBegin(p: H, _: bool) Error!H {
    const s = as(Stream,p);
    const c = try alloc.create(Command);
    retain(s);
    c.* = .{.stream=s};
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
    c.launches.append(c.arena.allocator(),item) catch { c.failure = error.OutOfMemory; };
}
fn launchThreads(p: H,threads: [3]u32,block: [3]u32) void {
    var grid: [3]u32 = undefined;
    for (&grid,threads,block) |*g,t,b| {
        if (b == 0 or t == 0) { as(Command,p).failure = error.InvalidShape; return; }
        g.* = 1 + (t-1)/b;
    }
    launch(p,grid,block);
}
fn submit(c: *Command) Error!void {
    const s = c.stream;
    const cu = &s.d.cu;
    const failed = error.CommandBufferCommitFailed;
    try s.d.push();
    defer s.d.pop();
    c.submitted = true;
    for (c.launches.items) |*item| {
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
                .stream = s.raw,
                .attrs = &attrs,
                .num_attrs = n_attrs,
            };
            try check(cu.cuLaunchKernelEx(&cfg, item.function, &item.params, null), "cuLaunchKernelEx", failed);
        } else {
            try check(cu.cuLaunchKernel(item.function,g[0],g[1],g[2],b[0],b[1],b[2],item.shared,s.raw,&item.params,null),"cuLaunchKernel",failed);
        }
    }
    var marker: H = undefined;
    // CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING: the completion thread sleeps while it waits.
    try check(cu.cuEventCreate(&marker,1|2),"cuEventCreate",failed);
    c.marker = marker;
    try check(cu.cuEventRecord(marker,s.raw),"cuEventRecord",failed);
}
fn commit(p: H) Error!void {
    const c = as(Command,p);
    if (c.failure) |err| return err;
    if (c.submitted) return error.CommandBufferCommitFailed;
    const s = c.stream;
    if (s.completer.onWorker()) return api.fail(error.CommandBufferCommitFailed,"a completion handler cannot commit on its own stream",.{});
    _ = std.c.pthread_mutex_lock(&s.submit_mu);
    defer _ = std.c.pthread_mutex_unlock(&s.submit_mu);
    submit(c) catch |err| {
        c.failure = err;
        return err;
    };
    for (c.signals.items) |signal| _ = signal.event.submitted.fetchMax(signal.value,.release);
    c.queued = true;
    retain(c);
    s.completer.push(c);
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
    if (c.stream.completer.onWorker()) return api.fail(error.CommandBufferExecutionFailed,"a completion handler cannot wait on its own stream",.{});
    c.stream.completer.waitDone(c);
    if (c.status != 0) try c.failed();
    return .{};
}
fn cmdRelease(p: H) void {
    const c = as(Command,p);
    if (c.submitted and !c.queued) c.drainFailedCommit();
    release(c);
}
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
        .encReplayBatch = null,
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

// A driver without a GPU: `cuEventSynchronize` blocks until the test opens the gate.
const FakeDriver = struct {
    var gate: std.atomic.Value(bool) = .init(true);
    var sync_status: c_int = 0;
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
    var events: std.atomic.Value(i32) = .init(0);
    var streams: std.atomic.Value(i32) = .init(0);
    var contexts_released: std.atomic.Value(u32) = .init(0);
    var stream_syncs: u32 = 0;
    var token: u8 = 0;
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

    fn loadModule(out: *H,_: [*]const u8) callconv(.c) c_int { out.* = &token; modules += 1; module_loads += 1; return 0; }
    fn unloadModule(_: H) callconv(.c) c_int { modules -= 1; return 0; }
    /// Knows the kernels whose name starts with `k`.
    fn getFunction(out: *H,_: H,name: [*:0]const u8) callconv(.c) c_int { out.* = &token; return if (name[0] == 'k') 0 else 500; }
    fn functionAttribute(out: *c_int,_: c_int,_: H) callconv(.c) c_int { out.* = 1024; return 0; }
    fn noParams(_: H,_: usize,_: *usize,_: *usize) callconv(.c) c_int { return 1; }
    fn memAlloc(out: *u64, _: usize) callconv(.c) c_int { out.* = 0x1000; device_allocs += 1; device_live += 1; return 0; }
    fn memAllocManaged(out: *u64, _: usize, _: u32) callconv(.c) c_int { out.* = @intFromPtr(&pinned_token); device_allocs += 1; device_live += 1; return 0; }
    fn memFree(_: u64) callconv(.c) c_int { device_frees += 1; device_live -= 1; return 0; }
    fn memHostAlloc(out: *?*anyopaque, _: usize, _: u32) callconv(.c) c_int { out.* = &pinned_token; host_allocs += 1; pinned_live += 1; return 0; }
    fn memFreeHost(_: *anyopaque) callconv(.c) c_int { host_frees += 1; pinned_live -= 1; return 0; }
    fn memHostRegister(_: *anyopaque, _: usize, _: u32) callconv(.c) c_int { host_registers += 1; registered_live += 1; return 0; }
    fn memHostUnregister(_: *anyopaque) callconv(.c) c_int { host_unregisters += 1; registered_live -= 1; return 0; }
    fn memHostGetDevicePointer(out: *u64, ptr: *anyopaque, _: u32) callconv(.c) c_int {
        if (get_dev_ptr_status != 0) return get_dev_ptr_status;
        out.* = @intFromPtr(ptr);
        return 0;
    }

    fn reset() void {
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
        gate.store(true,.release);
        sync_status = 0;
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
        stream_syncs = 0;
        contexts_released.store(0,.release);
    }
    fn push(_: H) callconv(.c) c_int { return 0; }
    fn errorName(code: c_int,out: *?[*:0]const u8) callconv(.c) c_int {
        if (code != 700) return 1;
        out.* = "CUDA_ERROR_ILLEGAL_ADDRESS";
        return 0;
    }
    fn popCtx(out: *H) callconv(.c) c_int { out.* = &token; return 0; }
    fn ctxRelease(_: c_int) callconv(.c) c_int { _ = contexts_released.fetchAdd(1,.acq_rel); return 0; }
    fn newStream(out: *H,_: u32) callconv(.c) c_int { out.* = &token; _ = streams.fetchAdd(1,.acq_rel); return 0; }
    fn freeStream(_: H) callconv(.c) c_int { _ = streams.fetchSub(1,.acq_rel); return 0; }
    fn syncStream(_: H) callconv(.c) c_int { stream_syncs += 1; return 0; }
    fn newEvent(out: *H,_: u32) callconv(.c) c_int { out.* = &token; _ = events.fetchAdd(1,.acq_rel); return 0; }
    fn freeEvent(_: H) callconv(.c) c_int { _ = events.fetchSub(1,.acq_rel); return 0; }
    fn record(_: H,_: H) callconv(.c) c_int { return 0; }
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
    fn launchKernel(_: H,_: u32,_: u32,_: u32,_: u32,_: u32,_: u32,_: u32,_: H,_: [*]const *const anyopaque,_: ?H) callconv(.c) c_int {
        launches += 1;
        return launch_status;
    }
    fn launchKernelEx(cfg: *const api.LaunchConfig, _: H, _: [*]const *const anyopaque, _: ?H) callconv(.c) c_int {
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
        return launch_status;
    }
    fn encodeTensorMapTiled(out: *api.TensorMap, _: c_int, _: u32, addr: u64, _: [*]const u64, _: [*]const u64, _: [*]const u32, _: [*]const u32, _: c_int, _: c_int, _: c_int, _: c_int) callconv(.c) c_int {
        tmap_calls += 1;
        last_tmap_addr = addr;
        if (tmap_status != 0) return tmap_status;
        out.opaque_words[0] = addr;
        return 0;
    }
    fn device() !*Device {
        reset();
        var cu: api.Driver = undefined;
        cu.cuCtxPushCurrent_v2 = push;
        cu.cuGetErrorName = errorName;
        cu.cuCtxPopCurrent_v2 = popCtx;
        cu.cuDevicePrimaryCtxRelease_v2 = ctxRelease;
        cu.cuStreamCreate = newStream;
        cu.cuStreamDestroy_v2 = freeStream;
        cu.cuStreamSynchronize = syncStream;
        cu.cuEventCreate = newEvent;
        cu.cuEventDestroy_v2 = freeEvent;
        cu.cuEventRecord = record;
        cu.cuEventSynchronize = syncEvent;
        cu.cuLaunchKernel = launchKernel;
        cu.cuLaunchKernelEx = launchKernelEx;
        cu.cuTensorMapEncodeTiled = encodeTensorMapTiled;
        cu.cuModuleLoadData = loadModule;
        cu.cuModuleUnload = unloadModule;
        cu.cuModuleGetFunction = getFunction;
        cu.cuFuncGetAttribute = functionAttribute;
        cu.cuFuncSetAttribute = setFunctionAttribute;
        cu.cuFuncGetParamInfo = noParams;
        cu.cuMemAlloc_v2 = memAlloc;
        cu.cuMemAllocManaged = memAllocManaged;
        cu.cuMemFree_v2 = memFree;
        cu.cuMemHostAlloc = memHostAlloc;
        cu.cuMemFreeHost = memFreeHost;
        cu.cuMemHostRegister_v2 = memHostRegister;
        cu.cuMemHostUnregister = memHostUnregister;
        cu.cuMemHostGetDevicePointer_v2 = memHostGetDevicePointer;
        const d = try alloc.create(Device);
        d.* = .{.driver=null,.cu=cu,.ordinal=0,.ctx=&token,.major=12,.minor=1,.warp=32};
        return d;
    }
    /// One launch of a kernel without arguments.
    fn stageLaunch(c: *Command) !void {
        try c.launches.append(c.arena.allocator(),.{.kernel=null,.function=&token,.grid=.{1,1,1},.block=.{1,1,1},.shared=0,.params=undefined});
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
    cmdRelease(c);
    try std.testing.expectEqual(@as(u32,1),FakeDriver.stream_syncs);
    try std.testing.expectEqual(@as(u32,0),log.calls.load(.acquire));
    streamRelease(s);
    deviceRelease(d);
    try FakeDriver.expectAllFreed();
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
    try std.testing.expectEqual(@as(?[*]u8, @ptrCast(&FakeDriver.pinned_token)), pinned.host_ptr);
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

    // Unknown data type, zero dimension, stride < cols * elem_bytes, and out-of-bounds span are refused before calling driver.
    try std.testing.expectError(error.InvalidShape, encodeTensorMap2D(dev1, 99, b1, 0, 16, 16, 64, 16, 16));
    try std.testing.expectError(error.InvalidShape, encodeTensorMap2D(dev1, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, b1, 0, 0, 16, 64, 16, 16));
    try std.testing.expectError(error.InvalidShape, encodeTensorMap2D(dev1, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, b1, 0, 16, 16, 60, 16, 16));
    try std.testing.expectError(error.InvalidShape, encodeTensorMap2D(dev1, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, b1, 68, 16, 16, 64, 16, 16));
    try std.testing.expectEqual(@as(u32, 1), FakeDriver.tmap_calls);

    // Cross-device buffer is refused before calling driver.
    var d2_struct = d1.*;
    d2_struct.refs = .init(1);
    d2_struct.modules = .empty;
    const dev2 = fakeDevice(&vtable, &d2_struct);
    try std.testing.expectError(error.InvalidShape, encodeTensorMap2D(dev2, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, b1, 0, 16, 16, 64, 16, 16));
    try std.testing.expectEqual(@as(u32, 1), FakeDriver.tmap_calls);

    // Driver failure maps to InvalidShape (not UnsupportedOperation).
    FakeDriver.tmap_status = 1;
    try std.testing.expectError(error.InvalidShape, encodeTensorMap2D(dev1, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, b1, 0, 16, 16, 64, 16, 16));
    try std.testing.expectEqual(@as(u32, 2), FakeDriver.tmap_calls);

    bufferRelease(rb1.raw);
    deviceRelease(d1);
    try FakeDriver.expectAllFreed();
}
