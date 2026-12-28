//! Opt-in hardware test. Requires the CUDA driver and NVRTC on the loader path.
const std = @import("std");
const qs = @import("quicksilver");
const Device = qs.Device;
const Buffer = qs.Buffer;
const Command = qs.CommandBuffer;
const HoldContext = qs.HoldContext;
const cuda = qs.backend.cuda;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectError = std.testing.expectError;

test "CUDA driver: allocations, copies, and NVRTC compile work; kernels run" {
    errdefer std.debug.print("CUDA: {s}\n", .{cuda.vtable.lastError()});
    var dev = try Device.initBackend(.cuda);
    defer dev.deinit();
    std.debug.print("CUDA device: {s}\n", .{dev.info.name()});
    var stream = try dev.createStream();
    defer stream.deinit();
    const hc = try HoldContext.createForQueue(stream.raw, stream.vt.residencyAdd, stream.vt.residencyRemove, stream.vt.residencyCommit, try dev.ledger());
    defer hc.destroy();
    var pool = try qs.MemPool.initWithHoldContext(std.testing.allocator, dev, stream, hc);
    defer pool.deinit();
    try expectError(error.UnsupportedOperation, dev.compileKernel(.msl, "", "bad", .fast));
    try expectError(error.PipelineCompileFailed, dev.compileKernel(.cuda_c, "broken CUDA", "bad", .fast));
    const source =
        \\extern "C" __global__ void affine(float *x, float *y, float scale, unsigned n) {
        \\  unsigned i = threadIdx.x + blockIdx.x * blockDim.x;
        \\  if (i < n) y[i] = scale * x[i] + 1;
        \\}
    ;
    var pipeline = try dev.compileKernel(.cuda_c, source, "affine", .precise);
    defer pipeline.deinit();
    const n: u32 = 259;
    var input: [n]f32 = undefined;
    for (&input, 0..) |*v, i| v.* = @floatFromInt(i);
    var local = try Buffer.allocDomainWithHoldContext(dev, @sizeOf(@TypeOf(input)) + 4, .device_local, hc);
    defer local.deinit();
    var shared = try Buffer.allocDomainWithHoldContext(dev, @sizeOf(@TypeOf(input)), .unified_shared, hc);
    defer shared.deinit();
    try expect(local.ptr == null);
    const host = shared.sliceAs(f32, n).?;
    @memset(host, -1);
    try expectError(error.InvalidShape, local.copyFromHost(stream, 5, std.mem.asBytes(&input)));
    try local.copyFromHost(stream, 4, std.mem.asBytes(&input));
    var roundtrip: [n]f32 = undefined;
    try local.copyToHost(stream, std.mem.asBytes(&roundtrip), 4);
    for (input, roundtrip) |x, y| try expect(x == y);

    const slots_before = qs.encoder.cmdStatesLiveCountForTest();
    const tt = qs.op_contract.mintTestTicket();
    const scale: f32 = 2;
    // More command buffers than HoldContext.MAX_INFLIGHT_CBS: commitAsync then waits for the
    // completion thread, not for this thread.
    for (0..32) |_| {
        var cmd = try Command.beginWithHoldContext(stream, false, hc);
        defer cmd.release();
        var enc = try cmd.beginCompute();
        try enc.bindPipeline(tt, pipeline);
        try enc.setBufferHeld(local.raw, local.ownerHold().?, 4, 0);
        try enc.setBufferHeld(shared.raw, shared.ownerHold().?, 0, 1);
        try enc.setValue(f32, &scale, 2);
        try enc.setValue(u32, &n, 3);
        try enc.launchThreads(tt, .{ n, 1, 1 }, .{ 128, 1, 1 });
        enc.end();
        try cmd.commitAsync();
    }
    hc.waitForInflightHandlers();
    for (input, host) |x, y| try expectEqual(2 * x + 1, y);
    try expectEqual(@as(u32, 0), local.ownerHold().?.gpuCount());
    try expectEqual(@as(u32, 0), shared.ownerHold().?.gpuCount());
    try expectEqual(slots_before, qs.encoder.cmdStatesLiveCountForTest());

    // A missing argument is refused at commit, and nothing stays held.
    {
        var cmd = try Command.beginWithHoldContext(stream, false, hc);
        defer cmd.release();
        var enc = try cmd.beginCompute();
        try enc.bindPipeline(tt, pipeline);
        try enc.setBufferHeld(shared.raw, shared.ownerHold().?, 0, 0);
        try enc.launchThreads(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
        enc.end();
        try expectError(error.InvalidShape, cmd.commitAndWait());
        try expectEqual(@as(u32, 0), shared.ownerHold().?.openCount());
        try expectEqual(@as(u32, 0), shared.ownerHold().?.gpuCount());
        try expectEqual(@as(u32, 0), hc.inflightHandlers());
    }
    try expectEqual(slots_before, qs.encoder.cmdStatesLiveCountForTest());
}

test "CUDA driver: CommandBuffer lifecycle K01-K05 parity" {
    var dev = try Device.initBackend(.cuda);
    defer dev.deinit();
    var stream = try dev.createStream();
    defer stream.deinit();

    // K01: wait before commit
    {
        var cb = try Command.begin(stream, false);
        defer cb.release();
        try expectError(error.CommandBufferExecutionFailed, cb.wait());
    }
    // K02: second commit
    {
        var cb = try Command.begin(stream, false);
        defer cb.release();
        try cb.commitAsync();
        try expectError(error.CommandBufferCommitFailed, cb.commitAsync());
    }
    // K03: second encoder while one is open
    {
        var cb = try Command.begin(stream, false);
        defer cb.release();
        var enc = try cb.beginCompute();
        defer enc.end();
        try expectError(error.EncoderBeginFailed, cb.beginCompute());
    }
    // K04: commit with open encoder
    {
        var cb = try Command.begin(stream, false);
        defer cb.release();
        var enc = try cb.beginCompute();
        defer enc.end();
        try expectError(error.CommandBufferCommitFailed, cb.commitAsync());
        try expectError(error.CommandBufferCommitFailed, cb.commitAndWait());
    }
    // K05: dispatch with no pipeline set
    {
        const tt = qs.op_contract.mintTestTicket();
        var cb = try Command.begin(stream, false);
        defer cb.release();
        var enc = try cb.beginCompute();
        defer enc.end();
        try expectError(error.FunctionNotFound, enc.launchThreads(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 }));
        try expectError(error.FunctionNotFound, enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 }));
    }
}

test "CUDA driver: the completion thread frees the stream and the device after everyone let go" {
    errdefer std.debug.print("CUDA: {s}\n", .{cuda.vtable.lastError()});
    const source =
        \\extern "C" __global__ void slow(float *x) {
        \\  float v = x[threadIdx.x];
        \\  for (int i = 0; i < 4000000; ++i) v = v * 0.999f + 1.0f;
        \\  x[threadIdx.x] = v;
        \\}
    ;
    const vt = &cuda.vtable;
    // The next round opens the driver again after the last one closed it on the completion thread.
    for (0..4) |_| {
        var dev = try Device.initBackend(.cuda);
        var stream = try dev.createStream();
        const hc = try HoldContext.createForQueue(stream.raw, stream.vt.residencyAdd, stream.vt.residencyRemove, stream.vt.residencyCommit, try dev.ledger());
        var pipeline = try dev.compileKernel(.cuda_c, source, "slow", .fast);
        var buf = try Buffer.allocDomainWithHoldContext(dev, 64 * @sizeOf(f32), .device_local, hc);
        const tt = qs.op_contract.mintTestTicket();
        const ev = try vt.eventCreate(dev.raw);
        for (1..5) |n| {
            var cmd = try Command.beginWithHoldContext(stream, false, hc);
            defer cmd.release();
            var enc = try cmd.beginCompute();
            try enc.bindPipeline(tt, pipeline);
            try enc.setBufferHeld(buf.raw, buf.ownerHold().?, 0, 0);
            try enc.launchThreads(tt, .{ 64, 1, 1 }, .{ 64, 1, 1 });
            enc.end();
            try vt.cmdSignalEvent(cmd.raw.?, ev, n);
            try cmd.commitAsync();
        }
        const pending = vt.eventValue(ev) < 4;
        vt.eventRelease(ev);
        buf.deinit();
        pipeline.deinit();
        stream.deinit();
        dev.deinit();
        try expect(pending); // Otherwise this test did not test anything.
        hc.destroy(); // Waits until every handler ran.
    }
}

/// Compiles `source` to a cubin for the GPU's own architecture, as `nvcc -cubin` does at build time.
fn cubinOf(source: [*:0]const u8, arch: [*:0]const u8) ![]u8 {
    const Rtc = struct {
        nvrtcCreateProgram: *const fn (*?*anyopaque, [*:0]const u8, [*:0]const u8, c_int, ?*anyopaque, ?*anyopaque) callconv(.c) c_int,
        nvrtcCompileProgram: *const fn (?*anyopaque, c_int, [*]const [*:0]const u8) callconv(.c) c_int,
        nvrtcGetCUBINSize: *const fn (?*anyopaque, *usize) callconv(.c) c_int,
        nvrtcGetCUBIN: *const fn (?*anyopaque, [*]u8) callconv(.c) c_int,
        nvrtcDestroyProgram: *const fn (*?*anyopaque) callconv(.c) c_int,
    };
    const lib = std.c.dlopen("libnvrtc.so", .{ .LAZY = true }) orelse return error.NoNvrtc;
    defer _ = std.c.dlclose(lib);
    var rtc: Rtc = undefined;
    inline for (comptime std.meta.fieldNames(Rtc)) |name|
        @field(rtc, name) = @ptrCast(@alignCast(std.c.dlsym(lib, name) orelse return error.NoNvrtc));
    var prog: ?*anyopaque = null;
    try expectEqual(0, rtc.nvrtcCreateProgram(&prog, source, "cubin.cu", 0, null, null));
    defer _ = rtc.nvrtcDestroyProgram(&prog);
    try expectEqual(0, rtc.nvrtcCompileProgram(prog, 1, &.{arch}));
    var size: usize = 0;
    try expectEqual(0, rtc.nvrtcGetCUBINSize(prog, &size));
    const cubin = try std.testing.allocator.alloc(u8, size);
    errdefer std.testing.allocator.free(cubin);
    try expectEqual(0, rtc.nvrtcGetCUBIN(prog, cubin.ptr));
    return cubin;
}

test "CUDA driver: two kernels of one cubin run, and a kernel outlives the other" {
    errdefer std.debug.print("CUDA: {s}\n", .{cuda.vtable.lastError()});
    var dev = try Device.initBackend(.cuda);
    defer dev.deinit();
    var stream = try dev.createStream();
    defer stream.deinit();
    const hc = try HoldContext.createForQueue(stream.raw, stream.vt.residencyAdd, stream.vt.residencyRemove, stream.vt.residencyCommit, try dev.ledger());
    defer hc.destroy();
    const source =
        \\extern "C" __global__ void add_one(int *x) { x[threadIdx.x] += 1; }
        \\extern "C" __global__ void twice(int *x) { x[threadIdx.x] *= 2; }
    ;
    const cubin = cubinOf(source, "--gpu-architecture=sm_120") catch |err| switch (err) {
        error.NoNvrtc => return error.SkipZigTest,
        else => return err,
    };
    defer std.testing.allocator.free(cubin);
    var buf = try Buffer.allocDomainWithHoldContext(dev, 64 * @sizeOf(i32), .unified_shared, hc);
    defer buf.deinit();
    const host = buf.sliceAs(i32, 64).?;
    for (host, 0..) |*v, i| v.* = @intCast(i);
    var twice = try dev.compileKernel(.cubin, cubin, "twice", .fast);
    defer twice.deinit();
    const tt = qs.op_contract.mintTestTicket();
    {
        var add_one = try dev.compileKernel(.cubin, cubin, "add_one", .fast);
        defer add_one.deinit();
        try runOn(stream, hc, tt, add_one, buf);
    }
    try runOn(stream, hc, tt, twice, buf);
    for (host, 0..) |v, i| try expectEqual(2 * (@as(i32, @intCast(i)) + 1), v);
    try expectError(error.PipelineCompileFailed, dev.compileKernel(.cubin, cubin[0 .. cubin.len / 2], "twice", .fast));
}

fn runOn(stream: qs.Stream, hc: *HoldContext, tt: anytype, kernel: anytype, buf: Buffer) !void {
    var cmd = try Command.beginWithHoldContext(stream, false, hc);
    defer cmd.release();
    var enc = try cmd.beginCompute();
    try enc.bindPipeline(tt, kernel);
    try enc.setBufferHeld(buf.raw, buf.ownerHold().?, 0, 0);
    try enc.launchThreads(tt, .{ 64, 1, 1 }, .{ 64, 1, 1 });
    enc.end();
    _ = try cmd.commitAndWait();
}

test "CUDA driver: the GPU reads and writes pinned memory and memory of the caller in place" {
    errdefer std.debug.print("CUDA: {s}\n", .{cuda.vtable.lastError()});
    var dev = try Device.initBackend(.cuda);
    defer dev.deinit();
    var stream = try dev.createStream();
    defer stream.deinit();
    const hc = try HoldContext.createForQueue(stream.raw, stream.vt.residencyAdd, stream.vt.residencyRemove, stream.vt.residencyCommit, try dev.ledger());
    defer hc.destroy();
    var kernel = try dev.compileKernel(.cuda_c, "extern \"C\" __global__ void add_one(int *x) { x[threadIdx.x] += 1; }", "add_one", .fast);
    defer kernel.deinit();
    const tt = qs.op_contract.mintTestTicket();

    var pinned = try Buffer.allocDomainWithHoldContext(dev, 64 * @sizeOf(i32), .host_pinned, hc);
    defer pinned.deinit();
    const host = pinned.sliceAs(i32, 64).?;
    for (host, 0..) |*v, i| v.* = @intCast(i);
    try runOn(stream, hc, tt, kernel, pinned);
    for (host, 0..) |v, i| try expectEqual(@as(i32, @intCast(i)) + 1, v);

    const vt = &cuda.vtable;
    const page = std.heap.pageSize();
    const mine = try std.heap.page_allocator.alloc(u8, 2 * page);
    defer std.heap.page_allocator.free(mine);
    const ints: [*]i32 = @ptrCast(@alignCast(mine.ptr));
    for (0..64) |i| ints[i] = @intCast(3 * i);
    for (0..2) |_| { // The second round pins the same pages again.
        const raw = try vt.bufferWrapHostNoCopy(dev.raw, mine.ptr, mine.len);
        defer vt.bufferRelease(raw);
        try expectError(error.BufferWrapFailed, vt.bufferWrapHostNoCopy(dev.raw, mine.ptr, page));
        var back: [64]i32 = undefined;
        try vt.copyD2H(stream.raw, std.mem.asBytes(&back), raw, null, mine.len, 0);
        try std.testing.expectEqualSlices(i32, ints[0..64], &back);
        ints[0] += 1; // Seen by the GPU without a copy to the buffer.
        try vt.copyD2H(stream.raw, std.mem.asBytes(back[0..1]), raw, null, mine.len, 0);
        try expectEqual(ints[0], back[0]);
    }

    // A file in place: its mapping is private and writable, the file itself is not written.
    const fd = std.c.open("/proc/self/exe", .{ .ACCMODE = .RDONLY });
    try expect(fd >= 0);
    defer _ = std.c.close(fd);
    const map = std.c.mmap(null, page, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE }, fd, 0);
    try expect(map != std.c.MAP_FAILED);
    defer _ = std.c.munmap(@alignCast(map), page);
    const file = try vt.bufferWrapHostNoCopy(dev.raw, map, page);
    defer vt.bufferRelease(file);
    var magic: [4]u8 = undefined;
    try vt.copyD2H(stream.raw, &magic, file, null, page, 0);
    try std.testing.expectEqualStrings("\x7fELF", &magic);
}
