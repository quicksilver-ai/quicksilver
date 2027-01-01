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
    return cuda.compileCubinWithNvrtc(std.testing.allocator, source, arch) catch |err| switch (err) {
        error.UnsupportedOperation => return error.NoNvrtc,
        else => return err,
    };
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

test "CUDA driver: dynamic shared memory above 48 KiB, thread-block clusters, PDL, and device address" {
    errdefer std.debug.print("CUDA: {s}\n", .{cuda.vtable.lastError()});
    var dev = try Device.initBackend(.cuda);
    defer dev.deinit();
    var stream = try dev.createStream();
    defer stream.deinit();
    const hc = try HoldContext.createForQueue(stream.raw, stream.vt.residencyAdd, stream.vt.residencyRemove, stream.vt.residencyCommit, try dev.ledger());
    defer hc.destroy();
    const tt = qs.op_contract.mintTestTicket();

    // 1. Dynamic shared memory above 48 KiB (80,000 bytes) + device address embedded in a by-value struct.
    const smem_src =
        \\struct PtrArgs { unsigned long long dst; unsigned n; };
        \\extern "C" __global__ void big_smem(PtrArgs a) {
        \\  extern __shared__ unsigned int s[];
        \\  unsigned i = threadIdx.x;
        \\  if (i < a.n) {
        \\    unsigned idx = 19900 + i; // byte offset >= 79600 (> 48 KiB)
        \\    s[idx] = i * 7 + 3;
        \\    __syncthreads();
        \\    ((unsigned int*)a.dst)[i] = s[idx];
        \\  }
        \\}
    ;
    const smem_cubin = cubinOf(smem_src, "--gpu-architecture=sm_120") catch |err| switch (err) {
        error.NoNvrtc => return error.SkipZigTest,
        else => return err,
    };
    defer std.testing.allocator.free(smem_cubin);
    var smem_k = try dev.compileKernel(.cubin, smem_cubin, "big_smem", .fast);
    defer smem_k.deinit();

    var out_buf = try Buffer.allocDomainWithHoldContext(dev, 64 * @sizeOf(u32), .host_pinned, hc);
    defer out_buf.deinit();
    const out_host = out_buf.sliceAs(u32, 64).?;
    @memset(out_host, 0);
    const PtrArgs = extern struct { dst: u64, n: u32, _pad: u32 = 0 };
    const pargs: PtrArgs = .{ .dst = try cuda.bufferDeviceAddress(out_buf), .n = 64 };
    try expect(pargs.dst != 0);
    {
        var cmd = try Command.beginWithHoldContext(stream, false, hc);
        defer cmd.release();
        var enc = try cmd.beginCompute();
        try enc.bindPipeline(tt, smem_k);
        try enc.setBytes(&pargs, @sizeOf(PtrArgs), 0);
        try enc.setThreadgroupMemory(80000, 0);
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 64, 1, 1 });
        enc.end();
        _ = try cmd.commitAndWait();
    }
    for (out_host, 0..) |v, i| try expectEqual(@as(u32, @intCast(i * 7 + 3)), v);

    // 2. Thread-block cluster (8, 1, 1) + Programmatic Dependent Launch (PDL).
    const cluster_src =
        \\extern "C" __global__ void pdl_prod(unsigned int *x) {
        \\  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
        \\  if (i < 8) x[i] = i + 100;
        \\  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        \\}
        \\extern "C" __global__ void cluster_cons(unsigned int *x, unsigned int *y) {
        \\  asm volatile("griddepcontrol.wait;" ::: "memory");
        \\  unsigned rank = 0;
        \\  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
        \\  if (threadIdx.x == 0) y[rank] = x[rank] + rank * 10;
        \\}
    ;
    const cl_cubin = cubinOf(cluster_src, "--gpu-architecture=sm_120") catch |err| switch (err) {
        error.NoNvrtc => return error.SkipZigTest,
        else => return err,
    };
    defer std.testing.allocator.free(cl_cubin);
    var prod_k = try dev.compileKernel(.cubin, cl_cubin, "pdl_prod", .fast);
    defer prod_k.deinit();
    var cons_k = try dev.compileKernel(.cubin, cl_cubin, "cluster_cons", .fast);
    defer cons_k.deinit();
    try cuda.setKernelLaunchAttrs(cons_k, .{
        .cluster_dim = .{ 8, 1, 1 },
        .programmatic_dependent_launch = true,
    });
    var cl_out = try Buffer.allocDomainWithHoldContext(dev, 8 * @sizeOf(u32), .host_pinned, hc);
    defer cl_out.deinit();
    const cl_host = cl_out.sliceAs(u32, 8).?;
    @memset(cl_host, 0);
    {
        var cmd = try Command.beginWithHoldContext(stream, false, hc);
        defer cmd.release();
        var enc = try cmd.beginCompute();
        try enc.bindPipeline(tt, prod_k);
        try enc.setBufferHeld(out_buf.raw, out_buf.ownerHold().?, 0, 0);
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        try enc.bindPipeline(tt, cons_k);
        try enc.setBufferHeld(out_buf.raw, out_buf.ownerHold().?, 0, 0);
        try enc.setBufferHeld(cl_out.raw, cl_out.ownerHold().?, 0, 1);
        try enc.launchThreadgroups(tt, .{ 8, 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cmd.commitAndWait();
    }
    for (cl_host, 0..) |v, i| try expectEqual(@as(u32, @intCast(100 + i + i * 10)), v);

    // 3. 2D TMA tensor map encoding (used by GDN mid-chain state tiles).
    var tma_buf = try Buffer.allocDomainWithHoldContext(dev, 128 * 128 * @sizeOf(f32), .device_local, hc);
    defer tma_buf.deinit();
    const tmap = try cuda.encodeTensorMap2D(dev, cuda.CU_TENSOR_MAP_DATA_TYPE_FLOAT32, tma_buf, 0, 128, 128, 128 * 4, 128, 128);
    try expect(tmap.opaque_words[0] != 0 or tmap.opaque_words[1] != 0);
}

test "CUDA driver: ReplayGraph captures and replays CUDA Graphs (clusters, PDL, >48 KiB shared mem)" {
    errdefer std.debug.print("CUDA: {s}\n", .{cuda.vtable.lastError()});
    var dev = try Device.initBackend(.cuda);
    defer dev.deinit();
    var stream = try dev.createStream();
    defer stream.deinit();
    const hc = try HoldContext.createForQueue(stream.raw, stream.vt.residencyAdd, stream.vt.residencyRemove, stream.vt.residencyCommit, try dev.ledger());
    defer hc.destroy();
    const tt = qs.op_contract.mintTestTicket();

    const src =
        \\extern "C" __global__ void step_smem(unsigned int *buf) {
        \\  extern __shared__ unsigned int sm[];
        \\  unsigned i = threadIdx.x;
        \\  if (i < 8) sm[i + 19000] = buf[i] + 1;
        \\  __syncthreads();
        \\  if (i < 8) buf[i] = sm[i + 19000];
        \\  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        \\}
        \\extern "C" __global__ void step_cluster(unsigned int *buf) {
        \\  asm volatile("griddepcontrol.wait;" ::: "memory");
        \\  unsigned rank = 0;
        \\  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
        \\  if (threadIdx.x == 0) buf[rank] += rank;
        \\}
    ;
    const cubin = cubinOf(src, "--gpu-architecture=sm_120") catch |err| switch (err) {
        error.NoNvrtc => return error.SkipZigTest,
        else => return err,
    };
    defer std.testing.allocator.free(cubin);

    var k1 = try dev.compileKernel(.cubin, cubin, "step_smem", .fast);
    defer k1.deinit();
    var k2 = try dev.compileKernel(.cubin, cubin, "step_cluster", .fast);
    defer k2.deinit();
    try cuda.setKernelLaunchAttrs(k2, .{
        .cluster_dim = .{ 8, 1, 1 },
        .programmatic_dependent_launch = true,
    });

    var buf = try Buffer.allocDomainWithHoldContext(dev, 8 * @sizeOf(u32), .host_pinned, hc);
    defer buf.deinit();
    const host = buf.sliceAs(u32, 8).?;
    @memset(host, 0);
    const addr = try cuda.bufferDeviceAddress(buf);

    var graph = qs.ReplayGraph.init(std.testing.allocator);
    defer graph.deinit();
    {
        var rec_enc: qs.Encoder = .{ .vt = stream.vt, .raw = null };
        try rec_enc.attachRecorder(&graph);
        try rec_enc.bindPipeline(tt, k1);
        try rec_enc.setBytes(&addr, @sizeOf(u64), 0);
        try rec_enc.setThreadgroupMemory(80000, 0);
        try rec_enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        try rec_enc.bindPipeline(tt, k2);
        try rec_enc.setBytes(&addr, @sizeOf(u64), 0);
        try rec_enc.launchThreadgroups(tt, .{ 8, 1, 1 }, .{ 32, 1, 1 });
    }
    try graph.bakeReplayBatch();

    // Replay 20 times through encReplayBatch -> CUDA Graph capture + 20 cuGraphLaunch calls.
    for (0..20) |_| {
        var cmd = try Command.beginWithHoldContext(stream, false, hc);
        defer cmd.release();
        var enc = try cmd.beginCompute();
        try graph.replay(&enc, &.{});
        enc.end();
        _ = try cmd.commitAndWait();
    }
    for (host, 0..) |v, i| try expectEqual(@as(u32, @intCast(20 * (1 + i))), v);
}
