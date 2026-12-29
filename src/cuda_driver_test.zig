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
