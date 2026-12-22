//! Opt-in hardware test. Requires the CUDA driver and NVRTC on the loader path.
//! Under Residency rev 2.7 D3, built-in CUDA has no completion hook (#295): device init,
//! buffer allocation, host/device copies, and NVRTC compilation keep working, while
//! `commitAsync` / `commitAndWait` return `UnsupportedOperation` with 0 open holds,
//! 0 in-flight handlers, and 0 leaked command-buffer state slots.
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

test "CUDA driver: allocations, copies, and NVRTC compile work; commits refuse cleanly with UnsupportedOperation (D3)" {
    errdefer std.debug.print("CUDA: {s}\n", .{cuda.vtable.lastError()});
    var dev = try Device.initBackend(.cuda);
    defer dev.deinit();
    std.debug.print("CUDA device: {s}\n", .{dev.info.name()});
    var stream = try dev.createStream();
    defer stream.deinit();
    const hc = try HoldContext.createForQueue(stream.raw, stream.vt.residencyAdd, stream.vt.residencyRemove, stream.vt.residencyCommit, try dev.ledger());
    defer hc.destroy();
    var pool = try qs.SlabPool.initWithHoldContext(std.testing.allocator, dev, stream, hc);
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

    // D3: built-in CUDA refuses commitAsync and commitAndWait with UnsupportedOperation,
    // leaving 0 open holds, 0 GPU holds, 0 in-flight handlers, and 0 leaked CmdState slots.
    const slots_before = qs.encoder.cmdStatesLiveCountForTest();
    const tt = qs.op_contract.mintTestTicket();
    {
        var cmd = try Command.beginWithHoldContext(stream, false, hc);
        defer cmd.release();
        var enc = try cmd.beginCompute();
        try enc.bindPipeline(tt, pipeline);
        try enc.setBufferHeld(local.raw, local.ownerHold().?, 4, 0);
        try enc.setBufferHeld(shared.raw, shared.ownerHold().?, 0, 1);
        var scale: f32 = 2;
        try enc.setValue(f32, &scale, 2);
        try enc.setValue(u32, &n, 3);
        try enc.launchThreads(tt, .{ n, 1, 1 }, .{ 128, 1, 1 });
        enc.end();
        try expectError(error.UnsupportedOperation, cmd.commitAsync());
        try expect(std.mem.indexOf(u8, cuda.vtable.lastError(), "no completion hook (#295)") != null);
        try expectEqual(@as(u32, 0), local.ownerHold().?.openCount());
        try expectEqual(@as(u32, 0), local.ownerHold().?.gpuCount());
        try expectEqual(@as(u32, 0), shared.ownerHold().?.openCount());
        try expectEqual(@as(u32, 0), shared.ownerHold().?.gpuCount());
        try expectEqual(@as(u32, 0), hc.inflightHandlers());
    }
    try expectEqual(slots_before, qs.encoder.cmdStatesLiveCountForTest());

    {
        var cmd = try Command.beginWithHoldContext(stream, false, hc);
        defer cmd.release();
        var enc = try cmd.beginCompute();
        try enc.bindPipeline(tt, pipeline);
        try enc.setBufferHeld(shared.raw, shared.ownerHold().?, 0, 0);
        try enc.launchThreads(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
        enc.end();
        try expectError(error.UnsupportedOperation, cmd.commitAndWait());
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
    // K02: second commit after hook-refused commitAsync
    {
        var cb = try Command.begin(stream, false);
        defer cb.release();
        try expectError(error.UnsupportedOperation, cb.commitAsync());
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
