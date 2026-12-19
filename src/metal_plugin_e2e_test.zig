// SPDX-License-Identifier: Apache-2.0
//! PG-V3 T8 (#531): End-to-end live Metal GPU verification with a dynamically loaded
//! `libquickmetal.dylib` discovered via `QUICKSILVER_BACKEND_PATH`.
//!
//! Proves all #531 invariants across image boundaries:
//! 1. `Device.initBackend(.metal)` discovers and binds the dynamic Metal plugin (not built-in).
//! 2. `Device.archName`, `Stream` residency (`makeBufferResident`/`evictBufferResident`/`commitResidency`),
//!    `SlabPool` warm/acquire/release/purge, and `Context` run strictly through the plugin vtable.
//! 3. Concurrent compute encoders (`cmd_begin_compute_concurrent`) and baked `ReplayGraph` batch
//!    replays (`enc_replay_batch` / `enc_set_buffers`) execute through the plugin vtable.
//! 4. `Device.lastError()` surfaces errors originating inside the plugin image (`P001` closed).

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quicksilver");

test "PG-V3 T8 (#531): real libquickmetal plugin executes compute, concurrent encoder, ReplayGraph batch replay, SlabPool, and plugin lastError" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;

    const reg = qs.BackendRegistry;
    const hal = qs.backend;

    // 1. Discover & initialize Metal via the dynamically loaded `libquickmetal.dylib`.
    var ctx = try qs.Context.initBackend(std.testing.allocator, .metal);
    defer ctx.deinit();

    try std.testing.expect(reg.isDynamicallyLoaded(.metal));
    try std.testing.expect(!reg.hasLoadFailure(.metal));
    try std.testing.expect(ctx.dev.vt != &hal.metal.vtable);
    try std.testing.expect(ctx.dev.supportsBufferPurge());
    try std.testing.expect(ctx.queue.supportsResidency());

    // 2. Device archName routes through the plugin vtable.
    var arch_buf: [64]u8 = undefined;
    const arch = ctx.deviceArchName(&arch_buf);
    try std.testing.expect(arch.len > 0);

    // 3. SlabPool + Context residency & purge through the plugin vtable.
    const pool = try ctx.createPool(std.testing.allocator);
    defer pool.closeAndRelease();
    const warm_specs = [_]qs.WarmSpec{.{ .bytes = 4096, .count = 2 }};
    try std.testing.expect(pool.warmSpecs(&warm_specs, 64 * 1024) >= 8192);
    const pb = try pool.acquire(4096);
    pool.release(pb);
    pool.clearCache();

    // 4. Compile & execute a real MSL kernel through the plugin on a concurrent compute encoder.
    const msl =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void pg_v3_fill_u32(
        \\    device uint* out [[buffer(0)]],
        \\    constant uint& val [[buffer(1)]],
        \\    uint tid [[thread_position_in_grid]])
        \\{
        \\    if (tid < 64u) out[tid] = val + tid;
        \\}
    ;
    const pso = try ctx.pipelines.getOrCompile(ctx.dev, msl, "pg_v3_fill_u32", .fast);
    var out_buf = try ctx.allocBuffer(64 * @sizeOf(u32));
    defer out_buf.deinit();
    const out_u32 = out_buf.sliceAs(u32, 64).?;
    @memset(out_u32, 0);

    ctx.makeBufferResident(out_buf.raw);
    ctx.commitResidency();

    const test_ticket = qs.op_contract.mintTestTicket();
    {
        var cb = try ctx.beginCommandBuffer(false);
        errdefer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try enc.bindPipeline(test_ticket, pso);
        try enc.setBufferHeld(out_buf.raw, out_buf.ownerHold().?, 0, 0);
        const seed: u32 = 0x1000;
        try enc.setBytes(@ptrCast(&seed), @sizeOf(u32), 1);
        try enc.launchThreads(test_ticket, .{ 64, 1, 1 }, .{ 64, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
    }
    for (0..64) |i| {
        try std.testing.expectEqual(@as(u32, 0x1000 + @as(u32, @intCast(i))), out_u32[i]);
    }

    // 5. Baked `ReplayGraph` batch replay through plugin `enc_replay_batch` + `cmd_begin_compute_concurrent`.
    @memset(out_u32, 0);
    var graph = qs.ReplayGraph.init(std.testing.allocator);
    defer graph.deinit();
    {
        var rec_enc: qs.Encoder = .{ .vt = ctx.dev.vt, .raw = null };
        rec_enc.attachRecorder(&graph);
        try rec_enc.bindPipeline(test_ticket, pso);
        try rec_enc.setBuffer(out_buf.raw, 0, 0);
        const replay_seed: u32 = 0x2000;
        try rec_enc.setBytes(@ptrCast(&replay_seed), @sizeOf(u32), 1);
        try rec_enc.launchThreads(test_ticket, .{ 64, 1, 1 }, .{ 64, 1, 1 });
    }
    try std.testing.expectEqual(@as(usize, 1), graph.cmdCount());
    try graph.bakeReplayBatch();
    try std.testing.expect(graph.baked_valid);
    try std.testing.expect(ctx.dev.vt.encReplayBatch != null);
    try std.testing.expect(ctx.dev.vt.encSetBuffers != null);

    {
        var cb = try ctx.beginCommandBuffer(false);
        errdefer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try enc.addHoldForBuf(out_buf.ownerHold().?, out_buf.raw);
        try graph.replay(&enc, &.{});
        enc.end();
        _ = try cb.commitAndWait();
    }
    for (0..64) |i| {
        try std.testing.expectEqual(@as(u32, 0x2000 + @as(u32, @intCast(i))), out_u32[i]);
    }

    ctx.evictBufferResident(out_buf.raw);
    ctx.commitResidency();

    // 6. `lastError()` comes from the plugin image on compile failure (`P001` closed).
    try std.testing.expectError(
        qs.Error.PipelineCompileFailed,
        ctx.pipelines.getOrCompile(ctx.dev, "kernel void broken( invalid_msl_syntax !!!", "broken", .fast),
    );
    try std.testing.expect(ctx.dev.vt.lastError().len > 0);
    // Confirm the host image's own built-in Metal error buffer was NOT written (error came from plugin image).
    try std.testing.expectEqual(@as(usize, 0), hal.metal.vtable.lastError().len);
}
