// SPDX-License-Identifier: Apache-2.0
//! PG-V3 T8 (#531): End-to-end live Metal GPU verification with a dynamically loaded
//! `libquickmetal.dylib` discovered via `QUICKSILVER_BACKEND_PATH`.
//!
//! Proves all #531 invariants across image boundaries:
//! 1. `Device.initBackend(.metal)` discovers and binds the dynamic Metal plugin (not built-in).
//! 2. `Device.archName`, `Stream` residency (`makeBufferResident`/`evictBufferResident`/`commitResidency`),
//!    `MemPool` warm/acquire/release/purge, and `Context` run strictly through the plugin vtable.
//! 3. Concurrent compute encoders (`cmd_begin_compute_concurrent`) and baked `ReplayGraph` batch
//!    replays (`enc_replay_batch` / `enc_set_buffers`) execute through the plugin vtable.
//! 4. `Device.lastError()` surfaces errors originating inside the plugin image (`P001` closed).

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const quickmlx = @import("quickmlx");
const raw_enc = @import("raw_encoder_vtable");
const test_operands = @import("qs_test_support").test_operands;

test "PG-V3 T8 (#531): real libquickmetal plugin executes compute, concurrent encoder, ReplayGraph batch replay, MemPool, and plugin lastError" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;

    const reg = qs.BackendRegistry;
    const hal = qs.backend;

    // 1. Discover & initialize Metal via the dynamically loaded `libquickmetal.dylib`.
    var ctx = try qs.Context.initBackend(std.testing.allocator, .metal);
    defer ctx.deinit();

    try std.testing.expect(reg.isDynamicallyLoaded(.metal));
    try std.testing.expect(!reg.hasLoadFailure(.metal));
    try std.testing.expect(ctx.dev.vt != &hal.metal.vtable);
    try std.testing.expect(ctx.queue.supportsResidency());

    // 2. Device archName routes through the plugin vtable.
    var arch_buf: [64]u8 = undefined;
    const arch = ctx.deviceArchName(&arch_buf);
    try std.testing.expect(arch.len > 0);

    // 3. MemPool + Context residency & purge through the plugin vtable.
    const pool = try ctx.createPool(std.testing.allocator);
    defer pool.deinit();
    const warm_specs = [_]qs.WarmSpec{.{ .bytes = 4096, .count = 2 }};
    try std.testing.expect(pool.warmSpecs(&warm_specs, 64 * 1024) >= 8192);
    const pb = try pool.acquire(4096);
    pool.release(pb);
    pool.clearCache();

    // 4. Compile & execute a real MSL kernel through the plugin on a concurrent compute encoder.
    try std.testing.expect(ctx.dev.vt.cmdBeginComputeConcurrent != null);
    try std.testing.expect(ctx.dev.vt.hasReplayBatch());
    try std.testing.expect(ctx.dev.vt.hasSetBuffers());

    // Install a zero-production-overhead counting trampoline over the loaded plugin VTable
    // to prove `cmdBeginComputeConcurrent` and `encReplayBatch` actually execute (no fallback).
    const RawEncVt = raw_enc.Table(qs.Error, hal.ReplayCmd, hal.ReplayBind, hal.ReplayPatchTensor);
    const PluginProbe = struct {
        var orig_vt: *const hal.VTable = undefined;
        var orig_enc_vt: RawEncVt = undefined;
        var counted_enc_vt: RawEncVt = undefined;
        var counted_vt: hal.VTable = undefined;
        var concurrent_calls: usize = 0;
        var batch_replay_calls: usize = 0;

        fn cmdBeginComputeConcurrent(cmd: *anyopaque) qs.Error!*anyopaque {
            concurrent_calls += 1;
            return orig_vt.cmdBeginComputeConcurrent.?(cmd);
        }

        fn encReplayBatch(
            enc: *anyopaque,
            cmds: [*]const hal.ReplayCmd,
            n_cmds: u32,
            binds: [*]const hal.ReplayBind,
            n_binds: u32,
            bytes_pool: ?[*]const u8,
            bytes_pool_len: usize,
            patches: ?[*]const hal.ReplayPatchTensor,
            n_patches: u32,
            barrier_mode: u8,
        ) qs.Error!void {
            batch_replay_calls += 1;
            return orig_enc_vt.encReplayBatch.?(enc, cmds, n_cmds, binds, n_binds, bytes_pool, bytes_pool_len, patches, n_patches, barrier_mode);
        }
    };
    PluginProbe.orig_vt = ctx.dev.vt;
    PluginProbe.orig_enc_vt = RawEncVt.unwrap(ctx.dev.vt._raw_enc_vt).*;
    PluginProbe.counted_enc_vt = PluginProbe.orig_enc_vt;
    PluginProbe.counted_enc_vt.encReplayBatch = &PluginProbe.encReplayBatch;
    PluginProbe.concurrent_calls = 0;
    PluginProbe.batch_replay_calls = 0;
    PluginProbe.counted_vt = ctx.dev.vt.*;
    PluginProbe.counted_vt.cmdBeginComputeConcurrent = &PluginProbe.cmdBeginComputeConcurrent;
    PluginProbe.counted_vt._raw_enc_vt = PluginProbe.counted_enc_vt.erase();
    const saved_dev_vt = ctx.dev.vt;
    const saved_queue_vt = ctx.queue.vt;
    ctx.dev.vt = &PluginProbe.counted_vt;
    ctx.queue.vt = &PluginProbe.counted_vt;
    defer {
        ctx.dev.vt = saved_dev_vt;
        ctx.queue.vt = saved_queue_vt;
    }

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
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5310_0008 });
    defer case.deinit();
    const out_op = try case.output("out", .uint32, &.{64}, .{ .layout = .packed_no_contract });
    const out_buf = &out_op.gpu_buf.?;

    if (ctx.queue.supportsResidency()) {
        try std.testing.expect(out_buf.wire());
        ctx.commitResidency();
    }

    const test_ticket = qs.op_contract.mintTestTicket();
    {
        var cb = try ctx.beginCommandBuffer(false);
        errdefer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try enc.bindPipeline(test_ticket, pso);
        try enc.setBufferHeld(out_buf.raw, out_buf.ownerHold().?, out_op.tensor.byteOffset(), 0);
        const seed: u32 = 0x1000;
        try enc.setBytes(@ptrCast(&seed), @sizeOf(u32), 1);
        try enc.launchThreads(test_ticket, .{ 64, 1, 1 }, .{ 64, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqual(@as(usize, 1), PluginProbe.concurrent_calls);
    var want_fill: [64]u32 = undefined;
    for (0..64) |i| want_fill[i] = 0x1000 + @as(u32, @intCast(i));
    try out_op.expectEqual(u32, &want_fill);

    // 5. Baked `ReplayGraph` batch replay through plugin `enc_replay_batch` + `cmd_begin_compute_concurrent`.
    @memset(try out_op.logical(u32), 0);
    var graph = qs.ReplayGraph.init(std.testing.allocator);
    defer graph.deinit();
    {
        var rec_enc: qs.Encoder = .{ .vt = &PluginProbe.counted_vt, .raw = null };
        try rec_enc.attachRecorder(&graph);
        try rec_enc.bindPipeline(test_ticket, pso);
        try rec_enc.setTensor(out_op.tensor, 0);
        const replay_seed: u32 = 0x2000;
        try rec_enc.setBytes(@ptrCast(&replay_seed), @sizeOf(u32), 1);
        try rec_enc.launchThreads(test_ticket, .{ 64, 1, 1 }, .{ 64, 1, 1 });
    }
    try std.testing.expectEqual(@as(usize, 1), graph.cmdCount());
    try graph.bakeReplayBatch();
    try std.testing.expect(graph.isBaked());

    {
        var cb = try ctx.beginCommandBuffer(false);
        errdefer cb.release();
        var enc = try cb.beginComputeConcurrent();
        try enc.addHoldForBuf(out_buf.ownerHold().?, out_buf.raw);
        try graph.replay(&enc, &.{});
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqual(@as(usize, 2), PluginProbe.concurrent_calls);
    try std.testing.expectEqual(@as(usize, 1), PluginProbe.batch_replay_calls);
    var want_replay: [64]u32 = undefined;
    for (0..64) |i| want_replay[i] = 0x2000 + @as(u32, @intCast(i));
    try out_op.expectEqual(u32, &want_replay);

    if (ctx.queue.supportsResidency()) {
        try std.testing.expect(out_buf.evict().safe_to_purge);
        ctx.commitResidency();
    }

    // 6. Custom `qs_ck_*` Metal kernels (read-only and declared-write) must carry compiled
    //    `written_slots` reflection across the backend plugin ABI (#1082).
    {
        var in_init: [64]f32 = undefined;
        var want_ro: [64]f32 = undefined;
        var want_rw: [64]f32 = undefined;
        for (0..64) |i| {
            const fv: f32 = @floatFromInt(i);
            in_init[i] = fv;
            want_ro[i] = fv + 10.0;
            want_rw[i] = fv + 5.0;
        }
        const in_op = try case.inout("ck_in", .float32, &.{64}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = &in_init },
        });
        const ck_out_op = try case.output("ck_out", .float32, &.{64}, .{ .layout = .packed_no_contract });
        const in_t = in_op.tensor;
        const ck_out_t = ck_out_op.tensor;

        // 6a. Read-only input (`write_inputs = null`): `written_slots` reflects output slot only.
        const ro_desc: quickmlx.custom_kernel.KernelDesc = .{
            .name = "plugin_e2e_ro_add",
            .input_names = &.{"x"},
            .output_names = &.{"y"},
            .source = "uint i = thread_position_in_grid.x; if (i < 64u) y[i] = x[i] + 10.0f;",
            .write_inputs = 0,
        };
        var ro_gen = try quickmlx.custom_kernel.generateSource(std.testing.allocator, ro_desc, &.{in_t}, &.{ck_out_t}, &.{});
        defer ro_gen.deinit(std.testing.allocator);
        const ro_pso = try quickmlx.custom_kernel.compileGenerated(ctx.dev, &ctx.pipelines, &ro_gen, .fast);
        try std.testing.expect(ro_pso.written_slots != null);
        try std.testing.expectEqual(
            @as(u32, 0),
            try quickmlx.custom_kernel.writtenInputsFromPipeline(ro_pso, &.{in_t}, ro_gen.shape_infos),
        );
        {
            var cb = try ctx.beginCommandBuffer(false);
            errdefer cb.release();
            var enc = try cb.beginComputeConcurrent();
            try quickmlx.custom_kernel.dispatchWithInit(
                std.testing.allocator,
                ctx.dev,
                &ctx.pipelines,
                &enc,
                ro_desc,
                &.{in_t},
                &.{ck_out_t},
                &.{},
                .{ 64, 1, 1 },
                .{ 64, 1, 1 },
                null,
            );
            enc.end();
            _ = try cb.commitAndWait();
        }
        try ck_out_op.expectEqual(f32, &want_ro);

        // 6b. Declared-write input (`write_inputs = 0b1`): `written_slots` reflects input slot 0.
        const rw_desc: quickmlx.custom_kernel.KernelDesc = .{
            .name = "plugin_e2e_rw_inplace",
            .input_names = &.{"x"},
            .output_names = &.{"y"},
            .source = "uint i = thread_position_in_grid.x; if (i < 64u) { x[i] += 5.0f; y[i] = x[i]; }",
            .write_inputs = 0b1,
        };
        var rw_gen = try quickmlx.custom_kernel.generateSource(std.testing.allocator, rw_desc, &.{in_t}, &.{ck_out_t}, &.{});
        defer rw_gen.deinit(std.testing.allocator);
        const rw_pso = try quickmlx.custom_kernel.compileGenerated(ctx.dev, &ctx.pipelines, &rw_gen, .fast);
        try std.testing.expect(rw_pso.written_slots != null);
        try std.testing.expectEqual(
            @as(u32, 0b1),
            try quickmlx.custom_kernel.writtenInputsFromPipeline(rw_pso, &.{in_t}, rw_gen.shape_infos),
        );
        {
            var cb = try ctx.beginCommandBuffer(false);
            errdefer cb.release();
            var enc = try cb.beginComputeConcurrent();
            try quickmlx.custom_kernel.dispatchWithInit(
                std.testing.allocator,
                ctx.dev,
                &ctx.pipelines,
                &enc,
                rw_desc,
                &.{in_t},
                &.{ck_out_t},
                &.{},
                .{ 64, 1, 1 },
                .{ 64, 1, 1 },
                null,
            );
            enc.end();
            _ = try cb.commitAndWait();
        }
        try in_op.expectEqual(f32, &want_rw);
        try ck_out_op.expectEqual(f32, &want_rw);
    }
    try case.finish();

    // 6c. B1 (#1644): plugin deviceInitDefault registers embedded AOT metallibs via the single
    //     `precompiled_catalog.ensureRegisteredVTable` owner, so an old host calling raw
    //     `dev.compileKernel` hits AOT with `rt_jit == 0`, and a subsequent host-side
    //     `ensureRegistered` + catalog compile is a clean no-op with `rt_jit == 0`.
    if (comptime catalog.precompiled_catalog.precompile_enabled) {
        const copy_src = catalog.metal_units.get(.kg_ops_copy).source;
        const rt_mark_raw = ctx.dev.markRuntimeCompiles();
        var raw_pso = try ctx.dev.compileKernel(.msl, copy_src, "qs_embed_take_bf16", .precise);
        defer raw_pso.deinit();
        try std.testing.expectEqual(@as(u64, 0), try ctx.dev.runtimeCompileCountForName(rt_mark_raw, "qs_embed_take_bf16"));

        try catalog.precompiled_catalog.ensureRegistered(ctx.dev);
        const layout_src = catalog.metal_units.get(.kg_ops_layout).source;
        const rt_mark_cat = ctx.dev.markRuntimeCompiles();
        _ = try catalog.precompiled_catalog.compileUnit(&ctx.pipelines, ctx.dev, .msl, layout_src, "qs_elemwise_bf16", .precise);
        try std.testing.expectEqual(@as(u64, 0), try ctx.dev.runtimeCompileCountForName(rt_mark_cat, "qs_elemwise_bf16"));
    }

    // 7. `lastError()` comes from the plugin image on compile failure (`P001` closed).
    try std.testing.expectError(
        qs.Error.PipelineCompileFailed,
        ctx.pipelines.getOrCompile(ctx.dev, "kernel void broken( invalid_msl_syntax !!!", "broken", .fast),
    );
    try std.testing.expect(ctx.dev.vt.lastError().len > 0);
    // Confirm the host image's own built-in Metal error buffer was NOT written (error came from plugin image).
    try std.testing.expectEqual(@as(usize, 0), hal.metal.vtable.lastError().len);
}
